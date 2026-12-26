//! The DeltaProduct for a run of more than `SHORT` positions: the same statements as `super::delta`, their bits the same, in two
//! kernels. `long` walks the positions, `norms` norms what it leaves.
//!
//! **What holds such a walk up is not arithmetic but waiting.** A driver has a thread wait at a workgroup's barrier for every load and
//! store that it has under way, those of storage buffers too, so a walk that reads each position's projections as it goes waits for the card's
//! memory at every position. And threads that ask workgroup memory for numbers a multiple of 128 bytes apart are served one after another.
//! Therefore, here:
//!
//! - eight positions are made ready at a time, and written out at a time; the loads for the next eight are under way while the convolutions of
//!   these are computed, the longest stretch without a barrier;
//! - number i of each of the eight sums of order R lies side by side in `keys`;
//! - a workgroup has half of a head's columns, which need nothing of the other half but the norm of the outputs: that is `norms`' part. A
//!   thread has two columns and the 16 rows of one sum, so a key's number is read from workgroup memory for two products and not for one.
//!
//! On an RX 7900 GRE a block's run of 1,024 positions takes 0.92 ms for 2.29 by `super::delta`, one of 64 takes 0.067 for 0.136, and one of 5
//! 14.2 us for 15.4 (`kbench nemo delta 9 counts=5,64,1024`).

use super::super::{Access, Kernel, POS};
use super::{COPIES, KEY, LENGTH_EPS, SCALE, VALUE, keep_window, normed, walk_fast};
use crate::functions::{self, hex};
use crate::nemo::shape::{Delta, TAPS};
use std::sync::Arc;

/// Positions made ready at a time: as many as workgroup memory holds.
const TURN: usize = 8;
/// Rows of a thread, those of one of order R's sums.
const ROWS: usize = KEY / 8;

/// The walk, for `COPIES` positions or more. The bindings are `super::delta`'s, but that
///
/// | binding | holds | |
/// |---|---|---|
/// | 6 | the heads before their norm, p, [row][head][value] | write |
///
/// `Pos.to` is a copy, never `EACH` and never the one read: both workgroups of a head read all of the window that its keys need, and the one
/// that ends first would write over what the other has yet to read. Dispatch `groups`.
pub fn long(d: Delta) -> Kernel {
    use Access::*;
    assert!(d.key == KEY && d.value == VALUE, "order R and the threads are made for heads of {KEY} by {VALUE}");
    Kernel {
        name: format!("delta long {} heads {}x{}", d.heads, d.key, d.value),
        text: text(d),
        constants: vec![],
        access: vec![Uniform, Read, Read, Read, Write, Write, Write],
        twin: Arc::new(move |b, groups| {
            assert_eq!(groups, self::groups(d), "two workgroups a head");
            assert!(b.pos().count as usize >= COPIES && (b.pos().to as usize) < COPIES, "a short run is `super::delta`'s");
            assert!(b.pos().to != b.pos().copy, "the copy read stays as it is");
            crate::cpu::run(d.heads, &|h| walk_fast(b, d, None, h));
            keep_window(b, d);
        }),
    }
}

/// Two workgroups a head, each with half of its columns.
pub fn groups(d: Delta) -> [u32; 3] {
    [2 * d.heads as u32, 1, 1]
}

/// What `long` leaves, normed where it lies.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | `super::delta`'s binding 3, of which this reads `norm` | read |
/// | 2 | the heads, [row][head][value] | write (read too) |
///
/// Dispatch `norm_groups`.
pub fn norms(d: Delta, eps: f32) -> Kernel {
    use Access::*;
    assert!(d.value == VALUE, "a thread takes a head of {VALUE}");
    let each = |many: usize, line: &dyn Fn(usize) -> String| (0..many).map(line).collect::<String>();
    // Order V over 64 numbers, whose first halvings add nothing: element i and i + 32 lie eight vec4s apart, then four, two and one.
    let text = format!(
        "{POS}{}
@group(0) @binding(1) var<storage, read> own: array<f32>;              // two numbers for each head, then norm [HEADS][64]
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;  // [row][HEADS][16]

// A thread has a head at a position.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= pp.count * {heads}u) {{
        return;
    }}
    let at = id.x * 16u;
    let norm = {heads}u * 2u + (id.x % {heads}u) * 64u;
{}{}{}{}    let c = add4_(add4_(b0, b2), add4_(b1, b3));
    let f = rsqrt_(fma(add_(add_(c.x, c.z), add_(c.y, c.w)), {}, {}));
{}}}
",
        functions::wgsl(),
        each(16, &|i| format!("    let p{i} = out[at + {i}u];\n    let n{i} = vec4(own[norm + {}u], own[norm + {}u], own[norm + {}u], own[norm + {}u]);\n", 4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3)),
        each(16, &|i| format!("    let q{i} = fma(p{i}, p{i}, vec4<f32>(0.0));\n")),
        each(8, &|i| format!("    let a{i} = add4_(q{i}, q{});\n", i + 8)),
        each(4, &|i| format!("    let b{i} = add4_(a{i}, a{});\n", i + 4)),
        hex(1.0 / VALUE as f32),
        hex(eps),
        each(16, &|i| format!("    out[at + {i}u] = mul4_(mul4_(p{i}, vec4(f)), n{i});\n")),
        heads = d.heads,
    );
    Kernel {
        name: format!("norms {} heads of {}", d.heads, d.value),
        text,
        constants: vec![],
        access: vec![Uniform, Read, Write],
        twin: Arc::new(move |b, groups| {
            let count = b.pos().count as usize;
            assert_eq!(groups, norm_groups(d, count), "a thread for each head at each position");
            crate::cpu::run(count, &|row| {
                let norm = &b.f32s(1)[2 * d.heads..];
                for h in 0..d.heads {
                    let at = (row * d.heads + h) * VALUE;
                    // Safety: this task alone has the row.
                    normed(unsafe { b.f32s_mut(2, at..at + VALUE) }, &norm[h * VALUE..][..VALUE], eps);
                }
            });
        }),
    }
}

/// A thread for each head at each position.
pub fn norm_groups(d: Delta, count: usize) -> [u32; 3] {
    [(count * d.heads).div_ceil(256) as u32, 1, 1]
}

fn text(d: Delta) -> String {
    // Rows, positions and loads stand in the text one by one: a driver keeps an array that a loop indexes in memory.
    let rows = |line: &dyn Fn(usize) -> String| (0..ROWS).map(line).collect::<String>();
    let turn = |line: &dyn Fn(usize) -> String| (0..TURN).map(line).collect::<String>();
    // The raw projections `back` positions before the turn's position a: this turn's, or the last three of the one before.
    let raw = |name: &str, a: usize, back: usize| if a >= back { format!("{name}{}", a - back) } else { format!("{name}_{}", back - a) };
    let sizes = format!(
        "const COPIES = {COPIES}u;\nconst HEADS = {}u;\nconst CHANNELS = {}u;\nconst ROW = {}u;\nconst TURN = {TURN}u;\nconst SCALE = {};\nconst LENGTH_EPS = {};\n",
        d.heads,
        d.channels(),
        d.rows(),
        hex(SCALE),
        hex(LENGTH_EPS),
    );
    assert_eq!(TAPS, 4);
    let main = MAIN
        .replace("    // LOAD\n", &rows(&|r| format!("    var s{r} = vec2(state[from_ + {}u], state[from_ + {}u]);\n", VALUE * r, VALUE * r + 1)))
        .replace("    // STORE\n", &rows(&|r| format!("    state[to + {}u] = s{r}.x;\n    state[to + {}u] = s{r}.y;\n", VALUE * r, VALUE * r + 1)))
        .replace("    // ASK FIRST\n", &turn(&|a| format!("    var next{a} = raw(min({a}u, last) * ROW, at);\n    var next_v{a} = wide[min({a}u, last) * ROW + at_v];\n")))
        .replace("            // TAKE\n", &turn(&|a| format!("            let p{a} = next{a};\n            let v{a} = next_v{a};\n")))
        .replace("                // ASK\n", &turn(&|a| format!("                next{a} = raw(min(first + {0}u, last) * ROW, at);\n                next_v{a} = wide[min(first + {0}u, last) * ROW + at_v];\n", TURN + a)))
        .replace("                // WRITE\n", &turn(&|a| format!("                out[((first - TURN + {a}u) * HEADS + h) * 64u + half + l % 32u] = vals[{}u + l];\n", 128 * a)))
        .replace(
            "            // CONVOLVE\n",
            &turn(&|a| {
                let [p0, p1, p2, p3] = [0, 1, 2, 3].map(|back| raw("p", a, back));
                let [v0, v1, v2, v3] = [0, 1, 2, 3].map(|back| raw("v", a, back));
                format!(
                    "            {{
                let m = fma(tap3, {p0}, fma(tap2, {p1}, fma(tap1, {p2}, mul4_(tap0, {p3}))));
                let v = select(fma(tap_v.w, {v0}, fma(tap_v.z, {v1}, fma(tap_v.y, {v2}, mul_(tap_v.x, {v3})))), {v0}, of_gate);
                keys[{}u + place] = vec4(silu_(m.x), silu_(m.y), silu_(m.z), silu_(m.w));
                vals[{}u + l] = silu_(v);
            }}
",
                    128 * a,
                    128 * a
                )
            }),
        )
        .replace("            // LEAVE\n", &(1..TAPS).map(|back| format!("            p_{back} = p{0};\n            v_{back} = v{0};\n", TURN - back)).collect::<String>())
        .replace(
            "            // SQUARES\n",
            // Two chains a thread, of a position among the turn's first four and of the one four behind it; both are loaded before either is
            // added up.
            &((0..2)
                .map(|half| format!("            let row{half} = (l / 32u + {}u) * 128u + l % 8u;\n", 4 * half) + &rows(&|r| format!("            let e{half}_{r} = keys[row{half} + {}u][j];\n", 8 * r)))
                .collect::<String>()
                + &(0..2)
                    .map(|half| format!("            var t{half} = 0.0;\n{}            parts[{}u + l] = t{half};\n", rows(&|r| format!("            t{half} = fma(e{half}_{r}, e{half}_{r}, t{half});\n")), 128 * half))
                    .collect::<String>()),
        )
        .replace("            // OF LENGTH 1\n", &(turn(&|a| format!("            let e{a} = keys[{}u + l];\n            let f{a} = scales[{a}];\n", 128 * a)) + &turn(&|a| format!("            keys[{}u + l] = mul4_(e{a}, f{a});\n", 128 * a))))
        .replace("            // PRODUCTS\n", &(rows(&|r| format!("            let k{r} = keys[row + {}u];\n", 8 * r)) + "            var t = vec3<f32>(0.0);\n" + &rows(&|r| format!("            t = fma(select(k{r}.yzz, k{r}.www, asked), select(k{r}.xxy, k{r}.xyz, asked), t);\n"))))
        .replace("            // KEY\n", &rows(&|r| format!("            let k{r} = keys[row + {}u];\n", 8 * r)))
        .replace("            // SUMS\n", &rows(&|r| format!("            s{r} = vec2(decay) * s{r};\n            t0 = fma(k{r}, vec4(s{r}.x), t0);\n            t1 = fma(k{r}, vec4(s{r}.y), t1);\n")))
        .replace("            // UPDATE\n", &rows(&|r| format!("            s{r} = fma(vec2(k{r}.z), vec2(d.z, e.z), fma(vec2(k{r}.y), vec2(d.y, e.y), fma(vec2(k{r}.x), vec2(d.x, e.x), s{r})));\n")));
    [POS, functions::wgsl(), &sizes, &main].concat()
}

/// The walk behind its sizes, without the lines that stand there for each row or position.
const MAIN: &str = r"
@group(0) @binding(1) var<storage, read> wide: array<f32>;         // [row][ROW]
@group(0) @binding(2) var<storage, read> taps: array<vec4<f32>>;   // [channel], the oldest position's first
@group(0) @binding(3) var<storage, read> own: array<f32>;          // a [HEADS], dt [HEADS], norm [HEADS][64]
@group(0) @binding(4) var<storage, read_write> state: array<f32>;  // [copy][HEADS][128][64]
@group(0) @binding(5) var<storage, read_write> window: array<f32>; // [copy][3][CHANNELS]
@group(0) @binding(6) var<storage, read_write> out: array<f32>;    // [row][HEADS][64]

// The first index of most is the position's place in its turn.
var<workgroup> keys: array<vec4<f32>, 1024>; // [8][16][8]: number i of sum e's rows, of the three keys and the query
var<workgroup> vals: array<f32, 1024>;       // [8][4][column]: the three values' numbers and silu(gate), whose place p takes
var<workgroup> rates: array<f32, 32>;        // [8][4]: the updates' strengths and the decay
var<workgroup> parts: array<f32, 256>;       // [8][4][8]: sums of 16 squares
var<workgroup> scales: array<vec4<f32>, 8>;  // what brings the keys and the query to length 1
var<workgroup> pairs: array<vec4<f32>, 128>; // [8][2][8]: sums of 16 products of keys
var<workgroup> cross: array<vec4<f32>, 16>;  // [8][2]: c10, c20, c21; e_0, e_1, e_2
var<workgroup> sums: array<vec4<f32>, 256>;  // [8][column]: sums of 16 rows for a_0, a_1, a_2 and h
var<workgroup> found: array<vec4<f32>, 32>;  // [column]: d0, d1, d2

// Eight sums halved until one is left.
fn halved(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, e: vec4<f32>, f: vec4<f32>, g: vec4<f32>, h: vec4<f32>) -> vec4<f32> {
    return add4_(add4_(add4_(a, e), add4_(c, g)), add4_(add4_(b, f), add4_(d, h)));
}

fn of_parts(i: u32) -> f32 {
    return add_(add_(add_(parts[i], parts[i + 4u]), add_(parts[i + 2u], parts[i + 6u])), add_(add_(parts[i + 1u], parts[i + 5u]), add_(parts[i + 3u], parts[i + 7u])));
}

fn raw(row: u32, at: vec4<u32>) -> vec4<f32> {
    return vec4(wide[row + at.x], wide[row + at.y], wide[row + at.z], wide[row + at.w]);
}

fn before(row: u32, at: vec4<u32>) -> vec4<f32> {
    return vec4(window[row + at.x], window[row + at.y], window[row + at.z], window[row + at.w]);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) l: u32) {
    let h = group.x / 2u;
    let half = (group.x % 2u) * 32u; // the workgroup's first column
    let sum = l / 16u;               // the thread's rows: 16 sum to 16 sum + 15
    let c = 2u * (l % 16u);          // its columns: c and c + 1 of the workgroup's
    let from_ = (pp.copy * HEADS + h) * 8192u + sum * 1024u + half + c;
    // LOAD

    // The channels a thread convolves: number l of the three keys and of the query, and a number of one of the values, or it has
    // one of the gate, which is not convolved.
    let at = vec4(1u, 2u, 3u, 0u) * (HEADS * 128u) + h * 128u + l;
    let place = (l % 16u) * 8u + sum; // where number l of a key lies
    let of_gate = l >= 96u;
    let value = HEADS * 512u + (min(l / 32u, 2u) * HEADS + h) * 64u + half + l % 32u;
    let at_v = select(value, CHANNELS + h * 64u + half + l % 32u, of_gate);
    let rate = CHANNELS + HEADS * (64u + l % 4u) + h;
    let tx = taps[at.x];
    let ty = taps[at.y];
    let tz = taps[at.z];
    let tw = taps[at.w];
    let tap0 = vec4(tx.x, ty.x, tz.x, tw.x);
    let tap1 = vec4(tx.y, ty.y, tz.y, tw.y);
    let tap2 = vec4(tx.z, ty.z, tz.z, tw.z);
    let tap3 = vec4(tx.w, ty.w, tz.w, tw.w);
    let tap_v = taps[value];

    // Raw projections: three positions back, two, one; and those of the turn to come.
    let old = pp.copy * 3u * CHANNELS;
    var p_3 = before(old, at);
    var p_2 = before(old + CHANNELS, at);
    var p_1 = before(old + 2u * CHANNELS, at);
    var v_3 = window[old + value];
    var v_2 = window[old + CHANNELS + value];
    var v_1 = window[old + 2u * CHANNELS + value];
    let last = pp.count - 1u;
    // ASK FIRST
    var next_rate = wide[min(l / 4u, last) * ROW + rate];

    for (var first = 0u; first < pp.count; first += TURN) {
        {
            if (of_gate && first > 0u) {
                // WRITE
            }
            // TAKE
            let x = next_rate;
            // Behind the run's last position stands the last again, of which nothing is used.
            if (first + TURN < pp.count) {
                // ASK
                next_rate = wide[min(first + TURN + l / 4u, last) * ROW + rate];
            }
            // CONVOLVE
            // LEAVE
            if (l < 4u * TURN) {
                if (l % 4u < 3u) {
                    rates[l] = sigmoid_(x);
                } else {
                    rates[l] = fade_(mul_(softplus_(add_(x, own[HEADS + h])), own[h]));
                }
            }
        }
        workgroupBarrier();

        // The lengths of the keys and of the query.
        {
            let j = (l / 8u) % 4u;
            // SQUARES
        }
        workgroupBarrier();
        if (l < 4u * TURN) {
            scales[l / 4u][l % 4u] = rsqrt_(add_(of_parts(8u * l), LENGTH_EPS));
        }
        workgroupBarrier();
        {
            // OF LENGTH 1
        }
        workgroupBarrier();

        // Their products with one another. Every thread has some: the condition only keeps a compiler from working this into what stands
        // around it, with which the whole took 6% longer.
        if (l < 16u * TURN) {
            let row = (l / 16u) * 128u + l % 8u;
            let asked = (l / 8u) % 2u == 1u;
            // PRODUCTS
            pairs[l] = vec4(t, 0.0);
        }
        workgroupBarrier();
        if (l < 2u * TURN) {
            let i = 8u * l;
            cross[l] = halved(pairs[i], pairs[i + 1u], pairs[i + 2u], pairs[i + 3u], pairs[i + 4u], pairs[i + 5u], pairs[i + 6u], pairs[i + 7u]);
        }

        // The walk.
        for (var a = 0u; a < min(TURN, pp.count - first); a++) {
            let row = a * 128u + sum;
            let decay = rates[4u * a + 3u];
            // KEY
            var t0 = vec4<f32>(0.0);
            var t1 = vec4<f32>(0.0);
            // SUMS
            sums[sum * 32u + c] = t0;
            sums[sum * 32u + c + 1u] = t1;
            workgroupBarrier();
            if (l < 32u) {
                let s = halved(sums[l], sums[l + 32u], sums[l + 64u], sums[l + 96u], sums[l + 128u], sums[l + 160u], sums[l + 192u], sums[l + 224u]);
                let i = a * 128u + l;
                let k = cross[2u * a];
                let q = cross[2u * a + 1u];
                let d0 = mul_(rates[4u * a], add_(vals[i], -s.x));
                let d1 = mul_(rates[4u * a + 1u], fma(-k.x, d0, add_(vals[i + 32u], -s.y)));
                let d2 = mul_(rates[4u * a + 2u], fma(-k.z, d1, fma(-k.y, d0, add_(vals[i + 64u], -s.z))));
                found[l] = vec4(d0, d1, d2, 0.0);
                let o = mul_(fma(q.z, d2, fma(q.y, d1, fma(q.x, d0, s.w))), SCALE);
                vals[i + 96u] = mul_(o, vals[i + 96u]);
            }
            workgroupBarrier();
            let d = found[c];
            let e = found[c + 1u];
            // UPDATE
        }
    }

    // What the last turn left, and what stands behind the run.
    if (of_gate) {
        let first = last - last % TURN;
        for (var row = first; row <= last; row++) {
            out[(row * HEADS + h) * 64u + half + l % 32u] = vals[(row - first) * 128u + l];
        }
    }
    let to = (pp.to * HEADS + h) * 8192u + sum * 1024u + half + c;
    // STORE
    for (var i = 0u; i < 3u; i++) {
        let row = (pp.count - 3u + i) * ROW;
        let new_ = (pp.to * 3u + i) * CHANNELS;
        if (!of_gate) {
            window[new_ + value] = wide[row + value];
        }
        if (half == 0u) {
            let p = raw(row, at);
            window[new_ + at.x] = p.x;
            window[new_ + at.y] = p.y;
            window[new_ + at.z] = p.z;
            window[new_ + at.w] = p.w;
        }
    }
}
";

#[cfg(test)]
mod tests {
    use super::super::super::testing::{Room, text_is_sound};
    use super::super::tests::{edges, room};
    use super::super::{delta, groups as short_groups};
    use super::*;
    use crate::nemo::shape::Shape;

    const EPS: f32 = 1e-5;

    #[test]
    fn the_texts_are_sound() {
        for d in [Shape::nano().delta, Shape::small(6).delta] {
            text_is_sound(&long(d));
            text_is_sound(&norms(d, EPS));
        }
    }

    /// The two kernels on the buffers of one that does it all, by `run`.
    fn both(d: Delta, on: &mut Room, run: &mut dyn FnMut(&mut Room, usize, [u32; 3])) {
        run(on, 0, groups(d));
        let mut behind = Room(vec![on.0[0].clone(), on.0[3].clone(), std::mem::take(&mut on.0[6])]);
        run(&mut behind, 1, norm_groups(d, on.0[0][1] as usize));
        on.0[6] = behind.0.pop().unwrap();
    }

    /// Runs of whole turns and of broken ones, from several copies into the next and into the one before, ordinary numbers and those at the
    /// edges.
    fn rooms(d: Delta) -> Vec<Room> {
        let mut all: Vec<Room> = [5, 6, 7, 8, 9, 13, 15, 16, 17, 33].into_iter().enumerate().map(|(i, count)| room(d, count, i % COPIES, 500 + i as u64)).collect();
        all.extend([5, 12, 24].map(|count| edges(d, count, count % COPIES, 600 + count as u64)));
        let back = all.iter().step_by(3).cloned().map(|mut room| {
            room.0[0][3] = (room.0[0][2] + COPIES as u32 - 1) % COPIES as u32;
            room
        });
        let back: Vec<Room> = back.collect();
        all.extend(back);
        all
    }

    #[test]
    fn the_two_kernels_leave_what_the_one_does() {
        for d in [Shape::nano().delta, Shape::small(6).delta, Delta { heads: 3, ..Shape::nano().delta }] {
            let kernels = [long(d), norms(d, EPS)];
            for mut one in rooms(d) {
                let (mut two, told) = (one.clone(), one.0[0].clone());
                one.twin(&delta(d, EPS), short_groups(d));
                both(d, &mut two, &mut |room, kernel, groups| room.twin(&kernels[kernel], groups));
                assert!(one == two, "{told:?}");
            }
        }
    }

    #[test]
    fn the_card_has_the_twins_bits() {
        let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
        for d in [Shape::nano().delta, Shape::small(6).delta, Delta { heads: 3, ..Shape::nano().delta }] {
            let kernels = [long(d), norms(d, EPS)].map(|k| (crate::precise::kernel(&gpu, &k.text, &k.constants, &k.access), k));
            for mut on in rooms(d).into_iter().chain([room(d, 1024, 2, 700)]) {
                let (mut twin, told) = (on.clone(), on.0[0].clone());
                twin.twin(&delta(d, EPS), short_groups(d));
                both(d, &mut on, &mut |room, kernel, groups| room.compiled(&gpu, &kernels[kernel].0, &kernels[kernel].1, groups));
                for (binding, (card, twin)) in on.0.iter().zip(&twin.0).enumerate() {
                    let parted = card.iter().zip(twin).filter(|(card, twin)| card != twin).count();
                    assert_eq!(parted, 0, "words of binding {binding} differ, {told:?}");
                }
            }
        }
    }

    /// The two workgroups of a head may run one long after the other, as they do on a card with room for few: each finds what it reads as it
    /// was before either wrote. So the copy written is never the one read.
    #[test]
    fn a_heads_halves_may_run_one_after_the_other() {
        let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
        let d = Shape::small(6).delta;
        let whole = long(d);
        let halves = [0, 1].map(|half| {
            let begins = "    let h = group.x / 2u;\n";
            assert_eq!(whole.text.matches(begins).count(), 1);
            let text = whole.text.replace(begins, &format!("    if (group.x % 2u != {half}u) {{\n        return;\n    }}\n{begins}"));
            crate::precise::kernel(&gpu, &text, &whole.constants, &whole.access)
        });
        for order in [[0, 1], [1, 0]] {
            let mut on = room(d, 12, 1, 800);
            let mut twin = on.clone();
            twin.twin(&whole, groups(d));
            order.into_iter().for_each(|half| on.compiled(&gpu, &halves[half], &whole, groups(d)));
            assert!(on == twin, "half {} of each head first", order[0]);
        }
    }
}
