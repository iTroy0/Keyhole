//! The Gated DeltaProduct: the convolution of a position's projections with those of the three positions before it, one pass
//! over each head's state a position, the gate and the heads' norm. One kernel walks a run's positions in their order: this one where they
//! are few, `long` where they are more than a pass writes, with the same bits.
//!
//! `Wide`, a row of the block's one input product (`Delta::rows` floats), read from element
//!
//! ```text
//! q [head][key]            0
//! k [update][head][key]    heads * key
//! v [update][head][value]  heads * key * (1 + updates)
//! gate [head][value]       channels
//! beta [update][head]      channels + heads * value
//! alpha [head]             channels + heads * (value + updates)
//! ```
//!
//! The statements, for head h, i a key's element (a row of the state), j a value's (a column); n = 0, 1, 2 the updates:
//!
//! ```text
//! m = fma(C3, p_t, fma(C2, p_t-1, fma(C1, p_t-2, mul(C0, p_t-3))))       a channel's convolution; p is 0 before the text
//! e = silu(m)
//! q^ = mul(e, rsqrt(add(R(e, e), 1e-6)))                                over the head's key;  k^_n the same;  v_n = e
//! b_n = sigmoid(beta_n)      g = fade(mul(softplus(add(alpha, dt)), a))
//! G_ij = mul(g, S_ij)
//! a_n[j] = R(G_.j, k^_n)     h[j] = R(G_.j, q^)
//! c10 = R(k^_1, k^_0)   c20 = R(k^_2, k^_0)   c21 = R(k^_2, k^_1)   e_n = R(q^, k^_n)
//! d0 = mul(b_0, sub(v_0, a_0))
//! d1 = mul(b_1, fma(-c10, d0, sub(v_1, a_1)))
//! d2 = mul(b_2, fma(-c21, d1, fma(-c20, d0, sub(v_2, a_2))))
//! S_ij = fma(k^_2[i], d2[j], fma(k^_1[i], d1[j], fma(k^_0[i], d0[j], G_ij)))
//! o = mul(fma(e_2, d2, fma(e_1, d1, fma(e_0, d0, h))), 1/sqrt(128))
//! p = mul(o, silu(gate))     f = rsqrt(fma(V(p, p), 1/value, eps))      over the head's columns
//! y = mul(mul(p, f), norm)
//! ```
//!
//! It is the three updates of the state in turn, as one pass over it: the same algebra, on the real model's numbers within
//! 2.1e-7 of them.
//!
//! **The walk.** A head's state lies in the registers of its workgroup's 256 threads from the run's first position to its last:
//! a thread has one column and 32 rows, two of the eight sums of order R. So a run of any length has the bits of its positions one
//! by one. What the walk needs of the positions (the convolution, the lengths, the products of keys) is made for four of them at a
//! time, and so are the norms behind it.
//!
//! **The copies.** There are `COPIES` of the state and of the window. The one a run begins from stays as it is. A run shorter than
//! `COPIES` leaves what stands behind each of its positions in the copies that follow, a longer one what stands behind its last in
//! the next copy (`copy_behind`). So a text of which only a short run's first tokens stand goes on from another copy, and nothing
//! is computed again or copied. Of a run that goes through in several turns each reads what the one before it wrote and writes another: the
//! next copy and the one behind that in turns, so that the last leaves its own in the next.

use super::{Access, Bound, Kernel, POS, Pos, sum_r, sum_v};
use crate::functions::{self, fade, hex, rsqrt, sigmoid, silu, softplus};
use crate::nemo::shape::{Delta, TAPS, UPDATES};

pub mod long; // the same for a run of many positions

/// 1/sqrt(128), and the 1e-6 that is added to the SUM of a key's squares, not to their mean.
pub const SCALE: f32 = f32::from_bits(0x3DB5_04F3);
pub const LENGTH_EPS: f32 = f32::from_bits(0x3586_37BD);

/// Copies of the state and of the window: one that a run begins from, and one for each position of the longest run of which it may
/// turn out that only the first tokens stand.
pub const COPIES: usize = 5;

/// `Pos.to` where what stands behind each row is kept, in the copies that follow the one read.
pub const EACH: u32 = u32::MAX;

/// `Pos.to` of a run of `count` positions that begins from `copy`.
pub fn to(copy: usize, count: usize) -> u32 {
    if count < COPIES { EACH } else { ((copy + 1) % COPIES) as u32 }
}

/// The copy that holds what stands behind the first `stand` of a run's `count` positions, where the run began from `copy`. None:
/// it was not kept.
pub fn copy_behind(copy: usize, count: usize, stand: usize) -> Option<usize> {
    match stand {
        0 => Some(copy),
        _ if count < COPIES => Some((copy + stand) % COPIES),
        _ => (stand == count).then_some((copy + 1) % COPIES),
    }
}

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`; `copy` is the copy of the state and the window that is read, `to` says which are written | uniform |
/// | 1 | the block's projections, [row][`Delta::rows`] | read |
/// | 2 | the convolution's taps, [channel][4], the oldest position's first | read |
/// | 3 | `a` [heads], `dt` [heads], `norm` [heads][value], one behind another | read |
/// | 4 | the state, [`COPIES`][head][key][value] | write (read too) |
/// | 5 | the window, [`COPIES`][3 positions, the oldest first][channel]: raw projections | write (read too) |
/// | 6 | the normed heads, [row][head][value] | write |
///
/// Dispatch `groups`.
pub fn delta(d: Delta, eps: f32) -> Kernel {
    use Access::*;
    assert!(d.key == KEY && d.value == VALUE, "order R and the 256 threads are made for heads of {KEY} by {VALUE}");
    Kernel {
        name: format!("delta {} heads {}x{}", d.heads, d.key, d.value),
        text: text(d, eps),
        constants: vec![],
        access: vec![Uniform, Read, Read, Read, Write, Write, Write],
        twin: std::sync::Arc::new(move |b, groups| {
            assert_eq!(groups, self::groups(d), "a workgroup a head");
            crate::cpu::run(d.heads, &|h| walk_fast(b, d, Some(eps), h));
            keep_window(b, d);
        }),
    }
}

/// A head's state: rows, one for each number of a key, and columns, one for each number of a value.
const KEY: usize = 128;
const VALUE: usize = 64;

fn text(d: Delta, eps: f32) -> String {
    // A thread's rows stand in the text one by one, for a driver keeps an array that a loop indexes in memory.
    let rows = |line: &dyn Fn(usize) -> String| (0..KEY / 4).map(line).collect::<String>();
    let sizes = format!(
        "const COPIES = {COPIES}u;\nconst EACH = {EACH}u;\nconst HEADS = {}u;\nconst CHANNELS = {}u;\nconst ROW = {}u;\nconst SCALE = {};\nconst LENGTH_EPS = {};\nconst EPS = {};\n",
        d.heads,
        d.channels(),
        d.rows(),
        hex(SCALE),
        hex(LENGTH_EPS),
        hex(eps)
    );
    let main = MAIN
        .replace("    // LOAD\n", &rows(&|r| format!("    var s{r} = state[from_ + {}u];\n", VALUE * r)))
        .replace("            // SUMS\n", &rows(&|r| format!("            let k{r} = keys[row + {r}u];\n            s{r} = mul_(decay, s{r});\n            t{0} = fma(k{r}, vec4(s{r}), t{0});\n", r / 16)))
        .replace("            // UPDATE\n", &rows(&|r| format!("            s{r} = fma(k{r}.z, d2, fma(k{r}.y, d1, fma(k{r}.x, d0, s{r})));\n")))
        .replace("                // STORE\n", &rows(&|r| format!("                state[to + {}u] = s{r};\n", VALUE * r)));
    format!("{POS}{}{sizes}{main}", functions::wgsl())
}

/// The kernel behind its sizes, without the lines a row.
const MAIN: &str = r"
@group(0) @binding(1) var<storage, read> wide: array<f32>;         // [row][ROW]
@group(0) @binding(2) var<storage, read> taps: array<vec4<f32>>;   // [channel], the oldest position's first
@group(0) @binding(3) var<storage, read> own: array<f32>;          // a [HEADS], dt [HEADS], norm [HEADS][64]
@group(0) @binding(4) var<storage, read_write> state: array<f32>;  // [copy][HEADS][128][64]
@group(0) @binding(5) var<storage, read_write> window: array<f32>; // [copy][3][CHANNELS]
@group(0) @binding(6) var<storage, read_write> out: array<f32>;    // [row][HEADS][64]

// The first index of each is the position's place among the four that are made together.
var<workgroup> keys: array<vec4<f32>, 512>;  // [4][row]: the three keys' numbers and the query's
var<workgroup> vals: array<vec4<f32>, 256>;  // [4][column]: the three values' numbers and silu(gate)
var<workgroup> rates: array<vec4<f32>, 4>;   // the updates' strengths and the decay
var<workgroup> crossed: array<vec4<f32>, 4>; // c10, c20, c21
var<workgroup> asked: array<vec4<f32>, 4>;   // e_0, e_1, e_2
var<workgroup> parts: array<vec4<f32>, 32>;  // [4][8]: sums of 16 rows, later of a norm
var<workgroup> pairs: array<vec4<f32>, 32>;  // [4][8]
var<workgroup> sums: array<vec4<f32>, 1024>; // [2][8][column]: sums of 16 rows for a_0, a_1, a_2 and h; positions take turns
var<workgroup> gated: array<f32, 256>;       // [4][column]: p

// Eight sums halved until one is left.
fn halved(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, e: vec4<f32>, f: vec4<f32>, g: vec4<f32>, h: vec4<f32>) -> vec4<f32> {
    return add4_(add4_(add4_(a, e), add4_(c, g)), add4_(add4_(b, f), add4_(d, h)));
}

fn of_parts(i: u32) -> vec4<f32> {
    return halved(parts[i], parts[i + 1u], parts[i + 2u], parts[i + 3u], parts[i + 4u], parts[i + 5u], parts[i + 6u], parts[i + 7u]);
}

fn of_pairs(i: u32) -> vec4<f32> {
    return halved(pairs[i], pairs[i + 1u], pairs[i + 2u], pairs[i + 3u], pairs[i + 4u], pairs[i + 5u], pairs[i + 6u], pairs[i + 7u]);
}

fn of_sums(i: u32) -> vec4<f32> {
    return halved(sums[i], sums[i + 64u], sums[i + 128u], sums[i + 192u], sums[i + 256u], sums[i + 320u], sums[i + 384u], sums[i + 448u]);
}

// Whether what stands behind the row `row` is kept: behind each, or behind the last; and in which copy.
fn kept(row: u32) -> bool {
    return pp.to == EACH || row + 1u == pp.count;
}

fn copy_behind(row: u32) -> u32 {
    return select(pp.to, (pp.copy + row + 1u) % COPIES, pp.to == EACH);
}

fn raw(row: u32, at: vec4<u32>) -> vec4<f32> {
    return vec4(wide[row + at.x], wide[row + at.y], wide[row + at.z], wide[row + at.w]);
}

fn before(row: u32, at: vec4<u32>) -> vec4<f32> {
    return vec4(window[row + at.x], window[row + at.y], window[row + at.z], window[row + at.w]);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) l: u32) {
    let h = group.x;
    let c = l % 64u; // the thread's column
    let g = l / 64u; // its rows: 32 g to 32 g + 31
    let from_ = (pp.copy * HEADS + h) * 8192u + g * 2048u + c;
    // LOAD

    // The channels a thread convolves, from the run's first position to its last: thread i < 128 number i of the three keys and
    // of the query, thread 128 + j number j of the three values (the fourth is the third again; the gate takes its place).
    let of_keys = l < 128u;
    let convolves = l < 192u;
    var at = vec4(1u, 2u, 3u, 0u) * (HEADS * 128u) + h * 128u + l;
    if (!of_keys) {
        at = vec4(0u, 1u, 2u, 2u) * (HEADS * 64u) + HEADS * 512u + h * 64u + c;
    }
    var p3: vec4<f32>; // the raw projections three positions back, two, one
    var p2: vec4<f32>;
    var p1: vec4<f32>;
    if (convolves) {
        let old = pp.copy * 3u * CHANNELS;
        p3 = before(old, at);
        p2 = before(old + CHANNELS, at);
        p1 = before(old + 2u * CHANNELS, at);
    }

    for (var first = 0u; first < pp.count; first += 4u) {
        let n = min(4u, pp.count - first);
        if (convolves) {
            let tx = taps[at.x];
            let ty = taps[at.y];
            let tz = taps[at.z];
            let tw = taps[at.w];
            for (var a = 0u; a < n; a++) {
                let row = (first + a) * ROW;
                let p0 = raw(row, at);
                var m = fma(vec4(tx.w, ty.w, tz.w, tw.w), p0, fma(vec4(tx.z, ty.z, tz.z, tw.z), p1, fma(vec4(tx.y, ty.y, tz.y, tw.y), p2, mul4_(vec4(tx.x, ty.x, tz.x, tw.x), p3))));
                if (!of_keys) {
                    m.w = wide[row + CHANNELS + h * 64u + c];
                }
                let e = vec4(silu_(m.x), silu_(m.y), silu_(m.z), silu_(m.w));
                if (of_keys) {
                    keys[a * 128u + l] = e;
                } else {
                    vals[a * 64u + c] = e;
                }
                p3 = p2;
                p2 = p1;
                p1 = p0;
                if (kept(first + a)) {
                    let to = copy_behind(first + a) * 3u * CHANNELS;
                    window[to + at.x] = p3.x;
                    window[to + at.y] = p3.y;
                    window[to + at.z] = p3.z;
                    window[to + at.w] = p3.w;
                    window[to + CHANNELS + at.x] = p2.x;
                    window[to + CHANNELS + at.y] = p2.y;
                    window[to + CHANNELS + at.z] = p2.z;
                    window[to + CHANNELS + at.w] = p2.w;
                    window[to + 2u * CHANNELS + at.x] = p1.x;
                    window[to + 2u * CHANNELS + at.y] = p1.y;
                    window[to + 2u * CHANNELS + at.z] = p1.z;
                    window[to + 2u * CHANNELS + at.w] = p1.w;
                }
            }
        } else if (l - 192u < n) {
            let a = l - 192u;
            let row = (first + a) * ROW + CHANNELS + HEADS * 64u;
            let decay = fade_(mul_(softplus_(add_(wide[row + 3u * HEADS + h], own[HEADS + h])), own[h]));
            rates[a] = vec4(sigmoid_(wide[row + h]), sigmoid_(wide[row + HEADS + h]), sigmoid_(wide[row + 2u * HEADS + h]), decay);
        }
        workgroupBarrier();

        // The lengths of the keys and of the query.
        if (l < 8u * n) {
            var t = vec4<f32>(0.0);
            for (var i = 0u; i < 16u; i++) {
                let e = keys[l * 16u + i];
                t = fma(e, e, t);
            }
            parts[l] = t;
        }
        workgroupBarrier();
        if (of_keys) {
            for (var a = 0u; a < n; a++) {
                let s = add4_(of_parts(8u * a), vec4(LENGTH_EPS));
                keys[a * 128u + l] = mul4_(keys[a * 128u + l], vec4(rsqrt_(s.x), rsqrt_(s.y), rsqrt_(s.z), rsqrt_(s.w)));
            }
        }
        workgroupBarrier();

        // Their products with one another.
        if (l < 8u * n) {
            var t = vec4<f32>(0.0);
            var u = vec4<f32>(0.0);
            for (var i = 0u; i < 16u; i++) {
                let k = keys[l * 16u + i];
                t = fma(vec4(k.y, k.z, k.z, 0.0), vec4(k.x, k.x, k.y, 0.0), t);
                u = fma(vec4(k.www, 0.0), vec4(k.xyz, 0.0), u);
            }
            pairs[l] = t;
            parts[l] = u;
        }
        workgroupBarrier();
        if (l < n) {
            crossed[l] = of_pairs(8u * l);
            asked[l] = of_parts(8u * l);
        }

        // The walk. A position's sums lie where the last but one's did, so one barrier a position is enough.
        for (var a = 0u; a < n; a++) {
            let turn = (a & 1u) * 512u + c;
            let decay = rates[a].w;
            let row = a * 128u + g * 32u;
            var t0 = vec4<f32>(0.0);
            var t1 = vec4<f32>(0.0);
            // SUMS
            sums[turn + g * 128u] = t0;
            sums[turn + g * 128u + 64u] = t1;
            workgroupBarrier();
            let s = of_sums(turn);
            let v = vals[a * 64u + c];
            let b = rates[a];
            let k = crossed[a];
            let d0 = mul_(b.x, add_(v.x, -s.x));
            let d1 = mul_(b.y, fma(-k.x, d0, add_(v.y, -s.y)));
            let d2 = mul_(b.z, fma(-k.z, d1, fma(-k.y, d0, add_(v.z, -s.z))));
            // UPDATE
            if (kept(first + a)) {
                let to = (copy_behind(first + a) * HEADS + h) * 8192u + g * 2048u + c;
                // STORE
            }
            if (g == 0u) {
                let e = asked[a];
                let o = mul_(fma(e.z, d2, fma(e.y, d1, fma(e.x, d0, s.w))), SCALE);
                gated[a * 64u + c] = mul_(o, v.w);
            }
        }
        workgroupBarrier();

        // The heads' norms: order V over 64 numbers, whose first halvings add nothing. Two threads a position halve down to eight
        // sums, then a group of 64 threads a position writes its outputs.
        if (l < 2u * n) {
            let i = (l / 2u) * 64u + (l % 2u) * 4u;
            parts[l] = halved(squares(i), squares(i + 8u), squares(i + 16u), squares(i + 24u), squares(i + 32u), squares(i + 40u), squares(i + 48u), squares(i + 56u));
        }
        workgroupBarrier();
        if (g < n) {
            let q = add4_(parts[2u * g], parts[2u * g + 1u]);
            let f = rsqrt_(fma(add_(add_(q.x, q.z), add_(q.y, q.w)), 0.015625, EPS));
            out[((first + g) * HEADS + h) * 64u + c] = mul_(mul_(gated[g * 64u + c], f), own[2u * HEADS + h * 64u + c]);
        }
    }
}

fn squares(i: u32) -> vec4<f32> {
    let p = vec4(gated[i], gated[i + 1u], gated[i + 2u], gated[i + 3u]);
    return fma(p, p, vec4<f32>(0.0));
}
";

/// `walk` compiled for AVX2 and FMA where the processor has them. It is `super::fast` for a body this long: a closure of its
/// length stays a function of its own there, without them, and every fused multiply-add in it a call.
fn walk_fast(b: &Bound, d: Delta, eps: Option<f32>, h: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn with(b: &Bound, d: Delta, eps: Option<f32>, h: usize) {
            walk(b, d, eps, h)
        }
        if crate::simd::simd() >= crate::simd::Simd::Avx2 {
            // Safety: the processor has both.
            return unsafe { with(b, d, eps, h) };
        }
    }
    walk(b, d, eps, h)
}

type State = [[f32; VALUE]; KEY];

/// Head `h` of the twin: its state from the copy read through the run's positions into those that are written, and its outputs, normed
/// where `eps` says so.
#[inline(always)]
fn walk(b: &Bound, d: Delta, eps: Option<f32>, h: usize) {
    let pos = b.pos();
    let (wide, taps, own, window) = (b.f32s(1), b.f32s(2), b.f32s(3), b.f32s(5));
    let (heads, copy, channels) = (d.heads, pos.copy as usize, d.channels());
    let state = |copy: usize| (copy * heads + h) * KEY * VALUE..(copy * heads + h + 1) * KEY * VALUE;
    let mut s: State = [[0.0; VALUE]; KEY];
    // Safety: this task alone has this head's part of the state. The copy read may be the one written, once this slice is gone.
    let old = unsafe { &*b.f32s_mut(4, state(copy)) };
    s.iter_mut().zip(old.chunks_exact(VALUE)).for_each(|(row, old)| row.copy_from_slice(old));

    for t in 0..pos.count as usize {
        let row = &wide[t * d.rows()..][..d.rows()];
        // The raw projections of this position and of the three before it, the oldest first.
        let p: [&[f32]; TAPS] = std::array::from_fn(|i| match (t + i).checked_sub(TAPS - 1) {
            Some(t) => &wide[t * d.rows()..][..channels],
            None => &window[(copy * (TAPS - 1) + t + i) * channels..][..channels],
        });
        let convolved = |c: usize| {
            let tap = &taps[TAPS * c..][..TAPS];
            silu(tap[3].mul_add(p[3][c], tap[2].mul_add(p[2][c], tap[1].mul_add(p[1][c], tap[0] * p[0][c]))))
        };
        let of_length_1 = |first: usize| {
            let e: [f32; KEY] = std::array::from_fn(|i| convolved(first + i));
            let f = rsqrt(sum_r(e.iter().map(|&e| (e, e))) + LENGTH_EPS);
            e.map(|e| e * f)
        };
        let q = of_length_1(h * KEY);
        let k: [[f32; KEY]; UPDATES] = std::array::from_fn(|n| of_length_1((heads * (1 + n) + h) * KEY));
        let v: [[f32; VALUE]; UPDATES] = std::array::from_fn(|n| std::array::from_fn(|j| convolved(heads * KEY * (1 + UPDATES) + (heads * n + h) * VALUE + j)));
        let gate = &row[channels + h * VALUE..][..VALUE];
        let rest = &row[channels + heads * VALUE..];
        let beta: [f32; UPDATES] = std::array::from_fn(|n| sigmoid(rest[heads * n + h]));
        let decay = fade(softplus(rest[heads * UPDATES + h] + own[heads + h]) * own[h]);

        s.iter_mut().flatten().for_each(|s| *s *= decay);
        let [a0, a1, a2] = [0, 1, 2].map(|n| columns_times(&s, &k[n]));
        let read = columns_times(&s, &q);
        let times = |a: &[f32; KEY], b: &[f32; KEY]| sum_r(a.iter().copied().zip(b.iter().copied()));
        let (c10, c20, c21) = (times(&k[1], &k[0]), times(&k[2], &k[0]), times(&k[2], &k[1]));
        let e = [0, 1, 2].map(|n| times(&q, &k[n]));
        let d0: [f32; VALUE] = std::array::from_fn(|j| beta[0] * (v[0][j] - a0[j]));
        let d1: [f32; VALUE] = std::array::from_fn(|j| beta[1] * (-c10).mul_add(d0[j], v[1][j] - a1[j]));
        let d2: [f32; VALUE] = std::array::from_fn(|j| beta[2] * (-c21).mul_add(d1[j], (-c20).mul_add(d0[j], v[2][j] - a2[j])));
        for (i, row) in s.iter_mut().enumerate() {
            for (j, s) in row.iter_mut().enumerate() {
                *s = k[2][i].mul_add(d2[j], k[1][i].mul_add(d1[j], k[0][i].mul_add(d0[j], *s)));
            }
        }
        if let Some(to) = written(&pos, t + 1) {
            // Safety: as above.
            let new = unsafe { b.f32s_mut(4, state(to)) };
            new.chunks_exact_mut(VALUE).zip(&s).for_each(|(new, row)| new.copy_from_slice(row));
        }
        let gated: [f32; VALUE] = std::array::from_fn(|j| e[2].mul_add(d2[j], e[1].mul_add(d1[j], e[0].mul_add(d0[j], read[j]))) * SCALE * silu(gate[j]));
        // Safety: this task alone writes this head's outputs.
        let out = unsafe { b.f32s_mut(6, (t * heads + h) * VALUE..(t * heads + h + 1) * VALUE) };
        out.copy_from_slice(&gated);
        if let Some(eps) = eps {
            normed(out, &own[2 * heads + h * VALUE..][..VALUE], eps);
        }
    }
}

/// A head's outputs at a position, normed: f and y of the statements.
#[inline(always)]
fn normed(p: &mut [f32], norm: &[f32], eps: f32) {
    let f = rsqrt(sum_v(p.iter().map(|&p| (p, p))).mul_add(1.0 / VALUE as f32, eps));
    for (p, n) in p.iter_mut().zip(norm) {
        *p = *p * f * *n;
    }
}

/// Each column of a state times a key, in order R.
#[inline(always)]
fn columns_times(s: &State, k: &[f32; KEY]) -> [f32; VALUE] {
    let mut sums = [[0f32; VALUE]; 8];
    for (i, row) in s.iter().enumerate() {
        for (sum, s) in sums[i / 16].iter_mut().zip(row) {
            *sum = k[i].mul_add(*s, *sum);
        }
    }
    for half in [4, 2, 1] {
        let (low, high) = sums.split_at_mut(half);
        low.iter_mut().zip(high).for_each(|(low, high)| low.iter_mut().zip(high).for_each(|(a, b)| *a += *b));
    }
    sums[0]
}

/// The copy that is written behind the first `stand` rows.
pub(super) fn written(pos: &Pos, stand: usize) -> Option<usize> {
    match pos.to {
        EACH => Some((pos.copy as usize + stand) % COPIES),
        to => (stand == pos.count as usize).then_some(to as usize),
    }
}

/// The windows behind the rows, where they are kept: the raw projections of the last three positions seen, which the first two rows
/// take partly from the window before them.
fn keep_window(b: &Bound, d: Delta) {
    let (pos, channels, held) = (b.pos(), d.channels(), TAPS - 1);
    // Safety: the heads' tasks are done.
    let windows = unsafe { b.f32s_mut(5, 0..COPIES * d.window()) };
    for stand in 1..=pos.count as usize {
        let Some(to) = written(&pos, stand) else { continue };
        // The oldest first: where the copy written is the one read, each comes from behind the place it goes to.
        for i in 0..held {
            let new = to * d.window() + i * channels;
            match (stand + i).checked_sub(held) {
                Some(t) => windows[new..][..channels].copy_from_slice(&b.f32s(1)[t * d.rows()..][..channels]),
                None => windows.copy_within((pos.copy as usize * held + stand + i) * channels..(pos.copy as usize * held + stand + i + 1) * channels, new),
            }
        }
    }
}

/// A workgroup a head; it walks the run's positions.
pub fn groups(d: Delta) -> [u32; 3] {
    [d.heads as u32, 1, 1]
}

#[cfg(test)]
mod tests {
    use super::super::testing::{Room, floats, numbers, same_on_the_card, text_is_sound};
    use super::super::halve;
    use super::*;
    use crate::nemo::shape::Shape;

    const EPS: f32 = 1e-5;

    /// Buffers for `count` positions from copy `copy`: projections of the sizes the model has, decays from none to all, a state and
    /// a window from before, and in the other copies numbers that nothing else makes.
    pub(super) fn room(d: Delta, count: usize, copy: usize, seed: u64) -> Room {
        let h = d.heads;
        let share = |i: usize| i as f32 / (h - 1).max(1) as f32;
        // The file's a goes from -7.4e-6 to -2,549.75 and its dt down to -19.1.
        let a = (0..h).map(|i| -(7.4e-6f32.ln() * (1.0 - share(i)) + 2549.75f32.ln() * share(i)).exp());
        let dt = (0..h).map(|i| -19.1 + 22.0 * (i as f32 * 0.618).fract());
        let own: Vec<f32> = a.chain(dt).chain(numbers(seed + 1, d.inner(), 1.0)).collect();
        let copies = |held: Vec<f32>| {
            let mut all = vec![7e7; COPIES * held.len()];
            all[copy * held.len()..][..held.len()].copy_from_slice(&held);
            all
        };
        let mut state = numbers(seed + 2, d.state(), 0.3);
        state.iter_mut().step_by(97).for_each(|s| *s = 1e-40); // below the smallest normal number
        state.iter_mut().step_by(89).for_each(|s| *s = -0.0);
        let rest = [numbers(seed + 3, count * d.rows(), 5.0), numbers(seed + 4, TAPS * d.channels(), 0.4), own, copies(state), copies(numbers(seed + 5, d.window(), 5.0)), vec![7e7; count * d.inner()]];
        Room::new(Pos { pos: 9, count: count as u32, copy: copy as u32, to: to(copy, count) }, rest.iter().map(|v| floats(v)))
    }

    /// The copy `copy` of binding 4 or 5.
    fn copy_of(room: &Room, binding: usize, copy: usize) -> &[u32] {
        let one = room.0[binding].len() / COPIES;
        &room.0[binding][copy * one..(copy + 1) * one]
    }

    #[test]
    fn the_texts_are_sound() {
        for d in [Shape::nano().delta, Shape::small(6).delta] {
            text_is_sound(&delta(d, EPS));
        }
    }

    /// The three updates one after another, each reading the state the one before it left, in 64-bit arithmetic: the states
    /// [head][value][key] behind the run, the outputs, and the lengths of the queries' raw numbers [position][head].
    fn by_updates(d: Delta, room: &Room) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let f64s = |i: usize| room.f32s(i).iter().map(|&v| v as f64).collect::<Vec<f64>>();
        let (wide, taps, own, state, window) = (f64s(1), f64s(2), f64s(3), f64s(4), f64s(5));
        let (h, dk, dv, count, copy) = (d.heads, d.key, d.value, room.0[0][1] as usize, room.0[0][2] as usize);
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let mut s = vec![0.0; d.state()];
        for (at, s) in s.iter_mut().enumerate() {
            let (head, j, i) = (at / (dk * dv), at / dk % dv, at % dk);
            *s = state[copy * d.state() + (head * dk + i) * dv + j];
        }
        let raw = |t: isize, c: usize| if t < 0 { window[copy * d.window() + (t + 3) as usize * d.channels() + c] } else { wide[t as usize * d.rows() + c] };
        let (mut out, mut lengths) = (vec![], vec![]);
        for t in 0..count {
            let e: Vec<f64> = (0..d.channels()).map(|c| silu((0..4).map(|i| taps[4 * c + i] * raw(t as isize - 3 + i as isize, c)).sum())).collect();
            let rest = &wide[t * d.rows() + d.channels()..(t + 1) * d.rows()];
            for head in 0..h {
                let unit = |first: usize| {
                    let e = &e[first..first + dk];
                    let square = e.iter().map(|e| e * e).sum::<f64>();
                    (e.iter().map(|e| e / (square + 1e-6).sqrt()).collect::<Vec<f64>>(), square.sqrt())
                };
                let (q, length) = unit(dk * head);
                lengths.push(length);
                let s = &mut s[head * dk * dv..(head + 1) * dk * dv];
                let x = rest[h * (dv + 3) + head] + own[h + head];
                let softplus = if x > 0.0 { x + (-x).exp().ln_1p() } else { x.exp().ln_1p() };
                s.iter_mut().for_each(|s| *s *= (softplus * own[head]).exp());
                for n in 0..3 {
                    let k = unit(h * dk * (1 + n) + dk * head).0;
                    let beta = 1.0 / (1.0 + (-rest[h * dv + h * n + head]).exp());
                    for (j, s) in s.chunks_exact_mut(dk).enumerate() {
                        let v = e[h * dk * 4 + dv * (head + h * n) + j];
                        let change = (v - s.iter().zip(&k).map(|(s, k)| s * k).sum::<f64>()) * beta;
                        s.iter_mut().zip(&k).for_each(|(s, k)| *s += k * change);
                    }
                }
                let p: Vec<f64> = s.chunks_exact(dk).enumerate().map(|(j, s)| s.iter().zip(&q).map(|(s, q)| s * q).sum::<f64>() / 128f64.sqrt() * silu(rest[dv * head + j])).collect();
                let f = 1.0 / (p.iter().map(|p| p * p).sum::<f64>() / dv as f64 + 1e-5).sqrt();
                out.extend(p.iter().enumerate().map(|(j, p)| p * f * own[2 * h + dv * head + j]));
            }
        }
        (s, out, lengths)
    }

    /// The length of a difference by the length of what it differs from.
    fn apart(ours: impl Iterator<Item = f32>, right: &[f64]) -> f64 {
        let off: f64 = ours.zip(right).map(|(a, b)| (a as f64 - b).powi(2)).sum();
        (off / right.iter().map(|b| b * b).sum::<f64>()).sqrt()
    }

    #[test]
    fn it_is_the_three_updates_in_turn() {
        let d = Shape::nano().delta;
        let count = 40;
        let mut room = room(d, count, 1, 11);
        // Head 5's query has a length near 1e-3, where the 1e-6 under the root is as much as its square.
        for (binding, row) in [(1, d.rows()), (5, d.channels())] {
            for numbers in room.0[binding].chunks_exact_mut(row) {
                numbers[5 * KEY..6 * KEY].iter_mut().for_each(|w| *w = (f32::from_bits(*w) * 1e-4).to_bits());
            }
        }
        let (state, out, lengths) = by_updates(d, &room);
        let small = (0..count).map(|t| lengths[t * d.heads + 5]).fold((f64::MAX, 0f64), |(a, b), l| (a.min(l), b.max(l)));
        assert!(small.0 > 2e-4 && small.1 < 5e-3, "the small query's length: {small:?}");
        room.twin(&delta(d, EPS), groups(d));
        let (ours, ours_out) = (&room.f32s(4)[copy_behind(1, count, count).unwrap() * d.state()..], room.f32s(6));
        let head = d.key * d.value;
        let of_state = (0..d.heads).map(|h| apart((0..head).map(|at| ours[h * head + at % d.key * d.value + at / d.key]), &state[h * head..(h + 1) * head])).fold(0.0, f64::max);
        let of_out = out.chunks_exact(d.value).zip(ours_out.chunks_exact(d.value)).map(|(right, ours)| apart(ours.iter().copied(), right)).fold(0.0, f64::max);
        eprintln!("the state {of_state:.2e}, the outputs {of_out:.2e} from 64-bit arithmetic, in the worst head");
        assert!(of_state < 2e-6 && of_out < 1e-5, "the state {of_state:.2e}, the outputs {of_out:.2e}");
    }

    #[test]
    fn where_what_stands_behind_a_run_is() {
        for copy in 0..COPIES {
            for count in 1..12 {
                let all: Vec<Option<usize>> = (0..=count).map(|stand| copy_behind(copy, count, stand)).collect();
                assert_eq!(all[0], Some(copy));
                assert!(all[1..].iter().all(|to| *to != Some(copy)), "the copy read is not written: {all:?}");
                let kept = all[1..].iter().filter(|to| to.is_some()).count();
                assert!(all[count].is_some() && kept == if count < COPIES { count } else { 1 }, "{all:?}");
            }
        }
        assert_eq!((copy_behind(3, 4, 2), copy_behind(4, 5, 5), copy_behind(4, 5, 4)), (Some(0), Some(0), None));
    }

    /// Runs of 1 to 9 positions from every copy, by `run`: the outputs of a run are its positions' one by one, each copy of the
    /// state and the window that is written holds the bits the shorter run up to there leaves, and the others are as they were.
    fn every_copy_is_a_shorter_runs(d: Delta, run: &mut dyn FnMut(&mut Room)) {
        const MOST: usize = 9;
        let kernel = delta(d, EPS);
        for copy in 0..COPIES {
            let before = room(d, MOST, copy, 23);
            // Positions `from` to `to` on what `on` holds of the state, from its copy `copy`.
            let part = |on: &Room, from: usize, to: usize, copy: usize| {
                let mut part = on.clone();
                part.0[0] = vec![9 + from as u32, (to - from) as u32, copy as u32, super::to(copy, to - from)];
                part.0[1] = before.0[1][from * d.rows()..to * d.rows()].to_vec();
                part.0[6] = vec![0; (to - from) * d.inner()];
                part
            };
            // Behind each number of positions, one by one on the twin: the state, the window, and all outputs so far.
            let of = |room: &Room, copy: usize| [4, 5].map(|binding| copy_of(room, binding, copy).to_vec());
            let mut behind = vec![of(&before, copy)];
            let (mut one, mut out) = (before.clone(), vec![]);
            for t in 0..MOST {
                one = part(&one, t, t + 1, (copy + t) % COPIES);
                one.twin(&kernel, groups(d));
                behind.push(of(&one, (copy + t + 1) % COPIES));
                out.extend_from_slice(&one.0[6]);
            }
            assert!(behind.windows(2).all(|w| w[0][0] != w[1][0] && w[0][1] != w[1][1]), "every position changes both");
            for count in 1..=MOST {
                let mut ran = part(&before, 0, count, copy);
                run(&mut ran);
                assert!(ran.0[6] == out[..count * d.inner()], "the outputs of {count} from copy {copy}");
                for to in 0..COPIES {
                    // Which of the run's positions this copy stands behind; 0 is the copy read.
                    let stand = (0..=count).find(|&stand| copy_behind(copy, count, stand) == Some(to));
                    let want = stand.map_or_else(|| of(&before, to), |stand| behind[stand].clone());
                    assert!(of(&ran, to) == want, "{count} from copy {copy}: copy {to}, which stands behind {stand:?}");
                }
            }
            // The window is the last three positions' projections.
            for (stand, [_, window]) in behind.iter().enumerate().skip(1) {
                for back in 1..=TAPS - 1 {
                    let kept = &window[(TAPS - 1 - back) * d.channels()..][..d.channels()];
                    let right = if back <= stand { &before.0[1][(stand - back) * d.rows()..][..d.channels()] } else { &behind[0][1][(TAPS - 1 + stand - back) * d.channels()..][..d.channels()] };
                    assert!(kept == right, "{back} back from the end of {stand}");
                }
            }
        }
    }

    #[test]
    fn every_copy_holds_a_shorter_runs_bits() {
        for d in [Shape::nano().delta, Shape::small(6).delta] {
            every_copy_is_a_shorter_runs(d, &mut |room| room.twin(&delta(d, EPS), groups(d)));
        }
    }

    #[test]
    fn every_copy_on_the_card_holds_a_shorter_runs_bits() {
        let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
        for d in [Shape::nano().delta, Shape::small(6).delta] {
            let kernel = delta(d, EPS);
            let pipeline = crate::precise::kernel(&gpu, &kernel.text, &kernel.constants, &kernel.access);
            every_copy_is_a_shorter_runs(d, &mut |room| room.compiled(&gpu, &pipeline, &kernel, groups(d)));
        }
    }

    #[test]
    fn a_key_times_the_columns_is_in_order_r() {
        let s: State = std::array::from_fn(|i| numbers(i as u64 + 1, VALUE, 1.0).try_into().unwrap());
        let k: [f32; KEY] = numbers(500, KEY, 1.0).try_into().unwrap();
        for (j, sum) in columns_times(&s, &k).iter().enumerate() {
            let mut sums: [f32; 8] = std::array::from_fn(|e| (16 * e..16 * e + 16).fold(0.0, |sum, i| k[i].mul_add(s[i][j], sum)));
            assert_eq!(sum.to_bits(), halve(&mut sums).to_bits());
        }
    }

    #[test]
    fn the_card_has_the_twins_bits() {
        for d in [Shape::nano().delta, Shape::small(6).delta] {
            for (seed, count) in [1, 2, 3, 4, 7, 33].into_iter().enumerate() {
                for copy in [seed % COPIES, COPIES - 1] {
                    same_on_the_card(&delta(d, EPS), &room(d, count, copy, 100 + 10 * seed as u64 + copy as u64), groups(d));
                }
            }
        }
    }

    /// `room` with the numbers at the edges: head 0 projects nothing at all, so its keys are zero; head 1's gate lets next to
    /// nothing through, so the norm's eps is all there is; two of three positions have their updates whole or off by their
    /// strengths, and a decay of 0 or of none; and among the projections stand -0.0 and numbers below the smallest normal one.
    pub(super) fn edges(d: Delta, count: usize, copy: usize, seed: u64) -> Room {
        let mut room = room(d, count, copy, seed);
        let (heads, channels) = (d.heads, d.channels());
        for (binding, row) in [(1, d.rows()), (5, channels)] {
            for row in room.0[binding].chunks_exact_mut(row) {
                row.iter_mut().step_by(61).for_each(|w| *w = (-0.0f32).to_bits());
                row.iter_mut().step_by(67).for_each(|w| *w = 3e-41f32.to_bits());
                row[..KEY].fill(0);
                for n in 0..UPDATES {
                    row[heads * KEY * (1 + n)..][..KEY].fill(0);
                    row[heads * (KEY * (1 + UPDATES) + VALUE * n)..][..VALUE].fill(0);
                }
            }
        }
        for (t, row) in room.0[1].chunks_exact_mut(d.rows()).enumerate() {
            let rest = &mut row[channels..];
            rest[VALUE..2 * VALUE].iter_mut().for_each(|w| *w = (f32::from_bits(*w).abs() * -1e-3 - 40.0).to_bits());
            let (strength, input) = [(200f32, 1e8f32), (-200.0, -200.0), (0.0, 0.0)][t % 3];
            for h in (0..heads).filter(|_| t % 3 < 2) {
                (0..UPDATES).for_each(|n| rest[heads * (VALUE + n) + h] = strength.to_bits());
                rest[heads * (VALUE + UPDATES) + h] = input.to_bits();
            }
        }
        room
    }

    #[test]
    fn the_edges_are_right_and_the_cards() {
        for d in [Shape::nano().delta, Shape::small(6).delta] {
            for (count, copy) in [(1, 1), (2, 4), (12, 3)] {
                let mut room = edges(d, count, copy, 300 + count as u64);
                let kernel = delta(d, EPS);
                same_on_the_card(&kernel, &room, groups(d));
                let (_, right, lengths) = by_updates(d, &room);
                assert!(lengths.iter().step_by(d.heads).all(|l| *l < 1e-30), "head 0 asks for nothing");
                room.twin(&kernel, groups(d));
                assert!(room.f32s(4).iter().chain(&room.f32s(6)).all(|v| v.is_finite()));
                for (at, (right, ours)) in right.chunks_exact(VALUE).zip(room.f32s(6).chunks_exact(VALUE)).enumerate() {
                    let largest = right.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
                    let off = right.iter().zip(ours).fold(0.0, |m: f64, (r, o)| m.max((r - *o as f64).abs()));
                    assert!(off <= 1e-5 * largest + 1e-12, "position {} head {}: {off:.2e} of {largest:.2e}", at / d.heads, at % d.heads);
                }
            }
        }
    }

    /// Runs of 1 to 5 positions and of 1,024 from every copy, by `run`, that write what stands behind their last into the copy they read,
    /// or into the next: the same words, and in no other copy a word that was not there.
    fn in_place_is_another_copys(d: Delta, run: &mut dyn FnMut(&mut Room)) {
        for count in [1, 2, 3, 4, 5, 1024] {
            for copy in 0..COPIES {
                let before = room(d, count, copy, 40 + count as u64);
                let next = (copy + 1) % COPIES;
                let [there, over] = [next, copy].map(|to| {
                    let mut ran = before.clone();
                    ran.0[0][3] = to as u32;
                    run(&mut ran);
                    ran
                });
                assert!(there.0[6] == over.0[6], "the outputs of {count} from copy {copy}");
                for binding in [4, 5] {
                    assert!(copy_of(&there, binding, next) == copy_of(&over, binding, copy), "binding {binding} behind {count} from copy {copy}");
                    assert!(copy_of(&over, binding, copy) != copy_of(&before, binding, copy), "it was written");
                    assert!(copy_of(&there, binding, copy) == copy_of(&before, binding, copy), "the copy read stays");
                    assert!((0..COPIES).filter(|&c| c != copy).all(|c| copy_of(&over, binding, c) == copy_of(&before, binding, c)), "no other copy is written");
                }
            }
        }
    }

    #[test]
    fn in_place_or_into_another_copy() {
        for d in [Shape::nano().delta, Shape::small(6).delta] {
            in_place_is_another_copys(d, &mut |room| room.twin(&delta(d, EPS), groups(d)));
        }
    }

    #[test]
    fn in_place_or_into_another_copy_on_the_card() {
        let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
        for d in [Shape::nano().delta, Shape::small(6).delta] {
            let kernel = delta(d, EPS);
            let pipeline = crate::precise::kernel(&gpu, &kernel.text, &kernel.constants, &kernel.access);
            in_place_is_another_copys(d, &mut |room| {
                let mut twin = room.clone();
                twin.twin(&kernel, groups(d));
                room.compiled(&gpu, &pipeline, &kernel, groups(d));
                assert!(*room == twin, "the card has the twin's words");
            });
        }
    }

    /// The card's own state and window handed on from run to run, the copies taking turns: the bits of one long run, whatever
    /// the runs' lengths.
    #[test]
    fn the_cards_runs_have_the_bits_of_one() {
        let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
        let d = Shape::small(6).delta;
        let kernel = delta(d, EPS);
        let lengths = [5, 1, 1, 2, 5, 2, 1, 3, 4, 5, 6, 4, 4, 1, 33, 1, 6, 64, 1, 1024, 1, 4, 70];
        let before = room(d, lengths.iter().sum(), 1, 77);
        same_on_the_card(&kernel, &before, groups(d));
        let mut whole = before.clone();
        whole.card(&gpu, &kernel, groups(d));
        let (mut part, mut at, mut copy, mut out) = (before.clone(), 0, 1, vec![]);
        for count in lengths {
            part.0[0] = vec![at as u32, count as u32, copy as u32, to(copy, count)];
            part.0[1] = before.0[1][at * d.rows()..(at + count) * d.rows()].to_vec();
            part.0[6] = vec![0; count * d.inner()];
            part.card(&gpu, &kernel, groups(d));
            out.extend_from_slice(&part.0[6]);
            (at, copy) = (at + count, copy_behind(copy, count, count).unwrap());
        }
        assert!(out == whole.0[6], "the outputs");
        for binding in [4, 5] {
            assert!(copy_of(&part, binding, copy) == copy_of(&whole, binding, 2), "binding {binding}");
        }
    }
}
