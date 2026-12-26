//! The attention of a position over the keys it reads: all it sees up to `top` positions, else those chosen. Four kernels:
//! the scores, their softmax, the values' weighted sums in four classes, the classes joined.
//!
//! ```text
//! z_i = mul(C(q_h, k_P(i)), 1/sqrt(head))      x_i = exp(sub(z_i, the greatest z))      t = recip(V(x, 1))
//! c_m = the sum over i = m, m + 4, m + 8, ... of x_i v_P(i) by a fused multiply-add from +0        m = 0 .. 3
//! out_h = mul(add(add(c_0, c_2), add(c_1, c_3)), t)
//! ```
//!
//! P(i) is i for a row that sees `top` positions or fewer, whatever the run, else the i-th of its chosen ones. `chosen`
//! says whether the kernel has the binding of the chosen positions: a run whose last row sees no more than `top` has none.
//!
//! The first three have a text for a round of few rows and one for many (`Way`), which leave the same bits.

use super::indexer::{CHAIN, SUM_V, TILE, chains, root, text, turn};
use super::{Access, Bound, Kernel, fast, sum_v};
use crate::functions::{exp, recip};
use crate::nemo::shape::Attention;
use std::sync::Arc;

mod many;

/// Keys a workgroup of `scores` takes, and the classes of a value's sum.
const READ: usize = 64;
pub const CLASSES: usize = 4;

/// The vec4s of a key that a thread of `scores` asks for at once, a line of the card's caches, and the values that one of `values` does.
/// One vec4 after another, the threads of a full card took each other's lines out of the first cache before they had used them: a
/// round of 64 rows took 410 us for 86, one row 10.7 for 9.9 (RX 7900 GRE, `kbench nemo attention`).
const AHEAD: usize = 8;
const VALUES_AHEAD: usize = 16;

/// The rows from which on a round goes `Way::Many`. The four kernels of a round of 1, 4, 16, 24 and 32 rows took 33, 41, 72, 90 and 121 us
/// the one way and 62, 74, 86, 94 and 107 the other (RX 7900 GRE, `kbench nemo attention counts=1,4,16,24,32`, each round's keys not in the cache).
pub const MANY: usize = 28;

/// Which text of a kernel a round takes. Between them the scores lie as the way has them, and all three kernels of a round go one way.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Way {
    Few,
    Many,
}

pub fn way(rows: usize) -> Way {
    if rows < MANY { Way::Few } else { Way::Many }
}

impl Way {
    /// The words of a row's scores. `Many`'s are never fewer.
    pub fn words(self, a: Attention) -> usize {
        a.top * if self == Way::Few { a.queries } else { many::heads(a) }
    }

    /// The workgroups for so many rows of `scores`, `soft` and `values`.
    pub fn score_groups(self, a: Attention, rows: usize) -> [u32; 3] {
        if self == Way::Many { many::score_groups(a, rows) } else { [a.top.div_ceil(READ) as u32, rows as u32, 1] }
    }

    pub fn soft_groups(self, a: Attention, rows: usize) -> [u32; 3] {
        if self == Way::Many { many::soft_groups(a, rows) } else { [a.queries as u32, rows as u32, 1] }
    }

    pub fn value_groups(self, a: Attention, rows: usize) -> [u32; 3] {
        if self == Way::Many { many::value_groups(a, rows) } else { [CLASSES as u32, a.queries.div_ceil(TOGETHER) as u32, rows as u32] }
    }
}

/// The uses of the bindings of `scores` and `values`.
fn access(chosen: bool) -> Vec<Access> {
    use Access::*;
    if chosen { vec![Uniform, Read, Read, Read, Write] } else { vec![Uniform, Read, Read, Write] }
}

/// The binding of the chosen positions with the place of what follows it, and P(i): `at` is the row's first chosen one.
fn places(chosen: bool) -> String {
    let (binding, place, last) = if chosen {
        ("@group(0) @binding(3) var<storage, read> chosen: array<u32>;\n", "if (sees > TOP) { return chosen[row * TOP + i]; }\n    ", 4)
    } else {
        ("", "", 3)
    };
    format!("\n{binding}@group(0) @binding({last}) var<storage, read_write> out: array<OUT>;\nfn place(row: u32, sees: u32, i: u32) -> u32 {{\n    {place}return i;\n}}\n")
}

/// P(i) of a row, for the twins.
fn place(b: &Bound, a: Attention, chosen: bool, row: usize, i: usize) -> usize {
    if chosen && b.pos().pos as usize + row + 1 > a.top { b.u32s(3)[row * a.top + i] as usize } else { i }
}

/// The positions a row reads.
fn reads(b: &Bound, a: Attention, row: usize) -> usize {
    (b.pos().pos as usize + row + 1).min(a.top)
}

/// The sizes that all three texts need; a kernel that needs more adds them, and its name says them.
fn sizes(a: Attention) -> [(&'static str, usize); 2] {
    assert!(a.head % 4 == 0);
    [("QUERIES", a.queries), ("HEAD", a.head)]
}

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the block's projections, [row][`Attention::rows`]: the queries [queries][head] first | read |
/// | 2 | keys, [position][head] | read |
/// | 3 | with `chosen`: the positions chosen, [row][top] | read |
/// | then | scores z, [row][queries][top], or [row][top][queries in whole vec4s] for `Way::Many` | write |
///
/// Dispatch `Way::score_groups`; a group behind what its rows read returns at once.
pub fn scores(a: Attention, chosen: bool, way: Way) -> Kernel {
    if way == Way::Many {
        return many::scores(a, chosen);
    }
    let access = access(chosen);
    assert!(READ == TILE && a.rows() % 4 == 0 && a.head / 4 % AHEAD == 0);
    let by = root(a.head);
    let each = |line: &dyn Fn(usize) -> String| (0..a.queries).map(line).collect::<String>();
    let body = SCORES
        .replace("SUMS\n", &each(&|h| format!("    var d{h} = 0.0;\n")))
        .replace("KEY\n", &(0..AHEAD).map(|e| format!("        let k{e} = keys[at + k + {e}u];\n")).collect::<String>())
        .replace("CHAINS\n", &(0..AHEAD).map(|e| each(&|h| format!("        d{h} = chain(wide[q + {h}u * (HEAD / 4u) + k + {e}u], k{e}, d{h});\n"))).collect::<String>())
        .replace("WRITES\n", &each(&|h| format!("    out[(group.y * QUERIES + {h}u) * TOP + i] = mul_(d{h}, ROOT);\n")));
    let sizes = [&sizes(a)[..], &[("TOP", a.top), ("ROW", a.rows()), ("AHEAD", AHEAD)]].concat();
    let text = text(&sizes, &[("ROOT", by)], &[CHAIN, &places(chosen).replace("OUT", "f32"), &body]);
    let (to, inner) = (access.len() - 1, a.queries * a.head);
    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run((groups[0] * groups[1]) as usize, &|task| {
            let (row, from) = (task / groups[0] as usize, task % groups[0] as usize * READ);
            let n = reads(b, a, row);
            if from >= n {
                return;
            }
            fast(|| {
                let mine = from..n.min(from + READ);
                let mut tile = vec![0f32; a.head * TILE];
                turn(&mut tile, mine.clone().map(|i| &b.f32s(2)[place(b, a, chosen, row, i) * a.head..][..a.head]));
                for (h, q) in b.f32s(1)[row * a.rows()..][..inner].chunks_exact(a.head).enumerate() {
                    let d = chains(q, &tile);
                    let z = (row * a.queries + h) * a.top;
                    // Safety: these places of this row are this task's alone.
                    let out = unsafe { b.f32s_mut(to, z + mine.start..z + mine.end) };
                    out.iter_mut().zip(&d).for_each(|(out, d)| *out = d * by);
                }
            });
        });
    };
    Kernel { name: format!("attend scores {}x{} of {} top {}{}", a.queries, a.head, a.rows(), a.top, if chosen { " chosen" } else { "" }), text, constants: vec![], access, twin: Arc::new(twin) }
}

/// A thread has one key and the sums of all query heads; the queries stand at places that are the same in every thread.
const SCORES: &str = "
@group(0) @binding(1) var<storage, read> wide: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let sees = pp.pos + group.y + 1u;
    let i = group.x * 64u + lane;
    if (i >= min(sees, TOP)) {
        return;
    }
    let at = place(group.y, sees, i) * (HEAD / 4u);
    let q = group.y * (ROW / 4u);
SUMS
    for (var k = 0u; k < HEAD / 4u; k += AHEAD) {
KEY
CHAINS
    }
WRITES
}
";

/// The softmax without its division, in place, and the factor that is left.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | z, then x: as `scores` leaves them | write (read too) |
/// | 2 | t, [row][queries] | write |
///
/// Dispatch `Way::soft_groups`.
pub fn soft(a: Attention, way: Way) -> Kernel {
    use Access::*;
    if way == Way::Many {
        return many::soft(a);
    }
    let text = text(&[("THREADS", 256), ("QUERIES", a.queries), ("TOP", a.top)], &[], &[SUM_V, SOFT]);
    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run((groups[0] * groups[1]) as usize, &|task| {
            let (row, h) = (task / groups[0] as usize, task % groups[0] as usize);
            let at = row * a.queries + h;
            // Safety: this row's head is this task's alone.
            let (x, t) = unsafe { (b.f32s_mut(1, at * a.top..at * a.top + reads(b, a, row)), b.f32s_mut(2, at..at + 1)) };
            fast(|| {
                let most = x.iter().fold(f32::MIN, |m, z| m.max(*z));
                x.iter_mut().for_each(|x| *x = exp(*x - most));
                t[0] = recip(sum_v(x.iter().map(|&x| (x, 1.0))));
            });
        });
    };
    Kernel { name: format!("soft {} top {}", a.queries, a.top), text, constants: vec![], access: vec![Uniform, Write, Write], twin: Arc::new(twin) }
}

/// A thread's four numbers stand in the text one by one: a vector that a loop's counter indexes is what some drivers compute wrong
/// (`crate::unroll`).
const SOFT: &str = "
@group(0) @binding(1) var<storage, read_write> soft: array<f32>;
@group(0) @binding(2) var<storage, read_write> total: array<f32>;
var<workgroup> greatest: array<f32, THREADS>;

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = min(pp.pos + group.y + 1u, TOP);
    let head = group.y * QUERIES + group.x;
    let at = head * TOP;
    var m = -0x1.fffffep127f;
    for (var i = 4u * lane; i < n; i += 4u * THREADS) {
        for (var c = i; c < min(i + 4u, n); c++) {
            m = max(m, soft[at + c]);
        }
    }
    greatest[lane] = m;
    workgroupBarrier();
    for (var half = THREADS / 2u; half > 0u; half /= 2u) {
        if (lane < half) {
            greatest[lane] = max(greatest[lane], greatest[lane + half]);
        }
        workgroupBarrier();
    }
    m = greatest[0];
    var s = vec4<f32>();
    for (var i = 4u * lane; i < n; i += 4u * THREADS) {
        let x0 = exp_(add_(soft[at + i], -m));
        soft[at + i] = x0;
        var x1 = 0.0;
        var x2 = 0.0;
        var x3 = 0.0;
        if (i + 1u < n) {
            x1 = exp_(add_(soft[at + i + 1u], -m));
            soft[at + i + 1u] = x1;
        }
        if (i + 2u < n) {
            x2 = exp_(add_(soft[at + i + 2u], -m));
            soft[at + i + 2u] = x2;
        }
        if (i + 3u < n) {
            x3 = exp_(add_(soft[at + i + 3u], -m));
            soft[at + i + 3u] = x3;
        }
        s = fma(vec4<f32>(x0, x1, x2, x3), vec4<f32>(1.0), s);
    }
    let sum = sum_v(lane, s);
    if (lane == 0u) {
        total[head] = recip_(sum);
    }
}
";

/// Query heads a workgroup of `values` takes.
const TOGETHER: usize = 4;

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | x, as `soft` leaves them | read |
/// | 2 | values, [position][head] | read |
/// | 3 | with `chosen`: the positions chosen, [row][top] | read |
/// | then | c, [row][queries][CLASSES][head] | write |
///
/// Dispatch `Way::value_groups`.
pub fn values(a: Attention, chosen: bool, way: Way) -> Kernel {
    if way == Way::Many {
        return many::values(a, chosen);
    }
    let access = access(chosen);
    let together = TOGETHER.min(a.queries);
    assert!(a.queries % together == 0 && a.head <= 4 * 64, "whole groups of heads, a thread for each vec4 of a value");
    let each = |line: &dyn Fn(usize) -> String| (0..together).map(line).collect::<String>();
    let per = a.top.div_ceil(CLASSES);
    let line = |n: usize, line: &dyn Fn(usize) -> String| (0..n).map(line).collect::<String>();
    // A thread's part of the class's shares and places, all asked for at once; one past the last is the last again, and not used.
    let rounds = per.div_ceil(64);
    let mut first = line(rounds, &|r| format!("    let k{r} = lane + {}u;\n    let i{r} = min(group.x + k{r} * CLASSES, n - 1u);\n", 64 * r));
    first += &line(rounds, &|r| if chosen { format!("    let p{r} = place(group.z, sees, i{r});\n") } else { format!("    let p{r} = i{r};\n") });
    first += &line(rounds, &|r| each(&|h| format!("    let x{h}_{r} = soft[x + {h}u * TOP + i{r}];\n")));
    first += &line(rounds, &|r| format!("    if (k{r} < PER) {{\n        places[k{r}] = p{r};\n{}    }}\n", each(&|h| format!("        shares[{h}u * PER + k{r}] = x{h}_{r};\n"))));
    let whole = line(VALUES_AHEAD, &|k| format!("            let v{k} = values[places[k + {k}u] * (HEAD / 4u) + lane];\n")) + &line(VALUES_AHEAD, &|k| each(&|h| format!("            c{h} = fma(vec4<f32>(shares[{h}u * PER + k + {k}u]), v{k}, c{h});\n")));
    // The last round has fewer.
    let rest = line(VALUES_AHEAD - 1, &|j| format!("        let j{j} = min(k + {j}u, count - 1u);\n        let v{j} = values[places[j{j}] * (HEAD / 4u) + lane];\n"))
        + &line(VALUES_AHEAD - 1, &|j| each(&|h| format!("        c{h} = select(c{h}, fma(vec4<f32>(shares[{h}u * PER + j{j}]), v{j}, c{h}), k + {j}u < count);\n")));
    let body = VALUES
        .replace("SUMS\n", &each(&|h| format!("    var c{h} = vec4<f32>();\n")))
        .replace("FIRST\n", &first)
        .replace("WHOLE\n", &whole)
        .replace("REST\n", &rest)
        .replace("AHEAD", &VALUES_AHEAD.to_string())
        .replace("WRITES\n", &each(&|h| format!("    out[((first + {h}u) * CLASSES + group.x) * (HEAD / 4u) + lane] = c{h};\n")));
    let sizes = [&sizes(a)[..], &[("TOP", a.top), ("CLASSES", CLASSES), ("TOGETHER", together), ("PER", per)]].concat();
    let text = text(&sizes, &[], &[&places(chosen).replace("OUT", "vec4<f32>"), &body]);
    let to = access.len() - 1;
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let [classes, some, rows] = groups.map(|g| g as usize);
        crate::cpu::run(classes * some * rows, &|task| {
            let (class, row) = (task % classes, task / classes / some);
            let first = row * a.queries + task / classes % some * together;
            fast(|| {
                for head in first..first + together {
                    let x = &b.f32s(1)[head * a.top..][..a.top];
                    let at = (head * CLASSES + class) * a.head;
                    // Safety: this head's class is this task's alone.
                    let c = unsafe { b.f32s_mut(to, at..at + a.head) };
                    c.fill(0.0);
                    for i in (class..reads(b, a, row)).step_by(CLASSES) {
                        let v = &b.f32s(2)[place(b, a, chosen, row, i) * a.head..][..a.head];
                        c.iter_mut().zip(v).for_each(|(c, v)| *c = x[i].mul_add(*v, *c));
                    }
                }
            });
        });
    };
    Kernel { name: format!("values {}x{} top {}{}", a.queries, a.head, a.top, if chosen { " chosen" } else { "" }), text, constants: vec![], access, twin: Arc::new(twin) }
}

/// The class's positions and shares come into workgroup memory first, each thread bringing a part; then a thread has only the values
/// to wait for, and asks for the next ones all at once. One after another, each a read of the position, then one of its value, took
/// 150 us for 17 where 2,048 are chosen (RX 7900 GRE).
const VALUES: &str = "
@group(0) @binding(1) var<storage, read> soft: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<vec4<f32>>;

var<workgroup> places: array<u32, PER>;             // of the class's positions, in their order
var<workgroup> shares: array<f32, TOGETHER * PER>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let sees = pp.pos + group.z + 1u;
    let n = min(sees, TOP);
    let first = group.z * QUERIES + group.y * TOGETHER;
    let x = first * TOP;
FIRST
    workgroupBarrier();
    if (lane >= HEAD / 4u) {
        return;
    }
    let count = (n + CLASSES - 1u - group.x) / CLASSES; // the class's positions
SUMS
    var k = 0u;
    for (; k + AHEADu <= count; k += AHEADu) {
WHOLE
    }
    if (k < count) {
REST
    }
WRITES
}
";

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | c, [row][queries][CLASSES][head] | read |
/// | 2 | t, [row][queries] | read |
/// | 3 | out, [row][queries][head] | write |
///
/// Dispatch (rows, 1, 1).
pub fn join(a: Attention) -> Kernel {
    use Access::*;
    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run(groups[0] as usize * a.queries, &|head| {
            let c = &b.f32s(1)[head * CLASSES * a.head..][..CLASSES * a.head];
            let t = b.f32s(2)[head];
            // Safety: each task writes its own head.
            let out = unsafe { b.f32s_mut(3, head * a.head..(head + 1) * a.head) };
            fast(|| {
                for (i, out) in out.iter_mut().enumerate() {
                    let c = |m: usize| c[m * a.head + i];
                    *out = ((c(0) + c(2)) + (c(1) + c(3))) * t;
                }
            });
        });
    };
    Kernel { name: format!("join {}x{}", a.queries, a.head), text: text(&sizes(a), &[], &[JOIN]), constants: vec![], access: vec![Uniform, Read, Read, Write], twin: Arc::new(twin) }
}

const JOIN: &str = "
@group(0) @binding(1) var<storage, read> classes: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> total: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let each = HEAD / 4u;
    for (var v = lane; v < QUERIES * each; v += 256u) {
        let head = group.x * QUERIES + v / each;
        let at = head * 4u * each + v % each;
        let c0 = classes[at];
        let c1 = classes[at + each];
        let c2 = classes[at + 2u * each];
        let c3 = classes[at + 3u * each];
        let t = total[head];
        out[head * each + v % each] = vec4<f32>(
            mul_(add_(add_(c0.x, c2.x), add_(c1.x, c3.x)), t),
            mul_(add_(add_(c0.y, c2.y), add_(c1.y, c3.y)), t),
            mul_(add_(add_(c0.z, c2.z), add_(c1.z, c3.z)), t),
            mul_(add_(add_(c0.w, c2.w), add_(c1.w, c3.w)), t),
        );
    }
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::shape::Shape;
    use crate::nemo_kernels::indexer::tests::{each_row_alone, near, row, shapes};
    use crate::nemo_kernels::testing::{Room, floats, numbers, same_on_the_card, text_is_sound};

    const WAYS: [Way; 2] = [Way::Few, Way::Many];

    /// All kernels: both ways of the first three.
    fn all(a: Attention) -> Vec<Kernel> {
        let of = |way| [scores(a, false, way), scores(a, true, way), soft(a, way), values(a, false, way), values(a, true, way)];
        WAYS.into_iter().flat_map(of).chain([join(a)]).collect()
    }

    /// For each row `top` rising positions among those it sees, its own the last; 9,999,999 where it sees no more than `top`,
    /// which must not be read.
    fn choices(a: Attention, pos: usize, rows: usize) -> Vec<u32> {
        let of = |r: usize| (0..a.top).map(move |i| if pos + r + 1 > a.top { ((i + 1) * (pos + r + 1) / a.top - 1) as u32 } else { 9_999_999 });
        (0..rows).flat_map(of).collect()
    }

    /// The buffers of `scores` with nothing written yet.
    fn scores_room(a: Attention, chosen: bool, way: Way, ctx: usize, pos: usize, rows: usize) -> Room {
        let mut rest = vec![floats(&numbers(1, rows * a.rows(), 1.0)), floats(&numbers(2, ctx * a.head, 1.0))];
        rest.extend(chosen.then(|| choices(a, pos, rows)));
        rest.push(vec![7; rows * way.words(a)]);
        Room::new(row(pos, rows), rest)
    }

    fn values_room(a: Attention, chosen: bool, ctx: usize, pos: usize, rows: usize, soft: Vec<u32>) -> Room {
        let mut rest = vec![soft, floats(&numbers(3, ctx * a.head, 1.0))];
        rest.extend(chosen.then(|| choices(a, pos, rows)));
        rest.push(vec![7; rows * a.queries * CLASSES * a.head]);
        Room::new(row(pos, rows), rest)
    }

    #[test]
    fn texts() {
        for a in shapes() {
            for kernel in all(a) {
                text_is_sound(&kernel);
            }
        }
    }

    /// A plan keeps one kernel of a name, so two of one name must have one text, whatever the size that parts them.
    #[test]
    fn a_name_has_one_text() {
        let a = Shape::nano().attention;
        for other in [Attention { queries: 8, ..a }, Attention { head: 128, ..a }, Attention { idx_heads: 2, ..a }, Attention { idx_key: 64, ..a }, Attention { top: 8, ..a }] {
            for (one, two) in all(a).iter().zip(&all(other)) {
                assert_eq!(one.name == two.name, one.text == two.text, "{} and {}", one.name, two.name);
            }
        }
    }

    /// Both ways against the attention in 64 bits, and against each other.
    fn against_64_bits(a: Attention, chosen: bool, ctx: usize, pos: usize, rows: usize) {
        let [few, many] = WAYS.map(|way| one_way_against_64_bits(a, chosen, way, ctx, pos, rows));
        assert!(few == many, "both ways leave the same bits: {a:?}, {chosen}, {rows} rows from {pos}");
    }

    /// The four kernels one behind another against the attention in 64 bits, and a run against its rows one by one. What they leave.
    fn one_way_against_64_bits(a: Attention, chosen: bool, way: Way, ctx: usize, pos: usize, rows: usize) -> Vec<u32> {
        let (z_row, c_row) = (way.words(a), a.queries * CLASSES * a.head);
        let strides = |first: usize, last: usize| if chosen { vec![first, 0, a.top, last] } else { vec![first, 0, last] };
        let kernel = scores(a, chosen, way);
        let first = scores_room(a, chosen, way, ctx, pos, rows);
        let z = each_row_alone(&kernel, &kernel, &first, &|n| way.score_groups(a, n), &strides(a.rows(), z_row)).0.pop().unwrap();
        for r in 0..rows {
            let n = (pos + r + 1).min(a.top);
            let z = &z[r * z_row..][..z_row];
            let untouched = if way == Way::Few { z.chunks(a.top).all(|z| z[n..].iter().all(|v| *v == 7)) } else { z[n * (z_row / a.top)..].iter().all(|v| *v == 7) };
            assert!(untouched, "nothing behind what the row reads");
        }
        let kernel = soft(a, way);
        let softened = each_row_alone(&kernel, &kernel, &Room::new(row(pos, rows), [z, vec![7; rows * a.queries]]), &|n| way.soft_groups(a, n), &[z_row, a.queries]);
        let kernel = values(a, chosen, way);
        let second = values_room(a, chosen, ctx, pos, rows, softened.0[1].clone());
        let classes = each_row_alone(&kernel, &kernel, &second, &|n| way.value_groups(a, n), &strides(z_row, c_row)).0.pop().unwrap();
        let kernel = join(a);
        let last = Room::new(row(pos, rows), [classes, softened.0[2].clone(), vec![7; rows * a.inner()]]);
        let out = each_row_alone(&kernel, &kernel, &last, &|n| [n as u32, 1, 1], &[c_row, a.queries, a.inner()]);
        let bits = out.0[3].clone();
        let out = out.f32s(3);

        let (wide, keys, v) = (first.f32s(1), first.f32s(2), second.f32s(2));
        let choices = choices(a, pos, rows);
        for r in 0..rows {
            let sees = pos + r + 1;
            let read: Vec<usize> = if sees > a.top { choices[r * a.top..][..a.top].iter().map(|p| *p as usize).collect() } else { (0..sees).collect() };
            for h in 0..a.queries {
                let q = &wide[r * a.rows() + h * a.head..][..a.head];
                let e: Vec<f64> = read.iter().map(|p| (q.iter().zip(&keys[p * a.head..]).map(|(q, k)| *q as f64 * *k as f64).sum::<f64>() / (a.head as f64).sqrt()).exp()).collect();
                let sum: f64 = e.iter().sum();
                let mut want = vec![0f64; a.head];
                for (e, p) in e.iter().zip(&read) {
                    want.iter_mut().zip(&v[p * a.head..]).for_each(|(w, v)| *w += e / sum * *v as f64);
                }
                near(&out[(r * a.queries + h) * a.head..][..a.head], &want, 3e-6);
            }
        }
        bits
    }

    #[test]
    fn the_attention_in_64_bits() {
        let [nano, six, hundred] = shapes();
        against_64_bits(nano, false, 80, 0, 3);
        against_64_bits(nano, true, 2060, 2046, 3); // rows that see 2,047, 2,048 and 2,049
        for a in [six, hundred] {
            against_64_bits(a, false, 192, 0, a.top);
            against_64_bits(a, true, 192, a.top - 3, 9);
            against_64_bits(a, true, 192, 150, 2);
        }
        against_64_bits(hundred, false, 192, 61, 6); // beside the edge of a workgroup's 64 keys
        // Every number of query heads that a file may have, also where no eight of them make a workgroup.
        for queries in [1, 3, 4, 8, 12, 20] {
            against_64_bits(Attention { queries, ..six }, true, 192, six.top - 3, 5);
        }
    }

    /// The greatest score's exponential is 1, one far below it 0, and the factor is one over their sum.
    #[test]
    fn a_softmax_by_hand() {
        let a = Shape::small(6).attention;
        let z = [-200.0, 5.0, 5.0, -90.0, 7.0, 7.0, 3.0, 3.0, 3.0, 3.0, 7.0, 7.0];
        let mut room = Room::new(row(3, 1), [floats(&z), vec![7; 2]]);
        room.twin(&soft(a, Way::Few), [2, 1, 1]);
        assert_eq!(room.f32s(1), [0.0, 1.0, 1.0, 0.0, 7.0, 7.0, 1.0, 1.0, 1.0, 1.0, 7.0, 7.0]);
        assert_eq!(room.f32s(2), [0.5, 0.25]);
        // By position, two heads that are not there beside the two that are.
        let turned: Vec<f32> = (0..6).flat_map(|i| [z[i], z[6 + i], 0.0, 0.0]).collect();
        let mut by_position = Room::new(row(3, 1), [floats(&turned), vec![7; 2]]);
        by_position.twin(&soft(a, Way::Many), Way::Many.soft_groups(a, 1));
        let x = by_position.f32s(1);
        assert_eq!((0..2).flat_map(|h| (0..6).map(move |i| (i, h))).map(|(i, h)| x[4 * i + h]).collect::<Vec<_>>(), room.f32s(1));
        assert_eq!(by_position.f32s(2), [0.5, 0.25]);
    }

    #[test]
    fn the_card() {
        let nano = Shape::nano().attention;
        let mut cases = vec![(nano, false, 4096, 0, 64), (nano, false, 4096, 250, 64), (nano, false, 4096, 1000, 8), (nano, false, 4096, 2047, 1), (nano, true, 4096, 2030, 64), (nano, true, 4096, 2045, 8)];
        for rows in [1, 8, 64] {
            cases.extend([4096, 32_768].map(|ctx| (nano, true, ctx, ctx - rows, rows)));
        }
        for a in [Shape::small(6).attention, Shape::small(100).attention] {
            cases.extend([(a, true, 192, a.top - 2, 64), (a, true, 192, 184, 8), (a, false, 192, 0, a.top)]);
        }
        cases.push((Attention { queries: 12, ..Shape::small(100).attention }, true, 192, 98, 5));
        for (a, chosen, ctx, pos, rows) in cases {
            for way in WAYS {
                same_on_the_card(&scores(a, chosen, way), &scores_room(a, chosen, way, ctx, pos, rows), way.score_groups(a, rows));
                // Scores from far below the greatest to beside it.
                let z = Room::new(row(pos, rows), [floats(&numbers(4, rows * way.words(a), 30.0)), vec![7; rows * a.queries]]);
                same_on_the_card(&soft(a, way), &z, way.soft_groups(a, rows));
                let x: Vec<f32> = numbers(5, rows * way.words(a), 0.5).iter().map(|v| v.abs()).collect();
                same_on_the_card(&values(a, chosen, way), &values_room(a, chosen, ctx, pos, rows, floats(&x)), way.value_groups(a, rows));
            }
            let classes = floats(&numbers(6, rows * a.inner() * CLASSES, 20.0));
            same_on_the_card(&join(a), &Room::new(row(pos, rows), [classes, floats(&numbers(7, rows * a.queries, 0.1)), vec![7; rows * a.inner()]]), [rows as u32, 1, 1]);
        }
    }
}
