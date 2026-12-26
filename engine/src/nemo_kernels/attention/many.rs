//! The attention's scores, softmax and sums of values for a round of many rows (`Way::Many`). The sums and their orders are those of
//! the kernels for few rows; what differs is where the scores lie and which thread computes what:
//!
//! - A row's scores lie by position, [top][heads], the heads filled up to whole vec4s (`heads`): what a position's key and value are
//!   used with stands side by side. The softmax then reads whole cache lines, and the sums of values take their shares from
//!   buffers at places that are the same in every thread of a subgroup, not out of workgroup memory.
//! - A thread of `scores` has the keys that two neighbouring rows read at the same place of their lists. The two choose nearly the
//!   same positions, so that most of the second's lines are in the card's first cache.
//!
//! In a long run every kernel here waits for the card's caches rather than for its arithmetic, and few large workgroups read less
//! than many small ones. With few rows it is the other way round: a card that is not full takes the time of its longest thread.
//!
//! A round of 64 rows that choose 2,048 of some 6,000 positions, us (RX 7900 GRE, `kbench nemo attention`; before, both ways were one):
//!
//! | | before | `Way::Few` | `Way::Many` |
//! |---|---|---|---|
//! | scores | 410 | 86 | 65 |
//! | softmax | 36 | 36 | 19 |
//! | sums of values | 100 | 100 | 50 |
//! | the four with `join`, one behind another | 552 | 228 | 138 |

use super::*;

/// Rows and keys that a workgroup of `scores` takes.
pub const ROWS: usize = 2;
pub const KEYS: usize = 128;

/// Query heads that a workgroup of `values` takes, where the heads are a multiple of so many.
const TOGETHER: usize = 8;
/// Threads of a workgroup of `soft`.
const THREADS: usize = 256;

/// A row's heads in whole vec4s: those that are not there have scores of 0.
pub fn heads(a: Attention) -> usize {
    a.queries.next_multiple_of(4)
}

/// The query heads of a workgroup of `values`, and the vec4s of heads of one of `soft`.
fn together(a: Attention) -> (usize, usize) {
    assert!(a.queries % 4 == 0 || a.queries < 4, "whole groups of heads");
    let by = if a.queries % TOGETHER == 0 { TOGETHER } else { a.queries.min(4) };
    (by, by.div_ceil(4))
}

pub fn score_groups(a: Attention, rows: usize) -> [u32; 3] {
    [a.top.div_ceil(KEYS) as u32, rows.div_ceil(ROWS) as u32, 1]
}

pub fn soft_groups(a: Attention, rows: usize) -> [u32; 3] {
    [(heads(a) / 4 / together(a).1) as u32, rows as u32, 1]
}

pub fn value_groups(a: Attention, rows: usize) -> [u32; 3] {
    [CLASSES as u32, (a.queries / together(a).0) as u32, rows as u32]
}

fn lines(n: usize, line: &dyn Fn(usize) -> String) -> String {
    (0..n).map(line).collect()
}

pub fn scores(a: Attention, chosen: bool) -> Kernel {
    let access = access(chosen);
    assert!(KEYS % TILE == 0 && a.rows() % 4 == 0 && a.head / 4 % AHEAD == 0);
    let by = root(a.head);
    let first = lines(ROWS, &|r| {
        format!("    let row{r} = min(first + {r}u, pp.count - 1u);\n    let sees{r} = pp.pos + row{r} + 1u;\n    let at{r} = place(row{r}, sees{r}, min(i, min(sees{r}, TOP) - 1u)) * (HEAD / 4u);\n    let q{r} = row{r} * (ROW / 4u);\n")
            + &lines(a.queries, &|h| format!("    var d{r}_{h} = 0.0;\n"))
    });
    let keys = lines(ROWS, &|r| lines(AHEAD, &|e| format!("        let k{r}_{e} = keys[at{r} + k + {e}u];\n")));
    let chains_ = lines(ROWS, &|r| lines(AHEAD, &|e| lines(a.queries, &|h| format!("        d{r}_{h} = chain(wide[q{r} + {h}u * (HEAD / 4u) + k + {e}u], k{r}_{e}, d{r}_{h});\n"))));
    let z = |r: usize, h: usize| if h < a.queries { format!("mul_(d{r}_{h}, ROOT)") } else { "0.0".to_string() };
    let four = |r: usize, v: usize| (4 * v..4 * v + 4).map(|h| z(r, h)).collect::<Vec<_>>().join(", ");
    let writes = lines(ROWS, &|r| format!("    if (first + {r}u < pp.count && i < min(sees{r}, TOP)) {{\n{}    }}\n", lines(heads(a) / 4, &|v| format!("        out[(row{r} * TOP + i) * HEADS + {v}u] = vec4<f32>({});\n", four(r, v)))));
    let body = SCORES.replace("FIRST\n", &first).replace("NEXT\n", &(keys + &chains_)).replace("WRITES\n", &writes);
    let sizes = [&sizes(a)[..], &[("TOP", a.top), ("ROW", a.rows()), ("HEADS", heads(a) / 4), ("ROWS", ROWS), ("KEYS", KEYS), ("AHEAD", AHEAD)]].concat();
    let text = text(&sizes, &[("ROOT", by)], &[CHAIN, &places(chosen).replace("OUT", "vec4<f32>"), &body]);
    let (to, inner, wide) = (access.len() - 1, a.queries * a.head, heads(a));
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let rows = (groups[1] as usize * ROWS).min(b.pos().count as usize);
        let tiles = groups[0] as usize * (KEYS / TILE);
        crate::cpu::run(rows * tiles, &|task| {
            let (row, from) = (task / tiles, task % tiles * TILE);
            let n = reads(b, a, row);
            if from >= n {
                return;
            }
            fast(|| {
                let mine = from..n.min(from + TILE);
                let mut tile = vec![0f32; a.head * TILE];
                turn(&mut tile, mine.clone().map(|i| &b.f32s(2)[place(b, a, chosen, row, i) * a.head..][..a.head]));
                // Safety: these places of this row are this task's alone.
                let out = unsafe { b.f32s_mut(to, (row * a.top + mine.start) * wide..(row * a.top + mine.end) * wide) };
                out.fill(0.0);
                for (h, q) in b.f32s(1)[row * a.rows()..][..inner].chunks_exact(a.head).enumerate() {
                    let d = chains(q, &tile);
                    out.chunks_exact_mut(wide).zip(&d).for_each(|(out, d)| out[h] = d * by);
                }
            });
        });
    };
    Kernel { name: format!("attend scores {}x{} of {} top {}{} many", a.queries, a.head, a.rows(), a.top, if chosen { " chosen" } else { "" }), text, constants: vec![], access, twin: Arc::new(twin) }
}

/// A row or a key past the last is the last again, and not written.
const SCORES: &str = "
@group(0) @binding(1) var<storage, read> wide: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;

@compute @workgroup_size(KEYS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * KEYS + lane;
    let first = group.y * ROWS;
    if (first >= pp.count || i >= min(pp.pos + min(first + ROWS, pp.count), TOP)) {
        return;
    }
FIRST
    for (var k = 0u; k < HEAD / 4u; k += AHEAD) {
NEXT
    }
WRITES
}
";

pub fn soft(a: Attention) -> Kernel {
    use Access::*;
    let (wide, vecs) = (heads(a), together(a).1);
    let each = |line: &dyn Fn(usize) -> String| lines(vecs, line);
    let numbers = a.top.div_ceil(THREADS);
    let first = lines(numbers, &|j| format!("    let i{j} = min(lane + {}u, n - 1u) * HEADS;\n", j * THREADS)) + &lines(numbers, &|j| each(&|v| format!("    let z{j}_{v} = soft[at + i{j} + {v}u];\n")));
    let greatest = each(&|v| format!("    var m{v} = vec4<f32>(-0x1.fffffep127f);\n"))
        + &lines(numbers, &|j| format!("    if (lane + {}u < n) {{\n{}    }}\n", j * THREADS, each(&|v| format!("        m{v} = max(m{v}, z{j}_{v});\n"))));
    // Four threads' numbers at a time through workgroup memory: a thread's own and those half and a quarter of the threads behind it.
    let joined = |values: &str, by: &str| {
        let mut b = each(&|v| format!("    parts[lane * VECS + {v}u] = {values}{v};\n"));
        let mut left = THREADS / 4;
        while left > 0 {
            let part = |n: usize, v: usize| format!("parts[(lane + {n}u) * VECS + {v}u]");
            b += &format!("    workgroupBarrier();\n    if (lane < {left}u) {{\n{}    }}\n", each(&|v| format!("        parts[lane * VECS + {v}u] = {by}({by}({}, {}), {by}({}, {}));\n", part(0, v), part(2 * left, v), part(left, v), part(3 * left, v))));
            left /= 4;
        }
        b + "    workgroupBarrier();\n"
    };
    let sums = lines(4, &|s| each(&|v| format!("    var s{s}_{v} = vec4<f32>();\n")))
        + &lines(numbers, &|j| {
            format!("    if (lane + {}u < n) {{\n{}    }}\n", j * THREADS, each(&|v| format!("        let x{v} = exp4(add4_(z{j}_{v}, -m{v}));\n        soft[at + i{j} + {v}u] = x{v};\n        s{0}_{v} = fma(x{v}, vec4<f32>(1.0), s{0}_{v});\n", j % 4)))
        })
        + &each(&|v| format!("    let t{v} = add4_(add4_(s0_{v}, s2_{v}), add4_(s1_{v}, s3_{v}));\n"));
    let writes = lines((4 * vecs).min(a.queries), &|h| format!("        total[group.y * QUERIES + group.x * (4u * VECS) + {h}u] = recip_(parts[{}].{});\n", h / 4, ["x", "y", "z", "w"][h % 4]));
    let body = SOFT
        .replace("FIRST\n", &first)
        .replace("GREATEST\n", &(greatest + &joined("m", "max") + &each(&|v| format!("    m{v} = parts[{v}];\n"))))
        .replace("SUMS\n", &(sums + &joined("t", "add4_")))
        .replace("WRITES\n", &writes);
    let text = text(&[("THREADS", THREADS), ("QUERIES", a.queries), ("TOP", a.top), ("HEADS", wide / 4), ("VECS", vecs)], &[], &[&body]);
    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run(groups[1] as usize, &|row| {
            // Safety: this row is this task's alone.
            let (x, t) = unsafe { (b.f32s_mut(1, row * a.top * wide..(row * a.top + reads(b, a, row)) * wide), b.f32s_mut(2, row * a.queries..(row + 1) * a.queries)) };
            fast(|| {
                for h in 0..wide {
                    let most = x.iter().skip(h).step_by(wide).fold(f32::MIN, |m, z| m.max(*z));
                    x.iter_mut().skip(h).step_by(wide).for_each(|x| *x = exp(*x - most));
                    if h < a.queries {
                        t[h] = recip(sum_v(x.iter().skip(h).step_by(wide).map(|&x| (x, 1.0))));
                    }
                }
            });
        });
    };
    Kernel { name: format!("soft {} top {} many", a.queries, a.top), text, constants: vec![], access: vec![Uniform, Write, Write], twin: Arc::new(twin) }
}

/// Thread l has the numbers l, l + 256, l + 512, ... of a row, for eight heads: four of the 1,024 sums of order V, of which it adds up those
/// 512 and 256 apart itself.
const SOFT: &str = "
@group(0) @binding(1) var<storage, read_write> soft: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> total: array<f32>;
var<workgroup> parts: array<vec4<f32>, THREADS * VECS>;

fn exp4(x: vec4<f32>) -> vec4<f32> { return vec4<f32>(exp_(x.x), exp_(x.y), exp_(x.z), exp_(x.w)); }

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = min(pp.pos + group.y + 1u, TOP);
    let at = group.y * TOP * HEADS + group.x * VECS;
FIRST
GREATEST
    workgroupBarrier();
SUMS
    if (lane == 0u) {
WRITES
    }
}
";

pub fn values(a: Attention, chosen: bool) -> Kernel {
    let access = access(chosen);
    let (together, wide) = (together(a).0, heads(a));
    assert!(a.head <= 4 * 64, "a thread for each vec4 of a value");
    let each = |line: &dyn Fn(usize) -> String| lines(together, line);
    let share = |e: usize, h: usize| format!("s{e}_{}.{}", h / 4, ["x", "y", "z", "w"][h % 4]);
    let shares = |e: usize, k: &str| lines(together.div_ceil(4), &|v| format!("        let s{e}_{v} = soft[x + ({k}) * (CLASSES * HEADS) + {v}u];\n"));
    let sum = |e: usize| each(&|h| format!("        c{h} = fma(vec4<f32>({}), v{e}, c{h});\n", share(e, h)));
    let whole = lines(VALUES_AHEAD, &|e| format!("        let p{e} = place(group.z, sees, group.x + CLASSES * (k + {e}u));\n"))
        + &lines(VALUES_AHEAD, &|e| format!("        let v{e} = values[p{e} * (HEAD / 4u) + lane];\n"))
        + &lines(VALUES_AHEAD, &|e| shares(e, &format!("k + {e}u")) + &sum(e));
    let rest = "        let v0 = values[place(group.z, sees, group.x + CLASSES * k) * (HEAD / 4u) + lane];\n".to_string() + &shares(0, "k") + &sum(0);
    let body = VALUES
        .replace("SUMS\n", &each(&|h| format!("    var c{h} = vec4<f32>();\n")))
        .replace("WHOLE\n", &whole)
        .replace("REST\n", &rest)
        .replace("AHEAD", &VALUES_AHEAD.to_string())
        .replace("WRITES\n", &each(&|h| format!("    out[((first + {h}u) * CLASSES + group.x) * (HEAD / 4u) + lane] = c{h};\n")));
    let sizes = [&sizes(a)[..], &[("TOP", a.top), ("CLASSES", CLASSES), ("TOGETHER", together), ("HEADS", wide / 4)]].concat();
    let text = text(&sizes, &[], &[&places(chosen).replace("OUT", "vec4<f32>"), &body]);
    let to = access.len() - 1;
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let [classes, some, rows] = groups.map(|g| g as usize);
        crate::cpu::run(classes * some * rows, &|task| {
            let (class, row) = (task % classes, task / classes / some);
            let first = task / classes % some * together;
            fast(|| {
                for h in first..first + together {
                    let x = &b.f32s(1)[row * a.top * wide..][..a.top * wide];
                    let at = ((row * a.queries + h) * CLASSES + class) * a.head;
                    // Safety: this head's class is this task's alone.
                    let c = unsafe { b.f32s_mut(to, at..at + a.head) };
                    c.fill(0.0);
                    for i in (class..reads(b, a, row)).step_by(CLASSES) {
                        let v = &b.f32s(2)[place(b, a, chosen, row, i) * a.head..][..a.head];
                        c.iter_mut().zip(v).for_each(|(c, v)| *c = x[i * wide + h].mul_add(*v, *c));
                    }
                }
            });
        });
    };
    Kernel { name: format!("values {}x{} top {}{} many", a.queries, a.head, a.top, if chosen { " chosen" } else { "" }), text, constants: vec![], access, twin: Arc::new(twin) }
}

const VALUES: &str = "
@group(0) @binding(1) var<storage, read> soft: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> values: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane >= HEAD / 4u) {
        return;
    }
    let sees = pp.pos + group.z + 1u;
    let count = (min(sees, TOP) + CLASSES - 1u - group.x) / CLASSES; // the class's positions
    let x = (group.z * TOP + group.x) * HEADS + group.y * (TOGETHER / 4u);
SUMS
    var k = 0u;
    for (; k + AHEADu <= count; k += AHEADu) {
WHOLE
    }
    for (; k < count; k++) {
REST
    }
    let first = group.z * QUERIES + group.y * TOGETHER;
WRITES
}
";
