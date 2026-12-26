//! The picture encoder's own GPU kernels, each beside its twin, as `crate::nemo_kernels` has the text model's. Its matrix products
//! and the last step of its attention are that module's as they are (`products::product`, `attention::join`).
//!
//! ```text
//! NORM(x, w)   f = rsqrt(fma(V(x, x), 1/width, eps))        out = mul(mul(x, f), w)
//! TURN         for a pair (a, b) of neighbours, c and s from the table:   a' = fma(a, c, mul(-b, s))   b' = fma(a, s, mul(b, c))
//! ATTENTION    z_j = mul(C(q_h, k_jh), 1/sqrt(head))        e_j = exp(sub(z_j, the greatest z))        t = recip(V(e, 1))
//!              c_m = the sum over j = m, m + 4, m + 8, ... of e_j v_jh by a fused multiply-add from +0, m = 0 .. 3
//!              (join) a_h = mul(add(add(c_0, c_2), add(c_1, c_3)), t)
//! GATED        mul(silu(gate), up)
//! ADDED        add(x, u)
//! GATHERED     m[token][4 c + 2 i + j] = y[patch (2 row + i, 2 column + j)][c]
//! GELU(v)      z = mul(|v|, 1/sqrt 2)    t = recip(fma(0.3275911, z, 1))    p = 1.061405429, then p = fma(p, t, k) for the four of `ERF`
//!              h = mul(mul(mul(p, t), exp(-mul(z, z))), 0.5)                 out = fma(-|v|, h, max(v, 0))
//! ```
//!
//! Every patch of a picture reads every patch of it, and each head has keys and values of its own. A picture's patches are a
//! multiple of 4, and `Pos` says of it: `pos` the patch (of `gathered` the token) of row 0, `count` the rows served, `copy`
//! the picture's patches, `to` its patches across.
//!
//! In `scores` and `values` a thread is a row, and all threads of a workgroup read the same keys or values, at places that do not
//! depend on the thread: the driver reads them once for all of them.

use crate::functions::{exp, hex, recip, rsqrt, silu, wgsl};
use crate::nemo_kernels::{Access, Bound, Kernel, POS, WHOLE_V, fast, sum_v};
use std::sync::Arc;

/// Rows a workgroup of `scores` and of `values` takes, keys a workgroup of `scores` takes (64 of them took 351 ms of a screenshot for 255
/// on an RX 7900 GRE), and the classes of a value's sum.
const ROWS: usize = 64;
const KEYS: usize = 256;
const CLASSES: usize = 4;
/// Vec4s of a head's values that a workgroup of `values` takes, at most.
const PART: usize = 4;

/// A kernel's text: `Pos`, the functions, its sizes as constants, then `body`.
fn text(sizes: &[(&str, usize)], numbers: &[(&str, f32)], body: &[&str]) -> String {
    let sizes: String = sizes.iter().map(|(name, v)| format!("const {name} = {v}u;\n")).collect();
    let numbers: String = numbers.iter().map(|(name, v)| format!("const {name} = {};\n", hex(*v))).collect();
    [POS, wgsl(), "\n", &sizes, &numbers, &body.concat()].concat()
}

/// The 32-bit number nearest to 1/sqrt(head).
fn root(head: usize) -> f32 {
    (1.0 / (head as f64).sqrt()) as f32
}

fn quarter(n: usize) -> usize {
    assert!(n % 4 == 0 && n > 0, "whole vec4s");
    n / 4
}

/// NORM of each row.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | x, [row][width] | read |
/// | 2 | w, [width] | read |
/// | 3 | y, [row][width] | write |
///
/// Dispatch (rows, 1, 1).
pub fn norm(width: usize, eps: f32) -> Kernel {
    use Access::*;
    assert!(width.is_power_of_two(), "1/width is exact");
    let part = 1.0 / width as f32;
    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run(groups[0] as usize, &|row| {
            let x = &b.f32s(1)[row * width..][..width];
            // Safety: each task writes its own row.
            let y = unsafe { b.f32s_mut(3, row * width..(row + 1) * width) };
            fast(|| {
                let f = rsqrt(sum_v(x.iter().map(|&x| (x, x))).mul_add(part, eps));
                for ((y, x), w) in y.iter_mut().zip(x).zip(&b.f32s(2)[..width]) {
                    *y = x * f * w;
                }
            });
        });
    };
    Kernel {
        name: format!("picture norm {width}"),
        text: text(&[("ROW", quarter(width))], &[("PART", part), ("EPS", eps)], &[WHOLE_V, NORM]),
        constants: vec![],
        access: vec![Uniform, Read, Read, Write],
        twin: Arc::new(twin),
    }
}

const NORM: &str = "
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.x * ROW;
    var s = vec4<f32>();
    for (var i = lane; i < ROW; i += 256u) {
        let v = x[at + i];
        s = fma(v, v, s);
    }
    let f = rsqrt_(fma(whole_v(lane, s), PART, EPS));
    for (var i = lane; i < ROW; i += 256u) {
        y[at + i] = mul4_(mul4_(x[at + i], vec4<f32>(f)), w[i]);
    }
}
";

/// TURN of the queries and keys of a picture's patches, in place.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the table of `size::turns`, [place][head] | read |
/// | 2 | q, [row][heads][head] | write (read too) |
/// | 3 | k, [row][heads][head] | write (read too) |
///
/// Dispatch `groups_by_element(heads * head, rows)`.
pub fn turn(heads: usize, head: usize) -> Kernel {
    use Access::*;
    assert!(head % 8 == 0, "whole vec4s for the row's half of a head and for the column's");
    let width = heads * head;
    let twin = move |b: &Bound, _: [u32; 3]| {
        let pos = b.pos();
        crate::cpu::run(pos.count as usize, &|row| {
            let p = pos.pos as usize + row;
            let of = |place: usize| &b.f32s(1)[place * head..][..head];
            let (down, across) = (of(p / pos.to as usize), of(p % pos.to as usize));
            for binding in [2, 3] {
                // Safety: each task writes its own row.
                let v = unsafe { b.f32s_mut(binding, row * width..(row + 1) * width) };
                fast(|| {
                    for v in v.chunks_exact_mut(head) {
                        let table = down[..head / 2].iter().chain(&across[head / 2..]).copied().collect::<Vec<f32>>();
                        for (v, t) in v.chunks_exact_mut(2).zip(table.chunks_exact(2)) {
                            let (a, b) = (v[0], v[1]);
                            v[0] = a.mul_add(t[0], -b * t[1]);
                            v[1] = a.mul_add(t[1], b * t[0]);
                        }
                    }
                });
            }
        });
    };
    Kernel {
        name: format!("picture turn {heads}x{head}"),
        text: text(&[("ROW", quarter(width)), ("EACH", quarter(head))], &[], &[TURN]),
        constants: vec![],
        access: vec![Uniform, Read, Write, Write],
        twin: Arc::new(twin),
    }
}

/// A vec4 of the table is the cosine and sine of one pair and those of the next, as a vec4 of a head is the one pair and the next.
const TURN: &str = "
@group(0) @binding(1) var<storage, read> table: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> q: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> k: array<vec4<f32>>;

fn turned(v: vec4<f32>, t: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        fma(v.x, t.x, mul_(-v.y, t.y)),
        fma(v.x, t.y, mul_(v.y, t.x)),
        fma(v.z, t.z, mul_(-v.w, t.w)),
        fma(v.z, t.w, mul_(v.w, t.z)),
    );
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * 256u + lane;
    if (i >= ROW) {
        return;
    }
    let p = pp.pos + group.y;
    let e = i % EACH;
    let t = table[select(p % pp.to, p / pp.to, e < EACH / 2u) * EACH + e];
    let at = group.y * ROW + i;
    q[at] = turned(q[at], t);
    k[at] = turned(k[at], t);
}
";

/// The scores z.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | q, [row][heads][head] | read |
/// | 2 | k, [the picture's patch][heads][head] | read |
/// | 3 | z, [row][heads][the picture's patches] | write |
///
/// Dispatch `scores_groups`.
pub fn scores(heads: usize, head: usize) -> Kernel {
    use Access::*;
    let (width, by) = (heads * head, root(head));
    let own: String = (0..quarter(head)).map(|d| format!("    let q{d} = q[own + {d}u];\n")).collect();
    let chain: String = (0..head / 4)
        .map(|d| {
            let keys: String = ["a", "b", "c", "d"].iter().enumerate().map(|(i, name)| format!("            let {name} = k[key + {i}u * ROW + {d}u];\n")).collect();
            let sums: String = ["x", "y", "z", "w"].iter().map(|e| format!("            s = fma(vec4<f32>(q{d}.{e}), vec4<f32>(a.{e}, b.{e}, c.{e}, d.{e}), s);\n")).collect();
            format!("        {{\n{keys}{sums}        }}\n")
        })
        .collect();
    let twin = move |b: &Bound, _: [u32; 3]| {
        let n = b.pos().copy as usize;
        crate::cpu::run(b.pos().count as usize * heads, &|task| {
            let (row, h) = (task / heads, task % heads);
            let q = &b.f32s(1)[row * width + h * head..][..head];
            // Safety: this row's head is this task's alone.
            let z = unsafe { b.f32s_mut(3, task * n..(task + 1) * n) };
            fast(|| {
                for (j, z) in z.chunks_exact_mut(4).enumerate() {
                    let key = |i: usize| &b.f32s(2)[(4 * j + i) * width + h * head..][..head];
                    let (k, mut s) = ([key(0), key(1), key(2), key(3)], [0f32; 4]);
                    for (e, q) in q.iter().enumerate() {
                        (0..4).for_each(|i| s[i] = q.mul_add(k[i][e], s[i]));
                    }
                    (0..4).for_each(|i| z[i] = s[i] * by);
                }
            });
        });
    };
    Kernel {
        name: format!("picture scores {heads}x{head}"),
        text: text(&[("HEADS", heads), ("ROW", quarter(width)), ("EACH", quarter(head)), ("ROWS", ROWS), ("KEYS", KEYS)], &[("ROOT", by)], &[&SCORES.replace("OWN\n", &own).replace("CHAIN\n", &chain)]),
        constants: vec![],
        access: vec![Uniform, Read, Read, Write],
        twin: Arc::new(twin),
    }
}

/// (stretches of `KEYS` keys, heads, groups of `ROWS` rows).
pub fn scores_groups(heads: usize, rows: usize, patches: usize) -> [u32; 3] {
    [patches.div_ceil(KEYS) as u32, heads as u32, rows.div_ceil(ROWS) as u32]
}

const SCORES: &str = "
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> z: array<vec4<f32>>;

@compute @workgroup_size(ROWS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = group.z * ROWS + lane;
    let own = min(row, pp.count - 1u) * ROW + group.y * EACH;
    let out = (row * HEADS + group.y) * (pp.copy / 4u);
    let end = min((group.x + 1u) * KEYS, pp.copy);
OWN
    for (var j = group.x * KEYS; j < end; j += 4u) {
        let key = j * ROW + group.y * EACH;
        var s = vec4<f32>();
CHAIN
        if (row < pp.count) {
            z[out + j / 4u] = mul4_(s, vec4<f32>(ROOT));
        }
    }
}
";

/// The softmax without its division, in place, and the factor that is left.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | z, then e: [row][heads][the picture's patches] | write (read too) |
/// | 2 | t, [row][heads] | write |
///
/// Dispatch (heads, rows, 1).
pub fn soft(heads: usize) -> Kernel {
    use Access::*;
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let n = b.pos().copy as usize;
        crate::cpu::run((groups[0] * groups[1]) as usize, &|at| {
            // Safety: this row's head is this task's alone.
            let (e, t) = unsafe { (b.f32s_mut(1, at * n..(at + 1) * n), b.f32s_mut(2, at..at + 1)) };
            fast(|| {
                let most = e.iter().fold(f32::MIN, |m, z| m.max(*z));
                e.iter_mut().for_each(|e| *e = exp(*e - most));
                t[0] = recip(sum_v(e.iter().map(|&e| (e, 1.0))));
            });
        });
    };
    Kernel { name: format!("picture soft {heads}"), text: text(&[("HEADS", heads)], &[], &[WHOLE_V, SOFT]), constants: vec![], access: vec![Uniform, Write, Write], twin: Arc::new(twin) }
}

const SOFT: &str = "
@group(0) @binding(1) var<storage, read_write> soft: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> total: array<f32>;
var<workgroup> greatest: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = pp.copy / 4u;
    let head = group.y * HEADS + group.x;
    let at = head * n;
    var m4 = vec4<f32>(-0x1.fffffep127f);
    for (var i = lane; i < n; i += 256u) {
        m4 = max(m4, soft[at + i]);
    }
    greatest[lane] = max(max(m4.x, m4.y), max(m4.z, m4.w));
    workgroupBarrier();
    for (var half = 128u; half > 0u; half >>= 1u) {
        if (lane < half) {
            greatest[lane] = max(greatest[lane], greatest[lane + half]);
        }
        workgroupBarrier();
    }
    let less = vec4<f32>(-greatest[0]);
    var s = vec4<f32>();
    for (var i = lane; i < n; i += 256u) {
        let x = add4_(soft[at + i], less);
        let e = vec4<f32>(exp_(x.x), exp_(x.y), exp_(x.z), exp_(x.w));
        soft[at + i] = e;
        s = fma(e, vec4<f32>(1.0), s);
    }
    let sum = whole_v(lane, s);
    if (lane == 0u) {
        total[head] = recip_(sum);
    }
}
";

/// The four class sums c.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | e, [row][heads][the picture's patches] | read |
/// | 2 | v, [the picture's patch][heads][head] | read |
/// | 3 | c, [row][heads][4][head] | write |
///
/// Dispatch `values_groups`.
pub fn values(heads: usize, head: usize) -> Kernel {
    use Access::*;
    let width = heads * head;
    let part = PART.min(quarter(head));
    assert!(head / 4 % part == 0, "whole parts of a head");
    let each = |line: &dyn Fn(usize, usize) -> String| (0..CLASSES).flat_map(|m| (0..part).map(move |d| (m, d))).map(|(m, d)| line(m, d)).collect::<String>();
    let body = VALUES
        .replace("SUMS\n", &each(&|m, d| format!("    var c{m}_{d} = vec4<f32>();\n")))
        .replace("READS\n", &each(&|m, d| format!("        let v{m}_{d} = v[value + {m}u * ROW + {d}u];\n")))
        .replace("ADDS\n", &each(&|m, d| format!("        c{m}_{d} = fma(vec4<f32>(share.{}), v{m}_{d}, c{m}_{d});\n", ["x", "y", "z", "w"][m])))
        .replace("WRITES\n", &each(&|m, d| format!("        out[to + {m}u * EACH + {d}u] = c{m}_{d};\n")));
    let twin = move |b: &Bound, _: [u32; 3]| {
        let n = b.pos().copy as usize;
        crate::cpu::run(b.pos().count as usize * heads, &|at| {
            let h = at % heads;
            // Safety: this row's head is this task's alone.
            let c = unsafe { b.f32s_mut(3, at * CLASSES * head..(at + 1) * CLASSES * head) };
            c.fill(0.0);
            fast(|| {
                for (j, e) in b.f32s(1)[at * n..][..n].iter().enumerate() {
                    let v = &b.f32s(2)[j * width + h * head..][..head];
                    c[j % CLASSES * head..][..head].iter_mut().zip(v).for_each(|(c, v)| *c = e.mul_add(*v, *c));
                }
            });
        });
    };
    Kernel {
        name: format!("picture values {heads}x{head}"),
        text: text(&[("HEADS", heads), ("ROW", quarter(width)), ("EACH", quarter(head)), ("PART", part), ("ROWS", ROWS)], &[], &[&body]),
        constants: vec![],
        access: vec![Uniform, Read, Read, Write],
        twin: Arc::new(twin),
    }
}

/// (parts of a head's numbers, heads, groups of `ROWS` rows).
pub fn values_groups(heads: usize, head: usize, rows: usize) -> [u32; 3] {
    [(head / 4).div_ceil(PART) as u32, heads as u32, rows.div_ceil(ROWS) as u32]
}

const VALUES: &str = "
@group(0) @binding(1) var<storage, read> soft: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> v: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(ROWS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = group.z * ROWS + lane;
    let own = (min(row, pp.count - 1u) * HEADS + group.y) * (pp.copy / 4u);
    let part = group.y * EACH + group.x * PART;
SUMS
    for (var j = 0u; j < pp.copy; j += 4u) {
        let share = soft[own + j / 4u];
        let value = j * ROW + part;
READS
ADDS
    }
    if (row < pp.count) {
        let to = (row * HEADS + group.y) * 4u * EACH + group.x * PART;
WRITES
    }
}
";

/// The head of the three kernels that take the rows number by number: i is a vec4 of a row, `at` its place.
const EACH_NUMBER: &str = "
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * 256u + lane;
    if (i >= ROW) {
        return;
    }
    let at = group.y * ROW + i;
";

/// For kernels of 256 threads, each a vec4 of a row of `cols` numbers: (groups of a row, rows, 1).
pub fn groups_by_element(cols: usize, rows: usize) -> [u32; 3] {
    [cols.div_ceil(4 * 256) as u32, rows as u32, 1]
}

/// A twin that takes the rows of `cols` numbers of its last binding one by one: f(row, the row's numbers).
fn by_row(cols: usize, b: &Bound, last: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    crate::cpu::run(b.pos().count as usize, &|row| {
        // Safety: each task writes its own row.
        let out = unsafe { b.f32s_mut(last, row * cols..(row + 1) * cols) };
        fast(|| f(row, out));
    });
}

/// GATED, in place of the gate.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | up, [row][cols] | read |
/// | 2 | gate, [row][cols] | write (read too) |
///
/// Dispatch `groups_by_element`.
pub fn gated(cols: usize) -> Kernel {
    use Access::*;
    let body = "@group(0) @binding(1) var<storage, read> up: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> gate: array<vec4<f32>>;
";
    let own = "    let g = gate[at];
    gate[at] = mul4_(vec4<f32>(silu_(g.x), silu_(g.y), silu_(g.z), silu_(g.w)), up[at]);
}
";
    let twin = move |b: &Bound, _: [u32; 3]| by_row(cols, b, 2, |row, gate| gate.iter_mut().zip(&b.f32s(1)[row * cols..]).for_each(|(g, up)| *g = silu(*g) * up));
    Kernel { name: format!("picture gated {cols}"), text: text(&[("ROW", quarter(cols))], &[], &[body, EACH_NUMBER, own]), constants: vec![], access: vec![Uniform, Read, Write], twin: Arc::new(twin) }
}

/// ADDED: a part's output to the rows it came from.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | u, [row][cols] | read |
/// | 2 | x, [row][cols] | write (read too) |
///
/// Dispatch `groups_by_element`.
pub fn added(cols: usize) -> Kernel {
    use Access::*;
    let body = "@group(0) @binding(1) var<storage, read> u: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> x: array<vec4<f32>>;
";
    let own = "    x[at] = add4_(x[at], u[at]);\n}\n";
    let twin = move |b: &Bound, _: [u32; 3]| by_row(cols, b, 2, |row, x| x.iter_mut().zip(&b.f32s(1)[row * cols..]).for_each(|(x, u)| *x += u));
    Kernel { name: format!("picture added {cols}"), text: text(&[("ROW", quarter(cols))], &[], &[body, EACH_NUMBER, own]), constants: vec![], access: vec![Uniform, Read, Write], twin: Arc::new(twin) }
}

/// GATHERED: a row for a token out of the rows of its four patches.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `pos` a token, `count` tokens | uniform |
/// | 1 | y, [the picture's patch][width] | read |
/// | 2 | m, [row][4 width] | write |
///
/// Dispatch `groups_by_element(width, tokens)`.
pub fn gathered(width: usize) -> Kernel {
    use Access::*;
    let twin = move |b: &Bound, _: [u32; 3]| {
        let (first, across) = (b.pos().pos as usize, b.pos().to as usize);
        by_row(4 * width, b, 2, |row, m| {
            let token = first + row;
            let corner = 2 * (token / (across / 2)) * across + 2 * (token % (across / 2));
            for (from, patch) in [corner, corner + 1, corner + across, corner + across + 1].into_iter().enumerate() {
                b.f32s(1)[patch * width..][..width].iter().enumerate().for_each(|(c, y)| m[4 * c + from] = *y);
            }
        })
    };
    Kernel { name: format!("picture gathered {width}"), text: text(&[("ROW", quarter(width))], &[], &[GATHERED]), constants: vec![], access: vec![Uniform, Read, Write], twin: Arc::new(twin) }
}

const GATHERED: &str = "
@group(0) @binding(1) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> m: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * 256u + lane; // four channels
    if (i >= ROW) {
        return;
    }
    let token = pp.pos + group.y;
    let across = pp.to / 2u;
    let corner = (2u * (token / across) * pp.to + 2u * (token % across)) * ROW + i;
    let a = y[corner];
    let b = y[corner + ROW];
    let c = y[corner + pp.to * ROW];
    let d = y[corner + (pp.to + 1u) * ROW];
    let at = (group.y * ROW + i) * 4u;
    m[at] = vec4<f32>(a.x, b.x, c.x, d.x);
    m[at + 1u] = vec4<f32>(a.y, b.y, c.y, d.y);
    m[at + 2u] = vec4<f32>(a.z, b.z, c.z, d.z);
    m[at + 3u] = vec4<f32>(a.w, b.w, c.w, d.w);
}
";

/// erfc(z) for z >= 0 as a polynomial in t = 1 / (1 + 0.3275911 z) times t exp(-z z), within 1.5e-7 (Abramowitz and Stegun, 7.1.26):
/// its factors from t^4 down.
const ERF: [f32; 5] = [1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592];
const ERF_T: f32 = 0.3275911;

/// GELU, the exact one and not the tanh form: off by 3.3e-7 at most.
pub fn gelu(v: f32) -> f32 {
    let z = v.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = recip(ERF_T.mul_add(z, 1.0));
    let mut p = ERF[0];
    for k in &ERF[1..] {
        p = p.mul_add(t, *k);
    }
    let h = p * t * exp(-(z * z)) * 0.5;
    (-v.abs()).mul_add(h, v.max(0.0))
}

/// GELU of every number, in place.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | e, [row][cols] | write (read too) |
///
/// Dispatch `groups_by_element`.
pub fn bent(cols: usize) -> Kernel {
    use Access::*;
    let steps: String = ERF[1..].iter().map(|k| format!("    p = fma(p, t, {});\n", hex(*k))).collect();
    let function = format!(
        "@group(0) @binding(1) var<storage, read_write> e: array<vec4<f32>>;

fn gelu_(v: f32) -> f32 {{
    let z = mul_(abs(v), {});
    let t = recip_(fma({}, z, 1.0));
    var p = {};
{steps}    let h = mul_(mul_(mul_(p, t), exp_(-mul_(z, z))), 0.5);
    return fma(-abs(v), h, max(v, 0.0));
}}
",
        hex(std::f32::consts::FRAC_1_SQRT_2),
        hex(ERF_T),
        hex(ERF[0]),
    );
    let own = "    let v = e[at];
    e[at] = vec4<f32>(gelu_(v.x), gelu_(v.y), gelu_(v.z), gelu_(v.w));
}
";
    let twin = move |b: &Bound, _: [u32; 3]| by_row(cols, b, 1, |_, e| e.iter_mut().for_each(|e| *e = gelu(*e)));
    Kernel { name: format!("picture gelu {cols}"), text: text(&[("ROW", quarter(cols))], &[], &[&function, EACH_NUMBER, own]), constants: vec![], access: vec![Uniform, Write], twin: Arc::new(twin) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functions;
    use crate::gpu::Gpu;
    use crate::nemo_kernels::testing::{Room, floats, numbers, text_is_sound};
    use crate::nemo_kernels::{Pos, halve};
    use super::super::size::turns;

    /// A kernel, its buffers, its dispatch, and the binding that is held against numbers written a second way.
    struct Case {
        kernel: Kernel,
        room: Room,
        groups: [u32; 3],
        want: Vec<(usize, Vec<f32>)>,
    }

    /// The twin gives the definition's bits, the text is a kernel, and the card gives the twin's bits.
    fn holds(cases: Vec<Case>) {
        for c in &cases {
            text_is_sound(&c.kernel);
            let mut twin = c.room.clone();
            twin.twin(&c.kernel, c.groups);
            for (binding, want) in &c.want {
                let got = twin.f32s(*binding);
                let parted = got.iter().zip(want).position(|(g, w)| g.to_bits() != w.to_bits());
                assert_eq!((got.len(), parted), (want.len(), None), "{} {:?}, binding {binding}", c.kernel.name, c.room.0[0]);
            }
        }
        let Some(gpu) = Gpu::of_a_test() else { return };
        for c in &cases {
            let (mut twin, mut card) = (c.room.clone(), c.room.clone());
            twin.twin(&c.kernel, c.groups);
            card.card(&gpu, &c.kernel, c.groups);
            for (i, (t, w)) in twin.0.iter().zip(&card.0).enumerate() {
                if let Some(at) = (0..t.len()).find(|&at| t[at] != w[at]) {
                    panic!("{} {:?}: word {at} of binding {i}: the twin {:08x}, the card {:08x}", c.kernel.name, c.room.0[0], t[at], w[at]);
                }
            }
        }
    }

    fn pos(pos: usize, count: usize, patches: usize, across: usize) -> Pos {
        Pos { pos: pos as u32, count: count as u32, copy: patches as u32, to: across as u32 }
    }

    fn blank(count: usize) -> Vec<u32> {
        vec![7; count]
    }

    /// A plain sum over the 1,024 of order V, by its definition.
    fn total(e: &[f32]) -> f32 {
        let mut sums: Vec<f32> = (0..1024).map(|p| e.iter().skip(p).step_by(1024).fold(0.0, |s, e| s + e)).collect();
        halve(&mut sums)
    }

    #[test]
    fn norms() {
        let case = |width: usize, size: f32| {
            let (rows, eps) = (3, 1e-5f32);
            let mut x = numbers(1, rows * width, size);
            x[..width].fill(0.0); // a row of nothing: the epsilon alone
            x[width] = 211_159.0;
            let w = numbers(2, width, 1.0);
            let want = x.chunks(width).flat_map(|x| {
                let mut sums: Vec<f32> = (0..1024).map(|p| x.iter().skip(p).step_by(1024).fold(0.0, |s: f32, x| x.mul_add(*x, s))).collect();
                let f = functions::rsqrt(halve(&mut sums).mul_add((width as f32).recip(), eps));
                x.iter().zip(&w).map(move |(x, w)| (x * f) * w).collect::<Vec<_>>()
            }).collect();
            Case { kernel: norm(width, eps), room: Room::new(pos(0, rows, 0, 0), [floats(&x), floats(&w), blank(rows * width)]), groups: [rows as u32, 1, 1], want: vec![(3, want)] }
        };
        holds(vec![case(64, 1.0), case(256, 1e-4), case(2048, 3.0), case(2048, 5e4), case(4096, 1.0)]);
    }

    #[test]
    fn turned_by_row_and_column() {
        let case = |heads: usize, head: usize, across: usize, first: usize, rows: usize| {
            let (width, table) = (heads * head, turns(110, head, 10000.0));
            let (q, k) = (numbers(3, rows * width, 5.0), numbers(4, rows * width, 5.0));
            let turned = |v: &[f32]| (0..v.len()).map(|i| {
                let (p, e) = (first + i / width, i % head);
                let place = if e < head / 2 { p / across } else { p % across };
                let (c, s) = (table[place * head + e / 2 * 2], table[place * head + e / 2 * 2 + 1]);
                if e % 2 == 0 { v[i].mul_add(c, -v[i + 1] * s) } else { v[i - 1].mul_add(s, v[i] * c) }
            }).collect::<Vec<f32>>();
            let want = vec![(2, turned(&q)), (3, turned(&k))];
            Case { kernel: turn(heads, head), room: Room::new(pos(first, rows, 0, across), [floats(&table), floats(&q), floats(&k)]), groups: groups_by_element(width, rows), want }
        };
        holds(vec![case(4, 16, 6, 0, 24), case(8, 8, 2, 3, 5), case(16, 128, 110, 109, 5), case(16, 128, 32, 60, 70)]);
    }

    /// Scores, their softmax and the classes on the same made-up patches, as many as stand at an edge of a workgroup or of order V.
    #[test]
    fn attention_over_all_patches() {
        let mut cases = vec![];
        for (heads, head, n, rows) in [(4, 16, 4, 4), (2, 8, 60, 16), (4, 16, 64, 64), (16, 128, 68, 16), (4, 16, 1020, 68), (16, 128, 1028, 65), (2, 32, 4100, 3)] {
            let width = heads * head;
            let own = |v: &[f32], p: usize, h: usize| v[p * width + h * head..][..head].to_vec();
            let (mut q, k, v) = (numbers(5, rows * width, 2.0), numbers(6, n * width, 2.0), numbers(7, n * width, 300.0));
            q[..head].iter_mut().zip(&k).for_each(|(q, k)| *q = 100.0 * k); // scores hundreds apart
            q[head..2 * head].fill(0.0); // and all the same
            let each: Vec<(usize, usize)> = (0..rows).flat_map(|r| (0..heads).map(move |h| (r, h))).collect();
            let by = (1.0 / (head as f64).sqrt()) as f32;
            let z: Vec<f32> = each.iter().flat_map(|&(r, h)| (0..n).map(|j| own(&q, r, h).iter().zip(own(&k, j, h)).fold(0f32, |s, (q, k)| q.mul_add(k, s)) * by).collect::<Vec<_>>()).collect();
            assert!(z[..n].iter().fold(f32::MIN, |m, z| m.max(*z)) - z[..n].iter().fold(f32::MAX, |m, z| m.min(*z)) > 200.0);
            let e: Vec<f32> = z.chunks(n).flat_map(|z| {
                let most = z.iter().copied().fold(f32::MIN, f32::max);
                z.iter().map(move |z| functions::exp(z - most)).collect::<Vec<_>>()
            }).collect();
            let t: Vec<f32> = e.chunks(n).map(|e| functions::recip(total(e))).collect();
            let c: Vec<f32> = each.iter().enumerate().flat_map(|(at, &(_, h))| {
                let (e, v, own) = (&e, &v, &own);
                (0..4 * head).map(move |i| (i / head..n).step_by(4).fold(0f32, |s, j| e[at * n + j].mul_add(own(v, j, h)[i % head], s))).collect::<Vec<_>>()
            }).collect();
            let pos = pos(9, rows, n, 2);
            cases.push(Case { kernel: scores(heads, head), room: Room::new(pos, [floats(&q), floats(&k), blank(each.len() * n)]), groups: scores_groups(heads, rows, n), want: vec![(3, z.clone())] });
            cases.push(Case { kernel: soft(heads), room: Room::new(pos, [floats(&z), blank(each.len())]), groups: [heads as u32, rows as u32, 1], want: vec![(1, e.clone()), (2, t)] });
            cases.push(Case { kernel: values(heads, head), room: Room::new(pos, [floats(&e), floats(&v), blank(each.len() * 4 * head)]), groups: values_groups(heads, head, rows), want: vec![(3, c)] });
        }
        holds(cases);
    }

    #[test]
    fn numbers_one_by_one() {
        let mut cases = vec![];
        for (cols, rows) in [(64, 3), (2048, 5), (6144, 2)] {
            let (a, mut b) = (numbers(8, rows * cols, 40.0), numbers(9, rows * cols, 60.0));
            b[..12].copy_from_slice(&[-272.0, 343.0, -88.0, -87.0, -80.0, 0.0, -0.0, 1e-30, -1e-30, 39_050.0, -14.0, 14.0]);
            let of = |f: &dyn Fn(f32, f32) -> f32| a.iter().zip(&b).map(|(a, b)| f(*a, *b)).collect::<Vec<f32>>();
            let case = |kernel: Kernel, want: Vec<f32>| Case { kernel, room: Room::new(pos(0, rows, 0, 0), [floats(&a), floats(&b)]), groups: groups_by_element(cols, rows), want: vec![(2, want)] };
            cases.push(case(gated(cols), of(&|up, g| functions::div(g, 1.0 + functions::exp(-g)) * up)));
            cases.push(case(added(cols), of(&|u, x| x + u)));
            let want = b.iter().map(|&v| gelu(v)).collect();
            cases.push(Case { kernel: bent(cols), room: Room::new(pos(0, rows, 0, 0), [floats(&b)]), groups: groups_by_element(cols, rows), want: vec![(1, want)] });
        }
        holds(cases);
    }

    /// Every number of four patches is told by its place, so an order of the four that is another shows.
    #[test]
    fn four_patches_to_a_row() {
        let case = |width: usize, across: usize, down: usize, first: usize| {
            let (n, tokens) = (across * down, across * down / 4 - first);
            let y: Vec<f32> = (0..n * width).map(|i| i as f32).collect();
            let mut want = vec![0f32; tokens * 4 * width];
            for (at, want) in want.iter_mut().enumerate() {
                let (t, c, i, j) = (first + at / (4 * width), at % (4 * width) / 4, at % 4 / 2, at % 2);
                let (row, column) = (2 * (t / (across / 2)) + i, 2 * (t % (across / 2)) + j);
                *want = y[(row * across + column) * width + c];
            }
            Case { kernel: gathered(width), room: Room::new(pos(first, tokens, n, across), [floats(&y), blank(tokens * 4 * width)]), groups: groups_by_element(width, tokens), want: vec![(2, want)] }
        };
        holds(vec![case(64, 6, 4, 0), case(64, 2, 8, 1), case(2048, 8, 2, 0), case(2048, 2, 2, 0)]);
    }

    /// Against the function by a series and a continued fraction in 64 bits.
    #[test]
    fn gelu_is_the_exact_one() {
        fn erfc(z: f64) -> f64 {
            if z < 2.5 {
                let (mut term, mut sum) = (z, z);
                for n in 1..80 {
                    term *= -z * z / n as f64;
                    sum += term / (2 * n + 1) as f64;
                }
                return 1.0 - sum * std::f64::consts::FRAC_2_SQRT_PI;
            }
            let below = (1..60).rev().fold(z, |f, k| z + k as f64 / 2.0 / f);
            (-z * z).exp() / below * std::f64::consts::FRAC_2_SQRT_PI / 2.0
        }
        assert!((erfc(1.0) - 0.15729920705028513).abs() < 1e-14 && (erfc(3.0) - 2.209049699858544e-5).abs() < 1e-15);
        let mut worst = 0f64;
        for i in -140_000..=140_000 {
            let v = (i as f64 / 1e4) as f32;
            let exact = v.max(0.0) as f64 - v.abs() as f64 * 0.5 * erfc(v.abs() as f64 * std::f64::consts::FRAC_1_SQRT_2);
            worst = worst.max((gelu(v) as f64 - exact).abs());
        }
        assert!(worst < 3.5e-7, "{worst:e}");
    }
}
