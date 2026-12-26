//! The indexer: a small key for every position, and for a position that has more behind it than the attention reads, a
//! score for each of them.
//!
//! ```text
//! LN(x; w, b)   m = mul(V(x, 1), 1/n)   d = sub(x, m)   f = rsqrt(fma(V(d, d), 1/n, eps))   out = fma(mul(d, f), w, b)
//! score(p) = fma(max(d_3, 0), iw_3, fma(max(d_2, 0), iw_2, fma(max(d_1, 0), iw_1, fma(max(d_0, 0), iw_0, +0))))
//!            d_f = C(iq_f, I_p)          iw_f = mul(raw_f, 1/sqrt(heads * key))
//! ```
//!
//! A score goes to the choice as a key that sorts as a whole number (`sort_key`).

use super::{Access, Bound, Kernel, POS, fast, sum_v};
use crate::functions::{hex, rsqrt, wgsl};
use crate::nemo::shape::Attention;
use std::sync::Arc;

/// A kernel's text: `Pos`, the functions, its sizes as constants, then `body`.
pub(super) fn text(sizes: &[(&str, usize)], numbers: &[(&str, f32)], body: &[&str]) -> String {
    let sizes: String = sizes.iter().map(|(name, v)| format!("const {name} = {v}u;\n")).collect();
    let numbers: String = numbers.iter().map(|(name, v)| format!("const {name} = {};\n", hex(*v))).collect();
    [POS, wgsl(), "\n", &sizes, &numbers, &body.concat()].concat()
}

/// The 32-bit number nearest to 1/sqrt(n).
pub(super) fn root(n: usize) -> f32 {
    (1.0 / (n as f64).sqrt()) as f32
}

/// Order V for a workgroup of `THREADS` threads. Thread l brings sums 4 l to 4 l + 3; every thread gets the total. Sums that
/// no thread has are +0, and adding them would change nothing, as a sum that begins at +0 is never -0.
pub(super) const SUM_V: &str = "
var<workgroup> sums: array<vec4<f32>, THREADS>;
fn sum_v(lane: u32, mine: vec4<f32>) -> f32 {
    sums[lane] = mine;
    workgroupBarrier();
    for (var half = THREADS / 2u; half > 0u; half /= 2u) {
        if (lane < half) {
            sums[lane] = add4_(sums[lane], sums[lane + half]);
        }
        workgroupBarrier();
    }
    let s = sums[0];
    workgroupBarrier();
    return add_(add_(s.x, s.z), add_(s.y, s.w));
}
";

/// LN over the `LEN` numbers whose vec4 v is `number(v)`: 1/sqrt of the variance and the mean.
const NORM: &str = "
fn norm(lane: u32) -> vec2<f32> {
    var s = vec4<f32>();
    for (var v = lane; v < LEN / 4u; v += THREADS) {
        s = fma(number(v), vec4<f32>(1.0), s);
    }
    let m = mul_(sum_v(lane, s), PART);
    s = vec4<f32>();
    for (var v = lane; v < LEN / 4u; v += THREADS) {
        let d = less(number(v), m);
        s = fma(d, d, s);
    }
    return vec2<f32>(rsqrt_(fma(sum_v(lane, s), PART, EPS)), m);
}
fn less(x: vec4<f32>, m: f32) -> vec4<f32> { return add4_(x, vec4<f32>(-m)); }
fn times(x: vec4<f32>, f: f32) -> vec4<f32> { return vec4<f32>(mul_(x.x, f), mul_(x.y, f), mul_(x.z, f), mul_(x.w, f)); }
";

/// LN(x; w, b), `wb` the weight and behind it the bias.
fn normed(x: &[f32], wb: &[f32], eps: f32, out: &mut [f32]) {
    let part = 1.0 / x.len() as f32;
    let m = sum_v(x.iter().map(|&x| (x, 1.0))) * part;
    let f = rsqrt(sum_v(x.iter().map(|&x| (x - m, x - m))).mul_add(part, eps));
    let (w, b) = wb.split_at(x.len());
    for i in 0..x.len() {
        out[i] = ((x[i] - m) * f).mul_add(w[i], b[i]);
    }
}

/// `TILE` positions' keys, turned: number k of every key, then number k + 1 of every key.
pub(super) const TILE: usize = 64;

/// Fills `tile` [len][TILE] with the keys `of(0)`, `of(1)`, ... of `len` numbers each.
pub(super) fn turn<'a>(tile: &mut [f32], keys: impl Iterator<Item = &'a [f32]>) {
    for (at, key) in keys.enumerate() {
        for (k, v) in key.iter().enumerate() {
            tile[k * TILE + at] = *v;
        }
    }
}

/// C(q, key) for every key of a turned tile.
pub(super) fn chains(q: &[f32], tile: &[f32]) -> [f32; TILE] {
    let mut d = [0f32; TILE];
    for (q, keys) in q.iter().zip(tile.chunks_exact(TILE)) {
        for (d, k) in d.iter_mut().zip(keys) {
            *d = q.mul_add(*k, *d);
        }
    }
    d
}

/// C over one vec4 of a query and a key.
pub(super) const CHAIN: &str = "
fn chain(q: vec4<f32>, k: vec4<f32>, s: f32) -> f32 {
    return fma(q.w, k.w, fma(q.z, k.z, fma(q.y, k.y, fma(q.x, k.x, s))));
}
";

/// The norm before the indexer's queries.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the norm's weight [width], then its bias [width] | read |
/// | 2 | x, [row][width] | read |
/// | 3 | LN(x), [row][width] | write |
///
/// Dispatch (rows, 1, 1).
pub fn layer_norm(width: usize, eps: f32) -> Kernel {
    use Access::*;
    assert!(width % 4 == 0);
    let text = text(&[("THREADS", 256), ("LEN", width)], &[("PART", 1.0 / width as f32), ("EPS", eps)], &[SUM_V, NORM, LAYER_NORM]);
    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run(groups[0] as usize, &|row| {
            // Safety: each task writes its own row.
            let out = unsafe { b.f32s_mut(3, row * width..(row + 1) * width) };
            fast(|| normed(&b.f32s(2)[row * width..][..width], &b.f32s(1)[..2 * width], eps, out));
        });
    };
    Kernel { name: format!("layer norm {width} eps {eps:e}"), text, constants: vec![], access: vec![Uniform, Read, Read, Write], twin: Arc::new(twin) }
}

const LAYER_NORM: &str = "
@group(0) @binding(1) var<storage, read> wb: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;
var<private> row_at: u32;
fn number(v: u32) -> vec4<f32> { return x[row_at + v]; }

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    row_at = group.x * (LEN / 4u);
    let n = norm(lane);
    for (var v = lane; v < LEN / 4u; v += THREADS) {
        out[row_at + v] = fma(times(less(number(v), n.y), n.x), wb[v], wb[LEN / 4u + v]);
    }
}
";

/// Files a position's key, value and indexer key at the position, before any position of the run reads them.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the indexer key's norm: weight [idx_key], bias [idx_key] | read |
/// | 2 | the block's projections, [row][`Attention::rows`]: queries, key, value, the indexer's key before its norm | read |
/// | 3 | keys, [position][head] | write |
/// | 4 | values, [position][head] | write |
/// | 5 | the indexer's keys, [position][idx_key] | write |
///
/// Dispatch (rows, 1, 1).
pub fn file(a: Attention, eps: f32) -> Kernel {
    use Access::*;
    assert!(a.head % 4 == 0 && a.idx_key % 4 == 0 && a.idx_key <= 4 * 64, "a sum of order V for each number of the indexer's key");
    let sizes = [("THREADS", 64), ("LEN", a.idx_key), ("HEAD", a.head), ("ROW", a.rows()), ("KEY", a.queries * a.head)];
    let text = text(&sizes, &[("PART", 1.0 / a.idx_key as f32), ("EPS", eps)], &[SUM_V, NORM, FILE]);
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let first = b.pos().pos as usize;
        for row in 0..groups[0] as usize {
            let (_, own) = b.f32s(2)[row * a.rows()..][..a.rows()].split_at(a.queries * a.head);
            let at = first + row;
            // Safety: this thread alone writes.
            let (key, value, idx) = unsafe { (b.f32s_mut(3, at * a.head..(at + 1) * a.head), b.f32s_mut(4, at * a.head..(at + 1) * a.head), b.f32s_mut(5, at * a.idx_key..(at + 1) * a.idx_key)) };
            key.copy_from_slice(&own[..a.head]);
            value.copy_from_slice(&own[a.head..2 * a.head]);
            fast(|| normed(&own[2 * a.head..], &b.f32s(1)[..2 * a.idx_key], eps, idx));
        }
    };
    Kernel { name: format!("file {} {} of {} eps {eps:e}", a.head, a.idx_key, a.rows()), text, constants: vec![], access: vec![Uniform, Read, Read, Write, Write, Write], twin: Arc::new(twin) }
}

const FILE: &str = "
@group(0) @binding(1) var<storage, read> wb: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> wide: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> keys: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> values: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> idx: array<vec4<f32>>;
var<private> own: u32; // the row's key: its value and its indexer key stand behind it
fn number(v: u32) -> vec4<f32> { return wide[own + 2u * (HEAD / 4u) + v]; }

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    own = group.x * (ROW / 4u) + KEY / 4u;
    let at = pp.pos + group.x;
    for (var v = lane; v < HEAD / 4u; v += THREADS) {
        keys[at * (HEAD / 4u) + v] = wide[own + v];
        values[at * (HEAD / 4u) + v] = wide[own + HEAD / 4u + v];
    }
    let n = norm(lane);
    if (lane < LEN / 4u) {
        idx[at * (LEN / 4u) + lane] = fma(times(less(number(lane), n.y), n.x), wb[lane], wb[LEN / 4u + lane]);
    }
}
";

/// Positions a workgroup scores.
pub const SCORED: usize = 64;

/// A sort key for every position that a row sees.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the indexer's queries, [row][idx_heads][idx_key] | read |
/// | 2 | the heads' weights before their factor 1/sqrt(idx_heads * idx_key), [row][idx_heads] | read |
/// | 3 | the indexer's keys, [position][idx_key] | read |
/// | 4 | sort keys, [row][ctx] | write |
///
/// `t`: the rows a workgroup takes. Dispatch `score_groups`: always the context's, so that a pass's list does not change as
/// the text grows; a group behind what its rows see returns at once.
pub fn scores(a: Attention, ctx: usize, t: usize) -> Kernel {
    use Access::*;
    assert!(a.idx_key % 4 == 0 && SCORED == TILE);
    let (heads, len, by) = (a.idx_heads, a.idx_key, root(a.idx_heads * a.idx_key));
    // A thread holds its position's key in registers; the queries stand at places that are the same in every thread.
    let keys: String = (0..len / 4).map(|k| format!("    let k{k} = idx[at + {k}u];\n")).collect();
    let chains_: String = (0..heads)
        .map(|f| {
            let chain: String = (0..len / 4).map(|k| format!("        d = chain(iq[q + {}u], k{k}, d);\n", f * len / 4 + k)).collect();
            format!("        d = 0.0;\n{chain}        s = fma(max(d, 0.0), mul_(iw[row * HEADS + {f}u], ROOT), s);\n")
        })
        .collect();
    let body = SCORES.replace("KEYS\n", &keys).replace("CHAINS\n", &chains_);
    let text = text(&[("T", t), ("CTX", ctx), ("TOP", a.top), ("HEADS", heads), ("LEN", len)], &[("ROOT", by)], &[SORT_KEY, CHAIN, &body]);
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let pp = b.pos();
        let (first, count) = (pp.pos as usize, pp.count as usize);
        crate::cpu::run((groups[0] * groups[1]) as usize, &|task| {
            let (from, rows) = (task % groups[0] as usize * SCORED, task / groups[0] as usize * t);
            let rows = rows..(rows + t).min(count);
            let seen = first + rows.end; // by the last of the rows
            if rows.is_empty() || seen <= a.top || from >= seen {
                return;
            }
            fast(|| {
                let mut tile = vec![0f32; len * TILE];
                turn(&mut tile, b.f32s(3)[from * len..seen * len].chunks_exact(len).take(TILE));
                for row in rows.clone() {
                    let sees = first + row + 1;
                    if sees <= a.top || from >= sees {
                        continue;
                    }
                    let mut s = [0f32; TILE];
                    for f in 0..heads {
                        let d = chains(&b.f32s(1)[(row * heads + f) * len..][..len], &tile);
                        let w = b.f32s(2)[row * heads + f] * by;
                        s.iter_mut().zip(&d).for_each(|(s, d)| *s = d.max(0.0).mul_add(w, *s));
                    }
                    // Safety: these positions of this row are this task's alone.
                    let out = unsafe { b.u32s_mut(4, row * ctx + from..row * ctx + sees.min(from + TILE)) };
                    out.iter_mut().zip(&s).for_each(|(out, s)| *out = sort_key(*s));
                }
            });
        });
    };
    Kernel { name: format!("scores {heads}x{len} top {} ctx {ctx} t{t}", a.top), text, constants: vec![], access: vec![Uniform, Read, Read, Read, Write], twin: Arc::new(twin) }
}

const SCORES: &str = "
@group(0) @binding(1) var<storage, read> iq: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> iw: array<f32>;
@group(0) @binding(3) var<storage, read> idx: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = group.y * T;
    let end = min(first + T, pp.count);
    let start = group.x * 64u;
    let seen = pp.pos + end; // by the last of the rows
    if (first >= end || seen <= TOP || start >= seen) {
        return;
    }
    let p = start + lane;
    let at = min(p, seen - 1u) * (LEN / 4u); // behind the last position seen its key again, unused
KEYS
    for (var row = first; row < end; row++) {
        let sees = pp.pos + row + 1u;
        if (sees <= TOP || p >= sees) {
            continue;
        }
        let q = row * (HEADS * LEN / 4u);
        var s = 0.0;
        var d: f32;
CHAINS
        keys[row * CTX + p] = sort_key(s);
    }
}
";

pub fn score_groups(ctx: usize, count: usize, t: usize) -> [u32; 3] {
    [ctx.div_ceil(SCORED) as u32, count.div_ceil(t) as u32, 1]
}

/// The rows a workgroup of `scores` takes for a round of `count`.
pub fn score_rows(count: usize) -> usize {
    if count == 1 { 1 } else { 8 }
}

/// A score as a whole number that sorts the same; both zeros are one.
pub fn sort_key(score: f32) -> u32 {
    let bits = score.to_bits();
    if bits << 1 == 0 {
        0x8000_0000
    } else if bits >> 31 == 0 {
        bits ^ 0x8000_0000
    } else {
        !bits
    }
}

/// `sort_key` in a kernel's text.
const SORT_KEY: &str = "
fn sort_key(score: f32) -> u32 {
    let bits = bitcast<u32>(score);
    let key = select(bits ^ 0x80000000u, ~bits, (bits >> 31u) == 1u);
    return select(key, 0x80000000u, (bits << 1u) == 0u);
}
";

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::nemo::shape::Shape;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::testing::{Room, floats, numbers, same_on_the_card, text_is_sound};

    /// The shapes whose kernels are made and looked at: the model's own and the small ones.
    pub fn shapes() -> [Attention; 3] {
        [Shape::nano(), Shape::small(6), Shape::small(100)].map(|s| s.attention)
    }

    pub fn row(pos: usize, count: usize) -> Pos {
        Pos { pos: pos as u32, count: count as u32, copy: 0, to: 0 }
    }

    /// Runs `kernel` for all of the room's rows and `one` for each alone, its buffers bound from that row on, and compares
    /// every word. `strides`: the words of a row of bindings 1, 2, ..., 0 for a buffer that is bound whole. Returns what the
    /// run left.
    pub fn each_row_alone(kernel: &Kernel, one: &Kernel, room: &Room, groups: &dyn Fn(usize) -> [u32; 3], strides: &[usize]) -> Room {
        let (pos, count) = (room.0[0][0] as usize, room.0[0][1] as usize);
        let mut all = room.clone();
        all.twin(kernel, groups(count));
        let mut apart = room.clone();
        for r in 0..count {
            let part = |i: usize| strides[i] * r..if strides[i] == 0 { room.0[i + 1].len() } else { strides[i] * (r + 1) };
            let mut alone = Room::new(row(pos + r, 1), (0..strides.len()).map(|i| apart.0[i + 1][part(i)].to_vec()));
            alone.twin(one, groups(1));
            for i in 0..strides.len() {
                apart.0[i + 1][part(i)].copy_from_slice(&alone.0[i + 1]);
            }
        }
        assert!(all == apart, "{}: a run of {count} from {pos} and its rows one by one", kernel.name);
        all
    }

    /// LN(x; w, b) in 64 bits.
    fn norm_64(x: &[f32], wb: &[f32], eps: f64) -> Vec<f64> {
        let n = x.len() as f64;
        let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
        let variance = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        (0..x.len()).map(|i| (x[i] as f64 - mean) / (variance + eps).sqrt() * wb[i] as f64 + wb[x.len() + i] as f64).collect()
    }

    pub fn near(got: &[f32], want: &[f64], within: f64) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((*g as f64 - w).abs() <= within, "number {i}: {g} for {w}");
        }
    }

    #[test]
    fn texts() {
        for a in shapes() {
            for kernel in [layer_norm(3072, 1e-6), layer_norm(256, 1e-6), file(a, 1e-6)] {
                text_is_sound(&kernel);
            }
            for (ctx, t) in [(4096, 1), (4096, 8), (262_144, 1), (262_144, 8)] {
                text_is_sound(&scores(a, ctx, t));
            }
        }
    }

    #[test]
    fn sort_keys_sort_as_the_scores() {
        let mut v = numbers(1, 2000, 3.0);
        v.extend([0.0, -0.0, 1e-45, -1e-45, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::MAX, f32::MIN]);
        v.sort_by(f32::total_cmp);
        assert!(v.windows(2).all(|w| if w[0] == w[1] { sort_key(w[0]) == sort_key(w[1]) } else { sort_key(w[0]) < sort_key(w[1]) }));
        assert_eq!((sort_key(0.0), sort_key(-0.0)), (0x8000_0000, 0x8000_0000));
    }

    fn norm_room(width: usize, rows: usize) -> Room {
        // A mean beside 0, which the norm takes off.
        let x: Vec<f32> = numbers(2, rows * width, 1.5).iter().map(|v| v + 0.75).collect();
        Room::new(row(0, rows), [floats(&numbers(1, 2 * width, 1.0)), floats(&x), vec![7; rows * width]])
    }

    #[test]
    fn the_norm() {
        for width in [3072, 256, 1028] {
            let kernel = layer_norm(width, 1e-6);
            let room = norm_room(width, 5);
            let after = each_row_alone(&kernel, &kernel, &room, &|n| [n as u32, 1, 1], &[0, width, width]);
            for r in 0..5 {
                near(&after.f32s(3)[r * width..][..width], &norm_64(&room.f32s(2)[r * width..][..width], &room.f32s(1), 1e-6), 2e-6);
            }
        }
        // All alike: the variance is 0 and the bias is left.
        let mut same = norm_room(256, 1);
        same.0[2].fill(1.5f32.to_bits());
        same.twin(&layer_norm(256, 1e-6), [1, 1, 1]);
        assert_eq!(same.0[3], same.0[1][256..]);
    }

    fn file_room(a: Attention, pos: usize, rows: usize) -> Room {
        let room = pos + rows + 1;
        Room::new(row(pos, rows), [floats(&numbers(3, 2 * a.idx_key, 1.0)), floats(&numbers(4, rows * a.rows(), 2.0)), vec![7; room * a.head], vec![7; room * a.head], vec![7; room * a.idx_key]])
    }

    #[test]
    fn a_position_is_filed_at_its_place() {
        for a in shapes() {
            let kernel = file(a, 1e-6);
            let room = file_room(a, 3, 6);
            let after = each_row_alone(&kernel, &kernel, &room, &|n| [n as u32, 1, 1], &[0, a.rows(), 0, 0, 0]);
            for (binding, len) in [(3, a.head), (4, a.head), (5, a.idx_key)] {
                assert!(after.0[binding][..3 * len].iter().chain(&after.0[binding][9 * len..]).all(|v| *v == 7), "only the run's positions");
            }
            for r in 0..6 {
                let own = &room.0[2][r * a.rows() + a.queries * a.head..];
                assert_eq!(after.0[3][(3 + r) * a.head..][..a.head], own[..a.head]);
                assert_eq!(after.0[4][(3 + r) * a.head..][..a.head], own[a.head..2 * a.head]);
                let raw = &room.f32s(2)[(r + 1) * a.rows() - a.idx_key..(r + 1) * a.rows()];
                near(&after.f32s(5)[(3 + r) * a.idx_key..][..a.idx_key], &norm_64(raw, &room.f32s(1), 1e-6), 2e-6);
            }
        }
    }

    fn scores_room(a: Attention, ctx: usize, pos: usize, rows: usize) -> Room {
        let each = a.idx_heads * a.idx_key;
        let mut idx = numbers(7, ctx * a.idx_key, 1.0);
        for (p, key) in idx.chunks_exact_mut(a.idx_key).enumerate() {
            // Among the positions keys of zeros of either sign, and one whose products are below 1.2e-38.
            match p % 16 {
                3 => key.fill(0.0),
                5 => key.fill(-0.0),
                9 => key.iter_mut().for_each(|v| *v *= 1e-39),
                _ => {}
            }
        }
        Room::new(row(pos, rows), [floats(&numbers(5, rows * each, 1.0)), floats(&numbers(6, rows * a.idx_heads, 4.0)), floats(&idx), vec![7; rows * ctx]])
    }

    #[test]
    fn scores_around_the_edge() {
        for (a, ctx) in shapes().into_iter().zip([2060, 190, 190]) {
            // Rows that see top - 3 to top + 6: the first four choose nothing.
            let (pos, rows) = (a.top - 4, 10);
            let room = scores_room(a, ctx, pos, rows);
            let strides = [a.idx_heads * a.idx_key, a.idx_heads, 0, ctx];
            let (eight, one) = (scores(a, ctx, 8), scores(a, ctx, 1));
            let mut after = room.clone();
            after.twin(&eight, score_groups(ctx, rows, 8));
            assert!(after == each_row_alone(&one, &one, &room, &|n| score_groups(ctx, n, 1), &strides), "one row a workgroup or eight");
            let (iq, iw, idx) = (room.f32s(1), room.f32s(2), room.f32s(3));
            for r in 0..rows {
                let keys = &after.0[4][r * ctx..][..ctx];
                let seen = if pos + r + 1 > a.top { pos + r + 1 } else { 0 };
                assert!(keys[seen..].iter().all(|k| *k == 7), "nothing behind what the row sees");
                for (p, key) in keys[..seen].iter().enumerate() {
                    let of = |f: usize| (0..a.idx_key).map(|k| iq[(r * a.idx_heads + f) * a.idx_key + k] as f64 * idx[p * a.idx_key + k] as f64).sum::<f64>();
                    let score: f64 = (0..a.idx_heads).map(|f| of(f).max(0.0) * iw[r * a.idx_heads + f] as f64 / ((a.idx_heads * a.idx_key) as f64).sqrt()).sum();
                    let got = if *key >> 31 == 1 { f32::from_bits(key ^ 0x8000_0000) } else { f32::from_bits(!key) };
                    near(&[got], &[score], 3e-5);
                }
            }
        }
        // Beside the edge of a workgroup's 64 positions.
        let a = Shape::small(6).attention;
        for pos in [62, 63, 64, 127] {
            let one = scores(a, 192, 1);
            each_row_alone(&scores(a, 192, 8), &one, &scores_room(a, 192, pos, 3), &|n| score_groups(192, n, score_rows(n)), &[a.idx_heads * a.idx_key, a.idx_heads, 0, 192]);
        }
    }

    /// One key by hand. The products of the four heads are 3, -5, 2 and 0, their weights 1, 7, -4 and 9: 3 - 8 = -5, times
    /// 1/sqrt(512), which is 0x3D3504F3 = 0.044194173.
    #[test]
    fn a_score_by_hand() {
        let a = Attention { top: 1, ..Shape::nano().attention };
        assert_eq!((root(512).to_bits(), root(256)), (0x3D35_04F3, 0.0625));
        let mut iq = vec![0f32; 4 * 128];
        (iq[0], iq[127], iq[128], iq[256 + 64], iq[384]) = (1.0, 0.5, -5.0, 1.0, 0.0);
        let mut idx = vec![0f32; 2 * 128];
        (idx[0], idx[127], idx[64]) = (1.0, 4.0, 2.0); // position 0; position 1 is all zeros
        let mut room = Room::new(row(1, 1), [floats(&iq), floats(&[1.0, 7.0, -4.0, 9.0]), floats(&idx), vec![7; 64]]);
        let kernel = scores(a, 64, 1);
        room.twin(&kernel, score_groups(64, 1, 1));
        let r = f32::from_bits(0x3D35_04F3);
        assert_eq!(room.0[4][..3], [!(3.0 * r - 8.0 * r).to_bits(), 0x8000_0000, 7]);
        assert!((f32::from_bits(!room.0[4][0]) + 0.220970869).abs() < 1e-7);
        room.0[4].fill(7);
        same_on_the_card(&kernel, &room, score_groups(64, 1, 1));
    }

    #[test]
    fn the_card() {
        let nano = Shape::nano().attention;
        for rows in [1, 8, 64] {
            for width in [3072, 256] {
                same_on_the_card(&layer_norm(width, 1e-6), &norm_room(width, rows), [rows as u32, 1, 1]);
            }
            for a in shapes() {
                same_on_the_card(&file(a, 1e-6), &file_room(a, 100, rows), [rows as u32, 1, 1]);
            }
            let t = score_rows(rows);
            for ctx in [4096, 32_768] {
                same_on_the_card(&scores(nano, ctx, t), &scores_room(nano, ctx, ctx - rows, rows), score_groups(ctx, rows, t));
            }
            // Rows on both sides of the edge.
            for (a, ctx) in shapes().into_iter().zip([4096, 192, 192]) {
                same_on_the_card(&scores(a, ctx, t), &scores_room(a, ctx, a.top - 3, rows), score_groups(ctx, rows, t));
            }
        }
    }
}
