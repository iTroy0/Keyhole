//! Which positions the attention reads: the `top` of the greatest score, of equal ones the lower position, in rising order.

use super::{Access, Bound, Kernel, POS};
use std::sync::Arc;

/// Of equal keys at the edge the lower positions are kept; `false` keeps the higher ones.
pub const LOWER: bool = true;

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | sort keys, [row][ctx], of the positions the row sees | read |
/// | 2 | the positions chosen, [row][top] | write |
///
/// A row that sees `top` positions or fewer is left alone: the attention reads all it sees. Dispatch (rows, 1, 1).
///
/// Nothing is sorted: three rounds count the keys by 12, 10 and 10 of their bits, the highest first, each round among the
/// keys that share the digits found before, and so find the last key kept and how many of the keys equal to it are kept. Then each thread counts what is kept in a stretch of its own, sums over the threads before it say
/// where its first one goes, and it writes them.
///
/// `ctx` is a multiple of 4.
pub fn choose(ctx: usize, top: usize) -> Kernel {
    choose_by(ctx, top, LOWER)
}

fn choose_by(ctx: usize, top: usize, lower: bool) -> Kernel {
    use Access::*;
    assert!(ctx % 4 == 0, "a row of {ctx} keys is read four at a time");
    let text = format!("{POS}\nconst CTX = {ctx}u;\nconst TOP = {top}u;\nconst LOWER = {lower};\n{CHOOSE}");
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let first = b.pos().pos as usize;
        crate::cpu::run(groups[0] as usize, &|row| {
            let sees = first + row + 1;
            if sees <= top {
                return;
            }
            // Safety: each task writes its own row.
            chosen(&b.u32s(1)[row * ctx..][..sees], lower, unsafe { b.u32s_mut(2, row * top..(row + 1) * top) });
        });
    };
    let name = format!("choose {top} of ctx {ctx}, the {} of equal ones", if lower { "lower" } else { "higher" });
    Kernel { name, text, constants: vec![], access: vec![Uniform, Read, Write], twin: Arc::new(twin) }
}

/// The positions of the `out.len()` greatest keys, rising.
fn chosen(keys: &[u32], lower: bool, out: &mut [u32]) {
    // The first in this order are kept: the greater key, of equal ones the position the rule prefers.
    let mut order: Vec<u64> = keys.iter().zip(0u32..).map(|(&k, p)| (!k as u64) << 32 | if lower { p } else { !p } as u64).collect();
    let top = out.len();
    order.select_nth_unstable(top - 1);
    out.iter_mut().zip(&order).for_each(|(out, v)| *out = if lower { *v as u32 } else { !(*v as u32) });
    out.sort_unstable();
}

/// The counting rounds take the row's vec4s in turn, thread l the vec4s l, l + 256, l + 512, ..., so that the threads side
/// by side read side by side: a count does not mind the order. The last part needs the positions' order: a thread has a stretch
/// of the row, cut into 32 pieces, and remembers which of them hold a key at or above the edge, so that only those are read
/// again to be written. Everywhere four reads are asked for before the first is waited for.
///
/// No vector is indexed by a loop's counter: some drivers compute that wrong (`crate::unroll`).
///
/// Scores of exactly 0 are common (every head's product below 0), and additions to one counter are made one after another:
/// each thread counts its zeros by itself and adds them at once.
const CHOOSE: &str = "
const ZERO = 0x80000000u;
@group(0) @binding(1) var<storage, read> keys: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> chosen: array<u32>;
var<workgroup> count: array<atomic<u32>, 4096>;
var<workgroup> part: array<vec2<u32>, 256>;
var<workgroup> found: vec2<u32>;

// The sum of `mine` over the threads before this one. Two calls have a barrier between them.
fn before(lane: u32, mine: vec2<u32>) -> vec2<u32> {
    part[lane] = mine;
    for (var d = 1u; d < 256u; d *= 2u) {
        workgroupBarrier();
        if ((lane & d) != 0u) {
            part[lane] += part[(lane & ~(d - 1u)) - 1u];
        }
    }
    return part[lane] - mine;
}

// Counts the keys of vec4 v among the n whose bits above the digit are `high`; returns how many are 0, which are not counted.
fn counted(four: vec4<u32>, v: u32, n: u32, shift: u32, bits: u32, high: u32) -> u32 {
    return one(four.x, 4u * v < n, shift, bits, high) + one(four.y, 4u * v + 1u < n, shift, bits, high)
        + one(four.z, 4u * v + 2u < n, shift, bits, high) + one(four.w, 4u * v + 3u < n, shift, bits, high);
}

fn one(key: u32, here: bool, shift: u32, bits: u32, high: u32) -> u32 {
    if (here && key != ZERO && ((key >> shift) >> bits) == high) {
        atomicAdd(&count[(key >> shift) & ((1u << bits) - 1u)], 1u);
    }
    return u32(here && key == ZERO);
}

// How many keys of vec4 v, among n, are above the edge and how many at it.
fn beside(four: vec4<u32>, v: u32, n: u32, edge: u32) -> vec2<u32> {
    let here = 4u * v + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(n);
    let above = select(vec4<u32>(), vec4<u32>(1u), (four > vec4<u32>(edge)) & here);
    let at = select(vec4<u32>(), vec4<u32>(1u), (four == vec4<u32>(edge)) & here);
    return vec2<u32>(above.x + above.y + above.z + above.w, at.x + at.y + at.z + at.w);
}

// Among the n keys whose bits above the digit are `high`: the digit of the key that is number `most` from the top. Returns
// `high` with the digit behind it, and which number the key is among those that share it.
fn digit(lane: u32, row_at: u32, n: u32, shift: u32, bits: u32, high: u32, most: u32) -> vec2<u32> {
    let mask = (1u << bits) - 1u;
    let per = (mask + 1u) / 256u;
    for (var i = 0u; i < per; i++) {
        atomicStore(&count[lane * per + i], 0u);
    }
    workgroupBarrier();
    var zeros = 0u;
    let last = (n - 1u) / 4u;
    for (var v = lane; v <= last; v += 1024u) {
        let a = keys[row_at + v];
        let b = keys[row_at + min(v + 256u, last)];
        let c = keys[row_at + min(v + 512u, last)];
        let d = keys[row_at + min(v + 768u, last)];
        zeros += counted(a, v, n, shift, bits, high);
        zeros += counted(b, v + 256u, n, shift, bits, high);
        zeros += counted(c, v + 512u, n, shift, bits, high);
        zeros += counted(d, v + 768u, n, shift, bits, high);
    }
    if (zeros > 0u && ((ZERO >> shift) >> bits) == high) {
        atomicAdd(&count[(ZERO >> shift) & mask], zeros);
    }
    workgroupBarrier();
    // Thread 0 has the greatest digits.
    var mine = 0u;
    for (var i = 0u; i < per; i++) {
        mine += atomicLoad(&count[mask - (lane * per + i)]);
    }
    var above = before(lane, vec2<u32>(mine, 0u)).x;
    if (above < most && above + mine >= most) {
        for (var i = 0u; i < per; i++) {
            let c = atomicLoad(&count[mask - (lane * per + i)]);
            if (above + c >= most) {
                found = vec2<u32>(mask - (lane * per + i), above);
                break;
            }
            above += c;
        }
    }
    workgroupBarrier();
    return vec2<u32>((high << bits) | found.x, most - found.y);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = pp.pos + group.x + 1u;
    if (n <= TOP) {
        return;
    }
    let row_at = group.x * (CTX / 4u);
    let first = digit(lane, row_at, n, 20u, 12u, 0u, TOP);
    let second = digit(lane, row_at, n, 10u, 10u, first.x, first.y);
    let third = digit(lane, row_at, n, 0u, 10u, second.x, second.y);
    let edge = third.x; // the last key kept
    let kept = third.y; // how many equal to it are
    // The equal ones passed over before the first that is kept.
    let skip = select(atomicLoad(&count[edge & 1023u]) - kept, 0u, LOWER);

    let fours = (n + 3u) / 4u;
    let each = (fours + 255u) / 256u; // a thread's vec4s
    let size = (each + 31u) / 32u; // a piece's
    let start = min(lane * each, fours);
    let end = min(start + each, fours);
    var mine = vec2<u32>(); // keys above the edge, keys at it
    var marks = 0u;
    for (var v = start; v < end; v += 4u) {
        let a = beside(keys[row_at + v], v, n, edge);
        let b = beside(keys[row_at + min(v + 1u, fours - 1u)], v + 1u, select(0u, n, v + 1u < end), edge);
        let c = beside(keys[row_at + min(v + 2u, fours - 1u)], v + 2u, select(0u, n, v + 2u < end), edge);
        let d = beside(keys[row_at + min(v + 3u, fours - 1u)], v + 3u, select(0u, n, v + 3u < end), edge);
        mine += a + b + c + d;
        let i = v - start;
        marks |= select(0u, 1u << (i / size), a.x + a.y > 0u);
        marks |= select(0u, 1u << ((i + 1u) / size), b.x + b.y > 0u);
        marks |= select(0u, 1u << ((i + 2u) / size), c.x + c.y > 0u);
        marks |= select(0u, 1u << ((i + 3u) / size), d.x + d.y > 0u);
    }
    let earlier = before(lane, mine);
    var greater = earlier.x;
    var equal = earlier.y;
    while (marks != 0u) {
        let i = firstTrailingBit(marks);
        marks &= marks - 1u;
        for (var v = start + i * size; v < min(start + (i + 1u) * size, end); v++) {
            var four = keys[row_at + v]; // the next key in x
            for (var p = 4u * v; p < min(4u * v + 4u, n); p++) {
                let key = four.x;
                four = four.yzwx;
                if (key < edge) {
                    continue;
                }
                let at = group.x * TOP + greater + min(max(equal, skip) - skip, kept);
                if (key > edge) {
                    chosen[at] = p;
                    greater += 1u;
                } else {
                    if (equal >= skip && equal - skip < kept) {
                        chosen[at] = p;
                    }
                    equal += 1u;
                }
            }
        }
    }
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo_kernels::indexer::sort_key;
    use crate::nemo_kernels::indexer::tests::{each_row_alone, row};
    use crate::nemo_kernels::testing::{Room, numbers, same_on_the_card, text_is_sound};

    /// The text's steps, transcribed: `n` keys of a row, 256 threads one after another between two barriers.
    fn steps(keys: &[u32], top: usize, lower: bool) -> Vec<u32> {
        const THREADS: usize = 256;
        let n = keys.len();
        let before = |mine: &[[usize; 2]]| -> Vec<[usize; 2]> {
            let mut part = mine.to_vec();
            let mut d = 1;
            while d < THREADS {
                for lane in (0..THREADS).filter(|lane| lane & d != 0) {
                    let from = part[(lane & !(d - 1)) - 1];
                    part[lane] = [part[lane][0] + from[0], part[lane][1] + from[1]];
                }
                d *= 2;
            }
            (0..THREADS).map(|l| [part[l][0] - mine[l][0], part[l][1] - mine[l][1]]).collect()
        };
        let mut count = vec![];
        let mut digit = |shift: u32, bits: u32, high: u32, most: usize| -> (u32, usize) {
            let digits = 1usize << bits;
            count = vec![0usize; digits];
            for lane in 0..THREADS {
                for v in (lane..n.div_ceil(4)).step_by(THREADS) {
                    for p in (4 * v..4 * v + 4).filter(|p| *p < n) {
                        if (keys[p] >> shift) as u64 >> bits == high as u64 {
                            count[(keys[p] >> shift) as usize & (digits - 1)] += 1;
                        }
                    }
                }
            }
            let per = digits / THREADS;
            let of = |lane: usize| (lane * per..(lane + 1) * per).map(|i| digits - 1 - i);
            let mine: Vec<[usize; 2]> = (0..THREADS).map(|l| [of(l).map(|d| count[d]).sum(), 0]).collect();
            let mut found = vec![];
            for (lane, [above, _]) in before(&mine).into_iter().enumerate() {
                if above < most && above + mine[lane][0] >= most {
                    let mut above = above;
                    for d in of(lane) {
                        if above + count[d] >= most {
                            found.push((high << bits | d as u32, most - above));
                            break;
                        }
                        above += count[d];
                    }
                }
            }
            assert_eq!(found.len(), 1, "one thread finds the digit");
            found[0]
        };
        let (high, most) = digit(20, 12, 0, top);
        let (high, most) = digit(10, 10, high, most);
        let (edge, kept) = digit(0, 10, high, most);
        let skip = if lower { 0 } else { count[edge as usize & 1023] - kept };
        let each = n.div_ceil(4).div_ceil(THREADS);
        let stretch = |lane: usize| (lane * each * 4..(lane + 1) * each * 4).filter(|p| *p < n);
        assert_eq!((0..THREADS).map(|l| stretch(l).count()).sum::<usize>(), n, "every position is some thread's");
        let mine: Vec<[usize; 2]> = (0..THREADS).map(|l| [stretch(l).filter(|p| keys[*p] > edge).count(), stretch(l).filter(|p| keys[*p] == edge).count()]).collect();
        let mut out = vec![u32::MAX; top];
        for (lane, [mut greater, mut equal]) in before(&mine).into_iter().enumerate() {
            for p in stretch(lane).filter(|p| keys[*p] >= edge) {
                let at = greater + (equal.max(skip) - skip).min(kept);
                let mut put = || assert_eq!(std::mem::replace(&mut out[at], p as u32), u32::MAX, "a place is written once");
                if keys[p] > edge {
                    put();
                    greater += 1;
                } else {
                    if equal >= skip && equal - skip < kept {
                        put();
                    }
                    equal += 1;
                }
            }
        }
        out
    }

    /// Keys of so many positions: scores apart; half of them zeros of both signs; few different ones; nearly all 0; all alike;
    /// any bits at all; the first digit shared; the first two shared.
    fn keys(kind: usize, n: usize) -> Vec<u32> {
        let v = numbers(kind as u64 + 10, n, 1.0);
        let sign = numbers(20, n, 1.0);
        let any = |i: usize| v[i].to_bits().wrapping_mul(0x9E37_79B9);
        let key = |i: usize| match kind {
            0 => sort_key(v[i]),
            1 => sort_key(v[i].max(0.0) * sign[i].signum()),
            2 => sort_key((v[i] * 2.0).round() / 2.0),
            3 => sort_key(if v[i] > 1.6 { v[i] } else { 0.0 }),
            4 => sort_key(-0.25),
            5 => any(i),
            6 => 0xC01 << 20 | any(i) >> 12,
            _ => 0x3F_FFFF << 10 | any(i) >> 22,
        };
        (0..n).map(key).collect()
    }

    fn sorted(keys: &[u32], top: usize, lower: bool) -> Vec<u32> {
        let mut order: Vec<u32> = (0..keys.len() as u32).collect();
        order.sort_by_key(|&p| (std::cmp::Reverse(keys[p as usize]), if lower { p } else { u32::MAX - p }));
        order.truncate(top);
        order.sort();
        order
    }

    #[test]
    fn texts() {
        for (ctx, top) in [(4096, 2048), (262_144, 2048), (4096, 6), (4096, 100), (192, 6), (192, 100)] {
            text_is_sound(&choose(ctx, top));
        }
        text_is_sound(&choose_by(4096, 2048, !LOWER));
    }

    #[test]
    fn the_steps_the_twin_and_a_sort_agree() {
        for (n, top) in [(7, 6), (101, 100), (150, 6), (1025, 100), (2049, 2048), (2050, 2048), (4096, 2048), (32_768, 2048), (32_769, 2048), (40_001, 100)] {
            for kind in 0..8 {
                for lower in [true, false] {
                    let keys = keys(kind, n);
                    let want = sorted(&keys, top, lower);
                    assert!(steps(&keys, top, lower) == want, "the steps, {n} keys of kind {kind}, lower {lower}");
                    let mut out = vec![0; top];
                    chosen(&keys, lower, &mut out);
                    assert!(out == want, "the twin, {n} keys of kind {kind}, lower {lower}");
                }
            }
        }
    }

    #[test]
    fn of_equal_keys_the_lower_or_the_higher_positions() {
        let mut out = [0; 3];
        chosen(&[5, 9, 5, 5, 5, 1], true, &mut out);
        assert_eq!(out, [0, 1, 2]);
        chosen(&[5, 9, 5, 5, 5, 1], false, &mut out);
        assert_eq!(out, [1, 3, 4]);
    }

    /// Rows whose keys are of every kind in turn, behind what each sees the greatest key there is.
    fn room(ctx: usize, top: usize, pos: usize, rows: usize) -> Room {
        let all = (0..rows).flat_map(|r| {
            let mut keys = keys(r % 8, ctx);
            keys[pos + r + 1..].fill(u32::MAX);
            keys
        });
        Room::new(row(pos, rows), [all.collect(), vec![7; rows * top]])
    }

    #[test]
    fn a_run_is_its_rows_and_the_first_rows_choose_nothing() {
        for (ctx, top) in [(2060, 2048), (64, 6), (192, 100)] {
            let kernel = choose(ctx, top);
            let room = room(ctx, top, top - 4, 12);
            let after = each_row_alone(&kernel, &kernel, &room, &|n| [n as u32, 1, 1], &[ctx, top]);
            for r in 0..12 {
                let (sees, got) = (top - 3 + r, &after.0[2][r * top..][..top]);
                match sees > top {
                    true => assert_eq!(got, sorted(&room.0[1][r * ctx..][..sees], top, LOWER)),
                    false => assert!(got.iter().all(|v| *v == 7)),
                }
            }
        }
    }

    #[test]
    fn the_card() {
        for rows in [1, 8, 64] {
            for (ctx, top) in [(4096, 2048), (32_768, 2048), (192, 6), (192, 100)] {
                same_on_the_card(&choose(ctx, top), &room(ctx, top, ctx - rows, rows), [rows as u32, 1, 1]);
            }
            for (ctx, top) in [(4096, 2048), (192, 6), (192, 100)] {
                same_on_the_card(&choose(ctx, top), &room(ctx, top, top - 4, rows), [rows as u32, 1, 1]); // the edge
            }
        }
        same_on_the_card(&choose_by(4096, 2048, !LOWER), &room(4096, 2048, 4000, 12), [12, 1, 1]);
        same_on_the_card(&choose(262_144, 2048), &room(262_144, 2048, 262_136, 8), [8, 1, 1]);
        // A thread's stretch is 32 vec4s up to 32,768 keys, then 33 in pieces of two; and one of no round number.
        same_on_the_card(&choose(65_536, 2048), &room(65_536, 2048, 32_740, 64), [64, 1, 1]);
        same_on_the_card(&choose(131_072, 2048), &room(131_072, 2048, 99_990, 16), [16, 1, 1]);
    }
}
