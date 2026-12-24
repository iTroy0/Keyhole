//! The indexer (section 7): its queries and keys (`idx_prep`, `idx_pool`), its scores of
//! blocks of four positions (`idx_scores`) and its choice of the best (`idx_select`).

use super::*;

/// The indexer's sum of squares over a head of 128, as a tree (IDX_PREP, IDX_POOL).
const SQUARES: &str = r#"
const DIM = 128u;
const HALF = 32u;   // RoPE turns dims i and i + HALF together, for i < HALF
var<workgroup> sq: array<f32, 128>;
var<workgroup> normed: array<f32, 128>;

// v / sqrt(mean of the head's v² + EPS) ⊙ gamma, then turned by RoPE to position `at`: thread t's dim.
fn norm_turn(t: u32, v: f32, gamma: f32, at: u32) -> f32 {
    sq[t] = v * v;
    for (var half = 64u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (t < half) {
            sq[t] += sq[t + half];
        }
    }
    workgroupBarrier();
    normed[t] = v * inverseSqrt(sq[0] / f32(DIM) + EPS) * gamma;
    workgroupBarrier();
    var o = normed[t];
    if (t < 2u * HALF) {
        let c = rope[at * 2u * HALF + t % HALF];
        let s = rope[at * 2u * HALF + HALF + t % HALF];
        let other = normed[(t + HALF) % (2u * HALF)];
        o = normed[t] * c + select(-other, other, t >= HALF) * s;
    }
    return o;
}
"#;

/// The indexer's query and raw key (section 7): of each position's W_iq h and W_ik h (one
/// product, `iqk`), the 4 query heads normed and turned to the position, and the raw key filed
/// as it is, in a ring of RAW_RING positions (`raw_ring`): a raw key is read once, by IDX_POOL when
/// its block of four is complete, and never again. Workgroups (head, position), head 4 the key;
/// 128 threads, one per dimension. Dispatch (5, count).
const IDX_PREP: &str = r#"
override EPS: f32;
override RAW_RING: u32;    // positions `raw` holds, a multiple of 4

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> iqk: array<f32>;            // [position][4 query heads, the key][DIM]
@group(0) @binding(2) var<storage, read> qnorm: array<f32>;          // [DIM]
@group(0) @binding(3) var<storage, read> rope: array<f32>;           // [position][HALF cosines, HALF sines]
@group(0) @binding(4) var<storage, read_write> iq: array<f32>;       // [position][4][DIM]
@group(0) @binding(5) var<storage, read_write> raw: array<f32>;      // [position in the context % RAW_RING][DIM]

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let head = group.x;
    let at = group.y;
    let pos = pp.pos + at;
    let v = iqk[(at * 5u + head) * DIM + t];
    if (head == 4u) {
        raw[(pos % RAW_RING) * DIM + t] = v;
        return;
    }
    iq[(at * 4u + head) * DIM + t] = norm_turn(t, v, qnorm[t], pos);
}
"#;

/// The indexer's pooled keys (section 7): at each position of the run that completes a block of
/// 4, the mean of the block's raw keys, normed and turned to the block's first position. The
/// block's four are side by side in the ring (it holds a multiple of 4 positions). One
/// workgroup per position of the run, 128 threads. Dispatch (count).
const IDX_POOL: &str = r#"
override EPS: f32;
override RAW_RING: u32;    // positions `raw` holds, a multiple of 4

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> raw: array<f32>;            // [position in the context % RAW_RING][DIM]
@group(0) @binding(2) var<storage, read> knorm: array<f32>;          // [DIM]
@group(0) @binding(3) var<storage, read> rope: array<f32>;
@group(0) @binding(4) var<storage, read_write> pooled: array<f32>;   // [block][DIM]

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let p = pp.pos + group.x;
    if (p % 4u != 3u) {
        return;
    }
    let s = p - 3u; // the block's first position
    let r = s % RAW_RING; // and where its raw keys start
    let mean = (raw[r * DIM + t] + raw[(r + 1u) * DIM + t] + raw[(r + 2u) * DIM + t] + raw[(r + 3u) * DIM + t]) / 4.0;
    pooled[p / 4u * DIM + t] = norm_turn(t, mean, knorm[t], s);
}
"#;

/// Blocks a workgroup of IDX_SCORES takes: its dispatch is (ROW / IDX_TILE, count).
pub const IDX_TILE: usize = 32;

/// The indexer's scores (section 7): of each position of the run that sees more complete blocks
/// than BUDGET, every such block's Σ over the 4 heads of max(0, iq_e · K_b) / sqrt(128), as
/// bits, into `scores` for IDX_SELECT: a row a position of the run, as long as the context has
/// blocks. A workgroup takes a tile of TILE blocks for up to RUN positions of the run (for one
/// where the run's last position sees fewer than SPREAD blocks: so few tiles want more
/// workgroups; a run of 4 at 2,100 positions 45 us for 68, at 10,000 99 for 91). It reads
/// the tile's pooled keys and the positions' queries into workgroup memory, each wave's loads on
/// consecutive bytes and every thread asking for all its loads before it stores the first; then
/// a thread takes a block and a head, its sum over the head's dims in order as DOT4 writes it,
/// and the four heads' max(0, .) are added in order. So a position's scores are the same bits
/// in a run of any length, and a key is read once for RUN positions. (A thread a block reading
/// its own key, a wave's load touched 64 lines: at 131,000 positions the keys came at 268 GB/s,
/// 0.75 ms a token over the 12 layers; this way at 490 GB/s, 0.41 ms; `kbench indexer`.)
/// Dispatch (ROW / IDX_TILE, count): the workgroups past the run's RUN-th return at once.
const IDX_SCORES: &str = r#"
override BUDGET: u32;
override ROW: u32;     // blocks a row of `scores` holds, a multiple of 64
override SPREAD: u32 = 1024u; // blocks below which a workgroup takes one position of the run
const DIM4 = 32u;      // a head's 128 dims, four at a time
const TILE = 32u;      // blocks a workgroup takes (IDX_TILE)
const T = 128u;        // its threads: a block and a head each
const RUN = 4u;        // positions of the run a workgroup takes
const KEY = 33u;       // a block's key in workgroup memory: its 32 vec4 and one of room, so that the threads' reads of their own blocks fall in other banks

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> iq: array<vec4<f32>>;       // [position][4][DIM]
@group(0) @binding(2) var<storage, read> pooled: array<vec4<f32>>;   // [block][DIM]
@group(0) @binding(3) var<storage, read_write> scores: array<u32>;   // [position][ROW]

var<workgroup> keys: array<vec4<f32>, 1056>;  // [block of the tile][KEY]
var<workgroup> qs: array<vec4<f32>, 512>;     // [position of the run][head][DIM4]
var<workgroup> heads: array<f32, 512>;        // [position of the run][head][block of the tile]: max(0, the head's sum)

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    // Where the run's last position sees fewer than SPREAD blocks, the tiles are few: then a
    // workgroup takes one position, so that more workgroups share the work.
    let one = (pp.pos + pp.count) / 4u < SPREAD;
    let first = select(group.y * RUN, group.y, one);
    let end = min(first + select(RUN, 1u, one), pp.count);
    let tile = group.x * TILE;
    let seen = (pp.pos + end) / 4u; // complete blocks the last of the workgroup's positions sees
    if (first >= pp.count || seen <= BUDGET || tile >= seen) {
        return;
    }
    // The tile's 32 blocks of 32 vec4 and the run's 4 positions of 4 heads of 32 vec4, a thread
    // every 128th; past the last block seen or the run's last position a load reads the last one
    // again, unused.
    let last_key = seen * DIM4 - 1u;
    let k0 = pooled[min(tile * DIM4 + lane, last_key)];
    let k1 = pooled[min(tile * DIM4 + T + lane, last_key)];
    let k2 = pooled[min(tile * DIM4 + 2u * T + lane, last_key)];
    let k3 = pooled[min(tile * DIM4 + 3u * T + lane, last_key)];
    let k4 = pooled[min(tile * DIM4 + 4u * T + lane, last_key)];
    let k5 = pooled[min(tile * DIM4 + 5u * T + lane, last_key)];
    let k6 = pooled[min(tile * DIM4 + 6u * T + lane, last_key)];
    let k7 = pooled[min(tile * DIM4 + 7u * T + lane, last_key)];
    let last_q = end * 4u * DIM4 - 1u;
    let q0 = iq[min(first * 4u * DIM4 + lane, last_q)];
    let q1 = iq[min(first * 4u * DIM4 + T + lane, last_q)];
    let q2 = iq[min(first * 4u * DIM4 + 2u * T + lane, last_q)];
    let q3 = iq[min(first * 4u * DIM4 + 3u * T + lane, last_q)];
    let j = lane / DIM4 * KEY + lane % DIM4; // where the thread's first vec4 of keys goes; each next one 4 blocks on
    keys[j] = k0;
    keys[j + 4u * KEY] = k1;
    keys[j + 8u * KEY] = k2;
    keys[j + 12u * KEY] = k3;
    keys[j + 16u * KEY] = k4;
    keys[j + 20u * KEY] = k5;
    keys[j + 24u * KEY] = k6;
    keys[j + 28u * KEY] = k7;
    qs[lane] = q0;
    qs[T + lane] = q1;
    qs[2u * T + lane] = q2;
    qs[3u * T + lane] = q3;
    workgroupBarrier();
    let g = lane / TILE; // the thread's head
    let bb = lane % TILE; // and block of the tile
    for (var at = first; at < end; at++) {
        let blocks = (pp.pos + at + 1u) / 4u;
        let r = at - first;
        if (blocks > BUDGET && tile + bb < blocks) {
            var d = 0.0;
            for (var k = 0u; k < DIM4; k++) {
                d = dot4(qs[(r * 4u + g) * DIM4 + k], keys[bb * KEY + k], d);
            }
            heads[(r * 4u + g) * TILE + bb] = max(d, 0.0);
        }
    }
    workgroupBarrier();
    for (var i = lane; i < RUN * TILE; i += T) {
        let r = i / TILE;
        let at = first + r;
        let b = tile + i % TILE;
        let h = r * 4u * TILE + i % TILE;
        let blocks = (pp.pos + at + 1u) / 4u;
        if (at < end && blocks > BUDGET && b < blocks) {
            let s = heads[h] + heads[h + TILE] + heads[h + 2u * TILE] + heads[h + 3u * TILE];
            scores[at * ROW + b] = bitcast<u32>(s / sqrt(128.0)) & 0x7fffffffu; // a score of -0 as 0
        }
    }
}
"#;

/// The indexer's choice (section 7) for each position that sees more complete blocks than
/// BUDGET: of the scores IDX_SCORES left, the BUDGET best are chosen. Of equal scores this keeps
/// the lower blocks, where lab/qwen4.py keeps what `torch.topk` returns and llama.cpp what its
/// sort does: only exact ties differ (scores of 0 would tie; section 14 saw none, and over 2,150
/// tokens at the file's budget none decided). Scores are not negative, so their bits sort as
/// they do, and the BUDGET-th best score is found on its bits in three rounds: a first digit of
/// 12 bits over every score, then two of 10 and 9 over the scores of the first digit's bin. As
/// the scores are read a second time, the blocks above that bin are marked in a bitmap, and the
/// bin's scores and blocks are kept in workgroup memory if they are at most CAP; then the bin's
/// chosen blocks are marked too, and the bitmap gives every chosen block in order. Where the bin
/// holds more than CAP scores, or more scores equal the last chosen one than are chosen, the two
/// rounds and the writing read the scores again: each thread a run of blocks, those above the
/// last chosen score and of those equal to it the first. A thread asks for AHEAD loads at once,
/// and counts a run of scores of one digit with one add, so that scores of one size do not
/// queue at one bin. (Four rounds of 8 bits in 256 threads counted nearly every score in the
/// first round's one or two bins, and every round and the writing read all the scores: 1.01 ms
/// a token at 131,000 positions; this way 0.18; `kbench indexer`.) One workgroup of WG threads
/// per position of the run; a position within the budget is left alone (ATTEND reads every
/// position for it). Dispatch (count).
///
/// Its workgroup memory is one array (`hist`) of POOL words beside `counts`: 32,688 bytes up to a
/// context of about 780,000 positions, under the 32 KB the RX 9070 XT's driver gives
/// (`maxComputeSharedMemorySize`), where the first round's bins, the bitmap, the bin's kept
/// scores and their blocks each had an array of their own: 36.9 KB and ctx / 32 bytes more, 45.1 KB
/// at 262,144 and 53.3 KB at 524,288. The first round's 4,096 bins are done with before the
/// bitmap (from MARKS) is cleared and the scores are kept; the later rounds take the first 1,024
/// bins; the kept scores and their blocks follow the bitmap, as many as the rest of POOL holds up
/// to CAP: CAP itself (2,048) up to a row of 64,512 blocks (some 258,000 positions), 2,032 at
/// 262,144, 1,008 at 524,288 (a bin of more takes the way that reads the scores again). Nothing
/// else changed: the same blocks are chosen and written in the same order (`kbench indexer`,
/// results/long-context.md, "Past 262,144 in the engine").
const IDX_SELECT: &str = r#"
override BUDGET: u32;
override ROW: u32;           // blocks a row of `scores` holds, a multiple of 64
override CAP: u32 = 2048u;   // scores of the first digit's bin that workgroup memory holds at most
const WG = 1024u;            // threads
const BINS = 4096u;          // the first digit: bits 30 to 19 (a score's sign bit is 0)
const POOL = POOL_WORDSu;    // `hist`'s words (idx_select_rows)
const MARKS = 1024u;         // where in `hist` the bitmap is: past the later rounds' 1,024 bins
const LOW = 0x7ffffu;        // the bits below it
const AHEAD = 8u;            // loads a thread asks for at once

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> scores: array<vec4<u32>>;   // [position][ROW / 4]: each block's score, as bits (IDX_SCORES)
@group(0) @binding(2) var<storage, read_write> chosen: array<u32>;   // [position][BUDGET]

// A round's scores by digit; once the first round is done, from MARKS the chosen blocks, a bit each
// (ROW / 32 words), and after them the low bits of the scores in the first digit's bin (`held`),
// then their blocks (`held_at`).
var<workgroup> hist: array<atomic<u32>, POOL>;
var<workgroup> counts: array<u32, WG>;
var<workgroup> digit: vec3<u32>;                      // a round's digit, how many are above it, how many at it
var<workgroup> kept: atomic<u32>;                     // how many `held` has
var<workgroup> quick: u32;                            // 1: the chosen blocks are the marked ones

// The sum of c over the threads after this one (all threads call it).
fn after(lane: u32, c: u32) -> u32 {
    workgroupBarrier();
    counts[lane] = c;
    for (var step = 1u; step < WG; step <<= 1u) {
        workgroupBarrier();
        var add = 0u;
        if (lane + step < WG) {
            add = counts[lane + step];
        }
        workgroupBarrier();
        counts[lane] += add;
    }
    workgroupBarrier();
    return counts[lane] - c;
}

// The sum of c over the threads before this one (all threads call it).
fn before(lane: u32, c: u32) -> u32 {
    workgroupBarrier();
    counts[lane] = c;
    for (var step = 1u; step < WG; step <<= 1u) {
        workgroupBarrier();
        var add = 0u;
        if (lane >= step) {
            add = counts[lane - step];
        }
        workgroupBarrier();
        counts[lane] += add;
    }
    workgroupBarrier();
    return counts[lane] - c;
}

// One more score of digit d in a thread's run of one digit (r: the digit, how many); a run
// ends in one add to its bin.
fn tally(r: ptr<function, vec2<u32>>, d: u32) {
    if (d != (*r).x) {
        if ((*r).y > 0u) {
            atomicAdd(&hist[(*r).x], (*r).y);
        }
        *r = vec2<u32>(d, 0u);
    }
    (*r).y += 1u;
}

fn tallied(r: vec2<u32>) {
    if (r.y > 0u) {
        atomicAdd(&hist[r.x], r.y);
    }
}

fn mark(b: u32) {
    atomicOr(&hist[MARKS + b / 32u], 1u << (b % 32u));
}

// The first digits of quad q's scores, those of blocks below `blocks`.
fn first_digits(r: ptr<function, vec2<u32>>, q: u32, blocks: u32, v: vec4<u32>) {
    for (var c = 0u; c < 4u; c++) {
        if (4u * q + c < blocks) {
            tally(r, v[c] >> 19u);
        }
    }
}

// Of quad q's scores, those above the bin d1 marked, those in it kept: their low bits from
// `held`, their blocks `cap` words on.
fn keep(q: u32, blocks: u32, d1: u32, v: vec4<u32>, held: u32, cap: u32) {
    for (var c = 0u; c < 4u; c++) {
        let d = v[c] >> 19u;
        if (4u * q + c < blocks && d >= d1) {
            if (d > d1) {
                mark(4u * q + c);
            } else {
                let k = atomicAdd(&kept, 1u);
                atomicStore(&hist[held + k], v[c] & LOW);
                atomicStore(&hist[held + cap + k], 4u * q + c);
            }
        }
    }
}

// Of the first `bins` bins (a power of two), the largest digit d with at least `left` scores at
// d or above: `digit` = (d, how many are above d, how many at d). All threads call it.
fn find(lane: u32, bins: u32, left: u32) {
    let per = max(bins / WG, 1u); // bins a thread takes, in order
    let first = lane * per;
    var mine = 0u;
    for (var i = 0u; i < per; i++) {
        if (first + i < bins) {
            mine += atomicLoad(&hist[first + i]);
        }
    }
    var above = after(lane, mine);
    for (var i = per; i > 0u; i--) {
        let d = first + i - 1u;
        if (d < bins) {
            let c = atomicLoad(&hist[d]);
            if (above < left && above + c >= left) {
                digit = vec3<u32>(d, above, c);
            }
            above += c;
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.x;
    let blocks = (pp.pos + at + 1u) / 4u;
    if (blocks <= BUDGET) {
        return;
    }
    let row = at * (ROW / 4u); // where the position's scores are, four at a time
    let quads = (blocks + 3u) / 4u;
    for (var i = lane; i < BINS; i += WG) {
        atomicStore(&hist[i], 0u);
    }
    if (lane == 0u) {
        atomicStore(&kept, 0u);
    }
    workgroupBarrier();
    // The first round: every score's first digit, a thread asking for AHEAD quads at once (past
    // the last quad, the last again: not counted).
    var r = vec2<u32>(0u, 0u);
    for (var base = 0u; base < quads; base += AHEAD * WG) {
        var v: array<vec4<u32>, AHEAD>;
        for (var i = 0u; i < AHEAD; i++) {
            v[i] = scores[row + min(base + i * WG + lane, quads - 1u)];
        }
        for (var i = 0u; i < AHEAD; i++) {
            first_digits(&r, base + i * WG + lane, blocks, v[i]);
        }
    }
    tallied(r);
    workgroupBarrier();
    find(lane, BINS, BUDGET);
    let d1 = digit.x;
    var left = BUDGET - digit.y; // of the first digit's bin, how many are chosen
    let many = digit.z;
    workgroupBarrier(); // all have read digit before it is written again
    // The first round's bins are done with: the bitmap, then the bin's scores and blocks.
    for (var i = lane; i < ROW / 32u; i += WG) {
        atomicStore(&hist[MARKS + i], 0u);
    }
    let held = MARKS + ROW / 32u;
    let cap = min(CAP, (POOL - min(held, POOL)) / 2u);
    workgroupBarrier();
    let fits = many <= cap;
    if (fits) {
        // The blocks above the bin are chosen; the bin's scores are kept.
        for (var base = 0u; base < quads; base += AHEAD * WG) {
            var v: array<vec4<u32>, AHEAD>;
            for (var i = 0u; i < AHEAD; i++) {
                v[i] = scores[row + min(base + i * WG + lane, quads - 1u)];
            }
            for (var i = 0u; i < AHEAD; i++) {
                keep(base + i * WG + lane, blocks, d1, v[i], held, cap);
            }
        }
    }
    var lo = d1 << 19u;
    var ties = 0u;
    for (var round = 0u; round < 2u; round++) {
        let sh = select(0u, 9u, round == 0u);   // the digit's lowest bit: bits 18 to 9, then 8 to 0
        let top = select(9u, 19u, round == 0u); // the bit above it
        let mask = (1u << (top - sh)) - 1u;
        for (var i = lane; i < 1024u; i += WG) {
            atomicStore(&hist[i], 0u);
        }
        workgroupBarrier();
        r = vec2<u32>(0u, 0u);
        if (fits) {
            let want = (lo & LOW) >> top;
            for (var i = lane; i < many; i += WG) {
                let v = atomicLoad(&hist[held + i]);
                if (v >> top == want) {
                    tally(&r, (v >> sh) & mask);
                }
            }
        } else {
            let want = lo >> top;
            for (var q = lane; q < quads; q += WG) {
                let v = scores[row + q];
                for (var c = 0u; c < 4u; c++) {
                    if (4u * q + c < blocks && v[c] >> top == want) {
                        tally(&r, (v[c] >> sh) & mask);
                    }
                }
            }
        }
        tallied(r);
        workgroupBarrier();
        find(lane, mask + 1u, left);
        lo |= digit.x << sh;
        left -= digit.y;
        ties = digit.z; // after the last round: the scores equal to lo, of which `left` are chosen
        workgroupBarrier(); // all have read digit before the next round writes it
    }
    if (lane == 0u) {
        quick = u32(fits && ties == left);
    }
    if (workgroupUniformLoad(&quick) == 1u) {
        for (var i = lane; i < many; i += WG) {
            if (atomicLoad(&hist[held + i]) >= (lo & LOW)) {
                mark(atomicLoad(&hist[held + cap + i]));
            }
        }
        workgroupBarrier();
        // Each thread a run of the bitmap's words, its blocks written in order.
        let words = (blocks + 31u) / 32u;
        let per = (words + WG - 1u) / WG;
        let w0 = min(lane * per, words);
        let w1 = min(w0 + per, words);
        var mine = 0u;
        for (var w = w0; w < w1; w++) {
            mine += countOneBits(atomicLoad(&hist[MARKS + w]));
        }
        var out = at * BUDGET + before(lane, mine);
        for (var w = w0; w < w1; w++) {
            var m = atomicLoad(&hist[MARKS + w]);
            while (m != 0u) {
                chosen[out] = w * 32u + firstTrailingBit(m);
                out += 1u;
                m &= m - 1u;
            }
        }
        return;
    }
    // Each thread a run of blocks in order (a multiple of 4): those above lo, then of those equal
    // to lo the first `left`.
    let span = ((blocks + WG - 1u) / WG + 3u) & ~3u;
    let first = min(lane * span, blocks);
    let last = min(first + span, blocks);
    var above = 0u;
    var equal = 0u;
    for (var b = first; b < last; b += 4u) {
        let v = scores[row + b / 4u];
        for (var c = 0u; c < 4u; c++) {
            if (b + c < last) {
                above += u32(v[c] > lo);
                equal += u32(v[c] == lo);
            }
        }
    }
    let equal_before = before(lane, equal);
    var taken = min(equal, left - min(left, equal_before)); // of this thread's equal ones
    var out = at * BUDGET + before(lane, above + taken);
    for (var b = first; b < last; b += 4u) {
        let v = scores[row + b / 4u];
        for (var c = 0u; c < 4u; c++) {
            var take = b + c < last && v[c] > lo;
            if (b + c < last && v[c] == lo && taken > 0u) {
                take = true;
                taken -= 1u;
            }
            if (take) {
                chosen[out] = b + c;
                out += 1u;
            }
        }
    }
}
"#;

pub fn idx_prep() -> String {
    [POS, SQUARES, IDX_PREP].concat()
}

pub fn idx_pool() -> String {
    [POS, SQUARES, IDX_POOL].concat()
}

/// Positions the ring of raw keys holds (IDX_PREP, IDX_POOL) for runs of up to `run` positions
/// in a context of `ctx`: the run's and the three before it of its first block, with room for
/// a short run past it, a multiple of 4; and no more than the context has.
pub fn raw_ring(ctx: usize, run: usize) -> usize {
    (run.max(8) + 4).next_multiple_of(4).min(ctx.next_multiple_of(4))
}

pub fn idx_scores() -> String {
    [POS, DOT4, IDX_SCORES].concat()
}

/// IDX_SELECT for rows of up to 195,584 blocks (`SELECT_POOL`; a context of some 780,000).
pub fn idx_select() -> String {
    idx_select_rows(0)
}

/// Words of IDX_SELECT's one array of workgroup memory: with `counts` (4,096 bytes) and its three
/// small variables 32,688 bytes, under the RX 9070 XT's 32 KB, while the bitmap of a row's blocks
/// and the first round's bins leave it room (a row of up to 195,584 blocks, a context of some
/// 780,000); past that the bitmap and 1,024 bins, and the kernel's workgroup memory grows with the
/// row (qwen4/kvram.rs `long_check` says where a card no longer holds it).
pub const SELECT_POOL: usize = 7_136;

/// IDX_SELECT for rows of up to `row` blocks (a context of 4 `row`): its array sized in the source
/// (`SELECT_POOL` words, or the bitmap and the later rounds' bins where they take more), so that no
/// array is sized by an override (naga 24, which wgpu 24 compiles a kernel with, panics where an
/// override's array comes out as a type the kernel has already: the bitmap at 524,288 positions,
/// as large as the first round's bins).
pub fn idx_select_rows(row: usize) -> String {
    let words = SELECT_POOL.max(1024 + row.div_ceil(32));
    [POS, &IDX_SELECT.replace("POOL_WORDS", &words.to_string())].concat()
}

/// Blocks a row of IDX_SCORES's `scores` holds for a context of `ctx` positions.
pub fn score_row(ctx: usize) -> usize {
    ctx.div_ceil(4).next_multiple_of(64)
}
