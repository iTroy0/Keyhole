//! Old positions' keys and values in RAM (qwen4/kvram.rs, KEYHOLE_KVRAM; results/long-context.md): each
//! sparse-attention layer keeps a cache of SLOTS slots of a block of four positions each in VRAM, in
//! the part of its shared buffers where the keys are, and the blocks the cache does not hold in a pool
//! in RAM that the GPU reads and writes over the card's link: each block in one place. A table gives
//! each block of the context its slot in the cache, POOL and its slot in the pool, or none. Until the
//! context passes the cache's rows the engine runs the attention's own kernels, every block at its own
//! place; from then on, before a run's attention, `resolve` finds the blocks its positions read (the
//! indexer's choices, or every block while the attention is dense, and the run's own blocks) and gives
//! a slot to each the cache does not hold, the slots used least lately first; the block a slot held
//! goes to the pool, to the slot there that the block coming in leaves, or to a free one. `gather`
//! moves both over the link. `prep` files the run's keys and values at their slots' rows, and the
//! attention reads them through the table. The numbers and their order are the same as with every
//! position in VRAM, so are the bits. `clear` forgets the blocks a context goes back from; `stage`
//! and `unstage` put every block before a position back at its own row.

use super::*;

/// The run's blocks into slots (module documentation), one workgroup a layer. A slot that no block
/// of the run needs is given in this order: one that holds nothing, the lowest first; then the one
/// used least lately (its age in runs, up to 4,094: older ones are equal), of equals the lowest. Only
/// slots below `limit` are given (the state's word 1; `clear` from 0 sets it back). The list holds
/// each block the cache did not hold, in the blocks' order: the block (NEW where the run files it from
/// its first position on: nothing to read), the slot it got, its slot in the pool (or NONE), and the
/// pool's slot that the slot's last block goes to (or NONE): the one the block coming in leaves, or
/// else one off the stack of the pool's free slots, in the list's order. The state: [0] the clock
/// (runs so far), [1] the limit, [2] the list's length, [3] faults (runs that found too few slots, and
/// blocks filed before that are nowhere), [4] the blocks found in the cache, [5] those read from the
/// pool, [6] the new ones, [7] the runs, [8] the pool's free slots on the stack, [9] the blocks written
/// to the pool, [10] to [12] the queue of slots to give (its head, its length, the clock it was made
/// after). Dispatch (1).
const RESOLVE: &str = r#"
override BUDGET: u32;   // complete blocks of 4 the indexer keeps
override SLOTS: u32;    // slots of a layer's cache
override WORDS: u32;    // words of a bitmap of the context's blocks
const WG = 1024u;
const NONE = 0xffffffffu;
const NEW = 0x80000000u;
const POOL = 0x40000000u; // in the table: the block's slot in the pool follows
const TOP = 4095u;      // a free slot's rank: above every age
const PER = PER_SLOTSu; // slots a thread ranks at most: SLOTS / WG, rounded up (`resolve`)
const QUEUE = 4096u;    // the queue's length at least when it is made

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> chosen: array<u32>;            // [position][BUDGET]
@group(0) @binding(2) var<storage, read_write> table: array<u32>;       // [block]: its slot, POOL | its slot in the pool, or NONE
@group(0) @binding(3) var<storage, read_write> owner: array<u32>;       // [slot]: its block, or NONE
@group(0) @binding(4) var<storage, read_write> stamp: array<u32>;       // [slot]: the clock when a run last read it
@group(0) @binding(5) var<storage, read_write> state: array<u32>;
@group(0) @binding(6) var<storage, read_write> list: array<vec4<u32>>;  // [i]: a block, the slot it got, its slot in the pool, the slot there the slot's last block goes to
@group(0) @binding(7) var<storage, read_write> free: array<u32>;        // the pool's free slots, a stack of state[8]
@group(0) @binding(8) var<storage, read_write> queue: array<u32>;       // [SLOTS]: the slots used least lately, the next to give from state[10] on

var<workgroup> need: array<atomic<u32>, WORDS>; // the run's blocks, a bit each
var<workgroup> hist: array<atomic<u32>, 4096>;  // the free slots by rank
var<workgroup> counts: array<u32, WG>;
var<workgroup> digit: vec3<u32>;                // the rank found, how many are above it, how many at it
var<workgroup> tally: array<atomic<u32>, 4>;    // found in the cache, read, new, filed before and nowhere
var<workgroup> wide_total: u32;                 // the blocks without a slot
var<workgroup> wide_given: u32;                 // the slots given them
var<workgroup> wide_head: u32;                  // where the queue's next entry is
var<workgroup> wide_queue: vec3<u32>;           // the queue as the run finds it: its head, its length, the clock it was made after

fn mark(b: u32) {
    atomicOr(&need[b / 32u], 1u << (b % 32u));
}

// The sum of c over the threads before this one (all threads call it); counts[WG - 1] then holds the sum of all.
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

// A slot's rank by its stamp and its block, or NONE where it is not to be given: read by this run.
fn rank(stamped: u32, held: u32, clock: u32) -> u32 {
    if (stamped == clock) {
        return NONE;
    }
    if (held == NONE) {
        return TOP;
    }
    return min(clock - stamped, TOP - 1u);
}

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lane: u32) {
    for (var i = lane; i < WORDS; i += WG) {
        atomicStore(&need[i], 0u);
    }
    for (var i = lane; i < 4096u; i += WG) {
        atomicStore(&hist[i], 0u);
    }
    if (lane < 4u) {
        atomicStore(&tally[lane], 0u);
    }
    let first = pp.pos + pp.shift; // the run's first position
    let end = first + pp.count;    // and the one after its last
    let clock = state[0] + 1u;
    let limit = min(SLOTS, max(state[1], (end + 3u) / 4u));
    workgroupBarrier();
    // The blocks the run reads, and those it files.
    for (var r = 0u; r < pp.count; r++) {
        let at = pp.shift + r;
        let p = pp.pos + at;
        if ((p + 1u) / 4u > BUDGET) {
            for (var j = lane; j < BUDGET; j += WG) {
                mark(chosen[at * BUDGET + j]);
            }
        } else {
            for (var b = lane; b <= p / 4u; b += WG) {
                mark(b);
            }
        }
        if (lane == 0u) {
            mark(p / 4u);
        }
    }
    workgroupBarrier();
    // The blocks in place are stamped and leave the bitmap, which then holds those without a slot.
    // Each thread every WG-th block: blocks in a row (the indexer's choices crowd the latest
    // positions) are looked up by as many threads, not one after another by one.
    var found = 0u;
    for (var w = lane / 32u; w < WORDS; w += WG / 32u) {
        let bit = 1u << (lane % 32u);
        if ((atomicLoad(&need[w]) & bit) != 0u) {
            let s = table[w * 32u + lane % 32u];
            if (s < SLOTS) {
                stamp[s] = clock;
                found += 1u;
                atomicAnd(&need[w], ~bit);
            }
        }
    }
    if (found > 0u) {
        atomicAdd(&tally[0], found);
    }
    workgroupBarrier();
    // Each thread a run of the bitmap's words: the blocks without a slot listed in order.
    let per = (WORDS + WG - 1u) / WG;
    let w0 = min(lane * per, WORDS);
    let w1 = min(w0 + per, WORDS);
    var missing = 0u;
    for (var w = w0; w < w1; w++) {
        missing += countOneBits(atomicLoad(&need[w]));
    }
    var at = before(lane, missing);
    if (lane == 0u) {
        wide_total = counts[WG - 1u];
    }
    let total = workgroupUniformLoad(&wide_total);
    for (var w = w0; w < w1; w++) {
        var m = atomicLoad(&need[w]);
        while (m != 0u) {
            let b = w * 32u + firstTrailingBit(m);
            m &= m - 1u;
            let fresh = 4u * b >= first;
            let t = table[b];
            let pooled = t != NONE && (t & POOL) != 0u;
            list[at] = vec4<u32>(select(b, b | NEW, fresh), NONE, select(NONE, t & ~POOL, pooled), NONE);
            at += 1u;
            atomicAdd(&tally[select(select(3u, 1u, pooled), 2u, fresh)], 1u);
        }
    }
    storageBarrier();
    workgroupBarrier();
    // The slots to give, taken in order from a queue of those used least lately (`queue`, from
    // state[10] to state[11]), passing over any a run has read since the queue was made (stamped after
    // state[12]) or that this run reads. Where it runs short it is made again: each thread ranks a run
    // of the slots below `limit`, in order, once (PER at most); the ranks counted, the rank found below
    // which none is taken; QUEUE of the highest ranks (or as many as this run needs, or fewer where
    // fewer may be given) into the queue, those that hold nothing first, then the others in the slots'
    // order. A run takes the oldest slots of the last ranking that no run has read since.
    if (lane == 0u) {
        wide_queue = vec3<u32>(state[10], state[11], state[12]);
    }
    let q0 = workgroupUniformLoad(&wide_queue);
    var head = q0.x;
    var len = q0.y;
    var built = q0.z;
    var given = 0u;
    for (var round = 0u; round < 2u && given < total; round++) {
        if (round == 1u) {
            // The slots taken from the old queue are not stamped yet, so the new one could list them
            // again: the run takes all of its slots from the new one.
            given = 0u;
            let sper = (limit + WG - 1u) / WG;
            let s0 = min(lane * sper, limit);
            let s1 = min(s0 + sper, limit);
            var ranks: array<u32, PER>;
            for (var k = 0u; k < PER; k++) {
                let s = min(s0 + k, SLOTS - 1u);
                ranks[k] = select(NONE, rank(stamp[s], owner[s], clock), s0 + k < s1);
            }
            for (var k = 0u; k < PER; k++) {
                if (ranks[k] != NONE) {
                    atomicAdd(&hist[ranks[k]], 1u);
                }
            }
            workgroupBarrier();
            // Each thread 4 of the 4,096 ranks, the highest first.
            var mine = 0u;
            for (var i = 0u; i < 4u; i++) {
                mine += atomicLoad(&hist[4u * lane + i]);
            }
            var above = after(lane, mine);
            if (lane == 0u) {
                wide_given = min(max(QUEUE, total), counts[0]); // counts[0]: all the slots that may be given
            }
            let fill = workgroupUniformLoad(&wide_given);
            if (fill > 0u) {
                for (var i = 4u; i > 0u; i--) {
                    let d = 4u * lane + i - 1u;
                    let c = atomicLoad(&hist[d]);
                    if (above < fill && above + c >= fill) {
                        digit = vec3<u32>(d, above, c);
                    }
                    above += c;
                }
                workgroupBarrier();
                let t = digit.x;
                let quota = fill - digit.y; // of the slots at rank t, how many are taken
                // Of each thread's slots, in order: those that hold nothing (above t, the queue's first),
                // those above t, then of those at t the first `quota` of all threads'.
                var empty = 0u;
                var high = 0u;
                var level = 0u;
                for (var k = 0u; k < PER; k++) {
                    let r = ranks[k];
                    if (r == TOP && t < TOP) {
                        empty += 1u;
                    } else if (r != NONE && r > t) {
                        high += 1u;
                    } else if (r == t) {
                        level += 1u;
                    }
                }
                var f = before(lane, empty);
                if (lane == 0u) {
                    wide_head = counts[WG - 1u];
                }
                let empties = workgroupUniformLoad(&wide_head);
                let both = before(lane, (high << 16u) | level); // each under 65,536 (KvRam::new)
                let level_before = both & 0xffffu;
                var take = min(level, quota - min(quota, level_before));
                var v = empties + (both >> 16u) + min(quota, level_before);
                for (var k = 0u; k < PER; k++) {
                    let r = ranks[k];
                    if (r == TOP && t < TOP) {
                        queue[f] = s0 + k;
                        f += 1u;
                    } else {
                        var taken = r != NONE && r > t;
                        if (r == t && take > 0u) {
                            taken = true;
                            take -= 1u;
                        }
                        if (taken) {
                            queue[v] = s0 + k;
                            v += 1u;
                        }
                    }
                }
            }
            head = 0u;
            len = fill;
            built = clock - 1u;
            storageBarrier();
            workgroupBarrier();
        }
        // Take from the queue a window of WG entries at a time.
        loop {
            if (given >= total || head >= len) {
                break;
            }
            let e = head + lane;
            var slot = NONE;
            if (e < len) {
                let s = queue[e];
                if (stamp[s] <= built) {
                    slot = s;
                }
            }
            let r = before(lane, u32(slot != NONE));
            if (lane == 0u) {
                wide_given = counts[WG - 1u];
            }
            let here = workgroupUniformLoad(&wide_given);
            let need = total - given;
            if (slot != NONE && r < need) {
                list[given + r].y = slot;
            }
            if (here >= need) {
                if (slot != NONE && r == need - 1u) {
                    wide_head = e + 1u;
                }
                head = workgroupUniformLoad(&wide_head);
                given = total;
            } else {
                given += here;
                head = min(head + WG, len);
            }
        }
    }
    if (lane == 0u && given < total) {
        state[3] += 1u;
    }
    storageBarrier();
    workgroupBarrier();
    // Where each slot's last block goes in the pool: each thread a run of the list's entries, in
    // order. A block that came from the pool leaves its slot there to the block going out, or frees
    // it where the slot it got held nothing; a new block's slot's last block takes a slot off the
    // stack. The pops are read before the pushes are written.
    let eper = (given + WG - 1u) / WG;
    let e0 = min(lane * eper, given);
    let e1 = min(e0 + eper, given);
    var pops = 0u;
    var pushes = 0u;
    var out = 0u;
    for (var i = e0; i < e1; i++) {
        let e = list[i];
        let old = owner[e.y];
        pops += u32(old != NONE && e.z == NONE);
        pushes += u32(old == NONE && e.z != NONE);
        out += u32(old != NONE);
    }
    let ranks = before(lane, (pops << 16u) | pushes); // each under 65,536 (KvRam::new)
    if (lane == 0u) {
        wide_total = counts[WG - 1u];
    }
    let totals = workgroupUniformLoad(&wide_total);
    let avail = state[8];
    if (out > 0u) {
        atomicAdd(&tally[3], out << 16u); // the blocks written to the pool, above the faults
    }
    var pop = ranks >> 16u;
    for (var i = e0; i < e1; i++) {
        var e = list[i];
        let old = owner[e.y];
        if (old != NONE) {
            var to = e.z;
            if (to == NONE) {
                to = free[avail - 1u - pop];
                pop += 1u;
            }
            e.w = to;
            table[old] = POOL | to;
            list[i] = e;
        }
    }
    storageBarrier();
    workgroupBarrier();
    var push = (ranks & 0xffffu) + avail - (totals >> 16u);
    for (var i = e0; i < e1; i++) {
        let e = list[i];
        if (e.w == NONE && e.z != NONE) {
            free[push] = e.z;
            push += 1u;
        }
    }
    storageBarrier();
    workgroupBarrier();
    // Each listed block into its slot.
    for (var i = lane; i < given; i += WG) {
        let e = list[i];
        let b = e.x & ~NEW;
        owner[e.y] = b;
        table[b] = e.y;
        stamp[e.y] = clock;
    }
    storageBarrier();
    workgroupBarrier();
    if (lane == 0u) {
        let lost = atomicLoad(&tally[3]);
        state[0] = clock;
        state[1] = limit;
        state[2] = given;
        state[3] += lost & 0xffffu;
        state[4] += atomicLoad(&tally[0]);
        state[5] += atomicLoad(&tally[1]);
        state[6] += atomicLoad(&tally[2]);
        state[7] += 1u;
        state[8] = avail - (totals >> 16u) + (totals & 0xffffu);
        state[9] += lost >> 16u;
        state[10] = head;
        state[11] = len;
        state[12] = built;
    }
}
"#;

pub fn resolve(slots: usize) -> String {
    [POS, &RESOLVE.replace("PER_SLOTS", &slots.div_ceil(1024).to_string())].concat()
}

/// `resolve` for contexts past 262,144 (qwen4/kvram.rs `LONG`), its bitmap of the context's blocks
/// (`need`) sized in the source, `words` words, where `resolve` sizes it by WORDS: naga 24 panics
/// where an override's array comes out as a type the kernel has already, as `need` does `hist`'s at
/// 4,096 words, a context of 524,288. And `hist` is that same array: the bitmap is read for the last
/// time when the blocks without a slot are listed, and `hist` is used only after, to rank the slots
/// when the queue is made again, so it is zeroed there. The kernel's workgroup memory is then the
/// larger of the two, not their sum: 20.6 KB at 524,288 where it would be 36.9, more than the 32 KB
/// the RX 9070 XT's driver gives. What it computes is as before.
pub fn resolve_words(slots: usize, words: usize) -> String {
    let mut source = resolve(slots);
    let mut swap = |from: &str, to: &str| {
        assert_eq!(source.matches(from).count(), 1, "resolve no longer has {from:?}");
        source = source.replacen(from, to, 1);
    };
    swap("var<workgroup> need: array<atomic<u32>, WORDS>; // the run's blocks, a bit each\n", &format!("var<workgroup> need: array<atomic<u32>, {}u>; // the run's blocks, a bit each; after they are listed, the free slots by rank (`hist`)\n", words.max(4096)));
    swap("var<workgroup> hist: array<atomic<u32>, 4096>;  // the free slots by rank\n", "");
    swap("    for (var i = lane; i < 4096u; i += WG) {\n        atomicStore(&hist[i], 0u);\n    }\n", "");
    swap("            given = 0u;\n            let sper", "            given = 0u;\n            for (var i = lane; i < 4096u; i += WG) {\n                atomicStore(&hist[i], 0u);\n            }\n            workgroupBarrier();\n            let sper");
    source.replace("&hist[", "&need[")
}

/// Whether all the blocks a run reads, as `resolve` marks them, fit a cache of SLOTS at once: into the table's last word, behind the
/// blocks', 1 where they do and 0 where not, for the kernels of `only_where`. Dispatch (1).
const FITS: &str = r#"
override BUDGET: u32;   // complete blocks of 4 the indexer keeps
const WG = 1024u;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> chosen: array<u32>;            // [position][BUDGET]
@group(0) @binding(2) var<storage, read_write> table: array<u32>;       // [block], and the word

var<workgroup> need: array<atomic<u32>, WORDS>; // the run's blocks, a bit each
var<workgroup> all: atomic<u32>;

fn mark(b: u32) {
    atomicOr(&need[b / 32u], 1u << (b % 32u));
}

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_index) lane: u32) {
    for (var i = lane; i < WORDS; i += WG) {
        atomicStore(&need[i], 0u);
    }
    if (lane == 0u) {
        atomicStore(&all, 0u);
    }
    workgroupBarrier();
THE_MARKS    workgroupBarrier();
    var mine = 0u;
    for (var w = lane; w < WORDS; w += WG) {
        mine += countOneBits(atomicLoad(&need[w]));
    }
    if (mine > 0u) {
        atomicAdd(&all, mine);
    }
    workgroupBarrier();
    if (lane == 0u) {
        table[arrayLength(&table) - 1u] = select(0u, 1u, atomicLoad(&all) + 2u <= SLOTS);
    }
}
"#;

/// `FITS` for a cache of `slots` in a context whose blocks take `words` words of a bitmap.
pub fn fits(slots: usize, words: usize) -> String {
    let (from, to) = ("    // The blocks the run reads, and those it files.\n", "    workgroupBarrier();\n    // The blocks in place are stamped");
    let marks = RESOLVE.split_once(from).and_then(|(_, rest)| rest.split_once(to)).expect("resolve's marks of the blocks a run reads").0;
    [POS, &format!("const SLOTS = {slots}u;\nconst WORDS = {words}u;\n"), &FITS.replace("THE_MARKS", &[from, marks].concat())].concat()
}

/// A kernel of the cache (`resolve`, `kvram_prep`'s or `kvram_attend`'s) that runs only where `FITS`' word is as its `Pos` says:
/// with `slot` of 1 where the blocks fit, with 2 where they do not. A `resolve` that does not run leaves an empty list, so that the
/// `gather` behind it moves nothing.
pub fn only_where(source: String) -> String {
    let (head, body) = source.split_once("fn main(").and_then(|(head, main)| Some((head, main.split_once("{\n")?))).map(|(head, (args, body))| ([head, "fn main(", args, "{\n"].concat(), body)).expect("a kernel's main");
    let other = "(table[arrayLength(&table) - 1u] == 1u) != (pp.slot == 1u)";
    // `attend16` fits two workgroups a compute unit to the register, and a return at its start takes two more: a run that is not to
    // be has no keys there, and returns before its values, which takes none.
    const KEYS: &str = "    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);\n";
    const VALUES: &str = "    let d = lane % D4;\n    let part = lane / D4; // a thread adds every fourth position\n";
    if source.contains(VALUES) {
        let none = format!("    let n = select(select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse), 0u, {other});\n");
        assert!(source.matches(KEYS).count() == 1, "attend16's keys");
        return source.replace(KEYS, &none).replace(VALUES, &["    if (n == 0u) {\n        return;\n    }\n", VALUES].concat());
    }
    let test = match source.contains("var<storage, read_write> table") {
        // The word is read by one thread for all: the compiler does not take what another kernel writes for the same in every thread.
        true => format!("    if (lane == 0u) {{\n        wide_total = u32({other});\n    }}\n    if (workgroupUniformLoad(&wide_total) == 1u) {{\n        if (lane == 0u) {{\n            state[2] = 0u;\n        }}\n        return;\n    }}\n"),
        false => format!("    if ({other}) {{\n        return;\n    }}\n"),
    };
    [&head, &test as &str, body].concat()
}

/// The blocks `resolve` listed moved over the card's link, keys and values: the one a slot held
/// to its slot in the pool, and the one coming in from its slot there, both read before either is
/// written (they may share the pool's slot). GROUPS workgroups, each listed block by one of them in
/// turn (the list's length is known on the GPU alone). VEC: the vec4s of a block's keys. Dispatch
/// (GROUPS).
const GATHER: &str = r#"
override VEC: u32;
override GROUPS: u32;
const NONE = 0xffffffffu;

@group(0) @binding(0) var<storage, read> state: array<u32>;
@group(0) @binding(1) var<storage, read> list: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> pool_keys: array<vec4<u32>>;   // [slot in the pool] in RAM
@group(0) @binding(3) var<storage, read_write> pool_values: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> keys: array<vec4<u32>>;        // [slot] in VRAM
@group(0) @binding(5) var<storage, read_write> values: array<vec4<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = state[2];
    for (var e = group.x; e < n; e += GROUPS) {
        let g = list[e];
        let into = g.z != NONE;
        let out = g.w != NONE;
        if (into || out) {
            for (var i = lane; i < VEC; i += 256u) {
                let at = g.y * VEC + i;
                let k = keys[at];
                let v = values[at];
                var pk = vec4<u32>(0u);
                var pv = vec4<u32>(0u);
                if (into) {
                    pk = pool_keys[g.z * VEC + i];
                    pv = pool_values[g.z * VEC + i];
                }
                if (out) {
                    pool_keys[g.w * VEC + i] = k;
                    pool_values[g.w * VEC + i] = v;
                }
                if (into) {
                    keys[at] = pk;
                    values[at] = pv;
                }
            }
        }
    }
}
"#;

pub fn gather() -> String {
    GATHER.to_string()
}

/// The rows of blocks one behind another out of a layer's keys or values, each from its slot in the cache or in the pool,
/// into `out`, for a context that is saved (qwen4/saved.rs): `which` has the first block and the block of `out` that takes
/// it. Copied one by one instead, 65,000 blocks took a second. VEC: the vec4s of a block. A workgroup a block, all of them
/// filed. Dispatch (blocks).
const SAVE: &str = r#"
override VEC: u32;
const POOL = 0x40000000u;

@group(0) @binding(0) var<uniform> which: vec4<u32>;
@group(0) @binding(1) var<storage, read> table: array<u32>;
@group(0) @binding(2) var<storage, read> rows: array<vec4<u32>>;          // [slot] in VRAM
@group(0) @binding(3) var<storage, read> pool: array<vec4<u32>>;          // [slot in the pool] in RAM
@group(0) @binding(4) var<storage, read_write> out: array<vec4<u32>>;     // [block] in RAM

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let t = table[which.x + group.x];
    let at = (t & ~POOL) * VEC;
    let to = (which.y + group.x) * VEC;
    for (var i = lane; i < VEC; i += 64u) {
        if ((t & POOL) != 0u) {
            out[to + i] = pool[at + i];
        } else {
            out[to + i] = rows[at + i];
        }
    }
}
"#;

pub fn save() -> String {
    SAVE.to_string()
}

/// Workgroups `gather` is dispatched with.
pub const GATHER_GROUPS: u32 = 256;

/// Forgets every block from block `forget.x` on (a context gone back, or started again from 0,
/// where the keys' room starts again too): the slots in the cache that held them hold nothing, and
/// those in the pool go back on its stack of free slots. Dispatch (max(SLOTS, BLOCKS) / 256).
const CLEAR: &str = r#"
override SLOTS: u32;
override BLOCKS: u32;
const NONE = 0xffffffffu;
const POOL = 0x40000000u;

@group(0) @binding(0) var<uniform> forget: vec4<u32>; // x: the first block to forget
@group(0) @binding(1) var<storage, read_write> table: array<u32>;
@group(0) @binding(2) var<storage, read_write> owner: array<u32>;
@group(0) @binding(3) var<storage, read_write> stamp: array<u32>;
@group(0) @binding(4) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> free: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < SLOTS) {
        let b = owner[i];
        if (b != NONE && b >= forget.x) {
            table[b] = NONE;
            owner[i] = NONE;
            stamp[i] = 0u;
        }
    }
    if (i >= forget.x && i < BLOCKS) {
        let t = table[i];
        if (t != NONE && (t & POOL) != 0u) {
            table[i] = NONE;
            free[atomicAdd(&state[8], 1u)] = t & ~POOL;
        }
    }
    if (i == 0u) {
        atomicStore(&state[11], 0u); // the queue, made again with the slots freed first
        if (forget.x == 0u) {
            atomicStore(&state[1], 0u);
        }
    }
}
"#;

pub fn clear() -> String {
    CLEAR.to_string()
}

/// The first of two steps that put every block a context keeps at its own row (a context gone back
/// within the cache's rows, after `clear` of the blocks from there on): each slot's block into a slot
/// of the pool off its stack. A workgroup a slot. Dispatch (SLOTS).
const STAGE: &str = r#"
override VEC: u32;
const NONE = 0xffffffffu;
const POOL = 0x40000000u;

@group(0) @binding(0) var<storage, read_write> table: array<u32>;
@group(0) @binding(1) var<storage, read_write> owner: array<u32>;
@group(0) @binding(2) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> free: array<u32>;
@group(0) @binding(4) var<storage, read_write> pool_keys: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> pool_values: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> keys: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> values: array<vec4<u32>>;

var<workgroup> to: u32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = group.x;
    if (lane == 0u) {
        to = NONE;
        let b = owner[s];
        if (b != NONE) {
            to = free[atomicSub(&state[8], 1u) - 1u];
            table[b] = POOL | to;
            owner[s] = NONE;
        }
    }
    let ps = workgroupUniformLoad(&to);
    if (ps == NONE) {
        return;
    }
    for (var i = lane; i < VEC; i += 256u) {
        pool_keys[ps * VEC + i] = keys[s * VEC + i];
        pool_values[ps * VEC + i] = values[s * VEC + i];
    }
}
"#;

pub fn stage() -> String {
    STAGE.to_string()
}

/// The second: each block before `forget.x` from the pool to its own row, its slot there back on the
/// stack. A workgroup a block. Dispatch (forget.x).
const UNSTAGE: &str = r#"
override VEC: u32;
const NONE = 0xffffffffu;
const POOL = 0x40000000u;

@group(0) @binding(0) var<storage, read_write> table: array<u32>;
@group(0) @binding(1) var<storage, read_write> owner: array<u32>;
@group(0) @binding(2) var<storage, read_write> stamp: array<u32>;
@group(0) @binding(3) var<storage, read_write> state: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> free: array<u32>;
@group(0) @binding(5) var<storage, read> pool_keys: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> pool_values: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> keys: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> values: array<vec4<u32>>;

var<workgroup> source: u32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let b = group.x;
    if (lane == 0u) {
        let t = table[b];
        source = select(NONE, t & ~POOL, t != NONE && (t & POOL) != 0u);
    }
    let ps = workgroupUniformLoad(&source);
    if (ps == NONE) {
        return;
    }
    for (var i = lane; i < VEC; i += 256u) {
        keys[b * VEC + i] = pool_keys[ps * VEC + i];
        values[b * VEC + i] = pool_values[ps * VEC + i];
    }
    if (lane == 0u) {
        table[b] = b;
        owner[b] = b;
        stamp[b] = 0u;
        free[atomicAdd(&state[8], 1u)] = ps;
    }
}
"#;

pub fn unstage() -> String {
    UNSTAGE.to_string()
}

/// `prep` (or its 16-bit form, k::kv16) for the cache: a run's rows from `pp.shift` on (a piece's
/// attention goes in parts, each with a `Pos` of its own), and each key and value filed at its slot's
/// row (the table's, which `resolve` gave).
pub fn kvram_prep(source: String) -> String {
    let mut out = String::new();
    for line in source.lines() {
        let t = line.trim_start();
        if (t.starts_with("keys[") || t.starts_with("values[")) && t.contains("(pos * KV") {
            out += &line.replace("(pos * KV", "(place * KV");
        } else if t == "let at = group.y;" {
            out += &line.replace("group.y;", "group.y + pp.shift;");
        } else if t == "let pos = pp.pos + at;" {
            out += line;
            out += "\n    let place = 4u * table[pos / 4u] + pos % 4u; // the position's row in the cache";
        } else {
            out += line;
        }
        out += "\n";
    }
    out += "@group(0) @binding(8) var<storage, read> table: array<u32>;\n";
    assert!(out.matches("(place * KV").count() == 2 && !out.contains("(pos * KV") && out.contains("group.y + pp.shift") && out.contains("let place"), "not `prep` as kvram_prep expects it");
    out
}

/// A kernel of the attention that reads keys or values (`attend_scores`, `attend`, `attend_class` or
/// `attend_group`, either width) for the cache: every position read at its row in the cache, through
/// the table, which binds after the kernel's own bindings. With `shift`, a run's rows from `pp.shift`
/// on: a part of a longer run's attention (qwen4/kvram.rs `KvRam::part`), which `attend_group` alone
/// takes, as it keeps no row of a short run's scores.
pub fn kvram_attend(source: String, shift: bool) -> String {
    let end = "    return 4u * blocks + i - 4u * BUDGET;\n}\n";
    let through = "\n// The row in the cache of the i-th position the query reads.\nfn place(at: u32, i: u32, sparse: bool, blocks: u32) -> u32 {\n    let x = place_in_context(at, i, sparse, blocks);\n    return 4u * table[x / 4u] + x % 4u;\n}\n";
    let binding = (source.match_indices("@binding(").filter_map(|(i, _)| source[i + 9..].split(')').next()?.parse::<u32>().ok()).max()).expect("a kernel with bindings") + 1;
    let mut out = source.replace("fn place(at: u32, i: u32, sparse: bool, blocks: u32) -> u32 {", "fn place_in_context(at: u32, i: u32, sparse: bool, blocks: u32) -> u32 {").replace(end, &format!("{end}{through}"));
    if shift {
        out = out.replace("    let at = group.y;\n", "    let at = group.y + pp.shift;\n");
    }
    out += &format!("\n@group(0) @binding({binding}) var<storage, read> table: array<u32>;\n");
    assert!(out.matches("fn place_in_context(").count() == 1 && out.matches("place_in_context(at, i, sparse, blocks)").count() == 1 && (!shift || out.matches("group.y + pp.shift").count() == 1), "not the attention as kvram_attend expects it");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Gpu;
    use crate::search::bench::read_back;
    use std::collections::BTreeSet;
    use wgpu::BufferUsages as U;

    /// `fits` says of a part of a run whether the blocks it reads and files have room in the cache at once, to the block; and a
    /// `resolve` that is to run where they do, or where they do not, leaves every word that `resolve` leaves there, and elsewhere an
    /// empty list and the rest as it was.
    #[test]
    fn a_kernel_of_the_cache_runs_only_where_a_runs_blocks_fit() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (budget, blocks, most, pos) = (8usize, 2048usize, 6usize, 4001usize);
        let mut r = crate::mma::check::Rng::new(11);
        // The blocks each position reads: some it shares with the others, some its own.
        let mut row = |t: usize| -> Vec<u32> {
            let mut row = BTreeSet::new();
            while row.len() < budget {
                let among = if row.len() < 5 { 12 } else { 900 };
                row.insert((r.next() % among) as u32);
            }
            assert!(row.iter().all(|&b| (b as usize) < (pos + t + 1) / 4), "blocks before the position");
            row.into_iter().collect()
        };
        let rows: Vec<Vec<u32>> = (0..most).map(&mut row).collect();
        let whole = |words: &[u32]| gpu.weights(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let chosen = whole(&rows.concat());
        for (shift, count) in [(0usize, most), (2, 3)] {
            let mut read: BTreeSet<u32> = rows[shift..shift + count].iter().flatten().copied().collect();
            read.extend((shift..shift + count).map(|t| ((pos + t) / 4) as u32));
            for slots in [read.len() + 1, read.len() + 2, read.len() + 40] {
                let fit = slots >= read.len() + 2;
                let constants = [("BUDGET", budget as f64), ("SLOTS", slots as f64), ("WORDS", (blocks / 32) as f64)];
                let count_them = gpu.kernel_as(&fits(slots, blocks / 32), &constants[..1], true);
                let (plain, only) = (gpu.kernel_as(&resolve(slots), &constants, true), gpu.kernel_as(&only_where(resolve(slots)), &constants, true));
                // `which`: None as `resolve` is, 1 the one for blocks that fit, 2 the one for those that do not.
                let left = |which: Option<usize>| -> Vec<Vec<u32>> {
                    let at = gpu.buffer(16, U::UNIFORM | U::COPY_DST);
                    gpu.queue.write_buffer(&at, 0, &run(pos, count, shift, which.unwrap_or(0)));
                    let table = whole(&vec![u32::MAX; blocks + 1]);
                    let (owner, stamp) = (whole(&vec![u32::MAX; slots]), whole(&vec![0; slots]));
                    let state = whole(&(0..16).map(|i| if i == 8 { blocks as u32 } else if i == 2 { 77 } else { 0 }).collect::<Vec<_>>());
                    let (list, free, queue) = (whole(&vec![0; 4 * slots]), whole(&(0..blocks as u32).collect::<Vec<_>>()), whole(&vec![0; slots]));
                    let counted = gpu.bind(&count_them, &[&at, &chosen, &table]);
                    let word = read_back(&gpu, &[(&count_them, &counted, (1, 1, 1))], &table, blocks + 1);
                    assert_eq!(word[blocks], fit as u32, "{} blocks in {slots} slots", read.len());
                    assert!(word[..blocks].iter().all(|&w| w == u32::MAX), "the blocks' places as they were");
                    let kernel = if which.is_some() { &only } else { &plain };
                    let bind = gpu.bind(kernel, &[&at, &chosen, &table, &owner, &stamp, &state, &list, &free, &queue]);
                    let state_left = read_back(&gpu, &[(kernel, &bind, (1, 1, 1))], &state, 16);
                    [vec![state_left]].into_iter().flatten().chain([(&table, blocks + 1), (&owner, slots), (&stamp, slots), (&list, 4 * slots)].map(|(b, n)| read_back(&gpu, &[], b, n))).collect()
                };
                let (all, runs, rests) = (left(None), left(Some(if fit { 1 } else { 2 })), left(Some(if fit { 2 } else { 1 })));
                assert_eq!(all, runs, "the one that is to run leaves what resolve leaves");
                assert!(all[0][2] > 0 && all[1][..blocks].iter().any(|&s| (s as usize) < slots), "blocks were given slots");
                assert_eq!(rests[0][2], 0, "the other one's list is empty");
                assert!(rests[0].iter().enumerate().all(|(i, &w)| w == if i == 8 { blocks as u32 } else { 0 }));
                assert!(rests[1][..blocks].iter().chain(&rests[2]).all(|&w| w == u32::MAX) && rests[3].iter().chain(&rests[4]).all(|&w| w == 0), "and the rest as it was");
            }
        }
    }
}
