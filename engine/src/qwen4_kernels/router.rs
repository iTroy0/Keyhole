//! The router's picks (section 9, `pick`), and the bytes of the rule it is told (`rule`).

use super::*;

/// The router's picks (section 9), one workgroup per position: the USED experts with the
/// highest logits, best first (of equal logits the lower number first), and their weights:
/// the softmax over the picked logits, which is the softmax over all EXPERTS renormalized over
/// the picked. Those of them that VRAM holds also go to the position's `Routed`, for the expert
/// kernels. Also writes the USED the router wanted, held or not.
///
/// The mask says which experts VRAM or RAM holds (exact: all of them). Of the wanted, the
/// `rule.wait` heaviest count as held whatever the mask says (they are waited for), each only
/// if its weight among the wanted is at least `rule.share` (0: whatever its weight). Then for a
/// wanted expert not held (`rule.stand`): 0, the best held expert stands in, with its own
/// logit: the USED best of the held, the weights renormalized over them;
/// 1, none: the wanted that are held, their weights renormalized over them; 2, none: the
/// wanted that are held, with the weights all the wanted would have had. A pick left out is
/// NONE, with weight 0, after the others. Should fewer than USED experts be held, under rule 0
/// the best of the others fill up and are waited for. The USED best, in order, are found by
/// ranks and merges: each expert's rank in its block of 16 (16 comparisons), the USED best of
/// each block kept in order; then lists of USED merged two at a time, each kept expert's place
/// in the pair its place in its own list and the number of the other's before it, until one list
/// is left (4 rounds for 256 experts, 5 for 512). Of equal logits the lower number comes first,
/// as everywhere here. Only where the held must be found further down the order (rule 0, one of
/// the USED best not held) are all SIZE places put in order, by a bitonic sort in workgroup
/// memory, EXPERTS rounded up to a power of two (36 rounds for 256, each behind a barrier: the
/// sort was 0.25 ms of a step's 6.4 up to the picks at Qwen4-35B-A3B's shapes, the fifteenth
/// pass; before it, each ranked against all others, 512 x 512 comparisons in the one workgroup,
/// took 23 of the kernel's 28 us; results/writing.md). So a step's 40 picks took 0.181 and
/// 0.191 ms of the step where the sort of all places took 0.246 and 0.252 (`kbench kinds`), the same
/// picks, weights and Routed (`kbench rewrites picks`). The layer's
/// table of VRAM slots is read by all threads at the start, not one slot at a time by the thread
/// that writes the picks. Dispatch (count, 1).
///
/// A pick's weight and its place in Routed are each worked out by a thread of its own, from
/// the same sums in the same order as one thread made them all before (main ac13066, kept as
/// kbench's pick_ac13066.wgsl); and under rule 0, where the USED best are all held (always,
/// exact), the picks are those, a thread each. Only where a mask leaves one of them out does
/// the first thread walk the order for the held, as before. At Qwen4-35B-A3B's shapes (256
/// experts, so 256 places sorted where 512 were) kbench took a step's layers up to their picks
/// from 6.71 and 6.46 ms to 6.41 and 6.37, and a run of 4's from 8.53 and 8.51 to 8.39 and 8.39,
/// the same picks, weights and Routed (`kbench rewrites picks`; results/writing.md, the
/// tenth pass).
const PICK: &str = r#"
override EXPERTS: u32;   // at most 512
override USED: u32;      // at most 12, what Routed holds
override SIZE: u32;      // places sorted: EXPERTS rounded up to a power of two, at most 512
const NONE = 0xffffffffu;

struct Rule {
    stand: u32,  // what stands in for a wanted expert not held: 0 the best held one, 1 none and the others rescaled, 2 none
    wait: u32,   // of the wanted, how many of the heaviest count as held
    share: f32,  // and only those whose weight among the wanted is at least this
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> logits: array<f32>;            // [position][EXPERTS + 1]
@group(0) @binding(1) var<storage, read_write> picked: array<u32>;      // [position][USED experts best first, USED weights (f32 bits), USED wanted]
@group(0) @binding(2) var<storage, read> slots: array<u32>;             // [expert]: its slot in the layer's VRAM buffer, or NONE
@group(0) @binding(3) var<storage, read_write> routed: array<Routed>;   // [position]: the picks VRAM holds, their slots and weights
@group(0) @binding(4) var<storage, read> mask: array<u32>;              // bit e % 32 of word e / 32: VRAM or RAM holds expert e
@group(0) @binding(5) var<uniform> rule: Rule;

var<workgroup> logit: array<vec4<f32>, 128>;   // the logits, four at a time; a place past EXPERTS never ranks
var<workgroup> key: array<f32, 512>;           // the logits of `order`, while it is sorted
var<workgroup> order: array<u32, 512>;         // [rank]: the expert, by its logit, of equal logits the lower number first
var<workgroup> marks: array<atomic<u32>, 16>;
var<workgroup> held: array<u32, 16>;
var<workgroup> slot_of: array<u32, 512>;       // [expert]: `slots`, read by all threads at once
var<workgroup> best: array<u32, 16>;           // the picks
var<workgroup> weight: array<f32, 16>;         // and their weights
var<workgroup> lists: array<u32, 1024>;        // the best USED of each block, then of each merged pair: two halves, in turn
var<workgroup> sorting: u32;                   // 1 where all places must be put in order

fn here(e: u32) -> u32 {
    return (held[e / 32u] >> (e % 32u)) & 1u;
}

fn logit_of(e: u32) -> f32 {
    return logit[e / 4u][e % 4u];
}

// Whether expert a comes before expert b: a higher logit, or the same and a lower number.
fn before(a: u32, b: u32) -> bool {
    let x = logit_of(a);
    let y = logit_of(b);
    return x > y || (x == y && a < b);
}

// All SIZE places in the order of their logits, of equal logits the lower number first: a
// bitonic sort (a place past EXPERTS holds -3e38 and goes last).
fn sort_all(lane: u32) {
    for (var i = lane; i < SIZE; i += 256u) {
        key[i] = logit_of(i);
        order[i] = i;
    }
    for (var size = 2u; size <= SIZE; size <<= 1u) {
        for (var stride = size / 2u; stride > 0u; stride >>= 1u) {
            workgroupBarrier();
            if (lane < SIZE / 2u) {
                let i = 2u * lane - (lane & (stride - 1u));
                let j = i + stride;
                let first = key[i] > key[j] || (key[i] == key[j] && order[i] < order[j]);
                if (first != ((i & size) == 0u)) {
                    let k = key[i];
                    key[i] = key[j];
                    key[j] = k;
                    let o = order[i];
                    order[i] = order[j];
                    order[j] = o;
                }
            }
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.x;
    if (lane < 128u) {
        var four = vec4<f32>(-3.0e38);
        for (var c = 0u; c < 4u; c++) {
            if (4u * lane + c < EXPERTS) {
                four[c] = logits[at * (EXPERTS + 1u) + 4u * lane + c];
            }
        }
        logit[lane] = four;
    }
    if (lane < 16u) {
        atomicStore(&marks[lane], mask[lane]);
    }
    for (var e = lane; e < EXPERTS; e += 256u) {
        slot_of[e] = slots[e];
    }
    workgroupBarrier();
    // The USED best in order: each expert's rank in its block of 16, the USED best of each
    // block kept in order; then the lists merged two at a time.
    let blocks = max(SIZE, 16u) / 16u;
    for (var e = lane; e < 16u * blocks; e += 256u) {
        let first = e & ~15u;
        var rank = 0u;
        for (var i = 0u; i < 16u; i++) {
            rank += select(0u, 1u, before(first + i, e));
        }
        if (rank < USED) {
            lists[(e / 16u) * USED + rank] = e;
        }
    }
    workgroupBarrier();
    var at_list = 0u;
    for (var n = blocks; n > 1u; n /= 2u) {
        let to = 512u - at_list;
        for (var c = lane; c < n * USED; c += 256u) {
            let list = c / USED;
            let place = c % USED;
            let other = at_list + (list ^ 1u) * USED;
            let e = lists[at_list + c];
            var rank = place;
            for (var i = 0u; i < USED; i++) {
                rank += select(0u, 1u, before(lists[other + i], e));
            }
            if (rank < USED) {
                lists[to + (list / 2u) * USED + rank] = e;
            }
        }
        workgroupBarrier();
        at_list = to;
    }
    if (lane < USED) {
        order[lane] = lists[at_list + lane];
    }
    workgroupBarrier();
    if (lane < min(rule.wait, USED)) {
        let e = order[lane];
        // Its weight among the wanted, as all of them held would give it.
        let top = logit_of(order[0]);
        var sum = 0.0;
        for (var j = 0u; j < USED; j++) {
            sum += exp(logit_of(order[j]) - top);
        }
        if (rule.share <= 0.0 || exp(logit_of(e) - top) >= rule.share * sum) {
            atomicOr(&marks[e / 32u], 1u << (e % 32u)); // waited for
        }
    }
    workgroupBarrier();
    if (lane < 16u) {
        held[lane] = atomicLoad(&marks[lane]);
    }
    workgroupBarrier();
    let wanted = rule.stand == 1u || rule.stand == 2u; // the wanted that are held, the others left out
    var all = 1u;
    for (var j = 0u; j < USED; j++) {
        all &= here(order[j]);
    }
    if (lane == 0u) {
        sorting = select(0u, 1u, !wanted && all == 0u);
    }
    if (workgroupUniformLoad(&sorting) == 1u) {
        sort_all(lane); // the same USED first, and the others after them
    }
    if (!wanted) {
        // The best of the held, in the order of their ranks; should they be fewer than USED, then
        // the best of the others. Where the USED best are all held, those.
        if (all == 1u) {
            if (lane < USED) {
                best[lane] = order[lane];
            }
        } else if (lane == 0u) {
            var found = 0u;
            for (var r = 0u; r < EXPERTS && found < USED; r++) {
                if (here(order[r]) == 1u) {
                    best[found] = order[r];
                    found++;
                }
            }
            for (var r = 0u; r < EXPERTS && found < USED; r++) {
                if (here(order[r]) == 0u) {
                    best[found] = order[r];
                    found++;
                }
            }
        }
    }
    workgroupBarrier();
    var k = USED; // the picks
    if (lane < USED) {
        if (wanted) {
            // Wanted expert `lane`, if held, is the pick after the held wanted before it.
            let top = logit_of(order[0]);
            var sum = 0.0;
            var before = 0u;
            k = 0u;
            for (var j = 0u; j < USED; j++) {
                if (rule.stand == 2u || here(order[j]) == 1u) {
                    sum += exp(logit_of(order[j]) - top);
                }
                before += select(0u, here(order[j]), j < lane);
                k += here(order[j]);
            }
            let e = order[lane];
            if (here(e) == 1u) {
                best[before] = e;
                weight[before] = exp(logit_of(e) - top) / sum;
            }
        } else {
            let top = logit_of(best[0]);
            var sum = 0.0;
            for (var j = 0u; j < USED; j++) {
                sum += exp(logit_of(best[j]) - top);
            }
            weight[lane] = exp(logit_of(best[lane]) - top) / sum;
        }
    }
    workgroupBarrier();
    if (lane < USED) {
        let j = lane;
        let row = at * 3u * USED;
        let e = select(NONE, best[min(j, 15u)], j < k);
        let w = select(0.0, weight[min(j, 15u)], j < k);
        picked[row + j] = e;
        picked[row + USED + j] = bitcast<u32>(w);
        picked[row + 2u * USED + j] = order[j];
        // Its place among the picks VRAM holds: how many before it are there.
        var n = 0u;
        for (var i = 0u; i < j; i++) {
            if (i < k && slot_of[best[i]] != NONE) {
                n++;
            }
        }
        let vram = j < k && slot_of[e % 512u] != NONE;
        if (vram) {
            routed[at].slot[n / 4u][n % 4u] = slot_of[e];
            routed[at].weight[n / 4u][n % 4u] = w;
        }
        if (j == USED - 1u) {
            routed[at].n = n + select(0u, 1u, vram);
        }
    }
}
"#;

pub fn pick() -> String {
    [kernels::ROUTED, PICK].concat()
}

/// A run's h′ into RAM the CPU reads it from (qwen4/batch.rs `LongX`), beside the router's product, which reads the same rows:
/// neither waits for the other, where a copy behind the picks had the shader cores idle for as long as it took. A few workgroups
/// with a position after another each, so that the kernel beside them has the rest of the card. Dispatch (workgroups, 1, 1).
const SEND: &str = r#"
override D4: u32;   // vec4 of a position's h'

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> h: array<vec4<f32>>;            // [position][D4]
@group(0) @binding(2) var<storage, read_write> sent: array<vec4<f32>>;   // [position][D4], in RAM

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    for (var t = group.x; t < pp.count; t += groups.x) {
        for (var i = lane; i < D4; i += 64u) {
            sent[t * D4 + i] = h[t * D4 + i];
        }
    }
}
"#;

pub fn send() -> String {
    [POS, SEND].concat()
}

/// PICK for a step's or short run's hand-off (qwen4/encode.rs `encode_layer`): its position's
/// picks also go straight into the hand-off's memory in RAM (`host`, bound as storage), and its h′
/// too where the CPU computes one of its picks (VRAM lacks one), laid out as the hand-off's two
/// copies laid them out before: the run's rows of D words, then its rows of picks. Each word is
/// copied as it is. Where VRAM holds all of a position's picks, the CPU reads none of its h′,
/// and none goes over the card's link. Dispatch (count, 1).
pub fn pick_host() -> String {
    let source = [POS, kernels::ROUTED, PICK].concat();
    let source = swap(
        &source,
        "@group(0) @binding(5) var<uniform> rule: Rule;\n",
        "@group(0) @binding(5) var<uniform> rule: Rule;\n@group(0) @binding(6) var<uniform> pp: Pos;\n@group(0) @binding(7) var<storage, read> hm: array<u32>;             // [position][D]: h′\n@group(0) @binding(8) var<storage, read_write> host: array<u32>;     // in RAM: [count][D] h′, then [count][3 USED] the picks\n\noverride D: u32;\n",
    );
    let source = swap(
        &source,
        "        picked[row + 2u * USED + j] = order[j];\n",
        "        picked[row + 2u * USED + j] = order[j];\n        let to = pp.count * D + row;\n        host[to + j] = e;\n        host[to + USED + j] = bitcast<u32>(w);\n        host[to + 2u * USED + j] = order[j];\n",
    );
    // After the picks: h′ where VRAM lacks one of them (of a pick left out, the check may find
    // one more, and h′ goes all the same).
    swap(
        &source,
        "            routed[at].n = n + select(0u, 1u, vram);\n        }\n    }\n}\n",
        "            routed[at].n = n + select(0u, 1u, vram);\n        }\n    }\n    var cpu = false;\n    for (var j = 0u; j < USED; j++) {\n        cpu = cpu || slot_of[best[min(j, 15u)] % 512u] == NONE;\n    }\n    if (cpu) {\n        for (var i = lane; i < D; i += 256u) {\n            host[at * D + i] = hm[at * D + i];\n        }\n    }\n}\n",
    )
}

/// The places PICK sorts for `experts` experts: SIZE.
pub fn pick_size(experts: usize) -> usize {
    experts.next_power_of_two().max(2)
}

/// The bytes of a `Rule` (PICK): what stands in for a wanted expert not held, how many of the
/// heaviest wanted are waited for, and the least weight among the wanted at which one is.
pub fn rule(stand: u32, wait: u32, share: f32) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..4].copy_from_slice(&stand.to_le_bytes());
    bytes[4..8].copy_from_slice(&wait.to_le_bytes());
    bytes[8..12].copy_from_slice(&share.to_le_bytes());
    bytes
}
