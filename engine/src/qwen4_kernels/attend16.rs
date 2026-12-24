//! The attention of a run of more than SHORT positions with its keys and values in 16 bits (KEYHOLE_KV16): `attend_group`'s
//! workgroup, a position and the eight query heads that read one key head, and its every word, in 54% of its time on an RX 7900
//! GRE (3.46 ms a layer of 1,024 positions at 40,000 to 1.86).
//!
//! What `attend_group` waits for there is the card's memory. Its 200 registers a thread and 29.7 KB of workgroup memory leave a
//! compute unit one workgroup, two subgroups a SIMD, which stand still together while a key comes. Here:
//!
//! - A thread asks for 128 bytes of its key at once, a line of the card's caches, and uses all of it before it asks for more.
//! - The queries are read at addresses that are the same in all of a subgroup's threads, so the card has them in scalar
//!   registers, and a multiply-add of one of them, a thread's own value and its sum takes one cycle for the 64 threads
//!   (`kbench fma`), where `attend_group` has them from workgroup memory.
//! - A thread has the scores of eight keys, not nine: a position reads 2,051 keys at most, and the three past the 2,048th
//!   are computed by a thread a key and query head, instead of three threads with eight sums each that 253 others wait for.
//! - A key's eight numerators lie side by side, in the memory the folds used before them: 12.8 KB in all.
//!
//! That leaves 191 registers a thread: two workgroups a compute unit. With 32-bit keys the same form took what `attend_group`
//! takes (results/reading.md, "A long read's attention with keys in 16 bits").

use super::*;
use super::attention::ATT_SCORE;

/// The PCI device ids of the cards it was measured on or whose chips are the measured one's: Navi 31 and Navi 32 (RX 7700 XT to
/// RX 7900 XTX), whose compute units hold 768 registers a SIMD for a subgroup of 64.
const CARDS: [u32; 2] = [0x744C, 0x747E];

/// Whether a card of `vendor` and PCI `device` takes it: KEYHOLE_ATTEND16=0 never, =1 any card; else one of `CARDS` on Windows.
/// The order of a score's sums is written out here, as AMD's driver there makes it of `attend_group`'s `dot`; another driver may
/// make another of it, and the words would then not be the same.
pub fn attend16_wanted(vendor: u32, device: u32) -> bool {
    match std::env::var("KEYHOLE_ATTEND16").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => cfg!(windows) && vendor == 0x1002 && CARDS.contains(&device),
    }
}

/// Whether it is written for key heads that `g` query heads read and an indexer's budget of `blocks`: Qwen4-35B-A3B's.
pub fn attend16_fits(g: usize, blocks: usize) -> bool {
    (g, blocks) == (G, KEYS / 4)
}

const G: usize = 8; // query heads a key head serves
const KEYS: usize = 2048; // keys the threads take eight each
const SLOTS: usize = KEYS / 256;
const LINE: usize = 16; // vec4 of a key asked for at once
const VALUES: usize = 8; // values asked for at once

/// Its source, with `attend_group`'s bindings, constants and grid.
pub fn attend16() -> String {
    let each = |n: usize, line: &dyn Fn(usize) -> String| -> String { (0..n).map(line).collect() };
    // Head h's number of the two vec4 a sum's or a maximum's eight heads take.
    let of = |name: &str, h: usize| format!("{name}{}.{}", h / 4, ["x", "y", "z", "w"][h % 4]);
    let four = |j: usize, half: usize| format!("vec4<f32>({})", (0..4).map(|h| format!("s{j}_{}", 4 * half + h)).collect::<Vec<_>>().join(", "));
    let tail = |half: usize| format!("vec4<f32>({})", (0..4).map(|h| format!("tails[lane * G + {}u]", 4 * half + h)).collect::<Vec<_>>().join(", "));
    // A thread's score of head h over its j-th key: ATT_SCORE's sum, as the driver makes it of `acc += dot(q, key)`.
    let mut scores = String::new();
    for j in 0..SLOTS {
        let first = j * 256;
        scores += &each(G, &|h| format!("    var s{j}_{h} = NONE;\n"));
        scores += &format!("    if ({first}u < n) {{\n        let kb = kv + place(at, min(lane + {first}u, n - 1u), sparse, blocks) * KV * D4;\n");
        scores += &each(G, &|h| format!("        s{j}_{h} = 0.0;\n"));
        scores += &format!("        for (var k = 0u; k < D4; k += {LINE}u) {{\n");
        scores += &each(LINE, &|e| format!("            let w{e} = keys[kb + k + {e}u];\n"));
        scores += &each(LINE, &|e| {
            let sums = each(G, &|h| format!("                let q{h} = q[qb + {h}u * D4 + k + {e}u];\n                s{j}_{h} = {};\n", sum(&format!("q{h}"), &format!("s{j}_{h}"))));
            format!("            {{\n                let key = half4(w{e});\n{sums}            }}\n")
        });
        scores += &format!("        }}\n        if (lane + {first}u < n) {{\n");
        scores += &each(G, &|h| format!("            s{j}_{h} = s{j}_{h} / 16.0;\n            {0} = max({0}, s{j}_{h});\n", of("top", h)));
        scores += &format!("        }} else {{\n{}        }}\n    }}\n", each(G, &|h| format!("            s{j}_{h} = NONE;\n")));
    }
    let sums = each(SLOTS, &|j| format!("    if (lane + {}u < n) {{\n        sum0 += exp({} - top0);\n        sum1 += exp({} - top1);\n    }}\n", j * 256, four(j, 0), four(j, 1)));
    // The values, 256 keys at a time, a subgroup a class of positions (ATTEND's threads of a dimension).
    let adds = |e: usize| format!("                let v{e} = half4(w{e});\n{}", each(G, &|h| format!("                acc{h} = fma(vec4<f32>({}), v{e}, acc{h});\n", of(&format!("n{e}_"), h))));
    let row = |i: String| format!("values[kv + place(at, {i}, sparse, blocks) * KV * D4 + d]");
    let mut chunks = String::new();
    for j in 0..SLOTS {
        let first = j * 256;
        chunks += &format!("    if ({first}u < n) {{\n        workgroupBarrier(); // the numerators before are used up\n        numer[lane * 2u] = exp({} - top0);\n        numer[lane * 2u + 1u] = exp({} - top1);\n        workgroupBarrier();\n", four(j, 0), four(j, 1));
        // Each subgroup's class in a turn of its own: c is then the same in all its threads, which the compiler knows.
        chunks += &format!("        let had = min(n - {first}u, 256u);\n        for (var c = 0u; c < 4u; c++) {{\n        if ((part ^ c) == zero) {{\n            var i = c;\n            for (; i + {}u < had; i += {}u) {{\n", 4 * (VALUES - 1), 4 * VALUES);
        chunks += &each(VALUES, &|e| format!("                let w{e} = {};\n", row(format!("i + {}u", first + 4 * e))));
        chunks += &each(VALUES, &|e| format!("                let n{e}_0 = numer[i * 2u + {}u];\n                let n{e}_1 = numer[i * 2u + {}u];\n", 8 * e, 8 * e + 1));
        chunks += &each(VALUES, &adds);
        chunks += &format!("            }}\n            for (; i < had; i += 4u) {{\n                let w0 = {};\n                let n0_0 = numer[i * 2u];\n                let n0_1 = numer[i * 2u + 1u];\n{}            }}\n        }}\n        }}\n    }}\n", row(format!("i + {first}u")), adds(0));
    }
    let outputs = each(G, &|h| {
        format!("    workgroupBarrier(); // the head before has read its sums\n    folded[lane] = acc{h};\n    workgroupBarrier();\n    if (lane < 128u) {{\n        folded[lane] += folded[lane + 128u];\n    }}\n    workgroupBarrier();\n    if (lane < D4) {{\n        folded[lane] += folded[lane + 64u];\n        let head = g * G + {h}u;\n        let gate = qkv[at * (HEADS + KV) * 2u * D4 + (2u * head + 1u) * D4 + lane];\n        att[(at * HEADS + head) * D4 + lane] = folded[lane] / {} * (1.0 / (1.0 + exp(-gate)));\n    }}\n", of("sum", h))
    });
    let place = ATT_SCORE.split("// q of the head").next().expect("ATT_SCORE's place before its score");
    let parts: [(&str, String); 10] = [
        ("THE_PLACE\n", place.to_string()),
        ("SCORES\n", scores),
        ("THE_SUM", sum("qh", "acc")),
        ("TAIL0", tail(0)),
        ("TAIL1", tail(1)),
        ("SUMS\n", sums),
        ("ACCS\n", each(G, &|h| format!("    var acc{h} = vec4<f32>(0.0);\n"))),
        ("CHUNKS\n", chunks),
        ("TAIL_ADDS\n", each(G, &|h| format!("        acc{h} = fma(vec4<f32>(exp(tails[part * G + {h}u] - {})), v, acc{h});\n", of("top", h)))),
        ("OUTPUTS\n", outputs),
    ];
    let source = parts.iter().fold(ATTEND16.to_string(), |source, (from, to)| source.replace(from, to));
    // Workgroup memory is written before it is read, so it is not to be zeroed first.
    [crate::kquant_reads::UNCLEARED, POS, &source].concat()
}

/// `sum` with a query's and a key's four dims added to it.
fn sum(q: &str, sum: &str) -> String {
    format!("fma({q}.w, key.w, fma({q}.z, key.z, fma({q}.x, key.x, fma({q}.y, key.y, {sum}))))")
}

const ATTEND16: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;   // complete blocks of 4 the indexer keeps
const D4 = 64u;         // a head's 256 dims, four at a time
const G = 8u;           // query heads a key head serves
const NONE = -3.0e38;   // the score of a key the query does not read: its exponential is 0

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec2<u32>>;       // [position in the context][KV][DIM], 16 bits each
@group(0) @binding(3) var<storage, read> values: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> qkv: array<vec4<f32>>;        // [position][HEADS][query DIM, gate DIM], ...: for the gates
@group(0) @binding(5) var<storage, read_write> att: array<vec4<f32>>;  // [position][HEADS][DIM]
@group(0) @binding(6) var<storage, read> chosen: array<u32>;           // [position][BUDGET]: the blocks IDX_SELECT chose, in order

var<workgroup> numer: array<vec4<f32>, 512>;   // [i][the eight heads]: the maxima's folds, the sums', then a chunk's numerators
var<workgroup> folded: array<vec4<f32>, 256>;  // a head's sums of the values
var<workgroup> tails: array<f32, 24>;          // [key past the 2,048th][head]: its scores

THE_PLACE
// Four of a key's or a value's dims, from the two words they are packed in.
fn half4(w: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}

// ATTEND's fold of each head, side by side: afterwards numer[0] and numer[1] hold the heads' sums, or with `biggest` their
// maxima, of what the threads left in numer.
fn fold(lane: u32, biggest: bool) {
    workgroupBarrier();
    for (var half = 128u; half > 0u; half >>= 1u) {
        if (lane < half) {
            let a0 = numer[lane * 2u];
            let a1 = numer[lane * 2u + 1u];
            let b0 = numer[(lane + half) * 2u];
            let b1 = numer[(lane + half) * 2u + 1u];
            numer[lane * 2u] = select(a0 + b0, max(a0, b0), biggest);
            numer[lane * 2u + 1u] = select(a1 + b1, max(a1, b1), biggest);
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let g = group.x; // the key head
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u; // complete blocks the position sees
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let kv = g * D4; // the heads' key and value at position 0
    let qb = (at * HEADS + g * G) * D4;
    var top0 = vec4<f32>(NONE);
    var top1 = vec4<f32>(NONE);
SCORES
    // The keys past the 2,048th, three at most: a thread a key and head.
    let past = select(0u, n - 2048u, n > 2048u);
    if (lane < past * G) {
        let head = lane % G;
        let kb = kv + place(at, 2048u + lane / G, sparse, blocks) * KV * D4;
        var acc = 0.0;
        for (var k = 0u; k < D4; k++) {
            let key = half4(keys[kb + k]);
            let qh = q[qb + head * D4 + k];
            acc = THE_SUM;
        }
        tails[lane] = acc / 16.0;
    }
    workgroupBarrier();
    if (lane < past) {
        top0 = max(top0, TAIL0);
        top1 = max(top1, TAIL1);
    }
    // Every head's maximum, then every head's sum of the exponentials, as ATTEND's fold makes each.
    numer[lane * 2u] = top0;
    numer[lane * 2u + 1u] = top1;
    fold(lane, true);
    top0 = numer[0];
    top1 = numer[1];
    workgroupBarrier(); // all have read the maxima before they are written again
    var sum0 = vec4<f32>(0.0);
    var sum1 = vec4<f32>(0.0);
SUMS
    if (lane < past) {
        sum0 += exp(TAIL0 - top0);
        sum1 += exp(TAIL1 - top1);
    }
    numer[lane * 2u] = sum0;
    numer[lane * 2u + 1u] = sum1;
    fold(lane, false);
    sum0 = numer[0];
    sum1 = numer[1];

    let d = lane % D4;
    let part = lane / D4; // a thread adds every fourth position
    let zero = pp.count >> 24u; // 0, which the compiler does not know
ACCS
CHUNKS
    if (part < past) {
        let v = half4(values[kv + place(at, 2048u + part, sparse, blocks) * KV * D4 + d]);
TAIL_ADDS
    }
    // Each head's sums over the thread's classes, as ATTEND's, and its output.
OUTPUTS
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{bytes, Gpu};
    use crate::search::bench::read_back;

    /// Which cards take it unasked, and for which heads and budget it is written.
    #[test]
    fn the_cards_and_shapes_that_take_it() {
        assert_eq!([(0x1002, 0x744C), (0x1002, 0x747E), (0x1002, 0x7480), (0x1002, 0x7550), (0x10DE, 0x744C)].map(|(v, d)| attend16_wanted(v, d)), [cfg!(windows), cfg!(windows), false, false, false]);
        assert_eq!([(8, 512), (12, 512), (8, 256)].map(|(g, blocks)| attend16_fits(g, blocks)), [true, false, false]);
    }

    /// On a GPU that takes it: every word of `attend_group` with keys and values in 16 bits, for runs whose positions read all before
    /// them, some or many, across the budget's edge (2,048 to 2,051 keys read whole, then chosen), and past it; and of its twin
    /// on the cache of old positions, a part of a run through a table.
    #[test]
    fn every_word_of_attend_group() {
        let Some(gpu) = Gpu::of_a_test().filter(|gpu| attend16_wanted(gpu.vendor, gpu.device_id)) else { return };
        let (heads, kv, budget, dim, context) = (16usize, 2usize, 512usize, 256usize, 6000usize);
        let mut r = crate::mma::check::Rng::new(7);
        let mut value = |scale: f32| ((r.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale;
        let most = 60;
        let q: Vec<f32> = (0..most * heads * dim).map(|_| value(2.0)).collect();
        let qkv: Vec<f32> = (0..most * (heads + kv) * 2 * dim).map(|_| value(3.0)).collect();
        // Keys and values as 16-bit floats of -2 to 2, two a word.
        let mut halves = |n: usize| -> Vec<u32> { (0..n / 2).map(|_| { let w = (value(1.0).to_bits() >> 3) ^ value(1.0).to_bits(); (w & 0xbfff_bfff) & !0x4000_4000 }).collect() };
        let (keys, values) = (halves(context * kv * dim), halves(context * kv * dim));
        let whole = |words: &[u32]| gpu.weights(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let (q, qkv, keys, values) = (gpu.weights(bytes(&q)), gpu.weights(bytes(&qkv)), whole(&keys), whole(&values));
        let constants = [("HEADS", heads as f64), ("KV", kv as f64), ("BUDGET", budget as f64)];
        let sources = [kv16(attend_group(heads / kv, 4 * budget + 3)), attend16()];
        let kernels = sources.each_ref().map(|s| gpu.kernel_as(s, &constants, true));
        let through = sources.each_ref().map(|s| gpu.kernel_as(&kvram_attend(s.clone(), true), &constants, true));
        // The blocks in another order than the context's, as the cache has them.
        let table: Vec<u32> = (0..context as u32 / 4).map(|b| (b * 7 + 3) % (context as u32 / 4)).collect();
        assert!(gcd(7, context / 4) == 1);
        let table = whole(&table);
        for (pos, count) in [(0usize, 40usize), (250, 20), (1000, 30), (2030, 60), (2300, 40), (5900, 60)] {
            // Each position's blocks, in order: every one it sees that a step of its own leaves.
            let chosen: Vec<u32> = (0..count)
                .flat_map(|t| {
                    let sees = (pos + t + 1) / 4;
                    let mut all: Vec<u32> = (0..sees as u32).collect();
                    let mut i = t * 31;
                    while all.len() > budget {
                        i = (i * 5 + 17) % all.len();
                        all.remove(i);
                    }
                    all.resize(budget, 0);
                    all
                })
                .collect();
            let chosen = whole(&chosen);
            let len = count * heads * dim;
            let att = gpu.storage((len * 4) as u64);
            let words = |kernel: &wgpu::ComputePipeline, first: usize, more: &[&wgpu::Buffer]| {
                let at = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&at, 0, &run(pos, count - first, first, 0));
                gpu.queue.write_buffer(&att, 0, &vec![0u8; len * 4]);
                let bind = gpu.bind(kernel, &[&[&at, &q, &keys, &values, &qkv, &att, &chosen], more].concat());
                read_back(&gpu, &[(kernel, &bind, (kv as u32, (count - first) as u32, 1))], &att, len)
            };
            let [old, new] = kernels.each_ref().map(|kernel| words(kernel, 0, &[]));
            assert!(old.iter().any(|&w| w != 0) && old.iter().all(|&w| f32::from_bits(w).is_finite()));
            assert!(old == new, "a run of {count} from {pos}: {} of {len} words differ", old.iter().zip(&new).filter(|(a, b)| a != b).count());
            let [old, new] = through.each_ref().map(|kernel| words(kernel, 7, &[&table]));
            assert!(old == new, "a part of a run of {count} from {pos}, through the table: {} of {len} words differ", old.iter().zip(&new).filter(|(a, b)| a != b).count());
        }
    }

    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 { a } else { gcd(b, a % b) }
    }
}
