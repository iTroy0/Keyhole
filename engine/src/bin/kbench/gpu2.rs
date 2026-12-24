//! The second pass over the GPU's kernels (results/writing.md, "The second pass"): each
//! rewrite beside the kernel it would replace, its time on this card and its bits against that
//! kernel on random inputs.
//!
//!   kbench narrow        the products of few rows or few columns (the mixers' hc down and up), a
//!                        thread's walk asked for several steps ahead: time and bits

use crate::model::{filled, Fill};
use crate::step::timed;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use wgpu::{BindGroup, Buffer, BufferUsages};

/// Words of a buffer, read back.
fn words(gpu: &Gpu, buffer: &Buffer) -> Vec<u32> {
    let staging = gpu.staging(buffer.size());
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    gpu.queue.submit([enc.finish()]);
    let mut out = vec![];
    gpu.read(&[&staging], |_, back| out = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect());
    out
}

/// One step of a thread's walk in the step's product (qwen4_kernels.rs Q8_WALK and IQ4_WALK
/// with one row and one position): what it asks the memory for at word `j` (as `k{a}` and the
/// values it loads), and what it then adds to its sum.
fn step(iq4: bool, a: usize, j: &str) -> (String, String) {
    let wrap = format!("        let j{a} = {j};\n        let k{a} = select(j{a}, j{a} - words, j{a} >= words);\n");
    match iq4 {
        false => (
            format!("{wrap}        let x{a} = x[xb[0] + k{a}];\n        let b{a} = r0 * BLOCKS + k{a} / 8u;\n        let s{a} = w[ROWS * BLOCKS * 8u + b{a} / 2u];\n        let q{a} = w[r0 * BLOCKS * 8u + k{a}];\n"),
            format!("        acc[0] = fma(unpack2x16float(s{a})[b{a} % 2u], dot4(vec4<f32>(unpack4xI8(q{a})), x{a}, 0.0), acc[0]);\n"),
        ),
        true => (
            format!("{wrap}        let xo{a} = (k{a} / 4u) * 8u + k{a} % 4u;\n        let x{a} = x[xb[0] + xo{a}];\n        let t{a} = x[xb[0] + xo{a} + 4u];\n        let b{a} = r0 * BLOCKS + k{a} / 4u;\n        let s{a} = w[ROWS * words + b{a} / 2u];\n        let q{a} = w[r0 * words + k{a}];\n"),
            format!("        acc[0] = fma(unpack2x16float(s{a})[b{a} % 2u], dot4(vec4<f32>(NL[(q{a} >> 4u) & 15u], NL[(q{a} >> 12u) & 15u], NL[(q{a} >> 20u) & 15u], NL[q{a} >> 28u]), t{a}, dot4(vec4<f32>(NL[q{a} & 15u], NL[(q{a} >> 8u) & 15u], NL[(q{a} >> 16u) & 15u], NL[(q{a} >> 24u) & 15u]), x{a}, 0.0)), acc[0]);\n"),
        ),
    }
}

/// The step's product (qwen4_kernels.rs PRODUCT with one row and one position a workgroup, Q8_0
/// or IQ4_NL) with `ahead` steps of a thread's walk asked for before any of them is used: the
/// same words, the same fused multiply-adds in the same order, so the same bits. A thread that
/// waits for each word before it asks for the next spends a memory's latency a step; a matrix
/// of few rows has too few threads for that to hide behind the others' reads.
pub fn product_ahead(source: &str, iq4: bool, ahead: usize) -> String {
    let (from, to) = (source.find("    let words = BLOCKS * ").expect("the product's walk"), source.find("    for (var s = 0u; s < R * T; s++) {").expect("the end of the product's walk"));
    assert!(source.contains("const R = 1u;") && source.contains("const T = 1u;"), "the product is not the step's");
    let mut walk = format!("    let words = BLOCKS * {}u;\n    let start = r0 * 64u % words;\n    var j = lane + start;\n    for (; j + {}u < words + start; j += {}u) {{\n", if iq4 { 4 } else { 8 }, 64 * (ahead - 1), 64 * ahead);
    let steps: Vec<(String, String)> = (0..ahead).map(|a| step(iq4, a, &format!("j + {}u", 64 * a))).collect();
    steps.iter().for_each(|s| walk += &s.0);
    steps.iter().for_each(|s| walk += &s.1);
    let (ask, add) = step(iq4, 0, "j");
    walk += &format!("    }}\n    for (; j < words + start; j += 64u) {{\n{ask}{add}    }}\n");
    [&source[..from], &walk, &source[to..]].concat()
}

/// `source` with `from`, which it holds exactly once, replaced by `to`.
fn swap(source: &str, from: &str, to: &str) -> String {
    assert_eq!(source.matches(from).count(), 1, "the kernel no longer reads as the rewrite expects: {from:?}");
    source.replace(from, to)
}

/// The same for the step's bf16 product (BF16_WALK: the routers, the indexer's projections).
pub fn bf16_ahead(source: &str, ahead: usize) -> String {
    let (from, to) = (source.find("    for (var k = lane; k < BLOCKS * 8u; k += 64u) {").expect("the bf16 product's walk"), source.find("    for (var s = 0u; s < R * T; s++) {").expect("the end of the product's walk"));
    assert!(source.contains("const R = 1u;") && source.contains("const T = 1u;") && source.contains("two.x << 16u"), "the product is not the step's bf16 one");
    let one = |a: usize, k: &str| {
        (
            format!("        let x{a} = x[xb[0] + {k}];\n        let l{a} = w[r0 * BLOCKS * 16u + 2u * ({k})];\n        let h{a} = w[r0 * BLOCKS * 16u + 2u * ({k}) + 1u];\n"),
            format!("        acc[0] = dot4(vec4<f32>(bitcast<f32>(l{a} << 16u), bitcast<f32>(l{a} & 0xffff0000u), bitcast<f32>(h{a} << 16u), bitcast<f32>(h{a} & 0xffff0000u)), x{a}, acc[0]);\n"),
        )
    };
    let steps: Vec<(String, String)> = (0..ahead).map(|a| one(a, &format!("k + {}u", 64 * a))).collect();
    let mut walk = format!("    var k = lane;\n    for (; k + {}u < BLOCKS * 8u; k += {}u) {{\n", 64 * (ahead - 1), 64 * ahead);
    steps.iter().for_each(|s| walk += &s.0);
    steps.iter().for_each(|s| walk += &s.1);
    let (ask, add) = one(0, "k");
    walk += &format!("    }}\n    for (; k < BLOCKS * 8u; k += 64u) {{\n{ask}{add}    }}\n");
    [&source[..from], &walk, &source[to..]].concat()
}

/// The step's product as the step commands build it: with KBENCH_AHEAD=N, a Q8_0 or IQ4_NL
/// product asks for N steps of a thread's walk ahead (`product_ahead`; 1: one at a time, as
/// the step's kernel did before the second pass; qwen4_kernels.rs asks for 4), and with
/// KBENCH_AHEAD_BF16=N a bf16 one (`bf16_ahead`); the others are left.
pub fn step_product(source: String) -> String {
    let n = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0);
    match (n("KBENCH_AHEAD"), n("KBENCH_AHEAD_BF16")) {
        (Some(ahead), _) if source.contains("unpack2x16float") => product_ahead(&source, source.contains("const NL"), ahead),
        (_, Some(ahead)) if source.contains("two.x << 16u") => bf16_ahead(&source, ahead),
        _ => source,
    }
}

/// `source` rewritten by `rewrite` if the environment's `name` is "new".
pub fn switched(name: &str, source: String, rewrite: impl Fn(&str) -> String) -> String {
    if std::env::var(name).is_ok_and(|v| v == "new") {
        rewrite(&source)
    } else {
        source
    }
}

/// qwen4_kernels.rs's DELTA with a thread's two walks down its column of S asked for `ahead`
/// rows at a time: the same products and sums in the same order.
pub fn delta_ahead(source: &str, ahead: usize) -> String {
    let rows = |f: &dyn Fn(usize) -> String| (0..ahead).map(f).collect::<String>();
    let at = |a: usize| if a == 0 { "r".to_string() } else { format!("r + {a}u") };
    let loads = rows(&|a| format!("            let a{a} = state[s0 + ({}) * DK];\n", at(a)));
    let first = format!("        for (var r = 0u; r < DK; r += {ahead}u) {{\n{loads}{}        }}\n", rows(&|a| format!("            kv += a{a} * decay * ks[{}];\n", at(a))));
    let second = format!(
        "        for (var r = 0u; r < DK; r += {ahead}u) {{\n{loads}{}{}{}        }}\n",
        rows(&|a| format!("            let n{a} = a{a} * decay + ks[{}] * delta;\n", at(a))),
        rows(&|a| format!("            state[s1 + ({}) * DK] = n{a};\n", at(a))),
        rows(&|a| format!("            o += n{a} * qs[{}];\n", at(a)))
    );
    let source = swap(source, "        for (var r = 0u; r < DK; r++) {\n            kv += state[s0 + r * DK] * decay * ks[r];\n        }\n", &first);
    swap(&source, "        for (var r = 0u; r < DK; r++) {\n            let s = state[s0 + r * DK] * decay + ks[r] * delta;\n            state[s1 + r * DK] = s;\n            o += s * qs[r];\n        }\n", &second)
}

/// qwen4_kernels.rs's DELTA with the first position's copy of the head's state asked for at the
/// kernel's start, every row of a thread's column at once, kept only by a sink no run reaches: the
/// walks themselves as they are. KBENCH_DELTA=fetch.
pub fn delta_fetch(source: &str) -> String {
    let fetch = "    var seen = 0.0;\n    {\n        let base = ring_from(0u) * VALUES * DK * DK + j * DK * DK + t;\n        for (var r = 0u; r < DK; r++) {\n            seen = max(seen, state[base + r * DK]);\n        }\n    }\n";
    let source = swap(source, "    for (var at = 0u; at < pp.count; at++) {\n", &format!("{fetch}    for (var at = 0u; at < pp.count; at++) {{\n"));
    swap(&source, "(1.0 / (1.0 + exp(-p[pb + z + j * DK + t])));\n    }\n}\n", "(1.0 / (1.0 + exp(-p[pb + z + j * DK + t])));\n    }\n    if (pp.count > 0x40000000u) {\n        out[t] = seen;\n    }\n}\n")
}

/// DELTA with a head's 128 columns cut among four workgroups of 32 threads (dispatch VALUES x 4),
/// each making the q and k norms of the whole head itself, to time a step's delta rule with four
/// times the workgroups: the output is o / sqrt(128), without the norm and the gate, which would
/// need a dispatch of their own (wrong numbers). KBENCH_DELTA=split.
pub fn delta_split() -> String {
    let body = r#"
override KEYS: u32;
override VALUES: u32;
override EPS: f32;
override SCALE: f32;
override ROW: u32;
const DK = 128u;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<f32>;
@group(0) @binding(3) var<storage, read> a_neg: array<f32>;
@group(0) @binding(4) var<storage, read> dt: array<f32>;
@group(0) @binding(5) var<storage, read> gamma: array<f32>;
@group(0) @binding(6) var<storage, read_write> state: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<f32, 128>;
var<workgroup> ks: array<f32, 128>;
var<workgroup> red: array<f32, 128>;

fn total(t: u32, v0: f32, v1: f32, v2: f32, v3: f32) -> f32 {
    workgroupBarrier();
    red[t] = v0;
    red[t + 32u] = v1;
    red[t + 64u] = v2;
    red[t + 96u] = v3;
    workgroupBarrier();
    red[t] += red[t + 64u];
    red[t + 32u] += red[t + 96u];
    for (var half = 32u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (t < half) {
            red[t] += red[t + half];
        }
    }
    workgroupBarrier();
    return red[0];
}

fn log1p(v: f32) -> f32 {
    if (v < 0.0625) {
        return v * (1.0 - v * (0.5 - v * (1.0 / 3.0 - v * (0.25 - v * 0.2))));
    }
    return log(1.0 + v);
}

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let j = group.x / 4u;
    let c = (group.x % 4u) * 32u + t;
    let i = j % KEYS;
    let channels = (2u * KEYS + VALUES) * DK;
    let z = (2u * KEYS + VALUES) * DK;
    let gates = z + VALUES * DK;
    for (var at = 0u; at < pp.count; at++) {
        let s0 = ring_from(at) * VALUES * DK * DK + j * DK * DK + c;
        let s1 = ring_to(at) * VALUES * DK * DK + j * DK * DK + c;
        let ub = at * channels;
        let pb = at * ROW;
        let q0 = u[ub + i * DK + t];
        let q1 = u[ub + i * DK + t + 32u];
        let q2 = u[ub + i * DK + t + 64u];
        let q3 = u[ub + i * DK + t + 96u];
        let k0 = u[ub + (KEYS + i) * DK + t];
        let k1 = u[ub + (KEYS + i) * DK + t + 32u];
        let k2 = u[ub + (KEYS + i) * DK + t + 64u];
        let k3 = u[ub + (KEYS + i) * DK + t + 96u];
        let rq = inverseSqrt(total(t, q0 * q0, q1 * q1, q2 * q2, q3 * q3) + EPS);
        qs[t] = q0 * rq;
        qs[t + 32u] = q1 * rq;
        qs[t + 64u] = q2 * rq;
        qs[t + 96u] = q3 * rq;
        let rk = inverseSqrt(total(t, k0 * k0, k1 * k1, k2 * k2, k3 * k3) + EPS);
        ks[t] = k0 * rk;
        ks[t + 32u] = k1 * rk;
        ks[t + 64u] = k2 * rk;
        ks[t + 96u] = k3 * rk;
        let beta = 1.0 / (1.0 + exp(-p[pb + gates + j]));
        let x = p[pb + gates + VALUES + j] + dt[j];
        let soft = select(log1p(exp(x)), x, x > 20.0);
        let decay = exp(a_neg[j] * soft);
        workgroupBarrier();
        var kv = 0.0;
        for (var r = 0u; r < DK; r++) {
            kv += state[s0 + r * DK] * decay * ks[r];
        }
        let delta = (u[ub + (2u * KEYS + j) * DK + c] - kv) * beta;
        var o = 0.0;
        for (var r = 0u; r < DK; r++) {
            let s = state[s0 + r * DK] * decay + ks[r] * delta;
            state[s1 + r * DK] = s;
            o += s * qs[r];
        }
        out[(at * VALUES + j) * DK + c] = o * SCALE * gamma[c];
    }
}
"#;
    let delta = k::delta();
    let pos_ring = &delta[..delta.find("override KEYS").expect("DELTA's constants")];
    format!("{pos_ring}{body}")
}

/// DELTA with parts cut out, to time what is left (wrong numbers): KBENCH_DELTA=cut1, its first
/// walk (Sᵀk̂ read as 0); cut2, the second walk's reads (the row is k̂ δ); cut12, both.
pub fn delta_cut(source: &str, which: &str) -> String {
    let mut s = source.to_string();
    if which.contains('1') {
        s = swap(&s, "            kv += state[s0 + r * DK] * decay * ks[r];\n", "            kv += 0.0 * ks[r];\n");
    }
    if which.contains('2') {
        s = swap(&s, "            let s = state[s0 + r * DK] * decay + ks[r] * delta;\n", "            let s = ks[r] * delta;\n");
    }
    if which.contains('w') {
        s = swap(&s, "            state[s1 + r * DK] = s;\n", "            if (s == 1.2345678) { state[s1 + r * DK] = s; }\n");
    }
    if which.contains('n') {
        s = swap(&s, "        qs[t] = q * inverseSqrt(total(t, q * q) + EPS);\n        ks[t] = k * inverseSqrt(total(t, k * k) + EPS);\n", "        qs[t] = q;\n        ks[t] = k;\n");
        s = swap(&s, "inverseSqrt(total(t, o * o) / f32(DK) + EPS)", "inverseSqrt(o * o / f32(DK) + EPS)");
    }
    s
}

/// The two write-backs as qwen4_kernels.rs had them at main 0402b8e, a thread's elements asked
/// for one at a time: with KBENCH_WRITE=old the step commands build these, to time the kernels
/// before and after and to hold the bits of the step's logits against them.
pub const OLD_AFTER_MOE: &str = include_str!("after_moe_0402b8e.wgsl");
pub const OLD_AFTER_MIXER: &str = include_str!("after_mixer_0402b8e.wgsl");

/// The kernel as it is now, or with KBENCH_WRITE=old as it was.
pub fn write_back(now: String, old: &str) -> String {
    if std::env::var("KBENCH_WRITE").is_ok_and(|v| v == "old") {
        old.to_string()
    } else {
        now
    }
}

/// The attention in one kernel as qwen4_kernels.rs had it at main 0ad1a24 (Pos, kernels::FOLD,
/// ATTEND), before its scores went to a kernel of their own: what the cuts and trials below
/// are of, and what the engine's two kernels are held against.
pub const ONE_ATTEND: &str = include_str!("attend_0ad1a24.wgsl");

/// That ATTEND as KBENCH_ATTEND2 says: "noscore" and "novalues" cut a part out, to
/// time the rest (wrong numbers); "scoreN" asks for N of a score's keys before they are used,
/// the head's query kept in workgroup memory; "keysN" the same with the query read where it is.
pub fn attend_variant(source: String) -> String {
    let score = "    for (var k = 0u; k < D4; k++) {\n        acc += dot(q[qa + k], keys[kv + i * KV * D4 + k]);\n    }\n";
    let ahead = |n: usize, query: &dyn Fn(usize) -> String| {
        let at = |a: usize| if a == 0 { "k".to_string() } else { format!("k + {a}u") };
        let loads: String = (0..n).map(|a| format!("        let k{a} = keys[kv + i * KV * D4 + {}];\n", at(a))).collect();
        let dots: String = (0..n).map(|a| format!("        acc += dot({}, k{a});\n", query(a))).collect();
        format!("    for (var k = 0u; k < D4; k += {n}u) {{\n{loads}{dots}    }}\n")
    };
    let no_score = |s: &str| swap(s, score, "    acc = (q[qa].x + keys[kv + i * KV * D4].x) * 0.0;\n");
    let no_values = |s: &str| swap(s, "    var acc = vec4<f32>(0.0);\n    for (var c = 0u; c < n; c += WIDE) {\n", "    var acc = values[kv] * 0.0;\n    for (var c = 0u; c < 0u; c += WIDE) {\n");
    match std::env::var("KBENCH_ATTEND2").as_deref() {
        // A binding the kernel no longer reads would leave its layout: each cut keeps one read of it.
        Ok("noscore") => no_score(&source),
        Ok("novalues") => no_values(&source),
        Ok("neither") => no_values(&no_score(&source)),
        // The score's loop with one of its two loads a step left out (wrong numbers): which of them it waits for.
        Ok("nokeys") => swap(&source, score, "    acc = keys[kv + i * KV * D4].x * 0.0;\n    for (var k = 0u; k < D4; k++) {\n        acc += dot(q[qa + k], vec4<f32>(0.5));\n    }\n"),
        Ok("noq") => swap(&source, score, "    acc = q[qa].x * 0.0;\n    for (var k = 0u; k < D4; k++) {\n        acc += dot(vec4<f32>(0.5), keys[kv + i * KV * D4 + k]);\n    }\n"),
        Ok(v) if v.starts_with("keys") => {
            let n: usize = v[4..].parse().expect("keysN");
            swap(&source, score, &ahead(n, &|a| if a == 0 { "q[qa + k]".to_string() } else { format!("q[qa + k + {a}u]") }))
        }
        Ok(v) if v.starts_with("score") => {
            let n: usize = v[5..].parse().expect("scoreN");
            let source = swap(&source, score, &ahead(n, &|a| if a == 0 { "query[k]".to_string() } else { format!("query[k + {a}u]") }));
            let source = swap(&source, "var<workgroup> sums: array<vec4<f32>, 256>;\n", "var<workgroup> sums: array<vec4<f32>, 256>;\nvar<workgroup> query: array<vec4<f32>, 64>;   // the head's query\n");
            let source = swap(&source, "    var top = -3.0e38;\n", "    if (lane < D4) {\n        query[lane] = q[qa + lane];\n    }\n    workgroupBarrier();\n    var top = -3.0e38;\n");
            swap(&source, "fn score(qa: u32, kv: u32, i: u32) -> f32 {", "fn score(qa: u32, kv: u32, i: u32) -> f32 { // qa: the query is in `query`")
        }
        _ => source,
    }
}

/// The attention's scores for a step or a short run, a key a workgroup (KBENCH_ATTEND=keyed):
/// thread k has dims 4k to 4k + 3 of one position's key and multiplies them into those dims of
/// each of the G query heads that read that key; then thread g adds its query's 64 products
/// in the order ATTEND's `score` adds them. A key is loaded once for its G queries, where
/// ATTEND loads it once for each. Dispatch (MOST, KV, count).
const KEYED_SCORES: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;
override SHORT: u32;    // most positions `scores` has room for
const D4 = 64u;
override MOST: u32 = 4u * BUDGET + 3u;
override G: u32 = HEADS / KV;   // query heads a key head serves
override TERMS: u32 = G * 64u;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(3) var<storage, read> chosen: array<u32>;           // [position][BUDGET]
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;     // [position < SHORT][HEADS][MOST]

var<workgroup> terms: array<f32, TERMS>;   // [query head of the key][thread]

PLACE
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x;
    let at = group.z;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u;
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    if (pp.count > SHORT || i >= n) {
        return;
    }
    let key = keys[group.y * D4 + place(at, i, sparse, blocks) * KV * D4 + lane];
    for (var g = 0u; g < G; g++) {
        terms[g * 64u + lane] = dot(q[(at * HEADS + group.y * G + g) * D4 + lane], key);
    }
    workgroupBarrier();
    if (lane < G) {
        var acc = 0.0;
        for (var k = 0u; k < D4; k++) {
            acc += terms[lane * 64u + k];
        }
        scores[(at * HEADS + group.y * G + lane) * MOST + i] = acc / 16.0;
    }
}
"#;

/// The keys and values a run's queries are about to read, read once beforehand by many threads
/// at once (KBENCH_ATTEND2=touch): a position's key and value a workgroup, a thread four dims
/// of each. ATTEND's threads then find in the card's cache what they wait for one load after
/// another; its own text and bits are untouched. Dispatch (MOST, KV, count).
const TOUCH: &str = r#"
override KV: u32;
override BUDGET: u32;
const D4 = 64u;
override MOST: u32 = 4u * BUDGET + 3u;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(2) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> chosen: array<u32>;           // [position][BUDGET]
@group(0) @binding(4) var<storage, read_write> touched: array<f32>;    // [position][KV][MOST]: a number of each, so that the loads are not for nothing

var<workgroup> part: array<f32, 64>;

PLACE
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x;
    let at = group.z;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u;
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    if (i >= n) {
        return;
    }
    let its = (place(at, i, sparse, blocks) * KV + group.y) * D4 + lane;
    part[lane] = keys[its].x + values[its].x;
    workgroupBarrier();
    if (lane == 0u) {
        touched[(at * KV + group.y) * MOST + i] = part[0] + part[21] + part[42] + part[63];
    }
}
"#;

pub fn touch() -> String {
    let source = ONE_ATTEND;
    let (from, to) = (source.find("// The context position of the i-th position").expect("ATTEND's place"), source.find("// q of the head").expect("ATTEND's score"));
    [k::POS, &TOUCH.replace("PLACE", &source[from..to])].concat()
}

/// The attention's scores for a step or a short run with their operands in workgroup memory
/// (KBENCH_ATTEND=staged): a workgroup of 256 threads takes one key head, the G query heads
/// that read it and P positions of the context. Its threads first load those G queries and P
/// keys once, eight or nine loads of four dims a thread; then G x P of them compute a score
/// each, by ATTEND's own sum, over what was loaded. In ATTEND every score's thread loads its
/// key itself, 64 loads a score, a wave's 64 threads from 64 places.
/// Dispatch (ceil(MOST / P), KV, count), P = 256 / G (`staged_groups`).
const STAGED_SCORES: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;
override SHORT: u32;    // most positions `scores` has room for
const D4 = 64u;
override MOST: u32 = 4u * BUDGET + 3u;
override G: u32 = HEADS / KV;          // query heads a key head serves
override P: u32 = 256u / G;            // positions a workgroup takes
override ITEMS: u32 = (G + P) * 64u;   // what it loads, four dims each

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(3) var<storage, read> chosen: array<u32>;           // [position][BUDGET]
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;     // [position < SHORT][HEADS][MOST]

var<workgroup> held: array<vec4<f32>, ITEMS>;   // the G queries, then the P keys

PLACE
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.z;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u;
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let i0 = group.x * P;
    if (pp.count > SHORT || i0 >= n) {
        return;
    }
    for (var j = lane; j < ITEMS; j += 256u) {
        let which = j / 64u;
        let k = j % 64u;
        if (which < G) {
            held[j] = q[(at * HEADS + group.y * G + which) * D4 + k];
        } else {
            let i = min(i0 + which - G, n - 1u); // past the last position: the last again, for no score
            held[j] = keys[group.y * D4 + place(at, i, sparse, blocks) * KV * D4 + k];
        }
    }
    workgroupBarrier();
    let g = lane % G;
    let i = i0 + lane / G;
    if (lane < G * P && i < n) {
        var acc = 0.0;
        for (var k = 0u; k < D4; k++) {
            acc += dot(held[g * 64u + k], held[(G + lane / G) * 64u + k]);
        }
        scores[(at * HEADS + group.y * G + g) * MOST + i] = acc / 16.0;
    }
}
"#;

pub fn staged_scores() -> String {
    let source = ONE_ATTEND;
    let (from, to) = (source.find("// The context position of the i-th position").expect("ATTEND's place"), source.find("// q of the head").expect("ATTEND's score"));
    [k::POS, &STAGED_SCORES.replace("PLACE", &source[from..to])].concat()
}

/// A scores kernel that computes a score by ATTEND's `score` (rewrites::attend_scores, a thread
/// a score), with `n` of a score's keys and of its query asked for before they are multiplied
/// (KBENCH_ATTEND=split2aN): the same products added in the same order.
pub fn scores_ahead(source: &str, n: usize) -> String {
    let score = "    for (var k = 0u; k < D4; k++) {\n        acc += dot(q[qa + k], keys[kv + i * KV * D4 + k]);\n    }\n";
    let at = |a: usize| if a == 0 { "k".to_string() } else { format!("k + {a}u") };
    let loads: String = (0..n).map(|a| format!("        let k{a} = keys[kv + i * KV * D4 + {}];\n        let q{a} = q[qa + {}];\n", at(a), at(a))).collect();
    let dots: String = (0..n).map(|a| format!("        acc += dot(q{a}, k{a});\n")).collect();
    swap(source, score, &format!("    for (var k = 0u; k < D4; k += {n}u) {{\n{loads}{dots}    }}\n"))
}

/// STAGED_SCORES's workgroups for a run of `count`.
pub fn staged_groups(heads: usize, kv: usize, budget: usize, count: usize) -> [u32; 3] {
    [(4 * budget + 3).div_ceil(256 / (heads / kv)) as u32, kv as u32, count as u32]
}

pub fn keyed_scores() -> String {
    let source = ONE_ATTEND;
    let (from, to) = (source.find("// The context position of the i-th position").expect("ATTEND's place"), source.find("// q of the head").expect("ATTEND's score"));
    [k::POS, &KEYED_SCORES.replace("PLACE", &source[from..to])].concat()
}

/// ATTEND as it is, but for a step or a short run its scores taken from `scores` (binding 7),
/// where a kernel before it left them; a longer run's computed here as they are now.
pub fn attend_from_scores(source: &str) -> String {
    let source = swap(source, "        kept[i] = score(qa, kv, place(at, i, sparse, blocks));\n", "        if (pp.count > SHORT) {\n            kept[i] = score(qa, kv, place(at, i, sparse, blocks));\n        } else {\n            kept[i] = scores[(at * HEADS + head) * MOST + i];\n        }\n");
    // The new binding goes after ATTEND's last, whatever its comment says.
    let decl = "@group(0) @binding(6) var<storage, read> chosen: array<u32>;";
    let end = source.find(decl).expect("ATTEND's last binding") + decl.len();
    let end = end + source[end..].find('\n').expect("a line's end") + 1;
    format!("{}@group(0) @binding(7) var<storage, read> scores: array<f32>;   // [position < SHORT][HEADS][MOST]\noverride SHORT: u32;\n{}", &source[..end], &source[end..])
}

/// The mixers' four narrow products, 48 distinct matrices each one after another in one pass
/// (each writes the one y, so there is a barrier between them, as in a step): the step's
/// kernel with 1, 2, 4 (as it is) and 8 steps of a thread's walk asked for before any is used.
/// The bits of each against one at a time, on the first matrix.
pub fn narrow() {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(2);
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, 1));
    println!("48 distinct matrices one after another in one pass, us a matrix (best and median of 5), and the bits against the kernel as it is");
    println!("{:<34} {:>8} {:>16} {:>16} {:>16} {:>16}", "product", "MB", "one at a time", "2 ahead", "4 (as it is)", "8 ahead");
    for (name, iq4, rows, cols) in [("hc_attn_down Q8_0 324x10240", false, 324usize, 10240usize), ("hc_ffn_down IQ4_NL 324x10240", true, 324, 10240), ("hc_attn_up Q8_0 10240x320", false, 10240, 320), ("hc_ffn_up IQ4_NL 10240x320", true, 10240, 320), ("shared down Q8_0 2560x640", false, 2560, 640), ("out Q8_0 2560x6144", false, 2560, 6144), ("linear in Q8_0 16480x2560", false, 16480, 2560)] {
        let bytes = rows * cols / 32 * if iq4 { 18 } else { 34 };
        let n = if bytes > 20_000_000 { 12 } else { 48 };
        let ws: Vec<Buffer> = (0..n).map(|i| filled(&gpu, bytes, Fill::Quant, 900 + i as u64)).collect();
        let x = filled(&gpu, cols * 4, Fill::Floats(-1.0, 1.0), 899);
        let base = if iq4 { k::iq4(1, 1) } else { k::q8(1, 1) };
        let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)];
        let mut line = format!("{name:<34} {:>8.2}", bytes as f64 / 1e6);
        let mut want = vec![];
        for ahead in [1usize, 2, 4, 8] {
            let source = product_ahead(&base, iq4, ahead);
            let pipe = gpu.kernel(&source, &constants);
            let y = gpu.storage(rows as u64 * 4);
            let binds: Vec<BindGroup> = ws.iter().map(|w| gpu.bind(&pipe, &[&params, w, &x, &y])).collect();
            let run = |binds: &[BindGroup]| {
                timed(&gpu, pool, 5, |enc| {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    for b in binds {
                        pass.set_bind_group(0, b, &[]);
                        pass.dispatch_workgroups(1, 256, rows.div_ceil(256) as u32);
                    }
                })
            };
            run(&binds[..1]);
            let got = words(&gpu, &y);
            if ahead == 1 {
                want = got.clone();
            }
            let same = got == want && got.iter().any(|&w| w != 0);
            run(&binds);
            let (best, median) = run(&binds);
            line += &format!(" {:>16}", format!("{:.2} {:.2}{}", best / n as f64 * 1e6, median / n as f64 * 1e6, if same { "" } else { " BITS" }));
        }
        println!("{line}");
    }
}

/// A batch's Q8_0 product in other shapes: R rows and T positions a workgroup, where
/// qwen4_kernels.rs has 8 and 8, on the linear layers' input matrix and 64 positions. Its
/// multiply-adds a second say whether the batch's rate is the card's arithmetic or the
/// kernel's shape; every shape gives the same bits (the sums are a row's and a position's).
pub fn batch_shapes() {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(2);
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let (rows, cols, count) = (16480usize, 2560usize, 64usize);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
    let w = filled(&gpu, rows * cols / 32 * 34, Fill::Quant, 950);
    let x = filled(&gpu, count * cols * 4, Fill::Floats(-1.0, 1.0), 951);
    let period = k::period(cols / 4);
    println!("Q8_0 {rows}x{cols} on {count} positions, R rows and T positions a workgroup: ms (best and median of 5), multiply-adds a second, the bits against 8 and 8");
    let mut want = vec![];
    for (r, t) in [(8usize, 8usize), (4, 8), (8, 4), (4, 4), (2, 8), (8, 2), (16, 8), (8, 16), (1, 8)] {
        let pipe = gpu.kernel(&k::q8(r, t), &[("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)]);
        let y = gpu.storage((count * rows * 4) as u64);
        let bind = gpu.bind(&pipe, &[&params, &w, &x, &y]);
        let tiles = period * rows.div_ceil(period).div_ceil(r);
        let run = || {
            timed(&gpu, pool, 5, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(count.div_ceil(t) as u32, 256, tiles.div_ceil(256) as u32);
            })
        };
        run();
        let (best, median) = run();
        let got = words(&gpu, &y);
        if want.is_empty() {
            want = got.clone();
        }
        println!("{r:>3} x {t:<3} {:>8.3} {:>8.3} ms  {:.2e} a second  {}", best * 1e3, median * 1e3, (rows * cols * count) as f64 / best, if got == want && got.iter().any(|&w| w != 0) { "the same bits" } else { "BITS DIFFER" });
    }
}
