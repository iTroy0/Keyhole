//! A long piece's attention in three kernels, a round of positions at a time (`kbench attnparts DIR [ROUNDS] [FORMS...]`), on the
//! rows `kbench attn` takes: the scores by a thread a key, the queries the whole subgroup's; then the maxima, the exponentials
//! and their sums; then the values' sums, a subgroup a class of positions, the numerators the whole subgroup's.

use crate::attn::{f16, words};
use crate::step::timed;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use std::path::Path;
use wgpu::{Buffer, BufferUsages, ComputePipeline};

/// How the parts are made: FORM = `uU,wW,rR[,t][,p][,16]`.
#[derive(Clone, Copy, Debug)]
struct Form {
    ahead: usize,  // vec4 of a key asked for at once
    wide: usize,   // threads of the scores' workgroup
    round: usize,  // positions a round
    turned: bool,  // the queries laid out by dimension: [position][key head][D4][query head]
    by_place: bool, // the scores' workgroups in the order of a position's keys first, not of the round's positions
    half: bool,    // keys and values in 16 bits
    vahead: usize, // values asked for at once
    long: bool,    // a key in 16 bits read 16 bytes at a time, not 8
    cut: usize,    // for the time alone, wrong numbers: 1 every position the first one's queries, 2 every thread one key, 3 both, 4 every position the first one's blocks
    one: bool,     // `fused`
    ask: bool,     // ... with a key's next vec4 asked for before the sums of those at hand
    scalar: bool,  // ... with the numerators in scalar registers
    woven: bool,   // the two key heads' workgroups in turn, not one's after the other's
}

fn parse(name: &str) -> Form {
    let mut f = Form { ahead: 16, wide: 256, round: 128, turned: false, by_place: false, half: false, vahead: 8, long: false, cut: 0, woven: false, one: false, ask: false, scalar: false };
    for part in name.split(',') {
        match part {
            "t" => f.turned = true,
            "p" => f.by_place = true,
            "16" => f.half = true,
            "l" => f.long = true,
            "one" => f.one = true,
            "a" => f.ask = true,
            "s" => f.scalar = true,
            "i" => f.woven = true,
            _ => {
                let n: usize = part[1..].parse().unwrap_or_else(|_| panic!("a form's part: {part}"));
                match &part[..1] {
                    "u" => f.ahead = n,
                    "w" => f.wide = n,
                    "r" => f.round = n,
                    "v" => f.vahead = n,
                    "x" => f.cut = n,
                    _ => panic!("a form's part: {part}"),
                }
            }
        }
    }
    f
}

const HEAD: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;    // complete blocks of 4 the indexer keeps
const D4 = 64u;          // a head's 256 dims, four at a time
const G = 8u;            // query heads a key head serves
const STRIDE = 2056u;    // scores a head has room for
"#;

const PLACE: &str = r#"
fn place(at: u32, i: u32, sparse: bool, blocks: u32) -> u32 {
    if (!sparse) {
        return i;
    }
    if (i < 4u * BUDGET) {
        return 4u * chosen[at * BUDGET + i / 4u] + i % 4u;
    }
    return 4u * blocks + i - 4u * BUDGET;
}
fn half4(w: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}
"#;

fn scores(f: Form) -> String {
    let each = |n: usize, line: &dyn Fn(usize) -> String| -> String { (0..n).map(line).collect() };
    let (kind, open, close) = if f.long { ("vec4<u32>", "half4(", ")") } else if f.half { ("vec2<u32>", "half4(", ")") } else { ("vec4<f32>", "", "") };
    let q = |h: usize, e: usize| if f.turned { format!("q[qb + (k + {e}u) * G + {h}u]") } else { format!("q[qb + {h}u * D4 + k + {e}u]") };
    let mut b = each(8, &|h| format!("    var s{h} = 0.0;\n"));
    b += &format!("    for (var k = 0u; k < D4; k += {}u) {{\n", f.ahead);
    b += &match f.long {
        true => each(f.ahead / 2, &|e| format!("        let l{e} = keys[(kb + k) / 2u + {e}u];\n        let w{} = l{e}.xy;\n        let w{} = l{e}.zw;\n", 2 * e, 2 * e + 1)),
        false => each(f.ahead, &|e| format!("        let w{e} = keys[kb + k + {e}u];\n")),
    };
    b += &each(f.ahead, &|e| {
        format!("        {{\n            let key = {open}w{e}{close};\n{}        }}\n", each(8, &|h| format!("            let q{h} = {};\n            s{h} = fma(q{h}.w, key.w, fma(q{h}.z, key.z, fma(q{h}.x, key.x, fma(q{h}.y, key.y, s{h}))));\n", q(h, e))))
    });
    b += "    }\n";
    let (x, y, z) = if f.by_place { ("group.y", "group.x", "group.z") } else if f.woven { ("(group.x / KV)", "group.y", "(group.x % KV)") } else { ("group.x", "group.y", "group.z") };
    let place = if f.cut & 4 == 4 { PLACE.replace("chosen[at * BUDGET + i / 4u]", "chosen[pp.slot + i / 4u]") } else { PLACE.to_string() };
    let qb = if f.cut & 1 == 1 { "pp.slot" } else if f.turned { "(at * KV + g) * D4 * G" } else { "(at * HEADS + g * G) * D4" };
    let kb = if f.cut & 2 == 2 { "pp.slot" } else { "g * D4 + i * KV * D4" };
    format!(
        "{}{HEAD}
const WIDE = {}u;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> keys: array<{kind}>;          // [position in the context][KV][D4]
@group(0) @binding(3) var<storage, read> chosen: array<u32>;           // [position][BUDGET]
@group(0) @binding(4) var<storage, read_write> scores: array<vec4<f32>>; // [position of the round][KV][STRIDE][G]
{place}
@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let r = {x};
    let at = pp.shift + r;
    let g = {z};
    let p = pp.pos + r;
    let blocks = (p + 1u) / 4u;
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let idx = {y} * WIDE + lane;
    if (idx >= n) {{
        return;
    }}
    let i = place(at, idx, sparse, blocks);
    let kb = {kb};
    let qb = {qb};
{b}    let o = ((r * KV + g) * STRIDE + idx) * 2u;
    scores[o] = vec4<f32>(s0, s1, s2, s3) / 16.0;
    scores[o + 1u] = vec4<f32>(s4, s5, s6, s7) / 16.0;
}}
",
        k::POS,
        f.wide
    )
}

/// The maxima, the exponentials in the scores' place, and their sums in ATTEND's order.
fn tops(f: Form) -> String {
    let (r, g) = if f.woven { ("group.x / KV", "group.x % KV") } else { ("group.x", "group.y") };
    let each = |line: &dyn Fn(usize) -> String| -> String { (0..9).map(line).collect() };
    format!(
        "{}{HEAD}
const WIDE = 256u;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read_write> scores: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> sums: array<vec4<f32>>; // [position of the round][KV][2]
var<workgroup> folds: array<vec4<f32>, 512>;
@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let r = {r};
    let g = {g};
    let p = pp.pos + r;
    let sparse = (p + 1u) / 4u > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let o = ((r * KV + g) * STRIDE + lane) * 2u;
    var top0 = vec4<f32>(-3.0e38);
    var top1 = vec4<f32>(-3.0e38);
{}{}    folds[lane] = top0;
    folds[256u + lane] = top1;
    workgroupBarrier();
    for (var half = WIDE / 2u; half > 0u; half >>= 1u) {{
        if (lane < half) {{
            folds[lane] = max(folds[lane], folds[lane + half]);
            folds[256u + lane] = max(folds[256u + lane], folds[256u + lane + half]);
        }}
        workgroupBarrier();
    }}
    top0 = folds[0];
    top1 = folds[256];
    workgroupBarrier();
    var sum0 = vec4<f32>(0.0);
    var sum1 = vec4<f32>(0.0);
{}    folds[lane] = sum0;
    folds[256u + lane] = sum1;
    workgroupBarrier();
    for (var half = WIDE / 2u; half > 0u; half >>= 1u) {{
        if (lane < half) {{
            folds[lane] = folds[lane] + folds[lane + half];
            folds[256u + lane] = folds[256u + lane] + folds[256u + lane + half];
        }}
        workgroupBarrier();
    }}
    if (lane == 0u) {{
        sums[(r * KV + g) * 2u] = folds[0];
        sums[(r * KV + g) * 2u + 1u] = folds[256];
    }}
}}
",
        k::POS,
        each(&|j| format!("    var a{j} = vec4<f32>(0.0);\n    var b{j} = vec4<f32>(0.0);\n")),
        each(&|j| format!("    if (lane + {}u < n) {{\n        a{j} = scores[o + {}u];\n        b{j} = scores[o + {}u];\n        top0 = max(top0, a{j});\n        top1 = max(top1, b{j});\n    }}\n", j * 256, j * 512, j * 512 + 1)),
        each(&|j| {
            format!(
                "    if (lane + {}u < n) {{\n        a{j} = exp(a{j} - top0);\n        b{j} = exp(b{j} - top1);\n        sum0 += a{j};\n        sum1 += b{j};\n        scores[o + {}u] = a{j};\n        scores[o + {}u] = b{j};\n    }}\n",
                j * 256,
                j * 512,
                j * 512 + 1
            )
        }),
    )
}

/// The values' sums, a subgroup of 64 threads a class, and the output.
fn values(f: Form) -> String {
    let (r, g) = if f.woven { ("group.x / KV", "group.x % KV") } else { ("group.x", "group.y") };
    let each = |n: usize, line: &dyn Fn(usize) -> String| -> String { (0..n).map(line).collect() };
    let (kind, open, close) = if f.half { ("vec2<u32>", "half4(", ")") } else { ("vec4<f32>", "", "") };
    let adds = |e: &str| each(8, &|h| format!("            acc{h} = fma(vec4<f32>({}{e}.{}), v, acc{h});\n", if h < 4 { "na" } else { "nb" }, ["x", "y", "z", "w"][h % 4]));
    let n = f.vahead;
    let mut b = format!("        for (; i + {}u < n; i += {}u) {{\n", 4 * (n - 1), 4 * n);
    b += &each(n, &|e| format!("            let w{e} = values[kv + place(at, i + {}u, sparse, blocks) * KV * D4 + d];\n", 4 * e));
    b += &each(n, &|e| format!("            {{\n            let na = numer[o + i * 2u + {}u];\n            let nb = numer[o + i * 2u + {}u];\n            let v = {open}w{e}{close};\n{}            }}\n", 8 * e, 8 * e + 1, adds("")));
    b += "        }\n        for (; i < n; i += 4u) {\n";
    b += &format!("            let na = numer[o + i * 2u];\n            let nb = numer[o + i * 2u + 1u];\n            let v = {open}values[kv + place(at, i, sparse, blocks) * KV * D4 + d]{close};\n{}        }}\n", adds(""));
    let outputs = each(8, &|h| {
        format!(
            "    workgroupBarrier();\n    folded[lane] = acc{h};\n    workgroupBarrier();\n    if (lane < 128u) {{\n        folded[lane] += folded[lane + 128u];\n    }}\n    workgroupBarrier();\n    if (lane < D4) {{\n        folded[lane] += folded[lane + 64u];\n        let head = g * G + {h}u;\n        let gate = qkv[at * (HEADS + KV) * 2u * D4 + (2u * head + 1u) * D4 + lane];\n        att[(at * HEADS + head) * D4 + lane] = folded[lane] / sums[(r * KV + g) * 2u + {}u].{} * (1.0 / (1.0 + exp(-gate)));\n    }}\n",
            h / 4,
            ["x", "y", "z", "w"][h % 4]
        )
    });
    format!(
        "{}{HEAD}
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> values: array<{kind}>;
@group(0) @binding(2) var<storage, read> chosen: array<u32>;
@group(0) @binding(3) var<storage, read> numer: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> sums: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> att: array<vec4<f32>>;
var<workgroup> folded: array<vec4<f32>, 256>;
{PLACE}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let r = {r};
    let g = {g};
    let at = pp.shift + r;
    let p = pp.pos + r;
    let blocks = (p + 1u) / 4u;
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let kv = g * D4;
    let o = (r * KV + g) * STRIDE * 2u;
    let d = lane % D4;
    let part = lane / D4;
    let zero = pp.count >> 24u;
{}    for (var c = 0u; c < 4u; c++) {{
        if ((part ^ c) == zero) {{
        var i = c;
{b}        }}
    }}
{outputs}}}
",
        k::POS,
        each(8, &|h| format!("    var acc{h} = vec4<f32>(0.0);\n")),
    )
}

/// The whole attention in one kernel for keys in 16 bits: ATTEND_GROUP's workgroup and order, but a key's `ahead` vec4 asked for at
/// once and the queries at addresses the whole subgroup shares; the keys past the 2,048th by a thread a head and key; and the
/// numerators through workgroup memory, a key's eight side by side (`scalar`: taken into scalar registers).
fn fused(f: Form) -> String {
    let each = |n: usize, line: &dyn Fn(usize) -> String| -> String { (0..n).map(line).collect() };
    let (kind, half4) = if f.half { ("vec2<u32>", "half4") } else { ("vec4<f32>", "") };
    let xyzw = ["x", "y", "z", "w"];
    let q = |h: usize, e: usize| if f.turned { format!("q[qb + (k + {e}u) * G + {h}u]") } else { format!("q[qb + {h}u * D4 + k + {e}u]") };
    let u = f.ahead;
    let mut b = String::new();
    for j in 0..8 {
        b += &each(8, &|h| format!("    var s{j}_{h} = NONE;\n"));
        b += &format!("    if ({}u < n) {{\n        let idx = min(lane + {}u, n - 1u);\n        let kb = kv + place(at, idx, sparse, blocks) * KV * D4;\n", j * 256, j * 256);
        b += &each(8, &|h| format!("        s{j}_{h} = 0.0;\n"));
        if f.ask {
            b += &each(u, &|e| format!("        var n{e} = keys[kb + {e}u];\n"));
        }
        b += &format!("        for (var k = 0u; k < D4; k += {u}u) {{\n");
        if f.ask {
            b += &each(u, &|e| format!("            let w{e} = n{e};\n"));
            b += &format!("            if (k + {u}u < D4) {{\n{}            }}\n", each(u, &|e| format!("                n{e} = keys[kb + k + {}u];\n", u + e)));
        } else {
            b += &each(u, &|e| format!("            let w{e} = keys[kb + k + {e}u];\n"));
        }
        b += &each(u, &|e| {
            format!("            {{\n                let key = {half4}(w{e});\n{}            }}\n", each(8, &|h| format!("                let q{h} = {};\n                s{j}_{h} = fma(q{h}.w, key.w, fma(q{h}.z, key.z, fma(q{h}.x, key.x, fma(q{h}.y, key.y, s{j}_{h}))));\n", q(h, e))))
        });
        b += "        }\n";
        b += &format!("        if (lane + {}u < n) {{\n{}        }} else {{\n{}        }}\n", j * 256, each(8, &|h| format!("            s{j}_{h} = s{j}_{h} / 16.0;\n            top{}.{} = max(top{}.{}, s{j}_{h});\n", h / 4, xyzw[h % 4], h / 4, xyzw[h % 4])), each(8, &|h| format!("            s{j}_{h} = NONE;\n")));
        b += "    }\n";
    }
    let tail_q = if f.turned { "q[qb + k * G + th]" } else { "q[qb + th * D4 + k]" };
    let vec = |j: usize, half: usize| format!("vec4<f32>({})", (0..4).map(|h| format!("s{j}_{}", 4 * half + h)).collect::<Vec<_>>().join(", "));
    let v = f.vahead;
    let first = |s: String| if f.scalar { format!("subgroupBroadcastFirst({s})") } else { s };
    let adds = |e: usize| format!("                let v{e} = {half4}(w{e});\n{}", each(8, &|h| format!("                acc{h} = fma(vec4<f32>(n{}_{e}.{}), v{e}, acc{h});\n", h / 4, xyzw[h % 4])));
    let mut chunks = String::new();
    for j in 0..8 {
        chunks += &format!("    if ({}u < n) {{\n        workgroupBarrier();\n        numer[lane * 2u] = exp({} - top0);\n        numer[lane * 2u + 1u] = exp({} - top1);\n        workgroupBarrier();\n", j * 256, vec(j, 0), vec(j, 1));
        chunks += &format!("        let had = min(n - {}u, 256u);\n        for (var c = 0u; c < 4u; c++) {{\n        if ((part ^ c) == zero) {{\n            var i = c;\n            for (; i + {}u < had; i += {}u) {{\n", j * 256, 4 * (v - 1), 4 * v);
        chunks += &each(v, &|e| format!("                let w{e} = values[kv + place(at, i + {}u, sparse, blocks) * KV * D4 + d];\n", j * 256 + 4 * e));
        chunks += &each(v, &|e| format!("                let n0_{e} = {};\n                let n1_{e} = {};\n", first(format!("numer[i * 2u + {}u]", 8 * e)), first(format!("numer[i * 2u + {}u]", 8 * e + 1))));
        chunks += &each(v, &adds);
        chunks += "            }\n            for (; i < had; i += 4u) {\n";
        chunks += &format!("                let w0 = values[kv + place(at, i + {}u, sparse, blocks) * KV * D4 + d];\n                let n0_0 = {};\n                let n1_0 = {};\n{}", j * 256, first("numer[i * 2u]".into()), first("numer[i * 2u + 1u]".into()), adds(0));
        chunks += "            }\n        }\n        }\n    }\n";
    }
    let outputs = each(8, &|h| {
        format!(
            "    workgroupBarrier();\n    folded[lane] = acc{h};\n    workgroupBarrier();\n    if (lane < 128u) {{\n        folded[lane] += folded[lane + 128u];\n    }}\n    workgroupBarrier();\n    if (lane < D4) {{\n        folded[lane] += folded[lane + 64u];\n        let head = g * G + {h}u;\n        let gate = qkv[at * (HEADS + KV) * 2u * D4 + (2u * head + 1u) * D4 + lane];\n        att[(at * HEADS + head) * D4 + lane] = folded[lane] / total{}.{} * (1.0 / (1.0 + exp(-gate)));\n    }}\n",
            h / 4,
            xyzw[h % 4]
        )
    });
    format!(
        "{}{HEAD}
const NONE = -3.0e38;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> keys: array<{kind}>;
@group(0) @binding(3) var<storage, read> values: array<{kind}>;
@group(0) @binding(4) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> att: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> chosen: array<u32>;
var<workgroup> numer: array<vec4<f32>, 512>;  // [i][2]: the maxima's and the sums' folds, then a chunk's numerators
var<workgroup> folded: array<vec4<f32>, 256>;
var<workgroup> tails: array<f32, 24>;         // [key past the 2,048th][head]
{PLACE}
fn fold(lane: u32, biggest: bool) {{
    workgroupBarrier();
    for (var half = 128u; half > 0u; half >>= 1u) {{
        if (lane < half) {{
            let a0 = numer[lane * 2u];
            let a1 = numer[lane * 2u + 1u];
            let b0 = numer[(lane + half) * 2u];
            let b1 = numer[(lane + half) * 2u + 1u];
            numer[lane * 2u] = select(a0 + b0, max(a0, b0), biggest);
            numer[lane * 2u + 1u] = select(a1 + b1, max(a1, b1), biggest);
        }}
        workgroupBarrier();
    }}
}}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let g = group.x;
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u;
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let kv = g * D4;
    let qb = {};
    var top0 = vec4<f32>(NONE);
    var top1 = vec4<f32>(NONE);
{b}    let past = select(0u, n - 2048u, n > 2048u); // keys past the 2,048th: 3 at most
    if (lane < past * G) {{
        let th = lane % G;
        let kb = kv + place(at, 2048u + lane / G, sparse, blocks) * KV * D4;
        var acc = 0.0;
        for (var k = 0u; k < D4; k++) {{
            let key = {half4}(keys[kb + k]);
            let qq = {tail_q};
            acc = fma(qq.w, key.w, fma(qq.z, key.z, fma(qq.x, key.x, fma(qq.y, key.y, acc))));
        }}
        tails[lane] = acc / 16.0;
    }}
    workgroupBarrier();
    if (lane < past) {{
        top0 = max(top0, vec4<f32>(tails[lane * G], tails[lane * G + 1u], tails[lane * G + 2u], tails[lane * G + 3u]));
        top1 = max(top1, vec4<f32>(tails[lane * G + 4u], tails[lane * G + 5u], tails[lane * G + 6u], tails[lane * G + 7u]));
    }}
    numer[lane * 2u] = top0;
    numer[lane * 2u + 1u] = top1;
    fold(lane, true);
    top0 = numer[0];
    top1 = numer[1];
    workgroupBarrier();
    var total0 = vec4<f32>(0.0);
    var total1 = vec4<f32>(0.0);
{}    if (lane < past) {{
        total0 += exp(vec4<f32>(tails[lane * G], tails[lane * G + 1u], tails[lane * G + 2u], tails[lane * G + 3u]) - top0);
        total1 += exp(vec4<f32>(tails[lane * G + 4u], tails[lane * G + 5u], tails[lane * G + 6u], tails[lane * G + 7u]) - top1);
    }}
    numer[lane * 2u] = total0;
    numer[lane * 2u + 1u] = total1;
    fold(lane, false);
    total0 = numer[0];
    total1 = numer[1];
    let d = lane % D4;
    let part = lane / D4;
    let zero = pp.count >> 24u;
{}{chunks}    if (part < past) {{
        let v = {half4}(values[kv + place(at, 2048u + part, sparse, blocks) * KV * D4 + d]);
{}    }}
{outputs}}}
",
        k::POS,
        if f.turned { "(at * KV + g) * D4 * G" } else { "(at * HEADS + g * G) * D4" },
        (0..8).map(|j| format!("    if (lane + {}u < n) {{\n        total0 += exp({} - top0);\n        total1 += exp({} - top1);\n    }}\n", j * 256, vec(j, 0), vec(j, 1))).collect::<String>(),
        each(8, &|h| format!("    var acc{h} = vec4<f32>(0.0);\n")),
        each(8, &|h| format!("        acc{h} = fma(vec4<f32>(exp(tails[part * G + {h}u] - top{}.{})), v, acc{h});\n", h / 4, xyzw[h % 4])),
    )
}

pub fn attnparts(dir: &Path, rounds: usize, forms: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(2);
    let meta = std::fs::read_to_string(dir.join("meta.txt")).expect("the dump's meta.txt");
    let field = |name: &str| meta.lines().find_map(|l| l.strip_prefix(name)?.trim().parse::<usize>().ok()).unwrap_or_else(|| panic!("meta.txt: no {name}"));
    // KBENCH_COUNT=N: the piece's first N positions alone.
    let most = std::env::var("KBENCH_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let (pos, count) = (field("pos "), field("count ").min(most));
    let (heads, kv, budget, dim) = (16usize, 2usize, 512usize, 256usize);
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let half = |b: &[u8]| -> Vec<u8> { b.chunks_exact(4).flat_map(|w| f16(f32::from_le_bytes(w.try_into().unwrap())).to_le_bytes()).collect() };
    let turned = |b: &[u8]| -> Vec<u8> {
        // [position][HEADS][D4] to [position][KV][D4][G], a vec4 each.
        let mut out = vec![0u8; count * heads * dim * 4];
        for t in 0..count {
            for h in 0..heads {
                for d in 0..dim / 4 {
                    let to = ((t * kv + h / 8) * (dim / 4) * 8 + d * 8 + h % 8) * 16;
                    out[to..to + 16].copy_from_slice(&b[((t * heads + h) * (dim / 4) + d) * 16..][..16]);
                }
            }
        }
        out
    };
    let q_bytes = read("q.bin");
    let (q, qt) = (gpu.weights(&q_bytes), gpu.weights(&turned(&q_bytes)));
    let full: [Buffer; 2] = [gpu.weights(&read("keys.bin")), gpu.weights(&read("values.bin"))];
    let halves: [Buffer; 2] = [gpu.weights(&half(&read("keys.bin"))), gpu.weights(&half(&read("values.bin")))];
    let (qkv, chosen) = (gpu.weights(&read("qkv.bin")), gpu.weights(&read("chosen.bin")));
    let att = gpu.storage((count * heads * dim * 4) as u64);
    let constants = [("HEADS", heads as f64), ("KV", kv as f64), ("BUDGET", budget as f64)];
    let kernel = |source: &str, name: &str| -> ComputePipeline {
        if let Some(dir) = std::env::var_os("KBENCH_SOURCE") {
            std::fs::write(Path::new(&dir).join(format!("{name}.wgsl")), source).expect("writing the source");
        }
        gpu.kernel_as(source, &constants, false)
    };
    println!("a piece of {count} positions from {pos}");
    // The kernel the engine has, in both formats: its time and its words.
    let mut want: [Vec<u32>; 2] = [vec![], vec![]];
    let whole = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&whole, 0, &k::pos(pos, count));
    for (which, [keys, values]) in [&full, &halves].into_iter().enumerate() {
        let source = k::attend_group(heads / kv, 4 * budget + 3);
        let pipe = gpu.kernel(&if which == 1 { k::kv16(source) } else { source }, &constants);
        let bind = gpu.bind(&pipe, &[&whole, &q, keys, values, &qkv, &att, &chosen]);
        let run = |runs: usize| {
            timed(&gpu, pool, runs, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(kv as u32, count as u32, 1);
            })
        };
        run(1);
        want[which] = words(&gpu, &att, count * heads * dim);
        let (best, median) = run(rounds);
        println!("  attend_group, {} bits: {:.3} ms best, {:.3} median; {:.3} us a position", 32 >> which, best * 1e3, median * 1e3, median * 1e6 / count as f64);
    }
    for name in forms {
        let f = parse(name);
        let [keys, vals] = if f.half { &halves } else { &full };
        if f.one {
            let pipe = kernel(&fused(f), name);
            let bind = gpu.bind(&pipe, &[&whole, if f.turned { &qt } else { &q }, keys, vals, &qkv, &att, &chosen]);
            let run = |runs: usize| {
                timed(&gpu, pool, runs, |enc| {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(kv as u32, count as u32, 1);
                })
            };
            gpu.queue.write_buffer(&att, 0, &vec![0u8; count * heads * dim * 4]);
            run(1);
            let differ = words(&gpu, &att, count * heads * dim).iter().zip(&want[f.half as usize]).filter(|(a, b)| a != b).count();
            let (best, median) = run(rounds);
            println!("  {name:<18} {:.3} ms best, {:.3} median; {:.3} us a position; {differ} words differ", best * 1e3, median * 1e3, median * 1e6 / count as f64);
            continue;
        }
        let (s, t, v) = (kernel(&scores(f), "scores"), kernel(&tops(f), "tops"), kernel(&values(f), "values"));
        let room = gpu.storage((f.round * kv * 2056 * 8 * 4) as u64);
        let sums = gpu.storage((f.round * heads * 4) as u64);
        let runs: Vec<(usize, Buffer)> = (0..count)
            .step_by(f.round)
            .map(|first| {
                let n = f.round.min(count - first);
                let at = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&at, 0, &k::run(pos + first, n, first, 0));
                (n, at)
            })
            .collect();
        let binds: Vec<[wgpu::BindGroup; 3]> = runs
            .iter()
            .map(|(_, at)| [gpu.bind(&s, &[at, if f.turned { &qt } else { &q }, keys, &chosen, &room]), gpu.bind(&t, &[at, &room, &sums]), gpu.bind(&v, &[at, vals, &chosen, &room, &sums, &qkv, &att])])
            .collect();
        let tiles = (4 * budget + 3).div_ceil(f.wide) as u32;
        let run = |times: usize, parts: [bool; 3]| {
            timed(&gpu, pool, times, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for ((n, _), binds) in runs.iter().zip(&binds) {
                    let grids = [if f.by_place { [tiles, *n as u32, kv as u32] } else if f.woven { [(*n * kv) as u32, tiles, 1] } else { [*n as u32, tiles, kv as u32] }, if f.woven { [(*n * kv) as u32, 1, 1] } else { [*n as u32, kv as u32, 1] }, if f.woven { [(*n * kv) as u32, 1, 1] } else { [*n as u32, kv as u32, 1] }];
                    for (((pipe, bind), grid), on) in [&s, &t, &v].into_iter().zip(binds).zip(grids).zip(parts) {
                        if on {
                            pass.set_pipeline(pipe);
                            pass.set_bind_group(0, bind, &[]);
                            pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
                        }
                    }
                }
            })
        };
        gpu.queue.write_buffer(&att, 0, &vec![0u8; count * heads * dim * 4]);
        run(1, [true; 3]);
        let got = words(&gpu, &att, count * heads * dim);
        let differ = got.iter().zip(&want[f.half as usize]).filter(|(a, b)| a != b).count();
        let (best, median) = run(rounds, [true; 3]);
        let [a, b, c] = [[true, false, false], [false, true, false], [false, false, true]].map(|parts| run(rounds, parts).1 * 1e3);
        println!("  {name:<18} {:.3} ms best, {:.3} median; {:.3} us a position; its parts alone {a:.3}, {b:.3}, {c:.3}; {differ} of {} words differ", best * 1e3, median * 1e3, median * 1e6 / count as f64, got.len());
    }
}
