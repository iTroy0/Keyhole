//! The routed experts in VRAM (`experts_*`), a long batch's experts by pairs (`many_act`,
//! `many_sum`), and the shared expert's activation (`swiglu`).

use super::*;

/// Each position's `Routed` from a storage array, for kernels::gate_up_iq4nl and down_iq4nl:
/// their one-token source made to take the position from the workgroup's `which` dimension,
/// so that every (position, expert) is computed by their operations in their order. Routed's
/// fields are read from the array where they are used: copied whole into a private variable,
/// which the kernels index at run time, they cost the two kernels some 40% of their time and
/// the next layer's products as much again, 3 ms of a step (results/writing.md).
fn per_position(source: String, which: &str) -> String {
    let main = "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {";
    let source = swap(&source, "@group(0) @binding(0) var<uniform> p: Routed;", "@group(0) @binding(0) var<storage, read> routeds: array<Routed>; // [position]\nvar<private> at: u32; // the position");
    let source = swap(&source, main, &format!("{main}\n    at = group.{which};"));
    source.replace("p.n", "routeds[at].n").replace("p.slot[", "routeds[at].slot[").replace("p.weight[", "routeds[at].weight[")
}

/// act[position][j] = silu(gate_j x) * (up_j x) for each position's experts in VRAM, act
/// [position][12][FF]: kernels::gate_up_iq4nl's sums (a workgroup per NL_ROWS rows and expert,
/// 32 threads on the gate's rows and 32 on the up's, each on every 32nd word, then the halving)
/// for each position, its operations in its order, with each thread asking the memory for
/// EXPERT_AHEAD steps of its walk before it uses the first (`gate_up`), its levels from a table
/// in workgroup memory (`levels_shared`). Dispatch (FF / kernels::NL_ROWS, used, count).
pub fn experts_in() -> String {
    products::levels_shared(&experts_in_plain())
}

/// Whether a step's and a short run's VRAM experts' gate and up take their workgroups with the
/// run's positions next to each other (`together`, kquant_kernels::experts_in_together): the
/// grid (used, count, FF / rows) where it was (FF / rows, used, count), so that the card starts a
/// block of rows' workgroups of every position and pick at about the same time, and positions
/// that picked one expert ask for its rows together. Each workgroup computes what it computed, so
/// the bits are the same. On UD-IQ4_XS's experts and real routing (`kbench kqruns`, each run's
/// experts read cold), a layer's gate and up took 50.7 us a run of four positions for 62.2, 41.3 a
/// run of three for 51.3, 34.4 a run of two for 39.5, a step's the same. KEYHOLE_TOGETHER=0: the
/// grid as before (to compare).
pub fn positions_together() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_TOGETHER").is_none_or(|v| v != "0"))
}

/// `experts_in`, `experts_in_plain` or `experts_in_q8` (`source`) with its workgroups named as
/// `positions_together` dispatches them: (pick, position, rows) where they were (rows, pick,
/// position). Dispatch (used, count, FF / kernels::NL_ROWS).
pub fn together(source: String) -> String {
    swap(&source, "    let at = group.z;\n    let first = group.x * R;\n    let j = group.y;\n", "    let at = group.y;\n    let first = group.z * R;\n    let j = group.x;\n")
}

/// `experts_in` (or with `eight` `experts_in_q8`) by expert, for a short piece (qwen4/batch.rs
/// `by_expert`): a workgroup per (R rows, column of up to SHORT_PAIRS pairs of one expert). Each
/// thread asks for a word of the expert's rows and its scale once for the column's pairs, and adds
/// it into each pair's sum by the step's own `level` in the step's order (its words k, k + 32, ...),
/// then each pair's 32 sums are halved as the step halves them and its activation written where the
/// step writes it: a pair's bits are the step's (the test `experts_in_by_expert_gives_a_steps_
/// activations`). `columns[c]`: the expert's slot, the column's first pair, its pairs, 0;
/// `xrow[pair]`: 16 times its position and its place among the position's VRAM experts (Routed's
/// order). Dispatch (FF / NL_ROWS, columns, 1). Down and the weighted sum stay `experts_out`'s, by
/// position: its threads share out the words of all of a position's experts in one sum.
pub fn experts_in_by_expert(eight: bool) -> String {
    let (rows, pairs, ahead) = (kernels::NL_ROWS, SHORT_PAIRS, EXPERT_AHEAD);
    let ([ask, ask_row], level, words, bytes) = if eight { (Q8_ASK, Q8_LEVEL, 8, 34) } else { (IQ4_ASK, IQ4_LEVEL, 4, 18) };
    // A step's asks with each pair's input read at its own position (`xb[t]`), and its adds for
    // each row and pair, in the step's order of steps.
    let steps = |n: usize| {
        let (mut asked, mut added) = (String::new(), String::new());
        for a in 0..n {
            let one = ask.replace('#', &a.to_string());
            let (head, tail) = one.split_at(one.find('\n').expect("k's line") + 1);
            asked += head;
            for t in 0..pairs {
                let tail = tail.replace("xb +", &format!("xb[{t}u] +")).replace(&format!("x{a}"), &format!("x{a}_{t}")).replace(&format!("y{a}"), &format!("y{a}_{t}")).replace(&format!("o{a}"), &format!("o{a}_{t}"));
                asked += &tail;
            }
            for r in 0..rows {
                asked += &ask_row.replace('#', &a.to_string()).replace('%', &r.to_string());
                for t in 0..pairs {
                    added += &format!("        acc[{}] = level(acc[{}], unpack2x16float(s{a}_{r})[b{a}_{r} % 2u], q{a}_{r}, x{a}_{t}, y{a}_{t});\n", r * pairs + t, r * pairs + t);
                }
            }
        }
        asked + &added
    };
    let source = GATE_UP_PAIRS.replace("WALK", &steps(ahead)).replace("ONE", &steps(1)).replace("AFTERu", &format!("{}u", 32 * (ahead - 1))).replace("STRIDEu", &format!("{}u", 32 * ahead));
    let source = source.replace("BYTESu", &format!("{bytes}u")).replace("WORDSu", &format!("{words}u"));
    let head = format!("const R = {rows}u;\nconst T = {pairs}u;\n");
    match eight {
        true => [&head, level, &source].concat(),
        false => products::levels_shared(&[&head, products::NL, level, &source].concat()),
    }
}

/// Pairs a column of `experts_in_by_expert` takes.
pub const SHORT_PAIRS: usize = 4;

const GATE_UP_PAIRS: &str = r#"
override COLS: u32;          // the model's width: inputs of gate and up
override FF: u32;            // outputs of gate and up

@group(0) @binding(0) var<storage, read> columns: array<vec4<u32>>; // [column]: its expert's slot, its first pair, its pairs, 0
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> xin: array<vec4<f32>>;     // [position][COLS / 4]
@group(0) @binding(3) var<storage, read_write> act: array<f32>;     // [position][12][FF]
@group(0) @binding(4) var<storage, read> xrow: array<u32>;          // [pair]: 16 position + its place among the position's VRAM experts

// Words of one packed matrix (FF x COLS weights, BYTES bytes for 32).
fn matrix() -> u32 { return FF * (COLS / 32u) * BYTESu / 4u; }

var<workgroup> parts: array<f32, 64u * R * T>; // [row * T + pair][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = group.x * R;
    let column = columns[group.y];
    let n = column.z;
    let blocks = COLS / 32u;
    let words = blocks * WORDSu; // of a row
    let m = column.x * 3u * matrix() + (lane / 32u) * matrix();
    let scales = m + FF * words;
    var xb: array<u32, T>;
    for (var t = 0u; t < T; t++) {
        xb[t] = xrow[column.y + min(t, n - 1u)] / 16u * (COLS / 4u);
    }
    var acc: array<f32, R * T>;
    var k = lane % 32u;
    for (; k + AFTERu < words; k += STRIDEu) {
WALK    }
    for (; k < words; k += 32u) {
ONE    }
    for (var s = 0u; s < R * T; s++) {
        parts[s * 64u + lane] = acc[s];
    }
    for (var half = 16u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane % 32u < half) {
            for (var s = 0u; s < R * T; s++) {
                parts[s * 64u + lane] += parts[s * 64u + lane + half];
            }
        }
    }
    workgroupBarrier();
    if (lane < R * T && lane % T < n) {
        let code = xrow[column.y + lane % T];
        let gate = parts[lane * 64u];
        act[((code / 16u) * 12u + code % 16u) * FF + first + lane / T] = gate / (1.0 + exp(-gate)) * parts[lane * 64u + 32u];
    }
}
"#;

/// `experts_in` with its levels in a constant array (NL), as it was before `levels_shared`.
pub fn experts_in_plain() -> String {
    gate_up(false, EXPERT_AHEAD, kernels::NL_ROWS)
}

/// `experts_in` for the Q8_0 experts of the model's 8-bit file (kernels::gate_up_q8's sums).
pub fn experts_in_q8() -> String {
    gate_up(true, EXPERT_AHEAD, kernels::NL_ROWS)
}

/// Steps of a thread's walk that the VRAM experts' gate and up ask for before they use any. A
/// thread of kernels::gate_up_iq4nl waits for each word before it asks for the next, and a
/// layer's few experts give the card too few threads to hide that behind: at Qwen4-35B-A3B's
/// shapes (rows of 2,048, 8 steps a thread) the kernel read 195 GB/s in a step. Asking for all 8
/// took kbench's shared and VRAM experts from 2.65 to 2.27 ms a step and from 3.6 to 2.65 for a
/// run of 2; asking for 2 or 4 at a time was slower than the walk as it was (3.10 and 2.88 ms a
/// step), and 4 rows a workgroup slower than 2 (results/archive/writing-history.md, "Qwen4-35B-A3B's shapes").
const EXPERT_AHEAD: usize = 8;

/// One step of the walk for a thread: what it asks the memory for (`#` the step among those asked
/// for together, `%` the row of the workgroup's), then what it adds to the row's sum. The words
/// and the operations are kernels::IQ4NL's and Q8_EXPERT's `word`, in their order.
const IQ4_ASK: [&str; 2] = [
    "        let k# = k + #u * 32u;\n        let o# = xb + (k# / 4u) * 8u + k# % 4u;\n        let x# = xin[o#];\n        let y# = xin[o# + 4u];\n",
    "        let b#_% = (first + %u) * blocks + k# / 4u;\n        let s#_% = w[scales + b#_% / 2u];\n        let q#_% = w[m + (first + %u) * words + k#];\n",
];
const Q8_ASK: [&str; 2] = [
    "        let k# = k + #u * 32u;\n        let x# = xin[xb + k#];\n        let y# = x#;\n",
    "        let b#_% = (first + %u) * blocks + k# / 8u;\n        let s#_% = w[scales + b#_% / 2u];\n        let q#_% = w[m + (first + %u) * words + k#];\n",
];
const STEP_ADD: &str = "        acc[%] = level(acc[%], unpack2x16float(s#_%)[b#_% % 2u], q#_%, x#, y#);\n";

/// A row's sum and a word's four (Q8_0) or eight (IQ4_NL) weights of the row times x, as
/// kernels::IQ4NL's and Q8_EXPERT's `word` and `acc[t] += word(...)` compute it: the driver
/// fuses that add with the scale's multiply. Written so, the add is one in any walk; left to
/// the compiler, a walk that asks 8 steps ahead was not fused alike, and 14,322 of 49,152 words
/// of the IQ4_NL gate and up at 2,048 by 512 came out otherwise (`kbench rewrites experts`, with
/// KBENCH_STEPS the forms tried: this one alone gives the kernel's bits as it was).
const IQ4_LEVEL: &str = r#"
fn level(acc: f32, d: f32, q: u32, xa: vec4<f32>, xh: vec4<f32>) -> f32 {
    let lo = vec4<f32>(NL[q & 15u], NL[(q >> 8u) & 15u], NL[(q >> 16u) & 15u], NL[(q >> 24u) & 15u]);
    let hi = vec4<f32>(NL[(q >> 4u) & 15u], NL[(q >> 12u) & 15u], NL[(q >> 20u) & 15u], NL[q >> 28u]);
    return fma(d, dot(lo, xa) + dot(hi, xh), acc);
}
"#;
const Q8_LEVEL: &str = r#"
fn level(acc: f32, d: f32, q: u32, xa: vec4<f32>, xh: vec4<f32>) -> f32 {
    let v = vec4<f32>(unpack4xI8(q));
    return fma(d, dot(v, xa), acc);
}
"#;

const GATE_UP: &str = r#"
override COLS: u32;          // the model's width: inputs of gate and up
override FF: u32;            // outputs of gate and up

@group(0) @binding(0) var<storage, read> routeds: array<Routed>;  // [position]
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> xin: array<vec4<f32>>;   // [position][COLS / 4]
@group(0) @binding(3) var<storage, read_write> act: array<f32>;   // [position][12][FF]

// Words of one packed matrix (FF x COLS weights, BYTES bytes for 32).
fn matrix() -> u32 { return FF * (COLS / 32u) * BYTESu / 4u; }

var<workgroup> parts: array<f32, 64u * R>; // [row][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.z;
    let first = group.x * R;
    let j = group.y;
    if (j >= routeds[at].n) {
        return;
    }
    let blocks = COLS / 32u;
    let words = blocks * WORDSu; // of a row
    let m = routeds[at].slot[j / 4u][j % 4u] * 3u * matrix() + (lane / 32u) * matrix();
    let scales = m + FF * words;
    let xb = at * (COLS / 4u);
    var acc: array<f32, R>;
    var k = lane % 32u;
    for (; k + AFTERu < words; k += STRIDEu) {
WALK    }
    for (; k < words; k += 32u) {
ONE    }
    for (var t = 0u; t < R; t++) {
        parts[t * 64u + lane] = acc[t];
    }
    for (var half = 16u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane % 32u < half) {
            for (var t = 0u; t < R; t++) {
                parts[t * 64u + lane] += parts[t * 64u + lane + half];
            }
        }
    }
    workgroupBarrier();
    if (lane < R) {
        let gate = parts[lane * 64u];
        act[(at * 12u + j) * FF + first + lane] = gate / (1.0 + exp(-gate)) * parts[lane * 64u + 32u];
    }
}
"#;

/// GATE_UP for the IQ4_NL or (`q8`) Q8_0 experts, `ahead` steps asked for at a time, `rows`
/// rows a workgroup (dispatch FF / rows of them for an expert).
pub fn gate_up(q8: bool, ahead: usize, rows: usize) -> String {
    let ([ask, ask_row], level, words, bytes) = if q8 { (Q8_ASK, Q8_LEVEL, 8, 34) } else { (IQ4_ASK, IQ4_LEVEL, 4, 18) };
    let steps = |n: usize| {
        let mut asked = String::new();
        let mut added = String::new();
        for a in 0..n {
            asked += &ask.replace('#', &a.to_string());
            for t in 0..rows {
                asked += &ask_row.replace('#', &a.to_string()).replace('%', &t.to_string());
                added += &STEP_ADD.replace("% 2u", "MOD2").replace('#', &a.to_string()).replace('%', &t.to_string()).replace("MOD2", "% 2u");
            }
        }
        asked + &added
    };
    let source = GATE_UP.replace("WALK", &steps(ahead)).replace("ONE", &steps(1)).replace("AFTERu", &format!("{}u", 32 * (ahead - 1))).replace("STRIDEu", &format!("{}u", 32 * ahead));
    let source = source.replace("BYTESu", &format!("{bytes}u")).replace("WORDSu", &format!("{words}u"));
    let nl = if q8 { "" } else { products::NL };
    [kernels::ROUTED, &format!("const R = {rows}u;\n"), nl, level, &source].concat()
}

/// mix[position] = the weighted sum of each position's experts in VRAM: kernels::down_iq4nl with
/// act and mix per position, its levels from a table in workgroup memory (`levels_shared`).
/// Dispatch (COLS / kernels::NL_ROWS, count).
pub fn experts_out() -> String {
    products::levels_shared(&experts_out_plain())
}

/// `experts_out` with its levels in kernels::IQ4NL's constant array, as it was before
/// `levels_shared` (kbench compares the two).
pub fn experts_out_plain() -> String {
    experts_out_of(kernels::down_iq4nl())
}

/// `experts_out` for the Q8_0 experts of the model's 8-bit file (kernels::down_q8).
pub fn experts_out_q8() -> String {
    experts_out_of(kernels::down_q8())
}

fn experts_out_of(one: String) -> String {
    let source = per_position(one, "y");
    let source = swap(&source, "j * (FF / 4u))", "(at * 12u + j) * (FF / 4u))");
    swap(&source, "mix[first + lane]", "mix[at * COLS + first + lane]")
}

/// A long batch's experts, each read once for all the positions that picked it: the IQ4_NL
/// product, where a column of workgroups is not TB positions of the run but up to TB (position,
/// pick) pairs of one expert. `columns[c]`: the first word of that expert in `w`, the column's
/// first pair, how many pairs it has. `xrow[pair]`: the row of x the pair takes. PART is which
/// of the expert's three matrices, of MATRIX words each. y is [pair][ROWS]. A pair gets the
/// product's operations in the product's order, whatever the others in its column. (A thread
/// taking 8 whole rows, with no sums across threads, took 6.3 µs a pair of Flash-Next's: as good
/// for down, far worse for gate and up, whose 8 positions of x are 80 KB to every thread.) A
/// workgroup takes MANY_ROWS rows of up to TB pairs; the workgroups go in blocks of 64 tiles of
/// rows by 16 columns, and the halving is spread over the threads (`blocked`, `spread`): the same
/// sums. kbench qmany, a piece of 1,024 positions of Qwen4-35B-A3B among 136 experts (8,192 pairs):
/// 13.3 ms with 8 rows, in the grid's order, the halving by 32 to 1 threads (down 8.3, its rows a
/// word a thread); 8.9 in blocks and spread; 5.6 with 4 rows so (gate and up 1.54 each, down 2.24):
/// half the workgroup memory, twice the workgroups a compute unit holds. Flash-Next's code prompt
/// took 17.1 ms a layer for 22.3 on the GPU's clock in blocks and spread (results/writing.md,
/// the seventh pass). Dispatch (columns, many_tiles(ROWS, PERIOD), 1).
pub fn experts_many() -> String {
    blocked(spread(experts_many_of(MANY_ROWS, TB, false)), 64, 16)
}

/// `experts_many` for the Q8_0 experts of the model's 8-bit file: the Q8_0 product so.
pub fn experts_many_q8() -> String {
    blocked(spread(experts_many_of(MANY_ROWS, TB, true)), 64, 16)
}

/// Rows a workgroup of `experts_many` takes.
pub const MANY_ROWS: usize = 4;

/// `experts_many`'s workgroups for all of `rows` rows: MANY_ROWS rows of each class, as `tiles`.
pub fn many_tiles(rows: usize, period: usize) -> usize {
    period * rows.div_ceil(period).div_ceil(MANY_ROWS)
}

/// `experts_many` (or with `eight` `experts_many_q8`) with `rows` rows and up to `pairs` pairs a
/// workgroup: a column is then up to `pairs` pairs, and an expert's rows `tiles` counts with
/// `rows` a tile. Every pair's output has the same operations in the same order whatever the two.
pub fn experts_many_of(rows: usize, pairs: usize, eight: bool) -> String {
    match eight {
        false => by_expert(iq4(rows, pairs), ["w[ROWS * words + b / 2u]", "w[r * words + k]"]),
        true => by_expert(q8(rows, pairs), ["w[ROWS * BLOCKS * 8u + b / 2u]", "w[r * BLOCKS * 8u + k]"]),
    }
}

/// A batch's product as `experts_many`'s: its reads of the scales and of the codes (`reads`)
/// made from the expert's matrix at word m.
fn by_expert(product: String, reads: [&str; 2]) -> String {
    let tables = "override PART: u32;\noverride MATRIX: u32;\n@group(0) @binding(0) var<storage, read> columns: array<vec4<u32>>;\n@group(0) @binding(4) var<storage, read> xrow: array<u32>;";
    let source = swap(&product, "@group(0) @binding(0) var<uniform> pp: Pos;", tables);
    let source = swap(&source, "    let first = group.x * T;", "    let column = columns[group.x];\n    let m = column.x + PART * MATRIX;\n    let first = column.y;");
    let source = swap(&source, "xb[t] = min(first + t, pp.count - 1u) * BLOCKS * 8u;", "xb[t] = xrow[first + min(t, column.z - 1u)] * BLOCKS * 8u;");
    let source = swap(&source, "if (r < ROWS && t < pp.count) {", "if (r < ROWS && lane % T < column.z) {");
    reads.iter().fold(source, |source, read| swap(&source, read, &read.replacen("w[", "w[m + ", 1)))
}

/// act = silu(gate) ⊙ up for every pair of a long batch's experts, in the gates' place.
/// Dispatch (FF / 64, pairs).
const MANY_ACT: &str = r#"
override FF: u32;

@group(0) @binding(0) var<storage, read_write> gate: array<f32>;   // [pair][FF]: the gates, then the activations
@group(0) @binding(1) var<storage, read> up: array<f32>;           // [pair][FF]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.y * FF + id.x;
    let g = gate[i];
    gate[i] = g / (1.0 + exp(-g)) * up[i];
}
"#;

pub fn many_act() -> String {
    MANY_ACT.to_string()
}

/// Adds to each position's sum of experts those of its picks that are among the pairs just
/// computed, in the order of its picks: mix[t] += weight · out[pair]. `take[t][j]`: the pair
/// of the position's pick j, or NONE. Dispatch (D / 64, count).
const MANY_SUM: &str = r#"
override D: u32;
override USED: u32;
const NONE = 0xffffffffu;

@group(0) @binding(0) var<storage, read> take: array<u32>;         // [position][USED]
@group(0) @binding(1) var<storage, read> picked: array<u32>;       // [position][3 USED], PICK's: the weights from USED on
@group(0) @binding(2) var<storage, read> out: array<f32>;          // [pair][D]
@group(0) @binding(3) var<storage, read_write> mix: array<f32>;    // [position][D]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.y;
    var sum = mix[t * D + id.x];
    for (var j = 0u; j < USED; j++) {
        let pair = take[t * USED + j];
        if (pair != NONE) {
            sum = fma(bitcast<f32>(picked[(3u * t + 1u) * USED + j]), out[pair * D + id.x], sum);
        }
    }
    mix[t * D + id.x] = sum;
}
"#;

pub fn many_sum() -> String {
    MANY_SUM.to_string()
}

/// The shared expert's activation (section 9): act = silu(gate) ⊙ up, from [gate N, up N].
/// Dispatch (ceil(N / 64), count).
const SWIGLU: &str = r#"
override N: u32;

@group(0) @binding(0) var<storage, read> gu: array<f32>;        // [position][2 N]
@group(0) @binding(1) var<storage, read_write> act: array<f32>; // [position][N]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let t = id.y;
    if (i < N) {
        let g = gu[t * 2u * N + i];
        act[t * N + i] = g / (1.0 + exp(-g)) * gu[t * 2u * N + N + i];
    }
}
"#;

pub fn swiglu() -> String {
    SWIGLU.to_string()
}
