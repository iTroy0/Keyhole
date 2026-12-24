//! A long piece's products over Q4_0, the drafting head's (qwen4/draft.rs `catch_up`), a thread a row: PRODUCT's sums bit
//! for bit in a form whose inputs the whole subgroup shares.
//!
//! PRODUCT's thread takes every 64th word of a row, so that each thread of a subgroup reads another part of a position's
//! input. Here a thread takes a whole row, and all threads of a subgroup are at the same word of their rows at once: an
//! input is read once for the subgroup, into scalar registers, where a fused multiply-add takes it in half the time
//! (kquant_many.rs, `kbench fma`).
//!
//! **The same bits.** A row's sum in PRODUCT is 64 sums (as many as the row has words of codes, where it has fewer), sum l
//! of the words l + start, l + start + 64, ... of the row, around its end, each word's eight weights by DOT4 from zero and
//! then times the block's scale onto the sum; and then the sums by halves, l and l + 32, then 16, 8, 4, 2 and 1 on. `start`
//! is the row's own, 64 words further on than the row before's: rows PERIOD apart start at the same word. So a tile is 64
//! rows PERIOD apart, a thread each. The sums are made by `parts` subgroups: part k makes the sums l of l % parts = k, in the
//! order of the halving among them, and adds each as it is made to the one that waits at its level; the halvings between
//! parts go through workgroup memory at the end. Two halves are added by a fused multiply-add with a one the compiler
//! cannot know: the same number, and the additions stay in the order written.

use super::*;

/// A shape: positions a workgroup takes, each thread all of them, and the parts of a row's sums, a subgroup each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LongQ4 {
    pub positions: usize,
    pub parts: usize,
    /// A column of positions takes so many tiles of rows one after another before the next column, and all columns those
    /// before the next tiles (0: a tile takes all the columns).
    pub block: usize,
    /// The codes and scales go through workgroup memory a quarter of the rows at a time (`staged`): 1, or 2 with each quarter
    /// asked for before the one before it is used.
    pub staged: u8,
}

/// Threads a part: a row each.
const TILE: usize = 64;

impl std::str::FromStr for LongQ4 {
    type Err = String;
    /// "16w8": positions and parts; "s" or "a" behind it: `staged`; "c32": `block`.
    fn from_str(s: &str) -> Result<LongQ4, String> {
        let bad = || format!("{s}: a shape is POSITIONSwPARTS, with s or a (staged) and cTILES behind it");
        let (sizes, block) = match s.split_once('c') {
            Some((sizes, block)) => (sizes, block.parse().ok().filter(|&n| n > 0).ok_or_else(bad)?),
            None => (s, 0),
        };
        let (sizes, staged) = match sizes.strip_suffix('a') {
            Some(s) => (s, 2),
            None => sizes.strip_suffix('s').map_or((sizes, 0), |s| (s, 1)),
        };
        let (positions, parts) = sizes.split_once('w').ok_or_else(bad)?;
        let shape = LongQ4 { positions: positions.parse().map_err(|_| bad())?, parts: parts.parse().map_err(|_| bad())?, block, staged };
        ((1..=64).contains(&shape.positions) && [2, 4, 8, 16].contains(&shape.parts)).then_some(shape).ok_or_else(bad)
    }
}

impl std::fmt::Display for LongQ4 {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}w{}{}", self.positions, self.parts, ["", "s", "a"][self.staged as usize])?;
        if self.block > 0 { write!(f, "c{}", self.block) } else { Ok(()) }
    }
}

impl LongQ4 {
    /// Positions whose parts' sums go through workgroup memory at a time: as many as fit in 16 KB, and six at most (their
    /// loads go out together, and a register each past the walk's own would leave a compute unit one workgroup).
    fn round(&self) -> usize {
        ((16 << 10) / ((self.parts - 1) * TILE * 4)).clamp(1, self.positions.min(6))
    }

    /// The engine's shape for rows of `cols` weights, where it has one (`wanted`): of 2,048 and of 256, a head's input matrix, its
    /// attention's q, k and v and its mixers' up product at Qwen4-35B-A3B's sizes.
    pub fn of(cols: usize) -> Option<LongQ4> {
        match cols {
            2048 => Some(LongQ4 { positions: 15, parts: 8, block: 32, staged: 1 }),
            256 => Some(LongQ4 { positions: 16, parts: 8, block: 128, staged: 0 }),
            _ => None,
        }
    }

    /// Workgroups for a matrix of `rows` rows whose walks start alike every `period`: the positions a column takes, y and z.
    pub fn grid(&self, rows: usize, period: usize) -> [u32; 3] {
        let tiles = period * (rows / period).div_ceil(TILE);
        [self.positions as u32, tiles.min(256) as u32, tiles.div_ceil(256) as u32]
    }
}

/// Whether a card of `vendor` and PCI `device` takes these kernels for a drafting head in Q4_0: AMD's of 1,536 registers a SIMD
/// (crate::kquant_shared::roomy). KEYHOLE_HEAD_LONG=0: none, =1: any card.
pub fn long_q4_wanted(vendor: u32, device: u32) -> bool {
    match std::env::var("KEYHOLE_HEAD_LONG").ok().as_deref() {
        Some(v) => v != "0",
        None => crate::kquant_shared::roomy(vendor, device),
    }
}

/// The product of rows of `cols` weights in Q4_0 for a run of `s.positions` positions or more: PRODUCT's bindings, constants
/// (ROWS a multiple of PERIOD) and bits. The run's last column of positions ends at its last position: it computes some of
/// the column before it again, the same numbers. Dispatch `LongQ4::grid`.
pub fn long_q4(cols: usize, s: LongQ4) -> String {
    let words = cols / 8; // of codes, in a row
    let sums = words.min(64);
    let terms = words / sums; // words a sum
    assert!(cols % 32 == 0 && words.is_power_of_two() && sums % s.parts == 0, "rows of {cols} weights in {} parts", s.parts);
    let (parts, own) = (s.parts, sums / s.parts);
    let levels = own.trailing_zeros() as usize;
    let each = |line: &dyn Fn(usize) -> String| -> String { (0..s.positions).map(line).collect() };
    let mut b = match s.staged {
        0 => format!("var<workgroup> held: array<f32, {}>; // [part, from the second][position of the round][row]\n\n", (parts - 1) * s.round() * TILE),
        _ => {
            assert!(parts == 8 && terms == 4, "staged in {parts} parts, rows of {cols} weights");
            // [block's eighth of the row][word of its two blocks][row] codes, then [eighth][block][row] scales; and at the end
            // the parts' sums.
            format!("var<workgroup> held: array<u32, {}>;\n\n", (8 * 8 + 8 * 2) * TILE)
        }
    };
    b += &format!("@compute @workgroup_size({})\n", parts * TILE);
    b += "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {\n";
    b += &format!("    let tiles = PERIOD * ((ROWS / PERIOD + {}u) / {TILE}u);\n    let l = group.x + groups.x * (group.y + 256u * group.z);\n    if (l >= groups.x * tiles) {{\n        return;\n    }}\n", TILE - 1);
    b += &match s.block {
        0 => "    let tile = l / groups.x;\n    let column = l % groups.x;\n".to_string(),
        n => format!("    let before = l / ({n}u * groups.x) * {n}u; // the tiles of the blocks before\n    let high = min({n}u, tiles - before);\n    let here = l - before * groups.x;\n    let tile = before + here % high;\n    let column = here / high;\n"),
    };
    // A row past its class's last is computed again as that one, and written there again.
    b += &format!("    let part = lane / {TILE}u;\n    let rl = lane % {TILE}u;\n    let class0 = tile % PERIOD;\n    let row = class0 + PERIOD * min(tile / PERIOD * {TILE}u + rl, ROWS / PERIOD - 1u);\n");
    b += &format!("    let first = min(column * {p}u, pp.count - {p}u);\n    let xbase = first * {}u;\n", cols / 4, p = s.positions);
    b += "    let zero = pp.count >> 24u; // 0\n    let none = bitcast<f32>(zero);\n    let one = bitcast<f32>(zero | 0x3f800000u);\n";
    if s.staged == 0 {
        b += &format!("    let codes = row * {words}u;\n    let scales = ROWS * {words}u + row * {}u;\n", cols / 64);
    }
    b += &each(&|t| format!("    var p{t} = none;\n"));
    (0..levels).for_each(|level| b += &each(&|t| format!("    var a{level}_{t} = none;\n")));
    // Each part's threads in turn: k is then the same in all of a subgroup's threads, which the compiler knows, so that it
    // reads an input once for the subgroup. The test goes through the zero it cannot know, so that it does not take part
    // (a thread's own) for k where the test holds.
    let turns = format!("    for (var k = 0u; k < {parts}u; k++) {{\n    if ((part ^ k) == zero) {{\n");
    if s.staged > 0 {
        b += &staged(s, cols, &turns, &each, &waits(s.positions, 0, levels));
    }
    let looped = b.len();
    b += &format!("{turns}    for (var i = 0u; i < {own}u; i++) {{\n");
    b += &match levels {
        0 => "        let s = k;\n".to_string(),
        _ => format!("        let s = k + {parts}u * (reverseBits(i) >> {}u);\n", 32 - levels),
    };
    b += &each(&|t| format!("        p{t} = none;\n"));
    for n in 0..terms {
        b += &format!("        {{\n            let word = s + 64u * ((class0 + {n}u) % {terms}u);\n            let block = word / 4u;\n");
        b += "            let q = bitcast<i32>(w[codes + word] ^ 0x88888888u);\n            let d = unpack2x16float(w[scales + block / 2u])[block % 2u];\n";
        b += WEIGHTS;
        b += "            let at = xbase + block * 8u + word % 4u;\n";
        b += &each(&|t| format!("            p{t} = fma(d, dot4(hi, x[at + {}u], dot4(lo, x[at + {}u], 0.0)), p{t});\n", t * cols / 4 + 4, t * cols / 4));
        b += "        }\n";
    }
    b += &waits(s.positions, 0, levels);
    b += "    }\n    }\n    }\n";
    if s.staged > 0 {
        b.truncate(looped); // written above
        b += "    workgroupBarrier(); // the last quarter has been read\n";
    }
    let (into, from_held) = if s.staged > 0 { ("bitcast<u32>", "bitcast<f32>") } else { ("", "") };
    // The parts' sums: each part's but the first's into workgroup memory, then the first part's threads add each of theirs
    // to the others' (k and k + parts / 2 first, as the halvings go on), a round of positions at a time.
    for from in (0..s.positions).step_by(s.round()) {
        let these = from..(from + s.round()).min(s.positions);
        if from > 0 {
            b += "    workgroupBarrier(); // the round before has been read\n";
        }
        let slot = |t: usize| t - from;
        let stores: String = these.clone().map(|t| format!("        held[((part - 1u) * {}u + {}u) * {TILE}u + rl] = {into}(p{t});\n", s.round(), slot(t))).collect();
        b += &format!("    if (part != 0u) {{\n{stores}    }}\n    workgroupBarrier();\n    if (part == 0u) {{\n");
        for t in these {
            b += &format!("        {{\n            var s0 = p{t};\n");
            (1..parts).for_each(|k| b += &format!("            var s{k} = {from_held}(held[{}u + rl]);\n", ((k - 1) * s.round() + slot(t)) * TILE));
            let mut half = parts / 2;
            while half > 0 {
                (0..half).for_each(|k| b += &format!("            s{k} = fma(s{k}, one, s{});\n", k + half));
                half /= 2;
            }
            b += &format!("            y[(first + {t}u) * ROWS + row] = s0;\n        }}\n");
        }
        b += "    }\n";
    }
    b += "}\n";
    let head = if s.staged > 0 { HEAD.replace("w: array<u32>", "w: array<vec4<u32>>") } else { HEAD.to_string() };
    // Workgroup memory is written before it is read, so it is not to be zeroed first.
    [crate::kquant_reads::UNCLEARED, POS, DOT4, &head, &b].concat()
}

/// The word's eight weights, each its code less 8: with the code's highest bit turned the four bits of a signed number, so
/// that a weight takes two operations, where a byte's conversion and the subtraction took three.
const WEIGHTS: &str = r#"            let lo = vec4<f32>(f32(extractBits(q, 0u, 4u)), f32(extractBits(q, 8u, 4u)), f32(extractBits(q, 16u, 4u)), f32(extractBits(q, 24u, 4u)));
            let hi = vec4<f32>(f32(extractBits(q, 4u, 4u)), f32(extractBits(q, 12u, 4u)), f32(extractBits(q, 20u, 4u)), f32(q >> 28u));
"#;

const HEAD: &str = "override ROWS: u32;\noverride BLOCKS: u32;        // blocks of 32 weights in a row\noverride PERIOD: u32 = 1u;   // rows whose walks start at the same word are this many apart\n\n@group(0) @binding(0) var<uniform> pp: Pos;\n@group(0) @binding(1) var<storage, read> w: array<u32>;\n@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;   // [position][BLOCKS * 8]\n@group(0) @binding(3) var<storage, read_write> y: array<f32>;   // [position][ROWS]\n\n";

/// The walk over rows of 2,048 weights with their codes and scales through workgroup memory. A tile's codes are 64 KB, twice
/// the first cache, and a part's words lie all over its rows: read as they are used, each line came four times and more. The
/// sums in pairs l and l + 32, as the halving takes them, ask for four quarters of the row's blocks one after another: blocks
/// 2 j and 2 j + 1 of each eight. Part h reads those of the row's h-th eight, 32 bytes a thread, for all the parts.
fn staged(s: LongQ4, cols: usize, turns: &str, each: &dyn Fn(&dyn Fn(usize) -> String) -> String, waits: &str) -> String {
    let ask = |g: &str| format!("w[row * 64u + part * 8u + 2u * (reverseBits({g}) >> 30u)]");
    let ask1 = |g: &str| format!("w[row * 64u + part * 8u + 2u * (reverseBits({g}) >> 30u) + 1u]");
    let mut b = String::new();
    if s.staged == 2 {
        b += &format!("    var c0 = {};\n    var c1 = {};\n", ask("0u"), ask1("0u"));
    }
    b += "    for (var g = 0u; g < 4u; g++) {\n        let j = reverseBits(g) >> 30u;\n";
    if s.staged == 1 {
        b += &format!("        let c0 = {};\n        let c1 = {};\n        let two = unpack2x16float(w[ROWS * 64u + row * 8u + part][j]);\n", ask("g"), ask1("g"));
    }
    b += "        workgroupBarrier(); // the quarter before has been read\n";
    (0..8).for_each(|e| b += &format!("        held[(part * 8u + {e}u) * {TILE}u + rl] = c{}[{}u];\n", e / 4, e % 4));
    if s.staged == 2 {
        b += "        let two = unpack2x16float(w[ROWS * 64u + row * 8u + part][j]);\n";
    }
    b += &format!("        held[(64u + part * 2u) * {TILE}u + rl] = bitcast<u32>(two.x);\n        held[(65u + part * 2u) * {TILE}u + rl] = bitcast<u32>(two.y);\n        workgroupBarrier();\n");
    if s.staged == 2 {
        b += &format!("        c0 = {};\n        c1 = {};\n", ask("min(g + 1u, 3u)"), ask1("min(g + 1u, 3u)"));
    }
    b += turns;
    b += "        for (var high = 0u; high < 2u; high++) {\n        let i = 2u * g + high;\n";
    b += &each(&|t| format!("        p{t} = none;\n"));
    for n in 0..4 {
        b += &format!("        {{\n            let eighth = high + 2u * ((class0 + {n}u) % 4u);\n");
        b += &format!("            let q = bitcast<i32>(held[(eighth * 8u + k) * {TILE}u + rl] ^ 0x88888888u);\n            let d = bitcast<f32>(held[(64u + eighth * 2u + k / 4u) * {TILE}u + rl]);\n");
        b += WEIGHTS;
        b += "            let at = xbase + (eighth * 8u + 2u * j + k / 4u) * 8u + k % 4u;\n";
        b += &each(&|t| format!("            p{t} = fma(d, dot4(hi, x[at + {}u], dot4(lo, x[at + {}u], 0.0)), p{t});\n", t * cols / 4 + 4, t * cols / 4));
        b += "        }\n";
    }
    b + waits + "        }\n    }\n    }\n    }\n"
}

/// What a thread does with each position's sum once it is whole (its `i`th in the halving's order): with an even number it
/// waits at a level, with an odd one it is added to the one that waits there and goes a level up.
fn waits(positions: usize, level: usize, levels: usize) -> String {
    if level == levels {
        return String::new();
    }
    let pad = "    ".repeat(level + 2);
    let all = |line: &dyn Fn(usize) -> String| -> String { (0..positions).map(|t| format!("{pad}    {}\n", line(t))).collect() };
    let (wait, join) = (all(&|t| format!("a{level}_{t} = p{t};")), all(&|t| format!("p{t} = fma(p{t}, one, a{level}_{t});")));
    format!("{pad}if ((i & {}u) == 0u) {{\n{wait}{pad}}} else {{\n{join}{}{pad}}}\n", 1 << level, waits(positions, level + 1, levels))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Gpu;
    use crate::search::bench::{input, numbers, read_back, Rng};

    /// The shapes read as they are written, and the engine's for the rows it has them for.
    #[test]
    fn the_shapes_as_written() {
        for text in ["16w8", "15w8sc32", "14w8a", "12w16c4"] {
            assert_eq!(text.parse::<LongQ4>().map(|s| s.to_string()), Ok(text.to_string()));
        }
        assert!(["16", "0w8", "16w3", "16w8c", "16w8c0", "x"].iter().all(|bad| bad.parse::<LongQ4>().is_err()));
        assert_eq!([2048, 256, 8192].map(|cols| LongQ4::of(cols).map(|s| s.to_string())), [Some("15w8sc32".to_string()), Some("16w8c128".to_string()), None]);
    }

    /// On the GPU: every word that the batch's kernel writes, in the engine's shapes and two others, for runs that end inside a
    /// column of positions, and for numbers of rows that end inside a tile.
    #[test]
    fn the_words_of_the_batchs_kernel() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        for (cols, rows, shapes) in [(2048usize, 2048usize, ["15w8sc32", "16w8", "14w8a"]), (2048, 300, ["15w8sc32", "16w8c3", "12w16"]), (256, 1000, ["16w8c128", "16w8", "8w4"])] {
            let period = period(cols / 8);
            let mut r = Rng::new((rows + cols) as u64);
            let mut packed: Vec<u8> = (0..rows * cols / 16).flat_map(|_| r.next().to_le_bytes()).collect();
            // Scales of both signs, and a zero in some 1 of 64.
            packed.extend((0..(rows * cols / 32).next_multiple_of(8)).flat_map(|_| {
                let v = r.next() >> 20;
                (if v & 63 == 0 { 0 } else { 0x2000u16 | v as u16 & 0x87ff }).to_le_bytes()
            }));
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
            let old = gpu.kernel(&batch(q4(RB, TB), rows, cols), &constants);
            let w = gpu.weights(&packed);
            for count in [64usize, 100] {
                let pos_of = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&pos_of, 0, &pos(0, count));
                let x = input(&gpu, &numbers(count * cols, 1.0, 7));
                let words = |kernel: &wgpu::ComputePipeline, [t, y, z]: [u32; 3]| {
                    let out = gpu.storage((count * rows * 4) as u64);
                    read_back(&gpu, &[(kernel, &gpu.bind(kernel, &[&pos_of, &w, &x, &out]), ((count as u32).div_ceil(t), y, z))], &out, count * rows)
                };
                let want = words(&old, [TB as u32, 256, tiles(rows, period).div_ceil(256) as u32]);
                assert!(want.iter().filter(|&&v| v != 0).count() > want.len() / 2);
                for shape in shapes {
                    let s: LongQ4 = shape.parse().expect("a shape");
                    let got = words(&gpu.kernel_as(&long_q4(cols, s), &constants, false), s.grid(rows, period));
                    let off = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                    assert_eq!(off, 0, "{rows} x {cols}, {count} positions, {shape}: {off} words of {} are others", want.len());
                }
            }
        }
    }
}
