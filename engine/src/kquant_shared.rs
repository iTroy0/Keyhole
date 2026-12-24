//! A long piece's fixed products in f32 with every weight decoded once for all of a workgroup's positions. In
//! kquant_many's form (`dense`) a thread a row decodes the row's weights for 16 positions, and the next 16 positions'
//! workgroup decodes them again: some two fifths of what such a kernel's vector units do, since an RX 7900 GRE's take a fused
//! multiply-add of an input the whole subgroup shares, a thread's weight and a thread's sum in one cycle for a subgroup of
//! 64, and an integer operation or a conversion in two (`kbench fma`). Here a workgroup is eight subgroups over the same 64
//! rows, a thread a row, each with eight positions of its own. They decode a step's 64 weights together, eight each, into
//! workgroup memory, and then all of them read those. The next step's are decoded before the barrier that ends this one,
//! into the other half of that memory, so that a step has one barrier.
//!
//! What sets the shape is how many threads a compute unit holds at once: the kernel takes 93 registers a thread, and two
//! workgroups fit a compute unit up to 96. Ten positions a subgroup, or two vec4 of an input read together, pass that and
//! the kernel takes twice as long (results/reading.md, "A weight decoded once for 64 positions"). So only the cards with
//! 1,536 registers a SIMD take it unasked (`wanted`), not an RX 7600.
//!
//! The bits are `dense`'s and `dense_q8`'s: a row's sum is 32 sums of whole units (unit j, j + 32, ...) in order from a zero
//! the compiler cannot know, then those by halves, j and j + 16, then 8, 4, 2 and 1 on; a thread makes all 32, in the order in
//! which the halves need the fewest registers. Two halves are added by a fused multiply-add with a one the compiler cannot
//! know: the same number, one operation where the addition and what keeps it in its place are two.

use crate::kquant_kernels as kk;
use crate::kquant_many::Packed;
use crate::mma::Codes;

/// Rows of a tile: a subgroup's threads.
const ROWS: usize = 64;
/// Subgroups of a workgroup, and the positions of each.
const GROUPS: usize = 8;
const POSITIONS: usize = 8;
/// The positions of a workgroup.
pub const COLUMN: usize = GROUPS * POSITIONS;
/// Vec4 of weights a step decodes: two units of 32 weights; and each subgroup's share of them.
const STEP: usize = 16;
const SHARE: usize = STEP / GROUPS;

/// RDNA3's cards of 1,536 registers a SIMD by PCI device number: Navi 31 (Radeon RX 7900 XT, XTX, GRE and 7900M) and Navi
/// 32 (RX 7700 XT and 7800 XT).
const CARDS: [u32; 2] = [0x744C, 0x747E];

/// Whether a card of `vendor` and PCI `device` holds two workgroups of eight subgroups a compute unit at up to 96 registers a
/// thread (`CARDS`).
pub fn roomy(vendor: u32, device: u32) -> bool {
    vendor == 0x1002 && CARDS.contains(&device)
}

/// Whether a card of `vendor` and PCI `device` whose long pieces go in f32 (mma::floats) takes this form where `faster` says
/// so: KEYHOLE_SHARED=0 never, =1 on any such card, `all` for Q8_0's rows of 4,096 too; else one of `CARDS`.
pub fn wanted(vendor: u32, device: u32) -> bool {
    match std::env::var("KEYHOLE_SHARED").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => roomy(vendor, device),
    }
}

/// Whether rows of `cols` weights in `codes` go faster in this form than in mma::floats' other one, as measured on an RX 7900
/// GRE (`kbench mma forms`, T multiply-adds a second in pieces of 1,024, the other form's first): of 2,048 weights Q5_K 11.4 and
/// 12.9, Q4_K 10.5 and 11.0, Q6_K 8.1 and 10.2, IQ4_XS 10.9 and 11.9, Q8_0 9.4 and 12.5; of 4,096 Q6_K 7.2 and 8.5, IQ4_XS 9.4
/// and 10.8, but Q5_K 8.0 and 6.8, Q4_K 8.9 and 7.1. Q8_0's rows of 4,096 are the matrix units' (8.3 T, 9.6 so), whose last
/// bits are others: only with KEYHOLE_SHARED=all.
pub fn faster(codes: Codes, cols: usize) -> bool {
    match (codes, cols) {
        (Codes::Q5k | Codes::Q4k | Codes::Q6k | Codes::Iq4xs | Codes::Q8, 2048) | (Codes::Q6k | Codes::Iq4xs, 4096) => true,
        (Codes::Q8, 4096) => std::env::var("KEYHOLE_SHARED").is_ok_and(|v| v == "all"),
        _ => false,
    }
}

/// Workgroups of `dense` for a matrix of `rows` rows: the positions a column takes, then y and z.
pub fn grid(rows: usize) -> [u32; 3] {
    let tiles = rows.div_ceil(ROWS);
    [COLUMN as u32, tiles.min(256) as u32, tiles.div_ceil(256) as u32]
}

/// The product of a matrix's rows of `cols` weights (a multiple of 2,048) in `codes` for a run's positions, its bindings and
/// constants kquant_many::dense's, a position's rows written from element `at` on of its `row`. A column of positions takes
/// all the tiles of rows one after another, so that neighbours read the same inputs: the other way round took 1.6 to 1.8
/// times as long. A run that is no whole number of columns ends in one that computes some positions again, and writes
/// them again; one shorter than a column computes rows of the input past its last, and does not write those.
pub fn dense(codes: Codes, cols: usize, row: usize, at: usize) -> String {
    assert!(cols % 2048 == 0, "rows of {cols} weights");
    let packed = codes.kq().map_or(Packed::Q8, Packed::Kq);
    let steps_a_sum = cols / 2048;
    let steps = 32 * steps_a_sum;
    let each = |line: &dyn Fn(usize) -> String| -> String { (0..POSITIONS).map(line).collect() };
    let mut b = format!("var<workgroup> made: array<vec4<f32>, {}>; // [half][vec4 of a step's weights][row]\n\n", 2 * STEP * ROWS);
    b += &format!("@compute @workgroup_size({})\n", GROUPS * ROWS);
    b += "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {\n";
    b += &format!("    let tiles = (ROWS + {}u) / {ROWS}u;\n    let l = group.x + groups.x * (group.y + 256u * group.z);\n    if (l >= groups.x * tiles) {{\n        return;\n    }}\n", ROWS - 1);
    // A row past the end is computed again as the last, and written there again.
    b += &format!("    let part = lane / {ROWS}u;\n    let rl = lane % {ROWS}u;\n    let row = min(l % tiles * {ROWS}u + rl, ROWS - 1u);\n");
    b += &format!("    let first = select(min(l / tiles * {COLUMN}u, pp.count - {COLUMN}u), 0u, pp.count < {COLUMN}u);\n    let xbase = first * {}u;\n", cols / 4);
    b += "    let zero = pp.count >> 24u; // 0\n    let none = bitcast<f32>(zero);\n    let one = bitcast<f32>(zero | 0x3f800000u);\n";
    b += &each(&|t| format!("    var p{t} = none;\n"));
    (0..5).for_each(|level| b += &each(&|t| format!("    var a{level}_{t} = none;\n")));
    // Step n's first unit (sum i's j is i's bits reversed); its second is 32 on.
    let unit = |n: &str| match steps_a_sum {
        1 => format!("(reverseBits({n}) >> 27u)"),
        _ => format!("((reverseBits({n} / {steps_a_sum}u) >> 27u) + {n} % {steps_a_sum}u * 64u)"),
    };
    let half = |n: &str| format!("({n} & 1u) * {}u", STEP * ROWS);
    // The subgroup's share of a step's weights, into the step's half.
    let decode = |n: &str| -> String {
        let mut b = format!("    {{\n        let u = {} + part * {SHARE}u / 8u * 32u;\n        let q = unit(0u, ROWS, BLOCKS, row, u);\n        let to = {} + part * {}u + rl;\n", unit(n), half(n), SHARE * ROWS);
        (0..SHARE).for_each(|v| b += &format!("        made[to + {}u] = weights(q, part * {SHARE}u % 8u + {v}u);\n", v * ROWS));
        b + "    }\n"
    };
    b += &decode("0u");
    b += &format!("    workgroupBarrier();\n    for (var n = 0u; n < {steps}u; n++) {{\n    if (n < {}u) {{\n{}    }}\n", steps - 1, decode("(n + 1u)"));
    b += &format!("    if (n % {steps_a_sum}u == 0u) {{\n{}    }}\n", each(&|t| format!("        p{t} = none;\n")));
    // Each subgroup's work in a turn of its own: k is then the same in all its threads, which the compiler knows, so that it
    // reads a position's input once for the subgroup. The test goes through the zero it cannot know, so that it does not
    // take part (a thread's own) for k where the test holds.
    b += &format!("    for (var k = 0u; k < {GROUPS}u; k++) {{\n    if ((part ^ k) == zero) {{\n        let u = {};\n        let held = {} + rl;\n", unit("n"), half("n"));
    for rep in 0..2 {
        b += &format!("        {{\n            let xu = xbase + k * {}u + place(u + {}u, 0u);\n", POSITIONS * cols / 4, 32 * rep);
        for v in 0..8 {
            b += &format!("            {{\n                let q = made[held + {}u];\n", (rep * 8 + v) * ROWS);
            b += &each(&|t| format!("                let x{t} = x[xu + {}u];\n                p{t} = dot4(q, x{t}, p{t});\n", t * cols / 4 + packed.from(v)));
            b += "            }\n";
        }
        b += "        }\n";
    }
    b += "    }\n    }\n";
    b += &format!("    if (n % {steps_a_sum}u == {}u) {{\n        let i = n / {steps_a_sum}u;\n{}    }}\n    workgroupBarrier();\n    }}\n", steps_a_sum - 1, halvings(0));
    b += &each(&|t| format!("    if (first + part * {POSITIONS}u + {t}u < pp.count) {{\n        y[(first + part * {POSITIONS}u + {t}u) * {row}u + {at}u + row] = p{t};\n    }}\n"));
    b += "}\n";
    let text = [crate::kquant_many::RUN, &b].concat();
    let source = match packed {
        Packed::Kq(kq @ crate::kquants::Kq::Iq4xs) => levelled(kk::with_constant_levels(kq, &text)),
        _ => packed.decoded(&text),
    };
    // Workgroup memory is written before it is read, so it is not to be zeroed first (kquant_reads::uncleared).
    ["// workgroup memory as it was\n", &source].concat()
}

/// A kernel over IQ4_XS with its levels made by arithmetic: this form has no workgroup memory left for the table, and a table
/// of constants is read from memory, a thread at a time (8.8 T in pieces of 1,024 for 11.9). The polynomial is within 0.44 of
/// each of the 16 levels, so that the whole number nearest to it is the level. Where the table fits, it is the faster
/// (kquant_many's experts by expert: 9.7 T for 8.6 so).
fn levelled(source: String) -> String {
    const TABLE: &str = "vec4<f32>(LEVELS[c & 15u], LEVELS[(c >> 8u) & 15u], LEVELS[(c >> 16u) & 15u], LEVELS[c >> 24u])";
    assert!(source.matches(TABLE).count() == 1, "IQ4_XS's weights are made in another way than this kernel knows");
    let [a, b, c, d, e] = LEVEL;
    let made = format!("fn levels(c: vec4<f32>) -> vec4<f32> {{\n    return round(fma(fma(fma(fma(vec4<f32>({e:?}), c, vec4<f32>({d:?})), c, vec4<f32>({c:?})), c, vec4<f32>({b:?})), c, vec4<f32>({a:?})));\n}}\n");
    [&source.replace(TABLE, "levels(vec4<f32>(unpack4xU8(c)))"), &made as &str].concat()
}

/// `levelled`'s polynomial in the code, from its constant on.
const LEVEL: [f32; 5] = [-126.567, 24.1738, -1.37193, 0.0310864, 0.00158604];

/// What a thread does with each position's sum i of 32, whole: with an even number it waits at a level, with an odd one it is
/// added to the one that waits there and goes a level up (kquant_many's `halvings`).
fn halvings(level: usize) -> String {
    if level == 5 {
        return String::new();
    }
    let pad = "    ".repeat(level + 2);
    let all = |line: &dyn Fn(usize) -> String| -> String { (0..POSITIONS).map(|t| format!("{pad}    {}\n", line(t))).collect() };
    let wait = all(&|t| format!("a{level}_{t} = p{t};"));
    let join = all(&|t| format!("p{t} = fma(p{t}, one, a{level}_{t});"));
    format!("{pad}if ((i & {}u) == 0u) {{\n{wait}{pad}}} else {{\n{join}{}{pad}}}\n", 1 << level, halvings(level + 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{bytes, Gpu};
    use crate::kquant_many::{self as km, Way};
    use crate::kquants::{tests::{input, random_blocks}, Kq};
    use crate::qwen4_kernels as k;
    use crate::search::bench::read_back;

    /// Which cards take it unasked: an RX 7900 GRE and an RX 7800 XT, not an RX 7600, an RX 9070 XT or another maker's.
    #[test]
    fn the_cards_that_take_it() {
        assert_eq!([(0x1002, 0x744C), (0x1002, 0x747E), (0x1002, 0x7480), (0x1002, 0x7550), (0x10DE, 0x744C)].map(|(v, d)| wanted(v, d)), [true, true, false, false, false]);
        assert_eq!([Codes::Q5k, Codes::Q4k, Codes::Q6k, Codes::Q8, Codes::Iq4xs, Codes::Iq4].map(|c| [2048, 4096].map(|cols| faster(c, cols))), [[true, false], [true, false], [true, true], [true, false], [true, true], [false; 2]]);
    }

    /// The polynomial gives ggml's sixteen levels.
    #[test]
    fn the_levels_by_arithmetic() {
        const LEVELS: [f32; 16] = [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];
        let made = |code: usize| LEVEL.iter().rev().fold(0.0f32, |p, &a| p.mul_add(code as f32, a));
        assert!((0..16).all(|c| made(c).round() == LEVELS[c] && (made(c) - LEVELS[c]).abs() < 0.45));
    }

    /// On the GPU: every word of the kernels this form stands for, for runs shorter than a column, of one, and of some and a part,
    /// a number of rows that is no multiple of a tile's, rows written into a longer row, and Q5_K's turned matrix.
    #[test]
    fn the_words_of_the_form_it_stands_for() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let shape: km::Many = "16x1x512/w8".parse().expect("a shape");
        let way = Way { by_column: true, ..Way::default() };
        for (codes, cols, rows) in [(Codes::Q5k, 2048usize, 1037usize), (Codes::Q5k, 2048, 128), (Codes::Q4k, 2048, 130), (Codes::Q6k, 2048, 1037), (Codes::Q6k, 4096, 100), (Codes::Iq4xs, 2048, 1037), (Codes::Iq4xs, 4096, 70), (Codes::Q8, 2048, 1037), (Codes::Q8, 4096, 65)] {
            let (row, at, most) = (rows + 70, 6usize, 150usize);
            let turned = codes == Codes::Q5k && kk::turns(Kq::Q5k, rows, cols);
            let packed = match codes.kq() {
                Some(kq) => {
                    let mut packed = vec![0; kk::vram_bytes(kq, rows, cols)];
                    kk::pack(kq, &random_blocks(kq, rows * cols / 256, 7 + cols as u64), &mut packed);
                    if turned { kk::turn(kq, rows, cols, &packed) } else { packed }
                }
                None => {
                    let mut r = crate::mma::check::Rng::new(11 + cols as u64);
                    let codes = (0..rows * cols / 4).flat_map(|_| r.next().to_le_bytes()[..4].to_vec());
                    let scales = [0x1234u16, 0x2e66, 0x9a10, 0x3c00, 0x0001, 0x2001];
                    codes.chain((0..(rows * cols / 32).next_multiple_of(8)).flat_map(|i| scales[i * 7 % 6].to_le_bytes())).collect()
                }
            };
            let lies = |source: String| if turned { kk::turned(Kq::Q5k, source) } else { source };
            let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
            let old = gpu.kernel_as(&lies(match codes.kq() { Some(kq) => km::dense(kq, cols, shape, row, at, way), None => km::dense_q8(cols, shape, row, at, way) }), &constants, false);
            let new = gpu.kernel_as(&lies(dense(codes, cols, row, at)), &constants, false);
            let w = gpu.weights(&packed);
            let x = gpu.weights(bytes(&(0..most).flat_map(|t| input(cols, 100 + t as u64)).collect::<Vec<f32>>()));
            let y = gpu.storage((most * row * 4) as u64);
            for count in [37usize, 64, 150] {
                let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
                let words = |kernel: &wgpu::ComputePipeline, [t, gy, gz]: [u32; 3]| read_back(&gpu, &[(kernel, &gpu.bind(kernel, &[&pos, &w, &x, &y]), ((count as u32).div_ceil(t), gy, gz))], &y, most * row);
                gpu.queue.write_buffer(&y, 0, &vec![0; most * row * 4]);
                let want = words(&old, km::dense_grid(shape, rows));
                gpu.queue.write_buffer(&y, 0, &vec![0; most * row * 4]);
                let got = words(&new, grid(rows));
                let off = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                assert_eq!(off, 0, "{codes:?} {rows} x {cols}{}, {count} positions: {off} words of {} are others", if turned { " turned" } else { "" }, want.len());
                assert!(want.iter().any(|&v| v != 0));
            }
        }
    }
}
