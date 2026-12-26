//! NemoChonk-Nano's matrix products (`kbench nemo ...`), first for one position, in two orders of sums, to answer one question:
//! may a step read this model's Q8_0 matrices in the order the K-quants' kernels add in (U: 32 sums of whole units of 32
//! weights, which the kernels of long pieces have too), or does it lose speed against the order Qwen's Q8_0 steps have
//! (S: 64 sums of four weights)? No model file: random codes and half-float scales, in the one layout both orders read.
//!
//! It may. On an RX 7900 GRE a pass's 201 products took 7.95 ms in U and 7.94 in S as built (7.91 with S's best shape for
//! each matrix). U is that fast for every matrix where a workgroup is one row and a thread one of its 32 sums, all of its
//! units asked for at once ("32x1g32"; "16x1g16" for rows of 48 units, "24x1g24" for 24). The thread-a-row kernels of short
//! runs ("k:m...") take 1.5 to 4.6 times as long as S, and the K-quants' step as built ("plain") 2.7 times on rows of
//! 4,096 and 1.8 on rows of 12,288, though it is within 8% on the others.
//!
//!   kbench nemo order [ROUNDS] [only=ROWSxCOLS] [quick]   every matrix in both orders and many shapes, each copy of it read
//!                                 cold, in alternation (forward and back a round): us a product (the median, and the
//!                                 best), GB/s, registers, and the sums' bits: U's against its definition in Rust
//!                                 (`by_definition`), S's against the kernel as built
//!   kbench nemo pass [ROUNDS]     a pass's 201 products of its 4.4 GB one after another, each matrix its own, in S, in U,
//!                                 and in U with a row a workgroup throughout
//!   kbench nemo experts [ROUNDS]  28 stages of ten experts in MXFP4 (up 4,096 x 768, down 768 x 4,096) at random places
//!                                 of 9 GB, in U, by shape; then a long run's, by expert (nemo_experts.rs)
//!   kbench nemo held [ROUNDS]     a kernel as wgpu compiles its WGSL, as the SPIR-V naga makes of it, and as that with
//!                                 every operation on floats decorated NoContraction, and with denormals asked for
//!                                 (DenormPreserve): the time and the bits
//!   kbench nemo many [ROUNDS] [only=ROWSxCOLS] [counts=4,12,32,1024] [shapes=row,8x4,m8,m16,m16a]   the engine's own products
//!                                 (`nemo_kernels::products`) for runs of positions, by shape: us, T multiply-adds a second,
//!                                 a ! where the bits are not the first shape's; then a pass's products together, by shape,
//!                                 as `products::shape` chooses, and each its fastest
//!   ... many ... packings=IQ3_S,...   matrices of some sizes in these packings (with only=, of those sizes) in place of Q8_0's
//!   ... many ... file=LIST        the products of a pass as a list of a file's tensors has them, "NAME: PACKING" a line
//!   kbench nemo joint [ROUNDS] file=LIST [counts=1,2,3,4] [shapes=row,4x2]   the input products of that file's DeltaProduct blocks,
//!                                 a block's six matrices in one dispatch (`products::joint`) by shape, and in one each
//!   kbench nemo slots [ROUNDS] packings=IQ3_S,... shapes=row,8t4x1 [counts=1,2,4]   the experts by position by packing and shape
//!   kbench nemo helpings [ROUNDS] packings=IQ3_S,...   the experts by expert in these packings
//!
//! U in full: the elements of a row in units of 32; sum j takes units j, j + 32, j + 64, ... in that order, a unit's
//! elements 0 to 31 in turn, each by one fused multiply-add from +0; then sum i + sum (i + 16) for i < 16, then by 8, 4,
//! 2 and 1. Every shape here gives those bits.

use crate::isa::Teller;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::kquant_kernels as kk;
use keyhole_engine::kquant_wide as kw;
use keyhole_engine::kquants::Kq;
use keyhole_engine::qwen4_kernels as k;
use keyhole_engine::search::bench::{self, median, Constants, Grid, Rng, Stamps, Step};
use std::collections::HashMap;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

/// The Q8_0 matrices a written token needs: what, rows, columns, how often, and the fastest shapes found in S and in U
/// (`order`, on an RX 7900 GRE; the first two or three of a matrix lie within 2% of each other).
const MATRICES: [Matrix; 10] = [
    Matrix { what: "GDP input", rows: 18_528, cols: 3_072, times: 32, s: "1x1a4", u: "32x1g32" },
    Matrix { what: "GDP output", rows: 3_072, cols: 1_536, times: 32, s: "2x1a4", u: "16x1a2g32" },
    Matrix { what: "shared up", rows: 4_096, cols: 3_072, times: 28, s: "1x1a4", u: "32x1g32" },
    Matrix { what: "shared down, attention output", rows: 3_072, cols: 4_096, times: 36, s: "2x1a4", u: "32x1g32" },
    Matrix { what: "latent down", rows: 768, cols: 3_072, times: 28, s: "1x1a4", u: "plain" },
    Matrix { what: "latent up", rows: 3_072, cols: 768, times: 28, s: "1x1a8", u: "24x1g48" },
    Matrix { what: "attention input", rows: 4_736, cols: 3_072, times: 8, s: "1x1a4", u: "32x1g32" },
    Matrix { what: "dense up", rows: 12_288, cols: 3_072, times: 4, s: "1x1a4", u: "32x1g32" },
    Matrix { what: "dense down", rows: 3_072, cols: 12_288, times: 4, s: "1x1a16", u: "32x1g32" },
    Matrix { what: "output", rows: 262_144, cols: 3_072, times: 1, s: "1x1a4", u: "32x1g32" },
];

struct Matrix {
    what: &'static str,
    rows: usize,
    cols: usize,
    times: usize,
    s: &'static str,
    u: &'static str,
}

impl Matrix {
    /// Its bytes in VRAM: the codes, then a half float a block of 32.
    fn bytes(&self) -> usize {
        self.rows * self.cols / 32 * 34
    }
}

/// Q8_0's decode step in the K-quant kernels' form, as kquant_many.rs has it for long pieces.
const Q8: &str = r#"
struct Unit {
    a: vec4<u32>,  // the block's first 16 codes, and its last
    b: vec4<u32>,
    d: f32,        // its scale
    m: f32,        // and -128 times it
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let k = r * blocks * 8u + u;
    let d = unpack2x16float(w[m + rows * blocks * 16u + k / 8u][k % 8u / 2u])[k % 2u];
    return Unit(w[m + k * 2u], w[m + k * 2u + 1u], d, d * -128.0);
}

fn weights(n: Unit, i: u32) -> vec4<f32> {
    let c = select(n.a, n.b, i >= 4u)[i % 4u] ^ 0x80808080u;
    return fma(vec4<f32>(n.d), vec4<f32>(unpack4xU8(c)), vec4<f32>(n.m));
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// MXFP4's: every block's 16 bytes of codes, then the blocks' exponents, a byte each; a weight is its level times
/// 2^(exponent - 128).
const MXFP4: &str = r#"
const LEVELS = array<f32, 16>(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);

struct Unit {
    q: vec4<u32>,
    d: f32,
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let k = r * blocks * 8u + u;
    let e = (w[m + rows * blocks * 8u + k / 16u][(k % 16u) / 4u] >> (8u * (k % 4u))) & 255u;
    return Unit(w[m + k], bitcast<f32>((e - 1u) << 23u)); // e >= 2
}

fn weights(n: Unit, i: u32) -> vec4<f32> {
    let c = (n.q[i % 4u] >> (4u * (i / 4u))) & 0x0f0f0f0fu;
    return n.d * vec4<f32>(LEVELS[c & 15u], LEVELS[(c >> 8u) & 15u], LEVELS[(c >> 16u) & 15u], LEVELS[c >> 24u]);
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// The head of every kernel here: Pos and `dot4`, as the K-quants' kernels begin.
fn head() -> String {
    let text = kk::with_decode(Kq::Q20, "");
    text[..text.find("// Q2_0 as").expect("Q2_0's decode step")].to_string()
}

/// A kernel generated for Q2_0, whose units are 32 weights in a row too, reading Q8_0: the same text around its decode step.
fn in_q8(source: &str) -> String {
    let text = kk::with_decode(Kq::Q20, "");
    let decode = &text[text.find("// Q2_0 as").expect("Q2_0's decode step")..];
    assert_eq!(source.matches(decode).count(), 1, "a kernel with Q2_0's decode step in it once");
    source.replace(decode, Q8)
}

/// A step's product in U laid on the threads by `threads` a row (a divisor of the row's units, a power of two, or all of
/// the units where they are fewer than 32), `rows` rows a thread that
/// share its input, `group` threads a workgroup, `ahead` units of a row asked for before the first is used. A thread adds
/// its own sums of a row in registers; the threads' halve in workgroup memory, or with `gather` one thread adds them up.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Lay {
    threads: usize,
    rows: usize,
    group: usize,
    ahead: usize,
    gather: bool,
}

impl std::str::FromStr for Lay {
    type Err = String;
    /// "32x1", then "a2", "g128" and "/gather" where they are not 64 threads and all of a row's units at once.
    fn from_str(s: &str) -> Result<Lay, String> {
        let bad = || format!("{s}: THREADSxROWS, with aAHEAD, gGROUP and /gather behind it");
        let (s, gather) = s.strip_suffix("/gather").map_or((s, false), |s| (s, true));
        let (s, group) = s.split_once('g').unwrap_or((s, "64"));
        let (s, ahead) = s.split_once('a').unwrap_or((s, "99"));
        let (threads, rows) = s.split_once('x').ok_or_else(bad)?;
        let n = |t: &str| t.parse::<usize>().map_err(|_| bad());
        Ok(Lay { threads: n(threads)?, rows: n(rows)?, group: n(group)?, ahead: n(ahead)?, gather })
    }
}

/// What a kernel is of: a dense matrix, or the matrix at `at` (in vec4) of each picked expert, all picks taking one input
/// or each its own; the picks along the grid's first side, or with `last` along its last.
#[derive(Clone, Copy)]
enum Of {
    Dense,
    Picks { at: usize, one_input: bool, last: bool },
}

impl Lay {
    /// Whether rows of `units` go on its threads: as many units on each, and a sum's all on one.
    fn fits(&self, units: usize) -> bool {
        self.threads <= 32 && units % self.threads == 0 && (self.threads.is_power_of_two() || (self.threads == units && !self.gather))
    }

    fn rows_a_group(&self) -> usize {
        self.group / self.threads * self.rows
    }

    fn grid(&self, rows: usize) -> Grid {
        let tiles = rows.div_ceil(self.rows_a_group());
        (1, tiles.min(256) as u32, tiles.div_ceil(256) as u32)
    }

    /// The kernel's text for rows of `cols` behind the decode step `decode`.
    fn text(&self, decode: &str, cols: usize, of: Of) -> String {
        let Lay { threads: p, rows: q, group, ahead, gather } = *self;
        let units = cols / 32;
        assert!(self.fits(units) && q <= p && group % p == 0, "{self:?} for rows of {cols}");
        let own = if p.is_power_of_two() { (32 / p).min(units / p) } else { 1 }; // the thread's sums of a row that have units
        // The thread's units in their order: the sum, and the unit's place from the thread's first.
        let steps: Vec<(usize, usize)> = (0..own).flat_map(|s| (0..).map(move |m| (s, p * s + 32 * m)).take_while(|t| t.1 < units)).collect();
        let mut b = String::new();
        for r in 0..q {
            b += &format!("    let r{r} = min(row + {r}u, ROWS - 1u); // a row past the end is computed again, not written\n");
            (0..own).for_each(|s| b += &format!("    var a{r}_{s} = none;\n"));
        }
        for asked in steps.chunks(ahead) {
            b += "    {\n";
            for (i, (_, off)) in asked.iter().enumerate() {
                (0..q).for_each(|r| b += &format!("        let n{i}_{r} = unit(m, ROWS, BLOCKS, r{r}, j + {off}u);\n"));
            }
            for (i, (s, off)) in asked.iter().enumerate() {
                (0..8).for_each(|v| b += &format!("        let x{i}_{v} = x[xb + place(j + {off}u, {v}u)];\n"));
                for v in 0..8 {
                    (0..q).for_each(|r| b += &format!("        a{r}_{s} = dot4(weights(n{i}_{r}, {v}u), x{i}_{v}, a{r}_{s});\n"));
                }
            }
            b += "    }\n";
        }
        // The thread's own sums, 16, 8, ... apart; one past the row's units is 0 and changes nothing.
        let mut half = 16;
        while half >= p {
            let d = half / p;
            for s in (0..d).filter(|s| s + d < own) {
                (0..q).for_each(|r| b += &format!("    a{r}_{s} = add(a{r}_{s}, a{r}_{}, zero);\n", s + d));
            }
            half /= 2;
        }
        (0..q).for_each(|r| b += &format!("    parts[{}u + lane] = a{r}_0;\n", r * group));
        let write = |r: &str, value: &str| match of {
            Of::Dense => format!("    if (row + {r} < ROWS) {{\n        y[row + {r}] = {value};\n    }}\n"),
            Of::Picks { .. } => format!("    if (row + {r} < ROWS) {{\n        y[pick * ROWS + row + {r}] = {value};\n    }}\n"),
        };
        if gather {
            b += &format!("    workgroupBarrier();\n    if (k >= {q}u) {{\n        return;\n    }}\n");
            (0..p).for_each(|t| b += &format!("    var s{t} = parts[k * {group}u + lane - k + {t}u];\n"));
            let mut half = p / 2;
            while half > 0 {
                (0..half).for_each(|t| b += &format!("    s{t} = add(s{t}, s{}, zero);\n", t + half));
                half /= 2;
            }
            b += &write("k", "s0");
        } else {
            let mut half = p.next_power_of_two() / 2;
            while half > 0 {
                let with = if p.is_power_of_two() { half } else { half.min(p - half) }; // the others' would be past the units
                b += &format!("    workgroupBarrier();\n    if (k < {with}u) {{\n");
                (0..q).for_each(|r| b += &format!("        parts[{0}u + lane] += parts[{0}u + lane + {half}u];\n", r * group));
                b += "    }\n";
                half /= 2;
            }
            b += &format!("    workgroupBarrier();\n    if (k >= {q}u) {{\n        return;\n    }}\n");
            b += &write("k", &format!("parts[k * {group}u + lane - k]"));
        }
        let (binding, start) = match of {
            Of::Dense => ("@group(0) @binding(0) var<uniform> pp: Pos;", "    let zero = pp.count >> 24u; // 0\n    let m = 0u;\n    let xb = 0u;\n".to_string()),
            Of::Picks { at, one_input, last } => (
                "@group(0) @binding(0) var<storage, read> picked: array<vec4<u32>>; // [pick]: its expert's first vec4",
                format!("    let pick = group.{};\n    let zero = picked[pick].y; // 0\n    let m = picked[pick].x + {at}u;\n    let xb = {};\n", if last { "z" } else { "x" }, if one_input { "0u" } else { "pick * BLOCKS * 64u" }),
            ),
        };
        let tile = if matches!(of, Of::Picks { last: true, .. }) { "group.x" } else { "group.y + 256u * group.z" };
        let text = format!(
            r#"
override ROWS: u32;
override BLOCKS: u32;          // blocks of 256 weights in a row

{binding}
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

var<workgroup> parts: array<f32, {}>; // [row of a thread's][thread]

fn add(a: f32, b: f32, zero: u32) -> f32 {{
    return fma(b, bitcast<f32>(zero | 0x3f800000u), a); // a + b, where it is written
}}

@compute @workgroup_size({group})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let tile = {tile};
    let row = (tile * {}u + lane / {p}u) * {q}u; // the thread's first row
    if (tile * {}u >= ROWS) {{
        return;
    }}
    let k = lane % {p}u;
    let j = k;
{start}    let none = bitcast<f32>(zero);
{b}}}
"#,
            q * group,
            group / p,
            self.rows_a_group(),
        );
        ["// workgroup memory as it was\n", &head(), decode, &levels(&text, decode)].concat()
    }
}

/// `text` with the decode step's constant LEVELS filled into workgroup memory first, if it has them (the K-quant kernels'
/// way): the constant then goes there (`with_levels`).
fn levels(text: &str, decode: &str) -> String {
    match decode.contains("LEVELS") {
        true => text.replacen("    let k = lane", "    if (lane == 0u) {\n        LEVELS = LEVELS_SET;\n    }\n    workgroupBarrier();\n    let k = lane", 1),
        false => text.to_string(),
    }
}

/// MXFP4's decode step with its levels in workgroup memory.
fn mxfp4() -> String {
    MXFP4.replacen("const LEVELS =", "var<workgroup> LEVELS: array<f32, 16>;\nconst LEVELS_SET =", 1)
}

/// A kernel to race: its name, its text, its constants, its grid.
struct Kernel {
    name: String,
    source: String,
    constants: Constants,
    grid: Grid,
}

/// The kernel of order S in a shape of step_shapes.rs, "1x1a4" the one built.
fn in_s(rows: usize, cols: usize, shape: &str) -> Kernel {
    let tile: k::Tile = shape.parse().unwrap_or_else(|e| panic!("{e}"));
    let period = k::period(cols / 4);
    let grid = tile.grid(rows, period);
    let source = if shape == "1x1a4" { k::q8(1, 1) } else { k::q8_as(tile) };
    Kernel { name: format!("S {shape}"), source, constants: vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)], grid: (1, grid[1], grid[2]) }
}

/// The kernel of order U in a shape: `Lay`'s, "k:" and a shape of kquant_wide's (`Dense`), or "plain" for the K-quants'
/// step as built. None where the rows of `cols` do not go into it.
fn in_u(rows: usize, cols: usize, shape: &str) -> Option<Kernel> {
    let units = cols / 32;
    let constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)];
    let (source, grid) = if shape == "plain" {
        (in_q8(&kk::product(Kq::Q20, 1, 1)), kk::product_groups(rows, 1, 1, 1))
    } else if let Some(shape) = shape.strip_prefix("k:") {
        let dense: kw::Dense = shape.parse().unwrap_or_else(|e| panic!("{e}"));
        if units % 32 != 0 && (dense.many.is_some() || units > 32 || units % dense.wide.threads != 0) {
            return None;
        }
        let g = dense.grid(rows);
        (in_q8(&kw::product_for(Kq::Q20, cols, dense)), (1, g[1], g[2]))
    } else {
        let lay: Lay = shape.parse().unwrap_or_else(|e| panic!("{e}"));
        if !lay.fits(units) {
            return None;
        }
        (lay.text(Q8, cols, Of::Dense), lay.grid(rows))
    };
    Some(Kernel { name: format!("U {shape}"), source, constants, grid })
}

/// The kernels compiled as a load compiles them.
fn compiled(gpu: &Gpu, kernels: &[Kernel]) -> Vec<ComputePipeline> {
    bench::compiled(gpu, &kernels.iter().map(|k| (k.source.as_str(), k.constants.as_slice())).collect::<Vec<_>>())
}

/// Fills copies of a matrix, each `STRIDE` words, the first `CODES` of them random codes and the rest scales: two half
/// floats a word of either sign's 2^-10 to 2^-7, as a model's rows have, or with EXPONENTS four bytes from 119 to 125.
const FILL: &str = r#"
override STRIDE: u32;
override CODES: u32;
override EXPONENTS: bool = false;
@group(0) @binding(0) var<storage, read_write> w: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = (group.x + groups.x * group.y) * 256u + lane;
    if (i >= arrayLength(&w)) {
        return;
    }
    var v = i * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    v = (v >> 22u) ^ v;
    if (i % STRIDE >= CODES) {
        if (EXPONENTS) {
            v = 0x77777777u + (v & 0x03030303u) + ((v >> 4u) & 0x03030303u);
        } else {
            v = 0x14001400u + (v & 0x0bff0bffu);
        }
    }
    w[i] = v;
}
"#;

pub(super) fn fill(gpu: &Gpu, buffer: &Buffer, stride: usize, codes: usize, exponents: bool) {
    let kernel = gpu.kernel(FILL, &[("STRIDE", (stride / 4) as f64), ("CODES", (codes / 4) as f64), ("EXPONENTS", exponents as u8 as f64)]);
    let bind = gpu.bind(&kernel, &[buffer]);
    let groups = (buffer.size() / 1024) as u32 + 1;
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    bench::pass(&mut enc, &[(&kernel, &bind, (4096, groups.div_ceil(4096), 1))]);
    gpu.queue.submit([enc.finish()]);
    gpu.wait();
}

/// A kernel's bindings with the weights a part of a buffer.
fn bind_at(gpu: &Gpu, kernel: &ComputePipeline, first: &Buffer, w: (&Buffer, usize, usize), x: &Buffer, y: &Buffer) -> BindGroup {
    let part = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: w.0, offset: w.1 as u64, size: std::num::NonZeroU64::new(w.2 as u64) });
    let all = [first.as_entire_binding(), part, x.as_entire_binding(), y.as_entire_binding()];
    let entries: Vec<_> = all.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &kernel.get_bind_group_layout(0), entries: &entries })
}

/// `len` bytes of `buffer` from `at` on.
fn bytes_at(gpu: &Gpu, buffer: &Buffer, at: usize, len: usize) -> Vec<u8> {
    let staging = gpu.staging(len as u64);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buffer, at as u64, &staging, 0, len as u64);
    gpu.queue.submit([enc.finish()]);
    let mut out = vec![];
    gpu.read(&[&staging], |_, bytes| out = bytes.to_vec());
    out
}

/// A half float's value.
fn half(h: u16) -> f32 {
    let (sign, e, m) = (((h >> 15) as u32) << 31, (h >> 10 & 31) as u32, (h & 1023) as u32);
    assert!((1..31).contains(&e), "a scale is a normal number");
    f32::from_bits(sign | (e + 112) << 23 | m << 13)
}

/// Row `r` of a Q8_0 matrix of `rows` rows of `cols`, as VRAM holds it: each code times its block's scale, exact.
fn q8_row(matrix: &[u8], rows: usize, cols: usize, r: usize) -> Vec<f32> {
    let (codes, scales) = matrix.split_at(rows * cols);
    let scale = |e: usize| half(u16::from_le_bytes(scales[(r * cols + e) / 32 * 2..][..2].try_into().unwrap()));
    (0..cols).map(|e| scale(e) * (codes[r * cols + e] as i8 as f32)).collect()
}

/// `q8_row` of an MXFP4 matrix: weight j of a block is the low four bits of its byte j, weight 16 + j the high ones.
fn mxfp4_row(matrix: &[u8], rows: usize, cols: usize, r: usize) -> Vec<f32> {
    const LEVELS: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];
    let (codes, exponents) = matrix.split_at(rows * cols / 2);
    let weight = |e: usize| {
        let block = (r * cols + e) / 32;
        let code = codes[block * 16 + e % 16] >> (e % 32 / 16 * 4) & 15;
        let level = LEVELS[code as usize & 7] * 2f32.powi(exponents[block] as i32 - 128);
        if code > 8 { -level } else { level }
    };
    (0..cols).map(weight).collect()
}

/// Rows of weights (`row`) times `x` by the definition of U: nothing of the kernels' arrangement. With `flushed`, numbers
/// below the smallest normal float are taken for 0 and written as 0.
fn by_definition(rows: usize, row: &(dyn Fn(usize) -> Vec<f32> + Sync), x: &[f32], flushed: bool) -> Vec<u32> {
    assert!(std::arch::is_x86_feature_detected!("fma"), "a processor with fused multiply-adds");
    let mut out = vec![0u32; rows];
    let each = rows.div_ceil(std::thread::available_parallelism().map_or(8, |n| n.get()));
    std::thread::scope(|scope| {
        for (n, part) in out.chunks_mut(each).enumerate() {
            scope.spawn(move || {
                let weights: Vec<Vec<f32>> = (0..part.len()).map(|i| row(n * each + i)).collect();
                if flushed {
                    let mode = 0x9fc0u32; // the processor's at its start, with FTZ and DAZ; this thread's alone
                    // Safety: a register of this thread, which computes nothing else.
                    unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &mode, options(nostack, readonly)) };
                }
                // Safety: the processor has fused multiply-adds.
                part.iter_mut().zip(&weights).for_each(|(to, w)| *to = unsafe { row_by_definition(w, x) }.to_bits());
            });
        }
    });
    out
}

#[target_feature(enable = "fma")]
unsafe fn row_by_definition(w: &[f32], x: &[f32]) -> f32 {
    let mut sums = [0f32; 32];
    for e in 0..x.len() {
        let j = e / 32 % 32;
        sums[j] = w[e].mul_add(x[e], sums[j]);
    }
    let mut half = 16;
    while half > 0 {
        (0..half).for_each(|i| sums[i] += sums[i + half]);
        half /= 2;
    }
    sums[0]
}

/// Words that differ, as a short text.
fn differing(got: &[u32], want: &[u32]) -> String {
    match got.iter().zip(want).filter(|(a, b)| a != b).count() {
        0 => "same".to_string(),
        n => {
            let r = got.iter().zip(want).position(|(a, b)| a != b).expect("one that differs");
            format!("{n} OF {} OTHERS (row {r}: {:e} for {:e})", want.len(), f32::from_bits(got[r]), f32::from_bits(want[r]))
        }
    }
}

/// A kernel's sums of ordinary numbers and of `bench::extreme`'s against the definition's: of the first, of the second, and
/// of the second with denormals flushed.
fn against(got: &[Vec<u32>; 2], want: &[Vec<u32>; 3]) -> String {
    format!("U's definition: {}; with denormals among the inputs: {}; those flushed to 0: {}", differing(&got[0], &want[0]), differing(&got[1], &want[1]), differing(&got[1], &want[2]))
}

/// Seconds of each of `n` works, every one timed forward and then back each round (A B B A) after `warm`.
fn races(gpu: &Gpu, rounds: usize, n: usize, warm: impl Fn(&mut wgpu::CommandEncoder, usize), work: impl Fn(&mut wgpu::CommandEncoder, usize)) -> Vec<Vec<f64>> {
    let stamps = Stamps::new(gpu, 2);
    let mut all = vec![vec![]; n];
    for _ in 0..rounds {
        for c in (0..n).chain((0..n).rev()) {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            warm(&mut enc, c);
            gpu.stamp(&mut enc, stamps.pool, 0, Some(2));
            work(&mut enc, c);
            gpu.stamp(&mut enc, stamps.pool, 1, None);
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(stamps.pool, 2);
            all[c].push((at[1] - at[0]) as f64 / 1e9);
        }
    }
    all
}

fn best(v: &[f64]) -> f64 {
    v.iter().cloned().fold(f64::MAX, f64::min)
}

/// The shapes raced: S's as built and others of step_shapes.rs, then U's.
const S_SHAPES: [&str; 10] = ["1x1a4", "1x1a2", "1x1a8", "1x1a16", "2x1a4", "2x1a2", "4x1a2", "1x1a4/16", "1x1a2/16", "1x1a4/16g128"];
const U_SHAPES: [&str; 34] = [
    "plain", "32x1", "32x1a1", "32x1a2", "32x1a3", "32x1g32", "32x1a2g32", "32x1a2g128", "32x1a2/gather", "24x1g192", "24x1g96", "24x1g48", "24x1g24", "16x1g16", "16x1", "16x1a1", "16x1a2", "16x1g32", "16x1a2g32", "16x1/gather", "8x1", "8x1a1", "8x1a2", "8x1g32",
    "8x1a2g32", "8x1g128", "8x2", "8x1/gather", "k:32x1", "k:32x1g32", "k:m1x1x256/w4", "k:m2x1x1024/w16", "k:m4x1x1024/w16", "k:m8x1x512/w8",
];

/// kbench nemo order: see the module's head.
fn order(rounds: usize, only: Option<(usize, usize)>, quick: bool, asked: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let teller = Teller::new();
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&pos, 0, &k::pos(0, 1));
    // Two halves of 512 MB: a race's work reads the first, what goes before it the second, so that the card's 64 MB of
    // cache holds nothing of the first.
    let pool = gpu.storage(1 << 30);
    println!("{}: a product of one position, us (the median of {} runs, the best), GB/s of the matrix's bytes; each copy cold", gpu.name, 2 * rounds);
    let mut sums = [0f64; 2];
    for m in MATRICES.iter().filter(|m| only.is_none_or(|o| o == (m.rows, m.cols))) {
        let (bytes, stride) = (m.bytes(), m.bytes().next_multiple_of(256));
        fill(&gpu, &pool, stride, m.rows * m.cols, false);
        let copies = (pool.size() as usize / stride).max(1);
        let timed = copies.div_ceil(2);
        let x = [bench::numbers(m.cols, 1.0, 7), bench::extreme(m.cols, 11)];
        let xs = x.each_ref().map(|x| bench::input(&gpu, x));
        let y = gpu.storage(m.rows as u64 * 4);
        let shapes: Vec<Kernel> = match (quick, asked.is_empty()) {
            (true, _) => vec![in_s(m.rows, m.cols, m.s), in_u(m.rows, m.cols, m.u).expect("the shape")],
            (_, true) => S_SHAPES.iter().map(|s| in_s(m.rows, m.cols, s)).chain(U_SHAPES.iter().filter_map(|s| in_u(m.rows, m.cols, s))).collect(),
            _ => asked.iter().filter_map(|a| match a.split_once('=') { Some(("s", s)) => Some(in_s(m.rows, m.cols, s)), Some((_, u)) => in_u(m.rows, m.cols, u), None => panic!("{a}: s=SHAPE or u=SHAPE") }).collect(),
        };
        let pipes = compiled(&gpu, &shapes);
        let binds: Vec<Vec<BindGroup>> = pipes.iter().map(|p| (0..copies).map(|c| bind_at(&gpu, p, &pos, (&pool, c * stride, bytes), &xs[0], &y)).collect()).collect();
        let run = |enc: &mut wgpu::CommandEncoder, c: usize, of: std::ops::Range<usize>| bench::pass(enc, &of.map(|i| (&pipes[c], &binds[c][i], shapes[c].grid)).collect::<Vec<_>>());
        let times = races(&gpu, rounds, pipes.len(), |enc, c| run(enc, c, if copies > 1 { timed..copies } else { 0..1 }), |enc, c| run(enc, c, 0..timed));
        // The bits, on ordinary numbers and on zeros of both signs, denormals and large ones that cancel.
        let matrix = bytes_at(&gpu, &pool, 0, bytes);
        let want = [(0, false), (1, false), (1, true)].map(|(i, flushed)| by_definition(m.rows, &|r| q8_row(&matrix, m.rows, m.cols, r), &x[i], flushed));
        let mut built: Option<[Vec<u32>; 2]> = None;
        let base = median(&times[0]);
        println!("{} ({} x {}, {} MB, {} times), {timed} copies", m.what, m.rows, m.cols, bytes / 1_000_000, m.times);
        for (c, kernel) in shapes.iter().enumerate() {
            let got = [0, 1].map(|i| bench::read_back(&gpu, &[(&pipes[c], &bind_at(&gpu, &pipes[c], &pos, (&pool, 0, bytes), &xs[i], &y), kernel.grid)], &y, m.rows));
            let bits = match kernel.name.starts_with('U') {
                true => against(&got, &want),
                false => format!("S as built: {}", built.as_ref().map_or("-".to_string(), |b| format!("{}, {}", differing(&got[0], &b[0]), differing(&got[1], &b[1])))),
            };
            built.get_or_insert(got);
            let one = |t: f64| t / timed as f64 * 1e6;
            let registers = teller.as_ref().and_then(|t| t.registers(&kernel.source, &kernel.constants)).unwrap_or_default();
            let t = median(&times[c]);
            println!("  {:<22} {:>8.2} ({:>8.2}) {:>6.1} GB/s {:>6.1}%  {registers:>3} registers  {bits}", kernel.name, one(t), one(best(&times[c])), (timed * bytes) as f64 / t / 1e9, 100.0 * t / base);
        }
        if quick {
            (0..2).for_each(|i| sums[i] += median(&times[i]) / timed as f64 * m.times as f64 * 1e3);
        }
    }
    if quick {
        let bytes: usize = MATRICES.iter().map(|m| m.bytes() * m.times).sum();
        println!("a pass's {bytes} bytes by these times: S {:.3} ms, {:.1} GB/s; U {:.3} ms, {:.1} GB/s; {:+.2}%", sums[0], bytes as f64 / sums[0] / 1e6, sums[1], bytes as f64 / sums[1] / 1e6, 100.0 * (sums[1] / sums[0] - 1.0));
    }
}

/// kbench nemo pass: see the module's head.
fn pass(rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&pos, 0, &k::pos(0, 1));
    let (x, y) = (bench::input(&gpu, &bench::numbers(12_288, 1.0, 7)), gpu.storage(262_144 * 4));
    // Every matrix of the pass in a place of its own: buffers of up to 1 GB, each of one size's.
    let places: Vec<Vec<(Buffer, usize)>> = MATRICES
        .iter()
        .map(|m| {
            let stride = m.bytes().next_multiple_of(256);
            let each = ((1 << 30) / stride).max(1);
            let buffers: Vec<Buffer> = (0..m.times.div_ceil(each))
                .map(|b| {
                    let buffer = gpu.storage((each.min(m.times - b * each) * stride) as u64);
                    fill(&gpu, &buffer, stride, m.rows * m.cols, false);
                    buffer
                })
                .collect();
            (0..m.times).map(|t| (buffers[t / each].clone(), t % each * stride)).collect()
        })
        .collect();
    // The blocks' order: 40 mixers, every fifth an attention (its input, its output), the others GDPs; then a dense
    // feed-forward in the first four blocks and the shared expert with the latent products in the next 28; the output last.
    let mut order: Vec<(usize, usize)> = vec![];
    let mut used = [0; 10];
    let mut next = |order: &mut Vec<(usize, usize)>, m: usize| {
        order.push((m, used[m]));
        used[m] += 1;
    };
    for block in 0..40 {
        let mixer: [usize; 2] = if block % 5 == 4 { [6, 3] } else { [0, 1] };
        let feed: &[usize] = if block < 4 { &[7, 8] } else if block < 32 { &[4, 5, 2, 3] } else { &[] };
        mixer.iter().chain(feed).for_each(|&m| next(&mut order, m));
    }
    next(&mut order, 9);
    assert!(MATRICES.iter().zip(used).all(|(m, n)| m.times == n), "every matrix once");
    let ways: [(&str, &dyn Fn(&Matrix) -> Kernel); 5] = [
        ("S, each its best shape", &|m| in_s(m.rows, m.cols, m.s)),
        ("U, each its best shape", &|m| in_u(m.rows, m.cols, m.u).expect("the shape")),
        ("U, a row a workgroup, all alike", &|m| in_u(m.rows, m.cols, match m.cols { 768 => "24x1g24", 1_536 => "16x1g16", _ => "32x1g32" }).expect("the shape")),
        ("S, as built", &|m| in_s(m.rows, m.cols, "1x1a4")),
        ("U, each its best, again", &|m| in_u(m.rows, m.cols, m.u).expect("the shape")),
    ];
    let made: Vec<(Vec<Kernel>, Vec<ComputePipeline>)> = ways.iter().map(|w| MATRICES.iter().map(w.1).collect::<Vec<_>>()).map(|k| { let p = compiled(&gpu, &k); (k, p) }).collect();
    let binds: Vec<Vec<BindGroup>> = made.iter().map(|(_, pipes)| order.iter().map(|&(m, t)| bind_at(&gpu, &pipes[m], &pos, (&places[m][t].0, places[m][t].1, MATRICES[m].bytes()), &x, &y)).collect()).collect();
    let steps = |c: usize| -> Vec<Step> { order.iter().zip(&binds[c]).map(|(&(m, _), bind)| (&made[c].1[m], bind, made[c].0[m].grid)).collect() };
    let times = races(&gpu, rounds, ways.len(), |enc, c| bench::pass(enc, &steps(c)[..60]), |enc, c| bench::pass(enc, &steps(c)));
    let bytes: usize = MATRICES.iter().map(|m| m.bytes() * m.times).sum();
    println!("{}: {} products of a pass one after another, {bytes} bytes, ms (the median of {} runs, the best)", gpu.name, order.len(), 2 * rounds);
    for (w, t) in ways.iter().zip(&times) {
        println!("  {:<32} {:>7.3} ({:>7.3})  {:>6.1} GB/s  {:+.2}%", w.0, median(t) * 1e3, best(t) * 1e3, bytes as f64 / median(t) / 1e9, 100.0 * (median(t) / median(&times[0]) - 1.0));
    }
}

/// kbench nemo experts: see the module's head.
fn experts(rounds: usize) {
    const STAGES: usize = 28;
    const PICKS: usize = 10;
    const SLOTS: usize = 97;
    const MATRIX: usize = 4_096 * 768 / 32 * 17;
    let gpu = Gpu::new().expect("a GPU");
    let teller = Teller::new();
    let mut random = Rng::new(3);
    let stages: Vec<(Buffer, Buffer)> = (0..STAGES)
        .map(|_| {
            let buffer = gpu.storage((SLOTS * 2 * MATRIX) as u64);
            fill(&gpu, &buffer, MATRIX, 4_096 * 768 / 2, true);
            let mut slots: Vec<usize> = vec![];
            while slots.len() < PICKS {
                let slot = random.next() as usize % SLOTS;
                if !slots.contains(&slot) {
                    slots.push(slot);
                }
            }
            let picked: Vec<u8> = slots.iter().flat_map(|s| [(s * 2 * MATRIX / 16) as u32, 0, 0, 0]).flat_map(|v| v.to_le_bytes()).collect();
            (buffer, gpu.weights(&picked))
        })
        .collect();
    // The definition's sums of the first stage's first pick.
    let (x, acts) = (bench::numbers(768, 1.0, 7), bench::numbers(PICKS * 4_096, 1.0, 9));
    let slot = u32::from_le_bytes(bytes_at(&gpu, &stages[0].1, 0, 4).try_into().unwrap()) as usize * 16;
    let [up, down] = [slot, slot + MATRIX].map(|at| bytes_at(&gpu, &stages[0].0, at, MATRIX));
    let want = [by_definition(4_096, &|r| mxfp4_row(&up, 4_096, 768, r), &x, false), by_definition(768, &|r| mxfp4_row(&down, 768, 4_096, r), &acts[..4_096], false)];
    let z = bench::input(&gpu, &x);
    let (hidden, outs) = (bench::input(&gpu, &acts), gpu.storage((PICKS * 768 * 4) as u64));
    let act = gpu.storage((PICKS * 4_096 * 4) as u64);
    let decode = mxfp4();
    let kernel = |down: bool, shape: &str, last: bool| {
        let lay: Lay = shape.parse().unwrap_or_else(|e| panic!("{e}"));
        let (rows, cols) = if down { (768, 4_096) } else { (4_096, 768) };
        let g = lay.grid(rows);
        let grid = if last { (rows.div_ceil(lay.rows_a_group()) as u32, 1, PICKS as u32) } else { (PICKS as u32, g.1, g.2) };
        Kernel { name: format!("{} {shape}{}", if down { "down" } else { "up" }, if last { ", a pick after another" } else { "" }), source: lay.text(&decode, cols, Of::Picks { at: if down { MATRIX / 16 } else { 0 }, one_input: !down, last }), constants: vec![("ROWS", rows as f64), ("BLOCKS", (cols / 256) as f64)], grid }
    };
    let ups = ["24x1g192", "24x1g96", "24x1g48", "24x1g24", "24x2g192", "8x1", "8x1g32"];
    let downs = ["32x1a1", "32x1a2", "32x1a1g32", "32x1a2g32", "32x1g32", "32x1a1g128", "32x2a1", "32x1"];
    let mut kernels: Vec<Kernel> = vec![];
    for last in [false, true] {
        kernels.extend(ups.iter().map(|s| kernel(false, s, last)));
        kernels.extend(downs.iter().map(|s| kernel(true, s, last)));
    }
    let pipes = compiled(&gpu, &kernels);
    let binds: Vec<Vec<BindGroup>> = kernels
        .iter()
        .zip(&pipes)
        .map(|(kernel, pipe)| stages.iter().map(|(w, picked)| if kernel.name.starts_with('d') { gpu.bind(pipe, &[picked, w, &hidden, &outs]) } else { gpu.bind(pipe, &[picked, w, &z, &act]) }).collect())
        .collect();
    let run = |enc: &mut wgpu::CommandEncoder, c: usize| bench::pass(enc, &binds[c].iter().map(|b| (&pipes[c], b, kernels[c].grid)).collect::<Vec<_>>());
    let times = races(&gpu, rounds, kernels.len(), run, run);
    let bytes = STAGES * PICKS * MATRIX;
    println!("{}: one matrix of each of {PICKS} experts in {STAGES} stages, {bytes} bytes at random places of {:.2} GB; ms (the median of {} runs, the best)", gpu.name, (STAGES * SLOTS * 2 * MATRIX) as f64 / 1e9, 2 * rounds);
    for (c, kernel) in kernels.iter().enumerate() {
        let down = kernel.name.starts_with('d');
        let (out, len) = if down { (&outs, PICKS * 768) } else { (&act, PICKS * 4_096) };
        let got = bench::read_back(&gpu, &[(&pipes[c], &binds[c][0], kernel.grid)], out, len);
        let want = &want[down as usize];
        let registers = teller.as_ref().and_then(|t| t.registers(&kernel.source, &kernel.constants)).unwrap_or_default();
        println!("  {:<34} {:>7.3} ({:>7.3})  {:>6.1} GB/s  {registers:>3} registers  U's definition: {}", kernel.name, median(&times[c]) * 1e3, best(&times[c]) * 1e3, bytes as f64 / median(&times[c]) / 1e9, differing(&got[..want.len()], want));
    }
    super::nemo_experts::by_expert(&gpu, rounds, keyhole_engine::nemo_kernels::products::Weights::Mxfp4);
}

/// A kernel's SPIR-V as wgpu has it from naga, and with `held` every operation on floats decorated NoContraction: an
/// addition, subtraction, multiplication, division, negation, a vector times a number, a dot product, and Fma. With
/// `denormals`, the module asks that floats below the smallest normal one be kept (DenormPreserve).
fn spirv(source: &str, constants: &Constants, held: bool, denormals: bool) -> Vec<u32> {
    use naga::proc::BoundsCheckPolicy::Unchecked;
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("a valid module");
    let constants: HashMap<String, f64> = constants.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    let (module, info) = naga::back::pipeline_constants::process_overrides(&module, &info, &constants).expect("the constants");
    let options = naga::back::spv::Options {
        lang_version: (1, 0),
        bounds_check_policies: naga::proc::BoundsCheckPolicies { index: Unchecked, buffer: Unchecked, image_load: Unchecked, binding_array: Unchecked },
        zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None,
        ..Default::default()
    };
    let stage = naga::back::spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&stage)).expect("SPIR-V");
    const DECORATE: u32 = 71;
    const NO_CONTRACTION: u32 = 42;
    const CAPABILITY: u32 = 17;
    const ENTRY: u32 = 15;
    let (mut marks, mut first, mut at) = (vec![], None, 5);
    let (mut capabilities, mut entry) = (5, (5, 0)); // where the capabilities end, and the entry point's line, and its function
    while at < words.len() {
        let (op, len) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        if op == CAPABILITY {
            capabilities = at + len;
        } else if op == ENTRY {
            entry = (at + len, words[at + 2]);
        }
        if first.is_none() && [DECORATE, DECORATE + 1].contains(&op) {
            first = Some(at);
        }
        // OpExtInst's fourth word is the instruction's number in GLSL.std.450, the one set naga imports: 50 is Fma.
        if [127, 129, 131, 133, 136, 142, 148].contains(&op) || (op == 12 && words[at + 4] == 50) {
            marks.extend([3 << 16 | DECORATE, words[at + 2], NO_CONTRACTION]);
        }
        at += len;
    }
    let first = first.expect("a module with decorations");
    let marks = if held { marks } else { vec![] };
    if !denormals {
        return [&words[..first], &marks, &words[first..]].concat();
    }
    // OpCapability DenormPreserve, OpExtension "SPV_KHR_float_controls", OpExecutionMode main DenormPreserve 32.
    let mut name = b"SPV_KHR_float_controls".to_vec();
    name.resize(name.len() / 4 * 4 + 4, 0);
    let mut asked = vec![2 << 16 | CAPABILITY, 4464, (1 + name.len() as u32 / 4) << 16 | 10];
    asked.extend(name.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
    [&words[..capabilities], &asked, &words[capabilities..entry.0], &[4 << 16 | 16, entry.1, 4459, 32], &words[entry.0..first], &marks, &words[first..]].concat()
}

/// kbench nemo held: see the module's head.
fn held(rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&pos, 0, &k::pos(0, 1));
    let pool = gpu.storage(1 << 30);
    println!("{}: us a product (the median of {} runs, the best)", gpu.name, 2 * rounds);
    for (m, shape) in [(&MATRICES[0], MATRICES[0].u), (&MATRICES[0], "plain"), (&MATRICES[3], MATRICES[3].u), (&MATRICES[5], MATRICES[5].u)] {
        let (bytes, stride) = (m.bytes(), m.bytes().next_multiple_of(256));
        fill(&gpu, &pool, stride, m.rows * m.cols, false);
        let copies = pool.size() as usize / stride;
        let x = [bench::numbers(m.cols, 1.0, 7), bench::extreme(m.cols, 11)];
        let xs = x.each_ref().map(|x| bench::input(&gpu, x));
        let y = gpu.storage(m.rows as u64 * 4);
        let kernel = in_u(m.rows, m.cols, shape).expect("the shape");
        let words = [(false, false), (true, false), (true, true)].map(|(held, denormals)| spirv(&kernel.source, &kernel.constants, held, denormals));
        let marked = (words[1].len() - words[0].len()) / 3;
        let uniform = [true, false, false, false];
        let pipes = [gpu.kernel_as(&kernel.source, &kernel.constants, false), gpu.spirv_kernel(&words[0], &uniform), gpu.spirv_kernel(&words[1], &uniform), gpu.spirv_kernel(&words[2], &uniform)];
        let binds: Vec<Vec<BindGroup>> = pipes.iter().map(|p| (0..copies).map(|c| bind_at(&gpu, p, &pos, (&pool, c * stride, bytes), &xs[0], &y)).collect()).collect();
        let run = |enc: &mut wgpu::CommandEncoder, c: usize, of: std::ops::Range<usize>| bench::pass(enc, &of.map(|i| (&pipes[c], &binds[c][i], kernel.grid)).collect::<Vec<_>>());
        let times = races(&gpu, rounds, pipes.len(), |enc, c| run(enc, c, copies / 2..copies), |enc, c| run(enc, c, 0..copies / 2));
        let matrix = bytes_at(&gpu, &pool, 0, bytes);
        let want = [(0, false), (1, false), (1, true)].map(|(i, flushed)| by_definition(m.rows, &|r| q8_row(&matrix, m.rows, m.cols, r), &x[i], flushed));
        println!("{} x {}, {}, {marked} operations decorated", m.rows, m.cols, kernel.name);
        for (c, what) in ["WGSL through wgpu", "naga's SPIR-V as it is", "with NoContraction", "and DenormPreserve"].iter().enumerate() {
            let got = [0, 1].map(|i| bench::read_back(&gpu, &[(&pipes[c], &bind_at(&gpu, &pipes[c], &pos, (&pool, 0, bytes), &xs[i], &y), kernel.grid)], &y, m.rows));
            let one = |t: f64| t / (copies / 2) as f64 * 1e6;
            println!("  {what:<28} {:>8.2} ({:>8.2})  {}", one(median(&times[c])), one(best(&times[c])), against(&got, &want));
        }
    }
}

/// Copies of a matrix in one of ggml's packings, `stride` bytes apart: random codes, and scales as `fill`'s.
pub(super) fn fill_packed(gpu: &Gpu, buffer: &Buffer, stride: usize, kq: Kq, rows: usize, cols: usize) {
    let (all, blocks) = (kk::vram_bytes(kq, rows, cols), rows * cols / 256);
    match kq {
        // Of a block's nine vec4 the first word is d and dmin.
        Kq::Q4k => (0..buffer.size() as usize / stride).for_each(|c| {
            let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ c as u64;
            let mut next = || {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 32) as u32
            };
            let one: Vec<u8> = (0..blocks).flat_map(|_| std::array::from_fn::<u32, 36, _>(|i| if i == 0 { 0x0c00_1400 + (next() & 0x03ff_03ff) } else { next() })).flat_map(u32::to_le_bytes).collect();
            gpu.load(buffer, (c * stride) as u64, &one);
        }),
        // The last area is the blocks' scales: 16, 8 or 2 bytes a block.
        Kq::Iq3s => fill(gpu, buffer, stride, all - blocks * 16, false),
        Kq::Iq4xs | Kq::Iq1m => fill(gpu, buffer, stride, all - (blocks * 8).next_multiple_of(16), false),
        _ => fill(gpu, buffer, stride, all - (blocks * 2).next_multiple_of(16), false),
    }
}

/// A product that `many` times: the matrix, and how often a pass has it.
type Timed = (keyhole_engine::nemo_kernels::products::Weights, (usize, usize, usize));

/// The products of a written pass as a list of a file's tensors has them ("NAME: PACKING" a line, the makers' form), each tensor
/// a product of its own.
fn of_a_list(path: &str) -> Vec<Timed> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut all: Vec<Timed> = vec![];
    for line in text.lines().filter(|l| l.starts_with("blk.") || l.starts_with("output.")) {
        let (name, kind) = line.split_once(": ").expect("NAME: PACKING");
        let attention = text.contains(&format!("{}.indexer.", name.split('.').take(2).collect::<Vec<_>>().join(".")));
        let (rows, cols) = match name.trim_start_matches("blk.").trim_start_matches(|c: char| c.is_ascii_digit()).trim_start_matches('.').trim_end_matches(".weight") {
            "output" => (262_144, 3_072),
            "attn_q" => (if attention { 4_096 } else { 3_072 }, 3_072),
            "attn_k" if !attention => (9_216, 3_072),
            "attn_v" if !attention => (4_608, 3_072),
            "attn_k" | "attn_v" => (256, 3_072),
            "indexer.attn_k" => (128, 3_072),
            "indexer.attn_q_b" => (512, 3_072),
            "attn_gate" => (1_536, 3_072),
            "ssm_alpha" => (72, 3_072),
            "ssm_beta" => (24, 3_072),
            "attn_output" => (3_072, if attention { 4_096 } else { 1_536 }),
            "ffn_up_shexp" => (4_096, 3_072),
            "ffn_down_shexp" => (3_072, 4_096),
            "ffn_latent_down" => (768, 3_072),
            "ffn_latent_up" => (3_072, 768),
            "ffn_up" => (12_288, 3_072),
            "ffn_down" => (3_072, 12_288),
            _ => continue,
        };
        let weights = kind.trim().parse().unwrap_or_else(|e| panic!("{name}: {e}"));
        match all.iter_mut().find(|m| m.0 == weights && (m.1.0, m.1.1) == (rows, cols)) {
            Some(m) => m.1.2 += 1,
            None => all.push((weights, (rows, cols, 1))),
        }
    }
    all.sort_by_key(|m| (m.0.to_string(), m.1));
    all
}

/// kbench nemo joint: the input products of the DeltaProduct blocks of a file's list, a block's six matrices in one dispatch and in one
/// each, us.
fn joint(rounds: usize, file: &str, counts: &[usize], asked: &[String]) {
    use keyhole_engine::nemo_kernels::products::{self, End, Part, Shape, Weights};
    let gpu = Gpu::new().expect("a GPU");
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}"));
    let kind = |name: &str| text.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(": ")).map(|k| k.trim().parse::<Weights>().unwrap_or_else(|e| panic!("{name}: {e}")));
    let blocks: Vec<Vec<Part>> = (0..40)
        .filter(|b| kind(&format!("blk.{b}.ssm_alpha.weight")).is_some())
        .map(|b| {
            let (mut at, mut first) = (0, 0);
            [("attn_q", 3_072), ("attn_k", 9_216), ("attn_v", 4_608), ("attn_gate", 1_536), ("ssm_alpha", 72), ("ssm_beta", 24)]
                .map(|(name, rows)| {
                    let weights = kind(&format!("blk.{b}.{name}.weight")).expect("a tensor of the block");
                    let part = Part { weights, rows, at, first };
                    at += products::bytes(weights, rows, 3_072).next_multiple_of(256);
                    first += rows;
                    part
                })
                .to_vec()
        })
        .collect();
    let all = 18_528;
    let bytes: Vec<usize> = blocks.iter().map(|b| b.last().map(|p| p.at + products::bytes(p.weights, p.rows, 3_072)).unwrap()).collect();
    let buffers: Vec<Buffer> = blocks
        .iter()
        .zip(&bytes)
        .map(|(b, &bytes)| {
            let all = gpu.storage(bytes.next_multiple_of(256) as u64);
            for p in b {
                let one = gpu.storage(products::bytes(p.weights, p.rows, 3_072) as u64);
                match p.weights {
                    Weights::Kq(kq) => fill_packed(&gpu, &one, one.size() as usize, kq, p.rows, 3_072),
                    _ => gpu.load(&one, 0, &bench::numbers(p.rows * 3_072, 0.05, 5).iter().flat_map(|v| [v.to_bits().to_le_bytes()[2], v.to_bits().to_le_bytes()[3]]).collect::<Vec<u8>>()),
                }
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(&one, 0, &all, p.at as u64, one.size());
                gpu.queue.submit([enc.finish()]);
            }
            all
        })
        .collect();
    let most = *counts.iter().max().unwrap();
    let (x, y) = (bench::input(&gpu, &bench::numbers(3_072 * most, 1.0, 7)), gpu.storage((all * most * 4) as u64));
    println!("{} blocks, {} bytes, at 540 GB/s {:.1} us", blocks.len(), bytes.iter().sum::<usize>(), bytes.iter().sum::<usize>() as f64 / 540e3);
    for &count in counts {
        gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
        let make = |kernel: keyhole_engine::nemo_kernels::Kernel| keyhole_engine::precise::kernel(&gpu, &kernel.text, &kernel.constants, &kernel.access);
        let mut ways: Vec<(String, Vec<(ComputePipeline, BindGroup, Grid)>)> = vec![];
        for name in asked {
            let shape: Shape = name.parse().unwrap_or_else(|e| panic!("{e}"));
            let steps = blocks.iter().zip(&buffers).zip(&bytes).map(|((parts, w), &bytes)| {
                let pipe = make(products::joint(parts, 3_072, all, shape));
                let bind = bind_at(&gpu, &pipe, &pos, (w, 0, bytes), &x, &y);
                (pipe, bind, products::joint_groups(parts, count, shape).into())
            });
            ways.push((format!("joint {name}"), steps.collect()));
        }
        let mut apart = vec![];
        for (parts, w) in blocks.iter().zip(&buffers) {
            for p in parts {
                let shape = products::shape(p.weights, p.rows, 3_072, count);
                let pipe = make(products::part(p.weights, p.rows, 3_072, End::Plain, shape, p.first, all));
                let bind = bind_at(&gpu, &pipe, &pos, (w, p.at, products::bytes(p.weights, p.rows, 3_072)), &x, &y);
                apart.push((pipe, bind, products::groups(p.rows, count, shape).into()));
            }
        }
        ways.push(("each its own".to_string(), apart));
        let run = |enc: &mut wgpu::CommandEncoder, c: usize| bench::pass(enc, &ways[c].1.iter().map(|s| (&s.0, &s.1, s.2)).collect::<Vec<_>>());
        let times = races(&gpu, rounds, ways.len(), run, run);
        let mut want = vec![];
        for (c, (name, steps)) in ways.iter().enumerate() {
            let each = steps.len() / blocks.len();
            let got: Vec<Vec<u32>> = steps.chunks(each).map(|own| bench::read_back(&gpu, &own.iter().map(|s| (&s.0, &s.1, s.2)).collect::<Vec<_>>(), &y, all * count)).collect();
            if c == 0 {
                want = got.clone();
            }
            println!("  {count} positions, {name:<30} {:>8.1} ({:>8.1}) {}", median(&times[c]) * 1e6, best(&times[c]) * 1e6, if got == want { "" } else { "OTHER BITS" });
        }
    }
}

/// kbench nemo many: see the module's head.
fn many(rounds: usize, only: &[(usize, usize)], packings: &[String], file: Option<&str>, counts: &[usize], asked: &[String]) {
    use keyhole_engine::nemo_kernels::products::{self, End, Shape, Weights};
    let gpu = Gpu::new().expect("a GPU");
    let teller = Teller::new();
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let list = [(18_528, 3_072, 32), (3_072, 1_536, 32), (4_096, 3_072, 28), (3_072, 4_096, 36), (768, 3_072, 28), (3_072, 768, 28), (4_736, 3_072, 8), (12_288, 3_072, 4), (3_072, 12_288, 4), (512, 3_072, 8), (262_144, 3_072, 1)].map(|m| (Weights::Q8, m)).into_iter().chain([(Weights::Bf16, (512, 3_072, 28))]);
    let list: Vec<Timed> = match file {
        Some(file) => of_a_list(file).into_iter().filter(|m| packings.is_empty() || packings.contains(&m.0.to_string())).collect(),
        None if packings.is_empty() => list.collect(),
        None => packings
            .iter()
            .flat_map(|p| {
                let weights: Weights = p.parse().unwrap_or_else(|e| panic!("{e}"));
                let sizes = [(262_144, 3_072), (9_216, 3_072), (4_608, 3_072), (3_072, 3_072), (1_536, 3_072), (3_072, 1_536), (4_096, 3_072), (3_072, 4_096)];
                let sizes = if only.is_empty() { sizes.to_vec() } else { only.to_vec() };
                sizes.into_iter().map(move |(r, c)| (weights, (r, c, 1)))
            })
            .collect(),
    };
    let mut sums = vec![vec![0.0; asked.len() + 2]; counts.len()];
    let most = *counts.iter().max().unwrap();
    let mut floor = 0.0;
    for (weights, (rows, cols, times)) in list.into_iter().filter(|(_, m)| only.is_empty() || only.contains(&(m.0, m.1))) {
        let longest = if rows == 262_144 { 16 } else { most }; // the output's rows are asked for no more
        let counts: Vec<(usize, usize)> = counts.iter().copied().enumerate().filter(|c| c.1 <= longest).collect();
        let bytes = products::bytes(weights, rows, cols);
        let stride = bytes.next_multiple_of(256);
        let copies = ((512 << 20) / stride).clamp(2, 128);
        floor += times as f64 * bytes as f64 / 540e9;
        let w = gpu.storage((copies * stride) as u64);
        if weights == Weights::Q8 {
            fill(&gpu, &w, stride, rows * cols, false);
        } else if let Weights::Kq(kq) = weights {
            fill_packed(&gpu, &w, stride, kq, rows, cols);
        } else {
            let one: Vec<u8> = bench::numbers(rows * cols, 0.05, 5).iter().flat_map(|v| [v.to_bits().to_le_bytes()[2], v.to_bits().to_le_bytes()[3]]).collect();
            (0..copies).for_each(|c| gpu.load(&w, (c * stride) as u64, &one));
        }
        let x = bench::input(&gpu, &bench::numbers(cols * longest, 1.0, 7));
        let y = gpu.storage((rows * longest * 4) as u64);
        let end = if [4_096, 12_288].contains(&rows) { End::Phi } else { End::Plain };
        let kernels: Vec<(keyhole_engine::nemo_kernels::Kernel, Shape)> = asked.iter().map(|s| {
            let shape: Shape = s.parse().unwrap_or_else(|e| panic!("{e}"));
            (products::product(weights, rows, cols, end, shape), shape)
        }).collect();
        let pipes: Vec<ComputePipeline> = std::thread::scope(|s| kernels.iter().map(|k| s.spawn(|| keyhole_engine::precise::kernel(&gpu, &k.0.text, &k.0.constants, &k.0.access))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
        let binds: Vec<Vec<BindGroup>> = pipes.iter().map(|p| (0..copies).map(|c| bind_at(&gpu, p, &pos, (&w, c * stride, bytes), &x, &y)).collect()).collect();
        let mut cells = vec![vec![]; kernels.len()];
        for &(n, count) in &counts {
            gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
            let used = if count > 128 { copies.min(8) } else { copies };
            let grid = |c: usize| products::groups(rows, count, kernels[c].1).into();
            let run = |enc: &mut wgpu::CommandEncoder, c: usize, i: usize| bench::pass(enc, &(i * used / 2..(i + 1) * used / 2).map(|i| (&pipes[c], &binds[c][i], grid(c))).collect::<Vec<_>>());
            let all = races(&gpu, rounds, pipes.len(), |enc, c| run(enc, c, 1), |enc, c| run(enc, c, 0));
            let mut want = vec![];
            let mut fastest = f64::MAX;
            for c in 0..kernels.len() {
                let t = median(&all[c]) / (used / 2) as f64;
                let got = bench::read_back(&gpu, &[(&pipes[c], &binds[c][0], grid(c))], &y, rows * count);
                if c == 0 {
                    want = got.clone();
                }
                fastest = fastest.min(t);
                cells[c].push(format!("{:>9.1} {:>5.2}{}", t * 1e6, (rows * cols * count) as f64 / t / 1e12, if got == want { " " } else { "!" }));
                sums[n][c] += t * times as f64;
                if kernels[c].1 == products::shape(weights, rows, cols, count) {
                    sums[n][asked.len()] += t * times as f64;
                }
            }
            sums[n][asked.len() + 1] += fastest * times as f64;
            if !kernels.iter().any(|k| k.1 == products::shape(weights, rows, cols, count)) {
                sums[n][asked.len()] = f64::NAN; // the shape chosen was not among those asked for
            }
        }
        println!("{weights} {rows} x {cols}, {times} times, {bytes} bytes, at 540 GB/s {:.1} us; us and T multiply-adds a second for {:?} positions", bytes as f64 / 540e3, counts.iter().map(|c| c.1).collect::<Vec<_>>());
        for (c, kernel) in kernels.iter().enumerate() {
            let told = teller.as_ref().and_then(|t| t.told(&kernel.0.text, &kernel.0.constants).ok()).map(|(ms, wave, said)| format!("{wave} threads, {} registers, compiled in {ms:.0} ms", said.iter().find(|s| s.0 == "numUsedVgprs").map_or("", |s| &s.1)));
            println!("  {:<18}{}  {}", asked[c], cells[c].concat(), told.unwrap_or_default());
        }
    }
    println!("a pass's products, ms; their bytes at 540 GB/s {:.3}", floor * 1e3);
    for c in 0..asked.len() + 2 {
        println!("  {:<18}{}", asked.get(c).map_or(["chosen", "fastest"][c.max(asked.len()) - asked.len()], |a| a.as_str()), sums.iter().map(|s| format!("{:>16.3}", s[c] * 1e3)).collect::<String>());
    }
}

/// kbench nemo ...: see the module's head.
pub fn nemo(args: &[String]) {
    let rounds = args.iter().find_map(|a| a.parse::<usize>().ok());
    let sizes: Vec<(usize, usize)> = args.iter().find_map(|a| a.strip_prefix("only=")).map_or(vec![], |all| all.split(',').map(|o| o.split_once('x').and_then(|(r, c)| Some((r.parse().ok()?, c.parse().ok()?))).expect("only=ROWSxCOLS")).collect());
    let only = sizes.first().copied();
    let asked: Vec<String> = args.iter().filter(|a| a.starts_with("s=") || a.starts_with("u=")).cloned().collect();
    match args.first().map(|a| a.as_str()) {
        Some("order") => order(rounds.unwrap_or(3), only, args.iter().any(|a| a == "quick"), &asked),
        Some("pass") => pass(rounds.unwrap_or(9)),
        Some("experts") => experts(rounds.unwrap_or(5)),
        Some("held") => held(rounds.unwrap_or(9)),
        Some("direct") => crate::nemo_direct::direct(rounds.unwrap_or(5)),
        Some("token") => crate::nemo_token::token(&args[1..]),
        Some("delta") => crate::nemo_delta::delta(&args[1..]),
        Some("attention") => crate::nemo_attention::attention(&args[1..]),
        Some("streams") => crate::nemo_streams::streams(&args[1..]),
        Some("head") => crate::nemo_head::head(&args[1..]),
        Some("holds") => crate::nemo_kernels::holds(&args[1..]),
        Some("kernels") => crate::nemo_kernels::kernels(&args[1..]),
        Some("helpings") => {
            let gpu = Gpu::new().expect("a GPU");
            for name in args.iter().find_map(|a| a.strip_prefix("packings=")).unwrap_or("MXFP4").split(',') {
                println!("{name}");
                crate::nemo_experts::by_expert(&gpu, rounds.unwrap_or(3), name.parse().unwrap_or_else(|e| panic!("{e}")));
            }
        }
        Some("slots") => {
            let list = |of: &str| args.iter().find_map(|a| a.strip_prefix(of)).map(|l| l.split(',').map(str::to_string).collect::<Vec<_>>());
            crate::nemo_experts::slots(rounds.unwrap_or(3), &list("packings=").expect("packings="), &list("counts=").unwrap_or(["1", "2", "4"].map(String::from).to_vec()).iter().map(|c| c.parse().unwrap()).collect::<Vec<_>>(), &list("shapes=").expect("shapes="))
        }
        Some("joint") => {
            let counts = args.iter().find_map(|a| a.strip_prefix("counts=")).unwrap_or("1,2,3,4").split(',').map(|c| c.parse().unwrap()).collect::<Vec<_>>();
            joint(rounds.unwrap_or(5), args.iter().find_map(|a| a.strip_prefix("file=")).expect("file=LIST"), &counts, &args.iter().find_map(|a| a.strip_prefix("shapes=")).unwrap_or("row,1t1x1").split(',').map(str::to_string).collect::<Vec<_>>())
        }
        Some("many") => {
            let list = |of: &str| args.iter().find_map(|a| a.strip_prefix(of)).map(|l| l.split(',').map(str::to_string).collect::<Vec<_>>());
            many(rounds.unwrap_or(3), &sizes, &list("packings=").unwrap_or_default(), args.iter().find_map(|a| a.strip_prefix("file=")), &list("counts=").unwrap_or(["4", "12", "32", "1024"].map(String::from).to_vec()).iter().map(|c| c.parse().unwrap()).collect::<Vec<_>>(), &list("shapes=").unwrap_or(["8x4", "m8", "m16", "m16a"].map(String::from).to_vec()))
        }
        _ => panic!("kbench nemo order | pass | experts | held | many | joint | slots | helpings | token | delta | streams | head | direct"),
    }
}
