//! A matrix times each position's vector, in order U: Q8_0, BF16 and F32 matrices of the fixed weights, and with the
//! activation at the end where a feed-forward part's first matrix is meant. The kernels of the experts in VRAM
//! (`super::experts`) are the same text around another place of the matrix and its vector.
//!
//! For one position a workgroup is 32 threads and one row, a thread a sum of order U (`ROW`), and mostly so for the two to four of a
//! written pass: the groups of a row's positions run side by side and find the row in the card's cache. For a few it is 64 threads,
//! two halves of 32 (`PRODUCT`): each half takes R rows, the workgroup T positions; it decodes a unit once for T positions
//! and reads an input once for R rows, and each row and position gets `ROW`'s operations in their order. For more still a
//! thread is a row for up to 16 positions (`many`), which on an RX 7900 GRE is two to ten times as fast at 1,024 positions.
//!
//! ggml's packings of blocks of 256 weights have decode steps of their own (`packed`) and a shape more (`teams`). Several matrices with
//! the same vectors, each in its packing, go in one dispatch (`joint`).

use super::{Access, Kernel, POS};
use crate::functions;
use crate::kquant_kernels as kk;
use crate::kquants::Kq;
use crate::lanes::{Kind, Matrix, product_all};
use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

mod packed;

/// A matrix's packing, laid out in VRAM with all codes first: Q8_0 32 bytes a unit of 32 weights, then the units' half
/// floats; MXFP4 16 bytes a unit, then the units' exponent bytes; BF16 and F32 as the file has them; ggml's packings of
/// blocks of 256 weights as `kquant_kernels::pack` lays them out, a unit an eighth of a block.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Weights {
    Q8,
    Mxfp4,
    Bf16,
    F32,
    Kq(Kq),
}

impl Weights {
    pub(crate) fn kind(self) -> Kind {
        match self {
            Weights::Q8 => Kind::Q8,
            Weights::Mxfp4 => Kind::Mxfp4,
            Weights::Bf16 => Kind::Bf16,
            Weights::F32 => Kind::F32,
            Weights::Kq(kq) => Kind::Kq(kq),
        }
    }

    /// The decode step: `unit(m, r, u)`, unit u of row r of the matrix that begins at vec4 m of `w`, and `weights(n, v)`, its
    /// weights 4 v to 4 v + 3, exact (Q4_K's rounded once).
    fn step(self) -> Cow<'static, str> {
        match self {
            Weights::Q8 => Q8.into(),
            Weights::Mxfp4 => MXFP4.into(),
            Weights::Bf16 => BF16.into(),
            Weights::F32 => F32.into(),
            Weights::Kq(kq) => match packed::packed(kq) {
                Some(own) => own.step.into(),
                None => {
                    assert!(in_a_row(kq), "{}: a unit here is 32 weights in a row", kq.name());
                    let step = kk::decode(kq).replace("fn unit(", "fn unit_of(");
                    format!("{step}\nfn unit(m: u32, r: u32, u: u32) -> Unit {{\n    return unit_of(m, ROWS, UNITS / 8u, r, u);\n}}\n").into()
                }
            },
        }
    }

    /// The table that the decode step looks into, if it has one.
    fn table(self) -> Option<packed::Table> {
        match self {
            Weights::Kq(kq) => packed::packed(kq)?.table,
            _ => None,
        }
    }

    /// The levels of a decode step in workgroup memory: their declaration, and the statements with which the first thread writes
    /// them. AMD's driver makes each look into a constant array a load from memory, which waits for the weights' loads before it.
    fn levels(self) -> [&'static str; 2] {
        match self {
            Weights::Mxfp4 => ["var<workgroup> levels: array<f32, 16>;\n", LEVELS_HERE],
            Weights::Kq(Kq::Iq4xs) => ["var<workgroup> nl: array<f32, 16>;\n", NL_HERE],
            _ => [""; 2],
        }
    }

    /// The whole decode for a kernel in a shape, for a matrix alone or, `joint`, one of several.
    fn decode(self, shape: Shape, joint: bool) -> Decode {
        let [declared, filled] = self.levels().map(str::to_string);
        let mut all = Decode { declared: vec![declared], step: self.step().into(), filled };
        if let Weights::Kq(_) = self {
            all.declared.push(packed::SHARED.into());
        }
        if let Some(table) = self.table() {
            all.declared.push(table.constant());
            let mut name = table.name.clone();
            if shape.has_the_grid() && !joint {
                all.declared.push(table.declared());
                all.filled += &table.written(shape.threads(32));
                name = "grid".into();
            }
            all.step = all.step.replace("GRID[", &format!("{name}["));
        }
        all
    }
}

/// Whether a unit of Qwen4's decode step is 32 weights in a row, as order U has them.
fn in_a_row(kq: Kq) -> bool {
    (0..8).all(|v| kk::from_first(kq, v) == v)
}

/// A decode step with what it needs around it.
struct Decode {
    /// Declarations that kernels of several matrices have once.
    declared: Vec<String>,
    /// `Unit`, `unit` and `weights`.
    step: String,
    /// The statements that write what it has in workgroup memory.
    filled: String,
}

/// The teams of a workgroup from which on it has a packing's grid in its own memory: fewer write it for too few rows.
const TABLE_HERE: usize = 8;

/// Its name, as ggml's.
impl fmt::Display for Weights {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Weights::Q8 => "Q8_0",
            Weights::Mxfp4 => "MXFP4",
            Weights::Bf16 => "BF16",
            Weights::F32 => "F32",
            Weights::Kq(kq) => kq.name(),
        })
    }
}

impl FromStr for Weights {
    type Err = String;

    fn from_str(name: &str) -> Result<Weights, String> {
        let plain = [Weights::Q8, Weights::Mxfp4, Weights::Bf16, Weights::F32].into_iter();
        let computed = Kq::ALL.into_iter().filter(|kq| *kq != Kq::Mxfp4 && (packed::packed(*kq).is_some() || in_a_row(*kq)));
        plain.chain(computed.map(Weights::Kq)).find(|w| w.to_string() == name).ok_or_else(|| format!("{name}: no packing that these products compute"))
    }
}

/// What becomes of a row's sum.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum End {
    Plain,
    /// `phi` of it: a hidden value of a feed-forward part.
    Phi,
}

/// How a workgroup divides a product; the same bits in every shape.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Shape {
    /// One row for one position.
    Row,
    /// Two halves of so many rows each, for so many positions.
    Halves(usize, usize),
    /// 64 rows, a thread a row for so many positions. With `ahead` a thread asks for units of a sum before it uses the
    /// first, for all of them or in long rows for two at a time (`many`): slower where the matrix comes from the card's memory, faster
    /// where its cache still has it for the next positions.
    Many { positions: usize, ahead: bool },
    /// So many teams of 32 threads, each of them so many rows for so many positions, a thread a sum of order U and all units asked for
    /// at once.
    Teams { teams: usize, rows: usize, positions: usize },
}

impl Shape {
    /// The rows of the matrix a workgroup takes.
    pub fn rows(self) -> usize {
        match self {
            Shape::Row => 1,
            Shape::Halves(rows, _) => 2 * rows,
            Shape::Many { .. } => 64,
            Shape::Teams { teams, rows, .. } => teams * rows,
        }
    }

    /// The positions a workgroup takes.
    pub fn positions(self) -> usize {
        match self {
            Shape::Row => 1,
            Shape::Halves(_, positions) | Shape::Many { positions, .. } | Shape::Teams { positions, .. } => positions,
        }
    }

    /// A workgroup's threads.
    fn threads(self, cols: usize) -> usize {
        match self {
            Shape::Row => 32,
            Shape::Halves(..) => 64,
            Shape::Teams { teams, .. } => 32 * teams,
            Shape::Many { .. } => 64 * parts(cols / 32),
        }
    }

    /// Whether a workgroup has the grid of a packing in its own memory.
    fn has_the_grid(self) -> bool {
        matches!(self, Shape::Teams { teams: TABLE_HERE.., .. })
    }

    /// A workgroup's threads and the bytes of its shared memory, for rows of `cols` weights in this packing: its sums, and what the
    /// decode step has there.
    fn takes(self, weights: Weights, cols: usize) -> (usize, usize) {
        let sums = match self {
            Shape::Row => 32,
            Shape::Halves(rows, positions) => 64 * rows * positions,
            Shape::Teams { teams, rows, positions } => 32 * teams * (rows / squads(cols / 32, rows)) * positions,
            Shape::Many { positions, .. } => 64 * (parts(cols / 32) - 1) * round(cols / 32, positions),
        };
        let levels = if weights.levels()[0].is_empty() { 0 } else { 4 * 16 };
        let grid = if self.has_the_grid() { weights.table().map_or(0, |t| t.bytes()) } else { 0 };
        (self.threads(cols), 4 * sums + levels + grid)
    }

    /// Whether a card of these limits can run it for rows of `cols` weights in this packing.
    pub fn fits(self, weights: Weights, cols: usize, limits: &wgpu::Limits) -> bool {
        let (threads, bytes) = self.takes(weights, cols);
        threads <= limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) as usize && bytes <= limits.max_compute_workgroup_storage_size as usize
    }
}

/// `row`; `8x4`, a half's rows and positions; `4t2x3`, four teams of two rows and three positions; `m16`, `Many`'s positions, and `m16a` with `ahead`.
impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Shape::Row => write!(f, "row"),
            Shape::Halves(rows, positions) => write!(f, "{rows}x{positions}"),
            Shape::Teams { teams, rows, positions } => write!(f, "{teams}t{rows}x{positions}"),
            Shape::Many { positions, ahead } => write!(f, "m{positions}{}", if *ahead { "a" } else { "" }),
        }
    }
}

impl FromStr for Shape {
    type Err = String;

    fn from_str(text: &str) -> Result<Shape, String> {
        let count = |t: &str| t.parse::<usize>().ok().filter(|n| (1..=32).contains(n));
        let teams = |t: &str| {
            let (teams, (rows, positions)) = t.split_once('t').and_then(|(teams, own)| Some((teams, own.split_once('x')?)))?;
            let (teams, rows, positions) = (count(teams)?, count(rows)?, count(positions)?);
            (rows * positions <= 32).then_some(Shape::Teams { teams, rows, positions })
        };
        let shape = match (text.strip_prefix('m'), text.split_once('x')) {
            _ if text == "row" => Some(Shape::Row),
            _ if text.contains('t') => teams(text),
            (Some(t), _) => count(t.strip_suffix('a').unwrap_or(t)).map(|positions| Shape::Many { positions, ahead: t.ends_with('a') }),
            (_, Some((rows, positions))) => count(rows).zip(count(positions)).filter(|(r, t)| r * t <= 32).map(|(r, t)| Shape::Halves(r, t)),
            _ => None,
        };
        shape.ok_or_else(|| format!("{text}: a shape is row, ROWSxPOSITIONS of a half (32 sums at most), TEAMStROWSxPOSITIONS, or mPOSITIONS (32 at most), with an a behind it for its units asked for ahead"))
    }
}

/// The shape for `rows` rows of `cols` weights and a run of `count` positions, the fastest or near it on an RX 7900 GRE. All of
/// a pass's products (`kbench nemo many`), ms, first for a written pass:
///
/// | positions | 1 | 2 | 3 | 4 |
/// |---|---|---|---|---|
/// | `Row` | 8.34 | 8.56 | 8.90 | 10.10 |
/// | `Halves(8, 4)` | 11.30 | 11.38 | 11.50 | 11.75 |
/// | `Many` of 8 | 13.47 | 13.63 | 13.79 | 13.72 |
/// | each matrix its fastest | 8.34 | 8.54 | 8.88 | 9.45 |
///
/// (A row a workgroup for 2, 3 or 4 positions at once, their sums side by side in a thread, took 8.83, 9.41 and 11.06.) For four, `Row`
/// took 129, 87 and 1,839 us on 18,528, 12,288 and 262,144 rows of 3,072 weights where `Halves` took 123, 84 and 1,575, and on
/// 3,072 rows of 4,096 weights 31.6 where `Many` took 34.7, 30.9 for 28.4 on 4,096 of 3,072 and 107 for 124 on 3,072 of 12,288. And for more:
///
/// | positions | 4 | 8 | 12 | 16 | 32 | 64 | 128 | 1,024 |
/// |---|---|---|---|---|---|---|---|---|
/// | `Halves(8, 4)` | 11.7 | 12.7 | 14.6 | 16.8 | 25.3 | 64.9 | 145.2 | 1,866 |
/// | `Many` of 8 | 13.8 | 14.2 | 23.5 | 24.0 | 34.6 | 67.2 | 130.8 | 937 |
/// | `Many` of 16 | 11.3 | 11.9 | 13.0 | 13.3 | 17.9 | 32.1 | 59.0 | 454 |
/// | and `ahead` | 15.1 | 15.4 | 15.3 | 15.3 | 18.9 | 30.8 | 53.5 | 378 |
/// | as chosen here | 9.5 | 10.9 | 12.5 | 13.3 | 17.9 | 30.8 | 53.5 | 378 |
/// | each matrix its fastest | 9.5 | 10.5 | 12.1 | 12.8 | 17.3 | 30.5 | 53.5 | 378 |
///
/// The last column was measured before long rows and large matrices were read as `walk` and `side_by_side` say, which take some 7% off it.
/// All of this is of Q8_0, BF16 and F32 matrices; ggml's packings have shapes of their own (`packed_shape`).
pub fn shape(weights: Weights, rows: usize, cols: usize, count: usize) -> Shape {
    if let Weights::Kq(kq) = weights {
        return packed_shape(kq, rows, cols, count);
    }
    match count {
        1..=3 => Shape::Row,
        4 if rows < 1024 || cols >= 4096 => Shape::Row,
        4 if rows < 8192 => Shape::Many { positions: 8, ahead: false },
        4..16 if cols == 3072 => Shape::Halves(8, 4),
        4..=8 => Shape::Many { positions: 8, ahead: false },
        9..64 => Shape::Many { positions: 16, ahead: false },
        _ => Shape::Many { positions: 16, ahead: true },
    }
}

/// `shape` for ggml's packings, whose decoding takes longer than the card's memory needs for their bytes as soon as a second position
/// asks for it. Alone each of these matrices would take its bytes at 540 GB/s, the card's memory; on an RX 7900 GRE it takes, us
/// (`kbench nemo many file=LIST`):
///
/// | matrix | its bytes | 1 position | 2 | 3 | 4 | 1,024 |
/// |---|---|---|---|---|---|---|
/// | 262,144 x 3,072 in IQ4_XS | 792 | 758 | 799 | 808 | 830 | |
/// | 4,096 x 3,072 in Q4_K | 13.1 | 15.3 | 17.7 | 19.9 | 23.1 | 1,302 |
/// | in IQ4_XS | 12.4 | 15.1 | 17.3 | 17.2 | 16.9 | 1,279 |
/// | in IQ3_S | 10.2 | 14.2 | 17.6 | 17.9 | 21.0 | 1,397 |
/// | in IQ3_XXS | 8.9 | 13.0 | 15.9 | 16.2 | 19.9 | 1,353 |
/// | 9,216 x 3,072 in IQ3_S | 22.9 | 26.4 | 33.8 | 35.0 | 38.2 | 3,007 |
/// | in IQ2_S | 16.8 | 21.8 | 29.4 | 30.0 | 35.0 | 3,066 |
/// | 3,072 x 1,536 in IQ3_S | 3.8 | 7.3 | 8.4 | 9.8 | 9.8 | 436 |
///
/// All products of a pass over a file whose matrices are in seven packings, 2.46 GB: 5.37, 6.05, 6.43 and 6.88 ms for one to four positions,
/// where `Row` alone takes 5.48, 6.30, 8.14 and 10.14. What limits them is not only memory: a row's 3,072 inputs are 12 KB that every
/// thread's loads bring from the card's nearest cache at 64 bytes a cycle, eight times the row's own bytes, so from the second position
/// on the shapes win in which a thread has several rows for one load of an input.
fn packed_shape(kq: Kq, rows: usize, cols: usize, count: usize) -> Shape {
    let team = |teams, rows, positions| Shape::Teams { teams, rows, positions };
    let two_bits = matches!(kq, Kq::Iq2s | Kq::Iq2xs | Kq::Iq2xxs);
    let large = rows >= 65_536;
    // Rows whose codes take a power of two of bytes lie on few of the card's memory channels: shapes in which a thread walks several
    // rows then wait for each other.
    let on_few_channels = cols >= 4096 && (two_bits || kq == Kq::Iq4xs);
    match count {
        1 if two_bits => team(TABLE_HERE, 1, 1),
        1 if kq == Kq::Iq3s && cols < 4096 => team(1, 1, 1),
        1 => Shape::Row,
        2..=4 if large && (count == 4 || kq == Kq::Q4k) => Shape::Halves(8, 4),
        2..=4 if large => Shape::Halves(8, 3),
        2 if kq == Kq::Iq4xs => Shape::Row,
        2 | 3 if on_few_channels && two_bits => team(TABLE_HERE, 1, 1),
        4 if on_few_channels && two_bits => team(1, 2, 2),
        3 | 4 if kq == Kq::Iq4xs && rows >= 2048 => Shape::Many { positions: 8, ahead: false },
        2 if kq == Kq::Q4k => team(1, 2, 2),
        2 if cols < 3072 => team(2, 2, 2),
        4 if cols < 3072 => Shape::Many { positions: 8, ahead: false },
        2 | 3 => Shape::Halves(4, 3),
        4 => Shape::Halves(4, 4),
        5..=8 if large && kq != Kq::Iq4xs => Shape::Halves(8, 4),
        5..=8 => Shape::Many { positions: 8, ahead: false },
        9..64 => Shape::Many { positions: 16, ahead: false },
        // More positions for a weight's decoding, 32 for 16 `ahead`: 9,216 rows took 3,195 us for 3,567 in IQ3_S, 2,968 for 3,089 in IQ3_XXS,
        // 3,270 for 3,340 in IQ2_S and 2,849 for 3,032 in IQ2_XS, and 4,096, 4,608 and 3,072 rows gained 3 to 15%.
        _ if cols == 3072 && !matches!(kq, Kq::Iq4xs | Kq::Q4k) => Shape::Many { positions: 32, ahead: false },
        _ => Shape::Many { positions: 16, ahead: true },
    }
}

/// The shape of a joint product (`joint`) of matrices of some 18,000 rows together, among them ones in ggml's packings, for a run of
/// `count` positions. The input products of 32 blocks in seven packings, six matrices each and 856 MB together, which is 1.59 ms at the
/// memory's 540 GB/s, on an RX 7900 GRE (`kbench nemo joint`), ms:
///
/// | positions | 1 | 2 | 3 | 4 | 5 | 8 | 16 | 64 |
/// |---|---|---|---|---|---|---|---|---|
/// | each matrix a dispatch of its own | 2.06 | 2.50 | 2.63 | 2.84 | 5.26 | 5.36 | 5.78 | 17.7 |
/// | joint, `Row` | 1.73 | 2.34 | 3.42 | 4.51 | | | | |
/// | joint, `Halves(4, positions)` | | 1.92 | 2.06 | 2.26 | | | | |
/// | joint, `Many` of 16 | | | | | 3.30 | 3.43 | 3.62 | 14.2 |
pub fn joint_shape(count: usize) -> Shape {
    match count {
        1 => Shape::Row,
        2..=4 => Shape::Halves(4, count),
        5..64 => Shape::Many { positions: 16, ahead: false },
        _ => Shape::Many { positions: 16, ahead: true },
    }
}

/// The lengths of a run that have a shape in common, in words, and the shortest of each.
pub const LENGTHS: [(&str, usize); 8] = [("1", 1), ("2", 2), ("3", 3), ("4", 4), ("5-8", 5), ("9-15", 9), ("16-63", 16), ("64+", 64)];

/// The shape of one matrix's product at lengths that have one in common: `18528x3072@5-8=m8`, and `IQ4_XS:4096x3072@1=row` of one that
/// is not in Q8_0.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Named {
    pub weights: Weights,
    pub rows: usize,
    pub cols: usize,
    /// Its place in `LENGTHS`.
    pub lengths: usize,
    pub shape: Shape,
}

/// Which shape each product of a load has: the one named here for its matrix and the run's length, else `shape`'s. The bits are
/// the same whatever stands here, so a card's own (`crate::nemo::tune`) is a matter of time alone.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Shapes(pub Vec<Named>);

impl Shapes {
    pub fn of(&self, weights: Weights, rows: usize, cols: usize, count: usize) -> Shape {
        let lengths = LENGTHS.iter().rposition(|l| l.1 <= count).expect("a run of a position or more");
        self.0.iter().find(|n| (n.weights, n.rows, n.cols, n.lengths) == (weights, rows, cols, lengths)).map_or_else(|| shape(weights, rows, cols, count), |n| n.shape)
    }

    /// One that a card of these limits cannot run.
    pub fn too_large(&self, limits: &wgpu::Limits) -> Option<Named> {
        self.0.iter().copied().find(|n| !n.shape.fits(n.weights, n.cols, limits))
    }
}

impl fmt::Display for Named {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let packing = if self.weights == Weights::Q8 { String::new() } else { format!("{}:", self.weights) };
        write!(f, "{packing}{}x{}@{}={}", self.rows, self.cols, LENGTHS[self.lengths].0, self.shape)
    }
}

/// Names one behind another with commas between them; none of them is the empty text.
impl FromStr for Shapes {
    type Err = String;

    fn from_str(text: &str) -> Result<Shapes, String> {
        let named = |one: &str| {
            let place = |of: &str| -> Option<(Weights, usize, usize, usize)> {
                let (matrix, lengths) = of.split_once('@')?;
                let (packing, matrix) = matrix.split_once(':').unwrap_or(("Q8_0", matrix));
                let (rows, cols) = matrix.split_once('x')?;
                Some((packing.parse().ok()?, rows.parse().ok()?, cols.parse().ok()?, LENGTHS.iter().position(|l| l.0 == lengths)?))
            };
            let (of, shape) = one.split_once('=').ok_or_else(|| format!("{one}: a matrix's shape is ROWSxCOLS@LENGTHS=SHAPE"))?;
            let (weights, rows, cols, lengths) = place(of).ok_or_else(|| format!("{of}: ROWSxCOLS@LENGTHS, PACKING: before it but for Q8_0, the lengths one of {}", LENGTHS.map(|l| l.0).join(", ")))?;
            Ok(Named { weights, rows, cols, lengths, shape: shape.parse()? })
        };
        text.split(',').map(str::trim).filter(|one| !one.is_empty()).map(named).collect::<Result<_, String>>().map(Shapes)
    }
}

const Q8: &str = r"
struct Unit {
    a: vec4<u32>, // the unit's first 16 codes, and its last
    b: vec4<u32>,
    d: f32,       // its scale
    m: f32,       // and -128 times it
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let k = r * UNITS + u;
    let d = unpack2x16float(w[m + ROWS * UNITS * 2u + k / 8u][k % 8u / 2u])[k % 2u];
    return Unit(w[m + k * 2u], w[m + k * 2u + 1u], d, d * -128.0);
}

// The scale times the code, exact: the code and 128 as a byte, less 128 scales in the same fused operation.
fn weights(n: Unit, v: u32) -> vec4<f32> {
    let c = select(n.a, n.b, v >= 4u)[v % 4u] ^ 0x80808080u;
    return fma(vec4<f32>(n.d), vec4<f32>(unpack4xU8(c)), vec4<f32>(n.m));
}
";

/// The sixteen levels stand in workgroup memory (`Weights::levels`).
const MXFP4: &str = r"
struct Unit {
    q: vec4<u32>, // the unit's codes
    d: f32,       // 2^(exponent - 128)
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let k = r * UNITS + u;
    let e = (w[m + ROWS * UNITS + k / 16u][k % 16u / 4u] >> (8u * (k % 4u))) & 255u;
    return Unit(w[m + k], bitcast<f32>((e - 1u) << 23u)); // e is 2 at the least
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let c = (n.q[v % 4u] >> (4u * (v / 4u))) & 0x0f0f0f0fu;
    return n.d * vec4<f32>(levels[c & 15u], levels[(c >> 8u) & 15u], levels[(c >> 16u) & 15u], levels[c >> 24u]);
}
";

const LEVELS_HERE: &str = "    if (lane == 0u) {
        levels = array<f32, 16>(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
    }
    workgroupBarrier();
";

/// ggml's levels of IQ4_NL, which IQ4_XS has.
const NL_HERE: &str = "    if (lane == 0u) {
        nl = array<f32, 16>(-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
    }
    workgroupBarrier();
";

const BF16: &str = r"
struct Unit {
    at: u32, // the unit's first vec4
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    return Unit(m + (r * UNITS + u) * 4u);
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let eight = w[n.at + v / 2u];
    let two = select(eight.xy, eight.zw, v % 2u == 1u);
    return bitcast<vec4<f32>>(vec4<u32>(two.x << 16u, two.x & 0xffff0000u, two.y << 16u, two.y & 0xffff0000u));
}
";

const F32: &str = r"
struct Unit {
    at: u32, // the unit's first vec4
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    return Unit(m + (r * UNITS + u) * 8u);
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(w[n.at + v]);
}
";

const HEAD: &str = r"
const ROWS = #ROWS#u;
const UNITS = #UNITS#u; // units of 32 weights in a row
const T = #T#u;
const TILE = #TILE#u; // rows of a workgroup

#BINDINGS#
#DECODE#
// c + a b as four fused multiply-adds, one after another.
fn dot4(a: vec4<f32>, b: vec4<f32>, c: f32) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, c))));
}
";

/// One row and one position a workgroup, a thread's units written out (`units_of_a_thread`). The rows of 4,096 and 12,288
/// weights are why it is not `PRODUCT` with a row a half: on an RX 7900 GRE that took 69.1 us for 25.8 on 3,072 rows of
/// 4,096 in Q8_0, 126.4 for 73.0 on 3,072 of 12,288, and 9.0 for 5.2 on 768 rows of 4,096 in MXFP4; elsewhere they are
/// within 6% of each other.
const ROW: &str = r"
var<workgroup> parts: array<f32, 32>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    var xb: array<u32, T>; // the position's vector, its first vec4 in x
#PLACE##LEVELS#    var acc = 0.0;
    let at = xb[0] + lane * 8u;
#UNITS_OF_A_THREAD#    parts[lane] = acc;
    for (var half = 16u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane < half) {
            parts[lane] += parts[lane + half];
        }
    }
    workgroupBarrier();
    if (lane == 0u) {
        let s = 0u;
        let r = tile;
        let sum = parts[0];
#WRITE#    }
}
";

/// The statements that add a thread's units of row `tile` to `acc`, one unit behind another: `ahead` units are read before
/// the first of them is used. The last round of a row may have units for the first threads only.
fn units_of_a_thread(units: usize, ahead: usize) -> String {
    let some = |rounds: std::ops::Range<usize>| {
        let mut text = String::new();
        rounds.clone().for_each(|k| text += &format!("        let n{k} = unit(m, tile, lane + {}u);\n", 32 * k));
        for k in rounds {
            (0..8).for_each(|v| text += &format!("        let x{k}_{v} = x[at + {}u];\n", 256 * k + v));
            (0..8).for_each(|v| text += &format!("        acc = dot4(weights(n{k}, {v}u), x{k}_{v}, acc);\n"));
        }
        text
    };
    let whole = units / 32;
    let mut text = String::new();
    for k in (0..whole).step_by(ahead) {
        text += &format!("    {{\n{}    }}\n", some(k..(k + ahead).min(whole)));
    }
    if units % 32 > 0 {
        text += &format!("    if (lane < {}u) {{\n{}    }}\n", units % 32, some(whole..whole + 1));
    }
    text
}

const PRODUCT: &str = r"
const R = #R#u; // rows of a half
var<workgroup> parts: array<f32, R * T * 64u>; // [row * T + position][thread]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    var xb: array<u32, T>; // each position's vector, its first vec4 in x
#PLACE##LEVELS#    let r0 = (2u * tile + lane / 32u) * R; // this half's rows are r0 to r0 + R - 1
    var acc: array<f32, R * T>;
    for (var u = lane % 32u; u < UNITS; u += 32u) {
        var units: array<Unit, R>;
        for (var i = 0u; i < R; i++) {
            units[i] = unit(m, min(r0 + i, ROWS - 1u), u); // for a row past the end the last is computed again, and not written
        }
        for (var v = 0u; v < 8u; v++) {
            var xs: array<vec4<f32>, T>;
            for (var t = 0u; t < T; t++) {
                xs[t] = x[xb[t] + u * 8u + v];
            }
            for (var i = 0u; i < R; i++) {
                let wv = weights(units[i], v);
                for (var t = 0u; t < T; t++) {
                    acc[i * T + t] = dot4(wv, xs[t], acc[i * T + t]);
                }
            }
        }
    }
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
    let s = lane % 32u; // this thread writes the half's sum s
    let r = r0 + s / T;
    if (s < R * T && r < ROWS) {
        let sum = parts[s * 64u + lane - s];
#WRITE#    }
}
";

/// The subgroups of 64 threads that `Shape::Many` makes a row's 32 sums with: for 1,024 positions on 3,072 rows of 12,288 weights 16
/// took 5.8 ms for 10.3, on rows of 1,536 0.51 for 0.37.
fn parts(units: usize) -> usize {
    if units > 128 { 16 } else { 8 }
}

/// Positions whose sums `Shape::Many` has in workgroup memory at a time, some 15 KB.
fn round(units: usize, positions: usize) -> usize {
    positions.min(64 / parts(units))
}

/// How a thread of `Shape::Many` goes over the units of a sum.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Walk {
    /// Each asked for when it is needed.
    One,
    /// All asked for before the first is used.
    All,
    /// `All`, and of a unit's inputs the 128 bytes of two positions at a time, for which the unit's 32 weights are decoded first.
    /// Why it is faster was not looked into; it may be that the inputs of a group's positions, which begin 16 KB apart in rows of 4,096
    /// weights, push one another out of the scalar cache where a vec4 of each is read after another.
    Lines,
    /// Two asked for at a time.
    Two,
}

/// The walk of a shape for rows of so many units. For 1,024 positions, 16 a group, us on an RX 7900 GRE, each line of one sitting:
///
/// | matrix | `All` | `Lines` | `Two` |
/// |---|---|---|---|
/// | 3,072 x 4,096 in IQ3_S | 1,866 | 1,359 | 1,597 |
/// | in IQ3_XXS | 1,568 | 1,275 | |
/// | in IQ4_XS | 1,686 | 1,320 | |
/// | in Q8_0 | 1,770 | 1,493 | 1,452 |
/// | 9,216 x 3,072 in IQ4_XS | 3,145 | 2,831 | |
/// | in IQ3_S | 3,827 | 3,561 | 4,558 |
/// | 3,072 x 12,288 in Q8_0 | 6,445 | | 6,078 |
fn walk(weights: Weights, units: usize, ahead: bool) -> Walk {
    match weights {
        _ if !ahead => Walk::One,
        Weights::Kq(Kq::Iq4xs) if units == 96 => Walk::Lines,
        Weights::Kq(_) if units == 128 => Walk::Lines,
        _ if units >= 128 => Walk::Two,
        _ => Walk::All,
    }
}

/// The text of `Shape::Many`, after `crate::kquant_many`'s: a thread is a row for all of the group's positions and decodes each
/// of the row's weights once for them. The 32 sums of a row are made by `parts` subgroups of 64 threads, part k the sums k,
/// k + parts, ...; what the parts have is added up through workgroup memory at the end.
///
/// The parts come one after another in a loop over k whose test the compiler cannot see through (`zero`). So it knows that
/// all of a subgroup's threads are at the same unit, reads each position's input once for the subgroup into the scalar
/// registers, and multiplies from there.
///
/// A thread makes its sums in an order in which it can add them up as they come, two that are 16 apart first. Which of the
/// two is first, and which pair, turns with the tile: a + b is b + a, and the 64 rows of a tile, 3,072 or 4,096 bytes
/// apart, lie on four or one of an RX 7900 GRE's sixteen memory channels, on which without the turn all tiles read at once.
/// 18,528 rows of 3,072 weights took 154 us with it for 339 in a run of 16, and with `ahead` 6.2 ms for 7.2 in one of 1,024.
fn many(units: usize, positions: usize, walk: Walk) -> String {
    let (parts, round) = (parts(units), round(units, positions));
    let own = 32 / parts; // a thread's sums of a row, a power of two
    let levels = own.trailing_zeros();
    let each = |line: &dyn Fn(usize) -> String| -> String { (0..positions).map(line).collect() };
    let mut b = format!("var<workgroup> held: array<f32, {}>; // [part - 1][position of the round][row]\n\n", (parts - 1) * round * 64);
    b += &format!("@compute @workgroup_size({})\n", 64 * parts);
    b += "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    var xb: array<u32, T>; // each position's vector, its first vec4 in x
#PLACE##LEVELS#    let part = lane / 64u;
    let r = min(tile * TILE + lane % TILE, ROWS - 1u); // a row past the end is the last again, and written there again
    let zero = pp.count >> 24u;
";
    b += &each(&|t| format!("    let xb{t} = xb[{t}];\n    var p{t} = 0.0;\n"));
    (0..levels).for_each(|l| b += &each(&|t| format!("    var a{l}_{t} = 0.0;\n")));
    b += &format!("    for (var k = 0u; k < {parts}u; k++) {{\n    if ((part ^ k) == zero) {{\n    for (var i = 0u; i < {own}u; i++) {{\n");
    b += &format!("        let j = k + {parts}u * (reverseBits(i ^ (tile % {own}u)) >> {}u); // the sum\n", 32 - levels);
    b += &each(&|t| format!("        p{t} = 0.0;\n"));
    // The blocks of the walk over the sum's units: how one begins, the units it asks for, and how many they are. The driver reads the units
    // of a walk written out before it uses the first, and those of a loop's round.
    let by_two = if walk == Walk::Two { units / 64 * 64 } else { 0 };
    let asked = |n: usize, at: String| format!("            let u{n} = {at};\n            let n{n} = unit(m, r, u{n});\n");
    let mut blocks: Vec<(String, String, usize)> = vec![];
    if by_two > 0 {
        blocks.push((format!("for (var u = j; u < {by_two}u; u += 64u) "), asked(0, "u".into()) + &asked(1, "u + 32u".into()), 2));
    }
    if walk == Walk::One {
        blocks.push(("for (var u = j; u < UNITS; u += 32u) ".into(), asked(0, "u".into()), 1));
    } else {
        blocks.extend((by_two..units).step_by(32).map(|first| (if first + 32 > units { format!("if (j + {first}u < UNITS) ") } else { String::new() }, asked(0, format!("j + {first}u")), 1)));
    }
    for (head, asked, some) in blocks {
        b += &format!("        {head}{{\n{asked}");
        for n in 0..some {
            if walk == Walk::Lines {
                (0..8).for_each(|v| b += &format!("            let q{v} = weights(n{n}, {v}u);\n"));
                for two in (0..positions).step_by(2) {
                    let these = two..(two + 2).min(positions);
                    b += "            {\n";
                    these.clone().for_each(|t| (0..8).for_each(|v| b += &format!("                let x{t}_{v} = x[xb{t} + u{n} * 8u + {v}u];\n")));
                    (0..8).for_each(|v| these.clone().for_each(|t| b += &format!("                p{t} = dot4(q{v}, x{t}_{v}, p{t});\n")));
                    b += "            }\n";
                }
                continue;
            }
            for v in 0..8 {
                b += &format!("            {{\n                let q = weights(n{n}, {v}u);\n");
                b += &each(&|t| format!("                p{t} = dot4(q, x[xb{t} + u{n} * 8u + {v}u], p{t});\n"));
                b += "            }\n";
            }
        }
        b += "        }\n";
    }
    // The sum waits at its level, or is added to the one that waits there and goes a level up.
    b += &(0..levels).rev().fold(String::new(), |up, l| {
        let wait = each(&|t| format!("            a{l}_{t} = p{t};\n"));
        let join = each(&|t| format!("            p{t} = a{l}_{t} + p{t};\n"));
        format!("        if ((i & {}u) == 0u) {{\n{wait}        }} else {{\n{join}{up}        }}\n", 1 << l)
    });
    b += "    }\n    }\n    }\n";
    for from in (0..positions).step_by(round) {
        if from > 0 {
            b += "    workgroupBarrier(); // the round before has been read\n";
        }
        b += "    if (part != 0u) {\n";
        let these = round.min(positions - from);
        (0..these).for_each(|o| b += &format!("        held[((part - 1u) * {round}u + {o}u) * 64u + lane % 64u] = p{};\n", from + o));
        b += "    }\n    workgroupBarrier();\n    if (part == 0u) {\n";
        for o in 0..these {
            b += &format!("        {{\n            let s = {}u;\n            var s0 = p{};\n", from + o, from + o);
            (1..parts).for_each(|k| b += &format!("            var s{k} = held[{}u + lane];\n", ((k - 1) * round + o) * 64));
            for half in (0..parts.trailing_zeros()).rev().map(|l| 1 << l) {
                (0..half).for_each(|k| b += &format!("            s{k} = s{k} + s{};\n", k + half));
            }
            b += "            let sum = s0;\n#WRITE#        }\n";
        }
        b += "    }\n";
    }
    b + "}\n"
}

/// The squads of a team with so many rows of so many units (`teams`).
fn squads(units: usize, rows: usize) -> usize {
    if units < 32 && units % 8 == 0 && rows % 4 == 0 { 4 } else { 1 }
}

/// The text of `Shape::Teams`. A thread has a sum of order U, asks for all its units and all their inputs, then writes its part of what
/// `filled` puts in workgroup memory, and then computes; the sums halve in workgroup memory, and a team's threads write a row's
/// result for a position each.
///
/// Rows of fewer than 32 units would leave threads of a team idle. If its number of rows is a multiple of four, the team is four
/// squads of eight threads there, each a quarter of the rows, a thread the four sums j, j + 8, j + 16 and j + 24.
fn teams(units: usize, teams: usize, rows: usize, positions: usize, filled: &str) -> String {
    let squads = squads(units, rows);
    let (threads, squad, rows) = (32 * teams, 32 / squads, rows / squads);
    let sums = rows * positions;
    assert!(sums <= squad, "a team writes its sums with one thread each");
    let mut b = format!(
        "
var<workgroup> parts: array<f32, {}>; // [sum][thread]

@compute @workgroup_size({threads})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    var xb: array<u32, T>; // each position's vector, its first vec4 in x
#PLACE#    let j = lane % {squad}u;
    let row = tile * TILE + lane / {squad}u * {rows}u; // the first of the thread's rows
",
        sums * threads
    );
    (0..rows).for_each(|i| b += &format!("    let r{i} = min(row + {i}u, ROWS - 1u); // past the end the last row again, and not written\n"));
    (0..positions).for_each(|t| b += &format!("    let at{t} = xb[{t}] + j * 8u;\n"));
    let each = |line: &dyn Fn(usize, usize) -> String| -> String { (0..sums).map(|s| line(s / positions, s % positions)).collect() };
    (0..squads).for_each(|k| b += &each(&|i, t| format!("    var a{i}_{t}_{k} = 0.0;\n")));
    // Its units: those that every thread has, and those that only the first have.
    let whole: Vec<usize> = (0..units / squad).collect();
    let last = [units / squad];
    let mut rounds: Vec<(&[usize], String)> = vec![(&whole, String::new())];
    if units % squad > 0 {
        rounds.push((&last, format!("if (j < {}u) ", units % squad)));
    }
    for (n, (some, there)) in rounds.iter().enumerate() {
        b += &format!("    {there}{{\n");
        for k in *some {
            (0..rows).for_each(|i| b += &format!("        let n{k}_{i} = unit(m, r{i}, j + {}u);\n", squad * k));
        }
        for k in *some {
            for t in 0..positions {
                (0..8).for_each(|v| b += &format!("        let x{k}_{t}_{v} = x[at{t} + {}u];\n", 8 * squad * k + v));
            }
        }
        if n == 0 {
            b += filled;
        }
        for k in *some {
            for v in 0..8 {
                for i in 0..rows {
                    b += &format!("        {{\n            let q = weights(n{k}_{i}, {v}u);\n");
                    (0..positions).for_each(|t| b += &format!("            a{i}_{t}_{0} = dot4(q, x{k}_{t}_{v}, a{i}_{t}_{0});\n", k % squads));
                    b += "        }\n";
                }
            }
        }
        b += "    }\n";
    }
    for half in [2, 1].into_iter().filter(|half| *half < squads) {
        (0..half).for_each(|k| b += &each(&|i, t| format!("    a{i}_{t}_{k} = a{i}_{t}_{k} + a{i}_{t}_{};\n", k + half)));
    }
    b += &each(&|i, t| format!("    parts[{}u + lane] = a{i}_{t}_0;\n", (i * positions + t) * threads));
    for half in [16, 8, 4, 2, 1].into_iter().filter(|half| *half < squad) {
        b += &format!("    workgroupBarrier();\n    if (j < {half}u) {{\n");
        (0..sums).for_each(|s| b += &format!("        parts[{0}u + lane] += parts[{0}u + lane + {half}u];\n", s * threads));
        b += "    }\n";
    }
    b + &format!("    workgroupBarrier();\n    let s = j;\n    let r = row + s / T;\n    if (s < {sums}u && r < ROWS) {{\n        let sum = parts[s * {threads}u + lane - s];\n#WRITE#    }}\n}}\n")
}

/// What a product's text has of its own: its bindings beside `pp`, with `w` the matrix's memory as vec4<u32> and `x` the
/// vectors' as vec4<f32>; the statements that set `tile`, `m` (the matrix's first vec4 in `w`) and `xb`, or return; and those
/// that write `#END#`, the end of sum s % T of row r.
pub(super) struct Around<'a> {
    pub bindings: &'a str,
    pub place: &'a str,
    pub write: &'a str,
}

/// The text of a shape's workgroup variables and of its `main`.
fn main_of(weights: Weights, units: usize, shape: Shape, filled: &str) -> String {
    let text = match shape {
        // Q8_0's units all at once, the others' one by one: on rows of 4,096 weights that is 25.8 us for 28.5 in Q8_0 and
        // 5.2 for 5.8 in MXFP4 (RX 7900 GRE).
        Shape::Row => ROW.replace("#UNITS_OF_A_THREAD#", &units_of_a_thread(units, if weights == Weights::Q8 { units } else { 1 })),
        Shape::Halves(r, t) => {
            assert!(r * t <= 32, "a half of a workgroup writes its sums with one thread each");
            PRODUCT.replace("#R#", &r.to_string())
        }
        Shape::Many { positions, ahead } => many(units, positions, walk(weights, units, ahead)),
        Shape::Teams { teams: n, rows, positions } => teams(units, n, rows, positions, filled),
    };
    text.replace("#LEVELS#", filled)
}

/// The text of a product of `rows` rows of `cols` weights.
pub(super) fn text(weights: Weights, rows: usize, cols: usize, end: End, shape: Shape, around: Around) -> String {
    assert!(cols % 32 == 0 && cols > 0 && rows > 0, "rows of whole units");
    let decode = weights.decode(shape, false);
    let main = main_of(weights, cols / 32, shape, &decode.filled);
    let (functions, end) = match end {
        End::Plain => ("", "sum"),
        End::Phi => (functions::wgsl(), "phi_(sum)"),
    };
    let mut text = [POS, functions, HEAD, &main].concat();
    for (name, with) in [
        ("#BINDINGS#", around.bindings),
        ("#PLACE#", around.place),
        ("#WRITE#", around.write),
        ("#END#", end),
        ("#DECODE#", &(decode.declared.concat() + &decode.step)),
        ("#ROWS#", &rows.to_string()),
        ("#UNITS#", &(cols / 32).to_string()),
        ("#T#", &shape.positions().to_string()),
        ("#TILE#", &shape.rows().to_string()),
    ] {
        text = text.replace(name, with);
    }
    text
}

/// y = W x for each row of the run.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the matrix | read |
/// | 2 | x, [row][cols] | read |
/// | 3 | y, [row][rows] | write |
///
/// Dispatch `groups`.
pub fn product(weights: Weights, rows: usize, cols: usize, end: End, shape: Shape) -> Kernel {
    part(weights, rows, cols, end, shape, 0, rows)
}

/// `product` for a matrix that is some of a larger one's rows, the first of them row `first` of `all`: y, [row][all], gets those
/// numbers of each row, and the others stay. Where a matrix's tensors have several packings, each has a product of its own.
pub fn part(weights: Weights, rows: usize, cols: usize, end: End, shape: Shape, first: usize, all: usize) -> Kernel {
    use Access::*;
    assert!(first + rows <= all, "rows {first} to {} of {all}", first + rows);
    let place = place(shape, side_by_side(weights, cols, shape)).replace("#TILES#", "(ROWS + TILE - 1u) / TILE").replace("#ROWS_IN_ALL#", "ROWS") + &vectors(0);
    let around = Around {
        bindings: PRODUCTS,
        place: &place,
        write: &format!("        let t = first + s % T;
        if (t < pp.count) {{
            y[t * {all}u + {first}u + r] = #END#;
        }}
"),
    };
    Kernel {
        name: format!("product {weights:?} {rows}x{cols} {end:?} {shape:?}{}", if all == rows { String::new() } else { format!(" at {first} of {all}") }),
        text: text(weights, rows, cols, end, shape, around),
        constants: vec![],
        access: vec![Uniform, Read, Read, Write],
        twin: Arc::new(move |b, groups| {
            let count = b.pos().count as usize;
            // For one position fewer workgroups are the matrix's first rows.
            let some = if count == 1 { rows.min((groups[1] * groups[2]) as usize * shape.rows()) } else { rows };
            let matrix = Matrix { rows: some, ..Matrix::split(weights.kind(), rows, cols, b.bytes(1)) };
            if all == rows {
                // Safety: this call alone writes y, each of its threads rows of its own.
                let y = unsafe { b.f32s_mut(3, 0..count * some) };
                product_all(&matrix, count, b.f32s(2), y, end == End::Phi);
                return;
            }
            let mut own = vec![0.0; count * some];
            product_all(&matrix, count, b.f32s(2), &mut own, end == End::Phi);
            for (row, own) in own.chunks_exact(some).enumerate() {
                // Safety: this call alone writes these numbers of y.
                unsafe { b.f32s_mut(3, row * all + first..row * all + first + some) }.copy_from_slice(own);
            }
        }),
    }
}

/// How a workgroup finds its rows (`tile`) and its positions (`first`). In a long run (`Many`) neighbouring workgroups take the same
/// positions, whose inputs the scalar cache then still holds; with `side` above 1 so many parts of the positions go over the tiles
/// together, those of a tile side by side, and what is left of the run goes the same way behind them.
fn place(shape: Shape, side: usize) -> String {
    if !matches!(shape, Shape::Many { .. }) {
        return "    let tile = group.y + 256u * group.z;
    if (TILE * tile >= #ROWS_IN_ALL#) {
        return;
    }
    let first = group.x * T;
".into();
    }
    let own = match side {
        1 => "    let tile = l % tiles;
    let first = l / tiles * T;
".into(),
        _ => format!("    let whole = groups.x / {side}u * {side}u; // the parts of the run that make full bands of {side}
    let behind = l >= whole * tiles;
    let band = select({side}u, groups.x - whole, behind);
    let at = select(l, l - whole * tiles, behind);
    let tile = at / band % tiles;
    let first = (select(0u, whole, behind) + at / (band * tiles) * band + at % band) * T;
"),
    };
    format!("    let l = group.x + groups.x * (group.y + 256u * group.z);
    let tiles = #TILES#;
    if (l >= groups.x * tiles) {{
        return;
    }}
{own}")
}

/// How many parts of a long run's positions go over a matrix together (`place`). A matrix is read anew for every band of them, and
/// for the packings of many bytes that is what a product waits for as soon as the matrix is greater than the card's cache.
/// For 1,024 positions, 16 a group, us with 1 and with 16 parts together, on an RX 7900 GRE:
///
/// | matrix | 1 | 16 |
/// |---|---|---|
/// | 18,528 x 3,072 in Q8_0 | 6,339 | 5,931 |
/// | 12,288 x 3,072 | 4,254 | 3,988 |
/// | 4,608 x 3,072 | 1,685 | 1,521 |
/// | 3,072 x 12,288, two units at a time (`Walk::Two`) | 6,142 | 4,717 |
/// | 3,072 x 1,536 | 668 | 685 |
/// | 9,216 x 3,072 in Q4_K | 3,643 | 3,041 |
/// | 4,096 x 3,072 | 1,572 | 1,305 |
/// | 9,216 x 3,072 in IQ4_XS | 2,838 | 2,987 |
fn side_by_side(weights: Weights, cols: usize, shape: Shape) -> usize {
    match (weights, shape) {
        (Weights::Q8 | Weights::Kq(Kq::Q4k), Shape::Many { ahead: true, .. }) if cols >= 3072 => 16,
        _ => 1,
    }
}

/// Where the matrix at byte `at` begins, and each position's vector.
fn vectors(at: usize) -> String {
    format!("    let m = {}u;
    for (var t = 0u; t < T; t++) {{
        xb[t] = min(first + t, pp.count - 1u) * UNITS * 8u; // past the run its last position again, and not written
    }}
", at / 16)
}

/// One matrix of a joint product (`joint`): `rows` rows in `weights` at byte `at` of the matrices' memory, whose numbers are `first` on in
/// a row of y.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Part {
    pub weights: Weights,
    pub rows: usize,
    pub at: usize,
    pub first: usize,
}

/// `text` with each name that is a matrix's own followed by the matrix's number.
fn numbered(text: &str, k: usize) -> String {
    let (mut out, mut rest) = (String::with_capacity(text.len()), text);
    while !rest.is_empty() {
        let word = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(rest.len());
        out += &rest[..word];
        if ["Unit", "unit", "weights", "ROWS"].contains(&&rest[..word]) {
            out += &k.to_string();
        }
        let other = rest[word..].find(|c: char| c.is_ascii_alphanumeric() || c == '_').unwrap_or(rest.len() - word);
        out += &rest[word..word + other];
        rest = &rest[word + other..];
    }
    out
}

/// The products of several matrices with the same vectors in one dispatch: what `part` gives for each, y as [row][all]. A small matrix
/// in a dispatch of its own costs more than a microsecond of waiting, for the one before it to end and for its own first weights to
/// come; together they wait once. Each matrix has `shape`'s kernel, a function here, and a workgroup calls that of its rows.
///
/// The bindings are `product`'s, the matrices' memory one buffer. Dispatch `joint_groups`.
pub fn joint(parts: &[Part], cols: usize, all: usize, shape: Shape) -> Kernel {
    use Access::*;
    assert!(cols % 32 == 0 && parts.iter().all(|p| p.at % 16 == 0 && p.rows > 0 && p.first + p.rows <= all), "{parts:?} of {all} rows of {cols}");
    let mut declared: Vec<String> = vec![];
    let mut once = |text: String| if !declared.contains(&text) { declared.push(text) };
    let (mut own, mut calls, mut tiles, mut threads) = (String::new(), String::new(), 0, String::new());
    for (k, p) in parts.iter().enumerate() {
        let decode = p.weights.decode(shape, true);
        decode.declared.into_iter().for_each(&mut once);
        let main = main_of(p.weights, cols / 32, shape, &decode.filled);
        let (variables, main) = main.split_once("@compute").expect("a kernel's main");
        let (size, main) = main.split_once("\nfn main(").expect("its size");
        let (_, body) = main.split_once(") {\n").expect("its body");
        once(variables.trim_start().to_string());
        threads = size.to_string();
        let write = format!("        let t = first + s % T;
        if (t < pp.count) {{
            y[t * {all}u + {}u + r] = sum;
        }}
", p.first);
        let body = body.replace("#PLACE#", &vectors(p.at)).replace("#WRITE#", &write);
        own += &format!("\nconst ROWS{k} = {}u;\n{}\nfn run{k}(tile: u32, first: u32, lane: u32) {{\n{}", p.rows, numbered(&decode.step, k), numbered(&body, k));
        let end = tiles + p.rows.div_ceil(shape.rows());
        calls += &format!("{}if (tile < {end}u) {{\n        run{k}(tile - {tiles}u, first, lane);\n    }}", if k > 0 { " else " } else { "    " });
        tiles = end;
    }
    let place = place(shape, 1).replace("#TILES#", &format!("{tiles}u")).replace("#ROWS_IN_ALL#", &format!("{}u", tiles * shape.rows()));
    let main = format!("
@compute{threads}
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
{place}{calls}
}}
");
    let mut text = [POS, HEAD, &own, &main].concat();
    for (name, with) in [("#BINDINGS#", PRODUCTS), ("#DECODE#", &declared.concat()), ("#ROWS#", &all.to_string()), ("#UNITS#", &(cols / 32).to_string()), ("#T#", &shape.positions().to_string()), ("#TILE#", &shape.rows().to_string())] {
        text = text.replace(name, with);
    }
    let own = parts.to_vec();
    Kernel {
        name: format!("joint {parts:?} x{cols} of {all} {shape:?}"),
        text,
        constants: vec![],
        access: vec![Uniform, Read, Read, Write],
        twin: Arc::new(move |b, _| {
            let count = b.pos().count as usize;
            for p in &own {
                let matrix = Matrix::split(p.weights.kind(), p.rows, cols, &b.bytes(1)[p.at..][..bytes(p.weights, p.rows, cols)]);
                let mut y = vec![0.0; count * p.rows];
                product_all(&matrix, count, b.f32s(2), &mut y, false);
                for (row, y) in y.chunks_exact(p.rows).enumerate() {
                    // Safety: this call alone writes these numbers of y.
                    unsafe { b.f32s_mut(3, row * all + p.first..row * all + p.first + p.rows) }.copy_from_slice(y);
                }
            }
        }),
    }
}

/// `groups` of a joint product: every matrix begins with a workgroup of its own.
pub fn joint_groups(parts: &[Part], count: usize, shape: Shape) -> [u32; 3] {
    groups(parts.iter().map(|p| p.rows.div_ceil(shape.rows())).sum::<usize>() * shape.rows(), count, shape)
}

/// The bindings of a product beside `pp`.
const PRODUCTS: &str = "@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
";

/// (groups of positions, at most 256 tiles of a workgroup's rows, the rest of the tiles).
pub fn groups(rows: usize, count: usize, shape: Shape) -> [u32; 3] {
    let tiles = rows.div_ceil(shape.rows());
    [count.div_ceil(shape.positions()) as u32, tiles.min(256) as u32, tiles.div_ceil(256) as u32]
}

/// Bytes of a matrix in VRAM: whole vec4s, as the kernels read it. A matrix whose units are a multiple of 16 fills them.
pub fn bytes(weights: Weights, rows: usize, cols: usize) -> usize {
    let units = rows * cols / 32;
    let bytes = match weights {
        Weights::Q8 => 34 * units,
        Weights::Mxfp4 => 17 * units,
        Weights::Bf16 => 64 * units,
        Weights::F32 => 128 * units,
        Weights::Kq(kq) => kk::vram_bytes(kq, rows, cols),
    };
    bytes.next_multiple_of(16)
}

/// Where row `r` lies in the bytes of a matrix in VRAM: the first byte of each stretch of it, and how long it is.
pub fn row(weights: Weights, rows: usize, cols: usize, r: usize) -> Vec<(usize, usize)> {
    match weights {
        Weights::Q8 => vec![(r * cols, cols), (rows * cols + r * cols / 16, cols / 16)],
        Weights::Mxfp4 => vec![(r * cols / 2, cols / 2), (rows * cols / 2 + r * cols / 32, cols / 32)],
        Weights::Bf16 => vec![(2 * r * cols, 2 * cols)],
        Weights::F32 => vec![(4 * r * cols, 4 * cols)],
        Weights::Kq(kq) => kk::stretches(kq, r * cols / 256, cols / 256, rows * cols / 256),
    }
}

/// Random matrices as VRAM has them, and a product written from the definition of order U.
#[cfg(test)]
pub(crate) mod made {
    use super::*;
    use crate::gpu::Gpu;
    use crate::nemo_kernels::testing::{Room, numbers};

    /// `testing::same_on_the_card` for many kernels on one device.
    pub fn same(gpu: &Gpu, kernel: &Kernel, room: Room, groups: [u32; 3]) {
        let (mut twin, mut card) = (room.clone(), room);
        twin.twin(kernel, groups);
        card.card(gpu, kernel, groups);
        for (i, (t, c)) in twin.0.iter().zip(&card.0).enumerate() {
            if let Some(k) = (0..t.len()).find(|&k| t[k] != c[k]) {
                panic!("{} {groups:?}: word {k} of binding {i}: the twin {:08x}, the card {:08x}", kernel.name, t[k], c[k]);
            }
        }
    }

    pub const ALL: [Weights; 4] = [Weights::Q8, Weights::Mxfp4, Weights::Bf16, Weights::F32];
    /// ggml's packings that the model's files have, for matrices whose rows are whole blocks of 256.
    pub const PACKED: [Weights; 9] = [Weights::Kq(Kq::Q4k), Weights::Kq(Kq::Iq4xs), Weights::Kq(Kq::Iq3s), Weights::Kq(Kq::Iq3xxs), Weights::Kq(Kq::Iq2s), Weights::Kq(Kq::Iq2xs), Weights::Kq(Kq::Iq2xxs), Weights::Kq(Kq::Iq1m), Weights::Kq(Kq::Iq1s)];

    /// Random blocks of one of ggml's packings as a file has them, each block's d one of `scales` (half floats), and dmin a half of it.
    pub fn blocks(kq: Kq, blocks: usize, seed: u64, scales: &[u16]) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u32
        };
        let mut all: Vec<u8> = (0..blocks * kq.block_bytes()).map(|_| next() as u8).collect();
        for block in all.chunks_exact_mut(kq.block_bytes()) {
            let d = scales[next() as usize % scales.len()];
            match kq {
                // Its d is the upper nibbles of its four words of scales.
                Kq::Iq1m => (0..4).for_each(|i| block[49 + 2 * i] = block[49 + 2 * i] & 0x0f | ((d >> (4 * i) & 15) as u8) << 4),
                Kq::Q4k => {
                    block[..2].copy_from_slice(&d.to_le_bytes());
                    block[2..4].copy_from_slice(&(if d & 0x7c00 > 0x0400 { d - 0x0400 } else { d }).to_le_bytes());
                }
                _ => block[..2].copy_from_slice(&d.to_le_bytes()),
            }
        }
        all
    }

    /// `blocks` as VRAM has them.
    fn packed(kq: Kq, stored: &[u8]) -> Vec<u32> {
        let mut vram = vec![0; kk::vram_bytes(kq, stored.len() / kq.block_bytes(), 256)];
        kk::pack(kq, stored, &mut vram);
        vram.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
    }

    /// Random codes of every value; scales of Q8_0 near 1e-3 with a zero and a denormal half float among them, exponents of
    /// MXFP4 from 61 to 126, the other two's weights near 0.05.
    pub fn matrix(weights: Weights, rows: usize, cols: usize, seed: u64) -> Vec<u32> {
        if let Weights::Kq(kq) = weights {
            return packed(kq, &blocks(kq, rows * cols / 256, seed, &[0x1400, 0x1555, 0x0c01, 0x1abc, 0x9321]));
        }
        let units = rows * cols / 32;
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u32
        };
        let mut words: Vec<u32> = match weights {
            Weights::Q8 => (0..units * 8).map(|_| next()).collect(),
            Weights::Mxfp4 => (0..units * 4).map(|_| next()).collect(),
            Weights::Bf16 => numbers(seed, units * 32, 0.05).chunks_exact(2).map(|v| v[0].to_bits() >> 16 | v[1].to_bits() & 0xffff_0000).collect(),
            Weights::F32 => numbers(seed, units * 32, 0.05).iter().map(|v| v.to_bits()).collect(),
            Weights::Kq(_) => unreachable!("answered above"),
        };
        let mut heads: Vec<u8> = match weights {
            Weights::Q8 => (0..units)
                .flat_map(|u| match u % 97 {
                    13 => 0u16,
                    29 => next() as u16 & 1023,
                    _ => ((4 + next() % 3) << 10 | next() & 1023) as u16,
                }.to_le_bytes())
                .collect(),
            Weights::Mxfp4 => (0..units).map(|_| (61 + next() % 66) as u8).collect(),
            _ => vec![],
        };
        heads.resize(bytes(weights, rows, cols) - 4 * words.len(), 0);
        words.extend(heads.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())));
        words
    }

    /// The matrix with the heads and weights at the ends of what a file may hold: scales of Q8_0 that are zeros of both
    /// signs, denormal, the greatest and below 0; exponents 2, 3, 253 and 254 of MXFP4 (from 253 on without the levels that
    /// would leave f32); in the other two zeros of both signs, denormals and large weights among the usual ones.
    pub fn at_the_ends(weights: Weights, rows: usize, cols: usize, seed: u64) -> Vec<u32> {
        if let Weights::Kq(kq) = weights {
            return packed(kq, &blocks(kq, rows * cols / 256, seed, &[0, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x5bff, 0xdbff, 0x1234, 0x9234]));
        }
        let mut words = matrix(weights, rows, cols, seed);
        let units = rows * cols / 32;
        let mut turn = seed as usize;
        let mut one_of = |of: &[u32]| {
            turn = turn.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
            of[(turn >> 8) % of.len()]
        };
        match weights {
            Weights::Q8 => {
                for k in 0..units {
                    let head = one_of(&[0, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x7bff, 0xfbff, 0x1234, 0x9234, 0x1555]);
                    let (word, shift) = (units * 8 + k / 2, 16 * (k % 2));
                    words[word] = words[word] & !(0xffff << shift) | head << shift;
                }
            }
            Weights::Mxfp4 => {
                for k in 0..units {
                    let head = one_of(&[2, 2, 3, 20, 61, 100, 126, 126, 253, 254]);
                    let (word, shift) = (units * 4 + k / 4, 8 * (k % 4));
                    words[word] = words[word] & !(0xff << shift) | head << shift;
                    if head >= 253 {
                        words[4 * k..4 * k + 4].iter_mut().for_each(|codes| *codes &= 0xbbbb_bbbb); // levels 0 to 3
                    }
                }
            }
            Weights::Bf16 => words.iter_mut().step_by(3).for_each(|w| *w = one_of(&[0x8000_0000, 0x0001_8001, 0x007f_807f, 0x0080_8080, 0x5f00_df00, 0x3f80_0000])),
            Weights::F32 => words.iter_mut().step_by(3).for_each(|w| *w = one_of(&[0, 0x8000_0000, 1, 0x8000_0001, 0x007f_ffff, 0x807f_ffff, 0x0080_0000, 0x5f00_0000, 0xdf00_0000])),
            Weights::Kq(_) => unreachable!("answered above"),
        }
        words
    }

    /// Vectors of zeros of both signs, denormals and numbers from 2^-126 to 1.
    pub fn vectors_at_the_ends(seed: u64, count: usize) -> Vec<f32> {
        let sizes = [0.0, -0.0, 1.0, 1e-3, -1e-12, 1e-30, 2f32.powi(-126), 3e-39, -1e-44, 1.0];
        numbers(seed, count, 1.0).iter().enumerate().map(|(i, v)| v.clamp(-1.0, 1.0) * sizes[(i * 7 + i / 32 * 3 + seed as usize) % 10]).collect()
    }

    /// Weight `col` of row `row`, from the packings' descriptions.
    pub fn weight(weights: Weights, words: &[u32], rows: usize, cols: usize, row: usize, col: usize) -> f32 {
        let byte = |i: usize| words[i / 4] >> (8 * (i % 4)) & 255;
        let (i, units) = (row * cols + col, rows * cols / 32);
        let (unit, j) = (i / 32, i % 32);
        match weights {
            Weights::Q8 => {
                let scale = byte(32 * units + 2 * unit) | byte(32 * units + 2 * unit + 1) << 8;
                let (exponent, fraction) = ((scale >> 10 & 31) as i32, (scale & 1023) as f32);
                let size = if exponent == 0 { fraction * 2f32.powi(-24) } else { (1024.0 + fraction) * 2f32.powi(exponent - 25) };
                let scale = if scale >> 15 == 0 { size } else { -size };
                scale * byte(i) as u8 as i8 as f32
            }
            Weights::Mxfp4 => {
                let code = byte(16 * unit + j % 16) >> (4 * (j / 16)) & 15;
                let level = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0][code as usize & 7];
                level * if code & 8 == 0 { 1.0 } else { -1.0 } * 2f32.powi(byte(16 * units + unit) as i32 - 128)
            }
            Weights::Bf16 => f32::from_bits((words[i / 2] >> (16 * (i % 2)) & 0xffff) << 16),
            Weights::F32 => f32::from_bits(words[i]),
            Weights::Kq(kq) => {
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let (mut block, mut out) = (vec![0; kq.block_bytes()], [0f32; 256]);
                kk::block_of(kq, &bytes, rows * cols / 256, i / 256, &mut block);
                kq.dequantize(&block, &mut out);
                out[i % 256]
            }
        }
    }

    /// The sum of w[i] * x[i] over a row in order U: what is left at place i of k sums is what was left at i and at i + k
    /// of twice as many.
    pub fn row(w: impl Fn(usize) -> f32, x: &[f32]) -> f32 {
        fn left(sums: &[f32], k: usize, i: usize) -> f32 {
            if k == 32 { sums[i] } else { left(sums, 2 * k, i) + left(sums, 2 * k, i + k) }
        }
        let sums: Vec<f32> = (0..32).map(|j| (0..x.len()).filter(|i| i / 32 % 32 == j).fold(0.0, |s, i| w(i).mul_add(x[i], s))).collect();
        left(&sums, 1, 0)
    }

    /// Vectors near 1 with zeros among them.
    pub fn vectors(seed: u64, count: usize) -> Vec<f32> {
        let mut x = numbers(seed, count, 1.0);
        x.iter_mut().step_by(41).for_each(|v| *v = 0.0);
        x
    }
}

#[cfg(test)]
mod tests {
    use super::made::{ALL, PACKED, at_the_ends, matrix, row, same, vectors, vectors_at_the_ends, weight};
    use super::*;
    use crate::gpu::Gpu;

    /// A product of some of a matrix's rows gives the numbers of `product` at their place, and leaves the others as they are.
    #[test]
    fn a_part_writes_its_own_rows() {
        let (rows, cols, first, all, count) = (70, 768, 5, 101, 3);
        let gpu = Gpu::of_a_test();
        for weights in [Weights::Q8, Weights::Bf16, Weights::Kq(Kq::Iq3s)] {
            let (words, x) = (matrix(weights, rows, cols, 3), vectors(4, count * cols));
            let room = |y: usize| Room::new(Pos { pos: 0, count: count as u32, copy: 0, to: 0 }, [words.clone(), floats(&x), vec![LEFT; y]]);
            for shape in [Shape::Row, Shape::Halves(8, 4), Shape::Many { positions: 8, ahead: false }, SHAPES[8]] {
                let (mut whole, mut some) = (room(count * rows), room(count * all));
                let kernel = part(weights, rows, cols, End::Plain, shape, first, all);
                whole.twin(&product(weights, rows, cols, End::Plain, shape), groups(rows, count, shape));
                some.twin(&kernel, groups(rows, count, shape));
                for (row, y) in some.0[3].chunks_exact(all).enumerate() {
                    assert_eq!(y[first..first + rows], whole.0[3][row * rows..][..rows], "{weights:?} {shape}");
                    assert!(y[..first].iter().chain(&y[first + rows..]).all(|v| *v == LEFT));
                }
                if let Some(gpu) = &gpu {
                    same(gpu, &kernel, room(count * all), groups(rows, count, shape));
                }
            }
        }
    }

    /// ggml's packings: the twin is the definition, and the card gives its bits in every shape, with usual scales and with those at
    /// the ends of what a half float holds.
    #[test]
    fn ggmls_packings_are_the_definition_everywhere() {
        let (rows, cols) = (70, 768);
        let gpu = Gpu::of_a_test();
        for weights in PACKED {
            for ends in [false, true] {
                let words = if ends { at_the_ends(weights, rows, cols, 5) } else { matrix(weights, rows, cols, 5) };
                let x = if ends { vectors_at_the_ends(9, 3 * cols) } else { vectors(9, 3 * cols) };
                let room = |count: usize| Room::new(Pos { pos: 0, count: count as u32, copy: 0, to: 0 }, [words.clone(), floats(&x[..count * cols]), vec![0; count * rows]]);
                let mut twin = room(3);
                let kernel = product(weights, rows, cols, End::Plain, Shape::Row);
                twin.twin(&kernel, groups(rows, 3, Shape::Row));
                let y = twin.f32s(3);
                for r in [0, 1, 33, 69] {
                    let want = row(|c| weight(weights, &words, rows, cols, r, c), &x[2 * cols..]);
                    assert_eq!(y[2 * rows + r].to_bits(), want.to_bits(), "{weights:?} row {r}, ends {ends}");
                }
                let Some(gpu) = &gpu else { continue };
                for (i, shape) in SHAPES.into_iter().enumerate() {
                    for count in [1, 3] {
                        let end = if (i + count) % 2 == 0 { End::Phi } else { End::Plain };
                        same(gpu, &product(weights, rows, cols, end, shape), room(count), groups(rows, count, shape));
                    }
                }
            }
        }
    }
    /// Some rows of a matrix, each brought to its place in a small one stretch by stretch, are the small one's rows.
    #[test]
    fn rows_brought_into_a_matrix_of_few() {
        let (rows, cols, some) = (70, 768, [5, 69, 0]);
        for weights in PACKED.into_iter().chain([Weights::Q8, Weights::Mxfp4, Weights::Bf16, Weights::F32]) {
            let words = matrix(weights, rows, cols, 5);
            let from: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut few = vec![0u8; bytes(weights, some.len(), cols)];
            for (at, r) in some.into_iter().enumerate() {
                let (its, there) = (super::row(weights, rows, cols, r), super::row(weights, some.len(), cols, at));
                assert_eq!(its.len(), there.len());
                for ((from_at, bytes), (to, room)) in its.into_iter().zip(there) {
                    assert!(bytes == room && (from_at | to | bytes) % 2 == 0, "{weights:?}");
                    few[to..][..bytes].copy_from_slice(&from[from_at..][..bytes]);
                }
            }
            let few: Vec<u32> = few.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
            for (at, r) in some.into_iter().enumerate() {
                for c in 0..cols {
                    assert_eq!(weight(weights, &few, some.len(), cols, at, c).to_bits(), weight(weights, &words, rows, cols, r, c).to_bits(), "{weights:?} row {r}, weight {c}");
                }
            }
            // The real model's rows go by copies of whole words.
            assert!(super::row(weights, 262_144, 3072, 70_001).iter().all(|&(at, bytes)| at % 4 == 0 && bytes % 4 == 0), "{weights:?}");
        }
    }

    /// Every kind of shape, and of `Teams` those with the grid in memory and in the workgroup's own, with rows that share a thread and with
    /// squads.
    const SHAPES: [Shape; 9] = [
        Shape::Row,
        Shape::Halves(8, 4),
        Shape::Halves(4, 3),
        Shape::Many { positions: 8, ahead: false },
        Shape::Many { positions: 16, ahead: true },
        Shape::Teams { teams: 1, rows: 1, positions: 1 },
        Shape::Teams { teams: 2, rows: 2, positions: 2 },
        Shape::Teams { teams: 8, rows: 1, positions: 1 },
        Shape::Teams { teams: 8, rows: 4, positions: 2 },
    ];

    /// The teams, and `Many` with its units asked for ahead, with rows of other lengths and with the packings that are not ggml's of 256 weights.
    #[test]
    fn teams_on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        for (i, cols) in [256, 1536, 3072, 4096].into_iter().enumerate() {
            for (k, shape) in SHAPES[4..].iter().enumerate() {
                let weights = PACKED[(4 * i + k) % PACKED.len()];
                let x = vectors_at_the_ends(i as u64, 3 * cols);
                same(&gpu, &product(weights, 37, cols, End::Plain, *shape), room(weights, 37, cols, 3, &x), groups(37, 3, *shape));
                on_the_card(&gpu, ALL[(i + k) % 4], 37, cols, End::Phi, 2, *shape, 1.0);
            }
        }
    }

    /// Several matrices in one dispatch give what each gives alone, and the numbers between them stay.
    #[test]
    fn a_joint_product_is_its_parts() {
        let (cols, all, count) = (768, 200, 5);
        let gpu = Gpu::of_a_test();
        let (mut at, mut first, mut words) = (0, 3, vec![]);
        let parts: Vec<Part> = [(PACKED[1], 24), (PACKED[2], 37), (Weights::Bf16, 5), (PACKED[2], 16), (PACKED[5], 33), (Weights::Q8, 9), (PACKED[0], 40)]
            .into_iter()
            .enumerate()
            .map(|(k, (weights, rows))| {
                let part = Part { weights, rows, at, first };
                words.extend(matrix(weights, rows, cols, k as u64 + 1));
                words.resize(words.len().next_multiple_of(64), 0xdead_beef);
                (at, first) = (4 * words.len(), first + rows + 1);
                part
            })
            .collect();
        let x = vectors(6, count * cols);
        let room = |count: usize| Room::new(Pos { pos: 0, count: count as u32, copy: 0, to: 0 }, [words.clone(), floats(&x[..count * cols]), vec![LEFT; count * all]]);
        for (shape, count) in [(joint_shape(1), 1), (joint_shape(2), 2), (joint_shape(3), 3), (joint_shape(4), 5), (joint_shape(5), 5), (joint_shape(64), 5), (SHAPES[6], 3)] {
            let (kernel, groups) = (joint(&parts, cols, all, shape), joint_groups(&parts, count, shape));
            let (mut twin, mut apart) = (room(count), room(count));
            twin.twin(&kernel, groups);
            for p in &parts {
                let mut own = Room(apart.0.clone());
                own.0[1] = words[p.at / 4..][..bytes(p.weights, p.rows, cols) / 4].to_vec();
                own.twin(&part(p.weights, p.rows, cols, End::Plain, shape, p.first, all), super::groups(p.rows, count, shape));
                apart.0[3] = own.0.pop().unwrap();
            }
            assert!(twin == apart, "{shape}");
            if let Some(gpu) = &gpu {
                same(gpu, &kernel, room(count), groups);
            }
        }
    }
    use crate::nemo::shape::Shape as Model;
    use crate::nemo_kernels::testing::{Room, floats, text_is_sound};
    use crate::nemo_kernels::Pos;

    const FEW: Shape = Shape::Halves(8, 4);
    const MANY: [Shape; 3] = [Shape::Many { positions: 16, ahead: true }, Shape::Many { positions: 16, ahead: false }, Shape::Many { positions: 8, ahead: false }];

    /// What stands where a kernel writes nothing.
    const LEFT: u32 = 0x7fc0_1234;

    fn room(weights: Weights, rows: usize, cols: usize, count: usize, x: &[f32]) -> Room {
        let pos = Pos { pos: 7, count: count as u32, copy: 0, to: 0 };
        Room::new(pos, [matrix(weights, rows, cols, 5), floats(x), vec![LEFT; (count + 1) * rows]])
    }

    /// The matrices of a model of this shape that a product is for.
    fn matrices(m: &Model) -> Vec<(usize, usize)> {
        let (d, a, e) = (&m.delta, &m.attention, &m.moe);
        let mut all = vec![(d.rows(), m.width), (m.width, d.inner()), (a.rows(), m.width), (m.width, a.inner())];
        all.extend([(a.idx_heads * a.idx_key, m.width), (a.idx_heads, m.width)]);
        all.extend([(m.dense, m.width), (m.width, m.dense), (e.ff, m.width), (m.width, e.ff)]);
        all.extend([(e.experts, m.width), (e.latent, m.width), (m.width, e.latent), (e.ff, e.latent), (e.latent, e.ff), (m.vocab, m.width)]);
        all
    }

    #[test]
    fn the_texts_make_kernels() {
        for (rows, cols) in [Model::nano(), Model::small(6)].iter().flat_map(matrices) {
            for weights in ALL {
                for shape in [Shape::Row, FEW] {
                    text_is_sound(&product(weights, rows, cols, End::Plain, shape));
                    text_is_sound(&product(weights, rows, cols, End::Phi, shape));
                }
                MANY.iter().for_each(|&many| text_is_sound(&product(weights, rows, cols, End::Phi, many)));
            }
        }
    }

    #[test]
    fn shapes_by_name() {
        let text = "18528x3072@1=8x1,4096x3072@2=8t1x2,18528x3072@5-8=m8a,BF16:512x3072@64+=row,IQ4_XS:4096x3072@1=m8";
        let shapes: Shapes = text.parse().unwrap();
        assert_eq!(shapes.0.iter().map(Named::to_string).collect::<Vec<_>>().join(","), text);
        let q8 = Weights::Q8;
        assert_eq!([1, 5, 8].map(|n| shapes.of(q8, 18_528, 3072, n)), [Shape::Halves(8, 1), Shape::Many { positions: 8, ahead: true }, Shape::Many { positions: 8, ahead: true }]);
        assert_eq!([(18_528, 3072, 2), (18_528, 3072, 9), (512, 3072, 63), (4096, 768, 64)].map(|(r, c, n)| shapes.of(q8, r, c, n) == shape(q8, r, c, n)), [true; 4]);
        assert_eq!((shapes.of(Weights::Bf16, 512, 3072, 4096), shapes.of(q8, 512, 3072, 4096)), (Shape::Row, shape(q8, 512, 3072, 4096)));
        assert_eq!("".parse(), Ok(Shapes::default()));
        for wrong in ["18528x3072=row", "18528@1=row", "1x32@6=row", "1x32@1", "1x32@1=m0", "1x32@1=m33", "1x32@1=8x8", "1x32@1=x4", "1x32@1=rows", "1x32@1=2t8x8", "1x32@1=t1x1", "1x32@1=0t1x1", "Q5_K:64x256@1=row", "Q6_K:64x256@1=row"] {
            assert!(wrong.parse::<Shapes>().is_err(), "{wrong}");
        }
        // Whatever the lengths have in common, `shape` gives all of them one.
        for (rows, cols) in matrices(&Model::nano()) {
            for (at, from) in LENGTHS.iter().enumerate() {
                let to = LENGTHS.get(at + 1).map_or(4096, |next| next.1 - 1);
                assert!(ALL.into_iter().chain(PACKED).all(|w| (from.1..=to).all(|n| shape(w, rows, cols, n) == shape(w, rows, cols, from.1))), "{rows} x {cols}, {}", from.0);
            }
        }
        // What a workgroup takes is what its text says.
        for shape in [Shape::Row, FEW, Shape::Halves(16, 2), SHAPES[6], SHAPES[8], MANY[0], MANY[2], Shape::Many { positions: 1, ahead: false }] {
            for cols in [768, 12_288] {
                let (text, (threads, bytes)) = (product(Weights::Q8, 64, cols, End::Plain, shape).text, shape.takes(Weights::Q8, cols));
                assert!(text.contains(&format!("@workgroup_size({threads})")), "{shape}");
                let words = match shape {
                    Shape::Row => "array<f32, 32>;".to_string(),
                    Shape::Halves(rows, positions) => { assert_eq!(bytes, 256 * rows * positions); "array<f32, R * T * 64u>;".to_string() }
                    Shape::Many { .. } | Shape::Teams { .. } => format!("array<f32, {}>;", bytes / 4),
                };
                assert!(text.contains(&words), "{shape}, {cols}");
            }
        }
        let small = wgpu::Limits { max_compute_invocations_per_workgroup: 256, max_compute_workgroup_size_x: 256, max_compute_workgroup_storage_size: 16_384, ..Default::default() };
        assert_eq!(shapes.too_large(&small).map(|n| n.shape), Some(Shape::Many { positions: 8, ahead: true }));
        assert_eq!("64x64@1=8x4,64x64@2=row".parse::<Shapes>().unwrap().too_large(&small), None);
    }

    /// What a kernel has in workgroup memory, its packing's grid and levels too, is what `takes` says: a card is not given a shape for which it
    /// has no room. 32 KB, which other kernels of the model need as well, hold every default.
    #[test]
    fn workgroup_memory_is_counted_whole() {
        for weights in ALL.into_iter().chain(PACKED) {
            for shape in SHAPES {
                for cols in [768, 3072] {
                    let module = naga::front::wgsl::parse_str(&product(weights, 64, cols, End::Phi, shape).text).unwrap();
                    let shared = module.global_variables.iter().filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup);
                    let bytes: usize = shared.map(|(_, v)| module.types[v.ty].inner.size(module.to_ctx()) as usize).sum();
                    assert_eq!(shape.takes(weights, cols), (module.entry_points[0].workgroup_size[0] as usize, bytes), "{weights} {shape}, {cols}");
                }
            }
        }
        let iq2s = Weights::Kq(Kq::Iq2s);
        let holds = |bytes| wgpu::Limits { max_compute_invocations_per_workgroup: 1024, max_compute_workgroup_size_x: 1024, max_compute_workgroup_storage_size: bytes, ..Default::default() };
        assert_eq!([16_384, 32_768].map(|bytes| SHAPES[7].fits(iq2s, 3072, &holds(bytes))), [false, true]);
        for (rows, cols) in matrices(&Model::nano()) {
            for weights in ALL.into_iter().chain(PACKED) {
                assert!(LENGTHS.iter().all(|l| shape(weights, rows, cols, l.1).fits(weights, cols, &holds(32_768))), "{weights} {rows} x {cols}");
            }
        }
    }

    #[test]
    fn a_dispatch_reaches_every_row() {
        for (rows, count, shape) in [(18_528, 5, FEW), (18_528, 1, Shape::Row), (262_144, 16, FEW), (262_144, 16, MANY[1]), (18_528, 1024, MANY[0]), (18_528, 9, MANY[2]), (1, 1, FEW), (4, 3, Shape::Row)] {
            let [positions, y, z] = groups(rows, count, shape).map(|g| g as usize);
            assert!(positions * shape.positions() >= count && y * z * shape.rows() >= rows && y <= 256 && z <= 65_535);
            assert!((z - 1) * 256 * shape.rows() < rows, "no plane of groups for nothing");
        }
    }

    #[test]
    fn the_bytes_are_the_files() {
        assert_eq!((bytes(Weights::Mxfp4, 4096, 768), bytes(Weights::Q8, 262_144, 3072)), (1_671_168, 855_638_016));
        assert_eq!((bytes(Weights::Q8, 1, 32), bytes(Weights::Mxfp4, 3, 32), bytes(Weights::Bf16, 3, 32)), (48, 64, 192));
    }

    #[test]
    fn the_twin_is_the_definition() {
        for weights in ALL {
            for cols in [32, 64, 128, 256, 768, 1536, 3072, 4096, 12_288] {
                for (end, ends) in [(End::Plain, false), (End::Phi, false), (End::Plain, true), (End::Phi, true)] {
                    let (rows, count) = (67, 3);
                    let x = if ends { vectors_at_the_ends(3, count * cols) } else { vectors(3, count * cols) };
                    let mut room = room(weights, rows, cols, count, &x);
                    if ends {
                        room.0[1] = at_the_ends(weights, rows, cols, 4);
                    }
                    room.twin(&product(weights, rows, cols, end, Shape::Row), groups(rows, count, Shape::Row));
                    for (at, x) in x.chunks_exact(cols).enumerate() {
                        for r in 0..rows {
                            let sum = row(|c| weight(weights, &room.0[1], rows, cols, r, c), x);
                            let want = if end == End::Phi { functions::phi(sum) } else { sum };
                            assert_eq!(f32::from_bits(room.0[3][at * rows + r]).to_bits(), want.to_bits(), "{weights:?} {cols} {end:?}, at the ends {ends}: position {at}, row {r}");
                        }
                    }
                    assert!(room.0[3][count * rows..].iter().all(|v| *v == LEFT), "nothing behind the run");
                }
            }
        }
    }

    #[test]
    fn a_run_gives_the_bits_of_its_positions_alone() {
        let (rows, cols, count) = (130, 768, 5);
        let x = vectors(9, count * cols);
        for weights in ALL {
            let mut all = room(weights, rows, cols, count, &x);
            all.twin(&product(weights, rows, cols, End::Phi, FEW), groups(rows, count, FEW));
            for (at, x) in x.chunks_exact(cols).enumerate() {
                let mut one = room(weights, rows, cols, 1, x);
                one.twin(&product(weights, rows, cols, End::Phi, Shape::Row), groups(rows, 1, Shape::Row));
                assert_eq!(one.0[3][..rows], all.0[3][at * rows..][..rows]);
            }
        }
    }

    /// The card against the twin, which knows no shape.
    #[allow(clippy::too_many_arguments)]
    fn on_the_card(gpu: &Gpu, weights: Weights, rows: usize, cols: usize, end: End, count: usize, shape: Shape, size: f32) {
        let x: Vec<f32> = vectors(count as u64, count * cols).iter().map(|v| v * size).collect();
        same(gpu, &product(weights, rows, cols, end, shape), room(weights, rows, cols, count, &x), groups(rows, count, shape));
    }

    /// Rows of every number of units there is, and rows that end inside a tile.
    #[test]
    fn rows_of_every_length_on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        for (i, units) in [1, 2, 4, 8, 24, 48, 96, 128, 384].into_iter().enumerate() {
            for (k, weights) in ALL.into_iter().enumerate() {
                let end = if (i + k) % 2 == 0 { End::Plain } else { End::Phi };
                on_the_card(&gpu, weights, 37, 32 * units, end, 3, Shape::Row, 1.0);
                on_the_card(&gpu, weights, 37, 32 * units, end, 5, FEW, 1.0);
                if i % 4 == k {
                    on_the_card(&gpu, weights, 67, 32 * units, end, 9, MANY[i % 3], 1.0);
                }
            }
        }
    }

    /// Sums whose products are denormal.
    #[test]
    fn numbers_near_nothing_on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        for (i, weights) in ALL.into_iter().enumerate() {
            on_the_card(&gpu, weights, 64, 768, End::Plain, 1, Shape::Row, 1e-37);
            on_the_card(&gpu, weights, 64, 768, End::Plain, 4, FEW, 1e-37);
            on_the_card(&gpu, weights, 64, 768, End::Plain, 16, MANY[i % 3], 1e-37);
        }
    }

    /// Weights and inputs at the ends of their ranges, in runs that leave a group's positions unused, and matrices that fill a
    /// part of a half, one half, or a part of the second.
    #[test]
    fn numbers_at_the_ends_on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        for (k, (rows, cols)) in [(1, 32), (7, 64), (15, 3072), (17, 1536)].into_iter().enumerate() {
            for (i, weights) in ALL.into_iter().enumerate() {
                for (count, shape) in [(2, Shape::Row), (1, FEW), (2, FEW), (5, FEW), ([17, 1, 3][(i + k) % 3], MANY[(i + k) % 3])] {
                    let seed = (100 * k + 10 * count + shape.positions()) as u64;
                    let end = if seed % 4 < 2 { End::Plain } else { End::Phi };
                    let mut room = room(weights, rows, cols, count, &vectors_at_the_ends(seed, count * cols));
                    room.0[1] = at_the_ends(weights, rows, cols, seed);
                    same(&gpu, &product(weights, rows, cols, end, shape), room, groups(rows, count, shape));
                }
            }
        }
    }

    /// A sum that is denormal decides how the next, much greater term is rounded where that lies halfway between two floats:
    /// a card that took it for 0 would give another last bit.
    #[test]
    fn a_denormal_decides_a_tie_on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let (rows, cols) = (18_528, 3072);
        let kinds = [0.0, -0.0, 1.0e6, -1.0e6, 3.0e5, -2.5e5, 1.0e-30, -1.0e-30, 5.0e-40, -5.0e-40, 1.0, -1.0, 0.33333334, -7.0e-3];
        let x: Vec<f32> = vectors(21, cols).iter().map(|v| kinds[(v.to_bits() >> 4) as usize % kinds.len()]).collect();
        let kernel = product(Weights::Q8, rows, cols, End::Plain, Shape::Row);
        let [kept, flushed] = [false, true].map(|flush| {
            let x: Vec<f32> = x.iter().map(|v| if flush && v.is_subnormal() { 0.0 } else { *v }).collect();
            let mut room = room(Weights::Q8, rows, cols, 1, &x);
            room.twin(&kernel, groups(rows, 1, Shape::Row));
            room.0.remove(3)
        });
        assert_ne!(kept, flushed, "inputs that show it");
        for shape in [Shape::Row, FEW, MANY[0], MANY[1], MANY[2]] {
            same(&gpu, &product(Weights::Q8, rows, cols, End::Plain, shape), room(Weights::Q8, rows, cols, 1, &x), groups(rows, 1, shape));
        }
    }

    /// The model's own matrices, each in the first two shapes, runs of 1, 3 and 5 positions in turn.
    #[test]
    fn the_models_sizes_on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let every: Vec<(Weights, usize, usize)> = [(3072, 1536), (4096, 768), (768, 4096), (12_288, 3072), (3072, 12_288)].into_iter().flat_map(|(r, c)| ALL.map(|w| (w, r, c))).collect();
        for (i, (weights, rows, cols)) in [(Weights::Q8, 18_528, 3072), (Weights::Bf16, 512, 3072), (Weights::F32, 4, 3072)].into_iter().chain(every).enumerate() {
            let end = if rows > cols { End::Phi } else { End::Plain };
            on_the_card(&gpu, weights, rows, cols, end, [1, 3, 5][i % 3], Shape::Row, 1.0);
            on_the_card(&gpu, weights, rows, cols, end, [5, 1, 3][i % 3], FEW, 1.0);
        }
    }

    /// Every shape against the twin, word for word, behind the run's rows too: the matrices of these models at lengths that
    /// fill a workgroup's positions and that do not, with ordinary numbers and with numbers at the ends of their ranges.
    fn runs(models: &[Model], counts: &[usize]) {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let mut sizes: Vec<(usize, usize)> = models.iter().flat_map(matrices).filter(|s| s.0 < 262_144).collect();
        sizes.sort();
        sizes.dedup();
        for (rows, cols) in sizes {
            let end = if rows > cols && rows != 18_528 { End::Phi } else { End::Plain };
            let made = [FEW, MANY[0], MANY[1], MANY[2]].map(|shape| {
                let kernel = product(Weights::Q8, rows, cols, end, shape);
                (shape, crate::precise::kernel(&gpu, &kernel.text, &kernel.constants, &kernel.access), kernel)
            });
            for &count in counts {
                for ends in [false, true] {
                    let x = if ends { vectors_at_the_ends(count as u64, count * cols) } else { vectors(count as u64, count * cols) };
                    let mut room = room(Weights::Q8, rows, cols, count, &x);
                    if ends {
                        room.0[1] = at_the_ends(Weights::Q8, rows, cols, count as u64);
                    }
                    let mut twin = room.clone();
                    twin.twin(&made[0].2, groups(rows, count, FEW));
                    for (shape, pipeline, kernel) in &made {
                        let mut card = room.clone();
                        card.compiled(&gpu, pipeline, kernel, groups(rows, count, *shape));
                        assert!(card.0[3] == twin.0[3], "{} at {count} positions, at the ends {ends}", kernel.name);
                    }
                }
            }
        }
    }

    /// Every way over a sum's units (`Walk`), also where the last units are not two or are not there for every sum, with an odd number of
    /// positions a group too; and the parts of a run that go over the matrix together (`side_by_side`): some, all, and all with some behind.
    #[test]
    fn walks_and_bands_on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let [q4k, iq4xs, iq3s] = [Kq::Q4k, Kq::Iq4xs, Kq::Iq3s].map(Weights::Kq);
        let ways = [(Weights::Q8, 128, Walk::Two), (Weights::Q8, 136, Walk::Two), (Weights::Bf16, 172, Walk::Two), (Weights::Q8, 96, Walk::All), (iq4xs, 96, Walk::Lines), (iq3s, 128, Walk::Lines), (q4k, 128, Walk::Lines), (q4k, 96, Walk::All), (iq3s, 136, Walk::Two)];
        for (i, (weights, units, how)) in ways.into_iter().enumerate() {
            assert_eq!((walk(weights, units, true), walk(weights, units, false)), (how, Walk::One));
            for positions in [16, 5] {
                let (count, cols) = ([positions * 35 - 1, positions * 16, positions * 3][i % 3], 32 * units);
                let shape = Shape::Many { positions, ahead: true };
                same(&gpu, &product(weights, 130, cols, End::Plain, shape), room(weights, 130, cols, count, &vectors(i as u64, count * cols)), groups(130, count, shape));
            }
        }
        assert_eq!([Weights::Q8, q4k, iq4xs].map(|w| side_by_side(w, 3072, MANY[0])), [16, 16, 1]);
    }

    /// Every length of a run in the shape `shape` gives it, on five tiles of rows and on rows of 3,072 weights: no length is left
    /// without its last positions, and nothing is written behind them.
    #[test]
    fn every_length_of_a_run_on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        for (rows, cols) in [(290, 64), (37, 3072)] {
            let mut made: Vec<(Shape, wgpu::ComputePipeline, Kernel)> = vec![];
            for count in (1..=130).chain([255, 256, 257, 1007, 1008, 1009, 1023, 1024]) {
                let shape = shape(Weights::Q8, rows, cols, count);
                if !made.iter().any(|m| m.0 == shape) {
                    let kernel = product(Weights::Q8, rows, cols, End::Plain, shape);
                    made.push((shape, crate::precise::kernel(&gpu, &kernel.text, &kernel.constants, &kernel.access), kernel));
                }
                let (_, pipeline, kernel) = made.iter().find(|m| m.0 == shape).unwrap();
                let (mut twin, groups) = (room(Weights::Q8, rows, cols, count, &vectors(count as u64, count * cols)), groups(rows, count, shape));
                let mut card = twin.clone();
                twin.twin(kernel, groups);
                card.compiled(&gpu, pipeline, kernel, groups);
                assert!(twin.0[3] == card.0[3], "{} at {count} positions", kernel.name);
            }
        }
    }

    /// As many rows as the output matrix has, and numbers of rows about a plane of 256 tiles: one full, and one row more.
    #[test]
    fn rows_of_many_planes_on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        for rows in [262_144, 16_384, 16_385, 100_001] {
            MANY.iter().for_each(|&shape| on_the_card(&gpu, Weights::Q8, rows, 32, End::Plain, 17, shape, 1.0));
        }
    }

    /// Positions that are no multiple of those whose sums workgroup memory holds at a time.
    #[test]
    fn any_number_of_positions_a_group_on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        for (units, positions) in [(24, 12), (384, 6), (48, 1), (96, 20)] {
            on_the_card(&gpu, Weights::Q8, 67, 32 * units, End::Plain, 21, Shape::Many { positions, ahead: false }, 1.0);
        }
    }

    #[test]
    fn runs_of_the_small_models_on_the_card() {
        runs(&[Model::small(6)], &[2, 8, 9, 16, 17, 31, 64, 100]);
    }

    /// Half a minute.
    #[test]
    #[ignore]
    fn runs_of_the_model_on_the_card() {
        runs(&[Model::nano()], &[2, 7, 8, 9, 16, 17, 31, 64, 100, 1024]);
    }
}
