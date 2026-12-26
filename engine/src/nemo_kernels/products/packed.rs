//! How the kernels of the products decode ggml's packings of blocks of 256 weights, as `kquant_kernels::pack` lays them out in
//! VRAM: a unit of 32 weights in as few operations as it goes, for in these packings it is the arithmetic and the looks into the
//! grids, not the card's memory, that a product waits for.
//!
//! **The grids stand as half floats.** An entry of a grid is the sizes of four or eight weights. As half floats, two in a word, a
//! size is multiplied by its unit's factor in the one operation that also makes it a 32-bit number, and the signs of two weights
//! are set by two operations on the word. Every size (62 at the most) is exact as a half float, and a weight is the exact product
//! of its size and its factor, so this order of factors gives ggml's number to the bit, the sign of a zero too.
//!
//! **Where a grid stands.** As a constant array it is memory: AMD's driver reads it through the cache of the vectors, in line
//! behind the weights that the same threads asked for. In workgroup memory it has to be written by each workgroup first, which pays
//! where many rows share it (`here`).

use crate::kquant_grids as grids;
use crate::kquants::Kq;

/// A packing's decode step (`products::Weights::decode`) and the table it looks into, if it has one.
pub(super) struct Packed {
    pub table: Option<Table>,
    pub step: &'static str,
}

/// A table that a decode step reads as `GRID[..]`: its name, the type of its entries, and they.
pub(super) struct Table {
    pub name: String,
    kind: String,
    /// Words of an entry.
    words: usize,
    entries: Vec<String>,
}

impl Table {
    /// Of entries of `words` words each.
    fn of(kq: Kq, words: Vec<Vec<u32>>) -> Table {
        let n = words[0].len();
        let list = |e: &Vec<u32>| e.iter().map(|w| format!("{w}u")).collect::<Vec<_>>().join(", ");
        Table {
            name: format!("{}_GRID", kq.name()),
            kind: if n == 1 { "u32".into() } else { format!("vec{n}<u32>") },
            words: n,
            entries: words.iter().map(|e| if n == 1 { list(e) } else { format!("vec{n}<u32>({})", list(e)) }).collect(),
        }
    }

    /// Its bytes in workgroup memory.
    pub fn bytes(&self) -> usize {
        4 * self.words * self.entries.len()
    }

    /// Its declaration as a constant array.
    pub fn constant(&self) -> String {
        format!("const {} = array<{}, {}>({});\n", self.name, self.kind, self.entries.len(), self.entries.join(", "))
    }

    /// The declaration of the table in workgroup memory, `GRID` in a decode step.
    pub fn declared(&self) -> String {
        format!("var<workgroup> grid: array<{}, {}>;\n", self.kind, self.entries.len())
    }

    /// The statements by which `threads` threads write it there.
    pub fn written(&self, threads: usize) -> String {
        let all = self.entries.len();
        let some = |from: usize| {
            let line = format!("grid[lane + {from}u] = {}[lane + {from}u];\n", self.name);
            if all - from >= threads { format!("    {line}") } else { format!("    if (lane < {}u) {{\n        {line}    }}\n", all - from) }
        };
        (0..all).step_by(threads).map(some).collect::<String>() + "    workgroupBarrier();\n"
    }
}

/// A whole number of size 2,047 at the most as a half float.
fn half(v: u32) -> u32 {
    let e = v.ilog2();
    (e + 15) << 10 | (v << (10 - e) & 1023)
}

/// The sizes of an entry as half floats, two in a word.
fn halves(sizes: &[u8]) -> Vec<u32> {
    sizes.chunks_exact(2).map(|two| half(two[0] as u32) | half(two[1] as u32) << 16).collect()
}

/// ggml's grid of -1, 0 and 1, a word an entry: its eight values plus 1 in two bits each, the first lowest.
fn ones() -> Vec<Vec<u32>> {
    grids::IQ1S_GRID.iter().map(|e| vec![e.to_le_bytes().iter().enumerate().fold(0, |word, (j, &v)| word | ((v as i8 + 1) as u32) << (2 * j))]).collect()
}

/// The decode step of a packing, or None for one that has none here.
pub(super) fn packed(kq: Kq) -> Option<Packed> {
    let fours = |grid: &[u32]| Some(Table::of(kq, grid.iter().map(|e| halves(&e.to_le_bytes())).collect()));
    let eights = |grid: &[u64]| Some(Table::of(kq, grid.iter().map(|e| halves(&e.to_le_bytes())).collect()));
    let (table, step) = match kq {
        Kq::Q4k => (None, Q4K),
        Kq::Iq4xs => (None, IQ4XS),
        Kq::Iq3s => (fours(&grids::IQ3S_GRID), IQ3S),
        Kq::Iq3xxs => (fours(&grids::IQ3XXS_GRID), IQ3XXS),
        Kq::Iq2s => (eights(&grids::IQ2S_GRID), IQ2S),
        Kq::Iq2xs => (eights(&grids::IQ2XS_GRID), IQ2XS),
        Kq::Iq2xxs => (eights(&grids::IQ2XXS_GRID), IQ2XXS),
        Kq::Iq1s => (Some(Table::of(kq, ones())), IQ1S),
        Kq::Iq1m => (Some(Table::of(kq, ones())), IQ1M),
        _ => return None,
    };
    Some(Packed { table, step })
}

/// What the steps below share.
pub(super) const SHARED: &str = r"
// The half float d of block b, of those that begin at vec4 `at`.
fn scale_of(at: u32, b: u32) -> f32 {
    return unpack2x16float(w[at + b / 8u][b / 2u % 4u])[b % 2u];
}

// d times the four half floats of g with their signs: of the weights k and k + 1 bits k and k + 16 of s, k = p and p + 2.
fn four(d: f32, g: vec2<u32>, s: u32, p: u32) -> vec4<f32> {
    let h = g | ((vec2<u32>(s) << vec2<u32>(15u - p, 13u - p)) & vec2<u32>(0x80008000u));
    return d * vec4<f32>(unpack2x16float(h.x), unpack2x16float(h.y));
}

// The signs of weights 16 h to 16 h + 15 of a unit for `four`, out of its 32.
fn sixteen(s: u32, h: u32) -> u32 {
    return select((s & 0xffffu) | ((s << 15u) & 0xffff0000u), (s >> 16u) | ((s >> 1u) & 0xffff0000u), h == 1u);
}

// The signs of eight weights for `four`: seven bits, and the eighth such that the number of them is even. (Without the masks
// AMD's compiler makes one product of the two shifts, which takes four times as long as they.)
fn eight(seven: u32) -> u32 {
    let all = seven | (countOneBits(seven) << 7u);
    return (all & 0x55u) | ((all << 15u) & 0x00550000u);
}
";

/// Q4_K as the file stores it: a block is 9 vec4, d and dmin (a word of two half floats) and 12 bytes of 6-bit scales and minimums,
/// then 128 bytes of codes, of which units 2 c and 2 c + 1 are the low and the high halves of 32 bytes.
const Q4K: &str = r"
struct Unit {
    a: vec4<u32>, // the 32 bytes that hold its codes
    b: vec4<u32>,
    shift: u32,   // which half of each byte is its own
    d: f32,       // d times its scale, exact
    m: f32,       // and dmin times its minimum, below 0
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let at = m + (r * (UNITS / 8u) + u / 8u) * 9u;
    let h = w[at];
    let j = u % 8u;
    let i = 8u * (j % 4u);
    let first = vec2<u32>(extractBits(h.y, i, 6u), extractBits(h.z, i, 6u));
    let last = vec2<u32>(extractBits(h.w, i, 4u) | (extractBits(h.y, i + 6u, 2u) << 4u), extractBits(h.w, i + 4u, 4u) | (extractBits(h.z, i + 6u, 2u) << 4u));
    let s = vec2<f32>(select(first, last, j >= 4u));
    let d = unpack2x16float(h.x) * s;
    let c = at + 1u + j / 2u * 2u;
    return Unit(w[c], w[c + 1u], 4u * (j % 2u), d.x, -d.y);
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let c = (select(n.a, n.b, v >= 4u)[v % 4u] >> n.shift) & 0x0f0f0f0fu;
    return fma(vec4<f32>(n.d), vec4<f32>(unpack4xU8(c)), vec4<f32>(n.m));
}
";

/// IQ4_XS: every block's 8 vec4 of codes, a unit's one of them; then the blocks' d and 6-bit scales, two blocks to a vec4. The
/// levels stand in workgroup memory (`products::NL_HERE`).
const IQ4XS: &str = r"
struct Unit {
    q: vec4<u32>, // its codes
    d: f32,       // d times its scale less 32, exact
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let b = r * (UNITS / 8u) + u / 8u;
    let a = u % 8u;
    let tail = w[m + ROWS * UNITS + b / 2u];
    let t = select(tail.xy, tail.zw, b % 2u == 1u); // d and the scales' upper two bits, their lower four
    let s = extractBits(t.y, 4u * a, 4u) | (extractBits(t.x, 16u + 2u * a, 2u) << 4u);
    return Unit(w[m + b * 8u + a], unpack2x16float(t.x).x * (f32(s) - 32.0));
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let c = n.q[v % 4u] >> (4u * (v / 4u));
    return n.d * vec4<f32>(nl[c & 15u], nl[extractBits(c, 8u, 4u)], nl[extractBits(c, 16u, 4u)], nl[extractBits(c, 24u, 4u)]);
}
";

/// IQ3_S: a block's 64 bytes of codes and 32 bytes of signs, 6 vec4; then a vec4 a block: the codes' ninth bits, the scales, d.
const IQ3S: &str = r"
struct Unit {
    q: vec2<u32>, // its eight codes' low eight bits
    high: u32,    // their ninth, code i's at bit i
    signs: u32,   // its 32 weights' signs
    d: f32,       // its factor, exact
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let b = r * (UNITS / 8u) + u / 8u;
    let a = u % 8u;
    let t = w[m + ROWS * UNITS / 8u * 6u + b];
    let codes = w[m + b * 6u + a / 2u];
    return Unit(select(codes.xy, codes.zw, a % 2u == 1u), t[a / 4u] >> (8u * (a % 4u)), w[m + b * 6u + 4u + a / 4u][a % 4u], unpack2x16float(t.w).x * f32(1u + 2u * extractBits(t.z, 4u * a, 4u)));
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let code = extractBits(n.q[v / 4u], 8u * (v % 4u), 8u) | (extractBits(n.high, v, 1u) << 8u);
    return four(n.d, GRID[code], sixteen(n.signs, v / 4u), 4u * (v % 4u));
}
";

/// IQ3_XXS: a block's 64 bytes of codes and a word a unit of four seven-bit halves of signs and a scale, 6 vec4; then the blocks' d.
const IQ3XXS: &str = r"
struct Unit {
    q: vec2<u32>, // its eight codes
    signs: u32,   // seven bits of signs for two codes each, and above them the scale
    d: f32,       // its factor, exact
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let b = r * (UNITS / 8u) + u / 8u;
    let a = u % 8u;
    let codes = w[m + b * 6u + a / 2u];
    let signs = w[m + b * 6u + 4u + a / 4u][a % 4u];
    return Unit(select(codes.xy, codes.zw, a % 2u == 1u), signs, scale_of(m + ROWS * UNITS / 8u * 6u, b) * (0.25 + 0.5 * f32(signs >> 28u)));
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let g = GRID[extractBits(n.q[v / 4u], 8u * (v % 4u), 8u)];
    return four(n.d, g, eight(extractBits(n.signs, 7u * (v / 2u), 7u)), 4u * (v % 2u));
}
";

/// IQ2_XXS: a unit's word of four codes and its word of signs and scale, as IQ3_XXS's, 4 vec4 a block; then the blocks' d.
const IQ2XXS: &str = r"
struct Unit {
    q: u32,     // its four codes
    signs: u32, // seven bits of signs a code, and above them the scale
    d: f32,     // its factor, exact
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let b = r * (UNITS / 8u) + u / 8u;
    let a = u % 8u;
    let both = w[m + b * 4u + a / 2u];
    let own = select(both.xy, both.zw, a % 2u == 1u);
    return Unit(own.x, own.y, scale_of(m + ROWS * UNITS / 8u * 4u, b) * (0.125 + 0.25 * f32(own.y >> 28u)));
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let g = GRID[extractBits(n.q, 8u * (v / 2u), 8u)];
    return four(n.d, select(g.xy, g.zw, v % 2u == 1u), eight(extractBits(n.signs, 7u * (v / 2u), 7u)), 4u * (v % 2u));
}
";

/// IQ2_XS: a unit's four codes of nine bits, seven bits of signs behind each, 4 vec4 a block; then the blocks' 8 bytes of scales, one
/// for 16 weights; then their d.
const IQ2XS: &str = r"
struct Unit {
    q: vec2<u32>, // its codes and signs
    d: vec2<f32>, // the factors of its first and its last 16 weights, exact
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let blocks = ROWS * UNITS / 8u;
    let b = r * (UNITS / 8u) + u / 8u;
    let a = u % 8u;
    let both = w[m + b * 4u + a / 2u];
    let s = w[m + blocks * 4u + b / 2u][2u * (b % 2u) + a / 4u] >> (8u * (a % 4u));
    let scales = vec2<f32>(vec2<u32>(s & 15u, extractBits(s, 4u, 4u)));
    return Unit(select(both.xy, both.zw, a % 2u == 1u), scale_of(m + blocks * 4u + (blocks + 1u) / 2u, b) * (0.125 + 0.25 * scales));
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let l = v / 2u;
    let g = GRID[extractBits(n.q[l / 2u], 16u * (l % 2u), 9u)];
    return four(n.d[l / 2u], select(g.xy, g.zw, v % 2u == 1u), eight(extractBits(n.q[l / 2u], 16u * (l % 2u) + 9u, 7u)), 4u * (v % 2u));
}
";

/// IQ2_S: a block's 32 bytes of codes and 32 bytes of signs, 4 vec4; then a vec4 a block: the codes' bits 8 and 9, the scales; then the
/// blocks' d.
const IQ2S: &str = r"
struct Unit {
    q: u32,       // its four codes' low eight bits
    high: u32,    // their bits 8 and 9, code l's at bit 2 l
    signs: u32,   // its 32 weights' signs
    d: vec2<f32>, // the factors of its first and its last 16 weights, exact
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let blocks = ROWS * UNITS / 8u;
    let b = r * (UNITS / 8u) + u / 8u;
    let a = u % 8u;
    let t = w[m + blocks * 4u + b];
    let s = t[2u + a / 4u] >> (8u * (a % 4u));
    let scales = vec2<f32>(vec2<u32>(s & 15u, extractBits(s, 4u, 4u)));
    return Unit(w[m + b * 4u + a / 4u][a % 4u], t[a / 4u] >> (8u * (a % 4u)), w[m + b * 4u + 2u + a / 4u][a % 4u], scale_of(m + blocks * 5u, b) * (0.125 + 0.25 * scales));
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let l = v / 2u;
    let g = GRID[extractBits(n.q, 8u * l, 8u) | (extractBits(n.high, 2u * l, 2u) << 8u)];
    return four(n.d[l / 2u], select(g.xy, g.zw, v % 2u == 1u), sixteen(n.signs, v / 4u), 4u * (v % 4u));
}
";

/// IQ1_S: a block's 32 bytes of codes and a half word a unit, three bits more of each code, a scale and the sign of delta, 3 vec4; then
/// the blocks' d. A weight is d (2 scale + 1) (value + delta), the sum and the product exact.
const IQ1S: &str = r"
struct Unit {
    q: u32,    // its four codes' low eight bits
    high: u32, // their bits 8 to 10, code l's at bit 3 l
    d: f32,    // its factor, exact
    less: f32, // delta less the 1 that is added to a value in the grid
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let b = r * (UNITS / 8u) + u / 8u;
    let a = u % 8u;
    let high = extractBits(w[m + b * 3u + 2u][a / 2u], 16u * (a % 2u), 16u);
    return Unit(w[m + b * 3u + a / 4u][a % 4u], high, scale_of(m + ROWS * UNITS / 8u * 3u, b) * f32(2u * extractBits(high, 12u, 3u) + 1u), select(-0.875, -1.125, (high & 0x8000u) != 0u));
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let l = v / 2u;
    let g = GRID[extractBits(n.q, 8u * l, 8u) | (extractBits(n.high, 3u * l, 3u) << 8u)];
    return n.d * (vec4<f32>((vec4<u32>(g) >> (vec4<u32>(0u, 2u, 4u, 6u) + 8u * (v % 2u))) & vec4<u32>(3u)) + n.less);
}
";

/// IQ1_M: a block's 32 bytes of codes and a nibble a code, three bits more of it and the sign of its delta, 3 vec4; then the blocks'
/// four half words of scales, one of three bits for 16 weights, with a quarter of d in the upper bits of each.
const IQ1M: &str = r"
struct Unit {
    q: u32,       // its four codes' low eight bits
    high: u32,    // their nibbles
    d: vec2<f32>, // the factors of its first and its last 16 weights, exact
}

fn unit(m: u32, r: u32, u: u32) -> Unit {
    let b = r * (UNITS / 8u) + u / 8u;
    let a = u % 8u;
    let t = w[m + ROWS * UNITS / 8u * 3u + b / 2u];
    let s = select(t.xy, t.zw, b % 2u == 1u);
    let d = unpack2x16float(((s.x >> 12u) & 0xfu) | ((s.x >> 24u) & 0xf0u) | ((s.y >> 4u) & 0xf00u) | ((s.y >> 16u) & 0xf000u)).x;
    let two = extractBits(s[a / 4u], 16u * (a / 2u % 2u) + 6u * (a % 2u), 6u);
    return Unit(w[m + b * 3u + a / 4u][a % 4u], extractBits(w[m + b * 3u + 2u][a / 2u], 16u * (a % 2u), 16u), d * vec2<f32>(vec2<u32>(2u * (two & 7u) + 1u, 2u * (two >> 3u) + 1u)));
}

fn weights(n: Unit, v: u32) -> vec4<f32> {
    let l = v / 2u;
    let nibble = extractBits(n.high, 4u * l, 4u);
    let g = GRID[extractBits(n.q, 8u * l, 8u) | ((nibble & 7u) << 8u)];
    return n.d[l / 2u] * (vec4<f32>((vec4<u32>(g) >> (vec4<u32>(0u, 2u, 4u, 6u) + 8u * (v % 2u))) & vec4<u32>(3u)) + select(-0.875, -1.125, (nibble & 8u) != 0u));
}
";
