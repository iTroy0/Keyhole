//! The packings of ggml's whose weights are entries of a grid (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S) in order U
//! on a processor with AVX-512 VBMI. A lane is a unit of 32 weights as in `wide`, so the operations are those of `plain`, each of
//! them, and so are the bits; the weights are the same numbers, for a factor times a level is exact in 32 bits.
//!
//! **A grid by registers.** An entry holds four magnitudes of eight different ones (three bits each) or eight of three (two bits
//! each, as IQ1's -1, 0 and 1), so what four weights need of it is a byte. A grid is then two tables of bytes, and `vpermi2b`
//! looks 64 codes up in 128 bytes of one at once: two times two such look-ups for a grid of 256 entries, two times eight for one of
//! 1,024, for 256 or 512 weights. The signs, a bit a weight, go in between the magnitudes, two of them by one operation
//! (`vpmultishiftqb` lays any eight bits that stand together into a byte).
//!
//! **A weight by five bits.** So made, a vector of `fields` has the magnitude and the sign of each weight within five bits that stand
//! together, and `vpermw` looks up the upper halves of two weights a lane by them: a level's lower half is 0. Which bits of the
//! five are whose depends on the weight's place in its byte: each place has a table of its own (`Levels`).
//!
//! **Two ways through a matrix.** `product`: the 16 lanes are units of a row, or eight units of each of two rows, for inputs of any
//! kind. `sparse`: the lanes are 16 rows, for an input that is mostly 0 (four of five hidden values of an expert are): a column whose
//! input is 0 costs nothing but its part of the look-up. Leaving it out keeps the bits, for a sum begins at +0 and never becomes -0:
//! that takes a product too small for 32 bits, and there is none where weights are 0 or at least 2^-27 in size (a half float
//! times the smallest of factors and levels) and inputs 0 or at least 2^-59 (`columns::look`). A block whose half float is no number
//! is multiplied by zeros too.

use super::wide::turned;
use super::{Kind, Matrix};
use crate::kquant_grids::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};
use crate::kquants::Kq;
use crate::simd::Simd;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::ops::Range;

/// Whether `product` and `sparse` compute a matrix of this kind on this processor.
pub fn takes(path: Simd, kind: Kind) -> bool {
    path == Simd::Avx512 && matches!(kind, Kind::Kq(Kq::Iq3s | Kq::Iq3xxs | Kq::Iq2s | Kq::Iq2xs | Kq::Iq2xxs | Kq::Iq1m | Kq::Iq1s)) && is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("avx512vl")
}

pub(super) type Bits = __m512i;
pub(super) type Floats = __m512;

/// Bytes from a cache line's beginning on.
#[repr(align(64))]
pub(super) struct Lined<T>(pub(super) T);

/// The 64 bytes `$e` for `$i` = 0 to 63: what a permutation takes from where. Lane `$i / 4` has bytes `$i % 4`.
macro_rules! bytes {
    (|$i:ident| $e:expr) => {{
        let mut all = [0u8; 64];
        let mut $i = 0;
        while $i < 64 {
            all[$i] = ($e) as u8;
            $i += 1;
        }
        Lined(all)
    }};
}
pub(super) use bytes;

/// The entries of a grid of `N` as two tables of `N` bytes: the first and the last half of an entry's weights.
pub(super) type Grid<const N: usize> = Lined<[[u8; N]; 2]>;

/// Of entries of four magnitudes that `shift` makes 0 to 7: weights 0 and 1, or 2 and 3, at bits 0 and 5.
const fn fours<const N: usize>(entries: &[u32; N], shift: u32) -> Grid<N> {
    let mut grid = [[0; N]; 2];
    let mut c = 0;
    while c < N {
        let m = entries[c].to_le_bytes();
        grid[0][c] = m[0] >> shift | (m[1] >> shift) << 5;
        grid[1][c] = m[2] >> shift | (m[3] >> shift) << 5;
        c += 1;
    }
    Lined(grid)
}

/// Of entries of eight values that adding `add` and `shift` make 0 to 2: four weights a byte, two bits each.
const fn eights<const N: usize>(entries: &[u64; N], add: u8, shift: u32) -> Grid<N> {
    let mut grid = [[0; N]; 2];
    let mut c = 0;
    while c < N {
        let m = entries[c].to_le_bytes();
        let mut j = 0;
        while j < 8 {
            grid[j / 4][c] |= (m[j].wrapping_add(add) >> shift) << (2 * (j % 4));
            j += 1;
        }
        c += 1;
    }
    Lined(grid)
}

pub(super) static GRID_3S: Grid<512> = fours(&IQ3S_GRID, 1);
pub(super) static GRID_3XXS: Grid<256> = fours(&IQ3XXS_GRID, 3);
pub(super) static GRID_2S: Grid<1024> = eights(&IQ2S_GRID, 0, 4);
pub(super) static GRID_2XS: Grid<512> = eights(&IQ2XS_GRID, 0, 4);
pub(super) static GRID_2XXS: Grid<256> = eights(&IQ2XXS_GRID, 0, 4);
pub(super) static GRID_1: Grid<2048> = eights(&IQ1S_GRID, 1, 0);
static EIGHT_SIGNS: Lined<[u8; 128]> = Lined(KSIGNS_IQ2XS);

/// The upper halves of the levels by five bits, for each of the places of a weight in its byte.
pub(super) type Levels = Lined<[[u16; 32]; 4]>;

/// Places of `fours`: the magnitude at bits 0 to 2 of the five and the sign at bit 3, or at bits 2 to 4 and at bit 1. (Places 2 and 3 are 0
/// and 1 again: they stand in another vector.)
const fn levels_3(level: [f32; 8]) -> Levels {
    let mut all = [[0; 32]; 4];
    let mut i = 0;
    while i < 32 {
        all[0][i] = top(level[i & 7], i >> 3 & 1);
        all[1][i] = top(level[i >> 2], i >> 1 & 1);
        all[2][i] = all[0][i];
        all[3][i] = all[1][i];
        i += 1;
    }
    Lined(all)
}

/// Places of `eights`: the value at bits 0, 1, 2 and 1 on, the sign at bits 4, 4, 0 and 0. `level` by the sign.
const fn levels_2(level: [[f32; 4]; 2]) -> Levels {
    let mut all = [[0; 32]; 4];
    let mut i = 0;
    while i < 32 {
        all[0][i] = top(level[i >> 4][i & 3], 0);
        all[1][i] = top(level[i >> 4][i >> 1 & 3], 0);
        all[2][i] = top(level[i & 1][i >> 2 & 3], 0);
        all[3][i] = top(level[i & 1][i >> 3], 0);
        i += 1;
    }
    Lined(all)
}

const fn top(level: f32, minus: usize) -> u16 {
    assert!(level.to_bits() & 0xffff == 0);
    (level.to_bits() >> 16) as u16 | (minus as u16) << 15
}

pub(super) static LEVELS_3S: Levels = levels_3([1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]);
pub(super) static LEVELS_3XXS: Levels = levels_3([4.0, 12.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0]);
pub(super) static LEVELS_2: Levels = levels_2([[8.0, 25.0, 43.0, 0.0], [-8.0, -25.0, -43.0, 0.0]]);
pub(super) static LEVELS_1: Levels = levels_2([[-0.875, 0.125, 1.125, 0.0], [-1.125, -0.125, 0.875, 0.0]]);

/// What a scale of four bits makes of a block's half float: (`base` + s) times `by`, for a scale s of the lowest `bits` of the four.
const fn scales(base: f32, by: f32, bits: u32) -> Lined<[f32; 16]> {
    let mut all = [0.0; 16];
    let mut s = 0;
    while s < 16 {
        all[s] = (base + (s & ((1 << bits) - 1)) as f32) * by;
        s += 1;
    }
    Lined(all)
}
static SCALES_3S: Lined<[f32; 16]> = scales(0.5, 2.0, 4);
static SCALES_3XXS: Lined<[f32; 16]> = scales(0.5, 0.5, 4);
static SCALES_2: Lined<[f32; 16]> = scales(0.5, 0.25, 4);
static SCALES_1: Lined<[f32; 16]> = scales(0.5, 2.0, 3);

#[inline(always)]
pub(super) unsafe fn load<T>(from: &Lined<T>) -> Bits {
    _mm512_load_si512((from as *const Lined<T>).cast())
}
#[inline(always)]
unsafe fn at(p: *const u8) -> Bits {
    _mm512_loadu_si512(p.cast())
}
/// 32 bytes from each of two places.
#[inline(always)]
unsafe fn halves(p: [*const u8; 2], off: usize) -> Bits {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_loadu_si256(p[0].add(off).cast())), _mm256_loadu_si256(p[1].add(off).cast()))
}
/// 8 bytes from each of two places.
#[inline(always)]
unsafe fn quads(p: [*const u8; 2], off: usize) -> __m128i {
    _mm_unpacklo_epi64(_mm_loadl_epi64(p[0].add(off).cast()), _mm_loadl_epi64(p[1].add(off).cast()))
}

/// What 16 lanes need of a unit each.
#[derive(Clone, Copy)]
struct Unit {
    /// Codes' low eight bits, four a lane; a packing of four weights a code has two such, and in each the second code and the third
    /// change places, for the weights 4 on from the first two then stand in the lane's upper half.
    codes: [Bits; 2],
    /// Their ninth, tenth and eleventh bits.
    more: [[__mmask64; 3]; 2],
    /// Bit i the sign of weight i.
    signs: Bits,
    /// The factors of weights 0 to 15 and of the others.
    factors: [Floats; 2],
}

/// Codes 0 to 3 of `units`' eight a unit, or 4 to 7, the middle ones the other way round.
static CODES_OF_8: [Lined<[u8; 64]>; 2] = [bytes!(|i| 8 * (i / 4) + [0, 2, 1, 3][i % 4]), bytes!(|i| 8 * (i / 4) + 4 + [0, 2, 1, 3][i % 4])];
/// The lower and the upper bytes of four words a unit.
static OF_WORDS: [Lined<[u8; 64]>; 2] = [bytes!(|i| 8 * (i / 4) + 2 * (i % 4)), bytes!(|i| 8 * (i / 4) + 2 * (i % 4) + 1)];
/// Byte l four times in lane l.
static FOUR_TIMES: Lined<[u8; 64]> = bytes!(|i| i / 4);
/// The first word of two a unit, and the second, of 32 words.
static OF_PAIRS: [Lined<[u32; 16]>; 2] = [Lined([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]), Lined([1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31])];
/// Eight bits from bit 7 b of a lane's word on into byte b; from 3 b; from 4 b.
static SEVENS: Lined<[u8; 64]> = bytes!(|i| 32 * (i / 4 % 2) + 7 * (i % 4));
static THREES: Lined<[u8; 64]> = bytes!(|i| 32 * (i / 4 % 2) + 3 * (i % 4));
static NIBBLES: Lined<[u8; 64]> = bytes!(|i| 32 * (i / 4 % 2) + 4 * (i % 4));
/// Nibble l % 8 of the first word of two, for a lane l below 8, or of the second.
static NIBBLE_OF_LANE: Lined<[u8; 64]> = bytes!(|i| 32 * (i / 32) + 4 * (i / 4 % 8));
/// The first scale of unit l % 8 of IQ1_M: three bits of six in the 16-bit word that two units share.
static SCALE_OF_1M: Lined<[u8; 64]> = bytes!(|i| 16 * (i / 4 % 8 / 2) + 6 * (i / 4 % 2));
/// Where `vpermps` finds the half floats of two blocks for eight lanes each.
static OF_TWO: Lined<[u32; 16]> = Lined([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]);
/// Eight signs into each byte of the magnitudes of `fours`, vector 2 h + p having weights 16 h + 2 p and 16 h + 2 p + 1 in its first byte:
/// those two signs come to bits 3 and 4.
static SIGNS_3: [Lined<[u8; 64]>; 4] = [signs_3(0), signs_3(1), signs_3(2), signs_3(3)];
const fn signs_3(v: usize) -> Lined<[u8; 64]> {
    bytes!(|i| (64 + 32 * (i / 4 % 2) + v / 2 * 16 + 4 * [0, 2, 1, 3][i % 4] + 2 * (v % 2) - 3) % 64)
}
/// The same for `eights`, vector c having code c's weights 0 and 1 in its first byte, with their signs at bits 4 and 5, then 2 and 3 at bits 2
/// and 3, and so 4 to 7.
static SIGNS_2: [Lined<[u8; 64]>; 4] = [signs_2(0), signs_2(1), signs_2(2), signs_2(3)];
const fn signs_2(c: usize) -> Lined<[u8; 64]> {
    bytes!(|i| (64 + 32 * (i / 4 % 2) + 8 * c + [0, 4, 4, 8][i % 4] - 4) % 64)
}
/// Code c's two bytes of magnitudes, from the look-ups in both tables, twice each.
static BYTES_2: [Lined<[u8; 64]>; 4] = [bytes_2(0), bytes_2(1), bytes_2(2), bytes_2(3)];
const fn bytes_2(c: usize) -> Lined<[u8; 64]> {
    bytes!(|i| 4 * (i / 4) + c + 64 * (i % 4 / 2))
}
/// Within a lane: the bytes in the middle change places; byte b of its word four times.
static SWAPPED: Lined<[u8; 64]> = bytes!(|i| i / 4 % 4 * 4 + [0, 2, 1, 3][i % 4]);

static BYTE_FOUR_TIMES: [Lined<[u8; 64]>; 4] = [byte(0), byte(1), byte(2), byte(3)];
const fn byte(b: usize) -> Lined<[u8; 64]> {
    bytes!(|i| i / 4 % 4 * 4 + b)
}

/// 64 look-ups in a table of 128 bytes, and in larger ones by the codes' further bits.
#[inline(always)]
unsafe fn look128(t: *const u8, q: Bits) -> Bits {
    _mm512_permutex2var_epi8(_mm512_load_si512(t.cast()), q, _mm512_load_si512(t.add(64).cast()))
}
#[inline(always)]
unsafe fn look256(t: *const u8, q: Bits, eighth: __mmask64) -> Bits {
    _mm512_mask_blend_epi8(eighth, look128(t, q), look128(t.add(128), q))
}
#[inline(always)]
unsafe fn look512(t: *const u8, q: Bits, eighth: __mmask64, more: &[__mmask64; 3]) -> Bits {
    _mm512_mask_blend_epi8(more[0], look256(t, q, eighth), look256(t.add(256), q, eighth))
}
#[inline(always)]
unsafe fn look1024(t: *const u8, q: Bits, eighth: __mmask64, more: &[__mmask64; 3]) -> Bits {
    _mm512_mask_blend_epi8(more[1], look512(t, q, eighth, more), look512(t.add(512), q, eighth, more))
}
#[inline(always)]
pub(super) unsafe fn look<const N: usize>(table: &[u8; N], q: Bits, more: &[__mmask64; 3]) -> Bits {
    let (t, eighth) = (table.as_ptr(), _mm512_movepi8_mask(q));
    match N {
        256 => look256(t, q, eighth),
        512 => look512(t, q, eighth, more),
        1024 => look1024(t, q, eighth, more),
        _ => _mm512_mask_blend_epi8(more[2], look1024(t, q, eighth, more), look1024(t.add(1024), q, eighth, more)),
    }
}

/// Into each byte eight bits that stand together in the same 64 of `v`: from the bit on that `from` says.
#[inline(always)]
pub(super) unsafe fn spread(from: &Lined<[u8; 64]>, v: Bits) -> Bits {
    _mm512_multishift_epi64_epi8(load(from), v)
}

/// `a` where the bits of `mask` are 0, else `b`.
#[inline(always)]
pub(super) unsafe fn either(a: Bits, b: Bits, mask: Bits) -> Bits {
    _mm512_ternarylogic_epi32::<0xD8>(a, b, mask)
}

/// The two vectors of `fours` with their signs that weights 16 h on need.
#[inline(always)]
unsafe fn fields_3<const N: usize>(grid: &Grid<N>, u: &Unit, h: usize) -> [Bits; 2] {
    let (first, last) = (look(&grid.0[0], u.codes[h], &u.more[h]), look(&grid.0[1], u.codes[h], &u.more[h]));
    let mask = _mm512_set1_epi32(0x1818_1818);
    [either(first, spread(&SIGNS_3[2 * h], u.signs), mask), either(last, spread(&SIGNS_3[2 * h + 1], u.signs), mask)]
}

#[inline(always)]
unsafe fn of_code(first: Bits, last: Bits, signs: Bits, c: usize) -> Bits {
    either(_mm512_permutex2var_epi8(first, load(&BYTES_2[c]), last), spread(&SIGNS_2[c], signs), _mm512_set1_epi32(0x0C30_0C30))
}

/// The four vectors of `eights` with their signs, one a code.
#[inline(always)]
unsafe fn fields_2<const N: usize>(grid: &Grid<N>, u: &Unit) -> [Bits; 4] {
    let (first, last) = (look(&grid.0[0], u.codes[0], &u.more[0]), look(&grid.0[1], u.codes[0], &u.more[0]));
    [of_code(first, last, u.signs, 0), of_code(first, last, u.signs, 1), of_code(first, last, u.signs, 2), of_code(first, last, u.signs, 3)]
}

/// The factor of each lane: its half float times what its scale, the low four bits of `scale`, makes of it.
#[inline(always)]
unsafe fn factor(d: Floats, scales: &Lined<[f32; 16]>, scale: Bits) -> Floats {
    _mm512_mul_ps(d, _mm512_permutexvar_ps(scale, _mm512_castsi512_ps(load(scales))))
}

/// The half floats at two blocks' beginnings, for eight lanes each.
#[inline(always)]
unsafe fn floats_of(h: [u16; 2]) -> Floats {
    let two = _mm_cvtph_ps(_mm_cvtsi32_si128((h[0] as u32 | (h[1] as u32) << 16) as i32));
    _mm512_permutexvar_ps(load(&OF_TWO), _mm512_castps128_ps512(two))
}
#[inline(always)]
unsafe fn halves_at(p: [*const u8; 2]) -> Floats {
    floats_of([p[0].cast::<u16>().read_unaligned(), p[1].cast::<u16>().read_unaligned()])
}
#[inline(always)]
unsafe fn word(p: *const u8) -> u32 {
    p.cast::<u32>().read_unaligned()
}

/// Whether each byte of `v` has one of the bits that the lane's byte of `bits` has.
#[inline(always)]
unsafe fn has(v: Bits, bits: [u8; 4]) -> __mmask64 {
    _mm512_test_epi8_mask(v, _mm512_set1_epi32(i32::from_le_bytes(bits)))
}

/// The signs of four times eight weights by four indices of seven bits.
#[inline(always)]
pub(super) unsafe fn of_sevens(indices: Bits) -> Bits {
    look128(EIGHT_SIGNS.0.as_ptr(), indices)
}

/// What 16 rows have in one block: the turned words of its first 64 bytes that matter, word j of each row in vector j, and of others.
struct Block {
    main: [Bits; 16],
    more: [Bits; 16],
    d: Floats,
}

/// A packing.
trait Packing {
    const BYTES: usize;
    /// Four weights a code, and not eight.
    const FOURS: bool;
    /// Factors of a unit.
    const FACTORS: usize = 1;
    fn levels() -> &'static Levels;
    /// Eight units of each of two blocks.
    unsafe fn units(p: [*const u8; 2]) -> Unit;
    /// `fields_3`, or `fields_2` for any h.
    unsafe fn fields(u: &Unit, h: usize) -> [Bits; 4];
    /// A block of each of 16 rows, `off` bytes behind these places.
    unsafe fn block(rows: &[*const u8; 16], off: usize, to: &mut Block);
    /// Unit `u` of them.
    unsafe fn unit(b: &Block, u: usize) -> Unit;
}

const NONE: [[__mmask64; 3]; 2] = [[0; 3]; 2];

/// The half floats at 16 places.
#[inline(always)]
unsafe fn ds(rows: &[*const u8; 16], off: usize) -> Floats {
    let h = |r: usize| rows[r].add(off).cast::<i16>().read_unaligned();
    _mm512_cvtph_ps(_mm256_set_epi16(h(15), h(14), h(13), h(12), h(11), h(10), h(9), h(8), h(7), h(6), h(5), h(4), h(3), h(2), h(1), h(0)))
}

/// 16 bytes of each of rows k, k + 4, k + 8 and k + 12, or only the words that `words` has.
#[inline(always)]
unsafe fn quad(rows: &[*const u8; 16], off: usize, k: usize, words: __mmask8) -> Bits {
    macro_rules! at {
        ($l:expr) => { if words == 15 { _mm_loadu_si128(rows[k + $l].add(off).cast()) } else { _mm_maskz_loadu_epi32(words, rows[k + $l].add(off).cast()) } };
    }
    let v = _mm512_castsi128_si512(at!(0));
    let v = _mm512_inserti32x4::<1>(v, at!(4));
    let v = _mm512_inserti32x4::<2>(v, at!(8));
    _mm512_inserti32x4::<3>(v, at!(12))
}

/// Four words of each of 16 rows turned: vector j has word j of each row.
#[inline(always)]
unsafe fn turn4(rows: &[*const u8; 16], off: usize, words: __mmask8) -> [Bits; 4] {
    let r = [quad(rows, off, 0, words), quad(rows, off, 1, words), quad(rows, off, 2, words), quad(rows, off, 3, words)];
    let [ab, cd] = [_mm512_unpacklo_epi32(r[0], r[1]), _mm512_unpacklo_epi32(r[2], r[3])];
    let [ab2, cd2] = [_mm512_unpackhi_epi32(r[0], r[1]), _mm512_unpackhi_epi32(r[2], r[3])];
    [_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd), _mm512_unpacklo_epi64(ab2, cd2), _mm512_unpackhi_epi64(ab2, cd2)]
}

/// The first `words` words, 1 to 16, at each row turned, into as many vectors of `to` from the first on.
#[inline(always)]
unsafe fn turn(rows: &[*const u8; 16], off: usize, words: usize, to: &mut [Bits; 16]) {
    macro_rules! four {
        ($k:literal) => {
            if words > 4 * $k {
                let left = words - 4 * $k;
                let four = turn4(rows, off + 16 * $k, if left >= 4 { 15 } else { (1 << left) - 1 });
                (to[4 * $k], to[4 * $k + 1], to[4 * $k + 2], to[4 * $k + 3]) = (four[0], four[1], four[2], four[3]);
            }
        };
    }
    four!(0);
    four!(1);
    four!(2);
    four!(3);
}

/// Bits `by` on of every lane.
#[inline(always)]
unsafe fn down(v: Bits, by: usize) -> Bits {
    _mm512_srlv_epi32(v, _mm512_set1_epi32(by as i32))
}

/// The same, those of `mask`.
#[inline(always)]
unsafe fn part_of(v: Bits, by: usize, mask: i32) -> Bits {
    _mm512_and_si512(down(v, by), _mm512_set1_epi32(mask))
}

/// IQ3_S: d, 64 codes, a byte of ninth bits a unit, 32 bits of signs a unit, a nibble of scale a unit.
struct S3;
impl Packing for S3 {
    const BYTES: usize = 110;
    const FOURS: bool = true;
    #[inline(always)]
    fn levels() -> &'static Levels {
        &LEVELS_3S
    }
    #[inline(always)]
    unsafe fn units(p: [*const u8; 2]) -> Unit {
        let q = [at(p[0].add(2)), at(p[1].add(2))];
        let ninth = _mm512_permutexvar_epi8(load(&FOUR_TIMES), _mm512_castsi128_si512(quads(p, 66)));
        let scale = spread(&NIBBLE_OF_LANE, _mm512_set1_epi64((word(p[0].add(106)) as u64 | (word(p[1].add(106)) as u64) << 32) as i64));
        Unit {
            codes: [_mm512_permutex2var_epi8(q[0], load(&CODES_OF_8[0]), q[1]), _mm512_permutex2var_epi8(q[0], load(&CODES_OF_8[1]), q[1])],
            more: [[has(ninth, [1, 4, 2, 8]), 0, 0], [has(ninth, [16, 64, 32, 128]), 0, 0]],
            signs: halves(p, 74),
            factors: [factor(halves_at(p), &SCALES_3S, scale); 2],
        }
    }
    #[inline(always)]
    unsafe fn fields(u: &Unit, h: usize) -> [Bits; 4] {
        let [a, b] = fields_3(&GRID_3S, u, h);
        [a, b, a, b]
    }
    #[inline(always)]
    unsafe fn block(rows: &[*const u8; 16], off: usize, to: &mut Block) {
        turn(rows, off + 2, 16, &mut to.main);
        turn(rows, off + 46, 16, &mut to.more); // the ninth bits from word 5 on, the signs from word 7 on, the scales last
        to.d = ds(rows, off);
    }
    #[inline(always)]
    unsafe fn unit(b: &Block, u: usize) -> Unit {
        let ninth = _mm512_shuffle_epi8(b.more[5 + u / 4], load(&BYTE_FOUR_TIMES[u % 4]));
        Unit {
            codes: [_mm512_shuffle_epi8(b.main[2 * u], load(&SWAPPED)), _mm512_shuffle_epi8(b.main[2 * u + 1], load(&SWAPPED))],
            more: [[has(ninth, [1, 4, 2, 8]), 0, 0], [has(ninth, [16, 64, 32, 128]), 0, 0]],
            signs: b.more[7 + u],
            factors: [factor(b.d, &SCALES_3S, down(b.more[15], 4 * u)); 2],
        }
    }
}

/// IQ3_XXS: d, 64 codes, a word a unit: four indices of signs of seven bits, a scale of four.
struct Xxs3;
impl Packing for Xxs3 {
    const BYTES: usize = 98;
    const FOURS: bool = true;
    #[inline(always)]
    fn levels() -> &'static Levels {
        &LEVELS_3XXS
    }
    #[inline(always)]
    unsafe fn units(p: [*const u8; 2]) -> Unit {
        let (q, own) = ([at(p[0].add(2)), at(p[1].add(2))], halves(p, 66));
        Unit {
            codes: [_mm512_permutex2var_epi8(q[0], load(&CODES_OF_8[0]), q[1]), _mm512_permutex2var_epi8(q[0], load(&CODES_OF_8[1]), q[1])],
            more: NONE,
            signs: of_sevens(spread(&SEVENS, own)),
            factors: [factor(halves_at(p), &SCALES_3XXS, down(own, 28)); 2],
        }
    }
    #[inline(always)]
    unsafe fn fields(u: &Unit, h: usize) -> [Bits; 4] {
        let [a, b] = fields_3(&GRID_3XXS, u, h);
        [a, b, a, b]
    }
    #[inline(always)]
    unsafe fn block(rows: &[*const u8; 16], off: usize, to: &mut Block) {
        turn(rows, off + 2, 16, &mut to.main);
        turn(rows, off + 66, 8, &mut to.more);
        to.d = ds(rows, off);
    }
    #[inline(always)]
    unsafe fn unit(b: &Block, u: usize) -> Unit {
        Unit {
            codes: [_mm512_shuffle_epi8(b.main[2 * u], load(&SWAPPED)), _mm512_shuffle_epi8(b.main[2 * u + 1], load(&SWAPPED))],
            more: NONE,
            signs: of_sevens(spread(&SEVENS, b.more[u])),
            factors: [factor(b.d, &SCALES_3XXS, down(b.more[u], 28)); 2],
        }
    }
}

/// IQ2_S: d, 32 codes, 32 bytes of signs, two more bits a code, a nibble of scale for every 16 weights.
struct S2;
impl S2 {
    #[inline(always)]
    unsafe fn made(codes: Bits, signs: Bits, more: Bits, d: Floats, scale: Bits) -> Unit {
        let more = [has(more, [1, 4, 16, 64]), has(more, [2, 8, 32, 128]), 0];
        Unit { codes: [codes; 2], more: [more; 2], signs, factors: [factor(d, &SCALES_2, scale), factor(d, &SCALES_2, down(scale, 4))] }
    }
}
impl Packing for S2 {
    const BYTES: usize = 82;
    const FOURS: bool = false;
    const FACTORS: usize = 2;
    #[inline(always)]
    fn levels() -> &'static Levels {
        &LEVELS_2
    }
    #[inline(always)]
    unsafe fn units(p: [*const u8; 2]) -> Unit {
        let more = _mm512_permutexvar_epi8(load(&FOUR_TIMES), _mm512_castsi128_si512(quads(p, 66)));
        S2::made(halves(p, 2), halves(p, 34), more, halves_at(p), _mm512_cvtepu8_epi32(quads(p, 74)))
    }
    #[inline(always)]
    unsafe fn fields(u: &Unit, _: usize) -> [Bits; 4] {
        fields_2(&GRID_2S, u)
    }
    #[inline(always)]
    unsafe fn block(rows: &[*const u8; 16], off: usize, to: &mut Block) {
        turn(rows, off + 2, 16, &mut to.main);
        turn(rows, off + 66, 4, &mut to.more);
        to.d = ds(rows, off);
    }
    #[inline(always)]
    unsafe fn unit(b: &Block, u: usize) -> Unit {
        S2::made(b.main[u], b.main[8 + u], _mm512_shuffle_epi8(b.more[u / 4], load(&BYTE_FOUR_TIMES[u % 4])), b.d, down(b.more[2 + u / 4], 8 * (u % 4)))
    }
}

/// IQ2_XS: d, 32 words of 16 bits, a code of nine bits and an index of signs of seven each, IQ2_S's scales.
struct Xs2;
impl Xs2 {
    #[inline(always)]
    unsafe fn made(q: [Bits; 2], by: [&Lined<[u8; 64]>; 2], d: Floats, scale: Bits) -> Unit {
        let (lower, upper) = (_mm512_permutex2var_epi8(q[0], load(by[0]), q[1]), _mm512_permutex2var_epi8(q[0], load(by[1]), q[1]));
        let more = [has(upper, [1; 4]), 0, 0];
        Unit { codes: [lower; 2], more: [more; 2], signs: of_sevens(_mm512_srli_epi16::<1>(upper)), factors: [factor(d, &SCALES_2, scale), factor(d, &SCALES_2, down(scale, 4))] }
    }
}
/// `OF_WORDS` where the first two words of a lane's unit stand in one vector and the others in the second.
static OF_WORDS_APART: [Lined<[u8; 64]>; 2] = [bytes!(|i| 4 * (i / 4) + 64 * (i % 4 / 2) + i % 2 * 2), bytes!(|i| 4 * (i / 4) + 64 * (i % 4 / 2) + i % 2 * 2 + 1)];
impl Packing for Xs2 {
    const BYTES: usize = 74;
    const FOURS: bool = false;
    const FACTORS: usize = 2;
    #[inline(always)]
    fn levels() -> &'static Levels {
        &LEVELS_2
    }
    #[inline(always)]
    unsafe fn units(p: [*const u8; 2]) -> Unit {
        Xs2::made([at(p[0].add(2)), at(p[1].add(2))], [&OF_WORDS[0], &OF_WORDS[1]], halves_at(p), _mm512_cvtepu8_epi32(quads(p, 66)))
    }
    #[inline(always)]
    unsafe fn fields(u: &Unit, _: usize) -> [Bits; 4] {
        fields_2(&GRID_2XS, u)
    }
    #[inline(always)]
    unsafe fn block(rows: &[*const u8; 16], off: usize, to: &mut Block) {
        turn(rows, off + 2, 16, &mut to.main);
        turn(rows, off + 58, 4, &mut to.more); // the last two
        to.d = ds(rows, off);
    }
    #[inline(always)]
    unsafe fn unit(b: &Block, u: usize) -> Unit {
        Xs2::made([b.main[2 * u], b.main[2 * u + 1]], [&OF_WORDS_APART[0], &OF_WORDS_APART[1]], b.d, down(b.more[2 + u / 4], 8 * (u % 4)))
    }
}

/// IQ2_XXS: d, two words a unit: four codes, and IQ3_XXS's signs and scale.
struct Xxs2;
impl Xxs2 {
    #[inline(always)]
    unsafe fn made(codes: Bits, own: Bits, d: Floats) -> Unit {
        Unit { codes: [codes; 2], more: NONE, signs: of_sevens(spread(&SEVENS, own)), factors: [factor(d, &SCALES_2, down(own, 28)); 2] }
    }
}
impl Packing for Xxs2 {
    const BYTES: usize = 66;
    const FOURS: bool = false;
    #[inline(always)]
    fn levels() -> &'static Levels {
        &LEVELS_2
    }
    #[inline(always)]
    unsafe fn units(p: [*const u8; 2]) -> Unit {
        let q = [at(p[0].add(2)), at(p[1].add(2))];
        Xxs2::made(_mm512_permutex2var_epi32(q[0], load(&OF_PAIRS[0]), q[1]), _mm512_permutex2var_epi32(q[0], load(&OF_PAIRS[1]), q[1]), halves_at(p))
    }
    #[inline(always)]
    unsafe fn fields(u: &Unit, _: usize) -> [Bits; 4] {
        fields_2(&GRID_2XXS, u)
    }
    #[inline(always)]
    unsafe fn block(rows: &[*const u8; 16], off: usize, to: &mut Block) {
        turn(rows, off + 2, 16, &mut to.main);
        to.d = ds(rows, off);
    }
    #[inline(always)]
    unsafe fn unit(b: &Block, u: usize) -> Unit {
        Xxs2::made(b.main[2 * u], b.main[2 * u + 1], b.d)
    }
}

/// IQ1_S: d, 32 codes, 16 bits a unit: three more bits a code, a scale of three, and whether the unit's delta is below 0.
struct S1;
impl S1 {
    #[inline(always)]
    unsafe fn made(codes: Bits, own: Bits, d: Floats) -> Unit {
        let more = spread(&THREES, own);
        let more = [has(more, [1; 4]), has(more, [2; 4]), has(more, [4; 4])];
        Unit { codes: [codes; 2], more: [more; 2], signs: _mm512_srai_epi32::<31>(_mm512_slli_epi32::<16>(own)), factors: [factor(d, &SCALES_1, down(own, 12)); 2] }
    }
}
impl Packing for S1 {
    const BYTES: usize = 50;
    const FOURS: bool = false;
    #[inline(always)]
    fn levels() -> &'static Levels {
        &LEVELS_1
    }
    #[inline(always)]
    unsafe fn units(p: [*const u8; 2]) -> Unit {
        let own = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_loadu_si128(p[0].add(34).cast())), _mm_loadu_si128(p[1].add(34).cast()));
        S1::made(halves(p, 2), _mm512_cvtepu16_epi32(own), halves_at(p))
    }
    #[inline(always)]
    unsafe fn fields(u: &Unit, _: usize) -> [Bits; 4] {
        fields_2(&GRID_1, u)
    }
    #[inline(always)]
    unsafe fn block(rows: &[*const u8; 16], off: usize, to: &mut Block) {
        turn(rows, off + 2, 12, &mut to.main);
        to.d = ds(rows, off);
    }
    #[inline(always)]
    unsafe fn unit(b: &Block, u: usize) -> Unit {
        S1::made(b.main[u], down(b.main[8 + u / 2], 16 * (u % 2)), b.d)
    }
}

/// IQ1_M: 32 codes, a nibble a code: three more bits and whether its delta is below 0; four words of 16 bits: four scales of three
/// bits, for 16 weights each, and a nibble of d.
struct M1;
impl M1 {
    #[inline(always)]
    unsafe fn made(codes: Bits, own: Bits, d: Floats, scale: Bits) -> Unit {
        let more = spread(&NIBBLES, own);
        let signs = _mm512_movm_epi8(has(more, [8; 4]));
        let more = [has(more, [1; 4]), has(more, [2; 4]), has(more, [4; 4])];
        Unit { codes: [codes; 2], more: [more; 2], signs, factors: [factor(d, &SCALES_1, scale), factor(d, &SCALES_1, down(scale, 3))] }
    }
}
impl Packing for M1 {
    const BYTES: usize = 56;
    const FOURS: bool = false;
    const FACTORS: usize = 2;
    #[inline(always)]
    fn levels() -> &'static Levels {
        &LEVELS_1
    }
    #[inline(always)]
    unsafe fn units(p: [*const u8; 2]) -> Unit {
        let own = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_loadu_si128(p[0].add(32).cast())), _mm_loadu_si128(p[1].add(32).cast()));
        let four = [0, 1].map(|k| p[k].add(48).cast::<u64>().read_unaligned());
        let d = four.map(|w| (w >> 12 & 0xf | w >> 24 & 0xf0 | w >> 36 & 0xf00 | w >> 48 & 0xf000) as u16);
        let four = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi64x(four[0] as i64)), _mm256_set1_epi64x(four[1] as i64));
        M1::made(halves(p, 0), _mm512_cvtepu16_epi32(own), floats_of(d), spread(&SCALE_OF_1M, four))
    }
    #[inline(always)]
    unsafe fn fields(u: &Unit, _: usize) -> [Bits; 4] {
        fields_2(&GRID_1, u)
    }
    #[inline(always)]
    unsafe fn block(rows: &[*const u8; 16], off: usize, to: &mut Block) {
        turn(rows, off, 14, &mut to.main);
        let (a, b) = (to.main[12], to.main[13]);
        let d = _mm512_or_si512(_mm512_or_si512(part_of(a, 12, 0xf), part_of(a, 24, 0xf0)), _mm512_or_si512(part_of(b, 4, 0xf00), part_of(b, 16, 0xf000)));
        to.d = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(d));
    }
    #[inline(always)]
    unsafe fn unit(b: &Block, u: usize) -> Unit {
        M1::made(b.main[u], down(b.main[8 + u / 2], 16 * (u % 2)), b.d, down(b.main[12 + u / 4], 16 * (u / 2 % 2) + 6 * (u % 2)))
    }
}

/// Where weight `8 e + j` of a unit, j below 4, has its five bits: vector `e` of the unit's (of `fields(unit, e / 2)`; for `FOURS` the vector that
/// is j's), this many bits up in the lane's lower half; weight `8 e + 4 + j` in its upper half.
const fn place<P: Packing>(e: usize, j: usize) -> (usize, usize) {
    if P::FOURS { (j / 2, 8 * (e % 2) + 3 * (j % 2)) } else { (e, [0, 1, 10, 11][j]) }
}

/// `$body` for `$i` = 0 to 3, written out.
macro_rules! four_times {
    ($i:ident => $body:block) => { four_times!(@ $i $body 0 1 2 3) };
    (@ $i:ident $body:block $($n:literal)*) => { $( { let $i: usize = $n; $body } )* };
}

/// Numbers of a turned input for 16 units.
const GROUP: usize = 512;

/// Asks RAM for `bytes` bytes at `p`.
#[inline(always)]
unsafe fn ask(p: *const u8, bytes: usize) {
    for line in (0..bytes).step_by(64) {
        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(line).cast());
    }
}

#[inline(always)]
unsafe fn level_vectors<P: Packing>() -> [Bits; 4] {
    let all = P::levels().0.as_ptr().cast::<Bits>();
    [_mm512_load_si512(all), _mm512_load_si512(all.add(1)), _mm512_load_si512(all.add(2)), _mm512_load_si512(all.add(3))]
}

/// Nothing, but in its place: the compiler moves no part of a sum past it, which else puts one vector's chain of operations before
/// another's to keep fewer numbers at a time.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn in_turn(sum: &mut Floats) {
    let mut v = *sum;
    std::arch::asm!("/* {0} */", inout(zmm_reg) v, options(nomem, nostack, preserves_flags));
    *sum = v;
}

/// Two blocks for each of S vectors of lanes, into the sums of G inputs: the first `WHOLE` have the 16 units of one row, for the inputs' units from
/// `xs` on, the others eight units of each of two rows, for the inputs' eight units `APART` numbers behind.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vl,avx2,fma,f16c")]
#[inline]
unsafe fn step<P: Packing, const WHOLE: usize, const APART: usize, const S: usize, const G: usize>(p: [[*const u8; 2]; S], xs: &[*const f32; G], sums: &mut [[Floats; G]; S]) {
    let upper = _mm512_set1_epi32(0xffff_0000u32 as i32);
    let level = level_vectors::<P>();
    let mut units: [Unit; S] = [Unit { codes: [upper; 2], more: NONE, signs: upper, factors: [_mm512_setzero_ps(); 2] }; S];
    for s in 0..S {
        units[s] = P::units(p[s]);
    }
    let mut fields = [[upper; 4]; S];
    four_times!(e => {
        // Weights 8 e + j and 8 e + 4 + j of the lanes. The vectors take turns weight by weight: each sum is a chain of operations that wait
        // for one another, and the others fill the wait.
        let mut two = [[upper; S]; 4];
        for s in 0..S {
            if e == 0 || P::FOURS && e == 2 {
                fields[s] = P::fields(&units[s], e / 2);
            }
        }
        four_times!(j => {
            let (v, by) = place::<P>(e, j);
            for s in 0..S {
                two[j][s] = _mm512_permutexvar_epi16(down(fields[s][v], by), level[j]);
            }
        });
        macro_rules! lower { ($v:expr) => { _mm512_slli_epi32::<16>($v) } }
        macro_rules! higher { ($v:expr) => { _mm512_and_si512($v, upper) } }
        macro_rules! take {
            ($i:expr, $j:expr, $w:ident) => {{
                let mut w = [_mm512_setzero_ps(); S];
                for s in 0..S {
                    w[s] = _mm512_mul_ps(_mm512_castsi512_ps($w![two[$j][s]]), units[s].factors[e / 2]);
                }
                for g in 0..G {
                    let x = xs[g].add(16 * (8 * e + $i));
                    if WHOLE > 0 {
                        let x = _mm512_loadu_ps(x);
                        for s in 0..WHOLE {
                            sums[s][g] = _mm512_fmadd_ps(w[s], x, sums[s][g]);
                        }
                    }
                    if WHOLE < S {
                        let x = _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_loadu_pd(x.add(APART).cast())));
                        for s in WHOLE..S {
                            sums[s][g] = _mm512_fmadd_ps(w[s], x, sums[s][g]);
                        }
                    }
                    for s in 0..S {
                        in_turn(&mut sums[s][g]);
                    }
                }
            }};
        }
        four_times!(j => { take!(j, j, lower); });
        four_times!(j => { take!(4 + j, j, higher); });
    });
}

/// `nemo_kernels::halve` of the sums 0 to 15 and 16 to 31.
#[inline(always)]
unsafe fn halve(a: Floats, b: Floats) -> f32 {
    let s = _mm512_add_ps(a, b);
    let s = _mm256_add_ps(_mm512_castps512_ps256(s), _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(s))));
    let s = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
}

/// Lanes 0 to 7, and a vector with other ones there.
#[inline(always)]
unsafe fn low_half(v: Floats) -> __m256d {
    _mm512_castpd512_pd256(_mm512_castps_pd(v))
}
#[inline(always)]
unsafe fn with_low_half(v: Floats, low: __m256d) -> Floats {
    _mm512_castpd_ps(_mm512_insertf64x4::<0>(_mm512_castps_pd(v), low))
}

/// How far ahead of what is computed RAM is asked, in bytes, where a matrix is read in its order.
const AHEAD: usize = 1536;

/// The rows `rows` times G turned vectors, two rows at a time.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vl,avx2,fma,f16c")]
unsafe fn dense<P: Packing, const G: usize>(m: &Matrix, rows: Range<usize>, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    let blocks = m.cols / 256;
    let row = blocks * P::BYTES;
    let xs: [*const f32; G] = std::array::from_fn(|g| xs[g].as_ptr());
    for first in rows.clone().step_by(2) {
        let two = first + 1 < rows.end;
        let a = m.codes.as_ptr().add(first * row);
        let b = if two { a.add(row) } else { a };
        // [row][sums 0 to 15 or 16 to 31][vector]
        let mut sums = [[[_mm512_setzero_ps(); G]; 2]; 2];
        let block = |p: *const u8, k: usize| p.add(k * P::BYTES);
        if blocks == 3 {
            ask(a.wrapping_add(AHEAD), 2 * row);
            let mut three = [[_mm512_setzero_ps(); G]; 3];
            step::<P, 2, GROUP, 3, G>([[a, block(a, 1)], [b, block(b, 1)], [block(a, 2), block(b, 2)]], &xs, &mut three);
            sums[0][0] = three[0];
            sums[1][0] = three[1];
            for g in 0..G {
                let v = _mm512_castps_pd(three[2][g]);
                sums[0][1][g] = _mm512_zextps256_ps512(_mm512_castps512_ps256(three[2][g]));
                sums[1][1][g] = _mm512_zextps256_ps512(_mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(v)));
            }
        } else {
            for k in 0..blocks / 2 {
                ask(block(a, 2 * k).wrapping_add(AHEAD), 2 * P::BYTES);
                if two {
                    ask(block(b, 2 * k).wrapping_add(AHEAD), 2 * P::BYTES);
                }
                let xs: [*const f32; G] = std::array::from_fn(|g| xs[g].add(k * GROUP));
                let mut some = [sums[0][k % 2], sums[1][k % 2]];
                step::<P, 2, 0, 2, G>([[block(a, 2 * k), block(a, 2 * k + 1)], [block(b, 2 * k), block(b, 2 * k + 1)]], &xs, &mut some);
                (sums[0][k % 2], sums[1][k % 2]) = (some[0], some[1]);
            }
            if blocks % 2 == 1 {
                let k = blocks / 2;
                let xs: [*const f32; G] = std::array::from_fn(|g| xs[g].add(k * GROUP));
                let mut some = [[_mm512_setzero_ps(); G]; 1];
                for g in 0..G {
                    let v = _mm512_castpd256_pd512(low_half(sums[0][k % 2][g]));
                    some[0][g] = _mm512_castpd_ps(_mm512_insertf64x4::<1>(v, low_half(sums[1][k % 2][g])));
                }
                step::<P, 0, 0, 1, G>([[block(a, 2 * k), block(b, 2 * k)]], &xs, &mut some);
                for g in 0..G {
                    let v = _mm512_castps_pd(some[0][g]);
                    sums[0][k % 2][g] = with_low_half(sums[0][k % 2][g], _mm512_castpd512_pd256(v));
                    sums[1][k % 2][g] = with_low_half(sums[1][k % 2][g], _mm512_extractf64x4_pd::<1>(v));
                }
            }
        }
        for g in 0..G {
            ys[g][first - rows.start] = halve(sums[0][0][g], sums[0][1][g]);
            if two {
                ys[g][first + 1 - rows.start] = halve(sums[1][0][g], sums[1][1][g]);
            }
        }
    }
}

/// `$f::<packing, ..>($args)` for the matrix's packing.
macro_rules! by_packing {
    ($kind:expr, $f:ident [$($c:expr),*] ($($args:expr),*)) => {
        match $kind {
            Kind::Kq(Kq::Iq3s) => $f::<S3, $($c),*>($($args),*),
            Kind::Kq(Kq::Iq3xxs) => $f::<Xxs3, $($c),*>($($args),*),
            Kind::Kq(Kq::Iq2s) => $f::<S2, $($c),*>($($args),*),
            Kind::Kq(Kq::Iq2xs) => $f::<Xs2, $($c),*>($($args),*),
            Kind::Kq(Kq::Iq2xxs) => $f::<Xxs2, $($c),*>($($args),*),
            Kind::Kq(Kq::Iq1m) => $f::<M1, $($c),*>($($args),*),
            Kind::Kq(Kq::Iq1s) => $f::<S1, $($c),*>($($args),*),
            other => panic!("{other:?} is not computed here"),
        }
    };
}

fn check(m: &Matrix, rows: &Range<usize>, xs: usize, ys: &[&mut [f32]]) {
    let Kind::Kq(kq) = m.kind else { panic!("{:?} is not computed here", m.kind) };
    assert!(takes(Simd::Avx512, m.kind) && m.apart.is_none() && m.cols % 256 == 0 && rows.start <= rows.end && rows.end <= m.rows);
    assert!(rows.end * kq.row_bytes(m.cols) <= m.codes.len() && xs == ys.len() && ys.iter().all(|y| y.len() == rows.len()));
}

/// ys[v] = the rows `rows` of the matrix, one that `takes` names, as a file has it, times xs[v], each `wide::turn`ed.
pub fn product(m: &Matrix, rows: Range<usize>, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    check(m, &rows, xs.len(), ys);
    assert!(xs.iter().all(|x| x.len() == turned(m.cols)));
    let mut done = 0;
    while done < xs.len() {
        let (xs, ys, rows) = (&xs[done..], &mut ys[done..], rows.clone());
        // Safety: the processor has what `takes` asks for, and the sizes are right.
        done += unsafe {
            match xs.len() {
                8.. => { by_packing!(m.kind, dense[8](m, rows, xs, ys)); 8 }
                4..8 => { by_packing!(m.kind, dense[4](m, rows, xs, ys)); 4 }
                2..4 => { by_packing!(m.kind, dense[2](m, rows, xs, ys)); 2 }
                _ => { by_packing!(m.kind, dense[1](m, rows, xs, ys)); 1 }
            }
        };
    }
}

/// The most inputs a walk of `sparse` takes: what it keeps of their sums stays in a core's second cache.
const MOST: usize = 8;
/// Inputs from which on every weight is made once for all, and not for each input's own columns.
const MANY: usize = 6;
/// Blocks of each row that RAM is asked for ahead of the one being computed.
const BLOCKS_AHEAD: usize = 1;

/// ys[v] = the rows `rows` of the matrix, one that `takes` names, as a file has it, times xs[v], as it is, with seen[v] what `columns::look` says
/// of it.
pub fn sparse(m: &Matrix, rows: Range<usize>, xs: &[&[f32]], seen: &[&[u32]], ys: &mut [&mut [f32]]) {
    check(m, &rows, xs.len(), ys);
    assert!(xs.iter().all(|x| x.len() == m.cols) && seen.len() == xs.len() && seen.iter().all(|s| s.len() > m.cols / 32));
    for v in (0..xs.len()).step_by(MOST) {
        let some = v..(v + MOST).min(xs.len());
        let (xs, seen, ys) = (&xs[some.clone()], &seen[some.clone()], &mut ys[some]);
        let mut first = rows.start;
        while first < rows.end {
            let (left, to) = (rows.end - first, first - rows.start);
            // Safety: the processor has what `takes` asks for, and the sizes are right.
            first += unsafe {
                macro_rules! by {
                    ($k:literal) => {{
                        let n = left.min(16 * $k);
                        if !(seen.iter().all(|s| s[m.cols / 32] == 1) && by_packing!(m.kind, walk[$k, true](m, first, n, xs, seen, ys, to))) {
                            by_packing!(m.kind, walk[$k, false](m, first, n, xs, seen, ys, to));
                        }
                        n
                    }};
                }
                match left {
                    49.. => by!(4),
                    17..49 => by!(2),
                    _ => by!(1),
                }
            };
        }
    }
}

/// How far a lane is turned to the right for the five bits of weight i of a unit to stand in its upper half's first ones.
const fn turns<P: Packing>() -> [i32; 32] {
    let mut all = [0; 32];
    let mut i = 0;
    while i < 32 {
        let (_, by) = place::<P>(i / 8, i % 4);
        all[i] = (by as i32 + 16 * (i as i32 % 8 / 4) + 16) % 32;
        i += 1;
    }
    all
}

/// `sparse` for `n` rows from `first` on, K vectors of 16; `SKIP`: without the columns whose input is 0. False: a block's half float is no number,
/// so that they may not be left out, and `ys` is as it was.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vl,avx2,fma,f16c")]
unsafe fn walk<P: Packing, const K: usize, const SKIP: bool>(m: &Matrix, first: usize, n: usize, xs: &[&[f32]], seen: &[&[u32]], ys: &mut [&mut [f32]], to: usize) -> bool {
    let (blocks, row) = (m.cols / 256, m.cols / 256 * P::BYTES);
    let zero = _mm512_setzero_ps();
    // The last row again where there are no more.
    let places: [[*const u8; 16]; K] = std::array::from_fn(|k| std::array::from_fn(|l| m.codes.as_ptr().add((first + (16 * k + l).min(n - 1)) * row)));
    // Not zeroed: a sum is written before it is read.
    let mut sums = MaybeUninit::<[[[Floats; K]; 32]; MOST]>::uninit();
    let sums = &mut *sums.as_mut_ptr();
    if blocks < 4 {
        sums[..xs.len()].iter_mut().for_each(|s| s[8 * blocks..].fill([zero; K]));
    }
    let mut block = MaybeUninit::<[Block; K]>::uninit();
    let block = &mut *block.as_mut_ptr();
    let turns = const { &turns::<P>() };
    let mut weights = MaybeUninit::<[[Floats; K]; 32]>::uninit();
    let weights = &mut *weights.as_mut_ptr();
    // Not zeroed either: a store of a whole vector takes a processor two cycles, and these are made for every unit. What of them is read
    // was written for the same unit.
    let mut fields = MaybeUninit::<[[Bits; K]; 4]>::uninit();
    let fields = &mut *fields.as_mut_ptr();
    let mut factors = MaybeUninit::<[[Floats; K]; 2]>::uninit();
    let factors = &mut *factors.as_mut_ptr();
    let mut strange = 0;
    for b in 0..blocks {
        let off = b * P::BYTES;
        for k in 0..K {
            if b + BLOCKS_AHEAD < blocks {
                for p in &places[k] {
                    let p = p.wrapping_add(off + BLOCKS_AHEAD * P::BYTES + 63);
                    _mm_prefetch::<_MM_HINT_T0>(p.cast());
                    if P::BYTES > 64 {
                        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(64).cast());
                    }
                }
            }
            P::block(&places[k], off, &mut block[k]);
            let size = _mm512_and_si512(_mm512_castps_si512(block[k].d), _mm512_set1_epi32(0x7f80_0000));
            strange |= _mm512_cmpeq_epi32_mask(size, _mm512_set1_epi32(0x7f80_0000));
        }
        for u in 0..8 {
            let (at, sum) = (8 * b + u, (8 * b + u) % 32);
            let of = |v: usize| if SKIP { *seen.get_unchecked(v).get_unchecked(at) } else { !0 };
            let any = (0..xs.len()).fold(0, |any, v| any | of(v));
            if b < 4 {
                sums[..xs.len()].iter_mut().for_each(|s| s[sum] = [zero; K]);
            }
            if any == 0 {
                continue;
            }
            for k in 0..K {
                let unit = P::unit(&block[k], u);
                for h in 0..P::FACTORS {
                    factors[h][k] = unit.factors[h];
                }
                if P::FOURS {
                    for h in 0..2 {
                        if any >> (16 * h) & 0xffff != 0 {
                            let [a, b, _, _] = P::fields(&unit, h);
                            (fields[2 * h][k], fields[2 * h + 1][k]) = (a, b);
                        }
                    }
                } else {
                    let four = P::fields(&unit, 0);
                    for v in 0..4 {
                        fields[v][k] = four[v];
                    }
                }
            }
            macro_rules! weight {
                ($i:expr) => {{
                let i: usize = $i;
                let v = if P::FOURS { i / 16 * 2 + i % 4 / 2 } else { i / 8 };
                let (by, level) = (_mm512_set1_epi32(*turns.get_unchecked(i)), _mm512_load_si512(P::levels().0.get_unchecked(i % 4).as_ptr().cast()));
                let mut w = [zero; K];
                for k in 0..K {
                    let two = _mm512_maskz_permutexvar_epi16(0xaaaa_aaaa, _mm512_rorv_epi32(fields.get_unchecked(v)[k], by), level);
                    w[k] = _mm512_mul_ps(_mm512_castsi512_ps(two), factors.get_unchecked(i / 16 * (P::FACTORS - 1))[k]);
                }
                w
                }};
            }
            let made = xs.len() >= MANY;
            if made {
                let mut some = any;
                while some != 0 {
                    let i = some.trailing_zeros() as usize;
                    some &= some - 1;
                    weights[i] = weight!(i);
                }
            }
            for v in 0..xs.len() {
                let (mut some, mut s) = (of(v), sums.get_unchecked(v)[sum]);
                let x = xs.get_unchecked(v).as_ptr().add(32 * at);
                while some != 0 {
                    let i = some.trailing_zeros() as usize;
                    some &= some - 1;
                    let (x, w) = (_mm512_set1_ps(*x.add(i)), if made { *weights.get_unchecked(i) } else { weight!(i) });
                    for k in 0..K {
                        s[k] = _mm512_fmadd_ps(w[k], x, s[k]);
                    }
                }
                sums.get_unchecked_mut(v)[sum] = s;
            }
        }
    }
    if SKIP && strange != 0 {
        return false;
    }
    // `nemo_kernels::halve`, 16 rows at a time.
    for (y, s) in ys.iter_mut().zip(sums) {
        for half in [16, 8, 4, 2, 1] {
            for i in 0..half {
                for k in 0..K {
                    s[i][k] = _mm512_add_ps(s[i][k], s[i + half][k]);
                }
            }
        }
        for k in 0..n.div_ceil(16) {
            let left = (n - 16 * k).min(16);
            _mm512_mask_storeu_ps(y.as_mut_ptr().add(to + 16 * k), ((1u32 << left) - 1) as u16, s[0][k]);
        }
    }
    true
}
