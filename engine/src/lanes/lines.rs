//! An expert's `down` in one of the packings of `packed`, by its columns. Four of five hidden values are exactly 0, and in the file's order
//! a cache line holds the codes of a row's neighbouring columns, so every line is read from RAM for the fifth. Here it is the other way
//! round: `ROWS` rows stand together, and line j has byte j of each. A byte of a block belongs to four columns, or to eight, or is a unit's or
//! a block's own (a scale, a half float), so a line whose columns all have an input of 0 is not read: about half of the codes and a third
//! of the signs are not. The matrix takes the place that it takes by rows (`turn`, and `back`).
//!
//! It is also less work. A line is 64 codes of one column of codes, so they are looked up as they stand, where `packed::sparse` first turns
//! the words of 16 rows; and so are a weight's five bits of 64 rows, by bytes: the lower and the upper byte of a level, which are put together
//! by the unpacking operations, of which a processor has more than of others that move bytes.
//!
//! The bits are those of order U for the reasons `packed` gives. Without AVX-512 VBMI the same form is `narrow`'s to compute.

use super::columns::{across, quarters};
use super::packed::{self, *};
use super::{Kind, narrow};
use crate::kquants::Kq;
use crate::simd::{Simd, simd};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Rows that stand together.
pub const ROWS: usize = 64;
/// The most inputs of a walk.
const MOST: usize = 8;
/// Inputs from which on every weight is made once for all.
const MANY: usize = 6;
/// Blocks of columns that RAM is asked for ahead.
const AHEAD: usize = 1;

/// Whether a matrix of so many rows is kept so on this processor.
pub fn takes(kind: Kind, rows: usize) -> bool {
    rows % ROWS == 0 && (packed::takes(simd(), kind) || narrow::takes(simd(), kind))
}

/// `ROWS` rows as a file has them, by columns.
pub fn turn(stored: &[u8], out: &mut [u8]) {
    let row = stored.len() / ROWS;
    assert!(stored.len() == row * ROWS && out.len() == stored.len() && takes(Kind::Kq(Kq::Iq3s), ROWS));
    // Safety: AVX-512, or AVX2, as `takes` says, and the sizes.
    unsafe {
        match simd() {
            Simd::Avx512 => turn_by(stored.as_ptr(), row, out.as_mut_ptr()),
            _ => narrow::across(stored.as_ptr(), ROWS, row, out.as_mut_ptr()),
        }
    }
}

/// `turn` undone.
pub fn back(turned: &[u8], out: &mut [u8]) {
    let row = turned.len() / ROWS;
    assert!(turned.len() == row * ROWS && out.len() == turned.len() && takes(Kind::Kq(Kq::Iq3s), ROWS));
    // Safety: AVX-512, or AVX2, as `takes` says, and the sizes.
    unsafe {
        match simd() {
            Simd::Avx512 => back_by(turned.as_ptr(), row, out.as_mut_ptr()),
            _ => narrow::across(turned.as_ptr(), row, ROWS, out.as_mut_ptr()),
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn turn_by(from: *const u8, row: usize, out: *mut u8) {
    for j in (0..row / 16 * 16).step_by(16) {
        let mut rows = [_mm512_setzero_si512(); 16];
        for i in 0..16 {
            let four: [*const u8; 4] = [0, 16, 32, 48].map(|k| from.add((i + k) * row + j));
            four.iter().for_each(|p| _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(192).cast()));
            let v = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(_mm_loadu_si128(four[0].cast())), _mm_loadu_si128(four[1].cast()));
            rows[i] = _mm512_inserti32x4::<3>(_mm512_inserti32x4::<2>(v, _mm_loadu_si128(four[2].cast())), _mm_loadu_si128(four[3].cast()));
        }
        for (i, line) in across(rows).into_iter().enumerate() {
            _mm512_storeu_si512(out.add((j + i) * ROWS).cast(), line);
        }
    }
    for j in row / 16 * 16..row {
        (0..ROWS).for_each(|r| *out.add(j * ROWS + r) = *from.add(r * row + j));
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn back_by(from: *const u8, row: usize, out: *mut u8) {
    for j in (0..row / 16 * 16).step_by(16) {
        let mut lines = [_mm512_setzero_si512(); 16];
        for i in 0..16 {
            lines[i] = _mm512_loadu_si512(from.add((j + i) * ROWS).cast());
        }
        for (i, v) in across(lines).into_iter().enumerate() {
            let to = |k: usize| out.add((i + 16 * k) * row + j).cast::<__m128i>();
            _mm_storeu_si128(to(0), _mm512_castsi512_si128(v));
            _mm_storeu_si128(to(1), _mm512_extracti32x4_epi32::<1>(v));
            _mm_storeu_si128(to(2), _mm512_extracti32x4_epi32::<2>(v));
            _mm_storeu_si128(to(3), _mm512_extracti32x4_epi32::<3>(v));
        }
    }
    for j in row / 16 * 16..row {
        (0..ROWS).for_each(|r| *out.add(r * row + j) = *from.add(j * ROWS + r));
    }
}

/// The upper halves of numbers, their lower bytes and their upper ones, by the low six bits of a byte.
type Halves = Lined<[[u8; 64]; 2]>;

/// `Levels` so, a place each.
const fn apart(levels: &Levels) -> Lined<[[[u8; 64]; 2]; 4]> {
    let mut all = [[[0; 64]; 2]; 4];
    let mut i = 0;
    while i < 256 {
        let [low, high] = levels.0[i / 64][i % 32].to_le_bytes();
        all[i / 64][0][i % 64] = low;
        all[i / 64][1][i % 64] = high;
        i += 1;
    }
    Lined(all)
}
static BYTES_3S: Lined<[[[u8; 64]; 2]; 4]> = apart(&LEVELS_3S);
static BYTES_3XXS: Lined<[[[u8; 64]; 2]; 4]> = apart(&LEVELS_3XXS);
static BYTES_2: Lined<[[[u8; 64]; 2]; 4]> = apart(&LEVELS_2);
static BYTES_1: Lined<[[[u8; 64]; 2]; 4]> = apart(&LEVELS_1);

/// What a scale, the lowest `bits` bits of a byte, makes of a block's half float: (0.5 + scale) times `by`.
const fn scales(by: f32, bits: u32) -> Halves {
    let mut all = [[0; 64]; 2];
    let mut s = 0;
    while s < 64 {
        let v = ((0.5 + (s & ((1 << bits) - 1)) as f32) * by).to_bits();
        assert!(v & 0xffff == 0);
        all[0][s] = (v >> 16) as u8;
        all[1][s] = (v >> 24) as u8;
        s += 1;
    }
    Lined(all)
}
static SCALES_3S: Halves = scales(2.0, 4);
static SCALES_3XXS: Halves = scales(0.5, 4);
static SCALES_2: Halves = scales(0.25, 4);
static SCALES_1: Halves = scales(2.0, 3);

/// A byte's signs of eight weights moved so that weights 4 h + 2 p and the next have theirs at bits 3 and 4; what comes from the byte beside
/// it falls on other bits. Vector 2 h + p.
static SIGNS_3: [Lined<[u8; 64]>; 4] = [signs_3(0), signs_3(1), signs_3(2), signs_3(3)];
const fn signs_3(v: usize) -> Lined<[u8; 64]> {
    bytes!(|i| (64 + 8 * (i % 8) + 2 * v - 3) % 64)
}
/// So that weights 2 v and the next have them at bits 4 and 5 for an even v, at bits 2 and 3 for an odd one.
static SIGNS_2: [Lined<[u8; 64]>; 4] = [signs_2(0), signs_2(1), signs_2(2), signs_2(3)];
const fn signs_2(v: usize) -> Lined<[u8; 64]> {
    bytes!(|i| (64 + 8 * (i % 8) + 2 * v - [4, 2][v % 2]) % 64)
}

#[inline(always)]
unsafe fn line(block: *const u8, j: usize) -> Bits {
    _mm512_loadu_si512(block.add(ROWS * j).cast())
}
/// Every byte's bits `by` on; its upper ones are the next byte's.
#[inline(always)]
unsafe fn past(v: Bits, by: usize) -> Bits {
    _mm512_srlv_epi16(v, _mm512_set1_epi16(by as i16))
}
#[inline(always)]
unsafe fn bit(v: Bits, k: usize) -> __mmask64 {
    _mm512_test_epi8_mask(v, _mm512_set1_epi8((1u8 << k) as i8))
}

/// 64 numbers whose lower halves are 0, by six bits a row: vector j has in lane l row 16 (l / 4) + 4 j + l % 4.
#[inline(always)]
unsafe fn numbers(table: *const [u8; 64], index: Bits) -> [Floats; 4] {
    let (low, high) = (_mm512_permutexvar_epi8(index, _mm512_load_si512(table.cast())), _mm512_permutexvar_epi8(index, _mm512_load_si512(table.add(1).cast())));
    let (a, b, zero) = (_mm512_unpacklo_epi8(low, high), _mm512_unpackhi_epi8(low, high), _mm512_setzero_si512());
    [
        _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, a)),
        _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, a)),
        _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, b)),
        _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, b)),
    ]
}

/// The half floats of 64 rows, by their lower bytes and their upper ones, in the order of `numbers`.
#[inline(always)]
unsafe fn half_floats(low: Bits, high: Bits) -> [Floats; 4] {
    let (a, b, zero) = (_mm512_unpacklo_epi8(low, high), _mm512_unpackhi_epi8(low, high), _mm512_setzero_si512());
    [
        _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_unpacklo_epi16(a, zero))),
        _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_unpackhi_epi16(a, zero))),
        _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_unpacklo_epi16(b, zero))),
        _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_unpackhi_epi16(b, zero))),
    ]
}

/// A packing: which lines of a block are whose. `u` is a unit of 32 columns, `e` eight of its columns.
pub(super) trait Lines {
    const BYTES: usize;
    /// Columns of a code: 4 or 8.
    const COLUMNS: usize;
    /// Factors of a unit.
    const FACTORS: usize = 1;
    fn levels() -> *const [[u8; 64]; 2];
    fn scales() -> *const [u8; 64];
    /// The line of the codes of columns from `COLUMNS` c on.
    fn codes(u: usize, c: usize) -> usize;
    /// The lines that have the signs of columns from 8 e on, or what they are made of.
    fn signs_at(u: usize, e: usize) -> std::ops::RangeInclusive<usize>;
    /// The further bits of those codes.
    unsafe fn more(block: *const u8, u: usize, c: usize) -> [__mmask64; 3];
    unsafe fn signs(block: *const u8, u: usize, e: usize) -> Bits;
    /// The scale of the unit's columns 16 h on, in each byte's lowest bits.
    unsafe fn scale(block: *const u8, u: usize, h: usize) -> Bits;
    #[inline(always)]
    unsafe fn halves(block: *const u8) -> [Floats; 4] {
        half_floats(line(block, 0), line(block, 1))
    }
    /// The first line that neither codes nor signs are, and how many follow for the block, for each such run.
    const OWN: &'static [(usize, usize)];
    unsafe fn look(p: usize, codes: Bits, more: &[__mmask64; 3]) -> Bits;
}

pub(super) struct S3;
impl Lines for S3 {
    const BYTES: usize = 110;
    const COLUMNS: usize = 4;
    const OWN: &'static [(usize, usize)] = &[(0, 2), (66, 8), (106, 4)];
    #[inline(always)]
    fn levels() -> *const [[u8; 64]; 2] {
        BYTES_3S.0.as_ptr()
    }
    #[inline(always)]
    fn scales() -> *const [u8; 64] {
        SCALES_3S.0.as_ptr()
    }
    #[inline(always)]
    fn codes(u: usize, c: usize) -> usize {
        2 + 8 * u + c
    }
    #[inline(always)]
    fn signs_at(u: usize, e: usize) -> std::ops::RangeInclusive<usize> {
        74 + 4 * u + e..=74 + 4 * u + e
    }
    #[inline(always)]
    unsafe fn more(block: *const u8, u: usize, c: usize) -> [__mmask64; 3] {
        [bit(line(block, 66 + u), c), 0, 0]
    }
    #[inline(always)]
    unsafe fn signs(block: *const u8, u: usize, e: usize) -> Bits {
        line(block, 74 + 4 * u + e)
    }
    #[inline(always)]
    unsafe fn scale(block: *const u8, u: usize, _: usize) -> Bits {
        nibble(line(block, 106 + u / 2), u % 2)
    }
    #[inline(always)]
    unsafe fn look(p: usize, codes: Bits, more: &[__mmask64; 3]) -> Bits {
        look(&GRID_3S.0[p], codes, more)
    }
}

/// A byte's half, with others' bits above it.
#[inline(always)]
unsafe fn nibble(v: Bits, h: usize) -> Bits {
    match h {
        0 => _mm512_and_si512(v, _mm512_set1_epi8(15)),
        _ => _mm512_and_si512(_mm512_srli_epi16::<4>(v), _mm512_set1_epi8(15)),
    }
}

pub(super) struct Xxs3;
impl Lines for Xxs3 {
    const BYTES: usize = 98;
    const COLUMNS: usize = 4;
    const OWN: &'static [(usize, usize)] = &[(0, 2)];
    #[inline(always)]
    fn levels() -> *const [[u8; 64]; 2] {
        BYTES_3XXS.0.as_ptr()
    }
    #[inline(always)]
    fn scales() -> *const [u8; 64] {
        SCALES_3XXS.0.as_ptr()
    }
    #[inline(always)]
    fn codes(u: usize, c: usize) -> usize {
        2 + 8 * u + c
    }
    #[inline(always)]
    fn signs_at(u: usize, e: usize) -> std::ops::RangeInclusive<usize> {
        66 + 4 * u + e.max(1) - 1..=66 + 4 * u + e
    }
    #[inline(always)]
    unsafe fn more(_: *const u8, _: usize, _: usize) -> [__mmask64; 3] {
        [0; 3]
    }
    #[inline(always)]
    unsafe fn signs(block: *const u8, u: usize, e: usize) -> Bits {
        sevens(block, 66 + 4 * u, e)
    }
    #[inline(always)]
    unsafe fn scale(block: *const u8, u: usize, _: usize) -> Bits {
        nibble(line(block, 69 + 4 * u), 1)
    }
    #[inline(always)]
    unsafe fn look(p: usize, codes: Bits, more: &[__mmask64; 3]) -> Bits {
        look(&GRID_3XXS.0[p], codes, more)
    }
}

/// The signs of index e of the four of seven bits in the four lines from `first` on: a word a row, whose upper four bits are its scale.
#[inline(always)]
unsafe fn sevens(block: *const u8, first: usize, e: usize) -> Bits {
    // Bits 7 e to 7 e + 6: the upper e bits of byte e - 1 below the lower 7 - e of byte e. The eighth bit is not looked at.
    match e {
        0 => of_sevens(line(block, first)),
        _ => {
            let (below, own) = (line(block, first + e - 1), line(block, first + e));
            let low = _mm512_and_si512(past(below, 8 - e), _mm512_set1_epi8((1i16 << e) as i8 - 1));
            let high = _mm512_andnot_si512(_mm512_set1_epi8((1i16 << e) as i8 - 1), _mm512_sllv_epi16(own, _mm512_set1_epi16(e as i16)));
            of_sevens(_mm512_or_si512(low, high))
        }
    }
}

pub(super) struct S2;
impl Lines for S2 {
    const BYTES: usize = 82;
    const COLUMNS: usize = 8;
    const FACTORS: usize = 2;
    const OWN: &'static [(usize, usize)] = &[(0, 2), (66, 16)];
    #[inline(always)]
    fn levels() -> *const [[u8; 64]; 2] {
        BYTES_2.0.as_ptr()
    }
    #[inline(always)]
    fn scales() -> *const [u8; 64] {
        SCALES_2.0.as_ptr()
    }
    #[inline(always)]
    fn codes(u: usize, c: usize) -> usize {
        2 + 4 * u + c
    }
    #[inline(always)]
    fn signs_at(u: usize, e: usize) -> std::ops::RangeInclusive<usize> {
        34 + 4 * u + e..=34 + 4 * u + e
    }
    #[inline(always)]
    unsafe fn more(block: *const u8, u: usize, c: usize) -> [__mmask64; 3] {
        let v = line(block, 66 + u);
        [bit(v, 2 * c), bit(v, 2 * c + 1), 0]
    }
    #[inline(always)]
    unsafe fn signs(block: *const u8, u: usize, e: usize) -> Bits {
        line(block, 34 + 4 * u + e)
    }
    #[inline(always)]
    unsafe fn scale(block: *const u8, u: usize, h: usize) -> Bits {
        nibble(line(block, 74 + u), h)
    }
    #[inline(always)]
    unsafe fn look(p: usize, codes: Bits, more: &[__mmask64; 3]) -> Bits {
        look(&GRID_2S.0[p], codes, more)
    }
}

pub(super) struct Xs2;
impl Lines for Xs2 {
    const BYTES: usize = 74;
    const COLUMNS: usize = 8;
    const FACTORS: usize = 2;
    const OWN: &'static [(usize, usize)] = &[(0, 2), (66, 8)];
    #[inline(always)]
    fn levels() -> *const [[u8; 64]; 2] {
        BYTES_2.0.as_ptr()
    }
    #[inline(always)]
    fn scales() -> *const [u8; 64] {
        SCALES_2.0.as_ptr()
    }
    #[inline(always)]
    fn codes(u: usize, c: usize) -> usize {
        2 + 8 * u + 2 * c
    }
    #[inline(always)]
    fn signs_at(u: usize, e: usize) -> std::ops::RangeInclusive<usize> {
        3 + 8 * u + 2 * e..=3 + 8 * u + 2 * e
    }
    #[inline(always)]
    unsafe fn more(block: *const u8, u: usize, c: usize) -> [__mmask64; 3] {
        [bit(line(block, 3 + 8 * u + 2 * c), 0), 0, 0]
    }
    #[inline(always)]
    unsafe fn signs(block: *const u8, u: usize, e: usize) -> Bits {
        of_sevens(past(line(block, 3 + 8 * u + 2 * e), 1))
    }
    #[inline(always)]
    unsafe fn scale(block: *const u8, u: usize, h: usize) -> Bits {
        nibble(line(block, 66 + u), h)
    }
    #[inline(always)]
    unsafe fn look(p: usize, codes: Bits, more: &[__mmask64; 3]) -> Bits {
        look(&GRID_2XS.0[p], codes, more)
    }
}

pub(super) struct Xxs2;
impl Lines for Xxs2 {
    const BYTES: usize = 66;
    const COLUMNS: usize = 8;
    const OWN: &'static [(usize, usize)] = &[(0, 2)];
    #[inline(always)]
    fn levels() -> *const [[u8; 64]; 2] {
        BYTES_2.0.as_ptr()
    }
    #[inline(always)]
    fn scales() -> *const [u8; 64] {
        SCALES_2.0.as_ptr()
    }
    #[inline(always)]
    fn codes(u: usize, c: usize) -> usize {
        2 + 8 * u + c
    }
    #[inline(always)]
    fn signs_at(u: usize, e: usize) -> std::ops::RangeInclusive<usize> {
        6 + 8 * u + e.max(1) - 1..=6 + 8 * u + e
    }
    #[inline(always)]
    unsafe fn more(_: *const u8, _: usize, _: usize) -> [__mmask64; 3] {
        [0; 3]
    }
    #[inline(always)]
    unsafe fn signs(block: *const u8, u: usize, e: usize) -> Bits {
        sevens(block, 6 + 8 * u, e)
    }
    #[inline(always)]
    unsafe fn scale(block: *const u8, u: usize, _: usize) -> Bits {
        nibble(line(block, 9 + 8 * u), 1)
    }
    #[inline(always)]
    unsafe fn look(p: usize, codes: Bits, more: &[__mmask64; 3]) -> Bits {
        look(&GRID_2XXS.0[p], codes, more)
    }
}

pub(super) struct S1;
impl Lines for S1 {
    const BYTES: usize = 50;
    const COLUMNS: usize = 8;
    const OWN: &'static [(usize, usize)] = &[(0, 2), (34, 16)];
    #[inline(always)]
    fn levels() -> *const [[u8; 64]; 2] {
        BYTES_1.0.as_ptr()
    }
    #[inline(always)]
    fn scales() -> *const [u8; 64] {
        SCALES_1.0.as_ptr()
    }
    #[inline(always)]
    fn codes(u: usize, c: usize) -> usize {
        2 + 4 * u + c
    }
    #[inline(always)]
    fn signs_at(u: usize, _: usize) -> std::ops::RangeInclusive<usize> {
        35 + 2 * u..=35 + 2 * u
    }
    #[inline(always)]
    unsafe fn more(block: *const u8, u: usize, c: usize) -> [__mmask64; 3] {
        let own = [line(block, 34 + 2 * u), line(block, 35 + 2 * u)];
        let k = 3 * c;
        [bit(own[k / 8], k % 8), bit(own[(k + 1) / 8], (k + 1) % 8), bit(own[(k + 2) / 8], (k + 2) % 8)]
    }
    #[inline(always)]
    unsafe fn signs(block: *const u8, u: usize, _: usize) -> Bits {
        _mm512_movm_epi8(bit(line(block, 35 + 2 * u), 7))
    }
    #[inline(always)]
    unsafe fn scale(block: *const u8, u: usize, _: usize) -> Bits {
        nibble(line(block, 35 + 2 * u), 1)
    }
    #[inline(always)]
    unsafe fn look(p: usize, codes: Bits, more: &[__mmask64; 3]) -> Bits {
        look(&GRID_1.0[p], codes, more)
    }
}

pub(super) struct M1;
impl Lines for M1 {
    const BYTES: usize = 56;
    const COLUMNS: usize = 8;
    const FACTORS: usize = 2;
    const OWN: &'static [(usize, usize)] = &[(32, 24)];
    #[inline(always)]
    fn levels() -> *const [[u8; 64]; 2] {
        BYTES_1.0.as_ptr()
    }
    #[inline(always)]
    fn scales() -> *const [u8; 64] {
        SCALES_1.0.as_ptr()
    }
    #[inline(always)]
    fn codes(u: usize, c: usize) -> usize {
        4 * u + c
    }
    #[inline(always)]
    fn signs_at(u: usize, e: usize) -> std::ops::RangeInclusive<usize> {
        32 + 2 * u + e / 2..=32 + 2 * u + e / 2
    }
    #[inline(always)]
    unsafe fn more(block: *const u8, u: usize, c: usize) -> [__mmask64; 3] {
        let (own, k) = (line(block, 32 + 2 * u + c / 2), 4 * (c % 2));
        [bit(own, k), bit(own, k + 1), bit(own, k + 2)]
    }
    #[inline(always)]
    unsafe fn signs(block: *const u8, u: usize, e: usize) -> Bits {
        _mm512_movm_epi8(bit(line(block, 32 + 2 * u + e / 2), 4 * (e % 2) + 3))
    }
    /// Three bits from bit 6 (u % 2) + 3 h on of the word of 16 that two units share.
    #[inline(always)]
    unsafe fn scale(block: *const u8, u: usize, h: usize) -> Bits {
        let (low, high) = (line(block, 48 + u / 2 * 2), line(block, 49 + u / 2 * 2));
        match 2 * (u % 2) + h {
            0 => low,
            1 => past(low, 3),
            2 => _mm512_or_si512(_mm512_and_si512(past(low, 6), _mm512_set1_epi8(3)), _mm512_and_si512(_mm512_slli_epi16::<2>(high), _mm512_set1_epi8(4))),
            _ => past(high, 1),
        }
    }
    /// The upper halves of the four words' upper bytes are the nibbles of d.
    #[inline(always)]
    unsafe fn halves(block: *const u8) -> [Floats; 4] {
        let upper = _mm512_set1_epi8(0xf0u8 as i8);
        let low = _mm512_or_si512(nibble(line(block, 49), 1), _mm512_and_si512(line(block, 51), upper));
        let high = _mm512_or_si512(nibble(line(block, 53), 1), _mm512_and_si512(line(block, 55), upper));
        half_floats(low, high)
    }
    #[inline(always)]
    unsafe fn look(p: usize, codes: Bits, more: &[__mmask64; 3]) -> Bits {
        look(&GRID_1.0[p], codes, more)
    }
}

/// ys[v] = `ROWS` rows, by columns, times xs[v]; seen[v] is what `columns::look` says of xs[v].
pub fn product(kq: Kq, turned: &[u8], xs: &[&[f32]], seen: &[&[u32]], ys: &mut [&mut [f32]]) {
    let blocks = turned.len() / (ROWS * kq.block_bytes());
    assert!(turned.len() == blocks * ROWS * kq.block_bytes() && takes(Kind::Kq(kq), ROWS) && xs.len() == ys.len() && xs.len() == seen.len());
    assert!(xs.iter().all(|x| x.len() == 256 * blocks) && seen.iter().all(|s| s.len() > 8 * blocks) && ys.iter().all(|y| y.len() == ROWS));
    if narrow::takes(simd(), Kind::Kq(kq)) {
        // Safety: AVX2, as `takes` says, and the sizes.
        return unsafe { narrow::lines(kq, turned, xs, seen, ys) };
    }
    for v in (0..xs.len()).step_by(MOST) {
        let some = v..(v + MOST).min(xs.len());
        let (xs, seen, ys) = (&xs[some.clone()], &seen[some.clone()], &mut ys[some]);
        macro_rules! by {
            ($p:ident) => {
                // Safety: the processor has what `takes` asks for, and the sizes are right.
                unsafe {
                    if !(seen.iter().all(|s| s[8 * blocks] == 1) && walk::<$p, true>(turned.as_ptr(), blocks, xs, seen, ys)) {
                        walk::<$p, false>(turned.as_ptr(), blocks, xs, seen, ys);
                    }
                }
            };
        }
        match kq {
            Kq::Iq3s => by!(S3),
            Kq::Iq3xxs => by!(Xxs3),
            Kq::Iq2s => by!(S2),
            Kq::Iq2xs => by!(Xs2),
            Kq::Iq2xxs => by!(Xxs2),
            Kq::Iq1m => by!(M1),
            Kq::Iq1s => by!(S1),
            _ => unreachable!("`takes` has none of these"),
        }
    }
}

/// Asks RAM for the lines that a product reads whatever the inputs are.
pub fn ask(kq: Kq, turned: &[u8]) {
    let own = match kq {
        Kq::Iq3s => S3::OWN,
        Kq::Iq3xxs => Xxs3::OWN,
        Kq::Iq2s => S2::OWN,
        Kq::Iq2xs => Xs2::OWN,
        Kq::Iq2xxs => Xxs2::OWN,
        Kq::Iq1m => M1::OWN,
        Kq::Iq1s => S1::OWN,
        _ => &[],
    };
    for block in turned.chunks_exact(ROWS * kq.block_bytes()) {
        for (first, lines) in own {
            // Safety: no more than a hint.
            (*first..first + lines).for_each(|j| unsafe { _mm_prefetch::<_MM_HINT_T0>(block.as_ptr().add(ROWS * j).cast()) });
        }
    }
}

/// `product` for at most `MOST` inputs; `SKIP`: without the columns whose input is 0. False: a block's half float is no number, so that they may
/// not be left out, and `ys` is as it was.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vl,avx2,fma,f16c")]
unsafe fn walk<P: Lines, const SKIP: bool>(turned: *const u8, blocks: usize, xs: &[&[f32]], seen: &[&[u32]], ys: &mut [&mut [f32]]) -> bool {
    let zero = _mm512_setzero_ps();
    // None of these is zeroed: each is written before it is read, and a store of a whole vector takes a processor two cycles.
    let mut sums = MaybeUninit::<[[[Floats; 4]; 32]; MOST]>::uninit();
    let sums = &mut *sums.as_mut_ptr();
    let mut fields = MaybeUninit::<[Bits; 16]>::uninit(); // [two columns]
    let fields = &mut *fields.as_mut_ptr();
    let mut weights = MaybeUninit::<[[Floats; 4]; 32]>::uninit();
    let weights = &mut *weights.as_mut_ptr();
    let mut factors = [[zero; 4]; 2];
    if blocks < 4 {
        sums[..xs.len()].iter_mut().for_each(|s| s[8 * blocks..].fill([zero; 4]));
    }
    let mut strange = 0;
    for b in 0..blocks {
        let block = turned.add(b * ROWS * P::BYTES);
        if b + AHEAD < blocks {
            let block = block.add(AHEAD * ROWS * P::BYTES);
            for (first, lines) in P::OWN {
                (*first..first + lines).for_each(|j| _mm_prefetch::<_MM_HINT_T0>(block.add(ROWS * j).cast()));
            }
            for u in 0..8 {
                let any = seen.iter().fold(0, |any, s| any | *s.get_unchecked(8 * (b + AHEAD) + u));
                for e in 0..4 {
                    let eight = any >> (8 * e) & 255;
                    if eight != 0 {
                        for j in P::signs_at(u, e) {
                            _mm_prefetch::<_MM_HINT_T0>(block.add(ROWS * j).cast());
                        }
                        for c in 0..8 / P::COLUMNS {
                            if P::COLUMNS == 8 || eight >> (4 * c) & 15 != 0 {
                                _mm_prefetch::<_MM_HINT_T0>(block.add(ROWS * P::codes(u, 8 / P::COLUMNS * e + c)).cast());
                            }
                        }
                    }
                }
            }
        }
        let d = P::halves(block);
        for j in 0..4 {
            strange |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(d[j]), _mm512_set1_epi32(0x7f80_0000)), _mm512_set1_epi32(0x7f80_0000));
        }
        for u in 0..8 {
            let (at, sum) = (8 * b + u, (8 * b + u) % 32);
            let of = |v: usize| if SKIP { *seen.get_unchecked(v).get_unchecked(at) } else { !0 };
            let any = (0..xs.len()).fold(0, |any, v| any | of(v));
            if b < 4 {
                sums[..xs.len()].iter_mut().for_each(|s| s[sum] = [zero; 4]);
            }
            if any == 0 {
                continue;
            }
            for h in 0..P::FACTORS {
                let scale = numbers(P::scales(), P::scale(block, u, h));
                for j in 0..4 {
                    factors[h][j] = _mm512_mul_ps(d[j], scale[j]);
                }
            }
            for e in 0..4 {
                let eight = any >> (8 * e) & 255;
                if eight == 0 {
                    continue;
                }
                let signs = P::signs(block, u, e);
                if P::COLUMNS == 8 {
                    let (codes, more) = (line(block, P::codes(u, e)), P::more(block, u, e));
                    let (first, last) = (P::look(0, codes, &more), P::look(1, codes, &more));
                    fields[4 * e] = either(first, spread(&SIGNS_2[0], signs), _mm512_set1_epi8(0x30));
                    fields[4 * e + 1] = either(first, spread(&SIGNS_2[1], signs), _mm512_set1_epi8(0x0C));
                    fields[4 * e + 2] = either(last, spread(&SIGNS_2[2], signs), _mm512_set1_epi8(0x30));
                    fields[4 * e + 3] = either(last, spread(&SIGNS_2[3], signs), _mm512_set1_epi8(0x0C));
                } else {
                    for h in 0..2 {
                        if eight >> (4 * h) & 15 != 0 {
                            let (codes, more) = (line(block, P::codes(u, 2 * e + h)), P::more(block, u, 2 * e + h));
                            fields[4 * e + 2 * h] = either(P::look(0, codes, &more), spread(&SIGNS_3[2 * h], signs), _mm512_set1_epi8(0x18));
                            fields[4 * e + 2 * h + 1] = either(P::look(1, codes, &more), spread(&SIGNS_3[2 * h + 1], signs), _mm512_set1_epi8(0x18));
                        }
                    }
                }
            }
            macro_rules! weight {
                ($i:expr) => {{
                    let i: usize = $i;
                    let by = if P::COLUMNS == 8 { i % 4 } else { 3 * (i % 2) };
                    let mut w = numbers(P::levels().add(i % 4).cast(), past(*fields.get_unchecked(i / 2), by));
                    for j in 0..4 {
                        w[j] = _mm512_mul_ps(w[j], factors.get_unchecked(i / 16 * (P::FACTORS - 1))[j]);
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
                    for j in 0..4 {
                        s[j] = _mm512_fmadd_ps(w[j], x, s[j]);
                    }
                }
                sums.get_unchecked_mut(v)[sum] = s;
            }
        }
    }
    if SKIP && strange != 0 {
        return false;
    }
    // `nemo_kernels::halve`, and the rows in their order again.
    for (y, s) in ys.iter_mut().zip(sums) {
        for half in [16, 8, 4, 2, 1] {
            for i in 0..half {
                for j in 0..4 {
                    s[i][j] = _mm512_add_ps(s[i][j], s[i + half][j]);
                }
            }
        }
        for (k, v) in quarters(s[0].map(|v| _mm512_castps_si512(v))).into_iter().enumerate() {
            _mm512_storeu_si512(y.as_mut_ptr().add(16 * k).cast(), v);
        }
    }
    true
}
