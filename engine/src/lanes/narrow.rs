//! The packings of `packed` on a processor without AVX-512 VBMI, by vectors of eight lanes (AVX2 with FMA and F16C). The bits are those of order
//! U for the reasons `packed` gives.
//!
//! **A code by a load.** AVX2 has no look-up in a table of 256 entries but the plain one, a load for each code: an entry of ggml's grids is
//! four or eight bytes, a weight's magnitude each, so eight codes give a vector whose lanes have four weights each, or two such vectors. Everything
//! after that is done for whole vectors: the signs of 32 weights by five operations, and then for eight weights one that takes a byte to the
//! top of its lane, one that makes a float of it (2^24 times the magnitude), a product with the lanes' factors and a fused multiply-add. (Looked
//! up by `vpshufb`, sixteen entries at a time, a grid of 256 entries of four weights takes 62 operations for 32 codes, which does not beat 32
//! loads and as many insertions; `vpgatherdd` is made of more operations than those on many processors.)
//!
//! **Two ways through a matrix**, as there: `product`, whose lanes are eight units of a row, for inputs of any kind; and `lines`, for an expert's
//! last matrix as it stands by its columns (`super::lines`), whose lanes are eight rows. There a code whose columns all have an input of 0 is neither
//! read nor looked up.

use super::lines::{Lines, M1, ROWS, S1, S2, S3, Xs2, Xxs2, Xxs3};
use super::wide::turned;
use super::{Kind, Matrix, packed};
use crate::kquant_grids::{IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID};
use crate::kquants::Kq;
use crate::simd::Simd;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::ops::Range;

/// Whether `product` computes a matrix of this kind where the path is this one; `lines` does too.
pub fn takes(path: Simd, kind: Kind) -> bool {
    path > Simd::Scalar && matches!(kind, Kind::Kq(Kq::Iq3s | Kq::Iq3xxs | Kq::Iq2s | Kq::Iq2xs | Kq::Iq2xxs | Kq::Iq1m | Kq::Iq1s)) && !packed::takes(path, kind)
}

type Bits = __m256i;
type Floats = __m256;

/// Bytes from a vector's beginning on, or a cache line's.
#[repr(align(64))]
struct Lined<T>(T);

#[inline(always)]
unsafe fn load<T>(from: &Lined<T>) -> Bits {
    _mm256_load_si256((from as *const Lined<T>).cast())
}
#[inline(always)]
unsafe fn at(p: *const u8) -> Bits {
    _mm256_loadu_si256(p.cast())
}
/// Eight bytes, or 16, in both halves of a vector.
#[inline(always)]
unsafe fn eight_twice(p: *const u8) -> Bits {
    _mm256_set1_epi64x(p.cast::<i64>().read_unaligned())
}
#[inline(always)]
unsafe fn sixteen_twice(p: *const u8) -> Bits {
    _mm256_broadcastsi128_si256(_mm_loadu_si128(p.cast()))
}

/// The 32 bytes `$e` for `$i` = 0 to 31: what a shuffle takes from where, in each half of a vector from the same half.
macro_rules! bytes {
    (|$i:ident| $e:expr) => {{
        let mut all = [0u8; 32];
        let mut $i = 0;
        while $i < 32 {
            all[$i] = ($e) as u8;
            $i += 1;
        }
        Lined(all)
    }};
}
/// The 16 words `$e` for `$i` = 0 to 15.
macro_rules! words {
    (|$i:ident| $e:expr) => {{
        let mut all = [0u16; 16];
        let mut $i = 0;
        while $i < 16 {
            all[$i] = ($e) as u16;
            $i += 1;
        }
        Lined(all)
    }};
}
/// Where a shuffle makes a 0.
const ZERO: usize = 0x80;

/// IQ1's values -1, 0 and 1 with their delta of an eighth added, times 8. Where the delta is taken off they are less by 2.
static GRID_1: Lined<[u64; 2048]> = {
    let mut all = [0; 2048];
    let mut c = 0;
    while c < 2048 {
        let mut m = IQ1S_GRID[c].to_le_bytes();
        let mut j = 0;
        while j < 8 {
            m[j] = (8 * m[j] as i8 + 1) as u8;
            j += 1;
        }
        all[c] = u64::from_le_bytes(m);
        c += 1;
    }
    Lined(all)
};

/// Byte j of a lane at its top, and nothing below it.
static TOP: [Lined<[u8; 32]>; 4] = [top(0), top(1), top(2), top(3)];
const fn top(j: usize) -> Lined<[u8; 32]> {
    bytes!(|i| if i % 4 == 3 { i % 16 / 4 * 4 + j } else { ZERO })
}
/// Byte b of a lane four times, and the bits that weights 0 to 3, or 4 to 7, of a byte of signs have there.
static BYTE: [Lined<[u8; 32]>; 4] = [byte(0), byte(1), byte(2), byte(3)];
const fn byte(b: usize) -> Lined<[u8; 32]> {
    bytes!(|i| i % 16 / 4 * 4 + b)
}
static BIT: [Lined<[u8; 32]>; 2] = [bytes!(|i| 1 << (i % 4)), bytes!(|i| 16 << (i % 4))];
/// Of 16 bytes in each half, byte l of the first eight four times in lane l, or of the last eight.
static ROW: [Lined<[u8; 32]>; 2] = [bytes!(|i| i / 4), bytes!(|i| 8 + i / 4)];
/// Whether a byte's low four bits have an odd number of ones, at its top.
static ODD: Lined<[u8; 32]> = bytes!(|i| (i % 16usize).count_ones() % 2 << 7);

/// Bits i of bytes of seven bits, and at the top the one that makes their number even, as ggml's `ksigns_iq2xs` has it.
#[inline(always)]
unsafe fn with_eighth(v: Bits) -> Bits {
    let four = _mm256_and_si256(_mm256_xor_si256(v, _mm256_srli_epi16::<4>(v)), _mm256_set1_epi8(15));
    _mm256_or_si256(v, _mm256_shuffle_epi8(load(&ODD), four))
}
/// The signs by the four indices of seven bits in each lane.
#[inline(always)]
unsafe fn of_sevens(own: Bits) -> Bits {
    let seven = |v: Bits, mask: i32| _mm256_and_si256(v, _mm256_set1_epi32(mask));
    let low = _mm256_or_si256(seven(own, 0x7f), seven(_mm256_slli_epi32::<1>(own), 0x7f00));
    let high = _mm256_or_si256(seven(_mm256_slli_epi32::<2>(own), 0x7f_0000), seven(_mm256_slli_epi32::<3>(own), 0x7f00_0000));
    with_eighth(_mm256_or_si256(low, high))
}

/// The even or the odd ones of 16 words of 32 bits, those of `a` before those of `b`.
#[inline(always)]
unsafe fn every_other<const ODD: i32>(a: Bits, b: Bits) -> Bits {
    _mm256_permute4x64_epi64::<0xD8>(_mm256_castps_si256(_mm256_shuffle_ps::<ODD>(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))))
}

/// The codes of a block with their further bits, unit after unit, or those of a line.
type Codes = Lined<[u16; 64]>;

/// The low eight bits of 16 codes and, from bit 8 on, what `mask` leaves of `more`.
#[inline(always)]
unsafe fn put(room: &mut Codes, k: usize, codes: *const u8, more: Bits, mask: i16) {
    let all = _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(codes.cast())), _mm256_and_si256(more, _mm256_set1_epi16(mask)));
    _mm256_store_si256(room.0.as_mut_ptr().add(16 * k).cast(), all);
}

/// Bits `by` on of every byte, and above them the next byte's; and the other way.
#[inline(always)]
unsafe fn past(v: Bits, by: usize) -> Bits {
    _mm256_srl_epi16(v, _mm_cvtsi32_si128(by as i32))
}
#[inline(always)]
unsafe fn up(v: Bits, by: usize) -> Bits {
    _mm256_sll_epi16(v, _mm_cvtsi32_si128(by as i32))
}
#[inline(always)]
unsafe fn only(v: Bits, mask: u8) -> Bits {
    _mm256_and_si256(v, _mm256_set1_epi8(mask as i8))
}

/// Rows 32 t on of line j.
#[inline(always)]
unsafe fn line(block: *const u8, t: usize, j: usize) -> Bits {
    at(block.add(ROWS * j + 32 * t))
}

/// A packing: how a block of a row is read, and how the lines of a block of `ROWS` rows are, whose places `Lines` has.
trait Narrow: Lines {
    /// (2 s + 1) times this is what a scale of s makes of a block's half float, for levels as `grid` has them.
    const BY: f32;
    /// The scale's bits.
    const SCALE: i32 = 15;
    /// A code has more than eight bits.
    const MORE: bool = true;
    /// A sign says that IQ1's delta is taken off, and not that a weight is below 0.
    const DELTA: bool = false;
    /// The entries, `COLUMNS` bytes each.
    fn grid() -> *const u8;

    /// The codes of the block at `b` with all their bits, where they have more than eight.
    unsafe fn codes_of(_: *const u8, _: &mut Codes) {}
    /// Bit i of lane u is the sign of weight i of unit u.
    unsafe fn signs_of(b: *const u8) -> Bits;
    /// The scales of the units' weights 0 to 15 and of the others.
    unsafe fn scales_of(b: *const u8) -> [Bits; 2];
    #[inline(always)]
    unsafe fn half_of(b: *const u8) -> u16 {
        b.cast::<u16>().read_unaligned()
    }

    /// A code's bits above its eight, in a byte a row. `u` is a unit, `c` a code of it, `e` eight columns, `h` 16 of them.
    #[inline(always)]
    unsafe fn more_of(_: *const u8, _: usize, _: usize, _: usize) -> Bits {
        _mm256_setzero_si256()
    }
    unsafe fn line_signs(block: *const u8, t: usize, u: usize, e: usize) -> Bits;
    /// The scale in the lowest bits of a row's byte.
    unsafe fn line_scale(block: *const u8, t: usize, u: usize, h: usize) -> Bits;
    /// Where the rows' half floats have their lower bytes and their upper ones.
    #[inline(always)]
    unsafe fn halves_of(block: *const u8, _: &mut [Lined<[u8; ROWS]>; 2]) -> [*const u8; 2] {
        [block, block.add(ROWS)]
    }
}

/// 2^-24, for a magnitude at the top of a lane is a whole number 2^24 times as large.
const LOW: f32 = 1.0 / (1u32 << 24) as f32;

/// For the words of a few units that have eight codes each, or four: byte u where the codes of unit u are, from unit `first` on.
const fn own_byte(first: usize, codes: usize) -> Lined<[u8; 32]> {
    bytes!(|i| if i % 2 == 0 { first + i / 2 / codes } else { ZERO })
}
/// What brings bit `bits` c of a unit's byte to bit 8 of code c.
const fn to_the_ninth(codes: usize, bits: usize) -> Lined<[u16; 16]> {
    words!(|i| 256 >> (bits * (i % codes)))
}

impl Narrow for S3 {
    const BY: f32 = LOW;
    #[inline(always)]
    fn grid() -> *const u8 {
        IQ3S_GRID.as_ptr().cast()
    }
    #[inline(always)]
    unsafe fn codes_of(b: *const u8, to: &mut Codes) {
        static UNIT: [Lined<[u8; 32]>; 4] = [own_byte(0, 8), own_byte(2, 8), own_byte(4, 8), own_byte(6, 8)];
        static NINTH: Lined<[u16; 16]> = to_the_ninth(8, 1);
        let own = eight_twice(b.add(66));
        for k in 0..4 {
            put(to, k, b.add(2 + 16 * k), _mm256_mullo_epi16(_mm256_shuffle_epi8(own, load(&UNIT[k])), load(&NINTH)), 0x100);
        }
    }
    #[inline(always)]
    unsafe fn signs_of(b: *const u8) -> Bits {
        at(b.add(74))
    }
    #[inline(always)]
    unsafe fn scales_of(b: *const u8) -> [Bits; 2] {
        [_mm256_srlv_epi32(_mm256_set1_epi32(b.add(106).cast::<i32>().read_unaligned()), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)); 2]
    }
    #[inline(always)]
    unsafe fn more_of(block: *const u8, t: usize, u: usize, c: usize) -> Bits {
        only(past(line(block, t, 66 + u), c), 1)
    }
    #[inline(always)]
    unsafe fn line_signs(block: *const u8, t: usize, u: usize, e: usize) -> Bits {
        line(block, t, 74 + 4 * u + e)
    }
    #[inline(always)]
    unsafe fn line_scale(block: *const u8, t: usize, u: usize, _: usize) -> Bits {
        past(line(block, t, 106 + u / 2), 4 * (u % 2))
    }
}

/// Index e of the four of seven bits in the four lines from `first` on.
#[inline(always)]
unsafe fn seven_of(block: *const u8, t: usize, first: usize, e: usize) -> Bits {
    let own = line(block, t, first + e);
    if e == 0 {
        return with_eighth(only(own, 127));
    }
    let low = (1u8 << e) - 1;
    with_eighth(_mm256_or_si256(only(past(line(block, t, first + e - 1), 8 - e), low), only(up(own, e), 127 & !low)))
}

impl Narrow for Xxs3 {
    const BY: f32 = 0.25 * LOW;
    const MORE: bool = false;
    #[inline(always)]
    fn grid() -> *const u8 {
        IQ3XXS_GRID.as_ptr().cast()
    }
    #[inline(always)]
    unsafe fn signs_of(b: *const u8) -> Bits {
        of_sevens(at(b.add(66)))
    }
    #[inline(always)]
    unsafe fn scales_of(b: *const u8) -> [Bits; 2] {
        [_mm256_srli_epi32::<28>(at(b.add(66))); 2]
    }
    #[inline(always)]
    unsafe fn line_signs(block: *const u8, t: usize, u: usize, e: usize) -> Bits {
        seven_of(block, t, 66 + 4 * u, e)
    }
    #[inline(always)]
    unsafe fn line_scale(block: *const u8, t: usize, u: usize, _: usize) -> Bits {
        past(line(block, t, 69 + 4 * u), 4)
    }
}

/// Eight bytes of two scales each.
#[inline(always)]
unsafe fn two_scales(p: *const u8) -> [Bits; 2] {
    let both = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()));
    [both, _mm256_srli_epi32::<4>(both)]
}

impl Narrow for S2 {
    const BY: f32 = 0.125 * LOW;
    #[inline(always)]
    fn grid() -> *const u8 {
        IQ2S_GRID.as_ptr().cast()
    }
    #[inline(always)]
    unsafe fn codes_of(b: *const u8, to: &mut Codes) {
        static UNIT: [Lined<[u8; 32]>; 2] = [own_byte(0, 4), own_byte(4, 4)];
        static NINTH: Lined<[u16; 16]> = to_the_ninth(4, 2);
        let own = eight_twice(b.add(66));
        for k in 0..2 {
            put(to, k, b.add(2 + 16 * k), _mm256_mullo_epi16(_mm256_shuffle_epi8(own, load(&UNIT[k])), load(&NINTH)), 0x300);
        }
    }
    #[inline(always)]
    unsafe fn signs_of(b: *const u8) -> Bits {
        at(b.add(34))
    }
    #[inline(always)]
    unsafe fn scales_of(b: *const u8) -> [Bits; 2] {
        two_scales(b.add(74))
    }
    #[inline(always)]
    unsafe fn more_of(block: *const u8, t: usize, u: usize, c: usize) -> Bits {
        only(past(line(block, t, 66 + u), 2 * c), 3)
    }
    #[inline(always)]
    unsafe fn line_signs(block: *const u8, t: usize, u: usize, e: usize) -> Bits {
        line(block, t, 34 + 4 * u + e)
    }
    #[inline(always)]
    unsafe fn line_scale(block: *const u8, t: usize, u: usize, h: usize) -> Bits {
        past(line(block, t, 74 + u), 4 * h)
    }
}

impl Narrow for Xs2 {
    const BY: f32 = 0.125 * LOW;
    #[inline(always)]
    fn grid() -> *const u8 {
        IQ2XS_GRID.as_ptr().cast()
    }
    #[inline(always)]
    unsafe fn codes_of(b: *const u8, to: &mut Codes) {
        for k in 0..2 {
            _mm256_store_si256(to.0.as_mut_ptr().add(16 * k).cast(), _mm256_and_si256(at(b.add(2 + 32 * k)), _mm256_set1_epi16(511)));
        }
    }
    #[inline(always)]
    unsafe fn signs_of(b: *const u8) -> Bits {
        let sevens = _mm256_packus_epi16(_mm256_srli_epi16::<9>(at(b.add(2))), _mm256_srli_epi16::<9>(at(b.add(34))));
        with_eighth(_mm256_permute4x64_epi64::<0xD8>(sevens))
    }
    #[inline(always)]
    unsafe fn scales_of(b: *const u8) -> [Bits; 2] {
        two_scales(b.add(66))
    }
    #[inline(always)]
    unsafe fn more_of(block: *const u8, t: usize, u: usize, c: usize) -> Bits {
        only(line(block, t, 3 + 8 * u + 2 * c), 1)
    }
    #[inline(always)]
    unsafe fn line_signs(block: *const u8, t: usize, u: usize, e: usize) -> Bits {
        with_eighth(only(past(line(block, t, 3 + 8 * u + 2 * e), 1), 127))
    }
    #[inline(always)]
    unsafe fn line_scale(block: *const u8, t: usize, u: usize, h: usize) -> Bits {
        past(line(block, t, 66 + u), 4 * h)
    }
}

impl Narrow for Xxs2 {
    const BY: f32 = 0.125 * LOW;
    const MORE: bool = false;
    #[inline(always)]
    fn grid() -> *const u8 {
        IQ2XXS_GRID.as_ptr().cast()
    }
    #[inline(always)]
    unsafe fn signs_of(b: *const u8) -> Bits {
        of_sevens(every_other::<0xDD>(at(b.add(2)), at(b.add(34))))
    }
    #[inline(always)]
    unsafe fn scales_of(b: *const u8) -> [Bits; 2] {
        [_mm256_srli_epi32::<28>(every_other::<0xDD>(at(b.add(2)), at(b.add(34)))); 2]
    }
    #[inline(always)]
    unsafe fn line_signs(block: *const u8, t: usize, u: usize, e: usize) -> Bits {
        seven_of(block, t, 6 + 8 * u, e)
    }
    #[inline(always)]
    unsafe fn line_scale(block: *const u8, t: usize, u: usize, _: usize) -> Bits {
        past(line(block, t, 9 + 8 * u), 4)
    }
}

/// For the words of four codes a unit, from unit `first` on: the unit's own word of 16 bits, and for the last code its upper byte.
const fn own_word(first: usize) -> Lined<[u8; 32]> {
    bytes!(|i| {
        let (own, code) = (2 * (first + i / 8), i / 2 % 4);
        if code < 3 { own + i % 2 } else if i % 2 == 0 { own + 1 } else { ZERO }
    })
}
static OWN_WORD: [Lined<[u8; 32]>; 2] = [own_word(0), own_word(4)];

/// IQ1's codes: bits 8 to 10 are three of the unit's word, which `by` brings there.
#[inline(always)]
unsafe fn codes_of_1(codes: *const u8, own: *const u8, by: &Lined<[u16; 16]>, to: &mut Codes) {
    let own = sixteen_twice(own);
    for k in 0..2 {
        put(to, k, codes.add(16 * k), _mm256_mullo_epi16(_mm256_shuffle_epi8(own, load(&OWN_WORD[k])), load(by)), 0x700);
    }
}
#[inline(always)]
unsafe fn words_of_1(own: *const u8) -> Bits {
    _mm256_cvtepu16_epi32(_mm_loadu_si128(own.cast()))
}
/// All bits of the bytes that have this one.
#[inline(always)]
unsafe fn whole(v: Bits, bit: Bits) -> Bits {
    _mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit)
}

impl Narrow for S1 {
    const BY: f32 = 0.125 * LOW;
    const SCALE: i32 = 7;
    const DELTA: bool = true;
    #[inline(always)]
    fn grid() -> *const u8 {
        GRID_1.0.as_ptr().cast()
    }
    #[inline(always)]
    unsafe fn codes_of(b: *const u8, to: &mut Codes) {
        static BY: Lined<[u16; 16]> = words!(|i| [256, 32, 4, 128][i % 4]);
        codes_of_1(b.add(2), b.add(34), &BY, to);
    }
    #[inline(always)]
    unsafe fn signs_of(b: *const u8) -> Bits {
        _mm256_srai_epi32::<31>(_mm256_slli_epi32::<16>(words_of_1(b.add(34))))
    }
    #[inline(always)]
    unsafe fn scales_of(b: *const u8) -> [Bits; 2] {
        [_mm256_srli_epi32::<12>(words_of_1(b.add(34))); 2]
    }
    #[inline(always)]
    unsafe fn more_of(block: *const u8, t: usize, u: usize, c: usize) -> Bits {
        let own = |k: usize| line(block, t, 34 + 2 * u + k);
        match c {
            0 => only(own(0), 7),
            1 => only(past(own(0), 3), 7),
            2 => _mm256_or_si256(only(past(own(0), 6), 3), only(up(own(1), 2), 4)),
            _ => only(past(own(1), 1), 7),
        }
    }
    #[inline(always)]
    unsafe fn line_signs(block: *const u8, t: usize, u: usize, _: usize) -> Bits {
        whole(line(block, t, 35 + 2 * u), _mm256_set1_epi8(0x80u8 as i8))
    }
    #[inline(always)]
    unsafe fn line_scale(block: *const u8, t: usize, u: usize, _: usize) -> Bits {
        past(line(block, t, 35 + 2 * u), 4)
    }
}

impl Narrow for M1 {
    const BY: f32 = 0.125 * LOW;
    const SCALE: i32 = 7;
    const DELTA: bool = true;
    #[inline(always)]
    fn grid() -> *const u8 {
        GRID_1.0.as_ptr().cast()
    }
    #[inline(always)]
    unsafe fn codes_of(b: *const u8, to: &mut Codes) {
        static BY: Lined<[u16; 16]> = words!(|i| [256, 16, 1, 16][i % 4]);
        codes_of_1(b, b.add(32), &BY, to);
    }
    #[inline(always)]
    unsafe fn signs_of(b: *const u8) -> Bits {
        static HALF: Lined<[u8; 32]> = bytes!(|i| i % 16 / 4 * 4 + i % 4 / 2);
        whole(_mm256_shuffle_epi8(words_of_1(b.add(32)), load(&HALF)), _mm256_set1_epi32(0x8008_8008u32 as i32))
    }
    #[inline(always)]
    unsafe fn scales_of(b: *const u8) -> [Bits; 2] {
        static OF_TWO: Lined<[u8; 32]> = bytes!(|i| if i % 4 < 2 { i / 8 * 2 + i % 4 } else { ZERO });
        let first = _mm256_srlv_epi32(_mm256_shuffle_epi8(eight_twice(b.add(48)), load(&OF_TWO)), _mm256_setr_epi32(0, 6, 0, 6, 0, 6, 0, 6));
        [first, _mm256_srli_epi32::<3>(first)]
    }
    /// The four words' upper bits.
    #[inline(always)]
    unsafe fn half_of(b: *const u8) -> u16 {
        let w = b.add(48).cast::<u64>().read_unaligned();
        (w >> 12 & 0xf | w >> 24 & 0xf0 | w >> 36 & 0xf00 | w >> 48 & 0xf000) as u16
    }
    #[inline(always)]
    unsafe fn more_of(block: *const u8, t: usize, u: usize, c: usize) -> Bits {
        only(past(line(block, t, 32 + 2 * u + c / 2), 4 * (c % 2)), 7)
    }
    #[inline(always)]
    unsafe fn line_signs(block: *const u8, t: usize, u: usize, e: usize) -> Bits {
        whole(line(block, t, 32 + 2 * u + e / 2), _mm256_set1_epi8([0x08, 0x80u8 as i8][e % 2]))
    }
    /// Three bits from bit 6 (u % 2) + 3 h on of the word of 16 that two units share.
    #[inline(always)]
    unsafe fn line_scale(block: *const u8, t: usize, u: usize, h: usize) -> Bits {
        let (low, high) = (line(block, t, 48 + u / 2 * 2), line(block, t, 49 + u / 2 * 2));
        match 2 * (u % 2) + h {
            0 => low,
            1 => past(low, 3),
            2 => _mm256_or_si256(only(past(low, 6), 3), only(up(high, 2), 4)),
            _ => past(high, 1),
        }
    }
    #[inline(always)]
    unsafe fn halves_of(block: *const u8, room: &mut [Lined<[u8; ROWS]>; 2]) -> [*const u8; 2] {
        for t in 0..2 {
            for h in 0..2 {
                let both = _mm256_or_si256(only(past(line(block, t, 49 + 4 * h), 4), 15), only(line(block, t, 51 + 4 * h), 0xf0));
                _mm256_store_si256(room[h].0.as_mut_ptr().add(32 * t).cast(), both);
            }
        }
        [room[0].0.as_ptr(), room[1].0.as_ptr()]
    }
}

/// The entries of eight codes, `code` saying each: the lanes' first four weights and, where an entry has eight, the last four.
#[inline(always)]
unsafe fn look<P: Narrow>(code: impl Fn(usize) -> usize) -> [Bits; 2] {
    if P::COLUMNS == 4 {
        let entry = |l: usize| P::grid().add(4 * code(l)).cast::<i32>().read_unaligned();
        let four = |l: usize| {
            let v = _mm_insert_epi32::<1>(_mm_cvtsi32_si128(entry(l)), entry(l + 1));
            _mm_insert_epi32::<3>(_mm_insert_epi32::<2>(v, entry(l + 2)), entry(l + 3))
        };
        return [_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(four(0)), four(4)); 2];
    }
    let two = |l: usize| {
        let entry = |l: usize| P::grid().add(8 * code(l)).cast::<f64>();
        _mm_castpd_ps(_mm_loadh_pd(_mm_load_sd(entry(l)), entry(l + 1)))
    };
    // Lanes 0 and 1 beside 4 and 5, for a shuffle works in the halves of a vector.
    let (a, b) = (_mm256_insertf128_ps::<1>(_mm256_castps128_ps256(two(0)), two(4)), _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(two(2)), two(6)));
    [_mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b)), _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(a, b))]
}

/// Magnitudes with their signs, which `signs` has at the bits `bit` of the same bytes.
#[inline(always)]
unsafe fn signed<P: Narrow>(w: Bits, signs: Bits, bit: Bits) -> Bits {
    let minus = whole(signs, bit);
    if P::DELTA { _mm256_sub_epi8(w, _mm256_and_si256(minus, _mm256_set1_epi8(2))) } else { _mm256_sub_epi8(_mm256_xor_si256(w, minus), minus) }
}

/// The factors by the scales in the lowest bits of the lanes and the half floats times `BY`.
#[inline(always)]
unsafe fn factors<P: Narrow>(scale: Bits, d: Floats) -> Floats {
    let scale = _mm256_and_si256(scale, _mm256_set1_epi32(P::SCALE));
    _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_add_epi32(scale, scale), _mm256_set1_epi32(1))))
}

/// Weight j of the four in each lane, without its factor.
#[inline(always)]
unsafe fn weight(four: Bits, j: usize) -> Floats {
    _mm256_cvtepi32_ps(_mm256_shuffle_epi8(four, load(TOP.get_unchecked(j))))
}

/// `$body` for `$i` = 0 to 3, or 0 to 7, written out.
macro_rules! four_times {
    ($i:ident => $body:block) => { four_times!(@ $i $body 0 1 2 3) };
    (@ $i:ident $body:block $($n:literal)*) => { $( { let $i: usize = $n; $body } )* };
}
macro_rules! eight_times {
    ($i:ident => $body:block) => { four_times!(@ $i $body 0 1 2 3 4 5 6 7) };
}

/// The blocks at `p`, side by side in one row from an even one on, times G turned inputs from the first block's elements on, into the sums of
/// those blocks' units.
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn step<P: Narrow, const S: usize, const G: usize>(p: [*const u8; S], codes: *const Codes, xs: &[*const f32; G], sums: &mut [[Floats; G]; S]) {
    let (mut signs, mut factor) = ([_mm256_setzero_si256(); S], [[_mm256_setzero_ps(); 2]; S]);
    for s in 0..S {
        signs[s] = P::signs_of(p[s]);
        let d = _mm256_mul_ps(_mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(P::half_of(p[s]) as i32))), _mm256_set1_ps(P::BY));
        let scales = P::scales_of(p[s]);
        factor[s][0] = factors::<P>(scales[0], d);
        if P::FACTORS == 2 {
            factor[s][1] = factors::<P>(scales[1], d);
        }
    }
    let mut looked = [[_mm256_setzero_si256(); 2]; S];
    // Weights 4 k to 4 k + 3 of each unit. The blocks take turns, for a sum is a chain of operations that wait for one another.
    eight_times!(k => {
        let mut four = [_mm256_setzero_si256(); S];
        for s in 0..S {
            if P::COLUMNS == 4 || k % 2 == 0 {
                let c = 4 * k / P::COLUMNS;
                looked[s] = look::<P>(|u| if P::MORE { (*codes.add(s)).0[32 / P::COLUMNS * u + c] as usize } else { *p[s].add(P::codes(u, c)) as usize });
            }
            four[s] = signed::<P>(looked[s][k % 2], _mm256_shuffle_epi8(signs[s], load(&BYTE[k / 2])), load(&BIT[k % 2]));
        }
        four_times!(j => {
            for s in 0..S {
                let w = _mm256_mul_ps(weight(four[s], j), factor[s][k / 4 * (P::FACTORS - 1)]);
                for g in 0..G {
                    sums[s][g] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xs[g].add(s / 2 * 512 + s % 2 * 8 + 16 * (4 * k + j))), sums[s][g]);
                }
            }
        });
    });
}

/// `nemo_kernels::halve` of 32 sums.
#[inline(always)]
unsafe fn halve(s: [Floats; 4]) -> f32 {
    let s = _mm256_add_ps(_mm256_add_ps(s[0], s[2]), _mm256_add_ps(s[1], s[3]));
    let s = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)))
}

/// How far ahead of what is computed RAM is asked, in bytes.
const AHEAD: usize = 1024;
/// Rows whose codes are made together, before the first of them is computed. A load that takes a part of what was just stored by a whole vector
/// waits until the store is through: with the codes of each row made just before it a product took half as long again.
const TOGETHER: usize = 8;

/// The rows `rows` times G turned vectors.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dense<P: Narrow, const G: usize>(m: &Matrix, rows: Range<usize>, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    let blocks = m.cols / 256;
    // Written before they are read, and used where a packing's codes have more than eight bits alone.
    let mut codes = Vec::<Codes>::with_capacity(TOGETHER * blocks);
    for r in rows.clone() {
        let (row, k) = (m.codes.as_ptr().add(r * blocks * P::BYTES), (r - rows.start) % TOGETHER);
        if P::MORE && k == 0 {
            for b in 0..blocks * TOGETHER.min(rows.end - r) {
                P::codes_of(row.add(b * P::BYTES), &mut *codes.as_mut_ptr().add(b));
            }
        }
        let mut sums = [[_mm256_setzero_ps(); G]; 4];
        let mut b = 0;
        while b < blocks {
            macro_rules! some {
                ($s:literal) => {{
                    let p: [*const u8; $s] = std::array::from_fn(|s| row.add((b + s) * P::BYTES));
                    for line in (0..$s * P::BYTES).step_by(64) {
                        _mm_prefetch::<_MM_HINT_T0>(p[0].wrapping_add(AHEAD + line).cast());
                    }
                    let x: [*const f32; G] = std::array::from_fn(|g| xs[g].as_ptr().add(b / 2 * 512 + b % 2 * 8));
                    let mut some: [[Floats; G]; $s] = std::array::from_fn(|s| sums[(b + s) % 4]);
                    step::<P, $s, G>(p, codes.as_ptr().add(k * blocks + b), &x, &mut some);
                    for s in 0..$s {
                        sums[(b + s) % 4] = some[s];
                    }
                    b += $s;
                }};
            }
            // So many that their sums, chains of operations that wait for one another, keep a processor at work and stay in its registers.
            match blocks - b {
                4.. if G < 4 => some!(4),
                3 if G < 4 => some!(3),
                2.. if G < 8 => some!(2),
                _ => some!(1),
            }
        }
        for g in 0..G {
            ys[g][r - rows.start] = halve([sums[0][g], sums[1][g], sums[2][g], sums[3][g]]);
        }
    }
}

/// `$f::<packing, ..>($args)` for a packing.
macro_rules! by_packing {
    ($kq:expr, $f:ident [$($c:expr),*] ($($args:expr),*)) => {
        match $kq {
            Kq::Iq3s => $f::<S3, $($c),*>($($args),*),
            Kq::Iq3xxs => $f::<Xxs3, $($c),*>($($args),*),
            Kq::Iq2s => $f::<S2, $($c),*>($($args),*),
            Kq::Iq2xs => $f::<Xs2, $($c),*>($($args),*),
            Kq::Iq2xxs => $f::<Xxs2, $($c),*>($($args),*),
            Kq::Iq1m => $f::<M1, $($c),*>($($args),*),
            Kq::Iq1s => $f::<S1, $($c),*>($($args),*),
            other => panic!("{} is not computed here", other.name()),
        }
    };
}

/// ys[v] = the rows `rows` of the matrix, one that `takes` names, as a file has it, times xs[v], each `wide::turn`ed.
///
/// # Safety
/// The processor has AVX2, FMA and F16C.
pub unsafe fn product(m: &Matrix, rows: Range<usize>, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    let Kind::Kq(kq) = m.kind else { panic!("{:?} is not computed here", m.kind) };
    assert!(m.apart.is_none() && m.cols % 256 == 0 && rows.start <= rows.end && rows.end <= m.rows && rows.end * kq.row_bytes(m.cols) <= m.codes.len());
    assert!(xs.len() == ys.len() && ys.iter().all(|y| y.len() == rows.len()) && xs.iter().all(|x| x.len() == turned(m.cols)));
    let mut done = 0;
    while done < xs.len() {
        let (xs, ys, rows) = (&xs[done..], &mut ys[done..], rows.clone());
        done += match xs.len() {
            8.. => { by_packing!(kq, dense[8](m, rows, xs, ys)); 8 }
            4..8 => { by_packing!(kq, dense[4](m, rows, xs, ys)); 4 }
            2..4 => { by_packing!(kq, dense[2](m, rows, xs, ys)); 2 }
            _ => { by_packing!(kq, dense[1](m, rows, xs, ys)); 1 }
        };
    }
}

/// Which elements of `x` are not 0, as `columns::look` says it.
#[target_feature(enable = "avx2")]
pub fn look_at(x: &[f32], out: &mut [u32]) {
    assert!(x.len() % 32 == 0 && out.len() > x.len() / 32);
    let [least, most] = super::wide::SIZES.map(|s| s as i32);
    let mut strange = 0;
    for (x, out) in x.chunks_exact(32).zip(out.iter_mut()) {
        *out = 0;
        for k in 0..4 {
            // Safety: eight of the 32.
            let size = _mm256_and_si256(unsafe { _mm256_loadu_si256(x.as_ptr().add(8 * k).cast()) }, _mm256_set1_epi32(0x7fff_ffff));
            let not = _mm256_cmpeq_epi32(size, _mm256_setzero_si256());
            let bad = _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(least), size), _mm256_cmpgt_epi32(size, _mm256_set1_epi32(most)));
            *out |= (!_mm256_movemask_ps(_mm256_castsi256_ps(not)) as u32 & 255) << (8 * k);
            strange |= _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_andnot_si256(not, bad)));
        }
    }
    out[x.len() / 32] = (strange == 0) as u32;
}

/// The first eight vectors' bytes between the last eight's.
#[inline(always)]
unsafe fn woven(v: [__m128i; 16]) -> [__m128i; 16] {
    let mut out = [_mm_setzero_si128(); 16];
    for i in 0..8 {
        out[2 * i] = _mm_unpacklo_epi8(v[i], v[i + 8]);
        out[2 * i + 1] = _mm_unpackhi_epi8(v[i], v[i + 8]);
    }
    out
}

/// The 16 bytes at 16 places, `step` apart, turned: vector j has byte j of each.
#[inline(always)]
pub(super) unsafe fn transposed(from: *const u8, step: usize) -> [__m128i; 16] {
    let mut v = [_mm_setzero_si128(); 16];
    for i in 0..16 {
        v[i] = _mm_loadu_si128(from.add(i * step).cast());
    }
    woven(woven(woven(woven(v))))
}

/// `rows` rows of `row` bytes at `from`, byte j of every row side by side at `out`: 16 times 16 bytes at a time.
///
/// # Safety
/// The bytes are there, on both sides.
#[target_feature(enable = "avx2")]
pub unsafe fn across(from: *const u8, rows: usize, row: usize, out: *mut u8) {
    let (whole_rows, whole) = (rows / 16 * 16, row / 16 * 16);
    for j in (0..whole).step_by(16) {
        for r in (0..whole_rows).step_by(16) {
            let p = from.add(r * row + j);
            (0..16).for_each(|i| _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(i * row + 192).cast()));
            let v = transposed(p, row);
            for i in 0..16 {
                _mm_storeu_si128(out.add((j + i) * rows + r).cast(), v[i]);
            }
        }
        (whole_rows..rows).for_each(|r| (j..j + 16).for_each(|j| *out.add(j * rows + r) = *from.add(r * row + j)));
    }
    (whole..row).for_each(|j| (0..rows).for_each(|r| *out.add(j * rows + r) = *from.add(r * row + j)));
}

/// The most inputs of a walk.
const MOST: usize = 8;
/// Inputs from which on every weight is made once for all.
const MANY: usize = 6;
/// Vectors of eight lanes that `ROWS` rows are.
const K: usize = ROWS / 8;

/// ys[v] = `ROWS` rows, by columns, times xs[v]; seen[v] is what `look_at` says of xs[v].
///
/// # Safety
/// The processor has AVX2, FMA and F16C, and the sizes are those that `super::lines::product` asks for.
pub unsafe fn lines(kq: Kq, turned: &[u8], xs: &[&[f32]], seen: &[&[u32]], ys: &mut [&mut [f32]]) {
    let blocks = turned.len() / (ROWS * kq.block_bytes());
    for v in (0..xs.len()).step_by(MOST) {
        let some = v..(v + MOST).min(xs.len());
        let (xs, seen, ys) = (&xs[some.clone()], &seen[some.clone()], &mut ys[some]);
        if !(seen.iter().all(|s| s[8 * blocks] == 1) && by_packing!(kq, walk[true](turned.as_ptr(), blocks, xs, seen, ys))) {
            by_packing!(kq, walk[false](turned.as_ptr(), blocks, xs, seen, ys));
        }
    }
}

/// Asks RAM for what the inputs need of a block of `ROWS` rows.
#[inline(always)]
unsafe fn ask<P: Narrow>(block: *const u8, b: usize, seen: &[&[u32]]) {
    let ask = |j: usize| _mm_prefetch::<_MM_HINT_T0>(block.add(ROWS * j).cast());
    for (first, lines) in P::OWN {
        (*first..first + lines).for_each(ask);
    }
    for u in 0..8 {
        let any = seen.iter().fold(0, |any, s| any | *s.get_unchecked(8 * b + u));
        for e in 0..4 {
            let eight = any >> (8 * e) & 255;
            if eight != 0 {
                P::signs_at(u, e).for_each(ask);
                (0..8 / P::COLUMNS).filter(|c| P::COLUMNS == 8 || eight >> (4 * c) & 15 != 0).for_each(|c| ask(P::codes(u, 8 / P::COLUMNS * e + c)));
            }
        }
    }
}

/// Code c of unit u of `ROWS` rows with all its bits.
#[inline(always)]
unsafe fn codes_down<P: Narrow>(block: *const u8, u: usize, c: usize, room: &mut Codes) {
    let room = room.0.as_mut_ptr();
    for t in 0..2 {
        let (low, more) = (line(block, t, P::codes(u, c)), P::more_of(block, t, u, c));
        _mm256_store_si256(room.add(32 * t).cast(), _mm256_unpacklo_epi8(low, more));
        _mm256_store_si256(room.add(32 * t + 16).cast(), _mm256_unpackhi_epi8(low, more));
    }
}

/// Its entries, for eight rows a vector.
#[inline(always)]
unsafe fn look_down<P: Narrow>(block: *const u8, u: usize, c: usize, room: &Codes, mut to: impl FnMut(usize, [Bits; 2])) {
    let codes = block.add(ROWS * P::codes(u, c));
    if !P::MORE {
        eight_times!(k => { to(k, look::<P>(|l| *codes.add(8 * k + l) as usize)); });
        return;
    }
    // As the unpacking left them, the rows from 8 on stand behind those from 16 on.
    eight_times!(k => { let from = room.0.as_ptr().add(k / 4 * 32 + k % 2 * 16 + k % 4 / 2 * 8); to(k, look::<P>(|l| *from.add(l) as usize)); });
}

/// `lines` for at most `MOST` inputs; `SKIP`: without the columns whose input is 0. False: a block's half float is no number, so that they may
/// not be left out, and `ys` is as it was.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn walk<P: Narrow, const SKIP: bool>(turned: *const u8, blocks: usize, xs: &[&[f32]], seen: &[&[u32]], ys: &mut [&mut [f32]]) -> bool {
    let zero = _mm256_setzero_ps();
    // None of these is zeroed: each is written before it is read.
    let mut sums = MaybeUninit::<[[[Floats; K]; 32]; MOST]>::uninit();
    let sums = &mut *sums.as_mut_ptr();
    let mut fours = MaybeUninit::<[[Bits; K]; 8]>::uninit(); // [four columns]
    let fours = &mut *fours.as_mut_ptr();
    let mut weights = MaybeUninit::<[[Floats; K]; 32]>::uninit();
    let weights = &mut *weights.as_mut_ptr();
    let mut room = MaybeUninit::<([[Codes; 8]; 8], [Lined<[u8; ROWS]>; 2])>::uninit(); // [unit][code]
    let (codes, halves) = &mut *room.as_mut_ptr();
    let (mut d, mut factor) = ([zero; K], [[zero; K]; 2]);
    if blocks < 4 {
        sums[..xs.len()].iter_mut().for_each(|s| s[8 * blocks..].fill([zero; K]));
    }
    let mut strange = _mm256_setzero_si256();
    for b in 0..blocks {
        let block = turned.add(b * ROWS * P::BYTES);
        if b + 1 < blocks {
            ask::<P>(block.add(ROWS * P::BYTES), b + 1, seen);
        }
        let [low, high] = P::halves_of(block, halves);
        for k in 0..K {
            let eight = _mm_unpacklo_epi8(_mm_loadl_epi64(low.add(8 * k).cast()), _mm_loadl_epi64(high.add(8 * k).cast()));
            let (v, none) = (_mm256_cvtph_ps(eight), _mm256_set1_epi32(0x7f80_0000));
            strange = _mm256_or_si256(strange, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), none), none));
            d[k] = _mm256_mul_ps(v, _mm256_set1_ps(P::BY));
        }
        let mut needed = [!0; 8];
        if SKIP {
            (0..8).for_each(|u| needed[u] = seen.iter().fold(0, |any, s| any | *s.get_unchecked(8 * b + u)));
        }
        if P::MORE {
            // Of the whole block, for a load of what was just stored waits.
            for u in 0..8 {
                let of_code = |c: usize| needed[u] >> (P::COLUMNS * c) & ((1u32 << P::COLUMNS) - 1);
                (0..32 / P::COLUMNS).filter(|&c| of_code(c) != 0).for_each(|c| codes_down::<P>(block, u, c, &mut codes[u][c]));
            }
        }
        for u in 0..8 {
            let (at, sum, any) = (8 * b + u, (8 * b + u) % 32, needed[u]);
            let of = |v: usize| if SKIP { *seen.get_unchecked(v).get_unchecked(at) } else { !0 };
            if b < 4 {
                sums[..xs.len()].iter_mut().for_each(|s| s[sum] = [zero; K]);
            }
            if any == 0 {
                continue;
            }
            for h in 0..P::FACTORS {
                for t in 0..2 {
                    let scales = P::line_scale(block, t, u, h);
                    let (low, high) = (_mm256_castsi256_si128(scales), _mm256_extracti128_si256::<1>(scales));
                    factor[h][4 * t] = factors::<P>(_mm256_cvtepu8_epi32(low), d[4 * t]);
                    factor[h][4 * t + 1] = factors::<P>(_mm256_cvtepu8_epi32(_mm_unpackhi_epi64(low, low)), d[4 * t + 1]);
                    factor[h][4 * t + 2] = factors::<P>(_mm256_cvtepu8_epi32(high), d[4 * t + 2]);
                    factor[h][4 * t + 3] = factors::<P>(_mm256_cvtepu8_epi32(_mm_unpackhi_epi64(high, high)), d[4 * t + 3]);
                }
            }
            four_times!(e => {
                if any >> (8 * e) & 255 != 0 {
                    // 16 rows' in both halves of a vector.
                    let [a, b] = [P::line_signs(block, 0, u, e), P::line_signs(block, 1, u, e)];
                    let signs = [_mm256_permute4x64_epi64::<0x44>(a), _mm256_permute4x64_epi64::<0xEE>(a), _mm256_permute4x64_epi64::<0x44>(b), _mm256_permute4x64_epi64::<0xEE>(b)];
                    let sign = |w: Bits, k: usize, h: usize| signed::<P>(w, _mm256_shuffle_epi8(signs[k / 2], load(&ROW[k % 2])), load(&BIT[h]));
                    if P::COLUMNS == 8 {
                        look_down::<P>(block, u, e, &codes[u][e], |k, two| (fours[2 * e][k], fours[2 * e + 1][k]) = (sign(two[0], k, 0), sign(two[1], k, 1)));
                    } else {
                        for h in 0..2 {
                            if any >> (8 * e + 4 * h) & 15 != 0 {
                                look_down::<P>(block, u, 2 * e + h, &codes[u][2 * e + h], |k, two| fours[2 * e + h][k] = sign(two[0], k, h));
                            }
                        }
                    }
                }
            });
            macro_rules! made {
                ($i:expr, $k:expr) => {
                    _mm256_mul_ps(weight(fours.get_unchecked($i / 4)[$k], $i % 4), factor.get_unchecked($i / 16 * (P::FACTORS - 1))[$k])
                };
            }
            let once = xs.len() >= MANY;
            if once {
                let mut some = any;
                while some != 0 {
                    let i = some.trailing_zeros() as usize;
                    some &= some - 1;
                    eight_times!(k => { weights[i][k] = made!(i, k); });
                }
            }
            for v in 0..xs.len() {
                let (mut some, mut s) = (of(v), sums.get_unchecked(v)[sum]);
                let x = xs.get_unchecked(v).as_ptr().add(32 * at);
                while some != 0 {
                    let i = some.trailing_zeros() as usize;
                    some &= some - 1;
                    let x = _mm256_broadcast_ss(&*x.add(i));
                    if once {
                        eight_times!(k => { s[k] = _mm256_fmadd_ps(weights.get_unchecked(i)[k], x, s[k]); });
                    } else {
                        eight_times!(k => { s[k] = _mm256_fmadd_ps(made!(i, k), x, s[k]); });
                    }
                }
                sums.get_unchecked_mut(v)[sum] = s;
            }
        }
    }
    if SKIP && _mm256_testz_si256(strange, strange) == 0 {
        return false;
    }
    // `nemo_kernels::halve`, eight rows at a time.
    for (y, s) in ys.iter_mut().zip(sums) {
        for half in [16, 8, 4, 2, 1] {
            for i in 0..half {
                for k in 0..K {
                    s[i][k] = _mm256_add_ps(s[i][k], s[i + half][k]);
                }
            }
        }
        (0..K).for_each(|k| _mm256_storeu_ps(y.as_mut_ptr().add(8 * k), s[0][k]));
    }
    true
}
