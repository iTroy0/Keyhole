//! Order U by vectors: a lane is a unit of 32 weights, so the 32 sums are two vectors of 16 lanes, or four of 8, and step i
//! of a group of units multiplies weight i of each by element i of the same units' inputs. Nothing is added across lanes
//! until the sums are halved, so the operations are those of `plain`, each of them, and so are the bits.
//!
//! An input is turned once (`turn`): the elements i of 16 units stand side by side. A matrix is turned as it is read, four
//! bytes a unit at a time: that leaves four weights of MXFP4's low halves (or of Q8_0) in each lane of one vector, and a
//! shift brings each to where it is looked up.
//!
//! One vector and two take two rows at a time: a sum is a chain of fused multiply-adds, each waiting for the one before, and
//! several chains fill the wait. Up to eight vectors share a row's decoded weights. Several vectors go over the
//! columns a group of units at a time, `ROWS` rows long, so that what they need of the inputs and the sums stays in a
//! core's first cache.
//!
//! **MXFP4 in the units of its blocks.** A block's factor is a power of two, so a sum may be kept in units of it: then a
//! weight is its level alone, and what a factor costs is one product a sum where it changes from one group of units to the
//! next, not one a weight. A sum's 24 bits do not know what unit they are in, so the bits are the same as long as no number
//! on the way is too small or too great for one of the two: with exponents e from 61 to 126 (all that the file has) and
//! inputs that are 0 or from 2^-59 to 2^40 in size. For then every product and every sum is a whole multiple of
//! 2^(61 - 128 - 59 - 23) = 2^-149, the smallest number there is, so none is rounded for being small; in a block's units it
//! is 2^2 to 2^67 times that; and the greatest sum, of a row of 2^21 weights (2^16 a sum) of 12 x 2^(126 - 128) times 2^40 in
//! units of 2^-67, is below 2^125. `turn` looks at the inputs, the kernel at the exponents as it reads them, and a block of rows that has
//! another is computed again with each weight's own value (`Mxfp4<false>`).

use super::{Kind, Matrix, plain::LEVELS};
use std::arch::x86_64::*;
use std::ops::Range;

/// Elements of a turned vector that stand together: 32 of each of 16 units.
const GROUP: usize = 512;
/// Rows that several vectors take before they go on to the next units.
pub(super) const ROWS: usize = 16;
/// The most vectors that share a decoded weight.
const MOST: usize = 8;

/// The sizes of an input that a sum in the units of a block takes, 2^-59 and 2^40, as bits, and the exponents.
pub(super) const SIZES: [u32; 2] = [(127 - 59) << 23, (127 + 40) << 23];
pub(super) const EXPONENTS: [i32; 2] = [61, 126];

/// Numbers that a turned vector of `cols` elements takes: whole groups, and a line whose first number is 1 where every
/// element has a size of `SIZES` or is 0.
pub fn turned(cols: usize) -> usize {
    cols.next_multiple_of(GROUP) + 16
}

/// `x` turned: out[512 g + 16 i + l] is element i of unit 16 g + l, and -0 where there is no such unit: a weight of 0 times
/// -0 leaves every sum as it is, one that is -0 too (`units` lets such a unit stand beside the last ones).
#[target_feature(enable = "avx2,fma,f16c")]
pub fn turn(x: &[f32], out: &mut [f32]) {
    assert!(x.len() % 32 == 0 && out.len() == turned(x.len()));
    let (units, eights) = (x.len() / 32, x.len() / 256 * 8);
    let strange = x.iter().fold(0, |all, v| {
        let size = v.to_bits() & 0x7fff_ffff;
        all | (size != 0) as u32 & (size.wrapping_sub(SIZES[0]) > SIZES[1] - SIZES[0]) as u32
    });
    out[units / 16 * GROUP..].fill(-0.0);
    out[turned(x.len()) - 16] = (strange == 0) as u32 as f32;
    for u in (0..eights).step_by(8) {
        for quarter in 0..8 {
            // Safety: units u to u + 7 are in `x`, and their places in `out`, which holds whole groups.
            unsafe {
                let four = four8(x.as_ptr().add(32 * u + 4 * quarter).cast(), 128);
                for (i, v) in four.into_iter().enumerate() {
                    _mm256_storeu_ps(out.as_mut_ptr().add(u / 16 * GROUP + 16 * (4 * quarter + i) + u % 16), _mm256_castsi256_ps(v));
                }
            }
        }
    }
    for u in eights..units {
        for i in 0..32 {
            out[u / 16 * GROUP + 16 * i + u % 16] = x[32 * u + i];
        }
    }
}

/// The 16 bytes of each of 16 units turned: vector d has the d-th four bytes of all, unit l's in lane l. Units 0 to 7 stand
/// `step` apart from `p[0]` on, 8 to 15 from `p[1]` on.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn four16(p: [*const u8; 2], step: usize) -> [__m512i; 4] {
    let quad = |k: usize| {
        // Safety: the caller's, for each of the 16.
        let at = |half: usize, l: usize| unsafe { _mm_loadu_si128(p[half].add(l * step).cast()) };
        let v = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(at(0, k)), at(0, k + 4));
        _mm512_inserti32x4::<3>(_mm512_inserti32x4::<2>(v, at(1, k)), at(1, k + 4))
    };
    let [a, b, c, d] = [quad(0), quad(1), quad(2), quad(3)];
    let [ab, cd] = [_mm512_unpacklo_epi32(a, b), _mm512_unpacklo_epi32(c, d)];
    let [ab2, cd2] = [_mm512_unpackhi_epi32(a, b), _mm512_unpackhi_epi32(c, d)];
    [_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd), _mm512_unpacklo_epi64(ab2, cd2), _mm512_unpackhi_epi64(ab2, cd2)]
}

/// `four16` for 8.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn four8(p: *const u8, step: usize) -> [__m256i; 4] {
    let pair = |k: usize| {
        // Safety: the caller's, for each of the 8.
        let at = |l: usize| unsafe { _mm_loadu_si128(p.add(l * step).cast()) };
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(at(k)), at(k + 4))
    };
    let [a, b, c, d] = [pair(0), pair(1), pair(2), pair(3)];
    let [ab, cd] = [_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d)];
    let [ab2, cd2] = [_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d)];
    [_mm256_unpacklo_epi64(ab, cd), _mm256_unpackhi_epi64(ab, cd), _mm256_unpacklo_epi64(ab2, cd2), _mm256_unpackhi_epi64(ab2, cd2)]
}

/// Eight bytes, `step` apart.
#[inline(always)]
unsafe fn bytes(p: *const u8, step: usize) -> i64 {
    if step == 1 {
        return unsafe { p.cast::<i64>().read_unaligned() };
    }
    i64::from_le_bytes(std::array::from_fn(|l| unsafe { *p.add(l * step) }))
}

/// Four half floats, `step` bytes apart.
#[inline(always)]
unsafe fn halves(p: *const u8, step: usize) -> i64 {
    (0..4).fold(0, |all, l| all | (unsafe { p.add(l * step).cast::<u16>().read_unaligned() } as i64) << (16 * l))
}

/// How a kind's weights come out of its turned codes, `Q` sixteens of bytes a unit: `codes[q][d]` has bytes 16 q + 4 d to
/// 16 q + 4 d + 3 of each unit. Everything here is exact, so a weight is the number `plain::unit` gives, a zero's sign with it.
pub(super) trait Weights<const Q: usize> {
    /// The sums are kept in the units of each block's factor, and the weights are without it.
    const IN_UNITS: bool = false;
    /// MXFP4's exponents, or the factors as they are, of 16 units whose heads are `step` apart, the first 8 and the last.
    unsafe fn heads16(heads: [*const u8; 2], step: usize) -> __m512i;
    /// Weights 4 k to 4 k + 3 of each of the 16 units.
    unsafe fn four16(codes: &[[__m512i; 4]; Q], k: usize, heads: __m512i) -> [__m512; 4];
    unsafe fn heads8(heads: *const u8, step: usize) -> __m256i;
    unsafe fn four8(codes: &[[__m256i; 4]; Q], k: usize, heads: __m256i) -> [__m256; 4];
}

/// 2^(e - 128) of an exponent byte e.
#[inline(always)]
unsafe fn factor16(e: __m512i) -> __m512 {
    _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_sub_epi32(e, _mm512_set1_epi32(1))))
}
#[inline(always)]
unsafe fn factor8(e: __m256i) -> __m256 {
    _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_sub_epi32(e, _mm256_set1_epi32(1))))
}

/// Four vectors' bits as floats.
#[inline(always)]
unsafe fn floats16(v: [__m512i; 4]) -> [__m512; 4] {
    [_mm512_castsi512_ps(v[0]), _mm512_castsi512_ps(v[1]), _mm512_castsi512_ps(v[2]), _mm512_castsi512_ps(v[3])]
}
#[inline(always)]
unsafe fn floats8(v: [__m256i; 4]) -> [__m256; 4] {
    [_mm256_castsi256_ps(v[0]), _mm256_castsi256_ps(v[1]), _mm256_castsi256_ps(v[2]), _mm256_castsi256_ps(v[3])]
}

/// The upper halves of the levels as floats (their lower halves are 0), twice, for a look-up by five bits.
pub(super) const fn tops(levels: &[f32; 16]) -> [u16; 32] {
    let mut tops = [0; 32];
    let mut i = 0;
    while i < 32 {
        assert!(levels[i % 16].to_bits() & 0xffff == 0);
        tops[i] = (levels[i % 16].to_bits() >> 16) as u16;
        i += 1;
    }
    tops
}
/// The same, their bytes apart: the lower ones, then the upper ones.
pub(super) const fn top_bytes(tops: &[u16; 32]) -> [[u8; 16]; 2] {
    let mut bytes = [[0; 16]; 2];
    let mut i = 0;
    while i < 16 {
        [bytes[0][i], bytes[1][i]] = tops[i].to_le_bytes();
        i += 1;
    }
    bytes
}
const TOPS: [u16; 32] = tops(&LEVELS);
const TOP_BYTES: [[u8; 16]; 2] = top_bytes(&TOPS);

/// The levels of codes 4 k to 4 k + 3 of 16 units, k 0 to 7, `codes` having bytes 4 (k % 4) on of each. Two codes a lane are looked up at
/// once, by the low five bits of each half of it.
#[inline(always)]
pub(super) unsafe fn levels16(tops: &[u16; 32], codes: __m512i, k: usize) -> [__m512; 4] {
    let (tops, upper) = (_mm512_loadu_si512(tops.as_ptr().cast()), _mm512_set1_epi32(0xffff_0000u32 as i32));
    let q = if k < 4 { codes } else { _mm512_srli_epi32::<4>(codes) };
    let [even, odd] = [_mm512_permutexvar_epi16(q, tops), _mm512_permutexvar_epi16(_mm512_srli_epi32::<8>(q), tops)];
    floats16([_mm512_slli_epi32::<16>(even), _mm512_slli_epi32::<16>(odd), _mm512_and_si512(even, upper), _mm512_and_si512(odd, upper)])
}

/// `levels16` for 8 units: four codes a lane are looked up at once, the two bytes of each apart, and put together.
#[inline(always)]
pub(super) unsafe fn levels8(top_bytes: &[[u8; 16]; 2], codes: __m256i, k: usize) -> [__m256; 4] {
    let [lower, upper] = top_bytes.each_ref().map(|t| _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr().cast())));
    let q = _mm256_and_si256(if k < 4 { codes } else { _mm256_srli_epi32::<4>(codes) }, _mm256_set1_epi8(15));
    let [low, high] = [_mm256_shuffle_epi8(lower, q), _mm256_shuffle_epi8(upper, q)];
    let first = _mm256_set1_epi16(0xff);
    let even = _mm256_or_si256(_mm256_slli_epi16::<8>(high), _mm256_and_si256(low, first));
    let odd = _mm256_or_si256(_mm256_andnot_si256(first, high), _mm256_srli_epi16::<8>(low));
    let top = _mm256_set1_epi32(0xffff_0000u32 as i32);
    floats8([_mm256_slli_epi32::<16>(even), _mm256_slli_epi32::<16>(odd), _mm256_and_si256(even, top), _mm256_and_si256(odd, top)])
}

struct Mxfp4<const IN_UNITS: bool>;
impl<const IN_UNITS: bool> Weights<1> for Mxfp4<IN_UNITS> {
    const IN_UNITS: bool = IN_UNITS;

    #[inline(always)]
    unsafe fn heads16(heads: [*const u8; 2], step: usize) -> __m512i {
        _mm512_cvtepu8_epi32(_mm_set_epi64x(bytes(heads[1], step), bytes(heads[0], step)))
    }

    #[inline(always)]
    unsafe fn four16(codes: &[[__m512i; 4]; 1], k: usize, heads: __m512i) -> [__m512; 4] {
        let mut four = levels16(&TOPS, codes[0][k % 4], k);
        if !IN_UNITS {
            for w in &mut four {
                *w = _mm512_mul_ps(*w, factor16(heads));
            }
        }
        four
    }

    #[inline(always)]
    unsafe fn heads8(heads: *const u8, step: usize) -> __m256i {
        _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes(heads, step)))
    }

    #[inline(always)]
    unsafe fn four8(codes: &[[__m256i; 4]; 1], k: usize, heads: __m256i) -> [__m256; 4] {
        let mut four = levels8(&TOP_BYTES, codes[0][k % 4], k);
        if !IN_UNITS {
            for w in &mut four {
                *w = _mm256_mul_ps(*w, factor8(heads));
            }
        }
        four
    }
}

struct Q8;
impl Weights<2> for Q8 {
    #[inline(always)]
    unsafe fn heads16(heads: [*const u8; 2], step: usize) -> __m512i {
        let h = |half: usize, k: usize| halves(heads[half].add(k * step), step);
        _mm512_castps_si512(_mm512_cvtph_ps(_mm256_set_epi64x(h(1, 4), h(1, 0), h(0, 4), h(0, 0))))
    }

    #[inline(always)]
    unsafe fn four16(codes: &[[__m512i; 4]; 2], k: usize, heads: __m512i) -> [__m512; 4] {
        let q = codes[k / 4][k % 4];
        let mut four = floats16([_mm512_slli_epi32::<24>(q), _mm512_slli_epi32::<16>(q), _mm512_slli_epi32::<8>(q), q]);
        for w in &mut four {
            let code = _mm512_srai_epi32::<24>(_mm512_castps_si512(*w));
            *w = _mm512_mul_ps(_mm512_cvtepi32_ps(code), _mm512_castsi512_ps(heads));
        }
        four
    }

    #[inline(always)]
    unsafe fn heads8(heads: *const u8, step: usize) -> __m256i {
        _mm256_castps_si256(_mm256_cvtph_ps(_mm_set_epi64x(halves(heads.add(4 * step), step), halves(heads, step))))
    }

    #[inline(always)]
    unsafe fn four8(codes: &[[__m256i; 4]; 2], k: usize, heads: __m256i) -> [__m256; 4] {
        let q = codes[k / 4][k % 4];
        let mut four = floats8([_mm256_slli_epi32::<24>(q), _mm256_slli_epi32::<16>(q), _mm256_slli_epi32::<8>(q), q]);
        for w in &mut four {
            let code = _mm256_srai_epi32::<24>(_mm256_castps_si256(*w));
            *w = _mm256_mul_ps(_mm256_cvtepi32_ps(code), _mm256_castsi256_ps(heads));
        }
        four
    }
}

struct Bf16;
impl Weights<4> for Bf16 {
    #[inline(always)]
    unsafe fn heads16(_: [*const u8; 2], _: usize) -> __m512i {
        _mm512_setzero_si512()
    }

    #[inline(always)]
    unsafe fn four16(codes: &[[__m512i; 4]; 4], k: usize, _: __m512i) -> [__m512; 4] {
        let (a, b, top) = (codes[k / 2][k % 2 * 2], codes[k / 2][k % 2 * 2 + 1], _mm512_set1_epi32(0xffff_0000u32 as i32));
        floats16([_mm512_slli_epi32::<16>(a), _mm512_and_si512(a, top), _mm512_slli_epi32::<16>(b), _mm512_and_si512(b, top)])
    }

    #[inline(always)]
    unsafe fn heads8(_: *const u8, _: usize) -> __m256i {
        _mm256_setzero_si256()
    }

    #[inline(always)]
    unsafe fn four8(codes: &[[__m256i; 4]; 4], k: usize, _: __m256i) -> [__m256; 4] {
        let (a, b, top) = (codes[k / 2][k % 2 * 2], codes[k / 2][k % 2 * 2 + 1], _mm256_set1_epi32(0xffff_0000u32 as i32));
        floats8([_mm256_slli_epi32::<16>(a), _mm256_and_si256(a, top), _mm256_slli_epi32::<16>(b), _mm256_and_si256(b, top)])
    }
}

struct Floats;
impl Weights<8> for Floats {
    #[inline(always)]
    unsafe fn heads16(_: [*const u8; 2], _: usize) -> __m512i {
        _mm512_setzero_si512()
    }

    #[inline(always)]
    unsafe fn four16(codes: &[[__m512i; 4]; 8], k: usize, _: __m512i) -> [__m512; 4] {
        floats16(codes[k])
    }

    #[inline(always)]
    unsafe fn heads8(_: *const u8, _: usize) -> __m256i {
        _mm256_setzero_si256()
    }

    #[inline(always)]
    unsafe fn four8(codes: &[[__m256i; 4]; 8], k: usize, _: __m256i) -> [__m256; 4] {
        floats8(codes[k])
    }
}

/// `$body` for `$k` = 0 to 7, written out: what it does with `$k` is then settled when the kernel is compiled.
macro_rules! eight_times {
    ($k:ident => $body:block) => {
        eight_times!(@ $k $body 0 1 2 3 4 5 6 7)
    };
    (@ $k:ident $body:block $($n:literal)*) => { $( { let $k: usize = $n; $body } )* };
}

/// R vectors' rows, one each, or two of which the first gives a vector's lanes 0 to 7 and the second 8 to 15: where their
/// codes and heads begin, how far apart units lie, and how far ahead of the codes RAM is asked for its bytes (0: not).
struct Place<const R: usize> {
    codes: [[*const u8; 2]; R],
    code_step: usize,
    heads: [[*const u8; 2]; R],
    head_step: usize,
    ahead: usize,
}

impl<const R: usize> Place<R> {
    /// Asks for the bytes `ahead` of `units` units from unit `u` on of vector r's first `rows` rows: rows side by side are
    /// several streams, which the processor does not follow by itself as it does one.
    #[inline(always)]
    unsafe fn ask(&self, r: usize, rows: usize, u: usize, units: usize) {
        if self.ahead > 0 {
            for p in &self.codes[r][..rows] {
                for line in (0..units * self.code_step).step_by(64) {
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(self.ahead + u * self.code_step + line).cast());
                }
            }
        }
    }
}

/// Where the 32 sums of G vectors for those rows stand, and the exponents whose units they are in.
struct To<const R: usize, const G: usize> {
    sums: [[[*mut f32; 2]; G]; R],
    exponents: [[*mut i32; 2]; R],
}

/// 16 numbers from one place, or 8 from each of two.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load(two: bool, p: [*mut i32; 2]) -> __m512i {
    if two { _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_loadu_si256(p[0].cast())), _mm256_loadu_si256(p[1].cast())) } else { _mm512_loadu_si512(p[0].cast()) }
}

/// `load`'s other way.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store(two: bool, p: [*mut i32; 2], v: __m512i) {
    if two {
        _mm256_storeu_si256(p[0].cast(), _mm512_castsi512_si256(v));
        _mm256_storeu_si256(p[1].cast(), _mm512_extracti64x4_epi64::<1>(v));
    } else {
        _mm512_storeu_si512(p[0].cast(), v);
    }
}

/// The units `units`, 16 at a time, of R rows times those of G turned vectors, into their sums. False: an exponent was met
/// that sums in a block's units do not take, and they are worth nothing. The last `P` of the R vectors have 8 units of two
/// rows each, not 16 of one; if there are others before them, theirs are the 8 units behind those others' 16.
#[target_feature(enable = "avx512f,avx512bw,avx2,fma,f16c")]
unsafe fn step16<W: Weights<Q>, const Q: usize, const R: usize, const P: usize, const G: usize>(at: &Place<R>, xs: &[*const f32; G], to: &To<R, G>, units: Range<usize>) -> bool {
    let mut strange = 0u16;
    for first in units.step_by(if P == 0 || P == R { 16 } else { 24 }) {
        let unit = |r: usize| if r >= R - P && P < R { first + 16 } else { first };
        let mut codes = [[[_mm512_setzero_si512(); 4]; Q]; R];
        let mut heads = [_mm512_setzero_si512(); R];
        let mut acc = [[_mm512_setzero_ps(); G]; R];
        for r in 0..R {
            let (u, pair) = (unit(r), r >= R - P);
            let half = if pair { 0 } else { 8 }; // from lane 0's unit to lane 8's
            if pair { at.ask(r, 2, u, 8) } else { at.ask(r, 1, u, 16) }
            for q in 0..Q {
                codes[r][q] = four16([0, 1].map(|h| at.codes[r][h].wrapping_add((u + h * half) * at.code_step + 16 * q)), at.code_step);
            }
            heads[r] = W::heads16([0, 1].map(|h| at.heads[r][h].wrapping_add((u + h * half) * at.head_step)), at.head_step);
            // The first units of a sum find nothing there.
            let exponents = to.exponents[r].map(|p| p.add(u % 32));
            if u >= 32 {
                for v in 0..G {
                    acc[r][v] = _mm512_castsi512_ps(load(pair, to.sums[r][v].map(|p| p.cast::<i32>().add(u % 32))));
                }
                if W::IN_UNITS {
                    let up = _mm512_sub_epi32(load(pair, exponents), heads[r]);
                    let up = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(up, _mm512_set1_epi32(127))));
                    for v in 0..G {
                        acc[r][v] = _mm512_mul_ps(acc[r][v], up);
                    }
                }
            }
            if W::IN_UNITS {
                let [least, most] = EXPONENTS;
                strange |= _mm512_cmpgt_epu32_mask(_mm512_sub_epi32(heads[r], _mm512_set1_epi32(least)), _mm512_set1_epi32(most - least));
                store(pair, exponents, heads[r]);
            }
        }
        let x = |r: usize, v: usize, i: usize| xs[v].wrapping_add(unit(r) / 16 * GROUP + unit(r) % 16 + 16 * i);
        // A row's four weights are used up before the next row's are made: the rows' chains run side by side all the same,
        // and what a core has of registers is enough.
        eight_times!(k => {
            for r in 0..R {
                let w = W::four16(&codes[r], k, heads[r]);
                for i in 0..4 {
                    for v in 0..G {
                        let x = x(r, v, 4 * k + i);
                        let x = if r >= R - P { _mm512_castpd_ps(_mm512_broadcast_f64x4(_mm256_loadu_pd(x.cast()))) } else { _mm512_loadu_ps(x) };
                        acc[r][v] = _mm512_fmadd_ps(w[i], x, acc[r][v]);
                    }
                }
            }
        });
        for r in 0..R {
            for v in 0..G {
                store(r >= R - P, to.sums[r][v].map(|p| p.cast::<i32>().add(unit(r) % 32)), _mm512_castps_si512(acc[r][v]));
            }
        }
    }
    strange == 0
}

/// `step16`, 8 units at a time.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn step8<W: Weights<Q>, const Q: usize, const R: usize, const G: usize>(at: &Place<R>, xs: &[*const f32; G], to: &To<R, G>, units: Range<usize>) -> bool {
    let mut strange = _mm256_setzero_si256();
    for u in units.step_by(8) {
        let mut codes = [[[_mm256_setzero_si256(); 4]; Q]; R];
        let mut heads = [_mm256_setzero_si256(); R];
        let mut acc = [[_mm256_setzero_ps(); G]; R];
        for r in 0..R {
            at.ask(r, 1, u, 8);
            for q in 0..Q {
                codes[r][q] = four8(at.codes[r][0].wrapping_add(u * at.code_step + 16 * q), at.code_step);
            }
            heads[r] = W::heads8(at.heads[r][0].wrapping_add(u * at.head_step), at.head_step);
            let exponents = to.exponents[r][0].add(u % 32);
            if u >= 32 {
                for v in 0..G {
                    acc[r][v] = _mm256_loadu_ps(to.sums[r][v][0].add(u % 32));
                }
                if W::IN_UNITS {
                    let up = _mm256_sub_epi32(_mm256_loadu_si256(exponents.cast()), heads[r]);
                    let up = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(up, _mm256_set1_epi32(127))));
                    for v in 0..G {
                        acc[r][v] = _mm256_mul_ps(acc[r][v], up);
                    }
                }
            }
            if W::IN_UNITS {
                let [least, most] = EXPONENTS;
                strange = _mm256_or_si256(strange, _mm256_cmpgt_epi32(_mm256_set1_epi32(least), heads[r]));
                strange = _mm256_or_si256(strange, _mm256_cmpgt_epi32(heads[r], _mm256_set1_epi32(most)));
                _mm256_storeu_si256(exponents.cast(), heads[r]);
            }
        }
        let x = |v: usize, i: usize| xs[v].wrapping_add(u / 16 * GROUP + u % 16 + 16 * i);
        eight_times!(k => {
            for r in 0..R {
                let w = W::four8(&codes[r], k, heads[r]);
                for i in 0..4 {
                    for v in 0..G {
                        acc[r][v] = _mm256_fmadd_ps(w[i], _mm256_loadu_ps(x(v, 4 * k + i)), acc[r][v]);
                    }
                }
            }
        });
        for r in 0..R {
            for v in 0..G {
                _mm256_storeu_ps(to.sums[r][v][0].add(u % 32), acc[r][v]);
            }
        }
    }
    _mm256_testz_si256(strange, strange) == 1
}

/// `nemo_kernels::halve` of 32 sums, of which the first `made` are there and the others 0; `in_units`: each in units of its
/// exponent.
#[target_feature(enable = "avx2")]
unsafe fn halve(sums: *const f32, exponents: *const i32, made: usize, in_units: bool) -> f32 {
    let of = |i: usize| {
        if i >= made {
            return _mm256_setzero_ps();
        }
        let s = _mm256_loadu_ps(sums.add(i));
        if in_units { _mm256_mul_ps(s, factor8(_mm256_loadu_si256(exponents.add(i).cast()))) } else { s }
    };
    let eight = _mm256_add_ps(_mm256_add_ps(of(0), of(16)), _mm256_add_ps(of(8), of(24)));
    let four = _mm_add_ps(_mm256_castps256_ps128(eight), _mm256_extractf128_ps::<1>(eight));
    let two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps::<1>(two, two)))
}

/// The sums of some vectors over a block of rows, 32 each, and each row's exponents, in whose units they are.
#[repr(align(64))]
pub(super) struct Sums {
    sums: [f32; 32 * MOST * ROWS],
    exponents: [i32; 32 * ROWS],
}

/// How `units` goes over some units: 16 at a time, 8 of two rows at a time, 24 of four rows (their 16 and such 8 side by
/// side, six chains), or 8.
#[derive(Clone, Copy, PartialEq)]
enum By {
    Sixteens,
    Pairs,
    Fours,
    Eights,
}

/// The units `units` of rows `first` to `first` + `n` into the sums of G vectors, `R` vectors of lanes at a time and what is
/// left of the rows one at a time. False: as `step16`.
unsafe fn units<W: Weights<Q>, const Q: usize, const R: usize, const G: usize>(by: By, m: &Matrix, first: usize, n: usize, units: Range<usize>, xs: &[&[f32]], sums: *mut Sums, ahead: usize) -> bool {
    let xs: [*const f32; G] = std::array::from_fn(|v| xs[v].as_ptr());
    let (sums, exponents) = (&raw mut (*sums).sums as *mut f32, &raw mut (*sums).exponents as *mut i32);
    let codes = |r: usize| m.codes.as_ptr().wrapping_add((first + r) * (m.cols / 32) * m.code_step);
    let heads = |r: usize| m.heads.as_ptr().wrapping_add((first + r) * (m.cols / 32) * m.head_step);
    // Vectors k = 0 to $count - 1 of the rows from $r on, by $step: the two rows of each are $two.
    macro_rules! rows {
        ($r:expr, $count:ident, $two:expr, $step:expr) => {{
            let two = |k: usize| $two(k).map(|k: usize| $r + k);
            let at = Place::<$count> { codes: std::array::from_fn(|k| two(k).map(codes)), code_step: m.code_step, heads: std::array::from_fn(|k| two(k).map(heads)), head_step: m.head_step, ahead };
            let to = To { sums: std::array::from_fn(|k| std::array::from_fn(|v| two(k).map(|r| sums.wrapping_add(32 * (r * G + v))))), exponents: std::array::from_fn(|k| two(k).map(|r| exponents.wrapping_add(32 * r))) };
            $step(&at, &xs, &to, units.clone())
        }};
    }
    const ONE: usize = 1;
    const SIX: usize = 6;
    let (one, pair) = (|k: usize| [k; 2], |k: usize| [2 * k, 2 * k + 1]);
    let (mut r, mut good) = (0, true);
    if units.len() >= 8 {
        match by {
            By::Sixteens => while r + R <= n {
                good &= rows!(r, R, one, step16::<W, Q, R, 0, G>);
                r += R;
            }
            By::Pairs => while r + 2 * R <= n {
                good &= rows!(r, R, pair, step16::<W, Q, R, R, G>);
                r += 2 * R;
            }
            By::Fours => while r + 4 <= n {
                good &= rows!(r, SIX, |k: usize| if k < 4 { one(k) } else { pair(k - 4) }, step16::<W, Q, 6, 2, G>);
                r += 4;
            }
            By::Eights => while r + R <= n {
                good &= rows!(r, R, one, step8::<W, Q, R, G>);
                r += R;
            }
        }
        while r < n {
            good &= match by {
                By::Sixteens => rows!(r, ONE, one, step16::<W, Q, 1, 0, G>),
                _ => rows!(r, ONE, one, step8::<W, Q, 1, G>),
            };
            r += 1;
        }
        return good;
    }
    // Fewer than eight units: they and units of zeros, whose heads are an exponent as any. The pointers go back as far as
    // the step goes on.
    let (code, head) = m.kind.unit();
    let u = units.start;
    for r in 0..n {
        let (mut some, mut before) = ([0u8; 8 * 128], [EXPONENTS[0] as u8; 16]);
        for (k, u) in units.clone().enumerate() {
            std::ptr::copy_nonoverlapping(codes(r).add(u * m.code_step), some.as_mut_ptr().add(k * code), code);
            std::ptr::copy_nonoverlapping(heads(r).wrapping_add(u * m.head_step), before.as_mut_ptr().add(k * head), head);
        }
        let at = Place { codes: [[some.as_ptr().wrapping_sub(u * code); 2]], code_step: code, heads: [[before.as_ptr().wrapping_sub(u * head); 2]], head_step: head, ahead: 0 };
        let to = To { sums: [std::array::from_fn(|v| [sums.wrapping_add(32 * (r * G + v)); 2])], exponents: [[exponents.wrapping_add(32 * r); 2]] };
        good &= step8::<W, Q, 1, G>(&at, &xs, &to, u..u + 8);
    }
    good
}

/// Rows `first` to `first` + `n`, at most `ROWS`, times G vectors into `ys` from `to` on. False: as `step16`, and `ys` is as
/// it was.
unsafe fn block<W: Weights<Q>, const Q: usize, const R: usize, const G: usize>(sixteen: bool, m: &Matrix, first: usize, n: usize, xs: &[&[f32]], sums: *mut Sums, ys: &mut [&mut [f32]], to: usize, ahead: usize) -> bool {
    let (mut u, all) = (0, m.cols / 32);
    let mut good = true;
    while u < all {
        // One vector takes all units there are for a kernel, several a group at a time.
        let left = all - u;
        let (by, step) = match (sixteen, G) {
            (true, 1) if left == 24 => (By::Fours, 24),
            (true, 1) if left >= 16 => (By::Sixteens, if left % 16 == 8 { left / 16 * 16 - 16 } else { left / 16 * 16 }),
            (true, _) if left >= 16 => (By::Sixteens, 16),
            (true, _) if left >= 8 => (By::Pairs, 8),
            (false, 1) if left >= 8 => (By::Eights, left / 8 * 8),
            _ => (By::Eights, left.min(8)),
        };
        good &= units::<W, Q, R, G>(by, m, first, n, u..u + step, xs, sums, ahead);
        u += step;
    }
    if good {
        let (sums, exponents) = (&raw const (*sums).sums as *const f32, &raw const (*sums).exponents as *const i32);
        for r in 0..n {
            for v in 0..G {
                ys[v][to + r] = halve(sums.add(32 * (r * G + v)), exponents.add(32 * r), all, W::IN_UNITS);
            }
        }
    }
    good
}

/// ys[v] = the rows `rows` of the matrix times the turned vector xs[v]; `sixteen`: by AVX-512, else by AVX2. Whether every
/// exponent in them is one that a block may have (`super::sound`): the usual ones are seen to be as they are computed with.
///
/// # Safety
/// The processor has AVX2, FMA and F16C, and with `sixteen` AVX-512 F and BW.
pub unsafe fn product(sixteen: bool, m: &Matrix, rows: Range<usize>, xs: &[&[f32]], ys: &mut [&mut [f32]]) -> bool {
    let (code, head) = m.kind.unit();
    let units = m.cols / 32;
    assert!(m.cols % 32 == 0 && rows.start <= rows.end && rows.end <= m.rows && xs.len() == ys.len());
    assert!(xs.iter().all(|x| x.len() == turned(m.cols)) && ys.iter().all(|y| y.len() == rows.len()));
    if rows.is_empty() || units == 0 {
        ys.iter_mut().for_each(|y| y.fill(0.0));
        return true;
    }
    let last = rows.end * units - 1;
    assert!(last * m.code_step + code <= m.codes.len() && last * m.head_step + head <= m.heads.len(), "{:?} {}x{} in {} and {} bytes", m.kind, m.rows, m.cols, m.codes.len(), m.heads.len());
    match m.kind {
        Kind::Mxfp4 => blocks::<Mxfp4<true>, Mxfp4<false>, 1>(sixteen, m, rows, xs, ys),
        Kind::Q8 => blocks::<Q8, Q8, 2>(sixteen, m, rows, xs, ys),
        Kind::Bf16 => blocks::<Bf16, Bf16, 4>(sixteen, m, rows, xs, ys),
        Kind::F32 => blocks::<Floats, Floats, 8>(sixteen, m, rows, xs, ys),
        Kind::Kq(_) => unreachable!("`unit` has none of these"),
    }
}

/// `n` rows, at most `ROWS`, of units that are whole groups of eight, times the turned vectors, into `ys` from `to` on.
///
/// # Safety
/// As `product`'s, and the matrix has the rows' bytes, `16 Q` a unit from one `code_step` to the next.
pub(super) unsafe fn whole_blocks<W: Weights<Q>, const Q: usize>(sixteen: bool, m: &Matrix, n: usize, xs: &[&[f32]], sums: *mut Sums, ys: &mut [&mut [f32]], to: usize) {
    assert!(m.cols % 256 == 0 && n <= ROWS && n * m.cols / 32 * m.code_step <= m.codes.len());
    let mut done = 0;
    while done < xs.len() {
        let (xs, ys) = (&xs[done..], &mut ys[done..]);
        done += match xs.len() {
            8.. => { block::<W, Q, 1, 8>(sixteen, m, 0, n, xs, sums, ys, to, 0); 8 }
            4..8 => { block::<W, Q, 1, 4>(sixteen, m, 0, n, xs, sums, ys, to, 0); 4 }
            2..4 => { block::<W, Q, 2, 2>(sixteen, m, 0, n, xs, sums, ys, to, 0); 2 }
            _ => { block::<W, Q, 2, 1>(sixteen, m, 0, n, xs, sums, ys, to, 0); 1 }
        };
    }
}

/// `product` over blocks of rows: four for one vector, which reads the matrix once and in order, `ROWS` for more. By `W`,
/// and where that does not serve by `D`.
unsafe fn blocks<W: Weights<Q>, D: Weights<Q>, const Q: usize>(sixteen: bool, m: &Matrix, rows: Range<usize>, xs: &[&[f32]], ys: &mut [&mut [f32]]) -> bool {
    let rows_at_once = if xs.len() == 1 { 4 } else { ROWS };
    let row_bytes = m.cols / 32 * m.code_step;
    // Not zeroed: a sum is written before it is read (`step16`, `halve`).
    let mut sums = std::mem::MaybeUninit::<Sums>::uninit();
    let usual = !W::IN_UNITS || m.cols <= 1 << 21 && xs.iter().all(|x| x[x.len() - 16] == 1.0);
    let mut good = true;
    for first in rows.clone().step_by(rows_at_once) {
        let (n, to) = (rows_at_once.min(rows.end - first), first - rows.start);
        let mut done = 0;
        while done < xs.len() {
            // One vector asks for the next block of rows, if the call has one. Several compute for longer than a read takes.
            let ahead = if xs.len() == 1 && first + n < rows.end { rows_at_once * row_bytes } else { 0 };
            let (xs, ys, sums) = (&xs[done..], &mut ys[done..], sums.as_mut_ptr());
            macro_rules! by {
                ($r:literal, $g:literal) => {{
                    if !(usual && block::<W, Q, $r, $g>(sixteen, m, first, n, xs, sums, ys, to, ahead)) {
                        good &= super::sound(m, first..first + n);
                        block::<D, Q, $r, $g>(sixteen, m, first, n, xs, sums, ys, to, ahead);
                    }
                    $g
                }};
            }
            done += match xs.len() {
                8.. => by!(1, 8),
                4..8 => by!(1, 4),
                2..4 => by!(2, 2),
                _ => by!(2, 1),
            };
        }
    }
    good
}
