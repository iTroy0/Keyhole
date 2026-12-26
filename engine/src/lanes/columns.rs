//! `down` by its columns. Some 83 of 100 hidden values of a pick are exactly 0, and a column that is multiplied by 0 adds
//! nothing to any sum: a sum begins at +0 and never becomes -0. So an expert whose `down` stands in RAM by columns is read and
//! computed for the hidden values that are not 0 alone, with the bits of order U: each sum still takes its units in their order.
//! That holds for the sizes of a hidden value and the exponents that sums in the units of a block take, which are all that the
//! model has. Beyond them a level times its factor can be infinite, and 0 times that is no number, or a sum so small that it ends
//! as -0, which +0 makes +0: there no column is left out.
//!
//! **The form.** `LINE` rows after another; of those each unit of 32 columns: the rows' exponents, a byte each, then a line
//! of 64 bytes a column, byte b with row b's code in its low half and row 64 + b's in its high half. The matrix has the bytes it
//! has by rows, so it takes the same place. What is here is by AVX-512; `narrow_columns` has the same by AVX2.
//!
//! Sums are kept in the units of their blocks, as `wide` does and explains.

use super::plain::LEVELS;
use super::{narrow, narrow_columns};
use super::wide::{EXPONENTS, SIZES};
use crate::simd::{Simd, simd};
use std::arch::x86_64::*;

/// Rows that stand together.
pub const LINE: usize = 128;
/// Bytes of a unit of 32 columns of those rows.
pub(super) const UNIT: usize = LINE + 32 * 64;
/// The most vectors a call of `product` takes.
pub const MOST: usize = 8;
/// Units that RAM is asked for ahead of the one being computed.
const AHEAD: usize = 8;

/// Whether a matrix of so many rows is kept by columns on this processor.
pub fn takes(rows: usize) -> bool {
    rows % LINE == 0 && simd() > Simd::Scalar
}

/// `[f(0), .., f(15)]`, written out: of a loop over sixteen vectors, or `std::array::from_fn`, the compiler makes calls and copies through
/// memory, which took several times as long as the work.
macro_rules! sixteen {
    (|$i:ident| $e:expr) => {
        sixteen!(@ $i, $e, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15)
    };
    (@ $i:ident, $e:expr, $($n:literal)*) => {
        [$({ let $i = $n; $e }),*]
    };
}

/// The 16 lines of the bytes 0 to 15 of 64 rows, byte r of line j being byte j of row r, or, given such lines, the rows: four
/// at a time in a vector, row r in quarter r / 16 of vector r % 16.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub(super) fn across(v: [__m512i; 16]) -> [__m512i; 16] {
    woven(woven(woven(woven(v))))
}

/// The first eight vectors' bytes between the last eight's, in each quarter.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn woven(v: [__m512i; 16]) -> [__m512i; 16] {
    sixteen!(|i| if i % 2 == 0 { _mm512_unpacklo_epi8(v[i / 2], v[i / 2 + 8]) } else { _mm512_unpackhi_epi8(v[i / 2], v[i / 2 + 8]) })
}

/// `LINE` rows of MXFP4 as a file has them, by columns. False: an exponent is not one that a block may have (2 to 254).
pub fn turn(stored: &[u8], out: &mut [u8]) -> bool {
    let units = stored.len() / (17 * LINE);
    assert!(stored.len() == units * 17 * LINE && out.len() == units * UNIT && takes(LINE));
    // Safety: AVX-512, or AVX2, as `takes` says, and the sizes.
    unsafe { if simd() == Simd::Avx512 { turn_by(stored.as_ptr(), units, out.as_mut_ptr()) } else { narrow_columns::turn(stored.as_ptr(), units, out.as_mut_ptr()) } }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn turn_by(from: *const u8, units: usize, out: *mut u8) -> bool {
    let low = _mm512_set1_epi8(15);
    let (mut least, mut most) = (u8::MAX, 0);
    for u in 0..units {
        let (from, out) = (from.add(17 * u), out.add(UNIT * u));
        let row = |r: usize| from.add(r * 17 * units);
        for r in 0..LINE {
            _mm_prefetch::<_MM_HINT_T0>(row(r).wrapping_add(17 * 12).cast());
            let e = *row(r);
            *out.add(r) = e;
            (least, most) = (least.min(e), most.max(e));
        }
        let half = |first: usize| {
            let code = |r: usize| _mm_loadu_si128(row(first + r).add(1).cast());
            across(sixteen!(|i| {
                let v = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(code(i)), code(16 + i));
                _mm512_inserti32x4::<3>(_mm512_inserti32x4::<2>(v, code(32 + i)), code(48 + i))
            }))
        };
        let (a, b) = (half(0), half(64));
        for j in 0..16 {
            let first = _mm512_or_si512(_mm512_and_si512(a[j], low), _mm512_slli_epi16::<4>(_mm512_and_si512(b[j], low)));
            let second = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(a[j]), low), _mm512_andnot_si512(low, b[j]));
            _mm512_storeu_si512(out.add(LINE + 64 * j).cast(), first);
            _mm512_storeu_si512(out.add(LINE + 64 * (16 + j)).cast(), second);
        }
    }
    least >= 2 && most <= 254
}

/// `turn` undone, for the memory of a card: the rows' codes, 16 bytes a unit, and their exponents, a byte each, go into places of
/// their own, in whole lines past the caches. That memory takes nothing less at its rate, and what goes there is not read again.
///
/// # Safety
/// Nothing else uses the `16 * LINE` bytes for each unit at `codes`, and the `LINE` at `exponents`. Both begin at a line, and a row
/// has a multiple of 64 units; or else it is slower.
pub unsafe fn back(turned: &[u8], codes: *mut u8, exponents: *mut u8) {
    let units = turned.len() / UNIT;
    assert!(turned.len() == units * UNIT && takes(LINE));
    if simd() != Simd::Avx512 {
        return narrow_columns::back(turned.as_ptr(), units, codes, exponents);
    }
    if units % 64 == 0 && codes as usize % 64 == 0 && exponents as usize % 64 == 0 {
        lines_back(turned.as_ptr(), units, codes, exponents);
        return;
    }
    for u in 0..units {
        let from = turned.as_ptr().add(UNIT * u);
        (0..LINE).for_each(|r| *exponents.add(r * units + u) = *from.add(r));
        for (h, rows) in unit_back(from).into_iter().enumerate() {
            for (i, v) in rows.into_iter().enumerate() {
                let four: [[u8; 16]; 4] = std::mem::transmute(v);
                (0..4).for_each(|quarter| codes.add(16 * ((64 * h + 16 * quarter + i) * units + u)).cast::<[u8; 16]>().write_unaligned(four[quarter]));
            }
        }
    }
}

/// The codes of a unit's rows, as `across` gives them, of the first 64 and of the others.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn unit_back(unit: *const u8) -> [[__m512i; 16]; 2] {
    let low = _mm512_set1_epi8(15);
    let line = |i: usize| _mm512_loadu_si512(unit.add(LINE + 64 * i).cast());
    [
        across(sixteen!(|j| _mm512_or_si512(_mm512_and_si512(line(j), low), _mm512_slli_epi16::<4>(_mm512_and_si512(line(16 + j), low))))),
        across(sixteen!(|j| _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(line(j)), low), _mm512_andnot_si512(low, line(16 + j))))),
    ]
}

/// Four vectors of four quarters each, by quarter: the first ones, the second ones, and so on.
#[target_feature(enable = "avx512f")]
#[inline]
pub(super) fn quarters([a, b, c, d]: [__m512i; 4]) -> [__m512i; 4] {
    let (ab, cd) = (_mm512_shuffle_i32x4::<0b01_00_01_00>(a, b), _mm512_shuffle_i32x4::<0b01_00_01_00>(c, d));
    let (last_ab, last_cd) = (_mm512_shuffle_i32x4::<0b11_10_11_10>(a, b), _mm512_shuffle_i32x4::<0b11_10_11_10>(c, d));
    [_mm512_shuffle_i32x4::<0b10_00_10_00>(ab, cd), _mm512_shuffle_i32x4::<0b11_01_11_01>(ab, cd), _mm512_shuffle_i32x4::<0b10_00_10_00>(last_ab, last_cd), _mm512_shuffle_i32x4::<0b11_01_11_01>(last_ab, last_cd)]
}

/// `back` where whole lines are all there is.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn lines_back(turned: *const u8, units: usize, codes: *mut u8, exponents: *mut u8) {
    // Four units are a line of each row. Eight lines of a row go out one behind another: a line here and a line there are slower.
    const TOGETHER: usize = 8;
    let mut held = std::mem::MaybeUninit::<[[__m512i; LINE]; TOGETHER]>::uninit();
    let held = held.as_mut_ptr().cast::<__m512i>();
    for first in (0..units).step_by(4 * TOGETHER) {
        for k in 0..TOGETHER {
            let unit = |i: usize| unit_back(turned.add(UNIT * (first + 4 * k + i)));
            let four = [unit(0), unit(1), unit(2), unit(3)];
            for (h, i) in (0..2).flat_map(|h| (0..16).map(move |i| (h, i))) {
                for (quarter, v) in quarters([four[0][h][i], four[1][h][i], four[2][h][i], four[3][h][i]]).into_iter().enumerate() {
                    held.add(LINE * k + 64 * h + 16 * quarter + i).write(v);
                }
            }
        }
        for r in 0..LINE {
            let row = codes.add(16 * (r * units + first));
            (0..TOGETHER).for_each(|k| _mm512_stream_si512(row.add(64 * k).cast(), held.add(LINE * k + r).read()));
        }
    }
    // The exponents of 64 units are one.
    for u in (0..units).step_by(64) {
        for h in 0..2 {
            let some = |k: usize| {
                let from = turned.add(UNIT * (u + 16 * k) + 64 * h);
                across(sixteen!(|j| _mm512_loadu_si512(from.add(UNIT * j).cast())))
            };
            let four = [some(0), some(1), some(2), some(3)];
            for i in 0..16 {
                for (quarter, v) in quarters([four[0][i], four[1][i], four[2][i], four[3][i]]).into_iter().enumerate() {
                    _mm512_stream_si512(exponents.add((64 * h + 16 * quarter + i) * units + u).cast(), v);
                }
            }
        }
    }
    _mm_sfence();
}

/// Which elements of `x` are not 0, a bit each, a word a unit; and in the word behind them whether every one has a size that a
/// sum in the units of a block takes.
pub fn look(x: &[f32], out: &mut [u32]) {
    assert!(x.len() % 32 == 0 && out.len() > x.len() / 32 && simd() > Simd::Scalar);
    // Safety: the processor has what the path is named for.
    unsafe { if simd() == Simd::Avx512 { look_by(x, out) } else { narrow::look_at(x, out) } }
}

#[target_feature(enable = "avx512f")]
unsafe fn look_by(x: &[f32], out: &mut [u32]) {
    let [least, most] = SIZES.map(|s| _mm512_set1_epi32(s as i32));
    let mut strange = 0;
    for (x, out) in x.chunks_exact(32).zip(out.iter_mut()) {
        let half = |k: usize| {
            let size = _mm512_and_si512(_mm512_loadu_si512(x.as_ptr().add(16 * k).cast()), _mm512_set1_epi32(0x7fff_ffff));
            let some = _mm512_test_epi32_mask(size, size);
            (some, some & _mm512_cmpgt_epu32_mask(_mm512_sub_epi32(size, least), _mm512_sub_epi32(most, least)))
        };
        let (a, b) = (half(0), half(1));
        *out = a.0 as u32 | (b.0 as u32) << 16;
        strange |= a.1 | b.1;
    }
    out[x.len() / 32] = (strange == 0) as u32;
}

/// Asks RAM for the exponents of `LINE` rows, which are read whatever the hidden values are.
pub fn ask(turned: &[u8]) {
    for unit in turned.chunks_exact(UNIT) {
        // Safety: no more than a hint.
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(unit.as_ptr().cast());
            _mm_prefetch::<_MM_HINT_T0>(unit.as_ptr().add(64).cast());
        }
    }
}

/// ys[v] = `LINE` rows, by columns, times xs[v], up to `MOST` of them; seen[v] is what `look` says of xs[v].
pub fn product(turned: &[u8], xs: &[&[f32]], seen: &[&[u32]], ys: &mut [&mut [f32]]) {
    let units = turned.len() / UNIT;
    assert!(turned.len() == units * UNIT && xs.len() <= MOST && xs.len() == ys.len() && xs.len() == seen.len() && takes(LINE));
    assert!(xs.iter().all(|x| x.len() == 32 * units) && seen.iter().all(|s| s.len() > units) && ys.iter().all(|y| y.len() == LINE));
    // Safety: AVX-512, or AVX2, as `takes` says, and the sizes.
    unsafe {
        if simd() != Simd::Avx512 {
            return narrow_columns::product(turned.as_ptr(), units, xs, seen, ys);
        }
        if !(seen.iter().all(|s| s[units] == 1) && walk::<true>(turned.as_ptr(), units, xs, seen, ys)) {
            walk::<false>(turned.as_ptr(), units, xs, seen, ys);
        }
    }
}

/// The exponents of 16 rows, and 2^(e - 128) of them.
#[inline(always)]
unsafe fn exponents(unit: *const u8, k: usize) -> __m512i {
    _mm512_cvtepu8_epi32(_mm_loadu_si128(unit.add(16 * k).cast()))
}
#[inline(always)]
unsafe fn factor(e: __m512i) -> __m512 {
    _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_sub_epi32(e, _mm512_set1_epi32(1))))
}

/// `product`; `IN_UNITS`: in the units of each block's factor. False: an exponent was met that such sums do not take, and `ys` is
/// as it was.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn walk<const IN_UNITS: bool>(turned: *const u8, units: usize, xs: &[&[f32]], seen: &[&[u32]], ys: &mut [&mut [f32]]) -> bool {
    const K: usize = LINE / 16;
    let levels = _mm512_loadu_ps(LEVELS.as_ptr());
    let zero = _mm512_setzero_ps();
    // Not zeroed: every sum is written before it is read.
    let mut sums = std::mem::MaybeUninit::<[[[__m512; K]; 32]; MOST]>::uninit();
    let sums = &mut *sums.as_mut_ptr();
    sums[..xs.len()].iter_mut().for_each(|s| s[units.min(32)..].fill([zero; K]));
    // Unit t in the order in which they are taken: those of sum 0, then those of sum 1.
    let each = units.div_ceil(32);
    let ahead = |sum: usize, turn: usize| {
        let t = sum * each + turn + AHEAD;
        let u = t / each + t % each * 32;
        if t / each < 32 && u < units {
            let unit = turned.add(u * UNIT);
            _mm_prefetch::<_MM_HINT_T0>(unit.cast());
            _mm_prefetch::<_MM_HINT_T0>(unit.add(64).cast());
            let mut some = seen.iter().fold(0, |all, s| all | *s.get_unchecked(u));
            while some != 0 {
                _mm_prefetch::<_MM_HINT_T0>(unit.add(LINE + 64 * some.trailing_zeros() as usize).cast());
                some &= some - 1;
            }
        }
    };
    for sum in 0..units.min(32) {
        let mut acc = [[zero; K]; MOST];
        for (turn, u) in (sum..units).step_by(32).enumerate() {
            ahead(sum, turn);
            let unit = turned.add(u * UNIT);
            let mut factors = [zero; K];
            if IN_UNITS {
                let [least, most] = EXPONENTS;
                for half in 0..2 {
                    let e = _mm512_sub_epi8(_mm512_loadu_si512(unit.add(64 * half).cast()), _mm512_set1_epi8(least as i8));
                    if _mm512_cmpgt_epu8_mask(e, _mm512_set1_epi8((most - least) as i8)) != 0 {
                        return false;
                    }
                }
                if turn > 0 {
                    for k in 0..K {
                        let up = _mm512_sub_epi32(exponents(unit.sub(32 * UNIT), k), exponents(unit, k));
                        let up = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(up, _mm512_set1_epi32(127))));
                        for acc in &mut acc[..xs.len()] {
                            acc[k] = _mm512_mul_ps(acc[k], up);
                        }
                    }
                }
            } else {
                factors = std::array::from_fn(|k| factor(exponents(unit, k)));
            }
            for v in 0..xs.len() {
                let (mut some, mut s) = (if IN_UNITS { *seen.get_unchecked(v).get_unchecked(u) } else { !0 }, acc[v]);
                while some != 0 {
                    let i = some.trailing_zeros() as usize;
                    some &= some - 1;
                    let (codes, x) = (unit.add(LINE + 64 * i), _mm512_set1_ps(*xs.get_unchecked(v).get_unchecked(32 * u + i)));
                    for k in 0..K / 2 {
                        let q = _mm512_cvtepu8_epi32(_mm_loadu_si128(codes.add(16 * k).cast()));
                        let mut w = [_mm512_permutexvar_ps(q, levels), _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(q), levels)];
                        if !IN_UNITS {
                            w = [_mm512_mul_ps(w[0], factors[k]), _mm512_mul_ps(w[1], factors[k + K / 2])];
                        }
                        s[k] = _mm512_fmadd_ps(w[0], x, s[k]);
                        s[k + K / 2] = _mm512_fmadd_ps(w[1], x, s[k + K / 2]);
                    }
                }
                acc[v] = s;
            }
        }
        let last = turned.add((sum + (units - 1 - sum) / 32 * 32) * UNIT);
        for v in 0..xs.len() {
            sums[v][sum] = std::array::from_fn(|k| if IN_UNITS { _mm512_mul_ps(acc[v][k], factor(exponents(last, k))) } else { acc[v][k] });
        }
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
        (0..K).for_each(|k| _mm512_storeu_ps(y.as_mut_ptr().add(16 * k), s[0][k]));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::{Kind, Matrix, plain, tests::{bits, matrix, split}};
    use super::*;
    use crate::nemo_kernels::testing::numbers;

    fn by_columns(stored: &[u8]) -> Vec<u8> {
        let rows = stored.len() / LINE;
        assert!(rows % 17 == 0);
        let mut out = vec![0xAA; stored.len()];
        assert!(turn(stored, &mut out));
        out
    }

    #[test]
    fn a_code_stands_where_the_form_says_and_goes_back() {
        if !takes(LINE) {
            return;
        }
        for units in [1, 2, 7, 64, 128] {
            let stored = matrix(Kind::Mxfp4, LINE, 32 * units, false, units as u64);
            let turned = by_columns(&stored);
            for (r, u) in (0..LINE).flat_map(|r| (0..units).map(move |u| (r, u))) {
                let (file, unit) = (&stored[17 * (r * units + u)..][..17], &turned[UNIT * u..][..UNIT]);
                assert_eq!(unit[r], file[0]);
                for i in 0..32 {
                    assert_eq!(unit[LINE + 64 * i + r % 64] >> (4 * (r / 64)) & 15, file[1 + i % 16] >> (4 * (i / 16)) & 15, "row {r}, column {}", 32 * u + i);
                }
            }
            for off in [0, 32] {
                let mut there = vec![0xAA; stored.len() + 128];
                let at = there.as_ptr().align_offset(64) + off;
                let to = there[at..].as_mut_ptr();
                // Safety: that many bytes from there on.
                unsafe { back(&turned, to, to.add(16 * units * LINE)) };
                assert!(there[at..][..stored.len()] == split(Kind::Mxfp4, &stored), "{units} units, {off} bytes behind a line's beginning");
                assert!(there[..at].iter().chain(&there[at + stored.len()..]).all(|&b| b == 0xAA));
            }
        }
    }

    /// The definition's bits, for few zeros and many, inputs of every size, exponents at the edges of what one can be, some and
    /// more than one round of the 32 sums, and vectors together whose zeros are not at the same places.
    #[test]
    fn the_bits_of_order_u() {
        if !takes(LINE) {
            return;
        }
        for (case, units) in [1, 5, 31, 32, 33, 64, 128].into_iter().enumerate() {
            for (corners, size) in [(false, 1.0), (false, 1e-30), (false, 1e-22), (true, 1e-9), (true, 1e-30), (false, 1e14)] {
                let cols = 32 * units;
                let stored = matrix(Kind::Mxfp4, LINE, cols, corners, case as u64 + 1);
                let (m, turned) = (Matrix::stored(Kind::Mxfp4, LINE, cols, &stored), by_columns(&stored));
                let xs: Vec<Vec<f32>> = (0..MOST)
                    .map(|v| {
                        let mut x = numbers((10 * case + v) as u64, cols, 4.0);
                        // From none to all of them 0, some of them -0.
                        x.iter_mut().enumerate().for_each(|(i, x)| *x = if (i * 7 + 3 * v) % 8 < v { 0f32.copysign(*x) } else { *x * size });
                        x
                    })
                    .collect();
                let seen: Vec<Vec<u32>> = xs.iter().map(|x| { let mut s = vec![7; units + 3]; look(x, &mut s); s }).collect();
                assert_eq!(seen[1][units], (size.abs() > 1e-15 && size < 1e11) as u32, "{size:e}");
                let want: Vec<Vec<f32>> = xs.iter().map(|x| { let mut y = vec![0f32; LINE]; plain::product(&m, 0..LINE, x, &mut y); y }).collect();
                for count in [1, 3, MOST] {
                    let mut ys = vec![vec![7f32; LINE]; count];
                    product(&turned, &xs[..count].iter().map(|x| &x[..]).collect::<Vec<_>>(), &seen[..count].iter().map(|s| &s[..]).collect::<Vec<_>>(), &mut ys.iter_mut().map(|y| &mut y[..]).collect::<Vec<_>>());
                    for (v, y) in ys.iter().enumerate() {
                        assert_eq!(bits(y), bits(&want[v]), "{units} units, inputs of {size:e}, corners {corners}, vector {v} of {count}");
                    }
                }
            }
        }
    }

    /// Where a factor times a level is beyond the numbers there are, or so small that a sum ends as -0, a hidden value of 0 is not
    /// nothing: 0 times infinity is no number, and -0 + 0 is +0. The bits are the definition's there too.
    #[test]
    fn exponents_that_no_zero_may_be_left_out_for() {
        if !takes(LINE) {
            return;
        }
        for (exponent, code, size) in [(253, 0x77, 1.0f32), (254, 0x4C, 1e-3), (2, 0x91, 2f32.powi(-58)), (30, 0x91, 2f32.powi(-58))] {
            let cols = 64;
            // Column 0 (and 16) has a weight below 0 for a hidden value, and column 1 one above 0 for a hidden value of 0.
            let mut stored = matrix(Kind::Mxfp4, LINE, cols, false, 3);
            stored.chunks_exact_mut(17).for_each(|unit| {
                unit[0] = exponent;
                (unit[1], unit[2]) = (0x99, code);
            });
            let x: Vec<f32> = (0..cols).map(|i| if i % 32 == 0 { size } else { 0.0 }).collect();
            let mut seen = vec![0; cols / 32 + 1];
            look(&x, &mut seen);
            let (mut want, mut got) = (vec![0f32; LINE], vec![7f32; LINE]);
            plain::product(&Matrix::stored(Kind::Mxfp4, LINE, cols, &stored), 0..LINE, &x, &mut want);
            product(&by_columns(&stored), &[&x], &[&seen], &mut [&mut got]);
            assert_eq!(bits(&got), bits(&want), "exponent {exponent}");
        }
    }
}
