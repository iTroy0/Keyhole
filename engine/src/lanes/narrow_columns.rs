//! `columns` on a processor without AVX-512: the same form and the same bits by vectors of eight lanes (AVX2 with FMA and F16C). Half of the bytes of
//! a line are taken at a time, which are 64 rows (their low halves 32, their high ones 32) and eight vectors of sums, as many as stay in registers.
//!
//! **A level by two bytes.** The upper half of a level's float is looked up a byte at a time for 32 rows, and the unpacking operations put the bytes
//! together, with zeros below them. They work in the halves of a vector, so vector j of four has rows 4 j on of the 32 beside rows 16 + 4 j on; the
//! factors are made by the same operations, and the rows come into their order when they are done.

use super::columns::{LINE, MOST, UNIT};
use super::narrow::transposed;
use super::plain::LEVELS;
use super::wide::{EXPONENTS, top_bytes, tops};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

type Bits = __m256i;
type Floats = __m256;

/// Vectors of the sums of half a line's rows.
const K: usize = 8;
/// Units that RAM is asked for ahead of the one being computed.
const AHEAD: usize = 8;

static LEVEL_BYTES: [[u8; 16]; 2] = top_bytes(&tops(&LEVELS));

#[inline(always)]
unsafe fn at(p: *const u8) -> Bits {
    _mm256_loadu_si256(p.cast())
}

/// `$body` for `$i` = 0 to 7, written out.
macro_rules! eight_times {
    ($i:ident => $body:block) => { eight_times!(@ $i $body 0 1 2 3 4 5 6 7) };
    (@ $i:ident $body:block $($n:literal)*) => { $( { let $i: usize = $n; $body } )* };
}

/// 32 floats whose upper halves have these lower and upper bytes.
#[inline(always)]
unsafe fn floats(low: Bits, high: Bits) -> [Floats; 4] {
    let (a, b, zero) = (_mm256_unpacklo_epi8(low, high), _mm256_unpackhi_epi8(low, high), _mm256_setzero_si256());
    [
        _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, a)),
        _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, a)),
        _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b)),
        _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b)),
    ]
}

/// 2^(e - 127) of 32 bytes e.
#[inline(always)]
unsafe fn powers(e: Bits) -> [Floats; 4] {
    // The byte from bit 23 of a float on: from bit 7 of its upper half on.
    let low = _mm256_and_si256(_mm256_slli_epi16::<7>(e), _mm256_set1_epi8(0x80u8 as i8));
    floats(low, _mm256_and_si256(_mm256_srli_epi16::<1>(e), _mm256_set1_epi8(0x7f)))
}

/// The exponents of half t's rows: those of the low halves, then of the high ones.
#[inline(always)]
unsafe fn exponents(unit: *const u8, t: usize) -> [Bits; 2] {
    [at(unit.add(32 * t)), at(unit.add(64 + 32 * t))]
}

/// `columns::product`, whose sizes are asked for there.
///
/// # Safety
/// The processor has AVX2, FMA and F16C, and the sizes are right.
pub unsafe fn product(turned: *const u8, units: usize, xs: &[&[f32]], seen: &[&[u32]], ys: &mut [&mut [f32]]) {
    if !(seen.iter().all(|s| s[units] == 1) && walk::<true>(turned, units, xs, seen, ys)) {
        walk::<false>(turned, units, xs, seen, ys);
    }
}

/// `IN_UNITS`: the sums are in the units of each block's factor, and the columns whose input is 0 are left out. False: an exponent was met that such
/// sums do not take, and `ys` is as it was.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn walk<const IN_UNITS: bool>(turned: *const u8, units: usize, xs: &[&[f32]], seen: &[&[u32]], ys: &mut [&mut [f32]]) -> bool {
    let zero = _mm256_setzero_ps();
    let levels = LEVEL_BYTES.each_ref().map(|t| _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr().cast())));
    let low = _mm256_set1_epi8(15);
    // Not zeroed: every sum is written before it is read.
    let mut sums = MaybeUninit::<[[[[Floats; K]; 2]; 32]; MOST]>::uninit();
    let sums = &mut *sums.as_mut_ptr();
    sums[..xs.len()].iter_mut().for_each(|s| s[units.min(32)..].fill([[zero; K]; 2]));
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
    let both = |a: [Floats; 4], b: [Floats; 4]| [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
    let mut strange = _mm256_setzero_si256();
    for sum in 0..units.min(32) {
        for t in 0..2 {
            let mut acc = [[zero; K]; MOST];
            for (turn, u) in (sum..units).step_by(32).enumerate() {
                if t == 0 {
                    ahead(sum, turn);
                }
                let unit = turned.add(u * UNIT);
                let e = exponents(unit, t);
                let mut factors = [zero; K];
                if IN_UNITS {
                    let [least, most] = EXPONENTS;
                    for e in e {
                        let above = _mm256_sub_epi8(e, _mm256_set1_epi8(least as i8));
                        strange = _mm256_or_si256(strange, _mm256_subs_epu8(above, _mm256_set1_epi8((most - least) as i8)));
                    }
                    if turn > 0 {
                        let before = exponents(unit.sub(32 * UNIT), t);
                        let up = |h: usize| powers(_mm256_add_epi8(_mm256_sub_epi8(before[h], e[h]), _mm256_set1_epi8(127)));
                        let up = both(up(0), up(1));
                        for acc in &mut acc[..xs.len()] {
                            eight_times!(k => { acc[k] = _mm256_mul_ps(acc[k], up[k]); });
                        }
                    }
                } else {
                    let own = |h: usize| powers(_mm256_sub_epi8(e[h], _mm256_set1_epi8(1)));
                    factors = both(own(0), own(1));
                }
                for v in 0..xs.len() {
                    let (mut some, mut s) = (if IN_UNITS { *seen.get_unchecked(v).get_unchecked(u) } else { !0 }, acc[v]);
                    while some != 0 {
                        let i = some.trailing_zeros() as usize;
                        some &= some - 1;
                        let (codes, x) = (at(unit.add(LINE + 64 * i + 32 * t)), _mm256_broadcast_ss(xs.get_unchecked(v).get_unchecked(32 * u + i)));
                        let level = |q: Bits| floats(_mm256_shuffle_epi8(levels[0], q), _mm256_shuffle_epi8(levels[1], q));
                        let w = both(level(_mm256_and_si256(codes, low)), level(_mm256_and_si256(_mm256_srli_epi16::<4>(codes), low)));
                        eight_times!(k => { s[k] = _mm256_fmadd_ps(if IN_UNITS { w[k] } else { _mm256_mul_ps(w[k], factors[k]) }, x, s[k]); });
                    }
                    acc[v] = s;
                }
            }
            let last = exponents(turned.add((sum + (units - 1 - sum) / 32 * 32) * UNIT), t);
            let own = |h: usize| powers(_mm256_sub_epi8(last[h], _mm256_set1_epi8(1)));
            let own = both(own(0), own(1));
            for v in 0..xs.len() {
                eight_times!(k => { sums[v][sum][t][k] = if IN_UNITS { _mm256_mul_ps(acc[v][k], own[k]) } else { acc[v][k] }; });
            }
        }
    }
    if IN_UNITS && _mm256_testz_si256(strange, strange) == 0 {
        return false;
    }
    // `nemo_kernels::halve`, eight rows at a time, and the rows in their order again.
    for (y, s) in ys.iter_mut().zip(sums) {
        for half in [16, 8, 4, 2, 1] {
            for i in 0..half {
                for t in 0..2 {
                    eight_times!(k => { s[i][t][k] = _mm256_add_ps(s[i][t][k], s[i + half][t][k]); });
                }
            }
        }
        for t in 0..2 {
            for h in 0..2 {
                let (v, y) = (&s[0][t][4 * h..], y.as_mut_ptr().add(64 * h + 32 * t));
                for pair in 0..2 {
                    let (a, b) = (v[2 * pair], v[2 * pair + 1]);
                    _mm256_storeu_ps(y.add(8 * pair), _mm256_permute2f128_ps::<0x20>(a, b));
                    _mm256_storeu_ps(y.add(16 + 8 * pair), _mm256_permute2f128_ps::<0x31>(a, b));
                }
            }
        }
    }
    true
}

/// `columns::turn`, whose sizes are asked for there.
///
/// # Safety
/// The processor has AVX2, and the sizes are right.
#[target_feature(enable = "avx2")]
pub unsafe fn turn(from: *const u8, units: usize, out: *mut u8) -> bool {
    let low = _mm_set1_epi8(15);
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
        for r in (0..64).step_by(16) {
            let (a, b) = (transposed(row(r).add(1), 17 * units), transposed(row(64 + r).add(1), 17 * units));
            for j in 0..16 {
                let first = _mm_or_si128(_mm_and_si128(a[j], low), _mm_slli_epi16::<4>(_mm_and_si128(b[j], low)));
                let second = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(a[j]), low), _mm_andnot_si128(low, b[j]));
                _mm_storeu_si128(out.add(LINE + 64 * j + r).cast(), first);
                _mm_storeu_si128(out.add(LINE + 64 * (16 + j) + r).cast(), second);
            }
        }
    }
    least >= 2 && most <= 254
}

/// The codes of the unit's rows, 16 bytes each, to `to`, `step` bytes from one to the next.
#[inline(always)]
unsafe fn unit_back(unit: *const u8, to: *mut u8, step: usize) {
    let low = _mm_set1_epi8(15);
    for r in (0..64).step_by(16) {
        let (mut a, mut b) = ([_mm_setzero_si128(); 16], [_mm_setzero_si128(); 16]);
        for j in 0..16 {
            let line = |i: usize| _mm_loadu_si128(unit.add(LINE + 64 * i + r).cast());
            let (first, second) = (line(j), line(16 + j));
            a[j] = _mm_or_si128(_mm_and_si128(first, low), _mm_slli_epi16::<4>(_mm_and_si128(second, low)));
            b[j] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(first), low), _mm_andnot_si128(low, second));
        }
        for (first, rows) in [(r, a), (64 + r, b)] {
            for (i, v) in transposed(rows.as_ptr().cast(), 16).into_iter().enumerate() {
                _mm_storeu_si128(to.add((first + i) * step).cast(), v);
            }
        }
    }
}

/// `columns::back`, in whole lines where that is all there is.
///
/// # Safety
/// The processor has AVX2, and as `columns::back`'s.
#[target_feature(enable = "avx2")]
pub unsafe fn back(turned: *const u8, units: usize, codes: *mut u8, exponents: *mut u8) {
    if units % 64 != 0 || codes as usize % 64 != 0 || exponents as usize % 64 != 0 {
        for u in 0..units {
            let from = turned.add(UNIT * u);
            (0..LINE).for_each(|r| *exponents.add(r * units + u) = *from.add(r));
            unit_back(from, codes.add(16 * u), 16 * units);
        }
        return;
    }
    // 32 units of every row, eight lines each, which go out one behind another; and the exponents of 64 units, a line a row.
    #[repr(align(64))]
    struct Held {
        _bytes: [u8; 512 * LINE],
    }
    let mut held = MaybeUninit::<Held>::uninit();
    let held = held.as_mut_ptr().cast::<u8>();
    let send = |from: *const u8, to: *mut u8, bytes: usize| (0..bytes).step_by(32).for_each(|i| _mm256_stream_si256(to.add(i).cast(), _mm256_load_si256(from.add(i).cast())));
    for first in (0..units).step_by(32) {
        for k in 0..32 {
            unit_back(turned.add(UNIT * (first + k)), held.add(16 * k), 512);
        }
        (0..LINE).for_each(|r| send(held.add(512 * r), codes.add(16 * (r * units + first)), 512));
    }
    for first in (0..units).step_by(64) {
        for (k, r) in (0..64).step_by(16).flat_map(|k| (0..LINE).step_by(16).map(move |r| (k, r))) {
            for (i, v) in transposed(turned.add(UNIT * (first + k) + r), UNIT).into_iter().enumerate() {
                _mm_store_si128(held.add(64 * (r + i) + k).cast(), v);
            }
        }
        (0..LINE).for_each(|r| send(held.add(64 * r), exponents.add(r * units + first), 64));
    }
    _mm_sfence();
}
