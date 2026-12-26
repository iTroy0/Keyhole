//! The functions a pass of NemoChonk-Nano is made of, each a fixed list of 32-bit operations: 1/y, a/y, 1/sqrt, the
//! exponential, a decay, sigmoid, silu, softplus and the experts' activation, (max(0, 16 tanh(v / 16)))^2.
//!
//! Vulkan leaves a driver to make `exp`, `tanh`, `sqrt` and a division as it likes, within loose bounds, and a C library's
//! differ again. An expert has to give the same numbers in VRAM and in RAM, and a text the same tokens after a driver's
//! update, so the GPU's text (`wgsl`) and the CPU's code are the same operations line for line: `+`, `-`, `*`, a multiply
//! and add rounded once, minimum, maximum, comparisons, and operations on the bits. What the CPU computes by the thousand
//! (1/y, the exponential, phi) stands here for 16 and for 8 numbers at a time as well, again the same operations.
//!
//! The largest errors against 64-bit values, in units in the last place: 1/y 0.66, a/y 0.50, 1/sqrt 1.00, exp 0.99,
//! sigmoid 2.43, silu 2.22, softplus 2.64, phi 3.34. The polynomials are those of Cephes' `expf` and `tanhf`.
//!
//! Two of them return 0 below a cut, for one reason: a number below 1.2e-38 may be kept by one processor and taken for 0
//! by another. `fade` is 0 below -41, where the true value is below 1.6e-18 of a number between 0 and 1. `phi` is 0 up to
//! 2^-29, where the true value is below 3.5e-18; above it, times the smallest weight of the file, it is a normal number.

use crate::simd::{simd, Simd};
use std::arch::x86_64::*;
use std::sync::LazyLock;

/// 1/ln 2, and ln 2 in two parts, the first with few enough bits that a whole number times it is exact.
const LOG2_E: f32 = std::f32::consts::LOG2_E;
const LN2_HIGH: f32 = 0.693359375;
const LN2_LOW: f32 = 2.12194440e-4; // to be added: ln 2 = LN2_HIGH - LN2_LOW
/// 1.5 x 2^23: added to a number and taken off again it leaves the nearest whole number.
const WHOLE: f32 = 12582912.0;
/// e^r for |r| <= ln 2 / 2, from r^7's factor down to r^2's.
const EXP: [f32; 6] = [1.9875691500e-4, 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1];
/// tanh(u) for u < 0.625, from u^11's factor down to u^3's.
const TANH: [f32; 5] = [-5.70498872745e-3, 2.06390887954e-2, -5.37397155531e-2, 1.33314422036e-1, -3.33332819422e-1];
/// ln((1 + s) / (1 - s)) = 2 s (1 + s^2 / 3 + s^4 / 5 + ...), from the last factor down to the first.
const LOG: [f32; 7] = [1.0 / 15.0, 1.0 / 13.0, 1.0 / 11.0, 1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0];
/// The first guesses of 1/y and 1/sqrt(x) from their bits.
const RECIP: u32 = 0x7EF1_27EA;
const RSQRT: u32 = 0x5F37_59DF;
/// Up to here `phi` is 0: 2^-29.
const PHI_CUT: f32 = f32::from_bits((127 - 29) << 23);

/// a * b + c, rounded once.
fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// 1 / y for y from 2^-60 to 2^126.
pub fn recip(y: f32) -> f32 {
    let mut g = f32::from_bits(RECIP.wrapping_sub(y.to_bits()));
    for _ in 0..3 {
        g = fma(g, fma(-y, g, 1.0), g);
    }
    g
}

/// a / y for y as `recip` takes it.
pub fn div(a: f32, y: f32) -> f32 {
    let g = recip(y);
    let q = a * g;
    fma(fma(-y, q, a), g, q)
}

/// 1 / sqrt(x) for x from 2^-100 to 2^100.
pub fn rsqrt(x: f32) -> f32 {
    let mut g = f32::from_bits(RSQRT.wrapping_sub(x.to_bits() >> 1));
    for _ in 0..3 {
        g = fma(g * 0.5, fma(-(x * g), g, 1.0), g);
    }
    g
}

/// e^x for x from -87 to 80, without a look at its bounds.
fn exp_within(x: f32) -> f32 {
    let n = fma(x, LOG2_E, WHOLE) - WHOLE;
    let r = fma(n, LN2_LOW, fma(n, -LN2_HIGH, x));
    let mut e = EXP[0];
    for k in &EXP[1..] {
        e = fma(e, r, *k);
    }
    e = fma(e, r * r, r) + 1.0;
    f32::from_bits(e.to_bits().wrapping_add(((n as i32) << 23) as u32))
}

/// e^x; 0 below -87, e^80 above 80.
pub fn exp(x: f32) -> f32 {
    let e = exp_within(x.max(-87.0).min(80.0));
    if x < -87.0 { 0.0 } else { e }
}

/// e^x for a decay, x <= 0; 0 below -41.
pub fn fade(x: f32) -> f32 {
    if x < -41.0 { 0.0 } else { exp(x) }
}

/// 1 / (1 + e^-x).
pub fn sigmoid(x: f32) -> f32 {
    recip(1.0 + exp(-x))
}

/// x / (1 + e^-x).
pub fn silu(x: f32) -> f32 {
    div(x, 1.0 + exp(-x))
}

/// ln(1 + e^x), right far below 0 too, where 1 + e^x is 1 in 32 bits.
pub fn softplus(x: f32) -> f32 {
    let y = exp(-x.abs());
    let s = div(y, 2.0 + y);
    let q = s * s;
    let mut p = LOG[0];
    for k in &LOG[1..] {
        p = fma(p, q, *k);
    }
    let two = s + s;
    let l = fma(two * q, p, two);
    if x > 20.0 { x } else { x.max(0.0) + l }
}

/// (max(0, 16 tanh(v / 16)))^2, the activation of every feed-forward part.
pub fn phi(v: f32) -> f32 {
    let u = v.min(152.0) * 0.0625;
    let t = if u < 0.625 {
        let z = u * u;
        let mut p = TANH[0];
        for k in &TANH[1..] {
            p = fma(p, z, *k);
        }
        fma(p * z, u, u)
    } else {
        fma(-2.0, recip(exp_within(u + u) + 1.0), 1.0)
    };
    let a = 16.0 * t;
    if v > PHI_CUT { a * a } else { 0.0 }
}

/// `phi` of every number of `v`, by the processor's best vectors.
pub fn phi_all(v: &mut [f32]) {
    phi_by(simd(), v)
}

/// `phi_all` by one path, which the processor has.
pub(crate) fn phi_by(path: Simd, v: &mut [f32]) {
    #[target_feature(enable = "avx512f")]
    fn sixteens(v: &mut [f32]) -> usize {
        let whole = v.as_chunks_mut::<16>().0;
        for x in whole.iter_mut() {
            // Safety: 16 numbers are read and written, where they stand.
            unsafe { _mm512_storeu_ps(x.as_mut_ptr(), phi16(_mm512_loadu_ps(x.as_ptr()))) }
        }
        16 * whole.len()
    }
    #[target_feature(enable = "avx2,fma")]
    fn eights(v: &mut [f32]) -> usize {
        let whole = v.as_chunks_mut::<8>().0;
        for x in whole.iter_mut() {
            // Safety: 8 numbers are read and written, where they stand.
            unsafe { _mm256_storeu_ps(x.as_mut_ptr(), phi8(_mm256_loadu_ps(x.as_ptr()))) }
        }
        8 * whole.len()
    }
    // Safety: the processor has what each path is compiled for.
    let done = match path {
        Simd::Avx512 => unsafe { sixteens(v) },
        Simd::Avx2 => unsafe { eights(v) },
        Simd::Scalar => 0,
    };
    v[done..].iter_mut().for_each(|v| *v = phi(*v));
}

/// `recip` of 16 numbers.
#[target_feature(enable = "avx512f")]
#[inline]
pub fn recip16(y: __m512) -> __m512 {
    let one = _mm512_set1_ps(1.0);
    let mut g = _mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(RECIP as i32), _mm512_castps_si512(y)));
    for _ in 0..3 {
        g = _mm512_fmadd_ps(g, _mm512_fnmadd_ps(y, g, one), g);
    }
    g
}

/// `exp_within` of 16 numbers.
#[target_feature(enable = "avx512f")]
#[inline]
fn exp_within16(x: __m512) -> __m512 {
    let whole = _mm512_set1_ps(WHOLE);
    let n = _mm512_sub_ps(_mm512_fmadd_ps(x, _mm512_set1_ps(LOG2_E), whole), whole);
    let r = _mm512_fmadd_ps(n, _mm512_set1_ps(LN2_LOW), _mm512_fnmadd_ps(n, _mm512_set1_ps(LN2_HIGH), x));
    let mut e = _mm512_set1_ps(EXP[0]);
    for k in &EXP[1..] {
        e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(*k));
    }
    e = _mm512_add_ps(_mm512_fmadd_ps(e, _mm512_mul_ps(r, r), r), _mm512_set1_ps(1.0));
    _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(e), _mm512_slli_epi32::<23>(_mm512_cvttps_epi32(n))))
}

/// `exp` of 16 numbers.
#[target_feature(enable = "avx512f")]
#[inline]
pub fn exp16(x: __m512) -> __m512 {
    let low = _mm512_set1_ps(-87.0);
    let e = exp_within16(_mm512_min_ps(_mm512_max_ps(x, low), _mm512_set1_ps(80.0)));
    _mm512_mask_mov_ps(e, _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, low), _mm512_setzero_ps())
}

/// `phi` of 16 numbers.
#[target_feature(enable = "avx512f")]
#[inline]
pub fn phi16(v: __m512) -> __m512 {
    let u = _mm512_mul_ps(_mm512_min_ps(v, _mm512_set1_ps(152.0)), _mm512_set1_ps(0.0625));
    let z = _mm512_mul_ps(u, u);
    let mut p = _mm512_set1_ps(TANH[0]);
    for k in &TANH[1..] {
        p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(*k));
    }
    let near = _mm512_fmadd_ps(_mm512_mul_ps(p, z), u, u);
    let one = _mm512_set1_ps(1.0);
    let far = _mm512_fmadd_ps(_mm512_set1_ps(-2.0), recip16(_mm512_add_ps(exp_within16(_mm512_add_ps(u, u)), one)), one);
    let t = _mm512_mask_mov_ps(far, _mm512_cmp_ps_mask::<_CMP_LT_OQ>(u, _mm512_set1_ps(0.625)), near);
    let a = _mm512_mul_ps(_mm512_set1_ps(16.0), t);
    _mm512_maskz_mul_ps(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(v, _mm512_set1_ps(PHI_CUT)), a, a)
}

/// `recip` of 8 numbers.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub fn recip8(y: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    let mut g = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(RECIP as i32), _mm256_castps_si256(y)));
    for _ in 0..3 {
        g = _mm256_fmadd_ps(g, _mm256_fnmadd_ps(y, g, one), g);
    }
    g
}

/// `exp_within` of 8 numbers.
#[target_feature(enable = "avx2,fma")]
#[inline]
fn exp_within8(x: __m256) -> __m256 {
    let whole = _mm256_set1_ps(WHOLE);
    let n = _mm256_sub_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(LOG2_E), whole), whole);
    let r = _mm256_fmadd_ps(n, _mm256_set1_ps(LN2_LOW), _mm256_fnmadd_ps(n, _mm256_set1_ps(LN2_HIGH), x));
    let mut e = _mm256_set1_ps(EXP[0]);
    for k in &EXP[1..] {
        e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(*k));
    }
    e = _mm256_add_ps(_mm256_fmadd_ps(e, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0));
    _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(e), _mm256_slli_epi32::<23>(_mm256_cvttps_epi32(n))))
}

/// `exp` of 8 numbers.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub fn exp8(x: __m256) -> __m256 {
    let low = _mm256_set1_ps(-87.0);
    let e = exp_within8(_mm256_min_ps(_mm256_max_ps(x, low), _mm256_set1_ps(80.0)));
    _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(x, low), e)
}

/// `phi` of 8 numbers.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub fn phi8(v: __m256) -> __m256 {
    let u = _mm256_mul_ps(_mm256_min_ps(v, _mm256_set1_ps(152.0)), _mm256_set1_ps(0.0625));
    let z = _mm256_mul_ps(u, u);
    let mut p = _mm256_set1_ps(TANH[0]);
    for k in &TANH[1..] {
        p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(*k));
    }
    let near = _mm256_fmadd_ps(_mm256_mul_ps(p, z), u, u);
    let one = _mm256_set1_ps(1.0);
    let far = _mm256_fmadd_ps(_mm256_set1_ps(-2.0), recip8(_mm256_add_ps(exp_within8(_mm256_add_ps(u, u)), one)), one);
    let t = _mm256_blendv_ps(far, near, _mm256_cmp_ps::<_CMP_LT_OQ>(u, _mm256_set1_ps(0.625)));
    let a = _mm256_mul_ps(_mm256_set1_ps(16.0), t);
    _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, _mm256_set1_ps(PHI_CUT)), _mm256_mul_ps(a, a))
}

/// A number as WGSL reads it without rounding: a hexadecimal float.
pub fn hex(v: f32) -> String {
    let bits = v.to_bits();
    let (sign, exponent, fraction) = (if bits >> 31 == 1 { "-" } else { "" }, (bits >> 23 & 255) as i32, bits & 0x7f_ffff);
    match exponent {
        0 if fraction == 0 => format!("{sign}0.0f"),
        1..=254 => format!("{sign}0x1.{:06x}p{}f", fraction << 1, exponent - 127),
        _ => panic!("{v} does not stand in a kernel's text"),
    }
}

/// `recip_`, `div_`, `rsqrt_`, `exp_`, `fade_`, `sigmoid_`, `silu_`, `softplus_` and `phi_`, the functions above statement by
/// statement, and `add_`, `mul_`, `add4_` and `mul4_`: a sum and a product outside a fused multiply-add are written with
/// these, so that there is one place to mend where a driver regroups them.
pub fn wgsl() -> &'static str {
    static TEXT: LazyLock<String> = LazyLock::new(|| {
        let mut text = WGSL.to_string();
        for (name, list) in [("EXP", &EXP[..]), ("TANH", &TANH[..]), ("LOG", &LOG[..])] {
            for (i, v) in list.iter().enumerate() {
                text = text.replace(&format!("#{name}{i}#"), &hex(*v));
            }
        }
        for (name, v) in [("LOG2_E", LOG2_E), ("LN2_HIGH", LN2_HIGH), ("LN2_LOW", LN2_LOW), ("WHOLE", WHOLE), ("PHI_CUT", PHI_CUT)] {
            text = text.replace(&format!("#{name}#"), &hex(v));
        }
        text = text.replace("#RECIP#", &format!("{RECIP}u")).replace("#RSQRT#", &format!("{RSQRT}u"));
        assert!(!text.contains('#'), "every constant has its number");
        text
    });
    &TEXT
}

const WGSL: &str = r"
fn add_(a: f32, b: f32) -> f32 { return a + b; }
fn mul_(a: f32, b: f32) -> f32 { return a * b; }
fn add4_(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> { return a + b; }
fn mul4_(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> { return a * b; }

fn recip_(y: f32) -> f32 {
    var g = bitcast<f32>(#RECIP# - bitcast<u32>(y));
    g = fma(g, fma(-y, g, 1.0), g);
    g = fma(g, fma(-y, g, 1.0), g);
    g = fma(g, fma(-y, g, 1.0), g);
    return g;
}

fn div_(a: f32, y: f32) -> f32 {
    let g = recip_(y);
    let q = mul_(a, g);
    return fma(fma(-y, q, a), g, q);
}

fn rsqrt_(x: f32) -> f32 {
    var g = bitcast<f32>(#RSQRT# - (bitcast<u32>(x) >> 1u));
    g = fma(mul_(g, 0.5), fma(-mul_(x, g), g, 1.0), g);
    g = fma(mul_(g, 0.5), fma(-mul_(x, g), g, 1.0), g);
    g = fma(mul_(g, 0.5), fma(-mul_(x, g), g, 1.0), g);
    return g;
}

fn exp_within_(x: f32) -> f32 {
    let n = add_(fma(x, #LOG2_E#, #WHOLE#), -#WHOLE#);
    let r = fma(n, #LN2_LOW#, fma(n, -#LN2_HIGH#, x));
    var e = #EXP0#;
    e = fma(e, r, #EXP1#);
    e = fma(e, r, #EXP2#);
    e = fma(e, r, #EXP3#);
    e = fma(e, r, #EXP4#);
    e = fma(e, r, #EXP5#);
    e = add_(fma(e, mul_(r, r), r), 1.0);
    return bitcast<f32>(bitcast<u32>(e) + (bitcast<u32>(i32(n)) << 23u));
}

fn exp_(x: f32) -> f32 {
    let e = exp_within_(min(max(x, -87.0), 80.0));
    return select(e, 0.0, x < -87.0);
}

fn fade_(x: f32) -> f32 { return select(exp_(x), 0.0, x < -41.0); }
fn sigmoid_(x: f32) -> f32 { return recip_(add_(1.0, exp_(-x))); }
fn silu_(x: f32) -> f32 { return div_(x, add_(1.0, exp_(-x))); }

fn softplus_(x: f32) -> f32 {
    let y = exp_(-abs(x));
    let s = div_(y, add_(2.0, y));
    let q = mul_(s, s);
    var p = #LOG0#;
    p = fma(p, q, #LOG1#);
    p = fma(p, q, #LOG2#);
    p = fma(p, q, #LOG3#);
    p = fma(p, q, #LOG4#);
    p = fma(p, q, #LOG5#);
    p = fma(p, q, #LOG6#);
    let two = add_(s, s);
    let l = fma(mul_(two, q), p, two);
    return select(add_(max(x, 0.0), l), x, x > 20.0);
}

fn phi_(v: f32) -> f32 {
    let u = mul_(min(v, 152.0), 0.0625);
    var t: f32;
    if (u < 0.625) {
        let z = mul_(u, u);
        var p = #TANH0#;
        p = fma(p, z, #TANH1#);
        p = fma(p, z, #TANH2#);
        p = fma(p, z, #TANH3#);
        p = fma(p, z, #TANH4#);
        t = fma(mul_(p, z), u, u);
    } else {
        t = fma(-2.0, recip_(add_(exp_within_(add_(u, u)), 1.0)), 1.0);
    }
    let a = mul_(16.0, t);
    return select(0.0, mul_(a, a), v > #PHI_CUT#);
}
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hexadecimal_float_is_the_number() {
        for (v, text) in [(1.0f32, "0x1.000000p0f"), (-0.75, "-0x1.800000p-1f"), (0.0, "0.0f"), (12582912.0, "0x1.800000p23f"), (PHI_CUT, "0x1.000000p-29f"), (1e-5, "0x1.4f8b58p-17f")] {
            assert_eq!(hex(v), text);
        }
    }

    #[test]
    fn values_known_beforehand() {
        assert_eq!((exp(0.0), exp(-88.0), fade(-41.5), phi(-3.0), phi(1e-10)), (1.0, 0.0, 0.0, 0.0, 0.0));
        assert_eq!((recip(4.0), rsqrt(16.0), div(1.0, 8.0), sigmoid(0.0), silu(0.0)), (0.25, 0.25, 0.125, 0.5, 0.0));
        assert_eq!(phi(1e9), 256.0); // the most a hidden value can be
        assert!((softplus(-19.1) as f64 / (-19.1f32 as f64).exp().ln_1p() - 1.0).abs() < 1e-6, "ln(1 + e^x) is not 0 there");
    }

    /// 16 and 8 at a time are one at a time, bit for bit: four million numbers of the sizes a pass has, two million of any
    /// bits at all, and every seam with its neighbours. (1/y is asked for the numbers it is made for.)
    #[test]
    fn many_at_a_time_give_the_bits_of_one() {
        use crate::nemo_kernels::{fast, testing};
        #[target_feature(enable = "avx512f")]
        fn by16(f: usize, x: &[f32; 16]) -> [f32; 16] {
            // Safety: 16 numbers are read and as many written.
            unsafe {
                let (x, mut y) = (_mm512_loadu_ps(x.as_ptr()), [0f32; 16]);
                _mm512_storeu_ps(y.as_mut_ptr(), [exp16(x), recip16(x), phi16(x)][f]);
                y
            }
        }
        #[target_feature(enable = "avx2,fma")]
        fn by8(f: usize, x: &[f32; 16]) -> [f32; 16] {
            let mut y = [0f32; 16];
            for at in [0, 8] {
                // Safety: 8 numbers of 16 are read and as many written.
                unsafe {
                    let x = _mm256_loadu_ps(x.as_ptr().add(at));
                    _mm256_storeu_ps(y.as_mut_ptr().add(at), [exp8(x), recip8(x), phi8(x)][f]);
                }
            }
            y
        }
        let mut inputs: Vec<f32> = [1e-9f32, 1e-4, 1e-2, 0.1, 1.0, 10.0, 60.0, 200.0].iter().enumerate().flat_map(|(i, size)| testing::numbers(i as u64 + 1, 1 << 19, *size)).collect();
        let mut word = 1u64;
        inputs.extend((0..1 << 21).map(|_| {
            word = word.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            f32::from_bits((word >> 32) as u32)
        }));
        for seam in [0.0f32, 10.0, 41.0, 80.0, 87.0, 152.0, PHI_CUT, f32::MIN_POSITIVE, 1e-45, f32::MAX, f32::INFINITY, f32::NAN, 2f32.powi(-60), 2f32.powi(126)] {
            for near in seam.to_bits().saturating_sub(8)..=seam.to_bits().saturating_add(8) {
                inputs.extend([f32::from_bits(near), -f32::from_bits(near)]);
            }
        }
        inputs.resize(inputs.len().next_multiple_of(16), 1.0);
        for (f, one) in [exp, recip, phi].into_iter().enumerate() {
            for x in inputs.as_chunks::<16>().0 {
                let x = if f == 1 { x.map(|v| if v.abs() >= 2f32.powi(-60) && v.abs() <= 2f32.powi(126) { v.abs() } else { 3.0 }) } else { *x };
                let want = fast(|| x.map(one)).map(f32::to_bits);
                // Safety: only what the processor has is run.
                if simd() >= Simd::Avx2 {
                    assert_eq!(unsafe { by8(f, &x) }.map(f32::to_bits), want, "function {f} of {x:?}, 8 at a time");
                }
                if simd() >= Simd::Avx512 {
                    assert_eq!(unsafe { by16(f, &x) }.map(f32::to_bits), want, "function {f} of {x:?}, 16 at a time");
                }
            }
        }
        for length in [0, 1, 7, 8, 15, 16, 17, 344] {
            let mut v = testing::numbers(9, length, 20.0);
            let want: Vec<f32> = v.iter().map(|v| phi(*v)).collect();
            phi_all(&mut v);
            assert_eq!(v, want);
        }
    }

    /// Every function on numbers of the sizes a pass has, and at its seams: the card's bits are the CPU's.
    #[test]
    fn the_card_computes_the_same_bits() {
        use crate::nemo_kernels::{Access, Bound, Kernel, POS, Pos, testing};
        const FUNCTIONS: [(&str, fn(f32) -> f32); 9] = [
            ("exp_(v)", exp),
            ("fade_(-abs(v))", |v| fade(-v.abs())),
            ("sigmoid_(v)", sigmoid),
            ("silu_(v)", silu),
            ("softplus_(v)", softplus),
            ("phi_(v)", phi),
            ("recip_(add_(abs(v), 0x1.0p-20f))", |v| recip(v.abs() + 2f32.powi(-20))),
            ("rsqrt_(fma(v, v, 0x1.0p-40f))", |v| rsqrt(v.mul_add(v, 2f32.powi(-40)))),
            ("div_(v, add_(abs(v), 3.0))", |v| div(v, v.abs() + 3.0)),
        ];
        let body: String = FUNCTIONS.iter().enumerate().map(|(i, (f, _))| format!("    y[{}u * at + {i}u] = {f};\n", FUNCTIONS.len())).collect();
        let text = format!(
            "{POS}{}@group(0) @binding(1) var<storage, read> x: array<f32>;\n@group(0) @binding(2) var<storage, read_write> y: array<f32>;\n\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n    let at = id.x;\n    let v = x[at];\n{body}}}\n",
            wgsl()
        );
        let twin = |b: &Bound, _: [u32; 3]| {
            // Safety: this thread alone writes.
            let y = unsafe { b.f32s_mut(2, 0..b.f32s(1).len() * FUNCTIONS.len()) };
            for (v, y) in b.f32s(1).iter().zip(y.chunks_exact_mut(FUNCTIONS.len())) {
                FUNCTIONS.iter().zip(y).for_each(|((_, f), y)| *y = f(*v));
            }
        };
        let kernel = Kernel { name: "functions".into(), text, constants: vec![], access: vec![Access::Uniform, Access::Read, Access::Write], twin: std::sync::Arc::new(twin) };
        testing::text_is_sound(&kernel);
        let mut inputs: Vec<f32> = [1e-9f32, 1e-6, 1e-3, 0.1, 1.0, 10.0, 60.0].iter().enumerate().flat_map(|(i, size)| testing::numbers(i as u64 + 1, 1 << 16, *size)).collect();
        for seam in [0.0, -0.0, 10.0, 20.0, 41.0, 80.0, 87.0, 152.0, 155.0, 1e30, PHI_CUT] {
            inputs.extend([seam, -seam, f32::from_bits(seam.to_bits() + 1), -f32::from_bits(seam.to_bits() + 1)]);
        }
        inputs.resize(inputs.len().div_ceil(64) * 64, 0.5);
        let groups = [inputs.len() as u32 / 64, 1, 1];
        let room = testing::Room::new(Pos::default(), [testing::floats(&inputs), vec![0; inputs.len() * FUNCTIONS.len()]]);
        testing::same_on_the_card(&kernel, &room, groups);
    }
}
