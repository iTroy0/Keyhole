//! The definition: a weight's number, and order U one operation after another.

use super::{Kind, Matrix};
use std::ops::Range;

/// MXFP4's sixteen levels.
pub const LEVELS: [f32; 16] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0];

/// The 32 weights of unit `u` of row `row`, exact.
pub fn unit(m: &Matrix, row: usize, u: usize) -> [f32; 32] {
    let at = row * (m.cols / 32) + u;
    if let Kind::Kq(kq) = m.kind {
        // As ggml's dequantize_row gives them: a product of a half float and small whole numbers is exact in 32 bits, and Q4_K's
        // difference of two such is rounded once.
        let mut block = [0f32; 256];
        kq.dequantize(m.block(at / 8, &mut [0; 256]), &mut block);
        return std::array::from_fn(|i| block[at % 8 * 32 + i]);
    }
    let codes = &m.codes[at * m.code_step..][..m.kind.unit().0];
    let head = &m.heads[at * m.head_step..];
    std::array::from_fn(|i| match m.kind {
        Kind::Mxfp4 => {
            let code = codes[i % 16] >> (4 * (i / 16)) & 15;
            // An exponent of 0, which no sound block has (`sound`), goes round: its product means nothing, and is no reason to end.
            LEVELS[code as usize] * f32::from_bits((head[0] as u32).wrapping_sub(1) << 23)
        }
        Kind::Q8 => half(u16::from_le_bytes([head[0], head[1]])) * codes[i] as i8 as f32,
        Kind::Bf16 => f32::from_bits((u16::from_le_bytes([codes[2 * i], codes[2 * i + 1]]) as u32) << 16),
        Kind::F32 => f32::from_le_bytes([codes[4 * i], codes[4 * i + 1], codes[4 * i + 2], codes[4 * i + 3]]),
        Kind::Kq(_) => unreachable!("answered above"),
    })
}

/// A half float as a float, exact.
pub fn half(h: u16) -> f32 {
    let (sign, exponent, fraction) = ((h as u32 & 0x8000) << 16, h as u32 >> 10 & 31, h as u32 & 1023);
    match exponent {
        0 => (fraction as f32 * 2f32.powi(-24)).copysign(f32::from_bits(sign | 1.0f32.to_bits())),
        31 => f32::from_bits(sign | 0x7f80_0000 | fraction << 13),
        _ => f32::from_bits(sign | (exponent + 112) << 23 | fraction << 13),
    }
}

/// y = the rows `rows` of the matrix times x.
pub fn product(m: &Matrix, rows: Range<usize>, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == m.cols && y.len() == rows.len());
    for (row, y) in rows.zip(y) {
        let mut sums = [0f32; 32];
        let mut add = |u: usize, unit: &[f32]| {
            let s = &mut sums[u % 32];
            unit.iter().zip(&x[32 * u..]).for_each(|(w, x)| *s = w.mul_add(*x, *s));
        };
        if let Kind::Kq(kq) = m.kind {
            // `unit` for the eight units of a block at once.
            for b in 0..m.cols / 256 {
                let mut block = [0f32; 256];
                kq.dequantize(m.block(row * (m.cols / 256) + b, &mut [0; 256]), &mut block);
                block.chunks_exact(32).enumerate().for_each(|(u, unit)| add(8 * b + u, unit));
            }
        } else {
            (0..m.cols / 32).for_each(|u| add(u, &unit(m, row, u)));
        }
        *y = crate::nemo_kernels::halve(&mut sums);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_unit_of_each_kind_by_hand() {
        // MXFP4: exponent 129 is a factor of 2; byte 0 has code 7 (12) for weight 0 and code 9 (-1) for weight 16.
        let mut mx = [0u8; 17];
        (mx[0], mx[1], mx[16]) = (129, 0x97, 0x85); // the last byte: code 5 (6) for weight 15, code 8 (0) for weight 31
        let w = unit(&Matrix::stored(Kind::Mxfp4, 1, 32, &mx), 0, 0);
        assert_eq!((w[0], w[16], w[15], w[31], w[1]), (24.0, -2.0, 12.0, 0.0, 0.0));
        // Q8_0: 0.5 as a half float, codes 3 and -128.
        let mut q8 = [0u8; 34];
        (q8[1], q8[2], q8[33]) = (0x38, 3, 0x80);
        let w = unit(&Matrix::stored(Kind::Q8, 1, 32, &q8), 0, 0);
        assert_eq!((w[0], w[31]), (1.5, -64.0));
        let one: Vec<u8> = (0..32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        assert_eq!(unit(&Matrix::stored(Kind::F32, 1, 32, &one), 0, 0)[31], 31.0);
        let bf: Vec<u8> = (0..32).flat_map(|i| ((i as f32).to_bits() >> 16).to_le_bytes()[..2].to_vec()).collect();
        assert_eq!(unit(&Matrix::stored(Kind::Bf16, 1, 32, &bf), 0, 0)[31], 31.0);
    }

    #[test]
    fn a_half_float() {
        assert_eq!((half(0x3C00), half(0xC000), half(0x0001), half(0x8000).to_bits()), (1.0, -2.0, 2f32.powi(-24), 0x8000_0000));
    }

    #[test]
    fn stored_and_split_give_the_same() {
        let (rows, cols) = (3, 96);
        for kind in [Kind::Mxfp4, Kind::Q8] {
            let (code, head) = kind.unit();
            let units = rows * cols / 32;
            let stored: Vec<u8> = (0..units * (code + head)).map(|i| if i % (code + head) < head { [120 + (i / 17 % 7) as u8, 0x30][i % (code + head)] } else { (i * 37 % 251) as u8 }).collect();
            let mut split = vec![0u8; stored.len()];
            for u in 0..units {
                split[u * code..][..code].copy_from_slice(&stored[u * (code + head) + head..][..code]);
                split[units * code + u * head..][..head].copy_from_slice(&stored[u * (code + head)..][..head]);
            }
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 40.0) * 0.01).collect();
            let (mut a, mut b) = (vec![0f32; rows], vec![0f32; rows]);
            product(&Matrix::stored(kind, rows, cols, &stored), 0..rows, &x, &mut a);
            product(&Matrix::split(kind, rows, cols, &split), 0..rows, &x, &mut b);
            assert_eq!(a, b);
            assert!(a.iter().any(|v| *v != 0.0));
        }
    }
}
