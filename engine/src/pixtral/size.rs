//! From a picture's 8-bit pixels to what the encoder's first matrix takes, on the CPU: the size, the white ground, the
//! resize, the patches, and the table by which a patch's place turns its queries and keys.
//!
//! The resize is OpenCV's cubic one of four points (a = -0.75) in 32-bit floats: no wider for a smaller picture, not held
//! between 0 and 255, not rounded to 8 bits. That is what the model was trained on; a filter that looks better gives other rows.

use crate::lanes::Shared;

/// Pixels of a patch's side, and patches of a token's side.
pub const PATCH: usize = 14;
pub const MERGE: usize = 2;
/// Pixels of a token's side.
pub const UNIT: usize = PATCH * MERGE;
/// Numbers of a patch: red, green and blue of each pixel, a colour at a time. And with the zeros behind them that make a row of
/// whole units of 32.
pub const NUMBERS: usize = 3 * PATCH * PATCH;
pub const ROW: usize = NUMBERS.next_multiple_of(32);

/// Pixels of the longest side that the model was made for: a prompt is written by it before any file is read, and a file that says
/// another is refused (`vision::header`).
pub const LONGEST: usize = 1540;

/// The width and height a picture of `w` by `h` is resized to, whole tokens of `UNIT` pixels: the longer side first brought down to
/// `longest`, then each side rounded up; and where that is more than `cap` tokens, both sides brought down by one factor, and
/// the longer one cut where a thin strip is still over. No picture is too thin: 1 by 4,000 becomes 28 by 1,540.
pub fn target(w: usize, h: usize, longest: usize, cap: usize) -> (usize, usize) {
    let (mut w, mut h) = (w.max(1), h.max(1));
    let ratio = w.max(h) as f64 / longest as f64;
    if ratio > 1.0 {
        let down = |v: usize| ((v as f64 / ratio).round_ties_even() as usize).max(1);
        (w, h) = (down(w), down(h));
    }
    let (mut w2, mut h2) = (w.next_multiple_of(UNIT), h.next_multiple_of(UNIT));
    let most = cap.max(1) * UNIT * UNIT;
    if w2 * h2 > most {
        let beta = (h as f32 * w as f32 / most as f32).sqrt();
        let down = |v: usize| ((v as f32 / beta / UNIT as f32).floor() as usize * UNIT).max(UNIT);
        (w2, h2) = (down(w), down(h));
        if w2 * h2 > most {
            let rest = |other: usize| (most / other / UNIT * UNIT).max(UNIT);
            if w2 > h2 { w2 = rest(h2) } else { h2 = rest(w2) }
        }
    }
    (w2, h2)
}

/// RGBA laid on white, in place: [pixel][4] to [pixel][3]. In whole numbers, so that an opaque pixel stays itself.
pub fn on_white(mut rgba: Vec<u8>) -> Vec<u8> {
    let pixels = rgba.len() / 4;
    for p in 0..pixels {
        let a = rgba[4 * p + 3] as u32;
        for c in 0..3 {
            let t = rgba[4 * p + c] as u32 * a + 255 * (255 - a) + 128;
            rgba[3 * p + c] = ((t + (t >> 8)) >> 8) as u8;
        }
    }
    rgba.truncate(3 * pixels);
    rgba
}

/// For each of `out` places of a side the four source places, held inside the side of `n` pixels, and their weights.
fn taps(n: usize, out: usize) -> Vec<([usize; 4], [f32; 4])> {
    let scale = n as f64 / out as f64;
    (0..out)
        .map(|i| {
            let at = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let base = at.floor();
            let (x, a) = (at - base, -0.75f32);
            let y = 1.0 - x;
            let near = |x: f32| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            let (w0, w1, w2) = (a * x * y * y, near(x), near(y));
            (std::array::from_fn(|j| (base as i64 + j as i64 - 1).clamp(0, n as i64 - 1) as usize), [w0, w1, w2, 1.0 - w0 - w1 - w2])
        })
        .collect()
}

/// A picture's pixels [h][w][3] resized to `w2` by `h2`, divided by 255, less the colour's mean and divided by its deviation:
/// [h2][w2][3].
pub fn pixels(rgb: &[u8], [w, h]: [usize; 2], [w2, h2]: [usize; 2], mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    assert_eq!(rgb.len(), 3 * w * h);
    let (across, down) = (taps(w, w2), taps(h, h2));
    let mut out = vec![0f32; 3 * w2 * h2];
    let to = Shared(out.as_mut_ptr());
    crate::cpu::run(h2, &|row| {
        // Safety: a row of its own for each task.
        let out = unsafe { std::slice::from_raw_parts_mut(to.at(3 * w2 * row), 3 * w2) };
        if (w, h) == (w2, h2) {
            out.iter_mut().zip(&rgb[3 * w * row..]).for_each(|(o, &v)| *o = v as f32);
        } else {
            let (rows, weights) = &down[row];
            for (r, wr) in rows.iter().zip(weights) {
                let source = &rgb[3 * w * r..][..3 * w];
                for ((columns, wc), o) in across.iter().zip(out.chunks_exact_mut(3)) {
                    for (s, wc) in columns.iter().zip(wc) {
                        let by = wr * wc;
                        (0..3).for_each(|c| o[c] += source[3 * s + c] as f32 * by);
                    }
                }
            }
        }
        for o in out.chunks_exact_mut(3) {
            (0..3).for_each(|c| o[c] = (o[c] / 255.0 - mean[c]) / std[c]);
        }
    });
    out
}

/// The patches of such pixels, row by row: [patch][`ROW`], a patch's numbers by colour, row, column.
pub fn patches(pixels: &[f32], [w2, h2]: [usize; 2]) -> Vec<f32> {
    let across = w2 / PATCH;
    let mut out = vec![0f32; across * (h2 / PATCH) * ROW];
    for (p, patch) in out.chunks_exact_mut(ROW).enumerate() {
        for c in 0..3 {
            for y in 0..PATCH {
                let at = (p / across * PATCH + y) * w2 + p % across * PATCH;
                for x in 0..PATCH {
                    patch[(c * PATCH + y) * PATCH + x] = pixels[3 * (at + x) + c];
                }
            }
        }
    }
    out
}

/// How a patch in row r or column r turns a head of `head` numbers: [r][head], a cosine and a sine for each pair of neighbours. The
/// first half's angles are r base^(-4j / head), by which the row turns, the second's r base^(-(4j + 2) / head), by which the
/// column does. In 64 bits, then rounded to 32.
pub fn turns(places: usize, head: usize, base: f64) -> Vec<f32> {
    let step = |i: usize| base.powf(-((if i < head / 4 { 4 * i } else { 4 * i - head + 2 }) as f64) / head as f64);
    let steps: Vec<f64> = (0..head / 2).map(step).collect();
    (0..places).flat_map(|r| steps.iter().map(move |s| r as f64 * s).flat_map(|angle| [angle.cos() as f32, angle.sin() as f32]).collect::<Vec<_>>()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::record::hash;

    const MEAN: [f32; 3] = [0.48145467, 0.4578275, 0.40821072];
    const STD: [f32; 3] = [0.26862955, 0.2613026, 0.2757771];

    /// The sizes of the reference's own program (its `target`), which gives llama.cpp's number of tokens on 45,014 sizes; a cap of 3,025
    /// tokens is none, for no picture is larger.
    #[test]
    fn sizes_are_the_references() {
        for (w, h, cap, to) in SIZES {
            assert_eq!(target(w, h, 1540, cap), to, "{w} x {h} under {cap} tokens");
        }
        for (w, h) in [(0, 5), (5, 0), (1, 1)] {
            assert_eq!(target(w, h, 1540, 1024), (28, 28));
        }
    }

    #[test]
    fn a_transparent_picture_lies_on_white() {
        let all: Vec<u8> = (0..=255u8).flat_map(|v| [v, 255 - v, 7, 255]).collect();
        assert_eq!(on_white(all), (0..=255u8).flat_map(|v| [v, 255 - v, 7]).collect::<Vec<_>>(), "an opaque pixel stays itself");
        assert_eq!(on_white(vec![0, 10, 200, 0, 0, 255, 100, 128]), [255, 255, 255, 127, 255, 177]);
        for (c, a) in (0..=255u32).flat_map(|c| (0..=255u32).map(move |a| (c, a))) {
            let exact = (c * a + 255 * (255 - a)) as f64 / 255.0;
            assert!((on_white(vec![c as u8, 0, 0, a as u8])[0] as f64 - exact).abs() <= 0.5 + 1e-9, "{c} at {a}");
        }
    }

    #[test]
    fn pixels_have_the_references_bits() {
        let made = |n: usize| (0..n).map(|i| (i * 37 % 256) as u8).collect::<Vec<u8>>();
        for (from, to, want) in PIXELS {
            let got = pixels(&made(3 * from[0] * from[1]), from, to, MEAN, STD);
            assert_eq!(hash(&got, &[]), want, "{from:?} to {to:?}");
        }
    }

    #[test]
    fn a_patchs_numbers_go_by_colour_row_and_column() {
        let (w, h) = (56, 28);
        let v: Vec<f32> = (0..3 * w * h).map(|i| i as f32).collect();
        let p = patches(&v, [w, h]);
        assert_eq!((p.len(), ROW), (8 * 608, 608));
        for (patch, c, y, x) in [(0, 0, 0, 0), (3, 1, 0, 13), (5, 2, 13, 0), (7, 1, 6, 9)] {
            let at = ((patch / 4 * 14 + y) * w + patch % 4 * 14 + x) * 3 + c;
            assert_eq!(p[patch * ROW + c * 196 + y * 14 + x], at as f32);
        }
        assert!(p.chunks(ROW).all(|p| p[NUMBERS..].iter().all(|&v| v == 0.0)));
    }

    /// The sines are the C library's, so another system's could differ; the hash says that they do not.
    #[test]
    fn the_table_turns_by_row_and_by_column() {
        let t = turns(110, 128, 10000.0);
        assert_eq!(t.len(), 110 * 128);
        assert!(t[..128].chunks(2).all(|p| p == [1.0, 0.0]));
        for (r, i, power) in [(3, 0, 0.0), (7, 5, 20.0), (109, 31, 124.0), (3, 32, 2.0), (50, 33, 6.0), (109, 63, 126.0)] {
            let angle = r as f64 * 10000f64.powf(-power / 128.0);
            assert_eq!(t[r * 128 + 2 * i..][..2], [angle.cos() as f32, angle.sin() as f32]);
        }
        assert_eq!(hash(&t, &[]), TURNS);
    }

    const SIZES: [(usize, usize, usize, (usize, usize)); 74] = [
        (1, 1, 3025, (28, 28)), (27, 28, 3025, (28, 28)), (28, 29, 3025, (28, 56)), (84, 56, 3025, (84, 56)), (100, 70, 3025, (112, 84)), (224, 224, 3025, (224, 224)),
        (224, 224, 16, (112, 112)), (448, 112, 3025, (448, 112)), (448, 112, 16, (224, 56)), (390, 844, 3025, (392, 868)), (390, 844, 256, (280, 644)), (390, 844, 16, (56, 140)),
        (768, 1024, 3025, (784, 1036)), (768, 1024, 1024, (756, 1008)), (768, 1024, 256, (364, 504)), (768, 1024, 16, (84, 112)), (1000, 1400, 3025, (1008, 1400)), (1000, 1400, 1024, (756, 1036)),
        (1000, 1400, 256, (364, 504)), (1000, 1400, 16, (84, 112)), (1280, 800, 3025, (1288, 812)), (1280, 800, 1024, (1120, 700)), (1280, 800, 256, (560, 336)), (1280, 800, 16, (140, 84)),
        (1540, 1540, 3025, (1540, 1540)), (1540, 1540, 1024, (896, 896)), (1540, 1540, 256, (448, 448)), (1540, 1540, 16, (112, 112)), (1541, 28, 3025, (1540, 28)), (1541, 28, 16, (448, 28)),
        (1568, 882, 3025, (1540, 868)), (1568, 882, 1024, (1176, 644)), (1568, 882, 256, (588, 308)), (1568, 882, 16, (140, 56)), (1700, 200, 3025, (1540, 196)), (1700, 200, 256, (1288, 140)),
        (1700, 200, 16, (308, 28)), (1920, 1080, 3025, (1540, 868)), (1920, 1080, 1024, (1176, 644)), (1920, 1080, 256, (588, 308)), (1920, 1080, 16, (140, 56)), (2000, 700, 3025, (1540, 560)),
        (2000, 700, 1024, (1512, 504)), (2000, 700, 256, (756, 252)), (2000, 700, 16, (168, 56)), (2560, 1440, 3025, (1540, 868)), (2560, 1440, 1024, (1176, 644)), (2560, 1440, 256, (588, 308)),
        (2560, 1440, 16, (140, 56)), (3840, 2160, 3025, (1540, 868)), (3840, 2160, 1024, (1176, 644)), (3840, 2160, 256, (588, 308)), (3840, 2160, 16, (140, 56)), (4032, 3024, 3025, (1540, 1176)),
        (4032, 3024, 1024, (1008, 756)), (4032, 3024, 256, (504, 364)), (4032, 3024, 16, (112, 84)), (1, 4000, 3025, (28, 1540)), (1, 4000, 16, (28, 448)), (4000, 1, 3025, (1540, 28)),
        (4000, 1, 16, (448, 28)), (3, 9000, 3025, (28, 1540)), (3, 9000, 16, (28, 448)), (9000, 9000, 3025, (1540, 1540)), (9000, 9000, 1024, (896, 896)), (9000, 9000, 256, (448, 448)),
        (9000, 9000, 16, (112, 112)), (616, 1155, 3025, (616, 1176)), (616, 1155, 256, (308, 588)), (616, 1155, 16, (56, 140)), (3079, 1541, 3025, (1540, 784)), (3079, 1541, 1024, (1260, 616)),
        (3079, 1541, 256, (616, 308)), (3079, 1541, 16, (140, 56)),
    ];
    /// Hashes of what the reference makes of made-up pictures in 32 bits: resized up, as it is, up, down, and strips.
    const PIXELS: [([usize; 2], [usize; 2], u64); 7] = [([7, 5], [28, 28], 0xfad6_5963_8274_d059), ([56, 28], [56, 28], 0xb760_bd6d_d3b1_a24e), ([100, 70], [112, 84], 0x2872_c626_af80_7f02), ([300, 211], [84, 56], 0x2f6c_a069_35f5_fb3c), ([1, 4000], [28, 1540], 0xf9e0_ff26_b9a7_f1a4), ([4000, 1], [1540, 28], 0x59a8_3f89_5878_5421), ([333, 17], [336, 28], 0x19c8_4576_265b_7dee)];
    const TURNS: u64 = 0x2c6d_5be3_0864_9212;
}
