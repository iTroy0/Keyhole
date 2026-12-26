//! The routed experts that lie in VRAM, by position and pick: `up` with the activation, `down`, both in order U. A pick
//! without a slot is the CPU's and is passed over.
//!
//! An expert in VRAM: `up` [ff][latent] first, `down` [latent][ff] behind it, each in a packing of its own (`Two`) and laid out as
//! `products::Weights` says. A pick's slot is where its expert begins in the stage's buffer, in vec4s of 16 bytes, for the experts of a file
//! differ in size by stage and lie among one another. The text is the product's (`super::products`) for a pick's slot: a workgroup serves one
//! position, one pick and one or some rows (`shape`).

use super::products::{self, Around, End, Shape, Weights};
use super::{Access, Kernel, NONE, picked_words};
use crate::kquants::Kq;
use crate::lanes::{Matrix, product_all};
use crate::nemo::shape::Moe;
use std::sync::Arc;

/// The packings of an expert's `up` and `down`, the same for all experts of a stage.
pub type Two = [Weights; 2];

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the stage's experts in VRAM | read |
/// | 2 | `Buf::Picked`, [row][`picked_words`] | read |
/// | 3 | z, [row][latent] | read |
/// | 4 | hidden values, [row][pick][ff] | write |
///
/// Dispatch `groups(m, of, false, ..)`.
pub fn up(m: Moe, of: Two) -> Kernel {
    half(m, of, false, shape(of[0], false))
}

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the stage's experts in VRAM | read |
/// | 2 | `Buf::Picked` | read |
/// | 3 | hidden values, [row][pick][ff] | read |
/// | 4 | each pick's output, [row][pick][latent] | write |
///
/// Dispatch `groups(m, of, true, ..)`.
pub fn down(m: Moe, of: Two) -> Kernel {
    half(m, of, true, shape(of[1], true))
}

/// The shape of `up` or `down` in a packing, one for any number of positions, since those rarely pick the same experts. Ten
/// picks at random places of 1 GB on an RX 7900 GRE (`kbench nemo slots`), us, beside `Row` and their bytes at 540 GB/s:
///
/// | | `up`, 1 position | 2 | 4 | `down`, 1 position | 2 | 4 |
/// |---|---|---|---|---|---|---|
/// | IQ3_S | 29.0 (34.0, 25.5) | 51.9 (64.6, 51.0) | 98.0 (127, 102) | 28.4 (25.5) | 53.0 (51.0) | 103 (102) |
/// | IQ3_XXS | 27.5 (31.9, 22.3) | 49.3 (61.8, 44.6) | 93.2 (122, 89.2) | 26.4 (22.3) | 48.2 (44.6) | 92.9 (89.2) |
/// | IQ2_S | 27.7 (28.9, 18.7) | 52.4 (57.3, 37.3) | 99.8 (119, 74.6) | 24.4 (28.5, 18.7) | 45.0 (55.1, 37.3) | 84.3 (108, 74.6) |
/// | IQ2_XS | 23.8 (29.5, 16.8) | 44.3 (58.1, 33.7) | 83.5 (114, 67.4) | 24.8 (26.9, 16.8) | 43.4 (47.6, 33.7) | 77.5 (93.2, 67.4) |
/// | IQ2_XXS | 23.6 (28.1, 15.0) | 42.4 (55.8, 30.0) | 80.9 (109, 60.1) | 23.3 (22.1, 15.0) | 40.7 (42.1, 30.0) | 73.7 (82.5, 60.1) |
///
/// MXFP4 takes 31.8 and 32.4 us for its 30.9 in `Row`, and no less in any other shape.
pub fn shape(weights: Weights, down: bool) -> Shape {
    match weights {
        Weights::Kq(_) if !down => Shape::Teams { teams: 8, rows: 4, positions: 1 },
        Weights::Kq(Kq::Iq2s | Kq::Iq2xs | Kq::Iq2xxs | Kq::Iq1s | Kq::Iq1m) => Shape::Teams { teams: 8, rows: 1, positions: 1 },
        _ => Shape::Row,
    }
}

/// `up` or `down` in any shape for one position.
pub fn half(m: Moe, of: Two, down: bool, shape: Shape) -> Kernel {
    use Access::*;
    assert_eq!(shape.positions(), 1, "a workgroup serves one pick");
    let (used, weights) = (m.used, of[down as usize]);
    let (name, rows, cols, end) = if down { ("down", m.latent, m.ff, End::Plain) } else { ("up", m.ff, m.latent, End::Phi) };
    // The matrix in its expert: whole vec4s.
    let at = if down { products::bytes(of[0], m.ff, m.latent) } else { 0 };
    let text = products::text(weights, rows, cols, end, shape, Around {
        bindings: "@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> picked: array<u32>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
",
        place: &format!(
            "    let tile = group.y;
    let slot = picked[group.x * {}u + {}u + group.z];
    if (slot == {NONE}u) {{
        return;
    }}
    let m = slot + {}u;
    let pick = group.x * {used}u + group.z;
    xb[0] = {} * UNITS * 8u;
",
            picked_words(used),
            2 * used,
            at / 16,
            if down { "pick" } else { "group.x" }
        ),
        write: "        y[pick * ROWS + r] = #END#;\n",
    });
    Kernel {
        name: format!("experts {name} {of:?} {rows}x{cols} {used}"),
        text,
        constants: vec![],
        access: vec![Uniform, Read, Read, Read, Write],
        twin: Arc::new(move |b, _| {
            for row in 0..b.pos().count as usize {
                for j in 0..used {
                    let slot = b.u32s(2)[row * picked_words(used) + 2 * used + j];
                    if slot == NONE {
                        continue;
                    }
                    let matrix = &b.bytes(1)[16 * slot as usize + at..][..products::bytes(weights, rows, cols)];
                    let pick = row * used + j;
                    let x = &b.f32s(3)[if down { pick } else { row } * cols..][..cols];
                    // Safety: the picks come one after another, and this call alone writes their rows.
                    let y = unsafe { b.f32s_mut(4, pick * rows..(pick + 1) * rows) };
                    product_all(&Matrix::split(weights.kind(), rows, cols, matrix), 1, x, y, end == End::Phi);
                }
            }
        }),
    }
}

/// (positions, tiles of a workgroup's rows, picks) for `up` or `down`.
pub fn groups(m: Moe, of: Two, down: bool, count: usize) -> [u32; 3] {
    let rows = if down { m.latent } else { m.ff };
    [count as u32, rows.div_ceil(shape(of[down as usize], down).rows()) as u32, m.used as u32]
}

/// Bytes of an expert in VRAM.
pub fn bytes(m: Moe, of: Two) -> usize {
    products::bytes(of[0], m.ff, m.latent) + products::bytes(of[1], m.latent, m.ff)
}

#[cfg(test)]
mod tests {
    use super::super::products::made::{ALL, PACKED, matrix, row, same, vectors, weight};
    use super::*;
    use crate::functions::phi;
    use crate::gpu::Gpu;
    use crate::nemo::shape::Shape as Model;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::testing::{Room, floats, text_is_sound};

    /// What stands where a kernel writes nothing.
    const LEFT: u32 = 0x7fc0_1234;
    const SLOTS: usize = 5;

    /// The slot of pick j of a row: a third of them has none, two picks of one row or of two may share one.
    fn slot(row: usize, j: usize) -> u32 {
        if (row + j) % 3 == 1 { NONE } else { ((row * 7 + j * 3) % SLOTS) as u32 }
    }

    /// Where the expert of a slot begins, as the kernels are told.
    fn place(m: Moe, of: Two, slot: u32) -> u32 {
        if slot == NONE { NONE } else { slot * (bytes(m, of) / 16) as u32 }
    }

    fn experts(m: Moe, of: Two) -> Vec<u32> {
        (0..SLOTS as u64).flat_map(|s| [matrix(of[0], m.ff, m.latent, 2 * s + 1), matrix(of[1], m.latent, m.ff, 2 * s + 2)]).flatten().collect()
    }

    /// `up`'s buffers, or `down`'s.
    fn room(m: Moe, of: Two, count: usize, down: bool) -> Room {
        let picked = (0..count).flat_map(|row| (0..picked_words(m.used)).map(move |i| if (2 * m.used..3 * m.used).contains(&i) { place(m, of, slot(row, i - 2 * m.used)) } else { 0xdead_0000 + i as u32 })).collect();
        let (x, y) = if down { (count * m.used * m.ff, m.latent) } else { (count * m.latent, m.ff) };
        Room::new(Pos { pos: 3, count: count as u32, copy: 0, to: 0 }, [experts(m, of), picked, floats(&vectors(17, x)), vec![LEFT; (count + 1) * m.used * y]])
    }

    #[test]
    fn the_texts_make_kernels() {
        for m in [Model::nano().moe, Model::small(6).moe] {
            for weights in ALL {
                text_is_sound(&up(m, [weights; 2]));
                text_is_sound(&down(m, [weights; 2]));
            }
        }
        assert_eq!(bytes(Model::nano().moe, [Weights::Mxfp4; 2]), 3_342_336);
    }

    #[test]
    fn the_twins_are_the_definition() {
        let m = Moe { latent: 96, ff: 160, ..Model::small(6).moe };
        let count = 4;
        for weights in ALL {
            for (kernel, is_down, rows, cols) in [(up(m, [weights; 2]), false, m.ff, m.latent), (down(m, [weights; 2]), true, m.latent, m.ff)] {
                let mut room = room(m, [weights; 2], count, is_down);
                room.twin(&kernel, groups(m, [weights; 2], is_down, count));
                let x = room.f32s(3);
                for pick in 0..count * m.used {
                    let (at, j) = (pick / m.used, pick % m.used);
                    let y = &room.0[4][pick * rows..][..rows];
                    let slot = slot(at, j);
                    if slot == NONE {
                        assert!(y.iter().all(|v| *v == LEFT));
                        continue;
                    }
                    let own = matrix(weights, rows, cols, 2 * slot as u64 + 1 + is_down as u64);
                    let x = &x[if is_down { pick } else { at } * cols..][..cols];
                    for (r, y) in y.iter().enumerate() {
                        let sum = row(|c| weight(weights, &own, rows, cols, r, c), x);
                        assert_eq!(*y, if is_down { sum } else { phi(sum) }.to_bits(), "{}: position {at}, pick {j}, row {r}", kernel.name);
                    }
                }
                assert!(room.0[4][count * m.used * rows..].iter().all(|v| *v == LEFT), "nothing behind the run");
            }
        }
    }

    #[test]
    fn on_the_card() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let odd = Moe { latent: 96, ff: 160, used: 4, ..Model::small(6).moe };
        for (m, packings) in [(Model::nano().moe, &ALL[1..2]), (Model::small(6).moe, &ALL[..]), (odd, &ALL[..])] {
            for &weights in packings {
                [1, 3, 5].into_iter().for_each(|count| both(&gpu, m, [weights; 2], count));
            }
        }
    }

    /// `up` and `down` against their twins.
    fn both(gpu: &Gpu, m: Moe, of: Two, count: usize) {
        same(gpu, &up(m, of), room(m, of, count, false), groups(m, of, false, count));
        same(gpu, &down(m, of), room(m, of, count, true), groups(m, of, true, count));
    }

    /// ggml's packings, `up` and `down` in two of them, in sizes whose rows fill the last workgroup and in one whose do not; the twins
    /// are the definition for them too.
    #[test]
    fn two_packings_on_the_card() {
        let gpu = Gpu::of_a_test();
        let odd = Moe { latent: 256, ff: 768, used: 3, ..Model::small(6).moe };
        for (i, up_in) in PACKED.into_iter().enumerate() {
            let of = [up_in, PACKED[(i + 4) % PACKED.len()]];
            for (weights, is_down, rows, cols) in [(of[0], false, odd.ff, odd.latent), (of[1], true, odd.latent, odd.ff)] {
                let mut room = room(odd, of, 2, is_down);
                let x = room.f32s(3);
                room.twin(&if is_down { down(odd, of) } else { up(odd, of) }, groups(odd, of, is_down, 2));
                let (pick, s) = (odd.used + 1, slot(1, 1)); // the second position's second pick, which has a slot
                let own = matrix(weights, rows, cols, 2 * s as u64 + 1 + is_down as u64);
                let x = &x[if is_down { pick } else { 1 } * cols..][..cols];
                for r in [0, rows - 1] {
                    let sum = row(|c| weight(weights, &own, rows, cols, r, c), x);
                    assert_eq!(room.0[4][pick * rows + r], if is_down { sum } else { phi(sum) }.to_bits(), "{of:?}, down {is_down}, row {r}");
                }
            }
            let Some(gpu) = &gpu else { continue };
            both(gpu, odd, of, 2);
            both(gpu, Model::small(6).moe, of, 3);
            if i % 4 == 0 {
                both(gpu, Model::nano().moe, of, 1);
            }
        }
    }
}
