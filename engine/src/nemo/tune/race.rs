//! The race: every shape there is of each of the model's products, on made-up weights of the real sizes, by the card's clock.
//!
//! For a matrix some half a GB of copies lie in VRAM. A timing runs one half of them, which fills the card's caches with other bytes,
//! and then the other between two stamps of the clock; the shapes go in turn, so that a drift of the clock reaches all of them. How a
//! shape beats the default is Qwen4's rule (`search::judge`): by 3% at the least, in that timing and in a second one of the close calls,
//! and its bits are those of the kernels' twin on the CPU.

use super::Matrix;
use crate::gpu::Gpu;
use crate::kquant_kernels as kk;
use crate::kquants::Kq;
use crate::lanes;
use crate::nemo::plan::SHORT;
use crate::nemo_kernels::products::{self, End, LENGTHS, Named, Shape, Weights};
use crate::nemo_kernels::{Kernel, Pos};
use crate::search::bench::{self, Stamps, alternation, numbers};
use crate::search::judge;
use std::time::Instant;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

/// By place in `LENGTHS`: the positions a timing has, those whose bits are looked at, and the shapes raced beside the default.
const RACED: [(usize, usize, &[&str]); LENGTHS.len()] = [
    (1, 1, &["row", "4x1", "8x1", "16x1", "32x1", "m1", "m8"]),
    (2, 2, &["row", "4x2", "8x2", "16x2", "m2", "m8"]),
    (3, 3, &["row", "4x3", "8x3", "8x4", "m3", "m8"]),
    (4, 4, &["row", "4x4", "8x4", "m4", "m8"]),
    (8, 5, &["row", "4x8", "8x4", "m8", "m8a", "m16"]),
    (12, 11, &["4x8", "8x4", "m8", "m16", "m16a"]),
    (32, 19, &["4x8", "8x4", "m8", "m16", "m16a"]),
    (256, 67, &["4x8", "8x4", "m8", "m8a", "m16", "m16a"]),
];
/// The output matrix is asked for no more rows than a pass writes.
const OUTPUT: usize = super::SHORT;
/// Bytes of a matrix's copies in VRAM, two at the least, and the most copies.
const POOL: usize = 512 << 20;
const COPIES: usize = 64;

/// A shape that beat the default of its matrix and lengths, with the time of a product in microseconds, before and with it.
#[derive(Clone, Copy, Debug)]
pub struct Won {
    pub named: Named,
    pub default_us: f64,
    pub us: f64,
}

#[derive(Default, Debug)]
pub struct Found {
    pub won: Vec<Won>,
    /// A line for each matrix and lengths, for a record.
    pub lines: Vec<String>,
    /// Shapes that gave other bits than the twin.
    pub not_bits: Vec<String>,
    pub kernels: usize,
    pub seconds: f64,
}

/// The VRAM that the race of these matrices takes at once.
pub fn needs(matrices: &[Matrix]) -> u64 {
    let most = matrices.iter().map(|m| (2 * products::bytes(m.weights, m.rows, m.cols)).max(POOL)).max().unwrap_or(0);
    most as u64 + (128 << 20)
}

/// Codes of every value; scales of Q8_0 near 1e-3, weights in BF16 of some hundredths, a block's scale in ggml's packings near 1e-3.
fn made_up(m: &Matrix) -> Vec<u8> {
    if let Weights::Kq(kq) = m.weights {
        return packed(kq, m.rows * m.cols / 256);
    }
    let codes = if m.weights == Weights::Q8 { m.rows * m.cols } else { 0 };
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut bytes = Vec::with_capacity(products::bytes(m.weights, m.rows, m.cols) + 8);
    while bytes.len() < products::bytes(m.weights, m.rows, m.cols) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let word = match (bytes.len() < codes, m.weights) {
            (true, _) => state,
            (false, Weights::Q8) => 0x1400_1400_1400_1400 | state & 0x0bff_0bff_0bff_0bff,
            (false, _) => 0x3d00_3d00_3d00_3d00 | state & 0x80ff_80ff_80ff_80ff,
        };
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.truncate(products::bytes(m.weights, m.rows, m.cols));
    bytes
}

/// `made_up` of so many blocks of 256 weights, some hundred of them again and again, as VRAM has them.
fn packed(kq: Kq, blocks: usize) -> Vec<u8> {
    let (n, mut state) = (kq.block_bytes(), 0x9E37_79B9_7F4A_7C15u64);
    let some: Vec<u8> = (0..509usize)
        .flat_map(|b| {
            let mut block: Vec<u8> = (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 32) as u8
                })
                .collect();
            let d = 0x1400u16 + (b % 7 * 100) as u16;
            match kq {
                Kq::Iq1m => (0..4).for_each(|i| block[49 + 2 * i] = block[49 + 2 * i] & 0x0f | ((d >> (4 * i) & 15) as u8) << 4),
                Kq::Q4k => block[..4].copy_from_slice(&[d.to_le_bytes(), (d - 0x400).to_le_bytes()].concat()),
                _ => block[..2].copy_from_slice(&d.to_le_bytes()),
            }
            block
        })
        .collect();
    let stored: Vec<u8> = some.iter().copied().cycle().take(blocks * n).collect();
    let mut vram = vec![0; kk::vram_bytes(kq, blocks, 256)];
    kk::pack(kq, &stored, &mut vram);
    vram
}

/// A shape's kernel for one matrix, bound to each of its copies.
struct Raced {
    shape: Shape,
    pipeline: ComputePipeline,
    binds: Vec<BindGroup>,
}

/// Races the shapes for `matrices`, those first that a pass spends most of its time in: `vocab` is the output matrix's rows. Past `until`
/// what is left keeps its default. `rounds` are the timings of a shape; `progress(done, of)` after each matrix at each length.
pub fn race(gpu: &Gpu, matrices: &[Matrix], vocab: usize, rounds: usize, until: Instant, progress: &mut dyn FnMut(usize, usize)) -> Found {
    let began = Instant::now();
    let (mut found, stamps, limits) = (Found::default(), Stamps::new(gpu, 2), crate::tune::limits(gpu));
    // A part of a matrix in several packings has no kernel of its own in a pass that writes.
    let lengths = |m: &Matrix| (0..LENGTHS.len()).filter(|&l| (m.rows != vocab || RACED[l].0 <= OUTPUT) && (!m.part || LENGTHS[l].1 > SHORT)).collect::<Vec<_>>();
    let total: usize = matrices.iter().map(|m| lengths(m).len()).sum();
    let (mut done, pos) = (0, gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST));
    for m in matrices {
        if Instant::now() >= until {
            found.lines.push("the search's time ran out: the matrices from here on keep their defaults".into());
            break;
        }
        let lengths = lengths(m);
        let longest = lengths.iter().map(|&l| RACED[l].0).max().expect("some");
        let weights = made_up(m);
        let stride = weights.len().next_multiple_of(256);
        let copies = (POOL / stride).clamp(2, COPIES);
        let pool = gpu.storage((copies * stride) as u64);
        (0..copies).for_each(|c| gpu.load(&pool, (c * stride) as u64, &weights));
        let vectors = numbers(m.cols * longest, 1.0, 7);
        let (x, y) = (bench::input(gpu, &vectors), gpu.storage(4 * (m.rows * longest) as u64));

        // For each length the default and then the others that this card can run.
        let shapes: Vec<Vec<Shape>> = lengths
            .iter()
            .map(|&l| {
                let mut all = vec![products::shape(m.weights, m.rows, m.cols, RACED[l].0)];
                for shape in RACED[l].2.iter().map(|s| s.parse::<Shape>().expect("a shape")).filter(|s| s.fits(m.weights, m.cols, &limits)) {
                    if !all.contains(&shape) {
                        all.push(shape);
                    }
                }
                all
            })
            .collect();
        let mut kernels: Vec<(Shape, Kernel)> = vec![];
        for &shape in shapes.iter().flatten() {
            if !kernels.iter().any(|k| k.0 == shape) {
                kernels.push((shape, products::product(m.weights, m.rows, m.cols, End::Plain, shape)));
            }
        }
        found.kernels += kernels.len();
        let raced: Vec<Raced> = std::thread::scope(|scope| {
            let made: Vec<_> = kernels.iter().map(|(_, k)| scope.spawn(|| crate::precise::kernel(gpu, &k.text, &k.constants, &k.access))).collect();
            made.into_iter().zip(&kernels).map(|(pipeline, k)| (pipeline.join().expect("a kernel"), k.0)).map(|(pipeline, shape)| {
                let binds = (0..copies).map(|c| bound(gpu, &pipeline, &pos, (&pool, c * stride, weights.len()), &x, &y)).collect();
                Raced { shape, pipeline, binds }
            }).collect()
        });

        for (&l, shapes) in lengths.iter().zip(&shapes) {
            let (count, looked, _) = RACED[l];
            let these: Vec<&Raced> = shapes.iter().map(|s| raced.iter().find(|r| r.shape == *s).expect("made")).collect();
            let used = if count > 64 { 2 } else { copies / 2 * 2 }; // a long run's product takes long enough by itself
            let steps = |r: &Raced, count: usize| -> (u32, u32, u32) { products::groups(m.rows, count, r.shape).into() };
            let ran = |enc: &mut wgpu::CommandEncoder, r: &Raced, half: usize| {
                bench::pass(enc, &(half * used / 2..(half + 1) * used / 2).map(|c| (&r.pipeline, &r.binds[c], steps(r, count))).collect::<Vec<_>>());
            };
            let timed = |which: &[usize]| -> Vec<f64> {
                gpu.queue.write_buffer(&pos, 0, &Pos { count: count as u32, ..Pos::default() }.bytes());
                let all = alternation(gpu, stamps.pool, rounds, which.len(), |enc, i| ran(enc, these[which[i]], 1), |enc, i| ran(enc, these[which[i]], 0));
                all.iter().map(|t| 1e6 * t.0 / (used / 2) as f64).collect()
            };
            let mut us = timed(&(0..these.len()).collect::<Vec<_>>());
            let mut want: Option<Vec<u32>> = None;
            let mut bits = |i: usize| {
                let want = want.get_or_insert_with(|| {
                    let mut y = vec![0.0; m.rows * looked];
                    let matrix = lanes::Matrix::split(m.weights.kind(), m.rows, m.cols, &weights);
                    lanes::product_all(&matrix, looked, &vectors[..m.cols * looked], &mut y, false);
                    y.iter().map(|v| v.to_bits()).collect()
                });
                gpu.queue.write_buffer(&pos, 0, &Pos { count: looked as u32, ..Pos::default() }.bytes());
                bench::read_back(gpu, &[(&these[i].pipeline, &these[i].binds[0], steps(these[i], looked))], &y, m.rows * looked) == *want
            };
            let named = |i: usize| Named { weights: m.weights, rows: m.rows, cols: m.cols, lengths: l, shape: shapes[i] };
            let mut right = vec![true; these.len()];
            right[0] = bits(0);
            if right[0] {
                let (sure, _) = judge(&mut us, &mut right, 0, false, &mut |which| timed(which), &mut bits);
                let best = (1..us.len()).filter(|&i| sure[i]).min_by(|&a, &b| us[a].total_cmp(&us[b]));
                found.won.extend(best.map(|i| Won { named: named(i), default_us: us[0], us: us[i] }));
                let others = (1..us.len()).map(|i| format!("{}{} {:.1}", shapes[i], if sure[i] { "*" } else { "" }, us[i])).collect::<Vec<_>>().join(", ");
                found.lines.push(format!("  {:?} {}x{} at {}: {} {:.1} us, the default; {others}", m.weights, m.rows, m.cols, LENGTHS[l].0, shapes[0], us[0]));
            }
            found.not_bits.extend((0..us.len()).filter(|&i| !right[i]).map(|i| format!("{}{}", named(i), if i == 0 { " (the default)" } else { "" })));
            done += 1;
            progress(done, total);
        }
    }
    found.seconds = began.elapsed().as_secs_f64();
    found
}

/// The kernel on one copy of the weights.
fn bound(gpu: &Gpu, kernel: &ComputePipeline, pos: &Buffer, w: (&Buffer, usize, usize), x: &Buffer, y: &Buffer) -> BindGroup {
    let copy = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: w.0, offset: w.1 as u64, size: wgpu::BufferSize::new(w.2 as u64) });
    let all = [pos.as_entire_binding(), copy, x.as_entire_binding(), y.as_entire_binding()];
    let entries: Vec<_> = all.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &kernel.get_bind_group_layout(0), entries: &entries })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::shape::Shape as Model;
    use std::time::Duration;

    /// A small model's matrices, each shape at each of its lengths: the twin's bits in all of them, and a time for each.
    #[test]
    fn a_small_models_race() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let shape = Model::small(6);
        let (all, mut seen) = (super::super::matrices(&shape), vec![]);
        let some = &all[..3];
        let found = race(&gpu, some, shape.vocab, 1, Instant::now() + Duration::from_secs(60), &mut |done, of| seen.push((done, of)));
        assert_eq!((found.not_bits.as_slice(), found.lines.len()), (&[][..], seen.len()), "{found:?}");
        assert!(seen.last().is_some_and(|s| s.0 == s.1 && s.0 >= 2 * LENGTHS.len()));
        assert!(found.won.iter().all(|w| w.us <= 0.97 * w.default_us && w.named.to_string().parse::<products::Shapes>().unwrap().0 == [w.named]));
        // And of a model whose matrices are in ggml's packings, two of them parts of one in several, which are raced for longer runs alone.
        let all = super::super::matrices(&crate::nemo::tiny::mixed(Model::small(6))).into_iter().filter(|m| matches!(m.weights, Weights::Kq(_)) && m.rows != 64);
        let (parts, whole): (Vec<Matrix>, Vec<Matrix>) = all.partition(|m| m.part);
        let packed = race(&gpu, &[&parts[..2], &whole[..2]].concat(), shape.vocab, 1, Instant::now() + Duration::from_secs(60), &mut |_, _| ());
        assert_eq!((packed.not_bits.as_slice(), packed.lines.len()), (&[][..], 2 * LENGTHS.len() + 2 * (LENGTHS.len() - SHORT)), "{packed:?}");
        // A search whose time is over changes nothing.
        let none = race(&gpu, some, shape.vocab, 1, Instant::now(), &mut |_, _| ());
        assert_eq!((none.won.len(), none.kernels, none.lines.len()), (0, 0, 1));
    }
}
