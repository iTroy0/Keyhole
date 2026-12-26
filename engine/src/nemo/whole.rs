//! Tests: the whole plan of a small model, every kernel of it, on the card and on its twin from the same made-up numbers. It
//! holds the kernels, the plan, the ledger and both executors to each other; nothing of a file or of the load is in it.

use super::card::Card;
use super::exec::Exec;
use super::ledger;
use super::lockstep::lockstep;
use super::plan::{self, Buf, Holds, Kernels, Plan, Rows, Run, SHORT, Sizes, Slice, Step, Tensor};
use super::shape::Shape;
use super::tiny;
use super::twin::Twin;
use crate::nemo_kernels::carry::OWN;
use crate::nemo_kernels::delta::copy_behind;
use crate::nemo_kernels::products::{self, Weights, made::matrix};
use crate::nemo_kernels::{Access, NONE, host_words};
use std::io;

fn all(shape: &Shape, sizes: &Sizes, buf: Buf) -> Slice {
    Slice { buf, at: 0, bytes: ledger::bytes(shape, sizes, buf) }
}

fn bytes(seed: u64, n: u64, signs: bool) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let r = (s >> 40) as u8;
            0x38 + r % 7 | if signs && i % 2 == 1 { r & 0x80 } else { 0 }
        })
        .collect()
}

fn part(shape: &Shape) -> impl FnMut(usize, &[u32], &mut [f32]) -> io::Result<()> + use<> {
    let m = shape.moe;
    move |s, host, back| {
        for (row, out) in host.chunks_exact(host_words(m.latent, m.used)).zip(back.chunks_exact_mut(m.used * m.latent)) {
            let (z, picks) = row.split_at(m.latent);
            for k in (0..m.used).filter(|k| picks[2 * m.used + k] == NONE) {
                let by = 1.0 + 0.25 * picks[k] as f32;
                out[k * m.latent..][..m.latent].iter_mut().zip(z).for_each(|(o, z)| *o = f32::from_bits(*z) * by + 0.5 * s as f32);
            }
        }
        Ok(())
    }
}

/// The kernels and copies of a plan, and the least barriers that keep them in order as the plan's own slices and the kernels'
/// tables say: one wherever a step meets what a step since the last one wrote, or writes what one read.
fn barriers(plan: &Plan, kernels: &Kernels) -> [usize; 2] {
    let meets = |a: &[Slice], b: &[Slice]| a.iter().any(|a| b.iter().any(|b| a.buf == b.buf && a.at < b.at + b.bytes && b.at < a.at + a.bytes));
    let (mut counts, mut read, mut written) = ([0; 2], vec![], vec![]);
    for step in &plan.steps {
        let (reads, writes): (Vec<Slice>, Vec<Slice>) = match step {
            Step::Run { kernel, bind, .. } => {
                let of = |write: bool| bind.iter().zip(&kernels.list[*kernel].access).filter(|(_, a)| (**a == Access::Write) == write).map(|(s, _)| *s).collect();
                (of(false), of(true))
            }
            Step::Copy { from, to } => (vec![*from], vec![*to]),
            _ => continue,
        };
        counts[0] += 1;
        if meets(&written, &reads) || meets(&written, &writes) || meets(&read, &writes) {
            counts[1] += 1;
            (read, written) = (vec![], vec![]);
        }
        read.extend(reads);
        written.extend(writes);
    }
    counts
}

/// And a short run as the driver's own commands has every barrier that its plan asks for.
#[test]
fn a_whole_pass_has_the_twins_bits() {
    whole_passes(Shape::small(6));
}

/// Two steps of the drafting head before each run, whose own entries stand behind its logits.
#[test]
fn a_whole_pass_beside_the_head_has_the_twins_bits() {
    whole_passes(Shape { head: true, ..Shape::small(6) });
}

/// And of a model with a packing for each tensor, some of whose matrices have rows in several.
#[test]
fn a_whole_pass_in_any_packings_has_the_twins_bits() {
    whole_passes(tiny::mixed(Shape { head: true, ..Shape::small(6) }));
}

/// The bytes of a buffer that holds weights: numbers near 1, or of a matrix or an expert in one of ggml's packings blocks with scales
/// that are numbers.
fn weights(shape: &Shape, sizes: &Sizes, buf: Buf, seed: u64, n: u64) -> Vec<u8> {
    let own = |weights: Weights, rows: usize, cols: usize, seed: u64| -> Vec<u8> {
        match weights {
            Weights::Kq(_) => matrix(weights, rows, cols, seed).iter().flat_map(|w| w.to_le_bytes()).collect(),
            _ => bytes(seed, products::bytes(weights, rows, cols) as u64, true),
        }
    };
    let (m, mut all) = (shape.moe, vec![]);
    match buf {
        Buf::Output => all = own(shape.output(), shape.vocab, shape.width, seed),
        Buf::Weight(b, t) if shape.size(b as usize, t).0 > 1 && t != Tensor::Conv => {
            for part in ledger::parts(shape, sizes, b as usize, t) {
                all.resize(part.at, 0);
                all.extend(own(part.weights, part.rows, shape.size(b as usize, t).1, seed + part.at as u64));
            }
        }
        Buf::Experts(s) => {
            let [up, down] = shape.two(s as usize);
            if matches!((up, down), (Weights::Mxfp4, Weights::Mxfp4)) {
                return bytes(seed, n, false);
            }
            for e in 0..n / ledger::expert_bytes(shape, s as usize) {
                all.extend([own(up, m.ff, m.latent, seed + 2 * e), own(down, m.latent, m.ff, seed + 2 * e + 1)].concat());
            }
        }
        _ => return bytes(seed, n, true),
    }
    assert_eq!(all.len() as u64, n, "{buf:?}");
    all
}

fn whole_passes(shape: Shape) {
    let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
    let sizes = Sizes { ctx: 64, rows: 16, long: 16, long_from: 176, scratch: 0, direct: true, round: 8, chunk: 4, logits: 4, experts: ledger::apart(&shape, 5), floats: Weights::Bf16, shapes: Default::default(), list: 40, seen: if shape.head { 8 } else { 0 }, record: true };
    let kernels = Kernels::of(&shape, &sizes);
    let buffers: Vec<(Buf, u64)> = ledger::buffers(&shape, &sizes).into_iter().map(|b| (b, ledger::bytes(&shape, &sizes, b))).collect();
    let (mut card, mut twin) = (Card::new(gpu, &kernels, &buffers, shape.moe), Twin::new(&kernels, &buffers, shape.moe));
    for (i, &(buf, n)) in buffers.iter().enumerate() {
        let what = match buf {
            Buf::State(_) | Buf::Window(_) | Buf::K(_) | Buf::Values(_) | Buf::I(_) | Buf::Before => vec![0; n as usize],
            // Five experts of each stage have a slot.
            Buf::Slots => (0..n as u32 / 4).flat_map(|w| if w % 64 < 5 { w % 64 * (ledger::expert_bytes(&shape, w as usize / 64) / 16) as u32 } else { NONE }.to_le_bytes()).collect(),
            Buf::Leaving | Buf::Coming | Buf::Passing => continue,
            b if b.holds() == Holds::Always => weights(&shape, &sizes, b, i as u64, n),
            _ => continue,
        };
        for e in [&mut card as &mut dyn Exec, &mut twin] {
            e.write(&[all(&shape, &sizes, buf)], &what);
        }
    }
    let kept: Vec<Slice> = buffers.iter().map(|b| b.0).filter(|b| matches!(b, Buf::State(_) | Buf::Window(_) | Buf::K(_) | Buf::Values(_) | Buf::I(_) | Buf::Before)).map(|b| all(&shape, &sizes, b)).collect();
    let (mut pos, mut copy) = (0, 0);
    for (i, count) in [1, 1, 3, 1, 16, 5, 1, 4, 1, 9, 1, 2, 16, 3].into_iter().enumerate() {
        let run = Run { pos, count, copy, logits: Rows::All };
        for (nth, from) in [copy, OWN[0], OWN[1]].into_iter().enumerate().filter(|_| shape.head && pos + 2 < sizes.ctx) {
            let (plan, mut held) = (plan::draft(&shape, &sizes, &kernels, pos + nth, from), [vec![], vec![]]);
            for (e, held) in [&mut card as &mut dyn Exec, &mut twin].into_iter().zip(&mut held) {
                e.ended();
                e.host(Slice { buf: Buf::Embed, at: 0, bytes: 4 * shape.width as u64 }).copy_from_slice(&bytes(700 + i as u64, 4 * shape.width as u64, true));
                e.run(&plan, &mut part(&shape)).unwrap();
                e.read(&kept, held);
                held.extend_from_slice(e.host(Slice { buf: Buf::HostLogits, at: 0, bytes: 4 * shape.vocab as u64 }));
            }
            assert!(held[0] == held[1], "draft {nth} before run {i}");
            if card.reeled {
                assert_eq!(card.counts(&plan), Some(barriers(&plan, &kernels)), "draft {nth} before run {i}");
            }
        }
        let plan = plan::plan(&shape, &sizes, &kernels, run);
        plan::check(&plan, &kernels, &|b| ledger::bytes(&shape, &sizes, b)).unwrap();
        let row = 4 * shape.width as u64;
        for e in [&mut card as &mut dyn Exec, &mut twin] {
            e.ended();
            e.host(Slice { buf: Buf::Embed, at: 0, bytes: count as u64 * row }).copy_from_slice(&bytes(900 + i as u64, count as u64 * row, true));
        }
        if i % 2 == 0 {
            if let Some(p) = lockstep(&plan, &kernels, [&mut card, &mut twin], &mut part(&shape)).unwrap() {
                panic!("run {i}, {run:?}: {p}");
            }
        }
        let mut held = [vec![], vec![]];
        for (e, held) in [&mut card as &mut dyn Exec, &mut twin].into_iter().zip(&mut held) {
            e.run(&plan, &mut part(&shape)).unwrap();
            e.read(&kept, held); // which waits for the run's end
            held.extend_from_slice(e.host(Slice { buf: Buf::HostLogits, at: 0, bytes: (count * shape.vocab * 4) as u64 }));
        }
        assert!(held[0] == held[1], "run {i}, {run:?}");
        if count <= SHORT && card.reeled {
            assert_eq!(card.counts(&plan), Some(barriers(&plan, &kernels)), "run {i}, {run:?}");
        }
        (pos, copy) = (pos + count, copy_behind(copy, count, count).unwrap());
    }
    assert_eq!(pos, sizes.ctx, "the last run ends where the context does");
}
