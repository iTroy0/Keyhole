//! A pass made by hand of the kernels alone that take any numbers: a start, stages with the router's pick, a hand-off and the
//! sum of the picks, and a state of two copies. What stands in for the experts in VRAM are fixed outputs, copied; for the
//! CPU's, a formula. Its width is the experts' input's. For the tests of what carries a plan out.

use super::exec::Exec;
use super::plan::{self, Buf, JOINT_BYTES, Kernels, Plan, Rows, Run, Slice, Step, Tensor};
use super::shape::Moe;
use super::twin::Twin;
use crate::nemo_kernels::streams::{JOINT, Written, streams};
use crate::nemo_kernels::testing::numbers;
use crate::nemo_kernels::{Access, Bound, Kernel, NONE, POS, Pos, host_words, picked_words, routed, router};
use std::io;
use std::sync::Arc;

pub struct Toy {
    pub m: Moe,
    rows: usize,
    stages: usize,
    pub kernels: Kernels,
    start: usize,
    one: usize,
    two: usize,
    pick: usize,
    sum: usize,
    keep: usize,
}

/// state[to] = state[copy] + every row of the sum, in turn.
fn keep(d: usize) -> Kernel {
    let text = format!(
        "{POS}{}
@group(0) @binding(1) var<storage, read> sum: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32) {{
    for (var i = lane; i < {d}u; i += 64u) {{
        var s = state[pp.copy * {d}u + i];
        for (var row = 0u; row < pp.count; row++) {{
            s = add_(s, sum[row * {d}u + i]);
        }}
        state[pp.to * {d}u + i] = s;
    }}
}}
",
        crate::functions::wgsl()
    );
    let twin = move |b: &Bound, _: [u32; 3]| {
        let pos = b.pos();
        // Safety: the kernel's own buffer, and one thread.
        let state = unsafe { b.f32s_mut(2, 0..2 * d) };
        for i in 0..d {
            state[pos.to as usize * d + i] = (0..pos.count as usize).fold(state[pos.copy as usize * d + i], |s, row| s + b.f32s(1)[row * d + i]);
        }
    };
    Kernel { name: format!("keep {d}"), text, constants: vec![], access: vec![Access::Uniform, Access::Read, Access::Write], twin: Arc::new(twin) }
}

fn le(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

pub fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

impl Toy {
    pub fn new(m: Moe, rows: usize, stages: usize) -> Toy {
        let (d, mut kernels) = (m.latent, Kernels::default());
        let start = kernels.add(streams(d, 1e-5, Written::Start, 2));
        let one = kernels.add(streams(d, 1e-5, Written::One, 1));
        let two = kernels.add(streams(d, 1e-5, Written::Two, 2));
        let (pick, sum, keep) = (kernels.add(router::pick(m)), kernels.add(routed::routed(m, 1e-5)), kernels.add(keep(d)));
        Toy { m, rows, stages, kernels, start, one, two, pick, sum, keep }
    }

    /// Words of a buffer's row, for those with a row for each position.
    fn row(&self, buf: Buf) -> usize {
        let Moe { experts, used, latent, .. } = self.m;
        match buf {
            Buf::Embed | Buf::X | Buf::R | Buf::Y | Buf::U | Buf::V | Buf::Z | Buf::Sum | Buf::HostLogits => latent,
            Buf::Streams => 3 * latent,
            Buf::Logit => experts,
            Buf::Picked => picked_words(used),
            Buf::Outs | Buf::Back | Buf::Experts(_) | Buf::Leaving | Buf::Coming => used * latent,
            Buf::HostIn => host_words(latent, used),
            _ => unreachable!("{buf:?} has no rows"),
        }
    }

    /// The first `count` rows of a buffer.
    pub fn rows(&self, buf: Buf, count: usize) -> Slice {
        Slice { buf, at: 0, bytes: 4 * (count * self.row(buf)) as u64 }
    }

    fn weight(&self, stage: usize, t: Tensor) -> Slice {
        Slice { buf: Buf::Weight(stage as u8, t), at: 0, bytes: 4 * if t == Tensor::Bias { self.m.experts } else { self.m.latent } as u64 }
    }

    /// The norm of a stage's sum of picks.
    pub fn norm(&self, stage: usize) -> Slice {
        self.weight(stage, Tensor::RoutedNorm)
    }

    fn joint(&self, i: usize) -> Slice {
        Slice { buf: Buf::Joints, at: i as u64 * JOINT_BYTES, bytes: 4 * JOINT as u64 }
    }

    fn slots(&self, stage: usize) -> Slice {
        let bytes = 4 * self.m.experts as u64;
        Slice { buf: Buf::Slots, at: stage as u64 * bytes.next_multiple_of(256), bytes }
    }

    /// The state's copy.
    pub fn state(&self, copy: usize) -> Slice {
        let bytes = 4 * self.m.latent as u64;
        Slice { buf: Buf::State(0), at: copy as u64 * bytes, bytes }
    }

    pub fn buffers(&self) -> Vec<(Buf, u64)> {
        let mut all = vec![(Buf::Pos, 256), (Buf::Joints, (1 + 2 * self.stages) as u64 * JOINT_BYTES), (Buf::State(0), 2 * self.state(0).bytes)];
        all.push((Buf::Slots, self.stages as u64 * self.slots(1).at));
        let rows = [Buf::Embed, Buf::Streams, Buf::X, Buf::R, Buf::Y, Buf::U, Buf::V, Buf::Z, Buf::Sum, Buf::HostLogits, Buf::Logit, Buf::Picked, Buf::Outs, Buf::Back, Buf::HostIn, Buf::Leaving, Buf::Coming];
        all.extend(rows.into_iter().chain((0..self.stages).map(|s| Buf::Experts(s as u8))).map(|buf| (buf, self.rows(buf, self.rows).bytes)));
        all.extend((0..self.stages).flat_map(|s| WEIGHTS.map(|t| (Buf::Weight(s as u8, t), self.weight(s, t).bytes))));
        all
    }

    /// Every number that is no run's own: weights, slots (every other expert has one), the experts' stand-ins.
    pub fn fill(&self, exec: &mut dyn Exec) {
        let bits = |seed: usize, count: u64, size: f32| le(numbers(seed as u64, count as usize / 4, size).into_iter().map(f32::to_bits));
        for i in 0..1 + 2 * self.stages {
            let shares: Vec<u32> = numbers(100 + i as u64, JOINT, 0.3).iter().map(|v| (v.abs() + 0.1).to_bits()).collect();
            exec.write(&[self.joint(i)], &le(shares));
        }
        for s in 0..self.stages {
            for (i, t) in WEIGHTS.into_iter().enumerate() {
                let at = self.weight(s, t);
                exec.write(&[at], &bits(1000 + 10 * s + i, at.bytes, if t == Tensor::Bias { 0.02 } else { 1.0 }));
            }
            exec.write(&[self.slots(s)], &le((0..self.m.experts as u32).map(|e| if e % 2 == 0 { e / 2 } else { NONE })));
            let experts = self.rows(Buf::Experts(s as u8), self.rows);
            exec.write(&[experts], &bits(5000 + s, experts.bytes, 2.0));
        }
    }

    /// Which experts of a stage are in VRAM: the others are the CPU's.
    pub fn place(&self, exec: &mut dyn Exec, stage: usize, in_vram: impl Fn(u32) -> bool) {
        exec.write(&[self.slots(stage)], &le((0..self.m.experts as u32).map(|e| if in_vram(e) { e } else { NONE })));
    }

    pub fn twin(&self) -> Twin {
        let mut twin = Twin::new(&self.kernels, &self.buffers(), self.m);
        self.fill(&mut twin);
        twin
    }

    pub fn embed(&self, exec: &mut dyn Exec, seed: u64, count: usize) {
        for row in 0..count {
            let at = Slice { at: row as u64 * self.rows(Buf::Embed, 1).bytes, ..self.rows(Buf::Embed, 1) };
            exec.host(at).copy_from_slice(&le(numbers(seed + row as u64, self.m.latent, 1.0).into_iter().map(f32::to_bits)));
        }
    }

    /// `streams`, whose norms are the weights `reads` of `stage`.
    fn joined(&self, kernel: usize, joint: usize, stage: usize, reads: &[(Tensor, Buf)], left: &[Buf], count: usize) -> Step {
        let mut bind = vec![UNIFORM, self.joint(joint)];
        bind.extend(reads.iter().map(|r| self.weight(stage, r.0)));
        bind.extend(left.iter().chain([&Buf::Streams]).chain(reads.iter().map(|r| &r.1)).map(|&buf| self.rows(buf, count)));
        Step::Run { kernel, bind, groups: [count as u32, 1, 1], block: stage as u8 }
    }

    fn copy(&self, from: Buf, to: Buf, count: usize) -> Step {
        let to = self.rows(to, count);
        Step::Copy { from: Slice { buf: from, ..to }, to }
    }

    fn pick(&self, s: usize, count: usize) -> Step {
        let r = |buf| self.rows(buf, count);
        Step::Run { kernel: self.pick, bind: vec![UNIFORM, r(Buf::Logit), self.weight(s, Tensor::Bias), self.slots(s), r(Buf::Z), r(Buf::Picked), r(Buf::HostIn)], groups: router::groups(count), block: s as u8 }
    }

    fn sum(&self, s: usize, count: usize) -> Step {
        let r = |buf| self.rows(buf, count);
        Step::Run { kernel: self.sum, bind: vec![UNIFORM, r(Buf::Outs), r(Buf::Back), r(Buf::Picked), self.weight(s, Tensor::RoutedNorm), r(Buf::Sum)], groups: routed::groups(count), block: s as u8 }
    }

    fn of(&self, count: usize, copy: usize, steps: Vec<Step>) -> Plan {
        let plan = Plan { run: Run { pos: 0, count, copy, logits: Rows::All }, uniforms: vec![Pos { pos: 0, count: count as u32, copy: copy as u32, to: 1 - copy as u32 }], steps };
        let bytes: std::collections::HashMap<Buf, u64> = self.buffers().into_iter().collect();
        plan::check(&plan, &self.kernels, &|b| bytes[&b]).unwrap();
        plan
    }

    pub fn plan(&self, count: usize, copy: usize) -> Plan {
        const BOTH: [(Tensor, Buf); 2] = [(Tensor::MixerNorm, Buf::X), (Tensor::MoeNorm, Buf::R)];
        let mut steps = vec![self.joined(self.start, 0, 0, &BOTH, &[Buf::Embed], count)];
        for s in 0..self.stages {
            steps.extend([self.copy(Buf::R, Buf::Logit, count), self.copy(Buf::X, Buf::Z, count), self.pick(s, count), Step::Signal(s as u8)]);
            steps.extend([self.copy(Buf::Experts(s as u8), Buf::Outs, count), self.copy(Buf::X, Buf::U, count)]);
            steps.push(self.joined(self.one, 1 + 2 * s, s, &[(Tensor::FfnNorm, Buf::Y)], &[Buf::U], count));
            steps.extend([Step::Wait(s as u8), self.sum(s, count), self.copy(Buf::Y, Buf::U, count), self.copy(Buf::Sum, Buf::V, count)]);
            steps.push(self.joined(self.two, 2 + 2 * s, s, &BOTH, &[Buf::U, Buf::V], count));
        }
        steps.push(Step::Run { kernel: self.keep, bind: vec![UNIFORM, self.rows(Buf::Sum, count), Slice { bytes: 2 * self.state(0).bytes, ..self.state(0) }], groups: [1, 1, 1], block: 9 });
        steps.push(self.copy(Buf::X, Buf::HostLogits, count));
        self.of(count, copy, steps)
    }

    /// A pass of one position with `kernels` kernels and no copy but at its start: what giving a real pass to the card costs.
    pub fn long(&self, kernels: usize) -> Plan {
        const BOTH: [(Tensor, Buf); 2] = [(Tensor::MixerNorm, Buf::X), (Tensor::MoeNorm, Buf::R)];
        let mut steps = vec![self.joined(self.start, 0, 0, &BOTH, &[Buf::Embed], 1)];
        steps.extend([self.copy(Buf::R, Buf::Logit, 1), self.copy(Buf::X, Buf::Z, 1), self.copy(Buf::X, Buf::U, 1), self.copy(Buf::X, Buf::V, 1), self.copy(Buf::Experts(0), Buf::Outs, 1)]);
        let between = (kernels - 1 - 2 * self.stages) / self.stages;
        for s in 0..self.stages {
            steps.extend([self.pick(s, 1), Step::Signal(s as u8)]);
            for i in 0..between {
                if i == between / 2 {
                    steps.extend([Step::Wait(s as u8), self.sum(s, 1)]);
                }
                steps.push(match i % 2 {
                    0 => self.joined(self.one, 1 + 2 * s, s, &[(Tensor::FfnNorm, Buf::Y)], &[Buf::U], 1),
                    _ => self.joined(self.two, 2 + 2 * s, s, &BOTH, &[Buf::U, Buf::V], 1),
                });
            }
        }
        self.of(1, 0, steps)
    }

    /// The CPU's experts: a formula of the row's input, the expert and the stage.
    pub fn part(&self) -> impl FnMut(usize, &[u32], &mut [f32]) -> io::Result<()> + use<> {
        let Moe { used, latent, .. } = self.m;
        move |s, host, back| {
            for (row, out) in host.chunks_exact(host_words(latent, used)).zip(back.chunks_exact_mut(used * latent)) {
                let (z, picks) = row.split_at(latent);
                for k in (0..used).filter(|k| picks[2 * used + k] == NONE) {
                    let by = 1.0 + 0.25 * picks[k] as f32;
                    out[k * latent..][..latent].iter_mut().zip(z).for_each(|(o, z)| *o = f32::from_bits(*z) * by + 0.5 * s as f32);
                }
            }
            Ok(())
        }
    }

    /// What a run leaves that must be the same wherever it ran.
    pub fn kept(&self, count: usize) -> Vec<Slice> {
        let rows = [Buf::HostLogits, Buf::Streams, Buf::X, Buf::R, Buf::Y, Buf::Outs, Buf::Sum];
        let mut kept: Vec<Slice> = rows.iter().map(|&buf| self.rows(buf, count)).chain([self.state(0), self.state(1)]).collect();
        // Of the picks what `pick` writes: a row may end in a word that nothing writes.
        for (buf, words) in [(Buf::Picked, 3 * self.m.used), (Buf::HostIn, self.m.latent + 3 * self.m.used)] {
            kept.extend((0..count).map(|row| Slice { buf, at: row as u64 * self.rows(buf, 1).bytes, bytes: 4 * words as u64 }));
        }
        kept
    }

    pub fn held(&self, exec: &mut dyn Exec, count: usize) -> Vec<u8> {
        let mut held = vec![];
        exec.read(&self.kept(count), &mut held);
        held
    }

    /// The first pick's outputs of stage 0 and the second's of stage 1: the two "slots" of `trade`.
    pub fn traded(&self) -> [Slice; 2] {
        let one = 4 * self.m.latent as u64;
        [Slice { buf: Buf::Experts(0), at: 0, bytes: one }, Slice { buf: Buf::Experts(1), at: one, bytes: one }]
    }

    pub fn leaving(&self) -> Slice {
        Slice { buf: Buf::Leaving, at: 0, bytes: 8 * self.m.latent as u64 }
    }

    /// Gives the copies by which two others come in where `traded` lies, and those go out to `leaving`; returns what goes out.
    pub fn trade(&self, exec: &mut dyn Exec, seed: u64) -> Vec<u8> {
        let mut out = vec![];
        exec.read(&self.traded(), &mut out);
        exec.host(Slice { buf: Buf::Coming, ..self.leaving() }).copy_from_slice(&le(numbers(seed, 2 * self.m.latent, 2.0).into_iter().map(f32::to_bits)));
        for (i, slot) in self.traded().into_iter().enumerate() {
            let there = |buf| Slice { buf, at: i as u64 * slot.bytes, bytes: slot.bytes };
            exec.copy(&[(slot, there(Buf::Leaving)), (there(Buf::Coming), slot)]);
        }
        out
    }
}

const UNIFORM: Slice = Slice { buf: Buf::Pos, at: 0, bytes: 16 };
const WEIGHTS: [Tensor; 5] = [Tensor::MixerNorm, Tensor::MoeNorm, Tensor::FfnNorm, Tensor::RoutedNorm, Tensor::Bias];
