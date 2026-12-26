//! A long run, a turn at a time through what lies between two stages' picks. Its picks are computed on the GPU, by expert, in
//! helpings that the CPU puts together for all turns at once, but for some that the CPU computes: no helping reads what the stage's mixer and its shared expert write, nor
//! the other way round, so the card is given the two in turns while experts travel.

use super::*;
use crate::nemo::shape::Mixer;

impl Making<'_> {
    /// The run's blocks, and the turns that they went in.
    pub(super) fn long_run(&mut self) -> Vec<Turn> {
        let (count, rows, blocks) = (self.run.count, self.sizes.rows, self.shape.blocks.len());
        assert!(count <= rows || rows % 4 == 0, "a turn's rows begin at multiples of {ALIGN} bytes");
        let whole = self.serve(0, count);
        let turns: Vec<Turn> = (0..count).step_by(rows).map(|first| self.turn(first, rows.min(count - first))).collect();
        let mut before = None;
        for (s, b) in self.shape.stages.iter().map(|&b| b as usize).enumerate() {
            self.in_turns(&turns, |m| {
                m.go_on(before, b);
                m.block = b;
                m.choose_experts(s);
            });
            self.steps.push(Step::Signal(s as u8));
            self.in_turns(&turns, |m| m.beside_the_experts(b, s));
            for place in 0..2 * PLACES {
                self.steps.push(Step::Help(s as u8, place as u8));
                self.helping(whole, s, place);
            }
            self.steps.push(Step::Helped(s as u8));
            before = Some(b);
        }
        self.in_turns(&turns, |m| m.go_on(before, blocks));
        turns
    }

    /// `part` for each turn. The joints that it writes have the same numbers in all of them.
    pub(super) fn in_turns(&mut self, turns: &[Turn], part: impl Fn(&mut Self)) {
        let joint = self.joint;
        for turn in turns {
            (self.joint, self.turn) = (joint, turn.clone());
            part(self);
        }
    }

    /// From the stage of block `before`, whose helpings are done, or from the embedding, up to what block `to` reads.
    fn go_on(&mut self, before: Option<usize>, to: usize) {
        match before {
            None => {
                self.block = 0;
                self.start();
            }
            Some(b) => {
                self.block = b;
                // Every pick's output is in `Outs`, whatever its slot says.
                self.sum_of_the_picks(Buf::Outs);
                self.joint(Write::Two, &[Buf::U, Buf::V], &self.next(b + 1), self.first_of(b + 1));
            }
        }
        (before.map_or(0, |b| b + 1)..to).for_each(|b| self.block(b));
    }

    /// The mixer and the shared expert of block `b`, which need nothing of stage `s`'s experts: half a turn each.
    fn beside_the_experts(&mut self, b: usize, s: usize) {
        self.block = b;
        self.steps.push(Step::Free(s as u8));
        match self.shape.blocks[b].mixer {
            Mixer::Delta => self.delta(None),
            Mixer::Attention => self.attention(None),
        }
        self.product(Tensor::Out, End::Plain, Buf::Mid, Buf::U);
        self.steps.push(Step::Free(s as u8));
        self.joint(Write::One, &[Buf::U], &[(Buf::Weight(b as u8, Tensor::FfnNorm), Buf::Y)], Buf::Weight(b as u8, Tensor::SharedUp));
        self.product(Tensor::SharedUp, End::Phi, Buf::Y, Buf::Mid);
        self.product(Tensor::SharedDown, End::Plain, Buf::Mid, Buf::U);
    }

    /// The kernels of a helping, for picks of any row of the run.
    fn helping(&mut self, run: Served, s: usize, place: usize) {
        let (m, of) = (self.shape.moe, self.shape.two(s));
        let experts = self.whole(if place < PLACES { Buf::Experts(s as u8) } else { Buf::Scratch });
        let (list, hidden) = (ledger::helping(self.shape, self.sizes, place), self.whole(Buf::Hidden));
        self.run(Use::HelpingUp(of), run, [experts, list, row(Buf::Z, m.latent, run), hidden], by_expert::groups(m.ff, by_expert::SHAPE));
        self.run(Use::HelpingDown(of), run, [experts, list, hidden, row(Buf::Outs, m.used * m.latent, run)], by_expert::groups(m.latent, by_expert::SHAPE));
    }
}
