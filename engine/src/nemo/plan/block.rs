//! A block: its picks first, so that the CPU has the mixer's time for its experts, then the mixer beside the experts in
//! VRAM, then the feed-forward part.

use super::*;
use crate::nemo::ledger::Kept;
use crate::nemo::shape::{Ffn, Mixer};

impl Making<'_> {
    pub(super) fn block(&mut self, b: usize) {
        self.block = b;
        let block = self.shape.block(b);
        self.keep(Buf::X, self.shape.width, Kept::X(b));
        let stage = match block.ffn {
            Ffn::Experts(s) => Some(s as usize),
            _ => None,
        };
        if let Some(s) = stage {
            self.choose_experts(s);
            self.steps.push(Step::Signal(s as u8));
        }
        match block.mixer {
            Mixer::Delta => self.delta(stage),
            Mixer::Attention => self.attention(stage),
        }
        self.product(Tensor::Out, End::Plain, Buf::Mid, Buf::U);
        if block.mixer == Mixer::Delta {
            self.rest_of_the_experts(stage);
        }

        if block.ffn == Ffn::None {
            return self.joint(Write::One, &[Buf::U], &self.next(b + 1), self.first_of(b + 1));
        }
        let up = if stage.is_some() { Tensor::SharedUp } else { Tensor::DenseUp };
        self.joint(Write::One, &[Buf::U], &[(Buf::Weight(b as u8, Tensor::FfnNorm), Buf::Y)], Buf::Weight(b as u8, up));
        match stage {
            Some(s) => {
                self.product(Tensor::SharedUp, End::Phi, Buf::Y, Buf::Mid);
                self.product(Tensor::SharedDown, End::Plain, Buf::Mid, Buf::U);
                self.add_experts(s);
                self.joint(Write::Two, &[Buf::U, Buf::V], &self.next(b + 1), self.first_of(b + 1));
            }
            None => {
                self.product(Tensor::DenseUp, End::Phi, Buf::Y, Buf::Wide);
                self.product(Tensor::DenseDown, End::Plain, Buf::Wide, Buf::U);
                self.joint(Write::One, &[Buf::U], &self.next(b + 1), self.first_of(b + 1));
            }
        }
    }

    /// The DeltaProduct up to its last product, with the experts' first matrices beside the state's kernel: neither reads
    /// what the other writes.
    pub(super) fn delta(&mut self, stage: Option<usize>) {
        let (of, d) = (self.all(), self.shape.delta);
        self.product(Tensor::Input, End::Plain, Buf::X, Buf::Wide);
        let b = self.block as u8;
        let bind = [row(Buf::Wide, d.rows(), of), self.weight(Tensor::Conv), self.weight(Tensor::Heads), self.whole(Buf::State(b)), self.whole(Buf::Window(b)), row(Buf::Mid, d.inner(), of)];
        if of.count <= SHORT {
            self.run(Use::Delta, of, bind, delta::groups(d));
            return self.first_of_the_experts(stage);
        }
        self.run(Use::DeltaLong, of, bind, delta::long::groups(d));
        self.first_of_the_experts(stage);
        self.run(Use::Norms, of, [self.weight(Tensor::Heads), row(Buf::Mid, d.inner(), of)], delta::long::norm_groups(d, of.count));
    }
}
