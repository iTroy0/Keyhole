//! The routed experts of a stage: the picks and the hand-off to the CPU, the experts in VRAM a chunk of the run at a time,
//! and all picks' outputs added up once the CPU's have come.

use super::*;
use crate::nemo::ledger::Kept;
use crate::nemo_kernels::{host_words, picked_words};

impl Making<'_> {
    /// The picks and the experts' input, for the GPU and for the CPU, whose part may begin behind the last turn's.
    pub(super) fn choose_experts(&mut self, s: usize) {
        let (of, m) = (self.all(), self.shape.moe);
        self.keep(Buf::R, self.shape.width, Kept::R(s));
        self.product(Tensor::Router, End::Plain, Buf::R, Buf::Logit);
        self.product(Tensor::LatentDown, End::Plain, Buf::R, Buf::Z);
        let bind = [
            row(Buf::Logit, m.experts, of),
            self.weight(Tensor::Bias),
            ledger::slots_of(self.shape, s),
            row(Buf::Z, m.latent, of),
            row(Buf::Picked, picked_words(m.used), of),
            row(Buf::HostIn, host_words(m.latent, m.used), of),
        ];
        self.run(Use::Pick, of, bind, [of.count as u32, 1, 1]);
        self.fetch(Buf::Weight(self.block as u8, Tensor::Input), fetch::BESIDE_THE_PICKS);
        self.keep(Buf::Picked, picked_words(m.used), Kept::Picks(s));
    }

    /// The first chunk's `up`, which stands beside a kernel of the mixer.
    pub(super) fn first_of_the_experts(&mut self, stage: Option<usize>) {
        if let Some(s) = stage {
            self.up(s, self.turn.chunks[0]);
        }
    }

    /// Its `down`, beside another, and the other chunks, which take the same hidden values' room one after another.
    pub(super) fn rest_of_the_experts(&mut self, stage: Option<usize>) {
        let Some(s) = stage else { return };
        self.down(s, self.turn.chunks[0]);
        for of in self.turn.chunks[1..].to_vec() {
            self.up(s, of);
            self.down(s, of);
        }
    }

    fn up(&mut self, s: usize, of: Served) {
        let m = self.shape.moe;
        let bind = [self.whole(Buf::Experts(s as u8)), row(Buf::Picked, picked_words(m.used), of), row(Buf::Z, m.latent, of), fresh(Buf::Hidden, m.used * m.ff, of)];
        self.run(Use::Up(self.shape.two(s)), of, bind, routed_experts::groups(m, self.shape.two(s), false, of.count));
    }

    fn down(&mut self, s: usize, of: Served) {
        let m = self.shape.moe;
        let bind = [self.whole(Buf::Experts(s as u8)), row(Buf::Picked, picked_words(m.used), of), fresh(Buf::Hidden, m.used * m.ff, of), row(Buf::Outs, m.used * m.latent, of)];
        self.run(Use::Down(self.shape.two(s)), of, bind, routed_experts::groups(m, self.shape.two(s), true, of.count));
    }

    /// Behind the CPU's part: every pick's output is there.
    pub(super) fn add_experts(&mut self, s: usize) {
        self.steps.push(Step::Wait(s as u8));
        self.sum_of_the_picks(Buf::Back);
    }

    /// The ten outputs added in the order of the picks, those of picks without a slot from `others`, normed and brought to the
    /// model's width.
    pub(super) fn sum_of_the_picks(&mut self, others: Buf) {
        let (of, m) = (self.all(), self.shape.moe);
        let outputs = m.used * m.latent;
        let bind = [row(Buf::Outs, outputs, of), row(others, outputs, of), row(Buf::Picked, picked_words(m.used), of), self.weight(Tensor::RoutedNorm), row(Buf::Sum, m.latent, of)];
        self.run(Use::Routed, of, bind, [of.count as u32, 1, 1]);
        self.product(Tensor::LatentUp, End::Plain, Buf::Sum, Buf::V);
    }
}
