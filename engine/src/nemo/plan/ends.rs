//! The streams, from the embedding on, and what is read from them behind the last block: the joints and the logits.

use super::*;
use crate::nemo::shape::Ffn;
use crate::nemo_kernels::streams::JOINT;

impl Making<'_> {
    /// The embedding into the three streams, and what the first block reads.
    pub(super) fn start(&mut self) {
        self.joint(Write::Start, &[Buf::Embed], &self.next(0), self.first_of(0));
    }

    /// What block `b` reads before its mixer, each read as its norm and where it goes: the mixer's input, and that of its
    /// router and latent. Behind the last block it is the output's input, and so it is behind the drafting head's.
    pub(super) fn next(&self, b: usize) -> Vec<(Buf, Buf)> {
        let own = self.shape.blocks.len();
        if b > own {
            return vec![(Buf::Weight(own as u8, Tensor::HeadNorm), Buf::X)];
        }
        let Some(block) = self.shape.blocks.get(b) else { return vec![(Buf::EndNorm, Buf::X)] };
        let mut reads = vec![(Buf::Weight(b as u8, Tensor::MixerNorm), Buf::X)];
        if let Ffn::Experts(_) = block.ffn {
            reads.push((Buf::Weight(b as u8, Tensor::MoeNorm), Buf::R));
        }
        reads
    }

    /// The matrix that is the first to read what `next(b)` leaves.
    pub(super) fn first_of(&self, b: usize) -> Buf {
        match self.shape.blocks.get(b).map(|block| block.ffn) {
            Some(Ffn::Experts(_)) => Buf::Weight(b as u8, Tensor::Router),
            Some(_) => Buf::Weight(b as u8, Tensor::Input),
            None => Buf::Output,
        }
    }

    /// The next of `Shape::joints`: `from` written into the streams, then the reads. `then` is the matrix behind it.
    pub(super) fn joint(&mut self, write: Write, from: &[Buf], reads: &[(Buf, Buf)], then: Buf) {
        let (of, width) = (self.all(), self.shape.width);
        let numbers = Slice { buf: Buf::Joints, at: self.joint * JOINT_BYTES, bytes: 4 * JOINT as u64 };
        self.joint += 1;
        let bind: Vec<Slice> = [numbers]
            .into_iter()
            .chain(reads.iter().map(|&(norm, _)| self.whole(norm)))
            .chain(from.iter().map(|&buf| row(buf, width, of)))
            .chain([row(Buf::Streams, 3 * width, of)])
            .chain(reads.iter().map(|&(_, to)| row(to, width, of)))
            .collect();
        self.run(Use::Streams(write, reads.len()), of, bind, streams::groups(of.count));
        self.fetch(then, fetch::BESIDE_A_JOINT);
    }

    /// The logits of the rows asked for, `Sizes::logits` at a time or as many as a turn has, into RAM.
    pub(super) fn logits(&mut self) {
        let asked = match self.run.logits {
            Rows::None => return,
            Rows::Last => self.run.count - 1..self.run.count,
            Rows::All => 0..self.run.count,
        };
        let (width, vocab) = (self.shape.width, self.shape.vocab);
        let most = self.sizes.logits.min(self.sizes.rows);
        for first in asked.clone().step_by(most) {
            let of = self.serve(first, most.min(asked.end - first));
            // Straight into RAM: a copy behind the product took another 0.1 ms.
            let to = row(Buf::HostLogits, vocab, Served { within: first - asked.start, ..of });
            let whole = Part { weights: self.shape.output(), rows: vocab, at: 0, first: 0 };
            self.multiply(self.whole(Buf::Output), vec![whole], (vocab, width, End::Plain), of, row(Buf::X, width, of), to);
        }
    }
}
