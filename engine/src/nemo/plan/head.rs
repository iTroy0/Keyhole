//! The drafting head's steps: the entries that every run of the model files for it, and a draft.
//!
//! It takes a token's embedding and what the output matrix read behind the position before (`Buf::X` at a run's end), each normed and
//! multiplied by its half of a matrix, and adds the two: x. Its block is an attention with experts like the model's, by whose steps it
//! goes, on one plain residual (`Shape::head_joints`).

use super::*;

impl Making<'_> {
    /// x of the turn's positions, which `reads` takes; `then` is the matrix behind it. What `Buf::Before` holds of the position before the
    /// turn is the first row's, the others' is in the run itself. `kept`: what the state's copies stand behind is put there too.
    fn enter(&mut self, reads: &[(Buf, Buf)], then: Buf, kept: bool) {
        let (of, width) = (self.all(), self.shape.width);
        let of_block = |t: Tensor| Buf::Weight(self.shape.blocks.len() as u8, t);
        (self.block, self.joint) = (self.shape.blocks.len(), self.shape.joints().len() as u64);
        self.joint(Write::Start, &[Buf::Embed], &[(of_block(Tensor::EmbedNorm), Buf::R)], of_block(Tensor::EmbedIn));
        let first = Slice { buf: Buf::Y, at: 0, bytes: 4 * width as u64 };
        self.run(Use::Before, of, [self.whole(Buf::Before), first], carry::before_groups(width));
        if of.count > 1 {
            let others = row(Buf::X, width, Served { count: of.count - 1, ..of });
            self.steps.push(Step::Copy { from: others, to: Slice { buf: Buf::Y, at: first.bytes, ..others } });
        }
        if kept {
            self.run(Use::Behind, of, [row(Buf::X, width, of), self.whole(Buf::Before)], carry::behind_groups(width, of.count));
        }
        self.joint(Write::Start, &[Buf::Y], &[(of_block(Tensor::StateNorm), Buf::X)], of_block(Tensor::StateIn));
        self.product(Tensor::EmbedIn, End::Plain, Buf::R, Buf::U);
        self.product(Tensor::StateIn, End::Plain, Buf::X, Buf::V);
        self.joint(Write::Two, &[Buf::U, Buf::V], reads, then);
    }

    /// The keys, values and indexer keys of the run's positions, for drafts behind them: they need neither the attention nor an expert.
    /// The CPU has its logits before. A long run's turns go one behind another: each begins from what the one before it left.
    pub(super) fn entries(&mut self, turns: &[Turn]) {
        self.steps.push(Step::Given);
        let b = self.shape.blocks.len() as u8;
        let own = |t: Tensor| Buf::Weight(b, t);
        self.in_turns(turns, |m| {
            m.enter(&[(own(Tensor::MixerNorm), Buf::X)], own(Tensor::Input), true);
            m.product(Tensor::Input, End::Plain, Buf::X, Buf::Wide);
            m.file();
        });
    }

    /// A step for one token, which files its entry too, and what the next step of this kind takes for what stands before it.
    pub(super) fn draft(&mut self) {
        let (of, width, b) = (self.all(), self.shape.width, self.shape.blocks.len());
        let own = |t: Tensor| Buf::Weight(b as u8, t);
        self.enter(&[(own(Tensor::MixerNorm), Buf::X), (own(Tensor::MoeNorm), Buf::R)], own(Tensor::Router), false);
        self.block(b);
        let from = row(Buf::X, width, of);
        let own = carry::OWN[(self.run.copy == carry::OWN[0]) as usize];
        self.steps.push(Step::Copy { from, to: Slice { buf: Buf::Before, at: own as u64 * from.bytes, ..from } });
        // The matrix is held by rows, so fewer workgroups are its first rows. The text's other tokens have theirs in a matrix of their own.
        let (weights, list, seen) = (self.shape.output(), self.sizes.list, self.sizes.seen);
        for (matrix, rows, some, first) in [(Buf::Output, self.shape.vocab, list, 0), (Buf::Seen, seen, seen, list)].into_iter().filter(|of| of.2 > 0) {
            let shape = self.sizes.shapes.of(weights, rows, width, 1);
            let what = Use::Product { weights, rows, cols: width, end: End::Plain, shape, first: 0, all: rows };
            self.run(what, of, [self.whole(matrix), from, Slice { buf: Buf::HostLogits, at: 4 * first as u64, bytes: 4 * some as u64 }], products::groups(some, 1, shape));
        }
    }
}
