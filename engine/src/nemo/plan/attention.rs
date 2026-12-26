//! The attention up to its last product: every position's key, value and indexer key filed first, then the turn a round at a
//! time. Where the turn's last position sees more positions than the attention reads, the indexer scores and chooses for
//! every round; the kernels leave the rows that see fewer alone.

use super::*;

impl Making<'_> {
    /// Every position's key, value and indexer key, out of `Buf::Wide`.
    pub(super) fn file(&mut self) {
        let (of, b) = (self.all(), self.block as u8);
        let bind = [self.weight(Tensor::KeyNorm), row(Buf::Wide, self.shape.attention.rows(), of), self.whole(Buf::K(b)), self.whole(Buf::Values(b)), self.whole(Buf::I(b))];
        self.run(Use::File, of, bind, [of.count as u32, 1, 1]);
    }

    pub(super) fn attention(&mut self, stage: Option<usize>) {
        let (of, a, width, b) = (self.all(), self.shape.attention, self.shape.width, self.block as u8);
        let choosing = self.choosing();
        let each = |n: usize| [n as u32, 1, 1];
        self.product(Tensor::Input, End::Plain, Buf::X, Buf::Wide);
        if choosing {
            let bind = [self.weight(Tensor::QueryNorm), row(Buf::X, width, of), row(Buf::Y, width, of)];
            self.run(Use::LayerNorm, of, bind, each(of.count));
        }
        self.first_of_the_experts(stage);
        let filed = [Buf::K(b), Buf::Values(b), Buf::I(b)].map(|buf| self.whole(buf));
        self.file();
        if choosing {
            self.product(Tensor::IdxQuery, End::Plain, Buf::Y, Buf::IdxQuery);
            self.product(Tensor::IdxWeight, End::Plain, Buf::X, Buf::IdxWeight);
        }
        self.rest_of_the_experts(stage);

        for of in self.turn.rounds.clone() {
            let n = of.count;
            let chosen = row(Buf::Chosen, a.top, of);
            if choosing {
                let (t, keys) = (indexer::score_rows(n), fresh(Buf::Keys, self.sizes.ctx, of));
                let bind = [row(Buf::IdxQuery, a.idx_heads * a.idx_key, of), row(Buf::IdxWeight, a.idx_heads, of), filed[2], keys];
                self.run(Use::Scores(t), of, bind, indexer::score_groups(self.sizes.ctx, n, t));
                self.run(Use::Choose, of, [keys, chosen], each(n));
            }
            let chosen = choosing.then_some(chosen);
            let way = attend::way(n);
            let (soft, total) = (fresh(Buf::Soft, way.words(a), of), fresh(Buf::Total, a.queries, of));
            let classes = fresh(Buf::Classes, a.queries * attend::CLASSES * a.head, of);
            let bind = [row(Buf::Wide, a.rows(), of), filed[0]].into_iter().chain(chosen).chain([soft]);
            self.run(Use::Attend(choosing, way), of, bind, way.score_groups(a, n));
            self.run(Use::Soft(way), of, [soft, total], way.soft_groups(a, n));
            let bind = [soft, filed[1]].into_iter().chain(chosen).chain([classes]);
            self.run(Use::Values(choosing, way), of, bind, way.value_groups(a, n));
            self.run(Use::Join, of, [classes, total, row(Buf::Mid, a.inner(), of)], each(n));
        }
    }
}
