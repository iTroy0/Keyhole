//! Going back. A text is held in two ways: keys and values by position, of which those behind the place gone back to are
//! simply written again, and the DeltaProducts' states and windows (`carried`), which sum up every position before. So a copy
//! of those is kept in RAM at some positions, and `rewind` goes to the last of them that is not too far.
//!
//! The state itself has several copies, of which a run reads one and writes others (`delta::copy_behind`): going back to where the
//! last run began, or to any place inside it if it was a short one, is a change of two numbers.
//!
//! What a text is stands here in two lists, `carried` and `filed`, and in `Places`: `park.rs` and `saved.rs` walk them.

use super::ledger;
use super::plan::{Buf, Slice};
use super::shape::Mixer;
use super::Nemo;
use crate::model::{Stay, serial};
use crate::nemo_kernels::delta::{COPIES, copy_behind};
use std::ops::{Range, RangeInclusive};
use std::rc::Rc;

/// Checkpoints kept, beside the pinned ones, one of each kind of `Stay` at most: 32 MB each of the real model.
const CHECKPOINTS: usize = 8;
pub(super) const STAYS: usize = 4;
/// Checkpoints there can be, and one more while the next is taken.
const MOST: usize = CHECKPOINTS + STAYS + 1;
/// Positions from one checkpoint to the next inside a long prompt.
pub(super) const EVERY: usize = 4096;

/// What `carried` held at a position.
#[derive(Clone)]
pub(super) struct Checkpoint {
    pub(super) pos: usize,
    /// Its number, which no other has: the same bytes have it in a parked text and on the drive too.
    pub(super) serial: u64,
    /// A parked text shares them with the text that is held.
    pub(super) bytes: Rc<Vec<u8>>,
}

/// The last run, while the copies of the state that it read and wrote are as it left them.
#[derive(Clone, Copy)]
pub(super) struct Last {
    /// Its first position, and the copy that it began from.
    pos: usize,
    copy: usize,
    /// How many of its positions stand in the text; 0 behind a run so long that the places between were not kept.
    stand: usize,
}

impl Last {
    /// The positions that its copies stand behind.
    pub(super) fn places(&self) -> RangeInclusive<usize> {
        self.pos..=self.pos + self.stand
    }

    /// The copy that stands behind the first `stand` of its positions.
    pub(super) fn copy(&self, stand: usize) -> usize {
        copy_behind(self.copy, self.stand, stand).expect("a copy behind every position that stands")
    }
}

/// The places that a text can go back to.
#[derive(Default)]
pub(super) struct Places {
    /// By position.
    pub(super) kept: Vec<Checkpoint>,
    pub(super) pinned: [Option<usize>; STAYS],
    pub(super) last: Option<Last>,
    /// The lowest position gone back to since it was last asked for: what is filed from there on is no longer what it was.
    pub(super) back: Option<usize>,
    /// The memory of checkpoints that are gone.
    spare: Vec<Vec<u8>>,
}

impl Places {
    /// A checkpoint is gone: its memory is another's, unless a parked text has it too.
    fn lets_go(&mut self, gone: Checkpoint) {
        if self.kept.len() + self.spare.len() < MOST {
            self.spare.extend(Rc::try_unwrap(gone.bytes).ok());
        }
    }

    #[cfg(test)]
    pub(super) fn memory(&self) -> usize {
        self.kept.len() + self.spare.len()
    }

    /// Memory for a checkpoint, or for anything of that size that is given back at once.
    pub(super) fn room(&mut self) -> Vec<u8> {
        self.spare.pop().unwrap_or_default()
    }

    pub(super) fn room_back(&mut self, room: Vec<u8>) {
        if self.kept.len() + self.spare.len() < MOST {
            self.spare.push(room);
        }
    }
}

/// Which of the checkpoints at `at`, in order, leaves for the one just kept, the last: of those that are not pinned the one
/// whose leaving opens the smallest gap for how far back it lies. So they stand the denser the nearer the end. None: no
/// other may leave.
fn leaves(at: &[usize], pinned: &[Option<usize>]) -> Option<usize> {
    let (end, before) = (at[at.len() - 1], |i: usize| if i == 0 { 0 } else { at[i - 1] });
    let gap = |i: usize| (at[i + 1] - before(i)) as f64 / (end - before(i)) as f64;
    (0..at.len() - 1).filter(|&i| !pinned.contains(&Some(at[i]))).min_by(|&i, &j| gap(i).total_cmp(&gap(j)))
}

impl Nemo {
    /// The text goes on by the first `stand` tokens of the run of `count` that was just done.
    pub(super) fn stands(&mut self, count: usize, stand: usize) {
        let copy = copy_behind(self.copy, count, stand).expect("a run of which only the first tokens stand is a short one");
        self.places.last = Some(Last { pos: self.pos, copy: self.copy, stand: if count < COPIES { stand } else { 0 } });
        (self.pos, self.copy) = (self.pos + stand, copy);
    }

    /// What a text carries beside the rows filed by position, in the state's copy `copy`.
    pub(super) fn carried(&self, copy: usize) -> Vec<Slice> {
        let d = &self.shape.delta;
        let deltas = (0..self.shape.blocks.len()).filter(|&b| self.shape.blocks[b].mixer == Mixer::Delta);
        let one = |buf: Buf, words: usize| Slice { buf, at: (copy * 4 * words) as u64, bytes: 4 * words as u64 };
        let before = self.shape.head.then(|| one(Buf::Before, self.shape.width));
        deltas.flat_map(|b| [one(Buf::State(b as u8), d.state()), one(Buf::Window(b as u8), d.window())]).chain(before).collect()
    }

    /// What is filed by position, the rows of these positions: by block the keys, the values and the indexer's keys.
    pub(super) fn filed(&self, at: Range<usize>) -> Vec<Slice> {
        let by_position = ledger::buffers(&self.shape, &self.sizes).into_iter().filter(|buf| matches!(buf, Buf::K(_) | Buf::Values(_) | Buf::I(_)));
        let row = |buf: Buf| ledger::bytes(&self.shape, &self.sizes, buf) / self.sizes.ctx as u64;
        by_position.map(|buf| Slice { buf, at: at.start as u64 * row(buf), bytes: at.len() as u64 * row(buf) }).collect()
    }

    /// Another text stands in the place of the one that was held: its rows are filed, and what it carries lies in the state's copy
    /// `copy`, and in those of `last`. `tokens` are its own.
    pub(super) fn holds_another(&mut self, tokens: &[u32], copy: usize, kept: Vec<Checkpoint>, pinned: [Option<usize>; STAYS], last: Option<Last>) {
        (self.pos, self.copy) = (tokens.len(), copy);
        let places = &mut self.places;
        places.spare.truncate(MOST.saturating_sub(kept.len()));
        let before = std::mem::replace(&mut places.kept, kept);
        before.into_iter().for_each(|c| places.lets_go(c));
        (places.pinned, places.last, places.back) = (pinned, last, None);
        self.lookup.iter_mut().for_each(|lookup| lookup.put(0, tokens)); // drafts are copied from it now
        self.head.iter_mut().for_each(|head| head.seen.takes(tokens, &self.sizes));
    }

    /// Keeps a checkpoint where the text ends, if the last one is `apart` positions back at least.
    pub(super) fn keep(&mut self, apart: usize) {
        if self.pos < self.places.kept.last().map_or(0, |c| c.pos) + apart.max(1) {
            return;
        }
        let mut bytes = self.places.room();
        self.exec.read(&self.carried(self.copy), &mut bytes);
        let places = &mut self.places;
        places.kept.push(Checkpoint { pos: self.pos, serial: serial(), bytes: Rc::new(bytes) });
        loop {
            let at: Vec<usize> = places.kept.iter().map(|c| c.pos).collect();
            if at.iter().filter(|&&pos| !places.pinned.contains(&Some(pos))).count() <= CHECKPOINTS {
                break;
            }
            let Some(i) = leaves(&at, &places.pinned) else { break };
            let gone = places.kept.remove(i);
            places.lets_go(gone);
        }
    }

    /// Makes the memory of every checkpoint there can be, one more than stay, so that no prompt waits for the system to give it;
    /// its bytes.
    pub(super) fn places_ahead(&mut self) -> u64 {
        let one = self.carried(0).iter().map(|s| s.bytes as usize).sum();
        let missing = MOST.saturating_sub(self.places.kept.len() + self.places.spare.len());
        // Not zeros: those the system promises and gives only when they are written.
        self.places.spare.extend((0..missing).map(|_| vec![1; one]));
        ((self.places.kept.len() + self.places.spare.len()) * one) as u64
    }

    /// Keeps the place where the text ends to go back to, until the next call of the same kind or until the text goes back
    /// before it.
    pub fn pin(&mut self, stay: Stay) {
        self.keep(0);
        self.places.pinned[stay as usize] = Some(self.pos).filter(|&pos| pos > 0);
    }

    /// Where `rewind` goes for a text that shares the first `shared` positions with this one.
    pub fn goes_on_from(&self, shared: usize) -> usize {
        if shared >= self.pos {
            return self.pos;
        }
        self.places.kept.iter().map(|c| c.pos).chain(self.places.last.map(|last| shared.min(last.pos + last.stand).max(last.pos))).filter(|&pos| pos <= shared).max().unwrap_or(0)
    }

    /// Goes back to the last place at or before `pos` that the text can go on from, and returns it: the next token is there.
    pub fn rewind(&mut self, pos: usize) -> usize {
        let to = self.goes_on_from(pos);
        if to == self.pos {
            return to;
        }
        while self.places.kept.last().is_some_and(|c| c.pos > to) {
            let gone = self.places.kept.pop().expect("just seen");
            self.places.lets_go(gone);
        }
        self.places.back = Some(self.places.back.map_or(to, |back| back.min(to)));
        self.places.pinned.iter_mut().for_each(|p| *p = p.filter(|&pos| pos <= to));
        if let Some(last) = self.places.last.take().filter(|last| last.places().contains(&to)) {
            // It is as if the run had ended here.
            let stand = to - last.pos;
            self.copy = last.copy(stand);
            self.places.last = Some(Last { stand, ..last });
        } else {
            let carried = self.carried(self.copy);
            match self.places.kept.last().filter(|c| c.pos == to) {
                Some(c) => self.exec.write(&carried, &c.bytes),
                None => self.exec.write(&carried, &vec![0; carried.iter().map(|s| s.bytes as usize).sum()]),
            }
        }
        self.pos = to;
        to
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_one_that_leaves() {
        let mut at: Vec<usize> = vec![];
        for pos in (1..=64).map(|i| i * EVERY) {
            at.push(pos);
            if at.len() > CHECKPOINTS + 1 {
                at.remove(leaves(&at, &[Some(EVERY)]).unwrap());
            }
        }
        assert_eq!((at[0], at.len(), at[at.len() - 2..].to_vec()), (EVERY, 9, vec![63 * EVERY, 64 * EVERY]));
        assert!(at.windows(3).skip(1).all(|w| w[2] - w[1] <= w[1] - w[0]), "denser towards the end: {at:?}");
        assert_eq!(leaves(&[5, 9], &[Some(5)]), None);
    }
}
