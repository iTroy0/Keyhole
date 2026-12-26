//! A text parked in RAM and taken back, for a server that serves conversations in turn (server/park.rs): the same bytes in the
//! same places, so that it goes on, and goes back, as if it had never left.
//!
//! What is copied is what `state.rs` lists: the rows filed by position up to the text's end, and what the text carries, at its
//! end and in the copies of the state that the last run left, so that the places inside that run are there again too. The
//! checkpoints are in RAM already: the parked text and the one that is held share those they have in common, and each has all of
//! its own. The attention's sort keys (`Buf::Keys`) are a run's, and no part of the text.
//!
//! The copy is in the process's own memory, which the system may page out, and not in memory that the GPU sees: that counts
//! against what Windows lets a card have of the RAM, which the experts take (qwen4/park.rs says what came of it). The bytes go
//! through the two pieces of staging memory that every checkpoint goes through (`Exec::read`, `Exec::write`).

use super::Nemo;
use super::plan::Slice;
use super::state::{Checkpoint, Last, STAYS};
use crate::model::Parked;
use std::io;

/// A text in RAM.
pub(super) struct Text {
    copy: usize,
    kept: Vec<Checkpoint>,
    pinned: [Option<usize>; STAYS],
    last: Option<Last>,
    /// What `Nemo::whole` lists, one behind another.
    bytes: Vec<u8>,
}

impl Nemo {
    /// The memory of a text of `pos` positions that ends in the state's copy `copy`, but for its checkpoints.
    fn whole(&self, pos: usize, copy: usize, last: Option<Last>) -> Vec<Slice> {
        let mut copies: Vec<usize> = last.iter().flat_map(|last| (0..last.places().count()).map(|stand| last.copy(stand))).chain([copy]).collect();
        copies.sort_unstable();
        copies.dedup();
        copies.into_iter().flat_map(|copy| self.carried(copy)).chain(self.filed(0..pos)).collect()
    }

    /// The RAM that `park` takes. All its checkpoints are counted, those too that the text held next has as well: it may let go
    /// of them at any time.
    pub(super) fn park_bytes(&self) -> u64 {
        let whole = self.whole(self.pos, self.copy, self.places.last);
        whole.iter().map(|s| s.bytes).sum::<u64>() + self.places.kept.iter().map(|c| c.bytes.len() as u64).sum::<u64>()
    }

    /// The text as a copy, which stays as it is itself. None where the system has no RAM for it.
    pub(super) fn park(&mut self) -> Option<Parked> {
        let (whole, mut bytes) = (self.whole(self.pos, self.copy, self.places.last), vec![]);
        bytes.try_reserve_exact(whole.iter().map(|s| s.bytes as usize).sum()).ok()?;
        self.exec.read(&whole, &mut bytes);
        let places = &self.places;
        let mut to: Vec<usize> = places.kept.iter().map(|c| c.pos).chain(places.last.iter().flat_map(Last::places)).collect();
        to.sort_unstable();
        let text = Text { copy: self.copy, kept: places.kept.clone(), pinned: places.pinned, last: places.last, bytes };
        Some(Parked::new(text, self.pos, to, self.park_bytes()))
    }

    /// Takes a parked text back in the place of the one that is held. `tokens` are its own. An error leaves the one that is held.
    pub(super) fn unpark(&mut self, text: Text, tokens: &[u32]) -> io::Result<()> {
        self.makes_room(tokens.len(), 1)?;
        self.exec.write(&self.whole(tokens.len(), text.copy, text.last), &text.bytes);
        self.exec.settle();
        self.holds_another(tokens, text.copy, text.kept, text.pinned, text.last);
        Ok(())
    }
}
