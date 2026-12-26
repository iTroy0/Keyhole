//! A text as the files of a chat kept on the drive, and back (server/saved.rs keeps them): its rows, which are filed by position,
//! in one file by chunks of positions (`model::Plan`), so that of a text that has grown the new ones alone are written; and what it
//! carries, at its end and at its checkpoints, in a file each, written once and known by its number.
//!
//! **What the files are of.** `layout` says how many bytes each part has, and the server beside it which model files they came
//! from: a chat of others is left alone. Nothing else decides what the bytes are. Not the context's length: a row is where its
//! position says, from the buffer's first byte on, and as wide whatever the context has room for, so a chat kept by one engine is
//! taken back by another with more room or less, if the text fits. Nor how the text was cut into runs, nor where an expert lay:
//! the numbers are the file's and the tokens' alone (`pass.rs`).
//!
//! The places inside the last run are not kept, only the checkpoints: a text taken back goes back to those.

use super::Nemo;
use super::plan::Slice;
use super::state::{Checkpoint, STAYS};
use crate::model::{CHUNK, Piece, Plan, Saved, Stay, serial};
use std::io;
use std::ops::Range;
use std::rc::Rc;

const KINDS: [Stay; STAYS] = [Stay::Start, Stay::Edge, Stay::Branch, Stay::Asked];

impl Nemo {
    pub(super) fn layout(&self) -> Plan {
        let bytes = |of: Vec<Slice>| of.iter().map(|s| s.bytes).collect();
        Plan { units: bytes(self.filed(0..4)), state: bytes(self.carried(0)) }
    }

    /// The checkpoints, in order.
    pub(super) fn states(&self) -> Vec<Saved> {
        let stay = |pos: usize| KINDS.into_iter().find(|&kind| self.places.pinned[kind as usize] == Some(pos));
        self.places.kept.iter().map(|c| Saved { serial: c.serial, pos: c.pos, before: [None; 2], stay: stay(c.pos) }).collect()
    }

    /// The text's end, under a number of its own.
    pub(super) fn end(&self) -> Saved {
        Saved { serial: serial(), pos: self.pos, before: [None; 2], stay: None }
    }

    /// The rows of these blocks of four positions, all of one chunk, to `put` with their places in the file.
    pub(super) fn rows_out(&mut self, plan: &Plan, blocks: Range<usize>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<()> {
        let (rows, mut bytes) = (self.filed(4 * blocks.start..4 * blocks.end), self.places.room());
        self.exec.read(&rows, &mut bytes);
        let mut rest = &bytes[..];
        let done = rows.iter().enumerate().try_for_each(|(unit, s)| {
            let (now, behind) = rest.split_at(s.bytes as usize);
            rest = behind;
            put(plan.at(unit, blocks.start), now)
        });
        self.places.room_back(bytes);
        done
    }

    /// What the text carried at the checkpoint of this number, or with None carries at its end. False: there is no such checkpoint
    /// any more.
    pub(super) fn state_out(&mut self, serial: Option<u64>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<bool> {
        let Some(serial) = serial else {
            let mut bytes = self.places.room();
            self.exec.read(&self.carried(self.copy), &mut bytes);
            let done = put(0, &bytes);
            self.places.room_back(bytes);
            return done.map(|()| true);
        };
        let kept = self.places.kept.iter().find(|c| c.serial == serial);
        kept.map(|c| put(0, &c.bytes)).transpose().map(|put| put.is_some())
    }

    /// Takes a kept text back in the place of the one that is held: the rows before the last of `states`, and those states, each a
    /// checkpoint from then on. `tokens` are the text's up to there, and `fill` gives the bytes of its files. An error leaves the
    /// text empty.
    pub(super) fn take_saved(&mut self, plan: &Plan, states: &[Saved], tokens: &[u32], fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> {
        let pos = tokens.len();
        assert!(*plan == self.layout() && pos <= self.sizes.ctx && states.last().is_some_and(|s| s.pos == pos), "a text of {pos} positions laid out for this model");
        self.rewind(0); // its rows are written over
        self.places.last = None;
        self.makes_room(pos, 1)?;
        let mut room = self.places.room();
        let filled = self.rows_in(plan, pos, &mut room, fill);
        self.places.room_back(room);
        filled?;
        let (mut kept, mut pinned) = (vec![], [None; STAYS]);
        for (i, s) in states.iter().enumerate() {
            let mut bytes = self.places.room();
            bytes.resize(plan.state_bytes() as usize, 0);
            fill(Piece::State(i, 0), &mut bytes)?;
            kept.push(Checkpoint { pos: s.pos, serial: s.serial, bytes: Rc::new(bytes) });
            s.stay.into_iter().for_each(|stay| pinned[stay as usize] = Some(s.pos));
        }
        self.exec.write(&self.carried(self.copy), &kept[kept.len() - 1].bytes);
        self.exec.settle();
        self.holds_another(tokens, self.copy, kept, pinned, None);
        Ok(())
    }

    /// The rows of the first `pos` positions from their file into their places, a chunk at a time through `room`.
    fn rows_in(&mut self, plan: &Plan, pos: usize, room: &mut Vec<u8>, fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> {
        room.resize(plan.chunk() as usize, 0);
        for from in (0..pos).step_by(CHUNK) {
            let (rows, first) = (self.filed(from..pos.min(from + CHUNK)), plan.at(0, from / 4));
            fill(Piece::Rows(first), room)?;
            // The rows of a chunk that the text ends in are moved together: a buffer's stand at the beginning of its part.
            let mut end = 0;
            for (unit, s) in rows.iter().enumerate() {
                let at = (plan.at(unit, from / 4) - first) as usize;
                if at != end {
                    room.copy_within(at..at + s.bytes as usize, end);
                }
                end += s.bytes as usize;
            }
            self.exec.write(&rows, &room[..end]);
        }
        Ok(())
    }
}
