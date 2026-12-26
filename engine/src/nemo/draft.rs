//! A pass that writes: the token at the text's end and up to three drafts behind it in one run, which checks them.
//!
//! The rows of a run have the bits of one token after another, so row i gives the logits of a step there as long as the tokens
//! before it are the text's, and only such rows are shown to `pick`, in order and once a token written. The text is then the one
//! without drafts, whether its tokens are the likeliest or drawn. A draft that `pick` did not say costs time and nothing else:
//! the run left the state behind each of its positions, and the text goes on from the one behind its last token.
//!
//! The drafts are copied from the context where it is believed (`crate::lookup`): what followed the last tokens where they stood
//! before. Elsewhere they are the drafting head's, where one is loaded (`super::head`): its likeliest token, and the likeliest behind
//! that one, while it is sure enough of all of them. A step of the head takes a fifth of what a further position of the run does.

use super::Nemo;
use super::ledger;
use super::pass::Kind;
use super::plan::{Rows, SHORT};
use crate::lookup::Lookup;
use crate::mistral::PICTURE_MARKS;
use crate::sampling::Row;
use std::io;
use std::time::Instant;

/// The least chance that all of a pass's copied drafts are the text. On the reference PC a pass of 1, 2, 3 and 4 positions took 15.8, 21.3,
/// 27.2 and 33.1 ms: the GPU's time hardly grows, but nearly every position has experts of its own for the CPU and the drive.
const FLOOR: f64 = 0.5;
/// And where the head is loaded, which has drafts for a pass that copies none.
const FLOOR_BESIDE_THE_HEAD: f64 = 0.7;
/// The least product of the shares that the head gives its drafts of a pass. It believes itself too much: where it says 0.5 to 0.9, half of
/// its first drafts are the text, from 0.95 on nineteen in twenty.
pub(super) const SURE: f64 = if cfg!(test) { 0.05 } else { 0.75 }; // a small model of made-up numbers is sure of nothing
/// And the least one of a first draft, and of two, behind which the head takes a further step. Behind less the next draft seldom keeps the
/// product at `SURE`, and its step, some 1 ms, is for nothing. On ten recorded replies of 5,300 tokens these three numbers wrote 1.2%
/// faster than 0.85 and a step behind every draft where a pass of 1, 2, 3 and 4 positions takes 18.4, 26.2, 33.8 and 40.8 ms (the 4-bit
/// file), and 2.5 to 3.0% faster at the times of files that VRAM and RAM hold; no floor from 0.7 to 0.8 and no pair about this one was
/// better by half a hundredth in both.
pub(super) const FURTHER: [f64; SHORT - 2] = if cfg!(test) { [0.12, 0.05] } else { [0.95, 0.98] };

/// The copies as this model takes them; None where KEYHOLE_LOOKUP=0 turns them off.
pub(super) fn lookup(head: bool) -> Option<Lookup> {
    Lookup::new(SHORT - 1, if head { |_| FLOOR_BESIDE_THE_HEAD } else { |_| FLOOR })
}

/// Passes that wrote, and the drafts that they checked and that were the text.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Drafted {
    pub(super) passes: usize,
    pub(super) made: usize,
    pub(super) kept: usize,
}

impl Nemo {
    /// Runs `token` and drafts behind it, and asks `pick` for the next token behind it and behind every draft that it named; false
    /// beside a token ends the pass, whose last token picked is not run. An error before the first call of `pick` leaves the text as
    /// it was. One behind it is of experts that were to trade places: the text holds every token that `pick` was shown the logits of.
    pub fn write(&mut self, token: u32, pick: &mut dyn FnMut(Row) -> (u32, bool)) -> io::Result<()> {
        self.takes(&[token])?;
        let room = SHORT.min(self.sizes.rows).min(ledger::logit_rows(&self.sizes)).min(self.sizes.ctx - self.pos) - 1;
        let mut drafts = self.lookup.as_mut().map_or(vec![], |lookup| lookup.copy(self.pos, token, room, &PICTURE_MARKS.map(|mark| mark.1)));
        if drafts.is_empty() && self.has_head() {
            drafts = self.drafts_of_the_head(token, room);
        }
        self.check(&[&[token], &drafts[..]].concat(), pick)
    }

    /// What the head holds likeliest behind `token`, `room` tokens at most, while the product of their shares stays at `SURE`, and at
    /// `FURTHER` for a step more. A step that fails, for an expert or an embedding that cannot be read, ends the pass's drafts; the log hears
    /// of the first.
    fn drafts_of_the_head(&mut self, token: u32, room: usize) -> Vec<u32> {
        let (mut drafts, mut sure, mut token) = (vec![], 1.0, token);
        while drafts.len() < room && (drafts.is_empty() || sure >= FURTHER[drafts.len() - 1]) {
            match self.draft(token, drafts.len()) {
                Ok(draft) => {
                    sure *= draft.share;
                    if sure < SURE {
                        break;
                    }
                    token = draft.token;
                    drafts.push(token);
                }
                Err(e) => {
                    self.head_failed(&e);
                    break;
                }
            }
        }
        drafts
    }

    /// One run of at most `SHORT` tokens, of which the first is the text's and the others are if `pick` says so.
    pub(crate) fn check(&mut self, run: &[u32], pick: &mut dyn FnMut(Row) -> (u32, bool)) -> io::Result<()> {
        let (mut run, pos) = (run, self.pos);
        // A draft's expert or embedding that cannot be read is nobody's: the token alone then.
        if run.len() > 1 && self.run(run, Rows::All, Kind::Written, &mut |_| true).is_err() {
            run = &run[..1];
            self.lookup.iter_mut().for_each(|lookup| lookup.pending.clear());
        }
        let mut kept = 1;
        let done = if run.len() == 1 {
            // The trades go on while the GPU ends the pass, and nothing was given out that an error of theirs would take back.
            self.goes_on(run, Rows::Last, Kind::Written, &mut |_| true)?;
            pick(Row { logits: self.logits(0..1), few: None });
            Ok(())
        } else {
            let began = Instant::now();
            self.exec.given();
            self.stats.gpu += began.elapsed().as_secs_f64();
            while let (next, true) = pick(Row { logits: self.logits(kept - 1..kept), few: None }) {
                if kept == run.len() || run[kept] != next {
                    break;
                }
                kept += 1;
            }
            self.ends(run.len(), kept, Kind::Written)
        };
        let d = &mut self.drafted;
        (d.passes, d.made, d.kept) = (d.passes + 1, d.made + run.len() - 1, d.kept + kept - 1);
        if let Some(lookup) = &mut self.lookup {
            lookup.learn(kept - 1);
            lookup.put(pos, &run[..kept]);
        }
        done
    }

    /// Runs `token` alone and gives the logits behind it, where the run left them: a copy of the real model's took 0.3 ms.
    pub fn step(&mut self, token: u32) -> io::Result<&[f32]> {
        self.takes(&[token])?;
        let pos = self.pos;
        self.goes_on(&[token], Rows::Last, Kind::Written, &mut |_| true)?;
        self.lookup.iter_mut().for_each(|lookup| lookup.put(pos, &[token]));
        Ok(self.logits(0..1))
    }
}
