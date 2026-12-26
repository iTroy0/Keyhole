//! The verdict: whether the shapes proposed are faster than the defaults in a session with the real model.
//!
//! A load has the kernels of both sets (`Opening::shapes`), and its experts stay where they are. A text is read in pieces and gone on
//! with in runs of 1 to `SHORT` positions, as passes that write have; each run goes once untimed, so that what it picks is in RAM, and
//! then three times from the same position: with the defaults, with the proposed shapes and with the defaults again, a different one
//! first each time. What is compared is the time the card is at work in a run, by its own clock. How a gain is told from the noise,
//! and how the session goes on where it cannot be, is Qwen4's rule (`tune::verdict`).
//!
//! Every run's picks and logits are compared too: other bits end the verdict.

use crate::nemo::Nemo;
use crate::nemo::pass::Kind;
use crate::nemo::plan::{Rows, SHORT};
use crate::tune::verdict::{ARMS, Judged, Measured, Round, Timed, rounds};
use std::io;
use std::time::Instant;

/// A round's pieces of a prompt: a long run, one of the few positions of a short message, and one between.
const PIECES: [usize; 3] = [256, 24, 96];
/// A round's runs of each length that a pass writes.
const PASSES: usize = 6;
/// Before the session each of these lengths is run once with either set: one of each that has a shape of its own, and the session's.
const FIRST: [usize; 11] = [1, 2, 3, 4, 5, 11, 19, 24, 67, 96, 256];

impl Nemo {
    /// The shapes that the load made kernels for beside its own run in their place, and the other way round.
    pub(in crate::nemo) fn other_shapes(&mut self) {
        let (shapes, plans) = self.beside.as_mut().expect("a load with two sets of shapes");
        std::mem::swap(shapes, &mut self.sizes.shapes);
        std::mem::swap(plans, &mut self.plans);
    }

    /// `tokens` run behind the text, which stays where it is, with the load's own shapes (set 0) or the others: with `clock` the seconds
    /// that the card was at work, or where nothing says them the whole run's, and what the run left, its picks and then its logits.
    fn once(&mut self, tokens: &[u32], set: usize, clock: bool) -> io::Result<(f64, Vec<u32>)> {
        let (kind, logits, rows) = if tokens.len() <= SHORT { (Kind::Written, Rows::All, tokens.len()) } else { (Kind::Prompt, Rows::Last, 1) };
        if set == 1 {
            self.other_shapes();
        }
        self.clock = clock;
        let began = Instant::now();
        let ran = self.run(tokens, logits, kind, &mut |_| true);
        let seconds = self.worked.unwrap_or_else(|| began.elapsed().as_secs_f64());
        self.clock = false;
        if set == 1 {
            self.other_shapes();
        }
        ran?;
        let mut left = self.routed.clone();
        left.extend(self.logits(0..rows).iter().map(|v| v.to_bits()));
        Ok((seconds, left))
    }
}

/// What a session measured, the last judgment of it (writing, reading, and nothing), and the rounds that it went on for.
pub type Judgment = (Measured, [Judged; 3], [usize; 2]);

/// Runs the session of `base` rounds on `m` over `text`, from its beginning again where it ends, and judges it. An error of the inner kind:
/// the two sets gave other bits, and where. `progress(tokens done, of)`, `going_on(judged, rounds added)` before each round more.
pub fn session(m: &mut Nemo, text: &[u32], base: usize, progress: &mut dyn FnMut(usize, usize), going_on: &mut dyn FnMut(&[Judged; 3], [usize; 2])) -> io::Result<Result<Judgment, String>> {
    let lengths: Vec<usize> = PIECES.into_iter().chain((0..PASSES).flat_map(|_| 1..=SHORT)).collect();
    let round: usize = lengths.iter().sum();
    assert!(text.len() >= round.max(FIRST[FIRST.len() - 1]) && m.still, "{} tokens for rounds of {round}", text.len());
    let began = Instant::now();
    let (mut done, mut total) = (0, 2 * FIRST.iter().sum::<usize>() + (1 + ARMS.len()) * round * base);
    m.rewind(0);
    for count in FIRST {
        let [own, other] = [m.once(&text[..count], 0, false)?.1, m.once(&text[..count], 1, false)?.1];
        if own != other {
            return Ok(Err(format!("a run of {count} positions")));
        }
        done += 2 * count;
        progress(done, total);
    }
    // The runs of each kind so far, by which the first of three turns; and where bits differed.
    let (mut runs, mut differ) = ([0, 0], None);
    let ran = rounds([base, 0], &|| began.elapsed().as_secs_f64(), &mut |r, out| {
        if matches!(r, Round::Pieces { round, .. } if round >= base) {
            total += (1 + ARMS.len()) * round;
        }
        if m.pos() + round > text.len() {
            m.rewind(0);
        }
        for &count in &lengths {
            let at = m.pos();
            let (tokens, writes) = (&text[at..at + count], count <= SHORT);
            let (own, nth) = (m.once(tokens, 0, false)?.1, &mut runs[writes as usize]);
            for j in 0..ARMS.len() {
                let arm = (*nth + j) % ARMS.len();
                let (seconds, left) = m.once(tokens, ARMS[arm], true)?;
                if left != own {
                    differ = Some(format!("a run of {count} positions from {at} on, {}", if ARMS[arm] == 0 { "by the defaults themselves in a second run" } else { "by the proposed shapes" }));
                    return Err(io::Error::other("other bits"));
                }
                (if writes { &mut out.passes } else { &mut out.pieces }).push(Timed { arm, seconds, positions: count, piece: Some(*nth) });
            }
            *nth += 1;
            m.ends(count, count, if writes { Kind::Written } else { Kind::Prompt })?;
            *(if writes { &mut out.written } else { &mut out.read }) += count;
            done += (1 + ARMS.len()) * count;
            progress(done.min(total), total);
        }
        Ok(())
    }, going_on);
    match (ran, differ) {
        (_, Some(why)) => Ok(Err(why)),
        (Ok((mut out, judged, added)), None) => {
            out.seconds = began.elapsed().as_secs_f64();
            Ok(Ok((out, judged, added)))
        }
        (Err(e), None) => Err(e),
    }
}
