//! Experts where late keys will go, and where a long run keeps its numbers. A context's keys, values and indexer keys take their whole
//! room in VRAM at the load, and lie there by position from their buffer's first byte on: while the text is short, all but the first of
//! it is empty. So are the buffers of a run's rows, made for 4,096 positions, while a reply is written by four at most. Experts lie in what
//! is empty until the text or a run comes (`Reach`).
//!
//! **The blocks.** A block of VRAM holds some of those buffers one behind another, and behind them room that is the experts' alone. Some
//! stages share it: each stage's buffer of experts (`Buf::Experts`) is all of the block, and a **slot** is a place in it for one expert of
//! one stage, as large as that stage's experts are (`Spot`). The slots are dealt from the ends of what is empty backwards, those that are
//! free the longest first, each to the stage in which one more expert is worth the most (`worth`): so a block's memory is divided well among
//! its stages at any length of the text, and as it grows they lose first what was worth the least.
//!
//! **Who may write when.** Neither the graphics interface nor a kernel knows that two buffers share memory. The rule is kept here: no
//! expert is in a slot that the text or the run has reached (`Nemo::makes_room`, before each run and before anything else that files
//! rows), and memory changes hands only behind `Exec::settle`, which waits for all that used it before. A run finds every slot as it
//! will stay until its end.
//!
//! A run takes back the rows it has and no more: on the real model one of 300 positions some 35 slots, one of 1,060 some 80, one of 4,096
//! some 160. The scratch of a long run stays its own: it is needed whole by the shortest of them, so its 48 experts would travel out and in
//! for every prompt of 128 tokens or more.
//!
//! An expert that leaves goes into RAM as one that is traded does. The slots are filled again at the end of a prompt, when the text may be
//! another and shorter one: with the experts of RAM that were used most lately (`Nemo::for_the_reply`), none of them read for it.

use super::ledger;
use super::moves::Move;
use super::plan::{Buf, MOVING, SHORT, Sizes};
use super::shape::Shape;
use super::Nemo;
use crate::nemo_kernels::NONE;
use std::cmp::Reverse;
use std::io;
use std::time::Instant;

/// Positions of the text, and of a run: of a slot, the most that leave it alone; of a model, those that no slot with an expert is in the
/// way of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Reach {
    pub text: usize,
    pub run: usize,
}

impl Reach {
    /// Of a slot that is the experts' alone.
    pub const ALWAYS: Reach = Reach { text: usize::MAX, run: usize::MAX };

    /// Whether a slot that is free for as much as `until` is free now.
    fn lasts(self, until: Reach) -> bool {
        self.text <= until.text && self.run <= until.run
    }

    fn and(self, other: Reach) -> Reach {
        Reach { text: self.text.min(other.text), run: self.run.min(other.run) }
    }
}

/// Buffers that share a block of memory: each with its first byte there and its bytes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Block {
    pub bytes: u64,
    pub buffers: Vec<(Buf, u64, u64)>,
}

/// A slot: its first byte in its stage's buffer of experts, and how long it is free.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Spot {
    pub at: u64,
    pub until: Reach,
}

/// Where the experts lie, and what they share memory with.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Layout {
    pub blocks: Vec<Block>,
    /// Each stage's slots, and the bytes of its buffer (`Sizes::experts`).
    pub spots: Vec<Vec<Spot>>,
    pub experts: Vec<u64>,
}

/// What the rows of a buffer are of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Of {
    /// The text's positions.
    Text,
    /// Those of a run, or of its turn, round or chunk; a run of more than so many needs all.
    Run(usize),
}

/// A buffer whose rows are needed from the first on: its bytes, and those of a row.
struct Rows {
    buf: Buf,
    bytes: u64,
    row: u64,
    of: Of,
}

impl Rows {
    /// How long the bytes from `from` on of the buffer are free.
    fn free(&self, from: u64) -> Reach {
        let rows = (from / self.row) as usize;
        match self.of {
            Of::Text => Reach { text: rows, ..Reach::ALWAYS },
            Of::Run(most) => Reach { run: rows.min(most), ..Reach::ALWAYS },
        }
    }
}

/// How a stage's picks spread over its 512 experts, for each of the model's 28 stages and the drafting head's: what a first expert in VRAM
/// is worth, as a logarithm in hundredths, and over how many experts that falls by a factor of e. In the first six the picks fall on many,
/// in others on few: with 167 experts a stage VRAM served 63 to 95% of them. Fitted to what 56 to 352 experts a stage missed of the
/// written tokens' picks in ten recorded conversations (six for the head), with a half-life of 32 tokens and four trades a token. Of the 4,680 experts
/// that a card of 16 GB holds of the 3-bit files, dealt so, VRAM served 84.8% of the picks for 83.7, and the GPU waited 0.48 ms a pass for the
/// processor in place of 0.83.
const SPREADS: [(i8, u8); 29] = [
    (-27, 223), (-27, 226), (-24, 213), (-5, 157), (-20, 197), (-5, 165), (2, 118), (13, 107), (-5, 138), (1, 86),
    (13, 94), (3, 95), (10, 108), (8, 94), (12, 114), (6, 74), (10, 109), (10, 87), (9, 123), (10, 110),
    (5, 103), (-11, 79), (-4, 86), (10, 83), (-6, 99), (3, 98), (12, 105), (-2, 129), (-11, 139),
];

/// What one more expert of a stage in VRAM is worth beside the `has` that it has there, as a logarithm. The stages of any other model are alike.
fn worth(shape: &Shape, stage: usize, has: usize) -> f64 {
    let (first, falls) = if (shape.stages.len(), shape.moe.experts) == (28, 512) { SPREADS[stage] } else { (0, 100) };
    first as f64 / 100.0 - has as f64 / falls as f64
}

/// The buffers that experts share memory with.
fn shared(shape: &Shape, sizes: &Sizes) -> Vec<Rows> {
    use Buf::*;
    let short = if sizes.scratch > 0 { sizes.long_from - 1 } else { usize::MAX };
    let rows = |buf: Buf| match buf {
        K(_) | Values(_) | I(_) => Some((sizes.ctx, Of::Text)),
        Streams | X | U | Z | Picked | Outs => Some((sizes.long, Of::Run(usize::MAX))),
        R | Y | V | Wide | Mid | IdxQuery | IdxWeight | Chosen | Logit | Sum => Some((sizes.rows, Of::Run(usize::MAX))),
        Keys | Soft | Total | Classes => Some((sizes.round, Of::Run(usize::MAX))),
        // The helpings of a long run have it whole.
        Hidden => Some((sizes.chunk, Of::Run(short))),
        _ => None,
    };
    let all = ledger::buffers(shape, sizes).into_iter().filter_map(|buf| rows(buf).map(|rows| (buf, rows)));
    all.map(|(buf, (rows, of))| (buf, ledger::bytes(shape, sizes, buf), rows as u64, of)).map(|(buf, bytes, rows, of)| Rows { buf, bytes, row: bytes / rows, of }).collect()
}

/// The least that a slot must be free for: a text of so many positions, as nearly every conversation comes to have, and a pass that writes.
const TEXT: usize = 4096;
fn least(sizes: &Sizes) -> Reach {
    Reach { text: TEXT.min(sizes.long), run: SHORT.min(sizes.rows) }
}

/// These buffers in so many heaps, the longest first, each to the heap that has the fewest bytes so far.
fn dealt(mut all: Vec<Rows>, heaps: usize) -> Vec<Vec<Rows>> {
    let mut dealt: Vec<(u64, Vec<Rows>)> = (0..heaps).map(|_| (0, vec![])).collect();
    all.sort_by_key(|rows| Reverse(rows.bytes));
    for rows in all {
        let to = dealt.iter_mut().min_by_key(|heap| heap.0).expect("a heap");
        to.0 += rows.bytes;
        to.1.push(rows);
    }
    dealt.into_iter().map(|heap| heap.1).collect()
}

/// A stretch of a block that is empty while the text and a run are at their least: the end of a buffer's rows, or the experts' own.
struct Stretch {
    from: u64,
    to: u64,
    /// The buffer whose rows it is of, by its place in the block; in a block without one it is the experts' own.
    of: usize,
}

/// Buffers one behind another in a block, each with its first byte.
struct Heap {
    buffers: Vec<(u64, Rows)>,
    /// Where they end.
    end: u64,
}

impl Heap {
    fn new(all: impl Iterator<Item = Rows>) -> Heap {
        let (mut buffers, mut end) = (vec![], 0u64);
        for rows in all {
            let at = end;
            end = (at + rows.bytes).next_multiple_of(256);
            buffers.push((at, rows));
        }
        Heap { buffers, end }
    }

    /// How long the bytes from `from` on are free, up to the end of the stretch they are in.
    fn free(&self, from: u64, of: usize) -> Reach {
        match self.buffers.get(of) {
            Some((at, rows)) if from < at + rows.bytes => rows.free(from - at),
            _ => Reach::ALWAYS,
        }
    }

    /// The stretches that are free for `least` at least, with `own` bytes behind the buffers.
    fn stretches(&self, least: Reach, own: u64) -> Vec<Stretch> {
        let all = self.buffers.iter().enumerate().map(|(of, (at, rows))| {
            let needed = match rows.of {
                Of::Text => least.text as u64 * rows.row,
                Of::Run(most) if least.run <= most => least.run as u64 * rows.row,
                Of::Run(_) => rows.bytes,
            };
            let to = self.buffers.get(of + 1).map_or(self.end + own, |next| next.0);
            Stretch { from: (at + needed.min(rows.bytes)).next_multiple_of(256), to, of }
        });
        // More blocks than there are buffers, as a card with much memory has them, leave some to the experts alone.
        all.chain(self.buffers.is_empty().then_some(Stretch { from: 0, to: own, of: 0 })).filter(|s| s.from < s.to).collect()
    }
}

impl Layout {
    /// Each stage's experts in a buffer of their own, `n` of them, and nothing shared.
    pub fn apart(shape: &Shape, n: usize) -> Layout {
        let spots = shape.all_stages().map(|s| (0..n as u64).map(|i| Spot { at: i * ledger::expert_bytes(shape, s), until: Reach::ALWAYS }).collect()).collect();
        Layout { blocks: vec![], spots, experts: ledger::apart(shape, n) }
    }

    /// Experts of all stages in `own` bytes of memory of their own, and others where rows will go. A block is of `most` bytes at most, the
    /// longest buffer that a kernel can bind: None where that is too little.
    pub fn shared(shape: &Shape, sizes: &Sizes, own: u64, most: u64) -> Option<Layout> {
        // As many blocks as there are attentions, whose rows are then alike in each; more where that makes them too long.
        let attentions = ledger::buffers(shape, sizes).into_iter().filter(|buf| matches!(buf, Buf::K(_))).count();
        let stages = shape.all_stages().len();
        (attentions.clamp(1, stages)..=stages).map(|blocks| Layout::in_blocks(shape, sizes, own, blocks)).find(|layout| layout.blocks.iter().all(|block| block.bytes <= most))
    }

    fn in_blocks(shape: &Shape, sizes: &Sizes, own: u64, count: usize) -> Layout {
        let (all, least) = (shape.all_stages().len(), least(sizes));
        let one: Vec<u64> = shape.all_stages().map(|s| ledger::expert_bytes(shape, s)).collect();
        let stages: Vec<Vec<usize>> = (0..count).map(|b| (b..all).step_by(count).collect()).collect();
        // The text's rows and a run's each by themselves, so that the blocks are alike in both.
        let (text, run): (Vec<Rows>, Vec<Rows>) = shared(shape, sizes).into_iter().partition(|rows| rows.of == Of::Text);
        let heaps: Vec<Heap> = dealt(run, count).into_iter().zip(dealt(text, count)).map(|(run, text)| Heap::new(run.into_iter().chain(text))).collect();

        // Those of a block's stages that have not all their experts yet, first the one in which another is worth the most.
        let by_worth = |b: usize, has: &dyn Fn(usize) -> usize| {
            let mut order: Vec<(usize, f64)> = stages[b].iter().filter(|&&s| has(s) < shape.moe.experts).map(|&s| (s, worth(shape, s, has(s)))).collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1));
            order
        };

        // Room of their own to those blocks in which one more expert is worth the most while a quarter of the context is full. By an expert of a
        // block's stages in the mean, whole pieces of 256 bytes.
        let quarter = Reach { text: least.text.max(sizes.ctx / 4), ..least };
        let means: Vec<u64> = stages.iter().map(|of| of.iter().map(|&s| one[s]).sum::<u64>() / of.len() as u64 / 256 * 256).collect();
        let (mut has, mut owns, mut left) = (vec![0; all], vec![0u64; count], own);
        for (b, heap) in heaps.iter().enumerate() {
            for _ in 0..heap.stretches(quarter, 0).iter().map(|s| (s.to - s.from) / means[b]).sum() {
                by_worth(b, &|s| has[s]).first().inspect(|(s, _)| has[*s] += 1);
            }
        }
        loop {
            let open = (0..count).rev().filter(|&b| means[b] <= left).filter_map(|b| by_worth(b, &|s| has[s]).first().map(|&(s, worth)| (b, s, worth)));
            let Some((b, s, _)) = open.max_by(|a, b| a.2.total_cmp(&b.2)) else { break };
            (has[s], owns[b], left) = (has[s] + 1, owns[b] + means[b], left - means[b]);
        }

        let (mut blocks, mut spots, mut experts) = (vec![], vec![vec![]; all], vec![0; all]);
        for (b, (heap, own)) in heaps.into_iter().zip(owns).enumerate() {
            let mut open = heap.stretches(least, own);
            loop {
                // The first of them gets the place that is free the longest: at the end of one of the stretches, as far as it is free yet.
                let place = by_worth(b, &|s| spots[s].len()).into_iter().find_map(|(s, _)| {
                    let fits = open.iter().enumerate().filter(|(_, stretch)| stretch.to - stretch.from >= one[s]);
                    let ends = fits.map(|(i, stretch)| (i, Spot { at: stretch.to - one[s], until: heap.free(stretch.to - one[s], stretch.of) }));
                    ends.max_by_key(|(i, spot)| (spot.until.run, spot.until.text, Reverse(*i))).map(|(i, spot)| (s, i, spot))
                });
                let Some((s, i, spot)) = place else { break };
                open[i].to = spot.at;
                spots[s].push(spot);
            }
            // A buffer has room for one expert at least, as a kernel cannot bind nothing.
            let bytes = (heap.end + own).max(stages[b].iter().map(|&s| one[s]).max().expect("a stage"));
            stages[b].iter().for_each(|&s| experts[s] = bytes);
            let these = stages[b].iter().map(|&s| (Buf::Experts(s as u8), 0, bytes));
            blocks.push(Block { bytes, buffers: heap.buffers.into_iter().map(|(at, rows)| (rows.buf, at, rows.bytes)).chain(these).collect() });
        }
        Layout { blocks, spots, experts }
    }

    /// Whether a buffer is in one of the blocks.
    pub fn has(&self, buf: Buf) -> bool {
        self.blocks.iter().flat_map(|block| &block.buffers).any(|b| b.0 == buf)
    }

    /// Slots that no row ever reaches.
    #[cfg(test)]
    pub fn own(&self) -> usize {
        self.spots.iter().flatten().filter(|spot| spot.until == Reach::ALWAYS).count()
    }
}

/// What a model knows of its slots.
pub(super) struct Room {
    spots: Vec<Vec<Spot>>,
    /// Text and runs may go so far without a slot that holds an expert being reached.
    now: Reach,
    least: Reach,
}

impl Room {
    /// As a load finds it: every slot free that is free for the least there is.
    pub(super) fn new(layout: Layout, sizes: &Sizes) -> Room {
        let least = least(sizes);
        let mut room = Room { spots: layout.spots, now: least, least };
        room.is_clear_of(least);
        room
    }

    /// Whether no stage ever has an expert in VRAM.
    pub(super) fn none(&self) -> bool {
        self.spots.iter().all(Vec::is_empty)
    }

    /// Slots that no row ever reaches.
    #[cfg(test)]
    pub(super) fn own(&self) -> usize {
        self.spots.iter().flatten().filter(|spot| spot.until == Reach::ALWAYS).count()
    }

    /// Slots of a stage, free or not, and whether no row ever reaches any.
    #[cfg(test)]
    pub(super) fn all(&self, stage: usize) -> (usize, bool) {
        (self.spots[stage].len(), self.spots[stage].iter().all(|spot| spot.until == Reach::ALWAYS))
    }

    /// Where a slot of a stage begins in its buffer.
    pub(super) fn at(&self, stage: usize, slot: u32) -> u64 {
        self.spots[stage][slot as usize].at
    }

    /// The slots of a stage that may hold an expert now, those that may the longest first.
    pub(super) fn free(&self, stage: usize) -> Vec<u32> {
        let until = |slot: u32| self.spots[stage][slot as usize].until;
        let mut slots: Vec<u32> = (0..self.spots[stage].len() as u32).filter(|&slot| self.now.lasts(until(slot))).collect();
        slots.sort_by_key(|&slot| Reverse((until(slot).run, until(slot).text)));
        slots
    }

    /// Slots of a stage that a text of so many positions leaves to experts while a reply is written.
    pub(super) fn lasting(&self, stage: usize, text: usize) -> usize {
        let to = self.reach(text, 1);
        self.spots[stage].iter().filter(|spot| to.lasts(spot.until)).count()
    }

    /// No slot that `to` reaches holds an expert: so far text and runs may go now, and on to where the next slot is.
    fn is_clear_of(&mut self, to: Reach) {
        self.now = self.spots.iter().flatten().map(|spot| spot.until).filter(|&until| to.lasts(until)).fold(Reach::ALWAYS, Reach::and);
    }

    /// `text` positions and a run of `run`, or what is always left to them.
    fn reach(&self, text: usize, run: usize) -> Reach {
        Reach { text: text.max(self.least.text), run: run.max(self.least.run) }
    }
}

impl Nemo {
    /// Before anything files the rows of a text of `text` positions, or a run of `run` goes: the experts in their way leave VRAM. An
    /// error leaves some of them there, and the rows must not be written.
    pub(super) fn makes_room(&mut self, text: usize, run: usize) -> io::Result<()> {
        let to = self.room.reach(text, run);
        if to.lasts(self.room.now) {
            return Ok(());
        }
        let (began, experts) = (Instant::now(), self.shape.moe.experts);
        self.all_landed(); // what used the memory is done with it, and `Buf::Leaving` is free
        let held = self.slot.iter().enumerate().filter(|(_, slot)| **slot != NONE);
        let leave = held.filter(|&(id, &slot)| !to.lasts(self.room.spots[id / experts][slot as usize].until));
        let leave: Vec<Move> = leave.map(|(id, &slot)| Move { stage: id / experts, slot, comes: None, goes: Some(id as u32) }).collect();
        if !leave.is_empty() {
            self.chosen.forget(&mut self.store); // the place of one that comes may be among them
        }
        for some in leave.chunks(MOVING) {
            self.give(some)?;
            self.all_landed();
        }
        self.room.is_clear_of(to);
        if !leave.is_empty() && std::env::var_os("KEYHOLE_TIMES").is_some() {
            eprintln!("  room for {text} positions and a run of {run}: {} experts left VRAM, in {:.1} ms", leave.len(), 1e3 * began.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// At a prompt's end: the slots that neither the text nor a pass that writes reaches may hold experts again. Memory changes hands
    /// here too: what comes into them comes behind all that ran.
    pub(super) fn room_again(&mut self) {
        let to = self.room.reach(self.pos, 1);
        self.room.is_clear_of(to);
    }

    /// What the load says of the experts that lie where a full context's rows go; the app reads it (app/engine/load.mjs).
    pub(super) fn leaving(&self) -> Option<String> {
        let (own, experts) = (self.shape.stages.len(), self.shape.moe.experts);
        let full = self.room.reach(self.sizes.ctx, 1);
        let held = self.slot[..own * experts].iter().enumerate().filter(|(_, slot)| **slot != NONE);
        let leave = held.filter(|&(id, &slot)| !full.lasts(self.room.spots[id / experts][slot as usize].until)).count();
        let each = (self.sizes.ctx - self.room.least.text) / leave.max(1);
        (leave > 0).then(|| format!("  {leave} of the experts in VRAM are where a full context's keys and values go: they leave as it fills, one every {each} positions, and {} stay", self.in_vram() - leave))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::plan;
    use crate::nemo_kernels::products::Weights;

    fn sizes(ctx: usize) -> Sizes {
        Sizes { ctx, rows: 1024, long: crate::nemo::RUN, long_from: 128, scratch: 48, direct: true, round: 64, chunk: 128, logits: 16, experts: vec![], floats: Weights::Bf16, shapes: Default::default(), list: 0, seen: 0, record: false }
    }

    /// Rows that a buffer is made for.
    fn made(buf: Buf, ctx: usize) -> usize {
        use Buf::*;
        match buf {
            K(_) | Values(_) | I(_) => ctx,
            Streams | X | U | Z | Picked | Outs => crate::nemo::RUN,
            Keys | Soft | Total | Classes => 64,
            Hidden => 128,
            _ => 1024,
        }
    }

    /// Of the real model, with experts of one size and of a size by stage: how long each slot is free follows from the bytes, worked out here
    /// a second time; no two slots meet; the blocks take no more memory than the rows and the experts' own; and while a quarter of the context is
    /// full, no expert of a stage would be worth much more as one of another stage of its block.
    #[test]
    fn the_slots_of_the_real_model() {
        for (head, mixed) in [(false, false), (true, false), (false, true), (true, true)] {
            let shape = Shape { head, ..Shape::nano() };
            let shape = if mixed { crate::nemo::tiny::mixed(shape) } else { shape };
            let one = |s: usize| ledger::expert_bytes(&shape, s);
            for ctx in [16_384, 32_768, 65_536, 131_072, 262_144] {
                let sizes = sizes(ctx);
                // As the ledger's test has it: a budget of 15.42 GB, 0.6 of them left free, and eight experts on their way in.
                let own = 14_820_000_000 - (8 - MOVING as u64) * ledger::largest_expert(&shape) - ledger::beside(&shape, &sizes);
                let layout = Layout::shared(&shape, &sizes, own, i32::MAX as u64).unwrap();
                if !mixed {
                    assert_eq!(layout.own() as u64, own / one(0), "{ctx}");
                }
                let (mut of_rows, mut lost) = (0, 0);
                for block in &layout.blocks {
                    let (experts, rows): (Vec<(Buf, u64, u64)>, Vec<(Buf, u64, u64)>) = block.buffers.iter().partition(|b| matches!(b.0, Buf::Experts(_)));
                    assert!(block.bytes <= i32::MAX as u64 && block.buffers.iter().all(|b| b.1 % 256 == 0 && b.1 + b.2 <= block.bytes));
                    assert!(rows.windows(2).all(|two| two[0].1 + two[0].2 <= two[1].1), "one behind another");
                    of_rows += rows.iter().map(|b| b.2).sum::<u64>();
                    let mut slots: Vec<(u64, u64, Reach)> = vec![];
                    for buffer in &experts {
                        let Buf::Experts(s) = buffer.0 else { unreachable!() };
                        assert_eq!((buffer.1, buffer.2, layout.experts[s as usize]), (0, block.bytes, block.bytes));
                        slots.extend(layout.spots[s as usize].iter().map(|spot| (spot.at, spot.at + one(s as usize), spot.until)));
                    }
                    slots.sort_unstable_by_key(|slot| slot.0);
                    assert!(slots.windows(2).all(|two| two[0].1 <= two[1].0) && slots.last().unwrap().1 <= block.bytes, "two slots meet");
                    lost += block.bytes - rows.last().map_or(0, |b| b.1 + b.2) - slots.iter().map(|slot| slot.1.saturating_sub(slot.0.max(rows.last().unwrap().1 + rows.last().unwrap().2))).sum::<u64>();
                    for (from, to, until) in slots {
                        // The rows before the first that lies in the slot, of the text and of a run.
                        let before = |text: bool| {
                            let here = rows.iter().filter(|b| b.1 < to && from < b.1 + b.2 && matches!(b.0, Buf::K(_) | Buf::Values(_) | Buf::I(_)) == text);
                            here.map(|b| from.saturating_sub(b.1) as usize / (b.2 as usize / made(b.0, ctx))).min().unwrap_or(usize::MAX)
                        };
                        let want = Reach { text: before(true), run: before(false) };
                        assert!(until == want && want.text >= 4096 && want.run >= 4, "{ctx}: {until:?}, not {want:?}");
                        assert!(from % 256 == 0);
                    }
                }
                let bytes: u64 = layout.blocks.iter().map(|b| b.bytes).sum();
                assert!(bytes - of_rows <= own + 256 * 60 && lost < 256 * 60, "{lost} bytes of the experts' own hold none");
                let mut said = vec![];
                for text in [4096, ctx / 4, ctx / 2, ctx] {
                    let to = Reach { text: text.max(4096), run: SHORT };
                    let have: Vec<usize> = layout.spots.iter().map(|spots| spots.iter().filter(|spot| to.lasts(spot.until)).count()).collect();
                    // By how much the best that one more expert would be worth in a block is above the least that one is worth there.
                    let above = layout.blocks.iter().map(|block| {
                        let stages = || block.buffers.iter().filter_map(|b| if let Buf::Experts(s) = b.0 { Some(s as usize) } else { None });
                        let least = stages().filter(|&s| have[s] > 0).map(|s| worth(&shape, s, have[s] - 1)).fold(f64::INFINITY, f64::min);
                        stages().filter(|&s| have[s] < 512).map(|s| worth(&shape, s, have[s])).fold(f64::NEG_INFINITY, f64::max) - least
                    });
                    said.push((text, have.iter().sum::<usize>(), *have.iter().min().unwrap(), *have.iter().max().unwrap(), above.fold(f64::NEG_INFINITY, f64::max)));
                }
                let taken: Vec<usize> = [60, 127, 300, 600, 1024, 4096, 16_384].iter().map(|&run| layout.spots.iter().flatten().map(|spot| spot.until).filter(|&u| Reach { text: 4096, run: 4 }.lasts(u) && !Reach { text: 4096, run }.lasts(u)).count()).collect();
                println!("head {head}, mixed {mixed}, a context of {ctx}, {:.2} GB of their own in {} blocks of up to {:.2} GB: {said:.2?} (positions, experts, a stage's fewest, most, how much better one could lie); runs of 60, 127, 300, 600, 1,024, 4,096 and 16,384 take {taken:?}", own as f64 / 1e9, layout.blocks.len(), layout.blocks.iter().map(|b| b.bytes).max().unwrap() as f64 / 1e9);
                assert!(said[1].4 <= if mixed { 0.3 } else { 0.05 } && said[1].3 < 2 * said[1].1 / layout.spots.len(), "a quarter full: {said:?}");
            }
        }
        // No kernel or copy of a run binds a byte of a slot that is free beside it.
        for shape in [Shape::nano(), Shape { head: true, ..Shape::nano() }, Shape::small(6)] {
            for sizes in [sizes(32_768), Sizes { rows: 8, long: 4096, long_from: 2, scratch: 3, round: 4, chunk: 4, ..sizes(8192) }, Sizes { scratch: 0, long: 1024, ..sizes(8192) }] {
                let (all, sizes) = (shared(&shape, &sizes), Sizes { experts: ledger::apart(&shape, 9), ..sizes });
                let kernels = plan::Kernels::of(&shape, &sizes);
                let runs = [1, 2, 4, 5, 7, 60, 64, 65, 127, 128, 129, 1000, 1024, 1025, 4096, 16_384].into_iter().filter(|&count| count <= sizes.long && count <= 128 * sizes.rows);
                let plans = runs.map(|count| plan::plan(&shape, &sizes, &kernels, plan::Run { pos: 3000, count, copy: 0, logits: plan::Rows::Last }));
                for plan in plans.chain(shape.head.then(|| plan::draft(&shape, &sizes, &kernels, 3000, 0))) {
                    let bound = plan.steps.iter().flat_map(|step| match step {
                        plan::Step::Run { bind, .. } => bind.clone(),
                        plan::Step::Copy { from, to } => vec![*from, *to],
                        _ => vec![],
                    });
                    for s in bound {
                        if let Some(rows) = all.iter().find(|rows| rows.buf == s.buf && rows.of != Of::Text) {
                            assert!(rows.free(s.at + s.bytes - 1).run < plan.run.count, "a run of {} binds bytes to {} of {:?}", plan.run.count, s.at + s.bytes, s.buf);
                        }
                    }
                }
            }
        }
        // Room for every expert, in blocks of 2 GiB at most: more of them than there are buffers.
        let shape = Shape::nano();
        let whole = Layout::shared(&shape, &sizes(131_072), 14_336 * 3_342_336, i32::MAX as u64).unwrap();
        assert!(whole.blocks.len() > 24 && whole.spots.iter().all(|spots| spots.len() == 512), "{} blocks, {:?}", whole.blocks.len(), whole.spots.iter().map(Vec::len).collect::<Vec<_>>());
        // Buffers that may be of 1 GiB at most: more blocks, or none.
        let shape = Shape::nano();
        assert!(Layout::shared(&shape, &sizes(65_536), 2262 * 3_342_336, 1 << 30).unwrap().blocks.len() > 8);
        assert_eq!(Layout::shared(&shape, &sizes(65_536), 2262 * 3_342_336, 1 << 28), None);
    }
}
