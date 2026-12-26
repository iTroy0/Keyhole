//! Experts that trade places between VRAM and RAM as the text picks them: up to four of all stages for each position written, at a
//! prompt's end each stage's most used lately, for the reply will use what the last positions did. Between a prompt's pieces
//! nothing moves: a long run sends an expert over the link once, or the CPU computes it, and a trade would cost two trips to spare that. Between
//! short ones the experts that a piece picked most would come; the trades took longer than they spared the next piece's CPU: on an RX
//! 7900 GRE a conversation in pieces of 160, which were short ones then, was read at 117 tokens a second with them and at 147 without. None
//! of it can change a number: a pick has the same bits from either processor.
//!
//! An expert that comes is laid out in `Buf::Coming` from RAM, and its place there is empty then; the one that goes is copied
//! into `Buf::Leaving` before its slot is written, and from there into RAM, so that nothing is read from the drive for it.
//!
//! **While text is written** both are done in the pass's waits for the GPU (`exec::Hand::idle`) and the drive, a piece at a time: what a
//! pass chose (`Chosen`) is laid out beside the next one, and goes to the card with the one after that.

use super::Nemo;
use super::hand::{DOWN, Part, UP, kind, part, together, unsound};
use super::ledger;
use super::pass::Kind;
use super::plan::{self, Buf, MOVING, Slice};
use super::shape::Moe;
use crate::kquant_kernels::{body_bytes, pack_blocks, pack_some, vram_bytes};
use crate::kquants::Kq;
use crate::lanes::Shared;
use crate::lanes::columns::{self, LINE};
use crate::lanes::lines;
use crate::nemo_kernels::NONE;
use crate::store::Store;
use crate::tiers::{self, LEAD, Least};
use std::cmp::Reverse;
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Experts that come into VRAM for a written position at most; no more for a pass than `Buf::Coming` has places.
const MOVES: usize = 4;
/// Blocks of 256 weights that go into or out of RAM in one piece of a wait, 139 KB. A test's experts of 512 take several too.
pub(super) const PIECE: usize = if cfg!(test) { 100 } else { 1024 };
/// Uses lately by which an expert of RAM leads one of VRAM for whose place it comes at a prompt's end. Of ten recorded replies 62.9%
/// of the first 50 tokens' picks then lie in VRAM, for 362 trades; with 2 it is 66.3%, for 841.
const LEAD_OF_A_PROMPT: f32 = 4.0;

/// Words as the GPU's memory has them.
pub(super) fn le(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Experts from RAM, their matrices up and down with their packings, each as VRAM holds it at the beginning of its room, on all threads, and
/// all there when it returns. Says whether the kernels can compute them all: it may be that nothing has looked at one yet.
///
/// An expert goes in several pieces, a task each: a matrix that stands by its columns takes a core longer than it takes RAM to give
/// it, and all cores together do not.
fn lay_out(experts: &[[(Part, Kq); 2]], m: &Moe, rooms: Vec<&mut [u8]>) -> bool {
    assert_eq!(experts.len(), rooms.len());
    let bytes = |of: &[(Part, Kq); 2]| of.iter().map(|(_, kq)| vram_bytes(*kq, m.ff, m.latent)).sum::<usize>(); // as many blocks in either matrix
    assert!(experts.iter().zip(&rooms).all(|(of, room)| bytes(of) <= room.len()), "room for each expert");
    let (blocks, some) = (m.ff * m.latent / 256, 2 * LINE * m.ff / 256);
    let pieces = 2 * blocks.div_ceil(some); // the first half of `up`
    let (rooms, sound) = (rooms.into_iter().map(|room| Shared(room.as_mut_ptr())).collect::<Vec<_>>(), AtomicBool::new(true));
    crate::cpu::run(experts.len() * pieces, &|task| {
        let (matrix, first) = (task % pieces * 2 / pieces, task % pieces % (pieces / 2) * some);
        let (of, (part, kq)) = (&experts[task / pieces], experts[task / pieces][matrix]);
        let (end, to) = (blocks.min(first + some), rooms[task / pieces].at(matrix * vram_bytes(of[UP - 1].1, m.ff, m.latent)));
        // Safety: the piece's own bytes of the expert's room.
        let good = match part {
            Part::Stored(stored) => unsafe { pack_blocks(kq, stored, to, first..end) },
            turned => unsafe { lay((turned, kq), m, first..end, to) > 0 }, // no matrix is turned that has a block that none may have
        };
        if !good {
            sound.store(false, Relaxed);
        }
        // The room may be VRAM. Safety: a word that this thread wrote, the last of the piece's blocks' first part.
        unsafe { crate::gpu::landed(to.add(end * body_bytes(kq) - 4)) };
    });
    sound.into_inner()
}

/// These experts, which RAM holds, each as VRAM holds it at the beginning of its room.
pub(super) fn packed(store: &Store, m: &Moe, ids: &[u32], rooms: Vec<&mut [u8]>) -> io::Result<()> {
    let experts: Vec<_> = ids.iter().map(|&id| [UP, DOWN].map(|p| (part(store, m, id, p), kind(store, id, p)))).collect();
    if lay_out(&experts, m, rooms) {
        return Ok(());
    }
    Err(ids.iter().find_map(|&id| unsound(store, m, id)).expect("a block that none may have"))
}

/// What changes in a slot of a stage's buffer: an expert that comes, which RAM holds, one that goes to RAM, or both.
#[derive(Clone, Copy, Debug)]
pub(super) struct Move {
    pub(super) stage: usize,
    pub(super) slot: u32,
    pub(super) comes: Option<u32>,
    pub(super) goes: Option<u32>,
}

/// The trades that a pass chose. Until they go to the card, those that come keep their places in RAM and are the
/// CPU's.
#[derive(Default)]
pub(super) struct Chosen {
    /// The expert that comes, which RAM holds pinned, and the one that goes for it.
    pub(super) pairs: Vec<(u32, u32)>,
    /// Blocks laid out in `Buf::Coming` so far, of all those that come, an expert in each place.
    laid: usize,
}

impl Chosen {
    /// Whether every one that comes lies there.
    fn ready(&self, m: &Moe) -> bool {
        self.laid == self.pairs.len() * 2 * (m.ff * m.latent / 256)
    }

    /// Lays out up to `most` blocks more, or says that there are none. All of them were looked through when the CPU computed
    /// their expert (`hand::Cpu`).
    ///
    /// # Safety
    /// `coming` has room for them all in places of `place` bytes, each long enough, and nothing else uses it.
    pub(super) unsafe fn lay(&mut self, store: &Store, m: &Moe, (coming, place): (*mut u8, usize), most: usize) -> bool {
        let blocks = m.ff * m.latent / 256;
        let (matrix, first) = (self.laid / blocks, self.laid % blocks);
        let Some(&(up, _)) = self.pairs.get(matrix / 2) else { return false };
        let (of, before) = ([UP, DOWN][matrix % 2], if matrix % 2 == 1 { vram_bytes(kind(store, up, UP), m.ff, m.latent) } else { 0 });
        // Safety: the expert's own bytes, as the caller says; the places are as long as the store's largest expert is in VRAM.
        self.laid = matrix * blocks + unsafe { lay((part(store, m, up, of), kind(store, up, of)), m, first..blocks.min(first + most), coming.add(matrix / 2 * place + before)) };
        true
    }

    /// Nothing trades places: they stay where they are.
    pub(super) fn forget(&mut self, store: &mut Store) {
        self.pairs.drain(..).for_each(|(up, _)| store.unpin(up));
        self.laid = 0;
    }
}

thread_local! {
    /// Rows on their way from standing by their columns into VRAM's layout.
    static ROWS: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(vec![]) };
}

/// Lays blocks `range` of 256 weights of a matrix, and those that go with them, as VRAM holds them, and says where they end. The
/// blocks were looked through.
///
/// # Safety
/// `to` is where the matrix begins in the room of its expert, and nothing else uses those blocks of it.
unsafe fn lay((part, kq): (Part, Kq), m: &Moe, range: Range<usize>, to: *mut u8) -> usize {
    let turned = match part {
        Part::Stored(stored) => {
            pack_blocks(kq, stored, to, range.clone());
            return range.end;
        }
        Part::Turned(turned) => turned,
    };
    // By columns, as many rows go at once as stand together.
    let (blocks, some, n) = (m.ff * m.latent / 256, together(kq, m).expect("what was turned can be") * m.ff / 256, kq.block_bytes());
    for first in (range.start / some * some..range.end).step_by(some) {
        let turned = &turned[n * first..][..n * some];
        match kq {
            Kq::Mxfp4 => columns::back(turned, to.add(128 * first), to.add(128 * blocks + 8 * first)),
            _ => ROWS.with_borrow_mut(|rows| {
                rows.resize(turned.len(), 0);
                lines::back(turned, rows);
                pack_some(kq, rows, to, blocks, first..first + some);
            }),
        }
    }
    range.end.next_multiple_of(some)
}

impl Nemo {
    /// After a run of which `count` positions stand, whose picks are `routed`.
    pub(super) fn follow(&mut self, count: usize, kind: Kind) -> io::Result<()> {
        let (m, stages) = (self.shape.moe, self.shape.stages.len());
        let still = self.still || self.room.none();
        if still || kind != Kind::Written {
            self.chosen.forget(&mut self.store);
        }
        if kind == Kind::Piece && plan::goes_long(&self.sizes, self.routed.len() / (stages * m.used)) {
            return Ok(()); // the next piece most likely has work for every core at once
        }
        if still || kind == Kind::Piece {
            if kind != Kind::Written {
                self.cpu.turn_all(&m, &mut self.store);
            }
            return Ok(());
        }
        let id = |s: usize, e: usize| (s * m.experts + e) as u32;
        if kind == Kind::Written {
            // What the CPU computed, before the trades that are ready make others its own.
            let picked = self.routed.iter().enumerate().map(|(i, &e)| id(i / m.used % stages, e as usize));
            let mut up: Vec<u32> = picked.filter(|&id| self.slot[id as usize] == NONE && self.store.holds(id)).collect();
            up.sort_unstable();
            up.dedup();
            up.extend(self.wanted_by_the_head());
            if !self.chosen.ready(&m) {
                return Ok(());
            }
            let ready = std::mem::take(&mut self.chosen).pairs;
            self.store.copy_all(); // what of the last trades is still in `Leaving`, before it is written again
            self.give(&ready.iter().map(|&(up, down)| self.trade(up, down)).collect::<Vec<Move>>())?;
            up.retain(|&id| self.slot[id as usize] == NONE);
            let came: Vec<u32> = ready.iter().map(|&(up, _)| up).collect();
            // Few enough that RAM has places for those a stage waits for.
            let most = (count * MOVES).min(MOVING).min(self.store.slots / 4);
            self.chosen.pairs = tiers::trades(&self.recent, &up, &self.slot, &came, m.experts, &self.homes, &mut Least::new(self.shape.all_stages().len()), LEAD, m.used, most);
            return self.chosen.pairs.iter().try_for_each(|&(up, _)| self.store.pin(up));
        }
        self.all_landed(); // what of the last trades is still in `Leaving`, before it is written again
        self.room_again();
        for s in self.shape.all_stages() {
            for some in self.for_the_reply(s).chunks(MOVING) {
                self.lay_out_and_give(some)?;
                self.all_landed();
            }
        }
        self.cpu.turn_all(&m, &mut self.store);
        Ok(())
    }

    /// Everything given to the card is done, and what left VRAM is in RAM.
    pub(super) fn all_landed(&mut self) {
        self.exec.settle();
        self.landed.set(true);
        self.store.copy_all();
    }

    /// `up` in the place of `down`.
    fn trade(&self, up: u32, down: u32) -> Move {
        Move { stage: up as usize / self.shape.moe.experts, slot: self.slot[down as usize], comes: Some(up), goes: Some(down) }
    }

    /// What comes to stage `s` at a prompt's end: RAM's most used lately into the slots that are empty, and the next of them for VRAM's
    /// least. The drafting head's stage trades none here: what the text's last positions used says nothing of it.
    fn for_the_reply(&self, s: usize) -> Vec<Move> {
        let (experts, of) = (self.shape.moe.experts, |id: u32| self.recent.of(id));
        let (mut down, mut up): (Vec<u32>, Vec<u32>) = ((s * experts) as u32..((s + 1) * experts) as u32).partition(|&id| self.slot[id as usize] != NONE);
        up.retain(|&id| self.store.holds(id)); // no other is read for it
        // Scores are no less than 0: their bits order as they do. Of equals the lower number first.
        up.sort_by_key(|&id| Reverse(of(id).to_bits()));
        down.sort_by_key(|&id| of(id).to_bits());
        let taken: Vec<u32> = down.iter().map(|&id| self.slot[id as usize]).collect();
        let mut up = up.into_iter();
        let empty = self.room.free(s).into_iter().filter(|slot| !taken.contains(slot));
        let mut moves: Vec<Move> = empty.zip(up.by_ref()).map(|(slot, id)| Move { stage: s, slot, comes: Some(id), goes: None }).collect();
        if s < self.shape.stages.len() {
            moves.extend(up.zip(down).take_while(|&(up, down)| of(up) - of(down) > LEAD_OF_A_PROMPT).map(|(up, down)| self.trade(up, down)));
        }
        moves
    }

    /// Lays out those that come, and gives the moves to the card. An error of the first leaves everything where it was. An expert that the
    /// kernels cannot compute is one only if the text used it: another stays in RAM, where a token that picks it is refused, and the slot empty.
    fn lay_out_and_give(&mut self, moves: &[Move]) -> io::Result<()> {
        let (one, m, mut moves) = (ledger::largest_expert(&self.shape), self.shape.moe, moves.to_vec());
        loop {
            let up: Vec<u32> = moves.iter().filter_map(|m| m.comes).collect();
            let coming = self.exec.host(Slice { buf: Buf::Coming, at: 0, bytes: up.len() as u64 * one });
            let Err(e) = packed(&self.store, &m, &up, coming.chunks_exact_mut(one as usize).collect()) else { return self.give(&moves) };
            moves.retain(|it| !it.comes.is_some_and(|up| self.recent.of(up) == 0.0 && unsound(&self.store, &m, up).is_some()));
            if moves.len() == up.len() {
                return Err(e);
            }
        }
    }

    /// Gives moves to the card, `MOVING` at most, whose comers lie in `Buf::Coming` in this order: from the next run on the slots are as they
    /// say, and what goes is on its way to RAM.
    pub(super) fn give(&mut self, moves: &[Move]) -> io::Result<()> {
        if moves.is_empty() {
            return Ok(());
        }
        let one = ledger::largest_expert(&self.shape);
        let place = |buf: Buf, k: usize, stage: usize| Slice { buf, at: k as u64 * one, bytes: ledger::expert_bytes(&self.shape, stage) };
        let (mut copies, mut coming, mut gone) = (vec![], 0, vec![]);
        for (k, m) in moves.iter().enumerate() {
            let there = Slice { at: self.room.at(m.stage, m.slot), ..place(Buf::Experts(m.stage as u8), 0, m.stage) };
            if let Some(down) = m.goes {
                self.slot[down as usize] = NONE;
                copies.push((there, place(Buf::Leaving, k, m.stage)));
                gone.push((down, place(Buf::Leaving, k, m.stage)));
            }
            if let Some(up) = m.comes {
                self.slot[up as usize] = m.slot;
                copies.push((place(Buf::Coming, coming, m.stage), there));
                coming += 1;
                self.store.give(up);
            }
        }
        self.landed.set(false);
        self.exec.copy(&copies);
        let mut stages: Vec<usize> = moves.iter().map(|m| m.stage).collect();
        stages.sort_unstable();
        stages.dedup();
        self.slots_written(&stages);
        if coming == 0 {
            // None left a place in RAM: the store may have to put one that goes there in order to let go of it for the next.
            self.exec.settle();
            self.landed.set(true);
        }
        self.stats.moves += coming;
        self.cpu.to_turn(&self.shape.moe, &self.store, gone.iter().map(|&(down, _)| down));
        let gone: Vec<(u32, Option<*const u8>)> = gone.into_iter().map(|(down, at)| (down, Some(self.exec.host(at).as_ptr()))).collect();
        self.store.prefetch_from(&gone)
    }

    /// The GPU's tables of these stages' experts: where in its stage's buffer each begins that `slot` gives one, in vec4s.
    pub(super) fn slots_written(&mut self, stages: &[usize]) {
        let experts = self.shape.moe.experts;
        let tables: Vec<Slice> = stages.iter().map(|&s| ledger::slots_of(&self.shape, s)).collect();
        let word = |s: usize, slot: u32| if slot == NONE { NONE } else { (self.room.at(s, slot) / 16) as u32 };
        let words: Vec<u32> = stages.iter().flat_map(|&s| self.slot[s * experts..][..experts].iter().map(move |&slot| word(s, slot))).collect();
        self.exec.write(&tables, &le(&words));
    }
}

#[cfg(test)]
mod tests {
    use super::super::shape::Shape;
    use super::*;

    /// `cargo test ... what_laying_out_costs -- --ignored --nocapture` on an idle PC: not a check. Experts out of 2 GB of RAM into the
    /// places that a long run sends them from.
    #[test]
    #[ignore = "a measurement"]
    fn what_laying_out_costs() {
        let Some(gpu) = crate::gpu::Gpu::of_a_test().filter(|_| columns::takes(LINE)) else { return };
        let m = Shape::nano().moe;
        let (matrix, one) = (m.ff * m.latent / 32 * 17, 2 * vram_bytes(Kq::Mxfp4, m.ff, m.latent));
        let stored: Vec<u8> = (0..matrix).map(|i| if i % 17 == 0 { 100 + (i / 17 % 50) as u8 } else { (i * 2_654_435_761 >> 13) as u8 }).collect();
        let mut turned = vec![0; matrix];
        stored.chunks_exact(LINE * m.ff / 32 * 17).zip(turned.chunks_exact_mut(LINE * m.ff / 32 * 17)).for_each(|(from, to)| assert!(columns::turn(from, to)));
        let experts = 600;
        let pool = |down: &[u8]| [&stored[..], down].concat().repeat(experts);
        let pools = [pool(&stored), pool(&turned)];
        let (_buffer, at) = gpu.host_storage(48 * one as u64, false);
        // Safety: mapped memory of so many bytes, new.
        let rooms = unsafe { std::slice::from_raw_parts_mut(at, 48 * one) };
        for together in [1, 4, 8, 16] {
            for (form, pool) in ["as the file has them", "with down by columns"].into_iter().zip(&pools) {
                let mut times: Vec<f64> = (0..3)
                    .map(|_| {
                        let began = std::time::Instant::now();
                        for first in (0..experts / 48 * 48).step_by(together) {
                            let expert = |k: usize| {
                                let (up, down) = pool[(first + k) * 2 * matrix..][..2 * matrix].split_at(matrix);
                                [Part::Stored(up), if form.starts_with("as") { Part::Stored(down) } else { Part::Turned(down) }].map(|part| (part, Kq::Mxfp4))
                            };
                            let rooms = rooms.chunks_exact_mut(one).skip(first % 48).take(together).collect();
                            assert!(lay_out(&(0..together).map(expert).collect::<Vec<_>>(), &m, rooms));
                        }
                        began.elapsed().as_secs_f64() / (experts / 48 * 48) as f64
                    })
                    .collect();
                times.sort_by(f64::total_cmp);
                println!("{together} at a time, {form}: {:.1} us an expert, {:.1} GB/s", 1e6 * times[1], one as f64 / times[1] / 1e9);
            }
        }
    }
}
