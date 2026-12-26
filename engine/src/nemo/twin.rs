//! A plan carried out on the CPU: every buffer a piece of ordinary memory laid out as the card's is, every kernel its twin, one
//! step after another. The bits are the card's.

use super::exec::{Exec, Finished, Hand, Next, Seen, in_ram};
use super::room::Block;
use super::plan::{Buf, Helpings, Holds, Kernels, Plan, Slice, Step, UNIFORM};
use super::shape::Moe;
use crate::nemo_kernels::{self, Bound, host_words};
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::collections::HashMap;
use std::io;
use std::ops::Range;

/// Where a buffer lies: memory of its own, or part of a block.
#[derive(Clone, Copy)]
struct Place {
    at: *mut u8,
    bytes: usize,
}

/// Zeroed memory, aligned for any processor's widest load.
struct Memory {
    at: *mut u8,
    layout: Layout,
}

// Safety: plain bytes, reached through `Twin` alone, which is borrowed whole wherever they are written.
unsafe impl Send for Memory {}
unsafe impl Send for Place {}

impl Memory {
    fn new(bytes: u64) -> Memory {
        let layout = Layout::from_size_align((bytes as usize).max(64), 64).expect("a buffer's size");
        // Safety: the size is not 0.
        let at = unsafe { alloc_zeroed(layout) };
        if at.is_null() {
            handle_alloc_error(layout);
        }
        Memory { at, layout }
    }

    fn whole(&self) -> Place {
        Place { at: self.at, bytes: self.layout.size() }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // Safety: made in `new` with this layout.
        unsafe { dealloc(self.at, self.layout) }
    }
}

pub struct Twin {
    kernels: Vec<nemo_kernels::Twin>,
    memory: HashMap<Buf, Place>,
    _of: Vec<Memory>,
    moe: Moe,
    /// For the tests, 0 elsewhere: a seed, by which a long run's copies and helpings are done only some calls after they were
    /// given, and the parts that wait for nobody at any time between them: in some stages past each other, in others in the order
    /// given, a helping behind every copy given before it, as on a card's queue.
    pub(super) late: u64,
}

/// What the CPU gave of a stage of a long run: copies, or a helping's place.
enum Given {
    Copy(Vec<(Slice, Slice)>),
    Help(usize),
}

#[cfg(test)]
thread_local! {
    /// `Twin::late` of those that this thread makes.
    pub(super) static LATE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl Twin {
    /// `kernels` are all that the plans to come take, `buffers` every buffer with its bytes; `moe` says how long a row of picks is.
    pub fn new(kernels: &Kernels, buffers: &[(Buf, u64)], moe: Moe) -> Twin {
        let of: Vec<Memory> = buffers.iter().map(|&(_, bytes)| Memory::new(bytes)).collect();
        let memory = buffers.iter().zip(&of).map(|(&(buf, _), m)| (buf, m.whole())).collect();
        Twin { kernels: kernels.list.iter().map(|k| k.twin.clone()).collect(), memory, _of: of, moe, late: Twin::late() }
    }

    /// Makes buffers that share blocks of memory, as the card's do: what one writes another has.
    pub fn share(&mut self, blocks: &[Block]) {
        for block in blocks {
            let memory = Memory::new(block.bytes);
            for &(buf, at, bytes) in &block.buffers {
                assert!(at + bytes <= block.bytes, "{buf:?} inside its block");
                // Safety: inside the memory.
                self.memory.insert(buf, Place { at: unsafe { memory.at.add(at as usize) }, bytes: bytes as usize });
            }
            self._of.push(memory);
        }
    }

    #[cfg(test)]
    fn late() -> u64 {
        LATE.get()
    }

    #[cfg(not(test))]
    fn late() -> u64 {
        0
    }

    /// Where a slice begins, and its bytes: inside its buffer.
    fn at(&self, s: &Slice) -> (*mut u8, usize) {
        let m = self.memory.get(&s.buf).unwrap_or_else(|| panic!("{:?} was not made", s.buf));
        assert!(s.at.checked_add(s.bytes).is_some_and(|end| end <= m.bytes as u64), "bytes {} on of {:?}, {} of them: it has {}", s.at, s.buf, s.bytes, m.bytes);
        // Safety: inside the memory.
        (unsafe { m.at.add(s.at as usize) }, s.bytes as usize)
    }

    fn bytes(&self, s: &Slice) -> &[u8] {
        let (at, bytes) = self.at(s);
        // Safety: memory of `self`, borrowed with it.
        unsafe { std::slice::from_raw_parts(at, bytes) }
    }

    fn bytes_mut(&mut self, s: &Slice) -> &mut [u8] {
        let (at, bytes) = self.at(s);
        // Safety: as above, borrowed alone.
        unsafe { std::slice::from_raw_parts_mut(at, bytes) }
    }

    fn uniforms(&mut self, plan: &Plan) {
        for (i, pos) in plan.uniforms.iter().enumerate() {
            self.bytes_mut(&Slice { buf: Buf::Pos, at: i as u64 * UNIFORM, bytes: 16 }).copy_from_slice(&pos.bytes());
        }
    }

    /// Under a test: all of a buffer that the plan's kernels bind full of NaN (as words, of `nemo_kernels::NONE`), so that nothing passes
    /// that reads what was not written for it. What is behind that may be another buffer's.
    fn poison(&mut self, plan: &Plan, buf: Buf) {
        if cfg!(test) {
            let bound = plan.steps.iter().map(|step| match step {
                Step::Run { bind, .. } => &bind[..],
                Step::Copy { to, .. } => std::slice::from_ref(to),
                _ => &[],
            });
            let bytes = bound.flatten().filter(|s| s.buf == buf).map(|s| s.at + s.bytes).max().unwrap_or(0);
            self.wipe(&Slice { buf, at: 0, bytes });
        }
    }

    /// The same of a slice.
    fn wipe(&mut self, s: &Slice) {
        if cfg!(test) {
            self.bytes_mut(s).fill(0xFF);
        }
    }

    /// The helpings of a stage of a long run, and the parts `free` of them. Under a test what may no longer be read is wiped: a place
    /// of `Passing` or `Lists` once the copy or helping is done, `Scratch` and `Hidden` behind the stage.
    fn helped(&mut self, plan: &Plan, stage: &Helpings, free: &[Range<usize>], hand: &mut dyn Hand) -> io::Result<()> {
        let mut state = self.late;
        let mut any = move |below: usize| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % below
        };
        self.late = if self.late == 0 { 0 } else { self.late + 1 };
        let late = self.late > 0;
        let (queue, most) = (late && any(2) == 0, if late { [4, 4, 12, 60][any(4)] } else { 1 });
        let mut last = 0;
        let bytes = 4 * plan.run.count * host_words(self.moe.latent, self.moe.used);
        let (rows, _) = self.at(&Slice { buf: Buf::HostIn, at: 0, bytes: bytes as u64 });
        let whole = |buf: Buf| self.memory.get(&buf).map_or((std::ptr::NonNull::<u32>::dangling().as_ptr().cast(), 0), |m| (m.at, m.bytes));
        let (passing, lists, back) = (whole(Buf::Passing), whole(Buf::Lists), whole(Buf::Back));
        // As on a card: the CPU sees it if no expert goes through `Passing`.
        let scratch = if passing.1 == 0 { whole(Buf::Scratch) } else { (passing.0, 0) };
        self.poison(plan, Buf::Outs);
        // None of the free parts before the first helping, one, or all.
        let mut free = free.iter().cloned();
        for part in free.by_ref().take(if late { any(3) } else { usize::MAX }) {
            part.into_iter().try_for_each(|step| self.carry_out(plan, step, hand))?;
        }
        let (mut given, mut copies, mut helps): (Vec<(usize, usize, Given)>, Vec<bool>, Vec<bool>) = (vec![], vec![], vec![]);
        let mut over = false;
        for call in 0.. {
            while let Some(i) = (0..given.len()).filter(|&i| over || given[i].0 <= call).min_by_key(|&i| given[i].0) {
                let (_, number, what) = given.remove(i);
                match what {
                    Given::Copy(pairs) => {
                        self.copy(&pairs);
                        pairs.iter().for_each(|(from, _)| self.wipe(from));
                        copies[number] = true;
                    }
                    Given::Help(place) => {
                        stage.help[place].clone().try_for_each(|step| self.carry_out(plan, step, hand))?;
                        let one = (lists.1 / stage.help.len()) as u64;
                        self.wipe(&Slice { buf: Buf::Lists, at: place as u64 * one, bytes: one });
                        helps[number] = true;
                    }
                }
            }
            if over {
                break;
            }
            if late && any(4) == 0 {
                free.next().into_iter().flatten().try_for_each(|step| self.carry_out(plan, step, hand))?;
            }
            let first = |of: &[bool]| of.iter().take_while(|done| **done).count();
            let done = Finished { ready: if queue { copies.len() } else { first(&copies) }, copies: first(&copies), helps: first(&helps) };
            // Safety: buffers of `self`, borrowed alone, each this long.
            let mut seen = unsafe {
                Seen {
                    rows: std::slice::from_raw_parts(rows as *const u32, bytes / 4),
                    scratch: std::slice::from_raw_parts_mut(scratch.0, scratch.1),
                    passing: std::slice::from_raw_parts_mut(passing.0, passing.1),
                    lists: std::slice::from_raw_parts_mut(lists.0 as *mut u32, lists.1 / 4),
                    back: std::slice::from_raw_parts_mut(back.0 as *mut f32, back.1 / 4),
                }
            };
            let next = hand.next(stage.stage, &mut seen, done)?;
            let mut due = call + 1 + if late { any(most) } else { 0 };
            if queue {
                due = due.max(last);
                last = due;
            }
            match next {
                Next::Copy(pairs) => {
                    given.push((due, copies.len(), Given::Copy(pairs)));
                    copies.push(false);
                }
                Next::Help(place) => {
                    given.push((due, helps.len(), Given::Help(place as usize)));
                    helps.push(false);
                }
                Next::Send | Next::Again => {}
                Next::Wait => assert!(!given.is_empty(), "the CPU waits, and nothing is under way"),
                Next::Done => over = true,
            }
        }
        free.flatten().try_for_each(|step| self.carry_out(plan, step, hand))?;
        self.poison(plan, Buf::Scratch);
        self.poison(plan, Buf::Hidden);
        Ok(())
    }

    fn carry_out(&mut self, plan: &Plan, step: usize, hand: &mut dyn Hand) -> io::Result<()> {
        match &plan.steps[step] {
            Step::Run { kernel, bind, groups, .. } => {
                // Safety: every slice is inside its buffer, `self` is borrowed alone, and no buffer is bound twice that the
                // kernel writes (`plan::check`).
                let bound = unsafe { Bound::new(bind.iter().map(|s| self.at(s)).collect()) };
                self.kernels[*kernel](&bound, *groups);
            }
            Step::Copy { from, to } => self.copy(&[(*from, *to)]),
            Step::Signal(_) | Step::Given | Step::Free(_) | Step::Help(..) | Step::Helped(_) => {}
            Step::Wait(s) => {
                self.poison(plan, Buf::Back);
                let (count, words) = (plan.run.count, host_words(self.moe.latent, self.moe.used));
                let (host, _) = self.at(&Slice { buf: Buf::HostIn, at: 0, bytes: (4 * count * words) as u64 });
                let floats = count * self.moe.used * self.moe.latent;
                let (back, _) = self.at(&Slice { buf: Buf::Back, at: 0, bytes: 4 * floats as u64 });
                // Safety: two buffers of `self`, borrowed alone, each this long.
                let (host, back) = unsafe { (std::slice::from_raw_parts(host as *const u32, count * words), std::slice::from_raw_parts_mut(back as *mut f32, floats)) };
                hand.stage(*s as usize, host, back)?;
            }
        }
        Ok(())
    }
}

impl Exec for Twin {
    fn run(&mut self, plan: &Plan, hand: &mut dyn Hand) -> io::Result<()> {
        if cfg!(test) {
            let rows: Vec<Buf> = self.memory.keys().copied().filter(|b| b.holds() == Holds::FromThisRun).collect();
            rows.into_iter().for_each(|b| self.poison(plan, b));
        }
        self.uniforms(plan);
        let mut at = 0;
        for stage in plan.helpings() {
            (at..stage.signal).try_for_each(|step| self.carry_out(plan, step, hand))?;
            self.helped(plan, &stage, &stage.free, hand)?;
            at = stage.helped;
        }
        (at..plan.steps.len()).try_for_each(|step| {
            if at == 0 {
                hand.idle(); // nothing here is waited for, and any moment of a short run is one at which the card might be
            }
            self.carry_out(plan, step, hand)
        })
    }

    fn ended(&mut self) {}

    fn step(&mut self, plan: &Plan, step: usize, hand: &mut dyn Hand) -> io::Result<()> {
        self.uniforms(plan);
        match &plan.steps[step] {
            Step::Helped(_) => {
                let stage = plan.helpings().into_iter().find(|h| h.helped == step).expect("a stage of a long run");
                self.helped(plan, &stage, &[], hand) // the free parts were done in their turn
            }
            _ if plan.of_a_helping(step) => Ok(()),
            _ => self.carry_out(plan, step, hand),
        }
    }

    fn write(&mut self, to: &[Slice], bytes: &[u8]) {
        assert_eq!(to.iter().map(|s| s.bytes).sum::<u64>(), bytes.len() as u64, "bytes for these slices");
        let mut from = 0;
        for s in to {
            self.bytes_mut(s).copy_from_slice(&bytes[from..][..s.bytes as usize]);
            from += s.bytes as usize;
        }
    }

    fn read(&mut self, from: &[Slice], into: &mut Vec<u8>) {
        into.clear();
        from.iter().for_each(|s| into.extend_from_slice(self.bytes(s)));
    }

    fn host(&mut self, at: Slice) -> &mut [u8] {
        assert!(in_ram(at.buf).is_some(), "{:?} is the GPU's own", at.buf);
        self.bytes_mut(&at)
    }

    fn copy(&mut self, pairs: &[(Slice, Slice)]) {
        for (from, to) in pairs {
            assert!(from.bytes == to.bytes && from.buf != to.buf, "a copy from {from:?} to {to:?}");
            let ((from, bytes), (to, _)) = (self.at(from), self.at(to));
            // Safety: two buffers, both slices inside theirs.
            unsafe { std::ptr::copy_nonoverlapping(from, to, bytes) };
        }
    }

    fn settle(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::super::shape::Shape;
    use super::super::toy::{Toy, floats};
    use super::*;

    fn small(rows: usize) -> Toy {
        Toy::new(Shape::small(6).moe, rows, 2)
    }

    #[test]
    fn the_part_gets_its_rows_and_what_it_gives_reaches_the_sum() {
        let toy = small(3);
        let mut twin = toy.twin();
        toy.embed(&mut twin, 1, 3);
        let (words, mut asked) = (host_words(256, 3), vec![]);
        let mut part = toy.part();
        twin.run(&toy.plan(3, 0), &mut |s: usize, host: &[u32], back: &mut [f32]| {
            assert_eq!((host.len(), back.len()), (3 * words, 3 * 3 * 256));
            assert!(back.iter().all(|v| v.is_nan()), "nothing of an earlier stage is left there");
            asked.push((s, host.to_vec()));
            part(s, host, back)
        })
        .unwrap();
        assert_eq!(asked.iter().map(|a| a.0).collect::<Vec<_>>(), [0, 1]);
        let mut first = vec![];
        for (row, picks) in asked[1].1.chunks(words).enumerate() {
            assert!(picks[256..259].iter().all(|&e| e < 12), "row {row}: {:?}", &picks[256..]);
            first.push(picks[262..265].iter().filter(|&&s| s == nemo_kernels::NONE).count());
        }
        assert!(first.iter().sum::<usize>() > 0, "some picks are the CPU's");
        let mut held = vec![];
        twin.read(&toy.kept(3), &mut held);
        assert!(floats(&held).iter().take(3 * 256).all(|v| v.is_finite()));
        // The same without one pick's row: the sum shows it.
        let mut left = false;
        twin.run(&toy.plan(3, 0), &mut |s: usize, host: &[u32], back: &mut [f32]| {
            part(s, host, back)?;
            if let Some(k) = (0..9).find(|k| host[k / 3 * words + 262 + k % 3] == nemo_kernels::NONE).filter(|_| !left) {
                back[k * 256 + 5] = f32::NAN;
                left = true;
            }
            Ok(())
        })
        .unwrap();
        twin.read(&[toy.rows(Buf::Sum, 3)], &mut held);
        assert!(floats(&held).iter().any(|v| v.is_nan()));
    }

    #[test]
    fn a_row_has_the_same_bits_in_every_run() {
        let toy = small(4);
        let (mut one, mut four) = (toy.twin(), toy.twin());
        let (mut a, mut b) = (vec![], vec![]);
        toy.embed(&mut four, 1, 4);
        four.run(&toy.plan(4, 0), &mut toy.part()).unwrap();
        four.read(&[toy.rows(Buf::HostLogits, 4)], &mut a);
        let row = a.len() / 4;
        toy.embed(&mut one, 1, 4); // the first row's embedding is the same
        for _ in 0..2 {
            one.run(&toy.plan(1, 0), &mut toy.part()).unwrap();
            one.read(&[toy.rows(Buf::HostLogits, 1)], &mut b);
            assert_eq!(a[..row], b[..]);
        }
        assert_eq!(one.host(toy.rows(Buf::HostLogits, 1)), &b[..], "the same memory");
    }

    #[test]
    fn a_part_that_fails_leaves_the_state_it_began_from() {
        let toy = small(2);
        let (mut twin, mut fresh) = (toy.twin(), toy.twin());
        for t in [&mut twin, &mut fresh] {
            toy.embed(t, 1, 2);
            t.run(&toy.plan(2, 0), &mut toy.part()).unwrap();
        }
        let e = twin.run(&toy.plan(2, 1), &mut |s: usize, _: &[u32], _: &mut [f32]| if s == 1 { Err(io::Error::other("no expert")) } else { Ok(()) }).unwrap_err();
        assert_eq!(e.to_string(), "no expert");
        let (mut a, mut b) = (vec![], vec![]);
        twin.read(&[toy.state(1)], &mut a);
        fresh.read(&[toy.state(1)], &mut b);
        assert_eq!(a, b);
        for t in [&mut twin, &mut fresh] {
            t.run(&toy.plan(2, 1), &mut toy.part()).unwrap();
        }
        assert_eq!(toy.held(&mut twin, 2), toy.held(&mut fresh, 2));
    }

    #[test]
    fn two_that_trade_places_between_runs() {
        let toy = small(2);
        let mut twin = toy.twin();
        toy.embed(&mut twin, 1, 2);
        let before = toy.trade(&mut twin, 9);
        let mut after = vec![];
        twin.read(&toy.traded(), &mut after);
        assert_ne!(before, after);
        assert_eq!(twin.host(toy.leaving()), &before[..], "what left is where the CPU looks for it");
        twin.settle();
    }

    #[test]
    #[should_panic(expected = "the GPU's own")]
    fn what_the_card_would_not_show() {
        let toy = small(1);
        toy.twin().host(toy.rows(Buf::X, 1));
    }

    #[test]
    #[should_panic(expected = "it has")]
    fn a_slice_past_its_buffer() {
        let toy = small(1);
        toy.twin().read(&[toy.rows(Buf::X, 2)], &mut vec![]);
    }
}
