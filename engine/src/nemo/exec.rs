//! What carries a plan out: the card, or its twin on the CPU, which gives the same bits.

use super::plan::{Buf, Plan, Slice};
use crate::gpu::Gpu;
use std::io;

/// The CPU's side of a run.
pub trait Hand {
    /// Its part of a stage of a short run: the stage, its rows of `Buf::HostIn` (`nemo_kernels::host_words` each), and the picks'
    /// outputs [row][pick][latent] in `Buf::Back`, of which it fills those whose slot is NONE. Both are memory the CPU caches, and
    /// any thread may write the second; all have ended when it returns. Nothing behind the stage's `Wait` runs before that.
    fn stage(&mut self, s: usize, rows: &[u32], back: &mut [f32]) -> io::Result<()>;

    /// A piece of work that no stage waits for, some tens of microseconds at most: asked for again and again while the executor
    /// waits for the GPU in a short run, until it says that there was nothing to do.
    fn idle(&mut self) -> bool {
        false
    }

    /// Of a long run: what to do next for stage `s`. Asked again and again until it says `Done`; `done` counts from the stage's
    /// beginning.
    fn next(&mut self, s: usize, seen: &mut Seen, done: Finished) -> io::Result<Next>;
}

/// What the CPU sees of a stage of a long run: its rows of `Buf::HostIn`, all of `Buf::Scratch` where it can write it, else all of
/// `Buf::Passing` (the other is empty), and all of `Buf::Lists`. A place of the last three may be written once the copy or every
/// helping that read it before is done (`Finished`). All of `Buf::Back` is for outputs that the CPU computes: a row of it is written once a
/// stage, and copies bring them to where the card's own outputs are.
pub struct Seen<'a> {
    pub rows: &'a [u32],
    pub scratch: &'a mut [u8],
    pub passing: &'a mut [u8],
    pub lists: &'a mut [u32],
    pub back: &'a mut [f32],
}

/// Of the stage's `Next::Copy`s, behind how many any helping given now comes, and how many are done; how many of its helpings are
/// done. Always the first so many of those given.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Finished {
    pub ready: usize,
    pub copies: usize,
    pub helps: usize,
}

pub enum Next {
    /// Copies for the card, as one: experts on their way into `Buf::Scratch`, or the outputs of picks out of `Buf::Back` into `Buf::Outs`. A
    /// helping may name experts once they count as ready, and a slot in `Scratch` is written again only when every helping that named it is done.
    Copy(Vec<(Slice, Slice)>),
    /// This place of `Buf::Lists` is filled. An expert that the CPU wrote into `Buf::Scratch` itself has landed there.
    Help(u8),
    /// Nothing for the card yet: the CPU was at work for a while, and asks to be called again.
    Again,
    /// The CPU is about to wait for the drive, or to compute: the card may begin with all it was given.
    Send,
    /// The CPU can go on only when another copy or helping is done.
    Wait,
    /// Every pick of the stage stands in a helping given, or its output in a copy.
    Done,
}

/// A closure of a stage's three arguments has a part in short runs alone, and nothing else to do.
impl<F: FnMut(usize, &[u32], &mut [f32]) -> io::Result<()>> Hand for F {
    fn stage(&mut self, s: usize, rows: &[u32], back: &mut [f32]) -> io::Result<()> {
        self(s, rows, back)
    }

    fn next(&mut self, _: usize, _: &mut Seen, _: Finished) -> io::Result<Next> {
        panic!("a closure has no part in a long run")
    }
}

/// It holds every buffer of the pass and the kernels, both given when it is made.
pub trait Exec {
    /// Carries the plan out. `hand.stage(s, ..)`, or in a long run `hand.next(s, ..)`, is called once everything before `Signal(s)`
    /// is done, and what stands behind `Wait(s)` or `Helped(s)` runs once it has returned or said `Done`. An error of `hand` ends the
    /// run: nothing is left waiting, and the copy of the state that the run started from is whole. Without one it returns when the
    /// last stage's part has: what is behind that may still be under way until `ended`, and nothing can go wrong with it. Where a
    /// written token's part took so long that the system might have reset the card, the parts are asked for once more from the
    /// first on, with the same rows.
    fn run(&mut self, plan: &Plan, hand: &mut dyn Hand) -> io::Result<()>;

    /// Waits until all of the last run is done and what it leaves for the CPU is there (`Buf::HostLogits`, `Record`). Every other
    /// call but `copy`, `write` and `host` waits for that by itself.
    fn ended(&mut self);

    /// Waits until what the last run leaves for the CPU is there: where the plan says when (`Step::Given`) the GPU may still be at
    /// what is behind that, which reads `Buf::Embed`.
    fn given(&mut self) {
        self.ended();
    }

    /// `run`, waited for to its end, and the seconds that the card was at work in it, by its own clock; None where nothing has such a
    /// clock, or a long run was made without KEYHOLE_TIMES. The clock is read behind every step, which takes the run longer.
    fn clocked(&mut self, plan: &Plan, hand: &mut dyn Hand) -> io::Result<Option<f64>> {
        self.run(plan, hand)?;
        self.ended();
        Ok(None)
    }

    /// One step of the plan alone, done when this returns: for the checks that compare step by step. `Wait(s)` runs the
    /// stage's part, `Helped(s)` all of its helpings, whose own steps do nothing here.
    fn step(&mut self, plan: &Plan, step: usize, hand: &mut dyn Hand) -> io::Result<()>;

    /// `bytes` over these slices, one behind another, before anything given later runs: the weights at the load, a
    /// checkpoint back.
    fn write(&mut self, to: &[Slice], bytes: &[u8]);

    /// What these slices hold, one behind another, once everything given so far is done: a checkpoint, the checks.
    fn read(&mut self, from: &[Slice], into: &mut Vec<u8>);

    /// The memory of a slice of a buffer that both processors see (`Buf::Embed`, `HostIn`, `Back`, `HostLogits`, `Record`, `Leaving`,
    /// `Coming`, `Passing`, `Lists`). The caller knows that the GPU does not use it just now. It stays where it is.
    fn host(&mut self, at: Slice) -> &mut [u8];

    /// Copies, in this order, before the next run: experts that trade places. They have landed when that run's first stage is
    /// asked for.
    fn copy(&mut self, pairs: &[(Slice, Slice)]);

    /// Waits until everything given is done, the copies too. Memory that two buffers share (`room::Block`) may be the other one's from here
    /// on, and changes hands nowhere else.
    fn settle(&mut self);

    /// The card, for what else runs on it between two runs; None: the CPU does it all.
    fn gpu(&self) -> Option<&Gpu> {
        None
    }
}

/// Of a buffer that both processors see (`Exec::host`), whether the CPU reads it, and so needs it in RAM and in memory it caches,
/// or only writes it. None: the GPU's own.
pub(super) fn in_ram(buf: Buf) -> Option<bool> {
    match buf {
        Buf::HostIn | Buf::Back | Buf::HostLogits | Buf::Record | Buf::Leaving => Some(true),
        Buf::Embed | Buf::Coming | Buf::Passing | Buf::Lists => Some(false),
        _ => None,
    }
}
