//! A long run on the card. Its commands go in several submissions a stage, each with an event at its end: what the CPU gives, as it
//! gives it, and between them the parts of the stage that wait for nobody, one whenever the card is about to run dry. A queue runs
//! in order: were a stage's mixer given whole before the experts, they would travel behind it.

use super::{Card, Commands};
use crate::gpu;
use crate::nemo::exec::{Finished, Hand, Next, Seen};
use crate::nemo::plan::{Buf, Helpings, Plan, Slice, Step};
use crate::nemo_kernels::host_words;
use ash::vk::{Event, QueryPool};
use std::collections::VecDeque;
use std::io;
use std::ops::Range;

#[cfg(test)]
mod tests;

/// Copies and helpings recorded before the card is given them, if the CPU does not say so earlier: some two milliseconds of work.
const TOGETHER: usize = 2;
/// Places of the clock: two a submission.
const STAMPS: u32 = 8192;

/// What a card has beside its buffers for long runs.
#[derive(Default)]
pub(super) struct Going {
    /// The submissions under way, in order: the event at the end of each, and how many of the stage's copies and helpings are done
    /// with it.
    under: VecDeque<(Event, usize, usize)>,
    /// Events that no submission has.
    spare: Vec<Event>,
    /// With KEYHOLE_TIMES: when each submission of the run began and ended, by the GPU's clock, and how many there were.
    clock: Option<QueryPool>,
    /// The seconds between the two, all submissions' of the last run.
    pub(super) worked: Option<f64>,
    submissions: u32,
}

impl Card {
    pub(super) fn long(&mut self, plan: &Plan, stages: &[Helpings], hand: &mut dyn Hand) -> io::Result<()> {
        self.going.submissions = 0;
        if self.going.clock.is_none() && std::env::var_os("KEYHOLE_TIMES").is_some() {
            self.going.clock = Some(self.gpu.stamps(STAMPS));
        }
        self.events_for(plan);
        stages.iter().for_each(|stage| self.gpu.reset(self.events[stage.stage][0]));
        self.gpu.reset(self.done);
        self.uniforms(plan);
        let mut commands = self.begun();
        let mut at = 0;
        for stage in stages {
            self.steps(&mut commands, plan, at..stage.signal);
            self.gpu.signal_cpu_written(commands.encoder(), self.events[stage.stage][0]);
            self.gives(commands, 0, 0);
            commands = match self.helped(plan, stage, hand) {
                Ok(commands) => commands,
                Err(e) => {
                    // What is submitted goes on to its end; what is recorded is dropped.
                    self.gpu.wait();
                    let under = std::mem::take(&mut self.going.under);
                    self.going.spare.extend(under.into_iter().map(|u| u.0));
                    return Err(e);
                }
            };
            at = stage.helped + 1;
        }
        self.steps(&mut commands, plan, at..plan.steps.len());
        self.gpu.signal_cpu_written(commands.encoder(), self.done);
        self.gives(commands, 0, 0);
        self.gpu.wait_for_gpu(self.done);
        self.all_done();
        self.said();
        Ok(())
    }

    /// The helpings of a stage, and what is free of them; its picks are there once the stage's event is set. The commands returned
    /// were not given yet: what follows goes behind them.
    pub(super) fn helped(&mut self, plan: &Plan, stage: &Helpings, hand: &mut dyn Hand) -> io::Result<Commands> {
        let words = host_words(self.moe.latent, self.moe.used);
        let mut free = stage.free.iter().cloned();
        let before = std::mem::take(&mut self.going.under);
        let mut commands = self.begun();
        if let Some(part) = free.next() {
            self.steps(&mut commands, plan, part);
            commands = self.gives(commands, 0, 0);
        }
        self.gpu.wait_for_gpu(self.events[stage.stage][0]);
        for (event, ..) in before {
            self.gpu.wait_for_gpu(event);
            self.going.spare.push(event);
        }
        let rows = self.seen(&Slice { buf: Buf::HostIn, at: 0, bytes: (4 * plan.run.count * words) as u64 });
        let [scratch, passing, lists, back] = [Buf::Scratch, Buf::Passing, Buf::Lists, Buf::Back].map(|buf| self.whole(buf));
        let (mut copies, mut helps, mut fresh, mut done) = (0, 0, 0, Finished::default());
        loop {
            while let Some(&(event, c, h)) = self.going.under.front().filter(|u| self.gpu.is_set(u.0)) {
                (done.copies, done.helps) = (c, h);
                self.going.spare.push(event);
                self.going.under.pop_front();
            }
            if self.going.under.is_empty() {
                if let Some(part) = free.next() {
                    commands = if fresh > 0 { self.gives(commands, copies, helps) } else { commands };
                    self.steps(&mut commands, plan, part);
                    (commands, fresh) = (self.gives(commands, copies, helps), 0);
                }
            }
            // Everything on one queue: a helping comes behind every copy given before it.
            done.ready = copies;
            // Safety: mapped memory of these sizes. The GPU wrote the rows before it said so and writes them again only behind this
            // stage; which places of the others it still reads `hand` is told.
            let mut seen = unsafe {
                Seen {
                    rows: std::slice::from_raw_parts(rows as *const u32, plan.run.count * words),
                    scratch: std::slice::from_raw_parts_mut(scratch.0, scratch.1),
                    passing: std::slice::from_raw_parts_mut(passing.0, passing.1),
                    lists: std::slice::from_raw_parts_mut(lists.0 as *mut u32, lists.1 / 4),
                    back: std::slice::from_raw_parts_mut(back.0 as *mut f32, back.1 / 4),
                }
            };
            match hand.next(stage.stage, &mut seen, done)? {
                Next::Copy(pairs) => {
                    self.all_copied(commands.encoder(), &pairs);
                    (copies, fresh) = (copies + 1, fresh + 1);
                }
                Next::Help(place) => {
                    self.steps(&mut commands, plan, stage.help[place as usize].clone());
                    (helps, fresh) = (helps + 1, fresh + 1);
                }
                Next::Again => {}
                Next::Send => fresh = if fresh > 0 { TOGETHER } else { 0 },
                Next::Wait => {
                    if fresh > 0 {
                        (commands, fresh) = (self.gives(commands, copies, helps), 0);
                    }
                    let first = self.going.under.front().expect("the CPU waits, and nothing is under way").0;
                    self.gpu.wait_for_gpu(first);
                }
                Next::Done => break,
            }
            if fresh >= TOGETHER {
                (commands, fresh) = (self.gives(commands, copies, helps), 0);
            }
        }
        for part in free {
            self.steps(&mut commands, plan, part);
        }
        Ok(commands)
    }

    /// New commands, which see what the CPU wrote before they are given.
    fn begun(&self) -> Commands {
        let mut commands = Commands::new(&self.gpu);
        self.gpu.host_barrier(commands.encoder());
        if let Some(clock) = self.going.clock.filter(|_| self.going.submissions < STAMPS / 2) {
            self.gpu.clear_stamps(commands.encoder(), clock, 2 * self.going.submissions, 2);
            self.gpu.stamp(commands.encoder(), clock, 2 * self.going.submissions, None);
        }
        commands
    }

    fn steps(&mut self, commands: &mut Commands, plan: &Plan, of: Range<usize>) {
        for step in &plan.steps[of] {
            if !matches!(step, Step::Free(_) | Step::Help(..) | Step::Helped(_)) {
                self.record(commands, step);
            }
        }
    }

    /// Gives the card these commands, behind which so many copies and helpings of the stage are done, and begins the next.
    fn gives(&mut self, mut commands: Commands, copies: usize, helps: usize) -> Commands {
        if let Some(clock) = self.going.clock.filter(|_| self.going.submissions < STAMPS / 2) {
            self.gpu.stamp(commands.encoder(), clock, 2 * self.going.submissions + 1, None);
        }
        self.going.submissions += 1;
        let event = self.going.spare.pop().unwrap_or_else(|| self.gpu.event());
        self.gpu.reset(event);
        self.gpu.signal_cpu_written(commands.encoder(), event);
        gpu::wrote_host(); // experts on their way, helpings
        self.gpu.submit([commands.finish()]);
        self.going.under.push_back((event, copies, helps));
        self.begun()
    }

    fn all_done(&mut self) {
        while let Some((event, ..)) = self.going.under.pop_front() {
            self.gpu.wait_for_gpu(event);
            self.going.spare.push(event);
        }
    }

    /// With KEYHOLE_TIMES: how much of the run's time the GPU was at work.
    fn said(&mut self) {
        if let Some(clock) = self.going.clock {
            let at = self.gpu.stamped_from(clock, 0, 2 * self.going.submissions.min(STAMPS / 2));
            let busy: u64 = at.chunks_exact(2).map(|s| s[1] - s[0]).sum();
            let whole = at[at.len() - 1] - at[0];
            self.going.worked = Some(busy as f64 / 1e9);
            eprintln!("  the card: at work {:.1} ms of {:.1}, in {} submissions", busy as f64 / 1e6, whole as f64 / 1e6, self.going.submissions);
        }
    }
}
