//! A written run's commands past wgpu's recording (crate::reel; KEYHOLE_RAW_RUNS=0: through wgpu, as before): the same kernels
//! on the same buffers as `Enc::encode_layer` and its neighbours give wgpu, so the same bits. A run goes to the GPU in one
//! submission whatever its length, its commands recorded on a thread beside the run of its kind before it (`Reels::again`), and
//! leaves the next runs nothing else to make.
//!
//! What such commands depend on is `Ahead`'s, and how many positions' logits the run wants. The first run of each
//! kind goes through wgpu as before, so that wgpu has seen every buffer used before a reel uses it; the second
//! makes the reel. A run that times its jobs, or keeps the router's scores or a trace, goes as before.
//!
//! With its own barriers the engine also says what runs beside what, where wgpu orders kernels one by one: a layer's shared
//! expert needs nothing of the picks, and its three kernels run beside the picks and the VRAM experts' two, where they stood
//! between them; and one barrier hands the picks to the CPU and starts what follows (`Enc::acts`).
//!
//! What a pass sends behind its run is in the run's reel too (`Tail`), so that the GPU goes on to it at once.

use super::encode::{chosen, Runs};
use super::*;
use crate::reel::{Act, Reel};

/// What lies behind a written pass's run in the run's own submission (`crate::gpu::one_submission`): the head's catch-up of
/// the run's positions, and the next pass's draft steps on a guess (draft.rs `Guessing`, `Chain`), the same kernels as
/// `Qwen4::guess_found`, `head_run` and `guess_step` send in a submission of their own. That one began some 77 us after the
/// logits were there, and the CPU has its guess 13 us after them. The run begins while the chain of the pass before may still
/// go on: that one is seen done, and the events of both cleared, before the CPU's part of the run's first layer, which the GPU
/// waits for (`Qwen4::tail_sent`).
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Tail {
    pub(super) steps: usize, // the draft steps: the first on the guess, and the chain's behind it
    best: bool, // the most likely token after each position first, for a guess where the caller's draws are not known
}

/// A kind of run: what its commands depend on, the positions whose logits it wants, and what lies behind it.
type Kind = (Ahead, usize, Option<Tail>);

/// The reels of a load, the kinds of run that have gone through wgpu, and the commands of the next run of each kind.
#[derive(Default)]
pub(super) struct Reels {
    seen: Vec<Kind>,
    made: Vec<(Kind, Reel)>,
    ready: Vec<Option<wgpu::CommandBuffer>>, // [reel]: its commands for the next run of its kind
    pub(super) played: usize, // runs that went as reels since the load
}

impl Reels {
    /// The commands of the reel of `Qwen4::reel_of`, for a run that plays it now.
    pub(super) fn play(&mut self, gpu: &Gpu, i: usize) -> wgpu::CommandBuffer {
        self.played += 1;
        self.ready[i].take().unwrap_or_else(|| commands(gpu, &self.made[i].1))
    }

    /// The reel whose commands are to be made again (`commands`, kept by `keep`) once a run has taken them.
    pub(super) fn again(&self, i: usize) -> &Reel {
        &self.made[i].1
    }

    pub(super) fn keep(&mut self, i: usize, ready: Option<wgpu::CommandBuffer>) {
        self.ready[i] = ready;
    }

    /// Without the reels, whose kernels or buffers may be others from now on. The GPU must be done with them.
    pub(super) fn clear(&mut self) {
        self.made.clear();
        self.ready.clear();
    }
}

/// A reel in a command buffer of wgpu's.
pub(super) fn commands(gpu: &Gpu, reel: &Reel) -> wgpu::CommandBuffer {
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    gpu.play(&mut enc, reel);
    enc.finish()
}

/// The kernels a list of jobs runs, in order (`encode::dispatch`).
struct Listed<'a>(&'a mut Vec<Act>);

impl Runs for Listed<'_> {
    fn run(&mut self, pipes: &[ComputePipeline], jobs: &[Job], count: usize) {
        for j in jobs {
            let (kernel, bind, grid) = chosen(j, count);
            if !grid.contains(&0) {
                self.0.push(Act::Run(pipes[kernel].clone(), bind.clone(), grid));
            }
        }
    }
}

/// Whether a layer's shared expert runs beside its picks and its VRAM experts (`Enc::acts`).
fn beside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_RAW_ORDER").is_none_or(|v| v != "0"))
}

impl Enc<'_> {
    /// A run's commands from its first layer to its output, as `encode_start`, `encode_layer`, `encode_join` and
    /// `encode_end` give them to wgpu; `caught`: copies of what the CPU writes before the first layer's sums. None for a run they do more for.
    fn acts(&self, count: usize, wanted: usize, checked: bool, clock: Option<(vk::QueryPool, u32)>, mut caught: Vec<Act>) -> Option<Vec<Act>> {
        let (_, logits_set) = self.logits_ram?;
        let parts = self.kvram.is_some_and(|kv| count > kv.part); // their `Pos` are written as the commands are made
        if self.seen.is_some() || self.jobs.is_some() || parts {
            return None;
        }
        let rows = (count * self.d * 4) as u64;
        let copy = |from: &Buffer, at: u64, to: &Buffer, to_at: u64, bytes: u64| Act::Copy(from.clone(), at, to.clone(), to_at, bytes);
        let mut acts: Vec<Act> = vec![];
        let stamp = |acts: &mut Vec<Act>, place: usize| {
            if let Some((pool, places)) = clock {
                acts.push(Act::Stamp(pool, place as u32, (place == 0).then_some(places)));
            }
        };
        acts.push(copy(self.start_host, 0, self.cpu_in, 0, rows));
        if self.hist.0 == 0 {
            acts.push(copy(self.start_host, rows, self.ple_in, 0, rows));
        }
        if self.no_wait {
            acts.push(copy(self.mask_host, 0, self.mask, 0, MASK));
        }
        stamp(&mut acts, 0);
        for (l, layer) in self.layer.iter().enumerate() {
            self.mixer_jobs(&mut Listed(&mut acts), l, count, checked);
            if self.record {
                acts.push(copy(self.h, 0, self.record_buffer, (l * self.recorded) as u64 * self.d as u64 * 4, rows));
            }
            match layer.hand.as_ref().filter(|_| !self.whole) {
                Some(hand) => {
                    self.rest(&mut Listed(&mut acts), l, &layer.rest[..layer.rest.len() - 1], count);
                    Listed(&mut acts).run(self.pipes, std::slice::from_ref(hand), count);
                }
                None => {
                    self.rest(&mut Listed(&mut acts), l, &layer.rest, count);
                    acts.push(copy(self.hm, 0, self.x_host, 0, rows));
                    acts.push(copy(self.picked, 0, self.x_host, rows, (count * 12 * self.used) as u64));
                }
            }
            // The shared expert's first product beside the picks, which are one workgroup a position, its activation and its last
            // product beside the VRAM experts' two kernels (module documentation; KEYHOLE_RAW_ORDER=0: before the experts).
            let (first, rest) = layer.vram.split_at(1);
            let (shared, experts) = rest.split_at(rest.len() - 2);
            let beside = beside();
            if beside {
                Listed(&mut acts).run(self.pipes, first, count);
            }
            stamp(&mut acts, 3 * l + 1);
            acts.push(Act::Signal(self.events[l][0], beside));
            // A long run's VRAM experts by expert (run_experts.rs): gate and up wait for the table, and the shared expert's last
            // product runs beside them, its activation, where that is a kernel of its own, beside the table.
            let by_expert = self.run_experts.filter(|_| beside).and_then(|r| r.acts(l, count));
            match (beside, by_expert) {
                (true, Some((table, inputs, outputs))) => {
                    let mut own = vec![];
                    Listed(&mut own).run(self.pipes, shared, count);
                    let last = own.pop();
                    acts.push(table);
                    acts.extend(own);
                    acts.extend(inputs);
                    acts.extend(last);
                    acts.extend(outputs);
                }
                (true, None) => {
                    Listed(&mut acts).run(self.pipes, &experts[..1], count);
                    Listed(&mut acts).run(self.pipes, shared, count);
                    Listed(&mut acts).run(self.pipes, &experts[1..], count);
                }
                (false, _) => Listed(&mut acts).run(self.pipes, &layer.vram, count),
            }
            acts.extend(self.warm_up.and_then(|w| w.call(l)).map(|(pipe, bind, groups)| Act::Run(pipe.clone(), bind.clone(), groups))); // beside them (`WarmUp`)
            stamp(&mut acts, 3 * l + 2);
            acts.push(Act::Wait(self.events[l][1]));
            if l == self.hist.0 || self.hist.0 >= self.layers {
                acts.append(&mut caught); // behind the n-gram layer, whose rows were where the head's come now
            }
            if !self.bar {
                acts.push(copy(self.cpu_host, 0, self.cpu_in, 0, rows));
            }
            if l + 1 == self.hist.0 {
                acts.push(copy(self.start_host, rows, self.ple_in, 0, rows));
            }
            if self.no_wait && l + 1 < self.layers {
                let at = (l + 1) as u64 * MASKS;
                acts.push(copy(self.mask_host, at, self.mask, at, MASK));
            }
            stamp(&mut acts, 3 * l + 3);
        }
        let into = self.logits_ram.map_or(self.logits_staging, |(buffer, _)| buffer);
        let (logits, sent) = match wanted == 1 && !checked {
            true => {
                acts.extend(self.rows_last.iter().map(|(from, to, size)| copy(from, (count - 1) as u64 * size, to, 0, *size)));
                Listed(&mut acts).run(self.pipes, self.output, 1);
                (self.logits_buffer, self.vocab)
            }
            false => {
                Listed(&mut acts).run(self.pipes, self.output_all, count);
                (self.logits_all, count * self.vocab)
            }
        };
        if let Some((_, places)) = clock {
            stamp(&mut acts, places as usize - 2);
        }
        if !self.few || few::checking() {
            acts.push(copy(logits, 0, into, 0, sent as u64 * 4));
        }
        // Before the event the CPU waits for: wgpu does not know that this run writes the staging buffer, and maps it
        // without waiting for the run.
        if self.record {
            acts.push(copy(self.record_buffer, 0, self.record_staging, 0, self.record_buffer.size()));
        }
        acts.push(Act::Signal(logits_set, false));
        if let Some((pool, places)) = clock {
            stamp(&mut acts, places as usize - 1);
            let (room, event) = self.gpu.stamps_room(pool)?;
            acts.push(Act::Stamps(pool, places, room, event));
        }
        Some(acts)
    }
}

impl Qwen4 {
    /// What a pass's run of `count` positions takes behind it in its own submission (`Tail`); None where nothing is guessed
    /// (`guess_found`), or with KEYHOLE_ONE_SUBMIT set.
    pub(super) fn tail_of(&self, count: usize, checked: bool) -> Option<Tail> {
        if !(crate::gpu::one_submission() && draft::behind() && (checked || self.pass_step)) || self.dump.is_some() || self.pos + count >= self.ctx {
            return None;
        }
        let head = self.head.as_ref().filter(|head| head.guessing.is_some())?;
        let steps = self.floors(self.pos + count).len().min(self.draft.min(self.short - 1));
        Some(Tail { steps: if head.chain.is_some() { steps.max(1) } else { 1 }, best: !(step::guess_drawn() && self.draws.is_some()) })
    }

    /// The commands of `Tail` for a run of `count` positions; and those that bring the head's rows and `Pos` of its catch-up
    /// in from RAM (`Guessing::caught`), which the CPU writes once the run is on its way.
    fn tail_acts(&self, tail: Tail, count: usize, checked: bool) -> Option<(Vec<Act>, Vec<Act>)> {
        let head = self.head.as_ref()?;
        let (g, n) = (head.guessing.as_ref()?, if checked { count - 1 } else { 0 }); // the positions the head catches up on
        let (row, one) = ((16 * self.d) as u64, (4 * self.d) as u64);
        let copy = |from: &Buffer, at: u64, to: &Buffer, bytes: u64| Act::Copy(from.clone(), at, to.clone(), 0, bytes);
        let run = |acts: &mut Vec<Act>, jobs: &[Job], count: usize| Listed(acts).run(&self.pipes, jobs, count);
        let sorted = |acts: &mut Vec<Act>, these: Vec<Act>| {
            acts.push(Act::Sorted(these.len()));
            acts.extend(these);
        };
        let caught = match n {
            0 => vec![],
            _ => vec![copy(&g.caught.0, 0, &head.params, 16), copy(&g.caught.0, 16, &head.fan, 16), copy(&g.caught.0, draft::CAUGHT as u64, &self.ple_in, n as u64 * one)],
        };
        let mut acts = vec![];
        if tail.best {
            run(&mut acts, &g.jobs[checked as usize], count);
            acts.push(Act::Signal(g.events[0], false));
        }
        // The catch-up, as `draft::catch_up` has it.
        let mut these = vec![];
        match checked {
            true => {
                run(&mut these, &head.jobs[0], n);
                these.push(copy(&head.x, 0, &head.saved, count as u64 * row));
                run(&mut these, &head.jobs[1], 4 * n);
                run(&mut these, &head.jobs[2], n);
            }
            false => {
                run(&mut these, &self.output_all[..1], 1);
                these.push(copy(&head.x, 0, &head.last, row));
            }
        }
        sorted(&mut acts, these);
        // The first draft step once the CPU has filled `given`, as `draft::guess_first` has it.
        let chain = head.chain.as_ref().filter(|_| tail.steps > 1);
        acts.extend(chain.map(|c| Act::Clear(c.state.clone())));
        acts.push(Act::Wait(g.events[1]));
        acts.extend([copy(&g.given, 0, &head.params, 16), copy(&g.given, 16, &head.fan, 16), copy(&g.given, draft::GIVEN as u64, &self.ple_in, one)]);
        if checked {
            acts.push(copy(&g.given, 32, &g.row, 16));
            run(&mut acts, std::slice::from_ref(&g.last_row), 1);
        }
        let stamp = |acts: &mut Vec<Act>, place: usize| acts.extend(chain.and_then(|c| c.clock).map(|clock| Act::Stamp(clock, place as u32, (place == 0).then_some(draft::CHAIN_PLACES))));
        stamp(&mut acts, 0);
        let mut these = vec![];
        head.jobs.iter().zip([1, 4, 1, 1]).for_each(|(jobs, count)| run(&mut these, jobs, count));
        sorted(&mut acts, these);
        stamp(&mut acts, 1);
        // The chain's, as `Chain::encode` has them; without one the step's own event.
        let Some(c) = chain else {
            acts.push(Act::Signal(g.events[2], false));
            return Some((acts, caught));
        };
        for j in 1..=tail.steps {
            run(&mut acts, std::slice::from_ref(&c.next), 1);
            acts.push(Act::Signal(c.events[j - 1], j < tail.steps));
            stamp(&mut acts, 2 * j);
            if j < tail.steps {
                sorted(&mut acts, c.step(&self.pipes));
                stamp(&mut acts, 2 * j + 1);
            }
        }
        Some((acts, caught))
    }

    /// The reel of a run of this kind (`of`, its position None), recorded now if the run before of its kind was the
    /// first (module documentation); None where the run goes through wgpu.
    pub(super) fn reel_of(&mut self, of: Ahead, wanted: usize, tail: Option<Tail>) -> Option<usize> {
        if !self.gpu.reels || self.scores.is_some() || self.trace.is_some() {
            return None;
        }
        let kind = (of, wanted, tail);
        if let Some(i) = self.reels.made.iter().position(|r| r.0 == kind) {
            return Some(i);
        }
        if !self.reels.seen.contains(&kind) {
            self.reels.seen.push(kind);
            return None;
        }
        let began = Instant::now();
        let (behind, caught) = match tail {
            Some(tail) => self.tail_acts(tail, of.count, of.checked)?,
            None => Default::default(),
        };
        let mut acts = self.enc().acts(of.count, wanted, of.checked, of.clock, caught)?;
        acts.extend(behind);
        let reel = self.gpu.reel(acts)?;
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            let [kernels, barriers] = reel.counts;
            println!("  a run of {}{}{}: its commands listed in {:.1} ms, {kernels} kernels and copies, {barriers} barriers between them", of.count, if of.checked { " that checks drafts" } else { "" }, tail.map_or(String::new(), |t| format!(" with {} draft steps behind it", t.steps)), began.elapsed().as_secs_f64() * 1e3);
        }
        self.reels.made.push((kind, reel));
        self.reels.ready.push(None);
        Some(self.reels.made.len() - 1)
    }
}
