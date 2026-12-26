//! A plan carried out on the GPU.
//!
//! **A short run**, of `SHORT` positions at most, goes in one submission: at a `Signal` the GPU sets an event and goes on, at a
//! `Wait` it waits for one that the CPU sets, so that it never stands still between two submissions. **A longer one** is cut at each
//! `Wait`: the CPU's part of such a run may read the drive for more than a second, and a card whose work runs past two is reset by
//! Windows. The commands behind the wait are submitted when the part has returned. A short run waits for the drive for some
//! milliseconds at most; where a swamped PC makes a second of them, a guard (`super::guard`) lets the GPU go on, and the run goes once
//! more, cut the same way.
//!
//! **A written pass's commands** are the same every time for its length: what changes stands in `Buf::Pos`. So the list of a short run
//! is kept as the driver's own commands (`crate::reel`) once it has run through wgpu, and recorded anew for each run, never given to
//! the GPU twice: in 0.3 ms, where wgpu checks each kernel again in 1.6. Each list has its next commands ready, whatever length the
//! next run has: those of the list just given are recorded again while the GPU is in the blocks before the first part, when this thread
//! has nothing to do. A kernel waits there only for kernels that wrote what it reads, or read or
//! wrote what it writes. Where the device's functions are not watched, everything goes through wgpu.
//!
//! **The CPU's rows** (`Buf::Back`) stay in RAM, where the part wrote them: the kernel that adds them up reads them over the card's
//! link, beside the shared expert's product. Written into VRAM they had to be read back before the GPU was let go on, or it started from
//! other numbers, and that read stood behind the GPU's own: 5.7 us a stage.
//!
//! **A long run** (`plan::goes_long`) goes in many submissions a stage: `card/long.rs`.

use super::exec::{Exec, Hand, in_ram};
use super::guard::Guard;
use super::plan::{Buf, Kernels, Plan, SHORT, Slice, Step, UNIFORM};
use super::room::Block;
use super::shape::Moe;
use crate::gpu::{self, Gpu};
use crate::nemo_kernels::host_words;
use crate::reel::{Act, Reel};
use ash::vk::{Buffer, BufferCopy, DeviceMemory, Event, QueryPool};
use std::collections::{HashMap, VecDeque};
use std::io;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};
use wgpu::BufferUsages as U;

mod long;

/// Bytes of a piece of `read` and `write`; two are under way at a time.
const PIECE: usize = 16 << 20;
/// Bytes that `write` leaves to the next submission: the tables of a few stages' slots.
const WORDS: usize = 64 << 10;
/// Bind groups kept. A plan of a length has some 600; a long session's prompts end in pieces of every length.
const BINDS: usize = 16_384;
/// Reels kept: a length has one for each kind of logits asked for, on either side of the edge where the attention chooses. Written
/// passes take `SHORT` on a side; the others are of prompts' last pieces.
const REELS: usize = 16;
/// How long a submission in which the GPU waits for the CPU may be under way: half of what Windows gives a card.
const PATIENCE: Duration = Duration::from_secs(1);

/// Memory both processors see, mapped for the program's life.
#[derive(Clone, Copy)]
struct Mapped(*mut u8);

// Safety: an address; who may use the memory when, the events say.
unsafe impl Send for Mapped {}

struct Room {
    buffer: wgpu::Buffer,
    /// The driver's own name of it, where that is known.
    raw: Option<Buffer>,
    bytes: u64,
    /// Where the CPU sees it, if it does.
    seen: Option<Mapped>,
}

/// A piece of RAM that weights and checkpoints go through.
struct Staging {
    buffer: wgpu::Buffer,
    at: Mapped,
    /// Set while no copy uses it.
    free: Event,
}

/// Commands under way: consecutive kernels go into one pass, which ends where anything else comes.
struct Commands {
    pass: Option<wgpu::ComputePass<'static>>, // dropped before its encoder
    encoder: wgpu::CommandEncoder,
}

impl Commands {
    fn new(gpu: &Gpu) -> Commands {
        Commands { pass: None, encoder: gpu.device.create_command_encoder(&Default::default()) }
    }

    fn pass(&mut self) -> &mut wgpu::ComputePass<'static> {
        self.pass.get_or_insert_with(|| self.encoder.begin_compute_pass(&Default::default()).forget_lifetime())
    }

    fn encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.pass = None;
        &mut self.encoder
    }

    fn finish(mut self) -> wgpu::CommandBuffer {
        self.pass = None;
        self.encoder.finish()
    }
}

/// A short run's list of steps as the driver's own commands.
struct Kept {
    steps: Vec<Step>,
    reel: Reel,
    /// The commands of the next run that has these steps.
    ahead: Option<wgpu::CommandBuffer>,
}

pub struct Card {
    pub gpu: Gpu,
    kernels: Vec<wgpu::ComputePipeline>,
    rooms: HashMap<Buf, Room>,
    /// The memory that some of them share.
    blocks: Vec<DeviceMemory>,
    moe: Moe,
    /// By kernel, by what is bound.
    binds: Vec<HashMap<Vec<Slice>, wgpu::BindGroup>>,
    /// By stage: the GPU's word that the part may begin, the CPU's that its rows are there.
    events: Vec<[Event; 2]>,
    /// Sets the second of each where the CPU is too long about it; made with them.
    guard: Option<Guard>,
    /// The GPU's, at the end of a submission; and where the plan says that what it leaves for the CPU is there (`Step::Given`).
    done: Event,
    given: Event,
    staging: [Staging; 2],
    turn: usize,
    /// Whether the end of the last run may still be under way.
    ending: bool,
    /// Whether that run sets `given`.
    giving: bool,
    reels: Vec<Kept>,
    /// Whether short runs go as reels: where the device takes them, unless a measurement compares.
    pub reeled: bool,
    pub spent: Spent,
    going: long::Going,
}

/// Seconds of the caller's thread in the last run beside its waits for the GPU and the part itself.
#[derive(Clone, Copy, Default, Debug)]
pub struct Spent {
    pub recording: f64,
    pub submitting: f64,
    /// Recording the next run's commands while the GPU works.
    pub ahead: f64,
}

/// Every kernel, on several threads: a driver takes some tens of milliseconds for one.
fn pipelines(gpu: &Gpu, kernels: &Kernels) -> Vec<wgpu::ComputePipeline> {
    let made: Vec<OnceLock<wgpu::ComputePipeline>> = kernels.list.iter().map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(made.len()) {
            scope.spawn(|| {
                loop {
                    let place = next.fetch_add(1, Relaxed);
                    let Some(k) = kernels.list.get(place) else { break };
                    let _ = made[place].set(crate::precise::kernel(gpu, &k.text, &k.constants, &k.access));
                }
            });
        }
    });
    made.into_iter().map(|k| k.into_inner().expect("made above")).collect()
}

/// The memory a buffer's use asks for, zeroed; with `direct` the CPU writes `Buf::Scratch` too (`Sizes::direct`).
fn room(gpu: &Gpu, buf: Buf, bytes: u64, direct: bool) -> Room {
    let mut raw = None;
    let (buffer, seen) = match (buf, in_ram(buf)) {
        // Experts on their way in go over the card's link while the CPU lays them out, and the GPU finds them in its own memory.
        (Buf::Coming, _) => match gpu.vram_mapped(bytes) {
            Some((buffer, _, _, at)) => (buffer, Some(at)),
            None => {
                let (buffer, at) = gpu.host_storage(bytes, false);
                (buffer, Some(at))
            }
        },
        (Buf::Scratch, _) if direct => {
            let (buffer, _, _, at) = gpu.vram_mapped(bytes).expect("VRAM that the CPU writes");
            (buffer, Some(at))
        }
        (_, Some(read)) => {
            let (buffer, at, handle) = gpu.host_storage_raw(bytes, read);
            raw = Some(handle);
            (buffer, Some(at))
        }
        (Buf::Pos, _) => match gpu.uniforms_mapped(bytes) {
            Some((buffer, at)) => (buffer, Some(at)),
            None => (gpu.buffer(bytes, U::UNIFORM | U::COPY_DST | U::COPY_SRC), None),
        },
        _ => (gpu.storage(bytes), None),
    };
    if in_ram(buf).is_some() {
        // Safety: mapped memory of so many bytes, new. Vulkan promises nothing of what it holds.
        unsafe { seen.expect("mapped").write_bytes(0, bytes as usize) };
    }
    Room { buffer, raw, bytes, seen: seen.map(Mapped) }
}

impl Card {
    /// `kernels` are all that the plans to come take, `buffers` every buffer with its bytes; `moe` says how long a row of picks is.
    /// Without `Buf::Passing` among the buffers, `Buf::Scratch` is VRAM that the CPU writes: the caller knows that there is such.
    /// It lives as long as the program: the driver's memory behind it is not given back.
    pub fn new(mut gpu: Gpu, kernels: &Kernels, buffers: &[(Buf, u64)], moe: Moe) -> Card {
        gpu.own = true; // else what is under 32 MiB takes the next power of two
        let direct = !buffers.iter().any(|(buf, _)| *buf == Buf::Passing);
        let rooms: HashMap<Buf, Room> = buffers.iter().map(|&(buf, bytes)| (buf, room(&gpu, buf, bytes, direct))).collect();
        gpu.own = false;
        let pipelines = pipelines(&gpu, kernels);
        let staging = [(); 2].map(|_| {
            let ((buffer, at), free) = (gpu.host(PIECE as u64, true), gpu.event());
            gpu.set(free);
            Staging { buffer, at: Mapped(at), free }
        });
        let (done, given) = (gpu.event(), gpu.event());
        Card { binds: pipelines.iter().map(|_| HashMap::new()).collect(), kernels: pipelines, rooms, blocks: vec![], moe, events: vec![], guard: None, done, given, staging, turn: 0, ending: false, giving: false, reels: vec![], reeled: gpu.reels, spent: Spent::default(), going: Default::default(), gpu }
    }

    /// The buffers of these names are gone, and their memory is free.
    fn unmake(&mut self, buffers: impl Iterator<Item = Buf>) {
        let before = self.rooms.len();
        buffers.for_each(|buf| drop(self.rooms.remove(&buf)));
        if self.rooms.len() < before {
            // What holds the old buffers goes with them.
            self.binds.iter_mut().for_each(HashMap::clear);
            self.reels.clear();
            self.gpu.wait();
        }
    }

    /// Makes further buffers of the GPU's own: those whose size follows from what the others left of VRAM. A call again first
    /// gives back the memory of those of the same names, for another size.
    pub fn remake(&mut self, buffers: &[(Buf, u64)]) {
        self.unmake(buffers.iter().map(|b| b.0));
        for &(buf, bytes) in buffers {
            assert!(in_ram(buf).is_none() && !matches!(buf, Buf::Back | Buf::Pos | Buf::Scratch), "{buf:?} is memory that does not go back");
            self.rooms.insert(buf, room(&self.gpu, buf, bytes, false));
        }
    }

    /// Makes the buffers that share memory, all but the experts zeroed. A call again first gives back all that the one before it took.
    pub fn share(&mut self, blocks: &[Block]) {
        self.unmake(blocks.iter().flat_map(|block| &block.buffers).map(|b| b.0));
        self.blocks.drain(..).for_each(|memory| self.gpu.free(memory));
        let mut commands = Commands::new(&self.gpu);
        for block in blocks {
            let memory = self.gpu.block(block.bytes);
            for &(buf, at, bytes) in &block.buffers {
                assert!(at + bytes <= block.bytes && in_ram(buf).is_none() && !matches!(buf, Buf::Pos | Buf::Coming | Buf::Scratch), "{buf:?} in a block of the GPU's own memory");
                let (buffer, raw) = self.gpu.alias_raw(memory, at, bytes);
                if !matches!(buf, Buf::Experts(_)) {
                    commands.encoder().clear_buffer(&buffer, 0, None);
                }
                self.rooms.insert(buf, Room { buffer, raw: Some(raw), bytes, seen: None });
            }
            self.blocks.push(memory);
        }
        self.gpu.submit([commands.finish()]);
        self.settle();
    }

    fn room(&self, buf: Buf) -> &Room {
        self.rooms.get(&buf).unwrap_or_else(|| panic!("{buf:?} was not made"))
    }

    /// Where the CPU sees a slice.
    fn seen(&self, s: &Slice) -> *mut u8 {
        let room = self.room(s.buf);
        assert!(s.at.checked_add(s.bytes).is_some_and(|end| end <= room.bytes), "bytes {} on of {:?}, {} of them: it has {}", s.at, s.buf, s.bytes, room.bytes);
        // Safety: inside the buffer.
        unsafe { room.seen.unwrap_or_else(|| panic!("{:?} is the GPU's own", s.buf)).0.add(s.at as usize) }
    }

    /// All of a buffer as the CPU sees it: nothing where it does not.
    fn whole(&self, buf: Buf) -> (*mut u8, usize) {
        self.rooms.get(&buf).and_then(|room| Some((room.seen?.0, room.bytes as usize))).unwrap_or((std::ptr::NonNull::<u32>::dangling().as_ptr().cast(), 0))
    }

    fn bound(&mut self, kernel: usize, bind: &[Slice]) -> wgpu::BindGroup {
        if let Some(group) = self.binds[kernel].get(bind) {
            return group.clone();
        }
        if self.binds.iter().map(HashMap::len).sum::<usize>() >= BINDS {
            self.binds.iter_mut().for_each(HashMap::clear);
        }
        let entries: Vec<wgpu::BindGroupEntry> = bind
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let resource = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.room(s.buf).buffer, offset: s.at, size: wgpu::BufferSize::new(s.bytes) });
                wgpu::BindGroupEntry { binding: i as u32, resource }
            })
            .collect();
        let layout = self.kernels[kernel].get_bind_group_layout(0);
        let group = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries });
        self.binds[kernel].insert(bind.to_vec(), group.clone());
        group
    }

    fn copied(&self, encoder: &mut wgpu::CommandEncoder, from: &Slice, to: &Slice) {
        assert!(from.bytes == to.bytes && from.buf != to.buf, "a copy from {from:?} to {to:?}");
        encoder.copy_buffer_to_buffer(&self.room(from.buf).buffer, from.at, &self.room(to.buf).buffer, to.at, from.bytes);
    }

    /// Copies that depend on nothing on its way, and which the kernels behind them wait for: those from one buffer into another as one
    /// command where the driver's own names of the two are known.
    fn all_copied(&self, encoder: &mut wgpu::CommandEncoder, pairs: &[(Slice, Slice)]) {
        let Some((from, to)) = pairs.first() else { return };
        match (self.room(from.buf).raw, self.room(to.buf).raw) {
            (Some(a), Some(b)) if pairs.iter().all(|(f, t)| (f.buf, t.buf) == (from.buf, to.buf)) => {
                let inside = |s: &Slice| s.at + s.bytes <= self.room(s.buf).bytes;
                assert!(pairs.iter().all(|(f, t)| f.bytes == t.bytes && inside(f) && inside(t)), "copies from {:?} to {:?}", from.buf, to.buf);
                let regions: Vec<_> = pairs.iter().map(|(f, t)| BufferCopy { src_offset: f.at, dst_offset: t.at, size: f.bytes }).collect();
                self.gpu.copy_regions(encoder, a, b, &regions);
            }
            _ => pairs.iter().for_each(|(from, to)| self.copied(encoder, from, to)),
        }
    }

    /// One step as commands: the one place that knows how they are given. `Wait` is the GPU's wait inside a submission.
    fn record(&mut self, commands: &mut Commands, step: &Step) {
        match step {
            Step::Run { kernel, bind, groups, .. } => {
                let group = self.bound(*kernel, bind);
                let pass = commands.pass();
                pass.set_pipeline(&self.kernels[*kernel]);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
            }
            Step::Copy { from, to } => self.copied(commands.encoder(), from, to),
            Step::Signal(s) => self.gpu.signal_cpu_written(commands.encoder(), self.events[*s as usize][0]),
            Step::Wait(s) => self.gpu.wait_for_cpu_kernels(commands.encoder(), self.events[*s as usize][1]),
            Step::Given => self.gpu.signal_cpu_written(commands.encoder(), self.given),
            Step::Free(_) | Step::Help(..) | Step::Helped(_) => unreachable!("a mark of a long run is no command"),
        }
    }

    /// A short run's command buffers: one, or one more than it has stages where they are `cut` at each wait. With `clock`,
    /// each step's end by the GPU's clock into the pool's place 2 i + 1, the run's beginning into place 0.
    fn recorded(&mut self, plan: &Plan, cut: bool, clock: Option<QueryPool>) -> Vec<wgpu::CommandBuffer> {
        let mut made = vec![];
        let mut commands = Commands::new(&self.gpu);
        if let Some(pool) = clock {
            self.gpu.stamp(commands.encoder(), pool, 0, Some(places(plan)));
        }
        for (i, step) in plan.steps.iter().enumerate() {
            match step {
                Step::Wait(_) if cut => {
                    made.push(std::mem::replace(&mut commands, Commands::new(&self.gpu)).finish());
                    self.gpu.host_barrier(commands.encoder()); // the part's rows
                }
                step => self.record(&mut commands, step),
            }
            if let Some(pool) = clock {
                self.gpu.stamp(commands.encoder(), pool, 2 * i as u32 + 1, None);
            }
        }
        self.gpu.signal_cpu_written(commands.encoder(), self.done);
        made.push(commands.finish());
        made
    }

    /// The steps of a short run as the driver's own commands. With `clock`, when each step could begin and when it was
    /// done into the pool's places 2 i and 2 i + 1.
    fn reel(&mut self, steps: &[Step], clock: Option<QueryPool>) -> Option<Reel> {
        let mut acts = vec![];
        for (i, step) in steps.iter().enumerate() {
            let at = 2 * i as u32;
            match step {
                Step::Run { .. } | Step::Copy { .. } => acts.extend(clock.map(|pool| Act::Timed(pool, at))),
                _ => {}
            }
            acts.push(match step {
                Step::Run { kernel, bind, groups, .. } => Act::Run(self.kernels[*kernel].clone(), self.bound(*kernel, bind), *groups),
                Step::Copy { from, to } => Act::Copy(self.room(from.buf).buffer.clone(), from.at, self.room(to.buf).buffer.clone(), to.at, from.bytes),
                Step::Signal(s) => Act::Signal(self.events[*s as usize][0], false),
                Step::Wait(s) => Act::Wait(self.events[*s as usize][1]),
                Step::Given => Act::Signal(self.given, false),
                Step::Free(_) | Step::Help(..) | Step::Helped(_) => unreachable!("a mark of a long run is no command"),
            });
        }
        acts.push(Act::Signal(self.done, false));
        self.gpu.reel(acts)
    }

    /// The commands of a short run from its reel, whose place it says; None where it has none.
    fn played(&mut self, plan: &Plan) -> Option<(usize, Vec<wgpu::CommandBuffer>)> {
        let at = self.reels.iter().position(|kept| self.reeled && kept.steps == plan.steps)?;
        let ahead = self.reels[at].ahead.take();
        Some((at, vec![ahead.unwrap_or_else(|| self.play(at))]))
    }

    /// A reel's commands, recorded anew.
    fn play(&self, at: usize) -> wgpu::CommandBuffer {
        let mut commands = Commands::new(&self.gpu);
        self.gpu.play(commands.encoder(), &self.reels[at].reel);
        commands.finish()
    }

    /// Keeps the steps of a run that went through wgpu as a reel: every buffer has then been used there once, as a reel asks.
    fn keep(&mut self, plan: &Plan) {
        if !self.reeled || plan.run.count > SHORT || self.reels.iter().any(|kept| kept.steps == plan.steps) {
            return;
        }
        if self.reels.len() == REELS {
            self.reels.remove(0);
        }
        if let Some(reel) = self.reel(&plan.steps, None) {
            self.reels.push(Kept { steps: plan.steps.clone(), reel, ahead: None });
        }
    }

    /// A short run that also says, in nanoseconds of the GPU's clock, when each step could begin and when it was done, for
    /// `Signal`, `Wait` and `Given` nothing. Through wgpu (`reeled` false) a step begins where the one before it was done.
    pub fn timed(&mut self, plan: &Plan, hand: &mut dyn Hand) -> io::Result<Vec<[u64; 2]>> {
        assert!(plan.run.count <= SHORT);
        self.ended();
        let pool = self.gpu.stamps(places(plan));
        self.events_for(plan);
        let clock = Some(pool);
        // As `run`'s, a run whose part was not in time goes once more, before it is given up.
        for again in [true, false] {
            let commands = match self.reeled.then(|| self.reel(&plan.steps, clock)).flatten() {
                Some(reel) => {
                    let mut commands = Commands::new(&self.gpu);
                    self.gpu.clear_stamps(commands.encoder(), pool, 0, places(plan));
                    self.gpu.play(commands.encoder(), &reel);
                    vec![commands.finish()]
                }
                None => self.recorded(plan, false, clock),
            };
            if self.go(plan, commands, None, hand)? {
                break;
            }
            if !again {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "the CPU kept the GPU waiting: this run says nothing of its times"));
            }
        }
        self.ended();
        let mut before = 0;
        let mut times = vec![];
        for (i, step) in plan.steps.iter().enumerate() {
            let at = 2 * i as u32;
            times.push(match step {
                Step::Signal(_) | Step::Wait(_) | Step::Given => [0; 2],
                _ if self.reeled => <[u64; 2]>::try_from(self.gpu.stamped_from(pool, at, 2)).expect("two"),
                _ => [if i == 0 { self.gpu.stamped_from(pool, 0, 1)[0] } else { before }, self.gpu.stamped_from(pool, at + 1, 1)[0]],
            });
            before = if self.reeled { 0 } else { self.gpu.stamped_from(pool, at + 1, 1)[0] };
        }
        // Safety: the run is done.
        unsafe { self.gpu.raw().destroy_query_pool(pool, None) };
        Ok(times)
    }

    /// The kernels and copies of the plan's reel, and the barriers between them; None where it has none.
    #[cfg(test)]
    pub(super) fn counts(&self, plan: &Plan) -> Option<[usize; 2]> {
        self.reels.iter().find(|kept| kept.steps == plan.steps).map(|kept| kept.reel.counts)
    }

    /// Makes the events of the plan's stages, and says which those are.
    fn events_for(&mut self, plan: &Plan) -> Range<usize> {
        let stages = plan.stages();
        if self.events.len() < stages.end {
            while self.events.len() < stages.end {
                self.events.push([self.gpu.event(), self.gpu.event()]);
            }
            let (device, waits) = (self.gpu.raw(), self.events.iter().map(|pair| pair[1]).collect::<Vec<_>>());
            // Safety: events that live as long as the device; the guard lets nobody else set one meanwhile. Of a device that is lost
            // the run's own thread hears.
            self.guard = Some(Guard::new(PATIENCE, move || waits.iter().for_each(|&e| _ = unsafe { device.set_event(e) })));
        }
        stages
    }

    fn guard(&self) -> &Guard {
        self.guard.as_ref().expect("made with the events")
    }

    /// The run's commands given to the GPU and its parts called; `ended` waits for the rest. `reel` is the one they were recorded from,
    /// whose next are recorded beside the GPU. False: the CPU was too long about a part, the GPU went on without it, and what the run wrote is
    /// nobody's.
    fn go(&mut self, plan: &Plan, commands: Vec<wgpu::CommandBuffer>, reel: Option<usize>, hand: &mut dyn Hand) -> io::Result<bool> {
        let began = Instant::now();
        let (stages, mut commands) = (self.events_for(plan), commands.into_iter());
        // In one submission with its waits.
        let whole = !stages.is_empty() && commands.len() == 1;
        // The run before is done with them.
        self.events[stages.clone()].iter().flatten().for_each(|&e| self.gpu.reset(e));
        self.gpu.reset(self.done);
        self.gpu.reset(self.given);
        self.uniforms(plan);
        gpu::wrote_host(); // the embeddings
        if whole {
            self.guard().begins();
        }
        self.gpu.submit(commands.next());
        self.spent.submitting = began.elapsed().as_secs_f64();
        if let Some(at) = reel {
            let began = Instant::now();
            self.reels[at].ahead = Some(self.play(at));
            self.spent.ahead = began.elapsed().as_secs_f64();
        }
        for s in stages.clone() {
            self.wait(self.events[s][0], hand);
            if let Err(e) = self.part(plan.run.count, s, hand) {
                // What is submitted goes on to its end on whatever `Back` holds; its results are nobody's.
                self.guard().goes_on(|| self.events[stages].iter().for_each(|pair| self.gpu.set(pair[1])));
                self.guard().ends();
                self.gpu.wait();
                return Err(e);
            }
            if !whole {
                self.gpu.submit(commands.next());
            } else if !self.guard().goes_on(|| self.gpu.set(self.events[s][1])) {
                self.guard().ends();
                self.gpu.wait_for_gpu(self.done);
                return Ok(false);
            }
        }
        self.guard.as_ref().map(Guard::ends);
        (self.ending, self.giving) = (true, plan.steps.contains(&Step::Given));
        Ok(true)
    }

    /// Waits until the GPU sets `event`, the hand at its own work meanwhile.
    fn wait(&self, event: Event, hand: &mut dyn Hand) {
        while !self.gpu.is_set(event) && hand.idle() {}
        self.gpu.wait_for_gpu(event);
    }

    fn uniforms(&self, plan: &Plan) {
        if let Some(to) = self.room(Buf::Pos).seen {
            assert!(!plan.uniforms.is_empty() && plan.uniforms.len() as u64 * UNIFORM <= self.room(Buf::Pos).bytes);
            // Safety: inside the buffer, which the run before is done with.
            unsafe {
                for (i, pos) in plan.uniforms.iter().enumerate() {
                    to.0.add(i * UNIFORM as usize).cast::<[u8; 16]>().write(pos.bytes());
                }
                gpu::landed(to.0.add((plan.uniforms.len() - 1) * UNIFORM as usize + 12));
            }
            return;
        }
        let mut bytes = vec![0u8; plan.uniforms.len() * UNIFORM as usize];
        for (to, pos) in bytes.chunks_exact_mut(UNIFORM as usize).zip(&plan.uniforms) {
            to[..16].copy_from_slice(&pos.bytes());
        }
        self.gpu.queue.write_buffer(&self.room(Buf::Pos).buffer, 0, &bytes);
    }

    /// The CPU's part of stage `s`, whose rows the GPU has handed over. `Gpu::set`, or the next submission, ends its writes.
    fn part(&mut self, count: usize, s: usize, hand: &mut dyn Hand) -> io::Result<()> {
        let Moe { used, latent, .. } = self.moe;
        let (words, floats) = (count * host_words(latent, used), count * used * latent);
        let host = self.seen(&Slice { buf: Buf::HostIn, at: 0, bytes: 4 * words as u64 }) as *const u32;
        let back = self.seen(&Slice { buf: Buf::Back, at: 0, bytes: 4 * floats as u64 }) as *mut f32;
        // Safety: two buffers in mapped memory. The GPU wrote the first before it said so, and writes it again only behind this
        // stage's wait; it read the stage before's rows from the second before it handed this one over, and reads these once it is
        // let go on.
        let (host, back) = unsafe { (std::slice::from_raw_parts(host, words), std::slice::from_raw_parts_mut(back, floats)) };
        if cfg!(test) {
            back.fill(f32::NAN); // so that a row the part forgets does not pass for one
        }
        hand.stage(s, host, back)
    }

    /// Submits, and waits until all of it is done and what it wrote into RAM is seen there.
    fn finished(&self, mut commands: Commands) {
        gpu::wrote_host(); // the embeddings
        self.gpu.reset(self.done);
        self.gpu.signal_cpu_written(commands.encoder(), self.done);
        self.gpu.submit([commands.finish()]);
        self.gpu.wait_for_gpu(self.done);
    }

    /// The next of the two pieces of staging memory, once no copy uses it.
    fn next_staging(&mut self) -> usize {
        self.turn ^= 1;
        self.gpu.wait_for_gpu(self.staging[self.turn].free);
        self.turn
    }

    /// Copies between staging memory `i` and the parts of `group`, one behind another there.
    fn through(&mut self, i: usize, group: &[Slice], out: bool) {
        let mut commands = Commands::new(&self.gpu);
        let (staging, mut at) = (&self.staging[i], 0);
        for s in group {
            let buffer = &self.room(s.buf).buffer;
            match out {
                true => commands.encoder().copy_buffer_to_buffer(buffer, s.at, &staging.buffer, at, s.bytes),
                false => commands.encoder().copy_buffer_to_buffer(&staging.buffer, at, buffer, s.at, s.bytes),
            }
            at += s.bytes;
        }
        gpu::wrote_host();
        self.gpu.reset(staging.free);
        self.gpu.signal_cpu(commands.encoder(), staging.free);
        self.gpu.submit([commands.finish()]);
    }
}

/// Places of the GPU's clock for the plan's steps, two each.
fn places(plan: &Plan) -> u32 {
    2 * plan.steps.len() as u32
}

/// The slices cut into groups of at most `piece` bytes, in order.
fn pieces(slices: &[Slice], piece: u64) -> Vec<Vec<Slice>> {
    let (mut groups, mut left) = (vec![], 0);
    for s in slices {
        let mut done = 0;
        while done < s.bytes {
            if left == 0 {
                groups.push(vec![]);
                left = piece;
            }
            let bytes = left.min(s.bytes - done);
            groups.last_mut().expect("pushed above").push(Slice { buf: s.buf, at: s.at + done, bytes });
            (done, left) = (done + bytes, left - bytes);
        }
    }
    groups
}

fn length(slices: &[Slice]) -> usize {
    slices.iter().map(|s| s.bytes as usize).sum()
}

impl Exec for Card {
    fn gpu(&self) -> Option<&Gpu> {
        Some(&self.gpu)
    }

    fn run(&mut self, plan: &Plan, hand: &mut dyn Hand) -> io::Result<()> {
        self.ended();
        let long = plan.helpings();
        if !long.is_empty() {
            return self.long(plan, &long, hand);
        }
        let began = Instant::now();
        self.events_for(plan);
        let (reel, commands) = match self.played(plan) {
            Some((at, commands)) => (Some(at), commands),
            None => (None, self.recorded(plan, plan.run.count > 1, None)),
        };
        self.spent.recording = began.elapsed().as_secs_f64();
        if !self.go(plan, commands, reel, hand)? {
            eprintln!("the processor kept the GPU waiting for more than {} s, for want of threads or of the drive: this run goes once more in pieces", PATIENCE.as_secs());
            let commands = self.recorded(plan, true, None);
            self.go(plan, commands, None, hand)?;
        }
        self.keep(plan);
        Ok(())
    }

    fn clocked(&mut self, plan: &Plan, hand: &mut dyn Hand) -> io::Result<Option<f64>> {
        if !plan.helpings().is_empty() {
            self.going.worked = None;
            self.run(plan, hand)?;
            return Ok(self.going.worked);
        }
        let mut at_work: Vec<[u64; 2]> = if plan.run.count <= SHORT {
            self.timed(plan, hand)?
        } else {
            self.ended();
            let pool = self.gpu.stamps(places(plan));
            self.events_for(plan);
            let commands = self.recorded(plan, true, Some(pool));
            self.go(plan, commands, None, hand)?;
            self.ended();
            // Behind a wait a step begins with the submission, whose first act is the wait's place of the clock.
            let mut before = self.gpu.stamped_from(pool, 0, 1)[0];
            let mut step = |i: usize| [std::mem::replace(&mut before, self.gpu.stamped_from(pool, 2 * i as u32 + 1, 1)[0]), before];
            let all = (0..plan.steps.len()).map(|i| (step(i), &plan.steps[i])).filter(|(_, s)| !matches!(s, Step::Wait(_))).map(|(time, _)| time).collect();
            // Safety: the run is done.
            unsafe { self.gpu.raw().destroy_query_pool(pool, None) };
            all
        };
        // Steps that nothing keeps apart run side by side.
        at_work.sort_unstable();
        let (mut whole, mut end) = (0, 0);
        for [from, to] in at_work {
            whole += to.saturating_sub(from.max(end));
            end = end.max(to);
        }
        Ok(Some(whole as f64 / 1e9))
    }

    fn ended(&mut self) {
        if std::mem::take(&mut self.ending) {
            self.gpu.wait_for_gpu(self.done);
        }
    }

    fn given(&mut self) {
        if self.ending && self.giving {
            self.gpu.wait_for_gpu(self.given);
        } else {
            self.ended();
        }
    }

    fn step(&mut self, plan: &Plan, step: usize, hand: &mut dyn Hand) -> io::Result<()> {
        self.ended();
        match &plan.steps[step] {
            Step::Signal(_) | Step::Given | Step::Free(_) | Step::Help(..) => Ok(()), // the step before is done, and so are its rows
            _ if plan.of_a_helping(step) => Ok(()),
            Step::Wait(s) => self.part(plan.run.count, *s as usize, hand),
            Step::Helped(_) => {
                self.events_for(plan);
                let mut stage = plan.helpings().into_iter().find(|h| h.helped == step).expect("a stage of a long run");
                stage.free.clear(); // done in their turn
                self.gpu.set(self.events[stage.stage][0]);
                let commands = self.helped(plan, &stage, hand)?;
                self.finished(commands);
                Ok(())
            }
            step => {
                self.uniforms(plan);
                let mut commands = Commands::new(&self.gpu);
                self.gpu.host_barrier(commands.encoder());
                self.record(&mut commands, step);
                self.finished(commands);
                Ok(())
            }
        }
    }

    fn write(&mut self, to: &[Slice], bytes: &[u8]) {
        assert_eq!(length(to), bytes.len(), "bytes for these slices");
        // A few words go in front of whatever is submitted next, in no submission of their own; but not into memory the CPU sees,
        // where it looks for them.
        if bytes.len() <= WORDS && to.iter().all(|s| self.room(s.buf).seen.is_none() && s.bytes % 4 == 0) {
            let mut from = bytes;
            for s in to {
                let (now, rest) = from.split_at(s.bytes as usize);
                self.gpu.queue.write_buffer(&self.room(s.buf).buffer, s.at, now);
                from = rest;
            }
            return;
        }
        let mut from = bytes;
        for group in pieces(to, PIECE as u64) {
            let i = self.next_staging();
            let (now, rest) = from.split_at(length(&group));
            const TASK: usize = 1 << 20;
            let at = self.staging[i].at.0 as usize;
            // Safety: `now` fits the staging memory, which no copy uses; a task has bytes of its own.
            crate::cpu::run(now.len().div_ceil(TASK), &|t| {
                let part = &now[t * TASK..now.len().min((t + 1) * TASK)];
                unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), (at + t * TASK) as *mut u8, part.len()) }
            });
            self.through(i, &group, false);
            from = rest;
        }
        if to.iter().any(|s| in_ram(s.buf).is_some()) {
            self.settle(); // where the CPU may look next
        }
    }

    fn read(&mut self, from: &[Slice], into: &mut Vec<u8>) {
        self.ended();
        into.clear();
        into.reserve(length(from));
        let mut going = VecDeque::new();
        let take = |card: &Card, (i, bytes): (usize, usize), into: &mut Vec<u8>| {
            card.gpu.wait_for_gpu(card.staging[i].free);
            // Safety: the GPU has written them and is done.
            into.extend_from_slice(unsafe { std::slice::from_raw_parts(card.staging[i].at.0, bytes) });
        };
        for group in pieces(from, PIECE as u64) {
            if going.len() == self.staging.len() {
                take(self, going.pop_front().expect("two"), into);
            }
            let i = self.next_staging();
            self.through(i, &group, true);
            going.push_back((i, length(&group)));
        }
        going.into_iter().for_each(|one| take(self, one, into));
    }

    fn host(&mut self, at: Slice) -> &mut [u8] {
        assert!(in_ram(at.buf).is_some(), "{:?} is the GPU's own", at.buf);
        // Safety: mapped memory inside the buffer, zeroed when it was made; the caller knows that the GPU does not use it now.
        unsafe { std::slice::from_raw_parts_mut(self.seen(&at), at.bytes as usize) }
    }

    fn copy(&mut self, pairs: &[(Slice, Slice)]) {
        // At once, not with the run: the GPU has nothing else to do while that is made.
        let mut commands = Commands::new(&self.gpu);
        pairs.iter().for_each(|(from, to)| self.copied(commands.encoder(), from, to));
        // Experts on their way in: the last word of each is there.
        for (from, _) in pairs.iter().filter(|(from, _)| from.buf == Buf::Coming && from.bytes >= 4) {
            // Safety: inside the buffer.
            unsafe { gpu::landed(self.seen(from).add(from.bytes as usize - 4)) };
        }
        self.gpu.submit([commands.finish()]);
    }

    fn settle(&mut self) {
        self.ended();
        // wgpu knows nothing of two buffers on one memory: what either of them was used for is done and seen behind this barrier.
        let mut commands = Commands::new(&self.gpu);
        self.gpu.barrier(commands.encoder());
        self.finished(commands);
    }
}

#[cfg(test)]
mod tests {
    use super::super::lockstep::lockstep;
    use super::super::shape::Shape;
    use super::super::toy::Toy;
    use super::super::twin::Twin;
    use super::super::exec::{Finished, Next, Seen};
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    fn both(toy: &Toy) -> Option<(Card, Twin)> {
        let mut card = Card::new(Gpu::of_a_test()?, &toy.kernels, &toy.buffers(), toy.m);
        toy.fill(&mut card);
        Some((card, toy.twin()))
    }

    #[test]
    fn pieces_of_slices() {
        let s = |at, bytes| Slice { buf: Buf::X, at, bytes };
        assert_eq!(pieces(&[s(0, 40), s(64, 24), s(96, 100)], 64), [vec![s(0, 40), s(64, 24)], vec![s(96, 64)], vec![s(160, 36)]]);
    }

    #[test]
    fn the_twins_bits_by_steps_and_by_runs() {
        for (m, rows) in [(Shape::small(6).moe, 16), (Shape::nano().moe, 16)] {
            let toy = Toy::new(m, rows, 2);
            let Some((mut card, mut twin)) = both(&toy) else { return };
            for count in [1, 2, rows] {
                for e in [&mut card as &mut dyn Exec, &mut twin] {
                    toy.embed(e, count as u64, count);
                }
                if let Some(parted) = lockstep(&toy.plan(count, 0), &toy.kernels, [&mut card, &mut twin], &mut toy.part()).unwrap() {
                    panic!("{count} rows: {parted}");
                }
                // Two runs in turn: the second begins from the copy of the state that the first left.
                for copy in [0, 1] {
                    for e in [&mut card as &mut dyn Exec, &mut twin] {
                        toy.embed(e, 100 + copy as u64, count);
                        e.run(&toy.plan(count, copy), &mut toy.part()).unwrap();
                    }
                    assert!(toy.held(&mut card, count) == toy.held(&mut twin, count), "{count} rows from copy {copy}");
                }
            }
        }
    }

    /// Two lists of steps in turn and one several times: each a reel from its second run on, whose commands are recorded beside the run
    /// before if that had the same, with copies in front or none; and a run timed step by step. All have the twin's bits.
    #[test]
    fn reels_leave_the_twins_bits() {
        let toy = Toy::new(Shape::small(6).moe, 2, 3);
        let Some((mut card, mut twin)) = both(&toy) else { return };
        let mut short = toy.plan(1, 0);
        short.steps.remove(short.steps.len() - 2); // the kernel that carries the state on
        for (turn, kind) in [0, 0, 1, 1, 1, 0, 1, 0, 0].into_iter().enumerate() {
            let plan = if kind == 0 { toy.plan(1, turn % 2) } else { short.clone() };
            for e in [&mut card as &mut dyn Exec, &mut twin] {
                toy.embed(e, turn as u64, 1);
                if turn % 3 == 2 {
                    toy.trade(e, turn as u64);
                }
            }
            if turn < 7 {
                card.run(&plan, &mut toy.part()).unwrap();
            } else {
                let times = card.timed(&plan, &mut toy.part()).unwrap();
                assert!(times.iter().zip(&plan.steps).all(|(t, s)| matches!(s, Step::Signal(_) | Step::Wait(_)) || t[0] > 0 && t[0] <= t[1]), "{times:?}");
            }
            twin.run(&plan, &mut toy.part()).unwrap();
            assert!(toy.held(&mut card, 1) == toy.held(&mut twin, 1), "turn {turn}");
        }
        assert!(!card.gpu.reels || card.reels.len() == 2 && card.reels.iter().all(|kept| kept.ahead.is_some()));
    }

    #[test]
    fn a_part_that_fails_and_a_run_after_it() {
        let toy = Toy::new(Shape::small(6).moe, 3, 3);
        let Some((mut card, mut twin)) = both(&toy) else { return };
        for e in [&mut card as &mut dyn Exec, &mut twin] {
            toy.embed(e, 1, 3);
            e.run(&toy.plan(3, 0), &mut toy.part()).unwrap();
        }
        let (mut before, mut after) = (vec![], vec![]);
        card.read(&[toy.state(1)], &mut before);
        for count in [1, 3] {
            for bad in 0..3 {
                let (mut asked, mut times) = (0, 0);
                let mut good = toy.part();
                let e = card.run(&toy.plan(count, 1), &mut |s: usize, host: &[u32], back: &mut [f32]| {
                    // On a busy PC a run may go once more, from the first stage on and in pieces, of which the last ones are not given then.
                    (asked, times) = if s == 0 { (1, times + 1) } else { (asked + 1, times) };
                    if s == bad { Err(io::Error::other("a read failed")) } else { good(s, host, back) }
                });
                assert_eq!((e.unwrap_err().to_string().as_str(), asked), ("a read failed", bad + 1));
                assert!(times == 2 || card.gpu.is_set(card.done), "nothing is left on the GPU");
                card.read(&[toy.state(1)], &mut after);
                assert!(before == after, "the state the run began from");
            }
            card.run(&toy.plan(count, 1), &mut toy.part()).unwrap();
            twin.run(&toy.plan(count, 1), &mut toy.part()).unwrap();
            assert!(toy.held(&mut card, count) == toy.held(&mut twin, count));
        }
    }

    /// A part that takes longer than a card may wait: the GPU goes on without it, and the run goes once more from its first stage on,
    /// cut at its waits. It leaves the twin's bits, as do the runs behind it; and a part that fails in it ends it like any other.
    #[test]
    fn a_part_that_is_not_in_time() {
        let toy = Toy::new(Shape::small(6).moe, 1, 3);
        let Some((mut card, mut twin)) = both(&toy) else { return };
        for (turn, late) in [None, Some(1), None, Some(2)].into_iter().enumerate() {
            let (plan, mut asked, mut part) = (toy.plan(1, turn % 2), vec![], toy.part());
            for e in [&mut card as &mut dyn Exec, &mut twin] {
                toy.embed(e, turn as u64, 1);
            }
            card.run(&plan, &mut |s: usize, host: &[u32], back: &mut [f32]| {
                if late == Some(s) && !asked.contains(&s) {
                    std::thread::sleep(PATIENCE + Duration::from_millis(300));
                }
                asked.push(s);
                part(s, host, back)
            })
            .unwrap();
            twin.run(&plan, &mut toy.part()).unwrap();
            assert_eq!(asked, (0..late.map_or(0, |s| s + 1)).chain(0..3).collect::<Vec<_>>());
            assert!(toy.held(&mut card, 1) == toy.held(&mut twin, 1), "turn {turn}");
        }
        // A run held to the clock goes once more too: a tune does not end for one late part.
        let (plan, mut asked, mut part) = (toy.plan(1, 0), 0, toy.part());
        let seconds = card.clocked(&plan, &mut |s: usize, host: &[u32], back: &mut [f32]| {
            asked += 1;
            std::thread::sleep(if asked == 1 { PATIENCE + Duration::from_millis(300) } else { Duration::ZERO });
            part(s, host, back)
        });
        assert!(seconds.as_ref().is_ok_and(|s| s.is_some_and(|s| s > 0.0 && s < PATIENCE.as_secs_f64())) && asked == 4, "{seconds:?}, {asked} parts");
        twin.run(&plan, &mut toy.part()).unwrap();
        assert!(toy.held(&mut card, 1) == toy.held(&mut twin, 1));
        let mut asked = 0;
        let e = card.run(&toy.plan(1, 0), &mut |_: usize, _: &[u32], _: &mut [f32]| {
            asked += 1;
            std::thread::sleep(if asked == 1 { PATIENCE + Duration::from_millis(300) } else { Duration::ZERO });
            if asked == 1 { Ok(()) } else { Err(io::Error::other("a read failed")) }
        });
        assert_eq!((e.unwrap_err().to_string().as_str(), asked), ("a read failed", 2));
        for e in [&mut card as &mut dyn Exec, &mut twin] {
            toy.embed(e, 9, 1);
            e.run(&toy.plan(1, 0), &mut toy.part()).unwrap();
        }
        assert!(toy.held(&mut card, 1) == toy.held(&mut twin, 1));
    }

    #[test]
    fn two_that_trade_places_have_landed_at_the_first_part() {
        let toy = Toy::new(Shape::nano().moe, 2, 2);
        let Some((mut card, mut twin)) = both(&toy) else { return };
        for (turn, count) in [1, 2, 1, 2].into_iter().enumerate() {
            for e in [&mut card as &mut dyn Exec, &mut twin] {
                toy.embed(e, turn as u64, count);
            }
            let out = toy.trade(&mut card, 50 + turn as u64);
            assert!(out == toy.trade(&mut twin, 50 + turn as u64));
            let left = Mapped(card.host(toy.leaving()).as_mut_ptr());
            let mut part = toy.part();
            card.run(&toy.plan(count, 0), &mut |s: usize, host: &[u32], back: &mut [f32]| {
                // Safety: nothing writes it before the next copies are given.
                assert!(s > 0 || unsafe { std::slice::from_raw_parts(left.0, out.len()) } == &out[..], "landed");
                part(s, host, back)
            })
            .unwrap();
            twin.run(&toy.plan(count, 0), &mut toy.part()).unwrap();
            assert!(toy.held(&mut card, count) == toy.held(&mut twin, count));
        }
        // With no run behind them.
        let out = toy.trade(&mut card, 99);
        card.settle();
        assert!(card.host(toy.leaving()) == &out[..]);
        toy.trade(&mut twin, 99);
        let (mut a, mut b) = (vec![], vec![]);
        card.read(&toy.traded(), &mut a);
        twin.read(&toy.traded(), &mut b);
        assert!(a == b);
    }

    /// Runs of every length, runs that fail at any stage, stages whose picks are all in VRAM or all the CPU's, copies and writes
    /// between them, several copies of one slot in a batch: whatever came before, a run leaves the twin's bits.
    #[test]
    fn in_any_order() {
        let toy = Toy::new(Shape::small(6).moe, 5, 3);
        let Some((mut card, mut twin)) = both(&toy) else { return };
        let mut seed = 1u64;
        let mut any = |below: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % below
        };
        let one = toy.traded()[0].bytes;
        let there = |buf, i: usize| Slice { buf, at: i as u64 * one, bytes: one };
        let (mut a, mut b) = (vec![], vec![]);
        for turn in 0..500 {
            let (mut moved, what) = (false, any(8));
            for e in [&mut card as &mut dyn Exec, &mut twin] {
                match what {
                    0 => e.settle(),
                    // Two come in one after the other where one was; the first of them goes out again.
                    1 | 2 => {
                        e.settle();
                        let words = crate::nemo_kernels::testing::numbers(turn, 2 * toy.m.latent, 2.0);
                        e.host(Slice { buf: Buf::Coming, ..toy.leaving() }).copy_from_slice(crate::gpu::bytes(&words));
                        let slot = toy.traded()[what - 1];
                        e.copy(&[(slot, there(Buf::Leaving, 0)), (there(Buf::Coming, 0), slot)]);
                        e.copy(&[(slot, there(Buf::Leaving, 1)), (there(Buf::Coming, 1), slot)]);
                        moved = true;
                    }
                    _ => {}
                }
            }
            // A stage's experts all in VRAM, all the CPU's, or some: behind the copies, as a move's new slots are.
            if any(3) == 0 {
                let (stage, some) = (any(3), [0, 0xFFF, any(0xFFF)][any(3)]);
                for e in [&mut card as &mut dyn Exec, &mut twin] {
                    toy.place(e, stage, |e| some >> e & 1 == 1);
                }
            }
            let (count, copy) = (1 + any(5), any(2));
            let plan = toy.plan(count, copy);
            for e in [&mut card as &mut dyn Exec, &mut twin] {
                toy.embed(e, turn, count);
            }
            if moved {
                twin.read(&[toy.leaving()], &mut b);
            }
            let out = Mapped(card.host(toy.leaving()).as_mut_ptr());
            // Safety: nothing writes it before the next copies are given.
            let landed = |b: &[u8]| assert!(unsafe { std::slice::from_raw_parts(out.0, b.len()) } == b, "landed");
            if any(3) == 0 {
                let (bad, mut good) = (any(3), toy.part());
                let e = card.run(&plan, &mut |s: usize, host: &[u32], back: &mut [f32]| {
                    if s == 0 && moved { landed(&b) }
                    if s == bad { Err(io::Error::other("a read failed")) } else { good(s, host, back) }
                });
                assert!(e.is_err());
                card.read(&[toy.state(copy)], &mut a);
                twin.read(&[toy.state(copy)], &mut b);
                assert!(a == b, "turn {turn}: the state the run began from");
                moved = false;
            }
            // The part's rows made on the pool's threads.
            let mut part = toy.part();
            card.run(&plan, &mut |s: usize, host: &[u32], back: &mut [f32]| {
                if s == 0 && moved {
                    landed(&b);
                }
                let mut made = vec![f32::NAN; back.len()];
                part(s, host, &mut made)?;
                let rows: Vec<_> = back.chunks_mut(256).zip(made.chunks(256)).map(std::sync::Mutex::new).collect();
                crate::cpu::run(rows.len(), &|i| {
                    let (to, from) = &mut *rows[i].lock().unwrap();
                    to.copy_from_slice(from);
                });
                Ok(())
            })
            .unwrap();
            twin.run(&plan, &mut toy.part()).unwrap();
            assert!(toy.held(&mut card, count) == toy.held(&mut twin, count), "turn {turn}: {count} rows from copy {copy}");
        }
    }

    /// The hand is asked for its own work while the GPU is waited for, and the run returns before its end: what is given behind it
    /// then, a copy and a few words, comes behind what the run still does.
    #[test]
    fn work_beside_a_run_and_behind_it() {
        struct Beside<P>(P, usize, usize);
        impl<P: FnMut(usize, &[u32], &mut [f32]) -> io::Result<()>> Hand for Beside<P> {
            fn stage(&mut self, s: usize, rows: &[u32], back: &mut [f32]) -> io::Result<()> {
                self.1 = 0;
                (self.0)(s, rows, back)
            }
            fn idle(&mut self) -> bool {
                (self.1, self.2) = (self.1 + 1, self.2 + 1);
                self.1 < 3
            }
            fn next(&mut self, _: usize, _: &mut Seen, _: Finished) -> io::Result<Next> {
                panic!("no run here is long")
            }
        }
        let toy = Toy::new(Shape::nano().moe, 2, 4);
        let Some((mut card, mut twin)) = both(&toy) else { return };
        let mut asked = 0;
        for turn in 0..40 {
            let count = 1 + turn % 2;
            let (mut left, mut hands) = (vec![], vec![]);
            for e in [&mut card as &mut dyn Exec, &mut twin] {
                toy.embed(e, turn as u64, count);
                let mut hand = Beside(toy.part(), 0, 0);
                e.run(&toy.plan(count, turn / 2 % 2), &mut hand).unwrap();
                hands.push(hand.2);
                // Another norm for the last stage's sum, which the run has read by its end and no sooner.
                e.write(&[toy.norm(3)], &1.5f32.to_le_bytes().repeat(toy.m.latent));
                left.push(toy.held(e, count));
                e.write(&[toy.norm(3)], &2.5f32.to_le_bytes().repeat(toy.m.latent));
            }
            assert!(left[0] == left[1], "turn {turn}");
            asked += hands[0];
        }
        assert!(asked > 0, "the card was never waited for");
    }

    /// Buffers made again smaller give their memory back, and a run after it takes the new ones.
    #[test]
    fn made_again_for_another_size() {
        let toy = Toy::new(Shape::small(6).moe, 3, 2);
        let Some((mut card, mut twin)) = both(&toy) else { return };
        let experts = |bytes: u64| [(Buf::Experts(0), bytes), (Buf::Experts(1), bytes)];
        let mut used = vec![];
        for bytes in [400 << 20, 100 << 20] {
            card.remake(&experts(bytes));
            toy.fill(&mut card);
            for e in [&mut card as &mut dyn Exec, &mut twin] {
                toy.embed(e, bytes, 3);
                e.run(&toy.plan(3, 0), &mut toy.part()).unwrap();
            }
            assert!(toy.held(&mut card, 3) == toy.held(&mut twin, 3));
            used.extend(card.gpu.vram().map(|(_, used)| used));
        }
        assert!(used.is_empty() || used[1] + (300 << 20) < used[0], "{used:?}"); // other tests take some meanwhile
    }

    #[test]
    fn a_run_without_stages() {
        let toy = Toy::new(Shape::small(6).moe, 3, 1);
        let Some((mut card, mut twin)) = both(&toy) else { return };
        for count in [1, 3] {
            let mut plan = toy.plan(count, 0);
            plan.steps.drain(1..plan.steps.len() - 1); // the start, and what leaves for the CPU
            let mut held = [vec![], vec![]];
            for (e, held) in [&mut card as &mut dyn Exec, &mut twin].into_iter().zip(&mut held) {
                toy.embed(e, 5, count);
                e.settle();
                e.run(&plan, &mut |_: usize, _: &[u32], _: &mut [f32]| panic!("no stage")).unwrap();
                e.ended();
                held.extend_from_slice(e.host(toy.rows(Buf::HostLogits, count)));
            }
            assert!(held[0] == held[1] && held[0].iter().any(|&b| b != 0));
        }
    }

    #[test]
    fn written_and_read_in_pieces() {
        let mut toy = Toy::new(Shape::small(6).moe, 1, 1);
        let Some(gpu) = Gpu::of_a_test() else { return };
        let mut buffers = toy.buffers();
        buffers.extend([(Buf::K(3), 40 << 20), (Buf::Values(3), 4 << 20)]);
        let mut card = Card::new(gpu, &std::mem::take(&mut toy.kernels), &buffers, toy.m);
        let slices = [Slice { buf: Buf::K(3), at: 32, bytes: (39 << 20) + 4 }, Slice { buf: Buf::Values(3), at: 64, bytes: 3 << 20 }, Slice { buf: Buf::Record, at: 0, bytes: 0 }];
        let bytes: Vec<u8> = (0..slices[0].bytes + slices[1].bytes).map(|i| (i * 2_654_435_761 >> 13) as u8).collect();
        card.write(&slices[..2], &bytes);
        let mut got = vec![1, 2, 3];
        card.read(&slices[..2], &mut got);
        assert!(got == bytes);
        card.read(&[Slice { buf: Buf::K(3), at: 0, bytes: 32 }], &mut got);
        assert_eq!(got, [0; 32], "what is beside them is as it was");
        // Into RAM both see: there when it returns.
        let embed = toy.rows(Buf::Embed, 1);
        card.write(&[embed], &bytes[..embed.bytes as usize]);
        assert!(card.host(embed) == &bytes[..embed.bytes as usize]);
    }

    /// 28 stages a run as the model has, 1,000 runs of one position and 200 of two, on two embeddings in turn, beside a processor
    /// with no thread to spare: a GPU that started from rows not yet there would leave other bits. (Without the read-back of
    /// `part`'s last word, 1 of the 1,000 did.)
    #[test]
    fn a_thousand_runs_beside_a_busy_processor() {
        let toy = Toy::new(Shape::nano().moe, 2, 28);
        let Some((mut card, mut twin)) = both(&toy) else { return };
        let plans = [1, 2].map(|count| toy.plan(count, 0));
        let wanted = [1, 2].map(|count| {
            [7, 8].map(|seed| {
                toy.embed(&mut twin, seed, count);
                twin.run(&plans[count - 1], &mut toy.part()).unwrap();
                toy.held(&mut twin, count)
            })
        });
        let over = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..12 {
                scope.spawn(|| {
                    let mut v = vec![1u64; 1 << 16];
                    while !over.load(Relaxed) {
                        v.iter_mut().for_each(|x| *x = std::hint::black_box(x.wrapping_mul(6_364_136_223_846_793_005) + 1));
                    }
                });
            }
            let (began, mut wrong) = (Instant::now(), vec![]);
            for i in 0..1200 {
                let count = 1 + i / 1000;
                toy.embed(&mut card, 7 + i as u64 % 2, count);
                card.run(&plans[count - 1], &mut toy.part()).unwrap();
                if toy.held(&mut card, count) != wanted[count - 1][i % 2] {
                    wrong.push(i);
                }
            }
            over.store(true, Relaxed);
            println!("1,200 runs of 28 stages in {:.1} s", began.elapsed().as_secs_f64());
            assert!(wrong.is_empty(), "{} runs with other bits, the first {}", wrong.len(), wrong[0]);
        });
    }

    /// The CPU's rows few and the processor idle: the GPU's event then follows the last of them most closely. Without the read-back
    /// of the last word, one run in five of these left other bits.
    #[test]
    fn a_few_rows_from_an_idle_processor() {
        let toy = Toy::new(Shape::nano().moe, 1, 28);
        let Some((mut card, mut twin)) = both(&toy) else { return };
        for e in [&mut card as &mut dyn Exec, &mut twin] {
            (0..28).for_each(|s| toy.place(e, s, |e| e % 16 != 0));
        }
        let plan = toy.plan(1, 0);
        let wanted = [7, 8].map(|seed| {
            toy.embed(&mut twin, seed, 1);
            twin.run(&plan, &mut toy.part()).unwrap();
            toy.held(&mut twin, 1)
        });
        let mut wrong = 0;
        for i in 0..600 {
            toy.embed(&mut card, 7 + i % 2, 1);
            card.run(&plan, &mut toy.part()).unwrap();
            wrong += (toy.held(&mut card, 1) != wanted[i as usize % 2]) as usize;
        }
        assert_eq!(wrong, 0, "runs of 600 with other bits");
    }

    /// `cargo test ... what_a_run_costs -- --ignored --nocapture` on an idle PC: not a check.
    #[test]
    #[ignore = "a measurement"]
    fn what_a_run_costs() {
        let toy = Toy::new(Shape::small(6).moe, 1, 28);
        let Some((mut card, _)) = both(&toy) else { return };
        toy.embed(&mut card, 1, 1);
        let middle = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for kernels in [271, 523] {
            let plan = toy.long(kernels);
            let count = plan.steps.iter().filter(|s| matches!(s, Step::Run { .. })).count();
            card.run(&plan, &mut toy.part()).unwrap(); // makes the bind groups
            let mut times: [Vec<f64>; 4] = Default::default();
            for _ in 0..200 {
                let t = Instant::now();
                let commands = card.recorded(&plan, false, None);
                times[0].push(t.elapsed().as_secs_f64());
                card.events.iter().flatten().for_each(|&e| card.gpu.reset(e));
                card.gpu.reset(card.done);
                card.events.iter().for_each(|pair| card.gpu.set(pair[1])); // the GPU waits for nobody
                let t = Instant::now();
                card.uniforms(&plan);
                times[1].push(t.elapsed().as_secs_f64());
                let t = Instant::now();
                card.gpu.submit(commands);
                times[2].push(t.elapsed().as_secs_f64());
                card.gpu.wait_for_gpu(card.done);
                let t = Instant::now();
                card.run(&plan, &mut toy.part()).unwrap();
                card.ended();
                times[3].push(t.elapsed().as_secs_f64());
            }
            let [record, uniforms, submit, whole] = times.map(|t| 1e6 * middle(t));
            println!("{count} kernels, 28 stages: recorded in {record:.0} us ({:.2} a kernel), uniforms {uniforms:.0}, submitted in {submit:.0}; a whole run {whole:.0}", record / count as f64);
        }
        let big = Slice { buf: Buf::K(0), at: 0, bytes: 1 << 30 };
        let Some(gpu) = Gpu::of_a_test() else { return };
        let mut card = Card::new(gpu, &toy.kernels, &[(big.buf, big.bytes)], toy.m);
        let (bytes, mut got) = (vec![7u8; 1 << 30], vec![]);
        for _ in 0..3 {
            let t = Instant::now();
            card.write(&[big], &bytes);
            card.settle();
            let write = t.elapsed().as_secs_f64();
            let t = Instant::now();
            card.read(&[big], &mut got);
            println!("1 GiB written at {:.1} GB/s, read at {:.1}", 1.0737 / write, 1.0737 / t.elapsed().as_secs_f64());
        }
        let checkpoint: Vec<Slice> = (0..32).map(|b| Slice { buf: Buf::K(0), at: b * (4 << 20), bytes: 989_184 }).collect();
        let t = Instant::now();
        card.read(&checkpoint, &mut got);
        println!("a checkpoint's 32 slices, {:.1} MB, read in {:.2} ms", got.len() as f64 / 1e6, 1e3 * t.elapsed().as_secs_f64());
    }
}
