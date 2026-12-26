//! A written run's commands given to the driver past wgpu's own recording.
//!
//! A written run of the model is some 900 dispatches whose commands are the same for every run of its length
//! (qwen4/encode.rs `Ahead`: what changes from run to run the kernels read from buffers). wgpu checks and tracks every one of
//! them again for every pass: 3 ms of a core a pass here, 4 to 10 on a slower processor, and the GPU waited for them. A `Reel`
//! holds such a run as a list of the driver's own commands, made once; `play` records the list into a command buffer of wgpu's
//! (some 0.2 ms), whose submission still brings wgpu's own writes first and says when the work is done.
//!
//! The list is recorded anew for every run, and no command buffer is given to the GPU twice. Lists recorded once and played
//! again from a secondary command buffer were as fast, but on an RX 7900 GRE under Windows the GPU was reset in each of four
//! chats that had passed 81,920 positions, after 400 to 4,702 runs (results/writing.md, "A pass's commands recorded once and
//! played again").
//!
//! wgpu 24 gives no raw handle of a pipeline, a bind group or a buffer. The engine makes the Vulkan device itself
//! (`Gpu::new`), so `watched` puts functions of its own in place of eight of the device's: each calls the driver's
//! and notes what it was given. So the engine knows which buffers a descriptor set binds, which of its bindings a
//! kernel may write (its SPIR-V says it of the others: NonWritable), and, while a tape runs on a thread (`taped`),
//! the pipeline, layout and set of every dispatch wgpu records there. The kernels are those wgpu made: none is
//! compiled again.
//!
//! wgpu knows nothing of what a reel runs. A reel begins and ends with a barrier over all memory, and within it a
//! kernel or copy waits for those before it only where it reads or writes what one of them wrote, or writes what one
//! read, by buffer and place (`Reeling::orders`; `Act::Sorted` puts some in the order that takes the fewest barriers), and the barrier names the places that were written: at one over all
//! memory AMD's driver also writes the second-level cache back and empties it, some 550 times a run. Every buffer must
//! have been used through wgpu before a reel uses it: one that wgpu has not seen used it would clear at its first use.
//! And what a reel runs on must live as long as the reel: it keeps the bind groups, which keep their buffers; the
//! pipelines are the caller's to keep.

use crate::gpu::Gpu;
use ash::vk;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::sync::{Mutex, OnceLock};

/// Whether written runs go as reels (module documentation); KEYHOLE_RAW_RUNS=0: through wgpu, as before.
pub fn wanted() -> bool {
    std::env::var_os("KEYHOLE_RAW_RUNS").is_none_or(|v| v != "0")
}

/// The driver's functions that `watched` stands before.
#[derive(Clone, Copy)]
struct Driver {
    module: vk::PFN_vkCreateShaderModule,
    pipelines: vk::PFN_vkCreateComputePipelines,
    update: vk::PFN_vkUpdateDescriptorSets,
    pipeline: vk::PFN_vkCmdBindPipeline,
    sets: vk::PFN_vkCmdBindDescriptorSets,
    dispatch: vk::PFN_vkCmdDispatch,
    copy: vk::PFN_vkCmdCopyBuffer,
    fill: vk::PFN_vkCmdFillBuffer,
}

impl Driver {
    /// Where they are, to tell another device's from the first one's.
    fn at(&self) -> [usize; 8] {
        [self.module as usize, self.pipelines as usize, self.update as usize, self.pipeline as usize, self.sets as usize, self.dispatch as usize, self.copy as usize, self.fill as usize]
    }
}

static DRIVER: OnceLock<Driver> = OnceLock::new();

/// A place of a buffer: from a byte on, up to another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub buffer: vk::Buffer,
    pub from: u64,
    pub to: u64,
}

impl Place {
    fn meets(&self, other: &Place) -> bool {
        self.buffer == other.buffer && self.from < other.to && other.from < self.to
    }
}

/// What the device was given since it was made: by module and by pipeline the bindings of group 0 a kernel may write
/// (a bit each), and by descriptor set the places it binds.
#[derive(Default)]
struct Noted {
    modules: HashMap<vk::ShaderModule, u64>,
    kernels: HashMap<vk::Pipeline, u64>,
    sets: HashMap<vk::DescriptorSet, Vec<(u32, Place)>>,
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

fn noted<R>(f: impl FnOnce(&mut Noted) -> R) -> R {
    f(NOTED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Noted::default))
}

/// A dispatch as wgpu recorded it.
#[derive(Clone, Copy, Debug)]
pub struct Ran {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
    groups: [u32; 3],
}

/// A copy between two buffers as wgpu recorded it.
#[derive(Clone, Copy, Debug)]
pub struct Copied {
    from: vk::Buffer,
    to: vk::Buffer,
    region: vk::BufferCopy,
}

/// What a thread's commands were while its tape ran.
#[derive(Default)]
pub struct Tape {
    now: (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet),
    pub ran: Vec<Ran>,
    pub copied: Vec<Copied>,
    pub cleared: Vec<Place>,
}

thread_local! {
    static TAPE: RefCell<Option<Tape>> = const { RefCell::new(None) };
}

fn onto_tape(f: impl FnOnce(&mut Tape)) {
    TAPE.with(|t| {
        if let Some(t) = t.borrow_mut().as_mut() {
            f(t)
        }
    })
}

/// What wgpu records on this thread while `f` runs.
fn taped(f: impl FnOnce()) -> Tape {
    TAPE.with(|t| *t.borrow_mut() = Some(Tape::default()));
    f();
    TAPE.with(|t| t.borrow_mut().take()).expect("the tape that was started")
}

fn driver() -> &'static Driver {
    DRIVER.get().expect("a watched device's functions")
}

unsafe extern "system" fn module(device: vk::Device, info: *const vk::ShaderModuleCreateInfo<'_>, allocator: *const vk::AllocationCallbacks<'_>, made: *mut vk::ShaderModule) -> vk::Result {
    let result = (driver().module)(device, info, allocator, made);
    if result == vk::Result::SUCCESS {
        let words = std::slice::from_raw_parts((*info).p_code, (*info).code_size / 4);
        noted(|n| n.modules.insert(*made, writes(words)));
    }
    result
}

thread_local! {
    static WAVE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The kernels `f` makes on this thread run in subgroups of `threads`, not in the driver's choice of them (0: its choice), on a
/// watched device.
pub fn in_subgroups_of<R>(threads: u32, f: impl FnOnce() -> R) -> R {
    let before = WAVE.with(|w| w.replace(threads));
    let made = f();
    WAVE.with(|w| w.set(before));
    made
}

unsafe extern "system" fn pipelines(device: vk::Device, cache: vk::PipelineCache, count: u32, infos: *const vk::ComputePipelineCreateInfo<'_>, allocator: *const vk::AllocationCallbacks<'_>, made: *mut vk::Pipeline) -> vk::Result {
    let result = match WAVE.with(|w| w.get()) {
        0 => (driver().pipelines)(device, cache, count, infos, allocator, made),
        threads => {
            assert!(count == 1, "wgpu makes a pipeline a call");
            let mut info = *infos;
            let asked = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo { required_subgroup_size: threads, p_next: info.stage.p_next as *mut c_void, ..Default::default() };
            info.stage.p_next = (&raw const asked).cast();
            info.stage.flags &= !vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE;
            (driver().pipelines)(device, cache, 1, &info, allocator, made)
        }
    };
    if result == vk::Result::SUCCESS {
        noted(|n| {
            for i in 0..count as usize {
                let writes = n.modules.get(&(*infos.add(i)).stage.module).copied().unwrap_or(!0);
                n.kernels.insert(*made.add(i), writes);
            }
        });
    }
    result
}

unsafe extern "system" fn update(device: vk::Device, count: u32, list: *const vk::WriteDescriptorSet<'_>, copies: u32, copied: *const vk::CopyDescriptorSet<'_>) {
    (driver().update)(device, count, list, copies, copied);
    if count == 0 {
        return;
    }
    let list = std::slice::from_raw_parts(list, count as usize);
    noted(|n| {
        // wgpu writes a set whole and in one call: what the handle bound before is gone.
        for w in list {
            n.sets.insert(w.dst_set, vec![]);
        }
        for w in list.iter().filter(|w| !w.p_buffer_info.is_null()) {
            for i in 0..w.descriptor_count as usize {
                let b = *w.p_buffer_info.add(i);
                let to = if b.range == vk::WHOLE_SIZE { u64::MAX } else { b.offset + b.range };
                n.sets.get_mut(&w.dst_set).expect("put there above").push((w.dst_binding, Place { buffer: b.buffer, from: b.offset, to }));
            }
        }
    });
}

unsafe extern "system" fn pipeline(commands: vk::CommandBuffer, point: vk::PipelineBindPoint, pipeline: vk::Pipeline) {
    onto_tape(|t| t.now.0 = pipeline);
    (driver().pipeline)(commands, point, pipeline)
}

unsafe extern "system" fn sets(commands: vk::CommandBuffer, point: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, count: u32, list: *const vk::DescriptorSet, offsets: u32, at: *const u32) {
    onto_tape(|t| {
        assert!(first == 0 && count == 1 && offsets == 0, "a kernel's bindings are in group 0");
        (t.now.1, t.now.2) = (layout, *list);
    });
    (driver().sets)(commands, point, layout, first, count, list, offsets, at)
}

unsafe extern "system" fn dispatch(commands: vk::CommandBuffer, x: u32, y: u32, z: u32) {
    onto_tape(|t| t.ran.push(Ran { pipeline: t.now.0, layout: t.now.1, set: t.now.2, groups: [x, y, z] }));
    (driver().dispatch)(commands, x, y, z)
}

unsafe extern "system" fn copy(commands: vk::CommandBuffer, from: vk::Buffer, to: vk::Buffer, count: u32, regions: *const vk::BufferCopy) {
    onto_tape(|t| {
        assert!(count == 1, "a copy of one region");
        t.copied.push(Copied { from, to, region: *regions });
    });
    (driver().copy)(commands, from, to, count, regions)
}

unsafe extern "system" fn fill(commands: vk::CommandBuffer, buffer: vk::Buffer, from: vk::DeviceSize, bytes: vk::DeviceSize, word: u32) {
    onto_tape(|t| {
        assert!(word == 0 && bytes != vk::WHOLE_SIZE, "a buffer cleared, its bytes given");
        t.cleared.push(Place { buffer, from, to: from + bytes });
    });
    (driver().fill)(commands, buffer, from, bytes, word)
}

/// The bindings of group 0 that a kernel's SPIR-V may write, a bit each: its storage buffers but those it names
/// NonWritable. Every bit where the words are not understood.
fn writes(words: &[u32]) -> u64 {
    const NON_WRITABLE: u32 = 24;
    const BINDING: u32 = 33;
    const STORAGE_BUFFER: u32 = 12;
    let (mut binding, mut fixed, mut storage) = (HashMap::new(), vec![], vec![]);
    let mut at = 5; // past the header
    while at < words.len() {
        let (code, count) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        if count == 0 || at + count > words.len() {
            return !0;
        }
        match code {
            71 if words[at + 2] == BINDING => drop(binding.insert(words[at + 1], words[at + 3])), // OpDecorate
            71 if words[at + 2] == NON_WRITABLE => fixed.push(words[at + 1]),
            59 if words[at + 3] == STORAGE_BUFFER => storage.push(words[at + 2]), // OpVariable
            _ => {}
        }
        at += count;
    }
    storage.iter().filter(|v| !fixed.contains(v)).filter_map(|v| binding.get(v)).fold(0, |bits, &b| if b < 64 { bits | 1 << b } else { !0 })
}

/// `raw` with the engine's functions before eight of the driver's (module documentation); `raw` as it is where another
/// device of this process has other functions than the first one's, which then runs no reels.
pub fn watched(instance: &ash::Instance, raw: ash::Device) -> (ash::Device, bool) {
    let f = raw.fp_v1_0();
    let own = Driver { module: f.create_shader_module, pipelines: f.create_compute_pipelines, update: f.update_descriptor_sets, pipeline: f.cmd_bind_pipeline, sets: f.cmd_bind_descriptor_sets, dispatch: f.cmd_dispatch, copy: f.cmd_copy_buffer, fill: f.cmd_fill_buffer };
    if DRIVER.get_or_init(|| own).at() != own.at() {
        return (raw, false);
    }
    let handle = raw.handle();
    let load = |name: &CStr| -> *const c_void {
        match name.to_bytes() {
            b"vkCreateShaderModule" => module as vk::PFN_vkCreateShaderModule as *const c_void,
            b"vkCreateComputePipelines" => pipelines as vk::PFN_vkCreateComputePipelines as *const c_void,
            b"vkUpdateDescriptorSets" => update as vk::PFN_vkUpdateDescriptorSets as *const c_void,
            b"vkCmdBindPipeline" => pipeline as vk::PFN_vkCmdBindPipeline as *const c_void,
            b"vkCmdBindDescriptorSets" => sets as vk::PFN_vkCmdBindDescriptorSets as *const c_void,
            b"vkCmdDispatch" => dispatch as vk::PFN_vkCmdDispatch as *const c_void,
            b"vkCmdFillBuffer" => fill as vk::PFN_vkCmdFillBuffer as *const c_void,
            b"vkCmdCopyBuffer" => copy as vk::PFN_vkCmdCopyBuffer as *const c_void,
            // Safety: the device is the instance's, and the name one of Vulkan's own.
            _ => unsafe { instance.get_device_proc_addr(handle, name.as_ptr()) }.map_or(std::ptr::null(), |f| f as *const c_void),
        }
    };
    // Safety: every function is the device's own, or one above of the same type that calls it.
    (unsafe { ash::Device::load_with(load, handle) }, true)
}

/// A step of a reel, in order.
pub enum Act {
    /// A kernel on its bindings, with its workgroups.
    Run(wgpu::ComputePipeline, wgpu::BindGroup, [u32; 3]),
    /// A kernel on its bindings, with as many workgroups as three words of a buffer say, from a byte on, which a kernel before it wrote.
    Told(wgpu::ComputePipeline, wgpu::BindGroup, wgpu::Buffer, u64),
    /// Bytes from a place of a buffer to a place of another.
    Copy(wgpu::Buffer, u64, wgpu::Buffer, u64, u64),
    /// A buffer's every byte zeroed.
    Clear(wgpu::Buffer),
    /// The next kernel or copy waits for all before it, whatever it reads.
    After,
    /// The next kernels and copies, as many as said, in the order that takes the fewest barriers (`levels`), not in the one given.
    Sorted(usize),
    /// The GPU sets the event once all before is done, what it wrote into the CPU's memory seen there (`Gpu::signal_cpu_written`);
    /// with `true` the one barrier it takes also has what follows wait, which then needs none of its own.
    Signal(vk::Event, bool),
    /// The GPU waits until the CPU sets the event, and then sees what the CPU wrote (`Gpu::wait_for_cpu_kernels`).
    Wait(vk::Event),
    /// The GPU's clock into a place of the pool once all before is done; the pool's places emptied first where given (`Gpu::stamp`).
    Stamp(vk::QueryPool, u32, Option<u32>),
    /// The GPU's clock around the next kernel or copy, into two places of the pool from this one on: when it may begin, behind its
    /// barrier, and once it and all before it are done.
    Timed(vk::QueryPool, u32),
    /// The pool's places into their room in RAM (`Gpu::copy_stamps`): the pool, the places, the room, its event.
    Stamps(vk::QueryPool, u32, vk::Buffer, vk::Event),
}

/// A command of a reel as the driver is given it (`give`).
#[derive(Clone, Copy)]
enum Raw {
    Barrier((vk::PipelineStageFlags, vk::AccessFlags), (vk::PipelineStageFlags, vk::AccessFlags)),
    /// A barrier for these of the reel's places alone (`Reel::places`), what was written since the last one.
    Over((vk::PipelineStageFlags, vk::AccessFlags), (vk::PipelineStageFlags, vk::AccessFlags), usize, usize),
    Pipeline(vk::Pipeline),
    Set(vk::PipelineLayout, vk::DescriptorSet),
    Dispatch([u32; 3]),
    Told(vk::Buffer, u64),
    Copy(vk::Buffer, vk::Buffer, vk::BufferCopy),
    Fill(Place),
    Tell(vk::Event),
    Wait(vk::Event),
    Stamp(vk::QueryPool, u32, Option<u32>),
    Begun(vk::QueryPool, u32),
    Results(vk::QueryPool, u32, vk::Buffer),
}

/// What a kernel, copy or clear of a reel reads and writes, where the words of its workgroups are, what it binds, and its command.
struct Use {
    read: Vec<Place>,
    written: Vec<Place>,
    words: Option<Place>,
    kernel: Option<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet)>,
    raw: Raw,
}

/// The order of `uses` with fewer barriers: each as early as what it depends on lets it run, those that may run at the same time
/// one after another. One depends on those before it that write what it reads or writes, or read what it writes, and comes after
/// all of them in the new order too.
fn levels(uses: &[&Use]) -> Vec<usize> {
    let met = |a: &[Place], b: &[Place]| a.iter().any(|p| b.iter().any(|q| p.meets(q)));
    let depends = |a: &Use, b: &Use| met(&a.written, &b.read) || met(&a.written, &b.written) || met(&a.read, &b.written);
    let mut level = vec![0usize; uses.len()];
    for b in 0..uses.len() {
        level[b] = (0..b).filter(|&a| depends(uses[a], uses[b])).map(|a| level[a] + 1).max().unwrap_or(0);
    }
    let mut order: Vec<usize> = (0..uses.len()).collect();
    order.sort_by_key(|&i| level[i]); // stable: those of a level in their order
    order
}

/// Records a reel's list into a command buffer.
/// Safety: the handles are the device's own and live as long as the reel; the command buffer is being recorded, by this thread alone.
unsafe fn give(raw: &ash::Device, commands: vk::CommandBuffer, list: &[Raw], places: &[Place]) {
    let (none, point) = (vk::DependencyFlags::empty(), vk::PipelineBindPoint::COMPUTE);
    for one in list {
        match *one {
            Raw::Barrier(from, to) => raw.cmd_pipeline_barrier(commands, from.0, to.0, none, &[vk::MemoryBarrier::default().src_access_mask(from.1).dst_access_mask(to.1)], &[], &[]),
            Raw::Over(from, to, a, b) => {
                let size = |p: &Place| if p.to == u64::MAX { vk::WHOLE_SIZE } else { p.to - p.from };
                let one = |p: &Place| vk::BufferMemoryBarrier::default().src_access_mask(from.1).dst_access_mask(to.1).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED).buffer(p.buffer).offset(p.from).size(size(p));
                raw.cmd_pipeline_barrier(commands, from.0, to.0, none, &[], &places[a..b].iter().map(one).collect::<Vec<_>>(), &[]);
            }
            Raw::Pipeline(pipeline) => raw.cmd_bind_pipeline(commands, point, pipeline),
            Raw::Set(layout, set) => raw.cmd_bind_descriptor_sets(commands, point, layout, 0, &[set], &[]),
            Raw::Dispatch([x, y, z]) => raw.cmd_dispatch(commands, x, y, z),
            Raw::Told(buffer, at) => raw.cmd_dispatch_indirect(commands, buffer, at),
            Raw::Copy(from, to, region) => raw.cmd_copy_buffer(commands, from, to, &[region]),
            Raw::Fill(place) => raw.cmd_fill_buffer(commands, place.buffer, place.from, place.to - place.from, 0),
            Raw::Tell(event) => raw.cmd_set_event(commands, event, vk::PipelineStageFlags::BOTTOM_OF_PIPE),
            Raw::Wait(event) => {
                let over = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::HOST_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ);
                raw.cmd_wait_events(commands, &[event], vk::PipelineStageFlags::HOST, KERNELS | COPIES, &[over], &[], &[]);
            }
            Raw::Stamp(pool, place, clear) => {
                if let Some(count) = clear {
                    raw.cmd_reset_query_pool(commands, pool, 0, count);
                }
                raw.cmd_write_timestamp(commands, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, place);
            }
            Raw::Begun(pool, place) => raw.cmd_write_timestamp(commands, vk::PipelineStageFlags::TOP_OF_PIPE, pool, place),
            Raw::Results(pool, count, room) => raw.cmd_copy_query_pool_results(commands, pool, 0, count, room, 0, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT),
        }
    }
}

/// A run's commands, which may be played any number of times (`Gpu::play`).
pub struct Reel {
    list: Vec<Raw>,
    places: Vec<Place>,
    /// Its kernels and copies, and the barriers before them.
    pub counts: [usize; 2],
    _kept: Vec<wgpu::BindGroup>,
    _copied: Vec<wgpu::Buffer>,
}

const KERNELS: vk::PipelineStageFlags = vk::PipelineStageFlags::COMPUTE_SHADER;
const COPIES: vk::PipelineStageFlags = vk::PipelineStageFlags::TRANSFER;

/// A reel as it is recorded: what the kernels and copies since the last barrier read and wrote, and by which stages.
struct Reeling {
    list: Vec<Raw>,
    places: Vec<Place>,
    read: Vec<Place>,
    written: Vec<Place>,
    stages: vk::PipelineStageFlags,
    after: bool, // the next one waits (`Act::After`)
    every: bool, // a barrier before every one, to compare (KEYHOLE_RAW_BARRIERS=every)
    whole: bool, // each barrier over all memory, as before (KEYHOLE_RAW_BARRIERS=all)
    counts: [usize; 2],
}

impl Reeling {
    fn barrier(&mut self, from: (vk::PipelineStageFlags, vk::AccessFlags), to: (vk::PipelineStageFlags, vk::AccessFlags)) {
        self.list.push(Raw::Barrier(from, to));
    }

    /// A barrier for all that comes after it has just been recorded.
    fn since(&mut self) {
        (self.read.clear(), self.written.clear());
        self.stages = vk::PipelineStageFlags::empty();
    }

    /// The next kernel's workgroups are `words` of a buffer: the last barrier for them, behind the kernel that wrote them
    /// (`orders`), is also one for the stage that reads them. It may lie before others, which are not for these words.
    fn told(&mut self, words: &Place) {
        let places = &self.places;
        let for_them = |c: &&mut Raw| match **c {
            Raw::Barrier(..) => true,
            Raw::Over(.., a, b) => places[a..b].iter().any(|p| p.meets(words)),
            _ => false,
        };
        if let Some(Raw::Barrier(_, to) | Raw::Over(_, to, ..)) = self.list.iter_mut().rev().find(for_them) {
            *to = (to.0 | vk::PipelineStageFlags::DRAW_INDIRECT, to.1 | vk::AccessFlags::INDIRECT_COMMAND_READ);
        }
    }

    /// Before a kernel or copy (`stage`) that reads and writes these places: a barrier if it reads or writes what one
    /// since the last barrier wrote, or writes what one read.
    fn orders(&mut self, stage: vk::PipelineStageFlags, read: &[Place], written: &[Place]) {
        let met = |list: &[Place], places: &[Place]| places.iter().any(|p| list.iter().any(|q| p.meets(q)));
        if (self.every || std::mem::take(&mut self.after)) && !self.stages.is_empty() || met(&self.written, read) || met(&self.written, written) || met(&self.read, written) {
            let access = |s: vk::PipelineStageFlags, kernels: vk::AccessFlags, copies: vk::AccessFlags| {
                let a = if s.contains(KERNELS) { kernels } else { vk::AccessFlags::empty() };
                if s.contains(COPIES) { a | copies } else { a }
            };
            let to = KERNELS | COPIES; // what comes after the next one is ordered by this barrier too
            let wrote = access(self.stages, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::TRANSFER_WRITE);
            let sees = access(to, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::UNIFORM_READ, vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
            if self.whole {
                self.barrier((self.stages, wrote), (to, sees));
            } else {
                let at = self.places.len();
                self.places.extend(&self.written);
                self.list.push(Raw::Over((self.stages, wrote), (to, sees), at, self.places.len()));
            }
            self.counts[1] += 1;
            self.since();
        }
        self.read.extend(read);
        self.written.extend(written);
        self.stages |= stage;
        self.counts[0] += 1;
    }
}

impl Gpu {
    /// `acts` as a reel (module documentation). None where this device's functions are not watched.
    pub fn reel(&self, acts: Vec<Act>) -> Option<Reel> {
        if !self.reels {
            return None;
        }
        // wgpu records every kernel and copy once, into an encoder that is dropped: the tape has their handles. A buffer that
        // tells a kernel its workgroups is copied from there, after the other copies, for its own.
        let spare = self.buffer(16, wgpu::BufferUsages::COPY_DST);
        let tape = taped(|| {
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for act in &acts {
                    let (kernel, bind, [x, y, z]) = match act {
                        Act::Run(kernel, bind, groups) => (kernel, bind, *groups),
                        Act::Told(kernel, bind, ..) => (kernel, bind, [1; 3]),
                        _ => continue,
                    };
                    pass.set_pipeline(kernel);
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups(x, y, z);
                }
            }
            for act in &acts {
                match act {
                    Act::Copy(from, at, to, to_at, bytes) => enc.copy_buffer_to_buffer(from, *at, to, *to_at, *bytes),
                    Act::Clear(buffer) => enc.clear_buffer(buffer, 0, None),
                    _ => {}
                }
            }
            for act in &acts {
                if let Act::Told(_, _, words, at) = act {
                    enc.copy_buffer_to_buffer(words, *at, &spare, 0, 12);
                }
            }
            drop(enc.finish()); // records the pass now, on this thread
        });
        let of = |kind: fn(&Act) -> bool| acts.iter().filter(|a| kind(a)).count();
        let copies = of(|a| matches!(a, Act::Copy(..)));
        let given = (of(|a| matches!(a, Act::Run(..) | Act::Told(..))), copies + of(|a| matches!(a, Act::Told(..))), of(|a| matches!(a, Act::Clear(..))));
        assert_eq!((tape.ran.len(), tape.copied.len(), tape.cleared.len()), given, "the tape has every kernel, copy and clear");
        let all = (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_WRITE);
        let sees = (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let way = |name: &str| std::env::var_os("KEYHOLE_RAW_BARRIERS").is_some_and(|v| v == name);
        let (every, whole) = (way("every"), way("all"));
        let mut r = Reeling { list: vec![], places: vec![], read: vec![], written: vec![], stages: vk::PipelineStageFlags::empty(), after: false, every, whole, counts: [0; 2] };
        r.barrier(all, sees);
        // What each kernel, copy and clear reads and writes, and its command.
        let (copied, told) = tape.copied.split_at(copies);
        let (mut ran, mut copied, mut told, mut cleared) = (tape.ran.iter(), copied.iter(), told.iter(), tape.cleared.iter());
        let uses: Vec<Option<Use>> = noted(|n| {
            let mut kernel = |words: Option<&Copied>| {
                let k = ran.next().expect("counted above");
                let writes = n.kernels.get(&k.pipeline).copied().unwrap_or(!0);
                let (written, mut read): (Vec<_>, Vec<_>) = n.sets.get(&k.set).expect("a set the device was given").iter().partition(|(binding, _)| writes >> binding & 1 == 1);
                let words_at = words.map(|c| Place { buffer: c.from, from: c.region.src_offset, to: c.region.src_offset + c.region.size });
                read.extend(words_at.map(|at| (0, at)));
                let place = |all: Vec<(u32, Place)>| all.into_iter().map(|(_, at)| at).collect();
                Use { read: place(read), written: place(written), words: words_at, kernel: Some((k.pipeline, k.layout, k.set)), raw: words.map_or(Raw::Dispatch(k.groups), |c| Raw::Told(c.from, c.region.src_offset)) }
            };
            let of = |act: &Act| match act {
                Act::Run(..) => Some(kernel(None)),
                Act::Told(..) => Some(kernel(told.next())),
                Act::Copy(..) => {
                    let c = copied.next().expect("counted above");
                    let place = |buffer: vk::Buffer, from: u64| vec![Place { buffer, from, to: from + c.region.size }];
                    Some(Use { read: place(c.from, c.region.src_offset), written: place(c.to, c.region.dst_offset), words: None, kernel: None, raw: Raw::Copy(c.from, c.to, c.region) })
                }
                Act::Clear(..) => {
                    let c = *cleared.next().expect("counted above");
                    Some(Use { read: vec![], written: vec![c], words: None, kernel: None, raw: Raw::Fill(c) })
                }
                _ => None,
            };
            acts.iter().map(of).collect()
        });
        let mut order: Vec<usize> = (0..acts.len()).collect();
        for (i, act) in acts.iter().enumerate() {
            if let Act::Sorted(count) = act {
                let these: Vec<&Use> = uses[i + 1..][..*count].iter().map(|u| u.as_ref().expect("kernels, copies and clears alone are sorted")).collect();
                levels(&these).into_iter().enumerate().for_each(|(to, from)| order[i + 1 + to] = i + 1 + from);
            }
        }
        let mut now = (vk::Pipeline::null(), vk::PipelineLayout::null(), vk::DescriptorSet::null());
        let host = vk::PipelineStageFlags::HOST;
        let mut timed = None;
        for i in order {
            if let Some(u) = &uses[i] {
                r.orders(if u.kernel.is_some() { KERNELS } else { COPIES }, &u.read, &u.written);
                if let Some(at) = &u.words {
                    r.told(at);
                }
                if let Some(kernel) = u.kernel {
                    if now.0 != kernel.0 {
                        r.list.push(Raw::Pipeline(kernel.0));
                    }
                    if (now.1, now.2) != (kernel.1, kernel.2) {
                        r.list.push(Raw::Set(kernel.1, kernel.2));
                    }
                    now = kernel;
                }
                r.list.extend(timed.map(|(pool, place)| Raw::Begun(pool, place)));
                r.list.push(u.raw);
                r.list.extend(timed.take().map(|(pool, place)| Raw::Stamp(pool, place + 1, None)));
                continue;
            }
            match &acts[i] {
                Act::After => r.after = true,
                Act::Signal(event, all) => {
                    let wrote = (KERNELS | COPIES, vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE);
                    if *all {
                        let sees = vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::UNIFORM_READ | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
                        r.barrier(wrote, (host | KERNELS | COPIES, sees));
                        r.since();
                    } else {
                        r.barrier(wrote, (host, vk::AccessFlags::HOST_READ));
                    }
                    r.list.push(Raw::Tell(*event));
                }
                Act::Wait(event) => r.list.push(Raw::Wait(*event)),
                Act::Stamp(pool, place, clear) => r.list.push(Raw::Stamp(*pool, *place, *clear)),
                Act::Timed(pool, place) => timed = Some((*pool, *place)),
                Act::Stamps(pool, count, room, event) => {
                    r.list.push(Raw::Results(*pool, *count, *room));
                    r.barrier((COPIES, vk::AccessFlags::TRANSFER_WRITE), (host, vk::AccessFlags::HOST_READ));
                    r.list.push(Raw::Tell(*event));
                }
                Act::Sorted(_) | Act::Run(..) | Act::Told(..) | Act::Copy(..) | Act::Clear(..) => {}
            }
        }
        r.barrier(all, sees);
        let (counts, list, places) = (r.counts, r.list, r.places);
        let (mut kept, mut held) = (vec![], vec![]);
        for act in acts {
            match act {
                Act::Run(_, bind, _) => kept.push(bind),
                Act::Told(_, bind, words, _) => (kept.push(bind), held.push(words)).1,
                Act::Copy(from, _, to, _, _) => held.extend([from, to]),
                Act::Clear(buffer) => held.push(buffer),
                _ => {}
            }
        }
        Some(Reel { list, places, counts, _kept: kept, _copied: held })
    }

    /// At this point of `encoder` the GPU runs `reel`, its commands recorded here anew.
    pub fn play(&self, encoder: &mut wgpu::CommandEncoder, reel: &Reel) {
        // Safety: the reel keeps what its commands name, and the encoder is this thread's.
        self.record(encoder, |raw, commands| unsafe { give(raw, commands, &reel.list, &reel.places) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ADD: &str = "@group(0) @binding(0) var<storage, read> a: array<f32>;\n@group(0) @binding(1) var<storage, read_write> b: array<f32>;\noverride BY: f32;\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {\n    b[id.x] = a[id.x] + BY;\n}\n";

    /// A reel of kernels and a copy, played three times, each time on what the CPU wrote before it: the numbers of
    /// wgpu's own commands, with a barrier only where one kernel uses what another wrote.
    #[test]
    fn a_reel_plays_again_on_new_numbers() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        if !gpu.reels {
            eprintln!("not run: this device is not watched (KEYHOLE_RAW_RUNS=0, or another device of this process was the first)");
            return;
        }
        let buffers: Vec<wgpu::Buffer> = (0..5).map(|_| gpu.weights(crate::gpu::bytes(&vec![0f32; 256]))).collect();
        let kernel = |by: f64| gpu.kernel(ADD, &[("BY", by)]);
        let run = |by: f64, from: usize, to: usize| {
            let k = kernel(by);
            let bind = gpu.bind(&k, &[&buffers[from], &buffers[to]]);
            (k, bind)
        };
        // 0 to 1 and 0 to 2 need nothing of each other; 1 to 3 waits for the first; the copy of 2 does not wait again.
        let runs = [run(1.0, 0, 1), run(2.0, 0, 2), run(4.0, 1, 3)];
        let mut acts: Vec<Act> = runs.iter().map(|(k, b)| Act::Run(k.clone(), b.clone(), [4, 1, 1])).collect();
        acts.push(Act::Copy(buffers[2].clone(), 0, buffers[4].clone(), 0, 1024));
        let reel = gpu.reel(acts).expect("a watched device's reel");
        assert_eq!(reel.counts, [4, 1], "three kernels and a copy, and one barrier");
        for given in [10f32, 20.0, 30.0] {
            gpu.queue.write_buffer(&buffers[0], 0, crate::gpu::bytes(&vec![given; 256]));
            for (at, want) in [(3, given + 5.0), (4, given + 2.0)] {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                gpu.play(&mut enc, &reel);
                let mut got = vec![0f32; 256];
                gpu.finish(enc, &buffers[at], &gpu.staging(1024), &mut got);
                assert!(got.iter().all(|&v| v == want), "{given} into {at}: {:?} for {want}", &got[..4]);
            }
        }
        gpu.wait();
    }

    /// A kernel that a buffer tells its workgroups takes as many as the kernel before it wrote there, behind one barrier.
    #[test]
    fn a_kernel_is_told_its_workgroups() {
        use wgpu::BufferUsages as Is;
        const TELL: &str = "@group(0) @binding(0) var<storage, read_write> grid: array<u32>;\n@compute @workgroup_size(1)\nfn main() {\n    grid[1] = 2u;\n    grid[2] = 1u;\n    grid[3] = 1u;\n}\n";
        let Some(gpu) = Gpu::of_a_test() else { return };
        if !gpu.reels {
            eprintln!("not run: this device is not watched (KEYHOLE_RAW_RUNS=0, or another device of this process was the first)");
            return;
        }
        let words = gpu.buffer(16, Is::STORAGE | Is::INDIRECT | Is::COPY_SRC | Is::COPY_DST);
        let [from, to] = [5f32, 0.0].map(|v| gpu.weights(crate::gpu::bytes(&vec![v; 256])));
        let (tell, add) = (gpu.kernel(TELL, &[]), gpu.kernel(ADD, &[("BY", 1.0)]));
        let acts = vec![Act::Run(tell.clone(), gpu.bind(&tell, &[&words]), [1, 1, 1]), Act::Told(add.clone(), gpu.bind(&add, &[&from, &to]), words, 4)];
        let reel = gpu.reel(acts).expect("a watched device's reel");
        assert_eq!(reel.counts, [2, 1]);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        gpu.play(&mut enc, &reel);
        let mut got = vec![0f32; 256];
        gpu.finish(enc, &to, &gpu.staging(1024), &mut got);
        assert!(got[..128].iter().all(|&v| v == 6.0) && got[128..].iter().all(|&v| v == 0.0), "two workgroups of 64: {:?}", &got[120..136]);
        gpu.wait();
    }

    /// Kernels sorted: two chains of two from one buffer take one barrier for two, and write what they do in the order given;
    /// told no workgroups, a kernel leaves its buffer as it was.
    #[test]
    fn sorted_kernels_take_fewer_barriers() {
        use wgpu::BufferUsages as Is;
        let Some(gpu) = Gpu::of_a_test() else { return };
        if !gpu.reels {
            eprintln!("not run: this device is not watched (KEYHOLE_RAW_RUNS=0, or another device of this process was the first)");
            return;
        }
        let buffers: Vec<wgpu::Buffer> = (0..5).map(|i| gpu.weights(crate::gpu::bytes(&vec![i as f32 * 100.0; 256]))).collect();
        let words = gpu.buffer(48, Is::STORAGE | Is::INDIRECT | Is::COPY_SRC | Is::COPY_DST);
        gpu.load(&words, 0, &[4u32, 1, 1, 4, 1, 1, 4, 1, 1, 0, 1, 1].iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>());
        let kernel = gpu.kernel(ADD, &[("BY", 1.0)]);
        // 0 to 1 to 2, and 0 to 3 to 4, whose last is told no workgroups.
        let acts = |sorted: bool| {
            let told = [(0, 1), (1, 2), (0, 3), (3, 4)].iter().enumerate().map(|(i, &(from, to))| Act::Told(kernel.clone(), gpu.bind(&kernel, &[&buffers[from], &buffers[to]]), words.clone(), 12 * i as u64));
            sorted.then_some(Act::Sorted(4)).into_iter().chain(told).collect::<Vec<Act>>()
        };
        for (sorted, barriers) in [(false, 2), (true, 1)] {
            let reel = gpu.reel(acts(sorted)).expect("a watched device's reel");
            assert_eq!(reel.counts, [4, barriers]);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            gpu.play(&mut enc, &reel);
            gpu.submit([enc.finish()]);
            for (at, want) in [(1, 1.0f32), (2, 2.0), (3, 1.0), (4, 400.0)] {
                let mut got = vec![0f32; 256];
                gpu.finish(gpu.device.create_command_encoder(&Default::default()), &buffers[at], &gpu.staging(1024), &mut got);
                assert!(got.iter().all(|&v| v == want), "sorted {sorted}, buffer {at}: {:?} for {want}", &got[..4]);
            }
        }
        gpu.wait();
    }

    /// A kernel's written bindings, from the words naga writes of it: the read one is not among them.
    #[test]
    fn a_kernels_words_say_what_it_writes() {
        let module = naga::front::wgsl::parse_str(&ADD.replace("override BY: f32;", "const BY = 1.0;")).unwrap();
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
        let words = naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None).unwrap();
        assert_eq!(writes(&words), 0b10);
        assert_eq!(writes(&[0; 9]), !0, "words not understood: every binding");
    }
}
