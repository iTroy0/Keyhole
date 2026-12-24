//! The GPU computing a share of a layer's experts in RAM, reading their weights over the card's
//! link, while the CPU computes the rest from the store's RAM (results/writing.md, "RAM
//! that the GPU can read by itself").
//!
//!   kbench ramgpu MODEL [GB] [RUNS] [direct|gather] [PARTS]   PARTS: which of the parts below, as digits (1234)
//!
//! 1. The kernels of the VRAM experts (qwen4_kernels::experts_in and experts_out, dispatched as
//!    qwen4.rs dispatches them) on random weights in the split layout, held in RAM that a kernel
//!    binds (`Gpu::host_storage`, uncached and cached) and in VRAM; and the same with the picked
//!    experts first copied into VRAM by a kernel that follows a table (GATHER). For 1 to 8
//!    positions, each position its own experts or all of them the same ones: us a run on the
//!    GPU's clock, us a distinct expert, GB/s of distinct experts' bytes.
//! 2. What the CPU's threads read of each kind of memory: what the store's RAM would give the
//!    CPU's kernel if it were memory the GPU binds.
//! 3. Both at once, as a layer would run them: the GPU, behind an event that stands for the
//!    layer's picks, computes the position's experts in VRAM and then M of its experts in RAM
//!    from cached host memory (`direct`: read by the experts' kernels; `gather`: copied into VRAM
//!    first; `beside`: copied beside the VRAM experts' first kernel); the CPU, from the same moment, computes
//!    the other N with the engine's own cpu::experts_many on the model's experts in the store's
//!    RAM. A step (1 position, 6 experts in VRAM, 3 to 5 in RAM) and a pass of four positions
//!    (7 a position in VRAM, 13 distinct in RAM, each picked by one position). With "B", the
//!    GPU's share waits for a second event the CPU sets once it has the picks (the CPU choosing
//!    the share), where without it the share's table is there with the picks (the GPU's router
//!    choosing it).
//! 4. The bits: four of the model's experts on the GPU's kernels and on the CPU's path, the
//!    activations and outputs compared word for word; the GPU's exp and silu against Rust's; a
//!    layer's sum all on the CPU against the CPU's three and the GPU's one.
//! 5. The gather by its workgroups an expert (`gather16`, `beside16`: 16 of them, each copying
//!    every 16th piece; otherwise a piece each), alone and beside the VRAM experts' first kernel.
//! 6. Part 3's layers with no share and with their best shares, in turn three times.

use crate::cpu::{floats, median, team};
use crate::model::{filled, Fill, Rng};
use crate::step::encoder;
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::kernels::{self, NL_ROWS};
use keyhole_engine::mxfp4::Format;
use keyhole_engine::qwen4_kernels as k;
use keyhole_engine::store::Store;
use keyhole_engine::{cpu, gpu::wrote_host};
use std::time::Instant;
use wgpu::{BindGroup, Buffer, BufferUsages, CommandEncoder, ComputePipeline};

const D: usize = 2560;
const FF: usize = 640;
const EXPERT_BYTES: usize = 3 * FF * D / 32 * 18; // 2,764,800
const EXPERT_VEC4: usize = EXPERT_BYTES / 16;
const GATHER_GROUPS: usize = EXPERT_VEC4.div_ceil(1024);
const MOST: usize = 64; // experts a run computes at most
const VRAM_SLOTS: usize = 128;
const ROUTED: u64 = 112; // bytes of a position's `Routed`

/// Copies the experts `picks` of `src` one after another into `dst`, in pieces of 1,024 vec4s
/// (16 KB), four loads in flight a thread: GROUPS workgroups an expert, each taking every
/// GROUPS-th piece (GATHER_GROUPS: a piece each). Dispatch (GROUPS, experts).
const GATHER: &str = r#"
override EXPERT: u32; // vec4s of an expert
override GROUPS: u32;

@group(0) @binding(0) var<storage, read> picks: array<u32>;
@group(0) @binding(1) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = picks[group.y] * EXPERT;
    let d = group.y * EXPERT;
    let last = EXPERT - 1u;
    for (var piece = group.x; piece * 1024u < EXPERT; piece += GROUPS) {
        let first = piece * 1024u + lane;
        let at = vec4<u32>(first, first + 256u, first + 512u, first + 768u);
        let a = src[s + min(at.x, last)];
        let b = src[s + min(at.y, last)];
        let c = src[s + min(at.z, last)];
        let f = src[s + min(at.w, last)];
        if (at.x < EXPERT) { dst[d + at.x] = a; }
        if (at.y < EXPERT) { dst[d + at.y] = b; }
        if (at.z < EXPERT) { dst[d + at.z] = c; }
        if (at.w < EXPERT) { dst[d + at.w] = f; }
    }
}
"#;

/// y = exp(x), and with SILU = 1 y = x / (1 + exp(-x)) as the experts' kernels write it.
const EXP: &str = r#"
override SILU: u32;

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let g = x[id.x];
    if (SILU == 1u) {
        y[id.x] = g / (1.0 + exp(-g));
    } else {
        y[id.x] = exp(g);
    }
}
"#;

struct Bench {
    gpu: Gpu,
    gate_up: ComputePipeline,
    down: ComputePipeline,
    gather: ComputePipeline,
    gather_groups: usize, // the gather's workgroups an expert
    pool: ash::vk::QueryPool,
    events: [ash::vk::Event; 3], // part 3's: the picks, the CPU's second event, the GPU done
    tables: (Buffer, *mut u8),   // part 3's tables in RAM: the VRAM experts' and the share's Routed, the share's picks
}

/// A run's buffers: each position's `Routed`, the experts to gather, their room in VRAM, and
/// the kernels' input, activations and sums.
struct Set {
    routeds: Buffer,
    picks: Buffer,
    scratch: Buffer,
    x: Buffer,
    act: Buffer,
    mix: Buffer,
}

impl Set {
    fn new(gpu: &Gpu, scratch: usize) -> Set {
        let table = BufferUsages::STORAGE | BufferUsages::COPY_DST;
        Set {
            routeds: gpu.buffer(8 * ROUTED, table),
            picks: gpu.buffer(MOST as u64 * 4, table),
            scratch: gpu.storage((scratch * EXPERT_BYTES) as u64),
            x: gpu.weights(bytes(&floats(8 * D, 3))),
            act: gpu.storage((8 * 12 * FF * 4) as u64),
            mix: gpu.storage((8 * D * 4) as u64),
        }
    }
}

/// The bind groups of the experts' kernels on weights `w`, or on `w` gathered into the set's scratch.
struct Binds {
    gather: Option<BindGroup>,
    gate_up: BindGroup,
    down: BindGroup,
}

fn binds(b: &Bench, s: &Set, w: &Buffer, gather: bool) -> Binds {
    let on = if gather { &s.scratch } else { w };
    Binds {
        gather: gather.then(|| b.gpu.bind(&b.gather, &[&s.picks, w, &s.scratch])),
        gate_up: b.gpu.bind(&b.gate_up, &[&s.routeds, on, &s.x, &s.act]),
        down: b.gpu.bind(&b.down, &[&s.routeds, on, &s.act, &s.mix]),
    }
}

/// Which experts a run computes: the distinct ones (slots of the weights' buffer), and for each
/// position the indices among them of its own, with their weights.
struct Pick {
    distinct: Vec<u32>,
    of: Vec<Vec<(usize, f32)>>,
}

impl Pick {
    /// Each position's `Routed`: slots of the weights' buffer, or with `gather` of the scratch.
    fn routeds(&self, gather: bool) -> Vec<u8> {
        self.of
            .iter()
            .flat_map(|mine| {
                let slots: Vec<u32> = mine.iter().map(|&(i, _)| if gather { i as u32 } else { self.distinct[i] }).collect();
                kernels::routed(&slots, &mine.iter().map(|m| m.1).collect::<Vec<_>>())
            })
            .collect()
    }

    fn most(&self) -> usize {
        self.of.iter().map(Vec::len).max().unwrap_or(0)
    }
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The experts' commands of a run of `count` positions: gathered first if `binds` gather.
fn encode(b: &Bench, enc: &mut CommandEncoder, binds: &Binds, count: usize, distinct: usize, most: usize) {
    let mut pass = enc.begin_compute_pass(&Default::default());
    if let Some(g) = &binds.gather {
        pass.set_pipeline(&b.gather);
        pass.set_bind_group(0, g, &[]);
        pass.dispatch_workgroups(b.gather_groups as u32, distinct as u32, 1);
    }
    pass.set_pipeline(&b.gate_up);
    pass.set_bind_group(0, &binds.gate_up, &[]);
    pass.dispatch_workgroups((FF / NL_ROWS) as u32, most as u32, count as u32);
    pass.set_pipeline(&b.down);
    pass.set_bind_group(0, &binds.down, &[]);
    pass.dispatch_workgroups((D / NL_ROWS) as u32, count as u32, 1);
}

/// RAM that a kernel binds, filled with random words whose 16-bit halves are all fp16 of 2^-7 to
/// 2^-6 (the scales; their low bytes are the codes), by 8 threads: its buffer and its experts.
fn host_experts(gpu: &Gpu, bytes: usize, cached: bool) -> (Buffer, usize, usize) {
    let slots = bytes / EXPERT_BYTES;
    let len = slots * EXPERT_BYTES;
    let (buffer, at) = gpu.host_storage(len as u64, cached);
    let at = at as usize;
    let words = len / 4;
    team(8, None, &|t| {
        let mut r = Rng::new(500 + t as u64 + 10 * cached as u64);
        let (from, to) = (words * t / 8, words * (t + 1) / 8);
        // Safety: the host buffer's `len` bytes, mapped for the program's life; each thread its own words.
        let mine = unsafe { std::slice::from_raw_parts_mut((at as *mut u32).add(from), to - from) };
        for w in mine {
            *w = 0x2000_2000 | (r.next() as u32 & 0x03ff_03ff);
        }
        wrote_host();
    });
    (buffer, at, slots)
}

/// Each of `runs` runs of the experts that `pick` names, on the GPU's clock in seconds.
fn time_runs(b: &Bench, s: &Set, binds: &Binds, count: usize, runs: usize, gather: bool, pick: &mut dyn FnMut() -> Pick) -> Vec<f64> {
    let gpu = &b.gpu;
    (0..runs)
        .map(|_| {
            let p = pick();
            gpu.queue.write_buffer(&s.routeds, 0, &p.routeds(gather));
            gpu.queue.write_buffer(&s.picks, 0, &u32_bytes(&p.distinct));
            let mut enc = encoder(gpu);
            gpu.stamp(&mut enc, b.pool, 0, Some(4));
            encode(b, &mut enc, binds, count, p.distinct.len(), p.most());
            gpu.stamp(&mut enc, b.pool, 1, None);
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(b.pool, 2);
            (at[1] - at[0]) as f64 / 1e9
        })
        .collect()
}

/// `count` positions of `per` experts each: their own (`own`), or all the same ones; fresh
/// slots of `slots` every run.
fn picker(slots: usize, count: usize, per: usize, own: bool, seed: u64) -> impl FnMut() -> Pick {
    let mut at = (seed as usize * 7919) % slots;
    move || {
        let distinct_count = if own { count * per } else { per };
        let distinct: Vec<u32> = (0..distinct_count).map(|i| ((at + i) % slots) as u32).collect();
        at = (at + distinct_count) % slots;
        let of = (0..count).map(|t| (0..per).map(|j| (if own { t * per + j } else { j }, 0.1)).collect()).collect();
        Pick { distinct, of }
    }
}

/// Part 1: the experts' kernels on each kind of memory.
fn kernels_alone(b: &Bench, s: &Set, memories: &[(&str, &Buffer, usize)], runs: usize) {
    println!("\n1. the VRAM experts' kernels (experts_in, experts_out) on weights in each kind of memory, alone: the median of {runs} runs on the GPU's clock, fresh experts every run");
    println!("   us a run, us a distinct expert, GB/s of the distinct experts' bytes; own: each position its own experts, same: all positions the same ones");
    for &(name, w, slots) in memories {
        for gather in [false, true] {
            if gather && name.starts_with("VRAM") {
                continue;
            }
            let bind = binds(b, s, w, gather);
            println!("   {name}{}", if gather { ", gathered into VRAM first" } else { "" });
            println!("   {:>9} {:>11} | {:>9} {:>9} {:>7} | {:>9} {:>9} {:>7}", "positions", "experts a p", "own: us", "/expert", "GB/s", "same: us", "/expert", "GB/s");
            for count in [1, 2, 4, 8] {
                for per in [1, 2, 3, 4, 8] {
                    let mut line = format!("   {count:>9} {per:>11} |");
                    for own in [true, false] {
                        let distinct = if own { count * per } else { per };
                        let t = median(&time_runs(b, s, &bind, count, runs, gather, &mut picker(slots, count, per, own, (count * 10 + per) as u64)));
                        line += &format!(" {:>9.1} {:>9.1} {:>7.1} |", t * 1e6, t * 1e6 / distinct as f64, (distinct * EXPERT_BYTES) as f64 / t / 1e9);
                    }
                    println!("{line}");
                }
            }
        }
    }
}

/// Part 2: GB/s that 12 threads read of `len` bytes at `at`, each taking the next 1 MB as it
/// finishes one: best and median of 3.
fn cpu_reads(at: usize, len: usize) -> (f64, f64) {
    let chunk = 1 << 20;
    let mut secs: Vec<f64> = (0..3)
        .map(|_| {
            let next = std::sync::atomic::AtomicUsize::new(0);
            team(12, None, &|_| {
                let mut total = 0u64;
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i * chunk >= len {
                        break;
                    }
                    // Safety: inside the `len` bytes at `at`; avx512f is this PC's (kbench ram).
                    total = total.wrapping_add(unsafe { crate::cpu::sum((at + i * chunk) as *const u8, chunk.min(len - i * chunk), 0) });
                }
                std::hint::black_box(total);
            })
        })
        .collect();
    secs.sort_by(f64::total_cmp);
    (len as f64 / secs[0] / 1e9, len as f64 / secs[1] / 1e9)
}

/// One layer's RAM experts in part 3.
struct Layer {
    count: usize,
    vram: usize, // a position's experts in VRAM
    ram: usize,  // the layer's distinct experts in RAM, expert i picked by position i % count
    gpu: usize,  // of those, the GPU's: the last ones
    late: bool,  // "B": the GPU's share waits for the CPU's second event
    beside: bool, // the share gathered beside the VRAM experts' first kernel, not after them
}

/// Part 3: a layer's experts, the GPU's share and the CPU's at once, `runs` times; the medians
/// in us from the event: the CPU's call, the GPU's experts in VRAM and its share (its clock),
/// the GPU done as the CPU sees it, the later of the CPU and the GPU (the layer's RAM part).
fn at_once(b: &Bench, store: &Store, ids: &[u32], vram: (&Set, &Binds, usize), host: (&Set, &Binds, usize, bool), layer: &Layer, runs: usize, r: &mut Rng) -> [f64; 6] {
    let gpu = &b.gpu;
    let (vset, vbind, vslots) = vram;
    let (hset, hbind, hslots, gather) = host;
    let (go, split, done) = (b.events[0], b.events[1], b.events[2]);
    let x = floats(layer.count * D, 4);
    let mut many = cpu::Many::default();
    let (mut vat, mut hat) = (0usize, 0usize);
    let mut rows: Vec<[f64; 6]> = vec![];
    for run in 0..runs + 20 {
        // The layer's experts in RAM: distinct, each picked by one position.
        let mut chosen: Vec<u32> = vec![];
        while chosen.len() < layer.ram {
            let id = ids[(r.next() % ids.len() as u64) as usize];
            if !chosen.contains(&id) {
                chosen.push(id);
            }
        }
        let ncpu = layer.ram - layer.gpu;
        let jobs: Vec<(u32, Vec<usize>)> = chosen[..ncpu].iter().enumerate().map(|(i, &id)| (id, vec![i % layer.count])).collect();
        // The GPU's: each position's experts in VRAM, and its share of those in RAM.
        // Each position's experts in VRAM, and two more for the first: the shared expert's 5.2 MB of
        // Q8_0, which the layer reads once whatever its positions, stood in for by 5.5 MB of experts.
        let vcount = layer.count * layer.vram + 2;
        let vpick = Pick {
            distinct: (0..vcount).map(|i| ((vat + i) % vslots) as u32).collect(),
            of: (0..layer.count).map(|t| (0..layer.vram).map(|j| (t * layer.vram + j, 0.1)).chain((t == 0).then_some(0..2).into_iter().flatten().map(|j| (vcount - 2 + j, 0.1))).collect()).collect(),
        };
        vat += vcount;
        let hdistinct: Vec<u32> = (0..layer.gpu).map(|i| ((hat + i) % hslots) as u32).collect();
        hat += layer.gpu;
        let hof: Vec<Vec<(usize, f32)>> = (0..layer.count).map(|t| (0..layer.gpu).filter(|i| (ncpu + i) % layer.count == t).map(|i| (i, 0.1)).collect()).collect();
        let hpick = Pick { distinct: hdistinct, of: hof };
        // The tables, in RAM, copied in behind the event that stands for the picks (or the second).
        let tables: Vec<u8> = [vpick.routeds(false), vec![0; (8 * ROUTED) as usize - layer.count * ROUTED as usize], hpick.routeds(gather), vec![0; (8 * ROUTED) as usize - layer.count * ROUTED as usize], u32_bytes(&hpick.distinct)].concat();
        // Safety: the tables' host buffer, mapped for the program's life; the GPU reads it only behind the events below.
        unsafe { std::ptr::copy_nonoverlapping(tables.as_ptr(), b.tables.1, tables.len()) };
        wrote_host();
        for e in [go, split, done] {
            gpu.reset(e);
        }
        let routed = layer.count as u64 * ROUTED;
        let mut enc = encoder(gpu);
        if layer.beside {
            // wgpu orders a kernel's write of a buffer that a kernel read last behind every kernel
            // before it; a buffer a copy wrote last waits for no kernel.
            enc.clear_buffer(&hset.scratch, 0, Some(256));
            enc.clear_buffer(&vset.act, 0, Some(256));
        }
        gpu.wait_for_cpu(&mut enc, go);
        enc.copy_buffer_to_buffer(&b.tables.0, 0, &vset.routeds, 0, routed);
        let copy_host = |enc: &mut CommandEncoder| {
            enc.copy_buffer_to_buffer(&b.tables.0, 8 * ROUTED, &hset.routeds, 0, routed);
            if layer.gpu > 0 {
                enc.copy_buffer_to_buffer(&b.tables.0, 16 * ROUTED, &hset.picks, 0, layer.gpu as u64 * 4);
            }
        };
        if !layer.late {
            copy_host(&mut enc);
        }
        gpu.stamp(&mut enc, b.pool, 0, Some(4));
        if layer.beside && layer.gpu > 0 {
            // The VRAM experts' first kernel and the share's gather side by side, then the rest in
            // turn: no buffer of the one is the other's, and both rooms come out of the copies
            // above, so nothing orders the two. The GPU's clock only at the start and the end.
            gpu.stamp(&mut enc, b.pool, 1, None);
            gpu.stamp(&mut enc, b.pool, 2, None);
            let gather = hbind.gather.as_ref().expect("beside: the share gathered");
            let groups = |pass: &mut wgpu::ComputePass, kernel: &ComputePipeline, bind: &BindGroup, grid: [usize; 3]| {
                pass.set_pipeline(kernel);
                pass.set_bind_group(0, bind, &[]);
                pass.dispatch_workgroups(grid[0] as u32, grid[1] as u32, grid[2] as u32);
            };
            let count = layer.count;
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                groups(&mut pass, &b.gate_up, &vbind.gate_up, [FF / NL_ROWS, vpick.most(), count]);
                if !layer.late {
                    groups(&mut pass, &b.gather, gather, [b.gather_groups, layer.gpu, 1]);
                }
            }
            if layer.late {
                gpu.wait_for_cpu(&mut enc, split);
                copy_host(&mut enc);
                groups(&mut enc.begin_compute_pass(&Default::default()), &b.gather, gather, [b.gather_groups, layer.gpu, 1]);
            }
            let mut pass = enc.begin_compute_pass(&Default::default());
            groups(&mut pass, &b.down, &vbind.down, [D / NL_ROWS, count, 1]);
            groups(&mut pass, &b.gate_up, &hbind.gate_up, [FF / NL_ROWS, hpick.most(), count]);
            groups(&mut pass, &b.down, &hbind.down, [D / NL_ROWS, count, 1]);
        } else {
            encode(b, &mut enc, vbind, layer.count, vpick.distinct.len(), vpick.most());
            gpu.stamp(&mut enc, b.pool, 1, None);
            if layer.late {
                gpu.wait_for_cpu(&mut enc, split);
                copy_host(&mut enc);
            }
            gpu.stamp(&mut enc, b.pool, 2, None);
            if layer.gpu > 0 {
                encode(b, &mut enc, hbind, layer.count, layer.gpu, hpick.most());
            }
        }
        gpu.stamp(&mut enc, b.pool, 3, None);
        gpu.signal_cpu(&mut enc, done);
        gpu.queue.submit([enc.finish()]);
        // The GPU's part of the layer up to its picks, and the hand-off, as the engine's 250 us.
        let gap = Instant::now();
        while gap.elapsed().as_secs_f64() < 250e-6 {
            std::hint::spin_loop();
        }
        let t0 = Instant::now();
        gpu.set(go);
        if layer.late {
            gpu.set(split);
        }
        if !jobs.is_empty() {
            cpu::experts_many(store, &jobs, &x, &mut many);
        }
        let cpu_done = t0.elapsed().as_secs_f64();
        gpu.wait_for_gpu(done);
        let gpu_done = t0.elapsed().as_secs_f64();
        gpu.wait();
        let at = gpu.stamped(b.pool, 4);
        let us = |a: usize, z: usize| (at[z] - at[a]) as f64 / 1e3;
        if run >= 20 {
            rows.push([cpu_done * 1e6, us(0, 1), us(1, 2), us(2, 3), gpu_done * 1e6, cpu_done.max(gpu_done) * 1e6]);
        }
    }
    std::hint::black_box(&many.out);
    std::array::from_fn(|i| median(&rows.iter().map(|row| row[i]).collect::<Vec<_>>()))
}

/// Part 4: the bits of four of the model's experts, GPU against CPU.
fn bits(b: &Bench, store: &Store, ids: &[u32]) {
    let gpu = &b.gpu;
    println!("\n4. the bits: four of the model's experts, one position, on the GPU's kernels (from VRAM and from cached RAM) and on the CPU's path (cpu::experts_many)");
    let four = &ids[..4];
    let mut packed = vec![];
    for &id in four {
        for part in 0..3 {
            let m = store.matrix(id, part);
            let mut split = vec![0; m.len()];
            kernels::split(m, &mut split, Format::Iq4nl.head(), Format::Iq4nl.body());
            packed.extend(split);
        }
    }
    let in_vram = gpu.weights(&packed);
    let (in_ram, at) = gpu.host_storage(packed.len() as u64, true);
    // Safety: the host buffer's bytes, mapped for the program's life.
    unsafe { std::ptr::copy_nonoverlapping(packed.as_ptr(), at, packed.len()) };
    let x = floats(D, 9);
    let s = Set::new(gpu, 1);
    gpu.queue.write_buffer(&s.x, 0, bytes(&x));
    let weights = [0.3f32, 0.25, 0.2, 0.15];
    // The CPU's: the engine's call, and its activations by the same gemv and silu as cpu.rs.
    let mut many = cpu::Many::default();
    cpu::experts_many(store, &four.iter().map(|&id| (id, vec![0])).collect::<Vec<_>>(), &x, &mut many);
    let cpu_out: Vec<Vec<f32>> = (0..4).map(|e| many.out[e * D..][..D].to_vec()).collect();
    let cpu_act: Vec<Vec<f32>> = four
        .iter()
        .map(|&id| {
            let (mut g, mut u) = (vec![0f32; FF], vec![0f32; FF]);
            Format::Iq4nl.gemv(store.matrix(id, 0), &x, &mut g);
            Format::Iq4nl.gemv(store.matrix(id, 1), &x, &mut u);
            g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect()
        })
        .collect();
    let mut down = vec![0f32; D];
    Format::Iq4nl.gemv(store.matrix(four[0], 2), &cpu_act[0], &mut down);
    let same_path = down.iter().zip(&cpu_out[0]).all(|(a, b)| a.to_bits() == b.to_bits());
    println!("   the CPU's activations by Format::gemv and cpu.rs's silu, then down, give cpu::experts_many's output to the bit: {same_path}");
    // One expert at a time on the GPU, weight 1: its activations and its output.
    let read = |w: &Buffer, e: usize, weight: f32, only_down: Option<&[f32]>| -> (Vec<f32>, Vec<f32>) {
        let bind = binds(b, &s, w, false);
        gpu.queue.write_buffer(&s.routeds, 0, &kernels::routed(&[e as u32], &[weight]));
        if let Some(act) = only_down {
            gpu.queue.write_buffer(&s.act, 0, bytes(act));
        }
        let mut enc = encoder(gpu);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            if only_down.is_none() {
                pass.set_pipeline(&b.gate_up);
                pass.set_bind_group(0, &bind.gate_up, &[]);
                pass.dispatch_workgroups((FF / NL_ROWS) as u32, 1, 1);
            }
            pass.set_pipeline(&b.down);
            pass.set_bind_group(0, &bind.down, &[]);
            pass.dispatch_workgroups((D / NL_ROWS) as u32, 1, 1);
        }
        let (sa, sm) = (gpu.staging((FF * 4) as u64), gpu.staging((D * 4) as u64));
        enc.copy_buffer_to_buffer(&s.act, 0, &sa, 0, (FF * 4) as u64);
        enc.copy_buffer_to_buffer(&s.mix, 0, &sm, 0, (D * 4) as u64);
        gpu.queue.submit([enc.finish()]);
        let mut out = (vec![], vec![]);
        gpu.read(&[&sa, &sm], |i, back| {
            let f: Vec<f32> = back.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            if i == 0 { out.0 = f } else { out.1 = f }
        });
        out
    };
    let compare = |a: &[f32], b: &[f32]| -> (usize, f32, i64) {
        let same = a.iter().zip(b).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let scale = b.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let worst = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale;
        let ulps = a.iter().zip(b).map(|(a, b)| (a.to_bits() as i32 as i64 - b.to_bits() as i32 as i64).abs()).max().unwrap_or(0);
        (same, worst, ulps)
    };
    println!("   the same bits of 640 activations and of 2,560 outputs, and the worst difference against the largest value; then down alone on the CPU's activations; the GPU's from VRAM, from RAM and again alike");
    println!("   {:>7} | {:>24} | {:>24} | {:>24} | {:>18}", "expert", "activations", "output", "down on the CPU's act", "VRAM = RAM, again");
    for e in 0..4 {
        let (act_v, out_v) = read(&in_vram, e, 1.0, None);
        let (act_r, out_r) = read(&in_ram, e, 1.0, None);
        let (act_v2, out_v2) = read(&in_vram, e, 1.0, None);
        let (_, out_d) = read(&in_vram, e, 1.0, Some(&cpu_act[e]));
        let (sa, wa, _) = compare(&act_v, &cpu_act[e]);
        let (so, wo, _) = compare(&out_v, &cpu_out[e]);
        let (sd, wd, _) = compare(&out_d, &cpu_out[e]);
        let repeat = [(&act_v, &act_r), (&out_v, &out_r), (&act_v, &act_v2), (&out_v, &out_v2)].iter().all(|(a, b)| a.iter().zip(b.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
        println!("   {e:>7} | {sa:>10} {wa:>13.2e} | {so:>10} {wo:>13.2e} | {sd:>10} {wd:>13.2e} | {repeat:>18}");
    }
    // A layer's sum: the CPU's four in the order of their picks, against the CPU's first three
    // and the GPU's last (its kernel's weighted sum), added as after_moe adds the CPU's and the GPU's.
    let mut all = vec![0f32; D];
    let mut three = vec![0f32; D];
    for e in 0..4 {
        for i in 0..D {
            all[i] += weights[e] * cpu_out[e][i];
            if e < 3 {
                three[i] += weights[e] * cpu_out[e][i];
            }
        }
    }
    let (_, gpu_last) = read(&in_vram, 3, weights[3], None);
    let split: Vec<f32> = three.iter().zip(&gpu_last).map(|(c, g)| c + g).collect();
    let (_, gpu_last2) = read(&in_ram, 3, weights[3], None);
    let split2: Vec<f32> = three.iter().zip(&gpu_last2).map(|(c, g)| c + g).collect();
    let (ss, ws, _) = compare(&split, &all);
    let again = split.iter().zip(&split2).all(|(a, b)| a.to_bits() == b.to_bits());
    println!("   the sum of the four: the CPU's three and the GPU's one against all four on the CPU: {ss} of {D} the same, worst {ws:.2e} of the largest; the split's sum the same bits twice (VRAM, then RAM): {again}");
    // exp and silu, GPU against Rust's.
    let n = 1 << 20;
    let mut r = Rng::new(77);
    let xs: Vec<f32> = (0..n).map(|_| 40.0 * r.unit() - 20.0).collect();
    let (xin, y) = (gpu.weights(bytes(&xs)), gpu.storage((n * 4) as u64));
    for silu in [0u32, 1] {
        let kernel = gpu.kernel(EXP, &[("SILU", silu as f64)]);
        let bind = gpu.bind(&kernel, &[&xin, &y]);
        let mut enc = encoder(gpu);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&kernel);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((n / 64) as u32, 1, 1);
        }
        let mut got = vec![0f32; n];
        gpu.finish(enc, &y, &gpu.staging((n * 4) as u64), &mut got);
        let want: Vec<f32> = xs.iter().map(|&g| if silu == 1 { g / (1.0 + (-g).exp()) } else { g.exp() }).collect();
        let (same, worst, ulps) = compare(&got, &want);
        let rel = got.iter().zip(&want).map(|(a, b)| ((a - b) / b).abs()).fold(0f32, f32::max);
        println!("   {} on {n} numbers in [-20, 20): {same} the same bits ({:.1}%), worst {rel:.2e} relative, {ulps} ulp (worst of the largest {worst:.1e})", if silu == 1 { "x / (1 + exp(-x))" } else { "exp(x)" }, 100.0 * same as f64 / n as f64);
    }
}

pub fn ramgpu(model: &std::path::Path, gb: f64, runs: usize, way: &str, parts: &str) {
    let gpu = Gpu::new().expect("a GPU");
    let limits = gpu.device.limits();
    println!("{}: a binding of storage up to {:.2} GB, a buffer up to {:.2} GB", gpu.name, limits.max_storage_buffer_binding_size as f64 / 1e9, limits.max_buffer_size as f64 / 1e9);
    let c = [("COLS", D as f64), ("FF", FF as f64)];
    let tables = gpu.host((17 * ROUTED + MOST as u64 * 4).next_multiple_of(256), false);
    // The way, and after it the gather's workgroups an expert: "beside16".
    let digits = way.find(|c: char| c.is_ascii_digit()).unwrap_or(way.len());
    let (way, gather_groups) = (&way[..digits], way[digits..].parse().unwrap_or(GATHER_GROUPS));
    let b = Bench {
        gate_up: gpu.kernel(&k::experts_in(), &c),
        down: gpu.kernel(&k::experts_out(), &c),
        gather: gpu.kernel(GATHER, &[("EXPERT", EXPERT_VEC4 as f64), ("GROUPS", gather_groups as f64)]),
        gather_groups,
        pool: gpu.stamps(4),
        events: [gpu.event(), gpu.event(), gpu.event()],
        tables,
        gpu,
    };
    let gpu = &b.gpu;
    let host_bytes = (1.4e9 as usize).min(limits.max_storage_buffer_binding_size as usize);
    let t = Instant::now();
    let (uncached, _, uslots) = host_experts(gpu, if parts.contains('1') { host_bytes } else { EXPERT_BYTES }, false);
    let (cached, cached_at, cslots) = host_experts(gpu, host_bytes, true);
    let vram = filled(gpu, VRAM_SLOTS * EXPERT_BYTES, Fill::Quant, 7);
    println!("{uslots} experts of {EXPERT_BYTES} bytes in uncached RAM, {cslots} in cached RAM, {VRAM_SLOTS} in VRAM, in {:.1} s", t.elapsed().as_secs_f64());
    if parts.contains('1') {
        let s = Set::new(gpu, MOST);
        kernels_alone(&b, &s, &[("RAM, uncached", &uncached, uslots), ("RAM, cached", &cached, cslots), ("VRAM", &vram, VRAM_SLOTS)], runs);
    }
    if parts.contains('2') {
        println!("\n2. what 12 threads of the CPU read of each kind of memory, GB/s best and median of 3");
        let plain: Vec<u8> = vec![1; host_bytes];
        let (pb, pm) = cpu_reads(plain.as_ptr() as usize, plain.len());
        let (cb, cm) = cpu_reads(cached_at, cslots * EXPERT_BYTES);
        println!("   the program's own RAM ({:.1} GB): {pb:.1} {pm:.1}; RAM a kernel binds, cached: {cb:.1} {cm:.1}", plain.len() as f64 / 1e9);
        drop(plain);
        let (_, wc_at) = gpu.host_storage(256 << 20, false);
        let (wb, wm) = cpu_reads(wc_at as usize, 256 << 20);
        println!("   RAM a kernel binds, uncached (256 MB): {wb:.2} {wm:.2}");
        // What the CPU's set of an event costs it, with nothing waiting on it: the second event of "B".
        let e = b.events[1];
        let mut sets = vec![];
        for _ in 0..2000 {
            gpu.reset(e);
            let t = Instant::now();
            gpu.set(e);
            sets.push(t.elapsed().as_secs_f64() * 1e6);
        }
        sets.sort_by(f64::total_cmp);
        println!("   the CPU's set of an event: {:.2} us at the median, {:.2} at the 90th percentile, {:.2} at most", sets[1000], sets[1800], sets[1999]);
    }
    if parts.contains('5') {
        gather_widths(&b, &cached, cslots, &vram, runs);
    }
    if !parts.contains('3') && !parts.contains('4') && !parts.contains('6') {
        return;
    }

    let mut store = Store::open(model, (gb * 1e9) as usize, None).expect("the model's experts");
    let total = store.layers * store.experts;
    let held = store.slots.min(total) - 1;
    let ids: Vec<u32> = (0..held).map(|i| (i * (total / held)) as u32).collect();
    let t = Instant::now();
    for chunk in ids.chunks(16) {
        store.get(chunk).expect("reading experts");
    }
    println!("\n{held} of the model's experts in the store's RAM{} in {:.1} s", if store.locked { ", locked" } else { ", NOT locked" }, t.elapsed().as_secs_f64());
    if parts.contains('3') {
        // direct: the share read by the kernels; gather: gathered into VRAM first, after the VRAM
        // experts; beside: gathered beside the VRAM experts' first kernel ("|" in the table).
        let (gather, beside) = (way != "direct", way == "beside");
        let (vset, hset) = (Set::new(gpu, 1), Set::new(gpu, 16));
        let (vbind, hbind) = (binds(&b, &vset, &vram, false), binds(&b, &hset, &cached, gather));
        println!("\n3. a layer's experts at once: the GPU's in VRAM (and the shared expert's bytes) and its share of those in RAM (cached RAM, {}), the CPU's by cpu::experts_many from the store; medians of {runs} layers after 20, us from the event", ["read by the kernels", "gathered into VRAM first", "gathered beside the VRAM experts"][gather as usize + beside as usize]);
        println!("   {:>9} {:>4} {:>4} {:>4} {:>4} {:>2} | {:>8} {:>10} {:>10} {:>10} {:>10} | {:>8}", "positions", "VRAM", "RAM", "CPU", "GPU", "", "the CPU", "GPU VRAM", "2nd event", "GPU share", "GPU done", "layer");
        let mut r = Rng::new(31);
        let mut layers = vec![];
        for ram in if beside { 4..=10usize } else { 1..=10 } {
            for g in 0..=ram.min(4) {
                layers.push(Layer { count: 1, vram: 10 - ram, ram, gpu: g, late: false, beside });
            }
        }
        for ram in [9usize, 13, 17, 21] {
            for g in [0, 2, 3, 4, 5, 6, 8] {
                layers.push(Layer { count: 4, vram: 10 - (ram + 2) / 4, ram, gpu: g, late: false, beside });
            }
        }
        let main_rows = layers.len();
        // The CPU choosing the share ("B") against the router choosing it, in turn; with beside, also
        // the share after the VRAM experts against beside them.
        for _ in 0..2 {
            for (late, side) in [(false, beside), (true, beside), (false, false)].into_iter().take(if beside { 3 } else { 2 }) {
                layers.push(Layer { count: 1, vram: 6, ram: 4, gpu: 1, late, beside: side });
                layers.push(Layer { count: 1, vram: 3, ram: 7, gpu: 2, late, beside: side });
                layers.push(Layer { count: 4, vram: 8, ram: 9, gpu: 2, late, beside: side });
                layers.push(Layer { count: 4, vram: 7, ram: 13, gpu: if beside { 4 } else { 3 }, late, beside: side });
            }
        }
        let mut best: Vec<(usize, usize, f64, f64, usize)> = vec![]; // positions, RAM, the layer with no share, the best, its share
        for (i, layer) in layers.iter().enumerate() {
            let m = at_once(&b, &store, &ids, (&vset, &vbind, VRAM_SLOTS), (&hset, &hbind, cslots, gather), layer, runs, &mut r);
            println!("   {:>9} {:>4} {:>4} {:>4} {:>4} {:>2} | {:>8.1} {:>10.1} {:>10.1} {:>10.1} {:>10.1} | {:>8.1}", layer.count, layer.vram, layer.ram, layer.ram - layer.gpu, layer.gpu, format!("{}{}", if layer.late { "B" } else { "" }, if layer.beside { "|" } else { "" }), m[0], m[1], m[2], m[3], m[4], m[5]);
            if i >= main_rows {
                continue;
            }
            match best.iter_mut().find(|row| row.0 == layer.count && row.1 == layer.ram) {
                Some(row) if m[5] < row.3 => (row.3, row.4) = (m[5], layer.gpu),
                Some(_) => {}
                None => best.push((layer.count, layer.ram, m[5], m[5], layer.gpu)),
            }
        }
        println!("   the best share by the layer's experts in RAM: positions, experts in RAM, us with no share, us at best, the GPU's share there, us saved");
        for (count, ram, none, at_best, share) in best {
            println!("   {count} {ram:>2} {none:>7.1} {at_best:>7.1} {share} {:>6.1}", none - at_best);
        }
    }
    if parts.contains('6') {
        // The layer with no share and with the best ones of part 3, in turn, three times.
        let (gather, beside) = (way != "direct", way == "beside");
        let (vset, hset) = (Set::new(gpu, 1), Set::new(gpu, 16));
        let (vbind, hbind) = (binds(&b, &vset, &vram, false), binds(&b, &hset, &cached, gather));
        let shares: [(usize, usize, &[usize]); 11] = [(1, 4, &[1]), (1, 5, &[1]), (1, 6, &[2]), (1, 7, &[2]), (1, 8, &[2]), (1, 9, &[3]), (1, 10, &[3]), (4, 9, &[2]), (4, 13, &[3, 4]), (4, 17, &[4, 5]), (4, 21, &[6])];
        println!("\n6. a layer with no share and with its best ones, in turn three times ({way}, {} gather workgroups an expert): the layer's us, the median of {runs} layers each time", b.gather_groups);
        let mut r = Rng::new(61);
        for (count, ram, best) in shares {
            let vram_each = if count == 1 { 10 - ram } else { 10 - (ram + 2) / 4 };
            let ways: Vec<usize> = std::iter::once(0).chain(best.iter().copied()).collect();
            let mut times = vec![vec![]; ways.len()];
            for _ in 0..3 {
                for (i, &g) in ways.iter().enumerate() {
                    let layer = Layer { count, vram: vram_each, ram, gpu: g, late: false, beside };
                    times[i].push(at_once(&b, &store, &ids, (&vset, &vbind, VRAM_SLOTS), (&hset, &hbind, cslots, gather), &layer, runs, &mut r)[5]);
                }
            }
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            let rows: Vec<String> = ways.iter().zip(&times).map(|(g, t)| format!("share {g}: {} (mean {:.1}, saved {:.1})", t.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>().join(" "), mean(t), mean(&times[0]) - mean(t))).collect();
            println!("   {count} position(s), {ram:>2} in RAM: {}", rows.join("; "));
        }
    }
    if parts.contains('4') {
        bits(&b, &store, &ids);
    }
}

/// Part 5: the gather from cached RAM by its workgroups an expert: alone, and in one pass with the
/// VRAM experts' first kernel for a step's 8 experts in VRAM (6 and the shared expert's bytes).
fn gather_widths(b: &Bench, cached: &Buffer, cslots: usize, vram: &Buffer, runs: usize) {
    let gpu = &b.gpu;
    let (vs, hs) = (Set::new(gpu, 1), Set::new(gpu, 8));
    let vbind = binds(b, &vs, vram, false);
    println!("\n5. the gather from cached RAM by its workgroups an expert, medians of {runs} on the GPU's clock: alone (GB/s); the VRAM experts' first kernel on 8 experts alone; the two in one pass; what that saves on the two in turn");
    let (mut at, mut vat) = (0usize, 0usize);
    for groups in [4usize, 8, 16, 32, 64, GATHER_GROUPS] {
        let kernel = gpu.kernel(GATHER, &[("EXPERT", EXPERT_VEC4 as f64), ("GROUPS", groups as f64)]);
        let gbind = gpu.bind(&kernel, &[&hs.picks, cached, &hs.scratch]);
        for m in [1usize, 2, 4] {
            let mut time = |with_gather: bool, with_vram: bool| -> f64 {
                let secs: Vec<f64> = (0..runs)
                    .map(|_| {
                        let picks: Vec<u32> = (0..m).map(|i| ((at + i) % cslots) as u32).collect();
                        let slots: Vec<u32> = (0..8).map(|i| ((vat + i) % VRAM_SLOTS) as u32).collect();
                        (at, vat) = (at + m, vat + 8);
                        gpu.queue.write_buffer(&hs.picks, 0, &u32_bytes(&picks));
                        gpu.queue.write_buffer(&vs.routeds, 0, &kernels::routed(&slots, &[0.1; 8]));
                        let mut enc = encoder(gpu);
                        enc.clear_buffer(&hs.scratch, 0, Some(256));
                        enc.clear_buffer(&vs.act, 0, Some(256));
                        gpu.stamp(&mut enc, b.pool, 0, Some(4));
                        {
                            let mut pass = enc.begin_compute_pass(&Default::default());
                            if with_vram {
                                pass.set_pipeline(&b.gate_up);
                                pass.set_bind_group(0, &vbind.gate_up, &[]);
                                pass.dispatch_workgroups((FF / NL_ROWS) as u32, 8, 1);
                            }
                            if with_gather {
                                pass.set_pipeline(&kernel);
                                pass.set_bind_group(0, &gbind, &[]);
                                pass.dispatch_workgroups(groups as u32, m as u32, 1);
                            }
                        }
                        gpu.stamp(&mut enc, b.pool, 1, None);
                        gpu.queue.submit([enc.finish()]);
                        gpu.wait();
                        let t = gpu.stamped(b.pool, 2);
                        (t[1] - t[0]) as f64 / 1e9
                    })
                    .collect();
                median(&secs) * 1e6
            };
            let (g, v, both) = (time(true, false), time(false, true), time(true, true));
            println!("   {groups:>4} workgroups, {m} expert(s): gather {g:7.1} ({:4.1} GB/s), VRAM {v:6.1}, both {both:7.1}, saved {:6.1}", (m * EXPERT_BYTES) as f64 / g / 1e3, g + v - both);
        }
    }
}
