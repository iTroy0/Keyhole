//! What runs around a kernel costs: a dispatch, a barrier and the step's hand-off (`kbench
//! gaps`), a product right after the GPU had little to do (`kbench ramp`), and the hand-off as
//! a race test (`kbench race`), and the CPU's sum written into VRAM as one (`kbench barrace`).

use crate::model::{filled, q8_bytes, Fill, D};
use crate::step::{encoder, timed, Clock};
use ash::vk;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use std::time::Instant;
use wgpu::{BindGroup, Buffer, BufferUsages};

/// What a dispatch costs beside its work: N dispatches of a small kernel one after another,
/// each depending on the one before (wgpu then puts a barrier between them) or each on a buffer
/// of its own (no barrier); and the step's hand-off, GPU to CPU to GPU, with no work between.
pub const TICK: &str = r#"
@group(0) @binding(0) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    v[id.x] = v[id.x] * 0.5 + 1.0;
}
"#;

/// Whether a product runs slower right after the GPU has had little to do: 36 distinct
/// matrices of 16,480 x 2,560, each product in a pass of its own with a timestamp after it,
/// alone or each behind SPIN (one workgroup, no memory) repeated `spins` times; the intervals
/// are read directly, so SPIN's own time on the clock of that moment is shown too.
pub fn ramp() {
    let gpu = Gpu::new().expect("a GPU");
    let (rows, cols, n) = (16480usize, 2560usize, 36usize);
    let ws: Vec<Buffer> = (0..n).map(|i| filled(&gpu, q8_bytes(rows, cols), Fill::Quant, 200 + i as u64)).collect();
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, 1));
    let x = filled(&gpu, cols * 4, Fill::Floats(-1.0, 1.0), 11);
    let y = gpu.storage(rows as u64 * 4);
    let pipe = gpu.kernel(&k::q8(1, 1), &[("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)]);
    let binds: Vec<BindGroup> = ws.iter().map(|w| gpu.bind(&pipe, &[&params, w, &x, &y])).collect();
    let spin = gpu.kernel(SPIN, &[]);
    let spin_y = gpu.bind(&spin, &[&y]);
    let mut clock = Clock::new(&gpu, 4 * n as u32 + 2);
    println!("36 products of 16480 x 2560 (44.8 MB each), a timestamp after each kernel; medians of 5 runs of the medians over the 36");
    for spins in [0usize, 1, 4] {
        let (mut prod, mut idle) = (vec![], vec![]);
        for _ in 0..6 {
            let mut enc = encoder(&gpu);
            clock.start(&gpu, &mut enc);
            for b in &binds {
                if spins > 0 {
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&spin);
                        pass.set_bind_group(0, &spin_y, &[]);
                        for _ in 0..spins {
                            pass.dispatch_workgroups(1, 1, 1);
                        }
                    }
                    clock.mark(&gpu, &mut enc, "spin");
                }
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, b, &[]);
                    pass.dispatch_workgroups(1, 256, rows.div_ceil(256) as u32);
                }
                clock.mark(&gpu, &mut enc, "product");
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let got = clock.read(&gpu);
            let median = |name: &str| {
                let mut v: Vec<f64> = got.iter().filter(|g| g.0 == name).map(|g| g.1).collect();
                v.sort_by(f64::total_cmp);
                v.get(v.len() / 2).copied().unwrap_or(0.0)
            };
            prod.push(median("product"));
            idle.push(median("spin"));
        }
        prod.sort_by(f64::total_cmp);
        idle.sort_by(f64::total_cmp);
        println!("behind {spins} spins: the product {:.1} us ({:.0} GB/s), the spins {:.1} us", prod[3] * 1e6, q8_bytes(rows, cols) as f64 / prod[3] / 1e9, idle[3] * 1e6);
    }
}

/// One workgroup computing for some 200 us on almost no memory.
pub const SPIN: &str = r#"
@group(0) @binding(0) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32) {
    var a = v[lane];
    for (var i = 0u; i < 100000u; i++) {
        a = a * 0.999 + 0.001;
    }
    v[lane] = a;
}
"#;

pub fn gaps() {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(2);
    let tick = gpu.kernel(TICK, &[]);
    let shared = gpu.storage(1 << 20);
    let own: Vec<Buffer> = (0..200).map(|_| gpu.storage(1 << 20)).collect();
    let n = 200;
    for groups in [1u32, 16, 160] {
        let bind = gpu.bind(&tick, &[&shared]);
        let binds: Vec<BindGroup> = own.iter().map(|b| gpu.bind(&tick, &[b])).collect();
        let (dep, _) = timed(&gpu, pool, 5, |enc| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&tick);
            pass.set_bind_group(0, &bind, &[]);
            for _ in 0..n {
                pass.dispatch_workgroups(groups, 1, 1);
            }
        });
        let (ind, _) = timed(&gpu, pool, 5, |enc| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&tick);
            for b in &binds {
                pass.set_bind_group(0, b, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        });
        let (passes, _) = timed(&gpu, pool, 5, |enc| {
            for _ in 0..n {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&tick);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        });
        let pool_n = gpu.stamps(n as u32 + 1);
        let (stamped, _) = timed(&gpu, pool, 5, |enc| {
            for i in 0..n {
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&tick);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(groups, 1, 1);
                }
                gpu.stamp(enc, pool_n, i as u32 + 1, (i == 0).then_some(n as u32 + 1));
            }
        });
        println!("{groups} workgroups of 256 a dispatch: {:.2} us a dispatch after one it depends on (a barrier), {:.2} us in a pass of its own, {:.2} us in a pass of its own and a timestamp after it, {:.2} us with no barrier", dep / n as f64 * 1e6, passes / n as f64 * 1e6, stamped / n as f64 * 1e6, ind / n as f64 * 1e6);
    }
    // The hand-off: a command buffer signals the CPU, the next waits for the CPU's event and copies a row from RAM.
    let (host, _) = gpu.host(D as u64 * 4, false);
    let row = gpu.storage(D as u64 * 4);
    let rounds = 48;
    let stamps = gpu.stamps(2 * rounds as u32 + 2);
    let events: Vec<[vk::Event; 2]> = (0..rounds).map(|_| [gpu.event(), gpu.event()]).collect();
    let bind = gpu.bind(&tick, &[&shared]);
    for cpu_us in [0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 150.0, 200.0, 300.0] {
        let mut trips = vec![];
        for _ in 0..5 {
            events.iter().flatten().for_each(|&e| gpu.reset(e));
            let mut enc = encoder(&gpu);
            gpu.stamp(&mut enc, stamps, 0, Some(2 * rounds as u32 + 2));
            for l in 0..rounds {
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&tick);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                gpu.stamp(&mut enc, stamps, 2 * l as u32 + 1, None);
                gpu.signal_cpu(&mut enc, events[l][0]);
                gpu.queue.submit([enc.finish()]);
                if l > 0 {
                    gpu.wait_for_gpu(events[l - 1][0]);
                    let t = Instant::now();
                    while t.elapsed().as_secs_f64() * 1e6 < cpu_us {
                        std::hint::spin_loop();
                    }
                    gpu.set(events[l - 1][1]);
                }
                enc = encoder(&gpu);
                gpu.wait_for_cpu(&mut enc, events[l][1]);
                enc.copy_buffer_to_buffer(&host, 0, &row, 0, D as u64 * 4);
                gpu.stamp(&mut enc, stamps, 2 * l as u32 + 2, None);
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait_for_gpu(events[rounds - 1][0]);
            gpu.set(events[rounds - 1][1]);
            gpu.wait();
            let at = gpu.stamped(stamps, 2 * rounds as u32 + 1);
            for l in 0..rounds {
                trips.push((at[2 * l + 2] - at[2 * l + 1]) as f64 / 1e3);
            }
        }
        trips.sort_by(f64::total_cmp);
        println!("the hand-off with the CPU's part {cpu_us:.0} us: GPU signals, CPU sees it and sets the other event, GPU copies the CPU's row: {:.1} us at the median, {:.1} least, {:.1} at the 90th percentile (so {:.1} us beside the CPU's part)", trips[trips.len() / 2], trips[0], trips[trips.len() * 9 / 10], trips[trips.len() / 2] - cpu_us);
    }
    // The same commands with nothing to wait for: the CPU's events set beforehand, all the rounds
    // in one command buffer. What the signal, the wait and the copy cost the GPU by themselves.
    for (what, signal, wait, copy) in [("the signal, the wait and the copy", true, true, true), ("the wait and the copy", false, true, true), ("the copy alone", false, false, true), ("the signal alone", true, false, false), ("nothing but the two timestamps", false, false, false)] {
        let mut trips = vec![];
        for _ in 0..5 {
            events.iter().flatten().for_each(|&e| gpu.reset(e));
            events.iter().for_each(|e| gpu.set(e[1]));
            let mut enc = encoder(&gpu);
            gpu.stamp(&mut enc, stamps, 0, Some(2 * rounds as u32 + 2));
            for l in 0..rounds {
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&tick);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                gpu.stamp(&mut enc, stamps, 2 * l as u32 + 1, None);
                if signal {
                    gpu.signal_cpu(&mut enc, events[l][0]);
                }
                if wait {
                    gpu.wait_for_cpu(&mut enc, events[l][1]);
                }
                if copy {
                    enc.copy_buffer_to_buffer(&host, 0, &row, 0, D as u64 * 4);
                }
                gpu.stamp(&mut enc, stamps, 2 * l as u32 + 2, None);
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(stamps, 2 * rounds as u32 + 1);
            (0..rounds).for_each(|l| trips.push((at[2 * l + 2] - at[2 * l + 1]) as f64 / 1e3));
        }
        trips.sort_by(f64::total_cmp);
        println!("with nothing to wait for (the CPU's events set beforehand, one command buffer), {what}: {:.1} us at the median, {:.1} least", trips[trips.len() / 2], trips[0]);
    }
    // The round trip from the CPU's side: it sets its event; the GPU, waiting for it, runs a
    // kernel, copies a word into RAM and signals. When does the CPU see the word, when the event?
    let (word_host, word_at) = gpu.host(4, true);
    let word = gpu.weights(&1234u32.to_le_bytes());
    let (mut words, mut signals) = (vec![], vec![]);
    for _ in 0..5 {
        events.iter().flatten().for_each(|&e| gpu.reset(e));
        let mut enc = encoder(&gpu);
        for l in 0..rounds {
            gpu.wait_for_cpu(&mut enc, events[l][1]);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&tick);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&word, 0, &word_host, 0, 4);
            gpu.signal_cpu(&mut enc, events[l][0]);
        }
        gpu.queue.submit([enc.finish()]);
        for l in 0..rounds {
            // Safety: word_at is the host buffer's four bytes, mapped for the program's life.
            unsafe { (word_at as *mut u32).write_volatile(u32::MAX) };
            let (t, mut seen, mut signalled) = (Instant::now(), None, None);
            gpu.set(events[l][1]);
            while seen.is_none() || signalled.is_none() {
                if seen.is_none() && unsafe { (word_at as *const u32).read_volatile() } != u32::MAX {
                    seen = Some(t.elapsed().as_secs_f64() * 1e6);
                }
                if signalled.is_none() && gpu.is_set(events[l][0]) {
                    signalled = Some(t.elapsed().as_secs_f64() * 1e6);
                }
            }
            if l > 0 {
                words.push(seen.unwrap()); // round 0 also pays the submission
                signals.push(signalled.unwrap());
            }
        }
        gpu.wait();
    }
    words.sort_by(f64::total_cmp);
    signals.sort_by(f64::total_cmp);
    println!("the round trip from the CPU's side (it sets its event; the GPU, waiting, runs a kernel, copies a word into RAM, signals): the word is in RAM {:.1} us after the CPU's set at the median ({:.1} least), the GPU's event is seen after {:.1} us ({:.1} least)", words[words.len() / 2], words[0], signals[signals.len() / 2], signals[0]);
    // The hand-off above, every round in one command buffer: what the round trip costs without
    // a submission between the GPU's signal and its wait.
    for cpu_us in [0.0, 20.0, 40.0, 60.0, 100.0, 200.0] {
        let mut trips = vec![];
        for _ in 0..5 {
            events.iter().flatten().for_each(|&e| gpu.reset(e));
            let mut enc = encoder(&gpu);
            gpu.stamp(&mut enc, stamps, 0, Some(2 * rounds as u32 + 2));
            for l in 0..rounds {
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&tick);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                gpu.stamp(&mut enc, stamps, 2 * l as u32 + 1, None);
                gpu.signal_cpu(&mut enc, events[l][0]);
                gpu.wait_for_cpu(&mut enc, events[l][1]);
                enc.copy_buffer_to_buffer(&host, 0, &row, 0, D as u64 * 4);
                gpu.stamp(&mut enc, stamps, 2 * l as u32 + 2, None);
            }
            gpu.queue.submit([enc.finish()]);
            for l in 0..rounds {
                gpu.wait_for_gpu(events[l][0]);
                let t = Instant::now();
                while t.elapsed().as_secs_f64() * 1e6 < cpu_us {
                    std::hint::spin_loop();
                }
                gpu.set(events[l][1]);
            }
            gpu.wait();
            let at = gpu.stamped(stamps, 2 * rounds as u32 + 1);
            (0..rounds).for_each(|l| trips.push((at[2 * l + 2] - at[2 * l + 1]) as f64 / 1e3));
        }
        trips.sort_by(f64::total_cmp);
        println!("the hand-off in one command buffer with the CPU's part {cpu_us:.0} us: {:.1} us at the median, {:.1} least, {:.1} at the 90th percentile (so {:.1} us beside the CPU's part)", trips[trips.len() / 2], trips[0], trips[trips.len() * 9 / 10], trips[trips.len() / 2] - cpu_us);
    }
    // Command buffers of a kernel and a timestamp each, all submitted before the first is done:
    // what the GPU spends between the end of one submission and the start of the next.
    let mut gaps = vec![];
    for _ in 0..5 {
        let mut blocker = encoder(&gpu);
        gpu.wait_for_cpu(&mut blocker, events[0][1]); // holds the GPU until every buffer is submitted
        events.iter().flatten().for_each(|&e| gpu.reset(e));
        gpu.queue.submit([blocker.finish()]);
        for l in 0..rounds {
            let mut enc = encoder(&gpu);
            if l == 0 {
                gpu.stamp(&mut enc, stamps, 0, Some(2 * rounds as u32 + 2));
            }
            gpu.stamp(&mut enc, stamps, 2 * l as u32 + 1, None);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&tick);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            gpu.stamp(&mut enc, stamps, 2 * l as u32 + 2, None);
            gpu.queue.submit([enc.finish()]);
        }
        gpu.set(events[0][1]);
        gpu.wait();
        let at = gpu.stamped(stamps, 2 * rounds as u32 + 1);
        (1..rounds).for_each(|l| gaps.push((at[2 * l + 1] - at[2 * l]) as f64 / 1e3));
    }
    gaps.sort_by(f64::total_cmp);
    println!("between two submissions queued in a row, from the last timestamp of one to the first of the next: {:.1} us at the median, {:.1} least, {:.1} at the 90th percentile", gaps[gaps.len() / 2], gaps[0], gaps[gaps.len() * 9 / 10]);
}

/// The step's hand-off inside one command buffer, as a race test, `rounds` times in command
/// buffers of `per` rounds. Each round the CPU writes a row of its own into RAM the GPU copies
/// from (`Gpu::host`, not cached: the step's cpu_host) and sets an event; the GPU, waiting for
/// it, copies the row into VRAM, copies a row of its own from VRAM into RAM the CPU reads (cached:
/// the step's x_host) and signals; the CPU, seeing the signal, checks that row at once and then
/// writes the next. At the end every row the GPU copied is checked against what the CPU wrote.
/// With `fence`, a fence of all memory before each set. Counts the rows that differ either way.
pub fn race(rounds: usize, per: usize, fence: bool) {
    let gpu = Gpu::new().expect("a GPU");
    let bytes = (D * 4) as u64;
    let ((cpu_host, cpu_out), (x_host, x_back)) = (gpu.host(bytes, false), gpu.host(bytes, true));
    let (dst, src) = (gpu.storage(per as u64 * bytes), gpu.storage(per as u64 * bytes));
    let staging = gpu.staging(per as u64 * bytes);
    let events: Vec<[vk::Event; 2]> = (0..per).map(|_| [gpu.event(), gpu.event()]).collect();
    let row = |round: usize| -> Vec<u32> { (0..D as u32).map(|i| (round as u32) << 12 | i).collect() };
    let (mut to_gpu, mut to_cpu, t0) = (0, 0, Instant::now());
    for batch in 0..rounds.div_ceil(per) {
        // The GPU's own rows for this batch, in VRAM, written before anything waits.
        let ours: Vec<u32> = (0..per).flat_map(|r| row(1 << 18 | (batch * per + r))).collect();
        gpu.queue.write_buffer(&src, 0, bytemuck_u32(&ours));
        events.iter().flatten().for_each(|&e| gpu.reset(e));
        let mut enc = encoder(&gpu);
        for (r, [seen, set]) in events.iter().enumerate() {
            gpu.wait_for_cpu(&mut enc, *set);
            enc.copy_buffer_to_buffer(&cpu_host, 0, &dst, r as u64 * bytes, bytes);
            enc.copy_buffer_to_buffer(&src, r as u64 * bytes, &x_host, 0, bytes);
            gpu.signal_cpu(&mut enc, *seen);
        }
        enc.copy_buffer_to_buffer(&dst, 0, &staging, 0, per as u64 * bytes);
        gpu.queue.submit([enc.finish()]);
        for (r, [seen, set]) in events.iter().enumerate() {
            let mine = row(batch * per + r);
            // Safety: cpu_host is `bytes` long and mapped for the program's life; the GPU reads it
            // only after the event below, and this write comes after its copy of the last row.
            unsafe { std::ptr::copy_nonoverlapping(mine.as_ptr() as *const u8, cpu_out, bytes as usize) };
            if fence {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            }
            gpu.set(*set);
            gpu.wait_for_gpu(*seen);
            // Safety: x_host is `bytes` long and mapped; the GPU wrote it before the event, and
            // writes it again only after the next round's set.
            let back = unsafe { std::slice::from_raw_parts(x_back as *const u32, D) };
            to_cpu += (back != &row(1 << 18 | (batch * per + r))[..]) as usize;
        }
        gpu.read(&[&staging], |_, got| {
            for (r, got) in got.chunks_exact(bytes as usize).enumerate() {
                to_gpu += (got != bytemuck_u32(&row(batch * per + r))) as usize;
            }
        });
    }
    println!("the hand-off as a race, {rounds} rounds in command buffers of {per}{}: rows the GPU copied from RAM that were not what the CPU wrote before its set: {to_gpu}; rows the CPU read on the GPU's signal that were not what the GPU copied: {to_cpu} ({:.1} us a round)", if fence { ", a fence before each set" } else { "" }, t0.elapsed().as_secs_f64() * 1e6 / rounds as f64);
}

/// A kernel that copies `src` into `dst`, a word a thread: a layer's first kernel's read of the
/// CPU's sum, as `bar_race` has it.
const COPY_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&src)) {
        dst[id.x] = src[id.x];
    }
}
"#;

/// A kernel that reads `w` once over, as the cache warm-up reads the next layer's weights while
/// the GPU waits for the CPU (qwen4/warm.rs): every thread four vec4s a round, the workgroups
/// taking rounds in turn; it writes `sink` only where the words come to a value they do not.
const READ_ALL: &str = r#"
@group(0) @binding(0) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> sink: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    var acc = vec4<u32>(0u);
    var at = group.x * 1024u + lane;
    let n = arrayLength(&w);
    loop {
        if (at >= n) {
            break;
        }
        acc ^= w[at] ^ w[min(at + 256u, n - 1u)] ^ w[min(at + 512u, n - 1u)] ^ w[min(at + 768u, n - 1u)];
        at += groups.x * 1024u;
    }
    if (all(acc == vec4<u32>(0x9e3779b9u))) {
        sink[0] = acc.x;
    }
}
"#;

/// The hand-off of a step's or short run's CPU sum as the engine makes it with KEYHOLE_JOIN on,
/// its default, as a race test: `rounds` rounds in command buffers of `per`. Each round the CPU
/// writes `count` rows of D floats of its own straight into VRAM over the card's BAR
/// (`Gpu::vram_mapped`: the engine's cpu_in) and sets an event (`Gpu::set`, a store fence first);
/// the GPU, waiting for it inside the command buffer as the engine's join does
/// (`wait_for_cpu_kernels`), reads the rows with a kernel, as a layer's first kernel reads them,
/// into rows of its own in VRAM, and signals; the CPU writes the next round's rows on that signal,
/// so the GPU is always waiting when the CPU sets. At the end every round's rows are checked
/// against what the CPU wrote. With `read`, the CPU reads the last word it wrote back before the
/// set (`gpu::landed`), as the engine does unless KEYHOLE_JOIN_READ=0. With `busy` MiB, before
/// each wait a kernel reads that much of VRAM, as the engine's cache warm-up reads while the CPU
/// computes (`READ_ALL`), so that the card's memory is busy when the CPU writes. With `pause`, the
/// thread gives up the core between its writes and the set: `yield` (`yield_now`) or `sleep` (a
/// sleep of the least length), so that it may go on on another core. Counts the rounds and the
/// words that differ.
pub fn bar_race(rounds: usize, per: usize, count: usize, read: bool, busy: usize, pause: Option<&str>) {
    let gpu = Gpu::new().expect("a GPU");
    let reader = (busy > 0).then(|| {
        let pipe = gpu.kernel(READ_ALL, &[]);
        let (w, sink) = (gpu.storage((busy as u64) << 20), gpu.storage(256));
        let bind = gpu.bind(&pipe, &[&w, &sink]);
        (pipe, bind)
    });
    let bytes = (count * D * 4) as u64;
    let (cpu_in, _, _, cpu_bar) = gpu.vram_mapped(bytes).expect("VRAM the CPU writes (Resizable BAR)");
    let (dst, staging) = (gpu.storage(per as u64 * bytes), gpu.staging(per as u64 * bytes));
    let pipe = gpu.kernel(COPY_ROWS, &[]);
    let binds: Vec<BindGroup> = (0..per)
        .map(|r| {
            let entries = [
                wgpu::BindGroupEntry { binding: 0, resource: cpu_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &dst, offset: r as u64 * bytes, size: std::num::NonZeroU64::new(bytes) }) },
            ];
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries })
        })
        .collect();
    let events: Vec<[vk::Event; 2]> = (0..per).map(|_| [gpu.event(), gpu.event()]).collect();
    let row = |round: usize| -> Vec<u32> { (0..(count * D) as u32).map(|i| (round as u32) << 16 ^ i).collect() };
    let (mut wrong, mut words, t0) = (0, 0, Instant::now());
    for batch in 0..rounds.div_ceil(per) {
        events.iter().flatten().for_each(|&e| gpu.reset(e));
        let mut enc = encoder(&gpu);
        for (r, [seen, set]) in events.iter().enumerate() {
            if let Some((pipe, bind)) = &reader {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bind, &[]);
                pass.dispatch_workgroups(80, 1, 1);
            }
            gpu.wait_for_cpu_kernels(&mut enc, *set);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &binds[r], &[]);
                pass.dispatch_workgroups((count * D).div_ceil(256) as u32, 1, 1);
            }
            gpu.signal_cpu(&mut enc, *seen);
        }
        enc.copy_buffer_to_buffer(&dst, 0, &staging, 0, per as u64 * bytes);
        gpu.queue.submit([enc.finish()]);
        for (r, [seen, set]) in events.iter().enumerate() {
            let mine = row(batch * per + r);
            // Safety: cpu_bar is `bytes` of VRAM mapped for the program's life; the GPU reads it
            // only after the event below, and this write comes after its read of the last round's.
            unsafe { std::ptr::copy_nonoverlapping(mine.as_ptr() as *const u8, cpu_bar, bytes as usize) };
            match pause {
                Some("yield") => std::thread::yield_now(),
                Some("sleep") => std::thread::sleep(std::time::Duration::from_micros(1)),
                _ => {}
            }
            if read {
                // Safety: the last word just written, in the same mapped VRAM.
                unsafe { keyhole_engine::gpu::landed(cpu_bar.add(bytes as usize - 4)) };
            }
            gpu.set(*set);
            gpu.wait_for_gpu(*seen);
        }
        gpu.read(&[&staging], |_, got| {
            for (r, got) in got.chunks_exact(bytes as usize).enumerate() {
                let bad = got.chunks_exact(4).zip(row(batch * per + r)).filter(|(g, w)| u32::from_le_bytes([g[0], g[1], g[2], g[3]]) != *w).count();
                (wrong, words) = (wrong + (bad > 0) as usize, words + bad);
            }
        });
    }
    let busy = if busy > 0 { format!(", {busy} MiB of VRAM read by a kernel before each wait") } else { String::new() } + &pause.map_or(String::new(), |p| format!(", the thread's {p} between its writes and the set"));
    println!("the CPU's sum written into VRAM over the BAR, {rounds} rounds of {count} rows of {D} floats in command buffers of {per}{}{busy}: rounds whose rows the GPU's kernel read otherwise than the CPU wrote them before its set: {wrong}, {words} words in all ({:.1} us a round)", if read { ", the last word read back before each set" } else { "" }, t0.elapsed().as_secs_f64() * 1e6 / rounds as f64);
}

fn bytemuck_u32(words: &[u32]) -> &[u8] {
    // Safety: any u32 is four valid bytes.
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) }
}

/// What lies between two submissions, and what giving one costs the CPU (`kbench edges`): 40 in a row of a fill of 32 MiB, each
/// given while the one before runs, through wgpu (which has each wait for a semaphore of the one before, and signals two) and
/// straight to the queue with none, with a fence, with a timeline semaphore signalled, with wgpu's three, and with none behind a
/// submission of wgpu's that brings a write of 16 bytes, as every pass has some. Then one given to a queue that has had nothing
/// to do for 200 us: until the CPU sees that the GPU has begun.
pub fn edges() {
    let gpu = Gpu::new().expect("a GPU");
    const N: usize = 40;
    let raw = gpu.raw();
    let (family, queue) = unsafe { gpu.device.as_hal::<wgpu::hal::api::Vulkan, _, _>(|d| d.map(|d| (d.queue_family_index(), d.raw_queue()))) }.expect("a Vulkan device");
    let (_keep, buffer, _memory) = gpu.vram_raw(32 << 20).expect("32 MiB of VRAM");
    let (stamps, begun, written) = (gpu.stamps(2 * N as u32), gpu.event(), gpu.storage(16));
    let work = |commands: vk::CommandBuffer, i: usize| unsafe {
        raw.cmd_reset_query_pool(commands, stamps, 2 * i as u32, 2);
        raw.cmd_set_event(commands, begun, vk::PipelineStageFlags::TOP_OF_PIPE);
        raw.cmd_write_timestamp(commands, vk::PipelineStageFlags::TOP_OF_PIPE, stamps, 2 * i as u32);
        raw.cmd_fill_buffer(commands, buffer, 0, 32 << 20, i as u32);
        raw.cmd_write_timestamp(commands, vk::PipelineStageFlags::BOTTOM_OF_PIPE, stamps, 2 * i as u32 + 1);
    };
    // Safety: plain Vulkan on objects made here, the queue given work by this thread alone, everything waited for before it is used again.
    unsafe {
        let pool = raw.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).unwrap();
        let all = raw.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(N as u32)).unwrap();
        let binary: Vec<vk::Semaphore> = (0..=N).map(|_| raw.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap()).collect();
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let line = raw.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None).unwrap();
        let fences: Vec<vk::Fence> = (0..N).map(|_| raw.create_fence(&vk::FenceCreateInfo::default(), None).unwrap()).collect();
        let (mut value, mut signalled) = (0u64, false);
        for way in ["wgpu", "no semaphore", "a fence", "a timeline signalled", "a semaphore from one to the next, a timeline signalled", "no semaphore, behind a write of wgpu's"] {
            let (mut gaps, mut calls, mut idle) = (vec![], vec![], vec![]);
            for round in 0..6 {
                let mut given = vec![];
                for (i, &commands) in all.iter().enumerate() {
                    if way == "wgpu" {
                        let mut enc = encoder(&gpu);
                        gpu.record(&mut enc, |_, commands| work(commands, i));
                        given.push(enc.finish());
                    } else {
                        raw.begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                        work(commands, i);
                        raw.end_command_buffer(commands).unwrap();
                    }
                }
                let mut give = |i: usize, made: Option<wgpu::CommandBuffer>| {
                    let one = [all[i]];
                    let info = vk::SubmitInfo::default().command_buffers(&one);
                    match way {
                        "wgpu" => _ = gpu.queue.submit(made),
                        "no semaphore, behind a write of wgpu's" => {
                            gpu.queue.write_buffer(&written, 0, &[i as u8; 16]);
                            gpu.queue.submit([]);
                            raw.queue_submit(queue, &[info], vk::Fence::null()).unwrap()
                        }
                        "no semaphore" => raw.queue_submit(queue, &[info], vk::Fence::null()).unwrap(),
                        "a fence" => raw.queue_submit(queue, &[info], fences[i]).unwrap(),
                        _ => {
                            value += 1;
                            let chained = way != "a timeline signalled";
                            let (signals, values) = if chained { (vec![line, binary[(value as usize) % (N + 1)]], vec![value, 0]) } else { (vec![line], vec![value]) };
                            let (waits, stages) = if chained && signalled { (vec![binary[(value as usize - 1) % (N + 1)]], vec![vk::PipelineStageFlags::TOP_OF_PIPE]) } else { (vec![], vec![]) };
                            signalled = chained;
                            let mut times = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
                            raw.queue_submit(queue, &[info.wait_semaphores(&waits).wait_dst_stage_mask(&stages).signal_semaphores(&signals).push_next(&mut times)], vk::Fence::null()).unwrap();
                        }
                    }
                };
                // The first to a queue that has nothing to do, the others while the ones before them run.
                gpu.wait();
                gpu.reset(begun);
                let rest = Instant::now();
                while rest.elapsed().as_micros() < 200 {}
                let mut given = given.into_iter();
                let t = Instant::now();
                give(0, given.next());
                while !gpu.is_set(begun) {}
                idle.push(t.elapsed().as_secs_f64() * 1e6);
                for i in 1..N {
                    let made = given.next();
                    let t = Instant::now();
                    give(i, made);
                    calls.push(t.elapsed().as_secs_f64() * 1e6);
                }
                raw.queue_wait_idle(queue).unwrap();
                gpu.wait();
                if way == "a fence" {
                    raw.reset_fences(&fences[1..]).unwrap();
                    raw.reset_fences(&fences[..1]).unwrap();
                }
                let at = gpu.stamped(stamps, 2 * N as u32);
                if round > 0 {
                    gaps.extend((N / 2..N).map(|i| (at[2 * i] as f64 - at[2 * i - 1] as f64) / 1e3));
                }
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                (v[v.len() / 2], v[v.len() * 9 / 10])
            };
            let (g, c, i) = (median(&mut gaps), median(&mut calls), median(&mut idle));
            println!("{way:<56} between two on the GPU {:6.1} us (90%: {:6.1}); the CPU's call {:6.1} ({:6.1}); to a queue at rest, the call to the GPU's begin seen {:6.1} ({:6.1})", g.0, g.1, c.0, c.1, i.0, i.1);
        }
    }
}

/// What a short kernel waits for before its work (`kbench firsts`): one of 20 workgroups as a written pass has hundreds of, with a
/// set of its own and its few numbers in a uniform or written into its code, right behind a read of 32 MiB that leaves none
/// of it in the card's caches, and then once more on the same set. 64 such pairs in a reel, each kernel between two stamps, a barrier
/// by buffer before it.
pub fn firsts() {
    use keyhole_engine::reel::Act;
    let gpu = Gpu::new().expect("a GPU");
    const N: usize = 64;
    let numbers = ["@group(0) @binding(0) var<uniform> p: vec4<u32>;\n", "const p = vec4<u32>(0u, 1u, 0u, 0u);\n"];
    let body = "
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x + p.x;
    if (id.y < p.y) {
        b[at] = a[at] * 0.5 + f32(p.w);
    }
}
";
    let read = "@group(0) @binding(0) var<storage, read> w: array<vec4<u32>>;\n@group(0) @binding(1) var<storage, read_write> s: array<u32>;\n@compute @workgroup_size(256)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {\n    var x = vec4<u32>(0u);\n    for (var i = 0u; i < 32u; i++) {\n        x ^= w[id.x + i * 65536u];\n    }\n    if ((x.x ^ x.y ^ x.z ^ x.w) == 0x9e3779b9u) {\n        s[id.x & 63u] = x.x;\n    }\n}\n";
    let read = gpu.kernel(read, &[]);
    let (big, sink) = (gpu.storage(32 << 20), gpu.storage(256));
    let big = gpu.bind(&read, &[&big, &sink]);
    let stamps = gpu.stamps(4 * N as u32);
    for (way, numbers) in ["its numbers in a uniform", "its numbers in its code"].into_iter().zip(numbers) {
        let first = 1 - (way == "its numbers in its code") as usize;
        let source = format!("{numbers}@group(0) @binding({first}) var<storage, read> a: array<f32>;\n@group(0) @binding({}) var<storage, read_write> b: array<f32>;\n{body}", first + 1);
        let kernel = gpu.kernel(&source, &[]);
        let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&params, 0, &k::pos(0, 1));
        let own: Vec<(Buffer, Buffer)> = (0..N).map(|_| (gpu.weights(&vec![0u8; 1280 * 4]), gpu.weights(&vec![0u8; 1280 * 4]))).collect();
        let binds: Vec<BindGroup> = own.iter().map(|(a, b)| gpu.bind(&kernel, &if first == 1 { vec![&params, a, b] } else { vec![a, b] })).collect();
        // wgpu sees every buffer used before a reel uses it.
        let mut enc = encoder(&gpu);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            keyhole_engine::gpu::run(&mut pass, &read, &big, (256, 1));
            binds.iter().for_each(|bind| keyhole_engine::gpu::run(&mut pass, &kernel, bind, (20, 1)));
        }
        gpu.queue.submit([enc.finish()]);
        gpu.wait();
        let mut acts = vec![];
        for (i, bind) in binds.iter().enumerate() {
            acts.extend([Act::After, Act::Run(read.clone(), big.clone(), [256, 1, 1])]);
            for again in 0..2 {
                let at = 4 * i as u32 + 2 * again;
                acts.extend([Act::Signal(gpu.event(), true), Act::Stamp(stamps, at, (at == 0).then_some(4 * N as u32)), Act::Run(kernel.clone(), bind.clone(), [20, 1, 1]), Act::After, Act::Stamp(stamps, at + 1, None)]);
            }
        }
        let Some(reel) = gpu.reel(acts) else { return println!("not measured: this device's functions are not watched") };
        let (mut cold, mut warm) = (vec![], vec![]);
        for _ in 0..20 {
            let mut enc = encoder(&gpu);
            gpu.play(&mut enc, &reel);
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(stamps, 4 * N as u32);
            at.chunks(4).for_each(|t| (cold.push((t[1] - t[0]) as f64 / 1e3), warm.push((t[3] - t[2]) as f64 / 1e3)).0);
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        println!("{way:<26} behind a read of 32 MiB {:.2} us, once more {:.2} us", median(&mut cold), median(&mut warm));
    }
}
