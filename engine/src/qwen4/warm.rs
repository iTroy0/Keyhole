//! The cache warm-up (`WarmUp`): a kernel that reads the next layer's weights into the card's cache while the GPU would
//! wait for the CPU.
//!
//! In a layer of which VRAM lacks some of a run's picks, the GPU's own experts are done before the CPU's sum is there, and it
//! waits. The next layer's kernels up to its picks then read some 45 MB of fixed weights from VRAM, which take what their
//! bytes take. A card whose cache holds that much gives them back three times as fast (`Fit`). So where a layer will wait, a
//! kernel beside the last of its experts' reads the next layer's weights, in the order its kernels read them, and they find
//! them in the cache.
//!
//! - **Which layers.** Each decides for itself, on the GPU: its picks are there, and the read returns at once where VRAM has
//!   them all, or where the CPU's part is done before the read begins. So every run has the warm-up, whatever share of the
//!   picks the CPU computes.
//! - **The end of a read.** One that outlasted the wait would make the next layer start late. So the CPU says in a word of RAM
//!   that its part of the layer is done, before it sets its event; one workgroup watches that word and tells the others through
//!   VRAM, and those look before every 32 KiB they read. A read ends some 5 us after the word.
//! - **Which cards.** A load reads a layer's weights twice and takes as much of them as comes back faster the second time, none
//!   on a card without such a cache; and it looks whether a running kernel sees what the CPU writes meanwhile, without which
//!   no read could be ended (`Fit`).
//!
//! It writes nothing that a kernel computes with: every bit is the same whatever it reads.

use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

/// The most of a layer's weights a read takes, in MiB, unless KEYHOLE_WARM=MIB says otherwise; and a chunk of it, what a
/// workgroup reads between two looks at whether it is to stop.
const MIB: u64 = 64;
const CHUNK: u64 = 256 * 8 * 16;
/// The workgroups that read, and one more that watches the CPU's word: 80 have 2.5 MiB under way. 40 read 2.35 us a MiB, 80
/// and 160 some 2.07, and at 160 the watcher looks at the word half as often.
const READERS: u32 = 80;
/// A read of the cache is one that takes at most this share of the time the same bytes take from VRAM; and the workgroups
/// that find it out, enough for the cache's rate: with READERS an RX 7900 GRE took 92% of
/// the time, since that many have no more under way than its memory gives.
const FASTER: f64 = 0.6;
const TESTERS: u32 = 640;

/// The words of a read's plan (`kernel`): the chunks to read; whether it reads although VRAM lacks nothing (`Fit`'s tries);
/// then each buffer's last chunk and one, counted from the first buffer's first.
const PLAN: usize = 64;

pub(super) struct WarmUp {
    pipes: Vec<ComputePipeline>, // [buffers a read binds]
    reads: Vec<Read>,            // [layer]: the read of the next layer's weights
    run: AtomicU32,              // the run under way, as the kernels know it: its first position and one
}

/// A layer's weights read.
struct Read {
    pipe: usize,
    bind: BindGroup,
    word: *mut u32, // in RAM: the last run whose CPU part of the layer is done
    state: Buffer,
}

/// The kernel of a read that binds `sources` buffers. `state`: the run whose CPU part is done, as the watcher saw it; then,
/// counted over every run, the workgroups that ended their part, the reads begun, the chunks read and the reads the CPU's
/// word ended; [6] the run whose read the watcher let begin. Nothing is cleared from run to run, and each read has a `state` and a word of its own: wgpu puts a barrier
/// between two kernels that write the same buffer, and a read would wait for the experts it is to run beside. The words read
/// are xored and written only if they come to one value, so that the compiler keeps the loads.
fn kernel(sources: usize, used: usize) -> String {
    let mut s = format!(
        "{}{}const LANES = 256u;
const LOADS = 8u;
const POLLS = 65536u;
const USED = {used}u;
@group(0) @binding(0) var<storage, read_write> state: array<atomic<u32>, 8>;
@group(0) @binding(1) var<storage, read> plan: array<u32, {PLAN}>;
@group(0) @binding(2) var<storage, read_write> word: array<atomic<u32>>; // in RAM
@group(0) @binding(3) var<storage, read> routed: array<Routed>;
@group(0) @binding(4) var<uniform> pp: Pos;
",
        k::POS, kernels::ROUTED
    );
    for i in 0..sources {
        s += &format!("@group(0) @binding({}) var<storage, read> s{i}: array<vec4<u32>>;\n", 5 + i);
    }
    s += &format!("
var<workgroup> over: u32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let run = pp.pos + 1u;
    var lacking = 0u;
    for (var t = 0u; t < pp.count; t++) {{
        lacking += USED - routed[t].n;
    }}
    if (lacking == 0u && plan[1] == 0u) {{
        return;
    }}
    let readers = groups.x - 1u;
    if (group.x == 0u) {{
        if (lane == 0u) {{
            let ended = (atomicAdd(&state[2], 1u) + 1u) * readers; // what state[1] comes to once every reader of this read has ended
            for (var polls = 0u; polls < POLLS; polls++) {{
                if (atomicLoad(&word[0]) == run) {{
                    atomicStore(&state[0], run);
                    atomicAdd(&state[4], 1u);
                    break;
                }}
                if (polls == 0u) {{
                    atomicStore(&state[6], run);
                }}
                if (i32(atomicLoad(&state[1]) - ended) >= 0) {{
                    break;
                }}
            }}
        }}
        return;
    }}
    // Until the watcher has looked once: where the CPU's part is done already, nothing is read.
    if (lane == 0u) {{
        for (var polls = 0u; polls < POLLS; polls++) {{
            if (atomicLoad(&state[6]) == run || atomicLoad(&state[0]) == run) {{
                break;
            }}
        }}
        over = select(0u, 1u, atomicLoad(&state[0]) == run);
    }}
    let none = workgroupUniformLoad(&over) == 1u;
    let all = plan[{sources}u + 1u];
    var acc = vec4<u32>(0u);
    var chunks = 0u;
    for (var next = select(group.x - 1u, plan[0], none); next < plan[0]; next += readers) {{
        let c = next % all;
");
    for i in 0..sources {
        let first = if i == 0 { "0u".to_string() } else { format!("plan[{}]", 1 + i) };
        let open = if i == 0 { "        if" } else { " else if" };
        s += &format!("{open} (c < plan[{}]) {{\n            let at = (c - {first}) * LANES * LOADS + lane;\n            for (var k = 0u; k < LOADS; k++) {{\n                let j = at + k * LANES;\n                if (j < arrayLength(&s{i})) {{\n                    acc ^= s{i}[j];\n                }}\n            }}\n        }}", 2 + i);
    }
    s += "
        chunks++;
        workgroupBarrier();
        if (lane == 0u) {
            over = select(0u, 1u, atomicLoad(&state[0]) == run);
        }
        if (workgroupUniformLoad(&over) == 1u) {
            break;
        }
    }
    if (all(acc == vec4<u32>(0x9e3779b9u))) {
        atomicStore(&state[5], acc.x);
    }
    workgroupBarrier();
    if (lane == 0u) {
        atomicAdd(&state[3], chunks);
        atomicAdd(&state[1], 1u);
    }
}
";
    s
}

// Safety: a word is written only by the run's own thread (`done`); the thread that makes the next runs'
// commands meanwhile (`Qwen4::step_inner`) only records them (`beside`), which reads the pipelines and bind groups alone.
unsafe impl Sync for WarmUp {}
unsafe impl Send for WarmUp {}

/// What a load found of the card (`WarmUp::fit`).
enum Fit {
    /// So many chunks of a layer's weights, whose second read took this share of the first's time.
    Chunks(u32, f64),
    /// Even a quarter of a layer's weights is read again no faster: the share of the time.
    NoCache(f64),
    /// A running kernel does not see what the CPU writes.
    Unseen,
}

/// A read's plan (`kernel`): at most `most` chunks of `sources`; `always`: also where VRAM lacks no pick.
fn plan(sources: &[Buffer], most: u32, always: bool) -> [u32; PLAN] {
    let mut plan = [0; PLAN];
    let mut end = 0;
    assert!(sources.len() + 2 <= PLAN, "a layer's weights in more buffers than a read's plan holds");
    for (i, b) in sources.iter().enumerate() {
        end += b.size().div_ceil(CHUNK) as u32;
        plan[2 + i] = end;
    }
    (plan[0], plan[1]) = (most.min(end), always as u32);
    plan
}

impl WarmUp {
    /// The warm-up of a model whose layers' kernels up to the picks read `weights` ([layer]: its buffers in the order the
    /// kernels read them), with the picks in `routed` and the run in `params`. `asked`: KEYHOLE_WARM's MiB a layer, taken
    /// without a look at the card. None where the card gains nothing from it.
    pub(super) fn new(gpu: &Gpu, weights: &[Vec<Buffer>], asked: Option<u64>, routed: &Buffer, params: &Buffer, used: usize) -> Option<WarmUp> {
        let most = weights.iter().map(|w| w.len()).max().filter(|_| weights.len() > 5 && asked != Some(0))?;
        let pipes: Vec<ComputePipeline> = (0..=most).map(|n| gpu.kernel(&kernel(n, used), &[])).collect();
        let read = |sources: &[Buffer], plan: [u32; PLAN]| -> Read {
            let (word, at) = gpu.host_word(256);
            // Safety: the buffer's first word, mapped for the program's life; no kernel reads it yet.
            unsafe { (at as *mut u32).write_volatile(0) };
            let (pipe, state, plan) = (sources.len(), gpu.storage(32), gpu.weights(&plan.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()));
            let own = [state.as_entire_binding(), plan.as_entire_binding(), word.as_entire_binding(), routed.as_entire_binding(), params.as_entire_binding()];
            let weights = sources.iter().map(|b| wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: 0, size: wgpu::BufferSize::new(b.size() / 16 * 16) }));
            let entries: Vec<_> = own.into_iter().chain(weights).enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[pipe].get_bind_group_layout(0), entries: &entries });
            Read { pipe, bind, word: at as *mut u32, state }
        };
        let chunks = match asked {
            Some(mib) => (mib << 20).div_ceil(CHUNK) as u32,
            None => {
                let fit = WarmUp::fit(gpu, &pipes, weights, &read);
                match fit {
                    Fit::Chunks(chunks, share) => println!("  while the GPU waits for the CPU, the next layer's weights into the card's cache: up to {:.0} MiB of them, which it gives back in {:.0}% of the time (KEYHOLE_WARM=0: none)", (chunks as u64 * CHUNK) as f64 / (1 << 20) as f64, 1e2 * share),
                    Fit::NoCache(share) => println!("  the next layer's weights are not read ahead while the GPU waits for the CPU: the card reads them again in {:.0}% of the time (KEYHOLE_WARM)", 1e2 * share),
                    Fit::Unseen => println!("  the next layer's weights are not read ahead while the GPU waits for the CPU: a kernel does not see the CPU's word while it runs (KEYHOLE_WARM)"),
                }
                match fit {
                    Fit::Chunks(chunks, _) => chunks,
                    _ => return None,
                }
            }
        };
        let reads = weights[1..].iter().map(|sources| read(sources, plan(sources, chunks, false))).collect();
        Some(WarmUp { pipes, reads, run: AtomicU32::new(0) })
    }

    /// How much of a layer's weights the card's cache gives back faster than its memory, and whether a kernel sees the CPU's
    /// word while it runs: two submissions, some 2 ms on a card of 576 GB/s.
    fn fit(gpu: &Gpu, pipes: &[ComputePipeline], weights: &[Vec<Buffer>], read: &dyn Fn(&[Buffer], [u32; PLAN]) -> Read) -> Fit {
        let run = |enc: &mut wgpu::CommandEncoder, r: &Read, readers: u32| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipes[r.pipe]);
            pass.set_bind_group(0, &r.bind, &[]);
            pass.dispatch_workgroups(readers + 1, 1, 1);
        };
        // Whole layers between two tries, some 130 MiB: what the cache holds of the try before leaves it.
        let whole = |l: usize| plan(&weights[l], ((MIB << 20) / CHUNK) as u32, true);
        let others: Vec<Read> = (2..5).map(|l| read(&weights[l], whole(l))).collect();
        let full = whole(1)[0];
        let tries: Vec<(u32, Read)> = [4, 3, 2, 1].map(|quarters| (full * quarters / 4, plan(&weights[1], full * quarters / 4, true))).map(|(chunks, plan)| (chunks, read(&weights[1], plan))).into();
        let clock = gpu.stamps(3 * tries.len() as u32);
        // Twice, the second time with the card's clocks up.
        for _ in 0..2 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            for (i, (_, r)) in tries.iter().enumerate() {
                others.iter().for_each(|r| run(&mut enc, r, TESTERS));
                for j in 0..3 {
                    gpu.barrier(&mut enc); // the reads one after another: they share nothing that would order them
                    gpu.stamp(&mut enc, clock, (3 * i + j) as u32, (i + j == 0).then_some(3 * tries.len() as u32));
                    if j < 2 {
                        run(&mut enc, r, TESTERS);
                    }
                }
            }
            gpu.submit([enc.finish()]);
            gpu.device.poll(wgpu::Maintain::Wait);
        }
        let at = gpu.stamped(clock, 3 * tries.len() as u32);
        let share = |i: usize| (at[3 * i + 2] - at[3 * i + 1]) as f64 / (at[3 * i + 1] - at[3 * i]).max(1) as f64;
        let Some(i) = (0..tries.len()).find(|&i| share(i) <= FASTER) else {
            return Fit::NoCache(share(tries.len() - 1));
        };
        // A read of 16 times a layer's weights, that the CPU ends once it has begun: it has then read them all only where its
        // watcher saw nothing.
        let mut long = plan(&weights[1], full, true);
        long[0] = 16 * full;
        let (r, begun, back) = (read(&weights[1], long), gpu.event(), gpu.staging(32));
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        run(&mut enc, &others[0], READERS);
        gpu.kernels_done(&mut enc, begun);
        run(&mut enc, &r, READERS);
        enc.copy_buffer_to_buffer(&r.state, 0, &back, 0, 32);
        gpu.submit([enc.finish()]);
        gpu.wait_for_gpu(begun);
        // A word that is there before the read's first look says nothing: some 50 us of the read's 16 layers go by first.
        let now = std::time::Instant::now();
        while now.elapsed().as_micros() < 50 {
            std::hint::spin_loop();
        }
        // Safety: the read's word; no run has begun, so `params` is zeros and the kernel's run is 1.
        unsafe { r.word.write_volatile(1) };
        let mut seen = false;
        gpu.read(&[&back], |_, words| seen = u32::from_le_bytes(words[12..16].try_into().unwrap()) < long[0]);
        match seen {
            true => Fit::Chunks(tries[i].0, share(i)),
            false => Fit::Unseen,
        }
    }

    /// The read of layer `l + 1`'s weights into the compute pass of layer `l`'s VRAM experts, behind the last of their
    /// kernels, none of which writes what it reads: beside them.
    pub(super) fn beside(&self, pass: &mut wgpu::ComputePass, l: usize) {
        if let Some((pipe, bind, [x, y, z])) = self.call(l) {
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups(x, y, z);
        }
    }

    /// Layer `l`'s read: its kernel, its bindings, its workgroups. None for the last layer.
    pub(super) fn call(&self, l: usize) -> Option<(&ComputePipeline, &BindGroup, [u32; 3])> {
        self.reads.get(l).map(|r| (&self.pipes[r.pipe], &r.bind, [READERS + 1, 1, 1]))
    }

    /// Before the first submission of a run at `pos`.
    pub(super) fn begin(&self, pos: usize) {
        self.run.store(pos as u32 + 1, Ordering::Relaxed);
    }

    /// The CPU's part of layer `l` is done, before its event is set: the read of the next layer's weights ends.
    pub(super) fn done(&self, l: usize) {
        if let Some(r) = self.reads.get(l) {
            // Safety: a word of RAM mapped for the program's life, which the GPU only reads.
            unsafe { r.word.write_volatile(self.run.load(Ordering::Relaxed)) };
        }
    }

    /// For a load's account (KEYHOLE_TIMES): what the reads were, since the load.
    pub(super) fn said(&self, gpu: &Gpu) -> String {
        let staging = gpu.staging(32 * self.reads.len() as u64);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.reads.iter().enumerate().for_each(|(l, r)| enc.copy_buffer_to_buffer(&r.state, 0, &staging, 32 * l as u64, 32));
        gpu.submit([enc.finish()]);
        let mut words = vec![];
        gpu.read(&[&staging], |_, back| words.extend(back.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap()) as f64)));
        let sum = |i: usize| words.chunks_exact(8).map(|w| w[i]).sum::<f64>();
        let reads = sum(2).max(1.0);
        format!("the next layer's weights read into the card's cache {:.0} times since the load, {:.1} MiB a time, {:.0}% of them ended by the CPU's word", sum(2), sum(3) * CHUNK as f64 / (1 << 20) as f64 / reads, 1e2 * sum(4) / reads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A read where VRAM lacks a pick takes the plan's chunks and ends by itself; where the CPU's part is done it takes none; and
    /// where VRAM lacks nothing it does not begin.
    #[test]
    fn a_read_begins_only_where_a_layer_will_wait() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        let words = |values: &[u32]| values.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        // Six layers of two buffers, 5 and 3 chunks; the first of the second layer ends inside its last chunk.
        let weights: Vec<Vec<Buffer>> = (0..6).map(|_| [5 * CHUNK - 64, 3 * CHUNK].map(|n| gpu.weights(&vec![7; n as usize])).to_vec()).collect();
        let (used, params) = (4, gpu.weights(&k::pos(99, 2)));
        let params = {
            let uniform = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
            drop(params);
            gpu.queue.write_buffer(&uniform, 0, &k::pos(99, 2));
            uniform
        };
        // Two positions of four picks: VRAM holds all of the first's and three of the second's.
        let routed = |second: usize| [kernels::routed(&[1, 2, 3, 4], &[0.25; 4]), kernels::routed(&[1, 2, 3, 4][..second], &vec![0.25; second])].concat();
        let picks = gpu.weights(&routed(3));
        let warm = WarmUp::new(&gpu, &weights, Some(64), &picks, &params, used).expect("asked for");
        let read = |layer: usize| -> Vec<u32> {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            warm.beside(&mut enc.begin_compute_pass(&Default::default()), layer);
            let (back, mut got) = (gpu.staging(32), vec![]);
            enc.copy_buffer_to_buffer(&warm.reads[layer].state, 0, &back, 0, 32);
            gpu.submit([enc.finish()]);
            gpu.read(&[&back], |_, b| got = b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect());
            got
        };
        // [1]: the workgroups that ended, [2]: the reads begun, [3]: the chunks read, [4]: those the CPU's word ended.
        assert_eq!(read(0)[1..5], [READERS, 1, 8, 0], "every chunk, and its end without a word");
        warm.begin(99);
        warm.done(1);
        assert_eq!(read(1)[1..5], [READERS, 1, 0, 1], "the CPU was done before it began");
        gpu.queue.write_buffer(&picks, 0, &routed(4));
        assert_eq!(read(2)[1..5], [0; 4], "nothing to wait for");
        assert!(warm.call(5).is_none(), "the last layer has no next");
        assert!(WarmUp::new(&gpu, &weights, Some(0), &picks, &params, used).is_none());
        assert_eq!(words(&plan(&weights[0], 6, true)[..4]), words(&[6, 1, 5, 8]));
    }
}
