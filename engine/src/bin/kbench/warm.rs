//! Two probes of the GPU's side of a written token; neither changes what the engine computes.
//!
//! The card's cache (`warm`, `warmstep`). Never waiting, the GPU idles some 190 us a layer for the
//! CPU's experts (results/writing.md), and a layer's kernels up to its picks read some 80 MB of
//! fixed weights, more than the card's 64 MiB cache holds. `warm` times a layer's kernels up to its
//! picks as a token runs them, behind the layer before's, its VRAM experts and the upload of the
//! CPU's sum: cold, and with the first 16 to 80 MiB of the layer's weights read first by a plain
//! read, before the VRAM experts or after them. `warmstep` puts that read where the GPU idles in
//! the step as `engine` submits it, the CPU's part of a layer spinning CPU_US.
//!
//! Keys and values once a run (`kvpass`). Past the indexer's budget every position of a run reads
//! the keys and values of its own blocks (ATT_SCORES, ATTEND: a workgroup serves one position) and
//! every block's pooled key (IDX_SCORES: a workgroup serves 64 blocks of one position). This times
//! the indexer's scores and choice and the attention's scores and sums of 12 layers for a run of 1
//! and of 4 positions, the four choosing their blocks on their own or the same blocks, and
//! IDX_SCORES rewritten to read each pooled key once for the run's positions, against its bits.

use crate::model::{build, dispatch, filled, shape, Fill, Rng, BLOCKS, DIM, HEADS, KV, SHORT};
use crate::step::{encoder, step_engine};
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::qwen4_kernels as k;
use wgpu::{BindGroup, Buffer, BufferUsages, CommandEncoder, ComputePipeline};

/// A plain read of every word of its binding, the grid striding through it, a vec4 a load. It
/// writes only if the words' xor is one value, so that the compiler keeps the loads.
const READ: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let threads = groups.x * 256u;
    var acc = vec4<u32>(0u);
    for (var i = id.x; i < arrayLength(&src); i += threads) {
        acc ^= src[i];
    }
    if (all(acc == vec4<u32>(0x9e3779b9u))) {
        out[0] = acc.x;
    }
}
"#;

/// READ's workgroups: 16 a compute unit, the plain read's best shape (`kbench mem`).
const READ_GROUPS: u32 = 1280;

/// READ over the first `bytes` of some buffers in their order: a bind group each, each writing
/// an output of its own, so that no barrier stands between them.
struct Read {
    binds: Vec<BindGroup>,
    bytes: u64,
}

fn plan(gpu: &Gpu, pipe: &ComputePipeline, outs: &[Buffer], bufs: &[Buffer], bytes: u64) -> Read {
    let (mut binds, mut done) = (vec![], 0u64);
    for b in bufs {
        let size = b.size().min(bytes - done) / 256 * 256;
        if size == 0 {
            break;
        }
        let entries = [
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: 0, size: wgpu::BufferSize::new(size) }) },
            wgpu::BindGroupEntry { binding: 1, resource: outs[binds.len()].as_entire_binding() },
        ];
        binds.push(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries }));
        done += size;
    }
    Read { binds, bytes: done }
}

fn record(enc: &mut CommandEncoder, pipe: &ComputePipeline, read: &Read) {
    if read.binds.is_empty() {
        return;
    }
    let mut pass = enc.begin_compute_pass(&Default::default());
    pass.set_pipeline(pipe);
    for b in &read.binds {
        pass.set_bind_group(0, b, &[]);
        pass.dispatch_workgroups(READ_GROUPS, 1, 1);
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Where a variant of `warm` reads the layer's weights first: nowhere, or the first MiB of them
/// before or after the layer before's VRAM experts.
#[derive(Clone, Copy)]
enum Warm {
    Cold,
    Before(usize),
    After(usize),
}

const WARM_MIB: [u64; 5] = [16, 32, 48, 64, 80];

pub fn warm(rounds: usize) {
    let pos = 2000;
    let m = build(4096, 1);
    let gpu = &m.gpu;
    gpu.queue.write_buffer(&m.params, 0, &k::pos(pos, 1));
    let pipe = gpu.kernel(READ, &[]);
    let outs: Vec<Buffer> = (0..16).map(|_| gpu.storage(4)).collect();
    let plans: Vec<Vec<Read>> = (0..shape().layers).map(|l| WARM_MIB.iter().map(|&w| plan(gpu, &pipe, &outs, &m.reads[l], w << 20)).collect()).collect();
    let pool = gpu.stamps(6);
    let rows = (shape().d * 4) as u64;
    // Layer l - 1 up to its picks, its hand-off, [the read], its VRAM experts, [the read], the
    // upload of the CPU's sum, layer l up to its picks: seconds of the read before, the VRAM
    // experts, the read after, the upload, layer l.
    let trial = |l: usize, warm: Warm| -> [f64; 5] {
        let mut enc = encoder(gpu);
        for part in 0..2 {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for j in &m.layers[l - 1][part] {
                dispatch(&mut pass, &m.pipes, j, 1);
            }
        }
        enc.copy_buffer_to_buffer(&m.hm, 0, &m.x_host, 0, rows);
        enc.copy_buffer_to_buffer(&m.picked, 0, &m.x_host, rows, (12 * shape().used) as u64);
        gpu.stamp(&mut enc, pool, 0, Some(6));
        if let Warm::Before(i) = warm {
            record(&mut enc, &pipe, &plans[l][i]);
        }
        gpu.stamp(&mut enc, pool, 1, None);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for j in &m.layers[l - 1][2] {
                dispatch(&mut pass, &m.pipes, j, 1);
            }
        }
        gpu.stamp(&mut enc, pool, 2, None);
        if let Warm::After(i) = warm {
            record(&mut enc, &pipe, &plans[l][i]);
        }
        gpu.stamp(&mut enc, pool, 3, None);
        enc.copy_buffer_to_buffer(&m.cpu_host, 0, &m.cpu_in, 0, rows);
        gpu.stamp(&mut enc, pool, 4, None);
        for part in 0..2 {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for j in &m.layers[l][part] {
                dispatch(&mut pass, &m.pipes, j, 1);
            }
        }
        gpu.stamp(&mut enc, pool, 5, None);
        gpu.queue.submit([enc.finish()]);
        gpu.wait();
        let at = gpu.stamped(pool, 6);
        let s = |a: usize| (at[a + 1] as f64 - at[a] as f64) / 1e9;
        [s(0), s(1), s(2), s(3), s(4)]
    };
    let mut variants = vec![Warm::Cold];
    variants.extend((0..WARM_MIB.len()).map(Warm::Before));
    variants.extend((0..WARM_MIB.len()).map(Warm::After));
    // Layers 2 to 47 in their order, each behind the one before as in a token; the n-gram layer
    // (1) is left out as the one timed. A round takes every variant in turn; the first is not kept.
    let mut got: Vec<Vec<(usize, [f64; 5])>> = vec![vec![]; variants.len()];
    for round in 0..rounds + 1 {
        for (v, &warm) in variants.iter().enumerate() {
            for l in 2..shape().layers {
                let t = trial(l, warm);
                if round > 0 {
                    got[v].push((l, t));
                }
            }
        }
    }
    let attention = |l: usize| l % 4 == 3;
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    println!("a layer up to its picks behind the layer before, its VRAM experts (7 of the 10 picks and the shared expert) and the upload of the CPU's sum, at position {pos}; median us over {rounds} rounds and the layers of each kind (34 linear, 12 attention)");
    println!("the read: READ over the first MiB of the layer's weights in the order its kernels read them (linear layer {:.1} MiB in all, attention {:.1})", mib(plans[2][4].bytes), mib(plans[3][4].bytes));
    println!("{:<22} {:>9} {:>9} {:>8} {:>8} {:>8} {:>10} {:>8} {:>10} {:>8} {:>12}", "variant", "MiB lin", "MiB att", "read", "VRAM ex", "upload", "linear", "saved", "attention", "saved", "token, ms");
    let (mut cold_lin, mut cold_att) = (0.0, 0.0);
    for (v, &warm) in variants.iter().enumerate() {
        let of = |att: bool, i: usize| -> f64 {
            let mut x: Vec<f64> = got[v].iter().filter(|(l, _)| attention(*l) == att).map(|(_, t)| t[i]).collect();
            median(&mut x) * 1e6
        };
        let (name, read_at, w) = match warm {
            Warm::Cold => ("cold".to_string(), None, None),
            Warm::Before(i) => (format!("{} MiB before VRAM", WARM_MIB[i]), Some(0), Some(i)),
            Warm::After(i) => (format!("{} MiB after VRAM", WARM_MIB[i]), Some(2), Some(i)),
        };
        let (lin, att) = (of(false, 4), of(true, 4));
        if v == 0 {
            (cold_lin, cold_att) = (lin, att);
        }
        let read = read_at.map_or(0.0, |i| (of(false, i) * 34.0 + of(true, i) * 12.0) / 46.0);
        let (mb_lin, mb_att) = w.map_or((0.0, 0.0), |i| (mib(plans[2][i].bytes), mib(plans[3][i].bytes)));
        // A token: 36 linear layers and 12 of attention.
        let token = (36.0 * (cold_lin - lin) + 12.0 * (cold_att - att)) / 1e3;
        println!("{name:<22} {mb_lin:>9.1} {mb_att:>9.1} {read:>8.1} {:>8.1} {:>8.1} {lin:>10.1} {:>8.1} {att:>10.1} {:>8.1} {token:>12.3}", of(false, 1), of(false, 3), cold_lin - lin, cold_att - att);
    }

    // What the card's cache gives a product and a plain read: each of 12 linear layers' input
    // matrix (44.8 MB) and output matrix (16.7 MB) after 256 MiB of other reads, then at once again.
    let flush_buf = gpu.storage(256 << 20);
    let flush = plan(gpu, &pipe, &outs, std::slice::from_ref(&flush_buf), 256 << 20);
    let pool6 = gpu.stamps(6);
    let linear: Vec<usize> = (2..shape().layers).filter(|&l| !attention(l)).take(12).collect();
    println!("one matrix after 256 MiB of other reads, then at once again: median us over {rounds} rounds and 12 linear layers (GB/s)");
    println!("{:<44} {:>8} {:>14} {:>14} {:>14} {:>14}", "matrix", "MB", "product", "product again", "read", "read again");
    for (name, job, at) in [("linear: q, k, v, z, b, a Q8_0 16480x2560", 0usize, 2usize), ("linear: out Q8_0 2560x6144", 3, 5)] {
        let mut t: [Vec<f64>; 4] = Default::default();
        for round in 0..rounds + 1 {
            for &l in &linear {
                let one = plan(gpu, &pipe, &outs, std::slice::from_ref(&m.reads[l][at]), u64::MAX);
                let mut enc = encoder(gpu);
                record(&mut enc, &pipe, &flush);
                gpu.stamp(&mut enc, pool6, 0, Some(6));
                for i in 0..2 {
                    dispatch(&mut enc.begin_compute_pass(&Default::default()), &m.pipes, &m.layers[l][1][job], 1);
                    gpu.stamp(&mut enc, pool6, 1 + i, None);
                }
                record(&mut enc, &pipe, &flush);
                gpu.stamp(&mut enc, pool6, 3, None);
                for i in 0..2 {
                    record(&mut enc, &pipe, &one);
                    gpu.stamp(&mut enc, pool6, 4 + i, None);
                }
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                let s = gpu.stamped(pool6, 6);
                if round > 0 {
                    for (i, (a, b)) in [(0, 1), (1, 2), (3, 4), (4, 5)].into_iter().enumerate() {
                        t[i].push((s[b] as f64 - s[a] as f64) / 1e9);
                    }
                }
            }
        }
        let mb = m.reads[linear[0]][at].size() as f64 / 1e6;
        let mut cell = |i: usize| {
            let x = median(&mut t[i]);
            format!("{:.1} ({:.0})", x * 1e6, mb / x / 1e3)
        };
        let cells = [cell(0), cell(1), cell(2), cell(3)];
        println!("{name:<44} {mb:>8.2} {:>14} {:>14} {:>14} {:>14}", cells[0], cells[1], cells[2], cells[3]);
    }
}

/// The step as `engine` submits it, with READ over the first MiB of each next layer's weights
/// where the GPU has done a layer's VRAM experts and waits for the CPU's sum; each size in turn,
/// round after round.
pub fn warm_step(pos: usize, runs: usize, cpu_us: f64) {
    let m = build((pos + 64).max(4096), 1);
    let gpu = &m.gpu;
    let pipe = gpu.kernel(READ, &[]);
    let outs: Vec<Buffer> = (0..16).map(|_| gpu.storage(4)).collect();
    let sizes = [0u64, 16, 32, 48, 64];
    let plans: Vec<Vec<Read>> = (0..shape().layers).map(|l| sizes.iter().map(|&w| plan(gpu, &pipe, &outs, &m.reads[l], w << 20)).collect()).collect();
    let pool = gpu.stamps(3 * shape().layers as u32 + 2);
    let mut rows: Vec<Vec<([f64; 4], f64, f64)>> = vec![vec![]; sizes.len()];
    for run in 0..runs + 2 {
        for (i, row) in rows.iter_mut().enumerate() {
            let idle = |enc: &mut CommandEncoder, l: usize| {
                if l + 1 < shape().layers {
                    record(enc, &pipe, &plans[l + 1][i]);
                }
            };
            let got = step_engine(&m, pos, 1, cpu_us, pool, &idle);
            if run == 0 && i < 3 {
                // `engine POS 1 RUNS CPU_US` prints its first three steps' hashes with no read: the same here says the read leaves every bit alone.
                println!("step {i}, read {} MiB: the logits hash to {:016x}, {} of 248320 finite", sizes[i], got.3 .0, got.3 .1);
            }
            if run >= 2 {
                row.push((got.0, got.1, got.2));
            }
        }
    }
    println!("a step of 1 at position {pos} as qwen4.rs submits it, the CPU's part of a layer {cpu_us:.0} us, {runs} rounds of each size in turn; ms a step, medians: on the GPU's clock up to the picks, shared and VRAM experts, idle until the CPU's sum (the read included), output; on the CPU's, the whole step");
    println!("{:<26} {:>10} {:>10} {:>10} {:>10} {:>10}", "read before each layer", "picks", "VRAM ex", "idle", "output", "step");
    for (i, &w) in sizes.iter().enumerate() {
        let of = |f: &dyn Fn(&([f64; 4], f64, f64)) -> f64| {
            let mut v: Vec<f64> = rows[i].iter().map(f).collect();
            median(&mut v) * 1e3
        };
        let name = if w == 0 { "none".to_string() } else { format!("{w} MiB") };
        println!("{name:<26} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.3}", of(&|r| r.0[0]), of(&|r| r.0[1]), of(&|r| r.0[2]), of(&|r| r.0[3]), of(&|r| r.2));
    }
}

/// Pseudo-random floats in [-1, 1) from each word's index and a seed: the long context's keys,
/// values and pooled keys, made on the GPU.
const FILL: &str = r#"
@group(0) @binding(0) var<storage, read_write> dst: array<f32>;
@group(0) @binding(1) var<uniform> seed: vec4<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let threads = groups.x * 256u;
    for (var i = id.x; i < arrayLength(&dst); i += threads) {
        var h = i * 0x9e3779b9u + seed.x;
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        h *= 0x846ca68bu;
        h ^= h >> 16u;
        dst[i] = f32(h >> 8u) / 8388608.0 - 1.0;
    }
}
"#;

/// IDX_SCORES with each pooled key read once for the run's positions: a thread takes one block
/// for all of them (up to R), and each score is IDX_SCORES's sum in IDX_SCORES's order: over a
/// head's dims k = 0, 1, ..., then max(0, .) over the heads 0 to 3. Dispatch (ROW / 64).
const IDX_SCORES_ONCE: &str = r#"
override BUDGET: u32;
override ROW: u32;
const DIM4 = 32u;
const R = 4u;   // positions of a run a thread takes at most

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> iq: array<vec4<f32>>;       // [position][4][DIM]
@group(0) @binding(2) var<storage, read> pooled: array<vec4<f32>>;   // [block][DIM]
@group(0) @binding(3) var<storage, read_write> scores: array<u32>;   // [position][ROW]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let b = group.x * 64u + lane;
    let last = (pp.pos + pp.count) / 4u; // complete blocks the run's last position sees
    if (last <= BUDGET || b >= last) {
        return;
    }
    var d: array<vec4<f32>, R>; // [position of the run]: its 4 heads' sums
    for (var k = 0u; k < DIM4; k++) {
        let key = pooled[b * DIM4 + k];
        for (var at = 0u; at < R; at++) {
            d[at].x += dot(iq[(at * 4u) * DIM4 + k], key);
            d[at].y += dot(iq[(at * 4u + 1u) * DIM4 + k], key);
            d[at].z += dot(iq[(at * 4u + 2u) * DIM4 + k], key);
            d[at].w += dot(iq[(at * 4u + 3u) * DIM4 + k], key);
        }
    }
    for (var at = 0u; at < R; at++) {
        let blocks = (pp.pos + at + 1u) / 4u;
        if (at < pp.count && blocks > BUDGET && b < blocks) {
            var s = 0.0;
            s += max(d[at].x, 0.0);
            s += max(d[at].y, 0.0);
            s += max(d[at].z, 0.0);
            s += max(d[at].w, 0.0);
            scores[at * ROW + b] = bitcast<u32>(s / sqrt(128.0)) & 0x7fffffffu;
        }
    }
}
"#;

/// IDX_SCORES with a thread taking one block for every position of the run, one position after
/// another, by IDX_SCORES's own loops: the block's pooled key comes from VRAM once, and its reads
/// for the next positions find it in the caches near the compute unit. Dispatch (ROW / 64).
const IDX_SCORES_LOOP: &str = r#"
override BUDGET: u32;
override ROW: u32;
const DIM4 = 32u;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> iq: array<vec4<f32>>;       // [position][4][DIM]
@group(0) @binding(2) var<storage, read> pooled: array<vec4<f32>>;   // [block][DIM]
@group(0) @binding(3) var<storage, read_write> scores: array<u32>;   // [position][ROW]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let b = group.x * 64u + lane;
    for (var at = 0u; at < pp.count; at++) {
        let blocks = (pp.pos + at + 1u) / 4u;
        if (blocks <= BUDGET || b >= blocks) {
            continue;
        }
        var s = 0.0;
        for (var e = 0u; e < 4u; e++) {
            var d = 0.0;
            for (var k = 0u; k < DIM4; k++) {
                d += dot(iq[(at * 4u + e) * DIM4 + k], pooled[b * DIM4 + k]);
            }
            s += max(d, 0.0);
        }
        scores[at * ROW + b] = bitcast<u32>(s / sqrt(128.0)) & 0x7fffffffu;
    }
}
"#;

/// The first `n` words of `b`.
fn words(gpu: &Gpu, b: &Buffer, n: usize) -> Vec<u32> {
    let staging = gpu.staging(n as u64 * 4);
    let mut enc = encoder(gpu);
    enc.copy_buffer_to_buffer(b, 0, &staging, 0, n as u64 * 4);
    gpu.queue.submit([enc.finish()]);
    let mut out = vec![];
    gpu.read(&[&staging], |_, back| out = back.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect());
    out
}

pub fn kv_pass(pos: usize, rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let t0 = std::time::Instant::now();
    let ctx = (pos + SHORT).next_multiple_of(64);
    let (run, layers_n) = (4usize, 12usize);
    let f = |v: usize| v as f64;
    let fill = gpu.kernel(FILL, &[]);
    let mut seed = 0u32;
    let mut random = |floats: usize| -> Buffer {
        seed += 1;
        let b = gpu.storage(floats as u64 * 4);
        let s = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&s, 0, &[seed.to_le_bytes(), [0; 4], [0; 4], [0; 4]].concat());
        let bind = gpu.bind(&fill, &[&b, &s]);
        let mut enc = encoder(&gpu);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&fill);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(READ_GROUPS, 1, 1);
        }
        gpu.queue.submit([enc.finish()]);
        b
    };
    // Each attention layer's keys, values ([position][KV][DIM]) and pooled keys ([block][128]).
    let layers: Vec<[Buffer; 3]> = (0..layers_n).map(|_| [random(ctx * KV * DIM), random(ctx * KV * DIM), random(ctx / 4 * 128)]).collect();
    gpu.wait();
    let mut r = Rng::new(7);
    let ind: Vec<f32> = (0..SHORT * 4 * 128).map(|_| 2.0 * r.unit() - 1.0).collect();
    let same: Vec<f32> = ind[..4 * 128].repeat(SHORT);
    let (iq_ind, iq_same) = (gpu.weights(bytes(&ind)), gpu.weights(bytes(&same)));
    let q = filled(&gpu, SHORT * HEADS * DIM * 4, Fill::Floats(-1.0, 1.0), 31);
    let qkv = filled(&gpu, SHORT * (HEADS + KV) * 2 * DIM * 4, Fill::Floats(-1.0, 1.0), 32);
    let att = gpu.storage((SHORT * HEADS * DIM * 4) as u64);
    let chosen = gpu.storage((SHORT * BLOCKS * 4) as u64);
    let att_scores = gpu.storage((SHORT * HEADS * (4 * BLOCKS + 3) * 4) as u64);
    let row = k::score_row(ctx);
    let (scored, scored_once) = (gpu.storage((SHORT * row * 4) as u64), gpu.storage((SHORT * row * 4) as u64));
    let uniform = |count: usize| {
        let b = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&b, 0, &k::pos(pos, count));
        b
    };
    let (one, four) = (uniform(1), uniform(run));
    let budget = [("BUDGET", f(BLOCKS)), ("ROW", f(row))];
    let p_scores = gpu.kernel(&k::idx_scores(), &budget);
    let p_once = gpu.kernel(&[k::POS, IDX_SCORES_ONCE].concat(), &budget);
    let p_loop = gpu.kernel(&[k::POS, IDX_SCORES_LOOP].concat(), &budget);
    let p_select = gpu.kernel(&k::idx_select(), &budget);
    let attend_constants = [("HEADS", f(HEADS)), ("KV", f(KV)), ("BUDGET", f(BLOCKS)), ("SHORT", f(SHORT))];
    let p_att_scores = gpu.kernel(&k::attend_scores(), &attend_constants[..3]);
    let p_attend = gpu.kernel(&k::attend(), &attend_constants);
    let read = gpu.kernel(READ, &[]);
    let outs: Vec<Buffer> = (0..16).map(|_| gpu.storage(4)).collect();
    let flush_buf = gpu.storage(256 << 20);
    let flush = plan(&gpu, &read, &outs, std::slice::from_ref(&flush_buf), 256 << 20);
    let stamps = 5 * layers_n as u32;
    let pool = gpu.stamps(stamps);
    // The indexer's scores: 0 IDX_SCORES, 1 IDX_SCORES_ONCE, 2 IDX_SCORES_LOOP.
    let variants: [(&str, &Buffer, usize, &Buffer, usize); 5] = [
        ("1 position", &one, 1, &iq_ind, 0),
        ("4, blocks of their own", &four, run, &iq_ind, 0),
        ("4, the same blocks", &four, run, &iq_same, 0),
        ("4, their own, IDX_SCORES_ONCE", &four, run, &iq_ind, 1),
        ("4, their own, IDX_SCORES_LOOP", &four, run, &iq_ind, 2),
    ];
    // One pass of a variant over the 12 layers, each behind 256 MiB of other reads (a token reads
    // three linear layers between two of attention): seconds of each layer's four kernels.
    let pass_of = |v: usize| -> Vec<[f64; 4]> {
        let (_, params, count, iq, scorer) = variants[v];
        let mut enc = encoder(&gpu);
        for (l, [keys, values, pooled]) in layers.iter().enumerate() {
            record(&mut enc, &read, &flush);
            gpu.stamp(&mut enc, pool, 5 * l as u32, (l == 0).then_some(stamps));
            let into = if scorer > 0 { &scored_once } else { &scored };
            let (p, x, y) = [(&p_scores, row / k::IDX_TILE, count as u32), (&p_once, row / 64, 1), (&p_loop, row / 64, 1)][scorer];
            let kernels: [(&ComputePipeline, BindGroup, [u32; 3]); 4] = [
                (p, gpu.bind(p, &[params, iq, pooled, into]), [x as u32, y, 1]),
                (&p_select, gpu.bind(&p_select, &[params, into, &chosen]), [count as u32, 1, 1]),
                (&p_att_scores, gpu.bind(&p_att_scores, &[params, &q, keys, &chosen, &att_scores]), [k::attend_groups(HEADS, KV, BLOCKS) as u32, count as u32, KV as u32]),
                (&p_attend, gpu.bind(&p_attend, &[params, &q, keys, values, &qkv, &att, &chosen, &att_scores]), [HEADS as u32, count as u32, 1]),
            ];
            for (i, (pipe, bind, [x, y, z])) in kernels.iter().enumerate() {
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups(*x, *y, *z);
                }
                gpu.stamp(&mut enc, pool, 5 * l as u32 + 1 + i as u32, None);
            }
        }
        gpu.queue.submit([enc.finish()]);
        gpu.wait();
        let at = gpu.stamped(pool, stamps);
        (0..layers_n).map(|l| [0, 1, 2, 3].map(|i| (at[5 * l + i + 1] as f64 - at[5 * l + i] as f64) / 1e9)).collect()
    };
    // The bits of IDX_SCORES read once against IDX_SCORES's, on the last layer's scores; and of the
    // 512 blocks positions 2 to 4 chose, how many position 1 chose too.
    pass_of(1);
    let (a, own) = (words(&gpu, &scored, run * row), words(&gpu, &chosen, run * BLOCKS));
    let mut against = vec![];
    for v in [3, 4] {
        pass_of(v);
        let b = words(&gpu, &scored_once, run * row);
        let same = words(&gpu, &chosen, run * BLOCKS) == own;
        against.push(match a == b {
            true => format!("{}: the same bits", variants[v].0),
            false => format!("{}: {} words differ, the chosen blocks {}", variants[v].0, a.iter().zip(&b).filter(|(x, y)| x != y).count(), if same { "the same" } else { "not the same" }),
        });
    }
    pass_of(2);
    let alike = words(&gpu, &chosen, run * BLOCKS);
    let shared = |c: &[u32]| -> Vec<usize> {
        let first: std::collections::HashSet<u32> = c[..BLOCKS].iter().copied().collect();
        (1..run).map(|p| c[p * BLOCKS..(p + 1) * BLOCKS].iter().filter(|b| first.contains(b)).count()).collect()
    };
    let blocks = (pos + 1) / 4;
    let n = if blocks > BLOCKS { 4 * BLOCKS + (pos + 1) % 4 } else { pos + 1 };
    println!("a run's attention and indexer at position {pos} (context {ctx}, made in {:.1} s): 12 layers, each after 256 MiB of other reads; per position and layer at least {:.2} MB of pooled keys ({blocks} blocks) and {:.2} MB of keys and values ({n} positions)", t0.elapsed().as_secs_f64(), (blocks * 128 * 4) as f64 / 1e6, (n * KV * DIM * 4 * 2) as f64 / 1e6);
    let written = a.iter().filter(|&&w| w != 0).count();
    println!("against IDX_SCORES on the last layer's {} scores of 4 positions ({written} not 0): {}", a.len(), against.join("; "));
    println!("blocks positions 2 to 4 share with position 1, of {BLOCKS}: on their own {:?}, the same queries {:?}", shared(&own), shared(&alike));
    let mut t: Vec<Vec<[f64; 4]>> = vec![vec![]; variants.len()];
    for round in 0..rounds + 1 {
        for (v, kept) in t.iter_mut().enumerate() {
            let got = pass_of(v);
            if round > 0 {
                kept.push([0, 1, 2, 3].map(|i| got.iter().map(|g| g[i]).sum::<f64>()));
            }
        }
    }
    println!("us a pass of the 12 layers, medians of {rounds} rounds of the variants in turn");
    println!("{:<32} {:>12} {:>12} {:>12} {:>12} {:>10}", "run", "idx scores", "idx choice", "att scores", "att sums", "all four");
    for (v, kept) in t.iter().enumerate() {
        let col = |i: usize| {
            let mut x: Vec<f64> = kept.iter().map(|k| k[i]).collect();
            median(&mut x) * 1e6
        };
        let c = [col(0), col(1), col(2), col(3)];
        let mut all: Vec<f64> = kept.iter().map(|k| k.iter().sum::<f64>()).collect();
        println!("{:<32} {:>12.1} {:>12.1} {:>12.1} {:>12.1} {:>10.1}", variants[v].0, c[0], c[1], c[2], c[3], median(&mut all) * 1e6);
    }
}
