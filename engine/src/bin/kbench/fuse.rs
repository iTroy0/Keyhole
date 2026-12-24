//! The tenth pass over the GPU's kernels (results/archive/writing-history.md, "The tenth pass"): fewer
//! dispatches up to the picks at Qwen4-35B-A3B's shapes, each rewrite's time and its bits.
//!
//!   kbench outputs [ROWS]      the output matrix's product for runs of 1 to 8 positions, by the
//!                              kernel of 1, 2, 4 and 8 positions a workgroup: time and bits

use crate::model::{filled, Fill};
use crate::step::timed;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use wgpu::{Buffer, BufferUsages};

/// Words of a buffer, read back.
fn words(gpu: &Gpu, buffer: &Buffer) -> Vec<u32> {
    let staging = gpu.staging(buffer.size());
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    gpu.queue.submit([enc.finish()]);
    let mut out = vec![];
    gpu.read(&[&staging], |_, back| out = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect());
    out
}

/// The output matrix (Q8_0, `rows` rows of 2,048: the vocabulary's 248,320 by default) for a
/// checking run of 1 to 8 positions, by each kernel a short run can take: one row and 1, 2, 4
/// or 8 positions a workgroup, as many workgroups a row as the run needs. ms on the GPU's
/// clock (best and median of 7), and whether each gives the step kernel's words. With `q4`, in
/// Q4_0, as the head's 4-bit file holds its output matrix (65,569 rows with KEYHOLE_HEAD_LIST=65536).
pub fn outputs(rows: usize, q4: bool) {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(2);
    let cols = 2048;
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let (block, name) = if q4 { (18, "Q4_0") } else { (34, "Q8_0") };
    let w = filled(&gpu, rows * cols / 32 * block, Fill::Quant, 1000);
    let x = filled(&gpu, 8 * cols * 4, Fill::Floats(-1.0, 1.0), 1001);
    let y = gpu.storage((8 * rows * 4) as u64);
    let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64)];
    let kernels: Vec<(usize, wgpu::ComputePipeline)> = [1, 2, 4, k::TB].into_iter().map(|t| (t, gpu.kernel(&if q4 { k::q4(1, t) } else { k::q8(1, t) }, &constants))).collect();
    println!("{name} {rows}x{cols}, {:.0} MB: ms a product on the GPU's clock (best, median of 7) by positions a workgroup; BITS where a word differs from the step kernel's", (rows * cols / 32 * block) as f64 / 1e6);
    println!("{:>9} {:>14} {:>14} {:>14} {:>14}", "positions", "1", "2", "4", "8");
    for count in 1..=8usize {
        gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
        let mut line = format!("{count:>9}");
        let mut want = vec![];
        for (t, pipe) in &kernels {
            let bind = gpu.bind(pipe, &[&params, &w, &x, &y]);
            let grid = [count.div_ceil(*t) as u32, 256, rows.div_ceil(256) as u32];
            let run = || {
                timed(&gpu, pool, 7, |enc| {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
                })
            };
            run();
            let got = words(&gpu, &y)[..count * rows].to_vec();
            if *t == 1 {
                want = got.clone();
            }
            let (best, median) = run();
            line += &format!(" {:>14}", format!("{:.3} {:.3}{}", best * 1e3, median * 1e3, if got == want { "" } else { " BITS" }));
        }
        println!("{line}");
    }
}

/// One dispatch of `pipe` on `buffers`, submitted alone.
fn once(gpu: &Gpu, pipe: &wgpu::ComputePipeline, buffers: &[&Buffer], grid: [u32; 3]) {
    let bind = gpu.bind(pipe, buffers);
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
    }
    gpu.queue.submit([enc.finish()]);
}

/// The mixer's low-rank step, up product and output in one kernel (k::mixer_up) against the
/// three kernels it stands for (LOWRANK, the step's product, COMBINE), on random c, n and
/// weights: every word of h and of w_s, for runs of 1 to 8 positions by its kernels of 1 and 2
/// positions a workgroup (qwen4.rs takes that of 1), at Qwen4-35B-A3B's shapes and Flash-Next's, in the formats
/// either model's files have (Q8_0, IQ4_NL, the head's Q4_0), with the inject rows and without.
/// (Of 4 positions a workgroup it gave 471 to 10,166 words other than theirs: results/writing.md.)
pub fn mixer_bits(gpu: &Gpu) -> bool {
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let mut all_same = true;
    // (name, format: 0 Q8_0, 1 IQ4_NL, 2 Q4_0, d, low, inject)
    for (name, format, d, low, inject) in [("Qwen4-35B-A3B Q8_0", 0, 2048usize, 256usize, 4usize), ("Qwen4-35B-A3B output Q8_0", 0, 2048, 256, 0), ("Flash-Next Q8_0", 0, 2560, 320, 4), ("Flash-Next IQ4_NL", 1, 2560, 320, 4), ("Flash-Next output IQ4_NL", 1, 2560, 320, 0), ("Flash-Next head Q4_0", 2, 2560, 320, 4)] {
        let (rows, crow) = (4 * d, low + inject);
        let source = |r: usize, t: usize| match format {
            0 => k::q8(r, t),
            1 => k::iq4(r, t),
            _ => k::q4(r, t),
        };
        let fused = |t: usize| match format {
            0 => k::mixer_up(false, t),
            1 => k::mixer_up(true, t),
            _ => k::q4_0(k::mixer_up(true, t)),
        };
        let block = if format == 0 { 34 } else { 18 };
        let w = filled(gpu, rows * low / 32 * block, Fill::Quant, 1100 + d as u64);
        let step = gpu.kernel(&source(1, 1), &[("ROWS", rows as f64), ("BLOCKS", (low / 32) as f64)]);
        let lowrank = gpu.kernel(&k::lowrank(), &[("LOW", low as f64), ("INJECT", inject as f64), ("ROW", crow as f64)]);
        let combine = gpu.kernel(&k::combine(), &[("D", d as f64)]);
        let constants = [("ROWS", rows as f64), ("BLOCKS", (low / 32) as f64), ("PERIOD", d as f64), ("D", d as f64), ("CROW", crow as f64), ("INJECT", inject as f64)];
        let kernels: Vec<(usize, wgpu::ComputePipeline)> = [1usize, 2].into_iter().map(|t| (t, gpu.kernel(&fused(t), &constants))).collect();
        let max = 8;
        let c = filled(gpu, max * crow * 4, Fill::Floats(-6.0, 6.0), 1200 + d as u64);
        let n = filled(gpu, max * rows * 4, Fill::Floats(-2.0, 2.0), 1300 + d as u64);
        let (a, g) = (gpu.storage((max * low * 4) as u64), gpu.storage((max * rows * 4) as u64));
        for count in [1usize, 2, 3, 4, 5, 7, 8] {
            gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
            let (h, wi) = (gpu.storage((max * d * 4) as u64), gpu.storage((max * 4 * 4) as u64));
            once(gpu, &lowrank, &[&c, &a, &wi], [crow.div_ceil(64) as u32, count as u32, 1]);
            once(gpu, &step, &[&params, &w, &a, &g], [count as u32, 256, rows.div_ceil(256) as u32]);
            once(gpu, &combine, &[&n, &g, &h], [d.div_ceil(64) as u32, count as u32, 1]);
            let (want_h, want_w) = (words(gpu, &h), words(gpu, &wi));
            let mut line = format!("mixer {name}, {count} positions: words of h and w_s other than the three kernels', by 1 and 2 positions a workgroup:");
            for (t, pipe) in &kernels {
                let (h2, w2) = (gpu.storage((max * d * 4) as u64), gpu.storage((max * 4 * 4) as u64));
                once(gpu, pipe, &[&params, &w, &c, &h2, &n, &w2], [count.div_ceil(*t) as u32, 256, d.div_ceil(256) as u32]);
                let (got_h, got_w) = (words(gpu, &h2), words(gpu, &w2));
                let differ = |p: &[u32], q: &[u32], len: usize| p[..len].iter().zip(&q[..len]).filter(|(x, y)| x != y).count();
                let (dh, dw) = (differ(&want_h, &got_h, count * d), differ(&want_w, &got_w, count * inject));
                line += &format!(" {dh} and {dw}");
                all_same &= dh == 0 && dw == 0 && want_h[..count * d].iter().any(|&v| v != 0);
            }
            println!("{line}");
        }
    }
    all_same
}
