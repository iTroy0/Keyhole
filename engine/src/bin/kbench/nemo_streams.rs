//! NemoChonk-Nano's kernel of the residual streams alone (`kbench nemo streams`), in each of its kinds and by the length of the run,
//! without a model file: made-up numbers of the real sizes.
//!
//!   kbench nemo streams [ROUNDS] [counts=1,2,4,1024] [dir=DIR] [beside=DIR]
//!
//! It prints a dispatch's time by the card's clock (the median and the best) and a hash of what it leaves, the streams and the last read.
//! `dir` is a folder that gets the texts, one for each kind; `beside` is such a folder, of another build, whose texts are timed in turn with
//! these. A run's streams are where the dispatch before left them, as in a pass.

use keyhole_engine::gpu::Gpu;
use keyhole_engine::nemo::shape::Shape;
use keyhole_engine::nemo_kernels::Pos;
use keyhole_engine::nemo_kernels::streams::{self, JOINT, Written};
use keyhole_engine::search::bench::{self, Stamps, median};
use wgpu::{Buffer, BufferUsages};

pub fn streams(args: &[String]) {
    let rounds = args.iter().find_map(|a| a.parse().ok()).unwrap_or(9);
    let word = |name: &str| args.iter().find_map(|a| a.strip_prefix(name)?.strip_prefix('='));
    let counts: Vec<usize> = word("counts").unwrap_or("1,2,4,1024").split(',').map(|c| c.parse().expect("counts=N,N")).collect();
    let most = *counts.iter().max().expect("a count");
    let (gpu, shape) = (Gpu::new().expect("a GPU"), Shape::nano());
    let width = shape.width;
    let numbers = |floats: usize, seed: u64| bench::numbers(floats, 1.0, seed);
    let joint = bench::input(&gpu, &numbers(JOINT, 1).iter().map(|v| 0.3 + 0.1 * v.abs().min(1.0)).collect::<Vec<f32>>());
    let norms = [2, 3].map(|seed| bench::input(&gpu, &numbers(width, seed)));
    let left = [4, 5].map(|seed| bench::input(&gpu, &numbers(most * width, seed)));
    let first = numbers(3 * most * width, 6);
    let held = gpu.storage(4 * first.len() as u64);
    let outs = [0, 1].map(|_| gpu.storage((4 * most * width) as u64));
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let stamps = Stamps::new(&gpu, 2);
    println!("{}: streams of {width}", gpu.name);
    for (write, reads) in [(Written::Start, 1), (Written::One, 1), (Written::One, 2), (Written::Two, 1), (Written::Two, 2)] {
        let kernel = streams::streams(width, shape.eps_rms, write, reads);
        let kind = format!("{write:?}-{reads}");
        let mut texts = vec![("", kernel.text.clone())];
        if let Some(dir) = word("dir") {
            std::fs::write(format!("{dir}/{kind}.wgsl"), &kernel.text).expect("the folder");
        }
        if let Some(dir) = word("beside") {
            texts.push((" beside", std::fs::read_to_string(format!("{dir}/{kind}.wgsl")).expect("a folder that `dir` filled")));
        }
        let mut all: Vec<&Buffer> = vec![&pos, &joint];
        all.extend(&norms[..reads]);
        all.extend(&left[..if write == Written::Two { 2 } else { 1 }]);
        all.push(&held);
        all.extend(&outs[..reads]);
        let made: Vec<_> = texts.iter().map(|(_, text)| keyhole_engine::precise::kernel(&gpu, text, &kernel.constants, &kernel.access)).map(|pipe| (gpu.bind(&pipe, &all), pipe)).collect();
        for &count in &counts {
            gpu.queue.write_buffer(&pos, 0, &Pos { count: count as u32, ..Pos::default() }.bytes());
            let used = if count > 128 { 8 } else { 64 };
            let mut times = vec![vec![]; made.len()];
            for round in 0..rounds + 1 {
                for ((bind, pipe), times) in made.iter().zip(&mut times) {
                    let step = (pipe, bind, streams::groups(count).into());
                    let mut enc = gpu.device.create_command_encoder(&Default::default());
                    bench::pass(&mut enc, &[step, step]);
                    gpu.stamp(&mut enc, stamps.pool, 0, Some(2));
                    bench::pass(&mut enc, &vec![step; used]);
                    gpu.stamp(&mut enc, stamps.pool, 1, None);
                    gpu.queue.submit([enc.finish()]);
                    gpu.wait();
                    let at = gpu.stamped(stamps.pool, 2);
                    if round > 0 {
                        times.push((at[1] - at[0]) as f64 / 1e3 / used as f64);
                    }
                }
            }
            for (((name, _), (bind, pipe)), times) in texts.iter().zip(&made).zip(&times) {
                gpu.load(&held, 0, keyhole_engine::gpu::bytes(&first));
                let step = [(pipe, bind, streams::groups(count).into())];
                let mut hash = 0xcbf2_9ce4_8422_2325u64;
                for v in bench::read_back(&gpu, &step, &outs[reads - 1], count * width).into_iter().chain(bench::read_back(&gpu, &[], &held, 3 * count * width)) {
                    hash = (hash ^ v as u64).wrapping_mul(0x100_0000_01b3);
                }
                println!("  {kind:<8} a run of {count:>4}: {:>8.2} us (the median of {rounds}), the best {:>8.2}; hash {hash:016x}{name}", median(times), times.iter().cloned().fold(f64::MAX, f64::min));
            }
        }
    }
}
