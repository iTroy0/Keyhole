//! The drafting head's products over Q4_0 for a long piece (keyhole_engine::qwen4_kernels::long_q4) against the batch's
//! kernel as built:
//!
//!   kbench headlong [COUNT] [ROUNDS] [SHAPE ...]   at Qwen4-35B-A3B's shapes, on numbers made here, a piece of COUNT
//!                                                  positions (1,024 unless given): the two halves of the head's input
//!                                                  matrix (2,048 rows of 2,048, one for the piece and one for its four
//!                                                  streams), its attention's q, k and v (9,216 rows of 2,048) and a
//!                                                  mixer's up product (8,192 rows of 256). Each SHAPE
//!                                                  (k::LongQ4, "16w8"; with none given, a list of them) is held against
//!                                                  the kernel as built word for word, then all are timed in
//!                                                  alternation: ms (the median of ROUNDS rounds, and the best), T
//!                                                  multiply-adds a second and the registers a thread takes.
//!                                                  SHAPE+CUT+...: with parts of the work left out, to time the
//!                                                  rest (wrong numbers; `without`).

use crate::isa::Teller;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use keyhole_engine::search::bench::{self, Rng, Stamps};
use wgpu::{BufferUsages, CommandEncoder};

const SHAPES: [&str; 8] = ["16w8", "16w8c32", "14w8sc32", "15w8sc32", "16w8sc32", "15w8ac32", "15w8s", "12w8sc32"];

/// A kernel of this form with a part of its work left out: the reads of the `codes`, or of the `inputs` (one vec4 for all), the
/// `decode`, or the reads of the codes from workgroup memory (`held`).
fn without(text: String, cut: &str) -> String {
    match cut {
        "codes" => text.replace("w[row * 64u + part * 8u +", "w[part * 8u +").replace("w[ROWS * 64u + row * 8u + part]", "w[ROWS * 64u + part]"),
        "inputs" => text.replace("x[at + ", "x[(at & zero) + "),
        "decode" => text.replace("vec4<f32>(unpack4xU8(q & 0x0f0f0f0fu)) - 8.0", "vec4<f32>(bitcast<f32>(q), bitcast<f32>(q ^ 1u), bitcast<f32>(q ^ 2u), bitcast<f32>(q ^ 3u))").replace("vec4<f32>(unpack4xU8((q >> 4u) & 0x0f0f0f0fu)) - 8.0", "lo.yzwx"),
        "held" => text.replace("let q = held[(eighth * 8u + k) * 64u + rl];", "let q = bitcast<u32>(first) + rl;").replace("let d = bitcast<f32>(held[(64u + eighth * 2u + k / 4u) * 64u + rl]);", "let d = f32(rl);"),
        _ => panic!("{cut}: codes, inputs, decode or held"),
    }
}

/// kbench headlong [COUNT] [ROUNDS] [SHAPE ...]: see the module's head.
pub fn headlong(count: usize, rounds: usize, asked: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let teller = Teller::new();
    let asked: Vec<&str> = if asked.is_empty() { SHAPES.to_vec() } else { asked.iter().map(|s| s.as_str()).collect() };
    let shapes: Vec<(k::LongQ4, Vec<&str>)> = asked.iter().map(|s| { let mut parts = s.split('+'); (parts.next().unwrap_or_default().parse().unwrap_or_else(|e| panic!("{e}")), parts.collect()) }).collect();
    println!("the head's products over Q4_0, a piece of {count} positions on {}; {rounds} rounds in alternation, the median (the best)", gpu.name);
    let stamps = Stamps::new(&gpu, 2);
    for (what, rows, cols, count) in [("the input matrix, four streams", 2048usize, 2048usize, 4 * count), ("the input matrix, one", 2048, 2048, count), ("the attention's q, k and v", 9216, 2048, count), ("a mixer's up product", 8192, 256, count)] {
        let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&pos, 0, &k::pos(0, count));
        let mut r = Rng::new(rows as u64 + cols as u64);
        // Codes of any bits; scales of both signs around 1 / 64 (0x2000 to 0x27ff, and with the sign).
        let mut packed: Vec<u8> = (0..rows * cols / 16).flat_map(|_| r.next().to_le_bytes()).collect();
        packed.extend((0..(rows * cols / 32).next_multiple_of(2)).flat_map(|_| (0x2000u16 | (r.next() >> 20) as u16 & 0x87ff).to_le_bytes()));
        let w = gpu.weights(&packed);
        let x = bench::input(&gpu, &bench::numbers(count * cols, 1.0, 91));
        let period = k::period(cols / 8);
        let constants = vec![("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
        let shapes: Vec<&(k::LongQ4, Vec<&str>)> = shapes.iter().filter(|s| s.0.staged == 0 || cols == 2048).collect();
        let built = k::batch(k::q4(k::RB, k::TB), rows, cols);
        let sources: Vec<String> = shapes.iter().map(|s| s.1.iter().fold(k::long_q4(cols, s.0), |text, cut| without(text, cut))).collect();
        let mut parts: Vec<(&str, &[(&'static str, f64)])> = vec![(built.as_str(), constants.as_slice())];
        parts.extend(sources.iter().map(|s| (s.as_str(), constants.as_slice())));
        let pipes = bench::compiled(&gpu, &parts);
        let over = |[t, y, z]: [u32; 3]| -> bench::Grid { ((count as u32).div_ceil(t), y, z) };
        let grids: Vec<bench::Grid> = std::iter::once(over([k::TB as u32, 256, k::tiles(rows, period).div_ceil(256) as u32])).chain(shapes.iter().map(|s| over(s.0.grid(rows, period)))).collect();
        let (y, other) = (gpu.storage((count * rows * 4) as u64), gpu.storage((count * rows * 4) as u64));
        let binds: Vec<wgpu::BindGroup> = pipes.iter().enumerate().map(|(i, pipe)| gpu.bind(pipe, &[&pos, &w, &x, if i == 0 { &y } else { &other }])).collect();
        let want = bench::read_back(&gpu, &[(&pipes[0], &binds[0], grids[0])], &y, count * rows);
        assert!(want.iter().any(|&v| v != 0), "the kernel as built wrote nothing");
        let wrong: Vec<usize> = (1..pipes.len())
            .map(|i| {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                enc.clear_buffer(&other, 0, None);
                gpu.queue.submit([enc.finish()]);
                bench::read_back(&gpu, &[(&pipes[i], &binds[i], grids[i])], &other, count * rows).iter().zip(&want).filter(|(got, want)| got != want).count()
            })
            .collect();
        let work = |enc: &mut CommandEncoder, c: usize| bench::pass(enc, &[(&pipes[c], &binds[c], grids[c])]);
        let times = bench::alternation(&gpu, stamps.pool, rounds, pipes.len(), |enc, c| work(enc, c), |enc, c| work(enc, c));
        let rate = |s: f64| (rows * cols * count) as f64 / s / 1e12;
        println!("{what}, {rows} x {cols}, {count} rows of input:");
        println!("  {:<10} {:>7.3} ms ({:.3}), {:>5.2} T a second", "as built", times[0].0 * 1e3, times[0].1 * 1e3, rate(times[0].0));
        for (i, s) in shapes.iter().enumerate() {
            let registers = teller.as_ref().and_then(|t| t.registers(&sources[i], &constants)).map_or(String::new(), |r| format!(", {r} registers"));
            let bits = if wrong[i] == 0 { "every word as built".to_string() } else { format!("{} of {} words OTHERS", wrong[i], count * rows) };
            println!("  {:<10} {:>7.3} ms ({:.3}), {:>5.2} T a second, {:.1}% of as built{registers}; {bits}", [s.0.to_string(), s.1.iter().map(|c| format!("+{c}")).collect()].concat(), times[1 + i].0 * 1e3, times[1 + i].1 * 1e3, rate(times[1 + i].0), 100.0 * times[1 + i].0 / times[0].0);
        }
    }
}
