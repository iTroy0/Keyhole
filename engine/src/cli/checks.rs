//! The commands that check a part of the engine against a reference: one expert on the CPU
//! (`check`), the GPU's kernels on the model's own weights (`kernels`), the tokenizer
//! (`tokcheck`), and the chat format (`servecheck`).

use super::tools::sequences;
use keyhole_engine::cpu::{experts, experts_many, q8_row, Many, Work};
use keyhole_engine::mxfp4::Format;
use keyhole_engine::gpu::{bytes, run, Gpu};
use keyhole_engine::json::Json;
use keyhole_engine::server;
use keyhole_engine::store::Store;
use keyhole_engine::tokenizer::Tokenizer;
use keyhole_engine::{gguf, kernels};
use std::fs::File;
use std::io;
use std::path::Path;
use std::time::Instant;

pub fn check(model: &Path, file: &Path, small: Option<&Path>) -> io::Result<()> {
    let bytes = std::fs::read(file)?;
    let word = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
    let mut store = Store::open(model, 256 << 20, small)?;
    let (layer, expert, cols) = (word(0), word(1), store.cols);
    assert_eq!(bytes.len(), 8 + 8 * cols, "{} does not hold one input and one output of {cols} floats", file.display());
    let (x, want) = (gguf::f32s(&bytes[8..8 + 4 * cols]), gguf::f32s(&bytes[8 + 4 * cols..]));
    let id = layer * store.experts as u32 + expert;
    store.get(&[id])?;
    let mut work = Work::new(cols);
    experts(&store, &[id], &x, &mut work);
    let worst = difference(&work.out[0], &want);
    println!("layer {layer} expert {expert}: largest difference from the reference {worst:.2e} of the largest output");
    assert!(worst <= 1e-4, "the engine's expert differs from the reference");
    Ok(())
}

/// The largest difference between two vectors, as a share of the largest value in `want`.
fn difference(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    want.iter().zip(got).fold(0f32, |a, (w, g)| a.max((w - g).abs())) / scale
}

/// Seconds per run of a kernel, best of 3 rounds. `job(i, runs)` submits `runs` runs at once.
/// First many per submission (the GPU never idles and the cost of submitting is spread
/// thin), then one alone, submitted and waited for as a layer's hand-off does.
fn timed(gpu: &Gpu, job: &dyn Fn(usize, usize)) -> (f64, f64) {
    let round = |jobs: usize, runs: usize| {
        let t0 = Instant::now();
        for i in 0..jobs {
            job(i, runs);
            if runs == 1 {
                gpu.wait();
            }
        }
        gpu.wait();
        t0.elapsed().as_secs_f64() / (jobs * runs) as f64
    };
    let best = |jobs: usize, runs: usize| (0..3).map(|_| round(jobs, runs)).fold(f64::INFINITY, f64::min);
    (best(4, 16), best(16, 1))
}

pub fn kernel_checks(model: &Path) -> io::Result<()> {
    let gpu = Gpu::new().map_err(io::Error::other)?;
    println!("{}", gpu.name);
    let g = gguf::read(model)?;
    let n = g.int(".embedding_length") as usize;
    let blocks = n / 32;
    let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.1).sin()).collect();
    let xb = gpu.weights(bytes(&x));
    let encoder = || gpu.device.create_command_encoder(&Default::default());

    // Q8_0: the output matrix (far larger than any cache) and one attention matrix (what a layer's job looks like), if the model has them.
    for name in ["output.weight", "blk.0.attn_q.weight"].into_iter().filter(|name| g.tensors.contains_key(*name)) {
        let raw = g.bytes(&mut File::open(&g.tensors[name].file)?, name, gguf::Q8_0)?;
        let rows = raw.len() / (blocks * 34);
        let mut packed = vec![0; raw.len()];
        kernels::split(&raw, &mut packed, 2, 32);
        let (w, bias, y) = (gpu.weights(&packed), gpu.storage(rows as u64 * 4), gpu.storage(rows as u64 * 4));
        let kernel = gpu.kernel(&kernels::q8(), &[("ROWS", rows as f64), ("BLOCKS", blocks as f64)]);
        let bind = gpu.bind(&kernel, &[&w, &bias, &xb, &y]);
        let job = |_: usize, runs: usize| {
            let mut enc = encoder();
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for _ in 0..runs {
                    run(&mut pass, &kernel, &bind, kernels::groups(rows));
                }
            }
            gpu.submit([enc.finish()]);
        };
        job(0, 1);
        let mut got = vec![0f32; rows];
        gpu.finish(encoder(), &y, &gpu.staging(rows as u64 * 4), &mut got);
        let sample: Vec<usize> = (0..rows).step_by(rows / 500).collect();
        let want: Vec<f32> = sample
            .iter()
            .map(|&r| q8_row(&raw[r * blocks * 34..][..blocks * 34]).iter().zip(&x).map(|(w, x)| *w as f64 * *x as f64).sum::<f64>() as f32)
            .collect();
        let worst = difference(&sample.iter().map(|&r| got[r]).collect::<Vec<_>>(), &want);
        let (bulk, alone) = timed(&gpu, &job);
        println!(
            "Q8_0 {name}, {rows} x {n}: off the CPU by {worst:.1e}; {:.0} us a run = {:.0} GB/s of weights; one alone {:.0} us",
            bulk * 1e6,
            raw.len() as f64 / bulk / 1e9,
            alone * 1e6
        );
        assert!(worst <= 1e-4, "the GPU's Q8_0 product differs from the CPU's");
    }

    let mut store = Store::open(model, 1 << 30, None)?;
    iq4nl_kernels(&gpu, &mut store, &x, &xb)?;
    cpu_experts(&mut store, &x)
}

/// The CPU's experts as a layer runs them, `used` at a time from RAM, over 64 experts (or all
/// the model's) so that they come from RAM and not from the cache: alone, and each with eight
/// inputs (`experts_many`, as a batch).
fn cpu_experts(store: &mut Store, x: &[f32]) -> io::Result<()> {
    let count = 64usize.min(store.layers * store.experts);
    let ids: Vec<u32> = (0..count as u32).collect();
    store.get(&ids)?;
    let (used, one) = (store.per_token, 3 * store.matrix_bytes());
    let mut work = Work::new(store.cols);
    let mut many = Many::default();
    let xs: Vec<f32> = (0..8).flat_map(|_| x.iter().copied()).collect();
    let mut best = [f64::INFINITY; 2];
    for _ in 0..3 {
        for (i, best) in best.iter_mut().enumerate() {
            let t0 = Instant::now();
            let runs = 64;
            for r in 0..runs {
                let now: Vec<u32> = (0..used).map(|j| ids[(r * used + j) % count]).collect();
                match i {
                    0 => experts(store, &now, x, &mut work),
                    _ => experts_many(store, &now.iter().map(|&id| (id, (0..8).collect())).collect::<Vec<_>>(), &xs, &mut many),
                }
            }
            *best = best.min(t0.elapsed().as_secs_f64() / runs as f64);
        }
    }
    // The last runs of both took the same experts, and every input of the batch is x: each pair is `experts`' output to the bit.
    let n = store.cols;
    let same = (0..used * 8).all(|k| many.out[k * n..][..n].iter().zip(&work.out[k / 8][..n]).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(same, "experts_many differs from experts");
    println!(
        "CPU, {used} experts a run of {count}: {:.0} us a run = {:.1} GB/s of weights; with 8 inputs each {:.0} us = {:.1} GB/s",
        best[0] * 1e6,
        (used * one) as f64 / best[0] / 1e9,
        best[1] * 1e6,
        (used * one) as f64 / best[1] / 1e9
    );
    Ok(())
}

/// The IQ4_NL expert kernels, or the Q8_0 ones of qwen4exp's 8-bit file: `used` experts a run of
/// 64 in VRAM (where the file has fewer, each again in several places, so that the timing still
/// reads VRAM and not a cache).
fn iq4nl_kernels(gpu: &Gpu, store: &mut Store, x: &[f32], xb: &wgpu::Buffer) -> io::Result<()> {
    use wgpu::BufferUsages as U;
    let (n, ff, used, one) = (store.cols, store.ff, store.per_token, store.expert_bytes());
    let (count, total) = (64, store.layers * store.experts);
    let hot = gpu.storage((count * one) as u64);
    let mut packed = vec![0u8; one];
    for slot in 0..count {
        let id = (slot % total) as u32;
        store.get(&[id])?;
        kernels::pack_expert(store, id, &mut packed);
        gpu.load(&hot, (slot * one) as u64, &packed);
    }
    let weights: Vec<f32> = (0..used).map(|j| (used - j) as f32 / (used * (used + 1) / 2) as f32).collect();
    let slots = |i: usize| -> Vec<u32> { (0..used).map(|j| ((i * used + j) % count) as u32).collect() };
    let mut want = vec![0f32; n];
    let mut work = Work::new(n);
    for (&slot, w) in slots(0).iter().zip(&weights) {
        let id = slot % total as u32;
        store.get(&[id])?;
        experts(store, &[id], x, &mut work);
        want.iter_mut().zip(&work.out[0]).for_each(|(a, o)| *a += w * o);
    }
    let (params, act, mix) = (gpu.buffer(112, U::UNIFORM | U::COPY_DST), gpu.storage((used * ff * 4) as u64), gpu.storage(n as u64 * 4));
    let consts = [("COLS", n as f64), ("FF", ff as f64)];
    let (gate_up, down) = match store.format {
        Format::Q8 => (gpu.kernel(&kernels::gate_up_q8(), &consts), gpu.kernel(&kernels::down_q8(), &consts)),
        _ => (gpu.kernel(&kernels::gate_up_iq4nl(), &consts), gpu.kernel(&kernels::down_iq4nl(), &consts)),
    };
    let (bind_in, bind_out) = (gpu.bind(&gate_up, &[&params, &hot, xb, &act]), gpu.bind(&down, &[&params, &hot, &act, &mix]));
    let encoder = || gpu.device.create_command_encoder(&Default::default());
    let rows = kernels::NL_ROWS;
    let job = |i: usize, runs: usize| {
        gpu.queue.write_buffer(&params, 0, &kernels::routed(&slots(i), &weights));
        let mut enc = encoder();
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for _ in 0..runs {
                run(&mut pass, &gate_up, &bind_in, ((ff / rows) as u32, used as u32));
                run(&mut pass, &down, &bind_out, ((n / rows) as u32, 1));
            }
        }
        gpu.submit([enc.finish()]);
    };
    job(0, 1);
    let mut got = vec![0f32; n];
    gpu.finish(encoder(), &mix, &gpu.staging(n as u64 * 4), &mut got);
    let worst = difference(&got, &want);
    let (bulk, alone) = timed(gpu, &job);
    println!(
        "{}, {used} experts a run: off the CPU by {worst:.1e}; {:.0} us a run = {:.0} GB/s of weights; one alone {:.0} us",
        if store.format == Format::Q8 { "Q8_0" } else { "IQ4_NL" },
        bulk * 1e6,
        (used * one) as f64 / bulk / 1e9,
        alone * 1e6
    );
    assert!(worst <= 1e-4, "the GPU's experts differ from the CPU's");
    Ok(())
}

/// For each recorded text (the fixture's, lab/qwenfixture.py): does the tokenizer, given the
/// text, give the recorded tokens? Fails if not all do.
pub fn tokcheck(model: &Path, files: &[String]) -> io::Result<()> {
    let g = gguf::read(model)?;
    let tok = Tokenizer::new(&g);
    let (mut all, mut same) = (0, 0);
    for file in files {
        let (mut n, mut ok, mut first) = (0, 0, None);
        for (i, want) in sequences(Path::new(file))?.iter().enumerate() {
            let text = gguf::text(&g.tokens, want);
            let got = tok.encode(&text);
            n += 1;
            if got == *want {
                ok += 1;
            } else if first.is_none() {
                let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                let show = |t: &[u32]| format!("{:?}", gguf::text(&g.tokens, &t[at.saturating_sub(3)..(at + 3).min(t.len())]));
                first = Some(format!("prompt {i}, {} tokens recorded and {} made, first difference at token {at}: recorded {} {:?}, made {} {:?}", want.len(), got.len(), show(want), &want[at.min(want.len())..(at + 3).min(want.len())], show(&got), &got[at.min(got.len())..(at + 3).min(got.len())]));
            }
        }
        println!("{file}: {ok} of {n} prompts give the recorded tokens");
        if let Some(f) = first {
            println!("  first mismatch: {f}");
        }
        (all, same) = (all + n, same + ok);
    }
    println!("{same} of {all} prompts give the recorded tokens");
    if same < all {
        std::process::exit(1);
    }
    Ok(())
}

/// Where two token sequences first differ, with the text there.
fn difference_in(vocab: &[String], got: &[u32], want: &[u32]) -> String {
    let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
    let show = |t: &[u32]| format!("{:?}", gguf::text(vocab, &t[at.saturating_sub(8).min(t.len())..(at + 8).min(t.len())]));
    format!("{} tokens made, {} wanted, first difference at token {at}: made {}, wanted {}", got.len(), want.len(), show(got), show(want))
}

/// Do the chat-completions requests in `requests` (lab/qwenfixture.py) render, as `engine serve` renders them in
/// the model's chat format, into the tokens recorded: those llama.cpp's server gave (Qwen's), or those of the text that
/// the file's own template makes in Jinja2 (NemoChonk-Nano's)? Fails if not all do. The requests are rendered
/// as `serve --vision` renders them: their pictures are looked at and stand as the template writes them
/// (`server::prompt_seen`); a request without one renders as before.
pub fn servecheck(model: &Path, requests: &Path, tokens: &Path) -> io::Result<()> {
    let g = gguf::read(model)?;
    let (tok, format) = (Tokenizer::new(&g), server::Format::of(&g).map_err(io::Error::other)?);
    let Json::Array(bodies) = Json::parse(&std::fs::read_to_string(requests)?).map_err(io::Error::other)? else { panic!("{} is not a list of requests", requests.display()) };
    let (mut same, mut all) = (0, 0);
    for (i, (body, want)) in bodies.iter().zip(sequences(tokens)?).enumerate() {
        let got = server::prompt_seen(&tok, format, body).map_err(io::Error::other)?;
        all += 1;
        if got == want {
            same += 1;
        } else {
            println!("request {i}: {}", difference_in(&g.tokens, &got, &want));
        }
    }
    println!("{same} of {all} requests give the recorded tokens");
    if same < all || all != bodies.len() {
        std::process::exit(1);
    }
    Ok(())
}
