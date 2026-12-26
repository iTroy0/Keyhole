//! Every kernel that a load of one of NemoChonk-Nano's files makes (`kbench nemo kernels`), from the file's header alone: their SPIR-V into
//! a folder, for the compiler of a card that is not here, or how long this card's driver takes over each.
//!
//!   kbench nemo kernels FILE dir=DIR [ctx=N] [rows=N]    NUMBER.spv for each, and index.tsv: number, name; no GPU
//!   kbench nemo kernels FILE time [fresh] [ctx=N]        seconds a kernel, the slowest first, eight at a time as a load makes them
//!
//! The kernels are those of a load with the drafting head and the default shapes. With KEYHOLE_UNROLL=1 their loops are written out, as for
//! a driver that computes arrays that loops index wrong (`keyhole_engine::unroll`). results/cards.md has what came of it.

use keyhole_engine::gpu::Gpu;
use keyhole_engine::nemo::plan::{Kernels, Sizes};
use keyhole_engine::nemo::shape::Shape;
use keyhole_engine::nemo_kernels::Access;
use keyhole_engine::nemo_kernels::products::Weights;
use keyhole_engine::{gguf, precise, unroll};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

/// The model of a file's header, with its drafting head.
fn shape_of(file: &str) -> Shape {
    let g = gguf::read(Path::new(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
    Shape { head: true, ..Shape::of(&g).unwrap_or_else(|e| panic!("{file}: {e}")) }
}

/// kbench nemo holds FILE vram=GB,GB [ctx=N,N]: by card and context the experts at the load, and those that stay in a full context.
pub fn holds(args: &[String]) {
    let file = args.first().expect("kbench nemo holds FILE vram=GB,GB [ctx=N,N]");
    let list = |name: &str, usual: &str| args.iter().find_map(|a| a.strip_prefix(name)?.strip_prefix('=')).unwrap_or(usual).split(',').map(|v| v.parse::<f64>().expect("a number")).collect::<Vec<_>>();
    let (shape, contexts) = (shape_of(file), list("ctx", "32768,65536,131072,262144"));
    println!("{file}: of {} experts, by the VRAM that a card gives a load, at contexts of {contexts:?} positions, held at the load and in a full context", shape.stages.len() * shape.moe.experts);
    for gb in list("vram", "7.6,9.6,11.8,15.7,24.2,32.4") {
        let of = |ctx: &f64| keyhole_engine::nemo::holds(&shape, *ctx as usize, 1e9 * gb).map_or("no load".to_string(), |[load, full]| format!("{load} and {full}"));
        println!("  {gb:5.1} GB: {}", contexts.iter().map(of).collect::<Vec<_>>().join(", "));
    }
}

pub fn kernels(args: &[String]) {
    let word = |name: &str| args.iter().find_map(|a| a.strip_prefix(name)?.strip_prefix('=').map(str::to_string));
    let number = |name: &str, usual: usize| word(name).map_or(usual, |v| v.parse().expect("a number"));
    let file = args.first().expect("kbench nemo kernels FILE dir=DIR | time");
    let shape = shape_of(file);
    let (ctx, rows) = (number("ctx", 131_072), number("rows", 1024));
    let sizes = Sizes { ctx, rows, long: rows, long_from: 128, scratch: 48, direct: true, round: 64, chunk: 128, logits: 16, experts: vec![], floats: Weights::Bf16, shapes: Default::default(), list: 1 << 16, seen: 2048, record: false };
    let all = Kernels::of(&shape, &sizes).list;
    if let Some(dir) = word("dir") {
        let dir = Path::new(&dir);
        std::fs::create_dir_all(dir).expect("the folder");
        let written_out = std::env::var_os("KEYHOLE_UNROLL").is_some_and(|v| v == "1");
        let mut index = String::new();
        for (i, k) in all.iter().enumerate() {
            let text = if written_out { unroll::unroll(&k.text, &k.constants) } else { k.text.clone() };
            let words = precise::spirv(&text, &k.constants, true).unwrap_or_else(|e| panic!("{}: {e}", k.name));
            std::fs::write(dir.join(format!("{i:03}.spv")), words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).expect("a kernel's file");
            index += &format!("{i:03}\t{}\n", k.name);
        }
        std::fs::write(dir.join("index.tsv"), index).expect("the index");
        println!("{} kernels in {}{}", all.len(), dir.display(), if written_out { ", their loops written out" } else { "" });
        return;
    }
    // As a load makes them: on eight threads, each taking the next. `name=TEXT`: those whose names have it; `every=N`: one of N;
    // `fresh`: as if the driver had never seen them, which keeps on the drive what it compiled once.
    let only = word("name").unwrap_or_default();
    let all: Vec<_> = all.iter().filter(|k| k.name.contains(&only)).step_by(number("every", 1)).collect();
    let fresh = if args.iter().any(|a| a == "fresh") { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).expect("after 1970").as_nanos() as u32 | 1 } else { 0 };
    let gpu = Gpu::without_units().expect("a GPU");
    let (next, times, began) = (AtomicUsize::new(0), Mutex::new(vec![]), Instant::now());
    std::thread::scope(|scope| {
        for _ in 0..number("threads", 8) {
            scope.spawn(|| {
                while let Some(k) = all.get(next.fetch_add(1, Relaxed)) {
                    let own = Instant::now();
                    if fresh == 0 {
                        precise::kernel(&gpu, &k.text, &k.constants, &k.access);
                    } else {
                        let text = if gpu.unrolled { unroll::unroll(&k.text, &k.constants) } else { k.text.clone() };
                        let mut words = precise::spirv(&text, &k.constants, gpu.keeps_denormals()).unwrap_or_else(|e| panic!("{}: {e}", k.name));
                        words[2] = fresh; // the generator's number, which says nothing to a driver but makes these another module's words
                        gpu.spirv_kernel_reading(&words, &k.access.iter().map(|a| match a {
                            Access::Uniform => wgpu::BufferBindingType::Uniform,
                            a => wgpu::BufferBindingType::Storage { read_only: *a == Access::Read },
                        }).collect::<Vec<_>>());
                    }
                    times.lock().unwrap().push((own.elapsed().as_secs_f64(), k.name.as_str()));
                }
            });
        }
    });
    let mut times = times.into_inner().unwrap();
    times.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("{}: {} kernels made in {:.1} s{}; the slowest:", gpu.name, times.len(), began.elapsed().as_secs_f64(), if gpu.unrolled { ", their loops written out" } else { "" });
    times.iter().take(number("most", 12)).for_each(|(s, name)| println!("  {s:7.2} s  {name}"));
}
