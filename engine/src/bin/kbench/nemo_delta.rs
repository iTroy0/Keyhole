//! The DeltaProduct's kernels of NemoChonk-Nano alone (`kbench nemo delta`), by the length of the run, without a model file:
//! made-up projections, taps and states of the real sizes, each block's its own.
//!
//!   kbench nemo delta [ROUNDS] [counts=1,2,4,5,64,1024] [texts=FILE,FILE] [long=FILE,FILE] [dir=DIR]
//!
//! It prints a block's time by the card's clock (the median and the best) in the kernel for short runs (`short`) and in the two for long
//! ones (`long`), taking turns, what the driver says of a kernel's registers, and a hash of the outputs, by which two ways or two
//! builds are held to each other. What a run reads of a state, a window and the taps is not in the card's cache: other blocks went before.
//!
//! `texts` are WGSL files that take the short kernel's place, `long` such that take the place of the long run's walk, each timed beside the
//! engine's own. `dir` is a folder that gets every text, to begin such a file from, and its SPIR-V, for a compiler that shows its machine code.

use crate::isa::Teller;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::nemo::ledger;
use keyhole_engine::nemo::plan::{Buf, Sizes, Tensor};
use keyhole_engine::nemo::shape::Shape;
use keyhole_engine::nemo_kernels::delta::{self, long};
use keyhole_engine::nemo_kernels::products::Weights;
use keyhole_engine::nemo_kernels::{Kernel, Pos};
use keyhole_engine::search::bench::{self, Stamps, median};
use wgpu::{BindGroup, Buffer, BufferUsages};

/// The model's DeltaProduct blocks, which are timed; as many others go before them.
const BLOCKS: usize = 32;
/// Blocks of a run so long that nothing it reads stays in a cache.
const FEW: usize = 2;

/// Block `b`'s stretch of a buffer, its bytes and those from a stretch to the next.
fn part((all, one, stride): &(Buffer, u64, u64), b: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: all, offset: b * stride, size: std::num::NonZeroU64::new(*one) })
}

/// Kernels that run one behind the other, each with its bindings by block and its workgroups for a run of so many positions.
type Way = Vec<(wgpu::ComputePipeline, Vec<BindGroup>, Box<dyn Fn(usize) -> bench::Grid>)>;

pub fn delta(args: &[String]) {
    let rounds = args.iter().find_map(|a| a.parse().ok()).unwrap_or(9);
    let counts: Vec<usize> = args.iter().find_map(|a| a.strip_prefix("counts=")).unwrap_or("1,2,4,5,64,1024").split(',').map(|c| c.parse().expect("counts=N,N")).collect();
    let most = *counts.iter().max().expect("a count");
    let (gpu, shape) = (Gpu::new().expect("a GPU"), Shape::nano());
    let d = shape.delta;
    let sizes = Sizes { ctx: 4096, rows: most, long: most, long_from: 128, scratch: 0, direct: true, round: 64, chunk: 128, logits: 1, experts: ledger::apart(&shape, 1), floats: Weights::Bf16, shapes: Default::default(), list: 0, seen: 0, record: false };
    let block = shape.blocks.iter().position(|b| b.mixer == keyhole_engine::nemo::shape::Mixer::Delta).expect("a DeltaProduct") as u8;
    let bytes = |buf: Buf| ledger::bytes(&shape, &sizes, buf);

    // A buffer with a stretch for each block.
    let of_blocks = |buf: Buf, size: f32, seed: u64| -> (Buffer, u64, u64) {
        let (one, stride) = (bytes(buf), bytes(buf).next_multiple_of(256));
        let all = gpu.storage(2 * BLOCKS as u64 * stride);
        let numbers = bench::numbers(one as usize / 4, size, seed);
        (0..2 * BLOCKS as u64).for_each(|b| gpu.load(&all, b * stride, keyhole_engine::gpu::bytes(&numbers)));
        (all, one, stride)
    };
    let taps = of_blocks(Buf::Weight(block, Tensor::Conv), 0.5, 3);
    let state = of_blocks(Buf::State(block), 0.1, 4);
    let window = of_blocks(Buf::Window(block), 1.0, 5);
    // The decays' `a` lies below 0.
    let own: Vec<f32> = bench::numbers(bytes(Buf::Weight(block, Tensor::Heads)) as usize / 4, 1.0, 6).iter().enumerate().map(|(i, v)| if i < d.heads { -0.1 * v.abs() } else { *v }).collect();
    let (wide, own) = (bench::input(&gpu, &bench::numbers(most * d.rows(), 1.0, 7)), bench::input(&gpu, &own));
    let out = gpu.storage((4 * most * d.inner()) as u64);
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);

    let word = |name: &str| args.iter().find_map(|a| a.strip_prefix(name)?.strip_prefix('='));
    let files = |name: &str| -> Vec<(String, String)> {
        let all = word(name).into_iter().flat_map(|t| t.split(','));
        all.map(|file| (file.rsplit(['/', '\\']).next().unwrap().replace(".wgsl", ""), std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}")))).collect()
    };
    let teller = Teller::new();
    let made = |name: &str, text: &str, of: &Kernel, blocks: Vec<Vec<wgpu::BindingResource>>, groups: Box<dyn Fn(usize) -> bench::Grid>| {
        if let Some(dir) = word("dir") {
            let words = keyhole_engine::precise::spirv(text, &of.constants, true).unwrap_or_else(|e| panic!("{name}: {e}"));
            std::fs::write(format!("{dir}/{name}.spv"), words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).expect("the folder");
            std::fs::write(format!("{dir}/{name}.wgsl"), text).expect("the folder");
        }
        let pipe = keyhole_engine::precise::kernel(&gpu, text, &of.constants, &of.access);
        let binds = blocks
            .into_iter()
            .map(|binds| {
                let entries: Vec<_> = binds.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries })
            })
            .collect();
        let told = teller.as_ref().and_then(|t| t.told(text, &of.constants).ok()).map(|(ms, _, said)| format!("{} registers, compiled in {ms:.0} ms", said.iter().find(|s| s.0 == "numUsedVgprs").map_or("", |s| &s.1)));
        println!("  {name}: {}", told.unwrap_or_default());
        (pipe, binds, groups)
    };
    println!("{}: {} heads of {} by {}", gpu.name, d.heads, d.key, d.value);
    let blocks = 0..2 * BLOCKS as u64;
    let walks = || blocks.clone().map(|b| vec![pos.as_entire_binding(), wide.as_entire_binding(), part(&taps, b), own.as_entire_binding(), part(&state, b), part(&window, b), out.as_entire_binding()]).collect();
    let (short, walk, norms) = (delta::delta(d, shape.eps_rms), long::long(d), long::norms(d, shape.eps_rms));
    // Each way with the shortest run it serves.
    let mut ways: Vec<(String, usize, Way)> = vec![];
    for (name, text) in [("short".to_string(), short.text.clone())].into_iter().chain(files("texts")) {
        let way = vec![made(&name, &text, &short, walks(), Box::new(move |_| delta::groups(d).into()))];
        ways.push((name, 1, way));
    }
    for (name, text) in [("long".to_string(), walk.text.clone())].into_iter().chain(files("long")) {
        let way = vec![
            made(&name, &text, &walk, walks(), Box::new(move |_| long::groups(d).into())),
            made("norms", &norms.text, &norms, blocks.clone().map(|_| vec![pos.as_entire_binding(), own.as_entire_binding(), out.as_entire_binding()]).collect(), Box::new(move |count| long::norm_groups(d, count).into())),
        ];
        ways.push((name, delta::COPIES, way));
    }
    let stamps = Stamps::new(&gpu, 2);
    for count in counts {
        gpu.queue.write_buffer(&pos, 0, &Pos { pos: 0, count: count as u32, copy: 0, to: delta::to(0, count) }.bytes());
        let used = if count > 128 { FEW } else { BLOCKS };
        fn steps(way: &Way, b: usize, count: usize) -> impl Iterator<Item = bench::Step<'_>> {
            way.iter().map(move |(pipe, binds, groups)| (pipe, &binds[b], groups(count)))
        }
        let time = |way: &Way| {
            let run = |enc: &mut wgpu::CommandEncoder, from: usize| bench::pass(enc, &(from..from + used).flat_map(|b| steps(way, b, count)).collect::<Vec<_>>());
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            run(&mut enc, BLOCKS);
            gpu.stamp(&mut enc, stamps.pool, 0, Some(2));
            run(&mut enc, 0);
            gpu.stamp(&mut enc, stamps.pool, 1, None);
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(stamps.pool, 2);
            (at[1] - at[0]) as f64 / 1e3 / used as f64
        };
        let these: Vec<&(String, usize, Way)> = ways.iter().filter(|way| count >= way.1).collect();
        let mut times = vec![vec![]; these.len()];
        for round in 0..rounds + 1 {
            for ((.., way), times) in these.iter().zip(&mut times) {
                let time = time(way);
                if round > 0 {
                    times.push(time);
                }
            }
        }
        for ((name, _, way), times) in these.iter().zip(&times) {
            let left = bench::read_back(&gpu, &steps(way, 0, count).collect::<Vec<_>>(), &out, count * d.inner());
            let hash = left.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ *v as u64).wrapping_mul(0x100_0000_01b3));
            println!("  a run of {count:>4}: {:>8.2} us a block (the median of {rounds}), the best {:>8.2}, {:>6.3} a position; the outputs hash to {hash:016x}; {name}", median(times), times.iter().cloned().fold(f64::MAX, f64::min), median(times) / count as f64);
        }
    }
}
