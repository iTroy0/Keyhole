//! The four kernels of NemoChonk-Nano's attention alone (`kbench nemo attention`), by the length of the run, without a model file:
//! made-up projections, keys and values of the real sizes, and rows that choose 2,048 of the positions they see, much the same ones,
//! as a text's do.
//!
//!   kbench nemo attention [ROUNDS] [counts=1,4,1024] [pos=6579] [round=64] [kinds=KIND,..] [try=KIND:FILE@XxYxZ,..] [sets=A+B+C+D,..]
//!   kbench nemo attention dir=DIR [try=..]      the kernels' texts and SPIR-V into a folder, with no GPU
//!
//! It prints a round's time by the card's clock, the median and the best, the kernels in turn: each of the engine's in both its ways
//! (`attention::Way`), then the four one behind another as few rows and as many go, `=` where the second leaves the words that the first
//! does and `!` where it does not. A long run goes through one block's keys a round after another; a short one takes a block a run.
//! Other blocks go before, so that what a kernel reads first is not in the card's cache.
//!
//! KIND is scores, soft, values or join. `try` puts a text from a file beside the engine's, with the workgroups of a round of `N`
//! rows (`N` stands for the rows: 32xNx1, 4x4xN; N/2 for half of them, rounded up). A set is a whole attention: four kernels by name,
//! KIND and KIND.many for the engine's.

use crate::isa::Teller;
use keyhole_engine::gpu::{self, Gpu};
use keyhole_engine::nemo::shape::{Attention, Shape};
use keyhole_engine::nemo_kernels::attention::{self, Way};
use keyhole_engine::nemo_kernels::{Access, Kernel, Pos};
use keyhole_engine::precise;
use keyhole_engine::search::bench::{self, Rng, Stamps};
use std::path::Path;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

const KINDS: [&str; 4] = ["scores", "soft", "values", "join"];
/// The blocks whose keys and values are there, and those of a run that are timed.
const BLOCKS: usize = 16;
const TIMED: usize = 8;

/// `words` words of a buffer from its word `at` on.
fn part(buffer: &Buffer, at: usize, words: usize) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 4 * at as u64, size: std::num::NonZeroU64::new(4 * words as u64) })
}

/// A kernel in the race: its kind, its name, its text and its workgroups for a round of `n` rows.
struct Entry {
    kind: usize,
    name: String,
    text: String,
    access: Vec<Access>,
    groups: Box<dyn Fn(usize) -> bench::Grid>,
}

fn entries(a: Attention, args: &[String]) -> Vec<Entry> {
    let word = |name: &str| args.iter().find_map(|arg| arg.strip_prefix(name)?.strip_prefix('='));
    let mut all = vec![];
    for (way, more) in [(Way::Few, ""), (Way::Many, ".many")] {
        let made: [(Kernel, Box<dyn Fn(usize) -> bench::Grid>); 4] = [
            (attention::scores(a, true, way), Box::new(move |n| way.score_groups(a, n).into())),
            (attention::soft(a, way), Box::new(move |n| way.soft_groups(a, n).into())),
            (attention::values(a, true, way), Box::new(move |n| way.value_groups(a, n).into())),
            (attention::join(a), Box::new(|n| (n as u32, 1, 1))),
        ];
        let made = made.into_iter().enumerate().filter(|(kind, _)| way == Way::Few || *kind < 3);
        all.extend(made.map(|(kind, (k, groups))| Entry { kind, name: format!("{}{more}", KINDS[kind]), text: k.text, access: k.access, groups }));
    }
    let access: Vec<Vec<Access>> = all[..4].iter().map(|e| e.access.clone()).collect();
    for tried in word("try").into_iter().flat_map(|v| v.split(',')) {
        let (kind, rest) = tried.split_once(':').expect("try=KIND:FILE@XxYxZ");
        let (file, grid) = rest.rsplit_once('@').expect("try=KIND:FILE@XxYxZ");
        let kind = KINDS.iter().position(|k| *k == kind).expect("scores, soft, values or join");
        let sides: Vec<String> = grid.split('x').map(str::to_string).collect();
        let side = move |s: &str, n: usize| -> u32 {
            match s.strip_prefix('N') {
                Some("") => n as u32,
                Some(by) => n.div_ceil(by[1..].parse().expect("N/2")) as u32,
                None => s.parse().expect("a count of workgroups"),
            }
        };
        let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}"));
        let name = Path::new(file).file_stem().expect("a file").to_string_lossy().into_owned();
        all.push(Entry { kind, name, text, access: access[kind].clone(), groups: Box::new(move |n| (side(&sides[0], n), side(&sides[1], n), side(&sides[2], n))) });
    }
    all.sort_by_key(|e| e.kind);
    all
}

/// The positions that rows from `first` on choose, [row][top] rising, the row's own among them: those of the greatest numbers, where a
/// position's number is its own and by a part the row's.
fn chosen(a: Attention, first: usize, rows: usize) -> Vec<u32> {
    let mut rng = Rng::new(11);
    let own: Vec<f32> = (0..first + rows).map(|_| rng.unit()).collect();
    let mut all = vec![];
    for r in 0..rows {
        let sees = first + r + 1;
        let mut order: Vec<(f32, u32)> = own[..sees].iter().enumerate().map(|(p, v)| (if p + 1 == sees { f32::MAX } else { v + 0.2 * rng.unit() }, p as u32)).collect();
        order.select_nth_unstable_by(a.top - 1, |x, y| y.0.total_cmp(&x.0));
        let mut row: Vec<u32> = order[..a.top].iter().map(|o| o.1).collect();
        row.sort_unstable();
        all.extend(row);
    }
    all
}

pub fn attention(args: &[String]) {
    let word = |name: &str| args.iter().find_map(|arg| arg.strip_prefix(name)?.strip_prefix('='));
    let a = Shape::nano().attention;
    let all = entries(a, args);
    if let Some(dir) = word("dir") {
        let dir = Path::new(dir);
        std::fs::create_dir_all(dir).expect("the folder");
        for e in &all {
            let name = &e.name;
            let words = precise::spirv(&e.text, &[], true).unwrap_or_else(|why| panic!("{}: {why}", e.name));
            std::fs::write(dir.join(format!("{name}.wgsl")), &e.text).expect("a text");
            std::fs::write(dir.join(format!("{name}.spv")), words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).expect("a kernel's file");
            println!("{name}");
        }
        return;
    }
    let rounds: usize = args.iter().find_map(|a| a.parse().ok()).unwrap_or(9);
    let counts: Vec<usize> = word("counts").unwrap_or("1,4,1024").split(',').map(|c| c.parse().expect("counts=N,N")).collect();
    let end: usize = word("pos").unwrap_or("6579").parse().expect("pos=N");
    let only: Vec<&str> = word("kinds").map_or(KINDS.to_vec(), |v| v.split(',').collect());
    let round: usize = word("round").unwrap_or("64").parse().expect("round=N");
    // What runs in turn: a kernel alone, or a set.
    let mut raced: Vec<Vec<usize>> = (0..all.len()).filter(|&e| only.contains(&KINDS[all[e].kind])).map(|e| vec![e]).collect();
    let singles = raced.len();
    let named = |kind: usize, name: &str| all.iter().position(|e| e.kind == kind && e.name == name).unwrap_or_else(|| panic!("no {} named {name}", KINDS[kind]));
    for more in ["", ".many"] {
        raced.push((0..4).map(|k| named(k, &format!("{}{}", KINDS[k], if k < 3 { more } else { "" }))).collect());
    }
    raced.extend(word("sets").into_iter().flat_map(|v| v.split(',')).map(|set| set.split('+').enumerate().map(|(k, name)| named(k, name)).collect()));
    let most = *counts.iter().max().expect("a count");
    let gpu = Gpu::new().expect("a GPU");

    // Keys and values of the blocks, one behind another; the rest once.
    let stride = (end * a.head * 4) as u64;
    let per_block = |seed: u64| {
        let buffer = gpu.storage(BLOCKS as u64 * stride);
        let numbers = bench::numbers(end * a.head, 1.0, seed);
        (0..BLOCKS as u64).for_each(|b| gpu.load(&buffer, b * stride, gpu::bytes(&numbers)));
        buffer
    };
    let (keys, values) = (per_block(1), per_block(2));
    let wide = bench::input(&gpu, &bench::numbers(most * a.rows(), 1.0, 3));
    let rows = round.min(most);
    let room = |words: usize| gpu.storage(4 * words as u64);
    let (z, t, c, out) = (room(rows * Way::Many.words(a)), room(rows * a.queries), room(rows * a.queries * attention::CLASSES * a.head), room(most * a.inner()));

    let teller = Teller::new();
    println!("{}, rows that end at position {end}", gpu.name);
    let pipes: Vec<ComputePipeline> = all
        .iter()
        .map(|e| {
            let told = teller.as_ref().and_then(|t| t.told(&e.text, &[]).ok()).map(|(_, threads, said)| format!(": {} registers, subgroups of {threads}", said.iter().find(|s| s.0 == "numUsedVgprs").map_or("", |s| &s.1)));
            println!("  {}{}", e.name, told.unwrap_or_default());
            precise::kernel(&gpu, &e.text, &[], &e.access)
        })
        .collect();
    let stamps = Stamps::new(&gpu, 2);
    for &count in &counts {
        let first = end - count;
        assert!(first >= a.top, "rows that choose");
        let numbers = chosen(a, first, count);
        let picks = gpu.weights(&numbers.iter().flat_map(|p| p.to_le_bytes()).collect::<Vec<u8>>());
        let shared = |by: usize| numbers[by * a.top..][..a.top].iter().filter(|p| numbers[..a.top].binary_search(p).is_ok()).count();
        println!("runs of {count}{}", if count > 1 { format!(", of whose rows the second chooses {} and the last {} positions that the first does", shared(1), shared(count - 1)) } else { String::new() });
        let served: Vec<(usize, usize)> = (0..count).step_by(round).map(|r| (r, round.min(count - r))).collect();
        let uniforms: Vec<Buffer> = served
            .iter()
            .map(|&(r, n)| {
                let buffer = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&buffer, 0, &Pos { pos: (first + r) as u32, count: n as u32, copy: 0, to: 0 }.bytes());
                buffer
            })
            .collect();
        // Bind groups by kernel, block and round.
        let bind = |e: usize, block: usize, round: usize| -> BindGroup {
            let (r, n) = served[round];
            let its = part(&picks, r * a.top, n * a.top);
            let pos = uniforms[round].as_entire_binding();
            let bound = match all[e].kind {
                0 => vec![pos, part(&wide, r * a.rows(), n * a.rows()), part(&keys, block * end * a.head, end * a.head), its, z.as_entire_binding()],
                1 => vec![pos, z.as_entire_binding(), t.as_entire_binding()],
                2 => vec![pos, z.as_entire_binding(), part(&values, block * end * a.head, end * a.head), its, c.as_entire_binding()],
                _ => vec![pos, c.as_entire_binding(), t.as_entire_binding(), part(&out, r * a.inner(), n * a.inner())],
            };
            let entries: Vec<_> = bound.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipes[e].get_bind_group_layout(0), entries: &entries })
        };
        let timed = if served.len() > 1 { 1 } else { TIMED };
        let binds: Vec<Vec<Vec<BindGroup>>> = (0..all.len()).map(|e| (0..BLOCKS).map(|b| (0..served.len()).map(|r| bind(e, b, r)).collect()).collect()).collect();
        let (pipes, binds, all, served) = (&pipes, &binds, &all, &served);
        let step = |e: usize, b: usize, r: usize| -> bench::Step<'_> { (&pipes[e], &binds[e][b][r], (all[e].groups)(served[r].1)) };
        let steps = |set: &[usize], blocks: std::ops::Range<usize>| -> Vec<bench::Step<'_>> {
            blocks.flat_map(|b| (0..served.len()).map(move |r| (b, r))).flat_map(|(b, r)| set.iter().map(move |&e| step(e, b, r)).collect::<Vec<_>>()).collect()
        };
        let times = bench::alternation(&gpu, stamps.pool, rounds, raced.len(), |enc, i| bench::pass(enc, &steps(&raced[i], BLOCKS - timed..BLOCKS)), |enc, i| bench::pass(enc, &steps(&raced[i], 0..timed)));

        let say = |name: &str, time: (f64, f64), mark: &str| {
            let by = (timed * served.len()) as f64;
            println!("  {name:<48} {:>9.2} us a round, the best {:>9.2}{mark}", time.0 * 1e6 / by, time.1 * 1e6 / by);
        };
        for (set, time) in raced[..singles].iter().zip(&times) {
            say(&all[set[0]].name, *time, "");
        }
        let mut wanted = None;
        for (set, time) in raced[singles..].iter().zip(&times[singles..]) {
            let got = bench::read_back(&gpu, &steps(set, 0..1), &out, count * a.inner());
            let mark = wanted.as_ref().map_or("", |w| if *w == got { " =" } else { " !" });
            say(&set.iter().map(|&e| all[e].name.as_str()).collect::<Vec<_>>().join(" + "), *time, mark);
            wanted.get_or_insert(got);
        }
    }
}
