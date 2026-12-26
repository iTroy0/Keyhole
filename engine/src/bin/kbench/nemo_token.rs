//! A written token of NemoChonk-Nano's on the card, without a model file (`kbench nemo token`): the plan the engine runs, on
//! buffers of their real sizes that hold made-up numbers of real sizes. Weights lie where a trained matrix has them, some 7 of 10
//! picks have a slot in VRAM, and every token's embedding is another, so that the picks spread. The CPU's part of a stage returns
//! after a time given and leaves its rows filled. With `rows=N` it is a run of N positions, as a pass of drafts is or a piece of a prompt.
//!
//!   kbench nemo token [POS] [ROUNDS] [cpu=US] [rows=N] [same=N]
//!
//! First the same tokens (`same`, else 8) go both ways from the same state, and must leave the same bits; it prints a hash of them, by which two
//! builds are held to each other at the model's real sizes. Of a run longer than a pass writes it prints the whole time alone.
//!
//! It prints the whole pass, from its submission until the logits are in RAM, with commands through wgpu and as a reel
//! (`keyhole_engine::reel`), each in turn; what the CPU's own thread spends on it; and by the GPU's clock what each kind of kernel
//! takes and what lies idle before it, and how long a stage's part may take before the GPU waits for it.

use keyhole_engine::gpu::Gpu;
use keyhole_engine::nemo::card::Card;
use keyhole_engine::nemo::exec::{Exec, Hand};
use keyhole_engine::nemo::SHORT;
use keyhole_engine::nemo::ledger;
use keyhole_engine::nemo::plan::{self, Buf, Kernels, Plan, Rows, Run, Sizes, Slice, Step, Tensor};
use keyhole_engine::nemo::shape::Shape;
use keyhole_engine::nemo_kernels::delta::copy_behind;
use keyhole_engine::nemo_kernels::products::Weights;
use keyhole_engine::nemo_kernels::{Access, NONE, host_words};
use keyhole_engine::search::bench::median;
use std::collections::{BTreeMap, HashSet};
use std::io;
use std::time::{Duration, Instant};

/// The most experts a stage has in VRAM at a context of 32,768 on a card of 16 GB.
const SLOTS: usize = 97;
/// Positions a measurement goes through before it begins again at the first: what they see is nearly the same.
const NEAR: usize = 8;

/// Random words, the same every time.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let word = (self.0 >> 32) as u32;
        word ^ word >> 15
    }

    /// A number whose size lies between the two, of either sign where `signs`.
    fn float(&mut self, from: f32, to: f32, signs: bool) -> f32 {
        let word = self.next();
        let v = from + (to - from) * ((word >> 8) as f32 / (1 << 24) as f32);
        if signs && word & 1 == 1 { -v } else { v }
    }

    fn floats(&mut self, bytes: u64, from: f32, to: f32, signs: bool) -> Vec<u8> {
        (0..bytes / 4).flat_map(|_| self.float(from, to, signs).to_le_bytes()).collect()
    }
}

/// 16 MB of random bytes, from which the large matrices take theirs.
struct Pool(Vec<u8>);

impl Pool {
    fn bytes(&self, random: &mut Random, to: &mut Vec<u8>, mut count: usize) {
        while count > 0 {
            let from = random.next() as usize % (self.0.len() / 2);
            let part = count.min(self.0.len() - from);
            to.extend_from_slice(&self.0[from..][..part]);
            count -= part;
        }
    }
}

/// A matrix in its packing whose rows give numbers around 1 from inputs around 1.
fn matrix(random: &mut Random, pool: &Pool, weights: Weights, rows: usize, cols: usize, to: &mut Vec<u8>) {
    let units = rows * cols / 32;
    let size = 1.0 / (cols as f32).sqrt(); // of a weight
    match weights {
        Weights::Q8 => {
            pool.bytes(random, to, 32 * units);
            // A half float a unit: the exponent of size / 74, for the codes' mean size, and random further bits.
            let exponent = ((size / 74.0).log2().floor() as i32 + 15).max(1) as u16;
            to.extend((0..units).flat_map(|_| (exponent << 10 | (random.next() & 1023) as u16).to_le_bytes()));
        }
        Weights::Mxfp4 => {
            pool.bytes(random, to, 16 * units);
            let exponent = ((size / 5.6).log2().round() as i32 + 128) as u8;
            to.extend((0..units).map(|_| exponent - 1 + (random.next() % 3) as u8));
        }
        Weights::Bf16 => to.extend((0..rows * cols).flat_map(|_| ((random.float(0.5 * size, 1.5 * size, true).to_bits() >> 16) as u16).to_le_bytes())),
        Weights::F32 => to.extend(random.floats(4 * (rows * cols) as u64, 0.5 * size, 1.5 * size, true)),
        Weights::Kq(kq) => panic!("{}: this benchmark's model has the packings of UD-Q4_K_XL alone", kq.name()),
    }
    to.resize(to.len().next_multiple_of(16), 0);
}

/// What a buffer holds before the first token; None for what a run writes itself.
fn content(random: &mut Random, pool: &Pool, shape: &Shape, sizes: &Sizes, buf: Buf) -> Option<Vec<u8>> {
    let bytes = ledger::bytes(shape, sizes, buf);
    let mut out = vec![];
    match buf {
        Buf::Weight(b, t) => match ledger::packed_rows(shape, sizes.floats, b as usize, t)[0].0 {
            Weights::F32 => match t {
                Tensor::Conv => out = random.floats(bytes, 0.1, 0.9, true),
                // A head's decay is exp(a softplus(..)): `a` lies below 0.
                Tensor::Heads => {
                    let heads = 4 * shape.delta.heads as u64;
                    out = random.floats(heads, -0.1, -0.001, false);
                    out.extend(random.floats(bytes - heads, 0.5, 1.5, false));
                }
                Tensor::Bias => out = random.floats(bytes, 0.0, 0.05, true),
                _ => out = random.floats(bytes, 0.5, 1.5, false),
            },
            weights => {
                let (rows, cols) = shape.size(b as usize, t);
                matrix(random, pool, weights, rows, cols, &mut out);
            }
        },
        Buf::Output => matrix(random, pool, Weights::Q8, shape.vocab, shape.width, &mut out),
        Buf::Experts(s) => {
            let [up, down] = shape.two(s as usize);
            for _ in 0..sizes.experts[s as usize] / ledger::expert_bytes(shape, s as usize) {
                matrix(random, pool, up, shape.moe.ff, shape.moe.latent, &mut out);
                matrix(random, pool, down, shape.moe.latent, shape.moe.ff, &mut out);
            }
        }
        // An expert of every ten has a slot, which several share, but for three.
        Buf::Slots => out = (0..bytes / 4).flat_map(|_| if random.next() % 10 < 7 { random.next() % (sizes.experts[0] / ledger::expert_bytes(shape, 0)) as u32 * (ledger::expert_bytes(shape, 0) / 16) as u32 } else { NONE }.to_le_bytes()).collect(),
        Buf::Joints | Buf::EndNorm => out = random.floats(bytes, 0.3, 0.9, false),
        Buf::Before => out = random.floats(bytes, 0.1, 1.5, true),
        Buf::State(_) | Buf::Window(_) => out = random.floats(bytes, 0.01, 0.1, true),
        Buf::K(_) | Buf::Values(_) | Buf::I(_) => out = random.floats(bytes, 0.1, 1.5, true),
        _ => return None,
    }
    assert_eq!(out.len() as u64, bytes, "{buf:?}");
    Some(out)
}

/// The model on the card, and the token it is at.
pub struct Bench {
    pub card: Card,
    pub shape: Shape,
    pub sizes: Sizes,
    pub kernels: Kernels,
    random: Random,
    pub pos: usize,
    pub copy: usize,
    /// Positions of a run.
    count: usize,
    /// The CPU's part takes so long.
    part: Duration,
    /// Picks seen, those of them without a slot, and the experts they were.
    picks: [usize; 2],
    seen: HashSet<(usize, u32)>,
}

impl Bench {
    pub fn new(shape: Shape) -> Bench {
        let gpu = Gpu::new().expect("a GPU");
        let mut sizes = Sizes { ctx: 32_768, rows: 1024, long: 1024, long_from: 128, scratch: 48, direct: true, round: 64, chunk: 128, logits: 16, experts: vec![], floats: Weights::Bf16, shapes: Default::default(), list: 0, seen: 0, record: false };
        let room = gpu.vram().map_or(u64::MAX, |(budget, used)| budget.saturating_sub(used + 600_000_000));
        let slots = ledger::slots(&shape, room.saturating_sub(ledger::beside(&shape, &sizes))).min(SLOTS);
        sizes.experts = ledger::apart(&shape, slots);
        let kernels = Kernels::of(&shape, &sizes);
        let buffers: Vec<(Buf, u64)> = ledger::buffers(&shape, &sizes).into_iter().map(|b| (b, ledger::bytes(&shape, &sizes, b))).collect();
        let began = Instant::now();
        let name = gpu.name.clone();
        let mut card = Card::new(gpu, &kernels, &buffers, shape.moe);
        let made = began.elapsed().as_secs_f64();
        let mut random = Random(1);
        let pool = Pool((0..4 << 20).flat_map(|_| random.next().to_le_bytes()).collect());
        for &(buf, bytes) in &buffers {
            if let Some(content) = content(&mut random, &pool, &shape, &sizes, buf) {
                card.write(&[Slice { buf, at: 0, bytes }], &content);
            }
        }
        card.settle();
        println!("{name}: {slots} experts a stage in VRAM, {:.2} GB of buffers made in {made:.1} s and filled in {:.1}", buffers.iter().filter(|b| ledger::in_vram(b.0)).map(|b| b.1).sum::<u64>() as f64 / 1e9, began.elapsed().as_secs_f64() - made);
        Bench { card, shape, sizes, kernels, random, pos: 0, copy: 0, count: 1, part: Duration::ZERO, picks: [0; 2], seen: HashSet::new() }
    }

    fn plan(&self) -> Plan {
        self.plan_of(self.count)
    }

    pub fn plan_of(&self, count: usize) -> Plan {
        let logits = if (2..=SHORT).contains(&count) { Rows::All } else { Rows::Last };
        plan::plan(&self.shape, &self.sizes, &self.kernels, Run { pos: self.pos, count, copy: self.copy, logits })
    }

    /// Tokens at `from` and behind it, each through wgpu and twice as a reel from the same state on the same embedding: their logits
    /// and what they leave behind must be the same. Returns a hash of all of it.
    fn bits(&mut self, from: usize, tokens: usize) -> u64 {
        let always: Vec<Slice> = ledger::buffers(&self.shape, &self.sizes)
            .into_iter()
            .filter(|b| matches!(b, Buf::State(_) | Buf::Window(_)))
            .map(|buf| Slice { buf, at: 0, bytes: ledger::bytes(&self.shape, &self.sizes, buf) })
            .filter(|s| s.bytes > 0)
            .collect();
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for t in 0..tokens {
            let (random, copy, mut first) = (self.random.0, self.copy, vec![]);
            for way in 0..3 {
                (self.random.0, self.pos, self.copy, self.card.reeled) = (random, from + t, copy, way > 0 && self.count <= SHORT);
                let plan = self.plan();
                self.token(&plan, |card, plan, part| card.run(plan, part));
                let mut held = vec![];
                self.card.read(&always, &mut held);
                let rows = if plan.run.logits == Rows::All { self.count } else { 1 };
                held.extend_from_slice(self.card.host(Slice { buf: Buf::HostLogits, at: 0, bytes: (4 * rows * self.shape.vocab) as u64 }));
                if way == 0 {
                    first = held;
                } else {
                    assert!(first == held, "token {t}: as a reel it left other bits than through wgpu");
                }
            }
            hash = first.chunks_exact(8).fold(hash, |h, w| (h ^ u64::from_le_bytes(w.try_into().expect("eight"))).wrapping_mul(0x100_0000_01b3));
        }
        hash
    }

    /// One token, by `run`; seconds from the call until its logits are there.
    pub fn token<T>(&mut self, plan: &Plan, run: impl FnOnce(&mut Card, &Plan, &mut dyn Hand) -> io::Result<T>) -> (T, f64) {
        let (moe, width) = (self.shape.moe, self.shape.width);
        let row = self.random.floats((4 * width * plan.run.count) as u64, 0.1, 1.5, true);
        self.card.host(Slice { buf: Buf::Embed, at: 0, bytes: row.len() as u64 }).copy_from_slice(&row);
        let (time, picks, seen) = (self.part, &mut self.picks, &mut self.seen);
        let began = Instant::now();
        let out = run(&mut self.card, plan, &mut |s: usize, host: &[u32], back: &mut [f32]| {
            let called = Instant::now();
            for (host, back) in host.chunks_exact(host_words(moe.latent, moe.used)).zip(back.chunks_exact_mut(moe.used * moe.latent)) {
                let (z, picked) = host.split_at(moe.latent);
                for k in 0..moe.used {
                    picks[0] += 1;
                    seen.insert((s, picked[k]));
                    if picked[2 * moe.used + k] == NONE {
                        picks[1] += 1;
                        back[k * moe.latent..][..moe.latent].iter_mut().zip(z).for_each(|(to, z)| *to = f32::from_bits(*z));
                    }
                }
            }
            while called.elapsed() < time {
                std::hint::spin_loop();
            }
            Ok(())
        })
        .expect("a run");
        self.card.ended();
        let took = began.elapsed().as_secs_f64();
        let logits = self.card.host(Slice { buf: Buf::HostLogits, at: 0, bytes: 4 * self.shape.vocab as u64 });
        let sound = logits.chunks_exact(4).step_by(97).map(|w| f32::from_le_bytes(w.try_into().expect("four"))).all(|v| v.is_finite() && v.abs() < 1e6);
        if !sound {
            self.first_unsound(plan);
        }
        (self.pos, self.copy) = (self.pos + plan.run.count, copy_behind(self.copy, plan.run.count, plan.run.count).expect("the state behind a run"));
        (out, took)
    }
}

impl Bench {
    /// Goes through the plan a step at a time and ends the program with the first that leaves a number no model has.
    fn first_unsound(&mut self, plan: &Plan) -> ! {
        let mut bytes = vec![];
        for (i, step) in plan.steps.iter().enumerate() {
            self.card.step(plan, i, &mut |_: usize, _: &[u32], back: &mut [f32]| Ok(back.fill(0.1))).expect("a step");
            let Step::Run { kernel, bind, block, .. } = step else { continue };
            let k = &self.kernels.list[*kernel];
            for (s, _) in bind.iter().zip(&k.access).filter(|(s, a)| **a == Access::Write && !matches!(s.buf, Buf::Picked | Buf::HostIn | Buf::Keys | Buf::Chosen)) {
                self.card.read(&[*s], &mut bytes);
                let most = bytes.chunks_exact(4).map(|w| f32::from_le_bytes(w.try_into().expect("four")).abs()).fold(0f32, |m, v| if v.is_nan() || v > m { v } else { m });
                println!("step {i}, block {block}, {}: {:?} up to {most:e}", k.name, s.buf);
                assert!(most < 1e6, "a number no model has");
            }
        }
        panic!("a number no model has among the logits, and none step by step");
    }
}

/// What a step does, in the table's words.
fn kind(kernels: &Kernels, step: &Step) -> String {
    match step {
        Step::Run { kernel, .. } => kernels.list[*kernel].name.clone(),
        Step::Copy { .. } => "copy of the logits".into(),
        _ => String::new(),
    }
}

/// A token's steps by the GPU's clock, a sum by kind: how many, what each adds to the time until everything before it is done,
/// what lies idle before it (nothing before it still runs, and it may not begin yet), its own time from its beginning; ms.
fn by_kind(bench: &Bench, plan: &Plan, times: &[[u64; 2]], sums: &mut BTreeMap<String, Vec<[f64; 4]>>) -> f64 {
    let ms = |ns: u64| ns as f64 / 1e6;
    let mut one: BTreeMap<String, [f64; 4]> = BTreeMap::new();
    let first = times[0][0];
    let mut done = first;
    for (step, [begun, ended]) in plan.steps.iter().zip(times) {
        if *ended == 0 {
            continue;
        }
        let sum = one.entry(kind(&bench.kernels, step)).or_default();
        sum[0] += 1.0;
        sum[1] += ms(ended.saturating_sub(done));
        sum[2] += ms(begun.saturating_sub(done));
        sum[3] += ms(ended.saturating_sub(*begun));
        done = done.max(*ended);
    }
    one.into_iter().for_each(|(kind, sum)| sums.entry(kind).or_default().push(sum));
    ms(done - first)
}

/// How long the CPU's part of each stage may take before the GPU waits for it, us: from the picks' end until the GPU comes to what
/// stands behind the wait, where the part itself took no time.
fn windows(kernels: &Kernels, plan: &Plan, times: &[[u64; 2]]) -> Vec<f64> {
    let named = |step: &Step, name: &str| matches!(step, Step::Run { kernel, .. } if kernels.list[*kernel].name.starts_with(name));
    let of = |name: &str, place: usize| plan.steps.iter().zip(times).filter(|(step, _)| named(step, name)).map(|(_, t)| t[place]).collect::<Vec<_>>();
    of("pick", 1).into_iter().zip(of("routed", 0)).map(|(picked, wanted)| wanted.saturating_sub(picked) as f64 / 1e3).collect()
}

/// kbench nemo token: see the module's head.
pub fn token(args: &[String]) {
    let numbers: Vec<usize> = args.iter().filter_map(|a| a.parse().ok()).collect();
    let (from, rounds) = (numbers.first().copied().unwrap_or(100), numbers.get(1).copied().unwrap_or(40));
    let cpu = args.iter().find_map(|a| a.strip_prefix("cpu=")).map_or(200, |us| us.parse().expect("cpu=US"));
    let same = args.iter().find_map(|a| a.strip_prefix("same=")).map_or(NEAR, |n| n.parse().expect("same=N"));
    let count = args.iter().find_map(|a| a.strip_prefix("rows=")).map_or(1, |n| n.parse().expect("rows=N"));
    let mut bench = Bench::new(Shape::nano());
    bench.count = count;
    println!("{same} runs of {count} from {from} on leave the same bits through wgpu and as reels: {:016x}", bench.bits(from, same));
    if count > SHORT {
        let mut times = vec![];
        for _ in 0..rounds {
            bench.pos = from;
            let plan = bench.plan();
            times.push(bench.token(&plan, |card, plan, part| card.run(plan, part)).1);
        }
        println!("{count} positions from {from} on, the part {} of their picks: {:.3} ms (the median of {rounds}), the best {:.3}", bench.picks[1] as f64 / bench.picks[0] as f64, 1e3 * median(&times), 1e3 * times.iter().cloned().fold(f64::MAX, f64::min));
        return;
    }
    let ways: Vec<(bool, u64)> = [0, cpu].into_iter().flat_map(|us| [(false, us), (true, us)]).collect();
    let mut times = vec![vec![]; ways.len()];
    for round in 0..rounds + 1 {
        for i in (0..ways.len()).map(|i| if round % 2 == 0 { i } else { ways.len() - 1 - i }) {
            (bench.card.reeled, bench.part) = (ways[i].0, Duration::from_micros(ways[i].1));
            // Two in a row: the second's commands can have been recorded while the GPU was at the first.
            for second in [false, true] {
                bench.pos = from + round % NEAR;
                let plan = bench.plan();
                let (_, took) = bench.token(&plan, |card, plan, part| card.run(plan, part));
                if round > 0 && second {
                    let s = bench.card.spent;
                    times[i].push([took - s.recording, s.recording, s.submitting, if ways[i].0 { s.ahead } else { 0.0 }]);
                }
            }
        }
    }
    println!("a run of {count} at {from} to {}, from its submission until its logits are in RAM, ms (the median of {rounds}, the best); the CPU's own thread, us: recording before it, submitting, recording the next beside the GPU", from + NEAR - 1);
    for ((reeled, us), times) in ways.iter().zip(&times) {
        let of = |k: usize| times.iter().map(|t| t[k]).collect::<Vec<_>>();
        let [whole, recording, submitting, ahead] = [0, 1, 2, 3].map(|k| median(&of(k)));
        let best = of(0).into_iter().fold(f64::MAX, f64::min);
        println!("  {:<13} the part {us:>3} us a stage: {:>7.3} ({:>7.3})   {:>6.0} {:>5.0} {:>5.0}", if *reeled { "as a reel" } else { "through wgpu" }, 1e3 * whole, 1e3 * best, 1e6 * recording, 1e6 * submitting, 1e6 * ahead);
    }
    println!("  {} of {} picks were the CPU's, {} different experts of the stages'", bench.picks[1], bench.picks[0], bench.seen.len());
    bench.part = Duration::ZERO;
    for reeled in [false, true] {
        bench.card.reeled = reeled;
        let (mut sums, mut spans, mut free) = (BTreeMap::new(), vec![], vec![]);
        for round in 0..rounds.min(15) {
            bench.pos = from + round % NEAR;
            let plan = bench.plan();
            let (times, _) = bench.token(&plan, |card, plan, part| card.timed(plan, part));
            spans.push(by_kind(&bench, &plan, &times, &mut sums));
            free.extend(windows(&bench.kernels, &plan, &times));
        }
        println!("{}, a stamp a step: {:.3} ms from the first kernel to the last; ms by kind", if reeled { "as a reel" } else { "through wgpu (a step begins where the one before it was done)" }, median(&spans));
        println!("  {:<44} {:>4} {:>8} {:>8} {:>8} {:>8}", "", "", "adds", "of idle", "alone", "us each");
        let mut rows: Vec<(String, [f64; 4])> = sums.into_iter().map(|(kind, all)| (kind, [0, 1, 2, 3].map(|k| median(&all.iter().map(|s| s[k]).collect::<Vec<_>>())))).collect();
        rows.sort_by(|a, b| b.1[1].total_cmp(&a.1[1]));
        for (kind, [count, adds, idle, own]) in &rows {
            println!("  {kind:<44} {count:>4} {adds:>8.3} {idle:>8.3} {own:>8.3} {:>8.2}", 1e3 * own / count);
        }
        let all = |k: usize| rows.iter().map(|r| r.1[k]).sum::<f64>();
        println!("  {:<44} {:>4} {:>8.3} {:>8.3} {:>8.3}", "all", all(0), all(1), all(2), all(3));
        if reeled {
            println!("  a stage's part may take {:.0} us (the median; the least {:.0}) before the GPU waits for it", median(&free), free.iter().cloned().fold(f64::MAX, f64::min));
        }
    }
}
