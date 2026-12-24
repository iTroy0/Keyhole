//! A written run's VRAM experts by expert: each expert's weights read once for all the positions of the run that picked it,
//! in kquant_many's kernels, with a step's bits.
//!
//! The kernels a step and a short run have (kquant_kernels `experts_in_together`, `experts_out`) take each (position, pick) by
//! itself. Consecutive positions share experts: a run of 8 has 64 pairs on 35 experts, one of 16 has 128 on 54 (the routing of
//! a coding prompt), and what the card's cache does not give back is read again for every pair. By expert, a column of a few
//! pairs takes a thread a row, its weights decoded once and each pair's input read once for a subgroup (crate::kquant_many),
//! as a prompt's pieces compute theirs. On an RX 7900 GRE (64 MB of cache, UD-IQ4_XS, the GPU's clock in the engine) a layer's
//! shared and VRAM experts took 217.8 us so in a run of 16 for 261.7 by position, 140.7 for 141.8 in one of 8 and 128.8 for 122.7
//! in runs of 6 and 7: by expert from `FROM` positions on.
//!
//! Which pairs share an expert is known only once the router has picked, on the GPU: a kernel of one workgroup
//! (kquant_many `run_table`) lists the run's columns, each pair's position and each pick's pair, and writes how many workgroups
//! the kernels after it take, which the card reads from its memory (an indirect dispatch). A pair's row of down goes to a place
//! of its own, and a last kernel adds up each position's in the order of its picks, from zero, as the kernel by position does:
//! the same bits.
//!
//! Only in a run whose commands go past wgpu (reels.rs), and where a prompt's experts by expert take kquant_many's kernels
//! (AMD's cards, or a tune that says so). KEYHOLE_RUN_EXPERTS=N: from runs of N positions on; 0: every run by position, as before.

use super::*;
use crate::kquant_kernels as kk;
use crate::kquant_many as km;
use crate::reel::Act;

/// The least run that goes by expert.
const FROM: usize = 8;
/// The most picks of a position in VRAM (kernels::ROUTED).
const PICKS: usize = 12;

/// The least run that goes by expert, as KEYHOLE_RUN_EXPERTS says or FROM; None where none does.
fn from() -> Option<usize> {
    let from = std::env::var("KEYHOLE_RUN_EXPERTS").map_or(FROM, |v| v.parse().expect("KEYHOLE_RUN_EXPERTS takes a number of positions, or 0"));
    (from > 0).then_some(from.max(2))
}

/// The kernels, by their places among the load's.
pub(super) struct Kernels {
    /// [layer]: the table's, gate's, up's and down's.
    layers: Vec<[usize; 4]>,
    act: usize,
    sum: usize,
}

impl Kernels {
    /// Those of a store of K-quant experts, whose slots take `ones` bytes; None where no run goes by expert.
    pub(super) fn new(gpu: &Gpu, make: &mut impl FnMut(&'static str, (String, Vec<(&'static str, f64)>)) -> usize, store: &Store, ones: &[usize], set: &crate::tune::Set) -> Option<Kernels> {
        let (d, ff, used, s) = (store.cols, store.ff, store.per_token, km::WRITTEN);
        let fits = |cols: usize, rows: usize| cols % 256 == 0 && (cols % 1024 == 0 || cols == 512) && rows % s.rows_a_group() == 0;
        if store.kinds.is_empty() || set.many.shapes().is_none() || !gpu.reels || from().is_none() || !s.runs_on(&gpu.device.limits()) || !fits(d, ff) || !fits(ff, d) {
            return None;
        }
        let f = |n: usize| n as f64;
        let layers = (store.kinds.iter().zip(ones))
            .map(|(kinds, &one)| {
                let gate = kk::Layout::new(d, ff, *kinds).gate;
                let grids = vec![("EXPERT", f(one / 16)), ("INPUTS", f(km::tiles(s, ff)[0] as usize)), ("DOWNS", f(km::tiles(s, d)[0] as usize)), ("ACTS", f(ff / 64))];
                let table = make("VRAM experts", (km::run_table(SHORT, used, s.pairs), grids));
                let mut by_expert = |kind, cols: usize, rows: usize, at: usize| make("VRAM experts", (km::kernel(kind, cols, s), vec![("ROWS", f(rows)), ("BLOCKS", f(cols / 256)), ("AT", f(at))]));
                [table, by_expert(kinds[0], d, ff, 0), by_expert(kinds[1], d, ff, gate), by_expert(kinds[2], ff, d, 2 * gate)]
            })
            .collect();
        Some(Kernels { layers, act: make("VRAM experts", (k::many_act(), vec![("FF", f(ff))])), sum: make("VRAM experts", (kk::run_weighted_taken(), vec![("COLS", f(d))])) })
    }
}

/// The buffers of the load they run on: the run's `Pos` and Routed, h′, the experts' weighted sum, each layer's experts; and of the
/// mixers' rows, which no mixer uses then, those of the pairs' outputs (as `Grouped`'s are).
pub(super) struct On<'a> {
    pub(super) params: &'a Buffer,
    pub(super) routed: &'a Buffer,
    pub(super) hm: &'a Buffer,
    pub(super) act_experts: &'a Buffer,
    pub(super) g_up: &'a Buffer,
    pub(super) downs: &'a Buffer,
    pub(super) mix: &'a Buffer,
    pub(super) hot: &'a [Buffer],
}

type Call = (ComputePipeline, BindGroup);

/// The kernels on their buffers (module documentation).
pub(super) struct RunExperts {
    from: usize,
    /// [layer]: the table's, gate's, up's and down's.
    layers: Vec<[Call; 4]>,
    act: Call,
    sum: Call,
    d: usize,
    grids: Buffer,
}

impl RunExperts {
    pub(super) fn new(gpu: &Gpu, pipes: &[ComputePipeline], kernels: &Kernels, on: On, d: usize, used: usize) -> RunExperts {
        use wgpu::BufferUsages as Is;
        let most = SHORT * used; // pairs
        let (columns, xrow, take) = (gpu.storage(most as u64 * 16), gpu.storage(most as u64 * 4), gpu.storage((SHORT * PICKS * 4) as u64));
        let same = gpu.weights(&(0..most as u32).flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>());
        let grids = gpu.buffer(48, Is::STORAGE | Is::INDIRECT | Is::COPY_SRC | Is::COPY_DST);
        let call = |kernel: usize, buffers: &[&Buffer]| (pipes[kernel].clone(), gpu.bind(&pipes[kernel], buffers));
        let layers = (kernels.layers.iter().zip(on.hot))
            .map(|(&[table, gate, up, down], hot)| {
                [
                    call(table, &[on.params, on.routed, &columns, &xrow, &take, &grids]),
                    call(gate, &[&columns, hot, on.hm, on.g_up, &xrow]),
                    call(up, &[&columns, hot, on.hm, on.act_experts, &xrow]),
                    call(down, &[&columns, hot, on.g_up, on.downs, &same]), // a pair's activations are its own row
                ]
            })
            .collect();
        let act = call(kernels.act, &[on.g_up, on.act_experts]);
        let sum = call(kernels.sum, &[on.routed, on.downs, on.mix, &take]);
        RunExperts { from: from().expect("runs by expert"), layers, act, sum, d, grids }
    }

    /// Layer `l`'s experts of a run of `count` positions: the table's kernel; gate and up, behind it; and behind those, one
    /// after the other, the activation, down and the weighted sum. None where the run goes by position.
    pub(super) fn acts(&self, l: usize, count: usize) -> Option<(Act, [Act; 2], [Act; 3])> {
        if count < self.from {
            return None;
        }
        let [table, gate, up, down] = &self.layers[l];
        let run = |c: &Call, grid: [u32; 3]| Act::Run(c.0.clone(), c.1.clone(), grid);
        let told = |c: &Call, grid: u64| Act::Told(c.0.clone(), c.1.clone(), self.grids.clone(), 12 * grid);
        let sum = run(&self.sum, [self.d.div_ceil(64) as u32, count as u32, 1]);
        Some((run(table, [1, 1, 1]), [told(gate, 0), told(up, 0)], [told(&self.act, 2), told(down, 1), sum]))
    }
}
