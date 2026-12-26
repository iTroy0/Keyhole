//! The load. In this order, so that it never takes more RAM than the experts' and some hundred MB: what the file is; the
//! sizes, with as many experts in VRAM as there is room for beside everything else; the buffers and kernels; the RAM for
//! experts; the fixed weights, a piece of the file at a time straight into their places; the experts for VRAM and for RAM.
//!
//! **An integrated GPU's memory is the PC's RAM.** An expert is then no nearer to the processor in one part of it than in the other, and both
//! read it at the same speed, a written token some 3.3 GB of the 3-bit file: at the 89.6 GB/s of a Radeon 890M's memory 37 ms, whoever
//! reads. So the GPU's part comes first, as much as its budget and the RAM that is free allow, for what lies there needs no hand-off to the
//! processor and back; and RAM is locked only for the experts that this part has no lasting place for (`beside_the_gpus`). No such GPU was at hand.

use super::embed::{Embedding, Pages};
use super::exec::Exec;
use super::hand::Cpu;
use super::moves::{Chosen, packed};
use super::plan::{Buf, JOINT_BYTES, Kernels, SHORT, Sizes, Slice, Tensor};
use super::head;
use super::room::{Layout, Reach, Room};
use super::shape::{EMBEDDING, OUTPUT, Shape, Stored};
use super::state::Places;
use super::twin::Twin;
use super::{Nemo, Opening, card::Card, ledger, tune};
use crate::gguf::{self, F32, Gguf};
use crate::gpu::Gpu;
use crate::kquant_kernels::pack_piece;
use crate::nemo_kernels::NONE;
use crate::nemo_kernels::products::Weights;
use crate::report::Stats;
use crate::server::park::{available, set_aside};
use crate::store::Store;
use crate::tiers::{self, HALF, Homes, Recent, Trace};
use crate::tune::State;
use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

/// What a pass is cut into.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pieces {
    /// Positions the attention serves at a time, positions the experts in VRAM serve at a time.
    pub round: usize,
    pub chunk: usize,
    /// The most positions of a turn of a long run, a multiple of 4.
    pub turn: usize,
    /// The fewest positions of a long run, and the experts there is room for beside VRAM's; 0: every run is a short one.
    pub long_from: usize,
    pub scratch: usize,
    /// Whether the CPU writes them there itself, on a card that lets it (`Sizes::direct`).
    pub direct: bool,
    /// Whether experts lie where late keys will go (`room`).
    pub lent: bool,
}

/// From 128 positions on a run is a long one: pieces of 130 to 175 were read some 5% faster so on an RX 7900 GRE with a Ryzen 7 7800X3D, and longer
/// ones by more (docs/nemochonk.md, section 10). The 48 experts of scratch take 160 MB, less than two of a stage's.
pub(super) const PIECES: Pieces = Pieces { round: 64, chunk: 128, turn: 1024, long_from: 128, scratch: 48, direct: true, lent: true };
/// The longest run of a prompt that a load makes room for, if it is asked for no other, and the experts of its own a stage below which it
/// makes room for one of half the length: half as many where others lie in the run's rows while a reply is written. A run brings every expert to the card once, so a longer one costs a position less: 12,177 tokens were read at 908
/// a second in runs of 4,096, at 1,059 in runs of 8,192 and at 1,180 in one, on an RX 7900 GRE with 21 GB of RAM.
pub const RUN: usize = 16_384;
const FEW: usize = 32;
/// The longest context. Memory grows by 20 KB a position.
pub const CTX: usize = 262_144;
/// Weights of the file read at a time: 9 MB of Q8_0. A test's small matrices take several pieces too.
const PIECE: usize = if cfg!(test) { 1 << 14 } else { 1 << 23 };
/// Tokens in which an expert's uses fade to half for what RAM keeps (`Store::keep_by_worth`).
const WORTH: u32 = 400;
/// Experts read and laid out at a time.
const TOGETHER: usize = 16;

/// The model's files, read past the system's cache.
#[derive(Default)]
struct Files {
    open: HashMap<PathBuf, File>,
    pages: Pages,
}

impl Files {
    /// `count` weights of a tensor from its weight `first` on, as the file has them: whole blocks of its packing.
    fn weights(&mut self, t: &gguf::Tensor, first: usize, count: usize) -> io::Result<&[u8]> {
        let bytes = |weights: usize| (weights as u64 * t.bytes() as u64 / length(t) as u64) as usize;
        let named = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", t.file.display()));
        let file = match self.open.entry(t.file.clone()) {
            Entry::Occupied(file) => file.into_mut(),
            Entry::Vacant(file) => file.insert(crate::store::open_unbuffered(&t.file).map_err(named)?),
        };
        self.pages.read(file, t.offset + bytes(first) as u64, bytes(count)).map_err(named)
    }

    fn floats(&mut self, t: &gguf::Tensor) -> io::Result<Vec<f32>> {
        Ok(gguf::f32s(self.weights(t, 0, length(t))?))
    }
}

/// Weights of a tensor.
fn length(t: &gguf::Tensor) -> usize {
    t.dims.iter().product::<u64>() as usize
}

/// Whether the lower halves of all numbers of the matrices that the file has in F32 are zero.
fn halves_are_zero(shape: &Shape, g: &Gguf, files: &mut Files) -> io::Result<bool> {
    for b in shape.all_blocks() {
        for t in shape.weights(b).into_iter().filter(|t| matches!(t, Tensor::Router | Tensor::IdxWeight)) {
            for part in shape.stored(b, t) {
                let t = &g.tensors[&part.name];
                if !files.weights(t, 0, length(t))?.chunks_exact(4).all(|v| v[0] == 0 && v[1] == 0) {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// Weights as the file has them in F32, or in the packing they keep, laid out as `products::Weights` says, for their place in a matrix of
/// `all` weights that begins at a byte of a buffer, and of which `first` stand before them: the bytes into `out`, and where they go.
fn laid(packing: Weights, (buf, begins): (Buf, u64), all: usize, first: usize, from: u32, stored: &[u8], out: &mut Vec<u8>) -> Vec<Slice> {
    out.clear();
    let at = |at: usize, bytes: usize| Slice { buf, at: begins + at as u64, bytes: bytes as u64 };
    match packing {
        Weights::Q8 => {
            let (units, before) = (stored.len() / 34, first / 32);
            stored.chunks_exact(34).for_each(|unit| out.extend_from_slice(&unit[2..]));
            stored.chunks_exact(34).for_each(|unit| out.extend_from_slice(&unit[..2]));
            vec![at(32 * before, 32 * units), at(all + 2 * before, 2 * units)]
        }
        Weights::Bf16 if from != F32 => {
            out.extend_from_slice(stored);
            vec![at(2 * first, out.len())]
        }
        Weights::Bf16 => {
            stored.chunks_exact(4).for_each(|v| out.extend_from_slice(&v[2..]));
            vec![at(2 * first, out.len())]
        }
        Weights::F32 => {
            out.extend_from_slice(stored);
            vec![at(4 * first, out.len())]
        }
        Weights::Kq(kq) => pack_piece(kq, stored, first / 256, all / 256, out).into_iter().map(|(from, bytes)| at(from, bytes)).collect(),
        Weights::Mxfp4 => unreachable!("no fixed weight is in MXFP4"),
    }
}

/// These tensors, one behind another, as one matrix into a buffer from a byte on.
fn fill(exec: &mut dyn Exec, g: &Gguf, files: &mut Files, buf: (Buf, u64), packing: Weights, parts: &[Stored]) -> io::Result<()> {
    let parts: Vec<&gguf::Tensor> = parts.iter().map(|p| &g.tensors[&p.name]).collect();
    let all = parts.iter().map(|t| length(t)).sum();
    let (mut before, mut out) = (0, vec![]);
    for t in parts {
        for first in (0..length(t)).step_by(PIECE) {
            let stored = files.weights(t, first, PIECE.min(length(t) - first))?;
            let to = laid(packing, buf, all, before + first, t.typ, stored, &mut out);
            exec.write(&to, &out);
        }
        before += length(t);
    }
    Ok(())
}

/// The first or the second half of every row of a matrix in Q8_0 into a buffer.
fn fill_half(exec: &mut dyn Exec, t: &gguf::Tensor, files: &mut Files, buf: Buf, second: bool) -> io::Result<()> {
    let (cols, all) = (t.dims[0] as usize / 2, length(t) / 2);
    let some = (PIECE / (2 * cols)).max(1); // rows at a time
    let mut out = vec![];
    for row in (0..all / cols).step_by(some) {
        let rows = files.weights(t, row * 2 * cols, some.min(all / cols - row) * 2 * cols)?;
        let half = cols / 32 * 34;
        let own: Vec<u8> = rows.chunks_exact(2 * half).flat_map(|r| &r[second as usize * half..][..half]).copied().collect();
        let to = laid(Weights::Q8, (buf, 0), all, row * cols, t.typ, &own, &mut out);
        exec.write(&to, &out);
    }
    Ok(())
}

/// Everything that is neither an expert nor the embedding.
fn fixed(exec: &mut dyn Exec, shape: &Shape, sizes: &Sizes, g: &Gguf, files: &mut Files) -> io::Result<()> {
    for b in shape.all_blocks() {
        for t in shape.weights(b) {
            let (buf, stored) = (Buf::Weight(b as u8, t), shape.stored(b, t));
            match t {
                Tensor::EmbedIn | Tensor::StateIn => fill_half(exec, &g.tensors[&stored[0].name], files, buf, t == Tensor::StateIn)?,
                _ => {
                    // The tensors of each of its parts, which lie one behind another in the same packing.
                    let (mut stored, parts) = (&stored[..], ledger::parts(shape, sizes, b, t));
                    for part in &parts {
                        let mut rows = 0;
                        let own = stored.iter().take_while(|t| {
                            let before = rows;
                            rows += t.dims.get(1).map_or(1, |&rows| rows as usize);
                            parts.len() == 1 || before < part.rows
                        });
                        let (own, after) = stored.split_at(own.count());
                        fill(exec, g, files, (buf, part.at as u64), part.weights, own)?;
                        stored = after;
                    }
                }
            }
        }
    }
    let whole = |name: &str| [Stored { name: name.into(), dims: vec![], typ: g.tensors[name].typ }];
    fill(exec, g, files, (Buf::EndNorm, 0), Weights::F32, &whole("output_norm.weight"))?;
    fill(exec, g, files, (Buf::Output, 0), shape.output(), &whole(OUTPUT))?;
    let own = shape.joints().iter().map(|joint| joint.numbers(&mut |name| files.floats(&g.tensors[name]))).collect::<io::Result<Vec<_>>>()?;
    for (i, numbers) in own.into_iter().chain(shape.head_joints().into_iter().filter(|_| shape.head)).enumerate() {
        let bytes = crate::gpu::bytes(&numbers);
        exec.write(&[Slice { buf: Buf::Joints, at: i as u64 * JOINT_BYTES, bytes: bytes.len() as u64 }], bytes);
    }
    Ok(())
}

/// `ledger::slots` of bytes that a difference may leave below 0.
fn slots(shape: &Shape, bytes: f64) -> usize {
    ledger::slots(shape, bytes.max(0.0) as u64)
}

/// The VRAM left free beside the engine, in bytes: 0.5 GB, or KEYHOLE_SPARE_GB, as Qwen4's load reads it.
fn spare() -> f64 {
    std::env::var("KEYHOLE_SPARE_GB").ok().and_then(|v| v.parse::<f64>().ok()).filter(|gb| gb.is_finite() && *gb >= 0.0).map_or(0.5e9, |gb| gb * 1e9)
}

/// On an integrated GPU: the RAM that a load leaves free for the system and other programs, and the least that it locks for experts, through
/// which they go to the GPU's part too.
const LEFT: u64 = 2_000_000_000;
const LEAST: u64 = 1_000_000_000;

/// The RAM to lock for experts beside an integrated GPU's part of it: what is asked for, but no more than the experts take that the GPU's part
/// has no lasting place for (`lacking`), nor than is free now but for `LEFT`.
fn beside_the_gpus(asked: u64, lacking: u64, free: u64) -> u64 {
    asked.min(lacking + LEAST).min(free.saturating_sub(LEFT)).max(LEAST.min(asked))
}

/// Bytes in RAM of the experts that a full context and the longest run leave no place in VRAM.
fn lacking(shape: &Shape, layout: &Layout) -> u64 {
    let lasting = |s: usize| layout.spots[s].iter().filter(|spot| spot.until == Reach::ALWAYS).count();
    let pages = |s: usize| ledger::expert_bytes(shape, s) + 3 * 4096;
    shape.all_stages().map(|s| (shape.moe.experts - lasting(s)) as u64 * pages(s)).sum()
}

/// Halves the longest run while experts and all else in `free` bytes would leave a stage fewer than `FEW` experts of its own, or half of them; the
/// bytes of all else.
fn shorter(shape: &Shape, sizes: &mut Sizes, free: f64, lent: bool) -> f64 {
    let few = if lent { FEW / 2 } else { FEW };
    loop {
        let beside = ledger::beside(shape, sizes) as f64;
        if sizes.long <= sizes.rows || slots(shape, free - beside) >= few.min(shape.moe.experts) {
            return beside;
        }
        sizes.long = (sizes.long / 2).max(sizes.rows);
    }
}

/// The longest context, of those from 4,096 positions on that are each twice the one before, shorter than that of `sizes`, for which `free`
/// bytes are enough beside the experts.
fn longest(shape: &Shape, sizes: &Sizes, free: f64) -> Option<usize> {
    let mut shorter = (0..).map(|i| CTX >> i).take_while(|&ctx| ctx >= 4096).filter(|&ctx| ctx < sizes.ctx);
    shorter.find(|&ctx| ledger::beside(shape, &Sizes { ctx, long: sizes.rows.min(ctx), rows: sizes.rows.min(ctx), ..sizes.clone() }) as f64 <= free)
}

/// The model's experts that a load at a context of `ctx` positions would have in VRAM on a card that gives it `free` bytes, those that lie
/// where rows will go among them, and how many of them stay once the context is full; None where there is no room for the load. The same
/// reckoning as a load's, for cards that are not here (`kbench nemo holds`).
pub fn holds(shape: &Shape, ctx: usize, free: f64) -> Option<[usize; 2]> {
    let Pieces { round, chunk, turn, long_from, scratch, direct, lent } = PIECES;
    let long = RUN.min(ctx);
    let mut sizes = Sizes { ctx, rows: turn.min(long), long, long_from, scratch, direct, round, chunk, logits: 16, experts: vec![], floats: Weights::Bf16, shapes: Default::default(), list: head::LIST, seen: head::SEEN, record: false };
    let beside = shorter(shape, &mut sizes, free - spare(), lent);
    let own = free - spare() - beside;
    if own < 0.0 {
        return None;
    }
    let room = Room::new(Layout::shared(shape, &sizes, own as u64, u32::MAX as u64)?, &sizes);
    let own = |full: bool| (0..shape.stages.len()).map(|s| room.lasting(s, if full { ctx } else { 0 })).sum();
    Some([own(false), own(true)])
}

/// The buffers and kernels on the card, with as many experts as its budget leaves room for, no more than `most` bytes of them, and with `lent`
/// those that lie where rows will go; where all of them are (`Sizes::experts` has their buffers' bytes). `ram`: of an integrated GPU, the bytes
/// of the PC's RAM that it may take.
fn on_the_card(gpu: Gpu, shape: &Shape, sizes: &mut Sizes, kernels: &Kernels, most: f64, lent: bool, ram: Option<u64>) -> io::Result<(Card, Layout)> {
    // Not where the CPU sees a window of VRAM alone (without Resizable BAR), 256 MB on most cards: others use it too.
    sizes.direct &= gpu.bar_window() > 0 && gpu.bar_window() >= gpu.vram_size();
    let (spare, mut most) = (spare(), most);
    let budget = gpu.vram().map(|(budget, used)| budget as f64 - used as f64);
    if let Some(mut free) = budget.into_iter().chain(ram.map(|bytes| bytes as f64)).reduce(f64::min) {
        // The budget may leave out what other programs hold (Windows gave this process 16.3 GB beside a program with 12 GB of
        // a card of 16 GiB): so as much memory as the load will take is made first and given back at once, and where the card
        // refuses some of it, what it gave is all there is. (Refused in the load's midst, a buffer ends the engine.)
        let mut beside = shorter(shape, sizes, free - spare, lent);
        // Where rows share their memory with experts, any number of them; else as many for each stage.
        let room = (free - spare - beside).min(most).max(0.0);
        let all = beside + if lent { room } else { (slots(shape, room) as u64 * ledger::expert_of_each(shape)) as f64 };
        if free >= beside + spare {
            if let Err(Some((_, _, left))) = gpu.vram_holding(all as u64, spare as u64, 16 << 20) {
                free = all - left as f64;
                beside = shorter(shape, sizes, free - spare, lent);
                most = most.min(free - spare - beside);
            }
        }
        if free < beside + spare {
            let instead = match longest(shape, sizes, free - spare) {
                Some(ctx) => format!("start with a shorter context, of {ctx} at most"),
                None => "no context is short enough for this file there, so start a smaller file of the model".to_string(),
            };
            let [beside, spare, free] = [beside, spare, free].map(|bytes| bytes / 1e9);
            // The app knows the case by the first words (app/engine/advice.mjs).
            let (has, close) = if ram.is_some() { ("this GPU, whose memory is the PC's RAM, can have", "other programs") } else { ("the card has", "the programs that use the GPU") };
            let why = format!("VRAM has no room for a context of {} positions: it takes {beside:.2} GB beside the experts, {spare:.2} GB are kept free, and {has} {free:.2} GB: {instead}, or close {close}", sizes.ctx);
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, why));
        }
        if ram.is_some() {
            most = most.min(free - spare - beside);
        }
    }
    let limits = gpu.device.limits();
    let longest = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64);
    // Without a budget from the driver, 8 GB of experts.
    let room = |gpu: &Gpu, made: u64| gpu.vram().map_or(8e9, |(budget, used)| budget as f64 - used as f64 - spare - ledger::COMMANDS as f64 - made as f64).min(most).max(0.0);
    let beside = ledger::beside(shape, sizes) - ledger::COMMANDS;
    let about = room(&gpu, beside) as u64;
    let all = Layout::shared(shape, sizes, about, longest).filter(|_| lent);
    // Buffers made with the experts': those that share memory with them.
    let with = |buf: Buf| matches!(buf, Buf::Experts(_)) || all.as_ref().is_some_and(|all| all.has(buf));
    let bytes = |sizes: &Sizes, those: bool| -> Vec<(Buf, u64)> { ledger::buffers(shape, sizes).into_iter().filter(|&b| with(b) == those).map(|b| (b, ledger::bytes(shape, sizes, b))).collect() };
    let mut card = Card::new(gpu, kernels, &bytes(sizes, false), shape.moe);
    let to_come = bytes(sizes, true).into_iter().filter(|(buf, _)| !matches!(buf, Buf::Experts(_))).map(|(_, bytes)| bytes).sum();
    // Where each stage has a buffer of its own they all have as many.
    let some = if all.is_some() { ledger::largest_expert(shape) } else { ledger::expert_of_each(shape) };
    let mut own = (room(&card.gpu, to_come) as u64).min(if all.is_some() { about } else { u64::MAX });
    loop {
        let layout = match &all {
            Some(_) => Layout::shared(shape, sizes, own, longest).expect("blocks no longer than with as many experts as there may be"),
            None => Layout::apart(shape, slots(shape, own as f64)),
        };
        sizes.experts = layout.experts.clone();
        match &all {
            Some(_) => card.share(&layout.blocks),
            None => card.remake(&bytes(sizes, true)),
        }
        // The budget may have shrunk while the buffers were made, as other programs take VRAM too: then fewer.
        let over = card.gpu.vram().map_or(0.0, |(budget, used)| used as f64 + spare - budget as f64);
        if over <= 0.0 || own == 0 {
            return Ok((card, layout));
        }
        own = own.saturating_sub((over / some as f64).ceil() as u64 * some);
    }
}

/// The experts of each stage that the warm-up used most and the slots they get, as many as are free, those used most where they stay the
/// longest; of equals the lower number first. The warm-up says nothing of the drafting head's.
fn most_used(shape: &Shape, room: &Room, warm: &Trace) -> Vec<(u32, u32)> {
    let experts = shape.moe.experts;
    let mut uses = vec![0u32; shape.all_stages().len() * experts];
    (0..warm.tokens).for_each(|t| (0..warm.layers).for_each(|s| warm.ids(t, s).for_each(|id| uses[id as usize] += 1)));
    let stage = |s: usize| {
        let mut ids: Vec<u32> = ((s * experts) as u32..((s + 1) * experts) as u32).collect();
        ids.sort_by_key(|&id| Reverse(uses[id as usize]));
        ids.into_iter().zip(room.free(s)).collect::<Vec<_>>()
    };
    shape.all_stages().flat_map(stage).collect()
}

pub(super) fn load(model: &Path, g: &Gguf, warm: &Trace, how: Opening, pieces: Pieces) -> io::Result<Nemo> {
    let began = Instant::now();
    let refused = |what: String| Err(io::Error::new(io::ErrorKind::InvalidInput, what));
    let mut shape = Shape::of(g).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {e}", model.display())))?;
    if let Err(why) = shape.takes(warm) {
        return refused(why);
    }
    let model_alone = g;
    let joined = how.head.as_ref().map(|path| head::joined(g, &mut shape, path)).transpose()?;
    let g = joined.as_ref().unwrap_or(g);
    let (m, stages) = (shape.moe, shape.all_stages().len());
    if !(1..=CTX).contains(&how.ctx) || how.rows == 0 || how.logits == 0 {
        return refused(format!("a context of {} positions, in runs of {} with the logits of {}: the engine takes contexts of 1 to {CTX}, and runs of 1 or more", how.ctx, how.rows, how.logits));
    }
    if let Some(top) = how.top {
        if !(1..=shape.attention.top).contains(&top) {
            return refused(format!("the attention is to read {top} positions, and the model reads {} at most", shape.attention.top));
        }
        shape.attention.top = top;
    }

    let mut files = Files::default();
    let floats = if halves_are_zero(&shape, g, &mut files)? { Weights::Bf16 } else { Weights::F32 };
    let ctx = how.ctx.next_multiple_of(4); // the choice reads four scores at a time
    let long = how.rows.min(ctx);
    let Pieces { round, chunk, turn, long_from, scratch, direct, lent } = pieces;
    let scratch = if how.record || long.min(turn) < long_from { 0 } else { scratch }; // no run of this load goes long
    let rows = if scratch == 0 { long } else { long.min(turn) };
    let [list, seen] = how.list.unwrap_or([head::LIST, head::SEEN]);
    let (list, seen) = (list.min(shape.vocab), if shape.head && list < shape.vocab { seen } else { 0 });
    let mut sizes = Sizes { ctx, rows, long, long_from, scratch, direct, round, chunk, logits: how.logits.min(long), experts: vec![], floats, shapes: Default::default(), list, seen, record: how.record };
    let card = if how.twin { None } else { Some(Gpu::without_units().map_err(io::Error::other)?) };
    let (shapes, beside, state) = match how.shapes {
        Some([shapes, beside]) => (shapes, Some(beside), State::None),
        None => tune::for_load(card.as_ref(), model_alone).map(|(shapes, state)| (shapes, None, state))?,
    };
    let mut kernels = Kernels::default();
    for shapes in beside.iter().chain([&shapes]) {
        sizes.shapes = shapes.clone(); // the load's own at the end
        kernels.more(&shape, &sizes);
    }
    let lent = lent && !how.still; // an expert there does not stay
    // What of the PC's RAM an integrated GPU can have: what is free, and what the BIOS set aside for it, which nothing else can.
    let shared = if card.as_ref().is_some_and(|gpu| gpu.integrated) { available().map(|free| (free, set_aside())) } else { None };
    let (mut exec, layout, gpu): (Box<dyn Exec>, _, _) = match card {
        None => {
            let n = slots(&shape, how.vram * 1e9);
            let layout = Layout::shared(&shape, &sizes, n as u64 * ledger::expert_of_each(&shape), u64::MAX).filter(|_| lent).unwrap_or_else(|| Layout::apart(&shape, n));
            sizes.experts = layout.experts.clone();
            let buffers: Vec<(Buf, u64)> = ledger::buffers(&shape, &sizes).into_iter().filter(|&b| !layout.has(b)).map(|b| (b, ledger::bytes(&shape, &sizes, b))).collect();
            let mut twin = Twin::new(&kernels, &buffers, m);
            twin.share(&layout.blocks);
            (Box::new(twin), layout, None)
        }
        Some(gpu) => {
            let (card, layout) = on_the_card(gpu, &shape, &mut sizes, &kernels, how.vram * 1e9, lent, shared.map(|(free, aside)| aside + free.saturating_sub(LEFT + LEAST)))?;
            let vram = card.gpu.vram();
            (Box::new(card), layout, vram)
        }
    };
    let ram = match (shared, gpu) {
        (Some((free, aside)), Some((_, used))) => {
            // The system may count what the GPU took only once it is written to.
            let now = available().unwrap_or(free).min(free.saturating_sub(used.saturating_sub(aside)));
            let ram = beside_the_gpus(how.ram as u64, lacking(&shape, &layout), now);
            let [used, locked, asked] = [used, ram, how.ram as u64].map(|bytes| bytes as f64 / 1e9);
            eprintln!("  this GPU's memory is the PC's RAM: it has {used:.1} GB of it, and {locked:.1} GB beside them are for experts ({asked:.1} asked for)");
            ram as usize
        }
        _ => how.ram,
    };
    let room = Room::new(layout, &sizes);
    let made = began.elapsed().as_secs_f64();

    let mut store = Store::open_as(shape.experts(g), ram, None)?;
    fixed(&mut *exec, &shape, &sizes, g, &mut files)?;
    drop(files);
    let embed = Embedding::open(&g.tensors[EMBEDDING])?;
    let weights = began.elapsed().as_secs_f64();

    let (ones, mut slot) = (shape.all_stages().map(|s| ledger::expert_bytes(&shape, s)).collect::<Vec<_>>(), vec![NONE; stages * m.experts]);
    let hot = most_used(&shape, &room, warm).into_iter().map(|(id, to)| {
        slot[id as usize] = to;
        id
    });
    let (hot, mut laid) = (hot.collect::<Vec<u32>>(), vec![0; TOGETHER * ledger::largest_expert(&shape) as usize]);
    for ids in hot.chunks(TOGETHER.min(store.unpinned())) {
        store.get(ids)?;
        let to: Vec<Slice> = ids.iter().map(|&id| (id as usize / m.experts, slot[id as usize])).map(|(s, slot)| Slice { buf: Buf::Experts(s as u8), at: room.at(s, slot), bytes: ones[s] }).collect();
        let (mut rooms, mut rest) = (vec![], &mut laid[..]);
        for to in &to {
            let (own, after) = rest.split_at_mut(to.bytes as usize);
            rooms.push(own);
            rest = after;
        }
        packed(&store, &m, ids, rooms).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", model.display())))?;
        exec.write(&to, &laid[..to.iter().map(|to| to.bytes as usize).sum()]);
    }
    // RAM: those used last that VRAM does not hold, the last of all last. The head's, of which the warm-up says nothing, are behind them,
    // or its first steps would wait for the drive.
    let (_, recent) = tiers::plan(warm, 0);
    let own = (shape.stages.len() * m.experts) as u32..slot.len() as u32;
    let recent: Vec<u32> = recent.into_iter().chain(own).filter(|&id| slot[id as usize] == NONE).collect();
    for ids in recent[recent.len() - store.last_that_fit(&recent)..].chunks(TOGETHER.min(store.unpinned())) {
        store.get(ids)?;
    }
    let mut cpu = Cpu::default();
    cpu.to_turn(&m, &store, (0..slot.len() as u32).filter(|&id| store.holds(id)));
    cpu.turn_all(&m, &mut store);
    store.loaded();
    store.keep_by_worth(WORTH);
    let landed = Rc::new(Cell::new(true));
    store.copies_from(Box::new({
        let landed = landed.clone();
        // The store asks in a stage's part, or once the copies were waited for: never too early, or it would wait for ever.
        move || {
            assert!(landed.get(), "the store reads what left VRAM before it has landed");
            true
        }
    }));

    let mut nemo = Nemo {
        recent: Recent::new(slot.len(), HALF),
        homes: Homes::apart(stages),
        shape,
        sizes,
        kernels,
        plans: vec![],
        exec,
        embed,
        pictures: vec![],
        cpu,
        chosen: Chosen::default(),
        store,
        slot,
        room,
        landed,
        still: how.still,
        pos: 0,
        copy: 0,
        places: Places::default(),
        lookup: super::draft::lookup(how.head.is_some()),
        drafted: Default::default(),
        routed: vec![],
        z: vec![],
        stats: Stats::default(),
        vram: gpu,
        head: how.head.is_some().then(head::Head::default),
        beside: beside.map(|shapes| (shapes, vec![])),
        tune: state,
        clock: false,
        worked: None,
    };
    nemo.slots_written(&(0..stages).collect::<Vec<_>>());
    if std::env::var_os("KEYHOLE_TIMES").is_some() {
        let whole = began.elapsed().as_secs_f64();
        eprintln!("  the load's time: {made:.2} s to the buffers and kernels, {:.2} s for RAM and the fixed weights, {:.2} s for the experts", weights - made, whole - weights);
    }
    // The app reads this line, `leaving`'s and VRAM's word for word (app/engine/load.mjs).
    let (room, locked) = nemo.ram();
    eprintln!("loaded in {:.1} s: {} experts in VRAM, room for {room} in RAM{}", began.elapsed().as_secs_f64(), nemo.in_vram(), if locked { " (locked)" } else { " (NOT locked)" });
    if nemo.has_head() {
        eprintln!("  drafting head: at most {} tokens a pass, while its confidence stays at {} or above; {} of its {} experts in VRAM", SHORT - 1, super::draft::SURE, nemo.held(stages - 1..stages), m.experts);
    }
    if let Some(line) = nemo.leaving() {
        eprintln!("{line}");
    }
    if let Some((budget, used)) = nemo.vram {
        eprintln!("  VRAM: {:.2} GB used of a budget of {:.2} GB, keys and values for {} positions, batches of up to {}", used as f64 / 1e9, budget as f64 / 1e9, nemo.sizes.ctx, nemo.sizes.long);
    }
    if let Some(lookup) = &nemo.lookup {
        eprintln!("  a pass checks up to {} drafts copied from the context, while their chance stays at {} or above; KEYHOLE_LOOKUP=0: none", SHORT - 1, lookup.floor());
    }
    Ok(nemo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::tiny;

    #[test]
    fn an_integrated_gpus_part_and_the_rest_share_the_pcs_ram() {
        let gb = |v: f64| (v * 1e9) as u64;
        // What is asked for, where the PC has it and the experts need it; no more than they need; no more than is free; and never nothing.
        assert_eq!(beside_the_gpus(gb(21.0), gb(40.0), gb(50.0)), gb(21.0));
        assert_eq!(beside_the_gpus(gb(21.0), 0, gb(50.0)), LEAST);
        assert_eq!(beside_the_gpus(gb(21.0), gb(5.0), gb(50.0)), gb(6.0));
        assert_eq!(beside_the_gpus(gb(21.0), gb(40.0), gb(11.0)), gb(9.0));
        assert_eq!([beside_the_gpus(gb(21.0), gb(40.0), gb(1.0)), beside_the_gpus(gb(0.5), gb(40.0), gb(1.0))], [LEAST, gb(0.5)]);
    }

    /// A card that a context is too long for is told one that it can load; where none is short enough, that the file is too large.
    #[test]
    fn what_a_card_without_the_room_is_told() {
        let shape = Shape { head: true, ..Shape::nano() };
        let sizes = Sizes { ctx: 262_144, rows: 1024, long: 1024, long_from: 128, scratch: 48, direct: true, round: 64, chunk: 128, logits: 16, experts: vec![], floats: Weights::Bf16, shapes: Default::default(), list: head::LIST, seen: head::SEEN, record: false };
        let beside = |ctx: usize| ledger::beside(&shape, &Sizes { ctx, ..sizes.clone() }) as f64;
        assert_eq!(longest(&shape, &sizes, beside(131_072)), Some(131_072));
        assert_eq!(longest(&shape, &sizes, beside(131_072) - 1.0), Some(65_536));
        assert_eq!(longest(&shape, &Sizes { ctx: 65_536, ..sizes.clone() }, beside(131_072)), Some(32_768), "one shorter than was asked for");
        assert_eq!([longest(&shape, &sizes, beside(4096)), longest(&shape, &sizes, beside(4096) - 1.0)], [Some(4096), None]);
    }

    /// Every expert that has no place of its own is counted, by its stage's size: with all of them in VRAM none.
    #[test]
    fn what_vram_has_no_lasting_place_for() {
        let shape = tiny::mixed(Shape::nano());
        let all = shape.all_stages().map(|s| shape.moe.experts as u64 * (ledger::expert_bytes(&shape, s) + 3 * 4096)).sum::<u64>();
        assert_eq!([0, shape.moe.experts].map(|n| lacking(&shape, &Layout::apart(&shape, n))), [all, 0]);
        let one: u64 = shape.all_stages().map(|s| ledger::expert_bytes(&shape, s) + 3 * 4096).sum();
        assert_eq!(lacking(&shape, &Layout::apart(&shape, 100)), all - 100 * one);
    }
}
