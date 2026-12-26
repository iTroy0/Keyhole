//! A walk through a plan that keeps, for every row of every buffer, whose numbers it holds, and asks of each kernel that it
//! finds in its bindings what the model's formulas have there. `check` sees that a plan can run; this sees that it computes
//! the model: a buffer that still holds an earlier block's numbers, a row served twice or never, a weight of another block.
//!
//! What each kernel reads and leaves is written here from the model's formulas, not from the code that makes the plan.

use super::*;
use crate::nemo::shape::{Ffn, Mixer, weights_of};
use crate::nemo_kernels::{host_words, picked_words};
use std::collections::HashSet;

/// Numbers of a pass by name, and the block they are of (for the streams: the joint that wrote them).
type What = (&'static str, usize);

/// Rows that lie one behind another and are of one kind: `rows` of the run from byte `at` on, `stride` bytes each.
struct Lying {
    at: u64,
    stride: u64,
    first: usize,
    rows: usize,
    what: What,
}

struct Walk<'a> {
    shape: &'a Shape,
    sizes: &'a Sizes,
    count: usize,
    held: HashMap<Buf, Vec<Lying>>,
    /// Blocks and rows whose key, value and indexer key are filed.
    filed: HashSet<(usize, usize)>,
}

type Said = Result<(), String>;

fn ask(right: bool, words: impl FnOnce() -> String) -> Said {
    if right { Ok(()) } else { Err(words()) }
}

impl Walk<'_> {
    /// The slice is written: `rows` rows of `words` each, the first of them the run's row `first`.
    fn put(&mut self, s: Slice, words: usize, first: usize, rows: usize, what: What) -> Said {
        let stride = 4 * words as u64;
        ask(s.bytes == rows as u64 * stride, || format!("{what:?} into {s:?}, not {rows} rows of {stride} bytes"))?;
        let (from, to) = (s.at, s.at + s.bytes);
        let held = self.held.entry(s.buf).or_default();
        let mut left = vec![];
        for l in held.drain(..) {
            // The whole rows before the slice and behind it stay.
            let before = (from.saturating_sub(l.at) / l.stride).min(l.rows as u64) as usize;
            let behind = (to.saturating_sub(l.at).div_ceil(l.stride)).min(l.rows as u64) as usize;
            left.extend([(0, before), (behind.max(before), l.rows)].into_iter().filter(|(a, b)| a < b).map(|(a, b)| Lying { at: l.at + a as u64 * l.stride, first: l.first + a, rows: b - a, ..l }));
        }
        left.push(Lying { at: from, stride, first, rows, what });
        *held = left;
        Ok(())
    }

    /// The slice holds the run's rows from `first` on of `what`, `words` each.
    fn get(&self, s: Slice, words: usize, first: usize, rows: usize, what: What) -> Said {
        let stride = 4 * words as u64;
        ask(s.bytes == rows as u64 * stride, || format!("{what:?} from {s:?}, not {rows} rows of {stride} bytes"))?;
        let held = self.held.get(&s.buf).map_or(&[][..], |h| h);
        for i in 0..rows {
            let at = s.at + i as u64 * stride;
            let there = held.iter().find(|l| l.at <= at && at < l.at + l.rows as u64 * l.stride);
            let row = there.filter(|l| l.what == what && l.stride == stride && (at - l.at) % stride == 0).map(|l| l.first + ((at - l.at) / stride) as usize);
            ask(row == Some(first + i), || format!("{:?} holds {:?} (its row {row:?}) at byte {at}, not row {} of {what:?}", s.buf, there.map(|l| l.what), first + i))?;
        }
        Ok(())
    }

    fn whole(&self, s: Slice, buf: Buf) -> Said {
        ask(s == Slice { buf, at: 0, bytes: ledger::bytes(self.shape, self.sizes, buf) }, || format!("{s:?}, not the whole of {buf:?}"))
    }

    fn all_filed(&self, block: usize, last: usize) -> Said {
        ask((0..=last).all(|row| self.filed.contains(&(block, row))), || format!("block {block}'s keys are not all filed"))
    }
}

pub(super) fn walk(shape: &Shape, sizes: &Sizes, kernels: &Kernels, plan: &Plan) -> Result<(), String> {
    let (width, d, a, m, count) = (shape.width, shape.delta, shape.attention, shape.moe, plan.run.count);
    let mut w = Walk { shape, sizes, count, held: HashMap::new(), filed: HashSet::new() };
    let embed = Slice { buf: Buf::Embed, at: 0, bytes: (4 * count * width) as u64 };
    w.put(embed, width, 0, count, ("tokens", 0))?;
    let joints = shape.joints();
    let turns = count.div_ceil(sizes.rows);
    // By turn: the joints so far, the blocks whose states were carried on, and the block of the last step.
    let (mut joint, mut states, mut blocks_seen) = (vec![0; turns], vec![vec![]; turns], vec![0; turns]);
    let (mut logits, mut kept) = (0, HashSet::new());
    let asked = match plan.run.logits {
        Rows::None => 0..0,
        Rows::Last => count - 1..count,
        Rows::All => 0..count,
    };
    let stage_of = |s: usize| shape.stages[s] as usize;
    let long = goes_long(sizes, count);
    // Of a long run: how many `Free`s, the place whose helping is walked, and how many helpings were whole.
    let (mut frees, mut place, mut helpings) = (0, 0, 0);
    // Of a matrix whose parts come one after another: whose it is, and how many of them are done.
    let mut under_way: Option<(Buf, usize)> = None;
    // Behind the model's own steps the drafting head's, which `nemo::head`'s tests hold against the formulas.
    let own = plan.steps.iter().position(|step| shape.head && *step == Step::Given).unwrap_or(plan.steps.len());
    ask(shape.head == (own < plan.steps.len()), || "a head without entries".into())?;
    let foreign = |step: &Step| matches!(step, Step::Run { block, .. } if (*block as usize) < shape.blocks.len());
    ask(!plan.steps[own..].iter().any(foreign), || "a block of the model behind the logits".into())?;
    for (i, step) in plan.steps[..own].iter().enumerate() {
        let mut one = || -> Said {
            if let (Some((buf, parts)), false) = (under_way, matches!(step, Step::Run { bind, .. } if Some(bind[1].buf) == under_way.map(|u| u.0))) {
                return Err(format!("{buf:?} is left with {parts} parts done"));
            }
            match step {
                Step::Signal(s) => w.get(Slice { buf: Buf::HostIn, at: 0, bytes: (4 * count * host_words(m.latent, m.used)) as u64 }, host_words(m.latent, m.used), 0, w.count, ("handed", stage_of(*s as usize))),
                Step::Wait(s) => w.put(Slice { buf: Buf::Back, at: 0, bytes: (4 * count * m.used * m.latent) as u64 }, m.used * m.latent, 0, w.count, ("back", stage_of(*s as usize))),
                Step::Free(_) => {
                    frees += 1;
                    Ok(())
                }
                Step::Help(_, p) => {
                    place = *p as usize;
                    Ok(())
                }
                Step::Helped(s) => {
                    ask((frees, helpings) == (2 * turns, 2 * PLACES), || format!("stage {s} with {frees} parts free of its {helpings} helpings"))?;
                    (frees, helpings) = (0, 0);
                    // The CPU has seen to it that every pick stood in a helping.
                    w.put(Slice { buf: Buf::Outs, at: 0, bytes: (4 * count * m.used * m.latent) as u64 }, m.used * m.latent, 0, w.count, ("outs", stage_of(*s as usize)))
                }
                Step::Copy { from, to } if to.buf == Buf::Record => {
                    // The place says what is kept: whatever lies there must be it.
                    let xs = (0..shape.blocks.len()).map(|b| (ledger::Kept::X(b), width, ("x", b)));
                    let others = (0..shape.stages.len()).flat_map(|s| [(ledger::Kept::R(s), width, ("r", stage_of(s))), (ledger::Kept::Picks(s), picked_words(m.used), ("picks", stage_of(s)))]);
                    let (what, words, tag) = xs.chain(others).find(|(k, ..)| ledger::kept(shape, sizes, *k).at == to.at).ok_or("no place of the record")?;
                    ask(to.bytes <= ledger::kept(shape, sizes, what).bytes && kept.insert(to.at), || format!("{what:?} is kept twice or past its room"))?;
                    w.get(*from, words, 0, count, tag)
                }
                Step::Copy { to, .. } => Err(format!("a copy to {to:?}")),
                Step::Given => Err("something is given without a drafting head".into()),
                Step::Run { kernel, bind, groups, block } => {
                    let (b, name) = (*block as usize, kernels.list[*kernel].name.as_str());
                    let pos = plan.uniforms[(bind[0].at / UNIFORM) as usize];
                    let (first, n) = (pos.pos as usize - plan.run.pos, pos.count as usize);
                    let turn = first / sizes.rows;
                    let (begins, ends) = (turn * sizes.rows, count.min((turn + 1) * sizes.rows));
                    ask(n > 0 && first + n <= count, || format!("{name} is told {pos:?}"))?;
                    ask(b >= blocks_seen[turn], || format!("{name} of block {b} behind block {}", blocks_seen[turn]))?;
                    blocks_seen[turn] = b;
                    let own = |t: Tensor| Buf::Weight(b as u8, t);
                    // The query heads that a workgroup takes in a round of many rows.
                    let heads = if a.queries % 8 == 0 { 8 } else { 4 };
                    let bufs = |want: &[Buf]| ask(bind[1..].iter().map(|s| s.buf).eq(want.iter().copied()), || format!("{name} of block {b} binds {:?}", bind[1..].iter().map(|s| s.buf).collect::<Vec<_>>()));
                    let choosing = plan.run.pos + ends > a.top;
                    let kernel = name.split_whitespace().next().unwrap();
                    let dispatch = |want: [usize; 3]| ask(groups.map(|g| g as usize) == want, || format!("{name}: {groups:?} groups, not {want:?}"));
                    // A turn's rows, all of them.
                    let whole_turn = || ask((first, first + n) == (begins, ends), || format!("{name} serves rows {first} to {}", first + n));
                    match kernel {
                        "streams" => {
                            whole_turn()?;
                            let joint = &mut joint[turn];
                            let j = joints.get(*joint).ok_or("more joints than the model has")?;
                            let place = Slice { buf: Buf::Joints, at: *joint as u64 * JOINT_BYTES, bytes: 64 };
                            ask(bind[1] == place && b == j.block as usize, || format!("joint {joint} takes {:?} in block {b}", bind[1]))?;
                            let reads = j.reads.len();
                            let from: Vec<What> = match &j.write {
                                None => vec![("tokens", 0)],
                                Some([part, _]) if part.contains("attn") => vec![("mixed", b)],
                                Some(_) if matches!(shape.blocks[b].ffn, Ffn::Experts(_)) => vec![("shared", b), ("routed", b)],
                                Some(_) => vec![("dense", b)],
                            };
                            let words = if from.len() == 2 { "Two" } else if j.write.is_none() { "Start" } else { "One" };
                            ask(name.contains(words) && bind.len() == 3 + 2 * reads + from.len(), || format!("joint {joint} is {name}"))?;
                            let streams = bind[2 + reads + from.len()];
                            for (s, what) in bind[2 + reads..].iter().zip(&from) {
                                w.get(*s, width, first, n, *what)?;
                            }
                            ask(streams.buf == Buf::Streams, || format!("joint {joint} writes {streams:?}"))?;
                            if *joint > 0 {
                                w.get(streams, 3 * width, first, n, ("streams", *joint - 1))?;
                            }
                            w.put(streams, 3 * width, first, n, ("streams", *joint))?;
                            for (r, read) in j.reads.iter().enumerate() {
                                let of: usize = read.strip_prefix("blk.").map_or(0, |rest| rest.split('.').next().unwrap().parse().unwrap());
                                let (norm, buf, what) = match read.rsplit("hc_").next().unwrap() {
                                    "attn_read.weight" => (Buf::Weight(of as u8, Tensor::MixerNorm), Buf::X, "x"),
                                    "moe_read.weight" => (Buf::Weight(of as u8, Tensor::MoeNorm), Buf::R, "r"),
                                    "ffn_read.weight" => (Buf::Weight(of as u8, Tensor::FfnNorm), Buf::Y, "y"),
                                    _ => (Buf::EndNorm, Buf::X, "f"),
                                };
                                w.whole(bind[2 + r], norm)?;
                                let to = bind[3 + reads + from.len() + r];
                                ask(to.buf == buf, || format!("{read} goes to {to:?}"))?;
                                w.put(to, width, first, n, (what, of))?;
                            }
                            *joint += 1;
                            dispatch([n, 1, 1])
                        }
                        "product" | "joint" => {
                            use Tensor::*;
                            let delta = shape.blocks[b].mixer == Mixer::Delta;
                            let inner = if delta { d.heads * d.value } else { a.queries * a.head };
                            // From, into, by which (rows, columns), with the activation or not.
                            let (from, x, to, y, rows, cols, end) = match bind[1].buf {
                                Buf::Output => (Buf::X, ("f", 0), Buf::HostLogits, ("logits", 0), shape.vocab, width, "Plain"),
                                Buf::Weight(of, t) if of as usize == b => match t {
                                    Input => (Buf::X, ("x", b), Buf::Wide, ("projected", b), if delta { d.rows() } else { a.rows() }, width, "Plain"),
                                    Out => (Buf::Mid, ("heads", b), Buf::U, ("mixed", b), width, inner, "Plain"),
                                    IdxQuery => (Buf::Y, ("normed", b), Buf::IdxQuery, ("queries", b), a.idx_heads * a.idx_key, width, "Plain"),
                                    IdxWeight => (Buf::X, ("x", b), Buf::IdxWeight, ("weights", b), a.idx_heads, width, "Plain"),
                                    Router => (Buf::R, ("r", b), Buf::Logit, ("router", b), m.experts, width, "Plain"),
                                    LatentDown => (Buf::R, ("r", b), Buf::Z, ("z", b), m.latent, width, "Plain"),
                                    LatentUp => (Buf::Sum, ("sum", b), Buf::V, ("routed", b), width, m.latent, "Plain"),
                                    SharedUp => (Buf::Y, ("y", b), Buf::Mid, ("shared hidden", b), m.ff, width, "Phi"),
                                    SharedDown => (Buf::Mid, ("shared hidden", b), Buf::U, ("shared", b), width, m.ff, "Plain"),
                                    DenseUp => (Buf::Y, ("y", b), Buf::Wide, ("dense hidden", b), shape.dense, width, "Phi"),
                                    DenseDown => (Buf::Wide, ("dense hidden", b), Buf::U, ("dense", b), width, shape.dense, "Plain"),
                                    _ => return Err(format!("{t:?} is no matrix")),
                                },
                                other => return Err(format!("{name} of block {b} binds {other:?}")),
                            };
                            bufs(&[bind[1].buf, from, to])?;
                            // The packing of each of its rows, from the file's tensors.
                            let packings: Vec<(Weights, usize)> = match bind[1].buf {
                                Buf::Weight(_, Router | IdxWeight) => vec![(sizes.floats, rows)],
                                Buf::Weight(_, t) => shape.stored(b, t).iter().map(|t| (weights_of(t.typ).unwrap(), t.dims.get(1).map_or(1, |&rows| rows as usize))).collect(),
                                _ => vec![(shape.output(), rows)],
                            };
                            // Those that lie side by side in one packing are one part, which begins at the next multiple of 256 bytes.
                            let mut parts: Vec<Part> = vec![];
                            let (mut done, mut at) = (0, 0);
                            for of in packings.chunk_by(|a, b| a.0 == b.0) {
                                let part = Part { weights: of[0].0, rows: of.iter().map(|p| p.1).sum(), at, first: done };
                                (done, at) = (done + part.rows, at + products::bytes(part.weights, part.rows, cols).next_multiple_of(256));
                                parts.push(part);
                            }
                            ask(done == rows, || format!("{done} rows of {:?}, not {rows}", bind[1].buf))?;
                            let all = ledger::bytes(shape, sizes, bind[1].buf);
                            let nth = under_way.map_or(0, |u| u.1);
                            // As few positions as a pass writes take them together, more of them one after another.
                            let (these, place, meant, shaped) = if parts.len() > 1 && n <= SHORT {
                                let shaped = products::joint_shape(n);
                                (&parts[..], (0, all), format!("joint {parts:?} x{cols} of {rows} {shaped:?}"), shaped)
                            } else {
                                let p = parts.get(nth).ok_or("a matrix with no row left")?;
                                let shaped = sizes.shapes.of(p.weights, p.rows, cols, n);
                                let at = if parts.len() == 1 { String::new() } else { format!(" at {} of {rows}", p.first) };
                                let to = parts.get(nth + 1).map_or(all, |next| next.at as u64);
                                (std::slice::from_ref(p), (p.at as u64, to - p.at as u64), format!("product {:?} {}x{cols} {end} {shaped:?}{at}", p.weights, p.rows), shaped)
                            };
                            ask((bind[1].at, bind[1].bytes) == place, || format!("a matrix from {:?}, not {place:?}", bind[1]))?;
                            ask(name == meant, || format!("{name}, not {meant}, for {:?}", bind[1].buf))?;
                            let tiles: usize = these.iter().map(|p| p.rows.div_ceil(shaped.rows())).sum();
                            ask(groups[0] as usize * shaped.positions() >= n && (groups[1] * groups[2]) as usize >= tiles, || format!("{name}: {groups:?} groups"))?;
                            w.get(bind[2], cols, first, n, x)?;
                            under_way = (nth + these.len() < parts.len()).then_some((bind[1].buf, nth + these.len()));
                            if under_way.is_some() {
                                return Ok(());
                            }
                            if to == Buf::HostLogits {
                                ask(first == asked.start + logits && bind[3].at == (4 * shape.vocab * logits) as u64, || format!("logits of row {first} to {:?}", bind[3]))?;
                                logits += n;
                            } else {
                                whole_turn()?;
                            }
                            w.put(bind[3], rows, first, n, y)
                        }
                        "fetch" => {
                            let whole = Slice { bytes: ledger::bytes(shape, sizes, bind[1].buf), at: 0, ..bind[1] };
                            ask(count == 1 && matches!(bind[1].buf, Buf::Weight(..) | Buf::Output) && bind[1].at == 0 && bind[1].bytes <= whole.bytes, || format!("{:?} is read ahead", bind[1]))?;
                            w.whole(bind[2], Buf::Sink)
                        }
                        "delta" => {
                            bufs(&[Buf::Wide, own(Tensor::Conv), own(Tensor::Heads), Buf::State(b as u8), Buf::Window(b as u8), Buf::Mid])?;
                            w.get(bind[1], d.rows(), first, n, ("projected", b))?;
                            for s in &bind[2..6] {
                                w.whole(*s, s.buf)?;
                            }
                            whole_turn()?;
                            // The first turn reads the run's copy, and each other one what the one before it wrote; the last leaves the
                            // state where the next run looks for it. No turn writes the copy that it reads, nor the run's.
                            let next = delta::copy_behind(plan.run.copy, count, count).unwrap();
                            let left = |turn: usize| if (turns - turn) % 2 == 1 { next as u32 } else { ((next + 1) % delta::COPIES) as u32 };
                            let copies = match turn {
                                0 if count < delta::COPIES => (plan.run.copy as u32, delta::EACH),
                                0 => (plan.run.copy as u32, left(0)),
                                _ => (left(turn - 1), left(turn)),
                            };
                            ask((pos.copy, pos.to) == copies && (turn == 0 || states[turn - 1].contains(&b)), || format!("turn {turn} carries block {b}'s state on by {pos:?}"))?;
                            states[turn].push(b);
                            // More positions than a pass writes are walked with half a head a workgroup, and normed behind it.
                            let long = n > SHORT;
                            ask(name.starts_with("delta long") == long, || format!("{name} for {n} positions"))?;
                            dispatch([if long { 2 } else { 1 } * d.heads, 1, 1])?;
                            w.put(bind[6], d.inner(), first, n, (if long { "heads as they come" } else { "heads" }, b))
                        }
                        "norms" => {
                            bufs(&[own(Tensor::Heads), Buf::Mid])?;
                            w.whole(bind[1], bind[1].buf)?;
                            whole_turn()?;
                            w.get(bind[2], d.inner(), first, n, ("heads as they come", b))?;
                            ask(256 * groups[0] as usize >= n * d.heads, || format!("{name}: {groups:?} groups"))?;
                            w.put(bind[2], d.inner(), first, n, ("heads", b))
                        }
                        "layer" => {
                            bufs(&[own(Tensor::QueryNorm), Buf::X, Buf::Y])?;
                            w.whole(bind[1], bind[1].buf)?;
                            w.get(bind[2], width, first, n, ("x", b))?;
                            whole_turn()?;
                            dispatch([n, 1, 1])?;
                            w.put(bind[3], width, first, n, ("normed", b))
                        }
                        "file" => {
                            bufs(&[own(Tensor::KeyNorm), Buf::Wide, Buf::K(b as u8), Buf::Values(b as u8), Buf::I(b as u8)])?;
                            w.whole(bind[1], bind[1].buf)?;
                            w.get(bind[2], a.rows(), first, n, ("projected", b))?;
                            for s in &bind[3..] {
                                w.whole(*s, s.buf)?;
                            }
                            w.filed.extend((first..first + n).map(|row| (b, row)));
                            dispatch([n, 1, 1])
                        }
                        "scores" => {
                            bufs(&[Buf::IdxQuery, Buf::IdxWeight, Buf::I(b as u8), Buf::Keys])?;
                            w.get(bind[1], a.idx_heads * a.idx_key, first, n, ("queries", b))?;
                            w.get(bind[2], a.idx_heads, first, n, ("weights", b))?;
                            w.whole(bind[3], bind[3].buf)?;
                            w.all_filed(b, first + n - 1)?;
                            let t: usize = name.rsplit(" t").next().unwrap().parse().unwrap();
                            dispatch([sizes.ctx.div_ceil(64), n.div_ceil(t), 1])?;
                            w.put(bind[4], sizes.ctx, first, n, ("keys", b))
                        }
                        "choose" => {
                            bufs(&[Buf::Keys, Buf::Chosen])?;
                            w.get(bind[1], sizes.ctx, first, n, ("keys", b))?;
                            dispatch([n, 1, 1])?;
                            w.put(bind[2], a.top, first, n, ("chosen", b))
                        }
                        "attend" | "values" => {
                            let filed = if kernel == "attend" { Buf::K(b as u8) } else { Buf::Values(b as u8) };
                            let (x, y) = if kernel == "attend" { (Buf::Wide, Buf::Soft) } else { (Buf::Soft, Buf::Classes) };
                            if choosing {
                                bufs(&[x, filed, Buf::Chosen, y])?;
                                w.get(bind[3], a.top, first, n, ("chosen", b))?;
                            } else {
                                bufs(&[x, filed, y])?;
                            }
                            let meant = if kernel == "attend" { attend::scores(a, choosing, attend::way(n)) } else { attend::values(a, choosing, attend::way(n)) };
                            ask(name == meant.name, || format!("{name} where the turn {} choose", if choosing { "does" } else { "does not" }))?;
                            w.whole(bind[2], filed)?;
                            w.all_filed(b, first + n - 1)?;
                            let out = *bind.last().unwrap();
                            if kernel == "attend" {
                                w.get(bind[1], a.rows(), first, n, ("projected", b))?;
                                dispatch(if n < 28 { [a.top.div_ceil(64), n, 1] } else { [a.top.div_ceil(128), n.div_ceil(2), 1] })?;
                                w.put(out, attend::way(n).words(a), first, n, ("z of the attention", b))
                            } else {
                                w.get(bind[1], attend::way(n).words(a), first, n, ("shares", b))?;
                                dispatch([4, a.queries.div_ceil(if n < 28 { 4 } else { heads }), n])?;
                                w.put(out, a.queries * 4 * a.head, first, n, ("classes", b))
                            }
                        }
                        "soft" => {
                            bufs(&[Buf::Soft, Buf::Total])?;
                            ask(name == attend::soft(a, attend::way(n)).name, || format!("{name} for {n} rows"))?;
                            w.get(bind[1], attend::way(n).words(a), first, n, ("z of the attention", b))?;
                            w.put(bind[1], attend::way(n).words(a), first, n, ("shares", b))?;
                            dispatch([if n < 28 { a.queries } else { a.queries.div_ceil(heads) }, n, 1])?;
                            w.put(bind[2], a.queries, first, n, ("total", b))
                        }
                        "join" => {
                            bufs(&[Buf::Classes, Buf::Total, Buf::Mid])?;
                            w.get(bind[1], a.queries * 4 * a.head, first, n, ("classes", b))?;
                            w.get(bind[2], a.queries, first, n, ("total", b))?;
                            dispatch([n, 1, 1])?;
                            w.put(bind[3], a.inner(), first, n, ("heads", b))
                        }
                        "pick" => {
                            bufs(&[Buf::Logit, own(Tensor::Bias), Buf::Slots, Buf::Z, Buf::Picked, Buf::HostIn])?;
                            w.get(bind[1], m.experts, first, n, ("router", b))?;
                            w.whole(bind[2], bind[2].buf)?;
                            let s = shape.stages.iter().position(|&of| of as usize == b).ok_or("picks in a block without experts")?;
                            let stride = (4 * m.experts).next_multiple_of(256);
                            ask(bind[3] == Slice { buf: Buf::Slots, at: (s * stride) as u64, bytes: 4 * m.experts as u64 }, || format!("stage {s}'s slots from {:?}", bind[3]))?;
                            w.get(bind[4], m.latent, first, n, ("z", b))?;
                            whole_turn()?;
                            dispatch([n, 1, 1])?;
                            w.put(bind[5], picked_words(m.used), first, n, ("picks", b))?;
                            w.put(bind[6], host_words(m.latent, m.used), first, n, ("handed", b))
                        }
                        "experts" => {
                            let Ffn::Experts(s) = shape.blocks[b].ffn else { return Err(format!("experts in block {b}")) };
                            w.whole(bind[1], Buf::Experts(s))?;
                            w.get(bind[2], picked_words(m.used), first, n, ("picks", b))?;
                            if name.starts_with("experts up") {
                                bufs(&[Buf::Experts(s), Buf::Picked, Buf::Z, Buf::Hidden])?;
                                w.get(bind[3], m.latent, first, n, ("z", b))?;
                                dispatch([n, m.ff.div_ceil(routed_experts::shape(shape.two(s as usize)[0], false).rows()), m.used])?;
                                w.put(bind[4], m.used * m.ff, first, n, ("hidden", b))
                            } else {
                                bufs(&[Buf::Experts(s), Buf::Picked, Buf::Hidden, Buf::Outs])?;
                                w.get(bind[3], m.used * m.ff, first, n, ("hidden", b))?;
                                dispatch([n, m.latent.div_ceil(routed_experts::shape(shape.two(s as usize)[1], true).rows()), m.used])?;
                                w.put(bind[4], m.used * m.latent, first, n, ("outs", b))
                            }
                        }
                        "helping" => {
                            let Ffn::Experts(s) = shape.blocks[b].ffn else { return Err(format!("experts in block {b}")) };
                            let experts = if place < 8 { Buf::Experts(s) } else { Buf::Scratch };
                            let pairs = sizes.chunk * m.used;
                            w.whole(bind[1], experts)?;
                            let list = (4 * (128 * 4 + 2 * pairs)).next_multiple_of(256);
                            ask(long && bind[2] == Slice { buf: Buf::Lists, at: (place * list) as u64, bytes: list as u64 }, || format!("place {place} is read from {:?}", bind[2]))?;
                            ask((first, n) == (0, count), || format!("{name} serves rows {first} to {}", first + n))?;
                            if name.starts_with("helping up") {
                                bufs(&[experts, Buf::Lists, Buf::Z, Buf::Hidden])?;
                                w.get(bind[3], m.latent, 0, count, ("z", b))?;
                                dispatch([16 / by_expert::SHAPE.positions(), m.ff.div_ceil(by_expert::SHAPE.rows()), 128])?;
                                w.put(bind[4], m.ff, 0, pairs, ("hidden by pairs", 100 * b + place))
                            } else {
                                bufs(&[experts, Buf::Lists, Buf::Hidden, Buf::Outs])?;
                                w.get(bind[3], m.ff, 0, pairs, ("hidden by pairs", 100 * b + place))?;
                                dispatch([16 / by_expert::SHAPE.positions(), m.latent.div_ceil(by_expert::SHAPE.rows()), 128])?;
                                helpings += 1;
                                ask(bind[4] == Slice { buf: Buf::Outs, at: 0, bytes: (4 * count * m.used * m.latent) as u64 }, || format!("the outputs go to {:?}", bind[4]))
                            }
                        }
                        "routed" => {
                            let (others, what) = if long { (Buf::Outs, "outs") } else { (Buf::Back, "back") };
                            bufs(&[Buf::Outs, others, Buf::Picked, own(Tensor::RoutedNorm), Buf::Sum])?;
                            w.get(bind[1], m.used * m.latent, first, n, ("outs", b))?;
                            w.get(bind[2], m.used * m.latent, first, n, (what, b))?;
                            w.get(bind[3], picked_words(m.used), first, n, ("picks", b))?;
                            w.whole(bind[4], bind[4].buf)?;
                            whole_turn()?;
                            dispatch([n, 1, 1])?;
                            w.put(bind[5], m.latent, first, n, ("sum", b))
                        }
                        other => Err(format!("a kernel {other} that the walk does not know")),
                    }
                }
            }
        };
        one().map_err(|e| format!("step {i}: {e}"))?;
    }
    // Everything has been done, once.
    ask(joint.iter().all(|&joint| joint == joints.len()), || format!("{joint:?} joints of {}", joints.len()))?;
    let deltas: Vec<usize> = (0..shape.blocks.len()).filter(|&b| shape.blocks[b].mixer == Mixer::Delta).collect();
    ask(states.iter().all(|of| *of == deltas), || format!("the states of blocks {states:?} were carried on"))?;
    ask(logits == asked.len(), || format!("{logits} rows of logits for {asked:?}"))?;
    let records = if sizes.record { shape.blocks.len() + 2 * shape.stages.len() } else { 0 };
    ask(kept.len() == records, || format!("{} parts kept for a check, not {records}", kept.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The walk finds what it is for: each fault is one that `check` lets pass.
    #[test]
    fn a_plan_with_a_fault_is_found() {
        let shape = Shape::small(6);
        let sizes = Sizes { scratch: 0, ..super::super::tests::sizes(&shape, 4, 4, false) };
        let kernels = Kernels::of(&shape, &sizes);
        let good = plan(&shape, &sizes, &kernels, Run { pos: 0, count: 9, copy: 0, logits: Rows::All });
        assert_eq!(walk(&shape, &sizes, &kernels, &good), Ok(()));
        let place = |name: &str, block: u8, nth: usize| good.steps.iter().enumerate().filter(|(_, s)| matches!(s, Step::Run { kernel, block: b, .. } if *b == block && kernels.list[*kernel].name.starts_with(name))).nth(nth).unwrap().0;
        let says = |change: &dyn Fn(&mut Vec<Step>), words: &str| {
            let mut bad = good.clone();
            change(&mut bad.steps);
            assert_eq!(check(&bad, &kernels, &|buf| ledger::bytes(&shape, &sizes, buf)), Ok(()), "{words}");
            let said = walk(&shape, &sizes, &kernels, &bad).unwrap_err();
            assert!(said.contains(words), "{said}, not {words}");
        };
        // A block's input product left out: the state is fed the block's before.
        says(&|s| drop(s.remove(place("product", 1, 0))), "not row 0 of (\"projected\", 1)");
        // The second chunk's experts left out: their rows are an earlier stage's.
        says(&|s| drop(s.remove(place("experts down", 3, 1))), "not row 4 of (\"outs\", 3)");
        // Another block's weights.
        let other = |s: &mut Vec<Step>| {
            let Step::Run { bind, .. } = &mut s[place("product", 4, 0)] else { unreachable!() };
            bind[1].buf = Buf::Weight(1, Tensor::Input);
        };
        says(&other, "block 4 binds Weight(1, Input)");
        // The attention before the keys are filed.
        let late = |s: &mut Vec<Step>| {
            let (from, to) = (place("file", 2, 0), place("join", 2, 2));
            let file = s.remove(from);
            s.insert(to, file);
        };
        says(&late, "keys are not all filed");
        // Of a long run: a helping that reads another place's hidden values, the shared expert's end that is not there yet.
        let sizes = Sizes { scratch: 3, ..sizes.clone() };
        let kernels = Kernels::of(&shape, &sizes);
        let long = plan(&shape, &sizes, &kernels, Run { pos: 0, count: 9, copy: 0, logits: Rows::All });
        assert_eq!(walk(&shape, &sizes, &kernels, &long), Ok(()));
        let stage = &long.helpings()[1];
        assert_eq!((stage.stage, stage.free.len(), stage.help.len(), stage.help[3].len()), (1, 2, 16, 2));
        let mut bad = long.clone();
        let (from, to) = (stage.help[2].start, stage.help[9].start);
        bad.steps.swap(from, to);
        let said = walk(&shape, &sizes, &kernels, &bad).unwrap_err();
        assert!(said.contains("not the whole of") || said.contains("binds"), "{said}");
        // Of a long run of three turns, the last of one row: a turn's sum of the picks made of the turn's before, a joint with the numbers
        // of the next, a later turn that goes on from the copy the run began from.
        let turns = Sizes { rows: 4, long: 160, ..sizes.clone() };
        let good = plan(&shape, &turns, &kernels, Run { pos: 0, count: 9, copy: 3, logits: Rows::All });
        assert_eq!(walk(&shape, &turns, &kernels, &good), Ok(()));
        assert_eq!(good.helpings()[2].free.len(), 6);
        let nth = |name: &str, block: u8, nth: usize| good.steps.iter().enumerate().filter(|(_, s)| matches!(s, Step::Run { kernel, block: b, .. } if *b == block && kernels.list[*kernel].name.starts_with(name))).nth(nth).unwrap().0;
        let parts = |change: &dyn Fn(&mut Plan), words: &str| {
            let mut bad = good.clone();
            change(&mut bad);
            assert_eq!(check(&bad, &kernels, &|buf| ledger::bytes(&shape, &turns, buf)), Ok(()), "{words}");
            let said = walk(&shape, &turns, &kernels, &bad).unwrap_err();
            assert!(said.contains(words), "{said}, not {words}");
        };
        let bound = |plan: &mut Plan, step: usize, binding: usize, change: &dyn Fn(&mut Slice)| match &mut plan.steps[step] {
            Step::Run { bind, .. } => change(&mut bind[binding]),
            _ => unreachable!(),
        };
        parts(&|p| bound(p, nth("routed", 3, 1), 3, &|s| s.at = 0), "not row 4 of (\"picks\", 3)");
        parts(&|p| bound(p, nth("streams", 3, 1), 1, &|s| s.at += JOINT_BYTES), "takes");
        parts(&|p| drop(p.steps.remove(nth("product", 1, 2))), "not row 4 of (\"projected\", 1)");
        let first = good.uniforms[0].pos;
        parts(&|p| p.uniforms.iter_mut().filter(|of| of.pos == first + 4).for_each(|of| of.copy = 3), "turn 1 carries block 0's state on");
        // Of a matrix in several packings: in a pass that writes the product of another block's, and one of part of it; in a longer run one of its
        // parts left out, and one that takes the rows of the next.
        let mixed = crate::nemo::tiny::mixed(Shape::nano());
        let sizes = super::super::tests::sizes(&mixed, 64, 128, false);
        let kernels = Kernels::of(&mixed, &sizes);
        let good = plan(&mixed, &sizes, &kernels, Run { pos: 0, count: 3, copy: 0, logits: Rows::Last });
        assert_eq!(walk(&mixed, &sizes, &kernels, &good), Ok(()));
        let joints: Vec<usize> = (0..good.steps.len()).filter(|&at| matches!(&good.steps[at], Step::Run { kernel, .. } if kernels.list[*kernel].name.starts_with("joint"))).collect();
        assert!(joints.len() > 1, "matrices in several packings");
        let Step::Run { kernel: another, .. } = good.steps[joints[1]] else { unreachable!() };
        for (change, words) in [(&(|kernel: &mut usize, _: &mut Vec<Slice>| *kernel = another) as &dyn Fn(&mut usize, &mut Vec<Slice>), "not joint"), (&|_, bind| bind[1].bytes -= 256, "a matrix from")] {
            let mut bad = good.clone();
            let Step::Run { kernel, bind, .. } = &mut bad.steps[joints[0]] else { unreachable!() };
            change(kernel, bind);
            assert_eq!(check(&bad, &kernels, &|buf| ledger::bytes(&mixed, &sizes, buf)), Ok(()), "{words}");
            let said = walk(&mixed, &sizes, &kernels, &bad).unwrap_err();
            assert!(said.contains(words), "{said}, not {words}");
        }
        let good = plan(&mixed, &sizes, &kernels, Run { pos: 0, count: SHORT + 1, copy: 0, logits: Rows::Last });
        assert_eq!(walk(&mixed, &sizes, &kernels, &good), Ok(()));
        assert!(!good.steps.iter().any(|step| matches!(step, Step::Run { kernel, .. } if kernels.list[*kernel].name.starts_with("joint"))));
        let at = good.steps.iter().position(|step| matches!(step, Step::Run { kernel, .. } if kernels.list[*kernel].name.contains(" at 0 of "))).expect("a matrix in parts");
        let parts = good.steps[at..].iter().take_while(|step| matches!(step, Step::Run { kernel, .. } if kernels.list[*kernel].name.contains(" of "))).count();
        for (change, words) in [(&(|s: &mut Vec<Step>| drop(s.remove(at + 1))) as &dyn Fn(&mut Vec<Step>), "a matrix from"), (&|s| s.swap(at, at + 1), "a matrix from"), (&|s| drop(s.drain(at + 1..at + parts)), "left with 1 parts done")] {
            let mut bad = good.clone();
            change(&mut bad.steps);
            let said = walk(&mixed, &sizes, &kernels, &bad).unwrap_err();
            assert!(said.contains(words), "{said}, not {words}");
        }
        // A state carried on twice.
        says(&|s| s.insert(place("delta", 3, 0), s[place("delta", 3, 0)].clone()), "were carried on");
    }
}
