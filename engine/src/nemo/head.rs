//! The model's drafting head, a file of its own that a load takes beside the model's: one more block, which guesses the token behind the
//! next. For the token at a position it takes the token's embedding and what the model's output matrix read behind the position before:
//!
//! ```text
//! x = EmbedIn (RMS(embedding) * EmbedNorm) + StateIn (RMS(before) * StateNorm)
//! r = x + attention(RMS(x) * MixerNorm)            keys, values and an indexer of its own, over every position of the text
//! o = RMS(r + experts(RMS(r) * FfnNorm, RMS(x) * MoeNorm)) * HeadNorm        the logits behind the token: output matrix times o
//! ```
//!
//! For a further draft `before` is its own o. What it says decides only which tokens are tried: no number of the model's follows from it.
//!
//! It must have seen every position, so each run of the model files the head's keys and values for its own (`plan`, the entries), whose
//! `before` is then the model's true one. Its experts are a stage behind the model's for the store, for VRAM's slots and for the trades.
//! Going back needs nothing: what is filed behind the place is filed again, and `Buf::Before` goes with the state's copies.
//!
//! It drafts among a part of the vocabulary (`LIST`), and among what else the text held last (`Seen`).

use super::pass::Kind;
use super::plan::{self, Buf, Plan, Sizes, Slice};
use super::shape::{ARCH, EMBEDDING, OUTPUT, Shape, has_these};
use super::{Nemo, embed::Pages};
use crate::gguf::{self, BF16, Gguf, Q8_0};
use crate::kquants::Kq;
use crate::nemo_kernels::NONE;
use crate::nemo_kernels::carry::OWN;
use crate::nemo_kernels::products;
use crate::report::Stats;
use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::time::Instant;

/// It drafts among the first so many tokens of the vocabulary: the output matrix over all of the real model's takes four times as long,
/// and nine in ten tokens of its own replies lie here.
pub const LIST: usize = 1 << 16;
/// And among so many others at most, those that the text held last. A reply's rarer tokens are mostly ones that its text holds already, a
/// name or a word of the request: with them it is 97 in a hundred. A text of 18,756 tokens held 265 of them.
pub const SEEN: usize = 2048;
/// Their rows of the output matrix that go to `Buf::Seen` before a draft at most: behind a long prompt many are due.
const ROWS: usize = if cfg!(test) { 3 } else { 32 };
/// The likeliest tokens among which a draft's share is reckoned.
const AMONG: usize = 10;
/// Bytes at each end of a table by which the head's copy of it is held against the model's.
const ENDS: usize = if cfg!(test) { 1 << 10 } else { 1 << 16 };

/// What a load with the head keeps for it.
#[derive(Default)]
pub(super) struct Head {
    /// The plans of its steps, one for each list of them.
    plans: Vec<Plan>,
    /// The experts that its steps picked since the text's end moved, by the store's numbers.
    pub(super) picked: Vec<u32>,
    /// Its steps, their picks and their time: the model's own counts are of its passes alone.
    pub(super) stats: Stats,
    /// Whether a step of it failed since the load: the log was told.
    pub(super) failed: bool,
    pub(super) seen: Seen,
}

/// The text's tokens that the list has not, each at a place of `Buf::Seen`.
#[derive(Default)]
pub(super) struct Seen {
    places: Vec<Place>,
    /// By token.
    at: HashMap<u32, usize>,
    /// Places whose rows are not on their way yet, those of the text's last tokens behind.
    due: Vec<usize>,
    /// Tokens so far.
    time: u64,
}

struct Place {
    token: u32,
    /// When the text held it last.
    last: u64,
    /// Whether the token's row is there before the next draft.
    there: bool,
}

impl Seen {
    /// The text goes on by these tokens, or by some of them: nothing hangs on it. For one that finds no place the one leaves that the text
    /// has not held for longest.
    pub(super) fn takes(&mut self, tokens: &[u32], sizes: &Sizes) {
        for &token in tokens.iter().filter(|&&token| token as usize >= sizes.list && sizes.seen > 0) {
            self.time += 1;
            if let Some(&at) = self.at.get(&token) {
                self.places[at].last = self.time;
                continue;
            }
            let new = Place { token, last: self.time, there: false };
            let at = if self.places.len() < sizes.seen {
                self.places.push(new);
                self.places.len() - 1
            } else {
                let at = (0..sizes.seen).min_by_key(|&at| self.places[at].last).expect("a place");
                self.at.remove(&std::mem::replace(&mut self.places[at], new).token);
                self.due.retain(|&due| due != at);
                at
            };
            self.at.insert(token, at);
            self.due.push(at);
        }
    }

    /// By place its token, where the token's row is there.
    pub(super) fn tokens(&self) -> impl Iterator<Item = Option<u32>> + '_ {
        self.places.iter().map(|place| place.there.then_some(place.token))
    }

    /// The copies that bring the next rows due into `Buf::Seen`.
    fn brings(&mut self, shape: &Shape, sizes: &Sizes) -> Vec<(Slice, Slice)> {
        let (weights, width) = (shape.output(), shape.width);
        let slice = |buf: Buf, (at, bytes): (usize, usize)| Slice { buf, at: at as u64, bytes: bytes as u64 };
        let mut copies = vec![];
        for at in self.due.split_off(self.due.len().saturating_sub(ROWS)) {
            self.places[at].there = true;
            let from = products::row(weights, shape.vocab, width, self.places[at].token as usize);
            let to = products::row(weights, sizes.seen, width, at);
            copies.extend(from.into_iter().zip(to).map(|(from, to)| (slice(Buf::Output, from), slice(Buf::Seen, to))));
        }
        copies
    }
}

/// The token that the head holds likeliest, and how much of the ten likeliest's probability is its.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Draft {
    pub token: u32,
    pub share: f64,
}

/// The likeliest of the vocabulary's first tokens, whose logits `list` has, and of these others with theirs, of equals the lowest.
fn likeliest(list: &[f32], seen: impl Iterator<Item = (u32, f32)>) -> Draft {
    let mut best = [(f32::NEG_INFINITY, 0u32); AMONG];
    let look = |best: &mut [(f32, u32); AMONG], (token, v): (u32, f32)| {
        let above = |b: &(f32, u32)| v > b.0 || v == b.0 && token < b.1;
        if above(&best[AMONG - 1]) {
            let at = best.iter().position(above).expect("above the last");
            best.copy_within(at..AMONG - 1, at + 1);
            best[at] = (v, token);
        }
    };
    const SOME: usize = 64;
    for (i, some) in list.chunks(SOME).enumerate() {
        // Hardly any has one of the ten: looked through at once.
        let least = best[AMONG - 1].0;
        if some.iter().fold(false, |any, &v| any | (v > least)) {
            (0..).zip(some).for_each(|(j, &v)| look(&mut best, ((i * SOME) as u32 + j, v)));
        }
    }
    seen.for_each(|one| look(&mut best, one));
    let all: f64 = best.iter().map(|b| (b.0 as f64 - best[0].0 as f64).exp()).sum();
    Draft { token: best[0].1, share: 1.0 / all }
}

/// `count` weights of a table from its weight `first` on.
fn some_of(t: &gguf::Tensor, first: usize, count: usize) -> io::Result<Vec<f32>> {
    let (file, mut pages) = (crate::store::open_unbuffered(&t.file)?, Pages::default());
    let all = t.dims.iter().product::<u64>();
    let bytes = |weights: usize| (weights as u64 * t.bytes() as u64 / all) as usize;
    let stored = pages.read(&file, t.offset + bytes(first) as u64, bytes(count))?;
    Ok(match t.typ {
        Q8_0 => crate::cpu::q8_row(stored),
        BF16 => stored.chunks_exact(2).map(|half| f32::from_le_bytes([0, 0, half[0], half[1]])).collect(),
        typ => {
            let mut out = vec![0.0; count];
            Kq::of(typ).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("a table in {}", gguf::type_name(typ))))?.dequantize(stored, &mut out);
            out
        }
    })
}

/// Whether two tables of one model in two packings can be of the same numbers: at either end they differ by a tenth of their squares' sum
/// at the most. Those of a packing of 3 bits differ by some hundredths, those of another model by twice the sum.
fn alike(a: &gguf::Tensor, b: &gguf::Tensor) -> io::Result<bool> {
    let all = a.dims.iter().product::<u64>() as usize;
    if a.dims != b.dims {
        return Ok(false);
    }
    let some = (ENDS / 256 * 256).min(all);
    for first in [0, all - some] {
        let (a, b) = (some_of(a, first, some)?, some_of(b, first, some)?);
        let [apart, whole] = [a.iter().zip(&b).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>(), a.iter().map(|a| (*a as f64).powi(2)).sum()];
        if !(apart <= 0.1 * whole) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// What the load reads of the model with the head in the file `path`: the entries of the model's own tensors and of the head's block. The
/// head's copies of the embedding and of the output matrix must be the model's, and are read no second time; of a model in other packings
/// than the head's they must be alike, and the head goes by the model's. `shape`, the model's, has the head from here on.
pub(super) fn joined(g: &Gguf, shape: &mut Shape, path: &Path) -> io::Result<Gguf> {
    let named = |what: String| io::Error::new(io::ErrorKind::InvalidData, format!("the drafting head {}: {what}", path.display()));
    let head = gguf::read(path).map_err(|e| io::Error::new(e.kind(), format!("the drafting head: {e}")))?;
    of_the_model(g, shape, &head).map_err(named)?;
    shape.head = true;
    has_these(&head, &shape.head_tensors()).map_err(named)?;
    for name in [EMBEDDING, OUTPUT] {
        let (own, model) = (&head.tensors[name], &g.tensors[name]);
        let bytes = own.bytes();
        let ends = |t: &gguf::Tensor| -> io::Result<Vec<u8>> {
            let (file, mut pages, some) = (crate::store::open_unbuffered(&t.file)?, Pages::default(), ENDS.min(bytes));
            let first = pages.read(&file, t.offset, some)?.to_vec();
            Ok([&first, pages.read(&file, t.offset + (bytes - some) as u64, some)?].concat())
        };
        let same = if model.typ == own.typ { model.bytes() == bytes && ends(own)? == ends(model)? } else { alike(own, model)? };
        if !same {
            return Err(named(format!("its tensor {name} is not the model's")));
        }
    }
    let mut tensors: HashMap<String, gguf::Tensor> = g.tensors.iter().map(|(name, t)| (name.clone(), t.clone())).collect();
    tensors.extend(head.tensors.into_iter().filter(|(name, _)| !g.tensors.contains_key(name)));
    Ok(Gguf { tensors, ..Gguf::default() })
}

/// Whether the file's settings are those of a drafting head of this very model.
pub(super) fn of_the_model(g: &Gguf, shape: &Shape, head: &Gguf) -> Result<(), String> {
    if head.strings.get("general.architecture").map(String::as_str) != Some(ARCH) {
        return Err(format!("the file's architecture is not {ARCH}"));
    }
    let key = |name: &str| format!("{ARCH}.{name}");
    for (name, want) in [("block_count", shape.blocks.len() as u64 + 1), ("nextn_predict_layers", 1)] {
        match head.ints.get(&key(name)) {
            Some(&n) if n == want => {}
            other => return Err(format!("setting {ARCH}.{name} is {}, and a head of this model has {want}", other.map_or("missing".into(), |n| n.to_string()))),
        }
    }
    // What the head's own block adds to the lists of a number for each block.
    let own = [("feed_forward_length", 0), ("expert_feed_forward_length", shape.moe.ff as u64), ("attention.head_count_kv", 1)];
    for (name, last) in own {
        let want = g.arrays.get(&key(name)).map(|list| [&list[..], &[last]].concat());
        if head.arrays.get(&key(name)) != want.as_ref() {
            return Err(format!("setting {ARCH}.{name} is not the model's with {last} for the head's block behind it"));
        }
    }
    let but = |name: &str| ["block_count", "nextn_predict_layers"].into_iter().chain(own.map(|o| o.0)).any(|but| *name == key(but));
    let others = |a: &Gguf, b: &Gguf| -> Option<String> {
        fn first<V: PartialEq>(a: &HashMap<String, V>, b: &HashMap<String, V>) -> Vec<String> {
            a.iter().filter(|(name, v)| name.starts_with(ARCH) && b.get(*name) != Some(v)).map(|(name, _)| name.clone()).collect()
        }
        let all = [first(&a.ints, &b.ints), first(&a.floats, &b.floats), first(&a.strings, &b.strings), first(&a.arrays, &b.arrays)].concat();
        all.into_iter().filter(|name| !but(name)).min()
    };
    match others(head, g).or_else(|| others(g, head)) {
        Some(name) => Err(format!("setting {name} is not as the model has it")),
        None => Ok(()),
    }
}

impl Nemo {
    /// Whether the model's drafting head is loaded beside it.
    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }

    /// Says in the log, once, that a step of the head failed: the reply goes on without its drafts.
    pub(super) fn head_failed(&mut self, why: &io::Error) {
        if let Some(head) = self.head.as_mut().filter(|head| !head.failed) {
            head.failed = true;
            eprintln!("  the drafting head could not draft: {why}. The text goes on without its drafts, and this is not said again");
        }
    }

    /// A step of the head for `token`, `nth` places behind the text's end: with 0 the text's next token, then each draft that the step before
    /// gave. The text stays where it is; the run of the model that follows files the true entries over these. An error costs the draft alone.
    pub fn draft(&mut self, token: u32, nth: usize) -> io::Result<Draft> {
        let mut head = self.head.take().ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "no drafting head was loaded"))?;
        let (routed, z) = (std::mem::take(&mut self.routed), std::mem::take(&mut self.z));
        std::mem::swap(&mut self.stats, &mut head.stats);
        let step = self.drafted(&mut head, token, nth);
        std::mem::swap(&mut self.stats, &mut head.stats);
        (self.routed, self.z, self.head) = (routed, z, Some(head));
        step
    }

    fn drafted(&mut self, head: &mut Head, token: u32, nth: usize) -> io::Result<Draft> {
        let (t0, m, pos) = (Instant::now(), self.shape.moe, self.pos + nth);
        self.takes(&vec![token; nth + 1])?; // as many places
        self.makes_room(pos + 1, 1)?;
        self.exec.ended(); // what is behind a run's logits reads its embeddings
        self.embed.rows(&[token], self.exec.host(Slice { buf: Buf::Embed, at: 0, bytes: 4 * self.shape.width as u64 }))?;
        let rows = head.seen.brings(&self.shape, &self.sizes);
        if !rows.is_empty() {
            self.exec.copy(&rows);
        }
        let run = plan::Run { pos, count: 1, copy: if nth == 0 { self.copy } else { OWN[(nth - 1) % 2] }, logits: plan::Rows::None };
        let plan = match head.plans.iter().position(|p| p.has_steps_of(&self.shape, &self.sizes, run)) {
            Some(at) => {
                let mut plan = head.plans.swap_remove(at);
                plan.goes_to(run);
                plan
            }
            None => plan::draft(&self.shape, &self.sizes, &self.kernels, run.pos, run.copy),
        };
        self.routed = vec![0; m.used];
        let others = self.stats.ssd + self.stats.cpu_experts;
        let done = self.carry(&plan, Kind::Written, &mut |_| true);
        head.plans.push(plan);
        done?;
        let picked = self.routed.iter().map(|&e| (self.shape.stages.len() * m.experts) as u32 + e);
        // Uses that end no token: the next run of the model does.
        self.recent.also(picked.clone());
        self.store.touch(&picked.clone().collect::<Vec<u32>>());
        if nth == 0 {
            head.picked.clear();
        }
        head.picked.extend(picked);
        self.exec.ended();
        let list = self.sizes.list;
        let (first, behind) = self.logits(0..1).split_at(list);
        let seen = head.seen.tokens().zip(behind).filter_map(|(token, &v)| Some((token?, v)));
        let draft = likeliest(first, seen);
        self.stats.tokens += 1;
        self.stats.gpu += t0.elapsed().as_secs_f64() - (self.stats.ssd + self.stats.cpu_experts - others);
        Ok(draft)
    }

    /// Of the experts that the head's last steps had from RAM the one used most lately, unless it comes already: a pass brings one of them
    /// into VRAM at most.
    pub(super) fn wanted_by_the_head(&self) -> Option<u32> {
        let picked = &self.head.as_ref()?.picked;
        let comes = |id: u32| self.chosen.pairs.iter().any(|&(up, _)| up == id);
        let there = picked.iter().copied().filter(|&id| self.slot[id as usize] == NONE && self.store.holds(id) && !comes(id));
        there.max_by(|&a, &b| self.recent.of(a).total_cmp(&self.recent.of(b)).then(b.cmp(&a)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The likeliest and its share are those of all tokens sorted, with equals in plenty, wherever the ten lie.
    #[test]
    fn the_likeliest_of_a_list_and_others() {
        let mut state = 7u64;
        let mut next = move |below: u64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % below
        };
        for turn in 0..400 {
            let (list, values) = ([10, 63, 64, 65, 700][turn % 5], [3, 40, 1 << 20][turn % 3]);
            let mut one = |_| next(values) as f32 / 1024.0 - 7.0;
            let logits: Vec<f32> = (0..list).map(&mut one).collect();
            // The others stand in no order.
            let seen: Vec<(u32, f32)> = (0..turn % 7).map(|i| ((list + (i * 5 + 3) % 7) as u32, one(i))).collect();
            let mut all: Vec<(u32, f32)> = (0..).zip(logits.iter().copied()).chain(seen.iter().copied()).collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let share = 1.0 / all[..AMONG].iter().map(|a| (a.1 as f64 - all[0].1 as f64).exp()).sum::<f64>();
            let got = likeliest(&logits, seen.into_iter());
            assert!(got.token == all[0].0 && (got.share / share - 1.0).abs() < 1e-12, "turn {turn}: {got:?}, not {:?} with {share}", all[0]);
        }
    }
}
