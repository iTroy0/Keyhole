//! What a file of this architecture is: its blocks, its stages and every size the kernels and the plan take (`Shape::of`),
//! and by what name, shape and type each weight stands in the file (`Shape::tensors`). A file that says anything else than
//! what the kernels compute is refused in words that name the setting or the tensor.
//!
//! The matrices of the 4-bit file are in Q8_0 and its experts in MXFP4. Another file may have each of these tensors in a packing of its
//! own (`Shape::packings`).

use super::plan::Tensor;
use crate::gguf::{self, BF16, Gguf, F32, MXFP4, Q8_0};
use crate::kquants::Kq;
use crate::nemo_kernels::experts::Two;
use crate::nemo_kernels::products::Weights;
use crate::nemo_kernels::streams::JOINT;
use crate::store::{Experts, Packing, Place, Rooms};
use crate::tiers::Trace;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io;
use std::ops::Range;
use std::path::PathBuf;

/// The embedding and the output matrix, by their names in a file.
pub const EMBEDDING: &str = "token_embd.weight";
pub const OUTPUT: &str = "output.weight";

/// The architecture's name in a file, before the name of each of its settings.
pub const ARCH: &str = "nemochonk";

/// The greatest size a setting may give: the most workgroups of a dispatch on every card, for some kernels take one for each
/// head or for each two rows of an expert. No product of three such sizes passes 64 bits, whatever a damaged file says.
const MOST: u64 = 65_535;

/// ggml's packings of blocks of 256 weights that a matrix or an expert may be in, beside those of the 4-bit file.
pub const PACKED: [Kq; 9] = [Kq::Q4k, Kq::Iq4xs, Kq::Iq3s, Kq::Iq3xxs, Kq::Iq2s, Kq::Iq2xs, Kq::Iq2xxs, Kq::Iq1m, Kq::Iq1s];

/// How the kernels name the packing of a tensor of ggml type `typ`; None for one they do not compute.
pub fn weights_of(typ: u32) -> Option<Weights> {
    match typ {
        F32 => Some(Weights::F32),
        BF16 => Some(Weights::Bf16),
        Q8_0 => Some(Weights::Q8),
        MXFP4 => Some(Weights::Mxfp4),
        _ => PACKED.into_iter().find(|kq| kq.typ() == typ).map(Weights::Kq),
    }
}

/// What mixes the positions in a block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mixer {
    Delta,
    Attention,
}

/// A block's feed-forward part.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ffn {
    None,
    Dense,
    /// Experts, and the stage's number.
    Experts(u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Block {
    pub mixer: Mixer,
    pub ffn: Ffn,
}

/// The residual streams, the DeltaProduct's updates a token and its convolution's taps: fixed in the makers' code, and the
/// load refuses a file that says otherwise.
pub const STREAMS: usize = 3;
pub const UPDATES: usize = 3;
pub const TAPS: usize = 4;

/// The Gated DeltaProduct.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Delta {
    pub heads: usize,
    /// Numbers of a query and of a key: the rows of a head's state.
    pub key: usize,
    /// Numbers of a value: the columns of a head's state.
    pub value: usize,
}

impl Delta {
    /// The projections that go through the convolution: queries, then each update's keys, then each update's values.
    pub fn channels(&self) -> usize {
        self.heads * (self.key + UPDATES * (self.key + self.value))
    }

    /// Rows of a block's one input product: the channels, the gate, the updates' strengths, the decay's input.
    pub fn rows(&self) -> usize {
        self.channels() + self.heads * (self.value + UPDATES + 1)
    }

    /// Numbers of the heads' outputs together.
    pub fn inner(&self) -> usize {
        self.heads * self.value
    }

    /// Numbers of a block's state.
    pub fn state(&self) -> usize {
        self.heads * self.key * self.value
    }

    /// Numbers of a block's window: the raw projections of the last positions the convolution looks back to.
    pub fn window(&self) -> usize {
        (TAPS - 1) * self.channels()
    }
}

/// The attention and its indexer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Attention {
    /// Query heads; they share one key and one value a position.
    pub queries: usize,
    /// Numbers of a query, of the key and of the value.
    pub head: usize,
    pub idx_heads: usize,
    pub idx_key: usize,
    /// The most positions the attention reads.
    pub top: usize,
}

impl Attention {
    /// Rows of a block's one input product: the queries, the key, the value, the indexer's key before its norm.
    pub fn rows(&self) -> usize {
        self.queries * self.head + 2 * self.head + self.idx_key
    }

    /// Numbers of the heads' outputs together.
    pub fn inner(&self) -> usize {
        self.queries * self.head
    }
}

/// The routed experts.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Moe {
    pub experts: usize,
    pub used: usize,
    /// Numbers of an expert's input and output.
    pub latent: usize,
    /// Hidden values of an expert and of the shared expert.
    pub ff: usize,
    /// What the picks' weights are multiplied by after they are divided by their sum.
    pub scale: f32,
}

/// What the file asks of the sampler.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Drawn {
    pub temperature: f64,
    pub top_p: f64,
    pub min_p: f64,
}

/// A tensor of the file: its dimensions as stored, the length of a row first, without ones at the end.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Stored {
    pub name: String,
    pub dims: Vec<u64>,
    pub typ: u32,
}

/// A place where the streams are written, read, or both in one kernel (`nemo_kernels::streams`), by the names of the
/// tensors that hold its numbers.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Joint {
    /// The block whose part is written; 0 for the embedding.
    pub block: u8,
    /// How much of the part's output each stream takes, and the matrix that says what the streams keep; none where the
    /// embedding is written, which all three take whole.
    pub write: Option<[String; 2]>,
    /// One or two reads: each stream's share.
    pub reads: Vec<String>,
}

impl Joint {
    /// The joint's numbers as `streams` binds them; `floats` gives a tensor's.
    pub fn numbers(&self, floats: &mut dyn FnMut(&str) -> io::Result<Vec<f32>>) -> io::Result<[f32; JOINT]> {
        let mut all = [0.0; JOINT];
        if let Some([write, mix]) = &self.write {
            all[..STREAMS].copy_from_slice(&floats(write)?);
            let mix = floats(mix)?;
            (0..STREAMS).for_each(|k| all[4 + k] = mix[(STREAMS + 1) * k]);
        }
        for (i, read) in self.reads.iter().enumerate() {
            all[8 + 4 * i..][..STREAMS].copy_from_slice(&floats(read)?);
        }
        Ok(all)
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Shape {
    /// The model's own.
    pub blocks: Vec<Block>,
    /// Each stage's block.
    pub stages: Vec<u8>,
    pub width: usize,
    pub vocab: usize,
    /// Added to the mean square in every RMS norm, and to the variance in the indexer's norms.
    pub eps_rms: f32,
    pub eps_ln: f32,
    pub delta: Delta,
    pub attention: Attention,
    pub moe: Moe,
    /// Hidden values of a dense feed-forward part.
    pub dense: usize,
    pub drawn: Drawn,
    /// Whether the drafting head is loaded beside the model (`nemo::head`): one block behind the model's, an attention with a stage
    /// of experts of its own behind the model's stages.
    pub head: bool,
    pub packings: Packings,
}

/// What of a file is not in the packings of the 4-bit one: nothing of that one itself (`Shape::with`).
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Packings {
    /// The ggml types of those matrices and experts, by their tensors' names.
    types: HashMap<String, u32>,
    /// Of a block's matrix the packings of its rows, each with how many are in it, one behind another; and by stage those of its experts.
    rows: HashMap<(usize, Tensor), Vec<(Weights, usize)>>,
    experts: Vec<Two>,
}

impl Shape {
    /// A block, the head's behind the model's.
    pub fn block(&self, block: usize) -> Block {
        assert!(self.all_blocks().contains(&block), "block {block} of {:?}", self.all_blocks());
        self.blocks.get(block).copied().unwrap_or(Block { mixer: Mixer::Attention, ffn: Ffn::Experts(self.stages.len() as u8) })
    }

    /// The blocks and the stages with the head's, where it is loaded.
    pub fn all_blocks(&self) -> Range<usize> {
        0..self.blocks.len() + self.head as usize
    }

    pub fn all_stages(&self) -> Range<usize> {
        0..self.stages.len() + self.head as usize
    }

    /// The block of a stage.
    pub fn block_of(&self, stage: usize) -> usize {
        self.stages.get(stage).map_or(self.blocks.len(), |&b| b as usize)
    }

    /// Whether `warm`, a warm-up trace, is of a model of this shape: its stages, their experts and those a position uses.
    pub fn takes(&self, warm: &Trace) -> Result<(), String> {
        let (stages, m) = (self.stages.len(), &self.moe);
        if (warm.layers, warm.used, warm.experts) == (stages, m.used, m.experts) {
            return Ok(());
        }
        Err(format!("the warm-up is of a model of {} layers with {} of {} experts, and this one has {stages} with {} of {}", warm.layers, warm.used, warm.experts, m.used, m.experts))
    }

    /// The blocks of these kinds, `M` a DeltaProduct or `*` an attention, then `-` a dense part, `E` experts or nothing, and
    /// their stages.
    fn of_kinds(kinds: &[&str]) -> (Vec<Block>, Vec<u8>) {
        let mut stages = vec![];
        let blocks = kinds
            .iter()
            .enumerate()
            .map(|(b, kind)| {
                let mixer = if kind.starts_with('*') { Mixer::Attention } else { Mixer::Delta };
                let ffn = match &kind[1..] {
                    "-" => Ffn::Dense,
                    "E" => {
                        stages.push(b as u8);
                        Ffn::Experts(stages.len() as u8 - 1)
                    }
                    _ => Ffn::None,
                };
                Block { mixer, ffn }
            })
            .collect();
        (blocks, stages)
    }

    /// NemoChonk-Nano-95B-A7B's own shape, for the tests and benchmarks that have no file.
    pub fn nano() -> Shape {
        let kinds: Vec<&str> = (0..40)
            .map(|b| match b {
                0 | 1 | 38 | 39 => "M-",
                2 | 6 | 11 | 16 | 21 | 26 | 31 | 35 => "M",
                3 | 7 | 12 | 17 | 22 | 27 | 32 | 36 => "*E",
                _ => "ME",
            })
            .collect();
        let (blocks, stages) = Shape::of_kinds(&kinds);
        Shape {
            blocks,
            stages,
            width: 3072,
            vocab: 262_144,
            eps_rms: 1e-5,
            eps_ln: 1e-6,
            delta: Delta { heads: 24, key: 128, value: 64 },
            attention: Attention { queries: 16, head: 256, idx_heads: 4, idx_key: 128, top: 2048 },
            moe: Moe { experts: 512, used: 10, latent: 768, ff: 4096, scale: 3.16 },
            dense: 12_288,
            drawn: Drawn { temperature: 1.0, top_p: 1.0, min_p: 0.005f32 as f64 },
            head: false,
            packings: Packings::default(),
        }
    }

    /// The lab's small made-up models' shape (lab/nemochonk.py, `tiny`), with `top` positions read at most.
    pub fn small(top: usize) -> Shape {
        let (blocks, stages) = Shape::of_kinds(&["M-", "M", "*E", "ME", "M", "*E", "M-"]);
        Shape {
            blocks,
            stages,
            width: 256,
            vocab: 64,
            eps_rms: 1e-5,
            eps_ln: 1e-6,
            delta: Delta { heads: 2, key: 128, value: 64 },
            attention: Attention { queries: 2, head: 32, idx_heads: 2, idx_key: 32, top },
            moe: Moe { experts: 12, used: 3, latent: 256, ff: 256, scale: 3.16 },
            dense: 256,
            drawn: Drawn { temperature: 1.0, top_p: 1.0, min_p: 0.005f32 as f64 },
            head: false,
            packings: Packings::default(),
        }
    }

    /// The shape a file's header gives, once every setting and tensor is one that the kernels compute. The few numbers that
    /// a plan takes for granted (the streams' mixes, the decays' signs) are read from the file.
    pub fn of(g: &Gguf) -> Result<Shape, String> {
        if g.strings.get("general.architecture").map(String::as_str) != Some(ARCH) {
            return Err(format!("the file's architecture is not {ARCH}"));
        }
        let shape = Shape::of_settings(&Settings(g))?;
        let types = shape.tensors().into_iter().filter_map(|t| shape.packed(&t, g.tensors.get(&t.name)?.typ).map(|typ| (t.name, typ))).collect();
        let shape = shape.with(types);
        shape.holds_its_tensors(g)?;
        shape.numbers_as_taken(g)?;
        Ok(shape)
    }

    fn of_settings(s: &Settings) -> Result<Shape, String> {
        // What the makers' code has fixed, and the kernels with it.
        s.is("ssm.state_size", 128)?;
        s.is("ssm.conv_kernel", TAPS)?;
        s.is("hyper_connection.count", STREAMS)?;
        s.is("expert_gating_func", 2)?; // the sigmoid
        s.is("expert_shared_count", 1)?;
        s.is("expert_weights_norm", 1)?; // true: the picks' weights are divided by their sum
        match s.0.strings.get(&key("router_bias_space")).map(String::as_str) {
            Some("score") => {}
            Some(other) => return Err(format!("setting {ARCH}.router_bias_space is \"{other}\"; the engine adds the router's bias to the score alone (\"score\")")),
            None => return Err(no_setting("router_bias_space")),
        }
        for (name, what) in [("ssm.decay_min", "a floor under the DeltaProduct's decay"), ("nextn_predict_layers", "a drafting block in the model's own file")] {
            if s.0.ints.get(&key(name)).is_some_and(|&n| n != 0) || s.0.floats.get(&key(name)).is_some_and(|&n| n != 0.0) {
                return Err(format!("setting {ARCH}.{name} asks for {what}, which the engine does not compute"));
            }
        }

        let count = s.number("block_count")?;
        if count > 255 {
            return Err(format!("setting {ARCH}.block_count is {count}; the engine takes 255 at most"));
        }
        let dense = s.by_block("feed_forward_length", count)?;
        let ff = s.by_block("expert_feed_forward_length", count)?;
        let keys = s.by_block("attention.head_count_kv", count)?;
        let mut kinds = vec![];
        for b in 0..count {
            let mixer = match keys[b] {
                0 => "M",
                1 => "*",
                n => return Err(format!("setting {ARCH}.attention.head_count_kv is {n} for block {b}; the engine takes 0 (a DeltaProduct) or 1 (an attention with one key)")),
            };
            let part = match (dense[b], ff[b]) {
                (0, 0) => "",
                (_, 0) => "-",
                (0, _) => "E",
                _ => return Err(format!("block {b} has a dense part and experts (settings {ARCH}.feed_forward_length and {ARCH}.expert_feed_forward_length); the engine takes one of them")),
            };
            kinds.push(format!("{mixer}{part}"));
        }
        let (blocks, stages) = Shape::of_kinds(&kinds.iter().map(String::as_str).collect::<Vec<_>>());
        if stages.is_empty() {
            return Err(format!("setting {ARCH}.expert_feed_forward_length gives no block experts"));
        }

        let heads = s.number("ssm.group_count")?;
        let delta = Delta { heads, key: 128, value: 64 };
        s.is("ssm.inner_size", delta.inner())?;
        s.is("ssm.time_step_rank", heads)?;
        let attention = Attention {
            queries: s.number("attention.head_count")?,
            head: s.number("attention.key_length")?,
            idx_heads: s.number("attention.indexer.head_count")?,
            idx_key: s.number("attention.indexer.key_length")?,
            top: s.number("attention.indexer.top_k")?,
        };
        s.is("attention.value_length", attention.head)?;
        for (name, n) in [("attention.key_length", attention.head), ("attention.indexer.key_length", attention.idx_key)] {
            if n % 32 != 0 || n > 256 {
                return Err(format!("setting {ARCH}.{name} is {n}; the engine takes multiples of 32 up to 256"));
            }
        }
        if attention.queries > 4 && attention.queries % 4 != 0 {
            return Err(format!("setting {ARCH}.attention.head_count is {}; the engine takes 1 to 4 or a multiple of 4", attention.queries));
        }
        let moe = Moe {
            experts: s.number("expert_count")?,
            used: s.number("expert_used_count")?,
            latent: s.number("moe_latent_size")?,
            ff: the_one(&ff, "expert_feed_forward_length")?,
            scale: s.float("expert_weights_scale")?,
        };
        // The heads that the makers' code takes at most; the experts whose scores every card's workgroup memory holds.
        for (name, n, most) in [("ssm.group_count", heads, 256), ("expert_count", moe.experts, 1024)] {
            if n > most {
                return Err(format!("setting {ARCH}.{name} is {n}; the engine takes {most} at most"));
            }
        }
        if moe.used > moe.experts {
            return Err(format!("setting {ARCH}.expert_used_count is {} of {} experts", moe.used, moe.experts));
        }
        let vocab = match s.0.tensors.get("token_embd.weight") {
            Some(t) if t.dims.len() == 2 => t.dims[1] as usize,
            Some(t) => return Err(format!("tensor token_embd.weight is {:?}, not a table of rows", t.dims)),
            None => return Err("the file has no tensor token_embd.weight".into()),
        };
        if s.0.ints.get(&key("vocab_size")).is_some_and(|&n| n != vocab as u64) {
            return Err(format!("setting {ARCH}.vocab_size is {}, and token_embd.weight has {vocab} rows", s.0.ints[&key("vocab_size")]));
        }
        let sampling = |name: &str, or: f64| s.0.floats.get(&format!("general.sampling.{name}")).copied().unwrap_or(or);
        Ok(Shape {
            blocks,
            stages,
            width: s.number("embedding_length")?,
            vocab,
            eps_rms: s.float("attention.layer_norm_rms_epsilon")?,
            eps_ln: s.float("attention.layer_norm_epsilon")?,
            delta,
            attention,
            moe,
            dense: the_one(&dense, "feed_forward_length")?,
            drawn: Drawn { temperature: sampling("temp", 1.0), top_p: sampling("top_p", 1.0), min_p: sampling("min_p", 0.0) },
            head: false,
            packings: Packings::default(),
        })
    }

    /// This shape in a file that has these tensors, by name, in other ggml types than the 4-bit one, each one that `packed` lets it have.
    pub fn with(mut self, types: HashMap<String, u32>) -> Shape {
        self.packings = Packings { types, ..Packings::default() };
        if self.packings.types.is_empty() {
            return self;
        }
        let of = |t: &Stored| weights_of(t.typ).expect("a packing that a file may have");
        let weights: Vec<(usize, Tensor)> = (0..self.blocks.len()).flat_map(|b| self.weights(b).into_iter().map(move |t| (b, t))).collect();
        for (b, t) in weights {
            let stored = self.stored(b, t);
            if !stored.iter().any(|t| self.packings.types.contains_key(&t.name)) {
                continue;
            }
            let mut rows: Vec<(Weights, usize)> = vec![];
            for tensor in &stored {
                let more = tensor.dims.get(1).map_or(1, |&rows| rows as usize);
                match rows.last_mut() {
                    Some(last) if last.0 == of(tensor) => last.1 += more,
                    _ => rows.push((of(tensor), more)),
                }
            }
            self.packings.rows.insert((b, t), rows);
        }
        self.packings.experts = (0..self.stages.len()).map(|s| self.expert_tensors(s).map(|t| of(&t))).collect();
        self
    }

    /// The packings of the rows of a block's matrix that is in Q8_0 in the 4-bit file, each with how many are in it, one behind another.
    pub fn rows_in(&self, block: usize, weight: Tensor) -> Vec<(Weights, usize)> {
        self.packings.rows.get(&(block, weight)).cloned().unwrap_or_else(|| vec![(Weights::Q8, self.size(block, weight).0)])
    }

    /// `typ`, where a tensor that the 4-bit file has as `usual` says may be in it too. The embedding is read by rows on the CPU, in Q8_0 or
    /// BF16; an expert's matrix is one of ggml's blocks of 256 weights, as the store reads them.
    fn packed(&self, usual: &Stored, typ: u32) -> Option<u32> {
        let blocks = PACKED.iter().any(|kq| kq.typ() == typ) && usual.dims[0] % 256 == 0;
        let may = match usual.typ {
            Q8_0 if usual.name == EMBEDDING => typ == BF16,
            Q8_0 => typ == BF16 || blocks,
            MXFP4 => blocks,
            _ => false,
        };
        may.then_some(typ)
    }

    /// Whether the file has each of this shape's tensors in its shape and type, and no other.
    fn holds_its_tensors(&self, g: &Gguf) -> Result<(), String> {
        has_these(g, &self.tensors())
    }

    /// The tensors of the drafting head's file: the embedding and the output matrix as the 4-bit file has them, and the head's own block.
    pub fn head_tensors(&self) -> Vec<Stored> {
        let b = self.blocks.len();
        let mut all = self.tensors();
        all.truncate(2);
        all.iter_mut().for_each(|t| t.typ = Q8_0);
        for part in self.weights(b).into_iter().flat_map(|w| self.stored(b, w)).chain(self.expert_tensors(self.stages.len())) {
            if !all.contains(&part) {
                all.push(part);
            }
        }
        all
    }

    /// Whether every mix is diagonal, for a stream then keeps a share of itself alone, and every decay's `a` is below 0, for
    /// the state then never grows.
    fn numbers_as_taken(&self, g: &Gguf) -> Result<(), String> {
        let mut files: HashMap<PathBuf, File> = HashMap::new();
        let mut floats = |name: &str| -> Result<Vec<f32>, String> {
            let path = &g.tensors[name].file;
            let named = |e: io::Error| format!("{}: {e}", path.display());
            let file = match files.entry(path.clone()) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => e.insert(File::open(path).map_err(named)?),
            };
            g.f32s(file, name).map_err(named)
        };
        for [_, mix] in self.joints().into_iter().filter_map(|j| j.write) {
            let m = floats(&mix)?;
            if let Some(i) = (0..STREAMS * STREAMS).find(|i| i / STREAMS != i % STREAMS && m[*i] != 0.0) {
                return Err(format!("tensor {mix} has {} in row {}, column {}: the engine takes a mix that is diagonal", m[i], i / STREAMS, i % STREAMS));
            }
        }
        for b in (0..self.blocks.len()).filter(|&b| self.blocks[b].mixer == Mixer::Delta) {
            let name = &self.stored(b, Tensor::Heads)[0].name;
            if let Some((h, a)) = floats(name)?.into_iter().enumerate().find(|(_, a)| !(*a < 0.0 && a.is_finite())) {
                return Err(format!("tensor {name} has {a} for head {h}: the engine takes numbers below 0, for a state that decays"));
            }
        }
        Ok(())
    }

    /// The weights that a block has.
    pub fn weights(&self, block: usize) -> Vec<Tensor> {
        use Tensor::*;
        let Block { mixer, ffn } = self.block(block);
        let mut all = vec![MixerNorm, Input, Out];
        all.extend_from_slice(match mixer {
            Mixer::Delta => &[Conv, Heads],
            Mixer::Attention => &[KeyNorm, QueryNorm, IdxQuery, IdxWeight],
        });
        all.extend_from_slice(match ffn {
            Ffn::None => &[],
            Ffn::Dense => &[FfnNorm, DenseUp, DenseDown],
            Ffn::Experts(_) => &[MoeNorm, FfnNorm, Router, Bias, LatentDown, LatentUp, RoutedNorm, SharedUp, SharedDown],
        });
        if block == self.blocks.len() {
            all.extend([EmbedNorm, StateNorm, EmbedIn, StateIn, HeadNorm]);
        }
        all
    }

    /// The rows and columns of a block's weight as a kernel binds it: a matrix, or a list of numbers as one row.
    pub fn size(&self, block: usize, weight: Tensor) -> (usize, usize) {
        use Tensor::*;
        let (width, d, a, m) = (self.width, &self.delta, &self.attention, &self.moe);
        let delta = self.block(block).mixer == Mixer::Delta;
        match weight {
            Input => (if delta { d.rows() } else { a.rows() }, width),
            Out => (width, if delta { d.inner() } else { a.inner() }),
            Conv => (d.channels(), TAPS),
            Heads => (1, 2 * d.heads + d.inner()),
            KeyNorm => (1, 2 * a.idx_key),
            QueryNorm => (1, 2 * width),
            IdxQuery => (a.idx_heads * a.idx_key, width),
            IdxWeight => (a.idx_heads, width),
            MixerNorm | MoeNorm | FfnNorm | EmbedNorm | StateNorm | HeadNorm => (1, width),
            EmbedIn | StateIn => (width, width),
            Router => (m.experts, width),
            Bias => (1, m.experts),
            LatentDown => (m.latent, width),
            LatentUp => (width, m.latent),
            RoutedNorm => (1, m.latent),
            SharedUp => (m.ff, width),
            SharedDown => (width, m.ff),
            DenseUp => (self.dense, width),
            DenseDown => (width, self.dense),
        }
    }

    /// The tensors of the file that make a block's weight, in the order in which they lie in it, one behind another; for `EmbedIn` and
    /// `StateIn` the one that holds both, side by side in each row.
    pub fn stored(&self, block: usize, weight: Tensor) -> Vec<Stored> {
        use Tensor::*;
        let (width, d, a, m) = (self.width, &self.delta, &self.attention, &self.moe);
        let q8 = |name: &str, cols: usize, rows: usize| self.as_packed(stored(block, name, &[cols, rows], Q8_0));
        let f32s = |name: &str, dims: &[usize]| stored(block, name, dims, F32);
        let delta = self.block(block).mixer == Mixer::Delta;
        match weight {
            Input if delta => vec![
                q8("attn_q.weight", width, d.heads * d.key),
                q8("attn_k.weight", width, UPDATES * d.heads * d.key),
                q8("attn_v.weight", width, UPDATES * d.heads * d.value),
                q8("attn_gate.weight", width, d.inner()),
                q8("ssm_beta.weight", width, UPDATES * d.heads),
                q8("ssm_alpha.weight", width, d.heads),
            ],
            Input => vec![
                q8("attn_q.weight", width, a.inner()),
                q8("attn_k.weight", width, a.head),
                q8("attn_v.weight", width, a.head),
                q8("indexer.attn_k.weight", width, a.idx_key),
            ],
            Out => vec![q8("attn_output.weight", if delta { d.inner() } else { a.inner() }, width)],
            Conv => vec![f32s("ssm_conv1d.weight", &[TAPS, d.channels()])],
            Heads => vec![f32s("ssm_a.weight", &[d.heads]), f32s("ssm_dt.bias", &[d.heads]), f32s("ssm_norm.weight", &[d.inner()])],
            KeyNorm => vec![f32s("indexer.k_norm.weight", &[a.idx_key]), f32s("indexer.k_norm.bias", &[a.idx_key])],
            QueryNorm => vec![f32s("indexer.q_norm.weight", &[width]), f32s("indexer.q_norm.bias", &[width])],
            IdxQuery => vec![q8("indexer.attn_q_b.weight", width, a.idx_heads * a.idx_key)],
            IdxWeight => vec![f32s("indexer.proj.weight", &[width, a.idx_heads])],
            MixerNorm => vec![f32s("attn_norm.weight", &[width])],
            MoeNorm => vec![f32s("ffn_pre_exp_norm.weight", &[width])],
            FfnNorm => vec![f32s("ffn_norm.weight", &[width])],
            Router => vec![f32s("ffn_gate_inp.weight", &[width, m.experts])],
            Bias => vec![f32s("exp_probs_b.bias", &[m.experts])],
            LatentDown => vec![q8("ffn_latent_down.weight", width, m.latent)],
            LatentUp => vec![q8("ffn_latent_up.weight", m.latent, width)],
            RoutedNorm => vec![f32s("ffn_routed_norm.weight", &[m.latent])],
            SharedUp => vec![q8("ffn_up_shexp.weight", width, m.ff)],
            SharedDown => vec![q8("ffn_down_shexp.weight", m.ff, width)],
            DenseUp => vec![q8("ffn_up.weight", width, self.dense)],
            DenseDown => vec![q8("ffn_down.weight", self.dense, width)],
            EmbedNorm => vec![f32s("nextn.enorm.weight", &[width])],
            StateNorm => vec![f32s("nextn.hnorm.weight", &[width])],
            EmbedIn | StateIn => vec![q8("nextn.eh_proj.weight", 2 * width, width)],
            HeadNorm => vec![f32s("nextn.shared_head_norm.weight", &[width])],
        }
    }

    /// The two tensors of a stage's experts, `up` and `down`: an expert's matrices behind those of the one before.
    pub fn expert_tensors(&self, stage: usize) -> [Stored; 2] {
        let (m, block) = (&self.moe, self.block_of(stage));
        [stored(block, "ffn_up_exps.weight", &[m.latent, m.ff, m.experts], MXFP4), stored(block, "ffn_down_exps.weight", &[m.ff, m.latent, m.experts], MXFP4)].map(|t| self.as_packed(t))
    }

    /// The packings of a stage's experts.
    pub fn two(&self, stage: usize) -> Two {
        self.packings.experts.get(stage).copied().unwrap_or([Weights::Mxfp4; 2])
    }

    /// The packing of the output matrix.
    pub fn output(&self) -> Weights {
        weights_of(self.packings.types.get(OUTPUT).copied().unwrap_or(Q8_0)).expect("a packing that `packed` lets a file have")
    }

    /// The tensor in the type that this file has it in.
    fn as_packed(&self, usual: Stored) -> Stored {
        Stored { typ: self.packings.types.get(&usual.name).copied().unwrap_or(usual.typ), ..usual }
    }

    /// The experts for the store (`Store::open_as`), of the file this shape is of: a layer of it is a stage, an expert has no
    /// gate, and what computes it is `lanes`. `g` may be a split model's, whose files hold some of the stages each. Where the stages' experts
    /// differ in size RAM keeps each at its own, and as many as fit.
    pub fn experts(&self, g: &Gguf) -> Experts {
        let mut files: Vec<PathBuf> = vec![];
        let mut place = |name: &str| {
            let t = &g.tensors[name];
            let file = files.iter().position(|file| *file == t.file).unwrap_or_else(|| {
                files.push(t.file.clone());
                files.len() - 1
            });
            Some(Place { packing: Packing::Kq(Kq::of(t.typ).expect("experts in a packing of blocks of 256, as `of` found them")), file, offset: t.offset })
        };
        let places = self.all_stages().map(|s| {
            let [up, down] = self.expert_tensors(s);
            [None, place(&up.name), place(&down.name)]
        }).collect();
        let m = &self.moe;
        Experts { experts: m.experts, per_token: m.used, cols: m.latent, ff: m.ff, act: None, rooms: Rooms::Filled, files, places }
    }

    /// Every joint of a pass, in its order: the embedding written, then behind each part the write of what it leaves with
    /// the reads that follow. `Buf::Joints` holds their numbers in this order.
    pub fn joints(&self) -> Vec<Joint> {
        let of = |b: usize, name: &str| format!("blk.{b}.hc_{name}.weight");
        // What the mixer of block b and, beside it, its router read; behind the last block the head's read.
        let next = |b: usize| match self.blocks.get(b) {
            Some(Block { ffn: Ffn::Experts(_), .. }) => vec![of(b, "attn_read"), of(b, "moe_read")],
            Some(_) => vec![of(b, "attn_read")],
            None => vec!["hc_head_read.weight".into()],
        };
        let mut all = vec![Joint { block: 0, write: None, reads: next(0) }];
        for (b, block) in self.blocks.iter().enumerate() {
            let write = |part: &str| Some([of(b, &format!("{part}_write")), of(b, &format!("{part}_mix"))]);
            if block.ffn == Ffn::None {
                all.push(Joint { block: b as u8, write: write("attn"), reads: next(b + 1) });
            } else {
                all.push(Joint { block: b as u8, write: write("attn"), reads: vec![of(b, "ffn_read")] });
                all.push(Joint { block: b as u8, write: write("ffn"), reads: next(b + 1) });
            }
        }
        all
    }

    /// The numbers of the head's five writes and reads, which `Buf::Joints` holds behind those of `joints`: the embedding read, the state
    /// read, their sum written over what was there, and the block's two writes. It has one plain residual: all three streams are it.
    pub fn head_joints(&self) -> [[f32; JOINT]; 5] {
        let numbers = |kept: f32| [1., 1., 1., 0., kept, kept, kept, 0., 1., 0., 0., 0., 1., 0., 0., 0.];
        [numbers(0.0), numbers(0.0), numbers(0.0), numbers(1.0), numbers(1.0)]
    }

    /// Every tensor of the file, the embedding and the output matrix first.
    pub fn tensors(&self) -> Vec<Stored> {
        let whole = |name: &str, dims: &[usize], typ: u32| Stored { name: name.into(), dims: own(&dims.iter().map(|&d| d as u64).collect::<Vec<_>>()), typ };
        let table = |name: &str| self.as_packed(whole(name, &[self.width, self.vocab], Q8_0));
        let mut all = vec![table(EMBEDDING), table(OUTPUT), whole("output_norm.weight", &[self.width], F32)];
        for joint in self.joints() {
            if let Some([write, mix]) = &joint.write {
                all.extend([whole(write, &[STREAMS], F32), whole(mix, &[STREAMS, STREAMS], F32)]);
            }
            all.extend(joint.reads.iter().map(|read| whole(read, &[STREAMS], F32)));
        }
        all.extend((0..self.blocks.len()).flat_map(|b| self.weights(b).into_iter().flat_map(move |w| self.stored(b, w))));
        all.extend((0..self.stages.len()).flat_map(|s| self.expert_tensors(s)));
        all
    }
}

/// Whether the file has each of these tensors in its shape and type, and no other.
pub(super) fn has_these(g: &Gguf, expected: &[Stored]) -> Result<(), String> {
    for want in expected {
        let t = g.tensors.get(&want.name).ok_or_else(|| format!("the file has no tensor {}", want.name))?;
        if own(&t.dims) != want.dims {
            return Err(format!("tensor {} is {:?}, where the file's settings make it {:?}", want.name, t.dims, want.dims));
        }
        if t.typ != want.typ {
            return Err(format!("tensor {} is {}, where the engine reads it in {}", want.name, gguf::type_name(t.typ), gguf::type_name(want.typ)));
        }
    }
    let known: HashSet<&str> = expected.iter().map(|t| t.name.as_str()).collect();
    match g.tensors.keys().filter(|name| !known.contains(name.as_str())).min() {
        Some(name) => Err(format!("the file has a tensor {name}, which the engine does not know")),
        None => Ok(()),
    }
}

fn stored(block: usize, name: &str, dims: &[usize], typ: u32) -> Stored {
    Stored { name: format!("blk.{block}.{name}"), dims: own(&dims.iter().map(|&d| d as u64).collect::<Vec<_>>()), typ }
}

/// The dimensions without the ones behind the last that is not 1.
fn own(dims: &[u64]) -> Vec<u64> {
    dims[..dims.iter().rposition(|&d| d != 1).map_or(1, |last| last + 1).min(dims.len())].to_vec()
}

fn key(name: &str) -> String {
    format!("{ARCH}.{name}")
}

fn no_setting(name: &str) -> String {
    format!("the file has no setting {ARCH}.{name}")
}

/// The file's settings, each asked for by its whole name.
struct Settings<'a>(&'a Gguf);

impl Settings<'_> {
    /// A size: from 1 to `MOST`.
    fn number(&self, name: &str) -> Result<usize, String> {
        match self.0.ints.get(&key(name)) {
            Some(&n) if (1..=MOST).contains(&n) => Ok(n as usize),
            Some(n) => Err(format!("setting {ARCH}.{name} is {n}, no size that the engine takes")),
            None => Err(no_setting(name)),
        }
    }

    /// Refuses another value than the one the kernels are written for.
    fn is(&self, name: &str, want: usize) -> Result<(), String> {
        match self.0.ints.get(&key(name)) {
            Some(&n) if n == want as u64 => Ok(()),
            Some(n) => Err(format!("setting {ARCH}.{name} is {n}; the engine takes {want}")),
            None => Err(no_setting(name)),
        }
    }

    /// A number the file holds in 32 bits, above 0.
    fn float(&self, name: &str) -> Result<f32, String> {
        match self.0.floats.get(&key(name)) {
            Some(&v) if v as f32 > 0.0 && (v as f32).is_finite() => Ok(v as f32),
            Some(v) => Err(format!("setting {ARCH}.{name} is {v}, not a number above 0")),
            None => Err(no_setting(name)),
        }
    }

    /// A list of a number for each block.
    fn by_block(&self, name: &str, blocks: usize) -> Result<Vec<usize>, String> {
        let list = self.0.arrays.get(&key(name)).ok_or_else(|| format!("the file has no list {ARCH}.{name}, a number for each block"))?;
        if list.len() != blocks {
            return Err(format!("setting {ARCH}.{name} has {} numbers for {blocks} blocks", list.len()));
        }
        match list.iter().find(|&&n| n > MOST) {
            Some(n) => Err(format!("setting {ARCH}.{name} has {n}, no size that the engine takes")),
            None => Ok(list.iter().map(|&n| n as usize).collect()),
        }
    }
}

/// The one number that is not 0 in a list by block, or 0 where all are; two different ones are refused.
fn the_one(list: &[usize], name: &str) -> Result<usize, String> {
    let mut sizes = list.iter().copied().filter(|&n| n != 0);
    let first = sizes.next().unwrap_or(0);
    match sizes.find(|&n| n != first) {
        Some(other) => Err(format!("setting {ARCH}.{name} gives blocks {first} and {other}; the engine takes one size")),
        None => Ok(first),
    }
}

/// The real model's file, where this checkout or a folder above it has one in `models/`: for the tests that look at it.
#[cfg(test)]
pub(crate) fn real_file() -> Option<PathBuf> {
    let name = "models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf";
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().map(|folder| folder.join(name)).find(|file| file.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo::tiny;
    use crate::sources::testfile::dir;

    fn small_file(folder: &str, top: usize) -> PathBuf {
        let path = dir(folder).join("small.gguf");
        tiny::write(&path, top, 1);
        path
    }

    #[test]
    fn a_small_file_has_the_small_shape() {
        for top in [6, 100] {
            let g = gguf::read(&small_file(&format!("nemo-shape-{top}"), top)).unwrap();
            assert_eq!(Shape::of(&g).unwrap(), Shape::small(top));
        }
    }

    /// The header of the real file, whose settings and 1,048 tensors no line here wrote.
    #[test]
    fn the_real_file_has_the_models_own_shape() {
        let Some(path) = real_file() else { return };
        let g = gguf::read(&path).unwrap();
        assert_eq!(Shape::of(&g).unwrap(), Shape::nano());
        assert_eq!(g.tensors.len(), 1048);
    }

    /// The headers of ISTA-DASLab's files, whose tensors are each in a packing of their own: the model's own shape but for these, two products
    /// or more for each DeltaProduct block's input, and the bytes that their makers' lists of packings come to.
    #[test]
    fn files_of_many_packings_have_the_models_own_shape() {
        let Some(path) = real_file() else { return };
        for (kind, experts, smallest) in [("IQ3_XXS", 32_904_314_880u64, 1_720_320), ("IQ2_XXS", 24_196_939_776, 1_302_528)] {
            let name = format!("NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-{kind}.gguf");
            let Some(path) = path.ancestors().nth(2).map(|models| models.join("NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF").join(name)).filter(|path| path.is_file()) else { continue };
            let g = gguf::read(&path).unwrap();
            let shape = Shape::of(&g).unwrap();
            assert_eq!(Shape { packings: Packings::default(), ..shape.clone() }, Shape::nano());
            assert_eq!(shape.packings.types.len(), g.tensors.values().filter(|t| !matches!(t.typ, F32 | Q8_0)).count());
            assert!((0..40).all(|b| (2..=5).contains(&shape.rows_in(b, Tensor::Input).len())));
            let sizes: Vec<u64> = (0..28).map(|s| crate::nemo::ledger::expert_bytes(&shape, s)).collect();
            println!("{kind}: {} bytes of experts, of {} to {} each", 512 * sizes.iter().sum::<u64>(), sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
            assert_eq!((512 * sizes.iter().sum::<u64>(), *sizes.iter().min().unwrap()), (experts, smallest));
        }
    }

    /// The header of the real drafting head's, beside the model's.
    #[test]
    fn the_real_head_has_the_shapes_block() {
        let Some(path) = real_file().map(|path| path.with_file_name("mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf")).filter(|path| path.is_file()) else { return };
        let shape = Shape { head: true, ..Shape::nano() };
        assert_eq!(has_these(&gguf::read(&path).unwrap(), &shape.head_tensors()), Ok(()));
        assert_eq!(shape.head_tensors().len(), 29);
        assert_eq!((shape.block(40), shape.block_of(28), shape.all_blocks(), shape.all_stages()), (Block { mixer: Mixer::Attention, ffn: Ffn::Experts(28) }, 40, 0..41, 0..29));
    }

    /// The store's description of the real file's experts, whose last two stages lie in its second part.
    #[test]
    fn the_real_files_experts() {
        let Some(path) = real_file() else { return };
        let what = Shape::nano().experts(&gguf::read(&path).unwrap());
        assert_eq!((what.places.len(), what.experts, what.per_token, what.cols, what.ff, what.act), (28, 512, 10, 768, 4096, None));
        assert_eq!(what.files.len(), 2);
        assert_eq!(what.files[0], path);
        for (s, [gate, up, down]) in what.places.iter().enumerate() {
            let (up, down) = (up.unwrap(), down.unwrap());
            assert!(gate.is_none() && up.packing == Packing::Kq(Kq::Mxfp4) && down.packing == up.packing);
            assert_eq!((up.file, down.file), if s < 26 { (0, 0) } else { (1, 1) }, "stage {s}");
        }
    }

    #[test]
    fn a_weight_is_its_tensors_one_behind_another() {
        for shape in [Shape::nano(), Shape::small(6)] {
            let tensors = shape.tensors();
            assert_eq!(tensors.iter().map(|t| &t.name).collect::<HashSet<_>>().len(), tensors.len(), "each once");
            for b in 0..shape.blocks.len() {
                for w in shape.weights(b) {
                    let (rows, cols) = shape.size(b, w);
                    let parts = shape.stored(b, w);
                    assert_eq!(parts.iter().map(|t| t.dims.iter().product::<u64>()).sum::<u64>(), (rows * cols) as u64, "block {b} {w:?}");
                    assert!(rows == 1 || parts.iter().all(|t| t.dims[0] == cols as u64), "block {b} {w:?}: rows of one length");
                }
            }
        }
        assert_eq!(Shape::nano().tensors().len(), 1048);
        assert_eq!(Shape::nano().joints().len(), 73);
    }

    #[test]
    fn a_joints_numbers() {
        let shape = Shape::small(6);
        let mut asked = vec![];
        let mut floats = |name: &str| {
            asked.push(name.to_string());
            Ok(if name.contains("mix") { (1..=9).map(|v| v as f32).collect() } else { vec![asked.len() as f32 * 10.0, 1.0, 2.0] })
        };
        let joints = shape.joints();
        assert_eq!(joints[0].numbers(&mut floats).unwrap(), [0., 0., 0., 0., 0., 0., 0., 0., 10., 1., 2., 0., 0., 0., 0., 0.]);
        // Behind block 1, which has a mixer alone: its write, the read of block 2's mixer and that of its router.
        assert_eq!(joints[3].numbers(&mut floats).unwrap(), [20., 1., 2., 0., 1., 5., 9., 0., 40., 1., 2., 0., 50., 1., 2., 0.]);
        assert_eq!(asked[1..], ["blk.1.hc_attn_write.weight", "blk.1.hc_attn_mix.weight", "blk.2.hc_attn_read.weight", "blk.2.hc_moe_read.weight"]);
        assert_eq!(joints.last().unwrap().reads, ["hc_head_read.weight"]);
    }

    /// Whatever the kernels do not compute is refused, in words that name it.
    #[test]
    fn what_is_refused() {
        let path = small_file("nemo-refused", 6);
        type Change = Box<dyn Fn(&mut Gguf)>;
        let int = |name: &'static str, n: u64| -> Change { Box::new(move |g| _ = g.ints.insert(key(name), n)) };
        let list = |name: &'static str, l: &'static [u64]| -> Change { Box::new(move |g| drop(g.arrays.insert(key(name), l.to_vec()))) };
        let float = |name: &'static str, v: f64| -> Change { Box::new(move |g| _ = g.floats.insert(key(name), v)) };
        let gone = |name: &'static str| -> Change { Box::new(move |g| assert!(g.ints.remove(&key(name)).is_some() || g.arrays.remove(&key(name)).is_some() || g.floats.remove(&key(name)).is_some() || g.strings.remove(&key(name)).is_some())) };
        let tensor = |name: &'static str, change: fn(&mut gguf::Tensor)| -> Change { Box::new(move |g| change(g.tensors.get_mut(name).unwrap())) };
        let cases: Vec<(Change, &str)> = vec![
            (Box::new(|g| drop(g.strings.insert("general.architecture".into(), "qwen4exp".into()))), "architecture is not nemochonk"),
            // Settings.
            (int("hyper_connection.count", 4), "nemochonk.hyper_connection.count is 4; the engine takes 3"),
            (int("ssm.conv_kernel", 3), "nemochonk.ssm.conv_kernel is 3; the engine takes 4"),
            (int("ssm.state_size", 64), "nemochonk.ssm.state_size is 64; the engine takes 128"),
            (int("ssm.inner_size", 256), "nemochonk.ssm.inner_size is 256; the engine takes 128"),
            (int("ssm.time_step_rank", 3), "nemochonk.ssm.time_step_rank is 3; the engine takes 2"),
            (int("expert_gating_func", 1), "nemochonk.expert_gating_func is 1; the engine takes 2"),
            (int("expert_shared_count", 2), "nemochonk.expert_shared_count is 2; the engine takes 1"),
            (int("expert_weights_norm", 0), "nemochonk.expert_weights_norm is 0; the engine takes 1"),
            (int("attention.value_length", 64), "nemochonk.attention.value_length is 64; the engine takes 32"),
            (int("attention.indexer.key_length", 24), "nemochonk.attention.indexer.key_length is 24; the engine takes multiples of 32 up to 256"),
            (int("attention.indexer.key_length", 288), "nemochonk.attention.indexer.key_length is 288; the engine takes multiples of 32 up to 256"),
            (int("attention.head_count", 6), "nemochonk.attention.head_count is 6; the engine takes 1 to 4 or a multiple of 4"),
            (int("expert_count", 1025), "nemochonk.expert_count is 1025; the engine takes 1024 at most"),
            (int("moe_latent_size", 65_536), "nemochonk.moe_latent_size is 65536, no size that the engine takes"),
            (list("expert_feed_forward_length", &[0, 0, 65_536, 65_536, 0, 65_536, 0]), "nemochonk.expert_feed_forward_length has 65536, no size that the engine takes"),
            (int("attention.indexer.top_k", 0), "nemochonk.attention.indexer.top_k is 0"),
            (int("expert_used_count", 13), "nemochonk.expert_used_count is 13 of 12"),
            (int("block_count", 256), "nemochonk.block_count is 256"),
            (int("block_count", 8), "nemochonk.feed_forward_length has 7 numbers for 8 blocks"),
            (int("embedding_length", 1 << 40), "nemochonk.embedding_length is 1099511627776"),
            (int("vocab_size", 65), "nemochonk.vocab_size is 65, and token_embd.weight has 64 rows"),
            (int("nextn_predict_layers", 1), "nemochonk.nextn_predict_layers asks for a drafting block"),
            (float("ssm.decay_min", 0.1), "nemochonk.ssm.decay_min asks for a floor"),
            (float("expert_weights_scale", 0.0), "nemochonk.expert_weights_scale is 0, not a number above 0"),
            (float("attention.layer_norm_epsilon", f64::NAN), "nemochonk.attention.layer_norm_epsilon is NaN"),
            (Box::new(|g| drop(g.strings.insert(key("router_bias_space"), "logit".into()))), "nemochonk.router_bias_space is \"logit\""),
            (gone("router_bias_space"), "no setting nemochonk.router_bias_space"),
            (gone("ssm.group_count"), "no setting nemochonk.ssm.group_count"),
            (gone("expert_weights_scale"), "no setting nemochonk.expert_weights_scale"),
            (gone("attention.head_count_kv"), "no list nemochonk.attention.head_count_kv"),
            (list("attention.head_count_kv", &[0, 0, 2, 0, 0, 1, 0]), "nemochonk.attention.head_count_kv is 2 for block 2"),
            (list("feed_forward_length", &[256, 0, 0, 0, 0, 0, 512]), "nemochonk.feed_forward_length gives blocks 256 and 512"),
            (list("feed_forward_length", &[256, 0, 256, 0, 0, 0, 256]), "block 2 has a dense part and experts"),
            (list("expert_feed_forward_length", &[0; 7]), "nemochonk.expert_feed_forward_length gives no block experts"),
            // A mixer of the other kind asks for other tensors.
            (list("attention.head_count_kv", &[1, 0, 1, 0, 0, 1, 0]), "tensor blk.0.attn_q.weight is [256, 256], where the file's settings make it [256, 64]"),
            // Tensors.
            (Box::new(|g| drop(g.tensors.remove("blk.3.ssm_beta.weight"))), "the file has no tensor blk.3.ssm_beta.weight"),
            (Box::new(|g| drop(g.tensors.remove("token_embd.weight"))), "the file has no tensor token_embd.weight"),
            (
                Box::new(|g| {
                    let t = g.tensors.remove("blk.3.ssm_a.weight").unwrap();
                    g.tensors.insert("blk.3.ssm_a_log.weight".into(), t);
                }),
                "the file has no tensor blk.3.ssm_a.weight",
            ),
            (
                Box::new(|g| {
                    let t = &g.tensors["output_norm.weight"];
                    let copy = gguf::Tensor { dims: t.dims.clone(), typ: t.typ, offset: t.offset, file: t.file.clone() };
                    g.tensors.insert("blk.1.ffn_gate_exps.weight".into(), copy);
                }),
                "a tensor blk.1.ffn_gate_exps.weight, which the engine does not know",
            ),
            (tensor("blk.2.ffn_up_exps.weight", |t| t.typ = Q8_0), "tensor blk.2.ffn_up_exps.weight is Q8_0, where the engine reads it in MXFP4"),
            (tensor("blk.0.attn_k.weight", |t| t.typ = gguf::Q5_K), "tensor blk.0.attn_k.weight is Q5_K, where the engine reads it in Q8_0"),
            (tensor("blk.2.ffn_gate_inp.weight", |t| t.typ = gguf::BF16), "tensor blk.2.ffn_gate_inp.weight is BF16, where the engine reads it in F32"),
            // Rows that are no whole blocks of 256, a table that the CPU reads, a matrix whose halves are taken apart, a list of numbers.
            (tensor("blk.0.attn_output.weight", |t| t.typ = gguf::IQ3_S), "tensor blk.0.attn_output.weight is IQ3_S, where the engine reads it in Q8_0"),
            (tensor("token_embd.weight", |t| t.typ = gguf::IQ4_XS), "tensor token_embd.weight is IQ4_XS, where the engine reads it in Q8_0"),
            (tensor("blk.3.ffn_norm.weight", |t| t.typ = gguf::BF16), "tensor blk.3.ffn_norm.weight is BF16, where the engine reads it in F32"),
            (tensor("blk.3.ffn_up_exps.weight", |t| t.typ = gguf::BF16), "tensor blk.3.ffn_up_exps.weight is BF16, where the engine reads it in MXFP4"),
            (tensor("blk.0.attn_output.weight", |t| t.dims.reverse()), "tensor blk.0.attn_output.weight is [256, 128], where the file's settings make it [128, 256]"),
        ];
        for (change, words) in cases {
            let mut g = gguf::read(&path).unwrap();
            change(&mut g);
            let said = Shape::of(&g).err().unwrap_or_else(|| panic!("not refused: {words}"));
            assert!(said.contains(words), "{said:?}, not {words:?}");
        }
    }

    /// Numbers inside the file: a mix beside its diagonal, a decay's `a`.
    #[test]
    fn numbers_that_are_refused() {
        let path = small_file("nemo-numbers", 6);
        let g = gguf::read(&path).unwrap();
        let whole = std::fs::read(&path).unwrap();
        let cases = [
            ("blk.5.hc_ffn_mix.weight", 5, 0.25f32, "tensor blk.5.hc_ffn_mix.weight has 0.25 in row 1, column 2"),
            ("blk.0.hc_attn_mix.weight", 6, f32::NAN, "tensor blk.0.hc_attn_mix.weight has NaN in row 2, column 0"),
            ("blk.4.ssm_a.weight", 1, 0.0, "tensor blk.4.ssm_a.weight has 0 for head 1"),
            ("blk.4.ssm_a.weight", 0, f32::NAN, "tensor blk.4.ssm_a.weight has NaN for head 0"),
        ];
        for (name, i, v, words) in cases {
            let mut bytes = whole.clone();
            bytes[g.tensors[name].offset as usize + 4 * i..][..4].copy_from_slice(&v.to_le_bytes());
            std::fs::write(&path, bytes).unwrap();
            let said = Shape::of(&gguf::read(&path).unwrap()).unwrap_err();
            assert!(said.contains(words), "{said:?}, not {words:?}");
        }
    }

    #[test]
    fn the_models_own_sizes() {
        let s = Shape::nano();
        assert_eq!((s.blocks.len(), s.stages.len(), s.stages[0], s.stages[27]), (40, 28, 3, 37));
        assert_eq!(s.blocks.iter().filter(|b| b.mixer == Mixer::Attention).count(), 8);
        assert_eq!(s.blocks.iter().filter(|b| b.ffn == Ffn::Dense).count(), 4);
        assert_eq!((s.delta.channels(), s.delta.rows(), s.delta.inner(), 4 * s.delta.state()), (16_896, 18_528, 1536, 786_432));
        assert_eq!((s.attention.rows(), s.attention.inner()), (4736, 4096));
        // The constants are the file's 32-bit numbers.
        assert_eq!((s.eps_rms.to_bits(), s.eps_ln.to_bits(), s.moe.scale.to_bits()), (0x3727_C5AC, 0x3586_37BD, 0x404A_3D71));
    }
}
