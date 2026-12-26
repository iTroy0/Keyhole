//! Small made-up models of this architecture as files, for the tests: seven blocks with every kind of part, two stages of
//! twelve experts of which a token picks three, random weights in the packings of the 4-bit file (Q8_0, MXFP4 and F32), and
//! four dimensions stored for every tensor, as llama.cpp stores them. Their shape is `Shape::small`. Others have a packing for each matrix
//! and each stage's experts (`mixed`).
//!
//! The names and sizes stand here a second time, written out as numbers: what `shape` says of a file is held against them.
//! They are those of the lab's small models (lab/nemochonk.py, `tiny`), whose random numbers are others.

use super::shape::{EMBEDDING, OUTPUT, PACKED, Shape};
use crate::gguf::{BF16, F32, MXFP4, Q8_0};
use crate::kquants::Kq;
use crate::nemo_kernels::products::made::blocks;
use crate::nemo_kernels::testing::numbers;
use crate::sources::testfile::{self, V};
use std::path::Path;

/// The blocks' kinds, as `Shape::small` has them: M a DeltaProduct, * an attention; - a dense part, E experts.
const KINDS: [&str; 7] = ["M-", "M", "*E", "ME", "M", "*E", "M-"];

/// A packing for a matrix or for a stage's experts that the 4-bit file has as `usual` says, chosen by the tensor's name: the ones that
/// ISTA-DASLab's files have where they have one of ggml's. The last two stages of the small model have their `down` in the same one and
/// their `up` not.
fn typ_of(name: &str, usual: u32, cols: u64) -> u32 {
    let turn = name.bytes().fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32)) as usize;
    let last = name.rsplit_once("blk.").map_or(name, |(_, rest)| rest.split_once('.').unwrap().1);
    let block: usize = name.strip_prefix("blk.").map_or(0, |rest| rest.split('.').next().unwrap().parse().unwrap());
    match (usual, last) {
        (MXFP4, "ffn_up_exps.weight") => [Kq::Iq3xxs, Kq::Iq3s, Kq::Iq1m, Kq::Iq2s][block % 4].typ(),
        (MXFP4, _) => [Kq::Iq2xs, Kq::Iq3s, Kq::Iq1s, Kq::Iq2xs, Kq::Iq2xxs][block % 5].typ(),
        (Q8_0, EMBEDDING | "ssm_alpha.weight" | "ssm_beta.weight" | "indexer.attn_k.weight" | "indexer.attn_q_b.weight") => BF16,
        (Q8_0, OUTPUT) => Kq::Iq4xs.typ(),
        (Q8_0, "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_gate.weight" | "attn_output.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight") if cols % 256 == 0 => PACKED[turn % PACKED.len()].typ(),
        _ => usual,
    }
}

/// The model of this shape in a file that has a packing of its own for each tensor that may have one: up to five in the matrix of one
/// product, and two in a stage's experts, whose size differs by stage. The drafting head keeps the 4-bit file's.
pub fn mixed(shape: Shape) -> Shape {
    let own = shape.tensors().into_iter().map(|t| (typ_of(&t.name, t.typ, t.dims[0]), t)).filter(|(typ, t)| *typ != t.typ).map(|(typ, t)| (t.name, typ)).collect();
    shape.with(own)
}

/// Writes the model whose attention reads `top` positions at most; the same file for the same seed.
pub fn write(path: &Path, top: usize, seed: u64) {
    write_of(path, 64, top, seed);
}

/// The same with keys, values and indexer keys of 256 numbers in the place of 32: a text's rows are eight times as long.
pub fn write_wide(path: &Path, top: usize, seed: u64) {
    Made { tensors: vec![], seed: seed * 1000, key: 256, mixed: false }.model(path, 64, top);
}

/// The same with a vocabulary of `vocab` tokens, a multiple of 32. The file names none of them.
pub fn write_of(path: &Path, vocab: u64, top: usize, seed: u64) {
    Made { tensors: vec![], seed: seed * 1000, key: 32, mixed: false }.model(path, vocab, top);
}

/// The models of `write` and, with `wide`, of `write_wide`, in the packings that `mixed` gives them.
pub fn write_mixed(path: &Path, wide: bool, top: usize, seed: u64) {
    Made { tensors: vec![], seed: seed * 1000, key: if wide { 256 } else { 32 }, mixed: true }.model(path, 64, top);
}

/// The drafting head of such a model: a file in the 4-bit one's packings, whose embedding and output matrix are near the model's.
pub fn write_mixed_head(path: &Path, wide: bool, top: usize, seed: u64) {
    Made { tensors: vec![], seed: seed * 1000, key: if wide { 256 } else { 32 }, mixed: true }.head(path, 64, top);
}

/// The drafting head of the model that `write_of` makes with the same numbers: its embedding and output matrix, and one block more, an
/// attention with experts on one plain residual.
pub fn write_head(path: &Path, vocab: u64, top: usize, seed: u64) {
    Made { tensors: vec![], seed: seed * 1000, key: 32, mixed: false }.head(path, vocab, top);
}

/// The drafting head of the model that `write_wide` makes.
pub fn write_wide_head(path: &Path, top: usize, seed: u64) {
    Made { tensors: vec![], seed: seed * 1000, key: 256, mixed: false }.head(path, 64, top);
}

struct Made {
    tensors: Vec<(String, [u64; 4], u32, Vec<u8>)>,
    seed: u64,
    /// Numbers of a key.
    key: u64,
    /// Whether the matrices and experts are in `typ_of`'s packings.
    mixed: bool,
}

impl Made {
    fn model(mut self, path: &Path, vocab: u64, top: usize) {
        // Gains near these keep the numbers of a pass near 1, the logits a few units apart and the hidden values partly cut off.
        self.matrix("token_embd.weight", Q8_0, &[256, vocab], 16.0);
        self.matrix("output.weight", Q8_0, &[256, vocab], 2.0);
        self.norm("output_norm", 256, None);
        self.floats("hc_head_read.weight", &[3], &[0.78, 0.055, 0.52]);
        for (b, kind) in KINDS.iter().enumerate() {
            self.block(&format!("blk.{b}."), kind);
        }
        self.file(path, top, &KINDS, &[]);
    }

    fn head(mut self, path: &Path, vocab: u64, top: usize) {
        self.matrix("token_embd.weight", Q8_0, &[256, vocab], 16.0);
        self.matrix("output.weight", Q8_0, &[256, vocab], 2.0);
        if std::mem::replace(&mut self.mixed, false) {
            self.tensors.iter_mut().for_each(|t| t.3 = in_q8(t.2, &t.3));
            self.tensors.iter_mut().for_each(|t| t.2 = Q8_0);
        }
        self.seed += 500;
        self.block("blk.7.", "*E");
        self.tensors.retain(|t| !t.0.contains("hc_"));
        self.matrix("blk.7.nextn.eh_proj.weight", Q8_0, &[512, 256], 1.0);
        ["enorm", "hnorm", "shared_head_norm"].iter().for_each(|name| self.norm(&format!("blk.7.nextn.{name}"), 256, None));
        self.file(path, top, &[&KINDS[..], &["*E"]].concat(), &[("nemochonk.nextn_predict_layers", V::U32(1))]);
    }

    /// The tensors made so far as the file of a model of these blocks.
    fn file(&self, path: &Path, top: usize, kinds: &[&str], more: &[(&str, V)]) {
        let by_block = |of: &str, n: i32| kinds.iter().map(|k| if k.contains(of) { n } else { 0 }).collect::<Vec<_>>();
        let (dense, experts, attention) = (by_block("-", 256), by_block("E", 256), by_block("*", 1));
        let settings = [
            ("general.architecture", V::Str("nemochonk")),
            ("general.sampling.temp", V::F32(1.0)),
            ("general.sampling.top_p", V::F32(1.0)),
            ("general.sampling.min_p", V::F32(0.005)),
            ("nemochonk.block_count", V::U32(kinds.len() as u32)),
            ("nemochonk.embedding_length", V::U32(256)),
            ("nemochonk.feed_forward_length", V::I32s(&dense)),
            ("nemochonk.expert_feed_forward_length", V::I32s(&experts)),
            ("nemochonk.attention.head_count", V::U32(2)),
            ("nemochonk.attention.head_count_kv", V::I32s(&attention)),
            ("nemochonk.attention.key_length", V::U32(self.key as u32)),
            ("nemochonk.attention.value_length", V::U32(self.key as u32)),
            ("nemochonk.attention.layer_norm_rms_epsilon", V::F32(1e-5)),
            ("nemochonk.attention.layer_norm_epsilon", V::F32(1e-6)),
            ("nemochonk.attention.indexer.head_count", V::U32(2)),
            ("nemochonk.attention.indexer.key_length", V::U32(self.key as u32)),
            ("nemochonk.attention.indexer.top_k", V::U32(top as u32)),
            ("nemochonk.expert_count", V::U32(12)),
            ("nemochonk.expert_used_count", V::U32(3)),
            ("nemochonk.expert_shared_count", V::U32(1)),
            ("nemochonk.expert_weights_scale", V::F32(3.16)),
            ("nemochonk.expert_weights_norm", V::Bool(true)),
            ("nemochonk.expert_gating_func", V::U32(2)),
            ("nemochonk.moe_latent_size", V::U32(256)),
            ("nemochonk.router_bias_space", V::Str("score")),
            ("nemochonk.ssm.conv_kernel", V::U32(4)),
            ("nemochonk.ssm.group_count", V::U32(2)),
            ("nemochonk.ssm.state_size", V::U32(128)),
            ("nemochonk.ssm.time_step_rank", V::U32(2)),
            ("nemochonk.ssm.inner_size", V::U32(128)),
            ("nemochonk.hyper_connection.count", V::U32(3)),
        ];
        let settings: Vec<(&str, V)> = settings.iter().chain(more).copied().collect();
        let tensors: Vec<(&str, &[u64], u32, Option<Vec<u8>>)> = self.tensors.iter().map(|(name, dims, typ, bytes)| (name.as_str(), dims.as_slice(), *typ, Some(bytes.clone()))).collect();
        testfile::write(path, &settings, &tensors);
    }

    fn put(&mut self, name: &str, dims: &[u64], typ: u32, bytes: Vec<u8>) {
        let mut four = [1; 4];
        four[..dims.len()].copy_from_slice(dims);
        self.tensors.push((name.to_string(), four, typ, bytes));
    }

    /// Random numbers around 0, most of them within `size`.
    fn random(&mut self, count: usize, size: f32) -> Vec<f32> {
        self.seed += 1;
        numbers(self.seed, count, size)
    }

    fn floats(&mut self, name: &str, dims: &[u64], v: &[f32]) {
        assert_eq!(dims.iter().product::<u64>() as usize, v.len(), "{name}");
        self.put(name, dims, F32, v.iter().flat_map(|v| v.to_le_bytes()).collect());
    }

    /// Random weights whose product with numbers near 1 comes out near `gain`.
    fn matrix(&mut self, name: &str, typ: u32, dims: &[u64], gain: f32) {
        let (count, size) = (dims.iter().product::<u64>() as usize, gain / (dims[0] as f32).sqrt());
        let typ = if self.mixed { typ_of(name, typ, dims[0]) } else { typ };
        if typ == BF16 {
            let v = self.random(count, size);
            return self.put(name, dims, typ, v.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect());
        }
        if let Some(kq) = PACKED.into_iter().find(|kq| kq.typ() == typ) {
            self.seed += 1;
            // The same random codes twice: with a scale that shows how large their weights are, then with the one that makes them `size`.
            let made = |d: f32| blocks(kq, count / 256, self.seed, &[crate::lora::f16_bits(d)]);
            let (mut v, probe) = (vec![0.0; count], 1.0 / 1024.0);
            kq.dequantize(&made(probe), &mut v);
            let is = (v.iter().map(|v| v * v).sum::<f32>() / count as f32).sqrt();
            let bytes = made(probe * size / is);
            return self.put(name, dims, typ, bytes);
        }
        if typ == F32 {
            let v = self.random(count, size);
            return self.floats(name, dims, &v);
        }
        self.seed += 1;
        let mut state = self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut byte = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 48) as u8
        };
        let mut bytes = vec![];
        for _ in 0..count / 32 {
            if typ == Q8_0 {
                // Random bytes are some 74 in size.
                bytes.extend(crate::lora::f16_bits(size / 74.0).to_le_bytes());
                bytes.extend((0..32).map(|_| byte()));
            } else {
                // Random codes are some 5.9 in size.
                bytes.push(((size / 5.9).log2().round() as i32 + 127 + (byte() % 3) as i32) as u8);
                bytes.extend((0..16).map(|_| byte()));
            }
        }
        self.put(name, dims, typ, bytes);
    }

    /// A norm's weights near 1, and with `bias` its bias of this size.
    fn norm(&mut self, name: &str, n: u64, bias: Option<f32>) {
        let v: Vec<f32> = self.random(n as usize, 0.2).iter().map(|v| 1.0 + v).collect();
        self.floats(&format!("{name}.weight"), &[n], &v);
        if let Some(size) = bias {
            let v = self.random(n as usize, size);
            self.floats(&format!("{name}.bias"), &[n], &v);
        }
    }

    /// Three numbers between 0 and `most`.
    fn shares(&mut self, most: f32) -> Vec<f32> {
        self.random(3, 1.0).iter().map(|v| most / (1.0 + (-v).exp())).collect()
    }

    /// How a part reads and writes the streams.
    fn joint(&mut self, p: &str, part: &str) {
        let (read, write, forget) = (self.shares(1.0), self.shares(2.0), self.shares(0.1));
        self.floats(&format!("{p}hc_{part}_read.weight"), &[3], &read);
        self.floats(&format!("{p}hc_{part}_write.weight"), &[3], &write);
        let mix: Vec<f32> = (0..9).map(|i| if i % 4 == 0 { 1.0 - forget[i / 4] } else { 0.0 }).collect();
        self.floats(&format!("{p}hc_{part}_mix.weight"), &[3, 3], &mix);
    }

    fn block(&mut self, p: &str, kind: &str) {
        self.norm(&format!("{p}attn_norm"), 256, None);
        self.joint(p, "attn");
        let key = self.key;
        let mut matrices = |of: &[(&str, u32, &[u64], f32)]| of.iter().for_each(|(name, typ, dims, gain)| self.matrix(&format!("{p}{name}.weight"), *typ, dims, *gain));
        if kind.starts_with('M') {
            matrices(&[
                ("attn_q", Q8_0, &[256, 256], 1.0),
                ("attn_k", Q8_0, &[256, 768], 1.0),
                ("attn_v", Q8_0, &[256, 384], 1.0),
                ("attn_gate", Q8_0, &[256, 128], 2.0),
                ("ssm_beta", Q8_0, &[256, 6], 1.0),
                ("ssm_alpha", Q8_0, &[256, 2], 1.0),
                ("attn_output", Q8_0, &[128, 256], 1.0),
                ("ssm_conv1d", F32, &[4, 1408], 1.0),
            ]);
            let a: Vec<f32> = self.random(2, 0.5).iter().map(|v| -v.exp()).collect();
            self.floats(&format!("{p}ssm_a.weight"), &[2], &a);
            let dt: Vec<f32> = self.random(2, 3.0).iter().map(|v| v - 6.0).collect();
            self.floats(&format!("{p}ssm_dt.bias"), &[2], &dt);
            self.norm(&format!("{p}ssm_norm"), 128, None);
        } else {
            matrices(&[
                ("attn_q", Q8_0, &[256, 2 * key], 3.0),
                ("attn_k", Q8_0, &[256, key], 2.0),
                ("attn_v", Q8_0, &[256, key], 1.0),
                ("attn_output", Q8_0, &[2 * key, 256], 1.0),
                ("indexer.attn_q_b", Q8_0, &[256, 2 * key], 1.0),
                ("indexer.attn_k", Q8_0, &[256, key], 1.0),
                ("indexer.proj", F32, &[256, 2], 1.0),
            ]);
            self.norm(&format!("{p}indexer.q_norm"), 256, Some(0.1));
            // A bias this large makes the keys alike, and scores of exactly 0 common: equal ones at the edge of the choice.
            self.norm(&format!("{p}indexer.k_norm"), key, Some(1.0));
        }
        if kind.len() == 1 {
            return;
        }
        self.norm(&format!("{p}ffn_norm"), 256, None);
        self.joint(p, "ffn");
        if kind.ends_with('-') {
            self.matrix(&format!("{p}ffn_up.weight"), Q8_0, &[256, 256], 3.0);
            self.matrix(&format!("{p}ffn_down.weight"), Q8_0, &[256, 256], 1.0);
            return;
        }
        let read = self.shares(1.0);
        self.floats(&format!("{p}hc_moe_read.weight"), &[3], &read);
        self.norm(&format!("{p}ffn_pre_exp_norm"), 256, None);
        self.norm(&format!("{p}ffn_routed_norm"), 256, None);
        let bias = self.random(12, 0.05);
        self.floats(&format!("{p}exp_probs_b.bias"), &[12], &bias);
        for (name, typ, dims, gain) in [
            ("ffn_gate_inp", F32, [256, 12].as_slice(), 2.0),
            ("ffn_latent_down", Q8_0, &[256, 256], 3.0),
            ("ffn_latent_up", Q8_0, &[256, 256], 1.0),
            ("ffn_up_shexp", Q8_0, &[256, 256], 3.0),
            ("ffn_down_shexp", Q8_0, &[256, 256], 1.0),
            ("ffn_up_exps", MXFP4, &[256, 256, 12], 3.0),
            ("ffn_down_exps", MXFP4, &[256, 256, 12], 1.0),
        ] {
            self.matrix(&format!("{p}{name}.weight"), typ, dims, gain);
        }
    }
}

/// A table in one of the packings that `typ_of` gives one, brought to Q8_0: every number to the nearest of 255 steps of its 32's largest.
fn in_q8(typ: u32, bytes: &[u8]) -> Vec<u8> {
    let v: Vec<f32> = match PACKED.into_iter().find(|kq| kq.typ() == typ) {
        Some(kq) => {
            let mut v = vec![0.0; bytes.len() / kq.block_bytes() * 256];
            kq.dequantize(bytes, &mut v);
            v
        }
        None => bytes.chunks_exact(2).map(|half| f32::from_le_bytes([0, 0, half[0], half[1]])).collect(),
    };
    let unit = |v: &[f32]| {
        let d = crate::lora::f16_bits(v.iter().fold(0f32, |most, v| most.max(v.abs())) / 127.0);
        let step = crate::cpu::q8_row(&[&d.to_le_bytes()[..], &[1; 32]].concat())[0];
        [&d.to_le_bytes()[..], &v.iter().map(|v| (v / step).round().clamp(-127.0, 127.0) as i8 as u8).collect::<Vec<_>>()].concat()
    };
    v.chunks_exact(32).flat_map(unit).collect()
}
