//! A small made-up picture file for the tests, of the real one's kinds of tensors in its order: width 64 in four heads, three blocks,
//! 128 hidden values, random weights.

use crate::gguf::{BF16, F32};
use crate::nemo_kernels::testing::numbers;
use crate::sources::testfile::{self, V};
use std::path::Path;

pub const WIDTH: usize = 64;

/// Writes the file; its rows are `out` numbers wide.
pub fn write(path: &Path, out: usize) {
    write_with(path, out, &[]);
}

/// `write` with these settings in place of its own.
pub fn write_with(path: &Path, out: usize, other: &[(&str, u32)]) {
    let (w, hidden, out) = (WIDTH as u64, 128u64, out as u64);
    let mut seed = 0;
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![];
    let mut put = |name: String, dims: Vec<u64>, typ: u32, gain: f32| {
        seed += 1;
        let count = dims.iter().product::<u64>() as usize;
        let v = match dims.len() {
            1 => numbers(seed, count, 0.2).iter().map(|v| 1.0 + v).collect(),
            _ => numbers(seed, count, gain / ((count as u64 / dims[dims.len() - 1]) as f32).sqrt()),
        };
        let bytes = v.iter().flat_map(|v| if typ == BF16 { ((v.to_bits() >> 16) as u16).to_le_bytes().to_vec() } else { v.to_le_bytes().to_vec() }).collect();
        tensors.push((name, dims, typ, bytes));
    };
    put("mm.patch_merger.weight".into(), vec![4 * w, w], F32, 1.0);
    put("mm.input_norm.weight".into(), vec![w], F32, 1.0);
    put("v.token_embd.img_break".into(), vec![out], F32, 1.0);
    put("v.pre_ln.weight".into(), vec![w], F32, 1.0);
    put("v.patch_embd.weight".into(), vec![14, 14, 3, w], F32, 1.0);
    for b in [0, 2, 1] {
        let sizes: [(&str, Vec<u64>, u32); 9] = [
            ("attn_k", vec![w, w], BF16),
            ("attn_out", vec![w, w], BF16),
            ("attn_q", vec![w, w], BF16),
            ("attn_v", vec![w, w], BF16),
            ("ln1", vec![w], F32),
            ("ffn_gate", vec![w, hidden], BF16),
            ("ffn_down", vec![hidden, w], BF16),
            ("ffn_up", vec![w, hidden], BF16),
            ("ln2", vec![w], F32),
        ];
        for (name, dims, typ) in sizes {
            put(format!("v.blk.{b}.{name}.weight"), dims, typ, 2.0);
        }
    }
    put("mm.1.weight".into(), vec![w, out], BF16, 1.0);
    put("mm.2.weight".into(), vec![out, out], BF16, 1.0);
    let mut settings = vec![
        ("general.architecture", V::Str("clip")),
        ("clip.projector_type", V::Str("pixtral")),
        ("clip.vision.projection_dim", V::U32(out as u32)),
        ("clip.vision.preproc_image_size", V::U32(1540)),
        ("clip.vision.image_resize_algo", V::Str("bicubic_opencv")),
        ("clip.vision.patch_size", V::U32(14)),
        ("clip.vision.spatial_merge_size", V::U32(2)),
        ("clip.vision.embedding_length", V::U32(w as u32)),
        ("clip.vision.feed_forward_length", V::U32(hidden as u32)),
        ("clip.vision.block_count", V::U32(3)),
        ("clip.vision.attention.head_count", V::U32(4)),
        ("clip.vision.attention.layer_norm_epsilon", V::F32(1e-5)),
        ("clip.rope.freq_base", V::F32(10000.0)),
        ("clip.use_silu", V::Bool(true)),
        ("clip.vision.image_mean", V::F32s(&[0.48145467, 0.4578275, 0.40821072])),
        ("clip.vision.image_std", V::F32s(&[0.26862955, 0.2613026, 0.2757771])),
    ];
    for (key, v) in other {
        settings.iter_mut().find(|s| s.0 == *key).expect("a setting of the file").1 = V::U32(*v);
    }
    let tensors: Vec<(&str, &[u64], u32, Option<Vec<u8>>)> = tensors.iter().map(|(name, dims, typ, bytes)| (name.as_str(), &dims[..], *typ, Some(bytes.clone()))).collect();
    testfile::write(path, &settings, &tensors);
}
