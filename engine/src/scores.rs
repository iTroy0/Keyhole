//! The router's scores beyond its ten picks, written for the study of reading experts ahead
//! (`results/archive/placement-history.md`): with KEYHOLE_SCORES=FILE in the environment, every step, short run
//! and batch of Qwen3.8-Flash-Next writes, for each of its positions and layers, the `KEEP`
//! experts the router scores highest with their logits, the log of the sum of the exponentials
//! of all 512 logits (so that any expert's share of the softmax is exp(logit - that)), and the
//! picks the GPU made.
//!
//! The logits are computed again on the CPU from the layer's h′ as the CPU has it for its own
//! experts, with the router's f32 weights (the GPU reads the same values as bf16, which they
//! are), summed in another order: they equal the GPU's to a few parts in ten million, and the
//! file's own picks say where the two orders part at a near tie. Nothing the model computes reads
//! them, so no number of the run changes. Without the variable none of this exists.
//!
//! The file: four u32 (layers, KEEP, picks a layer, experts a layer), then for every position,
//! for every layer: the f32 log-sum, KEEP u16 experts best first, their KEEP f32 logits, and the
//! picks as u16 in the order the GPU gave them.

use std::fs::File;
use std::io::{self, BufWriter, Write};

use crate::gguf::{self, Gguf};

/// Experts kept a position and layer, best first.
pub const KEEP: usize = 64;
const THREADS: usize = 8;

pub struct Scores {
    out: BufWriter<File>,
    weights: Vec<f32>, // [layer][expert][d], the routers' rows of the 512 experts
    layers: usize,
    experts: usize,
    d: usize,
    used: usize,
    run: Vec<u8>, // the current run's records, [layer][position]; written at its last layer as [position][layer]
}

impl Scores {
    /// Some if KEYHOLE_SCORES names a file: the routers read from the model's file (251 MB of RAM).
    pub fn from_env(g: &Gguf, layers: usize, experts: usize, d: usize, used: usize) -> io::Result<Option<Scores>> {
        let Some(path) = std::env::var_os("KEYHOLE_SCORES") else { return Ok(None) };
        assert!(d % 16 == 0 && experts <= 1 << 16, "the scores' sums go sixteen at a time");
        let mut weights = Vec::with_capacity(layers * experts * d);
        for l in 0..layers {
            let name = format!("blk.{l}.ffn_gate_inp.weight");
            let t = g.tensor(&name, gguf::F32);
            assert_eq!(t.dims, [d as u64, experts as u64], "{name} is not [d][experts]");
            weights.extend(g.f32s(&mut File::open(&t.file)?, &name)?);
        }
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(&[layers, KEEP, used, experts].map(|n| n as u32).iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(Some(Scores { out, weights, layers, experts, d, used, run: vec![] }))
    }

    fn record(&self) -> usize {
        4 + KEEP * 6 + self.used * 2
    }

    /// Layer `l` of a run of `count` positions: `x` their h′ ([position][d]), `picks` the GPU's
    /// rows ([position][3 used]: the picks first). At the last layer the run's records go to the file.
    pub fn layer(&mut self, l: usize, x: &[f32], picks: &[u32], count: usize) -> io::Result<()> {
        let (d, experts, used) = (self.d, self.experts, self.used);
        let w = &self.weights[l * experts * d..][..experts * d];
        let mut logits = vec![0f32; count * experts]; // [position][expert]
        let each = logits.len().div_ceil(THREADS);
        std::thread::scope(|s| {
            for (c, part) in logits.chunks_mut(each).enumerate() {
                s.spawn(move || {
                    for (i, out) in part.iter_mut().enumerate() {
                        let (t, e) = ((c * each + i) / experts, (c * each + i) % experts);
                        *out = dot(&w[e * d..][..d], &x[t * d..][..d]);
                    }
                });
            }
        });
        if l == 0 {
            self.run.clear();
        }
        for t in 0..count {
            let row = &logits[t * experts..][..experts];
            let top = row.iter().copied().fold(f32::MIN, f32::max) as f64;
            let lse = (top + row.iter().map(|&r| (r as f64 - top).exp()).sum::<f64>().ln()) as f32;
            let mut best: Vec<usize> = (0..experts).collect();
            best.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            self.run.extend(lse.to_le_bytes());
            best[..KEEP].iter().for_each(|&e| self.run.extend((e as u16).to_le_bytes()));
            best[..KEEP].iter().for_each(|&e| self.run.extend(row[e].to_le_bytes()));
            picks[t * 3 * used..][..used].iter().for_each(|&e| self.run.extend((e as u16).to_le_bytes()));
        }
        if l + 1 == self.layers {
            let size = self.record();
            assert_eq!(self.run.len(), self.layers * count * size, "a run's layers were not all recorded");
            for t in 0..count {
                for l in 0..self.layers {
                    self.out.write_all(&self.run[(l * count + t) * size..][..size])?;
                }
            }
            self.out.flush()?;
        }
        Ok(())
    }
}

/// Sixteen sums side by side, then their total: the order is fixed, so two runs agree to the bit.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            acc[i] += a[i] * b[i];
        }
    }
    acc.iter().sum()
}

#[cfg(test)]
mod tests {
    #[test]
    fn dot_is_the_sum_of_products() {
        let a: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let b = vec![0.5f32; 32];
        assert_eq!(super::dot(&a, &b), (0..32).sum::<i32>() as f32 * 0.5);
    }
}
