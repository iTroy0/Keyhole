//! The logits a caller's pick needs (KEYHOLE_FEW=1): where the caller writes the most likely token
//! (`write_most_likely`) or draws with top-k (`write`, `Qwen4::draws`), the GPU writes into RAM, from
//! the output's logits, only the rows that can matter to the pick (qwen4_kernels/few.rs), and the
//! rest of `Qwen4::logits` reads minus infinity. A run of four positions sent 4 MB of logits into
//! RAM and the CPU copied them out, behind which its next draft step waited on the GPU.
//!
//! The pick is the same. Each position's threshold T is reached by at least k of its logits, so the
//! k-th largest logit is T or above; every logit at T less the margin or above is written, and the
//! margin is more than the 1e-4 temperatures below the k-th largest down to which sampling.rs's draw
//! weighs tokens (`pick_and_best`, `Draws::pick`). So the most likely token, the k largest logits,
//! every token the draw weighs and their order are those of the whole row, and a token left out,
//! below them all, is weighed by neither. A caller that may read every logit (k = 0: `step`, a
//! batch, a pass whose caller forces tokens) has every row written whole, as before.

use super::*;

/// Whether the logits are sent into RAM as few as the caller's pick needs (KEYHOLE_FEW=1); off
/// unless asked, and only for a checking run in one piece (KEYHOLE_HALVES=0), which leaves its
/// logits in RAM under an event (`Qwen4::logits_ram`).
pub(super) fn asked() -> bool {
    std::env::var_os("KEYHOLE_FEW").is_some_and(|v| v == "1" || v == "check") && std::env::var_os("KEYHOLE_HALVES").is_some_and(|v| v == "0") && encode::between()
}

/// KEYHOLE_FEW=check: the whole logits copied into RAM as well, and each position's most likely
/// token and draws from the few held against the whole row's (`few_check`), counted.
pub(super) fn checking() -> bool {
    std::env::var_os("KEYHOLE_FEW").is_some_and(|v| v == "check")
}

/// The largest top-k sent as few; a caller's top-k above it has its rows written whole.
pub(super) const MOST_K: usize = 64;

/// What the CPU asks of the GPU (`ask`: k and the margin) and reads back (`at`, the RAM it writes).
pub(super) struct Few {
    pub(super) ask: Buffer,
    pub(super) at: *const u32,
    #[allow(dead_code)] // kept: the GPU writes `at` into it
    pub(super) held: Buffer,
    /// What the next run asks (`Qwen4::few_ask`): k (0 for every row) and the caller's temperature.
    pub(super) k: usize,
    pub(super) temperature: f64,
    /// The places of `Qwen4::logits` the last run's pairs set, and whether a row of it was whole.
    set: Vec<usize>,
    whole: bool,
    /// Each position's pairs, for the drawn guess (`Qwen4::guess_drawn`); none where a row was whole.
    pub(super) pairs: Vec<Vec<(u32, f32)>>,
    /// Positions sent as pairs, their pairs, positions sent whole, the most pairs at one.
    pub(super) counted: [u64; 4],
    /// KEYHOLE_FEW=check: picks held against the whole row's, and those that differed.
    pub(super) checked: [u64; 2],
}

impl Few {
    pub(super) fn new(ask: Buffer, held: Buffer, at: *const u32) -> Few {
        Few { ask, at, held, k: 0, temperature: 0.0, set: vec![], whole: true, pairs: vec![], counted: [0; 4], checked: [0; 2] }
    }
}

impl Qwen4 {
    /// Before a run's first submission: what its output sends into RAM (`ask`).
    pub(super) fn few_ask(&self) {
        if let Some(few) = &self.few {
            // Below the k-th logit, the draw weighs tokens down to 1e-4 temperatures (sampling.rs
            // `pick_and_best`); those rows are sent too, with 0.01 to spare for the threshold's rounding.
            let margin = (0.01 + 1e-4 * few.temperature) as f32;
            let words = [few.k as u32, margin.to_bits(), 0, 0];
            // Safety: four u32 are 16 bytes.
            self.gpu.queue.write_buffer(&few.ask, 0, unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, 16) });
        }
    }

    /// Before a pass: the caller's pick, by the most likely token (k = 1) or drawn with top-k
    /// (`draws`); else 0, every row whole. Set back after the pass (`few_done`).
    pub(super) fn few_for(&mut self, most_likely: bool) {
        if let Some(few) = &mut self.few {
            (few.k, few.temperature) = match (most_likely, &self.draws) {
                (true, _) => (1, 0.0),
                (false, Some(d)) if (1..=MOST_K).contains(&d.top_k()) => (d.top_k(), d.temperature()),
                _ => (0, 0.0),
            };
        }
    }

    /// After a pass: every row whole until a caller says otherwise, for what runs between two passes
    /// (a prompt's batch reads its last position's logits whole).
    pub(super) fn few_done(&mut self) {
        if let Some(few) = &mut self.few {
            (few.k, few.temperature) = (0, 0.0);
        }
        self.few_ask();
    }

    /// Once a run's logits' event is set: `logits` for its `wanted` positions from what the GPU
    /// wrote into RAM (qwen4_kernels/few.rs `OUT`), minus infinity where it wrote nothing.
    pub(super) fn few_read(&mut self, wanted: usize) {
        let vocab = self.vocab;
        let few = self.few.as_mut().expect("asked for");
        let logits = &mut self.logits;
        if few.whole {
            logits.clear();
        } else {
            for &i in &few.set {
                if i < logits.len() {
                    logits[i] = f32::NEG_INFINITY;
                }
            }
        }
        logits.resize(wanted * vocab, f32::NEG_INFINITY);
        (few.whole, few.pairs) = (false, vec![]);
        few.set.clear();
        let (most, dense) = (k::FEW_MOST, 16 + SHORT * k::FEW_MOST * 2);
        for t in 0..wanted {
            // Safety: the RAM the GPU wrote before the logits' event: the counts, then SHORT times FEW_MOST
            // pairs, then SHORT whole rows, as k::few_out writes them.
            let n = unsafe { std::ptr::read_volatile(few.at.add(t)) };
            if n == k::FEW_DENSE {
                let row = unsafe { std::slice::from_raw_parts(few.at.add(dense + t * vocab) as *const f32, vocab) };
                logits[t * vocab..][..vocab].copy_from_slice(row);
                few.whole = true;
                few.counted[2] += 1;
                continue;
            }
            assert!(n as usize <= most, "more pairs than their room");
            let pairs: Vec<(u32, f32)> = (0..n as usize).map(|i| unsafe { (*few.at.add(16 + (t * most + i) * 2), f32::from_bits(*few.at.add(16 + (t * most + i) * 2 + 1))) }).collect();
            for &(r, v) in &pairs {
                logits[t * vocab + r as usize] = v;
                few.set.push(t * vocab + r as usize);
            }
            few.counted[0] += 1;
            few.counted[1] += n as u64;
            few.counted[3] = few.counted[3].max(n as u64);
            few.pairs.push(pairs);
        }
        if few.whole {
            few.pairs.clear();
        }
    }

    /// KEYHOLE_FEW=check: each of the `wanted` positions' most likely token, and with `draws` the
    /// draws a pass's picks and guess make there, from the few (`logits`, and the pairs) against
    /// the whole rows the run also copied into RAM (`whole`).
    pub(super) fn few_check(&mut self, wanted: usize, whole: &[f32], draws: Option<crate::sampling::Draws>) {
        let vocab = self.vocab;
        let few = self.few.as_mut().expect("asked for");
        for t in 0..wanted {
            let (mine, all) = (&self.logits[t * vocab..][..vocab], &whole[t * vocab..][..vocab]);
            let mut differed = most_likely(mine) != most_likely(all);
            if let Some(d) = &draws {
                for k in 1..=wanted {
                    let token = d.pick_logits(k, all);
                    differed |= d.pick_logits(k, mine) != token;
                    differed |= few.pairs.get(t).is_some_and(|pairs| d.pick(k, pairs).0 != token);
                }
            }
            few.checked[0] += 1;
            few.checked[1] += differed as u64;
        }
    }
}
