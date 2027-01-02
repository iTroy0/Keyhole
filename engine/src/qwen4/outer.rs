//! Layer-outer super-chunk prefill (`KEYHOLE_LAYER_OUTER`): runs each layer across all sub-chunks
//! of a super-chunk before moving to the next layer, keeping KV cache and DeltaNet state strictly
//! causal while reading every non-VRAM expert from the drive once per layer. Phase B runs on the
//! GPU scratch, and the inter-chunk buffers are aliased in the tail of the shared expert buffers.

use super::batch::{On, copy_words};
use super::*;

/// Auto-on threshold and super-chunk size on SSD-bound models when `KEYHOLE_LAYER_OUTER` is unset
/// or `1`.
const AUTO_FROM: usize = 8192;
const SUPER_MAX: usize = 16384;

/// `v_n` is split into 4 equal quarters so each piece fits inside one shared buffer's expert tail.
const VN_PARTS: usize = 4;

/// Alignment for aliased Vulkan storage buffers in `shared_memories`.
const ALIGN: u64 = 65536;

/// RAM slot reserves used when pinning each layer's hottest tail experts so later layers do not
/// evict the working set needed when generation starts.
const PIN_HEADROOM: usize = 1250;
const PIN_FLOOR: usize = 1150;

/// Tail window and decay half-life (matching `tiers::Worth`) for post-layer moves and RAM pinning.
const TAIL_WINDOW: usize = 2048;
const TAIL_HALF_LIFE: f32 = 400.0;

#[derive(Clone, Copy)]
struct OuterDims {
    dd: usize,
    wf: usize,
    rt: usize,
    pk: usize,
}

struct OuterVram {
    buffers: [Buffer; 10], // [vn0..vn3, w, fsh, moe, route, hm, picks]
    vn_chunk: usize,
    parked: Vec<(usize, usize, u32)>, // (layer, expert, original slot)
}

pub(super) enum OuterRun {
    Done(Vec<f32>),
    Stopped,
    Skipped,
}

impl Qwen4 {
    /// `(min_tokens, super_chunk_max)` advertised to `server/request.rs::feed`.
    pub(super) fn outer_span(&self) -> Option<(usize, usize)> {
        self.outer_config()
    }

    /// Entry point from `batch_in`: runs the whole prompt layer-outer, returns `Stopped` if `on`
    /// cancels mid-run (with VRAM and recurrent state restored), or `Skipped` to fall back to the
    /// normal chunk-outer loop.
    pub(super) fn layer_outer_batch(&mut self, tokens: &[u32], wanted: bool, mut on: Option<&mut dyn FnMut(f64) -> bool>) -> io::Result<OuterRun> {
        let Some((from, super_max)) = self.outer_config() else {
            return Ok(OuterRun::Skipped);
        };
        if tokens.len() < from || self.record {
            return Ok(OuterRun::Skipped);
        }
        let dims = self.outer_dims();
        let first_len = tokens.len().min(super_max);
        let target_first = reach(self.pos + tokens.len(), self.ctx, self.key_bytes, self.store.expert_bytes()).max(self.first);
        if self.outer_plan(target_first, first_len, dims).is_none() {
            return Ok(OuterRun::Skipped);
        }
        let start = self.pos;
        let mut logits = vec![];
        let chunks: Vec<&[u32]> = tokens.chunks(super_max).collect();
        let total_tokens = tokens.len();
        let mut done_tokens = 0usize;
        for (ci, chunk) in chunks.iter().enumerate() {
            let is_last = ci + 1 == chunks.len();
            let read = is_last && (wanted || !self.output_unasked());
            let mut chunk_on = on.as_deref_mut().map(|cb| {
                let (base, len) = (done_tokens, chunk.len());
                move |share: f64| cb((base as f64 + share * len as f64) / total_tokens as f64)
            });
            let cb_ref: Option<&mut dyn FnMut(f64) -> bool> = chunk_on.as_mut().map(|f| f as &mut dyn FnMut(f64) -> bool);
            match self.layer_outer(chunk, read, dims, cb_ref)? {
                OuterRun::Done(out) => {
                    if is_last {
                        logits = out;
                    }
                    done_tokens += chunk.len();
                }
                OuterRun::Stopped => {
                    if start < self.pos || self.broken {
                        self.rewind(start);
                    }
                    return Ok(OuterRun::Stopped);
                }
                // Unreachable while `target_first` bounds every chunk's `self.first`.
                OuterRun::Skipped => return Ok(OuterRun::Skipped),
            }
        }
        if let Some(lookup) = &mut self.lookup {
            lookup.put(start, tokens);
        }
        self.head_seen_anew(start);
        self.head_seen(tokens);
        self.keep(0);
        self.broken = false;
        Ok(OuterRun::Done(logits))
    }

    /// `(min_tokens, super_chunk_max)` for `KEYHOLE_LAYER_OUTER`: `0` disables it; unset or `1`
    /// enables it from 8,192 tokens on SSD-bound models; an integer >= 2 sets a custom threshold.
    fn outer_config(&self) -> Option<(usize, usize)> {
        if self.grouped.slots == 0 || self.shared_memories.is_empty() || self.store.slots < self.experts {
            return None;
        }
        match std::env::var("KEYHOLE_LAYER_OUTER").ok().as_deref() {
            Some("0") => None,
            None | Some("1") => (self.layers * self.experts > self.in_vram + self.store.slots).then_some((AUTO_FROM, SUPER_MAX)),
            Some(s) => s.parse::<usize>().ok().filter(|&n| n >= 2).map(|n| (n, n.max(self.most()))),
        }
    }

    fn outer_dims(&self) -> OuterDims {
        OuterDims {
            dd: self.outer[0].size() as usize / (self.made * 4),
            wf: self.outer[1].size() as usize / (self.made * 4),
            rt: self.outer[4].size() as usize / (self.made * 4),
            pk: 3 * self.used,
        }
    }

    /// Plans placement of the 10 inter-chunk buffers in the tail of `shared_memories` strictly
    /// past `kv_floor` for `first`. Returns `None` if they do not fit without allocating VRAM.
    fn outer_plan(&self, first: usize, total: usize, dims: OuterDims) -> Option<Vec<(usize, u64, u64)>> {
        let align = |n: u64| n.div_ceil(ALIGN) * ALIGN;
        let vn_chunk = total.div_ceil(VN_PARTS);
        let vn_sz = align((vn_chunk * dims.dd * 4) as u64);
        let d = self.d;
        let sizes = [
            vn_sz,
            vn_sz,
            vn_sz,
            vn_sz,
            align((total * dims.wf * 4) as u64),
            align((total * d * 4) as u64),
            align((total * d * 4) as u64),
            align((total * dims.rt * 4) as u64),
            align((total * d * 4) as u64),
            align((total * dims.pk * 4) as u64),
        ];
        let one_def = self.store.expert_bytes();
        let mut cands: Vec<(usize, u64, u64, u64)> = self
            .shared_memories
            .iter()
            .enumerate()
            .filter_map(|(b, &(_, buf_size))| {
                let own = (0..self.layers).find(|&l| self.home[l] == b).map(|l| self.ones[l])?;
                let kv_floor = below(first, one_def, own) as u64 * own as u64;
                let avail = buf_size.saturating_sub(kv_floor);
                (avail >= ALIGN).then_some((b, avail, buf_size, kv_floor))
            })
            .collect();
        cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut used_tail = vec![0u64; self.shared_memories.len()];
        let mut placed = vec![None; sizes.len()];
        let mut order: Vec<usize> = (0..sizes.len()).collect();
        order.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]));
        for &si in &order {
            let sz = sizes[si];
            let &(b, _, buf_size, _) = cands.iter().find(|&&(b, _, buf_size, kv_floor)| {
                let end = buf_size - used_tail[b];
                end >= kv_floor + sz && ((end - sz) & !(ALIGN - 1)) >= kv_floor
            })?;
            let off = (buf_size - used_tail[b] - sz) & !(ALIGN - 1);
            placed[si] = Some((b, off, sz));
            used_tail[b] = buf_size - off;
        }
        placed.into_iter().collect()
    }

    /// Parks the expert slots covered by the aliased tail region and creates the 10 aliased
    /// `Buffer` handles over `shared_memories`.
    fn outer_borrow_vram(&mut self, total: usize, dims: OuterDims) -> Option<OuterVram> {
        let placed = self.outer_plan(self.first, total, dims)?;
        let mut used_tail = vec![0u64; self.shared_memories.len()];
        for &(b, off, _) in &placed {
            let (_, buf_size) = self.shared_memories[b];
            used_tail[b] = used_tail[b].max(buf_size - off);
        }
        let mut parked = vec![];
        let mut touched_layers = vec![false; self.layers];
        for (b, &(_, buf_size)) in self.shared_memories.iter().enumerate() {
            let ut = used_tail[b];
            if ut == 0 {
                continue;
            }
            let Some(own) = (0..self.layers).find(|&l| self.home[l] == b).map(|l| self.ones[l]) else {
                continue;
            };
            let tail_slot = ((buf_size - ut) / own as u64) as u32;
            for l in 0..self.layers {
                if self.home[l] != b {
                    continue;
                }
                for e in 0..self.experts {
                    let id = l * self.experts + e;
                    if self.slot[id] != NONE && self.slot[id] >= tail_slot {
                        parked.push((l, e, self.slot[id]));
                        self.slot[id] = NONE;
                        touched_layers[l] = true;
                    }
                }
            }
        }
        for l in 0..self.layers {
            if touched_layers[l] {
                self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * self.experts..][..self.experts]));
            }
        }
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.gpu.barrier(&mut enc);
        self.gpu.submit([enc.finish()]);
        let buffers = std::array::from_fn(|si| {
            let (b, off, sz) = placed[si];
            self.gpu.alias(self.shared_memories[b].0, off, sz)
        });
        Some(OuterVram { buffers, vn_chunk: total.div_ceil(VN_PARTS), parked })
    }

    fn outer_copy_in(&self, enc: &mut wgpu::CommandEncoder, vs: &[Buffer; 10], vn_chunk: usize, first: usize, count: usize, dims: OuterDims) {
        let d = self.d;
        let (vi, vo) = (first / vn_chunk, first % vn_chunk);
        enc.copy_buffer_to_buffer(&vs[vi], (vo * dims.dd * 4) as u64, &self.outer[0], 0, (count * dims.dd * 4) as u64);
        enc.copy_buffer_to_buffer(&vs[4], (first * dims.wf * 4) as u64, &self.outer[1], 0, (count * dims.wf * 4) as u64);
        enc.copy_buffer_to_buffer(&vs[5], (first * d * 4) as u64, &self.outer[2], 0, (count * d * 4) as u64);
        enc.copy_buffer_to_buffer(&vs[6], (first * d * 4) as u64, &self.outer[3], 0, (count * d * 4) as u64);
        enc.copy_buffer_to_buffer(&vs[7], (first * dims.rt * 4) as u64, &self.outer[4], 0, (count * dims.rt * 4) as u64);
        enc.clear_buffer(&self.cpu_in, 0, Some((count * d * 4) as u64));
    }

    fn outer_copy_out(&self, enc: &mut wgpu::CommandEncoder, vs: &[Buffer; 10], vn_chunk: usize, first: usize, count: usize, dims: OuterDims) {
        let d = self.d;
        let (vi, vo) = (first / vn_chunk, first % vn_chunk);
        enc.copy_buffer_to_buffer(&self.outer[0], 0, &vs[vi], (vo * dims.dd * 4) as u64, (count * dims.dd * 4) as u64);
        enc.copy_buffer_to_buffer(&self.outer[1], 0, &vs[4], (first * dims.wf * 4) as u64, (count * dims.wf * 4) as u64);
        enc.copy_buffer_to_buffer(&self.outer[2], 0, &vs[5], (first * d * 4) as u64, (count * d * 4) as u64);
        enc.copy_buffer_to_buffer(&self.outer[3], 0, &vs[6], (first * d * 4) as u64, (count * d * 4) as u64);
        enc.copy_buffer_to_buffer(&self.outer[4], 0, &vs[7], (first * dims.rt * 4) as u64, (count * dims.rt * 4) as u64);
    }

    /// Runs one super-chunk layer-outer. Returns `Skipped` without mutating model state if the
    /// aliased tail buffers do not fit, or `Stopped` if `on` cancels between layers.
    fn layer_outer(&mut self, tokens: &[u32], read: bool, dims: OuterDims, mut on: Option<&mut dyn FnMut(f64) -> bool>) -> io::Result<OuterRun> {
        let (layers, experts) = (self.layers, self.experts);
        let total = tokens.len();
        let most = self.most();
        let chunks: Vec<&[u32]> = tokens.chunks(most).collect();
        let offs: Vec<usize> = chunks.iter().scan(0usize, |acc, c| {
            let s = *acc;
            *acc += c.len();
            Some(s)
        }).collect();
        let max_c = chunks.iter().map(|c| c.len()).max().unwrap_or(0);
        let start = self.pos;
        assert!(start + total <= self.ctx, "{total} tokens at position {start} do not fit a context of {}", self.ctx);

        self.moves_made()?;
        self.copied();
        self.make_room(start + total)?;
        let Some(vram) = self.outer_borrow_vram(total, dims) else {
            return Ok(OuterRun::Skipped);
        };
        self.lend_out(max_c)?;
        self.exact_mask();
        let t_ask = Instant::now();
        let embedding = self.rows_ask_cut(tokens, 0)?;
        let due = self.hist.0 > 0;
        let mut ngram = if due { vec![] } else { self.rows_take()? };
        self.stats.ssd += t_ask.elapsed().as_secs_f64();
        self.send_back()?;
        self.store.copy_all();
        self.store.quiet(self.read_rule.is_some());
        self.routed.clear();
        self.routed.resize(total * layers * self.used, 0);
        self.inputs.clear();
        self.mixed.clear();

        let round_slots = self.grouped.slots.min(self.store.slots.max(1));
        let mut st_picks = vec![0u32; total * dims.pk];
        let s_picks = self.gpu.staging((max_c * dims.pk * 4) as u64);
        let q_pin = if self.store.slots > PIN_HEADROOM { (self.store.slots - PIN_HEADROOM) / layers } else { 0 };
        let mut pinned_tail = vec![];
        let rounded_old = std::mem::replace(&mut self.grouped.whole, true);
        let can_stop = start == 0 || self.checkpoints.iter().any(|c| c.pos == start);

        for l in 0..layers {
            if total >= 4096 {
                let to_fetch: Vec<u32> = (0..experts)
                    .filter(|&e| self.slot[l * experts + e] == NONE)
                    .map(|e| (l * experts + e) as u32)
                    .filter(|&id| !self.store.holds(id))
                    .collect();
                if !to_fetch.is_empty() && to_fetch.len() <= self.store.slots {
                    self.store.prefetch(&to_fetch)?;
                }
            }
            if l == self.hist.0 && due {
                let tn = Instant::now();
                ngram = self.rows_take()?;
                self.stats.ssd += tn.elapsed().as_secs_f64();
            }
            self.outer_phase_a(l, &chunks, &offs, &embedding, &ngram, &vram.buffers, vram.vn_chunk, dims, &s_picks, &mut st_picks, read);
            let non_vram = self.outer_phase_b(l, &chunks, &offs, &vram.buffers, vram.vn_chunk, &st_picks, dims, round_slots)?;
            self.outer_post_layer(l, total, &non_vram, &st_picks, dims.pk, q_pin, &mut pinned_tail)?;
            if can_stop && l + 1 < layers {
                if let Some(cb) = on.as_deref_mut() {
                    if !cb((l + 1) as f64 / layers as f64) {
                        self.outer_restore_vram(vram, pinned_tail)?;
                        self.grouped.whole = rounded_old;
                        // Force `rewind` to restore the recurrent state at `start`.
                        self.broken = true;
                        self.rewind(start);
                        return Ok(OuterRun::Stopped);
                    }
                }
            }
        }

        let logits = self.outer_finish(&chunks, &offs, &vram, dims, read)?;
        self.outer_restore_vram(vram, pinned_tail)?;
        self.grouped.whole = rounded_old;
        self.pieces_touch(total);
        self.stats.tokens += total;
        self.pos += total;
        for c in &chunks {
            self.ring = k::ring(self.ring, c.len(), c.len(), self.copies);
        }
        Ok(OuterRun::Done(logits))
    }

    /// Reads the final logits (if `read`) and runs the drafting head across every sub-chunk so
    /// its keys and `head.last` match the chunk-outer path.
    fn outer_finish(&mut self, chunks: &[&[u32]], offs: &[usize], vram: &OuterVram, dims: OuterDims, read: bool) -> io::Result<Vec<f32>> {
        let mut logits = vec![];
        let mut ring = self.ring;
        for (ci, run) in chunks.iter().enumerate() {
            let (first, count) = (offs[ci], run.len());
            let last_chunk = ci + 1 == chunks.len();
            if self.head.is_some() || (read && last_chunk) {
                self.gpu.queue.write_buffer(&self.params, 0, &k::run(self.pos + first, count, 0, ring));
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                self.outer_copy_in(&mut enc, &vram.buffers, vram.vn_chunk, first, count, dims);
                self.gpu.submit([enc.finish()]);
                if read && last_chunk {
                    logits = self.outputs(count, false, None)?;
                }
                if self.head.is_some() {
                    self.head_run(self.pos + first, run, 1, false, Some(count - 1), count);
                }
            }
            ring = k::ring(ring, count, count, self.copies);
        }
        Ok(logits)
    }

    /// Phase A: runs mixer, router, shared expert, and VRAM experts for every sub-chunk at layer
    /// `l`, storing `hm`, `picked`, and the post-hot intermediate states in the aliased tail.
    #[allow(clippy::too_many_arguments)]
    fn outer_phase_a(
        &mut self,
        l: usize,
        chunks: &[&[u32]],
        offs: &[usize],
        embedding: &[f32],
        ngram: &[f32],
        vs: &[Buffer; 10],
        vn_chunk: usize,
        dims: OuterDims,
        s_picks: &Buffer,
        st_picks: &mut [u32],
        read: bool,
    ) {
        let (d, layers, used, experts) = (self.d, self.layers, self.used, self.experts);
        let mut ring = self.ring;
        for (ci, run) in chunks.iter().enumerate() {
            let (first, count) = (offs[ci], run.len());
            let by = self.chosen_by(count);
            self.gpu.queue.write_buffer(&self.params, 0, &k::run(self.pos + first, count, 0, ring));
            ring = k::ring(ring, count, count, self.copies);
            if l == 0 {
                self.gpu.queue.write_buffer(&self.cpu_in, 0, bytes(&embedding[first * d..][..count * d]));
            }
            if l == self.hist.0 && !ngram.is_empty() {
                self.gpu.queue.write_buffer(&self.ple_in, 0, bytes(&ngram[first * d..][..count * d]));
            }
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            if l > 0 {
                self.outer_copy_in(&mut enc, vs, vn_chunk, first, count, dims);
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                dispatch(&mut pass, &self.pipes, &self.layer[l].mixer, by);
                dispatch(&mut pass, &self.pipes, &self.layer[l].rest, by);
            }
            enc.copy_buffer_to_buffer(&self.hm, 0, &vs[8], (first * d * 4) as u64, (count * d * 4) as u64);
            enc.copy_buffer_to_buffer(&self.picked, 0, &vs[9], (first * dims.pk * 4) as u64, (count * dims.pk * 4) as u64);
            enc.copy_buffer_to_buffer(&self.picked, 0, s_picks, 0, (count * dims.pk * 4) as u64);
            enc.clear_buffer(&self.grouped.sums, 0, Some((count * d * 4) as u64));
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                let vram_jobs = &self.layer[l].vram;
                dispatch(&mut pass, &self.pipes, &vram_jobs[..vram_jobs.len() - 2], by);
            }
            self.gpu.submit([enc.finish()]);
            let picks_slice = &mut st_picks[first * dims.pk..][..count * dims.pk];
            self.gpu.read(&[s_picks], |_, back| copy_words(back, picks_slice));

            let mut uses = vec![0usize; experts];
            for t in 0..count {
                let picks = &st_picks[(first + t) * dims.pk..][..used];
                picks.iter().for_each(|&e| uses[e as usize] += 1);
                self.routed[((first + t) * layers + l) * used..][..used].copy_from_slice(picks);
            }
            let hot: Vec<(usize, u32)> = (0..experts)
                .filter(|&e| uses[e] > 0 && self.slot[l * experts + e] != NONE)
                .map(|e| (e, self.slot[l * experts + e]))
                .collect();
            self.grouped(None, None, 0, l, count, &st_picks[first * dims.pk..][..count * dims.pk], &hot, On::Hot, None);

            if l + 1 < layers || self.head.is_some() || (read && ci + 1 == chunks.len()) {
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                self.outer_copy_out(&mut enc, vs, vn_chunk, first, count, dims);
                self.gpu.submit([enc.finish()]);
            }
        }
    }

    /// Phase B: runs all active non-VRAM experts for layer `l` on the GPU scratch (RAM wave then
    /// SSD wave), overlapping host packing of round `ri + 1` with the GPU executing round `ri`.
    #[allow(clippy::too_many_arguments)]
    fn outer_phase_b(
        &mut self,
        l: usize,
        chunks: &[&[u32]],
        offs: &[usize],
        vs: &[Buffer; 10],
        _vn_chunk: usize,
        st_picks: &[u32],
        dims: OuterDims,
        round_slots: usize,
    ) -> io::Result<Vec<usize>> {
        let (d, layers, used, experts) = (self.d, self.layers, self.used, self.experts);
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let mut active = vec![false; experts];
        for t in 0..total {
            for &e in &st_picks[t * dims.pk..][..used] {
                if e != NONE && self.slot[l * experts + e as usize] == NONE {
                    active[e as usize] = true;
                }
            }
        }
        // Fixed ascending expert order so accumulation never depends on what the drive delivered.
        let non_vram: Vec<usize> = (0..experts).filter(|&e| active[e]).collect();
        let all_ids: Vec<u32> = non_vram.iter().map(|&e| (l * experts + e) as u32).collect();
        self.store.ask(&all_ids)?;
        if l + 1 < layers && total >= 4096 {
            let next_fetch: Vec<u32> = (0..experts)
                .filter(|&e| self.slot[(l + 1) * experts + e] == NONE)
                .map(|e| ((l + 1) * experts + e) as u32)
                .filter(|&id| !self.store.holds(id))
                .collect();
            if !next_fetch.is_empty() && next_fetch.len() + non_vram.len() + 32 <= self.store.unpinned() {
                self.store.prefetch(&next_fetch)?;
            }
        }

        let one = self.store.expert_bytes();
        let rounds: Vec<&[usize]> = non_vram.chunks(round_slots).collect();
        let pack_round = |store: &mut Store, gpu: &Gpu, from: &mut [(Buffer, *mut u8, vk::Event, bool); 2], turn: usize, round: &[usize]| -> io::Result<()> {
            let ids: Vec<u32> = round.iter().map(|&e| (l * experts + e) as u32).collect();
            store.wait(&ids)?;
            let (_, at, copied, asked) = from[turn].clone();
            if asked {
                gpu.wait_for_gpu(copied);
            }
            gpu.reset(copied);
            // Safety: `from` holds as many experts as the scratch and is waited for before reuse.
            pack(store, &ids, unsafe { std::slice::from_raw_parts_mut(at, ids.len() * one) });
            Ok(())
        };

        let mut cur_turn = self.grouped.rounds % 2;
        if let Some(first_round) = rounds.first() {
            pack_round(&mut self.store, &self.gpu, &mut self.grouped.from, cur_turn, first_round)?;
        }
        for (ri, round) in rounds.iter().enumerate() {
            let places: Vec<(usize, u32)> = round.iter().enumerate().map(|(i, &e)| (e, i as u32)).collect();
            let (from, _, copied, _) = self.grouped.from[cur_turn].clone();
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&from, 0, &self.grouped.to, 0, (round.len() * one) as u64);
            self.gpu.signal_cpu(&mut enc, copied);
            self.gpu.submit([enc.finish()]);
            self.grouped.from[cur_turn].3 = true;
            self.grouped.rounds += 1;

            for (ci, run) in chunks.iter().enumerate() {
                let (first, count) = (offs[ci], run.len());
                let picks_ci = &st_picks[first * dims.pk..][..count * dims.pk];
                let has_hit = picks_ci.chunks_exact(dims.pk).any(|row| row[..used].iter().any(|&e| e != NONE && round.contains(&(e as usize))));
                if !has_hit {
                    continue;
                }
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(&vs[8], (first * d * 4) as u64, &self.hm, 0, (count * d * 4) as u64);
                enc.copy_buffer_to_buffer(&vs[9], (first * dims.pk * 4) as u64, &self.picked, 0, (count * dims.pk * 4) as u64);
                enc.copy_buffer_to_buffer(&vs[6], (first * d * 4) as u64, &self.outer[3], 0, (count * d * 4) as u64);
                let pairs = self.grouped(Some(enc), None, 0, l, count, picks_ci, &places, On::Scratch, None);
                if pairs > 0 {
                    let mut enc2 = self.gpu.device.create_command_encoder(&Default::default());
                    enc2.copy_buffer_to_buffer(&self.outer[3], 0, &vs[6], (first * d * 4) as u64, (count * d * 4) as u64);
                    self.gpu.submit([enc2.finish()]);
                }
            }

            let next_turn = self.grouped.rounds % 2;
            if let Some(next_round) = rounds.get(ri + 1) {
                pack_round(&mut self.store, &self.gpu, &mut self.grouped.from, next_turn, next_round)?;
            }
            cur_turn = next_turn;
        }
        Ok(non_vram)
    }

    /// Promotes the hottest tail experts into VRAM and pins layer `l`'s top `q_pin` non-VRAM tail
    /// experts in RAM so later layers do not flush them before decoding starts.
    #[allow(clippy::too_many_arguments)]
    fn outer_post_layer(
        &mut self,
        l: usize,
        total: usize,
        non_vram: &[usize],
        st_picks: &[u32],
        pk: usize,
        q_pin: usize,
        pinned_tail: &mut Vec<u32>,
    ) -> io::Result<()> {
        if self.still && q_pin == 0 {
            return Ok(());
        }
        let experts = self.experts;
        let (worth, last_at) = outer_worth_tail(total, experts, self.used, pk, st_picks);
        if !self.still {
            let mut ups: Vec<(f32, usize)> = non_vram
                .iter()
                .copied()
                .filter(|&e| self.store.holds((l * experts + e) as u32))
                .map(|e| (worth[e], e))
                .collect();
            ups.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut downs: Vec<(f32, usize)> = (0..experts)
                .filter(|&e| self.slot[l * experts + e] != NONE)
                .map(|e| (worth[e], e))
                .collect();
            downs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let pairs: Vec<(usize, usize)> = ups
                .into_iter()
                .zip(downs)
                .take_while(|&((u, _), (d, _))| u > d)
                .map(|((_, up), (_, down))| (up, down))
                .collect();
            if !pairs.is_empty() {
                self.move_up(l, &pairs)?;
            }
        }
        if q_pin > 0 {
            let mut keep: Vec<(f32, usize)> = non_vram
                .iter()
                .copied()
                .filter(|&e| self.slot[l * experts + e] == NONE && last_at[e] != usize::MAX)
                .map(|e| (worth[e], e))
                .collect();
            keep.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut pinned_l = 0usize;
            for (_, e) in keep {
                if pinned_l >= q_pin || self.store.unpinned() <= PIN_FLOOR {
                    break;
                }
                let id = (l * experts + e) as u32;
                if self.store.holds(id) {
                    self.store.pin(id)?;
                    pinned_tail.push(id);
                    pinned_l += 1;
                }
            }
        }
        Ok(())
    }

    /// Releases the aliased tail buffers, refills parked VRAM slots from `pinned_tail` and then
    /// the original parked experts (waiting for any still on their way), and unpins `pinned_tail`.
    fn outer_restore_vram(&mut self, vram: OuterVram, pinned_tail: Vec<u32>) -> io::Result<()> {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.gpu.barrier(&mut enc);
        self.gpu.submit([enc.finish()]);
        self.gpu.wait();
        drop(vram.buffers);

        if !vram.parked.is_empty() {
            let (layers, experts) = (self.layers, self.experts);
            let mut touched_layers = vec![false; layers];
            let mut by_layer: Vec<Vec<(usize, u32)>> = vec![vec![]; layers];
            for &(l, e, old_slot) in &vram.parked {
                by_layer[l].push((e, old_slot));
            }
            for l in 0..layers {
                if by_layer[l].is_empty() {
                    continue;
                }
                let own = self.ones[l];
                let free_slots: Vec<u32> = by_layer[l].iter().map(|&(_, s)| s).collect();
                let mut cands = vec![];
                if !self.still {
                    for &id in &pinned_tail {
                        if cands.len() >= free_slots.len() {
                            break;
                        }
                        let (il, ie) = (id as usize / experts, id as usize % experts);
                        if il == l && self.slot[id as usize] == NONE && !cands.contains(&ie) {
                            cands.push(ie);
                        }
                    }
                }
                for &(e, _) in &by_layer[l] {
                    if cands.len() >= free_slots.len() {
                        break;
                    }
                    let id = (l * experts + e) as u32;
                    if self.slot[id as usize] == NONE && !cands.contains(&e) {
                        cands.push(e);
                    }
                }
                let ids: Vec<u32> = cands.iter().map(|&e| (l * experts + e) as u32).collect();
                if !ids.is_empty() {
                    self.store.ask(&ids)?;
                    self.store.wait(&ids)?;
                }
                for (e, s) in cands.into_iter().zip(free_slots) {
                    let id = (l * experts + e) as u32;
                    let at = s as u64 * own as u64;
                    if let Some(mut view) = self.gpu.queue.write_buffer_with(&self.hot[l], at, wgpu::BufferSize::new(own as u64).expect("an expert has bytes")) {
                        pack(&self.store, &[id], &mut view);
                        drop(view);
                        self.slot[id as usize] = s;
                        if self.copies_kept() {
                            self.store.stays_copy(id, true);
                        } else {
                            self.store.give(id);
                        }
                        touched_layers[l] = true;
                    }
                }
            }
            for l in 0..layers {
                if touched_layers[l] {
                    self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
                }
            }
        }

        for id in pinned_tail {
            if self.store.holds(id) {
                self.store.unpin(id);
            }
        }
        Ok(())
    }
}

/// Tail-window `Worth(400)` score evaluated at `t = total` (mirrors `tiers::Worth`).
fn outer_worth_tail(total: usize, experts: usize, used: usize, pk: usize, st_picks: &[u32]) -> (Vec<f32>, Vec<usize>) {
    let tail_start = total.saturating_sub(TAIL_WINDOW);
    let mut faded = vec![0.0f32; experts];
    let mut last_at = vec![usize::MAX; experts];
    for t in tail_start..total {
        let age = (total - 1 - t) as f32;
        let w = (-age / TAIL_HALF_LIFE).exp2();
        for &e in &st_picks[t * pk..][..used] {
            if e != NONE {
                let ei = e as usize;
                faded[ei] += w;
                last_at[ei] = t;
            }
        }
    }
    let worth = (0..experts)
        .map(|e| {
            if last_at[e] == usize::MAX {
                0.0
            } else {
                let c = 1.0 + faded[e];
                (c * c) / (1.0 + (total - 1 - last_at[e]) as f32)
            }
        })
        .collect();
    (worth, last_at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worth_tail_prefers_recent_and_ignores_old() {
        let (experts, used, pk, total) = (4, 1, 3, TAIL_WINDOW + 10);
        let mut picks = vec![NONE; total * pk];
        picks[0] = 0; // older than TAIL_WINDOW
        picks[(total - 100) * pk] = 1;
        picks[(total - 1) * pk] = 2;
        let (worth, last_at) = outer_worth_tail(total, experts, used, pk, &picks);
        assert_eq!(last_at[0], usize::MAX);
        assert_eq!(worth[0], 0.0);
        assert_eq!(last_at[3], usize::MAX);
        assert!(worth[2] > worth[1] && worth[1] > 0.0);
    }
}
