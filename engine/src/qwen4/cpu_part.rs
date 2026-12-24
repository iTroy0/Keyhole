//! The CPU's part of a layer (`cpu_part`): the picked experts that VRAM does not hold,
//! computed from RAM and handed to the GPU; a checking run's in halves (`CpuSplit`); and
//! which experts never waiting reads into RAM (`ReadRule`).

use super::*;

/// Blocks of 32 weights a step's CPU puts in place at a time from VRAM's copies of the moves'
/// leavers (`cpu_part`, `back`): 147 KB of IQ4_NL, a few us, before it looks for the picks again.
const COPY_BLOCKS: usize = 8192;

/// Whether a CPU part that wrote its sum into VRAM (`Qwen4::cpu_bar`) reads the last word of it
/// back before it sets the GPU's event (`gpu::landed`). The sum goes over the card's link as
/// posted writes and the event is set in the driver's memory elsewhere; a store fence orders the
/// two as the processor sees them, and the GPU's join waits for the event alone. Without the read,
/// with the CPU loaded, the GPU took a layer's sum otherwise than written: 6 trials of 113 of the
/// going-back gate parted, none of 68 with it (results/long-context.md, "The going-back gate's rare
/// failure"). The link delivers a read after the writes sent before it: once the word is back, the
/// sum is there.
/// KEYHOLE_JOIN_READ=0: no read, as before.
fn join_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KEYHOLE_JOIN_READ").is_none_or(|v| v != "0"))
}

/// What the CPU's part of a checking run in halves uses of the model (`CpuSplit::layer`),
/// borrowed beside the `SplitRun` that another thread encodes from.
pub(super) struct CpuSplit<'a> {
    pub(super) gpu: &'a Gpu,
    pub(super) store: &'a mut Store,
    pub(super) times: &'a mut Option<Times>,
    pub(super) stats: &'a mut Stats,
    pub(super) routed: &'a mut Vec<u32>,
    pub(super) read_rule: &'a mut Option<ReadRule>,
    pub(super) wants: &'a mut Vec<u32>,
    pub(super) many: &'a mut Vec<cpu::Many>,
    pub(super) sum: &'a mut Vec<f32>,
    pub(super) rows_waited: &'a mut f64,
    pub(super) trace: &'a mut Option<io::BufWriter<File>>,
    pub(super) events: &'a [[vk::Event; 2]],
    pub(super) split: &'a Split,
    pub(super) slot: &'a [u32],
    pub(super) row_reads: &'a RowReads, // the n-gram rows' (`Qwen4::ngram_reader`)
    pub(super) x_back: *const u8,
    pub(super) cpu_out: *mut u8,
    pub(super) start_out: *mut u8,
    pub(super) mask_out: *mut u8,
    pub(super) ngram: &'a Ngram, // how a token's n-gram rows are stored (`rows_take`)
    pub(super) hist: (usize, usize),
    pub(super) no_wait: bool,
    pub(super) wanted: usize,
    pub(super) pos: usize,
    pub(super) d: usize,
    pub(super) used: usize,
    pub(super) experts: usize,
    pub(super) layers: usize,
}

/// Never waiting, a rule on the past alone for which experts stood in for are read into RAM
/// behind the token, and with how many uses they enter it (store.rs `prefetch_counted`), set
/// by KEYHOLE_READ_RULE to one of lab/qdrive.py's rules of the same names. Without it each one
/// is read, and enters with the count it had; in that replay of recorded sessions, RAM lets 58%
/// of those reads go before any pick uses them.
///
/// - `credit1`: each is read, and enters with one use more.
/// - `c2count1rank2`: enters with two; read only if its count of uses, faded to now, is 1 or
///   more, or it is among the layer's 2 heaviest wanted, or it was stood in for and not read
///   within the last 64 written tokens.
/// - `c2count2rank5`: the same with a count of 2 and the 5 heaviest.
///
/// The count is of every use outside VRAM, as the replay counts it: with a rule set, a batch's
/// piece counts an expert's uses at the positions that picked it, whether RAM still holds it at
/// the piece's end or not, and no more (store.rs `quiet`, `count_unheld`; without a rule a piece
/// also counts one at its first position for each expert it computes, and none past its end
/// for those RAM let go). RAM's worth follows those counts too. It changes what RAM holds, so
/// the picks and the output. `c2count2rank5` is the default: on a long text, run so that it
/// repeats, it was no further from exact than reading every one (mean KL 1.46e-1 against 1.58e-1
/// over 747 positions, a difference inside the runs' spread) and read 33 to 41% fewer bytes from
/// the drive. `KEYHOLE_READ_RULE=off` reads every one, as before.
pub(super) struct ReadRule {
    pub(super) uses: f64, // the uses a read enters with
    /// Read only if: the count is at least .0, the wanted's rank (0 the heaviest) is below .1,
    /// or the expert was stood in for and not read at most .2 written tokens ago. None: always.
    pub(super) only: Option<(f64, usize, u32)>,
    pub(super) seen: Vec<u32>, // [expert]: the written token (from 1) at which it was last stood in for and not read; 0, never
    pub(super) written: u32,   // written tokens so far, never waiting
}

impl ReadRule {
    pub(super) const NAMES: [(&'static str, f64, Option<(f64, usize, u32)>); 3] = [("credit1", 1.0, None), ("c2count1rank2", 2.0, Some((1.0, 2, 64))), ("c2count2rank5", 2.0, Some((2.0, 5, 64)))];

    /// KEYHOLE_READ_RULE's rule for a model of `experts` experts in all: `c2count2rank5` unless
    /// it is set, None if it is `off`.
    pub(super) fn from_env(experts: usize) -> io::Result<Option<ReadRule>> {
        let name = std::env::var_os("KEYHOLE_READ_RULE").unwrap_or_else(|| "c2count2rank5".into());
        if name == "off" {
            eprintln!("never waiting, every expert stood in for is read behind the token (KEYHOLE_READ_RULE=off)");
            return Ok(None);
        }
        match Self::NAMES.iter().find(|(n, ..)| name == *n) {
            Some(&(n, uses, only)) => {
                eprintln!("never waiting, the reads behind the token by KEYHOLE_READ_RULE={n}");
                Ok(Some(ReadRule { uses, only, seen: vec![0; experts], written: 0 }))
            }
            None => Err(io::Error::other(format!("KEYHOLE_READ_RULE is {name:?}: one of off, {}", Self::NAMES.map(|(n, ..)| n).join(", ")))),
        }
    }

    /// Whether `id`, stood in for at the written token `now` as the router's `rank`-th wanted
    /// (0 the heaviest) with `count` uses, is read.
    pub(super) fn reads(&mut self, id: usize, rank: usize, count: f64, now: u32) -> bool {
        let Some((least, heaviest, within)) = self.only else { return true };
        let read = count >= least || rank < heaviest || (self.seen[id] > 0 && now - self.seen[id] <= within);
        if !read {
            self.seen[id] = now;
        }
        read
    }
}

/// What the CPU's part of a layer of a run in one piece uses of the model (`CpuPart::layer`),
/// borrowed apart from what a run's commands are made of (`Enc`), so that another thread can make
/// commands meanwhile (`step_inner`).
pub(super) struct CpuPart<'a> {
    pub(super) gpu: &'a Gpu,
    pub(super) late: &'a moves::Late,
    pub(super) store: &'a mut Store,
    pub(super) times: &'a mut Option<Times>,
    pub(super) stats: &'a mut Stats,
    pub(super) routed: &'a mut Vec<u32>,
    pub(super) inputs: &'a mut Vec<f32>,
    pub(super) read_rule: &'a mut Option<ReadRule>,
    pub(super) wants: &'a mut Vec<u32>,
    pub(super) many: &'a mut Vec<cpu::Many>,
    pub(super) sum: &'a mut Vec<f32>,
    pub(super) rows_waited: &'a mut f64,
    pub(super) trace: &'a mut Option<io::BufWriter<File>>,
    pub(super) marks: &'a mut Option<Vec<Mark>>,
    pub(super) seen: Option<(*const u8, usize)>, // `Qwen4::seen`, and its bytes a layer
    pub(super) sums_written: &'a mut [Vec<f32>; 2],
    pub(super) stale: &'a mut Vec<String>,
    pub(super) scores: &'a mut Option<crate::scores::Scores>,
    pub(super) events: &'a [[vk::Event; 2]],
    pub(super) slot: &'a [u32],
    pub(super) row_reads: &'a RowReads, // the n-gram rows' (`Qwen4::ngram_reader`)
    pub(super) ngram: &'a Ngram,        // how a token's n-gram rows are stored (`rows_take`)
    pub(super) warm_up: Option<&'a WarmUp>,
    pub(super) x_back: *const u8,
    pub(super) cpu_out: *mut u8,
    pub(super) bar: bool, // cpu_out is cpu_in, in VRAM the CPU writes (`Qwen4::cpu_bar`)
    pub(super) start_out: *mut u8,
    pub(super) mask_out: *mut u8,
    pub(super) hist: (usize, usize),
    pub(super) no_wait: bool,
    pub(super) record: bool,
    pub(super) wanted: usize,
    pub(super) pos: usize,
    pub(super) d: usize,
    pub(super) used: usize,
    pub(super) experts: usize,
    pub(super) layers: usize,
}

/// `CpuPart` of a model (`$m`, a `Qwen4` or `self`), each field borrowed on its own.
macro_rules! cpu_view {
    ($m:expr) => {
        CpuPart {
            gpu: &$m.gpu,
            late: &$m.late,
            store: &mut $m.store,
            times: &mut $m.times,
            stats: &mut $m.stats,
            routed: &mut $m.routed,
            inputs: &mut $m.inputs,
            read_rule: &mut $m.read_rule,
            wants: &mut $m.wants,
            many: &mut $m.many,
            sum: &mut $m.sum,
            rows_waited: &mut $m.rows_waited,
            trace: &mut $m.trace,
            marks: &mut $m.marks,
            seen: $m.seen.as_ref().map(|(buffer, at)| (*at, buffer.size() as usize / $m.layers)),
            sums_written: &mut $m.sums_written,
            stale: &mut $m.stale,
            scores: &mut $m.scores,
            events: &$m.events,
            slot: &$m.slot,
            row_reads: $m.ngram_reads.as_ref().unwrap_or(&$m.row_reads),
            ngram: &$m.ngram,
            warm_up: $m.warm_up.as_ref().filter(|_| $m.warm_now),
            x_back: $m.x_back,
            cpu_out: $m.cpu_bar.unwrap_or($m.cpu_out),
            bar: $m.cpu_bar.is_some(),
            start_out: $m.start_out,
            mask_out: $m.mask_out,
            hist: $m.hist,
            no_wait: $m.no_wait,
            record: $m.record,
            wanted: $m.wanted,
            pos: $m.pos,
            d: $m.d,
            used: $m.used,
            experts: $m.experts,
            layers: $m.layers,
        }
    };
}
pub(super) use cpu_view;

/// A read that fails where a test asks for it (keep.rs, `a_run_after_a_failed_one_computes_what_a_fresh_one_does`):
/// the CPU part of layer FAIL - 1 of the next run fails once, as a drive's error would, after the
/// layer's reads are asked for. 0: none. Only in the tests' build.
#[cfg(test)]
pub(super) static FAIL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The failure FAIL asks for, if it is layer `l`'s (`FAIL`).
#[cfg(test)]
fn failing(l: usize) -> io::Result<()> {
    use std::sync::atomic::Ordering::SeqCst;
    match FAIL.compare_exchange(l + 1, 0, SeqCst, SeqCst) {
        Ok(_) => Err(io::Error::other(format!("a read of layer {l} failed, as the test asks"))),
        Err(_) => Ok(()),
    }
}

impl Qwen4 {
    /// The CPU's part of layer `l` of a step or short run of `count` positions (`CpuPart::layer`).
    pub(super) fn cpu_part(&mut self, l: usize, count: usize, since: &mut Instant) -> io::Result<()> {
        cpu_view!(self).layer(l, count, since)
    }
}

impl CpuPart<'_> {
    /// The CPU's part of layer `l` of a step or short run of `count` positions: waits for their
    /// h′ and picks, computes the picked experts VRAM does not hold, each read from RAM once for
    /// all the positions that picked it (reading those RAM lacks from the SSD, and waiting for
    /// them), and hands each position's weighted sum, in the order of its picks, to the GPU.
    pub(super) fn layer(&mut self, l: usize, count: usize, since: &mut Instant) -> io::Result<()> {
        let [to_cpu, to_gpu] = self.events[l];
        let (d, used, experts, layers) = (self.d, self.used, self.experts, self.layers);
        let (t0, late_for_it) = (Instant::now(), self.times.is_some() && self.gpu.is_set(to_cpu));
        // While the GPU computes the layer up to its picks, what the last step's moves took out of
        // VRAM goes into its places in RAM (`back`), a piece at a time, so that the picks wait
        // for one piece at most.
        let mut copying = 0.0;
        while !self.gpu.is_set(to_cpu) {
            let c = Instant::now();
            if !self.store.copy_some(COPY_BLOCKS) {
                break;
            }
            copying += c.elapsed().as_secs_f64();
        }
        self.gpu.wait_for_gpu(to_cpu);
        if l > 0 {
            self.late.gap_over();
        }
        let t1 = Instant::now();
        // Safety: x_host holds a short run's rows of d floats, then its picks. The GPU wrote
        // them before it set to_cpu and writes them again only after to_gpu.
        let back = unsafe { std::slice::from_raw_parts(self.x_back, count * (d * 4 + 12 * used)) };
        let words: Vec<u32> = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let x: Vec<f32> = words[..count * d].iter().map(|&w| f32::from_bits(w)).collect();
        // The experts the CPU computes, in the order first picked, each with its positions; and
        // every (position, pick) of theirs: its expert's place among them, its place among that
        // expert's positions, its weight.
        let (mut jobs, mut pairs): (Vec<(u32, Vec<usize>)>, Vec<(usize, usize, usize, f32)>) = (vec![], vec![]);
        let mut in_vram = 0;
        for t in 0..count {
            let row = &words[count * d + t * 3 * used..][..3 * used]; // the picks, their weights, the experts the router wanted
            let picks = &row[..used];
            self.routed[(t * layers + l) * used..][..used].copy_from_slice(picks);
            if self.record {
                self.inputs[(t * layers + l) * d..][..d].copy_from_slice(&x[t * d..][..d]);
            }
            let present = picks.iter().filter(|&&e| e != NONE).count(); // never waiting, a pick may be left out
            for j in 0..present {
                let id = (l * experts + picks[j] as usize) as u32;
                if self.slot[id as usize] != NONE {
                    in_vram += 1;
                    continue;
                }
                let k = jobs.iter().position(|job| job.0 == id).unwrap_or(jobs.len());
                if k == jobs.len() {
                    jobs.push((id, vec![]));
                }
                pairs.push((t, k, jobs[k].1.len(), f32::from_bits(row[used + j])));
                jobs[k].1.push(t);
            }
        }
        // Submitted work waits for the CPU's events: on an error, set them all rather than hang the GPU.
        let release = |e: io::Error| {
            self.events.iter().for_each(|pair| self.gpu.set(pair[1]));
            e
        };
        let late = self.store.late;
        // The reads of the experts RAM lacks start at once. The CPU computes those that are there
        // while the others are on their way, then waits for those and computes them, last.
        let ids: Vec<u32> = jobs.iter().map(|job| job.0).collect();
        let read = pairs.iter().filter(|pair| !self.store.holds(ids[pair.1])).count(); // picks of experts the SSD is asked for
        let fetched = self.store.ask(&ids).map_err(&release)?;
        #[cfg(test)]
        failing(l).map_err(&release)?;
        // Never waiting, the experts the router wanted and did not get: each is read into RAM the
        // `wanted`-th time, behind the layer's own reads, and is held from then on. (After the
        // reads are asked for: a wanted expert the router made a pick of is held by now.)
        // With KEYHOLE_READ_RULE, its rule says which of those are read, and with how many uses.
        let mut admit = vec![];
        if let Some(rule) = self.read_rule.as_mut().filter(|_| l == 0) {
            self.store.quiet(false); // a run's calls count its uses (a piece that failed half way may have left it quiet)
            rule.written += self.no_wait as u32 * count as u32;
        }
        for (t, row) in words[count * d..].chunks(3 * used).enumerate().filter(|_| self.no_wait) {
            for (rank, &e) in row[2 * used..].iter().enumerate() {
                let id = l * experts + e as usize;
                self.stats.substitutes += !row[..used].contains(&e) as usize;
                if self.wanted > 0 && self.slot[id] == NONE && !self.store.holds(id as u32) {
                    self.wants[id] += 1;
                    if self.wants[id] as usize == self.wanted {
                        self.wants[id] = 0;
                        let store = &self.store;
                        // The run's positions are its last `count` written tokens.
                        if self.read_rule.as_mut().map_or(true, |r| r.reads(id, rank, store.uses(id as u32), r.written + 1 + t as u32 - count as u32)) {
                            admit.push(id as u32);
                        }
                    }
                }
            }
        }
        let mut place = vec![(0usize, 0usize); jobs.len()]; // where an expert's outputs are: which of the two groups, and from where in it
        let mut groups: [Vec<(u32, Vec<usize>)>; 2] = Default::default();
        for (k, job) in jobs.into_iter().enumerate() {
            let group = !self.store.arrived(job.0) as usize;
            place[k] = (group, groups[group].iter().map(|job| job.1.len()).sum());
            groups[group].push(job);
        }
        let rest: Vec<u32> = groups[1].iter().map(|job| job.0).collect();
        if self.many.len() < 2 {
            self.many.resize_with(2, Default::default);
        }
        // The cache warm-up's read of the next layer's weights (`WarmUp`) stops once the last call's
        // tasks are all taken: it stops some 5 us after the word, which is then about when the
        // CPU's sum is there, where the word written with the sum held the GPU's join that long.
        let (warm, last) = (self.warm_up, if groups[1].is_empty() { 0 } else { 1 });
        let stop = |group: usize| move || {
            if let Some(w) = warm.filter(|_| group == last) {
                w.done(l);
            }
        };
        let t2 = Instant::now();
        cpu::experts_many_then(&self.store, &groups[0], &x, &mut self.many[0], &stop(0));
        let t3 = Instant::now();
        self.store.wait(&rest).map_err(&release)?; // it starts no read: what the store gave stays valid
        let t4 = Instant::now();
        cpu::experts_many_then(&self.store, &groups[1], &x, &mut self.many[1], &stop(1));
        let t5 = Instant::now();
        // Each position's sum in the order of its picks, whichever group an expert was computed in.
        self.sum[..count * d].fill(0.0);
        for &(t, k, i, w) in &pairs {
            let (group, first) = place[k];
            let out = &self.many[group].out[(first + i) * d..][..d];
            for (sum, o) in self.sum[t * d..][..d].iter_mut().zip(out) {
                *sum += w * o;
            }
        }
        if let Some((at, stride)) = self.seen {
            // The layer before's sum as the GPU had it after its join, word by word: the sum the
            // CPU wrote, or the one it wrote a layer earlier (what the GPU's memory held before),
            // or neither. Safety: as for the marks below.
            if l == 0 {
                self.sums_written.iter_mut().for_each(|s| s.clear());
            } else {
                let got = unsafe { std::slice::from_raw_parts(at.add((l - 1) * stride) as *const u32, count * d) };
                let [written, before] = &self.sums_written;
                let wrong: Vec<usize> = (0..count * d).filter(|&i| got[i] != written[i].to_bits()).collect();
                if let (Some(&first), Some(&last)) = (wrong.first(), wrong.last()) {
                    let old = if before.is_empty() { "?".to_string() } else { wrong.iter().filter(|&&i| got[i] == before[i].to_bits()).count().to_string() };
                    let lines: std::collections::BTreeSet<usize> = wrong.iter().map(|&i| i / 16).collect();
                    self.stale.push(format!("position {} layer {}: {} of {} words not written ({old} of them the layer before's), words {first} to {last}, in {} lines of 64 bytes", self.pos, l - 1, wrong.len(), count * d, lines.len()));
                }
            }
            self.sums_written.swap(0, 1);
            self.sums_written[0].clear();
            self.sums_written[0].extend_from_slice(&self.sum[..count * d]);
        }
        if let Some(marks) = self.marks.as_mut() {
            // What the GPU handed over, read again now that the CPU has used it: the same, unless
            // the GPU wrote it after the CPU saw the event.
            let again: Vec<u32> = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            for t in 0..count {
                let cpu = pairs.iter().any(|pair| pair.0 == t);
                // The GPU's copy of the layer before's sum, made at that layer's join, which is done:
                // this layer's picks came after it. Safety: `seen` holds a short run's rows a layer.
                let seen = match self.seen.filter(|_| l > 0) {
                    Some((at, stride)) => fnv(unsafe { std::slice::from_raw_parts(at.add((l - 1) * stride + t * d * 4) as *const u32, d) }.iter().copied()),
                    None => 0,
                };
                let parts = |w: &[u32]| (if cpu { fnv(w[t * d..][..d].iter().copied()) } else { 0 }, fnv(w[count * d + t * 3 * used..][..3 * used].iter().copied()));
                let ((h, picks), now) = (parts(&words), parts(&again));
                marks.push(Mark { pos: self.pos + t, layer: l, h, picks, sum: fnv_f(&self.sum[t * d..][..d]), moved: now != (h, picks), seen });
            }
        }
        let t6 = Instant::now();
        // After the experts: what `get` gave stays valid until the store's next call.
        match &self.read_rule {
            Some(rule) => self.store.prefetch_counted(&admit, rule.uses),
            None => self.store.prefetch(&admit),
        }
        .map_err(&release)?;
        let t7 = Instant::now();
        if self.no_wait && l + 1 < self.layers {
            mask_to_host(self.slot, self.store, self.experts, self.mask_out, l + 1); // copied in by the GPU after the event below, before the next router
        }
        let t8 = Instant::now();
        // The run's n-gram rows, if the next layer is the one that reads them: asked for when the
        // run began (`rows_ask`) and read while this layer ran; waited for here.
        let mut waited = std::time::Duration::ZERO;
        if l + 1 == self.hist.0 {
            let ngram: Vec<f32> = self.row_reads.finish().map_err(&release)?.chunks_exact(self.ngram.row_bytes()).flat_map(|row| self.ngram.decode(row)).collect();
            assert_eq!(ngram.len(), count * d, "the n-gram rows are another run's");
            // Safety: start_host's second half holds a short run's n-gram rows; the GPU copies
            // it only after the event set below, and the next run writes it after this one.
            unsafe { std::ptr::copy_nonoverlapping(bytes(&ngram).as_ptr(), self.start_out.add(count * d * 4), count * d * 4) };
            waited = t8.elapsed();
            *self.rows_waited = waited.as_secs_f64();
        }
        let rows_done = Instant::now();
        // Safety: cpu_host is a short run's rows of d floats, mapped for the program's life. The
        // GPU copies it only after the event set below, and the CPU writes it again only after
        // the GPU has set an event behind that copy. Or it is cpu_in itself, in VRAM the CPU writes
        // (`Qwen4::cpu_bar`), which the next layer's first kernel reads only after the event set
        // below, and the CPU writes again only once the GPU has set the next layer's to_cpu, behind
        // that kernel.
        unsafe { std::ptr::copy_nonoverlapping(bytes(&self.sum).as_ptr(), self.cpu_out, count * d * 4) };
        if self.bar && join_read() {
            // Safety: the last word just written, in VRAM mapped for the program's life.
            unsafe { crate::gpu::landed(self.cpu_out.add(count * d * 4 - 4)) };
        }
        if let Some(w) = self.warm_up {
            w.done(l); // the warm-up's read of this layer's wait stops
        }
        self.gpu.set(to_gpu);
        if l + 1 < layers {
            self.late.gap(l == 0); // the pool has nothing to do until the next layer's picks
        }
        if let Some(scores) = self.scores.as_mut() {
            scores.layer(l, &x, &words[count * d..], count)?; // after the hand-off: it changes no number
        }
        let t9 = Instant::now();
        if self.trace.is_some() {
            // The picks with their weights last: two runs that part at a pick part at a tie if the
            // rest of the layer's picks and weights are the same to the digits shown.
            let (xh, n) = (fnv(words.iter().copied()), ids.len());
            let chosen: Vec<String> = words[count * d..].chunks(3 * used).flat_map(|row| row[..used].iter().zip(&row[used..]).map(|(e, w)| format!("{e}:{:.6}", f32::from_bits(*w)))).collect();
            let line = format!("S {} {l} x {xh:016x} sum {:016x} cpu {n} read {fetched} picks {}", self.pos, fnv_f(&self.sum[..count * d]), chosen.join(","));
            if let Some(trace) = self.trace.as_mut() {
                let _ = writeln!(trace, "{line}");
            }
        }
        if let Some(t) = &mut self.times {
            let parts = [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4.elapsed() - waited]; // the wait for the n-gram rows is `around`'s
            t.cpu[1..].iter_mut().zip(parts).for_each(|(sum, part)| *sum += part.as_secs_f64());
            // The last of those in its parts.
            let last = [t5 - t4, t6 - t5, t7 - t6, t8 - t7, t9 - rows_done];
            t.last.iter_mut().zip(last).for_each(|(sum, part)| *sum += part.as_secs_f64());
            t.late += late_for_it as usize;
            t.copying += copying;
            t.passes.push((in_vram as f64, 0.0)); // the seconds once the GPU's clock is read
            if !groups[0].is_empty() {
                t.calls.push((groups[0].len() as f64, (t3 - t2).as_secs_f64()));
            }
            let (arrive, seen, set) = (t.at(t0), t.at(t1), t.at(t9));
            let experts = ((t3 - t2) + (t5 - t4)).as_secs_f64();
            t.hand.push(Hand { count, ram: ids.len(), pairs: pairs.len(), late: late_for_it, arrive, seen, set, experts, gpu: [0.0; 4] });
        }
        let s = &mut self.stats;
        s.gpu += (t1 - *since).as_secs_f64();
        s.ssd += ((t2 - t1) + (t4 - t3) + waited).as_secs_f64();
        s.cpu_experts += ((t3 - t2) + t4.elapsed() - waited).as_secs_f64();
        s.from_vram += in_vram;
        s.from_ssd += read;
        s.from_ram += pairs.len() - read;
        s.late += self.store.late - late;
        *since = Instant::now();
        Ok(())
    }
}

impl CpuSplit<'_> {
    /// The CPU's part of layer `l` of a checking run of `count` positions in two halves (`Split`,
    /// `SplitRun::encode_split`): A's, its first `h` positions, then B's, each as `cpu_part` does
    /// a run's, and each half's sums handed to the GPU as soon as they are there. The store is
    /// asked as for the run in one piece: for A's experts, then for all of the layer's in the
    /// order the run in one piece asks for them (A's held by then), so that they count as used
    /// together. The wanted are counted and admitted, and the next layer's mask made, once B's
    /// picks are known too, from every position's, as `cpu_part` does. Every position's sum is its
    /// own, in the order of its picks.
    pub(super) fn layer(&mut self, l: usize, h: usize, count: usize, since: &mut Instant) -> io::Result<()> {
        let (d, used, experts, layers) = (self.d, self.used, self.experts, self.layers);
        let stride = d * 4 + 12 * used; // a position's bytes in x_host: its h′, then its picks
        let events = [self.events[l], self.split.events[l]];
        // Submitted work waits for the CPU's events: on an error, set them all rather than hang the GPU.
        let (gpu, all) = (self.gpu, self.events.iter().chain(&self.split.events));
        let release = |e: io::Error| {
            all.clone().for_each(|pair| gpu.set(pair[1]));
            e
        };
        let late = self.store.late;
        // The layer's experts the CPU computes, in the order first picked over the run; whether A
        // asked for all of them; every position's picks; the halves' h′, for the trace.
        let (mut ids, mut asked, mut all_picks, mut rows) = (Vec::<u32>::new(), false, Vec::<u32>::with_capacity(count * 3 * used), Vec::<u32>::new());
        let (mut in_vram, mut read, mut fetched, mut computed) = (0, 0, 0, 0);
        for (half, (from, to)) in [(0, h), (h, count)].into_iter().enumerate() {
            let (n, [to_cpu, to_gpu]) = (to - from, events[half]);
            let (t0, late_for_it) = (Instant::now(), half == 0 && self.times.is_some() && self.gpu.is_set(to_cpu));
            let mut copying = 0.0;
            while !self.gpu.is_set(to_cpu) {
                let c = Instant::now();
                if !self.store.copy_some(COPY_BLOCKS) {
                    break;
                }
                copying += c.elapsed().as_secs_f64();
            }
            self.gpu.wait_for_gpu(to_cpu);
            let t1 = Instant::now();
            // Safety: x_host holds a short run's rows and picks; this half's are at its place there
            // (`encode_split`), written by the GPU before it set to_cpu and again only after to_gpu.
            let back = unsafe { std::slice::from_raw_parts(self.x_back.add(from * stride), n * stride) };
            let words: Vec<u32> = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let x: Vec<f32> = words[..n * d].iter().map(|&w| f32::from_bits(w)).collect();
            let (mut jobs, mut pairs): (Vec<(u32, Vec<usize>)>, Vec<(usize, usize, usize, f32)>) = (vec![], vec![]);
            for t in 0..n {
                let row = &words[n * d + t * 3 * used..][..3 * used];
                let picks = &row[..used];
                self.routed[((from + t) * layers + l) * used..][..used].copy_from_slice(picks);
                let present = picks.iter().filter(|&&e| e != NONE).count();
                for j in 0..present {
                    let id = (l * experts + picks[j] as usize) as u32;
                    if self.slot[id as usize] != NONE {
                        in_vram += 1;
                        continue;
                    }
                    let k = jobs.iter().position(|job| job.0 == id).unwrap_or(jobs.len());
                    if k == jobs.len() {
                        jobs.push((id, vec![]));
                    }
                    pairs.push((t, k, jobs[k].1.len(), f32::from_bits(row[used + j])));
                    jobs[k].1.push(t);
                }
            }
            (rows.extend_from_slice(&words[..n * d]), all_picks.extend_from_slice(&words[n * d..]));
            // The store is asked as the run in one piece asks it, which counts the layer's
            // experts used and only then reads those RAM lacks, each into the slot of the expert
            // unused the longest. Where RAM holds all of A's, A asks for those (a use, no read),
            // and B for the layer's, A's first. Where it lacks one of A's, a read now could take
            // the slot of an expert B picked: A asks for the layer's once B's picks are there.
            let own: Vec<u32> = jobs.iter().map(|job| job.0).collect();
            let in_ram = |store: &Store, id: u32| store.holds(id);
            match (half, asked) {
                (0, _) => {
                    read += pairs.iter().filter(|pair| !in_ram(self.store, own[pair.1])).count();
                    ids = own.clone();
                    if own.iter().any(|&id| !in_ram(self.store, id)) {
                        self.gpu.wait_for_gpu(events[1][0]);
                        // Safety: as above, B's place in x_host, which the GPU wrote before it set B's to_cpu.
                        let back = unsafe { std::slice::from_raw_parts(self.x_back.add(h * stride + (count - h) * d * 4), (count - h) * 12 * used) };
                        let b_picks: Vec<u32> = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
                        for row in b_picks.chunks(3 * used) {
                            for &e in row[..used].iter().take_while(|&&e| e != NONE) {
                                let id = (l * experts + e as usize) as u32;
                                if self.slot[id as usize] == NONE {
                                    read += !in_ram(self.store, id) as usize;
                                    if !ids.contains(&id) {
                                        ids.push(id);
                                    }
                                }
                            }
                        }
                        asked = true;
                    }
                    fetched += self.store.ask(&ids).map_err(&release)?;
                }
                (_, true) => {} // asked for in A's part, B's reads counted there
                (_, false) => {
                    read += pairs.iter().filter(|pair| !in_ram(self.store, own[pair.1])).count();
                    for &id in &own {
                        if !ids.contains(&id) {
                            ids.push(id);
                        }
                    }
                    fetched += self.store.ask(&ids).map_err(&release)?;
                }
            }
            // Never waiting, the wanted not held, of every position, once all are asked for.
            let mut admit = vec![];
            if half == 1 {
                if let Some(rule) = self.read_rule.as_mut().filter(|_| l == 0) {
                    self.store.quiet(false); // a run's calls count its uses (a piece that failed half way may have left it quiet)
                    rule.written += self.no_wait as u32 * count as u32;
                }
                for (t, row) in all_picks.chunks(3 * used).enumerate().filter(|_| self.no_wait) {
                    for (rank, &e) in row[2 * used..].iter().enumerate() {
                        let id = l * experts + e as usize;
                        self.stats.substitutes += !row[..used].contains(&e) as usize;
                        if self.wanted > 0 && self.slot[id] == NONE && !self.store.holds(id as u32) {
                            self.wants[id] += 1;
                            if self.wants[id] as usize == self.wanted {
                                self.wants[id] = 0;
                                let store = &self.store;
                                // The run's positions are its last `count` written tokens.
                                if self.read_rule.as_mut().map_or(true, |r| r.reads(id, rank, store.uses(id as u32), r.written + 1 + t as u32 - count as u32)) {
                                    admit.push(id as u32);
                                }
                            }
                        }
                    }
                }
            }
            let mut place = vec![(0usize, 0usize); jobs.len()]; // where an expert's outputs are: which of the two groups, and from where in it
            let mut groups: [Vec<(u32, Vec<usize>)>; 2] = Default::default();
            for (k, job) in jobs.into_iter().enumerate() {
                let group = !self.store.arrived(job.0) as usize;
                place[k] = (group, groups[group].iter().map(|job| job.1.len()).sum());
                groups[group].push(job);
            }
            let rest: Vec<u32> = groups[1].iter().map(|job| job.0).collect();
            if self.many.len() < 2 {
                self.many.resize_with(2, Default::default);
            }
            let t2 = Instant::now();
            cpu::experts_many(&self.store, &groups[0], &x, &mut self.many[0]);
            let t3 = Instant::now();
            self.store.wait(&rest).map_err(&release)?; // it starts no read: what the store gave stays valid
            let t4 = Instant::now();
            cpu::experts_many(&self.store, &groups[1], &x, &mut self.many[1]);
            let t5 = Instant::now();
            // Each position's sum in the order of its picks, whichever group an expert was computed in.
            let sum = &mut self.sum[from * d..to * d];
            sum.fill(0.0);
            for &(t, k, i, w) in &pairs {
                let (group, first) = place[k];
                let out = &self.many[group].out[(first + i) * d..][..d];
                for (sum, o) in sum[t * d..][..d].iter_mut().zip(out) {
                    *sum += w * o;
                }
            }
            let t6 = Instant::now();
            if half == 1 {
                match &self.read_rule {
                    Some(rule) => self.store.prefetch_counted(&admit, rule.uses),
                    None => self.store.prefetch(&admit),
                }
                .map_err(&release)?;
            }
            let t7 = Instant::now();
            if half == 1 && self.no_wait && l + 1 < layers {
                // Copied in by the GPU after B's event below, before the next layer's routers.
                mask_to_host(self.slot, self.store, experts, self.mask_out, l + 1);
            }
            let t8 = Instant::now();
            // The run's n-gram rows, if the next layer is the one that reads them: A's join copies them.
            let mut waited = std::time::Duration::ZERO;
            if half == 0 && l + 1 == self.hist.0 {
                let ngram: Vec<f32> = self.row_reads.finish().map_err(&release)?.chunks_exact(self.ngram.row_bytes()).flat_map(|row| self.ngram.decode(row)).collect();
                assert_eq!(ngram.len(), count * d, "the n-gram rows are another run's");
                // Safety: as in `cpu_part`: start_host's second half, copied by the GPU only after the event below.
                unsafe { std::ptr::copy_nonoverlapping(bytes(&ngram).as_ptr(), self.start_out.add(count * d * 4), count * d * 4) };
                waited = t8.elapsed();
                *self.rows_waited = waited.as_secs_f64();
            }
            let rows_done = Instant::now();
            // Safety: cpu_host holds a short run's rows of d floats. The GPU copies this half's only
            // after the event set below, and the CPU writes them again only once the GPU has handed
            // over this half's picks of the next layer, which come after that copy.
            unsafe { std::ptr::copy_nonoverlapping(bytes(&self.sum[from * d..to * d]).as_ptr(), self.cpu_out.add(from * d * 4), n * d * 4) };
            self.gpu.set(to_gpu);
            let t9 = Instant::now();
            if let Some(t) = self.times.as_mut() {
                (t.halves[7 + 2 * half], t.halves[8 + 2 * half]) = (t.halves[7 + 2 * half] + (t1 - t0).as_secs_f64(), t.halves[8 + 2 * half] + (t9 - t1).as_secs_f64());
                let parts = [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4.elapsed() - waited]; // the wait for the n-gram rows is `around`'s
                t.cpu[1..].iter_mut().zip(parts).for_each(|(sum, part)| *sum += part.as_secs_f64());
                let last = [t5 - t4, t6 - t5, t7 - t6, t8 - t7, t9 - rows_done];
                t.last.iter_mut().zip(last).for_each(|(sum, part)| *sum += part.as_secs_f64());
                t.late += late_for_it as usize;
                t.copying += copying;
                if !groups[0].is_empty() {
                    t.calls.push((groups[0].len() as f64, (t3 - t2).as_secs_f64()));
                }
            }
            let s = &mut self.stats;
            s.gpu += (t1 - *since).as_secs_f64();
            s.ssd += ((t2 - t1) + (t4 - t3) + waited).as_secs_f64();
            s.cpu_experts += ((t3 - t2) + t4.elapsed() - waited).as_secs_f64();
            computed += pairs.len();
            *since = Instant::now();
        }
        if let Some(trace) = self.trace.as_mut() {
            // `cpu_part`'s line, of the words of the run in one piece: every position's h′, then every position's picks.
            let (xh, n) = (fnv(rows.iter().chain(&all_picks).copied()), ids.len());
            let chosen: Vec<String> = all_picks.chunks(3 * used).flat_map(|row| row[..used].iter().zip(&row[used..]).map(|(e, w)| format!("{e}:{:.6}", f32::from_bits(*w)))).collect();
            let _ = writeln!(trace, "S {} {l} x {xh:016x} sum {:016x} cpu {n} read {fetched} picks {}", self.pos, fnv_f(&self.sum[..count * d]), chosen.join(","));
        }
        if let Some(t) = self.times.as_mut() {
            t.passes.push((in_vram as f64, 0.0)); // the seconds once the GPU's clock is read
        }
        let s = &mut self.stats;
        s.from_vram += in_vram;
        s.from_ssd += read;
        s.from_ram += computed - read;
        s.late += self.store.late - late;
        Ok(())
    }
}
