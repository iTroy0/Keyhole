//! A conversation's context parked in RAM and taken back (`park`, `unpark`): for a server whose
//! clients interleave two conversations, which would else read each other's whole prompt again
//! at every switch. A real Claude Code session on the 35B had two conversations taking turns that
//! differed at token 11, before the system text's checkpoint (`Stay::Start`): 14 reads from zero,
//! 433 s of its 585 s of prompt reading (results/long-context.md).
//!
//! What a context is, beside the tokens the caller holds: every attention layer's keys and values
//! of positions 0..pos (from byte 0 of the shared buffers, `key_bytes` a position), the indexer's
//! pooled keys of their blocks, the drafting head's own cache likewise, and what a checkpoint
//! carries at `pos` (`carried`: the recurrent layers' state, the n-gram history, the block's raw
//! keys, the head's residual). Parking copies those bytes into RAM; taking it back copies the
//! very same bytes into the same places, so the positions after it compute what they would have
//! computed had the conversation never left: exact, a stronger guarantee than reading the prompt
//! again, which is exact only where it is read in the same pieces. Parking leaves the context as it
//! is: the caller goes back to what the next prompt shares with it (`rewind`), as without parking.
//! The checkpoints past that place go with the parked context, so that it can still go back a little
//! within itself when it is taken back (a reply's held-back newline), and those up to it stay.
//!
//! The parked bytes are in the process's own pageable memory (`Vec<u8>`), not in memory the GPU sees:
//! pinned buffers count against Windows' budget of RAM shared with the GPU (about half of it), which the
//! store and the scratch already take, and a served session of 3.7 GB parked that way failed its next
//! submission ("Not enough memory left", results/long-context.md). They go through one staging buffer of STAGE
//! bytes each way, whose two halves take turns: the GPU copies through one while the CPU copies the other.
//!
//! Not parked: the never-waiting mode's (its `restart` puts VRAM back to the switch); `park_refused` says so. A
//! context with pictures parks as any: their rows are in its keys and values, and beside them it keeps where each stands,
//! by which the rotary table's rows that its next runs read are written again (picture.rs `turn_ends`), since the runs
//! of another conversation write the table by its own pictures.
//!
//! With KEYHOLE_KVRAM a context that has not passed the cache's rows has every position's keys and values
//! at its own row of the shared buffers, as without the switch (kvram.rs), so it is parked and taken back
//! as one without it, and one that goes past them later puts the cache in use as any does
//! (`KvRam::spill`). A context past them holds its blocks in the cache's slots, which are the shared
//! buffers' rows up to the cache's, and in its pools in RAM: it parks those rows, every buffer of the cache's
//! that says where each block is and which slot goes next (`KvRam::parts`), and of the pools the slots below
//! the highest any block of it is in (`pool_used`). Taken back, the same bytes go to the same places and the
//! cache is in use again (`KvRam::taken_back_past`): the blocks are where they were, and so are the bits.
//! Taking back first puts the engine where its context starts again (`reset`, which takes the cache out of use).

use super::keep::Checkpoint;
use super::saved::windows;
use crate::model::Need;
use super::*;

/// A checkpoint of a parked context: its place, n-gram tokens, number and its state's bytes.
struct Held {
    pos: usize,
    before: [Option<u32>; 2],
    serial: u64,
    bytes: u64,
}

/// A context parked in RAM (`Qwen4::park`).
pub struct Parked {
    /// Its positions: the next token was at this one.
    pub pos: usize,
    before: [Option<u32>; 2],
    /// Every part's bytes end to end in the order `parts` gives them: what `carried` holds at `pos`, the
    /// buffers filed by position up to `pos`, with KEYHOLE_KVRAM's cache in use its parts, then each
    /// checkpoint's state.
    bytes_held: Vec<u8>,
    /// With KEYHOLE_KVRAM's cache in use when it was parked: the pools' slots it took of them (`KvRam::parts`).
    past: Option<usize>,
    checkpoints: Vec<Held>, // each checkpoint kept
    pictures: Vec<[usize; 3]>, // where its pictures stand (`Qwen4::places_upto`)
    pinned: [Option<usize>; keep::STAYS],
    /// The RAM it takes.
    pub bytes: u64,
}

impl Parked {
    /// The places before its end that it goes on from, taken back. Parked for a prompt that kept a part of it, it left the
    /// checkpoints of that part with the context (`Qwen4::park`): a prompt that shares no more than that part is read whole
    /// with it, however many tokens they share.
    pub(super) fn places(&self) -> Vec<usize> {
        self.checkpoints.iter().map(|c| c.pos).collect()
    }
}

/// The staging buffer's bytes through which parked bytes go, each way.
pub(super) const STAGE: u64 = 64 << 20;

/// A park and a take back use it as two halves, so that the GPU and the CPU copy at once (`read_out`, `write_in`): no more
/// memory than one copy of all of it at a time, which the other waited for.
const HALF: u64 = STAGE / 2;

/// Where window `i`'s half begins.
fn half(i: usize) -> u64 {
    i as u64 % 2 * HALF
}

/// Why no context can be parked or taken back, or None: the never-waiting mode (`no_wait`: its `restart` puts VRAM
/// back to the switch).
pub(super) fn refused(no_wait: bool) -> Option<&'static str> {
    no_wait.then_some("the never-waiting mode")
}

/// Copies `n` bytes, off Windows on the CPU pool's threads: on a Ryzen 9 5950X under Linux a park copied on one thread,
/// into memory whose every 4 KB page it touched first, at 1.7 GB/s, and took 0.41 s for 0.13 on the pool. On Windows one
/// thread copies: on the reference PC the pool took a third off the switches and the reads right after them lost as much
/// again (results/long-context.md).
///
/// # Safety
/// As `std::ptr::copy_nonoverlapping`: `n` bytes to read at `from` and to write at `to`, apart.
unsafe fn copy(from: *const u8, to: *mut u8, n: usize) {
    if cfg!(windows) {
        unsafe { std::ptr::copy_nonoverlapping(from, to, n) };
        return crate::gpu::wrote_host();
    }
    const PIECE: usize = 2 << 20;
    let (from, to) = (from as usize, to as usize);
    crate::cpu::run(n.div_ceil(PIECE), &|i| {
        let at = i * PIECE;
        // Safety: the caller's, each task its own piece.
        unsafe { std::ptr::copy_nonoverlapping((from + at) as *const u8, (to + at) as *mut u8, PIECE.min(n - at)) };
        crate::gpu::wrote_host(); // where `to` is the staging buffer, which the GPU copies from next
    });
}

/// Asks for pages of 2 MB for the room of `v`, where the system has them (a hint: refused, nothing changes).
fn huge(v: &mut Vec<u8>) {
    #[cfg(target_os = "linux")]
    {
        const PAGE: usize = 2 << 20;
        let (from, to) = ((v.as_ptr() as usize).next_multiple_of(PAGE), (v.as_ptr() as usize + v.capacity()) / PAGE * PAGE);
        if from < to {
            // Safety: whole pages inside the vector's own room.
            unsafe { libc::madvise(from as *mut libc::c_void, to - from, libc::MADV_HUGEPAGE) };
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = v;
}

impl Qwen4 {
    /// Why the context cannot be parked or taken back now, or None (`refused`). `park` and `unpark`
    /// check it themselves: neither changes anything where it says why.
    pub fn park_refused(&self) -> Option<&'static str> {
        refused(self.no_wait)
    }

    /// With KEYHOLE_KVRAM's cache in use, the pools' slots a park of the context takes of them: one past the
    /// highest slot any block of it is in by the tables (read back: `park_need` alone asks, once a park), each pool's
    /// slots being given from the lowest; None where the cache is not in use.
    fn pool_used(&self) -> Option<usize> {
        let kv = self.kvram.as_ref().filter(|kv| kv.past)?;
        let mut words = Vec::new();
        self.read_out(&kv.tables().into_iter().map(|t| (t, 0, t.size())).collect::<Vec<_>>(), &mut words);
        let slot = |w: &[u8]| u32::from_le_bytes(w.try_into().expect("a word"));
        Some(words.chunks_exact(4).map(slot).filter(|&e| e != NONE && e & kvram::POOL != 0).map(|e| (e & !kvram::POOL) as usize + 1).max().unwrap_or(0))
    }

    /// The parts of KEYHOLE_KVRAM's cache a context past its rows parks, by `pool_used`.
    fn cache_parts(&self, past: Option<usize>) -> Vec<(&Buffer, u64, u64)> {
        match (&self.kvram, past) {
            (Some(kv), Some(used)) => kv.parts(used),
            _ => vec![],
        }
    }

    /// The buffers filed by position that a context of `pos` positions has written, each with the
    /// bytes from 0 that are its: the attention layers' keys and values, their pooled keys (a row
    /// of 128 a block of four, the last block's too where it is not whole), and the head's cache
    /// likewise, its raw keys where it files them whole (`keep::head_ring`).
    fn filed_upto(&self, pos: usize) -> Vec<(&Buffer, u64)> {
        let (keys, blocks) = (pos as u64 * self.key_bytes as u64, pos.div_ceil(4) as u64 * RAW_KEY);
        // With KEYHOLE_KVRAM's cache in use the shared buffers hold the cache's slots up to its rows, and no more.
        let rows = self.kvram.as_ref().filter(|kv| kv.past).map_or(keys, |kv| kv.cap() as u64 * self.key_bytes as u64);
        let mut filed: Vec<(&Buffer, u64)> = self.filed.iter().map(|b| (b, rows)).chain(self.pooled.iter().map(|b| (b, blocks))).collect();
        if let Some(head) = &self.head {
            filed.extend([(&head.state[0], keys), (&head.state[1], keys), (&head.state[3], blocks)]);
            if head.state[2].size() != self.raw_ring as u64 * RAW_KEY {
                filed.push((&head.state[2], (pos.next_multiple_of(4) as u64 * RAW_KEY).min(head.state[2].size())));
            }
        }
        filed.retain(|&(_, bytes)| bytes > 0);
        filed
    }

    /// What a park of the context now would take, with its checkpoints past `shared`: for `park`, before anything else is run.
    pub fn park_need(&self, shared: usize) -> Need {
        let state: u64 = self.carried(0).map(|(_, one, _, _)| one).sum();
        let filed: u64 = self.filed_upto(self.pos).iter().map(|&(_, b)| b).sum();
        let pool = self.pool_used();
        let cache: u64 = self.cache_parts(pool).iter().map(|&(_, _, b)| b).sum();
        Need { bytes: state + filed + cache + self.checkpoints.iter().filter(|c| c.pos > shared).map(|c| c.size()).sum::<u64>(), pool }
    }

    /// The memory of a checkpoint of `bytes`: the spare's of that size, or new.
    pub(super) fn state_room(&mut self, bytes: u64) -> Buffer {
        match self.spare.iter().position(|s| s.size() == bytes) {
            Some(i) => self.spare.swap_remove(i),
            None => self.gpu.host(bytes, false).0,
        }
    }

    /// The staging buffer of STAGE bytes for copies out (`read`, memory the CPU caches) or in, made the first time
    /// and kept: `Gpu::host`'s memory is never freed.
    pub(super) fn stage(&self, read: bool) -> (&Buffer, *mut u8) {
        let (buffer, at) = self.stages[read as usize].get_or_init(|| {
            let (buffer, at) = self.gpu.host(STAGE, read);
            (buffer, at as usize)
        });
        (buffer, *at as *mut u8)
    }

    /// Copies `parts` (a buffer, the offset in it, the bytes) out of GPU-visible memory into `out`, in their
    /// order, through the two halves of the staging buffer: the GPU fills one while the CPU empties the other.
    pub(super) fn read_out(&self, parts: &[(&Buffer, u64, u64)], out: &mut Vec<u8>) {
        let (stage, at) = self.stage(true);
        let windows = windows(parts, HALF);
        out.reserve(windows.iter().map(|w| w.1 .1 as usize).sum());
        let sent = |i: usize| {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            windows[i].0.iter().for_each(|&(buffer, from, into, n)| enc.copy_buffer_to_buffer(buffer, from, stage, half(i) + into, n));
            self.gpu.copies_seen(&mut enc);
            self.gpu.submit([enc.finish()])
        };
        let mut on_the_way = std::collections::VecDeque::new();
        for i in 0..windows.len() {
            // This window's copy and the next one's, whose half the CPU has emptied.
            while on_the_way.len() < 2 && i + on_the_way.len() < windows.len() {
                on_the_way.push_back(sent(i + on_the_way.len()));
            }
            self.copied_to(on_the_way.pop_front().expect("this window's copy"));
            let (len, n) = (out.len(), windows[i].1 .1 as usize);
            // Safety: `n` bytes of a half that the GPU has written (waited for), and writes again only once the window after the
            // next is sent, below them in this loop; into the room reserved.
            unsafe {
                copy(at.add(half(i) as usize), out.as_mut_ptr().add(len), n);
                out.set_len(len + n);
            }
        }
    }

    /// The reverse of `read_out`: `parts` filled from `bytes` in their order, the CPU filling one half while the GPU copies
    /// out of the other.
    fn write_in(&self, parts: &[(&Buffer, u64, u64)], bytes: &[u8]) {
        assert!(parts.iter().map(|p| p.2).sum::<u64>() == bytes.len() as u64, "a parked context of another size");
        let (stage, at) = self.stage(false);
        let mut on_the_way = std::collections::VecDeque::new();
        for (i, (window, (place, n))) in windows(parts, HALF).into_iter().enumerate() {
            if on_the_way.len() == 2 {
                self.copied_to(on_the_way.pop_front().expect("two on their way")); // the copy out of this window's half
            }
            let from = &bytes[place as usize..(place + n) as usize];
            // Safety: a half of the staging buffer that no copy on its way reads.
            unsafe { copy(from.as_ptr(), at.add(half(i) as usize), from.len()) };
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            window.iter().for_each(|&(buffer, to, from, n)| enc.copy_buffer_to_buffer(stage, half(i) + from, buffer, to, n));
            on_the_way.push_back(self.gpu.submit([enc.finish()]));
        }
        self.gpu.wait();
    }

    /// Waits until the GPU is done with that submission, whatever was sent after it.
    fn copied_to(&self, sent: wgpu::SubmissionIndex) {
        self.gpu.device.poll(wgpu::Maintain::WaitForSubmissionIndex(sent));
    }

    /// Copies the context into RAM and gives it, with its checkpoints past `shared` (the positions
    /// the next prompt keeps, which stay the context's own; the memory of those that leave goes back
    /// to the engine's spare); the context is otherwise as it was. None, and nothing changed, where
    /// `park_refused` says why, or where the RAM for it is not there (`Vec::try_reserve`). Waits for
    /// the GPU: what was submitted before is in the copy. `need`: `park_need`'s of the same context and `shared`.
    pub fn park(&mut self, shared: usize, need: Need) -> Option<Parked> {
        if self.park_refused().is_some() {
            return None;
        }
        let pos = self.pos;
        let mut held = Vec::new();
        held.try_reserve_exact(need.bytes as usize).ok()?;
        huge(&mut held);
        self.gpu.wait();
        let past = need.pool;
        let after = self.checkpoints.iter().position(|c| c.pos > shared).unwrap_or(self.checkpoints.len());
        let leaving: Vec<Checkpoint> = self.checkpoints.split_off(after);
        {
            let mut parts: Vec<(&Buffer, u64, u64)> = self.carried(pos).map(|(buffer, one, from, _)| (buffer, from, one)).collect();
            parts.extend(self.filed_upto(pos).into_iter().map(|(buffer, bytes)| (buffer, 0, bytes)));
            parts.extend(self.cache_parts(past));
            parts.extend(leaving.iter().map(|c| (&c.state, 0, c.size())));
            self.read_out(&parts, &mut held);
        }
        let checkpoints: Vec<Held> = leaving.iter().map(|c| Held { pos: c.pos, before: c.before, serial: c.serial, bytes: c.size() }).collect();
        self.spare.extend(leaving.into_iter().map(|c| c.state));
        let pinned = self.pinned.map(|stay| stay.filter(|&p| checkpoints.iter().any(|c| c.pos == p)));
        self.pinned = self.pinned.map(|stay| stay.filter(|&p| p <= shared));
        let bytes = held.len() as u64;
        debug_assert!(bytes == need.bytes, "a park of {bytes} bytes, reckoned as {}: of another context", need.bytes);
        Some(Parked { pos, before: self.before, bytes_held: held, past, checkpoints, pictures: self.places_upto(pos), pinned, bytes })
    }

    /// Takes back a parked context, whatever the engine holds now (it is forgotten, as by
    /// `reset`): its keys' room is made in VRAM (`make_room`), its bytes go back where they were,
    /// and the sequence goes on from `parked.pos` with the checkpoints it had. `tokens`: the
    /// context's tokens, for the drafts copied from it (lookup.rs). Err where `park_refused`
    /// says why, the context then as it was; or where its room cannot be made, the engine then at position 0 with no context.
    pub fn unpark(&mut self, parked: Parked, tokens: &[u32]) -> io::Result<()> {
        if let Some(why) = self.park_refused() {
            return Err(io::Error::other(format!("a parked context cannot be taken back: {why}")));
        }
        assert!(tokens.len() == parked.pos, "the parked context's tokens");
        // What written tokens used (`written`, which ranks a piece's trades) is the engine's, not the
        // conversation's: `reset` would put it back to the warm-up's, and the replies after a switch
        // then wrote 50 to 81 tok/s where they wrote 96 to 158 without parking (results/long-context.md).
        let written = self.written.clone();
        self.reset();
        self.written.copy_from_slice(&written);
        // Room for its positions, as a run to there makes it; from position 0 that would first
        // bring back the experts a longer context had sent away (`come_back`), so not from 0.
        self.pos = parked.pos;
        // Past KEYHOLE_KVRAM's rows the cache is in use again before the room is made, which then stops at the
        // rows and puts nothing in its buffers: their parked bytes give each of them.
        if let (Some(kv), Some(_)) = (self.kvram.as_mut(), parked.past) {
            kv.taken_back_past();
        }
        if let Err(e) = self.make_room(parked.pos) {
            self.reset(); // not at `parked.pos`, whose keys and state are not there
            return Err(e);
        }
        let states: Vec<Buffer> = parked.checkpoints.iter().map(|c| self.state_room(c.bytes)).collect();
        self.gpu.wait();
        {
            // Each buffer's first copy gets the parked state, as `rewind` puts a checkpoint's.
            let mut parts: Vec<(&Buffer, u64, u64)> = self.carried(parked.pos).map(|(buffer, one, _, to)| (buffer, to, one)).collect();
            parts.extend(self.filed_upto(parked.pos).into_iter().map(|(buffer, bytes)| (buffer, 0, bytes)));
            parts.extend(self.cache_parts(parked.past));
            parts.extend(states.iter().map(|s| (s, 0, s.size())));
            self.write_in(&parts, &parked.bytes_held);
        }
        self.turn_ends(&parked.pictures, parked.checkpoints.iter().map(|c| c.pos).chain([parked.pos]));
        (self.before, self.ring, self.guess, self.broken) = (parked.before, 0, None, false);
        self.checkpoints = parked.checkpoints.iter().zip(states).map(|(c, state)| Checkpoint { pos: c.pos, before: c.before, state, serial: c.serial }).collect();
        self.pinned = parked.pinned;
        self.went_back = usize::MAX; // every row is as it was parked
        if let Some(lookup) = &mut self.lookup {
            lookup.put(0, tokens);
        }
        Ok(())
    }
}

