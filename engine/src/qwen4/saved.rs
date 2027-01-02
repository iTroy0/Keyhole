//! A conversation's context on the drive and back, for a server that keeps its conversations between its starts
//! (server/saved.rs): what a park copies into RAM (park.rs), laid out so that of a context that has grown the new part
//! alone is written.
//!
//! - Its rows: the keys and values of every attention layer and of the drafting head, and their indexers' pooled keys,
//!   which are filed by position. One file, in chunks of CHUNK positions, each chunk holding every buffer's rows of
//!   them, one buffer after another (`Plan`). A row is not written again while the context goes on behind it, so a save
//!   writes the rows from where the context last went back (`Qwen4::went_back`), or from its end at the save before.
//! - Its states: what the context carries at a place beside its rows (`carried`), at its end and at the checkpoints the
//!   server asks for. A file each, written once and known by its number (`Checkpoint::serial`).
//!
//! With KEYHOLE_KVRAM's cache in use a block of four positions is in a slot of the cache, or of the pool in RAM: its rows
//! are read from where the table says (`KvRam::rows_out`), so the file is the same whatever the cache held. Taken back, the context's last
//! blocks are in the cache and those before them in the pool (`KvRam::lay`). Where a block is decides nothing that the
//! attention computes (kvram.rs), so the context goes on as the one saved would have, to the bit, as a parked one does.
//!
//! Everything goes through the parks' staging buffers (`Qwen4::stage`), a chunk at a time: a full context takes 4 to 9 GB,
//! more RAM than a PC of 32 GB has free beside the experts.

use super::keep::{serial, Checkpoint};
use super::park::STAGE;
use super::*;

/// The positions of a chunk of the rows' file: a multiple of four, and few enough that a chunk of any model the engine
/// runs fits a staging buffer (`Qwen4::plan`).
pub const CHUNK: usize = 1024;
const BLOCKS: usize = CHUNK / 4;

/// How a context's bytes lie in its files: the same for two loads that can take each other's contexts.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Of each buffer filed by position (`Qwen4::filed_rows`), the bytes of a block of four positions.
    pub units: Vec<u64>,
    /// Of each part of a state (`Qwen4::carried`), its bytes.
    pub state: Vec<u64>,
}

impl Plan {
    /// The bytes of a chunk of the rows' file.
    pub fn chunk(&self) -> u64 {
        self.units.iter().sum::<u64>() * BLOCKS as u64
    }

    /// The bytes of the rows' file of a context of `positions`: whole chunks.
    pub fn rows(&self, positions: usize) -> u64 {
        self.chunk() * positions.div_ceil(CHUNK) as u64
    }

    /// The bytes of a state's file.
    pub fn state_bytes(&self) -> u64 {
        self.state.iter().sum()
    }

    /// Where the row of `block` of the buffer `unit` begins in the rows' file.
    pub(crate) fn at(&self, unit: usize, block: usize) -> u64 {
        let before: u64 = self.units[..unit].iter().sum();
        (block / BLOCKS) as u64 * self.chunk() + before * BLOCKS as u64 + (block % BLOCKS) as u64 * self.units[unit]
    }
}

/// A state of a saved context: its number, its place, and what a checkpoint keeps beside its bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Saved {
    pub serial: u64,
    pub pos: usize,
    pub before: [Option<u32>; 2],
    pub stay: Option<Stay>,
}

/// A piece of a saved context's files that `Qwen4::take_saved` asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Piece {
    /// The rows' file from this byte on.
    Rows(u64),
    /// The file of the state of this index, from this byte on.
    State(usize, u64),
}

/// A buffer filed by position: with KEYHOLE_KVRAM's cache in use, the attention layers' keys (`half` 0) and values (1) of
/// sparse layer `layer` are where its table says; every other is at its own rows.
struct Filed<'a> {
    buffer: &'a Buffer,
    unit: u64,
    cached: Option<(usize, usize)>,
}

impl Qwen4 {
    /// The buffers filed by position, in the order of a chunk.
    fn filed_rows(&self) -> Vec<Filed<'_>> {
        let keys = 4 * self.key_bytes as u64;
        let own = |buffer, unit| Filed { buffer, unit, cached: None };
        let mut all: Vec<Filed> = self.filed.iter().enumerate().map(|(i, buffer)| Filed { buffer, unit: keys, cached: Some((i / 2, i % 2)) }).collect();
        all.extend(self.pooled.iter().map(|b| own(b, RAW_KEY)));
        if let Some(head) = &self.head {
            all.extend([own(&head.state[0], keys), own(&head.state[1], keys), own(&head.state[3], RAW_KEY)]);
        }
        all
    }

    /// How this load's contexts lie on the drive, or why none is saved: never waiting (as `park_refused`), the head's raw
    /// keys filed whole (KEYHOLE_HEAD_RING=0, which is there to compare), or a chunk larger than a staging buffer.
    pub fn plan(&self) -> Result<Plan, &'static str> {
        if let Some(why) = self.park_refused() {
            return Err(why);
        }
        if self.head.as_ref().is_some_and(|head| head.state[2].size() != self.raw_ring as u64 * RAW_KEY) {
            return Err("KEYHOLE_HEAD_RING=0");
        }
        let plan = Plan { units: self.filed_rows().iter().map(|f| f.unit).collect(), state: self.carried(0).map(|(_, one, _, _)| one).collect() };
        if plan.chunk() > STAGE { Err("a chunk of its contexts is larger than the staging buffer") } else { Ok(plan) }
    }

    /// The first position the context went back to since this was last asked, or none: what is filed from there on is not
    /// what it was, and what is filed before it is.
    pub fn went_back(&mut self) -> Option<usize> {
        Some(std::mem::replace(&mut self.went_back, usize::MAX)).filter(|&p| p != usize::MAX)
    }

    /// The context's checkpoints, in order.
    pub fn states(&self) -> Vec<Saved> {
        let stay = |pos: usize| [Stay::Start, Stay::Edge, Stay::Branch, Stay::Asked].into_iter().find(|&s| self.pinned[s as usize] == Some(pos));
        self.checkpoints.iter().map(|c| Saved { serial: c.serial, pos: c.pos, before: c.before, stay: stay(c.pos) }).collect()
    }

    /// The context's end as a state, under a number of its own: `state_out` writes it while the context stays here.
    pub fn end(&self) -> Saved {
        Saved { serial: serial(), pos: self.pos, before: self.before, stay: None }
    }

    /// Where the pictures of the context stand (`Picture`): [first place, columns, rows] each.
    pub fn pictures_held(&self) -> Vec<[usize; 3]> {
        self.places_upto(self.pos)
    }

    /// Whether every block of the context is filed, before its rows are read out: with KEYHOLE_KVRAM's cache in use, in a slot
    /// of the cache or the pool by each layer's table. An error names the first that is in neither.
    pub fn rows_whole(&self) -> io::Result<()> {
        let Some(kv) = self.kvram.as_ref().filter(|kv| kv.past) else { return Ok(()) };
        let (tables, mut bytes) = (kv.tables(), Vec::new());
        self.gpu.wait();
        self.read_out(&tables.iter().map(|&t| (t, 0, t.size())).collect::<Vec<_>>(), &mut bytes);
        for (layer, table) in bytes.chunks_exact(bytes.len() / tables.len()).enumerate() {
            if let Some(block) = table.chunks_exact(4).take(self.pos.div_ceil(4)).position(|w| w == NONE.to_le_bytes()) {
                return Err(io::Error::other(format!("block {block} of sparse layer {layer} is in neither the cache nor the pool")));
            }
        }
        Ok(())
    }

    /// The rows of the context's `blocks`, all of one chunk and filed (`rows_whole`): each run of bytes that lies together in
    /// the rows' file goes to `put` with its place there. Waits for the GPU.
    pub fn rows_out(&self, plan: &Plan, blocks: std::ops::Range<usize>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<()> {
        assert!(blocks.start < blocks.end && blocks.start / BLOCKS == (blocks.end - 1) / BLOCKS, "blocks of one chunk");
        let (stage, at) = self.stage(true);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        // Out of the cache and the pool by a kernel, into memory of its own; everything else is at its own rows.
        let cached = self.kvram.as_ref().filter(|kv| kv.past).map(|kv| kv.rows_out(&self.gpu, &mut enc, &self.filed, blocks.clone(), BLOCKS));
        let (mut filled, mut pieces) = (0u64, Vec::<(u64, *const u8, u64)>::new()); // each piece's place in the file, where it is in RAM, its bytes
        for (i, filed) in self.filed_rows().iter().enumerate() {
            let bytes = blocks.len() as u64 * filed.unit;
            let from = match (cached, filed.cached) {
                (Some(out), Some((layer, half))) => out.wrapping_add((2 * layer + half) * BLOCKS * filed.unit as usize),
                _ => {
                    enc.copy_buffer_to_buffer(filed.buffer, blocks.start as u64 * filed.unit, stage, filled, bytes);
                    filled += bytes;
                    at.wrapping_add((filled - bytes) as usize)
                }
            };
            let place = plan.at(i, blocks.start);
            match pieces.last_mut().filter(|p| p.0 + p.2 == place && p.1.wrapping_add(p.2 as usize) == from) {
                Some(p) => p.2 += bytes,
                None => pieces.push((place, from, bytes)),
            }
        }
        self.gpu.submit([enc.finish()]);
        self.gpu.wait();
        for (place, from, bytes) in pieces {
            // Safety: bytes of mapped RAM that the GPU has written (waited for) and nothing writes meanwhile.
            put(place, unsafe { std::slice::from_raw_parts(from, bytes as usize) })?;
        }
        Ok(())
    }

    /// The bytes of a state, to `put` with their place in its file: of the checkpoint of number `serial`, or with None of
    /// the context's end. False where the context has no such checkpoint any more. Waits for the GPU.
    pub fn state_out(&self, serial: Option<u64>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<bool> {
        let parts: Vec<(&Buffer, u64, u64)> = match serial {
            None => self.carried(self.pos).map(|(buffer, one, from, _)| (buffer, from, one)).collect(),
            Some(n) => match self.checkpoints.iter().find(|c| c.serial == n) {
                Some(c) => vec![(&c.state, 0, c.size())],
                None => return Ok(false),
            },
        };
        self.gpu.wait();
        let (stage, at) = self.stage(true);
        for (window, (offset, bytes)) in windows(&parts, STAGE) {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            window.iter().for_each(|&(buffer, from, into, n)| enc.copy_buffer_to_buffer(buffer, from, stage, into, n));
            self.gpu.submit([enc.finish()]);
            self.gpu.wait();
            // Safety: as in `rows_out`.
            put(offset, unsafe { std::slice::from_raw_parts(at, bytes as usize) })?;
        }
        Ok(true)
    }

    /// Takes back a saved context, whatever the engine holds now (it is forgotten, as by `reset`): the rows before the
    /// last of `states`, those states, which are in order and all of one context, and where its `pictures` stand. `fill`
    /// gives the bytes of its files. The sequence then goes on from that last state's place, with each of the states a
    /// checkpoint; `tokens`: the context's tokens up to there. An error leaves the engine with no context.
    pub fn take_saved(&mut self, plan: &Plan, states: &[Saved], pictures: &[[usize; 3]], tokens: &[u32], fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> {
        if let Some(why) = self.park_refused() {
            return Err(io::Error::other(format!("a saved context cannot be taken back: {why}")));
        }
        let last = states.last().expect("a saved context has the state of its end");
        let (pos, blocks) = (last.pos, last.pos.div_ceil(4));
        assert!(tokens.len() == pos && pos <= self.ctx, "the saved context's tokens");
        let written = self.written.clone(); // the engine's, not the conversation's (`unpark`)
        self.reset();
        self.written.copy_from_slice(&written);
        let taken = self.saved_in(plan, states, blocks, fill);
        if let Err(e) = taken {
            self.reset();
            return Err(e);
        }
        self.turn_ends(pictures, states.iter().map(|s| s.pos));
        (self.before, self.ring, self.guess, self.broken, self.went_back) = (last.before, 0, None, false, usize::MAX);
        for s in states {
            if let Some(stay) = s.stay {
                self.pinned[stay as usize] = Some(s.pos);
            }
        }
        if let Some(lookup) = &mut self.lookup {
            lookup.put(0, tokens);
        }
        // The head's list holds the context's rarer tokens, as reading it would have left them there (draft.rs `Seen`):
        // the last of them renew it, so the ones long before need not be given.
        for (i, piece) in tokens.chunks(2048).enumerate().skip((tokens.len() / 2048).saturating_sub(16)) {
            self.head_seen_anew(i * 2048);
            self.head_seen(piece);
        }
        Ok(())
    }

    /// `take_saved`'s bytes: the rows of the context's `blocks` and the states, into the buffers.
    fn saved_in(&mut self, plan: &Plan, states: &[Saved], blocks: usize, fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> {
        self.pos = states.last().expect("a state").pos;
        // Past KEYHOLE_KVRAM's rows the cache is in use before the room is made, which then stops at its rows (`unpark`).
        let past = self.kvram.as_ref().is_some_and(|kv| self.pos > kv.cap());
        if let Some(kv) = self.kvram.as_mut().filter(|_| past) {
            kv.lay(&self.gpu, blocks);
        }
        self.make_room(self.pos)?;
        self.gpu.wait();
        let (stage, at) = self.stage(false);
        let chunk = plan.chunk();
        for from in (0..blocks).step_by(BLOCKS) {
            let these = from..(from + BLOCKS).min(blocks);
            // Safety: the staging buffer's bytes, which nothing reads until they are submitted below, and the copies of
            // the chunk before are done.
            fill(Piece::Rows(plan.at(0, from)), unsafe { std::slice::from_raw_parts_mut(at, chunk as usize) })?;
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            for (i, filed) in self.filed_rows().iter().enumerate() {
                let mut put = |blocks: std::ops::Range<usize>, buffer: &Buffer, slot: usize| {
                    if !blocks.is_empty() {
                        enc.copy_buffer_to_buffer(stage, plan.at(i, blocks.start) - plan.at(0, from), buffer, slot as u64 * filed.unit, blocks.len() as u64 * filed.unit);
                    }
                };
                match (&self.kvram, filed.cached.filter(|_| past)) {
                    (Some(kv), Some((layer, half))) => {
                        let first = kv.laid(blocks); // the first block the cache holds
                        put(these.start..these.end.min(first).max(these.start), kv.pool(layer, half), these.start);
                        let cached = these.start.max(first)..these.end.max(first);
                        put(cached.clone(), filed.buffer, cached.start - first);
                    }
                    _ => put(these.clone(), filed.buffer, these.start),
                }
            }
            self.gpu.submit([enc.finish()]);
            self.gpu.wait();
        }
        // The states: each a checkpoint's memory, the last one each buffer's first copy too, as `rewind` puts it back.
        let bytes = plan.state_bytes();
        for (k, s) in states.iter().enumerate() {
            let state = self.state_room(bytes);
            let (stage, at) = self.stage(false);
            for offset in (0..bytes).step_by(STAGE as usize) {
                let n = (bytes - offset).min(STAGE);
                // Safety: as above.
                fill(Piece::State(k, offset), unsafe { std::slice::from_raw_parts_mut(at, n as usize) })?;
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(stage, 0, &state, offset, n);
                self.gpu.submit([enc.finish()]);
                self.gpu.wait();
            }
            if k + 1 == states.len() {
                let (mut enc, mut from) = (self.gpu.device.create_command_encoder(&Default::default()), 0);
                for (buffer, one, _, to) in self.carried(s.pos) {
                    enc.copy_buffer_to_buffer(&state, from, buffer, to, one);
                    from += one;
                }
                self.gpu.submit([enc.finish()]);
                self.gpu.wait();
            }
            self.checkpoints.push(Checkpoint { pos: s.pos, before: s.before, state, serial: s.serial });
        }
        Ok(())
    }
}

/// `parts` (a buffer, the offset in it, the bytes), which lie one behind another in a file, cut into windows of `size` bytes:
/// each window's copies (a buffer, the offset in it, the offset in the window, the bytes), its place in the file and its bytes.
#[allow(clippy::type_complexity)]
pub(super) fn windows<'a, B>(parts: &[(&'a B, u64, u64)], size: u64) -> Vec<(Vec<(&'a B, u64, u64, u64)>, (u64, u64))> {
    let mut all: Vec<(Vec<(&B, u64, u64, u64)>, (u64, u64))> = vec![];
    let mut place = 0;
    for &(buffer, from, bytes) in parts {
        let mut done = 0;
        while done < bytes {
            if place % size == 0 {
                all.push((vec![], (place, 0)));
            }
            let window = all.last_mut().expect("a window");
            let n = (bytes - done).min(size - place % size);
            window.0.push((buffer, from + done, place % size, n));
            window.1 .1 += n;
            (done, place) = (done + n, place + n);
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::{windows, Plan, BLOCKS, CHUNK, STAGE};

    /// The rows' file: every block of every buffer at a place of its own, whole chunks one behind another, and a buffer's
    /// blocks of a chunk side by side.
    #[test]
    fn every_row_has_a_place_of_its_own() {
        let plan = Plan { units: vec![4096, 4096, 512, 2048], state: vec![10, 6] };
        assert_eq!((plan.chunk(), plan.state_bytes()), ((4096 + 4096 + 512 + 2048) * BLOCKS as u64, 16));
        assert_eq!(plan.chunk() % 4096, 0, "a chunk begins at a page: unbuffered reads take it");
        assert_eq!((plan.rows(1), plan.rows(CHUNK), plan.rows(CHUNK + 1)), (plan.chunk(), plan.chunk(), 2 * plan.chunk()));
        let mut places: Vec<(u64, u64)> = (0..3 * BLOCKS).flat_map(|b| (0..4).map(move |u| (u, b))).map(|(u, b)| (plan.at(u, b), plan.units[u])).collect();
        places.sort();
        assert_eq!(places[0].0, 0);
        assert!(places.windows(2).all(|p| p[0].0 + p[0].1 == p[1].0), "no gap and no overlap");
        assert_eq!(places.last().map(|p| p.0 + p.1), Some(3 * plan.chunk()));
        assert_eq!(plan.at(2, 7) + 512, plan.at(2, 8));
    }

    #[test]
    fn a_state_larger_than_the_staging_buffer_goes_in_windows() {
        let (a, b) = ("a", "b");
        let cut = windows(&[(&a, 100, STAGE - 8), (&b, 0, STAGE + 16)], STAGE);
        assert_eq!(cut.len(), 3);
        assert_eq!(cut[0], (vec![(&a, 100, 0, STAGE - 8), (&b, 0, STAGE - 8, 8)], (0, STAGE)));
        assert_eq!(cut[1], (vec![(&b, 8, 0, STAGE)], (STAGE, STAGE)));
        assert_eq!(cut[2], (vec![(&b, STAGE + 8, 0, 8)], (2 * STAGE, 8)));
        assert!(windows::<&str>(&[], STAGE).is_empty());
    }

    /// A parked context of 524,288 positions, 12 layers' keys and values of 1,024 bytes each and what it carries: 12.9 GB, past what 32 bits
    /// count, through the halves of the staging buffer a park takes (park.rs). Every byte once, in order, none past a window's end.
    #[test]
    fn a_context_of_12_gb_goes_in_windows() {
        const HALF: u64 = STAGE / 2;
        for positions in [262_143u64, 262_144, 524_287, 524_288] {
            let buffers: Vec<usize> = (0..25).collect();
            let parts: Vec<(&usize, u64, u64)> = buffers.iter().map(|b| if *b == 0 { (b, 48, 1_000_016) } else { (b, 0, positions * 1024) }).collect();
            let total: u64 = parts.iter().map(|p| p.2).sum();
            assert!(total > u32::MAX as u64);
            let (cut, mut place, mut part, mut done) = (windows(&parts, HALF), 0u64, 0, 0u64);
            assert_eq!(cut.len() as u64, total.div_ceil(HALF));
            for (copies, (from, bytes)) in &cut {
                assert!(*from == place && *bytes <= HALF && *bytes == copies.iter().map(|c| c.3).sum::<u64>());
                let mut into = 0;
                for &(buffer, at, to, n) in copies {
                    assert!(n > 0 && to == into && buffer == parts[part].0 && at == parts[part].1 + done, "at {place}");
                    (into, done) = (into + n, done + n);
                    if done == parts[part].2 {
                        (part, done) = (part + 1, 0);
                    }
                }
                place += bytes;
            }
            assert_eq!((place, part, done), (total, parts.len(), 0));
        }
    }
}
