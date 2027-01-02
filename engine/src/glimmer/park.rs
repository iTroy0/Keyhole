//! A conversation parked in RAM and taken back, for a server that serves several in turn (server/park.rs): the same bytes in the same places, so that
//! it goes on, and goes back, as if it had never left.
//!
//! What a context holds is its keys and values: of all positions in the blocks without a window, of the last ones in the others and in the draft
//! model's. The copy is in the process's own memory, which the system may page out. Where the card holds only the last pieces of a context
//! (`Sizes::held`) the copy is made of those that RAM has, and taken back into both.

use super::Glimmer;
use super::plan::{Buf, PIECE, Slice};
use crate::glimmer_kernels::attention::HEAD;
use crate::model::Parked;
use std::io;
use std::ops::Range;

/// Positions that lie together in a cache, and the bytes of one in a head's keys or values.
pub(super) const TILE: usize = 64;
pub(super) const PLACE: usize = 2 * HEAD;
/// The most bytes of a copy at a time: the memory through which it goes stays.
const STEP: usize = 32 << 20;

/// A context in RAM.
pub(super) struct Text {
    most: usize,
    from: usize,
    bytes: Vec<u8>,
}

/// A cache of keys and values: its buffer, its heads and the positions that it has room for.
#[derive(Clone, Copy)]
pub(super) struct Cache {
    pub buf: Buf,
    pub heads: usize,
    pub room: usize,
}

impl Cache {
    /// Where the keys, then the values, of these places lie, a head after another.
    pub fn at(self, places: Range<usize>) -> impl Iterator<Item = Slice> {
        (0..2 * self.heads).map(move |head| Slice { buf: self.buf, at: (head * self.room + places.start) * PLACE, bytes: places.len() * PLACE })
    }
}

impl Glimmer {
    /// The caches of a context, each with its places that a text of `most` positions has written: of the blocks without a window, then the others.
    pub(super) fn caches(&self, pos: usize, most: usize) -> (Vec<Cache>, Vec<Cache>, Vec<(Cache, usize)>) {
        let (shape, sizes) = (&self.shape, &self.sizes);
        let of = |windowed: bool| (0..shape.blocks.len()).filter(move |&b| shape.blocks[b].windowed == windowed);
        let all: Vec<Cache> = of(false).map(|b| Cache { buf: Buf::Cache(b as u8), heads: shape.kv, room: sizes.held }).collect();
        let old = if sizes.held < sizes.ctx { of(false).map(|b| Cache { buf: Buf::Old(b as u8), heads: shape.kv, room: sizes.kept() }).collect() } else { vec![] };
        let last = |room: usize| most.next_multiple_of(TILE).min(room);
        let mut rings: Vec<(Cache, usize)> = of(true).map(|b| (Cache { buf: Buf::Cache(b as u8), heads: shape.kv, room: sizes.ring }, last(sizes.ring))).collect();
        if let Some(d) = &self.drafter {
            let sight = d.head.sight(sizes);
            rings.extend((0..d.head.blocks.len()).map(|b| (Cache { buf: Buf::HeadCache(b as u8), heads: sight.kv, room: sight.room }, last(sight.room))));
        }
        debug_assert!(pos <= most);
        (all, old, rings)
    }

    /// The RAM that `park` takes.
    pub(super) fn park_bytes(&self) -> u64 {
        let (all, _, rings) = self.caches(self.pos, self.most);
        let positions = |heads: usize, places: usize| (2 * heads * places * PLACE) as u64;
        all.iter().map(|c| positions(c.heads, self.pos.next_multiple_of(TILE))).sum::<u64>() + rings.iter().map(|(c, places)| positions(c.heads, *places)).sum::<u64>()
    }

    /// The context as a copy, which stays as it is itself. None where the system has no RAM for it.
    pub(super) fn park(&mut self) -> Option<Parked> {
        self.head_run(None).ok()?; // the draft model takes in what the last run left for it
        let (all, old, rings) = self.caches(self.pos, self.most);
        let mut bytes = vec![];
        bytes.try_reserve_exact(self.park_bytes() as usize).ok()?;
        let from = if old.is_empty() { all } else { old };
        let places = self.pos.next_multiple_of(TILE);
        for slice in from.into_iter().flat_map(|c| c.at(0..places)).chain(rings.into_iter().flat_map(|(c, places)| c.at(0..places))) {
            for at in (0..slice.bytes).step_by(STEP) {
                let some = self.exec.read(Slice { at: slice.at + at, bytes: STEP.min(slice.bytes - at), ..slice });
                bytes.extend_from_slice(super::bytes(&some));
            }
        }
        let first = (0..=self.pos).find(|&p| self.reaches(p) == p && (p > 0 || self.pos == 0)).unwrap_or(self.pos);
        Some(Parked::new(Text { most: self.most, from: self.from, bytes }, self.pos, (first..=self.pos).collect(), self.park_bytes()))
    }

    /// Takes a parked context of `pos` positions back in the place of the one that is held.
    pub(super) fn unpark(&mut self, text: Text, pos: usize) -> io::Result<()> {
        let (all, old, rings) = self.caches(pos, text.most);
        let places = pos.next_multiple_of(TILE);
        let mut left = &text.bytes[..];
        let mut next = |bytes: usize| {
            let (some, rest) = left.split_at(bytes);
            left = rest;
            some
        };
        for (i, cache) in all.iter().enumerate() {
            if old.is_empty() {
                cache.at(0..places).for_each(|slice| self.exec.write(slice, next(slice.bytes)));
                continue;
            }
            // Into RAM, and the last pieces, as many as the card has room for, into their places there.
            for (head, slice) in old[i].at(0..places).enumerate() {
                let some = next(slice.bytes);
                self.exec.write(slice, some);
                let pieces = places.div_ceil(PIECE);
                for piece in pieces.saturating_sub(cache.room / PIECE)..pieces {
                    let (from, to) = (piece * PIECE, ((piece + 1) * PIECE).min(places));
                    let there = cache.at(from % cache.room..from % cache.room + to - from).nth(head).unwrap();
                    self.exec.write(there, &some[from * PLACE..to * PLACE]);
                }
            }
        }
        for (cache, places) in rings {
            cache.at(0..places).for_each(|slice| self.exec.write(slice, next(slice.bytes)));
        }
        self.holds(pos, text.most, text.from);
        Ok(())
    }

    /// The context is another text now, of `pos` positions, whose rings hold what was written from `from` up to `most`. That one went back nowhere.
    pub(super) fn holds(&mut self, pos: usize, most: usize, from: usize) {
        (self.pos, self.most, self.from, self.back) = (pos, most, from, None);
        if let Some(d) = &mut self.drafter {
            d.waiting = (pos, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The keys and values of a cache one behind another, a head after another, where the whole is past 4 GB too: no two heads' places meet,
    /// and the last ends with the buffer.
    #[test]
    fn a_long_caches_heads_lie_one_behind_another() {
        for room in [262_144, 524_288] {
            let cache = Cache { buf: Buf::Cache(0), heads: 20, room };
            for places in [room - TILE, room] {
                let all: Vec<Slice> = cache.at(0..places).collect();
                assert_eq!(all.len(), 40);
                assert!(all.windows(2).all(|s| s[0].at + room * PLACE == s[1].at && s[0].bytes == places * PLACE));
            }
            let last = cache.at(room - TILE..room).last().unwrap();
            assert_eq!(last.at as u64 + last.bytes as u64, 40 * room as u64 * PLACE as u64);
        }
        assert!(40 * 524_288 * PLACE as u64 > u32::MAX as u64);
    }
}
