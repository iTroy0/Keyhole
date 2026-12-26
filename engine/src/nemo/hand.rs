//! The CPU's part of a stage of a short run: the picked experts that VRAM does not hold, computed from RAM. Those RAM lacks are
//! read from the drive meanwhile and computed as they come: every pick is waited for. Its part of a long run is `long`.

use super::exec::{Finished, Next, Seen};
use super::pass::Kind;
use super::plan::SHORT;
use super::shape::Moe;
use crate::kquant_kernels::packable;
use crate::kquants::Kq;
use crate::lanes::{self, Down, Job, Kind as Packing, Matrix, Shared, columns, lines};
use crate::nemo_kernels::{NONE, host_words};
use crate::report::Stats;
use crate::store::Store;
use std::collections::VecDeque;
use std::hint::spin_loop;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::time::Instant;

mod long;

pub(super) use long::Times;
#[cfg(test)]
pub(super) use long::FEW;

/// Outputs that a call of `lanes::experts` makes at most, but for an expert that more positions picked: it keeps their hidden
/// values, twice 16 KB each. A test's short runs take several calls too.
const PAIRS: usize = if cfg!(test) { 50 } else { 2048 };

/// Of a stage's experts, matrices `up` and `down` by the store's numbers for an expert's parts.
pub(super) const UP: usize = 1;
pub(super) const DOWN: usize = 2;

/// Where a turned matrix begins in the place of the stored one: at the cache line that place begins in.
fn begun(place: *mut u8) -> *mut u8 {
    place.wrapping_sub(place as usize % 64)
}

/// The rows of an expert's `down` that stand by their columns together, in a packing for which this processor has it so; None: it stays as
/// the file has it.
pub(super) fn together(kq: Kq, m: &Moe) -> Option<usize> {
    match kq {
        Kq::Mxfp4 => columns::takes(m.latent).then_some(columns::LINE),
        kq => lines::takes(Packing::Kq(kq), m.latent).then_some(lines::ROWS),
    }
}

/// The turned `down` of an expert that RAM holds so.
pub(super) fn turned<'a>(store: &'a Store, m: &Moe, id: u32) -> &'a [u8] {
    assert!(store.formed(id));
    // Safety: a store's regions begin at a page, so the line is inside; the bytes stay until the store writes there, which it does
    // not while it is borrowed.
    unsafe { std::slice::from_raw_parts(begun(store.place(id, DOWN)), m.latent * kind(store, id, DOWN).row_bytes(m.ff)) }
}

/// A matrix as RAM holds it.
#[derive(Clone, Copy)]
pub(super) enum Part<'a> {
    Stored(&'a [u8]),
    Turned(&'a [u8]),
}

/// The packing of a matrix of an expert.
pub(super) fn kind(store: &Store, id: u32, part: usize) -> Kq {
    store.kinds[id as usize / store.experts][part]
}

/// A matrix of an expert as RAM has it from the file, for `lanes`.
pub(super) fn matrix<'a>(store: &Store, m: &Moe, id: u32, part: usize, stored: &'a [u8]) -> Matrix<'a> {
    let packing = match kind(store, id, part) {
        Kq::Mxfp4 => Packing::Mxfp4,
        kq => Packing::Kq(kq),
    };
    let (rows, cols) = if part == UP { (m.ff, m.latent) } else { (m.latent, m.ff) };
    Matrix::stored(packing, rows, cols, stored)
}

pub(super) fn part<'a>(store: &'a Store, m: &Moe, id: u32, part: usize) -> Part<'a> {
    if part == DOWN && store.formed(id) { Part::Turned(turned(store, m, id)) } else { Part::Stored(store.matrix(id, part)) }
}

/// Why an expert that RAM holds, or as much of it as is there, cannot be computed. (A turned matrix has no block that none may have.)
pub(super) fn unsound(store: &Store, m: &Moe, id: u32) -> Option<io::Error> {
    let there = [(UP, "up"), (DOWN, "down")].into_iter().filter(|&(part, _)| store.there(id, part) && !(part == DOWN && store.formed(id)));
    let why = there.filter_map(|(part, name)| packable(kind(store, id, part), store.matrix_there(id, part)).err().map(|e| format!("stage {}, expert {}: the expert's {name}: {e}", id as usize / m.experts, id as usize % m.experts))).next();
    why.map(|why| io::Error::new(io::ErrorKind::InvalidData, why))
}

fn refused(store: &Store, m: &Moe, id: u32) -> io::Error {
    unsound(store, m, id).expect("a block that none may have")
}

/// An expert that RAM holds whole, for `lanes::experts`: rows of the inputs, and for each one of the outputs.
fn job<'a>(store: &'a Store, m: &Moe, id: u32, from: &'a [u32], to: &'a [u32]) -> Job<'a> {
    let stored = |part: usize| matrix(store, m, id, part, store.matrix(id, part));
    let down = match part(store, m, id, DOWN) {
        Part::Turned(turned) => match kind(store, id, DOWN) {
            Kq::Mxfp4 => Down::ByColumns(m.latent, m.ff, turned),
            kq => Down::ByLines(kq, m.latent, m.ff, turned),
        },
        Part::Stored(_) => Down::ByRows(stored(DOWN)),
    };
    Job { up: stored(UP), down, from, to }
}

/// One expert that the CPU computes, and the positions that picked it.
struct Asked {
    id: u32,
    /// Rows of z, and for each the row of outputs that is its pick's.
    from: Vec<u32>,
    to: Vec<u32>,
}

/// Positions that an expert has in a stage at least for its `down` to be turned before it is computed: that takes some 460 us of
/// a core in MXFP4, and 100 of them for each position are saved. In ggml's packings it takes some 45 and saves about as many.
const WORTH: usize = 6;
/// Experts turned at a time.
const TURNED: usize = 8;

/// A piece of memory for turned matrices, from a cache line's beginning on.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line {
    _bytes: [u8; 64],
}

#[derive(Default)]
pub(super) struct Cpu {
    work: lanes::Work,
    z: Vec<f32>,
    /// Experts that RAM has as the file does, for `turn_next`: those computed so, and those that left VRAM.
    pub(super) fresh: VecDeque<u32>,
    room: Vec<Line>,
    /// The hidden values of experts whose `up` came from the drive before their `down`.
    begun: Vec<(u32, Vec<f32>)>,
    /// Its part of a long run.
    pub(super) long: long::Long,
}

impl Cpu {
    /// Its next answer in stage `s` of a long run (`long::Long::next`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn next(&mut self, m: &Moe, store: &mut Store, stats: &mut Stats, s: usize, seen: &mut Seen, done: Finished, routed: &mut [u32], one: u64, room: (usize, usize)) -> io::Result<Next> {
        self.long.next(m, store, stats, &mut self.work, s, seen, done, routed, one, room)
    }

    /// Stage `s` of a run with these rows of `Buf::HostIn`: the outputs of the picks without a slot go into `back`,
    /// [row][pick][latent], and the experts every row picked into its places of `routed`, [row][stage][pick]. `spare` does a piece of
    /// other work while the drive is waited for, or says that there is none.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage(&mut self, m: &Moe, store: &mut Store, stats: &mut Stats, kind: Kind, s: usize, rows: &[u32], back: &mut [f32], routed: &mut [u32], spare: &mut dyn FnMut(&mut Cpu, &mut Store) -> bool) -> io::Result<()> {
        let words = host_words(m.latent, m.used);
        let (count, stages) = (rows.len() / words, routed.len() / (rows.len() / words * m.used));
        self.z.clear();
        self.begun.clear();
        let mut asked: Vec<Asked> = vec![];
        let mut place = vec![usize::MAX; m.experts]; // an expert's in `asked`
        for (row, words) in rows.chunks_exact(words).enumerate() {
            let (z, picked) = words.split_at(m.latent);
            self.z.extend(z.iter().map(|&w| f32::from_bits(w)));
            routed[(row * stages + s % stages) * m.used..][..m.used].copy_from_slice(&picked[..m.used]); // the drafting head's stage stands there alone
            for j in 0..m.used {
                let (e, slot) = (picked[j] as usize, picked[2 * m.used + j]);
                if slot != NONE {
                    continue;
                }
                if place[e] == usize::MAX {
                    place[e] = asked.len();
                    asked.push(Asked { id: (s * m.experts + e) as u32, from: vec![], to: vec![] });
                }
                let one = &mut asked[place[e]];
                one.from.push(row as u32);
                one.to.push((row * m.used + j) as u32);
            }
        }
        // Those RAM holds go first: where it has fewer places than the run picks experts, none is let go of before its turn.
        let (held, gone): (Vec<Asked>, Vec<Asked>) = asked.into_iter().partition(|a| store.holds(a.id));
        let picks = |of: &[Asked]| of.iter().map(|a| a.to.len()).sum::<usize>();
        let (from_ram, from_ssd, late) = (picks(&held), picks(&gone), store.late);
        let read: Vec<u32> = gone.iter().map(|a| a.id).collect();
        let mut asked: Vec<Asked> = held.into_iter().chain(gone).collect();
        let all: Vec<u32> = asked.iter().map(|a| a.id).collect();
        while !asked.is_empty() {
            let after = asked.split_off(asked.len().min(store.unpinned()));
            let ids: Vec<u32> = asked.iter().map(|a| a.id).collect();
            let t = Instant::now();
            store.ask(&ids)?;
            stats.ssd += t.elapsed().as_secs_f64();
            while !asked.is_empty() {
                let (here, later): (Vec<Asked>, Vec<Asked>) = asked.into_iter().partition(|a| store.arrived(a.id));
                let t = Instant::now();
                if here.is_empty() {
                    // A short run's experts that one position picked are begun with what of them is there.
                    let first = later.iter().find(|a| count <= SHORT && a.from.len() == 1 && store.there(a.id, UP) && self.begun.iter().all(|b| b.0 != a.id));
                    if let Some(a) = first {
                        let mut hidden = vec![0f32; m.ff];
                        let up = matrix(store, m, a.id, UP, store.matrix_there(a.id, UP));
                        if !lanes::product_all(&up, 1, &self.z[a.from[0] as usize * m.latent..][..m.latent], &mut hidden, true) {
                            return Err(refused(store, m, a.id));
                        }
                        self.begun.push((a.id, hidden));
                    // Once one of an expert's matrices is there the other is on its heels, and a piece of other work would be late.
                    } else if later.iter().any(|a| store.there(a.id, UP) || store.there(a.id, DOWN)) || !spare(self, store) {
                        store.wait_on(&ids)?;
                    }
                    store.look()?;
                    stats.ssd += t.elapsed().as_secs_f64();
                } else {
                    self.compute(m, store, &here, back)?;
                    stats.cpu_experts += t.elapsed().as_secs_f64();
                }
                asked = later;
            }
            asked = after;
        }
        // Of a prompt one read for a single position would else count as used just now, and push out those that later stages
        // pick a hundred times: a fresh prompt read more than twice as much from the drive.
        if kind != Kind::Written {
            store.age(&read);
        }
        // What was computed as the file has it, for the drive or a long run brought it into RAM, will most likely be computed again.
        let again: Vec<u32> = all.into_iter().filter(|&id| store.holds(id) && !store.formed(id) && !self.fresh.contains(&id)).collect();
        self.to_turn(m, store, again.into_iter());
        stats.from_ram += from_ram;
        stats.from_ssd += from_ssd;
        stats.from_vram += count * m.used - from_ram - from_ssd;
        stats.late += store.late - late;
        Ok(())
    }

    /// These experts' `down` is to be turned when there is time, if it can stand by its columns (`together`).
    pub(super) fn to_turn(&mut self, m: &Moe, store: &Store, ids: impl Iterator<Item = u32>) {
        self.fresh.extend(ids.filter(|&id| together(kind(store, id, DOWN), m).is_some()));
    }

    /// Turns the `down` of these experts, which RAM holds, to stand by its columns (`lanes::columns`, `lanes::lines`), if it can and unless it
    /// does. One with an exponent that no block may have stays as it is, and is refused where it is used.
    pub(super) fn turn(&mut self, m: &Moe, store: &mut Store, ids: &[u32]) {
        let packing = |id: u32| kind(store, id, DOWN);
        let ids: Vec<u32> = ids.iter().copied().filter(|&id| together(packing(id), m).is_some() && !store.formed(id)).collect();
        // Some in one packing at a time, whose matrices are of one size.
        let some: Vec<(Kq, &[u32])> = ids.chunk_by(|&a, &b| packing(a) == packing(b)).flat_map(|same| same.chunks(TURNED)).map(|some| (packing(some[0]), some)).collect();
        for (kq, ids) in some {
            let (pieces, all) = (m.latent / together(kq, m).expect("as asked above"), m.latent * kq.row_bytes(m.ff));
            let part = all / pieces;
            self.room.resize(self.room.len().max(ids.len() * all / 64), Line { _bytes: [0; 64] });
            let (room, stored) = (Shared(self.room.as_mut_ptr().cast()), ids.iter().map(|&id| Shared(store.place(id, DOWN))).collect::<Vec<_>>());
            let done: Vec<[AtomicUsize; 2]> = ids.iter().map(|_| Default::default()).collect();
            // Each expert's pieces into the room, then all of them back into its place, which begins at a line there.
            crate::cpu::run(2 * ids.len() * pieces, &|task| {
                let (back, k, line) = (task / pieces >= ids.len(), task / pieces % ids.len(), task % pieces);
                let there = room.at(k * all + line * part);
                if !back {
                    // Safety: the piece's own bytes; nothing writes the matrix before every piece of it was read.
                    let (from, to) = unsafe { (std::slice::from_raw_parts(stored[k].at(line * part), part), std::slice::from_raw_parts_mut(there, part)) };
                    let good = match kq {
                        Kq::Mxfp4 => columns::turn(from, to),
                        _ => {
                            lines::turn(from, to);
                            true
                        }
                    };
                    done[k][1].fetch_add(good as usize, Relaxed);
                    done[k][0].fetch_add(1, Release);
                    return;
                }
                while done[k][0].load(Acquire) < pieces {
                    spin_loop();
                }
                if done[k][1].load(Relaxed) == pieces {
                    // Safety: the piece's own bytes of the expert's place, whose old ones are no longer needed.
                    unsafe { std::ptr::copy_nonoverlapping(there, begun(stored[k].at(0)).add(line * part), part) };
                }
            });
            ids.iter().zip(done).filter(|(_, done)| done[1].load(Relaxed) == pieces).for_each(|(&id, _)| store.form(id, DOWN));
        }
    }

    /// Turns the next of those that came into RAM, or says that there is none, or none there yet.
    pub(super) fn turn_next(&mut self, m: &Moe, store: &mut Store) -> bool {
        while let Some(&id) = self.fresh.front() {
            if store.holds(id) && !store.arrived(id) {
                return false;
            }
            self.fresh.pop_front();
            if store.holds(id) && !store.formed(id) {
                self.turn(m, store, &[id]);
                return true;
            }
        }
        false
    }

    /// Turns all of them that are there.
    pub(super) fn turn_all(&mut self, m: &Moe, store: &mut Store) {
        let (there, coming): (Vec<u32>, Vec<u32>) = self.fresh.drain(..).filter(|&id| store.holds(id)).partition(|&id| store.arrived(id));
        self.fresh.extend(coming);
        self.turn(m, store, &there);
    }

    /// Refuses an expert that VRAM would refuse too (`moves::packed`): a block without a number for its factor would leave numbers
    /// that are none, or a text that depends on where the expert lies.
    fn compute(&mut self, m: &Moe, store: &mut Store, asked: &[Asked], back: &mut [f32]) -> io::Result<()> {
        let many: Vec<u32> = asked.iter().filter(|a| a.to.len() >= WORTH).map(|a| a.id).collect();
        self.turn(m, store, &many);
        let store = &*store;
        let whole: Vec<&Asked> = asked.iter().filter(|a| self.begun.iter().all(|b| b.0 != a.id)).collect();
        for (a, hidden) in asked.iter().filter_map(|a| self.begun.iter().find(|b| b.0 == a.id).map(|b| (a, &b.1))) {
            let down = matrix(store, m, a.id, DOWN, store.matrix(a.id, DOWN));
            if !lanes::product_all(&down, 1, hidden, &mut back[a.to[0] as usize * m.latent..][..m.latent], false) {
                return Err(refused(store, m, a.id));
            }
        }
        let mut rest = &whole[..];
        while !rest.is_empty() {
            let mut pairs = 0;
            let fit = rest.iter().take_while(|a| {
                pairs += a.to.len();
                pairs <= PAIRS
            });
            let (now, after) = rest.split_at(fit.count().max(1));
            let jobs: Vec<Job> = now.iter().map(|a| job(store, m, a.id, &a.from, &a.to)).collect();
            if let Err(at) = lanes::experts(&jobs, &self.z, back, &mut self.work) {
                return Err(refused(store, m, now[at].id));
            }
            rest = after;
        }
        Ok(())
    }
}
