//! The CPU's side of a long run's stages alone, held to its promises by a card that is none, whose memory it writes itself or sends
//! its experts to: the card carries out copies and helpings as late as it likes and looks at every pair it is given, that its row picked the expert whose bytes stand in the column's slot by
//! then, and that every pick is computed once. The stages are of 160 experts of which a position picks ten, so that helpings are
//! full of columns as well as of pairs, as the small models' never are.

use super::super::Cpu;
use super::*;
use crate::kquant_kernels::pack_two;
use crate::kquants::Kq;
use crate::lanes::{self, columns};
use crate::nemo_kernels::by_expert::words;
use crate::nemo_kernels::experts;
use crate::nemo_kernels::products::Weights::Mxfp4;
use crate::sources::testfile::dir;
use crate::store::{Experts, Packing, Place, Rooms};
use std::collections::HashMap;
use std::io::{Seek as _, Write as _};
use std::path::PathBuf;

const M: Moe = Moe { experts: 160, used: 10, latent: 256, ff: 256, scale: 1.0 };
const STAGES: usize = 2;
/// Bytes of a matrix in the file, and of a place in RAM for an expert.
const MATRIX: usize = 256 * 256 / 32 * 17;
const PLACE: usize = 2 * 40_960;
const ALL: usize = STAGES * M.experts;

fn any(seed: u64) -> impl FnMut(usize) -> usize {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move |below| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 33) as usize % below
    }
}

struct Made {
    path: PathBuf,
    bytes: Vec<u8>,
    /// Each expert as VRAM holds it, and which it is by its first bytes.
    packed: Vec<Vec<u8>>,
    by_head: HashMap<Vec<u8>, usize>,
}

impl Made {
    /// The ups of all experts one behind another, then the downs: random codes, each block with an exponent the kernels take.
    fn new(name: &str) -> Made {
        let mut next = any(77);
        let bytes: Vec<u8> = (0..2 * ALL * MATRIX).map(|i| if i % 17 == 0 { 100 + next(50) as u8 } else { next(256) as u8 }).collect();
        let path = dir(name).join("experts");
        std::fs::write(&path, &bytes).unwrap();
        let matrix = |part: usize, id: usize| (&bytes[(part * ALL + id) * MATRIX..][..MATRIX], Kq::Mxfp4);
        let packed: Vec<Vec<u8>> = (0..ALL)
            .map(|id| {
                let mut room = vec![0; experts::bytes(M, [Mxfp4; 2])];
                pack_two([matrix(0, id), matrix(1, id)], M.latent, M.ff, &mut room).unwrap();
                room
            })
            .collect();
        let by_head = packed.iter().enumerate().map(|(id, p)| (p[..16].to_vec(), id)).collect();
        Made { path, bytes, packed, by_head }
    }

    fn store(&self, places: usize) -> Store {
        let place = |part: usize, s: usize| Some(Place { packing: Packing::Kq(Kq::Mxfp4), file: 0, offset: ((part * ALL + s * M.experts) * MATRIX) as u64 });
        let what = Experts { experts: M.experts, per_token: M.used, cols: M.latent, ff: M.ff, act: None, rooms: Rooms::Largest, files: vec![self.path.clone()], places: (0..STAGES).map(|s| [None, place(0, s), place(1, s)]).collect() };
        let mut store = Store::open_as(what, places * PLACE, None).unwrap();
        assert_eq!(store.slots, places);
        store.keep_by_worth(400);
        store
    }

    /// The bits of an expert's output by the definition, for an input's.
    fn output(&self, id: usize, z: &[u32]) -> Vec<u32> {
        let matrix = |part: usize| lanes::Matrix::stored(lanes::Kind::Mxfp4, M.ff, M.latent, &self.bytes[(part * ALL + id) * MATRIX..][..MATRIX]);
        let (z, mut hidden, mut out): (Vec<f32>, _, _) = (z.iter().map(|&w| f32::from_bits(w)).collect(), vec![0f32; M.ff], vec![0f32; M.latent]);
        assert!(lanes::product_all(&matrix(0), 1, &z, &mut hidden, true) && lanes::product_all(&matrix(1), 1, &hidden, &mut out, false));
        out.iter().map(|v| v.to_bits()).collect()
    }

    /// The expert that these bytes are, whole.
    fn which(&self, bytes: &[u8]) -> Option<usize> {
        self.by_head.get(&bytes[..16]).copied().filter(|&id| self.packed[id] == bytes)
    }
}

/// How the card that is none carries out what it is given: in the order given, a helping standing behind all copies given before it, as
/// one queue does; or copies and helpings past each other, a copy ready when it is done. Each up to `most` calls late.
#[derive(Clone, Copy, Debug)]
struct Late {
    queue: bool,
    most: usize,
    seed: u64,
}

/// A stage's picks [row][pick], and the slots of its experts in VRAM.
struct Picks {
    picks: Vec<u32>,
    slot: Vec<u32>,
}

enum Given {
    Copy(Vec<(Slice, Slice)>),
    Help(usize),
}

/// A stage carried through, with so many places of `Passing` (0: the CPU writes `Scratch` itself) and of `Scratch`; its helpings'
/// columns and pairs, the most of each.
#[allow(clippy::too_many_arguments)]
fn stage(made: &Made, long: &mut Long, store: &mut Store, s: usize, of: &Picks, late: Late, (passing, scratch, pairs): (usize, usize, usize), outputs: usize) -> io::Result<[usize; 3]> {
    let (one, count, row_words) = (made.packed[0].len(), of.picks.len() / M.used, host_words(M.latent, M.used));
    let mut rows = vec![0x7fc0_0000u32; count * row_words];
    let mut number = any(late.seed ^ 0x55);
    for (row, picks) in rows.chunks_exact_mut(row_words).zip(of.picks.chunks_exact(M.used)) {
        row[..M.latent].iter_mut().for_each(|z| *z = ((number(2001) as f32 - 1000.0) / 500.0).to_bits());
        row[M.latent..][..M.used].copy_from_slice(picks);
        picks.iter().zip(&mut row[M.latent + 2 * M.used..]).for_each(|(&e, slot)| *slot = of.slot[e as usize]);
    }
    let home: HashMap<u32, usize> = (0..M.experts).filter(|&e| of.slot[e] != NONE).map(|e| (of.slot[e], e)).collect();
    let each = words(pairs).next_multiple_of(64);
    let (mut from, mut lists) = (vec![0xFFu8; passing * one], vec![u32::MAX; 2 * PLACES * each]);
    let mut own = vec![0xFFu8; if passing == 0 { scratch * one } else { 0 }];
    let (mut back, mut work) = (vec![f32::NAN; outputs * M.latent], lanes::Work::default());
    let (mut there, mut computed) = (vec![None; scratch], vec![0; count * M.used]); // the expert in each slot of the scratch
    let (mut next, mut stats) = (any(late.seed), Stats::default());
    let mut routed = vec![u32::MAX; count * STAGES * M.used];
    let (mut given, mut copies, mut helps, mut most): (Vec<(usize, usize, Given)>, Vec<bool>, Vec<bool>, _) = (vec![], vec![], vec![], [0; 3]);
    let (mut over, mut last, mut unsent) = (false, 0, false);
    for call in 0.. {
        assert!(call < 1_000_000, "a stage without an end");
        while let Some(i) = (0..given.len()).filter(|&i| over || given[i].0 <= call).min_by_key(|&i| given[i].0) {
            let (_, number, what) = given.remove(i);
            match what {
                Given::Copy(all) => {
                    for (a, b) in all {
                        if a.buf == Buf::Back {
                            let ([from, to], bytes) = ([a, b].map(|s| s.at as usize / 4 / M.latent), 4 * M.latent as u64);
                            assert!(b.buf == Buf::Outs && [a.bytes, b.bytes] == [bytes; 2] && a.at % bytes == 0 && b.at % bytes == 0);
                            let (z, row) = (&rows[to / M.used * row_words..][..M.latent], &mut back[from * M.latent..][..M.latent]);
                            assert!(made.output(s * M.experts + of.picks[to] as usize, z) == row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "the output of pick {to}");
                            row.fill(f32::NAN);
                            computed[to] += 1;
                            most[2] += 1;
                            continue;
                        }
                        assert!(a.buf == Buf::Passing && b.buf == Buf::Scratch && a.bytes == one as u64 && b.bytes == a.bytes);
                        let bytes = &mut from[a.at as usize..][..one];
                        there[b.at as usize / one] = Some(made.which(bytes).expect("no whole expert is on its way"));
                        bytes.fill(0xFF);
                    }
                    copies[number] = true;
                }
                Given::Help(place) => {
                    let list = &mut lists[place * each..][..each];
                    let (heads, listed) = list.split_at(4 * COLUMNS);
                    let mut seen = 0;
                    for (n, column) in heads.chunks_exact(4).enumerate().filter(|(_, c)| c[2] > 0) {
                        assert!(column[1] as usize == seen && column[2] as usize <= DEEP, "column {n}: {column:?}");
                        let slot = column[0] as usize;
                        let sent = || if passing == 0 { made.which(&own[16 * slot..][..one]) } else { there[16 * slot / one] };
                        let expert = if place < PLACES { home.get(&column[0]).copied() } else { sent().filter(|id| id / M.experts == s).map(|id| id % M.experts) };
                        for pair in listed[2 * seen..][..2 * column[2] as usize].chunks_exact(2) {
                            let [row, to] = [pair[0] as usize, pair[1] as usize];
                            assert!(to / M.used == row && Some(of.picks[to] as usize) == expert, "row {row}'s output {to} by expert {expert:?}, not {}", of.picks[to]);
                            computed[to] += 1;
                        }
                        seen += column[2] as usize;
                        most[0] = most[0].max(n + 1);
                    }
                    assert!((1..=pairs).contains(&seen));
                    most[1] = most[1].max(seen);
                    list.fill(u32::MAX);
                    helps[number] = true;
                }
            }
        }
        if over {
            break;
        }
        let first = |of: &[bool]| of.iter().take_while(|done| **done).count();
        let done = Finished { ready: if late.queue { copies.len() } else { first(&copies) }, copies: first(&copies), helps: first(&helps) };
        let mut seen = Seen { rows: &rows, scratch: &mut own, passing: &mut from, lists: &mut lists, back: &mut back };
        let before = long.times.computing;
        let answer = long.next(&M, store, &mut stats, &mut work, s, &mut seen, done, &mut routed, one as u64, (scratch, pairs))?;
        assert!(!unsent || long.times.computing == before, "the CPU computes while the card was not told to begin with what it was given");
        unsent = match answer {
            Next::Copy(_) | Next::Help(_) => true,
            Next::Send | Next::Wait => false,
            Next::Again | Next::Done => unsent,
        };
        let mut due = call + 1 + next(late.most + 1);
        if late.queue {
            due = due.max(last);
            last = due;
        }
        match answer {
            Next::Copy(all) => {
                assert!(!all.is_empty());
                given.push((due, copies.len(), Given::Copy(all)));
                copies.push(false);
            }
            Next::Help(place) => {
                given.push((due, helps.len(), Given::Help(place as usize)));
                helps.push(false);
            }
            Next::Send | Next::Again => {}
            Next::Wait => assert!(!given.is_empty(), "the CPU waits, and nothing is under way"),
            Next::Done => over = true,
        }
    }
    assert!(computed.iter().all(|&n| n == 1), "{} picks computed never, {} more than once", computed.iter().filter(|&&n| n == 0).count(), computed.iter().filter(|&&n| n > 1).count());
    assert!((0..count).all(|row| routed[(row * STAGES + s) * M.used..][..M.used] == of.picks[row * M.used..][..M.used]));
    assert_eq!(stats.from_vram + stats.from_ram + stats.from_ssd, count * M.used);
    Ok(most)
}

/// The picks of `count` rows: any ten experts, mostly the first ones, the same ten for all, or each its own as long as there are any.
fn picks(kind: usize, count: usize, next: &mut impl FnMut(usize) -> usize) -> Vec<u32> {
    let mut all = vec![];
    for row in 0..count {
        let mut own: Vec<u32> = vec![];
        while own.len() < M.used {
            let e = match kind {
                0 => next(M.experts),
                1 => next(M.experts).min(next(M.experts)).min(next(M.experts)),
                2 => 3 + own.len(),
                _ => (row * M.used + own.len()) % M.experts,
            } as u32;
            if !own.contains(&e) {
                own.push(e);
            }
        }
        all.extend(own);
    }
    all
}

/// A stage with none of its experts in VRAM, one of three, or all, in slots of any order.
fn slots(kind: usize, next: &mut impl FnMut(usize) -> usize) -> Vec<u32> {
    let mut slot = vec![NONE; M.experts];
    let mut free: Vec<u32> = (0..M.experts as u32).collect();
    for s in &mut slot {
        if kind == 2 || kind == 1 && next(3) == 0 {
            *s = free.remove(next(free.len())) * (2 * MATRIX / 16) as u32;
        }
    }
    slot
}

#[test]
fn every_pick_is_computed_once_by_its_expert() {
    let made = Made::new("nemo-long-hand");
    let (mut most, mut by_columns, mut next) = ([0; 3], 0, any(3));
    for turn in 0..192usize {
        let direct = turn >= 96;
        let places = [11, 40, 400][turn % 3];
        let (mut long, mut store) = (Long::default(), made.store(places));
        let room = ([48, 1, 3, 48][turn / 2 % 4], [1280, 10, 1280, 160][turn / 3 % 4]);
        let late = Late { queue: turn % 2 == 0, most: [0, 1, 3, 20, 200][turn % 5], seed: turn as u64 };
        let mut cpu = Cpu::default();
        for run in 0..2 {
            long.start();
            for s in 0..STAGES {
                // Some that RAM holds stand there by columns, and some are kept there for a trade.
                let held: Vec<u32> = (0..ALL as u32).filter(|&id| store.holds(id) && next(3) == 0).collect();
                cpu.turn(&M, &mut store, &held);
                by_columns += held.iter().filter(|&&id| store.formed(id)).count();
                let kept = &held[..held.len().min(places / 4)];
                kept.iter().for_each(|&id| store.pin(id).unwrap());
                let count = [1, 2, 13, 16, 17, 128, 129, 1024][next(8)];
                let of = Picks { picks: picks(next(4), count, &mut next), slot: slots(next(3), &mut next) };
                // The CPU computes none, those of one position, of a few, or all, as far as there is room for their outputs.
                long.prices = Prices { link: [1.0, 1.0, 2.0, 1e9][turn / 5 % 4], own: 1.0 };
                let outputs = [0, 25, 1000, 10 * count][turn / 7 % 4];
                let got = stage(&made, &mut long, &mut store, s, &of, late, (if direct { 0 } else { room.0.max(4) }, room.0, room.1), outputs).unwrap();
                most = [most[0].max(got[0]), most[1].max(got[1]), most[2] + got[2]];
                kept.iter().for_each(|&id| {
                    assert!(store.holds(id));
                    store.unpin(id);
                });
            }
            assert!(long.stage.is_none(), "turn {turn}, run {run}");
        }
    }
    assert_eq!(most[..2], [COLUMNS, 1280], "helpings full of columns, and of pairs");
    assert!(most[2] > 10_000, "{} picks computed by the CPU", most[2]);
    assert!(by_columns > 0 || !columns::takes(M.latent));
}

/// The faster a processor is beside the link, the more positions an expert may have that it computes. One that is slower than the link computes a
/// single expert a stage, by which it goes on to learn what one takes.
#[test]
fn how_many_experts_the_processor_takes() {
    let few = |link: f64, own: f64| Prices { link, own }.few();
    assert_eq!([few(0.0, 1.0), few(1.0, 0.0), few(110e-6, 42e-6), few(1.0, 1.0), few(1.0, 1.01), few(1.0, 1e9)], [4, 4, 7, 1, 0, 0]);
    assert!(few(1.0, 1e-300) > M.experts, "next to no time");
    let (made, mut next) = (Made::new("nemo-long-few"), any(9));
    let mut store = made.store(400);
    let of = Picks { picks: picks(0, 13, &mut next), slot: vec![NONE; M.experts] };
    let mut taken = |link: f64| {
        let mut long = Long { prices: Prices { link, own: 1.0 }, ..Default::default() };
        stage(&made, &mut long, &mut store, 0, &of, Late { queue: true, most: 3, seed: 1 }, (0, 48, 1280), 1000).unwrap();
        (long.times.own, long.times.sent)
    };
    let [slow, even, fast] = [0.1, 1.0, 1e9].map(&mut taken);
    assert!(slow.0 == 1 && even.0 > 20 && even.1 > 20 && fast.1 == 1, "{slow:?}, {even:?}, {fast:?}");
}

/// A drive that ends in the middle of a stage, while copies and helpings are under way: the run ends with its error, and the next one
/// computes every pick.
#[test]
fn a_drive_that_fails_while_copies_are_under_way() {
    let made = Made::new("nemo-long-fails");
    let (mut failed, mut next) = (0, any(5));
    for turn in 0..24usize {
        let (mut long, mut store) = (Long::default(), made.store([11, 60, 200][turn % 3]));
        let late = Late { queue: turn % 2 == 0, most: [0, 3, 40][turn % 3], seed: turn as u64 };
        let of: Vec<Picks> = (0..STAGES).map(|_| Picks { picks: picks(turn % 2, [40, 300][next(2)], &mut next), slot: slots(next(2), &mut next) }).collect();
        // The first stage's last downs, or the second's: what lies before them is still read.
        let cut = (ALL + [100, 150, 200, 300][turn / 2 % 4]) * MATRIX;
        let mut file = std::fs::OpenOptions::new().write(true).open(&made.path).unwrap();
        file.set_len(cut as u64).unwrap();
        let room = (if turn >= 12 { 0 } else if turn % 4 < 2 { 48 } else { 4 }, if turn % 4 < 2 { 48 } else { 2 }, 1280);
        long.start();
        let ran = (0..STAGES).try_for_each(|s| stage(&made, &mut long, &mut store, s, &of[s], late, room, 500).map(drop));
        file.seek(io::SeekFrom::Start(cut as u64)).unwrap();
        file.write_all(&made.bytes[cut..]).unwrap();
        if let Err(e) = ran {
            assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{e}");
            failed += 1;
            while store.settled().is_err() {}
        }
        long.start();
        (0..STAGES).for_each(|s| _ = stage(&made, &mut long, &mut store, s, &of[s], late, room, 500).unwrap());
    }
    assert!(failed >= 16, "{failed} runs failed");
}
