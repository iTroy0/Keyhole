//! The model as a whole, on small made-up files: one text whatever the runs it is cut into, wherever its experts lie and
//! however they move, on the twin and on the card; going back; a drive that fails.

use super::hand::{DOWN, UP};
use super::ledger;
use super::open::Pieces;
use super::pass::Kind;
use super::plan::{Buf, Rows, Slice};
use super::record::{Check, Ran};
use super::*;
use super::draft::Drafted;
use crate::gguf;
use crate::gpu::Gpu;
use crate::kquant_kernels::pack_two;
use crate::kquants::Kq;
use crate::lanes::{columns, lines};
use crate::model::Stay;
use crate::nemo_kernels::NONE;
use crate::nemo_kernels::delta::{COPIES, copy_behind};
use crate::nemo_kernels::products::{LENGTHS, Named, Shapes, Weights};
use crate::sampling::{Row, Sampler};
use crate::sources::testfile::dir;
use std::io::{Seek as _, Write as _};
use std::path::PathBuf;

mod head;
mod kept;
mod packed;
mod picture;
mod room;

const VOCAB: usize = 64;
/// Bytes of a small model's expert in VRAM, and of a place for one in RAM.
const EXPERT: usize = 2 * 34_816;
const PLACE: usize = 2 * 40_960;

struct Small {
    path: PathBuf,
    warm: Trace,
    /// Whether the CPU writes the experts of long runs into `Buf::Scratch` itself, in the loads to come (`plan::Sizes::direct`).
    direct: Cell<bool>,
    /// Whether experts lie where late keys will go, in the loads to come.
    lent: Cell<bool>,
}

/// Numbers below `below`, the same for the same seed.
fn any(seed: u64, below: u32) -> impl FnMut() -> u32 {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as u32 % below
    }
}

fn tokens(seed: u64, count: usize) -> Vec<u32> {
    let mut next = any(seed, VOCAB as u32);
    (0..count).map(|_| next()).collect()
}

impl Small {
    /// A file whose attention reads `top` positions, and a warm-up that uses every expert, some more than others.
    fn new(name: &str, top: usize) -> Small {
        let dir = dir(&format!("nemo-whole-{name}"));
        tiny::write(&dir.join("small.gguf"), top, 5);
        Small::of(dir)
    }

    /// The file in this folder.
    fn of(dir: PathBuf) -> Small {
        let path = dir.join("small.gguf");
        let mut next = any(9, 12);
        let picks: Vec<u8> = (0..40)
            .flat_map(|_| {
                let first = next().min(next());
                [first, (first + 1 + next() % 5) % 12, (first + 6 + next() % 6) % 12].map(|e| e as u8)
            })
            .chain((0..36).map(|i| (i * 4 % 12 + i / 9) as u8))
            .collect();
        Trace::write(&dir.join("warm.bin"), 3, 3, 12, &picks[..picks.len() / 9 * 9]).unwrap();
        Small { path, warm: Trace::read(&dir.join("warm.bin")).unwrap(), direct: Cell::new(true), lent: Cell::new(false) }
    }

    /// In rounds and chunks of so many positions, with scratch for so many experts: with any, a run of two positions is a long one, and
    /// goes in turns of eight rounds.
    fn try_open(&self, how: Opening, (round, chunk, scratch): (usize, usize, usize)) -> io::Result<Nemo> {
        self.in_turns(how, (round, chunk, scratch), 8 * round)
    }

    fn in_turns(&self, how: Opening, (round, chunk, scratch): (usize, usize, usize), turn: usize) -> io::Result<Nemo> {
        super::open::load(&self.path, &gguf::read(&self.path)?, &self.warm, how, Pieces { round, chunk, turn, long_from: 2, scratch, direct: self.direct.get(), lent: self.lent.get() })
    }

    fn open(&self, how: Opening, pieces: (usize, usize, usize)) -> Nemo {
        self.try_open(how, pieces).unwrap()
    }
}

/// On the twin, with `slots` experts a stage in VRAM and `places` in RAM.
fn how(slots: usize, places: usize) -> Opening {
    Opening { vram: (3 * slots * EXPERT) as f64 / 1e9 + 1e-9, ram: places * PLACE, ctx: 160, rows: 160, logits: 160, twin: true, still: false, record: false, top: None, head: None, list: None, shapes: None }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

/// The logits behind every token, read in pieces of `cut`, or written one by one.
fn read(nemo: &mut Nemo, tokens: &[u32], cut: usize) -> Vec<u32> {
    let piece = |piece: &[u32]| if cut == 1 { nemo.step(piece[0]).map(<[f32]>::to_vec) } else { nemo.batch(piece, Rows::All) };
    tokens.chunks(cut).map(piece).collect::<io::Result<Vec<_>>>().unwrap().iter().flat_map(|v| bits(v)).collect()
}

/// The state and windows that the text ends in.
fn carried(nemo: &mut Nemo) -> Vec<u8> {
    let mut bytes = vec![];
    let slices = nemo.carried(nemo.copy);
    nemo.exec.read(&slices, &mut bytes);
    bytes
}

/// The numbers of a text are finite and differ from row to row: a test that compares them compares something.
fn says_something(rows: &[u32]) {
    let rows: Vec<&[u32]> = rows.chunks(VOCAB).collect();
    assert!(rows.iter().flat_map(|r| r.iter()).all(|v| f32::from_bits(*v).is_finite()));
    assert!(rows.windows(2).all(|w| w[0] != w[1]));
}

/// The two matrices of an expert of a stage as the file has them, with their packings.
fn stored<'a>(file: &'a [u8], g: &gguf::Gguf, shape: &super::shape::Shape, s: usize, e: usize) -> [(&'a [u8], Kq); 2] {
    shape.expert_tensors(s).map(|t| {
        let (t, kq) = (&g.tensors[&t.name], Kq::of(t.typ).unwrap());
        (&file[t.offset as usize + e * 256 * kq.block_bytes()..][..256 * kq.block_bytes()], kq)
    })
}

/// An expert as VRAM holds it.
fn packed(stored: [(&[u8], Kq); 2]) -> Vec<u8> {
    let mut all = vec![0; crate::kquant_kernels::Layout::two(256, 256, stored.map(|m| m.1)).bytes()];
    pack_two(stored, 256, 256, &mut all).unwrap();
    all
}

/// The GPU's table of a stage's experts as it has to be.
fn table(nemo: &Nemo, s: usize) -> Vec<u8> {
    super::moves::le(&nemo.slot[s * 12..][..12].iter().map(|&slot| if slot == NONE { NONE } else { (nemo.room.at(s, slot) / 16) as u32 }).collect::<Vec<_>>())
}

/// Where every expert is, by the tables and by its bytes: in VRAM's slots, each one once, and in RAM.
fn placed(nemo: &mut Nemo, path: &Path) {
    let file = std::fs::read(path).unwrap();
    let g = gguf::read(path).unwrap();
    nemo.exec.settle();
    nemo.landed.set(true);
    nemo.store.copy_all();
    // Those chosen to come are in RAM and stay there, and nothing else is kept from making room.
    assert_eq!(nemo.store.kept_back(), nemo.chosen.pairs.len());
    assert!(nemo.chosen.pairs.iter().all(|&(up, down)| nemo.store.holds(up) && nemo.slot[up as usize] == NONE && nemo.slot[down as usize] != NONE));
    let shape = nemo.shape.clone();
    let mut got = vec![];
    for s in 0..3 {
        nemo.exec.read(&[ledger::slots_of(&shape, s)], &mut got);
        assert!(got == table(nemo, s), "the GPU's table of stage {s}");
        let mut taken: Vec<u32> = nemo.slot[s * 12..][..12].iter().copied().filter(|&slot| slot != NONE).collect();
        taken.sort_unstable();
        assert!(taken.windows(2).all(|two| two[0] < two[1]), "two in one slot");
        let mut free = nemo.room.free(s);
        free.sort_unstable();
        assert!(taken.iter().all(|slot| free.contains(slot)), "stage {s}: {taken:?} of {free:?}");
        // Where no slot is some row's too, none is ever empty.
        assert!(!nemo.room.all(s).1 || taken == free, "stage {s}: {taken:?} of {free:?}");
        for e in 0..12 {
            let id = (s * 12 + e) as u32;
            let two @ [(up, _), (down, kq)] = stored(&file, &g, &shape, s, e);
            if nemo.slot[id as usize] != NONE {
                let want = packed(two);
                nemo.exec.read(&[Slice { buf: Buf::Experts(s as u8), at: nemo.room.at(s, nemo.slot[id as usize]), bytes: want.len() as u64 }], &mut got);
                assert!(got == want, "stage {s}, expert {e} in VRAM");
            }
            if nemo.store.holds(id) {
                assert!(nemo.store.matrix(id, UP) == up, "stage {s}, expert {e} in RAM");
                match nemo.store.formed(id) {
                    false => assert!(nemo.store.matrix(id, DOWN) == down, "stage {s}, expert {e} in RAM"),
                    true => {
                        let piece = down.len() / (shape.moe.latent / super::hand::together(kq, &shape.moe).expect("a packing that can stand by columns"));
                        let mut want = vec![0; down.len()];
                        down.chunks_exact(piece).zip(want.chunks_exact_mut(piece)).for_each(|(from, to)| if kq == Kq::Mxfp4 { assert!(columns::turn(from, to)) } else { lines::turn(from, to) });
                        assert!(super::hand::turned(&nemo.store, &shape.moe, id) == want, "stage {s}, expert {e} in RAM by columns");
                    }
                }
            }
        }
    }
}

/// Shapes for every product at every length that are not the defaults: `turn` says which.
fn odd(shape: &super::shape::Shape, turn: usize) -> Shapes {
    let others = ["m1", "4x8", "row", "m16a", "1x1", "m3", "16x2", "m8a", "5x3"];
    let of = |(i, m): (usize, super::tune::Matrix)| (0..LENGTHS.len()).map(move |l| Named { weights: m.weights, rows: m.rows, cols: m.cols, lengths: l, shape: others[(i + 2 * l + turn) % others.len()].parse().unwrap() });
    Shapes(super::tune::matrices(shape).into_iter().enumerate().flat_map(of).collect())
}

/// A load with any shapes of its products has the text of the defaults, and so has one that changes between two sets as it runs.
fn any_shapes(twin: bool) {
    let small = Small::new(&format!("shapes-{twin}"), 6);
    let text = tokens(5, 150);
    let mut right = small.open(how(5, 20), (64, 64, 0));
    let want = (read(&mut right, &text, 1), carried(&mut right));
    says_something(&want.0);
    for (turn, scratch) in [(0, 3), (4, 0)] {
        let sets = [odd(&right.shape, turn), odd(&right.shape, turn + 1)];
        assert!(sets[0] != sets[1]);
        let mut nemo = small.open(Opening { twin, shapes: Some(sets.clone()), ..how(5, 20) }, (64, 64, scratch));
        let names: Vec<&str> = nemo.kernels.list.iter().filter(|k| k.name.starts_with("product")).map(|k| k.name.as_str()).collect();
        assert!(["Row", "Many { positions: 3, ahead: false }", "Halves(5, 3)"].iter().all(|shape| names.iter().any(|n| n.ends_with(shape))), "{names:?}");
        for cut in [1, 2, 3, 4, 7, 12, 40, 150] {
            for set in &sets {
                assert_eq!(nemo.sizes.shapes, *set);
                nemo.rewind(0);
                let got = (read(&mut nemo, &text, cut), carried(&mut nemo));
                assert!(got == want, "set {turn}, pieces of {cut}");
                nemo.other_shapes();
            }
        }
    }
}

#[test]
fn any_shapes_have_one_text() {
    any_shapes(true);
}

#[test]
fn any_shapes_have_one_text_on_the_card() {
    if Gpu::of_a_test().is_some() {
        any_shapes(false);
    }
}

/// A tune's session with a small model: every run of three has its time, and both sets one text.
fn a_tunes_session(twin: bool) {
    let small = Small::new(&format!("session-{twin}"), 6);
    let how = Opening { twin, ctx: 700, rows: 256, logits: 4, still: true, ..how(5, 20) };
    let shape = small.open(how.clone(), (64, 64, 0)).shape.clone();
    let mut nemo = small.open(Opening { shapes: Some([Shapes::default(), odd(&shape, 2)]), ..how }, (64, 64, 0));
    let mut seen = vec![];
    let (measured, judged, added) = super::tune::verdict::session(&mut nemo, &tokens(3, 700), 1, &mut |done, of| seen.push((done, of)), &mut |_, _| ()).unwrap().unwrap();
    assert_eq!(nemo.sizes.shapes, Shapes::default(), "the load's own at the end");
    // Of one round there are too few pieces to judge.
    assert_eq!((measured.passes.len(), measured.pieces.len(), judged[1].runs, added), (72, 9, 3, [0, 0]));
    assert!(measured.passes.iter().chain(&measured.pieces).all(|run| run.seconds > 0.0) && seen.last().is_some_and(|s| s.0 == s.1), "{seen:?}");
    assert_eq!((measured.written, measured.read), (60, 376));
    // The card says itself how long it was at work, which is less than the run took.
    let mut spent = |clock: bool| {
        nemo.rewind(0);
        nemo.clock = clock;
        let began = std::time::Instant::now();
        for count in [1, 4, 30] {
            nemo.run(&tokens(9, count), Rows::Last, if count > 4 { Kind::Prompt } else { Kind::Written }, &mut |_| true).unwrap();
            assert!(nemo.worked.is_some_and(|s| s > 0.0 && s < began.elapsed().as_secs_f64()) == (clock && !twin), "{:?}", nemo.worked);
        }
    };
    spent(true);
    spent(false);
}

#[test]
fn a_tunes_session_on_the_twin() {
    a_tunes_session(true);
}

#[test]
fn a_tunes_session_on_the_card() {
    if Gpu::of_a_test().is_some() {
        a_tunes_session(false);
    }
}

#[test]
fn one_text_however_it_is_cut() {
    for top in [6, 100] {
        let small = Small::new(&format!("cut-{top}"), top);
        let text = tokens(1, 150);
        let mut want: Option<(Vec<u32>, Vec<u8>)> = None;
        for pieces in [(4, 4, 0), (64, 64, 0), (4, 4, 3), (64, 64, 48)] {
            let mut nemo = small.open(how(5, 20), pieces);
            for cut in [1, 2, 5, 64, 65, 150] {
                nemo.rewind(0);
                let got = (read(&mut nemo, &text, cut), carried(&mut nemo));
                says_something(&got.0);
                match &want {
                    None => want = Some(got),
                    Some(want) => assert!(*want == got, "top {top}, rounds and chunks of {pieces:?}, pieces of {cut}"),
                }
            }
        }
        // The logits a few rows at a time, and a prompt's last alone.
        let want = want.unwrap().0;
        let mut nemo = small.open(Opening { logits: 7, rows: 32, ..how(5, 20) }, (64, 64, 0));
        assert!(read(&mut nemo, &text[..70], 70) == want[..70 * VOCAB]);
        assert!(bits(&nemo.batch(&text[70..140], Rows::Last).unwrap()) == want[139 * VOCAB..140 * VOCAB]);
        assert!(nemo.batch(&text[140..145], Rows::None).unwrap().is_empty());
        assert!(bits(nemo.step(text[145]).unwrap()) == want[145 * VOCAB..146 * VOCAB]);
        assert_eq!((nemo.pos(), nemo.stats.tokens), (146, 146));
    }
}

#[test]
fn one_text_wherever_the_experts_are() {
    let small = Small::new("placed", 6);
    let text = tokens(2, 150);
    let want = read(&mut small.open(how(12, 40), (64, 64, 0)), &text, 150);
    for slots in [0, 3, 12] {
        for places in [4, 40] {
            for still in [true, false] {
                for (cut, scratch, direct) in [(1, 0, true), (25, 0, true), (25, 1, false), (25, 1, true), (25, 5, false), (25, 5, true)] {
                    small.direct.set(direct);
                    let mut nemo = small.open(Opening { still, ..how(slots, places) }, (4, 8, scratch));
                    assert_eq!(nemo.in_vram(), 3 * slots);
                    let what = format!("{slots} slots a stage, {places} places in RAM, still {still}, pieces of {cut}, scratch for {scratch}, written by the CPU: {direct}");
                    for (part, want) in text.chunks(50).zip(want.chunks(50 * VOCAB)) {
                        assert!(read(&mut nemo, part, cut) == want, "{what}");
                        placed(&mut nemo, &small.path);
                        // The warm-up brought every expert into VRAM or RAM, and where RAM has a place for each none is ever gone.
                        assert!(places < 36 || (0..36).all(|id| nemo.slot[id as usize] != NONE || nemo.store.holds(id)), "{what}: an expert is in neither");
                    }
                    let s = &nemo.stats;
                    assert_eq!((s.moves > 0, s.from_vram + s.from_ram + s.from_ssd), (!still && slots == 3, 150 * 9), "{what}: {} moved", s.moves);
                    assert_eq!((s.from_vram > 0, s.from_ssd > 0), (slots > 0, places == 4 && slots < 12), "{what}");
                }
            }
        }
    }
}

/// Copies and helpings that are done some calls after they were given, past each other, on a twin that wipes what may no longer be
/// read: with a place written too soon, or a helping before its expert is there, the text would be another.
#[test]
fn copies_and_helpings_that_take_their_time() {
    let small = Small::new("late", 6);
    let text = tokens(5, 120);
    let mut want = small.open(how(12, 40), (64, 64, 0));
    let want = (read(&mut want, &text, 120), carried(&mut want));
    for seed in 1..=48 {
        super::twin::LATE.set(seed);
        small.direct.set(seed > 24);
        let i = seed as usize;
        let (slots, places, scratch, chunk) = ([0, 3, 7, 12][i % 4], [4, 6, 40][i % 3], [1, 2, 3, 48][i / 2 % 4], [1, 4, 8, 64][i / 3 % 4]);
        let mut nemo = small.open(how(slots, places), (8, chunk, scratch));
        let cut = [2, 9, 40, 120][i / 5 % 4];
        let got = (read(&mut nemo, &text, cut), carried(&mut nemo));
        assert!(got == want, "seed {seed}: {slots} slots, {places} places, scratch for {scratch}, chunks of {chunk}, pieces of {cut}");
        counted(&nemo);
    }
    super::twin::LATE.set(0);
}

/// Long runs of 4 to 16 positions in turns of four, with last turns of every length: the logits, the picks and the state of a text read
/// token by token, wherever the experts lie, whose copies and helpings take their time or none.
fn in_turns_of_four(small: &Small, twin: bool, seeds: &[u64]) {
    let text = tokens(17, 90);
    let mut right = small.open(how(12, 40), (64, 64, 0));
    let mut want = vec![];
    for &token in &text {
        want.push((bits(right.step(token).unwrap()), right.routed.clone(), carried(&mut right)));
    }
    for (i, &seed) in seeds.iter().enumerate() {
        for (k, long) in [4, 8, 12, 16].into_iter().enumerate() {
            super::twin::LATE.set(seed);
            let (slots, places, scratch) = ([0, 3, 12][(i + k) % 3], [4, 7, 40][(i + k / 2) % 3], [48, 3, 1][(i + 2 * k) % 3]);
            small.direct.set((i + k) % 2 == 0);
            let mut nemo = small.in_turns(Opening { rows: long, twin, ..how(slots, places) }, (4, 4, scratch), 4).unwrap();
            assert_eq!((nemo.sizes.rows, nemo.sizes.long), (4, long));
            super::twin::LATE.set(0);
            let what = format!("seed {seed}, runs of {long}, {slots} slots, {places} places, scratch for {scratch}");
            for cut in [long, long - 3, long - 1, 7, 90] {
                nemo.rewind(0);
                for piece in text.chunks(cut) {
                    let at = nemo.pos();
                    let rows = bits(&nemo.batch(piece, if at % 3 == 1 { Rows::Last } else { Rows::All }).unwrap());
                    let end = nemo.pos();
                    let first = end - rows.len() / VOCAB;
                    assert!(rows.chunks(VOCAB).zip(&want[first..end]).all(|(got, want)| got == want.0), "{what}, pieces of {cut}: the logits from {first} to {end}");
                    let ran = nemo.routed.len() / 9;
                    assert!(nemo.routed.chunks(9).zip(&want[end - ran..end]).all(|(got, want)| got == want.1), "{what}, pieces of {cut}: the picks up to {end}");
                    assert!(carried(&mut nemo) == want[end - 1].2, "{what}, pieces of {cut}: the state behind {end}");
                }
            }
            placed(&mut nemo, &small.path);
        }
    }
}

#[test]
fn a_run_in_turns() {
    in_turns_of_four(&Small::new("in-turns", 6), true, &[0, 0, 0, 1, 2, 3]);
    in_turns_of_four(&Small::new("in-turns-whole", 100), true, &[4]);
}

#[test]
fn a_run_in_turns_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_some() {
        in_turns_of_four(&Small::new("card-in-turns", 6), false, &[0, 0, 0]);
    }
}

/// An expert that only the run's third turn picks cannot be computed: the turns before it have written the state's next copy by then, in
/// this stage's blocks and all before it, and the text stands where it was.
fn fails_in_its_third_turn(small: &Small, twin: bool) {
    let (whole, g) = (std::fs::read(&small.path).unwrap(), gguf::read(&small.path).unwrap());
    let text = tokens(18, 60);
    let mut right = small.open(how(12, 40), (64, 64, 0));
    let want = read(&mut right, &text, 60);
    right.rewind(0);
    read(&mut right, &text[..60], 60);
    let picks = right.routed.clone();
    let mut failed = 0;
    for s in 0..3 {
        let picked = |rows: std::ops::Range<usize>, e: u32| rows.into_iter().any(|row| picks[(row * 3 + s) * 3..][..3].contains(&e));
        // Behind a first piece, whose picks spare the expert too.
        let Some((at, e)) = (0..40).flat_map(|at| (0..12).map(move |e| (at, e))).find(|&(at, e)| at % 7 == 5 && !picked(0..at + 8, e) && picked(at + 8..at + 12, e)) else { continue };
        let mut file = whole.clone();
        file[g.tensors[&format!("blk.{}.ffn_up_exps.weight", [2, 3, 5][s])].offset as usize + e as usize * 34_816] = 1;
        std::fs::write(&small.path, &file).unwrap();
        let mut nemo = small.in_turns(Opening { rows: 16, twin, still: true, ..how(0, 40) }, (4, 4, 3), 4).unwrap();
        nemo.batch(&text[..at], Rows::None).unwrap();
        let state = carried(&mut nemo);
        // On its way over the link, and by the processor that was to compute it.
        for few in [0, usize::MAX] {
            super::hand::FEW.set(Some(few));
            let e = nemo.batch(&text[at..at + 15], Rows::Last).unwrap_err().to_string();
            assert!(e.contains(&format!("stage {s}, expert")) && e.contains("exponent byte 1"), "{e}");
            assert!((nemo.pos(), nemo.stats.tokens) == (at, at) && carried(&mut nemo) == state, "the text before stands");
            counted(&nemo);
        }
        super::hand::FEW.set(None);
        // The two turns before it are a good run.
        assert!(bits(&nemo.batch(&text[at..at + 8], Rows::All).unwrap()) == want[at * VOCAB..(at + 8) * VOCAB]);
        failed += 1;
    }
    std::fs::write(&small.path, &whole).unwrap();
    assert!(failed > 0, "no expert that a third turn alone picks");
}

#[test]
fn a_run_that_fails_in_its_third_turn() {
    fails_in_its_third_turn(&Small::new("third-turn", 6), true);
    if crate::gpu::Gpu::of_a_test().is_some() {
        fails_in_its_third_turn(&Small::new("card-third-turn", 6), false);
    }
}

/// A run told to stop before any of its stages leaves the text where it was, and what follows is what would have followed.
fn told_to_stop(small: &Small, twin: bool) {
    let text = tokens(19, 60);
    let want = read(&mut small.open(how(12, 40), (64, 64, 0)), &text, 60);
    // In turns, in a turn, and with the CPU's experts.
    for scratch in [3, 48, 0] {
        let mut nemo = small.in_turns(Opening { rows: 20, twin, ..how(3, 6) }, (4, 4, scratch), [4, 32][scratch / 48]).unwrap();
        nemo.batch(&text[..9], Rows::None).unwrap();
        let state = carried(&mut nemo);
        for stage in 0..3 {
            let mut shares = vec![];
            let e = nemo.batch_while(&text[9..29], Rows::Last, &mut |share| {
                shares.push(share);
                shares.len() <= stage
            });
            assert_eq!((e.unwrap_err().kind(), &shares[..]), (io::ErrorKind::Interrupted, &[0.0, 1.0 / 3.0, 2.0 / 3.0][..=stage]));
            assert!((nemo.pos(), nemo.stats.tokens) == (9, 9) && carried(&mut nemo) == state, "the text before stands");
            counted(&nemo);
        }
        // Of two runs the first stands.
        let mut asked = 0;
        nemo.batch_while(&text[9..45], Rows::Last, &mut |_| { asked += 1; asked < 5 }).unwrap_err();
        assert_eq!(nemo.pos(), 29);
        assert!(bits(&nemo.batch(&text[29..45], Rows::All).unwrap()) == want[29 * VOCAB..45 * VOCAB]);
        placed(&mut nemo, &small.path);
    }
}

#[test]
fn a_run_told_to_stop() {
    told_to_stop(&Small::new("stop", 6), true);
    if crate::gpu::Gpu::of_a_test().is_some() {
        told_to_stop(&Small::new("card-stop", 6), false);
    }
}

#[test]
fn going_back_to_every_position() {
    let small = Small::new("back", 6);
    let text = tokens(3, 60);
    let mut nemo = small.open(how(3, 20), (4, 8, 3));
    let want = read(&mut nemo, &text, 60);
    assert_eq!((nemo.goes_on_from(59), nemo.goes_on_from(60), nemo.goes_on_from(90)), (0, 60, 60));
    let mut went = std::collections::BTreeSet::new();
    let mut next = any(4, 9);
    for turn in 0..2 {
        for pos in (turn..=60).rev().step_by(2) {
            let to = nemo.goes_on_from(pos);
            assert!(to <= pos);
            assert_eq!((nemo.rewind(pos), nemo.pos()), (to, to));
            went.insert(to);
            // On from there: some pieces of a prompt, some tokens written.
            while nemo.pos() < 60 {
                let at = nemo.pos();
                let count = (1 + next() as usize).min(60 - at);
                let got = read(&mut nemo, &text[at..at + count], if next() < 4 { 1 } else { 9 });
                assert!(got == want[at * VOCAB..][..got.len()], "turn {turn}, back to {pos}, which is {to}: rows from {at}");
            }
        }
    }
    assert!(went.len() > 15, "{went:?}");
    // The one run before costs nothing: another copy of the state.
    nemo.rewind(0);
    nemo.batch(&text[..20], Rows::None).unwrap();
    nemo.step(text[20]).unwrap();
    assert_eq!((nemo.goes_on_from(19), nemo.goes_on_from(20)), (0, 20));
    assert_eq!(nemo.rewind(20), 20);
    assert_eq!(nemo.goes_on_from(19), 0, "the run before that one is gone");
    assert!(read(&mut nemo, &text[20..40], 20) == want[20 * VOCAB..40 * VOCAB]);
}

/// A text read in pieces of `cut` tokens is taken back to every place of its last run and goes on with other tokens: it is a text
/// that never went there. Behind a short run every place is a copy of the state, behind a longer one its beginning is.
fn back_inside_the_last_run(small: &Small, how: Opening, scratch: usize) {
    let (text, other) = (tokens(20, 100), tokens(21, 9));
    let mut right = small.open(self::how(12, 40), (64, 64, 0));
    let mut nemo = small.open(how, (4, 8, scratch));
    for cut in [1, 2, 3, 4, 5, 6, 46] {
        let begins = cut * 12usize.div_ceil(cut);
        for stand in 0..=cut {
            let what = format!("{stand} of a run of {cut}");
            nemo.rewind(0);
            read(&mut nemo, &text[..begins], cut);
            let first = nemo.copy;
            read(&mut nemo, &text[begins..begins + cut], cut);
            // The place, and one before it once more where there is one.
            let mut to = if stand == cut || cut < COPIES { begins + stand } else { begins };
            for back in [begins + stand, begins + stand - (stand % 2)] {
                to = to.min(back);
                assert_eq!((nemo.goes_on_from(back), nemo.rewind(back), nemo.pos()), (to, to, to), "{what}");
                assert_eq!(Some(nemo.copy), copy_behind(first, cut, to - begins), "{what}: nothing was written");
                if cut >= COPIES {
                    break;
                }
            }
            let got = (read(&mut nemo, &other, 1 + stand % 5), carried(&mut nemo));
            right.rewind(0);
            let whole = read(&mut right, &[&text[..to], &other].concat(), 160);
            assert!(got.0 == whole[to * VOCAB..], "{what}: the logits behind it");
            assert!(got.1 == carried(&mut right), "{what}: the state behind it");
        }
    }
}

/// Runs of which only the first tokens are the text's, and the others are not: the text and its counts are those tokens' alone.
fn only_the_first_stand(small: &Small, how: Opening, scratch: usize) {
    let text = tokens(22, 60);
    let mut right = small.open(self::how(12, 40), (64, 64, 0));
    let want = read(&mut right, &text, 60);
    let mut nemo = small.open(how, (4, 8, scratch));
    let mut runs = (1..COPIES).flat_map(|count| (1..=count).map(move |stand| (count, stand))).cycle();
    while nemo.pos() < 60 {
        let ((count, stand), at, copy) = (runs.next().unwrap(), nemo.pos(), nemo.copy);
        let stand = stand.min(60 - at);
        let run: Vec<u32> = (0..count).map(|i| if i < stand { text[at + i] } else { (text[(at + i) % 60] + 1) % VOCAB as u32 }).collect();
        nemo.run(&run, Rows::All, Kind::Written, &mut |_| true).unwrap();
        assert_eq!((nemo.pos(), nemo.copy), (at, copy), "a run moves nothing");
        assert!(bits(nemo.logits(0..stand)) == want[at * VOCAB..][..stand * VOCAB], "{stand} of {count} at {at}");
        nemo.ends(count, stand, Kind::Written).unwrap();
        assert_eq!((nemo.pos(), nemo.stats.tokens, nemo.routed.len()), (at + stand, at + stand, 9 * stand));
        assert_eq!((nemo.goes_on_from(at), nemo.goes_on_from(at + stand - 1)), (at, at + stand - 1));
    }
    assert!(carried(&mut nemo) == carried(&mut right), "the state");
    placed(&mut nemo, &small.path);
}

/// Runs of every length, whole or in part the text's, reads that fail, pinned places and steps back of every kind, in any order:
/// behind each the text has the state of a text read token by token up to there, and it can go back to every place whose state
/// a copy must still hold.
fn cut_back_in_any_order(small: &Small, how: Opening, scratch: usize, turns: usize) {
    let text = tokens(23, 90);
    let mut right = small.open(self::how(12, 40), (64, 64, 0));
    let (mut states, mut want) = (vec![carried(&mut right)], vec![]);
    for &token in &text {
        want.extend(bits(&right.step(token).unwrap()));
        states.push(carried(&mut right));
    }
    let whole = std::fs::read(&small.path).unwrap();
    let short = gguf::read(&small.path).unwrap().tensors["blk.5.ffn_up_exps.weight"].offset;
    let mut file = std::fs::OpenOptions::new().write(true).open(&small.path).unwrap();
    let mut nemo = small.open(how, (4, 8, scratch));
    let mut next = any(24, 1 << 20);
    let mut below = |n: usize| next() as usize % n;
    // The places that the copies hold, by the positions run since; and how often each kind of turn came.
    let (mut near, mut came) = (vec![0], [0; 5]);
    for turn in 0..turns {
        let at = nemo.pos();
        let kind = if at > 78 { 4 } else { [0, 0, 0, 1, 1, 2, 3, 4, 4][below(9)] };
        let mut what = format!("turn {turn}, kind {kind}, at {at}");
        match kind {
            // A run of which some tokens stand.
            0 => {
                let count = 1 + below(COPIES - 1);
                let stand = 1 + below(count);
                let run: Vec<u32> = (0..count).map(|i| if i < stand { text[at + i] } else { (text[at + i] + 1) % VOCAB as u32 }).collect();
                nemo.run(&run, Rows::All, Kind::Written, &mut |_| true).unwrap();
                assert!(bits(nemo.logits(0..stand)) == want[at * VOCAB..][..stand * VOCAB], "{what}");
                nemo.ends(count, stand, Kind::Written).unwrap();
                near = (at..=at + stand).collect();
            }
            // Some of a prompt; and the same while the drive has lost the last stage's experts.
            1 | 2 => {
                let count = 1 + below(11);
                if kind == 2 {
                    file.set_len(short).unwrap();
                }
                let done = nemo.batch(&text[at..at + count], if below(2) == 0 { Rows::All } else { Rows::None });
                if kind == 2 {
                    file.seek(io::SeekFrom::Start(short)).unwrap();
                    file.write_all(&whole[short as usize..]).unwrap();
                }
                match done {
                    Ok(rows) => {
                        assert!(bits(&rows) == want[at * VOCAB..][..rows.len()], "{what}");
                        near = if count < COPIES { (at..=at + count).collect() } else { vec![at, at + count] };
                    }
                    Err(_) => {
                        assert_eq!((kind, nemo.pos()), (2, at), "{what}");
                        near = vec![at];
                        came[3] += 1;
                    }
                }
            }
            3 => nemo.pin([Stay::Start, Stay::Branch][below(2)]),
            // Back: mostly inside the last run, often to where it began.
            _ => {
                let to = if at > 78 { below(20) } else { [near[0], near[below(near.len())], at.saturating_sub(below(7)), below(at + 1)][below(4)] };
                let went = nemo.goes_on_from(to);
                assert!(went <= to && near.iter().all(|&n| n > to || n <= went), "{what}: back to {to} is {went}, with copies of {near:?}");
                assert_eq!((nemo.rewind(to), nemo.pos()), (went, went), "{what}");
                what += &format!(", back to {to}, which is {went}");
                if near.contains(&went) { near.retain(|&n| n <= went) } else { near = vec![went] }
            }
        }
        came[if kind == 4 { 4 } else { kind.min(2) }] += 1;
        assert!(carried(&mut nemo) == states[nemo.pos()], "{what}: the state");
    }
    assert!(came.iter().all(|&n| n > turns / 40), "{came:?}");
    placed(&mut nemo, &small.path);
}

#[test]
fn runs_cut_back_in_any_order() {
    let small = Small::new("any-order", 6);
    [0, 3].into_iter().for_each(|scratch| cut_back_in_any_order(&small, how(3, 5), scratch, 600));
}

#[test]
fn runs_cut_back_in_any_order_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    let small = Small::new("card-any-order", 6);
    [0, 3].into_iter().for_each(|scratch| cut_back_in_any_order(&small, Opening { twin: false, ..how(3, 5) }, scratch, 300));
}

#[test]
fn a_run_cut_back() {
    let small = Small::new("cut-back", 6);
    for scratch in [0, 3] {
        back_inside_the_last_run(&small, how(3, 20), scratch);
        only_the_first_stand(&small, how(3, 20), scratch);
    }
}

#[test]
fn a_run_cut_back_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    let small = Small::new("card-cut-back", 6);
    for scratch in [0, 3] {
        back_inside_the_last_run(&small, Opening { twin: false, ..how(3, 20) }, scratch);
        only_the_first_stand(&small, Opening { twin: false, ..how(3, 20) }, scratch);
    }
}

/// A reply as a server writes it: `first`, then what `sampler` says behind each token, `count` tokens in all; the tokens, the bits of
/// the logits behind each, and the state it ends in. `run` gives the drafts behind a token of the reply so far, or none for `write`'s own.
fn reply(nemo: &mut Nemo, mut sampler: Sampler, first: u32, count: usize, run: &mut dyn FnMut(usize) -> Option<Vec<u32>>) -> (Vec<u32>, Vec<u32>, Vec<u8>) {
    let (mut said, mut rows, mut next) = (vec![], vec![], first);
    while said.len() < count {
        let (token, drafts, at) = (next, run(said.len()), nemo.pos());
        let mut pick = |row: Row| {
            said.push(next);
            rows.extend(bits(row.logits));
            next = sampler.pick_row(row).0;
            (next, said.len() < count)
        };
        match drafts {
            Some(drafts) => nemo.check(&[&[token], &drafts[..]].concat(), &mut pick).unwrap(),
            None => nemo.write(token, &mut pick).unwrap(),
        }
        assert_eq!((nemo.pos() - at, nemo.stats.tokens), (nemo.routed.len() / 9, said.len()));
    }
    (said, rows, carried(nemo))
}

/// Drafts that are the text in all, up to the first, second or third of them, or not at all, behind prompts read in pieces of 4, 5,
/// 6 and 1,024 positions: the tokens, the logits' bits and the state are those of a token at a time, the likeliest ones and drawn.
fn drafts_by_force(small: &Small, how: Opening) {
    let how = Opening { ctx: 1120, rows: 1024, logits: 4, ..how };
    let (mut one, mut nemo) = (small.open(how.clone(), (4, 8, 0)), small.open(how, (4, 8, 0)));
    (one.lookup, nemo.lookup) = (None, None);
    let mut next = any(31, 1 << 16);
    for (turn, piece) in [4, 5, 6, 1024].into_iter().enumerate() {
        let prompt = tokens(30 + turn as u64, if piece == 1024 { 1030 } else { 23 });
        for drawn in [None, Some(1.0)] {
            let sampler = || Sampler::new(drawn, drawn.map(|_| 0.95), drawn.map(|_| 20), 7 + turn as u64);
            for m in [&mut one, &mut nemo] {
                m.rewind(0);
                prompt.chunks(piece).for_each(|piece| drop(m.batch(piece, Rows::Last).unwrap()));
                (m.stats, m.drafted) = Default::default();
            }
            let want = reply(&mut one, sampler(), 3, 80, &mut |_| Some(vec![]));
            assert_eq!(one.drafted, Drafted { passes: 80, made: 0, kept: 0 });
            let mut right = vec![];
            let got = reply(&mut nemo, sampler(), 3, 80, &mut |at| {
                let made = (1 + next() as usize % 3).min(80 - at);
                let wrong = next() as usize % 5; // the first that is; from 3 on none
                right.push(wrong.min(made).min(79 - at));
                Some((1..=made).map(|i| (want.0.get(at + i).unwrap_or(&0) + (i > wrong) as u32) % VOCAB as u32).collect())
            });
            assert!(got.0 == want.0, "pieces of {piece}: the tokens");
            assert!(got.1 == want.1, "pieces of {piece}: the logits");
            assert!(got.2 == want.2, "pieces of {piece}: the state");
            assert!((0..=3).all(|n| right.contains(&n)), "{right:?}");
            assert_eq!((nemo.drafted.passes, nemo.drafted.kept), (right.len(), right.iter().sum::<usize>()));
            says_something(&got.1);
        }
    }
    // On from there, a piece of a prompt and back inside the last pass.
    let more = tokens(39, 9);
    let to = nemo.pos() - 1;
    assert_eq!((nemo.rewind(to), one.rewind(to)), (to, to));
    assert!(read(&mut nemo, &more, 9) == read(&mut one, &more, 1));
    placed(&mut nemo, &small.path);
}

/// Copies out of a text that comes again, in part changed: the same reply as without them, and most of it from them.
fn copied_drafts(small: &Small, how: Opening) {
    let how = Opening { ctx: 400, rows: 64, logits: 4, ..how };
    // (Of words alone: three of the small vocabulary's 64 tokens are a picture's marks, which are no part of a copy.)
    let again: Vec<u32> = tokens(33, 60).into_iter().map(|t| if t < 14 { t + 20 } else { t }).collect();
    let prompt = [&again[..], &again[..12]].concat();
    let mut said = [false, true].map(|copies| {
        let mut nemo = small.open(how.clone(), (4, 8, 0));
        nemo.lookup = nemo.lookup.filter(|_| copies);
        nemo.batch(&prompt, Rows::Last).unwrap();
        (nemo.stats, nemo.drafted) = Default::default();
        // The reply says the text again but for a token of eleven, whatever the logits are, so the bits are what is compared.
        let (mut rows, mut at) = (vec![], 12);
        let of = |at: usize| if at % 11 == 0 { 1 } else { again[at % 60] };
        while at < 212 {
            let here = at;
            nemo.write(of(here), &mut |row| {
                rows.extend(bits(row.logits));
                at += 1;
                (of(at), at < 212)
            })
            .unwrap();
        }
        (rows, carried(&mut nemo), nemo.drafted, nemo.stats.tokens)
    });
    let [(rows, state, none, _), (same, there, some, tokens)] = &mut said;
    assert!(rows == same && state == there && *tokens == 200);
    assert_eq!((none.passes, none.made), (200, 0));
    assert!(some.kept > 80 && some.made > some.kept && some.passes + some.kept == 200, "{some:?}");
}

/// The file ends before the last stage's experts while each pass runs: a pass whose drafts alone need one writes its token all the
/// same, and one whose token does leaves the text as it was and asks for nothing.
fn drafts_whose_reads_fail(small: &Small, how: Opening) {
    let (text, whole) = (tokens(34, 150), std::fs::read(&small.path).unwrap());
    let want = read(&mut small.open(self::how(12, 40), (64, 64, 0)), &text, 150);
    let mut nemo = small.open(how, (4, 8, 0));
    let short = gguf::read(&small.path).unwrap().tensors["blk.5.ffn_up_exps.weight"].offset;
    let mut file = std::fs::OpenOptions::new().write(true).open(&small.path).unwrap();
    let (mut alone, mut failed) = (0, 0);
    while nemo.pos() < 146 {
        let (at, state) = (nemo.pos(), carried(&mut nemo));
        let mut asked = 0;
        let pass = |nemo: &mut Nemo, asked: &mut usize| {
            nemo.check(&text[at..at + 4], &mut |row| {
                assert!(bits(row.logits) == want[(at + *asked) * VOCAB..][..VOCAB], "position {}", at + *asked);
                *asked += 1;
                (text[at + *asked], true)
            })
        };
        file.set_len(short).unwrap();
        let (made, done) = (nemo.drafted.made, pass(&mut nemo, &mut asked));
        file.seek(io::SeekFrom::Start(short)).unwrap();
        file.write_all(&whole[short as usize..]).unwrap();
        if done.is_ok() {
            alone += (nemo.drafted.made == made) as usize;
        } else {
            assert!((asked, nemo.pos()) == (0, at) && carried(&mut nemo) == state, "the text before stands");
            failed += 1;
            pass(&mut nemo, &mut asked).unwrap();
            assert_eq!(asked, 4);
        }
        assert_eq!((nemo.pos(), nemo.stats.tokens), (at + asked, at + asked));
    }
    assert!(alone > 3 && failed > 3, "{alone} passes went on without their drafts, {failed} failed");
    placed(&mut nemo, &small.path);
}

/// Replies whose next token is anybody's (drawn, a server's own, a copy) and which end anywhere, at the context's end too, by
/// `write` with its copies and by `check` with drafts right and wrong, while the drive fails now and then, for two passes in a row;
/// between them steps back and pieces of prompts. Behind every pass the logits, the picks and the state are those of the tokens
/// read by a model that holds every expert, and only the experts of the tokens that stand count as used or come into VRAM.
fn replies_in_any_order(small: &Small, how: Opening, seed: u64, turns: usize) {
    let how = Opening { rows: 48, logits: 4, ..how };
    let whole = std::fs::read(&small.path).unwrap();
    let short = gguf::read(&small.path).unwrap().tensors["blk.5.ffn_up_exps.weight"].offset;
    let mut file = std::fs::OpenOptions::new().write(true).open(&small.path).unwrap();
    let (mut right, mut nemo) = (small.open(self::how(12, 40), (64, 64, 0)), small.open(how, (4, 8, 0)));
    let mut next = any(seed, 1 << 20);
    let mut below = |n: usize| next() as usize % n;
    let mut uses = nemo.recent.clone();
    let mut text: Vec<u32> = vec![];
    // Passes that failed, those of them twice, replies at the context's end; and all passes, drafts made and kept.
    let (mut failed, mut twice, mut full, mut all) = (0, 0, 0, Drafted::default());
    for turn in 0..turns {
        let what = format!("seed {seed}, turn {turn}, at {}", text.len());
        if text.len() == 160 || below(5) == 0 {
            full += (text.len() == 160) as usize;
            let to = nemo.rewind([text.len().saturating_sub(below(6)), below(text.len() + 1), below(30)][below(3)]);
            text.truncate(to);
            assert!(carried(&mut nemo) == { let to = right.rewind(to); right.batch(&text[to..], Rows::None).unwrap(); carried(&mut right) }, "{what}: back");
        }
        if text.len() < 20 || below(4) == 0 {
            let more: Vec<u32> = (0..(1 + below(12)).min(160 - text.len())).map(|_| below(VOCAB) as u32).collect();
            nemo.batch(&more, Rows::Last).unwrap();
            uses.tokens(more.len(), 3, 3, 12, &nemo.routed);
            text.extend(more);
            continue;
        }
        // What the reply says, whatever its logits are: mostly what the text said before.
        let (mut reply, mut from) = (text.clone(), below(text.len()));
        for _ in 0..(1 + below(24)).min(160 - text.len()) {
            from = if below(9) == 0 { below(reply.len()) } else { from };
            reply.push(if below(12) == 0 { below(VOCAB) as u32 } else { reply[from] });
            from += 1;
        }
        while text.len() < reply.len() {
            let at = text.len();
            let drafts: Vec<u32> = (at + 1..reply.len().min(at + 1 + below(4))).map(|i| (reply[i] + (below(5) == 0) as u32) % VOCAB as u32).collect();
            let (forced, stop, breaks) = (below(2) == 0, at + 1 + below(9), below(4) == 0);
            let mut rows = vec![];
            let mut pass = |nemo: &mut Nemo| {
                let mut pick = |row: Row| {
                    rows.push(bits(row.logits));
                    let i = at + rows.len();
                    (reply.get(i).copied().unwrap_or(0), i < reply.len() && i != stop)
                };
                match forced {
                    true => nemo.check(&[&reply[at..=at], &drafts[..]].concat(), &mut pick),
                    false => nemo.write(reply[at], &mut pick),
                }
            };
            let (state, before, chosen) = (carried(&mut nemo), nemo.drafted, nemo.chosen.pairs.clone());
            if breaks {
                file.set_len(short).unwrap();
            }
            let mut done = pass(&mut nemo);
            if breaks && done.is_err() {
                failed += 1;
                if below(2) == 0 {
                    done = pass(&mut nemo);
                    twice += done.is_err() as usize;
                }
            }
            if breaks {
                file.seek(io::SeekFrom::Start(short)).unwrap();
                file.write_all(&whole[short as usize..]).unwrap();
            }
            if done.is_err() {
                assert!(breaks && nemo.pos() == at && nemo.drafted == before && carried(&mut nemo) == state && nemo.recent.same(&uses), "{what}: the text before stands");
                pass(&mut nemo).unwrap();
            }
            let stand = rows.len();
            text.extend(&reply[at..at + stand]);
            uses.tokens(stand, 3, 3, 12, &nemo.routed);
            assert_eq!((nemo.pos(), nemo.routed.len(), nemo.drafted.passes), (text.len(), 9 * stand, before.passes + 1), "{what}");
            assert_eq!(nemo.drafted.kept, before.kept + stand - 1, "{what}");
            assert!(nemo.recent.same(&uses), "{what}: the uses");
            assert!(nemo.lookup.as_ref().is_none_or(|l| l.before(usize::MAX) == text), "{what}: the text that copies are taken from");
            let picked: Vec<u32> = nemo.routed.iter().enumerate().map(|(i, &e)| (i / 3 % 3 * 12) as u32 + e).collect();
            assert!(nemo.chosen.pairs == chosen || nemo.chosen.pairs.iter().all(|(up, _)| picked.contains(up)), "{what}: one comes that no token picked");
            let to = right.rewind(at);
            let want = bits(&right.batch(&text[to..], Rows::All).unwrap());
            assert!(rows.concat() == want[(at - to) * VOCAB..], "{what}: the logits behind {stand} tokens from {at}");
            assert!(nemo.routed == right.routed[(at - to) * 9..], "{what}: the picks");
            assert!(carried(&mut nemo) == carried(&mut right), "{what}: the state");
        }
        if turn % 10 == 9 {
            placed(&mut nemo, &small.path);
        }
        all = nemo.drafted;
    }
    placed(&mut nemo, &small.path);
    println!("seed {seed}: {all:?}, {failed} failed, {twice} twice, {full} times at the end, {} moved", nemo.stats.moves);
    assert!(all.kept > all.passes / 4 && all.made > all.kept && failed > 3 && twice > 0 && full > 0 && nemo.stats.moves > 0, "{all:?}, {failed}, {twice}, {full}");
}

/// A trade behind a pass whose tokens were given out fails, by a read that nobody waited for: the error is told, the text has gone
/// on by the tokens that stand, and the next pass goes on from there.
fn trades_that_fail(small: &Small, how: Opening) {
    let mut next = any(41, 1 << 16);
    let text: Vec<u32> = (0..150).map(|i| (i / 10 * 7 % VOCAB as u32 + next() % 3) % VOCAB as u32).collect();
    let mut right = small.open(self::how(12, 40), (64, 64, 0));
    let (want, states): (Vec<Vec<u32>>, Vec<Vec<u8>>) = text.iter().map(|&token| (bits(right.step(token).unwrap()), carried(&mut right))).unzip();
    let whole = std::fs::read(&small.path).unwrap();
    let short = gguf::read(&small.path).unwrap().tensors["blk.5.ffn_up_exps.weight"].offset;
    let mut file = std::fs::OpenOptions::new().write(true).open(&small.path).unwrap();
    let (mut nemo, mut failed) = (small.open(how, (4, 8, 0)), 0);
    while nemo.pos() < 140 {
        let at = nemo.pos();
        let mut asked = 0;
        nemo.run(&text[at..at + 4], Rows::All, Kind::Written, &mut |_| true).unwrap();
        nemo.exec.ended();
        assert!(bits(nemo.logits(0..4)) == want[at..at + 4].concat(), "position {at}");
        if let Some(gone) = (24..36).find(|&id| !nemo.store.holds(id) && nemo.slot[id as usize] == NONE) {
            file.set_len(short).unwrap();
            nemo.store.prefetch(&[gone]).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(5));
            file.seek(io::SeekFrom::Start(short)).unwrap();
            file.write_all(&whole[short as usize..]).unwrap();
            asked = 1;
        }
        let done = nemo.ends(4, 3, Kind::Written);
        assert!(done.is_ok() || asked == 1);
        failed += done.is_err() as usize;
        assert_eq!((nemo.pos(), nemo.routed.len()), (at + 3, 27));
        // The report of a read that no trade came upon would else end the next run.
        while nemo.store.look().is_err() {}
        assert!(carried(&mut nemo) == states[at + 2], "the state behind position {at}");
    }
    assert!(failed > 1, "{failed} failed");
    placed(&mut nemo, &small.path);
}

#[test]
fn a_trade_that_fails_takes_no_token_back() {
    let small = Small::new("trade-fails", 6);
    trades_that_fail(&small, how(4, 9));
    if crate::gpu::Gpu::of_a_test().is_some() {
        trades_that_fail(&small, Opening { twin: false, ..how(4, 9) });
    }
}

#[test]
fn replies_that_go_any_way() {
    for (seed, (top, slots, places)) in [(6, 3, 5), (30, 5, 9)].into_iter().enumerate() {
        replies_in_any_order(&Small::new(&format!("replies-{top}"), top), how(slots, places), 300 + seed as u64, 120);
    }
}

#[test]
fn replies_that_go_any_way_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    for (seed, (top, slots, places)) in [(30, 3, 14)].into_iter().enumerate() {
        replies_in_any_order(&Small::new(&format!("card-replies-{top}"), top), Opening { twin: false, ..how(slots, places) }, 310 + seed as u64, 120);
    }
}

#[test]
fn drafts_leave_the_text_as_it_is() {
    for top in [6, 1100] {
        let small = Small::new(&format!("drafts-{top}"), top);
        drafts_by_force(&small, how(3, 7));
        copied_drafts(&small, how(3, 20));
    }
    drafts_whose_reads_fail(&Small::new("drafts-fail", 6), how(3, 14));
}

#[test]
fn drafts_leave_the_text_as_it_is_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    let small = Small::new("card-drafts", 6);
    drafts_by_force(&small, Opening { twin: false, ..how(3, 7) });
    copied_drafts(&small, Opening { twin: false, ..how(3, 20) });
    drafts_whose_reads_fail(&small, Opening { twin: false, ..how(3, 14) });
}

#[test]
fn pinned_places_stay() {
    let small = Small::new("pinned", 6);
    let text = tokens(6, 150);
    let mut nemo = small.open(how(3, 20), (64, 64, 0));
    let want = read(&mut nemo, &text, 150);
    nemo.rewind(0);
    nemo.batch(&text[..3], Rows::None).unwrap();
    nemo.pin(Stay::Start);
    for piece in text[3..].chunks(5) {
        nemo.batch(piece, Rows::Last).unwrap();
    }
    assert_eq!((nemo.pos(), nemo.goes_on_from(7)), (150, 3));
    assert_eq!((nemo.goes_on_from(149), nemo.goes_on_from(147)), (149, 143), "inside the last prompt, and the end of the last but two");
    assert_eq!(nemo.rewind(4), 3);
    assert!(read(&mut nemo, &text[3..], 147) == want[3 * VOCAB..]);
    // Gone with the text behind which it stood.
    nemo.rewind(2);
    assert_eq!(nemo.pos(), 0);
    nemo.batch(&text[..9], Rows::None).unwrap();
    assert_eq!(nemo.goes_on_from(5), 0);
}

/// Checkpoints inside a long prompt, a piece a call as a server reads it.
#[test]
fn places_inside_a_long_prompt() {
    let small = Small::new("long", 100);
    let text = tokens(7, 5000);
    let mut nemo = small.open(Opening { ctx: 5000, rows: 1024, logits: 1, ..how(12, 20) }, (64, 128, 3));
    let last = nemo.batch(&text, Rows::Last).unwrap();
    nemo.places.last = None;
    assert_eq!([4095, 4096, 4999, 5000].map(|at| nemo.goes_on_from(at)), [0, 4096, 4096, 5000]);
    assert_eq!(nemo.rewind(4999), 4096);
    assert!(bits(&nemo.batch(&text[4096..], Rows::Last).unwrap()) == bits(&last));
    nemo.rewind(0);
    text[..4900].chunks(700).for_each(|piece| drop(nemo.batch(piece, Rows::None).unwrap()));
    nemo.places.last = None;
    assert_eq!([4199, 4200, 4899].map(|at| nemo.goes_on_from(at)), [0, 4200, 4200]);
}

#[test]
fn two_texts_in_turn() {
    let small = Small::new("turns", 6);
    let texts = [tokens(10, 70), tokens(11, 90)];
    let mut nemo = small.open(how(3, 12), (64, 64, 0));
    let mut want: [Option<Vec<u32>>; 2] = [None, None];
    for turn in 0..6 {
        assert_eq!(nemo.rewind(0), 0);
        let got = read(&mut nemo, &texts[turn % 2], [90, 1, 13][turn % 3]);
        match &want[turn % 2] {
            None => want[turn % 2] = Some(got),
            Some(want) => assert!(*want == got, "turn {turn}"),
        }
    }
}

/// The counters are of the runs that went well: nine picks a token, wherever the experts lay.
fn counted(nemo: &Nemo) {
    let s = &nemo.stats;
    assert_eq!(s.from_vram + s.from_ram + s.from_ssd, 9 * s.tokens, "picks of {} tokens", s.tokens);
}

/// The file ends before the last stage's experts for a while: a run that needs one of them from the drive fails in its middle.
fn fails_and_goes_on(small: &Small, how: Opening, count: usize, scratch: usize) {
    let text = tokens(12, 120);
    let whole = std::fs::read(&small.path).unwrap();
    let want = read(&mut small.open(self::how(12, 40), (64, 64, 0)), &text, 120);
    let mut nemo = small.open(how, (4, 8, scratch));
    let g = gguf::read(&small.path).unwrap();
    let short = g.tensors["blk.5.ffn_up_exps.weight"].offset;
    let mut file = std::fs::OpenOptions::new().write(true).open(&small.path).unwrap();
    let mut failed = 0;
    while nemo.pos() < 120 {
        let at = nemo.pos();
        let state = carried(&mut nemo);
        file.set_len(short).unwrap();
        let done = nemo.batch(&text[at..at + count], Rows::All);
        file.seek(io::SeekFrom::Start(short)).unwrap();
        file.write_all(&whole[short as usize..]).unwrap();
        match done {
            Ok(rows) => assert!(bits(&rows) == want[at * VOCAB..][..count * VOCAB]),
            Err(e) => {
                assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{e}");
                assert!(nemo.pos() == at && carried(&mut nemo) == state, "the text before stands");
                failed += 1;
                // Half of the time the next run is another one, from where the text can go back to.
                if failed % 2 == 0 {
                    let to = nemo.rewind(at.saturating_sub(1));
                    assert!(read(&mut nemo, &text[to..at], 7) == want[to * VOCAB..at * VOCAB]);
                }
                assert!(bits(&nemo.batch(&text[at..at + count], Rows::All).unwrap()) == want[at * VOCAB..][..count * VOCAB], "the next good run, at {at}");
            }
        }
    }
    assert!(failed >= 2, "{failed} runs failed");
    counted(&nemo);
    placed(&mut nemo, &small.path);
}

#[test]
fn a_read_that_fails() {
    let small = Small::new("fails", 6);
    let short = [(0, 4, 1), (3, 5, 1), (3, 5, 3), (3, 5, 20), (0, 14, 20)].map(|(slots, places, count)| (slots, places, count, 0, true));
    for (slots, places, count, scratch, direct) in short.into_iter().chain([(3, 5, 20, 2, false), (3, 5, 20, 2, true), (0, 14, 20, 48, true)]) {
        small.direct.set(direct);
        fails_and_goes_on(&small, how(slots, places), count, scratch);
    }
}

/// An expert with an exponent that the kernels cannot compute is refused wherever it is used first: by the load that would bring
/// it into VRAM, and by a run that picks it from RAM. The text before that run stands.
#[test]
fn an_expert_that_cannot_be_computed() {
    let small = Small::new("exponent", 6);
    let (whole, g) = (std::fs::read(&small.path).unwrap(), gguf::read(&small.path).unwrap());
    let slots = small.open(how(3, 40), (64, 64, 0)).slot;
    let broken = |in_vram: bool, byte: u8| {
        let (mut file, at) = (whole.clone(), g.tensors["blk.2.ffn_down_exps.weight"].offset as usize);
        (0..12).filter(|&e| (slots[e] != NONE) == in_vram).for_each(|e| file[at + e * 34_816 + 17 * 5] = byte);
        std::fs::write(&small.path, file).unwrap();
    };
    broken(true, 1);
    let e = small.try_open(how(3, 40), (64, 64, 0)).err().unwrap().to_string();
    assert!(e.contains("small.gguf: stage 0, expert") && e.contains("down: block 5") && e.contains("exponent byte 1"), "{e}");
    let text = tokens(14, 150);
    // By the CPU, by the trade, and on its way over the link.
    for (byte, still, scratch, direct) in [(0, true, 0, true), (1, false, 0, true), (255, true, 0, true), (1, true, 3, true), (1, true, 3, false), (0, false, 3, true)] {
        small.direct.set(direct);
        broken(false, byte);
        let mut nemo = small.open(how(3, 40), (64, 64, scratch));
        nemo.still = still;
        let e = loop {
            let (at, state) = (nemo.pos(), carried(&mut nemo));
            match nemo.batch(&text[at..at + 10], Rows::Last) {
                Ok(row) => assert!(row.iter().all(|v| v.is_finite())),
                Err(e) => {
                    assert!(nemo.pos() == at && carried(&mut nemo) == state);
                    assert_eq!(nemo.stats.tokens, at);
                    counted(&nemo);
                    break e.to_string();
                }
            }
        };
        assert!(e.contains("stage 0, expert") && e.contains(&format!("down: block 5 of 2048 in an MXFP4 matrix has the exponent byte {byte},")), "{e}");
    }
}

/// Routers whose numbers' lower halves are all zero are held in half the room, with the same bits. The two files differ in a
/// number that nothing reads while the text is shorter than what the attention reads.
#[test]
fn half_the_bytes_the_same_bits() {
    let small = Small::new("halves", 100);
    let g = gguf::read(&small.path).unwrap();
    let mut file = std::fs::read(&small.path).unwrap();
    for name in ["blk.2.ffn_gate_inp", "blk.3.ffn_gate_inp", "blk.5.ffn_gate_inp", "blk.2.indexer.proj", "blk.5.indexer.proj"] {
        let t = &g.tensors[&format!("{name}.weight")];
        file[t.offset as usize..][..t.bytes()].chunks_exact_mut(4).for_each(|v| v[..2].fill(0));
    }
    let text = tokens(13, 90);
    let got = [0, 1].map(|low| {
        file[g.tensors["blk.5.indexer.proj.weight"].offset as usize + 40] = low;
        std::fs::write(&small.path, &file).unwrap();
        let mut nemo = small.open(how(4, 20), (64, 64, 0));
        (nemo.sizes.floats, read(&mut nemo, &text, 90))
    });
    assert_eq!((got[0].0, got[1].0), (Weights::Bf16, Weights::F32));
    says_something(&got[0].1);
    assert!(got[0].1 == got[1].1);
}

#[test]
fn what_is_refused() {
    let small = Small::new("refused", 6);
    let says = |how: Opening, words: &str| {
        let e = small.try_open(how, (64, 64, 0)).err().unwrap().to_string();
        assert!(e.contains(words), "{e}");
    };
    says(Opening { ctx: 0, ..how(3, 20) }, "a context of 0 positions");
    says(Opening { ctx: 262_145, ..how(3, 20) }, "contexts of 1 to 262144");
    says(Opening { top: Some(7), ..how(3, 20) }, "the model reads 6 at most");
    says(how(3, 3), "GB of RAM for experts hold 3");
    let mut nemo = small.open(Opening { ctx: 21, top: Some(4), ..how(3, 20) }, (64, 64, 0));
    assert_eq!((nemo.sizes.ctx, nemo.shape.attention.top), (24, 4));
    let says = |done: io::Result<Vec<f32>>, words: &str| {
        let e = done.unwrap_err().to_string();
        assert!(e.contains(words), "{e}");
    };
    says(nemo.step(64).map(<[f32]>::to_vec), "token 64 of a vocabulary of 64");
    nemo.batch(&[1; 20], Rows::Last).unwrap();
    says(nemo.batch(&[1; 5], Rows::Last), "5 tokens behind 20 in a context of 24");
    assert_eq!((nemo.batch(&[], Rows::Last).unwrap(), nemo.pos()), (vec![], 20));
    let other = small.path.with_file_name("other.bin");
    Trace::write(&other, 2, 3, 12, &[0; 6]).unwrap();
    let other = Trace::read(&other).unwrap();
    assert!(super::open(&small.path, &gguf::read(&small.path).unwrap(), &other, how(3, 20)).err().unwrap().to_string().contains("a model of 2 layers"));
    assert!(super::runs(&small.path).unwrap());
}

/// The reference program's small models (lab/nemochonk.py) with its numbers for a text each, where this checkout or a folder above it
/// has them in `results/cache/nemo`: `small` of 256 numbers nearly everywhere, and `uneven`, in two files, none of whose sizes is
/// another's, so that no matrix passes that is taken by its columns or for its neighbour, and whose text begins and ends with the
/// first and the last token of the vocabulary.
fn against_the_reference(twin: bool) {
    for (folder, file) in [("small", "small.gguf"), ("uneven", "small-00001-of-00002.gguf")] {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().map(|f| f.join("results/cache/nemo").join(folder)).find(|f| f.join(file).is_file());
        let Some(folder) = folder else { continue };
        let check = Check::read(&folder.join("small-check.bin")).unwrap();
        let (warm, path) = (Trace::read(&folder.join("small-trace.bin")).unwrap(), folder.join(file));
        let g = crate::sources::read_model(&path).unwrap();
        let count = check.tokens.len();
        let mut nemo = super::open(&path, &g, &warm, Opening { vram: 0.0001, ram: 1 << 20, ctx: count, record: true, twin, ..how(0, 0) }).unwrap();
        assert!(nemo.in_vram() > 0 && nemo.in_vram() < nemo.slot.len(), "{} in VRAM", nemo.in_vram());
        check.is_of(&nemo.shape).unwrap();
        for cut in [1, count] {
            nemo.rewind(0);
            let mut ran = Ran::default();
            for piece in check.tokens.chunks(cut) {
                ran.logits.extend(nemo.batch(piece, Rows::All).unwrap());
                super::commands::kept(&mut nemo, piece.len(), &mut ran);
            }
            let v = check.hold(&ran);
            println!("{}, pieces of {cut}: {v:?}", folder.display());
            assert!(v.good(super::record::KL) && v.turned == 0 && v.same_top == count, "{}, pieces of {cut}: {v:?}", folder.display());
        }
    }
}

#[test]
fn the_references_small_models() {
    against_the_reference(true);
}

/// What a server may do in any order, each time with other tokens behind the place gone back to: prompts in pieces, tokens
/// written, places pinned, going back, a drive that fails inside the embedding or at a stage, experts that stay for a while. The
/// logits and picks are those of the same text read at once from its beginning, by a model that holds every expert.
fn anything_in_turn(small: &Small, how: Opening, scratch: usize, seed: u64, turns: usize) {
    let (whole, g) = (std::fs::read(&small.path).unwrap(), gguf::read(&small.path).unwrap());
    let mut right = small.open(self::how(12, 40), (64, 64, 0));
    let mut nemo = small.open(how, (4, 8, scratch));
    let mut next = any(seed, 1 << 20);
    let mut next = move |below: usize| next() as usize % below;
    // The text, what was seen of it by position (its logits, where asked for, and its picks), and the places pinned.
    let (mut text, mut seen, mut pinned): (Vec<u32>, Vec<(Option<Vec<u32>>, Vec<u32>)>, [usize; 4]) = (vec![], vec![], [0; 4]);
    let (mut failed, mut back) = (0, 0);
    let mut hold = |text: &[u32], seen: &[(Option<Vec<u32>>, Vec<u32>)], what: &str| {
        right.rewind(0);
        if text.is_empty() {
            return;
        }
        let want = bits(&right.batch(text, Rows::All).unwrap());
        for (at, (logits, picks)) in seen.iter().enumerate() {
            assert!(logits.as_ref().is_none_or(|l| l[..] == want[at * VOCAB..][..VOCAB]), "{what}: the logits behind position {at} of {}", text.len());
            assert!(picks[..] == right.routed[at * 9..][..9], "{what}: the picks at position {at}");
        }
    };
    for turn in 0..turns {
        let what = format!("seed {seed}, turn {turn}");
        nemo.still = next(8) == 0;
        let room = 160 - text.len();
        if next(4) == 0 || room < 45 {
            hold(&text, &seen, &what);
            let pos = if next(3) == 0 { text.len().saturating_sub(1) } else { next(text.len() + 1) };
            let to = nemo.rewind(pos);
            assert!(to <= pos && nemo.pos() == to, "{what}: back to {pos}, which is {to}");
            assert!(pinned.iter().all(|&p| p > pos || p <= to), "{what}: back to {pos}, which is {to}, with {pinned:?} pinned");
            pinned.iter_mut().for_each(|p| *p = if *p > to { 0 } else { *p });
            text.truncate(to);
            seen.truncate(to);
            back += (to > 0) as usize;
            continue;
        }
        if next(5) == 0 {
            let stay = next(4);
            nemo.pin([Stay::Start, Stay::Edge, Stay::Branch, Stay::Asked][stay]);
            pinned[stay] = text.len();
            continue;
        }
        let count = if next(2) == 0 { 1 } else { 1 + next(44) };
        // Mostly of a few tokens, so that some experts are used far more than others for a while and trade places.
        let (first, few) = if next(3) == 0 { (0, VOCAB) } else { (turn / 10 * 7 % VOCAB, 3) };
        let more: Vec<u32> = (0..count).map(|_| ((first + next(few)) % VOCAB) as u32).collect();
        let cut = (next(4) == 0).then(|| {
            let from = ["token_embd.weight", "blk.2.ffn_up_exps.weight", "blk.3.ffn_down_exps.weight", "blk.5.ffn_up_exps.weight"][next(4)];
            g.tensors[from].offset as usize + g.tensors[from].bytes() / 2
        });
        if let Some(cut) = cut {
            std::fs::OpenOptions::new().write(true).open(&small.path).unwrap().set_len(cut as u64).unwrap();
        }
        let state = cut.map(|_| carried(&mut nemo));
        let rows = [Rows::All, Rows::Last, Rows::None][next(3)];
        let done = if count == 1 && next(3) > 0 { nemo.step(more[0]).map(<[f32]>::to_vec) } else { nemo.batch(&more, rows) };
        if let Some(cut) = cut {
            let mut file = std::fs::OpenOptions::new().write(true).open(&small.path).unwrap();
            file.seek(io::SeekFrom::Start(cut as u64)).unwrap();
            file.write_all(&whole[cut..]).unwrap();
        }
        match done {
            Ok(logits) => {
                let given: Vec<Vec<u32>> = logits.chunks(VOCAB).map(bits).collect();
                assert_eq!(nemo.routed.len(), count * 9);
                for (i, picks) in nemo.routed.chunks(9).enumerate() {
                    seen.push(((i + given.len()).checked_sub(count).map(|i| given[i].clone()), picks.to_vec()));
                }
                text.extend(more);
            }
            Err(e) => {
                assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{what}: {e}");
                assert!(nemo.pos() == text.len() && Some(carried(&mut nemo)) == state, "{what}: the text before stands");
                failed += 1;
            }
        }
    }
    hold(&text, &seen, "at the end");
    counted(&nemo);
    placed(&mut nemo, &small.path);
    println!("seed {seed}: {failed} runs failed, {back} times back to a place kept, {} moved, {} picks from the drive", nemo.stats.moves, nemo.stats.from_ssd);
    // With a place for every expert none is read again, and a drive that fails is not noticed.
    assert!((failed > 0 || nemo.store.slots >= 36) && back > 0 && nemo.stats.moves > 0, "seed {seed}: {failed} failed, {back} back, {} moved", nemo.stats.moves);
}

#[test]
fn anything_in_any_order() {
    let small = Small::new("anything", 6);
    for (seed, (slots, places, scratch, direct)) in [(3, 4, 0, true), (2, 7, 3, false), (5, 40, 1, true), (3, 5, 2, true)].into_iter().enumerate() {
        small.direct.set(direct);
        anything_in_turn(&small, how(slots, places), scratch, 100 + seed as u64, 60);
    }
}

/// Sizes at the edge: a context of one position (rounded up to four), runs of one or three, one row of logits at a time; and an
/// attention that reads one position, by the file's word or by the load's.
#[test]
fn the_smallest_sizes() {
    let (text, wide) = (tokens(16, 40), Small::new("wide", 100));
    for top in [1, 2, 5] {
        let want = read(&mut Small::new(&format!("top-{top}"), top).open(how(12, 40), (64, 64, 0)), &text, 40);
        says_something(&want);
        for (ctx, rows, logits) in [(1, 9, 1), (4, 1, 9), (37, 3, 1), (40, 40, 3)] {
            let mut nemo = wide.open(Opening { ctx, rows, logits, top: Some(top), ..how(2, 6) }, (64, 64, 0));
            let count = nemo.sizes.ctx;
            assert_eq!(count, [4, 4, 40, 40][[1, 4, 37, 40].iter().position(|&c| c == ctx).unwrap()]);
            for cut in [count, 1] {
                nemo.rewind(0);
                assert!(read(&mut nemo, &text[..count], cut) == want[..count * VOCAB], "top {top}, a context of {ctx}, runs of {rows}, {logits} rows of logits, pieces of {cut}");
            }
            assert!(nemo.step(0).is_err() && nemo.pos() == count);
        }
    }
}

/// A stage's trades at a prompt's end that are more than go at once: every expert of RAM for every one of VRAM and back, each time
/// between two runs of one text.
fn a_whole_stage_trades(small: &Small, how: Opening) {
    let text = tokens(15, 100);
    let want = read(&mut small.open(self::how(12, 40), (64, 64, 0)), &text, 100);
    let mut nemo = small.open(how, (4, 8, 3));
    for (turn, piece) in text.chunks(10).enumerate() {
        assert!(read(&mut nemo, piece, if turn % 3 == 2 { 1 } else { 10 }) == want[turn * 10 * VOCAB..][..10 * VOCAB], "turn {turn}");
        let before = (nemo.slot.clone(), nemo.stats.moves);
        // As if the last 40 positions had picked, three each, those that RAM holds and no other.
        let lack = |s: usize| (0..12).filter(|e| before.0[s * 12 + e] == NONE).map(|e| e as u32).collect::<Vec<_>>();
        nemo.routed = (0..40 * 9).map(|i| lack(i / 3 % 3)[(i / 9 * 3 + i % 3) % 6]).collect();
        nemo.exec.settle(); // as behind a run
        nemo.landed.set(true);
        nemo.recent = nemo.recent.anew();
        nemo.recent.tokens(40, 3, 3, 12, &nemo.routed);
        nemo.follow(40, Kind::Prompt).unwrap();
        assert_eq!(nemo.stats.moves - before.1, 18);
        assert!((0..36).all(|id| (nemo.slot[id] == NONE) != (before.0[id] == NONE)));
        if turn % 2 == 0 {
            placed(&mut nemo, &small.path);
        }
    }
}

/// Written tokens that pick the very experts that are trading places: one chosen to come, one chosen to go, one on its way into
/// RAM and one that came just now; and runs that fail before the trades chosen went to the card. Says how often each of the four
/// was picked, and how many runs failed so.
fn picked_while_they_trade(small: &Small, how: Opening) -> ([usize; 4], usize) {
    let mut next = any(21, 1 << 16);
    // Some ten tokens of the same three, then three others: what is used most changes all the time.
    let text: Vec<u32> = (0..150).map(|i| (i / 10 * 7 % VOCAB as u32 + next() % 3) % VOCAB as u32).collect();
    let want = read(&mut small.open(self::how(12, 40), (64, 64, 0)), &text, 150);
    let whole = std::fs::read(&small.path).unwrap();
    let g = gguf::read(&small.path).unwrap();
    let mut nemo = small.open(how, (4, 8, 0));
    let (mut met, mut failed) = ([0; 4], 0);
    for (at, &token) in text.iter().enumerate() {
        let (coming, going): (Vec<u32>, Vec<u32>) = nemo.chosen.pairs.iter().copied().unzip();
        let leaving: Vec<u32> = (0..36).filter(|&id| nemo.store.holds(id) && !nemo.store.arrived(id)).collect();
        let before = nemo.slot.clone();
        let short = g.tensors[["blk.2.ffn_up_exps.weight", "blk.3.ffn_up_exps.weight", "blk.5.ffn_up_exps.weight"][at % 3]].offset;
        let mut file = std::fs::OpenOptions::new().write(true).open(&small.path).unwrap();
        file.set_len(short).unwrap();
        let done = nemo.step(token).map(bits);
        file.seek(io::SeekFrom::Start(short)).unwrap();
        file.write_all(&whole[short as usize..]).unwrap();
        let got = done.unwrap_or_else(|_| {
            assert_eq!((nemo.pos(), &nemo.slot), (at, &before));
            let of = nemo.chosen.pairs.iter().map(|p| p.0).collect::<Vec<_>>();
            assert!(of == coming && of.iter().all(|&up| nemo.store.holds(up)), "a run that fails leaves the trades as they were");
            failed += !of.is_empty() as usize;
            counted(&nemo);
            bits(nemo.step(token).unwrap())
        });
        assert!(got == want[at * VOCAB..][..VOCAB], "position {at}");
        let picked: Vec<u32> = nemo.routed.iter().enumerate().map(|(i, &e)| (i / 3 * 12) as u32 + e).collect();
        let came: Vec<u32> = (0..36).filter(|&id| before[id as usize] == NONE && nemo.slot[id as usize] != NONE).collect();
        for (met, of) in met.iter_mut().zip([&coming, &going, &leaving, &came]) {
            *met += of.iter().filter(|id| picked.contains(id)).count();
        }
        if at % 25 == 24 {
            placed(&mut nemo, &small.path);
        }
    }
    (met, failed)
}

#[test]
fn experts_picked_while_they_trade() {
    let small = Small::new("midway", 6);
    for (slots, places) in [(5, 16), (4, 9), (2, 24)] {
        let (met, failed) = picked_while_they_trade(&small, how(slots, places));
        assert!(met.iter().all(|&n| n > 0) && failed > 0, "{met:?}, {failed}");
    }
}

/// A prompt that comes while the trades of written tokens are on their way: they are given up, whatever was laid out of them, and
/// chosen anew at its end. No expert is in two places or in none, nothing in RAM stays kept from leaving, and what is still on its
/// way out arrives there. Says how many were chosen and how many on their way out when a prompt came. With `scratch` it goes long.
fn a_prompt_behind_trades(small: &Small, how: Opening, scratch: usize) -> [usize; 2] {
    let mut next = any(31, 1 << 16);
    let text: Vec<u32> = (0..159).map(|i| (i / 13 * 7 % VOCAB as u32 + next() % 3) % VOCAB as u32).collect();
    let want = read(&mut small.open(self::how(12, 40), (64, 64, 0)), &text, 159);
    let mut nemo = small.open(how, (4, 8, scratch));
    let (mut chosen, mut leaving) = (0, 0);
    for turn in 0.. {
        for _ in 0..3 + turn % 5 {
            if nemo.pos() < 140 {
                let at = nemo.pos();
                assert!(bits(nemo.step(text[at]).unwrap()) == want[at * VOCAB..][..VOCAB], "position {at}");
            }
        }
        chosen += nemo.chosen.pairs.len();
        leaving += (0..36).filter(|&id| nemo.store.holds(id) && !nemo.store.arrived(id)).count();
        let (at, count) = (nemo.pos(), 2 + turn % 4);
        if at + count > text.len() {
            break;
        }
        let rows = nemo.batch(&text[at..at + count], [Rows::Last, Rows::None][turn / 2 % 2]).unwrap();
        assert!(bits(&rows) == want[(at + count) * VOCAB - rows.len()..(at + count) * VOCAB], "the prompt at {at}");
        assert_eq!((nemo.chosen.pairs.len(), nemo.store.kept_back()), (0, 0));
        placed(&mut nemo, &small.path);
    }
    counted(&nemo);
    [chosen, leaving]
}

#[test]
fn prompts_behind_trades() {
    let small = Small::new("behind-trades", 6);
    for scratch in [3, 1, 0] {
        let met = [(5, 16), (4, 9), (2, 24), (2, 4)].map(|(slots, places)| a_prompt_behind_trades(&small, how(slots, places), scratch));
        assert!((0..2).all(|k| met.iter().any(|m| m[k] > 0)), "{met:?}");
    }
}

/// Long runs in turns of four, with last turns of every length, that end early behind written tokens, while the trades of those are
/// laid out in part, or on their way: told to stop before one of the stages, or for want of a read. The text, the experts' places and
/// the trades chosen stand, and tokens written next, or the same prompt again, are the text's. Says how many trades were chosen and
/// how many experts on their way out when a prompt came, and how many of the prompts were stopped and how many lacked a read.
fn ends_early_behind_trades(small: &Small, how: Opening) -> [usize; 4] {
    let mut next = any(41, 1 << 16);
    let text: Vec<u32> = (0..159).map(|i| (i / 13 * 7 % VOCAB as u32 + next() % 3) % VOCAB as u32).collect();
    let want = read(&mut small.open(self::how(12, 40), (64, 64, 0)), &text, 159);
    let whole = std::fs::read(&small.path).unwrap();
    let short = gguf::read(&small.path).unwrap().tensors["blk.3.ffn_up_exps.weight"].offset;
    let mut nemo = small.in_turns(Opening { rows: 16, ..how }, (4, 4, 3), 4).unwrap();
    let mut met = [0; 4];
    for turn in 0.. {
        for _ in 0..3 + turn % 5 {
            let at = nemo.pos();
            assert!(bits(nemo.step(text[at]).unwrap()) == want[at * VOCAB..][..VOCAB], "position {at}");
        }
        let (at, count) = (nemo.pos(), 5 + turn % 8);
        if at + count + 7 > text.len() {
            break;
        }
        let (state, pairs, slots) = (carried(&mut nemo), nemo.chosen.pairs.clone(), nemo.slot.clone());
        met[0] += pairs.len();
        met[1] += (0..36).filter(|&id| nemo.store.holds(id) && !nemo.store.arrived(id)).count();
        let mut asked = 0;
        let done = if turn % 4 == 3 {
            let mut file = std::fs::OpenOptions::new().write(true).open(&small.path).unwrap();
            file.set_len(short).unwrap();
            let done = nemo.batch(&text[at..at + count], Rows::Last);
            file.seek(io::SeekFrom::Start(short)).unwrap();
            file.write_all(&whole[short as usize..]).unwrap();
            done
        } else {
            nemo.batch_while(&text[at..at + count], Rows::Last, &mut |_| { asked += 1; asked <= turn % 4 })
        };
        match done {
            Err(_) => {
                met[2 + (turn % 4 == 3) as usize] += 1;
                assert!(nemo.pos() == at && carried(&mut nemo) == state && nemo.chosen.pairs == pairs && nemo.slot == slots, "turn {turn}: what was before stands");
                counted(&nemo);
                placed(&mut nemo, &small.path);
                if turn % 3 > 0 {
                    let rows = nemo.batch(&text[at..at + count], Rows::All).unwrap();
                    assert!(bits(&rows) == want[at * VOCAB..(at + count) * VOCAB], "turn {turn}: the prompt at {at} again");
                    placed(&mut nemo, &small.path);
                }
            }
            Ok(rows) => assert!(bits(&rows) == want[(at + count - 1) * VOCAB..(at + count) * VOCAB]),
        }
    }
    met
}

#[test]
fn long_runs_that_end_early_behind_trades() {
    let small = Small::new("early-behind-trades", 6);
    let all = |met: Vec<[usize; 4]>| assert!((0..4).all(|k| met.iter().any(|m| m[k] > 0)), "{met:?}");
    let ways = [(5, 16), (4, 9), (2, 24), (5, 16), (2, 6), (4, 9)].into_iter().enumerate();
    all(ways.map(|(seed, (slots, places))| {
        small.direct.set(seed % 2 == 0);
        super::twin::LATE.set(seed as u64 / 2);
        ends_early_behind_trades(&small, how(slots, places))
    }).collect());
    super::twin::LATE.set(0);
    if crate::gpu::Gpu::of_a_test().is_some() {
        let ways = [(5, 16, true), (4, 9, true), (5, 16, false)];
        all(ways.map(|(slots, places, direct)| {
            small.direct.set(direct);
            ends_early_behind_trades(&small, Opening { twin: false, ..how(slots, places) })
        }).into());
    }
}

#[test]
fn more_trades_than_go_at_once() {
    a_whole_stage_trades(&Small::new("trades", 6), how(6, 40));
}

/// The card has the twin's text, however it is cut, with experts anywhere and moving, going back, and after a read that failed.
#[test]
fn the_card_has_the_twins_text() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    for top in [6, 100] {
        let small = Small::new(&format!("card-{top}"), top);
        let text = tokens(1, 150);
        let mut twin = small.open(how(5, 20), (64, 64, 0));
        let want = (read(&mut twin, &text, 150), carried(&mut twin));
        let ways = [(3, 5, (4, 8, 0), false, true), (3, 5, (4, 8, 2), false, false), (3, 5, (4, 8, 2), false, true), (12, 40, (64, 64, 1), true, true), (0, 40, (64, 128, 5), false, false), (0, 40, (64, 128, 5), false, true)];
        for (slots, places, pieces, still, direct) in ways {
            small.direct.set(direct);
            let mut nemo = small.open(Opening { twin: false, still, ..how(slots, places) }, pieces);
            assert_eq!(nemo.in_vram(), 3 * slots);
            for cut in [1, 2, 5, 64, 65, 150] {
                nemo.rewind(0);
                let what = format!("top {top}, {slots} slots, {places} places, rounds and chunks of {pieces:?}, written by the CPU: {direct}, pieces of {cut}");
                assert!(read(&mut nemo, &text, cut) == want.0, "{what}");
                assert!(carried(&mut nemo) == want.1, "{what}: the state");
            }
            for pos in (0..150).rev().step_by(13) {
                let to = nemo.rewind(pos);
                assert!(read(&mut nemo, &text[to..], 40) == want.0[to * VOCAB..], "back to {pos}");
            }
            placed(&mut nemo, &small.path);
            assert_eq!(nemo.stats.moves > 0, slots == 3);
        }
        for (count, scratch, direct) in [(1, 0, true), (3, 0, true), (20, 0, true), (20, 2, false), (20, 2, true)] {
            small.direct.set(direct);
            fails_and_goes_on(&small, Opening { twin: false, ..how(3, 5) }, count, scratch);
        }
    }
}

/// Long runs over and over beside a processor with no thread to spare, so that the CPU writes the next experts and lists now early, now
/// late: a place written while the card still reads it would leave other bits in some of them. Every row picks from the same three
/// experts in half of the runs, whose bias is set for it: an expert then has as many pairs as the run has rows.
#[test]
fn long_runs_beside_a_busy_processor() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    let small = Small::new("card-busy", 6);
    let text = tokens(21, 150);
    let bias = |nemo: &mut Nemo, few: bool| {
        for b in [2, 3, 5] {
            let to = Slice { buf: Buf::Weight(b, super::plan::Tensor::Bias), at: 0, bytes: 48 };
            let bias: Vec<f32> = (0..12).map(|e| if few && [1, 6, 11].contains(&e) { 1e4 } else { 0.0 }).collect();
            nemo.exec.write(&[to], crate::gpu::bytes(&bias));
        }
    };
    let want = [false, true].map(|few| {
        let mut right = small.open(how(5, 40), (64, 64, 0));
        bias(&mut right, few);
        let got = (read(&mut right, &text, 150), carried(&mut right));
        assert!(right.routed.chunks(3).all(|p| p.iter().all(|e| [1, 6, 11].contains(e))) == few);
        got
    });
    let over = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..12 {
            scope.spawn(|| {
                let mut v = vec![1u64; 1 << 16];
                while !over.load(std::sync::atomic::Ordering::Relaxed) {
                    v.iter_mut().for_each(|x| *x = std::hint::black_box(x.wrapping_mul(6_364_136_223_846_793_005) + 1));
                }
            });
        }
        let mut wrong = vec![];
        for (slots, places, pieces, direct) in [(0, 4, (64, 4, 1), false), (0, 4, (64, 4, 1), true), (3, 6, (64, 8, 2), false), (3, 6, (64, 8, 2), true), (0, 40, (64, 64, 48), false), (0, 40, (64, 64, 48), true)] {
            small.direct.set(direct);
            let mut nemo = small.open(Opening { twin: false, ..how(slots, places) }, pieces);
            for turn in 0..24 {
                nemo.rewind(0);
                let few = turn / 2 % 2;
                bias(&mut nemo, few == 1);
                if (read(&mut nemo, &text, [150, 40][turn % 2]), carried(&mut nemo)) != want[few] {
                    wrong.push((slots, direct, turn));
                }
            }
        }
        over.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(wrong.is_empty(), "other bits: {wrong:?}");
    });
}

#[test]
fn the_card_against_the_reference_and_in_any_order() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    against_the_reference(false);
    let small = Small::new("card-anything", 6);
    a_whole_stage_trades(&small, Opening { twin: false, ..how(6, 40) });
    a_prompt_behind_trades(&small, Opening { twin: false, ..how(5, 16) }, 3);
    let (met, _) = picked_while_they_trade(&small, Opening { twin: false, ..how(5, 16) });
    assert!(met.iter().sum::<usize>() > 0);
    for (seed, (slots, places, scratch, direct)) in [(3, 5, 0, true), (2, 40, 3, false), (3, 5, 2, true), (3, 5, 2, false)].into_iter().enumerate() {
        small.direct.set(direct);
        anything_in_turn(&small, Opening { twin: false, ..how(slots, places) }, scratch, 200 + seed as u64, 60);
    }
}
