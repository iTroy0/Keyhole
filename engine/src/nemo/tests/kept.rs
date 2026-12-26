//! A text parked in RAM, or kept as a chat's files, and taken back after another one: it goes on from its end and from every place
//! it can go back to with the bits of a text that never left.

use super::*;
use crate::model::{CHUNK, Model, Parked, Piece, Plan, Saved};

/// Longer than two chunks of a kept text's rows.
const CTX: usize = 2400;

fn long(how: Opening) -> Opening {
    Opening { ctx: CTX, rows: 1100, ..how }
}

/// A text of so many tokens and the logits behind each, by a model that holds every expert.
fn whole(small: &Small, count: usize) -> (Vec<u32>, Vec<u32>) {
    let text = tokens(40, count);
    let want = read(&mut small.open(long(how(12, 40)), (64, 64, 0)), &text, 1100);
    says_something(&want);
    (text, want)
}

/// All that a text is, as far as anything can see it.
#[derive(PartialEq)]
struct Seen {
    pos: usize,
    /// Where it goes on from, for every number of positions shared.
    goes: Vec<usize>,
    carried: Vec<u8>,
    rows: Vec<u8>,
}

fn seen(nemo: &mut Nemo) -> Seen {
    let (pos, filed, mut rows) = (nemo.pos(), nemo.filed(0..nemo.pos()), vec![]);
    nemo.exec.read(&filed, &mut rows);
    Seen { pos, goes: (0..=pos + 1).map(|shared| nemo.goes_on_from(shared)).collect(), carried: carried(nemo), rows }
}

impl Seen {
    fn places(&self) -> Vec<usize> {
        let mut places = self.goes.clone();
        places.dedup();
        places
    }
}

/// From where the text stands to position `to`: pieces of a prompt, tokens written, runs of which only the first tokens stand, places
/// pinned, and steps back.
fn walks(nemo: &mut Nemo, text: &[u32], to: usize, below: &mut dyn FnMut(usize) -> usize) {
    let mut steps = 0;
    while nemo.pos() != to {
        let (at, left) = (nemo.pos(), to.saturating_sub(nemo.pos()));
        steps += 1;
        match if left == 0 || (steps < 12 && below(5) == 0) { 4 } else { below(4) } {
            0 => {
                let most = [6, 60, 1100][below(3)];
                nemo.batch(&text[at..at + left.min(1 + below(most))], if below(2) == 0 { Rows::Last } else { Rows::None }).unwrap();
            }
            1 => (0..left.min(3)).for_each(|i| _ = nemo.step(text[at + i]).unwrap()),
            2 => stands(nemo, text, (1 + below(COPIES - 1)).min(left), below(2)),
            3 => nemo.pin([Stay::Start, Stay::Edge, Stay::Branch, Stay::Asked][below(4)]),
            _ => drop(nemo.rewind(if below(2) == 0 { at.min(to).saturating_sub(below(4)) } else { below(at.min(to) + 1) })),
        }
    }
}

/// A short run whose first `stand` tokens are the text's, and at most `more` behind them that are not.
fn stands(nemo: &mut Nemo, text: &[u32], stand: usize, more: usize) {
    let (at, count) = (nemo.pos(), (stand + more).min(COPIES - 1));
    let run: Vec<u32> = (0..count).map(|i| if i < stand { text[at + i] } else { 1 }).collect();
    nemo.run(&run, Rows::Last, Kind::Written, &mut |_| true).unwrap();
    nemo.ends(count, stand, Kind::Written).unwrap();
}

/// Another text in the place of the one held.
fn another(nemo: &mut Nemo, below: &mut dyn FnMut(usize) -> usize) {
    nemo.rewind(below(nemo.pos() + 1));
    let count = [3, 90, 300][below(3)].min(nemo.sizes.ctx - nemo.pos());
    nemo.batch(&tokens(41 + below(9) as u64, count), Rows::Last).unwrap();
    nemo.pin(Stay::Asked);
    nemo.rewind(nemo.pos() - 2);
}

/// On from where it stands: the logits are the text's own.
fn goes_on_right(nemo: &mut Nemo, text: &[u32], want: &[u32], cut: usize, what: &str) {
    let at = nemo.pos();
    let to = (at + 7).min(text.len());
    assert!(read(nemo, &text[at..to], cut) == want[at * VOCAB..to * VOCAB], "{what}: on from {at}");
}

const LENGTHS: [usize; 9] = [1, 3, 5, 64, 700, 1023, 1024, 1025, 2051];

pub(super) fn parked_and_taken_back(small: &Small, how: Opening, scratch: usize, seed: u64) {
    let (text, want) = whole(small, 2060);
    let mut next = any(seed, 1 << 20);
    let below = &mut move |n: usize| next() as usize % n;
    let mut nemo = small.open(long(how), (32, 32, scratch));
    for (i, to) in LENGTHS.into_iter().enumerate() {
        nemo.rewind(0);
        // The last run a short one, of each length, or whatever the walk ended with.
        let last = (i % COPIES).min(to);
        walks(&mut nemo, &text, to - last, below);
        if last > 0 {
            stands(&mut nemo, &text, last, i / COPIES);
        }
        let before = seen(&mut nemo);
        let places = before.places();
        assert!((to - last..=to).all(|p| last == 0 || places.contains(&p)), "every place inside the last run: {places:?}");
        let bytes = nemo.park_bytes();
        let parked: Vec<Parked> = places.iter().map(|_| nemo.park().unwrap()).collect();
        assert!(seen(&mut nemo) == before, "parked at {to} it stays as it is");
        for (parked, &place) in parked.into_iter().zip(&places) {
            let what = format!("seed {seed}, {to} positions, back to {place} of {places:?}");
            assert_eq!(parked.bytes, bytes);
            assert!((0..=to + 1).all(|shared| parked.goes_on_from(shared) == before.goes[shared]), "{what}");
            another(&mut nemo, below);
            nemo.unpark(parked.context(), &text[..to]).unwrap();
            assert!(seen(&mut nemo) == before, "{what}: taken back");
            assert_eq!((nemo.places.back.take(), nemo.rewind(place)), (None, place), "{what}");
            goes_on_right(&mut nemo, &text, &want, 1 + below(7), &what);
        }
    }
    placed(&mut nemo, &small.path);
}

/// A chat's files as the server keeps them, in memory.
#[derive(Default)]
struct Files {
    rows: Vec<u8>,
    states: Vec<(Saved, Vec<u8>)>,
    /// Positions whose rows are the text's.
    clean: usize,
}

impl Files {
    /// Writes what they lack, and says how many chunks and states that was.
    fn save(&mut self, nemo: &mut Nemo) -> [usize; 2] {
        let (plan, end) = (Model::plan(nemo).unwrap(), nemo.pos());
        self.clean = self.clean.min(nemo.went_back().unwrap_or(usize::MAX));
        self.rows.resize(plan.rows(end) as usize, 0xEE);
        let mut wrote = [0; 2];
        for from in (self.clean / CHUNK * (CHUNK / 4)..end.div_ceil(4)).step_by(CHUNK / 4) {
            let rows = &mut self.rows;
            nemo.rows_out(&plan, from..(from + CHUNK / 4).min(end.div_ceil(4)), &mut |at, bytes| {
                rows[at as usize..][..bytes.len()].copy_from_slice(bytes);
                Ok(())
            })
            .unwrap();
            wrote[0] += 1;
        }
        self.clean = end;
        let mut states = Model::states(nemo);
        let ended = states.last().is_some_and(|s| s.pos == end);
        if !ended {
            states.push(Model::end(nemo));
        }
        let had = std::mem::take(&mut self.states);
        for (i, s) in states.iter().enumerate() {
            let known = had.iter().find(|(old, _)| old.serial == s.serial).map(|(_, bytes)| bytes.clone());
            wrote[1] += known.is_none() as usize;
            let bytes = known.unwrap_or_else(|| {
                let mut bytes = vec![0; plan.state_bytes() as usize];
                let there = nemo.state_out((ended || i + 1 < states.len()).then_some(s.serial), &mut |at, part| {
                    bytes[at as usize..][..part.len()].copy_from_slice(part);
                    Ok(())
                });
                assert!(there.unwrap());
                bytes
            });
            self.states.push((s.clone(), bytes));
        }
        assert!(!nemo.state_out(Some(states[0].serial.wrapping_sub(1)), &mut |_, _| panic!("no such state")).unwrap());
        wrote
    }

    /// The text up to the state `last` back out of them, unless the drive fails at the read of number `fails`.
    fn take(&self, nemo: &mut Nemo, plan: &Plan, text: &[u32], last: usize, fails: usize) -> io::Result<()> {
        let states: Vec<Saved> = self.states[..=last].iter().map(|s| s.0.clone()).collect();
        let mut reads = 0;
        nemo.take_saved(plan, &states, &text[..states[last].pos], &mut |piece, out| {
            reads += 1;
            if reads > fails {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            let (file, at) = match piece {
                Piece::Rows(at) => (&self.rows, at as usize),
                Piece::State(i, at) => (&self.states[i].1, at as usize),
            };
            out.copy_from_slice(&file[at..][..out.len()]);
            Ok(())
        })
    }
}

/// `text`, which `nemo` holds, as a chat's files, and out of them again after `other`.
pub(super) fn there_and_back(nemo: &mut Nemo, text: &[u32], other: &[u32]) {
    let (mut files, plan) = (Files::default(), Model::plan(nemo).unwrap());
    files.save(nemo);
    nemo.see(vec![]);
    nemo.rewind(0);
    read(nemo, other, other.len());
    files.take(nemo, &plan, text, files.states.len() - 1, usize::MAX).unwrap();
}

pub(super) fn kept_and_taken_back(small: &Small, how: Opening, scratch: usize, seed: u64) {
    let (text, want) = whole(small, 2060);
    let mut next = any(seed, 1 << 20);
    let below = &mut move |n: usize| next() as usize % n;
    // A later start, with room for another context, and the experts elsewhere.
    let mut later = small.open(Opening { ctx: 2100, head: how.head.clone(), ..long(self::how(6, 9)) }, (64, 64, 3));
    let mut nemo = small.open(long(how), (32, 32, scratch));
    let mut files = Files::default();
    let plan = Model::plan(&nemo).unwrap();
    assert!(plan == Model::plan(&later).unwrap() && plan.chunk() % 4096 == 0);
    for to in LENGTHS.into_iter().chain([1500, 1490, 1800, 2060, 7]) {
        // One text that grows and goes back, saved again and again.
        walks(&mut nemo, &text, to, below);
        files.save(&mut nemo);
        let before = seen(&mut nemo);
        let places: Vec<usize> = files.states.iter().map(|s| s.0.pos).collect();
        for last in 0..places.len() {
            let what = format!("seed {seed}, {to} positions, taken back to {} of {places:?}", places[last]);
            let of_later = below(3) == 0;
            let m = if of_later { &mut later } else { &mut nemo };
            if m.pos() > 2 {
                another(m, below);
            }
            if below(4) == 0 {
                let reads = below(places[last].div_ceil(CHUNK) + last + 1);
                assert!(files.take(m, &plan, &text, last, reads).is_err() && m.pos() == 0, "{what}: a read that failed");
                goes_on_right(m, &text, &want, 3, &what);
            }
            files.take(m, &plan, &text, last, usize::MAX).unwrap();
            assert_eq!((m.pos(), m.went_back()), (places[last], None), "{what}");
            assert!(m.goes_on_from(places[last]) == places[last] && places[..last].iter().all(|&p| m.goes_on_from(p) == p), "{what}");
            assert!(Model::states(m).iter().zip(&files.states).all(|(a, b)| *a == b.0), "{what}");
            let now = seen(m);
            assert!(now.rows[..] == rows_of(&plan, &before.rows, before.pos, places[last]), "{what}: the rows");
            assert!(now.carried == files.states[last].1, "{what}: the state");
            // From one of the places, as well as from the end.
            let back = places[below(last + 1)];
            assert_eq!(m.rewind(back), back, "{what}");
            goes_on_right(m, &text, &want, 1 + below(7), &what);
        }
        // On with the text itself, from the files.
        files.take(&mut nemo, &plan, &text, places.len() - 1, usize::MAX).unwrap();
        assert!(places.last() == Some(&to) && seen(&mut nemo).carried == before.carried);
    }
    // Only what is new is written: chunks of rows, and states.
    nemo.rewind(0);
    nemo.batch(&text[..2050], Rows::None).unwrap();
    assert_eq!(files.save(&mut nemo), [3, 1]);
    nemo.step(text[2050]).unwrap();
    assert_eq!(files.save(&mut nemo), [1, 1]);
    nemo.batch(&text[2051..2055], Rows::Last).unwrap();
    assert_eq!(files.save(&mut nemo), [1, 1]);
    nemo.rewind(1030);
    let at = nemo.pos();
    nemo.batch(&text[at..1500], Rows::Last).unwrap();
    assert_eq!(files.save(&mut nemo), [2 - at / CHUNK, 1]);
    placed(&mut nemo, &small.path);
}

/// Of the rows of `pos` positions, a buffer behind another, those of the first `count`.
fn rows_of(plan: &Plan, rows: &[u8], pos: usize, count: usize) -> Vec<u8> {
    let (mut out, mut at) = (vec![], 0);
    for unit in plan.units.iter().map(|&unit| unit as usize / 4) {
        out.extend_from_slice(&rows[at..at + unit * count]);
        at += unit * pos;
    }
    out
}

#[test]
fn parked_texts() {
    let small = Small::new("parked", 6);
    parked_and_taken_back(&small, how(3, 9), 3, 1);
}

#[test]
fn kept_texts() {
    let small = Small::new("kept", 6);
    kept_and_taken_back(&small, how(3, 9), 0, 3);
}

/// With the drafting head, whose keys and values and what stands before its next step are the text's too.
#[test]
fn parked_and_kept_texts_with_the_head() {
    let pair = super::head::Pair::new("kept-head", 6);
    parked_and_taken_back(&pair.small, pair.how(3, 9), 3, 8);
    kept_and_taken_back(&pair.small, pair.how(3, 9), 3, 9);
}

#[test]
fn parked_and_kept_texts_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_none() {
        return;
    }
    let small = Small::new("card-kept", 6);
    parked_and_taken_back(&small, Opening { twin: false, ..how(3, 9) }, 3, 5);
    kept_and_taken_back(&small, Opening { twin: false, ..how(3, 9) }, 3, 6);
}

/// Texts in turn whose checkpoints are shared by several of them: none is written over while a parked text has it, and the memory
/// of those that are gone is used again without growing.
#[test]
fn many_texts_in_turn() {
    let small = Small::new("in-turn", 6);
    let texts: Vec<Vec<u32>> = (0..4u64).map(|i| [tokens(50, 40), tokens(51 + i, 110)].concat()).collect();
    let mut right = small.open(how(12, 40), (64, 64, 0));
    let want = texts.iter().map(|text| {
        right.rewind(0);
        read(&mut right, text, 150)
    }).collect::<Vec<_>>();
    let mut nemo = small.open(how(3, 12), (4, 8, 3));
    nemo.places_ahead();
    let mut parked: Vec<Option<Parked>> = vec![None, None, None, None];
    let (mut next, mut held) = (any(60, 1 << 20), 0);
    let mut at = [0; 4];
    for turn in 0..120 {
        let to = (held + 1 + next() as usize % 3) % 4;
        parked[held] = nemo.park();
        at[held] = nemo.pos();
        match parked[to].take() {
            Some(p) => nemo.unpark(p.context(), &texts[to][..at[to]]).unwrap(),
            None => assert!(nemo.rewind(40) <= 40), // the head they all share
        }
        if nemo.pos() > 140 || next() % 5 == 0 {
            nemo.rewind(next() as usize % 60);
        }
        let from = nemo.pos();
        let count = (1 + next() as usize % 30).min(150 - from);
        assert!(read(&mut nemo, &texts[to][from..from + count], [1, 30][next() as usize % 2]) == want[to][from * VOCAB..(from + count) * VOCAB], "turn {turn}: text {to} from {from}");
        if nemo.pos() >= 40 && next() % 3 == 0 {
            nemo.pin(Stay::Start);
        }
        assert!(nemo.places.memory() <= 13, "turn {turn}: {} checkpoints' memory", nemo.places.memory());
        held = to;
    }
}
