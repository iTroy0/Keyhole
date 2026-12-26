//! Experts that lie where the rows of a text and of long runs will go: they leave and come back as the text grows, goes back, is parked and
//! taken from its files, and nothing else changes.

use super::head::Pair;
use super::kept::{kept_and_taken_back, parked_and_taken_back};
use super::*;

/// A model whose rows are so long that slots stand in the way of a text of 160 positions every ten or so, and its drafting head's file.
fn wide(name: &str, top: usize) -> Pair {
    let dir = dir(&format!("nemo-whole-{name}"));
    tiny::write_wide(&dir.join("small.gguf"), top, 5);
    let head = dir.join("head.gguf");
    tiny::write_wide_head(&head, top, 5);
    let small = Small::of(dir);
    small.lent.set(true);
    Pair { small, head }
}

fn held(nemo: &Nemo) -> usize {
    nemo.slot.iter().filter(|&&slot| slot != NONE).count()
}

/// The text of a model that holds every expert, its state and its rows, read in runs of every length, from its beginning again and again,
/// with steps back in between. While it grows experts leave, and at a prompt's end every slot that is free has one.
pub(super) fn grows_and_begins_again(small: &Small, how: Opening) {
    let text = tokens(61, 160);
    small.lent.set(false);
    let mut right = small.open(self::how(12, 40), (64, 64, 0));
    small.lent.set(true);
    let want = (read(&mut right, &text, 160), carried(&mut right), rows(&mut right));
    says_something(&want.0);
    for scratch in [0, 3] {
        let mut nemo = small.open(Opening { rows: 20, ..how.clone() }, (4, 8, scratch));
        let (first, mut fewest) = (held(&nemo), usize::MAX);
        assert!(first > nemo.room.own(), "{first} at the load");
        for cut in [1, 2, 3, 4, 7, 20] {
            nemo.rewind(0);
            nemo.batch(&text[..5], Rows::Last).unwrap();
            assert_eq!(held(&nemo), first, "RAM has room for all, and those that left are back");
            nemo.rewind(0);
            for (i, piece) in text.chunks(cut).enumerate() {
                let at = nemo.pos();
                let got = if cut == 1 { bits(nemo.step(piece[0]).unwrap()) } else { bits(&nemo.batch(piece, [Rows::All, Rows::None][i % 2]).unwrap()) };
                assert!(got == want.0[at * VOCAB..][..got.len()], "scratch {scratch}, pieces of {cut}: behind {at}");
                let free: usize = nemo.shape.all_stages().map(|s| nemo.room.free(s).len()).sum();
                assert!(held(&nemo) <= free && (cut == 1 || i % 2 == 1 || held(&nemo) == free), "{} in {free} slots behind {}", held(&nemo), nemo.pos());
                if i % 5 == 4 {
                    placed(&mut nemo, &small.path);
                }
                if i % 11 == 10 {
                    let to = nemo.rewind(at + cut / 2);
                    assert!(to == at + cut / 2 || cut >= COPIES && to <= at);
                    let more = bits(&nemo.batch(&text[to..at + piece.len()], Rows::Last).unwrap());
                    assert!(more == want.0[(at + piece.len() - 1) * VOCAB..][..VOCAB], "back to {to}");
                }
            }
            assert!(carried(&mut nemo) == want.1 && rows(&mut nemo) == want.2, "scratch {scratch}, pieces of {cut}: the state and the rows");
            fewest = fewest.min(held(&nemo));
        }
        assert!(fewest < first - 6, "{first} at the load, {fewest} at the fewest");
        placed(&mut nemo, &small.path);
    }
}

/// All that is filed by position.
fn rows(nemo: &mut Nemo) -> Vec<u8> {
    let (filed, mut bytes) = (nemo.filed(0..nemo.pos()), vec![]);
    nemo.exec.read(&filed, &mut bytes);
    bytes
}

/// Texts cut, gone back in and written with drafts, drives that fail and trades, with slots that come and go.
fn texts(name: &str, twin: bool) {
    let pair = wide(name, 6);
    let small = &pair.small;
    let how = |slots: usize, places: usize, rows: usize| Opening { twin, rows, ..how(slots, places) };
    grows_and_begins_again(small, how(3, 40, 160));
    [0, 3].into_iter().for_each(|scratch| cut_back_in_any_order(small, how(3, 6, 12), scratch, 250));
    for (seed, (slots, places, scratch)) in [(3, 5, 0), (2, 9, 3), (0, 6, 2)].into_iter().enumerate() {
        anything_in_turn(small, how(slots, places, 45), scratch, 400 + seed as u64, 60);
    }
    replies_in_any_order(small, how(3, 9, 48), 421, 60);
    [(1, 0), (3, 0), (20, 2)].into_iter().for_each(|(count, scratch)| fails_and_goes_on(small, how(3, 5, 20), count, scratch));
    trades_that_fail(small, how(4, 9, 20));
    a_prompt_behind_trades(small, how(3, 9, 20), 3);
}

/// Long runs told to stop before one of the stages, whose rows took slots back by then, and behind each a token written, a short piece, a
/// step back or the same run again: the text's own numbers.
fn stops_and_goes_on(name: &str, twin: bool) {
    let small = wide(name, 6).small;
    let text = tokens(73, 160);
    small.lent.set(false);
    let want = read(&mut small.open(how(12, 40), (64, 64, 0)), &text, 160);
    small.lent.set(true);
    for (seed, places) in [(0, 40), (3, 6), (8, 9)] {
        super::super::twin::LATE.set(seed);
        let mut nemo = small.in_turns(Opening { twin, rows: 40, ..how(2, places) }, (4, 4, 3), 4).unwrap();
        super::super::twin::LATE.set(0);
        let mut below = any(80 + seed, 1 << 16);
        let mut fewest = usize::MAX;
        for turn in 0..60 {
            let at = nemo.pos();
            if at > 110 {
                nemo.rewind(below() as usize % 60);
                continue;
            }
            let (count, state, mut asked) = (20 + below() as usize % 21, carried(&mut nemo), 0);
            let done = nemo.batch_while(&text[at..at + count], Rows::Last, &mut |_| { asked += 1; asked <= turn % 3 });
            assert!(done.is_err() && nemo.pos() == at && carried(&mut nemo) == state, "turn {turn}: the text before stands");
            fewest = fewest.min(held(&nemo));
            placed(&mut nemo, &small.path);
            let more = [1, 1, 3, count][turn / 3 % 4];
            assert!(read(&mut nemo, &text[at..at + more], more) == want[at * VOCAB..(at + more) * VOCAB], "turn {turn}: {more} behind {at}");
            placed(&mut nemo, &small.path);
            if turn % 5 == 4 {
                nemo.rewind(nemo.pos() - 1);
            }
        }
        assert!(fewest < held(&nemo) || places < 40, "experts leave for a run that is stopped, {fewest} at the fewest");
    }
}

/// Long runs whose experts are divided between the processor and the card in any way: of those that VRAM lacks the processor computes one a stage,
/// all of a single position, of three at most, or as many as there is room for. The bits are the text's, whether the runs' rows share their memory
/// with experts (the card then copies the processor's outputs by a command of the driver's own) or not, and whichever processor writes the
/// others into `Buf::Scratch`; on the twin the copies take their time.
fn divided_in_any_way(name: &str, twin: bool) {
    let small = wide(name, 6).small;
    let text = tokens(81, 160);
    small.lent.set(false);
    let mut right = small.open(how(12, 40), (64, 64, 0));
    let want = (read(&mut right, &text, 160), carried(&mut right));
    for (seed, (lent, direct)) in [(true, true), (true, false), (false, true), (false, false)].into_iter().enumerate() {
        small.lent.set(lent);
        small.direct.set(direct);
        super::super::twin::LATE.set(seed as u64 + 1);
        let mut nemo = small.open(Opening { twin, ..how(1, 40) }, (4, 8, 3));
        super::super::twin::LATE.set(0);
        let mut computed = [0; 4];
        for turn in 0..if twin { 4 } else { 24 } {
            let few = [0, 1, 3, usize::MAX][turn % 4];
            super::super::hand::FEW.set(Some(few));
            for cut in [5, 16, 40, 160] {
                let what = format!("lent {lent}, direct {direct}, turn {turn}: experts of up to {few} positions by the processor, pieces of {cut}");
                nemo.rewind(0);
                for (piece, want) in text.chunks(cut).zip(want.0.chunks(cut * VOCAB)) {
                    assert!(bits(&nemo.batch(piece, Rows::All).unwrap()) == want, "{what}: behind {}", nemo.pos());
                    computed[turn % 4] += nemo.cpu.long.times.own;
                }
                assert!(carried(&mut nemo) == want.1, "{what}: the state");
            }
        }
        super::super::hand::FEW.set(None);
        assert!(computed[0] > 0 && computed.windows(2).all(|two| two[0] < two[1]), "{computed:?} experts by the processor");
    }
}

#[test]
fn experts_divided_in_any_way() {
    divided_in_any_way("lent-divided", true);
}

#[test]
fn experts_divided_in_any_way_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_some() {
        divided_in_any_way("card-lent-divided", false);
    }
}

/// The drafting head's drafts, texts parked and texts kept.
fn beside_the_head(name: &str, twin: bool) {
    let pair = wide(name, 6);
    let how = |rows: usize| Opening { twin, rows, ..pair.how(3, 9) };
    super::head::going_back(&pair, how(40), 3);
    super::head::parts_of_runs(&pair, how(40));
    [false, true].into_iter().for_each(|copies| super::head::the_heads_drafts_are_written(&pair, how(40), copies));
    parked_and_taken_back(&pair.small, how(160), 3, 11);
    kept_and_taken_back(&pair.small, how(160), 3, 12);
}

/// Experts whose bytes are wrong are refused where a token picks them, and cost a text that picks others nothing: the slots that are free
/// again at a prompt's end are filled with such as were not used too.
#[test]
fn wrong_experts_that_no_token_picks() {
    let mut small = wide("lent-wrong", 6).small;
    // The load leaves the experts of the lowest numbers in RAM; of those that a text did not use the lowest come first.
    let warm = small.path.with_file_name("warm-rising.bin");
    let picks: Vec<u8> = (0..10u8).flat_map(|e| [e, e + 1, e + 2].repeat(3 * (e as usize + 1))).collect();
    Trace::write(&warm, 3, 3, 12, &picks).unwrap();
    small.warm = Trace::read(&warm).unwrap();
    let (whole, g) = (std::fs::read(&small.path).unwrap(), gguf::read(&small.path).unwrap());
    let how = || Opening { rows: 4, ..how(1, 40) };
    // A text of which a prompt's end brings some into VRAM that were in RAM and that it did not pick.
    let (text, want, wrong) = (0..60).find_map(|seed| {
        let text = tokens(700 + seed, 1).repeat(8 + seed as usize % 9 * 4);
        let mut nemo = small.open(how(), (4, 8, 3));
        let there = nemo.slot.clone();
        let mut picked = vec![];
        let want: Vec<u32> = text.chunks(4).flat_map(|piece| {
            let rows = bits(&nemo.batch(piece, Rows::All).unwrap());
            picked.extend(nemo.routed.iter().enumerate().map(|(i, &e)| i / 3 % 3 * 12 + e as usize));
            rows
        }).collect();
        nemo.rewind(0);
        nemo.batch(&text[..2], Rows::Last).unwrap();
        let came: Vec<usize> = (0..36).filter(|&id| there[id] == NONE && nemo.slot[id] != NONE && !picked.contains(&id)).collect();
        (!came.is_empty()).then_some((text, want, came))
    }).expect("such a text");
    let mut file = whole.clone();
    for id in &wrong {
        file[g.tensors[&format!("blk.{}.ffn_down_exps.weight", [2, 3, 5][id / 12])].offset as usize + id % 12 * 34_816 + 17 * 5] = 1;
    }
    std::fs::write(&small.path, &file).unwrap();
    let mut nemo = small.open(how(), (4, 8, 3));
    let first = held(&nemo);
    for _ in 0..3 {
        nemo.rewind(0);
        assert!(read(&mut nemo, &text, 4) == want);
        nemo.rewind(0);
        nemo.batch(&text[..2], Rows::Last).unwrap();
        placed(&mut nemo, &small.path);
    }
    assert!(held(&nemo) < first && wrong.iter().all(|&id| nemo.slot[id] == NONE), "{wrong:?} are not in VRAM, and leave slots empty");
    // Where one is picked the text is refused, as ever.
    let e = tokens(72, 60).chunks(5).find_map(|piece| nemo.batch(piece, Rows::Last).err()).expect("other tokens pick one of them");
    assert!(e.to_string().contains("exponent byte 1"), "{e}");
}

#[test]
fn slots_that_come_and_go() {
    texts("lent", true);
}

#[test]
fn slots_that_come_and_go_beside_the_head() {
    beside_the_head("lent-head", true);
}

#[test]
fn runs_stopped_in_their_midst() {
    stops_and_goes_on("lent-stopped", true);
}

#[test]
fn runs_stopped_in_their_midst_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_some() {
        stops_and_goes_on("card-lent-stopped", false);
    }
}

#[test]
fn slots_that_come_and_go_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_some() {
        texts("card-lent", false);
    }
}

#[test]
fn slots_that_come_and_go_beside_the_head_on_the_card() {
    if crate::gpu::Gpu::of_a_test().is_some() {
        beside_the_head("card-lent-head", false);
    }
}
