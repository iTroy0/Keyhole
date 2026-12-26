//! Models whose matrices and experts are each in a packing of their own (`tiny::mixed`): what the load puts where, and one text whatever
//! its runs, wherever its experts lie, whose sizes differ by stage, and however they move, go and come back.

use super::head::{Pair, going_back, parts_of_runs, the_heads_drafts_are_written};
use super::kept::{kept_and_taken_back, parked_and_taken_back};
use super::*;
use crate::kquant_kernels as kk;
use crate::nemo::plan::Tensor;

/// A small model, or with `wide` one of long rows, in a packing for each tensor, and the file of its drafting head.
fn mixed(name: &str, wide: bool, top: usize) -> Pair {
    let dir = dir(&format!("nemo-packed-{name}"));
    tiny::write_mixed(&dir.join("small.gguf"), wide, top, 5);
    let head = dir.join("head.gguf");
    tiny::write_mixed_head(&head, wide, top, 5);
    let small = Small::of(dir);
    small.lent.set(wide);
    Pair { small, head }
}

/// `how`, with so many experts of each stage in VRAM and about so many in RAM, each at its own size; with the head's where it is loaded.
fn how(small: &Small, head: Option<&Path>, slots: usize, places: usize) -> Opening {
    let shape = super::super::shape::Shape::of(&gguf::read(&small.path).unwrap()).unwrap();
    let shape = super::super::shape::Shape { head: head.is_some(), ..shape };
    let room = |bytes: usize| (bytes + 4095).div_ceil(4096) * 4096;
    let each: Vec<usize> = shape.all_stages().map(|s| shape.expert_tensors(s).iter().map(|t| room(256 * Kq::of(t.typ).unwrap().block_bytes())).sum()).collect();
    let vram = (slots as u64 * ledger::expert_of_each(&shape)) as f64 / 1e9 + 1e-9;
    Opening { vram, ram: places * each.iter().sum::<usize>() / each.len(), head: head.map(Path::to_path_buf), ..super::how(slots, places) }
}

#[test]
fn a_mixed_file_has_the_mixed_shape() {
    let pair = mixed("shape", false, 6);
    let shape = super::super::shape::Shape::of(&gguf::read(&pair.small.path).unwrap()).unwrap();
    assert_eq!(shape, tiny::mixed(super::super::shape::Shape::small(6)));
    let sizes: Vec<u64> = shape.all_stages().map(|s| ledger::expert_bytes(&shape, s)).collect();
    assert!(sizes[0] != sizes[1] && sizes[1] != sizes[2], "{sizes:?}");
}

/// Every matrix of the fixed weights is in VRAM as its packing lies there, laid out here a tensor at a time from the file's bytes.
#[test]
fn what_vram_holds() {
    let pair = mixed("vram", false, 6);
    let small = &pair.small;
    let (file, g) = (std::fs::read(&small.path).unwrap(), gguf::read(&small.path).unwrap());
    let mut nemo = small.open(how(small, None, 3, 20), (64, 64, 0));
    let (shape, sizes, mut got, mut most) = (nemo.shape.clone(), nemo.sizes.clone(), vec![], 0);
    let own = |name: &str| (&file[g.tensors[name].offset as usize..][..g.tensors[name].bytes()], g.tensors[name].typ);
    for b in shape.all_blocks() {
        for t in shape.weights(b).into_iter().filter(|&t| shape.size(b, t).0 > 1 && !matches!(t, Tensor::Conv | Tensor::Router | Tensor::IdxWeight)) {
            let (cols, parts) = (shape.size(b, t).1, ledger::parts(&shape, &sizes, b, t));
            most = most.max(parts.len());
            let mut tensors = shape.stored(b, t).into_iter();
            for part in parts {
                // The file's bytes of this part's rows.
                let (mut stored, mut rows) = (vec![], 0);
                while rows < part.rows {
                    let t = tensors.next().unwrap();
                    assert_eq!(super::super::shape::weights_of(own(&t.name).1), Some(part.weights));
                    stored.extend_from_slice(own(&t.name).0);
                    rows += t.dims.get(1).map_or(1, |&n| n as usize);
                }
                assert_eq!(rows, part.rows);
                let want = match part.weights {
                    Weights::Kq(kq) => {
                        let mut all = vec![0; kk::vram_bytes(kq, rows, cols)];
                        kk::pack(kq, &stored, &mut all);
                        all
                    }
                    Weights::Q8 => stored.chunks(34).flat_map(|u| &u[2..]).chain(stored.chunks(34).flat_map(|u| &u[..2])).copied().collect(),
                    _ => stored,
                };
                nemo.exec.read(&[Slice { buf: Buf::Weight(b as u8, t), at: part.at as u64, bytes: want.len() as u64 }], &mut got);
                assert!(got == want, "block {b}, {t:?}: {part:?}");
            }
        }
    }
    assert!(most >= 3, "a matrix in {most} packings at the most");
    placed(&mut nemo, &small.path);
}

/// The logits, picks and state of a text read token by token are those of every cut, with experts anywhere, on the twin or the card.
fn one_text(name: &str, twin: bool) {
    for top in if twin { vec![6] } else { vec![6, 100] } {
        let small = mixed(&format!("{name}-{top}"), false, top).small;
        let text = tokens(1, 90);
        let mut right = small.open(how(&small, None, 12, 40), (64, 64, 0));
        assert_eq!(right.in_vram(), 36);
        let want = (read(&mut right, &text, 1), carried(&mut right));
        says_something(&want.0);
        for (slots, places, still, pieces, direct) in [(0, 40, true, (64, 64, 0), true), (3, 6, false, (4, 8, 0), true), (3, 7, false, (4, 8, 3), false), (4, 14, false, (4, 8, 2), true), (12, 40, false, (64, 64, 48), true)] {
            small.direct.set(direct);
            let mut nemo = small.open(Opening { twin, still, ..how(&small, None, slots, places) }, pieces);
            assert_eq!(nemo.in_vram(), 3 * slots);
            for cut in if twin { vec![2, 25] } else { vec![1, 3, 4, 25, 90] } {
                nemo.rewind(0);
                let got = (read(&mut nemo, &text, cut), carried(&mut nemo));
                assert!(got == want, "top {top}, {slots} slots, {places} places, rounds and chunks of {pieces:?}, direct {direct}, pieces of {cut}");
                placed(&mut nemo, &small.path);
            }
            assert_eq!(nemo.stats.moves > 0, !still && (1..12).contains(&slots));
            counted(&nemo);
        }
        in_turns_of_four(&small, twin, if twin { &[2] } else { &[0] });
    }
}

#[test]
fn one_text_in_any_packings() {
    one_text("text", true);
}

#[test]
fn one_text_in_any_packings_on_the_card() {
    if Gpu::of_a_test().is_some() {
        one_text("card-text", false);
    }
}

/// Texts cut, gone back in and written with drafts, reads that fail, trades, and slots that the rows of a text and of long runs take back.
fn anything(name: &str, twin: bool) {
    let plain = mixed(name, false, 6).small;
    let of = |small: &Small, slots: usize, places: usize, rows: usize| Opening { twin, rows, ..how(small, None, slots, places) };
    replies_in_any_order(&plain, of(&plain, 3, 7, 160), 320, 60);
    drafts_by_force(&plain, of(&plain, 3, 7, 160));
    [(1, 0), (20, 2)].into_iter().for_each(|(count, scratch)| fails_and_goes_on(&plain, of(&plain, 3, 6, 160), count, scratch));
    let wide = mixed(&format!("{name}-wide"), true, 6).small;
    if !twin {
        super::room::grows_and_begins_again(&wide, of(&wide, 3, 60, 160));
    }
    cut_back_in_any_order(&wide, of(&wide, 3, 7, 12), 3, 120);
    anything_in_turn(&wide, of(&wide, 2, 9, 45), 3, 405, 60);
    a_prompt_behind_trades(&wide, of(&wide, 3, 10, 20), 3);
}

/// On the card, or on the twin where there is none: the CPU's side, of which this is a test, is the same.
#[test]
fn anything_in_any_packings() {
    anything("any", Gpu::of_a_test().is_none());
}

/// RAM lent behind any token, while experts that left VRAM are still on their way into it, and taken back: the text is the same.
#[test]
fn ram_lent_behind_any_token() {
    use crate::model::Model;
    let small = mixed("lent", false, 6).small;
    let text: Vec<u32> = tokens(1, 150).iter().enumerate().map(|(i, t)| (i as u32 / 15 * 7 + t % 4) % VOCAB as u32).collect();
    let want = read(&mut small.open(how(&small, None, 12, 40), (64, 64, 0)), &text, 1);
    let (mut lent, mut moved) = (0, 0);
    for places in [7, 12, 20] {
        let mut nemo = small.open(how(&small, None, 4, places), (4, 8, 0));
        for (i, &token) in text.iter().enumerate() {
            assert!(bits(nemo.step(token).unwrap()) == want[i * VOCAB..][..VOCAB], "{places} places, token {i}");
            if i % 3 > 0 {
                lent += Model::lend(&mut nemo, 1 << 30).unwrap();
            }
            if i % 2 > 0 {
                Model::take_back(&mut nemo);
            }
        }
        moved += nemo.stats.moves;
        placed(&mut nemo, &small.path);
    }
    assert!(lent > 0 && moved > 30, "{lent} bytes, {moved} moves");
}

/// The drafting head, whose file is in the 4-bit one's packings and whose experts are larger than the model's, and texts parked and kept.
fn beside_the_head(name: &str, twin: bool) {
    let mut pair = mixed(name, true, 6);
    let how = |pair: &Pair, rows: usize| Opening { twin, rows, ..how(&pair.small, Some(&pair.head), 3, 12) };
    // The functions that open the model by themselves give each stage as much as the 4-bit file's experts take: more than enough.
    if !twin {
        going_back(&pair, how(&pair, 40), 3);
        parts_of_runs(&pair, how(&pair, 40));
    }
    the_heads_drafts_are_written(&pair, how(&pair, 40), false);
    parked_and_taken_back(&pair.small, how(&pair, 160), 3, 11);
    kept_and_taken_back(&pair.small, how(&pair, 160), 3, 12);
    // A head of another model of the same sizes.
    pair.head = pair.head.with_file_name("other.gguf");
    tiny::write_mixed_head(&pair.head, true, 6, 9);
    let e = pair.small.try_open(how(&pair, 40), (4, 8, 0)).err().unwrap().to_string();
    assert!(e.contains("token_embd.weight is not the model's"), "{e}");
}

#[test]
fn the_head_beside_any_packings() {
    beside_the_head("head", Gpu::of_a_test().is_none());
}
