//! Pictures in a text: a picture's rows at its places give the text the bits it has where tokens of the table stand there whose
//! embeddings are those rows.

use super::*;
use crate::mistral::{IMG, PICTURE};
use crate::model::{Model, Picture};
use crate::sampling::Row;
use std::rc::Rc;

const WIDTH: usize = 256;

/// `count` tokens, none a picture's.
fn words(seed: u64, count: usize) -> Vec<u32> {
    tokens(seed, count).into_iter().map(|t| if t < 14 { t + 20 } else { t }).collect()
}

/// A text of 100 positions with two pictures, of 3 x 2 tokens at position 9 and of 1 x 9 at 40; the same with other tokens at the
/// places of their rows; and the pictures, whose rows are those tokens' embeddings.
fn shown(small: &Small) -> (Vec<u32>, Vec<u32>, Vec<Picture>) {
    let plain = words(61, 100);
    let (mut text, mut same, mut pictures) = (plain.clone(), plain.clone(), vec![]);
    let g = gguf::read(&small.path).unwrap();
    let mut table = super::super::embed::Embedding::open(&g.tensors["token_embd.weight"]).unwrap();
    for (at, grid) in [(9, [3, 2]), (40, [1, 9])] {
        let rows = PICTURE.rows(grid);
        text[at..].iter_mut().zip(PICTURE.tokens(grid)).for_each(|(t, mark)| *t = mark);
        same[at + rows] = 13;
        let mut bytes = vec![0; rows * 4 * WIDTH];
        table.rows(&plain[at..at + rows], &mut bytes).unwrap();
        pictures.push(Picture { at, nx: grid[0], ny: grid[1], rows: Rc::new(gguf::f32s(&bytes)) });
    }
    (text, same, pictures)
}

#[test]
fn a_picture_s_rows_stand_for_embeddings() {
    let small = Small::new("pictures", 6);
    let (text, same, pictures) = shown(&small);
    let want = read(&mut small.open(how(5, 20), (64, 64, 0)), &same, 100);
    says_something(&want);
    let card = crate::gpu::Gpu::of_a_test().is_some();
    for (twin, pieces) in [(true, (4, 4, 0)), (true, (64, 64, 0)), (true, (4, 4, 3)), (false, (4, 4, 3))] {
        if !twin && !card {
            continue;
        }
        let mut nemo = small.open(Opening { twin, ..how(5, 20) }, pieces);
        nemo.see(pictures.clone());
        for cut in [1, 2, 7, 11, 100] {
            nemo.rewind(0);
            assert!(read(&mut nemo, &text, cut) == want, "in pieces of {cut}, rounds and chunks of {pieces:?}");
        }
        // Back to every place in and around the first picture, and on from there.
        for back in 7..19 {
            nemo.rewind(0);
            read(&mut nemo, &text[..30], 30);
            let to = nemo.rewind(back);
            assert!(read(&mut nemo, &text[to..45], 45) == want[to * VOCAB..45 * VOCAB], "back to {back}, which is {to}");
        }
        assert_eq!(nemo.pictures_held(), [[9, 3, 2], [40, 1, 9]]);
        let to = nemo.rewind(40);
        read(&mut nemo, &text[to..40], 40);
        assert_eq!(nemo.pictures_held(), [[9, 3, 2]]);
        // One that is run wholly but for its end's mark may come without its rows.
        nemo.rewind(0);
        read(&mut nemo, &text[..16], 5);
        nemo.see(vec![Picture { rows: Default::default(), ..pictures[0].clone() }, pictures[1].clone()]);
        assert!(read(&mut nemo, &text[16..], 100) == want[16 * VOCAB..]);
    }
}

/// A prompt whose marks are not its pictures' is refused before anything of it runs.
#[test]
fn a_mark_without_its_row_is_refused() {
    let small = Small::new("no-row", 6);
    let (text, _, pictures) = shown(&small);
    let mut nemo = small.open(how(5, 20), (64, 64, 0));
    let said = |nemo: &mut Nemo, text: &[u32]| {
        let e = Model::batch(nemo, text).unwrap_err();
        assert_eq!((e.kind(), nemo.pos()), (io::ErrorKind::InvalidInput, 0));
        e.to_string()
    };
    assert_eq!(said(&mut nemo, &text), "a picture's token stands at position 9, and no picture");
    nemo.see(pictures[..1].to_vec());
    assert_eq!(said(&mut nemo, &text), "a picture's token stands at position 40, and no picture");
    nemo.see(pictures);
    assert_eq!(said(&mut nemo, &words(3, 60)), format!("a row of a picture stands at position 9, and token {} there", words(3, 60)[9]));
    Model::batch(&mut nemo, &text).unwrap();
    // One that the model writes itself is a token like any other.
    nemo.step(IMG).unwrap();
}

/// The drafting head sees a picture as the model does: what it files and drafts behind one is what it has behind the same embeddings.
#[test]
fn a_picture_beside_the_drafting_head() {
    let pair = super::head::Pair::new("head-pictures", 6);
    let (text, same, pictures) = shown(&pair.small);
    let mut right = pair.small.open(pair.how(12, 60), (64, 64, 0));
    let mut nemo = pair.small.open(pair.how(5, 20), (4, 4, 3));
    nemo.see(pictures);
    for (to, cut) in [(12, 5), (16, 16), (44, 44), (70, 9)] {
        right.rewind(0);
        nemo.rewind(0);
        assert!(read(&mut nemo, &text[..to], cut) == read(&mut right, &same[..to], to), "{to} positions in pieces of {cut}");
        assert!(super::head::drafts(&mut nemo, 5) == super::head::drafts(&mut right, 5), "drafts behind {to} positions in pieces of {cut}");
    }
}

/// The words that stood before a picture, said again: the copies end where its marks begin, and what is cut off counts as no draft.
#[test]
fn copies_end_before_a_picture() {
    let small = Small::new("copies-pictures", 6);
    let mut nemo = small.open(how(12, 40), (64, 64, 0));
    let before: Vec<u32> = (20..42).collect();
    for behind in [vec![IMG, IMG, PICTURE.end.unwrap()], vec![43, 44, 45]] {
        nemo.rewind(0);
        nemo.drafted = Default::default();
        nemo.batch(&[&before[..], &behind, &before[..20]].concat(), Rows::Last).unwrap();
        nemo.write(before[20], &mut |_| (before[21], false)).unwrap();
        let made = nemo.drafted.made;
        assert!(nemo.drafted.passes == 1 && if behind[0] == IMG { made == 1 } else { made > 1 }, "{made} drafts before {behind:?}");
        assert!(nemo.lookup.as_ref().unwrap().pending.is_empty());
    }
}

/// Two pictures of one size are the same marks, which say nothing of the words behind them: replies that part from each other behind such
/// pictures are no long matches that went wrong, or a long passage said again would not be copied any more.
#[test]
fn pictures_of_one_size_are_no_long_match() {
    let small = Small::new("alike-pictures", 6);
    let mut nemo = small.open(Opening { ctx: 400, ..how(12, 40) }, (64, 64, 0));
    let marks: Vec<u32> = PICTURE.tokens([5, 6]).collect();
    // The words written one behind another, and the drafts made meanwhile.
    let says = |nemo: &mut Nemo, words: &[u32]| {
        let (made, mut at) = (nemo.drafted.made, 0);
        while at + 1 < words.len() {
            let token = words[at];
            nemo.write(token, &mut |_: Row| {
                at += 1;
                (words[at], at + 1 < words.len())
            }).unwrap();
        }
        nemo.drafted.made - made
    };
    // (What the marks are run with is of no matter here.)
    let made: Vec<usize> = (0..5).map(|round| {
        nemo.batch(&marks, Rows::Last).unwrap();
        says(&mut nemo, &[50, 20 + round, 30 + round])
    }).collect();
    let passage: Vec<u32> = (0..40).map(|i| 14 + i * i * 7 % 41).collect();
    nemo.batch(&[&passage[..], &passage[..36]].concat(), Rows::Last).unwrap();
    assert!(says(&mut nemo, &passage[36..]) > 0, "a passage of 36 words said again is copied; drafts behind the pictures: {made:?}");
    assert_eq!(made, [0; 5], "one word behind a picture is no match");
}
/// The drafting head beside a picture, going back into the middle of it, parked and taken back, and kept as a chat's files and taken
/// back: what it has filed and what it drafts are what it has behind the same embeddings read at once.
#[test]
fn the_head_goes_back_into_a_picture() {
    let pair = super::head::Pair::new("head-pictures-back", 6);
    let (text, same, pictures) = shown(&pair.small);
    let mut right = pair.small.open(pair.how(12, 60), (64, 64, 0));
    let mut nemo = pair.small.open(pair.how(5, 20), (4, 4, 3));
    let mut like = |nemo: &mut Nemo, what: &str| {
        right.rewind(0);
        read(&mut right, &same[..nemo.pos()], 100);
        assert!(super::head::filed(nemo) == super::head::filed(&mut right), "{what}: what is filed");
        assert!(super::head::drafts(nemo, 5) == super::head::drafts(&mut right, 5), "{what}: drafts");
    };
    for back in [9, 10, 12, 13, 17, 18] {
        nemo.rewind(0);
        nemo.see(pictures.clone());
        read(&mut nemo, &text[..back], 7);
        nemo.pin(Stay::Asked);
        read(&mut nemo, &text[back..45], 11);
        assert_eq!(nemo.rewind(back), back);
        like(&mut nemo, &format!("back to {back}"));
        // Parked in the middle of the picture, another text between.
        let parked = Model::park(&mut nemo, 0).unwrap();
        nemo.see(vec![]);
        nemo.rewind(0);
        read(&mut nemo, &words(9, 30), 30);
        Model::unpark(&mut nemo, parked, &text[..back]).unwrap();
        like(&mut nemo, &format!("parked at {back}"));
        nemo.see(pictures.clone());
        read(&mut nemo, &text[back..30], 4);
        like(&mut nemo, &format!("parked at {back}, and on"));
        super::kept::there_and_back(&mut nemo, &text[..30], &words(8, 25));
        like(&mut nemo, &format!("kept at 30, once back at {back}"));
        nemo.see(vec![Picture { rows: Default::default(), ..pictures[0].clone() }, pictures[1].clone()]);
        read(&mut nemo, &text[30..], 9);
        like(&mut nemo, &format!("kept at 30, and on, once back at {back}"));
    }
}
