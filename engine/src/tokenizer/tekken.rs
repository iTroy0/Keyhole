//! The pre-tokenizer `tekken-num3`: how NemoChonk-Nano's file has its text cut before the merges, as llama.cpp cuts it for
//! that name (src/llama-vocab.cpp, `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3`). A piece is what the first of these matches, each as
//! a backtracking regular expression matches it, with the categories of `cats.rs`:
//!   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//!   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//!   \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))      digits in threes from the right: 1234567 is 1, 234, 567
//!    ?[^\s\p{L}\p{N}]+[\r\n/]*                a mark (\p{M}) is punctuation here
//!   \s*[\r\n]+
//!   \s+(?!\S)
//!   \s+
//!
//! Written by Sharkjpg (#32); here the end of a run of digits is found once for all of its pieces.

use super::cats::{CATS, STARTS};

// The bits of a category (`CATS`; the lab's `CATS` in qwenfixture.py writes them).
const NUMBER: u8 = 1;
const UPPER_CASE: u8 = 2;
const LOWER_CASE: u8 = 4;
const NO_CASE: u8 = 8;
const MARK: u8 = 16;
const SPACE: u8 = 32;
const TITLE_CASE: u8 = 64;

const LETTER: u8 = UPPER_CASE | LOWER_CASE | NO_CASE | TITLE_CASE;
/// What the first class of a word's rule takes, and what its second does: a letter of no case and a mark are of both.
const UPPER: u8 = UPPER_CASE | TITLE_CASE | NO_CASE | MARK;
const LOWER: u8 = LOWER_CASE | NO_CASE | MARK;

fn category(c: char) -> u8 {
    CATS[STARTS.partition_point(|&s| s <= c as u32) - 1]
}

/// The pieces of `text`, each given to `each` as a part of it, in order.
pub(super) fn pieces_each(text: &str, each: &mut dyn FnMut(&str)) {
    let cs: Vec<char> = text.chars().collect();
    let k: Vec<u8> = cs.iter().map(|&c| category(c)).collect();
    let n = cs.len();
    let has = |i: usize, bits: u8| i < n && k[i] & bits != 0;
    let prefix = |i: usize| i < n && cs[i] != '\r' && cs[i] != '\n' && k[i] & (LETTER | NUMBER) == 0;
    let punctuation = |i: usize| i < n && k[i] & (SPACE | LETTER | NUMBER) == 0;
    let run = |from: usize, bits: u8| (from..n).take_while(|&i| k[i] & bits != 0).count();
    // UPPER* LOWER+ from `q`: the first class as far as it goes, then given back a character at a time until the second has one.
    let lower_ends = |q: usize| -> Option<usize> {
        let end = q + run(q, UPPER);
        (q..=end).rev().find(|&i| has(i, LOWER)).map(|i| i + run(i, LOWER))
    };
    // UPPER+ LOWER* from `q`.
    let upper_begins = |q: usize| -> Option<usize> {
        has(q, UPPER).then(|| {
            let end = q + run(q, UPPER);
            end + run(end, LOWER)
        })
    };
    let (mut pos, mut at) = (0, 0); // where the piece begins: in characters, and in bytes of `text`
    let mut digits = 0; // where the run of digits at `pos` ends: counted again for every three of them, a run of n took n² looks
    while pos < n {
        let c = cs[pos];
        let after = prefix(pos).then_some(pos + 1);
        let word = after.and_then(lower_ends).or_else(|| lower_ends(pos)).or_else(|| after.and_then(upper_begins)).or_else(|| upper_begins(pos));
        let end = if let Some(end) = word {
            end
        } else if has(pos, NUMBER) {
            if digits <= pos {
                digits = pos + run(pos, NUMBER);
            }
            pos + match (digits - pos) % 3 {
                0 => 3,
                rest => rest,
            }
        } else if punctuation(pos) || c == ' ' && punctuation(pos + 1) {
            let mut end = pos + 1;
            while punctuation(end) {
                end += 1;
            }
            while end < n && matches!(cs[end], '\r' | '\n' | '/') {
                end += 1;
            }
            end
        } else {
            let spaces = run(pos, SPACE); // one at least: whatever is none of the above is white space
            match cs[pos..pos + spaces].iter().rposition(|&c| c == '\r' || c == '\n') {
                Some(i) => pos + i + 1,
                None if spaces > 1 && pos + spaces < n => pos + spaces - 1,
                None => pos + spaces,
            }
        };
        let bytes: usize = cs[pos..end].iter().map(|c| c.len_utf8()).sum();
        each(&text[at..at + bytes]);
        (pos, at) = (end, at + bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::Json;

    fn cut(text: &str) -> Vec<&str> {
        let (mut out, mut at) = (vec![], 0);
        pieces_each(text, &mut |p| {
            assert_eq!(&text[at..at + p.len()], p, "the pieces are the text, in order");
            out.push(&text[at..at + p.len()]);
            at += p.len();
        });
        assert_eq!(at, text.len(), "the pieces are the whole text");
        out
    }

    #[test]
    fn the_rule_by_hand() {
        assert_eq!(cut("1234567 12 3456"), ["1", "234", "567", " ", "12", " ", "3", "456"]);
        assert_eq!(cut("HTTPServer getHTTPResponse"), ["HTTPServer", " get", "HTTPResponse"]);
        assert_eq!(cut("don't I'LL"), ["don", "'t", " I", "'LL"]);
        assert_eq!(cut("end.\n/"), ["end", ".\n/"]);
        assert_eq!(cut("[INST] hi"), ["[INST", "]", " hi"]);
        assert_eq!(cut("v1.2.10-rc1"), ["v", "1", ".", "2", ".", "10", "-rc", "1"]);
        assert_eq!(cut("a\n\n  b  \n"), ["a", "\n\n", " ", " b", "  \n"]);
        assert_eq!(cut("\u{301}a \u{301}"), ["\u{301}a", " \u{301}"]); // a mark begins a word
        assert_eq!(cut("中ABC中d"), ["中ABC中d"]);
        assert_eq!(cut(""), [""; 0]);
    }

    /// The texts of `tekken-pieces.json`, each with the lengths of its pieces in bytes: 171 cut by llama.cpp's own regular
    /// expressions, and 54 that the expressions above cut in Python.
    #[test]
    fn texts_are_cut_as_llama_cpp_cuts_them() {
        let Ok(Json::Array(rows)) = Json::parse(include_str!("../../fixtures/tekken-pieces.json")) else { panic!("tekken-pieces.json") };
        for row in &rows {
            let text = row.get("text").and_then(Json::str).unwrap();
            let Some(Json::Array(want)) = row.get("pieces") else { panic!("no pieces") };
            let want: Vec<usize> = want.iter().map(|n| n.number().unwrap() as usize).collect();
            assert_eq!(cut(text).iter().map(|p| p.len()).collect::<Vec<_>>(), want, "{text:?}");
        }
        assert_eq!(rows.len(), 225);
    }

    /// A run of 100,000 digits, which a tool's result can hold, is cut in under a second (counted again for each of its
    /// pieces it took some 1.7·10⁹ looks), and so is any one kind of character, or two in turn.
    #[test]
    fn long_runs_are_cut_in_time() {
        let t = std::time::Instant::now();
        let text = "7".repeat(100_000);
        let pieces = cut(&text);
        assert_eq!((pieces.len(), pieces[0], pieces[1]), (33_334, "7", "777"));
        for unit in ["A", "a", "中", "\u{301}", "ǅ", "=", " ", "\n", "/", "A中", "中A", "=A", " =", " \n", "\n ", "7 ", "7A", "= "] {
            cut(&unit.repeat(100_000));
        }
        let took = t.elapsed();
        assert!(took < std::time::Duration::from_secs(1), "runs of 100,000 took {took:?}");
    }
}
