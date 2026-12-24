//! The texts that end an answer (`stop` in OpenAI's API, `stop_sequences` in Anthropic's): looked for in the answer's text
//! as it is written, wherever they fall across the model's tokens and the pieces the reader gives out. The answer goes out
//! up to the first of them and ends there. The thinking is not searched, nor are the calls' arguments: a program names the
//! texts that end what it reads, and a thought or a file that holds one would end the reply with nothing of it.

use super::conversation::Event;
use crate::json::Json;

/// The stop texts of a request, and the end of the answer that may still become one.
pub(super) struct Stops {
    texts: Vec<String>,
    held: String,
}

impl Stops {
    /// Those of a request's `body`: a text or a list of them, under either API's name. An empty one ends nothing.
    pub(super) fn of(body: &Json) -> Result<Vec<String>, (&'static str, String)> {
        let mut texts = vec![];
        for key in ["stop", "stop_sequences"] {
            let mut add = |v: &Json| match v {
                Json::String(s) => Ok(texts.extend((!s.is_empty()).then(|| s.clone()))),
                _ => Err((key, format!("{key} must be a text or a list of texts"))),
            };
            match body.get(key) {
                None | Some(Json::Null) => {}
                Some(Json::Array(list)) => list.iter().try_for_each(&mut add)?,
                Some(one) => add(one)?,
            }
        }
        Ok(texts)
    }

    pub(super) fn new(texts: Vec<String>) -> Stops {
        Stops { texts, held: String::new() }
    }

    /// The next text of the answer: what of it goes out, and the stop text that ends the answer behind that, if one does.
    /// What may still become one stays back: the longest end of the answer that one begins with, and nothing else.
    fn text(&mut self, text: &str) -> (String, Option<String>) {
        self.held += text;
        // The first in the answer; of two that begin at one place, the longer.
        let found = self.texts.iter().filter_map(|t| self.held.find(t.as_str()).map(|at| (at, std::cmp::Reverse(t.len()), t))).min();
        if let Some((at, _, t)) = found {
            let ended = Some(t.clone());
            self.held.truncate(at);
            return (std::mem::take(&mut self.held), ended);
        }
        let begins = |at: usize| self.texts.iter().any(|t| t.starts_with(&self.held[at..]));
        let longest = self.texts.iter().map(String::len).max().unwrap_or(0);
        let from = self.held.len().saturating_sub(longest.saturating_sub(1));
        let keep = (from..self.held.len()).filter(|&at| self.held.is_char_boundary(at)).find(|&at| begins(at)).unwrap_or(self.held.len());
        let back = self.held.split_off(keep);
        (std::mem::replace(&mut self.held, back), None)
    }

    /// The pieces of a reply with its answer cut at the first stop text, and that text. `last`: the reply ends with them,
    /// and nothing more comes that would make what is held back one.
    pub(super) fn sift(&mut self, pieces: Vec<Event>, last: bool) -> (Vec<Event>, Option<String>) {
        if self.texts.is_empty() {
            return (pieces, None);
        }
        let mut out = vec![];
        let give = |out: &mut Vec<Event>, text: String| out.extend((!text.is_empty()).then_some(Event::Content(text)));
        for piece in pieces {
            match piece {
                Event::Content(text) => {
                    let (goes, ended) = self.text(&text);
                    give(&mut out, goes);
                    if ended.is_some() {
                        return (out, ended);
                    }
                }
                // The answer's text is over where a call begins.
                other => {
                    give(&mut out, std::mem::take(&mut self.held));
                    out.push(other);
                }
            }
        }
        if last {
            give(&mut out, std::mem::take(&mut self.held));
        }
        (out, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `answer` given to `stops` in the pieces that the places `cuts` make of it: what goes out, what is held back at the
    /// most, and the text that ended it.
    fn through(texts: &[&str], answer: &str, cuts: &[usize]) -> (String, usize, Option<String>) {
        let mut stops = Stops::new(texts.iter().map(|t| t.to_string()).collect());
        let places: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain([answer.len()]).collect();
        let (mut out, mut most) = (String::new(), 0);
        for (k, w) in places.windows(2).enumerate() {
            let (pieces, ended) = stops.sift(vec![Event::Content(answer[w[0]..w[1]].into())], k + 2 == places.len());
            pieces.into_iter().for_each(|p| match p {
                Event::Content(t) => out += &t,
                other => panic!("{other:?}"),
            });
            if ended.is_some() {
                return (out, most, ended);
            }
            most = most.max(stops.held.len());
        }
        (out, most, None)
    }

    /// A stop text is found wherever the answer's pieces part it: at every single cut, at every pair of cuts, and a
    /// character a piece. The answer that went out is always the text before it, whole.
    #[test]
    fn a_stop_text_is_found_at_every_split() {
        let cases: [(&[&str], &str, &str, Option<&str>); 9] = [
            (&["END"], "one two END three", "one two ", Some("END")),
            (&["\nObservation:"], "Thought: look\nObserve it\nObservation: 5", "Thought: look\nObserve it", Some("\nObservation:")),
            (&["aab"], "xaaab", "xa", Some("aab")), // its own beginning again, a place on
            (&["abc", "bcd"], "xabcd", "x", Some("abc")), // the first in the answer
            (&["ab", "abc"], "xabc", "x", None), // the longer or the shorter: below
            (&["é😀"], "caf é😀!", "caf ", Some("é😀")),
            (&["END"], "EN", "EN", None), // what was held back goes out at the end
            (&["END"], "ENENEN DEN", "ENENEN DEN", None),
            (&["```"], "``code``", "``code``", None),
        ];
        for (texts, answer, before, ended) in cases {
            let at: Vec<usize> = (1..answer.len()).filter(|&i| answer.is_char_boundary(i)).collect();
            let mut splits: Vec<Vec<usize>> = vec![vec![], at.clone()];
            splits.extend(at.iter().map(|&a| vec![a]));
            splits.extend(at.iter().flat_map(|&a| at.iter().filter(move |&&b| b > a).map(move |&b| vec![a, b])));
            for cuts in splits {
                let (out, most, found) = through(texts, answer, &cuts);
                assert_eq!(out, before, "{texts:?} in {answer:?} cut at {cuts:?}");
                assert!(ended.is_none() || found.as_deref() == ended, "{texts:?} in {answer:?} cut at {cuts:?}: {found:?}");
                assert!(most < texts.iter().map(|t| t.len()).max().unwrap(), "no more is held back than a stop text less its last character");
            }
        }
        // Of two at one place the longer is named where both have come, and the answer ends at the same place either way.
        assert_eq!((through(&["ab", "abc"], "xabc", &[]).2, through(&["ab", "abc"], "xabc", &[3]).2), (Some("abc".into()), Some("ab".into())));
    }

    /// Only what may still become a stop text stays back, and it goes out before a call and at the reply's end; thinking and
    /// a call's arguments go by, whatever they hold.
    #[test]
    fn only_the_answers_text_is_searched() {
        let mut stops = Stops::new(vec!["STOP".into()]);
        let content = |t: &str| Event::Content(t.into());
        assert_eq!(stops.sift(vec![Event::Reasoning("STOP".into()), content("Go. S")], false), (vec![Event::Reasoning("STOP".into()), content("Go. ")], None));
        assert_eq!(stops.sift(vec![content("T")], false), (vec![], None));
        assert_eq!(stops.sift(vec![Event::Call("Read".into()), Event::Arguments("{\"a\":\"STOP\"".into())], false), (vec![content("ST"), Event::Call("Read".into()), Event::Arguments("{\"a\":\"STOP\"".into())], None));
        assert_eq!(stops.sift(vec![content("Done ST")], true), (vec![content("Done "), content("ST")], None));
        let mut none = Stops::new(vec![]);
        assert_eq!(none.sift(vec![content("anything")], false), (vec![content("anything")], None));
    }

    #[test]
    fn a_requests_stop_texts() {
        let of = |body: &str| Stops::of(&Json::parse(body).unwrap());
        assert_eq!(of(r#"{"stop": ";"}"#), Ok(vec![";".into()]));
        assert_eq!(of(r#"{"stop": ["a", "", "b"], "stop_sequences": ["c"]}"#), Ok(vec!["a".into(), "b".into(), "c".into()]));
        assert_eq!(of(r#"{"stop": null, "stop_sequences": []}"#), Ok(vec![]));
        assert_eq!(of(r#"{"stop": [1]}"#), Err(("stop", "stop must be a text or a list of texts".into())));
        assert_eq!(of(r#"{"stop_sequences": 5}"#), Err(("stop_sequences", "stop_sequences must be a text or a list of texts".into())));
    }
}
