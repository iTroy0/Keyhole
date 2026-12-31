//! Opt-in, token-level JSON constraints for the Mistral chat format.
//!
//! The trie uses the same bytes as the reply reader; special tokens aren't JSON
//! text. The first token may open thinking, and its text is never grammar-masked.
//! The verifier only advances this matcher for a token selected by the sampler.
use super::format::Format;
use super::wire::Refusal;
use crate::{json::Json, mistral};
#[cfg(feature = "structured-json")]
use crate::gguf;
use crate::sampling::{Row, Sampler};
use std::io;

pub(super) fn enabled(format: Format) -> bool {
    cfg!(feature = "structured-json") && format == Format::Mistral &&
        std::env::var("KEYHOLE_STRUCTURED_JSON").is_ok_and(|x| x == "1")
}

#[derive(Default)]
pub(super) struct Compiler {
    pub(super) poisoned: bool, // A corrupt model row is not repaired by dropping the grammar or continuing requests.
    #[cfg(test)]
    pub(super) test_enabled: bool,
    #[cfg(feature = "structured-json")]
    factory: Option<llguidance::ParserFactory>,
    #[cfg(feature = "structured-json")]
    cached: Vec<(String, llguidance::Matcher)>,
}

pub(super) struct Grammar {
    #[cfg(feature = "structured-json")]
    matcher: llguidance::Matcher,
    phase: Phase,
    size: usize,
    #[cfg(feature = "structured-json")]
    masked: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq)]
#[cfg_attr(not(feature = "structured-json"), allow(dead_code))]
enum Phase { Start, Thinking, Content, End }

/// Keep GPU/logit failure distinct from an otherwise valid row with no grammar-compatible token.
#[derive(Debug)]
struct InvalidLogits { finite: usize, nan: usize, positive_infinity: usize }

impl std::fmt::Display for InvalidLogits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "native JSON received corrupt model logits (finite {}, NaN {}, +Inf {}); stop and restart the engine",
            self.finite, self.nan, self.positive_infinity)
    }
}
impl std::error::Error for InvalidLogits {}
pub(super) fn corrupt_row(e: &io::Error) -> bool {
    e.get_ref().is_some_and(|e| e.is::<InvalidLogits>())
}
pub(super) fn restart_required() -> Refusal {
    Refusal::new(503, "the engine stopped accepting generation after an invalid native JSON model row; inspect the log and restart the engine")
        .code("engine_restart_required")
}

impl Compiler {
    /// No change to the existing prompt-only format behavior unless the experiment is enabled.
    pub(super) fn request(&mut self, body: &Json, format: Format, vocab: &[String], prompt: &[u32], tools: bool, stops: bool)
        -> Result<Option<Grammar>, Refusal> {
        let Some(f) = body.get("response_format").filter(|x| **x != Json::Null) else { return Ok(None) };
        let enabled = std::env::var("KEYHOLE_STRUCTURED_JSON").is_ok_and(|x| x == "1");
        #[cfg(test)]
        let enabled = enabled || self.test_enabled;
        if !enabled || f.get("type").and_then(Json::str) == Some("text") {
            return Ok(None);
        }
        let refused = |why: &str| Refusal::from(why.to_string()).of("response_format");
        if format != Format::Mistral || tools || stops ||
            !matches!(prompt.last(), Some(&mistral::END_INST) | Some(&mistral::END_RESULT)) {
            return Err(refused("native JSON is experimental and supports only Nemo, a fresh assistant reply, no tools or client stop strings"));
        }
        let schema = match f.get("type").and_then(Json::str) {
            Some("json_object") if f.get("schema").is_none() => r#"{"type":"object"}"#.to_string(),
            Some("json_schema") => f.get("json_schema").and_then(|s| s.get("schema")).filter(|s| **s != Json::Null)
                .map(Json::spaced).ok_or_else(|| refused("json_schema.schema is required"))?,
            _ => return Err(refused("native JSON accepts json_object or json_schema")),
        };
        if schema.len() > 64 * 1024 {
            return Err(refused("schema exceeds the experimental 64 KiB limit"));
        }
        #[cfg(not(feature = "structured-json"))] {
            let _ = (vocab, schema);
            Err(refused("native JSON requires a structured-json build"))
        }
        #[cfg(feature = "structured-json")] {
            use llguidance::{api::TopLevelGrammar, toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie}, Matcher, ParserFactory};
            use std::sync::Arc;
            if self.factory.is_none() {
                // Nemo's reader treats 0..1000 as control tokens. Only EOS gets a special marker;
                // other controls must not masquerade as JSON bytes or as empty text.
                let words = (0..vocab.len()).map(|i| if i == mistral::END as usize { b"\xff<eos>".to_vec() }
                    else if i < 1000 { vec![] } else { gguf::bytes(vocab, &[i as u32]) }).collect::<Vec<_>>();
                let info = TokRxInfo { vocab_size: words.len() as u32, tok_eos: mistral::END,
                    tok_bos: None, tok_pad: None, tok_unk: None, tok_end_of_turn: None };
                let env: TokEnv = Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &words)));
                let mut factory = ParserFactory::new_simple(&env).map_err(|_| refused("could not initialize native tokenizer"))?;
                factory.quiet();
                factory.limits_mut().verbose_errors = false; // never log schema contents or tokens
                factory.limits_mut().max_lexer_states = 20_000;
                factory.limits_mut().max_grammar_size = 100_000;
                self.factory = Some(factory);
            }
            let matcher = if let Some((_, m)) = self.cached.iter().find(|(s, _)| s == &schema) {
                m.deep_clone()
            } else {
                let val: serde_json::Value = serde_json::from_str(&schema).map_err(|_| refused("invalid JSON schema"))?;
                // Do not accept caller overrides of strict grammar semantics.
                if schema.contains("\"x-guidance\"") {
                    return Err(refused("x-guidance options are not supported"));
                }
                let parser = self.factory.as_ref().unwrap().create_parser(TopLevelGrammar::from_json_schema(val))
                    .map_err(|_| refused("unsupported or invalid native JSON schema"))?;
                let mut m = Matcher::new(Ok(parser));
                // Initialize before streaming and reject empty/unsatisfiable grammars.
                let mask = m.compute_mask().map_err(|_| refused("could not initialize schema mask"))?;
                if !(1000..vocab.len()).any(|id| mask.is_allowed(id as u32)) {
                    return Err(refused("schema has no text tokens at its start"));
                }
                if self.cached.len() == 4 { self.cached.remove(0); }
                self.cached.push((schema, m.deep_clone()));
                m
            };
            Ok(Some(Grammar { matcher, phase: Phase::Start, size: vocab.len(), masked: vec![] }))
        }
    }
}

impl Grammar {
    /// Mask full logits before all sampling filters. In thinking, only inappropriate
    /// control tokens are excluded; reasoning text is not subject to the schema.
    pub(super) fn pick(&mut self, row: Row, sampler: &mut Sampler) -> io::Result<(u32, u32)> {
        if row.few.is_some() || row.logits.len() != self.size {
            return Err(io::Error::other("native JSON requires full logits"));
        }
        #[cfg(not(feature = "structured-json"))] {
            let _ = sampler;
            return Err(io::Error::other("native JSON unavailable"));
        }
        #[cfg(feature = "structured-json")] {
            let thinking = self.phase == Phase::Thinking;
            let start = self.phase == Phase::Start;
            let mask = if thinking { None } else {
                Some(self.matcher.compute_mask_or_eos().map_err(|_| io::Error::other("native JSON mask failed"))?)
            };
            let accepting = if thinking { false } else {
                self.matcher.is_accepting().map_err(|_| io::Error::other("native JSON acceptance failed"))?
            };
            let (mut finite, mut nan, mut positive_infinity) = (0, 0, 0);
            self.masked.clear();
            self.masked.extend(row.logits.iter().enumerate().map(|(id, &score)| {
                finite += score.is_finite() as usize;
                nan += score.is_nan() as usize;
                positive_infinity += (score == f32::INFINITY) as usize;
                let id = id as u32;
                let allowed = if thinking { id >= 1000 || id == mistral::END_THINK }
                    else if start && id == mistral::THINK { true }
                    else if id == mistral::END { accepting }
                    else { id >= 1000 && mask.as_ref().unwrap().is_allowed(id) };
                if allowed && score.is_finite() { score } else { f32::NEG_INFINITY }
            }));
            if finite == 0 || nan != 0 || positive_infinity != 0 {
                return Err(io::Error::other(InvalidLogits { finite, nan, positive_infinity }));
            }
            if !self.masked.iter().any(|x| x.is_finite()) {
                return Err(io::Error::other(format!("native JSON has no finite allowed logit ({} finite unmasked model logits)", finite)));
            }
            let picked = sampler.pick_row(Row { logits: &self.masked, few: None });
            if !self.masked[picked.0 as usize].is_finite() {
                return Err(io::Error::other("native JSON sampler selected a masked token"));
            }
            self.advance(picked.0)?;
            Ok(picked)
        }
    }

    /// The grammar follows only selected tokens, never an unverified draft.
    pub(super) fn advance(&mut self, token: u32) -> io::Result<()> {
        match (self.phase, token) {
            (Phase::Start, mistral::THINK) => self.phase = Phase::Thinking,
            (Phase::Thinking, mistral::END_THINK) => self.phase = Phase::Content,
            (Phase::Thinking, 1000..) => (),
            (Phase::Start | Phase::Content, mistral::END) => {
                #[cfg(feature = "structured-json")]
                if !self.matcher.is_accepting().map_err(|_| io::Error::other("native JSON acceptance failed"))? {
                    return Err(io::Error::other("native JSON EOS before completion"));
                }
                self.phase = Phase::End;
            },
            (Phase::Start | Phase::Content, 1000..) => {
                self.phase = Phase::Content;
                #[cfg(feature = "structured-json")]
                self.matcher.consume_token(token).map_err(|_| io::Error::other("native JSON token rejected"))?;
            }
            _ => return Err(io::Error::other("unexpected control token in native JSON")),
        }
        Ok(())
    }
    pub(super) fn ended(&self) -> bool { self.phase == Phase::End }
}

#[cfg(all(test, feature = "structured-json"))]
mod tests {
    use super::*;
    use llguidance::{api::TopLevelGrammar, toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie}, Matcher, ParserFactory};
    use std::sync::Arc;
    fn grammar(schema: &str, text: &[&[u8]]) -> Grammar {
        let mut words = vec![vec![]; 1000];
        words[mistral::END as usize] = b"\xff<eos>".to_vec();
        words.extend(text.iter().map(|x| x.to_vec()));
        let info = TokRxInfo { vocab_size: words.len() as u32, tok_eos: mistral::END, tok_bos: None, tok_pad: None, tok_unk: None, tok_end_of_turn: None };
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &words)));
        let factory = ParserFactory::new_simple(&env).unwrap();
        let parser = factory.create_parser(TopLevelGrammar::from_json_schema(serde_json::from_str(schema).unwrap())).unwrap();
        Grammar { matcher: Matcher::new(Ok(parser)), phase: Phase::Start, size: words.len(), masked: vec![] }
    }
    fn pick(g: &mut Grammar, scores: &[(u32,f32)], sampler: &mut Sampler) -> u32 {
        let mut row = vec![-100.0; g.size];
        for &(i, s) in scores { row[i as usize] = s; }
        g.pick(Row { logits: &row, few: None }, sampler).unwrap().0
    }
    #[test]
    fn grammar_precedes_topk_and_eos_waits_for_valid_json() {
        let text = [b"not json".as_slice(), br#"{"ok":1}"#.as_slice(), b"{}".as_slice()];
        let schema = r#"{"type":"object","properties":{"ok":{"const":1}},"required":["ok"],"additionalProperties":false}"#;
        let mut g = grammar(schema, &text);
        let mut sampler = Sampler::new(Some(1.0), Some(1.0), Some(1), 17);
        assert_eq!(pick(&mut g, &[(1000, 100.), (1002, 90.), (mistral::END, 80.), (1001, 1.)], &mut sampler), 1001);
        assert_eq!(pick(&mut g, &[(1000, 100.), (mistral::END, 1.)], &mut sampler), mistral::END);
        assert!(g.ended());
    }
    #[test]
    fn thinking_is_not_masked_by_json_and_cannot_end_answer_early() {
        let mut g = grammar(r#"{"type":"object"}"#, &[b"analysis", b"{}"]);
        let mut sampler = Sampler::new(Some(0.0), None, None, 0);
        assert_eq!(pick(&mut g, &[(mistral::THINK, 10.), (1001, 1.)], &mut sampler), mistral::THINK);
        assert_eq!(pick(&mut g, &[(1000, 9.), (mistral::END, 10.)], &mut sampler), 1000);
        // As at the real server's thinking cap, the end-thinking token may be forced.
        g.advance(mistral::END_THINK).unwrap();
        assert_eq!(pick(&mut g, &[(1000, 10.), (1001, 5.), (mistral::END, 20.)], &mut sampler), 1001);
        assert_eq!(pick(&mut g, &[(mistral::END, 10.)], &mut sampler), mistral::END);
    }
    #[test]
    fn distinguishes_corrupt_rows_from_grammar_dead_ends() {
        let mut g = grammar(r#"{"type":"object"}"#, &[b"not JSON", b"{}"]);
        let mut sampler = Sampler::new(Some(0.0), None, None, 0);
        let mut logits = vec![f32::NEG_INFINITY; g.size];
        logits[1000] = 0.;
        let err = g.pick(Row { logits: &logits, few: None }, &mut sampler).unwrap_err();
        assert!(!corrupt_row(&err) && err.to_string().contains("finite unmasked"));
        logits[1001] = f32::NAN;
        let err = g.pick(Row { logits: &logits, few: None }, &mut sampler).unwrap_err();
        assert!(corrupt_row(&err) && err.to_string().contains("NaN 1"));
        logits.fill(f32::NEG_INFINITY);
        assert!(corrupt_row(&g.pick(Row { logits: &logits, few: None }, &mut sampler).unwrap_err()));
    }
    #[test]
    fn refuses_partial_logits() {
        let mut g = grammar(r#"{"type":"object"}"#, &[b"{}"]);
        let mut sampler = Sampler::new(Some(0.0), None, None, 0);
        assert!(g.pick(Row { logits: &[], few: Some(&[(1000, 1.)]) }, &mut sampler).is_err());
    }
}
