//! The chat format of the model a server runs, and all the server and `engine chat` ask of one: the prompts' template, the
//! reader of replies, and the format's own tokens where the server looks for them or writes them itself (qwen.rs, mistral.rs).

use super::conversation::{Event, Message, Tool};
use super::request::{asked_at, system_end};
use crate::gguf::Gguf;
use crate::json::Json;
use crate::mistral;
use crate::qwen;
use crate::tokenizer::Tokenizer;
use crate::vision::{self, Kind, Marks};
use std::io;
use std::path::Path;

/// Why a file of the architecture `arch` is not a model the server runs, in words for the person who gave it: the
/// architecture as the file names it, and what to give instead where that is known. A model's vision part (`clip`) is
/// given after `--vision`. (This said `the architecture Some("clip")`, the program's own spelling of it.)
pub fn not_served(arch: Option<&str>) -> String {
    match arch {
        Some("clip") => "its architecture is \"clip\": it is a model's vision part, which serve takes after --vision, with the model's own file (architecture qwen4exp or nemochonk) as the model".into(),
        Some(arch) => format!("no chat format is known for the architecture \"{arch}\": the engine runs qwen4exp (Qwen4-35B-A3B and Qwen3.8-Flash-Next, and fine-tunes of them) and nemochonk (NemoChonk-Nano)"),
        None => "the file names no architecture (general.architecture): the engine runs qwen4exp (Qwen4-35B-A3B and Qwen3.8-Flash-Next, and fine-tunes of them) and nemochonk (NemoChonk-Nano)".into(),
    }
}

/// The special tokens that Qwen's rendering and reading take as single tokens (`Format::check`).
const TOKENS: [&str; 7] = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"];

/// The special tokens of a picture's place in a prompt (qwen.rs's template), with the vision part.
const PICTURE_TOKENS: [&str; 3] = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];

/// The reader of a reply, token by token into thinking, text and calls. What each question means is said at the format's own
/// (`qwen::Reader`, `mistral::Reader`).
pub trait Reader {
    /// What the token `id` adds to the reply, its text being `bytes`; `stop`: it ends the turn.
    fn push(&mut self, id: u32, bytes: &[u8], stop: bool) -> Vec<Event>;
    /// What is held back, for a reply that its limit ends.
    fn rest(&mut self) -> Vec<Event>;
    /// Whether the reply is in its thinking, where the server may close it.
    fn thinking(&self) -> bool;
    /// Whether the thinking is over, where a call that must be made begins.
    fn answers(&self) -> bool;
    /// Whether the reply stands behind a call that is whole.
    fn called(&self) -> bool;
    /// The text that ends the open call here as one cut short, for a tool that takes such a call.
    fn cut(&self) -> Option<String>;
    /// What the reply's calls came to, for the log.
    fn markup(&self) -> qwen::Markup;
}

macro_rules! readers {
    ($($format:ident),*) => {$(
        impl Reader for $format::Reader {
            fn push(&mut self, id: u32, bytes: &[u8], stop: bool) -> Vec<Event> { $format::Reader::push(self, id, bytes, stop) }
            fn rest(&mut self) -> Vec<Event> { $format::Reader::rest(self) }
            fn thinking(&self) -> bool { $format::Reader::thinking(self) }
            fn answers(&self) -> bool { $format::Reader::answers(self) }
            fn called(&self) -> bool { $format::Reader::called(self) }
            fn cut(&self) -> Option<String> { $format::Reader::cut(self) }
            fn markup(&self) -> qwen::Markup { $format::Reader::markup(self) }
        }
    )*};
}
readers!(qwen, mistral); // each by the reader's own methods, which go before a trait's of the same name

/// The chat format of a model: how a conversation becomes its tokens, and its reply events.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    /// Qwen3.8-Flash-Next's (qwen.rs).
    Qwen,
    /// Qwen's format and reader, with another template of its file: Qwen4-35B-A3B's (`qwen::qwen4exp`).
    Templated(qwen::Template),
    /// NemoChonk-Nano's (mistral.rs).
    Mistral,
}

impl Format {
    /// The format of the model in `g`, by its architecture, and by its chat template too, since Qwen4-35B-A3B's
    /// is not Flash-Next's. (Qwen3.8-27B, `qwen35`, has the same tokens but another chat template in its file,
    /// which `qwen.rs` was not checked against.)
    pub fn of(g: &Gguf) -> Result<Format, String> {
        match g.strings.get("general.architecture").map(String::as_str) {
            Some("qwen4exp") => Ok(match qwen::qwen4exp(g.strings.get("tokenizer.chat_template").map(String::as_str)) {
                qwen::Template::FlashNext => Format::Qwen,
                template => Format::Templated(template),
            }),
            Some("nemochonk") => Ok(Format::Mistral),
            other => Err(not_served(other)),
        }
    }

    /// Which of Qwen's templates the format has, if one.
    pub(super) fn template(self) -> Option<qwen::Template> {
        match self {
            Format::Qwen => Some(qwen::Template::FlashNext),
            Format::Templated(template) => Some(template),
            Format::Mistral => None,
        }
    }

    /// The prompt of a conversation in tokens, up to where the model starts writing. `effort`: the reasoning effort in the
    /// APIs' words, `none` for no thinking, and None where the request says nothing of it. `answer`: what the request asks
    /// its answer to be (`request::answer_format`), for a template that has a place for it. `own`: the model's own tokens for
    /// a turn (`request::Own`).
    pub fn render(self, tok: &Tokenizer, messages: &[Message], tools: &[Tool], effort: Option<&str>, answer: Option<&Json>, own: &mut dyn FnMut(&[u32], &Message) -> Option<Vec<u32>>) -> Result<Vec<u32>, String> {
        match self.template() {
            Some(template) => qwen::render(tok, template, messages, tools, qwen::effort_in(template, effort)?, own),
            None => mistral::render(tok, messages, tools, mistral::effort(effort)?, answer.and_then(mistral::schema).as_ref(), own),
        }
    }

    /// The reader of the reply to `prompt`, which declared `tools`.
    pub fn reader(self, tok: &Tokenizer, tools: &[Tool], prompt: &[u32]) -> Box<dyn Reader> {
        match self {
            Format::Mistral => Box::new(mistral::Reader::new(tools, prompt)),
            _ => Box::new(qwen::Reader::new(tok, tools, prompt)),
        }
    }

    /// Where the model's own turn begins in what the context holds of it: at the turn's opening, the last of `prompt`, or
    /// behind the prompt in a format that writes none. A later prompt has the turn's own tokens from there (`request::Own`).
    pub fn turn_begins(self, prompt: &[u32], tok: &Tokenizer) -> usize {
        match self {
            Format::Mistral => prompt.len(),
            _ => prompt.iter().rposition(|&t| t == tok.special("<|im_start|>")).expect("the prompt ends with the assistant's turn"),
        }
    }

    /// Where the system text and the tools end that a client's conversations all start with (`request::system_end`): at the
    /// first question. 0 where there are none.
    pub(super) fn first_question(self, prompt: &[u32], vocab: &[String], tok: &Tokenizer) -> usize {
        match self {
            Format::Mistral => prompt.iter().position(|&t| t == mistral::INST).unwrap_or(0),
            _ => system_end(prompt, vocab, tok.special("<|im_start|>")),
        }
    }

    /// Where the person's last message begins (`request::asked_at`), if the prompt has one.
    pub(super) fn last_question(self, prompt: &[u32], vocab: &[String], tok: &Tokenizer) -> Option<usize> {
        match self {
            Format::Mistral => prompt.iter().rposition(|&t| t == mistral::INST),
            _ => asked_at(prompt, vocab, tok.special("<|im_start|>")),
        }
    }

    /// What closes a reply's thinking, its special tokens spelled out (`request::closing`).
    pub(super) fn close_thinking(self) -> &'static str {
        match self {
            Format::Mistral => "[/THINK]",
            _ => qwen::CLOSE,
        }
    }

    /// The token that begins a call.
    pub(super) fn call_token(self, tok: &Tokenizer) -> u32 {
        match self {
            Format::Mistral => mistral::CALL,
            _ => tok.special("<tool_call>"),
        }
    }

    /// The tokens with which the server begins the answer of a reply that must be a call (`request::Calls::must`), once the
    /// thinking is over: the call's opening as the template writes it, up to where the model has something to choose. Of any
    /// tool that is `call_token` alone, behind which the model writes its tool's name (Qwen: the opening's rest before it);
    /// of `name` all of it. `apart`: with the blank line that Flash-Next's template writes before a call, where the text
    /// before does not end in one.
    pub(super) fn begin_call(self, tok: &Tokenizer, name: Option<&str>, apart: bool) -> Vec<u32> {
        let gap = if apart && self.template() == Some(qwen::Template::FlashNext) { "\n\n" } else { "" };
        let mut tokens = tok.encode_text(gap);
        tokens.push(self.call_token(tok));
        match (self, name) {
            (_, None) => {}
            (Format::Mistral, Some(name)) => {
                tokens.extend(tok.encode_text(name));
                tokens.push(mistral::ARGS);
            }
            (_, Some(name)) => tokens.extend(tok.encode_text(&format!("\n<function={name}>\n"))),
        }
        tokens
    }

    /// Whether a reply that begins with the token `first` answers without thinking. Qwen's prompt opens the thinking or
    /// closes it itself (`Reader::answers`); NemoChonk-Nano opens its own with its first token, or does not think.
    pub(super) fn answers_with(self, first: u32) -> bool {
        self == Format::Mistral && first != mistral::THINK
    }

    /// The tags of a call that are text, which a reply may have written where no call was read (`repeats::markup`). The
    /// other format's calls are special tokens throughout.
    pub(super) fn tags(self) -> &'static [&'static str] {
        match self {
            Format::Mistral => &[],
            _ => &["<function=", "<tool_call>"],
        }
    }

    /// Whether the vocabulary of the model in `g` has every special token this format writes and reads, each as a control
    /// or user-defined token (a single token, `Tokenizer::special`): the turns' marks, the end of text, the reasoning's and
    /// the calls' tags (qwen.rs `Reader`), and with `pictures` a picture's marks. Said in words where one is not there,
    /// before anything loads: the server asked for them at its first request, and stopped on a panic there. The marks of
    /// Mistral's format go by number, and each has to be at its own.
    pub fn check(self, g: &Gguf, pictures: bool) -> Result<(), String> {
        if self == Format::Mistral {
            let there = |name: &str, id: u32| g.tokens.get(id as usize).is_some_and(|t| t == name) && g.token_types.get(id as usize) == Some(&3);
            let pictures = if pictures { &mistral::PICTURE_MARKS[..] } else { &[] };
            let missing: Vec<String> = mistral::MARKS.iter().chain(pictures).filter(|(name, id)| !there(name, *id)).map(|(name, id)| format!("{name} as token {id}")).collect();
            return match missing.is_empty() {
                true => Ok(()),
                false => Err(format!("the model's vocabulary does not have {}, which its chat format writes or reads: it is not a NemoChonk-Nano file, or its tokenizer was changed", missing.join(", "))),
            };
        }
        let special = |name: &str| g.tokens.iter().zip(&g.token_types).any(|(t, &k)| t == name && (k == 3 || k == 4));
        let pictures = if pictures { &PICTURE_TOKENS[..] } else { &[] };
        let missing: Vec<&str> = TOKENS.iter().chain(pictures).copied().filter(|t| !special(t)).collect();
        match missing.is_empty() {
            true => Ok(()),
            false => Err(format!("the model's vocabulary has no special token {}, which its chat format writes or reads: it is not a Qwen4-35B-A3B or Qwen3.8-Flash-Next file, or its tokenizer was changed", missing.join(", "))),
        }
    }

    /// The encoder whose pictures the format has places for.
    pub fn kind(self) -> Kind {
        match self {
            Format::Mistral => Kind::Pixtral,
            _ => Kind::Qwen,
        }
    }

    /// How a picture stands in a prompt; None where the vocabulary has no token for one.
    pub fn marks(self, tok: &Tokenizer) -> Option<Marks> {
        match self {
            Format::Mistral => Some(mistral::PICTURE),
            _ => tok.id("<|image_pad|>").map(|token| Marks { token, behind_a_row: None, end: None }),
        }
    }

    /// Whether the picture file at `file` is of this format's model, whose rows are `width` numbers wide, by its header: its kind, or
    /// why not. A vision part of another model (Flash-Next's rows are 2560 wide, Qwen4-35B-A3B's 2048, NemoChonk-Nano's 3072) is refused.
    pub fn sees_by(self, file: &Path, width: usize) -> io::Result<Kind> {
        let header = vision::header(file)?;
        let refused = |why: String| Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{}: {why}: the vision part of another model", file.display())));
        match (header.width == width, header.kind == self.kind()) {
            (false, _) => refused(format!("its rows are {} wide and the model's are {width}", header.width)),
            (true, false) => refused("its encoder is not the model's".into()),
            (true, true) => Ok(header.kind),
        }
    }

    /// The tokens that end the model's turn.
    pub fn stops(self, tok: &Tokenizer) -> Vec<u32> {
        match self {
            Format::Mistral => vec![mistral::END],
            _ => ["<|im_end|>", "<|endoftext|>"].iter().map(|t| tok.special(t)).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vocabulary of the chat format's special tokens (and a picture's, with `pictures`) as control tokens, but `left_out`.
    fn vocabulary(pictures: bool, left_out: &str) -> Gguf {
        let mut tokens: Vec<String> = vec!["a".into(), "<|im_start|>".into()]; // the second a plain token unless asked for
        let special: Vec<&str> = TOKENS.iter().chain(if pictures { &PICTURE_TOKENS[..] } else { &[] }).copied().filter(|t| *t != left_out).collect();
        tokens.extend(special.iter().map(|t| t.to_string()));
        let token_types = tokens.iter().enumerate().map(|(i, _)| if i >= 2 { 3 } else { 1 }).collect();
        Gguf { ints: Default::default(), floats: Default::default(), strings: Default::default(), arrays: Default::default(), tokens, merges: vec![], token_types, tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() }
    }

    /// NemoChonk-Nano's files are told by their architecture, and their marks have to be at their numbers.
    #[test]
    fn the_marks_of_mistral_s_format_are_at_their_numbers() {
        let mut g = crate::server::scripted::head_of(Format::Mistral);
        g.strings.insert("general.architecture".into(), "nemochonk".into());
        assert_eq!(Format::of(&g), Ok(Format::Mistral));
        assert_eq!(Format::Mistral.check(&g, false), Ok(()));
        assert_eq!(Format::Mistral.check(&g, true), Ok(()));
        g.token_types[mistral::IMG_BREAK as usize] = 1;
        assert_eq!(Format::Mistral.check(&g, false), Ok(()));
        assert!(Format::Mistral.check(&g, true).unwrap_err().starts_with("the model's vocabulary does not have [IMG_BREAK] as token 12, which"));
        g.tokens.swap(mistral::ARGS as usize, 500);
        g.token_types[mistral::CALL as usize] = 1;
        let said = Format::Mistral.check(&g, false).unwrap_err();
        assert!(said.starts_with("the model's vocabulary does not have [TOOL_CALLS] as token 9, [ARGS] as token 32, which"), "{said}");
        assert!(Format::Mistral.check(&vocabulary(true, ""), false).is_err());
    }

    /// A vocabulary without `<|im_start|>` as a control token (here a plain one) is said before the load: the server
    /// stopped on a panic at its first request (`Tokenizer::special`).
    #[test]
    fn a_vocabulary_without_the_format_s_tokens_is_said() {
        let format = Format::Qwen;
        assert_eq!(format.check(&vocabulary(false, ""), false), Ok(()));
        let said = format.check(&vocabulary(false, "<|im_start|>"), false).unwrap_err();
        assert!(said.starts_with("the model's vocabulary has no special token <|im_start|>, which its chat format writes or reads"), "{said}");
        let said = format.check(&vocabulary(false, "</tool_call>"), false).unwrap_err();
        assert!(said.contains("no special token </tool_call>,"), "{said}");
        // A picture's marks are asked for with the vision part alone.
        assert!(format.check(&vocabulary(false, ""), true).unwrap_err().contains("<|vision_start|>, <|image_pad|>, <|vision_end|>"));
        assert_eq!(format.check(&vocabulary(true, ""), true), Ok(()));
    }
}
