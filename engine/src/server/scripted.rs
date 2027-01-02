//! A model for the server's tests, in the place of the engine's (model.rs, `Model`): it holds a context as the
//! engine does and writes what it is told to. A request then goes its whole way, from the connection through the chat
//! format to the last byte of its answer, on a PC with no model and no GPU.
//!
//! What it writes stands in the request itself: the last text between `«` and `»` in the prompt, its special tokens
//! spelled out (`«Hm.\n</think>\n\nHello.»`), and then the end of the turn. So any client can say what it is to be
//! answered (`serves_the_clients_of_this_pc`, tests.rs). Tokens the server writes in the model's place (`forced`,
//! generate.rs) stand where they stand, and the model goes on with its own text after them; one that is the text's next
//! token it takes for its own. It speaks the format its vocabulary has the marks of: Qwen's, NemoChonk-Nano's
//! (`«[THINK]Hm.[/THINK]Hello.»`), where nothing ends a call but the next one, or Muse Glimmer's (`« to=user<|message|>Hello.»`), whose
//! template breaks the marks that a message spells, and the model mends them. Where its text begins a call it gives a second and a third token too, far below what a draw takes:
//! what stands behind the call, or the end of its turn, and a full stop. If the server writes the second, the call is passed
//! over, and so is an end of its turn in the middle of its text for which the server writes something else. Where a test says so (`Script::tempted`) each other token has a second too, `~`, a little below it: what a penalty on the
//! token brings out, behind which the text goes on where it was.

use super::Format;
use crate::gguf::{self, Gguf};
use crate::mistral;
use crate::model::{Model, Need, Parked, Stay};
use crate::muse;
use crate::sampling::Row;
use crate::tokenizer::Tokenizer;
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// What a test sets of the model while it runs, and hears of it.
#[derive(Default)]
pub struct Script {
    pub pace: AtomicU64,      // the milliseconds a pass that writes takes
    pub reading: AtomicU64,   // and each piece of a prompt
    pub fails: AtomicUsize,   // the pass of the next reply that fails, from 1; 0: none does
    pub written: AtomicUsize, // the tokens written since the start, the server's own among them
    pub held: Mutex<String>,  // the context as text, after the last run
    pub tempted: AtomicBool,  // a second token stands 1 below each that it writes
    pub parks: AtomicU64,     // the bytes a park of its context is said to take; 0: it parks none
    pub no_ram: AtomicBool,   // a park finds no RAM, whatever was free before it
    pub unparks: AtomicUsize, // how taking back fails: 0, it does not; 1, before it changes anything; 2, once the context held is gone
}

pub struct Scripted {
    ctx: usize,
    script: Arc<Script>,
    words: Vec<String>,
    tok: Tokenizer,
    call: Option<u32>,       // what begins a call, where a token does
    closed: Option<u32>,     // what ends one
    end: u32,                // what ends its turn
    held: Vec<u32>,          // the tokens run
    says: VecDeque<u32>,     // what it writes from here on
    passes: usize,           // of the reply it writes
    whole: bool,             // true when `looking(None)` asks for full logits
}

impl Scripted {
    pub fn new(g: &Gguf, ctx: usize, script: Arc<Script>) -> Scripted {
        let tok = Tokenizer::new(g);
        let (call, closed, end) = match (tok.id("[TOOL_CALLS]"), tok.id("<|eot|>")) {
            (Some(call), _) => (Some(call), None, mistral::END),
            (None, Some(end)) => (None, None, end),
            (None, None) => (Some(tok.special("<tool_call>")), Some(tok.special("</tool_call>")), tok.special("<|im_end|>")),
        };
        Scripted { ctx, script, words: g.tokens.clone(), tok, call, closed, end, held: vec![], says: VecDeque::new(), passes: 0, whole: false }
    }

    /// The text it was told to write: the last between `«` and `»` in what it holds.
    fn told(&self) -> Vec<u32> {
        let held = gguf::text(&self.words, &self.held);
        let told = held.rfind('»').and_then(|end| held[..end].rfind('«').map(|at| &held[at + '«'.len_utf8()..end])).unwrap_or("");
        if self.call.is_none() { self.tok.encode(&told.replace("< |", "<|")) } else { self.tok.encode(told) }
    }

    /// What it weighs for its next token, the most likely first: the text's, or the end of its turn (and the module's head).
    fn weighs(&self) -> Vec<(u32, f32)> {
        let next = self.says.front().copied().unwrap_or(self.end);
        match Some(next) == self.call {
            true => vec![(next, 0.0), (self.says.get(self.called()).copied().unwrap_or(self.end), -100.0), (self.tok.encode(".")[0], -200.0)],
            false if self.script.tempted.load(Relaxed) => vec![(next, 0.0), (self.tok.encode("~")[0], -1.0)],
            false => vec![(next, 0.0)],
        }
    }

    /// How many tokens the call has that its text goes on with.
    fn called(&self) -> usize {
        let ends = |&t: &u32| self.closed.map_or(Some(t) == self.call, |closed| t == closed);
        self.says.iter().skip(1).position(ends).map_or(self.says.len(), |at| at + 1 + self.closed.is_some() as usize)
    }

    /// `token` is run: its text goes on behind it.
    fn wrote(&mut self, token: u32) {
        let weighed = self.weighs();
        if Some(weighed[0].0) == self.call && weighed[0].0 != token && weighed.get(1).is_some_and(|c| c.0 == token) {
            self.says.drain(..self.called());
        }
        if self.says.front() == Some(&self.end) && token != self.end {
            self.says.pop_front();
        }
        if self.says.front() == Some(&token) {
            self.says.pop_front();
        }
    }

    fn run(&mut self, token: u32) {
        self.held.push(token);
        assert!(self.held.len() <= self.ctx, "the context holds {} tokens", self.ctx);
    }

    fn heard(&self) {
        *self.script.held.lock().unwrap() = gguf::text(&self.words, &self.held);
    }
}

impl Model for Scripted {
    fn ctx(&self) -> usize {
        self.ctx
    }

    fn vocab(&self) -> usize {
        self.words.len()
    }

    fn pos(&self) -> usize {
        self.held.len()
    }

    fn tune(&self) -> crate::tune::State {
        crate::tune::State::None
    }

    fn batch(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        std::thread::sleep(Duration::from_millis(self.script.reading.load(Relaxed)));
        tokens.iter().for_each(|&t| self.run(t));
        self.says = self.told().into();
        self.heard();
        let mut logits = vec![f32::NEG_INFINITY; self.vocab()];
        self.weighs().into_iter().rev().for_each(|(t, l)| logits[t as usize] = l);
        Ok(logits)
    }

    fn write(&mut self, token: u32, pick: &mut dyn FnMut(Row, Option<u32>) -> (u32, bool)) -> io::Result<()> {
        std::thread::sleep(Duration::from_millis(self.script.pace.load(Relaxed)));
        self.passes += 1;
        if self.script.fails.load(Relaxed) == self.passes {
            self.script.fails.store(0, Relaxed);
            return Err(io::Error::other("the scripted failure"));
        }
        let mut token = token;
        // Up to three tokens a pass, as with a drafting head: those after the first where the server took what was drafted.
        for _ in 0..3 {
            self.run(token);
            self.script.written.fetch_add(1, Relaxed);
            self.wrote(token);
            let weighed = self.weighs();
            let (next, on) = if self.whole {
                let mut logits = vec![f32::NEG_INFINITY; self.vocab()];
                weighed.iter().rev().for_each(|&(t, l)| logits[t as usize] = l);
                pick(Row { logits: &logits, few: None }, None)
            } else {
                pick(Row { logits: &[], few: Some(&weighed) }, None)
            };
            token = next;
            if !on || next != weighed[0].0 {
                break;
            }
        }
        self.heard();
        // The last token picked is run by the next pass.
        Ok(())
    }

    fn rewind(&mut self, pos: usize) -> usize {
        self.held.truncate(pos);
        self.passes = 0;
        self.held.len()
    }

    fn goes_on_from(&self, shared: usize) -> usize {
        shared.min(self.held.len())
    }

    fn call_pieces(&self) -> (usize, usize, usize) {
        (1, 256, usize::MAX)
    }

    fn pin(&mut self, _stay: Stay) {}

    fn looking(&mut self, reach: Option<f64>) {
        self.whole = reach.is_none();
    }

    fn park_refused(&self) -> Option<&'static str> {
        (self.script.parks.load(Relaxed) == 0).then_some("the test's model parks none")
    }

    fn park_need(&self, _shared: usize) -> Need {
        Need::of(self.script.parks.load(Relaxed))
    }

    fn park(&mut self, _shared: usize, _need: Need) -> Option<Parked> {
        (!self.script.no_ram.load(Relaxed)).then(|| Parked::new(self.held.clone(), self.held.len(), vec![], self.script.parks.load(Relaxed)))
    }

    fn unpark(&mut self, parked: Parked, tokens: &[u32]) -> io::Result<()> {
        match self.script.unparks.load(Relaxed) {
            0 => {}
            how => {
                self.held = if how == 1 { std::mem::take(&mut self.held) } else { vec![] };
                return Err(io::Error::other("the scripted failure"));
            }
        }
        self.held = parked.context();
        assert_eq!(self.held, tokens, "the parked context's own tokens");
        Ok(())
    }

    /// It takes NemoChonk-Nano's pictures and Muse Glimmer's, of a width that suits a small file, and does not look at them.
    fn pictures(&self) -> Option<(usize, u32)> {
        let nemo = (self.call == Some(mistral::CALL)).then_some(mistral::IMG);
        nemo.or(self.tok.id(muse::PICTURE_MARKS[1])).map(|token| (256, token))
    }
}

/// A model file's head with no model: a token for every byte and the `special` ones, text cut as `pre` cuts it.
pub fn head(special: &[&str], pre: &str) -> Gguf {
    let tokens: Vec<String> = bytes().chain(special.iter().map(|s| s.to_string())).collect();
    let token_types = tokens.iter().map(|t| if special.contains(&t.as_str()) { 3 } else { 1 }).collect();
    vocabulary(tokens, token_types, pre)
}

/// The head of a file whose chat format is `format`: with the special tokens it writes and reads.
pub fn head_of(format: Format) -> Gguf {
    match format {
        Format::Mistral => {}
        Format::Muse => return head(&[&muse::MARKS[..], &muse::PICTURE_MARKS].concat(), "llama4"),
        _ => return head(&SPECIAL, "qwen35"),
    }
    // Its marks at their numbers among 1,000 control tokens, and the text's tokens behind them.
    let mut tokens: Vec<String> = (0..1000).map(|i| format!("<SPECIAL_{i}>")).collect();
    mistral::MARKS.iter().chain(&mistral::PICTURE_MARKS).for_each(|&(name, id)| tokens[id as usize] = name.into());
    tokens.extend(bytes());
    let token_types = (0..tokens.len()).map(|i| if i < 1000 { 3 } else { 1 }).collect();
    vocabulary(tokens, token_types, "tekken-num3")
}

/// Every character a byte is stored as.
fn bytes() -> impl Iterator<Item = String> {
    (0..=0x143).map(|c| char::from_u32(c).unwrap().to_string())
}

fn vocabulary(tokens: Vec<String>, token_types: Vec<u32>, pre: &str) -> Gguf {
    let strings = [("tokenizer.ggml.pre".to_string(), pre.to_string())].into();
    Gguf { ints: Default::default(), floats: Default::default(), strings, arrays: Default::default(), tokens, merges: vec!["a b".into()], token_types, tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() }
}

/// The special tokens the two models' chat formats write and read, a picture's among them.
pub const SPECIAL: [&str; 10] = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];
