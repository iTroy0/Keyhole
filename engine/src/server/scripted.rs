//! A model for the server's tests, in the place of `Qwen4` in their build (server.rs, `Model`): it holds a context as the
//! engine does and writes what it is told to. A request then goes its whole way, from the connection through the chat
//! format to the last byte of its answer, on a PC with no model and no GPU.
//!
//! What it writes stands in the request itself: the last text between `«` and `»` in the prompt, its special tokens
//! spelled out (`«Hm.\n</think>\n\nHello.»`), and then the end of the turn. So any client can say what it is to be
//! answered (`serves_the_clients_of_this_pc`, tests.rs). Tokens the server writes in the model's place (`forced`,
//! generate.rs) stand where they stand, and the model goes on with its own text after them; one that is the text's next
//! token it takes for its own. Where its text begins a call it gives a second and a third token too, far below what a draw takes:
//! what stands behind the call, or the end of its turn, and a full stop. If the server writes the second, the call is passed
//! over.

use crate::gguf::{self, Gguf};
use crate::qwen4::{Parked, Picture, Piece, Plan, Saved, Stay};
use crate::sampling::{Draws, Row};
use crate::tokenizer::Tokenizer;
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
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
}

pub struct Model {
    pub ctx: usize,
    pub vocab: usize,
    pub no_wait: bool,
    pub pos: usize,
    pub d: usize,
    pub image_token: u32,
    pub sampled: Option<bool>,
    pub draws: Option<Draws>,
    pub tune: crate::tune::State,
    script: Arc<Script>,
    words: Vec<String>,
    tok: Tokenizer,
    held: Vec<u32>,          // the tokens run
    says: VecDeque<u32>,     // what it writes from here on
    passes: usize,           // of the reply it writes
}

impl Model {
    pub fn new(g: &Gguf, ctx: usize, script: Arc<Script>) -> Model {
        let tok = Tokenizer::new(g);
        let image_token = tok.id("<|image_pad|>").unwrap_or(0);
        Model { ctx, vocab: g.tokens.len(), no_wait: false, pos: 0, d: 8, image_token, sampled: None, draws: None, tune: crate::tune::State::None, script, words: g.tokens.clone(), tok, held: vec![], says: VecDeque::new(), passes: 0 }
    }

    /// The text it was told to write: the last between `«` and `»` in what it holds.
    fn told(&self) -> Vec<u32> {
        let held = gguf::text(&self.words, &self.held);
        let told = held.rfind('»').and_then(|end| held[..end].rfind('«').map(|at| self.tok.encode(&held[at + '«'.len_utf8()..end])));
        told.unwrap_or_default()
    }

    /// What it weighs for its next token, the most likely first: the text's, or the end of its turn (and the module's head).
    fn weighs(&self) -> Vec<(u32, f32)> {
        let [call, closed, end] = ["<tool_call>", "</tool_call>", "<|im_end|>"].map(|t| self.tok.special(t));
        let next = self.says.front().copied().unwrap_or(end);
        let behind = || self.says.iter().skip_while(|&&t| t != closed).nth(1).copied().unwrap_or(end);
        match next == call {
            true => vec![(next, 0.0), (behind(), -100.0), (self.tok.encode(".")[0], -200.0)],
            false => vec![(next, 0.0)],
        }
    }

    /// `token` is run: its text goes on behind it.
    fn wrote(&mut self, token: u32) {
        let weighed = self.weighs();
        if weighed[0].0 != token && weighed.get(1).is_some_and(|c| c.0 == token) {
            let closed = self.tok.special("</tool_call>");
            let call = self.says.iter().position(|&t| t == closed).map_or(self.says.len(), |at| at + 1);
            self.says.drain(..call);
        }
        if self.says.front() == Some(&token) {
            self.says.pop_front();
        }
    }

    fn run(&mut self, token: u32) {
        self.held.push(token);
        self.pos += 1;
        assert!(self.pos <= self.ctx, "the context holds {} tokens", self.ctx);
    }

    fn heard(&self) {
        *self.script.held.lock().unwrap() = gguf::text(&self.words, &self.held);
    }

    pub fn batch(&mut self, tokens: &[u32], _all: bool) -> io::Result<Vec<f32>> {
        std::thread::sleep(Duration::from_millis(self.script.reading.load(Relaxed)));
        tokens.iter().for_each(|&t| self.run(t));
        self.says = self.told().into();
        self.heard();
        let mut logits = vec![f32::NEG_INFINITY; self.vocab];
        self.weighs().into_iter().rev().for_each(|(t, l)| logits[t as usize] = l);
        Ok(logits)
    }

    /// A piece of a prompt that more of it follows: nobody reads its logits.
    pub fn batch_on(&mut self, tokens: &[u32]) -> io::Result<()> {
        self.batch(tokens, false).map(|_| ())
    }

    pub fn write(&mut self, token: u32, pick: &mut dyn FnMut(Row, Option<u32>) -> (u32, bool)) -> io::Result<()> {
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
            let (next, on) = pick(Row { logits: &[], few: Some(&weighed) }, None);
            token = next;
            if !on || next != weighed[0].0 {
                break;
            }
        }
        self.heard();
        // The last token picked is run by the next pass.
        Ok(())
    }

    pub fn rewind(&mut self, pos: usize) -> usize {
        self.held.truncate(pos);
        (self.pos, self.passes) = (self.held.len(), 0);
        self.pos
    }

    pub fn goes_on_from(&self, shared: usize) -> usize {
        shared.min(self.pos)
    }

    pub fn call_pieces(&self) -> (usize, usize, usize) {
        (1, 256, usize::MAX)
    }

    pub fn restart(&mut self) -> io::Result<usize> {
        self.rewind(0);
        Ok(0)
    }

    pub fn see(&mut self, _pictures: Vec<Picture>) {}
    pub fn pin(&mut self, _stay: Stay) {}
    pub fn batch_next(&mut self, _tokens: &[u32]) {}

    pub fn checkpoints_ahead(&mut self) -> u64 {
        0
    }

    pub fn has_head(&self) -> bool {
        false
    }

    pub fn kvram_report(&self) -> Option<String> {
        None
    }

    pub fn park_refused(&self) -> Option<&'static str> {
        Some("a model of the tests")
    }

    pub fn went_back(&mut self) -> Option<usize> {
        None
    }

    // What only a parked conversation, a chat kept on the drive or the vision part asks for: none of them is there.

    pub fn gpu(&self) -> &crate::gpu::Gpu {
        unreachable!("a model of the tests has no GPU")
    }

    pub fn park_bytes(&self, _shared: usize) -> u64 {
        0
    }

    pub fn park(&mut self, _shared: usize) -> Option<Parked> {
        None
    }

    pub fn unpark(&mut self, _parked: Parked, _tokens: &[u32]) -> io::Result<()> {
        Err(io::Error::other("a model of the tests"))
    }

    pub fn plan(&self) -> Result<Plan, &'static str> {
        Err("a model of the tests")
    }

    pub fn states(&self) -> Vec<Saved> {
        vec![]
    }

    pub fn end(&self) -> Saved {
        Saved { serial: 0, pos: self.pos, before: [None; 2], stay: None }
    }

    pub fn pictures_held(&self) -> Vec<[usize; 3]> {
        vec![]
    }

    pub fn rows_whole(&self) -> io::Result<()> {
        Ok(())
    }

    pub fn rows_out(&self, _plan: &Plan, _blocks: std::ops::Range<usize>, _put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<()> {
        Ok(())
    }

    pub fn state_out(&self, _serial: Option<u64>, _put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<bool> {
        Ok(false)
    }

    pub fn take_saved(&mut self, _plan: &Plan, _states: &[Saved], _pictures: &[[usize; 3]], _tokens: &[u32], _fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> {
        Err(io::Error::other("a model of the tests"))
    }
}

/// A model file's head with no model: a token for every byte and the `special` ones, text cut as `pre` cuts it.
pub fn head(special: &[&str], pre: &str) -> Gguf {
    let mut tokens: Vec<String> = (0..=0x143).map(|c| char::from_u32(c).unwrap().to_string()).collect(); // every character a byte is stored as
    tokens.extend(special.iter().map(|s| s.to_string()));
    let token_types = tokens.iter().map(|t| if special.contains(&t.as_str()) { 3 } else { 1 }).collect();
    let strings = [("tokenizer.ggml.pre".to_string(), pre.to_string())].into();
    Gguf { ints: Default::default(), floats: Default::default(), strings, arrays: Default::default(), tokens, merges: vec!["a b".into()], token_types, tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() }
}

/// The special tokens the two models' chat formats write and read, a picture's among them.
pub const SPECIAL: [&str; 10] = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];
