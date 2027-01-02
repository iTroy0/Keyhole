//! What the server and `chat` ask of a model that runs: a context they run tokens through, go back in and write from. The
//! server holds a `Box<dyn Model>` and never asks which model it is; `qwen4/served.rs` is Qwen4's part, and the server's
//! tests have a scripted one (`server/scripted.rs`).
//!
//! A model must have the ten methods in front. What only some models have (a drafting head, pictures, conversations parked in
//! RAM or kept on the drive) stands behind them with a body that says it has none, so that a model writes only what it
//! has. What only a model that parks or keeps contexts is asked (`park_refused`, `plan`) refuses in the others.
//!
//! No method is called once a token: a written pass calls `drawing` and `write` once each and lasts milliseconds, a call of a
//! prompt's pieces `batch_next` and `batch_while` once each, and everything else is asked a few times a request.
//! `write` asks its `pick` once a token, as it always did.

pub use crate::qwen4::{pieces, Picture, Piece, Plan, Saved, Stay, CHUNK};
pub(crate) use crate::qwen4::serial;
use crate::gpu::Gpu;
use crate::sampling::{Draws, Row};
use crate::tune;
use std::any::Any;
use std::io;
use std::ops::Range;

/// A conversation's context parked in RAM: the model that gave it lays it out as it likes, and alone takes it back.
pub struct Parked {
    /// The RAM it takes.
    pub bytes: u64,
    /// Its end: the next token was at this position. The places before it that it can go back to, in order.
    end: usize,
    places: Vec<usize>,
    context: Box<dyn Any>,
}

/// What an error stands for (`io::Error::get_ref`) behind which nothing that the model computed so far is to be kept: its numbers were broken, and what came before
/// them may be as wrong without a word.
#[derive(Debug)]
pub struct Broken(pub String);

impl std::fmt::Display for Broken {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Broken {}

/// What a park of the context takes (`Model::park_need`), reckoned once and given to `Model::park`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Need {
    /// The RAM.
    pub bytes: u64,
    /// What the model read back from the card to reckon it, where it did: the slots of its pools that the context takes (qwen4/park.rs).
    pub(crate) pool: Option<usize>,
}

impl Need {
    pub(crate) fn of(bytes: u64) -> Need {
        Need { bytes, pool: None }
    }
}

impl Parked {
    pub(crate) fn new(context: impl Any, end: usize, places: Vec<usize>, bytes: u64) -> Parked {
        Parked { bytes, end, places, context: Box::new(context) }
    }

    /// Where it would go on from, taken back, for a prompt that shares its first `shared` tokens (`Model::goes_on_from`).
    pub fn goes_on_from(&self, shared: usize) -> usize {
        crate::qwen4::goes_on_from(self.places.iter().copied(), self.end, shared)
    }

    /// What `new` was given, by the model that gave it.
    pub(crate) fn context<T: Any>(self) -> T {
        *self.context.downcast().expect("a context that this model parked")
    }
}

pub trait Model {
    /// The positions the context has room for.
    fn ctx(&self) -> usize;

    /// The tokens of the vocabulary.
    fn vocab(&self) -> usize;

    /// The positions the context holds: the next token is at this one.
    fn pos(&self) -> usize;

    /// Where the load's kernel shapes came from.
    fn tune(&self) -> tune::State;

    /// Runs `tokens` from the context's end on; the logits after the last of them.
    fn batch(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>>;

    /// Runs `token` and gives `pick` the logits after it; `pick` answers with the next token and whether to go on. While it
    /// does, a model that drafts may run that token too and ask again within the call. The last token picked is not run.
    /// `pick`'s second argument: the token the pass itself writes there, where it decides, else None.
    fn write(&mut self, token: u32, pick: &mut dyn FnMut(Row, Option<u32>) -> (u32, bool)) -> io::Result<()>;

    /// Goes back to the last place at or before `pos` that the model can go on from, and returns it; the caller runs the
    /// tokens from there again. After a `batch` or `write` that failed, this makes the context whole again.
    fn rewind(&mut self, pos: usize) -> usize;

    /// Where `rewind` would go for a prompt that shares the context's first `shared` tokens.
    fn goes_on_from(&self, shared: usize) -> usize;

    /// How a prompt is cut into calls of `batch` (server/request.rs `feed`): the pieces a call takes, a piece's most
    /// positions, and the shortest piece that goes in a pair (`pieces`).
    fn call_pieces(&self) -> (usize, usize, usize);

    /// Where a model reads long spans between `stays` cuts faster in one call (layer-outer prefill):
    /// `(min_tokens, max_call)`. `None` leaves `feed` splitting into `call_pieces`.
    fn outer_span(&self) -> Option<(usize, usize)> {
        None
    }

    /// Keeps the place where the context ends to go back to, until the next call with the same `stay`.
    fn pin(&mut self, stay: Stay);

    /// `batch` for tokens that others follow at once: nobody reads their logits.
    fn batch_on(&mut self, tokens: &[u32]) -> io::Result<()> {
        self.batch(tokens).map(drop)
    }

    /// `batch`, or `batch_on` where the logits are not wanted (none are then given), of one piece, that may ask `on` in its midst whether
    /// to go on, with the share of the piece that is done. None: it was told not to, and the context is what it was before the call.
    /// For a model whose pieces take seconds; the others ask nothing.
    fn batch_while(&mut self, tokens: &[u32], logits: bool, _on: &mut dyn FnMut(f64) -> bool) -> io::Result<Option<Vec<f32>>> {
        if logits { self.batch(tokens).map(Some) } else { self.batch_on(tokens).map(|()| Some(vec![])) }
    }

    /// Said before a call of `batch_on`: the tokens of the call after it, for a model that reads ahead for them.
    fn batch_next(&mut self, _tokens: &[u32]) {}

    /// Whether long prompts are read in 16 bits (KEYHOLE_READ16, crate::mma::rounded), or replies written so: the context is then not what an exact read leaves.
    fn rounds(&self) -> bool {
        false
    }

    /// Forgets the context, and whatever else a reply depends on; how many experts were read back for that.
    fn restart(&mut self) -> io::Result<usize> {
        self.rewind(0);
        Ok(0)
    }

    /// Whether a reply depends on more than the context, so that only `restart` makes it repeat.
    fn no_wait(&self) -> bool {
        false
    }

    /// Makes the memory of every place `rewind` can go back to, so that no request waits for it; its bytes of RAM.
    fn checkpoints_ahead(&mut self) -> u64 {
        0
    }

    /// Said before each pass of `write`, for a model that drafts. `sampled`: None where the most likely token is taken, else
    /// whether what is being written is a call. `draws`: the next draws, where every token of the pass is drawn.
    fn drawing(&mut self, _sampled: Option<bool>, _draws: Option<Draws>) {}

    /// Said before each pass of `write`: how far below a position's greatest logit its picks look (`Sampler::reach`); None: they may ask for any.
    fn looking(&mut self, _reach: Option<f64>) {}

    /// Said with it: how many of a position's greatest logits its picks weigh at the most (`Sampler::most`); None: they may ask for any.
    fn weighing(&mut self, _most: Option<usize>) {}

    /// Whether a drafting head is loaded.
    fn has_head(&self) -> bool {
        false
    }

    /// A line for the log after a reply: what the cache of old keys and values did, where there is one.
    fn kvram_report(&self) -> Option<String> {
        None
    }

    /// Of a model that takes pictures, the width of a picture's rows and the token that stands at each of its places.
    fn pictures(&self) -> Option<(usize, u32)> {
        None
    }

    /// The pictures of the sequence from here on, in order (`Picture`).
    fn see(&mut self, _pictures: Vec<Picture>) {}

    /// Gives at least `bytes` more of the RAM that the experts have back to the system, for the encoder of the model's pictures and until
    /// `take_back`; returns the bytes that went. Of a model whose experts fill the PC's RAM; the others give nothing.
    fn lend(&mut self, _bytes: u64) -> io::Result<u64> {
        Ok(0)
    }

    /// The experts have it again, as far as the PC does.
    fn take_back(&mut self) {}

    /// The card the model runs on, for its pictures' encoder; None where it runs on none, or takes no pictures.
    fn gpu(&self) -> Option<&Gpu> {
        None
    }

    /// Why no conversation can be parked in RAM, or None. The three that follow are called only where it is None.
    fn park_refused(&self) -> Option<&'static str> {
        Some("this model's conversations cannot be parked")
    }

    /// What `park` with the same `shared` would take.
    fn park_need(&self, _shared: usize) -> Need {
        Need::of(0)
    }

    /// The context as a copy in RAM, for a prompt that keeps its first `shared` tokens; None where there is no RAM for it. The
    /// copy is there when this returns, and when `unpark` does the context is. `need`: what `park_need` gave for the same
    /// `shared`, nothing run since.
    fn park(&mut self, _shared: usize, _need: Need) -> Option<Parked> {
        None
    }

    /// Takes a parked context back in the place of the one held; `tokens` are its own. Refused, it changes nothing.
    fn unpark(&mut self, _parked: Parked, _tokens: &[u32]) -> io::Result<()> {
        Err(refused())
    }

    /// How a context lies in the files of a chat kept on the drive (`server/saved.rs`), or why none can be kept. The seven
    /// from `states` on are called only where it gives a plan.
    fn plan(&self) -> Result<Plan, &'static str> {
        Err("this model's chats cannot be kept")
    }

    /// The first position the context went back to since this was last asked, or None: what a file of the chat holds from there
    /// on is no longer the context's.
    fn went_back(&mut self) -> Option<usize> {
        None
    }

    /// The places of the context that `rewind` can go back to, in order.
    fn states(&self) -> Vec<Saved> {
        vec![]
    }

    /// The context's end as a state.
    fn end(&self) -> Saved {
        Saved { serial: 0, pos: self.pos(), before: [None; 2], stay: None }
    }

    /// Where the context's pictures stand: [first place, columns, rows] each.
    fn pictures_held(&self) -> Vec<[usize; 3]> {
        vec![]
    }

    /// Whether every row of the context can be read out (`rows_out`).
    fn rows_whole(&self) -> io::Result<()> {
        Err(refused())
    }

    /// The rows of the context's `blocks` of four positions, all of one chunk: their bytes to `put`, with their place in the
    /// rows' file.
    fn rows_out(&mut self, _plan: &Plan, _blocks: Range<usize>, _put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<()> {
        Err(refused())
    }

    /// The bytes of the state of number `serial`, or with None of the context's end, to `put` with their place in its file.
    /// False where there is no such state any more.
    fn state_out(&mut self, _serial: Option<u64>, _put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<bool> {
        Err(refused())
    }

    /// Takes a kept context back in the place of the one held: `fill` gives the bytes of its files. The context then ends at
    /// the last of `states`; an error leaves none.
    fn take_saved(&mut self, _plan: &Plan, _states: &[Saved], _pictures: &[[usize; 3]], _tokens: &[u32], _fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> {
        Err(refused())
    }
}

/// The error of what a model has not, where it was asked for all the same.
fn refused() -> io::Error {
    io::Error::other("this model's contexts cannot be copied out or taken back")
}
