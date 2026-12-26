//! A request looked at while it waits for the model (door.rs, `beside`): what is wrong with it is found on its own
//! connection's thread, so that its client hears of it at once and not when the reply before it has ended.

use super::conversation::Message;
use super::door::To;
use super::pictures::look;
use super::request::{judged, parse, prompt, request, Refused, Render};
use super::shed::Edge;
use super::wire::Refusal;
use super::{messages, Api, Format};
use crate::json::Json;
use crate::sampling::Sampling;
use crate::tokenizer::Tokenizer;
use std::sync::Arc;

/// What reading a request takes of the server beside the model and the context it holds.
pub(super) struct Reads {
    pub(super) tok: Arc<Tokenizer>,
    pub(super) format: Format,
    pub(super) sampling: Sampling,
    pub(super) model_sampling: bool,
    pub(super) vocab: usize,
    pub(super) ctx: usize,
    pub(super) sheds: bool, // the server renders old steps short: a prompt too long here may fit there
}

impl Reads {
    /// Whether the request in `body` streams its answer; or what it is refused with, the kind for the log and the words for
    /// its client. The prompt is rendered as the template writes it, without the model's own turns, which only the server
    /// knows: a conversation that passes the context by so little that these could tell is left to the server's own count.
    /// Its pictures are lines of text here, as without a vision file: what they take of the context is the server's to count,
    /// which looks at them, and a size that the client wrote into one is taken out (`pictures::GRID`).
    pub(super) fn look(&self, to: To, body: &[u8]) -> Result<bool, (Refused, Refusal)> {
        let (api, render): (Api, Render) = match to {
            To::Chat => (Api::Chat, prompt),
            To::Messages | To::Count => (Api::Messages, messages::prompt),
            To::Forget | To::Saved => return Ok(false),
        };
        let mut body = parse(body, self.ctx).map_err(|(kind, why)| (kind, why.into()))?;
        let _ = look(None, &mut body, &|| false);
        let none = &mut |_: &[u32], _: &Message| None;
        if to == To::Count {
            let count = render(&self.tok, self.format, &body, none, 0).map(|_| false);
            return count.map_err(|why| super::request::unread(api, why.into(), &body, &self.tok, self.ctx));
        }
        let streams = body.get("stream") == Some(&Json::Bool(true));
        let read = request(&self.tok, self.format, self.sampling, self.model_sampling, self.vocab, &body, render, none, (None, Edge::default()));
        match judged(api, read, &body, &self.tok, self.ctx) {
            Err((Refused::Context { prompt, asked, ctx }, _)) if self.sheds || prompt.saturating_add(asked.unwrap_or(0)) <= ctx + ctx / 100 => Ok(streams),
            judged => judged.map(|_| streams),
        }
    }
}
