//! Anthropic's Messages API, for Claude Code, beside OpenAI's chat-completions API of `server.rs`:
//!
//!   POST /v1/messages                system (a string or text blocks), messages (content a string or blocks:
//!                                    text, image, thinking, tool_use, tool_result with content a string or text
//!                                    and image blocks and is_error), tools (name, description, input_schema),
//!                                    tool_choice, max_tokens, temperature, top_p, top_k, stream, output_config.effort
//!   POST /v1/messages/count_tokens   {"input_tokens": N}: the tokens of the prompt /v1/messages would run
//!
//! With `serve --shed` (server.rs), the reply to a request at which stale parts of the history leave has
//! `keyhole_shed`: {"steps": the steps put into the short form, "from": the prompt's tokens without that,
//! "to": its tokens now} in its `usage`: in `message_start`, before the prompt is read again, and in
//! `message_delta`; and a count of such a request has it beside `input_tokens`, which is the shed prompt's.
//! A count changes nothing: the server remembers a shed when it serves the request.
//!
//! A request becomes the conversation a chat-completions request becomes (`conversation::Message`), and the
//! reply comes from the same loop (`Server::generate`): only the shapes are this API's, and they are those
//! Claude Code 2.1.332 was seen to take (`lab/client.py`): the six events of a stream, one block per kind
//! of piece in the reply (thinking, text, tool_use), a call's arguments in input_json_delta; and `ping`
//! when the stream has said nothing for a while (`PING`), as the API sends it.
//!
//! The model's reasoning goes out as a thinking block, and Claude Code sends the block back as it was
//! given (`lab/client.py record --think`), so the reasoning before a call is rendered again as the model
//! wrote it and the context keeps its tokens. The kept tokens are `usage.cache_read_input_tokens` and the
//! tokens run `input_tokens`, as the API counts them: the prompt is the sum of the two.
//!
//! Choices: output_config.effort is read as chat completions' reasoning_effort is (`request::effort`), the word being the
//! template's instruction alone, with no cap of its own (`server.rs`); `thinking` {"type": "disabled"} turns the
//! reasoning off. A tool result with is_error starts with "Error: ".
//! tool_choice is taken as in server.rs, any as OpenAI's "required" and tool as a named function.
//! Ignored: thinking (but for Qwen's off), context_management, metadata, cache_control, and the model's
//! name, which the reply repeats. Two of them on purpose (docs/prior-art.md, "Taking stale parts out of a
//! conversation's history"). `cache_control` marks where a client wants the API to keep a prefix: this server keeps
//! the longest start a prompt shares with its context unasked, and `cache_read_input_tokens` says how much that
//! was. `context_management` as Claude Code sends it, {"edits": [{"type": "clear_thinking_20251015", "keep":
//! "all"}]}, asks that no thinking be cleared: without `--shed` none is; with it the server's flag wins, since
//! the field goes to every server alike and the flag is the choice of who runs this one (the reply says what was
//! shed). Claude Code's first system block, `x-anthropic-billing-header: ...`,
//! changes with a session's first message and says nothing to the model: it is left out, so that a new
//! session in the same directory keeps the start the last one left. Never refused: a picture (the model sees
//! it where the server was given Qwen's vision part, and it is a line of text otherwise, server.rs "Pictures";
//! a request of more than 256 pictures for the vision part is refused, `pictures::MOST_PICTURES`)
//! and a block of any other type (a document: a line of text in a user's message, left out of an assistant's),
//! since a client sends them again with every request. Refused with invalid_request_error:
//! a conversation that leaves no room for a token in the
//! context, in the API's words ("prompt is too long: N tokens > M maximum"), on which Claude Code compacts,
//! and one that leaves less room than `max_tokens` asks for ("input length and `max_tokens` exceed
//! context limit: X + Y > Z ..."), on which it asks for less or compacts (`fits`).

pub(super) use convert::prompt;
use convert::{content, Blocks};
use super::generate::Reply;
use super::http::{gone, Outbox, PING};
use super::repeats::own;
use super::request::{judged, left_out, unread, Own, Refused};
use super::shed::rendered;
use super::wire::{Client, Refusal};
use super::{call_id, request_id, Api, Server};
use crate::json::{object, Json};
use std::io;
use std::time::Instant;

mod convert;
#[cfg(test)]
mod tests;

/// A prompt of `tokens` tokens that a context of `ctx` does not hold, in the API's words.
pub(super) fn too_long(tokens: usize, ctx: usize) -> String {
    format!("prompt is too long: {tokens} tokens > {} maximum", ctx - 1)
}

/// Whether a prompt of `prompt` tokens and the `limit` tokens asked for at most (`max_tokens`) fit a
/// context of `ctx`; if not, the API's words for it, which Claude Code reads: on the first it shortens
/// the conversation, on the second it asks for less or shortens (`lab/window.py`, results/clients.md).
/// Without the second, a reply could run into the end of the context, and Claude Code ends a session there.
pub(super) fn fits(prompt: usize, limit: usize, ctx: usize) -> Result<(), String> {
    if prompt >= ctx {
        Err(too_long(prompt, ctx))
    } else if limit != usize::MAX && limit > ctx - prompt {
        // (`prompt + limit` would wrap for a limit near usize::MAX, and pass.)
        Err(format!("input length and `max_tokens` exceed context limit: {prompt} + {limit} > {ctx}, decrease input length or `max_tokens` and try again"))
    } else {
        Ok(())
    }
}

impl Server {
    pub(super) fn messages(&mut self, client: &Client, body: &[u8]) -> io::Result<()> {
        if self.structured.poisoned { return client.refuse(&super::structured::restart_required()); }
        let (s, ctx) = (client.s, self.m.ctx());
        // The log says why a session of Claude Code ended: the refusal's kind and its counts (`Refused`), never text
        // from the request; the client's reply has the message.
        let refuse = |kind: Refused, why: Refusal| {
            eprintln!("a request refused: {}", kind.line());
            client.refuse(&why)
        };
        let t0 = std::time::Instant::now(); // with KEYHOLE_TIMES, what the request costs before its read
        let (body, looks) = match self.looked(s, body) {
            Ok(looked) => looked,
            Err(Some((kind, message))) => return refuse(kind, message.into()),
            Err(None) => return Ok(()), // the client has gone
        };
        // The Messages API has no token log-probabilities.
        if body.get("logprobs") == Some(&Json::Bool(true)) {
            return refuse(Refused::Field { name: "logprobs" }, Refusal::from("logprobs must be false: the Messages API does not give the tokens' probabilities".to_string()).of("logprobs"));
        }
        if body.get("top_logprobs").and_then(Json::number).is_some_and(|n| n > 0.0) {
            return refuse(Refused::Field { name: "top_logprobs" }, Refusal::from("top_logprobs must be 0: the Messages API does not give the tokens' probabilities".to_string()).of("top_logprobs"));
        }
        // A picture's tokens are the prompt's like any others: a conversation with more of them than the
        // context has room for is refused in the same words, before any picture is encoded.
        let t1 = std::time::Instant::now();
        let mut r = match judged(Api::Messages, self.read(&body, prompt), &body, &self.tok, ctx) {
            Ok(r) => r,
            Err((kind, why)) => return refuse(kind, why),
        };
        self.served += 1;
        let (id, served, start, stream, size, made) = (request_id(Api::Messages, self.start, self.served), self.served, self.start, r.stream, r.prompt.len(), r.made);
        if std::env::var_os("KEYHOLE_TIMES").is_some() {
            let (parsed, read) = (t1.duration_since(t0).as_secs_f64(), t1.elapsed().as_secs_f64());
            let t2 = std::time::Instant::now();
            let kept = self.kept(&r.prompt, &r.marks);
            eprintln!("{id}: before its read, ms: the body parsed {:.1}, the conversation rendered into {size} tokens {:.1}, {kept} of them kept {:.2}", 1e3 * parsed, 1e3 * read, 1e3 * t2.elapsed().as_secs_f64());
        }
        let left = left_out(&body, self.format);
        if !left.is_empty() {
            eprintln!("{id}: answered without what the engine has not: {}", left.join(", "));
        }
        let looks = self.accept(&r, looks);
        let pictures = looks.len();
        match self.see(&id, &|| gone(s), looks, &r.prompt) {
            Ok(seen) => (r.pictures, r.marks) = seen,
            Err(Some(message)) => return refuse(Refused::Pictures { pictures }, message.into()),
            Err(None) => return Ok(()), // the client has gone
        }
        let model = body.get("model").cloned().unwrap_or_else(|| self.name.as_str().into());
        // With `keyhole_shed` if this request made room (server.rs): in the stream's first event, before the
        // prompt is read again, and in the usage at the end.
        let usage = |kept: usize, output: usize| {
            let mut members = vec![("input_tokens".to_string(), Json::from(size - kept)), ("cache_creation_input_tokens".into(), 0usize.into()), ("cache_read_input_tokens".into(), kept.into()), ("output_tokens".into(), output.into())];
            members.extend(made.map(|made| ("keyhole_shed".to_string(), made.json())));
            Json::Object(members)
        };
        if stream {
            let message = object([
                ("id", id.as_str().into()),
                ("type", "message".into()),
                ("role", "assistant".into()),
                ("model", model.clone()),
                ("content", Json::Array(vec![])),
                ("stop_reason", Json::Null),
                ("stop_sequence", Json::Null),
                ("usage", usage(self.kept(&r.prompt, &r.marks), 0)),
            ]);
            if client.stream().is_err() || client.send(&object([("type", "message_start".into()), ("message", message)])).is_err() {
                return Ok(()); // the client has gone already
            }
        }
        self.moments.started = Some(Instant::now());
        let (mut blocks, mut sent, mut out) = (Blocks::default(), Instant::now(), Outbox::new(s)); // when an event last went out, and what is to go
        let replied = self.generate(s, r, &id, None, &mut |piece, calls| {
            let events = match piece {
                _ if !stream => return true,
                Some(piece) => blocks.push(piece, &call_id(Api::Messages, start, served, calls.saturating_sub(1))),
                None if out.is_empty() && sent.elapsed() >= PING => vec![object([("type", "ping".into())])],
                None => vec![],
            };
            events.iter().for_each(|e| out.push(&client.event(e)));
            if piece.is_some() || out.is_empty() {
                return true;
            }
            sent = Instant::now();
            out.send()
        });
        out.send(); // what the reply said last
        let Reply { answer, finish, stopped, kept, written, .. } = match replied {
            Ok(reply) => reply,
            Err(e) => return self.failed(client, &id, e),
        };
        if finish == "gone" {
            return Ok(());
        }
        let stop = match (finish, &stopped) {
            (_, Some(_)) => "stop_sequence",
            ("tool_calls", _) => "tool_use",
            ("length", _) => "max_tokens",
            _ => "end_turn",
        };
        let stopped = stopped.map_or(Json::Null, Json::from);
        let output = written + (finish != "length") as usize; // the token that ended the turn counts
        if stream {
            let mut events = blocks.close();
            events.push(object([("type", "message_delta".into()), ("delta", object([("stop_reason", stop.into()), ("stop_sequence", stopped)])), ("usage", usage(kept, output))]));
            events.push(object([("type", "message_stop".into())]));
            for e in &events {
                client.send(e)?;
            }
            let ended = client.end();
            if let Some(line) = self.moments.line(&id) {
                eprintln!("{line}");
            }
            return ended;
        }
        let message = object([
            ("id", id.into()),
            ("type", "message".into()),
            ("role", "assistant".into()),
            ("model", model),
            ("content", content(&answer, start, served)),
            ("stop_reason", stop.into()),
            ("stop_sequence", stopped),
            ("usage", usage(kept, output)),
        ]);
        client.whole(&message)
    }

    /// The tokens of the prompt `/v1/messages` would run for this body now: shed, if that request would be
    /// (then with `keyhole_shed` beside the count, as that reply's usage will have it). A count changes
    /// nothing: the server remembers a shed when it serves the request, and a client may count, send
    /// something else, and count again.
    pub(super) fn count_tokens(&self, client: &Client, body: &[u8]) -> io::Result<()> {
        let (b, _) = match self.looked(client.s, body) {
            Ok(looked) => looked,
            Err(Some((kind, message))) => {
                eprintln!("a count refused: {}", kind.line());
                return client.refuse(&message.into());
            }
            Err(None) => return Ok(()), // the client has gone
        };
        let turns: Own = &mut |before, m| if self.format.parts() { self.own_turn(before, m) } else { own(&self.turns, &self.held, before, m) };
        match rendered(self.shed, self.edge, &mut |short| prompt(&self.tok, self.format, &b, &mut *turns, short)) {
            Ok(((p, ..), _, made)) => {
                let mut count = vec![("input_tokens".to_string(), Json::from(p.len()))];
                count.extend(made.map(|made| ("keyhole_shed".to_string(), made.json())));
                client.whole(&Json::Object(count))
            }
            Err(why) => {
                let (kind, why) = unread(Api::Messages, why.into(), &b, &self.tok, self.m.ctx());
                eprintln!("a count refused: {}", kind.line());
                client.refuse(&why)
            }
        }
    }
}
