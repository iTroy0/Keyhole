//! An answer in the shapes of the API it was asked by: a refusal, a stream's head, its events and its end.

use super::http::{chunked, reply};
use super::Api;
use crate::json::{object, Json};
use std::cell::Cell;
use std::io::{self, Write};
use std::net::TcpStream;

/// Why a request gets no answer: the HTTP status, the words for the person, and for the program, where OpenAI's API has
/// them, the field it is about (`param`) and the reason as a word (`code`), which clients look for.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Refusal {
    pub(super) status: u16,
    pub(super) message: String,
    pub(super) param: Option<&'static str>,
    pub(super) code: Option<&'static str>,
}

impl Refusal {
    pub(super) fn new(status: u16, message: impl Into<String>) -> Refusal {
        Refusal { status, message: message.into(), param: None, code: None }
    }

    /// About the field `param`.
    pub(super) fn of(self, param: &'static str) -> Refusal {
        Refusal { param: Some(param), ..self }
    }

    pub(super) fn code(self, code: &'static str) -> Refusal {
        Refusal { code: Some(code), ..self }
    }

    /// The words of the log for one refused before its request reached a handler: a kind, and no text of the request.
    pub(super) fn line(&self) -> &'static str {
        match self.status {
            401 => "it came from another device, without the key",
            403 => "it came from a web page, or under a name that is not this PC's",
            404 | 405 => "there is no such request",
            408 => "it did not come whole in time",
            413 => "its body is larger than the server takes",
            415 => "its body is compressed",
            503 => "the bodies of the requests before it take the room for its own",
            _ if self.message == super::http::TLS => "it came by https://, and the engine's address begins with http://",
            _ => "it could not be read",
        }
    }

    /// The error's type, as `api` names it.
    fn kind(&self, api: Api) -> &'static str {
        match (self.status, api) {
            (401, _) => "authentication_error",
            (403, _) => "permission_error",
            (404, Api::Messages) => "not_found_error",
            (413, Api::Messages) => "request_too_large",
            (503, _) => "overloaded_error",
            (500.., Api::Chat) => "server_error",
            (500.., Api::Messages) => "api_error",
            _ => "invalid_request_error",
        }
    }

    /// The error as `api` sends one: the body of an answer of its status, or the data of a stream's error event.
    pub(super) fn body(&self, api: Api) -> Json {
        let word = |w: Option<&'static str>| w.map_or(Json::Null, Json::from);
        let (kind, message) = (("type", self.kind(api).into()), ("message", self.message.as_str().into()));
        match api {
            Api::Chat => object([("error", object([message, kind, ("param", word(self.param)), ("code", word(self.code))]))]),
            Api::Messages => object([("type", "error".into()), ("error", object([kind, message]))]),
        }
    }
}

/// A refusal in words alone is of a request that cannot be answered as it is.
impl From<String> for Refusal {
    fn from(message: String) -> Refusal {
        Refusal::new(400, message)
    }
}

/// The client of a request, at the other end of its connection: what goes out to it is in the shapes of the API it asked
/// by, and a refusal is one also where the head of a stream has gone out before.
pub(super) struct Client<'a> {
    pub(super) s: &'a TcpStream,
    pub(super) api: Api,
    streams: Cell<bool>, // the head of a stream has gone out
}

impl<'a> Client<'a> {
    /// `streams`: the head of its stream has gone out already, while the request waited.
    pub(super) fn new(s: &'a TcpStream, api: Api, streams: bool) -> Client<'a> {
        Client { s, api, streams: Cell::new(streams) }
    }

    fn put(&self, bytes: &str) -> io::Result<()> {
        (&mut &*self.s).write_all(bytes.as_bytes())
    }

    /// The head of a stream, once.
    pub(super) fn stream(&self) -> io::Result<()> {
        if self.streams.replace(true) {
            return Ok(());
        }
        self.put("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n")
    }

    /// The text of one event of a stream: with its name in the Messages API, which is its data's type.
    pub(super) fn event(&self, data: &Json) -> String {
        match self.api {
            Api::Chat => format!("data: {data}\n\n"),
            Api::Messages => format!("event: {}\ndata: {data}\n\n", data.get("type").and_then(Json::str).unwrap_or("")),
        }
    }

    /// One event of a stream, as one chunk of its body.
    pub(super) fn send(&self, data: &Json) -> io::Result<()> {
        self.put(&chunked(&self.event(data)))
    }

    /// A sign of life in a stream that has nothing else to say, which its reader passes over: the Messages API's `ping`, and
    /// in chat completions, which has no event for it, a comment that says what the engine is `doing`. What stands between
    /// this PC and the client (a proxy, a forwarder) often ends a connection that says nothing for a minute, and a long prompt
    /// takes longer to read.
    pub(super) fn alive(&self, doing: &str) -> io::Result<()> {
        match self.api {
            Api::Chat => self.put(&chunked(&format!(": {doing}\n\n"))),
            Api::Messages => self.send(&object([("type", "ping".into())])),
        }
    }

    /// The end of a stream: chat completions' last event, and the body's last chunk.
    pub(super) fn end(&self) -> io::Result<()> {
        if self.api == Api::Chat {
            self.put(&chunked("data: [DONE]\n\n"))?;
        }
        self.put("0\r\n\r\n")
    }

    /// The whole answer of a request that does not stream.
    pub(super) fn whole(&self, body: &Json) -> io::Result<()> {
        reply(self.s, 200, &body.to_string())
    }

    /// The request is not answered, or no further: an answer of the refusal's status, or in a stream an error event and the
    /// stream's end, as either API ends one that fails.
    pub(super) fn refuse(&self, r: &Refusal) -> io::Result<()> {
        if !self.streams.get() {
            return reply(self.s, r.status, &r.body(self.api).to_string());
        }
        self.send(&r.body(self.api))?;
        self.end()
    }
}
