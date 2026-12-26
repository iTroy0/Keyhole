use super::http::foreign;
use super::scripted::{self, Script, Scripted};
use super::{Door, Format, Server};
use crate::json::Json;
use crate::sampling::Sampling;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{atomic::Ordering::Relaxed, Arc};
use std::time::{Duration, Instant};

mod mistral;
mod nemo;

/// The whole server on a model that writes what its requests say (scripted.rs), at an address of this PC until the tests'
/// process ends.
struct Served {
    at: SocketAddr,
    script: Arc<Script>,
}

/// A server of the scripted model with a context of `ctx` tokens (a byte is one), `set` to be as a start's flags would.
fn served(format: Format, ctx: usize, set: impl FnOnce(&mut Server) + Send + 'static) -> Served {
    served_on(TcpListener::bind("127.0.0.1:0").unwrap(), format, ctx, set)
}

fn served_on(listener: TcpListener, format: Format, ctx: usize, set: impl FnOnce(&mut Server) + Send + 'static) -> Served {
    let script = Arc::new(Script::default());
    let own = script.clone();
    let at = serves(listener, move || {
        let g = scripted::head_of(format);
        let mut server = Server::new(Box::new(Scripted::new(&g, ctx, own)), &g, format, "scripted".into());
        set(&mut server);
        server
    });
    Served { at, script }
}

/// The address of the server that `made` makes, in the thread that runs it.
fn serves(listener: TcpListener, made: impl FnOnce() -> Server + Send + 'static) -> SocketAddr {
    let door = Door::open(listener, String::new()).unwrap();
    let at = door.at;
    std::thread::spawn(move || made().run(door));
    ask(at, "GET /v1/models HTTP/1.1\r\n\r\n"); // which waits for the load
    at
}

/// An answer: its status, its head's lines, its body with a chunked one's chunks joined, and whether it came to its end
/// (the chunk of 0, or as many bytes as its head says).
#[derive(Debug)]
struct Said {
    status: u16,
    head: String,
    body: String,
    whole: bool,
}

impl Said {
    fn of(raw: &str) -> Said {
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap_or_else(|| panic!("no answer's head: {raw:?}"));
        let status = head.split(' ').nth(1).and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("{head}"));
        let mut said = Said { status, head: head.into(), body: rest.into(), whole: false };
        if said.header("transfer-encoding") == Some("chunked") {
            let (chunks, ended) = chunks(rest);
            (said.body, said.whole) = (chunks.concat(), ended);
        } else {
            said.whole = said.header("content-length") == Some(rest.len().to_string().as_str());
        }
        said
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.head.lines().skip(1).filter_map(|l| l.split_once(": ")).find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v)
    }

    fn json(&self) -> Json {
        Json::parse(self.body.trim()).unwrap_or_else(|e| panic!("{e}: {self:?}"))
    }

    /// The value at a path of its JSON, such as `choices.0.message.content`, as JSON text; "" where there is none.
    fn get(&self, path: &str) -> String {
        at(&self.json(), path)
    }

    /// A stream's events: each one's name ("" without one) and its data, comments left out.
    fn events(&self) -> Vec<(String, String)> {
        self.body.split("\n\n").filter(|e| !e.is_empty()).filter_map(|e| {
            let line = |name: &str| e.lines().find_map(|l| l.strip_prefix(name)).unwrap_or("").to_string();
            let (event, data) = (line("event: "), line("data: "));
            (!data.is_empty()).then_some((event, data))
        }).collect()
    }
}

/// The value at `path` of `v` (`Said::get`).
fn at(v: &Json, path: &str) -> String {
    let found = path.split('.').try_fold(v, |v, key| match v {
        Json::Array(items) => items.get(key.parse::<usize>().ok()?),
        _ => v.get(key),
    });
    found.map_or(String::new(), Json::to_string)
}

/// A chunked body's chunks, and whether it ended with the chunk of 0.
fn chunks(mut t: &str) -> (Vec<String>, bool) {
    let mut out = vec![];
    while let Some((size, rest)) = t.split_once("\r\n") {
        let n = usize::from_str_radix(size, 16).expect("a chunk's size");
        if n == 0 {
            return (out, rest == "\r\n");
        }
        assert_eq!(&rest[n..n + 2], "\r\n");
        out.push(rest[..n].to_string());
        t = &rest[n + 2..];
    }
    (out, false)
}

impl Served {
    /// A POST of `body`, sent and not yet answered.
    fn send(&self, path: &str, body: &str) -> TcpStream {
        use std::io::Write;
        let mut c = TcpStream::connect(self.at).unwrap();
        c.write_all(format!("POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", self.at, body.len()).as_bytes()).unwrap();
        c
    }

    fn post(&self, path: &str, body: &str) -> Said {
        read(self.send(path, body))
    }

    /// A chat-completions request of one message that has the model write `reply`, with `more` fields.
    fn chat(&self, reply: &str, more: &str) -> Said {
        self.post("/v1/chat/completions", &format!(r#"{{"messages": [{{"role": "user", "content": {}}}]{more}}}"#, Json::from(format!("«{reply}»"))))
    }

    /// The same of the Messages API.
    fn message(&self, reply: &str, more: &str) -> Said {
        self.post("/v1/messages", &format!(r#"{{"model": "m", "max_tokens": 1000, "messages": [{{"role": "user", "content": {}}}]{more}}}"#, Json::from(format!("«{reply}»"))))
    }
}

/// A connection's whole answer.
fn read(mut c: TcpStream) -> Said {
    use std::io::Read;
    let mut raw = String::new();
    c.read_to_string(&mut raw).unwrap();
    Said::of(&raw)
}

/// The whole way of a request, from its connection to its answer's last byte, by both APIs, streamed and not.
#[test]
fn a_request_goes_its_whole_way() {
    let s = served(Format::Qwen, 8192, |_| ());
    let reply = "Hm.\n</think>\n\nHello.";
    let chat = s.chat(reply, "");
    assert_eq!((chat.status, chat.whole, chat.get("choices.0.message.content").as_str(), chat.get("choices.0.message.reasoning_content").as_str(), chat.get("choices.0.finish_reason").as_str()), (200, true, r#""Hello.""#, r#""Hm.""#, r#""stop""#), "{chat:?}");
    let message = s.message(reply, "");
    assert_eq!((message.status, message.get("content").as_str(), message.get("stop_reason").as_str()), (200, r#"[{"type":"thinking","thinking":"Hm.","signature":"keyhole"},{"type":"text","text":"Hello."}]"#, r#""end_turn""#), "{message:?}");
    let events = s.chat(reply, r#", "stream": true"#);
    assert!(events.whole && events.header("content-type") == Some("text/event-stream") && events.events().last().unwrap().1 == "[DONE]", "{events:?}");
    let events: Vec<String> = s.message(reply, r#", "stream": true"#).events().into_iter().map(|e| e.0).collect();
    assert_eq!((events[0].as_str(), events[1].as_str(), events[events.len() - 2].as_str(), events[events.len() - 1].as_str()), ("message_start", "content_block_start", "message_delta", "message_stop"));
    // The conversation goes on from what the context holds.
    let on = format!(r#"{{"messages": [{{"role": "user", "content": {}}}, {{"role": "assistant", "content": "Hello."}}, {{"role": "user", "content": "«Hm.\n</think>\n\nBye.»"}}]}}"#, Json::from(format!("«{reply}»")));
    let on = s.post("/v1/chat/completions", &on);
    assert_eq!(on.get("choices.0.message.content"), r#""Bye.""#);
    assert!(on.get("usage.prompt_tokens_details.cached_tokens").parse::<usize>().unwrap() > 200, "{on:?}");
    assert!(s.script.held.lock().unwrap().contains("Hello.<|im_end|>\n<|im_start|>user\n«Hm."), "the model's own turn");
}

/// A conversation past the context is refused in the words each API's clients know, whether its tokens were counted or its
/// text was too long to be. OpenAI's sentence is the one litellm looks for (`is_error_str_context_window_exceeded`), and
/// the two numbers of Anthropic's the ones Claude Code does (`prompt is too long\W{0,3}\d+ tokens? > \d+` in its binary).
#[test]
fn a_context_that_overflows_is_said_in_the_apis_words() {
    let s = served(Format::Qwen, 1024, |_| ());
    let ask = |path: &str, n: usize| s.post(path, &format!(r#"{{"max_tokens": 8, "messages": [{{"role": "user", "content": "{}"}}]}}"#, "7".repeat(n)));
    for (n, tokens) in [(2000, "2238"), (40_000, "at least 2515")] {
        let chat = ask("/v1/chat/completions", n);
        assert_eq!((chat.status, chat.get("error.type").as_str(), chat.get("error.param").as_str(), chat.get("error.code").as_str()), (400, r#""invalid_request_error""#, r#""messages""#, r#""context_length_exceeded""#), "{chat:?}");
        assert!(chat.get("error.message").starts_with(&format!("\"This model's maximum context length is 1024 tokens. However, your messages resulted in {tokens} tokens, ")), "{chat:?}");
    }
    assert_eq!(ask("/v1/messages", 2000).get("error.message"), r#""prompt is too long: 2238 tokens > 1023 maximum""#);
    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        assert_eq!(ask(path, 40_000).get("error.message"), r#""prompt is too long: 2515 tokens > 1023 maximum, by the bytes of its text alone""#, "{path}");
    }
    assert_eq!(ask("/v1/messages", 780).get("error.message"), r#""input length and `max_tokens` exceed context limit: 1018 + 8 > 1024, decrease input length or `max_tokens` and try again""#);
}

/// The text of a call to Read, as the model writes it; the tool as each API declares it.
fn call(path: &str) -> String {
    format!("<tool_call>\n<function=Read>\n<parameter=path>\n{path}\n</parameter>\n</function>\n</tool_call>")
}
const SCHEMA: &str = r#"{"type": "object", "properties": {"path": {"type": "string"}}}"#;
fn chat_tools() -> String {
    format!(r#", "tools": [{{"type": "function", "function": {{"name": "Read", "parameters": {SCHEMA}}}}}, {{"type": "function", "function": {{"name": "List", "parameters": {SCHEMA}}}}}]"#)
}
fn message_tools() -> String {
    format!(r#", "tools": [{{"name": "Read", "input_schema": {SCHEMA}}}, {{"name": "List", "input_schema": {SCHEMA}}}]"#)
}

/// A request for one call at most (`parallel_tool_calls` false, `disable_parallel_tool_use`) gets one: the turn ends behind
/// it, and the context holds the turn as if the model had ended it there. Every call went out before, to a client that runs
/// one a reply.
#[test]
fn one_call_a_reply_where_a_request_asks_for_one() {
    let s = served(Format::Qwen, 8192, |_| ());
    let two = format!("Both.\n</think>\n\nReading.\n\n{}\n{}", call("a.md"), call("b.md"));
    let names = |said: &Said, key: &str| said.body.matches(key).count();
    let both = s.chat(&two, &chat_tools());
    assert_eq!((names(&both, r#""name":"Read""#), both.get("choices.0.finish_reason").as_str()), (2, r#""tool_calls""#), "{both:?}");
    for more in [r#", "parallel_tool_calls": false"#, r#", "parallel_tool_calls": false, "stream": true"#] {
        let one = s.chat(&two, &(chat_tools() + more));
        assert!(names(&one, r#""name":"Read""#) == 1 && one.body.contains(r#""finish_reason":"tool_calls""#) && one.whole && !one.body.contains("b.md"), "{one:?}");
    }
    let one = s.message(&two, &(message_tools() + r#", "tool_choice": {"type": "auto", "disable_parallel_tool_use": true}"#));
    assert_eq!((names(&one, r#""type":"tool_use""#), one.get("content.2.input").as_str(), one.get("stop_reason").as_str()), (1, r#"{"path":"a.md"}"#, r#""tool_use""#), "{one:?}");
    // Sent back with its result, the turn is the model's own: the context goes on behind it.
    let kept = one.get("usage.output_tokens").parse::<usize>().unwrap() + one.get("usage.input_tokens").parse::<usize>().unwrap() + one.get("usage.cache_read_input_tokens").parse::<usize>().unwrap() - 1;
    let on = s.post("/v1/messages", &format!(r#"{{"max_tokens": 99, "messages": [{{"role": "user", "content": {}}}, {{"role": "assistant", "content": {}}}, {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "t", "content": "«Hm.\n</think>\n\nDone.»"}}]}}]{}, "tool_choice": {{"type": "auto", "disable_parallel_tool_use": true}}}}"#, Json::from(format!("«{two}»")), one.get("content"), message_tools()));
    assert_eq!((on.get("content.1.text").as_str(), on.get("usage.cache_read_input_tokens")), (r#""Done.""#, kept.to_string()), "{on:?}");
    // Two calls in one block, or without one: the second ends the reply where it begins.
    let block = format!("Hm.\n</think>\n\n{}", call("a.md").replace("\n</tool_call>", &call("b.md").replace("<tool_call>", "")));
    let one = s.chat(&block, &(chat_tools() + r#", "parallel_tool_calls": false"#));
    assert!(names(&one, r#""name":"Read""#) == 1 && one.get("choices.0.finish_reason") == r#""tool_calls""#, "{one:?}");
}

/// Without tools a reply makes no call, whatever the model writes; and what it had begun of one is not in the conversation
/// that goes on: it stood there, unclosed, between the reply's text and the next message.
#[test]
fn no_call_where_a_request_declares_no_tools() {
    let s = served(Format::Qwen, 8192, |_| ());
    let calls = format!("Hm.\n</think>\n\nLet me see.\n\n{}", call("a.md"));
    for more in ["", r#", "tool_choice": "none""#] {
        let said = s.chat(&calls, more);
        assert_eq!((said.get("choices.0.message.content").as_str(), said.get("choices.0.finish_reason").as_str(), said.get("choices.0.message.tool_calls").as_str()), (r#""Let me see.""#, r#""stop""#, ""), "{more}");
        s.post("/v1/chat/completions", &format!(r#"{{"messages": [{{"role": "user", "content": {}}}, {{"role": "assistant", "content": "Let me see."}}, {{"role": "user", "content": "«Hm.\n</think>\n\nBye.»"}}]{more}}}"#, Json::from(format!("«{calls}»"))));
        let held = s.script.held.lock().unwrap().clone();
        assert!(held.contains("Let me see.<|im_end|>\n<|im_start|>user\n«Hm."), "{held}");
    }
}

/// With `tool_choice` none, as a program asks for a chat's summary, the tools stay in the prompt, and the chat goes on from what
/// the context holds of it: it was read again from its start. The reply is text to its end where the model would make a call,
/// before the text, behind it or in place of it, and whether the call is written as the template has it or without its wrapper.
#[test]
fn a_request_for_text_alone_goes_on_from_the_context() {
    let s = served(Format::Qwen, 8192, |_| ());
    let (first, bare) = (format!("Hm.\n</think>\n\nReading.\n\n{}", call("a.md")), call("b.md").replace("<tool_call>\n", "").replace("\n</tool_call>", ""));
    let told = [
        (format!("Hm.\n</think>\n\n{}In short: a lamp.", call("b.md")), "In short: a lamp."),
        (format!("Hm.\n</think>\n\nIn short: a lamp.{}", call("b.md")), "In short: a lamp."),
        (format!("{}Hm.\n</think>\n\nIn short: a lamp.", call("b.md")), "In short: a lamp."),
        (format!("Hm.\n</think>\n\n{}", call("b.md")), "."),
        (format!("Hm.\n</think>\n\n{bare}"), &bare),
    ];
    for (reply, text) in &told {
        let (user, asks) = (Json::from(format!("«{first}»")), Json::from(format!("Sum it up. «{reply}»")));
        for stream in ["", r#", "stream": true"#] {
            let one = s.chat(&first, &chat_tools());
            let on = s.post("/v1/chat/completions", &format!(r#"{{"messages": [{{"role": "user", "content": {user}}}, {}, {{"role": "tool", "tool_call_id": "c", "content": "A lamp."}}, {{"role": "user", "content": {asks}}}]{}, "tool_choice": "none"{stream}}}"#, one.get("choices.0.message"), chat_tools()));
            assert!(on.status == 200 && on.whole && !on.body.contains("tool_calls") && on.body.contains(r#""finish_reason":"stop""#), "{on:?}");
            let last = if stream.is_empty() { on.json() } else { Json::parse(&on.events().iter().rev().nth(1).unwrap().1).unwrap() };
            let (said, kept) = (if stream.is_empty() { Json::parse(&on.get("choices.0.message.content")).unwrap().text() } else { streamed(&on) }, at(&last, "usage.prompt_tokens_details.cached_tokens"));
            assert_eq!(said, *text, "{on:?}");
            assert!(kept.parse::<usize>().unwrap() > one.get("usage.prompt_tokens").parse::<usize>().unwrap(), "{kept} kept: {on:?}");
            let one = s.message(&first, &message_tools());
            let on = s.post("/v1/messages", &format!(r#"{{"max_tokens": 999, "messages": [{{"role": "user", "content": {user}}}, {{"role": "assistant", "content": {}}}, {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": {}, "content": "A lamp."}}, {{"type": "text", "text": {asks}}}]}}]{}, "tool_choice": {{"type": "none"}}{stream}}}"#, one.get("content"), one.get("content.2.id"), message_tools()));
            assert!(on.status == 200 && on.whole && !on.body.contains("tool_use") && on.body.contains(r#""stop_reason":"end_turn""#), "{on:?}");
            let (said, usage) = match stream.is_empty() {
                true => (Json::parse(&on.get("content.1.text")).unwrap().text(), on.json()),
                false => {
                    let all: Vec<Json> = on.events().iter().map(|e| Json::parse(&e.1).unwrap()).collect();
                    (all.iter().filter_map(|e| Some(e.get("delta")?.get("text")?.text())).collect(), all[all.len() - 2].clone())
                }
            };
            assert_eq!(said, *text, "{on:?}");
            assert!(at(&usage, "usage.cache_read_input_tokens").parse::<usize>().unwrap() > one.get("usage.input_tokens").parse::<usize>().unwrap() + one.get("usage.cache_read_input_tokens").parse::<usize>().unwrap(), "{on:?}");
        }
    }
}

/// A reply's id is not one of another start's, by either API, and stays in the form the log's readers know (`msg_` or
/// `chatcmpl-` and digits: app/host/status.mjs, lab/), its last five digits the count of the requests.
#[test]
fn reply_ids_differ_from_one_start_to_the_next() {
    use super::{request_id, Api};
    assert_eq!((request_id(Api::Messages, 90_007, 12), request_id(Api::Chat, 5, 100_001)), ("msg_1000700012".into(), "chatcmpl-1000600001".into()));
    let ids = |s: &Served| [s.chat("Hm.\n</think>\n\nHello.", "").get("id"), s.message("Hm.\n</think>\n\nHello.", "").get("id")];
    let (one, other) = (ids(&served(Format::Qwen, 2048, |_| ())), ids(&served(Format::Qwen, 2048, |_| ())));
    assert!(one[0] != other[0] && one[1] != other[1], "{one:?} {other:?}"); // of 90,000 starts, the same one
    assert!(one[0].starts_with("\"chatcmpl-") && one[0].ends_with("00001\"") && one[1].starts_with("\"msg_") && one[1].ends_with("00002\""), "{one:?}");
}

/// The text of a chat-completions stream: its deltas' contents joined.
fn streamed(said: &Said) -> String {
    said.events().iter().filter_map(|(_, data)| Json::parse(data).ok()).map(|e| at(&e, "choices.0.delta.content")).filter(|t| !t.is_empty()).map(|t| Json::parse(&t).unwrap().text()).collect()
}

/// A request's stop texts end the answer before the first of them, by both APIs, streamed and not, and each says so as its
/// API does. They were passed over, and the answer went on. The thinking is not searched. What was written of the turn
/// behind the stop is not in the conversation that goes on, since the client has not seen it.
#[test]
fn a_stop_text_ends_the_answer() {
    let s = served(Format::Qwen, 8192, |_| ());
    let reply = "One; two; Observation.\n</think>\n\nThought: look.\nObservation: 5; and on.";
    for more in [r#", "stop": "\nObservation:""#, r#", "stop": [";", "\nObservation:"]"#] {
        let said = s.chat(reply, more);
        assert_eq!((said.get("choices.0.message.content").as_str(), said.get("choices.0.finish_reason").as_str(), said.get("choices.0.message.reasoning_content").as_str()), (r#""Thought: look.""#, r#""stop""#, r#""One; two; Observation.""#), "{more}");
        let said = s.chat(reply, &format!(r#"{more}, "stream": true"#));
        assert!(streamed(&said) == "Thought: look." && said.whole && said.body.contains(r#""finish_reason":"stop""#), "{said:?}");
    }
    let said = s.message(reply, r#", "stop_sequences": ["5"]"#);
    assert_eq!((said.get("content.1.text").as_str(), said.get("stop_reason").as_str(), said.get("stop_sequence").as_str()), (r#""Thought: look.\nObservation: ""#, r#""stop_sequence""#, r#""5""#));
    let events = s.message(reply, r#", "stop_sequences": ["5"], "stream": true"#).events();
    assert!(events[events.len() - 2].1.starts_with(r#"{"type":"message_delta","delta":{"stop_reason":"stop_sequence","stop_sequence":"5"},"#), "{events:?}");
    // One that does not come changes nothing, and what was held back for it is there.
    let said = s.message("Hm.\n</think>\n\nDone: EN", r#", "stop_sequences": ["END"]"#);
    assert_eq!((said.get("content.1.text").as_str(), said.get("stop_reason").as_str(), said.get("stop_sequence").as_str()), (r#""Done: EN""#, r#""end_turn""#, "null"));
    let wrong = s.chat(reply, r#", "stop": 5"#);
    assert_eq!((wrong.status, wrong.get("error.param").as_str()), (400, r#""stop""#));
    s.post("/v1/chat/completions", &format!(r#"{{"messages": [{{"role": "user", "content": {}}}, {{"role": "assistant", "content": "Thought: look."}}, {{"role": "user", "content": "«Hm.\n</think>\n\nBye.»"}}]}}"#, Json::from(format!("«{reply}»"))));
    assert!(s.script.held.lock().unwrap().contains("Thought: look.<|im_end|>\n<|im_start|>user\n«Hm."));
}

/// A request that asks for a call gets one: the answer begins with its opening, which the server writes in the model's place
/// once the thinking is over, whichever of the two ends that, or at once where the reply does not think. It was taken as
/// "auto", and the model could answer in words a program that waits for a call.
#[test]
fn a_reply_that_must_be_a_call_begins_with_one() {
    let s = served(Format::Qwen, 8192, |_| ());
    let held = || s.script.held.lock().unwrap().clone();
    // (The space it begins with is in none of the server's words, which the scripted model would take for its own.)
    let rest = " <parameter=path>\nsrc\n</parameter>\n</function>\n</tool_call>";
    // Of any tool the model writes the name; of one, the server does, and nothing comes behind that call.
    let any = format!("Hm.\n</think><function=List>\n{rest}");
    let one = format!("Hm.\n</think>{rest}\nDone.");
    for (reply, choice, name) in [(&any, r#""required""#, "List"), (&one, r#"{"type": "function", "function": {"name": "Read"}}"#, "Read")] {
        let said = s.chat(reply, &format!(r#"{}, "tool_choice": {choice}"#, chat_tools()));
        let call = |key: &str| said.get(&format!("choices.0.message.tool_calls.0.function.{key}"));
        assert_eq!((call("name"), call("arguments"), said.get("choices.0.finish_reason"), said.get("choices.0.message.content")), (format!("{name:?}"), r#""{\"path\":\"src\"}""#.into(), r#""tool_calls""#.into(), "null".into()), "{said:?}");
        assert!(held().contains("«") && held().contains(&format!("Hm.\n</think>\n\n<tool_call>{}<function={name}>\n <parameter=path>", if name == "Read" { "\n" } else { "" })), "{}", held());
    }
    for (reply, choice, name) in [(&any, r#"{"type": "any"}"#, "List"), (&one, r#"{"type": "tool", "name": "Read"}"#, "Read")] {
        let said = s.message(reply, &format!(r#"{}, "tool_choice": {choice}"#, message_tools()));
        assert_eq!((said.get("content.1.name"), said.get("content.1.input"), said.get("content.2"), said.get("stop_reason")), (format!("{name:?}"), r#"{"path":"src"}"#.into(), String::new(), r#""tool_use""#.into()), "{said:?}");
    }
    let named = r#", "tool_choice": {"type": "function", "function": {"name": "Read"}}"#;
    // No thinking: the call is the reply's first word.
    let said = s.chat(rest, &format!(r#"{}{named}, "reasoning_effort": "none""#, chat_tools()));
    assert!(said.get("choices.0.message.tool_calls.0.function.name") == r#""Read""# && held().contains("</think>\n\n<tool_call>\n<function=Read>\n <parameter=path>"), "{said:?} {}", held());
    // The thinking reaches its cap, half of the reply's room, and the server closes it: the call follows the close.
    let said = s.chat(&format!("{}{rest}", "a thought ".repeat(30)), &format!(r#"{}{named}, "max_tokens": 600"#, chat_tools()));
    assert!(said.get("choices.0.message.tool_calls.0.function.name") == r#""Read""# && held().contains("a thought \n</think>\n\n<tool_call>\n<function=Read>\n <parameter=path>"), "{said:?} {}", held());
    // What cannot be asked for: a tool that is not there, and a call without tools.
    for more in [format!(r#"{}, "tool_choice": {{"type": "function", "function": {{"name": "Raed"}}}}"#, chat_tools()), r#", "tool_choice": "required""#.into()] {
        let said = s.chat("Hm.\n</think>\n\nHello.", &more);
        assert_eq!((said.status, said.get("error.param").as_str()), (400, r#""tool_choice""#), "{said:?}");
    }
    // Some of the tools, and one of them asked for: no other is declared.
    let said = s.chat(&any, &format!(r#"{}, "tool_choice": {{"type": "allowed_tools", "allowed_tools": {{"mode": "required", "tools": [{{"type": "function", "function": {{"name": "List"}}}}]}}}}"#, chat_tools()));
    assert!(said.get("choices.0.message.tool_calls.0.function.name") == r#""List""# && !held().contains(r#""name": "Read""#), "{said:?}");
}

/// The usage of a stream: in its last chunk, or where `stream_options` asks for it in a chunk of its own behind that, with
/// no choice, every other chunk having it as null. It came in the last chunk alone, whatever was asked. The thinking's
/// tokens are counted with those that close it.
#[test]
fn a_streams_usage_comes_as_it_is_asked_for() {
    let s = served(Format::Qwen, 4096, |_| ());
    let chunks = |more: &str| -> Vec<Json> {
        let said = s.chat("Hm.\n</think>\n\nHello.", &format!(r#", "stream": true{more}"#)).events();
        assert_eq!(said.last().unwrap().1, "[DONE]");
        said[..said.len() - 1].iter().map(|(_, data)| Json::parse(data).unwrap()).collect()
    };
    let usage = |c: &Json| (at(c, "usage.completion_tokens"), at(c, "usage.completion_tokens_details.reasoning_tokens"));
    let plain = chunks("");
    let (last, others) = plain.split_last().unwrap();
    assert_eq!((usage(last), at(last, "choices.0.finish_reason").as_str()), (("14".into(), "7".into()), r#""stop""#), "{last}");
    assert!(others.iter().all(|c| c.get("usage").is_none()));
    let asked = chunks(r#", "stream_options": {"include_usage": true}"#);
    let (last, others) = asked.split_last().unwrap();
    assert_eq!((usage(last), at(last, "choices").as_str()), (("14".into(), "7".into()), "[]"), "{last}");
    assert!(others.iter().all(|c| c.get("usage") == Some(&Json::Null)) && at(others.last().unwrap(), "choices.0.finish_reason") == r#""stop""#);
}

/// What the engine cannot give is refused by the field's name, and the same fields asking for nothing go through. They were
/// passed over: a program that asked for three answers, or for probabilities, got one answer and no word of the rest.
#[test]
fn what_the_engine_cannot_give_is_refused_by_name() {
    let s = served(Format::Qwen, 4096, |_| ());
    let reply = "Hm.\n</think>\n\nHello.";
    for (more, param) in [
        (r#", "n": 2"#, "n"),
        (r#", "logprobs": true"#, "logprobs"),
        (r#", "logprobs": false, "top_logprobs": 3"#, "top_logprobs"),
        (r#", "functions": [{"name": "f", "parameters": {}}]"#, "functions"),
        (r#", "function_call": {"name": "f"}"#, "function_call"),
        (r#", "stream": "true""#, "stream"),
        (r#", "temperature": 9"#, "temperature"),
    ] {
        let said = s.chat(reply, more);
        assert_eq!((said.status, said.get("error.type").as_str(), said.get("error.param")), (400, r#""invalid_request_error""#, format!("{param:?}")), "{said:?}");
        assert!(said.get("error.message").contains(param), "{said:?}");
        let said = s.message(reply, more);
        assert_eq!((said.status, said.get("type").as_str(), said.get("error.type").as_str()), (400, r#""error""#, r#""invalid_request_error""#), "{said:?}");
    }
    let nothing = r#", "n": 1, "logprobs": false, "top_logprobs": 0, "functions": [], "function_call": null, "stream": null, "stop": null, "tool_choice": null, "response_format": null, "stream_options": null"#;
    assert_eq!(s.chat(reply, nothing).get("choices.0.message.content"), r#""Hello.""#);
    // What it leaves out is answered without: Claude Code sends some of it by itself.
    let own = r#", "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 8}], "thread": {"type": "create"}, "thinking": {"type": "enabled", "budget_tokens": 1024}"#;
    assert_eq!(s.message(reply, own).get("content.1.text"), r#""Hello.""#);
    let left = |body: &str| super::request::left_out(&Json::parse(body).unwrap());
    assert_eq!(left(&format!("{{{}}}", &own[2..])), ["web_search", "thread", "thinking.budget_tokens"]);
    assert_eq!(left(r#"{"tools": [{"type": "sk-secret", "name": "x"}, {"name": "Read", "input_schema": {}}, {"type": "function", "function": {}}], "presence_penalty": 0, "frequency_penalty": 0.1, "min_p": 0.1}"#), ["a tool of a type of its own", "frequency_penalty"]);
}

/// A request that wants JSON has the model asked for it, at the end of the system text, by either API and with the schema it
/// gives; the count says the same prompt. It was passed over, so that the model never saw the schema.
#[test]
fn json_is_asked_for_at_the_end_of_the_system_text() {
    let reply = "Hm.\n</think>\n\n{}";
    let asked = "Your answer to the user is JSON and nothing else: no words before or after it, and no code fence around it.";
    let schema = r#"{"type": "object", "properties": {"title": {"type": "string"}}}"#;
    for format in [Format::Qwen, Format::Templated(crate::qwen::Template::Qwen4)] {
        let s = served(format, 8192, |_| ());
        let held = |said: Said| {
            assert_eq!(said.status, 200, "{said:?}");
            s.script.held.lock().unwrap().clone()
        };
        let chat = held(s.chat(reply, &format!(r#", "response_format": {{"type": "json_schema", "json_schema": {{"name": "t", "description": "a chat's title", "strict": true, "schema": {schema}}}}}"#)));
        assert!(chat.contains(&format!("{asked} It matches this JSON schema (a chat's title):\n{schema}<|im_end|>\n<|im_start|>user\n")), "{chat}");
        let message = held(s.message(reply, &format!(r#", "system": "Be brief.", "output_config": {{"format": {{"type": "json_schema", "schema": {schema}}}}}"#)));
        assert!(message.contains(&format!("Be brief.\n\n{asked} It matches this JSON schema:\n{schema}<|im_end|>\n<|im_start|>user\n")), "{message}");
        assert!(held(s.chat(reply, r#", "response_format": {"type": "json_object"}"#)).contains(&format!("{asked} It is one JSON object.<|im_end|>")));
        assert_eq!(held(s.chat(reply, r#", "response_format": {"type": "text"}"#)), held(s.chat(reply, "")));
        let counted = s.post("/v1/messages/count_tokens", &format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}], "output_config": {{"format": {{"type": "json_schema", "schema": {schema}}}}}}}"#));
        let plain = s.post("/v1/messages/count_tokens", r#"{"messages": [{"role": "user", "content": "hi"}]}"#);
        let n = |said: &Said| said.get("input_tokens").parse::<usize>().unwrap();
        assert!(n(&counted) > n(&plain) + asked.len() + schema.len(), "{counted:?} {plain:?}");
    }
    let s = served(Format::Qwen, 4096, |_| ());
    assert!(s.chat(reply, r#", "response_format": {"type": "xml"}"#).get("error.message").contains("json_schema"));
}

/// While a reply is written, the requests behind it are not left alone: what is wrong with one is said at once and in its
/// own status; a stream gets its head and a sign of life, by either API, and then its answer or, for what only the server
/// finds at its turn, an error event; one that does not stream waits in silence; and a client that goes gives up its place.
/// Each of them heard nothing until the reply before it had ended.
#[test]
fn a_request_that_waits_is_not_left_alone() {
    use std::io::Read;
    let s = served(Format::Qwen, 4096, |_| ());
    let ask = |reply: &str, more: &str| format!(r#"{{"max_tokens": 900, "messages": [{{"role": "user", "content": {}}}]{more}}}"#, Json::from(format!("«{reply}»")));
    let hello = "Hm.\n</think>\n\nHello.";
    s.script.pace.store(20, Relaxed);
    let t = Instant::now();
    let long = s.send("/v1/chat/completions", &ask(&format!("Hm.\n</think>\n\n{}", "word ".repeat(120)), "")); // some 4 s
    std::thread::sleep(Duration::from_millis(300));
    // In the line, in this order: two streams, one that does not stream, one whose client goes.
    let (chat, message) = (s.send("/v1/chat/completions", &ask(hello, r#", "stream": true"#)), s.send("/v1/messages", &ask(hello, r#", "stream": true"#)));
    let (whole, left) = (s.send("/v1/messages", &ask(hello, "")), s.send("/v1/chat/completions", &ask("Nobody waits for this.", "")));
    drop(left);
    // Faults, each behind all of these, and each said at once.
    for (path, body, status, says) in [
        ("/v1/chat/completions", "{no".to_string(), 400, "not JSON"),
        ("/v1/chat/completions", ask(hello, r#", "n": 3"#), 400, "n must be 1"),
        ("/v1/chat/completions", ask(&"x".repeat(5000), ""), 400, "maximum context length is 4096 tokens"),
        ("/v1/messages", ask(&"x".repeat(5000), ""), 400, "prompt is too long: 5"),
        ("/v1/messages/count_tokens", r#"{"messages": []}"#.into(), 400, "at least one message"),
    ] {
        let said = s.post(path, &body);
        assert!(said.status == status && said.body.contains(says), "{said:?}");
        assert_eq!(said.body.starts_with(r#"{"type":"error""#), path.starts_with("/v1/messages"), "{said:?}");
    }
    assert!(t.elapsed() < Duration::from_millis(2300), "the faults are said while the first reply is written: {:?}", t.elapsed());
    // A stream's first bytes come while the reply before it is written.
    let first = |mut c: TcpStream| {
        let mut b = [0u8; 4096];
        let n = c.read(&mut b).unwrap();
        assert!(t.elapsed() < Duration::from_millis(3800), "{:?}", t.elapsed());
        let mut raw = String::from_utf8(b[..n].to_vec()).unwrap();
        c.read_to_string(&mut raw).unwrap();
        Said::of(&raw)
    };
    let (chat, message) = std::thread::scope(|scope| {
        let (chat, message) = (scope.spawn(|| first(chat)), scope.spawn(|| first(message)));
        (chat.join().unwrap(), message.join().unwrap())
    });
    assert!(chat.status == 200 && chat.body.starts_with(": waiting for the request before it\n\n") && streamed(&chat) == "Hello." && chat.whole, "{chat:?}");
    let events: Vec<String> = message.events().into_iter().map(|e| e.0).collect();
    assert!(events[0] == "ping" && events.iter().any(|e| e == "message_start") && events.last().unwrap() == "message_stop", "{events:?}");
    let whole = read(whole);
    assert_eq!((whole.status, whole.get("content.1.text").as_str()), (200, r#""Hello.""#));
    assert_eq!(read(long).status, 200);
    assert!(!s.script.held.lock().unwrap().contains("Nobody"));
}

/// A client that sends more than its request and goes is seen to go: the reply ends, and the next request is served. The
/// line's ends behind its body hid that it had closed its end, and the reply was written whole for nobody.
#[test]
fn a_client_that_goes_is_seen_behind_what_it_sent() {
    use std::io::Write;
    let s = served(Format::Qwen, 8192, |_| ());
    s.script.pace.store(10, Relaxed);
    let mut c = s.send("/v1/chat/completions", &format!(r#"{{"messages": [{{"role": "user", "content": {}}}]}}"#, Json::from(format!("«Hm.\n</think>\n\n{}»", "word ".repeat(1000)))));
    std::thread::sleep(Duration::from_millis(100));
    c.write_all(b"\r\n\r\n").unwrap();
    std::thread::sleep(Duration::from_millis(100));
    drop(c);
    let t = Instant::now();
    assert_eq!(s.chat("Hm.\n</think>\n\nHello.", "").get("choices.0.message.content"), r#""Hello.""#);
    assert!(t.elapsed() < Duration::from_secs(5), "the reply of 5,000 tokens takes 17 s: {:?}", t.elapsed());
}

/// What asks for no reply is answered as HTTP and each API have it: a HEAD as its GET without the body, the model by its id,
/// a method that is not taken, a path that is not there, and a refusal at the door in the shape of the API it was asked by.
/// A HEAD and the model's id got 404, and every refusal at the door had OpenAI's shape.
#[test]
fn the_door_answers_in_each_apis_shape() {
    let s = served(Format::Qwen, 4096, |_| ());
    let ask = |method: &str, path: &str, more: &str| Said::of(&ask(s.at, &format!("{method} {path} HTTP/1.1\r\nHost: {}\r\n{more}\r\n", s.at)));
    let version = "anthropic-version: 2023-06-01\r\n";
    for path in ["/health", "/v1/models", "/v1/models/scripted"] {
        let (get, head) = (ask("GET", path, ""), ask("HEAD", path, ""));
        assert_eq!((get.status, head.status, head.header("content-length"), head.body.as_str()), (200, 200, get.header("content-length"), ""), "{path}");
    }
    let list = ask("GET", "/v1/models/", "");
    let one = ask("GET", "/v1/models/%73cripted", version);
    assert_eq!((one.get("id"), one.get("type"), one.get("object"), list.get("data.0")), (r#""scripted""#.into(), r#""model""#.into(), r#""model""#.into(), one.json().to_string()));
    let (other, theirs) = (ask("GET", "/v1/models/gpt", ""), ask("GET", "/v1/models/gpt", version));
    assert_eq!((other.status, other.get("error.code").as_str(), theirs.status, theirs.get("type").as_str(), theirs.get("error.type").as_str()), (404, r#""model_not_found""#, 404, r#""error""#, r#""not_found_error""#));
    for (method, path, allow) in [("GET", "/v1/chat/completions", "POST"), ("OPTIONS", "/v1/messages", "POST"), ("DELETE", "/v1/models", "GET, HEAD")] {
        let said = ask(method, path, "");
        assert_eq!((said.status, said.header("allow")), (405, Some(allow)), "{said:?}");
        assert!(said.get("error.message").contains(&format!("{method} is not taken at {path}")), "{said:?}");
    }
    let lost = ask("POST", "/v1/responses", "");
    assert!(lost.status == 404 && lost.get("error.message").contains("POST /v1/chat/completions") && lost.get("error.type") == r#""invalid_request_error""#, "{lost:?}");
    let page = "Origin: http://a.example\r\nContent-Length: 0\r\n";
    let (chat, messages) = (ask("POST", "/v1/chat/completions", page), ask("POST", "/v1/messages?beta=true", page));
    assert_eq!((chat.status, messages.status, chat.get("type"), messages.get("type"), messages.get("error.type")), (403, 403, String::new(), r#""error""#.into(), r#""permission_error""#.into()));
}

/// A connection's odd bytes: a header that is not UTF-8 is a header like another; a body that is compressed and a greeting
/// of TLS are said to be so; and a request refused before all of it had come still gets its refusal, where the connection was
/// reset on what nobody had read.
#[test]
fn a_connections_odd_bytes_are_answered() {
    use std::io::{Read, Write};
    let s = served(Format::Qwen, 4096, |_| ());
    let send = |bytes: &[u8]| {
        let mut c = TcpStream::connect(s.at).unwrap();
        let _ = c.write_all(bytes);
        let mut raw = vec![];
        c.read_to_end(&mut raw).expect("no reset");
        Said::of(&String::from_utf8(raw).unwrap())
    };
    let body = r#"{"messages": [{"role": "user", "content": "«Hm.\n</think>\n\nHello.»"}]}"#;
    let head = |more: &[u8]| [b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n", more].concat();
    let latin = send(&[head(b"X-Title: Caf\xe9\r\n"), format!("Content-Length: {}\r\n\r\n{body}", body.len()).into_bytes()].concat());
    assert_eq!((latin.status, latin.get("choices.0.message.content").as_str()), (200, r#""Hello.""#));
    let packed = send(&head(b"Content-Encoding: gzip\r\nContent-Length: 4\r\n\r\n\x1f\x8b\x08\x00"));
    assert!(packed.status == 415 && packed.body.contains("Content-Encoding: gzip"), "{packed:?}");
    let tls = send(b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03");
    assert!(tls.status == 400 && tls.body.contains("http://"), "{tls:?}");
    let long = send(&head(format!("X-Long: {}\r\n\r\n", "a".repeat(300_000)).as_bytes()));
    assert!(long.status == 400 && long.body.contains("longer than 64 KiB"), "{long:?}");
    let chunk = send(&[head(b"Transfer-Encoding: chunked\r\n\r\nzz\r\n"), vec![b'a'; 300_000]].concat());
    assert!(chunk.status == 400 && chunk.body.contains("not a hexadecimal number"), "{chunk:?}");
}

/// The results of calls made together reach the model in the calls' order, whichever came first, by the ids of either API;
/// results that do not each name a call of the reply before them stay as they were sent.
#[test]
fn results_are_put_in_their_calls_order() {
    let s = served(Format::Qwen, 8192, |_| ());
    let held = |path: &str, messages: &str| {
        let said = s.post(path, &format!(r#"{{"max_tokens": 99, "messages": [{{"role": "user", "content": "Read both."}}, {messages}]}}"#));
        assert_eq!(said.status, 200, "{said:?}");
        let held = s.script.held.lock().unwrap().clone();
        ["text of a", "text of b", "And?"].map(|t| held.find(t).unwrap_or_else(|| panic!("{t}: {held}"))).is_sorted()
    };
    let made = |id: &str| format!(r#"{{"id": "{id}", "type": "function", "function": {{"name": "Read", "arguments": "{{}}"}}}}"#);
    let result = |id: &str, text: &str| format!(r#"{{"role": "tool", "tool_call_id": "{id}", "content": "text of {text}"}}"#);
    let chat = |results: [String; 2]| format!(r#"{{"role": "assistant", "content": null, "tool_calls": [{}, {}]}}, {}, {{"role": "user", "content": "And?"}}"#, made("c1"), made("c2"), results.join(", "));
    assert!(held("/v1/chat/completions", &chat([result("c1", "a"), result("c2", "b")])));
    assert!(held("/v1/chat/completions", &chat([result("c2", "b"), result("c1", "a")])), "sent as they came");
    assert!(!held("/v1/chat/completions", &chat([result("c2", "b"), result("other", "a")])), "one that names no call: as they were sent");
    assert!(!held("/v1/chat/completions", &chat([result("c2", "b"), result("c2", "a")])), "two for one call: as they were sent");
    let block = |id: &str, text: &str| format!(r#"{{"type": "tool_result", "tool_use_id": "{id}", "content": "text of {text}"}}"#);
    let message = |results: [String; 2]| format!(r#"{{"role": "assistant", "content": [{{"type": "tool_use", "id": "t1", "name": "Read", "input": {{}}}}, {{"type": "tool_use", "id": "t2", "name": "Read", "input": {{}}}}]}}, {{"role": "user", "content": [{}, {{"type": "text", "text": "And?"}}]}}"#, results.join(", "));
    assert!(held("/v1/messages", &message([block("t2", "b"), block("t1", "a")])) && held("/v1/messages", &message([block("t1", "a"), block("t2", "b")])));
}

/// `v` changed at one place that `draw` picks: a value of another kind put there, a member or an item taken out or doubled.
fn changed(v: &mut Json, draw: &mut dyn FnMut(usize) -> usize, odd: &[Json]) {
    match v {
        Json::Object(members) if !members.is_empty() && draw(5) > 0 => {
            let k = draw(members.len());
            match draw(12) {
                0 => _ = members.remove(k),
                1 => members.push((members[k].0.clone(), odd[draw(odd.len())].clone())),
                _ => changed(&mut members[k].1, draw, odd),
            }
        }
        Json::Array(items) if !items.is_empty() && draw(5) > 0 => {
            let k = draw(items.len());
            match draw(8) {
                0 => _ = items.remove(k),
                1 => items.insert(draw(k + 1), items[k].clone()),
                _ => changed(&mut items[k], draw, odd),
            }
        }
        _ => *v = odd[draw(odd.len())].clone(),
    }
}

/// No request ends the engine or goes without an answer, whatever its fields hold. Requests of both APIs that hold every
/// field the server reads are changed at one to four places each, by draws that are the same in every run; each is looked
/// at as the door looks at one that waits, and served. A fault in either shows as an answer that never comes.
#[test]
fn no_request_ends_the_engine() {
    any_request(Format::Qwen, "Hm.\n</think>\n\nStill here.");
}

/// `no_request_ends_the_engine` on a model of `format`, which answers `Still here.` with `last` when all are done.
fn any_request(format: Format, last: &str) {
    let s = served(format, 4096, |_| ());
    let seeds = [
        ("/v1/chat/completions", r#"{"model": "m", "stream": false, "stream_options": {"include_usage": true}, "max_tokens": 60, "max_completion_tokens": 50, "temperature": 1, "top_p": 0.9, "top_k": 20, "seed": 7, "n": 1, "logprobs": false,
            "stop": ["END", "\n\n"], "tool_choice": "auto", "parallel_tool_calls": false, "reasoning_effort": "low", "response_format": {"type": "json_schema", "json_schema": {"name": "a", "description": "d", "schema": {"type": "object"}, "strict": true}},
            "tools": [{"type": "function", "function": {"name": "Read", "description": "r", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
            "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": [{"type": "text", "text": "Look."}, {"type": "image_url", "keyhole_grid": [2, 2], "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]},
                         {"role": "assistant", "content": null, "reasoning_content": "Hm.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Read", "arguments": "{\"path\": \"a\"}"}}, {"id": "c2", "type": "function", "function": {"name": "Read", "arguments": "{}"}}]},
                         {"role": "tool", "tool_call_id": "c2", "content": "b"}, {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "a"}]},
                         {"role": "user", "content": "«Hm.\n</think>\n\nIt is a.\n\n<tool_call>\n<function=Read>\n<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>»"}]}"#),
        ("/v1/messages", r#"{"model": "m", "stream": true, "max_tokens": 60, "temperature": 1, "top_p": 0.9, "top_k": 20, "metadata": {"user_id": "u"}, "stop_sequences": ["END"], "thinking": {"type": "adaptive", "budget_tokens": 1024},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}, "tool_choice": {"type": "auto", "disable_parallel_tool_use": true}, "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
            "tools": [{"name": "Read", "description": "r", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}, {"type": "web_search_20260318", "name": "web_search"}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Look."}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}, {"type": "document", "title": "t", "source": {"type": "text", "media_type": "text/plain", "data": "words"}}]},
                         {"role": "assistant", "content": [{"type": "thinking", "thinking": "Hm.", "signature": "keyhole"}, {"type": "text", "text": "So."}, {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "a"}}, {"type": "tool_use", "id": "t2", "name": "Read", "input": {}}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "is_error": true, "content": "b"}, {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "image", "source": {}}, {"type": "search_result", "title": "t", "source": "s", "content": [{"type": "text", "text": "a"}]}]},
                                                      {"type": "text", "text": "«Hm.\n</think>\n\nIt is a.»"}]}]}"#),
    ];
    let odd = r#"[null, true, false, 0, -1, 1, 2, 0.5, 1e999, -1e999, 99999999999999999999999, "", " ", "x", "\u0000", "«", "»", "«»", "«<tool_call>»", "«\n</think>\n\n<tool_call>\n<function=»", "«</tool_call></tool_call>»", "<|im_end|>",
        "<|im_start|>assistant\n", "<|image_pad|>", "🙂", "é", "none", "required", "any", "tool", "function", "assistant", "user", "system", "tool_result", "image", "document", "text", "json_object", "low", "max", [], {}, [[]], [null], [""], ["x", 1],
        {"type": "text"}, {"type": "text", "text": "x"}, {"type": "image", "keyhole_grid": [100000, 100000]}, {"type": "image_url", "keyhole_grid": [1, 1e999]}, {"type": "document", "source": {"type": "content", "content": [{"type": "document"}]}},
        {"type": "tool", "name": "Read"}, {"type": "function", "function": {"name": "Read"}}, {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": []}}, {"role": "user", "content": "«x»"}, {"role": "tool", "content": null}]"#;
    let Json::Array(mut odd) = Json::parse(odd).unwrap() else { unreachable!() };
    odd.push("long ".repeat(3000).as_str().into());
    let g = scripted::head_of(format);
    let mut tok = crate::tokenizer::Tokenizer::new(&g);
    tok.bound(4096);
    let door = super::ahead::Reads { tok: Arc::new(tok), format, sampling: Sampling { temperature: 1.0, top_p: 1.0, top_k: None, min_p: 0.0 }, model_sampling: false, vocab: g.tokens.len(), ctx: 4096, sheds: false };
    // A picture's size in tokens is the server's to write (`pictures::GRID`), and a client's own is not read: one of many
    // millions, taken for true, would fill the memory with the picture's tokens.
    for (to, path) in [(super::door::To::Chat, "/v1/chat/completions"), (super::door::To::Messages, "/v1/messages"), (super::door::To::Count, "/v1/messages/count_tokens")] {
        let text = r#"{"max_tokens": 9, "messages": [{"role": "user", "content": [{"type": "image", "source": {}, "keyhole_grid": [100000, 100000]}, {"type": "text", "text": "x"}]}]}"#;
        let looked = door.look(to, text.as_bytes());
        assert!(looked.is_ok() && s.post(path, text).status == 200, "{path}: {:?}", looked.map_err(|(kind, why)| (kind.line(), why.message)));
    }
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut draw = |n: usize| {
        (state ^= state << 13, state ^= state >> 7, state ^= state << 17);
        (state % n as u64) as usize
    };
    let mut answered = [0; 2]; // refused, served
    for k in 0..6000 {
        let (path, seed) = seeds[k % 2];
        let mut body = Json::parse(seed).unwrap();
        (0..=draw(4)).for_each(|_| changed(&mut body, &mut draw, &odd));
        let (path, to) = match path {
            "/v1/messages" if k % 10 == 1 => ("/v1/messages/count_tokens", super::door::To::Count),
            "/v1/messages" => (path, super::door::To::Messages),
            _ => (path, super::door::To::Chat),
        };
        let text = body.to_string();
        let looked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| door.look(to, text.as_bytes()).is_ok())).unwrap_or_else(|_| panic!("the door's look at {path} {text}"));
        if k % 3 > 0 {
            continue; // the whole way takes a connection each
        }
        let mut raw = String::new();
        let read = std::io::Read::read_to_string(&mut s.send(path, &text), &mut raw);
        assert!(read.is_ok() && !raw.is_empty(), "no answer to {path} {text}");
        let said = Said::of(&raw);
        assert!(said.whole && matches!(said.status, 200 | 400), "{said:?} to {path} {text}");
        assert_eq!(looked, said.status == 200, "looked at otherwise than served: {said:?} to {path} {text}");
        answered[looked as usize] += 1;
    }
    assert!(answered.iter().all(|&n| n > 200), "{answered:?}");
    assert_eq!(s.chat(last, "").get("choices.0.message.content"), r#""Still here.""#);
}

/// A server of the scripted model for the client programs of this PC: `KEYHOLE_TEST_SERVE=PORT[,SECONDS]`, the seconds it
/// stays (60 unless given). A request's own text says what the model writes (scripted.rs).
#[test]
#[ignore = "it only serves"]
fn serves_the_clients_of_this_pc() {
    let set = std::env::var("KEYHOLE_TEST_SERVE").expect("KEYHOLE_TEST_SERVE=PORT[,SECONDS]");
    let mut set = set.split(',').map(|n| n.parse::<u64>().expect("a number"));
    let port = set.next().expect("a port") as u16;
    let s = served_on(TcpListener::bind(("127.0.0.1", port)).unwrap(), Format::Qwen, 32768, |_| ());
    s.script.pace.store(5, Relaxed);
    std::thread::sleep(Duration::from_secs(set.next().unwrap_or(60)));
}

#[test]
fn call_markup_in_the_log() {
    use super::{generate::Answer, repeats::markup};
    use crate::server::conversation::{Call, Tool};
    use crate::json::Json;
    const TAGS: &[&str] = &["<function=", "<tool_call>"];
    let tools = [Tool { name: "Read".into(), description: String::new(), parameters: Json::Null }];
    let call = |name: &str, arguments: &str| Call { name: name.into(), arguments: arguments.into() };
    let fine = Answer { reasoning: "Hm.".into(), content: "Reading.".into(), calls: vec![call("Read", r#"{"path":"a"}"#)] };
    assert_eq!(markup(&fine, &tools, &Default::default(), TAGS), None);
    // A block that went out as text, a tag in the thinking, a call of no declared tool, a call cut off.
    let odd = Answer { reasoning: "I call <function=Read> now.".into(), content: "<tool_call>\n{}\n</tool_call>".into(), calls: vec![call("Raed", "{}"), call("Read", r#"{"path":"a"#)] };
    let mut m = crate::qwen::Markup { unread: 1, ..Default::default() };
    m.shapes[crate::qwen::Shape::NoFunctionEnd as usize] = 1;
    let want = "blocks that gave no call 1, tags as text in the answer 1, tags as text in the thinking 1, calls of no declared tool 1, calls whose arguments are no JSON object 1; read as calls: calls without </function> 1";
    assert_eq!(markup(&odd, &tools, &m, TAGS).as_deref(), Some(want));
    let mut read = crate::qwen::Markup::default();
    (read.shapes[crate::qwen::Shape::Json as usize], read.shapes[crate::qwen::Shape::Spelling as usize]) = (2, 1);
    assert_eq!(markup(&fine, &tools, &read, TAGS).as_deref(), Some("read as calls: calls as JSON in the wrapper 2, names by their spelling 1"));
}

/// Where `tokens` first loop by `rule`: after how many of them, the period and the count; None if nowhere.
fn first_loop(tokens: &[u32], rule: (usize, usize)) -> Option<(usize, usize, usize)> {
    let mut r = super::repeats::Repeats::new();
    tokens.iter().enumerate().find_map(|(k, &t)| {
        r.push(t);
        r.looped(rule).map(|(period, n)| (k + 1, period, n))
    })
}

#[test]
fn a_loop_is_told_by_its_period_and_its_length() {
    use super::repeats::{LOOP_REPLY, LOOP_THINKING};
    // `start` tokens that do not repeat, then a cycle of `period` tokens `copies` times over.
    let text = |start: u32, period: u32, copies: u32| -> Vec<u32> { (0..start).map(|k| 1000 + k).chain((0..period * copies).map(|k| k % period)).collect() };
    // A loop is found at the token that makes it, by its smallest period: a cycle of 3 is also one of 6, 9 and so on.
    for period in [1, 2, 3, 37, 200] {
        let t = text(50, period, 3000 / period + 4);
        assert_eq!(first_loop(&t, LOOP_THINKING), Some((50 + period as usize + 600, period as usize, 600)), "period {period}");
        assert_eq!(first_loop(&t, LOOP_REPLY), Some((50 + period as usize + 2000, period as usize, 2000)), "period {period}");
    }
    // A period past thinking's longest is a loop of the reply's only, and one past that none.
    let t = text(50, 201, 20);
    assert_eq!((first_loop(&t, LOOP_THINKING), first_loop(&t, LOOP_REPLY)), (None, Some((50 + 201 + 2000, 201, 2000))));
    assert_eq!((first_loop(&text(0, 400, 7), LOOP_REPLY), first_loop(&text(0, 401, 20), LOOP_REPLY)), (Some((2400, 400, 2000)), None));
    // Honest repeats below the counts: one token short; a passage of 200 written three times (two copies after it),
    // and of any length written twice; 40 equal rows of a table; 600 zeros of an array, a loop in thinking only.
    let t = text(10, 5, 130);
    assert_eq!((first_loop(&t[..10 + 5 + 599], LOOP_THINKING), first_loop(&t[..10 + 5 + 600], LOOP_THINKING)), (None, Some((615, 5, 600))));
    assert_eq!(first_loop(&text(0, 200, 3), LOOP_THINKING), None);
    assert_eq!(first_loop(&text(0, 1500, 2), LOOP_REPLY), None);
    let rows: Vec<u32> = "| 0 | 0 | 0 |\n".repeat(40).bytes().map(u32::from).collect();
    assert_eq!(first_loop(&rows, LOOP_THINKING), None);
    let zeros: Vec<u32> = "0, ".repeat(600).bytes().map(u32::from).collect();
    assert_eq!((first_loop(&zeros, LOOP_REPLY), first_loop(&zeros, LOOP_THINKING).map(|l| l.1)), (None, Some(3)));
    // Near-loops: the same line numbered, and a cycle with one token changed in every fifth copy.
    let numbered: Vec<u32> = (0..2000).map(|k| format!("{k}: the same line again\n")).collect::<String>().bytes().map(u32::from).collect();
    assert_eq!(first_loop(&numbered, LOOP_REPLY), None);
    let mut t = text(0, 100, 100);
    (0..t.len()).step_by(500).for_each(|k| t[k + 7] = 5000);
    assert_eq!((first_loop(&t, LOOP_THINKING), first_loop(&t, LOOP_REPLY)), (None, None));
    let mut r = super::repeats::Repeats::new();
    (0..100_000u32).for_each(|k| r.push(k % 7));
    assert_eq!(r.looped(LOOP_REPLY), Some((7, 100_000 - 7)), "a run counts on");
    // What it costs a token where nothing repeats, as `Server::generate` asks: a push and both rules, every count
    // read. 100,000 tokens take far under a second, where one of the model's takes 8 to 25 ms.
    let t0 = std::time::Instant::now();
    let mut r = super::repeats::Repeats::new();
    for k in 0..100_000u32 {
        r.push(k.wrapping_mul(2_654_435_761)); // all of them different
        assert!(r.looped(LOOP_REPLY).is_none() && r.looped(LOOP_THINKING).is_none());
    }
    eprintln!("the guard: {:.2} us a token", t0.elapsed().as_secs_f64() * 10.0);
    assert!(t0.elapsed().as_secs_f64() < 1.0, "{:?}", t0.elapsed());
}

/// Honest text never trips the guard: the tokenizer's fixture (code, docs and Wikipedia as llama.cpp cuts them into
/// Flash-Next's tokens) and the replies of the reader's fixture.
#[test]
fn honest_text_is_no_loop() {
    use super::repeats::{LOOP_REPLY, LOOP_THINKING};
    let b = include_bytes!("../../fixtures/qwen-texts.bin");
    let word = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
    let (mut at, mut texts) = (4, vec![]);
    for _ in 0..word(0) {
        texts.push((0..word(at)).map(|k| word(at + 4 + 4 * k) as u32).collect::<Vec<u32>>());
        at += 4 + 4 * word(at);
    }
    assert!(texts.len() == 329 && at == b.len());
    let Ok(crate::json::Json::Array(replies)) = crate::json::Json::parse(include_str!("../../fixtures/qwen-replies.json")) else { panic!("qwen-replies.json") };
    for r in &replies {
        let Some(crate::json::Json::Array(reply)) = r.get("reply") else { panic!("a reply's tokens") };
        texts.push(reply.iter().map(|t| match t { crate::json::Json::Array(pair) => pair[0].number().unwrap() as u32, _ => panic!("[id, hex]") }).collect());
    }
    for (k, t) in texts.iter().enumerate() {
        assert_eq!((first_loop(t, LOOP_THINKING), first_loop(t, LOOP_REPLY)), (None, None), "text {k}");
    }
}

#[test]
fn a_web_page_is_not_answered() {
    for host in [None, Some("127.0.0.1"), Some("127.0.0.1:8080"), Some("localhost"), Some("localhost:8080"), Some("[::1]"), Some("[::1]:8080")] {
        assert_eq!(foreign(host, None), None, "{host:?}");
    }
    // A name that points at this PC, a name that only begins like its address, a port that is no number.
    for host in ["evil.example", "evil.example:8080", "127.0.0.1.evil.example", "localhost.evil.example:8080", "127.0.0.1:evil.example", "192.168.1.5:8080", "localhost:", ""] {
        assert!(foreign(Some(host), None).is_some(), "{host:?}");
    }
    // Every page has an origin: another site's, a file's or a frame's ("null"), another port's of this PC.
    for origin in ["http://evil.example", "null", "http://127.0.0.1:3000", "http://localhost:8080"] {
        assert!(foreign(Some("127.0.0.1:8080"), Some(origin)).is_some(), "{origin:?}");
    }
}

/// Another device is answered with the key alone, sent as either API sends one; this PC's programs need none, also where
/// there is one; and a web page is refused wherever it is.
#[test]
fn another_device_needs_the_key() {
    use super::http::refused;
    let key = "0123456789abcdefABCDEF";
    let asked = |from: &str, headers: &[(&str, &'static str)], key: &str| {
        refused(from.parse().unwrap(), |name| headers.iter().find(|(k, _)| *k == name).map(|(_, v)| *v), key).map(|(status, _)| status)
    };
    let at = ("host", "192.168.1.5:8080");
    for sent in [("authorization", "Bearer 0123456789abcdefABCDEF"), ("authorization", "bearer  0123456789abcdefABCDEF"), ("x-api-key", "0123456789abcdefABCDEF")] {
        assert_eq!(asked("192.168.1.20", &[at, sent], key), None, "{sent:?}");
        assert_eq!(asked("192.168.1.20", &[at, ("origin", "http://192.168.1.5:3000"), sent], key), Some(403), "{sent:?}");
        assert_eq!(asked("192.168.1.20", &[at, sent], ""), Some(401), "a server without a key, {sent:?}");
    }
    // Claude Code sends both headers where it holds two keys: one that is right is enough.
    assert_eq!(asked("192.168.1.20", &[at, ("authorization", "Bearer another"), ("x-api-key", "0123456789abcdefABCDEF")], key), None);
    for sent in [("accept", "*/*"), ("authorization", "Bearer 0123456789abcdefabcdef"), ("authorization", "Bearer 0123456789abcdefABCDE"), ("authorization", "Bearer "), ("authorization", "0123456789abcdefABCDEF"), ("x-api-key", "")] {
        assert_eq!(asked("192.168.1.20", &[at, sent], key), Some(401), "{sent:?}");
        assert_eq!(asked("192.168.1.20", &[at, sent], ""), Some(401), "a server without a key, {sent:?}");
    }
    // This PC's programs: as without a key, and no key lets a name that only points here in.
    assert_eq!(asked("127.0.0.1", &[("host", "127.0.0.1:8080")], key), None);
    assert_eq!(asked("127.0.0.1", &[("host", "evil.example:8080"), ("x-api-key", "0123456789abcdefABCDEF")], key), Some(403));
    assert_eq!(asked("192.168.1.5", &[at], key), Some(401), "this PC by its address in the network is as another device");
}

/// What a stream says while it has nothing to say is a chunk that holds a comment alone, which a client skips.
#[test]
fn a_quiet_stream_says_that_it_is_alive() {
    use super::{wire::Client, Api};
    use std::io::Read;
    let (s, client) = connection(|mut c| {
        let mut said = String::new();
        c.read_to_string(&mut said).unwrap();
        assert_eq!(said, "b\r\n: working\n\n\r\n9\r\ndata: 1\n\n\r\n");
    });
    Client::new(&s, Api::Chat, false).alive("working").unwrap();
    Client::new(&s, Api::Chat, false).send(&1usize.into()).unwrap();
    drop(s);
    client.join().unwrap();
}

/// A connection to a listener of this PC, with what `client` does on the other end in a thread of its own: the
/// server's end, and the thread.
fn connection(client: impl FnOnce(std::net::TcpStream) + Send + 'static) -> (std::net::TcpStream, std::thread::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap();
    let thread = std::thread::spawn(move || client(std::net::TcpStream::connect(at).unwrap()));
    (listener.accept().unwrap().0, thread)
}

/// A web page's request is refused without its body being held: here it says 400 MB and sends 10 bytes, and the
/// refusal is still 403, where the server made room for 400 MB and then found the body cut off.
#[test]
fn a_web_pages_body_is_not_held() {
    use super::http::{read_request, WAITS};
    use std::io::Write;
    let head = "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nOrigin: http://evil.example\r\nContent-Length: 400000000\r\n\r\n0123456789";
    let (s, client) = connection(move |mut c| c.write_all(head.as_bytes()).unwrap());
    assert!(matches!(read_request(&s, WAITS, "", &Default::default()), Err(Some(u)) if u.why.status == 403));
    client.join().unwrap();
    // The same request from a program is read as before, and its body cut off is a 400.
    let head = "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Length: 400\r\n\r\n0123456789";
    let (s, client) = connection(move |mut c| c.write_all(head.as_bytes()).unwrap());
    assert!(matches!(read_request(&s, WAITS, "", &Default::default()), Err(Some(u)) if u.why.status == 400));
    client.join().unwrap();
}

/// A request sent to the server at `at`, and its whole answer.
fn ask(at: std::net::SocketAddr, request: &str) -> String {
    use std::io::{Read, Write};
    let mut c = std::net::TcpStream::connect(at).unwrap();
    c.write_all(request.as_bytes()).unwrap();
    let mut said = String::new();
    c.read_to_string(&mut said).unwrap();
    said
}

/// What needs no model is answered while the model loads and while it works: before the door, all of it waited until the
/// reply being written had ended.
#[test]
fn the_door_answers_while_the_model_loads_and_works() {
    use super::door::{Door, To};
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};
    let wait = || std::thread::sleep(std::time::Duration::from_millis(150));
    let door = Door::open(TcpListener::bind("127.0.0.1:0").unwrap(), String::new()).unwrap();
    let at = door.at;
    let get = move |path: &str| ask(at, &format!("GET {path} HTTP/1.1\r\nHost: {at}\r\n\r\n"));
    let post = |path: &str| {
        let mut c = TcpStream::connect(at).unwrap();
        c.write_all(format!("POST {path} HTTP/1.1\r\nHost: {at}\r\nContent-Length: 2\r\n\r\n{{}}").as_bytes()).unwrap();
        c
    };
    // The model loads: /health says so, beside a client that sends nothing, and the model's name waits for the load.
    let _silent = TcpStream::connect(at).unwrap();
    let loading = get("/health");
    assert!(loading.starts_with("HTTP/1.1 503 Service Unavailable\r\n") && loading.ends_with(r#"{"status":"loading"}"#), "{loading}");
    let models = std::thread::spawn(move || get("/v1/models"));
    wait();
    assert!(!models.is_finished());
    door.loaded("the model".into(), "built-in");
    assert!(models.join().unwrap().ends_with("\r\n\r\nthe model"));
    assert!(get("/health").ends_with(r#"{"status":"ok","busy":false,"tune":"built-in"}"#), "{}", get("/health"));
    // A request is with the model, and what needs none is answered all the same.
    let _chat = post("/v1/chat/completions");
    let asked = door.next();
    assert!(matches!(asked.to, To::Chat) && asked.body.as_slice() == b"{}");
    assert!(get("/health").ends_with(r#"{"status":"ok","busy":true,"tune":"built-in"}"#), "{}", get("/health"));
    assert!(get("/v1/models?of=it").starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(get("/v1/nothing").starts_with("HTTP/1.1 404 "));
    assert!(ask(at, "GET /health HTTP/1.1\r\nHost: evil.example\r\n\r\n").starts_with("HTTP/1.1 403 "));
    // A request whose client goes away while it waits never reaches the model; the one after it does.
    drop(post("/v1/messages"));
    wait();
    let _count = post("/v1/messages/count_tokens");
    drop(asked);
    assert!(matches!(door.next().to, To::Count));
}

/// The network's other devices let in and shut out while the engine runs (`POST /keyhole/lan`), by this PC's own programs
/// alone, and on this PC's addresses as they change: a key too short is refused; each address named gets a listener at
/// the door's port, one no longer named has its listener ended and its port freed (the app names this PC's addresses
/// again as they change: before, a listener once opened stayed until the switch was turned off, and one opened for an
/// address that had gone could not be ended); an answer without "at" keeps them; a key of "" shuts them all. This PC's
/// own addresses 127.0.0.2 and 127.0.0.3 stand in for a network's, since another device's cannot be made here.
#[test]
fn other_devices_are_let_in_on_this_pcs_addresses_as_they_change() {
    use super::door::Door;
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::time::Duration;
    let door = Door::open(TcpListener::bind("127.0.0.1:0").unwrap(), String::new()).unwrap();
    let at = door.at;
    let lan = |body: &str| ask(at, &format!("POST /keyhole/lan HTTP/1.1\r\nHost: {at}\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
    let (two, three): (SocketAddr, SocketAddr) = (format!("127.0.0.2:{}", at.port()).parse().unwrap(), format!("127.0.0.3:{}", at.port()).parse().unwrap());
    let open = |a: SocketAddr| TcpStream::connect_timeout(&a, Duration::from_millis(500)).is_ok();
    let short = lan(r#"{"key": "short"}"#);
    assert!(short.starts_with("HTTP/1.1 400 ") && short.contains("16 characters"), "{short}");
    assert!(lan(r#"{"at": []}"#).starts_with("HTTP/1.1 400 "));
    assert!(!open(two) && !open(three));
    let on = lan(r#"{"key": "abcdefghijklmnop0123", "at": ["127.0.0.2", "not an address", "0.0.0.0", "127.0.0.2"]}"#);
    assert!(on.starts_with("HTTP/1.1 200 ") && on.ends_with(&format!(r#"{{"lan":true,"at":["{two}"],"refused":[]}}"#)), "{on}");
    assert!(open(two) && !open(three));
    door.loaded("the model".into(), "built-in");
    assert!(ask(two, &format!("GET /health HTTP/1.1\r\nHost: {at}\r\n\r\n")).starts_with("HTTP/1.1 200 "));
    // The address changes: the old listener is ended at once, and its port is free again.
    let moved = lan(r#"{"key": "abcdefghijklmnop0123", "at": ["127.0.0.3"]}"#);
    assert!(moved.ends_with(&format!(r#"{{"lan":true,"at":["{three}"],"refused":[]}}"#)), "{moved}");
    assert!(!open(two) && open(three));
    let held = TcpListener::bind(two).expect("the ended listener's port is free");
    // An address another program holds the port of is refused, with why, and the others are let in.
    let both = lan(r#"{"key": "abcdefghijklmnop0123", "at": ["127.0.0.2", "127.0.0.3"]}"#);
    assert!(both.contains(&format!(r#""at":["{three}"],"refused":["{two}: "#)), "{both}");
    drop(held);
    // A new key alone keeps the addresses; none at all ends every listener.
    let key = lan(r#"{"key": "a-new-key-of-twenty-chars"}"#);
    assert!(key.ends_with(&format!(r#"{{"lan":true,"at":["{three}"],"refused":[]}}"#)), "{key}");
    let none = lan(r#"{"key": "a-new-key-of-twenty-chars", "at": []}"#);
    assert!(none.ends_with(r#"{"lan":true,"at":[],"refused":[]}"#) && !open(three), "{none}");
    lan(r#"{"key": "abcdefghijklmnop0123", "at": ["127.0.0.2"]}"#);
    let off = lan(r#"{"key": ""}"#);
    assert!(off.starts_with("HTTP/1.1 200 ") && off.ends_with(r#"{"lan":false,"at":[],"refused":[]}"#), "{off}");
    assert!(!open(two) && !open(three));
    assert!(ask(at, &format!("GET /health HTTP/1.1\r\nHost: {at}\r\n\r\n")).starts_with("HTTP/1.1 200 "));
}

/// Which connections of the network's other devices reach the door at all, before the key is asked: on a door that takes
/// every address of this PC (a start with KEYHOLE_LAN_KEY), those to an address the app named (KEYHOLE_LAN_AT, then
/// `POST /keyhole/lan`), and every one where none was named; this PC's own programs always. The addresses named are
/// taken as IP addresses, each once, 0.0.0.0 and :: left out.
#[test]
fn other_devices_reach_only_the_addresses_named() {
    use super::door::{addresses, lets_in};
    use std::net::IpAddr;
    let ip = |a: &str| a.parse::<IpAddr>().unwrap();
    let (home, vpn, here) = (ip("192.168.1.23"), ip("100.101.102.103"), ip("127.0.0.1"));
    let named = addresses(["192.168.1.23", " 192.168.1.23", "not an address", "0.0.0.0", "::", "fd00::1", ""].into_iter());
    assert_eq!(named, [home, ip("fd00::1")]);
    assert!(lets_in(None, ip("192.168.1.50"), vpn) && lets_in(Some(&named), ip("192.168.1.50"), home));
    assert!(!lets_in(Some(&named), ip("100.64.0.9"), vpn) && !lets_in(Some(&[]), ip("192.168.1.50"), home));
    assert!(lets_in(Some(&[]), here, vpn) && lets_in(Some(&named), ip("::1"), vpn));
}

/// A request that comes a byte at a time is refused once its head's or its body's time is up, however often the
/// bytes come: the server waited for each byte up to 60 s before.
#[test]
fn a_request_that_comes_slowly_is_refused_in_time() {
    use super::http::read_request;
    use std::io::Write;
    use std::time::{Duration, Instant};
    let short = Duration::from_millis(400);
    for (fast, slow) in [("POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1", "\r\nX-Slow: 123456789"), ("POST /v1/messages HTTP/1.1\r\nContent-Length: 90\r\n\r\n", "0123456789")] {
        // A byte every 50 ms for 4 s, unless the server closes the connection.
        let (s, client) = connection(move |mut c| {
            c.write_all(fast.as_bytes()).unwrap();
            for &b in slow.as_bytes().iter().cycle().take(80) {
                std::thread::sleep(Duration::from_millis(50));
                if c.write_all(&[b]).is_err() {
                    break;
                }
            }
        });
        let t = Instant::now();
        let read = read_request(&s, [short, short], "", &Default::default());
        assert!(matches!(&read, Err(Some(u)) if u.why.status == 408) && t.elapsed() < 4 * short, "{fast:?}: {read:?} in {:?}", t.elapsed());
        drop(s);
        client.join().unwrap();
    }
    // One that says nothing is told nothing: the refusal it got lay there as the answer to a request sent on it later.
    let (close, wait) = std::sync::mpsc::channel::<()>();
    let (s, client) = connection(move |_c| _ = wait.recv());
    assert!(matches!(read_request(&s, [short, short], "", &Default::default()), Err(None)));
    (close.send(()).unwrap(), client.join().unwrap());
}

/// A reply's write to a client that has stopped reading fails once it has waited `WRITE_WAIT` (here a fifth of a
/// second), and the reply ends as one whose client has gone: before, the write waited for good.
#[test]
fn a_client_that_does_not_read_ends_the_reply() {
    use super::{http::{taken, WRITE_WAIT}, wire::Client, Api};
    use std::time::{Duration, Instant};
    let (stop, wait) = std::sync::mpsc::channel::<()>();
    let (s, client) = connection(move |_c| _ = wait.recv()); // connected, and never reading
    taken(&s);
    assert_eq!(s.write_timeout().unwrap(), Some(WRITE_WAIT));
    s.set_write_timeout(Some(Duration::from_millis(200))).unwrap();
    let (piece, t) = (Json::from("x".repeat(1 << 16)), Instant::now());
    assert!((0..100_000).try_for_each(|_| Client::new(&s, Api::Chat, false).send(&piece)).is_err() && t.elapsed() < Duration::from_secs(20));
    stop.send(()).unwrap();
    client.join().unwrap();
}

/// A body grows as it comes, never ahead of it: a client that announces 400 MB and sends 1 MiB has the server hold
/// 2 MiB, where room for the whole announced body was made before a byte of it had come. A whole body is read as it was
/// sent, in at most twice its bytes.
#[test]
fn a_body_grows_as_it_comes() {
    use super::http::grow;
    use std::io::Read;
    let (mut came, mut body) = (std::io::repeat(b'x').take(1 << 20), vec![]);
    let e = grow(&mut came, 400_000_000, &mut body).unwrap_err();
    assert!(e.to_string().contains("cut off after 1048576 of its 400000000 bytes"), "{e}");
    assert!(body.len() == 1 << 20 && body.capacity() <= 2 << 20, "{} bytes in room for {}", body.len(), body.capacity());
    for n in [0, 1, 1 << 20, (1 << 20) + 1, 5_000_000] {
        let sent: Vec<u8> = (0..n + 7).map(|i| (i * 31 % 251) as u8).collect();
        let mut body = b"head".to_vec();
        grow(&mut &sent[..], n, &mut body).unwrap();
        assert!(body[4..] == sent[..n] && body.capacity() <= 2 * body.len() + (1 << 20), "{n}: room for {}", body.capacity());
    }
}

/// The server holds `HELD_MOST` bytes of bodies at once, and reads `READ_AT_ONCE` bodies at once: a request past either
/// is refused with 503 once its body has come, and is answered again once the others are done with. Before, every body
/// was held whatever the others held: six connections that announced 500 MB each and sent 1 MB took 2.9 GB of the
/// engine's RAM.
#[test]
fn the_server_holds_bodies_within_bounds() {
    use super::http::{read_request, Bodies, HELD_MOST, READ_AT_ONCE};
    use std::io::Write;
    use std::sync::{mpsc::channel, Arc};
    use std::time::Duration;
    let bodies = Arc::new(Bodies::default());
    let waits = [Duration::from_secs(10), Duration::from_secs(10)];
    // A connection that announces `n` bytes and sends `sent` of them, then waits for a word before it closes; the
    // server's read of it, on a thread of its own: the status or the body.
    let open = |n: usize, sent: usize| {
        let (close, wait) = channel::<()>();
        let head = format!("POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {n}\r\n\r\n{}", "x".repeat(sent));
        let (s, client) = connection(move |mut c| {
            c.write_all(head.as_bytes()).unwrap();
            _ = wait.recv();
        });
        let bodies = bodies.clone();
        let read = std::thread::spawn(move || read_request(&s, waits, "", &bodies).map(|h| (h.body, h.hold)).map_err(|u| u.map_or((0, String::new()), |u| (u.why.status, u.why.message))));
        (close, client, read)
    };
    let until = |want: (usize, usize)| {
        let t = std::time::Instant::now();
        while bodies.now() != want && t.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(bodies.now(), want);
    };
    // Two bodies as large as the server takes, each 1 KiB of it come: all the room there is. A third is refused.
    let large: Vec<_> = (0..2).map(|_| open(HELD_MOST / 2, 1024)).collect();
    until((HELD_MOST, 2));
    let (close, client, read) = open(10, 10);
    let refused = read.join().unwrap().map(|(body, _)| body);
    assert!(matches!(&refused, Err((503, m)) if m.contains("no room")), "{refused:?}");
    (close.send(()).unwrap(), client.join().unwrap());
    // Once they are gone, a request is read whole, and holds its bytes until it is dropped.
    for (close, client, read) in large {
        close.send(()).unwrap();
        assert!(matches!(read.join().unwrap(), Err((400, _))));
        client.join().unwrap();
    }
    until((0, 0));
    let (close, client, read) = open(10, 10);
    let (body, hold) = read.join().unwrap().unwrap();
    assert_eq!((body.as_slice(), bodies.now()), (&b"xxxxxxxxxx"[..], (10, 0)));
    (drop(hold), close.send(()).unwrap(), client.join().unwrap());
    until((0, 0));
    // As many bodies as are read at once, that come slowly: the next is refused, and they keep their places.
    let slow: Vec<_> = (0..READ_AT_ONCE).map(|_| open(10, 1)).collect();
    until((10 * READ_AT_ONCE, READ_AT_ONCE));
    let (close, client, read) = open(10, 10);
    let refused = read.join().unwrap().map(|(body, _)| body);
    assert!(matches!(&refused, Err((503, m)) if m.contains("at once")), "{refused:?}");
    (close.send(()).unwrap(), client.join().unwrap());
    for (close, client, read) in slow {
        close.send(()).unwrap();
        assert!(matches!(read.join().unwrap(), Err((400, _))));
        client.join().unwrap();
    }
    until((0, 0));
}

/// A reply the engine fails in the middle of ends in its API's words: a stream with an error event and its end (each
/// chunk whole, then the chunk of 0), a reply that does not stream with a 500. Before, a stream stopped where it was, and
/// a request that did not stream had no answer at all.
#[test]
fn a_reply_that_fails_ends_in_its_apis_words() {
    let s = served(Format::Qwen, 8192, |_| ());
    let (chat, messages) = (
        r#"{"error":{"message":"the engine failed while it wrote the reply: the scripted failure","type":"server_error","param":null,"code":null}}"#,
        r#"{"type":"error","error":{"type":"api_error","message":"the engine failed while it wrote the reply: the scripted failure"}}"#,
    );
    let failing = |ask: &dyn Fn(&str) -> Said, more: &str| {
        s.script.fails.store(3, Relaxed);
        ask(more)
    };
    let (by_chat, by_message) = (|more: &str| s.chat("A thought.\n</think>\n\nHello.", more), |more: &str| s.message("A thought.\n</think>\n\nHello.", more));
    let streamed = failing(&by_chat, r#", "stream": true"#);
    let events = streamed.events();
    assert!(streamed.whole && events[events.len() - 2].1 == chat && events[events.len() - 1].1 == "[DONE]", "{events:?}");
    let streamed = failing(&by_message, r#", "stream": true"#);
    assert!(streamed.whole && streamed.events().last() == Some(&("error".into(), messages.into())), "{streamed:?}");
    for (whole, want) in [(failing(&by_chat, ""), chat), (failing(&by_message, ""), messages)] {
        assert!(whole.head.starts_with("HTTP/1.1 500 Internal Server Error\r\n") && whole.body == want, "{whole:?}");
    }
    // The next request is read whole, and answered.
    let next = s.chat("Hm.\n</think>\n\nHello.", "");
    assert_eq!((next.get("choices.0.message.content").as_str(), next.get("usage.prompt_tokens_details.cached_tokens").as_str()), (r#""Hello.""#, "0"));
}

/// A call's id holds a number drawn at the engine's start: the ids of the first request's calls are not those of the
/// first request after another start. They began again at `toolu_1_0` with every start before, and a conversation that
/// went on after one held two calls of one id.
#[test]
fn call_ids_differ_from_one_start_to_the_next() {
    use super::{call_id, drawn, Api};
    assert_eq!(call_id(Api::Chat, 0xc0ffee, 3, 1), "call_00c0ffee_3_1");
    assert_eq!(call_id(Api::Messages, 0xc0ffee, 3, 1), "toolu_00c0ffee_3_1");
    let starts: Vec<u32> = (0..64).map(|_| drawn()).collect();
    let ids: std::collections::BTreeSet<String> = starts.iter().map(|&start| call_id(Api::Messages, start, 1, 0)).collect();
    assert_eq!(ids.len(), 64, "{starts:x?}");
}
