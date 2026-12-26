//! A request read: its conversation, its prompt in the model's format, its sampling and limits; and how a
//! prompt goes through the model and what the server writes into a reply of its own.

use super::conversation::{Call, Message, Role, Tool};
use super::format::{Format, Reader};
use super::pictures::{look, member, too_many, Eyes, Unlooked, GRID};
use super::shed::{after, rendered, shorten, Edge, Made, Rendered, Shed};
use super::stops::Stops;
use super::wire::Refusal;
use super::{messages, Api};
use crate::gguf::{self, Gguf};
use crate::json::Json;
use crate::model::{pieces, Model, Picture, Stay};
use crate::{mistral, qwen};
use crate::sampling::{Sampler, Sampling};
use crate::tokenizer::Tokenizer;
use std::io;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// What a prompt holds where a message had a picture and the server sees none: the model's vision part is
/// given to `serve` or not (`Server::sees`). Refusing the request instead ended a
/// real session: Claude Code sends the picture again with every request after.
pub(super) const PICTURE: &str = "[a picture was here; this engine cannot see pictures yet]";

/// And where the server sees pictures and could not read this one (`look`).
pub(super) const UNREAD: &str = "[a picture was here; it could not be read]";

/// And where a message had a part that is neither text nor a picture (a document: Claude Code's Read of a
/// PDF gives one). Said in a line and not refused, for the reason `PICTURE` gives: the client sends the part
/// again with every request after, so one refusal ends the session.
pub(super) const OTHER: &str = "[an attachment was here that this engine cannot read: a document or another kind of file]";

/// The text of a part of a message that is neither text nor a picture, where it holds one: a document given as text or as
/// parts of its own, and a search's result (both the Messages API's), under its title. A PDF or another file holds none
/// that is read here.
pub(super) fn attached(part: &Json) -> Option<String> {
    let source = part.get("source");
    let held = match (part.get("type").and_then(Json::str)?, source.and_then(|s| s.get("type")).and_then(Json::str)) {
        ("document", Some("text")) => source?.get("data")?,
        ("document", Some("content")) => source?.get("content")?,
        ("search_result", _) => part.get("content")?,
        _ => return None,
    };
    let held = text(Some(held), "\n").ok()?;
    Some(part.get("title").and_then(Json::str).map_or(held.clone(), |title| format!("{title}\n{held}")))
}

/// The grid of tokens `look` wrote into a picture's part.
pub(super) fn grid(part: &Json) -> Option<[usize; 2]> {
    match part.get(GRID) {
        Some(Json::Array(g)) if g.len() == 2 => Some([g[0].number()? as usize, g[1].number()? as usize]),
        _ => None,
    }
}

/// A message's content: its text, a string or text parts joined by `sep` (Qwen's template takes the parts
/// of a chat-completions message and writes one after the other; the Messages API's blocks are joined by a
/// newline, `messages/convert.rs`), and the pictures the
/// model is to see, those `look` gave a grid: where in the text each stands (nothing is joined to a picture,
/// as the template writes it) and its grid. Any other picture is a line of text, `PICTURE` or `UNREAD`; another part is
/// the text it holds (`attached`), or `OTHER`.
pub(super) fn content(v: Option<&Json>, sep: &str) -> Result<(String, Vec<(usize, [usize; 2])>), String> {
    match v {
        None | Some(Json::Null) => Ok(Default::default()),
        Some(Json::String(s)) => Ok((s.clone(), vec![])),
        Some(Json::Array(parts)) => {
            let (mut text, mut pictures, mut joins) = (String::new(), vec![], false); // joins: a text part is the last
            for p in parts {
                let held;
                let piece = match (p.get("type").and_then(Json::str), p.get("text").and_then(Json::str)) {
                    (Some("text"), Some(t)) => t,
                    (Some("image" | "image_url"), _) => match grid(p) {
                        None => PICTURE,
                        Some([0, _] | [_, 0]) => UNREAD,
                        Some(seen) => {
                            pictures.push((text.len(), seen));
                            joins = false;
                            continue;
                        }
                    },
                    _ => {
                        held = attached(p);
                        held.as_deref().unwrap_or(OTHER)
                    }
                };
                text += if joins { sep } else { "" };
                text += piece;
                joins = true;
            }
            Ok((text, pictures))
        }
        Some(_) => Err("a message's content is a string or a list of parts".into()),
    }
}

/// A content that holds no picture for the model (a system message, an assistant's): its text.
pub(super) fn text(v: Option<&Json>, sep: &str) -> Result<String, String> {
    content(v, sep).map(|(text, _)| text)
}

/// What a request asks its answer to be: `response_format`; `output_config.format` in Anthropic's API, `output_format`
/// before it.
pub(super) fn answer_format(body: &Json) -> Option<&Json> {
    let anthropic = || body.get("output_config").and_then(|c| c.get("format")).or_else(|| body.get("output_format"));
    body.get("response_format").or_else(anthropic).filter(|f| **f != Json::Null)
}

/// A request that wants its answer as JSON (`answer_format`) says so to the model at the end of the system text of
/// `messages`, for either API: with the schema, where it gives one, and what its name and description say of it. The model
/// is asked and not held to it, `strict` or not: its picks are not looked at. Nothing is said for `{"type": "text"}`, nor where the template of `chat` has a place of its own
/// for the schema (`Format::render`).
pub(super) fn ask_for_json(body: &Json, chat: Format, messages: &mut Vec<Message>) -> Result<(), String> {
    let Some(format) = answer_format(body) else { return Ok(()) };
    let asked = "Your answer to the user is JSON and nothing else: no words before or after it, and no code fence around it.";
    let own = format.get("json_schema").unwrap_or(format); // OpenAI's puts the schema a level down
    let schema = own.get("schema").filter(|s| s.truthy());
    let asked = match (format.get("type").and_then(Json::str), schema) {
        (Some("text"), _) => return Ok(()),
        _ if chat == Format::Mistral && mistral::schema(format).is_some() => return Ok(()),
        (Some("json_object"), None) => format!("{asked} It is one JSON object."),
        (Some("json_object" | "json_schema"), schema) => {
            let of = own.get("description").and_then(Json::str).map_or(String::new(), |d| format!(" ({d})"));
            schema.map_or(asked.to_string(), |s| format!("{asked} It matches this JSON schema{of}:\n{}", s.spaced()))
        }
        _ => return Err("the answer's format is of type text, json_object or json_schema (response_format, output_config.format)".into()),
    };
    match messages.first_mut().filter(|m| matches!(m.role, Role::System | Role::Developer)) {
        Some(system) => system.content += &format!("{}{asked}", if system.content.is_empty() { "" } else { "\n\n" }),
        None => messages.insert(0, Message { role: Role::System, content: asked, reasoning: String::new(), calls: vec![], pictures: vec![] }),
    }
    Ok(())
}

/// What a request asks for that the engine cannot give and a program would miss in the answer, refused in words that say
/// what to send instead: several answers, the tokens' probabilities, and functions as they were declared before `tools`.
fn cannot(body: &Json) -> Result<(), Refusal> {
    let above = |key: &str, most: f64| body.get(key).and_then(Json::number).is_some_and(|n| n > most);
    let why = match () {
        _ if above("n", 1.0) => ("n", "n must be 1: the engine writes one answer to a request"),
        _ if body.get("logprobs") == Some(&Json::Bool(true)) => ("logprobs", "logprobs must be false: the engine does not give the tokens' probabilities"),
        _ if above("top_logprobs", 0.0) => ("top_logprobs", "top_logprobs must be 0: the engine does not give the tokens' probabilities"),
        _ if body.get("functions").is_some_and(Json::truthy) => ("functions", "functions are not taken: send them as tools ([{\"type\": \"function\", \"function\": {...}}])"),
        _ if body.get("function_call").is_some_and(Json::truthy) => ("function_call", "function_call is not taken: send tools and tool_choice"),
        _ if !matches!(body.get("stream"), None | Some(Json::Null | Json::Bool(_))) => ("stream", "stream must be true or false"),
        _ => return Ok(()),
    };
    Err(Refusal::from(why.1.to_string()).of(why.0))
}

/// What a request asks for that it is answered without, in words of our own for the log's line (never the request's), so
/// that whoever looks for a reason finds it: the tools that Anthropic's servers run or know the parameters of, of which the
/// model is told the name alone; a `thread`, whose earlier messages are Anthropic's to keep; and settings of the draw that
/// the engine does not have.
pub(super) fn left_out(body: &Json) -> Vec<&'static str> {
    const OWN: [&str; 10] = ["web_search", "web_fetch", "code_execution", "tool_search_tool", "mcp_toolset", "computer", "bash", "text_editor", "memory", "advisor"];
    let mut out = vec![];
    if let Some(Json::Array(tools)) = body.get("tools") {
        let kinds = tools.iter().filter(|t| t.get("input_schema").is_none()).filter_map(|t| t.get("type").and_then(Json::str)).filter(|k| !matches!(*k, "function" | "custom"));
        out.extend(kinds.map(|k| OWN.into_iter().find(|own| k.starts_with(own)).unwrap_or("a tool of a type of its own")));
    }
    let number = |key: &str| body.get(key).and_then(Json::number).is_some_and(|n| n != 0.0);
    out.extend(["thread", "mcp_servers", "logit_bias"].into_iter().filter(|key| body.get(key).is_some_and(Json::truthy)));
    out.extend(["frequency_penalty", "presence_penalty"].into_iter().filter(|key| number(key)));
    out.extend(body.get("thinking").and_then(|t| t.get("budget_tokens")).map(|_| "thinking.budget_tokens"));
    out.extend(effort(body).err());
    out.dedup();
    out
}

/// The reasoning effort a request asks for, in the words that every template's own `effort` takes (`qwen::effort_in`,
/// `mistral::effort`): `none` where it turns the thinking off, None where it says nothing of it. Programs say it in several
/// places, and either API takes them all: `reasoning_effort` (OpenAI's), `output_config.effort` (Anthropic's), `reasoning`
/// {"effort", "enabled"} (OpenRouter's) and `chat_template_kwargs` {"reasoning_effort", "enable_thinking", "thinking"} (vLLM's and
/// llama.cpp's), the first of them that is there; and `thinking` {"type": "disabled"} or `enable_thinking` false turn the
/// thinking off whatever the word. Err, in words for the log's line, for a word that is none of the efforts: the request is
/// answered at the model's default.
pub(super) fn effort(body: &Json) -> Result<Option<&'static str>, &'static str> {
    let at = |path: [&str; 2]| body.get(path[0]).and_then(|x| x.get(path[1])).filter(|x| **x != Json::Null);
    let off = |x: Option<&Json>| x == Some(&Json::Bool(false));
    if at(["thinking", "type"]).and_then(Json::str) == Some("disabled") || off(at(["reasoning", "enabled"])) || off(body.get("enable_thinking"))
        || off(at(["chat_template_kwargs", "enable_thinking"])) || off(at(["chat_template_kwargs", "thinking"])) {
        return Ok(Some("none"));
    }
    let said = body.get("reasoning_effort").filter(|x| **x != Json::Null).or_else(|| at(["output_config", "effort"])).or_else(|| at(["reasoning", "effort"])).or_else(|| at(["chat_template_kwargs", "reasoning_effort"]));
    let Some(said) = said else { return Ok(None) };
    match said.str().unwrap_or("?").trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "disabled" => Ok(Some("none")),
        "minimal" => Ok(Some("minimal")),
        "low" => Ok(Some("low")),
        "medium" => Ok(Some("medium")),
        "high" => Ok(Some("high")),
        "xhigh" => Ok(Some("xhigh")),
        "max" => Ok(Some("max")),
        "" | "auto" | "default" => Ok(None),
        _ => Err("an effort that it does not know, so the model's default"),
    }
}

/// The request's messages and tools, as `format` renders them; text parts joined by nothing, as the templates
/// write them.
fn conversation(body: &Json, format: Format) -> Result<(Vec<Message>, Vec<Tool>), String> {
    let sep = "";
    let Some(Json::Array(list)) = body.get("messages").filter(|m| m.truthy()) else { return Err("\"messages\" must be a list of at least one message".into()) };
    let mut messages = vec![];
    for m in list {
        let role = match m.get("role").and_then(Json::str) {
            Some("system") => Role::System,
            Some("developer") => Role::Developer,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            other => return Err(format!("a message's role is system, developer, user, assistant or tool, not {}", other.unwrap_or("missing"))),
        };
        let mut calls = vec![];
        match m.get("tool_calls") {
            None | Some(Json::Null) => {}
            Some(Json::Array(list)) => {
                for c in list {
                    let f = c.get("function");
                    let name = f.and_then(|f| f.get("name")).and_then(Json::str).ok_or("a tool call needs function.name")?;
                    let arguments = match f.and_then(|f| f.get("arguments")) {
                        Some(Json::String(a)) => a.clone(),
                        None | Some(Json::Null) => "{}".into(),
                        Some(a) => a.to_string(), // an object instead of its JSON text
                    };
                    calls.push(Call { name: name.into(), arguments });
                }
            }
            Some(_) => return Err("tool_calls must be a list".into()),
        }
        let reasoning = text(m.get("reasoning_content").or(m.get("reasoning")), sep)?;
        let (content, pictures) = content(m.get("content"), sep)?;
        messages.push(Message { role, content, reasoning, calls, pictures });
    }
    ask_for_json(body, format, &mut messages)?;
    let mut tools = vec![];
    match body.get("tools") {
        None | Some(Json::Null) => {}
        Some(Json::Array(list)) => {
            for t in list {
                let f = t.get("function").ok_or("a tool needs a function")?;
                let name = f.get("name").and_then(Json::str).ok_or("a tool's function needs a name")?;
                let description = f.get("description").and_then(Json::str).unwrap_or("").into();
                tools.push(Tool { name: name.into(), description, parameters: f.get("parameters").cloned().unwrap_or(Json::Null) });
            }
        }
        Some(_) => return Err("tools must be a list".into()),
    }
    // tool_choice {"type": "allowed_tools"}: those of the tools that it names, and no other.
    if let Some(Json::Array(allowed)) = body.get("tool_choice").and_then(|c| c.get("allowed_tools")).and_then(|a| a.get("tools")) {
        tools.retain(|t| allowed.iter().any(|a| a.get("function").and_then(|f| f.get("name")).and_then(Json::str) == Some(&t.name)));
    }
    Ok((messages, tools))
}

/// The model's own tokens for an assistant's message, given the prompt's tokens before it (`own`, `Format::render`).
pub type Own<'a> = &'a mut dyn FnMut(&[u32], &Message) -> Option<Vec<u32>>;

/// The prompt of a chat-completions request in tokens, with the turns `own` gives, and the tools it
/// declares. Its first `short` steps are in the short form (`shorten`; 0: the conversation as it was sent),
/// and `Cut` says what that made of it.
pub fn prompt(tok: &Tokenizer, format: Format, body: &Json, own: Own, short: usize) -> Result<Rendered, String> {
    let (mut messages, tools) = conversation(body, format)?;
    let mut cut = shorten(&mut messages, short);
    let prompt = format.render(tok, &messages, &tools, effort(body).unwrap_or(None), answer_format(body), &mut after(own, short, &mut cut.at))?;
    Ok((prompt, tools, cut))
}

/// The prompt of a chat-completions request as `serve --vision` renders it before any picture is encoded:
/// each picture of a user's message or a tool's result looked at as `look` looks at it (decoded, sized at
/// most as many tokens as `serve` has it unless told otherwise), and its tokens where the template writes it. For `engine
/// servecheck`, whose fixtures of pictures llama.cpp's server renders with the model's vision part (lab/qwenfixture.py `pictures`).
pub fn prompt_seen(tok: &Tokenizer, format: Format, body: &Json) -> Result<Vec<u32>, String> {
    let (mut body, eyes) = (body.clone(), Eyes::new(PathBuf::new(), format.kind(), format.kind().cap()));
    look(Some(&eyes), &mut body, &|| false).map_err(|e| match e {
        Unlooked::Many(count) => too_many(count),
        Unlooked::Gone => unreachable!("no client to go away"),
    })?;
    prompt(tok, format, &body, &mut |_, _| None, 0).map(|(tokens, _, _)| tokens)
}

/// A request's prompt, rendered by an API with so many of its first steps short: the tokens, the tools
/// declared, and what the short form made of the conversation.
pub(super) type Render = fn(&Tokenizer, Format, &Json, Own, usize) -> Result<Rendered, String>;

/// A request, read: what the reply is written from, whichever API asked.
pub(super) struct Request {
    pub(super) prompt: Vec<u32>,
    pub(super) pictures: Vec<Picture>,    // the prompt's pictures, each at its place with its rows (`Server::see`)
    pub(super) marks: Vec<(usize, u64)>,  // and each one's place and hash, for what the context keeps of the prompt
    pub(super) tools: Vec<Tool>, // as declared: a call's arguments are typed by them
    pub(super) sampler: Sampler,
    pub(super) limit: usize, // tokens to write at most; usize::MAX: none given
    pub(super) stream: bool,
    pub(super) count: bool, // stream_options.include_usage: the usage in a chunk of its own
    pub(super) calls: Calls,
    pub(super) stops: Vec<String>, // the texts that end the answer (`Stops`)
    pub(super) restart: bool,  // keyhole_restart
    pub(super) chat: Option<String>, // keyhole_chat: the client's name for the conversation, by which it is kept on the drive (saved.rs)
    pub(super) edge: Edge,           // how far the conversation is shed in this prompt: the server's to remember once it serves the request
    pub(super) at: usize,            // the prompt's tokens before the first step left whole, where a checkpoint is to stay (0: nowhere)
    pub(super) made: Option<Made>,   // what this request shed
    pub(super) unseen: Vec<usize>,   // the request's pictures that the short form no longer shows (`Cut::unseen`)
    pub(super) asked: Option<Sampling>, // with KEYHOLE_SAMPLING=model, what the request asked for where it differs from the model's
}

/// The calls a reply is to make: `tool_choice`, and `parallel_tool_calls` (`disable_parallel_tool_use` in Anthropic's API).
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Calls {
    pub(super) none: bool, // none, the request declaring no tools: the reply ends where one would begin
    pub(super) never: bool, // none of the tools it declares (tool_choice none): none begins, and the reply is text to its end
    pub(super) one: bool,  // one at most: the reply ends with it
    pub(super) must: Option<Option<String>>, // the answer is a call: of any tool, or of this one (`Format::begin_call`)
}

impl Calls {
    /// As `body` asks, in either API's words, of the `tools` its prompt declares: where it declares none, there is none to
    /// call, and none can be asked for.
    fn of(body: &Json, tools: &[Tool]) -> Result<Calls, Refusal> {
        let choice = body.get("tool_choice").filter(|c| **c != Json::Null);
        let word = |c: Option<&Json>, key: &str| c.and_then(|c| c.get(key)).and_then(Json::str).map(str::to_string);
        let kind = choice.and_then(Json::str).map(str::to_string).or_else(|| word(choice, "type"));
        let refused = |why: String| Err(Refusal::from(why).of("tool_choice"));
        let must = match kind.as_deref() {
            Some("required" | "any") => Some(None),
            Some("function" | "tool") => match word(choice.and_then(|c| c.get("function")), "name").or_else(|| word(choice, "name")) {
                Some(name) if tools.iter().any(|t| t.name == name) => Some(Some(name)),
                Some(name) => return refused(format!("tool_choice names the tool {name}, which is not among the request's tools")),
                None => return refused("tool_choice names no tool".into()),
            },
            Some("allowed_tools") if word(choice.and_then(|c| c.get("allowed_tools")), "mode").as_deref() == Some("required") => Some(None),
            _ => None,
        };
        if must.is_some() && tools.is_empty() {
            return refused("tool_choice asks for a call, and the request declares no tools".into());
        }
        let apart = body.get("parallel_tool_calls") == Some(&Json::Bool(false));
        let alone = choice.and_then(|c| c.get("disable_parallel_tool_use")) == Some(&Json::Bool(true));
        Ok(Calls { none: tools.is_empty(), never: kind.as_deref() == Some("none") && !tools.is_empty(), one: apart || alone || matches!(must, Some(Some(_))), must })
    }
}

/// KEYHOLE_SAMPLING=model: every request is drawn at the model file's temperature, top_p, top_k and min_p, whatever it asks.
/// A client may ask for nearly the most likely token at every step (VS Code's Copilot sends a temperature of its own,
/// 0.1 or 0, and no setting changes it), which makes a thinking model repeat itself without end, as its makers warn: a
/// session of VS Code on Qwen4-35B-A3B wrote the same call 42 times. Unset, or "request", a request's own values win, as
/// OpenAI's and Anthropic's APIs have it; the app and chat.sh set "model" (docs/other-tools.md).
pub fn model_sampling() -> bool {
    std::env::var("KEYHOLE_SAMPLING").is_ok_and(|v| v == "model")
}

/// The draw's settings as the model file has them (`general.sampling.*`); where it has none, temperature 1, top_p 1, no
/// top_k and no min_p.
pub fn sampling(g: &Gguf) -> Sampling {
    let float = |name: &str, none: f64| g.floats.get(&format!("general.sampling.{name}")).copied().unwrap_or(none);
    Sampling { temperature: float("temp", 1.0), top_p: float("top_p", 1.0), top_k: g.ints.get("general.sampling.top_k").map(|&k| k as usize), min_p: float("min_p", 0.0) }
}

/// The JSON values a request's body may hold for each token of a context (`most_values`). A value of a conversation
/// is a token of its prompt or more (a word of text, a number, a key of a tool's schema), but for the few that no
/// template writes: a block's type, a call's id, `cache_control`, two or three a message. Eight for each token leaves
/// that room several times over, and a history that `serve --shed` makes shorter than it was sent.
const VALUES_PER_TOKEN: usize = 8;

/// The most JSON values a request's body may hold where the context holds `ctx` tokens (`VALUES_PER_TOKEN`), and
/// never fewer than for a context of 131,072 tokens. A value takes some 50 bytes of RAM once parsed, beside the text of
/// a string: a body of 32 MB that held a list of 16 million zeros took 0.8 GB, and one of 512 MB would have taken
/// 13 GB on the model's thread, where an allocation that fails ends the engine. At a context of 262,144 tokens the
/// bound is 2,097,152 values, some 100 MB.
pub(super) fn most_values(ctx: usize) -> usize {
    VALUES_PER_TOKEN.saturating_mul(ctx.max(1 << 17))
}

/// Why a request was refused, for the server's log: a kind and its counts, and nothing else, so that no text of a
/// request reaches the log (a refusal's message may quote a call's arguments, a role or a tool's name; it goes to the
/// client alone).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Refused {
    Body { bytes: usize },
    Values { bytes: usize, most: usize },
    Conversation { messages: usize },
    Text { ctx: usize },
    Context { prompt: usize, asked: Option<usize>, ctx: usize },
    Pictures { pictures: usize },
    Field { name: &'static str },
}

impl Refused {
    /// The log's words for it.
    pub(super) fn line(&self) -> String {
        match *self {
            Refused::Body { bytes } => format!("its body of {bytes} bytes is not a request"),
            Refused::Values { bytes, most } => format!("its body of {bytes} bytes holds more than {most} JSON values"),
            Refused::Conversation { messages } => format!("its conversation of {messages} messages is not one the server renders"),
            Refused::Text { ctx } => format!("its text is more than a context of {ctx} tokens holds, and was not tokenized"),
            Refused::Context { prompt, asked: None, ctx } => format!("its prompt of {prompt} tokens does not fit a context of {ctx}"),
            Refused::Context { prompt, asked: Some(asked), ctx } => format!("its prompt of {prompt} tokens and the {asked} it asks for do not fit a context of {ctx}"),
            Refused::Pictures { pictures } => format!("its {pictures} pictures could not be seen"),
            Refused::Field { name } => format!("its field {name} asks for what the engine does not take"),
        }
    }
}

/// The kind of the refusal of a request of `messages` whose prompt could not be rendered, for a context of `ctx` tokens:
/// text past what that context holds (`qwen::TOO_LONG`), or a conversation the server does not render.
pub(super) fn unrendered(message: &str, messages: usize, ctx: usize) -> Refused {
    match message.starts_with(qwen::TOO_LONG) {
        true => Refused::Text { ctx },
        false => Refused::Conversation { messages },
    }
}

/// The tokens that the text of a conversation holds at least, where a render refused it for its bytes (`qwen::TOO_LONG`)
/// and counted no further; `longest`: the bytes of the vocabulary's longest token.
fn at_least(message: &str, longest: usize) -> Option<usize> {
    let bytes: usize = message.strip_prefix(qwen::TOO_LONG)?.split(' ').next()?.parse().ok()?;
    Some(bytes.div_ceil(longest.max(1)))
}

/// A conversation of `tokens` tokens that a context of `ctx` does not hold with room for an answer, as chat completions
/// says it: OpenAI's own sentence, its code and its field. Clients know the case by them, and shorten the conversation or
/// say what to do: litellm, which Aider sends its requests through, looks for "this model's maximum context length is", and
/// took the sentence of our own that stood here for any other bad request.
fn overflows(tokens: impl std::fmt::Display, ctx: usize) -> Refusal {
    Refusal::from(format!("This model's maximum context length is {ctx} tokens. However, your messages resulted in {tokens} tokens, which leaves no room for an answer. Please reduce the length of the messages, or give the engine a larger context.")).of("messages").code("context_length_exceeded")
}

/// Why a request of `api` could not be read, for `why` its render or its fields gave: the kind for the log, and the words
/// for the client, which for a text of more bytes than the context holds are those of a conversation too long.
pub(super) fn unread(api: Api, why: Refusal, body: &Json, tok: &Tokenizer, ctx: usize) -> (Refused, Refusal) {
    let messages = match body.get("messages") {
        Some(Json::Array(list)) => list.len(),
        _ => 0,
    };
    let kind = why.param.map_or_else(|| unrendered(&why.message, messages, ctx), |name| Refused::Field { name });
    let why = match (at_least(&why.message, tok.most_text().1), api) {
        (None, _) => why,
        (Some(tokens), Api::Chat) => overflows(format!("at least {tokens}"), ctx),
        (Some(tokens), Api::Messages) => Refusal::from(messages::too_long(tokens, ctx) + ", by the bytes of its text alone"),
    };
    (kind, why)
}

/// A request of `api` as it was read, where its prompt fits a context of `ctx` tokens with room for an answer; else what it
/// is refused with (`unread`). Through the Messages API the answer's `max_tokens` has to fit too (`messages::fits`).
pub(super) fn judged(api: Api, read: Result<Request, Refusal>, body: &Json, tok: &Tokenizer, ctx: usize) -> Result<Request, (Refused, Refusal)> {
    let r = read.map_err(|why| unread(api, why, body, tok, ctx))?;
    let prompt = r.prompt.len();
    match api {
        Api::Chat if prompt >= ctx => Err((Refused::Context { prompt, asked: None, ctx }, overflows(prompt, ctx))),
        Api::Chat => Ok(r),
        Api::Messages => match messages::fits(prompt, r.limit, ctx) {
            Ok(()) => Ok(r),
            Err(why) => Err((Refused::Context { prompt, asked: (r.limit != usize::MAX).then_some(r.limit), ctx }, why.into())),
        },
    }
}

/// The tools' results of a request's conversation put in the order of the calls they answer, by the ids of either API. The
/// models' chat format has no ids: a result answers the call of its place, so one sent where it came, by a client that runs
/// a reply's calls side by side, was read as another call's. Results are put in order where each of those behind a reply
/// names a call of it, and no two the same; else they stay as they were sent.
fn in_order(body: &mut Json) {
    let id = |v: &Json, key: &str| v.get(key).and_then(Json::str).map(str::to_string);
    fn kind<'a>(v: &'a Json, key: &str) -> Option<&'a str> {
        v.get(key).and_then(Json::str)
    }
    // The items at `places`, each with the place of its call among the reply's.
    let order = |items: &mut [Json], places: &[usize], key: &str, calls: &[String]| {
        let of: Option<Vec<usize>> = places.iter().map(|&p| id(&items[p], key).and_then(|id| calls.iter().position(|c| *c == id))).collect();
        let Some(of) = of.filter(|of| !of.is_sorted()) else { return };
        let mut taken: Vec<(usize, Json)> = of.into_iter().zip(places.iter().map(|&p| std::mem::replace(&mut items[p], Json::Null))).collect();
        if taken.iter().enumerate().all(|(k, (at, _))| taken[..k].iter().all(|(other, _)| other != at)) {
            taken.sort_by_key(|(at, _)| *at);
        }
        places.iter().zip(taken).for_each(|(&p, (_, item))| items[p] = item);
    };
    let Some(Json::Array(messages)) = member(body, "messages") else { return };
    let (mut calls, mut i): (Vec<String>, usize) = (vec![], 0);
    while i < messages.len() {
        let run = messages[i..].iter().take_while(|m| kind(m, "role") == Some("tool")).count();
        if run > 0 {
            order(messages, &(i..i + run).collect::<Vec<_>>(), "tool_call_id", &calls);
            i += run;
            continue;
        }
        let assistant = kind(&messages[i], "role") == Some("assistant");
        let made = match messages[i].get("tool_calls") {
            Some(Json::Array(made)) if assistant => Some(made.iter().filter_map(|c| id(c, "id")).collect()),
            _ => None,
        };
        if let Some(made) = made {
            calls = made;
        } else if let Some(Json::Array(blocks)) = member(&mut messages[i], "content") {
            let of = |what: &str| -> Vec<usize> { (0..blocks.len()).filter(|&k| kind(&blocks[k], "type") == Some(what)).collect() };
            let (uses, results) = (of("tool_use"), of("tool_result"));
            match assistant {
                true => calls = uses.into_iter().filter_map(|k| id(&blocks[k], "id")).collect(),
                false => order(blocks, &results, "tool_use_id", &calls),
            }
        }
        i += 1;
    }
}

/// A request's body as JSON, for a context of `ctx` tokens; or the refusal's kind and its message. A body that holds
/// more values than such a context's conversation could (`most_values`) is refused as the parser reaches the first
/// value past the bound, before it holds the rest. Its tools' results are in their calls' order (`in_order`).
pub(super) fn parse(body: &[u8], ctx: usize) -> Result<Json, (Refused, String)> {
    let bytes = body.len();
    let text = std::str::from_utf8(body).map_err(|_| (Refused::Body { bytes }, "the body is not UTF-8".to_string()))?;
    let most = most_values(ctx);
    let mut body = Json::parse_within(text, most).map_err(|e| match e {
        Some(e) => (Refused::Body { bytes }, format!("the body is not JSON: {e}")),
        None => (Refused::Values { bytes, most }, format!("the body holds more than {most} JSON values (strings, numbers, lists and objects), more than a conversation for a context of {ctx} tokens holds")),
    })?;
    in_order(&mut body);
    Ok(body)
}

/// The request in `body`, its prompt rendered by `prompt` (the API's) with the model's turns `own` gives
/// (none with keyhole_restart), or what to refuse it with (an invalid_request_error). `sampling`:
/// the draw's settings where the request gives none, and with `model_sampling` (KEYHOLE_SAMPLING=model)
/// whatever it gives (what it gives is checked all the same). Whether the prompt fits the context is the
/// caller's to check. `shed`: when stale parts of the history leave and how far the conversation the server
/// holds is shed (`rendered`); None: never. `vocab`: the tokens the model's logits are of.
pub(super) fn request(tok: &Tokenizer, format: Format, sampling: Sampling, model_sampling: bool, vocab: usize, body: &Json, prompt: Render, own: Own, shed: (Option<Shed>, Edge)) -> Result<Request, Refusal> {
    cannot(body)?;
    let restart = body.get("keyhole_restart") == Some(&Json::Bool(true));
    let chat = body.get("keyhole_chat").and_then(Json::str).filter(|id| super::saved::named(id)).map(str::to_string);
    let none = &mut |_: &[u32], _: &Message| None;
    let own: Own = if restart { none } else { own };
    let ((prompt, tools, cut), edge, made) = rendered(shed.0, shed.1, &mut |short| prompt(tok, format, body, &mut *own, short))?;
    let refused = |key: &'static str, why: String| Refusal::from(why).of(key);
    let number = |key: &'static str| match body.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => v.number().map(Some).ok_or_else(|| refused(key, format!("{key} must be a number"))),
    };
    // A number the request gives in its range, or a refusal that names the field and the range.
    let within = |key: &'static str, v: Option<f64>, ok: fn(f64) -> bool, range: &str| match v {
        Some(v) if !ok(v) => Err(refused(key, format!("{key} must be {range}, not {v}"))),
        v => Ok(v),
    };
    // Temperature at most 2, as OpenAI's API has it (Anthropic's has 1): above, a draw is all but even over the
    // tokens it weighs, and an infinite one (1e999) drew each of them as likely as the next.
    let temperature = within("temperature", number("temperature")?, |t| (0.0..=2.0).contains(&t), "at least 0 and at most 2")?.unwrap_or(sampling.temperature);
    let top_p = within("top_p", number("top_p")?, |p| p > 0.0 && p <= 1.0, "above 0 and at most 1")?.unwrap_or(sampling.top_p);
    let min_p = within("min_p", number("min_p")?, |p| (0.0..=1.0).contains(&p), "at least 0 and at most 1")?.unwrap_or(sampling.min_p);
    // A top_k past the vocabulary is the whole vocabulary, which draws what no top_k draws: taken as that, as
    // llama.cpp's sampler cuts it to the tokens it has, and not refused (a client may send any count).
    let top_k = number("top_k")?.map_or(sampling.top_k, |k| (k >= 1.0).then_some(k.min(vocab as f64) as usize));
    // KEYHOLE_SAMPLING=model: the model's own, whatever the request gave (`model_sampling`); what it asked for, where
    // that differs, is said in the log (`asked`).
    let wanted = Sampling { temperature, top_p, top_k, min_p };
    let asked = (model_sampling && wanted != sampling).then_some(wanted);
    // The reply's limit, by the first of its two names that is given. One past the context is taken, and the reply
    // ends at the context's end; the Messages API refuses it instead (`messages::fits`).
    let limit = match (number("max_completion_tokens")?, number("max_tokens")?) {
        (Some(l), _) => within("max_completion_tokens", Some(l), |l| l >= 1.0, "at least 1")?,
        (None, l) => within("max_tokens", l, |l| l >= 1.0, "at least 1")?,
    };
    let seed = number("seed")?.map_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64, |s| s as u64);
    let calls = Calls::of(body, &tools)?;
    let stops = Stops::of(body).map_err(|(key, why)| refused(key, why))?;
    Ok(Request {
        prompt,
        pictures: vec![],
        marks: vec![],
        tools,
        sampler: if model_sampling { sampling } else { wanted }.sampler(seed),
        limit: limit.map_or(usize::MAX, |l| (l as usize).min(usize::MAX - 1)), // a limit given, however large, is not "none given"
        stream: body.get("stream") == Some(&Json::Bool(true)),
        count: body.get("stream_options").and_then(|o| o.get("include_usage")) == Some(&Json::Bool(true)),
        calls,
        stops,
        restart,
        chat,
        edge,
        at: cut.at,
        made,
        unseen: cut.unseen,
        asked,
    })
}

/// Runs `tokens` through the model in pieces of up to `batch_max` (qwen4/batch.rs, `pieces`), and gives how many ran with the logits after the last, calling `moment` after each call with
/// the tokens run so far, and in the midst of a call that takes long with those it is reckoned to have done (its second argument says
/// whether they are run). The one place a prompt goes through the model. The pieces go one call each (two where
/// they go in pairs, `Model::call_pieces`), cut as its `batch` cuts them, so the engine computes the same. At each place of `stays` (not
/// 0, and fewer than the tokens) a piece ends after so many of them and the engine keeps that place
/// (`Model::pin`): where the system text and the tools end, from which a new conversation is read, and the edge of
/// what the server has shed, where its next shed will leave the context. Where `moment` says to stop (the client
/// has gone), no piece runs after that one, and one in its midst ends as if it had not begun: the count is of the tokens run, and the logits are none, unless the
/// last piece was the tokens' last; a place of `stays` that the pieces run reached is kept all the same.
pub(super) fn feed(m: &mut dyn Model, tokens: &[u32], stays: [(usize, Stay); 4], moment: &mut dyn FnMut(usize, bool) -> bool) -> io::Result<(usize, Vec<f32>)> {
    assert!(!tokens.is_empty(), "at least the prompt's last token is run");
    let (per, most, pairs) = m.call_pieces(); // two pieces a call where they go in pairs (KEYHOLE_PAIRS)
    let mut cuts: Vec<(usize, Option<Stay>)> = stays.into_iter().filter(|&(at, _)| 0 < at && at < tokens.len()).map(|(at, stay)| (at, Some(stay))).collect();
    cuts.sort_by_key(|&(at, _)| at);
    cuts.push((tokens.len(), None));
    // The calls: the tokens between two cuts in pieces as `batch` cuts them (`pieces`), `per` pieces a
    // call, so that a call's two go as a pair and `batch` keeps them as they are. The engine reads the next call's n-gram rows while it runs one
    // (`Model::batch_next`).
    let (mut calls, mut from) = (vec![], 0);
    for &(to, _) in &cuts {
        let mut at = from;
        for two in pieces(&tokens[from..to], most, pairs).chunks(per) {
            let length: usize = two.iter().map(|piece| piece.len()).sum();
            calls.push(&tokens[at..at + length]);
            at += length;
        }
        from = to;
    }
    let (mut logits, mut done, mut next) = (vec![], 0, 0);
    for (to, stay) in cuts {
        let mut on = true;
        while done < to {
            let (piece, after) = (calls[next], calls.get(next + 1));
            if let Some(after) = after {
                m.batch_next(after);
            }
            // The last call's logits are the prompt's.
            match m.batch_while(piece, after.is_none(), &mut |share| moment(done + (share * piece.len() as f64) as usize, false))? {
                Some(rows) => logits = rows,
                None => return Ok((done, vec![])),
            }
            (done, next) = (done + piece.len(), next + 1);
            on = moment(done, true);
            if !on {
                break;
            }
        }
        if done == to {
            if let Some(stay) = stay {
                m.pin(stay);
            }
        }
        if !on && done < tokens.len() {
            return Ok((done, vec![]));
        }
    }
    Ok((done, logits))
}

/// Where the system turn of a Qwen prompt ends, the system text and the tools that every conversation of a
/// client starts with: the place of the next turn's `<|im_start|>`, a token the template writes and no text
/// of a message becomes (qwen.rs). 0 if the prompt has no system turn.
pub(super) fn system_end(prompt: &[u32], vocab: &[String], im_start: u32) -> usize {
    match prompt.iter().skip(1).position(|&t| t == im_start) {
        Some(next) if prompt[0] == im_start && gguf::bytes(vocab, &prompt[1..(next + 1).min(8)]).starts_with(b"system\n") => next + 1,
        _ => 0,
    }
}

/// Where the person's last message begins in a Qwen prompt: the place of its turn's `<|im_start|>`, a turn of tools' results
/// that goes under the same name (`<tool_response>` first) passed over. None where the prompt has no such turn.
pub(super) fn asked_at(prompt: &[u32], vocab: &[String], im_start: u32) -> Option<usize> {
    let says = |i: usize| gguf::bytes(vocab, &prompt[i + 1..(i + 9).min(prompt.len())]);
    (0..prompt.len()).rev().filter(|&i| prompt[i] == im_start).find(|&i| {
        let first = says(i);
        first.starts_with(b"user\n") && !first.starts_with(b"user\n<tool_response>")
    })
}

/// How many tokens a reply may think before the server closes its thinking: half of the reply's room (`limit`,
/// or the context `left` where that is less), so that the other half is left to act. The models' makers set no cap of
/// their own (Qwen4-35B-A3B's card: up to 262,144 tokens of reasoning), so the effort's word is only the template's
/// instruction (`qwen::effort_in`). `set`: KEYHOLE_THINK, a cap in its place (0: none).
pub(super) fn think_cap(limit: usize, left: usize, set: Option<usize>) -> usize {
    match set {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => limit.min(left) / 2,
    }
}

/// The tokens with which the server closes a reply's thinking (`close`: `Format::close_thinking`) if `reader` is in it after the
/// reply's first `written` tokens, the last of them `last`, and they reach the cap `think`; else none. The close's
/// first newline is left out after a token that ends in one.
pub(super) fn closing(tok: &Tokenizer, vocab: &[String], reader: &dyn Reader, written: usize, think: usize, last: u32, close: &str) -> Vec<u32> {
    // A reply begins in its reasoning: while it is in it, every token written so far is of it.
    if written >= think && reader.thinking() {
        let newline = gguf::bytes(vocab, &[last]).ends_with(b"\n");
        tok.encode(close.strip_prefix('\n').filter(|_| newline).unwrap_or(close))
    } else {
        vec![]
    }
}

/// The tokens with which the server ends a call that the reply's limit is about to cut, if `reader` is where one can be
/// ended (`Reader::cut`) after the reply's first `written` tokens and this is the place for it: with them the
/// reply is `room` tokens at most, the one that ends the turn counted, and a token later they might no longer fit
/// (the end may then be a token longer). Else none.
pub(super) fn ending(tok: &Tokenizer, reader: &dyn Reader, written: usize, room: usize) -> Vec<u32> {
    // A token is a byte at least: while the end's bytes leave room, so do its tokens, and nothing is encoded.
    let Some(end) = reader.cut().filter(|end| written + end.len() + 2 > room) else { return vec![] };
    let end = tok.encode(&end);
    if written + end.len() <= room && written + end.len() + 2 > room { end } else { vec![] }
}
