//! Rendering a conversation into the tokens of a prompt, as NemoChonk-Nano's chat template renders it.

use super::*;
use crate::json::Json;
use crate::prompt::{declare, Prompt};
use crate::server::conversation::{Message, Role, Tool};
use crate::tokenizer::Tokenizer;

/// The template's reasoning effort for an API's word: low, high and max are the template's own, and high is its default.
/// It has no word that turns thinking off, so none is low.
pub fn effort(word: Option<&str>) -> Result<&'static str, String> {
    match word {
        Some("none" | "off" | "minimal" | "low") => Ok("low"),
        None | Some("medium" | "high") => Ok("high"),
        Some("xhigh" | "max") => Ok("max"),
        Some(w) => Err(format!("the reasoning effort is none, minimal, low, medium, high, xhigh or max, not {w}")),
    }
}

/// The JSON schema an answer is to match, as the template takes it out of a request's `response_format` (or Anthropic's
/// `output_config.format`, which holds the schema without a level between): the model is told it in its settings. None for
/// an answer in text.
pub fn schema(format: &Json) -> Option<Json> {
    let kind = |t: &str| Json::Object(vec![("type".into(), t.into())]);
    let given = format.get("json_schema").unwrap_or(format).get("schema").filter(|s| **s != Json::Null).cloned();
    match format.get("type").and_then(Json::str)? {
        "json_schema" => given,
        "json_object" => given.or_else(|| Some(Json::Object(vec![("anyOf".into(), Json::Array(vec![kind("object"), kind("array")]))]))),
        _ => None,
    }
}

/// A call's arguments as the template writes them: JSON written again with its spaces, `{}` for what is empty or false, and
/// text that is no JSON (a call that a limit cut) as it stands.
fn arguments(text: &str) -> String {
    match Json::parse(text) {
        Ok(value) if value.truthy() => value.str().map_or_else(|| value.spaced(), str::to_string),
        Err(_) if !text.is_empty() => text.into(),
        _ => "{}".into(),
    }
}

/// The conversation as the template renders it, up to where the model starts writing. `effort` is one of the template's
/// words, `schema` what an answer in JSON is to match. A run of tools' results is rendered in the order it is given: the
/// template puts it in the order of the calls it answers, which the server does as it reads a request.
///
/// `own` may give, for an assistant's message and the tokens before it, the tokens the model wrote for that turn: they
/// stand in for the template's rendering of the message. The template writes messages of one role that follow each other as
/// one turn, so only a message that is a turn by itself can be the model's own. Nor can one in which the model wrote a picture's
/// mark, which nothing forbids it: no picture stands there, and a prompt whose marks are not its pictures' is refused
/// (`server/pictures.rs`), so that every further request of that conversation would be.
pub fn render(tok: &Tokenizer, messages: &[Message], tools: &[Tool], effort: &str, schema: Option<&Json>, own: &mut dyn FnMut(&[u32], &Message) -> Option<Vec<u32>>) -> Result<Vec<u32>, String> {
    tok.render_begins(); // a conversation's texts are most often those of the render before (`encode_text_kept`)
    let mut p = Prompt::new(tok);
    p.mark(BEGIN);
    let role = |m: &Message| if m.role == Role::Developer { Role::System } else { m.role };
    let mut asked = false;
    let mut turns = messages.chunk_by(|a, b| role(a) == role(b)).peekable();
    while let Some(turn) = turns.next() {
        match role(&turn[0]) {
            Role::System | Role::Developer => {
                for m in turn {
                    p.mark(SYSTEM);
                    p.text(&m.content);
                    p.mark(END_SYSTEM);
                }
            }
            Role::User => {
                if !asked {
                    asked = true;
                    if !tools.is_empty() {
                        p.mark(TOOLS);
                        for (i, t) in tools.iter().enumerate() {
                            p.text(if i == 0 { "[" } else { ", " });
                            p.text(&declare(t));
                        }
                        p.text("]");
                        p.mark(END_TOOLS);
                    }
                    p.mark(SETTINGS);
                    let schema = schema.map(|s| ("json_schema".to_string(), s.clone()));
                    p.text(&Json::Object(schema.into_iter().chain([("reasoning_effort".to_string(), effort.into())]).collect()).spaced());
                    p.mark(END_SETTINGS);
                }
                p.mark(INST);
                let (front, mut said) = (in_front(turn), false);
                front.into_iter().for_each(|grid| p.marks(PICTURE.tokens(grid)));
                for m in turn {
                    if front.is_some() { say(&mut p, &m.content, &mut said) } else { show(&mut p, m, &mut said) }
                }
                p.mark(END_INST);
            }
            Role::Assistant => {
                let written = match turn {
                    // A mark ended what stands before, so no text waits to be tokenized.
                    [m] => own(&p.ids, m).filter(|turn| !turn.iter().any(|t| [IMG, IMG_BREAK, IMG_END].contains(t))),
                    _ => None,
                };
                match written {
                    Some(tokens) => p.ids.extend(tokens),
                    None => assistant(&mut p, turn),
                }
                if turns.peek().is_some() {
                    p.mark(END);
                }
            }
            Role::Tool => {
                for m in turn {
                    p.mark(RESULT);
                    show(&mut p, m, &mut false);
                    p.mark(END_RESULT);
                }
            }
        }
    }
    p.done()
}

/// A message's text in a turn, behind a blank line where the turn has `said` something since its last mark. An empty text is
/// nothing.
fn say(p: &mut Prompt, text: &str, said: &mut bool) {
    if !text.is_empty() {
        p.text(if *said { "\n\n" } else { "" });
        p.text(text);
        *said = true;
    }
}

/// A message's text and its pictures, each where it stands. No blank line stands on either side of a picture.
fn show(p: &mut Prompt, m: &Message, said: &mut bool) {
    let mut from = 0;
    for &(at, grid) in &m.pictures {
        say(p, &m.content[from..at], said);
        p.marks(PICTURE.tokens(grid));
        (from, *said) = (at, false);
    }
    say(p, &m.content[from..], said);
}

/// The grid of the picture that stands in front of all text of a user's turn, and not in its own place: the turn's only one, where
/// it is the last thing in the turn and there is text before it.
fn in_front(turn: &[Message]) -> Option<[usize; 2]> {
    let mut pictures = turn.iter().flat_map(|m| m.pictures.iter().map(move |picture| (m, picture)));
    let (Some((of, &(at, grid))), None) = (pictures.next(), pictures.next()) else { return None };
    let last = turn.iter().rfind(|m| !m.content.is_empty() || !m.pictures.is_empty());
    let text = turn.iter().any(|m| !m.content.is_empty());
    (last.is_some_and(|last| std::ptr::eq(last, of)) && at == of.content.len() && text).then_some(grid)
}

/// An assistant's turn: each message's thinking and text, then the calls of all of them. In a turn without thinking the
/// spaces at the end of its last text are left out.
fn assistant(p: &mut Prompt, turn: &[Message]) {
    let thinks = turn.iter().any(|m| !m.reasoning.is_empty());
    let last = turn.iter().rposition(|m| !m.content.is_empty()).filter(|_| !thinks);
    let mut said = false;
    for (i, m) in turn.iter().enumerate() {
        if !m.reasoning.is_empty() {
            p.mark(THINK);
            p.text(&m.reasoning);
            p.mark(END_THINK);
            said = false;
        }
        if Some(i) == last {
            // The template writes the blank line before a text of spaces alone too.
            p.text(if said { "\n\n" } else { "" });
            p.text(m.content.trim_end_matches(' '));
        } else {
            say(p, &m.content, &mut said);
        }
    }
    for call in turn.iter().flat_map(|m| &m.calls) {
        p.mark(CALL);
        p.text(&call.name);
        p.mark(ARGS);
        p.text(&arguments(&call.arguments));
    }
}
