//! Stale parts of a conversation's history leave (`serve --shed`; the documentation of `server.rs`).

use super::pictures::until;
use super::request::Own;
use super::Server;
use super::conversation::{Message, Role, Tool};
use crate::json::{object, Json};

/// When stale parts of a conversation's history leave (`serve --shed MARK [--shed-whole K] [--shed-whole-tokens T]`;
/// the module's documentation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shed {
    pub mark: usize,   // a prompt that would hold this many tokens or more is shed
    pub whole: usize,  // the conversation's newest steps that stay as they are, at most
    pub tokens: usize, // and of those only as many as leave this many tokens or fewer out of their short form (`keep`); 0: no such bound
}

/// The steps left whole at most unless `--shed-whole` says otherwise. By two real sessions' counts (results/clients.md):
/// a step was 1,150 to 1,400 tokens on average, so four are a tenth of a mark of 48,000, and the model has
/// before it, word for word, what it did last and what came back. Every shed reads the steps left whole
/// again: under a small mark, where sheds come often, two cost half as much (the launch scripts' choice
/// below a context of 131,072).
pub const WHOLE: usize = 4;

/// What the steps left whole may leave out of their short form, at most, unless `--shed-whole-tokens` says otherwise
/// (their reasoning, long arguments and long results), the newest one whole however long: about four steps of the size
/// those two sessions averaged. In a session of 149 requests in the app a step left 1,113 tokens out on average, one
/// held 12,791 (8,201 of reasoning and a result of 4,426), four steps left whole held up to 27,640 tokens, and its nine
/// sheds read 146,503 again, 78% of all it read, 76% of that the steps they left whole; by the log's arithmetic
/// (`lab/session_log.py LOG --rules`) this bound reads 78,023 again on its steps (results/clients.md).
pub const WHOLE_TOKENS: usize = 4096;

/// A string among a call's arguments of more than this many characters is one line in a step's short form
/// (`argument_line`). A path, a mode, a pattern, a command of a line or two are shorter; a file's text, the
/// two texts of a long edit and a script written into a command are longer. In two real sessions the calls
/// of more than 200 tokens (about this many characters of arguments, and the call's own tags) were 93 and
/// 86% of all the calls' tokens, in 37 of 87 and 41 of 110 calls; the line is 55 to 60 tokens, so a lower
/// mark would save little more, and what a shorter argument says (which file, which command) is what a
/// later step needs of an earlier one.
const LONG_ARGUMENT: usize = 400;

/// A result of more than this many characters keeps `ENDS` characters of its first lines and of its last
/// around one line (`result_line`). In the same sessions the results of more than 300 tokens (about this
/// many characters, and the turn's tags) were 60 and 89% of all the results' tokens; what is kept is where
/// a command's output says what ran and how it ended.
const LONG_RESULT: usize = 800;
const ENDS: usize = 200;

/// What a long string of a call becomes in a step's short form: one character, which no command, file or edit is.
/// The note that says what it stands for is in the call's result (`placed_line`), not in the call. With the note in
/// the call (`argument_line`, as it was until 2026-12-04), the model wrote that note as the whole command of new calls
/// of its own, its count made up: 5 of 23 calls of a real session, and Bash failed on each (results/clients.md, "The
/// server's note in a new call"). A call that holds this character as a line, or a note, all the same is held back
/// (`noted`).
pub(super) const PLACE: &str = "…";

/// The line in place of a long string of a call, in a step's short form, with `KEYHOLE_SHED_NOTE=0` (for comparing:
/// the short form as it was until 2026-12-04). No system text tells the model of these lines, so each says of itself
/// that it is the server's, that the call ran with the text, and where the text is now: the model must not take it
/// for a file's content, nor write it into one. And that it is the conversation's copy that was shortened,
/// afterwards: in a first run the model read the result's line as the tool's own cut and wondered whether the same
/// call would be cut again. And that the model had the full text at the time, so what it said then stands: through
/// the chat window the model, asked for a fact it had read and answered before the shed, took its own answer back
/// ("wasn't based on any text I actually saw").
pub(super) fn argument_line(characters: usize) -> String {
    format!("[{characters} characters of this argument are no longer shown. The call ran with the full text, and what you did and said then stands; the server has since shortened this earlier step in the conversation, to make room. This line is the server's note and was never in a file: read the file to see what it holds.]")
}

/// The line at the head of a short step's result that says what `PLACE` stands for in the call it answers: each long
/// string's parameter and its characters. It says, as `argument_line` said, whose note it is, that the call ran with
/// the text and that what the model did then stands; and that a new call is written in full.
pub(super) fn placed_line(gone: &[(String, usize)]) -> String {
    let what: Vec<String> = gone.iter().map(|(name, characters)| format!("the {characters} characters of `{name}`")).collect();
    let what = match what.len() {
        1 => what[0].clone(),
        n => format!("{} and {}", what[..n - 1].join(", "), what[n - 1]),
    };
    format!("[The server's note: in the call above, {PLACE} stands for {what}, which the server has since taken out of this earlier step to make room. The call ran with the full text, and what you did and said then stands. A new call is always written with its text in full.]")
}

/// The server's answer to a turn whose call it held back (`noted`), after which the model writes on in a new turn
/// (`Server::generate`). It names neither the note nor `PLACE`, so as to give the model nothing more to copy.
pub(super) const HELD: &str = "Not run: the server held this call back. In place of its own text it held the mark that the server puts into earlier steps of the conversation where it took a long text out to make room, and that mark is never a call's text. Write the call again with its whole text.";

/// The line a reply ends with when a call was held back and the model was not asked again (`Server::generate`).
pub(super) const HELD_LINE: &str = "\n\n[The server held back a call that, in place of its own text, held the mark the server puts where it took a long text out of an earlier step: nothing of it was run.]";

/// Whether a call the model wrote holds what a short step shows in place of a text: `PLACE` as a whole line of a
/// string (the whole string, or a line of a script or a file), or the server's note (`argument_line` with a count of
/// characters, as the model copied it; `result_line`; `placed_line`), in any string of its arguments, or in their text
/// if it is no JSON (a call the limit cut). Such a call would run the server's mark, not the model's text: it is held
/// back (`Server::generate`). A text that only speaks of the notes (a document about this server, its tests) gives
/// them no count of characters, and passes; so does `…` among other words.
pub(super) fn noted(arguments: &str) -> bool {
    mark(arguments).is_some()
}

/// What `noted` finds, in the log's words: which of the server's marks the call holds, or None.
pub(super) fn mark(arguments: &str) -> Option<&'static str> {
    fn note(s: &str) -> Option<&'static str> {
        let digit = |c: char| c.is_ascii_digit();
        let counted = |phrase: &str| s.match_indices(phrase).any(|(at, _)| s[..at].ends_with(digit));
        let placed = s.match_indices("[The server's note: in the call above, … stands for the ").any(|(at, p)| s[at + p.len()..].starts_with(digit));
        if s.lines().any(|line| line.trim() == PLACE) {
            Some("… as a line")
        } else if counted(" characters of this argument are no longer shown") {
            Some("the note a short call showed until 2026-12-04")
        } else if counted(" characters of this result are no longer shown") {
            Some("the note of a short result")
        } else {
            placed.then_some("the note that heads a short call's result")
        }
    }
    fn any(v: &Json) -> Option<&'static str> {
        match v {
            Json::String(s) => note(s),
            Json::Array(items) => items.iter().find_map(any),
            Json::Object(members) => members.iter().find_map(|(_, v)| any(v)),
            _ => None,
        }
    }
    Json::parse(arguments).map_or_else(|_| note(arguments), |v| any(&v))
}

/// The line between the first and the last lines of a long result, in a step's short form.
pub(super) fn result_line(characters: usize) -> String {
    format!("[... {characters} characters of this result are no longer shown. The tool returned them in full and you read them then, so what you said and did after it stands; the server has since shortened this earlier step in the conversation, to make room. This line is the server's note, not the tool's output: the same call again returns all of it. ...]")
}

/// The line in place of a picture in a result, in a step's short form.
pub(super) const PICTURE_GONE: &str = "[a picture was here, and you saw it then. The server has since taken it out of this earlier step in the conversation, to make room: read the file again to see it.]";

/// The strings of a call's arguments that are longer than `LONG_ARGUMENT`, each as `PLACE` (or, with `old`, as its
/// line), in an object's members and a list's items too (a list of edits, each with its texts); `name` is the member
/// the value is of (an item's, its list's), and each string taken goes into `gone` with its characters.
fn short_value(v: &mut Json, name: &str, old: bool, gone: &mut Vec<(String, usize)>) {
    match v {
        Json::String(s) if s.len() > LONG_ARGUMENT => {
            let characters = s.chars().count();
            if characters > LONG_ARGUMENT {
                *s = if old { argument_line(characters) } else { PLACE.to_string() };
                gone.push((name.to_string(), characters));
            }
        }
        Json::Array(items) => items.iter_mut().for_each(|v| short_value(v, name, old, gone)),
        Json::Object(members) => members.iter_mut().for_each(|(key, v)| short_value(v, key, old, gone)),
        _ => {}
    }
}

/// A result in a step's short form: one of more than `LONG_RESULT` characters keeps the lines that end
/// within its first `ENDS` characters and those that begin within its last (of a line longer than that, so
/// much of it), around the line that says how many characters are no longer shown.
pub(super) fn short_result(text: &str) -> String {
    let characters = text.chars().count();
    if characters <= LONG_RESULT {
        return text.to_string();
    }
    let byte = |n: usize| text.char_indices().nth(n).map_or(text.len(), |(i, _)| i);
    let (first, last) = (&text[..byte(ENDS)], &text[byte(characters - ENDS)..]);
    let first = first.rfind('\n').map_or(first, |end| &first[..end]);
    let last = last.trim_end().find('\n').map_or(last, |end| &last[end + 1..]); // the newline a result ends with begins no line
    let gone = characters - first.chars().count() - last.chars().count();
    format!("{first}\n{}\n{last}", result_line(gone))
}

/// How far the conversation the server holds is shed, remembered from one request to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Edge {
    pub(super) steps: usize, // its first steps that are rendered short; 0: none
    pub(super) print: u64,   // what the conversation is up to the end of the last of them (`Cut::print`)
    pub(super) floor: usize, // the prompt's tokens when it was last shed: the next shed waits for a quarter of the mark more
    pub(super) whole: usize, // the steps that shed left whole: a conversation with fewer after the edge is another one (`rendered`)
}

/// What a shed did, for the reply (`keyhole_shed`) and the log: the steps it put into the short form, and
/// the prompt's tokens without it and with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Made {
    pub(super) steps: usize,
    pub(super) from: usize,
    pub(super) to: usize,
}

impl Made {
    /// The reply's `keyhole_shed`.
    pub(super) fn json(&self) -> Json {
        object([("steps", self.steps.into()), ("from", self.from.into()), ("to", self.to.into())])
    }
}

/// A prompt as `render` gives it for a number of steps in the short form.
pub type Rendered = (Vec<u32>, Vec<Tool>, Cut);

/// A request's prompt under `rule`, for a server that remembers `edge`: rendered with as many steps short as
/// the edge says if the request starts as that conversation does and has as many steps after the edge as its
/// shed left whole, or more; whole if not (a client that took back steps after the edge would otherwise have its
/// newest steps, and results the model has not answered yet, in the short form); and if it then holds the
/// mark's tokens or more and a quarter of the mark more than the last shed left, rendered again with all but its
/// newest steps short (as many as `keep` leaves whole, if fewer than those after the edge), provided that frees
/// an eighth of the mark or more. Returns the prompt,
/// the edge to remember once the request is served, and what was shed now, if anything. It changes nothing:
/// a count asks it what a request would be, any number of times. Without a rule the prompt is `render(0)`.
pub(super) fn rendered(rule: Option<Shed>, mut edge: Edge, render: &mut dyn FnMut(usize) -> Result<Rendered, String>) -> Result<(Rendered, Edge, Option<Made>), String> {
    let Some(rule) = rule else { return Ok((render(0)?, Edge::default(), None)) };
    let (mut prompt, mut tools, mut cut) = render(edge.steps)?;
    if edge.steps > 0 && (cut.steps < edge.steps + edge.whole || cut.print != edge.print) {
        edge = Edge::default(); // another conversation, or this one taken back to fewer steps after the edge than its shed left whole
        (prompt, tools, cut) = render(0)?;
    }
    let mut made = None;
    if prompt.len() >= rule.mark.max(edge.floor + rule.mark / 4) && cut.steps > edge.steps + 1 {
        let (from, after) = (prompt.len(), cut.steps - edge.steps);
        let (whole, short) = keep(rule, cut.steps, after, from, render)?;
        if whole < after {
            let short = match short {
                Some(short) => short,
                None => render(cut.steps - whole)?,
            };
            // Not for little. A shed reads again the steps left whole and what lies between them and its old edge
            // (the whole prompt, the first time): one that would free less than an eighth of the mark is not taken,
            // and the next request asks again with a step more behind it. Through the chat window a first shed
            // took a prompt of 2,564 tokens to 2,550 and read 1,526 again for it (results/clients.md).
            if from.saturating_sub(short.0.len()) >= rule.mark / 8 {
                made = Some(Made { steps: cut.steps - whole - edge.steps, from, to: short.0.len() });
                edge = Edge { steps: cut.steps - whole, print: short.2.print, floor: short.0.len(), whole };
                (prompt, tools, cut) = short;
            }
        }
    }
    Ok(((prompt, tools, cut), edge, made))
}

/// How many of a conversation's newest steps a shed leaves whole: `rule.whole` at most, and of those only as many
/// as leave `rule.tokens` or fewer out of their short form (their reasoning, long arguments and long results: what
/// a shed reads again for keeping them whole, beyond their short form), the newest one however long; with no such
/// bound, `rule.whole` (or `after`, if fewer). `steps`: the conversation's; `after`: those after the edge, none of
/// which is short in the prompt as the request renders now (`prompt` tokens). What is left out is measured by
/// rendering: the prompt with all but the newest K steps short, less the prompt with every step short (a step's
/// short form is made of that step alone, so the two differ in those K steps only). Also returns the prompt
/// rendered for the number kept, if it was rendered to measure it.
fn keep(rule: Shed, steps: usize, after: usize, prompt: usize, render: &mut dyn FnMut(usize) -> Result<Rendered, String>) -> Result<(usize, Option<Rendered>), String> {
    let mut whole = rule.whole.min(after);
    if rule.tokens == 0 || whole == 1 {
        return Ok((whole, None));
    }
    let all = render(steps)?.0.len(); // every step short
    loop {
        let shown = if whole == after { None } else { Some(render(steps - whole)?) };
        if whole == 1 || shown.as_ref().map_or(prompt, |s| s.0.len()).saturating_sub(all) <= rule.tokens {
            return Ok((whole, shown));
        }
        whole -= 1;
    }
}

/// `own` for a prompt whose first `short` steps are in the short form: those are the template's rendering
/// of what is left of them, never the model's own tokens, and the place of the first step after them goes
/// into `at`. `qwen::render` asks once for every message of the assistant's, in order.
pub(super) fn after<'a>(own: Own<'a>, short: usize, at: &'a mut usize) -> impl FnMut(&[u32], &Message) -> Option<Vec<u32>> + 'a {
    let mut step = 0;
    move |before, m| {
        step += 1;
        if short > 0 && step == short + 1 {
            *at = before.len();
        }
        if step <= short { None } else { own(before, m) }
    }
}

/// What `prompt` says of the conversation it rendered with its first steps in the short form.
#[derive(Debug, Default)]
pub struct Cut {
    pub(super) steps: usize,       // the conversation's steps: its assistant's messages
    pub(super) print: u64,         // the conversation up to the end of the last short step, as rendered: what a later request must start as (`Edge`)
    pub(super) unseen: Vec<usize>, // the request's pictures that the short form no longer shows, by their place among those the model sees
    pub(super) at: usize,          // the prompt's tokens before the first step left whole (Qwen; 0 if no step is short or none is whole)
}

/// Puts the first `short` steps of a conversation into their short form (the module's documentation). A step
/// is an assistant's message and the tools' results that follow it; what the person said between them stays
/// as it is. The short form of a step is made of that step alone. A call whose arguments are not a JSON
/// object (one the reply's limit cut, as a client may send it back) keeps its name: the template renders
/// nothing else of it. A call's long strings become `PLACE`, and the result that answers the call (the k-th
/// result after the message answers its k-th call) begins with the line that says so (`placed_line`); with
/// `KEYHOLE_SHED_NOTE=0` each is its line in the call, as before 2026-12-04.
pub(super) fn shorten(messages: &mut [Message], short: usize) -> Cut {
    shorten_as(messages, short, std::env::var("KEYHOLE_SHED_NOTE").is_ok_and(|v| v == "0"))
}

/// `shorten`, with `old`: each long string as its line in the call (`KEYHOLE_SHED_NOTE=0`).
pub(super) fn shorten_as(messages: &mut [Message], short: usize, old: bool) -> Cut {
    let (mut cut, mut pictures, mut known) = (Cut::default(), 0, true); // known: still within what `print` is of
    let mut print = 0xcbf2_9ce4_8422_2325u64; // FNV-1a, each piece followed by a byte no text holds
    let mut add = |piece: &[u8]| print = piece.iter().chain(&[0xff]).fold(print, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    let mut placed: std::collections::VecDeque<Vec<(String, usize)>> = Default::default(); // of the last short message's calls, for their results
    for m in messages {
        cut.steps += (m.role == Role::Assistant) as usize;
        let (stale, seen) = (0 < cut.steps && cut.steps <= short, m.pictures.len());
        match m.role {
            Role::Assistant if stale => {
                m.reasoning.clear();
                placed.clear();
                for call in &mut m.calls {
                    let mut gone = vec![];
                    call.arguments = match Json::parse(&call.arguments) {
                        Ok(mut arguments @ Json::Object(_)) => {
                            short_value(&mut arguments, "", old, &mut gone);
                            arguments.to_string()
                        }
                        _ => "{}".into(),
                    };
                    placed.push_back(gone);
                }
            }
            Role::Tool if stale => {
                if !m.pictures.is_empty() {
                    let (mut text, mut from) = (String::new(), 0);
                    for (k, &(at, _)) in m.pictures.iter().enumerate() {
                        cut.unseen.push(pictures + k);
                        text += &m.content[from..at];
                        text += if text.is_empty() || text.ends_with('\n') { "" } else { "\n" };
                        text += PICTURE_GONE;
                        text += "\n";
                        from = at;
                    }
                    m.content = text + &m.content[from..];
                    m.pictures.clear();
                }
                m.content = short_result(&m.content);
                if let Some(gone) = placed.pop_front().filter(|gone| !old && !gone.is_empty()) {
                    m.content = format!("{}\n{}", placed_line(&gone), m.content);
                }
            }
            _ => placed.clear(),
        }
        pictures += seen;
        // The print is of everything up to the last short step's end: its results, not what the person says after them.
        known = known && (cut.steps < short || (cut.steps == short && matches!(m.role, Role::Assistant | Role::Tool)));
        if known {
            add(&[m.role as u8]);
            add(m.content.as_bytes());
            for call in &m.calls {
                add(call.name.as_bytes());
                add(call.arguments.as_bytes());
            }
            for &(at, [nx, ny]) in &m.pictures {
                add(format!("{at} {nx} {ny}").as_bytes());
            }
        }
    }
    cut.print = print;
    cut
}

impl Server {
    /// From now on stale parts of a conversation's history leave (`serve --shed MARK [--shed-whole K]
    /// [--shed-whole-tokens T]`; the module's documentation): when a prompt would hold `mark` tokens or more, all
    /// but its newest steps are rendered short, `whole` of them whole at most and only as many as leave `tokens` or
    /// fewer out of their short form (0: no such bound). At least one step stays whole: the newest results are
    /// read as they came.
    pub fn sheds(&mut self, mark: usize, whole: usize, tokens: usize) {
        self.shed = Some(Shed { mark, whole: whole.max(1), tokens });
    }

    /// How many of the first tokens of `prompt` the context holds already: all but the last at most, whose
    /// logits the reply starts from; and none from a picture on (`marks`: the prompt's) that is not the one
    /// the context holds at its place (`until`).
    pub(super) fn kept(&self, prompt: &[u32], marks: &[(usize, u64)]) -> usize {
        until(self.held.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len() - 1), marks, &self.pictured)
    }
}
