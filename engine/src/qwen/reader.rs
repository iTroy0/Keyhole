//! The reader of a reply: token by token into reasoning, text and calls, as llama.cpp's server reads it.

use super::markup::{closes, follow, name_char, spelled, string_only, value, Closer, Draft, Markup, Opener, Shape, State, CLOSER_LINE, END_VALUE};
use crate::server::conversation::{Event, Tool};
use crate::json::Json;
use crate::tokenizer::Tokenizer;

/// The parameter by which a tool says that it takes a call the reply's limit cut short: where the limit would cut a
/// string value of such a call, the server ends the call instead (`Reader::cut`, server.rs) and sets this parameter
/// to the name of the one that was cut, for the tool to make the best of what came. A name no tool has by chance:
/// a tool that does not expect half a value must never be run with one.
pub const CUT: &str = "cut_by_limit";

/// Reads the model's reply token by token. After the prompt's `<think>\n` the model reasons until `</think>`,
/// then writes its answer, then any calls:
///   `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>`
/// and ends its turn with `<|im_end|>`. `<think>`, `</think>`, `<tool_call>` and `</tool_call>` are tokens of
/// their own; the tags inside a call are text. A call's arguments go out as a JSON object, a member each time
/// a parameter is complete, but for a value that is a string by its schema (a file's content, a command),
/// which goes out as it comes: `,"KEY":"` once its tag is read, its text as it arrives, and its closing
/// quote at its end, together the member that would have gone out whole. A call cut off before
/// `</function>` leaves its object unclosed, and one cut off inside a string leaves that string open: what
/// goes out is never a call whose arguments read as JSON with half a value.
///
/// The model drifts from that form at times, and the reader reads the drifts it can tell from the form (`Shape`):
/// a drifted shape gives a call only for a tool the request declares, and the template's own form is read as it
/// always was (a name no tool has goes out as written, for the client to answer). A block that gives no call goes
/// out as the text it was, `<tool_call>` and all, so that the person sees it and the model reads it in its next
/// turn: nothing the model writes is dropped but text inside a call that the format has no place for, which is
/// counted. The reader counts what it read and what it could not (`Markup`), for the server's log.
pub struct Reader {
    ids: [u32; 5], // <think> </think> <tool_call> </tool_call> <|im_end|>
    tools: Vec<Tool>,
    state: State,
    start: bool,      // at the start of the reasoning or the answer, whose leading whitespace is dropped
    pending: Vec<u8>, // bytes of a character whose last bytes are still to come
    held: String,     // text at the end of the reasoning or the answer not given out yet: white space, or what may begin a call
    call: String,     // what the open call has written that is not read yet
    function: Option<String>, // the open call's function, once its name is complete
    members: usize,   // parameters the open call has given out
    string: Option<bool>, // in a string value going out as it comes: whether the newline after its tag may still come
    inline: bool,     // that value began on its tag's line: it ends at `</parameter>`, and goes out whole
    key: String,      // the parameter of that value
    wrapped: bool,    // the open call is inside `<tool_call>`: more calls may follow it there
    block: bool,      // inside a `<tool_call>` whose `</tool_call>` has not come
    calls: usize,     // the calls that block has given out
    raw: String,      // that block's text as written, while it has given none
    gap: String,      // the newlines before its `<tool_call>`, which go out with that text
    from_thinking: bool, // that block's `<tool_call>` ended the reasoning
    skipping: bool,   // the text being skipped inside a call is the run counted last
    line: bool,       // the text given out last ended a line, or none has been given: a call may begin here
    fence: bool,      // inside a block of code (between lines that begin with ```), where no call begins
    head: String,     // the start of the line given out last, to tell a fence
    draft: Option<Box<Draft>>,
    direct: bool,     // a draft's own reader (`Draft`): a call without its wrapper is read as a call at once
    stringed: bool,   // the open call has given out a string value whole
    stray: bool,      // after that, a `</parameter>` no value ends: the call goes out without its closing brace (`skip`)
    parameter_opened: bool, // the open call was opened by `<parameter=NAME>` (`Shape::ParameterOpener`)
    parameter_end: bool,    // and a `</parameter>` has ended it in place of its `</function>`
    pub(super) markup: Markup,
}

impl Reader {
    /// A reader of the reply to `prompt`, which declared `tools`: it begins in the reasoning, or in the answer
    /// when the prompt has turned reasoning off (it ends with `</think>`).
    pub fn new(tok: &Tokenizer, tools: &[Tool], prompt: &[u32]) -> Reader {
        let ids = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"].map(|t| tok.special(t));
        let thinking = prompt.iter().rev().find(|&&t| t == ids[0] || t == ids[1]) != Some(&ids[1]);
        Reader::with(ids, tools, thinking)
    }

    pub(super) fn with(ids: [u32; 5], tools: &[Tool], thinking: bool) -> Reader {
        let tools = tools.iter().map(|t| Tool { name: t.name.clone(), description: String::new(), parameters: t.parameters.clone() }).collect();
        let state = if thinking { State::Reasoning } else { State::Content };
        Reader {
            ids, tools, state, start: true, pending: vec![], held: String::new(), call: String::new(), function: None, members: 0, string: None, inline: false,
            key: String::new(), wrapped: true, block: false, calls: 0, raw: String::new(), gap: String::new(), from_thinking: false, skipping: false,
            line: true, fence: false, head: String::new(), draft: None, direct: false, stringed: false, stray: false,
            parameter_opened: false, parameter_end: false, markup: Markup::default(),
        }
    }

    /// The declared tool that a call's `name` means: the tool of that name; else the one tool whose name it is but for
    /// its spelling (`spelled`), if exactly one is. None if none is, or several are.
    fn tool(&self, name: &str) -> Option<String> {
        if self.tools.iter().any(|t| t.name == name) {
            return Some(name.to_string());
        }
        let mut like = self.tools.iter().filter(|t| spelled(name, &t.name));
        match (like.next(), like.next()) {
            (Some(t), None) => Some(t.name.clone()),
            _ => None,
        }
    }

    /// The schema of the parameter `key` of the declared tool `function`, if it declares one.
    fn parameter(&self, function: &str, key: &str) -> Option<&Json> {
        self.tools.iter().find(|t| t.name == function)?.parameters.get("properties")?.get(key)
    }

    /// What the reply's call markup has come to so far (`Markup`).
    pub fn markup(&self) -> Markup {
        self.markup
    }

    /// Whether the reply is in its reasoning, at the end of a whole character: where the server may close it (server.rs).
    pub fn thinking(&self) -> bool {
        self.state == State::Reasoning && self.pending.is_empty()
    }

    /// Whether the answer is to begin here: the reasoning is over, and nothing is written after it.
    pub fn answers(&self) -> bool {
        self.state == State::Content && self.start && self.held.is_empty() && self.draft.is_none()
    }

    /// Whether the reply stands right behind a call that is whole, its `</tool_call>` written.
    pub fn called(&self) -> bool {
        self.answers() && !self.block && self.calls > 0
    }

    /// How the open call ends here, written as the template would have written the rest, if the reply is inside a
    /// string value of a call to a tool that takes a call cut short (it declares `CUT`), at the end of a whole
    /// character: the value's end (after the newline that follows its tag, if the value has not begun), `CUT` set
    /// to the value's parameter, the call's end and the turn's. The server writes it where the reply's limit would
    /// cut the call (server.rs). Text the reader holds back because it may be the start of the value's end stays in
    /// the value: the end written here follows it.
    pub fn cut(&self) -> Option<String> {
        let first = self.string?;
        let tool = self.tools.iter().find(|t| Some(&t.name) == self.function.as_ref())?;
        tool.parameters.get("properties")?.get(CUT)?;
        // The newline after the tag may still come only if nothing of the value has: text on the tag's line is a value
        // begun there, which is read whole once its end comes (`read_call`).
        let newline = first && self.call.is_empty();
        self.pending.is_empty().then(|| format!("{}{END_VALUE}<parameter={CUT}>\n{}{END_VALUE}</function>\n</tool_call><|im_end|>", if newline { "\n" } else { "" }, self.key))
    }

    /// What the reader holds back, given out as text, for a reply that its limit ends (server.rs), where no token
    /// comes to tell what it would have been: the end of the reasoning or the answer (white space, or what may have
    /// begun a call), a call written without its wrapper (`Draft`) as it was written, a block that has given no call
    /// yet as its text. A call that is open stays as it is, unclosed: what the limit cut is never a call a client
    /// runs.
    pub fn rest(&mut self) -> Vec<Event> {
        let mut out = vec![];
        self.abandon(&mut out);
        match self.state {
            State::Call if self.block && self.calls == 0 => self.end_block(false, &mut out),
            State::Call => {}
            State::Reasoning | State::Content => {
                let held = std::mem::take(&mut self.held);
                self.give(held, &mut out);
            }
        }
        out
    }

    /// The token `id`, whose text is `bytes`. Returns what it adds to the reply. The end of the turn is
    /// `<|im_end|>` or any other token the caller stops at: pushed, it gives out what is held back.
    pub fn push(&mut self, id: u32, bytes: &[u8], stop: bool) -> Vec<Event> {
        let [think, end_think, call, end_call, end_turn] = self.ids;
        let mut out = vec![];
        let structural = [think, end_think, call, end_call, end_turn].contains(&id) || stop;
        if !structural {
            self.pending.extend(bytes);
            let text = crate::server::conversation::whole(&mut self.pending, false);
            self.text(&text, &mut out);
            return out;
        }
        let rest = crate::server::conversation::whole(&mut self.pending, true);
        self.text(&rest, &mut out);
        if let Some(d) = &mut self.draft {
            // A call written without its wrapper: the turn's end makes it a call, if it is one.
            if id == end_call {
                d.events.extend(d.reader.push(end_call, b"", false)); // it ends a call that has no </function>
                if d.wrong(0) {
                    self.abandon(&mut out);
                }
                return out;
            }
            if id == end_turn || stop {
                d.events.extend(d.reader.push(end_turn, b"", true));
                if d.calls() {
                    let d = self.draft.take().unwrap();
                    self.markup.add(&d.reader.markup);
                    out.extend(d.events.into_iter().filter(|e| !matches!(e, Event::Content(t) if t.trim().is_empty())));
                    return out;
                }
            }
            if id != think {
                self.abandon(&mut out); // ... else it was the reasoning's own text, and </think> or <tool_call> are read as ever
            }
        }
        match (self.state, id) {
            (State::Reasoning, _) if id == end_think => {
                // llama.cpp leaves out the newline the template writes before </think>.
                let held = std::mem::take(&mut self.held);
                self.give(held.strip_suffix('\n').unwrap_or(&held).to_string(), &mut out);
                (self.state, self.start, self.line, self.fence) = (State::Content, true, true, false);
                self.head.clear();
            }
            (State::Reasoning | State::Content, _) if id == call => {
                self.end_block(false, &mut out); // a block whose call was read, and whose </tool_call> has not come
                self.before_block(&mut out);
                self.open_block();
            }
            (State::Call, _) if id == end_call || id == call || id == end_turn || stop => {
                self.read_call(true, &mut out);
                (self.call, self.string, self.inline) = (String::new(), None, false);
                (self.state, self.start, self.line) = (State::Content, true, true);
                self.head.clear();
                self.end_block(id == end_call, &mut out);
                if id == call {
                    self.before_block(&mut out);
                    self.open_block();
                } else if id == end_turn || stop {
                    let held = std::mem::take(&mut self.held);
                    self.give(held, &mut out);
                }
            }
            (State::Reasoning | State::Content, _) if id == end_turn || stop => {
                let held = std::mem::take(&mut self.held);
                self.give(held, &mut out);
                self.end_block(false, &mut out);
            }
            (State::Content, _) if id == end_call => self.end_block(true, &mut out), // after a call's </function>, or text after it
            _ => {} // <think> where the model already thinks or has done; </tool_call> or </think> out of place
        }
        out
    }

    /// What the reply holds back before a `<tool_call>` goes out, but for the newlines the template writes before a
    /// call, which go out only with the block's text if it gives no call (`gap`).
    fn before_block(&mut self, out: &mut Vec<Event>) {
        let held = std::mem::take(&mut self.held);
        let given = held.strip_suffix("\n\n").or(held.strip_suffix('\n')).unwrap_or(&held);
        self.gap = held[given.len()..].to_string();
        self.give(given.to_string(), out);
    }

    /// A `<tool_call>` begins a block.
    fn open_block(&mut self) {
        self.from_thinking = self.state == State::Reasoning;
        (self.state, self.wrapped, self.function, self.members, self.block, self.calls, self.skipping) = (State::Call, true, None, 0, true, 0, false);
        self.raw.clear();
    }

    /// The open block ends: by its `</tool_call>` (`closed`), or by the turn's end or another `<tool_call>`. One that
    /// gave no call goes out as the text it was, in the answer, and the reply is in its answer after it.
    fn end_block(&mut self, closed: bool, out: &mut Vec<Event>) {
        if self.block && self.calls == 0 {
            self.markup.unread += 1;
            let gap = if self.from_thinking { String::new() } else { std::mem::take(&mut self.gap) };
            self.held += &format!("{gap}<tool_call>{}{}", std::mem::take(&mut self.raw), if closed { "</tool_call>" } else { "" });
            (self.state, self.start) = (State::Content, false);
            let keep = self.held.trim_end().len();
            let given: String = self.held.drain(..keep).collect();
            self.give(given, out);
        } else if self.block && !closed {
            self.markup.count(Shape::NoWrapperEnd);
        }
        self.block = false;
    }

    /// A call to `name` begins.
    fn begin_call(&mut self, name: String, out: &mut Vec<Event>) {
        if self.calls == 0 && self.from_thinking {
            self.markup.count(Shape::InThinking);
        }
        self.calls += 1;
        (self.members, self.string, self.inline, self.skipping) = (0, None, false, false);
        (self.stringed, self.stray, self.parameter_opened, self.parameter_end) = (false, false, false, false);
        self.raw.clear();
        out.push(Event::Call(name.clone()));
        self.function = Some(name);
    }

    /// The draft was the text's own: it goes out as it was written.
    fn abandon(&mut self, out: &mut Vec<Event>) {
        let Some(d) = self.draft.take() else { return };
        self.held += &d.text;
        let keep = self.held.trim_end().len();
        let given: String = self.held.drain(..keep).collect();
        self.give(given, out);
    }

    /// Text that follows a call written without its wrapper, which its draft's reader takes a character at a time, so
    /// that the draft ends where it would however the text came in tokens. Once the draft is no call, it goes out as
    /// it was, and the rest is read as the reasoning's or the answer's.
    fn drafting(&mut self, text: &str, out: &mut Vec<Event>) {
        for (i, c) in text.char_indices() {
            let d = self.draft.as_mut().expect("a draft is open");
            let had = d.events.len();
            d.text.push(c);
            d.reader.text(c.encode_utf8(&mut [0; 4]), &mut d.events);
            if d.wrong(had) {
                self.abandon(out);
                return self.text(&text[i + c.len_utf8()..], out);
            }
        }
    }

    /// Text inside a call that the format has no place for is skipped: a run of it counts once, however it came in
    /// tokens. A `</parameter>` out of place is the format's own and loses nothing, but after a string value of the
    /// call it is the trace of a value that quoted a closer and ended there (`closes`), and the call is not to run
    /// (`stray`); but for the one that ends a call opened by `<parameter=NAME>` in place of its `</function>`.
    fn skip(&mut self, text: &str) {
        let text = text.trim();
        if self.stringed && text.contains("</parameter>") {
            match self.parameter_opened && !self.parameter_end && text == "</parameter>" {
                true => self.parameter_end = true,
                false => self.stray = true,
            }
        }
        if text.is_empty() || text == "</parameter>" {
            return;
        }
        if !self.skipping {
            self.markup.skipped += 1;
        }
        self.skipping = true;
    }

    /// Reasoning or answer, as the state says.
    fn give(&mut self, text: String, out: &mut Vec<Event>) {
        let reasoning = self.state == State::Reasoning;
        self.emit(text, reasoning, out);
    }

    /// Answer, whatever the state.
    fn answer(&mut self, text: String, out: &mut Vec<Event>) {
        self.emit(text, false, out);
    }

    fn emit(&mut self, text: String, reasoning: bool, out: &mut Vec<Event>) {
        if !text.is_empty() {
            for c in text.chars() {
                self.line = follow(c, &mut self.head, &mut self.fence);
            }
            out.push(if reasoning { Event::Reasoning(text) } else { Event::Content(text) });
        }
    }

    fn text(&mut self, text: &str, out: &mut Vec<Event>) {
        if self.state == State::Call {
            if self.wrapped && self.calls == 0 {
                self.raw += text;
            }
            self.call += text;
            return self.read_call(false, out);
        }
        if self.draft.is_some() {
            return self.drafting(text, out);
        }
        // llama.cpp skips the ASCII whitespace at the start of the reasoning and of the answer.
        let text = if self.start { text.trim_start_matches([' ', '\t', '\n', '\x0b', '\x0c', '\r']) } else { text };
        if text.is_empty() {
            return;
        }
        self.start = false;
        self.held += text;
        match self.bare() {
            Some((at, true)) if !self.direct => {
                // In the reasoning and in the answer alike it is read as a call only if the turn ends after it with
                // nothing but white space and more such calls (`Draft`): an example of the format that the model
                // writes, or a line of prose that begins with an opener, goes out as it was written.
                let held = std::mem::take(&mut self.held);
                let (before, call) = held.split_at(at);
                let keep = before.trim_end().len();
                self.give(before[..keep].to_string(), out);
                let mut reader = Reader::with(self.ids, &self.tools, false);
                reader.direct = true;
                self.draft = Some(Box::new(Draft { reader, events: vec![], text: before[keep..].to_string() }));
                self.drafting(call, out);
            }
            Some((at, true)) => {
                // A draft's own reader: the call is read as if its <tool_call> had come, and the newlines before it go
                // as theirs do; the draft holds what it gives until the turn's end.
                let held = std::mem::take(&mut self.held);
                let (before, call) = held.split_at(at);
                self.give(before.strip_suffix("\n\n").or(before.strip_suffix('\n')).unwrap_or(before).to_string(), out);
                self.markup.count(Shape::Bare);
                (self.state, self.wrapped, self.function, self.from_thinking) = (State::Call, false, None, false);
                self.call = call.to_string();
                self.read_call(false, out);
            }
            Some((at, false)) => {
                // What may begin a call is held back, with the white space before it.
                let keep = self.held[..at].trim_end().len();
                let given: String = self.held.drain(..keep).collect();
                self.give(given, out);
            }
            None => {
                let keep = self.held.trim_end().len();
                let given: String = self.held.drain(..keep).collect();
                self.give(given, out);
            }
        }
    }

    /// Where in what the reply holds back a call written without its wrapper begins (true), or may begin (false:
    /// more text is needed to tell): at a line's start outside a block of code, `<function=` and the name of a
    /// declared tool (`tool`) up to its `>` or the line's end. None if nowhere.
    fn bare(&self) -> Option<(usize, bool)> {
        if self.tools.is_empty() {
            return None;
        }
        let (mut line, mut fence, mut head) = (self.line, self.fence, self.head.clone());
        for (i, c) in self.held.char_indices() {
            if line && !fence {
                let rest = &self.held[i..];
                if let Some(after) = rest.strip_prefix("<function=") {
                    match after.find(['>', '\n']) {
                        Some(end) if self.tool(after[..end].trim()).is_some() => return Some((i, true)),
                        None if after.len() < 256 && !after.contains('<') => return Some((i, false)),
                        _ => {}
                    }
                } else if "<function=".starts_with(rest) {
                    return Some((i, false));
                }
            }
            line = follow(c, &mut head, &mut fence);
        }
        None
    }

    /// Reads what it can of the open call's text: the function's name, then each parameter once it is complete
    /// (a string as it comes), then `</function>`, after which the reply is in its answer again. A value ends at
    /// "\n</parameter>\n", as llama.cpp reads it. At the end of the call (`last`) the end of its text counts as
    /// that last newline, and a call whose every parameter is complete is closed even without its `</function>`.
    fn read_call(&mut self, last: bool, out: &mut Vec<Event>) {
        if last {
            self.call.push('\n');
        }
        loop {
            let Some(function) = self.function.clone() else {
                if !self.begin(last, out) {
                    return;
                }
                continue;
            };
            if let Some(first) = self.string {
                if first {
                    if self.call.is_empty() {
                        return;
                    }
                    if self.call.starts_with('\n') {
                        self.call.remove(0);
                    } else {
                        // Begun on its tag's line: a value of one line, whose `</parameter>` comes before any newline,
                        // is read whole without the white space around it; one that runs on to another line is read
                        // as written, its leading white space (a line of code's indentation) and all.
                        let (close, newline) = (self.call.find("</parameter>"), self.call.find('\n'));
                        match (close, newline) {
                            (Some(close), newline) if newline.is_none_or(|n| close < n) => {
                                self.inline = true;
                                self.markup.count(Shape::OneLine);
                            }
                            (_, Some(_)) => {}
                            _ => return, // more is to come
                        }
                    }
                    self.string = Some(false);
                }
                if self.inline {
                    // A value written on its tag's line ends at `</parameter>`, and goes out whole, without the white
                    // space around it: the model's separators between the tags.
                    let Some(end) = self.call.find("</parameter>") else { return };
                    let mut piece = String::new();
                    crate::json::quote(self.call[..end].trim(), &mut piece);
                    self.call.drain(..end + "</parameter>".len());
                    (self.string, self.inline, self.members, self.skipping, self.stringed) = (None, false, self.members + 1, false, true);
                    out.push(Event::Arguments(piece[1..].to_string())); // its opening quote went out with its tag
                    continue;
                }
                // A string value: all of its text that cannot be the start of its end goes out, escaped as JSON. A
                // "\n</parameter>\n" ends it only as `closes` says: one that the value holds (a file's text that has
                // such a line) is its text, and what follows a closer goes out only once that is known.
                let (ready, ends, own) = match self.call.find(END_VALUE) {
                    None => (self.call.len() - (1..END_VALUE.len()).rev().find(|&n| self.call.ends_with(&END_VALUE[..n])).unwrap_or(0), false, false),
                    Some(at) => match closes(&self.call[at..], last) {
                        Closer::Ends => (at, true, false),
                        Closer::Wait => (at, false, false),
                        Closer::Own => (at + CLOSER_LINE.len(), false, true), // the newline after it may begin the next
                    },
                };
                let mut piece = String::new();
                crate::json::quote(&self.call[..ready], &mut piece);
                piece.pop(); // the closing quote, which goes out at the value's end
                self.call.drain(..ready + if ends { END_VALUE.len() } else { 0 });
                if ends {
                    piece.push('"');
                    (self.string, self.members, self.stringed) = (None, self.members + 1, true);
                }
                if piece.len() > 1 {
                    out.push(Event::Arguments(piece[1..].to_string()));
                }
                if own {
                    self.markup.count(Shape::OwnCloser);
                    continue;
                }
                if self.string.is_some() {
                    return;
                }
                continue;
            }
            let rest = self.call.trim_start();
            let skipped = self.call.len() - rest.len();
            if let Some(after) = rest.strip_prefix("<parameter=") {
                let (gt, nl) = (after.find('>'), after.find('\n'));
                if let Some(nl) = nl.filter(|&nl| gt.is_none_or(|gt| nl < gt)) {
                    // A damaged opener: `<parameter=KEY: VALUE` or `<parameter=KEY` to the line's end. For a parameter the
                    // tool declares it is written again in the template's form and read so; else it is skipped.
                    let line = &after[..nl];
                    let (key, value) = match line.split_once(':') {
                        Some((key, value)) if !value.trim().is_empty() => (key.trim(), Some(value.trim())),
                        Some((key, _)) => (key.trim(), None),
                        None => (line.trim(), None),
                    };
                    let (key, value, end) = (key.to_string(), value.map(str::to_string), skipped + "<parameter=".len() + nl);
                    if self.parameter(&function, &key).is_none() {
                        let text: String = self.call.drain(..end).collect();
                        self.skip(&text);
                        continue;
                    }
                    match value {
                        Some(value) => self.call.replace_range(..end + 1, &format!("<parameter={key}>\n{value}{END_VALUE}")),
                        None => self.call.replace_range(..end, &format!("<parameter={key}>")),
                    }
                    self.markup.count(Shape::Damaged);
                    continue;
                }
                let Some(gt) = gt else { return };
                let key = after[..gt].trim().to_string();
                let schema = self.parameter(&function, &key).cloned();
                let opening = format!("{}{}:", if self.members == 0 { "{" } else { "," }, Json::from(key.as_str()));
                if string_only(schema.as_ref()) {
                    out.push(Event::Arguments(opening + "\""));
                    self.call.drain(..skipped + "<parameter=".len() + gt + 1);
                    (self.string, self.key, self.skipping) = (Some(true), key, false);
                    continue;
                }
                // A value that is not a string by its schema goes out whole: up to "\n</parameter>\n", or, written on its
                // tag's line, up to `</parameter>` without the white space around it.
                let body = &after[gt + 1..];
                let (body, close) = match body.strip_prefix('\n') {
                    Some(body) => (body, END_VALUE),
                    None if body.is_empty() => return,
                    None => (body, "</parameter>"),
                };
                let Some(end) = body.find(close) else { return };
                let text = if close == END_VALUE { &body[..end] } else { body[..end].trim() };
                let parsed = value(text, schema.as_ref());
                let used = self.call.len() - (body.len() - end - close.len());
                // The arguments as one object, in a parameter `arguments` of a tool that declares no parameter of that name.
                let declared = self.tools.iter().any(|t| t.name == function);
                let one = key == "arguments" && self.members == 0 && declared && schema.is_none();
                self.call.drain(..used);
                self.skipping = false;
                if close != END_VALUE {
                    self.markup.count(Shape::OneLine);
                }
                match parsed {
                    Json::Object(members) if one => {
                        self.markup.count(Shape::OneObject);
                        self.object(members, out);
                    }
                    parsed => {
                        self.members += 1;
                        out.push(Event::Arguments(opening + &parsed.to_string()));
                    }
                }
            } else if let Some(after) = rest.strip_prefix("<parameter name=\"") {
                // `<parameter name="KEY">`: the template's opener for a parameter the tool declares; else skipped.
                let Some(quote) = after.find(['"', '\n']) else { return };
                let tail = &after[quote..];
                let Some(gt) = tail.find(['>', '\n']) else { return };
                let (key, end) = (after[..quote].to_string(), skipped + "<parameter name=\"".len() + quote + gt + 1);
                if tail.starts_with('"') && tail[1..gt].trim().is_empty() && tail[gt..].starts_with('>') && self.parameter(&function, &key).is_some() {
                    self.call.replace_range(..end, &format!("<parameter={key}>"));
                    self.markup.count(Shape::Damaged);
                } else {
                    let text: String = self.call.drain(..end).collect();
                    self.skip(&text);
                }
            } else if rest.starts_with("</function>") || (last && rest.is_empty()) {
                let after = rest.get("</function>".len()..).unwrap_or("").to_string();
                // A closer after a string value of the call, in its block before another call begins, is the trace of a
                // value that quoted a closer with a tag after it, and ended there (`closes`): the call's end waits until
                // the text after it shows one or not (in the template's form, its `</tool_call>`).
                if self.wrapped && self.stringed && !self.stray {
                    match (after.find("</parameter>"), after.find("<function=")) {
                        (Some(closer), next) if next.is_none_or(|next| closer < next) => self.stray = true,
                        (None, None) if !last => return,
                        _ => {}
                    }
                }
                if !rest.starts_with("</function>") {
                    self.markup.count(Shape::NoFunctionEnd);
                }
                if self.stray {
                    // Its value was cut short: the call goes out without its closing brace, as arguments that are not
                    // JSON, which no client runs (the server's line of counts says so).
                    self.markup.unrun += 1;
                } else {
                    out.push(Event::Arguments(if self.members == 0 { "{}" } else { "}" }.into()));
                }
                (self.function, self.members) = (None, 0);
                if self.wrapped {
                    self.call = after; // another call may follow in the wrapper
                    continue;
                }
                // A call written without its wrapper ends here: the answer goes on.
                (self.call, self.state, self.start, self.line) = (String::new(), State::Content, true, true);
                self.head.clear();
                return self.text(&after, out);
            } else if self.members == 0 && (rest.starts_with('{') || rest.starts_with("<arguments>")) && !matches!(whole(rest, last), Whole::Not) {
                // The arguments as one JSON object where the parameters belong.
                let Whole::Object(members, used) = whole(rest, last) else { return };
                self.call.drain(..skipped + used);
                self.markup.count(Shape::OneObject);
                self.object(members, out);
            } else if let Some((key, open, end)) = self.tagged(&function, rest) {
                // `<KEY>VALUE</KEY>` for a parameter the tool declares: written again in the template's form and read so.
                // A value on several lines keeps them but for the newline after its tag and the one before its end; one
                // on its tag's line loses the white space around it.
                let body = &rest[open..open + end];
                let lines = body.strip_prefix('\n').unwrap_or(body);
                let body = if body.contains('\n') { lines.strip_suffix('\n').unwrap_or(lines) } else { body.trim() };
                let form = format!("<parameter={key}>\n{body}{END_VALUE}");
                self.call.replace_range(..skipped + open + end + key.len() + 3, &form);
                self.markup.count(Shape::Damaged);
            } else if rest.is_empty()
                || ["<parameter=", "</function>", "</parameter>", "<parameter name=\"", "<arguments>"].iter().any(|tag| tag.starts_with(rest))
                || (!last && self.opens(&function, rest))
            {
                return; // more is to come
            } else {
                // Text the format has no place for: skipped up to the next tag.
                let first = rest.chars().next().map_or(0, char::len_utf8);
                let next = rest[first..].find('<').map_or(self.call.len(), |k| skipped + first + k);
                let text: String = self.call.drain(..next).collect();
                self.skip(&text);
            }
        }
    }

    /// The members of an object that stands for a call's arguments, given out as the arguments so far.
    fn object(&mut self, members: Vec<(String, Json)>, out: &mut Vec<Event>) {
        if members.is_empty() {
            return;
        }
        let n = members.len();
        let mut text = Json::Object(members).to_string();
        text.pop(); // its closing brace, which goes out at the call's end
        if self.members > 0 {
            text.replace_range(..1, ",");
        }
        self.members += n;
        out.push(Event::Arguments(text));
    }

    /// `<KEY>` at the start of `rest`, for a parameter the call's tool declares, and its `</KEY>` after it: the key,
    /// where its value begins and how long that is. None if no such tag is there, or not yet whole.
    fn tagged(&self, function: &str, rest: &str) -> Option<(String, usize, usize)> {
        let (key, _) = rest.strip_prefix('<')?.split_once('>')?;
        if key.is_empty() || !key.chars().all(name_char) {
            return None;
        }
        self.parameter(function, key)?;
        let open = key.len() + 2;
        let end = rest[open..].find(&format!("</{key}>"))?;
        Some((key.to_string(), open, end))
    }

    /// Whether `rest` may be the start of `<KEY>` for a parameter the call's tool declares, or that tag waiting for
    /// its `</KEY>`.
    fn opens(&self, function: &str, rest: &str) -> bool {
        let Some(tag) = rest.strip_prefix('<') else { return false };
        let Some(Json::Object(properties)) = self.tools.iter().find(|t| t.name == function).and_then(|t| t.parameters.get("properties")) else { return false };
        properties.iter().any(|(key, _)| match tag.split_once('>') {
            None => key.starts_with(tag),
            Some((k, _)) => k == key,
        })
    }

    /// Reads how the open block's next call begins, if it does, and begins it. Returns whether one has: false while
    /// more text is needed; and once the block's text is no call (it goes out as text at the block's end,
    /// `end_block`), or what follows a call in its wrapper is no further call (it goes out as the answer).
    fn begin(&mut self, last: bool, out: &mut Vec<Event>) -> bool {
        let rest = self.call.trim_start();
        let skipped = self.call.len() - rest.len();
        if rest.is_empty() {
            return false;
        }
        if self.calls == 0 && rest.starts_with('{') {
            // The call as JSON is read whole, at the block's end; JSON that is no call of a declared tool is text, and
            // what its strings hold is never read as a call.
            if !last {
                return false;
            }
            let Some((name, arguments, spelled)) = self.json_call(rest) else { return false };
            self.call.clear();
            self.markup.count(Shape::Json);
            if spelled {
                self.markup.count(Shape::Spelling);
            }
            self.begin_call(name, out);
            out.push(Event::Arguments(arguments));
            self.function = None; // the call is whole
            return true;
        }
        match self.opener(rest, last) {
            Opener::Wait => false,
            Opener::Call { name, used, shape, spelled } => {
                self.call.drain(..skipped + used);
                self.opened(shape, spelled);
                self.begin_call(name, out);
                self.parameter_opened = shape == Some(Shape::ParameterOpener);
                true
            }
            Opener::Not if self.calls > 0 || !self.wrapped => {
                // Text after a call inside its wrapper: the answer goes on, as the template has no place for it.
                let mut text = std::mem::take(&mut self.call);
                if last {
                    text.pop();
                }
                (self.state, self.start, self.line) = (State::Content, true, true);
                self.head.clear();
                self.text(&text, out);
                false
            }
            Opener::Not => {
                // Text before the template's opener inside the wrapper goes out as the answer, before the call.
                let Some(k) = rest.find("<function=") else { return false };
                let Opener::Call { name, used, shape, spelled } = self.opener(&rest[k..], last) else { return false };
                let before = rest[..k].trim().to_string();
                self.call.drain(..skipped + k + used);
                self.opened(shape, spelled);
                self.answer(before, out);
                self.begin_call(name, out);
                self.parameter_opened = shape == Some(Shape::ParameterOpener);
                true
            }
        }
    }

    /// Counts how a call's opener was read.
    fn opened(&mut self, shape: Option<Shape>, spelled: bool) {
        if self.calls > 0 && self.wrapped {
            self.markup.count(Shape::Second);
        }
        if let Some(shape) = shape {
            self.markup.count(shape);
        }
        if spelled {
            self.markup.count(Shape::Spelling);
        }
    }

    /// How a call begins at the start of `rest`. The template's `<function=NAME>`, for any name: one no tool has goes
    /// out as written, and the client answers it. For a declared tool only (`tool`): `<function=NAME` and the line's
    /// end, `<parameter=NAME>` with a tag after it, and the openers off by a token.
    fn opener(&self, rest: &str, last: bool) -> Opener {
        if let Some(after) = rest.strip_prefix("<function=") {
            let (gt, nl) = (after.find('>'), after.find('\n'));
            if let Some(nl) = nl.filter(|&nl| gt.is_none_or(|gt| nl < gt)) {
                let written = after[..nl].trim();
                if let Some(name) = self.tool(written) {
                    return Opener::Call { spelled: name != written, name, used: "<function=".len() + nl, shape: Some(Shape::NoGt) };
                }
            }
            let Some(gt) = gt else { return if last { Opener::Not } else { Opener::Wait } };
            let written = after[..gt].trim();
            let name = self.tool(written).unwrap_or_else(|| written.to_string());
            return Opener::Call { spelled: name != written, name, used: "<function=".len() + gt + 1, shape: None };
        }
        for (prefix, shape) in [("<parameter=", Shape::ParameterOpener), ("<function:", Shape::OffOpener), ("function=", Shape::OffOpener), ("<=", Shape::OffOpener), ("<", Shape::OffOpener)] {
            let Some(after) = rest.strip_prefix(prefix) else {
                if prefix.starts_with(rest) && !last {
                    return Opener::Wait;
                }
                continue;
            };
            let end = after.find(|c| !name_char(c)).unwrap_or(after.len());
            if end == after.len() {
                if !last && end < 256 {
                    return Opener::Wait; // the name may go on
                }
                continue;
            }
            if end == 0 || !after[end..].starts_with('>') {
                continue;
            }
            let Some(name) = self.tool(&after[..end]) else { continue };
            let used = prefix.len() + end + 1;
            if shape == Shape::ParameterOpener {
                // ... only when a tag follows it: else it is a parameter with its value.
                let next = rest[used..].trim_start();
                if next.is_empty() && !last {
                    return Opener::Wait;
                }
                if !next.is_empty() && !next.starts_with('<') {
                    continue;
                }
            }
            return Opener::Call { spelled: name != after[..end], name, used, shape: Some(shape) };
        }
        Opener::Not
    }

    /// A call written as JSON inside the wrapper, `{"name": NAME, "arguments": {...}}` ("parameters" for "arguments",
    /// or the arguments as a string that reads as an object, or none), for a declared tool: its name, its arguments,
    /// and whether its name was the tool's but for its spelling.
    fn json_call(&self, text: &str) -> Option<(String, String, bool)> {
        let call = Json::parse(text.trim()).ok()?;
        let written = call.get("name")?.str()?;
        let name = self.tool(written)?;
        let arguments = match call.get("arguments").or_else(|| call.get("parameters")) {
            None => Json::Object(vec![]),
            Some(Json::String(s)) => Json::parse(s).ok()?,
            Some(a) => a.clone(),
        };
        let spelled = name != written;
        matches!(arguments, Json::Object(_)).then(|| (name, arguments.to_string(), spelled))
    }
}

/// The arguments written as one JSON object where a call's parameters belong (`Reader::read_call`).
enum Whole {
    Wait,
    Not,
    /// Its members, and the bytes of `rest` it took.
    Object(Vec<(String, Json)>, usize),
}

/// The arguments as one object at the start of `rest`: between `<arguments>` and `</arguments>`, or `{...}` up to the
/// first `</function>` before which the text reads as an object (or up to the call's end, at its `last`).
fn whole(rest: &str, last: bool) -> Whole {
    let object = |text: &str| match Json::parse(text.trim()) {
        Ok(Json::Object(members)) => Some(members),
        _ => None,
    };
    if let Some(inner) = rest.strip_prefix("<arguments>") {
        let Some(end) = inner.find("</arguments>") else { return if last { Whole::Not } else { Whole::Wait } };
        return object(&inner[..end]).map_or(Whole::Not, |m| Whole::Object(m, "<arguments>".len() + end + "</arguments>".len()));
    }
    if let Some(m) = rest.match_indices("</function>").find_map(|(k, _)| object(&rest[..k]).map(|m| (m, k))) {
        return Whole::Object(m.0, m.1);
    }
    match last {
        true => object(rest).map_or(Whole::Not, |m| Whole::Object(m, rest.len())),
        false => Whole::Wait,
    }
}
