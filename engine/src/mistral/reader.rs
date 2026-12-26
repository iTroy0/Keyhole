//! The reader of a reply: token by token into thinking, text and calls, by the marks' numbers.

use super::{ARGS, CALL, CALL_ID, END, END_THINK, TEXT, THINK};
use crate::qwen::{Markup, CUT};
use crate::server::conversation::{whole, Event, Tool};

/// What a reply is in the middle of.
#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    Text,
    Thinking,
    /// Behind `[TOOL_CALLS]`: the call's name, up to `[ARGS]`.
    Name,
    /// Behind a `[CALL_ID]` in that place: skipped, up to `[ARGS]`.
    Number,
    Arguments,
}

/// Reads the model's reply token by token: `[THINK]thinking[/THINK]text[TOOL_CALLS]name[ARGS]{json}</s>`, every part but the
/// end optional, and as many calls as it makes. All goes out as it was written and as it comes, but for the bytes of a
/// character whose last ones are still to come (this vocabulary cuts most emoji and Chinese characters between tokens), and
/// for a call's name, which goes out once `[ARGS]` ends it. A name that nothing ends so was no call: it goes out as text
/// with its mark, so that a client never runs a call whose name a limit cut.
///
/// A mark out of its place, and every other control token, gives nothing, but for the marks that a name or arguments hold:
/// those are the text they spell.
pub struct Reader {
    state: State,
    answering: bool,     // the thinking is over, or the reply began without
    pending: Vec<u8>,    // bytes of a character whose last bytes are still to come
    name: String,        // the open call's name
    object: Object,      // how far its arguments are
    cuttable: Vec<String>, // the tools that take a call cut short (`CUT`)
    markup: Markup,
}

impl Reader {
    /// A reader of the reply to `prompt`, which declared `tools`. The reply begins the model's turn, or goes on with it where
    /// the prompt ends inside one: with its thinking, if that is open there, or its text.
    pub fn new(tools: &[Tool], prompt: &[u32]) -> Reader {
        let thinks = prompt.iter().rev().find(|&&t| t < TEXT) == Some(&THINK);
        let takes = |t: &&Tool| t.parameters.get("properties").and_then(|p| p.get(CUT)).is_some();
        Reader {
            state: if thinks { State::Thinking } else { State::Text },
            answering: !thinks && prompt.last().is_some_and(|&t| t >= TEXT || t == END_THINK),
            pending: vec![],
            name: String::new(),
            object: Object::default(),
            cuttable: tools.iter().filter(takes).map(|t| t.name.clone()).collect(),
            markup: Markup::default(),
        }
    }

    /// The names that began a call and gave none (`Markup::unread`), for the server's log. The format has no shape but its own.
    pub fn markup(&self) -> Markup {
        self.markup
    }

    /// Whether the reply is in its thinking, at the end of a whole character: where the server may close it, with `[/THINK]`.
    pub fn thinking(&self) -> bool {
        self.state == State::Thinking && self.pending.is_empty()
    }

    /// Whether the reply is in its answer's text, the thinking behind it, at the end of a whole character. Not at the reply's
    /// start, where the model may still think: a call that must be made is begun once this is true.
    pub fn answers(&self) -> bool {
        self.state == State::Text && self.answering && self.pending.is_empty()
    }

    /// Whether the reply stands behind a call that is whole. No mark ends one: it is whole once its arguments' object closes.
    pub fn called(&self) -> bool {
        self.state == State::Arguments && self.object.whole
    }

    /// How the open call ends here, if the reply is inside a string of a call's arguments, a member's value at the end of a
    /// whole character, and the tool takes a call cut short (it declares `CUT`): the string's end, `CUT` set to the member's
    /// key, the object's end and the turn's. The server writes it where the reply's limit would cut the call, its marks as
    /// marks (`request::ending`): one that the key spells goes out as JSON's escapes, which say the same key.
    pub fn cut(&self) -> Option<String> {
        let open = self.state == State::Arguments && self.pending.is_empty() && self.cuttable.contains(&self.name);
        self.object.value().filter(|_| open).map(|key| format!("\", \"{CUT}\": \"{}\"}}</s>", key.replace('[', "\\u005b").replace('<', "\\u003c")))
    }

    /// What the reader holds back, given out for a reply that its limit ends, where no token comes. A call whose arguments
    /// are open stays so, unclosed: what the limit cut is never a call a client runs.
    pub fn rest(&mut self) -> Vec<Event> {
        let mut out = vec![];
        self.end(&mut out);
        out
    }

    /// The token `id`, whose text is `bytes`. Returns what it adds to the reply. The end of the turn is `</s>` or any other
    /// token the caller stops at: pushed, it gives out what is held back.
    pub fn push(&mut self, id: u32, bytes: &[u8], stop: bool) -> Vec<Event> {
        let mut out = vec![];
        // The reply began without thinking, or it is over.
        self.answering |= self.state == State::Text && id != THINK;
        match (self.state, id) {
            _ if stop || id == END => self.over(&mut out),
            (_, CALL) => {
                self.over(&mut out);
                self.state = State::Name;
            }
            (State::Text, THINK) => self.turn(State::Thinking, &mut out),
            (State::Thinking, END_THINK) => {
                self.turn(State::Text, &mut out);
                self.answering = true;
            }
            (State::Name, CALL_ID) => self.turn(State::Number, &mut out),
            (State::Name | State::Number, ARGS) => {
                self.turn(State::Arguments, &mut out);
                self.name = self.name.trim().to_string();
                self.object = Object::default();
                out.push(Event::Call(self.name.clone()));
            }
            (State::Number, _) => {}
            (State::Name | State::Arguments, THINK | END_THINK) | (State::Arguments, ARGS) | (_, TEXT..) => {
                self.pending.extend(bytes);
                self.give(false, &mut out);
            }
            _ => {}
        }
        out
    }

    /// The text that has come whole, or with `all` whatever has come, as what the reply is in the middle of.
    fn give(&mut self, all: bool, out: &mut Vec<Event>) {
        let text = whole(&mut self.pending, all);
        if text.is_empty() {
            return;
        }
        match self.state {
            State::Text => out.push(Event::Content(text)),
            State::Thinking => out.push(Event::Reasoning(text)),
            State::Name | State::Number => self.name += &text,
            State::Arguments => {
                self.object.read(&text);
                out.push(Event::Arguments(text));
            }
        }
    }

    /// A mark ends what the reply is in the middle of, and `next` begins.
    fn turn(&mut self, next: State, out: &mut Vec<Event>) {
        self.give(true, out);
        self.state = next;
    }

    /// The model ends its turn or begins its next call: an open call of whose arguments it wrote nothing has none, `{}`, as
    /// the template writes them. (Where the limit ends the reply they may have been still to come: `rest`.)
    fn over(&mut self, out: &mut Vec<Event>) {
        if self.state == State::Arguments && self.pending.is_empty() && !self.object.begun {
            out.push(Event::Arguments("{}".into()));
        }
        self.end(out);
    }

    /// The end of the turn, or the next call's beginning: what is open is over, and a name that no `[ARGS]` ended is text.
    fn end(&mut self, out: &mut Vec<Event>) {
        let named = matches!(self.state, State::Name | State::Number);
        self.turn(State::Text, out);
        if named {
            self.markup.unread += 1;
            out.push(Event::Content(format!("[TOOL_CALLS]{}", self.name)));
        }
        self.name.clear();
    }
}

/// Follows a call's arguments as they are written, a JSON object: where in it the text ends.
#[derive(Default)]
struct Object {
    begun: bool,   // more than white space has come
    whole: bool,   // the object has closed
    depth: usize,  // the objects and lists open
    string: bool,  // inside a string
    escape: usize, // in it, inside an escape: the characters of it still to come, `ESCAPE` right behind its backslash
    code: u32,     // the number of the \u escape that ends here, or 0
    key: String,   // the outermost object's last key, as written between its quotes
    valued: bool,  // that key's colon has come, and not the comma behind its value
}

const ESCAPE: usize = 5; // one more than the four digits of \u, for which a `u` behind the backslash makes room

impl Object {
    fn read(&mut self, text: &str) {
        self.begun |= !text.trim().is_empty();
        for c in text.chars() {
            if self.whole {
                return;
            }
            let keyed = self.depth == 1 && !self.valued; // a string here is a key
            if self.string {
                self.code = if (1..ESCAPE).contains(&self.escape) { self.code << 4 | c.to_digit(16).unwrap_or(0) } else { 0 };
                match (self.escape, c) {
                    (ESCAPE, 'u') => self.escape = 4,
                    (ESCAPE, _) => self.escape = 0,
                    (1.., _) => self.escape -= 1,
                    (0, '\\') => self.escape = ESCAPE,
                    (0, '"') => self.string = false,
                    _ => {}
                }
                if self.string && keyed {
                    self.key.push(c);
                }
                continue;
            }
            match c {
                '"' => {
                    self.string = true;
                    if keyed {
                        self.key.clear();
                    }
                }
                '{' | '[' => self.depth += 1,
                '}' | ']' if self.depth > 0 => {
                    self.depth -= 1;
                    self.whole = self.depth == 0;
                }
                ':' if self.depth == 1 => self.valued = true,
                ',' if self.depth == 1 => self.valued = false,
                _ => {}
            }
        }
    }

    /// The key of the outermost member whose value is a string that ends nowhere yet, where a quote would end it: not inside
    /// an escape, nor between the two of a character that JSON writes as a pair (\ud83e\udd88).
    fn value(&self) -> Option<&str> {
        let half = (0xD800..0xDC00).contains(&self.code);
        (self.string && self.escape == 0 && !half && self.valued && self.depth == 1).then_some(self.key.as_str())
    }
}
