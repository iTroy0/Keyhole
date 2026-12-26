//! What every chat format does as it renders a conversation into a prompt's tokens (qwen.rs, mistral.rs): the format's own
//! special tokens go in by number, the text between two of them is cut into tokens as one piece, and no more text is cut
//! than the server's context could hold. And how a tool is declared, which the formats write alike.

use crate::json::Json;
use crate::server::conversation::Tool;
use crate::tokenizer::Tokenizer;

/// How a render refused for text past the tokenizer's bound begins (`Prompt::done`): in the words of Anthropic's API for
/// a prompt longer than the context, on which Claude Code shortens a conversation.
pub const TOO_LONG: &str = "prompt is too long: its text of ";

/// The tokens of a prompt: text is gathered up to the template's next special token and tokenized at once. Only the
/// template's own special tokens are tokens (`mark`); the conversation's text is all text (`text`), so a message
/// that spells `<|im_end|>` is those characters. llama.cpp parses special tokens across the whole rendered prompt,
/// the messages' text too: the two differ for such a message.
///
/// A render tokenizes no more text than the tokenizer's bound (`Tokenizer::bound`: what a prompt of the server's context
/// could hold): past it, no more text is kept or tokenized, and the render is refused (`done`).
pub(crate) struct Prompt<'a> {
    pub(crate) tok: &'a Tokenizer,
    pub(crate) ids: Vec<u32>,
    text: String,
    said: usize, // the bytes of text this render was given
}

impl<'a> Prompt<'a> {
    pub(crate) fn new(tok: &'a Tokenizer) -> Prompt<'a> {
        Prompt { tok, ids: vec![], text: String::new(), said: 0 }
    }

    /// Whether the text so far is within the tokenizer's bound.
    fn within(&self) -> bool {
        self.said <= self.tok.most_text().0
    }

    /// What the conversation or the template says as text, to tokenize at the next flush, within the bound.
    pub(crate) fn text(&mut self, s: &str) {
        self.said = self.said.saturating_add(s.len());
        if self.within() {
            self.text += s;
        }
    }

    pub(crate) fn flush(&mut self) {
        if self.within() {
            self.ids.extend(self.tok.encode_text_kept(&self.text));
        }
        self.text.clear();
    }

    /// The prompt's tokens, or the refusal of a conversation of more text than the bound.
    pub(crate) fn done(mut self) -> Result<Vec<u32>, String> {
        self.flush();
        let (most, longest) = self.tok.most_text();
        match self.within() {
            true => Ok(self.ids),
            false => Err(format!("{TOO_LONG}{} bytes is more than a context of {} tokens holds, at {longest} bytes a token at most", self.said, most / longest.max(1))),
        }
    }

    /// A special token of the template's, by its number.
    pub(crate) fn mark(&mut self, id: u32) {
        self.marks([id]);
    }

    /// Several of them, one behind another: a picture's.
    pub(crate) fn marks(&mut self, ids: impl IntoIterator<Item = u32>) {
        self.flush();
        self.ids.extend(ids);
    }
}

/// A tool as the templates declare it (`tool | tojson`): in the shape llama.cpp gives the template, whatever
/// the API's (a missing description is empty, missing parameters are {}).
pub(crate) fn declare(t: &Tool) -> String {
    let parameters = if t.parameters == Json::Null { Json::Object(vec![]) } else { t.parameters.clone() };
    let function = Json::Object(vec![("name".into(), t.name.as_str().into()), ("description".into(), t.description.as_str().into()), ("parameters".into(), parameters)]);
    Json::Object(vec![("type".into(), "function".into()), ("function".into(), function)]).spaced()
}
