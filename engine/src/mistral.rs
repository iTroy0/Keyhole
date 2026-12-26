//! The format NemoChonk-Nano reads and writes, Mistral's: marks that are tokens of their own (`[INST]`, `[TOOL_CALLS]`) with
//! plain text between them, nothing around the text and no name of a turn. A conversation is rendered into tokens as the
//! model file's chat template (`tokenizer.chat_template`, 10,060 bytes) renders it, and the reply is read token by token
//! into thinking, text and calls:
//!
//! ```text
//! <s>[SYSTEM_PROMPT]..[/SYSTEM_PROMPT][AVAILABLE_TOOLS][..][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
//! [INST]question[/INST][THINK]thinking[/THINK]text[TOOL_CALLS]name[ARGS]{"key": "value"}</s>[TOOL_RESULTS]result[/TOOL_RESULTS]
//! ```
//!
//! The prompt ends with `[/INST]` or `[/TOOL_RESULTS]`, and the model writes its `[THINK]` itself. A picture is `[IMG]` for each of
//! its tokens, `[IMG_BREAK]` behind every row of them but the last and `[IMG_END]` behind that (`PICTURE`).
//!
//! Both halves go by the marks' numbers and never by their spelling, so a message, a file or a reply that writes
//! `[TOOL_CALLS]` says those characters and nothing more. The rendering is checked against the file's own template
//! (`lab/qwenfixture.py nemo`). Where it differs on purpose:
//! - The text between two marks is cut into tokens as one piece, also where the template joins two messages; llama.cpp's
//!   server reads marks out of the messages' text too.
//! - A developer's message is a system's (the template refuses the role), as llama.cpp's server has it.
//! - An effort the template does not know becomes one it does (`effort`), where the template refuses it.
//! - A message that spells llama.cpp's stand-in for a picture (`<__media_`) says those characters: the template takes it for
//!   the picture, moves it to the front of the turn and leaves out blank lines beside it.
//! - Of a text sent in several parts the spaces at the end are those of the parts joined, where the template looks at the
//!   last part alone.
//! - A conversation whose last message is an assistant's is left open for the model to go on with, as the template leaves
//!   it where the message is marked `prefix`.

use crate::vision::Marks;

mod reader;
mod template;
#[cfg(test)]
mod tests;

pub use reader::Reader;
pub use template::{effort, render, schema};

/// `<s>`: every prompt begins with it.
pub const BEGIN: u32 = 1;
/// `</s>`: the end of the model's turn.
pub const END: u32 = 2;
/// `[INST]` and `[/INST]`: what the user says.
pub const INST: u32 = 3;
pub const END_INST: u32 = 4;
/// `[AVAILABLE_TOOLS]` and `[/AVAILABLE_TOOLS]`: the tools' declarations, before the first question.
pub const TOOLS: u32 = 5;
pub const END_TOOLS: u32 = 6;
/// `[TOOL_RESULTS]` and `[/TOOL_RESULTS]`: what a tool gave.
pub const RESULT: u32 = 7;
pub const END_RESULT: u32 = 8;
/// `[TOOL_CALLS]`: a call begins, with the tool's name.
pub const CALL: u32 = 9;
/// `[IMG]`, `[IMG_BREAK]` and `[IMG_END]`: a picture's places, and the marks between and behind its rows.
pub const IMG: u32 = 10;
pub const IMG_BREAK: u32 = 12;
pub const IMG_END: u32 = 13;
/// `[SYSTEM_PROMPT]` and `[/SYSTEM_PROMPT]`.
pub const SYSTEM: u32 = 17;
pub const END_SYSTEM: u32 = 18;
/// `[ARGS]`: the call's name is over, and its arguments follow, a JSON object.
pub const ARGS: u32 = 32;
/// `[CALL_ID]`: in an older form of the format, a call's number between its name and its arguments.
const CALL_ID: u32 = 33;
/// `[THINK]` and `[/THINK]`.
pub const THINK: u32 = 34;
pub const END_THINK: u32 = 35;
/// `[MODEL_SETTINGS]` and `[/MODEL_SETTINGS]`: how much to think, before the first question.
pub const SETTINGS: u32 = 36;
pub const END_SETTINGS: u32 = 37;

/// The first token that is text: all before it are control tokens, the marks above among them.
const TEXT: u32 = 1000;

/// How a picture stands in a prompt.
pub const PICTURE: Marks = Marks { token: IMG, behind_a_row: Some(IMG_BREAK), end: Some(IMG_END) };

/// A picture's marks, each with its number, which only a model that is shown pictures needs.
pub const PICTURE_MARKS: [(&str, u32); 3] = [("[IMG]", IMG), ("[IMG_BREAK]", IMG_BREAK), ("[IMG_END]", IMG_END)];

/// The marks a conversation is written and read with, each with its number, for a check of a file's vocabulary.
pub const MARKS: [(&str, u32); 16] = [
    ("<s>", BEGIN),
    ("</s>", END),
    ("[INST]", INST),
    ("[/INST]", END_INST),
    ("[AVAILABLE_TOOLS]", TOOLS),
    ("[/AVAILABLE_TOOLS]", END_TOOLS),
    ("[TOOL_RESULTS]", RESULT),
    ("[/TOOL_RESULTS]", END_RESULT),
    ("[TOOL_CALLS]", CALL),
    ("[SYSTEM_PROMPT]", SYSTEM),
    ("[/SYSTEM_PROMPT]", END_SYSTEM),
    ("[ARGS]", ARGS),
    ("[THINK]", THINK),
    ("[/THINK]", END_THINK),
    ("[MODEL_SETTINGS]", SETTINGS),
    ("[/MODEL_SETTINGS]", END_SETTINGS),
];
