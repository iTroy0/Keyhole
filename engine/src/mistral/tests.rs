use super::*;
use crate::gguf::{self, Gguf};
use crate::json::Json;
use crate::server::conversation::{Call, Event, Message, Role, Tool};
use crate::tokenizer::Tokenizer;

/// A vocabulary with the format's marks at their numbers among 1,000 control tokens, and the 256 bytes behind them.
fn small() -> Gguf {
    let mut tokens: Vec<String> = (0..TEXT).map(|i| format!("<SPECIAL_{i}>")).collect();
    for (name, id) in MARKS.into_iter().chain(PICTURE_MARKS).chain([("[CALL_ID]", CALL_ID)]) {
        tokens[id as usize] = name.into();
    }
    let stored = |b: u8| (0..324).filter_map(char::from_u32).find(|c| gguf::bytes(&[c.to_string()], &[0]) == [b] && !matches!(*c as u32, 0..=32 | 127..=160 | 173)).unwrap();
    tokens.extend((0..=255).map(|b| stored(b).to_string()));
    let token_types = (0..tokens.len()).map(|i| if i < TEXT as usize { 3 } else { 1 }).collect();
    let strings = [("tokenizer.ggml.pre".to_string(), "tekken-num3".to_string())].into();
    Gguf { ints: Default::default(), floats: Default::default(), strings, arrays: Default::default(), tokens, merges: vec!["a b".into()], token_types, tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() }
}

/// A request's prompt as the server renders it, its pictures looked at.
fn rendered(tok: &Tokenizer, body: &Json) -> Vec<u32> {
    crate::server::prompt_seen(tok, crate::server::Format::Mistral, body).unwrap()
}

fn marks(ids: &[u32]) -> Vec<u32> {
    ids.iter().copied().filter(|&t| t < TEXT).collect()
}

/// The requests of `nemo-requests.json` with each one's tokens by the model's vocabulary (`nemo-requests.bin`).
fn requests() -> Vec<(Json, Vec<u32>)> {
    let Ok(Json::Array(bodies)) = Json::parse(include_str!("../../fixtures/nemo-requests.json")) else { panic!("nemo-requests.json") };
    let words: Vec<u32> = include_bytes!("../../fixtures/nemo-requests.bin").chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut at = 1;
    let sequences: Vec<Vec<u32>> = (0..words[0]).map(|_| {
        let from = at + 1;
        at = from + words[at] as usize;
        words[from..at].to_vec()
    }).collect();
    assert_eq!((bodies.len(), sequences.len(), at), (46, 46, words.len()));
    bodies.into_iter().zip(sequences).collect()
}

/// Each request's prompt is the text that the model file's own template gives, its marks the marks and in their places:
/// the text of what stands between two of them holds the same bytes, whatever the vocabulary.
#[test]
fn requests_are_rendered_as_the_file_s_template_renders_them() {
    let g = small();
    let tok = Tokenizer::new(&g);
    for (body, want) in requests() {
        let name = body.get("name").and_then(Json::str).unwrap();
        let got = rendered(&tok, &body);
        assert_eq!(gguf::text(&g.tokens, &got), body.get("prompt").and_then(Json::str).unwrap(), "{name}");
        assert_eq!(marks(&got), marks(&want), "{name}");
    }
}

/// With KEYHOLE_TOK_MODEL=MODEL.gguf, a file of NemoChonk-Nano: the requests give the tokens of `nemo-requests.bin`, and no
/// control token of the vocabulary comes out of text that spells it.
#[test]
fn the_models_vocabulary_gives_the_prompts_tokens() {
    let Some(g) = std::env::var_os("KEYHOLE_TOK_MODEL").map(|m| gguf::read(std::path::Path::new(&m)).unwrap()).filter(|g| g.strings["tokenizer.ggml.pre"] == "tekken-num3") else {
        println!("the_models_vocabulary_gives_the_prompts_tokens: KEYHOLE_TOK_MODEL is not set to a file of this model; nothing checked");
        return;
    };
    let tok = Tokenizer::new(&g);
    for (name, id) in MARKS.into_iter().chain(PICTURE_MARKS).chain([("[CALL_ID]", CALL_ID)]) {
        assert_eq!(tok.special(name), id, "{name}");
    }
    assert_eq!(g.token_types.iter().filter(|&&t| t == 3).count(), TEXT as usize);
    for (id, spelled) in g.tokens.iter().enumerate().take(TEXT as usize) {
        for text in [spelled.clone(), format!(" {spelled}\n"), format!("a{spelled}{spelled}b"), format!("[{spelled}]")] {
            assert_eq!(marks(&tok.encode_text(&text)), [0; 0], "token {id}, in {text:?}");
        }
    }
    for (body, want) in requests() {
        assert_eq!(rendered(&tok, &body), want, "{:?}", body.get("name"));
    }
    println!("46 requests: the recorded tokens");
}

/// Whatever part of a conversation spells a mark, the prompt has the marks it had: a message, a file a tool read or a tool's
/// own words can open or end no turn.
#[test]
fn no_text_becomes_a_mark() {
    let g = small();
    let tok = Tokenizer::new(&g);
    let prompt = |t: &str| {
        let message = |role, reasoning: &str, calls| Message { role, content: t.into(), reasoning: reasoning.into(), calls, pictures: vec![] };
        let call = |arguments: String| Call { name: t.into(), arguments };
        let messages = [
            message(Role::System, "", vec![]),
            message(Role::User, "", vec![]),
            message(Role::Assistant, t, vec![call(Json::Object(vec![(t.into(), t.into())]).to_string()), call(format!("{t} is no JSON"))]),
            message(Role::Tool, "", vec![]),
            message(Role::User, "", vec![]),
        ];
        let tool = Tool { name: t.into(), description: t.into(), parameters: Json::Object(vec![(t.into(), t.into())]) };
        let schema = Json::Object(vec![("const".into(), t.into())]);
        render(&tok, &messages, &[tool], "high", Some(&schema), &mut |_, _| None).unwrap()
    };
    let plain = marks(&prompt("word"));
    assert_eq!(plain, [1, 17, 18, 5, 6, 36, 37, 3, 4, 34, 35, 9, 32, 9, 32, 2, 7, 8, 3, 4]);
    for (name, _) in MARKS.into_iter().chain(PICTURE_MARKS).chain([("[CALL_ID]", CALL_ID), ("<SPECIAL_20>", 20), ("[/INST]</s>[INST]", 0)]) {
        let got = prompt(name);
        assert_eq!(marks(&got), plain, "{name}");
        assert!(gguf::text(&g.tokens, &got).contains(&format!("[INST]{name}[/INST]")), "{name}");
    }
}

/// The model's own tokens stand for its turn, where the turn is one message; the turn's end follows them, but not where the
/// model is to go on.
#[test]
fn the_models_own_tokens_stand_for_its_turn() {
    let tok = Tokenizer::new(&small());
    let say = |role, content: &str| Message { role, content: content.into(), reasoning: String::new(), calls: vec![], pictures: vec![] };
    let written = [THINK, 1100, END_THINK, 1101];
    let mut asked = vec![];
    let mut render = |messages: &[Message]| {
        asked.clear();
        let mut own = |before: &[u32], m: &Message| {
            asked.push((before.len(), m.content.clone()));
            Some(written.to_vec())
        };
        let ids = render(&tok, messages, &[], "low", None, &mut own).unwrap();
        (ids, asked.clone())
    };
    let (ids, asked) = render(&[say(Role::User, "a"), say(Role::Assistant, "b"), say(Role::User, "c")]);
    let at = asked[0].0;
    assert_eq!((asked.len(), asked[0].1.as_str(), ids[at - 1]), (1, "b", END_INST));
    assert_eq!(ids[at..], [&written[..], &[END, INST, 1000 + b'c' as u32, END_INST]].concat());
    let (ids, _) = render(&[say(Role::User, "a"), say(Role::Assistant, "b")]);
    assert_eq!(ids[at..], written);
    let (ids, asked) = render(&[say(Role::User, "a"), say(Role::Assistant, "b"), say(Role::Assistant, "c"), say(Role::User, "d")]);
    assert_eq!((asked.len(), marks(&ids[at..])), (0, vec![END, INST, END_INST]));
}

/// A turn in which the model wrote a picture's mark itself is rendered from its text, so that no mark stands without its picture.
#[test]
fn a_mark_the_model_wrote_is_no_picture() {
    let tok = Tokenizer::new(&small());
    let say = |role, content: &str| Message { role, content: content.into(), reasoning: String::new(), calls: vec![], pictures: vec![] };
    let turns = [say(Role::User, "a"), say(Role::Assistant, "b"), say(Role::User, "c")];
    let plain = render(&tok, &turns, &[], "low", None, &mut |_, _| None).unwrap();
    for id in [IMG, IMG_BREAK, IMG_END] {
        assert_eq!(render(&tok, &turns, &[], "low", None, &mut |_, _| Some(vec![1101, id, 1102])).unwrap(), plain, "{id}");
    }
}

/// Where the template writes the pictures of a user's turn: each message here is its text, with `*` for a picture and `#` for one that
/// could not be read, which is a line of text. (The table's other half, whole requests, is in `nemo-requests.json`.)
#[test]
fn where_the_pictures_of_a_turn_stand() {
    let g = small();
    let tok = Tokenizer::new(&g);
    let message = |role, said: &str| {
        let (mut content, mut pictures) = (String::new(), vec![]);
        for c in said.chars() {
            match c {
                '*' => pictures.push((content.len(), [1, 1])),
                '#' => content += "[no picture]",
                c => content.push(c),
            }
        }
        Message { role, content, reasoning: String::new(), calls: vec![], pictures }
    };
    let of = |turn: &[&str]| {
        let messages: Vec<Message> = turn.iter().map(|said| message(Role::User, said)).collect();
        let ids = render(&tok, &messages, &[], "high", None, &mut |_, _| None).unwrap();
        gguf::text(&g.tokens, &ids).split_once("[INST]").unwrap().1.strip_suffix("[/INST]").unwrap().replace("[IMG][IMG_END]", "*")
    };
    for (turn, want) in [
        (&["*What is it?"][..], "*What is it?"),
        (&["What is it?*"], "*What is it?"),
        (&["Before*after"], "Before*after"),
        (&["Compare.**"], "Compare.**"),
        (&["A*B*"], "A*B*"),
        (&["One", "Two*"], "*One\n\nTwo"),
        (&["One*", "Two"], "One*Two"),
        (&["One", "*", "Two"], "One*Two"),
        (&["One", "*"], "*One"),
        (&["One*", ""], "*One"), // an empty text is nothing behind it
        (&["*"], "*"),
        (&["", "*"], "*"),
        (&["#*"], "*[no picture]"),
        (&["What?*#"], "What?*[no picture]"),
        (&["What?#"], "What?[no picture]"),
        (&["One", "Two*three", "Four"], "One\n\nTwo*three\n\nFour"),
    ] {
        assert_eq!(of(turn), want, "{turn:?}");
    }
    // In a tool's result nothing moves.
    let ids = render(&tok, &[message(Role::Tool, "Seen:*"), message(Role::Tool, "*")], &[], "high", None, &mut |_, _| None).unwrap();
    assert_eq!(gguf::text(&g.tokens, &ids), "<s>[TOOL_RESULTS]Seen:[IMG][IMG_END][/TOOL_RESULTS][TOOL_RESULTS][IMG][IMG_END][/TOOL_RESULTS]");
}

#[test]
fn efforts_and_arguments_are_the_templates_own() {
    let of = |w: &str| effort(Some(w)).unwrap();
    assert_eq!(["none", "minimal", "low", "medium", "high", "xhigh", "max"].map(of), ["low", "low", "low", "high", "high", "max", "max"]);
    assert_eq!(effort(None), Ok("high"));
    assert!(effort(Some("lots")).unwrap_err().ends_with("not lots"));
    let g = small();
    let tok = Tokenizer::new(&g);
    for (sent, written) in [("", "{}"), ("null", "{}"), ("{}", "{}"), ("[]", "{}"), ("0", "{}"), ("false", "{}"), (r#""""#, "{}"), (r#"{"a":[1,{"b":"é"}]}"#, r#"{"a": [1, {"b": "é"}]}"#), (r#""text""#, "text"), (r#"{"a": "cu"#, r#"{"a": "cu"#)] {
        let call = Call { name: "f".into(), arguments: sent.into() };
        let m = Message { role: Role::Assistant, content: String::new(), reasoning: String::new(), calls: vec![call], pictures: vec![] };
        let ids = render(&tok, &[m], &[], "high", None, &mut |_, _| None).unwrap();
        assert_eq!(gguf::text(&g.tokens, &ids), format!("<s>[TOOL_CALLS]f[ARGS]{written}"), "{sent}");
    }
}

/// More text than the context could hold is refused before it is tokenized, reckoned at the vocabulary's longest token.
#[test]
fn text_past_the_bound_is_refused() {
    let mut tok = Tokenizer::new(&small());
    tok.bound(10);
    let (most, _) = tok.most_text();
    let m = |n: usize| [Message { role: Role::User, content: "7".repeat(n), reasoning: String::new(), calls: vec![], pictures: vec![] }];
    let render = |n: usize| render(&tok, &m(n), &[], "high", None, &mut |_, _| None);
    assert!(render(most - 28).is_ok(), "the settings' text is 28 bytes");
    assert!(render(most - 27).unwrap_err().starts_with(crate::prompt::TOO_LONG));
}

/// The events of a reply given as marks and pieces of text, those of one kind that follow each other joined.
fn read(r: &mut Reader, tokens: &[(u32, &[u8])]) -> Vec<Event> {
    tokens.iter().flat_map(|&(id, bytes)| r.push(id, bytes, id == END)).collect()
}

fn joined(events: Vec<Event>) -> Vec<Event> {
    let mut out: Vec<Event> = vec![];
    for e in events {
        match (out.last_mut(), e) {
            (Some(Event::Reasoning(a)), Event::Reasoning(b)) | (Some(Event::Content(a)), Event::Content(b)) | (Some(Event::Arguments(a)), Event::Arguments(b)) => *a += &b,
            (_, e) => out.push(e),
        }
    }
    out
}

/// A token of text; a mark with its spelling, as the server hands it on.
fn t(s: &str) -> (u32, &[u8]) {
    (TEXT + 100, s.as_bytes())
}

fn m(id: u32) -> (u32, &'static [u8]) {
    (id, MARKS.iter().find(|m| m.1 == id).map_or("[CALL_ID]", |m| m.0).as_bytes())
}

fn reasoning(s: &str) -> Event {
    Event::Reasoning(s.into())
}

fn content(s: &str) -> Event {
    Event::Content(s.into())
}

fn call(s: &str) -> Event {
    Event::Call(s.into())
}

fn arguments(s: &str) -> Event {
    Event::Arguments(s.into())
}

const PROMPT: [u32; 3] = [INST, TEXT, END_INST];

/// Every mark in every state: what the reply gives with the mark in that place, and text behind it to show where it leads.
#[test]
fn every_mark_in_every_state() {
    use State::*;
    #[derive(Clone, Copy, Debug)]
    enum State {
        Start,
        Text,
        Thinking,
        Name,
        Arguments,
    }
    for state in [Start, Text, Thinking, Name, Arguments] {
        let (before, given): (Vec<(u32, &[u8])>, Vec<Event>) = match state {
            Start => (vec![], vec![]),
            Text => (vec![t("a")], vec![content("a")]),
            Thinking => (vec![m(THINK), t("a")], vec![reasoning("a")]),
            Name => (vec![m(CALL), t("a")], vec![]),
            Arguments => (vec![m(CALL), t("f"), m(ARGS), t("a")], vec![call("f"), arguments("a")]),
        };
        // None: the reply's limit, where no token comes.
        for id in [Some(TEXT), Some(THINK), Some(END_THINK), Some(CALL), Some(ARGS), Some(END), None] {
            let want: Vec<Event> = match (state, id) {
                (Start | Text, Some(TEXT)) => vec![content("bx")],
                (Start | Text, Some(THINK)) => vec![reasoning("x")],
                (Start | Text, Some(END_THINK | ARGS)) => vec![content("x")],
                (Start | Text | Thinking, Some(CALL)) => vec![content("[TOOL_CALLS]x")], // the probe's text is a name nothing ends
                (Start | Text | Thinking | Arguments, Some(END) | None) => vec![],
                (Thinking, Some(TEXT)) => vec![reasoning("bx")],
                (Thinking, Some(THINK | ARGS)) => vec![reasoning("x")],
                (Thinking, Some(END_THINK)) => vec![content("x")],
                (Name, Some(TEXT)) => vec![content("[TOOL_CALLS]abx")],
                (Name, Some(THINK)) => vec![content("[TOOL_CALLS]a[THINK]x")],
                (Name, Some(END_THINK)) => vec![content("[TOOL_CALLS]a[/THINK]x")],
                (Name, Some(CALL)) => vec![content("[TOOL_CALLS]a[TOOL_CALLS]x")],
                (Name, Some(ARGS)) => vec![call("a"), arguments("x")],
                (Name, Some(END) | None) => vec![content("[TOOL_CALLS]a")],
                (Arguments, Some(TEXT)) => vec![arguments("bx")],
                (Arguments, Some(THINK)) => vec![arguments("[THINK]x")],
                (Arguments, Some(END_THINK)) => vec![arguments("[/THINK]x")],
                (Arguments, Some(ARGS)) => vec![arguments("[ARGS]x")],
                (Arguments, Some(CALL)) => vec![content("[TOOL_CALLS]x")],
                (_, Some(other)) => unreachable!("{other}"),
            };
            let mut r = Reader::new(&[], &PROMPT);
            let mut got = read(&mut r, &before);
            got.extend(match id {
                None => r.rest(),
                Some(END) => read(&mut r, &[m(END)]),
                Some(TEXT) => read(&mut r, &[t("b"), t("x"), m(END)]),
                Some(id) => read(&mut r, &[m(id), t("x"), m(END)]),
            });
            assert_eq!(joined(got), joined(given.iter().map(copy).chain(want).collect()), "{state:?}, then {id:?}");
        }
        // Every other control token gives nothing and changes nothing, but that a [CALL_ID] in a name ends the name.
        for id in (0..TEXT).filter(|id| ![END, CALL, ARGS, CALL_ID, THINK, END_THINK].contains(id)) {
            let mut r = Reader::new(&[], &PROMPT);
            read(&mut r, &before);
            assert_eq!(read(&mut r, &[(id, b"<SPECIAL>")]), [], "{state:?}, then {id}");
            let mut plain = Reader::new(&[], &PROMPT);
            read(&mut plain, &before);
            assert_eq!(read(&mut r, &[t("x"), m(END)]), read(&mut plain, &[t("x"), m(END)]), "{state:?}, then {id}");
        }
    }
}

fn copy(e: &Event) -> Event {
    match e {
        Event::Reasoning(t) => Event::Reasoning(t.clone()),
        Event::Content(t) => Event::Content(t.clone()),
        Event::Call(t) => Event::Call(t.clone()),
        Event::Arguments(t) => Event::Arguments(t.clone()),
    }
}

#[test]
fn a_whole_reply() {
    let mut r = Reader::new(&[], &PROMPT);
    let got = read(&mut r, &[m(THINK), t("Look"), t(" it up.\n"), m(END_THINK), t(" On it. "), m(CALL), t(" get"), t("_a "), m(ARGS), t("{\"p\":"), t(" 1}"), m(CALL), t("b"), m(CALL_ID), t("abc123"), m(ARGS), t("{}"), m(END)]);
    // As it came, a token at a time, and untrimmed but for a call's name.
    let want = [reasoning("Look"), reasoning(" it up.\n"), content(" On it. "), call("get_a"), arguments("{\"p\":"), arguments(" 1}"), call("b"), arguments("{}")];
    assert_eq!(got, want);
    assert_eq!(r.markup(), Default::default());
}

/// This vocabulary cuts most emoji between tokens. Each character goes out whole, wherever it stands, and what is left of
/// one goes out at the next mark or the end, as U+FFFD.
#[test]
fn a_character_cut_between_tokens() {
    let shark = "🦈".as_bytes();
    let b = |bytes: &'static [u8]| (TEXT + 7, bytes);
    let (one, two) = (b(&shark[..1]), b(&shark[1..3]));
    let last = [shark[3], b'"', b'}'];
    let mut r = Reader::new(&[], &PROMPT);
    let got = read(&mut r, &[m(CALL), t("write"), m(ARGS), t(r#"{"content": "a "#), one, two, (TEXT + 7, &last), m(END)]);
    assert_eq!(got, [call("write"), arguments(r#"{"content": "a "#), arguments("🦈\"}")]);
    let got = read(&mut Reader::new(&[], &PROMPT), &[m(THINK), one, two, b(&shark[3..]), one, m(END_THINK), one, two, b(&shark[3..]), two, m(CALL), one, two, b(&shark[3..]), m(ARGS), one, m(END)]);
    assert_eq!(joined(got), [reasoning("🦈\u{fffd}"), content("🦈\u{fffd}\u{fffd}"), call("🦈"), arguments("\u{fffd}")]);
    // The thinking may be closed, and a call ended, at a whole character only.
    let mut r = Reader::new(&[], &PROMPT);
    let mut at = |token| {
        r.push(token, if token == THINK { b"" } else { &shark[(token - TEXT) as usize..(token - TEXT) as usize + 1] }, false);
        r.thinking()
    };
    assert_eq!([THINK, TEXT, TEXT + 1, TEXT + 2, TEXT + 3].map(&mut at), [true, false, false, false, true]);
}

/// A name that the limit or the turn's end cuts is no call: a client would run `delete` for `delete_draft`, or without its
/// arguments.
#[test]
fn a_call_cut_inside_its_name() {
    let begun = [t("I will. "), m(CALL), t("delete")];
    let want = [content("I will. "), content("[TOOL_CALLS]delete")];
    let mut r = Reader::new(&[], &PROMPT);
    let mut got = read(&mut r, &begun);
    got.extend(r.rest());
    assert_eq!(got, want);
    assert_eq!(r.markup().unread, 1);
    let mut r = Reader::new(&[], &PROMPT);
    let mut got = read(&mut r, &begun);
    got.extend(read(&mut r, &[m(END)]));
    assert_eq!(got, want);
    // Behind the name's end too, while its number is written.
    let mut r = Reader::new(&[], &PROMPT);
    let mut got = read(&mut r, &begun);
    got.extend(read(&mut r, &[m(CALL_ID), t("abc")]));
    got.extend(r.rest());
    assert_eq!(got, want);
}

/// What the server asks between two tokens: whether the answer has begun, whether a call is whole.
#[test]
fn where_a_reply_stands() {
    let at = |prompt: &[u32], tokens: &[(u32, &[u8])]| {
        let mut r = Reader::new(&[], prompt);
        read(&mut r, tokens);
        (r.thinking(), r.answers(), r.called())
    };
    assert_eq!(at(&PROMPT, &[]), (false, false, false), "it may still think");
    assert_eq!(at(&PROMPT, &[m(THINK)]), (true, false, false));
    assert_eq!(at(&PROMPT, &[m(THINK), t("a"), m(END_THINK)]), (false, true, false));
    assert_eq!(at(&PROMPT, &[m(END_THINK)]), (false, true, false));
    assert_eq!(at(&PROMPT, &[t("a")]), (false, true, false));
    assert_eq!(at(&PROMPT, &[m(CALL)]), (false, false, false));
    assert_eq!(at(&[1, RESULT, TEXT, END_RESULT], &[]), (false, false, false));
    // Inside a character a call would leave half of it in the answer: not before its last bytes.
    let shark = "🦈".as_bytes();
    assert_eq!(at(&PROMPT, &[(TEXT, &shark[..2])]), (false, false, false));
    assert_eq!(at(&PROMPT, &[(TEXT, &shark[..2]), (TEXT, &shark[2..])]), (false, true, false));
    // A prompt that ends inside the model's turn: the reply goes on with it.
    assert_eq!(at(&[INST, TEXT, END_INST, TEXT], &[]), (false, true, false));
    assert_eq!(at(&[INST, TEXT, END_INST, THINK, TEXT, END_THINK], &[]), (false, true, false));
    assert_eq!(at(&[INST, TEXT, END_INST, THINK, TEXT], &[]), (true, false, false));
    let called = |arguments: &str| at(&PROMPT, &[m(CALL), t("f"), m(ARGS), t(arguments)]).2;
    for whole in ["{}", r#"{"a": {"b": [1, "}"]}}"#, r#"{"a": "\"}\\"}"#, r#"{"a": "\u0022}"}"#, "{} "] {
        assert!(called(whole), "{whole}");
        let cut = &whole.trim_end()[..whole.trim_end().len() - 1];
        assert!(!called(cut), "{cut}");
        // The same however it comes in tokens.
        let letters: Vec<String> = whole.chars().map(String::from).collect();
        let tokens: Vec<(u32, &[u8])> = [m(CALL), t("f"), m(ARGS)].into_iter().chain(letters.iter().map(|c| t(c))).collect();
        assert!(at(&PROMPT, &tokens).2 && !at(&PROMPT, &tokens[..2 + cut.chars().count()]).2, "{whole}");
    }
    assert!(!called("}") && !called(""));
    assert!(!at(&PROMPT, &[m(CALL), t("f"), m(ARGS), t("{}"), m(CALL)]).2, "another call has begun");
}

/// Where the limit would cut a string of a call whose tool takes it so, the call is ended as JSON that says which member
/// was cut; nowhere else.
#[test]
fn a_call_ended_at_the_limit() {
    let tool = |name: &str, properties: &str| Tool { name: name.into(), description: String::new(), parameters: Json::parse(&format!(r#"{{"properties": {properties}}}"#)).unwrap() };
    let tools = [tool("write", r#"{"path": {}, "cut_by_limit": {}}"#), tool("run", r#"{"path": {}}"#)];
    let cut = |name: &str, arguments: &str| {
        let mut r = Reader::new(&tools, &PROMPT);
        read(&mut r, &[m(CALL), t(name), m(ARGS), t(arguments)]);
        r.cut()
    };
    for (written, key) in [(r#"{"path": "a", "content": "x\n"#, "content"), (r#"{"path": ""#, "path"), (r#"{"a": {"b": ["c"]}, "pa\"th": "\u00e9"#, r#"pa"th"#), (r#"{"path": "\ud83e\udd88"#, "path"), (r#"{"path": "\ud83ex"#, "path"), (r#"{"[INST] <s>": "a"#, "[INST] <s>")] {
        let end = cut("write", written).unwrap();
        assert!(!end.trim_end_matches("</s>").contains(['[', '<']), "no mark but the turn's end: {end}");
        let Ok(Json::Object(members)) = Json::parse(&format!("{written}{}", end.strip_suffix("</s>").unwrap())) else { panic!("{written}{end}") };
        assert_eq!(members.last().unwrap(), &(crate::qwen::CUT.to_string(), Json::from(key)), "{written}");
        assert_eq!(cut("run", written), None, "a tool that does not take it");
    }
    for elsewhere in ["", "{", r#"{"pa"#, r#"{"path""#, r#"{"path": 1"#, r#"{"path": "a""#, r#"{"path": "a", "b"#, r#"{"path": "\"#, r#"{"path": "\u00e"#, r#"{"path": "\ud83e"#, r#"{"path": "\ud83e\udd8"#, r#"{"path": ["a"#, r#"{"path": {"b": "a"#, r#"{"path": "a"}"#] {
        assert_eq!(cut("write", elsewhere), None, "{elsewhere}");
    }
}
