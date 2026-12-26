//! The server on NemoChonk-Nano itself, a small made-up file of it: whole requests through the chat format, the model and its
//! checkpoints. Whatever a reply went through before it (a conversation kept, another one between, a read that failed), its
//! tokens are those of the whole context read at once from nothing.

use super::mistral::{By, Heard, tools};
use super::*;
use crate::gguf::{self, Gguf};
use crate::gpu::Gpu;
use crate::model::{Model, Parked, Picture, Piece, Plan, Saved, Stay};
use crate::nemo::{Nemo, Opening, tiny};
use crate::sampling::Row;
use crate::sources::testfile;
use crate::tiers::Trace;
use std::io::{self, Seek as _, Write as _};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

mod pictures;

const VOCAB: usize = 1344;
const CTX: usize = 1024;

/// What the model was asked, and what a test asks of the drive.
#[derive(Default)]
struct Seen {
    held: Vec<u32>,
    /// The places in `held` of the tokens that were written, not read.
    written: Vec<usize>,
    /// Those of them that a pass wrote behind its first.
    several: usize,
    /// What was picked behind a context, by its hash: the drafts of a reply that is written again.
    said: std::collections::HashMap<u64, u32>,
    /// A token at a time, with no drafts.
    plain: bool,
    /// Tokens read, all prompts together, and the longest call.
    read: usize,
    longest: usize,
    /// The texts that left the context whole, each with its places of `written`.
    left: Vec<(Vec<u32>, Vec<usize>)>,
    /// From the written token of this number on, counted down, the file is short, until a read of it fails.
    breaks: Option<usize>,
    /// The pictures it was last given: each one's place, and how many numbers its rows are.
    shown: Vec<(usize, usize)>,
    /// Bytes of RAM that its experts lent, all requests together, and what they have not taken back.
    lent: [u64; 2],
}

struct Small {
    path: PathBuf,
    ctx: usize,
    seen: Arc<Mutex<Seen>>,
}

/// The model, with what it was asked.
struct Spied {
    m: Nemo,
    path: PathBuf,
    whole: Vec<u8>,
    cut: u64,
    seen: Arc<Mutex<Seen>>,
}

impl Model for Spied {
    fn ctx(&self) -> usize { self.m.ctx() }
    fn vocab(&self) -> usize { self.m.vocab() }
    fn pos(&self) -> usize { self.m.pos() }
    fn tune(&self) -> crate::tune::State { self.m.tune() }
    fn goes_on_from(&self, shared: usize) -> usize { self.m.goes_on_from(shared) }
    fn call_pieces(&self) -> (usize, usize, usize) { self.m.call_pieces() }
    fn pin(&mut self, stay: Stay) { Model::pin(&mut self.m, stay) }
    fn checkpoints_ahead(&mut self) -> u64 { self.m.checkpoints_ahead() }
    fn park_refused(&self) -> Option<&'static str> { self.m.park_refused() }
    fn park_bytes(&self, shared: usize) -> u64 { Model::park_bytes(&self.m, shared) }
    fn plan(&self) -> Result<Plan, &'static str> { self.m.plan() }
    fn went_back(&mut self) -> Option<usize> { self.m.went_back() }
    fn states(&self) -> Vec<Saved> { Model::states(&self.m) }
    fn end(&self) -> Saved { Model::end(&self.m) }
    fn rows_whole(&self) -> io::Result<()> { self.m.rows_whole() }
    fn pictures(&self) -> Option<(usize, u32)> { self.m.pictures() }
    fn gpu(&self) -> Option<&Gpu> { self.m.gpu() }

    fn lend(&mut self, bytes: u64) -> io::Result<u64> {
        let lent = self.m.lend(bytes)?;
        self.seen.lock().unwrap().lent.iter_mut().for_each(|all| *all += lent);
        Ok(lent)
    }

    fn take_back(&mut self) {
        self.m.take_back();
        self.seen.lock().unwrap().lent[1] = 0;
    }

    fn pictures_held(&self) -> Vec<[usize; 3]> { Model::pictures_held(&self.m) }

    fn see(&mut self, pictures: Vec<Picture>) {
        self.seen.lock().unwrap().shown = pictures.iter().map(|p| (p.at, p.rows.len())).collect();
        Model::see(&mut self.m, pictures)
    }

    fn state_out(&mut self, serial: Option<u64>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<bool> { Model::state_out(&mut self.m, serial, put) }

    fn rows_out(&mut self, plan: &Plan, blocks: Range<usize>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<()> {
        self.leaves();
        Model::rows_out(&mut self.m, plan, blocks, put)
    }

    fn park(&mut self, shared: usize) -> Option<Parked> {
        self.leaves();
        Model::park(&mut self.m, shared)
    }

    fn unpark(&mut self, parked: Parked, tokens: &[u32]) -> io::Result<()> {
        Model::unpark(&mut self.m, parked, tokens)?;
        self.is_back(tokens);
        Ok(())
    }

    fn take_saved(&mut self, plan: &Plan, states: &[Saved], pictures: &[[usize; 3]], tokens: &[u32], fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> {
        Model::take_saved(&mut self.m, plan, states, pictures, tokens, fill)?;
        self.is_back(tokens);
        Ok(())
    }

    fn batch(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        self.reads(tokens);
        Model::batch(&mut self.m, tokens)
    }

    fn batch_on(&mut self, tokens: &[u32]) -> io::Result<()> {
        self.reads(tokens);
        self.m.batch_on(tokens)
    }

    fn batch_while(&mut self, tokens: &[u32], logits: bool, on: &mut dyn FnMut(f64) -> bool) -> io::Result<Option<Vec<f32>>> {
        self.reads(tokens);
        let read = Model::batch_while(&mut self.m, tokens, logits, on)?;
        if read.is_none() {
            let mut seen = self.seen.lock().unwrap();
            seen.held.truncate(self.m.pos());
            seen.read -= tokens.len();
        }
        Ok(read)
    }

    fn write(&mut self, token: u32, pick: &mut dyn FnMut(Row, Option<u32>) -> (u32, bool)) -> io::Result<()> {
        let short = {
            let mut seen = self.seen.lock().unwrap();
            let at = seen.held.len();
            seen.written.push(at);
            seen.held.push(token);
            seen.breaks = seen.breaks.map(|n| n.saturating_sub(1));
            seen.breaks == Some(0)
        };
        let mut file = std::fs::OpenOptions::new().write(true).open(&self.path)?;
        if short {
            file.set_len(self.cut)?;
        }
        // Of several tokens the pass writes, those behind the first are the ones picked while it goes on.
        let (seen, mut said) = (self.seen.clone(), None);
        let (run, plain) = { let seen = self.seen.lock().unwrap(); (seen.again(token, self.m.ctx() - self.m.pos()), seen.plain) };
        let mut picks = |row: Row| {
            let mut now = seen.lock().unwrap();
            if let Some(token) = said.take() {
                let at = now.held.len();
                now.written.push(at);
                now.held.push(token);
                now.several += 1;
            }
            let behind = hashed(&now.held);
            drop(now); // the server may look too
            let (next, on) = pick(row, None);
            seen.lock().unwrap().said.insert(behind, next);
            said = on.then_some(next);
            (next, on)
        };
        let done = match run.len() {
            _ if plain => self.m.check(&[token], &mut picks),
            1 => self.m.write(token, &mut picks),
            _ => self.m.check(&run, &mut picks),
        };
        if short {
            file.seek(io::SeekFrom::Start(self.cut))?;
            file.write_all(&self.whole[self.cut as usize..])?;
        }
        if done.is_err() {
            self.seen.lock().unwrap().breaks = None;
        }
        done
    }

    fn rewind(&mut self, pos: usize) -> usize {
        let to = Model::rewind(&mut self.m, pos);
        let mut seen = self.seen.lock().unwrap();
        seen.held.truncate(to);
        seen.written.retain(|&at| at < to);
        to
    }
}

fn hashed(tokens: &[u32]) -> u64 {
    tokens.iter().fold(0xcbf2_9ce4_8422_2325, |h, &t| (h ^ t as u64).wrapping_mul(0x100_0000_01b3))
}

impl Seen {
    /// `token`, the last of `held`, and behind it what the same text said here before, up to three tokens for `room` positions in
    /// all; now and then one of them is another.
    fn again(&self, token: u32, room: usize) -> Vec<u32> {
        let (mut run, mut held) = (vec![token], self.held.clone());
        while run.len() < room.min(4) {
            let Some(&next) = self.said.get(&hashed(&held)) else { break };
            held.push(next);
            run.push(if held.len() % 7 == 0 { (next + 1) % VOCAB as u32 } else { next });
        }
        run
    }
}

impl Spied {
    fn leaves(&self) {
        let mut seen = self.seen.lock().unwrap();
        let text = (seen.held.clone(), seen.written.clone());
        seen.left.push(text);
    }

    fn is_back(&self, tokens: &[u32]) {
        let mut seen = self.seen.lock().unwrap();
        let (_, written) = seen.left.iter().rfind(|(held, _)| held.starts_with(tokens)).expect("a text that left").clone();
        seen.written = written.into_iter().filter(|&at| at < tokens.len()).collect();
        seen.held = tokens.to_vec();
    }

    fn reads(&mut self, tokens: &[u32]) {
        let mut seen = self.seen.lock().unwrap();
        assert_eq!(seen.held.len(), self.m.pos());
        seen.held.extend(tokens);
        seen.read += tokens.len();
        seen.longest = seen.longest.max(tokens.len());
    }
}

/// A file's head: the format's marks at their numbers, and behind them tokens of plain characters, so that whatever the model
/// writes is text.
fn head() -> Gguf {
    let mut g = scripted::head_of(Format::Mistral);
    g.tokens.truncate(1000);
    g.tokens.extend(('!'..='~').map(String::from).chain(["Ġ".into(), "Ċ".into()]));
    g.tokens.extend((0..).map(|i| format!("w{i}Ġ")).take(VOCAB - g.tokens.len()));
    g.token_types = (0..VOCAB).map(|i| if i < 1000 { 3 } else { 1 }).collect();
    g
}

/// Few places for experts in VRAM and RAM, so that most passes read the drive; runs of 48 positions, or in a long context of 512. With its
/// drafting head where that lies beside it.
fn opened(path: &Path, twin: bool, ctx: usize) -> Nemo {
    let warm = path.with_file_name("warm.bin");
    let picks: Vec<u8> = (0..4 * 9).map(|i| (i * 5 % 12) as u8).collect();
    Trace::write(&warm, 3, 3, 12, &picks).unwrap();
    let how = Opening { vram: 0.0005, ram: 5 * 2 * 40_960, ctx, rows: if ctx > CTX { 512 } else { 48 }, logits: 4, twin, still: false, record: false, top: None, head: Some(path.with_file_name("head.gguf")).filter(|head| head.exists()), list: None, shapes: None };
    crate::nemo::open(path, &gguf::read(path).unwrap(), &Trace::read(&warm).unwrap(), how).unwrap()
}

impl Small {
    fn served(name: &str, twin: bool) -> (Small, Served) {
        Small::served_with(name, twin, false)
    }

    fn served_with(name: &str, twin: bool, with_head: bool) -> (Small, Served) {
        let path = testfile::dir(&format!("served-{name}-{twin}-{with_head}")).join("small.gguf");
        tiny::write_of(&path, VOCAB as u64, 40, 7);
        if with_head {
            tiny::write_head(&path.with_file_name("head.gguf"), VOCAB as u64, 40, 7);
        }
        let small = Small { path, ctx: CTX, seen: Default::default() };
        let served = small.starts(twin, |_, _| ());
        (small, served)
    }

    /// A server that loads the model now, `set` as a start's flags would.
    fn starts(&self, twin: bool, set: impl FnOnce(&mut Server, &Path) + Send + 'static) -> Served {
        let (path, ctx, seen) = (self.path.clone(), self.ctx, self.seen.clone());
        let at = serves(TcpListener::bind("127.0.0.1:0").unwrap(), move || {
            let cut = gguf::read(&path).unwrap().tensors["blk.5.ffn_up_exps.weight"].offset;
            let m = Spied { m: opened(&path, twin, ctx), whole: std::fs::read(&path).unwrap(), cut, path: path.clone(), seen };
            let mut server = Server::new(Box::new(m), &head(), Format::Mistral, "small".into());
            set(&mut server, &path);
            server
        });
        Served { at, script: Default::default() }
    }

    /// Every token written that the context holds is the likeliest behind those before it, by the model read anew from nothing.
    fn holds_its_own_text(&self) {
        self.checks();
        let seen = self.seen.lock().unwrap();
        let words: std::collections::BTreeSet<u32> = seen.written.iter().map(|&at| seen.held[at]).collect();
        assert!(words.len() > 5, "the replies say something: {words:?}");
    }

    fn checks(&self) {
        self.checks_with(vec![]);
    }

    /// Of a text with these pictures.
    fn checks_with(&self, pictures: Vec<Picture>) {
        let seen = self.seen.lock().unwrap();
        let mut m = opened(&self.path, true, self.ctx);
        Model::see(&mut m, pictures);
        let (mut at, mut own) = (0, vec![]);
        for &to in &seen.written {
            own = if to > at { Model::batch(&mut m, &seen.held[at..to]).unwrap() } else { own };
            assert_eq!(crate::sampling::most_likely(&own).0, seen.held[to], "token {to} of {}", seen.held.len());
            at = to;
        }
    }
}

/// What a person says, in the vocabulary's characters.
fn user(words: &str) -> String {
    format!(r#"{{"role": "user", "content": "{words}"}}"#)
}

/// The reply as its client sends it back, and the person's next words.
fn goes_on(h: &Heard, next: &str) -> String {
    format!(r#", {{"role": "assistant", "reasoning_content": {}, "content": {}}}, {}"#, Json::from(h.reasoning.as_str()), Json::from(h.text.as_str()), user(next))
}

fn hears(s: &Served, stream: bool, messages: &str, limit: usize) -> Heard {
    s.hears(By::Chat, stream, messages, &format!(r#", "temperature": 0, "max_tokens": {limit}"#))
}

fn ways() -> Vec<bool> {
    let card = crate::gpu::Gpu::of_a_test().is_some();
    [true, false].into_iter().filter(|&twin| twin || card).collect()
}

/// A conversation of turns: each request reads what is new and no more, a reply ends at its limit, and one that goes back
/// into the conversation reads from the place kept there.
#[test]
fn a_conversation_keeps_its_prefix() {
    let mut told = vec![];
    for twin in ways() {
        let (small, s) = Small::served("turns", twin);
        let first = user("How does a long first question of some hundred characters go through a model in pieces of forty-eight?");
        let one = hears(&s, true, &first, 24);
        assert_eq!((one.finish.as_str(), one.tokens[1], one.tokens[2]), ("length", 0, 24), "{one:?}");
        assert_eq!(small.seen.lock().unwrap().longest, 48);
        small.holds_its_own_text();

        let on = first.clone() + &goes_on(&one, "And then?");
        let two = hears(&s, false, &on, 30);
        assert_eq!((two.tokens[1], two.tokens[2]), (one.held(), 30), "{two:?}");
        let seen = small.seen.lock().unwrap().read;
        assert_eq!(seen, two.tokens[0] - 24, "what was written is not read again, nor the first prompt");
        small.holds_its_own_text();

        // The same second question once more: from where it began, for a checkpoint stands there.
        let again = hears(&s, true, &on, 30);
        assert_eq!((&again.text, &again.reasoning, again.tokens[0]), (&two.text, &two.reasoning, two.tokens[0]));
        assert!(again.tokens[1] >= one.held(), "{again:?}");
        small.holds_its_own_text();
        told.push([one, two, again]);
    }
    assert!(told.windows(2).all(|w| w[0].iter().zip(&w[1]).all(|(a, b)| a.text == b.text && a.reasoning == b.reasoning && a.tokens == b.tokens)), "{told:?}");
}

/// A prompt that is told to stop between its pieces or in a piece's midst: what ran is the text's, and the rest read later has the
/// logits that all of it at once has.
#[test]
fn a_prompt_stopped_anywhere() {
    use super::super::request::feed;
    use crate::model::Stay;
    let path = testfile::dir("served-stopped").join("small.gguf");
    tiny::write_of(&path, VOCAB as u64, 40, 7);
    let text: Vec<u32> = (0..100).map(|i| 1000 + i * i * 7 % (VOCAB as u32 - 1000)).collect();
    let stays = [(60, Stay::Start), (0, Stay::Edge), (0, Stay::Branch), (0, Stay::Asked)];
    let mut m = opened(&path, true, CTX);
    let (mut told, whole) = (vec![], feed(&mut m, &text, stays, &mut |_, _| true).unwrap());
    // Pieces of 48, 12 and 40, asked before each of three stages and behind.
    feed(&mut opened(&path, true, CTX), &text, stays, &mut |done, read| { told.push((done, read)); true }).unwrap();
    assert_eq!(told, [(0, false), (16, false), (32, false), (48, true), (48, false), (52, false), (56, false), (60, true), (60, false), (73, false), (86, false), (100, true)]);
    for stop in 0..11 {
        let (mut m, mut asked) = (opened(&path, true, CTX), 0);
        let (run, logits) = feed(&mut m, &text, stays, &mut |_, _| { asked += 1; asked <= stop }).unwrap();
        assert_eq!((run, m.pos(), logits.len()), ([0, 0, 0, 48, 48, 48, 48, 60, 60, 60, 60][stop], run, 0), "told at {stop}");
        let rest = feed(&mut m, &text[run..], [(0, Stay::Start), (0, Stay::Edge), (0, Stay::Branch), (0, Stay::Asked)], &mut |_, _| true).unwrap();
        assert!(rest.0 == 100 - run && rest.1.iter().zip(&whole.1).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

/// A reply asked for again, with what it said as its drafts: passes write several tokens, and the client has the same reply, at a
/// limit inside a pass too.
#[test]
fn passes_that_write_several_tokens() {
    for twin in ways() {
        let (small, s) = Small::served("several", twin);
        let asked = user("Say it, and say it again.");
        let one = hears(&s, true, &asked, 90);
        let before = small.seen.lock().unwrap().several;
        let again = hears(&s, false, &asked, 90);
        assert_eq!((&one.text, &one.reasoning, &one.finish, one.tokens[2]), (&again.text, &again.reasoning, &again.finish, again.tokens[2]));
        assert!(small.seen.lock().unwrap().several > before + again.tokens[2] / 2);
        for limit in 20..24 {
            assert_eq!(hears(&s, true, &asked, limit).tokens[2], limit);
            small.checks();
        }
        small.holds_its_own_text();
    }
}

/// Requests of every kind, each asked for a token at a time, then twice with drafts: drawn text, texts that end it, calls that a
/// request wants, forbids or cuts at its limit, whose tokens are partly the server's own. The client has the same reply, and so
/// it has to the request that goes on from there.
#[test]
fn one_reply_whatever_a_request_asks_for() {
    for twin in ways() {
        let (small, s) = Small::served("asks", twin);
        let asked = user("What is there to say of it?");
        let drawn = r#", "temperature": 1.0, "seed": 11, "top_k": 30, "top_p": 0.95, "min_p": 0.01"#;
        let first = s.hears(By::Chat, true, &asked, &format!(r#"{drawn}, "max_tokens": 60"#));
        let said: Vec<char> = (first.reasoning.clone() + &first.text).chars().filter(|c| c.is_ascii_graphic() && !r#""\\"#.contains(*c)).collect();
        assert!(said.len() > 30, "{first:?}");
        let stop = |at: usize| format!(r#", "stop": ["{}{}", "{}"]"#, said[at], said[at + 1], said[at + 9]);
        let mut finishes = std::collections::BTreeSet::new();
        for (k, more) in [
            format!(r#"{drawn}, "max_tokens": 70"#),
            r#", "temperature": 0.7, "seed": 5, "max_tokens": 50"#.into(),
            r#", "temperature": 1.3, "seed": 6, "top_p": 0.5, "max_tokens": 51"#.into(),
            format!(r#"{drawn}, "max_tokens": 70{}"#, stop(5)),
            format!(r#", "temperature": 0, "max_tokens": 70{}"#, stop(12)),
            format!(r#"{drawn}, "max_tokens": 70, "tool_choice": "required"{}"#, tools(By::Chat)),
            format!(r#"{drawn}, "max_tokens": 49, "tool_choice": {{"type": "function", "function": {{"name": "Write"}}}}{}"#, tools(By::Chat)),
            format!(r#", "temperature": 0, "max_tokens": 47, "tool_choice": {{"type": "function", "function": {{"name": "Read"}}}}{}"#, tools(By::Chat)),
            format!(r#"{drawn}, "max_tokens": 60, "tool_choice": "none"{}"#, tools(By::Chat)),
            format!(r#"{drawn}, "max_tokens": 60, "parallel_tool_calls": false{}"#, tools(By::Chat)),
        ].iter().enumerate() {
            let mut told = vec![];
            for (plain, stream) in [(true, true), (false, true), (false, false)] {
                small.seen.lock().unwrap().plain = plain;
                let h = s.hears(By::Chat, stream, &asked, more);
                let on = s.hears(By::Chat, stream, &(asked.clone() + &goes_on(&h, "And then?")), more);
                finishes.insert(h.finish.clone());
                told.push([h, on].map(|h| (h.reasoning.clone(), h.text.clone(), h.calls.iter().map(|c| (c.1.clone(), c.2.clone())).collect::<Vec<_>>(), h.finish.clone(), h.tokens[0], h.tokens[2])));
            }
            assert!(told[0] == told[1] && told[0] == told[2], "request {k}, {more}: {told:#?}");
        }
        println!("{finishes:?}, {} tokens behind a pass's first", small.seen.lock().unwrap().several);
        assert!(small.seen.lock().unwrap().several > 300 && finishes.len() > 1, "{finishes:?}");
    }
}

/// Two requests at once: one waits for the other, and both replies are those that each had alone.
#[test]
fn a_request_while_another_runs() {
    for twin in ways() {
        let (small, s) = Small::served("two", twin);
        let asked = [user("One."), user("Another one, longer than the first.")];
        let alone = asked.each_ref().map(|m| hears(&s, true, m, 40));
        for _ in 0..3 {
            let together = std::thread::scope(|on| asked.each_ref().map(|m| on.spawn(|| hears(&s, true, m, 40))).map(|t| t.join().unwrap()));
            for (a, b) in alone.iter().zip(&together) {
                assert_eq!((&a.text, &a.reasoning, &a.finish, a.tokens[2]), (&b.text, &b.reasoning, &b.finish, b.tokens[2]));
            }
        }
        small.holds_its_own_text();
    }
}

/// A read of the drive that fails inside a reply: the client is told, and the same request then has the reply it would have had.
#[test]
fn a_read_that_fails_inside_a_reply() {
    for twin in ways() {
        let (small, s) = Small::served("fails", twin);
        let first = user("What if the drive gives nothing?");
        let one = hears(&s, true, &first, 24);
        let on = first + &goes_on(&one, "And then?");
        let two = hears(&s, true, &on, 40);
        for stream in [false, true] {
            small.seen.lock().unwrap().breaks = Some(9);
            let said = s.post("/v1/chat/completions", &format!(r#"{{"messages": [{on}], "stream": {stream}, "temperature": 0, "max_tokens": 40}}"#));
            assert!(said.whole && (stream || said.status == 500) && said.body.contains("the engine failed while it wrote the reply"), "{said:?}");
            assert!(small.seen.lock().unwrap().breaks.is_none());
        }
        // The server forgot the first reply with its context, and it is rendered from its text: another prompt, so the first
        // request again and then the second.
        let one = hears(&s, true, &user("What if the drive gives nothing?"), 24);
        assert_eq!(one.tokens[1], 0);
        let after = hears(&s, true, &on, 40);
        assert_eq!((&after.text, &after.reasoning, after.tokens), (&two.text, &two.reasoning, two.tokens));
        small.holds_its_own_text();
    }
}

/// Whatever clients do in turn (a question more, the same request again, another question in an earlier place, another
/// conversation, a client that leaves while its prompt is read or its reply written, a read of the drive that fails), every
/// token that the context then holds is the likeliest behind those before it, and a conversation that goes on reads what is
/// new alone.
#[test]
fn whatever_the_clients_do() {
    use std::io::Read;
    for (twin, with_head) in ways().into_iter().flat_map(|twin| [(twin, false), (twin, true)]) {
        let (small, s) = Small::served_with("any", twin, with_head);
        let mut seed = 5u64;
        let mut any = move |below: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % below
        };
        let ask = |any: &mut dyn FnMut(usize) -> usize| user(["Why?", "How does a question of some seventy characters go through in two pieces?", "Say more of it, please."][any(3)]);
        // The requests that were answered in the conversation at hand, each the text of its messages, and the last reply.
        let (mut told, mut last): (Vec<String>, Option<Heard>) = (vec![], None);
        let mut done = [0; 5]; // gone on, the same again, another in its place or another conversation, left, failed
        for _ in 0..24 {
            let (what, limit) = (any(6), 4 + any(20));
            let long = last.as_ref().is_some_and(|h| h.held() > 700);
            let messages = match (what, &last) {
                (0 | 1, Some(h)) if !long => told[told.len() - 1].clone() + &goes_on(h, ["And?", "What then follows from all of that?"][any(2)]),
                (2, Some(_)) => told[told.len() - 1].clone(),
                (3, Some(_)) => {
                    told.truncate(1 + any(told.len()));
                    let of = told.pop().unwrap();
                    of[..of.rfind(r#"{"role": "user""#).unwrap()].to_string() + &ask(&mut any)
                }
                _ => {
                    told.clear();
                    ask(&mut any)
                }
            };
            let body = format!(r#"{{"messages": [{messages}], "stream": true, "temperature": 0, "max_tokens": {limit}}}"#);
            match any(6) {
                0 => {
                    let c = s.send("/v1/chat/completions", &body);
                    c.take(any(4000) as u64).read_to_end(&mut vec![]).unwrap();
                    done[3] += 1;
                    last = None;
                }
                1 => {
                    small.seen.lock().unwrap().breaks = Some(1 + any(limit));
                    s.post("/v1/chat/completions", &body);
                    done[4] += small.seen.lock().unwrap().breaks.take().is_none() as usize;
                    last = None;
                }
                _ => {
                    let h = hears(&s, true, &messages, limit);
                    if let (0 | 1, Some(before), false) = (what, &last, long) {
                        assert_eq!(h.tokens[1], before.held(), "{before:?}, then {h:?}");
                    }
                    done[what.max(1).min(3) - 1] += 1;
                    told.push(messages);
                    last = Some(h);
                    small.checks();
                }
            }
            if last.is_none() {
                told.clear();
            }
        }
        assert!(done.iter().all(|&n| n > 0), "each came: {done:?}");
    }
}

/// A reply without a limit ends where the context does; a conversation that no longer fits is refused, and a short one is served.
#[test]
fn a_reply_to_the_end_of_the_context() {
    for twin in ways() {
        let (small, s) = Small::served_with("full", twin, true);
        let first = user(&"word ".repeat(180));
        let one = hears(&s, true, &first, 5000);
        assert_eq!((one.finish.as_str(), one.held()), ("length", CTX), "{one:?}");
        small.checks();
        let said = s.post("/v1/chat/completions", &format!(r#"{{"messages": [{}{}]}}"#, first, goes_on(&one, "And then?")));
        assert!(said.status == 400 && said.body.contains("maximum context length is 1024 tokens"), "{said:?}");
        let again = hears(&s, true, &first, 30);
        assert!(one.reasoning.starts_with(&again.reasoning) && again.tokens[1] > 0, "{again:?}");
        small.checks();
    }
}

/// A question of some `count` tokens that begins as no other does.
fn long(name: &str, count: usize) -> String {
    user(&format!("{name}: {}", "of this and that, ".repeat(count / 18)))
}

fn hears_chat(s: &Served, chat: &str, messages: &str, limit: usize) -> Heard {
    s.hears(By::Chat, true, messages, &format!(r#", "keyhole_chat": "{chat}", "temperature": 0, "max_tokens": {limit}"#))
}

/// Three conversations in turn, of which two are parked while the third is served: each goes on from where it ended, a question
/// asked again from where it began, and every token is the one that the whole text read at once has.
#[test]
fn conversations_in_turn_are_parked() {
    for twin in ways() {
        let path = testfile::dir(&format!("served-parked-{twin}")).join("small.gguf");
        tiny::write_of(&path, VOCAB as u64, 40, 7);
        let small = Small { path, ctx: 4096, seen: Default::default() };
        let s = small.starts(twin, |_, _| ());
        let mut texts = ["One", "Two", "Three"].map(|name| long(name, 1200));
        let mut last = texts.each_ref().map(|text| hears(&s, true, text, 12));
        for turn in 0..7 {
            let i = turn % 3;
            let on = texts[i].clone() + &goes_on(&last[i], "And then?");
            let h = hears(&s, true, &on, 9 + turn);
            assert_eq!(h.tokens[1], last[i].held(), "turn {turn}: read again: {h:?}");
            small.holds_its_own_text();
            if turn == 4 {
                let again = hears(&s, true, &on, 9 + turn);
                assert_eq!((&again.text, &again.reasoning), (&h.text, &h.reasoning));
                assert!(again.tokens[1] >= last[i].held(), "{again:?}");
            }
            (texts[i], last[i]) = (on, h);
        }
    }
}

/// Chats kept on the drive and opened after a new start of the engine: each goes on from where it ended, one whose text was changed
/// from the last place before that, one whose files are cut short is read; a model of other files leaves them alone.
#[test]
fn chats_opened_after_a_new_start() {
    let mut told = vec![];
    for twin in ways() {
        let path = testfile::dir(&format!("served-kept-{twin}")).join("small.gguf");
        let kept = testfile::dir(&format!("served-kept-chats-{twin}"));
        tiny::write_of(&path, VOCAB as u64, 40, 7);
        let small = Small { path, ctx: 4096, seen: Default::default() };
        let keeps = |files: Option<PathBuf>| {
            let dir = kept.clone();
            move |s: &mut Server, path: &Path| s.saves(&dir, 1 << 30, vec![files.unwrap_or(path.to_path_buf())])
        };
        let s = small.starts(twin, keeps(None));
        let (a, b) = (long("A", 2150), long("B", 2250));
        let one = hears_chat(&s, "a", &a, 20);
        let first = hears_chat(&s, "b", &b, 20);
        let on = a.clone() + &goes_on(&one, "And then?");
        let two = hears_chat(&s, "a", &on, 20); // parked meanwhile
        assert_eq!(two.tokens[1], one.held());
        hears_chat(&s, "c", &user("Something short."), 4);
        assert!(["a", "b"].iter().all(|id| kept.join(id).join("index").is_file()) && !kept.join("c").exists());

        // The same requests by an engine started anew, in another order.
        let s = small.starts(twin, keeps(None));
        let more = b.clone() + &goes_on(&first, "Why?");
        let after = hears_chat(&s, "b", &more, 20);
        assert_eq!(after.tokens[1], first.held(), "{after:?}");
        small.holds_its_own_text();
        let last = hears_chat(&s, "a", &(on.clone() + &goes_on(&two, "Is that all?")), 20);
        assert_eq!(last.tokens[1], two.held(), "{last:?}");
        small.holds_its_own_text();

        // And by a third: the last question put otherwise, after which the reply to the first is still the chat's.
        let s = small.starts(twin, keeps(None));
        let other = hears_chat(&s, "a", &(a.clone() + &goes_on(&one, "But why?")), 20);
        assert!(other.tokens[1] > 2048 && other.tokens[1] <= one.held() + 8, "{other:?}");
        small.holds_its_own_text();

        // Another model's files, the same layout: nothing is taken back, and the chat stays.
        let stranger = small.path.with_file_name("stranger.gguf");
        std::fs::write(&stranger, "another model").unwrap();
        let s = small.starts(twin, keeps(Some(stranger)));
        assert_eq!(hears_chat(&s, "b", &more, 4).tokens[1], 0);
        assert!(kept.join("b").join("index").is_file());

        // Files cut short: the prompt is read, and the reply is the same. (Its index is whole, by which the reply before it is
        // rendered as it was written.)
        let whole: Vec<(PathBuf, Vec<u8>)> = std::fs::read_dir(kept.join("b")).unwrap().map(|e| e.unwrap().path()).map(|p| (p.clone(), std::fs::read(p).unwrap())).collect();
        for name in ["rows", "state"] {
            for (file, bytes) in &whole {
                let cut = file.file_name().unwrap().to_str().unwrap().starts_with(name);
                std::fs::write(file, if cut { &bytes[..4096] } else { &bytes[..] }).unwrap();
            }
            let s = small.starts(twin, keeps(None));
            let again = hears_chat(&s, "b", &more, 20);
            assert_eq!((again.tokens[1], &again.text, &again.reasoning), (0, &after.text, &after.reasoning), "{name}");
            hears_chat(&s, "c", &user("Something short."), 4); // which keeps the chat anew
            assert!(kept.join("b").join("index").is_file());
        }
        // A chat deleted while none is kept any more: what was kept of it goes too, and only that.
        let s = small.starts(twin, keeps(None));
        assert_eq!((s.post("/keyhole/saved", r#"{"gb": 0}"#).status, s.post("/keyhole/forget", r#"{"chat": "b"}"#).status), (200, 200));
        assert!(!kept.join("b").exists() && kept.join("a").join("index").is_file());
        told.push([one, first, two, after, last, other]);
    }
    assert!(told.windows(2).all(|w| w[0] == w[1]), "{told:?}");
}

/// Numbers below what is asked for, the same at every run.
fn drawn(mut seed: u64) -> impl FnMut(usize) -> usize {
    move |below| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % below
    }
}

fn copied(from: &Path, to: &Path) {
    let _ = std::fs::remove_dir_all(to);
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap().map(|e| e.unwrap()) {
        let to = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() { copied(&entry.path(), &to) } else { _ = std::fs::copy(entry.path(), to).unwrap() }
    }
}

/// A chat that grows and goes back while its saves give way to requests, each at another chunk: whatever the drive has at any of these
/// moments, an engine started on it takes back a text of the chat's own or none, and goes on from there with the bits of a text read
/// at once.
#[test]
fn saves_that_give_way() {
    let twin = ways().pop().expect("the twin at least");
    {
        let path = testfile::dir(&format!("served-hurry-{twin}")).join("small.gguf");
        let (kept, image) = (testfile::dir(&format!("served-hurry-chats-{twin}")), testfile::dir(&format!("served-hurry-image-{twin}")));
        tiny::write_of(&path, VOCAB as u64, 40, 7);
        const LONG: usize = 6000;
        let starts = |dir: &Path, ctx: usize| {
            let mut s = Server::new(Box::new(opened(&path, twin, ctx)), &head(), Format::Mistral, "small".into());
            s.saves(dir, 1 << 30, vec![path.clone()]);
            s
        };
        let mut any = drawn(11);
        let mut right = opened(&path, twin, LONG);
        let mut s = starts(&kept, LONG);
        let (mut gave, mut whole, mut taken) = (0, 0, [0; 2]);
        for turn in 0..14 {
            // Another ending from some place on, or more of the same.
            let part = if any(4) == 0 || s.held.len() > LONG - 200 { any(s.held.len() + 1) } else { s.held.len() };
            let more = [any(60), any(900), any(2500), 2100][any(4)].min((LONG - 100).saturating_sub(part));
            let text: Vec<u32> = s.held[..part].iter().copied().chain((0..=more).map(|_| 1000 + any(300) as u32)).collect();
            s.claim(Some("a"));
            let from = s.m.rewind(part);
            if any(2) == 0 && text.len() > from + 40 {
                s.m.batch(&text[from..from + 20]).unwrap();
                s.m.pin(Stay::Asked);
            }
            let from = s.m.pos();
            s.m.batch(&text[from..]).unwrap();
            s.held = text;
            let left = std::cell::Cell::new(any(5));
            let said = s.save(&|| left.replace(left.get().saturating_sub(1)) == 0);
            let gives = said.as_ref().is_some_and(|said| said.contains("gave way"));
            assert!(said.iter().all(|said| gives || said.contains("kept on the drive:")), "turn {turn}: {said:?}");
            gave += gives as usize;
            whole += (said.is_some() && !gives) as usize;
            // The engine ends here without a word.
            if any(2) == 0 {
                copied(&kept, &image);
                let mut later = starts(&image, [LONG, 4096, 6400][any(3)]);
                let shared = [s.held.len(), any(s.held.len())][any(2)].min(later.m.ctx() - 20);
                let prompt: Vec<u32> = s.held[..shared].iter().copied().chain((0..8).map(|i| 1001 + i)).collect();
                let said = later.fetch(&prompt, &[], 0).unwrap();
                assert!(said.as_ref().is_none_or(|said| said.contains("taken back")), "turn {turn}: {said:?}");
                taken[said.is_some() as usize] += 1;
                let pos = later.m.pos();
                assert!(pos == later.held.len() && prompt.starts_with(&later.held), "turn {turn}");
                right.rewind(0);
                let want = right.batch(&prompt, crate::nemo::plan::Rows::Last).unwrap();
                let got = later.m.batch(&prompt[pos..]).unwrap();
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "turn {turn}: on from {pos} of {}", prompt.len());
                // The engine that was not ended goes on, or the later one does in its place.
                if any(3) == 0 {
                    s = starts(&kept, LONG);
                    let held = prompt[..shared].to_vec();
                    s.claim(Some("a"));
                    if held.len() > 1 {
                        s.fetch(&held, &[], 0).unwrap();
                        let pos = s.m.pos();
                        s.m.batch(&held[pos..]).unwrap();
                        s.held = held;
                    }
                }
            }
        }
        assert!(gave > 2 && whole > 2 && taken[1] > 2, "{gave} gave way, {whole} were whole, {taken:?} not taken back and taken back");
    }
}

/// Chats and conversations without a name in any order: gone on with, asked again, changed in an earlier place, left by their client,
/// broken off by the drive, deleted, kept no longer and kept again, their files cut or gone, the engine started anew with another
/// context. Every token that the context then holds is the likeliest behind those before it.
#[test]
fn chats_in_any_order() {
    use std::io::Read;
    let twin = ways().pop().expect("the twin at least");
    {
        let path = testfile::dir(&format!("served-order-{twin}")).join("small.gguf");
        let kept = testfile::dir(&format!("served-order-chats-{twin}"));
        tiny::write_of(&path, VOCAB as u64, 40, 7);
        let mut small = Small { path, ctx: 4096, seen: Default::default() };
        let keeps = || {
            let dir = kept.clone();
            move |s: &mut Server, path: &Path| s.saves(&dir, 1 << 30, vec![path.to_path_buf()])
        };
        let mut s = small.starts(twin, keeps());
        let mut any = drawn(31);
        let same = "of this and that, ".repeat(66);
        let open = |any: &mut dyn FnMut(usize) -> usize| user(&format!("{same}{}: {}", ["One", "Two", "Three"][any(3)], "and more of it, ".repeat(any(90))));
        let mut chats: [(String, Option<Heard>); 4] = Default::default();
        let mut did = std::collections::BTreeMap::<&str, usize>::new();
        for _ in 0..14 {
            let (i, limit) = (any(4), 4 + any(30));
            let named = ["a", "b", "c", ""][i];
            match any(12) {
                0 => {
                    small.ctx = [3072, 4096, 5120][any(3)];
                    s = small.starts(twin, keeps());
                    *did.entry("start").or_default() += 1;
                }
                1 => {
                    assert_eq!(s.post("/keyhole/saved", &format!(r#"{{"gb": {}}}"#, any(2))).status, 200);
                    *did.entry("switch").or_default() += 1;
                }
                2 if i < 3 => {
                    assert_eq!(s.post("/keyhole/forget", &format!(r#"{{"chat": "{named}"}}"#)).status, 200);
                    assert!(!kept.join(named).exists());
                    *did.entry("forget").or_default() += 1;
                }
                3 if kept.join(named).is_dir() && i < 3 => {
                    let files: Vec<PathBuf> = std::fs::read_dir(kept.join(named)).unwrap().map(|e| e.unwrap().path()).collect();
                    let file = &files[any(files.len())];
                    match any(2) {
                        0 => std::fs::remove_file(file).unwrap(),
                        _ => std::fs::OpenOptions::new().write(true).open(file).unwrap().set_len(any(5000) as u64).unwrap(),
                    }
                    *did.entry("harm").or_default() += 1;
                }
                _ => {}
            }
            let (told, last) = chats[i].clone();
            let long = last.as_ref().is_some_and(|h| h.held() > small.ctx - 900);
            let messages = match (any(6), &last) {
                (0..=2, Some(h)) if !long => told + &goes_on(h, ["And?", "What then follows from all of that?"][any(2)]),
                (3, Some(h)) if h.held() < small.ctx - 60 => told,
                (4, Some(_)) => {
                    let ends = told.rfind(r#"{"role": "user""#).unwrap();
                    if ends == 0 { open(&mut any) } else { told[..ends].to_string() + &user("But why?") }
                }
                _ => open(&mut any),
            };
            let name = if i < 3 { format!(r#", "keyhole_chat": "{named}""#) } else { String::new() };
            let body = format!(r#"{{"messages": [{messages}], "stream": true, "temperature": 0, "max_tokens": {limit}{name}}}"#);
            match any(8) {
                0 => {
                    s.send("/v1/chat/completions", &body).take(any(4000) as u64).read_to_end(&mut vec![]).unwrap();
                    *did.entry("left").or_default() += 1;
                }
                1 => {
                    small.seen.lock().unwrap().breaks = Some(1 + any(limit));
                    s.post("/v1/chat/completions", &body);
                    *did.entry("broken").or_default() += small.seen.lock().unwrap().breaks.take().is_none() as usize;
                }
                _ => {
                    let h = s.hears(By::Chat, true, &messages, &format!(r#"{name}, "temperature": 0, "max_tokens": {limit}"#));
                    *did.entry(if h.tokens[1] > 2048 { "far" } else { "near" }).or_default() += 1;
                    chats[i] = (messages, Some(h));
                    small.checks();
                }
            }
        }
        assert!(["far", "near"].iter().all(|what| did.contains_key(what)) && did.len() > 4, "{did:?}");
    }
}
