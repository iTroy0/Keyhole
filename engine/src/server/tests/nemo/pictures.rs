//! Pictures through the whole server: a made-up picture file for the small model, whose encoder runs by its kernels' twins. What a
//! context holds after a request is held against the text read at once from nothing with the pictures that the test says stand in
//! it, encoded on their own.

use super::*;
use crate::mistral::{IMG, PICTURE};
use crate::model::Picture;
use crate::pixtral;
use crate::server::pictures::{look, tests::base64_of};
use crate::vision::{Kind, tests::png};
use std::rc::Rc;

/// The most tokens of a picture, and so of all that go through the encoder at once.
const CAP: usize = 64;
const WAYS: [(By, bool); 4] = [(By::Chat, false), (By::Chat, true), (By::Messages, false), (By::Messages, true)];

/// A picture file of w x h pixels of the colours that `seed` gives.
fn board(w: usize, h: usize, seed: u64) -> Vec<u8> {
    let pixels: Vec<u8> = (0..w * h).flat_map(|i| [i % w / 7, i / w / 7, 3].map(|n| (seed.wrapping_mul(2 * n as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8)).collect();
    png(w, h, 3, &pixels)
}

/// A picture's part of a request, as either API has it, and what a person says with `*` for the next of `files`.
fn part(by: By, file: &[u8]) -> String {
    match by {
        By::Chat => format!(r#"{{"type": "image_url", "image_url": {{"url": "data:image/png;base64,{}"}}}}"#, base64_of(file)),
        By::Messages => format!(r#"{{"type": "image", "source": {{"type": "base64", "media_type": "image/png", "data": "{}"}}}}"#, base64_of(file)),
    }
}

fn parts(by: By, said: &str, files: &[&[u8]]) -> String {
    let mut files = files.iter();
    let words = |text: &str| (!text.is_empty()).then(|| format!(r#"{{"type": "text", "text": "{text}"}}"#));
    let mut out: Vec<String> = vec![];
    for (i, text) in said.split('*').enumerate() {
        out.extend((i > 0).then(|| part(by, files.next().expect("a picture for each mark"))));
        out.extend(words(text));
    }
    format!("[{}]", out.join(", "))
}

fn shows(by: By, said: &str, files: &[&[u8]]) -> String {
    format!(r#"{{"role": "user", "content": {}}}"#, parts(by, said, files))
}

/// A call of the assistant's, and its result.
fn called(by: By, said: &str, files: &[&[u8]]) -> String {
    let result = parts(by, said, files);
    match by {
        By::Chat => format!(r#", {{"role": "assistant", "content": "", "tool_calls": [{{"id": "a", "type": "function", "function": {{"name": "Look", "arguments": "{{}}"}}}}]}}, {{"role": "tool", "tool_call_id": "a", "content": {result}}}"#),
        By::Messages => format!(r#", {{"role": "assistant", "content": [{{"type": "tool_use", "id": "a", "name": "Look", "input": {{}}}}]}}, {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "a", "content": {result}}}]}}"#),
    }
}

/// A question longer than what a chat has to be to be kept, behind `mark`.
fn long_behind(mark: &str) -> String {
    format!("{mark}And {}?", "of this and that, ".repeat(125))
}

fn asks(s: &Served, by: By, stream: bool, messages: &str, limit: usize) -> Heard {
    s.hears(by, stream, messages, &format!(r#", "temperature": 0, "max_tokens": {limit}"#))
}

impl Small {
    fn eyes(&self) -> PathBuf {
        self.path.with_file_name("eyes.gguf")
    }

    /// `Small`, not yet served, and its picture file.
    fn seeing(name: &str, ctx: usize) -> Small {
        let path = testfile::dir(&format!("served-sees-{name}")).join("small.gguf");
        tiny::write_of(&path, VOCAB as u64, 40, 7);
        let small = Small { path, ctx, seen: Default::default() };
        pixtral::tiny::write(&small.eyes(), 256);
        std::fs::copy(small.eyes(), small.path.with_file_name("own.gguf")).unwrap();
        small
    }

    /// A server that sees, by the twins.
    fn starts_seeing(&self, cap: usize, set: impl FnOnce(&mut Server, &Path) + Send + 'static) -> Served {
        let eyes = self.eyes();
        self.starts(true, move |s, path| {
            assert_eq!(s.sees(&eyes, Some(cap)).unwrap(), cap);
            set(s, path)
        })
    }

    /// The server itself, for a test that asks it without a client.
    fn direct(&self, cap: usize) -> Server {
        let mut server = Server::new(Box::new(opened(&self.path, true, self.ctx)), &head(), Format::Mistral, "small".into());
        server.sees(&self.eyes(), Some(cap)).unwrap();
        server
    }

    /// The picture file cut short behind its header, or whole again.
    fn cuts(&self, short: bool) {
        let whole = std::fs::read(self.path.with_file_name("own.gguf")).unwrap();
        let from = gguf::read(&self.path.with_file_name("own.gguf")).unwrap().tensors.values().map(|t| t.offset).min().unwrap() as usize;
        let mut file = std::fs::OpenOptions::new().write(true).open(self.eyes()).unwrap();
        file.set_len(from as u64).unwrap();
        if !short {
            file.seek(io::SeekFrom::Start(from as u64)).unwrap();
            file.write_all(&whole[from..]).unwrap();
        }
    }

    /// These pictures at the marks of `text`, encoded one by one.
    fn shown(&self, text: &[u32], files: &[&[u8]], cap: usize) -> Vec<Picture> {
        let (mut encoder, mut at) = (pixtral::Vision::open(&self.path.with_file_name("own.gguf"), None, cap).unwrap(), 0);
        let pictures = files.iter().map(|file| {
            let (grid, held) = Kind::Pixtral.hold(file, cap).unwrap();
            at += text[at..].iter().position(|&t| t == IMG).expect("a picture's marks");
            let rows = encoder.encode(None, &[(grid, &held)]).unwrap().0.remove(0);
            let picture = Picture { at, nx: grid[0], ny: grid[1], rows: Rc::new(rows) };
            assert!(PICTURE.tokens(grid).eq(text[at..at + PICTURE.places(grid)].iter().copied()));
            at += PICTURE.places(grid);
            picture
        });
        let pictures = pictures.collect();
        assert!(!text[at..].contains(&IMG), "no more pictures than {}", files.len());
        pictures
    }

    /// `checks` of a context that holds these pictures.
    fn holds(&self, files: &[&[u8]]) {
        let pictures = self.shown(&self.seen.lock().unwrap().held, files, CAP);
        self.checks_with(pictures);
    }

    /// Where the first picture of the context stands.
    fn at(&self) -> usize {
        self.seen.lock().unwrap().held.iter().position(|&t| t == IMG).unwrap()
    }
}

/// A picture of a user's and one of a tool's by both APIs, streamed or not: one text, whose tokens a count says before.
#[test]
fn a_picture_by_every_way() {
    let small = Small::seeing("ways", CTX);
    let s = small.starts_seeing(CAP, |_, _| ());
    let (a, b) = (board(84, 56, 1), board(130, 30, 2));
    for by in [By::Chat, By::Messages] {
        let one = shows(by, "What is it?*", &[&a]);
        let on = one.clone() + &called(by, "Seen:*", &[&b]);
        for (messages, files) in [(&one, &[&a[..]][..]), (&on, &[&a[..], &b[..]])] {
            let [whole, streamed] = [false, true].map(|stream| {
                let h = asks(&s, by, stream, messages, 16);
                small.holds(files);
                h
            });
            assert_eq!((&whole.text, &whole.reasoning, whole.tokens[0]), (&streamed.text, &streamed.reasoning, streamed.tokens[0]));
            if by == By::Messages {
                let counted = s.post("/v1/messages/count_tokens", &format!(r#"{{"messages": [{messages}]}}"#));
                assert_eq!(counted.get("input_tokens"), whole.tokens[0].to_string());
            }
        }
        // The lone picture stands in front of the words, and three rows of the result's picture are two.
        let at = small.at();
        assert_eq!(small.seen.lock().unwrap().held[at - 1], crate::mistral::INST);
    }
}

/// What `Server::see` gives for a request whose client goes once it was asked for `leaves` times, how often it was, and the prompt.
#[allow(clippy::type_complexity)]
fn sees(server: &mut Server, request: &str, leaves: usize) -> (Result<(Vec<Picture>, Vec<(usize, u64)>), Option<String>>, usize, Vec<u32>) {
    let mut body = Json::parse(request).unwrap();
    let looks = look(server.eyes.as_ref(), &mut body, &|| false).unwrap();
    let prompt = super::super::super::prompt(&server.tok, Format::Mistral, &body, &mut |_, _| None, 0).unwrap().0;
    let asked = std::cell::Cell::new(0);
    let gone = || {
        asked.set(asked.get() + 1);
        asked.get() > leaves
    };
    (server.see("a test", &gone, looks, &prompt), asked.get(), prompt)
}

/// The same picture again is not encoded again, which a file cut short shows; another of its size at its place is read from there on.
/// In the context, parked, and kept on the drive.
#[test]
fn another_picture_of_the_same_size() {
    let small = Small::seeing("another", 4096);
    let kept = testfile::dir("served-sees-another-chats");
    let saves = |kept: &Path| {
        let dir = kept.to_path_buf();
        move |s: &mut Server, path: &Path| s.saves(&dir, 1 << 30, vec![path.to_path_buf()])
    };
    let s = small.starts_seeing(CAP, saves(&kept));
    let [a, b] = [1, 2].map(|seed| board(84, 56, seed));
    let words = long_behind("*");
    let ask = |file: &[u8]| shows(By::Chat, &words, &[file]);
    let one = hears_chat(&s, "a", &ask(&a), 12);
    small.holds(&[&a]);
    let at = small.at();
    small.cuts(true);
    let on = ask(&a) + &goes_on(&one, "And then?");
    let two = hears_chat(&s, "a", &on, 12);
    assert_eq!(two.tokens[1], one.held(), "{two:?}");
    small.holds(&[&a]);
    small.cuts(false);

    // In the context.
    let other = hears_chat(&s, "b", &ask(&b), 12);
    assert!(other.tokens[1] <= at && other.tokens[0] == one.tokens[0], "{other:?}, the picture at {at}");
    small.holds(&[&b]);
    // The first conversation was parked meanwhile, and the second now is.
    let back = hears_chat(&s, "a", &(on.clone() + &goes_on(&two, "Go on.")), 12);
    assert_eq!(back.tokens[1], two.held(), "{back:?}");
    small.holds(&[&a]);
    hears(&s, true, &user("Else."), 4); // which keeps the chats

    // Kept on the drive, by an engine started anew.
    let s = small.starts_seeing(CAP, saves(&kept));
    let c = board(84, 56, 3);
    let last = hears_chat(&s, "c", &ask(&c), 12);
    assert!(last.tokens[1] <= at, "{last:?}, the picture at {at}");
    small.holds(&[&c]);
}

/// A chat that is kept with a picture and opened with less room for one: the picture is another then, whatever its first tokens are.
#[test]
fn the_same_file_under_another_cap() {
    let small = Small::seeing("caps", 4096);
    let kept = testfile::dir("served-sees-caps-chats");
    let starts = |cap: usize| {
        let dir = kept.clone();
        small.starts_seeing(cap, move |s, path| s.saves(&dir, 1 << 30, vec![path.to_path_buf()]))
    };
    let a = board(28, 300, 1); // one token across: 11 down, or 4
    let asked = shows(By::Chat, &long_behind("*"), &[&a]);
    let s = starts(CAP);
    let one = hears_chat(&s, "a", &asked, 12);
    let at = small.at();
    let two = hears_chat(&s, "a", &(asked.clone() + &goes_on(&one, "And then?")), 12);
    hears(&s, true, &user("Else."), 4);
    let on = asked.clone() + &goes_on(&one, "And then?") + &goes_on(&two, "Go on.");
    let same = hears_chat(&starts(CAP), "a", &on, 12);
    assert_eq!(same.tokens[1], two.held(), "{same:?}");
    let other = hears_chat(&starts(4), "a", &on, 12);
    assert!(other.tokens[1] <= at && other.tokens[0] < same.tokens[0], "{other:?}, the picture at {at}");
    let pictures = small.shown(&small.seen.lock().unwrap().held, &[&a], 4);
    small.checks_with(pictures);

    // No place inside a picture is kept here, so that alone does not show it: the number by which a chat knows the picture is another.
    let known = |cap: usize| {
        let (seen, ..) = sees(&mut small.direct(cap), &format!(r#"{{"messages": [{asked}]}}"#), usize::MAX);
        seen.unwrap().1[0]
    };
    assert!(known(CAP) == known(CAP) && known(CAP).0 == known(4).0 && known(CAP).1 != known(4).1);
}

/// Pictures that are none, or odd: a file that is no picture is a line of text, a strip is as long as it is, and a transparent
/// picture is what it is on white.
#[test]
fn odd_pictures() {
    let small = Small::seeing("odd", CTX);
    let s = small.starts_seeing(CAP, |_, _| ());
    let strip = board(1, 4000, 5);
    let h = asks(&s, By::Chat, true, &shows(By::Chat, "*Long?", &[&strip]), 8);
    small.holds(&[&strip]);
    assert_eq!(small.seen.lock().unwrap().held.iter().filter(|&&t| t == IMG).count(), 55, "{h:?}");
    let broken = b"\x89PNG\r\n\x1a\nand no picture";
    let h = asks(&s, By::Chat, true, &shows(By::Chat, "*What?", &[broken]), 8);
    small.holds(&[]);
    let said = asks(&s, By::Chat, true, &user("[a picture was here; it could not be read]What?"), 8);
    assert_eq!((h.tokens[0], h.text, h.reasoning), (said.tokens[0], said.text, said.reasoning));
    let clear: Vec<u8> = (0..60 * 40).flat_map(|i| if i % 60 < 30 { [9, 9, 9, 0] } else { [200, 30, 30, 255] }).collect();
    let white: Vec<u8> = (0..60 * 40).flat_map(|i| if i % 60 < 30 { [255; 3] } else { [200, 30, 30] }).collect();
    asks(&s, By::Chat, true, &shows(By::Chat, "*What?", &[&png(60, 40, 4, &clear)]), 8);
    small.holds(&[&png(60, 40, 3, &white)]);
}

/// The picture file cannot be read: the request is refused in words and the context stays, and the same request is answered once it
/// can be. Where a read turns out to begin before the picture only as it begins, the reply fails, and the next does not.
#[test]
fn a_picture_file_that_cannot_be_read() {
    let small = Small::seeing("fails", 4096);
    let kept = testfile::dir("served-sees-fails-chats");
    let dir = kept.clone();
    let saves = move |s: &mut Server, path: &Path| s.saves(&dir, 1 << 30, vec![path.to_path_buf()]);
    let s = small.starts_seeing(CAP, saves.clone());
    let one = hears(&s, true, &user("What if the drive gives nothing?"), 12);
    let first = user("What if the drive gives nothing?") + &goes_on(&one, "Then?");
    let a = board(84, 56, 1);
    let body = |by: By, stream: bool| format!(r#"{{"messages": [{}], "stream": {stream}, "max_tokens": 9}}"#, shows(by, "What is it?*", &[&a]));
    small.cuts(true);
    for (by, stream) in WAYS {
        let said = s.post(if by == By::Chat { "/v1/chat/completions" } else { "/v1/messages" }, &body(by, stream));
        assert!(said.status == 400 && said.whole && said.body.contains("the vision part could not"), "{said:?}");
    }
    assert_eq!(hears(&s, true, &first, 12).tokens[1], one.held(), "the context stayed");
    small.cuts(false);
    asks(&s, By::Chat, true, &shows(By::Chat, "What is it?*", &[&a]), 9);
    small.holds(&[&a]);

    let asked = shows(By::Chat, &long_behind("*"), &[&a]);
    let one = hears_chat(&s, "a", &asked, 12);
    hears_chat(&s, "b", &user("Something short."), 4);
    let on = asked + &goes_on(&one, "And then?");
    for file in std::fs::read_dir(kept.join("a")).unwrap().map(|e| e.unwrap().path()) {
        if !file.ends_with("index") {
            std::fs::OpenOptions::new().write(true).open(&file).unwrap().set_len(4096).unwrap();
        }
    }
    let s = small.starts_seeing(CAP, saves);
    small.cuts(true);
    let said = s.post("/v1/chat/completions", &format!(r#"{{"messages": [{on}], "keyhole_chat": "a", "temperature": 0, "max_tokens": 12}}"#));
    assert!(said.status == 500 && said.body.contains("the vision part could not"), "{said:?}");
    small.cuts(false);
    let after = hears_chat(&s, "a", &on, 12);
    assert_eq!(after.tokens[1], 0);
    small.holds(&[&a]);
}

/// Rows past what is kept from one request to the next: those of the earliest pictures go, and a question put in an earlier place has
/// them made again.
#[test]
fn rows_that_are_let_go() {
    let small = Small::seeing("bound", CTX);
    let one = 4 * 256 * PICTURE.rows([3, 2]);
    let s = small.starts_seeing(CAP, move |s, _| s.eyes.as_mut().unwrap().most = 2 * one);
    let files: Vec<Vec<u8>> = (1..5).map(|seed| board(84, 56, seed)).collect();
    let first = shows(By::Chat, "*What?", &[&files[0]]);
    let (mut messages, mut last) = (first.clone(), hears(&s, true, &first, 6));
    for n in 1..4 {
        messages += &goes_on(&last, "Next:");
        messages += &format!(", {}", shows(By::Chat, "*And?", &[&files[n]]));
        last = hears(&s, true, &messages, 6);
        let shown: Vec<usize> = small.seen.lock().unwrap().shown.iter().map(|p| 4 * p.1).collect();
        let kept = (n + 1).min(2);
        assert_eq!(shown, [vec![0; n + 1 - kept], vec![one; kept]].concat(), "of {} pictures", n + 1);
        small.holds(&files[..=n].iter().map(Vec::as_slice).collect::<Vec<_>>());
    }
    let begins = hears(&s, true, &shows(By::Chat, "*What else?", &[&files[0]]), 6);
    assert!(begins.tokens[1] < small.at() + 7, "{begins:?}");
    small.holds(&[&files[0]]);
}

/// A PC whose RAM is never enough: the experts lend a quarter of theirs for each new picture and have it again before the prompt is read,
/// with the texts that they give in any case; and nothing is lent for a picture that has its rows.
#[test]
fn the_experts_lend_ram_for_a_picture() {
    let small = Small::seeing("lent", CTX);
    let s = small.starts_seeing(CAP, |s, _| s.eyes.as_mut().unwrap().free = [u64::MAX / 2, 0]);
    let files: Vec<Vec<u8>> = (1..4).map(|seed| board(84, 56, seed)).collect();
    let first = shows(By::Chat, "*What?", &[&files[0]]);
    let (mut messages, mut last) = (first.clone(), hears(&s, true, &first, 6));
    let one = small.seen.lock().unwrap().lent;
    assert!(one[0] > 0 && one[1] == 0, "{one:?}");
    for n in 1..3 {
        messages += &goes_on(&last, "Next:");
        messages += &format!(", {}", shows(By::Chat, "*And?", &[&files[n]]));
        last = hears(&s, true, &messages, 6);
        assert_eq!(small.seen.lock().unwrap().lent, [(n as u64 + 1) * one[0], 0]);
        small.holds(&files[..=n].iter().map(Vec::as_slice).collect::<Vec<_>>());
    }
    messages += &goes_on(&last, "And without one?");
    hears(&s, true, &messages, 6);
    assert_eq!(small.seen.lock().unwrap().lent, [3 * one[0], 0]);
}

/// Twenty new pictures in one request go through the encoder in as few passes as they fit, and before each the client is asked for:
/// one that has gone ends it there, and what is done is kept for the same request sent again. (On the server's own parts, where the
/// test can say when the client goes.)
#[test]
fn a_client_gone_between_two_passes() {
    let small = Small::seeing("many", CTX);
    let mut server = small.direct(CAP);
    let files: Vec<Vec<u8>> = (0..20).map(|seed| board(84, 56, seed + 1)).collect();
    let files: Vec<&[u8]> = files.iter().map(Vec::as_slice).collect();
    let request = format!(r#"{{"messages": [{}]}}"#, shows(By::Chat, &"*".repeat(20), &files));
    // Six tokens each: ten of them fit 64.
    let (seen, asked, _) = sees(&mut server, &request, 1);
    assert!(matches!(seen, Err(None)) && asked == 2);
    let (seen, asked, prompt) = sees(&mut server, &request, 9);
    assert_eq!(asked, 1, "the first ten were done");
    let want = small.shown(&prompt, &files, CAP);
    for (p, want) in seen.unwrap().0.iter().zip(&want) {
        assert!(p.at == want.at && p.rows == want.rows, "the picture at {}", want.at);
    }
}

/// A prompt stopped inside a picture, wherever, and read on from there.
#[test]
fn a_prompt_stopped_inside_a_picture() {
    use super::super::super::request::feed;
    let small = Small::seeing("stopped", CTX);
    let a = board(400, 300, 1);
    let grid = Kind::Pixtral.hold(&a, CAP).unwrap().0;
    let text: Vec<u32> = (0..100).map(|i| 1000 + i * i * 7 % (VOCAB as u32 - 1000)).collect();
    let text = [&text[..30], &PICTURE.tokens(grid).collect::<Vec<_>>(), &text[30..]].concat();
    let pictures = small.shown(&text, &[&a], CAP);
    let stays = [(20, Stay::Start), (0, Stay::Edge), (0, Stay::Branch), (0, Stay::Asked)];
    let reads = |m: &mut Nemo, from: usize, pieces: usize| {
        let mut asked = 0;
        Model::see(m, pictures.clone());
        feed(m, &text[from..], if from == 0 { stays } else { stays.map(|s| (0, s.1)) }, &mut |_, read| {
            asked += read as usize;
            asked < pieces
        }).unwrap()
    };
    let (all, whole) = reads(&mut opened(&small.path, true, CTX), 0, usize::MAX);
    assert_eq!(all, text.len());
    for pieces in 1..3 {
        let mut m = opened(&small.path, true, CTX);
        let (run, logits) = reads(&mut m, 0, pieces);
        assert!(logits.is_empty() && m.pos() == run && (30..30 + PICTURE.rows(grid)).contains(&run) == (pieces == 2), "stopped at {run}");
        let (rest, logits) = reads(&mut m, run, usize::MAX);
        assert!(run + rest == all && logits.iter().zip(&whole).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

/// Conversations with pictures of one size in turns, beside the drafting head: words go on, a question is put again with another picture in
/// the place of its own, another stands in for one asked earlier, the engine is started anew, with less room for a picture and with more;
/// and of the rows hardly any stay. Whatever came before, the context holds the pictures it was sent.
#[test]
fn pictures_in_turns() {
    let small = Small::seeing("turns", 4096);
    tiny::write_head(&small.path.with_file_name("head.gguf"), VOCAB as u64, 40, 7);
    let kept = testfile::dir("served-sees-turns-chats");
    let starts = |cap: usize, most: usize| {
        let dir = kept.clone();
        small.starts_seeing(cap, move |s, path| {
            s.eyes.as_mut().unwrap().most = most;
            s.saves(&dir, 1 << 30, vec![path.to_path_buf(), path.with_file_name("head.gguf")])
        })
    };
    let files: Vec<Vec<u8>> = (0..5).map(|n| if n < 4 { board(84, 56, n + 1) } else { board(28, 300, 9) }).collect();
    let mut state = 5u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut below = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 20) as usize % n
    };
    // A chat: each question, its pictures, and the reply.
    let mut chats: Vec<Vec<(String, Vec<usize>, Option<Heard>)>> = vec![vec![]; 3];
    let one = 4 * 256 * PICTURE.rows([3, 2]);
    let (mut cap, mut s) = (CAP, starts(CAP, one));
    for step in 0..12 {
        if below(7) == 0 {
            hears(&s, true, &user("Else."), 3); // which keeps the chats
            cap = [CAP, CAP, 4][below(3)];
            s = starts(cap, [one, 3 * one, 0][below(3)]);
        }
        let which = below(3);
        let chat = &mut chats[which];
        let what = below(5);
        if chat.len() > 1 && what == 0 {
            chat.truncate(1 + below(chat.len()));
        }
        if !chat.is_empty() && what < 2 {
            let last = chat.last_mut().unwrap();
            last.2 = None;
            last.1.iter_mut().for_each(|p| *p = below(4));
        } else if chat.len() == 5 {
            continue;
        } else {
            let pictures: Vec<usize> = (0..below(3)).map(|_| below(5)).collect();
            let marks = "*".repeat(pictures.len());
            let words = if chat.is_empty() { long_behind("").replace("And", &format!("{which} and")) } else { format!("Turn {}", chat.len()) };
            let said = [format!("{marks}{words}"), format!("{words}{marks}"), format!("{words}{marks}Behind.")][below(3)].clone();
            chat.push((said, pictures, None));
        }
        let mut messages = vec![];
        for (said, pictures, reply) in chat.iter() {
            messages.push(shows(By::Chat, said, &pictures.iter().map(|&p| &files[p][..]).collect::<Vec<_>>()));
            if let Some(h) = reply {
                messages.push(format!(r#"{{"role": "assistant", "reasoning_content": {}, "content": {}}}"#, Json::from(h.reasoning.as_str()), Json::from(h.text.as_str())));
            }
        }
        let heard = hears_chat(&s, ["a", "b", "c"][which], &messages.join(", "), 7);
        println!("step {step}: chat {which} of {} turns, cap {cap}, {:?} tokens", chat.len(), heard.tokens);
        chat.last_mut().unwrap().2 = Some(heard);
        let all: Vec<&[u8]> = chat.iter().flat_map(|t| &t.1).map(|&p| &files[p][..]).collect();
        let pictures = small.shown(&small.seen.lock().unwrap().held, &all, cap);
        small.checks_with(pictures);
    }
}
