//! Pictures in a request: looked at, sized, and seen with the model's vision part (`serve --vision`; the
//! documentation of `server.rs`).

use super::http::gone;
use super::park::available;
use super::request::{parse, Refused};
use super::Server;
use crate::json::Json;
use crate::model::Picture;
use crate::vision::{fnv, Kind, Marks, Vision};
use std::io;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

/// What the server sees pictures with (`Server::sees`): the model's vision part, opened when the first
/// picture comes that the server has no rows of and kept from then on (Qwen4's: 834 MB of RAM, and 224 MB of VRAM for
/// pictures of 1,024 tokens, where the launchers and the app leave 0.6 GB free; when it was let go after each
/// request, reading it again took 0.33 to 0.61 s a new picture); and the last request's pictures (`Seen`).
/// A client sends the whole conversation every time, so a picture is encoded once for as long as the
/// conversation holds it.
pub(super) struct Eyes {
    pub(super) file: PathBuf,
    pub(super) kind: Kind, // of the file
    pub(super) cap: usize, // tokens a picture is at most
    pub(super) seen: Vec<Seen>,
    pub(super) vision: Option<Vision>, // once a picture has needed it
    pub(super) most: usize, // bytes of rows kept from one request to the next (`Server::let_go`)
    /// The RAM that stays free beside a request's new rows while they are encoded: with less than the first the experts lend some of theirs
    /// (`Model::lend`), with less than the second even so the request is refused.
    pub(super) free: [u64; 2],
}

/// Bytes of rows that stay from one request to the next, of the pictures that can be encoded again: a picture of NemoChonk-Nano's
/// has 12 MB of them at 1,024 tokens, and thirty screenshots in a conversation 0.4 GB, on a PC whose RAM the experts fill.
const ROWS: usize = 256_000_000;

/// `Eyes::free`. On a PC of 32 GB whose experts have 21, 0.1 to 1 GB are free beside the usual programs.
const FREE: [u64; 2] = if cfg!(test) { [0; 2] } else { [600_000_000, crate::pixtral::LEAST_RAM] };

/// How often the experts are asked to lend more: other programs may take what they lend at once.
const ASKED: usize = 4;

/// Why the rows of `pictures` new pictures, of `need` bytes, are not made where `free` bytes of RAM are left; None: they are.
fn short(pictures: usize, need: u64, free: Option<u64>, spare: u64) -> Option<String> {
    let gb = |bytes: u64| bytes as f64 / 1e9;
    let free = free.filter(|&free| free < need.saturating_add(spare))?;
    Some(format!("the request's {pictures} new pictures take {:.2} GB of RAM and {:.1} GB have to stay free beside them, and the PC has {:.2} GB: send fewer at once, or close other programs", gb(need), gb(spare), gb(free)))
}

/// A picture of the last request: the hash of its bytes, its grid of tokens (nx, ny), and its rows, 4 bytes a number: 10 MB for a
/// picture of Qwen4's at the cap. One that no read has come to yet, since the context held it already when the server
/// first saw it (a chat taken back from the drive, saved.rs), has no rows, and what was kept of it (`Kind::hold`) in case one does.
/// Of NemoChonk-Nano's pictures that stays beside the rows too, since those may be let go of (`Server::let_go`).
pub(super) struct Seen {
    hash: u64,
    grid: [usize; 2],
    rows: Rc<Vec<f32>>,
    held: Option<Rc<Vec<u8>>>,
}

impl Seen {
    /// A picture by its hash and grid alone, as the checks and `picture_costs` have it: `look` asks for no more.
    pub(super) fn known(look: &Look) -> Seen {
        Seen { hash: look.hash, grid: look.grid, rows: Default::default(), held: None }
    }
}

impl Eyes {
    pub(super) fn new(file: PathBuf, kind: Kind, cap: usize) -> Eyes {
        Eyes { file, kind, cap, seen: vec![], vision: None, most: ROWS, free: FREE }
    }
}

/// A picture of a request, looked at (`look`): the hash of its bytes, its grid of tokens (nx, ny), and what is kept of it until it
/// is encoded (`Kind::hold`), if it is new to the server.
pub(super) struct Look {
    pub(super) hash: u64,
    pub(super) grid: [usize; 2],
    pub(super) held: Option<Vec<u8>>,
}

/// The member `look` writes into a picture's part of a request: its grid of tokens, [nx, ny], or [0, 0] for
/// one that could not be read. A client's own member of that name is taken out.
pub(super) const GRID: &str = "keyhole_grid";

/// The most pictures a request may hold where the server sees them. Each one new to the server is decoded (a
/// second or two for one of 100 megapixels) and held for the encoder (3 MB at 1,024 tokens at most) until the
/// prompt's pictures are encoded, and a body of 512 MB holds hundreds of thousands of small ones. 256 is a
/// context of 262,144 tokens full of pictures at their 1,024 tokens (`Kind::cap`), with no room for text.
pub(super) const MOST_PICTURES: usize = 256;

/// The refusal of a request with `count` pictures, more than `MOST_PICTURES`.
pub(super) fn too_many(count: usize) -> String {
    format!("a request may hold at most {MOST_PICTURES} pictures, and this one holds {count}")
}

/// Why `look` did not look at every picture of a request.
#[derive(Debug, PartialEq)]
pub(super) enum Unlooked {
    Many(usize), // more pictures than `MOST_PICTURES`, counted before any was decoded
    Gone,        // the client went away while they were decoded
}

/// The bytes of base64 text (RFC 4648, either alphabet), its padding and line breaks left out; None if
/// anything else is in it.
pub(super) fn base64(text: &str) -> Option<Vec<u8>> {
    let (mut out, mut bits, mut have) = (Vec::with_capacity(text.len() / 4 * 3), 0u32, 0);
    for c in text.bytes() {
        let six = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' => continue,
            _ => return None,
        };
        (bits, have) = (bits << 6 | six as u32, have + 6);
        if have >= 8 {
            have -= 8;
            out.push((bits >> have) as u8);
        }
    }
    Some(out)
}

/// The member `key` of an object, to change it.
pub(super) fn member<'a>(v: &'a mut Json, key: &str) -> Option<&'a mut Json> {
    match v {
        Json::Object(members) => members.iter_mut().rev().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// The base64 text of a picture's part of a request, whose bytes are the picture: the Messages API's
/// `source` of type base64, or chat completions' `image_url` when it is a `data:` URL. Any other URL is
/// not fetched: the server reads what a request holds and nothing else.
fn picture_text(part: &Json) -> Option<&str> {
    let source = part.get("source").filter(|s| s.get("type").and_then(Json::str) == Some("base64")).and_then(|s| s.get("data"));
    let url = part.get("image_url").map(|u| u.get("url").unwrap_or(u)).and_then(Json::str);
    match (source.and_then(Json::str), url) {
        (Some(data), _) => Some(data),
        (None, Some(url)) => Some(url.strip_prefix("data:")?.split_once(";base64,")?.1),
        _ => None,
    }
}

/// The hash of a picture's bytes (`Look::hash`, FNV-1a), of the base64 texts whose bytes the server
/// decoded lately: a conversation sends every picture it holds again with each request (sessions of 102
/// and 122 requests that held up to nine spent 26 and 44 ms on the mean before each read). `kbench
/// pictures 9` (three of the README's screenshots, a body of 4.33 MB): its pictures looked at by their
/// bytes 22.3 ms, by their texts 0.71. A text is known by its length and a hash of its words
/// (`quick`): the same text gives the same hash it gave before; another text could be taken for it only
/// where both 64-bit hashes and the lengths agree, as two pictures could where their bytes' hashes do.
/// The KNOWN last ones are kept. KEYHOLE_PICTURE_TEXTS=0: every picture decoded and hashed again.
static TEXTS: std::sync::Mutex<Vec<(usize, u64, u64)>> = std::sync::Mutex::new(Vec::new());
const KNOWN: usize = 256;

/// A hash of `text`'s bytes eight at a time (`TEXTS`).
fn quick(text: &str) -> u64 {
    let mut words = text.as_bytes().chunks_exact(8);
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().expect("eight bytes"))).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29);
    }
    for &b in words.remainder() {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29);
    }
    h
}

/// The hash of the picture whose base64 text is `text`, if the server has decoded that text lately.
fn known(text: &str) -> Option<u64> {
    if std::env::var("KEYHOLE_PICTURE_TEXTS").is_ok_and(|v| v == "0") {
        return None;
    }
    let key = (text.len(), quick(text));
    let texts = TEXTS.lock().ok()?;
    texts.iter().rev().find(|&&(n, q, _)| (n, q) == key).map(|&(_, _, hash)| hash)
}

/// `text`'s bytes hashed to `hash`, for the requests to come (`known`).
fn remember(text: &str, hash: u64) {
    if let Ok(mut texts) = TEXTS.lock() {
        let key = (text.len(), quick(text));
        texts.retain(|&(n, q, _)| (n, q) != key);
        if texts.len() >= KNOWN {
            texts.remove(0);
        }
        texts.push((key.0, key.1, hash));
    }
}

/// Every part of `content` (a message's, or that of a tool result among its parts) that is a picture, in the
/// order the prompt has them, to `each`.
fn pictures_in(content: &mut Json, each: &mut dyn FnMut(&mut Json)) {
    let Json::Array(parts) = content else { return };
    for part in parts {
        match part.get("type").and_then(Json::str) {
            Some("tool_result") => {
                if let Some(inner) = member(part, "content") {
                    pictures_in(inner, each);
                }
            }
            Some("image" | "image_url") => each(part),
            _ => {}
        }
    }
}

/// Looks at the pictures of a request before its prompt is rendered: writes into each picture's part of a
/// user's message or a tool's result its grid of tokens (`GRID`), from which the prompt has the picture's
/// tokens there (`content`, `qwen::render`), and returns them in the prompt's order. A picture the server
/// holds (`Eyes::seen`, by the hash of its bytes) is not decoded again; another is decoded from the
/// request's bytes, by Windows' decoder, and held as its encoder wants it, at most `Eyes::cap` tokens (`Kind::hold`: Qwen4's
/// resized at once to the size the encoder takes, so that a request's pictures are held at that size, never all at their own).
/// One that cannot be read (not base64, no format Windows decodes, for Qwen4 a strip so long that the size rule's smallest side
/// takes it past the cap) gets the grid [0, 0] and is a line of text, as every picture is without `eyes`: a request is not
/// refused for what a tool returned. A request with more than `MOST_PICTURES` pictures for `eyes` is: the
/// count, before any picture is decoded.
///
/// A picture is decoded once a request, by the hash of its bytes: its other copies in the request (a client that
/// sends one screenshot several times, or a conversation that holds it twice) take the first's grid and carry nothing
/// else, and `Server::see` encodes it once. Each copy was decoded, resized and encoded before. One that could not be
/// read is tried once too. Before each decode `gone` is asked whether the client has gone; if it has, no other picture
/// is decoded (`Unlooked::Gone`): a new picture of 100 megapixels took 0.21 s to decode with Windows' decoder, and its
/// resize is reckoned at 0.3 s more, so 256 of them would hold the model's thread for about two minutes.
pub(super) fn look(eyes: Option<&Eyes>, body: &mut Json, gone: &dyn Fn() -> bool) -> Result<Vec<Look>, Unlooked> {
    let mut looks = vec![];
    let Some(Json::Array(messages)) = member(body, "messages") else { return Ok(looks) };
    let sees = |m: &Json| eyes.filter(|_| matches!(m.get("role").and_then(Json::str), Some("user" | "tool")));
    let mut count = 0;
    for m in messages.iter_mut().filter(|m| sees(&**m).is_some()) {
        if let Some(content) = member(m, "content") {
            pictures_in(content, &mut |_| count += 1);
        }
    }
    if count > MOST_PICTURES {
        return Err(Unlooked::Many(count));
    }
    // The pictures this request decoded, by hash: each one's grid, or None where it could not be read.
    let (mut decoded, mut left): (Vec<(u64, Option<[usize; 2]>)>, bool) = (vec![], false);
    for m in messages {
        let sees = sees(&*m);
        let Some(content) = member(m, "content") else { continue };
        pictures_in(content, &mut |part| {
            let read = sees.and_then(|eyes| {
                let text = picture_text(part)?;
                // Its grid, where the server holds it or this request decoded it already; Some(None) if it could not be read.
                let had = |hash: u64| match eyes.seen.iter().find(|s| s.hash == hash) {
                    Some(s) => Some(Some(s.grid)),
                    None => decoded.iter().find(|(h, _)| *h == hash).map(|&(_, grid)| grid),
                };
                // By its text where the server has decoded that text before (`TEXTS`).
                if let Some((hash, grid)) = known(text).and_then(|hash| Some((hash, had(hash)?))) {
                    return Some(Look { hash, grid: grid?, held: None });
                }
                let bytes = base64(text)?;
                let hash = bytes.iter().copied().fold(0xcbf2_9ce4_8422_2325u64, fnv);
                remember(text, hash);
                if let Some(grid) = had(hash) {
                    return Some(Look { hash, grid: grid?, held: None });
                }
                left = left || gone();
                if left {
                    return None;
                }
                let held = eyes.kind.hold(&bytes, eyes.cap);
                decoded.push((hash, held.as_ref().map(|h| h.0)));
                let (grid, held) = held?;
                Some(Look { hash, grid, held: Some(held) })
            });
            let Json::Object(members) = part else { return };
            members.retain(|(k, _)| k != GRID);
            if sees.is_some() {
                let [nx, ny] = read.as_ref().map_or([0, 0], |l| l.grid);
                members.push((GRID.into(), Json::Array(vec![nx.into(), ny.into()])));
            }
            looks.extend(read);
        });
    }
    if left {
        return Err(Unlooked::Gone);
    }
    Ok(looks)
}

/// Where each picture of a request stands in its prompt: at the next of the picture's tokens (`Marks::token`), which nothing but a
/// picture puts there, the picture's own tokens stand by its grid (`Marks::tokens`), one picture behind another in order.
/// Anything else is refused: a prompt whose pictures are not the request's is not run.
pub(super) fn places(prompt: &[u32], marks: Marks, looks: &[Look]) -> Result<Vec<usize>, String> {
    let (mut at, mut starts) = (0, vec![]);
    let next = |at: usize| prompt[at..].iter().position(|&t| t == marks.token).map(|n| at + n);
    let refused = || format!("the prompt does not hold the request's pictures, {} of them, each of its size", looks.len());
    for l in looks {
        let from = next(at).ok_or_else(refused)?;
        at = from + marks.places(l.grid);
        // Without a mark behind it a picture ends where its token does.
        let ends = marks.end.is_some() || prompt.get(at) != Some(&marks.token);
        if !ends || !prompt.get(from..at).is_some_and(|there| marks.tokens(l.grid).eq(there.iter().copied())) {
            return Err(refused());
        }
        starts.push(from);
    }
    match next(at) {
        Some(_) => Err(refused()),
        None => Ok(starts),
    }
}

/// How many of a prompt's first tokens the context holds, of the `same` its tokens say: every picture of a
/// grid is the same tokens, so a picture of the prompt (place, hash) that the context holds another of, or
/// none, at its place (`held`) is where the prompt leaves the context.
pub(super) fn until(same: usize, pictures: &[(usize, u64)], held: &[(usize, u64)]) -> usize {
    pictures.iter().filter(|p| !held.contains(p)).map(|p| p.0).fold(same, usize::min)
}

impl Server {
    /// From now on the model sees the pictures of a request (`serve --vision FILE`): `file` is its vision
    /// part (the projector file), and a picture is `cap` tokens at most, or as many as the file's kind has it (`Kind::cap`); how
    /// many that are. Nothing of the file is read until a picture comes but its header, here, so that another file fails at the start.
    pub fn sees(&mut self, file: &Path, cap: Option<usize>) -> io::Result<usize> {
        let Some((d, token)) = self.m.pictures() else {
            return Err(io::Error::other(format!("{}: the model takes no pictures", file.display())));
        };
        let kind = self.format.sees_by(file, d)?;
        if self.format.marks(&self.tok).is_none_or(|marks| marks.token != token) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "the model's picture token is not its vocabulary's <|image_pad|>: the model file does not take pictures as the engine gives them"));
        }
        let cap = cap.unwrap_or(kind.cap());
        self.eyes = Some(Eyes::new(file.to_path_buf(), kind, cap));
        Ok(cap)
    }

    /// The pictures of a request as the model takes them (`Model::see`), each at its place in `prompt`, and
    /// their places and the numbers they are known by (`Kind::identity`). Those that the read will come to have their rows
    /// (`rows_from`); one that lies in what the server holds of the prompt has none until a read needs them. The pictures kept
    /// from then on are this request's. The log says how many the prompt holds and how many of its tokens they are. An error of
    /// None: the client went away while they were encoded, for which `gone` is asked.
    #[allow(clippy::type_complexity)]
    pub(super) fn see(&mut self, id: &str, gone: &dyn Fn() -> bool, looks: Vec<Look>, prompt: &[u32]) -> Result<(Vec<Picture>, Vec<(usize, u64)>), Option<String>> {
        let shape = self.format.marks(&self.tok);
        let (Some(eyes), Some(shape)) = (&mut self.eyes, shape) else { return Ok(Default::default()) };
        let kind = eyes.kind;
        let at = places(prompt, shape, &looks).map_err(Some)?;
        let marks: Vec<(usize, u64)> = looks.iter().zip(at).map(|(l, at)| (at, kind.identity(l.hash, l.grid))).collect();
        // Each picture once, with what the server had of it (`look`: of several copies the first carries what is held).
        let mut seen: Vec<Seen> = vec![];
        for l in looks {
            if !seen.iter().any(|s| s.hash == l.hash) {
                let (rows, held) = eyes.seen.iter().find(|s| s.hash == l.hash).map_or(Default::default(), |s| (s.rows.clone(), s.held.clone()));
                seen.push(Seen { hash: l.hash, grid: l.grid, rows, held: l.held.map(Rc::new).or(held) });
            }
        }
        let mut pictures: Vec<Picture> = marks.iter().map(|&(at, known)| {
            let s = seen.iter().find(|s| kind.identity(s.hash, s.grid) == known).expect("each is there once");
            Picture { at, nx: s.grid[0], ny: s.grid[1], rows: s.rows.clone() }
        }).collect();
        eyes.seen = seen;
        let from = self.begins(prompt, &marks);
        self.rows_from(id, gone, &mut pictures, &marks, from)?;
        if !pictures.is_empty() {
            let held = pictures.iter().filter(|p| p.rows.is_empty()).count();
            let held = if held > 0 { format!("; {held} of them lie in what is held of it and are not encoded") } else { String::new() };
            eprintln!("{id}: pictures in the prompt: {}, {} of its {} tokens{held}", pictures.len(), pictures.iter().map(|p| shape.places([p.nx, p.ny])).sum::<usize>(), prompt.len());
        }
        Ok((pictures, marks))
    }

    /// The rows of those of a request's `pictures` (each with the number it is known by in `marks`) that a read from place `from`
    /// on needs and that have none: encoded now, by the vision part (opened the first time: of Qwen4's 834 MB of RAM and its VRAM,
    /// 224 MB for pictures of 1,024 tokens, and kept), on the model's GPU between two of its runs; no picture after the first makes
    /// any VRAM. As many go at once as the vision part takes, and before each such pass `gone` is asked whether the client is: an
    /// error of None says so. Where VRAM has no room for the part, RAM none for the rows, or the part's file cannot be read, that is
    /// said, the request is refused, and the engine and its context go on: the next request with a picture tries again. The log
    /// says what the new ones cost: counts and seconds. RAM that the experts lent for it is theirs again behind this.
    pub(super) fn rows_from(&mut self, id: &str, gone: &dyn Fn() -> bool, pictures: &mut [Picture], marks: &[(usize, u64)], from: usize) -> Result<(), Option<String>> {
        let made = self.rows_made(id, gone, pictures, marks, from);
        self.m.take_back();
        made
    }

    fn rows_made(&mut self, id: &str, gone: &dyn Fn() -> bool, pictures: &mut [Picture], marks: &[(usize, u64)], from: usize) -> Result<(), Option<String>> {
        let shape = self.format.marks(&self.tok);
        let (Server { eyes: Some(eyes), m, .. }, Some(shape)) = (self, shape) else { return Ok(()) };
        let kind = eyes.kind;
        let known = |s: &Seen, by: u64| kind.identity(s.hash, s.grid) == by;
        let needed = |p: &Picture| p.rows.is_empty() && p.at + shape.rows([p.nx, p.ny]) > from;
        let mut new: Vec<usize> = vec![]; // which of `eyes.seen`, in the prompt's order
        for (_, &(_, by)) in pictures.iter().zip(marks).filter(|(p, _)| needed(p)) {
            let k = eyes.seen.iter().position(|s| known(s, by)).expect("a picture of the request");
            if eyes.seen[k].rows.is_empty() && !new.contains(&k) {
                new.push(k);
            }
        }
        if !new.is_empty() {
            // Qwen4's encoder holds its weights and works in RAM that the experts leave anyway, so nothing is asked for it.
            if let (Kind::Pixtral, Some((width, _))) = (kind, m.pictures()) {
                let need = new.iter().map(|&k| 4 * width * shape.rows(eyes.seen[k].grid)).sum::<usize>() as u64;
                let mut lent = 0;
                for _ in 0..ASKED {
                    let lacks = available().map_or(0, |free| (need + eyes.free[0]).saturating_sub(free));
                    if lacks > 0 {
                        lent += m.lend(lacks).map_err(|e| Some(format!("the experts could not lend RAM for the pictures: {e}")))?;
                    }
                }
                if lent > 0 {
                    eprintln!("{id}: {:.2} GB of the experts' RAM lent while its pictures are encoded", lent as f64 / 1e9);
                }
                if let Some(why) = short(new.len(), need, available(), eyes.free[1]) {
                    eprintln!("{id}: {why}; the request is refused, and the engine goes on");
                    return Err(Some(why));
                }
            }
            let gpu = m.gpu();
            eprintln!("now {id}: looking at {} new pictures", new.len());
            let (t0, before, mut read_s, mut peak) = (Instant::now(), gpu.and_then(|g| g.vram()), None, None);
            let refused = |what: &str, e: io::Error| {
                let why = format!("the vision part could not {what}: {e}");
                eprintln!("{id}: {why}; the request is refused, and the engine goes on");
                Some(why)
            };
            let mut vision = match eyes.vision.take() {
                Some(vision) => vision,
                None => {
                    let vision = Vision::open(&eyes.file, gpu, eyes.cap).map_err(|e| refused("be read", e))?;
                    read_s = Some(t0.elapsed().as_secs_f64());
                    vision
                }
            };
            let mut rest = &new[..];
            while !rest.is_empty() {
                if gone() {
                    eprintln!("{id}: the client went away while its pictures were encoded, {} of {} done", new.len() - rest.len(), new.len());
                    eyes.vision = Some(vision);
                    return Err(None);
                }
                let grids: Vec<[usize; 2]> = rest.iter().map(|&k| eyes.seen[k].grid).collect();
                let (now, later) = rest.split_at(vision.together(&grids));
                let list: Vec<([usize; 2], Rc<Vec<u8>>)> = now.iter().map(|&k| (eyes.seen[k].grid, eyes.seen[k].held.clone().expect("a picture has its rows or what is held of it"))).collect();
                // On an error the vision part is let go of: the next picture has it opened anew.
                let (rows, report) = vision.encode(gpu, &list.iter().map(|(grid, held)| (*grid, &held[..])).collect::<Vec<_>>()).map_err(|e| refused("encode a picture", e))?;
                peak = peak.max(report.peak_vram);
                for (&k, rows) in now.iter().zip(rows) {
                    eyes.seen[k].rows = Rc::new(rows);
                    if kind == Kind::Qwen {
                        eyes.seen[k].held = None; // its rows stay for as long as the conversation sends it
                    }
                }
                rest = later;
            }
            eyes.vision = Some(vision);
            gpu.into_iter().for_each(|g| g.wait()); // the encoder's working VRAM is the experts' again before the prompt runs
            let vram = match (peak, before) {
                (Some(peak), Some((budget, before))) => format!("; VRAM in use {:.2} GB before, {:.2} at the most, of a budget of {:.2}", before as f64 / 1e9, peak as f64 / 1e9, budget as f64 / 1e9),
                _ => String::new(),
            };
            let read = read_s.map_or("kept from before".to_string(), |s| format!("read in {s:.2} s"));
            eprintln!("{id}: pictures new to the server: {}; the vision part {read}, they were encoded in {:.2} s{vram}", new.len(), t0.elapsed().as_secs_f64() - read_s.unwrap_or(0.0));
        }
        for (p, &(_, by)) in pictures.iter_mut().zip(marks).filter(|(p, _)| needed(p)) {
            p.rows = eyes.seen.iter().find(|s| known(s, by)).expect("a picture of the request").rows.clone();
        }
        Ok(())
    }

    /// Once a prompt is read: where the rows of all its pictures are more than stay (`Eyes::most`), those lose theirs whose places the
    /// context holds whole, the earliest first, if what is held of them can be encoded again. The model has its `pictures` anew
    /// then, or it would keep the rows.
    pub(super) fn let_go(&mut self, mut pictures: Vec<Picture>, marks: &[(usize, u64)]) {
        let shape = self.format.marks(&self.tok);
        let (Server { eyes: Some(eyes), m, held, .. }, Some(shape)) = (self, shape) else { return };
        let kind = eyes.kind;
        let mut kept: usize = eyes.seen.iter().map(|s| 4 * s.rows.len()).sum();
        let before = kept;
        for s in eyes.seen.iter_mut().filter(|s| s.held.is_some()) {
            let its = kind.identity(s.hash, s.grid);
            let mut copies = pictures.iter_mut().zip(marks).filter(|(_, mark)| mark.1 == its).map(|(p, _)| p);
            if kept <= eyes.most || s.rows.is_empty() || !copies.all(|p| p.at + shape.rows([p.nx, p.ny]) <= held.len()) {
                continue;
            }
            kept -= 4 * s.rows.len();
            s.rows = Default::default();
            pictures.iter_mut().zip(marks).filter(|(_, mark)| mark.1 == its).for_each(|(p, _)| p.rows = Default::default());
        }
        if kept < before {
            m.see(pictures);
        }
    }

    /// Where the read of `prompt` would begin by what the server holds of it: the context, a parked conversation or a chat
    /// kept on the drive, whichever goes on from it the furthest. The read itself may come to begin before that (a file that
    /// is gone), and then sees to the rows it lacks (`Server::generate`).
    fn begins(&self, prompt: &[u32], marks: &[(usize, u64)]) -> usize {
        let parked = self.parked.iter().map(|slot| slot.begins(prompt, marks));
        let kept = self.shelf.as_ref().map(|shelf| shelf.begins(prompt, marks));
        parked.chain(kept).fold(self.m.goes_on_from(self.kept(prompt, marks)), usize::max)
    }

    /// A request's body, its pictures looked at (`look`); or why not: the refusal's kind for the log and its message for
    /// the client, or None where the client went away while its pictures were decoded (the log says so).
    pub(super) fn looked(&self, s: &TcpStream, body: &[u8]) -> Result<(Json, Vec<Look>), Option<(Refused, String)>> {
        let mut body = parse(body, self.m.ctx()).map_err(Some)?;
        match look(self.eyes.as_ref(), &mut body, &|| gone(s)) {
            Ok(looks) => Ok((body, looks)),
            Err(Unlooked::Many(pictures)) => Err(Some((Refused::Pictures { pictures }, too_many(pictures)))),
            Err(Unlooked::Gone) => {
                eprintln!("a request dropped: its client went away while its pictures were decoded");
                Err(None)
            }
        }
    }
}

/// What a request's pictures cost before its read where the server holds rows of them all (`kbench pictures`),
/// ms, the best of three: the body parsed, its pictures looked at by their bytes (each decoded from base64 and
/// hashed, as before `TEXTS`), and looked at by their texts (`TEXTS`). The same looks both ways.
pub fn picture_costs(body: &[u8]) -> [f64; 3] {
    let json = parse(body, usize::MAX).expect("the body");
    // Each of three runs on a copy of the body made before its clock starts; the least.
    let best = |f: &mut dyn FnMut(Json)| (0..3).map(|_| {
        let copy = json.clone();
        let t = Instant::now();
        f(copy);
        1e3 * t.elapsed().as_secs_f64()
    }).fold(f64::INFINITY, f64::min);
    let parsed = best(&mut |_| drop(std::hint::black_box(parse(body, usize::MAX).expect("the body"))));
    let mut eyes = Eyes::new(PathBuf::new(), Kind::Qwen, Kind::Qwen.cap());
    let first = look(Some(&eyes), &mut json.clone(), &|| false).expect("pictures the server takes");
    eyes.seen = first.iter().map(Seen::known).collect();
    let bytes = best(&mut |mut copy| {
        TEXTS.lock().expect("the texts").clear();
        _ = std::hint::black_box(look(Some(&eyes), &mut copy, &|| false));
    });
    let texts = best(&mut |mut copy| drop(std::hint::black_box(look(Some(&eyes), &mut copy, &|| false))));
    let again: Vec<u64> = look(Some(&eyes), &mut json.clone(), &|| false).expect("pictures the server takes").iter().map(|l| l.hash).collect();
    assert_eq!(again, first.iter().map(|l| l.hash).collect::<Vec<u64>>(), "the same pictures by their texts");
    [parsed, bytes, texts]
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::qwen4_vision as qwen;
    use crate::vision::{decode, tests::png};

    /// Base64 text of `bytes`, without padding (`base64` reads it either way).
    pub(in crate::server) fn base64_of(bytes: &[u8]) -> String {
        const SIXES: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        bytes.chunks(3).flat_map(|c| {
            let n = c.iter().fold(0u32, |n, &b| n << 8 | b as u32) << (8 * (3 - c.len()));
            (0..=c.len()).map(move |k| SIXES[(n >> (18 - 6 * k) & 63) as usize] as char)
        }).collect()
    }

    /// A request of one message of `role` with `n` copies of the picture whose base64 text is `data`.
    fn request(role: &str, data: &str, n: usize) -> Json {
        let part = format!(r#"{{"type": "image", "source": {{"type": "base64", "media_type": "image/png", "data": "{data}"}}}}"#);
        Json::parse(&format!(r#"{{"messages": [{{"role": "{role}", "content": [{}]}}]}}"#, vec![part; n].join(", "))).unwrap()
    }

    /// A picture of Qwen4's is held at the size the encoder takes from the moment it is decoded, and those pixels are what
    /// the encoder made of the whole picture before (`resize` to `target_size`), so a picture the
    /// server took before is the same rows. Twenty of 10,000 x 10,000 in one request were held whole, 6 GB at once.
    #[test]
    fn a_picture_is_held_at_the_size_the_encoder_takes() {
        let eyes = Eyes::new(PathBuf::new(), Kind::Qwen, 64);
        for (w, h, sized) in [(400, 300, (288, 192)), (288, 192, (288, 192)), (50, 20, (160, 64))] {
            let rgb: Vec<u8> = (0..w * h * 3).map(|i| ((i * 7 + i / (w * 3) * 13) % 251) as u8).collect();
            let file = png(w, h, 3, &rgb);
            assert_eq!(decode(&file).as_ref(), Ok(&(w, h, rgb.clone())));
            let (w2, h2) = qwen::target_size(w, h, qwen::MIN_TOKENS, 64);
            assert_eq!((w2, h2), sized);
            let encoders = if (w2, h2) == (w, h) { rgb.clone() } else { qwen::resize(&rgb, w, h, w2, h2) };
            let looks = look(Some(&eyes), &mut request("user", &base64_of(&file), 2), &|| false).unwrap();
            assert_eq!(looks.len(), 2);
            for l in &looks {
                assert_eq!(l.grid, [w2 / 32, h2 / 32]);
            }
            assert!(looks[0].held == Some(encoders.clone()), "{w} x {h}: the pixels the encoder took before");
            assert!(looks[1].held.is_none(), "{w} x {h}: the second copy is not decoded again");
        }
    }

    /// The RAM that new pictures' rows need, and why not.
    #[test]
    fn rows_that_ram_has_no_room_for() {
        let gb = 1_000_000_000;
        assert_eq!((short(9, gb, None, gb), short(9, gb, Some(2 * gb), gb)), (None, None));
        assert!(short(9, gb, Some(2 * gb - 1), gb).unwrap().starts_with("the request's 9 new pictures take 1.00 GB of RAM and 1.0 GB have to stay free beside them, and the PC has 2.00 GB:"));
    }

    /// A request's pictures for the vision part are counted before any is decoded, and more than `MOST_PICTURES` are
    /// refused; without the vision part, or in an assistant's message, a picture is a line of text and costs nothing.
    #[test]
    fn a_requests_pictures_have_a_cap() {
        const DOT: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
        let eyes = Eyes::new(PathBuf::new(), Kind::Qwen, 1024);
        let count = |eyes: Option<&Eyes>, role: &str, n: usize| look(eyes, &mut request(role, DOT, n), &|| false).map(|l| l.len());
        assert_eq!(count(Some(&eyes), "user", MOST_PICTURES), Ok(MOST_PICTURES));
        assert_eq!(count(Some(&eyes), "user", MOST_PICTURES + 1), Err(Unlooked::Many(MOST_PICTURES + 1)));
        assert_eq!(count(None, "user", MOST_PICTURES + 1), Ok(0));
        assert_eq!(count(Some(&eyes), "assistant", MOST_PICTURES + 1), Ok(0));
        assert_eq!(too_many(300), "a request may hold at most 256 pictures, and this one holds 300");
    }
}
