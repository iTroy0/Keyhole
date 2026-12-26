//! Chats kept on the drive (KEYHOLE_SAVED=DIR; off unless set), so that a conversation opened again after the engine was
//! started anew, or after others took its place, goes on without its prompt read again: 125,000 tokens of Qwen4-35B-A3B
//! taken back in 0.9 s where the read took 62 s on the reference PC (results/long-context.md). Switched on, off, or to another
//! KEYHOLE_SAVED_GB while the engine runs by POST /keyhole/saved, the context it holds going on (`Server::keeps`).
//!
//! **Which.** A request names its chat (`keyhole_chat`: up to 64 letters, digits and hyphens), as the app's do; a
//! conversation without a name is never written. Each chat has a folder of its name in DIR: its rows and states as the
//! engine gives them (qwen4/saved.rs), and an index (`index_of`): its tokens, the model's own turns with their text (the
//! prompt of its next request is rendered with them: `Server::own_turn`), and its pictures' places and hashes. It is as
//! private as the chat's text, which the app keeps beside it. One chat more, START, holds where every conversation of
//! the client begins, the tools and the system text, where no other saved chat has it.
//!
//! **When.** After IDLE without a request; before the context is given to another conversation (`leave`); and as the
//! engine ends (`Server::run`, gpu.rs `stop::waits`). Only what the drive lacks is written: the rows from where the
//! context last went back, and the states it has not. A save gives way to a request that comes (`hurry`) and goes on at
//! the next. A chat that is read again in some 3 s is not written (`least`).
//!
//! **Taken back** (`fetch`) where a prompt would go on from it LEAST tokens further than from the context or a parked
//! conversation, from the furthest state at or before the place where the two part, by tokens and pictures (`holds`): so
//! a chat whose text was changed is read from there, and never wrongly gone on with. What the files are of is in the
//! index too: the model's files, the drafting head's (`mark`) and the layout (`Plan`, which follows the context's
//! width of keys). A chat of another model or layout is left alone until it is written anew or room is needed.
//!
//! **Room.** All of them take KEYHOLE_SAVED_GB (20) at most, and FREE stays free on the drive: the ones used longest
//! ago leave first. **Order on the drive:** an index is written last, under another name first, and is taken away before
//! anything it speaks of is written over, so files cut short by a power failure have no index and are cleared at the
//! next start.

use super::conversation::{Call, Tool};
use super::generate::Answer;
use super::park::{holds, LEAST};
use super::repeats::Turn;
use super::*;
use crate::model::{Piece, Plan, Saved, Stay, CHUNK};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

/// How long no request comes before the context's chat is saved.
pub(super) const IDLE: Duration = Duration::from_secs(120);

/// How long the end of the engine waits for the last save at most: a full context of 9 GB at 1 GB/s, and some.
pub(super) const LAST: Duration = Duration::from_secs(20);

/// What stays free on the drive.
const FREE: u64 = if cfg!(test) { 0 } else { 10_000_000_000 };

/// The saved chat that holds the start of every conversation alone: no chat's name, which has no underscore.
const START: &str = "_start";

/// What an index begins with: the format of a chat's files.
const FORMAT: &[u8; 8] = b"KHCHAT01";

/// A saved chat of this model and layout.
struct Kept {
    id: String,
    held: Vec<u32>,
    turns: Vec<Turn>,
    pictured: Vec<(usize, u64)>, // as `Server::pictured`
    pictures: Vec<[usize; 3]>,   // where they stand (`Model::pictures_held`)
    states: Vec<Saved>,          // in order, the last at the end of `held`
    bytes: u64,
    used: SystemTime,
}

impl Kept {
    /// The state a prompt that shares its first `shared` tokens goes on from.
    fn from(&self, shared: usize) -> Option<usize> {
        self.states.iter().rposition(|s| s.pos <= shared)
    }
}

/// The chat whose conversation the context holds, and how many of its first positions are on the drive as they are in
/// VRAM (after `Model::went_back`).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Live {
    pub(super) id: String,
    pub(super) clean: usize,
}

pub(super) struct Shelf {
    dir: PathBuf,
    cap: u64,
    model: String, // `mark`'s word for the files the model came from
    plan: Plan,
    all: Vec<Kept>,
    others: Vec<(PathBuf, u64, SystemTime)>, // folders of another model's or layout's chats, their bytes and last use
    speed: f64, // tokens a second of the last long read: how long a chat takes to be read again
}

/// Whether a chat's name is one: it names a folder.
pub(super) fn named(id: &str) -> bool {
    (1..=64).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// A word for `files`, by which a saved chat knows its model: each one's length and a hash of 4 KB at 64 places of it.
fn mark(files: &[PathBuf]) -> io::Result<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut hash = 0xcbf2_9ce4_8422_2325u64; // FNV-1a
    let mut eat = |bytes: &[u8]| bytes.iter().for_each(|&b| hash = (hash ^ b as u64).wrapping_mul(0x100_0000_01b3));
    for path in files {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        eat(&len.to_le_bytes());
        for i in 0..64 {
            file.seek(SeekFrom::Start(len.saturating_sub(4096) / 63 * i))?;
            let mut page = Vec::new();
            (&mut file).take(4096).read_to_end(&mut page)?;
            eat(&page);
        }
    }
    Ok(format!("{hash:016x}"))
}

/// A chat's folder cleared of what this module writes, and removed where nothing else is in it.
fn clear(dir: &Path) {
    let ours = |name: &str| name == "rows" || name == "index" || name == "index.new" || name.starts_with("state-");
    let _ = fs::remove_file(dir.join("index")); // first: without it the rest is nothing
    for entry in fs::read_dir(dir).into_iter().flatten().flatten().filter(|e| e.file_name().to_str().is_some_and(ours)) {
        let _ = fs::remove_file(entry.path());
    }
    let _ = fs::remove_dir(dir);
}

/// The bytes of the files in a chat's folder.
fn size(dir: &Path) -> u64 {
    fs::read_dir(dir).into_iter().flatten().flatten().filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum()
}

/// The bytes free on the drive that holds `dir`, where the system says.
#[cfg(windows)]
fn free(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(dir: *const u16, caller: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    }
    let (name, mut left) = (dir.as_os_str().encode_wide().chain([0]).collect::<Vec<u16>>(), 0u64);
    // Safety: a name that ends in 0, and one number to write.
    (unsafe { GetDiskFreeSpaceExW(name.as_ptr(), &mut left, std::ptr::null_mut(), std::ptr::null_mut()) } != 0).then_some(left)
}
#[cfg(unix)]
fn free(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // Safety: a name that ends in 0, and one structure to write.
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(name.as_ptr(), &mut s) == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
    }
}

/// What the drive reads and writes at a time, unbuffered; and how much of a file a thread takes at a time.
const PAGE: usize = 4096;
const PIECE: usize = 4 << 20;

/// `len` bytes of memory that begin at a page and are whole pages, for unbuffered reads and writes.
struct Pages {
    room: Vec<u8>,
    skew: usize,
    len: usize,
}

impl Pages {
    fn of(len: usize) -> Pages {
        let (len, room) = (len.next_multiple_of(PAGE), vec![0u8; len.next_multiple_of(PAGE) + PAGE]);
        Pages { skew: room.as_ptr().align_offset(PAGE), room, len }
    }

    fn bytes(&mut self) -> &mut [u8] {
        &mut self.room[self.skew..self.skew + self.len]
    }
}

/// The whole pages `bytes`, which begin at one, written at `at` of `file`, opened for unbuffered writes, by the CPU pool's
/// threads.
fn write_at(file: &File, at: u64, bytes: &[u8]) -> io::Result<()> {
    let failed = std::sync::Mutex::new(None);
    crate::cpu::run(bytes.len().div_ceil(PIECE), &|i| {
        let part = &bytes[i * PIECE..((i + 1) * PIECE).min(bytes.len())];
        if let Err(e) = write_all_at(file, part, at + (i * PIECE) as u64) {
            failed.lock().unwrap().get_or_insert(e);
        }
    });
    failed.into_inner().unwrap().map_or(Ok(()), Err)
}

fn write_all_at(file: &File, mut bytes: &[u8], mut at: u64) -> io::Result<()> {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        #[cfg(windows)]
        let n = file.seek_write(bytes, at)?;
        #[cfg(unix)]
        let n = file.write_at(bytes, at)?;
        if n == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        (bytes, at) = (&bytes[n..], at + n as u64);
    }
    Ok(())
}

/// `out` filled from byte `at` (a whole page's first) of `file`, opened for unbuffered reads, by the CPU pool's threads.
fn read_at(file: &File, at: u64, out: &mut [u8]) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    use crate::store::SeekReadExt as _;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    let (failed, to, len) = (std::sync::Mutex::new(None), out.as_mut_ptr() as usize, out.len());
    crate::cpu::run(len.div_ceil(PIECE), &|i| {
        let (from, n) = (i * PIECE, PIECE.min(len - i * PIECE));
        let mut pages = Pages::of(n);
        let (page, mut done) = (pages.bytes(), 0);
        while done < n {
            match file.seek_read(&mut page[done..], at + (from + done) as u64) {
                Ok(k) if done + k >= n => done += k,
                Ok(k) if k >= PAGE => done += k / PAGE * PAGE, // the next read begins at a page too
                Ok(_) => break, // less than a page and not all of it: the file ends here
                Err(e) => {
                    failed.lock().unwrap().get_or_insert(e);
                    return;
                }
            }
        }
        if done < n {
            failed.lock().unwrap().get_or_insert(io::ErrorKind::UnexpectedEof.into());
            return;
        }
        // Safety: each task its own part of `out`, which outlives the call.
        unsafe { std::ptr::copy_nonoverlapping(page.as_ptr(), (to + from) as *mut u8, n) };
    });
    failed.into_inner().unwrap().map_or(Ok(()), Err)
}

/// The file of the state of number `serial`.
fn state_name(serial: u64) -> String {
    format!("state-{serial:016x}")
}

fn hex(n: u64) -> Json {
    format!("{n:016x}").into()
}

fn stay_word(stay: Option<Stay>) -> Json {
    match stay {
        Some(Stay::Start) => "start".into(),
        Some(Stay::Branch) => "branch".into(),
        Some(Stay::Asked) => "asked".into(),
        Some(Stay::Edge) | None => Json::Null, // a shed's edge is not saved: with --shed nothing is (`Server::saves`)
    }
}

/// A chat's index: FORMAT, the length of a JSON text, that text (what the files are of, the states, the pictures, the
/// model's turns, each with the number of its tools' list among those written once), and the tokens.
fn index_of(k: &Kept, model: &str, plan: &Plan) -> Vec<u8> {
    let list = |n: &[u64]| Json::Array(n.iter().map(|&n| (n as usize).into()).collect());
    let token = |t: Option<u32>| t.map_or(Json::Null, |t| (t as usize).into());
    let states = k.states.iter().map(|s| object([("n", hex(s.serial)), ("pos", s.pos.into()), ("before", Json::Array(s.before.map(token).to_vec())), ("stay", stay_word(s.stay))])).collect();
    let pictures = k.pictures.iter().zip(&k.pictured).map(|(&[at, nx, ny], &(_, hash))| Json::Array(vec![at.into(), nx.into(), ny.into(), hex(hash)])).collect();
    let mut lists: Vec<Json> = vec![];
    let turns = k.turns.iter().map(|t| {
        let tools = Json::Array(t.tools.iter().map(|t| Json::Array(vec![t.name.as_str().into(), t.description.as_str().into(), t.parameters.clone()])).collect());
        let n = lists.iter().position(|l| *l == tools).unwrap_or_else(|| {
            lists.push(tools);
            lists.len() - 1
        });
        let calls = t.said.calls.iter().map(|c| Json::Array(vec![c.name.as_str().into(), c.arguments.as_str().into()])).collect();
        object([("from", t.from.into()), ("to", t.to.into()), ("reasoning", t.said.reasoning.as_str().into()), ("content", t.said.content.as_str().into()), ("calls", Json::Array(calls)), ("tools", n.into())])
    }).collect();
    let text = object([
        ("model", model.into()),
        ("units", list(&plan.units)),
        ("state", list(&plan.state)),
        ("states", Json::Array(states)),
        ("pictures", Json::Array(pictures)),
        ("turns", Json::Array(turns)),
        ("tools", Json::Array(lists)),
    ]).to_string();
    let mut out = [FORMAT.as_slice(), &(text.len() as u64).to_le_bytes(), text.as_bytes()].concat();
    out.extend(k.held.iter().flat_map(|t| t.to_le_bytes()));
    out
}

/// What an index says, with its chat's name, bytes and last use left to the caller; Ok(None) where it is of another
/// model or layout, Err(()) where it is not whole.
#[allow(clippy::result_unit_err)]
fn read_index(bytes: &[u8], model: &str, plan: &Plan) -> Result<Option<Kept>, ()> {
    let rest = bytes.strip_prefix(FORMAT.as_slice()).ok_or(())?;
    let (length, rest) = rest.split_first_chunk::<8>().ok_or(())?;
    let length = usize::try_from(u64::from_le_bytes(*length)).map_err(|_| ())?;
    let (text, tokens) = (rest.get(..length).ok_or(())?, &rest[length..]);
    let j = Json::parse(std::str::from_utf8(text).map_err(|_| ())?).map_err(|_| ())?;
    let array = |j: &Json, key: &str| match j.get(key) {
        Some(Json::Array(a)) => Ok(a.clone()),
        _ => Err(()),
    };
    let whole = |v: Option<&Json>| v.and_then(Json::number).map(|n| n as usize).ok_or(());
    let long = |v: Option<&Json>| v.and_then(Json::str).and_then(|s| u64::from_str_radix(s, 16).ok()).ok_or(());
    let words = |v: Option<&Json>| v.and_then(Json::str).map(str::to_string).ok_or(());
    let numbers = |key: &str| array(&j, key)?.iter().map(|n| whole(Some(n)).map(|n| n as u64)).collect::<Result<Vec<u64>, ()>>();
    if j.get("model").and_then(Json::str) != Some(model) || (Plan { units: numbers("units")?, state: numbers("state")? }) != *plan {
        return Ok(None);
    }
    let held: Vec<u32> = tokens.chunks_exact(4).map(|t| u32::from_le_bytes(t.try_into().expect("four bytes"))).collect();
    let states = array(&j, "states")?.iter().map(|s| {
        let before = array(s, "before")?;
        let token = |i: usize| before.get(i).and_then(Json::number).map(|n| n as u32);
        let stay = match s.get("stay").and_then(Json::str) {
            Some("start") => Some(Stay::Start),
            Some("branch") => Some(Stay::Branch),
            Some("asked") => Some(Stay::Asked),
            _ => None,
        };
        Ok(Saved { serial: long(s.get("n"))?, pos: whole(s.get("pos"))?, before: [token(0), token(1)], stay })
    }).collect::<Result<Vec<Saved>, ()>>()?;
    let (mut pictures, mut pictured) = (vec![], vec![]);
    for p in array(&j, "pictures")? {
        let Json::Array(p) = p else { return Err(()) };
        let at = whole(p.first())?;
        pictures.push([at, whole(p.get(1))?, whole(p.get(2))?]);
        pictured.push((at, long(p.get(3))?));
    }
    let lists = array(&j, "tools")?.iter().map(|l| {
        let Json::Array(l) = l else { return Err(()) };
        l.iter().map(|t| {
            let Json::Array(t) = t else { return Err(()) };
            Ok(Tool { name: words(t.first())?, description: words(t.get(1))?, parameters: t.get(2).cloned().ok_or(())? })
        }).collect::<Result<Vec<Tool>, ()>>()
    }).collect::<Result<Vec<Vec<Tool>>, ()>>()?;
    let turns = array(&j, "turns")?.iter().map(|t| {
        let calls = array(t, "calls")?.iter().map(|c| {
            let Json::Array(c) = c else { return Err(()) };
            Ok(Call { name: words(c.first())?, arguments: words(c.get(1))? })
        }).collect::<Result<Vec<Call>, ()>>()?;
        let said = Answer { reasoning: words(t.get("reasoning"))?, content: words(t.get("content"))?, calls };
        Ok(Turn { from: whole(t.get("from"))?, to: whole(t.get("to"))?, said, tools: lists.get(whole(t.get("tools"))?).cloned().ok_or(())? })
    }).collect::<Result<Vec<Turn>, ()>>()?;
    let ends = states.last().is_some_and(|s| s.pos == held.len()) && states.windows(2).all(|s| s[0].pos < s[1].pos);
    if !ends || tokens.len() % 4 != 0 || turns.iter().any(|t| t.from > t.to || t.to > held.len()) {
        return Err(());
    }
    Ok(Some(Kept { id: String::new(), held, turns, pictured, pictures, states, bytes: 0, used: UNIX_EPOCH }))
}

/// Which of the context's checkpoints a chat is saved with, beside its end at `end`: those that stay (`Stay`: where the
/// tools end, where conversations part, the person's last message), and the last one at or before `turn`, where the
/// model's last turn begins, for a reply that comes back otherwise than it was written.
fn chosen(states: Vec<Saved>, end: usize, turn: Option<usize>) -> Vec<Saved> {
    let before = turn.and_then(|t| states.iter().rfind(|s| s.pos <= t)).map(|s| s.pos);
    states.into_iter().filter(|s| s.pos < end && (s.stay.is_some() || Some(s.pos) == before)).collect()
}

/// Which folders leave, of `all` (their bytes and last use), so that `need` more bytes keep them within `cap`: the ones
/// used longest ago, as many as it takes; None where `need` alone is past it.
fn leaving(all: &[(u64, SystemTime)], need: u64, cap: u64) -> Option<Vec<usize>> {
    if need > cap {
        return None;
    }
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_by_key(|&i| all[i].1);
    let mut total: u64 = all.iter().map(|a| a.0).sum();
    Some(order.into_iter().take_while(|&i| {
        let over = total + need > cap;
        total -= if over { all[i].0 } else { 0 };
        over
    }).collect())
}

impl Shelf {
    /// The saved chats of `dir`, for this model and layout; folders cut short in a save are cleared.
    fn open(dir: PathBuf, cap: u64, model: String, plan: Plan) -> io::Result<Shelf> {
        fs::create_dir_all(&dir)?;
        let (mut all, mut others) = (vec![], vec![]);
        for entry in fs::read_dir(&dir)?.flatten().filter(|e| e.file_type().is_ok_and(|t| t.is_dir())) {
            let (path, Some(id)) = (entry.path(), entry.file_name().to_str().map(str::to_string)) else { continue };
            if !named(&id) && id != START {
                continue; // not one of ours
            }
            let used = fs::metadata(path.join("index")).and_then(|m| m.modified()).unwrap_or(UNIX_EPOCH);
            match fs::read(path.join("index")).map_err(|_| ()).and_then(|b| read_index(&b, &model, &plan)) {
                Ok(Some(k)) => all.push(Kept { id, bytes: size(&path), used, ..k }),
                Ok(None) => others.push((path.clone(), size(&path), used)),
                Err(()) => clear(&path),
            }
        }
        Ok(Shelf { dir, cap, model, plan, all, others, speed: 2000.0 })
    }

    fn folder(&self, id: &str) -> PathBuf {
        self.dir.join(id)
    }

    fn bytes(&self) -> u64 {
        self.all.iter().map(|k| k.bytes).chain(self.others.iter().map(|o| o.1)).sum()
    }

    /// The fewest tokens a chat is saved with: what is read again in 3 s, 2,048 at least and 8,192 at most. In the tests the least,
    /// however fast their small models read.
    fn least(&self) -> usize {
        (if cfg!(test) { 0.0 } else { 3.0 * self.speed }).clamp(2048.0, 8192.0) as usize
    }

    /// The saved chat a prompt goes on from the furthest, and the state it does from; of equals the one used last.
    fn best(&self, prompt: &[u32], marks: &[(usize, u64)]) -> Option<(usize, usize)> {
        let each = self.all.iter().enumerate().filter_map(|(i, k)| Some((i, k.from(holds(&k.held, &k.pictured, prompt, marks))?)));
        each.max_by_key(|&(i, s)| (self.all[i].states[s].pos, self.all[i].used))
    }

    /// Where a read of `prompt` goes on from the saved chat that serves it best, 0 with none.
    pub(super) fn begins(&self, prompt: &[u32], marks: &[(usize, u64)]) -> usize {
        self.best(prompt, marks).map_or(0, |(i, s)| self.all[i].states[s].pos)
    }

    /// The model's own turn for message `m` after `before`, from a saved chat (`Server::own_turn`).
    pub(super) fn own(&self, before: &[u32], m: &conversation::Message) -> Option<Vec<u32>> {
        self.all.iter().find_map(|k| repeats::own(&k.turns, &k.held, before, m))
    }

    /// The most tokens of `prompt` that a saved chat holds (`Server::shared`).
    pub(super) fn shared(&self, prompt: &[u32], marks: &[(usize, u64)]) -> usize {
        self.all.iter().map(|k| holds(&k.held, &k.pictured, prompt, marks)).max().unwrap_or(0)
    }

    /// A read of `tokens` took `seconds`: how fast a chat would be read again (`least`).
    pub(super) fn read_in(&mut self, tokens: usize, seconds: f64) {
        if tokens >= 1024 && seconds > 0.0 {
            self.speed = tokens as f64 / seconds;
        }
    }

    /// The folder at `path` is cleared, and what it held no longer kept.
    fn let_go(&mut self, path: &Path) {
        let dir = &self.dir;
        self.all.retain(|k| dir.join(&k.id) != path);
        self.others.retain(|o| o.0 != path);
        clear(path);
    }

    /// Every folder but chat `id`'s: its path, bytes and last use.
    fn beside(&self, id: &str) -> Vec<(PathBuf, u64, SystemTime)> {
        self.others.iter().cloned().chain(self.all.iter().filter(|k| k.id != id).map(|k| (self.folder(&k.id), k.bytes, k.used))).collect()
    }

    /// Room for `need` bytes more, beside the chat `id`: the folders used longest ago leave (`leaving`). False where there
    /// is none, with nothing taken away.
    fn room(&mut self, id: &str, need: u64) -> bool {
        let (own, list) = (self.all.iter().find(|k| k.id == id).map_or(0, |k| k.bytes), self.beside(id));
        let Some(gone) = leaving(&list.iter().map(|l| (l.1, l.2)).collect::<Vec<_>>(), need.max(own), self.cap) else { return false };
        let back: u64 = gone.iter().map(|&i| list[i].1).sum();
        if free(&self.dir).is_some_and(|f| f + back + own < need + FREE) {
            return false;
        }
        gone.into_iter().for_each(|i| self.let_go(&list[i].0));
        true
    }

    /// `cap` bytes at most from here on: the folders used longest ago leave until the others are within it.
    fn within(&mut self, cap: u64) {
        self.cap = cap;
        let list = self.beside("");
        let gone = leaving(&list.iter().map(|l| (l.1, l.2)).collect::<Vec<_>>(), 0, cap).unwrap_or_default();
        gone.into_iter().for_each(|i| self.let_go(&list[i].0));
    }
}

/// How a save ended.
#[derive(Debug, PartialEq)]
enum Ended {
    Nothing,        // nothing the drive lacks, or nothing to keep
    Put(String),    // the log's words for what was written
    GaveWay,        // a request came: the rest at the next save
}

impl Server {
    /// The chats that requests name are kept in `dir` (the module's documentation), `cap` bytes of them at most, or with 0
    /// none until POST /keyhole/saved says so (`saved`). `files`: what the model and its drafting head came from (`mark`).
    /// Says in the log what is there, or why nothing is kept.
    pub fn saves(&mut self, dir: &Path, cap: u64, files: Vec<PathBuf>) {
        self.shelves = Some((dir.to_path_buf(), files));
        if cap > 0 {
            match self.keeps(cap) {
                Ok(said) => println!("  {said}"),
                Err(why) => eprintln!("KEYHOLE_SAVED is set, but no chat is kept on the drive: {why}"),
            }
        }
    }

    /// From here on chats are kept, `cap` bytes of them at most, or with 0 none, the files that are there left as they are.
    /// The log's line, or why none can be kept.
    fn keeps(&mut self, cap: u64) -> Result<String, String> {
        if cap == 0 {
            self.shelf = None;
            // Whoever switched it off may clear the files: a chat kept again later is written whole.
            self.live.iter_mut().chain(self.parked.iter_mut().filter_map(|slot| slot.live.as_mut())).for_each(|l| l.clean = 0);
            crate::gpu::stop::waits(Duration::ZERO);
            return Ok("no chat is kept on the drive from here on".into());
        }
        if self.shelf.is_none() {
            let (dir, files) = self.shelves.as_ref().ok_or("the engine was started without KEYHOLE_SAVED, the folder for them")?;
            if self.shed.is_some() {
                return Err("--shed is on (its edge is the context's own conversation's)".into());
            }
            let model = mark(files).map_err(|e| format!("the model's files: {e}"))?;
            self.shelf = Some(Shelf::open(dir.clone(), cap, model, self.m.plan()?).map_err(|e| format!("{}: {e}", dir.display()))?);
            crate::gpu::stop::waits(LAST);
        }
        let shelf = self.shelf.as_mut().expect("opened above");
        shelf.within(cap);
        let tokens = (shelf.plan.rows(100_000) + 5 * shelf.plan.state_bytes()) as f64 / 1e9;
        Ok(format!("chats are kept on the drive (KEYHOLE_SAVED): {} there, {:.2} GB of {:.0} at most; 100,000 tokens take {tokens:.1} GB", shelf.all.iter().filter(|k| k.id != START).count(), shelf.bytes() as f64 / 1e9, cap as f64 / 1e9))
    }

    /// POST /keyhole/saved {"gb": N}: chats are kept from here on, N GB of them at most, or with 0 none (`keeps`).
    pub(super) fn saved(&mut self, body: &[u8]) -> (u16, String) {
        let gb = std::str::from_utf8(body).ok().and_then(|t| Json::parse(t).ok()).and_then(|j| j.get("gb").and_then(Json::number)).filter(|g| (0.0..=1e6).contains(g));
        let Some(gb) = gb else { return (400, http::error("the body is {\"gb\": N}, the most the chats kept on the drive take, and 0 keeps none", "invalid_request_error", None)) };
        match self.keeps((gb * 1e9) as u64) {
            Ok(said) => {
                eprintln!("{said}");
                (200, object([("saved", Json::Bool(gb > 0.0))]).to_string())
            }
            Err(why) => (409, http::error(&format!("no chat can be kept on the drive: {why}"), "invalid_request_error", None)),
        }
    }

    /// The context's conversation is chat `id`'s from here on (None: no chat's). Of another chat than before, nothing of
    /// it is on the drive under that name yet, or no longer as the context has it.
    pub(super) fn claim(&mut self, id: Option<&str>) {
        if self.live.as_ref().map(|l| l.id.as_str()) != id {
            self.live = id.map(|id| Live { id: id.into(), clean: 0 });
        }
    }

    /// The context leaves for RAM (`switch`), for a request of chat `id`: the chat it is, with what the drive has of it. Of
    /// that same chat it is none: the context that goes on with it writes the chat's files, and the one set aside no longer
    /// knows what they hold.
    pub(super) fn set_aside(&mut self, id: Option<&str>) -> Option<Live> {
        let back = self.m.went_back().unwrap_or(usize::MAX);
        let live = self.live.take()?;
        Some(Live { clean: live.clean.min(back), ..live }).filter(|l| Some(l.id.as_str()) != id)
    }

    /// Before the context is given to a request of chat `id`: what the drive lacks of the chat it holds is written, where
    /// that is another one.
    pub(super) fn leave(&mut self, id: Option<&str>) -> Option<String> {
        if self.live.as_ref()?.id.as_str() == id.unwrap_or_default() {
            return None;
        }
        self.save(&|| false)
    }

    /// Before the read of `prompt`: a saved chat taken back where the prompt goes on from it LEAST tokens further than from
    /// what the engine holds (`here`). The log's line, or None.
    pub(super) fn fetch(&mut self, prompt: &[u32], marks: &[(usize, u64)], here: usize) -> io::Result<Option<String>> {
        let Server { m, shelf: Some(shelf), .. } = self else { return Ok(None) };
        let Some((i, s)) = shelf.best(prompt, marks).filter(|&(i, s)| shelf.all[i].states[s].pos >= here + LEAST) else { return Ok(None) };
        let (t0, k, folder) = (Instant::now(), &shelf.all[i], shelf.folder(&shelf.all[i].id));
        let (states, pos) = (&k.states[..=s], k.states[s].pos);
        let taken = (|| {
            let rows = crate::store::open_unbuffered(&folder.join("rows"))?;
            let files = states.iter().map(|s| crate::store::open_unbuffered(&folder.join(state_name(s.serial)))).collect::<io::Result<Vec<File>>>()?;
            let pictures: Vec<[usize; 3]> = k.pictures.iter().copied().filter(|p| p[0] < pos).collect();
            m.take_saved(&shelf.plan, states, &pictures, &k.held[..pos], &mut |piece, out| match piece {
                Piece::Rows(at) => read_at(&rows, at, out),
                Piece::State(i, at) => read_at(&files[i], at, out),
            })
        })();
        if let Err(e) = taken {
            // Its files are gone or cut: the chat is read as one that was never kept.
            shelf.let_go(&folder);
            self.live = None;
            (self.held.clear(), self.pictured.clear(), self.turns.clear());
            return Ok(Some(format!("a chat kept on the drive could not be taken back ({e}): it is let go, and the prompt is read")));
        }
        let bytes = shelf.plan.rows(pos) + states.len() as u64 * shelf.plan.state_bytes();
        let k = &mut shelf.all[i];
        k.used = SystemTime::now();
        let _ = File::options().append(true).open(folder.join("index")).and_then(|f| f.set_modified(k.used));
        self.live = named(&k.id).then(|| Live { id: k.id.clone(), clean: pos });
        self.held = k.held[..pos].to_vec();
        self.turns = k.turns.iter().filter(|t| t.to <= pos).cloned().collect();
        self.pictured = k.pictured.iter().copied().filter(|p| p.0 < pos).collect();
        Ok(Some(format!("a chat kept on the drive taken back: its first {pos} tokens of {}, {:.2} GB in {:.2} s", k.held.len(), bytes as f64 / 1e9, t0.elapsed().as_secs_f64())))
    }

    /// Writes what the drive lacks of the chat that the context holds, and where the chat is too short to be kept, of the
    /// start of every conversation (START). `hurry`: whether a request waits, to which the save gives way. The log's line,
    /// or None; a save that fails is said and changes nothing for the chat, which is read again as before.
    pub(super) fn save(&mut self, hurry: &dyn Fn() -> bool) -> Option<String> {
        let (t0, least, end) = (Instant::now(), self.shelf.as_ref()?.least(), self.held.len());
        if end == 0 || self.m.pos() != end {
            return None;
        }
        let live = self.live.as_mut()?;
        live.clean = live.clean.min(self.m.went_back().unwrap_or(usize::MAX));
        let id = live.id.clone();
        let ended = if end >= least { self.put(&id, end, hurry) } else { self.put_start(hurry) };
        match ended {
            Ok(Ended::Nothing) => None,
            Ok(Ended::Put(said)) => Some(format!("{said} in {:.2} s; the chats kept take {:.2} GB", t0.elapsed().as_secs_f64(), self.shelf.as_ref()?.bytes() as f64 / 1e9)),
            Ok(Ended::GaveWay) => Some(format!("saving the chat gave way to a request after {:.2} s", t0.elapsed().as_secs_f64())),
            Err(e) => {
                let shelf = self.shelf.as_mut()?;
                shelf.let_go(&shelf.folder(&id));
                self.live.as_mut()?.clean = 0;
                Some(format!("the chat could not be kept on the drive: {e}"))
            }
        }
    }

    /// The start of the context's conversation as a saved chat of its own, up to the last of the places where checkpoints
    /// stay before the person's first message, where no saved chat has it.
    fn put_start(&mut self, hurry: &dyn Fn() -> bool) -> io::Result<Ended> {
        let first = self.turns.first().map_or(self.held.len(), |t| t.from);
        let Some(end) = self.m.states().iter().rfind(|s| matches!(s.stay, Some(Stay::Start | Stay::Branch)) && s.pos <= first).map(|s| s.pos) else { return Ok(Ended::Nothing) };
        let shelf = self.shelf.as_ref().expect("a shelf");
        let covered = shelf.all.iter().any(|k| k.states.iter().any(|s| s.pos == end) && k.held[..end] == self.held[..end]);
        if covered || end < 1024 {
            return Ok(Ended::Nothing);
        }
        self.put(START, end, hurry)
    }

    /// The context's first `end` tokens as saved chat `id`: its rows that the drive lacks, its states that it lacks, then
    /// its index.
    fn put(&mut self, id: &str, end: usize, hurry: &dyn Fn() -> bool) -> io::Result<Ended> {
        let Server { m, shelf: Some(shelf), live, held, turns, pictured, parked, .. } = self else { return Ok(Ended::Nothing) };
        let (plan, folder) = (shelf.plan.clone(), shelf.folder(id));
        // A parked context of this chat no longer knows what its files hold (`set_aside`).
        parked.iter_mut().for_each(|slot| slot.live = slot.live.take().filter(|l| l.id != id));
        let mut live = live.as_mut().filter(|l| l.id == id);
        let old = shelf.all.iter().position(|k| k.id == id);
        // Of the chat's own files the drive has the first `clean` positions, where there are files of this layout at all.
        let clean = if folder.join("rows").is_file() && !shelf.others.iter().any(|o| o.0 == folder) { live.as_ref().map_or(0, |l| l.clean) } else { 0 };
        if clean == end && old.is_some_and(|i| shelf.all[i].held.len() == end) {
            return Ok(Ended::Nothing);
        }
        // The states: those chosen, and the end's, which is a checkpoint's where one stands there.
        let all = m.states();
        let ended = all.iter().find(|s| s.pos == end).cloned();
        let mut states = chosen(all, end, turns.iter().rfind(|t| t.to <= end).map(|t| t.from));
        let ends = match &ended {
            Some(s) => s.clone(),
            None if end == m.pos() => m.end(),
            None => return Ok(Ended::Nothing),
        };
        states.push(ends);
        let need = plan.rows(end) + states.len() as u64 * plan.state_bytes();
        if !shelf.room(id, need) {
            return Ok(Ended::Put(format!("the chat's {end} tokens are not kept: {:.2} GB would pass KEYHOLE_SAVED_GB {:.0} or leave less than {:.0} GB free on the drive", need as f64 / 1e9, shelf.cap as f64 / 1e9, FREE as f64 / 1e9)));
        }
        if shelf.others.iter().any(|o| o.0 == folder) {
            clear(&folder);
            shelf.others.retain(|o| o.0 != folder);
        }
        fs::create_dir_all(&folder)?;
        let old = shelf.all.iter().position(|k| k.id == id);
        let had: Vec<u64> = old.map_or(vec![], |i| shelf.all[i].states.iter().map(|s| s.serial).collect());
        // Its index speaks of rows that are now written over: it goes first.
        if let Some(i) = old.filter(|&i| shelf.all[i].held.len() > clean) {
            let _ = fs::remove_file(folder.join("index"));
            shelf.all.remove(i);
        }
        let rows = crate::store::write_unbuffered(&folder.join("rows"))?;
        rows.set_len(plan.rows(end))?;
        // Whole chunks, the one that the drive has a part of again from its first row.
        m.rows_whole()?;
        let (blocks, mut chunk, mut written) = (end.div_ceil(4), Pages::of(plan.chunk() as usize), 0u64);
        for from in (clean / CHUNK * (CHUNK / 4)..blocks).step_by(CHUNK / 4) {
            let (these, place) = (from..(from + CHUNK / 4).min(blocks), (4 * from / CHUNK) as u64 * plan.chunk());
            let to = (4 * these.end).min(end);
            if these.len() < CHUNK / 4 {
                chunk.bytes().fill(0); // the rows of positions the chat has not
            }
            m.rows_out(&plan, these, &mut |at, bytes| {
                chunk.bytes()[(at - place) as usize..][..bytes.len()].copy_from_slice(bytes);
                Ok(())
            })?;
            write_at(&rows, place, chunk.bytes())?;
            written += plan.chunk();
            if let Some(l) = &mut live {
                l.clean = to;
            }
            if to < end && hurry() {
                rows.sync_data()?;
                return Ok(Ended::GaveWay);
            }
        }
        rows.sync_data()?;
        let checkpoint = |s: &Saved| s.pos < end || ended.is_some();
        for s in states.iter().filter(|s| !had.contains(&s.serial)) {
            let file = crate::store::write_unbuffered(&folder.join(state_name(s.serial)))?;
            if !m.state_out(checkpoint(s).then_some(s.serial), &mut |at, bytes| {
                let mut pages = Pages::of(bytes.len());
                pages.bytes()[..bytes.len()].copy_from_slice(bytes);
                written += bytes.len() as u64;
                write_at(&file, at, pages.bytes())
            })? {
                return Err(io::Error::other("a checkpoint is gone"));
            }
            file.sync_data()?;
        }
        let mut kept = Kept {
            id: id.into(),
            held: held[..end].to_vec(),
            turns: turns.iter().filter(|t| t.to <= end).cloned().collect(),
            pictured: pictured.iter().copied().filter(|p| p.0 < end).collect(),
            pictures: m.pictures_held().into_iter().filter(|p| p[0] < end).collect(),
            states,
            bytes: 0,
            used: SystemTime::now(),
        };
        let index = index_of(&kept, &shelf.model, &plan);
        let mut file = File::create(folder.join("index.new"))?;
        file.write_all(&index)?;
        file.sync_all()?;
        drop(file);
        fs::rename(folder.join("index.new"), folder.join("index"))?;
        // The states no index speaks of any more.
        let names: Vec<String> = kept.states.iter().map(|s| state_name(s.serial)).collect();
        for entry in fs::read_dir(&folder)?.flatten() {
            if entry.file_name().to_str().is_some_and(|n| n.starts_with("state-") && !names.iter().any(|k| k == n)) {
                let _ = fs::remove_file(entry.path());
            }
        }
        kept.bytes = size(&folder);
        let what = if id == START { "the start of every conversation" } else { "the chat" };
        let said = format!("{what} kept on the drive: {end} tokens, {:.2} GB, of which {:.2} written", kept.bytes as f64 / 1e9, written as f64 / 1e9);
        shelf.all.retain(|k| k.id != id);
        shelf.all.push(kept);
        Ok(Ended::Put(said))
    }

    /// POST /keyhole/forget {"chat": ID}: a chat deleted by its client is no longer kept.
    pub(super) fn forget(&mut self, body: &[u8]) -> (u16, String) {
        let id = std::str::from_utf8(body).ok().and_then(|t| Json::parse(t).ok()).and_then(|j| j.get("chat").and_then(Json::str).map(str::to_string)).filter(|id| named(id));
        let Some(id) = id else { return (400, http::error("the body is {\"chat\": ID}, letters, digits and hyphens", "invalid_request_error", None)) };
        self.live.take_if(|l| l.id == id);
        self.parked.iter_mut().for_each(|slot| drop(slot.live.take_if(|l| l.id == id)));
        match (&mut self.shelf, &self.shelves) {
            (Some(shelf), _) => shelf.let_go(&shelf.folder(&id)),
            (None, Some((dir, _))) => clear(&dir.join(&id)), // kept before that was switched off (`keeps`)
            (None, None) => {}
        }
        (200, object([("forgotten", Json::Bool(true))]).to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> Plan {
        Plan { units: vec![64, 64, 16], state: vec![100, 20] }
    }

    fn state(serial: u64, pos: usize, stay: Option<Stay>) -> Saved {
        Saved { serial, pos, before: [Some(5), None], stay }
    }

    fn kept() -> Kept {
        let tools = vec![Tool { name: "Read".into(), description: "Reads \"a\" file\n".into(), parameters: Json::parse("{\"properties\":{\"n\":{\"default\":1.50}}}").unwrap() }];
        let said = |c: &str| Answer { reasoning: "hm\u{1f600}".into(), content: c.into(), calls: vec![Call { name: "Read".into(), arguments: "{\"path\": \"a\\\\b\"}".into() }] };
        Kept {
            id: String::new(),
            held: (0..5000).map(|i| i * 7 % 65_521).collect(),
            turns: vec![Turn { from: 100, to: 900, said: said("one"), tools: tools.clone() }, Turn { from: 1000, to: 5000, said: said("two"), tools }],
            pictured: vec![(300, 0xfedc_ba98_7654_3210)],
            pictures: vec![[300, 20, 11]],
            states: vec![state(u64::MAX - 3, 64, Some(Stay::Start)), state(9, 990, Some(Stay::Asked)), state(12, 5000, None)],
            bytes: 0,
            used: UNIX_EPOCH,
        }
    }

    /// An index read back is what was written, numbers of 64 bits and all; of another model or layout it is nobody's; cut
    /// anywhere, or with a state that is not where its tokens end, it is not whole.
    #[test]
    fn an_index_says_what_it_was_given() {
        let (k, plan) = (kept(), plan());
        let bytes = index_of(&k, "m1", &plan);
        let back = read_index(&bytes, "m1", &plan).unwrap().unwrap();
        assert!(back.held == k.held && back.states == k.states && back.pictured == k.pictured && back.pictures == k.pictures);
        assert_eq!(back.turns.len(), 2);
        for (a, b) in back.turns.iter().zip(&k.turns) {
            assert_eq!((a.from, a.to, &a.said.reasoning, &a.said.content, &a.said.calls), (b.from, b.to, &b.said.reasoning, &b.said.content, &b.said.calls));
            assert!(a.tools.len() == 1 && a.tools[0].name == b.tools[0].name && a.tools[0].description == b.tools[0].description && a.tools[0].parameters == b.tools[0].parameters);
        }
        assert!(read_index(&bytes, "m2", &plan).unwrap().is_none());
        assert!(read_index(&bytes, "m1", &Plan { units: vec![128, 64, 16], ..plan.clone() }).unwrap().is_none());
        for cut in [0, 7, 12, 40, bytes.len() / 2, bytes.len() - 1, bytes.len() - 4] {
            assert!(read_index(&bytes[..cut], "m1", &plan).is_err(), "cut at {cut}");
        }
        assert!(read_index(b"KHCHAT99aaaaaaaaaaaaaaaaaaaa", "m1", &plan).is_err());
    }

    /// A chat's name names a folder, and START is none's.
    #[test]
    fn a_name_is_letters_digits_and_hyphens() {
        assert!(named("m3k-2Af9") && named(&"a".repeat(64)));
        for bad in ["", "..", "a/b", "a\\b", "C:", "a b", "a.b", START, "é", &"a".repeat(65)] {
            assert!(!named(bad), "{bad}");
        }
    }

    /// A chat keeps the checkpoints that stay and the last one before the model's last turn; what a prompt goes on from is
    /// the last state at or before the place where it leaves the chat.
    #[test]
    fn a_prompt_goes_on_from_the_last_state_it_shares() {
        let all = vec![state(1, 1600, Some(Stay::Start)), state(2, 4000, None), state(3, 6000, Some(Stay::Asked)), state(4, 7000, None), state(5, 8000, None), state(6, 9000, None)];
        let places = |end, turn| chosen(all.clone(), end, turn).iter().map(|s| s.pos).collect::<Vec<_>>();
        assert_eq!(places(9500, Some(8100)), [1600, 6000, 8000]);
        assert_eq!(places(9000, Some(6500)), [1600, 6000], "the checkpoint at the end is the end's state");
        assert_eq!(places(9500, None), [1600, 6000]);
        let k = kept();
        assert_eq!([63, 64, 989, 990, 4999, 5000, 9000].map(|n| k.from(n).map(|i| k.states[i].pos)), [None, Some(64), Some(64), Some(990), Some(990), Some(5000), Some(5000)]);
    }

    #[test]
    fn the_chats_used_longest_ago_leave_for_room() {
        let at = |s: u64| UNIX_EPOCH + Duration::from_secs(s);
        let all = [(5, at(30)), (4, at(10)), (6, at(20))];
        assert_eq!(leaving(&all, 5, 20), Some(vec![]));
        assert_eq!(leaving(&all, 6, 20), Some(vec![1]));
        assert_eq!(leaving(&all, 12, 20), Some(vec![1, 2]));
        assert_eq!(leaving(&all, 20, 20), Some(vec![1, 2, 0]));
        assert_eq!(leaving(&all, 21, 20), None);
        assert_eq!(leaving(&[], 1, 20), Some(vec![]));
    }

    /// The files: bytes written at a place by several threads and read back unbuffered, a tail shorter than a page
    /// included; a folder cut short in a save cleared at the next start, one with a file that is not ours left with it.
    #[test]
    fn files_come_back_and_what_was_cut_short_goes() {
        let dir = std::env::temp_dir().join(format!("keyhole-saved-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("cut")).unwrap();
        let bytes: Vec<u8> = (0..9_000_123u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        let mut pages = Pages::of(bytes.len());
        pages.bytes()[..bytes.len()].copy_from_slice(&bytes);
        let file = crate::store::write_unbuffered(&dir.join("cut/rows")).unwrap();
        write_at(&file, 8192, pages.bytes()).unwrap();
        drop(file);
        let mut back = vec![0u8; bytes.len()];
        let file = crate::store::open_unbuffered(&dir.join("cut/rows")).unwrap();
        read_at(&file, 8192, &mut back).unwrap();
        assert!(back == bytes);
        assert!(read_at(&file, 8192, &mut vec![0u8; bytes.len() + PAGE]).is_err(), "past the file's end");
        assert!(read_at(&file, 1 << 30, &mut [0u8; 8]).is_err(), "far past it");
        drop(file);
        fs::create_dir_all(dir.join("theirs")).unwrap();
        fs::write(dir.join("theirs/notes.txt"), "a").unwrap();
        fs::create_dir_all(dir.join("whole")).unwrap();
        fs::write(dir.join("whole/index"), index_of(&kept(), "m1", &plan())).unwrap();
        fs::create_dir_all(dir.join("other")).unwrap();
        fs::write(dir.join("other/index"), index_of(&kept(), "m2", &plan())).unwrap();
        let mut shelf = Shelf::open(dir.clone(), 1 << 30, "m1".into(), plan()).unwrap();
        assert!(!dir.join("cut").exists() && dir.join("theirs/notes.txt").exists());
        assert_eq!((shelf.all.iter().map(|k| k.id.as_str()).collect::<Vec<_>>(), shelf.others.len()), (vec!["whole"], 1));
        // A smaller room: the ones used longest ago go, and nothing that is not a chat's.
        shelf.within(shelf.bytes());
        assert!(dir.join("whole").exists() && dir.join("other").exists());
        shelf.within(1);
        assert!(shelf.all.is_empty() && shelf.others.is_empty() && !dir.join("whole").exists() && !dir.join("other").exists() && dir.join("theirs/notes.txt").exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
