//! HTTP/1.1 as the server speaks it: a request read and checked, a reply, an event of a stream, an error.

use super::wire::Refusal;
use super::Api;
use crate::json::{object, Json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Shutdown, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The largest request body taken, in bytes. A conversation's pictures come with every request, whole: a session
/// in the app with 36 screenshots sent 34.4 MB, 33.8 MB of it the pictures, past the 32 MB of before (Anthropic's
/// API's own limit), and every request after was refused. A context of 262,144 tokens holds 256 pictures at their
/// 1,024 tokens, some 1 MB each as base64, so 512 MB leaves that room twice.
const MAX_BODY: usize = 512 << 20;

/// The bytes of request bodies the server holds at once (`Bodies`): those being read, those that wait in the model's line
/// and the one with the model, each by the size its head announced. Twice `MAX_BODY`: the largest request, with another as
/// large behind it. A request that would take the server past it is refused with 503 once its body has come (read and
/// dropped, never held), and the client may send it again when the requests before it are answered. Before, every body
/// was held whole whatever the others held, and room for a body was made as soon as its head announced it: six
/// connections that each announced 500 MB and sent 1 MB of it took 2.9 GB of RAM, on a PC whose engine locks 24 of its
/// 32 GB, where an allocation that fails ends the engine and the context it holds.
pub(super) const HELD_MOST: usize = 2 * MAX_BODY;

/// The bodies that are read at once (`Bodies`), of the requests the server would answer: a web page's, or another
/// device's without the key, are read and dropped, and never take a place. A client sends its body as soon as it
/// connects, and the largest comes through 127.0.0.1 in a second or two (`WAITS`), so eight are taken only by clients
/// that send slowly or at once; the ninth is refused with 503, as above.
pub(super) const READ_AT_ONCE: usize = 8;

/// The request bodies the server holds (`HELD_MOST`) and reads (`READ_AT_ONCE`), shared by the threads that read them.
#[derive(Debug, Default)]
pub(super) struct Bodies {
    held: AtomicUsize,    // bytes, as announced
    reading: AtomicUsize, // bodies being read
}

impl Bodies {
    /// The bytes held and the bodies being read, now.
    #[cfg(test)]
    pub(super) fn now(&self) -> (usize, usize) {
        (self.held.load(Relaxed), self.reading.load(Relaxed))
    }
}

/// A request body's share of `Bodies`: its bytes as its head announced them (or its chunks so far), given back when the
/// request is done with and dropped.
#[derive(Debug)]
pub(super) struct Hold {
    bytes: usize,
    of: Arc<Bodies>,
}

impl Hold {
    /// `more` bytes for this body, if the server has room for them within `HELD_MOST`.
    fn more(&mut self, more: usize) -> bool {
        let room = self.of.held.fetch_update(Relaxed, Relaxed, |held| held.checked_add(more).filter(|&h| h <= HELD_MOST));
        self.bytes += if room.is_ok() { more } else { 0 };
        room.is_ok()
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.of.held.fetch_sub(self.bytes, Relaxed);
    }
}

/// A body being read, one of `READ_AT_ONCE` (`past`: the place was not there), given back when the read ends.
struct Reading {
    of: Arc<Bodies>,
    past: bool,
}

impl Reading {
    fn new(of: &Arc<Bodies>) -> Reading {
        Reading { of: of.clone(), past: of.reading.fetch_add(1, Relaxed) >= READ_AT_ONCE }
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        self.of.reading.fetch_sub(1, Relaxed);
    }
}

/// Reads `n` bytes of `r` onto the end of `body`, which grows as they come and never ahead of them: by what it holds
/// already at most, from 1 MiB on, so that it is at most twice what has come and 1 MiB. Room for a whole body was made
/// as soon as its head announced it (`resize`, which also writes every byte of it), before a byte of it had come.
pub(super) fn grow(r: &mut impl Read, n: usize, body: &mut Vec<u8>) -> io::Result<()> {
    let (start, end) = (body.len(), body.len() + n);
    while body.len() < end {
        let step = (end - body.len()).min(body.len().max(1 << 20));
        body.reserve(step);
        let want = body.len() + step;
        r.by_ref().take(step as u64).read_to_end(body)?;
        if body.len() < want {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("it is cut off after {} of its {n} bytes", body.len() - start)));
        }
    }
    Ok(())
}

/// A request that did not come whole: in time (408, which clients send again by themselves) or at all.
fn bad(e: io::Error) -> Refusal {
    Refusal::new(if e.kind() == io::ErrorKind::TimedOut { 408 } else { 400 }, format!("the request could not be read: {e}"))
}

/// Reads `n` bytes of `r` and drops them.
fn skip(r: &mut impl Read, n: usize) -> Result<(), Refusal> {
    io::copy(&mut r.take(n as u64), &mut io::sink()).map(drop).map_err(bad)
}

/// A request's body as it comes: kept, growing as it comes (`grow`), while it is within `MAX_BODY` and `Bodies` has room
/// for it; else read to its end and dropped (`skip`), and the request refused once it has come (`refusal`).
struct Keep {
    kept: bool,                      // a body the server would answer, so far within the bounds
    past: Option<Refusal>,           // the refusal, where the body passed a bound
    hold: Hold,
    _reading: Option<Reading>,
}

impl Keep {
    /// A body to keep if `answered`: the server answers the request.
    fn new(answered: bool, bodies: &Arc<Bodies>) -> Keep {
        let reading = answered.then(|| Reading::new(bodies));
        let past = reading.as_ref().filter(|r| r.past).map(|_| Refusal::new(503, format!("the engine reads {READ_AT_ONCE} requests' bodies at once, and this one came beside them: send it again in a moment")));
        Keep { kept: answered && past.is_none(), past, hold: Hold { bytes: 0, of: bodies.clone() }, _reading: reading }
    }

    /// The body's next `n` bytes, from `r` onto `body`.
    fn take(&mut self, r: &mut impl Read, n: usize, body: &mut Vec<u8>) -> Result<(), Refusal> {
        if self.kept && n > MAX_BODY - body.len() {
            self.past = Some(Refusal::new(413, format!("the request's body is larger than {MAX_BODY} bytes: a conversation's pictures are sent whole with every request")));
        } else if self.kept && !self.hold.more(n) {
            self.past = Some(Refusal::new(503, format!("the engine holds the bodies of the requests before this one, and has no room for its {} MB beside them ({} MB at most): send it again once they are answered", (body.len() + n) >> 20, HELD_MOST >> 20)));
        }
        if self.kept && self.past.is_some() {
            (self.kept, *body) = (false, Vec::new());
        }
        if self.kept {
            grow(r, n, body).map_err(bad)
        } else {
            skip(r, n)
        }
    }
}

/// How long a request's head may take to come once the server has taken its connection, and then its body. A
/// socket's own timeout is for one read: a client that sent a byte every 59 seconds held its connection, and the
/// thread that reads it (`door.rs`), for as long as it liked. A client sends its request as soon as it connects;
/// 512 MB through 127.0.0.1 take a second or two.
pub(super) const WAITS: [Duration; 2] = [Duration::from_secs(10), Duration::from_secs(60)];

/// How long one write of a reply may wait for a client that does not read it: then the write fails and the reply
/// ends as one whose client has gone. A client that stops reading without closing its end filled the socket's
/// buffers, and the write waited for good.
pub(super) const WRITE_WAIT: Duration = Duration::from_secs(60);

/// How long a stream may say nothing before a line that only says it is alive goes out, when the server has a moment:
/// between the pieces of a prompt (Qwen's of up to 1,024 tokens take some 9 s each, so a prompt run whole is silent that
/// long at most), in a reply at each token that says nothing yet (a value or white space held back), and while a request
/// waits for the one before it (door.rs, `beside`). `Client::alive` is that line.
pub(super) const PING: Duration = Duration::from_secs(5);

/// A connection as the server takes it: no delay for small writes (a stream's events), and `WRITE_WAIT`.
pub(super) fn taken(s: &TcpStream) {
    let _ = s.set_nodelay(true);
    let _ = s.set_write_timeout(Some(WRITE_WAIT));
}

/// A connection's bytes, each read given what is left of the time until `until`, and none after it (`WAITS`).
struct Timed<'a> {
    s: &'a TcpStream,
    until: Instant,
}

impl Read for Timed<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "it did not come in time"));
        }
        self.s.set_read_timeout(Some(left))?;
        let mut s = self.s;
        s.read(buf).map_err(|e| match e.kind() {
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => io::Error::new(io::ErrorKind::TimedOut, "it did not come in time"),
            _ => e,
        })
    }
}

/// Seconds since 1970.
pub(super) fn now() -> usize {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as usize
}

pub(super) fn error(message: &str, kind: &str, code: Option<&str>) -> String {
    object([("error", object([("message", message.into()), ("type", kind.into()), ("param", Json::Null), ("code", code.map_or(Json::Null, Json::from))]))]).to_string()
}

pub(super) fn reply(s: &TcpStream, status: u16, body: &str) -> io::Result<()> {
    reply_with(s, status, "", body, false)
}

/// `reply` with `more` headers, each with its line's end; with `bare`, its head alone, as a HEAD is answered.
pub(super) fn reply_with(mut s: &TcpStream, status: u16, more: &str, body: &str, bare: bool) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    // What the engine has no room for now it has soon: clients that send again by themselves take the seconds from here.
    let soon = if status == 503 { "Retry-After: 2\r\n" } else { "" };
    s.write_all(format!("HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{soon}{more}Connection: close\r\n\r\n{}", body.len(), if bare { "" } else { body }).as_bytes())
}

/// `e` as one chunk of a chunked body.
pub(super) fn chunked(e: &str) -> String {
    format!("{:x}\r\n{e}\r\n", e.len())
}

/// A streamed reply's events on their way to the client: gathered while a pass of the model writes its tokens (`push`),
/// and sent behind it in one write (`send`). A write a token, and a look at the connection a token, stood between the
/// GPU's passes: some 0.2 ms of a pass of 16.
pub(super) struct Outbox<'a> {
    s: &'a TcpStream,
    held: String,
}

impl<'a> Outbox<'a> {
    pub(super) fn new(s: &'a TcpStream) -> Outbox<'a> {
        Outbox { s, held: String::new() }
    }
    /// One event's bytes, as one chunk of a chunked body.
    pub(super) fn push(&mut self, e: &str) {
        self.held += &chunked(e);
    }
    pub(super) fn is_empty(&self) -> bool {
        self.held.is_empty()
    }
    /// Sends what is held. Whether the client still takes it.
    pub(super) fn send(&mut self) -> bool {
        let sent = self.held.is_empty() || (&mut &*self.s).write_all(self.held.as_bytes()).is_ok();
        self.held.clear();
        sent
    }
}

/// Whether the client has closed its end or reset the connection. What it sends while it waits (a line's end behind its
/// body, a second request before the first is answered) is read and let go, since the connection ends with the answer: it
/// was only looked at, and hid the end that came behind it, so a reply was written whole for a client that had gone.
pub(super) fn gone(s: &TcpStream) -> bool {
    let mut b = [0u8; 4096];
    let _ = s.set_nonblocking(true);
    let gone = (0..64).find_map(|_| match (&mut &*s).read(&mut b) {
        Ok(0) => Some(true),
        Ok(_) => None, // and what is behind it
        Err(e) => Some(!matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted)),
    });
    let _ = s.set_nonblocking(false);
    gone.unwrap_or(false)
}

/// Why a request is not answered, if it comes from a web page (the module's documentation): by its `Host`
/// and `Origin` headers as sent, in lower case. A program that sends no `Host` is answered: a browser
/// always sends one.
pub(super) fn foreign(host: Option<&str>, origin: Option<&str>) -> Option<&'static str> {
    if origin.is_some() {
        return Some("requests from web pages are not answered: this one has an Origin header");
    }
    let host = host?;
    let name = match host.rsplit_once(':') {
        Some((name, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => host,
    };
    (!matches!(name, "127.0.0.1" | "localhost" | "[::1]")).then_some("requests are answered under 127.0.0.1, localhost or [::1] only: this one's Host is another name")
}

/// Why a request that came `from` there is not answered, with the status that says so; `header` gives its headers as sent.
/// A web page's never is (`foreign`). This PC's programs need nothing else. Another device's reach the server only where
/// its start was given a `key` (`KEYHOLE_LAN_KEY`, cli/serve.rs), and must send it, as OpenAI's API takes one
/// (`Authorization: Bearer KEY`) or as Anthropic's does (`x-api-key: KEY`). The name they call this PC by does not matter
/// then: a page that made a name point here does not know the key.
pub(super) fn refused<'a>(from: IpAddr, header: impl Fn(&str) -> Option<&'a str>, key: &str) -> Option<(u16, &'static str)> {
    let (here, lower) = (from.is_loopback(), |name| header(name).map(str::to_ascii_lowercase));
    if let Some(why) = foreign(lower("host").filter(|_| here).as_deref(), lower("origin").as_deref()) {
        return Some((403, why));
    }
    let bearer = header("authorization").and_then(|v| v.split_once(' ')).filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer")).map(|(_, given)| given.trim());
    // Compared whole, so that how long it takes does not tell how much of a guess was right.
    let same = |given: &str| !key.is_empty() && given.len() == key.len() && given.bytes().zip(key.bytes()).fold(0, |unlike, (a, b)| unlike | (a ^ b)) == 0;
    let known = here || [bearer, header("x-api-key")].into_iter().flatten().any(same);
    (!known).then_some((401, "another device's programs need the key this PC's Keyhole shows for them: as the API key, or in a header Authorization: Bearer KEY or x-api-key: KEY"))
}

/// A request's head: its first line's method and path, and its headers.
#[derive(Debug)]
pub(super) struct Head {
    pub(super) method: String,
    pub(super) path: String,
    headers: Vec<String>,
}

impl Head {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find_map(|l| l.split_once(':').filter(|(k, _)| k.trim().eq_ignore_ascii_case(name)).map(|(_, v)| v.trim()))
    }

    /// The API it asks by, in whose shape it is refused: Anthropic's where its path is of that API or it names that API's
    /// version, as every client of it does; else OpenAI's.
    pub(super) fn api(&self) -> Api {
        let route = self.path.strip_prefix("/v1").unwrap_or(&self.path);
        match route.starts_with("/messages") || self.header("anthropic-version").is_some() {
            true => Api::Messages,
            false => Api::Chat,
        }
    }
}

/// A request read whole: its head, its body, and its share of the bodies the server holds.
#[derive(Debug)]
pub(super) struct Heard {
    pub(super) head: Head,
    pub(super) body: Vec<u8>,
    pub(super) hold: Hold,
}

/// A request that is refused before it reaches a handler, in the shape of the API it asked by.
#[derive(Debug)]
pub(super) struct Unheard {
    pub(super) why: Refusal,
    pub(super) api: Api,
}

/// What a client is told that greets the engine as a TLS server: its address was written with https.
pub(super) const TLS: &str = "the connection speaks TLS, and the engine does not: its address begins with http://, not https://";

/// A request's head from `r`. Its bytes need not be UTF-8: a header may hold a name in another encoding (a folder's, a
/// person's), and one that did had the request refused. None where nothing came at all: a connection made ahead, or to
/// see whether anybody listens.
fn read_head(r: &mut BufReader<Timed>) -> Result<Option<Head>, Refusal> {
    let (mut lines, mut head): (Vec<String>, _) = (vec![], r.take(64 << 10));
    loop {
        if lines.is_empty() {
            match head.fill_buf() {
                Ok([]) | Err(_) => return Ok(None),
                Ok([0x16, ..]) => return Err(Refusal::new(400, TLS)),
                Ok(_) => {}
            }
        }
        let mut line = vec![];
        if head.read_until(b'\n', &mut line).map_err(bad)? == 0 {
            return Err(Refusal::new(400, "the request's header is cut off, or longer than 64 KiB"));
        }
        let line = String::from_utf8_lossy(&line);
        let line = line.trim_end_matches(['\r', '\n']);
        match (line.is_empty(), lines.is_empty()) {
            (true, true) => {} // empty lines before the request line are allowed
            (true, false) => break,
            _ => lines.push(line.to_string()),
        }
    }
    let mut first = lines[0].split(' ');
    let (method, path) = (first.next().unwrap_or("").to_string(), first.next().unwrap_or("").to_string());
    Ok(Some(Head { method, path, headers: lines.split_off(1) }))
}

/// A request read from its connection, its head within `waits[0]` and then its body within `waits[1]` (`WAITS`), with its
/// share of `bodies` (`Hold`); or what to refuse it with, or None where its client said nothing and is told nothing. `key`:
/// what another device must send (`refused`).
pub(super) fn read_request(s: &TcpStream, waits: [Duration; 2], key: &str, bodies: &Arc<Bodies>) -> Result<Heard, Option<Unheard>> {
    let mut r = BufReader::new(Timed { s, until: Instant::now() + waits[0] });
    let head = read_head(&mut r).map_err(|why| Unheard { why, api: Api::Chat })?.ok_or(None)?;
    r.get_mut().until = Instant::now() + waits[1];
    match read_body(&mut r, s, &head, key, bodies) {
        Ok((body, hold)) => Ok(Heard { head, body, hold }),
        Err(why) => Err(Some(Unheard { why, api: head.api() })),
    }
}

/// The body of the request of `head`, from `r`.
fn read_body(r: &mut BufReader<Timed>, s: &TcpStream, head: &Head, key: &str, bodies: &Arc<Bodies>) -> Result<(Vec<u8>, Hold), Refusal> {
    let header = |name: &str| head.header(name);
    if header("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
        let _ = (&mut &*s).write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    // A request from a web page, or from another device without the key, is refused once its body is read, though nothing looks at it: a connection closed on
    // unread bytes is reset, and the client would see that in place of the refusal. Its body is read and dropped, never
    // held: a page could otherwise have the server make room for 512 MB with every request it sends.
    let refused = refused(s.peer_addr().map_or(Ipv4Addr::UNSPECIFIED.into(), |a| a.ip()), header, key);
    // A body past MAX_BODY, or one the server has no room for now, is read to its end and dropped before the refusal, for
    // the same reason (the app said "The engine does not answer"). A body kept grows as it comes (`Keep`).
    let chunked = header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let length: Option<usize> = match header("content-length").filter(|_| !chunked) {
        Some(n) => Some(n.parse().map_err(|_| Refusal::new(400, format!("Content-Length is not a number: {n}")))?),
        None => None,
    };
    let mut keep = Keep::new(refused.is_none() && (chunked || length.is_some_and(|n| n > 0)), bodies);
    let mut body = vec![];
    if chunked {
        loop {
            let mut size = String::new();
            r.by_ref().take(1024).read_line(&mut size).map_err(bad)?;
            let n = usize::from_str_radix(size.split(';').next().unwrap().trim(), 16).map_err(|_| Refusal::new(400, format!("a chunk's size is not a hexadecimal number: {size:?}")))?;
            if n == 0 {
                break; // trailers, if any, are let go (`gone`): the connection closes after the answer
            }
            keep.take(r, n, &mut body)?;
            r.read_exact(&mut [0; 2]).map_err(bad)?; // the chunk's CRLF
        }
    } else if let Some(n) = length {
        keep.take(r, n, &mut body)?;
    }
    if let Some((status, why)) = refused {
        return Err(Refusal::new(status, why));
    }
    if let Some(past) = keep.past {
        return Err(past);
    }
    if let Some(packed) = header("content-encoding").filter(|v| ["gzip", "deflate", "br", "zstd"].iter().any(|p| v.eq_ignore_ascii_case(p))) {
        return Err(Refusal::new(415, format!("the body is compressed (Content-Encoding: {packed}): send it as it is")));
    }
    Ok((body, keep.hold))
}

/// How long a refused client is still listened to (`linger`).
const LINGER: Duration = Duration::from_secs(2);

/// What a client still sends once it is refused, read and let go for a moment: a connection closed on bytes that nobody
/// has read is reset, and the client sees that in place of the refusal. So a head too long, or a chunk without a size, looked
/// like a server that had broken off.
pub(super) fn linger(s: &TcpStream) {
    let _ = s.shutdown(Shutdown::Write);
    let _ = io::copy(&mut Timed { s, until: Instant::now() + LINGER }, &mut io::sink());
}
