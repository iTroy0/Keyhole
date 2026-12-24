"""Does a client that goes end the prompt's read? A long conversation's request cut by its client, then other requests,
in one server, as a client that stops sends them.

    python -I lab/gone.py ENGINE MODEL.gguf WARM.bin [ENGINE FLAGS...]

Starts `ENGINE serve MODEL.gguf WARM.bin --port 8095 FLAGS`, waits until it answers, sends the requests below through
the Messages API and stops the server. Python's standard library only; temperature 0. Exits 1 if a check fails. One
rig job, about 100 s on Qwen4-35B-A3B's 4-bit-experts file with `--ctx 32768 --vram-gb 9 --still`.

  1. A long conversation (a pasted file: a prompt of about 20,000 tokens) whole: the context grows as far as it will
     here. Where VRAM's experts sit follows that growth, and it is the order in which a token's experts are summed: two
     reads give the same bits only after the same growth (this first read, made while it grew, is not compared), so
     every read below comes after it.
  2. Another conversation with the same system text and tools, a short question: the context leaves the long one.
  3. The long conversation, streamed, read from where the system text and the tools end; the client closes its
     connection 3 s into the read. The server's line of record must say that the client went away while the prompt was
     read, with fewer tokens read than the prompt has.
  4. The short conversation, sent at once: it must be answered in a few seconds, not after the whole of 3's read (an
     engine before this change read 3 to its end first).
  5. The long conversation cut 3 s in once more, then at once
  6. the same request whole: it is read from where 5's read stopped (its kept tokens are those 5's line says the
     context keeps).
  7. The short conversation, then 8. the long one whole, read from where the system text and the tools end: its reply
     must be 6's, which was read in two parts. (Replies are checked with `--still` among the flags, which keeps VRAM's
     experts as the context fills; else numbers only. With KEYHOLE_TRACE set, 6's and 8's layers are the same bits.)
"""
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time

PORT = 8095
SYSTEM = (
    "You are a coding assistant at work in a project folder on the person's computer. You read and change the "
    "project's files with the tools, run its commands, and say what you did. Be brief. The project folder is "
    "/work/project. Today is 2026-12-08."
)
TOOLS = [{"name": "Read", "description": "Read a file of the project. Returns its lines, each with its number.",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string", "description": "The file's path"}}, "required": ["path"]}},
         {"name": "Bash", "description": "Run a command in the shell, in the project folder, and return what it printed.",
          "input_schema": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run"}}, "required": ["command"]}}]
WORDS = ["amber", "brisk", "calm", "dusty", "early", "faint", "green", "heavy", "ivory", "jagged", "keen", "late", "mild"]
THINGS = ["anchor", "bridge", "candle", "dial", "engine", "funnel", "gasket", "hinge", "inlet", "jack", "kettle"]
REQUEST = re.compile(r"^msg_(\d+): (\d+) prompt tokens, (\d+) kept, (\d+) run in ([\d.]+) s")
GONE = re.compile(r"^msg_(\d+): (\d+) prompt tokens, (\d+) kept, (\d+) run in ([\d.]+) s .*the client went away while the prompt was read: the context keeps its first (\d+) tokens")
START = re.compile(r"^msg_(\d+): the system text and the tools end at token (\d+)")
failed, log = [], []  # the checks that failed; the server's output


def check(ok, what):
    print(f"  {'ok' if ok else 'FAILED'}: {what}")
    if not ok:
        failed.append(what)


def body(messages, limit=16, stream=False):
    return dict(model="keyhole", system=SYSTEM, tools=TOOLS, messages=messages, max_tokens=limit, temperature=0, output_config={"effort": "low"}, stream=stream)


def post(path, payload):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    conn.request("POST", path, body=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    reply = json.loads(r.read().decode())
    conn.close()
    assert r.status == 200, (r.status, reply)
    return reply


def served(pattern, n, tries=1):
    """The line of the server's log about request n that `pattern` matches, waited for `tries` tenths of a second; None if none."""
    for _ in range(tries):
        for line in reversed(log):
            if (m := pattern.match(line)) and int(m[1]) % 100000 == n:  # the last five digits count the requests
                return m
        time.sleep(0.1)


def stock(n):
    """A file of n lines, no two alike."""
    return "\n".join(f"{k}: the {WORDS[(7 * k) % 13]} {THINGS[(3 * k) % 11]} on shelf {k % 17} was counted {(k * 37) % 101} times." for k in range(1, n + 1))


def cut(n, messages, after):
    """Sends request n streamed, and closes the connection `after` seconds after the stream's head, which the server
    sends before it reads the prompt. A socket of its own: http.client lets go of one whose answer says it closes."""
    data = json.dumps(body(messages, stream=True)).encode()
    sock = socket.create_connection(("127.0.0.1", PORT), timeout=300)
    sock.sendall(f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = sock.recv(4096)
        assert chunk, "the server closed the connection before the stream's head"
        head += chunk
    assert head.startswith(b"HTTP/1.1 200"), head[:80]
    time.sleep(after)
    sock.shutdown(socket.SHUT_RDWR)
    sock.close()


def ask(n, what, messages):
    """Sends request n whole; prints and gives its reply's text, its wall time and the log's numbers (prompt, kept, read, seconds)."""
    t = time.time()
    reply = post("/v1/messages", body(messages))
    wall = time.time() - t
    line = served(REQUEST, n, 50)
    prompt, kept, read, seconds = int(line[2]), int(line[3]), int(line[4]), float(line[5])
    print(f"== request {n}, {what}: answered in {wall:.2f} s; {prompt} prompt tokens, {kept} kept, {read} read in {seconds:.2f} s")
    return "".join(b.get("thinking", "") + b.get("text", "") for b in reply["content"]), wall, prompt, kept


def session(still):
    question = "What does the line for shelf 5 say? Quote it."
    long = lambda lines: [{"role": "user", "content": f"Here is the stock list:\n\n{stock(lines)}\n\n{question}"}]
    short = [{"role": "user", "content": "Which tools can you use? Name them."}]
    bare = post("/v1/messages/count_tokens", body(long(0)))["input_tokens"]
    lines = 800
    for _ in range(3):  # as many lines as make the prompt about 20,000 tokens, counted by the server
        counted = post("/v1/messages/count_tokens", body(long(lines)))["input_tokens"]
        lines = max(1, round(lines * (20000 - bare) / (counted - bare)))
    print(f"== the long conversation's file: {lines} lines, a prompt of {post('/v1/messages/count_tokens', body(long(lines)))['input_tokens']} tokens")

    # The long conversation whole first: the context grows as far as it will here, and VRAM's experts take the places
    # they keep from then on. Where they sit is the order in which a token's experts are summed, so two reads give the
    # same bits only after the same growth: this one, made while it grew, is not compared.
    ask(1, "the long conversation whole, which takes the context's room for its length", long(lines))
    start = served(START, 1)
    ask(2, "another conversation, so that the context leaves the long one", short)

    cut(3, long(lines), 3.0)
    said, wall, _, _ = ask(4, "the other conversation, sent as soon as the long one's client went away", short)
    gone = served(GONE, 3, 50)
    check(gone is not None and int(gone[4]) < int(gone[2]) - int(gone[3]), "the cut request's read ended when its client went away, short of its prompt"
          + (f": {gone[4]} of {int(gone[2]) - int(gone[3])} tokens read, the context keeps {gone[6]}" if gone else ""))
    check(wall < 8, f"the other conversation was answered in {wall:.2f} s, not after the cut one's whole read")

    cut(5, long(lines), 3.0)
    resumed, _, _, kept = ask(6, "the long conversation whole, at once after its cut", long(lines))
    gone = served(GONE, 5, 50)
    check(gone is not None and kept == int(gone[6]), "it is read from where the cut read stopped"
          + (f": {kept} kept, as the cut request's line says ({gone[6]})" if gone else ""))

    ask(7, "the short conversation again", short)
    whole, _, _, kept = ask(8, "the long conversation whole, read from where the system text and the tools end", long(lines))
    print(f"== the long conversation's replies, read in two parts (6) and whole (8): {'the same' if resumed == whole else 'not the same'}: {resumed[:70]!r} / {whole[:70]!r}")
    if still:
        check(resumed == whole, "the reply of the read in two parts is the reply of the whole read")
    check(start is not None and kept == int(start[2]), f"the whole read went from the system text's end ({kept} kept)")


def main(engine, model, warm, *flags):
    sys.stdout.reconfigure(encoding="utf-8")
    engine = os.path.abspath(engine)  # Windows does not find a program by a relative path with slashes
    t0 = time.time()
    proc = subprocess.Popen([engine, "serve", model, warm, "--port", str(PORT), *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    threading.Thread(target=lambda: log.extend(line.rstrip("\n") for line in proc.stdout), daemon=True).start()
    try:
        while True:
            assert proc.poll() is None and time.time() - t0 < 120, "the server did not come up:\n" + "\n".join(log)
            try:
                conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
                conn.request("GET", "/v1/models")
                conn.getresponse().read()
                break
            except OSError:
                time.sleep(0.5)
        print(f"== engine serve {' '.join(flags)}: up in {time.time() - t0:.1f} s")
        session("--still" in flags)
    finally:
        proc.terminate()
        proc.wait()
        time.sleep(0.2)
        print("== the server's log: how it started, and every request's lines of record")
        print("\n".join(line for line in log if re.match(r"msg_\d+: \d+ prompt tokens|serving |loaded in ", line) or "experts in VRAM" in line))
    print(f"{'all checks passed' if not failed else f'{len(failed)} checks failed'} in {time.time() - t0:.0f} s; the server is stopped")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
