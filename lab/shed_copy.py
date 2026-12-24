"""Does the model, on a shed history, write the server's note into a new call? A replay of a real session's shape.

    python -I lab/shed_copy.py ENGINE MODEL.gguf WARM.bin [--until S] [--shed MARK] [--body REQUEST.json] [--counts] [ENGINE FLAGS...]

Starts `ENGINE serve MODEL.gguf WARM.bin --port 8094 --shed MARK --shed-whole 2 FLAGS` (MARK 8000 unless given), waits
until it answers, and sends one request again and again until S seconds have passed since the start (150 unless
given), then stops the server. Python's standard library only. One rig job.

The request is a client's history written by this script (or, with `--body`, a request saved as JSON: the Messages
API's body), in the shape of a real session of Claude Code on the engine in which 5 of 23 calls were the server's
note in place of a command (results/clients.md, "The server's note in a new call"): the person asks for a small web
page in a folder; the assistant lists the folder (a short command), writes index.html, a stylesheet and a module
(files' text: long arguments), patches the module with a Python script in a heredoc (a long command), writes
main.js, and writes a last module as that session wrote its largest: the reply's limit cut the call before its path,
the file writer kept the text, a call with the path and no content wrote it, and a third call appended the rest. The
files' text is this repository's own app page (app/web). The history crosses MARK, so the server sheds it at the
first request: the six oldest steps in the short form, the two newest whole. The model is then to write its next
step. (This history did not bring the model to copy the note: 0 of 23 replies, three histories tried; the real
session's own request did, in 3 of 17. Its record says so.)

Each reply is streamed as Claude Code takes it, at the model file's sampling (temperature 1 for Flash-Next), so
every reply is another draw. A reply's calls, as the client got them, are sorted:
  - note: a string among its arguments holds the server's words for text no longer shown, or is `…` (`NOTE`);
  - missing: a call of Bash without a command, of a file writer without content, of Read or Edit without what
    they need;
  - sound: any other call;
  - and a reply without a call.
And for each reply the server's line, if it held a turn back (a call that held its mark, which it never sends: the
model wrote on after the server's answer, engine/src/server/generate.rs). `--counts` prints the kinds and the tools'
names only, not what the calls hold (for a request from a session that is not this repository's). The server's
lines of record for the shed and for every turn held back are printed at the end.
"""
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time

PORT, MARK, WHOLE = 8094, 8000, 2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "app", "web")
DIR = "C:\\work\\chat-page"
# The server's words for text it no longer shows, in any of its notes (engine/src/server/shed.rs), and the
# start of an old note as the model copied it ("[97 characters of this argument ...").
NOTE = re.compile(r"no longer shown|server's note|shortened this earlier step|characters of this (argument|result)|^\s*…\s*$", re.M)
SYSTEM = [
    {"type": "text", "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK."},
    {"type": "text", "text": f"CWD: {DIR}\nDate: 2026-12-04"},
    {"type": "text", "text": 'Write and append files with the mcp__files__write tool (mode "append" adds to a file). Never write file content through the shell (heredoc, echo, cat): long shell text fails on this system.'},
]
TOOLS = [
    {"name": "Bash", "description": "Executes a given bash command and returns its output. The working directory persists between commands.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to execute"},
                                                       "timeout": {"type": "number", "description": "Optional timeout in milliseconds (max 600000)"},
                                                       "description": {"type": "string", "description": "Clear, concise description of what this command does in active voice"}},
                      "required": ["command"]}},
    {"name": "Edit", "description": "Performs exact string replacements in files. Read the file first; old_string must match it exactly.",
     "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"},
                                                       "replace_all": {"type": "boolean", "default": False}},
                      "required": ["file_path", "old_string", "new_string"]}},
    {"name": "Read", "description": "Reads a file from the local filesystem. Returns its lines, each with its number.",
     "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "offset": {"type": "number"}, "limit": {"type": "number"}}, "required": ["file_path"]}},
    {"name": "mcp__files__write", "description": "Write a text file in the working folder. Use this, not a shell command, to create a file, and to write a long file in parts (create, then append). Give path and mode before content.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "mode": {"type": "string", "enum": ["create", "append", "replace"]},
                                                       "content": {"type": "string"}, "cut_by_limit": {"type": "string", "description": "set by the server, never by you"}},
                      "required": ["path"]}},
]
ASK = (f"In this folder ({DIR}), build a small chat page with no build step: index.html, styles/base.css, ES modules under ui/, "
       "and main.js to start them. Write each file, fix what needs fixing, and check every module's syntax with node --check.")
PATCH = """cd "C:\\work\\chat-page" && python - <<'PY'
p = 'ui/items.js'
s = open(p, encoding='utf-8').read()
s = s.replace("export function writing(node, item) {", "export function writing(node, item) {\\n    if (!node) return;")
s = s.replace("const rows = [];", "const rows = [];  // the item's rows, in order")
s = s.replace("item.text ?? ''", "String(item.text ?? '')")
s = s.replace("node.textContent = text;", "node.textContent = text.trimEnd();")
s = s.replace("setTimeout(tick, 1000);", "setTimeout(tick, 1000 - (Date.now() % 1000));")
s = s.replace("return el('span', 'seconds', seconds(ms));", "return el('span', 'seconds', seconds(Math.max(0, ms)));")
open(p, 'w', encoding='utf-8').write(s)
print('patched')
PY"""


def text(name):
    with open(os.path.join(WEB, name), encoding="utf-8") as f:
        return f.read()


def wrote(path, content):
    return f"wrote {len(content)} characters: {path} now holds {len(content)} characters in {content.count(chr(10)) + (not content.endswith(chr(10)))} lines"


def history():
    """The person's request and eight steps, as Claude Code sends them back: each step's thinking, its call, its result."""
    steps = [
        ("The folder may hold files already: I list it first.", "Bash", {"command": f'ls -la "{DIR}"', "description": "List files in the working folder"},
         "total 0\ndrwxr-xr-x 1 user 197121 0 Dec  4 09:12 .\ndrwxr-xr-x 1 user 197121 0 Dec  4 09:11 .."),
    ]
    written = lambda think, name, content: (think, "mcp__files__write", {"path": f"{DIR}\\{name.replace('/', chr(92))}", "mode": "create", "content": content}, wrote(name.replace("/", "\\"), content))
    for think, name in [("The folder is empty. I start with index.html: the page's frame, its stylesheets and main.js as a module.", "index.html"),
                        ("Next the stylesheet the page links first.", "styles/base.css"),
                        ("Now the conversation's items, ui/items.js.", "ui/items.js")]:
        steps.append(written(think, name, text(name)))
    steps.append(("items.js needs a few small fixes: a missing node, the seconds of a running item, the text's end. A short Python script patches them.",
                  "Bash", {"command": PATCH, "description": "Patch items.js: guard a missing node, round the seconds, trim the text"}, "patched"))
    # The next module, written as that session wrote its largest one: the reply's limit cut the call before its path
    # (the file writer keeps the text and asks for the path), the call with the path wrote what was kept, and a third
    # call appended the rest. The writer's answers are its own words (app/tools/files.mjs).
    log = text("ui/log.js")
    cut = log.index("\n", len(log) * 3 // 4) + 7  # inside a line, as a limit cuts
    head, rest, name = log[:cut], log[cut:], "ui\\log.js"
    kept, frag = head[:head.rindex("\n") + 1], head[head.rindex("\n") + 1:]
    steps.append(("Next the log of the conversation, ui/log.js: the scrolling, the jump to the newest item, the items themselves.", "mcp__files__write", {"content": head, "cut_by_limit": "content"},
                  f"failed: the reply's length limit cut this call off before its path, so nothing was written. Do not send the content again, it is remembered ({len(head)} characters). Reply with a call that has the path, the mode, and no content parameter"))
    steps.append(("The content is remembered: I send the path and the mode.", "mcp__files__write", {"path": f"{DIR}\\{name}", "mode": "create"},
                  f"the reply's length limit cut this call off: {name} now holds {len(kept)} characters in {kept.count(chr(10))} lines. The content stopped inside this line:\n{frag}\nGo on from exactly where it stops, in a call with mode \"append\"; do not write again what the file holds"))
    steps.append(("I append the rest of log.js, from exactly where it stopped.", "mcp__files__write", {"mode": "append", "path": f"{DIR}\\{name}", "content": frag + rest},
                  f"appended {len(frag + rest)} characters: {name} now holds {len(log)} characters in {log.count(chr(10))} lines"))
    messages = [{"role": "user", "content": ASK}]
    for k, (think, name, arguments, result) in enumerate(steps):
        messages += [{"role": "assistant", "content": [{"type": "thinking", "thinking": think, "signature": "keyhole"}, {"type": "tool_use", "id": f"toolu_{k}", "name": name, "input": arguments}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_{k}", "content": result}]}]
    return messages


def post(path, body):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    conn.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    reply = json.loads(r.read().decode())
    conn.close()
    assert r.status == 200, (r.status, reply)
    return reply


def streamed(body):
    """A streamed reply's blocks, as a client puts them together: thinking, text, and calls with their input as sent."""
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    conn.request("POST", "/v1/messages", body=json.dumps(dict(body, stream=True)).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    assert r.status == 200, r.status
    blocks, stop, usage = {}, None, {}
    for line in r.read().decode().splitlines():
        if not line.startswith("data: "):
            continue
        e = json.loads(line[6:])
        if e["type"] == "content_block_start":
            blocks[e["index"]] = dict(e["content_block"], json="")
        elif e["type"] == "content_block_delta":
            d, b = e["delta"], blocks[e["index"]]
            if d["type"] == "input_json_delta":
                b["json"] += d["partial_json"]
            elif d["type"] == "text_delta":
                b["text"] = b.get("text", "") + d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + d["thinking"]
        elif e["type"] == "message_delta":
            stop, usage = e["delta"]["stop_reason"], e["usage"]
    conn.close()
    return [blocks[k] for k in sorted(blocks)], stop, usage


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)


def sort(call):
    """note, missing or sound, for a call as the client took it (its input, or the raw text that did not parse)."""
    raw = call["json"]
    try:
        given = json.loads(raw or "{}")
    except ValueError:
        given = None
    if NOTE.search(raw) or (given is not None and any(NOTE.search(s) for s in strings(given))):
        return "note"
    if not isinstance(given, dict):
        return "unparsed"
    need = {"Bash": ["command"], "Read": ["file_path"], "Edit": ["file_path", "old_string", "new_string"], "mcp__files__write": ["path", "content"]}.get(call["name"], [])
    if any(not str(given.get(k, "")).strip() for k in need):
        return "missing"
    return "sound"


def shown(call):
    try:
        given = json.loads(call["json"] or "{}")
    except ValueError:
        return repr(call["json"][:100])
    main = given.get("command") or given.get("path") or given.get("file_path") or json.dumps(given)
    return repr(str(main)[:100])


def main(engine, model, warm, *flags):
    sys.stdout.reconfigure(encoding="utf-8")
    flags = list(flags)

    def option(name, default, kind=str):
        if name not in flags:
            return default
        k = flags.index(name)
        value = kind(flags[k + 1])
        del flags[k:k + 2]
        return value
    until, mark, saved = option("--until", 150.0, float), option("--shed", MARK, int), option("--body", None)
    counts_only = "--counts" in flags
    if counts_only:
        flags.remove("--counts")
    engine = os.path.abspath(engine)
    t0 = time.time()
    log = []
    proc = subprocess.Popen([engine, "serve", model, warm, "--port", str(PORT), "--shed", str(mark), "--shed-whole", str(WHOLE), *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    threading.Thread(target=lambda: log.extend(line.rstrip("\n") for line in proc.stdout), daemon=True).start()
    counts = {"note": 0, "missing": 0, "sound": 0, "unparsed": 0, "no call": 0}
    trials = held = 0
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
        print(f"== engine serve --shed {mark} --shed-whole {WHOLE} {' '.join(flags)}: up in {time.time() - t0:.1f} s" + (f"; KEYHOLE_SHED_NOTE={os.environ['KEYHOLE_SHED_NOTE']}" if "KEYHOLE_SHED_NOTE" in os.environ else ""))
        if saved:
            with open(saved, encoding="utf-8") as f:
                body = json.load(f)
        else:
            body = dict(model="keyhole", system=SYSTEM, tools=TOOLS, messages=history(), max_tokens=2048, output_config={"effort": "medium"})
        count = post("/v1/messages/count_tokens", body)
        print(f"== the history: {len(body['messages'])} messages, counted {count}")
        while time.time() - t0 < until:
            t = time.time()
            blocks, stop, usage = streamed(body)
            trials += 1
            calls = [b for b in blocks if b["type"] == "tool_use"]
            sorts = [sort(c) for c in calls]
            for s in sorts:
                counts[s] += 1
            if not calls:
                counts["no call"] += 1
            thinking = sum(len(b.get("thinking", "")) for b in blocks)
            if counts_only:
                said = " | ".join(f"{s}: {c['name']}" for s, c in zip(sorts, calls)) or "no call"
            else:
                said = " | ".join(f"{s}: {c['name']} {shown(c)}" for s, c in zip(sorts, calls)) or f"no call: {''.join(b.get('text', '') for b in blocks)[:100]!r}"
            # The server's line for a turn whose call it held back (engine/src/server/generate.rs): the trial's
            # request is the server's msg_N (a count is not numbered).
            time.sleep(0.2)
            turns = [line for line in log if re.match(rf"msg_(?:\d{{5}}0*)?{trials}: ", line) and "held the server's mark" in line]
            held += len(turns)
            print(f"  trial {trials}: {stop}, {usage.get('output_tokens')} tokens ({thinking} characters of thinking) in {time.time() - t:.1f} s; {said}"
                  + "".join(f"; the server held back a turn: {line.split(': ', 1)[1]}" for line in turns), flush=True)
    finally:
        proc.terminate()
        proc.wait()
        time.sleep(0.2)
        print("== the server's lines of record: the start, the shed, and any call held back")
        print("\n".join(line for line in log if re.match(r"loaded in |serving |  stale parts", line) or " shed " in line or "server's mark" in line))
    print(f"== {trials} replies: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + f"; {held} turns held back by the server; in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
