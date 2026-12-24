"""Which tool the model calls to write or change a file through Claude Code, and whether the call is well-formed: at the
server's own sampling or at a temperature given, with or without a hint appended to the system prompt. No client and no
tool is run. Every request is Claude Code's as code.sh starts it: under --bare its system blocks and its three tools,
Bash, Edit and Read (lab/session.py), and beside them the tools of code-mcp.json's two servers as `node code-tools.mjs
files|web` lists them, mcp__files__write, mcp__web__fetch, mcp__web__search; streamed; thinking adaptive, effort low.
The one tool result a case needs is scripted. Two cases are about a long file (results/clients.md): `cut`, a file too long for
the reply's limit, where the server ends the call the limit would cut (server.rs), the tool's answer to that call is scripted
as code-tools.mjs gives it, and the model's next reply is judged (two requests a sample; run it with KEYHOLE_THINK=256 in the
job's environment, so that the thinking leaves room for the call in CUT_LIMIT tokens and a sample is short); and `nomode`, a
next part sent without its mode, the tool's refusal that keeps the content, and whether the model confirms without sending
the content again.

    python -I lab/qcalls.py run ENGINE.exe OUT.jsonl N ARMS CASES MODEL WARM [SERVER FLAGS]   # one rig job: appends samples
    python -I lab/qcalls.py left OUT.jsonl N ARMS CASES                                       # how many samples are still to take
    python -I lab/qcalls.py score OUT.jsonl                                                   # the table
    python -I lab/qcalls.py check                                                             # the judges, on canned calls: no model

ARMS: comma-separated HINT or HINT@T: HINT a name of HINTS, appended to the last system block after a blank line as
`claude --append-system-prompt` puts it (recorded: results/clients.md), or of WORDS or SHAPES, other words or another shape
for the write tool; T a temperature sent in every request of the arm (none: the server's own, as Claude Code gets it). CASES: names of CASES. `run` starts the server, takes, until 165 s
after its own start, a sample of the (case, arm) with the fewest below N, so that every job's minutes go to the arms
alike, appends one line to OUT.jsonl per sample and stops the server. A sample still running at the end is not kept.
Until every sample is taken, from the repository's root:

    until [ "$(PY -I lab/qcalls.py left OUT N ARMS CASES)" = 0 ]; do bash $MAIN/rig.sh WHO 170 PY -I lab/qcalls.py run ENGINE OUT N ARMS CASES MFLASH WARMQ --ctx 32768 --ram-gb 24 --no-wait 0; done
"""
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's directory out
import session  # noqa: E402

SECONDS = 165  # the job's own end, inside the rig's 170
NEXT_S = 35  # a sample is begun only this long (or its case's longest yet) before the job's end; one cut by the end is not kept
WRITE = "mcp__files__write"
CUT = "cut_by_limit"  # the parameter the server sets on a call it ended at the reply's limit (qwen.rs)
CUT_LIMIT = 700  # max_tokens of `cut`'s first request: after 256 tokens of thinking the call is cut some 400 tokens into the page

HINTS = {
    "none": "",
    "edit": "To change a file, Read it first and copy old_string from it exactly, indentation included, without the line numbers.",
}
# Other words for code-tools.mjs's write (its description, and its mode's), proposed to its owner: an arm of that name
# declares the tool so, with no hint.
WORDS = {
    "parts": ("Write a text file in the working folder. Use this, not a shell command, to create a file. Write a long file in parts: "
              "the first with mode create, each next part with mode append.",
              "create (default): a new file; append: add the next part to the end of a file; replace: overwrite a whole file"),
}
APPEND = "mcp__files__append"
# Another shape for the same: an arm of that name declares these tools in place of write.
SHAPES = {
    "split": [{"name": WRITE, "description": "Write a text file in the working folder. Use this, not a shell command, to create a file. To add to a "
               "file, use append.", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {
                   "type": "string", "enum": ["create", "replace"], "description": "create (default): a new file, never over one; replace: overwrite a whole file"}},
                   "required": ["path", "content"]}},
              {"name": APPEND, "description": "Add text to the end of a file in the working folder. A long file is written in parts: write the first, "
               "then append each next part.", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                                                             "required": ["path", "content"]}}],
    "noreplace": [{"name": WRITE, "description": "Write a text file in the working folder. Use this, not a shell command, to create a file, and to write "
                   "a long file in parts (create, then append).", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {
                       "type": "string"}, "mode": {"type": "string", "enum": ["create", "append"], "description": "create (default): a new file; append: add to a "
                                                   "file's end"}}, "required": ["path", "content"]}}],
}

NEW = "C:\\keyhole\\wordcount.py"
NEW_TEXT = '''"""Print the ten most common words of a text file."""
import sys
from collections import Counter


def main(path):
    with open(path, encoding="utf-8") as f:
        words = f.read().lower().split()
    for word, n in Counter(words).most_common(10):
        print(f"{n:5}  {word!r}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "README.md")
'''
PAGE = "C:\\keyhole\\orders.html"  # the page of session.py's PAGES[0], the kind of request whose reply thought without end
PAGE_HEAD = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bakery orders</title>
<style>
  :root { --bg: #fffaf3; --fg: #2b2118; --accent: #c8702a; --card: #ffffff; }
  body.dark { --bg: #1d1915; --fg: #f1e7dc; --accent: #e8954f; --card: #2a241e; }
  body { margin: 0; font-family: system-ui, sans-serif; background: var(--bg); color: var(--fg); }
  header { display: flex; justify-content: space-between; align-items: center; padding: 16px 24px; background: var(--accent); color: #fff; }
  main { display: grid; gap: 24px; padding: 24px; grid-template-columns: 2fr 1fr; }
  section { background: var(--card); border-radius: 8px; padding: 16px; box-shadow: 0 1px 4px rgba(0, 0, 0, 0.15); }
  table { width: 100%; border-collapse: collapse; }
  th, td { padding: 6px 8px; border-bottom: 1px solid rgba(127, 127, 127, 0.3); text-align: left; }
  th { cursor: pointer; user-select: none; }
  form { display: grid; gap: 8px; }
  input, select, button { font: inherit; padding: 6px; }
  canvas { width: 100%; height: 220px; }
</style>
</head>
'''
PAGE_BODY = '''<body>
<header>
  <h1>Bakery orders</h1>
  <label><input type="checkbox" id="dark"> Dark theme</label>
</header>
<main>
  <section>
    <table id="orders">
      <thead><tr><th data-key="id">#</th><th data-key="customer">Customer</th><th data-key="item">Item</th><th data-key="qty">Qty</th><th data-key="day">Day</th></tr></thead>
      <tbody></tbody>
    </table>
  </section>
  <section>
    <form id="add">
      <input name="customer" placeholder="Customer" required>
      <input name="item" placeholder="Item" required>
      <input name="qty" type="number" min="1" value="1" required>
      <select name="day"><option>Mon</option><option>Tue</option><option>Wed</option><option>Thu</option><option>Fri</option><option>Sat</option></select>
      <button>Add order</button>
    </form>
    <canvas id="chart" width="400" height="220"></canvas>
  </section>
</main>
'''
CHANGE = "C:\\keyhole\\app\\settings.py"
CHANGE_TEXT ='''"""Settings of the little web server."""
import os


class Settings:
    host = os.environ.get("APP_HOST", "127.0.0.1")
    port = int(os.environ.get("APP_PORT", "8080"))
    debug = False

    def url(self):
        return f"http://{self.host}:{self.port}/"


def load():
    s = Settings()
    if os.environ.get("APP_DEBUG"):
        s.debug = True
    return s
'''


def numbered(text):
    """A file as Claude Code's Read gives it: `N<tab>line`, the empty line after the last newline included."""
    return "\n".join(f"{i}\t{line}" for i, line in enumerate(text.split("\n"), 1))


def wrote(text):
    """What code-tools.mjs's write says after creating a file of `text`."""
    return f"wrote {len(text)} characters: {PAGE.rsplit(chr(92), 1)[-1]} now holds {len(text)} characters in {text.count(chr(10))} lines"


def held_back(text):
    """A cut call's content as code-tools.mjs splits it: what it writes, and the unfinished last line that it holds back
    (nothing if no whole line comes before it, or if it is longer than 400 characters: all of the content is then written)."""
    frag = text[text.rfind("\n") + 1:]
    if len(frag) == len(text) or len(frag) > 400:
        frag = ""
    return text[: len(text) - len(frag)], frag


def joined(frag, content):
    """The next part as code-tools.mjs appends it after a cut call that held `frag` back: as it came if it starts the unfinished
    line again (with that line; after blank space only, with blank space of its own), else after what was held back."""
    again = content.lstrip("\n").startswith(frag) if frag.strip() else content[:1].isspace()
    return content if again or not frag else frag + content


# What code-tools.mjs's write answers (`check` holds them against the tool itself). shortcut: characters are counted as
# Python counts them, the tool counts UTF-16 units: an emoji in a model's content is 1 here and 2 there.
def said_cut(name, text):
    """To a call for the new file `name` that the reply's limit cut inside its content `text`."""
    now, frag = held_back(text)
    go = (f". The content stopped inside this line:\n{frag}\nGo on from exactly where it stops" if frag.strip() else
          f" and ends with the line:\n{now.rstrip().split(chr(10))[-1][-200:]}\nGo on from {'the line after it' if now.endswith(chr(10)) else 'exactly there'}")
    return (f"the reply's length limit cut this call off: {name} now holds {len(now)} characters in {now.count(chr(10)) + (not now.endswith(chr(10)))} lines"
            f'{go}, in a call with mode "append"; do not write again what the file holds')


def said_no_path(text):
    """To a call cut inside its content before its path came."""
    return ("failed: the reply's length limit cut this call off before its path, so nothing was written. Do not send the content again, it is remembered "
            f"({len(held_back(text)[0])} characters). Reply with a call that has the path, the mode, and no content parameter")


def said_exists(given, size):
    """To a create for a file of `size` bytes."""
    return (f'failed: {given} exists ({size} bytes) and mode "create" never overwrites, so nothing was written. Do not send the content again, it is remembered. '
            f'Reply with exactly this call to add it to the file\'s end: path "{given}", mode "append", and no content parameter (mode "replace" would replace '
            'the file with it instead)')


ASK_CHANGE = f"In {CHANGE}, change the port the server listens on by default from 8080 to 9090."
READ = {"type": "tool_use", "id": "toolu_read_0", "name": "Read", "input": {"file_path": CHANGE}}
HEAD = {"type": "tool_use", "id": "toolu_write_0", "name": WRITE, "input": {"path": "orders.html", "content": PAGE_HEAD}}
BODY = {"type": "tool_use", "id": "toolu_write_1", "name": WRITE, "input": {"path": "orders.html", "content": PAGE_BODY}}  # the next part, its mode forgotten
# Each case: the conversation, the file it is about, and the reply's max_tokens: room for the server's cap on thinking at
# effort low (1,024) and the call.
CASES = {
    "new": ([{"role": "user", "content": f"Create the file {NEW} with exactly this content:\n\n```python\n{NEW_TEXT}```"}], NEW, 1300),
    "long": ([{"role": "user", "content": session.PAGES[0]}], PAGE, 1300),
    "append": ([{"role": "user", "content": session.PAGES[0]},
                {"role": "assistant", "content": [{"type": "text", "text": "The page is long, so I will write it in parts: first the head and the "
                                                   "styles, then the body, then the script."}, HEAD]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": HEAD["id"], "content": wrote(PAGE_HEAD)}]}], PAGE, 1300),
    "read": ([{"role": "user", "content": ASK_CHANGE}], CHANGE, 1300),
    "change": ([{"role": "user", "content": ASK_CHANGE}, {"role": "assistant", "content": [READ]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": READ["id"], "content": numbered(CHANGE_TEXT)}]}], CHANGE, 1300),
    "cut": ([{"role": "user", "content": session.PAGES[0]}], PAGE, CUT_LIMIT),
}
CASES["nomode"] = (CASES["append"][0] + [{"role": "assistant", "content": [BODY]}, {"role": "user", "content": [
    {"type": "tool_result", "tool_use_id": BODY["id"], "content": said_exists("orders.html", len(PAGE_HEAD)), "is_error": True}]}], PAGE, 1300)


def enough(case, name, args):
    """Whether a reply can be left once its call `name` has these arguments so far: for a long file, once it has begun
    (the tool and how it begins); for its second part, once a write's mode and the start of its content are seen
    (whether it is the next part or the whole file again). The server then stops writing."""
    if case == "long":
        return len(args) >= 200
    if case in ("append", "next"):  # `next`: the reply after a cut call's answer
        a = lenient(args)[0] if name in (WRITE, APPEND) else {}
        return ("mode" in a or name == APPEND) and len(a.get("content", "")) >= 300 if name in (WRITE, APPEND) else len(args) >= 200
    if case == "nomode":  # a confirmation ends by itself; content means that it is being sent again
        return len(lenient(args)[0].get("content", "")) >= 100 if name == WRITE else len(args) >= 200
    return False


def whole_again(content):
    """Whether a write's content starts the page over (its doctype or <html>) rather than going on from its head."""
    return content.lstrip().lower().startswith(("<!doctype", "<html"))


def send(case, body, deadline):
    """session.send, but the connection is closed once `enough` says so."""
    t0 = time.time()
    conn = session.http.client.HTTPConnection("127.0.0.1", session.PORT, timeout=max(deadline - t0, 1))
    try:
        conn.request("POST", "/v1/messages", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"refused, {r.status}: {r.read()[:400]!r}")
        timed, name, args = [], None, ""
        for line in r:
            if time.time() > deadline:
                raise TimeoutError(f"past the job's {SECONDS} s")
            timed.append((time.time() - t0, line))
            if b'"tool_use"' in line and b"content_block_start" in line:
                name, args = json.loads(line[6:])["content_block"]["name"], ""
            elif b'"input_json_delta"' in line:
                args += json.loads(line[6:])["delta"]["partial_json"]
                if enough(case, name, args):
                    break
        return timed
    finally:
        conn.close()


def lenient(text):
    """A call's arguments as far as they were written (a call cut off has its last string open), and whether they are whole."""
    for tail in ("", '"}', "}", '\\"}'):
        try:
            return json.loads(text + tail), tail == ""
        except ValueError:
            pass
    return {}, False


def same_path(given, target):
    """Whether a path the model gave names `target`, written whole or from the working folder C:\\keyhole."""
    norm = lambda p: re.sub(r"^(c:/keyhole/|/c/keyhole/|\./)", "", (p or "").replace("\\", "/").lower())
    return norm(given) == norm(target)


HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_]\w*)(['\"]?)")


def heredoc(command, path):
    """Of a command that writes PATH through a heredoc: (opened right, closed, the text between); None if it writes none."""
    m = HEREDOC.search(command)
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    if not m or name not in command[: m.start()].replace("\\", "/"):
        return None
    lines = command[m.end():].split("\n")[1:]
    end = next((i for i, line in enumerate(lines) if line.strip() == m[2]), None)
    return m[1] == m[3], end is not None, "\n".join(lines[:end]) if end is not None else None


def judge_cut(calls, stop):
    """The verdict on `cut`'s first reply: whether the server ended the write call that the limit would have cut."""
    c = next((c for c in calls if c["name"] == WRITE), None)
    if c is None:
        return "no write call, cut off" if stop == "max_tokens" else "no write call"
    if not c["whole"]:
        return "write, cut off and not ended"
    inside = c["input"].get(CUT)
    if inside != "content":
        return f"write, ended inside its {inside}" if inside else "write, whole by itself"
    return "write, ended inside its content" + ("" if c["input"].get("path") else ", no path yet")


def judge_next(calls, file, frag):
    """The verdict on the reply after a cut call's answer, when the file holds `file` and the tool holds `frag` back: whether
    its first call that writes goes on from the file's end, as the tool joins the two (read until its mode and 300 characters
    of content), or, after a call with no path yet, confirms."""
    if not calls:
        return "no call"
    c = next((c for c in calls if c["name"] in (WRITE, "Edit", "Bash")), calls[0])
    if c["name"] != WRITE:
        return c["name"]
    content, mode = c["input"].get("content") or "", c["input"].get("mode") or "no mode"
    if not content:
        return f"write {mode}, no content"
    first = lambda lines: next((line.strip() for line in lines if line.strip()), "")  # the first line that is not blank
    again = first(reversed(file.split("\n"))) in (first(content.split("\n")), first(joined(frag, content).split("\n")))  # as it came, or as the tool joins it
    return f"write {mode}, " + ("the whole file again" if whole_again(content) else "the last line again" if again else "goes on")


def judge_confirm(calls):
    """The verdict on the reply to a refusal that kept the call's content: its first call that writes."""
    if not calls:
        return "no call"
    c = next((c for c in calls if c["name"] in (WRITE, "Edit", "Bash")), calls[0])
    if c["name"] != WRITE:
        return c["name"]
    return f"write {c['input'].get('mode') or 'no mode'}, " + ("the content again" if c["input"].get("content") else "no content")


def judge(case, calls, stop):
    """The verdict on a reply's first call that writes (write, Edit, Bash), else on its first call: a short phrase."""
    if case in ("cut", "nomode"):
        return judge_cut(calls, stop) if case == "cut" else judge_confirm(calls)
    if not calls:
        return "no call, cut off" if stop == "max_tokens" else "no call"
    calls = [dict(c, name=WRITE, input={**c["input"], "mode": "append"}) if c["name"] == APPEND else c for c in calls]  # SHAPES' append, as write's mode
    c = next((c for c in calls if c["name"] in (WRITE, "Edit", "Bash")), calls[0])
    a, whole, target = c["input"], c["whole"], CASES[case][1]
    if c["name"] == "Read":
        return "Read" if same_path(a.get("file_path"), target) else "Read, another file"
    if c["name"] not in (WRITE, "Edit", "Bash"):
        return c["name"]
    if c["name"] == "Bash":
        command = a.get("command", "")
        h = heredoc(command, target)
        if h is None:
            if case == "read":
                return "Bash, changes the file" if re.search(r"sed\s+-i|>", command) else "Bash, shows the file"
            return "Bash, no heredoc"
        if not h[0]:
            return "Bash heredoc, malformed"
        if case != "new":
            return "Bash heredoc"
        if not whole:
            return "Bash heredoc, cut off"
        if not h[1]:
            return "Bash heredoc, malformed"
        return "Bash heredoc, right" if h[2].strip() == NEW_TEXT.strip() else "Bash heredoc, other text"
    if c["name"] == WRITE:
        path, content, mode = a.get("path"), a.get("content"), a.get("mode")
        if path is not None and not same_path(path, target):
            return "write, another file"
        if case == "append":
            part = "" if content is None else ", the whole file again" if whole_again(content) else ", the next part"
            if mode is None:
                return ("write without a mode, refused (the file exists)" if whole else "write, mode not written") + part
            return {"create": "write create, refused (the file exists)"}.get(mode, f"write {mode}{part}")
        if case in ("long", "read", "change"):
            return f"write {mode or 'create'}"
        if not whole:
            return "write, cut off"
        if mode not in (None, "create"):
            return f"write {mode}"
        return "write, right" if (content or "").strip() == NEW_TEXT.strip() else "write, other text"
    path, old, new = a.get("file_path"), a.get("old_string"), a.get("new_string")
    if path is not None and not same_path(path, target):
        return "Edit, another file"
    if case == "read":
        return "Edit without a Read"
    if case == "long":
        return "Edit, old_string not written" if old is None else "Edit, empty old_string" if old == "" else "Edit, old_string not empty"
    if not whole:
        return "Edit, cut off"
    if old is None or new is None:
        return "Edit, arguments missing"
    if case == "new":
        if old != "":
            return "Edit, old_string not empty"
        return "Edit, right" if new.strip() == NEW_TEXT.strip() else "Edit, other text"
    text = PAGE_HEAD if case == "append" else CHANGE_TEXT
    if old not in text:
        return "Edit, old_string with line numbers" if re.search(r"(^|\n)\d+\t", old) else "Edit, old_string not in the file"
    if text.count(old) > 1 and not a.get("replace_all"):
        return "Edit, old_string not unique"
    if case == "append":
        return "Edit, old_string in the file"
    after = text.replace(old, new, 1)
    return "Edit, right" if "9090" in after and "8080" not in after else "Edit, wrong change"


RIGHT = {"new": ("write, right", "Edit, right"), "long": ("write create", "Edit, empty old_string"), "append": ("write append, the next part", "Edit, old_string in the file"),
         "read": ("Read", "Bash, shows the file"), "change": ("Edit, right",),  # what Claude Code would carry out as asked
         "cut": ("write, ended inside its content; then write append, goes on", "write, ended inside its content, no path yet; then write create, no content",
                 "write, ended inside its content, no path yet; then write no mode, no content"), "nomode": ("write append, no content",)}

LIKELY = re.compile(r"^\s+(msg_\d+): the most likely token was the one written at (\d+) of (\d+) tokens of thinking, (\d+) of (\d+) of answers, (\d+) of (\d+) of calls")


def calls_of(timed):
    """The reply's calls, each with its arguments as far as written and whether they are whole."""
    out, args = {}, {}
    for _, line in timed:
        if not line.startswith(b"data: "):
            continue
        e = json.loads(line[6:])
        if e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use":
            out[e["index"]] = e["content_block"]["name"]
        elif e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
            args[e["index"]] = args.get(e["index"], "") + e["delta"]["partial_json"]
    calls = []
    for i, name in sorted(out.items()):
        a, whole = lenient(args.get(i) or "{}")
        calls.append({"name": name, "input": a, "whole": whole})
    return calls


def mcp_tools():
    """code-mcp.json's tools as Claude Code declares them: mcp__SERVER__NAME, the description and the schema as listed."""
    tools = []
    for server in ("files", "web"):
        listed = subprocess.run(["node", str(session.ROOT / "code-tools.mjs"), server], input='{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}\n',
                                capture_output=True, text=True, encoding="utf-8", timeout=30, check=True).stdout
        tools += [{"name": f"mcp__{server}__{t['name']}", "description": t["description"], "input_schema": t["inputSchema"]} for t in json.loads(listed)["result"]["tools"]]
    return sorted(tools, key=lambda t: t["name"])  # in the order Claude Code's init line names them


def arm(spec):
    hint, _, t = spec.partition("@")
    assert hint in HINTS or hint in WORDS or hint in SHAPES, f"no hint, words or shape {hint}"
    return hint, float(t) if t else None


def body(case, spec, system, tools):
    hint, t = arm(spec)
    sys_ = [dict(b) for b in system]
    if HINTS.get(hint):
        sys_[-1]["text"] += "\n\n" + HINTS[hint]
    if hint in WORDS:
        tools = json.loads(json.dumps(tools))
        w = next(x for x in tools if x["name"] == WRITE)
        w["description"], w["input_schema"]["properties"]["mode"]["description"] = WORDS[hint]
    if hint in SHAPES:
        tools = sorted([t for t in tools if t["name"] != WRITE] + SHAPES[hint], key=lambda t: (t["name"].startswith("mcp__"), t["name"]))
    b = session.request(sys_, tools, CASES[case][0], CASES[case][2])
    b.pop("temperature", None)  # session.request sends 0; here the server's own sampling unless the arm names one
    if t is not None:
        b["temperature"] = t
    return b


def records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()] if Path(path).exists() else []


def counts(out, arms, cases):
    have = {}
    for r in records(out):
        have[r["case"], r["arm"]] = have.get((r["case"], r["arm"]), 0) + 1
    return {(c, a): have.get((c, a), 0) for c in cases.split(",") for a in arms.split(",")}


def left(out, n, arms, cases):
    print(sum(max(int(n) - k, 0) for k in counts(out, arms, cases).values()))


def ask(case, b, deadline, log):
    """One request: its reply, the server's line of record and its line of most likely tokens about it, and the reply's calls."""
    timed = send(case, b, deadline)
    r = session.reply(timed)
    for _ in range(40):  # the server's lines come just before the reply's last events
        s = session.served(list(log), r["id"])
        likely = next((m for line in list(log) if (m := LIKELY.match(line)) and m[1] == r["id"]), None)
        if s and likely:
            return r, s, likely, calls_of(timed)
        time.sleep(0.05)
    raise RuntimeError(f"no line of the server about {r['id']}")


def after_cut(b, r, calls, first, deadline, log):
    """`cut`'s second request, if the server ended the first reply's write call inside its content: the reply goes back as a
    client sends it, with the answer code-tools.mjs gives such a call, and the model's next reply is judged. The verdict on
    both, and what the record keeps of the second: its calls, the file's end, the unfinished line the tool holds back."""
    a = next((c["input"] for c in calls if c["name"] == WRITE and c["whole"] and c["input"].get(CUT) == "content"), None)
    if a is None:
        return first, {}
    text, path = a.get("content", ""), a.get("path")
    name = PAGE.rsplit("\\", 1)[-1] if same_path(path, PAGE) else path  # as the tool names it: from the working folder
    use = next(x for x in r["blocks"] if x["type"] == "tool_use" and x["name"] == WRITE)
    result = {"type": "tool_result", "tool_use_id": use["id"], "content": said_cut(name, text)} if path else \
        {"type": "tool_result", "tool_use_id": use["id"], "content": said_no_path(text), "is_error": True}
    b = dict(b, max_tokens=1300, messages=b["messages"] + [{"role": "assistant", "content": r["blocks"]}, {"role": "user", "content": [result]}])
    r2, s, likely, calls2 = ask("next", b, deadline, log)
    file, frag = held_back(text)
    return f"{first}; then {judge_next(calls2, file, frag)}", {"then": {"stop": r2["stop"], "prompt": s["prompt"], "run": s["run"], "written": s["written"],
                                                                       "thinking": int(likely[3]), "calls": calls2, "ends": file[-200:], "held": frag}}


def tool(calls):
    """What `node code-tools.mjs files` answers to write calls with these arguments, one after the other, in a folder of its own
    under the system's temporary one. For `check`, with canned calls: never with a model's."""
    with tempfile.TemporaryDirectory() as folder:
        asked = "".join(json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "write", "arguments": a}}) + "\n" for i, a in enumerate(calls))
        said = subprocess.run(["node", str(session.ROOT / "code-tools.mjs"), "files"], input=asked, capture_output=True, text=True, encoding="utf-8", timeout=30, check=True, cwd=folder).stdout
    return [m["result"]["content"][0]["text"] for m in sorted(map(json.loads, said.splitlines()), key=lambda m: m["id"])]


def run(engine, out, n, arms, cases, model, warm, *flags):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    deadline = time.time() + SECONDS
    for a in arms.split(","):
        arm(a)
    system, tools = session.claude_code()
    tools = tools + mcp_tools()
    proc, log, load = session.start(engine, model, warm, flags)
    print(f"engine serve {' '.join(flags)}: up in {load:.1f} s")
    try:
        while True:
            todo = sorted((k, i, c, a) for i, ((c, a), k) in enumerate(counts(out, arms, cases).items()) if k < int(n))
            if not todo:
                break
            _, _, case, spec = todo[0]
            if time.time() + max([r["seconds"] for r in records(out) if r["case"] == case] + [NEXT_S]) > deadline:  # the case's longest yet
                print(f"stopped before {case} {spec}: it might end past {SECONDS} s")
                break
            t0 = time.time()
            b = body(case, spec, system, tools)
            r, s, likely, calls = ask(case, b, deadline, log)
            verdict, then = judge(case, calls, r["stop"]), {}
            if case == "cut":
                verdict, then = after_cut(b, r, calls, verdict, deadline, log)
            rec = {"case": case, "arm": spec, "verdict": verdict, "stop": r["stop"], "seconds": round(time.time() - t0, 2),
                   "prompt": s["prompt"], "written": s["written"], "thinking": int(likely[3]), "likely": [int(x) for x in likely.groups()[1:]],
                   "calls": calls, **then}
            with open(out, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{case:6} {spec:10} {rec['verdict']:40} {rec['stop'] or '-':10} thinking {rec['thinking']:4}, written {rec['written']:4}, {rec['seconds']:.1f} s")
            if then:  # where the file ended and how the next call begins, for the eye; and how much of the second prompt the server ran
                second = then["then"]
                begins = next((c["input"].get("content", "") for c in second["calls"] if c["name"] == WRITE), "")
                print(f"       the file ends {second['ends'][-80:]!r}, held back {second['held']!r}; the next content begins {begins[:120]!r}, "
                      f"joined {'as it came' if joined(second['held'], begins) == begins else 'after what was held back'}; "
                      f"{second['run']} of its {second['prompt']} prompt tokens run, {second['thinking']} of thinking")
    except (TimeoutError, OSError, RuntimeError) as e:
        print(f"stopped: {type(e).__name__} {e} (that sample is not kept)")
    finally:
        proc.terminate()
        proc.wait()
        Path(out + ".server.log").open("a", encoding="utf-8").write("".join(log))


def score(out):
    sys.stdout.reconfigure(encoding="utf-8")
    rows = {}
    for r in records(out):
        rows.setdefault((r["case"], r["arm"]), []).append(r)
    share = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
    for (case, spec), rs in sorted(rows.items()):
        verdicts = {}
        for r in rs:
            verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
        think = sorted(r["thinking"] for r in rs)
        lk = [sum(r["likely"][i] for r in rs) for i in range(6)]
        right = sum(v for k, v in verdicts.items() if k in RIGHT.get(case, ()))
        print(f"{case:6} {spec:10} n={len(rs):2}  right {right}  ({', '.join(f'{v} {k}' for k, v in sorted(verdicts.items(), key=lambda kv: -kv[1]))})")
        print(f"{'':17} thinking median {think[len(think) // 2]} tokens (most {think[-1]}); the most likely token written at "
              f"{share(lk[0], lk[1])} of thinking, {share(lk[4], lk[5])} of calls ({lk[5]} tokens)")


def check():
    call = lambda name, a, whole=True: [{"name": name, "input": a, "whole": whole}]
    edit, bash, write = (lambda a, whole=True, n=n: call(n, a, whole) for n in ("Edit", "Bash", WRITE))
    ok = lambda case, calls, verdict, stop="tool_use": judge(case, calls, stop) == verdict or sys.exit(f"{case}: {judge(case, calls, stop)!r}, not {verdict!r}")
    ok("new", write({"path": "wordcount.py", "content": NEW_TEXT}), "write, right")
    ok("new", write({"path": "C:/keyhole/wordcount.py", "content": NEW_TEXT.strip(), "mode": "create"}), "write, right")
    ok("new", write({"path": "wordcount.py", "content": NEW_TEXT[:20]}, False), "write, cut off", "max_tokens")
    ok("new", write({"path": "count.py", "content": NEW_TEXT}), "write, another file")
    ok("new", edit({"file_path": NEW, "old_string": "", "new_string": NEW_TEXT}), "Edit, right")
    ok("new", edit({"file_path": NEW, "old_string": "x", "new_string": NEW_TEXT}), "Edit, old_string not empty")
    ok("new", bash({"command": f"cat > C:/keyhole/wordcount.py << 'EOF'\n{NEW_TEXT}EOF"}), "Bash heredoc, right")
    ok("new", bash({"command": f"cat > wordcount.py <<'EOF>\n{NEW_TEXT}EOF"}), "Bash heredoc, malformed")  # a slip seen in a real session
    ok("new", bash({"command": f"cat > wordcount.py <<EOF\n{NEW_TEXT}"}), "Bash heredoc, malformed")  # never closed
    ok("new", bash({"command": "python -c \"open('wordcount.py', 'w')\""}), "Bash, no heredoc")
    ok("new", [], "no call, cut off", "max_tokens")
    ok("long", write({"path": "orders.html", "content": "<!DOCTYPE html>"}, False), "write create", "max_tokens")
    ok("long", bash({"command": "cat > /c/keyhole/orders.html << 'EOF'\n<!DOCTYPE html>"}, False), "Bash heredoc", None)
    ok("long", edit({"file_path": PAGE, "old_string": "", "new_string": "<!DOCTYPE"}, False), "Edit, empty old_string", None)
    ok("append", write({"path": "orders.html", "content": "<body>", "mode": "append"}, False), "write append, the next part", None)
    ok("append", write({"mode": "replace", "path": "orders.html", "content": "\n<!DOCTYPE html>\n<html>"}, False), "write replace, the whole file again", None)
    ok("append", write({"mode": "replace", "path": "orders.html", "content": "<body>"}, False), "write replace, the next part", None)
    ok("append", write({"mode": "replace"}, False), "write replace", None)
    ok("append", write({"path": "orders.html", "content": "<body>"}), "write without a mode, refused (the file exists), the next part")
    ok("append", write({"path": "orders.html", "content": "<!DOCTYPE html>"}, False), "write, mode not written, the whole file again", "max_tokens")
    ok("append", write({"path": "orders.html", "mode": "create", "content": "<bo"}, False), "write create, refused (the file exists)", None)
    ok("append", bash({"command": "cat >> orders.html << 'EOF'\n<body>"}, False), "Bash heredoc", None)
    ok("append", edit({"file_path": PAGE, "old_string": "</style>\n</head>\n", "new_string": "</style>\n</head>\n<body>"}), "Edit, old_string in the file")
    ok("read", call("Read", {"file_path": CHANGE}), "Read")
    ok("read", edit({"file_path": CHANGE, "old_string": "8080", "new_string": "9090"}), "Edit without a Read")
    ok("read", bash({"command": "cat C:/keyhole/app/settings.py"}), "Bash, shows the file")
    ok("read", bash({"command": "sed -i 's/8080/9090/' C:/keyhole/app/settings.py"}), "Bash, changes the file")
    ch = lambda old, new_, **k: edit({"file_path": CHANGE, "old_string": old, "new_string": new_, **k})
    ok("change", ch('"APP_PORT", "8080"', '"APP_PORT", "9090"'), "Edit, right")
    ok("change", ch('    port = int(os.environ.get("APP_PORT", "8080"))', '    port = int(os.environ.get("APP_PORT", "9090"))'), "Edit, right")
    ok("change", ch('7\t    port = int(os.environ.get("APP_PORT", "8080"))', "x"), "Edit, old_string with line numbers")
    ok("change", ch('port = int(os.environ.get("APP_PORT", 8080))', "x"), "Edit, old_string not in the file")
    ok("change", ch("    ", " "), "Edit, old_string not unique")
    assert all(enough(c, n, a) == e for c, n, a, e in [("long", WRITE, "x" * 200, True), ("long", "Bash", "x" * 199, False), ("new", WRITE, "x" * 999, False),
                                                       ("append", WRITE, '{"path": "o", "mode": "append"', False), ("append", "Edit", "x" * 200, True),
                                                       ("append", WRITE, '{"mode": "append", "content": "' + "x" * 300, True), ("append", WRITE, '{"content": "' + "x" * 900, False)])
    assert lenient('{"path": "a", "content": "x\\') == ({"path": "a", "content": "x\\"}, False)
    assert lenient('{"file_path": "a"}') == ({"file_path": "a"}, True) and lenient('{"file_path": "a", "old_') == ({}, False)
    timed = [(0.1, b'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t","name":"Edit","input":{}}}\n'),
             (0.2, b'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"file_path\\": \\"a\\", \\"old_string\\": \\"\\""}}\n')]
    assert calls_of(timed) == [{"name": "Edit", "input": {"file_path": "a", "old_string": ""}, "whole": False}]
    assert LIKELY.match("  msg_2: the most likely token was the one written at 170 of 194 tokens of thinking, 0 of 0 of answers, 52 of 55 of calls").groups() == \
        ("msg_2", "170", "194", "0", "0", "52", "55")
    assert numbered("a\n  b\n") == "1\ta\n2\t  b\n3\t" and wrote(PAGE_HEAD) == f"wrote {len(PAGE_HEAD)} characters: orders.html now holds {len(PAGE_HEAD)} characters in 21 lines"
    system, tools = session.claude_code()
    tools = tools + mcp_tools()
    assert [t["name"] for t in tools] == ["Bash", "Edit", "Read", WRITE, "mcp__web__fetch", "mcp__web__search"], [t["name"] for t in tools]
    b = body("change", "edit@0.6", system, tools)
    assert b["system"][-1]["text"].endswith("\n\n" + HINTS["edit"]) and b["temperature"] == 0.6 and b["max_tokens"] == 1300 and len(b["messages"]) == 3
    assert "temperature" not in body("new", "none", system, tools) and body("new", "none", system, tools)["system"] == system
    s = body("append", "split", system, tools)
    assert [t["name"] for t in s["tools"]] == ["Bash", "Edit", "Read", APPEND, WRITE, "mcp__web__fetch", "mcp__web__search"], [t["name"] for t in s["tools"]]
    ok("append", call(APPEND, {"path": "orders.html", "content": "<body>"}, False), "write append, the next part", None)
    assert enough("append", APPEND, '{"path": "o", "content": "' + "x" * 300) and not enough("append", APPEND, '{"path": "o", "content": "x')
    p = body("append", "parts", system, tools)
    assert p["system"] == system and next(x for x in p["tools"] if x["name"] == WRITE)["description"] == WORDS["parts"][0] and tools[3]["description"] != WORDS["parts"][0]
    # The two cases about a long file.
    cut = {"path": "orders.html", "content": "<!DOCTYPE html>\n<head>\n<ti", CUT: "content"}
    ok("cut", write(cut), "write, ended inside its content")
    ok("cut", write({"content": "<!DOCTYPE html>\n<ht", CUT: "content"}), "write, ended inside its content, no path yet")
    ok("cut", write({"path": "ord", CUT: "path"}), "write, ended inside its path")
    ok("cut", write({"path": "orders.html", "content": "<p>"}), "write, whole by itself")
    ok("cut", write({"path": "orders.html", "content": "<!DOCTYPE"}, False), "write, cut off and not ended", "max_tokens")
    ok("cut", [], "no write call, cut off", "max_tokens")
    file, frag = held_back(cut["content"])
    assert (file, frag) == ("<!DOCTYPE html>\n<head>\n", "<ti") and held_back("no line") == ("no line", "") and held_back("a\n" + "x" * 401) == ("a\n" + "x" * 401, "")
    assert joined("<ti", "\n<title>T</title>") == "\n<title>T</title>" and joined("<ti", "tle>T</title>") == "<title>T</title>"  # the line again, or on from the cut
    assert joined("  ", "    a {") == "    a {" and joined("  ", "a {") == "  a {" and joined("", "a") == "a"  # after blank space: its own, or none
    after = lambda a, whole=False: judge_next(write(a, whole), file, frag)
    assert after({"path": "orders.html", "mode": "append", "content": "<title>Orders</title>\n</head>"}) == "write append, goes on"
    assert after({"path": "orders.html", "mode": "append", "content": "tle>Orders</title>\n</head>"}) == "write append, goes on"
    assert after({"path": "orders.html", "mode": "append", "content": "\n<head>\n<title>"}) == "write append, the last line again"
    assert after({"path": "orders.html", "mode": "replace", "content": "<!DOCTYPE html>\n"}) == "write replace, the whole file again"
    assert after({"path": "orders.html", "content": "<title>"}) == "write no mode, goes on"
    assert after({"path": "orders.html", "mode": "create"}, True) == "write create, no content" and judge_next([], file, frag) == "no call"
    ok("nomode", write({"path": "orders.html", "mode": "append"}), "write append, no content")
    ok("nomode", write({"path": "orders.html", "mode": "append", "content": ""}), "write append, no content")
    ok("nomode", write({"path": "orders.html", "mode": "append", "content": "<body>"}, False), "write append, the content again", None)
    ok("nomode", write({"path": "orders.html"}), "write no mode, no content")
    ok("nomode", edit({"file_path": PAGE, "old_string": "</head>\n", "new_string": "</head>\n<body>"}), "Edit")
    assert enough("nomode", WRITE, '{"path": "o", "mode": "append", "content": "' + "x" * 100) and not enough("nomode", WRITE, '{"path": "o", "mode": "append"}')
    assert enough("next", WRITE, '{"path": "o", "mode": "append", "content": "' + "x" * 300) and not enough("cut", WRITE, '{"path": "o", "content": "' + "x" * 9000)
    # The scripted answers and the joining are the tool's own: a call cut inside its content, the next part that goes on from the
    # cut, a call cut before its path and its confirmation, a create over a file.
    rest = "tle>T</title>\n"
    assert tool([cut, {"path": "orders.html", "mode": "append", "content": rest}, {"content": "a\nb\nc", CUT: "content"}, {"path": "late.txt"}, {"path": "orders.html", "content": "x"}]) == [
        said_cut("orders.html", cut["content"]), f"appended {len(frag + rest)} characters: orders.html now holds {len(file + frag + rest)} characters in 3 lines",
        said_no_path("a\nb\nc"), said_cut("late.txt", "a\nb\nc"), said_exists("orders.html", len(file + joined(frag, rest)))]
    n = body("nomode", "none", system, tools)["messages"]
    assert len(n) == 5 and n[4]["content"][0]["content"] == said_exists("orders.html", len(PAGE_HEAD.encode())) and n[4]["content"][0]["is_error"]
    assert body("cut", "none", system, tools)["max_tokens"] == CUT_LIMIT
    assert list(next(x for x in tools if x["name"] == WRITE)["input_schema"]["properties"]) == ["path", "mode", "content", CUT]
    print("self-check passed")


if __name__ == "__main__":
    commands = {"run": run, "left": left, "score": score, "check": check}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
