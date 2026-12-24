"""Is the start that every conversation shares read once? Conversations with the same system text and tools, one
after the other, in one server, as a client sends them.

    python -I lab/start.py [short | zero] ENGINE MODEL.gguf WARM.bin [ENGINE FLAGS...]

Starts `ENGINE serve MODEL.gguf WARM.bin --port 8094 FLAGS`, waits until it answers, sends the requests below through
the Messages API and stops the server. Python's standard library only; temperature 0. Exits 1 if a check fails. One
rig job: 120 to 140 s on Qwen3.8-Flash-Next, about 100 s with the word `short`. With the word `zero` it sends
requests 2, 3 and 4 alone, so that 2 and 4 are both read from zero (about 65 s): what reading the start costs, with
the cut where the system text and the tools end or without it (an engine before it).

The system text and the six tools are a coding client's: 1,507 tokens as Qwen's template renders them at effort low,
about as many as the chat window's and Claude Code's.

  1. A first conversation: the person pastes a long file and asks about it; its prompt is 9,400 tokens (the file's
     lines are counted with `/v1/messages/count_tokens` until it is). The engine keeps eight checkpoints, and after so
     many positions read the one inside the start (at 1,024) has made room for later ones, as in a real session.
     With the word `short` the file is left out.
  2. A second conversation with the same system text and tools: what its first request keeps and reads. With the
     checkpoint the server keeps where the system text and the tools end, it is read from there.
  3. A conversation with another system text and no tools: it differs from the context a few tokens in (the
     template writes the tools first), is read from zero, and the place kept moves to its own start's end.
  4. The second conversation's first request again: read from zero, and the same reply as in 2. With KEYHOLE_TRACE=FILE
     in the environment the engine writes a line for every layer of every piece and step it runs (qwen4.rs), and
     2's lines from the kept place on are held against 4's at the same positions: their bits (hashes of a layer's
     input, picks with their weights, and sums), and the experts each position picked where a step's line names
     them (the 16 written positions; with `--batch 8` among the engine's flags, a prompt read in runs of 8, which go
     as steps, the positions read too). As a control, 1's and 4's lines up to the kept place: two reads of the same
     tokens with no checkpoint between them. With `--still` among the flags, and a VRAM budget that keeps all of
     VRAM's experts as the context fills (the load line says so), all of it must be the same: a check. Otherwise
     experts move between the reads, the bits differ as any two reads' do, and a pick may part at a near tie:
     numbers only.
  5. The other system text again, so that the engine has written all of 4 to the trace when it is stopped.
"""
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time

PORT = 8094
SYSTEM = (
    "You are a coding assistant at work in a project folder on the person's computer. You read and change the "
    "project's files with the tools, run its commands, and say what you did.\n\n"
    "- Read a file before you change it, and change only what the task needs. Keep the project's style: its names, "
    "its comments, its way of handling errors.\n"
    "- Run the project's tests after a change, and say which ran and how they ended. When a test fails, find the "
    "cause before you change the test.\n"
    "- Ask before you delete files, rewrite a history, or run anything that reaches outside the project folder.\n"
    "- Be brief. Give the person what they asked for first, then what they should know: what you did not check, "
    "and what you would do next.\n"
    "- Paths are relative to the project folder. Write paths and commands in backticks.\n\n"
    "The project folder is /work/project. Today is 2026-11-27."
)
OTHER = "You are a helpful assistant. Answer in one sentence."


def tool(name, description, properties, required):
    return {"name": name, "description": description, "input_schema": {"type": "object", "properties": properties, "required": required}}


S = lambda description, **more: dict(type="string", description=description, **more)
N = lambda description, **more: dict(type="integer", description=description, **more)
TOOLS = [
    tool("Read", "Read a file of the project. Returns its lines, each with its number. A long file is read in parts: by "
         "default the first 2,000 lines are returned, and offset and limit give others. A line longer than 2,000 "
         "characters is cut. Read a file before you change it, and read it again after a command may have changed it.",
         {"path": S("The file's path, relative to the project folder"), "offset": N("The first line to read, from 1"),
          "limit": N("How many lines to read")}, ["path"]),
    tool("Write", "Write a file with this content, in place of what it held. The folders on its path are made if they "
         "do not exist. A long file is written in parts: mode create for the first part, then append for each of the "
         "others, in order. Prefer Edit for a change to a file that exists.",
         {"path": S("The file's path, relative to the project folder"), "content": S("The text to write"),
          "mode": S("create (the default) or append", enum=["create", "append"])}, ["path", "content"]),
    tool("Edit", "Replace a text in a file with another. old_text must appear in the file exactly once, with its spaces "
         "and line breaks: give more of the lines around it to make it unique, or set replace_all to change every place "
         "it appears. Returns the lines around the change.",
         {"path": S("The file's path, relative to the project folder"), "old_text": S("The text to replace, as the file has it"),
          "new_text": S("The text to put in its place"), "replace_all": {"type": "boolean", "description": "Change every place old_text appears", "default": False}},
         ["path", "old_text", "new_text"]),
    tool("Bash", "Run a command in the shell, in the project folder, and return what it printed and its exit status. "
         "A command that runs longer than its timeout is stopped, and what it printed until then is returned. Do not "
         "read or write files with it: Read, Write and Edit do that, and long shell text fails on this system.",
         {"command": S("The command to run"), "timeout": N("Seconds before the command is stopped", default=120),
          "description": S("What the command does, in a few words, for the person")}, ["command"]),
    tool("Glob", "Find files by a pattern of their paths, such as src/**/*.rs or tests/test_*.py. Returns the paths that "
         "match, the most recently changed first, at most 200 of them.",
         {"pattern": S("The pattern of the paths"), "path": S("The folder to search in; the project folder if not given")}, ["pattern"]),
    tool("Grep", "Search the text of the project's files for a regular expression. Returns the matching lines with their "
         "files and line numbers, or only the files' paths. Binary files and the folders the project ignores are left out.",
         {"pattern": S("The regular expression"), "path": S("A file or folder to search in"), "glob": S("Only the files whose paths match this pattern"),
          "mode": S("content (the default): the lines; files: the paths only", enum=["content", "files"]),
          "ignore_case": {"type": "boolean", "description": "Match letters of either case"}}, ["pattern"]),
]
WORDS = ["amber", "brisk", "calm", "dusty", "early", "faint", "green", "heavy", "ivory", "jagged", "keen", "late", "mild"]
THINGS = ["anchor", "bridge", "candle", "dial", "engine", "funnel", "gasket", "hinge", "inlet", "jack", "kettle"]
REQUEST = re.compile(r"^msg_(\d+): (\d+) prompt tokens, (\d+) kept, (\d+) run in ([\d.]+) s")
START = re.compile(r"^msg_(\d+): the system text and the tools end at token (\d+)")
DIFFERS = re.compile(r"^msg_(\d+): the prompt differs from the context at token (\d+) of (\d+)")
STEP = re.compile(r"^S (\d+) (\d+) (x \S+ sum \S+) cpu \d+ read \d+ (picks \S+)")
PIECE = re.compile(r"^B (\d+) (\d+) (x \S+ picks \S+ sums \S+) ")
failed, log = [], []  # the checks that failed; the server's output


def check(ok, what):
    print(f"  {'ok' if ok else 'FAILED'}: {what}")
    if not ok:
        failed.append(what)


def post(path, body):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    conn.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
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


def body(system, messages, tools=TOOLS, limit=16):
    return dict(model="keyhole", system=system, tools=tools, messages=messages, max_tokens=limit, temperature=0, output_config={"effort": "low"})


def ask(n, what, system, messages, tools=TOOLS):
    """Sends request n; prints and returns its reply's text and the log's numbers (prompt, kept, read, seconds, start)."""
    reply = post("/v1/messages", body(system, messages, tools))
    line, start, differs = served(REQUEST, n, 50), served(START, n), served(DIFFERS, n)
    prompt, kept, read, seconds = int(line[2]), int(line[3]), int(line[4]), float(line[5])
    print(f"== request {n}, {what}: {prompt} prompt tokens, {kept} kept, {read} read in {seconds:.2f} s"
          + (f"; it differs from the context at token {differs[2]} of {differs[3]}" if differs else "")
          + (f"; a checkpoint stays at token {start[2]}, where the system text and the tools end" if start else ""))
    said = "".join(b.get("thinking", "") + b.get("text", "") for b in reply["content"])
    return said, prompt, kept, read, seconds, int(start[2]) if start else None


def session(t0, short, still):
    question = "What does the line for shelf 5 say? Quote it."
    target, lines = 9400, 0 if short else 400
    first = lambda n: [{"role": "user", "content": f"Here is the stock list:\n\n{stock(n)}\n\n{question}"}]
    bare = post("/v1/messages/count_tokens", body(SYSTEM, first(0)))["input_tokens"]  # the prompt without the file's lines
    if not short:  # as many lines as make the prompt 9,400 tokens, counted by the server
        for _ in range(3):
            counted = post("/v1/messages/count_tokens", body(SYSTEM, first(lines)))["input_tokens"]
            lines = max(1, round(lines * (target - bare) / (counted - bare)))
    counted = post("/v1/messages/count_tokens", body(SYSTEM, first(lines)))["input_tokens"]
    print(f"== the first conversation's file: {lines} lines, a prompt of {counted} tokens ({bare} without the file)")
    _, a_prompt, a_kept, _, _, start = ask(1, "the first conversation", SYSTEM, first(lines))
    check(a_kept == 0, "the first request is read from zero")
    check(start is not None and 1000 < start < a_prompt, "the server keeps a checkpoint where the system text and the tools end")

    second = [{"role": "user", "content": "Which tools can you use? Name them."}]
    said, b_prompt, b_kept, b_read, b_seconds, b_start = ask(2, "a second conversation, the same system text and tools", SYSTEM, second)
    check(start is not None and b_kept == start and b_start is None, "it is read from where the system text and the tools end")

    if time.time() - t0 > 125:
        print("== no time left in the job for requests 3 to 5")
        return
    _, _, c_kept, _, _, c_start = ask(3, "another system text and no tools", OTHER, second, tools=[])
    check(c_kept == 0 and c_start is not None and c_start != start, "it is read from zero, and a checkpoint stays at its own start's end")
    again, _, d_kept, _, _, d_start = ask(4, "the second conversation's first request again", SYSTEM, second)
    check(d_kept < 29 and d_start == start, "read again from before where it differs from the context (zero, or a checkpoint of request 3's first tokens), with the checkpoint at the first start's end once more")
    check(again == said, f"the same reply as when it was read from the kept place: {said[:80]!r}")
    ask(5, "the other system text again, to fill the trace's buffer", OTHER, second, tools=[])

    if os.environ.get("KEYHOLE_TRACE"):
        compare(os.environ["KEYHOLE_TRACE"], start, b_prompt, d_kept, still)


def reads(trace, lo, hi):
    """The trace's lines over positions [lo, hi), one (lines, experts) for each request that runs there, in order:
    each layer's line of each run (a piece's: hashes of its input, its picks with their weights and its sums; a step's,
    a run of up to 8 positions: hashes of its input and sums, and each position's picks with their weights), and the
    experts each position picked at each layer, where a step's line names them."""
    runs, last = [], None
    for line in open(trace, encoding="utf-8"):
        if not (m := STEP.match(line) or PIECE.match(line)):
            continue
        pos, layer = int(m[1]), int(m[2])
        if not lo <= pos < hi:
            continue
        if last is None or pos < last:  # a request runs from an earlier place than the one before ended
            runs.append(({}, {}))
        last = pos
        lines, experts = runs[-1]
        lines[(pos, layer)] = " ".join(m.groups()[2:])
        if line.startswith("S"):
            picks = [int(p.split(":")[0]) for p in m[4].removeprefix("picks ").split(",")]
            for k in range(0, len(picks), 10):  # ten picks a position
                experts[(pos + k // 10, layer)] = set(picks[k:k + 10])
    return runs


def held(what, a, b, split, still):
    """Prints how far two reads agree, and with --still checks that they are the same bits and picks."""
    (lines_a, experts_a), (lines_b, experts_b) = a, b
    same = sum(1 for key in lines_a if lines_b.get(key) == lines_a[key])
    both = [key for key in experts_a if key in experts_b]
    apart = sum(1 for key in both if experts_a[key] != experts_b[key])
    before = sum(1 for key in both if key[0] < split)
    print(f"== {what}: {same} of {sum(1 for key in lines_a if key in lines_b)} lines of a layer's run the same bits; the experts named at "
          f"{len(both)} rows of a position and a layer ({before} before token {split}, {len(both) - before} from there), {apart} rows of them other ones")
    if still:  # the same experts in VRAM for both reads: the same bits
        check(same == len(lines_a) == len(lines_b), f"{what}: every line the same bits")
        check(not apart, f"{what}: every pick the same, {10 * len(both)} of them")


def compare(trace, start, b_prompt, kept, still):
    # From the kept place on, request 2's lines against request 4's (requests 3 and 5 hold other positions, and request
    # 1 comes first). As a control, two reads from zero of the same tokens with no checkpoint between them: requests 1
    # and 4, up to the kept place, the runs that reach farthest into it (requests 3 and 5 are a few dozen tokens).
    runs = reads(trace, start, b_prompt + 16)
    if len(runs) < 2:
        return check(False, "the trace holds both reads")
    held(f"from the kept place on (token {start}), against a read from zero", runs[-2], runs[-1], b_prompt, still)
    runs = reads(trace, kept, start)
    reach = lambda run: max(pos for pos, _ in run[0])
    runs = [r for r in runs if reach(r) == max(map(reach, runs))]
    if len(runs) >= 2:
        held(f"the control: tokens {kept} to {start - 1} read twice ({'from zero' if kept == 0 else f'the second from token {kept}'})", runs[0], runs[-1], start, still)


def from_zero():
    """Requests 2, 3 and 4 alone (the server's msg_1 to msg_3): the second conversation's first request is read from
    zero twice, with the cut where the system text and the tools end if the engine makes one."""
    second = [{"role": "user", "content": "Which tools can you use? Name them."}]
    reads = []
    for n, (what, system, tools) in enumerate([("the second conversation's first request", SYSTEM, TOOLS), ("another system text and no tools", OTHER, []), ("the second conversation's first request again", SYSTEM, TOOLS)], 1):
        _, prompt, kept, read, seconds, _ = ask(n, what, system, second, tools)
        check(kept == 0, "read from zero")
        if system == SYSTEM:
            reads.append(seconds)
    print(f"== {prompt} tokens read from zero in {reads[0]:.2f} and {reads[1]:.2f} s")


def main(word, engine, model, warm, *flags):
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
        from_zero() if word == "zero" else session(t0, word == "short", "--still" in flags)
    finally:
        proc.terminate()
        proc.wait()
        time.sleep(0.2)
        print("== the server's log: how it started, and every request's lines of record")
        print("\n".join(line for line in log if re.match(r"msg_\d+: |a request |serving |loaded in ", line) or "experts in VRAM" in line or "NOT pinned" in line))
    print(f"{'all checks passed' if not failed else f'{len(failed)} checks failed'} in {time.time() - t0:.0f} s; the server is stopped")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    words = sys.argv[1:]
    word = words[0] if words[:1] in (["short"], ["zero"]) else ""
    if len(words) - bool(word) < 3:
        sys.exit(__doc__)
    main(word, *words[bool(word):])
