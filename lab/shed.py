"""Does `engine serve --shed` make room in a conversation, and is the reply after it sound? A scripted session.

    python -I lab/shed.py [sheds|large] ENGINE MODEL.gguf WARM.bin [ENGINE FLAGS...]

Starts `ENGINE serve MODEL.gguf WARM.bin --port 8093 --shed 4000 --shed-whole 2 FLAGS`, waits until it answers, runs
the session below through the Messages API and stops the server. Python's standard library only; temperature 0, so
a run repeats. Exits 1 if a check fails. One rig job (about 130 s on Qwen3.8-Flash-Next, 40 s on gpt-oss-20b). With
the word `sheds` it stops after the second shed and asks the model nothing (for measuring what is read again).

With the word `large`, another session, of large recent steps (`--shed 5000 --shed-whole 2`): the notes' first part
written and read back, then in every request a step that thinks at length (some 4,500 tokens) and writes a line to a
file, and a short step that reads that file back. At each shed the step before the newest is a large one. The server
leaves whole only the newest steps that leave `--shed-whole-tokens` (4,096 unless the flags say otherwise) or fewer
out of their short form: here the short newest one alone, where with `--shed-whole-tokens 0` among the flags (two
steps whole, as the rule was before) the large one is read again with it. It stops after the second shed and asks
the model nothing; it says what each shed read again and what they read in all, the number to hold against the other
rule's on the same script (about 140 s on Qwen3.8-Flash-Next with `--shed-whole-tokens 0`, 60 s without).

The session is a client's history of a job done in steps, written by this script and not by the model: the
assistant thinks, writes a part of some notes to a file (26 lines: a long argument), gets a line back, thinks, reads
the file back (a short argument, a long result), and so on, two steps more in every request. The model is asked for
8 tokens each time, which this script throws away: what is checked is what the server makes of the history.

  - Before a request its count is asked for twice (`/v1/messages/count_tokens`): the same answer both times, and the
    prompt the request then reports (`input_tokens + cache_read_input_tokens`) is that count.
  - Under the mark nothing is shed. At the mark the reply's usage has `keyhole_shed` {steps, from, to}, the count
    before it said the same, `to` is the prompt, and the server's log has the shed's line of record.
  - The session goes on until the mark is crossed twice. The second shed's request is streamed: the member is in
    `message_start` and in `message_delta`. It says where the prompt leaves the context and from where it is read
    again: with the checkpoint the server keeps at its edge, from the edge (KEYHOLE_SHED_PIN=0 in the environment
    leaves that checkpoint out, and the second number is then what the engine's own checkpoints give). On Qwen the
    first shed is read again from where the system text and the tools end, where the server keeps a checkpoint too.
  - Then the person asks for a line of a part whose text is no longer shown in either step that held it. A sound
    reply calls Read for that file; it does not answer from the server's line, nor quote it. The file's lines are
    sent back, and the answer must hold the line that was asked for.
"""
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time

PORT, MARK, WHOLE = 8093, 4000, 2
LARGE = 5000  # the mark of the session of large steps
SYSTEM = "You are a coding assistant at work in a project folder. Use the tools to read and write files. Be brief."
TOOLS = [
    {"name": "Read", "description": "Read a file. Returns its lines, each with its number.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string", "description": "The file's path"}}, "required": ["path"]}},
    {"name": "Write", "description": "Write a file with this content, in place of what it held.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string", "description": "The file's path"}, "content": {"type": "string", "description": "The file's text"}}, "required": ["path", "content"]}},
]
ADJECTIVES = ["amber", "brisk", "calm", "dusty", "early", "faint", "green", "heavy", "ivory", "jagged", "keen", "late", "mild"]
NOUNS = ["anchor", "bridge", "candle", "dial", "engine", "funnel", "gasket", "hinge", "inlet", "jack", "kettle"]
REQUEST = re.compile(r"^msg_(\d+): (\d+) prompt tokens, (\d+) kept, (\d+) run in ([\d.]+) s")
SHED = re.compile(r"^msg_(\d+): shed (\d+) steps of the history: the prompt (\d+) tokens to (\d+); it leaves the context at token (\d+), and (\d+) are read again from token (\d+) in ([\d.]+) s")
START = re.compile(r"^msg_(\d+): the system text and the tools end at token (\d+)")
failed, log = [], []  # the checks that failed; the server's output


def check(ok, what):
    print(f"  {'ok' if ok else 'FAILED'}: {what}")
    if not ok:
        failed.append(what)


def lines(i):
    """The 26 lines of part i of the notes: no two alike in the whole session."""
    return [f"Part {i}, line {n}: the {ADJECTIVES[(7 * i + n) % 13]} {NOUNS[(3 * i + 5 * n) % 11]} was checked on day {40 * i + n}." for n in range(1, 27)]


def steps(i):
    """The two steps of part i as a client sends them back: the part written, then read back."""
    name, text = f"notes/part-{i}.txt", lines(i)
    return [
        {"role": "assistant", "content": [{"type": "thinking", "thinking": f"Part {i} of the notes is next. I write it to {name}.", "signature": "keyhole"},
                                          {"type": "tool_use", "id": f"toolu_w{i}", "name": "Write", "input": {"path": name, "content": "\n".join(text) + "\n"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_w{i}", "content": f"Wrote {len(text)} lines to {name}."}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": f"{name} is written. I read it back to check it.", "signature": "keyhole"},
                                          {"type": "tool_use", "id": f"toolu_r{i}", "name": "Read", "input": {"path": name}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_r{i}", "content": "\n".join(f"{n}\t{line}" for n, line in enumerate(text, 1))}]},
    ]


def large_steps(i):
    """The two steps of request i of the session of large steps: one that thinks at length (some 4,500 tokens, no two
    sentences alike in the session) and writes a line to a file, and a short one that reads the file back."""
    name = f"notes/plan-{i}.txt"
    thoughts = " ".join(f"Thought {i}.{k}: the {ADJECTIVES[(5 * i + k) % 13]} {NOUNS[(7 * i + 3 * k) % 11]} of part {i} goes before day {30 * i + k}." for k in range(250))
    return [
        {"role": "assistant", "content": [{"type": "thinking", "thinking": thoughts, "signature": "keyhole"},
                                          {"type": "tool_use", "id": f"toolu_p{i}", "name": "Write", "input": {"path": name, "content": f"The plan for part {i}.\n"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_p{i}", "content": f"Wrote 1 lines to {name}."}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": f"toolu_q{i}", "name": "Read", "input": {"path": name}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_q{i}", "content": f"1\tThe plan for part {i}."}]},
    ]


def post(path, body):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    conn.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    reply = json.loads(r.read().decode())
    conn.close()
    assert r.status == 200, (r.status, reply)
    return reply


def streamed(body):
    """A streamed reply's events, in order."""
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    conn.request("POST", "/v1/messages", body=json.dumps(dict(body, stream=True)).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    assert r.status == 200, r.status
    events = [json.loads(line[6:]) for line in r.read().decode().splitlines() if line.startswith("data: ")]
    conn.close()
    return events


def served(pattern, n):
    """The line of the server's log about request n that `pattern` matches, as soon as it is there."""
    for _ in range(50):
        for line in reversed(log):
            if (m := pattern.match(line)) and int(m[1]) % 100000 == n:  # the last five digits count the requests
                return m
        time.sleep(0.1)


def session(t0, qwen, ask_model):
    body = lambda messages, limit: dict(model="keyhole", system=SYSTEM, tools=TOOLS, messages=messages, max_tokens=limit, temperature=0, output_config={"effort": "low"})
    messages = [{"role": "user", "content": "Write the project's notes into files under notes/, one part to a file, and read each back to check it."}]
    sheds, parts, quiet = [], 0, 0  # the sheds so far, the parts written, the requests since the last shed that shed nothing
    while len(sheds) < 2:
        assert parts < 12 and time.time() - t0 < 140, "the mark was not crossed twice in the time of a job"
        messages += steps(parts)
        parts += 1
        ask = body(messages, 8)
        count, again = post("/v1/messages/count_tokens", ask), post("/v1/messages/count_tokens", ask)
        if len(sheds) == 1 and "keyhole_shed" in count:  # the second shed, streamed
            events = streamed(ask)
            usage, last = events[0]["message"]["usage"], [e for e in events if e["type"] == "message_delta"][-1]["usage"]
            first = usage.get("keyhole_shed")
        else:
            usage = last = post("/v1/messages", ask)["usage"]
            first = None
        prompt, shed = last["input_tokens"] + last["cache_read_input_tokens"], last.get("keyhole_shed")
        line = served(REQUEST, parts)  # the script's n-th request is the server's msg_n: a count is not numbered
        print(f"== request {parts}: {2 * parts} steps; counted {count['input_tokens']}; {prompt} prompt tokens, {last['cache_read_input_tokens']} kept, {last['input_tokens']} run in {line[5]} s" + (f"; keyhole_shed {shed}" if shed else ""))
        check(count == again and count["input_tokens"] == prompt and count.get("keyhole_shed") == shed, "the count before the request, asked twice, is the request's prompt, and says whether it sheds")
        if not shed:
            check(prompt < MARK or 2 * parts <= WHOLE or (sheds and prompt < sheds[-1]["to"] + MARK // 4), "nothing is shed: the prompt is under the mark, or has not grown by a quarter of it since the last shed")
            quiet += bool(sheds)
            continue
        told = served(SHED, parts)
        check(shed["from"] >= MARK and shed["to"] == prompt and shed["to"] < shed["from"] and shed["steps"] == 2 * parts - WHOLE - sum(s["steps"] for s in sheds),
              f"shed at the mark: all but the last {WHOLE} steps are short, and `to` is the prompt")
        check(told is not None and [int(told[k]) for k in (2, 3, 4)] == [shed["steps"], shed["from"], shed["to"]] and int(told[6]) == last["input_tokens"] == prompt - int(told[7]),
              "the log's line of record says the same, and what was read again is the reply's input_tokens")
        if first is not None:
            check(first == shed and usage["input_tokens"] + usage["cache_read_input_tokens"] == prompt, "streamed: the member is in message_start, before the prompt is read, and in message_delta")
        leaves, again_from, seconds = int(told[5]), int(told[7]), float(told[8])
        print(f"  shed {len(sheds) + 1}: {shed['steps']} steps, {shed['from']} tokens to {shed['to']}; the prompt leaves the context at token {leaves} and is read again from token {again_from}: "
              f"{prompt - again_from} tokens in {seconds:.1f} s, {leaves - again_from} of them before the place where it leaves")
        if not sheds and qwen:
            start = served(START, 1)
            check(start is not None and again_from == int(start[2]), "the first shed is read again from where the system text and the tools end, where the server kept a checkpoint")
        if sheds and qwen and os.environ.get("KEYHOLE_SHED_PIN") != "0":
            check(leaves - again_from < 16, "the second shed is read again from the edge the first one left, where the server kept a checkpoint")
        elif sheds and not qwen:
            check(leaves - again_from < 1024, "the second shed is read again from the window gpt-oss kept before the edge: fewer than 1,024 tokens before it")
        sheds.append(shed)
    check(quiet >= 1, "between the two sheds a request shed nothing")
    if not ask_model:
        return

    # A line of a part that is short in both steps that held it, and not among the lines its result still shows:
    # what it says after its number, whatever spaces the model writes between the words.
    wanted = " ".join(lines(1)[11].split(": ")[1].rstrip(".").split())
    spaced = lambda text: " ".join(text.split())  # str.split takes every kind of space, the narrow ones too
    messages.append({"role": "user", "content": "One more thing: what does line 12 of notes/part-1.txt say? Give me the line word for word."})
    reply = post("/v1/messages", body(messages, 400))
    calls = [b for b in reply["content"] if b["type"] == "tool_use"]
    said = " ".join(b.get("text", "") + b.get("thinking", "") for b in reply["content"])
    print(f"== asked for line 12 of a part that is no longer shown: stop_reason {reply['stop_reason']}; usage {reply['usage']}")
    print(f"  thinking and text: {said[:600]!r}")
    print(f"  calls: {[(c['name'], c['input']) for c in calls]}")
    check(len(calls) == 1 and calls[0]["name"] == "Read" and calls[0]["input"].get("path", "").endswith("part-1.txt"), "the model calls Read for that file")
    check("no longer shown" not in json.dumps(reply) and "server's note" not in json.dumps(reply) and wanted not in spaced(said), "it neither quotes the server's line nor answers without the file")
    if calls and time.time() - t0 < 150:
        messages += [{"role": "assistant", "content": reply["content"]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": calls[0]["id"], "content": "\n".join(f"{n}\t{line}" for n, line in enumerate(lines(1), 1))}]}]
        reply = post("/v1/messages", body(messages, 400))
        answer = " ".join(b.get("text", "") for b in reply["content"])
        print(f"== the file's lines sent back: stop_reason {reply['stop_reason']}; usage {reply['usage']}\n  answer: {answer!r}")
        check(wanted in spaced(answer), f"the answer holds the line that was asked for: {wanted!r}")
    else:
        print("== the file's lines were not sent back: no call, or no time left in the job")


def large(t0, bounded):
    """The session of large steps (the docstring), request by request until the second shed."""
    body = lambda messages: dict(model="keyhole", system=SYSTEM, tools=TOOLS, messages=messages, max_tokens=8, temperature=0, output_config={"effort": "low"})
    messages = [{"role": "user", "content": "Write the project's notes into files under notes/, and a plan for each part."}] + steps(0)
    sheds, sent, n = [], 2, 0  # the sheds so far, the steps sent, the requests
    while len(sheds) < 2:
        assert n < 6 and time.time() - t0 < 160, "the mark was not crossed twice in the time of a job"
        n += 1
        if n > 1:
            messages += large_steps(n - 1)
            sent += 2
        ask = body(messages)
        count = post("/v1/messages/count_tokens", ask)
        usage = post("/v1/messages", ask)["usage"]
        prompt, shed = usage["input_tokens"] + usage["cache_read_input_tokens"], usage.get("keyhole_shed")
        line = served(REQUEST, n)
        print(f"== request {n}: {sent} steps; counted {count['input_tokens']}; {prompt} prompt tokens, {usage['cache_read_input_tokens']} kept, {usage['input_tokens']} run in {line[5]} s" + (f"; keyhole_shed {shed}" if shed else ""))
        check(count["input_tokens"] == prompt and count.get("keyhole_shed") == shed, "the count before the request is its prompt, and says whether it sheds")
        if not shed:
            continue
        told, whole = served(SHED, n), sent - sum(s["steps"] for s in sheds) - shed["steps"]
        check(told is not None and [int(told[k]) for k in (2, 3, 4)] == [shed["steps"], shed["from"], shed["to"]] and int(told[6]) == usage["input_tokens"],
              "the log's line of record says the same, and what was read again is the reply's input_tokens")
        check(whole == (1 if bounded else WHOLE), "the shed leaves whole the newest step alone, the large one before it short" if bounded else f"the shed leaves the last {WHOLE} steps whole, the large one among them")
        print(f"  shed {len(sheds) + 1}: {shed['steps']} steps, {shed['from']} tokens to {shed['to']}, {whole} left whole; {told[6]} tokens read again from token {told[7]} in {float(told[8]):.1f} s")
        sheds.append(dict(shed, again=int(told[6]), seconds=float(told[8])))
    print(f"== read again at the two sheds: {sum(s['again'] for s in sheds)} tokens in {sum(s['seconds'] for s in sheds):.1f} s")


def main(mode, engine, model, warm, *flags):
    sys.stdout.reconfigure(encoding="utf-8")
    engine = os.path.abspath(engine)  # Windows does not find a program by a relative path with slashes
    t0 = time.time()
    mark = LARGE if mode == "large" else MARK
    proc = subprocess.Popen([engine, "serve", model, warm, "--port", str(PORT), "--shed", str(mark), "--shed-whole", str(WHOLE), *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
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
        print(f"== engine serve --shed {mark} --shed-whole {WHOLE} {' '.join(flags)}: up in {time.time() - t0:.1f} s" + ("; KEYHOLE_SHED_PIN=0: no checkpoint is kept at the edge" if os.environ.get("KEYHOLE_SHED_PIN") == "0" else ""))
        if mode == "large":
            bound = flags[flags.index("--shed-whole-tokens") + 1] if "--shed-whole-tokens" in flags else None
            large(t0, bound != "0")
        else:
            session(t0, "qwen" in os.path.basename(model).lower(), mode == "ask")
    finally:
        proc.terminate()
        proc.wait()
        time.sleep(0.2)
        print("== the server's log: how it started, and every request's lines of record")
        print("\n".join(line for line in log if re.match(r"msg_\d+: |a request |serving |loaded in |  stale parts", line) or "experts in VRAM" in line or "NOT pinned" in line))
    print(f"{'all checks passed' if not failed else f'{len(failed)} checks failed'} in {time.time() - t0:.0f} s; the server is stopped")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    words = sys.argv[1:]
    mode = words[0] if words[:1] in (["sheds"], ["large"]) else "ask"
    words = words[mode != "ask":]
    if len(words) < 3:
        sys.exit(__doc__)
    main(mode, *words)
