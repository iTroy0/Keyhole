"""A conversation of two turns with a tool's call in it, through `engine serve`, as a coding client has one: OpenAI's chat
completions over HTTP, streamed.

    python -I lab/served.py ENGINE MODEL.gguf WARM.bin [--effort W] [--limit N] [--out FILE] [ENGINE FLAGS...]

Starts `ENGINE serve MODEL.gguf WARM.bin` on a free port with the flags that are not its own, waits until it answers, asks a
question that takes a tool, answers the call it gets, asks the next question once the model has used the result, and stops
that engine, by its own process and no other. It prints what came, whole, with the tokens and seconds of each request, and
checks:

- the model thinks, calls the tool with arguments that are JSON and name what was asked, and answers with what it gave;
- each request reads only what is new: it keeps every token of the prompt before it and of the reply, but the one that ended
  the turn (the usage of the answer says so, and the server's log);
- what reaches the client as text or thinking has none of the format's marks in it and no character cut in two;
- the lines of the load and of the picks that the app reads are in the log.

--effort: the effort asked for (high). --limit: the most tokens of a reply (1500). --out: the conversation as it came, every
event of every stream, as JSON. The replies are the model's likeliest tokens, so a run repeats. Python's standard library
alone. Exits 1 if a check fails.
"""
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time

LISTING = {"type": "function", "function": {
    "name": "list_directory",
    "description": "List the files of a folder, with their sizes in bytes.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "The folder, e.g. src"}}, "required": ["path"]},
}}
SYSTEM = "You are a coding assistant. Use the tools to look at files; do not guess what a folder holds. Answer briefly."
FIRST = "Which file in the folder src/parser is the largest, and how many times the size of the smallest is it?"
FILES = [{"name": "lexer.rs", "bytes": 12000}, {"name": "mod.rs", "bytes": 800}, {"name": "grammar.rs", "bytes": 36000}]
NEXT = "Schreib mir bitte einen kurzen Satz darüber auf Deutsch, mit einem passenden Emoji am Ende."  # letters and a sign of several bytes
MARKS = re.compile(r"\[/?(?:INST|THINK|TOOL_CALLS|ARGS|CALL_ID|TOOL_RESULTS|AVAILABLE_TOOLS|SYSTEM_PROMPT|MODEL_SETTINGS)\]|</?s>|<SPECIAL_\d+>|<\|\w+\|>|</?think>|</?tool_call>")
LOADED = [
    re.compile(r"^loaded in [\d.]+ s: \d+ experts in VRAM, room for \d+ in RAM( \((NOT )?locked\))"),
    re.compile(r"^\s*VRAM: [\d.]+ GB used of a budget of [\d.]+ GB, keys and values for \d+ positions, batches of up to \d+"),
]
PICKS = re.compile(r"^\s*the (\d+) tokens written before this prompt: VRAM [\d.]+%, RAM [\d.]+%, SSD [\d.]+% of their picks")
failed, log = [], []


def check(ok, what):
    print(f"  {'ok' if ok else 'FAILED'}: {what}")
    if not ok:
        failed.append(what)


def taken(args, name, default):
    """The value of a flag of this program, taken out of the engine's."""
    if name not in args:
        return default
    at = args.index(name)
    value = args[at + 1]
    del args[at:at + 2]
    return value


def chat(port, body):
    """One streamed request: the reply's message as a client sends it back, why it ended, its usage, its events, and the
    seconds to its first piece and from there to its end."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1200)
    began = time.time()
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    if r.status != 200:
        raise SystemExit(f"HTTP {r.status}: {r.read().decode()}")
    message, finish, usage, events, first = {"role": "assistant", "content": "", "reasoning_content": ""}, None, None, [], None
    for line in r:
        line = line.decode("utf-8").strip()  # strict: half a character is an error here
        if not line.startswith("data: "):
            continue
        if line == "data: [DONE]":
            break
        chunk = json.loads(line[6:])
        events.append(chunk)
        if "error" in chunk:
            raise SystemExit(f"the stream says: {chunk['error']}")
        choice = chunk["choices"][0]
        delta, finish, usage = choice["delta"], choice["finish_reason"] or finish, chunk.get("usage", usage)
        if first is None and any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls")):
            first = time.time()
        for key in ("content", "reasoning_content"):
            message[key] += delta.get(key) or ""
        for call in delta.get("tool_calls", []):
            calls = message.setdefault("tool_calls", [])
            if call["index"] == len(calls):
                calls.append({"id": call["id"], "type": "function", "function": {"name": call["function"]["name"], "arguments": ""}})
            calls[call["index"]]["function"]["arguments"] += call["function"].get("arguments") or ""
    conn.close()
    first = first or time.time()
    return message, finish, usage, events, first - began, time.time() - first


def turn(port, what, body, before):
    """A request of the conversation, printed and checked; `before` is the tokens the context held at its beginning."""
    message, finish, usage, events, waited, wrote = chat(port, body)
    size, kept, written = usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"], usage["completion_tokens"]
    print(f"== {what}")
    for name, text in [("thinking", message["reasoning_content"]), ("text", message["content"])]:
        if text:
            print(f"--- {name}\n{text}")
    for call in message.get("tool_calls", []):
        print(f"--- call\n{call['function']['name']}({call['function']['arguments']})")
    print(f"---\n  {finish}: a prompt of {size} tokens, {kept} kept, {size - kept} read in {waited:.2f} s = {(size - kept) / waited:.1f} tok/s; {written} written in {wrote:.2f} s = {written / max(wrote, 1e-9):.1f} tok/s")
    check(kept == before, f"the request read only what is new: {kept} tokens kept of the {before} there were")
    said = message["reasoning_content"] + message["content"]
    marks = MARKS.findall(said)
    check(not marks, f"no mark of the format in the text {marks or ''}")
    check("\ufffd" not in said, "no character cut in two")
    held = size + written - (finish != "length")  # the token that ended the turn is not run
    return message, finish, held, {"request": body, "message": message, "finish_reason": finish, "usage": usage, "events": events}


def conversation(port, effort, limit):
    options = {"tools": [LISTING], "temperature": 0, "reasoning_effort": effort, "max_tokens": limit, "stream": True}
    messages, record = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": FIRST}], []

    message, finish, held, said = turn(port, "a question that takes a tool", {"messages": messages, **options}, 0)
    record.append(said)
    calls = message.get("tool_calls", [])
    check(bool(message["reasoning_content"].strip()), "the model thinks")
    check(finish == "tool_calls" and len(calls) == 1 and calls[0]["function"]["name"] == "list_directory", "it calls the tool, once")
    if not calls:
        return record
    try:
        arguments = json.loads(calls[0]["function"]["arguments"])
    except ValueError:
        arguments = {}
    check("src/parser" in str(arguments.get("path")), f"with arguments that are JSON and name the folder: {arguments}")

    results = [{"role": "tool", "tool_call_id": c["id"], "content": json.dumps(FILES)} for c in calls]
    messages = messages + [message] + results
    message, finish, held, said = turn(port, "the tool's result", {"messages": messages, **options}, held)
    record.append(said)
    check(finish == "stop" and "grammar.rs" in message["content"] and "45" in message["content"], "the answer is right: grammar.rs, 45 times")

    messages = messages + [message, {"role": "user", "content": NEXT}]
    message, finish, held, said = turn(port, "the second question", {"messages": messages, **options}, held)
    record.append(said)
    check(finish == "stop" and any(ord(c) > 0xFFF for c in message["content"]), "an answer, with a sign of several bytes whole")
    return record


def main(args):
    effort, limit, out = taken(args, "--effort", "high"), int(taken(args, "--limit", "1500")), taken(args, "--out", None)
    engine, model, warm, *flags = args
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # Asked to stop through this file the engine leaves the GPU nothing to wait on. One given from outside is used, so
    # that whoever limits this run stops its engine too.
    own = tempfile.mkdtemp(prefix="keyhole-served-")
    stop = os.environ.get("KEYHOLE_STOP") or os.path.join(own, "stop")
    began = time.time()
    proc = subprocess.Popen([engine, "serve", model, warm, "--port", str(port), *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                            env={**os.environ, "KEYHOLE_STOP": stop, "KEYHOLE_TURNS": "1"})
    reader = threading.Thread(target=lambda: [log.append(line.rstrip("\n")) for line in proc.stdout], daemon=True)
    reader.start()
    record = []
    try:
        while not any(line.startswith("serving ") for line in log):
            if proc.poll() is not None:
                reader.join(5)
                raise SystemExit("the engine ended:\n" + "\n".join(log))
            time.sleep(0.05)
        print(f"the engine (process {proc.pid}) serves on port {port} after {time.time() - began:.1f} s")
        record = conversation(port, effort, limit)
    finally:
        if proc.poll() is None:
            open(stop, "w").close()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()  # this process alone; one on the CPU does not look at the file
                proc.wait()
        if os.path.exists(stop):
            os.remove(stop)  # the next engine of the same job is not to stop
        os.rmdir(own)
        reader.join(5)
        print("== the server's log\n" + "\n".join(log))
        if out:
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                json.dump({"flags": flags, "requests": record, "log": log}, f, ensure_ascii=False, indent=1)
    # The log is whole once the engine has ended: a request's own line comes after its answer.
    lines = LOADED[:1] if "--twin" in flags else LOADED
    check(all(any(rule.match(line) for line in log) for rule in lines), "the log has the load's lines as the app reads them")
    told = [int(m[1]) for m in map(PICKS.match, log) if m]
    wrote = [int(m[1]) for m in (re.search(r"; (\d+) written in", line) for line in log) if m]
    check(told == wrote[:-1] and len(wrote) == len(record), f"and before each prompt the picks of the tokens written before it: {told}")
    print("all checks passed" if not failed else f"{len(failed)} checks failed: " + "; ".join(failed))
    return bool(failed)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.exit(main(sys.argv[1:]))
