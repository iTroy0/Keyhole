"""Writes on deep in a served chat for a given time, and prints the passes and the speed.

  python -I lab/writeon.py ENGINE MODEL WARM HEAD SECONDS [--chars N] [--log FILE] [-- FLAGS ...]

The chat: N characters of this repository's documents as its context (330,000 unless given, some 113,000 tokens), then a
program in one file, written by a call of a tool, and that file written again with a change, which copies most of it from
the context; over and over, each time with another seed, as a session of tool calls writes. The engine's variables
(KEYHOLE_*) are the caller's. Its FLAGS are the app's for UD-IQ4_XS at a context of 262,144 unless given.

Two runs of one reply differ by 1 to 3%, and another number of experts in VRAM writes another text. In 300 seconds an engine
writes some 85,000 tokens here, and two engines then keep as many tokens a pass, so their milliseconds a pass compare. An
error of the engine's, such as a GPU that stopped answering, is printed."""

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

PORT = 8097
DOCUMENTS = ("docs/architecture.md", "docs/negative-results.md", "results/writing.md", "docs/setup.md", "results/reading.md")
WRITE = "Write a complete browser game in one file, breakout with levels, power-ups, a score board kept in localStorage and touch controls. Call the tool Write once with the whole file as game.html. No explanation before it."
AGAIN = "Now add a pause screen, a second ball power-up and sound by the Web Audio API. Call Write once with the whole new file."
TOOLS = [{"type": "function", "function": {"name": name, "description": what, "parameters": {
    "type": "object", "properties": {p: {"type": "string"} for p in given}, "required": given}}}
    for name, what, given in (("Write", "Writes a file.", ["file_path", "content"]), ("Bash", "Runs a command.", ["command"]))]


def ask(messages, most, seed):
    """The reply to `messages`, of `most` tokens at most, as the message that goes on the conversation."""
    body = {"model": "m", "stream": True, "max_tokens": most, "seed": seed, "messages": messages, "tools": TOOLS}
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = {"role": "assistant", "content": "", "tool_calls": []}
    for line in urllib.request.urlopen(request, timeout=300):
        if not line.startswith(b"data: ") or b"[DONE]" in line:
            continue
        for choice in json.loads(line[6:]).get("choices", []):
            delta = choice["delta"]
            reply["content"] += delta.get("content") or ""
            if delta.get("reasoning_content"):
                reply["reasoning_content"] = reply.get("reasoning_content", "") + delta["reasoning_content"]
            for call in delta.get("tool_calls", []):
                if call.get("id"):
                    reply["tool_calls"].append({"id": call["id"], "type": "function", "function": {"name": call["function"]["name"], "arguments": ""}})
                reply["tool_calls"][call["index"]]["function"]["arguments"] += call["function"].get("arguments", "")
    if not reply["tool_calls"]:
        del reply["tool_calls"]
    return reply


def main():
    args = sys.argv[1:]
    flags = ["--ctx", "262144", "--ram-gb", "14", "--draft", "8"]
    if "--" in args:
        args, flags = args[:args.index("--")], args[args.index("--") + 1:]
    options = {"--chars": "330000", "--log": None}
    while len(args) > 5:
        options[args[5]] = args[6]
        del args[5:7]
    engine, model, warm, head, seconds = args
    engine = os.path.abspath(engine)  # Windows starts no program by a relative path with slashes
    text = "\n\n".join(open(name, encoding="utf-8").read() for name in DOCUMENTS)[:int(options["--chars"])]
    stop = os.path.join(tempfile.mkdtemp(), "stop")
    server = subprocess.Popen([engine, "serve", model, warm, "--port", str(PORT), "--head", head, *flags], env={**os.environ, "KEYHOLE_STOP": stop},
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    log = []
    threading.Thread(target=lambda: log.extend(server.stdout), daemon=True).start()
    failed = None
    try:
        while not any(line.startswith("serving ") for line in list(log)):
            if server.poll() is not None:
                raise RuntimeError("the engine ended before it served: " + "".join(log)[-600:])
            time.sleep(0.1)
        first = [{"role": "system", "content": "You are a coding agent. Use the tools.\n\nThe project's documents:\n" + text}, {"role": "user", "content": WRITE}]
        reply, began, n = ask(first, 600, 1), time.time(), 0
        while time.time() - began < float(seconds):
            n += 1
            if n % 3 == 1:
                reply = ask(first, 2500, 100 + n)
            else:
                done = [{"role": "tool", "tool_call_id": call["id"], "content": "The file is written."} for call in reply.get("tool_calls", [])]
                ask(first + [reply] + done + [{"role": "user", "content": AGAIN}], 3000, 100 + n)
    except Exception as error:
        failed = repr(error)[:300]
    finally:
        open(stop, "w").close()
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.terminate()
        time.sleep(0.2)
    whole = "".join(log)
    if options["--log"]:
        open(options["--log"], "w", encoding="utf-8").write(whole)
    kinds = re.finditer(r"with the head, tokens written by the passes that began in thinking \d+ in (\d+) passes, in answers \d+ in (\d+) passes, in calls \d+ in (\d+) passes", whole)
    passes = sum(int(n) for m in kinds for n in m.groups())
    replies = [(int(tokens), float(secs)) for tokens, secs in re.findall(r"; (\d+) written in ([\d.]+) s", whole)]
    tokens, secs = sum(r[0] for r in replies), sum(r[1] for r in replies)
    print(f"{len(replies)} replies, {tokens} tokens in {secs:.0f} s = {tokens / max(secs, 1e-9):.1f} tok/s; {passes} passes of {1e3 * secs / max(passes, 1):.2f} ms, {tokens / max(passes, 1):.2f} tokens a pass" + (f"; stopped by {failed}" if failed else ""))
    for line in log:
        if re.search(r"panicked|^error|GPU stopped", line):
            print("  the engine:", line.strip()[:300])


main()
