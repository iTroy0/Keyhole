"""The engine's own VRAM over a session's kinds of work, as the app starts it for the 4-bit-experts word at a context
of 262,144 with 18 GB of RAM: after the load, during and after a long read, after a reply, after a new conversation,
after a second long read. Windows' count of the process's dedicated VRAM (GPU Process Memory, Dedicated Usage),
sampled about every second by typeperf, with the marks of each request's end. One rig job, from the repository's root:

    bash rig.sh NAME 178 python -I lab/vramgrow.py [TAG]

EXE=PATH runs another executable; MORE="KEYHOLE_X=1 ..." adds variables; CHARS=N cuts the first read to N characters;
SECOND=0 leaves out the second read. Its log and samples go to results/cache/vramgrow/.
"""
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "cache", "vramgrow")
TAG = sys.argv[1] if len(sys.argv) > 1 else "run"
PORT = 8091
EXE = os.environ.get("EXE") or os.path.join(ROOT, "engine", "target", "release", "keyhole-engine.exe")
ARGS = [r"models\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf",
        "engine/fixtures/qwen4-35b-warm-wiki-1200.bin", "--ctx", "262144", "--ram-gb", "18",
        "--head", r"models\Qwen4-35B-A3B-GGUF\mtp-Qwen4-35B-A3B-Q4_0.gguf",
        "--vision", r"models\Qwen4-35B-A3B-GGUF\mmproj-F16.gguf", "--port", str(PORT), "--ctx", "262144"]
VARS = {"KEYHOLE_SPARE_GB": "1.2", "KEYHOLE_BAR": "0", "KEYHOLE_HEAD_LIST": "65536", "KEYHOLE_TABLE": "1",
        "KEYHOLE_KV16": "1", "KEYHOLE_HALVES": "0", "KEYHOLE_WARM": "share", "KEYHOLE_TURNS": "1", "KEYHOLE_TIMES": "1"}
VARS.update(dict(v.split("=", 1) for v in os.environ.get("MORE", "").split()))
T0 = time.time()
LOG = os.path.join(OUT, f"vramgrow-{TAG}.log")
STOP = os.path.join(OUT, f"vramgrow-{TAG}.stop")
marks = []


def say(text):
    line = f"{time.time() - T0:7.1f} s  {text}"
    print(line, flush=True)
    marks.append(line)


def engine_mb(pid):
    """The process's dedicated VRAM now, in MB, by one typeperf sample of every GPU process instance."""
    got = subprocess.run(["typeperf", r"\GPU Process Memory(*)\Dedicated Usage", "-sc", "1"], capture_output=True, text=True)
    rows = list(csv.reader(line for line in got.stdout.splitlines() if line.startswith('"')))
    if len(rows) < 2:
        return None
    total = 0.0
    for name, value in zip(rows[0][1:], rows[1][1:]):
        if f"pid_{pid}_" in name and value.strip():
            total += float(value)
    return total / 1e6


def sampler(pid, stop, samples):
    while not stop.is_set():
        mb = engine_mb(pid)
        if mb is not None:
            samples.append((time.time() - T0, mb))


def ask(messages, max_tokens):
    body = json.dumps({"model": "m", "messages": messages, "max_tokens": max_tokens, "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body, {"content-type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=170) as r:
        reply = json.load(r)
    usage = reply.get("usage", {})
    text = reply["choices"][0]["message"].get("content") or ""
    return text, usage, time.time() - t


def text_of(paths, chars):
    out = []
    for p in paths:
        try:
            out.append(open(os.path.join(ROOT, p), encoding="utf-8", errors="replace").read())
        except OSError:
            pass
        if sum(map(len, out)) >= chars:
            break
    return "".join(out)[:chars]


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in (LOG, STOP):
        if os.path.exists(f):
            os.remove(f)
    env = dict(os.environ, **VARS, KEYHOLE_STOP=STOP)
    with open(LOG, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([EXE, "serve", *ARGS], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    say(f"engine started, pid {proc.pid}")
    while True:
        time.sleep(0.5)
        if proc.poll() is not None:
            say("the engine ended before it served")
            return
        if "serving " in open(LOG, encoding="utf-8", errors="replace").read():
            break
    vram_line = next((l.strip() for l in open(LOG, encoding="utf-8", errors="replace") if l.strip().startswith("VRAM: ")), "")
    say(f"serving; the load said: {vram_line[:90]}")
    stop, samples = threading.Event(), []
    th = threading.Thread(target=sampler, args=(proc.pid, stop, samples), daemon=True)
    th.start()
    try:
        time.sleep(3)
        say(f"MARK loaded: {engine_mb(proc.pid):.0f} MB")
        docs = ["docs/architecture.md", "docs/app.md", "docs/qwen4-35b.md", "docs/negative-results.md", "results/writing.md"]
        first = text_of(docs, int(os.environ.get("CHARS", "110000")))
        conv = [{"role": "user", "content": first + "\n\nSay OK and nothing else."}]
        text, usage, s = ask(conv, 1)
        say(f"long read: {usage} in {s:.1f} s")
        time.sleep(2)
        say(f"MARK after the long read: {engine_mb(proc.pid):.0f} MB")
        conv += [{"role": "assistant", "content": text or "OK"},
                 {"role": "user", "content": "Write a detailed summary of the documents above, section by section, about 1,500 words."}]
        text, usage, s = ask(conv, 1500)
        say(f"reply: {usage} in {s:.1f} s")
        time.sleep(2)
        say(f"MARK after the reply: {engine_mb(proc.pid):.0f} MB")
        text2, usage, s = ask([{"role": "user", "content": "Write a short poem about a keyhole."}], 200)
        say(f"new conversation: {usage} in {s:.1f} s")
        time.sleep(2)
        say(f"MARK after a new conversation: {engine_mb(proc.pid):.0f} MB")
        if time.time() - T0 < 105 and os.environ.get("SECOND", "1") == "1":
            more = text_of(["results/reading.md", "docs/benchmarks.md", "docs/quants.md", "results/files.md", "docs/setup.md"], 110_000)
            conv += [{"role": "assistant", "content": text or "Done."}, {"role": "user", "content": more + "\n\nSay OK and nothing else."}]
            text, usage, s = ask(conv, 1)
            say(f"second long read: {usage} in {s:.1f} s")
            time.sleep(2)
            say(f"MARK after the second long read: {engine_mb(proc.pid):.0f} MB")
    except Exception as e:  # the record says what failed and goes on to stop the engine
        say(f"failed: {e!r}")
    finally:
        stop.set()
        open(STOP, "w").close()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        say(f"engine ended, code {proc.returncode}")
    with open(os.path.join(OUT, f"vramgrow-{TAG}.samples.txt"), "w") as f:
        f.write("\n".join(marks) + "\n")
        f.writelines(f"{t:7.1f} {mb:8.0f}\n" for t, mb in samples)
    if samples:
        print("samples (s, MB):", " ".join(f"{t:.0f}:{mb:.0f}" for t, mb in samples[:: max(1, len(samples) // 40)]))


main()
