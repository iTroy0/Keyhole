"""Training Qwen4-35B-A3B's drafting head on the model's own replies, by distillation from the model itself.

The head (results/drafting.md) is one more layer of the model. A draft step at position q reads the token at q and the
model's residual at q - 1 (a chain's first step) or the head's own residual of the step before (a further step), and
gives logits for the token after q over the tokens it drafts from: the vocabulary's first 65,536 and the control tokens
(KEYHOLE_HEAD_LIST, the app's setting). Here it learns to make those nearer the model's own distribution on replies the
model wrote: the loss is the KL divergence from the model's distribution (its 32 most likely tokens and the rest's
mass, given the list) to the head's, at the first and the second step of a chain. The routed experts, the embedding,
the output matrix and the indexer stay as they are; the rest of the head's layer learns through the grid it is stored
in (Q4_0 or Q8_0, a straight-through estimate), so that the file written holds what was trained and judged. The text
the engine writes does not depend on the head (the model checks every draft), only how many drafts it keeps.

    python -I lab/headtrain.py prompts PROMPTS.json                  # the 159 requests the corpus asks
    python -I lab/headtrain.py corpus PROMPTS.json CORPUS.jsonl SEED [--port P] [--from I] [--to J] [--seconds S]
    python -I lab/headtrain.py seqs CORPUS.jsonl MODEL RUN [--seed S]   # the chats as tokens: RUN.bin, RUN.json
    python -I lab/headtrain.py teacher RUN MODEL                     # the model's distribution at every position: RUN.teach
    python -I lab/headtrain.py eval RUN[,RUN2...] MODEL HEAD [TRAINED.pt] [--hold K]
    python -I lab/headtrain.py train RUN[,RUN2...] MODEL HEAD OUT.pt [--steps N] [--lr X] [--hold K] [--positions P] [--chain C]
    python -I lab/headtrain.py write HEAD.gguf TRAINED.pt OUT.gguf   # the head's file with the trained tensors

`corpus` asks a served engine (`engine serve ... --port P`, 8099 by default) each request in turn, drawn as the app
draws (temperature 1, top-p 0.95, top-k 20, the seed given), and appends each answer to CORPUS.jsonl (the system text,
the request, the reasoning, the answer, the usage); requests already there with that seed are skipped, so a run goes on
where one stopped. RUN.dump: `engine dump MODEL WARM RUN.bin RUN.dump --head HEAD`, the model's residual at every
position. MODEL: the model's first file; HEAD: the head's file.
"""
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from gguf_bytes import header
from qwen4 import Qwen4, rms, rope, row_bytes
from qwen4_mtp import Head

torch.set_grad_enabled(True)  # qwen4_mtp turns it off when imported

ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "target", "release", "keyhole-engine.exe")
LONGEST = 2048  # positions a sequence keeps: below 2,051 the head's sparse attention reads every position
LIST = 65536  # the head drafts over the vocabulary's first LIST tokens and the control tokens (KEYHOLE_HEAD_LIST)
K = 32  # the model's most likely tokens kept at a position
TOP_P, TOP_K = 0.95, 20  # the sampler's, at temperature 1: the model card's settings, which the app uses
FROZEN = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "indexer.")  # the routed experts and the indexer stay
SEP = "<|endoftext|>"  # a special token: texts joined by it are tokenized in one call and split at it
Q4_0, Q8_0, F32, BF16 = 2, 8, 0, 30


def flag(args, name, default, cast=float):
    return cast(args[args.index(name) + 1]) if name in args else default


def threads(args):
    torch.set_num_threads(flag(args, "--threads", 8, int))


# ---- the corpus: requests, and the model's answers to them
SYSTEM = ("You are an assistant running on this PC, in Keyhole's chat window: you answer questions and you work on code.\n"
          "- Do what was asked, fully, in the simplest form that works, and add nothing that was not asked for.\n"
          "- Use Markdown: the answer first, steps as a numbered list, code and commands in fenced blocks named by language (```bash), a table to compare, headings only in long answers.\n"
          "- Be brief: say what you did, and what you did not check.")


def prompts(out):
    """159 requests of the kinds a coding assistant is asked, in an order drawn from a fixed seed: a function in one of
    12 languages (8 tasks each of 20), 30 explanations, 10 programs with a bug, 15 plans of a change, 8 sums."""
    import random
    random.seed(7)
    langs = ["Python", "JavaScript", "TypeScript", "Rust", "Go", "C", "C++", "Java", "Bash", "SQL", "C#", "Kotlin"]
    tasks = ["parses a CSV file with quoted fields and returns a list of records", "finds the longest palindromic substring of a string",
             "implements an LRU cache with a fixed capacity", "merges overlapping intervals", "validates an email address without a regex library",
             "computes the shortest path in a weighted graph", "reads a large log file and counts the most frequent error lines",
             "debounces a function call", "serializes a binary tree to a string and back", "rate-limits requests with a token bucket",
             "retries an HTTP request with exponential backoff", "checks whether a sudoku board is valid", "converts a Roman numeral to an integer",
             "watches a folder and reports new files", "splits a large file into chunks of a given size", "renders a Markdown table from a list of rows",
             "finds duplicate files in a folder by their content", "implements a trie with insert, search and prefix search",
             "computes a running median of a stream of numbers", "parses command-line arguments with subcommands"]
    concepts = ["how a B-tree keeps itself balanced", "the difference between a mutex and a semaphore", "how TCP congestion control works",
                "why floating-point addition is not associative", "how garbage collection by reference counting fails on cycles", "what a race condition is and how to find one",
                "how a hash map handles collisions", "the CAP theorem with an example", "how HTTPS establishes a session", "what memoization trades",
                "how virtual memory and paging work", "the difference between processes and threads", "how a JIT compiler speeds up code",
                "what makes a sort stable", "how database indexes speed up queries and when they slow writes", "how attention works in a transformer",
                "what a mixture-of-experts model is", "how git stores history", "what idempotency means for an API", "how CSS specificity is decided"]
    bugs = [("Python", "def average(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total / len(xs)\n\nprint(average([]))"),
            ("JavaScript", "for (var i = 0; i < 3; i++) {\n  setTimeout(() => console.log(i), 100);\n}"),
            ("Rust", "fn main() {\n    let v = vec![1, 2, 3];\n    let first = &v[0];\n    let mut v2 = v;\n    v2.push(4);\n    println!(\"{}\", first);\n}"),
            ("Python", "def add_item(item, items=[]):\n    items.append(item)\n    return items\n\nprint(add_item(1)); print(add_item(2))"),
            ("C", "#include <stdio.h>\nint main() {\n  char name[8];\n  scanf(\"%s\", name);\n  printf(\"Hello %s\\n\", name);\n}"),
            ("Go", "func main() {\n    ch := make(chan int)\n    ch <- 1\n    fmt.Println(<-ch)\n}"),
            ("SQL", "SELECT name, COUNT(*) FROM orders JOIN customers ON orders.customer_id = customers.id GROUP BY customers.id;"),
            ("Bash", "for f in $(ls *.txt); do\n  mv $f ${f%.txt}.md\ndone"),
            ("TypeScript", "async function load(ids: number[]) {\n  const out = [];\n  ids.forEach(async id => out.push(await fetch(`/api/${id}`)));\n  return out;\n}"),
            ("Java", "List<Integer> xs = new ArrayList<>(List.of(1, 2, 3));\nfor (Integer x : xs) { if (x == 2) xs.remove(x); }")]
    goals = ["add user login with sessions to a small Express app", "move a Flask app's settings into environment variables",
             "speed up a slow test suite that hits a real database", "add a dark mode toggle to a static website and remember the choice",
             "set up a GitHub Actions workflow that runs tests and lint", "refactor a 2,000-line Python module into smaller files",
             "add pagination to a REST endpoint", "find why a React page re-renders on every keystroke", "cache expensive API responses for five minutes",
             "migrate a SQLite database to PostgreSQL without downtime", "add structured logging to a Go service", "write a Dockerfile for a Node.js app",
             "profile a Python script that runs out of memory", "make a CLI tool installable with pip", "add retries and timeouts to all outgoing HTTP calls"]
    sums = ["How many ways can 8 rooks be placed on a chessboard so that none attack each other? Show the reasoning.",
            "A train leaves at 9:40 and travels 210 km at 84 km/h. When does it arrive?", "What is the probability of rolling at least one six in four throws of a die?",
            "Find all integer solutions of x^2 - y^2 = 45.", "Prove that the square root of 2 is irrational.", "What is the sum of the first 100 odd numbers, and why?",
            "Estimate how many bytes a 4K image with 8-bit RGBA channels takes, and how long it takes to send over a 100 Mbit/s link.",
            "A model writes 180 tokens per second. How long does a 3,000-token reply take, and how many replies fit in an hour?"]
    out_list = [f"Write a {l} function that {t}. Explain the edge cases." for l in langs for t in random.sample(tasks, 8)]
    out_list += [f"Explain {c}." for c in concepts]
    out_list += [f"Explain {c} to a junior developer, with a short code example." for c in random.sample(concepts, 10)]
    out_list += [f"This {l} code has a bug. Find it, explain it, and give a fixed version:\n\n```{l.lower()}\n{code}\n```" for l, code in bugs]
    out_list += [f"I want to {g}. Plan the steps, name the files you would change, and show the key code." for g in goals]
    out_list += sums
    random.shuffle(out_list)
    json.dump(out_list, open(out, "w", encoding="utf8"), ensure_ascii=False, indent=0)
    print(f"{out}: {len(out_list)} requests")


def corpus(prompts_path, out, seed, *args):
    import urllib.request
    port, seed = flag(args, "--port", 8099, int), int(seed)
    asks = json.load(open(prompts_path, encoding="utf8"))
    done = set()
    if os.path.exists(out):
        done = {(r["i"], r["seed"]) for r in map(json.loads, open(out, encoding="utf8"))}
    url = f"http://127.0.0.1:{port}"
    for _ in range(300):  # the engine's load
        try:
            urllib.request.urlopen(url + "/v1/models", timeout=2).read()
            break
        except OSError:
            time.sleep(1)
    else:
        sys.exit(f"nothing answers on port {port}")
    end = time.time() + flag(args, "--seconds", 1e9)
    for i in range(flag(args, "--from", 0, int), min(flag(args, "--to", len(asks), int), len(asks))):
        if (i, seed) in done:
            continue
        if time.time() > end:
            print("the time given is spent", flush=True)
            break
        body = {"model": "keyhole", "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": asks[i]}],
                "max_tokens": 2500, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": seed}
        t0 = time.time()
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=900).read())
        m = r["choices"][0]["message"]
        rec = {"i": i, "seed": seed, "system": SYSTEM, "prompt": asks[i], "reasoning": m.get("reasoning_content") or "", "content": m.get("content") or "",
               "finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage"), "s": round(time.time() - t0, 1)}
        with open(out, "a", encoding="utf8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{i}: {(r.get('usage') or {}).get('completion_tokens')} tokens in {rec['s']} s, {rec['finish']}", flush=True)


# ---- the corpus as token sequences
def tokenize(model, texts, tmp):
    """The engine's tokens of each text, in two calls: SEP alone (one token), then the texts joined by it."""
    said = lambda path: [int(t) for t in subprocess.run([ENGINE, "tokens", model, path], capture_output=True, text=True, check=True).stdout.split()]
    sep = said(SEP)
    assert len(sep) == 1, f"{SEP} is not one token: {sep}"
    open(tmp, "w", encoding="utf8", newline="").write(SEP.join(texts))
    ids = said("@" + tmp)
    os.remove(tmp)
    out = [[]]
    for t in ids:
        if t == sep[0]:
            out.append([])
        else:
            out[-1].append(t)
    assert len(out) == len(texts), f"{len(out)} pieces for {len(texts)} texts"
    return out


def seqs(corpus, model, run, *args):
    """Each request rendered as the engine renders it for Qwen4-35B-A3B (engine/src/qwen/template.rs, render_qwen4:
    no effort word is "high"), then the model's reply as it writes one: `\\n`, the reasoning, `\\n</think>\\n\\n`, the
    answer, `<|im_end|>`. The first LONGEST tokens of each go into RUN.bin (a u32 count and the tokens), and RUN.json
    gets each one's request, prompt index, count and first written position. --seed S: the requests drawn with seed S alone."""
    rows = [json.loads(line) for line in open(corpus, encoding="utf8")]
    rows = [r for r in rows if "--seed" not in args or r["seed"] == flag(args, "--seed", 0, int)]
    prompts = [("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\n" + r["system"].strip() +
                "<|im_end|>\n<|im_start|>user\n" + r["prompt"].strip() + "<|im_end|>\n<|im_start|>assistant\n<think>") for r in rows]
    wholes = [p + "\n" + r["reasoning"].strip() + "\n</think>\n\n" + r["content"].strip() + "<|im_end|>" for p, r in zip(prompts, rows)]
    firsts, alls = tokenize(model, prompts, run + ".txt"), tokenize(model, wholes, run + ".txt")
    words, made = [], []
    for r, first, whole in zip(rows, firsts, alls):
        assert whole[: len(first)] == first, f"request {r['i']}: the prompt's tokens differ inside the whole"
        tokens = whole[:LONGEST]
        words += [len(tokens)] + tokens
        made.append({"i": r["i"], "seed": r["seed"], "n": len(tokens), "first": len(first), "finish": r.get("finish")})
    np.array(words, dtype=np.uint32).tofile(run + ".bin")
    json.dump(made, open(run + ".json", "w"))
    print(f"{run}.bin: {len(made)} sequences, {sum(m['n'] for m in made):,} tokens, {sum(m['n'] - m['first'] for m in made):,} of them written")


# ---- the model's residual, and its distribution made of it
class Dump:
    """`engine dump`'s file, read in place: for each sequence its tokens [n] and the model's residual [n, 4, d] (f32)."""

    def __init__(self, path):
        self.raw = np.memmap(path, dtype=np.uint8, mode="r")
        streams, self.d, count = (int(v) for v in np.frombuffer(self.raw[:12], dtype=np.uint32))
        assert streams == 4
        self.seqs, at = [], 12
        for _ in range(count):
            n = int(np.frombuffer(self.raw[at : at + 4], dtype=np.uint32)[0])
            self.seqs.append((n, at + 4, at + 4 + 4 * n))
            at += 4 + 4 * n + 16 * self.d * n
        assert at == self.raw.size, f"{path}: {self.raw.size - at} bytes left over"

    def get(self, s):
        n, tokens, resid = self.seqs[s]
        return (torch.from_numpy(np.frombuffer(self.raw[tokens : tokens + 4 * n], dtype=np.uint32).astype(np.int64)),
                torch.from_numpy(np.frombuffer(self.raw[resid : resid + 16 * self.d * n], dtype=np.float32).copy()).view(n, 4, self.d))


def draftable(model):
    """The tokens the head drafts from, as the engine lists them (open.rs, KEYHOLE_HEAD_LIST): the first LIST of the
    output's rows, and every control (3) and user-defined (4) token."""
    meta, tensors = header(model, keep=("tokenizer.ggml.token_type",))
    types = meta["tokenizer.ggml.token_type"]
    vocab = tensors["token_embd.weight"][0][1] if "token_embd.weight" in tensors else len(types)
    return torch.tensor([t for t in range(vocab) if t < LIST or (t < len(types) and int(types[t]) in (3, 4))])


def teacher(run, model, *args):
    """The model's distribution over the next token at every position, made of the dumped residual by its own output
    layer (Qwen4.logits: its output mixer and Q8_0 output matrix, in f32): for each sequence its K most likely tokens
    [n, K] (u32), their logits [n, K], the logits' log-sum-exp [n] and that of the head's list [n] (f32)."""
    threads(args)
    torch.set_grad_enabled(False)
    dump, main = Dump(run + ".dump"), Qwen4(model)
    w, listed = main.W("output.weight"), draftable(model)
    with open(run + ".teach", "wb") as f:
        t0, done, same, written = time.time(), 0, 0, 0
        metas = json.load(open(run + ".json"))
        for s in range(len(dump.seqs)):
            tokens, resid = dump.get(s)
            parts = []
            for part in resid.split(256):
                h = main.mix(part, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")[0]
                logits = h @ w.T
                v, i = logits.topk(K, dim=-1)
                parts.append((i, v, logits.logsumexp(-1), logits[:, listed].logsumexp(-1)))
            ids, vals, lse, lse_list = (torch.cat(x) for x in zip(*parts))
            for x, typ in ((ids, "<u4"), (vals, "<f4"), (lse, "<f4"), (lse_list, "<f4")):
                f.write(x.numpy().astype(typ).tobytes())
            first = metas[s]["first"]
            same += int((ids[first:-1, 0] == tokens[first + 1 :]).sum())  # the text's next token, the model's most likely
            written += len(tokens) - 1 - first
            done += len(tokens)
            print(f"sequence {s + 1} of {len(dump.seqs)}: {done:,} positions, {time.time() - t0:.0f} s", flush=True)
    print(f"the text's next token was the model's most likely at {100 * same / max(1, written):.1f}% of the {written:,} written positions")


class Teacher:
    """`teacher`'s file, read in place beside the dump whose sequences it follows."""

    def __init__(self, path, dump):
        self.raw, self.at, at = np.memmap(path, dtype=np.uint8, mode="r"), [], 0
        for n, _, _ in dump.seqs:
            self.at.append((n, at))
            at += n * (8 * K + 8)
        assert at == self.raw.size, f"{path} does not follow the dump"

    def get(self, s):
        n, at = self.at[s]
        part = lambda off, count, dtype: np.frombuffer(self.raw[at + off : at + off + 4 * count], dtype=dtype)
        ids = torch.from_numpy(part(0, n * K, np.uint32).astype(np.int64)).view(n, K)
        vals = torch.from_numpy(part(4 * n * K, n * K, np.float32).copy()).view(n, K)
        return ids, vals, torch.from_numpy(part(8 * n * K, n, np.float32).copy()), torch.from_numpy(part(8 * n * K + 4 * n, n, np.float32).copy())


class Data:
    """One run's sequences, or several runs' (RUN,RUN2,...) one after another: `get(s)` gives sequence s's tokens and
    residual, and its teacher's K most likely, their logits and the two log-sum-exps."""

    def __init__(self, runs):
        self.parts, self.metas = [], []
        for run in runs.split(","):
            dump = Dump(run + ".dump")
            metas = json.load(open(run + ".json"))
            assert len(metas) == len(dump.seqs)
            self.parts += [(dump, Teacher(run + ".teach", dump), s) for s in range(len(metas))]
            self.metas += metas

    def get(self, s):
        dump, teach, at = self.parts[s]
        return dump.get(at), teach.get(at)

    def split(self, hold):
        """The sequences learned from and those held out: the held-out ones are all of the last `hold` prompts."""
        prompts = sorted({m["i"] for m in self.metas})
        held = set(prompts[len(prompts) - hold :])
        return [s for s, m in enumerate(self.metas) if m["i"] not in held], [s for s, m in enumerate(self.metas) if m["i"] in held]


# ---- the grids the head's file stores weights in
def rounded(x):
    """C's roundf: halves away from zero."""
    return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)


def on_grid(w, typ):
    """w as the file stores it and the engine reads it back: Q4_0 and Q8_0 as llama.cpp quantizes (quantize_row_q4_0_ref,
    quantize_row_q8_0_ref: the scale in f16, the codes from the scale in f32), F32 as it is."""
    if typ not in (Q4_0, Q8_0):
        return w
    b = w.detach().reshape(-1, 32)
    if typ == Q4_0:
        big = b.gather(1, b.abs().argmax(1, keepdim=True))[:, 0]  # the value of the largest magnitude, the first of equals
        d = big / -8
        q = torch.clamp(torch.floor(b * torch.where(d != 0, 1 / d, torch.zeros_like(d))[:, None] + 8.5), 0, 15) - 8
    else:
        d = b.abs().amax(1) / 127
        q = rounded(b * torch.where(d != 0, 1 / d, torch.zeros_like(d))[:, None])
    return (q * d.half().float()[:, None]).view_as(w)


def stored(w, typ):
    """The bytes of w [rows, row length] as the file stores it in `typ`."""
    x = w.detach().float().contiguous()
    if typ == F32:
        return x.numpy().astype("<f4").tobytes()
    if typ == BF16:
        b = x.numpy().view(np.uint32).astype(np.uint64)
        return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype("<u2").tobytes()
    b = x.reshape(-1, 32)
    if typ == Q4_0:
        big = b.gather(1, b.abs().argmax(1, keepdim=True))[:, 0]
        d = big / -8
        q = torch.clamp(torch.floor(b * torch.where(d != 0, 1 / d, torch.zeros_like(d))[:, None] + 8.5), 0, 15).to(torch.uint8).numpy()
        out = np.zeros((len(b), 18), dtype=np.uint8)
        out[:, :2] = d.numpy().astype("<f2").view(np.uint8).reshape(-1, 2)
        out[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
        return out.tobytes()
    if typ == Q8_0:
        d = b.abs().amax(1) / 127
        q = rounded(b * torch.where(d != 0, 1 / d, torch.zeros_like(d))[:, None]).to(torch.int8).numpy()
        out = np.zeros((len(b), 34), dtype=np.uint8)
        out[:, :2] = d.numpy().astype("<f2").view(np.uint8).reshape(-1, 2)
        out[:, 2:] = q.view(np.uint8)
        return out.tobytes()
    raise ValueError(f"type {typ} is not written here")


# ---- the head, trainable
class Trained(Head):
    """The head with its tensors decoded once into memory: those it learns as parameters (read through their grid),
    the rest as they are; the output matrix as the list's rows alone."""

    def __init__(self, model, head, grid=True):
        super().__init__(model, head)
        p, self.grid = f"blk.{self.l}.", grid
        self.params, self.fixed, self.typ, self.now = {}, {}, {}, {}
        for name, (dims, typ, _, _) in self.tensors.items():
            if not (name.startswith(p) or name in ("token_embd.weight", "output.weight")):
                continue
            w = Head.rows(self, name, 0, math.prod(dims[1:]))
            if name.startswith(p) and not any(f in name for f in FROZEN):
                self.params[name], self.typ[name] = torch.nn.Parameter(w), typ
            else:
                self.fixed[name] = w
        self.listed = draftable(model)
        self.out = self.fixed.pop("output.weight")[self.listed].contiguous()
        self.place = torch.full((self.tensors["output.weight"][0][1],), -1, dtype=torch.int64)  # a token's row in `out`, -1 if none
        self.place[self.listed] = torch.arange(len(self.listed))
        print(f"the head's layer {self.l}: {sum(v.numel() for v in self.params.values()):,} weights learn, "
              f"{sum(v.numel() for v in self.fixed.values()):,} stay; it drafts over {len(self.listed):,} tokens", flush=True)

    def fresh(self):
        """Forgets the weights read through their grid: after the parameters move, before the next run."""
        self.now = {}

    def W(self, name):
        if name in self.params:
            if name not in self.now:
                w = self.params[name]
                self.now[name] = w + (on_grid(w, self.typ[name]) - w).detach() if self.grid else w  # straight through
            return self.now[name]
        return self.fixed[name]

    def rows(self, name, start, count):
        return self.W(name)[start : start + count]

    def embed(self, tokens):
        return self.fixed["token_embd.weight"][torch.as_tensor(tokens)][:, None, :].repeat(1, self.streams, 1)

    def chains(self, tokens, resid, sel, steps):
        """Chains of `steps` draft steps from the positions `sel` [S] of a sequence (tokens [T], the model's residual
        [T, 4, d]), each step on the token the text has there: the input of the head's output layer [S, d] at each step.
        Step j at q + j reads the token at q + j and, for j = 0, the model's residual at q - 1, else the head's own of
        step j - 1; its attention reads the head's cache at positions 0..q (each made of its token and the model's
        residual before it, as the engine fills it) and the chain's own steps 1..j, as the engine's chains do. Dense:
        below 2,051 positions the indexer picks every block."""
        p, T, S = f"blk.{self.l}.", len(tokens), len(sel)
        H, KV, D, G = self.heads, self.kv, self.dim, self.heads // self.kv
        attn = (p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight")
        key = lambda h, at: rope(rms(self.mm(h, p + "attn_k.weight").view(len(h), KV, D)) * self.vec(p + "attn_k_norm.weight"), at, self.base).repeat_interleave(G, 1)
        value = lambda h: self.mm(h, p + "attn_v.weight").view(len(h), KV, D).repeat_interleave(G, 1)
        x0 = self.inputs(tokens, torch.cat([torch.zeros(1, self.streams, self.d), resid[:-1]]))
        h1, w1 = self.mix(x0, *attn)
        pos = torch.arange(T)
        kc, vc = key(h1, pos), value(h1)
        seen = pos[None, :] <= sel[:, None]  # [S, T]: the cache's entries a chain reads
        x, h, w, own_k, own_v, outs = x0[sel], h1[sel], w1[sel], [], [], []
        for j in range(steps):
            at = sel + j
            Q = self.mm(h, p + "attn_q.weight").view(S, H, 2 * D)
            q = rope(rms(Q[..., :D]) * self.vec(p + "attn_q_norm.weight"), at, self.base)
            s = (torch.einsum("chd,thd->cht", q, kc) / 16).masked_fill(~seen[:, None, :], float("-inf"))
            if j:
                own_k.append(key(h, at))
                own_v.append(value(h))
                s = torch.cat([s, torch.einsum("chd,cjhd->chj", q, torch.stack(own_k, 1)) / 16], -1)
            a = s.softmax(-1)
            o = torch.einsum("cht,thd->chd", a[..., :T], vc)
            if j:
                o = o + torch.einsum("chj,cjhd->chd", a[..., T:], torch.stack(own_v, 1))
            o = o * torch.sigmoid(Q[..., D:])
            x = x + w[..., None] * self.mm(o.flatten(1), p + "attn_output.weight")[:, None, :]
            hf, wf = self.mix(x, p + "hc_ffn_norm.weight", p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight")
            x = x + wf[..., None] * self.moe(self.l, hf)[0][:, None, :]
            outs.append(self.mix(x, p + "nextn.hc_head_norm.weight", p + "nextn.hc_head_down.weight", p + "nextn.hc_head_up.weight")[0])
            if j + 1 < steps:
                x = self.inputs(tokens[sel + j + 1], x)
                h, w = self.mix(x, *attn)
        return outs

    def judged(self, hidden, ids, vals, lse, lse_list):
        """At each row: the KL divergence from the model's distribution given the list (its K most likely and the rest)
        to the head's; the chance that the sampler's draw is the head's draft (its most likely); whether the model's
        most likely is the draft; and the head's probability of its draft (its confidence)."""
        logq = (hidden @ self.out.T).log_softmax(-1)
        at = self.place[ids]
        inside = at >= 0
        lp = torch.where(inside, vals - lse_list[:, None], torch.zeros_like(vals))
        pk = torch.where(inside, lp.exp(), torch.zeros_like(vals))
        lq = logq.gather(1, at.clamp_min(0))
        p_rest = (1 - pk.sum(1)).clamp_min(1e-12)
        q_rest = (1 - torch.where(inside, lq.exp(), torch.zeros_like(lq)).sum(1)).clamp_min(1e-12)
        kl = torch.where(inside, pk * (lp - lq), torch.zeros_like(lp)).sum(1) + p_rest * (p_rest.log() - q_rest.log())
        with torch.no_grad():
            best, draft = logq.max(-1)
            draft = self.listed[draft]
            kept = (drawn(vals) * (ids == draft[:, None])).sum(1)
            return kl, kept, (ids[:, 0] == draft).float(), best.exp()


def drawn(vals):
    """The sampler's probabilities of a row's K most likely tokens at temperature 1, top-k TOP_K, then top-p TOP_P over
    them (engine/src/sampling.rs, `weighed`): 0 past its cut."""
    w = (vals[:, :TOP_K] - vals[:, :1]).exp()
    before = w.cumsum(1) - w
    w = torch.where(before < TOP_P * w.sum(1, keepdim=True), w, torch.zeros_like(w))
    return torch.cat([w / w.sum(1, keepdim=True), torch.zeros(len(vals), K - TOP_K)], 1)


def judge(m, data, which, every=2, steps=2):
    """Over the sequences `which`, at every `every`-th written position: the mean KL, draws kept and most likely kept
    of each step of the chains, the confidence, and both steps kept."""
    with torch.no_grad():
        sums, n = torch.zeros(steps, 4), 0
        both = 0.0
        for s in which:
            (tokens, resid), (ids, vals, lse, lse_list) = data.get(s)
            sel = torch.arange(data.metas[s]["first"], len(tokens) - steps + 1, every)
            m.fresh()
            for part in sel.split(1024):
                outs = m.chains(tokens, resid, part, steps)
                kept = []
                for j, hidden in enumerate(outs):
                    r = part + j
                    marks = m.judged(hidden, ids[r], vals[r], lse[r], lse_list[r])
                    sums[j] += torch.stack([x.sum() for x in marks])
                    kept.append(marks[1])
                both += float((kept[0] * kept[1]).sum()) if steps > 1 else 0.0
                n += len(part)
        mean = sums / max(1, n)
        return {"kl": mean[:, 0].tolist(), "drawn": mean[:, 1].tolist(), "greedy": mean[:, 2].tolist(), "sure": mean[:, 3].tolist(), "both": both / max(1, n), "n": n}


def said(r):
    steps = len(r["kl"])
    one = "; ".join(f"step {j + 1}: KL {r['kl'][j]:.4f}, draws kept {100 * r['drawn'][j]:.2f}%, most likely kept {100 * r['greedy'][j]:.2f}%, confidence {r['sure'][j]:.3f}" for j in range(steps))
    return f"{one}; both steps kept {100 * r['both']:.2f}% ({r['n']:,} positions)"


def evaluate(run, model, head, *args):
    threads(args)
    m, data = Trained(model, head, grid="--no-grid" not in args), Data(run)
    trained = next((a for a in args if a.endswith(".pt")), None)
    if trained:
        for name, w in torch.load(trained).items():
            m.params[name].data.copy_(w)
    t0 = time.time()
    print(f"{trained or 'the head as it is'}: held out, {said(judge(m, data, data.split(flag(args, '--hold', 12, int))[1]))} ({time.time() - t0:.0f} s)", flush=True)


def train(run, model, head, out, *args):
    threads(args)
    steps, lr, hold, most, chain = flag(args, "--steps", 400, int), flag(args, "--lr", 5e-5), flag(args, "--hold", 12, int), flag(args, "--positions", 256, int), flag(args, "--chain", 2, int)
    every = flag(args, "--judge", 100, int)
    m, data = Trained(model, head, grid="--no-grid" not in args), Data(run)
    learn, held = data.split(hold)
    print(f"{len(learn)} sequences learned from, {len(held)} held out; {steps} steps of {most} positions, chains of {chain}, lr {lr}", flush=True)
    t0 = time.time()
    first = judge(m, data, held)
    print(f"before: {said(first)} ({time.time() - t0:.0f} s)", flush=True)
    opt = torch.optim.AdamW(m.params.values(), lr=lr, betas=(0.9, 0.98), weight_decay=0.0)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(i, steps) / steps))))
    g = torch.Generator().manual_seed(1)
    best, t0, ran = first["drawn"][0] + first["both"], time.time(), torch.zeros(4)
    for step in range(1, steps + 1):
        s = learn[int(torch.randint(len(learn), (1,), generator=g))]
        (tokens, resid), (ids, vals, lse, lse_list) = data.get(s)
        sel = torch.arange(data.metas[s]["first"], len(tokens) - chain + 1)
        if len(sel) > most:
            sel = sel[torch.randperm(len(sel), generator=g)[:most]].sort().values
        m.fresh()
        loss, kept = 0, []
        for j, hidden in enumerate(m.chains(tokens, resid, sel, chain)):
            r = sel + j
            kl, k, _, _ = m.judged(hidden, ids[r], vals[r], lse[r], lse_list[r])
            loss = loss + kl.mean() / chain
            kept.append(float(k.mean()))
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.params.values(), 1.0)
        opt.step()
        sched.step()
        ran += torch.tensor([float(loss), kept[0], kept[-1], float(norm)])
        if step % 10 == 0:
            ran /= 10
            print(f"step {step}: KL {ran[0]:.4f}, draws kept {100 * ran[1]:.1f}% (step 1), {100 * ran[2]:.1f}% (step {chain}), gradient {ran[3]:.3f}, lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f} s)", flush=True)
            ran.zero_()
        if step % every == 0 or step == steps:
            m.fresh()
            r = judge(m, data, held)
            print(f"  held out after {step} steps: {said(r)}", flush=True)
            if r["drawn"][0] + r["both"] > best:
                best = r["drawn"][0] + r["both"]
                torch.save({name: (on_grid(p, m.typ[name]) if m.grid else p).detach().clone() for name, p in m.params.items()}, out)
                print(f"  kept in {out}", flush=True)


def write(head, trained, out):
    """The head's file with the trained tensors in place of its own, each in its own type."""
    tensors = header(head)[1]
    data = bytearray(open(head, "rb").read())
    for name, w in torch.load(trained).items():
        dims, typ, at, _ = tensors[name]
        size = row_bytes(typ, dims[0]) * math.prod(dims[1:])
        raw = stored(w.reshape(math.prod(dims[1:]), dims[0]), typ)
        assert len(raw) == size, f"{name}: {len(raw)} bytes for {size}"
        data[at : at + size] = raw
    open(out, "wb").write(data)
    print(f"{out}: {len(data):,} bytes, {len(torch.load(trained))} tensors written")


if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    {"prompts": prompts, "corpus": corpus, "seqs": seqs, "teacher": teacher, "eval": evaluate, "train": train, "write": write}[command](*rest)
