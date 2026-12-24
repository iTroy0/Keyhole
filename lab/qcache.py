"""The processor's cache as a tier (results/writing.md, the second pass's notes on the CPU's experts): how well
a guess made before a layer's picks names the experts the CPU then computes from RAM, when B of them a layer can be
read into the cache beforehand. Counts only, no clock, one thread.

    python -I lab/qcache.py C

C is results/cache of the main checkout:
- qwen-kernels/c6-picks.txt: the engine's picks of a scripted session of eight requests, never waiting (the second
  pass's run), each written token's layers split by where they were computed: V by the GPU from VRAM, C by the CPU.
  On it the guesses from the tokens before.
- model-check-qwen.bin and qwen-engine/model-check-qa-k8.bin (the lab's h' and picks at every layer of 46 and 49
  tokens of prompt), qwen-cache/routers.npy (the 48 routers, `run.sh a1`), qwen-engine/warm-wiki-1200.bin (VRAM as a
  load sets it: the warm-up's most used). On them the next layer's router on this layer's h', against the same
  guesses from the tokens before.

A guess for layer l of token t may use the picks of the tokens before and of layers 0 to l-1 of token t: it is made
when the CPU's part of layer l-1 ends, and the bytes are read while the GPU computes layer l up to its picks. Only
experts last seen on the CPU's side are named (VRAM's need no read). Found: the share of the CPU's picks named.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # python -I leaves the script's directory out
import qroute
import qtiers

L, E = 48, 512
BUDGETS = (1, 2, 3, 4, 5, 6)
HALF = 16  # tokens for a count's use to fade to half (`count`)


def session(path):
    """[token] -> [layer] -> (V, C) as lists, the written tokens in order; and where a prompt came between two."""
    tokens, after_prompt, prompt = {}, set(), False
    for line in open(path):
        f = line.split()
        if f[0] == "PROMPT":
            prompt = True
            continue
        t, l = int(f[0]), int(f[1])
        v = [int(e) for e in f[4].split(",")] if f[3] == "V" and f[4] != "C" else []
        c = [int(e) for e in f[-1].split(",")] if f[-1] != "C" else []
        if t not in tokens:
            tokens[t] = [None] * L
            if prompt:
                after_prompt.add(len(tokens) - 1)
            prompt = False
        tokens[t][l] = (v, c)
    rows = [tokens[t] for t in sorted(tokens)]
    assert all(all(x is not None for x in r) for r in rows)
    return rows, after_prompt


class Guesses:
    """The guesses from the tokens before, kept up to date token by token. `cpu[l]`: whether an expert was last seen
    on the CPU's side; `last[l]`: the token it was last picked there; `count[l]`: its uses there, fading to half in
    HALF tokens; `co[l-1][a, b]`: how often a picked in layer l-1 went with b computed by the CPU in layer l."""

    def __init__(self):
        self.cpu = np.zeros((L, E), bool)
        self.last = np.full((L, E), -1e9)
        self.count = np.zeros((L, E))
        self.co = np.zeros((L, E, E), np.float32)
        self.seen = np.zeros((L, E))
        self.t = 0

    def ranked(self, how, l, before):
        """Experts of layer l in the guess's order, best first, among those last seen on the CPU's side. `before`:
        token t's picks in layer l-1 (all ten, wherever computed)."""
        if how == "prev":
            score = np.where(self.last[l] == self.t - 1, 1.0, -np.inf)
        elif how == "recent":
            score = self.last[l].copy()
        elif how == "count":
            score = self.count[l].copy()
        elif how == "coact":
            score = np.full(E, -np.inf) if l == 0 or not len(before) else (self.co[l - 1][before] / np.maximum(self.seen[l - 1][before], 1)[:, None]).sum(0)
            score = score + 1e-9 * self.last[l]  # ties by recency
        else:
            raise ValueError(how)
        score = np.where(self.cpu[l], score, -np.inf)
        order = np.argsort(-score, kind="stable")
        return order[np.isfinite(score[order]) & (score[order] > -1e8)]

    def wrote(self, row):
        fade = 0.5 ** (1 / HALF)
        self.count *= fade
        for l, (v, c) in enumerate(row):
            self.cpu[l, v] = False
            self.cpu[l, c] = True
            self.last[l, c] = self.t
            self.count[l, c] += 1
            if l:
                pv, pc = row[l - 1]
                a = np.array(pv + pc, int)
                self.seen[l - 1, a] += 1
                if c:
                    self.co[l - 1][np.ix_(a, np.array(c, int))] += 1
        self.t += 1


def replay(rows, after_prompt, ways, skip=20):
    """Per way and budget: the CPU's picks named, of all; per token, the CPU's picks and those named."""
    g, found, total = Guesses(), {w: np.zeros(len(BUDGETS)) for w in ways}, 0
    for t, row in enumerate(rows):
        if t >= skip:
            for l, (v, c) in enumerate(row):
                before = (row[l - 1][0] + row[l - 1][1]) if l else []
                total += len(c)
                for w in ways:
                    if w == "best two":
                        a, b = g.ranked("coact", l, before), g.ranked("recent", l, before)
                        order = list(dict.fromkeys([x for pair in zip(a, b) for x in pair] + list(a) + list(b)))
                    else:
                        order = list(g.ranked(w, l, before))
                    for i, B in enumerate(BUDGETS):
                        found[w][i] += len(set(order[:B]) & set(c))
        g.wrote(row)
    return found, total, len(rows) - skip


def part_session(c):
    rows, after = session(c / "qwen-kernels" / "c6-picks.txt")
    cpu = np.mean([sum(len(x[1]) for x in r) for r in rows])
    print(f"1. the engine's session (c6-picks.txt): {len(rows)} written tokens, {len(after)} after a prompt; the CPU computed {cpu:.1f} picks a token ({cpu / L:.2f} a layer), VRAM served {np.mean([sum(len(x[0]) for x in r) for r in rows]) / 4.8:.1f}%")
    ways = {"prev": "the token before's CPU picks in the layer", "recent": "the layer's last computed by the CPU, latest first",
            "count": f"the layer's most computed by the CPU, uses fading to half in {HALF} tokens", "coact": "with this token's picks in the layer before (a table counted as the session passes)",
            "best two": "coact and recent in turn"}
    found, total, n = replay(rows, after, list(ways))
    print(f"   share of the CPU's picks named, with B experts read ahead a layer (B = {', '.join(map(str, BUDGETS))}), over the last {n} tokens:")
    for w, label in ways.items():
        print(f"   {label:<72} " + "  ".join(f"{100 * x / total:5.1f}%" for x in found[w]))
    return found, total, n


def check(path):
    h, picks = qroute.check(path)
    return h.astype(np.float32), picks


def hindsight(picks, share):
    """VRAM as the text's own most picked experts, as many as serve `share` of its picks: the code reply's VRAM after
    its prompt's trades and its moves, at its best."""
    counts = np.bincount((picks + np.arange(L)[None, :, None] * E).ravel(), minlength=L * E)
    order = np.argsort(-counts, kind="stable")
    n = int(np.searchsorted(np.cumsum(counts[order]), share * counts.sum())) + 1
    vram = np.zeros(L * E, bool)
    vram[order[:n]] = True
    return vram.reshape(L, E), n


def part_router(c):
    w = np.load(c / "qwen-cache" / "routers.npy", mmap_mode="r")
    warm = qtiers.trace(c / "qwen-engine" / "warm-wiki-1200.bin")
    for vram_n in (3013, 3646, 0.715, 0.782):
        if vram_n > 1:
            qtiers.VRAM = vram_n
            vram = np.zeros(L * E, bool)
            vram[list(qtiers.start(warm)[0])] = True
            vram = vram.reshape(L, E)
            how = f"VRAM as a load of {vram_n} experts sets it (the warm-up's most used)"
        else:
            how = f"VRAM as the text's own most picked, as many as serve {100 * vram_n:.1f}% of its picks (the code reply's share)"
        print(f"2. the next layer's router on this layer's h', {how}; share of the CPU's picks named, B = {', '.join(map(str, BUDGETS))}:")
        names = ("model-check-qwen.bin", "qwen-engine/model-check-qa-k8.bin")
        files = [check(c / name) for name in names]
        for f, name in enumerate(names):
            h, picks = files[f]
            step = (files[1 - f][0][:, 1:] - files[1 - f][0][:, :-1]).mean(0)  # [layer-1][d]: the mean step from h'(l-1) to h'(l), on the other file
            if vram_n < 1:
                vram, held = hindsight(picks, vram_n)
                print(f"   ({held} experts)")
            T = h.shape[0]
            ways = {"router": "the next layer's router, its best outside VRAM", "shift": "the same on h' plus the mean step to the next (the other file's)",
                    "boost": "the router, the token before's CPU picks raised by a std of the logits", "prev": "the token before's CPU picks in the layer"}
            found = {k: np.zeros(len(BUDGETS)) for k in ways}
            total, all_ten = 0, []
            for l in range(1, L):
                wl = np.asarray(w[l])
                logits = h[:, l - 1] @ wl.T  # [token][512]
                shifted = (h[:, l - 1] + step[l - 1]) @ wl.T
                order, order_s = np.argsort(-logits, -1, kind="stable"), np.argsort(-shifted, -1, kind="stable")
                all_ten += [len(set(order[t, :10]) & set(picks[t, l])) / 10 for t in range(T)]
                for t in range(1, T):
                    cpu_picks = set(int(e) for e in picks[t, l] if not vram[l, e])
                    total += len(cpu_picks)
                    p = [int(e) for e in picks[t - 1, l] if not vram[l, e]]
                    raised = logits[t].copy()
                    raised[p] += logits[t].std()
                    lists = {"router": order[t], "shift": order_s[t], "boost": np.argsort(-raised, kind="stable"), "prev": p}
                    for k, o in lists.items():
                        o = [int(e) for e in o if not vram[l, e]]
                        for i, B in enumerate(BUDGETS):
                            found[k][i] += len(set(o[:B]) & cpu_picks)
            print(f"   {name} ({T} tokens; the router's ten find {100 * np.mean(all_ten):.1f}% of the ten; the CPU's picks {total / (T - 1) / (L - 1):.2f} a layer):")
            for k, label in ways.items():
                print(f"     {label:<72} " + "  ".join(f"{100 * x / total:5.1f}%" for x in found[k]))


def selfcheck():
    g = Guesses()
    rows = [[([1], [2, 3])] * L, [([2], [4])] * L]
    for r in rows:
        g.wrote(r)
    assert list(g.ranked("recent", 5, [])) == [4, 3], g.ranked("recent", 5, [])  # 2 moved to VRAM: not named
    assert list(g.ranked("prev", 5, [])) == [4]
    co = g.ranked("coact", 5, [2])  # 2 went with 4 once (token 2), 4 is on the CPU's side
    assert co[0] == 4, co


if __name__ == "__main__":
    selfcheck()
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    c = Path(sys.argv[1])
    part_session(c)
    part_router(c)
