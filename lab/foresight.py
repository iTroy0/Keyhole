"""Could a small network name a written token's misses before the token is run? Offline, on traces the engine
records (`engine run MODEL WARM PROMPT --tokens N --foresight OUT.bin`, engine/src/qwen4/foresight.rs).

A miss is a pick whose expert VRAM did not hold as the pass began: the CPU computes it from RAM (or reads it from the
drive). Knowing them early is what docs/negative-results.md says is missing ("the budget is there, the foresight is
not"; the processor's cache as a tier "would come back with a guess that names 70%", where the next layer's router run
one layer early names 48 to 51% of the CPU's picks with four a layer). This script asks it of two horizons:

- token: from the token's h' at layer l (the experts' input, which the router reads), the next token's misses at
  layer l: an expert to move into VRAM, or read into the CPU's cache, a whole token ahead.
- layer: from h' at layer l, the same token's misses at layer l + 1: one layer ahead, the horizon of the cache tier.

For each it trains, a layer at a time, a linear probe (logistic, one output an expert) and a two-layer MLP (ReLU, H
hidden) on the first part of the positions, and scores the rest (held out, later in the text): of the experts VRAM
does not hold, the k it ranks highest; recall is the share of the misses among them, against the 70% bar. Beside them,
rules with no training: the experts picked now (for `layer`, the layer's own picks now), and those picked most in the
last 64 tokens. The features are h' made unit RMS (the router's norm is a scale a probe takes in), and the picks now
as 0/1 (--no-picks: h' alone). numpy only; no GPU.

    python -I lab/foresight.py self-check [ENGINE_TEST.bin]       # synthetic data end to end, and the engine's test file
    python -I lab/foresight.py synth OUT.bin [--tokens N] [--layers L] [--experts E] [--d D]
    python -I lab/foresight.py info TRACE.bin
    python -I lab/foresight.py eval TRACE.bin[,TRACE2.bin...] [--ahead token|layer|both] [--k 2,4,8,16] [--hold 0.25]
                                     [--layers 0-39] [--hidden 128] [--epochs 6] [--lr 0.003] [--no-picks] [--dry-run]

ENGINE_TEST.bin: what `KEYHOLE_FORESIGHT_TEST=FILE cargo test --release --lib -- foresight` leaves (CPU only).
--dry-run: the eval on the first layers and a few hundred positions, one epoch: that the file reads and every step
runs, not a result. Record traces without the head (no --head, or --draft 0): with drafts, the next token is often run
in the same pass, which a move made between passes could not serve.

The cost a written token would pay, reported per probe: its weights (f16) and multiply-adds for every layer, and the
time to read those weights at this PC's rates (VRAM 640 GB/s on an RX 9070 XT; RAM about 44 GB/s, results/rx9070xt.md):
a probe that runs on the GPU between two layers must stay far under the layer's own 0.1 ms.
"""
import os
import sys
import tempfile
import time

import numpy as np

MAGIC, VERSION = b"KHFS", 1
TARGET = 0.70  # the share of misses named that the processor's cache as a tier needs (docs/negative-results.md)
WINDOW = 64  # tokens the "most picked lately" rule counts
VRAM_GBS, RAM_GBS = 640.0, 44.0  # this PC's rates for reading a probe's weights


def flag(args, name, default, cast=float):
    return cast(args[args.index(name) + 1]) if name in args else default


# ---- the trace


class Trace:
    """A --foresight file, memory-mapped: pos, token, passes [N]; held [N, layers, experts] (bool, VRAM held it as the
    pass began); picks [N, layers, used]; h [N, layers, d] (float32)."""

    def __init__(self, path):
        head = np.fromfile(path, np.uint32, 7)
        assert head.size == 7 and head[:1].tobytes() == MAGIC, f"{path} is not a --foresight trace"
        assert head[1] == VERSION, f"{path}: version {head[1]}, this script reads {VERSION}"
        self.layers, self.used, self.experts, self.d, self.prompt = (int(v) for v in head[2:])
        L, U, E, D = self.layers, self.used, self.experts, self.d
        record = np.dtype([("pos", "<u4"), ("token", "<u4"), ("pass", "<u4"), ("held", "u1", (L * E // 8,)),
                           ("picks", "<u2", (L, U)), ("h", "<f4", (L, D))])
        size = os.path.getsize(path) - 28
        assert size % record.itemsize == 0, f"{path}: {size} bytes of records are not whole records of {record.itemsize}"
        self.n = size // record.itemsize
        self.r = np.memmap(path, record, "r", offset=28, shape=(self.n,))
        self.path = path

    def held(self, rows):
        bits = np.unpackbits(self.r["held"][rows], axis=-1, bitorder="little")
        return bits.reshape(len(rows), self.layers, self.experts).astype(bool)

    def describe(self):
        pos = np.asarray(self.r["pos"])
        sample = np.linspace(0, self.n - 1, min(self.n, 512)).astype(int)
        held = self.held(sample)
        picks = np.asarray(self.r["picks"][sample]).astype(int)
        hit = np.take_along_axis(held, picks, axis=2)
        return (f"{self.path}: {self.n} positions ({pos.min() if self.n else 0} to {pos.max() if self.n else 0}), "
                f"{len(np.unique(self.r['pass']))} passes; {self.layers} layers, {self.used} of {self.experts} experts, d {self.d}; "
                f"prompt {self.prompt}; VRAM held {held.mean():.1%} of the experts and {hit.mean():.1%} of the picks "
                f"({(~hit).sum(axis=(1, 2)).mean():.1f} misses a token)")


def pairs(traces, ahead):
    """(trace, row a, row b, layer offset): the examples of a horizon. token: a position and the next in the same file;
    layer: a position with itself, layer l to l + 1."""
    out = []
    for i, t in enumerate(traces):
        pos = np.asarray(t.r["pos"]).astype(np.int64)
        if ahead == "token":
            a = np.nonzero(pos[1:] == pos[:-1] + 1)[0]
            out.append((i, a, a + 1, 0))
        else:
            a = np.arange(t.n)
            out.append((i, a, a, 1))
    return out


def unit(h):
    return h / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-6)


def layer_data(traces, examples, layer, with_picks):
    """Features x [n, d (+ E)], targets y [n, E] (0/1: picked), and `free` [n, E] (VRAM did not hold it as the target's
    pass began) of one layer of the examples (layer + offset is the target's layer)."""
    xs, ys, frees, nows = [], [], [], []
    for i, a, b, off in examples:
        t = traces[i]
        if layer + off >= t.layers or len(a) == 0:
            continue
        h = unit(np.asarray(t.r["h"][a, layer], dtype=np.float32))
        now = np.zeros((len(a), t.experts), np.float32)
        np.put_along_axis(now, np.asarray(t.r["picks"][a, layer]).astype(int), 1.0, axis=1)
        y = np.zeros((len(b), t.experts), np.float32)
        np.put_along_axis(y, np.asarray(t.r["picks"][b, layer + off]).astype(int), 1.0, axis=1)
        free = ~t.held(b)[:, layer + off]
        xs.append(np.concatenate([h, now], axis=1) if with_picks else h)
        ys.append(y)
        frees.append(free)
        # The rule "picked now": for `token` the layer's picks now; for `layer` the next layer's picks of the token
        # before, the nearest that is known one layer ahead.
        if off == 0:
            nows.append(now)
        else:
            prev = np.zeros_like(now)
            ok = np.nonzero(a > 0)[0]
            before = np.zeros((len(ok), t.experts), np.float32)
            np.put_along_axis(before, np.asarray(t.r["picks"][a[ok] - 1, layer + off]).astype(int), 1.0, axis=1)
            prev[ok] = before
            nows.append(prev)
    if not xs:
        return None
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(frees), np.concatenate(nows)


def recent_counts(y, window):
    """Of each example, how often each expert was the target in the `window` examples before it (the rule "picked
    most lately"; examples in order)."""
    c = np.cumsum(np.concatenate([np.zeros((1, y.shape[1]), np.float32), y]), axis=0)
    idx = np.arange(len(y))
    return c[idx] - c[np.maximum(idx - window, 0)]


# ---- the probes


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train(x, y, hidden, epochs, lr, rng, batch=256):
    """A probe on (x, y), multi-label logistic: hidden 0 a linear one, else x -> ReLU(H) -> E. Returns score(x)."""
    n, f = x.shape
    e = y.shape[1]
    if hidden:
        w1 = rng.standard_normal((f, hidden)).astype(np.float32) * np.float32(np.sqrt(2.0 / f))
        b1 = np.zeros(hidden, np.float32)
        w2 = rng.standard_normal((hidden, e)).astype(np.float32) * np.float32(np.sqrt(1.0 / hidden))
        b2 = np.full(e, np.log(y.mean() + 1e-6), np.float32)
        params = [w1, b1, w2, b2]
    else:
        w = np.zeros((f, e), np.float32)
        b = np.full(e, np.log(y.mean() + 1e-6), np.float32)
        params = [w, b]
    opt = Adam(params, lr)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            j = order[s:s + batch]
            xb, yb = x[j], y[j]
            if hidden:
                a = xb @ w1 + b1
                r = np.maximum(a, 0)
                g = (sigmoid(r @ w2 + b2) - yb) / len(j)
                gr = (g @ w2.T) * (a > 0)
                opt.step([xb.T @ gr, gr.sum(0), r.T @ g, g.sum(0)])
            else:
                g = (sigmoid(xb @ w + b) - yb) / len(j)
                opt.step([xb.T @ g, g.sum(0)])
    if hidden:
        return lambda q: np.maximum(q @ w1 + b1, 0) @ w2 + b2
    return lambda q: q @ w + b


def named(score, y, free, ks):
    """Of the misses (picked and free), the share among the k free experts ranked highest, for each k; and the misses."""
    miss = (y > 0) & free
    masked = np.where(free, score, -np.inf)
    order = np.argsort(-masked, axis=1)
    out = {}
    for k in ks:
        top = np.zeros_like(free)
        np.put_along_axis(top, order[:, :k], True, axis=1)
        top &= free
        out[k] = int((top & miss).sum())
    return out, int(miss.sum())


def cost(d, e, f, hidden, layers):
    params = (f * hidden + hidden * e) if hidden else f * e
    return params * layers, 2 * params * layers  # weights, bytes in f16 (= multiply-adds x 1)


# ---- the commands


def evaluate(paths, args):
    traces = [Trace(p) for p in paths.split(",")]
    t0 = traces[0]
    assert all((t.layers, t.used, t.experts, t.d) == (t0.layers, t0.used, t0.experts, t0.d) for t in traces), "traces of one model"
    dry = "--dry-run" in args
    ks = [int(k) for k in flag(args, "--k", "2,4,8,16", str).split(",")]
    hold = flag(args, "--hold", 0.25)
    hidden = flag(args, "--hidden", 128, int)
    epochs = flag(args, "--epochs", 1 if dry else 6, int)
    lr = flag(args, "--lr", 3e-3)
    with_picks = "--no-picks" not in args
    lo, hi = (int(v) for v in flag(args, "--layers", f"0-{t0.layers - 1}", str).split("-"))
    if dry:
        hi = min(hi, lo + 1)
    aheads = ["token", "layer"] if flag(args, "--ahead", "both", str) == "both" else [flag(args, "--ahead", "both", str)]
    rng = np.random.default_rng(flag(args, "--seed", 1, int))
    for t in traces:
        print(t.describe())
    for ahead in aheads:
        examples = pairs(traces, ahead)
        if dry:
            examples = [(i, a[:400], b[:400], off) for i, a, b, off in examples]
        rules = {"picked now": {}, f"picked most, last {WINDOW}": {}, "linear probe": {}, f"MLP, {hidden} hidden": {}}
        totals = {name: {k: 0 for k in ks} for name in rules}
        misses, examples_n, started, feat = 0, 0, time.time(), 0
        for layer in range(lo, hi + 1):
            data = layer_data(traces, examples, layer, with_picks)
            if data is None:
                continue
            x, y, free, now = data
            feat = x.shape[1]
            cut = int(len(x) * (1 - hold))
            if cut < 8 or len(x) - cut < 8:
                continue
            scores = {
                "picked now": now[cut:] + 1e-3 * recent_counts(y, WINDOW)[cut:],
                f"picked most, last {WINDOW}": recent_counts(y, WINDOW)[cut:],
                "linear probe": train(x[:cut], y[:cut], 0, epochs, lr, rng)(x[cut:]),
                f"MLP, {hidden} hidden": train(x[:cut], y[:cut], hidden, epochs, lr, rng)(x[cut:]),
            }
            for name, s in scores.items():
                got, m = named(s, y[cut:], free[cut:], ks)
                for k in ks:
                    totals[name][k] += got[k]
            misses += m
            examples_n += len(x) - cut
            print(f"  {ahead}, layer {layer}: {len(x) - cut} held out of {len(x)}, {m / max(len(x) - cut, 1):.2f} misses a position; "
                  f"linear k={ks[-1]} {totals['linear probe'][ks[-1]] / max(misses, 1):.1%} so far ({time.time() - started:.0f} s)", flush=True)
        if not misses:
            print(f"{ahead}: no misses held out (all picks in VRAM, or too few positions)")
            continue
        layers_n = hi - lo + 1
        print(f"\n### Ahead by a {ahead}: {examples_n} held-out positions x layers, {misses} misses "
              f"({misses / examples_n:.2f} a layer); layers {lo} to {hi}{' (dry run)' if dry else ''}\n")
        print("| rule | " + " | ".join(f"k = {k} a layer" for k in ks) + " | cost a token |")
        print("|---|" + "---|" * (len(ks) + 1))
        for name in rules:
            if "probe" in name or "MLP" in name:
                params, b = cost(t0.d, t0.experts, feat, hidden if "MLP" in name else 0, t0.layers)
                c = f"{b / 1e6:.0f} MB f16, {params / 1e6:.0f} M mult-adds; {b / VRAM_GBS / 1e3:.0f} us from VRAM, {b / RAM_GBS / 1e3:.0f} from RAM"
            else:
                c = "a count a layer"
            cells = " | ".join(f"{totals[name][k] / misses:.1%}{' (meets 70%)' if totals[name][k] / misses >= TARGET else ''}" for k in ks)
            print(f"| {name} | {cells} | {c} |")
        print(f"\nRecall of the misses among the k experts VRAM did not hold that each rule ranks highest; the bar is {TARGET:.0%}. "
              f"Experts named a token: k x {layers_n} layers.")


def synth(path, n=600, layers=4, used=4, experts=32, d=64, seed=3):
    """A trace whose next picks a probe can learn: each layer's picks follow a slow random walk of h, and VRAM holds a
    fixed half of the experts."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((layers, d, experts)).astype(np.float32)
    drift = rng.standard_normal((layers, d)).astype(np.float32)
    h = np.zeros((n, layers, d), np.float32)
    state = rng.standard_normal((layers, d)).astype(np.float32)
    for t in range(n):
        state = 0.9 * state + 0.45 * rng.standard_normal((layers, d)).astype(np.float32) + 0.05 * drift
        h[t] = state
    picks = np.zeros((n, layers, used), np.uint16)
    for t in range(n):
        for l in range(layers):
            # The next token's picks are this token's h through w: learnable one token ahead.
            src = h[t - 1, l] if t > 0 else h[t, l]
            picks[t, l] = np.argsort(-(src @ w[l]))[:used]
    held = np.zeros((layers, experts), bool)
    held[:, ::2] = True
    held_bytes = np.packbits(held.reshape(-1), bitorder="little")
    with open(path, "wb") as f:
        f.write(MAGIC)
        np.array([VERSION, layers, used, experts, d, 7], np.uint32).tofile(f)
        for t in range(n):
            np.array([7 + t, 100 + t, t], np.uint32).tofile(f)
            held_bytes.tofile(f)
            picks[t].astype("<u2").tofile(f)
            h[t].astype("<f4").tofile(f)
    return path


def self_check(args):
    path = synth(os.path.join(tempfile.gettempdir(), "foresight-synth.bin"))
    t = Trace(path)
    assert (t.n, t.layers, t.used, t.experts, t.d, t.prompt) == (600, 4, 4, 32, 64, 7)
    assert t.held([0])[0, :, 0].all() and not t.held([0])[0, :, 1].any()
    x, y, free, now = layer_data([t], pairs([t], "token"), 0, True)
    assert x.shape == (599, 64 + 32) and y.sum(1).max() == 4 and free.sum(1).max() == 16
    cut = 450
    f = train(x[:cut], y[:cut], 0, 8, 3e-3, np.random.default_rng(1))
    got, m = named(f(x[cut:]), y[cut:], free[cut:], [4])
    chance = 4 / 16
    print(f"self-check, synthetic: the linear probe names {got[4] / m:.1%} of {m} misses at k = 4 (chance {chance:.0%})")
    assert got[4] / m > 2 * chance, "a probe learns what the synthetic trace plants"
    counts = recent_counts(np.eye(3, dtype=np.float32)[[0, 0, 1, 2]], 2)
    assert counts.tolist() == [[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0]]
    if len(args) > 1:
        # The engine's test file (foresight.rs `two_passes_are_written_as_the_lab_reads_them`).
        e = Trace(args[1])
        assert (e.n, e.layers, e.used, e.experts, e.d, e.prompt) == (3, 3, 2, 16, 4, 5), e.describe()
        r = e.r[2]
        assert (int(r["pos"]), int(r["token"]), int(r["pass"])) == (7, 1007, 1)
        assert int(r["picks"][0, 1]) == 8 and abs(float(r["h"][0, 1]) - 7.1) < 1e-6
        held = e.held([2])[0]
        assert held[0, 0] and not held[0, 1] and held[0, 2] and held[1, :8].all() and held[2, 15] and held.sum() == 11
        print(f"self-check, the engine's file {args[1]}: 3 records as foresight.rs wrote them")
    evaluate(path, ["--layers", "0-1", "--epochs", "2", "--k", "2,4", "--hidden", "16"])
    print("self-check: ok")


def main(args):
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return
    if args[0] == "self-check":
        self_check(args)
    elif args[0] == "synth":
        synth(args[1], flag(args, "--tokens", 600, int), flag(args, "--layers", 4, int), 4, flag(args, "--experts", 32, int), flag(args, "--d", 64, int))
        print(Trace(args[1]).describe())
    elif args[0] == "info":
        for p in args[1].split(","):
            print(Trace(p).describe())
    elif args[0] == "eval":
        evaluate(args[1], args[2:])
    else:
        sys.exit(f"unknown command {args[0]}: self-check, synth, info or eval")


if __name__ == "__main__":
    main(sys.argv[1:])
