"""Mixing the two files of Qwen3.8-Flash-Next: a set of experts in 8 bits (the Q8_0 file), every other expert in 4 bits
(the IQ4_NL file). Which set the engine would choose, how far a mix's output is from the 8-bit file's (from runs the
engine saved), and what a mix would cost in speed, by a replay of recorded routing and a clock. No model.

    python lab/qmixed.py sets PICKS.bin PROMPT OUT SIZE,...       the sets of a text, as lists for KEYHOLE_MIX_KEEP
    python lab/qmixed.py share PICKS.bin PROMPT KEEP.bin ...       of a run's written tokens, the picks those sets hold
    python lab/qmixed.py compare REF.bin RUN.bin ...               saved runs (`run --save`) against a reference run
    python lab/qmixed.py D replay [NAME,...]                       the splits of memory: picks in 8 bits, reads, tok/s
    python lab/qmixed.py D check CODE-4.bin CODE-8.bin PROSE-4.bin PROSE-8.bin   the clock against the measured runs
    python lab/qmixed.py D hot                                     the hot set itself in 8 bits, following the text

The set (`chosen`) is chosen as the engine keeps RAM (tiers.rs's Worth, lab/qkeep.py): over the launchers' warm-up and
the prompt, a use counts 1 and fades to half in 400 tokens, and an expert is worth (1 + count)^2 / (1 + tokens since
its last use); the most worthy are the 8-bit ones. It sees what the engine has read when it starts to write, never the
tokens it writes.

The replay (`replay`) is lab/qahead.py's holdings (the store's way, as the engine has it) with the set pinned: the
8-bit set is held throughout, its first SIZE_V in VRAM and the rest in RAM, and takes its bytes out of what the tiers
have for 4-bit experts, which they keep by today's rules: the hot set planned from the warm-up, the prompt's batch
trading each layer's most picked into VRAM, two moves a token, RAM kept by worth. A pick that no tier holds is read
from the 4-bit file. The pure files are the same replay with no set, at their own sizes.

The clock (`Clock`): a token is the GPU's fixed part, a VRAM expert's time on the GPU and a CPU expert's on the CPU
(by packing: results/archive/placement-history.md, "What memory holds"), and for each layer that misses n experts a wait of
FIXED + n * (an expert's MB) * PER_MB. `qahead` is lab/qahead.py's drive (0.23 ms and 0.47 ms a 4-bit expert);
`fitted` takes FIXED and PER_MB and the GPU's fixed part from the two files' measured code replies.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import qahead  # noqa: E402
import qkeep  # noqa: E402

E, HALF, LEAD = 512, qkeep.HALF, qkeep.LEAD
MB4, MB8 = 2.7648, 5.2224  # an expert in VRAM and read from the drive: IQ4_NL, Q8_0
SLOT4, SLOT8 = 2_777_088, 5_234_688  # a RAM slot (store.rs: each matrix in whole pages)
VRAM_BYTES = 1715 * 5_222_400  # the 8-bit file's code reply (results/files.md): the room for experts beside the 8-bit fixed tensors
RAM_BYTES = 24 * 10**9
PROMPTS = dict(python=1000, prose=1000, chat=1000, reply=1354)
# The measured code reply (250 tokens written, results/files.md): tok/s; ms a token of the GPU, the SSD, the CPU's experts.
MEASURED = {("code", 4): (21.59, 12.9, 24.5, 8.3), ("code", 8): (11.26, 12.6, 55.1, 20.2),
            ("prose", 4): (19.00, 11.3, 26.5, 14.1), ("prose", 8): (9.36, 11.4, 64.2, 30.5)}
GPU_US = {4: 5.4, 8: 11.85}  # a VRAM expert on the GPU, us (5.2 to 5.6; 11.4 to 12.3)
CPU_US = {4: 43.85, 8: 87.1}  # a RAM expert on the CPU, us (43.5 to 44.2; 86.4 to 87.8)


def worth_order(ids, half=400):
    """Experts by worth after the tokens `ids` [T][L][10], the most worthy first (ties: the lower id)."""
    n = ids.shape[1] * E
    count, last, fade = np.zeros(n), np.full(n, -10**9, np.int64), 0.5 ** (1 / half)
    for t in range(len(ids)):
        count *= fade
        u = np.unique(ids[t])
        count[u] += 1
        last[u] = t
    worth = (1 + count) ** 2 / (1 + len(ids) - 1 - last)
    return np.lexsort((np.arange(n), -worth))


def chosen(picks, prompt, size, warm=None):
    """The 8-bit set of `size` experts the engine would choose before writing: by worth over the warm-up and the prompt."""
    warm = qahead.warmup() if warm is None else warm
    return worth_order(np.concatenate([warm, picks[:prompt]]))[:size]


def share(picks, prompt, keep):
    """Of the written tokens' picks, the share whose expert is in `keep`; and by each pick's place among the ten."""
    held = np.zeros(picks.shape[1] * E, bool)
    held[keep] = True
    w = held[picks[prompt:]]
    return w.mean(), (w * qkeep.BY_RANK).sum() / (len(w.reshape(-1, 10)) * qkeep.BY_RANK.sum())


def replay(picks, warm, prompt, v8=(), r8=(), vram=3239, ram=8642, half=400, moves=2, stop=None):
    """Per written token: picks served by the 8-bit set in VRAM, in RAM; by the 4-bit hot set, by RAM's 4-bit experts;
    misses (reads from the drive); and each layer's misses [tokens][layers]."""
    T, L = picks.shape[:2]
    T = T if stop is None else min(T, prompt + stop)
    n = L * E
    pinned, in_v = np.zeros(n, bool), np.zeros(n, bool)
    pinned[np.asarray(v8, np.int64)] = True
    pinned[np.asarray(r8, np.int64)] = True
    in_v[np.asarray(v8, np.int64)] = True
    counts = np.bincount(warm.ravel(), minlength=n).astype(float)
    counts[pinned] = -1.0
    hot = np.zeros(n, bool)
    hot[np.argsort(-counts, kind="stable")[:vram]] = True
    last = np.zeros(n, np.int64)
    np.maximum.at(last, warm.ravel(), np.arange(1, warm.size + 1))
    recent = np.flatnonzero(~hot & (last > 0) & ~pinned)
    recent = recent[np.argsort(last[recent])]
    store = qkeep.Store(n, ram)
    for part in (np.flatnonzero(hot), recent[max(0, len(recent) - ram):]):
        for s in range(0, len(part), 16):
            store.ask(part[s:s + 16])
    store.keep_by_worth(half)
    lately, rows = np.zeros(n), np.arange(L)
    out, per_layer = np.zeros((T - prompt, 5)), np.zeros((T - prompt, L))
    for t in range(T):
        if t == prompt:  # the prompt's batch trades each layer's most picked into VRAM (tiers.rs's bulk)
            lately = np.bincount(picks[:t].ravel(), minlength=n).astype(float)
            for l in range(L):
                layer = np.arange(l * E, (l + 1) * E)
                ups, downs = layer[~hot[layer] & (lately[layer] > 0) & ~pinned[layer]], layer[hot[layer]]
                ups, downs = ups[np.argsort(-lately[ups], kind="stable")], downs[np.argsort(lately[downs], kind="stable")]
                k = min(len(ups), len(downs))
                k = int((lately[ups[:k]] - lately[downs[:k]] > LEAD).sum())
                hot[downs[:k]], hot[ups[:k]] = False, True
                for x in ups[:k][store.slot_of[ups[:k]] >= 0].tolist():
                    store.give(x)
        written = t >= prompt
        for l in range(L):
            r = picks[t, l]
            r4 = r[~pinned[r]]
            need = r4[~hot[r4]]
            k = store.ask(need)
            if written:
                v = int(in_v[r].sum())
                out[t - prompt] += (v, len(r) - len(r4) - v, len(r4) - len(need), len(need) - k, k)
                per_layer[t - prompt, l] = k
        left = []
        if written:  # the token's moves; the experts they take out of VRAM are read back into RAM
            if t % HALF == 0:
                lately *= 0.5
            lately[picks[t].ravel()] += 1
            up, down = np.where(store.slot_of >= 0, lately, -1.0).reshape(L, E), np.where(hot, lately, np.inf).reshape(L, E)
            iu, idn = up.argmax(1), down.argmin(1)
            lead = up[rows, iu] - down[rows, idn]
            for l in np.argsort(-lead, kind="stable")[:moves]:
                if lead[l] > LEAD:
                    hot[l * E + idn[l]], hot[l * E + iu[l]] = False, True
                    store.give(l * E + iu[l])
                    left.append(l * E + idn[l])
        for x in left:
            store.fill(x, True)
        store.token()
    return out, per_layer


class Clock:
    """ms a written token: the GPU's fixed part and its experts, the CPU's experts, and the waits for the drive."""

    def __init__(self, fixed=0.23, per_mb=0.47 / MB4, gpu0=11.5):
        self.fixed, self.per_mb, self.gpu0 = fixed, per_mb, gpu0

    def parts(self, out, per_layer, bits_v=(8, 4), bits_c=(8, 4), read_mb=MB4):
        """`out` as `replay` gives it; the packing of the VRAM picks (the set's, the hot set's) and of the CPU's
        (the set's in RAM, the 4-bit ones and the misses). Returns the GPU's, the SSD's and the CPU's ms a token."""
        v8, r8, v4, m4, s = out.mean(0)
        gpu = self.gpu0 + (v8 * GPU_US[bits_v[0]] + v4 * GPU_US[bits_v[1]]) / 1e3
        cpu = (r8 * CPU_US[bits_c[0]] + (m4 + s) * CPU_US[bits_c[1]]) / 1e3
        ssd = ((per_layer > 0) * self.fixed + per_layer * read_mb * self.per_mb).sum(1).mean()
        return gpu, ssd, cpu


def fitted(code4, code8):
    """The clock whose drive (FIXED, PER_MB) and GPU fixed part give the two files' measured code replies: `code4` and
    `code8` are the pure files' replays of it, (out, per_layer)."""
    (o4, p4), (o8, p8) = code4, code8
    rows = [[(p > 0).sum(1).mean(), (p * mb).sum(1).mean()] for p, mb in ((p4, MB4), (p8, MB8))]
    fixed, per_mb = np.linalg.solve(np.array(rows), [MEASURED["code", 4][2], MEASURED["code", 8][2]])
    v4, v8 = o4.mean(0)[2], o8.mean(0)[2]
    gpu0 = np.mean([MEASURED["code", 4][1] - v4 * GPU_US[4] / 1e3, MEASURED["code", 8][1] - v8 * GPU_US[8] / 1e3])
    return Clock(fixed, per_mb, gpu0)


PURE = {4: (3310, 8642), 8: (1715, 4584)}  # the pure files' VRAM and RAM, experts (the code reply's loads)
SPLITS = [(v, r) for v in (0, 860, 1715) for r in (0, 1146, 2292, 3438)]  # 8-bit experts in VRAM, in RAM


def pure(picks, warm, prompt, bits, stop=None):
    """A pure file's replay: every expert in one packing, VRAM and RAM at that file's sizes."""
    return replay(picks, warm, prompt, vram=PURE[bits][0], ram=PURE[bits][1], stop=stop)


def pure_parts(clock, run, bits):
    o, p = run
    return clock.parts(o, p, (bits, bits), (bits, bits), MB4 if bits == 4 else MB8)


def row(label, clock_q, clock_f, run, parts_q, parts_f):
    o, p = run
    m = o.mean(0)
    in8 = (m[0] + m[1]) / m.sum()
    ms_q, ms_f = sum(parts_q), sum(parts_f)
    print(f"  {label:28} 8-bit {in8:6.1%}  VRAM {(m[0] + m[2]) / m.sum():5.1%}  reads {m[4]:5.1f}  "
          f"qahead's clock {1e3 / ms_q:5.1f} tok/s  fitted {1e3 / ms_f:5.1f} tok/s (GPU {parts_f[0]:.1f}, SSD {parts_f[1]:.1f}, CPU {parts_f[2]:.1f} ms)")


def rooms(v8, r8):
    """4-bit experts the rest of VRAM and RAM hold beside v8 and r8 8-bit ones."""
    return int((VRAM_BYTES - v8 * 5_222_400) // 2_764_800), int((RAM_BYTES - r8 * SLOT8) // SLOT4)


def load_saved(path):
    b = np.fromfile(path, "<u4", count=3)
    p, w, v = (int(x) for x in b)
    words = np.memmap(path, "<u4", mode="r")
    return words[3:3 + p], words[3 + p:3 + p + w], np.memmap(path, "<f4", mode="r", offset=4 * (3 + p + w), shape=(w, v))


def compare(ref, run):
    """From the second written token on: positions with the same most likely token, KL(ref || run) and KL(run || ref)
    (mean, largest), and of the positions whose top token differs, those where ref's first leads its second by more
    than 0.3 nats."""
    pr, wr, a = load_saved(ref)
    pu, wu, b = load_saved(run)
    assert (pr == pu).all() and (wr == wu).all(), "the two runs read or wrote other tokens"
    same, kab, kba, far = 0, [], [], 0
    for t in range(1, len(wr)):
        la, lb = a[t].astype(np.float64), b[t].astype(np.float64)
        la, lb = la - la.max(), lb - lb.max()
        la, lb = la - np.log(np.exp(la).sum()), lb - np.log(np.exp(lb).sum())
        pa, pb = np.exp(la), np.exp(lb)
        kab.append(float((pa * (la - lb)).sum()))
        kba.append(float((pb * (lb - la)).sum()))
        ta, tb = int(la.argmax()), int(lb.argmax())
        if ta == tb:
            same += 1
        else:
            two = np.partition(la, -2)[-2:]
            far += bool(two[1] - two[0] > 0.3)
    n = len(wr) - 1
    return dict(n=n, same=same, kab=np.mean(kab), kab_max=np.max(kab), kba=np.mean(kba), kba_max=np.max(kba), far=far)


def main():
    a = sys.argv[1:]
    if not a:
        return
    if a[0] == "sets":
        picks, prompt, out = qkeep.load(a[1]), int(a[2]), a[3]
        order = chosen(picks, prompt, max(int(s) for s in a[4].split(",")))
        for s in a[4].split(","):
            keep = np.sort(order[:int(s)]).astype("<u4")
            keep.tofile(f"{out}-{s}.bin")
            print(f"{out}-{s}.bin: {len(keep)} experts")
    elif a[0] == "share":
        picks, prompt = qkeep.load(a[1]), int(a[2])
        for k in a[3:]:
            c, w = share(picks, prompt, np.fromfile(k, "<u4"))
            print(f"{k}: {c:.1%} of the written picks, {w:.1%} by their places' weight")
    elif a[0] == "compare":
        for run in a[2:]:
            r = compare(a[1], run)
            print(f"{Path(run).name}: the same top token at {r['same']} of {r['n']} ({r['same'] / r['n']:.1%}); KL(ref||run) {r['kab']:.3e} (largest {r['kab_max']:.2f}),"
                  f" KL(run||ref) {r['kba']:.3e} ({r['kba_max']:.2f}); of the {r['n'] - r['same']} that differ, {r['far']} where ref leads by over 0.3 nats")
    elif a[1] == "check":  # D check CODE4-PICKS CODE8-PICKS PROSE4-PICKS PROSE8-PICKS: the kept replies' routing (--learn)
        warm = qahead.warmup()
        runs = {(text, bits): pure(qkeep.load(path), warm, 1354 if text == "code" else 46, bits)
                for (text, bits), path in zip([("code", 4), ("code", 8), ("prose", 4), ("prose", 8)], a[2:6])}
        clocks = dict(qahead=Clock(), fitted=fitted(runs["code", 4], runs["code", 8]))
        f = clocks["fitted"]
        print(f"fitted: a layer that waits, {f.fixed:.3f} ms + {f.per_mb * MB4:.3f} ms a 4-bit expert ({f.per_mb * MB8:.3f} an 8-bit one); the GPU's fixed part {f.gpu0:.2f} ms")
        for (text, bits), run in runs.items():
            m = run[0].mean(0)
            print(f"{text}, {bits} bits: reads {m[4]:.1f} a token, VRAM {(m[0] + m[2]) / m.sum():.1%} of the picks; measured {MEASURED[text, bits][0]:.2f} tok/s"
                  f" (GPU {MEASURED[text, bits][1]}, SSD {MEASURED[text, bits][2]}, CPU {MEASURED[text, bits][3]} ms)")
            for name, clock in clocks.items():
                g, s, c = pure_parts(clock, run, bits)
                print(f"    {name:7} clock: {1e3 / (g + s + c):5.2f} tok/s (GPU {g:.1f}, SSD {s:.1f}, CPU {c:.1f} ms)")
    elif a[1] == "replay":  # D replay NAME,... [STOP] [CODE4-PICKS CODE8-PICKS]: the splits on the recorded texts
        d, warm = Path(a[0]), qahead.warmup()
        stop = int(a[3]) if len(a) > 3 else None
        code = qkeep.load(d / "routing/reply-picks.bin")
        fit = fitted(pure(code, warm, 1354, 4, 250), pure(code, warm, 1354, 8, 250))
        clock_q = Clock()
        for name in a[2].split(","):
            picks, prompt = qkeep.load(d / f"routing/{name}-picks.bin"), PROMPTS[name]
            print(f"{name}: prompt {prompt}, written {min(len(picks) - prompt, stop or 10**9)}")
            for bits in (4, 8):
                run = pure(picks, warm, prompt, bits, stop)
                row(f"the {bits}-bit file", clock_q, fit, run, pure_parts(clock_q, run, bits), pure_parts(fit, run, bits))
            order = chosen(picks, prompt, max(v + r for v, r in SPLITS))
            for v8, r8 in SPLITS:
                vram, ram = rooms(v8, r8)
                run = replay(picks, warm, prompt, order[:v8], order[v8:v8 + r8], vram, ram, stop=stop)
                row(f"8-bit {v8} VRAM, {r8} RAM", clock_q, fit, run, clock_q.parts(*run), fit.parts(*run))
            sys.stdout.flush()
    elif a[1] == "hot":  # D hot: the hot set itself in 8 bits (VRAM's room for them, kept by its own rules), RAM and the misses in 4
        d, warm = Path(a[0]), qahead.warmup()
        code = qkeep.load(d / "routing/reply-picks.bin")
        fit = fitted(pure(code, warm, 1354, 4, 250), pure(code, warm, 1354, 8, 250))
        for name, stop in (("reply", 250), ("python", 1000), ("prose", 1000), ("chat", 1000), ("reply", 1000)):
            o, p = replay(qkeep.load(d / f"routing/{name}-picks.bin"), warm, PROMPTS[name], vram=PURE[8][0], ram=PURE[4][1], stop=stop)
            g, s, c = fit.parts(o, p, (8, 8), (4, 4), MB4)
            m = o.mean(0)
            print(f"{name} {stop}: the hot set in 8 bits holds {m[2] / m.sum():.1%} of the picks; reads {m[4]:.1f} a token;"
                  f" fitted {1e3 / (g + s + c):.1f} tok/s (GPU {g:.1f}, SSD {s:.1f}, CPU {c:.1f} ms)", flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
