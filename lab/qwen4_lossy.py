"""What storing Qwen3.8-Flash-Next's weights in fewer bits costs its output, class by class (results/quality.md).

A variant is the lab's reference (lab/qwen4.py) with some classes of tensors read in another form. It
runs on the tokens of the exact pass (teacher-forced) and is compared with that pass: KL of the
next-token distribution, the share of positions with the same most likely token, the share of expert
picks that change and the routing weight those picks carried. All variants of a call go through a layer
together, so that they share the experts they pick (most of a pass's time); `exact` is always one of them.

    python -I lab/qwen4_lossy.py selfcheck                               # no model
    python -I lab/qwen4_lossy.py sizes                                   # no model: bytes a token by class and form
    python -I lab/qwen4_lossy.py prep MODEL SECONDS [CLASS ...]          # IQ4_NL copies of the fixed tensors; resumes
    python -I lab/qwen4_lossy.py routers MODEL                           # the routers' f32 weights in shorter forms
    python -I lab/qwen4_lossy.py table MODEL                             # the experts' 8 levels, for the engine's --small-ram
    python -I lab/qwen4_lossy.py run MODEL TOKENS.json OUT SECONDS [--tokens N] [--top-k N] [--out FORM,...] VARIANT ...
    python -I lab/qwen4_lossy.py adopt PASS_DIR OUT NAME                 # a pass of lab/qwen4.py `run` as a row of OUT
    python -I lab/qwen4_lossy.py kept KEPT.bin OUT                       # the engine's kept exact run against OUT's exact pass
    python -I lab/qwen4_lossy.py report OUT[@SKIP] [OUT ...]             # no model: the table, per text and pooled
    python -I lab/qwen4_lossy.py ranks OUT VARIANT                       # no model: which of the ten picks a variant drops

A VARIANT is CLASS=FORM[,CLASS=FORM ...]. Classes of fixed tensors (CLASSES below; `lin`, `attn`, `hc` and
`all4` are groups of them); `exp`, the routed experts. Forms: `iq4` (IQ4_NL as llama.cpp makes it, from
`prep`'s copies), `q4` (Q4_0; `q5`, `q6`: its rule with more levels), `q8` (Q8_0), `f16`, `bf16`; for `exp`:
`l8` (every expert in 8 levels, `table`'s) and `l8ram` (the VRAM experts of lab/qtiers.py's start() on WARM
as stored, the others in 8 levels).
The variant `like-llama-cpu` is for scale: the stored weights, activations rounded to 8 bits as llama.cpp's CPU
code rounds them (lab/qwen4.py's --like-llama-cpu). `--out FORM,...` scores every variant with the output
matrix in those forms as well.
MODEL is the first shard. Everything this writes goes to results/cache/qwen-lossy/ of the main checkout.
"""
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from qwen4 import BYTES32, IQ4, IQ4_NL, Qwen4, decode, distance

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip()).parent
CACHE = MAIN / "results/cache/qwen-lossy"
LISTING = MAIN / "results/cache/qwen4exp-tensors.txt"
WARM, VRAM = MAIN / "results/cache/qwen-engine/warm-wiki-1200.bin", 2700  # the hot set of `l8ram`: lab/qtiers.py start() on this trace
TABLE = CACHE / "levels8-qwen.bin"
EXPERT = 2_764_800  # bytes of one routed expert as stored

# A class of fixed tensors -> its tensors, by the name after "blk.N." (docs/qwen4exp.md sections 6, 7, 5, 9, 4.3).
CLASSES = {
    "qkv": ("attn_qkv_gate.weight",),  # linear attention: the projection to q, k, v and the output gate
    "ssmout": ("ssm_out.weight",),  # linear attention: its output projection
    "attnq": ("attn_q.weight",),  # attention: queries and the output gates
    "attnkv": ("attn_k.weight", "attn_v.weight"),
    "attnout": ("attn_output.weight",),
    "idx": ("indexer.q_proj.weight", "indexer.k_proj.weight"),
    "hcdown": ("hc_attn_down_inject.weight",),  # the mixers still in 8 bits (hc_ffn_* and output_hc_* are IQ4_NL in the file)
    "hcup": ("hc_attn_up.weight",),
    "shexp": ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"),
    "router": ("ffn_gate_inp.weight",),
    "out": ("output.weight",),
}
GROUPS = {"lin": ("qkv", "ssmout"), "attn": ("attnq", "attnkv", "attnout"), "hc": ("hcdown", "hcup")}
GROUPS["all4"] = (*GROUPS["lin"], *GROUPS["attn"], *GROUPS["hc"], "shexp")
CLASS_OF = {kind: c for c, kinds in CLASSES.items() for kind in kinds}
PARTS = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")  # the engine's order: gate, up, down
MID = (IQ4[1:] + IQ4[:-1]) / 2


def kind(name):
    return name.split(".", 2)[-1] if name.startswith("blk.") else name


def q4_0(w, bits=4):
    """Flat fp32 weights as Q4_0 holds them: llama.cpp's quantize_row_q4_0_ref (the scale is the block's
    largest weight / -8, codes rounded to nearest, no search). With 5 or 6 bits: the same rule with 32 or 64
    levels, 22 or 26 bytes per 32 weights; the file has no such type, it is here to see what a bit buys."""
    half = 1 << (bits - 1)
    x = w.view(-1, 32)
    d = x.gather(1, x.abs().argmax(1, keepdim=True)) / -half
    inv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
    return (((x * inv + half + 0.5).floor().clamp(max=2 * half - 1) - half) * d.half().float()).flatten()


def q8_0(w):
    """Flat fp32 weights as Q8_0 holds them: llama.cpp's quantize_row_q8_0_ref (halves round away from zero)."""
    x = w.view(-1, 32)
    d = x.abs().amax(1, keepdim=True) / 127
    q = x * torch.where(d != 0, 1 / d, torch.zeros_like(d))
    return (torch.sign(q) * torch.floor(q.abs() + 0.5) * d.half().float()).flatten()


def iq4nl_blocks(x):
    """Blocks x [n, 32] -> (scales f32 [n], codes uint8 [n, 32]) by llama.cpp b12675's quantize_row_iq4_nl_impl
    without an importance matrix (ntry 7): 16 candidate scales a block, each weighed by sum x^2 (x - d q)^2, the
    best one refitted. Sums run in another order than the C code's, so a near tie may fall the other way."""
    wt = x * x
    amax, at = x.abs().max(1)
    live = amax >= 1e-15
    mx = torch.where(live, x.gather(1, at[:, None])[:, 0], torch.ones_like(amax))
    d = best = None
    for t in range(16):
        inv = 1 / (-mx / IQ4[0]) if t == 0 else (t - 135) / mx  # the first guess, then itry = -7..7: (itry + values[0]) / max
        q = IQ4[torch.bucketize(x * inv[:, None], MID, right=True)]
        sqx, sq2 = (wt * q * x).sum(1), (wt * q * q).sum(1)
        better = (sq2 > 0) & (sqx * sqx > best * sq2) if t else sq2 > 0
        d = torch.where(better, sqx / sq2, d if t else torch.zeros_like(sqx))
        best = torch.where(better, d * sqx, best if t else torch.zeros_like(sqx))
    d = torch.where(live, d, torch.zeros_like(d))
    inv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
    return d, torch.bucketize(x * inv[:, None], MID, right=True).to(torch.uint8)


def iq4nl(w, chunk=4096):
    """Flat fp32 weights -> packed IQ4_NL blocks (uint8 [n, 18], the file's layout). Chunks that fit a
    core's cache, one thread each (torch.set_num_threads(1) first: torch lets go of the GIL in its loops)."""
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(iq4nl_blocks, w.view(-1, 32).split(chunk)))
    d, codes = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    return torch.cat([d.half().view(torch.uint8).view(-1, 2), codes[:, :16] | codes[:, 16:] << 4], 1)


def unpack(raw):
    """Packed 18-byte blocks -> (codes long [n, 32], scales f32 [n, 1]), as qwen4.decode reads them."""
    b = raw.view(-1, 18)
    return torch.cat([b[:, 2:] & 15, b[:, 2:] >> 4], 1).long(), b[:, :2].contiguous().view(torch.float16).float()


def iq4_file(name):
    return CACHE / "iq4" / (name + ".bin")


def hot_set():
    """Which experts are in VRAM (bool [48 * 512]), as lab/qtiers.py's start() fills it from the warm-up trace."""
    import qtiers
    qtiers.VRAM = VRAM
    hot = np.zeros(48 * 512, bool)
    hot[sorted(qtiers.start(qtiers.trace(str(WARM)))[0])] = True
    return hot


def parse(variant):
    """'lin=iq4,router=q8' -> {'qkv': 'iq4', 'ssmout': 'iq4', 'router': 'q8'}; 'exact' -> {}, and so
    'like-llama-cpu': the stored weights with activations rounded as llama.cpp's CPU code rounds them."""
    spec = {}
    for item in [] if variant in ("exact", "like-llama-cpu") else variant.split(","):
        c, form = item.split("=")
        assert c in CLASSES or c in GROUPS or c == "exp", f"no class {c}"
        assert form in (("l8", "l8ram") if c == "exp" else ("iq4", *OTHER)), f"no form {form} for {c}"
        spec.update({k: form for k in GROUPS.get(c, (c,))})
    return spec


OTHER = {"q4": q4_0, "q5": lambda w: q4_0(w, 5), "q6": lambda w: q4_0(w, 6), "q8": q8_0, "f16": lambda w: w.half().float(), "bf16": lambda w: w.bfloat16().float()}


class Lossy(Qwen4):
    """The reference with some tensors read in another form: `spec` (class -> form) is the variant now
    running, `kept` what the variants have decoded of the current layer, which they share."""

    def __init__(self, path):
        super().__init__(path)
        self.spec, self.kept, self.levels, self.hot = {}, {}, None, None

    def raw(self, name, start, count):
        dims, typ = self.tensors[name][:2]
        row = dims[0] * BYTES32[typ] // 32
        self.file.seek(self.tensors[name][2] + start * row)
        return torch.from_numpy(np.fromfile(self.file, np.uint8, count * row))

    def rows(self, name, start, count):
        k = kind(name)
        form = self.spec.get(CLASS_OF.get(k))
        if k in PARTS and "exp" in self.spec:
            if self.levels is None:
                self.levels = torch.from_numpy(np.fromfile(TABLE, "<f4", offset=4).reshape(48, 3, 16))
                self.hot = hot_set()
            expert = int(name.split(".")[1]) * 512 + start // self.tensors[name][0][1]
            form = None if self.spec["exp"] == "l8ram" and self.hot[expert] else "l8"
        key = (name, start, count, form)
        if key not in self.kept:
            self.kept[key] = super().rows(name, start, count) if form is None else self.other(name, start, count, form)
        return self.kept[key]

    def other(self, name, start, count, form):
        cols = self.tensors[name][0][0]
        if form == "l8":  # every code's level from the table, the block's scale kept
            codes, d = unpack(self.raw(name, start, count))
            return (self.levels[int(name.split(".")[1]), PARTS.index(kind(name))][codes] * d).view(count, cols)
        if form == "iq4":  # the copy `prep` made, read as the reference reads an IQ4_NL tensor
            row = cols // 32 * 18
            assert iq4_file(name).exists(), f"no IQ4_NL copy of {name}: run prep"
            with open(iq4_file(name), "rb") as f:
                f.seek(start * row)
                return decode(torch.from_numpy(np.fromfile(f, np.uint8, count * row)), IQ4_NL).view(count, cols)
        w = super().rows(name, start, count)
        return OTHER[form](w.flatten()).view_as(w)


def prep(model_path, seconds, *classes):
    """IQ4_NL copies of the fixed tensors of these classes (default: all4 and out) in CACHE/iq4/, and what
    each form does to the weights themselves, a line a tensor in CACHE/iq4/stats.jsonl (`sizes` sums them)."""
    t0, model = time.time(), Qwen4(model_path)
    torch.set_num_threads(1)
    os.makedirs(CACHE / "iq4", exist_ok=True)
    name = "blk.0.hc_ffn_up.weight"  # IQ4_NL in the file: what this quantizer makes of weights that already are
    w = model.rows(name, 0, model.tensors[name][0][1]).flatten()
    back = decode(iq4nl(w).flatten(), IQ4_NL)
    same = (back.view(-1, 32) == w.view(-1, 32)).all(1).float().mean().item()
    print(f"{name} (IQ4_NL as stored) through this quantizer: {100 * same:.2f}% of its blocks come back the same, the rest off by {((back - w).square().sum() / w.square().sum()).item():.1e} of the tensor's energy", flush=True)
    kinds = [k for c in (classes or ("all4", "out")) for g in GROUPS.get(c, (c,)) for k in CLASSES[g]]
    took = 0.0
    for name in [n for n in model.tensors if kind(n) in kinds and not iq4_file(n).exists()]:
        dims = model.tensors[name][0]
        if time.time() - t0 + 1.5 * max(took, math.prod(dims) / 2e7) > float(seconds):
            print(f"stopped before {name} after {time.time() - t0:.0f} s: run again to go on", flush=True)
            return
        t1, tmp = time.time(), str(iq4_file(name)) + ".part"
        s = {"name": name, "n": math.prod(dims), "energy": 0.0, "iq4": 0.0, "q4": 0.0, "a": np.zeros(16), "b": np.zeros(16)}
        with open(tmp, "wb") as f:
            for start in range(0, dims[1], 16384):
                w = model.rows(name, start, min(16384, dims[1] - start)).flatten()
                packed = iq4nl(w)
                f.write(packed.numpy().tobytes())
                codes, d = unpack(packed)
                s["energy"] += w.double().square().sum().item()
                s["iq4"] += (IQ4[codes] * d - w.view(-1, 32)).double().square().sum().item()
                s["q4"] += (q4_0(w) - w).double().square().sum().item()
                # For the best 16 levels with these codes and scales: level c = a[c] / b[c], error = energy - sum a^2 / b.
                s["a"] += torch.zeros(16, dtype=torch.float64).index_add_(0, codes.flatten(), (w.view(-1, 32) * d).double().flatten()).numpy()
                s["b"] += torch.zeros(16, dtype=torch.float64).index_add_(0, codes.flatten(), (d * d).double().expand(-1, 32).flatten()).numpy()
        os.replace(tmp, iq4_file(name))
        with open(CACHE / "iq4/stats.jsonl", "a") as f:
            f.write(json.dumps({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in s.items()}) + "\n")
        took = time.time() - t1
    print(f"done: every tensor of {' '.join(classes or ('all4', 'out'))} has its copy in {CACHE / 'iq4'} ({time.time() - t0:.0f} s)", flush=True)


def routers(model_path):
    """The routers are f32 in the file: which shorter forms hold the same weights, and how far the others are."""
    model, forms = Qwen4(model_path), ("bf16", "f16", "q8", "q4")
    energy, n, err, same = 0.0, 0, dict.fromkeys(forms, 0.0), dict.fromkeys(forms, 0)
    for l in range(model.layers):
        w = model.rows(f"blk.{l}.ffn_gate_inp.weight", 0, model.n_exp).flatten()
        energy, n = energy + w.double().square().sum().item(), n + w.numel()
        for form in forms:
            q = OTHER[form](w)
            err[form] += (q - w).double().square().sum().item()
            same[form] += int((q == w).sum())
    for form in forms:
        print(f"routers in {form}: {100 * same[form] / n:.2f}% of the {n:,} weights the same to the bit, error {err[form] / energy:.2e} of the energy")


def sizes():
    """Bytes a token reads of each class as stored and in the forms tried, from the listing of the file's tensors;
    and, where `prep` has been, what each 4-bit form does to the weights themselves."""
    per32 = {"F32": 128, "F16": 64, "BF16": 64, "Q8_0": 34, "Q4_0": 18, "20": 18}
    stats = {}
    if (CACHE / "iq4/stats.jsonl").exists():
        stats = {s["name"]: s for s in map(json.loads, open(CACHE / "iq4/stats.jsonl"))}
    rows = [line.rstrip("\n").split("\t") for line in open(LISTING)]
    fixed = sum(math.prod(json.loads(d)) * per32[t] // 32 for n, d, t, _ in rows if "_exps." not in n and n not in ("token_embd.weight", "per_layer_token_embd.weight"))
    print(f"fixed weights a token reads: {fixed:,} bytes")
    print("class      tensors  stored      bytes        4 bits: bytes, saved, experts' room   weights' error: Q4_0, IQ4_NL, IQ4_NL's codes with 16 fitted levels")
    for c, kinds in list(CLASSES.items()) + [(g, [k for c in cs for k in CLASSES[c]]) for g, cs in GROUPS.items()]:
        mine = [(n, math.prod(json.loads(d)), t) for n, d, t, _ in rows if kind(n) in kinds]
        stored, four = sum(w // 32 * per32[t] for _, w, t in mine), sum(w // 32 * 18 for _, w, _ in mine)
        line = f"{c:10} {len(mine):4}     {'/'.join(sorted({t for _, _, t in mine})):6} {stored:13,} {four:13,} {stored - four:13,} {(stored - four) / EXPERT:6.0f}"
        got = [stats[n] for n, _, _ in mine if n in stats]
        if got:
            e = sum(s["energy"] for s in got)
            a, b = sum(np.array(s["a"]) for s in got), sum(np.array(s["b"]) for s in got)
            line += f"      {sum(s['q4'] for s in got) / e:.2e}, {sum(s['iq4'] for s in got) / e:.2e}, {(e - (a * a / b).sum()) / e:.2e} ({len(got)} tensors)"
        print(line)
        if c == "router":
            print(f"{'':10} in f16 or bf16: {stored // 2:,} bytes, saved {stored // 2:,}; in Q8_0: {stored * 34 // 128:,}, saved {stored - stored * 34 // 128:,} ({(stored - stored * 34 // 128) / EXPERT:.0f} experts)")


def levels_dp(values, weights, k):
    """The best k-level scalar quantizer of a discrete distribution, exactly (dynamic
    programming over the sorted values). Returns the level each value goes to."""
    order = np.argsort(values)
    x, w = np.asarray(values, np.float64)[order], np.asarray(weights, np.float64)[order]
    n = len(x)
    cw, cx, cxx = (np.concatenate([[0], np.cumsum(a)]) for a in (w, w * x, w * x * x))

    def cost(i, j):
        W = cw[j] - cw[i]
        return 0.0 if W <= 0 else cxx[j] - cxx[i] - (cx[j] - cx[i]) ** 2 / W

    best = np.full((k + 1, n + 1), np.inf)
    best[0, 0] = 0
    back = np.zeros((k + 1, n + 1), int)
    for c in range(1, k + 1):
        for j in range(c, n + 1):
            for i in range(c - 1, j):
                v = best[c - 1, i] + cost(i, j)
                if v < best[c, j]:
                    best[c, j], back[c, j] = v, i
    out, j = np.zeros(n), n
    for c in range(k, 0, -1):
        i = back[c, j]
        W = cw[j] - cw[i]
        out[i:j] = (cx[j] - cx[i]) / W if W > 0 else x[i:j].mean()
        j = i
    level = np.zeros(n)
    level[order] = out
    return level


def table(model_path, layer=5, expert=7):
    """The experts' 8 levels for the engine's --small-ram
    (its levels_dp: the best 8 levels for the 16 codes, each code weighed by the squared scales of its blocks),
    here from every 32nd expert of a layer: TABLE, u32 layers then f32 [layer][gate, up, down][16 codes].
    And one expert's input and output in that form, for `engine check --small-ram` (lab/qwen4.py expert-check's format)."""
    model = Lossy(model_path)
    os.makedirs(CACHE, exist_ok=True)

    def fit(l, part, first):
        hist, n = torch.zeros(16, dtype=torch.float64), model.tensors[f"blk.{l}.{part}"][0][1]
        for e in range(first, 512, 32):
            codes, d = unpack(model.raw(f"blk.{l}.{part}", e * n, n))
            hist.index_add_(0, codes.flatten(), (d * d).double().expand(-1, 32).flatten())
        level = levels_dp(IQ4.numpy(), hist.numpy(), 8)
        return level, (hist.numpy() * (IQ4.numpy() - level) ** 2).sum() / (hist.numpy() * IQ4.numpy() ** 2).sum()

    rows, errs = [], []
    for l in range(model.layers):
        got = [fit(l, part, 0) for part in PARTS]
        rows.append([g[0] for g in got])
        errs.append([g[1] for g in got])
        if l in (0, 23, 47):  # how far the levels move when fitted on 16 other experts
            other = max(np.abs(fit(l, part, 16)[0] - rows[-1][i]).max() for i, part in enumerate(PARTS))
            print(f"layer {l}: gate's levels {[round(float(v), 1) for v in np.unique(rows[-1][0])]}; fitted on 16 other experts they move by at most {other:.2f} (codes run from -127 to 113)", flush=True)
    with open(TABLE, "wb") as f:
        f.write(np.array([model.layers], "<u4").tobytes() + np.array(rows, "<f4").tobytes())
    print(f"{TABLE}: {os.path.getsize(TABLE)} bytes; the 8 levels move the weights by {np.mean(errs):.2e} of their energy (gate, up, down: {' '.join(f'{v:.2e}' for v in np.mean(errs, 0))})")
    layer, expert, x = int(layer), int(expert), torch.sin(torch.arange(model.d) * 0.1)
    stored = model.expert(layer, expert, x[None])[0]
    model.spec, model.kept = {"exp": "l8"}, {}
    y = model.expert(layer, expert, x[None])[0]
    path = CACHE / "expert-check-levels8-qwen.bin"
    with open(path, "wb") as f:
        f.write(np.array([layer, expert], "<u4").tobytes() + x.numpy().astype("<f4").tobytes() + y.numpy().astype("<f4").tobytes())
    print(f"{path}: layer {layer} expert {expert}; its output in 8 levels is {((y - stored).abs().max() / stored.abs().max()).item():.3f} of the largest output off the stored expert's")


def save(obj, path):
    torch.save(obj, str(path) + ".part")
    os.replace(str(path) + ".part", path)


def score(out, name, logits, form=None):
    """A pass's logits against the exact pass's, kept as numbers only: KL and agreement at every position."""
    ref = np.load(Path(out) / "exact/logits.npy", mmap_mode="r")
    kl, agree = zip(*(distance(np.array(ref[i : i + 64]), logits[i : i + 64])[:2] for i in range(0, len(logits), 64)))
    np.savez(Path(out) / name / f"scores{'-' + form if form else ''}.npz", kl=np.concatenate(kl), agree=np.concatenate(agree), top=logits.argmax(-1))


def run(model_path, tokens_path, out, seconds, *args):
    """All variants over the tokens, a layer at a time, resumable: OUT/VARIANT/state.pt after every layer, then
    picks.npz (picks, their weights, how far the last residual is from exact's) and scores*.npz."""
    t0, out = time.time(), Path(out)
    flags = {a: args[i + 1] for i, a in enumerate(args) if a.startswith("--")}
    names = ["exact"] + [a for i, a in enumerate(args) if not a.startswith("--") and not (i and args[i - 1].startswith("--")) and a != "exact"]
    tokens = json.load(open(tokens_path))[: int(flags.get("--tokens", 10**9))]
    model = Lossy(model_path)
    model.idx_budget = int(flags.get("--top-k", model.idx_budget))
    setting = {"tokens": tokens, "budget": model.idx_budget}
    state = {}
    for v in names:
        parse(v)
        os.makedirs(out / v, exist_ok=True)
        state[v] = torch.load(out / v / "state.pt") if (out / v / "state.pt").exists() else {**setting, "layer": -1, "x": None, "picks": [], "weights": []}
        assert all(state[v][k] == val for k, val in setting.items()), f"{out / v} holds another run"
    took = 0.0
    for l in range(min(s["layer"] for s in state.values()) + 1, model.layers):
        if time.time() - t0 + 1.3 * took > float(seconds):
            print(f"stopped before layer {l} after {time.time() - t0:.0f} s: run again to go on", flush=True)
            return
        t1, model.kept, model.bytes_read = time.time(), {}, 0
        for v in names:
            s = state[v]
            if s["layer"] >= l:
                continue
            model.cache, model.spec, model.like_llama_cpu = {}, parse(v), v == "like-llama-cpu"
            x, _, idx, w, _ = model.layer(l, model.embed(tokens) if l == 0 else s["x"], {}, tokens, torch.arange(len(tokens)))
            s.update(layer=l, x=x, picks=s["picks"] + [idx.to(torch.int16)], weights=s["weights"] + [w])
            save(s, out / v / "state.pt")
        took = time.time() - t1
        print(f"layer {l:2d}: {took:5.1f} s, {model.bytes_read / 1e9:.2f} GB read", flush=True)
    x0 = state["exact"]["x"]
    for v in names:
        s = state[v]
        resid = ((s["x"] - x0).flatten(1).norm(dim=1) / x0.flatten(1).norm(dim=1)).numpy()
        np.savez(out / v / "picks.npz", picks=torch.stack(s["picks"]).numpy(), weights=torch.stack(s["weights"]).numpy(), resid=resid)
    for form in [None] + [f for f in flags.get("--out", "").split(",") if f]:
        model.kept = {}  # the output matrix in this form, shared by the variants
        for v in [v for v in names if not (out / v / f"scores{'-' + form if form else ''}.npz").exists()]:
            if time.time() - t0 + (0 if model.kept else 20) + 3 + len(tokens) / 25 > float(seconds):
                print(f"stopped before the logits of {v} with the output matrix {form or 'as stored'}: run again to go on", flush=True)
                return
            model.cache, model.spec, model.like_llama_cpu = {}, {**parse(v), **({"out": form} if form else {})}, v == "like-llama-cpu"
            logits = model.logits(state[v]["x"]).numpy()
            if v == "exact" and form is None:
                np.save(out / "exact/logits.npy", logits)
            score(out, v, logits, form)
    print(f"done: {out}, {len(tokens)} positions, {len(names)} variants, {time.time() - t0:.0f} s", flush=True)


def adopt(pass_dir, out, name):
    """A finished pass of lab/qwen4.py `run` over the same tokens (the stored exact pass, the pass that rounds
    activations as llama.cpp does) as a row of OUT's table, for scale."""
    out = Path(out)
    layers = [torch.load(os.path.join(pass_dir, f"L{l:02d}.pt")) for l in range(48)]
    x0 = torch.load(out / "exact/state.pt")
    assert layers[0]["tokens"] == x0["tokens"], "other tokens"
    os.makedirs(out / name, exist_ok=True)
    resid = ((layers[-1]["x"] - x0["x"]).flatten(1).norm(dim=1) / x0["x"].flatten(1).norm(dim=1)).numpy()
    np.savez(out / name / "picks.npz", picks=torch.stack([p["picks"] for p in layers]).numpy(), weights=torch.stack([p["weights"] for p in layers]).numpy(), resid=resid)
    score(out, name, np.load(os.path.join(pass_dir, "logits.npy")))


def kept(kept_path, out):
    """The exact engine's kept run (`engine run --save`: u32 prompt length, written, vocabulary; the tokens;
    the f32 scores that chose each written token) against OUT's exact pass over the same tokens: are the two
    the same base, so that a variant here stands beside a mode the engine checked on that run?"""
    prompt, written, vocab = (int(v) for v in np.fromfile(kept_path, "<u4", 3))
    tokens = np.fromfile(kept_path, "<u4", prompt + written, offset=12)
    eng = np.array(np.memmap(kept_path, "<f4", "r", offset=12 + 4 * (prompt + written), shape=(written, vocab)))
    assert (eng.argmax(-1) == tokens[prompt:]).all(), "the scores are not those of the positions before each written token"
    kl, agree = distance(eng, np.array(np.load(Path(out) / "exact/logits.npy", mmap_mode="r")[prompt - 1 : prompt - 1 + written]))[:2]
    print(f"the engine's exact run against the lab's exact pass, positions {prompt - 1} to {prompt + written - 2}: KL mean {kl.mean():.2e}, max {kl.max():.2e}; the same most likely token at {agree.sum()} of {written}")


def changed(exact_picks, picks, weights):
    """Per (layer, position): the share of the exact pass's ten picks the variant does not make, and the
    share of the layer's routing weight those carried."""
    gone = ~(exact_picks[..., :, None] == picks[..., None, :]).any(-1)
    return gone.mean(-1), (gone * weights).sum(-1)


def ranks(out, variant):
    """Which of the exact pass's ten picks a variant drops, by their rank (1: the layer's heaviest)."""
    ex, p = np.load(Path(out) / "exact/picks.npz"), np.load(Path(out) / variant / "picks.npz")
    gone = (~(ex["picks"][..., :, None] == p["picks"][..., None, :]).any(-1)).reshape(-1, 10).sum(0)
    print(f"{variant}: of the picks changed, by rank 1 to 10: {' '.join(f'{100 * g / gone.sum():.1f}%' for g in gone)}")


def report(*outs):
    """The table: a row per variant and form of the output matrix, per text and pooled over the texts. OUT@N
    leaves out a text's first N positions (a prompt, when only what was written after it is to count)."""
    texts = [(Path(p), int(n or 0)) for p, _, n in (o.partition("@") for o in outs)]
    rows, hot = {}, None  # (variant, output form) -> per text: kl, agree, picks changed, their weight, resid, exact's lead by position; the VRAM line
    for out, skip in texts:
        ex = np.load(out / "exact/picks.npz")
        if not (out / "exact/lead.npy").exists():  # by how many nats the exact pass's top token leads its second
            top2 = np.sort(np.partition(np.load(out / "exact/logits.npy"), -2, axis=-1)[:, -2:], -1)
            np.save(out / "exact/lead.npy", top2[:, 1] - top2[:, 0])
        lead = np.load(out / "exact/lead.npy")
        for d in sorted(p for p in out.iterdir() if (p / "picks.npz").exists()):
            p = np.load(d / "picks.npz")
            share, weight = (a.mean(0) for a in changed(ex["picks"], p["picks"], ex["weights"]))
            stored = None
            if "l8ram" in d.name:
                hot = hot_set() if hot is None else hot
                held = hot[p["picks"].astype(np.int64) + (np.arange(48) * 512)[:, None, None]][:, skip:]
                stored = f"experts as stored (in VRAM): {100 * held.mean():.1f}% of its picks, {100 * (held * p['weights'][:, skip:]).sum(-1).mean():.1f}% of the weight"
            for f in sorted(d.glob("scores*.npz")):
                s = np.load(f)
                rows.setdefault((d.name, f.stem[7:] or "stored"), {})[out.name] = (*(a[skip:] for a in (s["kl"], s["agree"], share, weight, p["resid"], lead)), stored)
    for text in [out.name for out, _ in texts] + (["all texts"] if len(outs) > 1 else []):
        print(f"\n{text}\n{'variant':34} {'output':7} {'positions':>9} {'KL mean':>9} {'KL max':>9} {'same top token':>16} {'flips at a lead over 0.3':>25} {'picks changed':>14} {'their weight':>13} {'last residual off':>18}")
        for (v, form), per in rows.items():
            got = [per[text]] if text in per else list(per.values()) if text == "all texts" and len(per) == len(outs) else []
            if not got:
                continue
            kl, agree, share, weight, resid, lead = (np.concatenate([g[i] for g in got]) for i in range(6))
            print(f"{v:34} {form:7} {len(kl):9} {kl.mean():9.2e} {kl.max():9.2e} {int(agree.sum()):6}/{len(kl):<4} {100 * agree.mean():4.1f}% {int((~agree & (lead > 0.3)).sum()):25} {100 * share.mean():13.2f}% {100 * weight.mean():12.2f}% {resid.mean():18.2e}")
            if len(got) == 1 and len(kl) >= 200:  # a long text: does it build up?
                q = [slice(i * len(kl) // 4, (i + 1) * len(kl) // 4) for i in range(4)]
                print(f"{'':34} by quarter of the text: KL {' '.join(f'{kl[s].mean():.2e}' for s in q)}; picks changed {' '.join(f'{100 * share[s].mean():.2f}%' for s in q)}; residual off {' '.join(f'{resid[s].mean():.2e}' for s in q)}")
            if len(got) == 1 and got[0][6] and form == "stored":
                print(f"{'':34} {got[0][6]}")


def selfcheck():
    g = torch.Generator().manual_seed(1)
    # Q4_0 and Q8_0 give back weights that already are on their grid.
    codes = torch.randint(0, 16, (64, 32), generator=g)
    codes[:, 0] = 0  # the largest weight is the scale's -8
    w = ((codes - 8) * 0.5).flatten()
    assert torch.equal(q4_0(w), w) and torch.equal(q4_0(w * 4, 6), w * 4)  # the same weights on the 6-bit grid: steps of 4
    w = (torch.randint(-127, 128, (64, 32), generator=g).float().clamp(-126, 126).index_fill(1, torch.tensor([0]), 127) * 0.25).flatten()
    assert torch.equal(q8_0(w), w)
    assert q8_0(torch.tensor([127.0, 0.5, -0.5, 1.5] + [0.0] * 28)).tolist()[:4] == [127, 1, -1, 2]  # roundf

    # The IQ4_NL quantizer against the C code written out, one block and one f32 operation at a time.
    f = np.float32
    values, mid = IQ4.numpy(), MID.numpy()

    def c_block(xb):
        weight = xb * xb
        mx = xb[np.argmax(np.abs(xb))]
        index = lambda v: 15 - int((v < mid).sum())
        best_d = best = None
        for t in range(16):
            inv = f(1) / (-mx / values[0]) if t == 0 else f(t - 135) / mx
            sqx = sq2 = f(0)
            for j in range(32):
                q = values[index(inv * xb[j])]
                sqx, sq2 = sqx + weight[j] * q * xb[j], sq2 + weight[j] * q * q
            if t == 0:
                best_d = sqx / sq2
                best = best_d * sqx
            elif sq2 > 0 and sqx * sqx > best * sq2:
                best_d = sqx / sq2
                best = best_d * sqx
        return best_d, [index(f(1) / best_d * xb[j]) for j in range(32)]

    x = torch.randn(48, 32, generator=g) * torch.rand(48, 1, generator=g)
    d, got = iq4nl_blocks(x)
    same = 0
    for i in range(48):
        want_d, want = c_block(x[i].numpy())
        same += got[i].tolist() == want and abs(d[i].item() - want_d) <= 1e-5 * abs(want_d)
    assert same >= 46, f"only {same} of 48 blocks as the C code's"
    packed = iq4nl(x.flatten())
    assert torch.equal(decode(packed.flatten(), IQ4_NL).view(48, 32), IQ4[got.long()] * d.half().float()[:, None])
    err = lambda q: ((q - x.flatten()).square().sum() / x.square().sum()).item()
    assert err(decode(packed.flatten(), IQ4_NL)) < err(q4_0(x.flatten())) < 0.02
    d0, c0 = iq4nl_blocks(torch.zeros(2, 32))
    assert d0.tolist() == [0, 0] and (c0 == 8).all()  # an empty block: scale 0, the code nearest to 0

    # A variant's classes, and which picks count as changed.
    assert parse("exact") == {} and parse("lin=iq4,router=q8") == {"qkv": "iq4", "ssmout": "iq4", "router": "q8"}
    assert kind("blk.12.attn_qkv_gate.weight") == "attn_qkv_gate.weight" and CLASS_OF[kind("output.weight")] == "out"
    assert CLASS_OF.get(kind("blk.3.ffn_gate_inp_shexp.weight")) is None and CLASS_OF.get(kind("output_hc_up.weight")) is None
    a, b = np.array([[[1, 2, 3, 4]]]), np.array([[[4, 3, 9, 1]]])
    share, weight = changed(a, b, np.array([[[0.4, 0.3, 0.2, 0.1]]]))
    assert share.item() == 0.25 and abs(weight.item() - 0.3) < 1e-9  # the order does not count; expert 2 is gone
    print(f"selfcheck: Q4_0, Q8_0, IQ4_NL ({same} of 48 blocks to the code and scale as llama.cpp's loop, the rest near ties), variants, changed picks")


if __name__ == "__main__":
    commands = {"selfcheck": selfcheck, "sizes": sizes, "prep": prep, "routers": routers, "table": table, "run": run, "adopt": adopt, "kept": kept, "ranks": ranks, "report": report}
    if sys.argv[1] in ("selfcheck", "sizes", "adopt", "kept", "ranks", "report"):
        torch.set_num_threads(1)  # light: no model, one thread
    with torch.no_grad():
        commands[sys.argv[1]](*sys.argv[2:])
