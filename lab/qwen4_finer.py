"""The two projections' IQ4_NL copies behind the engine's KEYHOLE_IQ4, closer to exact (results/quality.md,
"Closer to exact"): which layers get a copy (`plan`), and what rounding against the tensor's input would give (`pilot`).

`lab/qwen4_lossy.py prep` rounds each block of 32 weights to the IQ4_NL form nearest to the weights themselves.
What the model feels is the tensor's output W x, and x (the first mixer's output) is far from white: its mean alone
is a quarter of its energy. `pilot` rounds a tensor column by column, each column's rounding error taken off the
columns not yet rounded so that the output on recorded inputs moves least (GPTQ, docs/prior-art.md), a block's
scale searched under the same costs. The inputs' second moments are shrunk towards their diagonal, because a
thousand positions do not fill 2,560 dimensions, and the copy is judged on text it was not fitted on. It writes
nothing: the gain was a fifth, and no copy was made this way.

    python -I lab/qwen4_finer.py selfcheck                     # no model
    python -I lab/qwen4_finer.py plan OUT SOURCE LAYERS [KIND] # no model: a directory with some layers' copies only
    python -I lab/qwen4_finer.py look                          # no model: what the tensors' input is on the short prompts
    python -I lab/qwen4_finer.py tokens                        # no model: the calibration text -> CACHE/finer/calib-tokens.json
    python -I lab/qwen4.py run MODEL CACHE/finer/calib-tokens.json CACHE/finer/calib 108      # two rig jobs: every layer's inputs
    python -I lab/qwen4_finer.py pilot MODEL LAYER             # a rig job a layer (some 90 s): its tensor fitted at several shrinks, judged on held-out text

MODEL is the first shard. CACHE is results/cache/qwen-lossy of the main checkout.
"""
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from qwen4 import IQ4, IQ4_NL, Qwen4, decode
from qwen4_lossy import CACHE, MAIN, MID, iq4_file, iq4nl

FINER = CACHE / "finer"
KEEP, REF = MAIN / "results/cache/qwen-keep", MAIN / "results/cache/qwen-ref"
SEP = 248044  # <|endoftext|>, between the parts
# The calibration text: parts of the texts lab/qkeep_texts.py made (NAME.bin, first token, last token). None is a
# text a lossy mode is judged on, nor its prompt: the chat's head (system prompt, tool definitions) and a tool result
# from before the chat first reads tiers.rs, store.rs and sim.py past their header comments, qwen4exp.md, WikiText.
PARTS = (("chat", 0, 250), ("chat", 900, 1025), ("rust", 800, 975), ("python", 800, 925), ("doc", 0, 110), ("prose", 0, 110))
HELD = ("rust", "prose")  # the parts `pilot` does not fit on
SHORT = ("code", "prose", "qa")  # the three short prompts' exact passes (REF): never fitted on
# Where a block's largest weight is put when its scale is searched, in levels: llama.cpp's sixteen places
# (quantize_row_iq4_nl_impl: 127, then -134 to -120) and wider ones at both ends of the levels' range.
PLACES = sorted({127.0, *range(-134, -119), *range(-175, -96, 6), *range(83, 162, 6)})


def spans():
    """The parts' places in the calibration text: (name, first position, one past the last)."""
    out, at = [], 0
    for name, a, b in PARTS:
        out.append((name, at, at + b - a))
        at += b - a + 1  # the separator
    return out


def tokens():
    toks = []
    for name, a, b in PARTS:
        toks += ([SEP] if toks else []) + np.fromfile(KEEP / f"{name}.bin", "<u4")[a:b].tolist()
    os.makedirs(FINER, exist_ok=True)
    json.dump(toks, open(FINER / "calib-tokens.json", "w"))
    print(f"{FINER / 'calib-tokens.json'}: {len(toks)} tokens; " + ", ".join(f"{n} {a} to {b - 1}" for n, a, b in spans()))


def factor(h, shrink):
    """Second moments h [cols, cols] (f64) -> U (upper, f32), U^T U the inverse of h with its off-diagonal
    scaled by 1 - shrink. GPTQ's use of it: a rounding error e in column j, once every later column k has
    taken e / U[j, j] * U[j, k] off its weight, moves the output's energy by (e / U[j, j])^2 and no more."""
    d = h.diagonal().clone()
    d[d <= 0] = d[d > 0].mean()  # a dimension that was never anything but zero: any weight does there
    h = (1 - shrink) * h
    h.diagonal().copy_(d)
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True).float()


def scales(x, cost):
    """A scale for each block x [n, 32] of weights as they now are, under each column's cost [32] of an error:
    llama.cpp's search (the block's largest weight put at each of PLACES, the codes nearest, the scale refitted
    by least squares, the best fit kept), as lab/qwen4_lossy.py's iq4nl_blocks does it with cost x^2."""
    amax, at = x.abs().max(1)
    mx = torch.where(amax >= 1e-15, x.gather(1, at[:, None])[:, 0], torch.ones_like(amax))
    d, best, cx = torch.zeros_like(mx), torch.zeros_like(mx), cost * x
    for place in PLACES:
        q = IQ4[torch.bucketize(x * (place / mx)[:, None], MID, right=True)]
        sqx, sq2 = (cx * q).sum(1), (cost * q * q).sum(1)
        better = (sq2 > 0) & (sqx * sqx > best * sq2)
        d, best = torch.where(better, sqx / sq2, d), torch.where(better, sqx * sqx / sq2, best)
    return torch.where(amax >= 1e-15, d, torch.zeros_like(d))


def sweep(w, u):
    """Rows w [n, cols] (changed in place) -> (scales [n, cols / 32] as f16 holds them, codes uint8 [n, cols]):
    block by block the scale, then column by column the nearest code and the error handed on."""
    torch.set_num_threads(1)  # this thread's loops: the rows go in chunks, a thread each
    n, cols = w.shape
    diag, ds, codes = u.diagonal(), torch.empty(n, cols // 32), torch.empty(n, cols, dtype=torch.uint8)
    for a in range(0, cols, 32):
        block, err = w[:, a : a + 32], torch.empty(n, 32)
        d = scales(block, 1 / diag[a : a + 32].square()).half().float()
        inv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
        for j in range(32):
            code = torch.bucketize(block[:, j] * inv, MID, right=True)
            err[:, j] = (block[:, j] - IQ4[code] * d) / diag[a + j]
            block[:, j + 1 :] -= err[:, j, None] * u[a + j, a + j + 1 : a + 32]
            codes[:, a + j] = code
        ds[:, a // 32] = d
        w[:, a + 32 :] -= err @ u[a : a + 32, a + 32 :]
    return ds, codes


def gptq(w, h, shrink):
    """A tensor w [rows, cols] (f32, left as it is) -> its IQ4_NL blocks as the file packs them (uint8
    [rows * cols / 32, 18]), fitted to the second moments h of its input shrunk by `shrink` (1: their diagonal
    alone, which is llama.cpp's importance matrix and hands no error on). 13 s for 16,384 rows of 2,560."""
    threads = os.cpu_count()
    torch.set_num_threads(threads)
    u = factor(h, shrink)
    with ThreadPoolExecutor(threads) as pool:
        parts = list(pool.map(lambda rows: sweep(rows.clone(), u), w.split(1024)))
    torch.set_num_threads(threads)
    d, codes = torch.cat([p[0] for p in parts]).flatten(), torch.cat([p[1] for p in parts]).view(-1, 32)
    return torch.cat([d.half().view(torch.uint8).view(-1, 2), codes[:, :16] | codes[:, 16:] << 4], 1)


def moved(w, q, x):
    """How far a copy q moves the tensor's output on inputs x [n, cols]: the share of the output's energy."""
    return (((q - w) @ x.T).square().sum().double() / (w @ x.T).square().sum().double()).item()


def off(w, q):
    """How far a copy moves the weights themselves: the share of their energy (results/quality.md's 0.70%)."""
    return ((q - w).square().sum().double() / w.square().sum().double()).item()


def tensor(model, l):
    """Layer l's projection into its token mixer: (name, rows)."""
    name = f"blk.{l}.attn_qkv_gate.weight" if model.recurrent[l] else f"blk.{l}.attn_q.weight"
    return name, model.tensors[name][0][1]


def inputs(l):
    """The tensor's input at every position of the calibration text [positions, cols]: the lab's exact pass kept it."""
    return torch.load(FINER / "calib" / f"L{l:02d}.pt")["mixer_input"]


def short(l):
    return {t: torch.load(REF / f"{t}-exact" / f"L{l:02d}.pt")["mixer_input"] for t in SHORT}


def moments(x):
    return (x.double().T @ x.double()) / len(x)


def look(step=3):
    """What the tensors' input is on the short prompts' 150 positions, every STEP-th layer: how uneven its
    dimensions are (what a diagonal can use) and how few directions carry it (what only the off-diagonal sees)."""
    print("layer   of the input's energy: the 32 largest of 2,560 dimensions, its mean, its 1, 4, 16 largest directions")
    for l in range(0, 48, int(step)):
        x = torch.cat(list(short(l).values())).double()
        d, ev, m = x.square().mean(0), torch.linalg.eigvalsh(x @ x.T).flip(0), x.mean(0)
        print(f"{l:5d}   {(d.sort().values[-32:].sum() / d.sum()).item():.3f}   {((m @ m) / d.sum()).item():.3f}   " + " ".join(f"{(ev[:k].sum() / ev.sum()).item():.3f}" for k in (1, 4, 16)))


def old_copy(name, w):
    return decode(torch.from_numpy(np.fromfile(iq4_file(name), np.uint8)), IQ4_NL).view_as(w)


def pilot(model_path, *layers):
    """How far to shrink: two tensors fitted on the calibration text without its HELD parts, for several
    shrinks, and what each copy does to the output on the parts fitted on, on HELD, and on the short prompts."""
    model = Qwen4(model_path)
    assert model.reset == SEP, "the separator is not the model's reset token"
    middle = lambda linear: next(l for l in range(model.layers // 2, model.layers) if bool(model.recurrent[l]) == linear)
    held, half = (torch.zeros(spans()[-1][2], dtype=torch.bool) for _ in range(2))
    for name, a, b in spans():
        held[a:b] = name in HELD
        half[a : (a + b) // 2] = name not in HELD  # the first half of every part fitted on
    for l in [int(v) for v in layers] or [middle(True), middle(False)]:
        name, rows = tensor(model, l)
        w, x, s = model.rows(name, 0, rows), inputs(l), torch.cat(list(short(l).values()))
        assert len(x) == len(held), f"the pass kept {len(x)} positions, the calibration text has {len(held)}"
        print(f"{name}: fitted on {int((~held).sum())} positions; the output moved, as a share of its energy, on those, on the {int(held.sum())} held out ({', '.join(HELD)}), on the {len(s)} of the short prompts; the weights moved")
        row = lambda label, q, took: (print(f"  {label:34} {moved(w, q, x[~held]):.3e} {moved(w, q, x[held]):.3e} {moved(w, q, s):.3e}   {off(w, q):.3e}{took}", flush=True), moved(w, q, x[held]))[1]
        row("prep's copy (nearest)", old_copy(name, w), "")
        got = {}
        for shrink in (1.0, 0.5, 0.25, 0.1, 0.03):
            t0 = time.time()
            q = decode(gptq(w, moments(x[~held]), shrink).flatten(), IQ4_NL).view_as(w)
            got[shrink] = row(f"shrink {shrink}" + (" (the diagonal alone)" if shrink == 1 else ""), q, f"   {time.time() - t0:.1f} s")
        best = min(got, key=got.get)  # would more text help? The best shrink again, fitted on half of it
        row(f"shrink {best} on {int(half.sum())} positions", decode(gptq(w, moments(x[half]), best).flatten(), IQ4_NL).view_as(w), "")


def layers(spec):
    """'0-2,8,40-47' -> [0, 1, 2, 8, 40, ..., 47]."""
    return sorted({l for a, _, b in (item.partition("-") for item in spec.split(",")) for l in range(int(a), int(b or a) + 1)})


def plan(out, source, spec, kind="attn_q"):
    """A plan by layer: the directory CACHE/OUT with CACHE/SOURCE's copies of the layers SPEC names whose tensor's
    name holds KIND (attn_qkv_gate, attn_q., or attn_q for both). The engine leaves every other layer's
    projection as the model file has it."""
    os.makedirs(CACHE / out, exist_ok=True)
    took = [p for l in layers(spec) for p in (CACHE / source).glob(f"blk.{l}.attn_q*.weight.bin") if kind in p.name]
    for p in took:
        shutil.copy(p, CACHE / out / p.name)
    held = list((CACHE / out).glob("blk.*.weight.bin"))
    print(f"{CACHE / out}: {len(took)} copies from {source}; it holds {len(held)} now, {sum(p.stat().st_size for p in held) * 16 // 18:,} bytes a token less than the file's Q8_0")


def selfcheck():
    g = torch.Generator().manual_seed(2)
    rows, cols, n = 64, 96, 600
    # Inputs as the model's are: a mean, a few strong directions, and noise in every dimension.
    mix = torch.randn(6, cols, generator=g)
    draw = lambda: 0.8 * torch.randn(1, cols, generator=torch.Generator().manual_seed(3)) + torch.randn(n, 6, generator=g) @ mix + 0.3 * torch.randn(n, cols, generator=g)
    x, fresh = draw(), draw()
    w = torch.randn(rows, cols, generator=g) * torch.rand(rows, 1, generator=g)
    prep = decode(iq4nl(w.flatten()).flatten(), IQ4_NL).view_as(w)
    fitted = {s: gptq(w, moments(x), s) for s in (1.0, 0.1)}
    q = {s: decode(p.flatten(), IQ4_NL).view_as(w) for s, p in fitted.items()}
    assert fitted[0.1].shape == (rows * cols // 32, 18) and fitted[0.1].dtype == torch.uint8
    # The diagonal alone hands no error on: about prep's copy, by the output and by the weights.
    assert moved(w, q[1.0], fresh) < 1.15 * moved(w, prep, fresh) and off(w, q[1.0]) < 1.3 * off(w, prep), (moved(w, q[1.0], fresh), moved(w, prep, fresh), off(w, q[1.0]), off(w, prep))
    # With the directions known the output moves far less, on inputs it was not fitted on too, and the weights more.
    assert moved(w, q[0.1], x) < 0.4 * moved(w, prep, x) and moved(w, q[0.1], fresh) < 0.5 * moved(w, prep, fresh), (moved(w, q[0.1], x), moved(w, q[0.1], fresh), moved(w, prep, fresh))
    assert off(w, q[0.1]) > off(w, prep)
    # Weights that are IQ4_NL already come back as they are (a block's scale may be found from another place).
    again = decode(gptq(prep, moments(x), 1.0).flatten(), IQ4_NL).view_as(w)
    assert off(prep, again) < 1e-3 * off(w, prep), off(prep, again)
    # An empty block: scale 0, the code nearest to 0, as prep's.
    empty = gptq(torch.zeros(2, cols), moments(x), 0.1)
    assert not empty[:, :2].any() and (empty[:, 2:] == 0x88).all()
    # The parts' places, and the separators between them; a plan's layers.
    assert spans()[0] == ("chat", 0, 250) and spans()[1] == ("chat", 251, 376) and spans()[-1][2] == sum(b - a for _, a, b in PARTS) + len(PARTS) - 1
    assert layers("8,0-2,40-41") == [0, 1, 2, 8, 40, 41]
    print(f"selfcheck: on inputs it was not fitted on the output moves by {moved(w, prep, fresh):.2e} with prep's copy, {moved(w, q[1.0], fresh):.2e} with the diagonal alone, {moved(w, q[0.1], fresh):.2e} with the directions; the weights by {off(w, prep):.2e}, {off(w, q[1.0]):.2e}, {off(w, q[0.1]):.2e}")


if __name__ == "__main__":
    commands = {"selfcheck": selfcheck, "tokens": tokens, "look": look, "pilot": pilot, "plan": plan}
    if sys.argv[1] == "look":
        torch.set_num_threads(1)  # light: no model, one thread
    with torch.no_grad():
        commands[sys.argv[1]](*sys.argv[2:])
