"""The output matrix in two steps: scores from its IQ4_NL copy, then the stored rows of the best candidates.
How many rows must be the stored ones for what the sampler can draw to be exact?

The server draws from the 20 most likely tokens (top_k 20, then top_p 0.95 among them, temperature 1), so
a token's draw is exact when the 20 best scores are the stored matrix's, of the stored matrix's 20 best
tokens. With every token's score from the 4-bit copy and the rows of some candidates computed again from
the stored matrix, that holds when (a) each of the exact 20 is a candidate and (b) no other token's 4-bit
score reaches the 20th exact score. Both follow from one rule if a 4-bit score is never off by more than
E: take every token whose 4-bit score is within E of the 20th best exact score found so far.

Over the exact passes results/quality.md kept (their last residuals, OUT/exact/state.pt, and logits,
OUT/exact/logits.npy), per text and pooled, this prints: the 4-bit scores' error (largest, and against the
size of the output's input h); the fewest candidates by 4-bit rank that give (a) and (b); and how many rows
the rule takes for several E. Writes nothing.

    python -I lab/qwen4_outrows.py MODEL OUT[@SKIP] [OUT ...]      one rig job (prose250@45 code400 wiki400 fit in 120 s)
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from qwen4_lossy import CACHE, Lossy

TOP = 20  # the server's top_k


def text(model, out, skip):
    x = torch.load(CACHE / out / "exact/state.pt")["x"][skip:]
    s8 = torch.from_numpy(np.load(CACHE / out / "exact/logits.npy")[skip:])
    model.cache, model.kept, model.spec = {}, {}, {"out": "iq4"}
    h = model.mix(x, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")[0]
    s4 = model.logits(x)
    # The exact pass's logits are the stored ones: a few rows of the stored matrix on this h give them back.
    model.spec = {}
    again = model.mm(h, "output.weight", 0, 4096)
    assert (again - s8[:, :4096]).abs().max() < 1e-3, "the kept logits are not this state's"
    err = s4 - s8
    norm = h.norm(dim=1)
    best, at = s8.topk(TOP, dim=1)
    x20, x1 = best[:, -1:], best[:, :1]
    # (a): the worst 4-bit rank among the exact 20; (b): the tokens whose 4-bit score reaches the 20th exact score.
    rank = torch.stack([(s4 > s4.gather(1, at[:, i : i + 1])).sum(1) + 1 for i in range(TOP)], 1).max(1).values
    reach = (s4 >= x20).sum(1)
    first = (s4 > s4.gather(1, at[:, :1])).sum(1) + 1  # the 4-bit rank of the exact most likely token
    return {
        "err": err.abs().max(1).values,
        "rms": err.pow(2).mean(1).sqrt(),
        "norm": norm,
        "gap": best[:, 0] - best[:, 1],
        "span": best[:, 0] - best[:, -1],
        "first": first,
        "need": torch.maximum(rank, reach),
        "s4": s4,
        "x20": x20,
        "x1": x1,
    }


def line(name, v):
    v = np.sort(np.asarray(v, dtype=np.float64))
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    print(f"  {name:58} median {q(0.5):9.4g}   90% {q(0.9):9.4g}   99% {q(0.99):9.4g}   most {v[-1]:9.4g}   mean {v.mean():9.4g}")


def main(model_path, *outs):
    model = Lossy(model_path)
    got = []
    for out in outs:
        out, _, skip = out.partition("@")
        got.append(text(model, out, int(skip or 0)))
        print(f"{out}: {len(got[-1]['err'])} positions")
        show(got[-1:], None)
    worst = max(float((g["err"] / g["norm"]).max()) for g in got)
    print(f"all {sum(len(g['err']) for g in got)} positions; the largest error of a 4-bit score is {worst:.5f} of |h|")
    show(got, worst)


def show(got, worst):
    cat = lambda k: torch.cat([g[k] for g in got])
    line("largest error of a 4-bit score at a position", cat("err"))
    line("  the same, of |h|", cat("err") / cat("norm"))
    line("root mean square error of a position's scores", cat("rms"))
    line("|h|", cat("norm"))
    line("the exact first token's lead over the second", cat("gap"))
    line("  and over the 20th", cat("span"))
    line("the 4-bit rank of the exact most likely token", cat("first"))
    line("candidates by 4-bit rank for the exact 20 (a and b)", cat("need"))
    if worst is None:
        return
    for times in (1.0, 1.5, 2.0, 3.0):
        e = [times * worst * g["norm"][:, None] for g in got]
        line(f"rows by the rule, E = {times} x {worst:.5f} |h|: the 20 best", torch.cat([(g["s4"] >= g["x20"] - e[i]).sum(1) for i, g in enumerate(got)]))
        line("  the most likely token alone", torch.cat([(g["s4"] >= g["x1"] - e[i]).sum(1) for i, g in enumerate(got)]))


if __name__ == "__main__":
    main(*sys.argv[1:])
