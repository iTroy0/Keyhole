"""The MTP head's check file (results/drafting.md section 11): its layout, and what can be read from it alone.

numpy only, no torch and no model file, so it runs outside the rig. lab/qwen4_mtp.py writes the file
from the lab's exact pass and the lab's head; an engine that runs the head on the file's inputs and
writes its own outputs in the same layout is compared with `compare`.

    python -I lab/qwen4_mtp_check.py show CHECK.bin
    python -I lab/qwen4_mtp_check.py accept CHECK.bin                       # what the main model accepts, from the file alone
    python -I lab/qwen4_mtp_check.py compare REFERENCE.bin OTHER.bin        # two implementations of the head
    python -I lab/qwen4_mtp_check.py calibrate CHECK.bin... [--llama RUN]...  # acceptance against the head's own confidence
    python -I lab/qwen4_mtp_check.py accept CHECK.bin --rule 0.7            # the rule for how many to draft
    python -I lab/qwen4_mtp_check.py speed PROSE.bin CODE.bin [HANDOFF_MS]  # results/drafting.md section 8's last table
    python -I lab/qwen4_mtp_check.py selfcheck

Layout, little-endian, blocks in this order (T positions, S draft steps, H = 4 streams, D = 2560,
K = 10 tokens kept, U = 10 experts used):

  8 u32   T, S, H, D, vocabulary (248320), K, U, F (the first written position: the prompt's length)
  u32     [T]          tokens: t_q
  f32     [T][H][D]    h_in: what step 1 at q reads beside t_q, the main model's residual after layer 47
                       at q - 1 (all four streams; zeros at q = 0)
  u32     [T][2]       main_ids: the main model's two most likely next tokens at q (its argmax at q is
                       what it writes at q + 1)
  f32     [T][2]       main_logp: their natural log-probabilities over the whole vocabulary
  then for each step s = 1 .. S, the chain started at q:
  u32     [T][K]       ids_s: the head's K most likely tokens at step s, best first; ids_s[q][0] is the draft d_s
  f32     [T][K]       logp_s: their natural log-probabilities over the whole vocabulary
  f32     [T][D]       mix_s: the head's token-mixer input h (its first mixer's output)
  u16     [T][U]       picks_s: the head's experts, best first
  f32     [T][D]       moe_s: the head's MoE input h'
  f32     [T][H][D]    out_s: the residual the head hands to step s + 1

Step s of row q sits at position q + s - 1 and reads (d_{s-1}, out_{s-1}) of the same row, with
d_0 = t_q and out_0 = h_in[q]. Its attention reads the head's cache entries 0 .. q (step 1's own
entries of rows 0 .. q: the pairs (t_q', h_in[q']), as llama.cpp's catch-up fills the cache) and the
entries of steps 2 .. s of its own row.
"""
import contextlib
import io
import json
import sys

import numpy as np

HEADER = 8


def blocks(T, S, H, D, K, U):
    """(name, numpy type, shape) of every block after the header, in file order."""
    out = [("tokens", "<u4", (T,)), ("h_in", "<f4", (T, H, D)), ("main_ids", "<u4", (T, 2)), ("main_logp", "<f4", (T, 2))]
    for s in range(1, S + 1):
        out += [(f"ids_{s}", "<u4", (T, K)), (f"logp_{s}", "<f4", (T, K)), (f"mix_{s}", "<f4", (T, D)),
                (f"picks_{s}", "<u2", (T, U)), (f"moe_{s}", "<f4", (T, D)), (f"out_{s}", "<f4", (T, H, D))]
    return out


def write(path, first, arrays):
    """arrays: every block by name; the header is taken from their shapes."""
    T, H, D = arrays["h_in"].shape
    S = sum(n.startswith("ids_") for n in arrays)
    K, U = arrays["ids_1"].shape[1], arrays["picks_1"].shape[1]
    with open(path, "wb") as f:
        f.write(np.array([T, S, H, D, 248320, K, U, first], dtype="<u4").tobytes())
        for name, typ, shape in blocks(T, S, H, D, K, U):
            a = np.asarray(arrays[name])
            assert a.shape == shape, f"{name}: {a.shape}, the layout says {shape}"
            f.write(a.astype(typ).tobytes())


def read(path):
    raw = np.fromfile(path, np.uint8)
    T, S, H, D, V, K, U, F = (int(v) for v in raw[: 4 * HEADER].view("<u4"))
    out, at = {"T": T, "S": S, "H": H, "D": D, "V": V, "K": K, "U": U, "F": F}, 4 * HEADER
    for name, typ, shape in blocks(T, S, H, D, K, U):
        n = int(np.prod(shape)) * np.dtype(typ).itemsize
        out[name] = raw[at:at + n].view(typ).reshape(shape)
        at += n
    assert at == raw.size, f"{path}: {raw.size} bytes, the layout says {at}"
    return out


def show(path):
    c = read(path)
    print({k: c[k] for k in "TSHDVKUF"})
    for name in [n for n, _, _ in blocks(c["T"], c["S"], c["H"], c["D"], c["K"], c["U"])]:
        a = c[name]
        print(f"  {name:10} {a.dtype} {list(a.shape)}  first row: {np.array2string(a.reshape(len(a), -1)[0][:4], precision=4)} ...")


def accepted(c):
    """acc[s][q]: the chain from q has its first s drafts accepted by the main model, or None where the
    file cannot tell (the tokens left the main model's argmax inside the chain, so its logits there are
    conditioned on the file's token, not on the draft)."""
    T, S, main, toks = c["T"], c["S"], c["main_ids"][:, 0], c["tokens"]
    greedy = [int(main[q]) == int(toks[q + 1]) for q in range(T - 1)]
    acc = {}
    for s in range(1, S + 1):
        acc[s] = [None] * T
        for q in range(T - s):  # draft s is checked by the main model's argmax at q + s - 1
            if not all(greedy[q:q + s - 1]):
                continue
            acc[s][q] = all(int(c[f"ids_{i}"][q, 0]) == int(main[q + i - 1]) for i in range(1, s + 1))
    return acc, greedy


def accept(path, *rule):
    """alpha_s over the written positions (the share of chains whose draft s is accepted, among those
    whose drafts before it were), and the rounds of greedy decoding with drafts of 1 .. S tokens.
    `--rule THETA`: each round drafts while the product of the head's p (over its top ten) stays at
    THETA or above, at most S, possibly none; prints the passes by their number of drafts."""
    c = read(path)
    if rule:
        return accept_rule(c, float(rule[1]))
    T, S, F = c["T"], c["S"], c["F"]
    acc, greedy = accepted(c)
    print(f"positions {F}..{T - 2}: the tokens are the main model's argmax at {sum(greedy[F:])} of {T - 1 - F}")
    for s in range(1, S + 1):
        rows = [q for q in range(F, T - 1) if acc[s][q] is not None and (s == 1 or acc[s - 1][q])]
        hit = sum(acc[s][q] for q in rows)
        print(f"alpha_{s} = {hit}/{len(rows)} = {hit / max(len(rows), 1):.3f}")
    main = c["main_ids"][:, 0]
    for k in range(1, S + 1):
        q, rounds, made, left = F, 0, 0, 0
        while q < T - 1:
            a = 0
            while a < k and q + a < T - 1 and (a == 0 or greedy[q + a - 1]) and int(c[f"ids_{a + 1}"][q, 0]) == int(main[q + a]):
                a += 1
            rounds, made = rounds + 1, made + a + 1
            left += not greedy[q + a] if q + a < T - 1 else 0
            q += a + 1
        print(f"drafts of {k}: {rounds} passes made {made} tokens from position {F}, {made / max(rounds, 1):.3f} a pass ({left} rounds ended off the file's tokens)")


def accept_rule(c, theta):
    T, S, F, main = c["T"], c["S"], c["F"], c["main_ids"][:, 0]
    greedy = [int(main[q]) == int(c["tokens"][q + 1]) for q in range(T - 1)]
    ps = {s: p_top(c[f"logp_{s}"]) for s in range(1, S + 1)}
    q, made, by_k = F, 0, [0] * (S + 1)
    while q < T - 1:
        k, prod = 0, 1.0
        while k < S and prod * ps[k + 1][q] >= theta:
            prod *= ps[k + 1][q]
            k += 1
        a = 0
        while a < k and q + a < T - 1 and (a == 0 or greedy[q + a - 1]) and int(c[f"ids_{a + 1}"][q, 0]) == int(main[q + a]):
            a += 1
        by_k[k] += 1
        made += a + 1
        q += a + 1
    print(f"drafting while the product of p is {theta} or more: {sum(by_k)} passes made {made} tokens, "
          f"{made / sum(by_k):.3f} a pass; passes with 0 .. {S} drafts: {by_k}")
    return by_k, made


def off(a, b):
    """How far b is from a, row by row: the root of the mean square difference over the root of the
    mean square of a (the measure `engine verify` prints)."""
    a, b = a.reshape(len(a), -1).astype(np.float64), b.reshape(len(b), -1).astype(np.float64)
    return np.sqrt(((a - b) ** 2).sum(1) / np.maximum((a ** 2).sum(1), 1e-300))


def compare(ref_path, other_path):
    """Two implementations of the head on the same inputs. Per step: the same draft, the same ten tokens
    in the same order, how far the log-probabilities, the experts and the vectors are; where the drafts
    differ, how close the reference's first two were. A chain is followed only while both drafted the
    same tokens before (a later step reads the earlier draft)."""
    a, b = read(ref_path), read(other_path)
    assert all(a[k] == b[k] for k in "TSHDVKUF"), "the files have other shapes"
    assert (a["tokens"] == b["tokens"]).all(), "the files hold other tokens"
    T = a["T"]
    print(f"{T} positions; inputs h_in off by at most {off(a['h_in'], b['h_in']).max():.1e}; the main model's argmax the same at "
          f"{(a['main_ids'][:, 0] == b['main_ids'][:, 0]).sum()} of {T}")
    alive = np.ones(T, bool)
    for s in range(1, a["S"] + 1):
        ia, ib, la, lb = a[f"ids_{s}"], b[f"ids_{s}"], a[f"logp_{s}"], b[f"logp_{s}"]
        rows = np.nonzero(alive)[0]
        same_draft = ia[rows, 0] == ib[rows, 0]
        same_list = (ia[rows] == ib[rows]).all(1)
        same_set = np.array([set(ia[q]) == set(ib[q]) for q in rows])
        dl = np.abs(la[rows] - lb[rows])[ia[rows] == ib[rows]]
        pa = np.sort(a[f"picks_{s}"][rows], 1)
        pb = np.sort(b[f"picks_{s}"][rows], 1)
        same_picks = (pa == pb).all(1)
        ok = rows[same_picks]  # vectors are compared where both took the same experts
        print(f"step {s} ({len(rows)} chains): the same draft at {same_draft.sum()}, the same ten in order at {same_list.sum()} "
              f"(as sets {same_set.sum()}); log-probabilities off by at most {dl.max() if dl.size else 0:.1e}; the same experts at "
              f"{same_picks.sum()}")
        if ok.size:
            print(f"    while the experts are the same, off by at most: mixer input {off(a[f'mix_{s}'][ok], b[f'mix_{s}'][ok]).max():.1e}, "
                  f"MoE input {off(a[f'moe_{s}'][ok], b[f'moe_{s}'][ok]).max():.1e}, residual out {off(a[f'out_{s}'][ok], b[f'out_{s}'][ok]).max():.1e}")
        for q in rows[~same_draft][:5]:
            print(f"    row {q}: drafts {ia[q, 0]} and {ib[q, 0]}; the reference's first two {la[q, 0] - la[q, 1]:.2e} nats apart, the other's {lb[q, 0] - lb[q, 1]:.2e}")
        for q in rows[~same_picks][:5]:
            print(f"    row {q}: other experts {sorted(int(e) for e in set(a[f'picks_{s}'][q]) ^ set(b[f'picks_{s}'][q]))}")
        if (~same_draft).sum() > 5 or (~same_picks).sum() > 5:
            print("    (the first five rows of each kind)")
        alive[rows[~same_draft]] = False


def p_top(logp):
    """The probability of the first of the ten over the ten (what llama.cpp's --spec-draft-p-min tests)."""
    e = np.exp(logp - logp[:, :1])
    return 1 / e.sum(1)


def calibrate(*args):
    """Is the head's confidence a probability of acceptance? For every draft step of every chain the file
    can check: the head's p of its draft (over its top ten), the product of the p's of the chain so far,
    and whether the chain is accepted through that step. With --llama RUN: the same from llama.cpp's logged
    drafts (lab/qwen4_mtp_llama.py drafts), which carry llama.cpp's p."""
    rows = []  # (step, p, product, accepted through it)
    paths, runs = [], []
    it = iter(args)
    for a in it:
        (runs if a == "--llama" else paths).append(next(it) if a == "--llama" else a)
    for path in paths:
        c = read(path)
        acc, _ = accepted(c)
        ps = {s: p_top(c[f"logp_{s}"]) for s in range(1, c["S"] + 1)}
        for q in range(c["F"], c["T"] - 1):
            prod = 1.0
            for s in range(1, c["S"] + 1):
                if acc[s][q] is None:
                    break
                prod *= float(ps[s][q])
                rows.append((s, float(ps[s][q]), prod, bool(acc[s][q])))
                if not acc[s][q]:
                    break  # a refused draft ends the pass: later steps are never checked
    for run in runs:
        res, drafts = json.load(open(run + ".json"))["requests"], json.load(open(run + "-drafts.json"))
        for name, rounds in drafts.items():
            seq = res[name]["prompt"] + res[name]["reply"]
            last = len(seq) - 1 - (seq[-1] in (248044, 248046))
            for pos0, call in rounds:
                prod = 1.0
                for s, cands in enumerate(call, 1):
                    if pos0 + s > last:
                        break
                    ok = cands[0][0] == seq[pos0 + s]
                    prod *= cands[0][1]
                    rows.append((s, cands[0][1], prod, ok))
                    if not ok:
                        break
    r = np.array(rows, dtype=float)
    print(f"{len(r)} checked drafts ({', '.join(f'step {s}: {(r[:, 0] == s).sum():.0f}' for s in (1, 2, 3))})")
    edges = (0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01)
    for col, what in ((1, "its own p"), (2, "the product of the chain's p")):
        print(f"accepted, by {what}:")
        for lo, hi in zip(edges, edges[1:]):
            m = (r[:, col] >= lo) & (r[:, col] < hi)
            print(f"    {lo:.2f} to {min(hi, 1):.2f}: {r[m, 3].sum():.0f} of {m.sum()}" + (f" = {r[m, 3].mean():.2f}" if m.any() else ""))


def speed(prose_path, code_path, handoff=0):
    """results/drafting.md section 8's last table: tok/s by mode for drafts of k and for the rule of
    section 12, from main's parts of a written token (results/drafting.md, 24 GB of RAM: GPU 21 ms of which
    12.0 without experts, CPU experts 9, SSD 17 exact or 1 never waiting) and HANDOFF ms a batch call."""
    m = {1: 1.0, 2: 1.649, 3: 2.192, 4: 2.686}  # distinct experts of w consecutive positions (section 8)
    E = {"prose": [1.0, 1.766, 2.226, 2.547], "code": [1.0, 2.000, 2.957, 3.825]}  # section 7's alpha
    modes = {"exact": 9.0 + 9.0 + 17.0, "exact, VRAM expert at 7 us": 9.0 * 7 / 25 + 9.0 + 17.0,
             "never waiting": 9.0 + 9.0 + 1.0, "never waiting, VRAM expert at 7 us": 9.0 * 7 / 25 + 9.0 + 1.0}
    F, g, ho = 12.0, 1.0, float(handoff)
    T = lambda X, k: F + X if k == 0 else F + g * k + X * m[k + 1] + 1.5 * k + 0.5 + ho
    rule = {}
    for text, path in (("prose", prose_path), ("code", code_path)):
        with contextlib.redirect_stdout(io.StringIO()):
            rule[text] = accept_rule(read(path), 0.7)
    for name, X in modes.items():
        line = f"{name:36} plain {1000 / T(X, 0):5.1f}"
        for text in ("prose", "code"):
            by_k, made = rule[text]
            line += f" | {text} " + " ".join(f"{1000 * E[text][k] / T(X, k):5.1f}" for k in (1, 2, 3))
            line += f" rule {1000 * made / sum(n * T(X, k) for k, n in enumerate(by_k)):5.1f}"
        d = [T(X, k) - T(X, k - 1) for k in (1, 2, 3)]  # what each further draft adds to a pass
        pays = [d[0] / T(X, 0), d[1] / (T(X, 1) / 2), d[2] / (T(X, 2) / 3)]
        print(line + f" | T(k) {' '.join(f'{T(X, k):.1f}' for k in (1, 2, 3))} | pays above {' '.join(f'{v:.2f}' for v in pays)}")


def selfcheck():
    """The layout written and read back, and acceptance counted on a hand-made case."""
    import os
    import tempfile
    path = os.path.join(tempfile.gettempdir(), "qwen4_mtp_check-selfcheck.bin")
    T, S, H, D, K, U = 6, 3, 4, 8, 10, 10
    g = np.random.default_rng(0)
    arrays = {n: (g.integers(0, 1000, s) if t != "<f4" else g.standard_normal(s)).astype(t) for n, t, s in blocks(T, S, H, D, K, U)}
    arrays["tokens"] = np.array([5, 6, 7, 8, 9, 10])
    arrays["main_ids"][:, 0] = [6, 7, 8, 99, 10, 11]  # the main model writes the tokens, except at 3 (99 for 9)
    for s in (1, 2, 3):
        arrays[f"ids_{s}"][:, 0] = [arrays["main_ids"][min(q + s - 1, T - 1), 0] for q in range(T)]  # every draft is the main model's
    arrays["ids_2"][0, 0] = 1  # but the chain from 0 is refused at step 2
    write(path, 1, arrays)
    c = read(path)
    for n, _, _ in blocks(T, S, H, D, K, U):
        assert (c[n] == arrays[n]).all(), n
    acc, greedy = accepted(c)
    assert greedy == [True, True, True, False, True]
    assert acc[1] == [True, True, True, True, True, None] and acc[2][:5] == [False, True, True, None, None] and acc[3][:3] == [False, True, None]
    os.remove(path)
    print("selfcheck: the layout reads back, and acceptance is counted as the main model's argmax says")


if __name__ == "__main__":
    commands = {"show": show, "accept": accept, "compare": compare, "calibrate": calibrate, "speed": speed, "selfcheck": selfcheck}
    commands[sys.argv[1]](*sys.argv[2:])
