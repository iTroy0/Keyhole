"""The sparse attention's chosen blocks against a cache in VRAM: what keeping a long context's old keys and values
in RAM would fetch over the card's link (results/long-context.md). Counts only, no model and no GPU.

    python -I lab/kvcache.py CHOICES.bin [--ring R,R,...] [--blocks B,B,...] [--policies lru,lru-ring,fifo,worth,min]
                             [--half H] [--since P] [--windows N]
    python -I lab/kvcache.py CHOICES.bin --repeat        # how the choices repeat, without a cache

--since P counts only the runs that start at position P or later; the cache is replayed from the first run all the same.
--windows N also prints the written runs' misses a layer in windows of N runs, in their order.

CHOICES.bin is the engine's KEYHOLE_CHOICES file (engine/src/qwen4/choices.rs): for every run of the model (a written
token's step, a pass's checking run, a prompt's short run or piece) and every sparse-attention layer, the blocks of four
positions the indexer chose at each of the run's positions past its budget. The attention of such a position reads
those blocks, and the tail of its own block, and nothing else.

The VRAM this replays, a layer at a time (each layer has its own): a ring that holds the R positions before a run's
first position and the run's own, so a block is old for a run that starts at P when its first position is below P - R;
and a cache of B old blocks. A run needs every old block that any of its positions chose (their union); those the cache
does not hold are misses, read from RAM before the layer's attention, and then held. Before each run the cache gives up
what it holds beyond B by its policy (a piece's union may be larger than B: it is held while the piece runs, as a gather
area would hold it, and cut down before the next run):

- lru: the blocks used least lately leave first; a hit counts as a use. Blocks come in as misses only.
- lru-ring: lru, and a block that leaves the ring comes into the cache if it was ever chosen (a copy inside VRAM), with
  the time of its last choice.
- fifo: the blocks that came in first leave first, whatever their hits (a ring of slots: the simplest rule on the GPU).
- worth: the rule RAM keeps its experts by (engine/src/store.rs, results/placement.md), for blocks: each choice of a
  block counts one, every count fading to half in HALF positions (--half, 400), and the blocks of least worth,
  (1 + count)^2 / (1 + positions since the last choice), leave first; blocks leaving the ring as lru-ring's.
- min: the blocks whose next use is furthest leave first (Belady's rule, which knows the future: a bound for any
  policy), with blocks leaving the ring as lru-ring's.

Of equal ranks the lower block leaves first. A block is 4 positions of one layer's keys and values (2 key heads of 256
dimensions): 16,384 bytes in 32-bit floats, 8,192 in 16 (KEYHOLE_KV16). The bytes over the link are the misses times
that. Printed by the runs' kinds: written tokens (steps and checking runs) a layer a run, prompt pieces a layer a piece.
"""
import sys

import numpy as np

KINDS = {0: "step", 1: "checking run", 2: "short prompt run", 3: "piece"}
WRITTEN, PIECE = (0, 1), (3,)
BLOCK_BYTES = {32: 16384, 16: 8192}


def read(path):
    """The file's header and its runs: (kind, first position, positions, the [layer][position][budget] choices)."""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    magic, version, budget, width, ctx, n = (int(v) for v in np.frombuffer(raw[:24], dtype="<u4"))
    assert magic == 0x4843564B and version == 1, f"{path} is not a KEYHOLE_CHOICES file"
    layers = [int(v) for v in np.frombuffer(raw[24:24 + 4 * n], dtype="<u4")]
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    at, runs, first_sparse = 24 + 4 * n, [], 4 * budget + 3  # the first position that sees more than `budget` blocks
    while at + 12 <= len(raw):
        kind, pos, count = (int(v) for v in np.frombuffer(raw[at:at + 12], dtype="<u4"))
        at += 12
        m = max(0, pos + count - max(pos, first_sparse))
        size = n * m * budget * width
        if at + size > len(raw):
            break  # a run the engine was stopped in the middle of writing
        runs.append((kind, pos, count, np.frombuffer(raw[at:at + size], dtype=dt).reshape(n, m, budget)))
        at += size
    return dict(budget=budget, ctx=ctx, layers=layers, nblocks=ctx // 4 + 1), runs


def chosen_sets(head, runs):
    """[run][layer]: every block the run's positions chose (sorted, distinct), and how many of its positions chose each."""
    out, weights = [], []
    for _, _, _, data in runs:
        per, wper = [], []
        for a in range(data.shape[0]):
            c = np.bincount(data[a].ravel(), minlength=head["nblocks"])
            per.append(np.flatnonzero(c))
            wper.append(c[per[-1]])
        out.append(per)
        weights.append(wper)
    return out, weights


def old_sets(runs, sets, ring):
    """[run]: (the ring's first block, [layer]: the chosen blocks below it)."""
    out = []
    for (_, pos, _, _), per in zip(runs, sets):
        lo = max(0, (pos - ring + 3) // 4)  # blocks from lo on lie wholly in the ring
        out.append((lo, [s[: np.searchsorted(s, lo)] for s in per]))
    return out


def replay(head, chosen, old, ends, cache, policy, half):
    """Misses [run][layer] for a cache of `cache` blocks a layer under `policy` (`chosen`: `chosen_sets`; `ends`: each
    run's last position)."""
    sets, weights = chosen
    n, nblocks, runs = len(head["layers"]), head["nblocks"], len(old)
    misses = np.zeros((runs, n), dtype=np.int64)
    for a in range(n):
        held = np.zeros(nblocks, dtype=bool)
        stamp = np.full(nblocks, -1, dtype=np.int64)  # lru: the last use; fifo: when it came in
        chosen_at = np.full(nblocks, -1, dtype=np.int64)  # the last run that chose a block, old or in the ring
        count = np.zeros(nblocks)  # worth: the faded count of choices, as of the position `last`
        last = np.zeros(nblocks, dtype=np.int64)
        if policy == "min":
            # The next run at or after t that needs each block as an old one: built backwards.
            nxt = np.full((runs + 1, nblocks), runs + 1, dtype=np.int32)
            for t in range(runs - 1, -1, -1):
                nxt[t] = nxt[t + 1]
                nxt[t, old[t][1][a]] = t
        lo_before = 0
        for t, (lo, need_all) in enumerate(old):
            need, now = need_all[a], ends[t]
            if policy in ("lru-ring", "min", "worth") and lo > lo_before:
                gone = np.arange(lo_before, lo)
                gone = gone[(chosen_at[gone] >= 0) & ~held[gone]]
                held[gone] = True
                stamp[gone] = chosen_at[gone]
            lo_before = max(lo_before, lo)
            ids = np.flatnonzero(held)
            over = len(ids) - cache
            if over > 0:
                if policy == "min":
                    key = -nxt[t, ids].astype(np.int64) * nblocks + ids
                elif policy == "worth":
                    age = np.maximum(now - last[ids], 0)  # a checking run's taken-back positions are run again: a run may end before the one before it
                    worth = (1 + count[ids] * 0.5 ** (age / half)) ** 2 / (1 + age)
                    key = np.lexsort((ids, worth))  # the least worth first; of equals the lower block
                    key = np.argsort(key)  # each one's rank
                else:
                    key = stamp[ids] * nblocks + ids
                held[ids[np.argpartition(key, over - 1)[:over]]] = False
            hit = held[need]
            misses[t, a] = len(need) - int(hit.sum())
            if policy == "fifo":
                stamp[need[~hit]] = t
            else:
                stamp[need] = t
            held[need] = True
            every = sets[t][a]
            chosen_at[every] = t
            count[every] = count[every] * 0.5 ** (np.maximum(now - last[every], 0) / half) + weights[t][a]
            last[every] = now
    return misses


def table(head, runs, chosen, rings, caches, policies, half, since, windows=0):
    kinds = np.array([k for k, _, _, _ in runs])
    ends = [pos + count - 1 for _, pos, count, _ in runs]
    # The runs counted: all of them, or with --since P those that start at P or later (the cache is replayed from the start).
    counted = np.array([pos >= since for _, pos, _, _ in runs])
    written, pieces = np.isin(kinds, WRITTEN) & counted, np.isin(kinds, PIECE) & counted
    n = len(head["layers"])
    print(f"replayed: {int(written.sum())} written runs (steps and checking runs), {int(pieces.sum())} pieces, {n} layers; worth's half-life {half} positions")
    print(f"{'ring R':>7} {'cache B':>8} {'policy':>9} | written, a layer a run: {'old':>6} {'misses':>7} {'p99':>5} {'max':>5} {'none':>6} | "
          f"a run, KB: {'16-bit':>7} {'32-bit':>7} | pieces, a layer: {'old':>7} {'misses':>7} | a piece, MB: {'16-bit':>7} {'32-bit':>7}")
    for ring in rings:
        old = old_sets(runs, chosen[0], ring)
        sizes = np.array([[len(s) for s in per] for _, per in old])
        for cache in caches:
            for policy in policies:
                m = replay(head, chosen, old, ends, cache, policy, half)
                mw, mp = m[written], m[pieces]
                kb = lambda bits: mw.sum(axis=1).mean() * BLOCK_BYTES[bits] / 1e3 if len(mw) else float("nan")
                mb = lambda bits: mp.sum(axis=1).mean() * BLOCK_BYTES[bits] / 1e6 if len(mp) else float("nan")
                none = (mw == 0).mean() if len(mw) else float("nan")
                print(f"{ring:>7} {cache:>8} {policy:>9} | {'':>24}{sizes[written].mean() if written.any() else float('nan'):>6.1f} "
                      f"{mw.mean() if len(mw) else float('nan'):>7.2f} {np.percentile(mw, 99) if len(mw) else float('nan'):>5.0f} {mw.max() if len(mw) else 0:>5} "
                      f"{100 * none:>5.1f}% | {'':>11}{kb(16):>7.1f} {kb(32):>7.1f} | {'':>17}{sizes[pieces].mean() if pieces.any() else float('nan'):>7.0f} "
                      f"{mp.mean() if len(mp) else float('nan'):>7.0f} | {'':>12}{mb(16):>7.1f} {mb(32):>7.1f}", flush=True)
                if windows and len(mw):
                    parts = " ".join(f"{mw[i:i + windows].mean():.1f}" for i in range(0, len(mw), windows))
                    print(f"{'':>27}   the written runs' misses a layer, in windows of {windows} runs: {parts}")


def repeat(head, runs, sets):
    """How the choices repeat: of written runs, against the written runs before and the whole context before; of pieces,
    the union of their positions' choices, whole and in parts."""
    n = len(head["layers"])
    kinds = [k for k, _, _, _ in runs]
    w = [t for t, k in enumerate(kinds) if k in WRITTEN]
    if w:
        print(f"written runs: {len(w)}, positions {runs[w[0]][1]} to {runs[w[-1]][1] + runs[w[-1]][2] - 1}")
        seen = [np.zeros(head["nblocks"], dtype=bool) for _ in range(n)]  # ever chosen before, at each layer
        prev = {}  # [layer]: the choices of the last 64 written runs
        rows = []
        for t, (kind, pos, count, data) in enumerate(runs):
            for a in range(n):
                s = sets[t][a]
                if kind in WRITTEN and len(s):
                    last = prev.get(a, [])
                    within = lambda k: np.isin(s, np.concatenate(last[-k:])).mean() if last else 0.0
                    age = pos + count - 1 - 4 * s  # how far back each chosen block starts
                    rows.append((len(s), within(1), within(8), within(64), seen[a][s].mean(),
                                 (age < 2048).mean(), (age < 8192).mean(), (age < 32768).mean()))
                    prev.setdefault(a, []).append(s)
                    prev[a] = prev[a][-64:]
                seen[a][s] = True
        r = np.array(rows)
        print("  a layer a written run, averaged over runs and layers:")
        print(f"    blocks chosen (the run's union) {r[:, 0].mean():.1f}")
        print(f"    of them chosen by the written run before {100 * r[:, 1].mean():.1f}%, by one of the 8 before {100 * r[:, 2].mean():.1f}%, "
              f"of the 64 before {100 * r[:, 3].mean():.1f}%, ever before (the prompt too) {100 * r[:, 4].mean():.1f}%")
        print(f"    of them starting within the last 2,048 positions {100 * r[:, 5].mean():.1f}%, 8,192 {100 * r[:, 6].mean():.1f}%, "
              f"32,768 {100 * r[:, 7].mean():.1f}%")
        print(f"    new blocks (never chosen before at the layer) a run: {(r[:, 0] * (1 - r[:, 4])).mean():.2f}")
    p = [t for t, k in enumerate(kinds) if k in PIECE and runs[t][3].shape[1] >= 1024]
    if p:
        print(f"pieces of 1,024 positions: {len(p)}, from position {runs[p[0]][1]} to {runs[p[-1]][1] + runs[p[-1]][2] - 1}")
        for part in (1, 16, 64, 256, 1024):
            u = []
            for t in p:
                data = runs[t][3]
                for a in range(n):
                    u.extend(len(np.unique(data[a, i:i + part])) for i in range(0, data.shape[1], part))
            print(f"    the union of {part:>4} positions' choices, a layer: mean {np.mean(u):8.1f} blocks, most {np.max(u):6d}")


def main():
    args = sys.argv[1:]
    value = lambda name, default: args[args.index(name) + 1] if name in args else default
    head, runs = read(args[0])
    counts = {}
    for kind, _, count, _ in runs:
        counts[KINDS[kind]] = counts.get(KINDS[kind], 0) + count
    print(f"{args[0]}: budget {head['budget']} blocks, context {head['ctx']}, sparse layers {head['layers']}; "
          f"{len(runs)} runs, positions by kind {counts}, last position {runs[-1][1] + runs[-1][2] - 1}")
    chosen = chosen_sets(head, runs)
    if "--repeat" in args:
        repeat(head, runs, chosen[0])
        return
    rings = [int(v) for v in value("--ring", "2048,8192").split(",")]
    caches = [int(v) for v in value("--blocks", "512,1024,2048,4096,8192").split(",")]
    policies = value("--policies", "lru,lru-ring,fifo,worth,min").split(",")
    table(head, runs, chosen, rings, caches, policies, float(value("--half", "400")), int(value("--since", "0")), int(value("--windows", "0")))


if __name__ == "__main__":
    main()
