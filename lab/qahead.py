"""Reading experts ahead in exact mode on Qwen3.8-Flash-Next: does the router's ranking beyond its ten picks say which
experts the next tokens will miss? A replay of recorded routing that holds each position's and layer's best 64 experts
with their logits (`KEYHOLE_SCORES`, engine/src/scores.rs): counts, and a clock of the drive's idle time. No model.

    python lab/qahead.py                                            the self-check alone
    python lab/qahead.py D check NAME,...                           the file's picks against its own ranking
    python lab/qahead.py D signal NAME,...                          what the ranks say of the next tokens' picks
    [RATE=MS COST=MS ENTRY=N POOL=N FIXED=MS EACH=MS] python lab/qahead.py D replay NAME,... [ROW,...]
                                                                    reads ahead under the drive's idle time (ROWS, WORTH, ROW+WORTH)
    python lab/qahead.py D bounds NAME,...                          the keep rule and the rule that knows the future
    python lab/qahead.py D ram NAME,...                             what 20, 24, 26 and 28 GB of RAM would read

D holds NAME.scores (and NAME-picks.bin, the same run's `--learn`); the warm-up is the launchers'
(engine/fixtures/qwen-warm-wiki-1200.bin, or WARM=FILE). The reply's prompt is its own 1,354 tokens, the other texts'
their first 1,000.

The holdings are lab/qkeep.py's `engine`: the store's way, RAM kept by worth (uses fading to half in 400 tokens against
the time unused, as the engine keeps it), VRAM 2,560 experts, RAM 8,642 (24 GB), the first PROMPT tokens a prompt
whose batch trades each layer's most picked experts into VRAM, then a token at a time with two moves a token whose
leavers are read back into RAM. A pick that neither holds is a read that exact mode waits for.

The clock (`Drive`): a token is BASE ms of the GPU's and the CPU's work, spread evenly over its 48 layers, plus a
layer's wait for the experts it misses, 0.23 + 0.47 n ms for n of them (results/placement.md, "Exact mode's SSD part").
Reads ahead get only the drive's idle time: in each layer's share of BASE the drive delivers experts at RATE ms each
(5.8 GB/s: 0.476 ms; 4.4 GB/s, the slower day: 0.63 ms), a read at a time from a queue, and a read ahead never delays a
read that is waited for (an ideal the drive does not give: COST=0.65 adds what the drive measured, 1.72 ms for a waited
read beside reads ahead in flight where it takes 1.07 alone, results/writing.md, to each layer that waits while
reads ahead are queued). The moves' read-backs take their time from the token's first window. Idle time is not saved
up while the queue is empty, and a read ahead not served by the end of the token after its own is dropped. A read
ahead that arrives is in RAM as a read-back is (as if just used, with the count it had) in the place of what the keep
rule ranks last; one still in the queue when its expert is picked is read as any miss is.
"""
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import qkeep  # noqa: E402

E, USED = 512, 10
VRAM, RAM, LEAD, HALF = qkeep.VRAM, qkeep.RAM, qkeep.LEAD, qkeep.HALF
PROMPT = 1000
BASE = 29.0  # ms a token outside the wait: the GPU's 18, the CPU's experts 10.4 (results/drafting.md, the code reply at 24 GB)
FIXED, EACH = 0.23, 0.47  # a layer's wait for n experts: FIXED + EACH n ms
WARM = Path(__file__).parent.parent / "engine/fixtures/qwen-warm-wiki-1200.bin"  # the launchers' warm-up


def scores(path):
    """The records as numpy arrays: picks [T][L][10] (the GPU's, as ids layer * 512 + expert), ranked [T][L][K] (the
    CPU's ranking, best first, as ids), share [T][L][K] (each one's softmax share over all 512), logit [T][L][K]."""
    b = open(path, "rb").read()
    layers, keep, used, experts = (int(x) for x in np.frombuffer(b[:16], "<u4"))
    assert (used, experts) == (USED, E)
    rec = np.dtype([("lse", "<f4"), ("ids", "<u2", (keep,)), ("logit", "<f4", (keep,)), ("picks", "<u2", (used,))])
    r = np.frombuffer(b, rec, offset=16)
    assert len(r) % layers == 0
    r = r.reshape(-1, layers)
    base = (np.arange(layers) * E)[None, :, None]
    share = np.exp(r["logit"].astype(np.float64) - r["lse"][..., None])
    return dict(picks=r["picks"].astype(np.int64) + base, ranked=r["ids"].astype(np.int64) + base, share=share, logit=r["logit"])


def warmup():
    return qkeep.load(os.environ.get("WARM", WARM))


# ---- what the file holds


def check(name, s):
    """The GPU's picks against the CPU's own ranking of the same h': the same ten, and where not, the gap at the cut."""
    picks, ranked, logit = s["picks"], s["ranked"], s["logit"]
    same = (np.sort(picks, -1) == np.sort(ranked[..., :USED], -1)).all(-1)
    gap = logit[..., USED - 1] - logit[..., USED]
    order = (picks == ranked[..., :USED]).all(-1)
    print(f"{name}: {picks.shape[0]} positions, {picks.shape[1]} layers; the GPU's ten are the CPU's best ten at {same.mean():.4%} of (position, layer),"
          f" in the same order at {order.mean():.4%}; where not, the CPU's gap between its tenth and eleventh: {np.median(gap[~same]) if (~same).any() else 0:.2e} (median)")
    sh = s["share"]
    print(f"  softmax shares by rank (mean): 1st {sh[..., 0].mean():.4f}, 10th {sh[..., 9].mean():.4f}, 11th {sh[..., 10].mean():.4f}, 20th {sh[..., 19].mean():.4f},"
          f" 32nd {sh[..., 31].mean():.4f}, 64th {sh[..., 63].mean():.4f}; the ten hold {sh[..., :10].sum(-1).mean():.3f}, ranks 11 to 20 {sh[..., 10:20].sum(-1).mean():.3f}, 21 to 64 {sh[..., 20:64].sum(-1).mean():.3f}")


# ---- the holdings: lab/qkeep.py's `engine`, with hooks


class Holdings:
    """VRAM and RAM as qkeep.engine makes them, a call of the store a layer. `ask(t, l)` returns the layer's misses."""

    def __init__(self, picks, warm, prompt, half=400, moves=2, ram=RAM, vram=VRAM):
        layers, n = picks.shape[1], picks.shape[1] * E
        self.picks, self.prompt, self.moves, self.layers, self.n = picks, prompt, moves, layers, n
        hot, last = np.zeros(n, bool), np.zeros(n, np.int64)
        hot[np.argsort(-np.bincount(warm.ravel(), minlength=n), kind="stable")[:vram]] = True
        np.maximum.at(last, warm.ravel(), np.arange(1, warm.size + 1))
        recent = np.flatnonzero(~hot & (last > 0))
        recent = recent[np.argsort(last[recent])]
        self.store, self.hot, self.lately, self.rows = qkeep.Store(n, ram), hot, np.zeros(n), np.arange(layers)
        for part in (np.flatnonzero(hot), recent[max(0, len(recent) - ram):]):
            for s in range(0, len(part), 16):
                self.store.ask(part[s:s + 16])
        if half:
            self.store.keep_by_worth(half)

    def held(self, ids):
        return self.hot[ids] | (self.store.slot_of[ids] >= 0)

    def begin(self, t):
        if t == self.prompt:  # the prompt's batch trades each layer's most picked into VRAM (tiers.rs's bulk)
            picks, hot, store = self.picks, self.hot, self.store
            self.lately = np.bincount(picks[:t].ravel(), minlength=self.n).astype(float)
            lately = self.lately
            for l in range(self.layers):
                layer = np.arange(l * E, (l + 1) * E)
                ups, downs = layer[~hot[layer] & (lately[layer] > 0)], layer[hot[layer]]
                ups, downs = ups[np.argsort(-lately[ups], kind="stable")], downs[np.argsort(lately[downs], kind="stable")]
                k = min(len(ups), len(downs))
                k = int((lately[ups[:k]] - lately[downs[:k]] > LEAD).sum())
                hot[downs[:k]], hot[ups[:k]] = False, True
                for x in ups[:k][store.slot_of[ups[:k]] >= 0].tolist():
                    store.give(x)

    def ask(self, t, l):
        r = self.picks[t, l]
        return self.store.ask(r[~self.hot[r]])

    def end(self, t):
        """The token's moves; returns the experts they take out of VRAM, which the engine reads back into RAM."""
        left = []
        if t >= self.prompt:
            store, hot, lately, layers, rows = self.store, self.hot, self.lately, self.layers, self.rows
            if t % HALF == 0:
                lately *= 0.5
            lately[self.picks[t].ravel()] += 1
            up, down = np.where(store.slot_of >= 0, lately, -1.0).reshape(layers, E), np.where(hot, lately, np.inf).reshape(layers, E)
            iu, idn = up.argmax(1), down.argmin(1)
            lead = up[rows, iu] - down[rows, idn]
            for l in np.argsort(-lead, kind="stable")[:self.moves]:
                if lead[l] > LEAD:
                    hot[l * E + idn[l]], hot[l * E + iu[l]] = False, True
                    store.give(l * E + iu[l])
                    left.append(l * E + idn[l])
        return left

    def after(self, t, left):
        for x in left:
            self.store.fill(x, True)
        self.store.token()


# ---- the signal: of the experts a layer ranks just below its ten, how many are picked soon, and of the misses, how
# many were ranked so before


def following(picks, ranked):
    """nxt[t, l, k]: in how many tokens the expert at rank k of (t, l) is next picked at layer l (10**9: not in the text)."""
    T, L, K = ranked.shape
    nxt = np.empty((T, L, K), np.int64)
    for l in range(L):
        at = np.full(E, 10**9, np.int64)
        table = np.empty((T, E), np.int64)  # table[t, e]: the first token after t that picks e
        for t in range(T - 1, -1, -1):
            table[t] = at
            at[picks[t, l] - l * E] = t
        nxt[:, l] = np.take_along_axis(table, ranked[:, l] - l * E, 1) - np.arange(T)[:, None]
    return nxt


def signal(name, s, warm, prompt=PROMPT, depth=8):
    picks, ranked = s["picks"], s["ranked"]
    T, L, K = ranked.shape
    h = Holdings(picks, warm, prompt)
    nxt = following(picks, ranked)
    bands = [(10, 12), (12, 15), (15, 20), (20, 32), (32, 64)]
    windows = (1, 2, 8, 32, 128)
    cand = {b: np.zeros(len(windows)) for b in bands}
    cand_n = {b: 0 for b in bands}
    held_n = {b: 0 for b in bands}
    total_n = {b: 0 for b in bands}
    miss_rank = np.zeros(K + 1)  # of the misses: the best rank their expert had in the last `depth` tokens, unheld then (K: not among the best K)
    miss_lead = np.zeros(depth + 1)
    misses = 0
    ring = np.full((depth + 1, L * E), K, np.int64)  # of the last tokens: each expert's rank at its layer if unheld after the token, else K
    for t in range(T):
        h.begin(t)
        if t >= prompt + 1:
            for l in range(L):
                r = picks[t, l]
                out = r[~h.held(r)]
                misses += len(out)
                if len(out):
                    backs = [b for b in range(1, depth + 1) if t - b >= prompt]
                    seen = ring[[(t - b) % (depth + 1) for b in backs]][:, out]  # [back][miss]
                    best = seen.min(0)
                    np.add.at(miss_rank, best, 1)
                    lead = np.array(backs)[seen.argmin(0)]
                    np.add.at(miss_lead, lead[best < K], 1)
        for l in range(L):
            h.ask(t, l)
        h.after(t, h.end(t))
        held_now = h.held(ranked[t])  # [L][K], after the token
        slot = ring[t % (depth + 1)]
        slot[:] = K
        slot[ranked[t].ravel()] = np.where(held_now, K, np.broadcast_to(np.arange(K), (L, K))).ravel()
        if t >= prompt:
            for b in bands:
                sel = ~held_now[:, b[0]:b[1]]
                total_n[b] += sel.size
                held_n[b] += sel.size - sel.sum()
                cand_n[b] += sel.sum()
                for i, w in enumerate(windows):
                    cand[b][i] += (sel & (nxt[t, :, b[0]:b[1]] <= w)).sum()
    written = T - prompt - 1
    print(f"{name}: {written} written tokens after a prompt of {prompt}; misses a token {misses / written:.2f}")
    print("  experts ranked just below the ten, after their token: held, and of those not held, picked at their layer within ... tokens")
    print("    ranks     held   unheld a token   " + "  ".join(f"{w:>5}" for w in windows))
    for b in bands:
        c = max(cand_n[b], 1)
        print(f"    {b[0] + 1:2d} to {b[1]:2d}  {held_n[b] / max(total_n[b], 1):6.1%}  {cand_n[b] / (T - prompt):8.1f}       " + "  ".join(f"{x / c:5.1%}" for x in cand[b]))
    cum = np.cumsum(miss_rank) / max(misses, 1)
    print(f"  of the misses, ranked within the last {depth} tokens (unheld then) among the best ... : "
          + ", ".join(f"{k}: {cum[k - 1]:.1%}" for k in (10, 11, 12, 15, 20, 32, 64)) + f"; never among the 64: {miss_rank[K] / max(misses, 1):.1%}")
    print("  of those ranked so (best 64), how many tokens before: " + ", ".join(f"{d}: {miss_lead[d] / max(miss_lead[1:].sum(), 1):.0%}" for d in range(1, depth + 1)))


# ---- the replay with reads ahead


class Drive:
    """The drive's idle time as a queue of reads ahead: each layer's share of BASE delivers experts at `rate` ms each."""

    def __init__(self, rate, layers, stale, newest=False):
        self.rate, self.window, self.stale, self.newest = rate, BASE / layers, stale, newest
        self.queue, self.credit = deque(), 0.0

    def serve(self, t, held, room):
        """The layer's idle window: experts delivered, as (expert, token asked). `room` the time taken by other reads
        (a move's read-back) is first."""
        self.credit += self.window - room
        done, dropped = [], []
        while self.queue and self.credit >= self.rate:
            x, at = self.queue.pop() if self.newest else self.queue.popleft()
            if t - at > self.stale or held(x):
                dropped.append(x)
                continue
            self.credit -= self.rate
            done.append((x, at))
        if not self.queue:
            self.credit = min(self.credit, 0.0)  # idle time is not saved up
        return done, dropped


class Ranks:
    """Read ahead, after a layer's router, the experts it ranks `first` to `last` (1 is the best) that memory lacks; with
    `gap`, only those whose logit is within `gap` of the tenth's."""

    def __init__(self, s, first=11, last=20, gap=None):
        self.ranked, self.logit, self.first, self.last, self.gap = s["ranked"], s["logit"], first, last, gap

    def __call__(self, t, l):
        row = self.ranked[t, l, self.first - 1:self.last]
        if self.gap is not None:
            row = row[self.logit[t, l, self.first - 1:self.last] >= self.logit[t, l, USED - 1] - self.gap]
        return row


class Known(Ranks):
    """`Ranks`, of those only the experts the text has used lately: a count of uses (fading to half in 400 tokens, the
    keep rule's own) of at least `level`."""

    def __init__(self, s, first=11, last=20, level=0.5):
        super().__init__(s, first, last)
        self.level, self.store = level, None  # the replay gives the store

    def __call__(self, t, l):
        row = super().__call__(t, l)
        return row[self.store.count[row] >= self.level]


class Lasting:
    """A runner-up's share of the softmax, kept for every expert and fading to half in `half` tokens; read ahead when
    it passes `level` and memory lacks the expert."""

    def __init__(self, s, half=8.0, level=0.01, deep=32):
        self.ranked, self.share, self.fade, self.level, self.deep = s["ranked"], s["share"], 0.5 ** (1 / half), level, deep
        self.score = np.zeros(s["picks"].shape[1] * E)
        self.t = -1

    def __call__(self, t, l):
        if t != self.t:
            self.score *= self.fade ** (t - self.t if self.t >= 0 else 1)
            self.t = t
        row, sh = self.ranked[t, l, USED:self.deep], self.share[t, l, USED:self.deep]
        self.score[row] += sh
        return row[self.score[row] >= self.level]


class Future:
    """Knows the next `ahead` tokens: reads ahead the experts layer l picks then (no engine has this)."""

    def __init__(self, s, ahead=1):
        self.picks, self.ahead = s["picks"], ahead

    def __call__(self, t, l):
        return self.picks[t + 1:t + 1 + self.ahead, l].ravel()


def replay(s, warm, predictor=None, rate=0.476, stale=1, cost=0.0, prompt=PROMPT, newest=False, worth=None, ram=RAM, vram=VRAM, entry=0, pool=0):
    """Per written token: misses (reads waited for), reads ahead made, picks they served (caught), reads ahead RAM let go
    unused, the wait in ms; and the tokens between a caught expert's read ahead being asked and its pick."""
    picks = s["picks"]
    T, L = picks.shape[:2]
    h = Holdings(picks, warm, prompt, ram=ram - pool, vram=vram)
    drive = Drive(rate, L, stale, newest)
    store = h.store
    if hasattr(predictor, "store"):
        predictor.store = store
    came = np.full(h.n, -1, np.int64)  # an expert in RAM by a read ahead not yet picked: the token it was asked at
    queued = np.zeros(h.n, bool)
    # With `pool`, reads ahead live in a room of their own, carved out of RAM, oldest out first; a pick of one of them
    # takes it into the store as a read would, without the wait.
    inpool, fifo, npool = np.zeros(h.n, bool), deque(), 0
    out = np.zeros((T - prompt, 6))
    leads = []
    room = 0.0
    for t in range(T):
        h.begin(t)
        written = t >= prompt
        row = out[t - prompt] if written else None
        for l in range(L):
            if written and predictor is not None:
                held = lambda x: bool(h.hot[x] or store.slot_of[x] >= 0 or inpool[x])
                done, dropped = drive.serve(t, held, room if l == 0 else 0.0)
                queued[dropped] = False
                for x, at in done:
                    queued[x] = False
                    if pool:
                        while npool >= pool:
                            y = fifo.popleft()
                            if inpool[y]:
                                inpool[y], came[y] = False, -1
                                row[3] += 1
                                npool -= 1
                        inpool[x] = True
                        fifo.append(x)
                        npool += 1
                    else:
                        victim = store.owner[store.least()]
                        store.fill(x, True)
                        store.last[x] -= entry  # `entry`: it enters as unused for that many tokens (0: as a read-back does)
                        if victim >= 0 and came[victim] >= 0:
                            row[3] += 1
                            came[victim] = -1
                    came[x] = at
                    row[1] += 1
                if pool:
                    fifo = deque(y for y in fifo if inpool[y]) if len(fifo) > 2 * pool else fifo
            r = picks[t, l]
            need = r[~h.hot[r]]
            pooled = 0
            if written:
                ok = (store.slot_of[need] >= 0) | inpool[need]
                got = need[ok & (came[need] >= 0)]
                row[2] += len(got)
                leads.extend((t - came[got]).tolist())
                came[got] = -1
                pooled = int(inpool[need].sum())
                inpool[need] = False
                npool -= pooled
            before = store.slot_of >= 0
            n = store.ask(need) - pooled
            gone = np.flatnonzero(before & (store.slot_of < 0))
            if written:
                for g in gone.tolist():
                    if came[g] >= 0:
                        row[3] += 1
                        came[g] = -1
                row[0] += n
                if n:
                    row[4] += FIXED + EACH * n + (cost if drive.queue else 0.0)
                if predictor is not None:
                    for x in np.asarray(predictor(t, l)).tolist():
                        if not (h.hot[x] or store.slot_of[x] >= 0 or queued[x] or inpool[x]):
                            queued[x] = True
                            drive.queue.append((x, t))
            if worth is not None:
                worth(t, l, store)
        left = h.end(t)
        h.after(t, left)
        room = len(left) * drive.rate
        if written:
            gone = np.flatnonzero((came >= 0) & (store.slot_of < 0) & ~inpool)  # let go by a move's read-back
            row[3] += len(gone)
            came[gone] = -1
            # what a read ahead left in the queue at its deadline is forgotten: clear the marks of those dropped
            keep = deque((x, at) for x, at in drive.queue if t + 1 - at <= stale)
            for x, at in drive.queue:
                if t + 1 - at > stale:
                    queued[x] = False
            drive.queue = keep
            row[5] = len(keep)
    return out, np.array(leads)


def report(label, out, leads):
    m, ahead, caught, lost, wait = out[:, :5].mean(0)
    tok = BASE + wait
    q = np.percentile(leads, [25, 50, 75]) if len(leads) else [0, 0, 0]
    per = ahead / caught if caught else float("inf")
    print(f"  {label:44} {m:6.2f} {ahead:7.1f} {caught:7.2f} {per:6.1f} {lost:6.1f} {wait:7.2f} {1000 / tok:6.2f}   {q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f}", flush=True)
    return m, wait


def header():
    print(f"  {'':44} {'misses':>6} {'ahead':>7} {'caught':>7} {'reads':>6} {'lost':>6} {'wait':>7} {'tok/s':>6}   tokens before")
    print(f"  {'':44} {'a tok':>6} {'a tok':>7} {'a tok':>7} {'a one':>6} {'a tok':>6} {'ms':>7} {'':>6}   a catch (quartiles)")


class Worth:
    """Scores as worth: an expert the router ranks `first` to `last` at a layer counts `weight` of a use in what RAM
    keeps (the count that fades in 400 tokens); with `fresh`, also as used now (its time unused starts again)."""

    def __init__(self, s, first=11, last=20, weight=0.5, fresh=False):
        self.ranked, self.first, self.last, self.weight, self.fresh = s["ranked"], first, last, weight, fresh

    def __call__(self, t, l, store):
        row = self.ranked[t, l, self.first - 1:self.last]
        store.count[row] += self.weight
        if self.fresh:
            store.last[row] = store.t


ROWS = {
    "none": lambda s: None,
    "11-12": lambda s: Ranks(s, 11, 12),
    "11-15": lambda s: Ranks(s, 11, 15),
    "11-20": lambda s: Ranks(s, 11, 20),
    "11-32": lambda s: Ranks(s, 11, 32),
    "gap0.1": lambda s: Ranks(s, 11, 64, 0.1),
    "gap0.3": lambda s: Ranks(s, 11, 64, 0.3),
    "known11-20": lambda s: Known(s, 11, 20, 0.5),
    "known11-32": lambda s: Known(s, 11, 32, 0.5),
    "known11-32x1": lambda s: Known(s, 11, 32, 1.0),
    "last8": lambda s: Lasting(s, 8, 0.01),
    "last32": lambda s: Lasting(s, 32, 0.02),
    "future1": lambda s: Future(s, 1),
    "future4": lambda s: Future(s, 4),
}


def run_rows(name, s, warm, rows, rate=0.476, cost=0.0, stale=1, newest=False, entry=0, pool=0):
    prompt = first(name)
    where = f"a room of {pool} experts of their own out of RAM's {RAM}" if pool else f"RAM, entering as unused for {entry} tokens"
    print(f"{name}: {s['picks'].shape[0] - prompt} tokens written after a prompt of {prompt}; a read ahead {rate} ms of the drive's idle time,"
          f" kept {stale} token{'s' if stale > 1 else ''} in the queue{', newest first' if newest else ''}, into {where};"
          f" {cost} ms for a waited read beside reads ahead; a token {BASE} ms + the wait")
    header()
    for key in rows:
        # ROW, WORTH, or ROW+WORTH: a predictor, a rule of worth, or both
        ahead, _, more = key.partition("+")
        rule = more or ahead
        w = WORTH[rule](s) if rule in WORTH else None
        out, leads = replay(s, warm, ROWS[ahead](s) if ahead in ROWS else None, rate, stale, cost, prompt, newest=newest, worth=w, entry=entry, pool=pool)
        report(key, out, leads)


WORTH = {
    "w11-20x0.25": lambda s: Worth(s, 11, 20, 0.25),
    "w11-20x0.5": lambda s: Worth(s, 11, 20, 0.5),
    "w11-20x1": lambda s: Worth(s, 11, 20, 1.0),
    "w11-32x0.25": lambda s: Worth(s, 11, 32, 0.25),
    "w11-12x1": lambda s: Worth(s, 11, 12, 1.0),
    "w11-20x0.5fresh": lambda s: Worth(s, 11, 20, 0.5, True),
}


def first(name):
    """The prompt's length: the reply's own 1,354 tokens; of the other texts their first 1,000, as lab/qkeep.py has them."""
    return 1354 if name.startswith("reply") else PROMPT


def bounds(name, s, warm):
    """lab/qkeep.py's replay of the same picks: the keep rule (uses fading in 400 against the time unused, VRAM's leavers
    read back) and the rule that knows the future, beside this file's holdings (the store's way)."""
    ids, prompt = s["picks"], first(name)
    best = qkeep.replay(ids, prompt, qkeep.BEST, warm, back=True)[:, 0].mean()
    future = qkeep.replay(ids, prompt, lambda n, size, flat: qkeep.Furthest(n, size, flat), warm, back=True)[:, 0].mean()
    here = replay(s, warm, None, prompt=prompt)[0][:, 0].mean()
    print(f"{name}: reads a token written after a prompt of {prompt}: this file's holdings {here:.2f};"
          f" lab/qkeep.py's replay: the keep rule {best:.2f}, the rule that knows the future {future:.2f}", flush=True)


def _checks():
    rng = np.random.default_rng(1)
    T, L, K = 60, 2, 64
    logit = np.sort(rng.normal(size=(T, L, K)).astype(np.float32), -1)[..., ::-1]
    ids = np.stack([np.stack([rng.permutation(E)[:K] for _ in range(L)]) for _ in range(T)]).astype(np.int64)
    base = (np.arange(L) * E)[None, :, None]
    s = dict(picks=ids[..., :USED] + base, ranked=ids + base, logit=logit, share=np.exp(logit - 6.0))
    warm = s["picks"][:10]
    global PROMPT
    keep = PROMPT
    PROMPT = 20
    none, _ = replay(s, warm, None, prompt=20, ram=60, vram=20)
    future, leads = replay(s, warm, Future(s, 1), rate=1e-6, prompt=20, ram=60, vram=20)
    # With every next token's picks read ahead and time enough, a token waits for nothing but what the first read missed.
    assert future[1:, 0].sum() <= none[1:, 0].sum() and future[:, 1].sum() > 0, (future[:, 0].sum(), none[:, 0].sum())
    PROMPT = keep


if __name__ == "__main__":
    _checks()
    FIXED, EACH = float(os.environ.get("FIXED", FIXED)), float(os.environ.get("EACH", EACH))  # another day's drive
    if len(sys.argv) > 3:
        d, what, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
        warm = warmup()
        for name in names:
            s = scores(d / f"{name}.scores")
            if what == "check":
                check(name, s)
            elif what == "signal":
                signal(name, s, warm, first(name))
            elif what == "bounds":
                bounds(name, s, warm)
            elif what == "ram":  # what more RAM would read: a GB is 360 experts
                v = [replay(s, warm, None, prompt=first(name), ram=ram)[0][:, :5].mean(0)[[0, 4]] for ram in (7201, 8642, 9362, 10082)]
                print(f"{name}: misses a token; the wait, ms; at RAM of 20, 24, 26, 28 GB: " + ", ".join(f"{m:.2f}; {w:.2f}" for m, w in v), flush=True)
            elif what == "replay":
                rows = sys.argv[4].split(",") if len(sys.argv) > 4 else list(ROWS)
                rate = float(os.environ.get("RATE", 0.476))
                run_rows(name, s, warm, rows, rate, float(os.environ.get("COST", 0.0)), int(os.environ.get("STALE", 1)), bool(os.environ.get("NEWEST")), int(os.environ.get("ENTRY", 0)), int(os.environ.get("POOL", 0)))
