"""What the drive reads behind a written token in the default mode (never waiting) on Qwen3.8-Flash-Next, how much of
it is wasted, and what a faster token leaves the drive: by replay of recorded routing. Counts, and where asked a
clock of the drive; no model, no rig.

    python lab/qdrive.py                                            the self-check alone
    python lab/qdrive.py C today [vram=N] [NAME ...]                drive MB a written token, the share stood in for, the fate of each read behind
    python lab/qdrive.py C speed [vram=N] [gbs=G] [NAME ...]        the same with the drive's clock, the token at 33 to 100 tok/s
    python lab/qdrive.py C rules ROW[,ROW] [vram=N] [NAME ...]      rules for which reads behind the token are made (ROW: a key of ROWS)
    python lab/qdrive.py C clocked ROW[,ROW] [tps=R,R] [gbs=G] [modes=wait,stand] [order=line|worth] [vram=N] [NAME ...]   rules under the clock
    python lab/qdrive.py C head [vram=N] [NAME ...]                 VRAM with the drafting head's room given up, all of it or half
    python lab/qdrive.py C why [vram=N] [NAME ...]                  of the reads behind, the share RAM lets go unused, by what was known of each

C is results/cache (lab/qhot.py's sessions). The replay is lab/qstart.py's "the engine today" (a piece of a prompt a layer
at a time, as the batch reads it; a piece of fewer than 256 tokens trades nothing; a written token moves up to 8
experts into VRAM), with RAM kept by worth (store.rs, tiers::Worth: a use counts 1 and fades to half in 400 tokens,
every count starting at zero after the warm-up) and a written token as never waiting makes it (qwen4.rs `cpu_layer`,
qwen4_kernels.rs PICK with the launchers' rule: stand 0, wait 1, wanted 1):

- a pick of an expert VRAM holds is computed there; one RAM holds (or whose read has started) by the CPU;
- a layer's heaviest pick that neither holds is read at the front of the line and waited for;
- every other pick that neither holds is stood in for, and its expert is read into RAM behind the token: held from
  then on as if just used, its count as it was (`Store::prefetch`, `Worth::entered`);
- an expert a move takes out of VRAM goes back into RAM from VRAM's copy, not from the drive (`prefetch_from`).

So what the drive reads a written token is the reads behind plus the reads waited for, 2,764,800 bytes each (an
expert of the IQ4_NL file: three matrices of 921,600). The picks are exact mode's, as in every replay of these
files: what stands in for a pick (the best held expert after the ten) is not known, and its use is not counted.

The clock (`speed`, `clocked`): the drive is one line of reads served at G GB/s, each there 0.4 ms after the drive is
done with it (a read alone took 0.8 to 1.07 ms on this PC); a written token takes 1/R s of its own plus what it waits
for; layer l's picks fall at (l + 0.5)/48 of it and its reads behind are asked for at (l + 1)/48. What a pick of an
expert still on its way does: `wait`, as the engine does (the expert is held from the moment its read starts, the
token waits for it, an untaken read moved to the front); or `stand`, never waiting in time too (it is stood in for
until it arrives, a heaviest waited for as above, and a read no thread has taken when RAM lets its expert go is not
made). A prompt's reading takes seconds: every read on its way has arrived when the next reply starts.
"""
import heapq
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # python -I leaves the script's directory out
import qcoact
import qhot
import qkeep
import qstart
from qhot import Rule, replay

E, USED, LAYERS = qkeep.E, 10, 48
EXPERT = 2_764_800  # bytes of an expert of the IQ4_NL file (store.rs)
MB = EXPERT / 1e6
VRAM = 3108  # the default mode's load line at a context of 131,072 with the adapter merged: "3108 experts in VRAM"
HEAD = 847  # the drafting head's room, in experts (results/drafting.md)
SPEEDS = (33, 40, 50, 60, 70, 80, 90, 100)
WITHIN = (1, 10, 100)


class Clock:
    """The drive and the written tokens' time (module documentation). `onway`: "wait" or "stand"; `order`: "line"
    (first asked, first read) or "worth" (the read of the most worthy expert first, by its count when asked)."""

    def __init__(self, n, tps, gbs, onway="wait", order="line"):
        self.T, self.s, self.lat, self.onway, self.order = 1 / tps, EXPERT / (gbs * 1e9), 0.4e-3, onway, order
        self.arrive, self.inq, self.seq = np.full(n, -np.inf), np.zeros(n, bool), np.zeros(n, np.int64)
        self.q, self.heap, self.valid = deque(), [], 0
        self.free = self.now = 0.0
        self.busy = self.waited = 0.0  # the drive's time at work and the tokens' time waited, s
        self.cancelled = self.onway_picks = self.hurried = self.waits = 0
        self.tokens = 0

    def _pop(self):
        while True:
            seq, i = heapq.heappop(self.heap)[1:] if self.order == "worth" else self.q.popleft()
            if self.inq[i] and self.seq[i] == seq:
                return i

    def run(self, until):
        """The drive takes reads in turn while it can be done with one by `until`."""
        while self.valid and self.free + self.s <= until:
            i = self._pop()
            self.free += self.s
            self.busy += self.s
            self.arrive[i], self.inq[i] = self.free + self.lat, False
            self.valid -= 1

    def push(self, ids, at, keys):
        self.run(at)
        if not self.valid:
            self.free = max(self.free, at)
        for i, k in zip(ids.tolist(), keys.tolist()):
            self.seq[i] += 1
            self.inq[i], self.arrive[i] = True, np.inf
            (heapq.heappush(self.heap, (-k, self.seq[i], i)) if self.order == "worth" else self.q.append((self.seq[i], i)))
            self.valid += 1

    def front(self, i, p):
        """A read at the front of the line at time p (the drive first finishes the one it has); returns when it is there."""
        if self.inq[i]:
            self.inq[i] = False
            self.valid -= 1
        self.free = max(self.free, p) + self.s
        self.busy += self.s
        self.arrive[i] = self.free + self.lat
        return self.arrive[i]

    def drop(self, ids):
        """RAM let these go: a read of one still in the line is not made (`stand`) or is waited for (`wait`, as the store's `empty`)."""
        ids = ids[self.inq[ids]]
        if not len(ids):
            return
        if self.onway == "wait":
            end = max(self.front(i, self.now) for i in ids.tolist())
            self.waited += end - self.now
            self.now = end
            self.waits += len(ids)
        else:
            self.inq[ids] = False
            self.valid -= len(ids)
            self.cancelled += len(ids)

    def drain(self):
        """A prompt is read: everything on its way arrives."""
        while self.valid:
            self.inq[self._pop()] = False
            self.valid -= 1
        self.q.clear()
        self.heap = []
        self.arrive[:] = -np.inf

    def written(self, store, r, at, held, heavy, stand, go):
        """A written token's layers in order (module documentation). Picks of experts on their way: waited for, or (with
        `stand`) marked in `stand`. Returns nothing; the time it took is in `now`."""
        t0, delay, T = self.now, 0.0, self.T
        layer = at // USED
        cut = np.concatenate([[0], np.flatnonzero(np.diff(layer)) + 1, [len(r)]])
        reads = np.zeros(len(r), bool)
        reads[go] = True
        keys = (1 + store.count[r]) ** 2
        for a, b in zip(cut[:-1], cut[1:]):
            l = int(layer[a])
            p = t0 + delay + T * (l + 0.5) / LAYERS
            self.run(p)
            ids = r[a:b]
            way = held[a:b] & (self.arrive[ids] > p)
            if way.any():
                self.onway_picks += int(way.sum())
                if self.onway == "stand":
                    stand[a:b] |= way & ~heavy[a:b]
                    way &= heavy[a:b]
                if way.any():
                    end = max(self.front(i, p) if self.inq[i] else self.arrive[i] for i in ids[way].tolist())
                    self.hurried += int(way.sum())
                    if end > p:
                        delay += end - p
                        self.waits += 1
            miss = ~held[a:b] & heavy[a:b]
            if miss.any():
                end = max(self.front(i, p) for i in ids[miss].tolist())
                delay += end - p
                self.waits += int(miss.sum())
            mine = reads[a:b]
            if mine.any():
                self.push(ids[mine], t0 + delay + T * (l + 1) / LAYERS, keys[a:b][mine])
        self.now = t0 + T + delay
        self.waited += delay
        self.tokens += 1


class NoWait(qstart.Ram):
    """RAM by worth, the default mode's written token (module documentation), and what becomes of every read behind.

    `admit`: which candidates for a read behind are read (None: all, as today): admit(store, t, ids, at) -> mask.
    `penalty`: an expert read behind enters as if last used that many tokens ago; `credit`: with that much added to
    its count. `clock`: a Clock, or None (every read is there at once)."""

    def __init__(self, n, first, picks, kinds, admit=None, penalty=0.0, credit=0.0, clock=None):
        super().__init__(n, first, picks, kinds, layered=True)
        self.admit, self.penalty, self.credit, self.clock, self.started = admit, penalty, credit, clock, False
        w = int((kinds > 0).sum())
        self.stood, self.waited_reads, self.behind = (np.zeros(w, np.int32) for _ in range(3))
        self.pend = np.full(n, -1)  # the written token (counted among written tokens) of a read behind whose expert no pick has used since
        self.fate = {"used": [], "gone": 0}
        self.wasted = []  # (written token, expert) of every read behind that RAM let go unused
        self.now_stood = np.zeros(0, np.int64)

    def fresh(self, t):
        if not self.started and t >= self.first:  # store.rs: keep_by_worth right after the warm-up's loads, every count at zero
            self.started = True
            self.count[:] = 0.0

    def picked(self, ids):
        ids = ids[self.pend[ids] >= 0]
        self.fate["used"] += (self.w - self.pend[ids]).tolist()
        self.pend[ids] = -1

    def gone(self, ids):
        if self.clock:
            self.clock.drop(ids)
        ids = ids[self.pend[ids] >= 0]
        self.fate["gone"] += len(ids)
        self.wasted += list(zip(self.pend[ids].tolist(), ids.tolist()))
        self.pend[ids] = -1

    def left(self, t, gone):
        self.gone(gone)

    def drop(self, cands, key, k):
        k = min(k, len(cands))
        if k > 0:
            gone = cands[np.argpartition(key, k - 1)[:k]]
            self.gone(gone)
            self.ram[gone] = False
            self.held -= k
        return k

    def leave(self, ids):  # into VRAM by a move: a pick of its token, or a piece's
        self.picked(ids[self.ram[ids]])
        super().leave(ids)

    def piece(self, t0, rows, hot):
        self.fresh(t0)
        if self.clock:
            self.clock.drain()
        ids = np.unique(rows)
        self.picked(ids[~hot[ids] & self.ram[ids]])
        return super().piece(t0, rows, hot)

    def token(self, t, r, at):
        self.fresh(t)
        i = t - self.first
        if i < 0 or self.kinds[i] == 0:  # read: routed exactly, every miss read and waited for
            if i >= 0 and self.clock:
                self.clock.drain()
            self.picked(r[self.ram[r]])
            return super().token(t, r, at)
        held, heavy = self.ram[r], at % USED == 0
        stand = ~held & ~heavy
        new = np.flatnonzero(stand)
        go = new[self.admit(self, t, r[new], at[new])] if self.admit else new
        if self.clock:
            self.clock.written(self, r, at, held, heavy, stand, go)
        use = ~stand
        self.picked(r[use & held])
        self.use(t, r[use], at[use], None)
        wait, ids = r[~held & heavy], r[go]
        self.ram[wait] = True
        self.ram[ids], self.last[ids] = True, t + at[go] / 480 - self.penalty  # held as if just used, its count as it was
        self.count[ids] += self.credit  # use() has faded every count to this token
        self.held += len(wait) + len(ids)
        self.pend[ids] = self.w
        self.now_stood = r[stand]
        self.room(t, r, False)
        self.stood[self.w], self.waited_reads[self.w], self.behind[self.w] = int(stand.sum()), len(wait), len(ids)
        self.w += 1
        out = ~held & heavy
        out[go] = True
        return out


class Moves(Rule):
    """The engine's rule for VRAM (lab/qcoact.py TODAY), whose step moves only experts its token computed: never one
    it stood in for (`trade`'s `up` is the routed picks that RAM holds)."""

    def __init__(self, store):
        super().__init__(**qcoact.TODAY)
        self.store = store

    def cands(self, picked, hot, ram):
        c = super().cands(picked, hot, ram)
        return c[~np.isin(c, self.store.now_stood)]


def run(S, name, warm, vram=VRAM, **kw):
    picks, kinds = S[name]
    store = NoWait(E * LAYERS, len(warm), picks, kinds, **kw)
    served, _, _ = replay(picks, kinds, Moves(store), warm, 8, lambda n: store, vram)
    store.served = served[kinds > 0]
    left = int((store.pend >= 0).sum())
    store.fate["left"] = left
    return store


def stats(stores):
    """A group's written tokens together: picks by place (%), and per written token the reads and the drive's MB."""
    w = sum(s.w for s in stores)
    cat = lambda f: np.concatenate([f(s) for s in stores])
    vram, stood, waited = (100 * cat(f).sum() / (480 * w) for f in (lambda s: s.served, lambda s: s.stood, lambda s: s.waited_reads))
    behind, ssd = cat(lambda s: s.behind).sum() / w, cat(lambda s: s.waited_reads).sum() / w
    reads = behind + ssd
    used = np.array(sum((s.fate["used"] for s in stores), []))
    gone, left = sum(s.fate["gone"] for s in stores), sum(s.fate["left"] for s in stores)
    total = max(len(used) + gone + left, 1)
    return dict(w=w, vram=vram, ram=100 - vram - stood - waited, stood=stood, ssd=waited, behind=behind, waited=ssd, reads=reads, mb=reads * MB,
                within=[100 * (used <= x).sum() / total for x in WITHIN], later=100 * (used > WITHIN[-1]).sum() / total, gone=100 * gone / total, left=100 * left / total)


def replies(store, kinds):
    """Each reply's share of picks stood in for (%) and drive MB a written token."""
    out, w = [], 0
    for a, b in qhot.turns(kinds):
        n = b - a
        out.append((n, 100 * store.stood[w:w + n].sum() / (480 * n), MB * (store.behind[w:w + n].sum() + store.waited_reads[w:w + n].sum()) / n))
        w += n
    return out


# ---- rules for what is read behind the token

def faded(store, t, ids):
    return store.count[ids] * store.fade ** max(t - store.t, 0)


class Again:
    """Read behind only what something says will be used: an expert with a faded count of at least `count`, a pick
    ranked before `rank` among the layer's ten, or one stood in for already within the last `within` written tokens.
    `worth`: h: or one whose worth after h tokens unused would be above that of RAM's least worthy after h more; with
    `keep`, above that of RAM's expert that would leave h tokens from now (the 27h-th least worthy then: RAM lets go
    about 27 experts a written token)."""

    def __init__(self, count=np.inf, rank=0, within=0, worth=None, keep=False):
        self.c, self.k, self.wn, self.h, self.keep = count, rank, within, worth, keep
        self.seen = None

    def __call__(self, store, t, ids, at):
        if self.seen is None:
            self.seen = np.full(len(store.ram), -10**9)
        ok = (faded(store, t, ids) >= self.c) | (at % USED < self.k) | (store.w - self.seen[ids] <= self.wn)
        if self.h is not None:
            h = self.h
            held = np.flatnonzero(store.ram)
            f = store.fade ** (max(t - store.t, 0) + h)
            then = np.log2(1 + store.count[held] * f) - 0.5 * np.log2(2 + t - store.last[held] + h)
            least = np.partition(then, min(27 * h, len(then) - 1))[min(27 * h, len(then) - 1)] if self.keep else then.min()
            ok |= np.log2(1 + store.count[ids] * f) - 0.5 * np.log2(2 + h) > least
        self.seen[ids[~ok]] = store.w
        return ok


class Wanted:
    """The engine's --wanted W: an expert is read the W-th time it is stood in for (wants counted until it is read)."""

    def __init__(self, w=2):
        self.n, self.wants = w, None

    def __call__(self, store, t, ids, at):
        if self.wants is None:
            self.wants = np.zeros(len(store.ram), np.int32)
        self.wants[ids] += 1
        ok = self.wants[ids] >= self.n
        self.wants[ids[ok]] = 0
        return ok


class Skip:
    """Knows the future: skips the reads behind that the run named `wasted` read and RAM let go unused."""

    def __init__(self, wasted):
        self.keys = {w * (E * LAYERS) + i for w, i in wasted}

    def __call__(self, store, t, ids, at):
        return np.array([store.w * (E * LAYERS) + i not in self.keys for i in ids.tolist()], bool)


class Note:
    """Today's rule (every candidate read), noting what was known of each read when it was asked for: the written
    token, the expert, its place among its layer's ten, its faded count, the tokens since its last use or read, the
    written tokens since it was last stood in for, the kind of the token."""

    def __init__(self):
        self.rows, self.seen = [], None

    def __call__(self, store, t, ids, at):
        if self.seen is None:
            self.seen = np.full(len(store.ram), -10**9)
        kind = int(store.kinds[t - store.first])
        for i, a, c, g, b in zip(ids.tolist(), (at % USED).tolist(), faded(store, t, ids).tolist(), (t - store.last[ids]).tolist(), (store.w - self.seen[ids]).tolist()):
            self.rows.append((store.w, i, a, c, g, b, kind))
        self.seen[ids] = store.w
        return np.ones(len(ids), bool)


def auc(score, bad):
    """The chance that a read RAM let go unused scores below one that was used (ties count half)."""
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):  # ties: the mean rank
        m = score == v
        ranks[m] = ranks[m].mean()
    n1, n0 = int((~bad).sum()), int(bad.sum())
    return (ranks[~bad].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def why(S, warm, names, vram):
    """Of every read behind under today's rule: the share RAM let go unused, by what was known when it was asked for."""
    for label, group in GROUPS.items():
        group = [k for k in group if k in names]
        if not group:
            continue
        rows, bad = [], []
        for k in group:
            note = Note()
            store = run(S, k, warm, vram, admit=note)
            wasted = {w * (E * LAYERS) + i for w, i in store.wasted}
            rows += note.rows
            bad += [w * (E * LAYERS) + i in wasted for w, i, *_ in note.rows]
        x, bad = np.array(rows, float), np.array(bad)
        print(f"{label} ({', '.join(group)}): {len(x)} reads behind, {100 * bad.mean():.1f}% let go unused. The share let go unused (%), and of the reads (%), by:")
        for name, col, edges in (("its place among the ten", 2, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), ("its faded count", 3, [0, 0.01, 0.1, 0.3, 0.6, 1, 2, 4, 1e9]),
                                 ("tokens since its last use or read", 4, [0, 2, 10, 50, 200, 800, 3200, 1e8, 1e12]), ("written tokens since it was last stood in for", 5, [0, 2, 10, 50, 200, 1000, 1e8, 1e12]),
                                 ("the token's kind (thinking, answer, call)", 6, [1, 2, 3, 4])):
            v = x[:, col]
            cells = []
            for a, b in zip(edges[:-1], edges[1:]):
                m = (v >= a) & (v < b)
                if m.any():
                    cells.append(f"[{a:g},{b:g}) {100 * bad[m].mean():.0f} ({100 * m.mean():.0f})")
            print(f"  {name}, AUC {auc(-v if col in (2, 4, 5) else v, bad):.3f}: " + "; ".join(cells), flush=True)


ROWS = {  # (label, keyword arguments of NoWait; "admit" a factory)
    "today": ("the engine today: every pick stood in for is read behind", {}),
    "wanted2": ("read the second time it is stood in for (--wanted 2)", dict(admit=lambda: Wanted(2))),
    "oracle": ("knows the future: no read whose expert RAM lets go unused", "oracle"),
    "age25": ("read behind, enters as if unused for 25 tokens", dict(penalty=25.0)),
    "age100": ("read behind, enters as if unused for 100 tokens", dict(penalty=100.0)),
    "count0.1": ("read if its faded count is 0.1 or more, or it was stood in for within 64 tokens", dict(admit=lambda: Again(count=0.1, within=64))),
    "count0.1only": ("read if its faded count is 0.1 or more", dict(admit=lambda: Again(count=0.1))),
    "count0.5": ("read if its faded count is 0.5 or more, or it was stood in for within 64 tokens", dict(admit=lambda: Again(count=0.5, within=64))),
    "count1": ("read if its faded count is 1 or more, or it was stood in for within 64 tokens", dict(admit=lambda: Again(count=1.0, within=64))),
    "count2": ("read if its faded count is 2 or more, or it was stood in for within 64 tokens", dict(admit=lambda: Again(count=2.0, within=64))),
    "count1w16": ("read if its faded count is 1 or more, or it was stood in for within 16 tokens", dict(admit=lambda: Again(count=1.0, within=16))),
    "count1w256": ("read if its faded count is 1 or more, or it was stood in for within 256 tokens", dict(admit=lambda: Again(count=1.0, within=256))),
    "rank5": ("read if it was among the layer's five heaviest, or stood in for within 64 tokens", dict(admit=lambda: Again(rank=5, within=64))),
    "worth25": ("read if its worth 25 tokens on beats RAM's least worthy's then", dict(admit=lambda: Again(worth=25))),
    "worth100": ("read if its worth 100 tokens on beats RAM's least worthy's then", dict(admit=lambda: Again(worth=100))),
    "worth400": ("read if its worth 400 tokens on beats RAM's least worthy's then", dict(admit=lambda: Again(worth=400))),
    "w100within64": ("worth 100 tokens on, or stood in for within 64 tokens", dict(admit=lambda: Again(worth=100, within=64))),
    "keep10": ("read if it would outlast the expert that leaves 10 tokens from now", dict(admit=lambda: Again(worth=10, keep=True))),
    "keep40": ("read if it would outlast the expert that leaves 40 tokens from now", dict(admit=lambda: Again(worth=40, keep=True))),
    "keep100": ("read if it would outlast the expert that leaves 100 tokens from now", dict(admit=lambda: Again(worth=100, keep=True))),
    "credit1": ("read behind, enters with a use counted", dict(credit=1.0)),
    "credit0.5": ("read behind, enters with half a use counted", dict(credit=0.5)),
    "credit2": ("read behind, enters with two uses counted", dict(credit=2.0)),
    "credit4": ("read behind, enters with four uses counted", dict(credit=4.0)),
    **{f"c{c:g}count{k:g}" + ("" if w == 64 else f"w{w}"): (f"enters with {c:g} uses; read if its count is {k:g} or more, or stood in for within {w}", dict(credit=c, admit=lambda k=k, w=w: Again(count=k, within=w)))
       for c in (1.0, 2.0) for k in (0.1, 0.3, 0.5, 1.0, 2.0, 4.0) for w in (16, 64, 256, 10**9)},
    **{f"c{c:g}count{k:g}rank{r}": (f"enters with {c:g} uses; read if its count is {k:g} or more, among the {r} heaviest, or stood in for within 64", dict(credit=c, admit=lambda k=k, r=r: Again(count=k, rank=r, within=64)))
       for c in (1.0, 2.0) for k in (1.0, 2.0) for r in (2, 3, 5)},
}
GROUPS = {"the two real sessions": ("real1", "real2"), "held-read, qa, chat": ("held-read", "qa", "chat"), "the five tuning sessions": qhot.TUNE}


def make(S, name, warm, row, vram, clock=None):
    label, kw = ROWS[row]
    if kw == "oracle":
        base = run(S, name, warm, vram, clock=clock() if clock else None)
        kw = dict(admit=lambda: Skip(base.wasted))
    kw = {k: (v() if k == "admit" else v) for k, v in kw.items()}
    return run(S, name, warm, vram, clock=clock() if clock else None, **kw)


def header():
    print(f"  {'':62}{'VRAM':>6}{'RAM':>6}{'stood':>7}{'SSD':>6} | {'behind':>7}{'waited':>7}{'MB':>7} | picked again within {WITHIN} written tokens, later; RAM let go unused; unused at the end, %")


def line(label, st):
    print(f"  {label[:62]:62}{st['vram']:6.1f}{st['ram']:6.1f}{st['stood']:7.2f}{st['ssd']:6.2f} | {st['behind']:7.2f}{st['waited']:7.2f}{st['mb']:7.1f} | "
          + " ".join(f"{x:5.1f}" for x in st["within"]) + f" {st['later']:5.1f}; {st['gone']:5.1f}; {st['left']:5.1f}", flush=True)


def today(S, warm, names, vram):
    print(f"VRAM {vram} experts, RAM {qkeep.RAM}. Per written token: the picks served by VRAM and RAM, stood in for, read and waited for (%); experts read behind and waited for; drive MB")
    for label, group in GROUPS.items():
        group = [k for k in group if k in names]
        if not group:
            continue
        stores = [run(S, k, warm, vram) for k in group]
        print(f"{label} ({', '.join(group)}), {sum(s.w for s in stores)} written tokens:")
        header()
        line("the engine today", stats(stores))
        rows = sorted(sum((replies(s, S[k][1]) for s, k in zip(stores, group)), []), key=lambda x: x[1])
        rows = [x for x in rows if x[0] >= 50]
        if rows:
            q = lambda j, f: np.percentile([x[j] for x in rows], f)
            print(f"  replies of 50 tokens or more ({len(rows)}): stood in for, % (min, quartiles, max) " + " ".join(f"{q(1, f):.1f}" for f in (0, 25, 50, 75, 100))
                  + "; drive MB a token " + " ".join(f"{q(2, f):.0f}" for f in (0, 25, 50, 75, 100)), flush=True)


def rules(S, warm, rows, names, vram):
    print(f"VRAM {vram} experts, RAM {qkeep.RAM}, no clock (every read there at once)")
    for label, group in GROUPS.items():
        group = [k for k in group if k in names]
        if not group:
            continue
        print(f"{label} ({', '.join(group)}):")
        header()
        for row in rows:
            line(ROWS[row][0], stats([make(S, k, warm, row, vram) for k in group]))


def clocked(S, warm, rows, names, vram, tps, gbs, onways=("wait", "stand"), order="line"):
    print(f"VRAM {vram} experts, RAM {qkeep.RAM}; the drive {gbs} GB/s; per written token: stood in for, %; picks of experts on their way; waits; ms waited; reads made (behind and waited); drive MB; reads asked for and not made; the drive busy, %; written tok/s")
    for label, group in GROUPS.items():
        group = [k for k in group if k in names]
        if not group:
            continue
        print(f"{label} ({', '.join(group)}):")
        for row in rows:
            for onway in onways:
                for r in tps:
                    stores = [make(S, k, warm, row, vram, lambda: Clock(E * LAYERS, r, gbs, onway, order)) for k in group]
                    cs = [s.clock for s in stores]
                    st, w = stats(stores), sum(s.w for s in stores)
                    total = sum(c.now for c in cs)
                    busy = sum(c.busy for c in cs) / max(total, 1e-9)
                    dropped = sum(c.cancelled for c in cs) / w
                    print(f"  {ROWS[row][0][:44]:44} {onway:5} {order:5} {r:4} tok/s asked: {st['stood']:6.2f}{sum(c.onway_picks for c in cs) / w:7.2f}{sum(c.waits for c in cs) / w:6.2f}"
                          f"{1e3 * sum(c.waited for c in cs) / w:7.2f}{st['reads'] - dropped:7.2f}{(st['reads'] - dropped) * MB:7.1f}{dropped:6.2f}{100 * min(busy, 1):6.1f}{w / total:7.1f}", flush=True)


def head(S, warm, names, vram):
    print(f"RAM {qkeep.RAM}; VRAM with all of the drafting head's room ({HEAD} experts) taken; with a lighter head's (results/drafting.md: 330 to 370 given back); with half; none")
    for label, group in GROUPS.items():
        group = [k for k in group if k in names]
        if not group:
            continue
        print(f"{label} ({', '.join(group)}):")
        header()
        for v, what in ((vram - HEAD, f"{vram - HEAD} experts in VRAM: the head's room taken"), (vram - HEAD + 350, f"{vram - HEAD + 350}: a lighter head's, 350 given back"),
                        (vram - HEAD // 2, f"{vram - HEAD // 2}: half of it"), (vram, f"{vram}: no head (today)")):
            line(what, stats([run(S, k, warm, v) for k in group]))


def _checks():
    # A small model: 3 layers of 512 experts, a read pool and a writing pool per layer; RAM of 150, VRAM of 90.
    rng, layers = np.random.default_rng(0), 3
    kinds = np.concatenate([[0] * 40] + [[1] * 30 + [3] * 60 + [0] * 12] * 8).astype(np.uint8)
    pools = rng.permuted(np.tile(np.arange(E), (layers, 1)), axis=1)[:, :160].reshape(layers, 2, 80)
    ids = np.stack([np.stack([l * E + rng.choice(pools[l, int(k > 0)], 10, False) for l in range(layers)]) for k in kinds])
    warm, S = ids[:40], {"x": (ids, kinds)}
    saved = qkeep.RAM
    qkeep.RAM = 150
    try:
        go = lambda **kw: (lambda s: (s, replay(ids, kinds, Moves(s), warm, 8, lambda n: s, 90)))(NoWait(layers * E, len(warm), ids, kinds, **kw))
        s, (served, reads, _) = go()
        w = kinds > 0
        assert s.w == int(w.sum()) and (reads[w] == s.behind + s.waited_reads).all()  # the drive's reads of a written token: behind and waited for
        assert ((s.stood + s.waited_reads + served[w]) <= 30).all() and s.behind.sum() <= s.stood.sum()  # a pick is served, held, waited for or stood in for
        assert s.stood.sum() > 0 and len(s.fate["used"]) + s.fate["gone"] + int((s.pend >= 0).sum()) == s.behind.sum()  # every read behind has one fate
        # Reading nothing behind: no reads but the waits, and at least as many stood in for.
        none, _ = go(admit=lambda st, t, i, a: np.zeros(len(i), bool))
        assert none.behind.sum() == 0 and none.stood.sum() >= s.stood.sum()
        # The rule that knows which reads are let go unused skips them: fewer reads.
        sk, _ = go(admit=Skip(s.wasted))
        assert len(s.wasted) > 0 and sk.behind.sum() < s.behind.sum()
        # A clock fast enough changes nothing; a slow drive brings picks of experts on their way: waited for, or stood in for.
        fast, _ = go(clock=Clock(layers * E, 1.0, 1000.0))
        assert (fast.stood == s.stood).all() and (fast.behind == s.behind).all() and fast.clock.onway_picks == 0
        slow, _ = go(clock=Clock(layers * E, 200.0, 0.5, "stand"))
        assert slow.clock.onway_picks > 0 and slow.stood.sum() > s.stood.sum()
        late, _ = go(clock=Clock(layers * E, 200.0, 0.5, "wait"))
        assert late.clock.waited > 0 and (late.stood == s.stood).all()  # waiting for what is on its way stands in for nothing more
        # The line served in order: a read asked for later is not there earlier.
        c = Clock(4, 1.0, 1.0)
        c.push(np.array([0, 1]), 0.0, np.array([1.0, 2.0]))
        c.run(1.0)
        assert c.arrive[0] < c.arrive[1] < np.inf and not c.inq[:2].any()
        c2 = Clock(4, 1.0, 1.0, order="worth")
        c2.push(np.array([0, 1]), 0.0, np.array([1.0, 2.0]))
        c2.run(1.0)
        assert c2.arrive[1] < c2.arrive[0]
        assert run(S, "x", warm, 90).w == s.w
    finally:
        qkeep.RAM = saved


if __name__ == "__main__":
    _checks()
    if len(sys.argv) > 2:
        what, rest = sys.argv[2], sys.argv[3:]
        S, warm = qhot.sessions(sys.argv[1])
        opt = lambda key, default, cast=int: next((cast(a.split("=", 1)[1]) for a in rest if a.startswith(key + "=")), default)
        names = tuple(a for a in rest if a in S) or tuple(S)
        vram = opt("vram", VRAM)
        if what == "today":
            today(S, warm, names, vram)
        elif what == "speed":
            clocked(S, warm, ["today"], names, vram, SPEEDS, opt("gbs", 5.9, float))
        elif what == "rules":
            rules(S, warm, rest[0].split(","), names, vram)
        elif what == "clocked":
            clocked(S, warm, rest[0].split(","), names, vram, opt("tps", (80,), lambda s: tuple(int(x) for x in s.split(","))), opt("gbs", 5.9, float),
                    opt("modes", ("wait", "stand"), lambda s: tuple(s.split(","))), opt("order", "line", str))
        elif what == "why":
            why(S, warm, names, vram)
        elif what == "head":
            head(S, warm, names, vram)
    else:
        print("the self-check passed;", __doc__.split("\n\n")[1])
