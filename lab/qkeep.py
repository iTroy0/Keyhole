"""Which experts RAM should keep on Qwen3.8-Flash-Next, and what the warm-up file is worth: reads from the SSD a token
under many rules, by replay of recorded routing. Counts only, no clock, no model.

    python lab/qkeep.py                                   the self-check alone
    python lab/qkeep.py C rules|tune|sizes|starts|lengths|learned|why|nowait|same
    python lab/qkeep.py C engine[:NAME,NAME...][:back]     this file's way against the store's, which `engine keep` replays
    python lab/qkeep.py warm OUT.bin TRACE.bin[:FIRST[:TOKENS]] ...     a warm-up file of equal parts, for the engine

C is results/cache of the main checkout: qwen-long/wiki-2150-routing.npz (the lab's exact pass, with weights),
qwen-engine/warm-wiki-1200.bin (the launchers' warm-up) and qwen-keep/NAME-picks.bin (lab/qkeep_texts.py's texts as
`engine run --learn` recorded them: rust, doc, python, prose, chat, and reply, which the model wrote itself).

The setting is lab/qtiers.py's `run` with `bulk` and `moves`: the tiers start from a warm-up (VRAM its most used
experts, RAM its last used), the first PROMPT tokens of a text are read as one batch (each layer's most picked experts
then trade into VRAM by the batch's counts), the rest is written a token at a time, and while writing up to two experts
a token move into VRAM (a layer's expert of RAM used most lately for its expert of VRAM used least lately). A pick that
neither tier holds is a read from the SSD: exact mode waits for it, never waiting stands another expert in for it.

What differs from qtiers.py: a rule sees the warm-up and the prompt as tokens too, so its numbers start where RAM's
content does; and RAM's experts leave at the end of a token, as many as the token read, not one at each read (the
self-check says how little that changes the count). The bound is the rule that knows the future: the expert needed
furthest ahead leaves (with moves it is no longer a proven bound, VRAM's moves depending on what RAM holds).
"""
import random
import sys
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np

E = 512
VRAM, RAM = 2560, 8642  # experts at a context of 32,768; RAM's 24 GB (7,201 is 20 GB)
LEAD, HALF = 2.0, 32  # tiers.rs: a trade needs this lead in uses, which fade to half in this many tokens
TUNE, HELD = ("wiki", "rust", "doc"), ("python", "prose", "chat", "reply")
BY_RANK = np.array([22.6, 14.8, 11.5, 9.7, 8.5, 7.6, 7.0, 6.5, 6.1, 5.8]) / 10  # a pick's weight by its place among the ten (results/drafting.md)


def load(path):
    """Picks as ids (layer * 512 + expert), [token][layer][10], each layer's heaviest first; the file's first:tokens if it says so."""
    path, *cut = str(path).rsplit(".", 1)[0], *str(path).rsplit(".", 1)[1].split(":")
    path, first, tokens = f"{path}.{cut[0]}", int(cut[1]) if len(cut) > 1 else 0, int(cut[2]) if len(cut) > 2 else None
    if path.endswith(".npz"):
        picks = np.load(path)["picks"].astype(np.int64)
    else:
        b = open(path, "rb").read()
        layers, count, used, experts = (int(x) for x in np.frombuffer(b[:16], "<u4"))
        assert experts == E
        picks = np.frombuffer(b[16:], "<u2").reshape(count, layers, used).astype(np.int64)
    return (picks + (np.arange(picks.shape[1]) * E)[None, :, None])[first:][:tokens]


def write(path, ids):
    """A routing trace as the engine reads a WARM.bin (tiers.rs Trace): four u32, then the picks as u16."""
    tokens, layers, used = ids.shape
    Path(path).write_bytes(np.array([layers, tokens, used, E], "<u4").tobytes() + (ids % E).astype("<u2").tobytes())


def mixed(parts, tokens, run=50):
    """A warm-up of `tokens` tokens in equal parts, in runs of 50 tokens by turns, so that its last tokens (what RAM
    starts with) are of every kind. A part shorter than its share gives what it has."""
    each = tokens // len(parts)
    return np.concatenate([p[s:min(s + run, each)] for s in range(0, each, run) for p in parts if s < len(p)])


def nexts(flat):
    """For each pick, the token at which its expert is picked next (a large number if never)."""
    nxt, last = np.full(flat.shape, 10**9, np.int64), np.full(flat.max() + 1, 10**9, np.int64)
    for t in range(len(flat) - 1, -1, -1):
        nxt[t] = last[flat[t]]
        last[flat[t]] = t
    return nxt


# ---- rules. Each holds `ram` (which experts RAM holds), `token(t, r, at)` (token t picks the experts r that VRAM
# lacks, at the places `at` of its 480 picks; returns which of them RAM lacked) and `leave(ids)` (they moved into VRAM).

class Scored:
    """A rule that scores RAM's experts from a few numbers kept for every expert: the lowest scored leave. As it
    stands, the one unused the longest (what the store does today)."""

    def __init__(self, n, size, aged=0):
        self.size, self.held, self.ram, self.last, self.aged = size, 0, np.zeros(n, bool), np.full(n, -1e9), aged

    def use(self, t, r, at, miss):
        self.last[r] = t + at / 480 - self.aged * miss  # aged: a newly read expert counts as unused for that many tokens

    def score(self, t, held):
        return self.last[held]

    def token(self, t, r, at):
        miss = ~self.ram[r]
        self.use(t, r, at, miss)
        self.ram[r] = True
        self.held += int(miss.sum())
        over = self.held - self.size
        if over > 0:
            held = np.flatnonzero(self.ram)
            gone = held[np.argpartition(self.score(t, held), over - 1)[:over]]
            self.ram[gone] = False
            self.held = self.size
            self.left(t, gone)
        return miss

    def left(self, t, gone):
        pass

    def leave(self, ids):
        self.held -= int(self.ram[ids].sum())
        self.ram[ids] = False

    def enter(self, t, ids):
        """They left VRAM and were read back into RAM, not waited for: held as if just used, with the numbers they had."""
        new = ids[~self.ram[ids]]
        self.ram[new], self.last[new] = True, t + 1
        self.held += len(new)


class Second(Scored):
    """LRU-2 (O'Neil, O'Neil, Weikum): the one whose second last use is oldest."""

    def __init__(self, n, size):
        super().__init__(n, size)
        self.before = np.full(n, -1e9)

    def use(self, t, r, at, miss):
        self.before[r] = self.last[r]
        self.last[r] = t + at / 480

    def score(self, t, held):
        return self.before[held] + self.last[held] * 1e-6


class Faded(Scored):
    """A count of uses that fades to half in `half` tokens (LRFU; tiers.rs's Recent). With `power`, the rule this file
    recommends: the count is weighed against the time since the last use, log2(1 + count) - power * log2(1 + tokens
    unused). State: the count and the last use, for every expert. Work: a multiplication per expert a token, two
    numbers written a pick, and once a token the scores of RAM's experts and the lowest few of them."""

    def __init__(self, n, size, half, power=0.0, by_rank=False):
        super().__init__(n, size)
        self.count, self.fade, self.power, self.by_rank, self.t = np.zeros(n), 0.5 ** (1 / half), power, by_rank, -1

    def use(self, t, r, at, miss):
        if t != self.t:
            self.count *= self.fade ** (t - self.t)
            self.t = t
        self.count[r] += BY_RANK[at % 10] if self.by_rank else 1
        self.last[r] = t + at / 480

    def score(self, t, held):
        if not self.power:
            return self.count[held] + self.last[held] * 1e-9
        return np.log2(1 + self.count[held]) - self.power * np.log2(2 + t - self.last[held])


class Aging(Scored):
    """LFU with dynamic aging (Arlitt et al.): the uses since it came, plus the key of the last one that left."""

    def __init__(self, n, size):
        super().__init__(n, size)
        self.uses, self.key, self.age = np.zeros(n), np.zeros(n), 0.0

    def use(self, t, r, at, miss):
        self.uses[r] = np.where(miss, 1, self.uses[r] + 1)
        self.key[r] = self.uses[r] + self.age
        self.last[r] = t + at / 480

    def score(self, t, held):
        return self.key[held] + self.last[held] * 1e-7

    def left(self, t, gone):
        self.age = max(self.age, float(self.key[gone].max()))


class Furthest(Scored):
    """The one needed furthest ahead leaves (Belady), a newly read one too if it is that one: the bound."""

    def __init__(self, n, size, flat):
        super().__init__(n, size)
        self.nxt, self.next = nexts(flat), np.full(n, 10**9, np.int64)

    def use(self, t, r, at, miss):
        self.next[r] = self.nxt[t, at]

    def score(self, t, held):
        return -self.next[held]


class LeCaR(Scored):
    """Vietri et al.: LRU and LFU each name a victim, one is drawn by their weights (a fixed seed), and a read of
    what one of them let go lowers its weight."""

    def __init__(self, n, size, rate=0.45):
        super().__init__(n, size)
        self.uses, self.w, self.gone = np.zeros(n), np.array([0.5, 0.5]), [OrderedDict(), OrderedDict()]
        self.rate, self.discount, self.rng, self.step = rate, 0.005 ** (1 / size), random.Random(0), 0

    def token(self, t, r, at):
        miss = ~self.ram[r]
        for x in r[miss].tolist():
            for k in (0, 1):
                when = self.gone[k].pop(x, None)
                if when is not None:
                    self.w[1 - k] *= np.exp(self.rate * self.discount ** (self.step - when))
                    self.w /= self.w.sum()
        self.last[r] = t + at / 480
        self.uses[r] += 1
        self.ram[r] = True
        self.held += int(miss.sum())
        self.step += len(r)
        while self.held > self.size:
            k = 0 if self.rng.random() < self.w[0] else 1
            held = np.flatnonzero(self.ram)
            x = int(held[np.argmin(self.last[held] if k == 0 else self.uses[held] + self.last[held] * 1e-7)])
            self.ram[x] = False
            self.held -= 1
            self.gone[k][x] = self.step
            if len(self.gone[k]) > self.size:
                self.gone[k].popitem(last=False)
        return miss


class Listed:
    """A rule kept as lists, one pick at a time: `access(x)` says whether RAM held x and makes it hold it."""

    def __init__(self, n, size):
        self.c, self.ram = size, np.zeros(n, bool)

    def token(self, t, r, at):
        miss = np.zeros(len(r), bool)
        for i, x in enumerate(r.tolist()):
            miss[i] = not self.access(x)
            self.ram[x] = True
        return miss

    def leave(self, ids):
        for x in ids.tolist():
            if self.ram[x]:
                self.remove(x)
                self.ram[x] = False

    def enter(self, t, ids):
        self.token(t, ids[~self.ram[ids]], None)


class ARC(Listed):
    """Megiddo and Modha: the used once lately (T1) and the used twice (T2); their ghosts B1 and B2 move the target p."""

    def __init__(self, n, size):
        super().__init__(n, size)
        self.p, self.t1, self.t2, self.b1, self.b2 = 0.0, OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()

    def replace(self, in_b2):
        if self.t1 and (len(self.t1) > self.p or (in_b2 and len(self.t1) == self.p) or not self.t2):
            y = self.t1.popitem(last=False)[0]
            self.b1[y] = None
        else:
            y = self.t2.popitem(last=False)[0]
            self.b2[y] = None
        self.ram[y] = False

    def access(self, x):
        c, t1, t2, b1, b2 = self.c, self.t1, self.t2, self.b1, self.b2
        if x in t1:
            del t1[x]
            t2[x] = None
            return True
        if x in t2:
            t2.move_to_end(x)
            return True
        full = len(t1) + len(t2) >= c
        if x in b1 or x in b2:
            self.p = min(c, self.p + max(len(b2) / len(b1), 1)) if x in b1 else max(0, self.p - max(len(b1) / len(b2), 1))
            if full:
                self.replace(x in b2)
            b1.pop(x, None)
            b2.pop(x, None)
            t2[x] = None
            return False
        if len(t1) + len(b1) >= c:
            if len(t1) < c:
                b1.popitem(last=False)
                if full:
                    self.replace(False)
            else:
                self.ram[t1.popitem(last=False)[0]] = False
        elif len(t1) + len(t2) + len(b1) + len(b2) >= c:
            if len(t1) + len(t2) + len(b1) + len(b2) >= 2 * c:
                b2.popitem(last=False)
            if full:
                self.replace(False)
        t1[x] = None
        return False

    def remove(self, x):
        self.t1.pop(x, None)
        self.t2.pop(x, None)


class TwoQ(Listed):
    """Johnson and Shasha: a FIFO of newcomers (A1in), the ghosts of those it dropped (A1out), an LRU of the proven (Am)."""

    def __init__(self, n, size, kin=0.25, kout=0.5):
        super().__init__(n, size)
        self.kin, self.kout, self.a1in, self.a1out, self.am = int(kin * size), int(kout * size), OrderedDict(), OrderedDict(), OrderedDict()

    def access(self, x):
        if x in self.am:
            self.am.move_to_end(x)
            return True
        if x in self.a1in:
            return True
        if len(self.a1in) + len(self.am) >= self.c:
            if len(self.a1in) > self.kin or not self.am:
                y = self.a1in.popitem(last=False)[0]
                self.a1out[y] = None
                if len(self.a1out) > self.kout:
                    self.a1out.popitem(last=False)
            else:
                y = self.am.popitem(last=False)[0]
            self.ram[y] = False
        if x in self.a1out:
            del self.a1out[x]
            self.am[x] = None
        else:
            self.a1in[x] = None
        return False

    def remove(self, x):
        self.a1in.pop(x, None)
        self.am.pop(x, None)


class S3FIFO(Listed):
    """Yang et al.: a small FIFO that newcomers must survive, a main FIFO with second chances, ghosts of the small one's drops."""

    def __init__(self, n, size, small=0.1):
        super().__init__(n, size)
        self.cap, self.s, self.m, self.g, self.freq = int(small * size), deque(), deque(), OrderedDict(), {}

    def access(self, x):
        if x in self.freq:
            self.freq[x] = min(self.freq[x] + 1, 3)
            return True
        while len(self.freq) >= self.c:
            if len(self.s) >= self.cap:
                y = self.s.popleft()
                if self.freq[y] > 1:
                    self.m.append(y)
                    continue
                self.g[y] = None
                if len(self.g) > self.c - self.cap:
                    self.g.popitem(last=False)
            else:
                y = self.m.popleft()
                if self.freq[y] > 0:
                    self.freq[y] -= 1
                    self.m.append(y)
                    continue
            del self.freq[y]
            self.ram[y] = False
        if x in self.g:
            del self.g[x]
            self.m.append(x)
        else:
            self.s.append(x)
        self.freq[x] = 0
        return False

    def remove(self, x):
        del self.freq[x]
        (self.s if x in self.s else self.m).remove(x)


class LIRS(Listed):
    """Jiang and Zhang: those with a short gap between their last two uses (LIR) stay; the others (HIR) hold a small part."""

    def __init__(self, n, size, hir=0.01):
        super().__init__(n, size)
        self.lirs, self.lir = size - max(1, int(hir * size)), 0
        self.s, self.q = OrderedDict(), OrderedDict()  # the stack (value: whether LIR), and the HIR that RAM holds in the order they leave

    def prune(self):
        while self.s and not next(iter(self.s.values())):
            self.s.popitem(last=False)

    def demote(self):
        self.q[self.s.popitem(last=False)[0]] = None  # the stack's bottom is LIR after a prune
        self.lir -= 1
        self.prune()

    def access(self, x):
        s, q = self.s, self.q
        if self.ram[x]:
            if s.get(x):
                s.move_to_end(x)
                self.prune()
            elif x in s:  # a gap shorter than the oldest LIR's: they trade
                del q[x]
                s[x] = True
                s.move_to_end(x)
                self.lir += 1
                self.demote()
            else:
                q.move_to_end(x)
                s[x] = False
            return True
        if len(q) + self.lir >= self.c:
            self.ram[q.popitem(last=False)[0]] = False
        if x in s or self.lir < self.lirs:
            s[x] = True
            s.move_to_end(x)
            self.lir += 1
            if self.lir > self.lirs:
                self.demote()
        else:
            s[x] = False
            q[x] = None
        return False

    def remove(self, x):
        if self.s.get(x):
            self.lir -= 1
            del self.s[x]
            self.prune()
        else:
            self.q.pop(x, None)
            self.s.pop(x, None)


BEST = lambda n, size, flat: Faded(n, size, 400, 0.5)  # chosen on the tuning texts (`tune`): (1 + count)^2 / (1 + tokens unused)
RULES = {
    "unused the longest (today)": lambda n, size, flat: Scored(n, size),
    "the same, a newly read one 100 tokens unused": lambda n, size, flat: Scored(n, size, 100),
    "second last use oldest (LRU-2)": lambda n, size, flat: Second(n, size),
    "2Q, newcomers a quarter": lambda n, size, flat: TwoQ(n, size),
    "2Q, newcomers a tenth": lambda n, size, flat: TwoQ(n, size, 0.1),
    "LIRS, 1% for long gaps": lambda n, size, flat: LIRS(n, size),
    "LIRS, 10% for long gaps": lambda n, size, flat: LIRS(n, size, 0.1),
    "ARC": lambda n, size, flat: ARC(n, size),
    "LFU with dynamic aging": lambda n, size, flat: Aging(n, size),
    "LeCaR": lambda n, size, flat: LeCaR(n, size),
    "S3-FIFO": lambda n, size, flat: S3FIFO(n, size),
    "uses fading to half in 100 tokens (LRFU)": lambda n, size, flat: Faded(n, size, 100),
    "uses fading in 400, as such": lambda n, size, flat: Faded(n, size, 400),
    "uses fading in 400 against time unused": BEST,
    "the same, a use counted by its weight": lambda n, size, flat: Faded(n, size, 400, 0.5, True),
    "needed furthest ahead (the bound)": lambda n, size, flat: Furthest(n, size, flat),
}


def replay(ids, prompt, make, warm, moves=2, ram=RAM, vram=VRAM, stop=None, weights=None, watch=None, note=None, back=False):
    """Per token written after the prompt: experts read from the SSD, picks VRAM served, and with `weights` (one a
    pick of the text) the weight of the picks read. `watch(at, miss)` sees each written token's picks outside VRAM.
    `note` gets what the prompt cost: experts read while it passed, and experts its batch traded into VRAM.
    `back`: an expert that a step's move takes out of VRAM is read back into RAM, as the engine does since 2d39154
    (qtiers.py lets it leave memory); the read is not waited for and not counted."""
    layers = ids.shape[1]
    n, first, rows = layers * E, len(warm), np.arange(layers)
    hot = np.zeros(n, bool)
    hot[np.argsort(-np.bincount(warm.ravel(), minlength=n), kind="stable")[:vram]] = True  # tiers.rs's plan
    flat = np.concatenate([warm, ids[:stop and prompt + stop]]).reshape(-1, ids.shape[1] * ids.shape[2])
    begin = first + prompt
    rule, lately, note = make(n, ram, flat), np.zeros(n), {} if note is None else note
    note.update(reads=0, trades=0)
    out = np.zeros((len(flat) - begin, 3))
    for t in range(len(flat)):
        if t == begin:  # the prompt was one batch: each layer's most picked trade in by its counts (tiers.rs's bulk)
            lately = np.bincount(flat[first:begin].ravel(), minlength=n).astype(float)
            for l in range(layers):
                layer = np.arange(l * E, (l + 1) * E)
                ups, downs = layer[~hot[layer] & (lately[layer] > 0)], layer[hot[layer]]
                ups, downs = ups[np.argsort(-lately[ups], kind="stable")], downs[np.argsort(lately[downs], kind="stable")]
                k = min(len(ups), len(downs))
                k = int((lately[ups[:k]] - lately[downs[:k]] > LEAD).sum())  # the leads only fall: a count of the first ones
                hot[downs[:k]], hot[ups[:k]] = False, True
                rule.leave(ups[:k])
                note["trades"] += k
        row = flat[t]
        at = np.flatnonzero(~hot[row])
        miss = rule.token(t, row[at], at)
        if t < begin:
            note["reads"] += int(miss.sum()) * (t >= first)
            continue
        out[t - begin] = miss.sum(), len(row) - len(at), 0 if weights is None else weights[t - first, at[miss]].sum()
        if watch:
            watch(at, miss)
        if (t - first) % HALF == 0:
            lately *= 0.5
        lately[row] += 1
        if moves:  # tiers.rs's trades: in the layers where it leads most, RAM's most used lately for VRAM's least used
            up, down = np.where(rule.ram, lately, -1.0).reshape(layers, E), np.where(hot, lately, np.inf).reshape(layers, E)
            iu, idn = up.argmax(1), down.argmin(1)
            lead = up[rows, iu] - down[rows, idn]
            for l in np.argsort(-lead, kind="stable")[:moves]:
                if lead[l] > LEAD:
                    hot[l * E + idn[l]], hot[l * E + iu[l]] = False, True
                    rule.leave(np.array([l * E + iu[l]]))
                    if back:
                        rule.enter(t, np.array([l * E + idn[l]]))
    assert rule.ram.sum() <= ram + moves * back and not (rule.ram & hot).any()
    return out


# ---- the store's way (engine/src/store.rs with tiers.rs's Worth, and `engine keep`, which must count the same to the
# read): RAM is slots, each read takes one at once, the store's clock ticks once a call (a layer), and the counts start
# with the text, not with the warm-up.

class Store:
    """store.rs's choice of the slot a read takes, without reading. Today the one unused the longest by the clock (of
    equals the first slot); with `keep_by_worth` (tiers.rs Worth): the current call's experts stay, those that carry no
    use (empty, given) go first, then the least worthy, (1 + count)^2 / (1 + tokens unused), of equals the one unused the
    longest by the clock, then the first slot. A token counts an expert once."""

    def __init__(self, n, slots):
        self.slot_of, self.owner, self.used, self.now, self.half = np.full(n, -1), np.full(slots, -1), np.zeros(slots, np.int64), 0, None

    def keep_by_worth(self, half):
        n = len(self.slot_of)
        self.half, self.count, self.last, self.fresh, self.t, self.fade = half, np.zeros(n), np.zeros(n, np.int64), np.zeros(n, bool), 0, 0.5 ** (1 / half)

    def of(self, ids):
        more = 1 + self.count[ids]
        return more * more / (1 + self.t - self.last[ids])

    def least(self):
        if self.half is None:
            return int(np.argmin(self.used))
        held = self.owner >= 0
        worth = np.zeros(len(self.owner))
        worth[held] = self.of(self.owner[held])
        rank = 2 * (self.used == self.now) + (self.used != 0)
        s = np.flatnonzero(rank == rank.min())
        s = s[worth[s] == worth[s].min()]
        return int(s[np.argmin(self.used[s])])

    def use(self, ids):
        if self.half is not None:
            self.count[ids[~(self.fresh[ids] & (self.last[ids] == self.t))]] += 1
            self.last[ids], self.fresh[ids] = self.t, True

    def fill(self, x, ahead):
        s = self.least()
        if self.owner[s] >= 0:
            self.slot_of[self.owner[s]] = -1
        self.owner[s], self.slot_of[x], self.used[s] = x, s, self.now
        if not ahead:
            self.use(np.array([x]))
        elif self.half is not None and self.last[x] != self.t:  # read ahead: as if just used, with the count it had
            self.last[x], self.fresh[x] = self.t, False

    def ask(self, ids):
        """A call of the store: these experts are used, those RAM lacks are read. Returns how many those are."""
        self.now += 1
        held = ids[self.slot_of[ids] >= 0]
        self.used[self.slot_of[held]] = self.now
        self.use(held)
        missing = ids[self.slot_of[ids] < 0]
        for x in missing.tolist():
            self.fill(x, False)
        return len(missing)

    def give(self, x):
        s = self.slot_of[x]
        self.slot_of[x], self.owner[s], self.used[s] = -1, -1, 0

    def token(self):
        if self.half is not None:
            self.count *= self.fade
            self.t += 1


def engine(ids, prompt, warm, half=None, moves=2, ram=RAM, vram=VRAM, back=False):
    """Experts read from the SSD a token written, in `replay`'s setting the store's way (`Store`, kept by worth with
    `half`): RAM starts as Qwen4::open fills it (the hot set through RAM, then what the warm-up used last, oldest first,
    16 a call), a token is a call a layer, and the experts a token's moves take out of VRAM are read back after them, as
    Qwen4's `trade` does (`back`). `engine keep` replays the same."""
    layers, n = ids.shape[1], ids.shape[1] * E
    hot, last = np.zeros(n, bool), np.zeros(n, np.int64)
    hot[np.argsort(-np.bincount(warm.ravel(), minlength=n), kind="stable")[:vram]] = True
    np.maximum.at(last, warm.ravel(), np.arange(1, warm.size + 1))
    recent = np.flatnonzero(~hot & (last > 0))
    recent = recent[np.argsort(last[recent])]  # tiers.rs's plan
    store, lately, rows, out = Store(n, ram), np.zeros(n), np.arange(layers), np.zeros(len(ids) - prompt)
    for part in (np.flatnonzero(hot), recent[max(0, len(recent) - ram):]):
        for s in range(0, len(part), 16):
            store.ask(part[s:s + 16])
    if half:
        store.keep_by_worth(half)
    for t in range(len(ids)):
        if t == prompt:
            lately = np.bincount(ids[:prompt].ravel(), minlength=n).astype(float)
            for l in range(layers):
                layer = np.arange(l * E, (l + 1) * E)
                ups, downs = layer[~hot[layer] & (lately[layer] > 0)], layer[hot[layer]]
                ups, downs = ups[np.argsort(-lately[ups], kind="stable")], downs[np.argsort(lately[downs], kind="stable")]
                k = min(len(ups), len(downs))
                k = int((lately[ups[:k]] - lately[downs[:k]] > LEAD).sum())
                hot[downs[:k]], hot[ups[:k]] = False, True
                for x in ups[:k][store.slot_of[ups[:k]] >= 0].tolist():
                    store.give(x)
        read = sum(store.ask(r[~hot[r]]) for r in ids[t])
        if t >= prompt:
            out[t - prompt] = read
            if t % HALF == 0:
                lately *= 0.5
            lately[ids[t].ravel()] += 1
            up, down = np.where(store.slot_of >= 0, lately, -1.0).reshape(layers, E), np.where(hot, lately, np.inf).reshape(layers, E)
            iu, idn = up.argmax(1), down.argmin(1)
            lead, left = up[rows, iu] - down[rows, idn], []
            for l in np.argsort(-lead, kind="stable")[:moves]:
                if lead[l] > LEAD:
                    hot[l * E + idn[l]], hot[l * E + iu[l]] = False, True
                    store.give(l * E + iu[l])
                    left.append(l * E + idn[l])
            for x in left if back else ():
                store.fill(x, True)
        store.token()
    assert not (hot & (store.slot_of >= 0)).any()
    return out


# ---- a learned relaxation of the bound (after LRB): from the tuning texts, which of an expert's numbers say that it
# returns within BOUNDARY tokens; RAM's experts least likely to return leave.

BOUNDARY = 400  # the bound's victims are needed again in 340 to 650 tokens or never; LRU's were last used 120 to 200 ago
OWN = ["unused", "second unused", "uses", "fading 25", "fading 100", "fading 400", "fading 1600"]
MORE = {"place": ["mean place among the ten", "fading 100 by weight"], "visits": ["visits", "visits fading 1600", "uses this visit"],
        "prior": ["use in other texts"], "co-use": ["fading 100 through co-use"]}
NAMES = OWN + sum(MORE.values(), [])


class Numbers:
    """What `learned` may look at, kept for every expert."""

    def __init__(self, n, prior, basis):
        self.last, self.before, self.uses, self.places = np.full(n, -1e9), np.full(n, -1e9), np.zeros(n), np.zeros(n)
        self.fading, self.by_weight, self.visits, self.visits_fading, self.this = [np.zeros(n) for _ in range(4)], np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        self.prior, self.basis, self.smooth, self.t = prior, basis, np.zeros(n), -1

    def use(self, t, r, at):
        if t != self.t:
            for f, half in zip(self.fading, (25, 100, 400, 1600)):
                f *= 0.5 ** ((t - self.t) / half)
            self.by_weight *= 0.5 ** ((t - self.t) / 100)
            self.visits_fading *= 0.5 ** ((t - self.t) / 1600)
            if t % 4 == 0:  # recent use as the co-use of other texts would have it: its part in their 32 main directions
                self.smooth = np.maximum(self.basis @ (self.basis.T @ self.fading[1]), 0)
            self.t = t
        back = t - self.last[r] > 50  # a use after 50 idle tokens is a new visit
        self.visits[r] += back
        self.visits_fading[r] += back
        self.this[r] = np.where(back, 1, self.this[r] + 1)
        self.before[r] = self.last[r]
        self.last[r] = t + at / 480
        self.uses[r] += 1
        self.places[r] += at % 10
        self.by_weight[r] += BY_RANK[at % 10]
        for f in self.fading:
            f[r] += 1

    def of(self, t, sel):
        lg = lambda x: np.log2(1 + x)
        return np.stack([lg(np.minimum(t + 1 - self.last[sel], 1e4)), lg(np.minimum(t + 1 - self.before[sel], 1e4)), lg(self.uses[sel])] + [lg(f[sel]) for f in self.fading]
                        + [self.places[sel] / np.maximum(self.uses[sel], 1), lg(self.by_weight[sel]), lg(self.visits[sel]), lg(self.visits_fading[sel]), lg(self.this[sel]),
                           self.prior[sel], lg(self.smooth[sel])], 1)


class Learned(Scored):
    def __init__(self, n, size, w, cols, prior, basis):
        super().__init__(n, size)
        self.numbers, self.w, self.cols = Numbers(n, prior, basis), w, cols

    def use(self, t, r, at, miss):
        self.numbers.use(t, r, at)

    def score(self, t, held):
        return self.numbers.of(t, held)[:, self.cols] @ self.w


def elsewhere(traces, n):
    """From other texts: each expert's use (log2 of 1 + picks per 1,000 tokens), and the 32 main directions of co-use
    over windows of 16 tokens."""
    flat = np.concatenate([x.reshape(len(x), -1) for x in traces])
    prior = np.log2(1 + 1000 * np.bincount(flat.ravel(), minlength=n) / len(flat))
    windows = np.stack([np.bincount(flat[s:s + 16].ravel(), minlength=n).astype(np.float32) for s in range(0, len(flat) - 15, 16)])
    return prior, np.linalg.svd(windows, full_matrices=False)[2][:32].T.astype(np.float64)


def rows(ids, prior, basis, prompt=1000, every=25):
    """For learning: at every 25th token, a fifth of the experts idle for 20 to 3,000 tokens that VRAM would not hold:
    their numbers, and whether each is used again within BOUNDARY tokens."""
    flat = ids.reshape(len(ids), -1)
    n, nxt, at = ids.shape[1] * E, nexts(flat), np.arange(flat.shape[1])
    hot = np.zeros(n, bool)
    hot[np.argsort(-np.bincount(flat[:prompt].ravel(), minlength=n), kind="stable")[:VRAM]] = True
    numbers, coming, X, y = Numbers(n, prior, basis), np.full(n, 10**9, np.int64), [], []
    for t in range(len(flat) - BOUNDARY):
        numbers.use(t, flat[t], at)
        coming[flat[t]] = nxt[t]
        if t >= 300 and t % every == 0:
            idle = t + 1 - numbers.last
            sel = np.flatnonzero(~hot & (idle >= 20) & (idle <= 3000) & (np.arange(n) % 5 == (t // every) % 5))
            X.append(numbers.of(t, sel).astype(np.float32))
            y.append(coming[sel] <= t + BOUNDARY)
    return np.concatenate(X), np.concatenate(y)


def fit(X, y):
    """Logistic regression by Newton's steps; the weights without the constant, which changes no order."""
    A = np.concatenate([np.ones((len(X), 1)), X], 1).astype(np.float64)
    w = np.zeros(A.shape[1])
    for _ in range(12):
        p = 1 / (1 + np.exp(-A @ w))
        w -= np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + 1e-3 * np.eye(len(w)), A.T @ (p - y) + 1e-3 * w)
    return w[1:]


def order(score, y):
    """How well a score orders those that return before those that do not (the area under the ROC curve)."""
    rank = np.empty(len(score))
    rank[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    return (rank[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum()))


# ---- the report's tables

def texts(c):
    c = Path(c)
    t = {"wiki": load(c / "qwen-long/wiki-2150-routing.npz"), **{k: load(c / f"qwen-keep/{k}-picks.bin") for k in ("rust", "doc", "python", "prose", "chat", "reply")}}
    return t, load(c / "qwen-engine/warm-wiki-1200.bin")


def line(label, values, digits=1):
    print(f"  {label:46}" + "".join(f"{v:8.{digits}f}" for v in values), flush=True)


def head(names, extra=()):
    print(" " * 48 + "".join(f"{k:>8}" for k in (*names, *extra)), flush=True)


def by_text(T, warm, make, prompt=1000, **kw):
    v = [replay(T[k], 1354 if k == "reply" else prompt, make, warm, **kw)[:, 0].mean() for k in TUNE + HELD]
    return v + [np.mean(v[:len(TUNE)]), np.mean(v[len(TUNE):])]


def rules(T, warm):
    print(f"reads from the SSD a token written, after a prompt of 1,000 tokens (reply: of its own 1,354); VRAM {VRAM}, RAM {RAM}, 2 moves a token, warm-up: the article")
    head(TUNE + HELD, ("tuning", "held out"))
    for label, make in RULES.items():
        line(label, by_text(T, warm, make))


def tune(T, warm):
    print("the tuning texts only: log2(1 + uses fading to half in H tokens) - P * log2(1 + tokens unused); reads a token")
    head(TUNE, ("mean",))
    for half in (100, 200, 400, 800, 1600):
        for power in (0.125, 0.25, 0.5, 1.0):
            v = [replay(T[k], 1000, lambda n, size, flat: Faded(n, size, half, power), warm)[:, 0].mean() for k in TUNE]
            line(f"H {half}, P {power}", v + [np.mean(v)], 2)


def sizes(T, warm):
    lru, bound = RULES["unused the longest (today)"], RULES["needed furthest ahead (the bound)"]
    for ram in (8642, 7201):
        for prompt in (500, 1000, 3000):
            print(f"RAM {ram} experts, a prompt of {prompt} tokens (wiki has 2,150 tokens, reply 2,555 with a prompt of 1,354: left out where the prompt is longer)")
            names = [k for k in TUNE + HELD if len(T[k]) > prompt + 500 and (k != "reply" or prompt == 1000)]
            head(names, ("mean",))
            for label, make, moves, back in (("unused the longest, no moves", lru, 0, False), ("unused the longest (today)", lru, 2, False), ("fading 400 against time unused", BEST, 2, False),
                                             ("the bound", bound, 2, False), ("unused the longest, VRAM's leavers back in RAM", lru, 2, True), ("fading 400, VRAM's leavers back in RAM", BEST, 2, True)):
                v = [replay(T[k], 1354 if k == "reply" else prompt, make, warm, moves, ram, back=back)[:, 0].mean() for k in names]
                line(label, v + [np.mean(v)])
    print("VRAM's share of the picks written, %, RAM 8642, prompt 1,000: no moves, then 2 a token")
    head(TUNE + HELD)
    for moves in (0, 2):
        line(f"{moves} moves a token", [100 * replay(T[k], 1354 if k == "reply" else 1000, lru, warm, moves)[:, 1].mean() / 480 for k in TUNE + HELD])


def sources(T, name):
    """For the text `name`: recordings of its own kind (other files) and one of each kind, never the text itself."""
    kind = {"python": "code", "reply": "code", "prose": "prose", "chat": "chat"}[name]
    code, prose = T["rust"], T["wiki"] if name == "prose" else T["prose"]
    return {"code": code, "prose": prose, "chat": T["chat"][5000:]}[kind], [code, T["doc"], prose, T["chat"][5000:]]


def starts(T, warm, lengths=False):
    """What the warm-up is worth: each held-out text (of chat its first 5,000 tokens, the rest being the conversation
    other warm-ups are made of) from several starts."""
    lru = RULES["unused the longest (today)"]
    print("reads from the SSD a token and VRAM's share of picks, over the first 250 and the first 1,000 tokens written;")
    print("and the prompt itself under today's rule: reads a token of it (one token at a time), experts its batch trades into VRAM")
    print(" " * 62 + "today's rule" + " " * 24 + "fading 400 against time unused" + " " * 4 + "the prompt")
    print(" " * 50 + ("   reads 250   1,000   VRAM% 250   1,000" * 2) + "   reads  trades")
    total = {}
    for name in HELD:
        own, four = sources(T, name)
        ids = T[name][:5000]
        if lengths:
            ways = {f"{'its own kind' if part is own else 'mixed'}, {n:,} tokens": (part[:n] if part is own else mixed(four, n)) for part in (own, four) for n in (300, 1200, 2500, 5000, 10000, 20000)
                    if n <= (min(len(own), 5000) if part is own else 20000)}
        else:
            ways = {"the article, 1,200 tokens (today)": warm, "its own kind, up to 5,000 tokens": own[:5000], "mixed, 5,000 tokens": mixed(four, 5000), "mixed, 20,000 tokens": mixed(four, 20000)}
        for i, prompt in enumerate((50, 500, 1354) if name == "reply" else (50, 500, 3000)):
            print(f"{name}, a prompt of {prompt:,} tokens")
            for label, w in ways.items():
                v, note = [], {}
                for make in (BEST, lru):
                    out = replay(ids, prompt, make, w, stop=1000, note=note)
                    v = [out[:250, 0].mean(), out[:, 0].mean(), 100 * out[:250, 1].mean() / 480, 100 * out[:, 1].mean() / 480] + v
                v += [note["reads"] / prompt, note["trades"]]  # today's rule's, the last replayed
                line(label, v)
                total.setdefault((i, label), []).append(v)
    for (i, label), v in sorted(total.items(), key=lambda item: item[0][0]):
        if len(v) == len(HELD):
            print(f"mean of the {len(HELD)} texts, {('a prompt of 50', 'a prompt of 500', 'a long prompt (3,000; reply 1,354)')[i]}")
            line(label, np.mean(v, 0))


def learned(T, warm):
    n = T["wiki"].shape[1] * E
    other = {k: elsewhere([warm] + [T[x] for x in TUNE if x != k], n) for k in TUNE + HELD}
    data = {k: rows(T[k], *other[k]) for k in TUNE}
    X, y = np.concatenate([data[k][0] for k in TUNE]), np.concatenate([data[k][1] for k in TUNE])
    print(f"{len(y)} rows from the tuning texts; {y.mean():.1%} return within {BOUNDARY} tokens. How well each number alone orders them (0.5: not at all):")
    for j, name in enumerate(NAMES):
        print(f"  {name:28} {max(order(X[:, j], y), 1 - order(X[:, j], y)):.3f}")
    head(TUNE + HELD, ("tuning", "held out"))
    for label, names in [("its own seven numbers", OWN)] + [(f"and {k}", OWN + v) for k, v in MORE.items()]:
        cols = [NAMES.index(x) for x in names]
        w = fit(X[:, cols], y.astype(float))
        v = [replay(T[k], 1354 if k == "reply" else 1000, lambda n, size, flat: Learned(n, size, w, cols, *other[k]), warm)[:, 0].mean() for k in TUNE + HELD]
        line(f"learned on {label}", v + [np.mean(v[:len(TUNE)]), np.mean(v[len(TUNE):])])
        print(f"      orders the tuning rows {order(X[:, cols] @ w, y):.3f}; weights " + ", ".join(f"{x} {u:+.2f}" for x, u in zip(names, w)), flush=True)


def why(T, warm):
    """What separates today's rule from the bound, and what no rule can know."""
    quart = lambda v: " ".join(f"{x:.0f}" for x in np.percentile(v, [25, 50, 75]))
    for name in ("wiki", "python", "chat"):
        ids, prompt = T[name], 1000
        flat, begin, n = np.concatenate([warm, ids]).reshape(len(warm) + len(ids), -1), len(warm) + prompt, ids.shape[1] * E
        idle, ahead, places = [], [], np.zeros((3, 10))

        class Today(Scored):
            def left(self, t, gone):
                idle.extend((t - self.last[gone]).tolist() if t >= begin else [])

        class Bound(Furthest):
            def left(self, t, gone):
                ahead.extend((self.next[gone] - t).tolist() if t >= begin else [])

        def count(k):
            def watch(at, miss):
                np.add.at(places[k], at[miss] % 10, 1)
                np.add.at(places[2], at % 10, k == 0)
            return watch

        today = replay(ids, prompt, lambda n, size, flat: Today(n, size), warm, watch=count(0))[:, 0].mean()
        bound = replay(ids, prompt, lambda n, size, flat: Bound(n, size, flat), warm, watch=count(1))[:, 0].mean()
        seen, new = np.zeros(n, bool), 0
        for t in range(len(flat)):
            new += int((~seen[flat[t]]).sum()) * (t >= begin)
            seen[flat[t]] = True
        used = np.bincount(flat[begin:].ravel(), minlength=n)
        fixed = used.sum() - np.sort(used)[-(VRAM + RAM):].sum()
        gap = (nexts(flat) - np.arange(len(flat))[:, None])[begin:len(flat) - 1000]
        ahead = np.array(ahead)
        print(f"{name}, a prompt of 1,000 tokens: today's rule reads {today:.1f} a token, the bound {bound:.1f}")
        print(f"  experts never used before in the text or the warm-up: {new / (len(flat) - begin):.1f} a token")
        print(f"  the {VRAM + RAM} experts most used over what is written, held throughout (a fixed set chosen with hindsight): {fixed / (len(flat) - begin):.1f} a token")
        print(f"  a use is followed by another of the same expert within 1 token at {np.mean(gap <= 1):.0%} of uses, 10: {np.mean(gap <= 10):.0%}, 100: {np.mean(gap <= 100):.0%}, 400: {np.mean(gap <= 400):.0%}, 1,000: {np.mean(gap <= 1000):.0%}")
        print(f"  today's victims were last used (quartiles) {quart(idle)} tokens before; the bound's are needed again in {quart(ahead[ahead < 1e8])} tokens, or never ({np.mean(ahead > 1e8):.0%})")
        print("  share of the picks outside VRAM that are read, by the pick's place among its layer's ten (heaviest first):")
        print("    today's rule " + " ".join(f"{x:5.1%}" for x in places[0] / places[2]))
        print("    the bound    " + " ".join(f"{x:5.1%}" for x in places[1] / places[2]))


def same(T, warm):
    """Today's rule here against lab/qtiers.py's replay, which lets an expert go at each read: slow, a minute a text."""
    import qtiers
    qtiers.VRAM, qtiers.RAM = VRAM, RAM
    for name, prompt in (("wiki", 1000), ("python", 1000), ("reply", 1354)):
        ids = T[name][:3000]
        for moves in (0, 2):
            out = replay(ids, prompt, RULES["unused the longest (today)"], warm, moves)
            print(f"{name}{', its first 3,000 tokens' if len(T[name]) > 3000 else ''}, {moves} moves: here {out[:, 0].mean():.2f} reads a token, VRAM {out[:, 1].mean() / 4.8:.1f}%; qtiers.py:",
                  qtiers.run(ids, *qtiers.start(warm), bulk=prompt, moves=moves), flush=True)


def stored(T, warm, names, back=False):
    """This file's way against the store's (`engine`, which `engine keep` must give to the read), today's rule and the
    recommended one: reads from the SSD a token written, and the store's way's sum."""
    print(f"reads a token written, prompt 1,000 (reply 1,354), VRAM {VRAM}, RAM {RAM}, 2 moves a token{', VRAM leavers read back' if back else ''}")
    print(f"{'':8}{'today: here':>14}{'store':>10}{'reads':>8}{'worth: here':>14}{'store':>10}{'reads':>8}")
    for k in names:
        prompt, v = 1354 if k == "reply" else 1000, []
        for make, half in ((RULES["unused the longest (today)"], None), (BEST, 400)):
            got = engine(T[k], prompt, warm, half, back=back)
            v += [f"{replay(T[k], prompt, make, warm, back=back)[:, 0].mean():14.3f}", f"{got.mean():10.3f}", f"{int(got.sum()):8d}"]
        print(f"{k:8}" + "".join(v), flush=True)


def nowait(T, warm, c):
    """Never waiting, on the text whose weights were recorded: the picks stood in for and the weight they carry."""
    weights = np.load(Path(c) / "qwen-long/wiki-2150-routing.npz")["weights"].reshape(len(T["wiki"]), -1).astype(np.float64)
    print("wiki, a prompt of 1,000 tokens: picks a token that memory lacks, their share of picks, and of a layer's weight what they carry")
    for label in ("unused the longest (today)", "uses fading in 400 against time unused", "the same, a use counted by its weight", "needed furthest ahead (the bound)"):
        out = replay(T["wiki"], 1000, RULES[label], warm, weights=weights)
        print(f"  {label:46}{out[:, 0].mean():6.1f}  {out[:, 0].mean() / 480:6.2%}  {out[:, 2].mean() / 48:6.2%}")


def _checks():
    rng = np.random.default_rng(0)
    layers, tokens = 4, 300
    # A stream with a drifting set of favourites per layer, so that rules differ.
    ids = np.stack([np.stack([l * E + np.sort(rng.choice(E, 10, False, p=np.roll(np.arange(1, E + 1.0) ** -1.2, 3 * (t // 20) + 7 * l) / (np.arange(1, E + 1.0) ** -1.2).sum())) for l in range(layers)]) for t in range(tokens)])
    warm = ids[:40]
    n = lambda make, **kw: replay(ids[40:], 60, make, warm, ram=120, vram=40, **kw)[:, 0].sum()
    counts = {label: n(make, moves=0) for label, make in RULES.items()}
    assert all(counts["needed furthest ahead (the bound)"] <= v for v in counts.values()), counts
    # Today's rule against lab/qtiers.py's replay, which lets an expert go at each read and not at the token's end.
    import qtiers
    keep = qtiers.VRAM, qtiers.RAM
    qtiers.VRAM, qtiers.RAM = 40, 120
    for moves in (0, 2):
        theirs = float(qtiers.run(ids[40:], *qtiers.start(warm), bulk=60, moves=moves).split("(")[1].split()[0]) * 200
        assert abs(n(RULES["unused the longest (today)"], moves=moves) - theirs) <= 0.03 * theirs, (moves, theirs)
    qtiers.VRAM, qtiers.RAM = keep
    # With room for every expert and no VRAM, every rule reads each expert once: the lists lose nothing.
    first = len(np.setdiff1d(np.unique(ids[100:]), np.unique(ids[:100])))
    for label, make in RULES.items():
        got = replay(ids[40:], 60, make, warm, moves=0, ram=layers * E, vram=0)[:, 0].sum()
        assert got == first, (label, got, first)
    for half in (None, 400):
        got = engine(ids[40:], 60, warm, half, moves=0, ram=layers * E, vram=0).sum()
        assert got == first, (half, got, first)
    # A warm-up of two parts by turns, written as the engine reads it and read back, a part of it.
    path, both = Path(__file__).with_name("qkeep-check.bin"), mixed([ids[:100], ids[100:200]], 100)
    assert len(both) == 100 and (both[:50] == ids[:50]).all() and (both[50:] == ids[100:150]).all()
    write(path, both)
    back = load(f"{path}:10:30")
    path.unlink()
    assert (back == both[10:40]).all()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    _checks()
    if len(sys.argv) > 2 and sys.argv[1] == "warm":
        parts = [load(a) for a in sys.argv[3:]]
        out = mixed(parts, len(parts) * min(len(p) for p in parts))
        write(sys.argv[2], out)
        print(f"{sys.argv[2]}: {len(out)} tokens, {len(parts)} parts in runs of 50 by turns")
    elif len(sys.argv) > 2:
        T, warm = texts(sys.argv[1])
        for what in sys.argv[2:]:
            if what.startswith("engine"):  # engine[:NAME,NAME...][:back]
                parts = what.split(":")
                stored(T, warm, parts[1].split(",") if len(parts) > 1 and parts[1] else ("rust", "doc", "python", "prose", "chat", "reply"), "back" in parts[2:])
                continue
            {"rules": rules, "tune": tune, "sizes": sizes, "starts": starts, "lengths": lambda T, w: starts(T, w, True), "learned": learned, "why": why, "same": same,
             "nowait": lambda T, w: nowait(T, w, sys.argv[1])}[what](T, warm)
    else:
        print("the self-check passed;", __doc__.split("\n\n")[1])
