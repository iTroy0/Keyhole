"""What a reply finds in memory when it starts on Qwen3.8-Flash-Next, and what VRAM and RAM could hold for its first
hundreds of tokens: by replay of recorded routing. Counts only, no clock, no model.

    python lab/qstart.py                              the self-check alone
    python lab/qstart.py C same                       the co-activation study's row "the engine today", to the digit
    python lab/qstart.py C log FILE ... [ssd]         the server's own counts of real sessions, by a reply's length and the read before it
                                                      (ssd: and the SSD's share of the picks, the waits a token)
    python lab/qstart.py C start [NAME ...]           the start as it is: where a reply's first tokens find their experts
    python lab/qstart.py C know [NAME ...]            what is knowable where a reply begins, and what each thing known would serve
    python lab/qstart.py C tune GRID                  the constants, on the tuning sessions (GRID: a key of TUNING)
    python lab/qstart.py C rules ROW[,ROW] [before|short] [vram=N] [NAME ...]   rules an engine could run (ROW: a key of RULES); apart by what came
                                                      before the reply or by its length; with N experts in VRAM (2,560)
    python lab/qstart.py C waits ROW[,ROW] [vram=N] [NAME ...]   what a reply waits for under RAM's rules (ROW: a key of RAMS)

C is results/cache (lab/qhot.py's sessions). The replay is lab/qcoact.py's "the engine today"
(qwen4.rs on main 5eb1eb0: a piece ranks what was written first, a piece of fewer than 256 tokens trades nothing, a step
moves 8 experts a token). "Stood in for" is the replay's count of picks whose expert neither VRAM nor RAM holds: never
waiting, the engine stands another expert in for such a pick (but for a layer's heaviest, which it waits for) and
reads the expert into RAM behind the token. The picks are exact mode's.

`Start` is the family of rules replayed: a count of what written tokens used, kept by their kind, and VRAM and RAM
set by it where a reply begins. `Ahead` is the rule that knows the future and has the same moment to act in.
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # python -I leaves the script's directory out
import qcoact
import qhot
import qkeep
from qhot import HELD, TUNE, Rule, replay, turns

WINDOWS = (50, 200, 600, 10**9)  # a reply's first tokens; the last is the whole reply
LONG = 256  # qwen4.rs's TRADES: a read of fewer tokens trades nothing, VRAM stays as the last reply left it
BEFORE = ("the conversation's start", f"a read of fewer than {LONG} tokens", f"a read of {LONG} tokens or more")
GROUPS = {"the two real sessions": ("real1", "real2"), "held-read, qa, chat": ("held-read", "qa", "chat"), "the five tuning sessions": TUNE}


def marks(kinds):
    """For every token: its place in its reply (-1: a read token), what came before the reply (an index of BEFORE), and
    how many tokens the reply has."""
    pos, before, size, prev = np.full(len(kinds), -1), np.zeros(len(kinds), np.int8), np.zeros(len(kinds), np.int64), 0
    for i, (a, b) in enumerate(turns(kinds)):
        pos[a:b], before[a:b], size[a:b], prev = np.arange(b - a), (0 if i == 0 else 1 if a - prev < LONG else 2), b - a, b
    return pos, before, size


def shares(served, reads, mask):
    """Of the tokens of `mask`: how many, and the share of their picks served by VRAM, by RAM, and stood in for, %."""
    n = int(mask.sum())
    v, s = (100 * x[mask].sum() / (480 * n) if n else np.nan for x in (served, reads))
    return [n, v, 100 - v - s, s]


def today(S, warm, name):
    served, reads, _ = replay(*S[name], Rule(**qcoact.TODAY), warm, 8, qcoact.ram)
    return served, reads


def start(S, warm, names):
    """The start as it is, a group of sessions' tokens together."""
    for label, group in GROUPS.items():
        group = [k for k in group if k in names]
        if not group:
            continue
        out = [today(S, warm, k) for k in group]
        served, reads = (np.concatenate([o[i] for o in out]) for i in (0, 1))
        kinds = np.concatenate([S[k][1] for k in group])
        pos, before, _ = (np.concatenate(x) for x in zip(*(marks(S[k][1]) for k in group)))
        print(f"{label} ({', '.join(group)}): replies, tokens; VRAM's share of their picks, RAM's, stood in for, %")
        for c, what in enumerate((*(f"after {x}" for x in BEFORE), "every reply")):
            sel = (pos >= 0) & ((before == c) | (c == 3))
            for w in WINDOWS:
                row = shares(served, reads, sel & (pos < w))
                print(f"  {what:42} {'the whole reply' if w > 10**6 else f'its first {w}':16}{int((sel & (pos == 0)).sum()):5d}{row[0]:7d}" + "".join(f"{x:7.1f}" for x in row[1:]))
        print("  by the kind of the tokens: tokens; VRAM, RAM, stood in for, %")
        for w in WINDOWS:
            for k, kind in ((1, "thinking"), (2, "answers"), (3, "calls")):
                row = shares(served, reads, (pos >= 0) & (pos < w) & (kinds == k))
                print(f"  {kind:10} {'in the whole reply' if w > 10**6 else f'in its first {w}':20}{row[0]:7d}" + "".join(f"{x:7.1f}" for x in row[1:]))


class Seen(Rule):
    """The engine's rule, and where each reply begins what it finds: VRAM's experts, memory's (VRAM's and RAM's), and what
    memory held when the reply before ended (None before the first)."""

    def __init__(self):
        super().__init__(**qcoact.TODAY)
        self.at, self.was = [], None

    def cands(self, picked, hot, ram):
        self.was = hot | ram  # a step's moves change places within memory: this is memory as the token leaves it
        return super().cands(picked, hot, ram)

    def begin(self, read, hot, store, switch, now):
        self.at.append((hot.copy(), hot | store.ram, self.was))


def know(S, warm, names, most=1024):
    """What is knowable where a reply begins, and what it is worth. For VRAM: of the picks of a reply's first tokens, the
    share served by the hot set chosen on something known then (a layer's slots as they are; of equals what VRAM holds stays).
    For RAM: the experts those tokens pick that memory lacks (each is stood in for once, then read), where they were, and
    how many of them are among the `most` experts outside memory that something known names first."""
    n, slots = 48 * qhot.E, qhot.slots_of(warm, 48 * qhot.E)
    windows, eps = WINDOWS[:3], 1e-6
    ways = ("the reply's own first tokens (hindsight)", "what VRAM holds (today)", "the reply before, its last 200 tokens", "the reply before, all of it", "earlier replies' first 200 tokens",
            "earlier replies' first 50 tokens", "all the thinking before", "all written before", "all written before, a set for each kind", "the read before it",
            "other sessions' replies' first 200 tokens", "earlier replies' first 200 and other sessions'")
    named = (4, 6, 7, 10, 11)  # the ways asked for RAM
    for label, group in GROUPS.items():
        vram, cold, found = np.zeros((len(ways), 3, 3, 2)), np.zeros((3, 3, 6)), np.zeros((len(named), 3, 3, 2))
        for name in (k for k in group if k in names):
            picks, kinds = S[name]
            flat, rule, t = picks.reshape(len(picks), -1), Seen(), turns(kinds)
            replay(picks, kinds, rule, warm, 8, qcoact.ram)
            of = lambda sel: np.bincount(flat[sel].ravel(), minlength=n).astype(float)
            first = lambda k, w, skip=None: sum(of(slice(a, min(a + w, b))) for i, (a, b) in enumerate(turns(S[k][1])) if skip is None or i < skip)
            rate = lambda x: x / max(x.sum(), 1)
            others = sum(first(k, 200) for k in TUNE if k != name)
            for i, ((a, b), (hot, mem, was)) in enumerate(zip(t, rule.at)):
                c = 0 if i == 0 else 1 if a - t[i - 1][1] < LONG else 2
                written, zero = (kinds > 0) & (np.arange(len(kinds)) < a), np.zeros(n)
                before = t[i - 1] if i else (0, 0)
                score = [None, None, of(slice(max(before[0], before[1] - 200), before[1])), of(slice(*before)), first(name, 200, i) if i else zero, first(name, 50, i) if i else zero,
                         of(written & (kinds == 1)), of(written), None, of(slice(before[1], a)), others, None]
                score[11] = rate(score[4]) + rate(others)
                for j, w in enumerate(windows):
                    sel = slice(a, min(a + w, b))
                    want = of(sel)
                    for x, s in enumerate(score):
                        if x == 8:  # each token by the set chosen on what was written before of its kind (all written, where that is under 50 tokens)
                            sets = [qhot.best((of(written & (kinds == k)) if (written & (kinds == k)).sum() >= 50 else score[7]) + eps * hot, slots) for k in (1, 2, 3)]
                            got = sum(sets[k - 1][flat[sel][kinds[sel] == k]].sum() for k in (1, 2, 3))
                        else:
                            got = want[hot if x == 1 else qhot.best((want if x == 0 else s) + eps * hot, slots)].sum()
                        vram[x, c, j] += got, want.sum()
                    lacks = (want > 0) & ~mem
                    cold[c, j] += lacks.sum(), want.sum(), (lacks & was).sum() if was is not None else 0, (lacks & (score[7] > 0)).sum(), (lacks & (of(slice(0, a)) == 0)).sum(), 1
                    for x, s in enumerate(named):
                        top = np.argsort(-np.where(mem, -1.0, score[s]), kind="stable")[:most]
                        top = top[(score[s][top] > 0) & ~mem[top]]
                        found[x, c, j] += lacks[top].sum(), len(top)
        print(f"{label}. Of the picks of a reply's first 50, 200, 600 tokens, the share in VRAM if its hot set were chosen on (rows), %: after {BEFORE[1]}; {BEFORE[2]}; at {BEFORE[0]}")
        for x, way in enumerate(ways):
            qhot.line(way, (100 * vram[x, (1, 2, 0), :, 0] / np.maximum(vram[x, (1, 2, 0), :, 1], 1)).ravel())
        print(f"  experts a reply's first 50, 200, 600 tokens pick that memory lacks where it begins (each stood in for once, then read): after {BEFORE[1]}; {BEFORE[2]}; at {BEFORE[0]}")
        many = np.maximum(cold[(1, 2, 0), :, 0], 1)
        qhot.line("a reply, experts", (cold[(1, 2, 0), :, 0] / np.maximum(cold[(1, 2, 0), :, 5], 1)).ravel(), 0)
        qhot.line("as a share of those tokens' picks, %", (100 * cold[(1, 2, 0), :, 0] / np.maximum(cold[(1, 2, 0), :, 1], 1)).ravel())
        for x, what in ((2, "of them, in memory when the reply before ended, %"), (3, "written tokens used them before, %"), (4, "nothing in the conversation used them before, %")):
            qhot.line(what, (100 * cold[(1, 2, 0), :, x] / many).ravel())
        for x, s in enumerate(named):
            qhot.line(f"among the {most} first outside memory by: {ways[s][:28]}", (100 * found[x, (1, 2, 0), :, 0] / many).ravel())
            qhot.line("  and of those named, the share the tokens pick, %", (100 * found[x, (1, 2, 0), :, 0] / np.maximum(found[x, (1, 2, 0), :, 1], 1)).ravel())


# ---- rules an engine could run

MEMORY = 1 / (1 - 0.5 ** (1 / qhot.HALF))  # what a use a token adds up to in tiers.rs's Recent: 46.7
ALL = 10**9  # `k`: the count scores through the whole reply


class Start(Rule):
    """The engine's rule, and where a reply begins (the request is read, nothing is written yet) VRAM and RAM are set for
    its first tokens by a count kept for that. Nothing of the future: the count is of tokens written before.

    `by`: what is counted for every expert: "think", its uses by thinking tokens; "first", by the first `k` tokens of each
    reply; "all", by every written token; "kind", apart for thinking, answers and calls (`kinds`: for which of them),
    and then the count of the kind being written is the one that scores. A use counts 1 and fades to half in `half`
    counted tokens.
    `g`: the score is recent + g * MEMORY * (the count as uses a counted token): tiers.rs's Recent and the count as two
    estimates of how often the expert is picked, the count weighted g. Where a reply begins every expert outside VRAM
    that leads one of its layer inside by more than LEAD trades in at once, the largest leads first, at most `most` (None:
    all; 0: none); only experts RAM holds (a copy each), unless `far` (then one RAM lacks is read first). While the reply's
    first `k` tokens are written a step trades by the same score, so that its moves do not undo the set; then by recent
    uses alone, as today.
    `again`: VRAM is set at once also where the kind changes while a reply is written (lab/qhot.py's rule by kind: for
    answers once WAIT tokens of one are written).
    `fetch`: where a reply begins, that many experts that memory lacks are read into RAM, not waited for: the first by
    the count, or with `lost` the first by written uses among those memory held when the reply before ended. RAM makes
    room by its own rule, or with `swap` lets go of the experts the kinds' counts together name least ("lately": the
    kinds' counts and recent uses, so that what the request just used stays). The replay has no clock: they are all
    there for the reply's first token, or with `pace` that many arrive before each token (the drive reads some 60 experts
    in a token's time, and a reply's first tokens ask it for 35 to 50 of their own).
    `seed`: {which count: (uses, tokens)} the counts start from: what written tokens of other sessions used (`others`).
    `early`: all that not once the request is read but before, when the reply before ends: the engine is idle while the
    client runs the tool, and the read then finds VRAM and RAM set for the writing. A piece of 256 tokens or more then
    ranks what the thinking uses first, as it ranks what was written first today."""

    def __init__(self, by="kind", k=ALL, half=1000, g=2.0, most=None, far=False, fetch=0, lost=False, swap=False, pace=None, seed=None, kinds=(1, 2, 3), again=False, early=False, **kw):
        super().__init__(**{**qcoact.TODAY, **kw})
        self.by, self.k, self.fade, self.g, self.most, self.far, self.fetch, self.lost, self.seeds, self.which, self.swap, self.pace = by, k, 0.5 ** (1 / half), g, most, far, fetch, lost, seed or {}, kinds, swap, pace
        self.kind, self.early = again, early  # `kind`: the replay then sets VRAM where the kind changes, by score(kind)

    def piece(self, uses):
        rate = self.rate(1) if self.early and self.most != 0 else None
        return super().piece(uses) if rate is None else 1e9 * rate + uses

    def start(self, counts, tokens):
        super().start(counts, tokens)
        self.count, self.tokens = [np.zeros(counts.shape[1]) for _ in range(4)], [0.0] * 4  # 0: of the first tokens, or of all; 1 to 3: of a kind
        self.pos, self.now, self.began, self.fetched, self.was, self.mem, self.queue = 0, 1, 0, 0, None, None, ()
        for c, (uses, many) in self.seeds.items():  # as many of its tokens as the count's memory holds
            self.tokens[c] = min(float(many), 1 / (1 - self.fade))
            self.count[c] += uses * self.tokens[c] / max(many, 1)

    def wrote(self, row, kind):
        super().wrote(row, kind)
        c = {"think": 1 if kind == 1 else None, "first": 0 if self.pos < self.k else None, "all": 0, "kind": kind if kind in self.which else None}[self.by]
        if c is not None:
            self.count[c], self.tokens[c] = self.count[c] * self.fade, self.tokens[c] * self.fade + 1  # `tokens`: what one use a counted token adds up to
            self.count[c][row] += 1
        self.pos, self.now = self.pos + 1, kind
        if len(self.queue):  # what was read ahead arrives as the drive gives it
            self.mem[1].enter(self.mem[1].t, self.queue[:self.pace])
            self.queue = self.queue[self.pace:]

    def rate(self, kind):
        """The count that scores while `kind` is written, as uses a counted token; None if none does."""
        c = {"think": 1, "first": 0, "all": 0, "kind": kind if kind in self.which else None}[self.by]
        return self.count[c] / self.tokens[c] if c is not None and self.tokens[c] and self.pos < self.k else None

    def score(self, kind=None):
        """For a step's moves; with `kind`, for VRAM set at once as that kind begins: no expert leads where nothing is counted
        yet, and none that RAM lacks unless `far`."""
        rate = self.rate(kind or self.now)
        if rate is None:
            return self.recent if kind is None else np.zeros(len(self.recent))
        s = self.recent + self.g * MEMORY * rate
        return s if kind is None or self.far else np.where(self.mem[0] | self.mem[1].ram, s, -np.inf)

    def cands(self, picked, hot, ram):
        if self.lost:
            self.was = hot | ram
        return super().cands(picked, hot, ram)

    def begin(self, read, hot, store, switch, now):
        self.pos, self.now, self.cur, self.burst, self.mem = 0, 1, 1, self.most, (hot, store)
        if self.rate(1) is None:  # nothing counted yet: as today
            return
        if self.most != 0:
            before = hot.copy()
            switch(self.score(1))
            self.began += int((hot & ~before).sum())
        out = ~(hot | store.ram)
        by = np.where(out & self.was, 1 + self.long, 0) if self.lost and self.was is not None else np.where(out, self.rate(1), 0)
        ids = np.argsort(-by, kind="stable")[:self.fetch]
        ids = ids[by[ids] > 0]
        if self.swap:  # each takes the place of one of RAM's that the kinds' counts together name less often, those named least first
            named, held = sum(self.count[c] / max(self.tokens[c], 1) for c in (1, 2, 3)) + (self.swap == "lately") * self.recent / MEMORY, np.flatnonzero(store.ram)
            last = held[np.argsort(named[held], kind="stable")[:len(ids)]]
            ids = ids[:int((by[ids[:len(last)]] > named[last]).sum())]
            store.leave(last[:len(ids)])
        self.fetched += len(ids)
        if self.pace:
            self.queue = ids
        else:
            store.enter(now, ids)


class Ahead(qcoact.Future):
    """The rule that knows the future, and uses the read: where a reply begins VRAM is set at once by what the next
    `window` written tokens pick, and every expert they pick that memory lacks is read into RAM."""
    fetched = 0

    def begin(self, read, hot, store, switch, now):
        switch(self.ahead)
        ids = np.flatnonzero((self.ahead > 0) & ~(hot | store.ram))
        store.enter(now, ids)
        self.fetched += len(ids)


def others(S, name, by, k=200, **kw):
    """A seed for `Start`'s counts: what the written tokens of the other tuning sessions used that each would have
    counted, and how many tokens those were."""
    out = {}
    for c in {"think": (1,), "first": (0,), "all": (0,), "kind": (1, 2, 3)}[by]:
        counts, tokens = np.zeros(48 * qhot.E), 0
        for picks, kinds in (S[o] for o in TUNE if o != name):
            pos = marks(kinds)[0]
            sel = kinds == c if c else (pos >= 0) & (pos < (k if by == "first" else 10**9))
            counts, tokens = counts + np.bincount(picks[sel].ravel(), minlength=len(counts)), tokens + int(sel.sum())
        out[c] = (counts, tokens)
    return out


S_ = lambda **kw: lambda S, k: Start(**kw)  # its defaults are what `tune` chose on the tuning sessions
FETCH = 4096  # more than `swap` ever reads ahead: it stops where the count's lead ends (940 a reply on the tuning sessions)
RAM_ = lambda **kw: S_(most=0, g=0.0, **{"fetch": FETCH, **kw})  # VRAM as today
TODAY = ("the engine today", lambda S, k: Rule(**qcoact.TODAY), 8)
RULES = {  # what `rules` replays: (label, the rule for a session, moves a written token)
    "today": TODAY,
    "start": ("VRAM set where a reply begins, by a count of each kind's uses", S_(), 8),
    "early": ("the same, when the reply before ends: before the request is read", S_(early=True), 8),
    "256": ("set where a reply begins, at most 256 experts", S_(most=256), 8),
    "512": ("set where a reply begins, at most 512 experts", S_(most=512), 8),
    "half250": ("set where a reply begins, the counts fading to half in 250 tokens", S_(half=250), 8),
    "half4000": ("set where a reply begins, the counts fading to half in 4,000 tokens", S_(half=4000), 8),
    "think": ("set where a reply begins, by one count: of the thinking", S_(kinds=(1,)), 8),
    "first": ("set where a reply begins, by earlier replies' first 50 tokens", S_(by="first", k=50, g=4.0), 8),
    "seeded": ("set where a reply begins, the counts seeded from other sessions", lambda S, k: Start(seed=others(S, k, "kind")), 8),
    "again": ("set where a reply begins and where the kind changes", S_(again=True), 8),
    "lend": ("set where a reply begins, and a long piece trades by its own picks again", S_(lend=True), 8),
    "kind": ("by kind as the hot-set study replayed it, a piece by its own picks", lambda S, k: Rule(**qhot.KIND, trades=LONG), 8),
    "fetch": ("VRAM as today; RAM: 1,024 read ahead by the thinking's count", RAM_(fetch=1024), 8),
    "swap": ("RAM: read ahead for the experts the kinds' counts name least", RAM_(swap=True), 8),
    "lately": ("RAM: the same, what was used lately stays", RAM_(swap="lately"), 8),
    "paced": ("RAM: the same, 16 arriving before each token", RAM_(swap="lately", pace=16), 8),
    "ram-early": ("RAM: the same, read ahead when the reply before ends", RAM_(swap="lately", early=True), 8),
    "both": ("VRAM set and RAM read ahead where a reply begins", S_(fetch=FETCH, swap="lately"), 8),
    "both-early": ("both when the reply before ends", S_(fetch=FETCH, swap="lately", early=True), 8),
    "future": ("knows the next 128 tokens, 8 moves a token", lambda S, k: qcoact.Future(*S[k], qcoact.AHEAD), 8),
    "ahead": ("knows the next 128 tokens and uses the read: VRAM set, RAM read ahead", lambda S, k: Ahead(*S[k], qcoact.AHEAD), 8),
}
G = (1.0, 2.0, 4.0)
TUNING = {  # `tune`: on the tuning sessions. VRAM set where a reply begins unless it says more; the count's weight 2 unless it says
    "think": [TODAY] + [(f"by the thinking, weight {g}, through a reply's first 200 tokens", S_(by="think", k=200, g=g), 8) for g in (0.0, *G, 8.0)],
    "k": [(f"by the thinking, weight {g}, through a reply's first {k} tokens", S_(by="think", g=g, k=k), 8) for k in (25, 50, 100) for g in G[:2]],
    "first": [(f"by earlier replies' first {k} tokens, weight {g}, through a reply's first {k}", S_(by="first", g=g, k=k), 8) for k in (50, 200) for g in G],
    "all": [(f"by all written before, weight {g}, through a reply's first {k} tokens", S_(by="all", g=g, k=k), 8) for k in (50, 200) for g in G[:2]],
    "kind": [(f"by the thinking while it thinks, weight {g}", S_(kinds=(1,), g=g), 8) for g in G] + [(f"by the count of the kind being written, weight {g}", S_(g=g), 8) for g in G],
    "again": [(f"by the kind's count, weight {g}, set also where the kind changes", S_(g=g, again=True), 8) for g in G] + [RULES["kind"]],
    "most": [(f"set also where the kind changes, at most {m} experts at once", S_(again=True, most=m), 8) for m in (64, 128, 256, 512)] + [("set also where the kind changes, experts that RAM lacks too", S_(again=True, far=True), 8)],
    "half": [(f"set also where the kind changes, a count fading to half in {h} tokens", S_(again=True, half=h), 8) for h in (250, 500, 2000, 4000)],
    "ram": [(f"VRAM as today; RAM: {f} read ahead by the thinking's count", RAM_(fetch=f), 8) for f in (256, 1024, 2048, 4096)]
    + [(f"RAM: up to {f} read back that memory held when the reply before ended", RAM_(fetch=f, lost=True), 8) for f in (1024, 4096)],
    "swap": [TODAY] + [(f"RAM: up to {f} read ahead for the experts the kinds' counts name least", RAM_(fetch=f, swap=True), 8) for f in (256, 1024, 2048, 4096)]
    + [(f"RAM: up to {f}, what was used lately stays", RAM_(fetch=f, swap="lately"), 8) for f in (1024, 4096)],
}


SHORT = 400  # the replies between two tool results in real sessions have 150 to 400 tokens


# ---- what a reply waits for, and RAM kept through a read

USED = 10  # a token's picks in a layer, each layer's heaviest first (lab/qkeep.py's load)
KEEP = (qkeep.RAM - 2 * qhot.E) // 48  # qwen4.rs `settle`: of a layer a piece is done with, as many stay as RAM holds beside two layers' experts (158)


class Ram(qkeep.Faded):
    """RAM by the engine's rule (lab/qkeep.py's Faded, the store's worth), and for every token of the session what memory
    lacked: its picks (`miss`, what the start study called stood in for), the layers with one (`any`), and the layers whose
    heaviest pick it lacked (`heavy`). Never waiting, the engine waits for a layer's heaviest pick if memory lacks it and
    for no other (qwen4_kernels.rs PICK, `wait` 1): `heavy` is its count of reads waited for.

    `layered`: a piece of more than 8 tokens goes as qwen4.rs's batch reads it, a layer at a time: of a layer, every expert
    the piece picks outside VRAM is in RAM before the layer is computed (those RAM lacks read once for the piece; the
    layer's own stay), and once it is done the ones the piece picked least, all but the KEEP it picked most, make room first
    (`settle`'s `age`); once through, its positions count their uses in order (`piece`'s last loop). Without it a piece
    goes a token at a time, as lab/qhot.py has always replayed it.
    `guard`: N: while a prompt is read, a read takes the place only of an expert a read brought (and no written token has
    used since) or of one no written token has used for N written tokens: of those the least worthy, the aged first; of the
    others only when none of those is left (`forced`).
    `aside`: S: S of RAM's slots hold what reads bring, and a read takes the place only of one of those (while they are
    fewer, of the least worthy of the rest); a written token's read takes the place of one of the rest, and one of the S
    that a written token uses joins the rest: segmented LRU's probation and protection, 2Q's A1in and Am."""

    def __init__(self, n, first, picks, kinds, layered=False, guard=None, aside=0, hold=False):
        super().__init__(n, qkeep.RAM, 400, 0.5)
        self.first, self.flat, self.kinds, self.layered, self.guard, self.aside, self.hold = first, picks.reshape(len(picks), -1), kinds, layered, guard, aside, hold
        self.miss, self.any, self.heavy = (np.zeros(len(kinds), np.int32) for _ in range(3))
        self.w, self.wlast = 0, np.full(n, -10**15)  # written tokens so far, and for every expert the one of its last written use (none: long before any guard)
        self.brought, self.seg, self.aged = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        self.forced = 0

    def token(self, t, r, at):
        i = t - self.first
        written, reading = i >= 0 and self.kinds[i] > 0, i >= 0 and self.kinds[i] == 0
        if written:
            self.wlast[self.flat[i]], self.brought[r], self.seg[r] = self.w, False, False
        if self.guard is None and not self.aside:
            miss = super().token(t, r, at)  # the engine's rule, to the pick
        else:
            miss = ~self.ram[r]
            self.use(t, r, at, miss)
            if reading:
                self.brought[r[miss]], self.seg[r[miss]] = True, self.aside > 0
            self.ram[r] = True
            self.held += int(miss.sum())
            self.room(t, r, reading)
        self.w += written
        if i >= 0:
            lost = at[miss]
            self.miss[i], self.any[i], self.heavy[i] = len(lost), len(np.unique(lost // USED)), int((lost % USED == 0).sum())
        return miss

    def leave(self, ids):
        super().leave(ids)
        self.seg[ids] = False

    def enter(self, t, ids):
        super().enter(t, ids)
        if self.hold:  # read ahead for the reply: a read must not take it either
            self.wlast[ids] = np.maximum(self.wlast[ids], self.w)

    def drop(self, cands, key, k):
        k = min(k, len(cands))
        if k > 0:
            gone = cands[np.argpartition(key, k - 1)[:k]]
            self.ram[gone] = False
            self.held -= k
        return k

    def room(self, t, keep, reading):
        """As many of RAM's experts leave as it holds too many: never those of the current call (store.rs), the aged first."""
        over = self.held - self.size
        if over <= 0:
            return
        held = np.flatnonzero(self.ram)
        held = held[~np.isin(held, keep)]
        key = self.score(t, held) - 1e6 * self.aged[held]
        if reading and self.guard is not None:
            free = self.brought[held] | (self.wlast[held] < self.w - self.guard)
            self.forced += max(0, over - int(free.sum()))
            key = key + 1e9 * ~free
        if not self.aside:
            self.drop(held, key, over)
            return
        seg = self.seg[held]
        first = seg if reading else ~seg  # a read makes room among the reads' slots, a written token among the others
        want = max(0, min(over, int((self.seg & self.ram).sum()) - self.aside)) if reading else over  # a read: its slots past their share
        k = self.drop(held[first], key[first], want)
        self.forced += (want - k) * reading  # the reads' slots all hold the call's own
        self.drop(held[~first], key[~first], over - k)

    def piece(self, t0, rows, hot):
        """A prompt's piece a layer at a time (`layered`). Returns the experts read, by the position that first picked each."""
        reads = np.zeros(len(rows), np.int32)
        for l in range(rows.shape[1] // USED):
            ids, at, uses = np.unique(rows[:, l * USED:(l + 1) * USED].ravel(), return_index=True, return_counts=True)
            out = ~hot[ids]
            ids, at, uses = ids[out], at[out], uses[out]
            lacks = ~self.ram[ids]
            np.add.at(reads, at[lacks] // USED, 1)
            new = ids[lacks]
            self.brought[new], self.seg[new], self.ram[new] = True, self.aside > 0, True
            self.last[ids] = np.maximum(self.last[ids], t0)  # used by the layer's call; its uses count below
            self.held += len(new)
            self.room(t0, ids, True)
            self.aged[ids[np.lexsort((ids, -uses))][KEEP:]] = True
        self.aged[:] = False  # each position's touch below finds every one of them
        for i, row in enumerate(rows):
            at = np.flatnonzero(~hot[row])
            self.use(t0 + i, row[at], at, None)
        return reads


RAMS = {  # `waits`: RAM's rule; VRAM's is the engine's today (8 moves a written token)
    "today": ("the engine today, a piece read a token at a time (the start study's replay)", {}),
    "layered": ("the engine today, a piece read a layer at a time as its batch reads it", dict(layered=True)),
    **{f"guard{n}": (f"a read takes only what reads brought or what written tokens left {n} tokens ago", dict(layered=True, guard=n)) for n in (50, 200, 800, 3200)},
    "guardall": ("a read takes only what reads brought or what no written token has used", dict(layered=True, guard=10**9)),
    **{f"aside{s}": (f"{s} slots for what reads bring, the rest for written tokens", dict(layered=True, aside=s)) for s in (512, 1024, 2048)},
    "tguard200": ("a piece a token at a time, a read takes only ... 200 tokens ago", dict(guard=200)),
    # with the start study's rules where a reply begins (VRAM's rule then theirs)
    "lately": ("RAM read ahead where a reply begins (the study's 'what was used lately stays')", dict(layered=True), RULES["lately"][1]),
    "paced": ("the same, 16 arriving before each token", dict(layered=True), RULES["paced"][1]),
    "lately200": ("that, and a read takes only ... 200 tokens ago", dict(layered=True, guard=200), RULES["lately"][1]),
    "set512": ("VRAM set where a reply begins, at most 512 (the study's)", dict(layered=True), RULES["512"][1]),
    "early": ("RAM read ahead when the reply before ends, before the read (the study's)", dict(layered=True), RULES["ram-early"][1]),
    "early200": ("that, and the read takes neither those nor ... 200 tokens ago", dict(layered=True, guard=200, hold=True), RULES["ram-early"][1]),
}


def waits(S, warm, rows, names, vram=qhot.VRAM):
    """Of each RAM rule on each group, a group's tokens together: of a reply's first 50, 200, 600 tokens and of all of it,
    the share of picks memory lacked (%), the layers a token with a pick memory lacked, the layers a token whose heaviest
    pick it lacked (the engine's waits); by what came before the reply, and for the replies of fewer than SHORT tokens.
    Then of the reads: experts read from the SSD a read token and a read, the reads a rule forced, and the picks memory
    lacked from a reply's 601st token on."""
    for label, group in GROUPS.items():
        group = [k for k in group if k in names]
        if not group:
            continue
        pos, before, size = (np.concatenate(x) for x in zip(*(marks(S[k][1]) for k in group)))
        kinds = np.concatenate([S[k][1] for k in group])
        print(f"{label} ({', '.join(group)}): of a reply's first 50, 200, 600 tokens and of all of it: the picks memory lacked, %; layers a token with one; layers a token whose heaviest it lacked")
        for what, kw, *make in (RAMS[row] for row in rows):
            got, forced = [], 0
            for k in group:
                ram = Ram(qhot.E * 48, len(warm), *S[k], **kw)
                _, reads, _ = replay(*S[k], make[0](S, k) if make else Rule(**qcoact.TODAY), warm, 8, lambda n: ram, vram)
                got.append((ram.miss, ram.any, ram.heavy, reads))
                forced += ram.forced
            miss, any_, heavy, reads = (np.concatenate([g[i] for g in got]) for i in range(4))
            for part, sel in (("every reply", pos >= 0), (f"after {BEFORE[1]}", before == 1), (f"after {BEFORE[2]}", before == 2), (f"at {BEFORE[0]}", before == 0), (f"replies of fewer than {SHORT} tokens", size < SHORT),
                              (f"  of those, after a read of fewer than {LONG}", (size < SHORT) & (before == 1)), (f"  of those, after a read of {LONG} or more", (size < SHORT) & (before == 2)), (f"replies of {SHORT} tokens or more", size >= SHORT)):
                sel = sel & (pos >= 0)
                if not sel.any():
                    continue
                cells = [(100 * miss[m].mean() / 480, any_[m].mean(), heavy[m].mean()) for m in (sel & (pos < w) for w in WINDOWS) if m.any()]
                print(f"  {what[:56]:56} {part:42}" + "".join(f"{a:6.2f}{b:6.2f}{c:6.2f} |" for a, b, c in cells), flush=True)
            read, later = kinds == 0, (pos >= 600)
            print(f"  {'':56} {'the reads: experts read a read token; a read; forced':42}{reads[read].mean():8.2f}{reads[read].sum() / max(1, len(turns(kinds))):9.0f}{forced:7d}"
                  f"   from a reply's 601st token on: lacked {100 * miss[later].mean() / 480:.2f}%, heaviest {heavy[later].mean():.2f}", flush=True)


def rules(S, warm, rows, names, split=None, vram=qhot.VRAM):
    """Each rule on each group of sessions, a group's tokens together; with `split`, apart by what came before the reply
    ("before") or by the reply's length ("short"). `vram`: experts VRAM holds."""
    for label, group in GROUPS.items():
        group = [k for k in group if k in names]
        if not group:
            continue
        pos, before, size = (np.concatenate(x) for x in zip(*(marks(S[k][1]) for k in group)))
        later = np.concatenate([(S[k][1] == 0) & (np.arange(len(S[k][1])) > np.argmax(S[k][1] > 0)) for k in group])  # read after the session's first reply
        print(f"{label} ({', '.join(group)}): VRAM's share of the picks and the share stood in for, %, of a reply's first 50, 200, 600 tokens and of all written;")
        if not split:
            print("    then a reply: experts set into VRAM at once (where it begins and where the kind changes), of those where it begins, of those read from the SSD for it, experts read ahead into RAM;")
            print("    then of the tokens read after the session's first reply: VRAM's share of the picks, %, and experts read from the SSD a token")
        for what, make, moves in rows:
            served, reads, moved = np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(4)
            for k in group:
                rule = make(S, k)
                out = replay(*S[k], rule, warm, moves, qcoact.ram, vram)
                served, reads = np.concatenate([served, out[0]]), np.concatenate([reads, out[1]])
                moved += [out[2][2], getattr(rule, "began", np.nan), out[2][3], getattr(rule, "fetched", 0)]
            parts = {None: [(what, True)], "before": [(f"{what}: after {BEFORE[c]}", before == c) for c in (1, 2, 0)],
                     "short": [(f"{what}: replies of fewer than {SHORT} tokens", size < SHORT), (f"{what}: of {SHORT} or more", size >= SHORT)]}[split]
            for part, sel in parts:
                if ((pos == 0) & sel).any():
                    values = sum((shares(served, reads, (pos >= 0) & (pos < w) & sel)[1::2] for w in WINDOWS), [])
                    more = [] if split else list(moved / (pos == 0).sum()) + [100 * served[later].mean() / 480, reads[later].mean()]
                    print(f"  {part:{118 if split else 82}}" + "".join(f"{v:7.1f}" for v in values) + "".join(f"{v:7.0f}" for v in more[:4]) + "".join(f"{v:7.1f}" for v in more[4:]), flush=True)


def log(paths, ssd=False):
    """The engine's own counts (the server's log with KEYHOLE_TURNS): each reply's tokens, seconds and where its picks found
    their experts, by its length and by the tokens read before it. Never waiting, as the launchers run it: the picks are that mode's.
    With `ssd`, also the SSD's share of the picks (printed to 0.1%) and what it is a token: the layers whose heaviest pick the
    engine read and waited for, its only waits for the SSD."""
    rows, last = [], None  # (read before, written, seconds, VRAM %, stood in for %, SSD %)
    for path in paths:
        for line in open(path, encoding="utf-8", errors="replace"):
            if m := re.match(r"(?:msg|chatcmpl)[_-]\d+: \d+ prompt tokens, (\d+) kept, (\d+) run in .*; (\d+) written in ([\d.]+) s", line):
                last = [-1 if m[1] == "0" else int(m[2]), int(m[3]), float(m[4])]
            elif (m := re.match(r"\s+the (\d+) tokens written before this prompt: VRAM ([\d.]+)%.*SSD ([\d.]+)%.*; ([\d.]+)% stood in for", line)) and last and int(m[1]) == last[1]:
                rows.append(last + [float(m[2]), float(m[4]), float(m[3])])
                last = None
    r = np.array(rows)
    print(f"{len(r)} replies, {int(r[:, 1].sum())} tokens: replies, tokens, tok/s; VRAM's share of their picks and the share stood in for, % (by token)" + ("; the SSD's, %, and as waits a token" if ssd else ""))
    by = lambda m, c: (r[m, c] * r[m, 1]).sum() / max(r[m, 1].sum(), 1)
    line = lambda label, m: print(f"  {label:48}{int(m.sum()):5d}{int(r[m, 1].sum()):8d}{r[m, 1].sum() / max(r[m, 2].sum(), 1e-9):7.1f}{by(m, 3):7.1f}{by(m, 4):7.1f}" + (f"{by(m, 5):7.3f}{4.8 * by(m, 5):7.2f}" if ssd else ""))
    for a, b in ((0, 100), (100, 200), (200, 600), (600, 2000), (2000, 10**9)):
        line(f"replies of {a} to {b - 1} tokens" if b < 10**9 else f"replies of {a} tokens or more", (r[:, 1] >= a) & (r[:, 1] < b))
    short = r[:, 1] < 600
    for label, m in (("the conversation's start (nothing kept)", r[:, 0] < 0), (f"after a read of fewer than {LONG} tokens", (r[:, 0] >= 0) & (r[:, 0] < LONG)), (f"after a read of {LONG} tokens or more", r[:, 0] >= LONG)):
        line(label, m)
        line("  of those, replies of fewer than 600 tokens", m & short)


def _checks():
    kinds = np.array([0] * 300 + [1] * 60 + [0] * 5 + [3] * 700 + [0] * 256 + [2] * 10, np.uint8)
    pos, before, size = marks(kinds)
    assert pos[299] == -1 and pos[300] == 0 and pos[359] == 59 and pos[365] == 0 and pos[1064] == 699 and before[300] == 0 and before[365] == 1 and before[-1] == 2 and size[300] == 60 and size[-1] == 10 and size[0] == 0
    served, reads = np.full(len(kinds), 240), np.full(len(kinds), 48)
    assert shares(served, reads, (pos >= 0) & (pos < 50)) == [110, 50.0, 40.0, 10.0]
    # A stream of replies that each think (from 40 experts a layer of their own) and then call (from 40 others), with reads
    # of yet others between them: where a reply begins VRAM holds what the call before used.
    rng, layers, E = np.random.default_rng(0), 3, qhot.E
    kinds = np.concatenate([[0] * 40] + [[1] * 30 + [3] * 60 + [0] * 12] * 8).astype(np.uint8)
    pools = rng.permuted(np.tile(np.arange(E), (layers, 1)), axis=1)[:, :120].reshape(layers, 3, 40)  # [layer][read, thinking, call]
    ids = np.stack([np.stack([l * E + rng.choice(pools[l, (0, 1, 0, 2)[k]], 10, False) for l in range(layers)]) for k in kinds])
    warm = ids[:40]
    go = lambda rule, ram=150: replay(ids, kinds, rule, warm, 8, lambda n: qcoact.Faded(n, ram, 400, 0.5), vram=90)
    late = (marks(kinds)[0] >= 0) & (marks(kinds)[0] < 10) & (np.arange(len(kinds)) > 130)  # the first 10 tokens of every reply but the first
    first = lambda out: [x[late].mean() for x in out[:2]]
    plain, none = go(Rule(**qcoact.TODAY)), go(Start(most=0, g=0.0))
    assert (plain[0] == none[0]).all() and (plain[1] == none[1]).all() and none[2][2] == 0  # nothing set, nothing read ahead, the count without weight: the engine's rule to the pick
    roomy, placed = go(Rule(**qcoact.TODAY), 400), go(Start(), 400)
    assert first(placed)[0] > first(roomy)[0] + 10 and placed[2][2] > 0 and placed[2][3] == 0, (first(placed), first(roomy))  # the thinking's experts are in VRAM when it starts
    fetched, ahead = go(Start(most=0, fetch=60)), go(Ahead(ids, kinds, 30))
    assert first(fetched)[1] < first(plain)[1] and fetched[2][2] == 0, (first(fetched), first(plain))  # and in RAM, nothing set into VRAM
    assert first(ahead)[0] >= first(placed)[0] and first(ahead)[1] <= first(fetched)[1], (first(ahead), first(placed), first(fetched))
    # Read ahead for RAM's least named: fewer stood in for than today, and no fewer when they arrive two a token; set before the read, VRAM still serves the start.
    swapped, paced = (go(Start(most=0, g=0.0, fetch=60, swap="lately", pace=p)) for p in (None, 2))
    early = go(Start(early=True), 400)
    assert first(swapped)[1] <= first(paced)[1] <= first(plain)[1] and first(swapped)[1] < first(plain)[1] and first(early)[0] > first(roomy)[0] + 10, (first(swapped), first(paced), first(plain), first(early))
    counts, tokens = others({k: (ids, kinds) for k in TUNE}, TUNE[0], "think")[1]
    assert tokens == 4 * 8 * 30 and counts.sum() == tokens * 10 * layers
    # Ram with no rule is the engine's RAM to the pick, and counts what memory lacked; with longer reads (of the read pool,
    # 40 a layer) and a small RAM, keeping what written tokens use through the read lowers what a reply's start lacks.
    keep = lambda **kw: (lambda r: (r, replay(ids, kinds, Rule(**qcoact.TODAY), warm, 8, lambda _: r, vram=90)))(Ram(layers * E, len(warm), ids, kinds, **kw))
    qkeep.RAM, saved = 150, qkeep.RAM  # go()'s
    try:
        r, out = keep()
        assert (out[1] == plain[1]).all() and (out[0] == plain[0]).all() and (r.miss == out[1]).all() and (r.any <= np.minimum(r.miss, layers)).all() and (r.heavy <= r.any).all() and r.heavy.sum() > 0
        long = np.concatenate([[0] * 40] + [[0] * 300 + [1] * 30 + [3] * 60] * 6).astype(np.uint8)
        ids = np.stack([np.stack([l * E + rng.choice(pools[l, (0, 1, 0, 2)[k]], 10, False) for l in range(layers)]) for k in long])
        kinds = long
        late = (marks(kinds)[0] >= 0) & (marks(kinds)[0] < 10) & (np.arange(len(kinds)) > 400)
        lacked = {name: keep(**kw)[0].miss[late].mean() for name, kw in (("token", {}), ("layer", dict(layered=True)), ("guard", dict(layered=True, guard=10**9)), ("aside", dict(layered=True, aside=40)))}
        assert lacked["guard"] < lacked["layer"] and lacked["aside"] < lacked["layer"], lacked
    finally:
        qkeep.RAM = saved


if __name__ == "__main__":
    _checks()
    if len(sys.argv) > 2:
        what, rest = sys.argv[2], sys.argv[3:]
        if what == "log":
            log([a for a in rest if a != "ssd"], "ssd" in rest)
            sys.exit()
        S, warm = qhot.sessions(sys.argv[1])
        names = tuple(a for a in rest if a in S) or tuple(S)
        if what == "same":
            want = dict(real1=57.0, real2=39.9, **{"held-read": 48.9}, qa=62.1, chat=46.4)  # results/archive/placement-history.md, the co-activation study: "the engine today"
            for k in HELD:
                got = shares(*today(S, warm, k), S[k][1] > 0)[1]
                print(f"{k}: {got:.1f}% of the written picks in VRAM; the co-activation study's row: {want[k]}")
                assert round(got, 1) == want[k]
        elif what == "start":
            start(S, warm, names)
        elif what == "know":
            know(S, warm, names)
        elif what == "rules":
            rules(S, warm, [RULES[row] for row in rest[0].split(",")], tuple(a for a in rest[1:] if a in S) or tuple(S), next((a for a in rest[1:] if a in ("before", "short")), None),
                  next((int(a[5:]) for a in rest[1:] if a.startswith("vram=")), qhot.VRAM))
        elif what == "tune":
            rules(S, warm, TUNING[rest[0]], TUNE)
        elif what == "waits":
            waits(S, warm, rest[0].split(","), tuple(a for a in rest[1:] if a in S) or tuple(S), next((int(a[5:]) for a in rest[1:] if a.startswith("vram=")), qhot.VRAM))
    else:
        print("the self-check passed;", __doc__.split("\n\n")[1])
