"""Which experts VRAM should hold when Qwen3.8-Flash-Next writes in a session, and with what warm-up it should start:
VRAM's share of the picks under many rules, by replay of recorded routing. Counts only, no clock, no model.

    python lab/qhot.py                                    the self-check alone
    python lab/qhot.py C rules [1|2] [lru]|tune [1|2|3]|kinds|past|slots|starts|lengths|sizes [nowait] [tuning|held]
    python lab/qhot.py C warm OUT.bin [TOKENS] [NAME ...]   a warm-up file of what the model wrote in sessions, and OUT-kinds.bin

C is results/cache: qwen-hot/NAME-picks.bin and NAME-kinds.bin (lab/qhot_sessions.py's sessions as
`engine run --learn` recorded them, and which tokens the model wrote) and qwen-engine/warm-wiki-1200.bin (the
launchers' warm-up).

A session is replayed as the server sees it (engine/src/qwen4.rs on main 8c98bf4). VRAM starts with the experts the
warm-up used most, which fixes how many each layer has. What the model reads before a reply (a request's new tokens)
goes through in pieces of up to 1,024 tokens: in each layer the piece's most picked experts that VRAM lacks trade places
with the ones it holds that the piece picked least, while the first leads by more than two picks (tiers::bulk); a piece
of up to 8 tokens goes as a step does. What the model writes goes a token at a time, and behind each token up to two of
its own picks move into VRAM, in the layers where they lead most by uses fading to half in 32 tokens (tiers::trades);
the expert that leaves VRAM is read back into RAM. Never waiting, a written token moves nothing (`nowait`).

`Rule` holds what a rule counts and how a piece and a step trade by it; RAM is lab/qkeep.py's (which expert leaves
it). Per written token: the picks VRAM served and the experts read from the SSD; from these a computed time
(8 us a pick in VRAM, 47 in RAM, 470 read: results/drafting.md), which is a count times a constant, never a measurement.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # python -I leaves the script's directory out
import qkeep
from qkeep import E, RAM, VRAM, Faded, Scored, load

LEAD, HALF, AGAIN = 2.0, 32, 25  # tiers.rs's lead and half-life; qwen4.rs's AGAIN
BATCH, SHORT = 1024, 8  # the server's pieces; a run this short goes as a step does
WAIT = 8  # tokens of an answer before VRAM is set for answers (the newlines before a call are an answer of one token)
US = (8, 47, 470)  # a pick by tier, microseconds
TUNE, HELD = ("write-py", "write-web", "rust-read", "py-fix", "shell-doc"), ("real1", "real2", "held-read", "qa", "chat")
CODE = ("write-py", "write-web", "rust-read", "py-fix", "shell-doc")  # the tuning sessions are all of coding


class Rule:
    """What is counted for every expert, and how VRAM trades by it.

    `a`: a piece trades by a * (written uses) + (the piece's picks); 0 is today's (the piece alone), None: a piece
    trades nothing. `hp`: those written uses fade to half in that many written tokens (inf: never).
    `step`: what a step's moves go by: "recent" (today's: every token's uses, fading to half in 32 tokens, a read
    token's counted `c`), "written" (uses by written tokens alone, fading to half in `hs` written tokens), or "worth"
    (log2(1 + that count) - power * log2(2 + written tokens since its last written use): lab/qkeep.py's for RAM).
    `share`: a piece may fill at most this share of a layer's slots. `seed`: the written uses start as the warm-up's
    counts times this (the warm-up taken as written text, as much of it as the count's memory holds).
    `lend`: while it is read, a piece trades by its own picks as today, and when the request is read VRAM is set for
    the reply (by a * (written uses) + (the request's picks), or as `kind` says).
    `kind`: the written uses are kept apart for the model's thinking, its answers and its calls, each fading to half
    in `hp` tokens of its kind. An expert's score is (its uses by written tokens, fading in `hs`) + g * hs / hp * (its
    uses in the kind being written): two estimates of how often it is picked, the second weighted g. A step trades by
    that score. Where the kind changes (a reply begins, with thinking; `</think>`; `<tool_call>`) every expert outside
    VRAM that leads one inside by more than LEAD trades in at once, the largest leads first, at most `burst`; for
    answers once WAIT tokens of one are written."""
    begin, early = None, False  # lab/qstart.py: begin(tokens read, hot, store, switch, now), called where a reply begins: once its request is read, or with `early` before

    def __init__(self, a=0.0, hp=np.inf, step="recent", hs=HALF, c=1.0, power=0.5, share=1.0, lead=LEAD, seed=0.0, lend=False, kind=False, g=1.0, burst=None, trades=0):
        self.a, self.hp, self.fp, self.step, self.fs, self.c, self.power, self.share, self.lead, self.seed, self.lend = a, hp, 0.5 ** (1 / hp), step, 0.5 ** (1 / hs), c, power, share, lead, seed, lend
        self.kind, self.g, self.burst = kind, g * hs / hp, burst
        self.trades = trades  # a piece of fewer tokens trades nothing (qwen4.rs's TRADES, 256, since the study; 0: every piece trades)
        if kind:
            self.step, self.a = "written", (0.0 if lend else None)

    def start(self, counts, tokens):
        """`counts`: the warm-up's picks of every expert, [0] by all its tokens, [1] to [3] by those of each kind; `tokens`: how many of each."""
        seeded = lambda k: self.seed * counts[k] * min(1.0, self.hp / np.log(2) / max(tokens[k], 1))
        n = counts.shape[1]
        self.recent, self.long, self.short, self.last, self.written, self.cur = np.zeros(n), seeded(0), np.zeros(n), np.full(n, -1e9), 0, 1
        self.kinds = [None] + [seeded(k) for k in (1, 2, 3)] if self.kind else None

    def read(self, rows):
        if self.step == "recent":
            for row in rows:
                self.recent *= 0.5 ** (1 / HALF)
                self.recent[row] += self.c

    def wrote(self, row, kind):
        self.written += 1
        self.long *= self.fp
        self.long[row] += 1
        if self.kind:
            self.kinds[kind] *= self.fp
            self.kinds[kind][row] += 1
        if self.step == "recent":
            self.recent *= 0.5 ** (1 / HALF)
            self.recent[row] += 1
        else:
            self.short = self.short * self.fs
            self.short[row] += 1
            self.last[row] = self.written

    def piece(self, uses):
        return uses if not self.a else min(self.a, 1e9) * self.long + uses

    def score(self, kind=None):
        if self.kind:
            return self.short + self.g * self.kinds[kind or self.cur]
        if self.step == "recent":
            return self.recent
        return self.short if self.step == "written" else np.log2(1 + self.short) - self.power * np.log2(2 + self.written - self.last)

    def cands(self, picked, hot, ram):
        """Which experts a step may move into VRAM: today its own picks that VRAM lacks and RAM holds (`ram`: None, any)."""
        return picked[~hot[picked] & (ram[picked] if ram is not None else True)]


def bulk(key, uses, hot, share=1.0):
    """tiers::bulk in every layer, by `key` instead of the piece's picks alone: (ups, downs) to trade before the
    piece's experts are computed, and those to trade after (qwen4.rs: after, if the piece picks the one that leaves
    and the one that comes not AGAIN times more)."""
    now, later = ([], []), ([], [])
    for l in range(len(key) // E):
        ids = np.arange(l * E, (l + 1) * E)
        ups, downs = ids[~hot[ids]], ids[hot[ids]]
        ups, downs = ups[np.argsort(-key[ups], kind="stable")], downs[np.argsort(key[downs], kind="stable")]
        k = min(len(ups), len(downs), int(share * len(downs)))
        k = int((key[ups[:k]] - key[downs[:k]] > LEAD).sum())  # the leads only fall: a count of the first ones
        first = (uses[downs[:k]] == 0) | (uses[ups[:k]] - uses[downs[:k]] > AGAIN)
        for part, sel in ((now, first), (later, ~first)):
            part[0].extend(ups[:k][sel])
            part[1].extend(downs[:k][sel])
    return now, later


def trades(score, cand, hot, most, lead=LEAD):
    """tiers::trades: in each layer the candidate (an expert of `cand`, outside VRAM) with the highest score against
    VRAM's expert with the lowest, if it leads by more than `lead`; the `most` largest leads. Of equals the lower number."""
    layers = len(score) // E
    up = np.full(len(score), -np.inf)
    up[cand] = score[cand]
    up, down = up.reshape(layers, E), np.where(hot, score, np.inf).reshape(layers, E)
    iu, idn, rows = up.argmax(1), down.argmin(1), np.arange(layers)
    leads = up[rows, iu] - down[rows, idn]
    return [(l * E + iu[l], l * E + idn[l]) for l in np.argsort(-leads, kind="stable")[:most] if leads[l] > lead]


def replay(picks, kinds, rule, warm, moves=2, ram=None, vram=VRAM, batch=BATCH, warm_kinds=None):
    """Per token of the session: the picks VRAM served, and with `ram` (a rule of lab/qkeep.py for RAM's experts, given
    the number of experts) the experts read from the SSD; and how many experts moved into VRAM: in pieces, in steps,
    where VRAM is set at once (for a reply, at a change of kind), and of those how many RAM did not hold.
    `warm_kinds`: the kind of each of the warm-up's tokens, if it is of written text (none: each counts for every kind)."""
    flat = picks.reshape(len(picks), -1)
    n, first, layers = picks.shape[1] * E, len(warm), picks.shape[1]
    of = lambda sel: np.bincount(warm[sel].ravel(), minlength=n).astype(float)
    parts = [np.ones(first, bool)] + [np.ones(first, bool) if warm_kinds is None else warm_kinds == k for k in (1, 2, 3)]
    counts = np.stack([of(sel) for sel in parts])
    hot = np.zeros(n, bool)
    hot[np.argsort(-counts[0], kind="stable")[:vram]] = True  # tiers.rs's plan
    rule.start(counts, [int(sel.sum()) for sel in parts])
    served, reads, moved = np.zeros(len(flat), np.int32), np.zeros(len(flat), np.int32), [0, 0, 0, 0]
    store = ram(n) if ram else None

    def use(t, row):  # RAM's part of a token: which of its picks outside VRAM had to be read
        at = np.flatnonzero(~hot[row])
        return int(store.token(first + t, row[at], at).sum()) if store else 0

    def step(t0, t1, most):  # tokens t0 to t1 as a step: computed where the experts are, then the moves by all their picks
        for t in range(t0, t1):
            served[t], reads[t] = hot[flat[t]].sum(), use(t, flat[t])
        cand = rule.cands(np.unique(flat[t0:t1]), hot, store.ram if store else None)
        for up, down in trades(rule.score(), cand, hot, most, rule.lead):
            hot[down], hot[up] = False, True
            moved[1] += 1
            if store:
                store.leave(np.array([up]))
                store.enter(first + t1 - 1, np.array([down]))  # read back into RAM, not waited for

    def switch(score):  # VRAM set at once by `score`: every lead of more than LEAD, the largest first
        pairs = []
        for l in range(layers):
            ids = np.arange(l * E, (l + 1) * E)
            ups, downs = ids[~hot[ids]], ids[hot[ids]]
            ups, downs = ups[np.argsort(-score[ups], kind="stable")], downs[np.argsort(score[downs], kind="stable")]
            k = min(len(ups), len(downs))
            leads = score[ups[:k]] - score[downs[:k]]
            k = int((leads > LEAD).sum())
            pairs += zip(leads[:k].tolist(), ups[:k].tolist(), downs[:k].tolist())
        if rule.burst is not None:
            pairs = sorted(pairs, key=lambda x: -x[0])[:rule.burst]
        ups, downs = np.array([x[1] for x in pairs], np.int64), np.array([x[2] for x in pairs], np.int64)
        hot[downs], hot[ups] = False, True
        moved[2] += len(ups)
        if store:
            moved[3] += int((~store.ram[ups]).sum())
            store.leave(ups)
            store.enter(first + t, downs)  # read back into RAM, not waited for

    for t, row in enumerate(warm.reshape(first, -1)):
        use(t - first, row)
    t, last, run = 0, 1, 0
    while t < len(flat):
        if kinds[t]:  # a written token
            kind = 1 if rule.kind == "one" else int(kinds[t])  # "one": every written token counted alike
            run = run + 1 if kind == last else 1
            last = kind
            if rule.kind and rule.cur != kind and (kind != 2 or run >= WAIT):
                switch(rule.score(kind))
                rule.cur = kind
            rule.wrote(flat[t], kind)
            step(t, t + 1, moves)
            t += 1
            continue
        end = t + int(np.argmax(kinds[t:] > 0)) if (kinds[t:] > 0).any() else len(flat)
        total = np.zeros(n, np.int64)  # the request's picks, piece by piece
        if end < len(flat) and rule.begin and rule.early:  # lab/qstart.py's rules: VRAM and RAM set for the reply before the request is read
            rule.begin(end - t, hot, store, switch, first + t)
        for s in range(t, end, batch):  # what the model reads before its reply, in pieces
            e = min(s + batch, end)
            if e - s <= SHORT:
                rule.read(flat[s:e])
                step(s, e, 2)
                continue
            trading = rule.a is not None and e - s >= rule.trades
            if trading:
                uses = np.bincount(flat[s:e].ravel(), minlength=n)
                total += uses
                now, later = bulk(uses if rule.lend else rule.piece(uses), uses, hot, 1.0 if rule.lend else rule.share)
                hot[now[1]], hot[now[0]] = False, True
            served[s:e] = hot[flat[s:e]].sum(1)
            if trading:
                hot[later[1]], hot[later[0]] = False, True
                moved[0] += len(now[0]) + len(later[0])
                if store:
                    store.leave(np.array(now[0] + later[0], np.int64))
                    if rule.lend:  # what a piece borrows the slots of is read back into RAM, to come again for the reply
                        store.enter(first + s, np.array(now[1] + later[1], np.int64))
            if getattr(store, "layered", False):  # lab/qstart.py's Ram: the piece a layer at a time, as qwen4.rs's batch reads it
                reads[s:e] = store.piece(first + s, flat[s:e], hot)
            else:
                for i in range(s, e):
                    reads[i] = use(i, flat[i])
            rule.read(flat[s:e])
        if end < len(flat) and rule.begin:  # or once it is read
            if not rule.early:
                rule.begin(end - t, hot, store, switch, first + end)
        elif end < len(flat) and rule.kind:  # a reply begins, with thinking
            switch(rule.score(1))
            rule.cur, last, run = 1, 1, 0
        elif end < len(flat) and rule.lend and total.any():  # the reply's VRAM, once the request is read
            switch(rule.piece(total))
        t = end
    assert hot.sum() == min(vram, n)
    return served, reads, moved


def turns(kinds):
    """(first, end) of each reply: a run of written tokens."""
    w = np.concatenate([[0], (kinds > 0).astype(np.int8), [0]])
    return list(zip(np.flatnonzero(np.diff(w) == 1), np.flatnonzero(np.diff(w) == -1)))


def early(kinds, tokens=50):
    """Which tokens are among the first 50 of their reply, where a reply is slowest."""
    mask = np.zeros(len(kinds), bool)
    for a, b in turns(kinds):
        mask[a:min(a + tokens, b)] = True
    return mask


def slots_of(warm, n, vram=VRAM):
    counts = np.bincount(warm.ravel(), minlength=n)
    return np.bincount(np.argsort(-counts, kind="stable")[:vram] // E, minlength=n // E)


def best(counts, slots):
    """The hot set chosen with hindsight: of each layer the experts with the highest counts, as many as it has slots."""
    hot = np.zeros(len(counts), bool)
    order = np.argsort(-counts.reshape(len(slots), E), axis=1, kind="stable")
    for l, k in enumerate(slots):
        hot[l * E + order[l, :k]] = True
    return hot


def bounds(picks, kinds, slots):
    """VRAM's share of the written picks, of all and of each reply's first 50, with the hot set chosen with hindsight
    for each reply by its own picks, and once for the session by all its written picks."""
    flat, n, first = picks.reshape(len(picks), -1), picks.shape[1] * E, early(kinds)
    whole = best(np.bincount(flat[kinds > 0].ravel(), minlength=n), slots)
    hits = np.zeros((2, 2))
    for a, b in turns(kinds):
        own = best(np.bincount(flat[a:b].ravel(), minlength=n), slots)
        hits += [[own[flat[a:b]].sum(), own[flat[a:b][first[a:b]]].sum()], [whole[flat[a:b]].sum(), whole[flat[a:b][first[a:b]]].sum()]]
    return 100 * hits / (flat.shape[1] * np.array([(kinds > 0).sum(), ((kinds > 0) & first).sum()]))


# ---- the report's tables

READ_US, SET_US = 22, 150  # computed: a read token's pick outside VRAM (results/archive/placement-history.md says from what), an expert set into VRAM
KIND = dict(kind=True, hp=1000, hs=100, g=2.0, lend=True)  # chosen on the tuning sessions (`tune`)
RULES = {  # the report's rows: a rule, and the moves a written token makes (0: never waiting, as the engine is today)
    "today, never waiting: a step moves nothing": (lambda: Rule(), 0),
    "today, exact: a piece by its picks, a step 2 moves by recent uses": (lambda: Rule(), 2),
    "today's rule, 4 moves a token": (lambda: Rule(), 4),
    "today's rule, 8 moves a token": (lambda: Rule(), 8),
    "written first: written uses first in a piece, never fading; 2 moves": (lambda: Rule(a=np.inf), 2),
    "written first, 8 moves": (lambda: Rule(a=np.inf), 8),
    "by kind, no moves (never waiting): VRAM set where the kind changes": (lambda: Rule(**KIND), 0),
    "by kind, 2 moves": (lambda: Rule(**KIND), 2),
    "by kind, 8 moves": (lambda: Rule(**KIND), 8),
    "by kind, at most 512 experts set at once, 8 moves": (lambda: Rule(**KIND, burst=512), 8),
}
TODAY, BEST = lambda: Rule(), lambda: Rule(**KIND)


def sessions(c, names=TUNE + HELD):
    c = Path(c) / "qwen-hot"
    out = {}
    for k in names:
        if (c / f"{k}-picks.bin").exists():
            kinds = np.frombuffer((c / f"{k}-kinds.bin").read_bytes(), np.uint8)
            out[k] = (load(c / f"{k}-picks.bin")[:len(kinds)], kinds)
    return out, load(c.parent / "qwen-engine/warm-wiki-1200.bin")


def written_of(S, names, tokens=None, run=50):
    """A warm-up of what the model wrote in the sessions `names`, and the kind of each of its tokens: equal parts in
    runs of 50 tokens by turns (lab/qkeep.py's `mixed`), `tokens` in all (None: the shortest's, times the sessions)."""
    parts = [(S[k][0][S[k][1] > 0], S[k][1][S[k][1] > 0]) for k in names if k in S]
    tokens = tokens or len(parts) * min(len(p) for p, _ in parts)
    return qkeep.mixed([p for p, _ in parts], tokens, run), qkeep.mixed([k for _, k in parts], tokens, run)


def measure(picks, kinds, rule, warm, moves, ram=None, **kw):
    """Of one replay: VRAM's share of the written picks, of each reply's first 50 tokens', of the read tokens' (%);
    experts moved into VRAM a reply by its pieces, a written token by its steps, a reply at once (and of those, how
    many RAM lacked); and with `ram`: experts read from the SSD a written token (all, first 50), the computed ms of a
    written token (all, first 50: its experts by tier, and SET_US a move of its step), and the computed seconds of the
    session's experts: read, written (moves included), set at once (SET_US each, and a read for each RAM lacked)."""
    served, reads, moved = replay(picks, kinds, rule, warm, moves, ram, **kw)
    w, r = kinds > 0, kinds == 0
    f, replies = w & early(kinds), max(len(turns(kinds)), 1)
    out = [100 * served[m].mean() / 480 for m in (w, f, r)] + [moved[0] / replies, moved[1] / w.sum(), moved[2] / replies, moved[3] / replies]
    if ram:
        us = lambda m: served[m] * US[0] + (480 - served[m] - reads[m]) * US[1] + reads[m] * US[2]
        stepped = moved[1] * SET_US / w.sum()  # a written token's moves, microseconds
        out += [reads[w].mean(), reads[f].mean(), (us(w).mean() + stepped) / 1e3, (us(f).mean() + stepped) / 1e3, (480 - served[r]).sum() * READ_US / 1e6, (us(w).sum() + moved[1] * SET_US) / 1e6,
                (moved[2] * SET_US + moved[3] * US[2]) / 1e6]
    return out


def shares(kinds, served):
    """VRAM's share of the picks, %: of the written tokens, of each reply's first 50, of the read tokens."""
    return [100 * served[m].mean() / 480 if m.any() else np.nan for m in (kinds > 0, (kinds > 0) & early(kinds), kinds == 0)]


def line(label, values, digits=1):
    print(f"  {label:58}" + "".join(f"{v:9.{digits}f}" for v in values), flush=True)


def head(names, extra=("tuning", "held out")):
    print(" " * 60 + "".join(f"{k[:9]:>9}" for k in (*names, *extra)), flush=True)


def means(S, values):
    names = list(S)
    tune, held = [v for k, v in zip(names, values) if k in TUNE], [v for k, v in zip(names, values) if k in HELD]
    return list(values) + [np.mean(tune) if tune else np.nan, np.mean(held) if held else np.nan]


LABELS = ("VRAM's share of the written picks, %", "of each reply's first 50", "of the read tokens' picks", "experts a reply's pieces move into VRAM", "experts a written token's step moves", "experts set at once, a reply",
          "of those, RAM lacked", "experts read from the SSD a written token", "the same, each reply's first 50", "computed ms a written token (experts and moves)", "the same, each reply's first 50",
          "computed s of the session's experts: reading", "writing", "setting VRAM at once")


def sizes(S, warm):
    """VRAM's share of the written picks by how many experts VRAM holds (today's rule; a step moving nothing, and 8):
    what room freed in VRAM would be worth (512 experts are 1.4 GB)."""
    ram = lambda n: Faded(n, RAM, 400, 0.5)
    for vram in (VRAM, VRAM + 512, VRAM + 768, VRAM + 1536):
        for moves in (0, 8):
            print(f"{vram} experts in VRAM, {moves} moves a token")
            head(S)
            out = [shares(kinds, replay(picks, kinds, Rule(), warm, moves=moves, ram=ram, vram=vram)[0]) for picks, kinds in S.values()]
            line("VRAM's share of the written picks, %", means(S, [x[0] for x in out]))
            line("of each reply's first 50", means(S, [x[1] for x in out]))


def rules(S, warm, part=0, lru=False):
    """The report's main table: every rule on every session, RAM by the rule about to be the engine's (`lru`: today's)."""
    n, ram = 48 * E, (lambda n: Scored(n, RAM)) if lru else (lambda n: Faded(n, RAM, 400, 0.5))
    print(f"VRAM {VRAM} experts, RAM {RAM}: {'the one unused the longest leaves (today)' if lru else 'uses fading in 400 tokens against the time unused'}; warm-up: the article")
    rows = list(RULES.items())
    for label, (make, moves) in rows[:5] if part == 1 else rows[5:] if part == 2 else rows:
        print(label)
        head(S)
        out = [measure(picks, kinds, make(), warm, moves, ram) for picks, kinds in S.values()]
        for i, what in enumerate(LABELS):
            line(what, means(S, [x[i] for x in out]), 2)
    if part < 2:
        b = [bounds(picks, kinds, slots_of(warm, n)) for picks, kinds in S.values()]
        print("the bounds on VRAM's share of the written picks, %, and of each reply's first 50")
        head(S)
        for i, what in enumerate(("the hot set chosen with hindsight for each reply", "chosen once for the session")):
            line(what, means(S, [x[i, 0] for x in b]))
            line("  the same set, of each reply's first 50", means(S, [x[i, 1] for x in b]))


def tune(S, warm, part=0):
    """The tuning sessions only: the moves, each constant of the rule by kind varied alone, and the forms tried. With RAM
    (by the rule about to be the engine's), so that what it costs to set VRAM at once is counted: the computed
    seconds of all the tuning sessions' experts, read, written and set, are what the constants were chosen by."""
    S = {k: v for k, v in S.items() if k in TUNE}
    ram = lambda n: Faded(n, RAM, 400, 0.5)
    first = dict(a=8, hp=2000, step="written", hs=100)
    K = lambda **kw: Rule(**{**KIND, **kw})
    ways = [[(f"today's rule, {m} moves", Rule(), m) for m in (0, 1, 2, 4, 8, 16)] + [(f"by kind, {m} moves", K(), m) for m in (0, 2, 4, 8)],
            [(f"8 moves; a step's lead {l}", Rule(lead=l), 8) for l in (0.5, 1.0)] + [("8 moves; a read token's picks not counted in a step", Rule(c=0.0), 8), ("8 moves; a step by written uses fading in 32", Rule(step="written", hs=32), 8),
                                                                                         ("8 moves; a step by written uses fading in 100", Rule(step="written", hs=100), 8), ("8 moves; a step by worth (half 100, power 0.5)", Rule(step="worth", hs=100, lead=0.5), 8),
                                                                                         ("8 moves; a piece trades nothing", Rule(a=None), 8), ("written first, 2 moves", Rule(a=np.inf), 2), ("written first, 8 moves", Rule(a=np.inf), 8),
                                                                                         ("written first (worth 8, fading 2,000), a step by written uses, 8 moves", Rule(**first), 8), ("the same, lent while read", Rule(**first, lend=True), 8)],
            [(f"by kind, 8 moves: at most {b} experts set at once", K(burst=b), 8) for b in (0, 32, 128, 512)] + [(f"by kind, no moves: at most {b} set at once", K(burst=b), 0) for b in (32, 128, 512)]
            + [("by kind, 8 moves: a piece trades nothing", K(lend=False), 8), ("one kind, 8 moves: every written token counted alike", K(kind="one"), 8), ("one kind, no moves", K(kind="one"), 0)],
            [(f"by kind, 8 moves: the kind's uses weighted {g}", K(g=g), 8) for g in (0.5, 1.0, 4.0, 8.0)] + [(f"by kind, 8 moves: the kind's uses fade to half in {h}", K(hp=h), 8) for h in (250, 500, 2000, np.inf)]
            + [(f"by kind, 8 moves: written uses fade to half in {h}", K(hs=h), 8) for h in (32, 50, 200)]][part]
    print("the tuning sessions: VRAM's share of the written picks, %, by session; then their mean; each reply's first 50; the read tokens; experts a written token's step moves;")
    print("experts set at once a reply, and of those RAM lacked; computed seconds of all the sessions' experts: read, written, set, together")
    head(S, ("mean", "first 50", "read", "stepped", "set", "lacked", "s read", "s written", "s set", "s all"))
    for label, rule, moves in ways:
        out = np.array([measure(picks, kinds, rule, warm, moves, ram) for picks, kinds in S.values()])
        line(label, out[:, 0].tolist() + out[:, [0, 1, 2, 4, 5, 6]].mean(0).tolist() + out[:, 11:14].sum(0).tolist() + [out[:, 11:14].sum()])


def kinds_table(S, warm, moves):
    """Do the picks of what is read, of the thinking, of the answers and of the calls differ? The hot set chosen with
    hindsight for one kind of token (of a session; a layer's slots as the warm-up gives them), serving another kind."""
    n, names = 48 * E, ("read", "thinking", "answers", "calls", "all written", "first 50")
    slots, total = slots_of(warm, n), np.zeros((7, 6, 2))
    masks = lambda kinds: [kinds == 0, kinds == 1, kinds == 2, kinds == 3, kinds > 0, (kinds > 0) & early(kinds)]
    for picks, kinds in S.values():
        flat = picks.reshape(len(picks), -1)
        sets = [best(np.bincount(flat[a].ravel(), minlength=n), slots) if a.sum() >= 100 else None for a in masks(kinds)] + [best(np.bincount(warm.ravel(), minlength=n), slots)]
        for i, hot in enumerate(sets):
            for j, m in enumerate(masks(kinds)):
                if hot is not None and m.sum() >= 100:
                    total[i, j] += [hot[flat[m]].mean(), 1]
    print("the hot set chosen for a session's tokens of one kind (rows) serves this share of the picks of its tokens of another (columns), %; mean of the sessions with 100 tokens of both")
    head([k.replace("all written", "written") for k in names], ())
    for i, k in enumerate((*names, "the article (the launchers' warm-up)")):
        line(f"chosen for: {k}", 100 * total[i, :, 0] / np.maximum(total[i, :, 1], 1))
    print("the hot set chosen on what the OTHER tuning sessions wrote (a held-out session: all of them), by kind, serves of a session's written picks of that kind, %")
    head(S)
    for label, sel in (("all written, one hot set", lambda k: k > 0), ("thinking", lambda k: k == 1), ("answers", lambda k: k == 2), ("calls", lambda k: k == 3)):
        row = []
        for name, (picks, kinds) in S.items():
            others = [S[o][0][sel(S[o][1])].reshape(-1) for o in TUNE if o != name and o in S]
            m = sel(kinds)
            row.append(100 * best(np.bincount(np.concatenate(others), minlength=n), slots)[picks.reshape(len(picks), -1)[m]].mean() if others and m.sum() >= 100 else np.nan)
        line(label, row + [np.nanmean([v for k, v in zip(S, row) if k in TUNE]), np.nanmean([v for k, v in zip(S, row) if k in HELD])])


def past(S, warm, moves):
    """Why the bound is out of reach: what the past knows of a reply. Of the picks of every reply but a session's
    first, the share a hot set serves that was chosen with hindsight on the reply itself (the bound), on the reply
    before, on everything written before, on what was written before of the same kind (a set for each kind, used for
    the reply's tokens of that kind), and on the reply's own first 50 tokens."""
    n, slots = 48 * E, slots_of(warm, 48 * E)
    print("the share of a reply's picks, %, that a hot set serves chosen on: itself; the reply before; all written before; all written before of each token's kind; its own first 50 tokens")
    head((), ("itself", "before", "earlier", "by kind", "its 50"))
    for name, (picks, kinds) in S.items():
        flat, t, hits = picks.reshape(len(picks), -1), turns(kinds), np.zeros(6)
        of = lambda mask: best(np.bincount(flat[mask].ravel(), minlength=n), slots)
        for i in range(1, len(t)):
            (a, b), earlier = t[i], np.arange(len(kinds)) < t[i][0]
            rows, sets = flat[a:b], [of(slice(a, b)), of(slice(*t[i - 1])), of(earlier & (kinds > 0)), None, of(slice(a, min(a + 50, b)))]
            by_kind = sum(int((of(earlier & (kinds == k)) if (earlier & (kinds == k)).sum() >= 50 else sets[2])[rows[kinds[a:b] == k]].sum()) for k in (1, 2, 3))
            hits += [sets[0][rows].sum(), sets[1][rows].sum(), sets[2][rows].sum(), by_kind, sets[4][rows].sum(), rows.size]
        if hits[5]:
            line(name, 100 * hits[:5] / hits[5])


def slots_table(S, warm, moves):
    """Should the slots a layer has follow what is written? The bounds with the slots as three warm-ups give them."""
    n = 48 * E
    ways = {"as the article gives them (today)": slots_of(warm, n), "the same number in every layer": np.full(48, VRAM // 48 + 1), "as what the tuning sessions wrote gives them": slots_of(written_of(S, TUNE)[0], n)}
    print("slots a layer has; then the two bounds on VRAM's share of the written picks (for each reply; once for the session), %")
    head(S)
    for label, slots in ways.items():
        b = [bounds(picks, kinds, slots) for picks, kinds in S.values()]
        print(f"  {label}: {slots.min()} to {slots.max()} slots a layer; by eighths of the layers {[int(x.sum()) for x in np.array_split(slots, 8)]}")
        line("    for each reply", means(S, [x[0, 0] for x in b]))
        line("    once for the session", means(S, [x[1, 0] for x in b]))
    b = [bounds(picks, kinds, slots_of(picks[kinds > 0], n)) for picks, kinds in S.values()]
    line("  as its own written tokens give them: for each reply", means(S, [x[0, 0] for x in b]))
    line("    once for the session", means(S, [x[1, 0] for x in b]))


def starts(S, warm, moves, lengths=False):
    """What the warm-up is worth: each held-out session from several starts, under today's rule and under the
    rule by kind, its counts seeded from the warm-up or not: VRAM's share over the first reply, the first three, all.
    (`moves`: 8 a written token, or none.)"""
    held = {k: v for k, v in S.items() if k in HELD}
    if lengths:
        ways = {f"what the tuning sessions wrote, {n:,} tokens": written_of(S, TUNE, n) for n in (250, 500, 1000, 2000, 4000)}
        ways["what the tuning sessions wrote, all of it"] = written_of(S, TUNE, 10**6)
    else:
        both = written_of(S, TUNE, 10**6)
        ways = {"the article, 1,200 tokens (the launchers')": (warm, None), "what the tuning sessions wrote": both, "the same, its kinds not told": (both[0], None),
                "what the two write sessions wrote": written_of(S, ("write-py", "write-web"), 10**6), "what the three read sessions wrote": written_of(S, ("rust-read", "py-fix", "shell-doc"), 10**6)}
    for label, (w, wk) in ways.items():
        print(f"{label} ({len(w)} tokens), {moves} moves: VRAM's share of the written picks, %: the first reply, the first three, the session")
        head(held, ("held out",))
        for rule_label, make in ((("by kind, seeded", lambda: Rule(**KIND, seed=1.0)),) if lengths else (("today's rule", TODAY), ("by kind, not seeded", BEST), ("by kind, seeded", lambda: Rule(**KIND, seed=1.0)))):
            out = []
            for picks, kinds in held.values():
                served, t = replay(picks, kinds, make(), w, moves, warm_kinds=wk)[0], turns(kinds)
                part = lambda k: 100 * np.concatenate([served[a:b] for a, b in t[:k]]).mean() / 480
                out.append([part(1), part(3), part(len(t))])
            for i, what in enumerate(("first reply", "first three", "session")):
                line(f"{rule_label}: {what}", [x[i] for x in out] + [np.mean([x[i] for x in out])])


def _checks():
    rng = np.random.default_rng(0)
    layers, tokens, n = 4, 400, 4 * E
    # A stream with a drifting set of favourites per layer where the model reads, and other, lasting ones where it writes.
    kinds = np.zeros(tokens, np.uint8)
    for a, b, k in ((60, 100, 1), (100, 130, 3), (133, 135, 2), (260, 330, 1), (330, 400, 2)):
        kinds[a:b] = k
    p = lambda t, l: np.roll(np.arange(1, E + 1.0) ** -1.2, 7 * l + (150 if kinds[t] else 3 * (t // 20))) / (np.arange(1, E + 1.0) ** -1.2).sum()
    ids = np.stack([np.stack([l * E + rng.choice(E, 10, False, p=p(t, l)) for l in range(layers)]) for t in range(tokens)])
    warm, flat = ids[:40], ids.reshape(tokens, -1)
    assert turns(kinds) == [(60, 130), (133, 135), (260, 400)] and early(kinds, 5).sum() == 12
    # Today's rule against tiers.rs written out plainly: Recent, bulk and trades, one expert at a time.
    hot = np.zeros(n, bool)
    hot[np.argsort(-np.bincount(warm.ravel(), minlength=n), kind="stable")[:40]] = True
    score, seen, now, want = [0.0] * n, [0] * n, 0, []

    def of(i):
        return score[i] * 2 ** (-(now - seen[i]) / HALF)

    def token(row):
        nonlocal now
        now += 1
        for i in row:
            score[i], seen[i] = of(i) + 1, now

    def moves(cand, most):
        pairs = []
        for l in range(layers):
            up = [(-of(i), i) for i in sorted(set(cand)) if i // E == l and not hot[i]]
            down = [(of(i), i) for i in range(l * E, (l + 1) * E) if hot[i]]
            if up and down and -min(up)[0] - min(down)[0] > LEAD:
                pairs.append((min(up)[0] + min(down)[0], min(up)[1], min(down)[1]))
        for _, u, d in sorted(pairs)[:most]:
            hot[d], hot[u] = False, True

    t = 0
    while t < tokens:
        if kinds[t]:
            want.append(int(hot[flat[t]].sum()))
            token(flat[t])
            moves(flat[t], 2)
            t += 1
            continue
        end = next((i for i in range(t, tokens) if kinds[i]), tokens)
        for s in range(t, end, 64):
            e = min(s + 64, end)
            if e - s <= SHORT:
                want.extend(int(hot[flat[i]].sum()) for i in range(s, e))
                for i in range(s, e):
                    token(flat[i])
                moves(flat[s:e].ravel(), 2)
                continue
            uses = np.bincount(flat[s:e].ravel(), minlength=n)
            later = []
            for l in range(layers):
                up = sorted((i for i in range(l * E, (l + 1) * E) if not hot[i]), key=lambda i: (-uses[i], i))
                down = sorted((i for i in range(l * E, (l + 1) * E) if hot[i]), key=lambda i: (uses[i], i))
                for u, d in zip(up, down):
                    if not uses[u] - uses[d] > LEAD:
                        break
                    if uses[d] == 0 or uses[u] - uses[d] > AGAIN:
                        hot[d], hot[u] = False, True
                    else:
                        later.append((u, d))
            want.extend(int(hot[flat[i]].sum()) for i in range(s, e))
            for u, d in later:
                hot[d], hot[u] = False, True
            for i in range(s, e):
                token(flat[i])
        t = end
    served, reads, moved = replay(ids, kinds, Rule(), warm, vram=40, batch=64)
    assert served.tolist() == want and moved[0] > 20 and moved[1] > 20, (moved, np.flatnonzero(served != np.array(want))[:5])
    # With RAM, the same picks from VRAM under today's rule for RAM (a token's pick is in RAM when its moves are made), and reads counted.
    with_ram = replay(ids, kinds, Rule(), warm, ram=lambda n: Scored(n, 120), vram=40, batch=64)
    assert (with_ram[0] == served).all() and with_ram[1][kinds > 0].sum() > 0
    # One prompt, then a reply without moves: lab/qkeep.py's replay (one batch, by the prompt's counts) serves the same from VRAM.
    one = np.zeros(tokens - 40, np.uint8)
    one[60:] = 1
    theirs = qkeep.replay(ids[40:], 60, lambda n, size, flat: Scored(n, size), warm, moves=0, ram=120, vram=40)[:, 1]
    assert (replay(ids[40:], one, Rule(), warm, moves=0, vram=40, batch=10**9)[0][60:] == theirs).all()
    # No rule beats the hindsight bound of a session whose hot set never changes; a rule that protects what was written beats today's here.
    slots = slots_of(warm, n, 40)
    b = bounds(ids, kinds, slots)
    still = shares(kinds, replay(ids, kinds, Rule(a=None), warm, moves=0, vram=40)[0])
    assert slots.sum() == 40 and b[0, 0] >= b[1, 0] >= still[0] and best(np.bincount(flat[kinds > 0].ravel(), minlength=n), slots).sum() == 40
    today, kept = (shares(kinds, replay(ids, kinds, r, warm, vram=40, batch=64)[0]) for r in (Rule(), Rule(a=8, hp=2000, step="written", hs=100)))
    assert kept[0] > today[0] and kept[2] < today[2], (today, kept)
    # Seeded with the warm-up's counts, written uses first: a first piece of another text moves nothing, where today's moves many.
    piece = lambda rule: replay(ids[200:260], np.zeros(60, np.uint8), rule, warm, vram=40, batch=64)[2][0]
    assert piece(Rule(a=np.inf, seed=1.0)) == 0 < piece(Rule())
    w, wk = written_of({"a": (ids, kinds), "b": (ids[::-1], kinds[::-1])}, ("a", "b"), 100)
    assert len(w) == 100 and (w[:50] == ids[kinds > 0][:50]).all() and (wk[:50] == kinds[kinds > 0][:50]).all()
    # By kind: lent, a piece reads with today's VRAM; VRAM is set where the kind changes; and never waiting it serves more than today's.
    lent, moved = replay(ids, kinds, Rule(kind=True, hp=200, hs=50, lend=True), warm, vram=40, batch=64)[::2]
    assert moved[2] > 0 and shares(kinds, lent)[2] > 0.9 * today[2] and shares(kinds, lent)[0] > today[0]
    still = [shares(kinds, replay(ids, kinds, r, warm, moves=0, vram=40, batch=64, warm_kinds=kinds[:40])[0])[0] for r in (Rule(), Rule(kind=True, hp=200, hs=50, seed=1.0))]
    assert still[1] > still[0], still


if __name__ == "__main__":
    _checks()
    if len(sys.argv) > 3 and sys.argv[2] == "warm":
        S, _ = sessions(sys.argv[1])
        names = tuple(sys.argv[5:]) or TUNE
        out, kinds = written_of(S, names, int(sys.argv[4]) if len(sys.argv) > 4 else None)
        qkeep.write(sys.argv[3], out)
        Path(sys.argv[3]).with_name(Path(sys.argv[3]).stem + "-kinds.bin").write_bytes(kinds.tobytes())
        print(f"{sys.argv[3]}: {len(out)} written tokens of {', '.join(k for k in names if k in S)}, in runs of 50 by turns; thinking {(kinds == 1).sum()}, answers {(kinds == 2).sum()}, calls {(kinds == 3).sum()}")
    elif len(sys.argv) > 2:
        flags = {"nowait", "lru", "tuning", "held", "1", "2", "3"}
        S, warm = sessions(sys.argv[1], TUNE if "tuning" in sys.argv else HELD if "held" in sys.argv else TUNE + HELD)
        moves, part = 0 if "nowait" in sys.argv else 8, max([int(a) for a in sys.argv if a in ("1", "2", "3")] + [0])
        for what in (a for a in sys.argv[2:] if a not in flags):
            {"rules": lambda: rules(S, warm, part, "lru" in sys.argv), "tune": lambda: tune(S, warm, part), "kinds": lambda: kinds_table(S, warm, moves), "past": lambda: past(S, warm, moves),
             "slots": lambda: slots_table(S, warm, moves), "starts": lambda: starts(S, warm, moves), "lengths": lambda: starts(S, warm, moves, True),
             "sizes": lambda: sizes(S, warm)}[what]()
    else:
        print("the self-check passed;", __doc__.split("\n\n")[1])
