"""Whether knowing which experts are picked together (co-activation) would put more of a reply's picks in VRAM on
Qwen3.8-Flash-Next: by replay of recorded routing. Counts only, no clock, no model.

    python lab/qcoact.py                                  the self-check alone
    python lab/qcoact.py C same                           one known row of the hot-set study, to the digit
    python lab/qcoact.py C pairs [tune] [NAME ...]        what a token's other picks say of a layer's picks, beside frequency and recency
    python lab/qcoact.py C misses [WINDOW] [NAME ...]     of the picks VRAM lacks, which the rule's count names and which co-activation
    python lab/qcoact.py C rules ROW[,ROW] [NAME ...]     VRAM's share of the written picks under a rule (ROW: a key of RULES)
    python lab/qcoact.py C tune WHAT [NAME ...]           the constants, on the tuning sessions

C is results/cache: lab/qhot.py's sessions (qwen-hot/) and lab/qkeep.py's texts (qwen-keep/, qwen-long/),
the texts taken as sessions of one prompt (their first 1,000 tokens; `reply`: its own 1,354) and one reply.

The replay is lab/qhot.py's (the server's pieces and steps, tiers.rs's bulk and trades), with what the engine has added since
that study: a piece ranks what was written first (`a=inf`) and a piece of fewer than 256 tokens trades nothing (`trades=256`);
a step moves 8 experts a token, each in VRAM from the next token on.

A co-activation table is counted on other recordings than the one replayed (the five tuning sessions and three texts; for one
of those, the others): for every expert a of a layer, how much more often each expert b of the same layer is picked by the next
token (or the next WINDOW tokens) than b is picked at all, P(b | a) - P(b). `Co` adds the votes of a token's picks to the rule's
own count; a step then trades by the sum, among its own picks (the partners' worth raised) or among all that RAM holds
(partners moved in ahead); with `slow` it adds a second, slower count of the expert's own instead, which needs no table.
`Future` is the rule that knows what the next tokens pick. `Watch` is the engine's rule, measured as it runs.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # python -I leaves the script's directory out
import qhot
from qhot import HALF, HELD, TUNE, Rule, replay, turns
from qkeep import E, RAM, VRAM, Faded, load

START = 600  # a reply's start: replies shorter than this have 47 to 49% of their picks in VRAM, long ones 58 to 60 (results/writing.md)
TEXTS = {"wiki": 1000, "rust": 1000, "doc": 1000, "python": 1000, "prose": 1000, "reply": 1354}  # the keep study's, and each one's prompt
POOL = TUNE + ("wiki", "rust", "doc")  # what a table is counted on: the tuning sets of both studies
TEST = HELD + ("python", "prose", "reply")  # never counted in a table
TODAY = dict(a=np.inf, trades=256)  # qwen4.rs on main 5b92f35: `standing`, TRADES
BT, BL = 16.0, 16.0  # `pairs`: the weight of the token before's votes and of the layer before's beside the count (`pairs tune`)
WINDOW, BETA, FADE = 32, 3.0, 1  # `rules`: a table of the next WINDOW tokens, its votes weighed BETA beside the count and fading to half in FADE tokens (`tune ahead32` and the like)
NEXT, AHEAD, SHRINK = 1.0, 128, 5.0  # the votes' weight with a table of the next token alone (`tune ahead1`); how far `Future` looks (`tune future`); a row of a table is shrunk toward P(b) by this many uses
SLOW, G = 400, 0.1  # an expert's second count of its own, and its weight beside the first (`tune slow`)


def data(c):
    S, warm = qhot.sessions(c)
    for k, prompt in TEXTS.items():
        picks = load(Path(c) / ("qwen-long/wiki-2150-routing.npz" if k == "wiki" else f"qwen-keep/{k}-picks.bin"))
        kinds = np.ones(len(picks), np.uint8)
        kinds[:prompt] = 0
        S[k] = (picks, kinds)
    return S, warm


def counts(picks, window=1):
    """[layer][a][b]: of the tokens that pick expert a, how many are followed by a token that picks b of the same layer; with
    `window`, the mean of that over the next `window` tokens. `window` 0: b of the next layer, by the same token (the last
    layer's rows stay empty)."""
    x = picks % E
    (tokens, layers), rows = x.shape[:2], np.arange(len(x))[:, None]
    out = np.zeros((layers, E, E), np.float32)

    def one(l):
        o = np.zeros((tokens, E), np.float32)
        o[rows, x[:, l]] = 1
        return o

    for l in range(layers - (window == 0)):
        a = one(l)
        if window:
            before = np.concatenate([np.zeros((1, E), np.float32), np.cumsum(a, 0)])  # [k]: the picks of the tokens before k
            out[l] = a.T @ (before[np.minimum(rows[:, 0] + window + 1, tokens)] - before[1:]) / window
        else:
            out[l] = a.T @ one(l + 1)
    return out


def excess(c, keep=None):
    """From counts: P(b | a) - P(b), a's row shrunk toward P(b) by SHRINK uses. `keep`: only each a's `keep` largest stay
    (what an engine would hold: `keep` partners an expert)."""
    uses, pairs_ = c.sum(2, keepdims=True) / 10, np.maximum(c.sum((1, 2), keepdims=True), 1) / 100  # tokens that picked a; pairs of tokens counted
    often = c.sum(1, keepdims=True) / 10 / pairs_
    w = (c + SHRINK * often) / (uses + SHRINK) - often
    if keep:
        np.put_along_axis(w, np.argpartition(w, E - keep, axis=2)[:, :, :E - keep], 0, 2)
        w[w < 0] = 0
    return w


KEPT = {}


def table(S, name, window=1, keep=None):
    """The table for the recording `name`: `excess` of the counts of every recording of the pool but itself."""
    if (name, window, keep) not in KEPT:
        if window not in KEPT:
            KEPT[window] = sum(counts(S[k][0], window) for k in POOL)
        KEPT[name, window, keep] = excess(KEPT[window] - counts(S[name][0], window) if name in POOL else KEPT[window], keep)
    return KEPT[name, window, keep]


# ---- the rules

class Co(Rule):
    """The engine's rule with co-activation: behind every token each of its picks votes for its partners (W[layer][pick]),
    the votes fade to half in `half` tokens, and a step trades by count + beta * votes.
    `ahead`: a step may move any expert RAM holds, not only the token's own picks: a partner comes before it is picked.
    `reads`: what the model reads votes too. `online`: no table from elsewhere: the session's own tokens are counted as they pass.
    `slow`: no co-activation but a second count of the expert's own, its uses by written tokens fading to half in SLOW
    tokens, weighed `slow` beside the first: what the same foresight costs without a table."""

    def __init__(self, W=None, beta=BETA, ahead=False, reads=True, online=False, half=FADE, slow=0.0, **kw):
        super().__init__(**{**TODAY, **kw})
        self.W, self.beta, self.any, self.reads, self.online, self.fade, self.g = W, beta, ahead, reads, online, 0.5 ** (1 / half), slow

    def start(self, counts_, tokens):
        super().start(counts_, tokens)
        n = counts_.shape[1]
        self.votes, self.at, self.slow = np.zeros(n, np.float32), np.arange(n // E)[:, None], np.zeros(n)
        if self.online:
            self.co, self.uses, self.seen, self.before = np.zeros((n // E, E, E), np.float32), np.zeros((n // E, E), np.float32), 0, None

    def vote(self, row):
        x = (row % E).reshape(-1, 10)
        self.votes *= self.fade
        if not self.online:
            if self.W is not None:
                self.votes += self.W[self.at, x].sum(1).ravel()
            return
        if self.before is not None:
            self.co[self.at[:, :, None], self.before[:, :, None], x[:, None, :]] += 1
        self.uses[self.at, x] += 1
        self.seen, self.before = self.seen + 1, x
        often = self.uses / self.seen
        rows = (self.co[self.at, x] + SHRINK * often[:, None]) / (self.uses[self.at, x][:, :, None] + SHRINK) - often[:, None]
        self.votes += rows.sum(1).ravel()

    def read(self, rows):
        super().read(rows)
        for row in rows if self.reads or self.online else ():
            self.vote(row)

    def wrote(self, row, kind):
        super().wrote(row, kind)
        self.vote(row)
        self.slow *= 0.5 ** (1 / SLOW)
        self.slow[row] += 1

    def score(self, kind=None):
        return super().score(kind) + self.beta * self.votes + self.g * self.slow

    def cands(self, picked, hot, ram):
        return super().cands(np.arange(len(hot)) if self.any else picked, hot, ram)


class Window:
    """What the tokens ahead pick: `ahead[e]` is how often the next `window` tokens, the written ones of them, pick e."""

    def window_start(self, flat, kinds, window, n):
        self.flat, self.w, self.window, self.t, self.ahead = flat, kinds > 0, window, 0, np.zeros(n)
        for s in range(min(window, len(flat))):
            self.ahead[flat[s]] += self.w[s]

    def passed(self, tokens):
        for _ in range(tokens):
            for s, sign in ((self.t, -1), (self.t + self.window, 1)):
                if s < len(self.flat) and self.w[s]:
                    self.ahead[self.flat[s]] += sign
            self.t += 1


class Future(Rule, Window):
    """The rule that knows the future, with the engine's limits: a step trades by how often the next `window` written tokens
    pick each expert, any expert of the model for the layer's VRAM expert they pick least (`own`: only the token's own picks may come)."""

    def __init__(self, picks, kinds, window, own=False, **kw):
        super().__init__(**{**TODAY, "lead": 0.0, **kw})
        self.session, self.own = (picks.reshape(len(picks), -1), kinds, window), own

    def start(self, counts_, tokens):
        super().start(counts_, tokens)
        self.window_start(*self.session, counts_.shape[1])

    def read(self, rows):
        super().read(rows)
        self.passed(len(rows))

    def wrote(self, row, kind):
        super().wrote(row, kind)
        self.passed(1)

    def score(self, kind=None):
        return self.ahead

    def cands(self, picked, hot, ram):
        return picked[~hot[picked]] if self.own else np.flatnonzero(~hot)


class Watch(Co, Window):
    """The engine's rule as it is (the votes are kept and not used), measured behind every written token that a written
    token follows. `caught[i][j]`: of the next token's picks that VRAM lacks, how many are among their layer's K[j] first
    experts outside VRAM by score i (the rule's count; the votes; count + beta * votes; the votes and not the count).
    `brings[i]`: how often the next `far` written tokens pick the expert a move would bring, each layer's first outside VRAM
    by: the count among the token's own picks (today's move), the count, the votes, count + beta * votes, the future; and the
    one that would leave, VRAM's lowest count."""
    K = (1, 4, 10)

    def __init__(self, W, picks, kinds, beta=NEXT, far=32, every=1):
        super().__init__(W, beta=0.0)
        self.session, self.every, self.b = (picks.reshape(len(picks), -1), kinds, far), every, beta
        self.caught, self.lacked, self.brings, self.steps = np.zeros((4, len(self.K))), 0, np.zeros(6), 0

    def start(self, counts_, tokens):
        super().start(counts_, tokens)
        self.window_start(*self.session, counts_.shape[1])

    def read(self, rows):
        super().read(rows)
        self.passed(len(rows))

    def wrote(self, row, kind):
        super().wrote(row, kind)
        self.passed(1)

    def cands(self, picked, hot, ram):
        t = self.t  # the token that follows
        if t < len(self.flat) and self.w[t] and self.w[t - 1] and t % self.every == 0:
            layers = len(hot) // E
            out = lambda s: np.where(hot, -np.inf, s).reshape(layers, E)
            count, votes = out(self.recent), out(self.votes)
            both, lack = out(self.recent + self.b * self.votes), self.flat[t][~hot[self.flat[t]]]
            for j, k in enumerate(self.K):
                top = []
                for s in (count, votes, both):
                    mask = np.zeros((layers, E), bool)
                    np.put_along_axis(mask, np.argpartition(-s, k, axis=1)[:, :k], True, 1)
                    top.append(mask.ravel())
                self.caught[:, j] += [m[lack].sum() for m in (*top, top[1] & ~top[0])]
            self.lacked += len(lack)
            own = np.full(len(hot), -np.inf)
            mine = picked[~hot[picked]]
            own[mine] = self.recent[mine]
            first = lambda s: self.ahead[np.arange(layers) * E + s.reshape(layers, E).argmax(1)].mean()
            self.brings += [first(own), first(count), first(votes), first(both), first(out(self.ahead)), first(np.where(hot, -self.recent, -np.inf))]
            self.steps += 1
        return super().cands(picked, hot, ram)


# ---- the tables

def early(kinds):
    return (kinds > 0) & qhot.early(kinds, START)


def shares(kinds, served):
    """VRAM's share of the written picks, %: of all, of each reply's first START tokens, of the rest."""
    w, first = kinds > 0, early(kinds)
    return [100 * served[m].mean() / 480 if m.any() else np.nan for m in (w, first, w & ~first)]


def hindsight(picks, kinds, slots):
    """The hot-set study's bound: for each reply the hot set chosen with hindsight on its own picks, no limit on moves."""
    flat, n, served = picks.reshape(len(picks), -1), picks.shape[1] * E, np.zeros(len(picks))
    for a, b in turns(kinds):
        served[a:b] = qhot.best(np.bincount(flat[a:b].ravel(), minlength=n), slots)[flat[a:b]].sum(1)
    return served


ram = lambda n: Faded(n, RAM, 400, 0.5)  # RAM by the rule the engine has since the keep study
W = table
RULES = {  # what `rules` replays: (label, the rule for a session, moves a written token)
    "study": ("the hot-set study's rule, 8 moves (its table's fourth row)", lambda S, k: Rule(), 8),
    "today": ("the engine today: written first in a piece, short pieces trade nothing, 8 moves", lambda S, k: Rule(**TODAY), 8),
    "raise": (f"co-activation, a table of the next {WINDOW} tokens: the partners' worth raised, a step moves its own picks", lambda S, k: Co(W(S, k, WINDOW)), 8),
    "ahead": ("the same table: partners moved in ahead, any expert RAM holds", lambda S, k: Co(W(S, k, WINDOW), ahead=True), 8),
    "ahead16": ("the same, 16 partners an expert kept", lambda S, k: Co(W(S, k, WINDOW, 16), ahead=True), 8),
    "next": ("partners moved in ahead by a table of the next token alone", lambda S, k: Co(W(S, k), beta=NEXT, ahead=True), 8),
    "online": ("the same, the table counted in the session itself as it passes", lambda S, k: Co(online=True, ahead=True, beta=NEXT), 8),
    "self": (f"partners moved in ahead by a table of the session itself, counted with hindsight (the next {AHEAD} tokens, weight 10)", lambda S, k: Co(excess(counts(S[k][0], AHEAD)), beta=10.0, ahead=True), 8),
    "slow": (f"no table: the count and a second one of the expert's own, its written uses fading in {SLOW} tokens", lambda S, k: Co(beta=0.0, slow=G), 8),
    "both": ("the partners' worth raised and the second count", lambda S, k: Co(W(S, k, WINDOW), slow=G), 8),
    "own": (f"knows the next {AHEAD} tokens, a step moves its own picks", lambda S, k: Future(*S[k], AHEAD, own=True), 8),
    "future": (f"knows the next {AHEAD} tokens, any expert, 8 moves", lambda S, k: Future(*S[k], AHEAD), 8),
    "future16": ("the same, 16 moves", lambda S, k: Future(*S[k], AHEAD), 16),
}


def rules(S, warm, rows, names):
    print(f"VRAM's share of the written picks, %: all; each reply's first {START} tokens; the rest. VRAM {VRAM} experts, RAM {RAM}; then experts a written token's step moves")
    for row in rows:
        if row == "hindsight":
            print("the hot set chosen with hindsight for each reply, no limit on moves (the study's bound)")
            for k in names:
                qhot.line(k, shares(S[k][1], hindsight(*S[k], qhot.slots_of(warm, 48 * E))))
            continue
        label, make, moves = RULES[row]
        print(label)
        for k in names:
            served, _, moved = replay(*S[k], make(S, k), warm, moves, ram)
            qhot.line(k, shares(S[k][1], served) + [moved[1] / (S[k][1] > 0).sum()])


def tune(S, warm, what, names):
    """The constants, on the tuning sessions (each with the table of the pool's others)."""
    co = lambda window, b, h, **kw: (f"a table of the next {window} tokens; votes fading to half in {h} tokens, their weight {b}", lambda S, k: Co(W(S, k, window), beta=b, half=h, **kw))
    grid = lambda window, **kw: [co(window, b, h, **kw) for h, bs in ((1, (0.3, 1.0, 3.0)), (32, (0.03, 0.1, 0.3))) for b in bs]
    own = lambda window, b: (f"a table of the session itself, the next {window} tokens; the votes' weight {b}", lambda S, k: Co(excess(counts(S[k][0], window)), beta=b, half=1, ahead=True))
    ways = {**{f"ahead{w}": grid(w, ahead=True) for w in (1, 32, 128, 512)}, "raise32": grid(32),
            "more": [co(w, b, 1, ahead=True) for w in (128, 512) for b in (10.0, 30.0)],
            "raisemore": [co(32, b, 1) for b in (10.0, 30.0)],
            "slow": [(f"no table: count + {g} * the expert's uses by written tokens fading in {SLOW}", lambda S, k, g=g: Co(beta=0.0, slow=g)) for g in (0.03, 0.1, 0.3)]
            + [(f"the same {g}, and the table of the next 32 tokens (weight 3.0)", lambda S, k, g=g: Co(W(S, k, 32), slow=g)) for g in (0.1,)],
            "self": [own(w, b) for w in (1, 128) for b in (1.0, 3.0, 10.0)],
            "any": [("the count alone, any expert RAM holds", lambda S, k: Co(beta=0.0, ahead=True))],
            "online": [(f"the table counted in the session itself as it passes, the votes' weight {b}", lambda S, k, b=b: Co(online=True, ahead=True, beta=b, half=1)) for b in (0.3, 1.0, 3.0)],
            "reads": [("a table of the next 128 tokens, weight 3.0; what is read does not vote", lambda S, k: Co(W(S, k, 128), beta=3.0, half=1, ahead=True, reads=False))],
            "future": [(f"knows the future: the next {w} tokens, lead {l}", lambda S, k, w=w, l=l: Future(*S[k], w, lead=l)) for w, l in ((8, 0.0), (32, 0.0), (64, 0.0), (128, 0.0), (128, 2.0), (256, 0.0), (512, 0.0), (2048, 0.0))],
            "future16": [(f"knows the future: the next {w} tokens, 16 moves", lambda S, k, w=w: Future(*S[k], w)) for w in (128, 512)]}
    ways = [w for part in what.split(",") for w in ways[part]]
    print(f"VRAM's share of the written picks, %, by session; then their mean, and the mean of each reply's first {START} tokens")
    qhot.head(names, ("mean", "start"))
    for label, make in ways:
        out = [shares(S[k][1], replay(*S[k], make(S, k), warm, 16 if "16 moves" in label else 8, ram)[0]) for k in names]
        qhot.line(label, [x[0] for x in out] + [np.mean([x[0] for x in out]), np.nanmean([x[1] for x in out])])


def pairs(S, names, grid=False, most=2000):
    """What a token's other picks say of a layer's ten picks: the share of them among the layer's first 10 and first 53
    experts (53: a layer's slots in VRAM) by frequency in other recordings, by the rule's own count (uses fading to half
    in 32 tokens, before the token), by co-activation, and by both. Layers 1 to 47; written tokens, `most` of each session."""
    ways = [(f"count + {b} * votes of the token before", b, 0.0) for b in (8.0, 16.0, 32.0, 64.0)] + [(f"count + {b} * votes of the layer before", 0.0, b) for b in (8.0, 16.0, 32.0, 64.0)] if grid else \
        [("the rule's count (recency)", 0.0, 0.0), ("count and the token before's votes", BT, 0.0), ("count and the layer before's votes", 0.0, BL), ("count and both", BT, BL)]
    labels = ([] if grid else ["frequency in other recordings", "the token before's votes alone", "the layer before's votes alone"]) + [w[0] for w in ways]
    print("the share of a layer's ten picks among its first 10 experts, and its first 53, by each score, %")
    for name in names:
        picks, kinds = S[name]
        wt, wl, freq = table(S, name), table(S, name, 0), sum(np.bincount(S[k][0].ravel(), minlength=48 * E) for k in POOL if k != name).reshape(48, E).astype(float)
        x, flat, at = picks % E, picks.reshape(len(picks), -1), np.arange(48)[:, None]
        test = np.flatnonzero(kinds > 0)
        test = set(test[test > 0][::max(1, len(test) // most)].tolist())
        count, hits = np.zeros(48 * E), np.zeros((len(labels), 2))
        for u in range(len(x)):
            if u in test:
                r, vt, vl = count.reshape(48, E), wt[at, x[u - 1]].sum(1), np.zeros((48, E))
                vl[1:] = wl[at[:-1], x[u, :-1]].sum(1)
                scores = ([] if grid else [freq, vt, vl]) + [r + bt * vt + bl * vl for _, bt, bl in ways]
                for i, s in enumerate(scores):
                    for j, k in enumerate((10, 53)):
                        mask = np.zeros((48, E), bool)
                        np.put_along_axis(mask, np.argpartition(-s, k, axis=1)[:, :k], True, 1)
                        hits[i, j] += mask[at[1:], x[u, 1:]].sum()
            count *= 0.5 ** (1 / HALF)
            count[flat[u]] += 1
        print(f"{name}: {len(test)} written tokens")
        for label, h in zip(labels, 100 * hits / (len(test) * 470)):
            qhot.line(label, h)


def misses(S, warm, names, window=1):
    far = max(32, window)
    print(f"the engine's rule, 8 moves; a table of the next {window} token(s). Of a written token's picks that VRAM lacks, the share among their layer's first 1, 4, 10 experts outside VRAM by each score, %;")
    print(f"then how often the next {far} written tokens pick the expert a move would bring: each layer's first outside VRAM by each choice, and the one that would leave")
    for name in names:
        rule = Watch(W(S, name, window), *S[name], NEXT if window == 1 else BETA, far, every=max(1, (S[name][1] > 0).sum() // 3000))
        served = replay(*S[name], rule, warm, 8, ram)[0]
        print(f"{name}: VRAM {shares(S[name][1], served)[0]:.1f}% of the written picks; {rule.steps} tokens looked at, {rule.lacked / max(rule.steps, 1):.0f} picks a token outside VRAM")
        for label, row in zip(("the rule's count", "co-activation's votes", "count + votes", "the votes and not the count"), 100 * rule.caught / max(rule.lacked, 1)):
            qhot.line(label, row)
        qhot.line("a move brings: today's, by count, votes, both, future; leaves", rule.brings / max(rule.steps, 1), 2)


def _checks():
    rng = np.random.default_rng(0)
    layers, tokens, n = 3, 600, 3 * E
    # counts and excess on four tokens of one layer: a's partner is the b that follows it.
    tiny = np.zeros((4, 1, 10), np.int64)
    tiny[:, 0] = np.arange(10) + 10 * (np.arange(4) % 2)[:, None]
    c = counts(tiny)
    assert c.sum() == 300 and c[0, 0, 10] == 2 and c[0, 10, 0] == 1 and c[0, 0, 0] == 0 and counts(np.concatenate([tiny, tiny + E], 1), 0)[0, 0, 0] == 2 and counts(tiny, 3)[0, 0, 10] == 1
    assert excess(c)[0, 0, 10] > 0 > excess(c)[0, 0, 0] and (excess(c, keep=3)[0, 0] > 0).sum() <= 3
    # A stream of topics: a topic lasts 40 tokens and picks from its own 30 experts a layer, and a topic's experts are the
    # same wherever it returns. The table of another stream of the same topics names a topic's experts from its first picks.
    topics = np.stack([np.stack([rng.choice(E, 30, False) for _ in range(layers)]) for _ in range(12)])

    def stream(seed):
        g = np.random.default_rng(seed)
        order = [g.integers(12) for _ in range(tokens // 40)]
        return np.stack([np.stack([l * E + g.choice(topics[order[t // 40], l], 10, False) for l in range(layers)]) for t in range(tokens)])

    ids, other, kinds = stream(1), stream(2), np.zeros(tokens, np.uint8)
    kinds[300:] = 1
    warm, w = ids[:40], excess(counts(other))
    go = lambda rule, moves=8: shares(kinds, replay(ids, kinds, rule, warm, moves, vram=90)[0])[0]
    today, raised, ahead, online, own, future = go(Rule(**TODAY)), go(Co(w)), go(Co(w, ahead=True)), go(Co(online=True, ahead=True)), go(Future(ids, kinds, 32, own=True)), go(Future(ids, kinds, 32))
    assert today < ahead <= future and today <= own <= future and today < online, (today, raised, ahead, online, own, future)
    # Without votes Co is the engine's rule to the pick; a short piece trades nothing; Watch moves as today and counts.
    plain = replay(ids, kinds, Co(w, beta=0.0), warm, 8, vram=90)[0]
    assert (plain == replay(ids, kinds, Rule(**TODAY), warm, 8, vram=90)[0]).all()
    short = np.zeros(200, np.uint8)
    assert replay(ids[300:500], short, Rule(trades=256), warm, vram=90)[2][0] == 0 < replay(ids[300:500], short, Rule(), warm, vram=90)[2][0]
    watch = Watch(w, ids, kinds)
    assert (replay(ids, kinds, watch, warm, 8, vram=90)[0] == plain).all() and watch.steps == 299 and (watch.caught[:3, 0] <= watch.caught[:3, 2]).all()
    assert watch.brings[4] >= watch.brings[:4].max() and (watch.caught[3] <= watch.caught[1]).all()
    # The window: what the next 32 written tokens pick, at every token.
    win = Window()
    win.window_start(ids.reshape(tokens, -1), kinds, 32, n)
    win.passed(290)
    assert (win.ahead == np.bincount(ids[300:322].ravel(), minlength=n)).all()
    assert hindsight(ids, kinds, qhot.slots_of(warm, n, 90))[kinds > 0].mean() / 30 >= 0 and shares(kinds, plain)[1] <= 100


if __name__ == "__main__":
    _checks()
    if len(sys.argv) > 2:
        S, warm = data(sys.argv[1])
        what, rest = sys.argv[2], sys.argv[3:]
        names = lambda default, skip=0: tuple(a for a in rest[skip:] if a in S) or default
        if what == "same":
            want = dict(real1=57.04, real2=39.90, **{"held-read": 46.71}, qa=65.34, chat=40.97)  # qwen-hot/q_rules_1_held.log: today's rule, 8 moves a token
            for k in HELD:
                got = shares(S[k][1], replay(*S[k], Rule(), warm, 8, ram)[0])[0]
                print(f"{k}: {got:.2f}% of the written picks in VRAM; the hot-set study's log: {want[k]:.2f}")
                assert round(got, 2) == want[k]
        elif what == "pairs":
            pairs(S, names(TUNE if "tune" in rest else TEST), "tune" in rest)
        elif what == "misses":
            misses(S, warm, names(TEST), int(rest[0]) if rest and rest[0].isdigit() else 1)
        elif what == "rules":
            rules(S, warm, rest[0].split(","), names(TUNE + TEST, 1))
        elif what == "tune":
            tune(S, warm, rest[0], names(TUNE, 1))
    else:
        print("the self-check passed;", __doc__.split("\n\n")[1])
