"""What each tier policy would serve on Qwen3.8-Flash-Next, from recorded routing alone.

    python lab/qtiers.py WARM.bin [OTHER.bin PROMPT_TOKENS]

WARM.bin and OTHER.bin are routing traces as `engine run --learn` writes them for this model
(tokens x layers x 10 picks). The first is cut in two halves, warm-up and test; the second is
another text whose first PROMPT_TOKENS are its prompt.

Counts only, no clock: which share of a token's 480 expert picks is in VRAM, in RAM, or has to
come from the SSD, for a hot set that stays, one that follows use, and one set from the prompt.
Routing is exact, so it does not depend on the tiers that recorded it.
"""
import sys
from collections import OrderedDict

import numpy as np

E = 512
VRAM, RAM = 3021, 7201  # experts at a context of 32,768 (results/drafting.md); RAM's 20 GB


def trace(path):
    b = open(path, "rb").read()
    layers, tokens, used, experts = (int(x) for x in np.frombuffer(b[:16], "<u4"))
    assert experts == E
    picks = np.frombuffer(b[16:], "<u2").reshape(tokens, layers, used).astype(np.int64)
    return picks + (np.arange(layers) * E)[None, :, None]  # ids: layer * 512 + expert


def distinct(ids, sizes):
    """Experts a layer needs for B consecutive tokens, on average."""
    tokens, layers, _ = ids.shape
    for size in sizes:
        if size > tokens:
            continue
        counts = [len(np.unique(ids[t:t + size, l])) for t in range(0, tokens - size + 1, max(1, size // 2)) for l in range(layers)]
        print(f"  {size:5} tokens together: {np.mean(counts):6.1f} of 512 experts a layer, {np.mean(counts) * layers * 2.7648 / 1024:5.1f} GB of experts in all")


def start(warm):
    """VRAM: the most used of the warm-up. RAM: its last used that VRAM does not hold, oldest first."""
    counts = np.bincount(warm.ravel(), minlength=warm.shape[1] * E)
    vram = set(np.argsort(-counts, kind="stable")[:VRAM].tolist())
    ram = OrderedDict()
    for i in warm.reshape(-1)[::-1]:
        i = int(i)
        if i not in vram and i not in ram:
            ram[i] = None
            if len(ram) == RAM:
                break
    return vram, OrderedDict((i, None) for i in reversed(ram))


def run(ids, vram, ram, moves=0, lead=2.0, half=32, bulk=0, never=False, prompt=0):
    """Shares by tier of the picks of the tokens after `bulk` (or after `prompt`, tokens that pass
    through the tiers one at a time without being counted). `moves`: trades a token while writing
    (a layer's best scored expert in RAM for its worst in VRAM, while it leads by `lead`).
    `bulk`: the first tokens are a prompt read in a batch, after which each layer trades its most
    picked experts in by the prompt's own counts. `never`: a pick not held is replaced, and admitted."""
    vram, ram = set(vram), OrderedDict(ram)
    layers = ids.shape[1]
    score = np.zeros(layers * E)
    seen = dict(vram=0, ram=0, ssd=0, moved=0)

    def touch(i, count):
        if i in vram:
            seen["vram"] += count
        elif i in ram:
            ram.move_to_end(i)
            seen["ram"] += count
        else:
            seen["ssd"] += count  # read from the SSD (never waiting: substituted now, held from the next token on)
            ram[i] = None
            if len(ram) > RAM:
                ram.popitem(last=False)

    def trade(l, counts, most):
        """Up to `most` trades in layer l by `counts`."""
        ins = sorted((i for i in range(l * E, l * E + E) if i not in vram and counts[i] > 0), key=lambda i: -counts[i])
        outs = sorted((i for i in range(l * E, l * E + E) if i in vram), key=lambda i: counts[i])
        n = 0
        for up, down in zip(ins, outs):
            if n == most or counts[up] - counts[down] <= lead:
                break
            vram.discard(down)
            vram.add(up)
            ram.pop(up, None)  # the one that came leaves RAM; the one that left leaves memory
            n += 1
        return n

    if bulk:
        counts = np.bincount(ids[:bulk].ravel(), minlength=layers * E).astype(float)
        for i in ids[:bulk].reshape(-1):
            touch(int(i), 0)  # the prompt's experts pass through RAM
        for l in range(layers):
            seen["moved"] += trade(l, counts, E)
        score += counts
    for t in range(bulk, ids.shape[0]):
        if t % half == 0:
            score *= 0.5
        for i in ids[t].reshape(-1):
            touch(int(i), int(t >= prompt))
        np.add.at(score, ids[t].ravel(), 1.0)
        if moves:
            # the layers where a trade gains most, `moves` of them
            gains = []
            for l in range(layers):
                held = [i for i in range(l * E, l * E + E) if i in vram]
                cand = [i for i in range(l * E, l * E + E) if i in ram]
                if held and cand:
                    up, down = max(cand, key=lambda i: score[i]), min(held, key=lambda i: score[i])
                    gains.append((score[up] - score[down], l))
            for gain, l in sorted(gains, reverse=True)[:moves]:
                if gain > lead:
                    seen["moved"] += trade(l, score, 1)
    n = seen["vram"] + seen["ram"] + seen["ssd"]
    return f"VRAM {100 * seen['vram'] / n:4.1f}%, RAM {100 * seen['ram'] / n:4.1f}%, {'substituted' if never else 'SSD'} {100 * seen['ssd'] / n:4.1f}% ({seen['ssd'] / (ids.shape[0] - max(bulk, prompt)):5.1f} experts a token); {seen['moved']} moves"


def main():
    wiki = trace(sys.argv[1])
    print("how many experts a batch needs:")
    distinct(wiki, (1, 8, 16, 32, 64, 128, 256, 512, 1024))
    first, rest = wiki[:600], wiki[600:]
    vram, ram = start(first)
    print("the same article: warm-up on its first 600 tokens, shares over the next 600")
    print("  hot set stays                  ", run(rest, vram, ram))
    print("  2 moves a token                ", run(rest, vram, ram, moves=2))
    print("  4 moves a token                ", run(rest, vram, ram, moves=4))
    print("  8 moves a token                ", run(rest, vram, ram, moves=8))
    best = set(np.argsort(-np.bincount(rest.ravel(), minlength=48 * E), kind="stable")[:VRAM].tolist())
    print("  hindsight's hot set            ", run(rest, best, ram))
    if len(sys.argv) > 2:
        other = trace(sys.argv[2])
        vram, ram = start(wiki)
        p = int(sys.argv[3])
        print(f"another text ({other.shape[0]} tokens, the first {p} its prompt): warm-up on the article, shares over what is written")
        print("  hot set stays                  ", run(other, vram, ram, prompt=p))
        print("  2 moves a token from the prompt on", run(other, vram, ram, moves=2, prompt=p))
        print("  prompt in a batch with its bulk moves, then none", run(other, vram, ram, bulk=p))
        print("  the same, then 2 moves a token ", run(other, vram, ram, bulk=p, moves=2))
        print("  the same, then 8 moves a token ", run(other, vram, ram, bulk=p, moves=8))
        best = set(np.argsort(-np.bincount(other[p:].ravel(), minlength=48 * E), kind="stable")[:VRAM].tolist())
        print("  hindsight's hot set            ", run(other, best, ram, prompt=p))


def _checks():
    ids = (np.arange(4 * 2 * 3).reshape(4, 2, 3) % 5) + (np.arange(2) * E)[None, :, None]
    global VRAM, RAM
    keep = VRAM, RAM
    VRAM, RAM = 2, 3
    vram, ram = start(ids)
    assert len(vram) == 2 and len(ram) <= 3 and not vram & set(ram)
    out = run(ids, vram, ram)
    assert out.startswith("VRAM") and "moves" in out
    VRAM, RAM = keep


if __name__ == "__main__":
    _checks()
    main()
