"""What never waiting for the SSD would stand in for on Qwen3.8-Flash-Next, from an exact pass's routing.

    python lab/qnowait.py ROUTING.npz [PROMPT_TOKENS]

ROUTING.npz holds an exact lab pass's picks and their weights ([token][layer][10], heaviest first).
The first PROMPT_TOKENS (default: half) are a prompt read in a batch: VRAM takes its most picked
experts, RAM the rest by last use. The other tokens are written one at a time: a pick that neither
tier holds is "missing" and its expert is in RAM from the next token on. Counts and weights, no
clock, and the routing is the exact model's (a mode that stands in for experts would route a little
differently after the first one). It answers how much of a layer's weight a token loses to stand-ins,
and what waiting only for the heaviest missing experts would cost and save.
"""
import sys
from collections import OrderedDict

import numpy as np

E = 512
VRAM, RAM = 2700, 7201  # experts beside batches of up to 1,354 at a context of 32,768 (results/drafting.md)


def replay(picks, weights, prompt, wait_top=0):
    """Per written token-layer: (picks missing, weight missing, picks waited for)."""
    tokens, layers, used = picks.shape
    ids = picks.astype(np.int64) + (np.arange(layers) * E)[None, :, None]
    counts = np.bincount(ids[:prompt].ravel(), minlength=layers * E)
    vram = np.zeros(layers * E, bool)
    vram[np.argsort(-counts, kind="stable")[:VRAM]] = True
    ram = OrderedDict()
    for i in ids[:prompt].ravel():
        if not vram[i]:
            ram[int(i)] = None
            ram.move_to_end(int(i))
    while len(ram) > RAM:
        ram.popitem(last=False)
    out = np.zeros((tokens - prompt, layers, 3))
    for t in range(prompt, tokens):
        arrived = []
        for l in range(layers):
            for rank in range(used):
                i = int(ids[t, l, rank])
                if vram[i]:
                    continue
                if i in ram:
                    ram.move_to_end(i)
                elif rank < wait_top:
                    out[t - prompt, l, 2] += 1  # waited for: computed as picked
                    arrived.append(i)
                else:
                    out[t - prompt, l, 0] += 1
                    out[t - prompt, l, 1] += weights[t, l, rank]
                    arrived.append(i)
        for i in arrived:  # read behind the token, held from the next one on
            ram[i] = None
        while len(ram) > RAM:
            ram.popitem(last=False)
    return out


def report(name, out):
    missing, weight, waited = out[..., 0], out[..., 1], out[..., 2]
    per_token = lambda x: x.sum(1).mean()
    print(f"{name:34} waits a token {per_token(waited):5.1f} | stand-ins a token {per_token(missing):5.1f} ({100 * missing.sum() / (out.shape[0] * out.shape[1] * 10):4.1f}% of picks)"
          f" | a layer loses {100 * weight.mean():4.2f}% of its weight on average; over 20% in {100 * (weight > 0.2).mean():4.2f}% of layers, over 50% in {100 * (weight > 0.5).mean():4.2f}%")


def main(path, prompt=None):
    data = np.load(path)
    picks, weights = data["picks"], data["weights"]
    assert (np.diff(weights, axis=-1) <= 1e-6).all(), "weights are heaviest first"
    prompt = int(prompt) if prompt else picks.shape[0] // 2
    print(f"{picks.shape[0]} tokens, the first {prompt} a prompt; VRAM {VRAM} experts, RAM {RAM}")
    exact = replay(picks, weights, prompt, wait_top=10)
    print(f"{'exact (waits for every one)':34} waits a token {exact[..., 2].sum(1).mean():5.1f}")
    for top in (0, 1, 3, 5):
        report(f"never waiting{'' if top == 0 else f', but for the {top} heaviest'}", replay(picks, weights, prompt, wait_top=top))


def _checks():
    global VRAM, RAM
    keep = VRAM, RAM
    VRAM, RAM = 1, 2
    picks = np.array([[[0, 1]], [[0, 1]], [[2, 3]], [[2, 0]]], np.uint16)  # 4 tokens, 1 layer, 2 picks
    weights = np.tile(np.array([0.75, 0.25], np.float32), (4, 1, 1))
    out = replay(picks, weights, prompt=2)
    # VRAM holds expert 0, RAM expert 1. Token 2 picks 2 and 3: both missing. Token 3 picks 2 (now in RAM) and 0 (VRAM).
    assert out[0, 0].tolist() == [2, 1.0, 0] and out[1, 0].tolist() == [0, 0, 0], out
    out = replay(picks, weights, prompt=2, wait_top=1)
    assert out[0, 0].tolist() == [1, 0.25, 1], out  # the heavier one is waited for
    VRAM, RAM = keep


if __name__ == "__main__":
    _checks()
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
