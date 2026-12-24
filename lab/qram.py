"""Which expert should leave RAM on Qwen3.8-Flash-Next: reads from the SSD a token under several rules, from an exact pass's routing.

    python lab/qram.py ROUTING.npz [PROMPT_TOKENS]

ROUTING.npz holds an exact pass's picks ([token][layer][10]). The first PROMPT_TOKENS (default 1000)
are a prompt: VRAM takes its most picked experts and keeps them, RAM what it used last. The other
tokens are written one at a time, and a pick neither holds is read from the SSD into RAM, where it
takes the place of the expert the rule names. Counts only, no clock: exact mode waits for every one
of these reads, and nothing but how many experts RAM holds, and which, changes their number.

Rules: the one unused the longest (what the store does); the same with a newly read expert counted
as already unused for a while until it is used again (it must earn its place); the one used least
lately, each use fading; and the one needed furthest in the future, which no engine can know: the bound.
"""
import heapq
import sys

import numpy as np

E = 512
VRAM = 2553  # experts beside batches of up to 1,354 at a context of 32,768 with the indexer (results/drafting.md)


def replay(ids, prompt, ram_size, rule, arg=0.0):
    tokens, layers, used = ids.shape
    counts = np.bincount(ids[:prompt].ravel(), minlength=layers * E)
    vram = np.zeros(layers * E, bool)
    vram[np.argsort(-counts, kind="stable")[:VRAM]] = True
    flat = ids.reshape(tokens, -1)
    # For the bound: each use's next use of the same expert, as a position in the stream of picks.
    nxt = None
    if rule == "furthest":
        stream = flat.ravel()
        nxt = np.full(len(stream), len(stream) + 1, np.int64)
        last = {}
        for k in range(len(stream) - 1, -1, -1):
            nxt[k] = last.get(int(stream[k]), len(stream) + 1)
            last[int(stream[k])] = k
    key, heap, misses = {}, [], 0  # expert -> its key (the smallest leaves first); a heap of (key, expert), stale entries skipped
    score, seen = {}, {}

    def put(i, k):
        key[i] = k
        heapq.heappush(heap, (k, i))

    for t in range(tokens):
        for j, i in enumerate(flat[t].tolist()):
            if vram[i]:
                continue
            clock = t + j / flat.shape[1]
            hit = i in key
            if not hit and t >= prompt:
                misses += 1
            if rule == "unused":
                k = clock if hit or t < prompt else clock - arg  # arg: tokens a newly read expert counts as unused
            elif rule == "fading":
                s = score.get(i, 0.0) * 0.5 ** ((clock - seen.get(i, clock)) / arg) + 1.0  # arg: tokens to half
                score[i], seen[i] = s, clock
                k = np.log2(s) + clock / arg  # compares as the faded scores do at any one time
            else:
                k = -float(nxt[t * flat.shape[1] + j])
            put(i, k)
            while len(key) > ram_size:
                k0, victim = heapq.heappop(heap)
                if key.get(victim) == k0 and victim != i:
                    del key[victim]
                elif key.get(victim) == k0:
                    heapq.heappush(heap, (k0, victim))  # the newcomer itself is the smallest: take the next
                    k1, other = heapq.heappop(heap)
                    while key.get(other) != k1:
                        k1, other = heapq.heappop(heap)
                    del key[other]
    return misses / (tokens - prompt)


def main():
    data = np.load(sys.argv[1])
    picks = data["picks"] if "picks" in data.files else data[data.files[0]]
    prompt = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    ids = picks.astype(np.int64) + (np.arange(picks.shape[1]) * E)[None, :, None]
    print(f"{ids.shape[0]} tokens, the first {prompt} a prompt; {VRAM} experts in VRAM; reads from the SSD a token written")
    for gb, ram in ((20, 7201), (24, 8642)):
        print(f"RAM {gb} GB ({ram} experts):")
        print(f"  the one unused the longest (the store's rule)   {replay(ids, prompt, ram, 'unused'):5.1f}")
        for age in (25, 50, 100, 200):
            print(f"  the same, a newly read one {age:3d} tokens unused      {replay(ids, prompt, ram, 'unused', age):5.1f}")
        for half in (50, 100, 200, 400):
            print(f"  the one used least lately, a use halving in {half:3d}   {replay(ids, prompt, ram, 'fading', half):5.1f}")
        print(f"  the one needed furthest ahead (the bound)        {replay(ids, prompt, ram, 'furthest'):5.1f}")


if __name__ == "__main__":
    main()
