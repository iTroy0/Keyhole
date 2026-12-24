# gpt-oss-120b: where is each expert when a token needs it?

Status: the engine no longer runs gpt-oss (gpt-oss-20b, gpt-oss-120b) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone.

**Status:** A replay of recorded gpt-oss-120b routing against measured component speeds (2026-11-24) to predict an exact engine's speed by where each expert is. It is a prediction made before any engine existed; later records measure the engine itself. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Measured 2026-11-24. Exact inference, no trick: every expert the router picks is read in
full. A token reads 144 experts of 13.25 MB (1.909 GB) out of a pool of 4608 (61 GB), plus
1.686 GB of fixed weights. This PC holds about half the pool in fast memory. So the speed
of exact inference is decided by which half.

## What was recorded

`lab/gptoss.py trace` runs the model and stores, for every token and layer, the 4 experts
used and their weights (`results/archive/traces/`).

| Trace | Model | Text | Tokens |
|---|---|---|---|
| `chat20b-on-120b.npz` | gpt-oss-120b | the 16 chat prompts of `lab/prompts.json` with the replies gpt-oss-20b wrote | 7,689 |
| `wiki-120b.npz` | gpt-oss-120b | WikiText-2 test, 16 x 512 tokens | 8,192 |
| `chat-20b.npz`, `wiki-20b.npz` | gpt-oss-20b | the same two texts | 7,689 and 8,192 |

The chat trace is 120b's routing on text that 20b wrote, not on 120b's own replies. The
run that would have produced those was cut short.

```
.venv-rocm\Scripts\python lab/gptoss.py trace M120 results/archive/traces/chat-20b.json results/archive/traces/chat20b-on-120b.npz
.venv-rocm\Scripts\python lab/gptoss.py trace M120 results/cache/gpt-oss-20b-wikitext.logits results/archive/traces/wiki-120b.npz
.venv\Scripts\python lab/tiersim.py M120 results/archive/traces/chat20b-on-120b.npz results/archive/traces/wiki-120b.npz --shares 0.034,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9
```

Full output of the last command: `results/archive/tiers-120b-chat.txt`. Placement and cache warm-up
come from the WikiText trace, misses are counted on the chat trace.

## Routing weights are flat

Mean share of the routing weight by rank: 0.362, 0.254, 0.206, 0.178 (120b) and 0.358,
0.263, 0.207, 0.171 (20b). The 4th expert carries half the weight of the 1st (median ratio
0.53 and 0.50). Running fewer than 4 experts drops a lot of weight, as on OLMoE.

## Expert use: flat overall, local in time

| Most-used experts | Share of reads, ranked on the same tokens | Ranked beforehand, on other text | Uniform use |
|---|---|---|---|
| top 10% | 34% | 18% | 10% |
| top 25% | 62% | 38% | 25% |
| top 50% | 86% | 62% | 50% |
| top 75% | 97% | 82% | 75% |

A hot list chosen in advance barely beats chance. But which experts are hot changes with
the text, and stays the same for a while. One cache over VRAM + RAM, share of expert reads
that miss and must come from the SSD:

| Fast memory | Uniform use | Fixed hot set | LRU cache | Best possible (Belady) |
|---|---|---|---|---|
| 3.4% of pool, 2.1 GB | 96.6% | 93.5% | 72.0% | 48.8% |
| 10%, 6.1 GB | 90% | 82.4% | 47.0% | 25.1% |
| 20%, 12.2 GB | 80% | 68.4% | 26.1% | 12.7% |
| 30%, 18.3 GB | 70% | 57.3% | 15.7% | 7.2% |
| 40%, 24.4 GB | 60% | 47.5% | 10.0% | 4.4% |
| **50%, 30.5 GB** | 50% | 37.6% | **6.4%** | 2.6% |
| 60%, 36.6 GB | 40% | 30.0% | 4.2% | 1.5% |
| 70%, 42.7 GB | 30% | 21.7% | 2.4% | 0.8% |

"Best possible" knows the future and gets its first fill free: no cache policy can miss less.

Checks against other people's measurements (`docs/prior-art.md`):

- BigMoeOnEdge measured a 27.1% hit rate for this model with a 2000 MiB expert cache on a
  phone. Our LRU row at 2.1 GB gives 28.0%. Independent, and it agrees.
- The remark that gpt-oss routing is flat, and that a bigger hot list barely helps, matches
  the fixed-hot-set column.
- The claim of 98% to 100% hits with an 8 GB cache (13% of the pool) does not: LRU at 13%
  of the pool hits about 60% here.

## This PC: predicted speed of an exact engine

Assumed: 11.5 GB of VRAM and 20 GB of RAM for experts (867 + 1509 experts, 51.6% of the
pool). Every speed is measured on this PC by our own code (`results/rig.json`): VRAM
139 GB/s (naive kernel), CPU from RAM 60.6 GB/s (our MXFP4 kernel), upload 19.1 GB/s, SSD
5.55 GB/s (expert-sized random reads from the real model file), and one GPU-to-CPU
hand-off per layer at 214 us.

Two designs. "CPU": VRAM holds a fixed hot set, RAM is a cache, the CPU computes what is in
RAM. "Upload": VRAM is the hot end of one LRU cache and anything outside VRAM is uploaded
when used.

| Design | Reads from VRAM / RAM / SSD | ms per token: fixed + VRAM + RAM + SSD + hand-offs | tok/s |
|---|---|---|---|
| CPU, fixed hot set in RAM | 30% / 33% / 37% | 12.1 + 4.2 + 10.4 + 137.5 + 7.7 = 171.9 | 5.8 |
| **CPU, LRU cache in RAM** | 30% / 63% / 6.5% | 12.1 + 4.2 + 19.9 + 24.5 + 7.7 = 68.4 | **14.6** |
| CPU, best possible RAM cache | 30% / 67% / 2.9% | 12.1 + 4.2 + 21.1 + 10.8 + 7.7 = 55.8 | 17.9 |
| Upload, LRU | 72% / 22% / 6.0% | 12.1 + 9.9 + 24.7 + 27.4 + 7.7 = 81.9 | 12.2 |

How much the 14.6 moves:

| Change | tok/s |
|---|---|
| VRAM kernel as fast as llama.cpp's (395 GB/s instead of our naive 139) | 17.3 |
| Less memory: 10 GB VRAM + 16 GB RAM for experts | 12.2 |
| Measured on WikiText instead, warm-up on chat | 16.4 |

So: **about 15 tok/s, somewhere in 12 to 17, exact.**

## Against what llama.cpp already does

llama.cpp on its defaults measured 6.6 tok/s on a first start and climbed from 7.8 to
12.1 tok/s over six prompts on a second (`results/archive/baselines.md`). Its memory-mapped file
plus the Windows file cache is in effect an LRU cache of expert pages in RAM, which is the
design in the bold row. Where it settles was not measured.

Plainly: the predicted margin of our own exact engine over llama.cpp's defaults is small,
perhaps 1.2x to 1.5x, and that is inside the error of the prediction.

## What the prediction leaves out

- No engine exists. This is a replay of real routing against measured component speeds.
- Costs are added up: SSD reads and compute do not overlap. That is pessimistic.
- Prompt processing is not modelled (llama.cpp: about 3 tok/s for the prompt).
- The first tokens after a change of topic are slower than the average; not broken out.
- 16 conversations of about 480 tokens. Longer or more varied use was not traced.
- The memory left for experts is assumed, not measured.

## What it means for bigger models

Read the cache table downwards. gpt-oss-120b is the easy case on this PC, because half of
it fits in fast memory. A model whose pool fits only 20% to 30% misses 16% to 26% of expert
reads with LRU, and the best possible cache still misses 7% to 13%. That is where reading
fewer bytes per token, or skipping the misses, starts to matter.
