# Long contexts and kept chats: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [long-context.md](../long-context.md).

## Old positions' keys and values in RAM: how the indexer's choices repeat, and a design (2026-12-05)

A long context's keys and values take the VRAM that would hold experts. On Qwen4-35B-A3B's 4-bit-experts
file at a context of 262,144 with 16-bit keys, 3,020 of the 4,934 experts in VRAM at load leave as the
context fills, and a real session of Claude Code on the engine wrote 130.6 tok/s under 16k positions and
108.6 past 200k (below). But the sparse attention reads at most 2,051 positions a layer a token: its indexer's
512 best blocks of four, and the tail of the position's own block (docs/qwen4exp.md, section 7). So the keys
and values of old positions need not all be in VRAM: they can be kept in RAM, with VRAM holding the recent
positions and a cache of the blocks the indexer chooses, a miss read over the card's link inside the layer,
by the GPU. The attention then reads the same numbers in the same order: exact mode's bits do not move.

This page first records the indexer's choices on real text, replays them against such a cache, prices a
miss by a measured kernel, and lays out the design, file by file, with what it would cost and buy; the
switch that writes the choices down (`KEYHOLE_CHOICES`, off unless set) and the replay (`lab/kvcache.py`)
are for that. Then the design built for Qwen4-35B-A3B behind `KEYHOLE_KVRAM=1`, off unless set: its probe of
the memory, its gates, a pair of runs at 64,000 positions with the same bits, its costs, and its speed at
96,000 ([Built: KEYHOLE_KVRAM](#built-keyhole_kvram-2026-12-05)). Last, the switch as the engine has it now,
built again on the engine of 2026-12-10: free until the context passes its cache, the pool holding only the
blocks the cache does not, and its speed at 96,000, 128,000 and 230,000 positions
([Ported](../long-context.md#ported-free-below-its-cache-and-a-pool-of-the-blocks-it-does-not-hold-2026-12-10)). The engine of
2026-12-05 had `KEYHOLE_CHOICES` and the memory's probe (`KEYHOLE_KVRAM_PROBE`); this one has neither, and its
`kbench kvcache` is the one that section describes.

Sections: [In short](#in-short) ·
[The problem in a session's numbers](#the-problem-in-a-sessions-numbers) ·
[The choices written down](#the-choices-written-down) · [The runs](#the-runs) ·
[How the choices repeat](#how-the-choices-repeat) · [The replay](#the-replay) ·
[What a miss costs](#what-a-miss-costs) · [The design](#the-design) ·
[What it would cost and buy](#what-it-would-cost-and-buy) ·
[Longer contexts: 524,288 and 1,048,576](../long-context.md#longer-contexts-524288-and-1048576) ·
[Qwen3.8-Flash-Next](#qwen38-flash-next) · [Prior art](../long-context.md#prior-art) ·
[Built: KEYHOLE_KVRAM](#built-keyhole_kvram-2026-12-05) ·
[Not checked, and the risks](#not-checked-and-the-risks) ·
[Ported](../long-context.md#ported-free-below-its-cache-and-a-pool-of-the-blocks-it-does-not-hold-2026-12-10) ·
[The cache's size against the experts it keeps in VRAM](#the-caches-size-against-the-experts-it-keeps-in-vram-under-3-on-ud-q5_k_m-2026-12-13)

### In short

- **The choices repeat, but over the whole context.** At 100,000 positions a written token's 512 blocks a
  layer were 54% the token before's, 78% among the 8 tokens before and 91.5% among the 64 before; every one
  had been chosen before (by the prompt's positions or earlier tokens). Only 30% start within the last 8,192
  positions and 49% within the last 32,768: a window of recent positions does not serve them, a cache by
  choice does.
- **Replayed against VRAM holding the last 8,192 positions and a cache of B blocks a layer** (least used
  lately leaves): at 100,000 positions, 20.5 misses a layer a written token with B = 8,192 (32,768
  positions), 1.68 MB a token over the link in 16 bits, and 4.3 with B = 16,384; at 64,000, 9.0 and 0.6; at
  32,000, 0.4. Belady's rule, which knows the future, would miss 7.9 and 0.8 at 100,000: a better rule than
  least-used-lately has room to gain. The drafting head's checking runs (1.6 tokens a run) miss 27.0 a layer
  a run at 90,000 positions.
- **A prompt's piece of 1,024** chooses 9,566 blocks a layer on average at 100,000 (21,323 at most); with
  B = 8,192 it misses 2,322 a layer, 190 MB a piece in 16 bits: some 7 ms of a piece's 1.4 s.
- **A miss costs** 2.7 µs a layer plus 0.575 µs a block of 16 KB (32-bit keys) by `kbench hostgather`
  today, 28.5 GB/s for long lists; a token at 100,000 positions would spend some 0.09 ms gathering in 16
  bits, and 0.15 to 0.25 ms with the kernel that finds the misses (not built, estimated).
- **What it frees**: with the keys' part of VRAM capped at 41,984 positions, at a full 262,144 context about
  4,450 experts stay in VRAM where 1,914 do today (+2,540; the session's load with the head), +1,020 at
  131,072 and +260 at 65,536.
- **Expected**, by the session's own parts: past 200k positions 108.6 tok/s would become some 115 to 118
  (+6 to 8%), at 100k to 200k 119.9 some 122 to 124 (+1.6 to 3.5%), and the session as a whole 119.4 some
  121.5 to 123 (+1.7 to 2.8%). Under some 42k positions nothing changes.
- **Longer contexts** (Qwen4-35B-A3B): 524,288 fits only in 16 bits (10.7 GB of RAM for the keys), with
  1,000 to 2,500 experts left to the drive and 1.5 ms a token for the indexer's reading alone; 1,048,576 does
  not fit this PC in either width (21.5 GB of RAM in 16 bits, 43 GB in 32).
- **Qwen3.8-Flash-Next**: +1,580 experts in VRAM at a full 131,072 with 32-bit keys, but its 6.4 GB of keys
  in RAM would push 2,330 experts out of RAM to the drive: whether that wins is a question for a replay of
  its routing, before anything is built for it.
- **The idea is not new**: a search found systems that keep a GPU-side cache of KV blocks over host memory
  ([Prior art](../long-context.md#prior-art)). What is particular here is the model's own indexer choosing the blocks, exact
  arithmetic, and the GPU finding and fetching the misses inside the layer.
- **Ported (2026-12-10), behind `KEYHOLE_KVRAM=1`** ([Ported](../long-context.md#ported-free-below-its-cache-and-a-pool-of-the-blocks-it-does-not-hold-2026-12-10)):
  until the context passes the cache's rows the attention runs its own kernels, as without the switch; the
  pool holds only the blocks the cache does not (3.69 GB at 262,144 positions where every position's copy took
  5.37, so the experts keep their RAM); the slots given come from a queue of the oldest; the cache is 20,480
  blocks (81,920 positions). Qwen4-35B-A3B's 4-bit-experts file at a context of 262,144 with its head: at
  230,000 positions written 10.6% faster (160.32 tok/s for 144.94; the passes 9.6% shorter on the same mix)
  and the prompt read as fast (1,194.34 tok/s for 1,195.91 and 1,184.75); at 128,000 even (the passes 0.3%
  longer, the prompt 1.4% slower, within the runs' noise); at 96,000 the passes 1.9% longer and the prompt
  1.9% slower. Qwen4-35B-A3B's exact modes turn it on past a context of 131,072; elsewhere off unless set.
- **Built since, behind `KEYHOLE_KVRAM=1`**, for Qwen4-35B-A3B ([Built](#built-keyhole_kvram-2026-12-05)):
  the gates print their hashes with caches of 4 and 6 slots, and a pair at 64,000 positions writes the same
  bits when both runs hold the same experts in the same slots. A written token at 96,000 reads 10.9 blocks
  a layer from RAM. The switch costs 0.22 ms a token on the card and 0.23 on the CPU, and at 96,000 it does
  not pay: 86.96 tok/s against 90.67 without the head, 21.4 ms a pass against 20.7 with it. Past 200,000
  positions it was not run.

### The problem in a session's numbers

A real session of Claude Code on the engine: the 4-bit-experts file, a context of 262,144 with
`KEYHOLE_KV16=1`, the drafting head (262 requests, prompts up to 253,611 tokens). Its load said "4934
experts in VRAM ... 3020 of the experts in VRAM are where a full context's keys and values go: they leave
as it fills, a buffer's one every 1728 positions, and 1914 stay".

```
python -I lab/logparts.py --bands 16384,100000,200000 C/code-2026-12-05-256k.log
```

| ms a written token, by the prompt's length | under 16k | 16k-100k | 100k-200k | 200k and more |
|---|---|---|---|---|
| tokens written | 16,951 | 115,211 | 83,577 | 53,955 |
| written tok/s | 130.60 | 123.24 | 119.92 | 108.63 |
| ms a token by the request lines | 7.66 | 8.11 | 8.34 | 9.21 |
| GPU: layers up to their picks | 3.40 | 3.62 | 3.51 | 3.72 |
| GPU: shared and VRAM experts | 1.38 | 1.40 | 1.26 | 1.24 |
| GPU: idle until the CPU's sums | 0.53 | 0.55 | 1.12 | 1.67 |
| CPU: the experts that are there | 0.76 | 1.05 | 1.71 | 2.33 |

(`--bands` is new on this page; the script's other groups are as they were, and `results/archive/long-context-history.md`,
"What a long context costs a token", has the same session in them.) The layers up to their picks grow by
0.32 ms from the first band to the last: the indexer scores every block there is. The rest of the growth is
the experts the keys pushed out of VRAM: the CPU computes three times as long, and the GPU waits for it. In
a controlled pair at 120,000 positions (the same page), 16-bit keys wrote 89.47 tok/s with VRAM serving
95.1% of the picks where 32-bit keys wrote 80.06 with 87.9%. And `kbench step` with the 35B's shapes
(`KBENCH_MODEL=35b kbench step POS 1 5`, all ten sparse layers) gives the indexer's scores 0.055, 0.427 and
0.695 ms at positions 1,000, 131,072 and 250,000 (its pooled keys read at 393 and 461 GB/s), its select
0.056, 0.272 and 0.270, the attention 0.283, 0.535 and 0.485: the kernels grow little. VRAM's room is the
lever.

### The choices written down

`KEYHOLE_CHOICES=FILE` (engine/src/qwen4/choices.rs, off unless set) writes, for every run of the model (a
written token's step, a pass's checking run, a prompt's short run or piece) and every sparse-attention layer,
the blocks the indexer chose at each of the run's positions past its budget. The choice is copied out of the
one buffer every layer's select writes, right after the layer's runs, into memory the CPU reads once the run
is done; nothing the model computes reads it. A pass's checking run goes in one piece while it is set. The
head's own layer is not written. The file's layout is in the module's documentation; `lab/kvcache.py` reads
it.

The bits do not move, and a step and a batch write the same choices (one job, the gate's own command three
times):

```
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-qa-k8.bin --vram-gb 9 --top-k 8 --still
KEYHOLE_CHOICES=gate-step.bin   (the same)
KEYHOLE_CHOICES=gate-batch.bin  (the same) --batch 49
```

All three: "all 1960 picks of 8 experts are the same", KL −2.7e-9, the hash `ab9d8fa397960c8b` of
`results/writing.md`. The two files hold the same choices for the 38 positions of each of the ten layers
past the budget of 2 blocks (read back with `kvcache.read`: equal arrays). The unit tests: every line "0
failed" (150 passed).

### The runs

The 4-bit-experts file (`MQ4E`, `results/writing.md`), the first N tokens of the 120,000 of that page's
16-bit record (`p120k.bin`: this repository's docs and the engine's source), a context of 131,072, 16-bit
keys, the most likely token, one run each (2026-12-05):

```
head -c $((4 * N)) p120k.bin > pN.bin
KEYHOLE_CHOICES=choices-N.bin KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin pN.bin --tokens W --ctx 131072 --ram-gb 16 --batch 1024
# with the head: KEYHOLE_HEAD_LIST=65536 and --head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

| N, W | head | loaded | experts in VRAM | the prompt read | written | the file |
|---|---|---|---|---|---|---|
| 32,000, 250 | no | 17.3 s | 6,226 | 757.9 tok/s | 86.78 tok/s | 309 MB |
| 64,000, 400 | no | 10.2 s | 6,224 | 747.0 tok/s | 91.91 tok/s | 638 MB |
| 100,000, 400 | no | 10.4 s | 6,217 | 738.5 tok/s | 90.63 tok/s | 1,007 MB |
| 90,000, 400 | the 4-bit head | 12.8 s | 5,438 | 660.0 tok/s | 115.03 tok/s in 249 passes (110 with no draft; 109, 28 and 2 with 1, 2 and 3) | 905 MB |

The same file read 120,000 tokens at 714.1 tok/s without the switch (`results/writing.md`); no pair was
run, so what the switch costs a read is not measured, beyond being small.

### How the choices repeat

```
python -I lab/kvcache.py choices-N.bin --repeat
```

A layer a written run (a step, or a checking run's positions together), averaged over the runs and the ten
layers:

| written after | blocks a run | chosen by the run before | by one of the 8 before | of the 64 before | ever before | starting within the last 2,048 positions | 8,192 | 32,768 | blocks never chosen before, a run |
|---|---|---|---|---|---|---|---|---|---|
| 32,000 | 512 | 61.3% | 83.6% | 94.3% | 100.0% | 31.3% | 53.8% | 100.0% | 0.25 |
| 64,000 | 512 | 50.7% | 76.9% | 91.9% | 100.0% | 21.9% | 47.2% | 76.0% | 0.25 |
| 100,000 | 512 | 54.1% | 78.1% | 91.5% | 100.0% | 23.0% | 29.6% | 49.1% | 0.25 |
| 90,000, the head | 657.5 | 56.0% | 78.4% | 91.9% | 99.9% | 30.4% | 45.0% | 55.4% | 0.40 |

A prompt's pieces of 1,024: the blocks their positions chose together, a layer (mean, and the most):

| pieces | 1 position | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|
| 28, up to position 32,000 | 512 | 1,579 (3,209) | 2,527 (5,540) | 3,549 (7,017) | 4,274 (7,763) |
| 59, up to 64,000 | 512 | 1,830 (3,716) | 3,256 (7,838) | 5,133 (11,020) | 6,837 (14,011) |
| 94, up to 100,000 | 512 | 1,998 (4,076) | 3,807 (9,196) | 6,533 (15,846) | 9,566 (21,323) |

What this says: a written token reaches far back (half of its blocks lie more than 32,768 positions
behind at 100,000), but mostly to blocks chosen lately; and a piece's positions together touch much of
the context, more than any cache would hold at once.

### The replay

`lab/kvcache.py` replays each layer on its own: VRAM holds the R positions before a run and the run's own (R
= 8,192 here), and a cache of B old blocks; a run needs every old block its positions chose, and those the
cache does not hold are misses, read from RAM and then held. Before each run the cache gives up what is over
B by its rule: `lru` (the blocks used least lately), `fifo` (those that came in first: the simplest rule on
the GPU), `worth` (the rule RAM keeps experts by, `(1 + count)^2 / (1 + positions since the last use)`, the
count halving in 400 positions), `min` (Belady's: the furthest next use; a bound no rule reaches). A block is
16,384 bytes in 32 bits, 8,192 in 16. The runs are replayed in order, the prompt's pieces first, so the
written tokens start with the cache the prompt left.

```
python -I lab/kvcache.py choices-N.bin --ring 8192 --blocks 2048,4096,8192,16384 --policies lru,fifo,worth,min
```

Misses a layer a written run (the old blocks it needs, a layer: 236.6, 270.2, 360.4 and 365.8 in the four
runs):

| written after | B = 2,048 blocks: lru, worth, min | 4,096 | 8,192 | 16,384 |
|---|---|---|---|---|
| 32,000 | 19.13, 16.06, 7.73 | 3.17, 2.24, 0.88 | 0.41, 0, 0 | 0.41, 0, 0 |
| 64,000 | 65.09, 82.08, 32.66 | 32.20, 38.54, 12.99 | 9.02, 9.65, 3.48 | 0.55, 0, 0 |
| 100,000 | 68.70, 86.23, 37.00 | 38.91, 44.50, 18.34 | 20.48, 17.18, 7.93 | 4.28, 3.45, 0.77 |
| 90,000, the head (a run: 1.6 tokens) | 97.23, 121.63, 51.43 | 59.72, 68.20, 23.03 | 27.00, 26.92, 8.60 | 3.22, 2.85, 0.63 |

- `fifo` misses 16 to 111% more than `lru` in the three runs without the head (at 100,000: 83.0, 48.0, 24.0
  and 8.8).
- At 100,000 with `lru`, the misses a layer a token have a 99th percentile of 302, 209, 131 and 37, and at
  most 434, 318, 201 and 108; the share of (token, layer) with no miss is 0.1, 1.2, 4.5 and 28.3%. Over the
  400 tokens, in windows of 50, they do not fall: at B = 8,192 they are 27.9, 12.4, 21.0, 17.7, 20.4, 24.4,
  18.1, 21.9 (`--blocks 8192 --policies lru --windows 50`).
- Bytes a written token (`lru`, ten layers): at 100,000, 3.19, 1.68 and 0.35 MB in 16 bits for B = 4,096,
  8,192 and 16,384 (twice that in 32); at 64,000, 2.64, 0.74 and 0.05 MB.
- A ring of 2,048 positions in place of 8,192: 23.43 misses for 20.48 at 100,000 and B = 8,192 (`--ring
  2048`).
- Pieces at 100,000 (`lru`, 7,239 old blocks a layer a piece): 4,330, 2,322 and 507 misses a layer for B =
  4,096, 8,192 and 16,384: 355, 190 and 42 MB a piece in 16 bits.

Read together: the misses follow the share of the old context the cache holds, and fall steeply once it holds
most of it (32,000 with B = 4,096: 3.2; 100,000 with B = 16,384: 4.3), but a context several times the cache
misses some tens of blocks a layer a token, and keeps doing so. Belady's rule shows a better rule than least
used lately could miss 2.6 times less (20.48 against 7.93 at 100,000).

### What a miss costs

`kbench hostgather` (`engine/src/bin/kbench/kvroom.rs`): a kernel copies blocks of 16 KB from memory in RAM
that it binds (`Gpu::host_storage`) into a cache in VRAM, a workgroup a block; on the GPU's clock, 15 runs:

```
bash rig.sh WHO 30 engine/target/release/kbench.exe hostgather 15
```

| blocks | MB | from RAM, median µs | GB/s | from VRAM, median µs |
|---|---|---|---|---|
| 1 | 0.02 | 3.3 | 5.0 | 2.5 |
| 16 | 0.26 | 11.8 | 22.3 | 2.6 |
| 64 | 1.05 | 39.5 | 26.6 | 3.0 |
| 128 | 2.10 | 76.0 | 27.6 | 5.2 |
| 256 | 4.19 | 151.7 | 27.7 | 7.0 |
| 512 | 8.39 | 295.6 | 28.4 | 15.4 |
| 1,024 | 16.78 | 589.2 | 28.5 | 28.9 |
| 2,048 | 33.55 | 1,172.0 | 28.6 | 69.6 |

Twelve dispatches in one pass, as a token of Flash-Next's twelve layers would ask: 16 blocks a layer 128.1
µs (24.6 GB/s), 64 a layer 458.0, 128 894.2, 170 1,181.9. "0 of 8388608 words copied from RAM differ from
the source." So a layer with m misses of 16 KB waits about 2.7 + 0.575 m µs (3.3 µs for one, 39.5 for 64);
16-bit blocks of 8 KB are taken at the same rate, 0.29 µs a block (not measured at that size).

At 100,000 positions with B = 8,192 (`lru`): 95.5% of (token, layer) have misses, 20.48 on average, so a
written token waits 10 × (0.955 × 2.7 + 20.48 × 0.29) = 85 µs in 16 bits and 144 µs in 32.

### The design

#### Where the keys and values live

- **RAM: a pool of every position**, a buffer of keys and one of values a sparse layer, as the kernels file
  them: 1 KB and 1 KB a position a layer in 16 bits, twice that in 32. Qwen4-35B-A3B's ten layers take 20 KB
  a position in 16 bits (5.37 GB at 262,144), Flash-Next's twelve 24 KB (48 KB in 32 bits: 6.44 GB at
  131,072). The GPU reads it over the link, so it is memory Vulkan maps: `Gpu::host_storage` (host-visible,
  host-coherent, which `hostgather` reads at 28.5 GB/s), or the engine's own locked RAM imported into Vulkan
  (VK_EXT_external_memory_host; whether this card's driver offers it was not checked). The experts' RAM
  shrinks by the pool's size: the launchers' `--ram-gb` and the app's setting give the store that much less.
- **VRAM: a cache of slots**, in each sparse layer's two shared buffers where the keys and values are today:
  S slots of a block of four positions, then the experts. A block table a layer (a word for every block of
  the context: the slot that holds it, or none; 1 byte a position a layer) and a stamp a slot (the last run
  that used it). New blocks take free slots in order, so while the context is shorter than the slots (4 S
  positions, the cap) every block sits at its own place as today, the keys' room grows into the experts'
  slots as today (`make_room`), and nothing is ever read from RAM. Past the cap no expert leaves any more: a
  run's new blocks and its misses take the slots of the blocks used least lately, the blocks of the last R
  positions never leaving. The replay's R = 8,192 and B = 8,192 are S = 10,496 slots, a cap of 41,984
  positions: 86 MB a layer in 16 bits (172 in 32), 860 MB for the 35B's ten layers, the room of 480 experts.

#### A sparse layer of a run

Today: the query and key products, `prep` (keys and values filed at their positions), the indexer's
`idx_in`, `idx_prep`, `idx_pool`, `idx_scores`, `idx_select`, then `attend_scores`, `attend`. With the scheme:

1. the indexer as today (its pooled keys stay in VRAM: every token scores every block);
2. **resolve** (new, a workgroup a layer): for every block the run's positions chose, its slot from the
   table, and for the run's own new blocks a slot; hits get the run's stamp; the misses and the new blocks
   take the slots of the least used lately (a selection over S stamps, like `idx_select`'s over scores, or
   in buckets of age); it writes the table, a list of misses with their slots and its length (an indirect
   dispatch's), and for every chosen block of every position the row it is at;
3. **gather** (new: `hostgather`'s kernel, keys and values): each miss's four positions from the pool into
   its slot, dispatched by the misses' count;
4. `prep`, moved here (its outputs are read by nothing before the attention; the indexer has its own keys):
   the run's keys and values filed at their slots' rows, and into the pool, written over the link (2 KB a
   position a layer in 16 bits);
5. `attend_scores` and `attend`, whose `place` now reads the rows `resolve` wrote where it read the chosen
   blocks' positions, and the table for the tail of the position's own block.

The numbers the attention reads and their order are the same, so are its sums: exact. The way that was
weighed and not chosen: the attention reading the misses through a table straight from RAM. `attend` reads a
key head's values once for each of its eight query heads, so the link would carry the values eight times, and
the link's microseconds would sit inside the attention's loops. And the CPU computing the old blocks' share
of the attention would put a hand-off before every sparse layer's attention.

#### A prompt's pieces

A piece's positions together choose more blocks than a cache holds (21,323 at most at 100,000 positions).
The indexer runs on the whole piece as today; the attention runs in sub-runs of B/512 positions (16 for B =
8,192: their 16 x 512 chosen blocks at most always fit beside the slots of the last positions), each after
its own resolve and gather, each with its own `Pos` (a uniform a sub-run). At 100,000 positions a piece's gathers
carry some 190 MB in 16 bits (`lru`, B = 8,192): 6.7 ms of the link, plus 640 resolves and gathers of some
10 µs each, against a piece's 1.4 s: about 1%. A pair of pieces (`pairs.rs`) does each piece's layer as its
own run, as now.

#### The drafting head

- **Its checking runs** are short runs (up to four positions, up to 2,048 chosen blocks): one resolve and
  gather a layer, as a step. At 90,000 positions they need 658 blocks a layer a run and miss 27.0 (`lru`, B
  = 8,192), 1.6 tokens a run.
- **Its own layer** keeps every position's keys and values in VRAM today (`cache_k`, `cache_v`: 2 KB a
  position in 16 bits) and every position's raw indexer key (512 bytes): 0.70 GB at 262,144, 2.8 GB at
  1,048,576. It is an attention layer of the same kernels, so it can take the same scheme (an eleventh
  pool and cache; its draft steps are runs of one position), and its raw keys can go into a ring as the
  model's layers' did (`k::raw_ring`). Until then it stays as it is.

#### Going back, starting again

- **`rewind`** to a checkpoint at position c: the pool needs nothing (positions from c on are written again).
  The blocks from c/4 on lose their slots (the table's range cleared and their slots freed, by a small
  kernel or a write of the table); the next run's blocks take slots as new blocks do. Checkpoints hold no
  keys, as today.
- **A context that starts again at position 0** (`come_back`): every slot free, the table cleared; the
  experts come back as they do today.

#### Both widths, both models

The pool, the slots and a gathered block are in the kernels' width (`KEYHOLE_KV16`: 8 KB a block; without it
16 KB); `k::kv16`'s swaps cover `prep`'s second store and `place`'s new read. Qwen4-35B-A3B has ten sparse
layers (20 shared buffers), Flash-Next twelve (24): the same code.

#### The experts' budget

`open.rs` sizes each shared buffer for the cap's keys (or more) and its experts; the room the keys have not
reached is lent to experts as today, up to the cap; past the cap the keys' room does not grow. `layout.rs`'s
`reach` stops at the cap; `room.rs`'s `make_room` and `leaving` likewise ("N leave until the context reaches
the cap, M stay"). The load counts the block tables (1 byte a position a layer), the stamps and the lists in
VRAM, and gives the store `--ram-gb` less the pool.

#### The files

- `engine/src/qwen4_kernels/attention.rs`: `prep` files at its slot's rows and into the pool; `place` reads
  rows. `engine/src/qwen4_kernels/kvram.rs` (new): `resolve`, `gather`.
- `engine/src/qwen4/open.rs`: the pools, tables, stamps, lists; the jobs of a sparse layer in their new order;
  the head's layer if it joins. `layout.rs`, `room.rs`: the cap.
- `engine/src/qwen4/batch.rs`, `pairs.rs`: a piece's attention in sub-runs. `step.rs`, `draft.rs`,
  `encode.rs`: nothing beyond the jobs (a step or a checking run is one sub-run).
- `engine/src/qwen4/keep.rs`: `rewind` frees the slots of the positions it takes back.
- `engine/src/gpu.rs`: the pool's memory. `app/settings.mjs`, `chat.sh`: the RAM setting less the pool.
- A switch at first (off unless set), and a gate that makes the cache miss: the budget-of-8 files with a cap
  of a few slots must give their hashes (`ab9d8fa397960c8b` for Qwen4-35B-A3B, `0887f49479e0968f` for
  Flash-Next), and a long run with `--save` and `--follow`, the pool against the keys in VRAM, the same
  tokens at KL 0.

### What it would cost and buy

Qwen4-35B-A3B, 16-bit keys, S = 10,496 slots (R = 8,192, B = 8,192): VRAM 860 MB for the cap, and the
pool's RAM.

**A written token's cost**: the gather by `hostgather`'s rates (above) and the misses of the replay;
`resolve` is not built, and by its work (a workgroup over 512 to 2,048 chosen blocks and 10,496 stamps) it is
taken as 5 to 15 µs a layer; two more dispatches a layer some 2 µs.

| context | misses a layer a token | the gather, ms a token | resolve and dispatches | in all |
|---|---|---|---|---|
| 100,000 (replayed) | 20.5 | 0.085 | 0.07 to 0.17 | 0.15 to 0.25 ms |
| 262,144 (not replayed) | 45 to 95 | 0.16 to 0.30 | 0.07 to 0.17 | 0.25 to 0.45 ms |

The 262,144 row is an extrapolation, not a measurement: there the cache would hold 13% of the old blocks
(63,488 a layer), and the replay's runs at a similar share (100,000 with B = 2,048 and 4,096; 64,000 with
2,048) missed 11 to 24% of the 360 to 400 old blocks a token needs. With no cache at all every old block
would come over (some 400 a layer, 1.2 ms a token in 16 bits): the cache is what makes this cheap.

**Experts in VRAM at a full context** (the load's experts less those the keys reach: today a buffer's one
every 1,728 positions, 20 buffers; with the cap, 24 slots a buffer at most). With the head: the session's
load at 262,144 (4,934) and the run's at 131,072 (5,438); without it, the runs' 6,226 at 131,072; the other
loads by the VRAM their context adds (pooled keys, the scores' buffer, the rotary table, the head's cache):

| context | with the head: today, with the scheme | without the head: today, with the scheme |
|---|---|---|
| 65,536 | about 4,890, 5,150 (+260) | about 5,580, 5,840 (+260) |
| 131,072 | 3,938 (the load's line), 4,958 (+1,020) | 4,726 (the load's line), 5,746 (+1,020) |
| 262,144 | 1,914 (the session's line), 4,454 (+2,540) | about 3,016, 5,556 (+2,540) |

The RAM: at 262,144 the pool takes 5.37 GB; the experts VRAM does not hold (5,786 with the head) take 10.2 GB:
15.6 GB in all, within today's 16 GB, so every expert stays in memory.

**Written tok/s**, by the session's parts: the scheme gives back what the experts that left cost (the GPU's
idle until the CPU's sums falls to its value under 100k, 0.55 ms, and the shared and VRAM experts rise to
1.40 as more picks are VRAM's), and adds its own cost:

| band | today | given back | the scheme's cost | then |
|---|---|---|---|---|
| under 16k | 130.60 tok/s, 7.66 ms | nothing (under the cap) | none | 130.6 |
| 16k-100k | 123.24, 8.11 | little: the cap is 41,984 | 0 to 0.15 | about 123 |
| 100k-200k | 119.92, 8.34 | 0.57 − 0.14 = 0.43 ms | 0.15 to 0.30 | 8.06 to 8.21 ms: 122 to 124 tok/s |
| 200k and more | 108.63, 9.21 | 1.12 − 0.16 = 0.96 ms | 0.25 to 0.45 | 8.50 to 8.70 ms: 115 to 118 tok/s |
| the session | 119.43 | | | 121.5 to 122.8 (+1.7 to 2.8%) |

The bands hold different work (the 16k-100k band's layers up to their picks are 0.2 ms slower than the 100k-
200k band's), so these are estimates of size, not predictions to the decimal.

### Qwen3.8-Flash-Next

Twelve sparse layers, 32-bit keys by default: 48 KB a position (24 KB in 16 bits); an expert of 2,764,800
bytes is a shared buffer's slot every 1,350 positions (2,700 in 16 bits), 24 buffers. At a full 131,072
today VRAM holds 1,142 experts of the load's 3,470 (`docs/architecture.md`); with a cap of 41,984 positions it
would hold some 2,724 (+1,582), and in 16 bits 3,097 where it holds 2,305 (+792). But the pool, 6.44 GB in 32
bits and 3.22 in 16, comes out of the 24 GB that hold 8,642 of its 24,576 experts: 2,330 and 1,165 fewer in
RAM, and those are read from the drive when picked (0.23 + 0.47 n ms a layer for n of them, exact). The
scheme moves experts from RAM to VRAM for this model, it does not add any; whether the VRAM's share is worth
the drive's reads is for a replay of recorded routing (as `lab/qkeep.py` and `lab/qhot.py` replay it) to say
before anything is built for it. Its choices were not recorded: its prompts read at some 100 to 180 tok/s,
too slow to reach 100,000 positions in a job.

### Built: KEYHOLE_KVRAM (2026-12-05)

The design above, built for Qwen4-35B-A3B behind `KEYHOLE_KVRAM=1` (off unless set), with the cache's
slots in `KEYHOLE_KVRAM_SLOTS` (10,496 unless set). The head's own layer keeps its cache as it is.

#### The pool's memory, probed first

`KEYHOLE_KVRAM_PROBE=GB` (`run` only, off unless set): beside the loaded model, GB of RAM that kernels
read (`Gpu::host_storage`) in 20 buffers, written once by the CPU; then the GPU reads it in blocks of 8
KB (a block's keys and values in 16 bits) and 16 KB (in 32 bits), a list a layer in ten dispatches as a
token asks, timed on the GPU's clock as `kbench hostgather` times them; every block of the pool once; and
the words read back. At the load and again after the run, with the process's memory, the PC's and the
driver's heap in RAM. The 4-bit word's settings with its 4-bit head, 16-bit keys, a context of 131,072,
`--ram-gb` 16 less the pool:

```
KEYHOLE_KVRAM_PROBE=5.4 KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin p60k.bin --tokens 400 --ctx 131072 --ram-gb 10.6 --batch 1024 --head $HEAD4Q
KEYHOLE_KVRAM_PROBE=10.7 (the same) p40k.bin ... --ram-gb 5.3
```

(`HEAD4Q=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf`; `pN.bin`: the first N tokens of `p120k.bin`.)

| pool | made, written by the CPU | the heap in RAM: size, this process's budget, its use before the pool and with it | the PC's free RAM before the pool, with it, after the run |
|---|---|---|---|
| 5.40 GB | 0.78 s, 0.17 s | 16.96, 16.15; 0.60, 6.00 GB | 11.68, 6.27, 5.56 GB |
| 10.70 GB | 1.97 s, 0.33 s | 16.96, 16.15; 0.60, 11.30 GB | 16.98, 6.21, 5.31 GB |

| µs for ten layers' lists of m blocks (both pools, at the load and after the run, alike) | m = 1 | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|
| 8 KB blocks | 36.6 to 41.2 | 70.5 to 73.3 | 229.3 to 257.5 | 792.0 to 805.2 | 2,975.7 to 2,996.8 (28.1 GB/s) |
| 16 KB blocks | 54.0 to 61.5 | 141.2 to 190.2 | 423.4 to 442.9 | 1,521.3 to 1,532.7 | 5,898.0 to 5,916.0 (28.4 GB/s) |

Every block of the pool read once: 5.40 GB in 0.188 s and 10.70 GB in 0.373 s, 28.7 GB/s, the slowest of
the 20 buffers at 28.7 too, at the load and after the run: no part of either pool was moved out while the
engine read 60,000 and 40,000 tokens beside it (655.0 and 655.7 tok/s) and wrote 400 (135.6 and 166.5
tok/s). The words: 0 of 4,194,304 read back differ. VK_EXT_external_memory_host is offered (pointers
aligned to 4,096 bytes), but the pool in memory the driver gives works as measured, so an import of the
store's locked RAM was not built.

#### What was built

`engine/src/qwen4/kvram.rs`, its kernels in `engine/src/qwen4_kernels/kvram.rs`, and small hooks where the
model loads (`open.rs`), makes room (`room.rs`), records a layer's run (`encode.rs`, `batch.rs`), goes back
(`keep.rs`) and reports (`commands.rs`). With the switch, each sparse-attention layer of a run does this:

1. The indexer chooses its blocks, as without the switch.
2. `resolve` (one workgroup) finds the blocks the run reads (the indexer's choices, every block while the
   attention is dense, and the run's own) in the layer's table, stamps those in the cache, and gives a slot
   to each of the others: an empty one first, then the one read least lately (ages in runs, up to 4,094).
3. `gather` (256 workgroups) reads the ones filed before from the pool in RAM into their slots.
4. `prep` files the run's keys and values at their slots' rows and at their positions in the pool.
5. The attention reads its rows through the table. A run of more positions than the cache always holds at
   once (`part`: 20 at the default cap) is attended in parts of that many, each part with its own `Pos`.

The keys' room in the layers' shared buffers stops at 4 × S positions (41,984 at the default S of 10,496),
so `make_room` moves no expert out for keys past that. The pool is memory the driver gives in RAM
(`Gpu::host_storage`); the experts' store gets `--ram-gb` less the pool. `rewind` and `reset` forget the
blocks from the position gone back to (`clear`). The drafting head's own layer keeps its keys in VRAM as
before. `KEYHOLE_KVRAM_SLOTS` sets S: at least the indexer's budget in blocks and 2 (514 at the file's
budget of 2,048 positions; 4 at the gates' budget of 8), under 65,536. `run` prints the caches' counts after
the prompt and at its end, `verify` and `back` at their end, for example:

```
  KEYHOLE_KVRAM since the load, a layer a run (3450 runs of 10 layers): blocks found in the cache 1829.3, read from RAM 10.52 (86.2 KB of keys and values), new 4.65; 0 runs found too few slots; the pools 2.68 GB
```

#### The gates

On the final code (with the load of K-quant files, which came in the same day): `cargo test`, 152 passed and 0 failed.
Without the switch, the gates of `CONTRIBUTING.md` print what they printed before: Flash-Next's `verify
--still` `f6619eb5c28cdb77` and its budget of 8 `0887f49479e0968f`; Qwen4-35B-A3B's 4-bit file `verify
--still` `7b1ae35bde8da98a`, its 8-bit file's budget of 8 `ab9d8fa397960c8b` in a step and in a batch of 49,
and going back with the head `ef9e70d34fde17a3`, the same bits at 9 of 9 rows.

With the switch, the same commands with `KEYHOLE_KVRAM=1` before them; with `KEYHOLE_KVRAM_SLOTS=4` or `6`
the cache is made so small that blocks leave it and come back from RAM within the gate's 49 tokens (the
budget of 8 is the indexer's, `--top-k 8`: 2 blocks, so the attention is sparse from position 11 on):

| gate | slots | the cache, a layer a run: found, read from RAM, new | hash |
|---|---|---|---|
| Qwen4-35B-A3B, 8-bit file, budget of 8, a step | 4 | 2.2, 0.15, 0.27 | `ab9d8fa397960c8b` |
| the same, a batch of 49 | 4 | 2.2, 0.15, 0.27 | `ab9d8fa397960c8b` |
| the same, a step | 6 | 2.3, 0.04, 0.27 | `ab9d8fa397960c8b` |
| the same, a batch of 49 | 6 | 2.3, 0.04, 0.27 | `ab9d8fa397960c8b` |
| Qwen4-35B-A3B, 4-bit file, `--still` | 10,496 | 6.0, 0, 0.26 | `7b1ae35bde8da98a` |
| Flash-Next, budget of 8 | 6 | 2.3, 0.06, 0.27 | `0887f49479e0968f` |
| going back with the head | 10,496 | 10.1, 0, 0.73 | `ef9e70d34fde17a3`, the same bits at 9 of 9 rows |
| going back to 40 with the head, budget of 8, batches of 4 | 4 | 2.2, 0.28, 0.26 | `9aef1ff30e0ac980`, as without the switch; the same bits at 9 of 9 rows |

The last row's command, with and without the switch:

```
KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4 $E back $MQ4 $C4/warm-wiki-300.bin engine/fixtures/qwen-ref-code-tokens.bin \
  --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --top-k 8 --head $HEAD4
```

The gates hold the keys in 32 bits; the pair and the speed runs below in 16.

#### 64,000 positions: keys in RAM against keys in VRAM

```
KEYHOLE_ROOM_X=1000 KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin p64k.bin --tokens 200 --ctx 131072 --batch 1024 --still --vram-gb 4 --ram-gb 16 --save keep.bin
KEYHOLE_KVRAM=1 (the same) ... --ram-gb 18.68435456 --follow keep.bin   # the store gets the same 16 GB: 18.68 less the pool's 2.68
```

The run with the switch, against the kept one, on the 199 tokens it wrote after the first: the same most likely
token at 199 (100.0%), KL 0. Its caches found 1,829.3 blocks a layer a run, read 10.52 from RAM (86.2 KB) and
filed 4.65 new, in 3,450 runs of 10 layers, and never found too few slots.

| 64,000 positions, 16-bit keys | keys in VRAM | keys in RAM |
|---|---|---|
| VRAM used at the load | 10.14 GB | 8.34 GB |
| the prompt | 659.11 tok/s | 665.95 tok/s |
| written (200 tokens) | 69.78 tok/s | 69.41 tok/s |
| ms a token on the card's clock: the layers up to their picks | 3.93 | 4.18 |
| their shared and VRAM experts | 1.26 | 1.23 |
| idle until the CPU's sums | 6.62 | 6.51 |
| the output | 1.00 | 1.00 |

Both runs hold the keys' room for the whole context from the load (`KEYHOLE_ROOM_X=1000`) and the same
experts in VRAM (`--vram-gb 4`, `--still`). Without that, the two runs place the experts in VRAM differently
(with the switch the keys take less room at the load and stop growing at 41,984 positions), and a long
piece's VRAM experts are summed in rounds in the order of their slots (`batch.rs`, `grouped`): the same pair
without `KEYHOLE_ROOM_X` and `--vram-gb` gave the same most likely token at 195 of 199, KL 1.60e-3 on
average, its traces first apart in layer 1 of the piece from position 8,192. The attention's numbers are the
same either way; those experts' sums are added in another fixed order.

#### `resolve` and `gather`: what they cost

`kbench kvcache 15`: ten layers as a written token at position 100,000 runs them, each a cache of 10,496
blocks at random ages and the pool in RAM; the token chose 512 blocks, 128 of them in a row (the indexer's
choices crowd the latest positions) and m of them not in the cache, and files a block of its own. Timed on
the card's clock after 15 ms of copies that keep its clocks up, the median of 15, in µs:

| m blocks not in the cache | 0 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| one layer's `resolve`, as first written | 42.0 | 41.7 | 41.2 | 41.0 | 41.2 | 41.6 |
| the same, now | 31.9 | 31.9 | 31.7 | 32.3 | 32.8 | 33.8 |
| ten layers' `resolve` and `gather` in turn, as first written | 267.5 | 276.0 | 270.0 | 404.5 | 488.7 | 658.8 |
| the same, now | 168.2 | 169.9 | 176.8 | 325.2 | 404.6 | 589.6 |

The two kernel files were built and run back to back. One layer alone includes the wait after the copies;
in turn, kbench's layers do not depend on each other, so a layer's `resolve` overlaps the `gather` before
it, which the engine's layers do not. `gather` with nothing listed: 17.5 µs for ten layers in turn, with the
pool in RAM or in VRAM, with 256 workgroups or 1. Past 16 blocks the time grows with the blocks read over the
link (a block of four positions is 4 KB of keys and 4 KB of values in 16 bits): 0.25 to 0.3 µs a block a
layer from 32 blocks to 128, and a step of 148 µs between 16 and 32 that was not looked into.

What the rewrite changed: the blocks a run reads are looked up across the threads (each thread every 1,024th
block), where a thread had looked up a word's 32 blocks one after another; each thread's slots are ranked once
into registers, where they were read three times; one sum counts the slots above the cut and at it. The same
slots are given: the 64,000-position pair above reports the same counts before and after.

In the engine, at 64,000 positions (the pair above), the layers up to their picks took 3.96 ms a token with
the keys in VRAM and 4.26 with the switch as first written, in one sitting; on the final code, 3.93 and 4.18:
some 0.25 ms of a token's 13 for ten layers' `resolve`, `gather`, the pool's writes, the parts and the
attention's reads through the table.

#### Speed at 96,000 positions

The 4-bit word as the app runs it: a context of 262,144, 16-bit keys, its 4-bit head, `--ram-gb 16` (with
the switch the store gets 16 GB less the pools' 5.37), 96,000 tokens of the text above, then a reply. One run
each, back to back, on the final code:

```
KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin p96k.bin --tokens 512 --ctx 262144 --ram-gb 16 --batch 1024 --head $HEAD4Q
KEYHOLE_KVRAM=1 (the same)
# without the head: no --head, --tokens 256
```

| 96,000 positions | keys in VRAM | keys in RAM |
|---|---|---|
| **with the head** | | |
| experts in VRAM at the load; at the end (those that left for the keys) | 5,044; 3,944 (1,100) | 5,044; 4,564 (480) |
| room for experts in RAM | 8,979 | 5,966 |
| the prompt | 652.50 tok/s | 642.64 tok/s |
| written, 512 tokens | 167.49 tok/s | 178.27 tok/s |
| tokens a pass; drafts made, kept | 3.46; 381, 364 | 3.82; 387, 378 |
| ms a pass (the reply's time over its passes) | 20.7 | 21.4 |
| the experts' reads while writing: VRAM, RAM | 82.5%, 17.5% | 86.1%, 13.8% |
| ms a token on the card's clock: the layers up to their picks; their shared and VRAM experts; idle until the CPU's sums; the output | 2.58; 1.09; 1.00; 0.34 | 2.57; 1.09; 0.78; 0.32 |
| ms a token on the CPU's clock: encoding and submitting; the experts that are there | 1.55; 1.55 | 1.51; 1.26 |
| **without the head** | | |
| experts in VRAM at the load; at the end | 6,028; 4,928 | 6,024; 5,544 |
| the prompt | 728.93 tok/s | 709.17 and 709.06 tok/s |
| written, 256 tokens | 90.67 tok/s | 86.96 and 86.68 tok/s |
| the experts' reads while writing: VRAM, RAM, the drive | 93.2%, 6.8%, 0 | 92.8%, 7.2%, 0.1% |
| ms a token on the card's clock, as above | 5.96; 2.11; 0.85; 1.00 | 6.18; 2.08; 1.10; 1.00 |
| ms a token on the CPU's clock, as above | 2.79; 0.98 | 3.02; 1.06 |

Without the head the run with the switch was made twice (the second after a line was added that prints the
caches' counts after the prompt too). Its caches, a layer a run: after the prompt (4,875 runs) 2,046.6 blocks
found, 75.24 read from RAM and 4.92 new; at the end (5,131 runs) 1,969.5, 72.03 and 4.69. So a written token
at 96,000 found some 501 of its blocks in the cache and read 10.9 from RAM (±0.2 by the rounding), 893 KB a
token for ten layers, where the replay of the design priced 20.5 at 100,000 for a cache of 8,192 blocks beside
the last 8,192 positions.

At 96,000 positions the switch does not pay. Without the head, where a pass is a token, it wrote 4.1% slower
(86.96 tok/s against 90.67): the 616 more experts it kept in VRAM are ones the reply rarely reads (VRAM
served 92.8% of the reads against 93.2%), the store, 3,013 experts smaller, read a few from the drive (0.1%),
and the switch's work cost 0.22 ms a token on the card (the layers up to their picks: `resolve`, `gather`,
the pool's writes, the reads through the table) and 0.23 ms on the CPU (encoding and submitting two more
dispatches a sparse layer); the card's idle until the CPU's sums grew by 0.25 ms. With the head, the reads
VRAM served rose from 82.5% to 86.1% (the head's own room in VRAM leaves less to experts, so those the keys
take are ones that are used), and it wrote 6.4% faster, but at 3.82 tokens a pass against 3.46: the two
replies are not the same tokens (the experts sit in other slots: the pair above), and a pass took 21.4 ms
against 20.7. The prompt read 1.5 to 2.7% slower. Past 200,000 positions, where 3,020 experts leave VRAM
without the switch, was not run here.

### Not checked, and the risks

- **Misses at 262,144** are extrapolated; with the switch built, a written token at 96,000 read 10.9 blocks a
  layer (above). A job of the rig reads some 120,000 positions in 180 s; a recording
  at 262,144 takes some 6 minutes of one job, or `KEYHOLE_CHOICES` set on the server through a real session
  (which also answers the next point).
- **A session is not one long text and a reply**: Claude Code's prompts add tool results of a few thousand
  tokens between replies. The written tokens here follow 32,000 to 100,000 positions of one text.
- **The pool's memory**, probed above: 5.4 and 10.7 GB were made and stayed where the card reads them at
  full rate through runs of a few minutes beside the engine. Not checked: other programs pressing on the PC's
  RAM (the pool is the driver's memory, which the engine does not lock), and hours of use.
- **8 KB blocks** are measured above: 28.1 GB/s for lists of 1,024 blocks, as 16 KB blocks.
- **`resolve`** is built, its cost measured above. Its rule is least used lately by ages in runs up to 4,094,
  the lowest slot first among equals; its misses were not compared with the replay's `lru` on the same
  choices.
- **The switch where it was not run**: the server and the app, a Claude Code session, pictures in the
  context, the never-waiting mode's `restart`, 32-bit keys past the gates' 49 tokens, and Flash-Next past its
  gate of 49 tokens with 6 slots.
- **A better rule**: Belady's bound is 2.6 times under `lru` at 100,000. Keeping, or fetching after the
  attention and off the critical path, the blocks the indexer scored just below its cut might close part of
  that; the dump does not record those scores (`idx_select` finds the best 512 only).
- **The link is shared** with the moves' copies (some 2 to 8 experts of 1.77 MB a token) and the CPU's sums.
- **The expected tok/s** assume that the GPU's idle and the VRAM experts' time return to their values under
  100k and nothing else changes; the session's bands hold different work.
- **The head's own layer** is left as it is in all the figures above but the 524,288 row.
- **No pair** measured what the dump switch costs a run (one run read 100,000 tokens at 738.5 tok/s with it,
  and another 120,000 at 714.1 without it, on another day).
- **Flash-Next**: nothing recorded or replayed.

### The cache's size against the experts it keeps in VRAM: under 3% on UD-Q5_K_M (2026-12-13)

The cache's 20,480 slots a layer take 1,678 MB of VRAM in 16 bits, the room of 720 of UD-Q5_K_M's experts (2,301,952
bytes): at the app's load of a context of 262,144 (4,029 to 4,180 experts in VRAM), those 720 leave as the context
passes 81,920 positions, and 3,309 to 3,456 stay. A real session in the app's chat on that file wrote
contexts up to 153,000 with 16.2% of its written picks from RAM below 81,920 positions and 21.2% past them (weighted by
the tokens written), and its GPU waited for the CPU's sums 26% of its writing ([writing-history.md](writing-history.md#the-gpus-share-of-a-written-passs-ram-experts-priced-some-46-of-the-writing-at-a-long-context-2026-12-13-not-built), "The
GPU's share of a written pass's RAM experts, priced"). So the question was whether a smaller cache, which keeps more
experts in VRAM and misses more blocks, writes faster. `KEYHOLE_KVRAM_SLOTS` sets the size; the gates' own runs set it
(4 or 6), so the gates do not depend on its default.

The runs: the app's settings for the file past a context of 131,072, one run a rig job unless said, the reply drawn and
followed from the first run's kept text (`--save`, then `--follow`):

```
ENV="KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
  KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1"
env $ENV [KEYHOLE_KVRAM_SLOTS=S] $E run $MU5 engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N --ctx 262144 \
  --ram-gb 20 --batch 1024 --head $HEAD4Q --draft 8 --temperature 1 --top-p 0.95 --top-k 20 --seed 1 [--vram-gb V] --save|--follow KEPT
```

`--ram-gb 20` is what the app gave the file on this PC (16.3 GB of experts beside the pool's 3.69 GB); with 16, RAM held
5,318 experts and 0.7% of the written picks came from the drive.

**First, what an expert in VRAM is worth, emulated.** The 10,000-token session-like prompt (`$C/qwen-keep/chat.bin`),
600 tokens, with `--vram-gb` pinning the count a full context leaves (7.6172: 3,309), half of it (8.4459: 3,669) and the
load's (9.2746: 4,029), two rig jobs of three runs in turn:

| experts in VRAM | written, tok/s | RAM's share of the written picks | the GPU idle until the CPU's sums, ms a token |
|---|---|---|---|
| 3,309 | 107.37, 109.12 | 24.0% | 2.37, 2.27 |
| 3,669 | 118.80, 116.89 | 16.3% | 1.46, 1.54 |
| 4,029 | 122.02, 112.97 | 14.0% | 1.22, 1.53 |

360 experts more gave 8.9% there. But `--vram-gb` pins the experts the warm-up's plan names, where a long context keeps
those the moves brought in and the keys left (the least used lately leave): the runs at a real context below are what
decide, and they gave a quarter of that.

**At 128,000 positions of this repository's text** (`PROMPT` its first 128,000 tokens as the "Ported" runs above had
them, 400 tokens), 20,480 slots and then 10,240:

| slots | experts that stay | the prompt, tok/s | written, tok/s | RAM's share | the GPU's ms a token: in all, idle | a written run's blocks from RAM a layer |
|---|---|---|---|---|---|---|
| 20,480 | 3,456 | 1,293.31 | 81.75 (211 passes) | 9.9% | 6.27, 1.24 | some 9 |
| 10,240 | 3,820 | 1,265.61 | 78.98 (218 passes) | 8.0% | 6.07, 0.94 | some 44 |

The two texts' passes differ; the first run's passes priced at the second's ms for a pass that checked as many
positions took 0.5% longer. Where RAM serves a tenth of the picks the experts kept save 0.3 ms a token of the GPU's
wait, and the misses and the prompt's shorter parts (19 positions for 39) take it back.

**At 106,000 positions ending in the session-like prompt** (`PROMPT` the first 96,000 tokens above, then the 10,000 of
`chat.bin`; 600 tokens), in the order 20,480, 10,240, 10,240, 20,480:

| slots | experts that stay | the prompt, tok/s | written, tok/s | RAM's share | the GPU's ms a token: in all, idle | the four runs' passes of 1 to 4 positions priced at each run's ms |
|---|---|---|---|---|---|---|
| 20,480 | 3,456 and 3,451 | 1,301.06, 1,276.11 | 90.74, 94.48 | 17.1% | 6.07, 2.20; 5.58, 1.74 | 6,567 and 6,191 ms |
| 10,240 | 3,820 | 1,271.08, 1,231.28 | 90.99, 96.94 | 15.0% | 5.79, 1.89; 5.45, 1.54 | 6,487 and 6,077 ms |

A written run read some 10 blocks a layer from RAM with 10,240 slots and 1 with 20,480. Two runs of one build on the
same passes differed by 4.1 and 6.5%; side by side in the order run, the smaller cache's passes took 1.2 and 1.8% less,
the prompt 2.3 and 3.5% more.

**At 138,000 positions ending in the session-like prompt** (the first 128,000 tokens above, then `chat.bin`; 600
tokens), the same order:

| slots | experts that stay | the prompt, tok/s | written, tok/s | RAM's share | the GPU's ms a token: in all, idle | passes, tokens a pass | the four runs' passes of 1 to 4 positions priced at each run's ms |
|---|---|---|---|---|---|---|---|
| 20,480 | 3,451 | 1,281.35, 1,278.28 | 77.49, 77.47 | 13.3% | 6.80, 1.77; 6.76, 1.72 | 327, 1.83 | 7,836 and 7,835 ms |
| 10,240 | 3,815 | 1,218.79, 1,205.61 | 77.40, 76.78 | 11.0% | 6.38, 1.30; 6.47, 1.38 | 338, 1.78 | 7,572 and 7,636 ms |

Here a pass of as many positions was 2.5 to 3.4% shorter with the smaller cache, but its runs took 338 passes for 327:
with other experts in VRAM the model's sums differ in their last bits, the head drafts from them, and on this text it
kept 262 drafts for 273. So the reply was written no faster, and the prompt was read 4.9 to 5.7% slower.

So a cache of half the size gives a reply's passes some 1.5% at 106,000 positions and 3% at 138,000 where RAM serves a
sixth to an eighth of the picks, nothing where it serves a tenth, and costs a long prompt's read 2 to 6%, more the
longer the context; the replies' tok/s moved within their runs' spread. A session spends some nine tenths of its time
writing and reads mostly short pieces past the cache's rows, so on balance some 1 to 2.5% at contexts past 100,000 and
less below: under the 3% that would make it the default. The 20,480 slots stay.

**The buffers sized for the whole context, emulated.** Beside the cache, the load makes some buffers for every position
of `--ctx` whatever the context holds: the drafting head's keys and values (2 x 268 MB at 262,144 in 16 bits; its layer
is not in the cache), the indexer's pooled keys of the ten sparse layers and the head (11 x 33.5 MB, 32-bit) and the
rotary table (67 MB). Grown with the context instead, as the keys of the sparse layers are, they would leave the
experts some 3.7 KB a position not yet reached. The same 106,000-token run with `--ctx 131072` (one run, after the four
above) loads as such buffers would stand at 131,072: 4,444 experts in VRAM for 4,176, 3,724 staying for 3,451 to 3,456,
the pool 1.68 GB for 3.69. It wrote 91.34 tok/s, RAM 15.6% of the picks for 17.1%, the GPU 5.74 ms a token (idle
1.86), and its passes on the four runs' mix took 6,480 ms, inside the 6,191 to 6,567 of the 20,480-slot runs. Some 270
experts more are worth at most what the cache's 360 were: not built.

**Not checked.** Contexts past 138,000 (a prompt of 230,000 does not fit a rig job of 180 s with its load), where the
cache holds a smaller share of the old blocks and misses more; files with smaller experts, where VRAM holds more; a
rule that sets the size by the load or by the CPU's share of the picks, which the gain here, at most some 1.5%, did
not warrant; the emulation's gap (8.9% from pinned experts against 1.5% at a real context) beyond the reason given.
All of it ran on the engine before the CPU's experts' call was made cheaper ([../writing.md](../writing.md#a-call-of-the-cpus-experts-its-wake-ups-shared-a-task-a-thread-nothing-allocated-2026-12-13), "A call of
the CPU's experts"): with it the GPU waits less for the CPU, and more experts in VRAM are worth less than here.

### Half the cache where the experts are large (2026-12-13)

**Taken back the same day:** a real session did not show the gain, and every file has 20,480 slots again (the end of
this section, and [long-context-history.md](#a-real-session-on-the-half-cache-and-the-pinned-pool-no-gain-both-off-again-2026-12-13-later)).

The section above weighed the smaller cache on a drawn chat reply, whose passes are short: 1.2 to 3.4% of a pass. A
session's time is mostly its calls, in passes of 8 positions, and there the GPU waits for the CPU's experts a third of
a pass: a real session in the app's chat on UD-Q5_K_M took 40.2 ms a pass of 8 with 13.1 idle, where RAM
served 17.6 to 18.0% of the picks past 100,000 positions
([long-context-history.md](#what-a-sessions-calls-cost-deep-in-a-context-and-a-reply-that-copies-its-context-2026-12-13), "What a session's calls cost deep in a context, and a reply that copies its context").
Measured on a reply shaped so (it copies eight pieces of its context; the commands and the whole table are there):

| file, positions | slots | written, tok/s | the prompt, tok/s | RAM's share of the picks |
|---|---|---|---|---|
| UD-Q5_K_M, 85,354 | 20,480 | 187.33, 188.26, 190.49 | 1,414.40, 1,372.18, 1,399.63 | 18.4% |
| | 15,360 | 194.43 | 1,383.33 | 16.9% |
| | 10,240 | 199.11 | 1,328.77 | 15.6% |
| | 5,120 | 198.93 | 1,154.48 | 14.5% |
| UD-Q5_K_M, 150,000 | 20,480 | 182.50 | 1,330.47 | 19.5% |
| | 10,240 | 191.86 | 1,252.90 | 16.7% |
| UD-IQ4_XS, 85,354 | 20,480 | 260.61 | 1,443.86 | 9.9% |
| | 10,240 | 266.27 | 1,370.62 | 7.9% |

Half the cache writes UD-Q5_K_M's reply 5.5 and 5.1% faster and reads its prompt 4.8 and 5.8% slower; a session reads
for an eighth of the time it writes (89 s for 657 in that session). A quarter gives the writing nothing more and takes
17.5% of the reading. On UD-IQ4_XS, whose experts are 1.70 MB and of which VRAM holds 5,821, the half gives 2.2% for
5.1%.

**The rule** (`kvram.rs`, `SLOTS_LARGER`): 10,240 slots where an expert of the model's largest layer takes more than 2
MB (UD-Q5_K_M and UD-Q4_K_M 2.30 MB, the XL files, the 8-bit file 3.34), 20,480 elsewhere (UD-IQ4_XS, the 4-bit-experts
file 1.77); `KEYHOLE_KVRAM_SLOTS` sets it as before. The pools are then 4.53 GB at 262,144 for 3.69, out of `--ram-gb`,
and 360 experts fewer need RAM once the context is full: the same RAM in all (`app/fit.mjs`). `chat.sh` gives UD-Q5_K_M
20 GB past 131,072, as the app reckons it on a PC of 32 GB.

The first run with 10,240 slots stopped after its read for want of RAM the driver would give (the GPU's pieces of the
store's RAM had been taken until it refused one); that is repaired in the same change, and told in the section named
above.

**Not checked:** UD-Q4_K_M, the XL files and the 8-bit file, which take the half by their experts' size; contexts past
150,000; a real session.

**A real session did not show it, and the rule is taken out (2026-12-13, later).** A session of Claude Code on the
engine with this cache (and the pool pinned) beside one of the same day with 20,480 slots, a kind of pass at a time:
0.4 to 4.2% slower from 40,960 to 81,920 positions, where 20,480 slots are not yet in use and cost nothing, and 1.5 to
5.7% faster from 81,920 to 136,000. The 360 experts gave the GPU's wait what they had promised (13.11 ms of a pass of 8
for 15.05, RAM's share of the picks 13.9% for 18.8%), and the cache took most of it back: 80.3 blocks a layer a run
read from RAM for 13.3, the layers up to their picks 12.07 ms a pass of 8 for 10.60. The copy benchmark's misses come
when a copied piece begins and not in its passes of 8, so it priced them low. Every file has 20,480 slots again; the
tables and what is not explained are in [long-context-history.md](#a-real-session-on-the-half-cache-and-the-pinned-pool-no-gain-both-off-again-2026-12-13-later), "A real session on the half cache and the pinned
pool".

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### What a long context costs a token: the experts the keys push out of VRAM (2026-12-05)

A real session of Claude Code on the engine: the 4-bit-experts word with its head, a context of
262,144 with 16-bit keys, no shed; 262 requests, 269,694 tokens written at 119.43 tok/s, prompts of
up to 253,611 tokens. Its load: 4,934 experts in VRAM, "3020 of the experts in VRAM are where a full
context's keys and values go: they leave as it fills, a buffer's one every 1728 positions, and 1914
stay". By the prompt's length (`python -I lab/logparts.py LOG`; ms a token):

| prompt | under 16k | 16k to 32k | 32k to 48k | 48k to 100k | 100k and more |
|---|---|---|---|---|---|
| requests | 9 | 34 | 24 | 55 | 140 |
| written, tok/s | 130.60 | 121.59 | 116.40 | 126.09 | 115.22 |
| GPU: the layers up to their picks | 3.40 | 3.72 | 3.93 | 3.48 | 3.59 |
| GPU: idle until the CPU's sums | 0.53 | 0.44 | 0.41 | 0.62 | 1.34 |
| CPU: the experts that are there | 0.76 | 0.92 | 0.91 | 1.13 | 1.95 |

The 42 requests with prompts of 200,000 tokens or more wrote 108.6 tok/s. The GPU's own layers grew
by 0.19 ms a token from the shortest prompts to the longest; the GPU's wait for the CPU's experts
grew by 0.81, and the CPU's experts by 1.19, as the keys took the room of experts that VRAM had
served (the middle columns mix replies of other kinds: code is written faster than prose).

The kernels that grow with the context, alone (kbench, random weights in this model's shapes, a step
of one position with a timestamp after every kernel, 32-bit keys; `KBENCH_MODEL=35b kbench step POS 1
5`), ms for all ten sparse-attention layers:

| position | 1,000 | 131,072 | 250,000 |
|---|---|---|---|
| the indexer's scores | 0.055 | 0.427 | 0.695 |
| the indexer's choice | 0.056 | 0.272 | 0.270 |
| the attention's scores | 0.184 | 0.282 | 0.247 |
| the attention's sums | 0.283 | 0.535 | 0.485 |

The indexer reads every block's pooled key, 167.8 MB at 131,072 and 320 MB at 250,000 (393 and 461
GB/s); past 2,050 positions the attention reads its 2,048 chosen positions however long the context.
At 250,000 the step's other kernels were slower too (32.5 ms in all against 15.7 at 131,072): keys
and values for 250,065 positions in 32 bits do not fit the card beside the weights, so that total is
not a figure of the engine.

A kernel reads blocks of keys and values from RAM over the card's link at 25 to 28 GB/s for lists of
64 blocks of 16 KB or more, 5 us for a single block, and copies them exactly (`kbench hostgather`, 0
of 8,388,608 words different): the rate a context's old positions kept in RAM would be fetched at.

### What a session's calls cost deep in a context, and a reply that copies its context (2026-12-13)

**Taken back the same day:** a real session showed neither the half cache nor the pinned pool faster, and neither
is the default; what stays is the benchmark, read with that section beside it, and the fix of point 4
([below](#a-real-session-on-the-half-cache-and-the-pinned-pool-no-gain-both-off-again-2026-12-13-later)).

**A real session, by its passes.** A real session in the app's chat on UD-Q5_K_M (the app's settings for a
context of 262,144, `KEYHOLE_TIMES=1`; 146 requests, 99,873 tokens written, contexts up to 174,045) took the engine 772
s: 657 writing (calls 64,542 tokens in 400 s, thinking 33,674 in 244 s, answers 1,657 in 12 s), 89 reading 75,330
prompt tokens, 26 encoding pictures. Of the 648 s its 26,624 passes took, by the log's own tables:

| part of a pass | share of the passes' time |
|---|---|
| the layers up to their picks, on the GPU | 33.7% |
| the GPU idle until the CPU's sums | 24.9% |
| the shared and VRAM experts, on the GPU | 19.7% |
| from the layers' end to the wait for the logits (the head's drafts) | 8.4% |
| the output | 5.0% |
| the caller's picks | 2.1% |

Of the GPU's 161 s idle, 147 were layers where the CPU's part took longer than the GPU's experts, 4 the CPU late for its
picks, 10 the rest. The passes of 8 positions, which a call's text gets, were 37.9% of the time and 42.7% of the tokens:
40.2 ms a pass of 6.91 tokens, of it the GPU idle 13.13 and the CPU's experts 18.04; in 31.2 of such a pass's 40 layers
RAM held 6 experts or more of the picks (the CPU's part 572 us, the GPU's experts 187, the GPU idle 407). RAM served
13.0% of the picks written under 50,000 positions of context and 17.6 to 18.0% past 100,000, where 3,432 experts are
left in VRAM of the load's 4,152.

**The benchmark replies do not show it.** The code reply at the same settings (`docs/benchmarks.md`) takes 27.0 ms a
pass of 8 with 3.99 idle, the session-like chat 29.7 with 6.26, and RAM serves 10% of their picks: one reply of one kind
keeps its experts in VRAM, where a session's calls are about one file after another. So a change that eases the CPU's
part looks smaller on those replies than it is in a session.

**A reply that copies its context.** `lab/copytext.py` makes a text of pieces taken from a prompt at even distances,
far ones in turn, and `run --follow` writes it (a kept run without logits: `commands.rs`, `Saved`): the copies from the
context are kept, so the passes are long as a call's are, and the text changes every 250 tokens as a session's does.
After this repository's first 84,000 tokens of text and the code prompt (85,354 positions, past the cache's 81,920),
eight pieces of 250: RAM serves 18.4% of the picks, and a pass of 8 takes 39.5 ms with 10.8 idle and 15.6 of the CPU's
experts: the session's. The text is the same in every run, so two runs of one build differ by under 1%.

```
head -c $((84000 * 4)) $C/lead/repo-text.bin > deep.bin; cat $F/qwen-code-prompt.bin >> deep.bin    # or 148,646 tokens: 150,000 positions
python -I lab/copytext.py deep.bin copy8.save 8 250
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 \
[KEYHOLE_KVRAM_SLOTS=S] [KEYHOLE_POOL_PIN=1] \
  $E run $MU5 $C/qwen4-35b/warm-wiki-1200.bin deep.bin --tokens 0 --ctx 262144 --ram-gb 20 --batch 1024 --head $HEAD4Q --draft 8 --follow copy8.save
# UD-IQ4_XS: its file and --ram-gb 15, as the app gives it. One run a rig job.
```

| file, positions | the cache's slots, the pool | written, tok/s | the prompt, tok/s | RAM's share of the picks | a pass of 8: ms; the GPU idle; the CPU's experts; up to the picks |
|---|---|---|---|---|---|
| UD-Q5_K_M, 85,354 | 20,480 | 187.33, 188.26, 190.49 | 1,414.40, 1,372.18, 1,399.63 | 18.4% | 39.5, 39.3, 38.7; 10.82, 10.65, 10.26; 15.59, 15.35, 15.31; 10.6 |
| | 20,480, pinned | 192.72 | 1,372.01 | 18.4% | 38.5; 9.78; 14.46; 10.63 |
| | 15,360 | 194.43 | 1,383.33 | 16.9% | 38.1; 9.46; 14.27; 10.91 |
| | 10,240 | 199.11 | 1,328.77 | 15.6% | 36.9; 8.13; 13.47; 11.23 |
| | **10,240, pinned** | **201.81, 200.45, 202.28** | 1,350.25, 1,342.83, 1,319.11 | 15.6% | 36.5; 7.65; 12.39; 11.27 |
| | 5,120 | 198.93 | 1,154.48 | 14.5% | 37.0; 7.24; 12.60; 12.08 |
| UD-Q5_K_M, 150,000 | 20,480 | 182.50 | 1,330.47 | 19.5% | 41.6; 11.77; 16.28; 11.56 |
| | 10,240 | 191.86 | 1,252.90 | 16.7% | 39.7; 9.62; 14.30; 12.28 |
| | **10,240, pinned** | **196.65** | 1,253.24 | 16.7% | 38.6; 8.60; 13.39; 12.31 |
| UD-IQ4_XS, 85,354 | 20,480 | 260.61 | 1,443.86 | 9.9% | 28.4; 3.78; 6.62; 10.57 |
| | **20,480, pinned** | **268.33** | 1,463.44 | 9.9% | 27.4; 2.85; 6.11; 10.59 |
| | 10,240 | 266.27 | 1,370.62 | 7.9% | 27.6; 2.63; 5.48; 11.26 |
| | 10,240, pinned | 272.82, 277.52 | 1,381.53, 1,380.25 | 7.8% | 27.0, 26.6; 2.15, 1.78; 5.01, 4.96; 11.3 |

**What it says, and what changed.**

1. **Half the cache where the experts are large.** A cache of 10,240 slots a layer keeps 360 more of UD-Q5_K_M's
   experts in VRAM past 40,960 positions: the reply 5.5% faster at 85,354 positions and 5.1% at 150,000, the prompt 4.8
   and 5.8% slower (a run's attention in parts of 19 positions for 39, and more of its blocks from RAM). A session reads
   for an eighth of the time it writes. A quarter of the cache writes no faster (its misses cost the layers what the
   experts give) and reads 17.5% slower. UD-IQ4_XS, with 1.70 MB an expert, gains 2.2% and reads 5.1% slower: it keeps
   20,480. The engine now takes 10,240 where an expert of the model is larger than 2 MB (`kvram.rs`, `SLOTS_LARGER`;
   `KEYHOLE_KVRAM_SLOTS` says otherwise), and the app's reckoning of RAM follows (`app/fit.mjs`): the same RAM in all.
2. **The pinned pool.** A worker pinned to each core but one, all looking for a call (`KEYHOLE_POOL_PIN=1`), writes
   2.6% faster on UD-Q5_K_M and 3.0% on UD-IQ4_XS, the CPU's experts of a pass of 8 6 to 8% shorter, and reads as fast.
   The launchers set it for Qwen4-35B-A3B's exact modes; the engine takes it only where every core has two threads
   numbered side by side (`cpu.rs`, `paired`).
3. **Both: 200.45 to 202.28 tok/s for 187.33 to 190.49 on UD-Q5_K_M at 85,354 positions (+7%), 196.65 for 182.50 at
   150,000 (+7.8%).**
4. **The GPU's RAM for the scratch left no room for what came after.** With 10,240 slots the first run stopped after
   its read: `allocating a host buffer: ERROR_OUT_OF_DEVICE_MEMORY`. The GPU took pieces of the store's RAM until the
   driver refused one, and the driver's limit (the RAM of the pools, of the host buffers and of what it takes, on
   Windows half the PC's RAM) then had under 0.23 GB left where the default had 0.84 to 1.07 by the sizes' chance. A
   piece is now taken only while the driver would give a GiB more after it (`direct.rs`, `HOST_MARGIN`; `gpu.rs`,
   `Importer::host_room`): 9 pieces for 10 at these settings, the prompt read as fast (1,399.63 tok/s).
5. **A long pass in halves does not pay as built.** The code reply with VRAM held to 3,301 experts (`--vram-gb 7.6`),
   `KEYHOLE_HALVES` unset: a pass of 8 took 27.26 ms of layers for 27.82 in one piece (up to the picks 12.10 ms for
   9.45, the GPU idle 6.42 for 9.64, the CPU's experts 17.54 for 15.22) and the reply 187.56 tok/s for 199.80, a run in
   halves having neither the state in two copies nor `KEYHOLE_FEW`. With no waits the two halves' layers would take
   some 21 ms.

**Exact.** The gates on this build print their recorded hashes: UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS
`ccedd55e2892fec9`, the 4-bit-experts file with experts moving `8186ed5c33755dce`; the unit tests pass (225). The
cache's size and the pool's shape change where a sum is computed, not what it is.

**Not checked:** a real session on the new defaults; the files between (UD-Q4_K_M, the XL files, the 8-bit file, which
take the half cache by their experts' size); contexts past 150,000 and under 85,354; a reply drawn, or of thinking
(short passes, where the GPU waits less); the pinned pool on other processors than this PC's and the RX 9070 XT's
host's; Flash-Next, which has neither.

### A real session on the half cache and the pinned pool: no gain, both off again (2026-12-13, later)

The section above was "not checked: a real session on the new defaults". It is checked here: a real session in the
app's chat on UD-Q5_K_M with the half cache and the pool pinned (the app's settings for a context of 262,144,
`KEYHOLE_TIMES=1`; 93 requests, 78,052 tokens written, contexts up to 135,989), beside the session of the section
above, of the same day on the same PC, with the whole cache and the pool as it was (146 requests, 99,873 tokens, up to
174,045). The two sessions did different work, so they are set side by side a kind of pass at a time and a part of the
context at a time, by a script that keeps the passes apart (new):

```
python -I lab/logdepth.py LOG         # a session's log by its context: what was written by kind, the passes by their length, the reads
```

**As a whole** the second session wrote 154.15 tok/s for 152.10 (calls 164.5 for 161.3, thinking 140.5 for 137.9), and
read 871.4 tok/s for 847.0. That is inside what two sessions differ by.

**A pass at a time**, the whole cache and then the half cache with the pinned pool, ms a pass:

| context | passes of 1 to 3 | of 4 | of 5 to 7 | of 8 |
|---|---|---|---|---|
| under 40,960 (neither cache in use) | 13.18, 13.26 | 18.62, 19.29 | 26.24, 26.57 | 30.74, 33.24 (38 and 401 passes) |
| 40,960 to 81,920 (the half cache in use) | 14.89, **15.52** | 21.94, **22.11** | 29.54, **29.66** | 36.71, **37.41** |
| 81,920 to 136,000 (both in use) | 15.04, **14.61** | 21.98, **21.09** | 31.95, **30.14** | 42.27, **41.65** |

Slower by 0.4 to 4.2% where only the half cache is in use, faster by 1.5 to 5.7% past 81,920, the same or slower
under 40,960, where the pinned pool is the one difference. Weighed by where these two sessions wrote, nothing.

**Why.** Past 81,920 positions the passes of 8, the whole cache and then the half:

| a pass of 8, ms | whole cache | half cache, pinned |
|---|---|---|
| the pass | 42.27 | 41.65 |
| the GPU idle until the CPU's sums | 15.05 | 13.11 |
| the CPU's experts | 19.72 | 17.78 |
| the layers up to their picks | 10.60 | 12.07 |
| the shared and VRAM experts | 7.62 | 7.86 |
| RAM's share of the picks | 18.8% | 13.9% |
| blocks read from RAM a layer a run (the reads' parts among them) | 13.3 | 80.3 |

1. **The experts did what they were kept for.** RAM served 13.9% of the picks for 18.8%, and the GPU waited 13.11 ms
   of a pass of 8 for 15.05, 3.28 for 5.15 of a pass of 4, 1.52 for 2.48 of a pass of 1 to 3, 6.48 for 9.07 of one of
   5 to 7: some 6% of the passes' time there.
2. **The half cache took most of it back in the layers up to their picks:** 12.07 ms for 10.60 a pass of 8, 8.74 for
   7.92 a pass of 4, 7.01 for 6.42 a pass of 1 to 3. From 40,960 to 81,920, where the whole cache is not yet in use and
   costs nothing, 11.61 for 10.32, 8.41 for 7.64 and 6.70 for 6.11, with 16.0 blocks a layer a run read from RAM. The
   whole cache shows the same at its own depth: past 136,000 it reads 39.6 blocks a layer a run and a pass of 8 takes
   11.86 ms up to its picks.
3. **The benchmark had priced the cache's misses too low.** Its reply reads 188 blocks a layer a run from RAM with the
   half cache, more than the session's, but when a copied piece begins, and its passes of 8 gave the layers up to
   their picks 11.23 ms for 10.62. A natural reply after the same prompt (the model's own code reply, kept and
   followed) reads 60.4 blocks a layer a run for 1.9 and gives 11.08 for 10.54, its layers 23.98 ms for 24.90.
   `kbench kvcache 15` today: ten layers' `resolve` and `gather` of one position 187 us with no block to read, 211
   with 8, 234 with 16, 275 with 32, 397 with 64, 631 with 128, and 382 with none where each layer makes its queue of
   slots again (`KBENCH_M`, `KBENCH_QUEUE=0`; the step between 16 and 32 blocks of results/long-context.md is not there
   today). By those rates a session's misses are a few tenths of a millisecond a pass, where the session shows 1.3 to
   1.5: **not explained.**
4. **The pinned pool is worth a benchmark's 2.6% only where nothing else runs.** Over the whole session a call of the
   CPU's experts took 18 us for 22 and an expert 43.1 us for 43.4; in the benchmark 16 to 17 us a call and 39.4 to
   39.6 an expert for 20 to 21 and 41.8 to 42.4. Beside the app and Claude Code the pinned workers' experts are no
   faster, and a pass saves its 40 calls' 4 us each: under 1%, for seven cores that never rest while the engine
   writes.

**So both are off again.** The cache is 20,480 slots for every file (`kvram.rs`; the rule by an expert's size is taken
out, `KEYHOLE_KVRAM_SLOTS` sets it as before), the app's reckoning and `chat.sh` are as they were, and the launchers no
longer set `KEYHOLE_POOL_PIN` (the engine still takes it, where every core has two threads numbered side by side).
What stays from the section above: the driver's room kept free beside the scratch (`direct.rs`, `HOST_MARGIN`),
`run --follow` on a text without logits, `lab/copytext.py`, and the benchmark, read with this section beside it: it
prices experts kept in VRAM well and a cache's misses badly.

**What the session does say: experts in VRAM are worth their room, where no cache pays for it.** The buffers made at
the load for every position of `--ctx` (the head's keys and values, the indexer's pooled keys and scores, the rotary
table: some 1.2 GB at 262,144) could take the experts' room only as the context fills, as the sparse layers' keys do.
Stood in for by the same benchmark at `--ctx 131072`, where they are half the size (4,470 experts in VRAM at the load
for 4,197, and 3,750 for 3,477 once the cache's rows are full), in one sitting:

| | `--ctx 262144` | `--ctx 131072` |
|---|---|---|
| the reply, tok/s | 183.21 | **200.20** |
| the prompt, tok/s | 1,387.84 | 1,382.89 |
| RAM's share of the picks | 18.3% | 16.3% |
| a pass of 8, ms | 40.3 | 36.9 |
| its layers up to their picks | 10.61 | 10.47 |
| the GPU idle until the CPU's sums | 10.99 | 8.65 |
| the CPU's experts | 15.51 | 13.91 |
| the engine's parts of a pass of 8 (around its layers) | 32.23 | 29.81 |

7.5% by the engine's parts and 9.3% by the reply, with nothing read from RAM for it and the prompt read as fast. The
stand-in also has RAM for 870 more experts (its pools are smaller), and a pass waited 0.56 ms for reads for 1.03. On a
drawn chat this was "too small" (`docs/negative-results.md`); on the passes a session writes it is the largest thing
left.

**Not checked:** the half cache past 136,000 positions in a session; either setting alone in a session (the pinned pool
under 40,960 is the nearest); why a session's passes pay more for a miss than the benchmarks'; the stand-in's gain
with the pools at their size for 262,144.

## The GPU's part of a written token, kernel by kernel

### A context of up to 131,072 positions, and what a size costs

A larger context, to choose from. `open_with` refused more than 49,152
positions because the indexer's choice kept every block's score in workgroup memory, 12,288 of
them. With the scores in a buffer (the third rewrite above) nothing caps the context but VRAM:
`--ctx 65536`, `98304` and `131072` load and run.

**What a size takes at load, and a written token at a short context** (the launcher's flags,
`--ram-gb 24 --no-wait 0` and batches of up to 1,024 as `engine serve` takes them; the code
prompt of 1,354 tokens, then 60 tokens written; `KEYHOLE_TIMES=1`; one run each, `h8-short.txt`):

| `--ctx` | experts in VRAM | the prompt, tok/s | written, tok/s | a token on the GPU's clock, ms | the CPU's experts that are there, ms | written picks VRAM holds | picks stood in for |
|---|---|---|---|---|---|---|---|
| 32,768 | 2,671 | 104.9 | 39.2 | 23.45 | 9.19 | 68.2% | 5.2% |
| 49,152 | 2,300 | 111.1 | 38.6 | 23.81 | 9.64 | 64.5% | 5.6% |
| 65,536 | 2,002 | 107.1 | 36.2 | 25.52 | 11.23 | 61.7% | 5.9% |
| 98,304 | 1,289 | 97.1 | 32.9 | 27.56 | 13.23 | 51.2% | 6.6% |
| 131,072 | 605 | 97.2 | 30.5 | 30.70 | 16.61 | 34.3% | 7.5% |

- **A position costs 58.1 KB of VRAM, and 16,384 of them the room of 344 experts** (2,066
  experts over the 98,304 positions between the first row and the last). Per attention layer,
  of which there are twelve: its keys 2,048 bytes and its values 2,048 (the "49 KB" of the estimate),
  the indexer's raw key 512 and a quarter of a pooled key, 128; once, the rotation table's
  256; and a row of the new scores' buffer, a byte a position for each position of a batch
  (1,024). The engine before this commit loads 2,682 and 2,318 experts at 32,768 and 49,152:
  the scores' buffer takes the room of 12 and 18.
- **What it costs a token is the experts that leave VRAM for the CPU**: its experts that are
  there go from 9.2 to 16.6 ms of a token, and the picks stood in for from 5.2 to 7.5%. The
  layers up to their picks are 10.24 to 10.28 ms at every size (10.21 and 10.18 before the
  commit at the first two sizes: before a context holds 2,051 positions the scores' kernel
  has nothing to compute, and its dispatch and idle workgroups cost 0.03 to 0.07 ms).

**What a filled context adds to a token** (kbench, the step as qwen4.rs submits it, random keys
and values up to the position: only the timing is real; `h6-fill.txt`):

| positions held | 2,000 | 10,065 | 17,000 | 32,000 | 49,000 | 65,000 | 98,000 | 131,000 |
|---|---|---|---|---|---|---|---|---|
| the layers up to their picks, ms | 10.34 | 10.62 | 10.75 | 10.87 | 11.13 | 11.35 | 11.79 | 12.30 |

0.015 ms for every 1,000 positions held, 2.0 ms at 131,000: the indexer scores every block
there is, and one workgroup a position chooses among them. So a token at a full context, by
sum (the table above plus this growth; not run): 26.0, 26.7, 28.6, 31.9 and 34.8 ms at the
five sizes, 38, 37, 35, 31 and 29 tok/s, as long as the experts in memory are the reply's.

**A real prompt fills 16,458 positions inside a job** (the encyclopedia's text six times over,
`wiki-x6-tokens.bin`: 122 to 132 s of reading in batches of 1,024), and what follows it is
another matter than the context's size. The first 60 tokens after it are written at 20.2 tok/s
with `--ctx 32768` and at 17.1 with `131072` (`h9-long.txt`), where the same build writes 39.2
and 30.5 after the prompt of 1,354. VRAM then holds 24.7% and 15.8% of the written picks (68.2%
and 34.3% after the short prompt), 14.0% and 18.8% of the picks are stood in for, and a token
waits 11.5 and 15.5 ms for reads: a long read leaves the prompt's experts in VRAM and RAM,
not the reply's (`results/placement.md`, "a reply starts with the wrong experts in VRAM"). The
layers up to their picks are 10.84 and 10.86 ms there, where kbench has 10.75 at 17,000.
Against the engine before the commit on that prompt, the hot set pinned at 6.5 GB
(`h7-long.txt`): the layers up to their picks 11.83 to 11.03 ms.

**If old positions are to cost less VRAM** (what each would take and buy; the first two were
then built: "Old positions for less VRAM" below):

| what | what it takes | what it buys |
|---|---|---|
| the indexer's raw keys in a ring: a block's four are read once, when the block is pooled, and never again | two kernels index by position modulo the ring (a batch and three positions); a checkpoint carries the raw keys of its unfinished block (at most 3 x 512 bytes x 12 layers); the same bits | 6.1 of the 58.1 KB a position: 73 experts at 32,768, 145 at 65,536, 291 at 131,072 (605 to 896) |
| keys and values as 16-bit floats | the kernel that files them packs, the attention's two unpack; **not the same bits** (a key's 24 bits of mantissa become 11), so it needs a decision and the yardstick of `results/quality.md` | 24.6 KB a position: 291 experts at 32,768, 583 at 65,536, 1,165 at 131,072; and the attention reads half the bytes |
| the scores' buffer for 64 positions of a batch at a time | the batch's indexer in sixteen dispatches with an offset each; the same bits | 0.9 KB a position at batches of 1,024: 45 experts at 131,072 |
| old blocks' keys and values in RAM, the chosen ones brought up | the choice is made on the GPU inside the layer, so each attention layer would wait for the CPU and for up to 8 MB over PCIe | not cheap: some 100 MB a token to carry |

### Old positions for less VRAM

The first two rows of the table above ("If old positions are to cost less
VRAM").

- **The indexer's raw keys in a ring** (the same bits; a commit of its own). IDX_PREP and
  IDX_POOL place a position at its place modulo a ring of a run's positions and four more, a
  multiple of four so that a block's four keys lie side by side; a checkpoint carries each
  layer's four raw keys of the block it falls in (2 KB a layer of its 118 MB); the head's
  layer keeps every position's. A test pools forty positions through a ring of twelve and
  through one that holds them all and wants every pooled key the same. It gives back 6.1 of
  the 58.1 KB a position. **Measured at a context of 131,072** (the launcher's flags, the
  code prompt and 60 tokens, one run, `h24-ring.txt`): **893 experts in VRAM for 605**; the
  60 tokens find 42.7% of their picks in VRAM for 34.3% and are written at 34.1 tok/s for
  30.5 (the 30.5 is the size table's build, which also lacks the pieces merged since: the
  rows alone are 1.2 ms a token); the layers up to their picks take 10.07 ms. At the smaller
  contexts it is 77 experts at 32,768 and 127 at 65,536 (the table at this section's end;
  73 and 145 by the bytes). The bits: `verify --still`
  f6619eb5c28cdb77 and the budget-of-8 file 0887f49479e0968f (a step's ring is twelve
  positions there, so it goes round); `back` 2ccb92608d152a86; `back --top-k 8 --batch 3`
  9c2f4a523203dc10 (back to position 36), and with `--at 43` the same bits at 9 of 9 rows
  after going back to 42, a checkpoint inside a block of four, whose raw keys it carries.
- **Keys and values as 16-bit floats, behind `KEYHOLE_KV16`, off by default** (not the same
  bits: 24 bits of mantissa become 11; a commit of its own). Variants of the three kernels
  that file and read them (`k::kv16`: the kernels' text with its loads and stores swapped;
  the kernels themselves untouched, so without the switch the sources are the gated ones)
  and buffers half as long: 24.6 KB a position. With the switch off: `verify --still`
  f6619eb5c28cdb77, the budget-of-8 file 0887f49479e0968f. No default changes: turning it on
  is a decision. What it costs and what it buys (`h25-kv16.txt`, `h25-session-kv16.txt`,
  `h26-head-kv16.txt`; one run each):
  - **The output, the switch alone** (exact routing, the hot set pinned, the two kept exact
    replies followed for 250 tokens each): the same most likely token at 245 of 249 positions
    on the code reply and 242 of 249 on the prose, KL 5.21e-3 and 3.70e-3 on average. For
    scale: never waiting itself has 240 to 244 and 233 of 249 on the same two replies, KL
    1.5e-2 and 2.7e-2 (qwen4.rs's record).
  - **The scripted session** of eight requests, never waiting, once with the switch: no
    reply ran to its limit without a call (0, 0, 1, 1 and 1 in five sessions without it);
    1,525 tokens at 31.0 tok/s.
  - **Speed, the launcher's flags, the code prompt:**

    | context | experts in VRAM: with the switch, without | written, tok/s | VRAM's share of the written picks |
    |---|---|---|---|
    | 32,768 (200 tokens) | 3,039, 2,748 | 43.1, 42.8 | 71.7%, 70.2% |
    | 131,072 (60 tokens) | 2,068, 893 | 41.3, 34.1 | 62.3%, 42.7% |

    At the default context it buys nothing that one run shows: the 291 experts it adds are
    the least used of the hot set. At 131,072 it buys a fifth. The layers up to their picks
    take 9.88 and 9.98 ms with it for 9.95 and 10.07.
  - **The drafting head with it** (never waiting, 32,768, the same 200 tokens): 40.7 tok/s
    at 3.51 tokens a pass (57 passes; 166 drafts, 143 kept), with 2,179 experts in VRAM and
    63.9% of the picks there; without the head 43.1 tok/s with the switch and 42.8 without
    it. **The head still loses**: its room is 860 experts, which the switch's 291 do not
    give back, and they cost it 6 to 8 points of the picks.

**What a context size costs on the build as it now stands** (the rows read under the first
layer, the raw keys in a ring; no switch; the launcher's flags, the code prompt of 1,354
tokens and 60 written, one run each; the first table's build in brackets):

| `--ctx` | experts in VRAM | written, tok/s | VRAM's share of the written picks | picks stood in for |
|---|---|---|---|---|
| 32,768 | 2,748 (2,671) | 43.2 (39.2) | 68.8% (68.2%) | 5.1% (5.2%) |
| 49,152 | 2,426 (2,300) | 42.4 (38.6) | 66.2% (64.5%) | 5.4% (5.6%) |
| 65,536 | 2,129 (2,002) | 40.9 (36.2) | 63.0% (61.7%) | 5.8% (5.9%) |
| 98,304 | 1,510 (1,289) | 38.6 (32.9) | 54.9% (51.2%) | 6.4% (6.6%) |
| 131,072 | 893 (605) | 34.1 (30.5) | 42.7% (34.3%) | 7.2% (7.5%) |

### Not done, not checked (the third pass)

- **Every number is one run**; the two runs with both switches are 49.97 and 50.95 tok/s.
- **`KEYHOLE_IQ4`** is measured on 500 positions under exact routing, one session, five
  tasks, and the code reply. Not with it on: `--head`, the context going back, contexts other
  than 32,768, a long session, text of more than 250 tokens.
- **Exact-size memory**: the path where the hot set is made again because the budget shrank
  during a load was not provoked; a picture encoded on the model's Gpu was not run.
- **The IQ4_NL product's rate** on these shapes is arithmetic from the layers' clock, not a
  kernel timed alone.
- **The output matrix's rows** were counted in the lab on kept exact passes; nothing of it is
  in the engine, and the CPU's time for the rows is an estimate.
- **The longer read at a smaller batch**, and the rows' shared memory: not run, not started.
- No control was run.

### The bits

`run.sh NAME` in a rig job; `verify` is the gate of `results/README.md` with `--vram-gb 9`.

| run | what happens | result |
|---|---|---|
| `still` | context 64: the keys never leave slot 0 | f6619eb5c28cdb77, all 2,208 picks, KL 1.3e-9 |
| `still-steps` | `--ctx 32768`, a position counted 100 times: the keys reach slots 2, 3 and 4, 24 experts move at each, none leaves | f6619eb5c28cdb77 |
| `moves` | the gate with moves | 17824bbef4fa73ec, 88 moved |
| `back` | the context going back | 2ccb92608d152a86, the same bits at 9 of 9 rows |
| `still-leave` | as `still-steps` with no pin (3,802 experts): 24 leave and 24 move at each slot | all 2,208 picks, KL 1.3e-9, c64f734e60aa2b01 |
| `still-full` | a position counted 1,000 times: the context is full at the 33rd token, 576 experts have left | all 2,208 picks, KL 1.3e-9, d498a10b7bc6f51f |
| `cross` | the encyclopedia's text, 2,743 tokens in pieces of 256 and 8 written, `--ctx 65536 --vram-gb 5.5 --still`: the keys reach slots 2 and 3; main's build against this one | the traces (`KEYHOLE_TRACE`) alike in all 931 lines but for the hash of the slot numbers: every layer's h', picks and sums of 11 pieces and 8 steps, and the logits |
| `restart.sh` | a server never waiting, batches of 16, a position counted 100 times; one request twice at temperature 0, the second with `keyhole_restart` | 216 experts leave in the first; 6,065 experts read back in 3.69 s; the same nine steps and the same text (80 tokens) |

The gates' 46 tokens reach no slot, so `verify` takes `--ctx N`, and `KEYHOLE_ROOM_X=X` in the
environment counts a position X times for the room. Nothing else reads it.

### The gain

The code reply as the launcher runs it (`run.sh code --ctx N`: the prompt of 1,354 tokens, 100
written, `--batch 1024 --ram-gb 24 --no-wait 0`, `KEYHOLE_TIMES=1`), main's build and this
one, one run each (`d2-code-main.txt`, `d3-code-mine.txt`, `d4-lean-32768.txt`). The budget
read 15.86 GB. Never waiting, a run with another hot set writes another text: read the
experts, the shares and the GPU's clock before the tok/s.

| | 65,536: main | this build | 131,072: main | this build | 32,768, `KEYHOLE_IQ4` and `KEYHOLE_KV16`: main | this build |
|---|---|---|---|---|---|---|
| experts in VRAM at load | 2,397 | 3,537 | 1,165 | 3,470 | 3,646 | 3,912 |
| of them, those that leave as the context fills | | 1,152 | | 2,328 | | 288 |
| written, tok/s | 41.3 | 44.1 | 36.6 | 44.4 | 47.9 | 49.9 |
| written picks from VRAM | 66.2% | 73.8% | 49.8% | 74.5% | 75.8% | 77.8% |
| picks stood in for | 5.5% | 4.4% | 6.8% | 4.3% | 4.0% | 3.7% |
| the prompt, tok/s | 105.4 | 109.4 | 104.8 | 104.1 | 103.0 | 115.5 |
| GPU's clock, ms a token: idle until the CPU's sums | 9.09 | 7.34 | 12.70 | 7.16 | 7.03 | 6.10 |
| a token on the GPU's clock | 23.20 | 21.68 | 26.37 | 21.51 | 19.91 | 19.04 |

- **The prompt of 1,354 tokens crosses the first slot** (1,350 positions), so each run of this
  build took one step before its reply: 24 experts left, 24 moved, 1.2 ms.
- **A step while a reply is written, never waiting** (`run.sh code-x --ctx 65536`, a position
  counted 27 times, `d5-full-codex.txt`): at the 47th and the 97th written token, 24 experts
  left and 24 moved in 0.9 ms each with the GPU's part; the 100 tokens were written at 43.8
  tok/s. A step of seven slots at once (a piece of 330 positions counted 27 times): 168 left,
  165 moved, 4.4 ms. Not waited for, a step takes 0.4 to 0.7 ms of the CPU (the server's
  lines). The leavers' reads, 66 MB a step, were not timed apart.
- **Over the real sessions**, by arithmetic on the server's lines (the context held when
  each reply ended, weighted by the tokens written; the room never given back within a
  process): session 4 would have had 280 more experts than a full context of 32,768 holds;
  sessions 5 and 6, at 65,536, 625 and 613 more. At 131,072 the three would have had 2,030,
  1,800 and 1,790 more, where main holds 1,165. By the second pass's table an expert is
  worth 0.21 ms a token for every 100 above 2,100 and 0.39 below: about 1.3 ms of a session's
  31 ms at 65,536. No session was run.

### A batch's rows: priced, not taken

The third pass's list has a batch's rows at 620 MB and reads that some 240 MB of them could
share memory. Priced by reading, with no run; neither way was built.

- **What they are**: 34 buffers of `--batch` positions, 605,360 bytes a position (619.9 MB at
  1,024, the list's figure buffer by buffer). A written token uses one position of each.
- **Rows sharing a buffer**: 222 MB, 80 experts, at 32,768 (231 MB, 83, from 65,536 on: the
  scores' row grows with the context). Three buffers for nine, each set never bound in one
  dispatch and never alive in the same part of a layer: `p`, `qkv` and `ple_out`; `u`,
  `scores`, `att` and `act_experts`; `o` and `q`. Not all of the 240 MB is free: `ple_cs`
  outlives the run (`take_back` reads it), and `ple_in` is written before layer 0 and read at
  layer 1.
- **Experts in the part of the rows a run does not use**: about 100 to 110 at best. A layer's
  experts lie in the one buffer its kernels bind, so the rows would become ranges of the
  shared buffers, and wgpu refuses a buffer that one dispatch both reads and writes: the
  rows bound beside a layer's experts (`hm`, `act_experts`, `n`, `g_up`, `moe_gpu`, `routed`)
  or beside keys and values (`qkv`, `q`, `att`, `chosen`), 243 of the 620 MB, can hold none.
  It would turn every bind group that names one of the other rows into a range, and every
  piece of more than some 64 positions would make those experts leave and return (280 MB
  read back into RAM and sent up again).
- **Why neither**: by this pass's runs 100 experts above 2,400 are 0.13 ms of a token and 0.7
  points of its picks, by the second pass's rate 0.35 ms. So 80 experts are 0.1 to 0.3 ms of
  21.7, which no run shows beside what the text moves. And a liveness misread would hide in
  a long piece, where the scratch `p` would share with `qkv`: there bits cannot be held
  against each other, and only picks and KL stand guard. Half a percent is not worth a
  silent risk in the prompt's path.

## Conversations parked in RAM (`KEYHOLE_PARK=N`, off in the engine alone)

### The same bits

`run` on the code prompt (1,354 tokens), 64 tokens written, greedy, `--still --batch 256 --vram-gb 9`; main's run
kept (`--save`), each other run following it (`--follow`): the share of the same most likely token, and the mean KL.
`KEYHOLE_PARK_PROBE=FILE` parks the context after the prompt, reads another conversation's 2,000 tokens from position
0, takes the first back, then writes.

| Run | Same token | KL |
|---|---|---|
| main, again | 100% | 0.00e0 |
| this change, parking off | 100% | 0.00e0 |
| this change, parked and taken back | 100% | 0.00e0 |
| this change, parked and taken back, `KEYHOLE_KV16=1` (against main with it) | 100% | 0.00e0 |
| with the head (`--draft 8`): main again | 100% | 6.67e-13 |
| with the head: this change, off; parked and taken back | 100% | 1.14e-12; 9.52e-13 |

With the head the runs of one build do not repeat to the bit between processes (main against main, 6.67e-13); this
change's are within that, and every text is the same. Parking 1,354 positions took 0.19 GB (0.16 with 16-bit keys),
0.07 to 0.09 s each way.

Main's speed is not touched: the code reply with the head, 600 tokens, three rounds alternated in one job, main
115.89, 115.40, 113.29 tok/s, this change (parking off) 131.91, 118.87, 116.67, the same text. `cargo test
--release`: main 224 passed, this change 229 (`qwen4::tests::parking_refuses_what_it_cannot_copy`,
`server::park::tests::*`), 1 ignored each, none failed.

### A Claude Code-style session

Two conversations served in turn, 12 requests: a main agent (a system text of `CONTRIBUTING.md`, four tools, the
README and `docs/limits.md` as its first turn, slices of source files as tool results, up to 256 tokens a reply; its
prompt grows from 14,153 tokens to 49,000 to 62,000) and side requests that differ from token 11 on (slices of
`docs/prior-art.md` to summarise, 48 tokens), in the order M S M M S M S M M S M S. `engine serve` with the head,
`--ctx 131072`, `KEYHOLE_KV16=1`, `--ram-gb 12`, greedy; peaks sampled every 1.5 s.

| | parking off | `KEYHOLE_PARK=1` |
|---|---|---|
| the session, at the client | 270.8 s | 116.7 s |
| prompt tokens read of those sent | 272,942 of 345,344 | 70,961 of 291,371 |
| the main conversation's last turn | 64.8 s (62,033 tokens) | 8.0 s (49,073 tokens) |
| written, mean of the 12 replies | 82.4 tok/s | 92.2 tok/s |
| switches parked and taken back | | 9 of 9, 0.27 to 1.36 s each |
| the PC's RAM available, least | 4.88 GB | 3.37 GB |
| the engine's VRAM, most | 12.15 GB | 11.93 GB |

The two sessions' replies, and so their later prompts, differ: a prompt read from zero goes in other pieces than one
read on from a context taken back, which moves the last bits. A parked context's size, fitted on the parks: 29.9 KB
a position and 0.39 GB with 16-bit keys; 50.4 KB and 0.46 GB with 32-bit keys (measured the same way on this PC before
0.1.11): a conversation of 40,000 tokens takes 1.6 or 2.5 GB.

**RAM on a 32 GB PC.** With `--ram-gb 16` the same session left 0.6 to 1.9 GB of RAM available while serving (the
desktop's other programs held some 14 GB), under the 1.5 GB a park keeps free: the server refused most parks there,
and none failed. `--ram-gb 12` left 4.9 GB (the run above). What the store's 4 GB less costs a session was not
measured on this build. On such a PC: `KEYHOLE_PARK=1 KEYHOLE_KV16=1` and `--ram-gb 12`.

### On the reference PC

The same change on the reference PC (RX 7900 GRE, Ryzen 7 7800X3D, 32 GB DDR5; `results/rig.json`), on its main of
2026-12-13, UD-Q5_K_M. Without `KEYHOLE_PARK`: no new warning in the build, `cargo test --release` 230 passed and none
failed, `servecheck` 27 of 27, and the gates print their hashes (UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS
`ccedd55e2892fec9`). The probe as above, the build before the change kept, this one following it; the other
conversation is 2,000 tokens of other text:

```
$E run $MU5 engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 64 --ctx 32768 --still --batch 256 --vram-gb 9 [--head $HEAD4] --save KEPT.bin   # the build before
[KEYHOLE_PARK_PROBE=OTHER.bin] $E run $MU5 engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --ctx 32768 --still --batch 256 --vram-gb 9 [--head $HEAD4] --follow KEPT.bin
```

| Run | Same token | KL | Written |
|---|---|---|---|
| the build before | | | 60.34 tok/s |
| this change, parking off | 63 of 63 | 0.00e0 | 60.15 tok/s |
| this change, parked and taken back | 63 of 63 | 0.00e0 | 59.94 tok/s |
| with the head: the build before | | | 87.38 tok/s |
| with the head: this change, parking off | 63 of 63 | 0.00e0 | 87.46 tok/s |
| with the head: this change, parked and taken back | 63 of 63 | 0.00e0 | 87.71 tok/s |

Here the runs with the head repeat to the bit, and every text is the same. Parking the 1,354 positions took 0.190 GB
(0.195 with the head) and 0.04 s each way. With the copy back into the GPU bound-checked (the commit after this
change), parked and taken back again: 63 of 63 and KL 0.00e0, plain and with the head. Where the app runs an exact Qwen4-35B-A3B word at a context past 131,072,
`KEYHOLE_KVRAM` is on and nothing is parked.

## What a coding client asks of the engine

### A choice of context for Qwen3.8-Flash-Next (2026-11-26)

A bigger context, to choose from. The launch window has a Context list for the Qwen words (32,768,
the default, and 49,152); it sets `KEYHOLE_CTX`, `chat.sh` passes that as the engine's `--ctx`, and
`code.sh` asks Claude Code for a quarter of the context as the longest reply.

| context | experts in VRAM | the longest reply | checked by |
|---|---|---|---|
| 32,768 | 2,689 | 8,192 | `engine serve` with the launcher's flags, the same hour (the web tools' check above) |
| 49,152 | 2,326 | 12,288 | `rig.sh WHO 170`: `code.sh`'s second half with `--ctx 49152`, Claude Code `--bare` with the Read tool: the question about `note.txt` answered in two requests, 873 prompt tokens read at 104.7 tok/s |

**The larger sizes (main c4acccd, the same day).** A rewrite of the indexer's scores
took the engine's limit of 49,152 away, and the list now offers five sizes. Its numbers (the launcher's
flags, a code prompt of 1,354 tokens and then 60 written, `KEYHOLE_TIMES=1`, one run each):

| context | experts in VRAM | written tok/s | picks from VRAM | stood in for | the longest reply |
|---|---|---|---|---|---|
| 32,768 | 2,671 | 39.2 | 68.2% | 5.2% | 8,192 |
| 49,152 | 2,300 | 38.6 | 64.5% | 5.6% | 12,288 |
| 65,536 | 2,002 | 36.2 | 61.7% | 5.9% | 16,384 |
| 98,304 | 1,289 | 32.9 | 51.2% | 6.6% | 24,576 |
| 131,072 | 605 | 30.5 | 34.3% | 7.5% | 32,768 |

**The same table on main c8e1c70** (the indexer's raw keys in a ring, the n-gram rows read while the
first layer runs, the attention's scores in their own kernel; the same flags and prompt, one run each;
the launch window's percentages are these):

| context | experts in VRAM | written tok/s | picks from VRAM | against the default |
|---|---|---|---|---|
| 32,768 | 2,748 | 43.2 | 68.8% | |
| 49,152 | 2,426 | 42.4 | 66.2% | 2% slower |
| 65,536 | 2,129 | 40.9 | 63.0% | 5% slower |
| 98,304 | 1,510 | 38.6 | 54.9% | 11% slower |
| 131,072 | 893 | 34.1 | 42.7% | 21% slower |

With `KEYHOLE_KV16=1` (the attention's keys and values in 16 bits; off by default, not the same bits,
a choice, not a default): 2,068 experts and 41.3 tok/s at 131,072, and nothing one run shows at 32,768
(43.1 for 42.8). Its cost alone, under exact routing over 250 tokens of each kept reply: the same most
likely token at 245 and 242 of 249 positions, KL 5.2e-3 and 3.7e-3, where never waiting itself has 240
to 244 and 233 of 249 and KL 1.5e-2 and 2.7e-2. One scripted session with it: no reply ran to its limit
without a call. The runs: `results/writing.md`.

The first table's numbers, for the record: a position cost 58.1 KB of VRAM then (the keys and values' 49 KB, the indexer's keys, the rotation table,
the scores' row): 344 experts every 16,384 positions, and 100 experts in VRAM are about 0.35 ms of a
token. What is held costs a token little by itself: the layers up to their picks take 10.34 ms at 2,000
positions held and 12.30 at 131,000 on the kernel benchmark (0.015 ms for every 1,000). By that sum a
token at a full context would be written at 38, 37, 35, 31 and 29 tok/s at the five sizes: computed,
not run. What was run and says otherwise: after a real prompt of 16,458 tokens the first 60 tokens were
written at 20.2 tok/s (context 32,768) and 17.1 (131,072), because a long read leaves the prompt's
experts in VRAM and not the reply's. A repeat: `code.sh`'s second half with `--ctx 131072` and
Claude Code `--bare` with the Read tool loaded with 616 experts in VRAM, asked Claude Code for replies
of 32,768 tokens at most, and answered the question about `note.txt` (135 and 120 tokens at 20.3 and
20.8 tok/s, a session's first replies). Not tested: a context past 16,458 positions filled by a real
prompt; a whole session at a larger size. A context read from zero takes its length at about 100
tok/s: 131,072 tokens would be 22 minutes.

The first measurement, at the two sizes the engine took then: 16,384 more positions took the room of
363 experts (13%). By the hot
set's size table (`results/archive/placement-history.md`: 512 experts are about 3.7 points of the picks and 0.7 ms a
token) that is about 0.5 ms a token: an estimate, no session was run at 49,152. 49,152 was the most
the engine took (the indexer's choice held the scores of 12,288 blocks); a rewrite of
those scores takes the limit away, and the list grows when its numbers say what larger sizes cost.
Not tested: a conversation that fills 49,152 positions; the window's Launch button itself (its check
mode prints the lines it would run, and a picture of the window was looked at).
