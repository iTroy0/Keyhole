# Long contexts and kept chats

Contexts past 131,072 tokens, conversations kept in RAM, and long chats kept on the drive.

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/long-context-history.md).

- Past a context of 131,072 the exact modes hold the keys and values in 16 bits and the old ones in RAM (`KEYHOLE_KVRAM`), a pool of 3.69 GB at 262,144 ([how](#ported-free-below-its-cache-and-a-pool-of-the-blocks-it-does-not-hold-2026-12-10)). 16 bits give the same most likely token at 237 of 249 positions, 120,000 tokens deep ([the distance](#16-bit-keys-and-values-at-120000-positions-952-the-same-most-likely-token-kl-83e-3-2026-12-05)).
- With it the 4-bit-experts file wrote 10.6% faster at 230,000 positions ([the gain](archive/long-context-history.md#in-short)).
- At 524,288 a session on UD-IQ4_XS wrote 157.6 tok/s from 262,144 to 388,292 tokens ([that session](#longer-contexts-524288-and-1048576)).
- The keys take VRAM from the experts: 4,952 of UD-IQ4_XS's stay at 262,144 where the code reply at 32,768 has 6,386 ([what that costs](writing.md#a-long-runs-commands-the-moves-gaps-and-a-draft-step-without-its-checks-2026-12-22)).
- Two other conversations are parked in RAM (`KEYHOLE_PARK=2`): two taking turns took 30.92 s for 118.35 ([parking](archive/long-context-history.md#conversations-parked-in-ram-keyhole_parkn-off-in-the-engine-alone)). Contexts whose old keys are in RAM are parked too.
- NemoChonk-Nano's conversations are parked and kept too: one of 11,000 tokens came back in 0.12 s, from the drive after a restart in 0.11, where reading it took 30 ([its times](#nemochonk-nano-parked-and-kept-2026-12-25)).
- **Keep long chats ready** (`KEYHOLE_SAVED`, off unless set): 125,193 tokens read in 62.0 s came back in 0.91 s after a restart; 100,000 tokens take 2.7 GB past 131,072 and 5.0 up to there ([the times](#time), [the room](#size)).
- At most eight checkpoints of the recurrent state are kept, and going back to one is exact wherever a read repeats to the bit ([checkpoints](#the-context-goes-back-checkpoints-of-the-recurrent-state)).

## Old positions' keys and values in RAM: how the indexer's choices repeat, and a design (2026-12-05)

### Longer contexts: 524,288 and 1,048,576

Qwen4-35B-A3B's header gives a context of 1,048,576; the engine offers at most 262,144 today. With the old
keys in RAM, what each would take (the cap's VRAM as above; the PC's 32 GB less some 12 GB that the rest of
the PC used in a session, less some 2 GB of the engine's own beside the experts, leaves about 18 GB for the
pool and the experts):

| | 262,144 | 524,288 | 1,048,576 |
|---|---|---|---|
| the pool in RAM, 16 bits and 32 | 5.37 and 10.74 GB | 10.74 and 21.47 GB | 21.47 and 42.95 GB |
| VRAM that grows with the context: the indexer's pooled keys (1,280 bytes a position), the scores' buffer at batches of 1,024 (1,024 bytes), the rotary table (256 bytes) | 0.34 + 0.27 + 0.07 GB | 0.67 + 0.54 + 0.13 GB | 1.34 + 1.07 + 0.27 GB |
| the head's own cache, as it is today | 0.70 GB | 1.41 GB | 2.82 GB |
| experts in VRAM at a full context, without the head and with it | about 5,560 and 4,450 | about 5,180 and 3,680 | about 4,420 and 2,120 |
| RAM left for experts (16 bits) | 12.6 GB: 7,130 | 7.3 GB: 4,100 | none: the pool alone is more than 18 GB |
| experts in neither, without the head and with it | none | about 960 and 2,460 | does not fit |
| the indexer's pooled keys read a written token, at the 460 GB/s of `kbench step` at 250,000 positions (0.32 GB in 0.695 ms) | 0.73 ms | 1.46 ms | 2.92 ms |

Plainly:

- **262,144 fits**, in 16 bits, with every expert in memory, at the speeds of the table above (115 to 118
  tok/s at a full context with the head). In 32 bits the pool is 10.7 GB, the experts' RAM about 7 GB, and
  1,000 to 2,500 experts would be left to the drive: not worth it.
- **524,288 fits in 16 bits only**, with 960 (no head) to 2,460 (with the head, as it is today) experts left
  to the drive, the indexer at 1.5 ms a token, and misses above 262,144's. By arithmetic, not measured: a
  token of some 8.6 ms at 262,144, plus 0.7 ms of indexer, 0.1 to 0.2 of misses, and the drive's waits for
  the experts in neither (if they are 0.5 to 2% of the picks, 1.6 to 6.4 a token of 320, each a wait of some
  0.5 ms: 0.8 to 3.2 ms): 10 to 13 ms, 75 to 100 tok/s in exact mode. The head's layer would have to join
  the scheme (its cache 1.4 GB in VRAM), and the scores' buffer should then be made for 64 positions of a
  batch at a time (`results/archive/long-context-history.md`, "If old positions are to cost less VRAM": 16 times less).
- **1,048,576 does not fit** this PC in either width: the pool alone is 21.5 GB in 16 bits and 43 GB in 32,
  more than the 32 GB leave beside the rest; and the indexer alone would read 1.34 GB a token (2.9 ms).

#### Past 262,144 in the engine (2026-12-11; run on the RX 9070 XT)

Read in the code before a single run past 262,144 positions, four things stood in the way:

- **naga panicked at 524,288.** `wgpu` 24 fills a kernel's `override`s with naga's `process_overrides`,
  which replaces each array sized by one with its constant length and asserts that no type of that length
  is in the kernel already (`UniqueArena::replace`). The indexer's choice sized its bitmap of a row's
  blocks by `ROW / 32` and `resolve` its bitmap of the context's blocks by `WORDS`: at a context of
  524,288 both come to 4,096 words, the length of each kernel's `hist`, and the load stopped in a panic at
  the first pipeline (main on the card: `assertion failed: added && index == self.set.len() - 1`, exit
  101). The indexer's choice now sizes its one array in the source (`k::idx_select_rows`), and past
  262,144 so does `resolve` (`k::resolve_words`; qwen4/kvram.rs `resolve_source`). `qwen4::kvram::tests`
  runs `resolve` as it was into the panic at 524,288 and both kernels through naga at 4,096 to 2,097,152
  positions.
- **Workgroup memory over what the card gives.** The RX 9070 XT's driver gives 32,768 bytes
  (`maxComputeSharedMemorySize`, vulkaninfo, driver 32.0.32029.2010). The indexer's choice took 36,912
  bytes and a bit a block of the row more (by naga's layout): 41,008 at 131,072, 45,104 at 262,144,
  53,296 at 524,288, over that at every context, though it ran. Its first round's 4,096 bins, the bitmap,
  and the bin's kept scores and their blocks (CAP 2,048 each) had an array each; they are now one array
  of 7,136 words, as none of them is used beside the first round's bins, and the bitmap is cleared once
  that round is done: **32,688 bytes at every context up to some 780,000 positions.** The kept scores
  take what the bitmap leaves: CAP stays 2,048 up to some 258,000 positions, 2,032 at 262,144, 1,008 at
  524,288, and a bin of more scores than that takes the way that reads the scores again, as one of more
  than CAP always did. The same blocks are chosen, in the same order. `resolve` past 262,144 shares
  its bitmap with its histogram of the slots' ranks, which it uses only after the last read of the
  bitmap: 20,576 bytes at 262,148 to 524,288 for some 36.9 KB (up to 262,144 it is as it was, 28,768
  bytes there). The load measures both kernels with naga against `max_compute_workgroup_storage_size`
  past 262,144, and a layer's pool buffer against the largest the card binds, and stops with the
  largest context that fits (`long_check`): on a 32 KB card some 780,000 positions, by the indexer's choice.
- **The switch had to be asked for.** Every position's keys and values in VRAM take 10.7 GB at 524,288 in
  16 bits: more than the card beside the model. Past 262,144 `KEYHOLE_KVRAM` is on unless 0; the RAM
  check (`ram_left`) names the largest context whose pool leaves the experts any RAM. A context past
  the model file's header (1,048,576) is said at the load, not refused.

**The same choice, and its time** (`kbench indexer 131000 15`: the choice against the CPU's on the new
scores, with CAP 64, and on six shapes of scores, all four runs "ALL THE SAME"; then us for 12 layers,
each after 256 MiB of other reads, medians of 15 rounds), main and this build in turn:

| run of | main | this build | this build | main |
|---|---|---|---|---|
| 1 | 227.8 | 242.2 | 236.5 | 241.2 |
| 4 | 260.1 | 237.1 | 257.6 | 259.2 |
| 8 | 235.1 | 263.2 | 241.0 | 465.4 (a run disturbed by another program) |

About 20 us a layer either way, 0.19 to 0.20 ms a written token over Qwen4-35B-A3B's ten sparse layers.
A first form that kept a list of the chosen blocks in place of the bitmap, sorted, took 26 to 32 us a
layer (the list's one counter and the sort); one that always wrote the chosen blocks by reading the
scores again, 28 to 30. Neither was kept.

**524,288 on the card.** UD-IQ4_XS, `KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0
KEYHOLE_TABLE=1 $E run $MUX $C4/warm-wiki-1200.bin PROMPT --tokens 64 --ctx N --ram-gb 16`, PROMPT
17,814 tokens of this repository's text, `KEYHOLE_KVRAM=1` at 262,144 (past it the default):

- With the hot set pinned and pieces under the scratch's 512 (`--batch 256 --still --vram-gb 6`, 3,521
  experts in VRAM in every run), in one job: main at 262,144 twice, this build at 262,144 once and at
  524,288 twice: **every run the same text** (the `written:` line's md5 `8b7724aa4fb1`). At 524,288 VRAM
  held 11.26 GB of a budget of 13.57, the pool in RAM 9.06 GB, RAM room for 4,043 experts (7,172 at
  262,144), and the drive served 0.8% of the picks (0.1%).
- As the app loads (no pin, batches of 1,024): this build at 524,288 loaded and wrote 73.57 and 76.18 tok/s
  (the prompt at 1,196 and 1,017 tok/s), 4,237 and 4,182 experts in VRAM; at 262,144 89.25 and 91.42,
  main 98.47. A read of 17,814 tokens in pieces of 1,024 does not repeat to the bit (`docs/limits.md`):
  the five runs that loaded gave four texts; one of 524,288's two was a 262,144 run's of the same job
  (`8b7724aa4fb1`), the other the text the build before wrote at 262,144 the night before (`0626fcce3d4a`).
- With the cache in use (`KEYHOLE_KVRAM_SLOTS=4096`, 16,384 positions of rows, the same pinned load, 32
  tokens written), so that `resolve` ran at every sparse layer of 244 runs: main at 262,144, this build at
  262,144 (`resolve` as it was) and at 524,288 twice (its histogram in its bitmap): **every run the same
  text** (`1af950faf66a`) and the same `KEYHOLE_KVRAM since the load` line (blocks found in the cache
  1,053.6 a layer a run, read from RAM 1.56, written to RAM 3.06, new 1.50, 0 faults; the pools 5.03 GB at
  262,144, 10.40 GB at 524,288).
- `cargo test --release` on the card: 191 passed, 0 failed.
- **A prompt of 300,000 tokens at 524,288** (the same command, PROMPT the first 300,000 tokens of this
  repository's results, docs and engine sources, `--tokens 128`, no pin, the switch on by itself):
  loaded, read the prompt in 402.3 s (745.6 tok/s) and wrote 128 tokens at 42.11 tok/s, exit 0. The cache
  was put in use once and stayed in use for all 5,772 runs: blocks found in the cache 3,759.0 a layer a
  run, read from RAM 464.90 (3,808.5 KB of keys and values), written to RAM 474.35, new 9.45; 0 faults;
  the pools 9.06 GB. No text to compare it with: main cannot load 524,288, and 262,144 does not hold the
  prompt.

**On the reference PC** (2026-12-12; this build against main at 0.1.10, in one sitting). The RX 7900 GRE's
driver (2.0.416) gives 32,768 bytes of workgroup memory too (`maxComputeSharedMemorySize`, `vulkaninfo`), so
main's indexer's choice took more than it gives there as well, and ran.

- main at 524,288 (UD-IQ4_XS, the code prompt): the same panic, exit 101.
- The gates print their hashes: UD-IQ4_XS `ccedd55e2892fec9` and UD-Q4_K_M `60a33d67c58763ac` (batches of 46),
  the 4-bit-experts file `7b1ae35bde8da98a` (moving: `8186ed5c33755dce`), Flash-Next `f6619eb5c28cdb77`, the
  tokenizer 329 of 329, the chat format 27 of 27. The budget of 8, where the indexer's choice runs, in a step
  and in a batch of 49: Flash-Next `0887f49479e0968f`, Qwen4-35B-A3B's 8-bit file `ab9d8fa397960c8b`; with
  `KEYHOLE_KVRAM=1` and 4 or 6 slots the same two, and going back to 40 with the head `9aef1ff30e0ac980` (the
  same bits at 9 of 9 rows). `kbench rewrites`: the same bits. `cargo test --release`: 225 passed, 0 failed.
- `kbench indexer 131000 7` and `kbench indexer 250000 7`: "ALL THE SAME" with both programs. The choice, us
  for 12 layers in runs of 1, 4 and 8: at 131,000, 179.2, 183.1, 182.4 for main's 176.8, 180.5, 179.6; at
  250,000, 233.9, 236.7, 240.6 for main's 231.5, 233.8, 237.4. Some 1.3% more, 0.2 us a layer.
- UD-Q5_K_M at 262,144 as the app loads it, a prompt of 100,000 tokens (`p100k.bin`,
  [vs-llamacpp.md](vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23)) and 256 tokens written: **the same text** (the `written:` line's
  sha256 `94ad67389f15`); read at 1,375.94 tok/s for main's 1,369.98, written at 129.05 for 126.55.
- The speed of record (the code reply, 3,000 tokens, UD-IQ4_XS as the app runs it, `KEYHOLE_TIMES=1`):
  247.78 and 246.32 tok/s for main's 246.48 and 247.43 in turn, the same text.
- **524,288**, UD-IQ4_XS, the switch on by itself (`KEYHOLE_KVRAM` not set), a prompt of the first 280,000
  tokens of this repository's text, 128 tokens written: loaded (4,261 experts in VRAM, room for 4,043 in RAM),
  read the prompt in 209.3 s (1,337.90 tok/s) and wrote at 120.98 tok/s, exit 0. The cache was put in use
  once and stayed in use for all 5,175 runs: blocks found in it 3,494.0 a layer a run, read from RAM 255.96,
  written to RAM 265.53, new 9.58; 0 faults; the pools 9.06 GB.

The runs' command: `KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1
KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1
KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 $E run MODEL $C4/warm-wiki-1200.bin PROMPT --tokens N --ctx N --ram-gb 16 --head
$HEAD4Q --draft 8` (pieces of 2,048; at 524,288 without `KEYHOLE_KVRAM=1`). The speed of record: the same
without `KEYHOLE_KV16` and `KEYHOLE_KVRAM`, with `KEYHOLE_TURNS=1 KEYHOLE_TIMES=1`, on
`engine/fixtures/qwen-code-prompt.bin` with `--tokens 3000 --ctx 32768`.

**A session in the app at 524,288** (2026-12-12, UD-IQ4_XS, exact, Claude Code through the app; the log's request
lines). The load held 4,941 experts in VRAM (3,961 once the cache fills), and the RAM set, 20 GB, gave the pools their
9.06 GB and room for 6,374 more: 10,335, every expert. 147 requests, prompts up to 388,292 tokens, no error line; the
cache in use for 59,886 runs, 0 faults. Written: 161,824 tokens at 162.6 tok/s; 178.5 under 131,072 (19 requests),
167.6 from 131,072 to 262,144 (50), **157.6 from 262,144 to 388,292** (78). Read: 227,908 tokens at 1,083 tok/s;
1,273 under 131,072, 1,024 from 131,072 to 262,144, 809 past 262,144. The app's figure for this file at 524,288 is 21 GB
(app/fit.mjs).

**The drafting head past 262,144, on the RX 9070 XT** (2026-12-12; `bfb8c2c`, whose engine is main's at
`8f1c8f4` but for `--foresight`). The runs above with the head (the reference PC's) had no run without it beside
them, and none checked that the drafts a pass takes back leave the cache's blocks as they were. Each long prompt
was read once without the head and kept (`--save`), then followed (`--follow`) with the head and, for how far two
loads differ, without it, in one sitting; the most likely token, 524,288, the switch on by itself:

| prompt, tokens written | the head | read | written | drafts kept of made (tokens a pass) | against the kept run: the same most likely token, KL | experts in VRAM |
|---|---|---|---|---|---|---|
| 261,888, 512 (past 262,144 at the 257th) | kept, without | 1,035.47 | 46.51 | | | 4,573 |
| | with | 829.43 | 52.14 | 271 of 347 (2.12) | 506 of 511, 1.79e-3 | 3,467 |
| | without | 1,247.83 | 62.13 | | 509 of 511, 1.15e-3 | 4,532 |
| 300,000, 128 | kept, without | 1,129.84 | 60.56 | | | 4,586 |
| | with | 936.90 | 66.62 | 55 of 66 (1.75) | 121 of 127, 9.85e-3 | 3,553 |
| | without | 1,158.37 | 68.96 | | 119 of 127, 5.47e-3 | 4,618 |

- With the head the reply is as far from the kept one as a second load without it: a read this long does not
  repeat to the bit from load to load (`docs/limits.md`), and nothing points at the blocks taken back. Not to the
  bit: a pinned load that holds such a prompt was not run.
- Every run exit 0, no panic and no line from naga or the driver; the cache put in use once and in use to the
  end, 0 faults, the pools 9.06 GB.
- The head read the prompts some 20% slower: its runs over the prompt, and 1,033 to 1,106 experts fewer in VRAM.
  Written tok/s here keep every token's logits (`--save`, `--follow`), slower than the app's way; past 262,144
  the head kept 1.75 to 2.12 tokens a pass.
- Windows' counters, every 2 s: the engine's VRAM at most 13.43 GB with the head and 13.26 without; its memory
  shared with the GPU 15.49 GB with the head at both prompts and 9.89 without (the pools 9.06). The 5.6 GB more
  is the scratch taking the expert store's RAM (`direct.rs`), not new memory: `Direct::begin` imports the RAM the
  experts already lie in, in pieces of a GiB, and the GPU lays the scratch's experts out from it. The engine takes
  it only where fewer than a third of the experts are in VRAM (`few`: under 3,414 of 40 × 256). With the head
  2,507 and 2,593 stay in VRAM once a full context's keys and values have taken their 960; without it 3,572 and
  3,658. `KEYHOLE_TIMES` printed, in both runs with the head and in neither without it, `the scratch: the GPU took
  5.4 GB of the store's RAM in 5 pieces in 3.54 s, from the read at position 4096, beside it; the process's VRAM
  +1 MB since; all of it laid out from RAM from position 8192` (the 300,000-token prompt: 3.37 s, from 12288, laid
  out from 16384), before the cache was in use (from position 81,920 in every run). Not measured: that Windows'
  counter of memory shared with the GPU counts the imported pieces again, beside the store's own RAM; and where the
  rest of the 5.6 GB goes (five GiB is 5.37 GB).
- At 32,768 on the code prompt (600 tokens, as the app runs it, without and with the head in turn): the same text
  in all four runs, 75.09 and 84.81 tok/s without the head, 111.66 and 119.58 with it, 333 drafts kept of 421
  (2.25 tokens a pass); and pinned (`--batch 256 --still --vram-gb 6`, 300 tokens) the same text, 37.34 and 53.17.
- Other programs held some 3.6 GB of the card's VRAM throughout.

The runs' command: `KEYHOLE_KV16=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_TIMES=1 KEYHOLE_BAR=0 KEYHOLE_TABLE=1
KEYHOLE_HEAD_LIST=65536 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5
KEYHOLE_FEW=1 $E run $MUX $C4/warm-wiki-1200.bin PROMPT --tokens N --ctx 524288 --ram-gb 16 [--head $HEAD4Q --draft 8]
--save KEPT | --follow KEPT`; PROMPT the first 261,888 or 300,000 tokens of the 300,000-token run's. At 32,768 the
same without `KEYHOLE_KV16`, with `KEYHOLE_SPARE_GB=1.2`, on `engine/fixtures/qwen-code-prompt.bin`.

Not checked: the text of a prompt that fills 524,288 against another build's; the head's own layer (1.41 GB in VRAM at 524,288) and the scores' buffer (0.54 GB at
batches of 1,024), which still grow with the context; Flash-Next; a 48 KB or 64 KB card.

### Prior art

Searched on 2026-12-05 (the search's summaries only; the papers were not read), and `docs/prior-art.md`
holds nothing on it yet: keeping a sparse attention's keys and values in host memory with a GPU-side cache of
blocks is published work. RetroInfer keeps a GPU-side block cache of the KV cache, with the replacement done
asynchronously (https://arxiv.org/html/2505.02922v2); HGCA keeps recent blocks on the GPU and moves the
oldest to CPU memory, first in first out (https://arxiv.org/pdf/2507.03153); OasisKV prefetches sparse blocks
ahead of the decode (https://arxiv.org/pdf/2608.08097); HERALD retrieves KV blocks for block-diffusion models
by the CPU and the GPU together (https://arxiv.org/pdf/2606.21633). Nothing here is claimed new. What differs
is the setting: the model's own trained indexer chooses the blocks (DeepSeek's sparse attention,
`docs/prior-art.md`), the arithmetic stays exact, and the GPU resolves and gathers the misses inside the layer
with no CPU in the loop. OasisKV's lookahead prefetching is the kind of rule that "A better rule", below,
asks about.

### Ported: free below its cache, and a pool of the blocks it does not hold (2026-12-10)

The switch built again on the engine of 2026-12-10, whose attention had become five kernels: for a step and a
short run `attend_scores`, then `attend_class` and `attend_join` (or `attend` with `KEYHOLE_CLASS=0`); for a
longer run `attend_group`. Each of them that reads keys or values has a twin that reads them through the
table (qwen4_kernels/kvram.rs `kvram_attend`), and a run longer than a part attends part by part by
`attend_group`'s twin, on each part's `Pos`. Off unless `KEYHOLE_KVRAM=1`, and only where the context is
longer than the cache's rows; the cache's slots in `KEYHOLE_KVRAM_SLOTS` (20,480 unless set).

#### What changed against the first build

- **Free until the context passes the cache.** A sparse layer's `rest` holds the attention's own jobs and,
  after them, the cache's (`resolve`, `gather`, the cache's `prep`, the attention's twins); every dispatch of a
  layer's jobs (a step's, a piece's, a pair's second piece's, a half-run's) goes through one function
  (qwen4/kvram.rs `rest`), which runs the attention's own until the cache is in use and the cache's after. The
  first run that would pass the cache's rows puts it in use (`spill`): every block filed so far is at its own
  row already, so each is given the slot there, and nothing is copied. Going back within the rows puts every
  block before that position at its own row again (`clear`, `stage`, `unstage`) and the attention's own jobs
  return; going back past them forgets the blocks from there on. The key of the commands made ahead says
  whether the cache is in use, so commands made for one are never run in the other; runs made ahead and
  half-runs are never longer than a part.
- **Each block in one place.** The first build kept every position in the pool and wrote each new one twice;
  the pool took 5.37 GB of the 16 the experts were given, and the experts' store (10.6 GB, 5,966 slots) read
  experts from the drive all through a prompt: 1 to 3 ms a layer a piece, against 0.1 with every expert in RAM.
  Now a block is in the cache or in the pool: `resolve` sends the block of each slot it gives to the pool, to
  the slot there that the block coming in leaves, or else to one off a stack of the pool's free slots; `gather`
  moves both over the link, each read before either is written. The pool is every block the cache does not
  hold, and no fewer than it holds (for `stage`): 45,056 blocks a layer at 262,144 positions, 3.69 GB in 16 bits.
  The pool and the experts the switch keeps in VRAM then take the RAM that those experts take without it.
- **The scratch kept.** A long read lays a piece's RAM experts out on the GPU from the store's RAM (the
  scratch, qwen4/direct.rs) where RAM holds most of the model's experts: three quarters of the slots. The
  store of 12.3 GB (6,908 slots) fell under that, and 128,000 tokens read 1.3% slower below the cache's rows,
  where the GPU runs the same jobs. The rule now counts the pool's RAM as RAM given; without the switch it
  counts the store's slots, as before.
- **Slots from a queue.** `resolve` ranked every slot of the cache by age whenever a run needed one, which a
  written token does every fourth position for its own new block: at 20,480 slots, 31 us a layer of `resolve`
  and `gather` against 14.5 with no slot to give. Now a ranking fills a queue of the 4,096 slots used least
  lately (those that hold nothing first), and the runs after it take theirs from it in order, passing over
  any a run has read since; a run that finds it short ranks again and takes all its slots from the new queue.
- **20,480 slots.** At 230,000 positions a cache of 10,496 slots (41,984 positions) read the prompt 7.1%
  slower than keys in VRAM: a part of a 1,024-position piece is 20 positions, and the parts read 419 blocks a
  layer each from RAM, the cache too small for a piece's choices. One of 20,480 read it as fast, its parts 39
  positions and 367 blocks; one of 32,768 as fast too, but its passes gained less (below).

`kbench kvcache [RUNS]`: ten layers' `resolve` and `gather` in turn, as a written token at position 200,000 of
262,144 in 16 bits runs them, each cache holding the latest 20,480 blocks at random ages and the pool every
older one; the token chose 512 blocks (128 of them the latest in a row), m of them in the pool. On the card's
clock, the median of 15, after 15 ms of copies that keep its clocks up:

| ten layers' `resolve` and `gather` | no slot to give | its own new block | m = 8 | m = 32 | m = 128 |
|---|---|---|---|---|---|
| every slot ranked in every run | 145.2 us | 311.3 us | 342.1 us | 483.5 us | 795.8 us |
| from the queue (`KBENCH_QUEUE=0`: the first, which ranks) | 146.9 us | 181.6 us | 204.7 us | 274.8 us | 631.0 us |

`KBENCH_POS=199999` is a token whose own block the cache holds (no slot to give at m = 0).

#### The gates

On the final code (`62d00b5` and its records): without the switch, Qwen4-35B-A3B's 46 tokens `c01cb1a95f03ab1d`
in a step and a batch of 46, its budget of 8 `ab9d8fa397960c8b` in a step and as a pair of 24 and 25, going back
with the head `ef9e70d34fde17a3`, the same bits at 9 of 9 rows; Flash-Next's `f6619eb5c28cdb77` and budget of 8
`0887f49479e0968f`. `cargo test`: 180 passed, 0 failed; `kbench rewrites`: the same bits. With
`KEYHOLE_KVRAM=1`: the budget of 8 with 4 and 6 slots (the cache in use from position 16 or 24, blocks written
to RAM and read back in every run), `ab9d8fa397960c8b` in a step and as the pair, 0 faults; going back with the
head, a budget of 8 and batches of 4, to position 40 (past the cache: `clear`) `9aef1ff30e0ac980` and to 12
(within it: `stage` and `unstage`) `862ba84bffe32454`, the same bits at 9 of 9 rows as without the switch;
Flash-Next's budget of 8 with 6 slots `0887f49479e0968f`. The commands are the gates' own
(`results/archive/exactness-history.md`, "The gate"; `CONTRIBUTING.md`) with `--top-k 8` for the going back, and
`KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4` (or 6) before them. One gate caught a slot given twice: an early queue
handed out again, when it was made anew in the same run, the slots taken from the old one (the same bits at 0
of 9 rows going back to 40); the run now takes them all from the new one.

**unsloth's files** (2026-12-10, after the cache became the default of every exact mode past a context of 131,072):
each file's gate with the indexer's budget of 8 (`verify --vram-gb 9 --still --top-k 8` against the file's own check
file of `results/files.md`, a step and a batch of 46) and going back to 40 with the head (the command above, with
`$HEAD4Q`), without the switch and with `KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4`, which read blocks back from RAM in
every run (0.13 to 0.39 a layer a run). Each pair printed the same hashes, a step the batch's, and going back the same
bits at 9 of 9 rows either way:

| file | verify, a step and a batch | going back: after it, and the second prompt's reply |
|---|---|---|
| UD-IQ4_XS | `b898f3de4d09daaf` | `0090e05aeb01b28a`, `2bec6866dc5271f0` |
| UD-Q4_K_M | `9ee6e79fbe8f14da` | `55016f06d099f9e0`, `16d9503da1cf69bf` |
| UD-Q5_K_M | `caaebae34a9bce03` | `0bdd9c7981d6625e`, `7a6b0cd753b16387` |
| UD-Q6_K_XL | `41079ad4dac43af9` | `30cb30faaeb7a113`, `c347a34b131b83ee` |
| UD-Q4_K_XL | `470902bf6b1c8f86` | `98c2119bf9a6e68c`, `ad6b75c59ce56904` |
| UD-Q5_K_XL | `c3c2c584c71696cc` | `79d3c960307061d2`, `6bbfb54aedb1699d` |
| the 4-bit-experts file (its gate's check file, `$C4/iq4/model-check-prose.bin`) | `3525b4f31b95ecf9` | `05a322c56847e110`, `e44919d50f47493a` |

```
CQ=$C/quants; for n in iq4xs q4km q5km q6kxl q4kxl q5kxl; do   # the file of each: $MUX, $MU4, $MU5, the XL files' first parts
  [KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4] $E verify FILE $C4/warm-wiki-300.bin $CQ/$n/model-check-prose.bin --vram-gb 9 --still --top-k 8 [--batch 46]
  [KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4] $E back FILE $C4/warm-wiki-300.bin engine/fixtures/qwen-ref-code-tokens.bin \
    --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --top-k 8 --head $HEAD4Q
done
```

Every file the app runs in an exact mode now has these with 4 slots; the 8-bit file's are the ones above. The
budget of 8 is the indexer's (`--top-k 8`), so these hashes are not the files' gates of `results/files.md`.

#### Speed

The 4-bit-experts file as the app runs its word at a context of 262,144 (16-bit keys, its 4-bit head, drafts
up to 8), each run a rig job of its own:

```
KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_FEW=1 [KEYHOLE_KVRAM=1 [KEYHOLE_KVRAM_SLOTS=S]] \
  $E run $MQ4E $C4/warm-wiki-1200.bin PROMPT --tokens 400 --ctx 262144 --ram-gb 16 --batch 1024 --head $HEAD4Q --draft 8
```

PROMPT: the first 96,000 (512 tokens written), 128,000 or 230,000 of the 443,921 tokens of 1.32 million
characters of this repository's text (`results/writing.md`, `results/writing.md`, `results/drafting.md`,
`docs/negative-results.md`, `docs/architecture.md`, then `engine/src/qwen4/*.rs` in order), made by `$E tokens
$MQ4E @TEXT OUT`. The replies are the most likely tokens, and where the experts sit in other slots a long
piece adds its VRAM experts in another order (above, "64,000 positions"), so two builds write other text
after a while: tok/s then compares two texts. "The passes" compares the work: the keys-in-VRAM run's passes,
each at the other run's ms for a pass that checked as many positions.

| | the prompt, tok/s | written, tok/s | tokens a pass | the passes | the prompt's pairs below 81,920 positions, past them |
|---|---|---|---|---|---|
| **96,000**, keys in VRAM | 1,258.49 | 165.10 | 2.17 | | |
| the first build, 10,496 slots | 1,188.78 | 166.25 | 2.19 | +0.1% | +3.43 s, +1.10 s |
| this one | 1,234.64 | 159.43 | 2.13 | +1.9% | +1.48 s, -0.01 s |
| **128,000**, keys in VRAM | 1,267.70 | 158.39 | 2.22 | | |
| 20,480 slots, every position in the pool | 1,221.57 | 185.11 | 2.76 | -1.0% | +2.36 s, +1.47 s |
| the same, `--ram-gb 19.5` (the store 14.1 GB) | 1,258.59 | 170.75 | 2.45 | -0.0% | -0.01 s, +0.74 s |
| each block in one place, no scratch | 1,245.84 | 169.59 | 2.61 | +2.4% | +0.83 s, +0.97 s |
| the same with the scratch | 1,260.40 | 166.02 | 2.41 | +2.2% | +0.67 s, -0.11 s |
| this one (the queue) | 1,250.41 | 169.40 | 2.41 | +0.3% | +1.00 s, +0.42 s |
| **230,000**, keys in VRAM | 1,195.91 | 144.94 | 2.25 | | |
| the same again | 1,184.75 | 145.26 | 2.25 | -0.3% | +0.83 s, +0.96 s |
| the first build, 10,496 slots | 1,110.50 | 153.84 | 2.19 | -9.6% | +3.70 s, +11.10 s |
| 20,480 slots, every position in the pool | 1,192.41 | 155.78 | 2.21 | -9.5% | -0.16 s, +0.75 s |
| 32,768 slots, every position in the pool | 1,206.55 | 165.78 | 2.61 | -5.7% | +0.49 s, -2.20 s |
| each block in one place, no scratch | 1,206.40 | 158.87 | 2.26 | -10.4% | -0.09 s, -1.61 s |
| this one (the queue) | 1,194.34 | 160.32 | 2.33 | -9.6% | -1.19 s, +1.40 s |

The prompt's first 40 pairs (81,920 positions) are the same work with or without the switch, as the cache is
not in use there: two runs of keys in VRAM at 230,000 differ there by 0.83 s of 64.9 (1.3%), and the builds
with the scratch by -1.19 to +1.48 s, so a prompt's tok/s here is within some 2% of noise. The 230,000 runs'
passes, on the same mix, took 9.5 to 10.4% less time in all four builds of 20,480 slots or fewer, where the two
runs of keys in VRAM agreed within 0.3%: written with the experts' reads 92 to 95% from VRAM for 81%. In this
build a pass of two positions at 230,000 waited 0.43 ms for the CPU's sums for 1.83, and its layers up to
their picks took 6.89 ms for 6.45 (`resolve`, `gather`, the reads through the table, the pool's link); at
128,000, 0.57 for 0.76 and 6.45 for 6.18: the wait it saves there is the cache's own work. At 96,000, 14,000
positions past the cache's rows, it keeps some 160 experts in VRAM and costs a little more than they give.

#### Not checked, and where it stands

- A real session: the server and the app with the switch, Claude Code's prompts of tool results between
  replies, a compaction going back within the cache's rows, pictures. Every run above is one long text and a
  reply.
- unsloth's files: their experts are larger, the store's RAM fills differently, and the pool's 3.69 GB comes
  from the same `--ram-gb`; not run. Flash-Next past its gate of 49 tokens; 32-bit keys past the gates; the
  never-waiting mode's `restart`.
- One run of each build at each length; the prompt's numbers within some 2% of noise (above).
- A better rule for the cache than least used lately (Belady's bound, above, "The replay"); the head's own
  layer, which keeps every position's keys in VRAM.

It pays where a context is long: past some 150,000 positions of the 4-bit-experts file, a reply's passes some
10% shorter at 230,000 for the same prompt speed; up to the cache's 81,920 positions it costs nothing, and between
there and 128,000 it is within 2% either way. The experts held in all are the same with it and without it: the RAM
the blocks take is the RAM VRAM's keys gave back, so as many experts more sit in VRAM as fewer sit in RAM. So the
launchers and the app turn it on in Qwen4-35B-A3B's exact modes past a context of 131,072, where the keys are held in
16 bits (`chat.sh`, `app/engine/modes.mjs`; `KEYHOLE_KVRAM=0` turns it off, in the app among the further switches);
the never-waiting mode has it only where it is set, its restart not tried with the cache.

**Two sessions in the app, at a context of 262,144.** The 4-bit-experts file, with the switch: written 168 to 175
tok/s from 132,000 to 255,000 tokens of the conversation, where a session on the same file without it had written
156.1 tok/s at 132,000 to 180,000, 140.5 at 180,000 to 230,000 and 134.9 at 230,000 to 255,000. UD-Q6_K_XL, with the
switch (its load: 3,560 experts in VRAM, room for 6,675 in RAM): 122.3 tok/s at 82,000 to 132,000 tokens, 130.4 at
132,000 to 200,000 and 127.2 at 200,000 to 255,000, where a session without it had written 123.5 and 114.8 (three
requests past 132,000). Both compacted at about 255,000 tokens and went on; the cache went back within its rows, 0
faults. The sessions' replies differ, so these are not one prompt's speeds.

**Served.** `engine serve` with that word's settings and the switch (`--ctx 262144 --ram-gb 16 --head $HEAD4Q
--draft 8`), three requests: a question after 258,000 characters of this repository's text (97,550 tokens read in
77.85 s, 1,253.0 tok/s; the cache in use from position 81,920 of it, 484 runs of 10 layers, 0 faults), the same
conversation with one more question (97,582 tokens kept), and a short new one (13 kept: the context went back within
the cache's rows, and the attention's own kernels ran again). Each answer read as the question asked. After each
request the server writes the cache's counts (`msg_N: KEYHOLE_KVRAM since the load: ...`).

## Qwen3.8-Flash-Next: numbers

### The context goes back: checkpoints of the recurrent state

2026-11-26 (`Qwen4::keep`, `rewind`, `engine back`; not yet
run again). Until now a prompt that differed from the context anywhere before its end
was read again from its first token: the linear-attention layers' state sums up every
position before, and one copy was kept.

**What it cost** (the server's logs of four real sessions, 62 requests answered;
counts and seconds only): five prompts left the context. Read again from zero: 5,429 tokens
in 49.1 s, 11,999 in 108.4 s, 1,317 in 14.6 s, 1,378 in 14.6 s, and 27,874 tokens of which
20,480 were read in 162 s before the session ended. Where they differed, against the end of
the prompt before (where the reply began): three inside that reply (+332, +390, and +4,095,
the last token of a reply cut off by its limit), one 7 tokens before it (a reminder
appended to the user's message), one at token 9 (the effort changed: nothing can be kept).

**What a sequence carries beside what is filed by position** (docs/qwen4exp.md section 11;
`engine back` prints the total):

| what | where it lives | bytes |
|---|---|---|
| S of the 36 linear-attention layers, 48 matrices of 128 x 128 each | VRAM | 113,246,208 |
| their convolution windows, 3 positions of 10,240 channels | VRAM | 4,423,680 |
| the n-gram layer's history, c of 9 positions | VRAM | 368,640 |
| with the head: its residual of the position before, 4 x 2,560 | VRAM | 40,960 |
| the n-gram layer's two tokens, the position, the ring's copy | the CPU | a few words |
| **a checkpoint** | RAM the GPU copies into (`Gpu::host`) | **118,038,528** (with the head 118,079,488): 42.7 experts' worth |

Filed by position, and so in no checkpoint: the attention's keys and values, the indexer's
raw keys and block keys (a block's is made when its last position is run), the head's
cache. A position run again writes its own before anything reads them. What only steers
where experts are (uses, what written tokens used, RAM's ages) stays as it is.

**What a copy costs** (`engine back`, each waited for; the engine itself waits for neither):
4.7 to 4.8 ms to keep a checkpoint, 4.3 to 4.5 ms to go back to one, 0 bytes more of VRAM
in use. The first time a checkpoint's memory is allocated it takes 17 to 88 ms in all (eight
times a process at most; the memory is then used again). A copy takes 43 experts' room in
VRAM and 4.7 ms to bring to RAM: none is kept in VRAM.

**Where they are.** One where every batch ends: that is where a reply starts, and, as the
server reads a prompt a call a piece, every 1,024 positions of a long prompt. One behind a
written token once 1,024 positions have passed since the last. At most eight, 0.94 GB of
RAM, 342 experts' worth: if that came out of the experts' 24 GB it would be 4% of what RAM
holds, about 1.6% of the speed by the measurement of 20 against 24 GB above; taken from the
7 GB left beside them it costs no speed. With one too many, the one leaves whose leaving
opens the smallest gap for how far back it lies (`leaves`). The rule replayed on the counts
of a real session (S4 in `results/clients.md`) up to its 27,824 tokens (`cargo test`,
`checkpoints_stand_close_near_the_end`; the simulator says, no rig):

| checkpoints kept, of 8 | 10,342, 16,390, 18,438, 21,925, 24,384, 25,408, 26,432, 27,257 |
|---|---|
| a prompt that differs N tokens before the end reads, beyond those N | 100: +467; 300: +267; 600: +792; 1,500: +916; 3,000: +440; 6,000: +3,386; 12,000: +5,482; 20,000: +7,824 |
| the same with an even spacing instead | 600: +3,864; 1,500: +2,964; 3,000: +1,464; 6,000: +1,659; 12,000: +2,507 |
| with 16 checkpoints, 1.9 GB | at most +1,027 at any of those N |

The five prompts above would have read 1,086, 609, 293, 1,378 and 617 tokens: about 40 s
in place of about 400 (computed from the rule and the reading speeds below, not run).

**Exactness** (`engine back`: a prompt and a reply, then the same prompt with another
token at D read from the latest checkpoint at or before D, then the same from zero, the
same tokens written both times; exact, `--still`, the hot set pinned):

```
$E back MFLASH C/qwen-engine/warm-wiki-300.bin C/qwen-ref/code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40        # the gate, 25 s
$E back MFLASH C/qwen-engine/warm-wiki-300.bin C/qwen-engine/code.bin --vram-gb 7 --still --batch 256 --tokens 8 --at 1200
$E back MFLASH WARMQ C/qwen-engine/wiki-tokens.bin --vram-gb 6.5 --ram-gb 24 --still --tokens 16 --at 2600 [--long 4096 | --scratch-from 100000]
```

| prompt, tokens | read in pieces | differs at, back to | read after going back | the same from zero | the reply's logits, against from zero |
|---|---|---|---|---|---|
| code, 55 | of 4 (as steps) | 40, 40 | 15 in 0.64 s | 55 in 1.65 s | **the same bits**, 9 of 9 rows: `2ccb92608d152a86` (the gate) |
| the same, `--batch 3 --top-k 8`: the indexer choosing, a checkpoint inside a block of four | of 3 | 40, 36 | 19 in 0.69 s | 55 in 1.28 s | the same bits, 9 of 9 |
| the same at `--vram-gb 5`, without the head and with `--head MTP` (passes, drafts taken back) | of 4 | 40, 40 | 15 in 0.6 s | 55 in 1.6 s | the same bits, 9 of 9, and one hash both ways: `44fb1d4e934ae8fc` |
| code, 1,354 | of 256 | 1,200, 1,024 | 330 in 5.48 s | 1,354 in 20.33 s | the same bits, 9 of 9 |
| encyclopedia, 2,743 | of 1,024, the old way (`--long 4096`) | 2,600, 2,048 | 695 in 7.36 s | 2,743 in 24.38 s | the same bits, 17 of 17 |
| the same | of 1,024, by expert without the scratch (`--scratch-from 100000`) | 2,600, 2,048 | 695 in 7.75 s | 2,743 in 24.25 s | the same bits, 17 of 17; all 33,360 picks |
| the same, as the server reads it | of 1,024, by expert with the scratch | 1,500, 1,024 | 1,719 in 12.43 s | 2,743 in 18.59 s | other bits; all 82,512 picks the same; KL 1.6e-9, at most 9.4e-9 |
| the same | the same | 2,600, 2,048 | **695 in 5.22 s** | **2,743 in 18.51 s** | other bits; 711 of 33,360 picks differ, the first at position 2,073; KL 4.7e-5, at most 3.2e-4; the same most likely token at 17 of 17 |

- **Going back is exact.** Wherever a read repeats to the bit, the reply after going back
  has the bits of the reply from zero: pieces under 512 positions, the old way at any
  length, pieces by expert without the scratch; with the head; with the indexer choosing
  past 2,050 positions; with a checkpoint inside a block of four.
- **A piece that goes through the scratch does not repeat to the bit, with or without
  going back**, and the last row is that, not the checkpoint. Its sums are added in an
  order that follows what RAM holds (`long_experts`). The command's control, which no
  checkpoint has a part in: the first read and the last, both from zero, on the 2,600
  tokens the two prompts share, differ in 743 of 124,800 picks, **the first at position
  1,845, layer 21**: the tie of one part in a million recorded above for this text. The
  read after going back continues the first read's context, as it must; the read from zero
  took the tie the other way, and from there the two are two courses of the same model
  (2% of picks). Where the prompt changes before the tie (the row above it) no pick parts.
  Two reads from zero with RAM alike (`--at 500`, which finds no checkpoint to go back
  to): other bits, KL 2.2e-13.
- **With `--still` off** (the 1,354-token row, experts moving as they do in a server): the
  bits follow where the experts are, as between any two exact runs, and the picks are the
  same: all 15,840 of the positions read again, KL 1.1e-12 (at most 5.8e-12), the same
  most likely token at 17 of 17; 330 tokens in 6.21 s where from zero it is 23.75 s.

**Never waiting, what "the same" means.** What is kept of a context was never a fresh
read's in this mode: the model's own tokens were computed with stand-ins and are kept as
they were computed. Going back keeps that contract and no other: the positions before the
checkpoint are what the context held, to the bit; the tokens read again are routed
exactly, as every prompt is; what is then written depends on what VRAM and RAM hold by
then. Checked on the gate's command with `--no-wait 0`, twice: the row the prompt gives has
the bits of the read from zero and all 720 picks are the same; the eight written rows
differ from the reply after a read from zero by a KL of 4.4e-3 (at most 1.8e-2, the same
most likely token at 9 of 9), inside the mode's own distance from exact (2 to 3e-2); and
both runs hash to `9f82120fea1ac87e`: the same calls give the same bits, going back
included.

**Before and after, through the server** (`lab/session.py back`: Claude Code's system
prompt and tools and a pasted file, 3,309 tokens; a second question; then the second reply
sent back with a word put into its middle; then that request once more, as a client's
retry; the launchers' mode; one run of each executable, main's as it was built at 10:30):

```
WHO=name bash lab/session.sh qwen back OUT [MAIN/engine/target/release/keyhole-engine.exe]
```

| request | the prompt differs | main: kept, read | this build: kept, read |
|---|---|---|---|
| 1: the first prompt, 3,309 tokens | | 0, 3,309 in 30.03 s | 0, 3,309 in 28.75 s |
| 2: a turn that continues the context | | 3,333, 29 in 1.32 s | 3,333, 29 in 1.50 s |
| 3: the reply sent back changed, 3,409 tokens | at 3,372 of 3,386 held, 10 tokens into the reply | 0, 3,409 in **31.61 s** | 3,362, 47 in **0.97 s** |
| 4: the same request again | at 3,408 of 3,410, its last token | 0, 3,409 in **31.58 s** | 3,362, 47 in **0.53 s** |

The server needed no new code: it already asked `rewind` where to read on from, and "kept"
in its line of record is where the engine went back to. Request 4 shows the one place a
checkpoint sits a little wrong: the server runs a prompt's last token again for its
logits, so the checkpoint at the prompt's end is one token too late for a retry, and the
engine goes back to the one before (here the reply before, 47 tokens; in a session at most
a piece of the prompt, 1,024). The same holds for a prompt that differs in the last few
tokens of the prompt before (one of the five above: 293 tokens read where 60 would do). A
checkpoint a few tokens before the prompt's end would serve both; the server would have
to cut the prompt there itself, which was left alone.

On gpt-oss the server keeps the common start of any prompt as before (its windows are
kept every 1,024 positions): "849 prompt tokens, 803 kept" in a run of the same day.

**Not run:** a session of Claude Code itself at 27,000 tokens (the numbers for it above
are replayed counts); a user interrupting a reply and typing on (the server sees the
client gone; what the client then sends decides where the prompt differs, and the
checkpoint where the reply began is there for it); going back after a step or batch that
failed half way; a context of 49,152. **What it does not cure:** a prompt that differs in
its first tokens (the system prompt changed: one of the five), and a second conversation
between two requests of the first, which overwrites the positions the first one filed.
The control was not run (it was paused).

#### The going-back gate's rare failure

2026-12-08, on main `95a7877` (after the fifth round). The gate printed "the same bits at 0 of
9 rows" once in 23 runs of `da90ee6`, the first run of a job after a run of Qwen4-35B-A3B's
4-bit-experts file. `engine back ... --trials N` now repeats the whole check N times in one
load, each trial held against the first, and says for a trial that parts which read parted,
at which position and layer, whether the GPU's hand-over (h′ and picks) or the CPU's sum
differed first, and whether the GPU's copy of the layer before's sum after its join was the sum
the CPU wrote; the gate's own output now also prints the hashes of the first prompt's reply and
of the read from zero beside the one after going back. The gate's command with `--trials N`:

| circumstance | processes | trials | as the first |
|---|---|---|---|
| alone, 5 of them a copy of the executable never run before (a load of 21 to 23 s for 16), 4 the first run after the 4-bit-experts file | 10 | 64 | 64 |
| 12 busy loops on the 16 threads of the CPU, the build as main has it | 7 | 113 | 107 |
| the same, `KEYHOLE_ONE_PASS=0` / `KEYHOLE_JOIN=0` / `KEYHOLE_WARM=0` / `KEYHOLE_FETCH=0` | 1 each | 18 / 18 / 17 / 18 | all / all / all / 17 |
| the same, the build before the fifth round (`13057a4`) / at `--vram-gb 5` | 1 each | 17 / 14 | all / all |

Every load had 3,255 experts in VRAM (1,808 at `--vram-gb 5`), none "NOT pinned". In the 7 trials
that parted, the first difference was always the GPU's hand-over at some layer of some position
(layers 17, 21, 23, 32, 35, 37, in runs of four and in written steps, recurrent and attention
layers alike), with every CPU sum before it the same: the GPU's part of a layer started from
something else. In the one such trial run with the GPU's copy recorded, the GPU had position 57's
sum of layer 34 after the join other than the CPU wrote it, there and nowhere else in the
trial, and the next layer parted. Two of the seven parted in the first read, one of them before
the checkpoint that the read after going back continues: the failure of record. The switches'
zeros are not significant at that rate (a run of 18 has none one time in three).

The hand-off is older than the fifth round (`62683fa`, in `13057a4` too): the CPU part's thread
writes a layer's sum straight into the next layer's input in VRAM, over the card's BAR, as
posted writes; then a store fence; then it sets the event, which the driver keeps elsewhere. The
GPU's join waits for the event alone, and nothing else in the engine writes that memory or reads
it before the event. The fence orders the two as the processor sees them; that it does not order
their arrival at the card, so that the GPU can find the event set while some of the sum is still
on its way, is the reading of the counts here, not a separate proof. `kbench barrace`, the
same hand-off alone (rows written over the BAR, the event set, a kernel behind the GPU's wait
reading them), read 0 of 400,000 rounds otherwise than written, of four rows and of one, with the
CPU idle and with 12 busy loops, and 0 of 150,000 with a kernel reading 1 to 64 MiB of VRAM before
each wait: alone, with the CPU's other threads at rest, the writes always arrived first. **The
fix**: the CPU part reads the last word of the sum back over the BAR before it sets the event
(`gpu::landed`; `KEYHOLE_JOIN_READ=0` turns it off). The link delivers a read after the posted
writes sent before it, so once the word is back the sum is in VRAM. What the GPU held in place of
the sum was not seen: the run that recorded it parted only before that record said what it was.

| the fix, 12 busy loops | processes | trials | as the first | the GPU's copy of a sum otherwise than written |
|---|---|---|---|---|
| on (the default now) | 4 | 68 | 68 | none |
| off, as before (the rows above) | 7 | 113 | 107 | 1 of the 2 runs that recorded it |

At 5.3% 68 trials have none one time in 40. Its cost, Qwen4-35B-A3B's 4-bit-experts file with the
head as the app runs it (600 tokens following a kept chat text, `--ctx 262144`, one job, off and on
in turn): written 151.04 and 150.71 tok/s off, 152.71 and 150.55 on, no difference beyond the
runs' spread. In `kbench barrace` the read added 0.3 us to a round of four rows and 1.4 us to one
of a row.

```
$E back $MFLASH $F/qwen-warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --trials 17   # 175 s under 12 busy loops
engine/target/release/kbench.exe barrace 100000 256 4 [read] [busy=MIB]
```

Not run: the gate's three variants and the unit tests on the final code; the CPU part of a
checking run in halves and the drafting head's hand-offs, which write into RAM and the join
copies, and are not changed.

## Conversations parked in RAM (`KEYHOLE_PARK=N`, off in the engine alone)

**Since 2026-12-16 the launchers and the app set `KEYHOLE_PARK=2`** for the exact modes where the engine can park
(their old keys not in RAM, nothing shed): `chat.sh` and `app/engine/modes.mjs` (`parkVars`). Why: a served session of
VS Code's Copilot through its gateway sent a request of another conversation between almost every two of its own, and
the engine read 775,844 of 1,053,112 prompt tokens again ([docs/other-tools.md](../docs/other-tools.md)). Measured
then on that release's build with the launchers' settings for UD-IQ4_XS at 131,072 (`KEYHOLE_PARK_PROBE`): 1,354
positions (0.195 GB) parked in 0.041 s and taken back in 0.037 s, and the 199 tokens written after were the kept run's,
KL 0. Two conversations interleaved as that session's (`lab/interleave.py`: one growing from 18,419 to 22,500 prompt
tokens, a short one of 6,501 between every two of its requests, six each, 40 tokens written at temperature 0), served
as `chat.sh` serves UD-IQ4_XS at a context of 65,536 on the reference PC, each run a rig job:

```
KEYHOLE_RIG_HELD=1 KEYHOLE_COMMAND=serve KEYHOLE_CTX=65536 [KEYHOLE_PARK=0] bash chat.sh qwen4-35b-iq4xs --port PORT &
python -I lab/interleave.py PORT OUT.json
```

| | `KEYHOLE_PARK=2` (the launchers' now) | `KEYHOLE_PARK=0` |
|---|---|---|
| the twelve requests, at the client | 30.92 s | 118.35 s |
| the long conversation's requests after its first | 1.27 to 1.35 s each, 18,459 to 21,000 tokens kept | 13.7 to 14.4 s each, 13 kept |
| the short one's after its first | 1.17 to 1.18 s each, 6,157 kept | 4.85 to 4.91 s each, 13 kept |
| a park, or a park and a take back | 0.22 to 0.55 s (1.39 GB for 18,459 tokens) | |

A Claude Code task of six requests (`code.sh qwen4-35b-iq4xs -p ...`, `--bare`) sent no request of another
conversation: nothing was parked, and the log says parking is on.

**Past a context of 131,072, with the old keys in RAM (`KEYHOLE_KVRAM`), since 2026-12-16.** Until a context passes
the positions the VRAM cache holds (81,920 at its 20,480 slots), every position's keys and values are at their own
rows of the shared buffers, as without the switch: such a context is parked and taken back as any. One past them holds
its blocks in the cache's slots, which are the shared buffers' rows up to the cache's, and in the pools in RAM: it
parks those rows, every buffer of the cache's that says where each block is and which slot goes next (its table, the
slots' owners and ages, its state, its list, its stack of free pool slots and its queue), and of each pool the slots
below the highest any of its blocks is in (`engine/src/qwen4/park.rs`, `pool_used`; `kvram.rs`, `KvRam::parts`).
Taken back, the same bytes go to the same places and the cache is in use again. The same machine and settings at a
context of 262,144 (16-bit keys, the cache):

| | `KEYHOLE_PARK=2` | `KEYHOLE_PARK=0` |
|---|---|---|
| the twelve requests, at the client | 28.97 s | 114.49 s |
| the long conversation's requests after its first | 1.20 to 1.21 s each | 12.9 to 14.2 s each |

- **The same bits.** `KEYHOLE_PARK_PROBE` at 262,144 with the launchers' settings: 1,354 positions (0.165 GB) parked
  in 0.038 s and taken back in 0.034 s, and the 199 tokens written after are the kept run's, KL 0. In the parked run
  the long conversation, parked and taken back five times, wrote what it writes alone (`lab/interleave.py PORT OUT A`:
  the six replies the same, the same tokens kept). The short one wrote what it writes alone at one reply of six: its
  first read went on from the long one's first 13 tokens and so read its prompt in other pieces, which rounds
  otherwise (without parking, two of six).
- **Past the cache.** With a cache of 4,096 slots (`KEYHOLE_KVRAM_SLOTS=4096`, 16,384 positions) the long
  conversation passed it at its first request. Before the cache's parts were parked it was not parked at any switch
  and was read again each time, 14.2 to 17.1 s a request, 101.41 s in all; with them it was parked and taken back
  five times (0.98 to 1.1 GB, 0.30 to 0.47 s a switch), 1.33 to 1.58 s a request, 31.03 s in all.
- **Past the cache, the same bits.** `KEYHOLE_PARK_PROBE` with a cache of 1,024 slots (4,096 positions) after a
  prompt of 4,354 tokens (the code reply's prompt and text, `KEYHOLE_TIMES=1` says the cache came into use at 4,096):
  parked (0.242 GB) in 0.097 s, taken back in 0.056 s, the 199 tokens after the kept run's, KL 0. Both conversations
  past a cache of 1,024 slots, so that the short one's runs move the long one's blocks out of the slots and through
  the pools between its turns: with the experts kept still (`--still`), the long one parked and taken back five times
  wrote what it writes alone, six replies of six; without `--still`, three of six, the same as the experts the short
  one's writing moves into VRAM part any two runs (the long one alone, twice: six of six).
- **A leak mended.** A park and a take back each made a staging buffer of 64 MB in memory the GPU sees and never
  freed it (`Gpu::host`'s memory is never freed): 128 MB of RAM at every switch, kept until the engine ended. The
  two are now made once, at the first switch (`Qwen4::stage`).

**Two side requests in a row, since 2026-12-17.** Copilot also sends side requests two in a row, each a conversation of
its own that starts as the others do. The second goes on from what the two share, so the first is parked without its
checkpoints there: they stay with the context. The next side request shares as many tokens with the one as with the
other, and the server took back the first, which had nothing to go on from at that place: in a served session (issue #13)
6,299 and 6,665 tokens were read whole, in 3.2 and 3.5 s, where the side requests beside them kept 4,109. The server now
takes back the conversation the prompt goes on from the furthest (`Parked::goes_on_from`: its end, or its latest
checkpoint at or before the place where the two part), not the one that shares the most tokens with it. Conversations of
that kind (`lab/interleave.py`, `twos`: the long one, and two side requests of some 6,100 tokens after each of its six)
on the reference PC, UD-IQ4_XS, one run a build:

```
KEYHOLE_SAMPLING=request node app/cli.mjs serve qwen4-35b-iq4xs --port PORT --ctx 65536 --ram-gb 16
python -I lab/interleave.py PORT OUT.json twos
```

| | Before | Since |
|---|---|---|
| the eighteen requests, at the client | 63.97 s | 46.85 s |
| the first side request of the second two and after | 5.07 to 5.53 s each, 0 kept | 2.15 to 2.30 s each, 4,109 kept |
| the second of them | 1.80 to 2.12 s each, 4,109 kept | 1.69 to 2.05 s each, 4,109 kept |
| the long conversation's requests after its first | 1.37 to 1.62 s each | 1.19 to 1.36 s each |

The eighteen replies are the same in both, word for word.

**A checkpoint where prompts part, since 2026-12-17** (contributed by Kyszi, pull request #16). A read left its
checkpoints at its pieces' ends, some 2,048 tokens apart, at the system text's end and at a shed's edge. A program that
sends one long start with many endings, as a template's rules and then a case, had that start read again from the last
checkpoint before the two part, and whole where it is shorter than a piece. Now, where a prompt leaves a conversation the
server holds 512 tokens or more past the place its read begins, a piece ends there and its checkpoint stays
(`Stay::Branch`, `engine/src/server/generate.rs`): from the third such prompt on, the read begins there. And no piece of
its own is run for a system text under 256 tokens. Twelve requests that start with the same 1,445 tokens and end with
some 860 of their own (`lab/interleave.py`, `heads`, the commands above), on the reference PC (driver 32.0.32031.5009),
UD-IQ4_XS, two runs a build, in turn:

| | Before | Since |
|---|---|---|
| the twelve requests, at the client | 30.36 and 31.54 s | 23.57 and 22.81 s |
| read after the first, 11 requests | 22,358 tokens in 15.30 and 16.24 s | 9,500 in 8.46 and 7.87 s |
| written, 200 tokens a request | 179.0 and 178.0 tok/s | 177.8 and 179.8 tok/s |

- The twelve replies are the same in both, word for word.
- **Where the start ends soon after a checkpoint there is nothing to gain**, and no piece is cut: with starts of some
  4,480 and 2,440 tokens, 382 and 379 past one, the twelve took 25.68 and 23.36 s for 25.51 and 22.62 (one run each).
- Two side requests in a row (`twos`) are as they were: 44.97 s for 44.85, 46.71 and 46.91.
- On the contributor's PC, a Ryzen 9 5950X and an RX 9070 XT under Linux on 0.1.14, medians of 15 runs: the first
  token of a prompt whose start was seen before came after 581 ms for 1,493.

**Copied on the CPU pool's threads, off Windows alone.** The contribution also copies a parked conversation's bytes on
the pool's threads, with pages of 2 MB asked for on Linux: there a conversation was parked in 0.13 s for 0.41 on average.
On the reference PC under Windows the 17 switches of `twos` took 3.14 and 3.13 s for 4.66 and 4.71 in all, and the reads
right after them lost it again: 1,327 and 1,266 tok/s for 1,413 and 1,327, each pair at the same place of its sitting,
so that the eighteen requests took 44.85 and 46.53 s for 44.85 and 46.91. With one thread copying the reads ran at 1,402
again. Why the reads lose was not found. One thread copies on Windows, as before.

**With pictures too, since 2026-12-23.** A context that holds pictures was never parked, and the first picture after a park
turned parking off for good, since the rotary table's rows are then the pictures' own. A run reads that table only for the
block of four positions its end is in (`k::IDX_POOL`), so those few rows are written again when a context comes back
(`engine/src/qwen4/picture.rs`, `turn_ends`), and a parked conversation keeps where its pictures stand. Served at a context
of 65,536 with `--still` on the reference PC (UD-IQ4_XS, the app's switches), a chat with two pictures and another chat in
turn: the chat with the pictures was taken back twice, with 7,811 and 8,881 tokens, and its four replies are those of the
same chat alone. One park of the run was refused for RAM (some 2 GB were free beside the engine).

The record below is of 2026-12-13.

A served context holds one conversation. A client that interleaves two of them has each switch read the other's whole
prompt again from where they part: in a Claude Code session on Qwen4-35B-A3B on the RX 9070 XT (2026-12-10), the main
agent and its side requests differed at token 11, before the checkpoint at the system text's end, and 14 reads from
zero took 433 s of the session's 585 s of prompt reading. `limits.md` says so: "a second conversation between two
requests of the first overwrites the first's positions". This parks the context in RAM when a prompt would throw it
away, and takes it back when its conversation returns.

Measured on the RX 9070 XT (Adrenalin 32.0.31044.16), Ryzen 9 5900X, 32 GB DDR4, on main `f54d529` (0.1.11) with
this change; UD-IQ4_XS as the app's word starts it.

### What it does

`engine/src/qwen4/park.rs`: `park` copies a context into RAM: every attention layer's keys and values of positions
0..pos (from byte 0 of the shared buffers, `key_bytes` a position), the indexer's pooled keys of their blocks, the
drafting head's cache likewise, and what a checkpoint carries at pos (`carried`: the recurrent layers' state, the
n-gram history, the block's raw keys, the head's residual); and the checkpoints past the place the next prompt keeps,
so that a conversation taken back can still go back a little within itself. `unpark` makes the keys' room
(`make_room`) and writes the same bytes back to the same places; what written tokens used (`written`, which ranks a
piece's trades) stays the engine's across a switch.

The bytes go to the process's own pageable memory (a `Vec`, reserved with `try_reserve`: no RAM, no park), copied
through one 64 MB staging buffer the GPU sees, a chunk at a time. Memory the GPU sees (`Gpu::host`) does not do:
Windows takes it from its budget of RAM shared with the GPU, where the store and the scratch already are, and a
first build that parked 2.27 and 1.45 GB there had its next submission fail ("Queue::submit: Not enough memory left").

`engine/src/server/park.rs`, before each read: a parked conversation that holds 1,024 tokens of the prompt more than
the context does is taken back, the context parked in its place; a prompt that throws away 1,024 tokens of the
context or more parks it. The server parks only where all parked contexts stay within `KEYHOLE_PARK_GB` (8 unless
set) and 1.5 GB of physical RAM stays available (`GlobalMemoryStatusEx`), the oldest leaving first; else the log says
it did not park and why, and the context is overwritten as before. N parked at most (`KEYHOLE_PARK=N`); 0, the
default, is the server as before. A parked conversation's own turns render its requests as the context's do.

**Where it never parks**, said once at the server's start: `--shed` (its edge is the conversation the context holds),
`KEYHOLE_KVRAM` in use (old positions live in its own pools, which this does not copy), and the never-waiting mode. A
picture seen after a park turns parking off from then on and lets the parked contexts go (the rotary table's rows
follow the pictures' places for good); a context that holds pictures is not parked. Each is logged. (Since then the first
and the last are gone but for `--shed`: above.)

### Not checked

- Three side requests or more in a row, each with 1,024 tokens of its own or more: with `KEYHOLE_PARK=2` the third parks
  the second, and the long conversation, by then the one parked the longest, leaves and is read whole at its next
  request. The two sessions of Copilot's at hand have one or two in a row.
- A real Claude Code session with it (the session above is scripted), on either PC; more than two conversations, or
  `KEYHOLE_PARK=2`.
- A switch that takes a context back and parks the live one counts the RAM before the one taken back is let go, so both
  must fit at once: conservative, not measured how often that refuses.
- What paging would do to a parked context; the check keeps 1.5 GB free so that it does not happen.

## What a coding client asks of the engine

### The start of every conversation is read once (2026-11-27)

**Why.** Every conversation a client starts in one engine begins with the same system turn: its system
text and the tools it declares. The engine goes back to a checkpoint at or before the first place a
prompt differs from what its context holds, and of its eight checkpoints it keeps those near the
context's end close together and those early far apart; after a long conversation none is left inside
the start. So a new conversation (the chat window's "New conversation", Claude Code after its own summary
or `/clear`, the first shed of a conversation) read the start again from zero: S5's conversation after
`/clear`, 1,821 tokens in 16.9 s (above).

**What it does** (`engine/src/server.rs`: the module's text, `system_end`, `feed`; `engine/src/qwen4.rs`:
`pin`, `Stay`, `leaves`). Where the system turn of a Qwen prompt ends (the next turn's `<|im_start|>`,
which only the template writes), the server cuts the prompt as it reads it, and the engine keeps the
checkpoint there for as long as it runs and its prompts start so.

- **The log** says when one is kept: `msg_1: the system text and the tools end at token 1507, where a
  checkpoint stays for the conversations that start so`. A request read from there has the start among
  its kept tokens (`1507 kept`, and `cache_read_input_tokens` in the reply).
- **Another system text or other tools.** The prompt then differs from the context inside the start;
  the context goes back before it, the checkpoint goes with the positions it was of, and one is kept at
  the new start's end. Qwen's template writes the tools first and the system text after them, so a new
  system text with the same tools differs late in the start, and is read from the latest checkpoint
  before that place, if one is left there.
- **With the shed** (`--shed`, above) the server pins two checkpoints, the start's and the edge's, each
  of its own kind (`Stay::Start`, `Stay::Edge`): a new edge replaces the old edge, and the start stays.
  Both are among the eight, so six are left for the rest (seven without a shed). What that costs a long
  context, by the engine's rule (`the_start_and_the_edge_stay`, `qwen4.rs`: 30,000 positions read after a
  start at 1,400 and an edge at 2,000), as tokens read again that a prompt did not need, on average over
  the places where it may differ: in the last 4,096 positions the same as with the edge alone (512 in
  the last 2,048, 1,024 in the 2,048 before); 4,096 to 8,192 back 4,093 where the edge alone gives 1,280;
  8,192 to 16,384 back 7,168 for 4,862; farther back 4,293 for 6,656. A client's prompts differ near the
  end, at the edge or at the start, and rarely between; a ninth checkpoint would be 118 MB of RAM more
  for every engine, which the experts need.
- **A first conversation** is read as before but for the cut: one piece more where the start ends,
  measured below.
- **gpt-oss** needs nothing: its context goes back to a window kept every 1,024 positions, all of them
  (`Model::rewind`), so a new conversation reads fewer than 1,024 tokens of the start again (376 of a
  start of 1,400). It is unchanged, and nothing is pinned for it.

**Measured** with a scripted client (`lab/start.py`: its first lines say what it sends), Qwen3.8-Flash-Next
exact, `python -I lab/start.py E FN WARMQ --ctx 32768 --ram-gb 24` with this work's executable and with
main's before it, 3,408 experts in VRAM, one rig job each. Its system text and six tools
are 1,507 tokens as the template renders them at effort low. First a conversation whose prompt is 9,402
tokens (a pasted file), after which the engine's checkpoint at 1,024 had left; then a second
conversation's first request, 1,526 tokens, which differs from the context at token 1,510:

| request | before (main 771f410) | with the kept start |
|---|---|---|
| 1: the first conversation, 9,402 tokens from zero | 60.96 s | 64.40 s, the checkpoint kept at 1,507 |
| 2: the second conversation's first request | 0 kept, 1,526 read in 17.29 s | 1,507 kept, 19 read in 0.81 s |
| 3: another system text, no tools (61 tokens; differs at token 29) | from zero, 1.38 s | from zero, 2.20 s; the checkpoint now at 42 |
| 4: request 2 again, now from zero | 16.45 s | 17.76 s; the checkpoint at 1,507 again |

- **Seconds saved, against the arithmetic.** A new conversation saved 16.5 s (17.29 to 0.81) against
  the run before, and 17.0 s (17.76 to 0.81) against the read from zero in the same run. The arithmetic
  is the start's 1,507 tokens at the read's own rate, 1,507 x 17.29 / 1,526 = 17.1 s, less what the 19
  tokens left cost: a piece of 19 tokens takes 0.81 s where its share of the long read would be 0.22.
- **The same reply.** Request 4's reply (16 tokens, temperature 0) is request 2's, in both runs.

**Read from the kept place, the same as from zero.** With `KEYHOLE_TRACE` the engine writes a line for
every layer of every piece and step (`qwen4.rs`), and `lab/start.py` holds request 2's lines from the kept
place on against request 4's at the same positions: hashes of each layer's input, of its picks with their
weights and of its sums, and each position's experts where a step names them. With the word `short` the
first conversation is the start and its question alone (1,537 tokens), so the job is short:

```
KEYHOLE_TRACE=FILE python -I lab/start.py short E FN WARMQ --ctx 4096 --ram-gb 24 --vram-gb 6 --still --batch 256
   # 2170 experts in VRAM, all of them stay as the context fills; from the kept place on 816 of 816 lines
   # the same bits (the 48 layers of the piece of 19 positions read, and the 16 written positions, whose
   # 7,680 picks are the same); the control, tokens 0 to 1,506 read twice from zero: 288 of 288 lines;
   # all checks passed in 96 s
KEYHOLE_TRACE=FILE python -I lab/start.py short E FN WARMQ --ctx 32768 --ram-gb 24 --batch 8
   # experts move; from the kept place on 19 of 912 lines the same bits, the experts named at 1,680 rows
   # of a position and a layer (912 of the positions read, 768 written), 104 of them other ones;
   # the control, tokens 24 to 1,506 read twice (the second from request 3's checkpoint at 24, whose
   # tokens are the same): 56 of 8,928 lines, 527 of 71,184 rows
```

(The second's numbers are the script's comparison of that run's trace; the run was made before the control
was added to the script, with the same requests.)

- `--still`, pieces under 512 (none through the scratch) and a VRAM budget at which all of VRAM's
  experts stay as the context fills keep every expert where it was for both reads, and then they give
  the same bits: the checkpoint holds what a read from zero computes, as `engine back` shows for its own
  reads.
- Without `--still` exact mode moves experts between the two reads, and every layer's input differs in
  its last bits from layer 1 on. Read in runs of 8, 104 of the 1,680 rows of a position and a layer
  differ by one pick, each a swap of the tenth expert with one of near the same weight (0.0277 and
  0.0275, 0.0519 and 0.0519), all in layers 32 to 47. Two reads that pass no kept place part too:
  requests 1 and 4 read the same tokens at positions 24 to 1,506 in that run, and 527 of their 71,184
  rows differ. This is what experts in other places do to any two reads, not the checkpoint.

**The first shed** (`lab/shed.py` on the model, as in "Stale parts of a history leave the prompt", whose
table has it read from zero). Its system text and two tools end at token 416, four steps' history then
leaves the context at token 449, and the first shed is read from the kept place:

| | the prompt | kept | read |
|---|---|---|---|
| the first shed, before (the table above) | 4,352 tokens to 2,570 | 0 | 2,570 in 24.7 s |
| with the kept start | 4,352 tokens to 2,570 | 416 | 2,154 in 19.35 s |
| the second shed, from the edge's checkpoint | 5,280 tokens to 3,426 | 1,249 | 2,177 in 18.49 s (2,177 in 18.0 s before) |

The arithmetic: 416 tokens at that read's own rate (2,154 in 19.35 s) are 3.7 s; against the run of the
table, from another hour, 5.4 s. The second shed is read from the edge as before: the two kept places
stand side by side.

**What the cut costs a first read.** A read from zero is cut where the start ends: 1,526 tokens go in
pieces of 1,024, 483 and 19 where they went in 1,024 and 502. Both builds in one rig job, each reading
the start from zero twice (`lab/start.py zero`: requests 2, 3 and 4 alone):

```
python -I lab/start.py zero E FN WARMQ --ctx 32768 --ram-gb 24             # with the cut: 17.96 and 16.67 s
python -I lab/start.py zero BEFORE FN WARMQ --ctx 32768 --ram-gb 24        # main 771f410: 17.88 and 16.43 s
```

The cut costs 0.1 to 0.2 s, less than the 1.3 s between a server's first read and its second, and it is
paid once for each start; it is won back at the next conversation. (Request 1 of the table above, 64.40 s
for 60.96, was measured in two jobs ten minutes apart; the pair here is the measure.)

**Checked**, on this work with main 1b7674e merged in, in rig jobs: the build with the tests, `back` with
both `servecheck`s, each script by itself (`E`, `FN`, `M20`, `C`, `WARMQ` as
`results/README.md` names them; the run of `lab/start.py` without a word is the one of the table, whose
requests 1 to 4 the script sends as it did):

```
cargo build ... && cargo test --release --offline --manifest-path engine/Cargo.toml     # 107 passed, no warning
E back FN C/qwen-engine/warm-wiki-300.bin C/qwen-ref/code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40
                                    # 3255 experts in VRAM; the same bits at 9 of 9 rows; 2ccb92608d152a86
E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin     # 27 of 27
E servecheck M20 engine/fixtures/serve-requests.json engine/fixtures/serve-requests.bin  # 19 of 19
python -I lab/shed.py E FN WARMQ --ctx 32768 --ram-gb 24 --no-wait 0       # all checks passed in 136 s
python -I lab/start.py E FN WARMQ --ctx 32768 --ram-gb 24                  # all checks passed in 120 s
KEYHOLE_TRACE=FILE python -I lab/start.py short E FN WARMQ --ctx 4096 --ram-gb 24 --vram-gb 6 --still --batch 256
```

The unit tests: where the start ends in a rendered prompt (`where_the_start_ends`, `messages.rs`: the
same token for two conversations with the same system text and tools, another with no tools, none without
a system turn), and the checkpoints that stay by the engine's rule with the start, the edge or both
(`the_start_and_the_edge_stay`, `a_pinned_checkpoint_stays`). Without a system turn (no system text, no
tools, effort medium) nothing is kept and nothing is cut, and a prompt renders to the tokens it always
did: `servecheck` renders, and its 27 requests are as before.

**Not tested.** Claude Code and the chat window themselves through it: a scripted client only, whose
system text and tools are like theirs in size. A real session's length: the cost to a long context is the
rule's arithmetic, not a run. Never waiting beyond `lab/shed.py`. A conversation with pictures that starts
so. A start that changes in every request (a client that writes the time into its system text) would be
kept anew each time, and its checkpoint would hold a slot for nothing; neither client does. gpt-oss is
unchanged and was run through its `servecheck` only. No control was run.

## Chats kept on the drive (`KEYHOLE_SAVED=DIR`, off unless set)

What the engine has read of a conversation (each position's keys and values, the recurrent layers' state) lives in the
GPU's memory and is gone once the engine ends or other conversations take its place. The chat is then read again: 62 s
for the 125,000 tokens below on the reference PC. With `KEYHOLE_SAVED` the engine writes it to the drive, and takes it
back when the chat goes on. The app has it as a setting, **Keep long chats ready**, off by default
([docs/app.md](../docs/app.md), "Long chats kept ready").

Measured on 2026-12-23 on the reference PC (`results/rig.json`), with the files on its Fanxiang S790 2TB drive (PCIe 4,
NTFS), UD-IQ4_XS in exact mode with its drafting head and the app's switches.

### What it does

- **Which chats.** A request names its chat with `keyhole_chat`, up to 64 letters, digits and hyphens, as the app's own
  requests do. A conversation without a name (another program's) is never written. A chat that would be read again in some
  3 s (2,048 to 8,192 tokens, by the speed of the last long read) is not written either. One entry more holds what every
  chat begins with, the tools and the system text, where no other entry has it.
- **When.** After two minutes without a request, before the context is given to another chat, and as the engine ends (20 s
  at most). Only what the drive lacks is written: the positions since the last save, and the states it has not. A save
  gives way to a request that comes meanwhile, and goes on at the next.
- **Taken back** where a prompt goes on from the entry 1,024 tokens further than from what the engine still holds, up to
  the last state at or before the place where the two part. So a chat whose last message was changed is taken back too,
  up to that message. An entry also says which model files and which layout it is of, by the files' lengths and a hash of
  4 KB at 64 places of each: another file's entry is never taken.
- **Room.** `KEYHOLE_SAVED_GB` (20) at most, and 10 GB of the drive stay free; the entries used longest ago leave first.
  An entry's index is written last and taken away first, so files cut short by a power failure are cleared at the next
  start.
- **While it runs.** `POST /keyhole/saved {"gb": N}` sets the room, or with 0 stops keeping, with the context as it is;
  `POST /keyhole/forget {"chat": ID}` drops one. Both answer this PC's own programs alone.

`engine/src/qwen4/saved.rs`, and `engine/src/nemo/saved.rs` for NemoChonk-Nano, has a context as bytes of files and back, `engine/src/server/saved.rs` the entries.

### Size

| Model, context | keys and values | 100,000 tokens |
|---|---|---:|
| Qwen4-35B-A3B, past 131,072 | 16 bits | 2.7 GB |
| Qwen4-35B-A3B, up to 131,072 | 32 bits | 5.0 GB |
| Qwen3.8-Flash-Next, 32,768 | 32 bits | 6.1 GB |
| NemoChonk-Nano, with its drafting head | 32 bits | 2.5 GB |
| NemoChonk-Nano without it | 32 bits | 2.2 GB |

These are the engine's own figures at its start (its log's line "chats are kept on the drive"), five states of 66 MB
(Qwen4-35B-A3B; NemoChonk-Nano's are 32 MB) among them.

### Time

**At the app's settings** (a context of 262,144, 14 GB of RAM for experts, the VRAM the driver gives, experts moving), a chat
of 125,193 tokens, the documents of this repository: read in 62.0 s; the engine stopped and started; taken back in 0.91 s,
the next message answered 2.12 s after it was sent; once more, 1.00 and 1.86 s.

The same chat, a little later (125,489 tokens), with 5 GB of VRAM for experts and none moving (`--still --vram-gb 5`), so
that two runs of the same text can be compared; the engine is stopped and started between the chat's messages:

| | One engine | Stopped and started before each message |
|---|---:|---:|
| the first message, 125,489 tokens read | 74.9 s | 75.5 s |
| the second (125,571 tokens), at the client | 0.69 s | 2.09 s, of which 1.00 s for 3.15 GB from the drive |
| the third (125,656 tokens) | 0.58 s | 1.91 s, of which 0.99 s |
| the engine's end, the chat written | 1.1 s | 9.8 s the first time (3.15 GB in 8.60 s), then 1.6 and 1.5 s (0.16 GB in 0.6 s) |

The three replies are the same in both, word for word. A chat of 24,382 tokens at the same settings: 0.72 GB written in
0.25 s, taken back in 0.20 s.

**Pictures are not encoded again.** A request carries all of a chat's pictures, and the server encoded each one that was
new to it, 0.43 s for one of 988 tokens, before it looked at what it held: after a start, all of them. Now only a picture
that the read comes to is encoded (`Server::rows_from`, `engine/src/server/pictures.rs`). A chat with eight pictures (7,904
of its 10,833 tokens, a context of 65,536) was answered 4.69 and 4.58 s after a start before, 3.8 s of them the pictures',
and 1.23 and 0.78 s since; its six replies are one engine's, also where the last message was changed for one with a ninth
picture, and where the chat's file was deleted under the running engine, which then read the chat and encoded all nine.

**The first save of a long chat is as fast as the drive.** This drive writes slowly after a pause: the same 3.2 GB in the
same pieces, from memory with no engine, took 6.97 s (0.3 to 0.7 GB/s), and 1.81 s right after (5.1 to 5.8 GB/s past its
first 0.8 GB).

**Two things that made it slow, mended.** Written through the system's file cache, the chat of 24,000 tokens took 3.48 s
(1.27 GB, a context of 65,536): on this drive the cache gave 0.6 to 2.3 GB/s where unbuffered writes of 4 MB by several
threads gave 5.1 to 5.6. And past the 81,920 positions whose keys the GPU's cache holds (`KEYHOLE_KVRAM`), each block of four
positions was copied by a command of its own from wherever it lay: 13,000 tokens took 1.23 s, and 0.23 s now that one kernel
gathers a chunk's blocks (`k::save`, `qwen4_kernels/kvram.rs`).

### The same bits

- **Inside one run** (`engine run` with `KEYHOLE_SAVED_PROBE=1` and `KEYHOLE_PARK_PROBE=FILE`: the context after the prompt
  written out, another conversation read in its place, then the first taken back; `--still --vram-gb 9`, the 200 tokens
  after forced to the same text). The logits of all 200, 198,678,012 bytes, are those of a run that kept its context: after
  1,354 positions, and after 5,300 with a cache of 1,024 blocks (`KEYHOLE_KVRAM_SLOTS=1024`), so past it.
- **Served, with the engine stopped and started before every message** (24,375 tokens, a context of 65,536): four replies of
  four the same as one engine's.
- **Every way back** (chats of 12,600 to 13,700 tokens with four tools, at a context of 65,536, and at 262,144 with a cache of
  2,048 blocks, so past it): after another chat took the context, with a picture in the chat, after the last message was
  changed, after a start, and five replies of five were those of the same chat alone, in both. A new chat went on from
  another's tools and system text (905 of its 938 tokens). A deleted chat's files were gone at once and did not come back.
- **After a compaction** (a chat of 24,843 tokens whose older part a summary replaces, 8,780 tokens then, as the app makes
  room; a context of 131,072): the copy on the drive went from 1.39 GB to 0.63 at the next save, the chat was taken back after
  another one and after a start in 0.16 and 0.17 s, and five replies of five were those of one engine that kept nothing. In the
  app a chat of 122,641 tokens was made one of 10,795 in 21.0 s with the setting on, went on, and was kept as it then was.
- **Switched on in the middle of a chat** (35,718 tokens): the save began two minutes later, a message came while it was
  under way and was answered in 0.20 s, as without a save, the rest was written as the engine ended, and the next engine
  went on from it: four replies of four the same.
- **Qwen3.8-Flash-Next**, exact with its drafting head (3,478 tokens): both replies the same, 0.46 GB taken back in 0.20 s,
  the message answered after 1.71 s where the read took 15.8.

### NemoChonk-Nano, parked and kept (2026-12-25)

Its texts are copied by code of their own (`engine/src/nemo/park.rs`, `saved.rs`), under the same server. A position is 20,480
bytes, in 32 bits whatever the context (23,040 with the drafting head's own block, which these runs were without), and a place the text can go back to 31.7 MB. A parked conversation has every such place
it had, those inside its last run too; a kept one has its checkpoints that stay and its end.

`engine serve` on UD-Q4_K_XL at a context of 32,768 with 21 GB of RAM for experts, `KEYHOLE_PARK=2` and `KEYHOLE_SAVED`, the machine
to itself: two chats, on `docs/architecture.md` and `docs/negative-results.md` cut to 39,000 characters each, in turn, at temperature 0, 120 tokens a reply
at most; then the engine stopped and started, and both opened again.

| | tokens read | the switch | first token after |
|---|---:|---:|---:|
| A's first message, 11,003 tokens | 11,003 | | 30.0 s |
| B's first, 12,709 tokens | 12,696 | 0.08 s, A parked (0.42 GB) | 33.0 s, 0.88 of them A's first save |
| A's second, 11,136 tokens | 13 | 0.12 s | 0.48 s |
| B's second, 12,840 tokens | 11 | 0.14 s | 0.37 s |
| the engine's end | | | 1.25 s |
| A's third after the start, 11,267 tokens | 11 | 0.11 s, 0.33 GB from the drive | 0.45 s |
| B's third, 12,969 tokens | 9 | 0.12 s, 0.37 GB from the drive | 0.48 s |
| A's fourth, after a short chat C, 11,380 tokens | 9 | 0.03 s | 0.16 s |

The same chats one behind the other in an engine that parks and keeps nothing, so that none ever leaves: the first tokens of the
first messages after 29.1 and 32.6 s, of the later ones after 0.11 to 0.27 s, and the seven replies are the same, word for word. With neither, a
chat that comes back is read again from the first token the two do not share: the 30 and 32 s of its first message, and more as it
grows. The gates print what they printed, and so does `trace` over 4,096 positions of each of its two texts.

The unit tests hold the bits (`cargo test --release --offline --manifest-path engine/Cargo.toml --lib -- nemo::tests::kept server::tests::nemo`): on small
made-up models, on the CPU's twins and on the GPU, a text of 1 to 2,060 positions with steps back and runs of every kind in it is parked, or
written as files and written again as it grows and goes back, another text is run, and it is taken back. Its rows and
states are then the same bytes, and from its end and from every place it can go back to, the logits behind the next seven tokens are
those of a text that never left. Files are also read back by a load with another context and other experts in VRAM, and a read that
fails in the middle leaves an empty text.

**A chat of 63,767 tokens** (2026-12-26, the same engine at a context of 65,536, 21 GB of RAM for experts, on the PC of 32 GB with nothing
else open: 25.9 GB free before the start, 3.9 GB once loaded). Its first 44,194 tokens were read in 111 s, kept as the engine
stopped, and taken back by the next start in 0.33 s (1.02 GB). Grown to 63,767, it was parked in 0.30 to 0.42 s, in 1.69 GB: 1.31 of
rows, the rest the places it can go back to. It came back from behind a chat of 4,167 tokens in 0.15 to 0.16 s, three times, and the same question asked
again, or an earlier one after another had been asked in its place, had the same reply. The least free RAM was 2.1 GB, and the page file's use did not grow (`typeperf`, once a second: 3.3 to 3.4% throughout). So one chat of this length parks there, and two
do not: with 2.3 GB free beside the first, the second's 1.69 would leave less than the 1.5 GB that a park leaves free, and the log then says that it is
not parked. Taken in turn, two such chats need **Keep long chats ready**, or are read again.

Not checked: two chats of that length in turn; a PC with less RAM free; Linux.

### Not checked

Linux beyond the build and the unit tests; a drive that is not an SSD; a chat of a full context of 262,144 (some 6.6 GB);
the drive running full in the middle of a save (the room is looked at before, and a write that fails drops the entry and
says so in the log).

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### 16-bit keys and values at 120,000 positions: 95.2% the same most likely token, KL 8.3e-3 (2026-12-05)

The app's Qwen4-35B-A3B modes take a context of 262,144 only with `KEYHOLE_KV16=1`: 32-bit keys and
values there would take 10.7 GB of VRAM. How far 16 bits move the output, at a context both take:
the 4-bit-experts file, a prompt of the first 120,000 tokens of this repository's text (its docs and
the engine's source, put into tokens with `$E tokens MQ4E @FILE OUT`), a context of 131,072, 250
tokens written, the most likely token, no head:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_TABLE=1 \
  $E run MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin p120k.bin --tokens 250 --ctx 131072 --ram-gb 16 --batch 1024 --save kv32.save
KEYHOLE_KV16=1 (the same) --follow kv32.save
```

| keys and values | loaded | VRAM used | the prompt | written | against 32 bits |
|---|---|---|---|---|---|
| 32 bits | 10.1 s, 6,100 experts in VRAM | 14.31 of 15.51 GB | 708.7 tok/s | 80.06 tok/s | |
| 16 bits | 10.5 s, 6,250 experts in VRAM | 14.54 of 15.74 GB | 714.1 tok/s | 89.47 tok/s | the same most likely token at 237 of 249 (95.2%), KL 8.31e-3 |

The KL is about half what the 4-bit experts cost against the 8-bit file on this page (1.68e-2 and
3.86e-2), and above Flash-Next's 16-bit keys at short contexts (5.2e-3 on code, 3.7e-3 on prose:
`results/quality.md`). Written, 16 bits are 12% faster at this length, and not by the attention's
reads: the GPU's layers up to their picks took 5.88 ms a token with 32-bit keys and 6.13 with 16-bit
(`KEYHOLE_TIMES`). The difference is the experts. A load gives the keys of a full context the VRAM of
experts that leave as the context fills: 3,000 of the 32-bit load's 6,100, 1,500 of the 16-bit load's
6,250. At 120,000 positions VRAM served 87.9% of the written picks with 32-bit keys and 95.1% with
16-bit, the CPU's experts took 2.7 and 1.0 ms a token, and the GPU waited for them 2.08 and 0.69 ms.
One run each. Not checked: positions past 131,072, where 32 bits do not fit; prose or a conversation
in the chat format as the prompt.

The same runs' timings give the GPU's longest work at this length: a layer of a piece of 1,024
positions took at most 75.8 ms from its start to the next layer's (a pair of pieces 3.09 s for all 40
layers), and each layer's work is submitted on its own, as the CPU reads each layer's picks before
the next. Windows resets a GPU engine whose work runs past 2 s (TDR): the engine's reading of a long
prompt stays far under it, which makes the engine's own work an unlikely cause of the resets seen on
this PC on 2026-12-04, some of which came with no engine running.

### A longer context deep in a conversation, and what more experts in VRAM give there (2026-12-17)

The reply that copies its context ("What a session's calls cost deep in a context", above: the same `deep.bin` and
`copy8.save`, 85,354 positions, 2,000 tokens written), as the app starts each file today, one run a rig job, one
sitting:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 \
  $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin deep.bin --tokens 0 --ctx 524288 --ram-gb 21 --batch 1024 --head $HEAD4Q --draft 8 --follow copy8.save
# the other rows: KEYHOLE_SPARE_GB=0.24, --ctx 262144; UD-Q5_K_M: its file, --ctx 262144 --ram-gb 20
```

| file, context, VRAM left free | experts in VRAM past 81,920 positions | RAM's share of the picks | written, tok/s | the GPU waiting for the CPU's sums, ms a token | a pass of 8, ms |
|---|---|---|---|---|---|
| UD-IQ4_XS, 524,288, 0.6 GB (three runs) | 4,231, 4,218, 4,214 | 12.8, 12.9, 13.0% | 240.26, 248.21, 248.51 | 0.62, 0.55, 0.55 | 30.6, 29.7, 29.6 |
| UD-IQ4_XS, 524,288, 0.24 GB | 4,452 | 11.6% | 253.85 | 0.48 | 29.2 |
| UD-IQ4_XS, 262,144, 0.6 GB | 4,962 | 9.1% | 277.50 | 0.24 | 26.6 |
| UD-IQ4_XS, 262,144, 0.24 GB | 5,167 | 8.3% | 277.44 | 0.28 | 26.5 |
| UD-Q5_K_M, 262,144, 0.6 GB | 3,545 | 17.4% | 195.62 | 1.24 | 37.8 |
| UD-Q5_K_M, 262,144, 0.24 GB | 3,709 | 16.2% | 199.41 | 1.13 | 36.8 |

- **A context of 524,288 writes 12% slower than one of 262,144 at the same depth**, 248 tok/s for 277.5 on UD-IQ4_XS
  85,354 positions deep. The drafting head's keys and values, the indexer's pooled keys and the rotary table are made
  for the whole context at the load, 0.97 GB more at 524,288, and VRAM then holds 731 experts fewer once the
  context has passed 81,920 positions. Who never fills 262,144 tokens writes faster with that context.
- **Past some 5,000 experts in VRAM this reply gains nothing more** on UD-IQ4_XS (277.44 with 205 more than
  4,962); from 4,231 to 4,452 it gained 2.2% over the two later base runs.
- **UD-Q5_K_M at 262,144**: 164 experts more, 1.9%.
- **At a context of 32,768 there is nothing to gain**: UD-IQ4_XS has 6,424 experts in VRAM, RAM serves 3.5% of the
  code reply's picks and the GPU waits 0.11 ms a token for the CPU (the code reply written again as kept,
  `--ram-gb 16`); with 216 more, 3.2% and 0.13.
- The sitting's first run wrote 240.26 where the next two of the same command wrote 248.21 and 248.51: one run of
  this reply decides nothing under 3%.

**What it says about idle VRAM.** While a reply is written the drafting head's keys and values past the context's end
hold nothing (899 MB at 85,354 positions of 524,288, the room of 527 experts of UD-IQ4_XS), and nor do the batch's
rows past a written run's eight positions (some 395 more). `KEYHOLE_HEAD_ROOM` gives the first to whole layers and
gains nothing ("The drafting head's keys and values as homes of experts", above); spread over every layer, as the
shorter context spreads the same room, this table says 12% at 524,288 and little at 262,144 on UD-IQ4_XS. That needs
a layer's experts in a second home, read by one more binding in the two expert kernels of a written run: built and
measured in the next section, and not kept.

## The GPU's part of a written token, kernel by kernel

### The fourth pass: the context's positions take VRAM only as the context fills

A study of 2026-11-26. VRAM is shared
between the experts and what a context's positions need, and that room was taken for the
whole context at load, while a session fills its context slowly. Outputs are in
`results/cache/qwen-grow/` (not shipped) (a* the layout, b* the steps' gates, c* the
crossing against main's build, d* the gain, e* the restart, f* the last gate; `run.sh` and
`restart.sh` hold every engine run's command). Every number is one run. "Main's build" is
`$MAIN/engine/target/release/keyhole-engine.exe` as it stood at 17:32.

**In short:**
- **The experts live in the keys' and values' buffers, in the part the context has not
  reached.** Of the 52 KB a position, 49 KB are the keys and values of the twelve attention
  layers, 24 buffers; an expert is exactly 1,350 positions of one of them. Each buffer now
  also holds the VRAM experts of two MoE layers. The load fills every slot the budget allows;
  every 1,350 positions the keys reach one more slot and each buffer gives up an expert.
- **Experts in VRAM at load: 3,537 for 2,397 at `--ctx 65536`, 3,470 for 1,165 at `131072`.**
  The code reply is written at 44.1 tok/s for 41.3 and at 44.4 for 36.6: a large context
  costs what it holds, not what it could hold.
- **A step takes 1 ms** (0.9 to 1.3 with the GPU's part waited for; 24 experts leave VRAM and
  24 move to other slots), once in 1,350 positions. Nothing is allocated or freed after the
  load, no kernel and no bind group changes.
- **The same bits**: the gates as they were, and a run that crosses two steps against main's
  build, 931 lines of hashes alike. When experts leave, the hash follows the hot set as it
  does with moves, and the picks and the KL do not move.

### The design, and the one that was dropped

The first sketch was buffers for the positions that grow by a copy, and layers' buffers of
experts that shrink. Priced by reading: Vulkan cannot shrink an allocation, so each layer's
buffer would be made again and its experts copied, 8 to 10 GB a step, and memory would be
allocated and freed while the engine runs under a budget that the driver can lower.

What is built needs none of it, because of three things the code already had:
- the kernels file keys and values by position from their buffer's first byte, and read an
  expert at slot x 2,764,800 bytes from its buffer's first byte, and none asks a buffer's
  length;
- the router's picks sum a position's experts in the order of the picks, so the number of a
  slot never reaches the bits;
- an expert is 2,764,800 bytes and a position's keys in one buffer 2,048: 1,350 positions.

So `open_with` makes 24 buffers. Each holds one attention layer's keys (or its values), and
from slot `first` on the VRAM experts of two MoE layers, dealt out by how many experts they
hold (the layer with most beside the one with fewest: 120 to 132 experts a buffer at a hot
set of 3,100, where the keys of 131,072 positions take 97 slots). `first` starts at what one
batch's keys reach. Before a run files its positions, `make_room` moves `first` to where
their keys reach. In each buffer the least worthy experts leave VRAM, as many as then have
no slot (least used lately as the moves rank them, then the warm-up's count, then the higher
number, which is `plan`'s order), and those that stay below the keys' reach are copied to the
free slots above it through one expert's room (wgpu copies between two buffers only). The
leavers are read back into RAM as a move's are, not waited for.

- **The budget cannot be crossed at a step**: the buffers are as the load made them. The rule
  at `Gpu::own` and wgpu's rounding do not come into it (the buffers are wgpu's, hundreds of
  MB each, as the layers' buffers of experts were; the one expert's room is memory of its
  own and lives as long as the model).
- **`KEYHOLE_KV16`**: the keys' bytes are taken as they are at load, so with the switch an
  expert is 2,700 positions and nothing else differs.
- **A pinned hot set stays pinned.** Where `--vram-gb` asks for fewer experts than fit, the
  room left becomes free slots for them to move to, as far as a full context's keys reach.
  The first build lacked this, and its pinned gate lost 72 experts while VRAM had 1.5 GB free.
- **The context going back** (`rewind`): the room is not given back, and the context fills it
  again. Never waiting, `restart` puts `first` and the experts back to what the mode found.
- **At a full context** VRAM holds what main's load holds, less a slot's rounding: 2,385 for
  2,397 at 65,536, 1,142 for 1,165 at 131,072, 3,624 for 3,646 with both switches at 32,768.
- **Not shared, at full size as before**: the indexer's pooled keys, the rotation table and
  the scores' buffer (2.8 KB a position, 5% of it), and the head's own cache.
- **What guards the one failure that would not show.** The kernels check no index, so keys
  filed without room would overwrite experts in silence. Every run asserts on the CPU that
  its last position's keys lie below `first` (`has_room`, in `step_inner`, `piece` and
  `time_gpu`, at the line that writes the run's place; it reckons in bytes and knows nothing
  of how the room was made), `make_room` asserts that no expert is left below it, and
  `restart` the same. No GPU read is in any of them.
