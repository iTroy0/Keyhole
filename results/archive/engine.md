# Engine: what has been measured

Status: the engine no longer runs gpt-oss (gpt-oss-20b, gpt-oss-120b) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone.

**Status:** the engine's own measurements on gpt-oss-20b and gpt-oss-120b, from the first kernels on 2026-11-24 to its speed, never-wait mode, `engine serve` and context limits. Sections 4 and 5 tell it in the order it happened, and the Headline gives the numbers of record when the file was last written; the work on Qwen3.8-Flash-Next and Ornith-1.5 is in [../drafting.md](../drafting.md#qwen38-flash-next-numbers) and [ornith.md](ornith.md). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Main sections: [Headline](#headline) · [4. Speed](#4-speed) · [5. Where the time goes](#5-where-the-time-goes-and-what-that-says-to-do-next) · [6. Never waiting](#6-a-mode-that-never-waits-for-the-ssd) · [8. `engine serve`](#8-for-other-programs-engine-serve) · [11. Prompts in batches](#11-prompts-in-batches) · [15. A context of 16,384](#15-a-context-of-16384-at-no-cost-while-never-waiting) · [Limits](#limits-of-this-version)

Phase 2 started 2026-11-24. The engine is `engine/` (Rust, Vulkan through wgpu). It runs
gpt-oss-20b and gpt-oss-120b one token at a time and writes text.

`M20` and `M120` below are the two model files (`README.md`, Reproduce). Every command runs
from the repository root; `engine` stands for
`cargo run --release --manifest-path engine/Cargo.toml --`.

## Headline

| | Engine | llama.cpp b12675 (`results/archive/baselines.md`) |
|---|---|---|
| gpt-oss-120b, exact, 3 chats | **24.3 tok/s** with prompts in batches and awaited reads first (sections 11 and 12), 23.7 on the replies alone; 21.7 the day before with experts following use (section 9); before that 16.8 warmed up on Wikipedia and 19.4 warmed up on other chats; 11.0 on the first morning | **8.3 tok/s** on the same three prompts; 8.35 over 12 prompts in a row, 5.8 to 11.9 per prompt |
| gpt-oss-120b, never waiting for the SSD (sections 6, 9 and 11; the output changes; the answers held up on the mode as it was two changes ago) | **32.4 tok/s** over whole chats and **34.5** on the replies, with prompts read exactly; 31.0 the day before; a second setting ran at 41.1 then, its answers not yet proven | |
| gpt-oss-120b, prompts | 94 tokens in 3.3 s and 981 in 12.9 s, in batches (section 11); 6 s and 63 s one token at a time | 25 s for 94 tokens (2.3 to 3.7 tok/s on every prompt) |
| gpt-oss-20b, all in VRAM | **156 tok/s** (68 on the morning of the same day) | 147 to 153 tok/s |

- The 10 tok/s target is met on the real engine, with exact inference.
- On the 120b the engine is nearly three times as fast as llama.cpp with its
  defaults: 24.3 against 8.3 tok/s on the same three prompts, exact. llama.cpp was given 12 prompts in a row
  to warm up and did not get faster (`results/archive/baselines.md`); an earlier, shorter run had
  been read as "still rising" at 12.05, which was one easy prompt.
- That comparison is not like for like in three ways. The engine replays recorded chats
  and takes the most likely token; llama.cpp writes its own replies, sampling. The engine
  starts with its caches filled from recorded routing (18 seconds of loading); llama.cpp
  starts with whatever the system's file cache holds. And llama.cpp ran with its
  defaults, untuned.
- On the 20b the engine is level with llama.cpp: 156 tok/s against 147 to 153.
- Prompts: llama.cpp reads them at about 3 tok/s at any point of a run, the engine at
  28 tok/s for a 94-token prompt and 76 for one of 981 tokens, in batches (section 11).
  Experts move into VRAM during the prompt, so that the reply after a long prompt starts
  where the prompt left off (section 14).
- Sections 4 and 5 tell it in the order it happened: the first measurements, then the
  tracks merged on 2026-11-24, each with its paired timings, and the numbers of record
  after the fourth and after the fifth.

## 1. The expert path on the CPU

Experts that are not in VRAM are computed on the CPU from locked RAM; the ones RAM lacks
are read straight from the model file (unbuffered, three matrices in parallel, least
recently used out).

```
.venv-rocm\Scripts\python lab/gptoss.py expert-check M120 results/cache/expert-check-120b.bin
engine check M120 results/cache/expert-check-120b.bin
layer 5 expert 7: largest difference from the reference 1.42e-6 of the largest output
```

`engine replay` times this path alone on recorded routing (no GPU). 1000 tokens: SSD
26.0 ms per token at 5.58 GB/s, CPU 31.1 ms at 48.3 GB/s.

## 2. The GPU kernels

```
engine kernels M120
Q8_0 output.weight, 201088 x 2880: off the CPU by 1.3e-7; 1140 us a run = 540 GB/s of weights; one alone 1250 us
Q8_0 blk.0.attn_q.weight, 4096 x 2880: off the CPU by 1.4e-7; 18 us a run = 684 GB/s of weights; one alone 90 us
MXFP4, four experts a run: off the CPU by 7.1e-8; 102 us a run = 520 GB/s of weights; one alone 244 us
```

Run on the model's own weights and checked against the CPU. "A run" is 16 runs per
submission; "one alone" is one run submitted and waited for. The attention matrix is
reread 16 times, so part of its 684 GB/s comes from the GPU's cache.

Three designs were built and timed. All three give the same results (off the CPU by 1e-7
to 3e-7); only the speed differs.

| Design | Q8_0, output matrix (615 MB) | MXFP4, four experts (53 MB) |
|---|---|---|
| One thread per row, rows as in the file | 150 GB/s | 114 to 141 GB/s |
| One thread per row, 64 rows interleaved in memory | 492 GB/s | 98 to 126 GB/s |
| **One workgroup (64 threads) per row** | **540 GB/s** | **465 to 520 GB/s** |

- A thread that walks a whole row alone leaves the GPU with few waves in flight, each
  waiting on memory. With no decoding at all (a wrong result, as an upper bound) that
  design still reached only 190 GB/s on experts: the 4-bit decode was not its limit.
- With 64 threads sharing a row, the decode does matter. A constant table: 465 GB/s.
  Computing the value with shifts: 324. Whole-word arithmetic: 314. No decode: 587.
- The simulation (`results/archive/prebuild.md`) assumed 140 GB/s for weights in VRAM. That
  figure came from fp32 weights and the first design. The kernels now do 3.5 times that.
- A small job alone costs 90 to 250 us where its kernels need 18 to 100: submitting and
  waiting costs more than computing. Section 5.

In VRAM a matrix keeps the file's order, with the scale of every block moved behind the
weights so that kernels read whole 32-bit words.

## 3. The whole model computes the right thing

The lab's reference (`lab/gptoss.py`, itself checked against transformers and llama.cpp,
`results/archive/reference.md`) runs a few tokens and saves, per token, the experts' input of
every layer, the experts picked, and the next-token distribution. The engine reproduces them.

```
.venv-rocm\Scripts\python lab/gptoss.py export results/archive/traces/wiki-20b.npz results/cache/wiki-20b.bin
.venv-rocm\Scripts\python lab/gptoss.py model-check M20 results/archive/traces/chat-20b.json results/cache/model-check-20b-160.bin 0 160
engine verify M20 results/cache/wiki-20b.bin results/cache/model-check-20b-160.bin --ram-gb 1
.venv-rocm\Scripts\python lab/gptoss.py model-check M120 results/archive/traces/chat-20b.json results/cache/model-check-120b.bin 0 24
engine verify M120 results/cache/wiki-120b.bin results/cache/model-check-120b.bin
```

| Model | Tokens | Experts' input off by at most | Expert picks that differ | KL from the reference | Same top token |
|---|---|---|---|---|---|
| gpt-oss-20b, all experts in VRAM | 24 | 3.2e-5 | 0 of 576 | 2.6e-7 | 24 of 24 |
| gpt-oss-20b, all experts in VRAM | 160 | 3.4e-5 | 0 of 3840 | 2.4e-7 | 160 of 160 |
| gpt-oss-120b, experts in VRAM, RAM and on the SSD | 24 | 3.4e-6 | 0 of 864 | 3.2e-7 | 24 of 24 |

- The 160-token run goes past the 128-token window of the even layers.
- The 120b run uses all three places an expert can be, and both kernels (GPU and CPU).
- KL 3e-7 is far below the 0.02 that separates correct implementations on long text
  (`results/archive/reference.md`): on these short runs no near-tie in the router has flipped yet.

Not checked: sequences longer than 160 tokens against the reference, and the 120b past
24 tokens.

### Text in: the tokenizer

`engine/src/tokenizer.rs` (merged 2026-11-24, commit `5c1e892`): byte-level BPE with the `gpt-4o` pre-tokenizer rule, from the vocabulary,
merges and token types in the model file, and the chat format of gpt-oss for one
question. The engine has no regex library, so the rule's seven alternatives are written
out by hand.

```
engine tokcheck M20 results/cache/tasks/dev.bin results/cache/tasks/test1-a.bin results/cache/tasks/test1-b.bin results/cache/tasks/pilot.bin results/cache/chats.bin
372 of 372 prompts give the recorded tokens
.venv\Scripts\python lab/tokref.py tools/llama.cpp/b12675-vulkan/llama-tokenize.exe M20 results/cache/wiki-llamacpp-tokens.bin
2891 rows of text, 619 of them with characters beyond ASCII -> 40 sequences, 287070 tokens
engine tokcheck M20 results/cache/wiki-llamacpp-tokens.bin
40 of 40 prompts give the recorded tokens
engine run M120 results/cache/wiki-120b.bin --ask "What is 815 x 89? Reply with Answer: and the number." --date 2026-11-24 --reasoning low --tokens 80
<|channel|>analysis<|message|>Compute 815*89. 800*89=71200, 15*89=1335, sum=72535.<|end|><|start|>assistant<|channel|>final<|message|>Answer: 72535
prompt, one token at a time: 83 tokens in 5.9 s = 13.96 tok/s
written: 41 tokens in 2.7 s = 15.20 tok/s
```

- `tokcheck` turns recorded tokens back into text, cuts the text again and compares.
  The 372 prompts (task sets and chats) were cut by llama.cpp's server. For each, the
  chat format is also built again from its date, reasoning effort and question, and
  gives the recorded tokens.
- Those prompts are narrow: one preamble, digits, lowercase strings. So the check took in
  the lab's Wikipedia text as llama.cpp's own `llama-tokenize` cuts it: 287,070 tokens
  with capitals, punctuation, numbers and 170 different characters beyond ASCII. All 40
  pieces come out the same.
- Not checked: text beyond that. The rule uses the standard library's character classes
  where llama.cpp has its own tables, and for upper and lower case llama.cpp uses plain
  ASCII ranges: a word that mixes cases in accented or non-Latin letters may be cut
  differently.
- The date in the system message defaults to today in UTC; llama.cpp's template takes
  local time. `--date` sets it.
- gpt-oss-20b answers the same question at 97 tok/s (`--ram-gb 1`), also with 72535.

## 4. Speed

### gpt-oss-120b on recorded chats

```
.venv-rocm\Scripts\python lab/gptoss.py chats results/archive/traces/chat-20b.json results/cache/chats.bin
engine chats M120 results/cache/wiki-120b.bin results/cache/chats.bin --chats 3
loaded in 17.1 s: 852 experts in VRAM, room for 1511 in RAM (locked)
chat 0: 494 tokens in 46.2 s = 10.68 tok/s
  expert reads: VRAM 19.6%, RAM 72.5%, SSD 7.9%
  ms per token: attention and hand-off 21.5, routing 1.3, starting the GPU's experts 1.9, SSD 34.6, CPU experts 32.7, output 1.5
chat 1: 487 tokens in 43.0 s = 11.33 tok/s
  expert reads: VRAM 22.3%, RAM 70.8%, SSD 6.9%
  ms per token: attention and hand-off 21.3, routing 1.3, starting the GPU's experts 1.9, SSD 30.4, CPU experts 31.7, output 1.5
chat 2: 512 tokens in 45.9 s = 11.14 tok/s
  expert reads: VRAM 24.9%, RAM 67.8%, SSD 7.4%
  ms per token: attention and hand-off 21.6, routing 1.3, starting the GPU's experts 1.9, SSD 32.4, CPU experts 31.0, output 1.5
all chats: 1493 tokens in 135.2 s = 11.04 tok/s
  expert reads: VRAM 22.3%, RAM 70.3%, SSD 7.4%
  ms per token: attention and hand-off 21.5, routing 1.3, starting the GPU's experts 1.9, SSD 32.5, CPU experts 31.8, output 1.5
```

The chats' tokens are given (they are the text gpt-oss-20b wrote for llama.cpp), so the
work per token is the same as when writing, and the routing is the one the lab recorded.
Each chat starts from an empty context. 11.3 GB of experts in VRAM, 20 GB in RAM.

### gpt-oss-120b writing

```
.venv-rocm\Scripts\python lab/gptoss.py prompt M120 results/archive/traces/chat-20b.json results/cache/prompt-0.bin 0
engine run M120 results/cache/wiki-120b.bin results/cache/prompt-0.bin --tokens 200
prompt, one token at a time: 94 tokens in 8.8 s = 10.64 tok/s
written: 200 tokens in 19.7 s = 10.16 tok/s
```

The text is sensible: asked for an ISO 8601 parser without `datetime`, it plans a regex
with named groups, `Z` and `+hh:mm` offsets. It always takes the most likely token.

### Against the simulation

The simulation (`results/archive/prebuild.md`) predicted 14.6 tok/s over all 16 chats. The engine
does 11.0 on the first three, which are the hardest: the VRAM hot set was chosen on
Wikipedia text and the chats have just begun (22% of reads from VRAM against 30%, 7.4%
from the SSD against 6.6%).

| ms per token | Simulation, 16 chats | Engine, first 3 chats |
|---|---|---|
| GPU: fixed weights, VRAM experts, hand-offs | 12.0 + 4.1 + 7.3 = 23.4 | 21.5 + 1.9 + 1.5 = 24.9 |
| CPU experts | 20.0 | 31.8 |
| SSD | 24.9 | 32.5 |
| Routing | 0 | 1.3 |
| All | 68.3 = 14.6 tok/s | 90.6 = 11.0 tok/s |

- GPU side: the same total, for opposite reasons. The simulation had slow kernels and a
  cheap hand-off; the engine has fast kernels and a costly one.
- CPU experts: 1.48 GB per token at 46.6 GB/s. The simulation used the kernel alone
  (60.6 GB/s) and a larger share of reads served from VRAM.
- SSD: 141 MB per token in 32.5 ms is 4.3 GB/s, against 5.58 when the expert path ran
  alone. Why it is slower with the GPU running was not looked into.

### gpt-oss-20b, the model that fits in VRAM

```
engine chats M20 results/cache/wiki-20b.bin results/cache/chats.bin --chats 1 --ram-gb 1
all chats: 494 tokens in 7.3 s = 67.73 tok/s
  ms per token: attention and hand-off 11.9, routing 0.2, starting the GPU's experts 1.1, SSD 0.0, CPU experts 0.0, output 1.5
engine chats M20 results/cache/wiki-20b.bin results/cache/chats.bin --chats 1 --vram-gb 0 --ram-gb 11
all chats: 494 tokens in 21.2 s = 23.30 tok/s
  ms per token: attention and hand-off 14.1, routing 0.3, starting the GPU's experts 1.2, SSD 0.1, CPU experts 25.7, output 1.5
```

All experts in VRAM: 68 tok/s (70 when writing). llama.cpp does 147 to 153 on the same
card, and that stays the Rule 2 control. With all experts on the CPU instead: 23.3 tok/s.

### Reading ahead, and the SSD back at full speed

Merged later on 2026-11-24 (commit `c70c15e`; gates and timings
repeated). The run above is the state before it. Three changes, all exact:
both `engine verify` runs are unchanged, with reading ahead active.

1. The engine kept a buffered handle on the model file open, for the embedding rows.
   While such a handle is open, every unbuffered read of that file runs at 4.3 GB/s
   instead of 5.58 (measured in `engine replay` with the handle opened and closed). The
   handle is gone; the embedding row is read unbuffered.
2. Once a layer's own experts are fetched, the CPU runs the next layer's router on this
   layer's input and starts reading those of its four picks that are in neither VRAM nor
   RAM (`Store::prefetch`). The token waits only for what it then asks for.
3. No code: a warm-up chosen on chat text instead of Wikipedia.

```
engine chats M120 results/cache/wiki-120b.bin results/cache/chats.bin --chats 3
all chats: 1493 tokens in 120.3 s = 12.41 tok/s
  expert reads: VRAM 22.3%, RAM 75.3%, SSD 2.4%
  ms per token: attention and hand-off 21.8, routing 1.4, starting the GPU's experts 2.1, SSD 18.7, CPU experts 34.8, output 1.5
read ahead: 16305 experts, 13417 of them asked for while still in RAM

.venv-rocm\Scripts\python lab/gptoss.py export results/archive/traces/chat20b-on-120b.npz results/cache/warm-chats3-15-120b.bin 3
engine chats M120 results/cache/warm-chats3-15-120b.bin results/cache/chats.bin --chats 3
all chats: 1493 tokens in 108.2 s = 13.80 tok/s
  expert reads: VRAM 39.0%, RAM 58.7%, SSD 2.3%
  ms per token: attention and hand-off 21.4, routing 1.3, starting the GPU's experts 2.0, SSD 17.9, CPU experts 28.1, output 1.5
read ahead: 14685 experts, 11933 of them asked for while still in RAM
```

| Chats 0 to 2 | Before | Changes 1 and 2, warm-up on Wikipedia | Plus warm-up on chats 3 to 15 |
|---|---|---|---|
| tok/s | 11.04 | **12.41** | **13.80** |
| Waiting for the SSD, ms per token | 32.5 | 18.7 | 17.9 |
| CPU experts, ms per token | 31.8 | 34.8 | 28.1 |
| Expert reads served from VRAM | 22.3% | 22.3% | 39.0% |
| Expert reads the token has to start itself | 7.4% | 2.4% | 2.3% |

- Reading ahead issues 10 to 11 reads per token and 82% of them are used. The SSD moves
  more bytes per token than before; the token waits half as long.
- "Waiting for the SSD" includes waiting for a read that was started ahead and has not
  arrived yet.
- The CPU's column grows by 3 ms with reading ahead: one more router run per layer, and
  the reads' memory traffic beside the kernels.
- The warm-up on chats assumes the engine has seen text like this before (a product
  would keep such statistics between sessions). It was chosen on chats 3 to 15 and timed
  on chats 0 to 2: other chats, but the same prompt set and the same writer. Expect less
  on unfamiliar text; the Wikipedia column is the cautious number.
- The predictor is published (`docs/prior-art.md`: the next layer's router on the
  current hidden state). On these chats it has 82% of the next layer's picks among its
  first four, 96% among its first eight.
- Simulated first, through the engine's own tiers and clock, and repeated
  (`results/archive/tiers-engine.txt`, 16 seconds, no rig):
  `python lab/tiersim.py engine results/archive/traces/chat20b-on-120b.npz results/archive/traces/wiki-120b.npz results/cache/predicted-120b-chats3-5.npz results/cache/predicted-120b-chats0-2.npz`.
  Rejected there, with numbers: ARC, 2Q and LRFU eviction (none beats LRU by more than
  0.03 points of misses); predicting from routing statistics alone (no gain); reading
  eight ahead (worse, it evicts too much). Moving hot experts into VRAM as they prove
  themselves would save about 6 ms more per token in simulation; it is not built.
- The two prediction files came from an instrumented build that is not in
  git; the simulation's read-ahead rows cannot be regenerated without it.
- Each timing is one run.

### The CPU's experts on threads of our own

Merged later the same day (commit `f1eac20`; gates and timings repeated). rayon is gone. `engine/src/cpu.rs` has a pool of its own: 11 workers and
the calling thread, four hardware threads left free, workers asleep between calls.

The loss against the kernel alone was not forking and joining: the first pool,
with nothing else changed, gained nothing (46.2 GB/s against 47.5). It was the occasional
slow call. With 15 of 16 hardware threads busy, a worker that Windows takes off its core
in the middle of a task holds up the whole call; the slowest 1% of calls took 1.8 times
the median. With 12 busy, none took more than 1.3 times. (The measurements, with
temporary timers that are not in the code.)

```
engine replay M120 results/cache/chat20b-on-120b.bin results/cache/wiki-120b.bin --tokens 300
  CPU: 1.464 GB of weights per token in 25.2 ms = 58.0 GB/s        (before: 31.0 ms, 47.2 GB/s)
```

Main against the branch on gpt-oss-120b, one chat each, back to back inside one rig job,
in both orders (`engine chats M120 results/cache/wiki-120b.bin results/cache/chats.bin --chats 1`):

| Run | Build | tok/s | CPU experts, ms | Attention and hand-off, ms |
|---|---|---|---|---|
| 1 | before | 11.34 | 35.2 | 27.4 |
| 2 | after | 12.24 | 28.6 | 26.8 |
| 3 | after | 12.18 | 28.8 | 26.8 |
| 4 | before | 11.46 | 35.4 | 27.4 |

- 7% faster overall; the CPU's experts cost 6.6 ms less per token.
- Inside the whole engine that is 52 GB/s, short of the replay's 58: the timer around
  the CPU's experts now also holds the router run for reading ahead (about 1.3 ms per
  token), and the SSD writes into RAM while the experts are computed.
- All four runs read about 1 tok/s low in absolute terms. The next section says why.

### Other programs on the GPU slow every GPU column

On the evening of 2026-11-24 every GPU column read about 20% higher than in the
afternoon, on unchanged code: attention and hand-off 27.4 ms against 21.8, output 2.9
against 1.5. The cause was not the engine. Memory was blamed first, wrongly:

| | Slow, in the evening | After other windows were closed |
|---|---|---|
| dwm (the desktop), dedicated VRAM | 3.00 GB | 3.09 GB |
| the engine, dedicated VRAM | 12.37 GB | 12.43 GB |
| adapter, shared memory in use | 0.66 GB | 0.65 GB |
| a browser on the GPU | 0.21 GB | gone |
| main: attention and hand-off / output, ms per token | 27.4 / 2.9 | 21.0 / 1.5 |

(`Get-Counter '\GPU Process Memory(*)\Dedicated Usage'`, `'\GPU Adapter Memory(*)\Shared Usage'`.)

- The memory figures did not move and the timings recovered. So it was not the desktop's
  3 GB, nor the 0.65 GB that sits in shared memory: it was other programs using the GPU,
  most likely the browser.
- Comparisons made back to back are fair in either state. Absolute numbers from the slow
  hours (all four CPU-track runs above) are about 1 tok/s low.
- A number of record needs the GPU to itself: close what draws on it, and run a known
  baseline in the same rig job.
- The 0.65 GB in shared memory is probably part of the engine's 13 GB that does not fit
  beside the desktop's 3 GB. It cost nothing that these runs can show. The engine still
  does not look at how much VRAM is free when it starts.

### Routing on the GPU, and a hand-off through events

Merged last (commit `8adb969`; gates and paired
timings repeated). Three changes, none to what is computed:

1. The router runs on the GPU (two small kernels: every expert's logit, then the best
   four by the CPU's rule). A layer whose experts are all in VRAM needs no hand-off at
   all: gpt-oss-20b runs a token as two submissions.
2. Where a hand-off is needed, it no longer costs a submission and a wait. The experts'
   input and the picks go to RAM that stays mapped, and the GPU sets a Vulkan event; the
   CPU computes its experts, writes their sum to mapped RAM and sets another event. The
   next layer's work is already submitted and waits on the GPU for that event. This is
   raw Vulkan (ash) on wgpu's own device: wgpu has no way to say it.
3. The CPU reads its results by polling, not by waiting for everything submitted.

Main (with the SSD and CPU tracks) against the branch, back to back inside one rig job,
both orders, on a quiet GPU:

| | Before | After |
|---|---|---|
| gpt-oss-120b, chat 0 | 13.38 and 13.70 tok/s | 15.90 and 15.88 |
| its GPU side, ms per token | 21.0 + 1.3 + 2.0 + 1.5 = 25.8 | 11.8 |
| gpt-oss-20b, all experts on the GPU | 67.4 and 67.5 tok/s | 92.6 and 92.6 |

- Gates on the merged code: tests; one CPU expert against the lab (1.4e-6); the whole
  model against the lab on gpt-oss-20b with experts on the GPU and again with experts on
  the CPU (3840 of 3840 picks the same both times), and on gpt-oss-120b (864 of 864,
  KL 3.2e-7).
- The SSD column rose by about 3 ms with the same reads: layers are faster now, so a
  read started one layer ahead has less time to arrive.
- Risks named and not tested: a GPU waiting on an event that the CPU
  sets late (tested only on this driver; a stall of seconds might trip the driver's
  watchdog); the error path that sets the events when a read fails; long chats compared
  pick by pick (the GPU sums router logits in another order than the CPU did).
- The printed breakdown has three columns now. "GPU and hand-offs" is everything but the
  CPU's own part: attention, routing, the GPU's experts, the output, and the CPU's wait.

### Everything merged: the numbers of record

Commit `8adb969`, 2026-11-24, GPU to itself, one run each:

```
engine chats M120 results/cache/wiki-120b.bin results/cache/chats.bin --chats 3
chat 0: 494 tokens in 31.7 s = 15.59 tok/s
chat 1: 487 tokens in 29.0 s = 16.81 tok/s
chat 2: 512 tokens in 31.2 s = 16.41 tok/s
all chats: 1493 tokens in 91.9 s = 16.25 tok/s
  expert reads: VRAM 22.3%, RAM 75.3%, SSD 2.4%
  ms per token: GPU and hand-offs 11.7, SSD 23.5, CPU experts 26.3

engine chats M120 results/cache/warm-chats3-15-120b.bin results/cache/chats.bin --chats 3
chat 0: 494 tokens in 27.6 s = 17.91 tok/s
chat 1: 487 tokens in 24.4 s = 19.96 tok/s
chat 2: 512 tokens in 29.8 s = 17.18 tok/s
all chats: 1493 tokens in 81.8 s = 18.25 tok/s
  expert reads: VRAM 39.0%, RAM 58.7%, SSD 2.3%
  ms per token: GPU and hand-offs 12.0, SSD 21.6, CPU experts 21.2

engine chats M20 results/cache/wiki-20b.bin results/cache/chats.bin --chats 3 --ram-gb 1
all chats: 1493 tokens in 16.2 s = 92.44 tok/s
  ms per token: GPU and hand-offs 10.8, SSD 0.0, CPU experts 0.0

engine run M120 results/cache/wiki-120b.bin results/cache/prompt-0.bin --tokens 200
prompt, one token at a time: 94 tokens in 6.0 s = 15.68 tok/s
written: 200 tokens in 13.2 s = 15.20 tok/s
```

| gpt-oss-120b, exact, chats 0 to 2 | tok/s | SSD | CPU experts | GPU side |
|---|---|---|---|---|
| First whole-engine run | 11.04 | 32.5 | 31.8 | 24.9 |
| Reading ahead, SSD at full speed | 12.41 | 18.7 | 34.8 | 25.4 |
| Threads of our own | about 13.5 (from the pairs) | | about 28 | |
| Routing on the GPU, events: all merged | **16.25** | 23.5 | 26.3 | 11.7 |
| The same, warmed up on chats 3 to 15 | **18.25** | 21.6 | 21.2 | 12.0 |

(ms per token. The warm-up on chats assumes the engine has seen such text before; the
Wikipedia row is the cautious number.)

### Attention shared over whole workgroups

Merged the same evening (commit `81ac561`; gates
and paired timings repeated). With the hand-off gone, the GPU side was kernels, and three
of them gave a whole head, or the whole vector, to one thread or to few: the pattern that
section 2 found slow for the products.

1. One kernel, `attend`, replaces `scores`, `softmax` and `mix_values`: one workgroup of
   256 threads per head. The threads share out the positions for the scores and the
   softmax and reduce the maximum and the sum in workgroup memory; for the values each
   takes four dimensions and every 16th position.
2. Both norms run on 256 threads, four floats at a time.
3. In the Q8_0 product each row starts its walk 256 bytes further on than the row before.
   Attention's output matrix has rows of exactly 4096 bytes, so all rows read the same
   offset at once, and that ran at a third of the speed of the other Q8_0 matrices. Why
   is not established; the guess is that such reads fall on few of the memory's
   channels.

Per kernel on the GPU's own clock, us per run, gpt-oss-20b over one chat (timestamp
queries, not repeated):

| Kernel | Before | After |
|---|---|---|
| add and norm | 27.8 | 4.4 |
| three-in-one projection | 31.9 | 32.1 |
| rope | 2.7 | 2.7 |
| scores, softmax, value mix | 3.9 + 71.8 + 48.4 | 8.6 |
| attention's output projection | 71.4 | 28.5 |
| norm before the experts | 23.0 | 4.2 |
| **attention pass of a layer** | **280.9** | **80.5** |
| router and the experts' pass (unchanged) | 128.5 | 130.4 |
| GPU busy per token, ms | 11.0 | 6.2 |

Main against the branch, back to back inside one rig job, both orders:

| | Before | After |
|---|---|---|
| gpt-oss-20b, all experts on the GPU | 91.1 and 91.2 tok/s | 155.4 and 155.9 |
| gpt-oss-20b, all experts on the CPU | 33.2 | 39.4 |
| gpt-oss-120b, chat 0 | 14.8 and 15.0 | 16.0 and 16.4 |
| its GPU side and its SSD wait, ms per token | 11.8 and 27.5 | 5.2 and 28.8 |

Numbers of record (commit `81ac561`, one run each):

```
engine chats M20 results/cache/wiki-20b.bin results/cache/chats.bin --chats 3 --ram-gb 1
all chats: 1493 tokens in 9.6 s = 156.03 tok/s
  ms per token: GPU and hand-offs 6.4, SSD 0.0, CPU experts 0.0

engine chats M120 results/cache/wiki-120b.bin results/cache/chats.bin --chats 3
chat 0: 494 tokens in 30.6 s = 16.17 tok/s
chat 1: 487 tokens in 28.2 s = 17.25 tok/s
chat 2: 512 tokens in 29.9 s = 17.12 tok/s
all chats: 1493 tokens in 88.7 s = 16.83 tok/s
  ms per token: GPU and hand-offs 5.2, SSD 27.5, CPU experts 26.7

engine chats M120 results/cache/warm-chats3-15-120b.bin results/cache/chats.bin --chats 3
chat 0: 494 tokens in 25.9 s = 19.07 tok/s
chat 1: 487 tokens in 22.8 s = 21.32 tok/s
chat 2: 512 tokens in 28.4 s = 18.03 tok/s
all chats: 1493 tokens in 77.2 s = 19.35 tok/s
  ms per token: GPU and hand-offs 5.5, SSD 24.8, CPU experts 21.3

engine run M120 results/cache/wiki-120b.bin results/cache/prompt-0.bin --tokens 200
prompt, one token at a time: 94 tokens in 6.3 s = 14.93 tok/s
written: 200 tokens in 12.8 s = 15.57 tok/s
```

- gpt-oss-20b is level with llama.cpp on this card (147 to 153 tok/s there).
- On gpt-oss-120b the GPU side fell by 6.5 ms and the token by 2.1: the SSD column rose
  by 4 ms with the same reads (23.5 to 27.5). Layers are faster, so a read started one
  layer ahead has less time to arrive. The SSD wait is now the largest part of a token.
- Gates: tests; every pick of experts the same on gpt-oss-20b (experts on the GPU, and
  on the CPU) and on gpt-oss-120b; KL 2.4e-7 and 3.2e-7.
- No token changed. gpt-oss-20b answered 63 of the yardstick's tasks again, 16,346
  tokens with replies of up to 500, and every reply is the same as with the old kernels
  (`engine answer`, then `lab/tasks.py score ... old=... new=...`: "replies that differ
  in any token: 0 of 63").
- Not timed: contexts beyond 512 positions. A head still has one workgroup.

## 5. Where the time goes, and what that says to do next

**Now** (2026-11-25, with experts following use, section 9; gpt-oss-120b over three
chats):

| ms per token | Exact, 46.1 | Never waiting, 32.2 |
|---|---|---|
| SSD | 24.1 | 10.1 |
| CPU experts | 14.7 | 14.4 |
| GPU and hand-offs | 7.0 | 7.5 |

1. SSD. Exact: 1.9% of reads make the token wait and 5 experts a token arrive late.
   Never waiting: one expert a token is held but still on its way, and waits behind
   other reads in the queue. Letting an awaited read go first would change no output.
2. CPU experts: now 40% of the experts a token uses (it was 78%), at memory speed.
3. GPU: 60% of the experts, and the copies of experts moving in.

**Before experts followed use** (with the attention kernels of section 4; warm-up on
Wikipedia, 59.4 ms per token):

1. SSD, 27.5 ms: 2.4% of reads make the token wait, and reads started one layer ahead
   often have not arrived, more often now that layers are faster. Reading two layers
   ahead, or never waiting (the mode being built), would cut it.
2. CPU experts, 26.7 ms: 115 experts per token at about 55 GB/s, near the kernel's own
   speed. Less of it only by serving more experts from VRAM.
3. GPU and hand-offs, 5.2 ms.

On gpt-oss-20b the token is 6.4 ms, all of it on the GPU. By the timestamps the
experts' kernels are now the largest part of a layer (121 of 211 us), then the two Q8_0
projections (61).

**With the length of the context** (2026-11-25, the runs; the 16 recorded chats
joined into one sequence, gpt-oss-20b all in VRAM, one token at a time):

```
engine run M20 results/cache/wiki-20b.bin FIRST-N.bin --tokens 1 --ram-gb 1 --ctx 8192
1000 tokens in 6.8 s = 146.07 tok/s      ms per token: GPU and hand-offs 6.5
2000 tokens in 14.6 s = 137.41 tok/s     6.6
4000 tokens in 29.0 s = 137.72 tok/s     6.9
7689 tokens in 60.9 s = 126.17 tok/s     7.6
```

- The cost of a token grows by about 0.33 us per position of context on gpt-oss-20b
  (12 layers that see the whole context): 6.3 ms at the start, about 9 at 7,700 tokens,
  an estimated 12 at 16,000. gpt-oss-120b has 18 such layers: about 8 ms more per token
  at 16,000. Attention as built is not what stands in the way of long contexts.
- Memory is: the key/value cache takes 4 KB per position and layer, 147 KB per position
  on gpt-oss-120b, so 2.4 GB of VRAM at 16,000 positions, taken from the experts' hot
  set. Half the layers only ever look at the last 128 positions and need no more kept;
  half precision would halve the rest. Not built.
- And prompts are: one token at a time, 16,000 tokens are 9 minutes at 30 tok/s. The
  batch path is being built.

**Before the tracks** (the rest of this section, kept as measured then; it is why the
GPU track was started):

**The round trip to the GPU, once per layer.** The CPU must see every layer's experts'
input to route, so each layer is: write three small buffers, submit the attention job,
wait, read 2880 floats back, submit the experts' job.

| | Per layer | Kernels alone need |
|---|---|---|
| gpt-oss-20b, all experts on the GPU | 496 us | about 170 us (attention 60, four experts 110) |
| gpt-oss-20b, all experts on the CPU | 588 us | about 60 us |
| gpt-oss-120b | 597 us | about 60 us, plus the layer's VRAM experts |

- About 300 us per layer is overhead even with the CPU idle; rigprobe measured 59 to
  65 us for a bare hand-off and 203 us with a small job in front.
- It is about 200 us worse when the CPU computes experts between two jobs. Not yet known
  whether the GPU slows down while it idles or the CPU's threads delay the submission.
- On the 120b this is 21.5 ms per token, a quarter of the token.

**Costs, largest first** (gpt-oss-120b after reading ahead, warm-up on Wikipedia,
80.3 ms per token; the figures above in this section are from before it):

1. CPU experts, 34.8 ms. Since cut to about 28 by the CPU track (section 4).
2. GPU round trips, 21.8 ms, of which the kernels need about 3. Still open.
3. SSD, 18.7 ms, down from 32.5.

With the CPU track that is about 74 ms per token, 13.5 tok/s warmed up on Wikipedia;
recovering most of 2 as well would give about 58 ms, 17 tok/s. Both are estimates until
measured on a quiet GPU.

## 6. A mode that never waits for the SSD

Merged on 2026-11-25 (commit `8420c39`; gates,
timings, determinism and fidelity repeated). Everything above is exact. This is the
first mode that is not: it changes the output to read fewer bytes from slow storage,
which is the project's thesis. Nothing in it is new: the router rule is Cache-Prior's
at full strength, the deterministic cache is Prefetch-Steered Routing's
(`docs/prior-art.md`).

`--no-wait K [--wanted W]`, on `verify`, `run`, `chats` and `answer`:

1. An expert is *held* if it is in VRAM's hot set or in one of RAM's slots, from the
   moment its read starts. The router on the GPU takes its best four among the held
   experts of its layer (a 128-bit mask per layer, written by the CPU before the layer's
   router runs).
2. An expert the router wanted and did not get is admitted to RAM the W-th time that
   happens (default 1), and can be picked from the next token on. With K above 0, the
   first K experts predicted for the next layer are admitted within the token.
3. Which expert leaves RAM follows from the calls alone, never from how fast the SSD
   answered. So the same tokens give the same picks on every run.
4. If a held expert's read has not arrived when the CPU needs it, the CPU waits; these
   are counted ("experts waited for on their way from the SSD").
5. The embedding table (615 MB) is kept in RAM in this mode.

**Speed.** gpt-oss-120b, three recorded chats, quiet GPU, the runs on `8420c39`:

```
engine chats M120 results/cache/wiki-120b.bin results/cache/chats.bin --chats 3
all chats: 1493 tokens in 90.7 s = 16.47 tok/s
  ms per token: GPU and hand-offs 5.3, SSD 28.8, CPU experts 26.3
engine chats M120 results/cache/wiki-120b.bin results/cache/chats.bin --chats 3 --no-wait 0
all chats: 1493 tokens in 57.2 s = 26.10 tok/s
  expert reads: VRAM 24.7%, RAM 75.3%, SSD 0.0%
  ms per token: GPU and hand-offs 5.7, SSD 7.6, CPU experts 24.7
  per token: 10.58 substitutes (7.3% of picks), 0.77 experts waited for on their way from the SSD
engine chats M120 results/cache/wiki-120b.bin results/cache/chats.bin --chats 3 --no-wait 0 --wanted 2
all chats: 1493 tokens in 47.3 s = 31.53 tok/s
  ms per token: GPU and hand-offs 5.4, SSD 1.9, CPU experts 24.2
  per token: 12.56 substitutes (8.7% of picks), 0.28 experts waited for on their way from the SSD
```

| gpt-oss-120b | tok/s, 3 chats | Same top token as exact | Same picks | Substitutes per token |
|---|---|---|---|---|
| exact | 16.5 | | | 0 |
| `--no-wait 0` | **26.1** | 88.1% | 86.1% | 10.6 (7.3% of picks) |
| `--no-wait 0 --wanted 2` | **31.5** | 89.0% | 84.7% | 12.6 (8.7%) |
| `--no-wait 1` (another run: 24.1) | | 92.1% | 88.5% | 9.0 |
| gpt-oss-20b, for scale (the lab, `results/archive/prebuild.md`) | | 69% | | |

- Paired on chat 0 inside one rig job, both orders, with another program on the GPU at
  the time (its column read 7 to 9 ms): exact 15.5 and 15.0 on main, 14.9 and 15.4 on
  the branch, never waiting 25.3 and 25.0. Exact mode of the merged code is as fast as
  before. The pairs on a quiet GPU: 16.5 and 16.6 against 27.0 and 27.0.
- The fidelity columns for the first two rows were made twice (`engine chats ... --save`,
  then `python lab/same.py EXACT.bin MODE.bin`), the same to the digit.
- Admitting a wanted expert at its second miss halves the reads, and with them the late
  arrivals (0.77 to 0.28 per token, 7.6 to 1.9 ms): faster at the same share of top
  tokens. Admitting predicted experts within the token (`--no-wait 1`, 2, 4) raises the
  share and gives the speed back, because they are needed before their read can arrive;
  at 4 it is 18 tok/s (not repeated).
- Never admitting anything (`--wanted 0`, the cache frozen after the warm-up) agrees
  with exact at 56% of positions, less than gpt-oss-20b does. Admitting what the text
  asks for is what holds the mode up.
- The token is now CPU experts: 24 of 31.5 ms. Three quarters of the experts a token
  uses are computed from RAM at memory speed.

**It is deterministic** (the checks):
- Two runs of chat 0: the saved picks and top tokens are byte-identical (`cmp`).
- Chat 0 as the start of a three-chat run: identical to the one-chat run.
- Five of the yardstick's prompts answered again, in another process, on another build
  and cut differently into jobs: the same tokens as the first replies.
- Identical across every build of the branch, before and after the attention
  kernels changed, and on a machine that was busy.

**`engine answer` in this mode** puts RAM back, before every prompt, to what it held when
the mode was switched on, and runs every prompt whole. A reply then depends on its prompt
and the warm-up file alone, not on what was answered before or on where a job was cut.
That costs about 3 seconds per prompt (about 1000 experts read back) and the shared
prompt start is run again; with it, the yardstick's jobs ran at 23.5 to 24.9 tok/s.

**Fidelity is not quality.** The share of top tokens says how often the mode does what
the exact model does, not whether its answers are right. The answers are judged in
`results/archive/quality.md`: on the 70 tasks the mode solves 91%, exact gpt-oss-120b 93%,
gpt-oss-20b 73%. With `--wanted 2` it solves 89%, and its lead over gpt-oss-20b is not
secured at 70 tasks (p = 0.043 as one of two variants): the faster setting is not the
proven one.

Not checked: the 175-task set for either setting; the warm-up chosen on chats; contexts
longer than one chat; another GPU or driver; less free RAM than this PC has.

## 7. Talking to it

`engine chat MODEL WARM [flags]` (merged 2026-11-25, commit `98b458b`; checks
repeated) reads a line, answers it while writing it, and reads the
next, with the conversation so far in the model's context.

- Earlier answers go into the history without their reasoning, as the model file's chat
  template wants. The prompts of four conversations with one to five turns are token for
  token what llama.cpp's template and tokenizer give (`engine chatcheck M20
  engine/fixtures/chat-turns.txt engine/fixtures/chat-turns.bin`: 4 of 4;
  `lab/chatfixture.py` made the reference).
- Only the tokens that differ from what the context holds are run again
  (`Model::rewind`): after a turn, the answer without its reasoning and the new message.
- The most likely token by default; with `--temperature` and `--top-p` a draw from a
  seeded generator of our own (`engine/src/sampling.rs`): one seed, one conversation.
- `--show-reasoning` prints the model's reasoning as well; `/reset` starts over; an
  empty line ends it.

```
printf 'My name is Ana and my lucky number is 42. Please remember both.\nWhat is 17 times 3?\nWhat is my name, and what is my lucky number?\n' | engine chat M120 results/cache/wiki-120b.bin --no-wait 0 --tokens 500 --date 2025-01-01 --reasoning low
> My name is Ana and my lucky number is 42. Please remember both.
Nice to meet you, Ana! I'll keep your lucky number 42 in mind for our conversation today. ...
prompt 83 tokens run (0 kept) in 3.42 s = 24.3 tok/s; reply 71 tokens in 2.67 s = 26.6 tok/s, finished
> What is 17 times 3?
17 × 3 = 51.
prompt 59 tokens run (84 kept) in 1.95 s = 30.2 tok/s; reply 23 tokens in 0.91 s = 25.3 tok/s, finished
> What is my name, and what is my lucky number?
Your name is **Ana**, and your lucky number is **42**.
prompt 31 tokens run (144 kept) in 0.92 s = 33.6 tok/s; reply 33 tokens in 1.11 s = 29.7 tok/s, finished
```

- The same conversation on gpt-oss-20b (`--ram-gb 1`): the same memory, 144 to 153 tok/s.
- With no sampling flags the first answer has the text `engine run --ask` gives; seed 7
  twice gives the same two jokes, seed 8 others.
- `bash chat.sh [exact|20b] [flags]` is the way in while jobs share the rig: it takes
  its turn in the rig queue, holds the rig for as long as the chat lasts and gives it
  back (two engines do not fit in this PC's memory).
- Not checked: input typed in a real terminal (every run was piped; the
  `>` prompt was moved in front of the input afterwards, by reading the code); a conversation that
  outgrows the context; in the never-wait mode, how far a later turn differs from the
  same conversation run fresh (the kept context was computed under an earlier state of
  RAM). No tools or function calls.

## 8. For other programs: `engine serve`

`engine serve MODEL WARM [--port 8080] [--ctx 4096] [flags]` (merged 2026-11-25, commit
`7d69a8f`; checks
repeated) speaks OpenAI's chat-completions API on `http://127.0.0.1:PORT/v1`: messages
with system, user, assistant and tool roles, `tools` and `tool_choice`, streaming,
`max_tokens`, `temperature`, `top_p`, `seed`, `reasoning_effort`. HTTP, JSON and the
format are our own code (`server.rs`, `json.rs`, `harmony.rs`); no crate was added.

- **The format in.** A conversation with tools is rendered into tokens as the model
  file's chat template renders it: `engine servecheck M20
  engine/fixtures/serve-requests.json engine/fixtures/serve-requests.bin` gives "19 of
  19 requests give the tokens llama.cpp's server gives" (plain, system prompt, tools
  declared, calls and results in the history, nested and optional parameters, enums).
  Sixteen references are llama.cpp's; for three that its template engine cannot render
  (any parameter of type array, arguments that are not JSON) the reference is the same
  template through Jinja2, which agrees with llama.cpp to the character wherever both
  render (`lab/servefixture.py`).
- **The format out.** The reply is read token by token into `reasoning_content`,
  `content` and `tool_calls`, also as a stream of deltas.
- **The conversation so far is not run again.** The context keeps the last request's
  tokens; a new request runs only what follows their common start
  (`usage.prompt_tokens_details.cached_tokens`).
- **A server's manners.** Bound to 127.0.0.1 only; a request of at most 16 MiB with 64
  KiB of header; one request at a time; no authentication; it runs no tool and reads no
  file, it only reports the model's calls. A client that leaves stops the writing.

The run of `python lab/serve.py all ENGINE M20 results/cache/wiki-20b.bin
--ram-gb 1` (every check "ok"), in short:

```
== a question that needs the tool
  reasoning: We need to call get_weather function.
  call: get_weather({"location":"Paris","unit":"celsius"}) id call_9_0
  finish_reason tool_calls; 156 prompt tokens, 59 of them kept; 37 written
== the tool's result sent back        ({"temperature_c": 18, "conditions": "light rain"})
  answer: **Paris – Current Weather** - **Temperature:** 18 °C - **Conditions:** Light rain ...
  finish_reason stop; 224 prompt tokens, 170 of them kept; 74 written
== a conversation that does not fit: HTTP 400 ... 'code': 'context_length_exceeded'
== a client that leaves after 10 events of a streamed answer
  ok: it stopped writing for the client that left, after 12 tokens
```

And on gpt-oss-120b with `--no-wait 0` (`lab/serve.py tools`): the same call, then "The
current weather in Paris is **about 18 °C** with **light rain**. Stay dry!"; prompts at
27 to 29 tok/s, these short replies at 18.

- Where it differs from llama.cpp on purpose: text in a message stays text (`<|end|>`
  written in a user message or in a tool's result, such as a file's content, is not
  read as the token that ends a message); `tool_choice: "none"` declares no tools; a
  conversation that ends with an assistant message is not continued.
- gpt-oss-20b answers through the server at the speed it has without it (149 tok/s);
  a paired run on gpt-oss-120b found no cost per token either.
- **What still keeps a coding agent from using it in practice:** the context is 4096
  tokens by default and untested beyond, and a prompt goes through one token at a time,
  27 tok/s on gpt-oss-120b, so a coding agent's ten thousand tokens of instructions and tool
  declarations would take six minutes before the first word. Both are being worked on.
- Not checked: any real client (an OpenAI SDK, a coding agent); `n`, `stop`,
  `response_format`, `logprobs` and images are not understood; several clients at once
  wait in line.
- `bash serve.sh [exact|20b] [flags]` is the way to run it while jobs share the rig
  (it holds the rig, as `chat.sh` does).

## 9. Experts in VRAM follow use

Merged on 2026-11-25 (commit `8833020`; gates,
paired timings, exactness and determinism repeated). Until then VRAM held a hot set
fixed at start-up, 852 experts, and three quarters of the experts a token used were
computed by the CPU from RAM at a tenth of the GPU's speed.

1. **Experts trade places by use.** Every use of an expert counts 1 and fades to half
   every 32 tokens. At the start of a token each layer compares its most used expert in
   RAM with its least used in VRAM; if the first leads by more than 2 uses they trade,
   at most two trades a token. During that token a thread packs the expert into the
   layout VRAM uses; during the next the GPU copies it into the other's slot in three
   parts, each while it waits for the CPU anyway; at the end of that token the tables of
   where experts are change, on the CPU and on the GPU.
2. **The expert that leaves VRAM leaves memory.** Reading it back into RAM cost 5% of
   the speed for the same fidelity. Never waiting, it is no longer held from that token
   on, by rule.
3. **In exact mode the hot set takes what VRAM has free.** The engine reads the VRAM
   budget (VK_EXT_memory_budget), loads everything else first, and sizes the hot set by
   what is left less 0.5 GB: about 980 experts on this PC. The budget shrinks when VRAM
   runs short (16.3 GB until 12 GB are taken, 15.4 after), so it is read again once the
   hot set exists. Never waiting, the size stays at 11.3 GB: VRAM's experts are among
   those the router may pick, and a size that moved between runs would move the output.
4. **`Model::restart` puts VRAM back as well as RAM**, never waiting, so that a reply
   depends on its prompt alone; `--learn OUT.bin` (on `chats` and `chat`) writes the
   run's own routing as a warm-up file for the next start; `--still` keeps every expert
   where it starts (below).

**Speed**, the runs, gpt-oss-120b. Chat 0, main and the branch inside one rig job:

| | Before | After |
|---|---|---|
| exact | 15.5 tok/s | 21.3 |
| never waiting | 24.9 | 31.1 and 31.4 |
| never waiting, `--wanted 2` | 30.9 | 43.2 |

Three chats on the merged code (`engine chats M120 results/cache/wiki-120b.bin
results/cache/chats.bin --chats 3`, with `--no-wait 0`, with `--no-wait 0 --wanted 2`):

```
exact:           1493 tokens in 68.8 s = 21.69 tok/s
  expert reads: VRAM 61.5%, RAM 36.6%, SSD 1.9%
  ms per token: GPU and hand-offs 7.0, SSD 24.1, CPU experts 14.7      1.95 moved into VRAM per token
never waiting:   1493 tokens in 48.1 s = 31.01 tok/s   (again: 31.03)
  expert reads: VRAM 60.3%, RAM 39.7%, SSD 0.0%
  ms per token: GPU and hand-offs 7.5, SSD 10.1, CPU experts 14.4      6.6% of picks are substitutes
wanted twice:    1493 tokens in 36.4 s = 41.06 tok/s
  ms per token: GPU and hand-offs 7.3, SSD 2.7, CPU experts 14.1       8.4% substitutes
```

- gpt-oss-20b, all in VRAM, is unchanged (6.4 and 6.5 ms per token in one job).
- **Exact computes the same thing.** Three chats saved on main and on the merged code
  (`--save`, `lab/same.py`): the same most likely token at 1493 of 1493 positions and
  100.00% of picks the same, with two experts a token changing places. The gates pass
  with moves running (gpt-oss-120b: 991 experts in VRAM, "VRAM: 15.09 GB used of a
  budget of 15.59 GB", 864 of 864 picks).
- **Never waiting still repeats.** Two runs: byte-identical saves. Four of the
  yardstick's prompts answered in one process and cut into two: the same tokens. The
  price in `engine answer`: about 5 seconds per prompt to put VRAM and RAM back (3
  before).
- **And it is closer to exact than before:** 89.1% of top tokens and 86.8% of picks
  (88.1% and 86.1% in section 6); with `--wanted 2`, 88.5% and 85.2%.
- The server's tool round trip and a chat of three turns run on the merged code.
- The yardstick's verdict on the never-wait mode (`results/archive/quality.md`) was made before
  this: which experts are held has changed, so it has to be made again.
- Not checked: a driver without the memory-budget extension (the hot set then falls back
  to 11.3 GB); the desktop taking VRAM during a run (the budget is read at start); runs
  longer than three chats.

## 10. Trying a change without the model

`lab/sim.py` (2026-11-25; `results/archive/sim.md` has the commands, the accuracy
and the misses). `engine chats ... --record RUN.bin` writes what a run did token by token;
the simulator replays it through a copy of the tier rules of sections 5, 6 and 9 and a
clock fitted to this PC, in a second and without the rig.

- Replayed as recorded, 18 runs give the engine's own counts at every token, and every
  pick of the never-wait mode. Of 16 predictions of speed under settings it had not seen,
  written down before the engine ran, 13 were within 3.6%.
- **The same build was slower this morning than last evening**, in the runs recorded for
  it (three chats, one run each; in brackets section 9's figure):

  ```
  exact:           1493 tokens in 74.9 s = 19.94 tok/s   (21.69)   ms per token: GPU 7.1, SSD 27.2, CPU experts 15.5
  never waiting:   1493 tokens in 50.9 s = 29.32 tok/s   (31.01)   GPU 7.6, SSD 11.7, CPU experts 14.5
  wanted twice:    1493 tokens in 38.1 s = 39.15 tok/s   (41.06)   GPU 7.3, SSD 3.5, CPU experts 14.3
  exact, --still:  1493 tokens in 99.6 s = 14.98 tok/s             GPU 5.4, SSD 32.6, CPU experts 28.4
  ```

  Recording costs about 1% of that (it works between steps). The rest is mostly the SSD
  column. By the simulator's fit the drive gave the engine 4.35 GB/s exact and 4.0 never
  waiting, where `results/rig.json` has 5.51 on an idle PC. Other work was running on
  the PC and 2.7 GB of RAM were free; the cause is not established.
- **Fewer reader threads do not help.** Engines built with 8, 4 and 3 threads for the
  SSD (`READERS` in store.rs), chat 0, one run each: never waiting 28.66, 28.93 and 28.64
  tok/s; exact 20.21, 19.47 and 19.56. The never-wait mode's SSD wait is not the line's
  order or its width: the mode admits 9.4 experts a token, 125 MB, and the drive is busy
  nine tenths of the time.

## 11. Prompts in batches

Merged on 2026-11-25 (in two parts; gates, pairs
and the long prompt repeated). The tokens of a prompt are all known before the first is
run, so `Model::batch` (`engine/src/batch.rs`) runs them layer by layer: one layer for
all positions, then the next. Each expert a layer needs is read once for all the
positions that use it, on the GPU and on the CPU. `run`, `answer`, `chat`, `serve` and
`chats` (each chat up to the model's first `<|channel|>`) send prompts that way, up to
`--batch N` tokens together (default 1024; `--batch 1`: one at a time).

- **The same numbers, to the bit.** `engine verify ... --batch N` prints a hash over every
  logit and every layer's input. The runs: gpt-oss-20b all in VRAM, one token at a
  time and in batches of 64, both `c1c4771a51453915`; with the experts on the CPU both
  `d8bafb6830d244c0`; gpt-oss-120b with `--still`, one at a time and in batches of 8, both
  `9a9fa6ab5cf22dd9`. With experts moving, where an expert is computed differs, so the
  last bits do (section 9); every pick is the same.
- **A batch makes no move into VRAM** (as merged that day; since section 14 it does). A
  move packed before it waits for the step after
  it. The batch's positions count as tokens for the moves that follow. Its buffers are
  made before the hot set is sized, so the hot set is a little smaller: 948 experts with
  room for 1024 positions, 969 with none.
- **Never waiting, a prompt is routed exactly** and waits for the SSD; only what is
  written after it never waits. (The measurement of the alternative, a batch
  routed among what is held: the prompts of three chats kept the exact model's top token
  at 32% of positions, against 75% one token at a time, because nothing can be admitted
  inside a batch. That rule is behind `--batch-no-wait`.)

Chat 0 of gpt-oss-120b, the engine before the merge and after, one rig job per mode
(`engine chats M120 W C/chats.bin --chats 1 --save OUT [--no-wait 0]`):

| | Before | After |
|---|---|---|
| exact, 494 tokens | 24.7 s, 19.97 tok/s | 22.9 s, 21.60 tok/s |
| its 94-token prompt | one token at a time | 3.3 s, 28.4 tok/s |
| most likely tokens and picks, after against before | | the same at 494 of 494 positions |
| never waiting, 494 tokens | 16.6 s, 29.83 tok/s | 17.3 s, 28.56 tok/s |
| its prompt | 9.7% of picks substituted (not repeated) | exact, 3.5 s |
| same top token as exact, whole chat | 89.1% | 92.1% |

Never waiting, the chat is no faster: an exact prompt costs exact time. What it buys is
a prompt read as the exact model reads it. On the replies alone another run found 92.75%
of top tokens against 92.17% with the prompt one token at a time, over three chats:
inside the noise of 1200 positions.

**Long prompts** (`engine run M120 W C/prompt-batch-981.bin --tokens 120 --ctx 1280`):

```
exact:           prompt, in batches of up to 1024: 981 tokens in 12.8 s = 76.35 tok/s
                 written: 120 tokens in 9.3 s = 12.96 tok/s
                   expert reads: VRAM 35.9%, RAM 61.3%, SSD 2.9%      11.24 experts a token waited for
never waiting:   prompt: 981 tokens in 13.1 s = 74.87 tok/s
                 written: 120 tokens in 7.4 s = 16.32 tok/s
                   expert reads: VRAM 37.3%, RAM 62.7%               11.8% of picks substituted, 2.98 waited for
```

- The prompt is five times as fast as one token at a time (another run's 63.6 s exact and
  32.9 s never waiting, before the merge, not repeated).
- **The reply after it is slow**, in both modes: 13 and 16 tok/s where a chat runs at 20
  and 29. Two causes, both in the counts above. No expert moved into VRAM during the 981
  positions, so the reply starts with the warm-up's hot set (36% of reads from VRAM
  instead of 60%) and moves two experts a token from there. And the batch read most of
  every layer's experts through 1511 slots of RAM, so RAM ends up holding its last
  layers'. For a coding agent, whose prompts are long and whose replies are short, this
  is the next thing to fix: moves in bulk at the end of a batch, from its own use counts.
- **How much there is to gain, measured afterwards.** Those 13
  and 16 tok/s were first compared with the chats' 24 and 34. That was the wrong yardstick: this reply is a
  slow one however the prompt is read. The same prompt and reply run one token at a time
  (`engine chats M120 W C/sim/long-chat.bin --chats 1 --batch 1 --record ...`): the 120
  reply tokens at 17.3 tok/s exact, with 52% of reads from VRAM and 7.8 experts a token
  waited for. So the batch costs the reply 13.0 against 17.3 exact. By the simulator on
  that recording the reply runs at 12.4 tok/s exact and 17.0 never waiting from the
  warm-up's state, which is what the engine measures after a batch: the batch gives the
  reply nothing. With VRAM and RAM set from the prompt's own use it is 16.2 and 23.0;
  with only one of the two, half way (`results/archive/sim.md` section 6).
- The figures, not repeated: 3846 tokens exact in 52.6 s before the merge;
  gpt-oss-20b prompts at 474 to 538 tok/s through the server; a 94-token prompt on
  gpt-oss-20b in 0.18 s (0.64 before).
- Not checked: `--no-wait K` above 0 and `--wanted 2` with exact prompts; the yardstick
  in the never-wait mode as it now is; prompts longer than 1024 tokens on the merged
  code (they go in pieces, each reading its experts again).

## 12. A read the token waits for goes first

Everything of sections 11 and 12 merged (commit `2c20315`, 2026-11-25, one run each;
`engine chats M120 results/cache/wiki-120b.bin results/cache/chats.bin --chats 3`,
then with `--no-wait 0`):

```
exact
all chats, prompt, in batches of up to 512: 293 tokens in 10.9 s = 26.88 tok/s
all chats, the rest, one token at a time: 1200 tokens in 50.6 s = 23.73 tok/s
  expert reads: VRAM 64.1%, RAM 34.2%, SSD 1.6%
  ms per token: GPU and hand-offs 7.1, SSD 21.6, CPU experts 13.4
all chats: 1493 tokens in 61.5 s = 24.29 tok/s

never waiting
all chats, prompt, in batches of up to 512: 293 tokens in 11.4 s = 25.74 tok/s
all chats, the rest, one token at a time: 1200 tokens in 34.8 s = 34.51 tok/s
  expert reads: VRAM 63.5%, RAM 36.5%, SSD 0.0%
  ms per token: GPU and hand-offs 7.4, SSD 8.6, CPU experts 13.0
  per token: 7.89 substitutes (5.5% of picks), 1.01 experts waited for on their way from the SSD
all chats: 1493 tokens in 46.2 s = 32.35 tok/s
```

The same morning, before these two merges, the same runs gave 19.94 and 29.32 tok/s
(section 10); by then other work on the PC had stopped, which is part of the
difference. The rest of this section is the read line's own measurements.


Merged on 2026-11-25 (`store.rs` only; gates and
pairs repeated). The reads for the SSD's eight threads wait in one line. A read that
`get` starts because the token needs the expert now goes to the front of that line, and
when the engine waits for experts already on their way, their reads that no thread has
taken move to the front. The threads now sleep on a condition and are all woken when
reads arrive (before, they took turns at one lock around a channel).

- **No output changes.** Chat 0 never waiting, before and after: the saved picks and
  tokens are byte-identical (`cmp`). Exact: the same tokens and picks at 494 of 494
  positions. `verify` hashes as before: gpt-oss-20b with the experts on the CPU
  `d8bafb6830d244c0`, gpt-oss-120b with `--still` `9a9fa6ab5cf22dd9`.
- **Exact is 4% faster, never waiting is not.** Chat 0, before and after in one rig job
 : exact 21.38 and 22.32 tok/s, the SSD column 25.6 and 23.6 ms; never
  waiting 28.41 and 28.46, with more experts waited for (1.03 and 1.32 a token). Other
  pairs in both orders: exact 19.81 and 19.88 against 20.67 and 20.61; never
  waiting over three chats 30.74 and 29.17 against 30.24 and 30.06; `--wanted 2` no
  difference.
- **Why the hope of 37 tok/s never waiting was wrong:** that mode's wait is the
  drive being busy with what the mode admits, not the order of the line (section 10).
  Moving one read forward moves another back: experts waited for went up.
- Where the exact gain comes from is not established. The simulator, which knows the
  order of reads but not how threads wake, says the order alone gains nothing exact
  (`results/archive/sim.md` section 5). In a `--still` run of 494 tokens the engine moved 5,431
  reads forward and found 18,670 already in a thread's hands (the count).

## 13. The drive got slower on this file; the engine loses nothing of what it gives

The simulator fits 4.35 GB/s (exact) and 4.0 (never waiting) to the engine's reads, and
rigprobe measured 5.51 on 2026-11-24. Where does the rest go? Measured, and
repeated: the drive's figures, the gates and the load.

```
rigprobe --only model --model M120 --out OUT.json          (and M20)
ssdprobe M120 --secs 3 raw8 win1 lat
KEYHOLE_SSD_LOG=FILE engine chats M120 W C/chats.bin --chats 1 ; python ssdprobe/ssdlog.py FILE
```

| Random reads from the model file, GB/s | One at a time | Three | Eight |
|---|---|---|---|
| gpt-oss-120b, 4.4 MB, 2026-11-24 16:08 (`rig.json`) | 2.98 | 5.51 | 5.51 |
| gpt-oss-120b, 4.4 MB, 2026-11-25 13:00 | 3.00 | 3.56 | 3.59 |
| gpt-oss-120b, 13.2 MB, 2026-11-24 | 4.85 | 5.52 | 5.55 |
| gpt-oss-120b, 13.2 MB, 2026-11-25 | 3.26 | 3.56 | 3.57 |
| gpt-oss-20b, 4.4 MB, 2026-11-25 | 4.02 | 4.77 | 4.74 |
| gpt-oss-20b, 13.2 MB, 2026-11-25 | 4.58 | 5.09 | 5.11 |

- **The drive gives parallel reads of gpt-oss-120b's file a third less than a day
  before**: 3.6 GB/s for 5.5. A read alone is as fast as it was. gpt-oss-20b's file, on
  the same drive in the same minute, reads at 5.1.
- Reads close together are still fast: eight threads within 1 GB of the file get 4.87
  GB/s (two runs alike), across the whole file 3.1 to 3.6. A 4 KB read
  takes a median of 95 to 97 us inside half a GB, 145 across the file (another run, an hour
  earlier: 202 to 210, 90th percentile 548 to 666).
- Not repeated: ruled out are temperature (44 to 48 C, no throttle event in
  the drive's health log), the link (Gen4 x4), other I/O, the power state, fragmentation
  (535 extents, median 73 MB) and the restart of the PC at 11:52. The drive has no memory
  of its own and borrows 40 MiB of the host's; that its map of this file no longer fits
  there is an inference, not something seen.
- **The engine loses about nothing of what the drive gives** (the log of one
  exact chat, 15,465 reads): the drive was busy for 16.55 of 22.8 seconds and gave 4.12
  GB/s while busy; the token waited 12.29 s, and the drive stood idle for about 20 ms of
  that; a finished read reaches the waiting thread in 7 us. Three reads of one expert at
  once run faster on today's drive than a steady line of eight (4.28 GB/s for 3.35 to
  3.57), which is why the engine gets more than rigprobe does.
- Tried on the store at full depth, and without effect (not repeated): the CPU's threads
  busy beside the reads, how much RAM is free, the size of a read. One thing costs: a
  buffered handle held open on the file, 3.09 GB/s for 3.56.

**One fault of ours, at load.** `Model::open` held its buffered handle open while the
store read the experts every start reads. It now closes it first (one line):

| gpt-oss-120b, `verify --still` | Loaded in |
|---|---|
| main before | 21.1 s |
| merged | 18.4 s |

(The pair. Two more: 21.1 to 18.3 and 22.4 to 19.8.) The outputs are the
same: the four hashes of record (`c1c4771a51453915`, `d8bafb6830d244c0`,
`72fc494df6f349db`, `9a9fa6ab5cf22dd9`) and 23 tests. tok/s does not change beyond the
order of the runs (other pairs: exact 22.29 and 22.43, never waiting 28.14 and
27.52).

**What the drive's state is worth**, by the simulator on the three chats recorded that
morning (a first guess, on the engine of that morning):

| All reads together at | Exact | Never waiting |
|---|---|---|
| 3.6 GB/s (rigprobe now) | 18.1 tok/s | 27.3 |
| 4.35 and 4.0 (what the engine got that morning) | 20.5 | 29.7 |
| 5.5 (the drive of 2026-11-24) | 23.5 | 36.7 |

- So the drive as it was a day earlier is worth 15% exact and 24% never waiting. The
  "same build, 8% slower in the morning" of section 10 fits this; whether the drive was
  already slower then was not measured.
- **Open: whether the speed comes back.** Writing the file anew (a copy on the same
  drive, 63 GB) may give the drive a map that fits again. Untested: writing to the drive
  needs a decision.
- New for measuring: `KEYHOLE_SSD_LOG=FILE` makes the store log every read (48 bytes
  each, written at the end). Unset, a read costs three readings of the clock more.

## 14. Experts move during a prompt, so the reply starts warm

Section 11 left the reply after a long prompt slow: a batch moved nothing into VRAM and
left RAM holding the experts of its last layers. Both changed (`batch.rs`,
`tiers::bulk`); the gates run and the pairs repeated.

- **Moves inside the batch, layer by layer.** Once a layer's picks are known for every
  position, the experts the batch picked most that VRAM lacks trade places with the ones
  VRAM holds that it picked least, while the first leads by more than two picks. Packing
  is spread over the CPU's threads (0.4 s for 695 moves; one matrix per task took 8.8 s).
- **Before or after the layer is computed.** If no position picked the expert that
  leaves, or the one that comes leads by more than 25 picks, the move is made first and
  the GPU computes the newcomer for the batch. Otherwise it waits until the layer is
  done, since the CPU would have to read the one that left from the SSD again at once.
- **What RAM keeps.** Each layer's most used experts stay in RAM for what follows (34 a
  layer on gpt-oss-120b); the rest make room as before. What left VRAM after its layer
  is read back in the background, so that the never-wait mode can still pick it.
- Routed exactly only, and `--still` moves nothing. With `--small-ram` VRAM's copy comes
  from the file, as in a step.

```
engine run M120 W C/prompt-batch-981.bin --tokens 120 --ctx 1280 [--no-wait 0]     (both builds in one rig job)
```

| 981-token prompt, then 120 tokens (the pairs, 2026-11-25, 13:45) | Prompt | Reply | Reply's reads from VRAM |
|---|---|---|---|
| exact, main before | 13.7 s | 8.97 tok/s | 36.3% |
| exact, merged | 13.3 s | **11.98** | 55.4% |
| never waiting, main before | 13.1 s | 14.89 tok/s, 11.8% substitutes | 37.3% |
| never waiting, merged | 10.6 s | **26.79**, 6.7% substitutes | 61.6% |

- **The reply is 1.34 times as fast exact and 1.80 times never waiting**, and never
  waiting it strays less (substitutes nearly halved). The counts are another run's to the
  digit; its pairs an hour or two earlier, when the SSD made a token wait less: exact 13.3 s and
  13.38 tok/s to 9.5 s and 17.01; never waiting 13.2 s and 17.01 to 9.8 s and 29.27.
- **These tok/s are low for both builds**: in that hour an exact reply token waited
  81 ms for the SSD where main's build waited 46 that morning, with rigprobe's figure for the
  drive unchanged at 3.6 GB/s (other work was running on the PC). Only the
  comparison inside one job counts. The targets set from the simulator (16 exact, 22
  never waiting) were met in the earlier hour and not in the later exact pair.
- On a short prompt the prompt costs more and the reply less: chat 0 (94 tokens, then
  400), another run: exact 3.3 s and 18.7 s before, 4.6 s and 17.6 s after; never
  waiting 3.9 and 14.6 before, 5.0 and 13.3 after. The whole chat is level.
- Outputs: exact is exact (the four hashes of record; `verify --batch 8` with experts
  moving gives `6b5c4b15c05e219c` with every pick the same, one run); never waiting
  repeats byte for byte (one check); with `--small-ram` the hashes `8d2d1f180958e4e8`
  and `487533a5f8b94dec` with and without `--batch 8`, and a chat with moves in its
  batch saved twice is identical. 30 tests.
- Not checked: three chats; prompts over 1024 tokens, which go in pieces; `engine serve`;
  how long `answer` takes to put VRAM back between prompts, now that a long prompt moves
  up to 700 experts; other values of the 25 and the 34.

## 15. A context of 16,384, at no cost while never waiting

A coding session needs a long context, and every position cost 147 KB of VRAM (keys and
values of all 36 layers). That is halved, and what a long context costs measured; the
gates run and the checks marked so repeated.

- **The sliding layers keep only their window.** The even layers attend to the last 128
  positions; they now keep a ring of 128 plus a batch's 1,023 positions and not the
  whole context. No output bit changes.
- **Going back further than the ring.** The server keeps the start a conversation shares
  with the last request (`rewind`), and the chat template drops earlier reasoning once an
  answer follows, so it goes back over a whole turn after every answer. Every 1,024
  positions the sliding layers' window is copied to RAM (9.4 MB on gpt-oss-120b, 150 MB
  at 16,384); `rewind` goes back to the last such window and the caller runs the rest
  again.
- `code.sh` now runs with `ctx=16384`.

```
engine run M120 W --ask "Why is the sky blue? Answer in one paragraph." --date 2026-11-25 --reasoning low --tokens 150 --ctx N [--no-wait 0]
engine chats M20 C/wiki-20b.bin C/context/long-wiki.bin --chats 1 --ram-gb 1 --save OUT.bin --rewind 7000 ; python lab/same.py OUT.bin C/context/wiki-ref.bin
engine kernels M20
```

| gpt-oss-120b, `--ctx` (the table, one run each, each mode's rows in one job) | Keys and values in VRAM, before and now | Experts in VRAM, exact | Never waiting | tok/s written, exact and never waiting | Attention at the end of the context, a token and a prompt position |
|---|---|---|---|---|---|
| 4,096 | 0.60 and 0.39 GB | 948 | 852 | 18.2 and 24.3 | 2.0 ms and 4.3 ms |
| 16,384 | 2.42 and 1.29 GB | 879 | 852, the same output | 17.6 and 25.6 | 6.6 ms and 31 ms |
| 32,768 | 4.83 and 2.50 GB | 787 | 787, the output changes | 16.6 and 21.7 | 15.0 ms and 75 ms |

- **The repeat, never waiting, one job:** at 4,096 and at 16,384 the same 852
  experts in VRAM, VRAM use 13.90 and 14.81 GB, the same text and the same counts
  (substitutes 6.3%), 25.2 and 23.7 tok/s written (one run each).
- **Right past position 4,096**, where nothing had been checked before: 8,192 tokens of
  Wikipedia on gpt-oss-20b against the lab's reference, the run: the same most
  likely token at 99.99% of positions, the picks the same but at 2 positions (the first at
  4,709). A second sequence (7,689 tokens of chats): 99.97%, 9 positions past
  4,096. Main's build with full storage gives the same files, so the ring adds nothing;
  the differences are the engine's against torch, single flips in one layer.
- **Going back works:** rewound to position 7,000 the engine went back to 6,144 and ran
  2,048 positions again, all 2,048 the same to the bit.
- Gates: 31 tests; the hashes of record on gpt-oss-20b and on gpt-oss-120b `--still`,
  with and without batches. With experts moving the 120b hash was `a6000d5bb146f96a`
  with 997 experts in VRAM (of record: `72fc494df6f349db` with 996): the hot set is sized
  from what VRAM has free at load, and one expert more changes the last bits, not a pick.
  Claude Code through `code.sh` at 16,384 on gpt-oss-20b read the file and answered.
- **What stops 32,768 is the speed of attention, not memory.** One workgroup of threads
  per head: at 32,768 positions a token's attention takes 15 ms and a prompt position 75
  ms (a token costs 32 to 46 ms otherwise, a prompt position 13). A batch reads every key
  three times and shares nothing: 8,192 tokens of prompt ran at 151 tok/s where short
  prompts run at 500 on gpt-oss-20b. A split attention was tried (9 to 20 times faster in
  a batch) and taken out again: it made one token slower and a batch differ from a step
  in the last bits.
- Not checked: gpt-oss-120b at long positions (only a large `--ctx` with short chats); a
  window restored through the server itself; an interactive session.

## Limits of this version

- Windows only (unbuffered file reads, `VirtualLock`).
- A chat for a person (`engine chat`) and OpenAI's chat-completions API for programs
  (`engine serve`), with tools, and Anthropic's Messages API beside it for Claude Code
  (`results/clients.md`). No images, one request at a time, a context of 4096 tokens
  unless `--ctx` says more (`code.sh`: 16,384; section 15).
- Sampling in `engine chat` only; the other commands take the most likely token.
- Prompts go through in batches of up to 1024 tokens (section 11), and experts move into
  VRAM during them (section 14). The reply after a long prompt is still slower than a
  chat's: its first 120 tokens ran at 12 tok/s exact and 27 never waiting on the slow
  drive of the afternoon of 2026-11-25.
- Attention gives a head one workgroup of 256 threads: timed up to 32,768 positions,
  where it takes 15 ms a token and 75 ms a prompt position (section 15).
- The VRAM hot set starts from a recorded trace and follows use, two experts a token
  (section 9).
- The hand-off uses Vulkan events that the CPU sets while the GPU waits inside submitted
  work. Tested on this card and driver only.
- Exact mode waits for an expert that is not in memory. The never-wait mode (section 6)
  does not, and changes the output.
