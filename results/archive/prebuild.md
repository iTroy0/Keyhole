# Five checks before building the engine

Status: the engine no longer runs gpt-oss (gpt-oss-20b, gpt-oss-120b) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone.

**Status:** five checks run on 2026-11-24, before the engine was built, each to settle one design choice (waiting for the SSD or not, a fixed hot set in VRAM, a separate prompt path, the memory the PC really has, wgpu), all on gpt-oss-120b. Its closing section gives the predicted speed, and what the engine then measured is in [engine.md](engine.md). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Run 2026-11-24, each to settle one design choice. gpt-oss-120b on this PC throughout.
Simulation output: `results/archive/tiers-120b-chat.txt`. Quality run output: `results/archive/missing-120b.txt`.

## 1. Wait for the SSD, or never wait? Waiting is the default; not waiting costs real quality

```
.venv-rocm\Scripts\python lab/missing.py
```

An LRU cache over VRAM + RAM (2376 experts, 51.6% of the pool) misses 6.1% of expert reads.
The model was rerun treating exactly those reads differently, and compared with exact
inference in the same implementation: 7189 positions of 15 chats.

| What happens on a miss | Reads skipped | KL from exact | Same top token |
|---|---|---|---|
| exact, run twice | 0 | 0.0000 | 100% |
| drop: skip the missed expert | 6.2% | 0.143 | 89.2% |
| drop, rescale the other weights to sum to 1 | 6.3% | 0.146 | 89.1% |
| swap: the router takes its best 4 among experts in memory | 0 | 0.119 | 89.9% |
| random: skip as many reads, chosen at random | 6.1% | 0.111 | 89.3% |
| **gpt-oss-20b, the control that fits in VRAM** | | **0.754** | **69.0%** |

- Not waiting changes the output for real: KL 0.12 to 0.15 is 6 to 7 times the 0.02 gap
  between correct implementations (`results/archive/reference.md`), and the top token changes at
  one position in ten.
- By the Rule 2 bar it still passes: 120b with any of these is 5 to 6 times closer to
  exact 120b than 20b is. That bar is distance from exact 120b, not a task score.
- A missed expert is not cheaper to lose than any other: random skipping costs less (0.111)
  than skipping the misses (0.143). Cold experts are the ones a new topic needs.
- Swap is the best of the three. Prior art for it was not checked (the lookup failed), so
  it is not ours to call new.
- What not waiting buys: the SSD term is 24.9 of 68.3 ms per token, so about 23 tok/s
  instead of 14.6.
- Exact inference is reproducible here: the second run matches to 4 decimals. The 0.02
  noise is between implementations, not between runs.

Perplexity is not reported: the text was written by gpt-oss-20b, which scores 4.3 on its
own words against 7.9 for exact 120b, so it does not measure quality here.

**Decision.** Build exact first: a miss blocks. Make the loader asynchronous from the
start, with one decision point per layer (wait, or swap), so a time budget can be added
without rework. Not waiting stays off until there is a task-level quality check.

## 2. VRAM: a fixed hot set first

```
.venv\Scripts\python lab/tiersim.py M120 results/archive/traces/chat20b-on-120b.npz results/archive/traces/wiki-120b.npz --shares 0.5 --vram-gb 11.3
```

| VRAM policy | Reads from VRAM | Moves, ms per token | tok/s |
|---|---|---|---|
| Fixed hot set, CPU computes the rest | 30% | 0 | 14.6 |
| Upload on every use | 72% | (in the use) | 12.2 |
| Move up at the 2nd use in RAM | 71% | 26.2 | 11.8 |
| Move up at the 8th use | 65% | 5.6 | 15.3 |
| Move up at the 32nd use | 55% | 0.9 | 15.9 |

Eager promotion loses to a fixed hot set. Slow promotion gains 8% (15% with a GPU kernel
at llama.cpp's speed). **Decision:** fixed hot set in version 1; slow promotion later.
Assumed, not measured: moving an expert back down from VRAM costs the same as an upload.

## 3. Prompts need their own path

Same command, last block. Every token of a prompt passes a layer together, so a prompt
costs the set of experts it touches:

| Prompt | Experts touched | Not in fast memory | SSD time at best |
|---|---|---|---|
| first 32 tokens | 1582, 34% of the pool | 7.9 GB | 1.4 s |
| first 128 tokens | 2927, 64% | 15.2 GB | 2.7 s |
| whole chat, 480 tokens | 3597, 78% | 19.8 GB | 3.6 s |

llama.cpp takes about 30 s for a 90-token prompt (`results/archive/baselines.md`). **Decision:**
version 1 has a batch path for prompts: layer by layer, reading the missing experts of the
layer in bulk. This is where an engine of our own beats llama.cpp by the widest margin.

## 4. The memory is really there, a little less VRAM than assumed

```
.venv-rocm\Scripts\python lab/archive/memfit.py 20 13.2
.venv-rocm\Scripts\python lab/archive/memfit.py 20 14.3
```

- 20 GB of RAM locked (lock granted, no admin rights) with 13.2 GB of VRAM filled at the
  same time: 13.5 GB dedicated, 0.01 to 0.08 GB shared, 6.2 GB of RAM left. Fits.
- 14.3 GB of VRAM: dedicated stops at 13.6 GB and 1.0 GB spills into shared memory.

**Decision:** budget 13.5 GB of VRAM in all: 1.7 GB fixed weights, about 0.5 GB for the
KV cache and buffers, 11.3 GB of experts (the simulation above uses 11.3). RAM: 20 GB,
locked.

## 5. wgpu stays

```
cargo run --release --manifest-path rigprobe/Cargo.toml -- --only gpu
```

One GPU-to-CPU hand-off of a hidden state (2880 floats): 65 us through wgpu, 59 us through
raw Vulkan on the same device. With a small compute job in front: 203 us. **Decision:**
wgpu, as the spec prefers; raw Vulkan would save 6 us per layer. The simulation charges
203 us per layer, 7.3 ms per token.

## The engine these checks describe

- VRAM (13.5 GB): fixed weights, KV cache, a fixed hot set of about 850 experts.
- RAM (20 GB, locked): an LRU cache of about 1500 experts, computed on the CPU with our
  MXFP4 kernel.
- SSD: whole experts read straight from the GGUF, three parallel reads each, no repacking.
- A miss blocks (exact). The wait-or-swap decision point exists but is off.
- Prompts: a separate batch path.
- Predicted: about 14.6 tok/s exact, about 23 tok/s if misses never block.

Since measured (`results/archive/engine.md`): 11.0 tok/s exact on the first three chats. The
prediction had the GPU side's total right and the CPU and SSD sides too low.
