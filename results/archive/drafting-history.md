# Drafts: the head's, and those copied from the context: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [drafting.md](../drafting.md).

## Qwen3.8-Flash-Next's multi-token-prediction head

### 4. How llama.cpp uses it

`llama-server -m MODEL -md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp`
(`common_speculative_types_from_gguf` also detects it: a file whose last block has
`nextn.eh_proj`). The head is loaded as a second model with a context of type MTP
(`LLAMA_CONTEXT_TYPE_MTP`, which builds only `graph_mtp`); the main model's context is told to
keep `h_nextn`, its residual after layer 47 at every position of a batch. One pass, greedy:

1. **Draft** k tokens as in §3 (k = `--spec-draft-n-max`, default 3; the server cuts it to
   what is left of the reply). Each step takes the best of the head's top 10 (a top-k sampler
   of 10); with `--spec-draft-p-min P` (default 0) drafting stops when that token's
   probability over the top 10 is below P. Each step is a pass of the head over one position:
   its 58 MB of fixed weights, 10 of its experts (27.6 MB) and its 357.6 MB output matrix.
   The draft's cache entries are removed again afterwards.
2. **Verify** in one batch of k + 1 positions through the main model: [t_{p₀}, d₁, …, d_k] at
   p₀ … p₀ + k. Not k + 1 passes: one pass over a batch, as a prompt is run. Its logits at
   p₀ + i − 1 check d_i: the main model samples its own token there (argmax at temperature 0)
   and d_i is accepted while the two are equal (`common_sampler_sample_and_accept_n`); the
   first mismatch's own token, or the token after d_k when all are accepted, ends the pass.
   With `--spec-draft-sampling probabilistic` the draft is sampled and checked by rejection
   sampling against the head's top-10 distribution instead; not used here.
3. **Catch up** the head on the batch: its k + 1 positions with the main model's h shifted by
   one (§3). The head's next draft starts from h at the last accepted position.
4. **Roll back** what was rejected. Attention caches drop the positions. The 36 recurrent
   layers cannot drop a position, so the main context keeps n_rs_seq = k extra copies of every
   recurrent layer's state (`need_n_rs_seq()` returns `draft.n_max` for MTP): a batch writes
   the state after each of its last k + 1 positions, and rolling back r positions reads copy r
   (`build_rs` in `src/llama-graph.cpp`, tag `TAG_RECURRENT_ROLLBACK_SPLITS`; qwen4exp is in
   `llm_arch_supports_rs_rollback`). A draft longer than n_rs_seq falls back to a full copy of
   the state, taken before the batch and restored after it (`spec_ckpt`).

A pass writes 1 + a tokens, a = 0 … k accepted drafts. llama.cpp reports the mean of 1 + a as
"mean len" and the share of passes that accepted at least i drafts as "acc per pos".

**Is the output the main model's?** By construction, at temperature 0 every token written is
the main model's argmax given the tokens before it; with sampling (greedy drafts, the default)
every token is a sample of the main model's distribution. What differs is arithmetic: the
verify batch runs the main model over k + 1 positions at once, and llama.cpp's batched
products round differently from one position at a time. On this model, which amplifies
rounding (model §14), that flipped a near tie in one of three requests (§6). The engine's
rule for batches is the same numbers to the bit as one token at a time (`results/README.md`; first built for
gpt-oss, which the engine no longer runs); if this model's batches keep it, the head's output there is exactly the plain
output.

### 5. The DFlash draft, and how it differs

The model's repository also offers `dflash-Qwen3.8-Flash-Next-Q4_0.gguf` (350,635,552 bytes,
downloaded for this work; ggml-org's page calls it "a DFlash2 draft sidecar", from
`incoai/Qwen3.8-Flash-Next-DFlash2`). Its header (`general.size_label` 603M, 81 tensors,
339,686,400 bytes of weights) and llama.cpp's `src/models/dflash.cpp`, `dflash2.cpp` and the
DFlash drivers of `common/speculative.cpp` say what it is:

- **A separate small dense model, not a layer of the main one:** 5 layers of width 2,560 (32
  query heads and 8 key-value heads of 128, a SwiGLU feed-forward of 7,680), all Q4_0, with
  attention that is **not causal** inside a block and a window of 2,048. No embedding and no
  output matrix of its own: it uses the main model's (Q8_0, 675 MB each), through the main
  context.
- **What it reads:** the main model's input to layers 6, 16, 26, 36 and 46 at every position,
  the four streams averaged (`hc_stream_mean` in `qwen4exp.cpp`), concatenated (12,800
  numbers) and projected by its `fc` [12800 → 2560] into its own cache, one entry per position
  the main model ran (the "injection"). The MTP head reads one state, the residual after the
  last layer, unaveraged.
- **How it drafts:** one pass over a block of 8 positions, [t_{p₀}, mask, …, mask] at p₀ …
  p₀ + 7, gives logits at the 7 masked positions at once (`dflash.block_size` 8: at most 7
  drafts; `--spec-draft-n-max` is clamped to it). DFlash 2 adds a two-tap dynamic convolution
  around each sublayer and a *candidate selector*: the 16 best tokens of each position and a
  score for every pair of neighbours (`selector_predecessor`, `selector_successor`: rank-256
  tables over the vocabulary), walked greedily on the CPU for the most coherent path
  (`build_dflash2_selector`).
- **What a draft costs:** one pass of a 340 MB dense model over 8 positions and one read of
  the 675 MB output matrix for all of them, against k passes of the MTP head (58 MB, 10 of 512
  experts and a 358 MB output matrix each). Verification is the same: one batch of k + 1
  positions through the main model.

So DFlash makes long drafts cheap. That is the right trade where a draft's cost is the
problem. Here the problem is the verify batch, whose experts grow with its length (§8); a
longer draft is worth it only if it is accepted far enough.

### 6. Measured with llama.cpp

Three chat requests, each rendered by the model's own template with thinking off
(`lab/qwen4_mtp_llama.py`, which holds them): **prose** ("one paragraph, about 150 words, on
why lighthouses were built where they were", 34 prompt tokens), **code** (a Python
`merge_intervals` with a docstring and a test, 43 tokens), **tool** (two tools, `read_file`
and `run_command`, and "What does the main function in src/main.rs do?", 360 tokens; the
reply is the call). Temperature 0, 48 tokens written (tool: until the call ends, 27). One rig
job per server; the server's log at verbosity 5 holds every draft with its three best
candidates, and `lab/qwen4_mtp_llama.py drafts` lines them up with the reply (its counts equal
llama.cpp's own in every run).

**The big model.** Flags common to both: `-m Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
-ngl 99 --cpu-moe -c 4096 -t 8 -fit off -np 1 --jinja` (the dense part on the GPU, every
expert on the CPU from the page cache, as for the reference runs of model §14). With the head:
`-md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 -ngld 99`
(the whole head on the GPU).

```
PY=$PYCPU bash lab/qwen4-mtp.sh flash-none-pc-a prose,code 48 none        # one rig job each
PY=$PYCPU bash lab/qwen4-mtp.sh flash-mtp3-pc-a prose,code 48 mtp 3
PY=$PYCPU bash lab/qwen4-mtp.sh flash-mtp3-tool-a tool 64 mtp 3
PY=$PYCPU bash lab/qwen4-mtp.sh flash-none-tool-a tool 64 none
```

| request | passes | drafted | accepted | at least 1, 2, 3 accepted | tokens a pass | tok/s without the head | tok/s with it | the same reply |
|---|---|---|---|---|---|---|---|---|
| prose | 19 | 56 | 27 | 0.737, 0.368, 0.316 | **2.42** | 3.97, 4.16 | 3.80, 3.80 | no, from token 7 on |
| code | 13 | 37 | 34 | 1.000, 0.846, 0.769 | **3.62** | 4.08, 4.51 | 7.06, 7.14 | yes, 48 of 48 |
| tool | 7 | 21 | 19 | 1.000, 0.857, 0.857 | **3.71** | 4.62 | 4.56 | yes, 27 of 27 |

(2026-11-25, with other work on the PC; tok/s is llama.cpp's `predicted_per_second` of the
reply. Prose and code ran twice each way, without then with the head and then with then
without (`-a`, `-b`); the drafts and acceptances were identical in both runs with the head,
token for token. "At least i accepted" is llama.cpp's "acc per pos": the share of passes
whose first i drafts were all accepted.)

- **Code: 1.6 to 1.7 times the speed (1.73 and 1.58 in the two paired runs). Prose: 0.96
  and 0.91, slower. The tool call: the same** (7 passes only, 27 tokens). The head drafts code and the call's syntax well
  (every first draft accepted) and prose poorly (one pass in three accepted nothing).
- **A pass costs 2.2 to 2.5 times a token here.** Code: 3.62 tokens a pass at 7.1 tok/s is
  0.51 s a pass, against 0.23 s a token without the head; prose: 0.64 s against 0.25 s. With
  every expert on the CPU, a pass of 4 positions reads the experts all 4 positions picked, and
  those overlap only in part: our exact model's picks say 4 consecutive positions pick 2.69
  times the distinct experts of one (§8). So the speed-up is about tokens a pass divided by
  that, not by 1: 3.62 / 2.2 = 1.6 for code, 2.42 / 2.5 = 0.97 for prose. This is the effect
  the MoE papers of `docs/prior-art.md` measure ("verification time by 2-3x").
- **The reply with the head is not always the reply without it.** Prose parted at reply token
  7 ("critical" without, "the" with), the same on both runs with the head; llama.cpp's
  verify batch rounds differently from one position at a time, and the token was a near tie
  (our exact model: 0.09 nats between the two, for "critical", §7). Each setting repeats
  itself token for token (two runs each, with and without), and the prose reply is one of
  three texts depending on the shape of the verify batches (DFlash 2 below wrote the head's
  with 7 drafts and a third one with 3). Code and the tool call came out the same in every
  setting. All are greedy text of the model within llama.cpp's arithmetic.

**The control, Qwen3.8-27B all in VRAM, with its own head** (a model the engine no longer runs; Rule 2's control,
`results/drafting.md`). Its head is unsloth's `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` from the 27B's
repository (1,369,590,656 bytes, the size the repository gives; downloaded for this work; 18
tensors: one dense layer of width 5,120 with a feed-forward of 17,408 at Q4_K and Q6_K,
`eh_proj` [10240 → 5120], its own copies of the embedding and the output matrix at Q3_K).
Flags: `-m Qwen3.8-27B-UD-Q3_K_XL.gguf -ngl 99 -c 4096 -fit off -np 1 --jinja`, with the head
`-md MTP/mtp-Qwen3.8-27B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 -ngld 99`. 128
tokens a request; one rig job each.

```
PY=$PYCPU bash lab/archive/qwen27-mtp.sh q27-none prose,code,tool 128 none
PY=$PYCPU bash lab/archive/qwen27-mtp.sh q27-mtp3 prose,code,tool 128 mtp 3
```

| request | passes | at least 1, 2, 3 accepted | tokens a pass | tok/s without | with | the same reply |
|---|---|---|---|---|---|---|
| prose | 60 | 0.633, 0.317, 0.167 | 2.12 | 31.1 | 38.1 (1.23×) | no, from token 14 on |
| code | 36 | 0.917, 0.806, 0.778 | 3.50 | 31.0 | **61.6 (1.98×)** | yes |
| tool | 7 | 1.000, 0.857, 0.857 | 3.71 | 31.0 | 64.4 (2.08×) | yes |

The control's head accepts about what the big model's does (slightly less on prose), and
there it nearly doubles the speed of code: in VRAM a pass of 4 positions costs little more
than one (3.50 tokens a pass at 1.98×: a pass is 1.77 times a token). **Rule 2's bar for code
is about 60 tok/s, not 31**, once the control is given its own head.

**The DFlash 2 draft on the big model**, the same flags as the head's runs with `-md
dflash-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-dflash --spec-draft-n-max N -ngld 99`
(llama.cpp picks its DFlash 2 driver from the file). Its driver logs no candidates, so the
counts are llama.cpp's own:

```
PY=$PYCPU bash lab/qwen4-mtp.sh flash-dflash7-pc prose,code 48 dflash 7
PY=$PYCPU bash lab/qwen4-mtp.sh flash-dflash3-pc prose,code 48 dflash 3
```

| request, drafts | at least 1, 2, … accepted | tokens a pass | tok/s | the head's, 3 drafts |
|---|---|---|---|---|
| prose, 7 | 0.714, 0.286, 0.143, 0.048, 0, 0, 0 | 2.19 | **2.02** | 2.42 at 3.80 |
| code, 7 | 0.889, 0.778, 0.667, 0.556, 0.444, 0.444, 0.333 | **5.11** | 4.29 | 3.62 at 7.06 to 7.14 |
| prose, 3 | 0.636, 0.318, 0.136 | 2.09 | 3.75 | 2.42 at 3.80 |
| code, 3 | 0.923, 0.846, 0.769 | 3.54 | 4.92 | 3.62 at 7.06 to 7.14 |

(Without a draft: prose 3.97 and 4.16, code 4.08 and 4.51. One run each with DFlash 2.)

- Over the first three positions the MTP head drafts as well as DFlash 2 or better, on both
  requests.
- DFlash 2 reaches further on code (5.11 tokens a pass with 7 drafts), and on this PC that
  buys nothing: a pass of 8 positions reads 4.3 times the experts of one (§8), so code ran at
  the speed it runs without a draft, and prose at half of it.
- With 3 drafts DFlash 2 made as many tokens a pass on code as the head (3.54 against 3.62)
  and ran 30% slower (4.92 against 7.06 and 7.14). Drafting itself is not the cause (llama.cpp
  counts 4.3 ms a draft for DFlash 2, 5.4 ms for the head); what is, was not found. One run.

The figures others report for the head, 1.3 to 1.7 times and "an accept length of 1.78",
fit what was measured here: 1.6 to 1.7 times on code in llama.cpp, and 1.78 tokens a pass
with one draft on prose on our exact model (§7). Whether they turn into speed depends on what
a pass of several positions costs, which is the subject of §8.

### 8. What it would buy in our engine, and what it would take

*History (2026-11-25): the plan, priced before the head was built; the head is in the engine since, and what it does today is in "What holds today" at the top of this page.*

**Where a token's time goes now** (`results/drafting.md`, the run of stages 2 and 3, exact):
57 ms, 17.3 tok/s: GPU and hand-offs G = 15.4 ms (8.4 of it the fixed 4.61 GB at 488 GB/s),
CPU experts C = 17.8 ms (311 experts of RAM), SSD S = 23.8 ms (31 experts read and waited
for). 41.6 of the 57 ms are the token's own experts.

**What a verify batch of w = k + 1 positions costs.** The fixed weights are read once for
the batch; the experts are read once per distinct expert. How many distinct experts w
consecutive positions pick, per layer, from the picks of our exact model on three prompts
(the prose, code and question prompts of model §14: 150 positions, 48 layers, every window
of w consecutive positions; `lab/qwen4_mtp.py share`):

| positions w | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| distinct experts a layer | 10 | 16.5 | 21.9 | 26.9 | 35.5 | 43.1 |
| m(w), against one position | 1 | 1.649 | 2.192 | 2.686 | 3.552 | 4.314 |

```
PY=$PYCPU; bash "$MAIN/rig.sh" qwen-mtp 60 $PY -I lab/qwen4_mtp.py share $C/qwen-ref/prose-exact $C/qwen-ref/code-exact $C/qwen-ref/qa-exact
```

So a pass of 4 positions reads 2.7 times the experts of one, and the experts are 73% of a
token. The model of a pass, in exact mode:

```
T(k) = G + g·k + (C + S)·m(k+1) + H(k)
       g    = the GPU's extra time per extra position: the recurrent state's update (113 MB read
              and written) and its snapshot (118 MB, below), attention, the mixers; not measured
              (no batches yet): 1 ms taken, 2 ms as a check
       H(k) = the head: k draft steps of about 1.5 ms each (58 MB of fixed weights, a 358 MB
              output matrix, 10 experts and some 20 dispatches) and a catch-up batch, 0.5 ms
E(k) = 1 + (share of passes with at least 1 accepted) + … + (… at least k)
speed = E(k) / T(k)
```

It assumes the extra positions' experts are found in the tiers in the same shares as one
position's, and that the CPU and the SSD take time by the expert, not by the position (a CPU
expert serves the batch's positions from one read; the SSD reads a layer's misses one after
the other, which is the pessimistic case: in parallel, 10 take 4.5 ms against 0.65 for one,
which would shave 5 to 10% of S·m). One position alone: 1000 / 57 = 17.5 tok/s.

The parts of T(k), in ms:

| k drafts | GPU 15.4 + g·k | experts 41.6 · m(k+1) | head H(k) | T(k) |
|---|---|---|---|---|
| 1 | 16.4 | 68.6 | 2.0 | 87.0 |
| 2 | 17.4 | 91.2 | 3.5 | 112.1 |
| 3 | 18.4 | 111.7 | 5.0 | 135.1 |

With our exact model's acceptance (§7):

| | k | tokens a pass E(k) | T(k) | tok/s | against 17.5 | with g = 2 ms and 2.5 ms a step |
|---|---|---|---|---|---|---|
| prose | 1 | 1.766 | 87.0 | 20.3 | +16% | 19.7 |
| prose | 2 | 2.226 | 112.1 | 19.9 | +13% | 19.1 |
| prose | 3 | 2.547 | 135.1 | 18.8 | +7% | 18.0 |
| code | 1 | 2.000 | 87.0 | 23.0 | +31% | 22.3 |
| code | 2 | 2.957 | 112.1 | 26.4 | +50% | 25.4 |
| code | 3 | 3.825 | 135.1 | 28.3 | +61% | 27.0 |

(e.g. code, k = 3: E = 1 + 1.000 + 1.000·0.957 + 1.000·0.957·0.907 = 3.825; T = 15.4 + 3 +
41.6 · 2.686 + 5.0 = 135.1 ms; 1000 · 3.825 / 135.1 = 28.3 tok/s.)

- **It gains little on prose and a good deal on code, in exact mode: 19 to 20 tok/s on prose
  (+7 to +16%), 23 to 28 on code (+31 to +61%), from 17.5.** Not llama.cpp's 1.6 to 1.7 on
  code nor the 27B's 2, because 73% of our token is its own experts, and a pass of k + 1
  positions reads m(k+1) times them: what an accepted token saves is the GPU's 15.4 ms and the
  experts it shares with its neighbours in the batch (a third, for 4 positions), nothing
  more. The best k is 1 on prose and 3 (or more) on code; the head's confidence (§7) can
  choose it pass by pass, as Cascade does (`docs/prior-art.md`).
- A session of agentic coding is mostly the model's thinking, which is prose-like: half
  prose at k = 1 and half code at k = 3 gives 2 / (1/20.3 + 1/28.3) = 23.6 tok/s, +35%.
- **Never waiting for the SSD** (`--no-wait 0`, built for gpt-oss and not yet for this model when this was
  written; the default mode has had it for this model since, with the head; not exact): without S, a token is 33.2 ms (30.1 tok/s), and the head would give 36 to 37
  tok/s on prose and 42 to 54 on code by the same arithmetic. The SSD is the part that a
  longer verify batch multiplies most; without it the head is worth more.
- **What shrinks C or S raises the head's gain**, since T(k) multiplies them by m(k+1) and
  the plain token does not. `results/drafting.md` (main, "What each tier policy would serve")
  counts that moving the prompt's experts into VRAM would cut the CPU's part by about 40%;
  with C = 10.7 ms the same arithmetic gives code at k = 3 32.9 tok/s against 20.0 plain,
  +64%. (Its count for 8 tokens read together, 44 experts a layer, is this table's 43.1.)
- **Rule 2.** Even at 28 tok/s on code, the big model with its head stays below the control
  without one (31.0), and the control with its own head writes code at 61.6 (§6). The head
  does not change the verdict; it raises the bar.

**With main's numbers of 2026-11-25, evening** (`results/placement.md`: "24 GB of RAM", "Prompts in
batches"). A written token after the code prompt, 24 GB of RAM for experts: GPU 21 ms, of it
F = 12.0 ms without experts (measured, `results/drafting.md`) and V = 9 ms of experts in VRAM at 25 us
each; CPU experts C = 9; SSD S = 17 exact, 1 never waiting. 47 ms exact (21.3 tok/s; the
lead measured 21.1), 31 ms never waiting (32.3; measured 31.7). A pass of k drafts:

```
T(k) = F + g·k + (V + C + S)·m(k+1) + H(k)          g = 1 ms, H(k) = 1.5·k + 0.5 ms, as above
     + 24 ms a batch call, today (48 round trips to the CPU; to be removed before the head)
```

Two lines a mode: as today, the hand-offs removed; and an expert in VRAM at its kernel's 7
us (V = 2.5 ms), the cut in work. Tokens a pass from §7's α for fixed k; for the rule of §12
(draft while the product of the head's p is at least 0.7), the walk along the two texts.

| tok/s | plain | prose, k = 1, 2, 3 | prose, the rule | code, k = 1, 2, 3 | code, the rule | T(1), T(2), T(3) ms | draft 1, 2, 3 pays above |
|---|---|---|---|---|---|---|---|
| exact | 21.3 | 24.3, 23.6, 22.3 | **26.8** | 27.5, 31.4, 33.5 | **33.0** | 72.7, 94.2, 114.0 | 0.55, 0.59, 0.63 |
| exact, an expert in VRAM at 7 us | 24.7 | 28.5, 27.8, 26.4 | **31.4** | 32.2, 37.0, 39.6 | **38.9** | 62.0, 80.0, 96.6 | 0.53, 0.58, 0.62 |
| never waiting | 32.3 | 38.1, 37.6, 35.9 | **41.9** | 43.2, 50.0, 53.8 | **52.8** | 46.3, 59.1, 71.0 | 0.49, 0.55, 0.60 |
| never waiting, an expert in VRAM at 7 us | 40.8 | 49.5, 49.5, 47.5 | **54.3** | 56.1, 65.8, 71.3 | **69.7** | 35.6, 44.9, 53.6 | 0.45, 0.52, 0.58 |

(e.g. exact, code, k = 3: X = V + C + S = 35 ms; T = 12.0 + 3 + 35 · 2.686 + 5.0 = 114.0 ms;
E = 3.825; 1000 · 3.825 / 114.0 = 33.5 tok/s.)

```
python -I lab/qwen4_mtp_check.py speed $C/qwen-mtp/mtp-check-prose.bin $C/qwen-mtp/mtp-check-code.bin [24]   # numpy only; 24: with today's hand-offs
```

- **When a draft stops paying.** The first draft pays while its acceptance exceeds the time it
  adds over a plain token's: (T(1) − T(0)) / T(0) = 0.55 exact, 0.49 never waiting. A further
  draft pays while the chance that it and all before it are accepted exceeds the time it adds
  over what a written token costs in the pass so far: 0.59 and 0.63 exact, 0.55 and 0.60 never
  waiting (taking the drafts before it as accepted). Prose's first draft clears it (α₁ 0.77);
  its third (0.77 · 0.60 · 0.70 = 0.32) does not, which is why prose is slower at k = 3 than at
  1 and why the rule drafts nothing at 12 of prose's 26 passes.
- **With today's 24 ms a batch call**, paid once a pass: one draft alone never pays (it would
  need an acceptance of 1.06 exact, 1.27 never waiting), and prose gains almost nothing (the
  rule: 22.6 exact against 21.3, 32.4 never waiting against 32.3). Code's three drafts still
  pay (27.7 exact, 40.2 never waiting), but their gain over the plain token is a half and a
  third of what it is without the hand-offs (33.5 and 53.8).
- **Rule 2.** Never waiting, the big model with its head passes the control with its head on
  prose (41.9, and 54.3 at 7 us, against 37.9) and on code once an expert in VRAM costs its
  kernel's time (69.7 against 61.7). Exact reaches it on neither.

**What the engine must have first.**

1. **Batches with an output at every position** (in work: prompt batches, `engine/src/qwen4.rs`):
   logits at each of the k + 1 positions and the residual after layer 47 at each (the head's
   input). A verify batch is small and comes every pass, so what a batch costs beyond its
   weights (dispatches, the mixers' shapes) counts more than for a prompt.
2. **Taking back what was rejected.** The attention caches and the indexer's keys only drop
   positions. The 36 recurrent layers' state (118 MB: S 113.2 MB, conv 4.4 MB; model §11) and
   the n-gram layer's (the last two tokens and nine c vectors, 0.37 MB) cannot: keep the state
   after each of the batch's last k + 1 positions, as llama.cpp does (k extra copies, 118 MB
   of VRAM each, (k + 1) × 118 MB written a pass: about 0.25 ms a position at 490 GB/s), which
   needs the recurrence kernel to write its state mid-batch. The other way, a copy before the
   batch and the accepted positions run again, costs a second pass.
3. **The head** as a 49th layer of kernels the engine has (the mixers, the attention with its
   indexer, the MoE, the output mixer) plus `eh_proj` and two norms; its weights are Q4_0
   (the CPU's 4-bit kernel takes any table of 16 values; the GPU needs a Q4_0 product or the
   head converted); its own cache; and its catch-up over every batch the main model runs,
   the prompt's included.
4. **A place for it.** On the GPU: its 58 MB and an output matrix (the main model's Q8_0 one,
   already there, at 1.4 ms a step; or the sidecar's Q4_0 copy, 358 MB more VRAM, at 0.7 ms).
   Its 512 experts (1.42 GB) are a 49th layer to the tier rules: 10 a step, chosen like any
   layer's, hot ones in VRAM, the rest in RAM. With k = 3 the snapshots (354 MB), the head's
   fixed part and its cache at 32K (78 MB) take 0.5 GB of VRAM, 180 experts' worth (6% of
   the 3,021 now there), about 0.5 ms a token more on the CPU (a computed guess).

### 9. Not checked

- vLLM's and SGLang's code for the head (not on disk, not read); transformers has none. The
  head's forward here is llama.cpp's reading, confirmed only by the lab drafting what
  llama.cpp drafts.
- Positions past 2,050, where the head's indexer would pick blocks (the lab refuses them).
- Sampling at a temperature, and `--spec-draft-sampling probabilistic`. (Since: the head drawn as the server draws, §14;
  rejection sampling built for Qwen4-35B-A3B's exact words, "What holds today" above.)
- Thinking on: every request had thinking off, and a reasoning model writes most of a coding agent's
  tokens as thinking, which reads like prose.
- Acceptance beyond these short replies: 39 passes of the big model in llama.cpp, 94 reply
  positions in the lab (prose and code; the tool call was not run in the lab). The rates
  carry the uncertainty of such counts: α₂ on prose is 21 of 35.
- llama.cpp with the head at 1 or 2 drafts on the big model: only 3 was run (acceptance at 1
  and 2 follows from it, speed does not).
- Why DFlash 2 at 3 drafts ran 30% slower than the head at the same tokens a pass (§6).
- Everything in §8 that depends on batches in our engine: g, the CPU's cost of an expert for
  several positions, the SSD's for a layer's several misses. Computed, not measured.
- The check files cover positions below 2,051 only (82 and 91 positions): the head's indexer
  never picks blocks in them, and a refusal that cuts a block of four is not exercised. The
  rule for how many to draft rests on 48 written tokens a text and 95 drafts of llama.cpp;
  its threshold was not tried in an engine. Never waiting's stand-ins in a checking batch
  were not looked at.

### 10. Recommendation

*History (2026-11-25): the head is in the engine since, and on by default in `qwen` since 2026-11-30; this is what was advised before it was built.*

Build it, but third: after batches (in work) and after the recurrent state can be kept
mid-batch, since a verify pass is a batch of 2 to 4 positions and a rejected draft must be
taken back. The head is one more layer of kernels the engine already has, so it is the cheap
part. Expect, in exact mode, about +15% on prose with one draft and +30 to +60% on code and
tool calls with two or three (19 to 20 and 23 to 28 tok/s from 17.5), with the draft length
chosen pass by pass from the head's confidence; not llama.cpp's 1.6 to 1.7 times and not
the 27B's 2, because three quarters of our token is its own experts and a verify batch reads
most of them again for every position it adds. It will not pass Rule 2 by itself: the
control writes code at 61.6 tok/s with its own head. It multiplies whatever cuts the
experts' bytes: never waiting for the SSD would lift its gain to +20 to +80%.

### 13. A checking run as the engine now runs it, and what it shares (2026-11-25, night)

Short runs are in the engine (`results/archive/writing-history.md`, "A token outside the drive"): up to 8
positions go through the step's hand-off, every position's output at once, each with a
step's bits. So the cost of a checking run can be measured instead of assumed, and section
8's model needs one correction.

**What a run's positions share**, from 2,150 recorded tokens replayed through the tiers
(VRAM 2,564 experts, RAM 8,642, least recently used; the 1,150 tokens after a 1,000-token
prompt; a replay of `C/qwen-long/wiki-2150-routing.npz`, no clock):

| run of w positions | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| different experts a layer | 10 | 16.2 | 21.5 | 26.3 | 35.0 | 42.7 |
| picks outside VRAM, different ones a position | 286 | 237 | 215 | 199 | 180 | 167 |
| against one position's | 1 | 0.83 | 0.75 | 0.70 | 0.63 | 0.59 |
| experts read from the SSD, a position | 23.2 | 23.2 | 23.2 | 23.2 | 23.2 | 23.1 |

The CPU's bytes are shared as section 8 took them to be (the engine reads an expert of RAM
once for all the positions of a run that picked it). **The drive's are not.** An expert is
missed because nothing used it lately, so the positions beside it did not pick it either,
and where two positions of a run do pick the same missing expert, one token at a time
reads it once too. Section 8 multiplied the drive's part by m(w) (2.69 at 4 positions); it
is w, less what a deeper queue and one wait a layer give back.

**Measured in the engine** (the prose prompt read in runs, hot set pinned and still): GPU and hand-offs 15.3 ms for a step, 22.4 for a run of 2, 24.0 for 4, 26.4
for 8; the CPU's experts a position 0.86, 0.71 and 0.64 of a step's; the drive's part a
position 21.9, 19.0 and 18.1 ms at 2, 4 and 8 (a cold prompt, 43.5 misses a position).

**The arithmetic again**, with today's parts of a written token (24 GB of RAM; code: GPU
18.1, CPU 10.3, SSD 13.8 exact or 1.3 never waiting; prose: 15.5, 14.3, 13.0 or 1.3) and

```
T(k) = GPU(k+1) + H(k) + (k+1) * C * c(k+1) + (k+1) * S * 0.9
       GPU(w) = 22.4, 23.2, 24.0 ms for 2, 3, 4 positions (3 interpolated)
       H(k)   = 1.5 k + 0.5 ms for the head's drafts and its catch-up (assumed, as in section 8)
       c(w)   = 0.86, 0.78, 0.71 (measured at 2 and 4)
       0.9    = the drive's part a position in a run against a step's (estimated from one wait a layer)
```

| tok/s | plain (measured) | k = 1 | k = 2 | k = 3 |
|---|---|---|---|---|
| exact, code | 23.2 | 29.9 | 33.6 | **35.4** |
| exact, prose | 22.9 | **24.4** | 23.4 | 21.9 |
| never waiting, code | 34.0 | 46.6 | 56.6 | **63.3** |
| never waiting, prose | 33.1 | 36.3 | **37.0** | 36.3 |

(e.g. exact, code, k = 3: 24.0 + 5.0 + 4 x 10.3 x 0.71 + 4 x 13.8 x 0.9 = 108.0 ms for
3.825 tokens; never waiting, prose, k = 1: 22.4 + 2.0 + 2 x 12.8 x 0.86 + 2 x 1.3 x 0.9 =
48.7 ms for 1.766.) The control with its head writes 37.9 (prose) and 61.7 (code).

- **Code gains what section 8 said and prose less.** In exact mode the drive is now half
  of an accepted token and no run shares it: what cuts misses (a better rule for what RAM
  keeps, more experts held) is worth more with the head than without.
- **The first extra position costs the GPU 7 ms** (22.4 against 15.3), the next two 0.8
  each. A step's kernels read the fixed weights at 489 GB/s; a run of 2 pays for
  something a run of 8 uses. That, not the experts, is why one draft barely pays on
  prose: with a run of 2 at 17 ms, never waiting prose at k = 1 would be 41 tok/s. To be
  looked at when the head is built.
- **How many to draft should follow the mode.** A further draft pays while the chance
  that it and all before it are accepted exceeds what a further position adds over what a
  plain token costs: in exact mode about 0.6 (a position adds its own misses), never
  waiting about 0.3, where runs of more than 4 pay too. Section 12's 0.7 is right for
  exact mode and too careful for never waiting.
- **A second source of drafts** for the same run: tokens copied from the context (the
  last few tokens found earlier in the conversation, the tokens that followed them
  proposed; "prompt lookup decoding", `docs/prior-art.md`). Claude Code's replies repeat
  paths, code and whole blocks of what the model has just read, and a run of up to 8 has
  the room. No probability comes with such a draft: the length of the match and whether
  the head's first draft agrees stand in for it. After the head works.
  *Built on 2026-12-04* (`engine/src/qwen4/lookup.rs`; `KEYHOLE_LOOKUP=0` turns it off): the
  match's length stands in as a chance the engine counts as copies are kept, starting from a
  replay of the recorded sessions; a long match drafts alone, with no step of the head's, a
  shorter one carries on where the head's drafts are its own; up to 7 drafts a pass. On
  Qwen4-35B-A3B's 4-bit file a file written again went from 2.73 tokens a pass to 7.41 (125.4
  tok/s to 239.8), and the prompts of record that repeat little wrote as fast as before
  (`results/drafting.md`, "Drafts copied from the context").

### 14. The head under the server's sampling, and what a pass costs where a token never waits (2026-11-27)

*History: this section's "the default mode loses" is the result of 2026-11-27. Since 2026-11-30 the default mode `qwen` runs with the head wherever its file is, at 59.8 to 61.3 tok/s on the code reply against 50.6 to 50.9 without it (`docs/benchmarks.md`; `results/drafting.md`, "The head in a session").*

The head was measured at temperature 0, and drawn as the server draws only in a session of
the default mode, where it gained nothing; its room in VRAM was named as the cause
(`results/drafting.md`, "The head in a session"). Another engine for the same model keeps its head
in 0.7 to 1 GiB by computing the head's output over a list of tokens, keeping no second
embedding in VRAM and holding the head's experts in 2 bits ([prior art](../../docs/prior-art.md),
"Strata"). Before any of that was built, this section measured what the head costs and gives
when the tokens are drawn as the server draws them (temperature 1, top-p 0.95, top-k 20, as
Claude Code leaves them), and where a pass's time goes. In short: the server's sampling keeps
72 to 95% of the drafts; the head pays in exact mode (+3 to +10% on two replies, +6% in the
scripted session); in the default mode it loses (−3% and −20% in two pairs of runs of the code
reply, −23% in the session),
because a pass of four positions costs 3.7 steps there and most of that is per position, not
the head's room. A lighter head was priced, not built: it cannot close that gap.

**How it was measured.** `run` draws its tokens as the server does when it is given the
server's sampling: one number of the sampler's generator a written token, in order, with the
head or without it (sampling.rs; without these flags it takes the most likely token, as
before). The build is main 1b7674e with that change; 24 GB of RAM for experts and a context of
32,768 positions, as the launchers have them; each pair in one rig job, the run without the
head first, one run each. MTP is `models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf`.

```
$E run $MFLASH $WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 [--no-wait 0] --temperature 1 --top-p 0.95 --top-k 20 --seed 1 [--head MTP]
$E run $MFLASH $WARMQ C/qwen-ref/prose-tokens.bin --tokens 250 ...        (the same flags)
KEYHOLE_SAMPLE=1 KEYHOLE_TURNS=1 bash lab/session.sh qwen session OUT ENGINE [--head MTP]
KEYHOLE_SAMPLE=1 KEYHOLE_TURNS=1 bash lab/session.sh qwen-exact short OUT ENGINE [--head MTP]
KEYHOLE_TIMES=1 $E run ...                                                (where a pass's time goes, below)
```

**A fault in the two replies drawn with `run`, found on 2026-12-06.** `run` read the sampler's
`--top-k 20` as the indexer's budget as well, so those runs kept 20 positions of the sparse
attention's 2,048 ([results/README.md](../README.md), "The drawn runs' budget"). The two
sessions went through the server and did not have it. Each pair of replies ran with it on both
sides, so the head against no head stands as a comparison; the share of drafts kept and the tok/s
of the two replies are of a model with that budget, and were not measured again.

**Where the head's VRAM goes**, from the file's table of tensors (§2) and the buffers the
engine makes for the head (`Qwen4::open_with`), at a context of 32,768 and three drafts at most;
an expert is 2,764,800 bytes:

| part | MB | experts' room |
|---|---|---|
| its 512 experts, gate, up and down (Q4_0) | 1,415.6 | 512.0 |
| its output matrix, a row for each of the 248,320 tokens (Q4_0) | 357.6 | 129.3 |
| three more copies of the 36 recurrent layers' state, one for each draft a pass can take back (k::RING) | 353.0 | 127.7 |
| its cache: keys, values and the indexer's keys of one attention layer, at 32,768 positions | 155.2 | 56.1 |
| attn_q, attn_k, attn_v and attn_output (Q4_0) | 28.0 | 10.1 |
| the two mixers' down and up and its output mixer's (Q4_0) | 11.1 | 4.0 |
| eh_proj, as its two halves (Q4_0) | 7.4 | 2.7 |
| the indexer (BF16), the router (as bf16), the shared expert, the norms | 8.9 | 3.2 |
| **all** | **2,336.7** | **845** |

Measured at the load: 847 experts fewer in VRAM with the head on both replies (3,312 and 2,465
after the code prompt, 3,627 and 2,779 after the prose prompt, whose batches are shorter), and
819 and 820 fewer in the two sessions. The head keeps no embedding in VRAM: the CPU decodes a
token's row from the head's own copy in RAM (357.6 MB of RAM), so there is no second embedding
to take out. What the lighter head of another engine takes out would give back here, by the same
arithmetic: its output over a list of the 30,000 to 60,000 tokens English and code text uses,
about 100 to 115 experts' room (a row is 1,440 bytes, 1,920 rows an expert); its experts in 2
bits with a scale per 32 or 64 weights, 228 to 256 more; together 330 to 370 of the 847.

**What the server's sampling keeps, and what it costs** (one run each):

| | written, tok/s: without, with | experts in VRAM: without, with | tokens a pass | drafts kept | the same text |
|---|---|---|---|---|---|
| exact, code reply | 20.89, **23.08** (+10%) | 3,312, 2,465 | 2.66 | 156 of 175 (89%) | yes, 250 of 250 tokens |
| exact, prose reply | 20.70, 21.36 (+3%) | 3,627, 2,779 | 1.81 | 112 of 134 (84%) | yes, 250 of 250 |
| exact, the session's first five requests | 17.0, **18.1** (+6%) | 3,389, 2,569 | 3.21 | 536 of 562 (95%) | no: the server draws from the clock |
| default, code reply | 38.79, 37.50 (−3%) | 3,284, 2,465 | 3.47 | 178 of 212 (84%) | no, from token 56 on |
| default, prose reply | 29.75, 32.46 (+9%) | 3,626, 2,779 | 1.92 | 120 of 251 (48%) | no, from token 7 on |
| **default, the session** | **31.9, 24.6 (−23%)** | 3,381, 2,562 | 2.82 | 948 of 1,320 (72%) | no |

- **Drafts are kept under sampling**: 84 to 95% of them in exact mode, where a pass drafts on while
  the head's confidence stays at 0.8 or above where drawn tokens are not a call's (`SAMPLED`; 0.7 in
  a call), and 48 to 84% in the default mode, which drafts down to 0.3 (72% over the session's first seven requests, 67
  to 95% request by request: the server counts a request's passes when the next prompt comes).
- **Exact mode gains** 10% on the code reply, 3% on the prose reply and 6% in the session's first
  five requests (it wrote 1,079 tokens with the head and 707 without, so the two runs are two
  texts), where at temperature 0 the same session gained 22% (`results/drafting.md`). The launchers'
  `qwen-exact` keeps the head.
- **The default mode loses**: 3% on the code reply and 23% in the session, slower in each of its
  eight requests (21.0 to 29.9 tok/s with the head, 26.7 to 37.1 without; 1,725 and 1,378 tokens
  written). A second pair of the code reply, the one timed below, lost 20% (37.82 and 30.44 tok/s;
  2.81 tokens a pass, 161 of 242 drafts kept): in this mode every run of a reply is another text,
  and in that one the drafts were kept less. On 2026-11-26 the same session had 29.9 and 30.3
  tok/s; why the loss is larger on today's build was not traced. The text with the head parts from
  the text without it at the first stand-in that differs (the head's room changes what VRAM
  holds), so the prose pair, which parts at its seventh token, compares two replies more than two
  engines: its +9% is not the head's.
- **Following a kept text does not measure the head here.** The code reply drawn without the head
  and kept (`--save`), then written again with the head (`--follow`): 26.90 tok/s, 2.94 tokens a
  pass, 165 of 246 drafts kept (67%), where the head's own drawn run kept 84%. A run in this mode
  draws from logits of its own (the same most likely token as the kept run at 92.4% of positions,
  KL 1.28e-1 on average), and the head drafts toward those, not toward another run's draws. The
  same reply followed without the head: 39.67 tok/s.

**The text is the text without the head, drawn as well.** At each position of a checking run the
caller's sampler draws once from the model's logits there, with the next number of its
generator; a draft stays while it is the draw, the first draw that is not ends the pass and is
written, and the positions after it are taken back with no draw of their own (`Qwen4::write`). So
every written token is a draw from the model's distribution given the tokens written before it,
with the number a step would have used for it, whatever the drafts were: with a fixed seed and
logits that are a step's to the bit (exact mode, the hot set pinned and still: a batch gives a
step's bits), the text is the same token for token, and over seeds the distribution is the
model's. The head decides only which positions are computed ahead. Tested: exact, seed 1, the
same 250 tokens with and without the head on both replies, though the two hot sets differed by
847 experts (their logits then differ in the last bits, and no draw moved); and with the hot set
pinned and still, the same bytes, every written token's logits included (below, "Checks").

**Where a pass's time goes where a token never waits.** `KEYHOLE_TIMES=1` on the code reply drawn
as above, the run with the head and the run without it in one job, and the prose reply with the
head (`run` prints a written token's parts, and with the head every pass's by the positions it
checked). Milliseconds:

| | a step, code (without the head) | a pass of 4 positions, code (with it) | × | a pass of 1 position, prose (with it) | a pass of 4, prose | × |
|---|---|---|---|---|---|---|
| how many, tokens written by each | 250, 1 | 74, 3.05 | | 9, 1 | 47, 2.72 | |
| all of it | 26.1 | 96.1 | 3.7 | 33.1 | 71.5 | 2.2 |
| drafting (three steps of the head, 0.97 ms each on the GPU's clock) | | 5.1 | | 2.2 | 4.9 | |
| GPU: the layers up to their picks | 9.7 | 15.4 | 1.6 | 10.2 | 15.2 | 1.5 |
| GPU: shared and VRAM experts | 3.1 | 6.2 | 2.0 | 2.8 | 6.0 | 2.2 |
| GPU: the output | 1.2 | 1.5 | 1.2 | 1.2 | 1.5 | 1.2 |
| GPU: idle until the CPU's sums | 11.3 | 60.9 | 5.4 | 14.3 | 37.9 | 2.7 |
| CPU: the experts RAM holds | 7.4 | 31.8 | 4.3 | 11.2 | 27.3 | 2.4 |
| CPU: waiting for reads | 3.6 | 27.2 | 7.6 | 3.5 | 8.4 | 2.4 |
| CPU: encoding and submitting | 4.4 | 5.6 | 1.3 | 4.8 | 5.0 | 1.0 |
| the rows, the moves, the rest of the CPU's part, taking back | 2.5 | 11.2 | 4.4 | 2.7 | 10.5 | 3.9 |

(The code step is the run without the head, with its own hot set, 3,312 experts in VRAM against
2,463. The prose step is a pass of one position, a step through `write` whose first draft fell
below the floor, in the run with the head and so with its hot set; the code reply had only three
of those. The GPU's parts and the CPU's run side by side: the GPU idles while the CPU computes
RAM's experts and waits for reads.)

- **Shared between a pass's positions**: the GPU's part, 23 ms for four positions against 14 for
  one (its fixed weights read once), and the encoding.
- **Not shared**: the CPU's experts, whose time is by the expert (48.6 to 49.6 us each, the RAM's
  bandwidth over an expert's 2.76 MB) and whose number grows with the positions, since four
  positions pick few experts in common; the waits for reads; the rows and the moves, which are by
  the position. Of the code pass's 70 ms above a step, 24 are the CPU's experts and 24 the waits:
  6.8 ms of waiting a position in a pass against 3.6 in a step. On the prose reply the waits are
  2.1 ms a position against 3.5, and there the pass of four costs 2.2 of its own steps and wins
  (2.72 tokens). What makes the code reply's waits so much longer in a pass was not traced: a
  pass moves the experts of its three or four kept tokens into VRAM at once, and what leaves VRAM
  is read back into RAM as the next pass begins, where the mask already counts it as held
  (`mask_to_host`: RAM holds an expert "from the moment a read starts").
- The head's room is the smaller part: with its 847 experts fewer, VRAM served 64.7% of the code
  reply's written picks instead of 73.8% (the session: 50.0% instead of 59.7%), and RAM the rest;
  at the CPU's time by the expert that is about 8 ms of the code pass's 32 ms of the CPU's experts.

**What would have to change for a pass to cost near one step here.** Only the GPU's part of a
pass is shared; the CPU's experts and the waits for reads, 59 of the code pass's 96 ms, are paid
again for every position, because the CPU's time is by the expert and four positions pick nearly
four times the experts of one. To break even, the code pass would have to cost what its 3.05
tokens cost as steps, 80 ms, 16 less than it does; to cost near one step, 70 less. A pass can
come near one step only if its further positions find their picks in VRAM, or skip the CPU's
part.

- *Their picks in VRAM* needs room the head itself takes. Even with all of its 847 experts given
  back (−8 ms of the CPU's experts), its draft steps over a list of tokens (−2 ms) and the code
  pass's waits brought down to a step's for each position (−13 ms), a pass of four would cost
  about 73 ms for 3.05 tokens: 42 tok/s against 37.8, +10% on the code reply, and less in a
  session, whose passes write 2.8 tokens. That is the ceiling of a lighter head in this mode on
  this PC, and more than half of it rests on waits whose cause is not known; the lighter head
  alone (about 360 experts back, and the list) is worth some 5 ms of the 96.
- *Skipping the CPU's part*: a checking run's further positions computing only the experts VRAM
  holds and those its first position picked would bring the CPU's part of a pass near a step's,
  about 50 to 60 ms for the code pass, 50 to 60 tok/s against 38 (an estimate from the parts
  above; acceptance against such logits not measured). But the logits the drafts are checked
  against are then another computation, and the text is not the default mode's text: it is a mode
  of its own, to be judged as never waiting was, by its distance from exact on 250 tokens or more
  (`results/README.md`). That, not a lighter head, is the idea this measurement leaves.

**Checks** of the change to `run`, on main 1b7674e with it: `cargo test`, 105 passed; `verify ...
--vram-gb 9 --still`, 3,255 experts in VRAM, all 2,208 picks the same, `f6619eb5c28cdb77`; the
budget-of-8 file, all 2,352 picks, `0887f49479e0968f`; `back`, the same bits at 9 of 9 rows,
`2ccb92608d152a86` (none of them runs `generate`). And `run` on the prose prompt, 60 tokens, the
hot set pinned and still (`--vram-gb 6 --still`, 2,170 experts in VRAM, `--save`): without the
new flags, this build and a build of main of the same day without the change write the same
bytes (the prompt, the tokens and every written token's logits, 59,597,236 bytes); drawn with
seed 1, without the head and with it (29 passes, 31 of 41 drafts kept), the same bytes again.

```
$E run $MFLASH $WARMQ C/qwen-ref/prose-tokens.bin --tokens 60 --ctx 32768 --ram-gb 24 --vram-gb 6 --still [--temperature 1 --top-p 0.95 --top-k 20 --seed 1 [--head MTP]] --save RUN.bin
```

**What did not hold.** That the head's room in VRAM is most of what it costs in the default mode
(`results/drafting.md`, "The head in a session", and the prior-art note on Strata): measured, the room
is about 8 ms of a code pass's 96, and the pass's own per-position parts are the rest.

**Not tested.** A breakdown of a session's pass (the session's passes took 89 to 176 ms by
request, against the code reply's 96); the moves' share of the code pass's waits (`--moves 0`
beside the default); more than one run of each pair but the code reply's in the default mode
(each pair there is two texts); the head with fewer than three drafts at most under sampling;
thinking against calls at the server's sampling; anything past 5,800 positions; the lighter head
itself (priced above, not built; its output over a list of tokens was built since,
`KEYHOLE_HEAD_LIST`, on by default for Qwen4-35B-A3B's words only, and its experts in 2 bits were not).

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### A session on the 4-bit word: 115.8 tok/s (2026-12-04)

A real session through the Keyhole app on `qwen4-35b-q4` at `eb49ac6` (the experts in 4 bits, the
head's 4-bit copy, one piece, the head's list; a context of 32,768), drawn as the server draws. Its
engine log, kept as `results/cache/code-2026-12-04-app3.log` (not shipped), read by `python -I
lab/logparts.py`: 5,502 experts in VRAM at the load; 20 requests wrote 31,096 tokens at **115.84
tok/s**, 8.63 ms a token (117.89 at prompts under 16k tokens, 113.46 from 16k to 32k; one shed). Per
token on the GPU's clock: the layers up to their picks 3.81, the experts 1.88, idle for the CPU 0.28,
the output 0.48. The CPU's experts 28.6 us each. The head: 15,250 passes, 2.00 tokens a pass, 85% of
its drafts kept. Prompts: 8,276 tokens read in 18.9 s.

| positions a pass checked | passes | tokens a pass | ms a pass | ms a token | drafting | layers | experts | idle | output |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3,949 | 1.00 | 13.1 | 13.1 | 0.89 | 6.70 | 2.67 | 0.47 | 1.01 |
| 2 | 6,010 | 1.93 | 17.1 | 8.9 | 1.48 | 8.36 | 4.00 | 0.52 | 1.03 |
| 3 | 4,025 | 2.68 | 20.1 | 7.5 | 2.15 | 9.22 | 5.03 | 0.75 | 1.08 |
| 4 | 1,266 | 3.22 | 21.9 | 6.8 | 2.16 | 9.87 | 5.79 | 1.00 | 1.14 |

A further position cost 4.0, 3.0 and 1.8 ms and wrote 0.93, 0.75 and 0.54 tokens more: 3.3 to 4.3 ms a
token gained, against the session's 8.63. So drafting deeper should pay on this file, where the
floor the head must keep (0.7, set for Flash-Next's exact mode, whose further positions read the
drive) stops most passes at one or two.

It does not: the later drafts are kept too rarely. The 4-bit word's settings, 600 tokens after the
code prompt, the most likely token, `--sure P` (one floor at every depth) and `--draft K`, one run
each (a context of 65,536):

| drafts, floor | tok/s | tokens a pass | ms a pass by the positions it checked (1, 2, 3, 4, 5) |
|---|---|---|---|
| 3, 0.7 (the word's) | 121.87 | 2.01 | 13.4, 16.2, 18.7, 21.1 |
| 3, 0.5 | 121.66 | 2.17 | 13.9, 16.5, 19.3, 20.7 |
| 3, 0.35 | 120.83 | 2.23 | 14.9, 16.2, 19.1, 20.5 |
| 3, 0.2 | 119.64 | 2.33 | 18.7, 16.1, 19.1, 20.5 |
| 5, 0.3 | 121.09 | 2.36 | 15.1, 16.3, 19.4, 21.5, 25.9 |
| 7, 0.3 | 119.76 | 2.36 | 16.1, 16.5, 19.6, 21.6, 26.1 |
| 7, 0.15 | 114.68 | 2.45 | (2) 17.0, 19.3, 21.6, 25.2 |

At a floor of 0.2, 55 to 57% of the drafts were kept; llama.cpp, which always drafts three with the
same head, kept 52% on the code reply's first 250 tokens (above: 2.57 tokens a pass). So the head's
acceptance is its own, not a different way of chaining its steps (llama.cpp's graph feeds a further
step the block's own hc-wide residual, as the engine does).

### The head's drafts against the sampler's draws: the head is the limit (2026-12-06, evening)

Where the tokens are drawn, a sampler that takes one number a token from a known state says ahead which number
the k-th next token will be drawn with (`Sampler::draws`, `Draws::pick`: over a whole vocabulary the sampler's
own token, a unit test). `engine run` gives the engine those numbers before each pass, from the seed, also where
it follows a kept text (whose tokens were drawn with the same numbers: drawn again from a follow run's logits,
599 of 600 are the kept tokens), and with KEYHOLE_TIMES every draft step of the head is set against the token
then written (`Times::couple_report`).

The kept drawn reply of the session-like prompt (600 tokens, temperature 1, top-p 0.95, top-k 20, seed 1),
followed on main `97ceee3` with this account, the head's floor where tokens are drawn (0.8):

| the pass's first draft step | steps | the head's most likely was written | the token the draw takes from the head's ten was written |
|---|---|---|---|
| a draft made (the head at 0.8 or more) | 179 | 68.2% | 68.7% |
| none made | 247 | 12.1% | 13.0% |
| all | 426 | 35.7% | 36.4% |

At the second step, where a draft was made: 78.7% and 72.3% (47 steps). By the head's probability of its most
likely token among its ten: under 0.3, 2%; 0.3 to 0.5, 8.5% and 9.2%; 0.5 to 0.8, 25.8% and 21.4%; 0.8 to 0.95,
48.1% both; 0.95 or more, 86.8% both. The model's own ten most likely tokens at each position, as a drafter whose
distribution were the model's: its most likely was written at 460 of 600, the draw's token from its ten at 549,
from its twenty at 599. So the draw's number would make a perfect drafter's drafts nearly always stay, but this
head's distribution is too far from the model's where it is unsure for the number to help: its most likely is
written at 12% of those steps where the model's own is written at 77% of all. A draft there costs a pass's second
position (3.7 ms) and saves a pass (11.5 ms) where it stays, so it pays from some 32% kept. Not built.

### The head's drafts kept by rejection sampling: a few points, where the head is unsure (2026-12-09, not built)

Where the reply is drawn, a draft drawn from a distribution q over the head's ten most likely tokens and kept by
rejection sampling (kept with probability min(1, p/q), else the token drawn from what the model's distribution p has
above q; Leviathan et al. and Chen et al. in `docs/prior-art.md`) keeps p, and is kept with probability Σ min(p, q).
The engine's draft (the head's most likely token, kept where the draw takes it) is kept with p of that token. With
KEYHOLE_TIMES and a caller whose draws are known, each draft step is now given both, from the model's logits at its
position (times.rs `kept_on_average`; q the ten as the draw weighs them, or at temperature 0.7 or 0.5 over the ten),
and the report splits drawn text from calls.

On the thinking reply above, with the engine's floors (1,408 steps of drawn text): the engine's drafts kept 63.0% on
average, by rejection 67.8% (67.6 at 0.7, 66.9 at 0.5). By the head's probability: 0.3 to 0.5, 28.0% and 44.8% (197
steps); 0.5 to 0.8, 45.4% and 52.2% (418); 0.8 to 0.95, 65.4% and 66.4% (253); 0.95 or more, 91.8% both (517). With
the floors at 0.5, the first drafts made: 68.5% and 71.9% (610 steps). On Claude Code's request of the page (`lab/session.py
drawn`, 123 tokens): its thinking 73.6% and 80.7% (80 steps), its call 94.7% and 95.1% (32). Where the head is sure the
two are the same; below, rejection gains a few points of what a draft keeps, by the passes above some 2 to 3% of a
thinking reply's speed (an estimate), and the text for a seed would no longer be the text without the head. Not built.

### The draw's number in the drafting rule: about 0.6%, not built (2026-12-10)

The head drafts its most likely token while the product of its probabilities stays at the floor (draft.rs `drafts`);
where the reply is drawn, the number the draw at each drafted position will take is known before the pass
(`Draws::number`), and the draft is kept only where that number falls in the model's share of the token. With
KEYHOLE_TIMES, `KEYHOLE_COUPLES=FILE` now appends each draft step to FILE (times.rs `couple_report`): its depth, whether a
draft was made, the head's two largest probabilities among its ten, the number u, its margin, and whether the head's most
likely and the draw's own pick were written.

The thinking reply of the floor's record above, served from the 4-bit-experts file with the app's floors (0.5 and 0.5),
seed 1 and seed 2 (1,500 tokens at 167.6 tok/s, 1,481 at 166.7; 2,733 draft steps, 1,478 of them a pass's first):

```
KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_COUPLES=FILE [KEYHOLE_SEED=2] bash results/cache/lead/floors.sh NAME=
# floors.sh: KEYHOLE_ASK, KEYHOLE_SEED=1, KEYHOLE_TIMES=1, the app's switches, lab/session.py long on the 4-bit-experts file
```

The head's most likely token written, by its probability p and r = u / p (r under 1: the number falls in the head's
own share of that token), at every depth:

| p | r under 0.5 | 0.5 to 1 | 1 to 1.5 | 1.5 or more |
|---|---|---|---|---|
| under 0.5 | 42.4% of 99 | 22.7% of 88 | 30.2% of 96 | 16.7% of 210 |
| 0.5 to 0.7 | 50.0% of 140 | 41.5% of 164 | 38.0% of 179 | 11.6% of 43 |
| 0.7 to 0.9 | 67.1% of 246 | 57.2% of 222 | 34.9% of 109 | |
| 0.9 or more | 89.4% of 566 | 86.3% of 546 | 60.0% of 25 | |

By r alone: 76.3% under 0.25, 65.3% from 0.75 to 1, 36.7% from 1 to 1.5, 16.2% from 1.5 to 3. The number separates the
drafts that stay from those that do not, but mostly where p already does. A position costs these passes about 2 ms
(1, 2, 3 and 4 positions: 10.0, 11.8, 14.3, 16.0 ms) at 167 tok/s, so a draft pays where it is kept at about a third.
A rule on p and r would make the drafts below p 0.5 with r under 0.5 (42.4% kept, 99 steps) and leave those from 0.5 to
0.7 with r of 1.5 or more (11.6%, 43 steps): about 18 tokens' worth of the 2,981 written, some 0.6%. The draw's own pick
from the head's ten in place of its most likely, where r is 1 to 1.5: kept 28.4% against 36.7% (409 steps). Not built:
the head's distance from the model stays the limit (above, "The head's drafts against the sampler's draws").

### The drafting head trained on the model's own replies: drafts kept a point more, no faster (2026-12-10)

The head (block 40, [../drafting.md](../drafting.md#qwen38-flash-nexts-multi-token-prediction-head)) learned from the model itself, on replies the model
wrote: at every written position, the KL divergence from the model's distribution over the next token (its 32 most
likely tokens and the rest's mass, given the 65,569 tokens the head drafts from with `KEYHOLE_HEAD_LIST=65536`) to the
head's, at a chain's first and second step. The routed experts, the indexer, the embedding and the output matrix stay;
the other 52,007,424 weights of block 40 learn through the Q4_0 grid the head's 4-bit copy stores them in (a
straight-through estimate), so that the file written holds what was trained and judged. `lab/headtrain.py` holds
every step; the engine's new `dump` command gives it the model's residual at every position.

**The corpus.** 159 requests of the kinds a coding assistant is asked (`headtrain.py prompts`: functions in 12
languages, explanations, programs with a bug, plans of a change, sums), each asked once of the 4-bit-experts file
served as the app serves it, with a chat window's system text, drawn as the app draws (temperature 1, top-p 0.95,
top-k 20, seed 1), 2,500 tokens at most: 297,910 tokens written in 1,560 s (191 tok/s), 62 of the 159 replies cut at the
limit.
The server's lines counted 2.26 tokens a pass in thinking (144,067 tokens in 63,641 passes) and 2.82 in answers
(153,746 in 54,579).

```
KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
  $E serve $MQ4E $C4/warm-wiki-1200.bin --port 8099 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
python -I lab/headtrain.py prompts PROMPTS.json
python -I lab/headtrain.py corpus PROMPTS.json CORPUS.jsonl 1                     # 27 min
python -I lab/headtrain.py seqs CORPUS.jsonl $MQ4E RUN --seed 1                  # 159 sequences, the first 2,048 tokens of each: 271,865, 247,209 written
$E dump $MQ4E $C4/warm-wiki-1200.bin RUN.bin RUN.dump --head $HEAD4Q --ram-gb 16 --batch 256   # 556 s, 8.9 GB
python -I lab/headtrain.py teacher RUN $MQ4E                                     # 511 s
python -I lab/headtrain.py train RUN $MQ4E $HEAD4Q T.pt --steps 400 --lr 5e-5    # 944 s on the CPU's 8 cores
python -I lab/headtrain.py write $HEAD4Q T.pt HEAD.gguf
```

The teacher's most likely token was the text's next at 85.6% of the written positions (the text was drawn), which
checks that the residuals and the tokens line up. 400 steps of 256 positions of one sequence each, chains of two
steps, AdamW at 5e-5 down a cosine to a tenth; the 12 last prompts held out (10,293 of their written positions, every
second one, judged). "The draw kept" is the sampler's probability of the head's most likely token (temperature 1, top-k
20, then top-p 0.95, as `sampling.rs` weighs them); "both" that of the first and the second step together.

| held out | KL, step 1 | the draw kept | the most likely kept | confidence | KL, step 2 | the draw kept | both |
|---|---|---|---|---|---|---|---|
| the head as it is | 0.4254 | 77.14% | 81.57% | 0.833 | 0.8935 | 71.23% | 58.36% |
| after 100 steps | 0.3478 | 77.63% | 82.42% | 0.796 | 0.6783 | 71.54% | 58.86% |
| after 400 steps | 0.3342 | 77.99% | 82.74% | 0.802 | 0.6519 | 72.01% | 59.44% |

The file written and read back judges the same (77.99%, 59.44%). The KL fell by a fifth at the first step and by a
quarter at the second; the drafts kept rose by under a point. Most of the change is the head's confidence, which came
nearer the model's: the head as it is was over-sure.

**In the engine, at the app's floor of 0.5.** The same file and settings, each written token drawn, the head as it is
against the trained one, one run each and in turn in one job:

```
KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
  $E run $MQ4E $C4/warm-wiki-1200.bin PROMPT.bin --tokens N --ram-gb 16 --head HEAD --draft 8 --temperature 1 --top-p 0.95 --top-k 20 --seed S
```

| prompt | the head as it is: tok/s, tokens a pass, drafts made, kept | trained |
|---|---|---|
| held-out request 147 (1,500 tokens, seed 7) | 162.01, 2.21, 1,250, 820 | 160.60, 2.11, 1,060, 788 (another text) |
| held-out request 155 | 158.32, 2.22, 1,267, 824 | 159.34, 2.15, 1,095, 803 |
| held-out request 158 | 154.49, 2.20, 1,396, 819 | 156.40, 2.12, 1,160, 793 |
| `$C/qwen-keep/chat.bin` (10,000 tokens; 600 written, seed 1) | 142.15, 1.90, 573, 284 | 140.97, 1.89, 509, 283 |
| `prose.bin` (5,000) | 149.61, 1.80, 452, 266 | 150.56, 1.75, 400, 257 |
| `python.bin` (5,000) | 173.53, 2.23, 507, 331 | 172.22, 2.11, 424, 316 |

Five of the six pairs wrote the same text (the md5 of the written tokens' list); request 147's did not, a near tie
falling the other way (which experts VRAM holds differs from run to run). On the five: +0.6, +1.2, -0.8, +0.6 and
-0.8%. At this floor the trained head made 10 to 17% fewer drafts, its confidence under 0.5 more often, and kept 0.4
to 5% fewer: no faster.

**At lower floors, like for like.** Request 155, the head as it is writing 1,500 tokens with seed 7 and keeping them
(`--save`), then each head writing that text again (`--follow`, which keeps every token's logits, so every run is
slower than above) at the floor given to `KEYHOLE_SURE` and `KEYHOLE_SURE_DRAWN`, in turn in one job:

| floor | the head as it is: tok/s, passes, drafts made, kept | trained |
|---|---|---|
| 0.5 | 150.58, 676, 1,267, 824 | 152.63, 697, 1,095, 803 |
| 0.4 | 149.89, 655, 1,426, 845 | **154.30**, 659, 1,254, 841 |
| 0.3 | 149.14, 635, 1,592, 865 | 154.01, 632, 1,414, 868 |

The head as it is is fastest at 0.5, as the floor's record of 2026-12-09 found; the trained head at 0.4 and 0.3, 2.5
and 2.3% above that: it keeps as many drafts as the head as it is at the same floor with 11 to 12% fewer made, so its passes
check fewer positions. One prompt, one run each: the same sweep on request 158 was stopped before its first run ended,
the machine short of memory (a `--follow` run of 1,500 tokens holds two copies of 1.5 GB of logits beside the
engine's 16 GB).

**Each head at its own floor**, the other prompts: the head as it is at 0.5, the trained one at 0.4, the first
table's command (no kept text), in turn in two jobs:

| prompt | the head as it is at 0.5: tok/s, passes, drafts made, kept | trained, at 0.4 |
|---|---|---|
| held-out request 147 | 161.84, 680, 1,250, 820 | 161.71, 684, 1,223, 816 (another text) |
| held-out request 158 | 154.82, 681, 1,396, 819 | 155.75, 684, 1,324, 816 |
| chat | 142.11, 316, 573, 284 | 142.16, 312, 591, 288 |
| prose | 152.44, 334, 452, 266 | 153.64, 327, 467, 273 |
| python | 175.18, 269, 507, 331 | 174.59, 273, 482, 327 |

With request 155 above, the five like-for-like prompts: +2.5, +0.6, 0.0, +0.8 and -0.3%, +0.7% on average, inside
what one run each settles. Request 147 was written as one text by the head as it is (twice, at 0.5) and as another by
the trained head (at 0.5 and at 0.4): the passes differ, and with them the experts their picks move into VRAM, which
may decide a near tie; not looked into. The trained head is not faster; it stays out of the app.

**Not checked:** the trained head at 0.4 on more prompts and in a served session; its experts trained too; more data
(a second seed of the same requests); the 8-bit file with the 8-bit head; contexts past 2,048 positions in training
(the long prompts above were drafted at 5,000 and 10,000). A head distilled from the model in use may gain more where
the head is not that model's own (a LoRA adapter, the uncensored copy): not tried.

### A pass past 8 positions: a capped pass would keep under 2 further drafts (2026-12-11, not built)

A pass checks at most 8 positions: the head's 7 drafts and the token it drafts from (`SHORT`). On the README's writing
benchmark (UD-IQ4_XS as the app starts it, the code prompt, 3,000 tokens of the most likely token, release 0.1.8's
engine with `KEYHOLE_TIMES=1`), 137 of 711 passes made all 7 drafts and 94 of them kept all 7. Passes of 1 to 8
positions took 10.1 to 22.3 ms, some 1.75 ms a further position, so two passes of 8 (44.6 ms) would be one of 16 at
some 37: up to 8 ms for each capped pass that went on to keep 8 more drafts. That bound is reached only if those passes
go on far, and a chain's later steps run on the head's own residual.

**Measured.** With a counter built for this count and not kept in the engine (`KEYHOLE_PAST_CAP=N`, in draft.rs), where a pass's drafts stop only at the cap (its last draft
the head's, with the confidence still at the floor; or the copy from the context going on to the cap), the head's chain
goes on for up to N more drafts under the same rule (the product of the drafts' probabilities at 0.9 or above from the
fourth draft on), each step on the head's own residual as in a longer run, or the copy goes on by its own rule. Nothing
checks them; `run` scores them against the text it wrote. N = 8, a run of up to 16 positions:

    KEYHOLE_PAST_CAP=8 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 \
        $E run $MUX $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD --draft 8

| run: experts in VRAM, text | passes stopped only by the cap (by the copy) | of them, kept every draft | further drafts a pass made | further drafts a pass kept |
|---|---|---|---|---|
| 6,355, `ddb992be7a3c` | 137 (32) | 92 | 2.54 | 1.83 |
| 6,354, `0498570cb82c` | 137 (29) | 94 | 2.35 | 1.67 |

In the first run, the 92 passes by the further drafts they made, 0 to 8: 22, 20, 12, 11, 7, 6, 5, 3 and 6; by those that
were the text: 28, 21, 17, 11, 5, 6, 1, 0 and 3. Of the passes that kept every draft, 22 would have made no eighth (its
step's probability took the confidence under the floor), and 3 would have kept all eight more. Counted on the passes
where no copy was found (the count's first form, `ddb992be7a3c`): 51 passes, 2.88 made, 2.20 kept. The two texts are
the two loads' (6,354 and 6,355 experts in VRAM part at a near tie); with the count off and on in turn in one job, at
6,355 experts both, the same 713 passes and the same text.

**What it would give.** A further draft kept saves what a token costs where it would otherwise be written, some 2.8
ms in passes of 8 and 4.0 on the reply's average, less the 1.75 ms of its position; a further draft made and not kept
costs its position. At 1.83 kept and 0.71 not: 0.7 to 2.9 ms a capped pass, 0.06 to 0.26 s of the reply's 11.9 s, 0.5
to 2.2%, the upper end valuing each token saved at the reply's average, where the text after a capped pass that kept
every draft is mostly written in long passes; and before what runs past 8 positions would take (larger buffers, fewer
experts in VRAM, kernels made for up to 16 positions, a slope past the eighth position not measured). Not built; the cost of a run of 12 and 16 on the short run's kernels was not priced.

**Not checked:** drawn text (no draft past the third there); other prompts and a served session (in a real session's
log, passes of 8 wrote 6.97 tokens each and 28% of all tokens, on UD-Q6_K_XL deep in a context); Flash-Next; a floor
of its own for drafts past the seventh.

### The DFlash 2 draft model of 2026-12-09 against the drafting head: fewer tokens a pass at every depth (2026-12-11, not built)

unsloth's repository of the model gained a second drafter on 2026-12-09: `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf`
(240,357,440 bytes, SHA-256 `6105d544...b4ca`, revision `3260a77d6f04`) and a Q8_0 copy, GGUF conversions of
`RadixArk/Qwen4-35B-A3B-Dflash2` (Apache 2.0). The file's header says what it is: a model of its own of 5 layers of
width 2,048 (16 query heads and 2 key-value heads of 128, a feed-forward of 6,144, a window of 2,048 positions), 395
million weights in Q4_K and Q6_K, which reads the main model's states at five layers (`dflash.target_layers` 20, 24,
28, 32, 36; `fc` [10240, 2048]) at every position and drafts a block of 8 positions in one pass, 7 drafts, with a
selector of rank 256 over each position's 16 best tokens. It has no embedding and no output matrix: it uses the main
model's. ([drafting-history.md](#5-the-dflash-draft-and-how-it-differs) describes Flash-Next's.) Its
card reports 4.66 tokens a verification pass greedy and 4.35 at temperature 1 over six sets of tasks (the BF16
weights, an NVFP4 file of the model in SGLang, thinking on).

Measured in llama.cpp b12977, which runs both drafters, on UD-IQ4_XS, greedy, 7 drafts a pass for both, the requests
of `lab/qwen4_mtp_llama.py` (200 tokens with thinking off, 300 with it on; the tool request ends after 45), one run
each:

```
S=$L/llama-server.exe; D=$MAIN/models/Qwen4-35B-A3B-GGUF
python -I lab/qwen4_mtp_llama.py $S OUT prose,code 200 -m $MUX -ngl 99 -ncmoe 18 -c 4096 -md $D/dflash-Qwen4-35B-A3B-Q4_K_M.gguf --spec-type draft-dflash --spec-draft-n-max 7 -ngld 99
python -I lab/qwen4_mtp_llama.py $S OUT prose,code 200 -m $MUX -ngl 99 -ncmoe 18 -c 4096 -md $D/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 7 -ngld 99
THINK=1 python -I lab/qwen4_mtp_llama.py $S OUT code,tool 300 ...          # each drafter again, the model thinking
```

| Request | DFlash 2: drafts kept at depth 1 to 7 | Tokens a pass | The head: drafts kept at depth 1 to 7 | Tokens a pass |
|---|---|---|---|---|
| prose | 0.469, 0.124, 0.044, 0.009, 0, 0, 0 | 1.65 | 0.624, 0.301, 0.129, 0.032, 0.022, 0.011, 0.011 | **2.13** |
| code | 0.790, 0.565, 0.403, 0.226, 0.113, 0.065, 0.048 | 3.21 | 0.875, 0.729, 0.542, 0.354, 0.250, 0.229, 0.167 | **4.15** |
| code, thinking | 0.772, 0.658, 0.519, 0.342, 0.253, 0.139, 0.101 | 3.78 | 0.918, 0.787, 0.639, 0.525, 0.475, 0.344, 0.213 | **4.90** |
| a tool call, thinking | 0.579, 0.474, 0.211, 0.053, 0, 0, 0 | 2.32 | 0.900, 0.600, 0.600, 0.400, 0.300, 0.300, 0.300 | **4.40** |

("Kept at depth" and "tokens a pass" are llama.cpp's `acc per pos` and `mean len`. Drafted and kept: DFlash 2 791 and
73, 419 and 137, 545 and 220, 133 and 25; the head 639 and 105, 325 and 151, 419 and 238, 70 and 34.)

- **The head's drafts are kept more often at every depth of every request**: its first draft at 0.62 to 0.92 for 0.47
  to 0.79, and a pass writes 1.3 to 1.9 times the tokens.
- llama.cpp itself wrote faster with DFlash 2 on all four (code 43.09 tok/s for 23.67, prose 16.72 for
  10.35, code with thinking 34.72 for 29.24, the tool call 34.46 for 28.15), because there the head's seven drafts are
  seven passes of the head and DFlash 2's are one pass. In the engine the head's three draft steps are 1.42 ms of a pass of four positions, 14.9 ms
  ([the pass's time](writing-history.md#where-a-written-passs-time-goes-on-release-018-2026-12-11)): a drafter that cost nothing
  would give a tenth at most, and this one would take 23 to 47% of the tokens a pass writes.
- A port would be a model of its own in the engine: its file, five layers with a two-tap convolution, the main
  model's states copied at five layers for every position of every prompt and reply, a selector on the CPU.

Not built. **Not checked:** the drafter's Q8_0 file; drawn text; replies longer than 300 tokens; SGLang's block
verification, under which its card's figures were made; whether b12977, which is older than the file, runs it as its
makers' code does (its first draft kept at 0.47 to 0.79 says the states it reads are the right ones).

## The GPU's part of a written token, kernel by kernel

### The eleventh pass: the head's draft step

Qwen4-35B-A3B's 4-bit-experts word with its head (Q4_0, `KEYHOLE_HEAD_LIST=65536`), the session-like
prompt (`results/cache/qwen-keep/chat.bin`, 10,000 tokens), 600 tokens, the most likely token, the
command of "The engine, main against the branch" above with `KEYHOLE_TABLE=1`.

### The profile of a draft step

`KEYHOLE_HEAD_PROFILE=1` puts each kernel of a draft step in a pass of its own with a stamp after it;
`=2` stamps the step as it runs, before and after, and clocks on the CPU its encoding and submission
and the time from the submission to the CPU's seeing it done. Averages over 256 first steps of a pass
and 180 later ones, at positions 10,000 to 10,412, ms on the GPU's clock (two kernels with no
dependence between them may overlap across a stamp: the shared expert's first product read 0.000):

| kernels | first | later | floor at 540 GB/s |
|---|---|---|---|
| the output matrix (75.5 MB) | 0.156 | 0.151 | 0.140 |
| the ten largest, two kernels | 0.043 | 0.042 | 0.001 |
| the attention: scores and attend over 2,048 of the positions | 0.054 | 0.054 | 0.016 |
| the indexer: q and k, prep, pool, scores, select | 0.035 | 0.038 | 0.008 |
| q, k, v and out (15.3 MB) | 0.034 | 0.041 | 0.028 |
| the eight experts (14.2 MB) | 0.048 | 0.047 | 0.026 |
| eh_proj's two halves (4.7 MB) | 0.019 | 0.025 | 0.009 |
| the rest: norms, three mixers, router, picks, shared expert (some 9 MB) | 0.085 | 0.088 | 0.017 |
| all (each kernel apart) | 0.474 | 0.486 | 0.245 |

As it runs (`=2`, one run, 123 first steps after a step, 133 after a checking run, 185 later ones):

| ms | first, after a step | first, after a checking run | later |
|---|---|---|---|
| encoding and submitting, CPU | 0.090 | 0.082 | 0.120 |
| the step on the GPU's clock | 0.456 | 0.426 | 0.457 |
| from the submission to the CPU's seeing it done | 0.596 | 0.625 | 0.477 |

So a step is some 0.44 ms on the GPU against a floor of 0.25, and its output matrix and its ten largest
are 0.20 of it. The first step of a pass is seen done 0.14 to 0.20 ms later than its GPU time after its
submission, a later one 0.02: something runs on the GPU before it (after a checking run the head's
catch-up of the kept positions; after a step its moves), or the queue starts slowly after an idle. Not
found.

### Built: a draft step's commands encoded ahead

Every draft step's commands are the same (one position, the same buffers); what changes is written
into its buffers. `head_top` now encodes the next step's commands while the CPU waits for the running
one, and `head_run` writes the buffers and submits them (`Head::ahead`; `KEYHOLE_HEAD_AHEAD=0`: as
before). The same kernels in the same order: the same bits.

Main (`5571721`) against the branch, one run each in one sitting, the same 600 tokens (378 passes,
1.59 tokens a pass), ms a pass by the positions its checking run had, drafting in brackets:

| positions | main | branch |
|---|---|---|
| 1 (165 passes) | 12.0 (0.81) | 12.1 (0.79) |
| 2 (152) | 14.9 (1.30) | 14.6 (1.22) |
| 3 (40) | 17.9 (1.89) | 17.7 (1.75) |
| 4 (18) | 18.7 (1.81) | 18.5 (1.70) |
| tok/s | 111.61 | 112.63 |

Drafting gains about 0.07 ms a later step and next to nothing on the first: the first step's wait grew
by what its encoding saved (0.50 to 0.54 ms), as the step waits behind what is described above. The
tok/s difference is inside a run's spread (5%).

### Priced, not built: the first draft step behind a checking run's output

Today, from the logits in RAM to the first step's ten: the CPU's work between runs (the picks, taking
back, the moves' planning, some 0.3 ms), the step's encoding (0.085) and its 0.6 ms from submission.
Were the GPU to run, behind the output, the catch-up as if every draft were kept and the first step for
the most likely token, the CPU would find it done after max(0.3, some 0.48): about 0.5 ms saved where
the guess holds, which on this text is every pass of one position and every pass that kept all its
drafts (165 + 147 of 378, 83%), and up to 0.18 ms lost on the others. About 0.38 ms a pass, 2.8%, with
the most likely token; less when drawn. It needs the most likely token found on the GPU as the CPU
finds it, the head's embedding row read by the GPU from host memory (its table is 286 MB in RAM), the
residuals and the n-gram layer's c kept for a pass that keeps fewer, and the head's cache entries
written again where the guess was wrong. Not built in this pass.

### Not done, not checked (the eleventh pass)

- The code prompt and the drawn token were not timed; one run each on the session-like prompt.
- The cause of the first step's 0.14 to 0.20 ms before it is done was not found.
- The ten largest (0.043 ms in two kernels of ten rounds of a tree each) and the attention's two
  kernels at 10,000 positions (0.054 against a floor of 0.016) were not rewritten.

**The gates on the final code**: `cargo test`, 150 passed; Qwen4-35B-A3B's head check, cache
`eed15236e4922751` filled by the chains and in runs of 8, the same draft and ten tokens in order at 94
of 94 chains at each of 3 steps; `back --head` (the 8-bit head), the same bits at 9 of 9 rows,
`ef9e70d34fde17a3`; the 4-bit file's `verify --still` (a step), `7b1ae35bde8da98a`. Not run:
Flash-Next's gates and `back` with Flash-Next's head (its head runs the same code), the batch sizes.

### The twelfth pass: what a pass's first draft step waits for

Qwen4-35B-A3B's 4-bit-experts word with its head, the command of "The eleventh pass" (600 tokens,
`KEYHOLE_TABLE=1`, `KEYHOLE_HALVES=0`, `KEYHOLE_BAR=0`), on the session-like prompt (`chat.bin`) and the
code prompt (`code.bin`).

### Where the first step's late time goes

`KEYHOLE_HEAD_PROFILE=3` is `=2` with an event the GPU sets as the step's commands reach it
(`Gpu::started`), on which the CPU waits after the submission: from the submission to that event is the
time before the GPU begins the step. First steps are split by the pass before them (one with no draft,
or a checking run). One run each, the same binary, `KEYHOLE_BEHIND=0` (as main) and the branch:

| ms from the submission | first, after a step | first, after a checking run | later |
|---|---|---|---|
| to the step's start, as main | 0.143 | 0.209 | 0.012 |
| to the step's start, the branch | 0.163 | 0.157 | 0.016 |
| to the step seen done, as main | 0.605 | 0.640 | 0.476 |
| to the step seen done, the branch | 0.620 | 0.584 | 0.481 |
| the step on the GPU's clock, the branch | 0.452 | 0.419 | 0.460 |

So the late time is before the step begins. Some 0.05 ms of it after a checking run was the head's
catch-up of the kept positions, submitted after the picks and run before the step: moved behind the
output (below), it is gone. The rest, about 0.15 ms, is not work on the queue: after a step, whose moves
the branch no longer copies on wgpu's queue, nothing is submitted between the output and the first step
but the head's write-back of one row and a copy of 32 KB, both behind the output, and the step still
begins 0.16 ms
after its submission, where a later step, submitted some 0.03 ms after the GPU's last work, begins
within 0.016. A submission to a GPU that has been idle for the picks (some 0.2 ms) begins about 0.15 ms
late. Not checked: whether that is the card's clocks or the driver's queue; calibrated timestamps were
not tried.

### Priced, not built

- **The first step's start**: about 0.15 ms of every pass's first step is the GPU beginning late after
  the picks' idle. A first step submitted before that idle, waiting inside its submission for an event
  the CPU sets once it has picked (with the token's row, its position and `Head::last`'s row written
  into host memory and copied in after the event, as a layer takes the CPU's sums), would begin as a
  layer's hand-off does: about 0.15 ms a pass, 1.1% of a pass of 13.5 ms.
- **The first step behind the output** ("The eleventh pass"): with the catch-up already behind the
  output, it needs the most likely token found on the GPU and its embedding row in host memory. It now
  saves the step (0.44 ms) and its late start (0.15) on the passes where the guess holds (83% of them on
  `chat.bin` with the most likely token): about 0.49 ms a pass, 3.6%. Not built in this pass.

### Not done, not checked (the twelfth pass)

- One run each; the first step's start was measured on the chat prompt only.
- The cause of the late start after an idle (clocks or the driver) was not found.
- The first step behind the output and the step waiting on an event were not built.
- The server's sequence of a pass then a prompt was not run with the moves made at the prompt.

**The gates on the final code**: `cargo test`, 150 passed; Qwen4-35B-A3B's 4-bit `verify --still` (a
step), `7b1ae35bde8da98a`; its head check, cache `eed15236e4922751` both ways, the same draft and ten
tokens at 94 of 94 chains at each step; Flash-Next's `back --vram-gb 5 --head`, the same bits at 9 of 9
rows, `44fb1d4e934ae8fc`. Not run: Flash-Next's `verify` gates, the batch sizes, `back` without the head.

### Main against the branch

The 4-bit word's settings, 600 tokens, `chat.bin` and the code prompt, runs one after another in one rig
job, main and the branch alternating (3 s between two runs):

```
D=$MAIN/models/Qwen4-35B-A3B-GGUF
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 $E run \
    $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT \
    --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf \
    [--temperature 1 --top-p 0.95 --top-k 20 --seed 1]
```

Every pair wrote the same tokens. The loads of the sitting held 5,537 to 5,555 experts in VRAM, one more
or fewer from one load to the next, and a hot set of another size moves the head's drafts (on the code
prompt 45 passes of one position at 5,552, 42 at 5,553): the runs compared pass by pass below have the
same count and the same drafts.

**The most likely token, `chat.bin`** (one job: main, the branch, main; 5,553 experts each):

| | main | branch | main |
|---|---|---|---|
| tok/s | 115.59 | **116.02** | 114.25 |
| ms a pass of 1, 2, 3, 4 positions | 12.0, 14.8, 17.9, 18.6 | 12.0, 14.7, 17.8, 18.6 | 12.3, 14.9, 17.9, 18.8 |
| drafting, ms a pass of 1, 2, 3 positions | 0.78, 1.23, 1.75 | 0.42, 0.86, 1.29 | 0.81, 1.25, 1.80 |
| waiting for the first draft step, ms a pass | 0.53 | 0.01 | 0.56 |
| waiting for the moves' packer; the run for the copy engine | 0.04; 0.04 | 0.17; 0.08 | 0.05; 0.04 |
| the GPU idle for the CPU's sums, a pass of 2, 3 positions | 1.25, 1.79 | 1.43, 2.01 | 1.33, 1.64 |
| the guess held | | 360 of 361 | |

The one guess that did not hold is the last pass's, which no pass follows. The build before `take_back`
wrote a guess's entry again (which a run of the most likely token never does) gave, in two more jobs:
main 113.51 and 112.76, the branch 114.75, 115.20 and 115.17 tok/s.

**The most likely token, the code prompt** (one job: the branch, main, the branch, main; 5,553 experts
each):

| | branch | main | branch | main |
|---|---|---|---|---|
| tok/s | **136.69** | 135.02 | **134.62** | 130.83 |
| ms a pass of 1, 2, 3, 4 positions | 12.5, 14.4, 17.1, 19.6 | 12.4, 14.6, 17.3, 20.0 | 12.3, 14.8, 17.1, 20.1 | 12.9, 15.1, 18.0, 19.9 |
| drafting, ms a pass of 1, 2, 3 positions | 0.63, 0.85, 1.23 | 0.86, 1.22, 1.72 | 0.62, 0.85, 1.23 | 0.86, 1.21, 1.72 |
| waiting for the first draft step, ms a pass | 0.01 | 0.48 | 0.01 | 0.47 |
| waiting for the moves' packer; the run for the copy engine | 0.14; 0.09 | 0.02; 0.03 | 0.13; 0.09 | 0.02; 0.03 |
| the guess held | 290 of 291 | | 290 of 291 | |

135.66 tok/s on average against 132.93, 2.1%; but the second run of the branch was below the first of
main's. The build before (two more jobs): the branch 136.09, 131.43 and 134.62, main 134.03, 131.74 and
131.27.

(The drawn runs of the next paragraph had the fault of `results/README.md`, "The drawn runs' budget":
20 positions of the attention's budget for 2,048, in both builds; the tok/s are not the model's.)

**Drawn as the server draws** (`chat.bin`, one job: the branch, main, the branch; the same text and the
same drafts each run): 166.94, **163.18** for main, 164.23 tok/s; ms a pass of 1, 2, 3 and 8 positions
11.4, 14.4, 16.4, 27.3 and 11.6, 14.6, 16.7, 27.8 against main's 11.6, 14.6, 16.8, 28.2. The guess held
169 of 229 times: 46 of 82 after a pass of one position (where the head had no draft to make, the draw
was the most likely token 56% of the time), 123 of 147 after a checking run. On the code prompt (the
build before `take_back` wrote a guess's entry again; the same text and drafts as main's): 123.33 and
123.31 tok/s against 120.72, the guess held 259 of 373 times (103 of 174 and 156 of 199).

**A scripted Claude Code session** (`lab/session.py session`, the command of results/writing.md, eight
requests at temperature 0, each a prompt read after a reply's passes): the eight replies the same as
main's, 1,018 tokens written at 152.2 tok/s against 150.8, the session 14.6 s against 14.7.

### Where the 0.49 ms went

The first step's wait is gone (0.47 to 0.56 ms a pass to 0.01) and drafting is 0.23 to 0.51 ms shorter a
pass, but a pass of `chat.bin` is 0.0 to 0.3 ms shorter (on the code prompt main's two runs differ by up
to 0.7 ms a pass themselves): 1 to 2% of the reply's speed for the 3.6% priced.

- **The moves' packing.** A checking run's moves are packed by a thread of their own from the planning
  on, which ran in the first step's shadow (0.5 ms). On a guess that held, the CPU reaches the end of
  drafting while they are packed: its wait for the packer grew from 0.02 to 0.05 ms a pass to 0.13 to
  0.17, the checking run's for the copy engine from 0.03 to 0.04 to 0.08 to 0.09.
- **The checking runs of two and three positions** left the GPU waiting 0.1 to 0.4 ms longer for the
  CPU's sums (above: 1.25 and 1.33 to 1.43 ms; 1.64 and 1.79 to 2.01), and the CPU's own experts in the
  runs of three took 2.96 ms against 2.69 and 2.80. Not explained; the runs' tokens, drafts and moves are
  main's.

## Qwen3.8-Flash-Next: numbers

### Deeper passes where the head is sure: faster on one reply, not where it counts

What was tried: a pass that drafts past three, with a stop rule by depth. Since 2026-11-30 a pass
costs far less than it did when three drafts were chosen (the checking run in halves, the moves
packed beside the draft steps), and on the code reply never waiting, the head's fourth to seventh
drafts are kept about as often as its first three (0.84, 0.86, 0.88, 0.87, 0.87, 0.73, 0.86 by
depth with seven always drafted). The rule now in the engine, for `--draft K` above three
(`engine/src/qwen4.rs`, `DEEP`): past the third draft a pass drafts on only while the head's
confidence stays at 0.7 or above, or the mode's floor where that is higher; where the caller draws
and no call is being written, it stops at three. The default stays three drafts, for the reasons
below. Measured on 2026-12-04, never waiting unless said.

```
$E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 600 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD [--draft 6] [--sure 0.3]
$E run $MFLASH $WARMQ $F/qwen-ref-prose-tokens.bin --tokens 600 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD [--draft 6]
$E run ... --tokens 250 ... --follow $C/qwen-engine/exact-code-250.bin      (and exact-prose-250.bin)
KEYHOLE_SAMPLE=1 KEYHOLE_TURNS=1 bash lab/session.sh qwen session OUT engine/target/release/keyhole-engine.exe --head $HEAD [--draft 6]
```

Never waiting, two runs of a reply are two texts (what arrives in time differs). To compare rules
on one text, a measuring build wrote a run's 600 tokens again token for token (the greedy pick
replaced by the kept token; not in the engine); the same with exact's kept text is `--follow`.

- **The code reply, written again token for token, gains about 5%.** Alternating, three drafts
  against six with the rule: 64.09, 64.48, 64.31, 64.32 tok/s against 66.80, 67.52, 67.97 (64.3
  against 67.4 on average, +4.9%); on a second text 66.74, 68.83, 67.57 against 69.71, 69.18
  (+2.6%). The pass writes 4.35 tokens instead of 3.33. Other rules on the first text, one run
  each: six drafts at 0.5 past the third 67.19 (on the second text 68.62); five at 0.7 65.75;
  seven at 0.7 65.41, at 0.9 65.78; seven with no floor at all (`--sure 0`) 50.98. A pass's fifth
  to eighth positions cost 4 to 16 ms each here, so a further draft pays only where it and all
  before it stay more often than not; chains of the head's confidence of 0.9 and above were kept
  97% of the time.
- **Prose: no faster.** Free runs 52.97 and 52.87 tok/s with three drafts, 55.61 and 55.89 with
  six; but the two rules write two texts, and on one text they write alike: 53.28 against 53.09 on
  the first, 56.04 (three drafts) against 55.61 (six, its own run) on the second.
- **With the Swift adapter** (`KEYHOLE_LORA=models/lora/Qwen3.8-Flash-Next-Swift-1.5-LoRA.gguf`),
  the code reply **2% slower**: free 66.03 and 65.68 tok/s with three drafts, 64.98 with six; on
  one text, alternating, 64.27 and 64.22 against 63.90 and 62.67, and two runs before those 62.63
  and 62.92 (64.2 against 63.0). With the adapter the pass writes 4.14 tokens instead of 3.39,
  and the longer passes cost more than that buys. (The runs on one text overlapped a 63 GB
  download onto the model drive, capped at 100 MB/s; both sides of each pair saw it.)
- **The scripted session, drawn as the server draws: no faster.** Three drafts 43.8, 48.1, 45.1
  and 43.5 tok/s (45.1 on average); six with the rule 44.5 and 41.2. Calls are written up to
  6.0 tokens a pass instead of 3.7 to 3.8, but a pass of seven positions takes 150 to 167 ms
  against 70 for four, the waits for reads alone 48.9 ms against 11.3: in the session the tokens a
  pass wrote past its fourth cost 25.5 and 36.5 ms each, more than a written token's 22.5 and 24.3
  on average. On the code reply they cost 5.6 to 6.6 ms, against about 14.8.
- **A gate on the measured price** (built, measured, taken out): drafting past three only while
  the passes' own times said those tokens cost less, each, than a pass of four's, with one deeper
  pass in sixteen to measure again. On the code reply it never closed (67.64 tok/s); in three
  sessions it stayed mostly open, the deeper passes then buying tokens at 18.0 to 21.4 ms against
  21.9 to 23.0 overall, and the sessions wrote 44.8, 43.4 and 45.7 tok/s, no faster than three
  drafts. Replayed on the two ungated sessions' logs it would have given 45.8 and 45.3.
- **What the copies cost.** Each further draft is a copy of the recurrent layers' state, 118 MB of
  VRAM: with six drafts VRAM holds 2,353 experts instead of 2,482. Six copies with at most three
  drafts wrote the code reply at 64.71 and 64.95 tok/s (three drafts 64.3): the copies alone cost
  little speed. But they cost the never-waiting mode stand-ins: on exact's 250 tokens of the code
  reply, 5.8% of picks not held with six drafts against 5.6% with three (six copies at most three
  drafts 5.8%, five copies 5.7%), the same most likely token at 242 of 249 positions both ways,
  KL 1.76e-2 against 1.35e-2; on the prose reply 6.2% against 6.3%, 236 positions both ways, KL
  2.18e-2 against 1.89e-2. In the sessions VRAM served 43.4 to 48.5% of the written picks with six
  drafts and 44.3 to 48.1% with three, and 8.5 to 10.2% of picks were stood in against 7.4 to
  10.0%: the sessions spread too far to tell.
- **Exact writing gives the same tokens at any draft count.** The hot set pinned (`run
  $F/qwen-warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --tokens 200 --ram-gb 24 --vram-gb 6
  --still --head $HEAD --draft K --save`): the same 198,657,032 bytes at three drafts and at six,
  every written token's logits included (23.05 and 25.30 tok/s). Exact and not pinned, the code
  reply's 300 tokens alternating: 34.29, 33.44, 33.47 tok/s with three drafts against 34.97,
  36.20, 34.26 with six (+4.2%, under the download); the two texts differ at one token of 300
  (position 221), since the two hot sets differ by 129 experts and their logits in the last bits.
  Exact mode's default was left at three: its sessions and its prose were not run.
- **Gates.** `f6619eb5c28cdb77` (nothing moving), `17824bbef4fa73ec` (experts moving),
  `2ccb92608d152a86` (going back), `44fb1d4e934ae8fc` (going back at `--vram-gb 5`, with the head
  and without); the unit tests, 151 passed (153 with the day's later changes merged, the gates
  again the same).
- **Why the default stays three.** The rule wins only on the code reply without the adapter; the
  daily setup with the adapter loses 2%, prose and the session gain nothing, and never waiting
  stands in for more picks where its VRAM is smaller. `--draft 6` is there for code written
  without the adapter.
- **Not measured:** a Claude Code session; six drafts at SURE's 0.3 at every depth (`--sure 0.3`)
  on a quiet machine. Under the download, on the first text, alternating with the rule: 63.37,
  63.09, 63.38, 59.22, 58.48 tok/s against 65.79, 60.24, 58.60, 65.68, 61.67, 59.14, too spread to
  tell.

### The head's drafts over a list of tokens: faster on the code reply, not on prose or with the adapter (2026-12-04)

A draft step computes the head's logits over all 248,320 tokens from its own Q4_0 output matrix
(357.6 MB; `results/drafting.md` §14), and a step takes 1.13 ms on the GPU's clock
(`KEYHOLE_HEAD_TOP=map`, the code reply, 300 tokens). With `KEYHOLE_HEAD_LIST=K` the head's output
holds the rows of a list alone: the first K tokens of the vocabulary by number and every control and user-defined token (the chat format's, the tool calls', the thinking
tags); its ten most likely are found among them (engine/src/qwen4/open.rs, `head_list`; draft.rs,
`Head::list`). A token outside the list is never drafted; the model checks every draft. The room
the matrix leaves goes to experts. Off unless set.

```
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TIMES=1 $E run ...                    (the commands of the section above)
KEYHOLE_HEAD_LIST=65536 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD --follow $C/qwen-engine/exact-code-250.bin
```

How much of a text's tokens lie below K by number alone (600 written tokens): the code
reply 93.0% below 16,384, 97.0% below 32,768, 99.2% below 65,536; prose 84%, 89%, 93.5%, where the
chat format's tokens and token 242,476 make 4 to 5% of prose's.

| never waiting with the head | without the list | the list at 65,536 (65,569 tokens, 94.4 MB) |
|---|---|---|
| code reply, tok/s, three jobs | 63.88, 64.29, 62.35 | **67.16, 66.26, 66.61** |
| its tokens a pass; drafting, ms a pass | 3.33; 6.00 to 6.15 | 3.35; 5.69 to 5.74 |
| experts in VRAM; picks stood in for | 2,461; 6.4% | 2,557; 5.8% |
| prose, tok/s, two jobs (each run its own text) | 53.20, 54.90 | 53.84, 52.36; 49.81 |
| its tokens a pass; drafting | 2.75, 3.00; 6.20, 5.92 | 2.74, 2.64, 2.67; 4.26 to 4.34 |
| code reply with the Swift adapter | 59.29 (3.26 a pass) | 59.25 (3.16 a pass) |
| exact, 300 tokens | 34.29 | 33.23 (drafting 2.51 ms a pass against 4.15) |
| never waiting against exact's 250 tokens: the same most likely token; KL | 96.8%; 1.86e-2 | 98.0%; 1.32e-2 |

At 32,768 (32,801 tokens) the code reply wrote 61.77 tok/s at 3.17 tokens a pass (one run): the
drafts lost cost more than the steps gain.

- **The code reply gains 3 to 7%**, from both sides of the list: the draft steps are 0.3 to 0.5 ms a
  pass shorter, and VRAM holds 96 more experts, which serve 0.6 points more of the picks (the layers
  40.4 to 40.9 ms a pass against 42.0 to 42.6).
- **Prose loses drafts**: 2.64 to 2.74 tokens a pass against 2.75 and 3.00, and with the adapter the
  code reply's 3.16 against 3.26. Neither gains; one prose run lost 9%. A list by token number covers
  prose too thinly, and the records' texts (some 20,000 tokens) are too few
  to rank a list by counts; another engine for this model builds its list of 40,525 tokens from a
  corpus (`docs/prior-art.md`, "Strata").
- **Exactness.** Off unless set, so nothing moves: the gates above were run without it. Set, exact
  mode writes the same tokens (100 passes of 3.00 tokens both ways); never waiting it is no further
  from exact on the code reply (above), and stands in for fewer picks or as many on every text measured.
- **Not measured:** a Claude Code session; a list ranked by counts over a large corpus; a list that
  adds the tokens of the conversation itself.
