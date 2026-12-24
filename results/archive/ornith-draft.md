# Ornith-1.5-35B-A3B's drafting block: what it drafts, what a pass costs, what it would give

Status: the engine no longer runs Ornith-1.5 (Ornith-1.5-35B-A3B, Ornith-1.5-122B) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone. The K-quant kernels it measured stay (`engine/src/kquants.rs`, `kquant_kernels.rs`).

**Status:** the drafting block of Ornith-1.5-35B-A3B (what it drafts, what a pass of several positions costs, what it would give), studied in the lab on 2026-11-28 and built into the engine on 2026-11-29. Sections 1 to 6 are the study before the build; section 7 is the build and what it measured, and the "In short" list marks which of its lines is which. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Main sections: [In short](#in-short) · [2. How good the drafts are](#2-how-good-the-drafts-are) · [4. The prediction](#4-the-prediction) · [7. Built](#7-built-the-block-in-the-engine-and-the-35bs-replies-written-with-it)

The 35B file carries a drafting block after its 40 layers (block 40, llama.cpp's `nextn`; `docs/qwen35moe.md`
section 7): one attention layer and a MoE of 256 experts that read the token just written and the model's
output-normed hidden state at the position before, and give the logits of the token after it. With it the engine
could write several tokens a pass. Whether that pays rests on two things this record measures: how often the
block's draft is the token the model then writes, and what a pass over several positions costs in the engine as it
is. No engine source was changed for it: the block runs in the lab's reference (`lab/qwen35_draft.py`, on top of
`lab/qwen35.py`), and the passes were timed with the engine's own commands. Measured 2026-11-28 on main `3d96161`
(the passes and the block's prose run again on `cdbbeaf`, section 3), one rig job at a time on the PC of `rig.json`,
with other jobs between them, so no timing here is a speed of record. No control was run.

## In short

- **Built** (section 7, 2026-11-29): the engine runs the block, drafting the lab's at every chain and step of a check
  file, and writes the 35B's replies with it with `--draft 3`, the same tokens: the code reply of record at 144 to
  148 tok/s where main writes 126 to 128, prose at 126 to 130 where main writes 117 to 125; the code prompt reads 16%
  slower with it, so it is off by default. What follows of this list is the study before the build.
- **The block is proven against llama.cpp.** llama.cpp b12675 runs it from the model's own file (`--spec-type
  draft-mtp`, no second file); the lab's block drafts what llama.cpp drafts at 23 of 24, 23 of 23 and 23 of 23 rounds
  (steps 1, 2, 3) on prose and at 21 of 21, 21 of 21 and 20 of 20 on code. The one difference is a near tie (our first
  two 0.150 nats apart, llama.cpp's draft our second).
- **Its drafts are good**: greedy, its first draft is the model's next token at 90% of the positions of a code reply,
  93% of the code inside a reply that thinks, 80% of prose and 79% of thinking. Three drafts a pass give 3.19, 3.30,
  2.57 and 2.59 tokens a pass (2.89 over all 1,300 positions of four texts). Drawn at the file's sampling (temperature
  1.0, top-p 0.95, top-k 20) the first draft is kept at 82% of the positions by the engine's rule and 84% by the usual
  rule (min(1, p/q)); tokens a pass fall by 4% over the four texts (1 to 7% by kind).
- **A pass of several positions is dear in the engine today**: a step is 8.6 ms, a run of 2 positions 13.3 ms, of 3
  14.6, of 4 16.0, of 8 20.6, each with every position's output about 2 ms more. A short run costs about 11.0 ms plus
  1.2 ms a position: its fixed part is above a whole step's, because the K-quant products of a short run compute 8
  positions whatever its length, at 100 to 140 GB/s of weights where a step's run at 400 to 480.
- **So, built on today's pieces, the block would give +6%** on a mix of the four texts (123 tok/s against 115.7 in
  the same setting), +13% on code and 2% less on prose and thinking. **With short runs as fast as their bytes
  allow it would give +27%, and with the draft step's best tokens found on the GPU +46%** (169 tok/s in the same
  setting; about 149 tok/s against the run of record's 104 to 106). The best plan in every case: draft up to 3 while
  the block's confidence stays at 0.5 or above.
- **Verdict: build it, after the short-run products** (a kernel of 2 and 4 positions a workgroup beside the one of
  8), which by itself would make runs of 2 to 4 positions cheaper; the block itself is one attention layer and a MoE
  of kernels the engine has. Expected with both: about +40% written tok/s on these texts against the run of record
  (+25% with the short runs alone, +6% with neither), in exact mode, greedy or drawn, the text unchanged.

## 1. The block in the reference

`lab/qwen35_draft.py` computes the block as llama.cpp b12675's `graph_mtp` does (`src/models/qwen35moe.cpp`:521-699)
and drafts as its driver does (`common/speculative.cpp`, `common_speculative_impl_draft_mtp`, 1793-2323: for
`qwen35moe` "a single trained MTP head"):

```
ê  = RMS(row t_q of token_embd) ⊙ nextn.enorm          the model's own embedding (the file has no nextn.embed_tokens)
Ĥ  = RMS(H) ⊙ nextn.hnorm                               H: the model's h_out at q - 1 (t_h_nextn, qwen35moe.cpp:226-230); zeros at q = 0
x  = nextn.eh_proj · [ê ; Ĥ]                            [2048 + 2048 -> 2048], the embedding's half first (ggml_concat(e_norm, h_norm, 0))
x += Attn_40(RMS(x) ⊙ attn_norm)                        an attention layer of section 5, its own keys and values, RoPE at q
x += MoE_40(RMS(x) ⊙ post_attention_norm)               its own router, 8 of its 256 experts, its shared expert
H' = RMS(x) ⊙ nextn.shared_head_norm                    what its next step reads in H's place
logits = output.weight · H'                             the model's own output matrix (no nextn.shared_head_head)
```

Every position the model runs goes through the block once, paired with h_out of the position before (llama.cpp's
catch-up, `process`): that fills its cache. A pass that has just written t_q drafts with step 1 at q on (t_q, h_out at
q - 1), and step s at q + s - 1 on (draft s - 1, H' of step s - 1), each the best of its ten most likely.

```
$PYCPU -I lab/qwen35_draft.py tensors $MORN35       # a rig job: the header only
$PYCPU -I lab/qwen35_draft.py selfcheck             # no model
```

`tensors`: block 40 of 41 holds the 20 tensors llama.cpp's `load_block_mtp` asks for, of the dims it asks (attention:
`attn_q` [2048, 8192] Q4_K, `attn_k` [2048, 512] Q4_K, `attn_v` [2048, 512] Q6_K, `attn_output` [4096, 2048] Q4_K, the
two head norms [256]; MoE: router [2048, 256] F32, gate and up [2048, 512, 256] Q4_K, down [512, 2048, 256] Q6_K, the
shared expert of 512; `nextn.eh_proj` [4096, 2048] Q4_K, `enorm`, `hnorm`, `shared_head_norm` [2048] F32), 0.547 GB,
and neither `nextn.embed_tokens` nor `nextn.shared_head_head`, so its rows are `token_embd`'s and its logits
`output.weight`'s. `selfcheck`: a chain's steps read what the cache's next positions read (random weights), and
eh_proj takes the embedding's half first.

**Against llama.cpp.** llama.cpp's server on the 35B file with the block drafting three tokens a pass, at `-lv 5` so
that its log holds every draft with its three best candidates (the parse is `lab/qwen4_mtp_llama.py`'s), greedy, 64
tokens after each of two prompts; then the lab's exact pass over each prompt and reply and the block on it:

```
$PYCPU -I lab/qwen35_draft.py llama $MORN35 $D/llama-mtp 64 prose=engine/fixtures/qwen-ref-prose-tokens.bin code=engine/fixtures/qwen-ref-code-tokens.bin
$PYCPU -I lab/qwen35.py run $MORN35 $D/llama-mtp-prose-tokens.json $D/llama-mtp-prose-main 160 --routing --logits-from 46   # and code, 55
$PYCPU -I lab/qwen35_draft.py run $MORN35 $D/llama-mtp-prose-main $D/llama-mtp-prose-draft.pt
$PYCPU -I lab/qwen35_draft.py compare $D/llama-mtp-prose-draft.pt $D/llama-mtp prose                                     # and code
```

(The server: `-ngl 99 --cpu-moe -c 4096 -t 8 -nr -fit off -np 1 -ub 2048 -b 2048 --ctx-checkpoints 0 --cache-ram 0
--spec-type draft-mtp --spec-draft-n-max 3 -lv 5`, its working set held to 12 GiB from its start, started and ended
inside its rig job. Each step is one rig job.)

| prompt, then 64 written | llama.cpp's rounds | the same draft at step 1, 2, 3 | the draft's probability over its ten best, ours less llama.cpp's | llama.cpp's reply is our model's most likely token |
|---|---|---|---|---|
| prose, 46 tokens | 24; 72 drafted, 38 kept, 2.58 tokens a pass | 23 of 24, 23 of 23, 23 of 23 | mean −0.0037, at most 0.254 (69 drafts) | at 62 of 63 positions |
| code, 55 tokens | 21; 62 drafted, 42 kept, 3.00 a pass | 21 of 21, 21 of 21, 20 of 20 | mean −0.0039, at most 0.193 (62) | at 63 of 63 |

The round that differs (prose, at position 90): llama.cpp drafts 2702 (p 0.260) then 5839 (0.186), we 5839 (0.216)
then 2702, 0.150 nats apart. llama.cpp rounds the model's activations to 8 bits (`results/archive/ornith.md`), and the block
then runs on another h_out; near ties are where the two may part, as for Flash-Next's head (`results/drafting.md` section
7). The prose reply's one position off our most likely token (92) is the one where llama.cpp parts from itself
(`results/archive/ornith.md`). llama.cpp's server wrote these at 31.68 and 25.77 tok/s with its log at its most verbose; it was
not run without the block in this study.

## 2. How good the drafts are

**The texts**: the engine's own exact replies, written as the run of record writes (the most likely token; 1.2 GB
spare, 10 GB of RAM, a context of 2,048, the warm-up of 1,200 tokens), each kept with its routing:

| text | prompt | written | rows | written at |
|---|---|---|---|---|
| code | the code prompt of record (1,354 tokens of Rust) | 250 tokens of Rust | 250 code | 102.15 tok/s |
| prose | the gate's prose prompt (46 tokens) | 250 | 250 prose | 105.70 |
| think | a chat request, thinking on (37 tokens) | 400 | 90 thinking, 310 code inside it | 99.74 |
| think2 | a chat request, thinking on (72 tokens) | 400 | 359 thinking, 41 code | 103.45 |

(`KEYHOLE_TIMES=1` was set; the run of record without it writes 104 to 107 tok/s. The two requests, each one user
message rendered as the 35B's template renders it, up to its generation prompt `<|im_start|>assistant\n<think>\n`:
"Write a Python function merge_intervals(intervals) that merges overlapping intervals and returns them sorted, with
a docstring and a short test." and "In a Rust program, a loop pushes items onto a Vec while it iterates over the same
Vec, and the build fails with error E0502 (cannot borrow as mutable because it is also borrowed as immutable). Explain
why the borrow checker refuses it and which ways around it keep the program correct." A reply that thinks is split by
its code fences: the rows inside ``` are "thinking's code", the others "thinking".) Then the lab's exact pass over
each text and the block on it, chains of three from every written position. The lab's most likely token is the
engine's written one at all 1,296 positions that can be checked.

```
KEYHOLE_SPARE_GB=1.2 KEYHOLE_TIMES=1 $E run $MORN35 $C/ornith-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 2048 --ram-gb 10 --save $D/code-kept.bin --learn $D/code-routing.bin
$PYCPU -I lab/qwen35_draft.py kept $D/code-kept.bin $D/code-tokens.json
$PYCPU -I lab/qwen35.py run $MORN35 $D/code-tokens.json $D/code-main 160 --routing --logits-from 1354    # 82 s; prose 43 s, think 52, think2 54
$PYCPU -I lab/qwen35_draft.py run $MORN35 $D/code-main $D/code-draft.pt                                   # 9 to 12 s each
$PYCPU -I lab/qwen35_draft.py accept $D/code-draft.pt:code $D/prose-draft.pt:prose $D/think-draft.pt:fences $D/think2-draft.pt:fences
```

(A chat prompt's tokens: `$E tokens $MORN35 "$TEXT" > IDS`, then `lab/qwen35_draft.py first IDS 0 $D/think-prompt.bin`.)

**Greedy** (temperature 0). α_s: the share of rows whose step-s draft is the model's most likely token, among those
whose earlier drafts were. The accepted run: of a chain of three, how many drafts in a row the model writes, row by
row. Tokens a pass: 1 + the mean accepted run, row by row; and the passes greedy decoding makes along a whole text.

| kind | rows | α₁ | α₂ | α₃ | accepted run of 3: 0, 1, 2, 3 | tokens a pass with 1, 2, 3 drafts | along the text |
|---|---|---|---|---|---|---|---|
| code | 250 | 226/250 = 0.904 | 185/226 = 0.819 | 134/185 = 0.724 | 9%, 16%, 21%, 54% | 1.90, 2.65, 3.19 | 1.89, 2.58, 3.09 |
| thinking's code | 351 | 0.934 | 0.847 | 0.721 | 7%, 14%, 22%, 57% | 1.93, 2.73, 3.30 | |
| prose | 250 | 199/250 = 0.796 | 124/199 = 0.623 | 67/123 = 0.545 | 20%, 30%, 23%, 27% | 1.80, 2.30, 2.57 | 1.80, 2.23, 2.43 |
| thinking | 449 | 354/449 = 0.788 | 229/353 = 0.649 | 132/228 = 0.579 | 21%, 28%, 21%, 30% | 1.79, 2.30, 2.59 | |
| all four texts | 1,300 | 0.852 | 0.738 | 0.655 | 15%, 22%, 22%, 41% | 1.85, 2.48, 2.89 | 1.85, 2.45, 2.82 |

The first draft fails a fifth of the time on prose and thinking and a tenth on code; its third draft, given the first
two were right, is right at 55 to 72%. Of thinking's 449 rows, 359 are of one text (think2).

**Drawn.** Two rules, at the file's sampling and at temperature 0.6, both with top-p 0.95 and top-k 20 as the
engine's sampler draws (`sampling.rs`: weights at the temperature, the top-k, then top-p): **the engine's rule**
(greedy drafts, a draft kept where the model's draw is it: the chance is p(d), the model's probability of the draft
after the sampler; `qwen4.rs` `write`), and **the usual rule** (a draft drawn from the block's own distribution after
the same sampler, kept with min(1, p/q): the chance is the sum of min(p, q)). Step 1 is exact at every row; steps 2
and 3 are measured at the rows whose greedy drafts before them are the text's tokens. Tokens a pass are a lower bound
row by row (a chain the text no longer checks counts as ending there).

| kind | engine's rule, step 1 at 1.0: mean; share of rows at 0.9 or more, below 0.1 | steps 2, 3 | usual rule, step 1: mean; at 0.9 or more, below 0.3 | steps 2, 3 | tokens a pass with 3 drafts: engine's, usual; at 0.6 |
|---|---|---|---|---|---|
| code | 0.875; 78%, 4% | 0.793, 0.705 | 0.896; 73%, 1% | 0.776, 0.679 | 3.04, 2.95; 3.12, 3.06 |
| thinking's code | 0.921; 87%, 4% | 0.844, 0.718 | 0.926; 81%, 3% | 0.825, 0.679 | 3.25, 3.15; 3.28, 3.24 |
| prose | 0.771; 63%, 11% | 0.598, 0.510 | 0.782; 53%, 11% | 0.577, 0.507 | 2.46, 2.38; 2.52, 2.47 |
| thinking | 0.740; 54%, 9% | 0.620, 0.560 | 0.782; 47%, 7% | 0.632, 0.576 | 2.42, 2.39; 2.51, 2.50 |
| all four | 0.821; 69%, 7% | 0.718, 0.639 | 0.843; 62%, 5% | 0.708, 0.624 | 2.77, 2.70; 2.84, 2.80 |

The step-1 chances' quartiles, engine's rule at 1.0: code 0.92, 1.00, 1.00; prose 0.59, 1.00, 1.00; thinking 0.51,
0.94, 1.00 (`accept` prints each step's full histogram, bins of 0.1, 0.3, 0.5, 0.7, 0.9). Drawing costs the block
little: with three drafts and the engine's rule, tokens a pass fall by 4% over the four texts at the file's
temperature (1 to 7% by kind) and by 2% at 0.6 (1 to 3%). The usual rule keeps more first
drafts (0.843 for 0.821) and fewer later ones; it needs the block's distribution and gives the same text as without
the block only in distribution, where the engine's rule gives it for the same seed (`results/drafting.md` section 12):
it is not worth its change.

**What a run of positions reads.** Distinct experts of w consecutive written positions, a layer, from the lab's
picks of the four replies:

```
$PYCPU -I lab/qwen35_draft.py share $D/code-main:1354 $D/prose-main:46 $D/think-main:37
```

| positions w | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| distinct experts a layer (of 8 a position) | 8 | 13.17 | 17.61 | 21.62 | 34.91 |
| against one position | 1 | 1.646 | 2.202 | 2.702 | 4.364 |

About what Flash-Next's 10 of 512 give (2.69 at 4, `results/drafting.md` section 8). Code 2.721 at 4, prose 2.510,
think 2.810.

## 3. What a pass of K positions costs in the engine today

A checking pass is a short run (`Qwen4::step_inner`: up to 8 positions through the model layer by layer with the
step's hand-off, every position's output). The engine already runs such pieces when it reads a prompt with `--batch
K`, so `run --batch K --tokens 0` times them with nothing changed: a 480-token prompt read in pieces of K, each a
short run whose output is its last position's. `against --batch K` reads the same prompt with every position's output
(it compares with a file of llama.cpp's logits; here a file of zeros made for the purpose, `lab/qwen35_draft.py
zeros`, whose comparison means nothing). `timing --batch K` gives the GPU's part of a run alone, kernel by kernel. The
hot set: the experts the kept code text used most, pinned at 12 GB (5,882 experts, the room the block and three
copies of the recurrent state would leave of the 6,239 the run of record has) and still, so that every K sees the
same experts in VRAM; they serve 94.3% of the prompt's picks, where the written code reply had 93.4%.

```
for K in 1 2 3 4 8; do KEYHOLE_SPARE_GB=1.2 $E run $MORN35 $D/code-routing.bin $D/code-480.bin --tokens 0 --batch $K --ctx 2048 --ram-gb 10 --vram-gb 12 --still; done   # one rig job
for K in 1 2 3 4 8; do KEYHOLE_SPARE_GB=1.2 $E against $MORN35 $D/code-routing.bin $D/code-480.bin $D/zeros-480.gguf --batch $K --ctx 2048 --ram-gb 10 --vram-gb 12 --still; done
for K in 1 2 3 4 8; do KEYHOLE_SPARE_GB=1.2 $E timing $MORN35 $D/code-routing.bin --batch $K --ctx 2048 --ram-gb 10 --vram-gb 12 --still; done
#   code-480.bin: lab/qwen35_draft.py first engine/fixtures/qwen-code-prompt.bin 480; zeros-480.gguf: lab/qwen35_draft.py zeros 480
```

| K | a pass, one output: ms | × a step | of it GPU and hand-offs, CPU experts | with every output: ms (more) | the GPU alone (`timing`), a run: ms | of it the K-quant products: Q4_K, Q6_K ms (GB/s of weights) |
|---|---|---|---|---|---|---|
| 1 | **8.64** (115.73 tok/s) | 1.00 | 7.5, 1.1 | 8.64 | 5.51 (with the output) | 1.59 (406), 1.32 with the output (479) |
| 2 | **13.31** | 1.54 | 11.6, 1.6 | 15.20 (+1.9 ± 0.3) | 13.46 | 6.42 (100), 2.00 (108) |
| 3 | **14.58** | 1.69 | 12.0, 2.4 | 16.55 (+2.0 ± 0.4) | 14.46 | 6.45 (100), 1.83 (117) |
| 4 | **15.95** | 1.85 | 12.8, 2.8 | 18.73 (+2.8 ± 0.6) | 15.60 | 6.12 (105), 1.64 (131) |
| 8 | **20.59** | 2.38 | 15.2, 5.6 | 24.1 (+3.6 ± 1.2) | 18.64 | 4.72 (137), 1.52 (141) |

(A pass: the prompt's seconds over its pieces, from the tok/s `run` prints. `against` prints its seconds to a tenth
and they include its comparison, which costs the same at every K: the column takes `against`'s K = 1 less `run`'s,
5.1 ms a position, off every K, and the ± is the tenth's rounding. `timing`'s products are of the layers' 0.645 GB of
Q4_K and 0.215 GB of Q6_K, at K = 1 also the output matrix's 0.417 GB, each timed in one run. The prose and think
texts' hot sets, read the same way on their own first 288 and 432 tokens (VRAM serving 99.1% and 94.7% of their
picks), give 8.51, 13.41, 14.70, 16.00, 20.42 ms and 8.65, 13.39, 14.92, 16.06, 20.53 ms.)

- **Fixed and growing.** For 2 to 8 positions a pass is 11.0 ms + 1.21 ms a position (least squares; at most 0.14 ms
  off), against 8.64 ms for a whole step: the fixed part is 2.4 ms above a step, and each position adds 1.2 ms (0.6 on
  the GPU's side, 0.6 the CPU's experts). Every position's output adds about 2 ms a pass more.
- **Why the fixed part is so large.** A short run's K-quant product computes 8 positions whatever the run's length
  (`kquant_kernels.rs` PRODUCT with T = k::TB = 8: "one past the run is computed again, not written"), and so reads
  the layers' weights at 100 to 140 GB/s where a step's kernel reads them at 400 to 480 (`timing`): a run of 2 spends
  6.4 ms on the Q4_K products a step spends 1.6 ms on. Every position's output goes through the same kernel for the
  output matrix's 0.417 GB, which would account for most of its 2 ms (at 110 to 140 GB/s that is 3.0 to 3.8 ms, at a
  step's 479 GB/s 0.87). Flash-Next showed the same, its first extra position costing 7 ms (`results/drafting.md`
  section 13).
- **The bits.** `verify` on the gate's 54 positions with the prose text's hot set gives the hash `43b528ed1c1375ca`
  and all 2,160 picks at K = 1, 2, 3, 4 and 8: a checking run computes a step's bits, so a block would leave the text
  exactly the text without it.

```
for K in 1 2 3 4 8; do KEYHOLE_SPARE_GB=1.2 $E verify $MORN35 $D/prose-routing.bin $C/ornith-35b/model-check-ornith-35b.bin --batch $K --ctx 2048 --ram-gb 10 --vram-gb 12 --still; done
```

**Again on main `cdbbeaf`** (the pictures' work, merged in after the runs above): the same `run` loop at K = 1, 2, 4
gives 116.13, 150.82 and 249.01 tok/s, a step 8.61 ms and passes of 13.26 and 16.06 ms (8.64, 13.31, 15.95 before),
the same shares of picks. On that tree's lab the block's run on the prose text gives the same drafts, picks and
log-probabilities as before, and `lab/qwen35.py` makes the 35B's gate file again to the byte (its pass over the 110
tokens behind it, then `model-check ... 54`, `cmp` with `$C/ornith-35b/model-check-ornith-35b.bin`).

## 4. The prediction

A pass that drafts k tokens costs pass(k + 1) + the draft steps it ran + the block's catch-up, and writes 1 + its
accepted run. `predict` takes every row of the four texts as a pass with each plan, greedy and drawn (the engine's
rule, its lower bound). The draft step is not measured on this model: Flash-Next's head's is 1.0 ms on the GPU's
clock and 1.9 ms of the pass, its logits read back and its ten best found by the CPU (`qwen4.rs`, the module's notes),
and the 35B's block reads about as much a step (its output matrix 0.417 GB of Q6_K at a step's 479 GB/s is 0.87 ms;
the rest of the block about 41 MB, its 8 experts in VRAM): 1.9 ms as it is wired, 1.0 with the ten best found on the
GPU. The catch-up is taken at 0.1 ms a written token (a position's entry is the block's input and its keys and
values: some 6 MB of weights a pass).

```
T="$D/code-draft.pt:code $D/prose-draft.pt:prose $D/think-draft.pt:fences $D/think2-draft.pt:fences"
$PYCPU -I lab/qwen35_draft.py predict $T --pass 8.64,15.20,16.55,18.73 --step 1.9     # A; B: --step 1.0
$PYCPU -I lab/qwen35_draft.py predict $T --pass 8.64,11.84,13.04,14.24 --step 1.9     # C; D: --step 1.0
```

Tok/s in the setting of section 3 (a plain step 8.64 ms, 115.7 tok/s), the plan of the best floor beside drafts of
1, 2 and 3 always ("floor 0.5": draft while the product of each draft's probability over the block's ten best stays at
0.5 or above, at most 3; a pass that drafts nothing still pays the step that fell short):

| plan | code | thinking's code | prose | thinking | all four, greedy | drawn at 1.0 | at 0.6 |
|---|---|---|---|---|---|---|---|
| plain | 115.7 | 115.7 | 115.7 | 115.7 | 115.7 | 115.7 | 115.7 |
| A. today's passes, a draft step of 1.9 ms: 1, 2, 3 drafts | 110, 129, 129 | 112, 132, 133 | 104, 111, 104 | 103, 112, 105 | 107, 120, 117 | 105, 117, 112 | 106, 119, 115 |
| A, floor 0.5 | **130 (+13%)** | 136 (+17%) | 113 (−2%) | 113 (−3%) | **123 (+6%)** | 120 (+4%) | 122 (+5%) |
| B. today's passes, a draft step of 1.0 ms, floor 0.5 | 146 (+26%) | 152 | 126 | 126 | **138 (+19%)** | 134 (+16%) | 136 |
| C. short runs at a step's speed (pass 8.64, 11.84, 13.04, 14.24 ms), 1.9 ms, floor 0.5 | 157 (+36%) | 164 | 134 | 134 | **147 (+27%)** | 144 (+24%) | 146 |
| D. C with a draft step of 1.0 ms, floor 0.5 | **180 (+56%)** | 189 | 153 (+33%) | 153 (+32%) | **169 (+46%)** | 165 (+42%) | 167 |

(C and D are estimates: a step and then 1.2 ms a further position, as measured, with every output's 2 ms kept,
although the same kernels carry most of it. The floor of 0.5 is the best, or within 1% of the best, in every column;
0.3 and 0.7 lose up to 5%. Three drafts always are within 1% of it on code and lose 4 to 8% on prose and thinking;
one draft always loses everywhere.)

- **Against the run of record** (104 to 106 tok/s): its written tokens pay about 0.6 ms more each than these prompt
  steps (the moves, 0.29 ms; the caller's choice and its copy of the logits; `results/archive/ornith.md`), which a pass pays
  once for each token it writes, too. Plan A then gives +6% (about 111 tok/s), B +18% (123), C +25% (131), D +42%
  (149), on the four texts together, greedy; drawn at the file's sampling 3 to 4 points less.
- **The best plan**: build the short-run products first, then the block with its best tokens found on the GPU, and
  draft up to 3 while its confidence stays at 0.5 or above. Code and the code inside thinking gain most (+51% to +57%
  in D against the run of record), prose and thinking about +30%.
- On today's pieces the block pays only on code. The two things that turn it are the short-run products (A to C: +21
  points on all four) and the draft step (C to D: +19).

## 5. What a build needs, and what carries over from Flash-Next's head

Flash-Next's head is wired in `engine/src/qwen4.rs` (`Head`, `head_run`, `drafts`, `head_top`, `write`,
`take_back`; `--head FILE [--draft K] [--sure P]`; `results/drafting.md` sections 12 to 14). For the 35B's block:

- **Carries over as it is**: the pass (`write`: drafts, one checking run with every position's output, the caller's
  `pick` asked position by position, the positions past the first refused one taken back), the floor (`sure`), the
  catch-up after every run of the model, the way the head's run uses the layers' buffers between two of the model's
  runs, and the take-back of the recurrent state in a ring of copies (k::RING inside CONV and DELTA, the kernels the
  35B already runs; its load makes 1 copy, a block with 3 drafts needs 4: 65.9 MB of VRAM each). The attention
  layers' keys are written again before they are read, as for Flash-Next. The context's checkpoints (`keep`,
  `rewind`) carry the head's input of the position before beside the recurrent state (`carried`: `Head::last`); for
  the block that is one h_out, 8 KB, and its cache, filed by position, needs nothing more.
- **Simpler**: the block is in the model's own file (block 40, Q4_K and Q6_K, the kernels of an attention layer and a
  MoE the engine has), and reads the model's own `token_embd` (already in RAM) and `output.weight` (already in VRAM),
  where Flash-Next's head has its own Q4_0 copies of both (`Head::table` 358 MB of RAM, a second output matrix in
  VRAM). Its input is one stream: one product of eh_proj [4096 -> 2048] where Flash-Next's head takes the residual's
  half once for each of four streams (`Head::fan`), and no mixers (`hc_*`). Its attention is dense: no indexer keys
  in its cache (Flash-Next's `Head::state` holds four buffers, this one two: 4 KB a position in f32). Its last norm
  is `nextn.shared_head_norm`, then the model's output product.
- **Different input**: the block reads h_out = RMS(x) ⊙ output_norm of the position before, the input of the model's
  output matrix, where Flash-Next's head reads the four-stream residual before the output mixer (`Head::last`, and x
  shifted a row). A checking run's every-output job computes it for every position (its first job writes h, then the
  logits product); a prompt's piece computes the output of its last position only, and the catch-up needs h_out at
  every position: `head_run`'s `back` (the first job of the every-output run over the piece's positions) is how
  Flash-Next's head gets its rows, and does it here as well.
- **To gain**, in order: (1) short runs of 2 to 4 positions at a step's speed: the K-quant product with 2 and 4
  positions a workgroup beside 8, chosen by the run's length (`kq::product(kind, rows, positions)` takes any count),
  for the layers and the output matrix: plan A to C; (2) a draft step's best tokens found on the GPU, without its 1
  MB of logits read back and scanned by the CPU: C to D; (3) a pass that drafts nothing taken as a step: today's
  `write` gives it a checking run of one position, whose output goes through the short-run kernel.
- **Room**: the block's 0.547 GB and three more copies of the recurrent state, 0.198 GB, are some 365 experts of VRAM
  (6,239 to about 5,870), which section 3's hot set of 5,882 already reflects; its cache is 8 MB at 2,048 positions and
  134 MB at 32,768. Its 256 experts could live in RAM instead, 8 a draft step on the CPU with a hand-off: not priced.

## 6. What is not tested

- (Of this study, before the build of section 7.) The block in an engine: no build. Its draft step (1.9 and 1.0 ms),
  its catch-up (0.1 ms a token) and passes with short runs at a step's speed (plans C and D) are estimates from
  Flash-Next's head and from the parts measured here.
- Acceptance rests on four replies, 1,300 positions, all written greedily; the drawn chances are the greedy texts'
  distributions, exact for the first draft and lower bounds past it. Thinking's 449 rows come from two replies, 359
  of them from one. Contexts past 1,604 positions were not run.
- The every-output cost has the precision of `against`'s tenth of a second (± 0.3 to 1.2 ms a pass).
- llama.cpp's comparison: two short texts (110 and 119 positions), greedy; llama.cpp without the block was not run.
- The block's experts in RAM; more than three drafts; the 122B file's block (1.63 GB); never waiting (this model never
  waits for the drive).
- No control was run.

## 7. Built: the block in the engine, and the 35B's replies written with it

Measured 2026-11-29 on this tree with main `f39e725` merged, one rig job at a time on the PC of `rig.json`, main's
executable of the same hour beside this one in every job that compares them. `E` is this tree's executable. No control
was run.

**In short**

- **The engine's block is the lab's.** On a check file of the gate's 110-token prose text (`lab/qwen35_draft.py check`:
  the block's chains of three from every position, on the lab's exact pass), every draft, every list of ten in order
  and every set of experts is the lab's at 110 chains and 3 steps; log-probabilities within 2.5e-5 nats; the
  attention's input, the MoE's input and H' within 2.8e-6 of their size; its cache filled in runs of 8 has the bits
  the chains leave; the ten best as the GPU finds them for a draft step are the CPU's tokens and logits at 330 of 330
  steps.
- **The text is the text without the block**: greedy, the run of record's 100 tokens on code and on prose are main's
  in every run below; pinned and still (`--vram-gb 9 --still --save`), the same 59,602,468 bytes, every written token's
  logits included, with the block and without. Drawn (`--temperature 1 --top-p 0.95 --seed 1`), the rule is Flash-Next
  head's (`results/drafting.md` section 14): at each position of a checking run the caller draws once, with the next
  number of its generator, from the model's logits there; a draft stays while it is the draw, and the first draw that
  is not ends the pass. So every written token is a draw of the model given the tokens before it with the number a
  step would have used: the same text for the same seed where the logits are a step's bits (pinned and still: the
  same 59,602,468 bytes on the code prompt and 59,597,236 on prose, with the block and without), and the model's
  distribution over seeds. The drawn run of record kept main's 100 tokens too (57.31 and 58.46 tok/s: without a
  top-k the sampler weighs most of the vocabulary every token; `run --top-k` is read as the indexer's budget too,
  which this model refuses, on main as here).
- **It writes faster on both replies of record** with `--draft 3`, and is off by default. The run of record as recorded (with
  `KEYHOLE_TIMES=1`), main's executable and this one in turn in one job: code 126.47 against 140.36 tok/s (+11%), prose
  116.85 against 126.11 (+8%). Without `KEYHOLE_TIMES`, in five jobs of the same hour: code 125.6 to 128.4 on main
  against 143.6 to 148.0; prose 117.5 on main against 126.6 to 129.9; a reply of 250 tokens of code 130.4 against
  157.3 (+21%, before the few submissions below). Code 2.50 tokens a pass, prose 2.22. The target of 150 tok/s on the
  code reply is not reached with three drafts; four drafts reach 148.4 to 152.3 there and lose 4% on prose.
- **What it takes of VRAM**: 373 experts' room (6,171 to 5,798 on the code prompt): the block's 0.547 GB, three more
  copies of the recurrent layers' state (0.198 GB), its cache (4 KB a position) and the embeddings' rows of a batch.
- **A prompt reads 16% slower with it**, so it is off by default (a session reads far more than it writes): the code
  prompt of 1,354 tokens at 667 to 679 tok/s, where main reads it at 791 to 794. Most of it is the recurrent layers'
  four copies of their state, not the block's cache or its VRAM (the second round, below).

**What was built**

- **The block** (`engine/src/qwen35.rs`): block 40 of the file loaded as Flash-Next's head is, a `Head` that runs on
  the layers' buffers between two of the model's runs (`docs/qwen35moe.md` section 7): BLOCK_IN (ê and Ĥ, normed, side
  by side), eh_proj, one attention layer with a cache of its own, a MoE on its 256 experts, all of them in VRAM in the
  hot set's layout, H' and the model's output matrix. `--draft K` (3; 0: not loaded) and `--sure P` (0.5) set the plan;
  `--head` names no other file for this model. The recurrent layers' state has K + 1 copies (k::RING), so that a pass
  can be taken back to any of its positions.
- **The pass** (`qwen4.rs` `write`, `drafts`, `take_back`, as for Flash-Next's head): up to K drafts while the product
  of each one's probability among the block's ten best stays at P; one run of the model over the token and its
  drafts, every position's output; the caller's pick at each position decides what stays, the rest is taken back. A
  pass that drafts nothing is a plain step, with the commands the step before made for it (`step_inner`'s made-ahead
  commands), where Flash-Next's pass ran a checking run of one position. The checkpoints carry the block's h_out of the
  position before (`carried`), and the recurrent state in all its copies.
- **The draft step's ten best on the GPU** (qwen35.rs TOP10): 80 bytes come back, not the vocabulary's logits; two
  rounds, 64 workgroups and then one, where one workgroup scanning 248,320 logits kept a compute unit waiting on its
  reads: a draft step 1.00 ms on the GPU's clock, where it took 1.65.
- **A greedy caller's most likely token on the GPU** (ARGMAX, `Qwen4::write_most_likely`, which `run` uses when it
  takes the most likely token and keeps no logits): four bytes a position, by the order of `f32::total_cmp`, of equal
  ones the last, as `most_likely` (a test replays both kernels' rounds on the CPU against `most_likely` and
  `head_top`'s order). Without the block this build writes 126.0 to 129.1 tok/s and main 122.7 to 129.0 in the same
  jobs: within the runs' spread.
- **A pass's moves made while the next pass's first draft step runs** (`moves_made`), where they kept the GPU idle about
  a millisecond a pass of four: 138.7 and 140.4 tok/s for 134.7 to 138.8.
- **A run nobody made ahead in a few submissions** (`step_inner`): a checking run's layers go in submissions of 1, 2, 4,
  8, 16 and the rest, each made while the GPU runs the one before, where they went one a layer, 40 of the GPU's gaps
  of some 49 µs. The same build with and without it, in turn: 144.8 against 139.9 tok/s on code, 142.6 against 136.8
  with `KEYHOLE_TIMES`; the commands and the bits are the same (the 35B's gate with `--batch 8`, `94559c10398e2a9d`).

**The proof**

```
$PYCPU -I lab/qwen35.py run $MORN35 PROSE-110.json STATE 120 --routing            # the gate's 110 tokens ($C/ornith-35b/prose-tokens.bin as JSON)
$PYCPU -I lab/qwen35_draft.py check $MORN35 STATE CHECK.bin                       # 9,045,112 bytes, 110 positions, 3 steps; 12 s
$E mtp $MORN35 $C/ornith-35b/warm-wiki-300.bin $MORN35 CHECK.bin --vram-gb 9 --ram-gb 10 --out OURS.bin
$PYCPU -I lab/qwen4_mtp_check.py compare CHECK.bin OURS.bin                        # the same comparison, by the lab
```

`mtp` takes the model's own file as the head's when the model is a qwen35moe, and holds the block alone against the
lab: each row's chain run on the file's inputs, each step on its own draft, the probes taken between the cache's part
and the rest. The file's smallest gaps between a draft and the token after it are 0.15, 0.010 and 0.0025 nats (steps
1, 2, 3), all far above what the two computations differ by.

| step | the same draft | the same ten in order | the same experts | log-probabilities off by at most | attention's input, MoE's input, H' off by at most |
|---|---|---|---|---|---|
| 1 | 110 of 110 | 110 of 110 | 110 of 110 | 2.1e-5 | 3.9e-7, 1.2e-6, 1.9e-6 |
| 2 | 110 of 110 | 110 of 110 | 110 of 110 | 2.5e-5 | 9.6e-7, 1.7e-6, 1.7e-6 |
| 3 | 110 of 110 | 110 of 110 | 110 of 110 | 1.8e-5 | 1.1e-6, 2.8e-6, 2.4e-6 |

**The speeds** (the run of record: `KEYHOLE_SPARE_GB=1.2 $E run $MORN35 $C/ornith-35b/warm-wiki-1200.bin PROMPT --tokens
100 --ctx 2048 --ram-gb 10`, the code prompt of record and the gate's prose prompt; without `KEYHOLE_TIMES`; each line
one job, the runs in turn; every run's 100 tokens main's)

| | code: main | code: this build | prose: main | prose: this build |
|---|---|---|---|---|
| main `4e78e4a` merged, a run a layer a submission | 129.23, 127.84 | 142.99, 142.50 | 125.06, 125.90 | 125.89, 133.18 |
| main `f39e725` merged, a few submissions | 128.36; 125.60 | 143.55; 146.19, 144.80, 147.95 | 117.48 | 127.61; 127.52, 129.90 |
| the same, four drafts | | 148.44, 149.43, 152.32 | | 123.28, 122.73, 125.25 |
| the same, two drafts | | 146.92 | | 134.52, 137.14 |
| floors 0.3 and 0.7 (three drafts) | | 143.16, 140.09 | | 130.79, 122.14 |
| 250 tokens of code (`4e78e4a`, a run a layer a submission) | 130.43 | 157.28 | | |

The best number of drafts follows the text: code gains from a fourth (2.86 tokens a pass for 2.50), prose loses
(the drafts it keeps are the same, 2.22 a pass, and the fourth costs its time) and gains from two. Three at 0.5 is
the plan's and stays the default.

**A pass's budget** (`KEYHOLE_TIMES=1`, the same runs; main writes 126.47 and 116.85 tok/s so, this build 140.36 and
126.11; ms a pass, by the positions its checking run had; a pass of one is a plain step after a draft step that fell
short):

| code | passes | tokens a pass | all of it | drafting (steps) | the layers on the CPU's clock | the output until in RAM | taking back | GPU: up to the picks, VRAM experts, idle, output |
|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 1.00 | 12.6 | 1.42 (1) | 9.38 | 0.53 | 0.05 | 4.02, 1.93, 2.93, 0.80 |
| 2 | 8 | 1.62 | 18.6 | 3.95 (2) | 13.08 | 0.87 | 0.07 | 5.50, 2.87, 4.59, 0.80 |
| 3 | 9 | 2.78 | 18.6 | 4.48 (3) | 12.50 | 0.89 | 0.10 | 6.26, 3.49, 2.71, 0.85 |
| 4 | 15 | 3.60 | 19.7 | 4.48 (3) | 13.53 | 0.92 | 0.11 | 6.73, 4.31, 2.42, 0.86 |
| **prose** | | | | | | | | |
| 1 | 6 | 1.00 | 13.5 | 1.41 (1) | 10.07 | 0.27 | 0.05 | 3.73, 1.77, 4.13, 0.80 |
| 2 | 16 | 1.94 | 14.9 | 3.03 (2) | 10.30 | 0.86 | 0.09 | 4.77, 2.61, 2.90, 0.80 |
| 3 | 12 | 2.33 | 18.9 | 4.18 (3) | 13.04 | 0.91 | 0.09 | 5.79, 3.18, 4.03, 0.85 |
| 4 | 11 | 3.18 | 22.4 | 4.64 (3) | 16.11 | 0.87 | 0.12 | 6.19, 3.89, 5.93, 0.86 |

A token of main's on the same runs: 7.54 ms on the CPU's clock (GPU 7.18: 3.75 up to the picks, 1.90 VRAM experts,
0.74 idle, 0.79 output). Passes by the drafts each made and kept, code: none made 8; one made 8 (5 kept); two made 9
(7 kept both); three made 15 (11 kept all three). Prose: 6; 16 (15 kept); 12 (6 kept both); 11 (4 kept all three).

- **A draft step is 1.0 ms on the GPU's clock and 1.4 to 1.5 ms of the pass**: the output matrix's 0.417 GB is 0.87 of
  it; the rest is the step's submission and the 80 bytes' way back. Three steps are 4.5 ms of a pass of 19.7.
- **A pass of one position costs 12.6 ms** where a plain step costs 7.5: the draft step that fell short (1.4), and a
  step whose CPU makes the next step's commands slower than a step after a step does (6.0 ms of encoding for 1.8 to
  2.3; below).
- **The CPU's experts grow with the positions** (0.64, 1.95, 3.23, 3.61 ms on code at 1 to 4), and so does the GPU's
  wait for them: what four positions share is the GPU's fixed part, not RAM's experts.

**What was tried and did not help**

- **A checking run's commands made ahead for each length** (`ahead_for`, the made-ahead commands of a step extended to
  checking runs, made for any position, as the next pass's position follows how many drafts stay): all four lengths,
  120.72 and 121.10 tok/s on the code reply; the longest alone, 134.35, 139.72, 135.79; the last run's length, 155.49
  for 157.28 on 250 tokens; the next step's alone, 136.43, 134.67, 138.75, 140.40. Making a length's commands costs
  the CPU 1.4 to 2.0 ms, and at times five to ten times that (a layer's making up to 1.1 ms where it is 0.04 to 0.07),
  in a pass where the CPU's parts are what the GPU waits on; one submission saves some 2 ms of the GPU's gaps. The few
  submissions above save most of that for no making ahead. Taken: the next step's commands alone, as before.
- **The ten best and the most likely token in one workgroup**: 0.65 ms of a 1.65 ms draft step on one compute unit.

**The gates** of the first round, on its merged tree with the block on: `cargo test` 144 passed; the 35B's `verify ... --vram-gb 9
--still` all 2,160 picks, KL −3.6e-10, `94559c10398e2a9d` with 4,412 experts in VRAM a token at a time and with `--batch
8`; its `back` the same bits at 9 of 9 rows, `d7527b2c71fc4689` (its replies written in passes); with a picture all 4,240
picks, `5acf0e9fb653037c`; Qwen3.8-Flash-Next's `verify` all 2,208 picks, KL 1.3e-9, `f6619eb5c28cdb77` with 3,255
experts, and written with its head (`--head MTP --steps 46 --batch 1024 --ctx 2048 --vram-gb 7`) 18 passes, 28 of 30
drafts kept, `f1cf5e16b255d9c3`, the hash of record.

**The second round** (main `681c7ba` merged: the model at any context and served, its prompt read by expert). The
block's attention runs on the layers' segmented kernels now (the first sub-run of `attend_scores_run`, `attend_segment`
and `attend_combine`, on its own cache), and `serve` and `chat` load the block as `run` does (`block_flags`):
`lab/serve.py tools` on the 35B at temperature 0 (`--vram-gb 9 --still --ctx 4096 --ram-gb 10`) gave the same 1,159
bytes of transcript, each reply's whole reasoning, call and answer, started with `--draft 3` and with `--draft 0`, the
call written at 85.3 tok/s against 67.1 and the answer at 101.3 against 77.3. The slower prompt was mostly neither the
block's cache nor its VRAM but the recurrent layers' four copies of their state. On the code prompt (`--tokens 8`, one
run each): 667.09 tok/s with the block, 791.58 without it, 771.25 without it and with its VRAM taken from the experts
(`KEYHOLE_SPARE_GB=1.96`: 5,800 experts), 682.56 without it and with four copies (a local change, not kept), 793.95 on
main's executable; the catch-up took 11.4 ms of the CPU and 11.6 of the GPU (timed with waits around it, a local change,
not kept). With the delta rule's walk down a column written in place where a position's copy is the one it leaves
(`qwen4_kernels.rs` DELTA, a local change of a dozen lines), the prompt read in turn in one job, twice, at 801.89 and
800.93 tok/s with the block and 824.01 and 823.83 without it, 2.7% apart; but the walk compiles to other arithmetic, and
the 35B's hashes moved (`b3641edcc4c1cd4b` for `94559c10398e2a9d` a token at a time and with `--batch 8`, `back`'s
`ec6dde64f3b08289`, the picture's `2c6772b9f941d3b3`; every pick and the KL as before; Flash-Next's was not run with
it), as with the state held in registers (`results/archive/ornith.md`, "The
delta rule with its state in registers, priced"). Not taken: a prompt reads 16% slower with the block, so the block is
off by default and `--draft 3` turns it on. Keeping the bits would take the pieces' own convolution and delta rule built
with one copy, run on the ring's first copy (the state moved there before a piece, the ring left there after it): some
30 to 40 lines, not built. The gates on this tree, the block off: `cargo test` 145 passed; the 35B's
`94559c10398e2a9d` a token at a time and with `--batch 8`, `back`'s `d7527b2c71fc4689`, the picture's
`5acf0e9fb653037c`, the long single-step check's `10a43a1bbc456bd8` (4,106 positions, 164,240 picks, 53 s);
Qwen3.8-Flash-Next's `f6619eb5c28cdb77`, and with its head `f1cf5e16b255d9c3` (18 passes, 28 of 30 drafts kept).

**What is not tested**

- `chat` with the block; `serve` on one reply of a tool's round trip only (the second round).
- The block past 2,048 positions: its attention is the layers' since the second round, not checked against the lab
  there; its cache is 4 KB a position.
- Thinking, and the server's sampling in a session; drawn tokens on the replies of record only (below).
- The 122B file's block (1.63 GB); the block's experts in RAM; never waiting.
- A plan that follows the text (fewer drafts on prose, more on code), suggested by the table above.
- No control was run.

## The names

`MAIN`, `C`, `E`, `PYCPU`, `MORN35` as in `results/README.md`; `D=results/cache/draft35` (not shipped). Each command
above that loads the model or imports torch is one rig job; the lab's pass over the code text took 82 s, the others
under 60.
