# Drafts: the head's, and those copied from the context

Tokens guessed ahead and checked by the model: by its drafting head, and from what the context holds.

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/drafting-history.md).

- The model checks every draft, so the most likely text is the text without them ([copied drafts](#drafts-copied-from-the-context-a-file-written-again-at-240-toks-for-125-the-prompts-of-record-as-before-2026-12-04), [the head's](#the-drafting-heads-list-with-the-tokens-the-context-holds-keyhole_head_seen-2026-12-15-off-unless-set)).
- The files in 4 to 6 bits draft up to 7 tokens a pass (`--draft 8`): the first three from a confidence of 0.5, later ones at 0.9 ([the head](#what-holds-today), [the later ones](#deeper-drafts-with-the-head-of-2026-12-07-up-to-8-a-pass-where-the-head-is-sure-2026-12-08), [the first](#the-heads-floor-on-the-files-vram-and-ram-hold-05-2026-12-09)).
- Where text is drawn, `KEYHOLE_REJECT=1` keeps the head's drafts by rejection sampling: some 2.5% on the same passes, and another text for a seed ([rejection](#the-heads-drafts-kept-by-rejection-sampling-built-some-25-on-the-same-passes-inside-the-spread-of-direct-runs-2026-12-10)).
- The head drafts over 32,768 tokens and those the context holds (`KEYHOLE_HEAD_LIST=32768`, `KEYHOLE_HEAD_SEEN=4096`; [the list](#the-drafting-heads-list-with-the-tokens-the-context-holds-keyhole_head_seen-2026-12-15-off-unless-set)).
- Drafts are copied from the context where its last tokens were seen before: a file written again went at 239.81 tok/s for 125.40 on the 4-bit-experts file, and since passes copy up to 15 of them at 563 for 437 on UD-IQ4_XS ([up to 15](writing.md#a-passs-commands-past-wgpu-the-next-layer-read-ahead-by-the-layers-that-wait-and-passes-of-up-to-16-2026-12-24), [copied](#drafts-copied-from-the-context-a-file-written-again-at-240-toks-for-125-the-prompts-of-record-as-before-2026-12-04)). Never waiting they are off ([there](#copied-drafts-never-waiting-off-by-default-on-both-models-2026-12-04)).
- On Flash-Next the head writes the code reply at 60.3 to 61.3 tok/s for 50.6 to 50.9 without it ([its head](#the-head-that-proposes-further-tokens-researched-not-in-the-engine)).

## Qwen3.8-Flash-Next's multi-token-prediction head

This page is the reference for the model's multi-token-prediction (drafting) head: what it is, how
llama.cpp uses it, what it bought there, and what it costs and gives in this engine. Its sections are dated
records, and the early ones were written before the engine had the head. Current: since 2026-11-30 the default
mode `qwen` runs with the head wherever its file is (`KEYHOLE_HEAD=0` turns it off); today's speeds are in
[results/archive/now-to-0.1.25.md](archive/now-to-0.1.25.md) and "The head in a session" in [results/drafting.md](#qwen38-flash-next-numbers).

### What holds today

As of 2026-12-11, checked against the engine's code (`engine/src/qwen4/draft.rs`, `lookup.rs`, `step.rs`, `open.rs`)
and the launchers (`chat.sh`, `app/engine/modes.mjs`); the numbers are those of [docs/benchmarks.md](../docs/benchmarks.md) and of
"What holds today" in [results/archive/writing-history.md](archive/writing-history.md#what-holds-today) and
[results/archive/writing-history.md](archive/writing-history.md#what-holds-today-1). The table after this section gives each section's standing.

**The head** is one sparse-attention layer with experts of its own, run on the model's last residual and the next
token's embedding, and again on its own residual for each further draft ([section 3](#3-what-it-computes)). The engine
runs it on the GPU with the model's own kernels (`head_run`), keeps its cache as an attention layer's, and the CPU
decodes a token's row of its embedding from the head's file in RAM. Both models have one:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| the head's file | `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` ([section 2](#2-the-file)) | `mtp-Qwen4-35B-A3B-Q8_0.gguf`, unsloth's release of 2026-12-07 (a file of its size or its 4-bit copy's with other bytes, the release before, drafts fewer tokens a pass and is said at the load and by `engine inspect`); the words of the files in 4 to 6 bits take its 4-bit copy made on this PC, where it is there ([qwen4-35b.md](../docs/qwen4-35b.md) sections 7 and 9) |
| where it is on | `qwen` (never waiting, the default) and `qwen-exact`, where its file is (`KEYHOLE_HEAD=0`: off) | every word, where its file is |
| drafts a pass | 3 at most (`DRAFT`, `engine/src/qwen4.rs`) | 3 on the 8-bit files; up to 7 on the files in 4 to 6 bits (`--draft 8`, cut to a run of 8 positions less the pass's own token) |
| the confidence a pass drafts on at (the product of its drafts' probabilities among the head's ten best) | 0.3 never waiting; exact 0.7, and 0.8 where the reply is drawn and no call is being written (`SURE`, `SAMPLED`) | the 8-bit files as Flash-Next; the files in 4 to 6 bits the first three drafts from 0.5 (`KEYHOLE_SURE`, `KEYHOLE_SURE_DRAWN`), the later ones at 0.9 (`KEYHOLE_DEEP`), and none past the third where the reply is drawn and no call is being written |
| the head's logits over a list of tokens | no: over all 248,320 (measured, and not kept as the default) | the first 65,536 and the special tokens (`KEYHOLE_HEAD_LIST=65536`); the first 32,768 where the row below holds |
| the list also holding the tokens the context comes to hold | off, not tried | in the exact words of the files in 4 to 6 bits (`KEYHOLE_HEAD_SEEN=4096` beside a list of the first 32,768): 1.5% more written on the code reply and 2.4% deep in a long session, one text written again ([results/drafting.md](#the-drafting-heads-list-with-the-tokens-the-context-holds-keyhole_head_seen-2026-12-15-off-unless-set), "The drafting head's list with the tokens the context holds") |
| drafts copied from the context | in `qwen-exact` | in every exact word |
| rejection sampling where the reply is drawn | off | in the exact words (`KEYHOLE_REJECT=1`) |

- **A pass** ([section 12](#12-the-drivers-rules-for-the-engine); `Qwen4::write` in `step.rs`, `Qwen4::drafts` in
  `draft.rs`): the head drafts while its confidence holds; the model checks the pass's token and its drafts in one run
  of up to 8 positions (16 where the drafts are copied, [since 2026-12-24](writing.md#a-passs-commands-past-wgpu-the-next-layer-read-ahead-by-the-layers-that-wait-and-passes-of-up-to-16-2026-12-24)), each with a step's bits ([section 13](archive/drafting-history.md#13-a-checking-run-as-the-engine-now-runs-it-and-what-it-shares-2026-11-25-night)).
  The pass keeps the drafts that the model's own token, or the caller's draw, agrees with, in order, and writes the
  model's token where they part. What is not kept is taken back: its positions leave the caches, and the recurrent
  layers' state is the copy kept after the last position that stays, one copy a draft (`k::RING`). With a step's
  logits and a fixed seed the text is the text without the head ([section 14](archive/drafting-history.md#14-the-head-under-the-servers-sampling-and-what-a-pass-costs-where-a-token-never-waits-2026-11-27)).
  With `KEYHOLE_REJECT=1` a drawn reply's drafts are drawn from the head's ten best and kept by rejection sampling: the
  reply is distributed as without the head, and a seed gives another text.
- **Behind the output**: the head's catch-up of a checking run's positions runs on the GPU behind the run's output,
  while the CPU reads the logits; so does the next pass's first draft step, on a guess of the most likely token
  (`KEYHOLE_GUESS`, both models; [results/drafting.md](#built-the-first-draft-step-on-a-guess-keyhole_guess)).
  Where the head's list is used, its further steps run on the GPU one after another with no word from the CPU between
  them (`Chain`, `KEYHOLE_CHAIN`; [results/drafting.md](#a-passs-draft-steps-in-a-chain-on-the-gpu-and-the-turnaround-between-two-passes-2026-12-08)).
  The CPU keeps by its own rule exactly the drafts it would have made.
- **Drafts copied from the context** (`lookup.rs`, built on 2026-12-04, section 13): where the context's last 2 to 32
  tokens were seen before, the tokens that followed are proposed, up to 7 a pass, while the chance the engine counts by
  the match's length stays at its floor; a long match drafts with no step of the head's.

**The numbers that stand.** Qwen4-35B-A3B's UD-IQ4_XS file, release 0.1.8, the code prompt's reply of 3,000 tokens:
249.40 tok/s with the head, 111.82 without; 711 passes of 16.8 ms, 4.22 tokens a pass; of a pass of four positions'
14.9 ms, drafting 1.42; on the code reply at 0.1.8, 2,289 of the head's 2,796 drafts kept. Where the reply is drawn,
1.8 to 2.2 tokens a pass, 142 to 174 tok/s on the 4-bit-experts file; rejection sampling some 2.5% more on the same
passes. Flash-Next, release 0.1.3 (2026-12-08): the code reply of 3,000 tokens at 61.47 tok/s never waiting and 36.00
exact, with the head; Claude Code sessions 53.8 tok/s, 3.19 tokens a pass, 79% of the drafts kept (2026-12-04); the
code reply of 250 tokens without the head 50.6 to 50.9 (2026-11-30).

### The sections, by standing

"Holds": what the engine does today, as the section says. What lost has its record in
[negative-results.md](../docs/negative-results.md), "Several tokens a pass".

| section | standing |
|---|---|
| [1. In one paragraph](#1-in-one-paragraph) | holds as a description of the head; its "In short" is the estimate of 2026-11-25 |
| [2. The file](#2-the-file) | holds: Flash-Next's head file; Qwen4-35B-A3B's is in [qwen4-35b.md](../docs/qwen4-35b.md) section 7 |
| [3. What it computes](#3-what-it-computes) | holds (`draft.rs`, `head_run`) |
| [4. How llama.cpp uses it](archive/drafting-history.md#4-how-llamacpp-uses-it) | a reading of llama.cpp b12675, which section 12 turned into the engine's rules |
| [5. The DFlash draft, and how it differs](archive/drafting-history.md#5-the-dflash-draft-and-how-it-differs) | a study, not built: measured once in llama.cpp (section 6) and not pursued ([results/files.md](files.md#downloaded-models)) |
| [6. Measured with llama.cpp](archive/drafting-history.md#6-measured-with-llamacpp) | history: llama.cpp's runs of 2026-11-25 |
| [7. The lab's reference of the head, and what our exact model accepts](#7-the-labs-reference-of-the-head-and-what-our-exact-model-accepts) | holds: `lab/qwen4_mtp.py` is the head's reference |
| [8. What it would buy in our engine, and what it would take](archive/drafting-history.md#8-what-it-would-buy-in-our-engine-and-what-it-would-take) | history: the plan of 2026-11-25, built since |
| [9. Not checked](archive/drafting-history.md#9-not-checked) | of 2026-11-25; sampling was measured since (section 14), and rejection sampling built for Qwen4-35B-A3B |
| [10. Recommendation](archive/drafting-history.md#10-recommendation) | history: what was advised before the head was built |
| [11. The head's check file, for the engine](#11-the-heads-check-file-for-the-engine) | holds: what `engine mtp` meets; Qwen4-35B-A3B's in [qwen4-35b.md](../docs/qwen4-35b.md) section 7 |
| [12. The driver's rules, for the engine](#12-the-drivers-rules-for-the-engine) | holds as the engine's rules; the floors and the depth as above, rejection sampling built where the reply is drawn |
| [13. A checking run as the engine now runs it, and what it shares (2026-11-25, night)](archive/drafting-history.md#13-a-checking-run-as-the-engine-now-runs-it-and-what-it-shares-2026-11-25-night) | its short runs hold; its arithmetic is of its day; the copied drafts it proposed were built on 2026-12-04 (`lookup.rs`) |
| [14. The head under the server's sampling, and what a pass costs where a token never waits (2026-11-27)](archive/drafting-history.md#14-the-head-under-the-servers-sampling-and-what-a-pass-costs-where-a-token-never-waits-2026-11-27) | history: its loss in the default mode was overturned on 2026-11-30; of the lighter head it priced, the list of tokens was built (`KEYHOLE_HEAD_LIST`) and the experts in 2 bits were not |

Sections:

- [What holds today](#what-holds-today)
- [The sections, by standing](#the-sections-by-standing)
- [1. In one paragraph](#1-in-one-paragraph)
- [2. The file](#2-the-file)
- [3. What it computes](#3-what-it-computes)
- [4. How llama.cpp uses it](archive/drafting-history.md#4-how-llamacpp-uses-it)
- [5. The DFlash draft, and how it differs](archive/drafting-history.md#5-the-dflash-draft-and-how-it-differs)
- [6. Measured with llama.cpp](archive/drafting-history.md#6-measured-with-llamacpp)
- [7. The lab's reference of the head, and what our exact model accepts](#7-the-labs-reference-of-the-head-and-what-our-exact-model-accepts)
- [8. What it would buy in our engine, and what it would take](archive/drafting-history.md#8-what-it-would-buy-in-our-engine-and-what-it-would-take)
- [9. Not checked](archive/drafting-history.md#9-not-checked)
- [10. Recommendation](archive/drafting-history.md#10-recommendation)
- [11. The head's check file, for the engine](#11-the-heads-check-file-for-the-engine)
- [12. The driver's rules, for the engine](#12-the-drivers-rules-for-the-engine)
- [13. A checking run as the engine now runs it, and what it shares (2026-11-25, night)](archive/drafting-history.md#13-a-checking-run-as-the-engine-now-runs-it-and-what-it-shares-2026-11-25-night)
- [14. The head under the server's sampling, and what a pass costs where a token never waits (2026-11-27)](archive/drafting-history.md#14-the-head-under-the-servers-sampling-and-what-a-pass-costs-where-a-token-never-waits-2026-11-27)

What the head that ships beside the model is, how llama.cpp uses it to write more than one
token per pass of the main model, what that bought on this PC, and what it would buy in our
engine. Written in the terms of `docs/qwen4exp.md` (the model), whose sections are cited as
"model §n".

**Status (2026-11-25).** Written from code, then checked by running it: llama.cpp b12675 with
the head on three chat requests (§6), and `lab/qwen4_mtp.py`, the lab's reference of the head
on top of `lab/qwen4.py`, which drafts what llama.cpp drafted (§7). Added the same evening,
for the engine that will build it: the head's check file and what agreement to expect (§11),
the driver's rules with a rule for how many to draft (§12), and §8's arithmetic again with
main's numbers of that evening. Later, with the head in the engine: a checking run as the engine
runs it (§13), and the head under the server's sampling, with where a pass's time goes where a
token never waits (§14, 2026-11-27). Sources:

- llama.cpp b12675 (`tools/llama.cpp/src-b12675`): `src/models/qwen4exp.cpp` (`load_arch_tensors`,
  `graph_mtp`, the trunk's `h_nextn`), `common/speculative.cpp` (`common_speculative_impl_draft_mtp`,
  the DFlash drivers), `common/sampling.cpp` (`common_sampler_sample_and_accept_n`),
  `tools/server/server-context.cpp` (drafting, verifying, checkpoints), `src/llama-graph.cpp`
  and `common/common.h` (`n_rs_seq`, the recurrent snapshots), `conversion/qwen4exp.py` and
  `conversion/qwen.py` (`_QwenMtpMixin`: what the converter did to the `mtp.*` tensors),
  `src/models/dflash.cpp`, `src/models/dflash2.cpp`, `docs/speculative.md` (llama.cpp's own files).
- The sidecar's header, read with `lab/gguf_bytes.py` `header()` (§2).
- The model's `config.json` and transformers' `modeling_qwen4_exp.py` in `tools/qwen4exp-ref/`:
  the config describes the head (`"mtp": {"num_hidden_layers": 1, "layer_types":
  ["full_attention"], "hybrid": true}`, `mtp_use_dedicated_embeddings: false`); the modelling
  file has no head at all and drops the checkpoint's `mtp.*` weights on load
  (`_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]`). So there is no reference forward of the
  head in transformers; llama.cpp's is the only one read here. vLLM's and SGLang's were not read.
- The model card (https://huggingface.co/Qwen/Qwen3.8-Flash-Next, fetched 2026-11-25): "MTP: 1
  layer, trained with multi-steps", "4B MTP" parameters beside 125B and 51B of n-gram table. It
  gives no acceptance figures and no serving flags for speculative decoding.

### 1. In one paragraph

The head is a 49th layer. It takes the main model's four-stream residual after its last layer
at position q − 1 and the embedding of the token at q, mixes the two into a new four-stream
residual, runs one sparse-attention layer with its own 512 experts on it, and gives logits for
the token at q + 1: the token the main model will write from q, guessed without running the
main model on the token at q. It also gives its own residual, which takes the place of the
main model's in its next step, so the same layer applied again guesses q + 2, then q + 3. The
main model then checks all the guesses in one batch of positions and keeps the longest run it
agrees with, plus one token of its own. At temperature 0 the result is the main model's own
text (up to arithmetic, §4); what it saves is passes of the main model, and what it costs is a
batch of positions in each pass and a few passes of the head.

**In short.** The head is 2.2 GB (its own 512 experts, 1.42 GB, and copies of the embedding
and the output matrix). In llama.cpp on this PC it made code 1.6 to 1.7 times faster and
prose slower (3.62 and 2.42 tokens a pass); the control, Qwen3.8-27B (a model the engine no longer runs), gains 2 times on code with its
own. The lab's reference drafts what llama.cpp drafts. In our engine, by arithmetic on
measured parts, it would give +7 to +16% on prose and +31 to +61% on code in exact mode,
because a verify batch of 4 positions reads 2.7 times the experts of one (§8). With main's
parts of the evening and the head's confidence choosing how many to draft: exact 21.3 tok/s
to 26.8 on prose and 33.0 on code, never waiting 32.3 to 41.9 and 52.8, once a batch call
no longer pays 24 ms of hand-offs (§8, §12).

### 2. The file

`models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf`, 2,199,652,640 bytes, the
head as llama.cpp's converter writes it (`convert_hf_to_gguf.py --mtp`, "Export only the
multi-token prediction (MTP) head as a separate GGUF": the `mtp.*` tensors plus the embedding
and the output matrix, nothing of the 48 layers, no n-gram table). Architecture `qwen4exp`,
`block_count` 49, `nextn_predict_layers` 1, `recurrent_layers` ending in False (layer 48 is
attention; the converter writes `compress_ratios` 4 for it, so it has an indexer), the same
constants as the model otherwise; no `ple.*` keys. Every tensor (dims innermost first, as
model §1):

| tensor | dims | type | bytes |
|---|---|---|---|
| `token_embd.weight` | [2560, 248320] | Q4_0 | 357,580,800 |
| `output.weight` | [2560, 248320] | Q4_0 | 357,580,800 |
| `blk.48.nextn.enorm.weight` | [2560] | F32 | 10,240 |
| `blk.48.nextn.hnorm.weight` | [10240] | F32 | 40,960 |
| `blk.48.nextn.eh_proj.weight` | [5120, 2560] | Q4_0 | 7,372,800 |
| `blk.48.hc_attn_norm.weight` | [10240] | F32 | 40,960 |
| `blk.48.hc_attn_down_inject.weight` | [10240, 324] | Q4_0 | 1,866,240 |
| `blk.48.hc_attn_up.weight` | [320, 10240] | Q4_0 | 1,843,200 |
| `blk.48.attn_q.weight` | [2560, 12288] | Q4_0 | 17,694,720 |
| `blk.48.attn_k.weight`, `attn_v.weight` | [2560, 512] | Q4_0 | 737,280 each |
| `blk.48.attn_q_norm.weight`, `attn_k_norm.weight` | [256] | F32 | 1,024 each |
| `blk.48.attn_output.weight` | [6144, 2560] | Q4_0 | 8,847,360 |
| `blk.48.indexer.q_proj.weight` | [2560, 512] | BF16 | 2,621,440 |
| `blk.48.indexer.k_proj.weight` | [2560, 128] | BF16 | 655,360 |
| `blk.48.indexer.q_norm.weight`, `k_norm.weight` | [128] | F32 | 512 each |
| `blk.48.hc_ffn_norm.weight` | [10240] | F32 | 40,960 |
| `blk.48.hc_ffn_down_inject.weight` | [10240, 324] | Q4_0 | 1,866,240 |
| `blk.48.hc_ffn_up.weight` | [320, 10240] | Q4_0 | 1,843,200 |
| `blk.48.ffn_gate_inp.weight` (router) | [2560, 512] | F32 | 5,242,880 |
| `blk.48.ffn_gate_exps.weight`, `ffn_up_exps.weight` | [2560, 640, 512] | Q4_0 | 471,859,200 each |
| `blk.48.ffn_down_exps.weight` | [640, 2560, 512] | Q4_0 | 471,859,200 |
| `blk.48.ffn_gate_shexp.weight`, `ffn_up_shexp.weight` | [2560, 640] | Q4_0 | 921,600 each |
| `blk.48.ffn_down_shexp.weight` | [640, 2560] | Q4_0 | 921,600 |
| `blk.48.ffn_gate_inp_shexp.weight` | [2560] | F32 | 10,240 |
| `blk.48.nextn.hc_head_norm.weight` | [10240] | F32 | 40,960 |
| `blk.48.nextn.hc_head_down.weight` | [10240, 320] | Q4_0 | 1,843,200 |
| `blk.48.nextn.hc_head_up.weight` | [320, 10240] | Q4_0 | 1,843,200 |
| **32 tensors** | | | **2,188,705,792** |

By kind: the 512 experts 1,415,577,600 (2,764,800 each, the main model's size: Q4_0 and
IQ4_NL both store 32 weights in 18 bytes); the embedding and the output matrix 357,580,800
each; everything else 57,966,592. That is 3.9 billion weights, the card's "4B MTP".

- **The embedding and the output matrix are copies of the main model's** (the checkpoint's
  `mtp_use_dedicated_embeddings: false`; the converter keeps `embed_tokens` and `lm_head` in
  an MTP-only file), here at Q4_0 where the main file has Q8_0. The head's own parts are the
  normalizations, `eh_proj`, the layer and the last mixer.
- Norm weights are used as stored, as in the main file (model §1): llama.cpp multiplies by
  them directly.

`bash "$MAIN/rig.sh" qwen-mtp 60 $PYCPU -I lab/gguf_bytes.py MTP_FILE` lists the same tensors
(as groups `blk.N.*`, one tensor each here) with their types and sizes; the bytes above are
dims × the type's bytes per 32 weights (model §2), and sum to the file's tensor data.

### 3. What it computes

Position q of the head is the main model's position q; the head reads:

- the token t_q (an id), and
- H = the main model's residual x after layer 47 at position q − 1 (model §4.2 step 7 of the
  last layer, before the output mixer of model §4.3), all four streams, 10,240 numbers.
  At q = 0 there is none: llama.cpp gives zeros to its first request, and to every later one
  the last residual the request before left behind (`pending_h` is never reset); the lab
  gives zeros.

```
e      = row t_q of the head's token_embd                (Q4_0 [2560, 248320])
ê      = RMS(e) ⊙ enorm                                  enorm [2560]
Ĥ_s    = RMS(H_s) ⊙ hnorm_s                              s = 0..3, hnorm [10240] per stream (model §1)
x_s    = W_eh · [ê ; Ĥ_s]                                eh_proj [5120 → 2560]: inputs 0..2559 take ê
```

The four streams start different here (the main model's start equal, model §4.1): each is the
same embedding beside its own stream of H. (The checkpoint has two matrices, `fc_embedding`
and `fc_hidden`; the converter concatenates them, so W_eh·[ê; Ĥ_s] = fc_embedding·ê +
fc_hidden·Ĥ_s.)

Then one layer, numbered 48, exactly as a sparse-attention layer of the model (model §4.2
steps 2 to 7, without the n-gram step): the mixer before the token mixer (`hc_attn_*`, model
§5), the sparse attention and its indexer (model §7, with the head's own cache of keys,
values and indexer keys, RoPE at position q), the write-back, the mixer before the MoE
(`hc_ffn_*`), the MoE with its own router, 10 of its own 512 experts and its shared expert
(model §9), the write-back. Then:

```
R      = x after the layer                               four streams, 10,240: the head's residual
h_out  = mixer of R with nextn.hc_head_norm, hc_head_down [10240 → 320], hc_head_up
                                                         (as the output mixer, model §4.3: no inject rows)
logits = W_out · h_out                                   the head's output.weight
```

**Drafting k tokens** from position p₀, where t_{p₀} is the token the main model has just
written from p₀ − 1 and h_{p₀−1} its residual there:

```
step 1:  the head at p₀       on (t_{p₀},  h_{p₀−1})  →  d₁ = argmax logits,  R₁
step j:  the head at p₀+j−1   on (d_{j−1}, R_{j−1})   →  d_j,                R_j
```

d_j guesses the token at p₀ + j. Every step puts its own entry into the head's cache at its
position; the layer is the same at every step (the card's "trained with multi-steps").

**The head's cache.** For its attention to see the context, every position the main model
runs (the prompt, and every token it accepts) also runs through the head as (t_q, h_{q−1}),
in a batch and without logits (`process()` in `common_speculative_impl_draft_mtp`, the
"catch-up"). So when a draft starts at p₀, the head's cache holds exactly the pairs (t_q,
h_{q−1}) of q < p₀ with the main model's h, and the first draft step is that same pair at p₀.
The cache is one attention layer: 2 × 256 keys, 2 × 256 values and an indexer key of 128 a
position, and a pooled key per 4 (model §11): 2.4 KB a position in f16, 78 MB at 32,768
positions (84 MB as llama.cpp lays it out). It has no recurrent state.

### 7. The lab's reference of the head, and what our exact model accepts

`lab/qwen4_mtp.py` is §3 on top of `lab/qwen4.py`: the head's weights from the sidecar,
decoded to f32, its layer run by `Qwen4`'s own mixer, attention, indexer and MoE (the head is
layer 48 to them), its input and output parts new. Given a finished `lab/qwen4.py` pass over
a sequence (its residual after layer 47 at every position, and its logits), `run` gives for
every position q what llama.cpp drafts from q: step 1 is the head over the whole sequence at
once, each position paired with the residual of the one before (zeros at 0), its cache filled
as llama.cpp's catch-up fills it; steps 2 and 3 run every chain at once, each reading the
cache up to its start and its own earlier steps (`chain_attention`, checked by `selfcheck`
against the cache's own attention: a chain step equals the next position when its input is
the same). Dense attention only: it refuses positions past 2,050.

```
PY=$PYCPU bash lab/qwen4-mtp-lab.sh prose      # lab/qwen4.py over llama.cpp's prompt and reply (1 rig job), then the head,
PY=$PYCPU bash lab/qwen4-mtp-lab.sh code       # its drafts against llama.cpp's, and acceptance (1 rig job)
bash "$MAIN/rig.sh" qwen-mtp 60 $PYCPU -I lab/qwen4_mtp.py selfcheck
```

The sequences are llama.cpp's own with the head (§6, `flash-mtp3-pc-a`), so that llama.cpp's
drafts can be lined up with the lab's position by position.

**Against llama.cpp's drafts**, every round llama.cpp drafted, step by step while the two
chains agree:

| request | first draft the same | second | third | where not |
|---|---|---|---|---|
| prose | 18 of 19 | 18 of 18 | 14 of 17 | near ties: our first two within 0.04, 0.07, 0.22 and 0.42 nats; llama.cpp's choice is our second or third |
| code | 13 of 13 | 12 of 12 | 12 of 12 | |

The probability llama.cpp gives the drafted token (over the head's top 10) and ours differ by
−0.011 on average, 0.18 at most (prose, 50 drafts), +0.001 and 0.08 (code, 37 drafts). The
two do not feed the head the same state: llama.cpp rounds the main model's activations to 8 bits, which moves its residual 10 to
20% by the last layer (model §14), and the head then runs on that. Near ties are where the
two may part, and they do; nowhere else.

**What our exact main model accepts**, teacher-forced on the same tokens (`accept`): α_i is
the share of positions where the head's i-th draft is our main model's argmax, among those
where the drafts before it were (counted only where the tokens of the sequence are our
model's argmax, so that our logits on them check the chain; llama.cpp's text left our argmax
at 3 of 47 prose positions, each a near tie: 0.09, 0.12, 0.15 nats; at the first of them,
reply token 7, llama.cpp without the head wrote our token):

| request (reply positions) | α₁ | α₂ | α₃ | tokens a pass, drafts of 1, 2, 3 (α) | the same, rounds walked along the reply |
|---|---|---|---|---|---|
| prose (47) | 36/47 = 0.766 | 21/35 = 0.600 | 14/20 = 0.700 | 1.77, 2.23, 2.55 | 1.78, 2.29, 2.29 |
| code (47) | 47/47 = 1.000 | 44/46 = 0.957 | 39/43 = 0.907 | 2.00, 2.96, 3.83 | 2.00, 3.00, 3.69 |

(Tokens a pass from α: 1 + α₁ + α₁α₂ + …. The walk runs the rounds greedy decoding would
run, from the first reply token, and goes on from the sequence's own token where our model
would have written another.) llama.cpp measured 2.42 and 3.62 with 3 drafts on the same
requests; our exact model gives 2.29 to 2.55 and 3.69 to 3.83: the same, within what 47
positions can tell. The head's confidence says
when: drafts it gave 0.95 or more (over its top 10) were accepted 49 times in 49; below 0.8,
20 of 29.

```
PY=$PYCPU; bash "$MAIN/rig.sh" qwen-mtp 60 $PY -I lab/qwen4_mtp.py accept $C/qwen-mtp/prose-head.pt 34   # 43 for code
```

### 11. The head's check file, for the engine

What `engine verify` is to the model (`lab/qwen4.py model-check`), this is to the head: the
lab's reference at every position of two texts, so that the engine's head can be compared
with it before the head drafts anything. Two files, in `results/cache/qwen-mtp/`:

| file | text | positions (prompt + written) | bytes |
|---|---|---|---|
| `mtp-check-prose.bin` | the prose request of §6: the prompt and llama.cpp's reply with the head | 82 (34 + 48) | 18,499,232 |
| `mtp-check-code.bin` | the code request of §6 | 91 (43 + 48) | 20,529,632 |

Both rest on exact passes made today with today's `lab/qwen4.py` (rotary angles in f32, as
transformers computes them): `prose-main-r32/`, `code-main-r32/` beside them.

**Layout**, little-endian, blocks in this order (T positions, S = 3 draft steps, H = 4
streams, D = 2,560, K = 10 tokens kept, U = 10 experts used; `lab/qwen4_mtp_check.py` holds
it as code, `blocks()`):

```
8 u32   T, S, H, D, vocabulary (248320), K, U, F (the first written position: the prompt's length)
u32     [T]          tokens      t_q
f32     [T][H][D]    h_in        what step 1 at q reads beside t_q: the main model's residual after
                                 layer 47 at q - 1, all four streams (zeros at q = 0)
u32     [T][2]       main_ids    the main model's two most likely next tokens at q (its argmax at q
                                 is what it writes at q + 1)
f32     [T][2]       main_logp   their natural log-probabilities over the vocabulary
then for each step s = 1, 2, 3 of the chain started at q:
u32     [T][K]       ids_s       the head's ten most likely tokens at step s, best first; ids_s[q][0] is the draft d_s
f32     [T][K]       logp_s      their natural log-probabilities over the vocabulary
f32     [T][D]       mix_s       the head's token-mixer input h (its first mixer's output, §3)
u16     [T][U]       picks_s     its experts, best first
f32     [T][D]       moe_s       its MoE input h'
f32     [T][H][D]    out_s       the residual it hands to step s + 1 (R_s of §3)
```

**What each row means.** Step s of row q sits at position q + s − 1 and reads (d_{s−1},
out_{s−1}) of the same row, with d_0 = t_q and out_0 = h_in[q]. Its attention reads the
head's cache at positions 0 … q, whose entry at q′ is step 1 of row q′ (the pair (t_q′,
h_in[q′]), as llama.cpp's catch-up fills it, §3), and the entries of steps 2 … s of its own
row. So the file is self-contained: an engine fed `tokens` and `h_in` alone computes every
block of it, without running the main model. The main model's own residuals are compared by
`engine verify`; here they are given, so that the head is compared alone.

**Commands.**

```
PY=$PYCPU bash lab/qwen4-mtp-check.sh prose           # exact pass (1 rig job) and the file (1 rig job); code the same
python -I lab/qwen4_mtp_check.py show $C/qwen-mtp/mtp-check-code.bin        # numpy only: no rig
python -I lab/qwen4_mtp_check.py accept $C/qwen-mtp/mtp-check-code.bin      # acceptance from the file alone
python -I lab/qwen4_mtp_check.py compare REFERENCE.bin OTHER.bin            # two implementations
python -I lab/qwen4_mtp_check.py selfcheck                                  # the layout read back
```

`accept` on the files alone gives §7's numbers exactly (prose α 36/47, 21/35, 14/20; code
47/47, 44/46, 39/43; the same walks). An engine that writes its own outputs in the same
layout (the inputs copied) is compared by `compare`; or the engine reads the file and makes
the same comparison in Rust, as `verify` does.

**What agreement to expect between two f32 implementations.** Measured with the lab against
itself, the head run on the prose pass made before today's change (rotary angles in f64):
its inputs `h_in` are 3.0e-6 apart (root of the mean square difference over the root of the
mean square, as `verify` measures, at most over the rows).

```
python -I lab/qwen4_mtp_check.py compare $C/qwen-mtp/mtp-check-prose.bin $C/qwen-mtp/prose-main.bin
```

| step | the same draft | the same ten, in order | the same experts | log-probabilities off by at most | mixer input, MoE input, residual out, off by at most |
|---|---|---|---|---|---|
| 1 | 82 of 82 | 82 of 82 | 82 of 82 | 6.0e-5 | 2.4e-6, 8.3e-6, 8.9e-6 |
| 2 | 82 of 82 | 82 of 82 | 82 of 82 | 1.5e-4 | 7.3e-6, 9.6e-6, 9.0e-6 |
| 3 | 82 of 82 | 82 of 82 | 82 of 82 | 1.9e-4 | 7.5e-6, 9.9e-6, 1.0e-5 |

So an engine fed the file's own inputs should meet it within about 1e-5 in every vector and
2e-4 nats in every log-probability, with every draft, every list of ten and every expert the
same, **except at ties**: where the file's own two candidates are closer than about 1e-3
nats, either is right. The files hold few: the smallest gap between a draft and the second
token is 1.9e-4 nats (prose, step 2, row 69: a tie), then 0.024 (code, step 2); inside the
lists of ten, neighbours come as close as 9e-5 (prose, step 3), so the order of the lower
ranks may swap. The experts' weights are not in the file; a differing pick at the tenth
rank is a tie if its weight and the eleventh's are within a few parts in a million (the
model's gate on 2,150 tokens met its first such tie at token 1,845, `results/drafting.md`).
`compare` prints, for every differing draft, how far apart the reference's first two were.

**What is not a tie.**

- *The main model's Q8_0 embedding and output matrix in place of the head's Q4_0 copies*
  (`lab/qwen4_mtp.py check ... --main-io`; a design the engine might choose, §8): another
  head. On prose: 4 of 82 first drafts differ, 6 of 78 second, 3 of 72 third; the lists of
  ten agree in order at 3 of 82; log-probabilities up to 0.98 nats apart, vectors 5e-2; 16
  rows pick other experts at step 1. It accepts no better (α 0.723, 0.697, 0.682 against
  0.766, 0.600, 0.700; drafts of 1: 1.66 tokens a pass against 1.78). The engine must use the
  sidecar's own `token_embd` and `output` to meet the file, or the file must be made again
  with `--main-io`.
- *A deliberate bug*: the head's logits taken through the main model's output mixer
  (`output_hc_*`) instead of its own (`nextn.hc_head_*`), a slip that reusing the main
  model's code invites (a scratch script, in the report). 13 of 82 first drafts differ, at
  gaps of the reference up to 2.2 nats; no list of ten agrees in order; log-probabilities up
  to 6.4 nats apart; acceptance falls (α₁ 0.660 for 0.766). Its vectors agree to 5e-6, its
  experts at every row: the file's blocks say where an error is, here after the residual.
- *llama.cpp* (§7), whose head reads a residual 10 to 20% away from ours because of its 8-bit
  activations: 4 drafts of 54 differ on prose, all at gaps under 0.42 nats.

### 12. The driver's rules, for the engine

What llama.cpp's MTP driver does (§4), written as the rules an implementation needs, with
what this document measured behind the choices.

**Writing at temperature 0.** A pass from position p₀, where t_{p₀} is the token the main
model wrote last and has not yet run: draft d₁ … d_k with the head (k by the rule below),
then run the main model once over the k + 1 positions p₀ … p₀ + k holding [t_{p₀}, d₁, …,
d_k]. Draft d_i is accepted when it equals the main model's argmax at position p₀ + i − 1
and every draft before it was accepted. The pass writes the accepted drafts d₁ … d_a and the
main model's own argmax at p₀ + a (the token after d_k when all k are accepted). That token
is t_{p₀′} of the next pass, p₀′ = p₀ + a + 1. The argmax must be the one a single step
takes (the same function, the same ties), and the batch must give the single step's bits,
as the engine's batches do (`results/drafting.md`: a step and a batch hash the same): then the
text is exactly the text without the head.

**Writing with sampling.** Keep the drafts greedy and check them by sampling: at each
position p₀ + i − 1 in order, draw the main model's token with the request's sampler from
its logits there; accept d_i if the draw equals it; at the first draw that differs, write
the draw and end the pass; after d_k, draw once more. Every written token is then a draw of
the main model given the tokens before it, the distribution is exactly the main model's, and
if the sampler takes one random number per written token, in order, the text is the same as
without the head for the same seed (llama.cpp's `common_sampler_sample_and_accept_n`; the
rejected draft takes no draw of its own). The other way, rejection sampling against the
head's distribution (llama.cpp's `--spec-draft-sampling probabilistic`, Leviathan et al. and
Chen et al. in `docs/prior-art.md`), keeps the distribution too but not the seed's text and
needs the head's probabilities; not needed. Acceptance at a temperature was not measured. (Built since
2026-12-10 behind `KEYHOLE_REJECT=1`, which the app and `chat.sh` set for Qwen4-35B-A3B's exact words with the head:
some 2.5% more written on the same passes; [results/archive/writing-history.md](archive/writing-history.md#what-holds-today), "What holds today".)

*What sampling leaves of it, measured without the head (2026-11-26).* A greedy
draft can only be accepted where the main model's draw is its most likely token. The
server now counts that for every request (`engine/src/server.rs`: a line after the
request's line of record, by kind of token). The scripted session
(`KEYHOLE_SAMPLE=1 bash lab/session.sh qwen session OUT`, the server's sampling as Claude
Code leaves it: temperature 1, top_p 0.95, top_k 20; never waiting; 1,713 tokens written):
**in calls the draw is the most likely token at 791 of 797 tokens (99.2%), in thinking at
760 of 916 (83.0%)**; the session had no answer text. So in calls, half of what real
sessions write, sampling takes nothing from the head; in thinking each draft is accepted
at most 83% as often as at temperature 0, and there rejection sampling against the head's
distribution would be the way to more, if thinking turns out to matter.

**The head's own cache.** One attention layer, the main model's positions: keys and values
(2 × 256 each), the indexer's raw key (128) and the pooled key of every complete block of
four, exactly as one of the main model's attention layers keeps them. The entry at position
q is always step 1 on (t_q, the main model's residual after layer 47 at q − 1), zeros at q =
0, whoever wrote t_q: never a draft step's entry (which reads the head's own residual R).

- During a draft, steps 2 … k put entries at p₀ + 1 … p₀ + k − 1 (step 1's entry at p₀ is
  the true one and may stay). They are scratch: drop them when the draft is done.
- After the checking batch, the head runs once more over the accepted positions (the
  **catch-up**): p₀ + 1 … p₀ + a, each pairing the token there with the main model's residual
  at the position before, which the checking batch just produced. llama.cpp runs it over all
  k + 1 positions and drops the refused ones; the same.
- The next draft's step 1 pairs t_{p₀′} with the main model's residual at p₀ + a.
- Refused positions leave nothing in the head's cache. If a refusal cuts into a block of four,
  that block's pooled key must not exist (it is complete only when its four positions are).

**The catch-up over positions the main model ran without the head.** Every position the main
model runs goes through the head's catch-up, so that its cache has no hole: the prompt (one
batch over its positions, paired with the prompt batch's residuals shifted by one, zeros at
position 0), and any token written by a plain step (when the rule drafts nothing, below). It
needs no logits, so not the output matrix: one layer of the head over the batch, about one
48th of the main model's work on it. The main model's batches must therefore keep the
residual after layer 47 at every position, not only at the last. (llama.cpp pairs a new
request's first position with the last residual of the request before, `pending_h`, a
leftover; use zeros, as the check file does.)

**The checking batch.** k + 1 positions, [t_{p₀}, d₁, …, d_k] at p₀ … p₀ + k, through the
whole main model as a prompt batch runs, routed as single steps would be (exact mode: the
same experts; never waiting: the same stand-in rule). It must return the logits (the argmax;
all of them for sampling) and the residual after layer 47 at every one of its positions.
Experts are counted once per distinct expert (§8); moves of experts into VRAM should count
only accepted positions (refused tokens are not the text).

**What a refusal takes back** (a of k accepted: positions p₀ + a + 1 … p₀ + k go):

| state | how |
|---|---|
| keys, values and indexer keys of the 12 attention layers, and of the head | drop the positions; a pooled block key whose block loses a position is dropped |
| the 36 recurrent layers: S (113.2 MB) and the conv window (4.4 MB) | the state as it was after position p₀ + a: keep it after each of the batch's positions but the last (k copies of 118 MB), or after the last only and run the accepted positions again (a second pass: no) |
| the n-gram layer: the last two tokens and the last nine c vectors (0.37 MB) | the tokens follow from the text; keep the batch's c vectors per position and cut them at p₀ + a |
| the sampler's history (penalties), the counts that move experts | only accepted tokens enter them |

**How many to draft.** The head's confidence in its draft, p = its probability over its own
ten best (the softmax of `logp_s` of the check file, llama.cpp's `--spec-draft-p-min`
quantity), says how likely the draft is accepted. Rule: **draft step j while the product of
p over steps 1 … j stays at 0.7 or above, at most 3; when p₁ is below 0.7, draft nothing and
take a plain step** (no batch at all). (The engine's floors today: 0.7 exact and 0.3 never waiting (`SURE`), 0.8 exact
where a drawn reply is not a call (`SAMPLED`), and 0.5 on Qwen4-35B-A3B's files in 4 to 6 bits; "What holds today" above.)

- Why 0.7: a further draft pays when the chance that it and all before it are accepted
  exceeds the time it adds over the time a written token costs in the pass so far. With §8's
  parts (today's numbers, below) that is 0.55, 0.59 and 0.63 for drafts 1, 2 and 3 in exact
  mode, 0.49, 0.55 and 0.60 never waiting. 0.7 sits above all six, because the head's
  confidence is only roughly a probability.
- How good a probability it is (`python -I lab/qwen4_mtp_check.py calibrate ...`, stored runs
  only):

| drafts checked | product of p at least 0.7 | below 0.7 | product at least 0.95 |
|---|---|---|---|
| llama.cpp's own drafts on the big model (§6: prose, code, tool; 95) | 65 of 66 accepted | 15 of 29 | 47 of 47 |
| the lab's head on our exact model (the two check files; 238) | 144 of 150 | 57 of 88 | 98 of 98 |
| the 27B control's head, for comparison (233) | 154 of 165 | 22 of 68 | 116 of 116 |

  On code the head is underconfident (a product of 0.5 to 0.7: 18 of 20 accepted); on prose
  its middle range means what it says (0.3 to 0.7: 27 of 48).
- What the rule did on the two texts, walked as greedy decoding would (`accept CHECK --rule
  0.7`): prose 26 passes for 48 tokens, 12 of them drafting nothing (with 3 drafts always:
  21 passes); code 14 passes, 9 of them drafting 3 (always 3: 13). By §8's arithmetic its
  speed is the best, or within 3% of the best, of θ = 0.5, 0.6, 0.7, 0.8, 0.9 and of every
  fixed k, in all four lines of §8's last table; on prose it beats every fixed k by 7 to 10%
  (its plain steps cost no batch), on code it is the same as 3 always.
- At most 3: the files and llama.cpp's runs cover three steps; the card says the head was
  "trained with multi-steps", but how far its fourth draft goes was not measured.
- Past three (measured on 2026-12-04, `results/archive/drafting-history.md`, "Deeper passes where the head is
  sure"): on the code reply never waiting, the fourth to seventh drafts are kept about as often
  as the first three (0.87, 0.87, 0.73, 0.86 by depth with seven always drafted). With `--draft
  K` above three, a pass drafts past the third only while the product stays at 0.7 or above
  (`DEEP`, or the mode's floor where that is higher), and not at all where the caller draws and
  no call is being written. Six drafts so wrote the code reply 5% faster than three, but with the
  Swift adapter 2% slower, and prose and the scripted session no faster; the default stays three.
  On Qwen4-35B-A3B with the head of 2026-12-07, whose later drafts are kept more often, up to 8 at
  a floor of 0.9 (`--draft 8`; the engine makes 7 at most, a run of 8 positions less the pass's token) wrote the code
  reply 3 to 4.6% faster, and the app starts the files in 4 to 6
  bits so (`results/drafting.md`, "Deeper drafts with the head of 2026-12-07"); the engine's
  default stays three.

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### The drafting head of 2026-12-07: 7 to 14% more written where the text is drawn (2026-12-08)

On 2026-12-07 unsloth published a new release of the drafting head, `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (the
repository's commits "Official Qwen4 MTP update"; its revision `252c8a4`): the same name and size, 2,006,805,984
bytes, and other bytes, `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6` where the release before it
was `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`. By the repository's own benchmark (llama.cpp,
three drafts a pass) its second and third drafts are kept more often: 0.68 and 0.54 of them, for 0.49 and 0.16.

The same commits gave the first part of every model file a new SHA-256: those files hold the head too, as their
block 40. The repository's `graft_mtp.py` (read, not run) turns a file of the earlier release into the new one only
where the file's header is the new release's header byte for byte, and only in the byte range of the tensors whose
names begin `blk.40.`: the new model files differ from the earlier ones in their own copy of the head alone. The
engine never reads that copy (`engine/src/qwen4/open.rs`: the layers are `block_count` less `nextn_predict_layers`;
the head is read from its own file), so no model file needs to be downloaded again: the app's catalog keeps the model
files at the earlier revision (`85a5118`) and takes the head from `252c8a4`.

The head's 4-bit copy made of the new head (`$E make head-q4`, 1 s) is
`f4d475ad5dfb93a65c66a454fcb35ffa0fb6004278104513bdcdd9c05eb39988`, the SHA-256 that llama.cpp's `llama-quantize`
(b12977) gives too, with the flags of [files.md](files.md#the-model-files-made-on-this-pc-the-engines-make-against-llama-quantizes-files).

**The two heads on the same passes.** The 4-bit-experts file, each prompt of 10,000 tokens followed by 600 tokens
drawn as the app draws them, the head's 4-bit copy of either release. One run with the earlier head kept its text
(`--save`), and every run compared wrote that text (`--follow`), so that both heads draft at the same positions. The
confidence a further draft needs is the engine's own for drawn text (0.8) where `--sure` is not given. The new head's
runs at that floor on all three prompts, and the earlier head's 129.85 on the chat, are of one rig job; each prompt's
other runs are of a job of its own.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 KEYHOLE_WARM=share \
  $E run $MQ4E $C/qwen4-35b/warm-wiki-1200.bin $C/qwen-keep/PROMPT.bin --tokens 600 --ctx 262144 --ram-gb 18 --batch 1024 \
  --head HEAD --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin [--sure P | --draft K]
# HEAD: $HEAD4Q made of either release; KEPT.bin: the earlier head's run of the same command with --save KEPT.bin
```

| prompt | head | written, tok/s | tokens a pass | drafts made, kept |
|---|---|---|---|---|
| chat | earlier | 126.45 (the run that kept the text), 127.86, 129.85 | 1.76 | 296, 260 |
| chat | new | **147.26, 145.95**, and 119.56 (below) | 2.25 | 381, 333 |
| prose | earlier | 131.97 (kept), 137.14, 139.51 | 1.65 | 305, 237 |
| prose | new | **148.58** | 1.92 | 396, 288 |
| python | earlier | 136.44 (kept), 137.53 | 1.63 | 275, 231 |
| python | new | **149.94** | 1.99 | 427, 299 |

- Written 13.8% faster on the chat, 7.4% on the prose and 9.0% on the code: the new head's runs against the mean of the
  earlier head's runs but the one that kept the text. Within one job, the chat's 147.26 and 145.95 against 129.85; and
  at the floor 0.85 (below), 144.13 and 144.32 against 127.49 and 128.43.
- The new head's first run on the chat wrote 119.56 tok/s on the same passes as its two later runs (267 of them, 2.25
  tokens a pass): its passes of four positions took 27.7 ms each, where the earlier head's took 19.0, its CPU spending
  11.69 ms of such a pass on the experts in RAM for 4.62, and one pass of seven positions took 92.6 ms. The later two
  runs of the same command wrote 147.26 and 145.95. The cause of the slow run was not found.
- Other floors with the new head, on the same passes. Chat: 0.85 wrote 144.05, 143.50, 144.13, 144.32; 0.9 143.40,
  142.76, 138.46, 143.34; `--draft 2` 135.54, 141.02. Prose: 0.9 146.54, 145.08. Code: 0.85 146.50, 0.9 145.43, 0.95
  142.53. None was faster than the engine's own floor, which stays. The earlier head at 0.85 on the chat: 124.43,
  127.49, 128.43.

**Served, as Claude Code asks.** `lab/session.py drawn` (a prompt of Claude Code's shape, 1,161 tokens, and one reply
of 1,500 tokens drawn with seed 1) and `lab/session.py session` (eight requests of Claude Code's shape at temperature
0, tool calls among the replies), against `engine serve` with the same file and flags:

```
KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 KEYHOLE_WARM=share \
  python -I lab/session.py drawn|session $E OUT $MQ4E $C/qwen4-35b/warm-wiki-1200.bin --ctx 262144 --ram-gb 18 --head HEAD [--sure 0.85]
```

| run | earlier head | new head |
|---|---|---|
| the drawn reply, written, tok/s | 152.6 | **174.2** (172.6 with `--sure 0.85`) |
| the session at temperature 0, written, tok/s (tokens) | 180.2 (1,310) | 179.3 (1,257) |

The drawn reply was written 14.2% faster. The session at temperature 0 was not faster; its two runs wrote texts of
their own (what VRAM holds differs from run to run, above), so its passes are not the same passes. Why its drafts gain
nothing was not looked into.

Not measured: the 8-bit file with the 8-bit head (the app's `qwen4-35b` and `qwen4-35b-exact`), unsloth's UD files,
contexts past 10,000 tokens. Flash-Next's head is another file, ggml-org's, and is not changed. The app reads the head
on a PC once to know its release by its SHA-256, and offers the new one where the earlier one is there
([docs/app.md](../docs/app.md), "Models").

### Deeper drafts with the head of 2026-12-07: up to 8 a pass where the head is sure (2026-12-08)

With the head before this one a fourth draft and further ones did not pay ("A lower floor or deeper drafts", in
`docs/negative-results.md`): its later drafts were kept too rarely. The head of 2026-12-07 is kept more often, so the
question was put again: unsloth's UD-IQ4_XS as the app starts it, the code prompt, 3,000 tokens of the most likely
token, 0.1.4's release engine (`KEYHOLE_TIMES=1` for the counts):

```
KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16   --head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf [--draft N] [KEYHOLE_DEEP=P before it]
```

- **What the head's drafts are worth by depth.** With three drafts a pass: 898 passes, 3.34 tokens a pass, 2,424 drafts
  made and 2,102 kept. Of the 557 passes that made three drafts, 22 kept none, 26 one, 30 two and 479 all three: a
  draft the rule lets through is kept 96, 95 and 94% of the time at depths one to three, and a step drafts on 88% of
  the time. The copies out of the context kept 142 of 269.
- **Up to 8 drafts, past the third at a floor of 0.7** (four runs in one rig job; the same text at 3, 6 and 8, another
  from token 2,276 on at 5): 216.92 tok/s with `--draft 3`, 219.65 with 5, 220.73 with 6, 222.05 with 8 (702 passes,
  4.27 tokens a pass, 2,843 drafts made, 2,298 kept). The drafts past the third are kept about 69% of the time, and a
  position past a pass's fourth costs 2.8 ms where the first four cost 2.1.
- **Up to 8 at a floor of 0.9, on the build with the chain of draft steps** (in turn in one rig job): 220.48 and 216.86
  tok/s for 211.45 and 212.39 with three drafts, 3 to 4.6% more. The 4-bit-experts file's reply to the same prompt:
  280.90 and 267.19 for 279.25 and 281.57, no difference beyond its runs' spread. A drawn text keeps three drafts
  under the rule (past the third a pass drafts on only where the most likely token is written or a call is being
  written); with the deeper drafts forced there at 0.9, 151.65 and 151.46 tok/s for 151.40 and 151.41.

**What went in.** The app and the launchers start the files in 4 or 5 bits with `--draft 8` and `KEYHOLE_DEEP=0.9`:
up to 8 drafts a pass, past the third only while the head's confidence stays at 0.9 or above, and never while a
reply's text is drawn. The engine's own default stays three; the 8-bit file, whose further positions cost more on the
CPU, and Flash-Next keep three.

**Not checked:** a full context's load, where a position costs more; a served session; the other unsloth files; the
8-bit file with deeper drafts.

### A pass's draft steps in a chain on the GPU, and the turnaround between two passes (2026-12-08)

At 0.1.4 a pass of four positions took 16.0 ms, of which the layers 12.56 and 3.4 outside them; its first draft step
ran behind the output on a guess, and each further step waited for the CPU to read the step before and submit it.

**What went in.** The further draft steps run on the GPU behind the first (`KEYHOLE_CHAIN=0`: as before). Between two
steps k::HEAD_NEXT copies the step's ten into RAM, says whether the pass may draft on (the rule's floors, written by the
CPU, with a margin of 0.999 so that it never stops a step the CPU would run), and writes the next step's input: its
position, and its token's row of the head's embedding, decoded from the list's rows (75.5 MB in RAM, none of VRAM), the
same bits as the CPU's decode. The CPU still applies the rule to the ten it reads and keeps exactly the drafts it kept;
where the guess fails, where the pass copies drafts from the context, or where it reads no more, a word in RAM stops the
steps that are not wanted. A step's commands are a buffer of their own, made while the CPU waits and sent only as far
as the floors let the pass draft; a step whose draft could not reach a rising floor is not run, the same drafts. Then,
with it: while the CPU waits for a step, the next run's work that needs no token of it (the moves' copies,
the leavers back into RAM from VRAM's copies, the run before's events cleared; `KEYHOLE_READY=0`: as before); the
head's ten largest by merges of sorted lists in workgroup memory, the same ten (its test `top10_is_the_cpus`); and the
guess's wait for the most likely tokens spinning on its event, with no poll of the device.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share [KEYHOLE_CHAIN=0]   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q
the same with --tokens 1000 --temperature 1 --top-p 0.95 --top-k 20 --seed 1   (drawn)
```

- **The chain, on and off in turn in one rig job** (the same text, 898 passes, 2,424 drafts made, 2,102 kept): 212.01
  and 211.23 tok/s against 210.75 and 210.15; drafting a pass of four 1.27 ms against 1.44 to 1.46. Drawn (the same
  text, 534 passes): 158.06 and 157.73 against 156.89 and 157.01.
- **Where a pass of four's time went with the chain** (ms from the CPU's last sum): the output's kernels ended at 0.957,
  its logits were in RAM at 1.121 and the guess's part was done at 1.232; the three steps then ran about 0.45 ms each
  on the GPU while the CPU copied the logits out (0.16), picked (0.12), took back (0.05) and waited; after the last
  step the next run's CPU work came before its first submission: 0.09 before its rows, the rows 0.17, the read-ahead
  0.11, 0.16 to the submission. The 0.5 ms the table did not name was the head's work behind the output (its catch-up
  and the guessed step's commands, 0.56 to 0.62 ms a pass of four), done while the GPU computes the output.
- **The turnaround's pieces** (one job, the same text and passes): before the rows 0.08 to 0.02 ms and the read-ahead
  0.11 to 0.00 with `KEYHOLE_READY`; drafting 1.27 to 1.20 ms with the ten largest by merges; with the wait spinning
  too, 213.22 to 216.56 tok/s and a pass of four 16.2 to 16.0 ms.
- **Why a position past the fourth costs more**: the layers up to their picks take 7.82, 9.67, 10.26, 10.90 and 11.32
  ms for runs of 4 to 8 positions. Products of fewer than 100,000 rows give runs of 5 and 6 the kernel of runs of 2
  (three workgroups a row, the weights read three times) and runs of 7 and 8 the kernel of runs of 4 (twice).
- **Gates, on the build with the chain and before the turnaround's pieces**: `verify --still` `f6619eb5c28cdb77` (KL 1.3e-9, 46 of 46),
  the 35B's gate `c01cb1a95f03ab1d`, Flash-Next's `back --vram-gb 5 --head` the same bits at 9 of 9 rows
  (`44fb1d4e934ae8fc`), the 35B's `back` with the head and its list the same bits at 9 of 9 rows (`21e51a8162a2ba3e`),
  `cargo test --release` 177 passed. The pieces after it were not gated here.

**Not checked:** Flash-Next's speed with the chain; a served session; the 8-bit head; a full context's load.

### The head's floor on the files VRAM and RAM hold: 0.5 (2026-12-09)

A pass drafts on while the head's confidence in its drafts so far stays at a floor: 0.7 (`SURE`), and 0.8 where the
caller draws and no call is being written (`SAMPLED`, thinking and answers). Both were measured on Flash-Next's exact
mode, where a draft taken back costs a pass its reads from the drive. The Qwen4-35B-A3B files in 4 or 5 bits read no
expert from the drive, and a further position costs a pass about 2 ms. A served session of 97 requests on the
4-bit-experts file (round six's final build, the app's settings): passes that checked 1, 2, 3 and 4 positions took
10.54, 12.58, 14.97 and 17.10 ms. At its draft steps where no draft was made, the head's most likely token was the
token written at 42.6% of 8,178 first steps; by the head's probability, at 50.1% of 9,119 steps from 0.5 to 0.8, 31.1%
of 4,734 from 0.3 to 0.5, 20.3% of 1,091 below 0.3 (`Times::couple_report`, summed over the session's requests).

`KEYHOLE_SURE=P` and `KEYHOLE_SURE_DRAWN=P` set the two floors in either mode (draft.rs `first_floors`). A reply drawn
with a fixed seed and thought about at length: `lab/session.py long` with `KEYHOLE_SEED=1` and `KEYHOLE_ASK` (a question
on a Rust server that hangs under load while a handler awaits under a std Mutex; effort medium; 1,500 tokens, 753 of
thinking and 747 of answer), served from the 4-bit-experts file as the app starts it, one run each, two to a rig job
(`results/cache/lead/floors.sh`):

| floors (calls and exact text, drawn text) | written tok/s | passes in thinking | passes in the answer |
|---|---|---|---|
| 0.7, 0.8 (the engine's) | 158.8 | 470 | 396 |
| 0.5, 0.5 | 165.2 | 386 | 347 |
| 0.3, 0.3 | 164.3 | 351 | 332 |
| 0.3, 0.3, and drafts past the third in drawn text at 0.9 (`KEYHOLE_DEEP_DRAWN`) | 162.1 | 347 | 326 |

The four wrote the same text (each kind's count of tokens and of most likely tokens written are the same; the head's
drafts are checked by the draw, which they do not move). Below 0.5 the further positions cost what the passes saved.
The code reply at temperature 0 on UD-IQ4_XS as the app starts it (`results/cache/lead/now.sh xs`, one job, the two in
turn): 243.26 tok/s with the engine's floors, 244.75 with 0.5 and 0.5 (746 and 713 passes, 4.02 and 4.21 tokens a
pass), the same 3,000 tokens (the md5 of their list the same). The app and `chat.sh` start the files in 4 or 5 bits
with 0.5 and 0.5 now.

Past the third draft, 0.8 for the 0.9 the app gives (`KEYHOLE_DEEP`), with the floors at 0.5, on the code reply (one
job, the two in turn): 243.07 tok/s for 246.43, 698 passes for 711 (4.30 and 4.22 tokens a pass); the text the same
to token 2,276, where a near tie fell the other way at that load (6,432 and 6,446 experts in VRAM; the record above
met the same token at 5 drafts). A position past a pass's fourth costs more than the drafts there keep: 0.9 stays.

**Not checked:** the 8-bit file, where a further position costs the CPU more experts; Flash-Next, whose floors stay;
a served session of calls; one run each, so differences under 1% are not settled.

### The head's drafts kept by rejection sampling, built: some 2.5% on the same passes, inside the spread of direct runs (2026-12-10)

`KEYHOLE_REJECT=1` (off in the engine unless set; `chat.sh` and the app set it for Qwen4-35B-A3B's exact words with the
head since 2026-12-11) builds what the record of 2026-12-09 above measured. Where the caller's draws are
known (`Qwen4::draws`: the reply is drawn, no token forced), each draft step that drafts draws its draft x from q, the
head's ten most likely tokens as the draw weighs them (`Draws::probabilities`: temperature, then top-p over the ten),
with a number of the position's own (`Draws::own_numbers`: three numbers a position, apart from the one the draw
takes). Whether a step drafts is the floor's rule as before, on the head's probabilities alone. Where x is the head's
most likely token, the pass drafts on as before; where it is another, x is the pass's last draft, since the chain of
draft steps on the GPU goes on from the most likely token (draft.rs `reject_draft`). Once the run gives the model's
distribution p at a drafted position (`Draws::candidates`, or the pairs `KEYHOLE_FEW` sends, which hold every token the
draw weighs), x is kept where the second number is below p(x) / q(x); else the token written is drawn with the third
from max(p - q, 0) made a distribution, and the pass ends there (sampling.rs `rejected`, draft.rs `decided`). `write`'s
caller is told that token and writes it in place of its own draw, whose number it takes all the same, so that the
positions after keep their numbers; drafts copied from the context are checked by the draw as before, and the guess of
the next pass's first step (`guess_drawn`) follows the rule. The token written at each position is distributed as the
draw's, so the reply is distributed as without the head; the text a seed gives is another, which is why it is a switch.

**Checks.**
- `sampling::tests::rejection_writes_p`: the token written, integrated over the three numbers piece by piece where the
  rule's own functions (`drawn`, `rejected`) are constant, against p, for seven made-up pairs (q with tokens p lacks, p
  with tokens q lacks, the two the same, q all on one token of p's or on one p lacks, p all on one token): within 1e-6
  of p, and the draft kept with Σ min(p, q) within 1e-6. `candidates_are_what_the_draw_weighs`: the distribution of the
  tokens `Draws::candidates` gives is the draw's over the whole vocabulary. `cargo test --release`: 185 passed, 0 failed.
- The switch off: `verify $MUX $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still --batch 46`
  hashes to `ccedd55e2892fec9` (5,281 experts in VRAM); `back $MUX $C4/warm-wiki-300.bin
  engine/fixtures/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --head $HEAD4Q`, 9 of 9 rows,
  `2e3cf5d115934423` and `d7afd732ecd24384`. The code reply below with seed 1 writes the text the engine wrote before
  the change (the md5 of its `written:` line the same, 357 passes), and seed 2 of the thinking reply wrote 1,481 tokens
  as in the record above (the text itself not compared).
- The switch on, a check in the run (not kept in the code): at every written position, the model's probability of the
  token written against Σ p², its expectation where the token is drawn from p. Where the rule decided the token, on
  three runs of the code reply (628, 476 and 563 positions): -0.0078, +0.0075 and -0.0039 (each with a standard error
  of about 0.005); where the draw did, +0.0006, +0.0003, +0.0097. No lean towards likely tokens.
- The first draft of a pass kept, against what the rule keeps on average at those steps (`KEYHOLE_TIMES`): 88.1% for
  88.0%, 88.6 for 88.7, 89.3 for 89.5, 89.5 for 90.2, 84.7 for 85.1 on five runs of the code reply; the engine's rule
  would have kept 86.9, 87.7, 87.2, 88.3 and 80.8% there.

**Direct runs.** The code reply on UD-IQ4_XS with the app's settings, each run in turn, the order mirrored from one
seed to the next (off and on for seed 1, on and off for 2, and so on), three to five runs a job (the two runs of
seeds 4 and 6 in two jobs):

```
env KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
  KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share [KEYHOLE_REJECT=1] \
  $E run $MUX $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 1000 --ctx 32768 --ram-gb 16 \
  --head $HEAD4Q --draft 8 --temperature 1 --top-p 0.95 --top-k 20 --seed N
```

| seed | off: tok/s, tokens a pass | on: tok/s, tokens a pass | on: drafts drawn by the rule, kept; of them another than the head's most likely, kept |
|---|---|---|---|
| 1 | 206.24, 2.80 | 216.91, 3.01 | 676, 546; 44, 22 |
| 2 | 203.90, 2.77 | 233.06, 3.36 | 509, 415; 29, 11 |
| 3 | 189.84, 2.53 | 214.99, 2.99 | 615, 471; 47, 23 |
| 4 | 195.24, 2.72 | 203.98, 2.84 | 579, 429; 36, 8 |
| 5 | 253.74, 3.73 | 212.75, 3.02 | 597, 492; 43, 17 |
| 6 | 188.88, 2.56 | 195.09, 2.44 | 620, 485; 58, 33 |
| 7 | 168.15, 2.14 | 217.58, 2.96 | 566, 440; 35, 15 |
| 8 | 200.84, 2.66 | 201.92, 2.56 | 638, 496; 53, 27 |
| mean | 200.9 (sd 24.5), 2.74 | 212.0 (sd 11.7), 2.90 | 4,800, 3,774; 345, 156 |

The thinking reply of the floor's record above (`lab/session.py long` with `KEYHOLE_ASK`, effort medium, 1,500 tokens
at most, served from the 4-bit-experts file as the app starts it, `KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5
KEYHOLE_TIMES=1 KEYHOLE_SEED=N [KEYHOLE_REJECT=1]` and the app's switches), two or three runs a job, mirrored (the
two runs of seeds 5 and 8 in two jobs):

| seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| off, tok/s | 167.0 | 164.2 | 172.6 | 163.1 | 166.6 | 160.6 | 164.2 | 160.0 | 176.9 | 166.1 (sd 5.5) |
| on, tok/s | 163.8 | 171.0 | 166.8 | 170.0 | 169.3 | 163.7 | 168.6 | 173.2 | 173.9 | 168.9 (sd 3.7) |

(seeds 2 and 3 off wrote 1,481 and 1,491 tokens, the others 1,500.) +5.6% on the code reply with a standard error of
4.8%, +1.7% on the thinking reply with one of 1.3%: each text is another, and the texts' own spread (168 to 254 tok/s
on the code reply) is larger than what the rule can change. Neither settles it.

**On the same passes.** With `KEYHOLE_TIMES` and the switch off, the report now gives, over the passes whose drafts
were all the head's, the drafts a pass keeps on average and the positions it checks by the engine's rule and by
rejection sampling of the same drafts (`Times::couple_report`, from the model's distribution at each drafted position,
which the run gives along the head's most likely tokens either way): what the rule would do on the same text.

| text (runs) | drafts kept a pass: the engine's rule, rejection | positions checked: the engine's rule, rejection |
|---|---|---|
| thinking reply, seeds 1 to 9 (5,313 passes of 5,399 that drafted) | 1.216, 1.242 (+0.001 to +0.036 by seed) | 3.072, 2.946 (-0.107 to -0.148) |
| code reply, seeds 1, 2, 6, 7, 8 (1,557 of 1,669) | 1.750, 1.784 (+0.018 to +0.062) | 3.431, 3.324 (-0.085 to -0.124) |

A position costs a pass about 2.1 ms in the thinking reply and 1.7 in the code reply (passes of 1 to 4 positions:
10.0, 11.9, 14.5, 16.2 and 9.6, 11.3, 13.2, 14.6 ms), so a pass that drafted writes 1.2% more tokens in 1.8% less
time in the thinking reply, 1.2% more in 1.3% less in the code reply: some 3.1% and 2.6% of such a pass's speed, an
estimate; of the reply's, with the passes that drafted nothing as they were (14% and 9% of the time), 2.6 and 2.4%.
Most of it is the shorter run: where the draw takes another token than the head's most likely, the drafts that would
have followed it, kept seldom where the head is unsure, are not checked. Only 7.2% of the drafts were another token
(345 of 4,800 on the code reply), and 45% of those were kept.

In the engine the switch stays off unless set (`chat.sh` and the app set it for this model's exact words, as said above): the gain is a few percent by the estimate and within the spread of the direct runs, and a seed's
text changes with it.

**A served session with calls.** `lab/session.py session` (eight requests as Claude Code sends them, with its three
tools and seven fixed results; effort low, 384 tokens a reply at most), with `KEYHOLE_SAMPLE=1`, so that each request
is drawn with the file's settings (temperature 1, top-p 0.95, top-k 20) and a seed from the clock, served from UD-IQ4_XS
with the app's switches as in the commands above, five sessions with the switch and five without, two or four to a
rig job in mirrored order, each reply's stream checked as it came: every event parses, every block that starts
stops, every call's arguments are valid JSON, and the stop reason is the one the blocks call for (`tool_use` after a
call, `end_turn` or `max_tokens` without one, `max_tokens` for a call the limit cut).

| | sessions | replies | faults | written tok/s a session | mean |
|---|---|---|---|---|---|
| off | 5 | 40: 38 `tool_use`, 2 `max_tokens` | 0 | 245.4, 232.2, 228.8, 211.4, 196.4 | 222.8 |
| on | 5 | 40: 38 `tool_use`, 1 `end_turn`, 1 `max_tokens` | 0 | 246.3, 192.0, 260.4, 241.6, 219.7 | 232.0 |

By request, 152 to 308 tok/s with the switch off and 166 to 313 with it on. +4% on the means, inside a spread of 49
and 68 tok/s: the first reply, a call of 62 tokens in seven of the ten sessions, was another text in two sessions
without the switch and one with it, and a session that begins otherwise reads the fixed results against other calls
and writes more thinking, which drafts worse (192.0 and 196.4 tok/s). The thinking's cap closed a reply in four
sessions (two with the switch), its tokens forced by the server.

What the server does with the rule, from `server/generate.rs`:
- A token the server forces (the thinking's cap, the end of a call the limit would cut): at a pass's start, no draws
  are given (`Qwen4::draws` is None), so the rule drafts the most likely token and decides nothing. In the middle of a
  pass, the forced token is written in place of the decided one, and the pass keeps its drafts only while they are the
  tokens written, as before. A forced token takes no number of the sampler, so past one in the same pass the rule's own
  numbers, counted by the pass's positions, would be those the next pass's first positions take again: the server now
  writes no decided token past a forced one in a pass, and checks those drafts by its draw (a fix after the sessions
  above with the switch on, the last two of which ran with it).
- The end token or a stop at a drafted position: the decided token is written and said as a drawn one is; where it ends
  the reply, the pass stops there, as before.
- A call being written (`sampled`): the rule applies as in thinking and answers; only the floors differ.
- Temperature 0: the sampler gives no draws, and the rule is off.
- A request's own top_p or top_k: the draws carry them, so q (the head's ten) and p are weighed with the request's
  settings. A top-k of none or above 64 has every row sent whole, and p is taken from the whole row: correct, slower.

**The 8-bit file** (2026-12-11), as its exact word starts it (`KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1
KEYHOLE_WARM=64`, `--ram-gb 24`, the 8-bit head, three drafts a pass), the code reply drawn with seed 1, 400 tokens, one
run each in one job: 98.89 tok/s without the switch and 104.65 with it (218 drafts drawn by the rule, 208 kept, 2 of them
another token than the head's most likely, both kept); two texts, so the pair says that it runs there, not what it gains.
Since that day `chat.sh` and the app set the switch for the model's exact words; the never-waiting word stays without it.

**Not checked:** Flash-Next, where a position not checked also spares its experts' reads from the drive; other
temperatures and top-k 0 in a run; never waiting; a long served session. The server's lines do not count the rule's
drafts (only `run`'s summary does). The estimate takes the passes to begin where the engine's rule began them; under
the rule, a pass begins after a token drawn from what the model has above the head, where the head may be less sure.

### The drafting head's list with the tokens the context holds (`KEYHOLE_HEAD_SEEN`, 2026-12-15, off unless set)

A draft step's largest product is the head's output over its list of tokens: with `KEYHOLE_HEAD_LIST=65536`, 65,569
rows of 2,048 weights in 4 bits, 75.5 MB. Alone it takes a third of a step's some 0.43 ms, and over fewer rows what
their bytes take (`kbench outputs ROWS q4`, ms on the GPU's clock, one position, the best of 7 and their median):

| rows | 65,569 | 16,384 | 4,096 |
|---|---|---|---|
| ms | 0.144, 0.147 | 0.024, 0.024 | 0.009, 0.009 |

Drafting is a tenth of the code reply: 2,796 drafts made in 711 passes, 1.8 ms a pass by the passes' lengths, of the
reply's 12.0 s (release 0.1.14's engine, the command of "Where a written pass's time goes on release 0.1.8"). A shorter
list reads less and drafts less, since a token outside the list is never drafted. The list of 65,536 already costs
drafts: with every token in it (`KEYHOLE_HEAD_LIST=0`) the same reply, the same text, takes 691 passes for 711 and
keeps 2,309 drafts for 2,289, at 222.61 tok/s for some 249, each step reading the whole matrix's 286 MB.

**Which drafts a list cannot make** (`python -I lab/headlist.py drafts MODEL TRACE TEXT`, on the `KEYHOLE_TRACE` of a
run with `KEYHOLE_HEAD_LIST=0`): of the drafts the run kept, those whose token is not among the vocabulary's first K
tokens and the control tokens, and of those the ones whose token the context had not held before the draft's place.
The code reply, and a conversation kept as tokens and written again as kept (not shipped: 14,639 tokens, 12,693 of
them a model's; 1,766 of thinking, 4,444 of answers, 6,483 of calls):

| the list's first tokens | the code reply, of 2,309 kept: outside the list, and not held before | the conversation, of 8,982 kept |
|---|---|---|
| 4,096 | 471, 138 | 2,185, 282 |
| 8,192 | 261, 95 | 1,449, 201 |
| 16,384 | 177, 64 | 908, 134 |
| 32,768 | 80, 33 | 471, 62 |
| 65,536 | 32, 12 | 136, 22 |

Most of what a list lacks the context already holds: a name, a path, a word of the request. With the context's tokens
the first 32,768 lack what the first 65,536 lack today on the code reply (33 for 32) and less than half of it on the
conversation (62 for 136). By the tokens written, not the drafts (`lab/headlist.py cover`): of a session of Claude
Code on the engine kept the same way (`$C/qwen-hot/cc-engine.bin`, 103,003 tokens, 79,068 written), 2.82% are outside
the list of 65,536, and 1.22% outside the first 32,768 and not held before, which would add 1,103 rows.

**What was built** (`KEYHOLE_HEAD_SEEN=N` beside `KEYHOLE_HEAD_LIST=K`; `engine/src/qwen4/draft.rs`, `Seen`). The list
has room for N tokens more, and each token the context comes to hold that the list lacks takes its next place: a
prompt's piece's tokens as it is read, a pass's as it ends. Its row of the head's output matrix goes into VRAM and
the list's new length to the kernel that finds the ten, both with the queue's next submission, and its row of the
head's embedding into the chain's rows in RAM; so a token is drafted from the pass after the one that first holds
it. The rows past the list's length are zeros, and the ten are found among the list's own (`k::top10_live`: TOP10
with its end read from a word; the test `top10_live_is_the_cpus_over_the_list`). Where a prompt's piece begins a
context anew, or less than an eighth of the room is left, the tokens the context gave leave the list and the latest
of the context come back, the newest first, into half the room, so that conversations one after another do not fill
it. The head's output matrix as its file has it stays in RAM for the rows: 286 MB.

**The text is the same**, since the model checks every draft whatever list it came from. `back` on the 8-bit file
with its head (`$E back $MQ4 $C4/warm-wiki-300.bin engine/fixtures/qwen-ref-code-tokens.bin --vram-gb 9 --still
--batch 4 --tokens 8 --at 40 --head $HEAD4`) prints the same bits at 9 of 9 rows and `ef9e70d34fde17a3` with
`KEYHOLE_HEAD_LIST=65536`, with `KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096`, and on release 0.1.14's engine. With
the switch unset nothing is made or read differently: UD-IQ4_XS's gate `ccedd55e2892fec9`, `cargo test` 248 passed.

**Measured on one text, written again whatever the drafts.** Two free runs with different drafts can write two
texts: the code reply with a list of 16,384 or 32,768 and the context's tokens, and with `--draft 4`, parted from the
reply as the app writes it, since which experts VRAM holds at a near tie follows the passes. So each text is read and
written again as kept (`KEYHOLE_READS=@KINDS KEYHOLE_READS_WRITE=1`: a draft stays where it is the text's token), with
the app's settings for UD-IQ4_XS; `lab/headlist.py kept LOG OUT` makes the code reply's two files from a run's log:

```
export KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_READS_WRITE=1
KEYHOLE_HEAD_LIST=K [KEYHOLE_HEAD_SEEN=N] KEYHOLE_READS=@OUT-kinds.bin $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin OUT.bin \
  --tokens 2 --ctx 32768 --batch 1354 --ram-gb 16 --head $HEAD4Q --draft 8                       # the code reply; --batch 1024 for the two below
KEYHOLE_READS_FROM=60000 ... $C/qwen-hot/cc-engine.bin --tokens 2 --ctx 131072 --batch 1024 ...  # the session, its first 60,000 tokens read as one prompt
```

The code reply's 3,000 tokens (a run a rig job; two sittings, the second after the semicolon, its six runs in the
order 65,536, 32,768 and 4,096, 65,536 and 4,096 twice, 32,768 and 4,096, 65,536):

| the list | tok/s | passes | drafting, ms a pass of four |
|---|---|---|---|
| 65,536, as the app starts it | 244.34, 245.69, 245.45; 246.16, 242.80 | 712 | 1.32 to 1.36 |
| 65,536 and 4,096 the context holds | 248.54; 248.35, 248.25 | 700; 702 | 1.36 to 1.40 |
| 32,768 and 8,192 | 247.34, 248.61 | 714 | 1.14 |
| 32,768 and 4,096 | ; 249.80, 248.70 | 714 | 1.16 |
| 24,576 and 8,192 | 246.81 | 725 | 1.10 |
| 16,384 and 8,192 | 244.13 | 730 | 1.02 |

The passes of the list as it is are the same in every run, and those of 32,768 with the context's tokens; with 65,536
two of 2,302 kept drafts differ between the sittings: a token's row reaches VRAM with the queue's next submission,
whichever thread makes it.

The conversation's 12,693 written tokens, at up to 14,639 positions (four runs in turn in one sitting, twice):

| the list | tok/s |
|---|---|
| 65,536 | 212.94, 212.67; 212.49, 210.30 |
| 32,768 and 4,096 the context holds | 215.39, 214.33 (before and after the first two) |
| 65,536 and 4,096 | 213.64, 213.39 (between the last two) |

The session of Claude Code from its 60,000th token on: 32,709 tokens written at 60,000 to 103,003 positions (seven
runs in one sitting, in the order 1 to 7; then five in a second, a to e), its 25 reads of 12,506 tokens at 904 to
932 tok/s in every run:

| the list | tok/s (the run's place) | experts in VRAM | drafting, ms a pass of four | tokens the list took |
|---|---|---|---|---|
| 65,536 | 175.82 (1), 176.80 (4), 176.78 (7) | 5,993 | 1.85, 1.87, 1.87 | |
| 65,536 and 4,096 the context holds | 179.33 (6) | 5,991 | 1.91 | 391 |
| 32,768 and 4,096 | 179.87 (2), 180.98 (3); 180.87 (b), 181.28 (c) | 6,013 | 1.67 to 1.69 | 1,103 |
| 16,384 and 4,096 | 181.52 (5); 182.09 (a), 180.37 (d) | 6,024 | 1.54 to 1.57 | 1,890 |
| 8,192 and 4,096 | ; 180.94 (e) | | 1.47 | 2,707 |

So with the context's tokens, by the list's first tokens:

| | 65,536 | 32,768 | 16,384 |
|---|---|---|---|
| the code reply | +1.4% | +1.5% | -0.3% |
| the short conversation | +1.0% | +1.0% | |
| the long session, deep in its context | +1.6% | +2.4% | +2.8% |

Deep in a long context the lists of 8,192, 16,384 and 32,768 are one within the runs' spread (180.94; 181.33 over
three runs; 180.75 over four); on the code reply, whose context is 1,354 tokens of prompt, a list under 32,768 loses
more in drafts than its rows give (`docs/negative-results.md`, "The head's list cut to its first 16,384 tokens"). So
32,768: it reads 33 MB less a step than the list of 65,536 and leaves VRAM as much.

**In a session in the app** (2026-12-16; UD-IQ4_XS at a context of 262,144, `KEYHOLE_HEAD_SEEN=4096` beside the list
of 65,536, the effort high; `lab/logdepth.py`): 103 requests wrote 83,398 tokens at 194.5 tok/s with the context from
40,000 to 164,000 positions and read 81,260 at 1,200 tok/s, and nothing failed. Against the session of 2026-12-14 on
the same file without the switch (another task; its load kept 5,994 experts in VRAM, this one 5,790), by kind and
depth: calls 223.4 tok/s for 230.1 from 40,960 to 81,920 positions and 220.5 for 219.2 from 81,920 to 136,000;
thinking 167.6 for 156.4 and 162.5 for 157.7. Two tasks and two loads differ by more than the texts written again
say the list gives, so a session neither shows the gain nor speaks against it.

**Less than the bytes promise.** Over 36,897 rows the output product alone takes some 0.07 ms less than over 65,569,
0.28 ms for a pass of four's four steps; its drafting took 0.18 ms less. Where the rest goes was not found.

**The launchers' default since 2026-12-16**, for the exact words of the files in 4 to 6 bits: `chat.sh` and the app's
launch table set `KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096` (`KEYHOLE_HEAD_SEEN=0`, which the app's "Further
switches" take, keeps the list of 65,536 alone, as before). The engine alone has the switch off, so the gates'
commands run as they did. The 8-bit words and the never-waiting word keep the list of 65,536: the head's 8-bit file
and that mode were not run with it.

**Not checked:** a free-running drawn reply; Flash-Next's head and the head's 8-bit file with the switch; never
waiting; a context past 103,003 positions; a list that shortens as the context grows; why the drafting falls by less
than the bytes; the two lists side by side at the app's context of 262,144 (the long session's runs above are at a
context of 131,072 with keys in 32 bits; at 262,144 with 16-bit keys and the old ones in RAM, where VRAM holds more
experts at those positions, the same text was written at 195.01 and 193.91 tok/s with the launchers' default, and the
list of 65,536 was not run there). The renewal was run with a room of 64 on the conversation
(`KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=64`): the context's tokens left the list 7 times, it took 480 in all, and
the same 12,693 tokens were written (210.50 tok/s).

**Found on the way and not mended: the head's gate.** `engine mtp` on the 8-bit file ("The gate") no longer prints
its recorded line, on release 0.1.14's engine as on this build. Its reference (`mtp-check-prose.bin`, made on
2026-12-04) is of the head before unsloth's of 2026-12-07: 86 of 94 first drafts are the reference's. And the command
ends on a copy of every position's raw keys of the head, which have been a ring since 2026-12-09 (`KEYHOLE_HEAD_RING`),
past the end of their buffer. With `KEYHOLE_HEAD_RING=0` it ends: the ten as the GPU finds them are the CPU's at 282
of 282 steps, and the head's cache hashes to `00caf0a913fff221` filled by the chains and filled in runs of 8, the same
bits (`eed15236e4922751` was the head's before). The gate wants its reference made again from the head's file of
today (`lab/qwen4_mtp.py check`) and its command the ring off, or its last part the ring's own keys.

## Qwen3.8-Flash-Next: numbers

### The head that proposes further tokens: researched, not in the engine

`results/drafting.md` says what it is (a 49th layer beside the model, 2.2 GB, that drafts
the next tokens; the main model checks them in one batch) and how it was measured. On
llama.cpp b12675, temperature 0, thinking off, three drafts a pass, one rig job each:

```
PY=$PYCPU bash lab/qwen4-mtp.sh NAME prose,code 48 mtp 3          (and: ... 48 none)
PY=$PYCPU bash lab/archive/qwen27-mtp.sh NAME prose,code,tool 128 mtp 3   (and: ... 128 none)
```

| llama.cpp | tokens a pass | tok/s without | tok/s with the head |
|---|---|---|---|
| big model, prose | 2.42 | 3.97, 4.16 | 3.80, 3.80 |
| big model, code | 3.62 | 4.08, 4.51 | 7.06, 7.14 |
| big model, a tool call | 3.71 | 4.62 | 4.56 |
| control, prose | 2.12 | 31.1 | 38.1 |
| control, code | 3.50 | 31.0 | 61.6 |

The repeats: the control's two rows (in the control's section above: 37.9 and
61.7, 2.12 and 3.50 tokens a pass); the big model on code, 34 of 37 drafts accepted and
48 tokens in 14 passes (3.4 a pass; 5.5 tok/s, the page cache cold; the tool call's
prompt did not fit in the same job); and the experts a checking batch reads, counted on
another text: 2, 3 and 4 consecutive positions pick 1.64, 2.19 and 2.70 times one
position's experts (three other texts: 1.65, 2.19, 2.69).

- Code and tool calls are drafted well (the lab's reference of the head on our exact
  model: 100%, 96% and 91% of first, second and third drafts accepted on code; 77%, 60%
  and 70% on prose, from 94 positions).
- In our engine a pass that checks three drafts reads the fixed weights once and 2.7
  times the experts. What that gives with each mode is worked out in `results/drafting.md`
  (its arithmetic of a pass, by mode): arithmetic, not measured.
- It needs, before it can run: batches that return the logits and the last layer's
  residual at every position, the recurrent state kept after each of a batch's last
  positions, and about 0.5 GB of VRAM.
- **What the server's sampling leaves of it** (2026-11-26; the server counts it
  for every request since): a greedy draft can be accepted only where the main model's
  draw is its most likely token. In the scripted session at the server's sampling
  (temperature 1, top_p 0.95, top_k 20, as Claude Code leaves it; never waiting; 1,713
  tokens) that is 791 of 797 tokens of calls (99.2%) and 760 of 916 of thinking (83.0%):

  ```
  KEYHOLE_SAMPLE=1 KEYHOLE_TURNS=1 bash lab/session.sh qwen session C/session/lead-qwen-sampled
  ```

  A real session (15,349 tokens written at 23.9 tok/s, 94% of the engine's time
  writing, no prompt read again) is why the head is next after a step's moves: calls are
  half of what such a session writes, and a pass of several positions shares the parts of
  a token that nothing else shrinks.
- **Drafts copied from the context instead** (`python -I lab/qlookup.py C`, a replay on the
  recorded sessions): 1.46 to 1.54 tokens a pass alone (calls 1.9 to 2.2, thinking 1.24):
  no substitute for the head.

**Built: the head in the engine, writing in `run`** (main 9dbe823
and e9254d2, 2026-11-26; off unless `--head FILE`; the server and the chat not wired yet).

```
$E mtp MFLASH C/qwen-engine/warm-wiki-300.bin MTP C/qwen-mtp/mtp-check-code.bin --vram-gb 0 --ram-gb 3        # the head against the lab
$E verify MFLASH C/qwen-engine/warm-wiki-300.bin C/model-check-qwen.bin --vram-gb 6 --still [--steps 46 --batch 8 --head MTP]
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 [--head MTP]
```

- **The head is the lab's:** on both check files every draft, every list of ten tokens in
  order and every pick of its experts is the reference's, three draft steps a chain (91
  chains of code, 82 of prose; the run of the code file: 91 of 91 in each step).
- **Taking back is exact:** the check file written token by token with the head (18
  passes, 30 drafts, 28 kept, 2 taken back) hashes to e6869d51beb3449c, as without the
  head at the same pin; `run --save` head off and on gives the same
  bytes, tokens and logits (code and prose, exact and still).

| 250 tokens written | without | with the head, 3 drafts | tokens a pass |
|---|---|---|---|
| exact, still, 1,627 experts pinned: code | 18.39 tok/s | 26.53 | 3.01 |
| the same: prose | 18.15 | 22.46 | 1.84 |
| never waiting: code (two runs each) | 37.1, 38.3 | 45.0, 49.0 | 3.57, 3.29 |
| never waiting: code (one more run each) | 37.51 | **45.24** | 3.57 (180 of 205 drafts kept) |

- **Less than computed, and why** (the arithmetic said 56 to 60 ms for a pass of
  four positions; it takes 79.5 ms for 3.63 tokens). The GPU's side is as computed: 17.3
  ms up to the picks, 5.7 of drafting (a draft step 1.01 ms on the GPU's clock, 1.9 with
  the read-back of its logits). **The CPU's experts are 35.4 ms of the pass and the GPU
  waits for them:** the head, its cache and the copies of the recurrent state take 880
  (847 at the load when measured again: `results/drafting.md`, section 14)
  experts' room of the hot set (2,651 experts to 1,767; VRAM serves 57 to 60% of the
  picks for 69 to 70%); a pass's positions share fewer of the CPU's experts than the
  document took (0.80 of their bytes at four positions, not 0.70); a pass moves 8 experts
  into VRAM where its tokens moved 8 each. The CPU's part per position does not fall
  with a pass's length (8.9, 8.7, 8.5 ms at 4, 6, 8 positions), so 5 and 7 drafts gain
  nothing on code (45.3 and 42.5 tok/s).
- So the head's worth now hangs on the CPU's experts and on VRAM's share: the kernel
  study measures the first (what this PC's RAM can deliver; 48.6 us an expert is
  57 GB/s), the forward pass the second (moves by the tokens kept; the head's room
  in VRAM), with the scripted session as the judge.

**The head in a session: wired into the server and the chat, on by default since 2026-11-30 (the last point below)** (main
3d12f6f and after; `serve`, `chat`, `run` and `verify` take `--head FILE [--draft K]
[--sure P]`). The runs of the scripted session, one each, the head off and on in
turn on the same build (`[KEYHOLE_SAMPLE=1] KEYHOLE_TURNS=1 bash lab/session.sh qwen
session OUT ENGINE [--head MTP]`, `qwen-exact short` for exact):

| the scripted session | written, tok/s: off, on | reading, s: off, on | tokens a pass: all, thinking, answers, calls | drafts kept | VRAM's share of the written picks: off, on |
|---|---|---|---|---|---|
| never waiting, temperature 0 | 29.2, 32.0 | 43.3, 47.8 | 3.46: 3.27, 4.00, 3.83 | 86% | 50.1%, 38.5% |
| **never waiting, the server's sampling (as the launchers run it)** | **30.3, 29.9** | 41.7, 45.1 | 3.14: 2.74, 3.86, 3.80 | 80% | 52.1%, 39.6% |
| exact, the first five requests | 18.6, 22.6 | 37.0, 39.8 | 3.10: 2.72, none, 3.86 | 95% | 41.8%, 30.7% |

- **Where the launchers run, the head gains nothing yet.** A pass's time is the CPU's
  experts, and beside the head VRAM serves 38 to 40% of the written picks, not 50 to 52%:
  a session's pass of four positions spends about 50 ms in the CPU's experts and about
  100 ms in all for 3.4 tokens. Of the 12 points lost, about 5 were the moves (8 a pass
  where its tokens moved 8 each: since mended, VRAM's share 38.5 to 44.0% and the speed
  the same, 32.0 and 32.3 tok/s, the moves being made with the GPU idle) and about 7 are
  the 886 experts of room the head takes. With sampling the drafts die in thinking (the
  draw is the most likely token at 82% of its tokens) and a refused position costs what
  a kept one costs.
- **Exact gains 22%** at temperature 0 (18.6 to 22.6 tok/s).
- **At the server's sampling** (2026-11-27, main 1b7674e; `results/drafting.md` section 14, with
  the commands): exact mode gains 6% in the same session's first five requests (17.0 to 18.1
  tok/s, 95% of drafts kept) and 10% and 3% on the code and prose replies (the same 250 tokens
  with and without the head at one seed); never waiting, the session lost 23% with the head
  (31.9 to 24.6 tok/s, 72% of drafts kept) and the code reply 3% and 20% in two pairs of runs.
  There a pass of four positions costs 3.7 steps: the CPU's experts and the waits for reads, 59
  of its 96 ms, are paid again for every position, and the head's room is about 8 ms of it. So
  the reading above, that the room is most of what the head costs in this mode, does not hold; a
  lighter head would not close the gap, and none was built.
- Past 2,050 positions the text with the head is the text without it (the 2,743-token
  prompt, then 120 tokens, exact and still: the same bytes; 16.3 to 22.3 tok/s).
- The checks of the wiring: 63 tests, the step's hash, `servecheck` 27 of 27, and
  Claude Code end to end on gpt-oss-20b (through the same loop) and on Qwen never waiting
  with the head off and on.
- **Never waiting takes the head since 2026-11-30.** The checking run in two halves (main
  afdba9e: the GPU on one half while the CPU computes the other's experts; the code reply 56.4
  and 56.9 tok/s against 60.8 and 66.2) and the moves packed beside the draft steps (91af0f5)
  turned the loss into a gain: the code reply 60.3 to 61.3 tok/s with the head against 50.6 to
  50.9 without it (`run`, 250 tokens, 2026-11-30). Two Claude Code sessions on this PC, with
  different work: 42.0 tok/s without the head (51 requests, 62,052 tokens, 5.2% of the picks
  stood in for) and 46.9 with it (17 requests, 3.12 tokens a pass, 78% of the drafts kept, 5.9%
  stood in for). So `chat.sh` gives `qwen` the head where its file is; `KEYHOLE_HEAD=0`, or the
  app's switch, gives its 2.2 GB of VRAM back to experts.

### Drafts copied from the context: a file written again at 240 tok/s for 125, the prompts of record as before (2026-12-04)

A pass writes as many tokens as its checking run keeps, and the head's drafts give 1.6 to 2.1 tokens
a pass on Qwen4-35B-A3B. Where a reply repeats what the context holds (a file written again with a
change, an edit's old text, a path, a quoted block), the tokens that followed the same words earlier
are a second source of drafts (prompt lookup decoding, `docs/prior-art.md`). Built in
`engine/src/lookup.rs` and `qwen4/draft.rs` (`Qwen4::drafts`), for `run`, `chat` and `serve`: on
wherever a pass writes exactly, off with `KEYHOLE_LOOKUP=0`; never waiting off unless `KEYHOLE_LOOKUP`
is set (1, or a floor). The model checks every draft, so the text is the text without them.

**The design.**

- **The match.** The engine holds the context's tokens (`batch`, `step` and a pass add them,
  `rewind` and `reset` cut them) and, for runs of 2, 4, 8, 16 and 32 tokens, the latest position
  where each run ended. A pass on token t looks up the longest of those runs that ends with t,
  measures the match back from its latest earlier place (up to 64 tokens), and proposes the tokens
  that followed that place. A copy may run into what it copies (a repeated pattern).
- **The guard: how far to copy.** A copied draft has no probability; the match's length stands in
  for it. In a replay of the recorded sessions (the data of `lab/qlookup.py`, by match length) the
  token after a match of 2 tokens was the copy's 33% of the time, of 3 52%, 4 to 5 61%, 6 to 7 72%,
  8 to 11 77%, 12 to 15 86%, 16 to 31 90%, 32 or more 98%; and once a copied draft is the text the
  match is a token longer, which fits the replay's deeper drafts (after a match of 8 to 11 the
  first two copies were both kept 65% of the time, three 48%). The guard starts from that table and
  counts, by the match's length when each copied draft was checked, how often it was kept (the
  table weighs as four drafts of a class; past 64 drafts a class's counts are halved). A pass copies
  while the product of those chances over its copied drafts stays at a floor: what a further
  position of a pass costs against a written token. On the 4-bit file that is 2 to 3.5 ms against
  8.2 to 9.7 (0.3), on the 8-bit file 6 to 9 ms against 13 to 15 (0.55; `results/archive/writing-history.md`,
  "The experts in 4 bits"); the floor is the line through those two points by the share of the
  passes' picks that VRAM did not serve, held to 0.3 to 0.9 (`Lookup::floor`; `KEYHOLE_LOOKUP=P`
  sets it). It counts picks, not time, so two runs of the same text draft alike. The runs below
  printed floors of 0.32 to 0.36 on the 4-bit file and 0.55 on the 8-bit one.
- **The head and the copy.** Where the copy's first draft has a chance of 0.9 or more (a match of 16
  tokens or more, by the table), the copy drafts alone and the head's step is its cache entry only
  (a step costs 0.8 to 1.0 ms). Else the head drafts as before, and while each of its drafts is the
  copy's next, the copy carries on: past the head's third step, or from the draft where its chance
  reaches 0.9, with no step of the head's. A draft both make stays where the head's confidence or
  the copy's chance keeps it. Where the head drafts another token the copy is dropped and the head
  goes on as before. At most 7 drafts a pass, a short run of 8.
- **What it costs.** A run of 8 positions needs eight copies of the recurrent layers' state where
  three drafts need four: four more of 65.9 MB on this model (30 layers of 2.2 MB), the room of 149
  experts of the 4-bit file and 79 of the 8-bit one; on Flash-Next four of 118 MB, 170 experts. The
  loads below held 152 experts fewer with it (4,968 against 4,816, 4,970 against 4,815, 4,952
  against 4,800) and 80 fewer on the 8-bit file (2,632 against 2,552). Where copying is off the load
  is as before.

**Measured.** Main's behaviour is `KEYHOLE_LOOKUP=0` of the same build (the switch takes every
line of the copy out: no history, no further copies of the state). One run each, a rig job each or
two, the most likely token, 600 tokens, the 4-bit-experts file:

```
D=models/Qwen4-35B-A3B-GGUF; MQ4E=$D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf
[KEYHOLE_LOOKUP=0] KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 $E run $MQ4E \
    engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 131072 --ram-gb 24 --batch 1024 \
    --head $D/mtp-Qwen4-35B-A3B-Q8_0.gguf [--temperature 1 --top-p 0.95 --top-k 20 --seed 1]
```

The two prompts that repeat are tracked: `engine/fixtures/qwen4-35b-copy-again.bin` (3,322 tokens)
and `qwen4-35b-copy-edit.bin` (3,331), each Qwen4-35B-A3B's chat format with effort off (`<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think></think>`)
around "Here is the file engine/src/qwen4/keep.rs of a Rust project:", the file as of commit
e3a246e (207 lines) in a ```rust block, and either "Write out the whole file again with one change:
rename the method `pin` to `hold`, where it is defined and where its documentation names it. Reply
with the complete file in one code block and nothing else." or "Change `restart` so that it measures
how long it takes and prints that with eprintln! just before it returns. Show the edit as the old
lines, exactly as they are in the file, in one code block, and then the new lines in another.",
made by `$E tokens $MQ4E @TEXT OUT.bin`. The prompts of record that repeat little:
`$C/qwen-keep/chat.bin` (10,000 tokens of a session) and the code prompt
(`engine/fixtures/qwen-code-prompt.bin`, 1,354 tokens).

| the most likely token | without: tok/s (ms a token); tokens a pass | with the copies | copied drafts made, kept |
|---|---|---|---|
| keep.rs written again | 125.40 (7.97); 2.73 | **239.81 (4.17); 7.41** | 507, 500 (74 passes, 71 without a step of the head's) |
| an edit's old lines | 130.99 (7.63); 2.55 | **245.40 (4.07); 7.50** | 513, 509 (74, 73) |
| the session-like prompt | 100.58 (9.94); 1.64 | 100.90 (9.91); 1.67 | 33, 22 (6, 3) |
| the code prompt | 119.75 (8.35); 2.08 | 121.14 (8.25); 2.14 | 2, 2 (2, 0) |
| drawn as the server draws (seed 1): keep.rs again | 136.89 (7.31); 2.50 | **248.44 (4.03); 6.98** | 509, 495 (73, 72) |
| drawn: the session-like prompt | 105.28 (9.50); 1.56 | 102.61 (9.75); 1.47 | 13, 9 (4, 0) |
| the 8-bit file (`KEYHOLE_WARM=64`), the code prompt | 84.32 (11.86); 2.23 | **88.90 (11.25); 2.44** | 100, 80 (16, 14) |

(The two drawn rows had a fault found on 2026-12-06: `run` read the sampler's `--top-k 20` as the
attention's budget too, 20 positions for 2,048; `results/README.md`, "The drawn runs' budget". Both
columns had it, so with the copies against without stands; the tok/s are not the model's.)

- **Where the reply repeats, nearly twice as fast.** Of the passes on keep.rs written again, 72
  checked 8 positions and kept 7.90 tokens a pass, at 31.1 ms a pass where a pass of 4 cost 24.0
  without the copies: past the fourth, a position costs 1.8 ms. The edit's 73 passes of 8 kept 7.95
  at 30.8 ms. On the GPU's clock a written token fell from 5.95 ms to 3.49.
- **Where it repeats little, no loss.** The code prompt wrote the same text a little faster (the
  copies' 2 drafts and the head's own; a pass of each length cost what it cost without: 14.2, 16.7,
  19.9, 22.0 ms against 13.9, 16.7, 19.7, 22.6). The session-like prompt's two texts part at token 73,
  where two tokens are near a tie and the two loads held other hot sets (below); the speed is the
  same. Drawn, the texts part from the start, and with them how often the head drafts (250 passes
  of one position against 197); compared as the records compare drawn runs, by what a pass of each
  length cost: 12.4, 16.4, 19.1, 20.7 ms with the copies, 12.8, 16.4, 19.1, 20.7 without. The 152
  experts the copies take cost 0.6 to 0.8 points of the picks VRAM served (86.1% against 86.9%,
  88.1% against 88.7%), which did not show in the speed.
- **On the 8-bit file**, where a further position costs 5.6 ms (a pass of 8: 55.4 ms, of 4: 32.8),
  the floor rose to 0.55 as the line says, and the code prompt's reply copied 100 drafts and kept 80:
  5.4% faster. Its two texts also part at a near tie (hot sets of 2,552 and 2,632 experts).
- **Exactness.** With the hot set pinned and no expert moving (`--vram-gb 8 --still`: 4,521
  experts in both loads), 150 tokens kept with `--save` (every token's logits) are the same bytes
  with and without the copies, on keep.rs written again (23 passes of 6.52 tokens against 56 of
  2.68), and on the session-like prompt, where with nothing moving VRAM served under half of the
  picks, the floor rose to 0.90 and nothing was copied (`cmp`). Without the pin the loads differ by the copies'
  room, and a near tie can then fall the other way, as it does between any two hot sets
  ("A hot set of another size moves a pick"). The gates, on this build: Qwen4-35B-A3B's 8-bit file
  `c01cb1a95f03ab1d` and the 4-bit one `7b1ae35bde8da98a` (all 1,840 picks, KL about 1e-9; neither
  loads the head, so the copies are not in them); `engine back` on Flash-Next with the head and the
  copies on (`--vram-gb 5 --still --batch 4 --tokens 8 --at 40 --head $HEAD`), `the same bits at 9
  of 9 rows`, `44fb1d4e934ae8fc` (its `--batch 4` holds a short run to 4 positions, so it copies at
  most 3); `cargo test`, 150 passed, among them the copies' own four.
- **Not checked:** never waiting (the copies are off there unless set; measured since, in the next
  section: they stay off); Flash-Next with the head exactly (`qwen-exact`; its 170 experts' room
  was not weighed); a session, whose tool calls are where copies should pay (in a real session
  on this model's 4-bit file, 634 of one reply's 642 tokens were calls); the 8-bit file on the texts that repeat;
  more than one seed drawn; a checking run of 5 to 8 positions in halves (`KEYHOLE_HALVES` other
  than 0: its halves are made for first halves of up to 3 positions); the match rules' constants
  (the runs looked up, TRUST at 0.9, the guard's weight and memory) were set from the replay, not
  tuned on the engine.
- `engine tokens MODEL TEXT|@FILE [OUT.bin]` reads its text from a file and writes the prompt file
  `run` reads. With `KEYHOLE_TURNS`, a server's line for the tokens written before a prompt adds how
  many of the drafts were copied and kept.

### Copied drafts never waiting: off by default on both models (2026-12-04)

Never waiting, a wanted expert in neither VRAM nor RAM is stood in for, so the shape of a pass (how
many positions it checks) and the room in VRAM move which picks are stood in for, and with them the
text. A change there goes on by default only if the share of picks stood in for is no worse, the
distance from exact is no worse (the same most likely token at as many positions, the mean KL no
larger) and it is faster. The copies of the section above meet none of the three on Flash-Next's
`qwen`, and miss the distance on Qwen4-35B-A3B's `qwen4-35b`: they stay off never waiting
(`KEYHOLE_LOOKUP=1` turns them on). One build (main `cf4d165`), copies off (`KEYHOLE_LOOKUP=0`)
against on (`=1`), one rig job a pair or a session:

```
F=engine/fixtures; HEAD=models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf; FN=(--ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD)
KEYHOLE_LOOKUP=0|1 KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin "${FN[@]}" --follow $C/qwen-engine/exact-code-250.bin   (prose: $C/qwen-ref/prose-tokens.bin, exact-prose-250.bin)
$E run $MFLASH $WARMQ $F/qwen-copy-again.bin --tokens 250 --ctx 32768 --ram-gb 24 --save AGAIN.bin; KEYHOLE_LOOKUP=0|1 $E run $MFLASH $WARMQ $F/qwen-copy-again.bin "${FN[@]}" --follow AGAIN.bin
KEYHOLE_LOOKUP=0|1 KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $F/qwen-copy-again.bin --tokens 600 "${FN[@]}"   (and $F/qwen-copy-edit.bin)
KEYHOLE_LOOKUP=0|1 KEYHOLE_TURNS=1 KEYHOLE_TIMES=1 bash lab/session.sh qwen session OUT engine/target/release/keyhole-engine.exe --head $HEAD
```

Flash-Next's tokenizer gives the Qwen4-35B-A3B prompts' tokens exactly (`engine tokens $MFLASH
@TEXT`, `cmp`), but its chat format with thinking off has no system turn and ends
`<think>\n\n</think>\n\n`; the same two texts in it are `$F/qwen-copy-again.bin` (3,311 tokens) and
`qwen-copy-edit.bin` (3,320).

| Flash-Next, `qwen` (never waiting, the head) | copies off | copies on |
|---|---|---|
| experts in VRAM at the load: the code, copy, prose prompts | 2,459; 2,307; 2,775 | 2,288; 2,134; 2,605 |
| exact's code reply followed: the same most likely token; KL; picks stood in for; tok/s | 242 of 249; 1.47e-2; 5.7%; 60.16 | 241; 2.04e-2; 5.9%; 59.60 |
| exact's prose reply followed | 237; 2.22e-2; 6.2%; 43.32 | 239; 2.19e-2; 6.4%; 42.31 |
| exact's keep.rs written again followed; and tokens a pass | 249; 5.1e-5; 10.7%; 49.55; 3.97 | 249; 3.5e-5; 11.5%; 52.23; 6.58 |
| keep.rs written again, 600 tokens (the same text both ways): tok/s, a pass, stood in for | 54.79; 3.97; 8.5% | 56.08; 6.90; 9.1% |
| an edit's old lines, 600 tokens (the same text) | 57.53; 3.97; 8.3% | 61.24; 7.23; 8.9% |
| the scripted session, two runs: tok/s (tokens written) | 42.8, 44.3 (1,099) | 39.9, 41.8 (1,309) |
| its replies 1 to 7: tokens a pass; VRAM's share of the picks; stood in for | 3.51; 45.8%; 10.09% | 3.63; 42.4%; 10.83% |

- **Why it loses.** The four further copies of the recurrent state take 170 experts' room, and never
  waiting stands in for more picks on every text: 0.2 points more on the code and prose replies, 0.6
  to 0.8 on the texts that copy. The code reply copied 4 drafts and moved further from exact all the
  same. And a pass of eight costs here what its tokens are worth: on keep.rs 131 to 136 ms against
  72.5 to 80.1 for a pass of four, the four further positions 13 to 14 ms each (on Qwen4-35B-A3B's
  4-bit file, exact, 1.8), as each brings picks that memory does not hold. In the session the
  passes of eight cost 167.8 and 188.8 ms for 8 tokens, 21.0 to 23.6 ms a token, where a pass of four
  cost 21.7 to 23.4 ms a token; and a pass of four cost 86.4 and 90.2 ms against 79.3 and 85.3
  without the copies. The guard's floor was 0.90 there (VRAM served under half of the picks), so
  only matches of 16 tokens or more were copied: 122 drafts, 115 kept.
- **The session.** Never waiting writes the same text in every run of the same load: each side's
  two runs wrote the same tokens, and the two sides part from the third reply on, where the run
  with the copies wrote 248 tokens and a call and the one without ran to its limit of 384. On the
  first two replies, the same text on both sides, 11.6% and 11.9% of picks were stood in for with
  the copies, 11.2% and 11.7% without.
- **Within the head's own room** (measured with a build that capped the copies at the head's three
  drafts, so that the load holds as many experts as without them; not kept): the code and prose
  replies made the same drafts and wrote the same text as without copies (242, 1.47e-2, 5.7%; 237,
  2.22e-2, 6.2%); keep.rs written again 249, 4.7e-5, 10.6%, but 3.79 tokens a pass against 3.97 and
  44.59 tok/s against 49.55 (one run): there the head alone already keeps 3.97 tokens of a pass of
  four. The session 44.1 tok/s (1,545 tokens, its own text from the third reply; 2.92 tokens a
  pass, 8.10% stood in for). Nothing to gain.

The same on Qwen4-35B-A3B's 8-bit file never waiting with the head, as `chat.sh qwen4-35b` starts
it (`KEYHOLE_BAR=0 KEYHOLE_TABLE=1 KEYHOLE_WARM=64 KEYHOLE_HEAD_LIST=65536`, `--ctx 32768 --ram-gb 24
--no-wait 0 --head $D/mtp-Qwen4-35B-A3B-Q8_0.gguf`), against its exact runs kept with the same
environment and no head (`--tokens 250 --save`) after `$F/qwen-code-prompt.bin` and
`$F/qwen4-35b-copy-again.bin`; the session by `lab/session.py session ENGINE OUT MODEL WARM FLAGS`
(lab/session.sh starts Flash-Next alone). The third column is the build capped at the head's room.

| Qwen4-35B-A3B, `qwen4-35b` | copies off | copies on | within the head's room |
|---|---|---|---|
| experts in VRAM: the code, copy prompts | 3,008; 2,890 | 2,928; 2,810 | 3,009; 2,890 |
| exact's code reply followed: the same token; KL; stood in for; tok/s | 248 of 249; 2.24e-3; 0.2%; 93.06, 87.01, 87.28 | 246; 2.60e-3; 0.2%; 85.86, 87.79 | 248; 2.43e-3; 0.2%; 88.14 |
| exact's keep.rs written again followed; tokens a pass | 249; 5.0e-7; 0.3%; 74.11, 69.98; 2.91 | 249; 3.7e-7; 0.3%; 93.34; 6.76 | 249; 4.5e-7; 0.3%; 84.27; 3.85 |
| the scripted session: tok/s (tokens); a pass; stood in for | 76.4, 76.2 (1,300, the same text); 2.44; 0.13% | 78.0 (1,288); 2.72; 0.15% | 78.4 (1,206); 2.49; 0.14% |

- VRAM and RAM hold nearly all of this file's experts, so never waiting stands in for 0.1 to 0.3% of
  picks either way. But with the copies the code reply is further from exact in each of its runs
  (246 against 248 of 249, KL 2.60e-3 against 2.24e-3: the load holds 80 experts fewer), and no
  faster; a file written again is 26 to 33% faster and the session 2% (another text from its second
  reply). Within the head's room no expert is lost, but where the copy agrees with the head a pass
  keeps a draft the head alone would have stopped before (220 drafts made against 214 on the code
  reply, none copied), so the passes and with them what is stood in for change: KL 2.43e-3 against
  2.24e-3, the same most likely token at 248. A file written again is 14 to 20% faster there, the session
  78.4 tok/s (its own text from the fourth reply). Both forms fail "the mean KL no larger" on the
  code reply.
- **Not checked:** prose on Qwen4-35B-A3B; a session drawn as the server draws, or with the Swift
  adapter; the code reply's second job on this model ran each side twice and kept the file of the second run only;
  the state's further copies anywhere but in VRAM.

## The GPU's part of a written token, kernel by kernel

### Built: a pass's work behind its output (`KEYHOLE_BEHIND`)

- A checking run's head catch-up goes behind the run's output, before the CPU waits for the logits:
  every position after the first as if all drafts stay, the run's residuals saved first (`Head::saved`,
  `head_run`'s `ALL`). `take_back` then copies the saved residual of the last position that stays into
  `Head::last`, in one submission with the n-gram history's. The entries of the positions that stay are
  the same kernels on the same inputs; the others are written again before anything reads them, as a
  draft step's are.
- A pass of one position (no draft) runs its head's write-back behind its output, and leaves its moves
  to the next pass's first draft step, on the copy engine, as a checking run's are (before: packed in
  the output's shadow and copied on wgpu's queue ahead of the next draft step).
- A prompt (`batch`) first makes the moves a pass left, by that pass's own picks; before, a long piece
  left them to the next step, which made them by the piece's picks.
- `KEYHOLE_BEHIND=0`: as before.

Main (`4cd3a37`) against the branch, one run each in one sitting, alternating, the same 600 tokens with
the most likely token (the same written tokens on both prompts), ms a pass by the positions its checking
run had:

| positions | chat, main | chat, branch | code, main | code, branch |
|---|---|---|---|---|
| 1 | 12.1 | 12.0 | 12.6 | 12.5 |
| 2 | 14.8 | 14.6 | 15.2 | 15.1 |
| 3 | 17.8 | 17.7 | 18.1 | 17.7 |
| 4 | 18.6 | 18.5 | 20.9 | 19.7 |
| planning the moves + waiting for the first draft step, ms a pass | 0.10 + 0.55 | 0.13 + 0.45 | 0.16 + 0.47 | 0.17 + 0.40 |
| tok/s | 111.83 | 112.62 | 131.82 | 133.56 |

(The drawn runs of this paragraph had a fault found on 2026-12-06: `run` read the sampler's
`--top-k 20` as the attention's budget too, 20 positions for 2,048; `results/README.md`, "The drawn
runs' budget". Both builds had it; the tok/s are not the model's.)
Drawn (`--temperature 1 --top-p 0.95 --top-k 20 --seed 1`): planning and the first wait 0.08 + 0.54
against 0.15 + 0.41 on chat, 0.12 + 0.50 against 0.14 + 0.41 on code; code wrote the same tokens, 129.79
tok/s against 130.60; chat's drawn text parted after some 30 tokens (the prompt's pieces of 1,024 add
their sums in an order that follows what RAM holds, so two runs' last bits differ; a draw near a
boundary then parts), so its tok/s (107.93 against 140.74) compares two texts and says nothing.
Flash-Next's default mode (docs/benchmarks.md's command with `--head`, code prompt, 250 tokens): 65.16 tok/s
on main, 65.05 on the branch; planning and the first wait 0.49 + 1.43 against 0.66 + 1.15.

About 0.07 ms a pass, under 1% and inside a run's spread in tok/s.

### The thirteenth pass: the next pass's first draft step on a guess, behind the output

"The twelfth pass" priced the next lever for prose-like replies at about 0.49 ms a pass: a pass's first
draft step waits for the CPU to read the logits, pick and submit it, then begins some 0.15 ms late after
the GPU's idle. Built here: the GPU finds the most likely token behind the checking run's output, and the
next pass's first draft step runs on that guess while the CPU reads the logits and picks.

### Built: the first draft step on a guess (`KEYHOLE_GUESS`)

- **The guess.** Behind a pass's run (a checking run, or a pass's run of one position), `k::BEST` finds
  the most likely token after each of its positions, of equal logits the last as sampling.rs
  `most_likely` takes it (two rounds, as the head's ten largest: 64 workgroups a position, then one), and
  sets an event. The CPU, which waits for the run's logits anyway, reads them, and stops where a pass
  that writes the most likely token stops: the first draft that is not the most likely token after the
  position before it. The guess is the most likely token there, at the position after it.
- **The step.** It is submitted behind the head's catch-up of the run and waits inside its submission for
  an event the CPU sets, as a layer waits for the CPU's sums. The CPU puts into RAM the step's `Pos`, the
  row of `Head::saved` (the run's residuals) of the position before, and the guessed token's row of the
  head's embedding, decoded as `head_run` decodes it (the table stays in RAM, 286 MB in Q4_0); the GPU
  copies them in (`k::COPY_ROW` for the residual's row) and runs the step's kernels, which set an event of
  their own once the ten are in RAM. The CPU does its part before it reads the logits.
- **The next pass.** Where its token and position are the guess's, `head_run` runs nothing again and
  `head_top` reads the ten behind the guess's event: the same kernels on the same inputs, the same bits.
  Elsewhere the step runs again as before. What the guessed step wrote into the head's cache past the
  text is written again before anything reads it, as a draft that is not kept leaves it.
- **A guess inside what a draw kept.** A draw may keep a draft that the most likely token would not;
  the guess is then at a position the run kept, and its step wrote over the catch-up's entry there,
  which no later run of the head writes again. `take_back` writes it again, as a catch-up of that one
  position writes it. Found with a trace of every draft step's token and confidence (`KEYHOLE_TRACE`,
  a line added for the check and not kept): drawn on `chat.bin`, without it the confidence parted from
  that of `KEYHOLE_GUESS=0` at position 10,356, 28 positions after the first such guess (10,328), and the
  passes' drafts parted from main's with it (79 passes that made one draft for 77); with it, 3 entries
  written again in 600 tokens, every step's confidence is that of `KEYHOLE_GUESS=0` to the bit and the
  drafts are main's.
- **A pass of one position** makes its moves in its output's shadow again when it guesses, as main does,
  their copies on the queue behind the guessed step: left to the next pass's first draft step (the
  twelfth pass), they were packed after it.
- `KEYHOLE_GUESS=0`: as before; it is also off with `KEYHOLE_HEAD_PROFILE`, and where the head's ten do
  not come into RAM (`KEYHOLE_HEAD_TOP`).

## Host time behind a written token on an RX 9070 XT and a Ryzen 9 5900X

### The head's drafts with the pool pinned: the settings stay

With `KEYHOLE_POOL_PIN=1` and KEYHOLE_SPARE_GB=0.6, the code prompt and 600 tokens, each value twice
in mirrored order in one rig job, the text the same in all runs:

| KEYHOLE_SURE | passes | tokens a pass | drafts made, kept | written tok/s |
|---|---|---|---|---|
| 0.3 | 252 | 2.38 | 525, 348 (66%) | 158.49, 153.48 |
| 0.4 | 263 | 2.28 | 463, 337 (73%) | 161.03, 151.80 |
| 0.5 (the word's) | 267 | 2.25 | 421, 333 (79%) | 163.32, 154.86 |
| 0.6 | 278 | 2.16 | 383, 322 (84%) | 161.25, 153.87 |
| 0.7 | 285 | 2.11 | 358, 315 (88%) | 159.90, 157.42 |

The job slowed some 6 tok/s from its first half to its second, so the pairs are what to compare:
0.5 is the best or within a run's noise of it. `KEYHOLE_DEEP` from 0.7 to 0.95 left the drafts at
267 passes and 333 kept (421 to 427 made): it acts from the fourth draft on, which a pass of 2.25
tokens seldom reaches; its tok/s (one run at 131.73, read 361.86, disturbed) say nothing more.
`--draft` 6, 8 and 10 gave the same passes and drafts and 162.40 to 162.81 tok/s. So the word's
SURE 0.5, DEEP 0.9 and draft 8 stay.
