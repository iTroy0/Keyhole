# Qwen3.8-Flash-Next (`qwen4exp`): the forward pass

This page is the reference for Qwen3.8-Flash-Next's text model: what it computes for a token, written
so that an engine can be built from it without reading llama.cpp. It is a record of the model and of how
the lab's reference and the engine were checked against it (2026-11-25); it does not change when the
engine's speed does. For current speeds see [docs/benchmarks.md](benchmarks.md); the head and the vision
encoder have their own pages ([../results/drafting.md](../results/drafting.md#qwen38-flash-nexts-multi-token-prediction-head), [qwen4-vision.md](qwen4-vision.md)).

## What holds today

As of 2026-12-11, checked against the engine's code. The sections below are the model's reference as written and
checked on 2026-11-25; the table after this section gives each one's standing. Two models have this architecture
(`qwen4exp`) and the engine runs both on one path: Qwen3.8-Flash-Next and Qwen4-35B-A3B, the same layers made smaller
([qwen4-35b.md](qwen4-35b.md), section 2). Their sizes, from the files' headers:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| layers: linear attention, sparse attention (layer l is attention where l mod 4 = 3) | 48: 36, 12 | 40: 30, 10; block 40 of its file is the drafting layer |
| width; residual streams; the mixers' low rank | 2560; 4; 320 | 2048; 4; 256 |
| linear attention: key heads, value heads, head size | 16, 48, 128 | 16, 32, 128 |
| attention: query heads, key-value heads, head size; dims turned by RoPE | 24, 2, 256; 64 | 16, 2, 256; 64 |
| the indexer: heads of 128; a block; the budget | 4; 4 positions; 2,048 positions | the same |
| experts a layer; picked a token; an expert's width; the shared expert's | 512; 10; 640; 640 | 256; 8; 512; 512 |
| the n-gram table: weights a row, type, where | 160, Q4_0, the embedding's file | 128, Q8_0, a file of its own |

- **A layer** ([section 4](#4-one-token-at-position-p-start-to-end)): a mixer of the four streams, the token mixer, a
  write-back, a second mixer, the MoE, a write-back; the output mixer stands in for the final norm. The mixers are
  hyper-connections with a sigmoid gate a stream ([section 5](#5-the-mixer-hyper-connections-gated-residual);
  `engine/src/qwen4_kernels/mixer.rs`).
- **The linear attention** ([section 6](#6-the-linear-attention-layer-gated-deltanet); `qwen4_kernels/delta.rs`): a
  convolution over the last four positions, then the gated delta rule on a 128 x 128 state a value head (decay, the
  β-weighted correction, a sigmoid output gate), value head j reading key head j mod 16. A run of several positions
  keeps the state after each of them in a ring of copies, so that drafts not kept are taken back (`k::RING`).
- **The sparse attention** ([section 7](#7-the-sparse-attention-layer-and-its-indexer); `qwen4_kernels/attention.rs`,
  `indexer.rs`): a query reads the positions of the indexer's 512 best blocks of four and the tail of its own; below
  2,051 positions it reads every block, dense and causal. Past 2,050 the engine attends as the model does
  ([results/exactness.md](../results/exactness.md#the-indexer-past-2050-positions-the-engine-attends-as-the-model-does), "The indexer").
- **The n-gram layer** ([section 8](#8-the-n-gram-lookup-layer-1-only)): at layer 1 only, 16 rows of a hashed table (8
  heads on the last two tokens, 8 on the last three), gated a stream and convolved with dilation 3. The CPU hashes the
  tokens and reads the rows from the drive for every token (`qwen4/rows.rs`, `rows_ask`); the GPU computes the update
  (`qwen4_kernels/ple.rs`).
- **The MoE** ([section 9](#9-the-moe-every-layer); `qwen4_kernels/router.rs`, `experts.rs`): the router's softmax
  over every expert, the 10 (8) best renormalized, and the shared expert behind a sigmoid of its own.

**Where it is computed** (the module documentation of `engine/src/qwen4.rs`):
- **The GPU** (Vulkan through wgpu, `engine/src/qwen4_kernels/`): every fixed weight, all in VRAM (4.61 GB on
  Flash-Next's 4-bit file, [section 12](#12-what-a-token-costs-here); about 2.5 GB on Qwen4-35B-A3B's 8-bit file);
  every layer up to the experts' input and the router's picks; the state (the linear attention's matrices and windows,
  the n-gram layer's history, the keys and values); the shared expert, the experts VRAM holds, the output mixer and
  the logits.
- **The CPU**: each token's embedding row and its 16 n-gram rows, read from the model's files (Qwen4-35B-A3B's words
  keep the embedding table in RAM, `KEYHOLE_TABLE=1`); the experts held in locked RAM (`engine/src/cpu.rs`, with
  AVX-512 or AVX2, `simd.rs`); and the reads from the drive of the experts neither holds (`store.rs`). On Flash-Next
  exact mode waits for them and the default mode stands in for them; Qwen4-35B-A3B's files in 4 to 6 bits fit VRAM
  and RAM, and no token reads the drive ([docs/benchmarks.md](benchmarks.md)).
- **Keys and values** are kept in 32 bits ([section 11](#11-state)); past a context of 131,072 Qwen4-35B-A3B's words
  keep them in 16 bits (`KEYHOLE_KV16`), and its exact words keep the old positions' in RAM, which the GPU reads over
  the card's link (`KEYHOLE_KVRAM`, `engine/src/qwen4/kvram.rs`).

## The sections, by standing

"Holds": what the engine does today, as the section says.

| section | standing |
|---|---|
| [1. Names and conventions](#1-names-and-conventions) | holds: the notation the engine's code follows (`qwen4.rs` cites this page's sections) |
| [2. Formats in the file](#2-formats-in-the-file) | holds for Flash-Next's 4-bit file; the engine reads more types since: the 8-bit files and unsloth's K-quant and IQ4_XS files of Qwen4-35B-A3B ([quants.md](quants.md)) |
| [3. Constants](#3-constants) | holds for Flash-Next; Qwen4-35B-A3B's sizes are in the table above |
| [4. One token at position p, start to end](#4-one-token-at-position-p-start-to-end) | holds (`qwen4/step.rs`, `qwen4_kernels/`) |
| [5. The mixer (hyper-connections, "gated residual")](#5-the-mixer-hyper-connections-gated-residual) | holds (`qwen4_kernels/mixer.rs`) |
| [6. The linear-attention layer (Gated DeltaNet)](#6-the-linear-attention-layer-gated-deltanet) | holds (`qwen4_kernels/delta.rs`) |
| [7. The sparse-attention layer and its indexer](#7-the-sparse-attention-layer-and-its-indexer) | holds (`qwen4_kernels/attention.rs`, `indexer.rs`) |
| [8. The n-gram lookup (layer 1 only)](#8-the-n-gram-lookup-layer-1-only) | holds (`qwen4_kernels/ple.rs`, `qwen4/rows.rs`) |
| [9. The MoE (every layer)](#9-the-moe-every-layer) | holds (`qwen4_kernels/router.rs`, `experts.rs`, `cpu.rs`) |
| [10. Where the code left me unsure, and where the two implementations differ](#10-where-the-code-left-me-unsure-and-where-the-two-implementations-differ) | history of 2026-11-25; positions past 2,050 were checked since ([results/exactness.md](../results/exactness.md#the-indexer-past-2050-positions-the-engine-attends-as-the-model-does), "The indexer") |
| [11. State](#11-state) | holds as sizes; 16-bit keys and values and old ones in RAM past 131,072 on Qwen4-35B-A3B (above) |
| [12. What a token costs here](#12-what-a-token-costs-here) | holds as Flash-Next's bytes; its times are estimates of 2026-11-25, today's are in [docs/benchmarks.md](benchmarks.md) |
| [13. For the engine: what to watch](#13-for-the-engine-what-to-watch) | holds: the traps the engine was built around |
| [14. How this was checked (2026-11-25)](#14-how-this-was-checked-2026-11-25) | holds as the gate's first record; the gates and hashes of today are in [CONTRIBUTING.md](../CONTRIBUTING.md), "The gates" |

Sections:

- [What holds today](#what-holds-today)
- [The sections, by standing](#the-sections-by-standing)
- [1. Names and conventions](#1-names-and-conventions)
- [2. Formats in the file](#2-formats-in-the-file)
- [3. Constants](#3-constants)
- [4. One token at position p, start to end](#4-one-token-at-position-p-start-to-end)
- [5. The mixer (hyper-connections, "gated residual")](#5-the-mixer-hyper-connections-gated-residual)
- [6. The linear-attention layer (Gated DeltaNet)](#6-the-linear-attention-layer-gated-deltanet)
- [7. The sparse-attention layer and its indexer](#7-the-sparse-attention-layer-and-its-indexer)
- [8. The n-gram lookup (layer 1 only)](#8-the-n-gram-lookup-layer-1-only)
- [9. The MoE (every layer)](#9-the-moe-every-layer)
- [10. Where the code left me unsure, and where the two implementations differ](#10-where-the-code-left-me-unsure-and-where-the-two-implementations-differ)
- [11. State](#11-state)
- [12. What a token costs here](#12-what-a-token-costs-here)
- [13. For the engine: what to watch](#13-for-the-engine-what-to-watch)
- [14. How this was checked (2026-11-25)](#14-how-this-was-checked-2026-11-25)

What the model computes for a token, written so that the engine can be built from it
without reading llama.cpp. Text only: the vision encoder and the multi-token-prediction
head are in separate files and are left out.

**Status (2026-11-25).** Written from code, then checked by running it: `lab/qwen4.py`
implements this document and gives llama.cpp's most likely token at every position of
three prompts, as close to llama.cpp as llama.cpp's own two backends are to each other;
and the engine, built from this document alone, matches `lab/qwen4.py` in f32 (section 14).
Sources, all read in full where they concern text:

- llama.cpp b12675 (`tools/llama.cpp/src-b12675`, the build the project runs):
  `src/models/qwen4exp.cpp`, `src/models/delta-net-base.cpp`, `src/llama-graph.cpp`
  (`build_moe_ffn`, `build_ffn`, `build_norm`, `build_inp_embd`, `build_rope`),
  `src/llama-memory-hybrid-idx.cpp` (the indexer's blocks), `src/llama-kv-cache.cpp`
  (`get_prev_tokens`, cell positions), `src/llama-batch.cpp` (positions of text tokens),
  `conversion/qwen4exp.py` and `conversion/qwen.py` (what the converter did to the
  checkpoint's tensors), and the CPU kernels in `ggml/src/ggml-cpu/ops.cpp`
  (`gated_delta_net`, `ssm_conv`, `rms_norm`, `rope`, `lightning_indexer`, `dsv4_hc_pre`,
  `dsv4_hc_post`) and `ggml-quants.c`.
- The reference implementation in transformers, fetched 2026-11-25 into
  `tools/qwen4exp-ref/`: `modeling_qwen4_exp.py` (123,113 bytes) and
  `configuration_qwen4_exp.py` (15,876 bytes) from the `main` branch, and the model's
  `config.json` (4,745 bytes) from Hugging Face.
- The GGUF's 68 metadata keys (`lab/gguf_bytes.py` `header()` on shard 1) and its tensor
  table (`results/cache/qwen4exp-tensors.txt`).

Where llama.cpp and transformers differ, both are given (section 10). They agree on
everything a prompt shorter than 2,051 tokens touches.

## 1. Names and conventions

- d = 2560, the width. H = 4 residual streams. D = H·d = 10,240.
- x = (x₀, x₁, x₂, x₃), each in R^d: the residual of one token, 10,240 numbers.
- RMS(v) = v / sqrt(mean(v²) + ε), ε = 1e-6 everywhere (`attention.layer_norm_rms_epsilon`).
- σ(v) = 1/(1+e^−v); silu(v) = v·σ(v); softplus(v) = ln(1+e^v) (llama.cpp returns v when
  v > 20).
- A GGUF tensor of dims `[in, out]` (innermost first) is a matrix of `out` rows of `in`
  weights; `W·v` means o_j = Σᵢ W[j][i]·vᵢ. Row j starts at byte j × (bytes of one row).
- Stacked experts `[in, out, 512]`: expert e is rows e·out to (e+1)·out−1 of a
  (512·out) × in matrix, one contiguous run of bytes.
- "γ of [10240], per stream": stream s uses elements s·2560 to s·2560+2559. llama.cpp
  loads these as [2560, 4].
- Norm weights in the file are the ones to multiply by: the converter added 1 to every
  "zero-centred" weight (transformers' `Qwen4ExpTextRMSNorm` multiplies by 1 + w). The
  gated norm of the linear attention (`ssm_norm`) was not changed and is used as stored.

## 2. Formats in the file

All blocks hold 32 weights. "f16" is IEEE half.

| ggml type | name | bytes / 32 | block layout | weight i of the block |
|---|---|---|---|---|
| 0 | F32 | 128 | 32 little-endian f32 | as stored |
| 1 | F16 | 64 | 32 f16 | as stored |
| 30 | BF16 | 64 | 32 bf16 (top half of an f32) | as stored |
| 8 | Q8_0 | 34 | f16 scale d, 32 int8 q | d·qᵢ |
| 2 | Q4_0 | 18 | f16 d, 16 bytes b | i < 16: d·((bᵢ & 15) − 8); i ≥ 16: d·((b_{i−16} >> 4) − 8) |
| 20 | IQ4_NL | 18 | f16 d, 16 bytes b | i < 16: d·T[bᵢ & 15]; i ≥ 16: d·T[b_{i−16} >> 4] |

T = (−127, −104, −83, −65, −49, −35, −22, −10, 1, 13, 25, 38, 53, 69, 89, 113)
(`kvalues_iq4nl`). Every decoded weight is exact in f32 (an f16 times a small integer).

Shard 1 (`...-00001-of-00002.gguf`, 10.9 MB) holds the metadata and the tokenizer and no
tensors. Shard 2 holds all 1,056 tensors; its data starts at byte 67,904 (the end of its
header, aligned to 32), and a tensor's file offset is that plus its offset in the GGUF
table (`results/cache/qwen4exp-tensors.txt` lists the file offsets already added up).
Weights by kind (that listing, summed):

| what | type | GB | share |
|---|---|---|---|
| routed experts, 48 × 512 × 3 matrices | IQ4_NL | 67.948 | 66.6% |
| n-gram table `per_layer_token_embd` | Q4_0 | 28.800 | 28.2% |
| everything else (all of it read by every token) | mostly Q8_0 | 4.615 | 4.5% |
| token embedding table | Q8_0 | 0.675 | 0.7% |

## 3. Constants

From the metadata (key prefix `qwen4exp.`) unless marked.

| what | value | key |
|---|---|---|
| layers | 48 | `block_count` |
| width d | 2560 | `embedding_length` |
| vocabulary | 248,320 | tokenizer |
| layer kinds | layer l is attention when l mod 4 = 3 (3, 7, …, 47), linear attention otherwise | `attention.recurrent_layers`, `full_attention_interval` 4 |
| residual streams H | 4 | `hyper_connection.count` |
| mixer low rank | 320 | `hyper_connection.low_rank` |
| attention heads, kv heads, head dim | 24, 2, 256 | `attention.head_count`, `head_count_kv`, `key_length`, `value_length` |
| rotary dims, base | 64 of 256, 1e7 | `rope.dimension_count`, `rope.freq_base` |
| M-RoPE sections | [11, 11, 10, 0] (all equal for text, so plain RoPE) | `rope.dimension_sections` |
| indexer heads, head dim, budget, block | 4, 128, 2048 positions, 4 positions | `attention.indexer.*`, `attention.compress_ratios` (4 on attention layers) |
| linear attention: key heads, value heads, head dim, conv kernel | 16, 48, 128, 4 | `ssm.group_count`, `ssm.time_step_rank`, `ssm.state_size`, `ssm.conv_kernel` |
| experts, used, expert width, shared expert width | 512, 10, 640, 640 | `expert_count`, `expert_used_count`, `expert_feed_forward_length`, `expert_shared_feed_forward_length` |
| n-gram layer | 1 (counting from 0) | `ple.layers` |
| n-gram sizes, heads per size, head width | 2 and 3, 8, 160 | `ple.ngram_size` 3, `ple.heads_per_ngram`, `embedding_length_per_layer_input` |
| hash multipliers | 23703573157769, 20109073645365, 8052911324071 | `ple.layer_multipliers` |
| per-head table sizes P_h | 20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171 | `ple.head_vocab_sizes` (the 16 primes above 2e7) |
| per-head row offsets O_h | 0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275 | `ple.head_offsets` (running sums of P) |
| n-gram conv kernel, dilation | 4, 3 | `ple.conv_kernel`, dilation = `ple.ngram_size` |
| n-gram reset token | 248044 (`<\|endoftext\|>`, also BOS and padding) | `ple.eos_token_id` |
| end of a reply | 248046 (`<\|im_end\|>`) | `tokenizer.ggml.eos_token_id` |
| BOS added | no | `tokenizer.ggml.add_bos_token` |

Not in the file, and so at their defaults in both implementations: attention scale
1/sqrt(256) = 1/16; no expert-weight scale; no logit cap; no embedding scale; no YaRN.

## 4. One token at position p, start to end

The token is t = t_p; positions count from 0 at the start of the sequence.

**4.1 Embedding.** e = row t of `token_embd.weight` (Q8_0 [2560, 248320]; a row is
80 blocks, 2,720 bytes). x_s = e for s = 0..3: the four streams start equal.

**4.2 Layers l = 0..47,** each in this order:

1. Only at l = 1: the n-gram update of x (section 8).
2. Mixer before the token mixer, with `blk.l.hc_attn_norm.weight` (F32 [10240]),
   `blk.l.hc_attn_down_inject.weight` (Q8_0 [10240, 324]), `blk.l.hc_attn_up.weight`
   (Q8_0 [320, 10240]) (section 5): gives the block input h ∈ R^2560 and four write-back
   weights w₀..w₃.
3. Token mixer y = Mix_l(h) ∈ R^2560: the linear attention (section 6) on 36 layers, the
   sparse attention (section 7) on layers 3, 7, …, 47.
4. x_s ← x_s + w_s·y for each stream.
5. Mixer before the MoE, with `hc_ffn_norm` (F32), `hc_ffn_down_inject` (**IQ4_NL**
   [10240, 324]), `hc_ffn_up` (**IQ4_NL** [320, 10240]): gives h′ and w′₀..w′₃.
6. y′ = MoE_l(h′) (section 9).
7. x_s ← x_s + w′_s·y′.

There is no other norm and no other residual: the mixers replace the layer norms.

**4.3 Output.** The same mixer once more with `output_hc_norm.weight` (F32 [10240]),
`output_hc_down.weight` (IQ4_NL [10240, **320**]: no inject rows) and
`output_hc_up.weight` (IQ4_NL [320, 10240]) gives h_out ∈ R^2560; it is the final norm
(there is no `output_norm`). logits = `output.weight` · h_out (Q8_0 [2560, 248320]).

## 5. The mixer (hyper-connections, "gated residual")

Inputs x (4 streams), weights γ [10240], W_di [10240 → 324] (or W_d [10240 → 320] at the
output), W_u [320 → 10240].

```
n_s  = RMS(x_s) ⊙ γ_s                   s = 0..3; n = (n_0, n_1, n_2, n_3) ∈ R^10240
c    = (W_di · n) / 4                    c ∈ R^324: lo = c[0:320], inj = c[320:324]
g    = W_u · silu(lo)                    g ∈ R^10240, g_s = g[2560 s : 2560 (s+1)]
h    = (1/4) Σ_s  n_s ⊙ σ(g_s)           the block input, R^2560
w_s  = 2 σ(inj_s)                        the write-back weight of stream s
```

After the block: x_s ← x_s + w_s · block(h). Note that the streams are written back
un-normalized (x, not n), that every stream receives the same block output, and that
nothing mixes the streams other than h. (transformers: `Qwen4ExpTextGatedResidual`;
llama.cpp: `build_hc_mix`, `build_hc_combine`, the fused `ggml_dsv4_hc_pre_gated` and
`ggml_dsv4_hc_post` with an identity comb, which compute the same.)

## 6. The linear-attention layer (Gated DeltaNet)

Constants: 16 key heads and 48 value heads of 128; conv kernel 4.

Tensors (layer l): `attn_qkv_gate.weight` Q8_0 [2560, 16384], `ssm_beta_alpha.weight`
Q8_0 [2560, 96], `ssm_conv1d.weight` F32 [4, 10240], `ssm_a` F32 [48],
`ssm_dt.bias` F32 [48], `ssm_norm.weight` F32 [128], `ssm_out.weight` Q8_0 [6144, 2560].

```
P   = W_qkvz · h        P[0:2048] = q (16 heads × 128), P[2048:4096] = k,
                        P[4096:10240] = v (48 heads × 128), P[10240:16384] = z (48 × 128)
B   = W_ba · h          b = B[0:48], a = B[48:96]

conv over time, per channel c of the 10,240 channels of P[0:10240]:
u_p[c] = Σ_{j=0..3} W_conv[c][j] · P_{p-3+j}[c]     (P before position 0 is 0; tap 3 is the token itself)
u      = silu(u)

q_i = u[128 i : 128 i + 128],  k_i = u[2048 + 128 i : ...],  i = 0..15
v_j = u[4096 + 128 j : ...],   j = 0..47
q̂_i = q_i / sqrt(|q_i|² + 1e-6),   k̂_i = k_i / sqrt(|k_i|² + 1e-6)
β_j = σ(b_j)
g_j = A_j · softplus(a_j + dt_j)    A = ssm_a, which stores −exp(A_log): g_j < 0
```

Value head j reads key head i = j mod 16. (The checkpoint groups the value heads by key
head, so its value head 3i+r reads key head i; the converter permuted the value heads,
z, a, b, A, dt, the conv's value channels and the columns of `ssm_out` into "tiled"
order, so that GGUF value head j is checkpoint head 3·(j mod 16) + j div 16. In the file,
everything is consistent with j mod 16.)

State: one matrix S_j (128 × 128: rows over key dims, columns over value dims) per value
head, zero at the start of the sequence. For each token:

```
S_j ← exp(g_j) · S_j
δ   = β_j (v_j − S_jᵀ k̂_i)          δ ∈ R^128
S_j ← S_j + k̂_i δᵀ
o_j = S_jᵀ q̂_i / sqrt(128)
ô_j = RMS(o_j) ⊙ γ_n ⊙ σ(z_j)       γ_n = ssm_norm (shared by the heads), z_j = z[128 j : ...]
y   = W_out · (ô_0, …, ô_47)        ssm_out [6144 → 2560]
```

The output gate is a sigmoid (`output_gate_type: "sigmoid"`), where Qwen3-Next and
Qwen3.5 use silu: llama.cpp's comment calls this the one numerical difference from
Qwen3.5's layer.

## 7. The sparse-attention layer and its indexer

Tensors (layer l ∈ {3, 7, …, 47}): `attn_q.weight` Q8_0 [2560, 12288], `attn_q_norm`
F32 [256], `attn_k.weight` Q8_0 [2560, 512], `attn_k_norm` F32 [256], `attn_v.weight`
Q8_0 [2560, 512], `attn_output.weight` Q8_0 [6144, 2560], `indexer.q_proj.weight` BF16
[2560, 512], `indexer.q_norm` F32 [128], `indexer.k_proj.weight` BF16 [2560, 128],
`indexer.k_norm` F32 [128].

RoPE(v, p) on a head: for i = 0..31, θᵢ = p · 10⁷^(−i/32) and
(v_i, v_{i+32}) ← (v_i cos θᵢ − v_{i+32} sin θᵢ, v_i sin θᵢ + v_{i+32} cos θᵢ); the
other dims are left alone. (This is llama.cpp's interleaved M-RoPE with the positions
[p, p, p, 0] it gives a text token; with equal positions every section turns at the
same angle, so it is plain NeoX-style RoPE on the first 64 dims. Images differ.)
The model's own code computes θ in f32: the 32 frequencies as 1 / 10⁷^(2i/64) in f32,
then position times frequency in f32. The engine and (since 2026-11-25) the lab do the
same. In f64 the angles are 4e-5 rad off these at position 1,845 and 6e-4 at 32,767; that
moves an attention layer's output by 1e-7 at 2,150 positions, and matters where the
indexer turns scores into a choice of blocks deep in a long context.

**Attention.**

```
Q    = W_q · h        head m = 0..23: q_m = Q[512 m : 512 m + 256], gate_m = Q[512 m + 256 : 512 (m+1)]
k_r  = (W_k · h)[256 r : 256 (r+1)],  v_r = (W_v · h)[256 r : ...]      r = 0, 1
q_m  = RoPE(RMS(q_m) ⊙ γ_q, p),   k_r = RoPE(RMS(k_r) ⊙ γ_k, p)       cache k_r, v_r at p
for each head m, with kv head r = m div 12, over the positions s ∈ Sel(p):
a_m(s) = softmax_s( q_m · k_r(s) / 16 ),   o_m = Σ_s a_m(s) v_r(s)
o_m  ← o_m ⊙ σ(gate_m)
y    = W_o · (o_0, …, o_23)
```

No sinks, no bias, no window. Sel(p) comes from the indexer.

**Indexer** ("QSA" in llama.cpp; `Qwen4ExpTextQSAIndexer` in transformers). The positions
0..p are cut into blocks of 4 in order: block b holds 4b .. 4b+3. Block b is complete for
the token at p when 4b+3 ≤ p (this includes the token's own block when p = 4b+3).

```
iq_e  = RoPE(RMS(iq_e) ⊙ γ_iq, p)    iq = W_iq · h, 4 heads e of 128 (rotary on dims 0..63)
kr(p) = W_ik · h                     the raw key, R^128: cached as it is, no norm, no rotation
K_b   = RoPE(RMS(mean_{s=4b..4b+3} kr(s)) ⊙ γ_ik, 4b)
                                     one pooled key per complete block, rotated to its first position
score_b = Σ_{e=0..3} max(0, iq_e · K_b) / sqrt(128)
Sel(p)  = the 4 positions of each of the min(512, n_blocks) best-scoring complete blocks,
          plus the tail: the (p+1) mod 4 positions 4⌊(p+1)/4⌋ .. p
```

n_blocks = ⌊(p+1)/4⌋. While n_blocks ≤ 512, that is for p ≤ 2050, every complete block is
picked and Sel(p) = {0, …, p}: the attention is dense causal, and the indexer changes
nothing. From p = 2051 on, the attention reads at most 2048 + 3 positions per query, and
which ones depends on the scores. The token's own position is read only if it is in the
tail or its block wins. Ties: unspecified in both implementations.

The indexer reads h, the same block input as the attention, so it can run first.

## 8. The n-gram lookup (layer 1 only)

transformers calls it PLE (`Qwen4ExpTextPLELayer`); it adds hashed n-gram embeddings to
every stream of x, before layer 1's first mixer.

**Context.** c₀ = t_p, c₁ = t_{p−1}, c₂ = t_{p−2}, with these replacements: a position
before 0 reads as 248044; if c₁ is 248044, c₂ becomes 248044 (a 248044 cuts everything
before it). A 248044 at p itself cuts nothing. (llama.cpp:
`llm_graph_input_qwen4exp_ple::set_input`; transformers: `_shift_right_ignore_eos`. Same
result.)

**Hash,** in unsigned 64-bit integers (the products are below 2^63, so nothing wraps):

```
H2 = (c₀ · m₀) XOR (c₁ · m₁)
H3 = H2 XOR (c₂ · m₂)
row_h = (H2 mod P_h) + O_h      h = 0..7
row_h = (H3 mod P_h) + O_h      h = 8..15
E = (T[row_0], T[row_1], …, T[row_15]) ∈ R^2560
```

T is `per_layer_token_embd.weight`, Q4_0 [160, 320001536]: a row is 160 weights, 5 blocks,
90 bytes. The last 90 rows are padding (the table is rounded up to a multiple of 128) and
are never read.

**Update,** with `ple_key.weight` IQ4_NL [2560, 10240], `ple_value.weight` IQ4_NL
[2560, 2560], `ple_norm_key`, `ple_norm_query`, `ple_norm_conv` (F32 [10240], per
stream), `ple_conv1d.weight` F16 [4, 10240]:

```
key   = W_k · E  (R^10240, key_s its stream s),   val = W_v · E  (R^2560)
kn_s  = RMS(key_s) ⊙ γk_s,   qn_s = RMS(x_s) ⊙ γq_s
z_s   = (kn_s · qn_s) / sqrt(2560)
g_s   = σ( sign(z_s) · sqrt(max(|z_s|, 1e-6)) )
gv_s  = g_s · val                          the same value in every stream, gated per stream
c_s   = RMS(gv_s) ⊙ γc_s                   c ∈ R^10240, kept for the conv
u_p[ch] = Σ_{j=0..3} W_c[ch][j] · c_{p − 3(3−j)}[ch]     dilation 3; c before position 0 is 0
x_s   ← x_s + gv_s + silu(u_p)_s
```

## 9. The MoE (every layer)

Tensors: `ffn_gate_inp.weight` F32 [2560, 512] (router), `ffn_gate_exps`, `ffn_up_exps`
IQ4_NL [2560, 640, 512], `ffn_down_exps` IQ4_NL [640, 2560, 512], `ffn_gate_shexp`,
`ffn_up_shexp` Q8_0 [2560, 640], `ffn_down_shexp` Q8_0 [640, 2560],
`ffn_gate_inp_shexp` F32 [2560].

```
r     = W_router · h′                 512 logits
π     = softmax(r)                    over all 512
E     = the 10 experts with the largest π
ω_e   = π_e / Σ_{e'∈E} π_e'           (the same as a softmax over the 10 chosen logits)
f_e   = D_e · ( silu(G_e · h′) ⊙ (U_e · h′) )     G_e, U_e: 640 × 2560; D_e: 2560 × 640
f_sh  = D_sh · ( silu(G_sh · h′) ⊙ (U_sh · h′) )
y′    = Σ_{e∈E} ω_e f_e  +  σ(w_sh · h′) · f_sh
```

An expert is three matrices of 1,638,400 weights, 921,600 bytes each in IQ4_NL: expert e
of a layer is bytes e·921,600 to (e+1)·921,600 − 1 of each of the three stacked tensors,
2,764,800 bytes in all. No clamp, no bias, no expert groups.

## 10. Where the code left me unsure, and where the two implementations differ

- **What the runs did not reach** (section 14): positions past 2,050, where the indexer
  starts to drop blocks (tested only with a smaller budget); a 248044 inside a sequence,
  which resets the n-grams (llama.cpp's tool reads special tokens as text, so the rule is
  checked only against the two codes, by hand); a chat-formatted prompt.
- **Precision of the indexer's keys.** llama.cpp caches the raw and pooled indexer keys in
  the K cache's type (f16 by default) and pools the f16 keys; transformers keeps them in
  the model's dtype (bf16) and pools in f32. Both pool before the norm and the rotation.
  This can change which blocks win past position 2050, and nothing else.
- **Top-k ties** in the router and the indexer are broken by each library's sort; neither
  says how.
- **Which precision is "the model".** The checkpoint is bf16; the file is quantized; the
  lab's reference computes in f32 on the file's weights, as it did for gpt-oss, the engine's first model (no longer run; [results/archive/](../results/archive/README.md)). llama.cpp keeps
  K and V in f16 and quantizes activations for its quantized matrix products.
- **Long-context edits.** llama.cpp regroups the indexer's blocks by order after a cache
  edit; transformers recomputes them from the visible positions. Only matters for a cache
  that removes positions (the engine should not).
- **Images.** The M-RoPE sections, the 2D positions of image tokens, and the n-gram
  stand-in token for image positions (248056) are not covered here: `docs/qwen4-vision.md`
  section 6.

## 11. State

| kept for | what | per layer | layers | f32 bytes |
|---|---|---|---|---|
| fixed size: linear attention | conv window: P[0:10240] of the last 3 tokens | 30,720 values | 36 | 4,423,680 |
| fixed size: linear attention | S: 48 matrices 128 × 128 | 786,432 values | 36 | 113,246,208 |
| fixed size: n-gram layer | the last 2 tokens; c of the last 9 positions | 92,160 values | 1 | 368,640 |
| per position: attention | k and v, 2 heads × 256 each | 1,024 values | 12 | 49,152 per position (f16: 24,576) |
| per position: indexer | raw key 128 per position, pooled key 128 per 4 positions | 160 values | 12 | 7,680 per position (f16: 3,840) |

At 32,768 positions: fixed 118.0 MB; keys and values 805 MB in f16 (1.61 GB in f32); the
indexer's keys 126 MB in f16 (llama.cpp gives every position a pooled slot: 201 MB). In
the terms of the decision of 2026-11-25 (f32), 49 KB a position for keys and values,
where gpt-oss-120b (no longer run; [results/archive/](../results/archive/README.md)) kept 147 KB.

## 12. What a token costs here

Exact inference, one token, bytes of weights read (from the tensor table):

| part | bytes | where it must be |
|---|---|---|
| linear attention (`attn_qkv_gate`, `ssm_out`, `ssm_*`), 36 layers × 61,702,016 | 2,221,272,576 | VRAM |
| attention and indexer, 12 layers × 56,200,192 | 674,402,304 | VRAM |
| mixers, 97 of them (`hc_*`, `output_hc_*`) | 522,035,200 | VRAM |
| routers (F32), 48 × 5,242,880 | 251,658,240 | VRAM |
| shared experts and their gates | 251,166,720 | VRAM |
| n-gram projections, norms and conv, layer 1 | 18,636,800 | VRAM |
| output matrix | 675,430,400 | VRAM |
| **fixed, all of it read by every token** | **4,614,602,240** | |
| routed experts: 48 layers × 10 × 2,764,800 | 1,327,104,000 | VRAM, RAM or SSD |
| token embedding: one row | 2,720 | RAM |
| n-gram table: 16 rows of 90 bytes | 1,440 | SSD or RAM (28.8 GB in all) |
| **total** | **5,941,710,400** | |

(Summed from `results/cache/qwen4exp-tensors.txt` by type sizes; the scratch script is
in the report.)

- **The fixed part is 77.7% of a token's bytes.** The decision of 2026-11-25 counted the
  experts (1.3 GB) but not this. The engine's Q8_0 kernel reads 540 GB/s from VRAM
  (`results/archive/engine.md`, `engine kernels`), so the fixed weights alone take 8.5 ms a token
  on this card: no token can be faster. From RAM, at the 46 to 58 GB/s the engine's CPU
  experts reached then (61 to 63 GB/s since: [docs/benchmarks.md](benchmarks.md)), it would be 80 to 100 ms, so all of it belongs in VRAM. 4.61 GB of fixed
  weights plus about 1 GB of state and buffers at 32K positions leaves about 10 GB of
  VRAM for experts: about 3,600 of the 24,576 (15%). A computed estimate, not a
  measurement. (Measured since: 2,307 to 2,775 at the loads of 2026-12-04, with the drafting head;
  [results/archive/writing-history.md](../results/archive/writing-history.md#what-holds-today-1), "What holds today".)
- **The experts are small:** 2.76 MB each, 480 a token. One read from the SSD is 2.76 MB;
  gpt-oss-120b's was 13.25 MB.
- **On the CPU:** the n-gram hash (integer arithmetic on three token ids), the table rows
  (16 random reads of 90 bytes a token: from the SSD, or a RAM cache of the rows that
  repeat; the table cannot fit in RAM), the embedding row, and routed experts held in
  RAM, as the engine did for gpt-oss and now does for this model (an expert is three matrix-vector products over
  2.76 MB).
- **Per position read by the attention:** 24 KB of keys and values (f16) per position for
  the 12 layers while p ≤ 2050, then at most 2,051 positions (50 MB) plus the pooled keys
  (3 KB per 4 positions over 12 layers). The recurrent layers read and write their 113 MB
  of state every token, which is as much traffic as 113 MB of weights.
- **What a prompt of many positions shares:** all 4.61 GB of fixed weights, read once per
  batch; per layer, the union of the experts its tokens picked (a batch of 1,024 tokens
  makes 10,240 picks among a layer's 512 experts, so it reads nearly every expert of every
  layer: most of the 68 GB; measured on three prompts of 46 to 55 tokens, a layer's 460 to
  550 picks fell on 119 to 146 distinct experts, each used 3.5 to 3.8 times); the n-gram rows
  and embeddings are per token and independent. The recurrence is sequential, but its
  inputs (projections, convolutions) are computed for all positions at once, and the
  delta rule has an exact chunked form (transformers' `torch_chunk_gated_delta_rule`,
  chunks of 64). The attention is dense causal below 2,051 positions.

## 13. For the engine: what to watch

- The value heads of the linear attention are in tiled order: value head j uses key head
  j mod 16, not j div 3.
- Two kinds of mixer weights per layer: `hc_attn_*` are Q8_0, `hc_ffn_*` IQ4_NL, and the
  output mixer is IQ4_NL with 320 rows, not 324.
- The 1/4 before silu and before the write-back sigmoid, the 2 in 2σ, and the 1/4 mean
  over the streams are all easy to drop.
- `attn_q` interleaves query and gate per head (512 rows per head), it is not [all
  queries | all gates].
- RoPE turns only the first 64 of 256 dims (and of the indexer's 128), in NeoX pairs
  (i, i+32), base 10⁷.
- The router's softmax is over all 512 before the top 10, then renormalized; the shared
  expert is always added, behind its own sigmoid.
- The n-gram layer needs the two previous tokens and nine previous c vectors across
  batches; its reset token is 248044, not the reply's end 248046.
- `ssm_a` already holds −exp(A_log). `ssm_norm` is used as stored; every other norm weight
  in the file already includes its +1.
- Beyond 2,050 positions the attention's own block can lose the top-k: do not add the
  current position by hand.

## 14. How this was checked (2026-11-25)

`lab/qwen4.py` implements sections 4 to 9 on the CPU in f32 from the file's decoded weights.
llama.cpp b12675's `llama-results` gives f32 logits at every position of a prompt, on the
same file, once on the CPU alone (8-bit activations in its quantized products, K and V in
f32) and once with the GPU (Vulkan, f16 K and V, experts on the CPU). `lab/qwen4-check.sh
PROMPT OUT` runs all of it as rig jobs; the numbers below are from its output in
`results/cache/qwen-ref/` (prompts `prompt-*.txt` there; llama.cpp takes 19 to 39 s a
prompt, our pass 36 to 56 s).

| prompt (tokens) | ours vs llama.cpp CPU | ours vs llama.cpp GPU | llama.cpp CPU vs GPU |
|---|---|---|---|
| prose (46) | 46/46 same top token; KL mean 8.4e-4, max 1.6e-2 | 46/46; 7.1e-4, 1.1e-2 | 46/46; 5.4e-4, 8.9e-3 |
| code (55) | 55/55; 4.0e-4, 4.6e-3 | 55/55; 4.8e-4, 3.1e-3 | 55/55; 3.7e-4, 3.8e-3 |
| question and answer (49) | 47/49; 2.8e-2, 0.26 | 47/49; 2.7e-2, 0.25 | 47/49; 2.7e-2, 0.26 |
| the same, indexer budget 8 positions (sparse from position 11) | 46/49; 8.1e-2, 2.2 | 45/49; 7.4e-2, 1.9 | 47/49; 2.8e-2, 0.29 |

(KL per position, natural log, KL(llama.cpp ‖ ours) over the whole vocabulary.)

**What tolerance, and why.** Our reference is as far from llama.cpp as llama.cpp's two
backends are from each other, on every dense prompt. That distance is not small: llama.cpp
rounds the input of every quantized product to 8 bits per block of 32 on the CPU, and this
model amplifies such differences. Run with that rounding (`--like-llama-cpu`), our own
residual moves 1.4% after layer 0 and 10 to 20% by layer 47, and a tenth of the expert
picks of the middle layers change. On the dense prompts the top token flipped at three
positions only (14, 18 and 48 of the question-and-answer prompt), and at each of them one
of the implementations had its first two tokens within 0.3 nats (0.013, 0.29, 0.007). The question-and-answer prompt flips
2 positions out of 49 in every pair, llama.cpp against itself included: "the same top
token at every position" is not reachable between correct implementations of this model.
Between two f32 implementations that differ only in the order of their sums, the gap is
tiny: the prompt in two segments against one, every state carried (`--split 20`), 8.8e-7
of the residual at every layer, every pick the same, KL 5e-12; and the engine, written
from this document alone, against `lab/qwen4.py`: every one of 2,208 picks the same, KL
1.3e-9 on average, top token 46/46 (`model-check-qwen.bin`; `results/README.md`, the gates).

**A bug looks different.** The reference with one deliberate mistake, against llama.cpp's
CPU run on the prose prompt: value head j reading key head j div 3 (the checkpoint's own
order) gives the same top token at 10 of 46 positions, KL 5.7 on average; Qwen3.5's silu
output gate in place of the sigmoid, 0 of 46, KL 12.6.

**The sparse attention** (last row) was made active on a short prompt by giving both
implementations a budget of 8 positions (llama.cpp: `--override-kv
qwen4exp.attention.indexer.top_k=int:8`, which took effect from position 11, where the
third block completes). Our exact pass is further from llama.cpp than its backends are from
each other, almost all of it at one position (46, KL 2.0, where llama.cpp predicts "Answer"
and we "Question"). With llama.cpp's rounding, our pass comes within the backends' own gap
(47/49, KL 3.5e-2, max 0.26). The cause is the block choice: at position 46 our two passes
pick different blocks in 4 of 12 layers, where the second and third blocks scored within
0.1% to 4% of each other. On a repetitive prompt every block scores alike, and with 2 of
11 blocks allowed the choice decides the answer. Expect the same at the real budget past
2,050 positions: the indexer's choice is a decision on near-equal scores, and two correct
implementations will not always make it the same way. No exact ties were seen (every
block scored above 0).

**Not checked:** contexts past 2,050 positions with the real budget; a 248044 inside a
sequence (llama.cpp's tool reads special tokens as plain text); chat-formatted prompts;
images.
