# NemoChonk-Nano-95B-A7B on the engine

NemoChonk-Nano-95B-A7B is a mixture-of-experts model by Mistral AI and NVIDIA, published as a preview: 95.2 billion
weights, of which a token uses some 6.8 billion (the embedding counted whole). It is another architecture (`nemochonk`) than the Qwen models of this engine
(`qwen4exp`) and has a path of its own through it: `engine/src/nemo.rs` with `nemo/`, and `engine/src/nemo_kernels.rs`
with `nemo_kernels/`. This page writes the model down as the engine computes it, says what "exact" means for it, where
its weights lie, how it is checked, and what is not there. It has one mode, exact.

Sections:

- [1. The model and its licence](#1-the-model-and-its-licence)
- [2. The files](#2-the-files)
- [3. A token from start to end](#3-a-token-from-start-to-end)
- [4. The three streams](#4-the-three-streams)
- [5. The Gated DeltaProduct](#5-the-gated-deltaproduct)
- [6. The attention and its indexer](#6-the-attention-and-its-indexer)
- [7. The experts](#7-the-experts)
- [8. What exact means here](#8-what-exact-means-here)
- [9. Where everything lies](#9-where-everything-lies)
- [10. How a run is carried out](#10-how-a-run-is-carried-out)
- [11. The chat format and the tokenizer](#11-the-chat-format-and-the-tokenizer)
- [12. How it is checked](#12-how-it-is-checked)
- [13. Pictures](#13-pictures)
- [14. What it does not do](#14-what-it-does-not-do)
- [15. Not checked](#15-not-checked)

Commands on this page run from the repository's root. `E` is `engine/target/release/keyhole-engine.exe`, `F`
`engine/fixtures`, `C` `results/cache` (not in git), and `MN` the model's first part,
`models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf`.

## 1. The model and its licence

The makers' model is `mistralai/NemoChonk-Nano-95B-A7B-Preview`. **Its licence is not Apache's or the plain MIT.** The
file's header names it `mistral-5-ecosystem-open-weight-license`; it is an MIT licence with a condition by revenue: a
company with more than a billion dollars of revenue, or one that sells the model as a service, needs an agreement with the
makers. Read it before you use the model:
`https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md`.

| | |
|---|---|
| blocks | 40, of width 3,072 |
| their mixers | a Gated DeltaProduct in 32, attention in blocks 3, 7, 12, 17, 22, 27, 32 and 36 |
| their feed-forward parts | experts in 28 blocks, a dense part in blocks 0, 1, 38 and 39, none in blocks 2, 6, 11, 16, 21, 26, 31 and 35 |
| experts | 512 in each of the 28 blocks, 14,336 in all; a token picks ten in each, 280 in all, beside a shared one |
| residual streams | 3 |
| vocabulary | 262,144 |
| context, by the header | 1,048,576 positions; the engine takes 262,144 at most |

The numbers are the header's (`$E inspect $MN` prints a part of them). In the engine's code a **block** is one of the 40, a
**stage** one of the 28 with experts, numbered 0 to 27, a **run** what goes through the model at once, 1 to 16,384
positions, and a **pick** one of a position's ten experts in a stage.

## 2. The files

Six files of the model run. The engine computes the weights that a file holds, exactly (section 8), so each file has a text of its own.

**UD-Q4_K_XL**, unsloth's, has the experts as the makers released them: `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` at revision
`230bd63684ec5070de38c6feecec8ce2767de429`, folder `UD-Q4_K_XL`, in two parts.

| Part | Bytes | SHA-256 |
|---|---:|---|
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` | 49,524,185,280 | `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d` |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf` | 3,858,659,584 | `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4` |

In the same repository, at the same revision, are two files that go with each of the six and may be left out: the makers' drafting head, one more
block of the model (section 10), with which the text is the same, and the vision file, with which the model sees pictures (section 13).

| File | Bytes | SHA-256 |
|---|---:|---|
| `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | 3,530,492,736 | `634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce` |
| `mmproj-BF16.gguf` | 3,375,479,264 | `6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b` |

What the two parts hold:

| Type | Tensors | Weights | What |
|---|---:|---:|---|
| MXFP4 | 56 | 90.19 billion | the experts, two matrices each, in the format the makers released them in ([quants.md](quants.md#mxfp4-nemochonk-nanos-experts)) |
| Q8_0 | 394 | 4.95 billion | every other large matrix, the embedding and the output matrix among them |
| F32 | 598 | 0.05 billion | the routers, norms, convolutions and small vectors |

**The five GSQ-RCO files**, ISTA-DASLab's, are smaller: 2.25 to 3.25 bits a weight for the 4.5 above. A search gave each tensor a packing of its own, for the
least loss at the file's size, and the codes were then fitted to the model. `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` at revision
`e91443894077fb5c48c426c242fe05e277bf9137`, one file each, named `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` and so on:

| File | Bytes | Bits a weight | An expert, on average (least to most) | Makers' score | SHA-256 |
|---|---:|---:|---:|---:|---|
| `IQ3_S` | 39,965,122,144 | 3.25 | 2.48 MB (1.82 to 2.70) | 99.9% | `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409` |
| `IQ3_XXS` | 37,009,231,456 | 3.00 | 2.28 MB (1.72 to 2.70) | 99.8% | `2cf406d8e2e4d1ac09012c77a5e47a0933ff91d2a80b174dffa053b067285276` |
| `IQ2_S` | 34,051,706,464 | 2.75 | 2.09 MB (1.50 to 2.56) | 98.7% | `b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d` |
| `IQ2_XS` | 31,086,095,968 | 2.50 | 1.89 MB (1.50 to 2.26) | 95.0% | `4ad38de37c7f537aa6ee4d23699a890f2b1fd05d9c91f53325353e8ebc15997a` |
| `IQ2_XXS` | 28,141,301,344 | 2.25 | 1.69 MB (1.30 to 2.02) | 95.8% | `b989bc6f1353aae89e4678e8c46031fb3d699c4a245674e8d875a4c1f46b7906` |

The bits a weight leave out the embedding. The score is the makers' own and was not measured here: the average over AIME25, GPQA-Diamond, LiveCodeBench v6, Terminal-Bench 2.1 and
DeepSWE 1.1 as a share of the full model's. The two smallest files lose it on the last two, where the model works as an agent.
What the files hold:

| Packing | What |
|---|---|
| IQ1_S to IQ3_S | the experts: each block's in packings of its own, `up` and `down` apart |
| IQ1_S to IQ4_XS, and Q4_K | the projections and the last product of the 32 DeltaProduct blocks, the shared experts and the output matrix, each tensor by itself |
| Q8_0 | the attention's queries and its last product, the latent and the dense matrices |
| BF16 | the attention's key and value, the indexer's matrices, the DeltaProduct's `alpha` and `beta`, the embedding |
| F32 | the routers, norms, convolutions and small vectors, as in the file above |

All five were downloaded and run (section 12).

The load holds the header to what the kernels compute, before it takes any memory: every setting, and every tensor by its
name, shape and type (`nemo/shape.rs`). A file that says anything else is refused in a sentence that names the setting or
the tensor. So are a mix of the streams that is not diagonal (section 4) and a decay rate that is not below 0
(section 5). An expert with an exponent byte that the kernels cannot take is refused as it is first computed or brought
into VRAM.

## 3. A token from start to end

```
s_0 = s_1 = s_2 = the token's row of the embedding
for each of the 40 blocks:
    x = READ(s)                         for the mixer
    z = READ(s)                         for the router and the experts, where the block has them: from the same s as x
    s = WRITE(s, mixer(x))
    y = READ(s)                         for the feed-forward part, where there is one: from the s just written
    s = WRITE(s, feed-forward(y, z))
logits = output * READ(s)
```

Every READ and WRITE has weights of its own. The router reads the streams before the block's own mixer has written to
them, so a block's ten experts are known before its mixer runs. The engine uses that: the CPU begins with its experts
while the GPU still computes the mixer (section 10).

In the formulas below `sigmoid(v) = 1 / (1 + e^-v)`, `silu(v) = v * sigmoid(v)` and `softplus(v) = ln(1 + e^v)`. The
statements the code computes, with the order of every sum, stand at the head of each file of `engine/src/nemo_kernels/`.

## 4. The three streams

(`nemo_kernels/streams.rs`)

```
READ     a = r_0 s_0 + r_1 s_1 + r_2 s_2            out = a / sqrt(mean(a^2) + 1e-5) * norm
WRITE    s_k = M_kk s_k + W_k u                     k = 0, 1, 2;  u what the part leaves
```

`r`, `norm`, `M` and `W` are constants of the file. The file stores `M` as a full 3 x 3 matrix. In this one all 72 are
diagonal, with 0.90011 to 0.96723 on the diagonal, and the engine computes the diagonal alone; the load looks at each and
refuses a file with another.

## 5. The Gated DeltaProduct

(`nemo_kernels/delta.rs`) A recurrence with a state of fixed size in place of keys and values: 24 heads, each with a state
`S` of 128 rows (a key's numbers, `i`) by 64 columns (a value's, `j`), and three updates `n` of it a token.

```
q, k_n, v_n   = projections of x, 16,896 numbers together, each convolved with those of the three positions before
                (four weights a number), then silu
q^, k^_n      = q and k_n divided by sqrt(sum of squares + 1e-6)                          v_n stays as it is
b_n           = sigmoid(beta_n x)                                                         one a head and update
S             = S * e^(softplus(alpha x + dt) * a)                                        a decay a head, a < 0, once a token
for n = 0, 1, 2:
    d_n = b_n (v_n - S^T k^_n)          S as the update before has left it
    S   = S + k^_n d_n^T
o   = S^T q^ / sqrt(128)
out = P * (norm over the head's 64 of (o * silu(gate x)) * weight)                        the gate first, then an RMS norm, 1e-5
```

**The three updates are one pass over the state.** The engine takes the products of the decayed state `G` with all four
vectors at once and corrects them by the products of the keys with each other:

```
a_n = G^T k^_n        c_mn = k^_m . k^_n        e_n = q^ . k^_n
d_0 = b_0 (v_0 - a_0)
d_1 = b_1 (v_1 - a_1 - c_10 d_0)
d_2 = b_2 (v_2 - a_2 - c_20 d_0 - c_21 d_1)
S   = G + k^_0 d_0^T + k^_1 d_1^T + k^_2 d_2^T
o   = (G^T q^ + e_0 d_0 + e_1 d_1 + e_2 d_2) / sqrt(128)
```

It is the same algebra with other roundings: on the real model's numbers, 46 tokens, within 2.1e-7 of the updates in
turn. The state and the last three positions' projections are 0 before a text's first token.

**A run of more than four positions** (`nemo_kernels/delta/long.rs`) is walked with half of a head's columns a workgroup, eight
positions made ready at a time, and the norm in a kernel behind it. The bits are the same.

## 6. The attention and its indexer

(`nemo_kernels/indexer.rs`, `choice.rs`, `attention.rs`) Sixteen heads of 256 read one shared key and one shared value a
position, 256 numbers each. There is no rotation by position. A position reads at most 2,048 of the positions up to its own:
up to the text's 2,048th token all of them, itself included, from then on those that an **indexer** chooses. Its own position is
then a candidate like any other, and may be left out.

```
q_h, k, v  = projections of x                                       k_p and v_p are kept for every position p
I_p        = LayerNorm(indexer.k x_p)                               128 numbers a position, kept beside its key and value
iq_f       = indexer.q LayerNorm(x)                                 four heads f of 128
iw_f       = (indexer.proj x)_f / sqrt(512)                         a weight a head, of either sign
score(p)   = sum over f of iw_f * max(0, iq_f . I_p)
P          = the 2,048 positions of the greatest score, of equal scores the lower position
o_h        = sum over p in P of softmax(q_h . k_p / 16)_p * v_p
out        = attn_output [o_0 .. o_15]                              4,096 to 3,072 numbers
```

`LayerNorm(v) = (v - mean) / sqrt(variance + 1e-6) * weight + bias`, the variance divided by the count of numbers.

**Equal scores are common in one block.** A score is 0 where all four products are below 0, and in block 22 that is
often so at the edge of the choice: at 233 of an article's 2,048 choices and 471 of a coding session's, where the seven
other blocks together have 1 and 2 (`python -I lab/nemochonk.py counts STATE_DIR`; the two texts are those of
[section 12](#12-how-it-is-checked)). The makers' rule for them is not in the file. The engine keeps the lower position, which gives a token the same choice whatever run it is in. The other rule, the later position, was measured on the same
4,096 tokens (`python -I lab/nemocheck.py ties MODEL STATE_DIR OUT_DIR SECONDS`): over tokens 2,048 to 4,095 the mean
log-likelihood was -1.80409 with the lower position kept and -1.80428 with the later on the article, -7.5697 and -7.5718 on
the coding session, most of whose tokens were not written by a model. Neither difference is twice its standard error.

## 7. The experts

(`nemo_kernels/router.rs`, `experts.rs`, `routed.rs`; on the CPU `lanes.rs` and `nemo/hand.rs`)

```
p         = sigmoid(router z)                              512 numbers
E_0..E_9  = the ten experts of the greatest p + bias, of equal ones the lower number
w_i       = 3.16 * p_Ei / max(sum of the ten p, 2^-14)      without the bias
c         = latent_down z                                  3,072 to 768 numbers
r         = sum over i of w_i * down_Ei phi(up_Ei c)        768 to 4,096 and back
routed    = latent_up (r / sqrt(mean(r^2) + 1e-5) * norm)   768 to 3,072
shared    = down_s phi(up_s y)                             3,072 to 4,096 and back, not in the latent
out       = shared + routed

phi(v)    = (max(0, 16 tanh(v / 16)))^2
```

The routed experts work on 768 numbers, not on the model's 3,072: an expert is two matrices of 3,145,728 weights each and
takes 3,342,336 bytes in UD-Q4_K_XL, and 1.3 to 2.7 MB in the GSQ-RCO files, by its block. The dense part of blocks 0, 1, 38 and 39 is `down phi(up y)` with 12,288 hidden values. `phi` is
0 for every hidden value that is not above 0; over the 4,096 tokens of the coding session 83.6% of a picked expert's were,
over the article's 88.5% (`python -I lab/nemochonk.py counts STATE_DIR`).

## 8. What exact means here

Every weight enters as the number its bytes stand for, and every token waits for the experts it picked, those on the
drive too. That is what exact means for the engine's other models as well ([modes.md](modes.md#exact)). Here it means
more: **for one file, one prompt and one seed there is one text, to the last bit of its logits**, whatever

- the length of the runs it was cut into, 1 to 16,384 positions,
- the VRAM and the RAM it was given, and which experts lay where or moved meanwhile,
- the processor that computed an expert, the GPU or the CPU, and the CPU's path (AVX-512, AVX2 or plain code).

Three things make it so.

**One order for every sum.** A sum of 32-bit floats depends on its order, so each has one, on both processors and for
every run (`engine/src/nemo_kernels.rs`, and the attention's in `nemo_kernels/attention.rs`):

| Order | Where | How |
|---|---|---|
| U | a row of a matrix times a vector | the elements in units of 32; 32 sums, sum j over units j, j + 32, j + 64, ..., element after element by a fused multiply-add from 0; then sum i + sum (i + 16), then by 8, 4, 2 and 1 |
| V | the sums of a norm, and a softmax's total | 1,024 sums, sum p over elements p, p + 1,024, ...; then halved in the same way |
| R | sums over the 128 rows of a DeltaProduct head | eight sums of 16 rows each, then halved |
| C | a score of the attention or the indexer | one chain, element after element |
| four classes | the attention's weighted sum of values | four chains, chain m over the positions read number m, m + 4, m + 8, ... in rising order; then 0 + 2, 1 + 3, and the two |
| in turn | sums of a few terms: the three streams, the four taps, the three updates, the indexer's four heads, the ten picks | one after another, as each kernel's file writes them |

An expert's 768 outputs are not added to a partial sum where they are computed. Each pick's row comes back by itself, and one
kernel adds the ten in the order of the picks. So nothing depends on which of them the CPU had.

**Functions are fixed lists of operations.** Vulkan leaves `exp`, `tanh`, `sqrt` and division to the driver within loose
bounds. No kernel of this model uses them. `engine/src/functions.rs` has 1/y, a/y, 1/sqrt, the exponential, sigmoid, silu,
softplus and `phi` as lists of additions, multiplications, fused multiply-adds, comparisons and operations on bits, the
same in the GPU's text and in the CPU's code. Their largest errors, in units in the last place: 0.50 to 1.00 for the first
four, 2.43 sigmoid, 2.22 silu, 2.64 softplus, 3.34 `phi`. Two of them are cut to 0 where the true value is negligible, so
that no result depends on whether a processor keeps numbers below 1.2e-38: a decay below e^-41, and `phi` up to 2^-29.

**The driver is kept to the lists.** A driver may merge a product and a sum into one rounding, or regroup a chain, unless it is
told not to. So the engine turns each kernel's WGSL into SPIR-V itself and marks every operation on floats
`NoContraction`, and asks for small numbers to be kept (`DenormPreserve`) where the card can (`engine/src/precise.rs`). On
an RX 7900 GRE 4,129,344 results of all the functions are the CPU's to the bit; without the second request 52 of them came
out as 0. A test holds it:

```
cargo test --release --offline --manifest-path engine/Cargo.toml --lib -- functions::tests::the_card_computes_the_same_bits
```

A device that takes no SPIR-V from the engine gets the WGSL as it is, and the last bits are then its driver's.

**What exact does not mean** is that two correct programs give the same text for ever. Where the tenth and the
eleventh expert score within a rounding of each other, another order of sums can pick the other one
([section 12](#12-how-it-is-checked) has an example). The engine's own runs do not part so, since all have one order.

## 9. Where everything lies

The GPU's memory by context, reckoned for a card whose budget is 15.42 GB with 0.6 GB left to other programs
(`nemo/ledger.rs`, `nemo/room.rs`; the test `the_slots_of_the_real_model` prints the experts):

| Context | Beside experts and keys | Keys, values and indexer keys | Experts in VRAM, a text of up to 4,096 positions | a text of half the context | a full context |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 6.72 GB | 0.67 GB | 2,859 | 2,795 | 2,715 |
| 65,536 | 6.73 GB | 1.34 GB | 2,859 | 2,699 | 2,515 |
| 131,072 | 6.75 GB | 2.68 GB | 2,868 | 2,500 | 2,116 |
| 262,144 | 6.78 GB | 5.37 GB | 2,875 | 2,099 | 1,315 |

These are the counts while a reply is written. Some of the experts lie where the context's late keys will go, and some in the rows of a long
run, of which a reply uses four at most: they take no memory of their own, and leave as the text or a run comes to them (below, "the context").

A load takes the budget the driver gives, not this table's, and no more than the card gives: Windows' budget leaves out what other programs hold,
so the load makes as much memory as it will take before it settles how many experts there are, in pieces down to 16 MB, and gives it back.
On the reference PC, with a budget of 15.55 GB and 0.6 GB left free, a load at 65,536 positions with the drafting head had 2,766 of the model's
experts in VRAM, of which 2,390 stay in a full context, and one at 262,144 without it 2,909, of which 1,349 stay; the load says both numbers. With memory
of their own alone they had been 2,240 and 1,176. A load with less of the card free holds fewer. Where a stage would have memory for fewer than
32 of its own, the longest run is halved, to 1,024 positions at the least (`shorter` in `nemo/open.rs`).

With the drafting head loaded (`--head`) its experts are a stage more, its fixed weights take 86 MB and its keys 2,560 bytes a position:
of 2,828, 2,826, 2,836 and 2,844 experts with a short text 2,666, 2,439, 1,990 and 1,089 are left in a full context, the head's own among them. The
head computes with as many of its 512 experts in VRAM as another stage has; the others it finds in RAM or on the drive, as the model does.

**By file**, at a context of 131,072 with the drafting head and 21 GB of RAM for experts, as the app starts them on the reference PC:

| File | Fixed weights | An expert, on average | Experts in VRAM, a short text and a full context | Room in RAM for | The two together, of 14,848 |
|---|---:|---:|---:|---:|---:|
| UD-Q4_K_XL | 4.50 GB | 3.34 MB | 2,801 and 1,970 | 6,267 | 61% |
| `IQ3_XXS` | 2.64 GB | 2.30 MB | 4,865 and 3,622 | 9,018 | 94% |
| `IQ2_XXS` | 2.31 GB | 1.69 MB | 6,721 and 5,043 | 11,978 | all |
| `IQ2_XS` | 2.34 GB | 1.89 MB | 5,947 and 4,444 | 10,770 | all |
| `IQ2_S` | 2.51 GB | 2.09 MB | 5,345 and 3,972 | 9,823 | all |
| `IQ3_S` | 2.73 GB | 2.51 MB | 4,331 and 3,202 | 8,327 | 85% |

The figures below are the 53 GB file's.

- **VRAM, the fixed part.** The fixed weights take 4.50 GB. The routers are stored in F32 with the lower half of every
  number zero, and are held in half the bytes; the load looks, and holds them whole in a file where that is not so. The
  rest is 1.71 GB for the rows of a run of 16,384 positions, in which experts lie while a reply is written, 160 MB for the 48 experts that pass through in a long run, 158 MB for
  five copies of the 32 blocks' states, and the attention's and the experts' room for working. 150 MB of it are set aside for the
  driver's own and not measured.
- **VRAM, the context.** The eight attention blocks keep 20,480 bytes a position, in 32-bit floats. Their room is made at the load, and
  **experts lie in it until the text comes** (`nemo/room.rs`): the buffers of keys, of a run's rows and of experts share eight blocks of
  memory (nine with the drafting head), and before each run the experts in its way leave for RAM, one for every 163 positions the text grows by. At the end of a prompt
  the slots that are free again are filled from RAM, with the experts used most lately. A run of 1,060 positions took back 75 slots in 29 ms, one of
  4,096 takes some 160 and one of 16,384 some 500. So a longer context costs experts only as it fills: after a prompt of 1,060 tokens, with 21 GB of RAM, 300 tokens
  were written at 59.4 a second for 54.5 without this at a context of 65,536 with the drafting head, and at 56.6 for 45.0 at 262,144 without it,
  the same tokens (`engine run MODEL WARM TOKENS.bin --tokens 300 --ctx 65536 --ram-gb 21 --head HEAD`; one run each). `--still` loads
  without it, for an expert there cannot stay where the load put it. So does a card on which the blocks, of some 1.4 GB, are longer than a kernel may bind.
- **VRAM, the experts.** What is left holds experts, more of some stages than of others: the picks of the first six stages fall on many experts, those of
  most others on few, so each place goes to the stage where one more expert is worth the most (`SPREADS` in `nemo/room.rs`, two numbers a stage, fitted to
  the picks of ten recorded conversations). An expert trades places inside its own stage alone. While text is written up to four a position do, laid out
  and put away in the time that the processor waits for the card or the drive.
- **RAM.** 3,350,528 bytes an expert, in one pool for all stages: 21 GB (`--ram-gb 21`) hold 6,267 and 24 GB 7,163. With VRAM's
  that is 63% of the 14,336 at 21 GB and a context of 32,768. Beside them the engine takes 412 MB for the places a
  text can go back to and 53 MB for rows of the embedding; without Resizable BAR also 160 MB for the experts on their way to the
  card in a long run.
  On a processor with AVX-512 or AVX2 an expert's last matrix is turned there to stand by its columns, in the same bytes: four of five of
  the values it is multiplied with are exactly 0, and their columns are neither read nor computed, which changes no bit
  (`lanes/columns.rs`, and `lanes/lines.rs` for ggml's packings). That is done at the load, and later once the CPU has computed an expert as
  the file has it.
  By AVX2 alone the CPU computes an expert of the 53 GB file so in 51 us, by rows in 74, and in the packings of the smaller files in 62 to 82, of
  which IQ3_XXS takes 73 (`KEYHOLE_SIMD=avx2 kbench packed 0.4 120 all 1,2,4` on the reference PC's Ryzen 7 7800X3D: three experts a call, one
  position, out of RAM; its AVX2 does two 256-bit fused multiply-adds a cycle, as every Ryzen since the 3000 series does).
- **The drive.** All other experts, read when a token picks them: two reads of 1,671,168 bytes each, past the system's
  cache. The embedding stays there too, and its rows are read as tokens need them, the last 16,384 kept in RAM.
- **At the start** VRAM and RAM are filled by how often each expert was used in 487,424 tokens of mixed text, as unsloth
  published with its files (`F/nemo-warm-1200.bin`, made by `python -I lab/nemocheck.py warm IMATRIX.gguf OUT.bin`: expert
  numbers, no text).

Where a card has no room for the fixed part and the context's keys, the load ends with a sentence that gives the figures
and says what to change.

## 10. How a run is carried out

**A pass is data.** `nemo/plan.rs` makes a list of steps from the model's shape and the run: which kernel, on which buffers, and
where the GPU and the CPU wait for each other. Two programs carry it out: the GPU (`nemo/card.rs`), and the kernels'
**twins** on the CPU (`nemo/twin.rs`), the same statements in Rust on memory laid out as the GPU's is. The flag `--twin` runs the
model by the twins: slow, and the same bits.

**The shapes of the products.** The products of the fixed weights take most of the GPU's time, and how a kernel divides one among its threads is faster or slower by
card. The order of a sum follows from the matrix's rows alone (section 8), so every shape has the same bits, and which one runs is a table by matrix and length of run
(`nemo_kernels/products.rs`): the one measured on an RX 7900 GRE, or this card's own, which `keyhole-engine tune` or the app's **Tune this card** finds
(`nemo/tune.rs`; [setup.md](setup.md#tune-for-this-card)). In a GSQ-RCO file the six matrices that make one product, a mixer's input, are each in a packing of
their own. They go in one dispatch all the same (`joint`), a workgroup calling the function of its rows' packing: on that card 1.73, 1.92, 2.06 and 2.26 ms for the
32 DeltaProduct blocks and one to four positions, for 2.06, 2.50, 2.63 and 2.84 with a dispatch a packing (`kbench nemo joint 4 file=LIST counts=1,2,3,4`).

**A stage.** The router's kernel picks the ten experts, writes the experts' input and the picks into RAM, and sets an
event. The GPU goes on with the mixer, the shared expert and the picked experts that VRAM holds. Meanwhile the CPU
computes those that RAM holds, reads the others from the drive and computes each as it comes, and writes every pick's row
where the GPU reads it. Then the GPU adds the ten rows.

**A long run**, 128 positions of a prompt or more, has most of its experts computed on the GPU, each for all the
positions that picked it, its weights read once for sixteen of them: those that VRAM holds in their places, others in a room
for 48 beside them (`Buf::Scratch`), which the CPU fills from RAM or the drive while the mixer runs (`nemo/hand/long.rs`,
`nemo/card/long.rs`). An expert takes the same time over the link however many positions picked it, 110 microseconds of `IQ3_XXS`'s, and the CPU computes one for a single position in 42 and
for each further one in some 11 more. So the CPU computes those that few positions picked itself, wherever it has nothing to send or no room for it, and the card copies their outputs to the others'. How few
follows from what the last ones took each way, so it fits the file and the PC: a processor slower than the link computes a single expert a stage, by which it goes on to learn. The bits are the same. Pieces of 240, 605 and 1,119 tokens of `IQ3_XXS`, as tools' results are, were read
in 0.47, 0.76 and 1.09 s so, in 0.76, 1.14 and 1.59 with all of them over the link and in 0.51, 1.17 and 1.96 with all on the CPU. (With the kernels of long runs that came after, `delta/long.rs`, `attention/many.rs` and the walks of `products.rs`, the first way takes 0.43, 0.67 and 0.96 s.) With Resizable BAR that room is VRAM that the CPU writes itself; without it an expert is laid out in RAM
(`Buf::Passing`), and the GPU copies it in.

**A written pass** is one submission to the driver, in which the GPU waits for the CPU on events. **A prompt** goes in
runs of up to 16,384 positions, and a long run goes through each stage in turns of 1,024: the picks of all turns, then one set of
helpings for all of them, so that an expert travels once for the whole run. That is what a longer run is for: with 21 GB of RAM at a context of 65,536,
other jobs beside it, prompts of 6,579, 12,177 and 18,756 tokens were read at 1,023, 1,183 and 1,056 tokens a second, and in runs of 4,096 at 576, 849 and 748. A run of more than four positions is cut into a submission a stage, and a long run into some sixty or seventy a stage, because
the drive may take more than a second for a stage, and Windows resets a card whose work lasts past two.

**Drafts copied from the context.** A pass writes the token at the text's end and checks up to three more behind it: those that
followed the same last tokens where they stood earlier in the context (`lookup.rs`, `nemo/draft.rs`; `KEYHOLE_LOOKUP=0`: none).
It copies while the chance that all of them are the text stays at 0.5 or above, by the match's length and by how often such copies
were kept so far. Every row of a run has the bits of a token at a time (section 8), and only the rows behind tokens that turned out to be the
text are read, so the text is the one without drafts, whether its tokens are the likeliest or drawn; a wrong draft costs
time. Only the tokens that stand count for the experts' uses and trades. A pass of 1, 2, 3 and 4 tokens took 15.8, 21.3, 27.2 and 33.1 ms on the reference PC, all of them kept
(`$E passes $MN $F/nemo-warm-1200.bin TOKENS.bin --at 1060 --ways N --ctx 32768 --ram-gb 22`, `KEYHOLE_SPARE_GB=0.6`, 480 tokens, a load each): the
GPU's kernels take 10.5, 12.0, 13.5 and 15.4 ms of them (`kbench nemo token 100 rows=N`), but nearly every position has experts of
its own for the CPU and the drive. With `IQ3_XXS`, hardly a pick of which waits for the drive, a pass of 1, 2 and 3 took 8.5, 11.3 and 14.2 ms (the same command with
`--ctx 131072 --ram-gb 21`). After the prompts of a recorded coding session of 1,060 and 12,177 tokens a pass wrote 1.06 and 1.07 tokens, and the reply came
1 and 4% faster than with `KEYHOLE_LOOKUP=0`.

**The drafting head's drafts.** With `--head FILE` a pass that finds no copy it believes asks the makers' drafting head
([section 12](#12-how-it-is-checked) has its formulas): one block more, which takes the token to be written and what the output matrix read
behind the token before it, and gives the likeliest token behind it (`nemo/head.rs`, `nemo/draft.rs`). It goes on from its own
token for a second and a third, three at most, while the product of their shares, each among the ten likeliest, is 0.75 or more, and it takes the
second step only behind a first draft of 0.95 or more, the third behind two of 0.98 together: behind less, the next draft is seldom good enough and its step was for nothing. The rule is
the same whether the reply is drawn or not: the drafts are tried and nothing else, and the pass checks them as it checks copied ones. The head chooses among the
vocabulary's first 65,536 tokens, for the output matrix over all of them takes four times as long, and among up to 2,048 others, those that the text held last (`Seen` in `nemo/head.rs`): the first
65,536 have some 90 in a hundred of the tokens that the model writes, with the text's own it is 97. Their rows of the matrix are copied into a small one beside it as the text comes to hold them.
Each run of the model files the head's keys and values for its own positions, behind the logits and without an expert, so the head has seen the
whole text whatever wrote it. Its 512 experts are a stage more for VRAM, RAM and the drive; of those it picked in a pass one may come into VRAM. A step of it that fails,
for an expert that cannot be read, costs the pass its drafts: the log says so once, and the reply goes on.

**Experts move.** For a written token up to four experts that RAM holds, and for a pass of several up to eight, take the place of
VRAM's least used ones of their stages, by the uses of the last tokens (a half-life of 32 tokens, a lead of two uses). At a prompt's
end each stage's most used by the same count come in, with a lead of four; between its pieces nothing moves. The one that leaves goes from
VRAM to RAM, not back through the drive. No move changes a bit (section 8).

**Going back.** Keys and values lie by position and are written again. The states sum up every position before, so the
engine keeps copies of them, 32 MB each: at a prompt's end, behind each run of a longer one, and where the
server marks a place, twelve at most. A request that shares a beginning with the text held goes on from the last copy
before the two part.
The GPU holds five copies of the states: a run begins from one and leaves the others behind its positions, one behind each
where it has four at most, else one behind the last, and the turns of a long run write two of them in turn, for no turn may write
what it reads. So the text goes back to where its last run began, or to any place
inside a run that short, by reading another copy.

**Another conversation.** A text is its keys and values, 20,480 bytes a position, and those copies of the states. Nothing else of the
engine is any part of it. So the server parks it in RAM while another conversation is served (`KEYHOLE_PARK`, two of them as the
app and `chat.sh` start it), and keeps long chats on the drive (`KEYHOLE_SAVED`, the app's **Keep long chats ready**), as it does with the
Qwen models': the same bytes come back to the same places, and the text goes on, and goes back, with the bits it would have had. A
chat on the drive is taken back at another context's length too, since no row depends on it.

## 11. The chat format and the tokenizer

The chat format is Mistral's (`engine/src/mistral.rs`): marks that are tokens of their own, `[INST]`, `[THINK]`,
`[TOOL_CALLS]`, `[ARGS]` and others, with plain text between them. The engine renders a conversation as the file's own template
does; the header of `mistral.rs` lists the places where it differs on purpose. A mark spelled out in a message is text and not a mark.

The model always thinks. Its template has three efforts: low, high (the default) and max. A request's `none`, `minimal`
and `low` give low, `medium`, `high` and any word that is no effort high, `xhigh` and `max` max. The file asks for temperature 1, top_p 1 and min_p
0.005.

The pre-tokenizer is `tekken-num3` (`engine/src/tokenizer/tekken.rs`), which groups digits in threes from the right.

## 12. How it is checked

**The reference.** `lab/nemochonk.py` computes the model straight from the file, in 32-bit floats on the CPU, in Python and numpy
alone. It takes no shape or setting for granted and has nothing of the engine in it. It is slow: 43 s for 438 positions
on the reference PC. `python -I lab/nemochonk.py selfcheck` checks it without the model, in 16 s: the decoders, the rule for equal
scores, and small made-up models run whole, in batches and a token at a time.

**What the reference was held against.** llama.cpp's own CPU program (build 13708, commit 237d04487), for the
numbers alone:

- *Without rounding.* llama.cpp rounds the input of every product with a packed matrix to 8 bits, so its numbers on
  the packed file are not the model's. A copy of the real weights in F32, with the 2,078 experts that a text of 12
  tokens picks, has no such rounding: there every logit of the two programs is within 1.3e-5, of logits up to 17.8, and the
  KL at most 5.1e-12.
- *Small models.* Ten made-up models in F32 with every kind of block agree at every position within 2.3e-5 of logits up to
  10, once equal scores are broken by llama.cpp's rule. Of 59 mistakes put into the reference on purpose, one at a time,
  57 showed on them; the other two cannot move a logit by more than rounding does.
- *The packed file as it is*, on 1,024 tokens each of prose and of code: the same likeliest token at 500 and 506 of 511
  positions, KL 3.2e-3 and 2.5e-3. Rounding its own inputs so moves the reference as far: 2.9e-3 on the prose.

`python -I lab/nemochonk.py compare STATE_DIR RESULTS.gguf` is the comparison with logits that llama.cpp's `llama-results`
wrote. The small models of that comparison and its F32 copy are not in the repository.

**The engine against the reference.** 46 tokens of an article, on the reference PC's RX 7900 GRE:

```
$E verify $MN $F/nemo-warm-1200.bin $C/nemo/check-46.bin --vram-gb 4 --ram-gb 4 --still --ways 1,16,46
# routing: all 1288 picks of 10 experts are the same
# next token: KL from the reference 2.4e-12 on average, 3.9e-11 at most, the same likeliest token at 46 of 46 positions
# logits and z hash to 20b6a7219fc3935f          (three times: a token at a time, in runs of up to 16, and at once)
```

The five smaller files, each against a reference made from the file itself, in runs of 1, 4 and 46: all 1,288 picks and the likeliest token at 46 of 46 positions the same, and one hash each.

| File | KL on average | At most | Hash |
|---|---:|---:|---|
| `IQ3_S` | 7.1e-12 | 2.1e-10 | `1a84e15c98822f46` |
| `IQ3_XXS` | 3.2e-12 | 2.5e-11 | `968cf8e459cd6fd1` |
| `IQ2_S` | 4.5e-12 | 9.5e-11 | `30e0d4987781e515` |
| `IQ2_XS` | 2.8e-12 | 4.1e-11 | `7d5a0eee48c1f1a0` |
| `IQ2_XXS` | 4.3e-12 | 4.1e-11 | `e97cb96c442ea183` |

**Long runs on the real files.** The logits behind a prompt have one hash however it was cut and whichever processor computed its experts. The first 1,060 tokens of a recorded
coding session with `IQ3_XXS`: `2ed8bcfd24136690` in one run, in runs of 333 and in runs of 100, which have every expert that VRAM lacks on the CPU
(`$E run $MG-IQ3_XXS.gguf $F/nemo-warm-1200.bin TOKENS.bin --tokens 2 --hash --ctx 32768 --ram-gb 20 --batch N`; `MG` is `models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO`).

What the parts read differs from the reference's by at most 2.0e-6 of its size. With `--twin` the CPU prints the same hash.
`against` holds the numbers inside some blocks to the reference's by name (limit 2e-5), and `lockstep` runs the GPU and the twins
side by side and names the first step after which they differ.

**The gates** (`engine/fixtures/gates.json`; `node check.mjs gates` runs them, and [CONTRIBUTING.md](../CONTRIBUTING.md#the-gates)
says how their check files are made):

| Gate | Must print |
|---|---|
| the numbers in runs of 1, 8, 16 and 46 positions, 4 GB of experts in VRAM and 4 in RAM, nothing moving | all 1,288 picks the same, `20b6a7219fc3935f` each time |
| the same with 7 GB in VRAM, 6 in RAM and experts moving | the same hash |
| `IQ3_XXS` in runs of 1, 4 and 46, 4 GB of experts in VRAM and 6 in RAM, nothing moving | all 1,288 picks the same, `968cf8e459cd6fd1` each time |
| the same with 9 GB in VRAM and experts moving | the same hash |
| `IQ2_XXS` in runs of 1, 4 and 46 | all 1,288 picks the same, `e97cb96c442ea183` each time |
| the attention's choice of positions: 8 kept in place of 2,048, so that 46 tokens are enough to choose | all 1,288 picks the same, `0a210e0d63a0f8e4` in runs of 1 and of 46 |
| back to a checkpoint: 40 tokens read and 24 written, back and written again, on from every place inside a short run, and all read anew | the same bits at 24 of 24 rows, four times |
| a picture in the text (section 13) | all 2,128 picks the same, `210001050c4e6efc` in runs of 1 and of 76 |
| the picture encoder on a picture of 1700 x 200 pixels | `rows hash to 10fa6e206fce041e` |
| the tokenizer | 224 of 224 texts, as llama.cpp cuts them |
| the chat format | 46 of 46 requests, as the file's template renders them |

The first two print one hash though their experts lie elsewhere. On the Qwen models a hash holds for one set of experts in VRAM only.

**The drafting head.** `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` is one block more, an attention with 512 experts of its own on one
plain residual, that guesses the token behind the next from the next token's embedding and what the output matrix read before it.
Every command here that loads the model takes `--head FILE`; the model's hashes stay what they are. `drafting` holds the head to a
reference in 32 bits written from the same description: at places of a text four drafts one after another, the experts picked, the
vector that the output matrix reads and the likeliest of the vocabulary's first 65,536 tokens. On 46 places of the article above and 200 of
a reply with code all 984 choices of ten experts and all 984 drafts are the same, and the vectors are off by 1.6e-6 and 1.4e-6 of their size,
whether the text was read a token at a time or in longer runs. That reference is not in the repository; the unit tests hold the head of a
small made-up model to the same formulas in 64 bits (`nemo/tests/head.rs`).

**Long texts.** `trace` holds the picks of 4,096 tokens, read in one run on the GPU, to the reference's, and ends with an error
where more than 20 of the 114,688 choices of ten experts differ. The reference ran each text twice, in 32-bit and in 64-bit floats. The two texts,
an encyclopedia's article and a coding session, are not in the repository; with a text of your own as `TOKENS.bin`:

```
python -I lab/nemochonk.py run $MN TOKENS.bin STATE SECONDS --f64         # again until it says done; without --f64 in 32 bits
python -I lab/nemocheck.py trace STATE PICKS.bin
$E trace $MN $F/nemo-warm-1200.bin TOKENS.bin PICKS.bin --ram-gb 20
python -I lab/nemochonk.py same STATE_32 STATE_64                         # the reference's two passes against each other
```

| Choices that differ, of 114,688 | article | coding session |
|---|---:|---:|
| the reference in 32 bits from the reference in 64 | 0 | 127 |
| the engine from the reference in 32 bits | 0 | 127 |
| the engine from the reference in 64 bits | 0 | 10 |

So on the coding session the engine is nearer to the 64-bit pass than the 32-bit pass is. The two passes part first at a near tie: at token 702 the tenth and the
eleventh expert of block 23 lie 7.5e-7 apart in 32 bits and 3.2e-8 the other way in 64. The engine takes the expert of the 64-bit
pass there, and the first of its own ten differences is at token 3,001. How near a tie each of those ten is was not looked at.

**The same prompt again and again.** `again` reads the first tokens of a text, so many for each of `--ways`, over and over in one load, every other time in two
runs cut at another place, and writes some tokens behind each. The experts come and go in between, so each reading finds others in VRAM, sends others over the link and
computes others on the processor. The logits, the states, the keys and values and the logits behind what was written had the same bits every time: 48 readings of 300, 1,100 and 2,500
tokens of the coding session with `IQ3_XXS`, while builds ran beside them. One such row is a gate, with a text that is in the repository ([CONTRIBUTING.md](../CONTRIBUTING.md#the-gates)); `MH` is the drafting head's file:

```
$E again $MG-IQ3_XXS.gguf $F/nemo-warm-1200.bin $F/nemo-long-16k.bin --ways 90,300,1100,2500 --times 2 --vram-gb 7 --ram-gb 12 --head $MH
```

**Every kernel against its twin.** The unit tests give each kernel and its twin the same numbers and ask for the same bits
(`engine/src/nemo_kernels/`). They run small made-up models whole, on the twins and on the GPU, in runs of every kind, with experts anywhere
and moving, going back, parked, kept as files and taken back, and with a drive that fails in the middle (`nemo/tests.rs`). They need no model file; those for the GPU pass over
themselves where there is none:

```
cargo test --release --offline --manifest-path engine/Cargo.toml --lib -- nemo functions lanes precise mistral tekken
```

**Through the server.** `python -I lab/served.py $E $MN $F/nemo-warm-1200.bin --ctx 32768 --ram-gb 20` has a conversation with a tool's
call over HTTP and checks that each request reads only what is new, that the call's arguments are JSON, and that no mark of the
format reaches the client.

## 13. Pictures

The makers publish the part that sees as a file of its own, `mmproj-BF16.gguf` (3.4 GB). `serve` takes it after `--vision`, and a picture is at most 1,536 tokens unless `--picture-tokens N` says otherwise. Which encoder
a picture file is for is read in its header (`clip.projector_type`: `pixtral` here), never guessed from the model; a file whose rows are of
another width than the model's is refused at the start.

**Its size.** A picture's longer side is brought down to 1,540 pixels, then each side is rounded up to a multiple of 28. A token is 28 x 28
pixels. Where that is more tokens than the cap both sides are brought down by one factor: a 1920 x 1080 screenshot is 1456 x 812 at
1,536 tokens, 52 x 29 of them, and one of 1280 x 800 keeps its size, 46 x 29. No strip is too thin: 1 x 4000 pixels are 55 tokens. The parts of a picture that are transparent
are laid on white.

**In the prompt** a picture of 3 x 2 tokens is

```
[IMG][IMG][IMG][IMG_BREAK][IMG][IMG][IMG][IMG_END]
```

`ny (nx + 1)` places for nx by ny tokens, tokens of the prompt like any other. A picture stands where the message has it, and no blank
line on either side of it. One moves, as in the file's template: the only picture of a user's turn, where it is the last thing in the turn
and there is text before it, is written in front of that text. In a tool's result nothing moves. The model can write such a mark
itself, which means nothing there: the client is not shown it, and the next prompt has that turn from its text.

**In the model** the encoder's rows stand at the picture's places where the embeddings of their tokens would, those of the breaks
among them; `[IMG_END]` has an embedding like any token (`nemo/picture.rs`). The attention turns nothing by position, so a
picture has no positions of its own, and nothing else of the model knows of it: runs may cut a picture anywhere, a text goes back into
the middle of one, and parked and kept conversations hold it, with the same bits. A prompt with `[IMG]` at a place that no
picture's row covers is refused, since that token's own embedding is all but zero and the model would calmly say that it sees nothing.

**The encoder** (`pixtral.rs`) cuts the picture into patches of 14 x 14 pixels, runs 30 blocks in which every patch sees every
patch, and makes one row of 3,072 numbers of each 2 x 2 patches. Its kernels are fixed lists of 32-bit operations like the text model's
(section 8), each with a twin on the CPU, so a picture has one set of rows on every card. `$E vision MMPROJ.gguf PICTURE..` runs it alone and
prints a hash of each picture's rows, with `--twin` on the CPU.

**The weights stay on the drive.** For each new picture the file is read once from end to end. Kept in VRAM or RAM they
would take the place of experts, and every written token would wait longer for the drive. Several new pictures of a request share one reading as
far as their tokens fit the cap together.

**What the server keeps** (`server/pictures.rs`). A picture is encoded once for as long as the conversation sends it, by the hash of
its bytes. A conversation knows it by that hash with its size in tokens, since the same file under another cap is another picture: a
kept chat that is opened after a start with another `--picture-tokens` is read again from the first picture whose size that changes. The rows are 12,288 bytes a place, 19 MB for 1,536 tokens. At most 256 MB of them stay from one
request to the next; past that the earliest pictures' go, and are made again if a read comes to need them. A request whose new
pictures' rows would leave less than 0.3 GB of RAM free, with what the experts lend, is refused in a sentence that says so, and one whose picture cannot be
encoded, for the file cannot be read or VRAM has no room, is refused too, with the context as it was. (Where that shows only as the read begins, since a kept chat's files turn out to be gone, the
request fails and the next one is read whole.) Between two readings of the file the server looks whether the client is still there.

**Why 1,536.** Four pages of 48 random numbers each, as an app or a web page has them, written down by the model at temperature 0 through the server on 2026-12-26; how many it
got wrong, and the encoder's time for each page:

| Page, and the height of its letters | at most 1,024 tokens | 1,536 | 1,792 |
|---|---:|---:|---:|
| 1280 x 800, 13 pixels | 0, in 2.0 s | 1, in 2.9 s | 1, in 3.0 s |
| 1280 x 800, 16 pixels | 0, in 1.9 s | 0, in 2.9 s | 0, in 2.9 s |
| 1920 x 1080, 14 pixels | 8, in 1.9 s | 0, in 3.7 s | 0, in 4.6 s |
| 1920 x 1080, 18 pixels | 0, in 1.9 s | 0, in 3.7 s | 0, in 4.8 s |

**Its time** alone, on the reference PC with the engine's other work done: 0.65 s for 224 x 224 pixels (64 tokens) and 1.85 s for 1920 x 1080 at 1,024
tokens, some 0.6 s of it for the file. From the first picture on it holds 359 MB of VRAM, of the 0.6 GB that the app and the launchers leave free, so no expert leaves for it. While it
works it needs some 0.3 GB of RAM: where the PC has less than 0.6 GB free, the experts unused the longest lend theirs until the picture is encoded.

**The encoder against a reference** (written in numpy in 64 bits from the same description; not in the repository), five pictures of 100 x 70 to
2000 x 700 pixels: the rows' distance is 1.2e-6 to 7.9e-6 of their size on three of them. On the other two, 1700 x 200 and 2000 x 700, it is
3.7e-6 and 6.2e-6 over the tokens with something on them and up to 8.0e-4 over all, for the rows of blank paper hang on how the sums are rounded.
The card and the twins gave the same bits.

**A picture in the text against the lab's reference**: 448 x 112 pixels that say "Seven red boxes ship on Tuesday at 4", with the question what they say,
76 tokens. Given the engine's rows, `lab/nemochonk.py` answers with that sentence, and the engine agrees with it at every place:

```
$E vision $MNV $F/nemo-words-448x112.png $C/nemo/picture-rows.bin          # MNV: mmproj-BF16.gguf
$E verify $MN $F/nemo-warm-1200.bin $C/nemo/check-picture.bin --picture $C/nemo/picture-rows.bin --at 2 --vram-gb 4 --ram-gb 4 --still --ways 1,76
# routing: all 2128 picks of 10 experts are the same
# next token: KL from the reference 3.9e-11 on average, 1.5e-9 at most (position 27), the same likeliest token at 76 of 76 positions
# logits and z hash to 210001050c4e6efc
```

**Checked without the vision file**: the prompts, ten requests with pictures against the file's own template; the text model, by rows that are the
embeddings of other tokens, which must give the bits of those tokens in runs of every length; the server, with a small made-up
vision file (`server/tests/nemo/pictures.rs`): both APIs, a picture of a user's and of a tool's, the same picture again, another of its size in the
context, parked and kept, a file that cannot be read, twenty pictures at once, and beside the drafting head conversations with such pictures in turns.

## 14. What it does not do

- **Never waiting**: there is no such mode for this model. Every token waits for the experts it picked, and nothing stands in for one.
- **Pictures without the vision file**: a request's picture is then told to the model in a line of text. Video there is none.
- **LoRA adapters** (`KEYHOLE_LORA`): a start with one is refused.
- **Other files** than the six of section 2: one with a tensor in a packing that the model's kernels do not take there is refused at the load, with that tensor
  named. unsloth's files under 4 bits are such, for they have tensors in Q2_K, Q3_K, Q5_K and Q6_K.
- **Stale steps left out** (`--shed`), **16-bit keys** and **old keys in RAM**: none of them. `--shed` is refused.

## 15. Not checked

- Another card than the RX 7900 GRE, another driver than 32.0.32031.5009, and Linux. That the hashes are the same there is what the
  construction is for, and nobody has run them.
- A processor without AVX-512 as such. The unit tests run the AVX2 and the plain path on one that has all three.
- Texts of more than 4,096 tokens against the reference, and languages other than English.
- Answers to tasks: only the numbers were compared, not how good the model is, in any of its files.
- That the reference agrees with the makers' own program. It was held against llama.cpp's, whose source and the file's are what
  sections 3 to 7 rest on.

The speeds are in [benchmarks.md](benchmarks.md#nemochonk-nano-95b-a7b), and how to start it in
[setup.md](setup.md#nemochonk-nano-for-the-word-nemochonk-q4kxl).
