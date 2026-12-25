# The model files

The files the engine runs: what each holds, where it comes from, and the ones made on this PC. How to choose: [docs/quants.md](../docs/quants.md).

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/files-history.md).

- unsloth's files of Qwen4-35B-A3B, eleven files under or near 4 bits, and one with 4-bit experts made here; each is exact to itself, every weight computed in its file's own packing ([the low-bit ones](#the-files-with-packings-under-4-bits-2026-12-20)).
- The catalog has each file's repository, revision, size and SHA-256, and a download is checked against it ([the list](#downloaded-models)).
- `keyhole-engine make` gives llama-quantize's bytes for its three recipes, in 0.85 s, 33 s and 49 s ([made here](archive/files-history.md#the-model-files-made-on-this-pc-the-engines-make-against-llama-quantizes-files)).
- `engine inspect` says from a file's headers whether the engine runs it; `--ple` and `--mtp` name another n-gram table and drafting head ([other people's files](#what-holds-today)).
- A file with four dimensions stored for every tensor, as llama.cpp writes them since 15 December 2026, is the same file to the engine ([the check](#files-in-llamacpps-newer-form-2026-12-25)); releases to 0.1.27 refuse it.
- `KEYHOLE_LORA` merges one adapter into the weights at the load, for either model ([adapters](archive/exactness-history.md#a-lora-adapter-merged-at-the-load-keyhole_lora), [Qwen4-35B-A3B's](#a-lora-adapter-on-the-4-bit-experts-file-2026-12-04)).

## unsloth's GGUF files of Qwen4-35B-A3B on the engine: the gate, the distance from the 8-bit file, the speeds

**Status:** measured on 2026-12-05, one rig job at a time on the PC of `rig.json`. The engine runs
the three files below exactly, and the three XL files of the last section, each against the lab's
f32 reference of its own weights; the files the engine ran before keep their gates' hashes. The
speeds are single runs of each file; no control was run. The last two sections' speeds are like
for like (every file writing the same tokens) and supersede the comparison of "Speeds"; the last
section's, of a later sitting, supersede the one before it. The section "Ten low-bit packings against
ggml's own decoders" (2026-12-20) is the lab's alone: its decoders of the two- and three-bit files'
packings, checked against ggml's C code, with no engine run. The section "The files with packings under 4
bits" (2026-12-20) is the engine on eleven such files: three more of unsloth's and ISTA-DASLab's GSQ-RCO builds. The
last, "Two more distances from the 8-bit file, and the loads against the catalog" (2026-12-21), measures the
uncensored copy and Flash-Next against their own 8-bit files, and each start's load against the count of experts in
VRAM that the app's catalog reckons from.
[docs/quants.md](../docs/quants.md) says what the files hold and how the engine reads them.

Variables as in [README.md](README.md), and:

```
U=$MAIN/models/Qwen4-35B-A3B-UD-GGUF
MU4=$U/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
MU5=$U/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
MUX=$U/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
MQ4E=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf   # results/archive/writing-history.md, "The experts in 4 bits"
HEAD4Q=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf                           # the head's 4-bit copy, the same
CQ=$C/quants
```

### The files

`unsloth/Qwen4-35B-A3B-GGUF` at revision `85a51187d937d87d799be9a10fa30732ee31432c`, the hub's
SHA-256 of each file checked at the download:

| file | bytes | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf` | 27,017,822,816 | `413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e` |
| `Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf` | 15,360,344,256 | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | the UD-Q4_K_M file's second part, byte for byte | |

Each second part is the n-gram table alone (`per_layer_token_embd`, IQ4_NL in UD-Q4_K_M and
UD-IQ4_XS, Q5_1 in UD-Q5_K_M). What each first part holds, by the headers (block 40 is the drafting
layer, which the engine takes from the head's own file):

| | UD-Q4_K_M | UD-Q5_K_M | UD-IQ4_XS |
|---|---|---|---|
| experts' gate and up | IQ4_XS in layers 0 to 7, Q4_K in 8 to 31, Q5_K in 32 to 39 | Q5_K | IQ4_XS |
| experts' down | Q5_K in layers 0 to 31, Q6_K in 32 to 39 | Q6_K | Q4_K |
| an expert | 1,835,008, 1,900,544 and 2,301,952 bytes by layer | 2,301,952 | 1,703,936 |
| attn_qkv_gate | Q8_0 | Q6_K | Q5_K |
| hc_attn_up, hc_ffn_up | Q8_0 | Q8_0 | Q6_K |
| output | Q8_0 | Q8_0 | Q6_K |
| token_embd | Q5_K | Q5_K | Q5_K |
| ple_key, ple_value | BF16 | BF16 | BF16 |
| every other matrix | Q8_0, as the 8-bit file | the same | the same |

(The 8-bit file's expert is 3,342,336 bytes, the IQ4_NL-experts file's 1,769,472.)

### The XL files, and every file like for like (2026-12-05, later)

Three more of the same repository's files, each second part a hard link to a file already there
with the same hub hash:

| file | bytes | SHA-256 | its second part |
|---|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` | UD-Q4_K_M's (the n-gram table in IQ4_NL) |
| `Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf` | 27,838,636,640 | `763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a` | UD-Q5_K_M's (Q5_1) |
| `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | 30,450,999,392 | `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` | the 8-bit file's (Q8_0) |

| | UD-Q4_K_XL | UD-Q5_K_XL | UD-Q6_K_XL |
|---|---|---|---|
| experts' gate and up | Q4_K in layers 0 to 23, Q5_K in 24 to 39 | Q5_K in 0 to 31, Q6_K in 32 to 39 | Q6_K |
| experts' down | Q5_K in 0 to 15, Q6_K in 16 to 39 | Q6_K | Q6_K |
| an expert | 1,900,544, 2,039,808 and 2,301,952 bytes by layer | 2,301,952 and 2,580,480 | 2,580,480 |
| output | Q6_K | Q8_0 | Q8_0 |
| token_embd | IQ4_NL | Q6_K | Q8_0 |
| every other matrix | Q8_0 but ple_key and ple_value (BF16), as UD-Q4_K_M | the same | the same |

What was new to the engine: the embedding's rows in IQ4_NL (the load keeps the embedding's ggml
type and decodes its rows by it), and experts with Q6_K gate and up, which the kernels computed
already (the CPU's and the GPU's experts tests now hold them too).

**Room.** A slot of RAM holds the largest expert of any layer: 2,314,240 bytes for UD-Q4_K_XL,
2,592,768 for the other two (whole pages a matrix). At the 4-bit word's settings (a context of
32,768, the head's 4-bit copy, 1.2 GB left to other programs) VRAM holds 4,411 of UD-Q4_K_XL's
experts and 3,885 of the others'; 16 GB of RAM holds 6,913 and 6,171 more, so UD-Q4_K_XL's 10,240
all fit and the other two's fit but some 180. 17 GB holds 6,556 of the 2.58 MB slots (10,441 with
VRAM's), which is every expert; the 10,240 experts of UD-Q6_K_XL alone take 26.4 GB, more than the
24 GB the 8-bit words lock of the PC's 32. Measured, the code reply below at 16 GB and at 17 GB:
UD-Q5_K_XL 101.25 and 101.57 tok/s, UD-Q6_K_XL 103.65 and 103.87, the drive 0.3 and 0.2% of the
written picks either way (experts the warm-up never used, read once).

**The gate**, as above (`lab/qwen4.py run`, 95, 100 and 96 s; `verify --vram-gb 9 --still`, a step
and `--batch 46`; one expert of the layer named):

| file | picks, top token, KL | h′ within | hash | one expert |
|---|---|---|---|---|
| UD-Q4_K_XL | 1,840 of 1,840, 46 of 46, 3.2e-11 | 1.8e-6 | `381635b3faf68f69` (3,909 experts in VRAM) | layer 20 (Q4_K, Q6_K): 8.12e-7 |
| UD-Q5_K_XL | the same, 1.9e-9 | 1.8e-6 | `5cf04e8ebdc5db2d` (3,487) | layer 35 (Q6_K, Q6_K): 8.79e-7 |
| UD-Q6_K_XL | the same, 6.9e-10 | 1.8e-6 | `0327825f23a1ce3d` (3,487) | layer 5 (Q6_K, Q6_K): 4.91e-7 |

`$CQ/q4kxl`, `q5kxl`, `q6kxl` hold the check files (75,867,088 bytes each) and the experts'.
`lab/qquants.py` against the 8-bit file: each packing within its rounding as before (Q6_K 0.019 to
0.021, Q5_K 0.038 to 0.041, Q4_K 0.080 to 0.082, Q5_1 0.038, IQ4_NL 0.076 and the embedding's
0.078, BF16 0.005; the largest block 0.57 of its row's size off in the IQ4_NL embedding, 0.15 of
its own). On the same build the files the engine ran before keep their hashes: Flash-Next's
`f6619eb5c28cdb77` a step and as a batch, the 8-bit 35B's `c01cb1a95f03ab1d`, the IQ4_NL-experts
35B's `7b1ae35bde8da98a`, and the three files above `60a33d67c58763ac`, `bca5f6ec7b18dfa3`,
`ccedd55e2892fec9`; the unit tests 152 passed. With `main` at `64223f8` (the router's picks of the
fifteenth kernel pass) merged too: Flash-Next's `f6619eb5c28cdb77` as a batch, the IQ4_NL-experts
file's `7b1ae35bde8da98a`, the XL files' three hashes, and the unit tests again; the speeds below
were not measured again there.

**How far from the 8-bit file**, the same kept runs as above:

| file | code: the same most likely token, KL | prose |
|---|---|---|
| UD-Q4_K_XL | 241 of 249 (96.8%), 9.44e-3 | 244 (98.0%), 2.73e-2 |
| UD-Q5_K_XL | 243 (97.6%), 4.70e-3 | 245 (98.4%), 1.16e-2 |
| UD-Q6_K_XL | 242 (97.2%), 5.38e-3 | 247 (99.2%), 6.23e-3 |

Each XL file is nearer than the file of its name without XL (UD-Q4_K_M 1.20e-2 and 3.41e-2, UD-Q5_K_M
5.90e-3 and 2.01e-2), and UD-Q6_K_XL, whose fixed weights are the 8-bit file's, the nearest on prose.

**Like for like.** The speeds above are each file's own reply. Here every file writes the same 600
tokens: the IQ4_NL-experts file's reply after the code prompt and after the session-like prompt,
kept (`--save`), and each file following it (`--follow`) with the head and the 4-bit word's
settings, its drafts kept while they are the kept tokens. Every run keeps every token's logits for
the comparison, which costs some 10% of the speed of a run that does not, the same for every file.
After `main` at `02337af` (the write-backs and the delta rule of that day's kernels):

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 32768 --ram-gb 16 --batch 1024 --head $HEAD4Q --follow KEPT.bin
```

The code reply (2.11 to 2.16 tokens a pass for every file):

| file | experts in VRAM | written, tok/s | against the IQ4_NL file | VRAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions | the CPU's experts, us each |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,666 | 128.34 | | 88.8% | 12.9, 15.6, 19.3, 20.1 | 28.8 |
| UD-IQ4_XS | 6,138 | 127.03 | −1% | 90.8% | 12.5, 15.4, 20.4, 20.4 | 30.8 |
| UD-Q4_K_M | 4,358 | 111.85 | −13% | 81.5% | 14.6, 17.8, 22.4, 23.4 | 35.8 |
| UD-Q5_K_M | 4,436 | 107.19 | −16% | 82.6% | 15.1, 18.4, 23.5, 26.0 | 40.8 |
| UD-Q4_K_XL | 4,411 | 102.63 | −20% | 82.2% | 14.6, 19.0, 25.4, 29.3 | 31.4 |
| UD-Q5_K_XL | 3,885 | 101.25 | −21% | 79.1% | 15.9, 19.3, 25.6, 26.2 | 40.9 |
| UD-Q6_K_XL | 3,885 | 103.65 | −19% | 79.0% | 15.7, 19.3, 24.1, 27.2 | 43.0 |

The session-like reply (1.74 to 1.76 tokens a pass): the IQ4_NL file 114.28 tok/s (passes 12.4,
16.1, 17.9 ms), UD-Q4_K_M 103.04 (−10%; 13.7, 17.7, 21.0), UD-Q4_K_XL 103.56 (−9%; 13.6, 17.7,
20.2). It read the 10,000-token prompt at 802.80, 755.73 and 763.09 tok/s.

**Where the K-quant files lose.** On the GPU's clock their passes cost what the IQ4_NL file's do;
the difference is the CPU's experts, which the GPU waits for: more picks fall to the CPU (VRAM holds
fewer and larger experts, in slots of the largest), and each costs more in a pass of several
positions, where an expert is computed for two to four inputs at once. Calls of 1 to 10 experts of
each kind at random in 1.5 to 2 GB of locked RAM, an expert's cost fitted three times: one input on
UD-Q4_K_M's file (`kbench kq $MU4 2 250 1`, above), three on UD-Q4_K_XL's (`kbench kq FILE 1.5 250
3`); the IQ4_NL file through the engine's own call (`kbench experts $MQ4E 2 250 1`, and `3`):

| gate and up, down | bytes | one input, us | three inputs, us | a plain read of the bytes, us |
|---|---|---|---|---|
| IQ4_NL | 1,769,472 | 25.4 to 27.5 | 30.1 to 32.1 | |
| Q4_K, Q5_K | 1,900,544 | 28.3 to 29.1 | 33.9 to 41.8 | 29.4 |
| Q4_K, Q6_K | 2,039,808 | | 44.6 to 46.3 | 31.4 |
| Q5_K, Q6_K | 2,301,952 | 34.2 to 34.4 | 46.3 to 47.3 | 35.5 |

So with three inputs the K-quants' CPU kernel is 11 to 27% slower per byte than IQ4_NL's (Q6_K's
down the most), where with one it reads at RAM's rate. The cause given here then, that decoding a
Q6_K block takes more instructions, was a guess; the next section measures the kernel itself, and
finds that most of what the K-quant files lose is elsewhere.

### The files with packings under 4 bits (2026-12-20)

The engine runs eleven more files of Qwen4-35B-A3B: three of unsloth's (UD-Q3_K_XL, UD-Q2_K_XL, UD-IQ2_XXS) and the
eight builds of ISTA-DASLab's GSQ-RCO, of 2.75 to 4.5 bits a weight by their makers' count. Their routed experts are
in the ten packings of the section above (Q2_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S),
by layer and by matrix, beside IQ4_XS, Q4_K and Q5_K. This section is the engine's: its decoders against ggml's
bits on real rows, each file's gate, how far each is from the 8-bit file, how fast each writes and reads, and what
they take of VRAM and RAM. One PC (`rig.json`), an RX 7900 GRE with its driver 26.12.1, one rig job at a time.

```
R=$MAIN/models/Qwen4-35B-A3B-GSQ-RCO-GGUF     # a build: $R/Qwen4-35B-A3B-GSQ-RCO-NAME-00001-of-00002.gguf
U=$MAIN/models/Qwen4-35B-A3B-UD-GGUF          # unsloth's: $U/Qwen4-35B-A3B-UD-NAME-00001-of-00002.gguf
MQ8=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
```

#### The files

From `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at revision `38e9fe264223145a2c0b52e77d569da0a1161e9f` (license tag
`apache-2.0`) and `unsloth/Qwen4-35B-A3B-GGUF` at revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`; each first part's
SHA-256 was checked against the Hub's record after the download ([files.md](#downloaded-models) has every size and hash). A
GSQ-RCO build's second part is the n-gram table its repository keeps once for every build, in Q8_0
(`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, 21,760,487,616 bytes): the 8-bit file's second part byte for byte, here a hard
link to it under the build's name. Its makers recommend their table in BF16 (40.96 GB), with which they measured;
the engine does not read a BF16 n-gram table, and the Q8_0 one is the alternative their card names. unsloth's three
have UD-IQ4_XS's second part.

| file | bits a weight, its makers' | the first part, bytes | the routed experts, GB: in the file; as VRAM lays them out | experts: gate and up | experts: down | fixed weights in BF16 or a K-quant where the model's own files have Q8_0 |
|---|---|---|---|---|---|---|
| GSQ-RCO Q4_K_S | 4.50 | 20,924,383,520 | 16.94; 16.96 | IQ4_XS (32 layers), Q4_K (3), Q3_K (4), Q2_K (1) | IQ4_XS, Q4_K | 51 |
| GSQ-RCO Q3_K_XL | 4.00 | 18,772,705,568 | 14.79; 14.94 | Q3_K (29), IQ4_XS (7), Q2_K (4) | Q3_K, IQ4_XS, Q4_K | 51 |
| GSQ-RCO Q3_K (its makers' recommended) | 3.50 | 16,614,736,160 | 12.64; 12.78 | Q3_K (20), Q2_K (17), Q2_0 (2), Q5_K (1) | Q2_0, Q2_K, Q3_K | 51 |
| GSQ-RCO Q3_K_XXS | 3.00 | 14,460,526,880 | 10.55; 10.57 | Q2_K (28), Q2_0 (11), Q3_K (1) | Q2_0, Q2_K, Q3_K, Q4_K | 51 |
| GSQ-RCO IQ3_S | 3.50 | 16,613,949,728 | 13.12; 13.31 | IQ3_S (27), IQ3_XXS (7), IQ2_S (2), IQ2_XXS (2), IQ2_XS (1), IQ1_M (1) | IQ3_S, IQ3_XXS, IQ2_S | 95 |
| GSQ-RCO IQ3_XXS | 3.25 | 15,537,914,144 | 12.11; 12.25 | IQ3_S (18), IQ2_S (9), IQ2_XXS (5), IQ2_XS (4), IQ3_XXS (3), IQ1_M (1) | IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS | 101 |
| GSQ-RCO Q2_K_XL | 3.00 | 14,462,927,136 | 11.08; 11.17 | IQ2_S (11), IQ3_S (10), IQ2_XXS (9), IQ2_XS (8), IQ3_XXS (1), IQ1_S (1) | IQ1_S to IQ3_S | 101 |
| GSQ-RCO IQ2_S | 2.75 | 13,386,391,840 | 10.08; 10.14 | IQ2_XXS (15), IQ2_XS (9), IQ3_S (7), IQ1_M (3), IQ1_S (3), IQ2_S (3) | IQ2_XXS to IQ3_S | 101 |
| UD-Q3_K_XL | | 19,360,743,520 | 16.14; 16.24 | IQ3_S (24), IQ4_XS (16) | Q4_K | none |
| UD-Q2_K_XL | | 16,161,538,144 | 13.27; 13.32 | IQ3_XXS | IQ3_S (24), IQ4_XS (16) | 120 |
| UD-IQ2_XXS | | 11,876,524,128 | 9.31; 9.31 | IQ2_XXS (24), IQ2_XS (8), IQ2_S (8) | IQ2_XS (24), IQ2_S (8), IQ3_XXS (8) | 70 |

Beside their experts, every GSQ-RCO build holds attn_k, attn_v, ssm_beta_alpha, output_hc_up and the embedding in
BF16, and a drafting block (`blk.40`) in Q4_K, which the engine leaves on the drive as it does unsloth's (the head is
the stock model's own file). Its IQ builds hold attn_q, attn_output and ssm_out in IQ4_XS, Q4_K, Q5_K and Q6_K by
layer. UD-Q2_K_XL holds the shared expert's three matrices in Q5_K; UD-IQ2_XXS the attention's four projections and
ssm_out in Q6_K.

#### What the engine gained

- **The ten packings on the CPU** (`engine/src/kquants.rs`): a decode step each in the frame the K-quants have, 16
  partial sums a row by fused multiply-add, the same bits on AVX-512, on AVX2 and one weight at a time. Each weight
  is ggml's f32 value: every product in these decoders is exact in f32 (the section above).
- **On the GPU** (`engine/src/kquant_kernels.rs`): a decode step each in the kernels' text, for a written token, a
  batch and a long piece's experts by expert; the IQ packings' lookup tables (256 to 2,048 entries, generated from
  ggml's header, `engine/src/kquant_grids.rs`) are constants of the kernel's text. A matrix takes in VRAM the bytes
  it takes in the file, but for Q3_K and IQ3_S: 112 bytes a block of 256 weights for the file's 110, so that a
  block's words fall on whole vectors.
- **VRAM's slots by layer** (`engine/src/qwen4/layout.rs`) where the layers' sizes do not fill whole buffers: a
  size's layers past its last whole buffer take the next size up. GSQ-RCO Q3_K's eight sizes of expert then put
  8,186 experts in VRAM at a context of 32,768 where slots of the largest held 5,696.
- **A long piece's experts by expert in the tuned shape** (`engine/src/kquant_many.rs`), below.
- **RAM at each expert's own size**, where a start asks for it (`KEYHOLE_RAM_ROOMS=1`; `engine/src/store.rs`,
  `own_rooms`), below.
- **A BF16 embedding**, read a row at a time as the other packings' rows are.
- **The fixed weights in their files' packings** (`engine/src/qwen4/open.rs`, `ByPacking`): products in BF16 and in
  the K-quants for the attention's projections, ssm_beta_alpha, ssm_out, output_hc_up and the shared expert, so that
  every file is exact to itself ("The fixed weights in their files' packings", below). Until then the load computed
  them in Q8_0 (`engine/src/qwen4/fit.rs`), which `KEYHOLE_FIT_Q8=1` still does.
- **`engine tune`'s search** read a file's header as the store has it, and stopped on a GSQ-RCO build ("not a whole
  number of blocks": BF16 attn_k and attn_v read as Q8_0 beside attn_q). It now reads the header as the load fits
  it (`engine/src/search/model.rs`): `engine tune` on GSQ-RCO Q3_K ended with exit 0 in 25 s, 111 kernels tried, "the
  defaults are best here". A projection whose parts are in two packings is searched by part, as the load computes it
  (`engine/src/search/writes.rs`).

#### The decoders on real rows

`lab/kquants.py fixture` writes real rows of every packing a file holds, each weight ggml's own bits (the section
above). The engine's tests read such a file where `KEYHOLE_KQ_FIXTURE` names one:

```
KEYHOLE_KQ_FIXTURE=$CQ/lowbit/GSQ-RCO-Q3_K.kqfix cargo test --release --offline --manifest-path engine/Cargo.toml --lib real_blocks -- --nocapture
```

Over the eleven fixtures: 216 matrices, 7,824 rows, every weight the same bits from the engine's decoders as from
ggml's, and each row's product on the three CPU paths the same bits; the GPU's products of the same rows within 1e-5
of the CPU's, as for the older packings. A second test makes a matrix of each of the fourteen packings end with its
last page, the next page not there, and runs every CPU path over it with 1 to 9 inputs (`no_path_reads_past_its_matrix`):
none reads past its matrix's last byte, on Windows and on Linux (WSL).

#### The gate

The lab's reference of each file as stored (`lab/qwen4.py` reads BF16 as BF16 and every K-quant as itself), over the
46-token prose prompt, 71 to 159 s a file as a rig job (one in two slices); then the engine against it, a step at a
time and as a batch:

```
$PYCPU -I lab/qwen4.py run $R/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf engine/fixtures/qwen-ref-prose-tokens.json $CQ/Q3_K/state 150
$PYCPU -I lab/qwen4.py model-check $CQ/Q3_K/state $CQ/Q3_K/model-check-prose.bin
KEYHOLE_TUNED=0 $E verify $R/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf $C4/warm-wiki-300.bin $CQ/Q3_K/model-check-prose.bin --vram-gb 9 --still [--batch 46]
```

| file | against its own reference: picks of 1,840 that differ; KL; the same most likely token of 46 | against the 8-bit file's reference: KL; the same token of 46 | hash, a step and `--batch 46` | its check file in `$CQ` (75,867,088 bytes), SHA-256 |
|---|---|---|---|---|
| UD-Q3_K_XL | none; −7.0e-10; 46 | 8.7e-3; 45 | `daf2f2585054ae49` | `UD-Q3_K_XL/`, `09955197...b88916` |
| UD-Q2_K_XL | none; 2.3e-10; 46 | 1.8e-2; 45 | `a924dbce46f8426d` | `UD-Q2_K_XL/`, `d574af2b...714b56` |
| UD-IQ2_XXS | none; 5.4e-10; 46 | 2.5e-2; 46 | `acb35a8928417615` | `UD-IQ2_XXS/`, `35d973d0...d83bad` |
| GSQ-RCO Q4_K_S | none; 1.3e-9; 46 | 7.0e-3; 45 | `032586e621ce7fbd` | `Q4_K_S/`, `631fab8f...9046c6` |
| GSQ-RCO Q3_K_XL | none; 1.2e-9; 46 | 1.2e-2; 45 | `75cd273a91991297` | `Q3_K_XL/`, `2d6916d6...62a067` |
| GSQ-RCO Q3_K | none; −2.2e-9; 46 | 1.9e-2; 43 | `4adf4dfd6a50d748` | `Q3_K/`, `446e0b08...91de20` |
| GSQ-RCO Q3_K_XXS | none; 1.2e-9; 46 | 2.0e-2; 44 | `f301e0d66b569e62` | `Q3_K_XXS/`, `b9702e99...637d20` |
| GSQ-RCO IQ3_S | none; 2.5e-9; 46 | 9.2e-3; 46 | `45d7fa331a63d7af` | `IQ3_S/`, `e9c0521c...60c292` |
| GSQ-RCO IQ3_XXS | none; −1.1e-9; 46 | 9.9e-3; 45 | `e73214eb4b1653b3` | `IQ3_XXS/`, `75c0ce7a...010706` |
| GSQ-RCO Q2_K_XL | none; 2.4e-9; 46 | 2.7e-2; 45 | `0f73c25812215d8b` | `Q2_K_XL/`, `0c2c62d7...bf216c` |
| GSQ-RCO IQ2_S | none; 2.3e-10; 46 | 2.6e-2; 45 | `da95289ab7c01991` | `IQ2_S/`, `44c12435...5fb618` |

On every file a step and a batch of 46 print the same hash. These are the hashes of the fixed weights in their files'
packings ("The fixed weights in their files' packings", below; 2026-12-20): every file is exact to itself. Beside
the 8-bit file's reference the GSQ-RCO K builds are a little further than with those weights in Q8_0 (Q3_K 1.9e-2 for
1.4e-2): the 8-bit file holds attn_k, attn_v and ssm_beta_alpha in Q8_0, and a build's BF16 ones are the model's
own, which the repack had made nearly that file's (rounded to nearest in numpy, GSQ-RCO Q3_K's blk.3.attn_k has the
8-bit file's scale in all 32,768 blocks and its codes in 32,595; blk.0.ssm_beta_alpha in 4,096 and 4,082 of 4,096). The
files the engine ran before keep theirs on this build, a step and `--batch 46` each:
UD-IQ4_XS `ccedd55e2892fec9`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_M `60a33d67c58763ac`, the 8-bit file
`e93550f604997915`, the IQ4_NL-experts file `2aeeb9fab5c7f800`. `cargo test`: 319 and 13 passed, none failed.

#### The fixed weights in their files' packings

Until 2026-12-20 the load computed in Q8_0 every fixed weight it found in BF16 or a K-quant at a place where the
engine had a product in Q8_0 alone (`fit.rs`), and ten of the eleven files had some: a GSQ-RCO K build 51 tensors
(attn_k and attn_v, 10 layers each; ssm_beta_alpha, 30; output_hc_up), an IQ build 95 to 101 (the same, and attn_q,
attn_output and ssm_out in IQ4_XS to Q6_K by layer), UD-Q2_K_XL the shared expert's 120 (Q5_K), UD-IQ2_XXS the
attention's four and ssm_out, 70 (Q6_K). It cost 102 to 365 of the 1,840 picks and a KL of 2.3e-4 to 2.6e-3 from the
lab's reference of the file as stored.

Each such place now has a product of each packing a file has there (`open.rs`, `ByPacking`): BF16's (the router's
kernels, `k::bf16s`), each K-quant's (`quants::kproduct`, on the matrix units where the packing has codes there) and
Q8_0's as before. A layer's projection whose parts are in two packings (a GSQ-RCO build's Q8_0 attn_q beside its BF16
attn_k and attn_v, its attn_qkv_gate beside its BF16 ssm_beta_alpha) is a product of each part into the one row, the
Q8_0 part in the step's shapes chosen for the whole projection where a card's set has none for the part; the output
mixer's kernel of its three steps in one takes BF16 (`k::mixer_up_bf16`); a shared expert in a K-quant runs its
activation and its down product apart, the kernel of the two in one being Q8_0's. BF16 products take no matrix units
(their int8 codes cannot hold a BF16 weight): a long piece takes the batch's kernel, with a step's bits. A layer whose
tensors are all Q8_0 keeps its products and its bits. `KEYHOLE_FIT_Q8=1` repacks those tensors in Q8_0 as before, to
compare.

Every file is now exact to itself, as UD-Q3_K_XL was: every pick the lab's, the most likely token the lab's at 46 of
46 positions, a step and a batch of 46 the same hash (the gate's commands above):

| file | before, in Q8_0: picks of 1,840 apart; KL | now: KL | hash, a step and `--batch 46` |
|---|---|---|---|
| GSQ-RCO Q4_K_S | 182; 2.3e-4 | 1.3e-9 | `032586e621ce7fbd` |
| GSQ-RCO Q3_K_XL | 242; 6.3e-4 | 1.2e-9 | `75cd273a91991297` |
| GSQ-RCO Q3_K | 190; 2.6e-3 | −2.2e-9 | `4adf4dfd6a50d748` |
| GSQ-RCO Q3_K_XXS | 102; 1.9e-3 | 1.2e-9 | `f301e0d66b569e62` |
| GSQ-RCO IQ3_S | 328; 5.4e-4 | 2.5e-9 | `45d7fa331a63d7af` |
| GSQ-RCO IQ3_XXS | 365; 1.5e-3 | −1.1e-9 | `e73214eb4b1653b3` |
| GSQ-RCO Q2_K_XL | 212; 1.7e-3 | 2.4e-9 | `0f73c25812215d8b` |
| GSQ-RCO IQ2_S | 275; 7.4e-4 | 2.3e-10 | `da95289ab7c01991` |
| UD-Q2_K_XL | 167; 2.7e-4 | 2.3e-10 | `a924dbce46f8426d` |
| UD-IQ2_XXS | 282; 6.2e-4 | 5.4e-10 | `acb35a8928417615` |

The files the engine ran before keep their hashes, a step and `--batch 46` each: UD-IQ4_XS `ccedd55e2892fec9`,
UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_M `60a33d67c58763ac`, the 8-bit file `e93550f604997915`, the IQ4_NL-experts file
`2aeeb9fab5c7f800`, UD-Q3_K_XL `daf2f2585054ae49`. With `KEYHOLE_FIT_Q8=1` GSQ-RCO Q3_K prints `5173a54e56540389`,
GSQ-RCO IQ3_S `2d4ed39d6f7f58fc` and UD-Q2_K_XL `613093c230bdf562`, their hashes in Q8_0, with the load's line of
before ("repacked in Q8_0 as they load, 51 tensors ...").

What it costs, like for like: the third command of the next section (UD-IQ4_XS's kept 600 tokens after the code
prompt, with the head), the build before the products, then this one twice, then the one before:

| file | written, tok/s: before | now | experts in VRAM: before; now | the code prompt's read, tok/s: before; now |
|---|---|---|---|---|
| GSQ-RCO Q3_K | 215.77, 215.73 | 211.19, 211.85 (−2.0%) | 8,685; 8,669 | 1,601.03, 1,638.43; 1,623.39, 1,629.17 |
| GSQ-RCO IQ3_S | 197.11, 197.71 | 193.82, 193.97 (−1.8%) | 8,589; 8,701 | 1,522.14, 1,527.97; 1,522.14, 1,519.21 |
| UD-IQ2_XXS | 223.07, 222.19 | 219.96, 220.91 (−1.0%) | 10,240; 10,240 | 1,852.86, 1,939.32; 1,892.19, 1,887.60 |
| UD-Q2_K_XL | 208.97, 209.09 | 206.68, 204.54 (−1.6%) | 8,548; 8,579 | 1,649.85, 1,651.06; 1,621.07, 1,633.57 |

With `KEYHOLE_TIMES=1`, GSQ-RCO Q3_K's layers took 0.26 ms more a pass of one position (7.98 for 7.72) and 0.27 to
0.62 ms more a pass of two to eight. A projection in two packings is two products where it was one: 40 dispatches more
a pass on a GSQ-RCO build (its 10 attention layers and 30 linear ones), most of them small. The BF16 tensors take 25
MB more of VRAM than in Q8_0 (54 MB for 28.7). On the IQ builds and UD-IQ2_XXS the K-quant tensors take less than in
Q8_0 (IQ3_S: 112 experts more in VRAM), and their products take longer a byte in a step than Q8_0's; the shared
expert in Q5_K runs two kernels where Q8_0's runs one. The reads are the same within the spread of two runs, but
UD-Q2_K_XL's, 1.4% slower. One kernel for a projection's two packings is the next section. Not tried: `engine tune`'s
shapes for the new products (none was searched: they take the whole projection's or the defaults).

#### A projection in two packings as one kernel

A projection whose parts a file holds in two packings was two kernels, so two dispatches of every step and of every
short run, and wgpu puts a barrier between two dispatches that write one buffer, here the projection's row: the card
ends the first before it starts the second. Those are the 40 dispatches more a pass of the section above. Some of
unsloth's files have had them since they ran: UD-IQ4_XS holds attn_qkv_gate in Q5_K and UD-Q5_K_M in Q6_K, each
beside a Q8_0 ssm_beta_alpha, two products in each of the 30 linear layers (UD-Q4_K_M and UD-Q3_K_XL hold both in
Q8_0, one product).

`k::joined` (`qwen4_kernels/joined.rs`) makes one kernel of the two parts' kernels, for a step and for each length of
short run (up to 8 positions): the first kernel's source as it is, the second's with the names it declares renamed and
its matrix at a fifth binding, and an entry point that gives the grid's first layers of z to the first kernel's code
and the rest to the second's, each workgroup at the place it has in a dispatch of its own. Each part's rows are
computed by the code that computed them, in the shape chosen for the part, so the bits are the same. Two kernels join
where their workgroups have the same number of threads; a length of run whose two do not join keeps its two kernels.
A batch's pieces (a prompt's read) keep the two kernels, whose dispatches are few and large there. The load says what
it joined ("a projection in two packings as one kernel for a step and a short run: the attention's for 6 of 6 lengths
of run; the linear attention's for 6 of 6 lengths of run", a count for each pair of packings its layers hold), and
`KEYHOLE_JOINED=0` gives each part its kernel, as before.

The gate's command, a step and `--batch` 2, 4, 5, 6 and 8 (UD-IQ4_XS and GSQ-RCO Q3_K also 46), each the file's hash:
UD-IQ4_XS `ccedd55e2892fec9` (its linear layers' projection joined at 6 of 6 lengths), UD-Q5_K_M `bca5f6ec7b18dfa3`
(5 of 6), GSQ-RCO Q3_K `4adf4dfd6a50d748` (the attention's and the linear attention's, 6 of 6 each), UD-IQ2_XXS
`acb35a8928417615` (6 of 6 each), GSQ-RCO IQ3_S `45d7fa331a63d7af` (its layers hold the parts in four pairs of
packings a projection: 6 of 6 for each but one of the linear attention's, 5). The other files a step each, their
hashes of the tables above: UD-Q2_K_XL and GSQ-RCO Q4_K_S, Q3_K_XL, Q3_K_XXS, IQ3_XXS, Q2_K_XL and IQ2_S (6 of 6 for
every pair of packings), and the files with nothing to join, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q3_K_XL, the 8-bit
file and the IQ4_NL-experts file. `cargo test`: 323 and 13 passed.

Written, with the head: the app's Measure's writing run (`app/bench.mjs`: the code prompt's reply of 3,000 tokens, the
most likely token, the file as the app starts it at a context of 32,768), the build before, this one twice, the one
before. The bits are the same, so both builds write the same reply:

| file | written, tok/s: before | now | ms a pass: before; now | tokens a pass |
|---|---|---|---|---|
| UD-IQ4_XS | 264.29, 264.26 | 267.43, 267.66 (+1.2%) | 15.97; 15.77 | 4.22 |
| GSQ-RCO Q3_K | 349.79, 350.57 | 355.84, 356.05 (+1.6%) | 16.41; 16.15 | 5.75 |

**Measure's writing does not compare two builds whose bits differ**, as it does not compare two files: each writes
its own reply, and the head's drafts stay more in one text than in another. GSQ-RCO Q3_K with its fixed weights in
Q8_0 (`KEYHOLE_FIT_Q8=1`) wrote Measure's reply at 394.18 and 392.64 tok/s, 6.56 tokens a pass, and with them in their
packings at 354.40 and 353.82, 5.75 tokens a pass (both before the joined kernels): 10% apart. Each build was then made
to write the other's reply (`--save` and `--follow`, which keep every token's logits and are slower for it): the Q8_0
build's reply went at 344.03 tok/s from the Q8_0 build and 339.24 from the other (6.56 and 6.61 tokens a pass), the
other build's reply at 321.21 and 314.47 (5.78 and 5.75). On the same text the fixed weights in their packings cost
1.4 and 2.1%, about what the joined kernels give back; the rest of the 10% is the reply each build writes.

Drawn as the app's chat draws (`--temperature 1 --top-p 0.95 --top-k 20 --seed S` on the same command, seeds 1, 2 and
3, each seed on both builds), the replies went the other way twice:

| seed | fixed weights in Q8_0: tok/s; tokens a pass | in their packings: tok/s; tokens a pass |
|---|---|---|
| 1 | 262.33; 3.52 | 293.85; 4.20 |
| 2 | 226.06; 2.80 | 328.86; 4.85 |
| 3 | 257.33; 3.36 | 239.51; 3.19 |

Of the four replies, the most likely tokens' and three drawn, each build drafted two better: the head does not draft
worse with the weights in their packings. The text alone moved GSQ-RCO Q3_K's writing from 226 to 394 tok/s on one
prompt, so Measure's writing tells two builds apart only where their bits are the same.

Not checked: another card than the RX 7900 GRE (the joined kernel calls each part's code as a function, and a
compiler that gave a function other bits than an entry point would show at the gate); Linux; which lengths of run do
not join and why (one of UD-Q5_K_M's, one of GSQ-RCO IQ3_S's); the other files at the short runs' lengths; the reads,
which keep their kernels.

#### How far from the 8-bit file, and how fast, like for like

The 8-bit file's exact run of 250 tokens after the code prompt and after the prose prompt kept, and each file
following it, as in "How far from the 8-bit file" above; then every file writing UD-IQ4_XS's kept reply of 600 tokens
after the code prompt with the drafting head's 4-bit copy, every token's logits compared, so that each writes the
same tokens. These runs are of the build before the fixed weights had their own products: with `KEYHOLE_FIT_Q8=1` a
file has the bits it had in them, and the section above says what the products cost:

```
KEYHOLE_TUNED=0 $E run $MQ8 $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --save KEPT-CODE     # and qwen-ref-prose-tokens.bin
KEYHOLE_TUNED=0 $E run FILE $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 16 --follow KEPT-CODE
KEYHOLE_TUNED=0 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 \
  $E run FILE $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 600 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --follow KEPT-600   # KEPT-600: UD-IQ4_XS's own run with --save
```

| file | KL from the 8-bit file on code (the same most likely token of 249) | on prose | experts in VRAM at the load, of 10,240 | written, tok/s: one order, then the other |
|---|---|---|---|---|
| UD-IQ4_XS | 1.77e-2 (240) | 3.64e-2 (242) | 6,156 | 196.56, 199.86 |
| UD-Q3_K_XL | 1.53e-2 (238) | 3.03e-2 (243) | 6,422 | 192.07, 195.59 (−2%) |
| UD-Q2_K_XL | 2.93e-2 (238) | 5.58e-2 (237) | 8,046 | 202.51, 204.91 (+3%) |
| UD-IQ2_XXS | 6.78e-2 (235) | 1.12e-1 (234) | 10,240 | 221.21, 223.26 (+12%) |
| GSQ-RCO Q4_K_S | 1.55e-2 (240) | 3.66e-2 (243) | 6,095 | 195.06, 199.42 (0%) |
| GSQ-RCO Q3_K_XL | 2.14e-2 (237) | 2.54e-2 (244) | 6,976 | 204.38, 206.53 (+4%) |
| GSQ-RCO Q3_K | 5.16e-2 (231) | 3.66e-2 (242) | 8,187 | 203.77, 212.59 (+5%) |
| GSQ-RCO Q3_K_XXS | 9.02e-2 (227) | 1.13e-1 (239) | 9,845 | 224.57, 224.26 (+13%) |
| GSQ-RCO IQ3_S | 3.21e-2 (231) | 2.80e-2 (244) | 8,097 | 194.57, 193.09 (−2%) |
| GSQ-RCO IQ3_XXS | 3.84e-2 (238) | 4.05e-2 (242) | 8,815 | 198.78, 200.77 (+1%) |
| GSQ-RCO Q2_K_XL | 5.73e-2 (232) | 6.06e-2 (241) | 9,584 | 200.72, 202.54 (+2%) |
| GSQ-RCO IQ2_S | 1.06e-1 (230) | 9.24e-2 (240) | 10,240 | 217.23, 217.85 (+10%) |

UD-IQ4_XS's 1.77e-2 and 3.64e-2 are the table's of "How far from the 8-bit file" again, to the digit. The speeds are
one run of each file in each order, in one sitting on the final build; in an earlier sitting three and four runs of
one file spread over 5 to 8%. The files under 4 bits write from 2% under UD-IQ4_XS to 13% over it on this card, where
VRAM holds 60% to all of each file's experts and RAM the rest: what a smaller file gains is the picks that VRAM
serves (94.2% of UD-IQ4_XS's written picks, 99.6% of GSQ-RCO Q3_K_XXS's, all of GSQ-RCO IQ2_S's and UD-IQ2_XXS's). A
reply of 3,000 tokens free-running does not compare two files: past the end of the code each model writes another
text, and one wrote the same Go file five times at 373 tok/s. The code prompt's 1,354 tokens, one piece, were read
in these runs at 1,047.61 and 1,062.38 tok/s by UD-IQ4_XS and faster by every other file: 1,259.84 and 1,272.45 by
GSQ-RCO Q4_K_S, the slowest of them, 1,521.02 and 1,555.03 by GSQ-RCO Q3_K, 1,840.51 and 1,859.02 by UD-IQ2_XXS,
whose experts are all in VRAM.

By the KL on these two replies unsloth's files are nearer the 8-bit file than the GSQ-RCO builds of their size
(UD-Q2_K_XL, 13.3 GB of experts: 2.93e-2 on code; GSQ-RCO IQ3_S, 13.1 GB: 3.21e-2; GSQ-RCO Q3_K, 12.6 GB: 5.16e-2). The
KL from an 8-bit file's output on 250 tokens is not what GSQ-RCO is fitted to: its makers report their builds
against the model at full precision on tasks (Q3_K 99.8% of its average over AIME25, GPQA-Diamond, LiveCodeBench v6
and DeepSWE 1.1, Q3_K_XXS 96.9%; IQ3_XXS 100.2% and IQ2_S 95.3% with Terminal-Bench 2.1 too, by their card). No task
was run here, on any file.

#### A long prompt's read

Measure's read of 16,384 tokens (`engine/fixtures/qwen-long-16k.bin`, as the app starts a file, the kernels' times
on):

| file | read, tok/s: its experts by expert as built | in the tuned shape |
|---|---|---|
| UD-IQ4_XS | | 1,908 and 1,902 |
| GSQ-RCO Q3_K | 1,211 | 1,896 |
| UD-Q3_K_XL | 1,404 | 1,903 |
| GSQ-RCO IQ2_S | | 1,836 |

A long piece's experts go to the card's matrix units where every layer's packings have codes there (IQ4_XS, Q4_K,
Q5_K, Q6_K); a file with any other packing computes them by expert in the shader language. As built, those kernels
took 1.30 us an (expert, input) pair on GSQ-RCO Q3_K where UD-IQ4_XS's take 0.36 on the units. The shape a tune finds
for UD-IQ4_XS on AMD's cards (`kquant_many`'s `Many { pairs: 16, per: 1, group: 512, parts: 8 }`) serves the ten
packings unchanged, their decode steps in its text: `kquant_many::of_card` now gives it to a file with a packing the
units have no codes for. In `kbench xmany FILE 5` (`KBENCH_GROUP=N` picks the layers of one pair
of packings), a piece of 2,048 positions, the same bits in each shape:

| layers | us a pair: as built | the read's shape | AMD's shape |
|---|---|---|---|
| GSQ-RCO Q3_K's Q2_0 and Q3_K | 0.818 | 0.769 | 0.313 |
| GSQ-RCO IQ2_S's twelve pairs of packings | 0.963 to 1.132 | 1.194 to 1.455 | 0.322 to 0.419 |

A read of 8,830 tokens with its hot set pinned hashes the same with the tuned shape and with `KEYHOLE_KQ_MANY=0` on
GSQ-RCO Q3_K (`c2c6ed9595b407dc`) and GSQ-RCO IQ2_S (`26e89f225ec9f0ce`). On UD-Q3_K_XL it does only with
`KEYHOLE_BALANCE=0` (`a79d588a0dff5c7d`): the batch's balance prices a GPU pair by the kernels it has (0.0004 ms
for 0.00113), and sends other pairs to the CPU; a piece of 512 or more whose RAM experts go through the GPU's
scratch follows the balance, as on every file ([CONTRIBUTING.md](../CONTRIBUTING.md), "The gates").

#### At the app's long context

A context of 262,144 with 16-bit keys and the old positions' keys in RAM, 14 GB of RAM for experts, the head: a
session-shaped read of 50,000 tokens ([reading.md](reading.md#where-a-prompts-time-goes-and-what-could-halve-it)), then 200 tokens of each file's own text:

| file | experts in VRAM | read, tok/s | written, tok/s | written picks in VRAM |
|---|---|---|---|---|
| UD-IQ4_XS | 5,218 | 1,883 | 124 | 75.2% |
| GSQ-RCO Q3_K | 6,820 | 1,899 | 160 | 87.6% |
| GSQ-RCO IQ2_S | 9,124 | 1,862 | 206 | 94.7% |

Each wrote its own 200 tokens, so the written speeds are not like for like; a long context's keys take VRAM from
the experts, and a smaller file keeps more of its experts there.

#### RAM at each expert's own size

A slot of RAM set aside room for the largest gate, up and down of any layer. These files' layers differ by half
their bytes (GSQ-RCO Q3_K: 0.95 to 1.80 MB an expert, by `engine/src/store.rs`'s count of whole pages), so RAM's
experts would take up to 1.53 times their bytes:

| file | every expert in RAM, GB: at its own size | in slots of the largest |
|---|---|---|
| GSQ-RCO Q3_K | 12.76 | 19.50 |
| GSQ-RCO Q3_K_XXS | 10.67 | 15.39 |
| GSQ-RCO IQ2_S | 10.20 | 13.97 |
| GSQ-RCO Q2_K_XL | 11.21 | 13.97 |
| GSQ-RCO Q3_K_XL | 14.92 | 17.57 |
| UD-IQ2_XXS | 9.44 | 11.11 |
| GSQ-RCO IQ3_XXS | 12.23 | 13.97 |
| UD-Q3_K_XL | 16.27 | 17.57 |
| GSQ-RCO Q4_K_S | 17.07 | 18.25 |
| GSQ-RCO IQ3_S | 13.25 | 13.97 |
| UD-Q2_K_XL | 13.40 | 14.05 |

Where a start asks for it (`KEYHOLE_RAM_ROOMS=1`), for a file with a packing under 4 bits whose layers differ, the
store takes only the addresses of its slots (reserved, nothing committed), and a slot keeps the pages its own expert
takes: taken as the expert enters, locked by the thread that reads it from the drive (or before its copy from VRAM),
given back past the next expert's size. The RAM asked for holds as many experts as fit it whichever they are (the
largest counted first: `held`), so what the model reckons with RAM's count holds as before, and RAM's pages never
pass what was asked for. The lock is tried on that much RAM at the load as before, and given back. Unasked, and for
the files of 4 bits and more whatever is asked, every slot is whole as before: whole slots are locked once at the
load, and the GPU can take them as memory of its own for a long piece.

GSQ-RCO Q3_K with little of both, so that experts leave RAM for the drive: the code prompt read and 64 tokens written
with the head, every written token's logits kept.

```
KEYHOLE_RAM_ROOMS=1 KEYHOLE_TUNED=0 KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
  $E run $R/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 64 --ctx 32768 --ram-gb 5 --vram-gb 2 --head $HEAD4Q --draft 8 --save OUT
```

| | experts RAM holds | the prompt read, tok/s | written, tok/s | picks read from the drive |
|---|---|---|---|---|
| 5 GB, each expert at its own size (`KEYHOLE_RAM_ROOMS=1`) | 3,584 | 822.32 | 89.41 | 6.4% |
| 5 GB, whole slots | 2,625 | 794.50 | 74.47 | 9.6% |
| 6.8263 GB, whole slots | 3,584 | 843.76 | 90.87 | 6.4% |

The first and the third hold the same count, and their kept logits are the same file (`cmp`): where a slot's pages
are does not reach the output. At the same 5 GB the store holds 959 experts more, and the reply is written 20%
faster. (The third row is its second run: the first read the prompt at 384.55 tok/s, the same bits, its reads from
the drive slow that once; why was not looked for.)

What it costs is the first read after a load, when the experts a prompt uses and the load did not are read from
the drive and each one's pages are made as it comes: 15 to 23% of it here. The code prompt read right after the
load, whole slots and each expert at its own size, at 16 GB of RAM where either holds every expert:

| file | the code prompt read after the load, tok/s: whole slots (two runs) | each expert at its own size |
|---|---|---|
| UD-Q3_K_XL | 1,358.48, 1,377.54 | 1,051.13 |
| GSQ-RCO Q3_K | 1,521.02, 1,555.03 | 1,256.37 |
| GSQ-RCO Q3_K_XL | 1,318.44, 1,329.75 | 1,019.66 |
| GSQ-RCO IQ3_S | 1,423.74, 1,450.07 | 1,214.89 |

So it is not the engine's default: a PC whose RAM holds what VRAM lacks in whole slots loses that and gains
nothing. The app and `keyhole-cli` ask for it where whole slots of the start's RAM do not hold the experts VRAM lacks
(`app/fit.mjs`, `ramVars`); from a terminal `KEYHOLE_RAM_ROOMS=1` does. By the app's reckoning (with 1 GB to spare),
GSQ-RCO Q3_K then asks 14 GB of RAM on a PC of 24 GB with an 8 GB card and holds every expert; in slots of its largest
expert 4 GB of them were left to the drive there. A PC of 16 GB of RAM with a card of 6 to 12 GB still leaves 1 GB of
the smallest files' experts to the drive (UD-IQ2_XXS, GSQ-RCO Q3_K_XXS, Q2_K_XL, IQ2_S): the app gives the engine 8 GB
of RAM there.

#### What did not work

- **The by-expert kernels as built, and the read's tuned shape, on the new packings**: 0.77 to 1.46 us a pair where
  AMD's `kquant_many` shape takes 0.31 to 0.42; the long read 25 to 35% slower than UD-IQ4_XS's until the shape
  was given to them (above).
- **A free-running reply as a speed comparison** between files (above).
- **Step kernels' shapes of their own**: `engine tune` on GSQ-RCO Q3_K found none clearly faster than the defaults.
- **A slot's pages locked as its expert enters, by the thread that asks for it**: the code prompt right after a load
  read at 793 tok/s on UD-Q3_K_XL for 1,370 in whole slots (1,010 for 1,564 on GSQ-RCO Q3_K, 943 for 1,454 on
  GSQ-RCO IQ3_S), the model's thread making each expert's pages while the card waited: 25.0 ms a layer "waiting for
  the drive" for 3.9. The reading thread locks them now, and the mode is asked for (above).
- **A slot's pages given back as its expert leaves for VRAM**: the GPU's copy of that expert may still read them, and
  the first run ended with a fault. Such a slot keeps its pages until the next expert takes it.

#### Not checked

- The products of the fixed weights in their files' packings on another card, and in shapes `engine tune` found
  for them. OpenUncensored's 8-bit file, whose 30 BF16 ssm_beta_alpha tensors now take BF16's product (its 121 BF16
  mixer tensors are still repacked in Q8_0), beyond one run.
- The files on an NVIDIA card, on Linux, or on a PC without AVX-512: the CPU's three paths give the same bits in
  the tests, and the store's memory calls and the test of reads past a matrix pass in WSL; no file was run there.
  The tuned shape for a long piece's experts is AMD's: another maker's card takes the kernels as built, or a tune's.
- RAM at each expert's own size on a PC that needs it: run here only with `--ram-gb` and `--vram-gb` set low, and
  on Linux not at all (its memory calls are tested by themselves). A load with it takes about 3 s longer, the lock's
  trial; a long piece's RAM experts then never go to the GPU from their slots.
- The matrix units for the layers of a mixed file that have codes there (GSQ-RCO Q4_K_S's 32 layers of IQ4_XS): the
  whole file computes a long piece's experts by expert.
- Never waiting, the head against the lab's, a budget of 8, going back to a checkpoint, on any of the eleven.
- Answers to tasks, on any file; the makers' figures are theirs.
- GSQ-RCO's n-gram table in BF16, and the drafting block inside the GSQ-RCO files.
- The 1-bit files of unsloth (UD-IQ1_S, UD-IQ1_M): their packings are among the ten, and the files were not
  downloaded.

## Mixing Qwen3.8-Flash-Next's 4-bit and 8-bit files

**Status:** What the distance between the model's 4-bit and 8-bit files comes from (2026-11-27), the engine switch that runs the 4-bit file with the 8-bit file's always-used tensors (`KEYHOLE_FIXED8`), its gate and cost, and what a mix of 8-bit experts would give. Whether the mix answers better is left to tasks: none was run. Numbers of the day: [../docs/benchmarks.md](../docs/benchmarks.md).

2026-11-27. The model has two files from the same publisher: the 4-bit one that the engine runs (IQ4_NL experts,
102 GB) and the 8-bit one (Q8_0 experts, 163 GB), whose output the 4-bit file's is far from (`results/files.md`:
the same top token at 234 and 226 of 249 positions of the two kept replies, KL 8.0e-2 and 3.7e-2). The two files
differ only in the tensors the 4-bit file holds in IQ4_NL: the experts, and 100 small tensors every token uses. This
record says which of the two the distance comes from, what the engine needed to run the 4-bit file with the 8-bit
file's always-used tensors (`KEYHOLE_FIXED8`, the launcher word `qwen-fixed8`), its gate and what it costs, and
how close a mix of experts gets and what that would cost in speed.

`MAIN`, `C`, `E`, `PYCPU`, `MFLASH`, `MQ8`, `WARMQ` as in `results/README.md`; and

```
F8=$C/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf    # the 8-bit file's always-used tensors, alone (below)
D=$C/mixed-bits                                          # this record's runs and routing
```

### Two switches, both off unless set

**`KEYHOLE_MIX`, for measuring.** `KEYHOLE_MIX=OTHER.gguf KEYHOLE_MIX_TAKE=fixed|experts|fixed,experts
[KEYHOLE_MIX_KEEP=IDS.bin]` runs the 8-bit file with parts of the 4-bit file taken in (`engine/src/store.rs`,
`mix`). `fixed`: the tensors but the experts that the two files pack otherwise, read from the 4-bit file and
computed by the product of their packing (`gguf::Gguf::take`, `qwen4.rs`). `experts`: every expert but those
`KEYHOLE_MIX_KEEP` lists (u32 ids, layer × 512 + expert) is read from the 4-bit file and widened on its way into
place (`mxfp4::widen`): an IQ4_NL block is an fp16 scale and 32 codes into a table of signed bytes, so the Q8_0
block with the same scale and each code's level as its byte holds the same 32 weights, and the Q8_0 products take
the same steps on them as the IQ4_NL ones (`cargo test`'s `widened_iq4_nl_is_the_same_weights_in_q8_0`: the same
bits on the CPU). Everything after the read is the 8-bit file's own path. No new approximation: each weight is
one of the two files'.

Its proof, the 8-bit file with every tensor of the 4-bit file's packing taken in, against the lab's reference of
the 4-bit file (one rig job):

```
KEYHOLE_MIX=$MFLASH KEYHOLE_MIX_TAKE=fixed,experts $E verify $MQ8 $C/qwen-engine/warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still
# KEYHOLE_MIX: 100 tensors but the experts from ...IQ4_NL-00001-of-00002.gguf, as it packs them
# KEYHOLE_MIX: 24576 experts of 24576 from ... (IQ4_NL, widened to Q8_0), 0 of this file's
# loaded in 18.3 s: 1723 experts in VRAM, room for 3820 in RAM (locked)
#   routing: all 2208 picks of 10 experts are the same
#   next token: KL from the reference 1.3e-9 on average, same top token at 46 of 46 positions
#   logits and h' hash to 913b395c01e3db54
```

The 4-bit file's own gate gives KL 1.3e-9 too: through the 8-bit file's sizes and kernels, the 4-bit file's
weights give the 4-bit file's output.

**`KEYHOLE_FIXED8`, to use.** `KEYHOLE_FIXED8=FILE` takes every tensor FILE holds in place of the model file's
(`qwen4.rs`, `open_with`); FILE is what `lab/qfixed8.py` copies out of the 8-bit file. The engine stops at the load
if FILE holds a tensor the model does not have, or an expert. Below, "The 4-bit file with the 8-bit file's
always-used tensors".

### The 4-bit file with the 8-bit file's always-used tensors

**The tensors.** Every tensor that the two files pack otherwise, but the experts: the second mixer's
`hc_ffn_down_inject` (10,240 × 324) and `hc_ffn_up` (320 × 10,240) of each of the 48 layers, the output mixer's
`output_hc_down` and `output_hc_up`, the n-gram layer's `ple_key` and `ple_value`. Every token reads all of them.

**The file**, made once (one rig job of a few seconds: it reads 0.38 GB of the 8-bit file):

```
$PYCPU -I lab/qfixed8.py $MQ8 $MFLASH $F8
# ...Qwen3.8-Flash-Next-fixed-Q8_0.gguf: 100 tensors, 378,101,760 bytes of weights, 378,108,576 bytes in all; SHA-256 63337a727792a2d1bc2a5aa950f2aeb0be87a861461a548b92b1e5cfda42541b
# of Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf: 50 runs of bytes, 378,101,760 bytes, from byte 108,864 to 161,938,441,024
```

A GGUF of those 100 tensors alone, as the 8-bit file holds them, and one key naming the file they came from.
**Without the 8-bit file** they are 50 runs of bytes of its second part, 378,101,760 bytes in all (the output
mixer's two tensors, each layer's two side by side, the n-gram layer's two). `--fetch` takes the shard's first
128 KiB (its table) and those 50 runs from the publisher's file by HTTP range requests, at the revision this project
used, and writes the same GGUF from them: 0.38 GB where the whole file is 163 GB. Once, in a rig job:

```
RATE=40 $PYCPU -I lab/qfixed8.py --fetch $MFLASH $C/qwen-fixed8/fetched/Qwen3.8-Flash-Next-fixed-Q8_0.gguf
# ...: 100 tensors, 378,101,760 bytes of weights, 378,108,576 bytes in all; SHA-256 63337a727792a2d1bc2a5aa950f2aeb0be87a861461a548b92b1e5cfda42541b
# fetched 378,232,832 bytes in 51 requests in 116.3 s (3.3 MB/s) from https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF/resolve/a3e717e66206086bffa2be26abbbf22e84e93f36/Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf
# the same file as the copy from the 8-bit file (its SHA-256)
cmp $F8 $C/qwen-fixed8/fetched/Qwen3.8-Flash-Next-fixed-Q8_0.gguf      # the same bytes
```

It asks each reply for the range it asked for (status 206 and the same Content-Range) and stops before reading a
body that is not; it sends the file's address and the ranges and nothing else; and it stops with an error if the
file it wrote does not have the SHA-256 of the copy.

**The gate.** The lab's 32-bit reference with the same tensors (`lab/qwen4.py run ... --fixed8 FILE`: it reads the
tensors FILE holds from it, each by its own type), on the gate's 46 tokens of prose, and the engine held against it:

```
$PYCPU -I lab/qwen4.py run $MFLASH engine/fixtures/qwen-ref-prose-tokens.json $C/qwen-fixed8/prose-fixed8 110 --fixed8 $F8    # one rig job: 59 s
$PYCPU -I lab/qwen4.py model-check $C/qwen-fixed8/prose-fixed8 $C/qwen-fixed8/model-check-fixed8.bin                          # 90,955,088 bytes
KEYHOLE_FIXED8=$F8 $E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/qwen-fixed8/model-check-fixed8.bin --vram-gb 9 --still [--batch 46]
```

| the check | result |
|---|---|
| a token at a time | `KEYHOLE_FIXED8: 100 tensors from ...`; 3,255 experts in VRAM; all 2,208 picks the same; KL -3.3e-9 (two nearly equal distributions in f32: its size is the gates' usual 1e-9); the same top token at 46 of 46; hash `ea412485abac5386` |
| as one batch of 46 | the same numbers and hash, `ea412485abac5386` |
| the 4-bit file's gate, unset, this build | 3,255 experts in VRAM; all 2,208 picks; KL 1.3e-9; `f6619eb5c28cdb77` |
| the 8-bit file's gate, unset, this build | 1,723 experts in VRAM; all 2,208 picks; KL 1.0e-9; `c275fb8359f772a7` |
| `cargo test` | 118 passed: one more than without the change, the widening against IQ4_NL's products |

`--vram-gb 9` pins 3,255 experts with the switch too: at the gate's context of 64 VRAM has room for the 0.18 GB
beside the pin.

**What it gives and costs.** The two kept replies, each in one rig job: the 4-bit file as it is, then with the
switch; exact, then never waiting (`qwen`'s flags, and with the switch `qwen-fixed8`'s), each run held against the
8-bit file's exact output on the same tokens. A cell is without; with the switch.

```
bash $D/wave2.sh exact-code,exact-prose,nowait-code,nowait-prose      # four rig jobs
#   = [KEYHOLE_FIXED8=$F8] KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ PROMPT --ctx 32768 --ram-gb 24 [--no-wait 0] --follow $C/q8-file/q8-follow-TEXT.bin --save ...
```

| | exact, code | exact, prose | never waiting, code | never waiting, prose |
|---|---|---|---|---|
| experts in VRAM at the load | 3,349; 3,299 | 3,691; 3,629 | 3,375; 3,313 | 3,689; 3,629 |
| against the 8-bit file: the same top token of 249; KL(8-bit ‖ run) | 234, 8.23e-2; **242, 2.27e-2** | 226, 3.77e-2; **240, 1.73e-2** | 234, 8.85e-2; **242, 3.50e-2** | 227, 4.66e-2; **233, 2.48e-2** |
| written | 21.24; 22.65 tok/s | 19.78; 18.76 | 39.88; 39.00 | 36.75; 36.18 |
| read (the prompt: 1,354 or 46 tokens) | 134.4; 134.3 tok/s | 31.9; 32.8 | 124.7; 125.9 | 32.9; 32.5 |
| the GPU's clock, the layers up to their picks | 9.97; 10.14 ms a token | 9.62; 9.82 | 10.02; 10.20 | 9.67; 9.88 |
| against the 4-bit file's kept exact run: the same top token; KL(4-bit ‖ run) | (itself); 239, 4.35e-2 | (itself); 230, 3.26e-2 | 242, 1.56e-2; 237, 4.48e-2 | 238, 1.62e-2; 235, 3.47e-2 |

```
$PYCPU -I lab/qmixed.py compare $C/q8-file/q8-follow-code.bin $D/exact-code-plain.bin $D/exact-code-fixed8.bin $D/nowait-code-plain.bin $D/nowait-code-fixed8.bin
$PYCPU -I lab/qmixed.py compare $C/qwen-engine/lead-exact-code-250.bin $D/nowait-code-plain.bin $D/nowait-code-fixed8.bin $D/exact-code-fixed8.bin
$PYCPU -I lab/qmixed.py compare $D/x4-code.bin $D/exact-code-fixed8.bin          # the widened mix against the product: 249 of 249, 3.1e-12
(and the same for prose)
```

- **From the 4-bit side the distance is the first mix's to the digit** (2.27e-2 and 1.73e-2): these runs read no
  widened expert, and they are the ones `qwen-fixed8` stands on.
- **Never waiting with the switch is nearer the 8-bit file than either exact mode of the 4-bit file**: 3.50e-2
  and 2.48e-2, where exact without it is 8.23e-2 and 3.77e-2 and never waiting without it 8.85e-2 and 4.66e-2.
- **The speed is the same within a pair's noise.** Written exact: +1.4 and -1.0 tok/s; never waiting: -0.9 and
  -0.6 tok/s (2.2% and 1.6%), one pair each. What does not vary between runs is the GPU's part before the picks:
  0.17 to 0.21 ms a token more, the 0.18 GB more that every token reads, 0.4% of an exact token and 0.8% of a
  never-waiting one. The rest of each difference is in the drive's and the CPU's parts, which move by 1 to 2 ms
  between runs of the same thing (`results/README.md`, "How far a timing can be trusted").
- **50 to 62 experts fewer in VRAM** at the load, as 0.18 GB would say (65).
- **It moves the output away from the 4-bit file's exact one**, towards the 8-bit file's: never waiting with the
  switch is 4.48e-2 and 3.47e-2 from 4-bit exact where never waiting without it is 1.56e-2 and 1.62e-2. Which of
  the two files answers better is not known: no task was scored with either.
- The exact runs here are not the kept ones: without `--still` the hot set moves, and the 4-bit file's own run
  is 8.23e-2 from the 8-bit file where the kept run was 7.92e-2.

**With the drafting head** (`qwen-exact`'s, `--head MTP`, MTP = the head's file of `docs/setup.md`, step 4). Its gate,
the head drafting while the gate's 46 tokens are written, pieces short:

```
[KEYHOLE_FIXED8=$F8] $E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin CHECK --vram-gb 7 --still --steps 46 --batch 1024 --ctx 2048 --head MTP
#   CHECK: $C/model-check-qwen.bin unset, $C/qwen-fixed8/model-check-fixed8.bin with the switch; one rig job for both
```

| | unset | `KEYHOLE_FIXED8` |
|---|---|---|
| experts in VRAM | 2,531 | 2,531 |
| the 46 tokens | 18 passes; 30 drafts made, 28 kept | 18 passes; 31 drafts made, 28 kept |
| against the lab's reference (its own for the mix) | all 2,208 picks; KL 1.3e-9; 46 of 46 | all 2,208 picks; KL -3.3e-9; 46 of 46 |
| hash | `f1cf5e16b255d9c3` (of record) | **`988cdcb6b7e7df73`** |

The pair, exact with the head, the code prompt and 200 tokens written, each its own text (one rig job; and the
same at a context of 131,072, below):

```
[KEYHOLE_FIXED8=$F8] KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ram-gb 24 --ctx 32768 --head MTP --tokens 200 --batch 1024
```

| exact with the head | without | with the switch |
|---|---|---|
| experts in VRAM at the load, a context of 32,768 | 2,629 | 2,567 |
| passes; tokens a pass; drafts kept | 63; 3.17; 137 of 144 (95.1%) | **57; 3.51; 143 of 149 (96.0%)** |
| written | 25.26 tok/s | 26.74 tok/s |
| the prompt, 1,354 tokens in pieces of 1,024 | 14.8 s (91.3 tok/s) | 15.7 s (86.4 tok/s) |
| at a context of 131,072: experts at the load (of them staying when the context is full) | 2,358 (35) | 2,257 (0) |
| at 131,072: passes; drafts kept; written; the prompt | 63; 137 of 144; 25.97 tok/s; 14.8 s | 57; 143 of 149; 25.47 tok/s; 15.8 s |

- **The head drafts a little better against the changed tensors**: on its own text, 143 of 149 drafts kept where
  the 4-bit file keeps 137 of 144, and 6 passes fewer for 200 tokens. One text, one run each, at both contexts the
  same (each file writes the same text at both). The head was made beside the model's own weights, which the 8-bit
  tensors are nearer to.
- Written: +1.5 tok/s at 32,768, -0.5 at 131,072. The prompt read 0.9 and 1.0 s slower with the switch in both
  pairs, which no pair without the head showed (10.1 and 10.1 s, 134 tok/s, and at 131,072 never waiting 11.0 for
  9.9 s): not explained.

**At a context of 131,072**, where sessions run (one rig job each pair):

```
[KEYHOLE_FIXED8=$F8] KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ram-gb 24 --ctx 131072 --no-wait 0 --follow $C/q8-file/q8-follow-code.bin
```

| never waiting, the kept code reply | without | with the switch |
|---|---|---|
| experts in VRAM at the load (of them staying when the context is full) | 3,267 (963) | 3,206 (902) |
| against the 8-bit file | 232 of 249, 8.42e-2 | 241 of 249, 2.73e-2 |
| written; the prompt | 39.03 tok/s; 123.2 tok/s | 41.46; 136.2 |

- **Never waiting, the switch costs 61 experts at 131,072**, as at 32,768 (62).
- **Exact with the head it costs 101** (2,358 to 2,257), more than the 0.18 GB alone would (65; where the other
  36 went was not looked into), and what would stay in VRAM once the context is full goes from 35 experts to
  none. The load fits as before and writes as fast (above).

## The model files made on this PC: the engine's `make` against llama-quantize's files

**Status:** measured on 2026-12-06, one rig job at a time on the PC of `rig.json`. For each of its
three recipes, `keyhole-engine make` gives the bytes of the file that llama.cpp's `llama-quantize`
(build b12977) made here, header and every tensor included: each file was compared whole with
`--against`, and each was also written whole and its SHA-256 taken. The quantizers are ports of the C
code of llama.cpp's tag b12675 (the source on this PC); no block of the three files differed from
b12977's. A whole make takes 0.85 s, 33 s and 49 s.

Variables as in [README.md](README.md), and:

```
MUNC=$MAIN/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0.gguf                      # the uncensored 8-bit file
MUNCE=$MAIN/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf      # what llama-quantize made of it
OUT=a scratch folder on the same drive as the models
```

### What `make` does

`engine/src/make.rs` says it in full. A recipe names the file it is made from and what becomes of
each tensor: `head-q4` turns the drafting head's 19 Q8_0 tensors into Q4_0 (`$HEAD4` to `$HEAD4Q`);
`experts-iq4nl` turns the 123 expert tensors of `$MQ4`'s first file into IQ4_NL (to `$MQ4E`'s first
file); `uncensored-iq4nl` turns `$MUNC`'s 120 expert tensors into IQ4_NL, 192 BF16 tensors into Q8_0
and one (`ple_conv1d`) into F16, in one pass where `docs/qwen4-35b.md` (section 10) took two steps
and a 59 GB file between them. Every other tensor is copied. Q4_0 and IQ4_NL are ported step for step
from `ggml-quants.c` (`quantize_row_q4_0_ref`; `quantize_iq4_nl` and `quantize_row_iq4_nl_impl` with
`best_index_iq4nl`, ntry 7, no importance matrix), Q8_0 and F16 from BF16 from numpy's float32
arithmetic in `lab/gguf_retype.py` (`engine/src/make/quants.rs`). The header keeps the source's
key-value pairs in their order, but for `general.quantization_version` and `general.file_type`, which
go to the end, and the split keys, which the experts' first file gets again at the end in the order
`split.no`, `split.count`, `split.tensors.count` (`engine/src/make/header.rs`).

### The gate

```
$E make head-q4 $HEAD4 $OUT/head.gguf.part              # 0.85 s
sha256sum $OUT/head.gguf.part $HEAD4Q
```

Its last line `made 32 tensors, 1069870560 bytes`; both hashes
`f4d475ad5dfb93a65c66a454fcb35ffa0fb6004278104513bdcdd9c05eb39988` with the head's release of 2026-12-07 (checked on
2026-12-08 against `llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q4_0 IN OUT
Q4_0`, b12977, which gave the same hash), and `7930a8cbf4f2f007cd7bbff9837f894d88b7b4aed0775b003d6774cfbf4ff96f`
with the release before it ([drafting.md](drafting.md#the-drafting-head-of-2026-12-07-7-to-14-more-written-where-the-text-is-drawn-2026-12-08), "The drafting head of 2026-12-07").

```
$E make experts-iq4nl $MQ4 --against $MQ4E              # 33.1 s
$E make uncensored-iq4nl $MUNC --against $MUNCE         # 49.5 s
```

The first: 911 lines that end `, equal`, 123 of them `q8_0 -> iq4_nl`, then `equal: the header and
tensors 1..911 of 911, 21723963232 bytes compared`. The second: 882 lines that end `, equal`, 120 of
them `q8_0 -> iq4_nl`, 192 `bf16 -> q8_0` and `[43/882] blk.1.ple_conv1d.weight bf16 -> f16, equal`,
then `equal: the header and tensors 1..882 of 882, 42971934272 bytes compared`. Each fit in one job of
180 s, so the gate needed no `--tensors`; ranges were compared too (1..40, 100..160 and 5..7), all
equal.

The two big files were then written whole into `$OUT` and hashed (Node's `crypto`, which takes 9.5 s
and 18.3 s for them):

| Recipe | Command's time | SHA-256 of the written file | Bytes |
|---|---|---|---|
| `experts-iq4nl` | 33.0 s | `216a378946c5bd49c14f0da25df02e9c0d517d7b6b2e49779d7366453b8ad145` | 21,723,963,232 |
| `uncensored-iq4nl` | 49.2 s | `2272e6c6eff61aaab005379e8b380002aa876e73b1a5b20cb8548f32aebbb602` | 42,971,934,272 |

These are the SHA-256 that `app/models/catalog.mjs` gives the two files.

### The CPU's three paths

IQ4_NL is computed with AVX-512, AVX2 or plain code, the best this CPU has (`engine/src/simd.rs`;
`KEYHOLE_SIMD=avx2` or `scalar` takes a lower one). Each path computes the 16 trial scales of a block
with the same f32 operations in the same order, so all three give the same bits:

```
                    $E make experts-iq4nl $MQ4 --against $MQ4E --tensors 1..40    # 1.675 s, again 1.668 s (AVX-512)
KEYHOLE_SIMD=avx2   $E make experts-iq4nl $MQ4 --against $MQ4E --tensors 1..40    # 1.956 s, again 1.952 s
KEYHOLE_SIMD=scalar $E make experts-iq4nl $MQ4 --against $MQ4E --tensors 1..40    # 17.7 s
```

All three print `equal: the header and tensors 1..40 of 911, 2091578464 bytes compared` (six expert
tensors, 50 million blocks). The input was in the OS's cache (the AVX-512 and AVX2 runs back to back,
twice; the plain one right after another run of the range), so the times are the CPU's. A first AVX2
run straight after the whole uncensored comparison took 2.58 s, part of its input read from the drive.
The unit test `the_vector_paths_give_the_plain_paths_bits` checks the same on 200,000 blocks of several
kinds, NaNs, infinities and subnormals among them.

### How long a make takes

| Recipe | Reads | Writes | Whole make | Whole `--against` |
|---|---|---|---|---|
| `head-q4` | 2,006,805,984 | 1,069,870,560 | 0.85 s | 1.07 s |
| `experts-iq4nl` | 38,232,743,776 (the first file) | 21,723,963,232 | 33.0 s | 33.1 s |
| `uncensored-iq4nl` | 59,402,710,592 | 42,971,934,272 | 49.2 s | 49.5 s |

The CPU sets the pace: IQ4_NL ran at about 30 million blocks a second on 16 threads, the same in the
whole `experts-iq4nl` (1.03 billion blocks in 33 s) as on tensors 100..160 (75.5 million blocks in
2.48 s); with `--threads 4` that range took 5.9 s from the cache. By the paths' times above, a make on
the AVX2 path would take about 1.2 times as long and on the plain path about 10 times as long (some
5.5 minutes for `experts-iq4nl`): an estimate from this CPU, which runs AVX-512 at half width, not a
measurement on a CPU without AVX-512. For comparison,
llama-quantize took 434 s for the uncensored file's second step on this PC (its log,
`models/Qwen4-35B-A3B-Uncensored-GGUF/quantize.log`), and the two steps about 9 minutes.

### The source's check and the errors

Before anything is written, IN must be the recipe's source: its GGUF version, its tensor count, the
type each converted tensor must have, the number of tensors each conversion takes, its split keys
(the experts' first file of two, the others one file), and a fingerprint of its tensors' names,
shapes and types in order. Otherwise make stops with a message such as `make: IN is not
Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf, which experts-iq4nl makes
Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf from: it holds 32 tensors, not 911`, exit
status 1. Thirteen wrong calls were run (`make` with no words, an unknown recipe, a missing IN, no
OUT, `--tensors` without `--against`, two ranges out of bounds, OUT in a missing folder, OUT the same
as IN, the wrong source, `--threads 0`, an unknown flag, a REF of another file): each said what was
wrong, with exit status 1, and none left an OUT behind. A make that fails part way removes OUT; a file
already at OUT loses
its name before OUT is written, so that a hard link to IN keeps IN's bytes (unit test
`a_failure_part_way_leaves_no_out`).

### What was not checked

- The AVX2 and plain paths ran on this PC's CPU (AMD Zen 4) with `KEYHOLE_SIMD`, not on a CPU that
  lacks AVX-512.
- b12977's source was not read: the ports are of tag b12675, and every block of the three files came
  out equal, so the two builds round these files the same. Other files, or weights that are NaN or
  infinite, were not compared with llama.cpp's output.
- IN's key-value pairs are not part of the source's check: a source with other settings would give a
  file with another SHA-256, which the app's own check of the made file finds.
- The second file of the experts' model is not made by `make` (it holds the same bytes as `$MQ4`'s
  second file) and was not checked here.
- Memory was not measured. By design make holds at most eight buffers of 64 MiB, whatever the
  tensor's size (the uncensored file's `per_layer_token_embd` is 21.8 GB and is copied a piece at a
  time).

## Downloaded models

**Status:** the model files the engine runs, each with its Hub repository, revision, sizes and SHA-256, as the app's catalog (`app/models/catalog.mjs`) records them, and the files made on this PC from them with how they are made; then the licenses read. The catalog is the list the app downloads from and checks each file against; this page is the same list as a reader needs it, with the downloads of the first weeks (some for models the engine no longer runs) at the end. A "not used yet" in a table is as of the day it was written. Numbers of the day: [../docs/benchmarks.md](../docs/benchmarks.md).

The engine runs two families: Qwen4-35B-A3B (with an uncensored copy) and Qwen3.8-Flash-Next. Files are anonymous `hf download`s (no account token sent) or the app's own downloads from `https://huggingface.co/REPO/resolve/REVISION/PATH`; the app checks every shard's size and SHA-256 against the catalog. Everything lives in `./models` on the PC's Fanxiang S790 2 TB NVMe.

### Qwen4-35B-A3B

Flash-Next's architecture smaller: 40 layers of 256 experts, 35 billion weights ([docs/qwen4-35b.md](../docs/qwen4-35b.md)). Repository `unsloth/Qwen4-35B-A3B-GGUF`, revision `85a51187d937d87d799be9a10fa30732ee31432c`; every file is one name of two parts (`-00001-of-00002.gguf`, `-00002-of-00002.gguf`), in the folder of its name in the repository (`Q8_0/`, `UD-Q4_K_M/`, ...). A second part that is the n-gram table alone is the same bytes in several files (a hard link here: the SHA-256 repeats in the table).

| File | Part 1: bytes, SHA-256 | Part 2: bytes, SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-Q8_0` (every matrix Q8_0) | 38,232,743,776, `f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8` | 21,760,487,616, `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `Qwen4-35B-A3B-UD-Q5_K_M` | 27,017,822,816, `413a0f1842e227860408ab126e40f484a9651b46710dc0d08f4383e8c5112d6e` | 15,360,344,256, `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| `Qwen4-35B-A3B-UD-Q4_K_M` | 23,664,328,800, `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-IQ4_XS` | 20,516,282,464, `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-Q4_K_XL` | 24,719,106,144, `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-Q5_K_XL` | 27,838,636,640, `763bd7a23d043d632ed6b98554fd29d9dfd9d2e89634c6bb805ddf1a3a4c954a` | 15,360,344,256, `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| `Qwen4-35B-A3B-UD-Q6_K_XL` | 30,450,999,392, `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` | 21,760,487,616, `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

Three more of its files, under 4 bits, from the same repository at revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`, each second part UD-IQ4_XS's ([results/files.md](#the-files-with-packings-under-4-bits-2026-12-20), "The files with packings under 4 bits"):

| File | Part 1: bytes, SHA-256 | Part 2: bytes, SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q3_K_XL` | 19,360,743,520, `8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-Q2_K_XL` | 16,161,538,144, `f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-UD-IQ2_XXS` | 11,876,524,128, `a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b` | 11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

What each file packs its experts in, and how each reads and speeds: [results/files.md](#unsloths-gguf-files-of-qwen4-35b-a3b-on-the-engine-the-gate-the-distance-from-the-8-bit-file-the-speeds) ([docs/quants.md](../docs/quants.md)). The two extras, from the repository at the first revision:

| Extra | Path | Bytes | SHA-256 |
|---|---|---|---|
| the drafting head, `mtp-Qwen4-35B-A3B-Q8_0.gguf` (its release of 2026-12-07, at the revision `252c8a4`; the release before it was `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89`: [drafting.md](drafting.md#the-drafting-head-of-2026-12-07-7-to-14-more-written-where-the-text-is-drawn-2026-12-08), "The drafting head of 2026-12-07") | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2,006,805,984 | `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6` |
| the vision file, `mmproj-F16.gguf` | `mmproj-F16.gguf` | 899,283,200 | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` |

**Made on this PC** (not downloaded; `llama-quantize` is a tool of llama.cpp, build b12977 here, which Keyhole does not include):

| File | Bytes | How |
|---|---|---|
| `Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf`, the 8-bit file with its routed experts in IQ4_NL | 21,723,963,232; SHA-256 `216a378946c5bd49c14f0da25df02e9c0d517d7b6b2e49779d7366453b8ad145`; its second part is the 8-bit file's, 21,760,487,616 | `llama-quantize --allow-requantize --keep-split --tensor-type ffn_gate_exps=iq4_nl --tensor-type ffn_up_exps=iq4_nl --tensor-type ffn_down_exps=iq4_nl Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Qwen4-35B-A3B-Q8_0-experts-IQ4_NL Q8_0 16`, 445 s the first time (about 7 minutes) ([results/archive/writing-history.md](archive/writing-history.md#the-experts-in-4-bits-and-what-a-pass-needs-98-to-120-toks-2026-12-04), "The experts in 4 bits"; [docs/qwen4-35b.md](../docs/qwen4-35b.md), section 9) |
| `mtp-Qwen4-35B-A3B-Q4_0.gguf`, the head in 4 bits | 1,069,870,560 | `llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q4_0 mtp-Qwen4-35B-A3B-Q8_0.gguf mtp-Qwen4-35B-A3B-Q4_0.gguf Q4_0 16`, about 3 seconds |

### Qwen4-35B-A3B-GSQ-RCO

ISTA-DASLab's files of the same model in 2.75 to 4.5 bits a weight ([results/files.md](#the-files-with-packings-under-4-bits-2026-12-20), "The files with packings under 4 bits"). Repository `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, revision `38e9fe264223145a2c0b52e77d569da0a1161e9f`, license tag `apache-2.0`. A build is one file at the repository's root, `Qwen4-35B-A3B-GSQ-RCO-NAME-00001-of-00002.gguf`; its second part is the n-gram table the repository keeps once for every build, `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21,760,487,616 bytes, `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`), which is the stock 8-bit file's second part byte for byte and is put, or linked, in `models/Qwen4-35B-A3B-GSQ-RCO-GGUF/` under the build's name with `-00002-of-00002`. The repository's table in BF16 (`ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, 40.96 GB by its card) is not downloaded: the engine does not read it. The drafting head and the vision file are the stock model's.

| File | Part 1: bytes, SHA-256 |
|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` | 20,924,383,520, `1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374` |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL` | 18,772,705,568, `4e2eb154f46317735a9d6ab93e6dc20526b648d2e3840ce6e8e543e8dbd735ad` |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K` | 16,614,736,160, `9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5` |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS` | 14,460,526,880, `34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` | 16,613,949,728, `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` | 15,537,914,144, `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| `Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL` | 14,462,927,136, `a8b4b6a39d44fb17547b1fecf2882d59cd9b49de3c2c67ac666c2cbccfc28de8` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S` | 13,386,391,840, `d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11` |

### Qwen4-35B-A3B-Uncensored

OpenUncensored's edit of the model: a refusal direction taken out of the weights that write to the residual stream in layers 8 to 33 ([docs/qwen4-35b.md](../docs/qwen4-35b.md), section 10). Repository `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`, revision `81a0b3d826fcfb27cdc3a04ee91df94218a451d7` (downloaded 2026-12-04). It uses the stock model's drafting head and vision file.

| File | Bytes | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-Uncensored-Q8_0.gguf` (experts and projections Q8_0, the mixers and `ssm_beta_alpha` BF16, the n-gram table in the same file) | 59,402,710,592 | `5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f` |

**Made on this PC:** `Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf`, 42,971,934,272 bytes, SHA-256 `2272e6c6eff61aaab005379e8b380002aa876e73b1a5b20cb8548f32aebbb602`: `lab/gguf_retype.py` writes the small tensors the download has in BF16 as the stock file has them (193 of 882 tensors), then `llama-quantize` puts the experts in IQ4_NL; about 9 minutes in all (the 90 s and 434 s of [results/files.md](#an-uncensored-copy-in-the-4-bit-experts-layout-1385-and-1399-toks-2026-12-04), "An uncensored copy"). The two commands are in [docs/qwen4-35b.md](../docs/qwen4-35b.md), section 10.

### Qwen3.8-Flash-Next

Repository `ggml-org/Qwen3.8-Flash-Next-GGUF`, revision `a3e717e66206086bffa2be26abbbf22e84e93f36` (written `a3e717e66206` in the records). Downloaded 2026-11-25 and 2026-11-27; every local file's size equals the size the Hub lists.

| File | Bytes | SHA-256 | What for |
|---|---|---|---|
| `Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf` | 10,945,568 | `fff211678a8e954f8872998f549728653e3e4a285af2cee9c1d2e4017cc488f7` | metadata, tokenizer, chat template |
| `Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf` | 102,037,963,584 | `cda8655e452be8307cc4035a6aabe9c6e000ad0be5d6a9281f79d7573cd41a96` | the 1056 tensors: experts in IQ4_NL, the rest Q8_0, the n-gram table Q4_0 |
| `Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf` | 10,945,568 | `f4ad75b0b71b50c63359a3f3a36b4886e74a8ed464eb7d1f6c5680c742825f2e` | the 8-bit file's metadata: the 4-bit file's first part but for `general.file_type` |
| `Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf` | 162,613,871,424 | `f83d260b401e8ae5e64bd1ed5b9ec5017521e0804364bac844dbeae244fc8c64` | its 1056 tensors: the 4-bit file's, with every IQ4_NL tensor in Q8_0 ([results/files.md](#qwen38-flash-next-from-its-8-bit-file)) |
| `mtp-Qwen3.8-Flash-Next-Q4_0.gguf` | 2,199,652,640 | `a27ac69780379db307a1aabbd9ab1aaf8e9df935c0609d505629dc60455a22de` | the drafting head |
| `mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` | 616,703,104 | `b2e9b5e4a44c107f8867e67dbf09b607fd99ae33c1a97a60a6720aeb252a9dad` | the vision encoder |

Also fetched, not in the catalog:

| Repo | Revision | File | Bytes | What for |
|------|----------|------|-------|----------|
| ggml-org/Qwen3.8-Flash-Next-GGUF | main on 2026-11-25, not pinned | `dflash-Qwen3.8-Flash-Next-Q4_0.gguf` | 350,635,552 | the DFlash 2 draft model, measured once and not pursued |
| unsloth/Qwen4-35B-A3B-GGUF | `3260a77d6f04` | `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (SHA-256 `6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca`) | 240,357,440 | Qwen4-35B-A3B's DFlash 2 draft model (a conversion of `RadixArk/Qwen4-35B-A3B-Dflash2`, Apache 2.0), measured once against the drafting head in llama.cpp and not pursued ([archive/drafting-history.md](archive/drafting-history.md#the-dflash-2-draft-model-of-2026-12-09-against-the-drafting-head-fewer-tokens-a-pass-at-every-depth-2026-12-11-not-built)) |
| ggml-org/Qwen3.8-Flash-Next-GGUF | `a3e717e66206` | 51 byte ranges of the 8-bit file (its table's first 128 KiB and the 50 runs of the 100 always-used tensors) | 378,232,832 | fetched once by `lab/qfixed8.py --fetch`, which writes the side file of `KEYHOLE_FIXED8`, `Qwen3.8-Flash-Next-fixed-Q8_0.gguf`: 378,108,576 bytes, SHA-256 `63337a727792a2d1bc2a5aa950f2aeb0be87a861461a548b92b1e5cfda42541b`, byte for byte what the script copies out of the whole file ([results/files.md](#mixing-qwen38-flash-nexts-4-bit-and-8-bit-files)) |
| nazeshinjite/Qwen3.8-Flash-Next-Abliterated-LoRA | dee8e0177e4e61efdaa3fb7128c40d6ab7a085d4 | `HUIHUI-V2-Qwen3.8-Flash-Next-LoRA-F32.gguf` | 2,299,936 | a LoRA adapter (rank 1, 96 pairs in F32), the one `KEYHOLE_LORA` was checked with ([results/files.md](#a-lora-adapter-merged-at-the-load-keyhole_lora)); SHA-256 `349022ca699f47205837b45f99e8a372077c0a1428920603d00b3b80bb31ee0f`; license tag "other" (`qwen-community-1.0`) |

```
hf download ggml-org/Qwen3.8-Flash-Next-GGUF mmproj-Qwen3.8-Flash-Next-Q8_0.gguf mtp-Qwen3.8-Flash-Next-Q4_0.gguf Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf --local-dir models/Qwen3.8-Flash-Next-GGUF
```

Also fetched for reading, not for running: llama.cpp's source at the tag of the build on disk
(`tools/llama.cpp/src-b12675`, 235 MB, `git clone --depth 1 --branch b12675`), and the transformers
modelling file for this architecture with its configuration (`tools/qwen4exp-ref/`, 144 KB). No new
llama.cpp build was needed for Flash-Next: b12675 runs the architecture; Qwen4-35B-A3B's
pre-tokenizer needed a later one (b12977, [results/archive/vs-llamacpp-history.md](archive/vs-llamacpp-history.md#on-llamacpp), "On llama.cpp").

### Removed

The files of models the engine no longer runs (gpt-oss-20b and gpt-oss-120b, Ornith-1.5-122B and
Ornith-1.5-35B-A3B, Qwen3.8-27B and its drafting head, and OLMoE-1B-7B with the WikiText-2 evaluation
set the first studies used) were downloaded between 2026-11-24 and 2026-11-28 and are not in the
catalog. Their records, with the commands that name those downloads, are in
[archive/](archive/README.md), and the earlier version of this page is in the repository's history.

### Licenses and cards, as read (2026-11-27)

What each page said on that day, for `NOTICE` and `CREDITS.md`. The model pages were read as web pages
(their license tag and the sentences quoted); the license files were downloaded. The licenses of the
removed models' files, read on the same days, are in this file's history; Qwen4-35B-A3B's and its
uncensored copy's were not read for this page.

| What | Page | What it says |
|---|---|---|
| Qwen3.8-Flash-Next | `huggingface.co/Qwen/Qwen3.8-Flash-Next` (a gated repository) | license tag `qwen-community-1.0`; its `LICENSE` file is titled "Qwen Community License 1.0", "Copyright (c) 2026 Qwen"; the card's citation names the authors "Qwen Team", institution "Alibaba Group" |
| its GGUF files | `huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF` | license tag "other"; "This model is automatically converted using https://github.com/ggml-org/convert"; "Includes a Q8_0 mmproj for the vision encoder, MTP sidecars (Q8_0 / Q4_0) and a DFlash2 draft sidecar (BF16 / Q8_0 / Q4_0) for speculative decoding"; source models: Qwen's and `incoai/Qwen3.8-Flash-Next-DFlash2` |
| the DFlash 2 draft model | `huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2` | license tag `apache-2.0`; by Inco AI; "It is not a standalone language model: it runs inside a speculative decoding server and drafts tokens for the target model to verify"; cites the DFlash paper of Chen, Liang and Liu |
| the LoRA adapter (read 2026-11-28, from the card downloaded with it) | `huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-Abliterated-LoRA` | license `other`, `license_name: qwen-community-1.0` |
| Pillow | `raw.githubusercontent.com/python-pillow/Pillow/main/LICENSE` (1,457 bytes, SHA-256 `15181e7363dca9aed78b79bebebc7fde7f1814b8bd311ea3b87ae8ccadfc185b`) | "Like PIL, Pillow is licensed under the open source MIT-CMU License"; copyright Secret Labs AB, Fredrik Lundh and contributors, Jeffrey 'Alex' Clark and contributors |
| Unicode's data | `www.unicode.org/license.txt` (1,995 bytes, SHA-256 `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96`) | "UNICODE LICENSE V3"; "Copyright © 1991-2026 Unicode, Inc." |
| Qwen4-35B-A3B's GSQ-RCO files (read 2026-12-20, from the card downloaded with them) | `huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | license `apache-2.0`; `base_model: Qwen/Qwen4-35B-A3B`, `base_model_relation: quantized`; "We mainly recommend **Q3_K** for a good balance between speed and quality"; "We recommend the BF16 table, the precision of the checkpoint: all results in this card were measured with it. If the 41 GB download or the disk space is a problem, download the Q8_0 table (21.76 GB) instead" |
| the Apache License 2.0 | `www.apache.org/licenses/LICENSE-2.0.txt` (SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`) | this repository's `LICENSE`, unchanged |

Not read: poppler's own license (its repository's page refused the request, its mirror's file is gone, and
the README of the Windows build states none: "This repository does not build Poppler"); the license text of
the Qwen Community License beyond its title and first lines.

The check file of the gate (`verify ... model-check-qwen.bin`), which the lab writes from the model, is
90,955,088 bytes on that PC.

## A LoRA adapter merged at the load (`KEYHOLE_LORA`)

**Status:** A LoRA adapter merged into the weights as the model loads (`KEYHOLE_LORA`, 2026-11-28): what it merges and refuses, its gate, its distance from the model without it, and its cost. The gate holds with the adapter and nothing changes with it unset; what the adapter does to the model's answers was not tested ("Not tested"). Numbers of the day: [../docs/benchmarks.md](../docs/benchmarks.md).

2026-11-28. `KEYHOLE_LORA=FILE` names one LoRA adapter in llama.cpp's GGUF format for adapters, and the engine
merges it into the tensors it names as Qwen3.8-Flash-Next loads: W' = W + (alpha / rank) · B·A, put back into each
tensor's own packing as ggml rounds, so that the load leaves every tensor its bytes, its kernels and its room in
VRAM and only its weights change (`engine/src/lora.rs`). One adapter a start; no switch between requests, no second
adapter, no scale of one's own. This record says what it merges and refuses, its gate, and what it costs.

`MAIN`, `C`, `E`, `PYCPU`, `MFLASH`, `MQ8`, `WARMQ` as in `results/README.md`; and

```
A=$MAIN/models/lora/Qwen3.8-Flash-Next-Abliterated-LoRA/HUIHUI-V2-Qwen3.8-Flash-Next-LoRA-F32.gguf   # the adapter (below)
F8=$C/qwen-fixed8/Qwen3.8-Flash-Next-fixed-Q8_0.gguf                                                  # KEYHOLE_FIXED8's file
W=$C/qwen-engine/warm-wiki-300.bin                                                                    # the gate's warm-up
L=$C/qwen-lora                                                                                        # this record's files
```

### In short

1. **The gate holds with the adapter.** Against the lab's 32-bit reference of the model with the lab's own merge of
   the same adapter: all 2,208 picks the same, KL 3.7e-9, the same top token at 46 of 46, the hash
   `e9f28ab299af01f7` with 3,255 experts in VRAM, a token at a time and as one batch of 46.
2. **The engine's merged tensors are the lab's.** The lab's merged bytes, taken in by `KEYHOLE_FIXED8` in place of
   the merge, give the same hash: `e9f28ab299af01f7` on the 4-bit file, `64126888008857da` on the 8-bit file
   (1,723 experts in VRAM), and with `KEYHOLE_FIXED8`'s own file beside the adapter `300f589e406c9770` both ways.
3. **Unset, nothing changes**: the 4-bit file's gate gives `f6619eb5c28cdb77`, all 2,208 picks, KL 1.3e-9.
4. **The same speed**: a short code reply never waiting, 42.63 tok/s without and 42.38 with it, the GPU's part up to
   the picks 10.00 and 10.01 ms a token; the merge adds 2.1 s to a load of 22 to 26 s.
5. **The distance is of the size the adapter's card gives.** Exact, on the two kept replies: the same most likely
   token at 240 and 238 of 249 positions, KL 2.70e-2 (code) and 1.09e-2 (prose) from the model without it, where a
   run without it is 249 of 249 and 6.3e-12 from its kept run. The card: KLD 0.040 and 93.7% on WikiText-2.
6. `cargo test`: 123 passed, the four new ones the merge, the rounding and each refusal on small adapters made in
   the test. `servecheck` with the adapter set: 27 of 27, as without (it reads no weights).

### The adapter

| | |
|---|---|
| Repository | `nazeshinjite/Qwen3.8-Flash-Next-Abliterated-LoRA`, revision `dee8e0177e4e61efdaa3fb7128c40d6ab7a085d4` |
| File | `HUIHUI-V2-Qwen3.8-Flash-Next-LoRA-F32.gguf`, 2,299,936 bytes, SHA-256 `349022ca699f47205837b45f99e8a372077c0a1428920603d00b3b80bb31ee0f` |
| License | tag "other", `qwen-community-1.0` |
| Header | `general.architecture = qwen4exp`, `general.type = adapter`, `adapter.type = lora`, `adapter.lora.alpha = 1.0` |
| Tensors | 192 in F32, rank 1: the pairs (`.lora_a` [cols, 1], `.lora_b` [1, 2560]) of `blk.N.ffn_down_shexp.weight` in 48 layers, `blk.N.ssm_out.weight` in 36 and `blk.N.attn_output.weight` in 12 |

Its 96 tensors are Q8_0 in both of the model's files ([640, 2560] and [6144, 2560]), the same bytes in each, and
none is a routed expert's. Its card gives, measured by its author with llama-perplexity on a Q5_K_XL file of the
model, 64 × 512 tokens: a KLD of 0.040 from the base on WikiText-2 with the same top token at 93.7%, and 0.038 and
93.7% on the base model's own chat answers. What the adapter does to the model's answers is not this record's
matter: only the merge is.

### What is merged, and what is refused

The merge follows llama.cpp b12675 as its source reads (`src/llama-adapter.cpp`, `src/llama-graph.cpp`,
`ggml/src/ggml-quants.c`, `ggml/src/ggml-impl.h`): the pairs by the suffixes `.lora_a` and `.lora_b`; W [cols, rows],
A [cols, rank] and B [rank, rows], innermost first; the scale alpha / rank, with rank B's first dimension, or 1 where
the file gives no alpha; weight k of row i gains scale · Σ_j B[j, i] · A[k, j], the sum in the order of j, then the
scale, then the add, in f32. A Q8_0 tensor is read as ggml reads it (the f16 scale times each code) and written as
`quantize_row_q8_0_ref` writes it: a block's d = amax / 127, its codes `roundf(x * id)` with id = 1 / d in f32 (x
times the inverse, not x / d), and d stored by the conversion to f16 that rounds to the nearest, ties to even.

The model's tensors but the experts, by packing, in the two files (`lab/gguf_bytes.py`'s `header`), and what the
merge does with each:

| packing | tensors (each layer's unless named) | merged? |
|---|---|---|
| Q8_0, both files | `attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out`, `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`, `hc_attn_down_inject`, `hc_attn_up`, `output` | yes, requantized |
| Q8_0, both files | `token_embd` | refused: the CPU reads it row by row from the file |
| IQ4_NL in the 4-bit file, Q8_0 in the 8-bit file | `hc_ffn_down_inject`, `hc_ffn_up`, `ple_key`, `ple_value`, `output_hc_down`, `output_hc_up` | in Q8_0 yes (the 8-bit file, or the 4-bit file with `KEYHOLE_FIXED8`); in IQ4_NL refused: ggml's IQ4_NL search would repack whole blocks |
| F32, two dimensions | `ffn_gate_inp` (the router), `ssm_conv1d` | yes, without rounding (a router merged is no longer all bf16 values, so it loads in f32) |
| F16 | `ple_conv1d` | yes, to the nearest f16 |
| BF16 | `indexer.q_proj`, `indexer.k_proj` | yes, to the nearest bf16 |
| Q4_0 | `per_layer_token_embd` | refused: the CPU's table |
| F32, one dimension | the norms, `ssm_a`, `ssm_dt.bias`, `ffn_gate_inp_shexp` | refused by their shape |

Refused too, each with one line before the load: a file that is not a GGUF, or not a LoRA adapter (`general.type`
and `adapter.type`); an adapter for another architecture; a tensor of the file that is not half of a pair, or half
of a pair alone; a pair for a tensor the model does not have, or for a routed expert's; A and B that do not fit the
tensor; A or B in a packing other than F32, F16 or BF16; a tensor that `KEYHOLE_IQ4` reads from its copies; and any
adapter with gpt-oss. llama.cpp skips an adapter's `_norm.weight` vectors; the engine refuses them, so that what it
does not merge is never left out unsaid. After the load it checks that every pair was merged.

With `KEYHOLE_FIXED8`, a tensor both name is the side file's, with the adapter merged into it (`cargo test`'s
`lora_merges_into_the_side_files_tensor`). The adapter of this record names none of the side file's tensors.

What the real adapter exercises is the Q8_0 merge alone: the F32, F16 and BF16 ones, ranks above 1 and an alpha
other than the rank are in `cargo test` only (`lora_merges_as_llama_cpp_applies_an_adapter`: rank 2, alpha 4, a Q8_0
and an F32 tensor; `lora_rounds_as_ggml_does`).

### The two halves of one tensor

llama.cpp's converter writes two matmuls on one input as one tensor, [a | b], a's rows and then b's
(`conversion/qwen4exp.py`, `_SHARED_INPUT_MERGES`): `attn_qkv_gate` from `attn_qkv` and `attn_gate`, `ssm_beta_alpha`
from `ssm_beta` and `ssm_alpha`, `hc_attn_down_inject` and `hc_ffn_down_inject` from their `down` and `inject`. An
adapter is trained on the two and names them apart, and llama.cpp b12675 looks an adapter's name up among the model's
tensors as it stands (`src/llama-adapter.cpp`: "does not exist in base model"), so such an adapter fits no file that
holds the one tensor. The engine merges each pair into its half's rows: the first half from row 0, the second up to
the last row. Two halves must have the tensor's rows between them, and a "half" as long as the tensor is refused. In
this model's file the first 10,240 rows of `attn_qkv_gate` are q, k and v and the last 6,144 the gate, as the engine
and the lab read them (`lab/qwen4.py`, `linear_attention`).

One adapter of rank 32 and alpha 32 with 300 pairs (qkv and gate apart in the 36 linear-attention layers, `ssm_out`,
the 12 attention layers' q, k, v and output, and the shared expert's three in all 48) was refused before ("names
blk.0.attn_gate.weight, which this model does not have") and loads now: "264 tensors merged ...: rank 32, scale 1
(alpha 32), in 1.9 s", the model loaded in 20.3 s, the code prompt read at 145.51 tok/s and 40 tokens written at 45.86
(`KEYHOLE_LORA=ADAPTER $E run $MFLASH $WARMQ engine/fixtures/qwen-code-prompt.bin --tokens 40 --ctx 32768 --batch 1024
--ram-gb 24 --no-wait 0`).

The merge of that adapter had taken 131.5 s of a load of 151.5, a weight at a time on one core. It runs on every core
now, a row's sums as `rank` passes over its weights: the same f32 steps for each weight, so the same bytes. The same 40
tokens were written before and after, the gate's hash below is `e9f28ab299af01f7` as before, and the unit tests hold
their bytes (`cargo test lora`: 5, one of them the halves; 149 in all).

Not tested: this adapter's output against a reference (the lab's merge, `lab/qlora.py`, does not know the halves, and
llama.cpp refuses the adapter on this file); the three other pairs of halves on a real adapter; what the adapter does
to the model's answers. One run each. No control was run.

### Not tested

- The F32, F16 and BF16 merges, ranks above 1 and an alpha other than the rank on the real model: only in
  `cargo test`, on small adapters made there.
- The drafting head with the adapter (`qwen-exact`): not run. The head's own file is not merged, so its drafts are
  of the model without the adapter, and the model checks each.
- Never waiting's distance with the adapter; a session of Claude Code or of the chat window with it; pictures with
  it. `servecheck` reads the model's header only, so its 27 of 27 says nothing of the weights.
- What the adapter does to the model's answers: no task was run, and no prompt was written to probe its behaviour.
- No control was run.

## Swift-Qwen4-35B-A3B against the stock model

### The files

```
E inspect $M/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf --mtp default
E inspect $M/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp default
```

```
Swift-Qwen4-35B-A3B-IQ4_XS: the engine runs it (qwen4exp, 32.03 GB)
  packings: {"BF16":24,"F16":1,"F32":335,"IQ4_NL":1,"IQ4_XS":80,"Q4_K":40,"Q5_K":48,"Q6_K":81,"Q8_0":302}
  n-gram table: in the model's file, .../Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf (IQ4_NL)
  drafting head: default, .../Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf (Q4_0)
Qwen4-35B-A3B-UD-IQ4_XS: the engine runs it (qwen4exp, 32.03 GB)
  packings: {"BF16":24,"F16":1,"F32":335,"IQ4_NL":1,"IQ4_XS":80,"Q4_K":40,"Q5_K":48,"Q6_K":81,"Q8_0":302}
  n-gram table: in the model's file, .../Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf (IQ4_NL)
  drafting head: default, .../Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf (Q4_0)
```

With `--vision $M/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf --json` the first gives `"ok":true`, `"family":"Qwen4-35B-A3B"`
and `"vision":{"fits":true}`. The SHA-256 of Swift's two files are those of `app/models/catalog.mjs` (first file
`5789d454...`, checked when it was downloaded); the second's, `419b9385...`, is the one the catalog has for UD-IQ4_XS's
second file. Swift's first file is 20,516,282,336 bytes, unsloth's 20,516,282,464.

### The headers

The first 12 MB of each first file, which hold its header (it ends at about 11.0 MB), from both repositories at their
revisions, and each compared with `lab/gguf_compare.py`:

```
R=13978aa0c053a7fc10fd10b8e68daf6bb4627f10   # ukisai/Swift-Qwen4-35B-A3B-GGUF
U=85a51187d937d87d799be9a10fa30732ee31432c   # unsloth/Qwen4-35B-A3B-GGUF, the catalog's
curl -sS -L -r 0-12582911 -o swift-Q5_K_M.bin \
    https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/$R/Q5_K_M/Swift-Qwen4-35B-A3B-Q5_K_M-00001-of-00002.gguf
curl -sS -L -r 0-12582911 -o unsloth-UD-Q5_K_M.bin \
    https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$U/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
python -I lab/gguf_compare.py compare swift-Q5_K_M.bin unsloth-UD-Q5_K_M.bin
```

and the same for Q8_0 (unsloth's `Q8_0/`), Q4_K_M, Q4_K_XL, Q5_K_XL and Q6_K_XL (unsloth's `UD-...`). Every request was
answered 206 with 12,582,912 bytes, and unsloth's six were the same bytes as the first 12 MB of the files of the catalog
on this PC (`cmp`). The IQ4_XS files are both on this PC: their first 32 MB were compared (`head -c 33554432`). In every
pair the status was 0, and the line `tensors: every name, type and shape the same`:

| Swift's file | unsloth's | Its header ends at, unsloth's at | The table's order | The tensors' data, each, bytes | First file, Swift's less unsloth's |
|---|---|---|---|---:|---:|
| IQ4_XS | UD-IQ4_XS | 11,006,432; 11,006,560 | another; no tensor at the same offset | 20,505,275,904 | -128 |
| Q8_0 | Q8_0 | 11,006,432; 11,006,304 | the same; all 911 at the same offset | 38,221,737,472 | +128 |
| Q5_K_M | UD-Q5_K_M | 11,006,432; 11,006,560 | another; none | 27,006,816,256 | -128 |
| Q4_K_M | UD-Q4_K_M | 11,006,432; 11,006,560 | another; none | 23,653,322,240 | -128 |
| Q4_K_XL | UD-Q4_K_XL | 11,006,432; 11,006,560 | another; none | 24,708,099,584 | -128 |
| Q5_K_XL | UD-Q5_K_XL | 11,006,432; 11,006,560 | another; none | 27,827,630,080 | -128 |
| Q6_K_XL | UD-Q6_K_XL | 11,006,432; 11,006,560 | another; none | 30,439,992,832 | -128 |

(The data's bytes: each file's size in the repository's tree less the end of its header.) The packings, the same in each
pair: IQ4_XS 24 BF16, 1 F16, 335 F32, 80 IQ4_XS, 40 Q4_K, 48 Q5_K, 81 Q6_K, 302 Q8_0; Q8_0 22 BF16, 1 F16, 335 F32, 553
Q8_0; Q5_K_M 24 BF16, 1 F16, 335 F32, 81 Q5_K, 87 Q6_K, 383 Q8_0; Q4_K_M 24 BF16, 1 F16, 335 F32, 16 IQ4_XS, 48 Q4_K, 66
Q5_K, 8 Q6_K, 413 Q8_0; Q4_K_XL 24 BF16, 1 F16, 335 F32, 1 IQ4_NL, 48 Q4_K, 65 Q5_K, 25 Q6_K, 412 Q8_0; Q5_K_XL 24 BF16,
1 F16, 335 F32, 64 Q5_K, 74 Q6_K, 413 Q8_0; Q6_K_XL 24 BF16, 1 F16, 335 F32, 120 Q6_K, 431 Q8_0. Every file holds the 30
tensors of a drafting layer (block 40), as unsloth's do.

The settings that differ, the same five in the six files of unsloth's UD recipes: `general.name` (Swift's `Src`,
unsloth's `Qwen4-35B-A3B`), `general.quantized_by` and `general.repo_url` (unsloth's alone), `general.tags` (another list
of one), and `quantize.imatrix.file` (`imatrix_unsloth.gguf` against `Qwen4-35B-A3B-GGUF/imatrix_unsloth.gguf`). In the
8-bit file, the first four, and an importance matrix that Swift's names and unsloth's does not
(`quantize.imatrix.file`, `.dataset` `unsloth_calibration_Qwen4-35B-A3B.txt`, `.entries_count` 632, `.chunks_count`
93), which Q8_0 does not use. The other settings are the same values.

The second files were not read: their SHA-256 in Swift's tree are those the catalog has for unsloth's second files
of the same packing (`419b9385...` for IQ4_XS, Q4_K_M and Q4_K_XL, `93667399...` for Q5_K_M and Q5_K_XL, `537fac73...`
for Q6_K_XL and Q8_0).

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### A LoRA adapter on the 4-bit-experts file (2026-12-04)

`UnderTides/Qwen4-35B-A3B-Heretic-LoRA` at revision `5890aaed`, its file
`Qwen4-35B-A3B-Heretic-LoRA-f16.gguf` (2,101,024 bytes, SHA-256 `1a57b0cc…5664da4`): llama.cpp's
adapter format, architecture `qwen4exp`, rank 3, alpha 3, F16; 80 pairs on layers 0 to 39, for
`attn_output` (10), `ssm_out` (30) and `ffn_down_shexp` (40). None is a routed expert's, so every pair
merges into a tensor the GPU holds in Q8_0.

```
MODEL=Qwen4-35B-A3B-Q8_0-experts-IQ4_NL HEAD=mtp-Qwen4-35B-A3B-Q4_0.gguf RAM=16 CTX=32768 GREEDY=1 \
  run.sh heretic-q4 code 200 KEYHOLE_LORA=models/Qwen4-35B-A3B-Heretic-LoRA/Qwen4-35B-A3B-Heretic-LoRA-f16.gguf \
  KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1
KEYHOLE_LORA: 80 tensors merged from ...: rank 3, scale 1 (alpha 3), in 0.2 s
loaded in 10.8 s: 5212 experts in VRAM, room for 8979 in RAM (locked)
written: 200 tokens in 1.5 s = 132.58 tok/s
```

One run, the code prompt, the most likely token: as fast as without the adapter. Not checked: what it
changes in the replies, and how many of the head's drafts are kept over a session with it.

### An uncensored copy in the 4-bit-experts layout: 138.5 and 139.9 tok/s (2026-12-04)

OpenUncensored's `Qwen4-35B-A3B-Uncensored-Q8_0.gguf` (revision `81a0b3d8`, 59,402,710,592 bytes, SHA-256
`5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f`, as its page gives it and as computed
here in 130 s), made into the layout of `qwen4-35b-q4` by the two commands of
[docs/qwen4-35b.md](../docs/qwen4-35b.md), section 10: `lab/gguf_retype.py` retyped 193 of 882
tensors in 90 s, and `llama-quantize` (b12977) put the 120 expert tensors (40 layers of three; the
file has no drafting block) in IQ4_NL in 434 s. Its quantization summary: 56,330.73 MiB (8.51 bits a
weight) to 40,970.73 MiB (6.19).

| file | bytes | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf` | 42,971,934,272 | `2272e6c6eff61aaab005379e8b380002aa876e73b1a5b20cb8548f32aebbb602` |

**Against the stock file in the same layout**, tensor by tensor (the stock file's two parts against
this one; a script that reads both headers and compares each tensor's bytes, 43 s): the 882 tensors
all have the stock file's names, shapes and types (the stock file has 30 more, the drafting block
`blk.40.*`). 793 are the stock file's bytes. The ones that are not:

| tensor | layers that differ | identical |
|---|---|---|
| `attn_output.weight` | 6: 11, 15, 19, 23, 27, 31 (the attention layers of 8 to 33) | 4 |
| `ssm_out.weight` | 20, in 8 to 33 (the linear attention's layers there) | 10 |
| `ffn_down_shexp.weight` | 26: 8 to 33 | 14 |
| `ffn_down_exps.weight` | 26: 8 to 33 | 14 |
| `ssm_a` | 11, from 0 to 36 | 19 |

The first four are the edit as its maker describes it: every weight that writes to the residual
stream in layers 8 to 33, and no other. The routed experts' gate and up matrices, which the edit
leaves alone, came out of `llama-quantize` as the stock file's IQ4_NL bytes in all 40 layers. `ssm_a`
(32 values a layer, F32) differs by one unit in the last place in one to three of its values in 11
layers: a rounding of the converter that made the copy, a relative difference under 1.1e-7.

**Speed**, the code prompt, the most likely token, 600 tokens, back to back in one sitting (the
command of this page's other 4-bit runs: `--ctx 65536 --ram-gb 16 --batch 1024 --head mtp-Qwen4-35B-A3B-Q4_0.gguf`,
`KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0`):

| file | loaded | experts in VRAM | prompt | written | the head's drafts kept |
|---|---|---|---|---|---|
| uncensored | 14.9 s | 5,207 | 518.9 tok/s | 138.48 tok/s | 310 of 346, 2.07 tokens a pass |
| stock | 10.9 s | 5,210 | 519.4 tok/s | 129.37 tok/s | 307 of 351, 2.05 tokens a pass |
| uncensored again | 10.2 s | 5,207 | 530.8 tok/s | 139.93 tok/s | 310 of 346, 2.07 tokens a pass |

The two runs of the uncensored file wrote the same 600 tokens. Its reply is another one than the
stock file's from the seventh token on, so the difference in speed is the replies', not the files':
the two files cost the same a token. The stock model's head keeps as many of its drafts on the edited
model as on the stock one. Not checked: refusals (the maker's figures are not repeated here), the
copy's quality on any benchmark, a session in the app.

## Qwen3.8-Flash-Next from its 8-bit file

**Status:** The model run from its 8-bit file (2026-11-27): what the engine needed, its gate, its memory and speed, and how far the 4-bit file's output is from it on two kept replies. [files.md](#mixing-qwen38-flash-nexts-4-bit-and-8-bit-files) goes on from here and traces that distance to the always-used tensors. Numbers of the day: [../docs/benchmarks.md](../docs/benchmarks.md).

2026-11-27. The engine runs ggml-org's file of Qwen3.8-Flash-Next whose experts are in 4 bits
(IQ4_NL). The same repository has a file of the same model with them in 8 bits (Q8_0). Whether
the 4 bits cost the model anything was never measured: there was no other file to compare with.
This record says what differs between the two files, what the engine needed to run the second one
exactly, its gate, what memory holds of it, how fast exact mode writes with it, and how far the
4-bit file's output is from the 8-bit file's on the two kept replies.

`MAIN`, `C`, `E`, `PYCPU`, `MFLASH`, `WARMQ` as in `results/README.md`; and

```
MQ8=$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf   # 162.6 GB in two shards; name either
```

### In short

1. **The 8-bit file is the 4-bit file with every IQ4_NL tensor in Q8_0**: the experts and five
   small tensors. Everything else is the same, the n-gram table's Q4_0 included. It is 162.6 GB,
   and an expert takes 5,222,400 bytes where the 4-bit file's takes 2,764,800.
2. **The engine runs it exactly.** Against the lab's 32-bit reference on this file, the gate's 46
   tokens give all 2,208 picks the same and a KL of 1.0e-9. The hash is `c275fb8359f772a7`,
   with 1,723 experts in VRAM, a token at a time and as one batch alike. The 4-bit file's gates
   give their values of record on the same build.
3. **Exact mode on it writes at about half the 4-bit file's speed**, measured in the same hour:
   the kept code reply at 11.3 tok/s for 21.6, the prose reply at 9.4 for 19.0, and the code
   prompt read at 87 tok/s for 132. The drive decides that. VRAM and RAM hold about half as
   many experts, so a written token reads 57 to 70 experts of 5.2 MB from the SSD, where the
   4-bit file reads 20 to 22 of 2.8 MB. In the chat window the replies came at 7.5 to 8.6 tok/s.
4. **The 4-bit file's output is further from the 8-bit file's than any of the engine's modes is
   from the 4-bit file's own exact output.** On the kept code reply the most likely token is the
   same at 234 of 249 positions, with a KL of 8.0e-2; on the prose reply at 226 of 249, with
   3.7e-2. Never waiting is 1.5e-2 and 2.7e-2 from the 4-bit exact output on the same two
   replies. Most of the differing positions are not near ties. What this costs in answers was
   not measured.
5. **`qwen-q8` starts it** (`chat.sh`, the launch window, the Keyhole app): exact, without the
   head, with the vision file.

### The two files

Both first shards are 10,945,568 bytes of settings, tokenizer and chat template and hold no
tensor; their 67 keys are the same but for `general.file_type` (7, Q8_0, against 25, IQ4_NL). The
second shards hold the same 1,056 tensors in the same order, with these types:

| tensors | the 4-bit file | the 8-bit file |
|---|---|---|
| the routed experts' gate, up and down (`blk.N.ffn_*_exps`, 144 tensors) | IQ4_NL, 67.95 GB: 2,764,800 bytes an expert | Q8_0, 128.35 GB: 5,222,400 bytes an expert |
| the second mixer's `hc_ffn_down_inject` and `hc_ffn_up` (48 each), the output mixer's `output_hc_down` and `output_hc_up`, the n-gram layer's `ple_key` and `ple_value` | IQ4_NL, 0.200 GB | Q8_0, 0.378 GB |
| the n-gram table `per_layer_token_embd` | Q4_0, 28.80 GB | Q4_0, the same |
| every other tensor (the projections, the shared experts, the embedding and the output matrix in Q8_0; norms and routers in F32; the indexer in BF16) | 5.09 GB | the same |

How that is known without reading the 8-bit file's tensors: laid out as GGUF lays out data (each
tensor at a multiple of 32 bytes after the same header), the 4-bit file's table with every IQ4_NL
tensor in Q8_0 and every other tensor as it is comes to 162,613,866,816 bytes. The 8-bit shard is
162,613,871,424: 4,608 bytes more, the same 4,608 by which the 4-bit shard (102,037,963,584)
exceeds its own table read the same way (102,037,958,976). With the n-gram table in Q8_0 as well
the total would be 188.2 GB. So the fixed weights in VRAM are 0.18 GB more, and an expert is 1.89
times the bytes.

## Files in llama.cpp's newer form (2026-12-25)

Since 15 December 2026 (commit 70c67e1c, "gguf : always write all tensor dimensions") llama.cpp's own writer, the one of `llama-quantize` and
`llama-gguf-split`, stores four dimensions for every tensor, a 1 for each that the tensor does not have. Before, it stored the tensor's own
alone, as its Python scripts still do. None of the model files on the reference PC is in the newer form (their headers read: no tensor whose last
stored dimension is 1, but for the adapters of rank 1); a file of Qwen4-35B-A3B quantized or split since then is.

The engine's checks hold a tensor's shape against one, two or three numbers, so release 0.1.27 refuses such a file. The header's reader now leaves
out the ones after a tensor's last dimension where four are stored (`engine/src/gguf.rs`, `shape`); fewer than four stay as they are, since an
adapter of rank 1 has a matrix stored as [columns, 1].

Checked on copies of UD-IQ4_XS's two files, the 4-bit drafting head and the picture file, written again in the newer form by `lab/fourdims.py`
(`N`: their folder, laid out as `models`; RX 7900 GRE):

```
python -I lab/fourdims.py models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf N/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf   # and the other three
# release 0.1.27: engine inspect N/.../Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
#   the engine would stop ... a qwen4exp of another shape (token_embd.weight is [2048, 248320, 1, 1])
$E verify N/.../Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin --vram-gb 9 --ram-gb 3 --still --ways 1,8,16,46
#   routing: all 1840 picks of 8 experts are the same; hash to ccedd55e2892fec9, four times: the gate's
KEYHOLE_MMA_FROM=16 $E verify (the same) --batch 46 --long 1       # 8f8134b1e8640777, the gate's
$E vision N/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf $C/qwen-vision/images/ocr.png OUT.bin      # the same bytes as from the file as it is
$E run N/... $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 200 --ctx 32768 --vram-gb 10 --ram-gb 12 --still --head N/.../mtp-Qwen4-35B-A3B-Q4_0.gguf --save OUT
#   the same logits at all 200 tokens, to the bit, as from the files as they are (66 passes, 157 drafts, 134 kept in both)
```

A first try with `--vram-gb 11` had other last bits, and so had two runs of one and the same file: VRAM had room for 6,185 to 6,192 of the 6,455 experts
asked for, and the engine says at such a load that "no two such runs give the same bits". Not checked: a file made by llama.cpp itself in the newer
form (none of Qwen4-35B-A3B was at hand; the copies' headers are laid out as its writer's code has them), and Flash-Next's files.

## Other people's model files: --ple, repacking, --mtp

What was run for [docs/custom-models.md](../docs/custom-models.md) on 2026-12-13, on the RX 9070 XT PC (Ryzen 9 5900X,
32 GB; [cards.md](cards.md#a-second-pc-rx-9070-xt-rdna4-and-ryzen-9-5900x-no-avx-512)), branch `feat/custom-models-ple-mtp`, first on its base 4dce70b and again after
it was rebased on 0eed395. `E0` is the base's engine, `E1` the branch's, `M` `models/Qwen4-35B-A3B-UD-GGUF`, `F`
`engine/fixtures`.

### What holds today

- Without the new flags the branch loads unsloth's UD-IQ4_XS as the base does, to the bit, and with `--ple` naming the
  file the table is in anyway, to the bit too.
- `engine inspect` read the headers of the Fable-5 distill's Q8_0, Q6_K, Q4_K_M and IQ4_XS files and of both published tables
  (fetched as their first 16 MiB, the rest of each file left empty), and said what the load does with them.
- The Fable-5 Q4_K_M file, loaded whole with UD-IQ4_XS's second file as its table, writes the same 512 tokens with the
  stock head drafting and without it: 73.17 against 56.04 tok/s on the rebased branch, 50.54 against 28.16 on its base
  before (below; one pair each, with other programs' VRAM and RAM not the same).
- On `rig.json`'s PC the catalog's files keep their gates' hashes and load with nothing repacked, UD-Q5_K_M follows a run
  kept before the branch at KL 0.00e0, and OpenUncensored's 8-bit file, which had never started, runs with 151 tensors
  repacked ("On the reference PC").
- Not measured: the Q8_0 file loaded and run, any Fable output against llama.cpp's, and the Q4_K_M pair repeated in one
  job. The commands are in "Not yet run".

### Not yet run

The Q8_0 file loaded and its drafts with and without a head, alternated in one rig job; `Q8` is the file:

```
KEYHOLE_HEAD_LIST=65536 KEYHOLE_SURE=0.5 KEYHOLE_DEEP=0.9 KEYHOLE_FEW=1 KEYHOLE_HALVES=0 \
$E1 run Q8 $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ple T --ctx 32768 --ram-gb 16 --tokens 512 --mtp default --draft 8
$E1 run Q8 $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ple T --ctx 32768 --ram-gb 16 --tokens 512 --no-mtp
```

and the same with `--mtp models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf` in place of its own head layer, which
`--mtp default` takes. Each pair's `written:` lines must match (the head drafts, the model decides); the head's line says
drafts made and kept.
