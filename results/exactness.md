# Exactness: the gates, and what keeps the bits

How it is known that the engine computes the model, and what can move a bit. The commands and hashes of today: `node check.mjs gates`, [gates.json](../engine/fixtures/gates.json) and [CONTRIBUTING.md](../CONTRIBUTING.md#the-gates).

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/exactness-history.md).

- Each model file is held against the lab's reference of its own weights in 32 bits: every pick of an expert the same, a KL of about 1e-9 ([unsloth's files](#the-gate), [those under 4 bits](files.md#the-files-with-packings-under-4-bits-2026-12-20)). The reference is `lab/qwen4.py`, on the CPU ([how](#the-files-the-gate-reads)).
- A hash pins one PC's runs to each other, with one driver: a batch gives a step's bits, a build those of the build before. The hash of another number of experts in VRAM is another, with the same picks ([why](writing.md#a-written-pass-on-the-cpu-on-the-gpu-and-in-the-apps-window-2026-12-22)).
- The language of the kernels promises no bits: that they stay is this driver's compiler on this card, held by the hashes alone ([what moved one](#what-the-documentation-says-of-what-this-work-leans-on)).
- A piece of a prompt of 512 positions or more has last bits of its own: its gate is the picks and the KL.
- On an RX 9070 XT under Linux a step and a batch of 9 to 46 give two hashes, every pick the same ([there](cards.md#what-holds)).
- Older sections give the hashes of AMD's driver before 2026-12-17 (`f6619eb5c28cdb77` for `16771c64595339a2`, `c01cb1a95f03ab1d` for `e93550f604997915`).

## unsloth's GGUF files of Qwen4-35B-A3B on the engine: the gate, the distance from the 8-bit file, the speeds

### The decoders against the lab and against the 8-bit file

The two new packings, Q5_K and IQ4_XS, are decode steps on the K-quant kernels' skeletons
(`engine/src/kquants.rs`, `kquant_kernels.rs`) and numpy transliterations of ggml-quants.c in
`lab/kquants.py`; Q5_1 (the 5-bit file's n-gram rows) is `cpu::q5_1_row` and a branch of
`lab/qwen4.py`'s `decode`. Each weight is ggml's f32 value, exactly.

```
$PYCPU -I lab/kquants.py fixture $MU4 $CQ/q4km/fixture.bin          # and $MUX $CQ/iq4xs/fixture.bin
KEYHOLE_KQ_FIXTURE=$CQ/q4km/fixture.bin cargo test --release --offline --manifest-path engine/Cargo.toml kquant -- --nocapture
$PYCPU -I lab/qquants.py $MU4 $MQ4                                   # and $MU5, $MUX
```

- **Against the lab, to the bit**: the fixtures' real rows of every packing (UD-Q4_K_M: 10
  matrices, 384 rows; UD-IQ4_XS: 10, 336), the engine's weights the lab's bits; the CPU's fast
  kernel its scalar reference's bits; the GPU's step product within 1e-5 of the CPU's and of the
  lab's f64 product. The CPU's product is 0.7e-8 to 2.4e-8 of its row's sum of |w x| from the f64
  one, for each packing alike. `fixture.bin`: 2,685,852 bytes, `229a8c63...`; and 2,240,124,
  `d73ac11b...`.
- **Against the 8-bit file's weights** (`lab/qquants.py`, a reading of the same weights through
  Q8_0's decoder, which is not theirs): each tensor decoded from either file is the same matrix
  within the coarser packing's rounding, |a - b| / |b|: Q6_K 0.019 to 0.028, Q5_K 0.037 to 0.042,
  Q5_1 0.038, Q4_K 0.076 to 0.080, IQ4_XS 0.085 to 0.086, IQ4_NL 0.076, BF16 0.005. The largest block of 32
  is at most 0.45 of its row's size off, 0.16 of its own; a misread scale or code bit would put
  whole blocks far off. Left out of the blocks: 11 of the embedding's 512 rows compared, the
  reserved tokens at the vocabulary's end, some 1e-6 a weight, where Q5_K's fp16 d rounds to 0.

### The gate

The lab's reference over each file's own weights, the 46-token prose prompt of Flash-Next's gate
(a rig job each: 71, 93 and 69 s), then the engine against it:

```
$PYCPU -I lab/qwen4.py run $MU4 engine/fixtures/qwen-ref-prose-tokens.json STATE 160
$PYCPU -I lab/qwen4.py model-check STATE $CQ/q4km/model-check-prose.bin            # and q5km, iq4xs
$E verify $MU4 $C4/warm-wiki-300.bin $CQ/q4km/model-check-prose.bin --vram-gb 9 --still [--batch N]
$PYCPU -I lab/qwen4.py expert-check $MU4 $CQ/q4km/expert-check-L.bin L 7           # L = 5, 20, 35
$E check $MU4 $CQ/q4km/expert-check-L.bin
```

| file in `$CQ` | bytes | SHA-256 |
|---|---|---|
| `q4km/model-check-prose.bin` | 75,867,088 | `f3dbf976cbc4179ed7672d02533e21ac84c2370d312cee0d5ebf888a2bbb348c` |
| `q5km/model-check-prose.bin` | 75,867,088 | `772ca04e81943215cb85f611659f783f499f6842d159191b67afbd060cc3996e` |
| `iq4xs/model-check-prose.bin` | 75,867,088 | `e37470bcb2ddeb3faef6cace10a9c1200b7fbf1a65667083ee27235fa936a0dd` |
| `q4km/expert-check-5.bin`, `-20`, `-35` | 16,392 each | `3c6627c7...`, `fe8425bf...`, `b3fe2e62...` |

On one build, with `main` at `1a36efd` (the runs with experts moving also after the change of "A
pass's moves" below, which nothing else here reaches):

| check | result | hash |
|---|---|---|
| UD-Q4_K_M, a step at a time and `--batch 46` (on an earlier build also 3 and 8) | all 1,840 picks of 8 the lab's; the same most likely token at 46 of 46; KL −6.7e-10; h′ within 1.2e-5 of its size; 3,909 experts in VRAM | `60a33d67c58763ac` |
| the same without `--still` (88 experts moved) | the same picks, tokens and KL; h′ within 3.1e-6 | `21dc5e3f7572de96`; since the moves arrive late (2026-12-06, `results/writing.md`) 306 experts move and the hash is `1473da52e9df4fdb`, the same picks and KL; `KEYHOLE_LATE=0` gives the line as it was |
| `--batch 46 --long 1 --scratch-from 1` (every expert on the GPU by expert, RAM's through the scratch) | the same picks, tokens and KL; h′ within 5.1e-6 | `df8e07a8ebf5956c`; the same command on UD-Q4_K_XL `c09200d20c5c058d` and on UD-IQ4_XS `891f4e9347a00485` (2026-12-06, all picks the lab's) |
| UD-Q5_K_M, a step and `--batch 46` (on an earlier build also 4) | all 1,840 picks; 46 of 46; KL −2.2e-10; h′ within 3.0e-5 | `bca5f6ec7b18dfa3` |
| UD-IQ4_XS, a step and `--batch 46` (on an earlier build also 4) | all 1,840 picks; 46 of 46; KL −1.0e-9; h′ within 1.9e-6; 5,281 experts in VRAM | `ccedd55e2892fec9` |
| one expert of UD-Q4_K_M on the CPU: layers 5 (IQ4_XS, Q5_K), 20 (Q4_K, Q5_K), 35 (Q5_K, Q6_K) | 7.15e-7, 7.71e-7, 7.86e-7 of the largest output from the lab's | |

Exact with the drafting head (its 4-bit copy, the speed runs below) and never waiting
(`--no-wait 0`, with the head: 131.74 tok/s on the code prompt on an earlier build, nothing stood in
for, as VRAM and RAM hold every expert) load and write.

**h′ against the lab.** On UD-Q4_K_M and UD-Q5_K_M a step's h′ is up to 1.2e-5 and 3.0e-5 of its
size from the lab's, at token 41 and layer 30, where the 8-bit file's and the IQ4_NL-experts
file's are 1.6e-6 and 1.7e-6 and UD-IQ4_XS's 1.9e-6. It falls to 3.1e-6 with the experts moving
(more of them on the GPU) and is 5.1e-6 with all of them on the GPU. The CPU's products are no
further from the f64 product for Q5_K than for the other packings (above), so this was not
explained; the picks, the tokens and the KL are the lab's.

**The files the engine ran before**, the same build (with experts moving after that change too):
Flash-Next's `verify` `f6619eb5c28cdb77` a
step and as a batch of 46, `17824bbef4fa73ec` with experts moving, the budget of 8
`0887f49479e0968f`, `back` "the same bits at 9 of 9 rows" `2ccb92608d152a86`; Qwen4-35B-A3B's 8-bit
file `c01cb1a95f03ab1d` a step and as a batch, `29eeef05169b0f04` moving; its IQ4_NL-experts file
`7b1ae35bde8da98a`. The unit tests: 152 passed; with each fixture the 13 named `kquant`;
`kbench rewrites`: "the same bits"; `lab/qwen4.py selfcheck` passes.

### Ten low-bit packings against ggml's own decoders (2026-12-20)

The lab decodes ten more of ggml's packings, those of the two- and three-bit files of Qwen4-35B-A3B:
Q2_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S (`lab/kquants.py`, numpy in
float32, each function following ggml-quants.c line by line). They are held to ggml's own C code, not
to a second reading of it: `lab/ggml_rows.c` is linked with llama.cpp's ggml-quants.c, compiled
unchanged, and turns packed blocks into floats with ggml's `dequantize_row_*` functions. Every weight
compared, on random blocks and on real rows of thirteen model files, has the same 32-bit pattern from
both. Nothing here ran the engine or the GPU; the engine's decoders of these packings are not part of
this section, and `engine/src/kquant_grids.rs` (below) was not compiled when it was written.

```
G=$C/ggml/cd2112da                          # llama.cpp's files at commit cd2112da81ab533ee19315bb1dc94c128f368a44
H=$C/ggml/ggml_rows                         # ggml's decoders as a program (lab/ggml_rows.c)
R=$MAIN/models/Qwen4-35B-A3B-GSQ-RCO-GGUF
```

**The source.** llama.cpp at commit `cd2112da81ab533ee19315bb1dc94c128f368a44`: `ggml/src/ggml-quants.c`
(238,282 bytes, SHA-256 `dcaf2b907467d7a1...`), `ggml/src/ggml-common.h` (136,206 bytes, `ff5e1db99778d9d4...`),
and the headers ggml-quants.c includes (`ggml/src/ggml-quants.h`, `ggml/src/ggml-impl.h`,
`ggml/src/ggml-cpu/ggml-cpu-impl.h`, `ggml/include/ggml.h`, `gguf.h`, `ggml-cpu.h`, `ggml-backend.h`,
`ggml-alloc.h`), each fetched from
`https://raw.githubusercontent.com/ggml-org/llama.cpp/cd2112da81ab533ee19315bb1dc94c128f368a44/PATH` to
`$G/PATH`, with its `LICENSE`. At this commit `ggml.h` numbers Q2_0 42: a block of 64 weights (`QK2_0`)
in 18 bytes, an fp16 `d` and 16 bytes of 2-bit codes, weight j = (code j - 1) d, code j in bits
2 (j % 4) of byte j / 4; so its levels are -d, 0, d and 2d. `lab/kquants.py`'s `BLOCK` gives bytes of
256 weights for every packing, Q2_0's four blocks included.

**The harness.** Built with gcc 15.2.0 (Ubuntu 15.2.0-16ubuntu1) in WSL's Ubuntu, on x86-64:

```
bash lab/ggml_rows.sh $G $H        # in WSL, $G and $H as their /mnt/c/... paths
$H list                            # 14 types: number, name, weights and bytes a block
```

The flags are `-std=c11 -O2 -ffp-contract=off -fno-strict-aliasing`, without `-ffast-math` and
without `-march`, so float arithmetic is SSE's, in float (`FLT_EVAL_METHOD` 0), subnormals kept.
`-fno-strict-aliasing` because the IQ1_M decoder reads its `uint8_t` scales through a `uint16_t`
pointer. The four functions of ggml.c that ggml-quants.c's quantizers call (`ggml_abort`,
`ggml_row_size`, `ggml_type_size`, `ggml_type_name`) are stubs that stop the program; no decoder
calls them. ggml-quants.c compiled without a warning under `-Wall -Wno-unused-function`.

Whether fused multiply-add could change a result: of these decoders only Q2_K's, Q4_K's and Q5_K's
have a product followed by an addition (`dl * q - ml`); the others multiply alone, or add before they
multiply (IQ1_S and IQ1_M: `dl * (grid[j] + delta)`). It cannot change any of them, because every
product in every one of these decoders is exact in float: an fp16 `d` has at most 11 significant
bits, and the integer scales, codes and grid values it meets add at most 12 more (Q6_K and IQ4_XS),
within float's 24; nothing comes near float's subnormals or its largest values.
So `fma(a, b, c)` rounds the same sum that `a * b + c` rounds once. Measured: three other builds,
`bash lab/ggml_rows.sh $G OUT EXTRA` with `EXTRA` `-O0`, `-mfma -ffp-contract=fast` (objdump shows
8 fused multiply-add instructions in each of `dequantize_row_q2_K`, `_q4_K` and `_q5_K`; the harness
has none) and `-std=gnu11 -march=x86-64-v3` (after `-ffp-contract=off`, so nothing fused), each run
as `against-ggml OUT` on all thirteen files of the table below, gave the same bits as the lab on
every random block and every real row there (76 lines of 0 differing weights each). `-ffp-contract=off` stays, so that the build is the C code as
written whatever a decoder holds.

**The tables.** The IQ packings' lookup tables are never typed by hand:

```
$PYCPU -I lab/make_grids.py $G/ggml/src/ggml-common.h      # writes lab/kquant_grids.py and engine/src/kquant_grids.rs
```

It takes `iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid`, `iq3s_grid`, `iq1s_grid`,
`ksigns_iq2xs` and `kmask_iq2xs` from between ggml-common.h's `GGML_TABLE_BEGIN` and
`GGML_TABLE_END`, checks each count against its declared size (`NGRID_IQ1S` is 2048) and each value
against its type, and `IQ1S_DELTA` and `IQ1M_DELTA` (`0.125f` both). Run again, it wrote the same
bytes. FNV-1a (64 bits) of each table's values as little-endian bytes, pinned in the Rust file's test
`the_tables_are_ggmls` and in `lab/kquants.py`'s `GRID_HASHES`:

| table | values | FNV-1a |
|---|---|---|
| `iq2xxs_grid` | 256 `uint64_t` | `0xbb4ee025b5ac6e8e` |
| `iq2xs_grid` | 512 `uint64_t` | `0xc9b1ee61e79909bd` |
| `iq2s_grid` | 1,024 `uint64_t` | `0x123edd38a3b62b90` |
| `iq3xxs_grid` | 256 `uint32_t` | `0xdfa5dc83d6a155d5` |
| `iq3s_grid` | 512 `uint32_t` | `0xfa37020c25b44829` |
| `iq1s_grid` | 2,048 `uint64_t` | `0x6703ed863501ae2e` |
| `ksigns_iq2xs` | 128 `uint8_t` | `0xf19ba8f8c3292ba5` |
| `kmask_iq2xs` | 8 `uint8_t` | `0x0af7003a53c25e16` |

**The decoders by hand.** `$PYCPU -I lab/kquants.py selfcheck` (numpy 2.5.5): "ggml-common.h's tables
have their hashes; Q4_K, Q5_K, Q6_K, IQ4_XS, Q2_0, Q2_K, Q3_K, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S,
IQ1_S and IQ1_M blocks decode as their bits say". Each new packing has a block made by hand (grid
indices, signs, scales and codes chosen, packed as the block's layout says) and each of its weights
written out from that layout and the tables, apart from the decoder.

**Against ggml.**

```
$PYCPU -I lab/kquants.py against-ggml $H MODEL [MODEL ...]
```

- **Random blocks**, first, of each of the 14 packings the lab decodes: 16,384 blocks of 256 weights
  (Q2_0: 65,536 of 64), 4,194,304 weights a packing, every byte drawn uniformly from 0 to 255
  (numpy's `default_rng(20261220 + type number)`), then each fp16 scale made finite: where its five
  exponent bits were all ones, its bit 14 was cleared (exponent 0b01111), the other fifteen bits as
  drawn. IQ1_M's scale is the top nibbles of its four `uint16_t` scales, so there its exponent is bits
  4 to 6 of byte 55 and bits 6 and 7 of byte 53, and bit 6 of byte 55 is the one cleared. Every
  packing: 0 weights differ. The blocks look up every entry of every table, by the decoders' own
  index formulas (the command counts them): `iq3s_grid` 512 of 512, `iq3xxs_grid` 256 of 256,
  `iq2xxs_grid` 256, `iq2xs_grid` 512, `iq2s_grid` 1,024, `iq1s_grid` 2,048 (from IQ1_S's blocks and
  again from IQ1_M's), `ksigns_iq2xs` 128 of 128; every lookup reads all of an entry's bytes and all 8
  of `kmask_iq2xs`.
- **Real rows**, then, of each packing the lab decodes among each file's routed experts
  (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`): 128 rows, the packing's tensors in turn by
  layer with a random expert and row of each (`default_rng(type number)`), and one whole expert of
  each kind (gate, up, down) the packing has, from the middle of its tensors of that kind by layer,
  expert (37 layer + 11) mod 256. A gate's or up's expert is 512 rows of 2,048; a down's, 2,048 rows
  of 512.

| file | packing | its tensors (layers) | rows: 128 sampled, then whole experts | weights | differ |
|---|---|---|---|---|---|
| UD-IQ4_XS | Q4_K | 40 (40) | 2,176 (whole: down) | 1,114,112 | 0 |
| UD-IQ4_XS | Q5_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| UD-IQ4_XS | IQ4_XS | 80 (40) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| UD-Q6_K_XL | Q6_K | 120 (40) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-Q3_K | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-Q3_K | Q5_K | 2 (1) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-Q3_K | Q2_0 | 5 (3) | 3,200 (whole: gate, up, down) | 3,369,472 | 0 |
| GSQ-RCO-Q3_K | Q2_K | 42 (21) | 3,200 (whole: gate, up, down) | 3,367,936 | 0 |
| GSQ-RCO-Q3_K | Q3_K | 71 (34) | 3,200 (whole: gate, up, down) | 3,317,248 | 0 |
| UD-Q3_K_XL | Q4_K | 43 (41) | 3,200 (whole: gate, up, down) | 3,218,944 | 0 |
| UD-Q3_K_XL | IQ4_XS | 32 (16) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| UD-Q3_K_XL | IQ3_S | 48 (24) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ2_S | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-IQ2_S | IQ3_S | 30 (20) | 3,200 (whole: gate, up, down) | 3,300,352 | 0 |
| GSQ-RCO-IQ2_S | IQ3_XXS | 2 (2) | 2,176 (whole: down) | 1,114,112 | 0 |
| GSQ-RCO-IQ2_S | IQ2_XXS | 33 (18) | 3,200 (whole: gate, up, down) | 3,389,440 | 0 |
| GSQ-RCO-IQ2_S | IQ2_XS | 28 (17) | 3,200 (whole: gate, up, down) | 3,335,680 | 0 |
| GSQ-RCO-IQ2_S | IQ2_S | 15 (11) | 3,200 (whole: gate, up, down) | 3,288,064 | 0 |
| GSQ-RCO-IQ2_S | IQ1_S | 6 (3) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ2_S | IQ1_M | 6 (3) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-Q3_K_XXS | Q4_K | 4 (2) | 3,200 (whole: gate, up, down) | 3,309,568 | 0 |
| GSQ-RCO-Q3_K_XXS | Q2_0 | 24 (11) | 3,200 (whole: gate, up, down) | 3,389,440 | 0 |
| GSQ-RCO-Q3_K_XXS | Q2_K | 87 (36) | 3,200 (whole: gate, up, down) | 3,337,216 | 0 |
| GSQ-RCO-Q3_K_XXS | Q3_K | 8 (6) | 3,200 (whole: gate, up, down) | 3,260,416 | 0 |
| UD-Q2_K_XL | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| UD-Q2_K_XL | IQ4_XS | 16 (16) | 2,176 (whole: down) | 1,114,112 | 0 |
| UD-Q2_K_XL | IQ3_S | 24 (24) | 2,176 (whole: down) | 1,114,112 | 0 |
| UD-Q2_K_XL | IQ3_XXS | 80 (40) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| UD-IQ2_XXS | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| UD-IQ2_XXS | IQ3_XXS | 8 (8) | 2,176 (whole: down) | 1,114,112 | 0 |
| UD-IQ2_XXS | IQ2_XXS | 48 (24) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| UD-IQ2_XXS | IQ2_XS | 40 (32) | 3,200 (whole: gate, up, down) | 3,284,992 | 0 |
| UD-IQ2_XXS | IQ2_S | 24 (16) | 3,200 (whole: gate, up, down) | 3,334,144 | 0 |
| GSQ-RCO-Q3_K_XL | Q4_K | 6 (4) | 3,200 (whole: gate, up, down) | 3,275,776 | 0 |
| GSQ-RCO-Q3_K_XL | IQ4_XS | 39 (26) | 3,200 (whole: gate, up, down) | 3,275,776 | 0 |
| GSQ-RCO-Q3_K_XL | Q2_K | 8 (4) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-Q3_K_XL | Q3_K | 70 (33) | 3,200 (whole: gate, up, down) | 3,375,616 | 0 |
| GSQ-RCO-Q4_K_S | Q4_K | 22 (15) | 3,200 (whole: gate, up, down) | 3,280,384 | 0 |
| GSQ-RCO-Q4_K_S | IQ4_XS | 91 (37) | 3,200 (whole: gate, up, down) | 3,346,432 | 0 |
| GSQ-RCO-Q4_K_S | Q2_K | 2 (1) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-Q4_K_S | Q3_K | 8 (4) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ3_XXS | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-IQ3_XXS | IQ3_S | 66 (31) | 3,200 (whole: gate, up, down) | 3,317,248 | 0 |
| GSQ-RCO-IQ3_XXS | IQ3_XXS | 10 (6) | 3,200 (whole: gate, up, down) | 3,328,000 | 0 |
| GSQ-RCO-IQ3_XXS | IQ2_XXS | 11 (6) | 3,200 (whole: gate, up, down) | 3,389,440 | 0 |
| GSQ-RCO-IQ3_XXS | IQ2_XS | 9 (5) | 3,200 (whole: gate, up, down) | 3,384,832 | 0 |
| GSQ-RCO-IQ3_XXS | IQ2_S | 22 (11) | 3,200 (whole: gate, up, down) | 3,372,544 | 0 |
| GSQ-RCO-IQ3_XXS | IQ1_M | 2 (1) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ3_S | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-IQ3_S | IQ3_S | 91 (39) | 3,200 (whole: gate, up, down) | 3,321,856 | 0 |
| GSQ-RCO-IQ3_S | IQ3_XXS | 16 (9) | 3,200 (whole: gate, up, down) | 3,383,296 | 0 |
| GSQ-RCO-IQ3_S | IQ2_XXS | 4 (2) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ3_S | IQ2_XS | 2 (1) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-IQ3_S | IQ2_S | 5 (3) | 3,200 (whole: gate, up, down) | 3,367,936 | 0 |
| GSQ-RCO-IQ3_S | IQ1_M | 2 (1) | 1,152 (whole: gate, up) | 2,359,296 | 0 |
| GSQ-RCO-Q2_K_XL | Q4_K | 3 (1) | 3,200 (whole: gate, up, down) | 3,341,824 | 0 |
| GSQ-RCO-Q2_K_XL | IQ3_S | 44 (27) | 3,200 (whole: gate, up, down) | 3,298,816 | 0 |
| GSQ-RCO-Q2_K_XL | IQ3_XXS | 5 (4) | 3,200 (whole: gate, up, down) | 3,288,064 | 0 |
| GSQ-RCO-Q2_K_XL | IQ2_XXS | 21 (11) | 3,200 (whole: gate, up, down) | 3,380,224 | 0 |
| GSQ-RCO-Q2_K_XL | IQ2_XS | 19 (10) | 3,200 (whole: gate, up, down) | 3,378,688 | 0 |
| GSQ-RCO-Q2_K_XL | IQ2_S | 28 (16) | 3,200 (whole: gate, up, down) | 3,364,864 | 0 |
| GSQ-RCO-Q2_K_XL | IQ1_S | 3 (2) | 3,200 (whole: gate, up, down) | 3,343,360 | 0 |

Every line: 0 weights differ; every command exited 0. Q6_K is not among the experts of the other
files, so its real rows are the UD-Q6_K_XL file's (unsloth's, of "The XL files"). The files whose
names begin GSQ-RCO are in `$R`, the others in `$U`; their sizes:

| file | bytes |
|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 |
| `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | 30,450,999,392 |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` | 16,614,736,160 |
| `Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf` | 19,360,743,520 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | 13,386,391,840 |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf` | 14,460,526,880 |
| `Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf` | 16,161,538,144 |
| `Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` | 11,876,524,128 |
| `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf` | 18,772,705,568 |
| `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf` | 20,924,383,520 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 16,613,949,728 |
| `Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf` | 14,462,927,136 |

**The fixtures for the engine's tests.** `fixture` writes, of each packing a file holds, the rows it
always wrote (expert 5's first 48 rows and the last expert's last 24 of a gate or up, an expert's last
72 of a down, and a dense matrix's middle 16 and last 8, from the first layer that has one), now for
the new packings too; given the harness, it decodes each matrix with it as well and writes nothing
unless every weight is the same bits. The layout is the one the engine's tests read, unchanged (its
test `real_blocks_of_the_file` stops at the first matrix of a packing its `Kq::of` does not know, so
it takes these files once the engine decodes the new packings): the
UD-Q4_K_M and UD-IQ4_XS files' fixtures written anew are the same bytes as `$CQ/q4km/fixture.bin` and
`$CQ/iq4xs/fixture.bin` (`cmp`), and the GSQ-RCO-Q3_K, UD-Q3_K_XL and GSQ-RCO-IQ2_S fixtures were the
same bytes written from numpy 2.4.4 and from 2.5.5.

```
$PYCPU -I lab/kquants.py fixture $R/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf $CQ/lowbit/GSQ-RCO-Q3_K.kqfix $H
```

| fixture | bytes | SHA-256 | matrices | weights, ggml's bits |
|---|---|---|---|---|
| `$CQ/lowbit/GSQ-RCO-Q3_K.kqfix` | 4,525,372 | `17a418f330e59ea9...` | 18 | 983,040 |
| `$CQ/lowbit/UD-Q3_K_XL.kqfix` | 2,710,280 | `6e8e5a1cc663a9c6...` | 11 | 577,536 |
| `$CQ/lowbit/GSQ-RCO-IQ2_S.kqfix` | 7,040,756 | `92c098a8808bc422...` | 28 | 1,548,288 |
| `$CQ/lowbit/GSQ-RCO-Q3_K_XXS.kqfix` | 3,810,660 | `a4395b5612c557f9...` | 16 | 835,584 |
| `$CQ/lowbit/UD-Q2_K_XL.kqfix` | 2,600,832 | `8405d0c14c49923b...` | 13 | 552,960 |
| `$CQ/lowbit/UD-IQ2_XXS.kqfix` | 4,290,428 | `b95d4d7a4e56d626...` | 18 | 933,888 |
| `$CQ/lowbit/GSQ-RCO-Q3_K_XL.kqfix` | 3,701,080 | `1092278d5e2096c3...` | 15 | 798,720 |
| `$CQ/lowbit/GSQ-RCO-Q4_K_S.kqfix` | 3,535,148 | `b03718d55c8fb356...` | 14 | 761,856 |
| `$CQ/lowbit/GSQ-RCO-IQ3_XXS.kqfix` | 6,821,236 | `ce5a771d0b858265...` | 28 | 1,499,136 |
| `$CQ/lowbit/GSQ-RCO-IQ3_S.kqfix` | 6,741,532 | `6661bc60462d2754...` | 26 | 1,474,560 |
| `$CQ/lowbit/GSQ-RCO-Q2_K_XL.kqfix` | 6,975,072 | `d91727dc90395682...` | 29 | 1,536,000 |

**Found on the way.**
- IQ1_M's decoder takes its shift from `IQ1S_DELTA`, not `IQ1M_DELTA`; both are `0.125f`.
- Q3_K's decoder copies its 12 scale bytes into `uint32_t aux[4]`, shuffles them as words and reads
  the scales back as `int8_t` through the same array; IQ1_M's reads its scales as `uint16_t`. Both
  give these values on a little-endian processor only, and the lab follows them as little-endian.
- The comment over `dequantize_row_iq3_s` says 3.3125 bits a weight; `block_iq3_s` is 110 bytes,
  3.4375, as its own comment says.
- These files hold more packings among their experts than their names say (by their headers):
  block 40's (the drafting layer's) gate, up and down are Q4_K in each of the eleven; GSQ-RCO-Q3_K has
  Q5_K in one layer's gate and up; UD-Q3_K_XL, UD-Q2_K_XL, GSQ-RCO-Q3_K_XL and GSQ-RCO-Q4_K_S have
  IQ4_XS experts. Every packing among their experts is one the lab decodes, and none of them holds a
  dense matrix in any of the ten new packings.

**Not checked.**
- The engine's decoders of these packings, on the CPU or the GPU; `engine/src/kquant_grids.rs` was
  written but not compiled, nor its test run.
- Blocks whose fp16 scale is infinite or a NaN: left out of the random blocks.
- ggml built by another compiler (clang, MSVC) or for another processor (AArch64), or with the
  CPU backend's own decoders (ggml-cpu's vector paths); only the reference functions of ggml-quants.c
  were built. By the argument above, a fused build would give the same bits; it was not run on another
  processor.
- A big-endian processor, on which Q3_K's and IQ1_M's C code reads its scales otherwise.
- Dense matrices in these packings: none of the files has one, so the fixtures' dense rows are of the
  older packings.
- `lab/qwen4.py`, the 32-bit reference, on these files: it takes its decoders and block sizes from
  `lab/kquants.py`, so it should read them, but it was not run.
- The model files' SHA-256 against their source: not checked here; the sizes are those the download
  expected.

## Qwen3.8-Flash-Next: numbers

### The text side: tokens in and out, equal to llama.cpp's

The checks below
(`engine/src/qwen.rs`, `tokenizer.rs`, `server.rs`; fixtures made by `lab/qwenfixture.py`
from llama.cpp b12675). No model of ours runs yet: the proof is token for token.

```
engine tokcheck FN engine/fixtures/qwen-texts.bin                                          (FN: the model's 11 MB first shard)
engine servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin
```

| Check | Result |
|---|---|
| texts cut into tokens as llama.cpp cuts them (code, 25 scripts, emoji, markers in text) | 237 of 237, 39,707 tokens |
| requests with tools and reasoning rendered as llama.cpp renders this model's template | 27 of 27 |
| tests | 40 |
| gpt-oss unchanged: `tokcheck`, `servecheck`, `lab/serve.py all`, the 20b hashes, Claude Code through `code.sh` | 56 of 56, 19 of 19, passes, of record, answers |

- The server picks the chat format from the file's architecture; both APIs are as they
  were above that.
- The reply reader gives llama.cpp's reasoning, text and calls on five real replies of the
  27B sibling, and only whole parameters when a reply is cut anywhere (not repeated).
- **This model's template writes a reply back exactly as the model wrote it**: of five
  replies sent back, the next request kept 71 of 71, 79 of 79, 51 of 51, 25 of 25 and 29
  of 29 tokens (not repeated). gpt-oss's ran about 50 again each turn.
- **And it keeps every turn's reasoning in the context**, where gpt-oss's drops it after
  an answer: the context fills faster. A Claude Code request with one tool is 586 tokens
  here for gpt-oss's 392.
- Where llama.cpp departs from the letter, we follow llama.cpp: no NFC on this
  vocabulary although the file asks for it; `trim` takes ASCII whitespace only; text
  parts are joined with nothing.
- **For Rule 2:** the 27B's own file carries another chat template (the quantizer's), so
  the control on its own file is prompted differently from the big model. A comparison
  on tasks has to give both the same template, or say that it did not.
- llama.cpp could not open the big model while its second shard was missing; the 27B
  has the same vocabulary and served as llama.cpp's tokenizer.
- Not tested: a Qwen model through `engine serve` (there is no forward pass yet), images.

### The indexer: past 2,050 positions the engine attends as the model does

Until this, the engine attended to every earlier position, which is the model only up to
position 2,050. Now every attention layer keeps an indexer key a position and a pooled
key a block of four, and a position that sees more complete blocks than the budget (512
blocks) scores them, keeps the best 512 and attends to those and the tail of its own
block (`docs/qwen4exp.md` section 7). The repeats, 2026-11-25.

The proof uses the lab's own trick: a budget of 8 positions makes the attention sparse on
a prompt of 49 tokens (`--top-k 8` in the lab and in the engine). The check
file was made again from the lab's stored pass (the stored file, byte for byte):

```
python -I lab/qwen4.py model-check C/qwen-ref/qa-k8-exact C/qwen-engine/model-check-qa-k8.bin
$E verify MFLASH C/qwen-engine/warm-wiki-300.bin C/qwen-engine/model-check-qa-k8.bin --vram-gb 9 --top-k 8 [--batch 49 --still]
```

| 49 tokens against the lab's pass with a budget of 8 | picks | KL | hash |
|---|---|---|---|
| one token at a time | all 2,352 the same | within the stored precision | `0887f49479e0968f` |
| one batch, nothing moves | the same | the same | `0887f49479e0968f` |
| without `--top-k` (the control: dense attention) | 1,462 differ, from token 11 | 0.55 | |

- The dense gate did not move (`f6619eb5c28cdb77`, a step and a batch), nor the speed: a
  1,354-token prompt at 99.9 tok/s, the reply at 19.8.
- Cost: 0.26 ms a token for the indexer's products while the attention is dense; at
  position 3,000 the selection takes 0.64 ms and the attention reads its 2,051 positions
  in 3.46 ms (not repeated). 0.25 GB of VRAM for the keys at a context of 32,768
  (2,553 experts fit beside batches of 1,354, from 2,700). The context may be 49,152 at
  most as built.

**A hot set of another size moves a pick** (2026-11-27, the same 49 tokens and check file,
`$E verify MFLASH engine/fixtures/qwen-warm-wiki-300.bin C/qwen-engine/model-check-qa-k8.bin --vram-gb G
--top-k 8 --still`, one run each but the first row's, which was run six times):

| `--vram-gb` | experts in VRAM | picks | KL from the reference | hash |
|---|---|---|---|---|
| 9 (the gate) | 3,255 | all 2,352 the same | -4.3e-9 (below zero: within the reference's stored precision) | `0887f49479e0968f` |
| 9, `--batch 49` | 3,255 | the same | -4.3e-9 | `0887f49479e0968f` |
| 9, without `--still` | 3,255, and 94 moved in | the same | -4.3e-9 | `9119748b2600bace` |
| 8.9 | 3,219 | 1 differs, at token 45, layer 47 | 5.5e-5 | `3eec4665eb036f08` |
| 8.5 | 3,074 | all the same | -4.3e-9 | `d49248a8f9da39c9` |

An expert is the same weights wherever it is, but the GPU's kernel and the CPU's add its
products in another order, so where an expert is computed moves the last bits of a sum. On this
text two experts of one layer stand that close at token 45: with 36 experts fewer in VRAM the
other one is picked, and the KL of those last positions is what the average shows. Exact mode
computes every expert from its own weights and never stands one in; its picks are the
reference's except at such a tie. The gate holds for its hot set: once, started a second after
another run had ended, a run at 9 gave 3 other picks from token 43 on (KL 3.4e-7,
`254a6979c14ea66a`) and the gate's hash on every repeat. Its load lines were not kept; the
engine prints "the hot set is NOT pinned" when VRAM has no room for all that `--vram-gb` asks
for, which is what that run most likely printed. No control was run.

**At the file's own budget, on 2,150 tokens** (2026-11-25). The lab's pass
over the first 2,150 tokens of the Wikipedia text took 7 rig jobs and 8 GB of state; its
check file is 4.25 GB (all deleted afterwards; the routing is kept in
`C/qwen-long/wiki-2150-routing.npz`).

```
python -I lab/qwen4.py run MFLASH C/qwen-long/wiki-2150-tokens.json STATE 105        (until done), then model-check STATE CHECK.bin
$E verify MFLASH C/qwen-engine/warm-wiki-300.bin CHECK.bin --vram-gb 9 --ram-gb 12 --still --batch 64      (and --batch 1)
```

| 2,150 tokens, the engine against the lab | |
|---|---|
| picks | 158 of 103,200 differ; **none in the first 1,845 tokens** (88,560 picks) |
| most likely token | the same at 2,148 of 2,150 positions |
| KL | 2.3e-5 on average over all positions |
| one token at a time and batches of 64 | the same bits (`d9ce10592763764f`), the same 158 picks |

- **The first difference is a tie, not a defect.** At token 1,845, layer 21, the lab's tenth
  expert and its eleventh have weights 0.007611708 and 0.007611700, one part in a million
  apart: the smallest gap of that layer in the whole text. The engine took the eleventh.
  From there the two runs are two courses of the same model: the swapped expert changes
  the stream, the recurrent layers remember it, and about 1% of the later picks differ.
- It is not the indexer: the tie comes 206 positions before the indexer first acts, the
  share of differing picks does not jump at 2,051 (0.68% in positions 1,750 to 1,999,
  1.06% in 2,000 to 2,149), and the KL of the last 99 positions cannot exceed 5e-4 on
  average (the control without an indexer: 0.55).
- A perturbation ten times smaller than the engine's distance does not find that tie: the
  lab against itself with the rotary angles computed in f32, as transformers computes
  them, instead of f64 (a layer's output moves by 1e-7): 0 of 103,200 picks differ, KL
  7e-12. So this model is not chaotic under rounding; it has cliffs at near ties, and two
  f32 implementations a few 1e-6 apart meet one about once in 100,000 picks.
- What "exact" means on a long text, then: the same picks until the first near tie, the
  same bits between the engine's own step and batch always. A gate on a long text counts
  picks before the first difference and looks at the gap there.
- The largest difference of h' that `verify` prints (5.1e-4 at token 1,210) is that token,
  not the engine: the lab against its own perturbed pass shows 9.0e-4 at the same token.

## Kernels for Q4_K and Q6_K

### The two formats, and why every weight is exact

Both are ggml's (`ggml-common.h`: `block_q4_K`, `block_q6_K`; `ggml-quants.c`:
`dequantize_row_q4_K`, `get_scale_min_k4`, `dequantize_row_q6_K`, read in llama.cpp b12675's
source). A row is a run of blocks of 256 weights.

- **Q4_K**, 144 bytes: an fp16 `d`, an fp16 `dmin`, 12 bytes of eight 6-bit scales and eight 6-bit
  minimums, 128 bytes of 4-bit codes. Chunk c of 64 weights is code bytes 32c to 32c + 31, the low
  nibbles its first 32 weights (sub-block 2c), the high nibbles the next 32 (sub-block 2c + 1).
  Weight = (d · scale) · code − (dmin · min).
- **Q6_K**, 210 bytes: 128 bytes of the codes' low 4 bits, 64 of their top 2 bits, 16 signed scales,
  an fp16 `d`. Weight j = (d · scale[j / 16]) · (code − 32).

d · scale is an 11-bit number times one of 6 or 8 bits, and times a code of 4 or 6 bits it stays within
f32's 24 bits: exact. The one rounding is Q4_K's subtraction of the minimum, once, as ggml's. The
kernels compute it as a fused multiply-subtract, whose product is exact, so the value is ggml's.

### The order of the sums

- **CPU**: a row's dot product is 16 partial sums; partial l takes w_j x_j for j = l, l + 16,
  l + 32, ... in that order, each by one fused multiply-add from zero; then l + (l + 8) for l < 8,
  l + (l + 4), l + (l + 2), l + (l + 1). The AVX-512 kernel and `gemv_plain` do exactly that (the
  reduction is written out, not left to `_mm512_reduce_add_ps`). A vector of a batch goes through the
  same operations, and the threads split rows only.
- **GPU**: 32 threads a row; thread k takes units k, k + 32, ...; each unit's 8 vec4 of weights go
  into the thread's sum by four fused multiply-adds each (x, y, z, w) in order; then the 32 sums by
  halving (16, 8, 4, 2, 1). Every kernel sums a row so, which is why a batch gives a step's bits and a
  long batch by expert gives a run's. Down's sum over a position's experts is one fused multiply-add
  per expert from zero, in the order of its picks: `qwen4_kernels::many_sum`'s on a long batch's
  pairs.

### Tests

`cargo test --release --offline --manifest-path engine/Cargo.toml kquant`, 11 tests, on this PC's
CPU and GPU (11 passed; the whole suite 137, of which 126 were there before). With
`KEYHOLE_KQ_FIXTURE=$C/kq/fixture.bin` (`$PYCPU -I lab/kquants.py fixture $MORN $C/kq/fixture.bin`: 276
rows of nine tensors) the two tests of real rows check them; without it they say so and check
nothing.

| test | what it holds |
|---|---|
| `decodes_blocks_by_hand` | a block of each format made by hand (Q4_K's scales and minimums of 0 to 63, high bits used; Q6_K's scales −8 to 7, every 6-bit code) decodes to the weights its bits say |
| `the_fast_kernel_gives_the_reference_to_the_bit` | rows of 1, 2, 4, 8, 12 and 32 blocks of random codes, with zero, negative, subnormal and negative-zero d and dmin, all-zero and all-63 scales, Q6_K scales of −128, 0 and 127: AVX-512 and `gemv_plain` the same bits, and both within 1e-5 of the f64 sum of the decoded weights |
| `a_batch_gives_each_vector_its_own_bits` | 11 vectors (a pass of 8 and one of 3) by `gemv_many` and by `matmul` on the threads: each vector `gemv_plain`'s bits |
| `a_matrix_of_many_tasks_on_the_threads` | 300 rows in five tasks: the reference's bits |
| `experts_compute_their_three_products` | `experts_many` on three experts (Q4_K, Q6_K and Q4_K down) of 1, 2 and 3 inputs: each pair the bits of its three products and the activation one after another |
| `real_blocks_of_the_file` | the fixture's rows: the weights the lab's (numpy, as ggml) to the bit; AVX-512 the reference's bits; both within 1e-5 of the lab's f64 W x. "9 matrices, 276 rows, the same bits as the reference and the lab's weights" |
| `the_layout_in_vram_gives_the_file_back` | `pack` then `unpack` of both formats (13 blocks: the d's rounded up), and of an expert: every byte back; an expert of either model in VRAM is its bytes in the file |
| `every_kernel_compiles` | every kernel of both formats at the 122B's sizes |
| `dense_products_of_a_step_and_of_a_batch` | 37 rows of 512 to 1,024 for 11 positions: the batch's kernel (8 rows a half-workgroup, 4 positions) the step's bits; within 1e-5 of the CPU |
| `experts_for_a_run_alone_and_by_expert` | three experts of each kind (Q4_K, Q6_K down), 1,024 wide with experts of 512, for three positions picking 3, 2 and 1: within 1e-5 of the CPU's experts; each position alone the run's bits; the kernels with 1, 2 or 4 rows a workgroup the same bits; by expert (the long batch's path: gate, up, `many_act`, down, `many_sum`) the run's bits, activations included |
| `real_blocks_on_the_gpu` | the fixture's rows through the step's product: within 1e-5 of the CPU and of the lab |

The lab's own check: `$PYCPU -I lab/kquants.py selfcheck` ("Q4_K and Q6_K blocks decode as their bits
say", no model). Not tested: fp16 scales that are NaN or infinite (no file has them; the scalar
reference reads an infinite one where the AVX-512 conversion keeps a NaN).

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### The files the gate reads

Made by the lab's reference (`lab/qwen4.py`, which reads every size from the header) on the CPU in
32 bits. A pass of the 46-token prose prompt took 17 s, one of the 1,200 tokens of the warm-up's
article 67 s (a rig job each).

| file in `$C4` | bytes | SHA-256 | what |
|---|---|---|---|
| `model-check-prose.bin` | 75,867,088 | `6489764190888fc8fac96a3462959290238c032d6a09d8e70cd2a8a87b7a0e9e` | the pass over the 46-token prose prompt of Flash-Next's gate (`$F/qwen-ref-prose-tokens.json`) |
| `model-check-prose-written.bin` | 155,032,720 | `4184c22e7c311b85982dbb6d596dd7ebd85ed1a6810f6d9e4b62ab37042ee748` | the same prompt and the 48 tokens the engine wrote after it, exact (94 positions) |
| `model-check-qa-k8.bin` | 80,814,940 | `3c42be2d54c4f1dbf56ee1f655163e7fb283536142be8d6dfcbedb6a5dcdbd85` | the 49-token question of Flash-Next's indexer gate with a budget of 8 positions (`--top-k 8`), so that the indexer chooses |
| `expert-check.bin` | 16,392 | `3638f84c772f9952bdde849efb22eba3d194a6b39316259cd564e7ba2de0adcc` | expert 7 of layer 5 on the input sin(0.1 i) |
| `mtp-check-prose.bin` | 16,970,040 | `c9b361e5584ee336413a8aafba11cb00d548b3deae9252965aafca5125e3a27b` | the head's check file over the 94 positions (`lab/qwen4_mtp.py check`) |
| `warm-wiki-300.bin` | 96,016 | `11542464084d5a31bd615887de2d3e9c4be51535c0134d624bf96c28b0db3293` | the experts the article's first 300 tokens use (one byte a pick: 256 experts) |
| `warm-wiki-1200.bin` | 384,016 | `adfcf0ea03c0bcfbfaeb02670a9eab96f3aa161df7c22448946abde7f46a19d7` | the same for its 1,200 tokens; tracked as `engine/fixtures/qwen4-35b-warm-wiki-1200.bin` |

```
$PYCPU -I lab/qwen4.py run $MQ4 $F/qwen-ref-prose-tokens.json $C4/prose-exact 160          # 17 s
$PYCPU -I lab/qwen4.py model-check $C4/prose-exact $C4/model-check-prose.bin
$PYCPU -I lab/qwen4.py run $MQ4 $C4/qa-tokens.json $C4/qa-k8 160 --top-k 8                  # the question's 49 tokens, from $C/qwen-engine/model-check-qa-k8.bin
$PYCPU -I lab/qwen4.py model-check $C4/qa-k8 $C4/model-check-qa-k8.bin
$PYCPU -I lab/qwen4.py run $MQ4 $C4/wiki-1200-tokens.json $C4/wiki-exact 160               # the first 1,200 tokens of $C/qwen-engine/wiki-tokens.bin; 67 s
$PYCPU -I lab/qwen4.py warm $C4/wiki-exact $C4/warm-wiki-300.bin 300
$PYCPU -I lab/qwen4.py warm $C4/wiki-exact $C4/warm-wiki-1200.bin
$PYCPU -I lab/qwen4.py expert-check $MQ4 $C4/expert-check.bin
$E run $MQ4 $C4/warm-wiki-1200.bin $F/qwen-ref-prose-tokens.bin --tokens 48 --ctx 4096      # the 48 tokens: " 1889. Locally nicknamed ..."
$PYCPU -I lab/qwen4.py run $MQ4 $C4/prose-written-tokens.json $C4/prose-written 160        # the prompt and those 48
$PYCPU -I lab/qwen4.py model-check $C4/prose-written $C4/model-check-prose-written.bin
$PYCPU -I lab/qwen4_mtp.py check $MQ4 $HEAD4 $C4/prose-written $C4/prose-written-head.pt $C4/mtp-check-prose.bin 46
```

(The expert's check here was made by the same code reading the first file alone, while the second
was still on its way: `Qwen4(MQ4, tensors_path=MQ4)`, then `expert-check`'s lines.)

## The GPU's part of a written token, kernel by kernel

### What the documentation says of what this work leans on

- **WGSL promises no bits.** Its specification lets an implementation reassociate, and fuse
  where the result is at least as accurate ("An implementation may reassociate operations."
  "An implementation may fuse operations if the transformed expression is at least as accurate
  as the original formulation."), and gives `fma(x, y, z)` only the accuracy of `x * y + z`:
  it may be an ordinary multiply and an ordinary add (W3C, WGSL, "Reassociation and Fusion",
  "Accuracy of Concrete Floating Point Expressions", `fma`). So "the same bits" is a property
  of this driver's compiler on this card, held by the gates' hashes and by nothing else. What
  I saw of it: asking the memory for words earlier never moved a bit; a sum whose operands
  come from workgroup memory instead of a buffer, or whose product is computed by another
  thread than the one that adds it, did (two trials of the attention's scores: its output
  moved by up to 9.5e-9 and 2.6e-8), and so did a multiply-add written in another order of
  statements (the delta rule).
- **The CPU kernel's two instructions.** `VPERMPS` on 512 bits takes each index's low four
  bits (its operation in Intel's manual: `SRC1[i+3:i]`), so a byte of two codes indexes the
  sixteen levels with no mask for the low code; `VCVTPH2PS` converts every half exactly
  ("If case of a denormal operand, the correct normal result is returned. MXCSR.DAZ is
  ignored"; its only exception is Invalid). `kbench bits` holds both against the kernel as
  it was, special scales among them.
- **The RAM's 63 GB/s** is not the core die's link at its clock: with the fabric clock 6.5%
  higher, the rate stayed (above). What holds it is not known yet.
- **The card:** 80 compute units of 64 lanes (AMD's figures: 5,120 stream processors). The
  rated 576 GB/s of its memory (256 bits at 18 Gbit/s) is the first pass's figure; AMD's own
  page did not load for me, so I could not confirm it.
