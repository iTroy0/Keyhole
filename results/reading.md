# Reading a prompt

How a prompt goes through the model, what makes it fast, and what was measured. Speeds by file and release: [docs/benchmarks.md](../docs/benchmarks.md).

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/reading-history.md).

- A prompt goes in pieces of up to 2,048 positions; two pieces of 512 or more go through the layers as a pair ([why](#two-pieces-a-layer-at-a-time-2026-12-04); `KEYHOLE_PAIRS=0` turns it off).
- In a long piece RDNA3's and RDNA4's cards compute most products in 32-bit floats, off the matrix units; other AMD cards keep them on the units, and so do NVIDIA's where the load's own check passes ([f32](#short-pieces-in-the-experts-form-and-long-pieces-in-f32-2026-12-22), [NVIDIA](cards.md#a-long-pieces-products-on-nvidias-matrix-units-the-same-arithmetic-in-products-of-16-x-16-x-32-2026-12-18)).
- On the RX 7700 XT to the RX 7900 XTX most of those products decode a weight once for 64 positions, the same bits ([the form](#a-weight-decoded-once-for-64-positions-a-pieces-experts-in-the-submission-before-them-and-small-rests-as-written-runs-2026-12-24); `KEYHOLE_SHARED=0`: again for every 16); Q5_K's there take their subgroup's number from the card ([how](#a-reads-ten-largest-kernels-and-q5_ks-products-by-the-subgroups-number-2026-12-25); `KEYHOLE_SHARED_NUMBER=0`).
- UD-IQ4_XS on an RX 7900 GRE as the app starts the engine reads 100,000 tokens at 2,258.77 and 2,287.24 tok/s, and a chat's reads of 43 to 3,000 tokens in 68 to 1,351 ms ([the last gain](#a-long-reads-attention-with-keys-in-16-bits-2026-12-24)).
- Past a context of 131,072 a long piece's attention has a kernel of its own on the RX 7700 XT to the RX 7900 XTX on Windows, the same bits in 54% of the time ([the kernel](#a-long-reads-attention-with-keys-in-16-bits-2026-12-24); `KEYHOLE_ATTEND16=0`).
- Past 81,920 positions, where old positions' keys are in RAM, four parts of a piece's attention go as one where the blocks they read fit the cache together: a layer of a pair 2.2% shorter ([how](#past-the-cache-of-old-positions-four-parts-of-a-pieces-attention-as-one-2026-12-24); `KEYHOLE_KVRAM_BIG=1`).
- The drafting head goes over every piece after the model: its largest products there, in Q4_0, have a kernel of their own on the RX 7700 XT to the RX 7900 XTX, and a piece makes its last position's logits only where somebody reads them ([both](#the-drafting-heads-part-of-a-read-an-output-nobody-reads-and-the-experts-additions-2026-12-24); `KEYHOLE_HEAD_LONG=0`, `KEYHOLE_OUTPUT_ALWAYS=1`). `KEYHOLE_TIMES=3` counts neither.
- A long piece's h′ goes to the CPU by a kernel beside others, not by a copy that idles the shader cores ([how](#a-pieces-h-to-the-cpu-beside-other-kernels-2026-12-24); `KEYHOLE_SEND=0`).
- The card is at its power limit while it reads: an operation less is worth its cycle and some clock ([measured](#a-weight-decoded-once-for-64-positions-a-pieces-experts-in-the-submission-before-them-and-small-rests-as-written-runs-2026-12-24)).
- A long read's last bits are not a step's: in a long piece the CPU takes some of VRAM's experts that RAM holds ([the balance](#what-a-read-waits-for-beside-its-kernels-a-pairs-uses-a-first-pieces-moves-and-rows-and-what-ram-holds-after-a-load-2026-12-20)). Its picks are the reference's.
- With the K-quant kernels a short piece computes its experts by expert from 32 positions ([short pieces](#short-pieces-in-the-experts-form-and-long-pieces-in-f32-2026-12-22)), in the submission of the kernels before them; a read or a rest of 17 to 48 tokens goes as written runs of up to 16 ([both](#a-weight-decoded-once-for-64-positions-a-pieces-experts-in-the-submission-before-them-and-small-rests-as-written-runs-2026-12-24)).
- Where RAM holds every expert VRAM lacks, a piece of fewer than 1,024 positions trades none; its moves go by the card's copy engine ([a session's reads](#a-sessions-reads-after-its-replies-2026-12-14), [the moves](#a-long-pieces-moves-by-the-copy-engine-2026-12-12)).
- The n-gram rows read lately are held in 64 MB of RAM ([the rows](#a-prompts-n-gram-rows-held-asked-for-first-and-before-the-experts-that-leave-2026-12-22)).
- Judge a change on a replay of a session with its replies written (`KEYHOLE_READS=@KINDS`): one without them misled ([how](#a-sessions-reads-after-its-replies-2026-12-14)).

## Where a prompt's time goes, and what could halve it

### Two pieces a layer at a time (2026-12-04)

Items 1 and 3 of the ranked list, built behind a switch: `KEYHOLE_PAIRS=1` (off unless set;
`engine/src/qwen4/pairs.rs`). Every figure is one run; the outputs were not kept. No control was run.

**The default since the merge** (`KEYHOLE_PAIRS=0` turns it off). The read's gain is clear, and its
one clean pair of replies after a read was not slower (52.82 tok/s for 50.20, the same VRAM share).
The two things below that are not fully settled were weighed before it was made the default:
- **The other pairs of replies.** Their loads held other hot sets, and the first build cost 20
  experts, where the build merged costs about one.
- **The long read's bits.** They follow where experts sit, as the long way's do without pairs at
  another hot set (169 picks from the lab's at `--vram-gb 6.9`, 11 with pairs at 7).

A check run once on the merged default is below, under "On by default".

#### Today's split of a long piece

The engine as it stood (main `be574dd`), the launchers' setup, one rig job:

```
KEYHOLE_SPARE_GB=1.2 KEYHOLE_TIMES=1 KEYHOLE_SSD_LOG=OUT.ssd $E run $MFLASH $WARMQ LONG.bin --tokens 60 --ctx 65536 --batch 1024 --ram-gb 24 --no-wait 0 --head $MTP
python -I ssdprobe/ssdlog.py OUT.ssd
```

`LONG.bin`: 12,500 tokens, `$C/qwen-keep/chat.bin` (10,000) and the first 2,500 of
`$C/qwen-keep/rust.bin`. 99.2 s, 126.0 tok/s. A piece of 1,024, ms a layer, over its 12 pieces:

| part | ms a layer |
|---|---|
| until the picks are read | 70.2 to 78.0 (on the GPU's clock 65.6 to 73.7) |
| the scratch: waiting for the GPU's copy before, packing | 0.3 to 12.7, 5.6 to 9.5 |
| the CPU's experts | 59.3 to 84.8 (waiting for the drive 2.7 to 4.7) |
| the VRAM experts by expert, on the GPU's clock, while the CPU works | 14.3 to 17.8 |

The drive read 421 GB during the read, busy 73.8 of its 100.3 s at 5.71 GB/s. So the study's
premise has moved: the 20 ms a layer that were not timed apart are now the GPU's own (its clock
says 66 to 74 of 70 to 78), and the drive is busy three quarters of the read, not all of it. The GPU
and the CPU each take about half of a layer, one after the other: the overlap of item 3 pays.

#### What was built

A batch's pieces go two at a time where both are long (`long`, 512 positions): A and B. The GPU runs
B's layer up to its picks while the CPU computes A's experts of that layer, then A's next layer while
the CPU computes B's. RAM makes room in a layer once both are done with it, so the drive reads a
layer's experts once for both. B's runs are A's jobs bound to other rows where a row waits from one
of B's layers to its next: x and h′ wait in rows no other run uses meanwhile (the attention's up to
the n-gram layer, the n-gram layer's after it), the router's outputs, w′ and the picks in rows of B's
own (2.4 KB a position, about one expert's VRAM). A server sends two pieces a call
(`Qwen4::call_size`), so its checkpoints come every 2,048 positions.

#### The long read

The same command without `KEYHOLE_TIMES` and the log, `--tokens 100`; main `7823075`'s engine
against the branch's with `KEYHOLE_PAIRS=1`, one rig job each, in turn; from the second pair on
every run writes the same 100 tokens (`--save` in one, `--follow` in the other).

| pair | main: the read | pairs: the read | main: the reply, VRAM's share of its picks, experts in VRAM at load | pairs: the same |
|---|---|---|---|---|
| 1 | 94.4 s, 132.5 tok/s | 71.8 s, 174.1 | (another text) | |
| 2 | 92.1 s | 69.5 s | 52.54 tok/s, 59.6%, 2,215 | 48.52, 58.7%, 2,196 |
| 3 (pairs first) | 91.6 s | 69.6 s | 51.70, 59.3%, 2,180 | 46.11, 58.9%, 2,194 |
| 4, the Swift LoRA | 92.8 s | 69.5 s | 56.22, 61.2%, 2,215 | 53.97, 60.8%, 2,177 |
| 5 | 92.6 s | 70.6 s | 51.24, 59.6%, 2,215 | 49.08, 58.8%, 2,179 |
| 6, the LoRA, `--vram-gb 5.8` | 92.7 s | 69.6 s | 50.20, 55.9%, 2,097 | **52.82, 55.9%, 2,097** |

- **The read takes 24 to 25% less** in every pair: 69.5 to 71.8 s for 91.6 to 94.4 (174 to 180 tok/s
  for 132 to 136). The 2,743-token text in a pair and a piece of 695: 12.7 to 13.3 s for 16.8 and 16.9
  (`--vram-gb 7`).
- **The reply after it.** Pairs 1 to 4 ran a first build whose B kept x and h′ in rows of its own
  (53.5 KB a position, 20 experts); pair 5 and 6 the build described above. In pairs 2 to 5 the reply
  after a pair was 4 to 11% slower, with 0.4 to 0.9 points less of its picks in VRAM; but those loads
  held different hot sets (Windows' budget read 15.31 to 15.41 GB from load to load), and main wrote
  its own text in pairs 2, 3 and 5, which favours its head's drafts (34 passes for the pairs' 35 and
  36). In pair 6, with the hot set pinned to the same 2,097 experts and the pairs' run writing its own
  text, the reply after a pair wrote 52.82 tok/s for main's 50.20, the same share in VRAM and the same
  30 passes. One clean pair: the reply is not shown slower, nor shown not to be.

#### Exactness

- **Switched off** (the default), the gates print today's hashes: `verify --vram-gb 9 --still`, with
  `--batch 4` and `--batch 46`: `f6619eb5c28cdb77`; without `--still`: `17824bbef4fa73ec`; `--batch 46
  --trades 0`: `af0aea7703ac6ea4`; the budget of 8, still and `--batch 49`: `0887f49479e0968f`; `back`:
  the same bits at 9 of 9 rows, `2ccb92608d152a86`; `cargo test`: 154 passed.
- **On, the same bits as two pieces read one after the other** wherever the keys reach no new slot:
  `verify --vram-gb 9 --still --batch 23 --long 8` (a pair of 23 and 23) gives `eccea516af648095`
  with and without pairs, and `--steps 10 --batch 18 --long 8 --trades 0` (1,731 experts moved)
  `818c785252d843b4` both ways, all 2,208 picks, KL 1.3e-9. 1,024 tokens of the encyclopedia text in
  pieces of 512, `--vram-gb 7 --still`, `--save`: the same bytes of every logit with and without
  pairs, with the scratch and without it (`--scratch-from 100000`), and with the head, its drafts the
  same (24 passes, 27 made, 16 kept).
- **On a long read the bits are not two pieces' bits**, for two reasons, both in where experts are:
  the keys' room is made for both pieces before A's first layer (so 24 experts move to other slots
  before A runs, and a long piece's VRAM experts go in rounds by slot); and the scratch takes RAM's
  experts first and the ones still to be read after the CPU's, a split that follows what RAM holds,
  which a pair changes (the sums are added in the same order as before, by that split). On the
  2,743-token text (`run ... --batch 1024 --vram-gb 7 --tokens 40 --learn`): 11 of the 103,200
  (position, layer) picks of the first 2,150 positions differ from the lab's, all ninth or tenth
  picks, the first at position 78, layer 41; two runs give the same bytes; without pairs, 0 differ,
  and without pairs at `--vram-gb 6.9` (another hot set) 169, the first at the same (78, 41). The
  40 tokens written are the same with and without pairs.

#### On by default

Made the default at the merge (`engine/src/qwen4/pairs.rs`, `asked`: on unless `KEYHOLE_PAIRS=0`), and
checked once on that build, one rig job each:
- `verify $MFLASH ... model-check-qwen.bin --vram-gb 9 --still`: f6619eb5c28cdb77.
- `back ... --batch 4 --tokens 8 --at 40 --head $MTP`: 44fb1d4e934ae8fc.
- `cargo test`: 154 passed.
- Qwen4-35B-A3B, the same build (`KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 $E run $MQ4
  engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-engine/wiki-tokens.bin --tokens 20 --ctx 32768
  --ram-gb 24`):

  | | the 2,743-token prompt | the 20 tokens written |
  |---|---|---|
  | pairs on | 5.0 s, 543.34 tok/s | the same text either way |
  | `KEYHOLE_PAIRS=0` | 5.3 s, 513.11 tok/s | |

  Most of that model's experts are in VRAM and RAM, so there is less for the CPU to hide under the
  GPU.

#### Not done, not checked

- The reply after a read has one clean pair (above).
- Item 2 (four pieces); the never-waiting check (`--save`, then `--follow ... --no-wait 0`); a real
  session through the server, and what checkpoints every 2,048 positions cost when a prompt differs
  inside a pair's second piece; pairs with `KEYHOLE_LEND` (none are made then) and on other models (none
  are made where the attention's and the n-gram layer's rows cannot hold B's x and h′).
- No control was run.

### The CPU's product of an expert over its columns in tiles (2026-12-06)

The CPU's product of an IQ4_NL matrix for several vectors (`mxfp4.rs`, `many_avx512`) decodes a block
of 32 weights once for up to 8 vectors and passes over all of every vector for each row: 8 vectors of
2,048 floats are 64 KB, twice a core's first-level cache, so each row reads them again from the second.
Written instead for a group of rows over tiles of the columns (`tiled_avx512`): for each tile, each row
of the group, each block of the tile in ascending order, each vector, the same three operations, a row
and vector's accumulator kept from tile to tile. For a row and a vector the blocks come in the same order
into the same operations, so every result has the kernel's bits: the unit test
`tiles_give_the_kernel_s_bits` holds them against `many_avx512` for 1 to 16 vectors, row groups and
tiles that divide neither the rows nor the blocks.

**Sized in a core's cache** (`kbench qtiles MODEL`: 32 rows of layer 0's gate of the 4-bit-experts file
and 128 of its down, a task of the engine's experts; the best of 5 runs of 2,000 products on one core's
first thread; ns a block and vector, the kernel as built against 4 vectors a decode in tiles of 8 KB for
16 rows):

| vectors | 1 | 2 | 3 | 4 | 8 | 11 | 16 |
|---|---|---|---|---|---|---|---|
| gate (2,048 columns), as built | 1.389 | 0.857 | 0.831 | 0.945 | 1.057 | 0.953 | 1.037 |
| gate, tiled, 4 a decode | 1.240 | 0.897 | 0.901 | 0.846 | **0.677** | **0.684** | **0.670** |
| down (512 columns), as built | 1.275 | 0.871 | 0.835 | 0.784 | 0.708 | 0.720 | 0.715 |
| down, tiled, 4 a decode | 1.245 | 0.892 | 0.888 | 0.922 | 0.704 | 0.740 | 0.747 |

More vectors a decode lose: 11 and 16 in one decode took 1.54 and 2.91 ns (the accumulators leave the
registers; `docs/negative-results.md`). So `gemv_many` takes a row of 2,048 columns or more (the gate
and up) 4 vectors at a time through the tiles, and one alone, and 2 or 3 and the down as before
(`mxfp4.rs`, `TILES`); `KEYHOLE_TILES=0` gives the kernel as built everywhere. The K-quants' kernel
(`kquants.rs`) has the same shape and falls the same way at 8 inputs; it would take the same step.

**In the engine** (the base: main 70547e4 built from the same kind of folder; one rig job each, in turn):

| | main 70547e4 | this build |
|---|---|---|
| the chat prompt at the full context's experts (1,899) | 736.20 tok/s | **822.29** |
| its CPU experts, ms a piece-layer | 23.6 to 27.9 | 20.2 to 24.7 |
| at the default load (5,407) | 993.66 | 997.69 |
| its CPU experts, ms a piece-layer | 10.1 to 16.7 | 9.1 to 15.1 |

At the full context's experts a pair's layer waits for the CPU's experts, so a tenth off them is a tenth
off the read; at the default load it waits for the GPU, and the read does not move.

**The bits:** at the full context's experts, pinned alike, the read with its moves and 20 tokens kept the
same 19,905,692 bytes (`--save`) on main 70547e4 and on this build. The gates whose CPU experts take this
product with several vectors, on this build: `verify ... --still --batch 46` `c01cb1a95f03ab1d` (8-bit
file, whose Q8_0 experts keep their kernel) and `7b1ae35bde8da98a` (4-bit experts), every pick the lab's;
`cargo test` 171 passed. The AVX2 path is as it was. No control was run.

### A long piece's products on the card's matrix units (2026-12-09)

At a full context's load (Qwen4-35B-A3B, 16-bit keys, a context of 262,144: some 1,900 experts in VRAM) a
long read waits for the GPU, and the GPU's part of a piece is mostly products: WGSL's fused multiply-adds
on f32, some 5 T multiply-adds a second (1.35 T for UD-IQ4_XS's Q6_K products of 256 inputs, by the
previous section), where the card's matrix units do 47.7 T. This section puts a long piece's products on
the units (`VK_KHR_cooperative_matrix`), each block's numbers summed exactly in integers before one fixed
sum in f32.

**In short:**
- **The units from SPIR-V the engine writes itself.** wgpu's shader language has no cooperative
  matrices and no shader compiler is part of the engine, so `engine/src/mma.rs` writes these kernels as
  SPIR-V words with a small emitter of its own, and wgpu takes them as they are (`Gpu::spirv_kernel`, its
  SPIR-V passthrough). The device enables the extension, 16-bit floats and 8-bit integers in kernels
  where it offers them. `KEYHOLE_MMA=0` enables nothing and every product keeps its kernel;
  `KEYHOLE_MMA=dense` keeps the experts by expert off the units; `KEYHOLE_MMA_FROM=N` is the shortest run
  that takes them (512).
- **Int8 limbs, int32 sums.** A position's 32 numbers of a block share one power of two and become int32s
  (every number within 2^-7 of the block's largest keeps its 24 bits); their four bytes are limbs, which
  the units multiply by the int8 weights and sum in int32 exactly, in any order. Each output then adds its
  blocks in one fixed order in f32. A position's output has the same bits whatever the piece, the tile
  or the number of positions computed with it.
- **Runs of 512 positions or more** take the units: every dense product in Q8_0, Q4_K, Q5_K, Q6_K or
  IQ4_XS but the output matrix, and Qwen4-35B-A3B's experts by expert, in IQ4_NL, Q8_0 and the K-quants
  of every UD file but UD-IQ4_XS, whose experts keep the row kernel: on the units its read was no faster
  (below). Flash-Next's experts keep theirs too: on the units they were slower (below, not understood).
  Steps, short runs and shorter pieces keep their kernels, so every gate prints its hash as before.
- **The read of 50,000 tokens at a full context's load,** against the same build with `KEYHOLE_MMA=0`:
  the 4-bit-experts file 1,116.23 → **1,317.58** tok/s (+18.0%), UD-IQ4_XS 1,089.09 → **1,232.75**
  (+13.2%), UD-Q4_K_M 912.57 → **1,133.84** (+24.2%), UD-Q5_K_M 898.54 → **1,100.67** (+22.5%).
- **The bits:** with every product of the 46-token gates on the units (`KEYHOLE_MMA_FROM=9`), all picks
  are the lab's and the KL is as before, on seven files. On a long read the units' distance from the
  build without them is of the size of that build's own with its sums in another order (one sample each,
  from below the controls to above them), and two runs with them keep the same bytes.

#### The units on this card

`kbench mma probe` runs one product of each kind from words `mma.rs` writes, against the CPU:

- The driver lists products of 16 × 16 × 16 at a subgroup's scope: f16 into f16 or f32, and int8 or uint8
  on either side into int32. It runs these kernels in subgroups of 64 threads, each thread holding 4 of a
  16 × 16 matrix of 32-bit numbers (thread t the components (4j + t / 16, t % 16)).
- int8 × int8 into int32: 256 of 256 components as the CPU's. f16 × f16 into f32: 70 of 256, on inputs
  whose every product and sum is exact in f32 (-0.12500018 for -0.125): the card's f16 products do not
  add as f32 does, so f16 limbs were not taken (`docs/negative-results.md`).
- `kbench mma rate 2000 8`: 47.7 T multiply-adds a second for int8 and for f16 alike, 31 clocks a product
  of 16 × 16 × 16 on a SIMD; the f32 fused multiply-adds' floor is 11.5 T (the seventeenth pass of
  [writing.md](writing.md#the-gpus-part-of-a-written-token-kernel-by-kernel)).

#### The arithmetic

For a block of 32 weights, each its block's scale times an integer q of int8 (Q8_0's quants; IQ4_NL's and
IQ4_XS's levels, -127 to 113; Q4_K's and Q5_K's codes, 0 to 31; Q6_K's codes less 32), and a position's 32
numbers x of f32:

- E, the largest exponent among the block's 32 numbers, gives S = 157 - E (at most 126), and
  m = x 2^S becomes an int32 toward zero: |m| < 2^31. A number within 2^-7 of the block's largest keeps
  all of its 24 bits; a smaller one is cut at 2^-31 of the largest.
- m = l3 2^24 + l2 2^16 + l1 2^8 + l0, its four bytes, l3 signed. The units sum q l1 over the block, then
  2^8 times that plus the sum of q l0 in the same int32, and likewise for l3 and l2: each sum below 2^31,
  exact in any order.
- Each output then adds, block after block in their order:
  `t = fma(f32(2^8 s3 + s2), 2^16, f32(2^8 s1 + s0))`, `y = fma(d, t 2^-S, y)`, with d the block's scale
  (IQ4_XS's d (ls - 32), Q4_K's and Q5_K's d sc). Q4_K and Q5_K add `fma(-dmin m, Σx, y)`, Σx the
  position's sum of the block's numbers made from its limbs' integer sums in the same way. Q6_K's scales
  are of 16 weights: each half of a block is summed apart (the same limbs, one step of 16 each), and each
  output adds the first half's, then the second's.

Numbers cut into slices whose products integer units sum exactly are the Ozaki scheme's
([prior-art.md](../docs/prior-art.md#exact-products-of-floating-point-numbers-on-integer-matrix-units-2026-12-09));
here only the inputs are cut, the weights being integers already.

The same operations in the same order for every position, so a position's bits do not depend on the
others: `kbench mma q8` gives the same bits run again, with the positions moved by 5, and in every shape
of workgroup; the gates below print the same hashes with the experts' columns of 64 pairs or 32, and the
dense products' tiles of 64 rows or 128. A step or a short run computed this way would have its batch's
bits; they keep their kernels, which would change the gates' hashes.

#### A product in kbench

`kbench mma q8 1024 5`, the linear layers' input product (12,352 × 2,048 Q8_0) of a piece of 1,024: random
int8 quants, inputs of 2^-6 to 2^6 a position with one number in 64 thirty times larger, eight positions
against the CPU in f64 (the error over the sum of the products' magnitudes):

| | us | T multiply-adds a second | error: largest, mean |
|---|---|---|---|
| the batch's kernel as built | 5,175 | 5.01 | 3.92e-8, 5.99e-9 |
| the units, 128 rows × 64 positions a workgroup (the engine's: 64 × 64) | 3,490 (3,549) | 7.42 (7.30) | 1.28e-7, 8.46e-9 |

The units' larger error is their sum over a row's 64 blocks: one chain of fused multiply-adds, where the
batch's kernel sums a row over 64 threads by halving. Both are within f32's rounding of the sum. On the
units' clock the kernel does 64 products of 16 × 16 × 16 a subgroup and block, then 2 conversions, 2 fused
multiply-adds and a multiply an output (`kbench mma isa 64,64,2,2`: 116 registers, no scratch): 63% of
the units' rate. The experts by expert take workgroups of 128 rows and 32 pairs (an expert's pairs in a
piece are fewer than a run's positions): on the 4-bit-experts file 0.58 us a pair → 0.55 and 0.57, the read
1,212.76 → 1,230.33 tok/s (one run each, in two jobs).

#### The read

A prompt of 50,000 tokens of code at a full context's load, with the app's flags, `KEYHOLE_MMA=0` and with
the units in turn in one rig job (one run each):

```
export KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_KV16=1 KEYHOLE_SPARE_GB=0.6
KEYHOLE_TIMES=1 KEYHOLE_MMA=0 $E run $MQ4E $C4/warm-wiki-1200.bin PROMPT --tokens 2 --ctx 262144 --ram-gb 16 --vram-gb 3.361 --head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
# then KEYHOLE_MMA=1; and the same with $MUX
```

On the build with the previous section's row kernel and scratch from RAM:

| | 4-bit-experts file, without / with | UD-IQ4_XS, without / with |
|---|---|---|
| the read | 1,116.23 / **1,317.58** tok/s | 1,089.09 / **1,232.75** tok/s |
| experts in VRAM | 1,899 | 1,972 |
| a piece's layer up to its picks, on the GPU's clock (pieces of 2,048) | 28.8 / 20.7 ms | 31.9 / 22.1 ms |
| the VRAM experts by expert | 0.69 and 0.70 / 0.53 and 0.54 us a pair | 0.59 / 0.58 (the row kernel in both) |
| a pair of pieces' layer (the first two pairs) | 97.1 and 88.7 / 88.6 and 74.5 ms | 98.7 and 90.7 / 91.6 and 80.0 ms |

How it came, on the builds before (each step one rig job, `KEYHOLE_MMA=0` then the units):

| the units take | 4-bit-experts file | UD-IQ4_XS |
|---|---|---|
| the dense Q8_0 products | 1,028.05 → 1,196.98 (+16.4%) | 829.79 → 871.04 (+5.0%) |
| and the IQ4_NL experts by expert | 1,018.97 → 1,212.76 (+19.0%) | |
| and UD-IQ4_XS's IQ4_XS and Q4_K experts | | 831.37 → 987.82 (+18.8%) |
| and attn_qkv_gate in Q5_K | | 833.06 → 1,018.53 (+22.3%) |
| and the mixers' up products in Q6_K | | 837.49 → 1,151.77 (+37.5%) |

The other UD files' experts by expert take kquant_kernels' experts_many without the units (UD-Q5_K_M:
gate and up Q5_K, down Q6_K; UD-Q4_K_M: gate and up IQ4_XS, Q4_K or Q5_K by layer, down Q5_K or Q6_K),
and VRAM holds fewer of them at a full context's load:

| | UD-Q4_K_M, without / with | UD-Q5_K_M, without / with |
|---|---|---|
| the read | 912.57 / **1,133.84** tok/s | 898.54 / **1,100.67** tok/s |
| experts in VRAM | 1,460 | 1,460 |
| a piece's layer up to its picks, on the GPU's clock | 28.3 / 20.8 ms | 28.4 / 22.0 ms |
| the VRAM experts by expert | 0.91 / 0.61 us a pair | 0.93 / 0.63 us a pair |

With the dense products alone on the units (`KEYHOLE_MMA=dense`), in a job of its own, UD-Q4_K_M read at
1,059.02 tok/s and with its experts too at 1,147.80 (its experts 0.88 and 0.89 us a pair, then 0.60 and
0.61).

The 8-bit file (`$MQ4`), whose experts are Q8_0, at the same load with the chat prompt of 10,000 tokens
(`$C/qwen-keep/chat.bin`; VRAM holds 1,005 experts), `KEYHOLE_MMA=dense` then 1 in one job: 652.42 and
655.82 tok/s, its experts by expert 0.70 and 0.71 us a pair, then 0.52 and 0.54; its read waits for the
CPU's experts and the drive.

**UD-IQ4_XS's experts on the units against the row kernel.** On the build with the row kernel, the dense
products on the units and the experts by expert on the row kernel (`KEYHOLE_MMA=dense`) or on the units
too, two rig jobs, one in each order: 1,218.03 and 1,228.63 tok/s with the row kernel, 1,185.93 and
1,217.21 with the units. The units' experts took 0.55 and 0.56 us a pair on the GPU's clock for the row
kernel's 0.57 and 0.58, a third of a millisecond a piece-layer, and the read was no faster: the K-quants'
experts keep their kernels (`docs/negative-results.md`).

**Flash-Next.** Its experts, 640 wide (Qwen4-35B-A3B's are 512), were slower on the units than on the
batch's kernel: in the chat prompt's pieces of 2,048 (`--batch 2048`, `KEYHOLE_MMA=dense` then 1, one rig
job) 1.50 and 1.91 us a pair for 1.12 and 1.15, and in the code prompt's pieces of 677 3.13 for 1.54,
about 136 and 65 pairs a VRAM expert (a layer's pairs over its experts in VRAM), where Qwen4-35B-A3B's
pieces of 2,048 have about 250: a column's unfilled end costs the narrower runs more, but why the units
are slower in pieces of 2,048 is not known. So its experts by
expert keep the batch's kernel, and its dense products take the units: a piece's layer up to its picks
15.7 → 10.4 ms on the GPU's clock. Its code prompt (`engine/fixtures/qwen-code-prompt.bin`, the default
mode's flags of [../docs/benchmarks.md](../docs/benchmarks.md), two tokens written) read as fast either way, the first run of a job at
202.97 and 202.89 tok/s and the second at 179.47 and 179.53, `KEYHOLE_MMA=0` and on in each order: the
read waits for the CPU's experts and the drive.

#### The bits

- **The gates at the default** (runs below 512 positions keep their kernels), on the final build:
  `verify ... --vram-gb 9 --still --batch 46` the 4-bit-experts file's `7b1ae35bde8da98a`, UD-IQ4_XS's
  `ccedd55e2892fec9`, UD-Q4_K_M's `60a33d67c58763ac`, UD-Q5_K_M's `bca5f6ec7b18dfa3`, UD-Q4_K_XL's
  `381635b3faf68f69`, the 8-bit file's `c01cb1a95f03ab1d` and Flash-Next's `f6619eb5c28cdb77`, as of
  record.
- **Every product of the 46-token gates on the units** (`KEYHOLE_MMA_FROM=9`: runs of 9 positions or more;
  `--long 1`: the experts by expert too), against the lab's reference, on the final build:

| | picks | KL | hash (with `KEYHOLE_MMA=0`) |
|---|---|---|---|
| the 4-bit-experts file: the dense products, its IQ4_NL experts | all 1,840 | 1.3e-9 | `1d9f9214cf99d95d` (`37ceb692196c63f4`) |
| UD-IQ4_XS: the dense products, attn_qkv_gate in Q5_K and the mixers' up in Q6_K among them | all 1,840 | -1.0e-9 | `4bfc8bdcc1a1ae7e` (`b1ebbd1b4c0f5633`) |
| UD-Q4_K_M: the dense products, its experts in IQ4_XS, Q4_K, Q5_K and Q6_K | all 1,840 | -6.7e-10 | `70767f1bb25a9f1b` |
| UD-Q5_K_M: the dense products (attn_qkv_gate in Q6_K), its Q5_K and Q6_K experts | all 1,840 | -2.2e-10 | `354251452ab99502` |
| UD-Q4_K_XL: the dense products, its Q4_K, Q5_K and Q6_K experts | all 1,840 | 3.2e-11 | `2e3103faa7f3597a` |
| the 8-bit file (`$MQ4`): the dense products, its Q8_0 experts | all 1,840 | -1.2e-9 | `49b733641abe33a2` (`7808730638d0570a`) |
| Flash-Next: the dense products | all 2,208 | 1.3e-9 | `de6f68694a8b33ab` (with its experts on the units too, as they were for a while, `76ea91b0df88dc6f`) |

- **A long read** (the chat prompt of 10,000 tokens, `$C/qwen-keep/chat.bin`, pieces of up to 2,048, then
  250 tokens written; the read's flags above): a run with `KEYHOLE_MMA=0` keeps its reply (`--save`), and
  runs follow it (`--follow`: the share of its most likely token and the mean KL over the 249 tokens after
  the first). The controls are the build without the units with only its sums in another order. On the
  final build:

| following the kept run without the units | 4-bit-experts file | UD-IQ4_XS | UD-Q4_K_M |
|---|---|---|---|
| with the units | 98.4%, KL 6.87e-3 | 98.0%, 4.04e-3 | 97.2%, 8.60e-3 |
| with the units, pieces of 1,024 | 99.2%, 3.98e-3 | 98.4%, 2.58e-3 | 98.0%, 2.88e-3 |
| without them, pieces of 1,024 (`--batch 1024`) | 98.4%, 3.90e-3 | 98.8%, 2.33e-3 | 98.0%, 4.95e-3 |
| without them, `KEYHOLE_PAIRS=0` | 97.6%, 1.31e-2 | 99.2%, 3.23e-3 | 98.0%, 5.53e-3 |

  A long read's last bits move with any change of order (a near tie among a layer's picks then goes the
  other way), and each line is one sample. On the 4-bit-experts file the units fall inside the controls;
  on UD-IQ4_XS and UD-Q4_K_M in pieces of 2,048 above both of them, in pieces of 1,024 below; on the
  build before the row kernel UD-IQ4_XS's fell between them (98.8%, 4.91e-3 for 5.12e-3 and 4.48e-3). Two
  runs with the units kept the same 248,361,012 bytes, on each file.

#### Not done, not checked

- UD-IQ4_XS's experts by expert keep the row kernel: on the units they were measured (above) and taken
  out for that file. The other UD files' reads were timed on UD-Q4_K_M and UD-Q5_K_M, their long read
  followed on UD-Q4_K_M alone.
- The units' sum over a row's blocks is one chain of fused multiply-adds, with a larger error than the
  batch kernel's halving (kbench's largest 1.28e-7 for 3.92e-8); two or four chains added at the end would
  make it smaller, for more registers. Not tried.
- The output matrix keeps its kernel: a piece computes it for its last position.
- Why Flash-Next's experts are slower on the units was not looked into.
- Steps and short runs on the units, which would give a step's and a batch's positions the same bits on
  the new arithmetic, and change the gates' hashes once.
- The kernel at 63% of the units' rate: its work around the products (each output's conversions and sums
  a block) and the experts' down product's short walk (16 blocks).
- The kernels are written for this driver's subgroups of 64 threads, 4 components a thread; a kernel that
  finds another number writes NaN for every output, which a read shows at once. No other driver was
  tried. A served session, the unit tests and the gates beyond the 46-token ones above were not run here.

### The 4-bit-experts and 8-bit files' short pieces: gate and up by expert, with a step's bits (2026-12-11)

The section above left Qwen4-35B-A3B's 4-bit-experts file (IQ4_NL experts) and its 8-bit file (Q8_0) by position.
They part from a step in two places, found by reading the kernels and settled by a unit test:

- **Gate and up.** The long way's `experts_many` is the batch product's walk: 64 threads a row, a word's two
  dot products chained in fused multiply-adds and then multiplied by the scale in one more. A step's gate and up
  (`experts.rs` `gate_up`) take 32 threads a row, each on every 32nd word, and add a word by `level`: the scale
  fused with the sum of the word's two dot products. The two round otherwise at every word.
- **Down and the weighted sum.** A step's down (`kernels.rs` `DOWN_NL`) shares out the words of all of a
  position's experts among its 64 threads: each thread adds the weighted products of its word of every expert, one
  expert after another, and the 64 sums are halved. A position's experts are summed inside each thread's sum, so
  no way that computes an expert's down apart from the others' keeps those bits.

**Built.** On these two files (256 experts a layer; Flash-Next's 512 not taken, not measured) a piece of 64
positions or more and under `LONG` computes gate, up and the activation by expert, and keeps the step's down and
weighted sum by position (`qwen4_kernels::experts_in_by_expert`, `Qwen4::short_columns`): a workgroup takes R rows
of one expert for a column of up to 4 of its (position, pick) pairs, each thread asks for its word of the rows and
its scale once for the column and adds it into each pair's sums by the step's `level`, in the step's order of
words; each pair's 32 sums are halved as the step halves them, and its activation goes where the step's goes
(position, place among the position's VRAM experts), for the step's down to read. The test
`experts_in_by_expert_gives_a_steps_activations` (2,048 by 512, 8 picks of 12 experts at 6 positions) gives every
activation the step's bits, IQ4_NL and Q8_0. Where the tables have no room for a piece's pairs (a short batch's
buffers: four times its positions) the piece goes by position.

**The bits** (load lines without "NOT pinned"; the path forced on from 9 positions, the gate's halves of 23):

| check | hash |
|---|---|
| the 4-bit-experts gate as a batch of 46, from 9 | `7b1ae35bde8da98a` |
| the same as a step | `7b1ae35bde8da98a` |
| every piece trading (`--batch 46 --trades 0`, no `--still`), by position and from 9 | `401d9f82e94733f6`, `401d9f82e94733f6` |
| the long way (`--batch 46 --long 1`), the build before and this one | `37ceb692196c63f4`, `37ceb692196c63f4` |
| the 8-bit file's gate as a batch of 46, from 9 | `c01cb1a95f03ab1d` |

A pass with drafts at the default ([archive/writing-history.md](archive/writing-history.md#on-the-reference-pc), "The bits of a pass with drafts", on the
4-bit-experts file: the code prompt in pieces of 256, so halves of 128 by expert, then 64 tokens with the head,
`KEYHOLE_TRACE`): the trace `54b7040b3fc80081` (1,284 lines) and the same 64 tokens from the build before and this
one, the files the same. `cargo test`: 185 passed.

**The speed**, by position then by expert from 9, one rig job for each file (the command of the section
above, on the file; `--ram-gb 24` for the 8-bit file):

| pieces of S (halves) | the 4-bit-experts file, tok/s | the 8-bit file, tok/s |
|---|---|---|
| 64 (32) | 752.49, 780.80 (+3.8%) | |
| 150 (75) | 810.17, 875.94 (+8.1%) | 707.97, 738.18 (+4.3%) |
| 300 (150) | 825.58, 908.38 (+10.0%) | 679.89, 740.09 (+8.9%) |
| the 10,000-token chat prompt in pieces of 300, a context of 16,384 | 601.35, 633.74 (+5.4%) | |

Less than the K-quants' gain: down, a third of an expert's weights, is still read by position, and gate and up
keep the step's words of 32 threads a row. It wins already at halves of 32, so the threshold of 64 holds and could
be lower; it was not lowered (not measured below 32).

**Tried:** the step's own kernel looped over a column's pairs one after another in one workgroup, each pair as the
step computes it: the same bits, but 685 tok/s for 804 at S 150 and 720 for 801 at 300, the expert's rows read
from the cache after the first pair but no less work for the card, and fewer workgroups. A pair's sums must be
zeroed where the loop begins: the shader compiler zeroes a variable declared in a loop once, at the function's
start (the first such kernel gave the step's bits for a column's first pair only).

**Not checked:** a real session on these files; Flash-Next with the path (its experts are IQ4_NL at a width of 2,560).

### Even pieces: a lone piece and a short last one cut into a pair (2026-12-12)

A prompt went through the model in pieces of `--batch` (1,024 as the app serves) and then the rest, and the server's
calls took a request's tokens 2,048 at a time. A read of 1,300 tokens was thus a piece of 1,024 with no other to go
with it as a pair (it goes as its two halves) and a last piece of 276, read the short way, the GPU's work of each
position several times a long piece's (a pair of pieces of 300 reads at half a long read's rate, [../docs/benchmarks.md](../docs/benchmarks.md)).
Requests of 1,024 to 2,047 tokens held 23.5% of the read time of a recent served session on UD-Q5_K_M (14 of its 93
requests, 868 tok/s), and half of such requests end that way.

**Built** (`qwen4.rs`, `pieces`; `qwen4/batch.rs`; `server/request.rs`, `feed`): where the pieces of `--batch` would
leave a piece of 1,024 alone, followed by a last piece shorter than the shortest that goes in a pair (512), those two
are cut into two even ones, which go as a pair. Nothing else moves: pieces that pair already, and a short last piece
after a pair, are cut as before. The server's calls take the same pieces two at a time, so a request is cut as `run`
cuts the same tokens, and the next call's n-gram rows are read ahead for the pieces it will run. `KEYHOLE_EVEN=0`
cuts as before.

**The speed**, UD-IQ4_XS as the app starts it (`ENV` of [benchmarks.md](benchmarks.md#qwen4-35b-a3b)), the first N
tokens of the chat prompt from position 0 (`head -c $((4*N)) $C/qwen-keep/chat.bin`), two runs each in turn in one
rig job, the release 0.1.9 engine and this build:

```
env $ENV $E run $MUX $C4/warm-wiki-1200.bin FIRST-N.bin --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --batch B
```

| N | 0.1.9, `--batch 1024` (1,024 alone, the rest short) | 0.1.9, two even pieces by hand (`--batch` N/2) | this build, `--batch 1024` |
|---|---|---|---|
| 1,300 | 796.42, 741.91 tok/s | 844.63, 901.95 | **889.08, 924.18** |
| 1,500 | 785.39, 760.67 | 906.03, 862.15 | **958.98, 973.10** |

Each read includes the process's first read of the embedding table (some 0.2 s), so the reads' own gain is larger
than the 18 to 25% the table gives.

The code prompt (`engine/fixtures/qwen-code-prompt.bin`, 1,354 tokens) in the app's pieces of 1,024, the release 0.1.9
engine then main with this and the copy engine's moves (below), one rig job: 810.45 and 960.28 tok/s (a piece of 1,024
and the last 330, then two of 677). The chat prompt in pieces of 300, which this does not touch: 587.42 and 587.51.

**Tried and not kept:** every prompt in the fewest pieces of up to 1,024 as even as they can be. In a scripted session
(`lab/session.py session`, eight requests of Claude Code's shape, served as the app serves UD-IQ4_XS) its read of
2,103 tokens became three pieces of 701 (a pair and one alone) and took 2.10 s for 1.90 (a pair of 1,024 and a last 55
read the short way); with the rule above it is cut as before (1.98 s, the spread of two runs). Those 2,103 tokens
from position 0 read at 1,039.26 and 1,016.19 tok/s as a pair of 1,024 and a last 55, at 909.83 and 917.29 as two
pairs of 526. A pair whose pieces
differ is not slower: 1,600 tokens read at 995.88 and 975.80 tok/s as 1,024 and 576, 980.13 and 980.19 as two of 800;
1,900 at 1,038.23 and 1,045.50 as 1,024 and 876, 1,045.87 and 1,044.00 as two of 950.

**The bits:** the gate's batch of 46 is one piece either way: UD-IQ4_XS `verify ... --vram-gb 9 --still --batch 46`
printed `ccedd55e2892fec9`. A read cut otherwise is a long read whose last bits are its own (a long piece's sums
follow how the work is split, [docs/architecture.md](../docs/architecture.md)): in the session above the replies part
from the fourth request on, after a first read of 1,241 tokens that the server's places cut differently. Reads whose
pieces pair already (the 10,000-token chat prompt in pieces of 1,024, the reads of 50,000 and 100,000 tokens, the code
prompt in one piece) are cut as before, to the token.

**Deep in a context, UD-Q5_K_M** as the app starts it at a context of 262,144 (`KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`,
`--ctx 262144`, 4,017 experts in VRAM), the first 50,452 tokens of the 100,000-token prompt in pieces of 1,024, so that
its last 1,300 tokens are read after 49,152, `KEYHOLE_EVEN=0` then this build's cut, in one rig job: those last tokens
took 1.06 s as a lone piece of 1,024 and 0.38 s as a last piece of 276 (its halves), 1.44 s in all, and 1.16 s as a
pair of two of 650, a fifth less (the whole read 43.3 and 43.2 s).

**Not checked:** the other files (the rule is the same for each); a served session's reads beside its writing.

### A long piece's moves by the copy engine (2026-12-12)

**The question.** A piece that trades moves experts into VRAM at each layer (`moves.rs`, `move_up`): the ones it
picked most that VRAM lacks take the slots of the ones it picked least, some before the layer's experts and the rest
once the layer is computed (`settle`). Each move was packed by the CPU into wgpu's staging memory and copied by
wgpu's queue at its next submission (`write_buffer_with`): a copy in the queue's line, before the experts that read
its slot, while the queue computed nothing.

**Counted first.** `KEYHOLE_TIMES` now prints, for each piece, its moves a layer before its experts and after them,
and their MB a layer. UD-Q5_K_M with the app's settings at a context of 262,144 (`KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`;
12.3 GB of RAM locked, the PC having no more free, so 4,017 experts in VRAM and room for 5,318 in RAM: no move
arrives late, `late_on`), a prompt of 50,000 tokens of code in pieces of 1,024: 4.9 moves a piece's layer before its
experts and 8.1 after them on average over the 50 pieces, 29.9 MB a piece's layer at 2.3 MB an expert (the first
pair's first piece 31.5 and 12.5, 101 MB). With `KEYHOLE_TIMELINE=20`, the GPU's clock from the end of one piece's
layer up to its picks to the start of the other's experts, where the queue's copies stood, at the read's fifth pair:
1.11 ms before a pair's first piece's experts (its moves before them, and the second piece's after its layer before)
and 1.66 ms before the second's (the first's after the layer, the second's before), of a pair's layer of 39.99 ms:
2.8 ms, 7%, at some 21 GB/s.

**Built** (on by default; `KEYHOLE_READ_MOVES_DMA=0` gives the queue's copies, as before). Where the card has a copy
engine, a piece or pair that trades packs each move over the threads into RAM of the engine's own (room for 48
experts, 110 MB for UD-Q5_K_M's, taken at the first piece that trades), 16 at a time, and gives each chunk's copies to
a thread of its own (`moves.rs`, `Pieces`). The queue writes a count into a word in RAM after each run's layer of
experts and before each piece's or pair's first layer (`Gpu::write_word`); the thread has the engine copy a chunk once
the word says the queue has done all it was given before the chunk, so that no kernel before that point still reads a
slot the chunk writes, and sets an event once the copies are done. A layer's next experts, of either piece, wait on the
GPU for the event of the layer's last chunk (`pieces_wait`). Every move is copied before anything but a piece's layers
reads or moves what VRAM holds: before a piece or pair begins (`copied`), before a step (`arrive`), and at the end of a
read (`pieces_end`). The tables are written as before and at the same points, and each slot holds the bytes the
queue's copy wrote, packed by the same function, so every output is the same.

**The bits.**

| check | result |
|---|---|
| the chat prompt (10,000 tokens) in pieces of 1,024, context 16,384, 20 tokens written, `--save`: the build before (main `1566dd4` with the count line alone), this one with the switch off, and on; each with 4,515 experts in VRAM | the three files the same (`f36ed191d5001461`, md5's first 16 digits) |
| UD-Q5_K_M's gate as a batch of 46 (`--still`) | `bca5f6ec7b18dfa3`, all 1,840 picks |
| the same with every piece trading (`--batch 46 --trades 0`), the switch on (340 moves in 40 chunks through the engine) and off | `ecc2dbba54576305` both, all 1,840 picks |
| Flash-Next, `--batch 46 --trades 0` and `--still --batch 46` (3,255 experts in VRAM) | `af0aea7703ac6ea4` and `f6619eb5c28cdb77`, all 2,208 picks, KL 1.3e-9 |
| `cargo test` | 217 passed |

A first trio of the chat prompt's runs, where the build before had loaded 4,516 experts and the others 4,515, gave
the build before other bytes, as a hot set of another size does.

**The speed.** UD-Q5_K_M, the 50,000 tokens as above, one run in each of two rig jobs, the drive at 5.41 GB/s in the
load of both:

| | off | on |
|---|---|---|
| the read | 1,208.35 tok/s | **1,251.41** (+3.6%) |
| a pair's layer on the GPU's clock (`KEYHOLE_TIMES`, pairs 2 to 9) | 39.2 ms | 37.6 |
| of it from the first piece's picks to its shared expert (the copies, the second piece's experts and layer) | 21.0 | 19.2 |
| the CPU's experts waiting for the drive, ms a piece's layer, over the read | 1.42 | 1.59 |

A read this long on this file waits for the drive in some of its pairs, and how much moves from run to run by more than
the change does. Two runs in one rig job, the switch off then on: 1,210.49 and 1,202.68 tok/s, the second waiting for
the drive 2.42 ms a piece's layer for 1.35, from its twelfth pair on; on then off, the drive at 4.74 and 4.70 GB/s in
the loads: 1,181.73 and 1,133.87, waiting 2.95 and 3.60. In the pairs 2 to 9 the pair's layer is 37.6 to 38.4 ms in the
three runs on, 39.2 and 39.3 in two runs off, and 41.3 off in the job whose drive was slow. With
`KEYHOLE_TIMELINE=20` at the fifth pair, the build before against this one: 1.11 and 0.12 ms before the first piece's
experts, 1.66 and 0.38 before the second's, a pair's layer 39.99 and 38.35 ms. The rest of the 2.8 ms did not come
back: the layers up to their picks take 0.1 to 0.3 ms longer each while the engine copies beside them (11.37 and
11.40 ms against 11.57 and 11.55), and the GPU waits for each event and each count behind a barrier.

UD-IQ4_XS, the same read, off then on in one rig job: 1,178.42 and 1,194.59 tok/s (+1.4%), a pair's layer 40.1 and
40.0 ms. Its pairs wait for the CPU's experts (the GPU idle 2.3 to 3.0 ms a layer before the next layer), and the moves
after a pair's second piece's layer already went to the copy engine by the mover (RAM holds every expert VRAM lacks:
`move_up_late`), so the 0.3 ms less on the GPU before the shared expert shows little in the read.

The chat prompt in pieces of 1,024 (the runs of the bits above): 1,151.04 and 1,143.30 tok/s on, 1,105.51 and
1,106.19 off, 1,114.73 and 1,101.77 the build before (the mean on +3.6% over the mean of the other four).

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1
KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 KEYHOLE_TIMES=1 $E run $MU5 $C4/warm-wiki-1200.bin PROMPT --tokens 2 --ram-gb 16 --head $HEAD4Q --draft 8 --ctx 262144 --batch 1024
# with KEYHOLE_READ_MOVES_DMA=0 for off; KEYHOLE_TIMELINE=20 for the GPU's moments; and the same with $MUX
KEYHOLE_TIMES=1 $E run $MU5 $C4/warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 20 --ram-gb 16 --head $HEAD4Q --draft 8 --ctx 16384 --batch 1024 --save OUT.bin
$E verify $MU5 $C4/warm-wiki-300.bin $CQ/q5km/model-check-prose.bin --vram-gb 9 --batch 46 --trades 0     # and --still
$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --batch 46 --trades 0      # and --still
```

**Not checked:** Flash-Next's long reads (its gates alone), and the 4-bit-experts and 8-bit files' (Flash-Next's gate
covers the IQ4_NL experts' packing); a real session; a card without a copy engine, where nothing changes. The main
thread never waited for room in the engine's RAM over the 50,000 tokens, and 7 ms in all over the chat prompt.

### A long piece's delta rule by chunks (2026-12-12)

At a full context's load a long read of Qwen4-35B-A3B waits for the GPU on its pairs' layers, and of the GPU's part of a
piece of 2,048 positions the delta rule took 0.101 ms a position of 0.95 (`engine timing`, below): 6.9 ms of each of
the 30 linear-attention layers. Its kernel for pieces (`delta_chunks`) walks a run's positions one after another, a
workgroup a value head: 32 workgroups for the card's 80 compute units, each waiting at every position for the one
before. This section computes it in chunks (`engine/src/qwen4_kernels/delta_chunk.rs`), the form the delta rule's
paper gives for long sequences (Yang et al., arXiv 2406.06484, in [prior-art.md](../docs/prior-art.md)) and the
model's own reference code takes (transformers' `torch_chunk_gated_delta_rule`).

**In short:**
- **Three kernels for runs of 512 positions or more** (`KEYHOLE_DELTA_CHUNK=0`: never; `KEYHOLE_DELTA_CHUNK_FROM=N`,
  at least 9: from N positions): for every value head and chunk of 32 positions at once, the part of a chunk that
  does not depend on the state before it; then a workgroup a value head and block of 16 of its 128 columns (256
  workgroups on Qwen4-35B-A3B, 384 on Flash-Next) walks the chunks in order with that block of the state; then the
  gated norm, a workgroup a position and head. Steps, checking runs and pieces under 512 positions keep their
  kernels, so every gate prints its hash as before. No VRAM is taken: the chunks' numbers go where the convolution
  has already read the projection's q, k and v.
- **The GPU's part** of a piece of 2,048: the delta rule 0.101 → **0.025** ms a position (6.9 → 1.7 ms a layer), the
  whole 0.95 → 0.90.
- **A pair's balance priced anew.** A long piece of a pair gives the GPU's scratch as many of RAM's experts as leave
  the CPU no longer than the GPU (`BALANCE_UP`, 2026-12-08, before the matrix units), which priced a piece's layer up to
  its picks at 16 to 17 µs a position; it took 11.0 µs before this change and 9.0 to 9.6 µs with it, so the CPU was
  given experts the GPU would have finished sooner, and with the chunks the pair waited for the CPU. Where the other piece's delta rule
  goes by chunks it is priced at 8.8 µs (`BALANCE_UP_CHUNKED`; `KEYHOLE_BALANCE_UP=MS` sets it).
- **The read of 50,000 tokens at a full context's load**, without the chunks and with them and the new price, on the
  code of this record's last runs (with a long piece's moves by the copy engine, two sections before): UD-IQ4_XS
  1,231.47 → **1,441.09** tok/s (+17.0%; +15.2% and +17.9% on the code before). UD-Q5_K_M no faster there (1,214.63 and
  1,240.16 without, 1,208.30 and 1,231.81 with), where one pair on the code before gave +14.6% and four pairs before the
  copy engine's moves +0.9 to +5.6%: its pair waits for the CPU's experts, and the GPU's shorter layer turns into a
  longer wait. The 4-bit-experts file 1,281.62 → 1,383.49 (+7.9%, before the copy engine's moves). The new price alone,
  without the chunks, read UD-IQ4_XS at 1,311.64.
- **The bits:** in a unit test the chunks' outputs and states are nearer f64 than `delta_runs'`, over 75 positions
  and over 1,024; with the chunks forced from 9 positions the 46-token gates keep every pick with the KL of record on
  UD-IQ4_XS, UD-Q5_K_M and Flash-Next; a long read with them follows the build without them within the controls before
  the copy engine's moves and above them after (KL 1.05e-2 for 2.6e-3 to 4.3e-3); two runs keep the same bytes.

#### The arithmetic

Within a chunk of n positions from the state S₀ before it, with g_r = A softplus(a_r + dt) the log of position r's
decay, β_r, q̂_r and k̂_r as the walk takes them, γ_r = exp(g_0 + ... + g_r) and e_rs = exp(g_{s+1} + ... + g_r):

- δ_r = β_r (v_r − γ_r S₀ᵀk̂_r − Σ_{s<r} e_rs (k̂_r·k̂_s) δ_s), a lower-triangular system: (I + A) Δ = B V − B Γ K̂ S₀,
  with A_rs = β_r e_rs (k̂_r·k̂_s) below the diagonal. With T = (I + A)⁻¹, U = T B V and W = T B Γ K̂: Δ = U − W S₀.
- o_r = γ_r S₀ᵀq̂_r + Σ_{s≤r} e_rs (q̂_r·k̂_s) δ_s, and the state after the chunk is γ_{n−1} S₀ + Σ_s e_{n−1,s} k̂_s δ_sᵀ.

T, U, W and the products e_rs (q̂_r·k̂_s) depend on the chunk alone, so `delta_chunk_prep` computes every chunk of
every head at once (256 threads a head and chunk; T by forward substitution, a thread a column held in registers).
Only Δ, the outputs and the state follow the chunks in order, and each of a head's 128 columns of the state goes its
own way through them, so `delta_chunk_walk` holds 16 columns a workgroup. Each decay is the exponential of a sum of
logs of one sign (every g is at most 0), added from the position nearest r: nothing overflows, and no factor is the
difference of two large running sums (the reference code subtracts them). Every sum is added in one fixed order, so a
run gives the same bits every time; they are not a step's bits, nor `delta_chunks'`.

The ring of the state's copies (what a run can be taken back to, `RING`) is kept as `delta_runs` writes it: a run's
positions before the ring's first go in chunks of 32, the last perhaps shorter, and each position from there is a
chunk of one, so the state after each position the ring keeps is a chunk's, written into its copy.

The numbers go over what nothing reads after the delta rule: W, a row of the chunk's products and three numbers
(γ_r / |q_r|, e_{n−1,r} / |k_r| and γ_{n−1}) over the projection's q, k and v, 164 of its 256 floats a value head on
Qwen4-35B-A3B (213 on Flash-Next), and U over the convolved v. The load takes the chunks only where the projection has
that room.

#### The kernels' cost

`engine timing`, `KEYHOLE_DELTA_CHUNK=0` and the default in one rig job, on UD-IQ4_XS (it now prints the delta rule's
kernels apart, as it prints the products'):

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share
KEYHOLE_DELTA_CHUNK=0 $E timing $MUX $C4/warm-wiki-1200.bin --batch 2048 --ctx 8192 --ram-gb 16    # then without the switch
```

| a piece of 2,048, ms a position over the 30 layers | without the chunks | with them |
|---|---|---|
| the delta rule | 0.101 (`delta_chunks`) | 0.025: `delta_chunk_prep` 0.009, `delta_chunk_walk` 0.014, `delta_chunk_norm` 0.002 |
| the GPU's part of the piece | 0.95 | 0.90 |

How it came, each a timing of this kind:
- The first build: the prep 0.013, the walk 0.028.
- The walk with each chunk's keys, products and numbers in workgroup memory (33 KB a workgroup): 0.035. The card then
  held fewer of the walk's 256 workgroups at once. Laid out to take 17 KB (half the threads on the positions' X and Y,
  the other half on the chunk's numbers, then on the state): 0.025.
- With parts of the kernels cut out one at a time (wrong numbers, for the timing alone): the walk's update of the state
  cost 0.013 of its 0.025, the prep's triangular solve 0.004 of its 0.013. The driver's machine code (`kbench isa
  delta_chunk_walk`) waited for each key's read before its terms, the reads being behind conditions; read four at a
  time with no condition between, the walk took 0.014. The prep's reads asked for at once and its solve a column in
  registers, with no barrier a row: 0.009.
- Eight reads at a time in place of four: the walk 0.016.

#### The read

A prompt of 50,000 tokens of code at a full context's load, the app's flags, two tokens written:

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
KEYHOLE_TIMES=1 KEYHOLE_DELTA_CHUNK=0 $E run $MU5 $C4/warm-wiki-1200.bin PROMPT --tokens 2 --ctx 262144 --batch 1024 --ram-gb 16 --head $HEAD4Q --draft 8
# and without KEYHOLE_DELTA_CHUNK=0, in the order the table gives, one rig job a line; the same with $MUX and $MQ4E
```

With the chunks and the balance as it was (the first build), tok/s:

| UD-Q5_K_M, in this order | without | with |
|---|---|---|
| without, then with | 1,149.13 | 1,194.07 |
| with, then without | 1,185.16 | 1,195.68 |
| without, then with | 1,156.70 | 1,220.93 |

The pairs point the same way, +3.4% on their means; the second run of a job was the faster by a few percent whichever
it was. UD-IQ4_XS read at 1,194.57 without and 1,195.59 with: no gain. On the GPU's clock (KEYHOLE_TIMES, the means of
the read's 25 pairs) a piece's layer up to its picks took 9.4 ms for 11.4, but the time from a pair's experts by
expert to its next layer, where the GPU waits for the CPU's experts, grew from 2.8 to 4.6 ms: the balance had given
the CPU the experts the GPU now had time for. With the price of its layer at 9.2 µs a position
(`KEYHOLE_BALANCE_UP=0.0092`), UD-IQ4_XS read at 1,430.14 tok/s for 1,204.42 in the same job, and that wait was 0.84
ms. The price taken (8.8 µs and the depth's as before) is fitted to the read's pairs, whose layer up to its picks took
8.98 µs a position at 3,000 positions and 9.57 at 48,000.

The final build, the default against `KEYHOLE_DELTA_CHUNK=0` (which keeps the price as it was), tok/s and the means of
the pairs' layers on the GPU's clock:

| 50,000 tokens | without | with | a pair's layer, ms | up to the picks (piece A), ms | the wait for the CPU, ms |
|---|---|---|---|---|---|
| UD-IQ4_XS (with, then without) | 1,199.97 | **1,415.34** (+17.9%) | 39.88 → 33.92 | 11.37 → 9.74 | 2.74 → 0.99 |
| the 4-bit-experts file (without, then with) | 1,281.62 | **1,383.49** (+7.9%) | 37.54 → 34.76 | 10.71 → 8.96 | 1.00 → 1.00 |
| UD-Q5_K_M (without, then with) | 1,149.82 | **1,188.69** (+3.4%) | 42.33 → 40.86 | 11.27 → 9.40 | 2.58 → 3.34 |

Of UD-IQ4_XS's gain, the price alone gives part: without the chunks and the price at that build's own layer
(`KEYHOLE_DELTA_CHUNK=0 KEYHOLE_BALANCE_UP=0.0106`), 1,311.64 tok/s, and the default after it in the same job 1,404.32.
UD-Q5_K_M's pairs still wait 3.3 ms a layer for the CPU with the new price: why was not looked into.

**On the code with the copy engine's moves** (the section before this one), the same commands, the default against
`KEYHOLE_DELTA_CHUNK=0` in one rig job each:

| 50,000 tokens | without | with | a pair's layer, ms | up to the picks (piece A), ms | the wait for the CPU, ms |
|---|---|---|---|---|---|
| UD-IQ4_XS (without, then with) | 1,237.49 | **1,426.14** (+15.2%) | 38.63 → 33.62 | 11.41 → 9.88 | 2.38 → 1.29 |
| UD-Q5_K_M (with, then without) | 1,161.17 | **1,330.85** (+14.6%) | 41.97 → 36.30 | 11.39 → 9.55 | 2.96 → 2.04 |

And on the code after main's next commits (the matrix units' limbs made once, measured and not taken), the last runs
of this record:

| 50,000 tokens | without | with | a pair's layer, ms | up to the picks (piece A), ms | the wait for the CPU, ms |
|---|---|---|---|---|---|
| UD-IQ4_XS (without, then with) | 1,231.47 | **1,441.09** (+17.0%) | 38.83 → 33.31 | 11.46 → 9.94 | 2.53 → 0.97 |
| UD-Q5_K_M (without, then with) | 1,214.63 | 1,208.30 (-0.5%) | 40.05 → 40.22 | 11.42 → 9.49 | 2.18 → 3.78 |
| UD-Q5_K_M (with, then without) | 1,240.16 | 1,231.81 (-0.7%) | 39.16 → 39.45 | 11.52 → 9.52 | 1.74 → 3.41 |

UD-IQ4_XS's gain holds over every pair. UD-Q5_K_M's does not: its run without the chunks went from 1,161.17 to 1,214.63
and 1,240.16 between those two codes, and in its last pairs the 1.9 ms its piece's layer saves become as much more wait
for the CPU's experts. Its one pair of +14.6% is not repeated; why its wait moves so was not looked into.

#### The bits

- **A unit test** (`delta_rule_by_chunks_as_written_down`): a run of 75 positions from a state that is not zero, in a
  ring of three copies, at Qwen4-35B-A3B's shapes, against the steps in f64: the outputs off by 1.31e-6 at most and the
  copies of the state after the last three positions by 4.08e-8, where `delta_runs` on the same run is off by 2.32e-6
  and 5.13e-8; the same bits run again.
- **The gates at the default**, on the final build: `verify ... --vram-gb 9 --still --batch 46` UD-IQ4_XS's
  `ccedd55e2892fec9` (and so a token at a time), UD-Q5_K_M's `bca5f6ec7b18dfa3`, Flash-Next's `f6619eb5c28cdb77`, as of
  record; on the first build also Flash-Next's going back (`engine back ... --batch 4 --tokens 8 --at 40`), the same
  bits at 9 of 9 rows and `2ccb92608d152a86`.
- **The 46-token gates with the chunks forced** (`KEYHOLE_DELTA_CHUNK_FROM=9`) against the lab's reference. A piece of
  46 goes as its two halves of 23 by default, so the chunks were checked both on runs of 23 (one chunk each, the second
  from the first's state; `--batch 23` with `KEYHOLE_DELTA_CHUNK_FROM=23` gave the same) and on one run of 46
  (`KEYHOLE_HALVES_FROM=0`: chunks of 32 and 14):

| | UD-IQ4_XS | UD-Q5_K_M | Flash-Next |
|---|---|---|---|
| one run of 46 | all 1,840 picks, KL -1.0e-9, `01a11c67db17c1b3` | all 1,840, -2.2e-10, `5c6f3752855d2a8c` | all 2,208, 1.3e-9, `76806f05fe70cb5b` |
| runs of 23 | all 1,840, -1.0e-9, `8b62c19f58948749` | all 1,840, -2.2e-10, `4926f4708ad141b7` | all 2,208, 1.3e-9, `dc22329ad37975de` |

  The final build gave UD-IQ4_XS's one run of 46 the same hash as the first build; the others ran on the first build,
  whose kernels' sums the final build keeps (it names four of the prep's terms by their components and changes the
  balance, which no 46-token gate reaches).
- **A long read** (UD-IQ4_XS, the chat prompt of 10,000 tokens, `$C/qwen-keep/chat.bin`, pieces of 1,024 at the read's
  flags above, then 250 tokens written; `--tokens 250` in place of 2): a run with `KEYHOLE_DELTA_CHUNK=0` keeps its reply
  (`--save`), and runs follow it (`--follow`: the share of its most likely token and the mean KL over the 249 tokens
  after the first). The controls are the build without the chunks with only its sums in another order:

| following the kept run without the chunks | the same most likely token | KL |
|---|---|---|
| the final build | 96.8% | 1.58e-2 |
| the final build, pieces of 2,048 | 97.2% | 1.66e-2 |
| the chunks with the balance as it was | 98.4% | 1.45e-2 |
| the same, pieces of 2,048 | 98.0% | 1.99e-2 |
| without the chunks, `KEYHOLE_PAIRS=0` | 98.0% | 1.48e-2 |
| without the chunks, pieces of 2,048 | 97.6% | 1.57e-2 |
| without the chunks, the price of the balance at 10.6 µs | 97.2% | 1.30e-2 |

  Each line is one sample. The final build's KL falls inside the controls' and its share one token below their lowest
  once. This reply's distances are larger than the matrix units' section's on the same prompt (2.3e-3 to 4.0e-3 on
  UD-IQ4_XS, there with fewer of the app's flags), for the controls as for the change; which flag makes the
  difference was not looked into. Two runs of the final build kept the same 248,361,012 bytes, and two of the first
  build.

  On the code with the copy engine's moves, which holds a few more experts in VRAM (5,707 to 5,710 for 5,591) and so
  reads other bits, the same check from a kept run of that code without the chunks:

| following the kept run without the chunks, with the copy engine's moves | the same most likely token | KL |
|---|---|---|
| the chunks | 97.6% | 1.05e-2 |
| the chunks, pieces of 2,048 | 96.0% | 1.15e-2 |
| without the chunks, `KEYHOLE_PAIRS=0` | 98.8% | 4.31e-3 |
| without the chunks, pieces of 2,048 | 99.2% | 2.60e-3 |
| without the chunks, the price of the balance at 10.6 µs | 98.8% | 4.23e-3 |

  Here the chunks are above every control, at 2.4 to 4.4 times their KL: the walk and the chunks round differently in
  every linear-attention layer, where the controls change only the order of the experts' sums. Which of the two is
  nearer the model on a long text was not measured. In the unit test, on random inputs, the chunks are the nearer to f64
  over 1,024 positions as over 75 (outputs off by 2.06e-6 for `delta_runs'` 3.11e-6, the kept states by 4.30e-8 for
  4.46e-8; over 300, 1.92e-6 for 3.11e-6; the test's count set by hand for those runs). That code's load holds a count
  of VRAM experts that varies from run to run (5,697 to 5,710 in these runs, with the chunks or without), and two loads
  of 5,697 and 5,708 gave other bytes, as any two hot sets do; with the hot set pinned (`--vram-gb 9`: 5,281 experts)
  two runs with the chunks kept the same 248,361,012 bytes.

#### Not done, not checked

- UD-Q5_K_M's read waits for the CPU's experts, with the new price or without it, and gains nothing in the last pairs;
  whether the balance reaches its experts, and why its wait moves from run to run, was not looked into.
- Whether the chunks or the walk is nearer the model on a long real text: the lab's reference was not run past the
  46-token gates.
- The price of the build without the chunks (`BALANCE_UP`) is the old one: at its own layer's time it read UD-IQ4_XS at
  1,311.64 tok/s for 1,199.97. That build is now what `KEYHOLE_DELTA_CHUNK=0` turns back to, and was left as it was.
- Flash-Next's long reads take the chunks too (the balance is not used on its experts): only its 46-token gates were
  run with them; its read, which waits for the CPU's experts and the drive, was not timed or followed.
- The 8-bit file was not run; the 4-bit-experts file's read was timed but not followed; reads of other lengths and
  pieces (`KEYHOLE_LEND`), deeper contexts, a served session and the app were not run.
- The chunk of 32 positions and the block of 16 columns were not varied: the kernels' threads are laid out for them.
- Other cards and drivers. The prep takes 42 KB of workgroup memory a workgroup; no subgroup operations.

### UD-Q5_K_M's long read: the scratch from RAM and the balance (2026-12-13)

The section before this one left UD-Q5_K_M's 50,000-token read no faster with the delta rule by chunks: its pairs waited
for the CPU's experts, and why was not looked into. The balance (`scratch_choice`, 2026-12-08), which gives a long
piece's scratch as many of RAM's experts as leave the CPU no longer than the GPU, never ran on this file. It runs only
where the GPU lays the scratch out from the store's RAM itself (`Direct`, `qwen4/direct.rs`), and the lay-out kernel took
no Q6_K, whose blocks of 210 bytes are not whole words: UD-Q5_K_M's experts' down is Q6_K in every layer
([docs/quants.md](../docs/quants.md)). So every long piece of this file went with the fixed threshold of 32 positions,
its scratch packed by the CPU.

**In short:**
- **Four changes**, each on by default with a switch: the lay-out kernel takes Q6_K's blocks two at a
  time (`KEYHOLE_SCRATCH_Q6K=0`), so UD-Q5_K_M, UD-Q5_K_XL, UD-Q6_K_XL and all of UD-Q4_K_M's layers get the scratch from
  RAM and the balance; the balance prices the CPU's K-quant experts by their bytes (`KEYHOLE_BALANCE_BYTES=0`), since
  UD-Q5_K_M's took the CPU more than UD-IQ4_XS's prices said; the scratch is laid out from RAM while VRAM holds less
  than half of the experts, not only below a third, on the K-quant files whose experts are larger than UD-IQ4_XS's (UD-IQ4_XS
  and the IQ4_NL experts keep the third; `KEYHOLE_SCRATCH_SHARE=N` sets 1/N for every file); and RAM's slots the GPU
  has read are freed as each piece of its work is done (`KEYHOLE_SCRATCH_EARLY=0`).
- **A session-shaped read of 50,000 tokens** (the chat prompt five times over) at a context of 262,144, with the RAM the
  app gives UD-Q5_K_M on this PC, against main `bfe0dd5`'s code (this build with the switches): UD-Q5_K_M 1,068.3 →
  **1,124.1** tok/s on the means of four rig jobs, two in each order (+5.2%; the pair's layer 45.0 to 48.1 ms → 43.3 to
  44.3, the GPU's wait for the CPU 5.8 to 7.1 → 3.9 to 4.3), UD-Q4_K_M 1,268.8 → **1,329.7** (+4.8%, two jobs). Against
  main `6c309e3`'s executable, before its cheaper call of the CPU's experts, the same changes but the fourth gave
  UD-Q5_K_M +10.5% and +6.9% and UD-Q4_K_M +11.0%.
- **Where the GPU is a pair's bound** nothing moves: UD-Q5_K_M on 50,000 tokens of this repository's text read at
  1,388.43 tok/s for main's behaviour's 1,373.40 in one rig job (the CPU, with VRAM's experts lent to it, computing 11.5
  ms a piece-layer for 9.3). UD-IQ4_XS, 5,800 experts in VRAM at that load, its pairs waiting for the GPU, keeps main's
  path: its prices are as before, and the RAM is not taken above half the experts in VRAM (one read of the
  session-shaped text at 1,342.70 tok/s, where main's behaviour read it at 1,334.23 and 1,389.98 in two other jobs).
- **The record's own command** (`--ram-gb 16`) leaves UD-Q5_K_M's store 12.3 GB, 5,318 experts, and 827 of the model's
  experts in neither VRAM nor RAM: that read waits for the drive (3.1 and 5.0 ms a piece-layer in the runs of the
  section before), and RAM then holds under three quarters of the experts, where `Direct` is not made. Nothing changes
  there.

#### Where the time went

The commands are the section before's, with `--ram-gb 20`: what the app gives UD-Q5_K_M at a context of 262,144 on this
PC (`app/fit.mjs`; a real session in the app's chat locked 16.3 GB for experts and 3.69 GB for the
old keys, the same split).
`PROMPT` is the first 50,000 tokens of this repository's text (as before), or the session-shaped text: the 10,000-token
chat prompt (`$C/qwen-keep/chat.bin`: a system prompt with tools, a conversation, tools' results) five times over
(`for i in 1 2 3 4 5; do cat $C/qwen-keep/chat.bin; done > chat5.bin`), whose picks VRAM serves at 80 to 87% a piece where it
serves 87 to 96% of the repository's text's, nearer a session's long pieces (60 to 76%).

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
KEYHOLE_TIMES=1 $E run $MU5 $C4/warm-wiki-1200.bin PROMPT --tokens 2 --ctx 262144 --batch 1024 --ram-gb 20 --head $HEAD4Q --draft 8
# UD-Q4_K_M the same; UD-IQ4_XS with --ram-gb 16, as the section before; KEYHOLE_TIMELINE=20 for the counts of each side's experts
# main's behaviour: KEYHOLE_SCRATCH_Q6K=0 KEYHOLE_BALANCE_BYTES=0 KEYHOLE_SCRATCH_SHARE=3 (KEYHOLE_SCRATCH_EARLY changes nothing there)
```

On main's executable (`6c309e3`), the means of the pairs whose pieces are both 1,024 positions, from the fifth pair on
(ms a layer; on the GPU's clock the pair's layer and the time from a piece's experts by expert to its next layer, where
the GPU waits for the CPU; on the CPU's clock the CPU's experts of a piece, and of it the computing):

| read | tok/s | a pair's layer | the GPU's wait | the CPU's experts (computing) | the scratch's packing |
|---|---|---|---|---|---|
| UD-Q5_K_M, this repository's text | 1,380.49 | 35.8 | 0.95 | 10.3 (9.3) | 0.2 |
| UD-IQ4_XS, the same (`--ram-gb 16`) | 1,426.04 | 34.7 | 0.79 | 11.4 (10.5) | 0.0 |
| UD-Q5_K_M, the session-shaped text | 1,037.26 | 47.6 | 7.02 | 18.2 (15.3) | 1.0 |
| UD-Q5_K_M, 100,000 tokens of this repository's text: its pairs past 84,000 positions | 1,315.09 (the read) | 44.0 | 4.46 | 16.1 (13.7) | 0.7 |
| a real session in the app's chat, this file, its 17 pairs of 1,024 positions and more | | 45.1 | 6.32 | 14.4 (13.3) | 3.0 |

So at the app's RAM the repository's text keeps UD-Q5_K_M's pairs on the GPU, as UD-IQ4_XS's, and a session's text, or
a context past the cache of 81,920 positions, puts them on the CPU. With `KEYHOLE_TIMELINE`, the CPU's clock of the
session-shaped read (on a build with changes 1 and 3 below and the prices as before) showed the CPU never idle: a
pair's layer of 44 ms was the CPU's two pieces' experts (15.2 and 16.5 ms), the second piece's moves into VRAM before its experts (4.9 ms) and some 7 ms of
picks read back, tables, the scratch and sums written, while the GPU waited 3.8 and 8.4 ms for the two pieces' sums.

#### What was built

1. **Q6_K in the lay-out kernel** (`direct.rs`, `KSPLIT`, `KqLayer::of`). Two blocks of Q6_K are 420 bytes, 105 whole
   words: a workgroup takes 16 blocks as 8 such pairs, writes each block's first 208 bytes to the matrix's first part (the
   second block's shifted by half a word) and the two d's in one word of its second part, as `kquant_kernels::pack` lays
   them out. The unit test `the_kq_kernel_lays_out_what_pack_expert_does` checks the bytes against `pack_expert` for
   Q5_K, Q5_K, Q6_K, for Q6_K three times and for IQ4_XS, IQ4_XS, Q6_K. Where RAM holds three quarters of the experts or
   more (`Direct::new`, as before), `Direct` is now made for these files, and with it the balance runs on their pairs.
2. **The CPU's prices by an expert's bytes** (`batch.rs`, `Qwen4::balance`). With `KEYHOLE_TIMELINE=20` the
   session-shaped read's 48 piece-layers gave the CPU's experts and pairs a piece-layer (113 to 127 experts, 1,046 to
   1,278 pairs) and their time computing (14.0 to 16.5 ms): fitted, 0.0221 ms an expert and 0.0106 a pair (0.22 ms off
   at the root of the mean square), or 0.0119 a pair at 0.009 an expert (0.26 off); the balance priced 0.009 and 0.0088,
   UD-IQ4_XS's. So it saw the CPU done 3 to 4 ms sooner than it was and gave the scratch 2 to 12 experts a piece-layer.
   The K-quants' CPU prices are now UD-IQ4_XS's times the layer's expert's bytes over UD-IQ4_XS's 1,703,936: 1.351 for
   UD-Q5_K_M (0.0122 and 0.0119), 1 for UD-IQ4_XS, whose split is as before. The GPU's price was not changed (below).
3. **The scratch from RAM below half the experts in VRAM** (`direct.rs`, `few_in_vram`). Since 2026-12-07 the GPU took
   the store's RAM and laid the scratch out from it only while VRAM held less than a third of the experts, a rule made
   before the balance, when a fixed threshold of 24 or 32 positions lost 1.6 to 3.5% at the default load. UD-Q5_K_M
   holds 4,171 of 10,240 at a context of 262,144 (UD-Q4_K_M 4,776), so the CPU packed its scratch, 0.5 to 3.7 ms a
   piece-layer. Now the RAM is taken at the first long piece below half, and the balance sizes the scratch. At any count
   (`KEYHOLE_SCRATCH_SHARE=1`) UD-IQ4_XS, 5,800 in VRAM, its pairs waiting for the GPU and its scratch near empty,
   gained nothing: 1,417.19 tok/s for 1,415.68 on this repository's text; on the session-shaped one 1,358.75 for
   1,369.59 and 1,286.56 for 1,389.98 without change 4, 1,308.49 for 1,334.23 with it (one rig job each, the first two
   before the merge with `bfe0dd5`). The driver took
   10.7 GB of the 13.9 asked for, in 10 pieces in 4.6 to 6.0 s on its thread beside the read's first 6,144 positions:
   with the old keys' 3.69 GB of RAM the GPU reaches no more, and an expert in a slot past it is packed.
4. **RAM's slots freed as the GPU's work is done** (`direct.rs`, `Direct::read_done`). A run's slots that the GPU reads
   for the scratch stayed marked until the GPU had done all the run was given, which in a pipelined read it seldom has,
   so that a read from the drive into such a slot (`Store::empty`) would wait for the GPU's latest work. Each piece of
   work now keeps its event and slots, and the slots of the work that is done are freed at once, but for those that work
   of either run not yet done still reads. Which slot an expert takes is as before. Measured at any count
   (`KEYHOLE_SCRATCH_SHARE=1` then), where UD-IQ4_XS read at 1,286.56 tok/s for main's 1,389.98, waiting 2.0 and 3.0 ms
   a piece-layer for the drive for 0.9 and 1.4: in one rig job, 1,274.50 with `KEYHOLE_SCRATCH_EARLY=0` (waiting 2.1
   and 3.0) and 1,373.26 with the change (1.0 and 1.5); in another job with the change, 1,308.49 (1.9 and 2.7). What it
   removes is not settled: a count of the store's writes that waited for the GPU (`writes into slots the GPU might still
   read`, printed at the end of a run) gave 2 in each run of the first job, 4.5 ms in all, so the waits are not those
   writes'; on UD-Q5_K_M the drive's waits stayed where they were with it (below). It moves no bit and is kept; below
   half the experts in VRAM, where the scratch is now laid out from RAM, it was not measured apart.

#### The read

This build (merged with main `bfe0dd5`, the CPU's experts' call made cheaper) with main's behaviour by the switches
against its default, one rig job a line, the two runs of a line in its order; tok/s and, on the clocks, the means of the
pairs from the fifth on:

| 50,000 tokens | first | second | a pair's layer, ms | the GPU's wait, ms | the CPU computing, ms a piece | waiting for the drive, ms a piece |
|---|---|---|---|---|---|---|
| UD-Q5_K_M, session-shaped, main's then this (changes 1 to 3) | 1,091.14 | **1,148.32** (+5.2%) | 45.8 → 43.3 | 6.2 → 3.9 | 15.3 → 12.2 | 0.9, 1.2 → 2.5, 2.7 |
| the same, this then main's | **1,114.93** | 1,040.47 (+7.2%) | 47.7 → 44.2 | 7.0 → 4.3 | 14.9 → 12.1 | 2.2, 2.5 → 2.9, 3.2 |
| the same, main's then this (changes 1 to 4) | 1,107.17 | 1,110.78 (+0.3%) | 45.0 → 44.3 | 5.8 → 4.2 | 15.0 → 12.2 | 0.9, 1.2 → 2.8, 3.4 |
| the same, this then main's (changes 1 to 4) | **1,122.38** | 1,034.59 (+8.5%) | 48.1 → 44.1 | 7.1 → 4.3 | 14.9 → 12.2 | 2.4, 2.7 → 2.8, 3.1 |
| UD-Q4_K_M, session-shaped, this then main's (changes 1 to 3) | **1,330.90** | 1,271.11 (+4.7%) | 39.2 → 37.1 | 3.2 → 2.0 | 12.9 → 11.7 | 1.1, 1.3 → 1.2, 1.5 |
| the same, main's then this (the final build) | 1,266.50 | **1,328.56** (+4.9%) | 39.3 → 37.2 | 3.3 → 1.9 | 12.9 → 11.7 | 1.1, 1.4 → 1.2, 1.5 |
| UD-Q5_K_M, this repository's text, this then main's (the final build) | 1,388.43 | 1,373.40 (+1.1%) | 36.1 → 35.5 | 1.0 → 0.8 | 9.3 → 11.5 | 0.4, 1.1 → 0.3, 0.6 |
| UD-IQ4_XS, session-shaped, the final build alone (main's path at 5,794 experts in VRAM) | 1,342.70 | | 37.3 | 1.6 | 11.2 | 1.5, 2.2 |

The columns after the second give main's behaviour → this build's, whichever ran first; the drive's waits are the
first and second pieces'. The builds of the lines: "changes 1 to 3" laid the scratch out from RAM at any count of
experts in VRAM, which for these two files (4,171 and 4,776 of 10,240) is what the final rule of a half does; "changes
1 to 4" added the early freeing; the final build is this record's last commit. Main's behaviour is each build's own with
its switches. UD-Q5_K_M's four reads: main's behaviour 1,068.3 tok/s on their mean, this build 1,124.1
(+5.2%). In every one of them this build's pairs are 0.7 to 4.0 ms a layer shorter, the GPU waits 1.6 to 2.8 ms a layer
less for the CPU, and the CPU computes 2.7 to 3.1 ms a piece-layer less, but waits for the drive 0.4 to 2.2 ms more: with
less of its own to compute beside them, more of the drive's reads (1.9% of the read's picks, the same experts read
ahead in both: 40,437 to 40,486) arrive after the CPU asks for them (29,801 reads waited for in the first job's run of
this build, 24,603 in main's behaviour's), which is the next limit of this file's read on this text.

How the build came, each one run of the session-shaped read on UD-Q5_K_M before the merge with `bfe0dd5`, in rig jobs of
their own (main `6c309e3`'s executable read it at 1,037.26 tok/s in the first of them):

| build | tok/s |
|---|---|
| the Q6_K lay-out alone (the balance at UD-IQ4_XS's prices, the third kept: the scratch packed by the CPU) | 1,095.40 |
| the same, the third set aside | 1,107.11 |
| the third set aside, the prices fitted (0.022 ms an expert, 0.0106 a pair), the GPU's pair at 1.13 us | 1,198.22 |
| the same, the GPU's pair at its measured 0.74 us | 1,180.24 |
| the third set aside, the prices by bytes | 1,092.49 (its drive's waits those of a first run in a job, 2.7 and 3.2 ms) |

And that build (changes 1 to 3) against main `6c309e3`'s executable, one rig job a line: UD-Q5_K_M session-shaped
1,064.84 → 1,176.26 (main first) and 1,032.03 ← 1,103.55 (this first); this repository's text 1,371.34 → 1,368.08;
UD-Q4_K_M session-shaped 1,136.26 → 1,261.31; UD-IQ4_XS session-shaped 1,369.59 ← 1,358.75, this repository's text
1,415.68 ← 1,417.19. Main `bfe0dd5`'s cheaper call of the CPU's experts made main's own reads of the session-shaped text
faster (UD-Q5_K_M 1,040.47 and 1,091.14, UD-Q4_K_M 1,271.11), and so the gain smaller.

How long a read waits for the drive moves from run to run by up to 2 ms a piece-layer, more than the changes do; the
GPU's wait and the CPU's computing above repeat better than the tok/s.

#### The bits

A long piece's last bits follow its split between the GPU and the CPU, and these changes move that split on UD-Q5_K_M and
the other files with Q6_K; UD-IQ4_XS's split is as before, since its prices are. Changes 3 and 4 move no bit: whether the
GPU lays an expert out from RAM or the CPU packs it, the scratch holds the same bytes, and which slot an expert takes is
as it was. The 46-token gates run no long piece and print their hashes as before:

| gate (`verify ... --vram-gb 9 --still`, a token at a time and `--batch 46`), the final build | the load | picks, KL | hash |
|---|---|---|---|
| UD-Q5_K_M, `$MU5 $C4/warm-wiki-300.bin $CQ/q5km/model-check-prose.bin` | 3,909 experts in VRAM | all 1,840, -2.2e-10 | `bca5f6ec7b18dfa3` both |
| UD-IQ4_XS, `$MUX ... $CQ/iq4xs/...` | 5,281 | all 1,840, -1.0e-9 | `ccedd55e2892fec9` both |
| UD-Q4_K_M, `$MU4 ... $CQ/q4km/...` | 3,909 | all 1,840, -6.7e-10 | `60a33d67c58763ac` both |

These loads take 20 GB of RAM (room for 8,642 of UD-Q5_K_M's experts), so `Direct` is made for UD-Q5_K_M there now, as
it was not before; a piece of 46 positions has no scratch and takes no RAM, and the hashes are those of record. The
same six printed the same on the build of changes 1 to 3 before the merge with `bfe0dd5`. `cargo test`: 224 passed, 0
failed, on that build, on it merged and on the final build.

A long read's distance from main's (`CONTRIBUTING.md`, "A mode that changes the output"): the chat prompt of 10,000
tokens in pieces of 1,024 at a context of 262,144 and the app's flags as above, 250 tokens written (`--tokens 250`), on
UD-Q5_K_M; main `6c309e3`'s executable keeps its reply (`--save`), and runs follow it (`--follow`: the share of its most
likely token and the mean KL over the 249 tokens after the first), all three in one rig job:

| following main's kept run | the same most likely token | KL |
|---|---|---|
| this build with changes 1 to 3, before the merge | 99.2% (247 of 249) | 2.45e-3 |
| main with `KEYHOLE_PAIRS=0`, a control that changes only the order of the experts' sums | 98.4% (245) | 5.62e-3 |

The control's load held 4,172 experts in VRAM for the others' 4,171, which moves bits as any two hot sets do. One sample
each; the merged build was not followed.

#### Not done, not checked

- A served session on this build, and the app; reads of other lengths and depths but the 100,000-token profile above
  (on main only).
- The GPU's price of a pair (1.13 us) where UD-Q5_K_M's experts by expert take 0.74 to 0.78: one run at 0.74 read no
  faster (above), and on UD-IQ4_XS a lower price lost (negative-results). BALANCE_BESIDE and BALANCE_LAID were not fitted
  to this file; the CPU's prices were fitted before main's cheaper call of the CPU's experts, not after it.
- UD-Q5_K_XL and UD-Q6_K_XL were not read; their Q6_K lay-out is the unit test's.
- The driver's limit of 10.7 GB: a third of UD-Q5_K_M's 16.3 GB store is still packed when the scratch takes it.
- The record's command at `--ram-gb 16` waits for the drive and gets no `Direct`; nothing was done for it.
- A load with little spare VRAM: the copy engine's rooms take 2 × 56 experts of VRAM (258 MB for UD-Q5_K_M) when the
  RAM is first taken, now below half the experts in VRAM where before only below a third.
- UD-IQ4_XS past some 82,000 positions of a context of 262,144, where its old keys leave VRAM 5,080 experts or so,
  under half: a read there with the scratch from RAM was not measured, so UD-IQ4_XS and the IQ4_NL experts keep the
  rule of a third (`few_in_vram`), and the half holds only for the larger K-quant experts it was measured on.
- The second piece's moves into VRAM, packed by the CPU before its experts (4.9 ms of a pair's layer on the
  session-shaped text), are the next part of the CPU's side.

### A long piece's moves packed on the copy engine's thread (2026-12-13)

The section before left UD-Q5_K_M's session-shaped read waiting for the CPU, and named the next part of the CPU's side:
the moves into VRAM that a piece makes before its layer's experts, packed by the main thread. Since 2026-12-12 a long
piece's moves go by the copy engine (["A long piece's moves by the copy engine"](#a-long-pieces-moves-by-the-copy-engine-2026-12-12)):
the main thread packs each into RAM of the engine's own over the pool's threads, and a thread has the engine copy them
into their slots once the queue's mark says no kernel before still reads those slots.

**Counted first.** `KEYHOLE_TIMES` now prints, on the line of the moves by the copy engine, the main thread's time packing
them and waiting for their experts' reads from the drive. The session-shaped 50,000 tokens on UD-Q5_K_M as the section
before reads them (`--ram-gb 20`, a context of 262,144), main `d11da7b`'s behaviour: 3,371 chunks of 9.2 moves, the
main thread packing them for 3,007.4 to 3,020.9 ms of a read of 44.6 to 45.4 s and waiting 2,160.9 to 2,291.9 ms for
their reads: 3.0 and 2.2 ms of each of the read's 1,000 pair-layers, on the side the pairs wait for.

**Weighed and not built.** The GPU could lay the moves out itself from the store's RAM, as it does the scratch's
experts now that the lay-out kernel takes Q6_K (`direct.rs`, `KSPLIT`), in either of two ways. The kernel reading RAM
over the card's link in wgpu's queue costs the queue about what the copy of packed memory did (2026-12-07,
`results/archive/reading-history.md`, "The scratch's experts from RAM without the CPU's packing"), some 0.1 ms an expert of 2.3 MB:
about 3 ms of a pair's layer for some 31 moves, which a pair that waits for the GPU (this repository's text, UD-IQ4_XS)
would add to its read. The copy engine copying the experts as the file has them into a room of VRAM, a kernel laying
them out from there, costs the queue little but takes rooms of VRAM (two of 32 experts, 147 MB for UD-Q5_K_M) beside
the scratch's. Either way the moved expert's slot in RAM must stay until the GPU has read it, where the store gives it
back at once and fills it first. The engine's thread needs none of that: it already waits for the queue's mark before
each chunk, and packing on it costs no VRAM and no GPU time.

**Built** (`moves.rs`, `Pieces`, `pack_on_thread`; on by default, `KEYHOLE_MOVES_PACKER=0` packs on the main thread
as before). Where the experts are K-quants, the main thread gives `Pieces`' thread each chunk's experts (where each of
their matrices is in the store's RAM, its packing and its place in the engine's RAM), and the thread packs them with
`kquant_kernels::pack_expert`, as `pack_to` does, before it waits for the queue's mark and has the engine copy them.
The main thread still reads the moved experts from the drive and keeps the tables as before. A moved expert stays in
RAM, pinned, until the thread has packed it: it leaves at the start of the second layer's experts after its move
(`pieces_gives`), or when the moves are all copied (`pieces_done`), points that follow from the calls alone, so that
RAM holds the same experts whatever the thread's speed; one that left VRAM again meanwhile stays in RAM. The thread
packed the read's moves in 7,765.3 ms on its one core, for the pool's 3,007.4; the main thread waited for it 0.0 ms,
and 44.2 ms for room in the engine's RAM.

**The read**, the build with `KEYHOLE_MOVES_PACKER=0` against its default, one rig job a line, the two runs in its
order; tok/s, and the means of the pairs from the fifth on (ms):

| 50,000 tokens | first | second | a pair's layer | the GPU's wait | waiting for the drive, a piece |
|---|---|---|---|---|---|
| UD-Q5_K_M, session-shaped, as before then this | 1,101.10 | **1,154.48** (+4.8%) | 44.7 → 42.7 | 4.5 → 4.0 | 3.1, 3.5 → 2.9, 2.5 |
| the same, this then as before | **1,162.71** | 1,108.48 (+4.9%) | 44.8 → 42.3 | 4.4 → 3.7 | 3.0, 3.4 → 2.8, 2.4 |
| UD-Q4_K_M, session-shaped, as before then this | 1,238.12 | **1,303.15** (+5.3%) | 40.4 → 38.4 | 3.2 → 2.5 | 2.5, 3.1 → 1.9, 2.2 |
| UD-IQ4_XS, session-shaped (`--ram-gb 16`), this then as before | **1,344.39** | 1,285.52 (+4.6%) | 38.8 → 36.9 | 2.1 → 1.6 | 2.1, 3.2 → 1.3, 1.7 |
| the same, as before then this | 1,297.73 | **1,346.54** (+3.8%) | 38.7 → 37.2 | 2.3 → 1.7 | 2.2, 3.0 → 1.4, 1.9 |
| UD-Q5_K_M, this repository's text, this then as before | **1,355.72** | 1,300.69 (+4.2%) | 38.0 → 36.0 | 1.8 → 1.0 | 1.6, 2.1 → 0.8, 1.2 |

The columns after the second give the read as before → with the thread packing. Every pair of runs is faster with it,
by 3.8 to 5.3%, on every file and both texts, the GPU's wait for the CPU shorter and the pair's layer 1.5 to 2.5 ms
shorter. The CPU also waits less for the drive in every pair, 0.2 to 1.5 ms a piece-layer: a moved expert now stays
in RAM for some two layers, where before its slot was the first the next read filled, and an expert moved into VRAM by
one piece and out again by the other no longer has to be read back. Which of the two gives how much of the gain was not
taken apart. UD-Q5_K_M's read of this repository's text, as before, read at 1,300.69 here where the same code read at
1,371.34 to 1,388.43 in other jobs of the section before: its drive waited longer in that run.

**The bits.** The slots hold the bytes `pack_to` wrote, and the tables change at the same points, so where RAM's content
does not reach the output the bits are those of record: UD-Q5_K_M's gate with every piece trading (`verify ... --vram-gb
9 --batch 46 --trades 0`) printed `ecc2dbba54576305` with the thread packing and without,
as of record, and UD-IQ4_XS's `4f2f1d4867e48014` both ways; the 46-token gates of record, below. A long piece's last
bits follow what RAM holds, which the experts kept pinned change: the chat prompt of 10,000 tokens and 250 tokens written,
UD-Q5_K_M as above with the hot set pinned (`--vram-gb 9.5`: 4,126 experts in VRAM; unpinned, loads held 4,166 or
4,167 and so other bits), `KEYHOLE_MOVES_PACKER=0` kept its reply (`--save`), and runs followed it (`--follow`):

| following the kept run without the thread's packing | the same most likely token | KL |
|---|---|---|
| with it | 98.8% (246 of 249) | 1.05e-2 |
| without it and with `KEYHOLE_PAIRS=0`, a control that changes only the experts' sums' order | 98.8% (246) | 1.08e-2 |
| without it, as the kept run | 100% | 0 |

Two runs with the thread's packing kept the same 236.9 MB, and two without it the same, at that hot set. One sample
each.

The 46-token gates of record on this build (`verify ... --vram-gb 9 --still`, a token at a time and `--batch 46`): UD-Q5_K_M
`bca5f6ec7b18dfa3`, UD-IQ4_XS `ccedd55e2892fec9`, UD-Q4_K_M `60a33d67c58763ac`, all 1,840 picks each, at 3,909, 5,281 and
3,909 experts in VRAM; `cargo test`: 224 passed, 0 failed.

**Not done, not checked:**
- Flash-Next, the 4-bit-experts file and the 8-bit file: their IQ4_NL and Q8_0 experts are packed on the main thread as
  before (`pack_on_thread` takes K-quants only), and so the gates of those files are untouched.
- The main thread's waits for the moved experts' reads from the drive (2.2 ms a pair's layer) stay; the thread cannot
  ask the store for them.
- The two GPU lay-outs above, a served session, reads of other lengths and the app.

**Only a long piece's** (added before the 0.1.11 release). The thread packed the moves of every piece that trades, and
on a piece of 300 positions of UD-Q6_K_XL the GPU then waited for it: the first 1,200 tokens of the wiki text read in
pieces of 300 (the command of [archive/vs-llamacpp-history.md](archive/vs-llamacpp-history.md#keyhole-018-three-of-unsloths-files-2026-12-11), "Keyhole 0.1.8") went at 669.45 and 671.64 tok/s with
it for 779.85 and 778.08 with the engine before it, the same in both orders, the drive at the same 6 GB/s, the GPU's
time a token 1.8 ms for 1.2; with `KEYHOLE_MOVES_PACKER=0` 778.21, with the other read changes off and the thread on
672.21. A piece shorter than the long pieces (`self.long`) packs its moves on the main thread again (`Pieces::long`):
779.82 and 775.13 tok/s for the engine before's 779.46; UD-IQ4_XS's pieces of 300 802.09 and 802.74 for 784.95 and
803.50. Pieces of 150 never changed (806 to 812 on UD-Q6_K_XL).

### A session's reads after its replies (2026-12-14)

Every read measured in this record so far was a prompt read into a fresh context. A session's reads are not that:
each comes after a reply, deep in a context, and most are short. This section measures them as a session has them,
finds what they cost that a fresh read does not, and changes four rules and one copy.

**In short:**
- **A benchmark with the replies in it.** `engine run` with `KEYHOLE_READS=@KINDS` replays a session: each run of
  tokens the model read is a read of its own, timed, and with `KEYHOLE_READS_WRITE=1` each reply is written token by
  token as the session wrote it, the head's drafts kept where they are its tokens. `lab/readcycle.py` makes a cycle from
  a session's tokens: after a prefix of 40,000, 24 times 300 tokens written and then a read of 2,048, 3,000, 700, 330,
  96 or 43 tokens in turn. Without the replies the same session's reads misled: a change that took 7.9% off them
  there took nothing off them with the replies written.
- **Once a session has written, a read's trades undid the reply's.** A piece ranked the experts written tokens
  used by how often (`standing`), so the first piece of a read after a reply put back the experts written most
  often over the ones the reply's own moves had just brought in: 800 to 1,900 experts moved for one read, each
  packed, copied, and its leaver read from the drive again, and the pieces after it moved nothing. A read of
  330 tokens took 750 to 890 ms so, where one of 249 tokens, which trades nothing, took 412.
- **Five changes**, each with a switch that gives the behaviour before. Where RAM holds every expert VRAM lacks: a
  piece of fewer than 1,024 positions trades nothing (`--trades 256`); the experts written tokens used keep their
  places in a piece's trades (`KEYHOLE_WRITTEN=rank`); and a piece that trades by its picks moves an expert for a
  lead of a 64th of its positions, 16 picks for a piece of 1,024, not 2 (`KEYHOLE_PICKS_LEAD=2`). On every file: a long piece that trades goes alone, not as its
  halves (`KEYHOLE_TRADING_HALVES=1`); and a long piece's scratch experts in RAM the GPU does not reach go through
  the copy engine as the file has them, the same bytes in the scratch (`KEYHOLE_SCRATCH_RAW=0`).
- **The cycle, in one sitting on the final build** (UD-Q5_K_M as the app starts it at a context of 262,144; this
  build, the behaviour before by the switches twice, this build): the 24 reads in 21.59 and 22.97 s for 23.75 and
  24.88, **8.4% less** on the means; by size, reads of 700 tokens 19.0% less, of 330 21.3% less, of 3,000 (a pair and
  a piece of 952) 7.9% less, of 2,048 (one pair) 0.6% less, of 96 and 43 as before; the 7,200 tokens written in
  48.27 and 48.64 s for 48.15 and 48.64. UD-IQ4_XS, the behaviour before then this build: 20.75 s for 22.11 (6.1%
  less), the reads of 700 tokens 28.3% less, of 2,048 8.0% more in that order and 1.5% less in the other.
- **A fresh read of 50,000 tokens** (the session-shaped text, nothing written before it), UD-Q5_K_M, two rig jobs,
  one in each order: 1,280.63 and 1,258.20 tok/s for 1,202.53 and 1,144.24, 8.2% more on the means, with 23,900
  moves for 40,800.
- **In real sessions** in the app's chat, against the last one on the same file before these rules: on UD-IQ4_XS (80
  requests, to a prompt of 120,620 tokens) reads of 256 to 1,023 tokens 23 to 48% faster by their size, of 4,096 and
  more 6%, a whole pair and the reads under 256 tokens as before, and the reads of the session before take 6.4% less
  at these speeds, some 0.9% of a session; on UD-Q5_K_M (134 requests, after the mending below) 7.8% less, reads of
  1,024 to 4,095 tokens 9 to 12% faster too.
- **The bits.** The 46-token gates print their hashes; the copy engine's raw path gives the reply the packed path
  gives, to the bit (249 of 249 tokens, KL 0.00e0); all five together are as far from the behaviour before as a
  control that changes only the order of the experts' sums (98.0% and KL 2.07e-3 for 97.6% and 3.11e-3).

#### What a session reads

A real session in the app's chat (UD-Q5_K_M, exact, a context of 262,144; 94 requests, its
log's request lines; no token of it was read twice, every request kept what the one before left):

| tokens a read | requests | tokens | seconds | tok/s |
|---|---|---|---|---|
| under 32 | 8 | 157 | 0.69 | 228 |
| 32 to 63 | 33 | 1,424 | 4.26 | 334 |
| 64 to 127 | 15 | 1,228 | 2.78 | 442 |
| 128 to 255 | 7 | 1,284 | 2.35 | 546 |
| 256 to 511 | 5 | 1,769 | 3.70 | 478 |
| 512 to 1,023 | 3 | 2,543 | 3.54 | 718 |
| 1,024 to 2,047 | 10 | 12,441 | 12.20 | 1,020 |
| 2,048 to 4,095 | 10 | 23,440 | 22.89 | 1,024 |
| 4,096 and more | 3 | 25,482 | 21.23 | 1,200 |
| all | 94 | 69,768 | 73.6 | 947 |

It wrote 68,797 tokens in 428.4 s: reading was 14.7% of the two. Three quarters of the reading is in reads of 1,024
tokens or more, mostly one or two pairs of pieces and a shorter last piece, each right after a reply.

#### The benchmark

`KEYHOLE_READS` in `engine run` (`qwen4/commands.rs`, `generate`), three forms:

- `KEYHOLE_READS=N,N,...`: the prompt's last tokens as reads of their own after the rest, each timed.
- `KEYHOLE_READS=@KINDS.bin`, a byte a token as `lab/qhot_sessions.py tokens` writes it (0 a token the model read, 1
  of its thinking, 2 of its answer, 3 of a call): each run of tokens it read is a read of its own, timed
  (`read of N tokens after P: MS ms`), and each reply is read as a prompt of its own (`text of ...`).
- With `KEYHOLE_READS_WRITE=1` a reply is written instead (`written of ...`): each token run as the file has it
  (`Qwen4::write`, no draw), the head drafting with a call's floors where the pass begins in a call, a draft kept
  where it is the file's token. `KEYHOLE_READS_FROM=N`: the calls that end at position N or before are one prompt.

```
# the cycle's files, from Claude Code's own record of a session as lab/qhot_sessions.py rendered it (not shipped)
python -I lab/readcycle.py make $C/qwen-hot/cc-engine.bin OUT        # 72,068 tokens, 24 reads
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
  KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
KEYHOLE_TIMES=1 KEYHOLE_READS=@OUT/cycle-kinds.bin KEYHOLE_READS_WRITE=1 $E run $MU5 $C4/warm-wiki-1200.bin OUT/cycle.bin \
  --tokens 2 --ctx 262144 --batch 1024 --ram-gb 20 --head $HEAD4Q --draft 8 > LOG       # UD-IQ4_XS: $MUX, --ram-gb 16
# the behaviour before: --trades 256 KEYHOLE_SCRATCH_RAW=0 KEYHOLE_TRADING_HALVES=1 KEYHOLE_WRITTEN=rank KEYHOLE_PICKS_LEAD=2
python -I lab/readcycle.py sum LOG_BEFORE LOG
# the session itself, its first 60,000 tokens read as one prompt:
KEYHOLE_READS=@$C/qwen-hot/cc-engine-kinds.bin KEYHOLE_READS_WRITE=1 KEYHOLE_READS_FROM=60000 $E run $MU5 ... $C/qwen-hot/cc-engine.bin ...
```

The replay of the session without its replies written reads its 56 reads at the real session's speeds by size (235,
322, 398, 616, 516, 747 and 1,035 tok/s for the table's first seven rows), and with them written it writes 32,709
tokens at 157 tok/s, as the real session did. But the two do not agree on a change. A lead of 16 picks for every
trade took 7.9% off the reads without the replies (26.57 s for 28.84, the drive waited for 2.2 s for 10.1) and
nothing with them (15.07 s for 15.10): between two reads a reply gives the drive the time to catch up, and with the
ranking below a session's pieces hardly trade by picks at all. Every number below is with the replies written.

**The same build runs slower right after another run.** Two runs of one build of the cycle computed the same pairs
(the same counts of VRAM pairs a piece, the CPU's experts in the same 9.4 to 11.5 ms) at 36.8 to 40.0 ms a
pair's layer in a run made right after a build and at 39.6 to 46.7 in a run made right after another run. So two
behaviours are compared in both orders, and a difference of 5% between two single runs is not one.

#### What a read after a reply pays

With `KEYHOLE_TIMELINE`, which now stamps the GPU's clock around the scratch's copies, its lay-out and its experts,
the wait for the moves' copies and the CPU's sum (`batch.rs`, `gpu_mark`): the first pair of a read of 4,859 tokens
after a reply, at 63,826 positions, ms a pair's layer of 42.8.

- **The GPU is what the pair waits for.** Its clock runs 12 to 14 ms behind the CPU's submissions (a layer up to its
  picks submitted at 0.00 begins at 14.75), and the CPU waits 4.87 and 2.98 ms for the two pieces' picks. On the
  GPU: the two layers up to their picks 19.87 and their picks copied back 0.68; the first piece's VRAM experts 4.06
  for 4,895 of its 8,192 (expert, position) pairs, where the second pair's VRAM serves 5,917; its scratch's experts
  1.99 for 37.6 experts and 2,222 pairs; its scratch's experts packed by the CPU copied in the queue's line 1.06 (the
  second piece's 0.40); the CPU's sums copied in 0.45 and 0.43; 2.80 until the first piece's next layer begins.
- **The trades.** With the ranking by written uses the first piece of each read moved 7.8 experts a layer before
  its experts and 11.4 after (the read of 4,859 tokens: 792 in all), a read of 867 tokens 1,863, reads of 327 to 383
  tokens 1,364 to 1,716 each; the pieces after a read's first 0.0 to 0.5 a layer. The reply before had brought its
  own experts in by their uses lately (`tiers::Recent`, 8 a position), and the reply after did so again.
- **A piece's halves.** A piece of 256 to 1,023 positions that trades went as its two halves with both halves'
  picks waited for before the first half's experts (`Joint`), the CPU computing the layer's experts once for each
  half: 16.6 to 19 ms a layer for 330 positions with no expert moved, where 249 positions as halves that trade
  nothing (each half's experts under the other's layer) took 10.2.

#### What was built

1. **A piece under 1,024 positions trades nothing where RAM holds every expert VRAM lacks** (`qwen4.rs`,
   `TRADES_HELD`, `trades_from`; Flash-Next and a file RAM does not hold keep 256). It then goes as halves that trade
   nothing, or alone if it is long. The session replayed from 60,000 with its replies written: its four reads of 329
   to 383 tokens in 2.37 s for 3.29 (530.8, 557.5, 640.7 and 636.4 ms for 749.4, 791.6, 862.0 and 890.9), its read of
   867 in 973 ms for 1,075, the 32,709 tokens written in 207.37 s for 208.04.
2. **A long piece that trades goes alone** (`batch.rs`, `trading_halves`; `pairs.rs`, `halves`), where its products
   take the matrix units. Measured before the first change, on the session's reads without its replies: those of 512
   to 1,023 tokens in 4.00 s for 4.64 on UD-Q5_K_M (13.9% less) and 3.91 for 4.82 on UD-IQ4_XS (18.8% less); those of
   256 to 511, which are not long, 3.0% more and 8.5% less, and they keep their halves. With the first change only a
   whole piece of 1,024 alone still trades.
3. **The experts written tokens used keep their places** (`batch.rs`, `written_keep`): a piece trades only the
   experts no written token has used, among themselves, by its picks. A read after a reply then moves none of the
   others, and the reply after it starts from what the one before left. On the session: its reads of 329 to 383
   tokens 11 to 16% shorter with nothing else changed, its two reads of 4,859 and 4,286 tokens 1% and 5% longer
   (inside the runs' spread), the writing as before (208.55 s for 208.04). With `KEYHOLE_WRITTEN=0`, the piece's
   picks alone, the reads took 15.12 s for 15.10 and the writing 209.81 s for 208.04: not taken.
4. **A lead of a 64th of the piece's positions** for a trade by picks (`batch.rs`, `picks_lead`): 16 picks for a
   piece of 1,024, and 2 as before for a piece of 191 or fewer, so that the gates that trade in pieces of 46 print
   their hashes. With the third change a trade by picks is a fresh context's: a first prompt, a conversation read
   again after it was compacted. Measured as a lead of 16 for every piece (`KEYHOLE_PICKS_LEAD=16`). The session's 103,003 tokens read
   with no reply written: 94.3 s for 103.9, 56,244 moves for 116,008, 2.2 s waiting for the drive for 10.1; a lead
   of 32 95.6 s, of 64 97.5 s.
5. **The scratch's experts in RAM the GPU does not reach, through the copy engine** (`batch.rs`, `scratch_plan`,
   `staged_raw`; `direct.rs`, `encode_staged`, `Hosted`). The driver gives the GPU 9.6 GB of UD-Q5_K_M's 16.3 GB of
   experts; an expert past that was packed over the threads and copied in the queue's line. Now the CPU copies its
   three matrices as RAM holds them into memory of the engine's own, a matrix a task, the copy engine takes them
   from there with the ones it takes from RAM, and the lay-out kernel lays them out from the room, as many as the
   room holds after those. The scratch holds the bytes `pack` wrote (below). On the cycle its gain is inside the
   runs' spread (whole pairs: 1,554 and 1,653 ms with it, 1,654 to 1,724 without, in runs of other builds).

#### The reads

The cycle on the final build, one rig job a run, in the order run (this build, the behaviour before twice, this
build); the mean of each size's four reads, ms, and the seconds of the 24 reads and of the 24 replies:

| | this build | before | before | this build | the means |
|---|---|---|---|---|---|
| a read of 3,000 tokens | 2,473.9 | 2,708.1 | 2,800.8 | 2,602.1 | 2,538.0 for 2,754.5 (-7.9%) |
| of 2,048 | 1,587.9 | 1,571.3 | 1,691.2 | 1,656.1 | 1,622.0 for 1,631.3 (-0.6%) |
| of 700 | 688.6 | 884.4 | 921.8 | 773.7 | 731.2 for 903.1 (-19.0%) |
| of 330 | 382.4 | 506.8 | 524.9 | 429.5 | 406.0 for 515.9 (-21.3%) |
| of 96 | 167.6 | 171.7 | 178.4 | 180.2 | 173.9 for 175.1 |
| of 43 | 96.5 | 96.2 | 103.9 | 100.7 | 98.6 for 100.1 |
| a reply of 300 tokens | 2,011.0 | 2,006.4 | 2,026.6 | 2,026.8 | 2,018.9 for 2,016.5 |
| the reads, s | 21.59 | 23.75 | 24.88 | 22.97 | 22.28 for 24.32 (**-8.4%**) |
| the replies, s | 48.27 | 48.15 | 48.64 | 48.64 | 48.46 for 48.40 |

Runs of builds on the way, each a rig job, with what each had: the behaviour before 24.88, 24.74 and 25.21 s; the
first two changes and the fifth 21.75 and 22.87; with the third 21.24 and 22.83; the final build 22.03.

UD-IQ4_XS (5,803 experts in VRAM), the final build, the behaviour before and then this build: the reads 22.11 s →
20.75 (-6.1%); of 3,000 tokens 2,514.9 → 2,312.3 ms, of 2,048 1,475.9 → 1,593.6, of 700 817.3 → 585.8, of 330 447.1 →
424.0, of 96 and 43 as before; the replies 40.38 → 40.58 s. A build before the fourth change, this build first: the
reads 19.72 s for 22.46 (-12.2%), of 2,048 tokens 1,474.2 ms for 1,497.3.

The session from 60,000 positions with its replies written (25 reads of 12,506 tokens, 25 replies of 32,709), one
rig job each, not in one sitting, this build's before its fourth change: the reads 13.87 s for 15.10 (-8.2%), the 24 after the first 9.70 for 10.88
(-10.8%), the replies 206.79 s for 208.04. Its first 57,788 tokens, read as one fresh prompt, took 45.64 s for 43.59
in those two runs and waited 2.60 ms a piece's layer for the drive for 1.35: a fresh read's time moves with the drive.

A fresh read of 50,000 tokens (the session-shaped text of the sections before, `--ram-gb 20`), two rig jobs:

| | first | second |
|---|---|---|
| this build, then the behaviour before | **1,280.63** tok/s, 23,848 moves, 3.3 s waiting for the drive | 1,202.53, 40,736 moves, 4.0 s |
| the behaviour before, then this build | 1,144.24, 40,884 moves, 6.5 s | **1,258.20**, 23,916 moves, 4.0 s |

#### The bits

- The 46-token gates (`verify ... --vram-gb 9 --still`, a token at a time and `--batch 46`) on the final build:
  UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS `ccedd55e2892fec9`, 46 of 46 each way; with every piece trading (`--batch
  46 --trades 0`, no `--still`) `ecc2dbba54576305` and `4f2f1d4867e48014`, as of record. `cargo test`: 231 passed,
  0 failed. Flash-Next's gates were not run: its trades, halves and scratch take none of the five.
- The chat prompt of 10,000 tokens in pieces of 1,024 and 250 tokens written, UD-Q5_K_M with the hot set pinned
  (`--vram-gb 9.5`: 4,126 experts in VRAM); the run with `KEYHOLE_SCRATCH_RAW=0` keeps its reply (`--save`) and
  runs follow it (`--follow`), in one rig job:

| following the kept run (this build, the scratch packed) | the same most likely token | KL |
|---|---|---|
| this build | 100% (249 of 249) | 0.00e0 |
| the behaviour before (`KEYHOLE_SCRATCH_RAW=0 KEYHOLE_TRADING_HALVES=1 KEYHOLE_WRITTEN=rank KEYHOLE_PICKS_LEAD=2`) | 98.0% (244) | 2.07e-3 |
| this build with `KEYHOLE_SCRATCH_RAW=0 KEYHOLE_PAIRS=0`, a control that changes only the order of the experts' sums | 97.6% (243) | 3.11e-3 |

  The rules change which experts VRAM holds while a prompt is read, which moves a long read's last bits as any two
  hot sets do; none changes a pick's arithmetic. A piece that trades nothing, or goes alone where it went as its
  halves, gives its positions the operations they had.

#### In a real session

A real session in the app's chat on this build (UD-IQ4_XS, exact, a context of 262,144, the head drafting,
`KEYHOLE_HEAD_ROOM=1`; 80 requests, to a prompt of 120,620 tokens), against the last real session on the same file
before it (2026-12-13: 111 requests, to 141,058 tokens, without `KEYHOLE_HEAD_ROOM`), each read by its size
from the two logs' request lines (`python -I lab/readcycle.py session BEFORE.log AFTER.log`):

| tokens a read | before: requests | tokens | tok/s | this build: requests | tokens | tok/s |
|---|---|---|---|---|---|---|
| under 32 | 6 | 122 | 349 | 7 | 167 | 388 |
| 32 to 63 | 36 | 1,553 | 446 | 25 | 1,085 | 450 |
| 64 to 127 | 19 | 1,617 | 556 | 11 | 858 | 546 |
| 128 to 255 | 8 | 1,397 | 662 | 2 | 416 | 705 |
| 256 to 511 | 7 | 2,444 | 661 | 2 | 690 | 812 |
| 512 to 1,023 | 7 | 4,991 | 759 | 6 | 5,189 | 1,121 |
| 1,024 to 2,047 | 17 | 20,479 | 1,218 | 17 | 18,977 | 1,228 |
| 2,048 to 4,095 | 7 | 19,570 | 1,298 | 7 | 17,940 | 1,327 |
| 4,096 and more | 4 | 18,027 | 1,311 | 3 | 14,680 | 1,384 |
| all | 111 | 70,200 | 1,084 | 80 | 60,002 | 1,199 |

The two sessions were different tasks with different reads, so the speeds by size are what compares: the reads of the
session before at this build's speeds by size take 60.62 s for 64.78, **6.4% less**. Reading was 14.4% of each
session's reading and writing, so that is some 0.9% of a session. The gain is in the reads of 256 to 1,023 tokens,
at like depths: 525 tokens at a context of 86,474 at 921 tok/s for 543 at 87,512 at 679; four reads of 992 tokens
at 108,364 to 111,896 at 1,115 to 1,181 tok/s for one of 963 at 135,254 at 777. The reads of 4,096 tokens and more
went 6% faster, deeper in the context than before (13,016 to 39,412 for 7,756 to 21,810); a whole pair and the reads
under 256 tokens went as before, as the cycle said.

The replies went at 206.4 tok/s for 186.0, but that is mostly the task's: 3.709 tokens a pass for 3.443, 80.2% of the
drafts kept for 78.8%, and 17.97 ms a pass for 18.51 (2.9% less, with 5,994 experts in VRAM at the load for 5,582, 163
of them in the drafting head's buffers). The cycle wrote its replies as fast with these rules as without them.

**On UD-Q5_K_M the first build of these rules stopped for good** in the first prompt of a real session in the app:
the second read (1,844 tokens after 1,337) after the GPU had taken 2 of the 13 pieces of the store's RAM, one thread
spinning, twice. In `scratch_plan` the experts in RAM the GPU did not reach yet went through the copy engine first and
the rest were packed in rounds of the scratch's experts after them; the copy engine's memory is free only once the
call's last submission has it read, and a second packed round came back to that memory and waited for it. A run that
takes every expert picked twice or more into the scratch (`--scratch-from 2`), three reads of 1,100 tokens after
2,048 (a lone piece of 1,024 each), stopped the same way, at 100 s by the rig; with the copy engine's round after the
packed ones it reads them in 1.36, 1.20 and 1.20 s, and the chat prompt's reply through the copy engine's path is the
packed path's to the bit (249 of 249 tokens, KL 0.00e0). The replays above did not reach it, nor a run of the app's
first prompt's shape on another text (a pair's scratch takes at most the copy engine's room of experts, and there the
balance took none).

On UD-Q5_K_M with the mended build, a real session in the app's chat (the same settings, without
`KEYHOLE_HEAD_ROOM`; 134 requests, 152,215 tokens held at its end), against the session of 2026-12-13 on the build
before these rules ([What a session reads](#what-a-session-reads), with `KEYHOLE_HEAD_ROOM`, which changed nothing
measurable there; 94 requests), by `lab/readcycle.py session`:

| tokens a read | before: requests | tokens | tok/s | mended build: requests | tokens | tok/s |
|---|---|---|---|---|---|---|
| under 32 | 8 | 157 | 228 | 8 | 175 | 269 |
| 32 to 63 | 33 | 1,424 | 334 | 42 | 1,774 | 346 |
| 64 to 127 | 15 | 1,228 | 442 | 25 | 2,099 | 442 |
| 128 to 255 | 7 | 1,284 | 546 | 18 | 3,263 | 558 |
| 256 to 511 | 5 | 1,769 | 478 | 11 | 4,200 | 624 |
| 512 to 1,023 | 3 | 2,543 | 718 | 4 | 2,654 | 769 |
| 1,024 to 2,047 | 10 | 12,441 | 1,020 | 9 | 9,816 | 1,108 |
| 2,048 to 4,095 | 10 | 23,440 | 1,024 | 13 | 29,602 | 1,142 |
| 4,096 and more | 3 | 25,482 | 1,200 | 4 | 20,842 | 1,259 |
| all | 94 | 69,768 | 947 | 134 | 74,425 | 955 |

The reads of the session before at these speeds by size take 67.92 s for 73.64, **7.8% less** (against the twelve
requests of that evening's session without `KEYHOLE_HEAD_ROOM`, 8.1% less); reading was 13.6% of this session's
reading and writing, so some 1.1% of a session. Unlike the cycle, the reads of 1,024 to 4,095 tokens, one or two pairs
and a last piece, went 9 to 12% faster, deeper in the context on the means than before (90,241 positions for 82,048);
the reads of 4,096 and more 5%, shallower (16,668 for 28,254); the reads under 256 tokens as before. The replies
went at 156.9 tok/s for 160.6: 3.474 tokens a pass for 3.663 (the task's drafts, 79.1% kept for 80.4%), 22.14 ms a
pass for 22.81. The next session, with `KEYHOLE_HEAD_ROOM=1` as the session before had it (105 requests): the reads of
the session before 7.0% less at its speeds by size, and 1.8% more than the session above without the switch
([archive/placement-history.md](archive/placement-history.md#the-drafting-heads-keys-and-values-as-homes-of-experts-keyhole_head_room-2026-12-13-off-unless-set), "The drafting head's keys and values as homes of experts").

#### The README's reads on the mended build

The README's read rows (results/benchmarks.md, "Qwen4-35B-A3B": its commands and `ENV`, each file as the app starts it),
release 0.1.11's own engine and the mended build back to back in one sitting, each file a rig job, the order turned
from one file to the next; one run each, but the pieces of 150 on UD-Q5_K_M three times each, alternating:

| | this build | 0.1.11, the same sitting | the README (0.1.11, 2026-12-13) |
|---|---|---|---|
| 100,000 tokens at a context of 131,072, UD-IQ4_XS | 1,448.18 tok/s | 1,440.06 | 1,443.74 |
| the same, UD-Q4_K_XL | 1,373.43 | 1,376.23 | 1,366.25 |
| the same, UD-Q5_K_M | 1,316.42 | 1,302.19 | 1,306.91 |
| the same, UD-Q6_K_XL | 1,281.63 | 1,282.15 | 1,274.74 |
| the same, the 4-bit-experts file | 1,494.23 | 1,483.55 | 1,469.04 |
| a tool's result, 1,200 tokens in pieces of 150: UD-IQ4_XS | 665.75 | 663.45 | 652.93 to 663.40 |
| UD-Q4_K_XL | 816.82 | 814.38 | 819.30 |
| UD-Q5_K_M (three runs each) | 788.86, 791.27, 790.61 | 787.44, 789.78, 792.15 | 783.51 |
| UD-Q6_K_XL | 803.87 | 799.68 | 808.28 to 810.98 |
| in pieces of 300: UD-IQ4_XS | 826.45 | 805.57 | 802.09 to 802.74 |
| UD-Q4_K_XL | 927.94 | 860.70 | 851.78 |
| UD-Q5_K_M | 897.81 | 798.80 | 778.41 |
| UD-Q6_K_XL | 920.87 | 735.23 | 775.1 |

A fresh long read is as it was, within 1.1%: nothing has been written before it, and its pieces of 1,024 trade as
before. The pieces of 150 trade nothing on either build and read as fast. The pieces of 300 trade nothing now where
RAM holds every expert VRAM lacks, as it does for each file at a context of 32,768: 2.6% faster on UD-IQ4_XS, 7.8% on
UD-Q4_K_XL, 12.4% on UD-Q5_K_M, 25.2% on UD-Q6_K_XL (one run each). The first run of the pieces of 150 on UD-Q5_K_M
in its file's job, this build's, read at 762.27 tok/s, where the six runs after read at 787 to 792.

#### Not done, not checked

- The gates were not run again after the mending: pieces of 46 positions take no scratch, so they do not reach it. The other files (UD-Q4_K_M, UD-Q6_K_XL, the 4-bit-experts and 8-bit files) were not run;
  Flash-Next keeps its trades (its RAM does not hold its experts) and its halves (its products are not on the units).
- A whole pair right after a reply is no faster: its GPU's layers up to their picks and VRAM experts are 30 of its
  42 ms, and VRAM serves 55 to 60% of the first piece's picks where it serves 72% a pair later.
- The CPU's sums and the picks copied in the queue's line (0.9 and 0.7 ms a pair's layer) and the 2.8 ms until a
  piece's next layer begins were measured and not changed.
- Reads under 256 tokens (a quarter of a session's reading) are as before: 2.3 to 4.7 ms a token where a long read
  takes 0.9, their CPU reading each expert's 2.3 MB for one or two positions.
- What was tried here and did not gain is in [docs/negative-results.md](../docs/negative-results.md), "Prompts".

### A run's products on AMD's units in kernels placed for their threads (2026-12-19)

The units' products of [2026-12-09](#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09) took a layer's fixed
products of UD-IQ4_XS at 6.78 us a position in pieces of 2,048, some 55% of what four limbs allow (12.3 T multiply-adds
a second). On this card the vector unit's other instructions add to the units' time rather than hide under it, so the
instructions around the products are what to cut. This section writes new kernels for AMD's units,
`engine/src/mma/placed.rs`, with the arithmetic of 2026-12-09 to the operation, laid out for the places of the components
each thread holds. The engine takes them by default; a layer's fixed products take 5.79 us a position at 2,048 positions
for 6.74, and the 100,000-token read is 4% faster.

**In short:**
- **What the card does** (`kbench mma mix`, new): 8 f32 fused multiply-adds beside each int8 product of 16 x 16 x 16 in the
  same subgroup take a product from 31.3 clocks of a SIMD to 40.2; 8 int32 shift-and-adds or conversions to 47.3. An f32
  operation costs a clock of a subgroup of 64, an integer operation or a conversion two.
- **The placed kernels** (`mma::placed`): each tile's sums added into its outputs as soon as its eight products are made;
  the rows' scales in workgroup memory in the order of the components a thread holds (four rows a vec4); workgroups of
  two subgroups of 64 rows by 32 positions; each block's first and last 16 weights and numbers in regions of their own;
  the packed codes unpacked four weights a word; Q4_K's and Q5_K's Σx from the sums of each number's two 16-bit halves;
  a shape for each product (below). The same integers and the same roundings in the same order, so every output's bits.
- **The fixed products of a layer** (`kbench mma read $MUX 3`, the engine's own kernels, the inputs random), us a position
  at 150, 512, 1,024 and 2,048 positions: **10.028, 6.612, 5.986, 5.792** for 2026-12-09's kernels' 14.991, 8.314, 7.025,
  6.735 (`KEYHOLE_MMA_PLACED=0`), -33%, -20%, -15% and -14%. UD-Q5_K_M, whose attn_qkv_gate is Q6_K (`kbench mma placed`):
  5.970 for 6.675 at 2,048, 6.085 for 6.876 at 1,024.
- **The long read**, 100,000 tokens at a context of 131,072 on UD-IQ4_XS, the first of these builds against main's
  executable of c5b9cf84 in one rig job each, both orders: **1,583.56** tok/s then 1,522.59, and 1,525.86 then **1,591.17**
  (+4.0% and +4.3%), the same two tokens written.
- **The bits**: `kbench mma exact` holds every output of every placed kernel against the CPU's arithmetic (every packing,
  six shapes, a run's outputs in their own row and placed in a wider one, rows of 2,048, 8,192 and 256). The 46-token gates
  with every product of the run on the units (`KEYHOLE_MMA_FROM=9`) print c5b9cf84's hashes on UD-IQ4_XS, UD-Q4_K_M,
  UD-Q5_K_M, UD-Q6_K_XL, the 8-bit file and the 4-bit-experts file; without it, the hashes of record.
- **Switches**: `KEYHOLE_MMA_PLACED=0` (or a `KEYHOLE_MMA_SHAPE` for the old kernels) runs 2026-12-09's kernels;
  `KEYHOLE_MMA_PLACED=rt,pt,tr,tp` one shape for every product.

#### What the card does beside its products

`kbench mma mix [ROUNDS]` (`mma::rate_mix`): eight chains of int8 products of 16 x 16 x 16 a subgroup, 100 rounds, 2,048
workgroups of 256 threads, with N other instructions for each product on variables no product reads; clocks a product
slot of a SIMD at 2,245 MHz, 3 rounds, the median:

| beside each product | in the same subgroup | alone (no products) |
|---|---|---|
| nothing | 31.3 | |
| 8 f32 fma | 40.2 | 8.2 |
| 8 int32 shift and add | 47.3 | 15.2 |
| 8 conversions of int32 to f32 | 47.2 | 15.4 |
| 16 f32 fma | 44.8 | 18.3 |

In the same subgroup the other instructions take their own time beside the products'. With the products in half the
workgroups and the other instructions in the other half, a SIMD holding subgroups of both, 16 fma took 24.7 clocks for
the products' 15.65 alone on half the workgroups, nearer the sum than the larger of the two (the halves were not even:
with one fma, 21.1). So a kernel's other instructions are counted against its products.

#### Where the time went in 2026-12-09's kernel

`kbench mma parts $MUX 3` with AMD's arrangement (the cuts had been NVIDIA's arrangement's alone; the outputs of a cut
kernel are wrong, its time alone read): a layer's fixed products at 2,048 positions 6.692 us a position as taken, 5.899
with the epilogue cut (each output's int32 sums added as integers), 5.821 with the limbs cut (no x read, none made), 4.965
with both, 6.230 with the two barriers of a block cut, 4.543 with all three, and 7.651 with the limbs made once ahead
(`mma::limbs` and the product that copies them in). The driver's code of the Q8_0 kernel (`kbench mma isa`): a block's
loop is 32 products, 207 other vector instructions, 40 instructions of workgroup memory and 2 barriers; Q5_K's 349
other instructions (the codes' bits extracted a weight at a time, each output's Σx from four limbs' sums), Q6_K's 380.

#### The placed kernels

`mma::placed::product` writes the kernel of a run's product for a shape (rows and positions a workgroup, tiles of 16 x 16 a
subgroup along each); `mma::from_marker` gives it for the engine's markers where `Way::placed` is set, and
`mma::run_shape` the shape its grid takes (qwen4.rs, qwen4/open.rs and qwen4/quants.rs take it from there). The load sets
`Way::placed` where the units' probe finds thread t of 64 holding the components (4 j + t / 16, t % 16), j = 0 to 3, as
it does on this card; elsewhere the engine's own kernels stay, and the load says so. What changed, the arithmetic
apart:

- **Each tile's outputs at once.** The eight products of a tile and block, then its outputs' epilogue, before the next
  tile's: few sums held in registers (the Q8_0 kernel 121 registers in workgroups of 64 x 32, Q5_K's 118 in 128 x 32).
- **The scales where the threads read them.** Row 16 T + 4 j + g of a tile's rows is stored as component j of vec4 4 T + g,
  so that a thread reads its four rows' scales (and Q4_K's and Q5_K's -dmin m) in one load, and a position's 2^-S (and Σx)
  once for its column, for eight scalar loads before.
- **Workgroups of two subgroups.** 64 rows by 32 positions (tiles of 2 x 2 a subgroup), one stage of workgroup memory and
  two barriers a block: with five or six subgroups a SIMD from several workgroups, a barrier's wait is another
  workgroup's turn (the barriers cut: 5.975 us for 5.954 as taken). Over a layer at 2,048 positions four subgroups were
  4 to 8% slower (64 x 64: 6.238 us for 5.933; 128 x 32: 6.415), eight 29% (128 x 64: 7.648), but Q5_K's products gain
  from 128 x 32 (below).
- **Regions of 16.** A block's first 16 weights of every row (and numbers of every position) in one region, its last 16
  in another, so that a matrix's 16 rows of 16 bytes are 256 bytes in a row of workgroup memory: 1.3 to 2.8% faster.
- **Unpacked four at a time.** Q4_K's and Q5_K's nibbles and fifth bits, and Q6_K's nibbles and two high bits less 32
  (`(q + 0x60) ^ 0x80` a byte, with no carry), each word's four weights at once.
- **Σx by halves.** Q4_K's and Q5_K's Σx from the sums of m >> 16 and of m & 0xffff, which are 2^8 Σ l3 + Σ l2 and
  2^8 Σ l1 + Σ l0, the integers the four limbs' sums made: Q5_K's 12,288 x 2,048 at 2,048 positions 4.4% faster in
  64 x 32 (A B A B), 2.5% in 128 x 32.
- **A shape for each product** (`placed::shape_for`): Q4_K's and Q5_K's products of 4,096 rows or more in four subgroups of
  128 x 32, whose limbs (with their sums) are then made for twice the rows; products of fewer than 512 rows (the mixers'
  down, 260 rows of 8,192) in 64 x 16 with tiles of 2 x 1, more workgroups for few rows; the rest 64 x 32. Products of 16
  blocks a row or fewer (the mixers' up of 8, the shared expert's down of 16) take a position tile's row tiles one after
  another (workgroup L of those the device starts, in its order, takes tile of rows L % tiles of the position tile
  L / tiles): 6% and 11% faster; for the others it was slower, their weights read again from further off.
- **Rows past the product's.** A tile whose rows all lie past the product's is left out (the 260-row products' last tile
  of 64): no faster, the full workgroups setting the time, and kept.

`kbench mma placed MODEL [ROUNDS]` times each of the model's fixed products in the engine's 2026-12-09 kernel and in the
placed kernels of the shapes `KBENCH_PLACED` names (`own`: the engine's choice for each), every output of a piece of 2,048
held against the engine's kernel's; `@CUT` cuts parts of a placed kernel (`mma::CUT_*`, `CUT_WEIGHTS` new). UD-IQ4_XS, 5
rounds, the median, ms at 150, 512, 1,024 and 2,048 positions:

| product (rows x columns, packing) | 2026-12-09's kernel, 64 x 64 | placed, the engine's shape |
|---|---|---|
| attn_qkv_gate 12,288 x 2,048, Q5_K | 0.848, 2.127, 4.167, 8.322 | 128 x 32: 0.545, 1.761, 3.395, **6.723** |
| attn_q (and the linear layers') 8,192 x 2,048, Q8_0 | 0.472, 1.167, 2.275, 4.510 | 64 x 32: 0.703, 1.070, 2.057, **4.100** |
| ssm_out (and attn_output) 2,048 x 4,096, Q8_0 | 0.377, 0.722, 1.231, 2.264 | 64 x 32: 0.269, 0.704, 1.078, **2.100** |
| hc_attn_down, hc_ffn_down 260 x 8,192, Q8_0 | 0.408, 0.423, 0.439, 0.783 | 64 x 16: 0.187, 0.251, 0.409, **0.722** |
| hc_attn_up, hc_ffn_up 8,192 x 256, Q6_K | 0.077, 0.194, 0.387, 0.815 | 64 x 32, row tiles first: 0.054, 0.160, 0.314, **0.635** |
| ffn_down_shexp 2,048 x 512, Q8_0 | 0.047, 0.089, 0.157, 0.312 | 64 x 32, row tiles first: 0.027, 0.072, 0.130, **0.258** |
| a layer's, us a position | 14.818, 8.047, 6.937, 6.773 | **9.841, 6.566, 5.906, 5.763** |

On UD-Q5_K_M (its attn_qkv_gate Q6_K, 64 x 32: 7.544 ms for 8.604 at 2,048; its mixers' up Q8_0) the layer's 10.076,
6.716, 6.085, 5.970 for 14.842, 8.119, 6.876, 6.675. The attn_q product at 150 positions is slower (0.703 ms for 0.472):
the units take runs of 512 or more (`KEYHOLE_MMA_FROM`), where it is faster.

Where the placed kernel's time goes (64 x 32 for every product, the cuts as above, 2,048 positions): 5.954 us as is,
5.599 with the epilogue cut, 5.148 with the limbs cut, 5.975 with the barriers cut, 5.821 with the weights' loads and
staging cut, 4.721 with the epilogue and the limbs, 4.488 with all. Making each position's limbs is the largest part left:
each tile of rows makes them again.

#### The read

The 0.1.19 records' variables with `KEYHOLE_TUNED=0` (`ENV` of "Keyhole 0.1.19" in [vs-llamacpp.md](vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23)),
`--head $HEAD4Q --draft 8 --tokens 2 --ram-gb 16`, main's executable of c5b9cf84 and the build with the placed kernels
(68afa569, the first in the engine), one rig job each pair:

```
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q --draft 8   # the long read
env $ENV $E run $MUX $C4/warm-wiki-1200.bin P8830 --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8                # the first 8,830 tokens of p100k
```

| read | c5b9cf84 | placed |
|---|---|---|
| 100,000 tokens at 131,072, placed first | 1,522.59 tok/s | 1,583.56 |
| the same, c5b9cf84 first | 1,525.86 | 1,591.17 |
| 8,830 tokens at 32,768 (A B B A) | 1,521.39, 1,438.03 | 1,588.09, 1,518.02 |

VRAM held 5,489 to 5,492 experts in each long read, 5,939 and 5,940 in the short ones; both wrote [277, 85679] after the
long read and [328, 760] after the short one. The later kernel changes (the 260-row shape, Σx by halves, row tiles first
for few blocks) take some 1% off a long read's GPU time by kbench's numbers; the long read did not see it in one run each
(1,598.01 tok/s for the first build's 1,597.38, one job). The final build (9c62e42f) against c5b9cf84, an hour later
(5,563 and 5,564 experts in VRAM): 1,607.53 then 1,528.57, and 1,520.15 then **1,574.56** (+5.2% and +3.6%). UD-Q5_K_M's
long read (`--ram-gb 16`, 4,007 experts in VRAM), one job, the final build first: **1,386.51** for 1,350.98 (+2.6%); it
waits on the CPU's experts and the drive for more of its time.

#### The bits

- `kbench mma exact` (the placed kernels in `KBENCH_PLACED`'s shapes, default seven, and the rows of 1,040 x 2,048, 260 x
  8,192 and 8,192 x 256, a run of 150 positions): every output of every kernel the CPU's (`mma::check`'s arithmetic), on
  every build of this section; on the final one 264 of 264 kernels with three shapes, among them 2026-12-09's 192.
- The 46-token gates, `verify ... --vram-gb 9 --still --batch 46`, c5b9cf84's executable and this build in one job: with
  `KEYHOLE_MMA_FROM=9` (every product of the run on the units) UD-IQ4_XS `f33cd26bc28fb37a`, UD-Q4_K_M `c42b423530e5061c`,
  UD-Q5_K_M `d3cd0fcc3e56e0e7`, UD-Q6_K_XL `dd93438a7ad289db`, the 8-bit file `368572e493765b72`, the 4-bit-experts file
  `5139c259293c4604` (its own check), all 1,840 picks each and the same hash from both; without it UD-IQ4_XS
  `ccedd55e2892fec9`, UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q6_K_XL `0327825f23a1ce3d`.
- `cargo test`: 304 passed, 0 failed, 1 ignored. `mma::tests::amd_words_as_before` hashes 2026-12-09's kernels as before; it
  now writes the markers' kernels for AMD's units in their own shapes whatever the process's device took (in the full run a
  test's device took the placed kernels first, and the markers' group failed). `placed_kernels_are_written`: every
  packing and product size in each placed shape, and the engine's marker giving the placed kernel of its own shape.

#### Not done, not checked

- The limbs made once ahead for the placed kernels (`placed::limbs`, `kbench mma placed`'s `+m`): Q5_K's 12,288 x 2,048 at
  2,048 positions 6.414 ms for 7.150 in 64 x 32 (both before Σx by halves), the Q8_0 products the same or slower, the
  260-row products 80% slower (their pass reads 67 MB of x). Some 1% of a read for 19 MB of VRAM and a pass of its own
  in the engine's jobs: not built into the engine.
- The placed kernels are AMD's units' alone (subgroups of 64, products of 16 x 16 x 16); NVIDIA's keep theirs. Other AMD
  cards and drivers take them only where the probe finds the threads' components as written; none was tried.
- The experts by expert keep 2026-12-09's kernels (`Rows::Expert`).
- Each product's shape is this card's; `engine tune` does not search them.
- The other files' long reads were not run (UD-Q5_K_M's fixed products 10.6% faster at 2,048 by kbench).

### A long read's hand-offs, its convolution and where its time goes kernel by kernel (2026-12-19)

UD-IQ4_XS, the release 0.1.19 records' variables (`results/archive/vs-llamacpp-history.md`, "Keyhole 0.1.19") with `KEYHOLE_TUNED=0`, the
head's 4-bit copy and `--draft 8 --tokens 2`; the long read is `$C/lead/p100k.bin` at `--ctx 131072 --ram-gb 16`. A read
goes in pieces of 2,048 positions and pairs of 4,096 (`qwen4.rs` MAX). The card's VRAM budget was 15.05 GB at the start
of this sitting (15.68 in 0.1.19's), so the long read's load held 5,441 experts where 0.1.19's held 5,817. Every speed
below is one run, and every comparison two builds back to back in one rig job.

**In short:**
- **Where the time goes** (main `c5b9cf84`, `KEYHOLE_TIMES=2 KEYHOLE_TIMELINE=20`, 1,494.33 tok/s, 0.669 ms a token): of
  the GPU's queue in its order, the layers up to their picks 0.402 ms a token (62%), the experts by expert 0.151 (23%),
  the shared expert and VRAM's by position 0.022, h′ and the picks copied back 0.013, the CPU's sums copied in 0.017, the
  GPU idle for the CPU 0.033. Kernel by kernel (`KEYHOLE_TIMES=3`, below), the layers up to their picks are the fixed
  products 0.269 ms a token (Q5_K 0.124 in one kernel on the units, Q8_0 0.109, Q6_K 0.033), the attention 0.045, the
  norms and write-backs 0.028, the delta rule 0.027, the indexer 0.014, the convolution 0.010 and the router 0.008. The
  attention layers take 12.0 to 12.7 µs a position at this read's depth, the others 8.8 to 9.4.
- **Five changes**, each its own commit, every word as before: each piece's CPU sums written by the CPU straight into
  VRAM (Resizable BAR), a pair's second piece with a sum of its own there, where wgpu's queue copied 16.8 MB in 0.7 to 1.0
  ms of every piece-layer (`KEYHOLE_PIECE_BAR=0`: as before); the linear attention's convolution a thread a channel and
  position for pieces of 512 positions or more, where a thread walked every position of a channel in 128 workgroups
  (`KEYHOLE_CONV_LONG=0`, `KEYHOLE_CONV_FROM=N`): 10.0 → 3.4 µs a token; a long piece's h′ copied into RAM the CPU
  reads it from where it is, where the CPU copied it out of a staging buffer (some 1 ms a piece-layer; `KEYHOLE_LONG_X=0`),
  and the next layer's guesses left out where RAM holds every expert of it that VRAM lacks (`KEYHOLE_GUESS_ALL=1`); a
  piece's embedding and n-gram rows decoded over the pool's threads into lists of their own (before a pair's first layer
  and at its n-gram layer the GPU waited 6 to 10 and 10 to 17 ms for them, now 1.4 and 3.0); and the head's rows of a
  piece's tokens, for its run after the piece, decoded over the pool too (the read of 8,830 tokens: the head's runs 5.4
  ms for 58.4).
- **The long read**, this build against main's executable in one rig job each: 1,597.65 tok/s for 1,529.94 (main first)
  and 1,585.77 for 1,525.99 (this build first): +4.2% on the means, 0.628 ms a token for 0.654. The app's configuration
  (50,000 tokens of the chat prompt five times over at a context of 262,144, `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 --ram-gb
  14`): 1,603.53 and 1,596.84 run before and after main's 1,546.89 (+3.5%). UD-Q5_K_M's long read, the build before the
  last two changes: 1,365.15 for 1,356.54 (+0.6%: past 80,000 positions its pairs wait for the CPU and the drive).
- **The bits**: 8,830 tokens of the long read's text read at `--ctx 32768 --vram-gb 9` and 16 tokens written, every
  logit kept (`--save`): 15,927,876 bytes, `3811eeaa0529cf90`, for main and for each build of this section. The
  convolution's kernels give every word of the walk's (`kbench rewrites conv`), and UD-IQ4_XS's 46-token gate prints
  `ccedd55e2892fec9` with them from 9 positions on (`KEYHOLE_CONV_FROM=9`). `cargo test`: 303 passed, 0 failed.
- **Not kept**: h′ brought into RAM by the copy engine from VRAM of its own, the CPU waiting only before its own experts:
  the read no faster (1,563.88 and 1,558.99 tok/s for 1,560.43 and 1,545.03), since while the copy engine copied, wgpu's
  queue began its next work some 0.6 ms later (`docs/negative-results.md`).

```
# E: main's executable of 2026-12-19 (the engine of c5b9cf84) against this section's build, each with these variables
ENV="KEYHOLE_TUNED=0 KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q --draft 8
# the app's configuration: chat5.bin (cat $C/qwen-keep/chat.bin five times), --ctx 262144 --ram-gb 14, KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
# the bits: the first 8,830 tokens of p100k.bin, --tokens 16 --ctx 32768 --vram-gb 9 --save RUN.bin, without KEYHOLE_REJECT ... KEYHOLE_PARK
```

#### Where the time goes

`KEYHOLE_TIMELINE=L` stamps the GPU's queue at each part of a pair's work, in the queue's order; summed over the 25 runs of
the long read (`KEYHOLE_TIMES=2 KEYHOLE_TIMELINE=20`), seconds of 64.53 in the queue and ms a token:

| part | main | this build |
|---|---|---|
| the layers up to their picks | 40.19, 0.402 | 40.02, 0.400 |
| the experts by expert | 15.05, 0.151 | 15.27, 0.153 |
| the shared expert and VRAM's by position | 2.23 | 2.24 |
| h′, the picks and the guesses copied back | 1.27 | 0.12 |
| the CPU's sums copied in | 1.66 | 0.25 |
| idle for the CPU's sums | 1.49 | 1.02 |
| idle for a submission | 1.77 | 2.23 |
| the scratch | 0.66 | 0.49 |
| in all | 64.53 | 61.87 |

(this build: the one before the section's last change, at 1,559.43 tok/s timed.) A pair's layer in the middle of the read
takes 62 to 63 ms for 4,096 positions: each piece up to its picks 20.7 to 20.9, its experts by expert 7.8 to 7.9, the shared
expert 1.1. The CPU computes a piece's experts in 23 to 25 ms of the 31 the GPU spends on the other's work; past 80,000
positions, with fewer experts in VRAM (the keys take their room), the CPU takes 29 to 31 ms and the GPU waits 2 to 4.5 ms
a pair-layer for its sums. The balance prices the CPU's part there at 23.9 ms for 32.0 measured (pair 22).

**Kernel by kernel.** With `KEYHOLE_TIMES=3` each kernel of a piece's layer up to its picks, and of its shared expert, runs
in a compute pass of its own with the GPU's clock after it (`encode.rs` `Timed`, `batch.rs` `Kinds`), and the read's end
says where those layers' time went by kind, by kernel and by layer. The passes and stamps cost some 1%. The long read on
main's code (us a token, the layers up to their picks):

| kind | 100,000 tokens at 131,072 | 8,830 fresh at 32,768 | 50,000 at 262,144 (KV16, KVRAM) |
|---|---|---|---|
| all | 401.7 | 383.4 | 390.7 |
| Q5_K products (one kernel on the units) | 124.4 | 124.6 | 125.4 |
| Q8_0 products | 108.9 | 110.6 | 110.0 |
| Q6_K products | 32.8 | 32.8 | 33.0 |
| attention (one kernel) | 45.1 | 35.5 | 37.0 |
| norms and write-backs (`combine` 12.7, `after_moe` 8.0, `after_mixer` 6.7) | 28.3 | 27.6 | 28.3 |
| delta rule (walk 14.5, prep 9.4, norm 2.9) | 26.9 | 26.7 | 27.0 |
| indexer | 13.8 | 4.2 | 8.6 |
| convolution | 10.0 | 10.0 | 10.0 |
| router (the router and the next layer's guess) | 7.8 | 7.8 | 7.8 |

The shared expert's two products on the units take 21.4 µs a token more (the fresh read, this build). The attention's cost
a position is nearly flat past 2,050 positions, where the indexer's budget of 512 blocks bounds what a query reads; its
kernel (`attend_group`) holds 217 VGPRs a thread and 29.7 KB of workgroup memory (`kbench isa attend_group`).

#### What was built

- **The CPU's sums straight into VRAM** (`batch.rs` `piece_bar`, `cpu_layer`; `pairs.rs` `Pair::cpu_in`; `open.rs`). A
  step's CPU part already wrote its sum into `cpu_in` where it is in VRAM the CPU writes; a piece's went through
  `queue.write_buffer`, a copy of 16.8 MB at 2,048 positions that took the GPU 0.7 to 1.0 ms of each piece-layer and the
  CPU some 0.9 ms. Now the tasks that add each position's sum (16 of them) add it in a row of their own, in the same
  order from zero, and write the row into VRAM over the card's link, each task reading its last word back before it
  ends (`gpu::landed`). A pair's two pieces read `cpu_in` in turns outside the queue's order now, so the second has a sum
  of its own (16.8 MB of VRAM, some 10 experts), its first layer's embedding written there, and its last layer's copied
  into the first's once the pair is done, for the output.
- **The convolution of a long run** (`qwen4_kernels/delta.rs` `conv_long`, `conv_ring`; `open.rs`). `conv` gives each of
  the 8,192 channels a thread that walks the run's positions: 128 workgroups each waiting on its loads one position after
  another, 0.68 ms of each linear layer of a piece of 2,048. For runs of 512 positions or more `conv_long` takes a
  thread a channel and position, each u by `conv`'s own text from the projection or, before the run, the state's three,
  and `conv_ring` then writes the state's copies the ring keeps, one thread a channel reading what it needs of the state
  before it writes. Written with the position's own value read after the three before it, the driver of 2026-12-17
  gave the positions that read the state a value of 0 for it (`kbench rewrites conv` with `KBENCH_CONV_FORM=late`: every
  word of the first three positions' u wrong); read first, every word of u and of the state is the walk's for runs of 1
  to 2,048 positions, from one copy and from a ring of eight.
- **h′ into RAM the CPU reads it from** (`batch.rs` `LongX`, `Part::h`; `gpu.rs` `copies_seen`). A long piece's h′ went into
  a staging buffer, which the CPU mapped and copied out (some 1 ms a piece-layer): wgpu's queue now copies it into RAM
  the CPU caches, mapped for the program's life (16.8 MB for each of a pair's pieces), in the submission that copies the
  picks, and the CPU's experts read it there.
- **The next layer's guesses left out where they ask for nothing** (`batch.rs` `guess_needed`, `guess_late`). A layer's
  guesses (the next layer's router on its h′, a kernel and 2.1 MB copied back, then each position's first ten on the
  CPU) serve only to read ahead what RAM lacks. Where the store holds every expert of the next layer that VRAM lacks
  when the layer is submitted, they are left out; where it has let one go by the time the picks are read, they are made
  then, on the same h′, so that what is read ahead is what it was. On the long read they were left out at 0 to 21 of a
  piece's 39 layers, none made late.
- **The head's run of a piece** (`draft.rs` `head_run`): after each piece the head keeps its cache up with it, and the
  main thread first decoded the head's table row of each of the piece's tokens, one after another, the GPU idle; now over
  the pool's 16 threads from 256 tokens on.
- **A piece's start** (`rows.rs` `rows_ask`, `rows_take_parts`; `batch.rs` `pieces_begin`, `rows_due`). The embedding rows of
  a piece from the table in RAM (`KEYHOLE_TABLE=1`), and at the n-gram layer the rows read ahead, are decoded over the
  pool's 16 threads, each run's into a list of its own made without zeros, where the main thread decoded the first (6 to
  10 ms for a pair, the GPU idle) and the second went into one list of zeros over threads started for it, each run's
  part then copied out (10 to 17 ms). A long piece's h′ and its CPU sums no longer get lists of their own unless a layer
  fills them (they are in RAM the GPU writes and in VRAM the CPU writes).

#### The reads

One run each, the order as given, in one rig job a line, each build against the one before it or against main's executable:

| read | first | second |
|---|---|---|
| 100,000 at 131,072, the CPU's sums into VRAM alone | main 1,521.57 | 1,536.02 (5,431 experts for 5,441) |
| the same, with the convolution | 1,568.62 | main 1,516.10 |
| the same, the copy engine's h′ (waited at once) | previous 1,560.43 | 1,563.88 |
| the copy engine's h′ waited only before the CPU's experts | 1,558.99 | previous 1,545.03 |
| and the guesses left out | 1,576.99 | previous 1,564.52 |
| h′ into RAM by the queue in place of the copy engine | 1,576.10 (5,551 experts) | previous 1,577.40 (5,530) |
| a piece's start over the pool | 1,592.78 | previous 1,579.88 |
| the head's rows over the pool | 1,600.18 | previous 1,545.22 |
| the same, the other order | previous 1,561.55 | 1,581.62 (5,503 experts for 5,556) |
| main against this build | main 1,529.94 | 1,597.65 |
| this build against main | 1,585.77 | main 1,525.99 |
| 50,000 at 262,144, the app's | 1,603.53, then main 1,546.89 | then 1,596.84 |
| UD-Q5_K_M, 100,000 at 131,072 (one job each) | 1,365.15 | main 1,356.54 |

A read of 8,830 tokens at 32,768 varies by up to 9% from run to run in one job: its first pair waits 205 to 475 ms for
its n-gram rows, which the drive read in 287 to 561 ms after they were asked for, later runs of a job slower (`KEYHOLE_TIMES`
on six runs of three builds); its numbers here are left out for that.

#### Not done, not checked

- The gates of the other files, a token at a time and with `--batch 46` (UD-IQ4_XS's with `--batch 46` was run, with
  `KEYHOLE_CONV_FROM=9`); the 8-bit and 4-bit-experts files' reads; Flash-Next, whose long reads take the convolution's
  kernels too.
- The reads a session makes after its replies (`KEYHOLE_READS`): pieces under 512 positions take the CPU's sums into VRAM,
  the guesses left out and the rows over the pool, not the convolution's kernels or h′ in RAM.
- After each piece the main thread counts its positions' uses in RAM one position after another, some 18 ms for a pair
  of 4,096 (`KEYHOLE_TIMES`), the GPU idle: each expert's counts follow its own uses alone, so they could be counted an
  expert a thread with the same words; not built.
- Why the copy engine's copies held wgpu's queue back; whether the moves' copies of a long piece do the same (a piece's
  experts begin some 0.7 to 1.2 ms after the layer before them in the queue where its moves are 5 or 6, 0.1 to 0.5 where
  they are 2).
- The attention, the delta rule's walk and the write-backs, together a fifth of the layers up to their picks, were timed,
  not changed.

### A long piece's delta rule with every workgroup at once, and where the attention's time goes (2026-12-19)

The long read (100,000 tokens of UD-IQ4_XS at a context of 131,072, pieces of 2,048, the 0.1.19 records' variables)
took 0.669 ms a token on main c5b9cf84, of which 0.402 the layers up to their picks, and of those 0.132 the kernels
that are not products: the attention 45.1 us a token, the norms and gates 28.3, the delta rule 26.9 (its walk 14.5, its
prep 9.4, its norm 2.9), the indexer 13.8, the convolution 10.0, the router 7.8 (each kernel timed in a pass of its own
by a build that prints them with KEYHOLE_TIMES=3, which is not part of this change). This section makes the delta
rule's walk and prep faster with the same words, and records what was measured of the attention and of the indexer's
long scores and not changed.

**In short:**
- **The walk** (`delta_chunk_walk`) asked for four vec4s of a row at once and passed Y through workgroup memory: 118
  VGPRs, so a compute unit held three of its workgroups of 256 threads, and of its 256 workgroups the last 16 waited
  for a second round (0.65 ms a piece of 2,048 with up to 240 dispatched, 1.00 from 241). Two vec4s of a row at a time
  and Y in a register: 71 VGPRs, every workgroup at once, **0.79 ms for 1.04** (-24%).
- **The prep** (`delta_chunk_prep`) staged q̂ and v in workgroup memory beside k̂: 41 KB, one workgroup a compute
  unit. Without them (q̂ taken as q times 1 / |q| where the products read it, v where U reads it, U written once every
  thread has read its v): 25 KB, two, **0.46 ms for 0.63** (-27%).
- **The same words**: every word of the prep's U, W, products and three numbers, and of the walk's outputs and
  states, at pieces of 2,048, 1,000 and 75; the gates that force the chunks print the hashes of record.
- Together about 6 us of the read's 669 a token (0.9%). On a read of 50,000 tokens at the app's configuration, one run
  each in one rig job, the GPU's layer up to its picks took 18.769 ms on average for main's 18.985 (-1.1%); the read's
  rate (1,515.08 tok/s for 1,539.68) is inside what one run of a read tells apart.
- **The attention** of a long piece, on a real read's numbers, is held by the queries' broadcasts out of workgroup
  memory and by the keys' reads alike, and its values come near what the caches give: no rewrite of the kernel tried
  was faster (all with the same words; `docs/negative-results.md`). Neighbouring positions share 62% of their blocks:
  reading the blocks a piece's positions share once is what is left, not built.

#### The tools

- `kbench walk [COUNT] [ROUNDS] [FORMS...]`: the prep, then the walk, on random inputs at Qwen4-35B-A3B's shapes (16 key
  heads, 32 value heads, a projection of 12,352 floats a position, a ring of 8 copies of the state), each form against
  main's prep and walk word for word, and its time on the GPU's clock right after the prep, as a layer runs them.
  Forms: `built`, `main` (the walk as main had it), `rRkK` (R vec4s of a row and K keys asked for at once), `prep:built`,
  `prep:staged` (main's prep), and `+norows`, `+nostate`, `+noout` (parts left out, wrong numbers, for the time).
  KBENCH_WALK_GROUPS=N dispatches N of the walk's workgroups.
- `engine run ... KEYHOLE_DUMP_ATTN=DIR` (without `--head`: the head's own run over the same positions would leave its
  rows there): after the read, the last sparse-attention layer's rows of the read's last piece (its queries, the
  projection with its gates, the indexer's choice, the attention's output) and that layer's keys and values, each a
  file of DIR. `kbench attn DIR [ROUNDS] [FORMS...]` runs the long piece's attention on them by form, each word against
  the engine's own output, and says how much the piece's positions share the blocks the indexer chose.
- `KBENCH_LONG=FORM,... kbench indexerlong`: forms of the indexer's long scores beside IDX_SCORES_LONG.

#### The walk

```
kbench walk 2048 7 main built main built        # and with 1000 and 75 in place of 2048
KBENCH_WALK_GROUPS=N kbench walk 2048 5 main r2k2
```

| a piece of | main's walk, ms | this one, ms | VGPRs |
|---|---|---|---|
| 2,048 | 1.031 to 1.036 (best of 7) | 0.787 to 0.789 | 118 for 71 |
| 1,000 | 0.478 (median of 3) | 0.379 | |
| 75 | 0.078 | 0.061 | |

By the workgroups dispatched (of 256; a piece of 2,048, best of 5, ms):

| dispatched | 200 | 232 | 240 | 241 | 248 | 256 |
|---|---|---|---|---|---|---|
| main's walk (118 VGPRs) | 0.632 | 0.650 | 0.651 | 1.001 | 1.007 | 1.003 |
| rows and keys two at a time (72 VGPRs) | 0.811 | 0.829 | 0.832 | 0.894 | 0.881 | 0.884 |

The walk kept asks for two vec4s of a row and four keys at once. The other batches, and two positions a thread or the
next chunk asked for ahead, lost (`docs/negative-results.md`, "The delta rule's walk in other forms"). Without Y in
workgroup memory alone (14,848 bytes of it for 16,896) the walk still took 102 VGPRs and 1.012 to 1.020 ms. Parts of
main's walk left out (wrong numbers): without the rows of X and Y 0.60 ms, without the state's update 0.91, without the
outputs 1.03, without all three 0.33.

#### The prep

```
kbench walk 2048 7 prep:staged prep:built prep:staged prep:built    # and with 1000 and 75
```

| a piece of | main's prep, ms | this one, ms |
|---|---|---|
| 2,048 | 0.621 to 0.625 (best of 7) | 0.457 to 0.459 |
| 1,000 | 0.322 (median of 3) | 0.241 |
| 75 | 0.039 | 0.026 |

`kbench isa` of both: 140 and 142 VGPRs, 41,984 and 25,600 bytes of workgroup memory.

#### The bits

- `kbench walk`: 0 words of U, W, the products, the three numbers, the walk's outputs and its states differ from main's
  at pieces of 2,048, 1,000 and 75 (chunks shorter than 32, and the ring's last seven positions as chunks of one).
- The 46-token gates with the chunks forced (`KEYHOLE_DELTA_CHUNK_FROM=9`; `verify ... --vram-gb 9 --still --batch 46`),
  this build and main's executable: UD-IQ4_XS as runs of 23 `8b62c19f58948749`, as one run of 46
  (`KEYHOLE_HALVES_FROM=0`) `01a11c67db17c1b3` (the KL -1.0e-9), UD-Q5_K_M as one run of 46 `5c6f3752855d2a8c`, every
  top token of 46 the reference's: the hashes of record ("A long piece's delta rule by chunks"). The default gates never
  reach the chunks (pieces under 512 positions).
- `cargo test --release --offline --manifest-path engine/Cargo.toml`: 303 passed and 13 passed, 0 failed, 1 ignored.

#### The read

```
bash run.sh EXE NAME xs app KEYHOLE_TIMES=1     # main's executable, then this build's, in one rig job
```

A session-shaped prompt of 50,000 tokens at the app's configuration (`--ctx 262144`, `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`,
`--ram-gb 14`, the head, the 0.1.19 records' variables): the GPU's layer up to its picks, the mean over the read's 13
pieces' lines "on the GPU's clock, ms a layer: up to the picks", 18.985 ms for main and 18.769 for this build; the read
1,539.68 and 1,515.08 tok/s. A fresh read of 8,830 tokens, main, this build, this build, main: 1,467.86, 1,471.03,
1,505.38, 1,518.09 tok/s. The kernels' own times give the delta layers 0.42 ms a piece-layer less, about 6 us a token:
below what one run of a read tells apart. Not run: the long read in both orders.

#### Where the attention's time goes (measured, not changed)

```
KEYHOLE_DUMP_ATTN=DIR bash run.sh EXE dump xs long      # without --head
kbench attn DIR 5 group group+cut_values group+cut_values+noload group+cut_values+noq group+cut_values+noq+noload group+cut_scores group@same group~16
```

The long read's last piece (1,696 positions from 98,304, layer 39): ATTEND_GROUP 7.15 to 7.33 ms (4.32 us a
position-layer, the profile's 44 us a token over ten layers), every one of its 6,946,816 words the engine's.

| ATTEND_GROUP with (wrong numbers but the first row) | ms |
|---|---|
| everything | 7.15 to 7.33 |
| no values' sums (the scores, their maxima and sums) | 4.33 to 4.41 |
| ... and no key loads (a key's first vec4 for all its dimensions) | 3.75 to 3.97 |
| ... and no query loads, the keys read | 3.93 to 4.07 |
| ... neither | 1.09 |
| no scores' sums (the values) | 2.56 to 2.61 |
| every position on the first one's blocks | 5.93 to 6.11 |
| keys and values in 16 bits (KEYHOLE_KV16's kernels) | 5.95 |

So the scores' 256 multiply-adds a key and head take a third of their time; each dimension's queries, broadcast out
of workgroup memory to the wave (eight loads of 16 bytes for 32 multiply-adds), and the keys' reads each take about
2.8 ms over them, mostly at once. The values come near what the caches give: every position on the same blocks, or
values half the size, takes 0.3 ms off them. The kernel holds 217 VGPRs and 29,696 bytes of workgroup memory: one
workgroup a compute unit. Its rewrites, each with every word the same, lost (`docs/negative-results.md`, "A long
piece's attention in other forms").

How much a piece's positions share (the same piece): of a position's 512 blocks the next position chose 61.9%, the
fourth after it 41.5%, the sixteenth 29.9%, the 1,024th 13.1%; a tile of 2, 4, 8, 16 and 64 neighbouring positions
reads 707, 1,003, 1,448, 2,099 and 4,182 distinct blocks for 1,024 to 32,768; the piece reads 14,417 of the context's
25,000. A kernel that reads each block a tile shares once, each position's sums in its own order (a score is a chain
over 256 dimensions on one thread, the values' sums a chain over the position's blocks in order, which a walk of the
tile's blocks in order keeps), could take the keys' and values' bytes from the caches down by 2 to 3 times at tiles of
4 to 8; its queries' broadcasts are not fewer. Not built.

At the app's configuration (100,000 tokens of the same prompt at a context of 262,144, `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`,
the build that times each kernel in a pass of its own): the attention 38.5 us a token (the long kernel 30.3, the same
through the cache's table past 81,920 positions 7.1), the indexer 14.0 (its long scores 10.0), the cache's resolve
and gather 2.2.

#### The indexer's long scores (measured, not changed)

`kbench indexerlong 2048 3`: IDX_SCORES_LONG 0.298, 2.757, 4.955 and 6.038 ms a layer at 4,096, 65,536, 131,072 and
196,608 positions, 4.5 to 8.6 T multiply-adds a second. Its machine code takes each head's queries by scalar loads in
batches of 1 to 12, each waited for before its multiply-adds (98 SGPRs, 134 VGPRs); asking for them in larger batches
in the source changed nothing (`docs/negative-results.md`).

#### Not done, not checked

- The attention by tiles of a piece's positions (above); the norms and gates (the mixers' output `combine`, 12.7 us a
  token, reads n and g, 64 KB a position at 455 GB/s: in the up product's epilogue it would save g's write and read);
  the router; the indexer's long scores in another form.
- The long read in both orders, the other files (only the gates above), Flash-Next's reads (the same kernels), and
  reads deeper than 100,000 positions were not run with this build. The change is in the kernels' text, for every
  card; only this RX 7900 GRE ran it.

### The four sections of 2026-12-19 together

The four sections above, each measured against main's engine of the morning (`c5b9cf84`), merged into one build
(`b086d234`), against that same engine of the morning, back to back in one rig job a pair, the records' variables of
release 0.1.19 with `KEYHOLE_TUNED=0`, UD-IQ4_XS unless a row says otherwise. Other programs held some of the card that
day, so both engines held 5,552 to 5,563 experts in VRAM on the long read where release 0.1.19's records held 5,817.

```
ENV="KEYHOLE_TUNED=0 KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q --draft 8          # the long read
env $ENV KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 $E run $MUX $C4/warm-wiki-1200.bin chat5.bin --tokens 2 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8   # the app's configuration
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C4/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --batch S   # pieces of S
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8    # writing
```

(`chat5.bin`: the chat prompt five times over, as in "UD-Q5_K_M's long read" above.)

| read, tok/s | the morning's engine | the four together | |
|---|---|---|---|
| 100,000 tokens at 131,072, this build first | 1,531.67 | 1,857.82 | +21.3% |
| the same, the morning's engine first | 1,547.84 | 1,856.99 | +20.0% |
| 50,000 session-shaped tokens at 262,144, KV16 and KVRAM, 14 GB of RAM | 1,542.85 | 1,842.17 | +19.4% |
| the 1,354-token code prompt (the writing run's) | 928.54 | 1,038.38 | +11.8% |
| a tool's result, pieces of 150 | 876.92 | 920.15 | +4.9% |
| the same, pieces of 300 | 983.72 | 1,028.14 | +4.5% |
| UD-Q5_K_M, 100,000 tokens at 131,072 | 1,343.30 | 1,446.95 | +7.7% |
| writing: the code reply of 3,000 tokens | 273.15 | 273.07 | as before |

Every run of a pair wrote the same tokens. The 1,900 tok/s of the morning's aim on the long read is 2.3% further.

**The bits.** On this build: `cargo test` 304 and 13 passed, 0 failed; the gates of CONTRIBUTING.md, a token at a time
and with `--batch 46` where named: UD-IQ4_XS `ccedd55e2892fec9` (both), UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M
`bca5f6ec7b18dfa3`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d`, the
8-bit file `e93550f604997915` (both), Flash-Next `16771c64595339a2` (both); the 4-bit-experts file with `--batch 46`
printed the morning's engine's hash on the same check file.

**In a session in the app** on this build (UD-IQ4_XS, exact, a context of 262,144): 46 requests to 116,768 tokens; the
13 reads of 1,024 tokens or more, 78,338 tokens, at 1,557 tok/s (the fastest 1,701), the 3 of 256 to 1,023 at 1,298;
35,047 tokens written at 230.6 tok/s, most of them tools' calls. One session, not set against another.

**Not taken:** `KEYHOLE_MMA=dense` (the experts by expert of the other K-quant files' long pieces in the read's kernels
rather than on the units) read UD-Q5_K_M's 100,000 tokens at 1,482.02 tok/s for 1,415.10 and 1,430.56 (+4.2%), but its
long pieces' bits are then others than today's: off.

**Not done:** the other files' long reads with this build but UD-Q5_K_M; reads deeper than 100,000 positions; NVIDIA
(the convolution of a long piece and the delta rule's walk and prep run there too, in the same order of their sums;
their speed there is not measured); the kernels' shapes in the card's tune (the placed kernels and the experts' are this
card's measured choices).

### What a read waits for beside its kernels: a pair's uses, a first piece's moves and rows, and what RAM holds after a load (2026-12-20)

UD-IQ4_XS, the variables of "The four sections of 2026-12-19 together" (`KEYHOLE_TUNED=0`), main's engine of 2026-12-20
(release 0.1.21's kernels) against the builds of this section, back to back in one rig job a pair; every speed one run.
Besides the long read (100,000 tokens at 131,072) and the app's configuration (50,000 session-shaped tokens at 262,144),
three shorter reads, each a process's first: the first 16,384 tokens of the long prompt at 32,768 (`engine/fixtures/qwen-long-16k.bin`,
what Measure this PC reads), the code prompt's 1,354 tokens as one piece, and a tool's result in pieces of 300.

```
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q --draft 8          # the long read
env $ENV KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 $E run $MUX $C4/warm-wiki-1200.bin chat5.bin --tokens 2 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8   # the app's configuration
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-long-16k.bin --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8          # 16,384 tokens
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 32 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8      # the code prompt
env $ENV $E run $MUX $C4/warm-wiki-1200.bin $C4/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --batch 300  # pieces of 300
```

**In short:**
- **Where the time goes now.** The long read at 1,870.07 tok/s (0.535 ms a token; 5,525 experts in VRAM). Of the GPU's
  queue (timed, 53.63 s of 54.7): the layers up to their picks 0.366 ms a token (the fixed products 0.244 with the
  shared expert's, the attention 0.046, the norms and write-backs 0.029, the delta rule 0.022, the indexer 0.014, the
  router 0.007), the experts by expert 0.101, the picks and h′ copied back 0.013, idle for a submission 0.017, idle for
  the CPU's sum 0.008. Between two pairs the GPU did nothing for 18 to 20 ms of a pair's 2.16 s, while the main thread
  counted the pair's uses.
- **A process's first read waits for the drive, not for its kernels.** The load puts in RAM the experts the warm-up used
  lately (some 830 of the 4,047 that VRAM lacks at a context of 32,768) and the copies of VRAM's that it read on their
  way; the others come from the drive when the prompt first picks them. The code prompt's 1,354 tokens took 1.30 s, of
  which the GPU computed 0.58: a layer of 32.3 ms held 14.5 of kernels, 7.7 waiting for one thread to pack the 34
  experts the piece moved into VRAM, 2.3 for their copies, 2.4 for the drive to read them, and its CPU's experts waited
  6.0 ms for the drive; the n-gram layer's rows kept the GPU idle 103 ms more. The first pair of the long read took 76.6
  ms a layer where the pairs after it took 54.2.
- **Three changes, each with the same numbers as before** (the pinned read below): a pair's uses counted a layer's
  experts a task of the pool's (18 to 20 ms a pair become 2.6 to 2.8; `KEYHOLE_TOUCH=alone`: as before); a chunk of
  four moved experts or more packed by four threads (`KEYHOLE_MOVES_PACKERS=1`: as before); a run's n-gram rows read in
  the file's order (`KEYHOLE_ROWS_SORT=0`: as before).
- **A switch, off: `KEYHOLE_RAM_FILL=1`** reads every expert VRAM lacks into RAM behind the load (a server does not
  wait for them; `run` does, before its prompt's time begins: 3,214 experts in 1.21 s). With it and `KEYHOLE_VRAM_CPU=0`
  the code prompt read at 1,395, 1,386 and 1,231 tok/s for 1,010, 879 and 893, the 16,384 tokens at 1,864.67 and 1,851.99
  for 1,772.15 and 1,794.48, the long read at 1,878.94 and 1,864.66 for 1,846.25 and 1,844.41.
- **Why it is off.** In a long piece the CPU takes some of VRAM's experts where it would otherwise idle, those RAM holds
  copies of (`scratch_choice`; AVX-512 only), and the CPU and the GPU round an expert's sums differently. So a long
  read's numbers follow from what RAM holds: with RAM filled alone, the pinned read's logits are others than before (the
  same 16 tokens written, each one's most likely token the same, the worst KL divergence 4.3e-3). With `KEYHOLE_VRAM_CPU=0`
  they are others too, by as much (3.2e-3), and then the same with RAM filled or not, bit for bit: what RAM holds no
  longer reaches them. The loan itself no longer pays here since release 0.1.21's experts' kernel: without it the long
  read went at 1,866.99 and 1,860.04 tok/s for 1,846.66 and 1,855.06 with it.

- **A second switch, off: `KEYHOLE_MMA_UP=0`** keeps a long piece's up products of the mixers (8,192 rows of 256
  weights, Q6_K) on the batch's kernel, off the matrix units: 21.0 us a position of the 16,384 tokens for the units'
  26.3, and the read at 1,893.21 and 1,798.61 tok/s for 1,862.48 and 1,774.69 (one job, alternating, the first pair of
  runs then the second). A product of so few weights a row is better off the units. Off because a long piece's bits are
  then a step's for that product, not the units' (the pinned read below: the same tokens, the worst KL 4.3e-3).

#### Where the time goes

`KEYHOLE_TIMES=2 KEYHOLE_TIMELINE=20`, the GPU's queue in its order summed over a read's pairs, ms a token (the long
read timed at 1,826.80 tok/s, the app's configuration at 1,821.69, the 16,384 tokens at 1,850.58):

| part | the long read | the app's configuration | 16,384 tokens |
|---|---|---|---|
| a piece's layer up to its picks | 0.3655 | 0.3502 | 0.3483 |
| the experts by expert | 0.1010 | 0.1003 | 0.1047 |
| the shared expert and VRAM's by position | 0.0194 | 0.0192 | 0.0193 |
| the picks and h′ copied back | 0.0128 | 0.0128 | 0.0128 |
| idle for a submission | 0.0169 | 0.0157 | 0.0262 |
| idle for the CPU's sum | 0.0083 | 0.0157 | 0.0155 |
| the scratch | 0.0077 | 0.0208 | 0 |
| the experts' tables, the CPU's sums copied in | 0.0047 | 0.0048 | 0.0041 |

Kernel by kernel (`KEYHOLE_TIMES=3`, the long read, us a position of the layers up to their picks and the shared
expert, 386.55 in all): Q8_0 products 128.82 (five kernels: 44.63, 39.40, 24.31, 13.21, 5.71), Q5_K products 105.28 (one
kernel), the attention 46.21, the norms and write-backs 29.21 (`combine` 13.16, `after_moe` 8.16, `after_mixer` 6.66),
Q6_K products 26.50, the delta rule 21.66 (11.62, 7.04, 3.00), the indexer 14.22 (its long scores 10.01), the router
7.35, the convolution 3.44, BF16 products 3.21, the picks 0.64. On the 16,384 tokens 368.60 in all, the attention 39.23
and the indexer 5.13.

The queue's order in a pair is X's layer up to its picks, Y's experts of the layer before, Y's layer, X's experts, X's
next layer: a piece's experts follow the other piece's layer. In the middle of the long read the CPU is ahead of the
GPU: it waits some 9.8 ms of a piece's layer for the picks, and its sum is there some 14 ms before the GPU reaches it.
Outside its layers a pair of 4,096 positions spent (the long read, mean of the pairs after the first) 19.7 ms counting
its uses and 3.1 ms waiting for its n-gram rows. The 17.9 ms that `KEYHOLE_TIMES` prints for making room where the
context's keys reach (some 100 experts leave VRAM and 99 move to the slots they free) are the queue's work before it,
which that line waits for; the moves themselves take a millisecond or two (below).

`KEYHOLE_SUBMITS=1` (new): `run` says how often each place submitted work to the GPU. The 16,384 tokens: 1,941
submissions, six a piece's layer (the layer up to its picks, the shared and VRAM experts, two rounds by expert, the
card kept busy, the mark the moves' copies wait for).

#### The three changes

- **A pair's uses a layer's experts a task** (`qwen4/batch.rs` `pieces_touch`, `store/slots.rs` `touch_run`, `tiers.rs`
  `Recent::tokens`, `WorthRun`). After each piece or pair the main thread counted every position's experts as used, in
  the store and in the counts the moves go by, a position at a time, fading 10,240 counts a position. An expert's
  numbers follow from its own uses alone, so each layer's experts are counted by a task of the pool's in the positions'
  order. `KEYHOLE_TOUCH=check` counts both ways in a read and holds every number of the one against the other's (a
  read of 16,384 tokens: the same); two tests do so on made-up routing. 18.4 to 21.8 ms a pair became 2.6 to 2.8. The
  long read, this build first then main's, and the other order: 1,857.34 then 1,845.71, and 1,839.54 then 1,849.08.
- **A chunk of moved experts packed over threads** (`qwen4/moves.rs`). The thread that gives a long piece's moves to
  the copy engine packed them one after another, some 0.23 ms an expert. A chunk of four or more is packed by four
  threads started for it (eight packed no faster): the code prompt's 308 ms of packing became 120 to 123, and it read at
  1,052.19, 1,053.40 and 1,050.92 tok/s for 991.92 and 1,033.37 (one job, alternating). With RAM filled (below), where the
  packing is more of what is left: 1,296.10 and 1,310.53 for 1,187.20 and 1,120.84, the 16,384 tokens 1,921.08 for 1,873.45.
- **The n-gram rows in the file's order** (`qwen4/rows.rs` `publish`). A run's 16 rows a token are scattered over the
  table by their hashes and were read in the tokens' order. Taken in the file's order, the code prompt's 15,942 reads
  were done 96.6, 99.4 and 104.3 ms after they were asked for, for 124.3, 124.7 and 200.2 (one job, alternating; with RAM
  filled), and the prompt read at 1,415.78, 1,425.39 and 1,432.16 tok/s for 1,288.24, 1,388.30 and 1,390.05. With the
  drive idle beside them they still took 97 ms and more: some 165,000 reads a second, where the same drive gives 250,000
  and more to reads of one small region. By reader threads, in the file's order (two runs each but the first and
  last): 16, 231 ms; 32, 238 and 249; 64, 102 and 165; 128, 96 and 122; 256, 146. The 64 stay.

#### RAM after a load, and the CPU's loan of VRAM's experts

`KEYHOLE_RAM_FILL=1` (`qwen4/room.rs` `ram_fill`): where RAM has room for every expert VRAM does not hold and the mode
waits for the drive, the end of the load asks the store for those RAM lacks; they take its empty slots and then those
of the copies of VRAM's experts read first. `chat` and `serve` do not wait for them; `run` does, before it starts its
prompt's clock. One job each, the switch with `KEYHOLE_VRAM_CPU=0` first, then neither, alternating:

| read | with both | with neither |
|---|---|---|
| the code prompt | 1,395.00, 1,385.99, 1,231.28 | 1,010.48, 879.27, 892.69 |
| 16,384 tokens | 1,864.67, 1,851.99 | 1,772.15, 1,794.48 |
| the long read (both orders) | 1,878.94, 1,864.66 | 1,846.25, 1,844.41 |
| pieces of 300 | 1,068.54 | 1,059.92 |

The code prompt's layer then took 23.7 ms for 32.4: the moves' reads 0.1 ms in all for 94 to 224, the CPU's experts
waiting for the drive 0.4 ms a layer for 6.0 to 9.1, and the next layer's guesses left out at every layer (RAM holds
every expert they could ask for).

**The pinned read** (the first 8,830 tokens of the long prompt at `--ctx 32768 --vram-gb 9 --ram-gb 16`, 16 tokens
written, every logit kept with `--save`; 15,927,876 bytes, the first 16 hex digits of the file's SHA-256):

| engine | hash |
|---|---|
| main's of 2026-12-20, and this section's build | `528bd5ccac503d7e` |
| this build with `KEYHOLE_VRAM_CPU=0` | `0ed29de3f3e99132` |
| with `KEYHOLE_VRAM_CPU=0 KEYHOLE_RAM_FILL=1` | `0ed29de3f3e99132` |
| with `KEYHOLE_RAM_FILL=1` alone | `d196565750c0250c` |
| with `KEYHOLE_MMA_UP=0` alone | `8a6ed4b3c681ccc6` |
| with `KEYHOLE_MMA_UP=0 KEYHOLE_VRAM_CPU=0 KEYHOLE_RAM_FILL=1` | `bef2f694b021c883` |

All six wrote the same 16 tokens, and each token's most likely one is the same in all. Against the first, over the 16
tokens: without the loan the worst KL divergence is 3.2e-3 and a token's probability moves by 0.024 at most; with RAM
filled alone 4.3e-3 and 0.017; with the mixers' up products off the units 4.3e-3 and 0.017; with all three switches
6.0e-3 and 0.022. A long piece's routers pick eight of 256 experts, and a sum rounded otherwise changes a
pick where two are nearly equal: that is what carries a rounding to the logits.

#### Measured, not kept

- **The short runs' fused kernel for a long piece's mixers.** A step and a run of up to eight positions make a mixer's
  low-rank step, up product and output in one kernel (`kquant_wide::mixer_up_for`), which saves the output's own kernel
  (`combine`, 13.2 us a position). Given to the long pieces in the shape of the runs of eight, with the three kernels
  it stands in for left out: the up products 147.30 us a position for the units' 26.25 and the batch kernel's 21.0, and
  the 16,384 tokens at 1,618.46, 1,624.43 and 1,549.49 tok/s for 1,800.66 in the same job; the norms and write-backs
  15.91 us a position for 29.27, as `combine` no longer ran. That shape holds the positions' inputs in workgroup memory;
  a long piece would need a kernel of its own for it, not built.
- **The mark in the next layer's submission.** The word the queue writes after a piece's layer's experts, which the
  moves' copies wait for, went into the next layer's submission: 1,629 submissions for 1,941 on the 16,384 tokens, and
  the pairs after the first took 52.03 and 52.07 ms a layer for 52.10 and 52.17. A submission's boundary costs under
  0.05 ms; the 0.1 to 0.15 ms between two parts in `KEYHOLE_TIMELINE`'s lines are its own clocks' submissions.
- **The experts that stay where the keys' room grows, moved by one copy.** Each goes from its slot to a free one by two
  of wgpu's copies through a second buffer. Written as one raw copy command within the buffer for all of a buffer's
  moves, the line "the context's keys reach slot ..." said 19.3, 17.4 and 16.7 ms for 19.2, 18.5 and 16.3 (the 16,384
  tokens' three pairs after the first): its time is the wait for what the queue was given before. The first pair's 40
  moves, with nothing before them in the queue: 1.4 ms and 1.5.
- **The large Q5_K product's limbs made once**, priced again on release 0.1.21's kernels (`KBENCH_PLACED="own;128,32,2,2/1+m"
  kbench mma placed $MUX 5`): 6.490 ms a layer at 2,048 positions for 6.629, 0.4% of a read. The fixed products of a
  layer: 5.715 us a position as the engine takes them.
- **The attention's scores by a thread a key** (`kbench attnscores DIR 5 each key1x256 ... key64x256`, new, on the long
  read's last piece as `kbench attn` takes it; into a buffer of 222.6 MB): a thread one key and its key head's eight
  query heads' sums, the queries at addresses the same in every thread (the driver reads them into scalar registers:
  44 registers a thread for the kernel's 217). With 1, 2, 4, 8, 16, 32 and 64 dimensions asked for at a time: 46 to 49,
  18 to 20, 13 to 14, 7.2 to 7.4, 7.0 to 7.4, 7.1 and 6.6 to 6.7 ms (the last with 122,661 of 55,655,936 words others than
  the kernel's), every other form with every word; the short runs' kernel, a thread a score: 11.3. The scores take 4.33
  ms inside the long piece's kernel. A position's two key heads read 4 MB of keys, 7 GB a layer of this piece: with more
  workgroups at work at once, fewer of those bytes are still in the card's caches when the next position asks for them.

#### The bits

The gates of CONTRIBUTING.md on this section's build: UD-IQ4_XS `ccedd55e2892fec9` a token at a time and with `--batch
46`, UD-Q5_K_M `bca5f6ec7b18dfa3` with `--batch 46`. `cargo test`: 312 and 13 passed, 0 failed, 1 ignored. The pinned read
as above.

#### Not done, not checked

- The other files, NVIDIA, Linux and reads past 100,000 positions with this build; the app's own first request after a
  start (it reads as `run`'s first, by the same code; not timed in the app).
- `KEYHOLE_RAM_FILL` where RAM has no room for every expert VRAM lacks (the larger files at a long context): it reads
  nothing there. Never waiting it reads nothing either, as a pick's stand-in follows from what RAM holds.
- The 0.65 ms a piece's layer of h′ copied to RAM at the link's rate; the n-gram rows' wait of a request's first piece
  (55 to 65 ms of the code prompt with all of the above).

### A mixer's up product and its output in one kernel, on the matrix units and off them (2026-12-20)

UD-IQ4_XS, the variables and the reads of the section before (`KEYHOLE_TUNED=0`). Each read is this section's build
against itself with `KEYHOLE_UP_FUSED=0`, which keeps the kernels as they were, in alternation in one rig job; every
speed is one run. The kernels alone:

```
$K uplong $MUX 5                                  # a piece of 2,048 positions: the two kernels and the two in one, 18 shapes
$K uplong $MUX 5 1x2x16g128 1x2x16g256            # the shapes named alone; KBENCH_UP_WHERE=1 says where words differ
KBENCH_COUNT=150 $K uplong $MUX 7 1x2x16g128      # a shorter piece (also 300 and 46)
```

**In short:**
- **What changed.** A layer has two mixers, and for a piece of a prompt each ends in three kernels: the low-rank step,
  the up product g = W_u a (8,192 rows of 256 weights, Q6_K in this file: a row for each of the four streams of each of
  2,048 elements), and `combine`, which makes the mixer's output of each element, h = (1/4) Σ_s n_s σ(g_s). For a piece
  of 2,048 positions g is 67 MB that one kernel writes and the next reads again. The product's kernel now makes the
  output itself: the threads that hold an element's four rows add its four streams as `combine` does, and g never
  leaves their registers. There are two such kernels. One is on the matrix units (`mma::placed::mixer`), for the pieces
  the units take, of 512 positions or more. The other is in the shader language (`kquant_reads::mixer_up`), for shorter
  pieces of 128 positions or more, and for every long piece where the units do not take the product.
- **The numbers are the same.** Each kernel writes every word that the product's kernel and `combine` write (4,194,304
  words of a piece, each of the two), the pinned read has the hash it had, and the gates print what they printed.
- **The reads.** The 16,384 tokens at 1,914.26 and 1,907.77 tok/s for 1,876.09 and 1,873.83; the long read at 1,898.55 and
  1,891.75 for 1,875.91 and 1,870.02; the app's configuration at 1,882.22, 1,875.88 and 1,858.55 for 1,844.13, 1,810.46
  and 1,810.72. Pieces of 150 and 300, the code prompt and writing as they were.
- **`KEYHOLE_UP_FUSED=0`**: the product's kernel and `combine`, as before.

#### The two kernels

`kbench uplong` on `blk.20.hc_attn_up` (Q6_K, 8,192 x 256), a piece of 2,048 positions, the median of 5 rounds in
alternation; a read's 80 such products a position are the last column.

| | ms a piece | us a position of a read |
|---|---|---|
| off the units: the product (`q6k@256=1x2x16g128`), then `combine` | 0.803 | 31.36 |
| the product alone | 0.500 | 19.54 |
| `combine` alone | 0.308 | 12.03 |
| the two in one, `1x2x16g128` | 0.480 | 18.75 |
| on the units: the product (64 rows by 32 positions), then `combine` | 0.955 | 37.29 |
| the product alone | 0.617 | 24.09 |
| the two in one | 0.636 | 24.85 |

The shader's kernel is the read's product kernel of a thread a row (`kquant_reads::product`), with a thread's rows a
stream apart, so that a thread holds rows of one element. In `1x2x16g128` a thread takes two of an element's four rows
and 16 positions, as the product's does; the element's second thread puts its two gates of each position into workgroup
memory, and the first adds the four streams. The units' kernel is the placed kernel (`mma::placed::product`) with each
tile of 16 rows made of four elements' rows of the four streams: a thread of a subgroup holds the sums of rows 4 j + g
of a tile, which are then the four streams of its element, and it adds them where the product's kernel wrote them out.
A row's sums do not depend on the rows beside it in a tile, so they are the product's. The low-rank step keeps its own
kernel: its input would have to be made again by every thread.

The other shapes of the shader's kernel, ms a piece of 2,048 positions and the registers a thread takes: `1x2x16g256`
0.482 (183), `1x2x16` 0.533 (184), `1x2x16g128/exp` 0.507 (184), `1x2x16g128/ahead` 0.529 (203), `1x1x16g256` 0.508 (102),
`1x1x16g128` 0.535 (102), `1x1x32g128` 0.568 (162), `1x1x32g256` 0.586 (162), `1x4x8g128` 0.824 (230), `1x2x8g128` 0.854
(119), `1x4x8` 0.881 (230), `1x4x16g128` 0.881 (256), `1x2x8` 0.902 (119), `1x4x4` 1.253 (143), `1x4x4g128` 1.338 (144).
With all four rows of an element to a thread no workgroup memory is needed, but each weight then serves 8 positions
where it served 16, and the kernel takes longer than the two it stands in for.

Shorter pieces, ms (the median of 7 rounds):

| positions | off the units: the two | in one | on the units: the two | in one |
|---|---|---|---|---|
| 46 | 0.027 | 0.031 | 0.030 | 0.029 |
| 150 | 0.058 | 0.049 | 0.066 | 0.057 |
| 300 | 0.097 | 0.087 | 0.119 | 0.103 |

So the shader's kernel takes pieces of 128 positions or more (`qwen4/quants.rs` `MIXED_FROM`), and shorter ones keep
the two kernels.

A load takes the shader's kernel where its read shape for the product's rows is of a thread a row (AMD's cards' set;
NVIDIA's has four threads a row there, and keeps the two kernels), and the units' where the placed kernels take the
product. At the load each is run for 16 positions on the model's own matrix beside the product's kernel and `combine`
(`qwen4/open.rs` `fused_same`): a kernel that writes another word on a card or with a driver is left out, with a line
that says so.

#### The bits

- `kbench uplong`: every word of the piece's output, 4,194,304, the two kernels', for each of the two kernels in one.
  The units' and the batch's products differ in 1,735,405 of those words, which is why `KEYHOLE_MMA_UP=0` is a switch.
- The sum of the four streams is written as four fused multiply-adds from zero, which is what the driver makes of
  `combine`'s `sum += gate * n`. Written as `combine` has it, the shader's kernel gave other words at the first
  position of every workgroup's positions, and only there, where a thread computes two or four of the gates itself:
  51,573 words in `1x2x16g128`, 271,644 in `1x4x8g128`, 543,998 in `1x4x4`, each a last bit; none where a thread
  computes one gate.
- The pinned read (the section before): `528bd5ccac503d7e` with this build, with `KEYHOLE_UP_FUSED=0`, and with main's
  engine; `8a6ed4b3c681ccc6` with `KEYHOLE_MMA_UP=0`, as before. The same read in pieces of 300 (`--batch 300`, where
  every piece takes the shader's kernel): `b7e12352d579a7dc` with this build, twice, and with `KEYHOLE_UP_FUSED=0`.
- The words of the 864 placed kernels a product can take (Qwen4-35B-A3B's nine products, six packings, four shapes,
  one and two stages of workgroup memory) are those of the code before: one hash of them all, pinned by a test
  (`mma::tests::placed_words_as_before`). A tune's entries are hashed from those words.
- The gates of CONTRIBUTING.md: UD-IQ4_XS `ccedd55e2892fec9` a token at a time and with `--batch 46`, UD-Q5_K_M
  `bca5f6ec7b18dfa3` with `--batch 46`. `cargo test`: 314 and 13 passed, 0 failed, 1 ignored; the new tests hold the
  shader's kernel to the two kernels' words in Q4_K, Q5_K, Q6_K and IQ4_XS, in eight shapes, for a run that ends inside
  a workgroup's positions and streams that end inside its elements.

#### The reads

Kernel by kernel (`KEYHOLE_TIMES=3`), us a position of the layers up to their picks:

| | this build | `KEYHOLE_UP_FUSED=0` |
|---|---|---|
| the 16,384 tokens, all | 357.17 | 368.25 |
| its Q6_K products | 26.99 | 26.27 |
| its `combine` | none | 13.13 |
| the long read, all | 374.07 | 386.69 |
| its Q6_K products | 27.12 | 26.55 |
| its `combine` | none | 13.10 |

The reads, tok/s, in the order they ran:

| read | this build | `KEYHOLE_UP_FUSED=0` |
|---|---|---|
| 16,384 tokens (one job) | 1,914.26, 1,907.77 | 1,876.09, 1,873.83 |
| the long read (four jobs, a pair each) | 1,888.11, 1,876.81, 1,898.55, 1,891.75 | 1,871.44, 1,866.70, 1,875.91, 1,870.02 |
| the app's configuration (two jobs) | 1,882.22, 1,875.88, 1,858.55 | 1,844.13, 1,810.46, 1,810.72 |
| pieces of 300 | 1,077.48, 1,080.22 | 1,071.20, 1,080.02 |
| pieces of 150 | 939.35, 948.99, 948.07, 944.40 | 943.62, 946.25, 942.23, 939.27 |
| the code prompt | 949.69, 962.20 | 942.43, 1,016.41 |
| 3,000 tokens written after it | 268.28, 267.14 | 271.17, 267.17 |

The long read's last two pairs and the pieces of 150 are of the build as it is; the others of a build whose shader's
kernel took every piece past the short runs, which is the same for pieces of 128 positions and more. The long read
gains less than its kernels' 12.6 us a position would give (0.535 ms a token: 2.3%): 1.0% over the four pairs. With the
queue's parts timed (`KEYHOLE_TIMES=2 KEYHOLE_TIMELINE=20`) it has the whole of it: 1,899.47 tok/s for 1,852.06, the
layers up to their picks 0.3525 ms a token for 0.3656 and every other part of the queue the same to 0.2 us. What holds
the rest without the clocks was not found. It is not the price the balance of a piece's experts gives the GPU's layers
(`scratch_choice`), which is now 1.1 us a position above what they take: with `KEYHOLE_BALANCE_UP=0.0077` the long read
went at 1,906.69 and 1,898.80 tok/s for 1,909.00 and 1,895.95.

With `KEYHOLE_MMA_UP=0` (the bits then others, as the section before has it) the shader's kernel takes the long pieces
too: the 16,384 tokens at 1,928.30 tok/s for 1,906.81 with the units (a job's first two runs; its later three were
slower whatever they ran, 1,828.88, 1,780.02 and 1,780.91), the long read at 1,912.09 for 1,887.96.

#### Not done, not checked

- NVIDIA's cards and Linux: no such kernel runs there yet. NVIDIA's read shape for these rows has four threads a row,
  and its matrix units take other kernels than the placed ones.
- The files whose mixers' up products are Q8_0 (UD-Q5_K_M, the 8-bit file): their long pieces keep the product's
  kernel on the units and `combine`. The placed kernel has Q8_0 too; a mixer's kernel of it was not built.
- The load's check on another card or driver: here both kernels pass it, so the line it prints where one fails has
  not been seen.
- A load with two sets of shapes (`engine tune`'s verdict) with these kernels.
- Reads past 100,000 positions, and the other files, with this build.
- The attention by tiles of positions that share their blocks' reads ("Where the attention's time goes", 2026-12-19) was
  priced again from that section's numbers and not built. With every position on the same 512 blocks the kernel took
  5.93 to 6.11 ms a layer of the piece for 7.15 to 7.33: 1.2 ms where no block is read twice. A tile of 8 neighbours
  reads 181 distinct blocks a position for 512, a tile of 4 251, so such a kernel leaves out a half to two thirds of the
  reads and could gain 0.6 to 0.8 ms of the 7.2 at most, before what the tile's own work costs; each position's
  queries are read as often as now, and those reads alone hold the scores at 3.75 to 3.97 ms of their 4.33 to 4.41.
  That is 3.5 to 4.7 us a token of 527 over the ten attention layers, for the largest rewrite left.

### Short pieces in the experts' form, and long pieces in f32 (2026-12-22)

Every file's fixed products and experts by expert had grown kernels of different speeds: a pair of UD-IQ4_XS's experts
ran at 10.6 T multiply-adds a second in kquant_many's form (2026-12-19), its largest fixed product at 5 T in a short piece
and at 6.5 to 7.2 T on the matrix units in a long one. This section gives most of a piece's products that form, takes the
K-quant experts of every file into it on AMD's cards, and lets a short piece's delta rule go as a short run's does.

The variables are those of "The four sections of 2026-12-19 together" (`KEYHOLE_TUNED=0`). "Before" is release 0.1.23's
engine (its kernels are 0.1.22's), "after" this section's build, one run each, alternating in one rig job. Both with
`KEYHOLE_TIMES=1`, as the app starts the engine; its line "waited for the n-gram layer's rows" is the drive's part of a
read, which moves from run to run (0.28 to 0.60 s of a long read here), so each speed is also given without it.

```
env $ENV KEYHOLE_TIMES=1 $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-long-16k.bin --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8              # 16,384 tokens; $MU5, $MU4 the same
env $ENV KEYHOLE_TIMES=1 $E run $MUX $C4/warm-wiki-1200.bin $C4/wiki-1200.bin --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --batch 150     # 1,200 tokens in pieces of 150
head -c 163840 $C/lead/p100k.bin > p40k.bin
env $ENV KEYHOLE_TIMES=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 $E run $MUX $C4/warm-wiki-1200.bin p40k.bin --tokens 2 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8   # 40,960 tokens, the app's configuration
```

**In short:**

| read | file | before, tok/s | after | before, without the drive's wait | after | |
|---|---|---|---|---|---|---|
| 1,200 tokens in pieces of 150 | UD-IQ4_XS | 915.65, 911.75 | 1,132.53, 1,093.34 | 921.2, 924.3 | 1,144.3, 1,149.0 | +24% |
| | UD-Q5_K_M | 803.85, 830.64 | 1,028.10, 1,029.32 | 812.3, 841.7 | 1,039.3, 1,045.6 | +26% |
| | UD-Q4_K_M | 856.14, 850.70 | 1,039.38, 1,043.62 | 866.5, 861.0 | 1,055.5, 1,057.9 | +22% |
| | GSQ-RCO Q3_K | 880.31, 902.54 | 1,076.35, 1,073.33 | 919.1, 915.3 | 1,095.3, 1,092.6 | +19% |
| 16,384 tokens | UD-IQ4_XS | 1,757.42, 1,708.10 | 1,934.00, 1,882.68 | 1,859.6, 1,830.9 | 2,067.5, 2,006.9 | +10% |
| | UD-Q5_K_M | 1,438.88, 1,457.78 | 1,756.08, 1,722.20 | 1,503.8, 1,531.5 | 1,848.9, 1,812.4 | +21% |
| | UD-Q4_K_M | 1,527.94, 1,610.36 | 1,990.60, 1,890.31 | 1,604.1, 1,654.9 | 2,085.1, 1,995.2 | +25% |
| | GSQ-RCO Q3_K | 1,876.69, 1,878.77 | 2,070.75, 2,069.81 | 1,934.0, 1,936.0 | 2,140.8, 2,139.1 | +11% |
| 40,960 tokens, the app's configuration | UD-IQ4_XS | 1,902.44, 1,892.00 | 2,092.44, 2,031.39 | 1,950.6, 1,938.2 | 2,125.7, 2,093.8 | +9% |
| 100,000 tokens at 131,072 | UD-IQ4_XS | 1,913.71, 1,906.14 | 2,062.88, 2,061.28 | 1,926.4, 1,918.7 | 2,077.7, 2,075.9 | +8% |

A chat's reads, with the replies written between them (`lab/readcycle.py`'s cycle, 24 reads after a first one of 40,000
tokens, on UD-IQ4_XS at the app's configuration; "A session's reads after its replies" has the commands), the mean of two
runs each, ms a read, whole and without the drive's wait:

| tokens read | before | after | without the drive's wait | |
|---|---|---|---|---|
| 43 | 83.3 | 76.9 | 82.5, 76.5 | -7% |
| 96 | 151.2 | 108.6 | 148.6, 107.3 | -28% |
| 330 | 318.1 | 252.3 | 303.4, 239.7 | -21% |
| 700 | 521.0 | 498.1 | 495.2, 477.2 | -4% |
| 2,048 | 1,331.3 | 1,250.2 | 1,242.0, 1,176.4 | -5% |
| 3,000 | 1,778.0 | 1,602.9 | 1,604.6, 1,486.2 | -7% |

Its replies of 300 tokens as before: 37.63 and 37.74 s in all for 37.75 and 38.03. The code prompt's reply of 900 tokens (`--ctx
32768`, drawn): 232.79 and 232.97 tok/s for 231.33 and 232.25.

- **Four changes**, below: the delta rule of a piece of 9 to 511 positions by the short runs' relay, in a better form; the
  K-quants' fixed products of a piece of 16 to 511 in the experts' form; the K-quant experts by expert in kquant_many's
  kernels for every file on AMD's cards, with a copy of the work for columns of few pairs; and the products of a long
  piece in f32 where that is faster than the matrix units, on RDNA3's cards.
- **The bits**: the first three write every word that the kernels before them wrote, so steps and pieces of up to 511
  positions keep their bits (the gates' hashes). A long piece's last bits move: they were the units', and are a step's
  now for the K-quants' products and sums of their own for Q8_0's. All 1,840 picks of the 46-token gates and the most
  likely token at 46 of 46 positions are the lab's with every product in the long pieces' kernels, KL about 1e-9 as before.

#### The delta rule

A piece past a short run's 8 positions held a column's 128 rows of the state in one thread (`delta_chunks`), more than a
thread's registers: the driver put the rest aside. The relay of the short runs (128 threads a group, a group's rows of a
column in 32 registers, the sums handed from group to group) takes any run now, and has one relay a position where it had
two: a position's Sᵀq̂ and the next one's Sᵀk̂ both read the state the position leaves. Eight positions a chunk, their
norms side by side. `kbench deltat 11`, us a layer (the median of 11), every word the same in every form:

| positions | 1 | 2 | 4 | 5 | 8 | 16 | 75 | 150 | 511 |
|---|---|---|---|---|---|---|---|---|---|
| a piece's before (`chunks`) | 17.1 | 24.9 | 35.0 | 40.8 | 57.3 | 103.4 | 444.1 | 875.8 | 2,975.0 |
| a short run's before that (`runs`) | 12.2 | 18.7 | 27.8 | 32.3 | 46.2 | 83.3 | 359.6 | 709.2 | 2,414.2 |
| the relay, 4 groups | 8.5 | 11.6 | 13.6 | 14.9 | 17.7 | 28.2 | 107.0 | 204.2 | 680.0 |

With two relays a position, as steps and short runs had it, a run of 1, 2, 4, 5 and 8 took 8.8, 12.7, 16.2, 19.6 and 24.8
(another sitting). 2 and 8 groups are slower. On a K-quant file no kernel that runs puts registers aside any more (`kbench
isascan` over the kernels of a load), where `delta_chunks` had 44.8 MB of VRAM for it (`KEYHOLE_TIMES`, "VRAM made ahead"):
20 to 26 more experts stay in VRAM. Long pieces keep their chunks' kernels (`delta_chunk.rs`), which split the work over
the whole card. On other makers' cards a piece keeps `delta_chunks` until one is measured
(`KEYHOLE_RELAY_PIECES=1`: the relay on any card; `0`: on none).

#### A short piece's fixed products

`kquant_many::dense`: a thread a row for 16 positions, a row's 32 sums in eight subgroups (kquant_many's head), each
position's input read once for a subgroup; a tile of rows takes all of the piece's columns of 16 positions one after
another, so that its weights are read again while the cache holds them; the last column ends at the piece's last
position, and every column's inputs lie at constant steps from its first. As a read's shape, `q5k@2048=1x1x16g512/w8/from16`
(kquant_reads.rs), on AMD's cards for the K-quants' and IQ4_XS's rows of 512 to 4,096 weights. `kbench reads MODEL 5
KIND=SHAPE ...`, us a position of a layer's products of the kind, weighted over pieces of 64 to 1,024:

| products | file | before | after |
|---|---|---|---|
| Q5_K, 2,048 a row | UD-IQ4_XS | 4.8 | 2.8 |
| Q6_K, 2,048 | UD-Q5_K_M | 5.1 (`2x2x8`; 5.4 as built) | 3.1 |
| Q4_K, 2,048 | UD-IQ2_XXS | 4.6 | 2.6 |
| IQ4_XS, 2,048 | GSQ-RCO-IQ2_S | 9.2 | 2.8 (`1x1x16g256/w4`) |
| Q4_K, 256 | UD-IQ2_XXS | 1.6 | 0.3 (`1x2x16g128`, Q6_K's shape there) |
| Q5_K, 512 | UD-Q2_K_XL | 0.4 | 0.1 |
| Q5_K, IQ4_XS and Q4_K, 4,096 | GSQ-RCO-IQ2_S | 1.8, 2.9, 1.7 | 1.3, 1.2, 1.1 |

#### The experts by expert

On AMD's cards kquant_many's kernels took UD-IQ4_XS's experts and those of the files under 4 bits; the other K-quant
files' short pieces were slower with them (docs/negative-results.md, 2026-12-19: "why the two disagree was not found"),
and their long pieces went on the matrix units. Two things held them back:

- **Columns of few pairs.** A column of 16 pairs that holds two computes 16. In a piece of 75 positions an expert is
  picked some two times. A second copy of the kernel's work, for columns of up to three pairs, serves pieces of up to
  1,023 positions (`/alt3`, `kquant_many::LONG`).
- **A register the driver ran out of.** Q4_K's and Q5_K's inputs lie apart by the unit's place in its block of eight,
  which in 8 parts is the part's number alone. The driver took each pair's address with it out of the loop over the
  sums, 16 scalar registers more, and then had to put aside what it had read (`kbench isa`: 319 `v_readlane` for 35 in 4
  parts). The part's number joined with the loop's counter, through a zero the compiler cannot know, stays in the loop.

`kbench xmany MODEL 3 SHAPE ...` with the picks of layer 20 of a routing trace (`KBENCH_TRACE`), us a pair of gate, up, the
activation and down, every output the read's kernel's:

| file (gate and up, down) | positions | before | after |
|---|---|---|---|
| UD-Q5_K_M (Q5_K, Q6_K) | 48 / 150 / 1,024 | 0.935 / 0.697 / 0.603 | 0.764 / 0.460 / 0.335 |
| UD-Q4_K_M's layers 8 to 31 (Q4_K, Q5_K) | 48 / 150 / 1,024 | 0.883 / 0.662 / 0.581 | 0.608 / 0.402 / 0.312 |
| UD-IQ4_XS (IQ4_XS, Q4_K) | 38 / 75 / 150 / 300 | 0.765 / 0.562 / 0.420 / 0.367 | 0.658 / 0.467 / 0.379 / 0.333 |

(Before, for the first two: the read's kernels; for UD-IQ4_XS the same kernel without the copy.) With them a piece goes by
expert from 32 positions, and one of a pair's two from 24, where it went from 64: the 1,200 tokens on UD-IQ4_XS in pieces
of 48 (halves of 24) 695.58 tok/s for 663.14, in pieces of 64 848.49 for 729.82.

A long piece's K-quant experts leave the units on RDNA3's cards, and its balance prices a GPU pair at kquant_many's 0.4 us
as UD-IQ4_XS's did (`PAIR_MS`): the 16,384 tokens, this alone, at 1,721.90 and 1,710.98 tok/s for 1,532.86 and 1,521.11 on
UD-Q5_K_M (both orders), 1,841.93 for 1,616.79 on UD-Q4_K_M, 1,799.08 for 1,552.68 on UD-Q6_K_XL (18 GB for experts).

#### A long piece's fixed products in f32

`mma/floats.rs`: on RDNA3's cards a product of a long piece (512 positions or more) takes `dense` or, in Q8_0, `dense_q8`
where that is faster than the units; a column of 16 positions then takes all the tiles of rows one after another (the
other way round for Q6_K). Q8_0 has the K-quants' order of sums there (32 of whole blocks, each weight its scale times its
code), not a step's. A mixer's up product has the mixer's output in its kernel (`mixer`), now also for the files whose up
products are Q8_0. `kbench mma forms MODEL 5`, T multiply-adds a second in pieces of 512, 1,024 and 2,048, the units in the
shapes the engine takes; the errors are the largest and mean distance from f64's sums over the sum of the terms' sizes:

| product | the units | in f32 | errors, the units | errors, in f32 |
|---|---|---|---|---|
| Q5_K, 12,288 x 2,048 (UD-IQ4_XS) | 6.9, 7.4, 7.6 | 9.6, 10.0, 9.7 | 1.01e-7, 1.52e-8 | 4.55e-8, 1.10e-8 |
| Q6_K, 12,288 x 2,048 (UD-Q5_K_M) | 6.5, 6.7, 6.5 | 8.2, 8.6, 8.7 | 7.52e-8, 1.20e-8 | 5.15e-8, 1.01e-8 |
| Q4_K, 12,288 x 2,048 (GSQ-RCO IQ2_S) | 6.7, 7.3, 7.6 | 10.3, 10.7, 10.6 | 1.02e-7, 1.62e-8 | 4.84e-8, 1.15e-8 |
| IQ4_XS, 12,288 x 2,048 (GSQ-RCO IQ2_S) | 7.1, 7.7, 7.7 | 10.4, 10.8, 10.9 | 5.49e-8, 9.09e-9 | 4.74e-8, 1.16e-8 |
| Q8_0, 8,192 x 2,048 | 7.7, 8.3, 8.1 | 9.7, 10.2, 10.3 | 7.09e-8, 8.58e-9 | 4.10e-8, 1.00e-8 |
| Q8_0, 2,048 x 512 | 7.5, 8.2, 8.5 | 9.5, 10.1, 9.9 | 7.18e-8, 9.86e-9 | 7.54e-8, 1.61e-8 |
| Q6_K, 8,192 x 256 (a mixer's up, UD-IQ4_XS) | 6.3, 6.4, 6.4 | 10.3, 10.6, 10.6 | 9.33e-8, 1.38e-8 | 1.32e-7, 2.29e-8 |
| Q8_0, 8,192 x 256 (a mixer's up, UD-Q5_K_M) | 7.5, 7.7, 7.7 | 11.8, 12.1, 12.0 | 7.78e-8, 1.05e-8 | 1.34e-7, 2.06e-8 |
| Q5_K, 2,048 x 4,096 (GSQ-RCO IQ2_S) | 6.4, 7.1, 7.3 | 8.3, 8.7, 8.7 | 1.17e-7, 1.60e-8 | 4.39e-8, 1.13e-8 |
| Q6_K, 2,048 x 4,096 (GSQ-RCO IQ2_S) | 6.0, 6.6, 6.7 | 6.6, 7.2, 8.2 | 7.32e-8, 1.17e-8 | 4.56e-8, 9.72e-9 |
| Q8_0, 2,048 x 4,096 | 6.3, 8.2, 8.2 | 6.9, 7.1, 7.5: the units keep it | 6.67e-8, 9.82e-9 | 6.18e-8, 1.14e-8 |
| Q8_0, 260 x 8,192 (a mixer's down) | 4.4, 5.5, 6.3 | 2.9, 3.3, 4.4: the units keep it | 4.23e-8, 8.78e-9 | 4.81e-8, 1.11e-8 |

All of UD-IQ4_XS's products of a layer: 4.8 us a position in pieces of 2,048 for the units' 5.8, each product in its faster way.
Kernel by kernel in the engine (`KEYHOLE_TIMES=3`, the 16,384 tokens, us a position of the layers up to their picks and the
shared expert): 316.85 in all, the Q5_K products 76.9, the two Q8_0 products left on the units 46.7 and 40.9, the attention
39.3, the attention layers' projection 19.3, the mixers' up products with their outputs 17.7, the delta rule 22.3. In the
middle of a long read a pair's layer takes 46.9 ms for 50.9, and the GPU's kernels fill 43.8 of them.

RDNA4's units make 2.6 times an RX 7900 GRE's int8 products ([cards.md](cards.md#a-second-pc-rx-9070-xt-rdna4-and-ryzen-9-5900x-no-avx-512)) and an integrated GPU reads the
weights from the machine's RAM, so the choice goes by PCI device number: the RX 7600s, 7700 XT, 7800 XT and 7900s.
`KEYHOLE_MMA_FLOATS=0` puts every product and the experts back on the units, `=1` takes the f32 kernels on any AMD card
whose units the load knows ([below](#asked-for-on-a-card-the-placed-kernels-do-not-fit-2026-12-23), RDNA4's too).

#### The bits

The gates of CONTRIBUTING.md and results/files.md on this section's build, a token at a time and with `--batch 46`: every
one of the nineteen files of Qwen4-35B-A3B prints its hash of record (UD-IQ4_XS `ccedd55e2892fec9`, UD-Q5_K_M
`bca5f6ec7b18dfa3`, UD-Q4_K_M `60a33d67c58763ac`, the 8-bit file `e93550f604997915`, the IQ4_NL-experts file
`2aeeb9fab5c7f800`, the three XL files and the eleven under 4 bits as in files.md), and Flash-Next `16771c64595339a2`.
`kbench rewrites delta`: the same bits, with `delta_relay_once` and `delta_replay`. `cargo test`: 326 and 13
passed, 0 failed, 1 ignored.

Every product and expert by expert of the 46 tokens in a long piece's kernels (`KEYHOLE_MMA_FROM=16 ... --batch 46 --long 1`):
all 1,840 picks the lab's, the same most likely token at 46 of 46, KL as at the default (-2.2e-9 to 1.3e-9):

| file | on the units (`KEYHOLE_MMA_FLOATS=0`) | in f32 |
|---|---|---|
| IQ4_NL experts | `1d9f9214cf99d95d` | `d4c1b3aaeb358355` |
| UD-IQ4_XS | `4bfc8bdcc1a1ae7e` | `8f8134b1e8640777` |
| UD-Q4_K_M | `70767f1bb25a9f1b` | `313cab5529024f77` |
| UD-Q5_K_M | `354251452ab99502` | `4571eb81cb520eb3` |
| the 8-bit file | `49b733641abe33a2` | `3b5addfe27f26683` |
| UD-IQ2_XXS | | `13947f0f16e99b7f` |
| UD-Q2_K_XL | | `55e4e1a4a0df39a7` |
| GSQ-RCO Q3_K | | `e19d2bbbced0b4a9` |
| GSQ-RCO IQ2_S | | `cf30b6e5f47383ef` |

The f32 kernels are held against the kernels they stand for on the GPU by a test (`mma/floats.rs`): a K-quant's rows
against a step's product, a mixer's kernel in one against its product and `combine`, word for word.

#### Asked for on a card the placed kernels do not fit (2026-12-23)

Until then `KEYHOLE_MMA_FLOATS=1` did nothing on an RX 9070 XT, and so neither did `KEYHOLE_TURN=1`: the load took the f32
kernels only where the placed kernels take the units, and the threads of RDNA4's units hold other components than those
are written for ([cards.md](cards.md#the-cards-matrix-units), "The card's matrix units"; on Linux the load's line in
[issue #25](https://github.com/iTroy0/Keyhole/issues/25)). Where the variable asks for them, the load takes them there too
now. This PC's card stood in for one with `KEYHOLE_MMA_PLACED=0`, which leaves a run's products to the engine's own kernels on
the units, as an RX 9070 XT has them: the 46 tokens of UD-IQ4_XS in a long piece's kernels, by the command above, all
1,840 picks the lab's in each.

| | the hash |
|---|---|
| `KEYHOLE_MMA_PLACED=0` alone | `4bfc8bdcc1a1ae7e`, every product on the units |
| with `KEYHOLE_MMA_FLOATS=1 KEYHOLE_TURN=1`, the build before | `4bfc8bdcc1a1ae7e`: nothing changed |
| with both, this build | `8f8134b1e8640777`, an RX 7900 GRE's own |
| with both and `KEYHOLE_UNROLL=1`, as RDNA4's driver has the kernels compiled | `8f8134b1e8640777` |

Without the variable every card reads as before (the gates of UD-IQ4_XS and UD-Q5_K_M a token at a time and with `--batch 46`,
of the 8-bit and the IQ4_NL-experts files with `--batch 46`; `cargo test`: 346 and 14 passed, 0 failed, 1 ignored). An RX
9070 XT ran it on Windows with release 0.1.25 the same day, two runs each way in the order without, with, with, without
([issue #30](https://github.com/iTroy0/Keyhole/issues/30#issuecomment-8006807144), [the second pair](https://github.com/iTroy0/Keyhole/issues/30#issuecomment-8009440901)):

| tok/s | without | with both variables | the means |
|---|---|---|---|
| 16,384 tokens | 2,443.7, 2,536.8 | 2,530.5, 2,654.9 | +4.1% |
| pieces of 300 | 1,378.6, 1,609.9 | 1,412.9, 1,645.4 | +2.3% |
| the code prompt | 1,263.7, 1,678.1 | 1,287.0, 1,726.2 | +2.4% |
| writing | 318.6, 322.4 | 317.0, 324.6 | +0.1% |
| experts in VRAM | 5,547, 5,948 | 5,469, 5,887 | |

It was faster in every read of both pairs, with fewer experts in VRAM, and so both are the default on
RDNA4's cards since (`floats::wanted`; PCI devices 0x7550, 0x7551 and 0x7590). Not checked: the gates on that card,
an RX 9070 XT on Linux, and RDNA4's other cards (RX 9070, 9070 GRE, 9060 XT and 9060, Radeon AI PRO R9700 and R9600D).

#### Not done, not checked

- Any card but the RX 7900 GRE: the RX 7600s, 7700 XT and 7800 XT take the f32 kernels and AMD's other cards the short
  pieces' kernels unmeasured, as they took AMD's set before. A tune names none of the f32 forms; its search leaves those
  products out.
- NVIDIA's cards: nothing here runs there but the delta rule's relay in its new form for a step and a short run.
- The IQ4_NL-experts and 8-bit files' experts stay on the units (their K-quants' form would need a decode of IQ4_NL).
- Reads past 100,000 positions, Linux, and the app's own window with this build.

### A prompt's n-gram rows: held, asked for first, and before the experts that leave (2026-12-22)

Each token of a prompt asks the drive for 16 rows of the model's n-gram table, each on a page of its own. The line
"waited for the n-gram layer's rows" says how long a read stood still for them. UD-IQ4_XS at the app's settings
(`--ctx 262144 --ram-gb 14`) but for one: `run` reads in pieces of up to 2,048 positions, with 5,512 experts in VRAM,
and `serve`, and so the app, in pieces of up to 1,024, with 5,957. The reads are a cycle of `lab/readcycle.py` ("A
session's reads after its replies"): 8,000 tokens as one prompt, then three rounds of 2,048, 3,000, 700, 330, 96 and
43 tokens, each after a reply of 60 tokens written as the text has it.

```
python -I lab/readcycle.py make TOKENS OUT 8000 60 2048,3000,700,330,96,43 3
env $ENV KEYHOLE_TIMES=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 KEYHOLE_READS=@OUT/cycle-kinds.bin KEYHOLE_READS_WRITE=1 \
  $E run $MUX $C4/warm-wiki-1200.bin OUT/cycle.bin --tokens 2 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8
```

**What held a read up.** Not single slow reads: each took 0.2 to 0.35 ms with 64 under way at once, 250,000 to 276,000
a second, the drive's own rate. But a read's new keys take the VRAM of 20 to 40 experts, and those 34 to 68 MB came
back into RAM from the drive at the same moment, in some 200 reads of 2 to 6 ms each, though nobody waits for them:
from 700 tokens on that cost 15 to 25 ms.

**What was built**, each with a switch:

1. The rows read lately are held in RAM, 64 MB beside the experts' own (`KEYHOLE_ROWS_CACHE=MB`; `0`: none; `check`:
   held rows are read all the same and compared).
2. A read asks for its first run's rows as it begins, and the first of two pieces taken together does not wait for the
   second's (`KEYHOLE_ROWS_EARLY=0`: as before).
3. The experts that leave VRAM for the keys are read back once the drive has given the rows (`KEYHOLE_ROWS_FIRST=0`:
   as before). What RAM counts as held changes where it did.
4. No more reader threads are woken than there are reads.

Before and after, ms a read, the mean of three texts (in brackets each text's own), a rig job a text, the new engine
first in two of them. "Before" is the engine with the kernels of the section above:

| tokens read | before | after | | waiting for the rows, before | after |
|---|---|---|---|---|---|
| 3,000 | 1,603.5 (1,553.9, 1,699.7, 1,556.9) | 1,483.1 (1,460.8, 1,549.0, 1,439.4) | -7.5% | 191.6 | 90.5 |
| 2,048 | 1,185.3 (1,166.3, 1,257.7, 1,132.0) | 1,137.3 (1,120.0, 1,221.5, 1,070.4) | -4.1% | 131.6 | 84.0 |
| 700 | 477.8 (462.4, 510.9, 460.2) | 450.7 (435.8, 506.8, 409.6) | -5.7% | 61.4 | 33.1 |
| 330 | 271.0 (268.8, 286.2, 257.9) | 252.2 (260.0, 255.6, 241.1) | -6.9% | 29.4 | 11.6 |
| 96 | 111.3 | 110.2 | within the spread | 4.8 | 2.4 |
| 43 | 76.8 | 77.9 | within the spread | 2.1 | 2.6 |

- Of the rows a read of 2,048 tokens asks for, 54 to 66% come from the drive, for 73 to 82% before (an n-gram twice in
  a read was read once already).
- The third change alone took the wait of a read of 700 tokens from 26.3 to 8.5 ms, of 3,000 from 71.8 to 56.2 (one
  job).
- 16,384 tokens as a process's first read: 8,129.7 and 8,150.9 ms for 8,178.8 and 8,181.3 (+0.5%), since only its
  first pair waits.
- With every change of that day: 16,384 tokens at 2,103, 2,107 tok/s for 2,036, 2,038, 2,048 at 1,388, 1,303 for
  1,345, 1,204, 300 at 437, 450 for 455, 436 (two runs each, each a process's first read, by `run`).

Reads of 700 tokens and fewer are cut the same in the app, so those rows hold there as they are. The longer ones are
`run`'s: 2,048 tokens are one piece alone here and a pair of 1,024 in the app, 3,000 a pair of 2,048 and 952 here and
a pair of 1,024 with a piece of 952 alone there. No read past 700 tokens was compared before and after in pieces of
1,024. Served long reads waited 1.8% of their time for the rows (below), so they can gain 1% or so.

**What it is worth.** The wait was 1.5% of all the reading in 877 requests of the app's logs, and reading 13% of the
time they read and wrote. What a person sees of it is a tool's result read some hundredths of a second sooner.

**The bits.** The same rows, so the same values: UD-IQ4_XS `ccedd55e2892fec9` a token at a time and in batches of 4, 8
and 46; UD-Q5_K_M `bca5f6ec7b18dfa3`, the IQ4_NL-experts file `2aeeb9fab5c7f800`, the 8-bit file `e93550f604997915`
and GSQ-RCO Q3_K `4adf4dfd6a50d748` a token at a time and in a batch of 46. 8,830 tokens read and 16 written
(`--save`, a context of 32,768, 9 GB of VRAM) hash to `86f2815c4c62c98e` on both engines, and a cycle with
`KEYHOLE_ROWS_CACHE=check KEYHOLE_ROWS_EXTEND=check` found no difference. `cargo test`: 329 and 13 passed, none
failed.

**Not checked:** Linux and its readers; Flash-Next; NVIDIA's cards; contexts past 28,000 positions; how full the 64 MB
get in a long session (they hold some 116,000 n-grams, two a token); reads past 700 tokens before and after in pieces
of 1,024; a session in the app.

#### A served long read beside `run`

The app's log of one long conversation, on the engine before this section's change: its ten reads of more than 2,048
tokens took 49.9 s for 88,263 tokens, 1,769 tok/s, where `run` reads such lengths at 2,040 to 2,060. Against `run` on
the first 20,000 tokens of a prompt of 100,000 at the app's settings:

| part | |
|---|---|
| the server's work, the checkpoints and the head between the pieces | 0.19 s of the 49.9, 0.4% |
| waiting for the n-gram rows | 0.92 s, 1.8% |
| pieces of 1,024 for 2,048 | some 4% |
| a pair of 1,024 through a layer | 27.0 ms for 24.0, some 12% |

(The parts were taken each by itself, and do not add up to the digit.)

**The last part is the CPU's.** In a layer of a piece it computed 771 pairs of an expert and a position over 72.8 of
RAM's experts, where `run` had 176 over 46.9, and the GPU waited 2.00 ms until the next layer for 0.25; the GPU's own
way to the picks was as long, 7.83 and 7.59 ms. Its part grows with the depth, 588 pairs a layer from position 3,894,
733 from 11,422, 846 from 58,388 and 914 from 89,711, while 980 experts left VRAM for the context's keys. But at
11,422 it was far above the 165 to 284 of `run`'s text between 8,300 and 25,000, so the depth is a part of it and not
all.

**It is not the replies between the reads.** `run --batch 1024`: 8,000 tokens read, then twice a reply of 300 tokens
written as the text has it and 8,192 tokens read, in two jobs in the orders a, c, b and a, b, c, b, a (the second job
wrote a last reply too, and read once in c):

| | the reads, tok/s: first job | second job | the reply after each, tok/s |
|---|---|---|---|
| a. as the engine is | 2,097, 2,085 | 2,071, 2,068, 2,059, 2,062 | 153.5, 148.3, 155.4, 146.2 |
| b. with `KEYHOLE_WRITTEN=0`, a piece's trades by its own picks alone | 2,027, 2,082 | 1,936, 2,049, 2,046, 2,008 | 146.2, 147.9, 149.4, 147.6 |
| c. the replies read and not written | 2,066, 2,068 | 2,102 | 151.2 |

A written reply before a read cost it nothing that shows (c 1.2% slower than a in one job, 1.8% faster in the other).
`KEYHOLE_WRITTEN=0` lost in both jobs: its reads 1.7 and 2.7% slower, its replies 2.0%, for 16 to 18 MB moved a layer
where a moved 0.1 to 0.9.

**Why the server's pieces stay at 1,024.** 20,000 tokens read and 500 drawn after them, one job, in the order 2,048,
1,024, 1,024, 2,048, and the last row:

| pieces of up to | experts in VRAM | the read, tok/s | the reply, tok/s |
|---|---|---|---|
| 2,048 | 5,511 | 2,038, 2,034 | 165.3, 171.9 |
| 1,024 | 5,957 | 1,950, 1,954 | 164.5, 160.7 |
| 1,024 with `KEYHOLE_LEND=2048` | 5,936 | 1,762 | 155.1 |

Longer pieces read a long prompt 4% faster, but their rows keep 446 experts out of VRAM; a read of 2,048 tokens goes
as one piece alone, 1,078.9 ms without the drive's wait for 949.0 as a pair of 1,024 (one job); and the server looks
for a client that has gone after each pair, every 1.9 s for 1.0. These replies do not show what the experts cost, two
runs each and 4 to 5% apart, and a whole conversation in pieces of 2,048 was not measured.

**Still open:** why the CPU computed so many more experts a layer in that conversation. The two texts are not the
same, and the conversation's tokens were not kept, so this says where the time goes and not why. `run` on a prompt
read past 80,000 positions would tell: 28 to 30 ms a layer for a pair there would put it on the experts that leave
VRAM for the keys. Replies longer than 300 tokens and reads past 25,000 positions were not tried in the three cases.

### The mixers' down products: each subgroup by itself, and a mixer's first two kernels in turns (2026-12-23)

The slowest of a long piece's products was the mixers' down product (Q8_0, 260 rows of 8,192 inputs, two a layer): 4.4 to
6.3 T multiply-adds a second on the matrix units, where most of the others make about 10 T in f32. The placed kernels cut
its rows into five tiles, and each reads a position's 8,192 inputs and makes their limbs again. AMD's Loom project had read
2,048 tokens of the same model family 4.2% faster with a kernel that reads that input once for all the rows
([prior-art.md](../docs/prior-art.md#a-mixers-down-product-that-reads-its-input-once-loom-2026-12-23)). This section takes that
idea into kernels of our own, with the units' arithmetic of 2026-12-09, so that no bit moves.

The variables are those of "The four sections of 2026-12-19 together" (`KEYHOLE_TUNED=0`), the file UD-IQ4_XS, the card an RX
7900 GRE. "Before" is the engine of commit ee526fc0.

```
$K mma held $MUX 21            # the product alone: the placed kernel against mma/held.rs's in seven forms, every output held against the placed kernel's
$K mma held 324x10240 11       # the same of Flash-Next's size, with made-up weights
$K mma mixer $MUX 21 4x2       # a mixer's kernels one after another, a piece of 2,048 (KBENCH_COUNT) at once and in turns
$K search $MUX 7 placed        # the race of `engine tune` for the products the units keep
env $ENV KEYHOLE_TIMES=3 $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-long-16k.bin --tokens 2 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8   # kernel by kernel; =1 for the speeds
env $ENV KEYHOLE_TIMES=1 $E run $MUX $C4/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q --draft 8     # the long read
```

**In short:**
- **The kernel** (`engine/src/mma/held.rs`): 0.216, 0.326 and 0.627 ms in pieces of 512, 1,024 and 2,048 for the placed kernel's
  0.250, 0.406 and 0.702 (-14%, -20%, -11%), every output the same.
- **In the engine the product was slower than in kbench**, 40.1 us a position of the read for 27: a piece of 2,048 writes 67
  MB of normed streams and reads them again, and the card's last cache holds 64 MB. The write-back with the norm and the
  down product now take such a piece in two turns of 1,024 positions, so that what the first writes is still in the cache
  when the second reads it.
- **Together**: the down products 30.4 us a position for 40.1, a piece's layers up to their picks 290.3 and 291.0 for 298.8
  and 300.3. The 16,384 tokens at 2,080 tok/s for 2,029 (the mean of nine runs each; 1.8% by the GPU's clock), the 100,000
  tokens at 2,160.83 and 2,133.54 for 2,130.58 and 2,124.00.
- **The bits** are as they were, a real read's saved numbers byte for byte.
- **Switches**: `KEYHOLE_MMA_HELD=0` keeps the placed kernel (`=1`, or a form such as `4x2`: the new ones on any AMD card with
  matrix units), `KEYHOLE_MIXER_TURNS=0` keeps a piece's positions together.

#### The kernel

A form TILESxSUBGROUPS gives the most tiles of 16 rows a subgroup takes and the subgroups of a workgroup, each with 16
positions of its own. ms a piece, the median of 21 rounds (T multiply-adds a second):

| | 150 positions | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| the placed kernel, 64 x 16 | 0.185 (1.72) | 0.250 (4.37) | 0.406 (5.37) | 0.702 (6.21) |
| **4x2**, the engine's | 0.209 (1.53) | **0.216** (5.04) | **0.326** (6.69) | **0.627** (6.96) |
| 2x2 | 0.133 (2.41) | 0.203 (5.36) | 0.369 (5.92) | 0.694 (6.29) |
| 3x2 | 0.172 (1.86) | 0.273 (3.99) | 0.391 (5.58) | 0.646 (6.75) |
| 4x1 | 0.210 (1.52) | 0.314 (3.47) | 0.466 (4.68) | 0.688 (6.34) |
| 4x4 | 0.336 (0.95) | 0.344 (3.17) | 0.357 (6.10) | 0.636 (6.85) |
| 5x2 | 0.245 (1.30) | 0.250 (4.36) | 0.419 (5.20) | 0.799 (5.46) |
| 6x2 | 0.283 (1.13) | 0.288 (3.79) | 0.480 (4.54) | 0.719 (6.07) |

What it took, in the order it was found:

- **Nothing staged.** On these units a thread of a subgroup of 64 holds a whole row of an int8 matrix of 16 x 16, 16 bytes,
  the same in four threads (`held::probe`, new). A row's 16 codes of Q8_0 lie side by side in VRAM, so the units load them from
  there. The limbs go from the four threads that make a position's to the four that hold its column through workgroup
  memory of the subgroup's own. So no subgroup waits for another, and a block has no barrier of the workgroup.
- **The loads kept ahead.** The driver's compiler moves each block's loads down to where their values are used: they stand in
  basic blocks of their own, behind conditions that always hold and that the compiler cannot know to. It is worth little: with
  the final kernel a mixer in turns took 1.454 and 1.458 ms for 1.491 and 1.494 without those blocks, the product alone 0.605
  for 0.615 at 2,048 positions.
- **Two subgroups a workgroup.** With one, 160 of them, one for each of the card's SIMDs, took twice the time of 50: the
  device had put two on some. A workgroup's two go to the two SIMDs of a compute unit: 0.213 ms for 0.333 at 512 positions
  and 0.350 for 0.453 at 1,024 (one job). Four of them share the two SIMDs.
- **The rows in five shares**, 17 tiles as 4, 4, 3, 3 and 3: 160 workgroups for 1,024 positions and 320 for 2,048, two and
  four for each of 80 compute units. For Flash-Next's 324 rows that is `5x2`: 0.330, 0.518 and 0.958 ms for the placed
  kernel's 0.366, 0.565 and 1.110. Another card has other compute units: `engine tune` races five forms.
- **A tile of positions' five shares one after another**, not a share's positions: their input then comes from VRAM once.
  0.348 ms for 0.387 at 1,024 positions, 0.673 for 0.698 at 2,048 (one job). The largest share is another one's turn at each
  tile; without that a compute unit got shares of one size (0.719).
- **The sums as floats.** Each limb's int32 sum is begun at the bits of 1.5 2^23, which makes it that number plus the sum
  as an f32: 0.340 ms for 0.343. The placed kernels had no gain from it (`docs/negative-results.md`).

At 2,048 positions the kernel with the input's reads left out took 0.595 ms for 0.697, with the codes' 0.640, with the
outputs' sums 0.644, with all but the products 0.490; with the input read from the same 8 MB for every position, 0.611.

#### The turns

`kbench mma mixer`, the four kernels of a mixer after 128 MB of other reads, ms (each kernel's own time from runs with the
clock between them):

| positions | at once: all four | the norm, the down product | in turns of 1,024: all four | the norm, the down product |
|---|---|---|---|---|
| 1,792 | 1.319 | 0.263, 0.625 | 1.346 | 0.272, 0.635 |
| 1,856 | 1.362 | 0.274, 0.694 | 1.382 | 0.281, 0.670 |
| 1,920 | 1.451 | 0.288, 0.724 | 1.410 | 0.291, 0.648 |
| 1,984 | 1.589 | 0.302, 0.875 | 1.431 | 0.299, 0.649 |
| 2,048 | 1.770 | 0.319, 0.986 | **1.465** | 0.308, 0.659 |
| 2,048, the placed kernel | 1.754 | 0.317, 0.974 | 1.619 | 0.309, 0.807 |

So a piece whose normed streams take more than 60 MB goes in turns (`held::turns_past`: 1,831 positions here), and a shorter
one at once. In turns of 512 the four took 1.703 ms, of 256 2.535: too few workgroups for the card. The low-rank step and the up
product, whose kernel reads the streams again, gain nothing from turns, and take the whole piece in the engine. A
turn's write-back is the same kernel with the first position as a constant, and its down product the same with the first
position and the most of them, all on the piece's own buffers. The n-gram layer's first mixer, whose update stands between
the two kernels, keeps them whole.

#### The read

Kernel by kernel, us a position of the 16,384 tokens:

| | before | the kernel alone (`KEYHOLE_MIXER_TURNS=0`) | with the turns |
|---|---|---|---|
| the layers up to their picks and the shared expert | 298.78, 300.31 | 297.03 | 290.34, 291.01 |
| the mixers' down products | 40.19, 40.11 | 37.97 | 30.37, 30.40 |
| the write-backs with their norms | 14.19, 14.22 | 14.23 | 13.86, 13.89 |

Of the two Q8_0 products left on the units, the one of 45.3 us is `ssm_out` and `attn_output` (2,048 rows of 4,096), not
changed here. The kernels on the units now have their markers for a name in these lines.

The speeds, tok/s, a line for each rig job, its runs in alternation:

| read | before | after |
|---|---|---|
| 16,384 tokens | 1,985.74, 2,077.73, 2,079.72, 1,990.82 | 1,978.96, 2,115.54, 2,113.43, 2,042.65 |
| | 1,989.76, 2,068.15, 2,010.81 | 2,087.54, 2,099.75, 2,071.32 |
| | 2,040.81, 2,015.52 | 2,102.43, 2,110.25 |
| 100,000 tokens at 131,072 | 2,130.58 | 2,160.83 |
| | 2,124.00 | 2,133.54 |

(The first line's build had the same kernels and turned pieces of more than 1,536 positions; these have 2,048.) Each run of
16,384 tokens waits 0.05 to 0.23 s of its 8 for the drive, which is most of the spread. The long read gains less than
the 8.8 us a position would give (1.9%): 0.9% over its two pairs. Why was not looked into.

#### The bits

- `kbench mma held`: every output of pieces of 2,048 and 677 the placed kernel's, in every form, for 260 rows of 8,192 (the
  file's) and 324 of 10,240 (made up). `mma::held::tests` holds the kernels against the CPU's arithmetic (`mma::check`) in six
  forms, for 260, 324 and 256 rows, runs that end inside a workgroup, outputs in a wider row, and a run in turns.
- The first 8,830 tokens of the long prompt and 16 tokens written (`--ctx 32768 --vram-gb 9 --ram-gb 16 --save RUN.bin`, without
  `KEYHOLE_REJECT` to `KEYHOLE_PARK`): the saved file's SHA-256 begins `8decd1a4b93a7657` with the engine before, with this build
  twice, with `KEYHOLE_MIXER_TURNS=0` and with `KEYHOLE_MMA_HELD=0`. Its pieces of 2,048 go in turns.
- The gates: UD-IQ4_XS `ccedd55e2892fec9` a token at a time and with `--batch 46`. With every product in the long pieces' kernels
  (`KEYHOLE_MMA_FROM=16 ... --batch 46 --long 1`) UD-IQ4_XS `8f8134b1e8640777`, and with `KEYHOLE_MMA_FLOATS=0`
  `4bfc8bdcc1a1ae7e`; UD-Q5_K_M `4571eb81cb520eb3`; the 8-bit file `3b5addfe27f26683`; Flash-Next `de6f68694a8b33ab`: the hashes of
  record, all picks the lab's. These runs of 46 positions never go in turns; the read above does.
- `cargo test --release --offline --manifest-path engine/Cargo.toml`: 338 and 13 passed, 0 failed, 1 ignored.

#### A tune

A tune's list may name a form for these products (`q8@8192:few=held4x2`), and the search races five beside the placed
shapes on any AMD card whose threads hold the matrices as written. Nothing that a saved tune is held against has changed: the
rule's shapes and the defaults' texts are as they were (`mma::tests::placed_words_as_before`), so a saved tune stands, and one
that names a placed shape for these products keeps it. On this card the race took the new kernel as the default and proposed
nothing; with `KEYHOLE_MMA_HELD=0`, as on an AMD card that does not take it unasked, `held4x2` won its race (0.3 us a position
for 0.4), 5.8% of the units' time, short of the 8% that a long piece's 2% asks for where the other products are in f32.

#### Not done, not checked

- Any card but the RX 7900 GRE. RDNA3's others take the kernel and the turns unmeasured; the RX 7900 XT's and XTX's last
  caches are larger, and there a piece of 2,048 may be better whole (at 1,792 positions, where the streams fit this card's,
  the turns cost 2% of a mixer). RDNA4's and the integrated GPUs keep the placed kernels.
- Flash-Next's read with them: its gate and its product's size in kbench alone.
- A load with two sets of shapes (the tune's verdict) keeps a piece's positions together.
- The other files' reads, the app's configuration, reads past 100,000 tokens and Linux.

### A weight decoded once for 64 positions, a piece's experts in the submission before them, and small rests as written runs (2026-12-24)

UD-IQ4_XS on the PC of `rig.json` as the app starts the engine: a context of 262,144, 14 GB for the experts in RAM, pieces of up
to 1,024 positions, and the variables of `ENV`. "Before" is commit 979e00ae, "after" this section's build. `KEYHOLE_TUNED=0`
was not needed: no tune was saved.

```
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0
     KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=card KEYHOLE_PARK=2
     KEYHOLE_KV16=1 KEYHOLE_KVRAM=1"
head -c 163840 $C/lead/p100k.bin > p40k.bin                                                # and all of it, 100,000 tokens
env $ENV KEYHOLE_TIMES=1 $E run $MUX $C4/warm-wiki-1200.bin p40k.bin --tokens 2 --ctx 262144 --batch 1024 --ram-gb 14 --head $HEAD4Q --draft 8   # KEYHOLE_SHARED=0: without
$K fma                                                                                     # what a SIMD spends on an operation
$K mma forms $MUX 9 16x1x512/w8:y 16x1x512/w8 16x1x256/w4:y:b                              # the products in f32, the shared form with them
$K isa FILE.wgsl ROWS=12288 BLOCKS=8                                                       # a kernel's machine code and registers
```

**In short:**
- **The form** (`engine/src/kquant_shared.rs`): eight subgroups over the same 64 rows decode a matrix's weights once for the 64 positions
  they have together, where a kernel decoded them again for every 16. T multiply-adds a second in pieces of
  1,024: Q5_K 12.9 for 11.4, Q6_K 10.2 for 8.1, IQ4_XS 11.9 for 10.9, Q8_0 12.5 for 9.4. The same sums in the same order, so the same
  bits.
- **In the engine**: 40,960 tokens at 2,197.47 and 2,129.54 tok/s for 2,155.92 and 2,100.87, 100,000 at 2,200.57 and 2,176.81
  for 2,153.62 and 2,139.66 (+2.0%); on UD-Q5_K_M, whose largest matrices are in Q6_K, 40,960 at 1,997.73 and 1,990.14
  for 1,958.04 and 1,911.55 (+3.0%).
- **A chat's reads**: 24 reads after replies of 300 tokens 4.4% shorter, from 3.0% at 3,000 tokens to 9.3% at 43, the replies as
  long. From the form, from a piece's VRAM experts in the submission of the kernels before them, and from small rests that go as written
  runs of up to 16 tokens.
- **Switches**: `KEYHOLE_SHARED=0` (the form before), `=1` (on any AMD card whose long pieces go in f32), `=all` (Q8_0's rows
  of 4,096 too, whose last bits are others then); `KEYHOLE_ONE_SUBMISSION=0`; `KEYHOLE_AS_RUNS=0`.

#### What an operation costs, and the card's power

`kbench fma` times loops in registers alone. Cycles of a SIMD (at 2,245 MHz) for an operation of 64 threads, in subgroups of 64 as
the driver makes them and of 32:

| operation | subgroups of 64 | of 32 |
|---|---|---|
| a multiply-add of an input the subgroup shares, a thread's weight and its sum | 0.92 to 0.98 | 1.42 to 1.83 |
| a multiply-add of three of a thread's own | 1.72 | 1.85 |
| an addition | 1.36 | 1.38 |
| and; a shift | 1.97; 1.79 | 2.00; 1.83 |
| a bit field | 1.79 | 3.54 |
| a byte or a u32 to f32 | 1.79 | 1.79 |

So the card's second unit serves a multiply-add whose input the whole subgroup shares, and nothing that takes a weight out of its
packing. A sum's work in the kernel of 2026-12-22 (64 weights for 16 positions, `kbench isa`) is 1,012 such multiply-adds and
391 other operations, which cost it nearly as much. Without the decode (its numbers wrong) Q5_K's 12,288 rows of 2,048 ran at
13.4 T for 10.1, without the reads of the inputs at 9.6, without both at 16.0.

The card is at its power limit while it reads. Its sensors, read every 20 ms beside a read of 40,960 tokens, gave 290 W and a
core clock of 2,190 MHz in the median, where it runs at 2,560 with little to do; beside 40 rounds of the products alone 2,000 to
2,100 MHz at 300 W and more. So an operation less is worth its cycle and some clock.

#### The form

A workgroup is eight subgroups of 64 threads over the same 64 rows, a thread a row, each subgroup with eight positions of its own.
The walk over a row goes in steps of 64 weights, a row's sum j of 32 (units j and j + 32). For each step every subgroup decodes eight of
the 64 weights into workgroup memory, and after a barrier all of them read all 64. The next step's are decoded before that
barrier, into the other half of the 32 KB, so that a step has one. Two halves of a row's sums are added as `fma(p, one, a)` with a one
the compiler cannot know: one operation where the addition and the OR that keeps it in its place were two.

What decides is how many threads a compute unit holds. The kernel takes 93 registers a thread, and up to 96 two workgroups fit a compute
unit. T multiply-adds a second on Q5_K's 12,288 rows of 2,048, a piece of 1,024, and the registers:

| form | T | registers |
|---|---|---|
| 8 subgroups x 8 positions | 10.8 | 94 |
| 8 x 10 | 6.9 | over 96 |
| 8 x 12 | 8.1 | over 96 |
| 8 x 16 | 8.7 | 141 |
| 8 x 6, 8 x 4 | 9.4, 7.2 | |
| 16 x 8, 4 x 16 | 8.9, 9.7 | |
| 8 x 8, two vec4 of an input at once | 6.0 | 97 |
| 8 x 8, a unit of 32 weights a step | 8.6 | 87 |
| 8 x 8, one step held, two barriers a step | 9.9 | 88 |
| 8 x 8, a tile of rows for all the positions before the next tile | 5.4 (8 x 16) | |

(Five sittings, the form before at 9.8 to 10.2 in each; the matrix in the file's order.) A column of positions takes all the rows' tiles one
after another, so that the workgroups of a pair of compute units read the same inputs, which its 16 KB of scalar cache then still
holds. Without the barrier the subgroups drift apart and read the weights' lines again: 6.2 T.

IQ4_XS's sixteen levels lie in workgroup memory in the other kernels, and this one has none left. They are made by arithmetic: a
polynomial of the fourth degree in the code is within 0.44 of every level, so the nearest whole number is the level. (In the experts'
kernels, where the table fits, it stays the faster: 9.7 T for 8.6.)

The race, T multiply-adds a second in pieces of 512, 1,024 and 2,048, the best of the forms before (or the matrix units, where they
have the product) and this one:

| product | file | before | the shared form |
|---|---|---|---|
| Q5_K, 12,288 x 2,048, turned in VRAM | UD-IQ4_XS | 11.3, 11.4, 11.6 | 11.7, 12.9, 12.5 |
| Q6_K, 12,288 x 2,048 | UD-Q5_K_M | 8.0, 8.1, 8.0 | 9.8, 10.2, 10.3 |
| Q4_K, 12,288 x 2,048 | GSQ-RCO IQ2_S | 10.4, 10.5, 10.3 | 10.9, 11.0, 11.3 |
| IQ4_XS, 12,288 x 2,048 | GSQ-RCO IQ2_S | 10.7, 10.9, 10.8 | 11.7, 11.9, 11.7 |
| Q8_0, 8,192 x 2,048 | UD-IQ4_XS | 9.2, 9.4, 9.5 | 12.3, 12.5, 12.5 |
| Q8_0, 512 x 2,048 | GSQ-RCO IQ2_S | 6.6, 7.5, 8.2 | 7.6, 9.6, 8.7 |
| IQ4_XS, 2,048 x 4,096 | GSQ-RCO IQ2_S | 8.7, 9.4, 9.6 | 9.1, 10.8, 11.3 |
| Q6_K, 2,048 x 4,096 | GSQ-RCO IQ2_S | 6.4, 7.2, 8.0 | 6.7, 8.5, 9.0 |
| Q5_K, 2,048 x 4,096: stays | GSQ-RCO IQ2_S | 7.7, 8.0, 8.0 | 5.2, 6.8, 7.6 |
| Q4_K, 2,048 x 4,096: stays | GSQ-RCO IQ2_S | 8.8, 8.9, 8.8 | 5.7, 7.1, 7.8 |
| Q8_0, 2,048 x 4,096: the units keep it | UD-IQ4_XS | 6.5, 8.3, 8.4 | 8.1, 9.6, 10.3 |

The load takes it where it is faster (`kquant_shared::faster`): rows of 2,048 weights in Q5_K, Q4_K, Q6_K, IQ4_XS and Q8_0, of 4,096 in
Q6_K and IQ4_XS. It does so on RDNA3's cards with 1,536 registers a SIMD (the RX 7700 XT to the 7900 XTX); an RX 7600 has 1,024, where
two workgroups would not fit.

**Q8_0's rows of 4,096** (`ssm_out` and `attn_output`, 46.5 of the GPU's 416 us a position) are the matrix units', in another arithmetic.
With `KEYHOLE_SHARED=all` they go in f32 too: the 40,960 tokens at 2,227.30 and 2,217.89 tok/s, 4.4% over the form before where the
default gives 1.6%. A long read's last bits are then others, so it is off.

#### The experts in the submission before them

Between two submissions this GPU idles some 49 us whatever the CPU does (`kbench gaps`). A piece's layer sent its VRAM experts by expert
in one of their own, and with `KEYHOLE_TIMES` two more for the clock around them. Now they go behind the layer's own kernels in one,
where the CPU lists the pairs sooner than the gap lasts (a short piece's) or the GPU has a pair's other piece meanwhile, and the clock
with them. 24 reads after replies of 300 tokens (`lab/readcycle.py`, "A session's reads after its replies"), two runs each: 12.62 and
12.64 s for 13.12 and 13.25 (-4.2%), 29,568 submissions for 36,288.

#### Small rests as written runs

A read past whole pairs leaves a rest, 5 to 90 tokens in 24 of 36 reads of four recorded sessions, which went as a pair of halves
with a hand-off a layer. A rest (or a read) of 17 to 48 tokens now goes as written runs of up to 16, each one submission. ms, 20,000 tokens
deep, the median of two after one untimed, the same in both rounds to 2 ms (`KEYHOLE_READS`):

| tokens | 18 | 20 | 24 | 28 | 32 | 36 | 40 | 45 | 48 | 56 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| in pieces | 45 | 41 | 45 | 50 | 46 | 66 | 68 | 72 | 68 | 71 | 75 |
| in runs | 39 | 35 | 40 | 46 | 44 | 57 | 62 | 67 | 66 | 82 | 89 |

#### A chat's reads, all three together

`lab/readcycle.py`'s cycle: 40,000 tokens read, then 24 times a reply of 300 tokens and a read; two runs of each build, before, after,
after, before; ms a read, the mean (shortest to longest):

| tokens read | before | after | |
|---|---|---|---|
| 40,000 | 18,916 | 18,362 | -2.9% |
| 3,000 | 1,448.8 (1,426 to 1,484) | 1,405.4 (1,380 to 1,486) | -3.0% |
| 2,048 | 970.9 (940 to 1,030) | 923.9 (905 to 969) | -4.8% |
| 700 | 413.2 (387 to 458) | 390.0 (369 to 439) | -5.6% |
| 330 | 245.1 (235 to 272) | 230.8 (228 to 234) | -5.8% |
| 96 | 106.4 (104 to 110) | 97.9 (96 to 101) | -8.0% |
| 43 | 74.6 (71 to 81) | 67.6 (63 to 78) | -9.3% |

The 48 replies between them took 79.83 s for 79.92.

#### The bits

- `cargo test`: `kquant_shared`'s test holds every word of the form against the kernels it stands for on the GPU, for Q5_K (turned in VRAM
  too), Q4_K, Q6_K, IQ4_XS and Q8_0, rows of 2,048 and 4,096, numbers of rows that end inside a tile, runs of 37, 64 and 150 positions,
  and rows written into a longer row.
- The first 8,830 tokens of the long prompt and 16 written, every position's numbers saved (`--ctx 32768 --vram-gb 9 --ram-gb 16 --save
  RUN.bin`, 15.9 MB): the SHA-256 begins `8513aef91ee7e1dc` in pieces of 1,024 and `8decd1a4b93a7657` of 2,048, before and after; on
  UD-Q5_K_M `f882e57fa85ad7f2` and `baeb86872bb66705`, before and after. With `KEYHOLE_SHARED=all` they are others (`4e3a3af231ce42b0`,
  `70c5d78e01880d9b`).
- All 29 gates (`node check.mjs gates`) print their hashes of record. Those of a long piece's kernels (`KEYHOLE_MMA_FROM=16 ... --batch 46
  --long 1`: UD-IQ4_XS `8f8134b1e8640777`) go through the form, their runs of 46 positions shorter than its 64.

#### Not done, not checked

- Any card but the RX 7900 GRE. The RX 7700 XT to the 7900 XTX take the form unmeasured; RDNA4's do not, unless `KEYHOLE_SHARED=1`
  asks for it.
- The other files' reads but UD-Q5_K_M's, and Linux.
- The largest parts of a long read as it is now, us a position of some 416 on the GPU (`KEYHOLE_TIMES=3`, 40,960 tokens): VRAM's experts by
  expert 111, Q5_K's products 60.7, Q8_0's rows of 4,096 on the units 46.5, the attention 39.4, the mixers' down products 30.1.
- What did not pay on the way is in `docs/negative-results.md`, "Prompts" and "Small things on the GPU".

### A piece's h′ to the CPU beside other kernels (2026-12-24)

A layer's h′ goes to the CPU, whose experts read it: 8 KB a position. The queue copied it into RAM behind the picks, and the shader
cores stood still meanwhile: on the GPU's clock 0.33 ms of each layer of a piece of 1,024, twice in a pair's layer of 22 ms
(`KEYHOLE_TIMELINE=20`; "The reads" and the variables as in the section before, "before" being its build).

- **By a kernel** (`k::send`, `qwen4/batch.rs` `Sending`), which only reads h′ and writes RAM, so that it runs beside others: in a
  pair beside gate and up of the other piece's VRAM experts, which go next on the GPU. The CPU needs a piece's h′ only for its own
  experts, a while after the picks, and waits for an event that says it is there. A piece alone, and a pair's first layer, send it beside
  the router, which reads the same rows; the picks then wait for the longer of the two.
- **A pair's layer**, ms, by the workgroups that send (each takes positions one after another), in the GPU's order, the median of eight pairs:
  21.97 with the queue's copy; beside the other piece's experts 22.28, 21.68, 21.52, 21.59, 21.52 and 21.68 with 2, 3, 4, 6, 8 and
  16; beside the router alone 21.72 with 16. Eight are taken there: with fewer the experts wait for them, with more the
  experts slow (by expert 3.11 ms for 2.98).
- **The read**: 40,960 tokens three times each way, the pairs after the first: 22.14, 22.27 and 22.24 ms a layer before, 21.91, 21.76 and
  21.68 after, their middle ones 22.1 and 21.65 (-2.0%). In tok/s, which the drive's part of a run moves by more than that, 2,185.09,
  2,132.92 and 2,149.19 for 2,162.97, 2,179.77 and 2,200.27.
- **A chat's reads** (`lab/readcycle.py`'s cycle, three runs of each in the order before, after, after, before, before, after): 40,000 tokens
  18.54 s for 18.71, 700 389 ms for 402, 2,048 and 3,000 within 0.5%, the 24 together 0.7% shorter. Sent so for shorter pieces
  too, reads of 43 to 330 tokens took as long as before: those keep the staging buffer.
- **The bits**: the numbers saved from 8,830 tokens read and 16 written are the same in pieces of 1,024 and 2,048
  (`8513aef91ee7e1dc`, `8decd1a4b93a7657`). All 29
  gates (`node check.mjs gates`) print their hashes of record; Flash-Next's and the 8-bit file's pieces go this way too.
- **Switches**: `KEYHOLE_SEND=0` (the queue's copy), `=N` (so many workgroups); `KEYHOLE_SEND_LATER=0` (beside the router in a pair too).
- **Not checked**: any card but the RX 7900 GRE, though every card's pieces send so now; the other files' reads, and Linux.

### A long read's attention with keys in 16 bits (2026-12-24)

Past a context of 131,072 tokens the keys and values are held in 16 bits (`KEYHOLE_KV16=1`). `attend_group` took 39.4 µs of a position's
some 416 on the GPU there: a layer of 1,024 positions 3.46 ms, for the 4.17 of 32-bit keys, although it reads half the bytes. Its workgroup (a position and
the eight query heads of a key head) has 200 registers a thread and 29.7 KB of workgroup memory, so that a compute unit holds one, two
subgroups a SIMD, and both wait while a key comes.

`k::attend16` (`qwen4_kernels/attend16.rs`) is the same workgroup and the same sums in the same order:

- a thread asks for 128 bytes of its key at once, a line of the card's caches, and uses all of them before it asks for more;
- the queries are read at addresses the same in all of a subgroup's threads, so they are in scalar registers, and a multiply-add takes one
  cycle (`kbench fma`); they came out of workgroup memory;
- a thread has eight keys, not nine: the three past the 2,048th that a position reads at most are computed by a thread a key and head;
- a key's eight numerators lie side by side, in the memory the folds used before: 12.8 KB in all, and 191 registers: two workgroups a compute unit.

On the numbers of a real read's last piece (the engine with `KEYHOLE_DUMP_ATTN=DIR`: 1,024 positions from 39,936, layer 39; `kbench attn DIR 5
group~16 attend16~16`, `KBENCH_COUNT=N kbench attnparts DIR 15 one,u16,16` for its first N positions), the best run, ms:

| positions | 9 | 39 | 64 | 160 | 330 | 700 | 1,024 |
|---|---|---|---|---|---|---|---|
| `attend_group` | 0.130 | 0.131 | 0.265 | 0.531 | 1.201 | 2.405 | 3.46 |
| `attend16` | 0.119 | 0.122 | 0.142 | 0.302 | 0.697 | 1.300 | 1.86 |

- **A read** (UD-IQ4_XS on the RX 7900 GRE as the app starts the engine, `KEYHOLE_ATTEND16=0` and without it in turn): 40,960 tokens at 2,165.16,
  2,193.10 and 2,148.81 tok/s for 2,266.08, 2,304.73 and 2,254.91 (+4.9%), a pair's layer 21.78, 21.66 and 21.91 ms for 20.86, 20.83 and 20.93;
  100,000 tokens at 2,219.73 and 2,211.26 for 2,258.77 and 2,287.24 (+2.6%). Past 81,920 positions, where old positions' keys are in RAM, a
  piece attends in parts of 39 positions: 78 workgroups for 80 compute units, where only the shorter workgroup counts.
- **A chat's reads** (`lab/readcycle.py`'s cycle, three runs each way): 40,000 tokens in 17.72 s for 18.68, 3,000 in 1,351 ms for 1,428, 2,048 in 906 for
  937, 700 in 380 for 397, 330 in 226 for 235, 96 in 96.1 for 99.1 and 43 in 68.5 for 69.3; the reads together 4.7% shorter, the
  replies as fast. Release 0.1.25 and this build, with everything between them, two runs each way: 40,000 tokens in 18.97 and 17.49 s, 3,000 in
  1,433.5 and 1,322.7 ms, 2,048 in 943.9 and 865.0, 700 in 397.5 and 368.0, 330 in 236.7 and 225.3, 96 in 105.0 and 95.0, 43 in 74.3 and
  67.8; the reads 7.8% shorter and the replies 3.9%.
- **The bits**: the kernel's test (`cargo test attend16`) holds every word against `attend_group`'s for runs whose positions read all before
  them, across the 2,048th, and by the indexer's choice, and for a part of a run through the table of the keys in RAM. In the engine the
  numbers saved from 8,830 tokens read and 16 written, with `KEYHOLE_KV16=1`, are the same in pieces of 1,024 and 2,048 (`b3dac7c1cf8113d1`,
  `9a84e7124ff65c42`), and so are those of 90,000 tokens with the old positions in RAM (`93fe42b7b601510f`).
- **Which cards**: the RX 7700 XT to the RX 7900 XTX (Navi 31 and 32) on Windows, whose compute units hold 768 registers a SIMD; measured on
  the RX 7900 GRE alone. The kernel writes out the order in which AMD's driver there adds up `attend_group`'s `dot`; another driver may make another
  order of it, and a long read's last bits would then move. `KEYHOLE_ATTEND16=1`: any card and system; `=0`: none.
- **With 32-bit keys** (contexts up to 131,072) the same form takes `attend_group`'s time: 4.19 ms for 4.21. What lost beside it is in
  `docs/negative-results.md`, "A long read's attention with 16-bit keys in other forms".
- **Not checked**: other cards, Linux, and Flash-Next, whose twelve query heads a key head this kernel is not written for.

### Past the cache of old positions, four parts of a piece's attention as one (2026-12-24)

**Status:** On for every card where old positions' keys are in RAM (past 81,920 positions in a context of more than 131,072). The same bits;
a pair's layer there takes 2.2% less.

Past 81,920 positions a piece's attention goes in parts of 39 positions, the most whose blocks (512 a position, chosen by the indexer) fit the
cache of 20,480 blocks in VRAM whatever they are ([long-context.md](long-context.md)). A part of 39 is 78 workgroups of the attention for the RX
7900 GRE's 80 compute units, which hold two each: half of the card waits, and every part waits for the one before it. But positions next to
each other choose much the same blocks: a part found 3,206 in the cache and read 13 from RAM.

So a kernel counts first which blocks four parts read together (`k::fits`, a bit a block, some microseconds a layer), and writes into the table's last word
whether they have room in the cache at once. The four go as one where they do and one by one where they do not. Both ways are in the piece's
commands, which are made before the blocks are known; the kernels of the way that is not to run look at the word and return
(`k::only_where`). In a read of 100,000 tokens every four parts fit: 5,983 blocks of the 20,480, 124 runs of the cache for 477.

| a read of 100,000 tokens, UD-IQ4_XS as the app starts it at a context of 262,144 | parts of 39 (`KEYHOLE_KVRAM_BIG=1`) | four as one |
|---|---:|---:|
| a pair's layer past 81,920 positions, ms, the median of its nine pairs, two runs each way | 22.5, 22.6 | 22.1, 22.0 |
| the whole read, tok/s | 2,319.47, 2,273.36 | 2,291.30, 2,312.96 |

The whole read does not show it: nine of its 49 pairs lie past 81,920 positions, and two runs differ by more. (Where the text turns to another subject a pair
moves up to 28 MB of experts a layer for the usual 2 and takes 1 to 6 ms a layer more, both ways: hence the median.) A longer chat has more of it.

The first form lost: a pair's layer 23.3 ms for 22.6, though the parts themselves were faster. In `attend16`, the attention with 16-bit keys, the test at
the kernel's start took two registers more, 193 of the 192 that two workgroups a compute unit leave each. The test now sets the number of
keys to zero and the kernel returns before it reads its values: 189.

**The bits.** `cargo test a_kernel_of_the_cache_runs_only_where` holds the count to the block and every word a `resolve` leaves, run and not run. In the engine
the numbers saved from 12,000 and 40,000 tokens read, on caches of 1,500, 2,000 and 9,000 blocks where some of the four fit and some do not, are
the same with parts of 39, of 78, of 156 and of 312 positions at most (`266c5d3bca59576f`, `261a37a3a7133057`, `79d9fb154518fda4`), and those of
90,000 tokens at a context of 262,144 with 16-bit keys (`--vram-gb 9 --ram-gb 16`, without the head) are as before (`93fe42b7b601510f`).

**Not checked:** another card; Linux; a chat whose turns choose blocks far apart, where the four may not fit and the kernels that return cost some 0.5 ms a pair's layer.

### The drafting head's part of a read, an output nobody reads, and the experts' additions (2026-12-24)

**Status:** On by default, the same bits. A pair of pieces of a long read takes 2.0% less time on an RX 7900 GRE: 16.3 ms (±0.4) of 828.

A capture of a long read by AMD's Radeon GPU Profiler (2.7.1) had two kernels at its top that no table of this page names. They are the drafting head's: after each
piece the head runs its first mixer and its attention's input product over the piece's positions, so that its keys and values are there when it drafts. `KEYHOLE_TIMES=3`
counts the model's layers alone, and "ms a layer" leaves half of it out. In a piece of 1,024 the head's run took 9.7 ms in the capture (which slows a kernel), 7.8 of them its three largest products; by `kbench` those take 6.5, twice in a pair's 830.

UD-IQ4_XS with the 4-bit head as the app starts the engine, a context of 262,144 and pieces of 1,024, `ENV` as in "A weight decoded once for 64 positions". "Before" is commit 985813e5.

```
$K headlong 1024 7 16w8 16w8c32 14w8sc32 15w8sc32 16w8sc32 15w8ac32 15w8s 12w8sc32                              # the head's products, every word held against the kernel before
KBENCH_TRACE=$C4/warm-wiki-1200.bin:20 $K xmany $MUX 7 16x1x512/w8                                               # the experts by expert; and with $MU5
env $ENV $E run $MUX $C4/warm-wiki-1200.bin p40k.bin --tokens 2 --ctx 262144 --batch 1024 --ram-gb 14 --head $HEAD4Q --draft 8   # KEYHOLE_HEAD_LONG=0 KEYHOLE_OUTPUT_ALWAYS=1: without the first two
```

**How it was judged.** Two whole reads differ by 1% on a PC that does other work. So a build made for the measurement turned a change off in every other pair of one read of
100,000 tokens, and each pair was held against the mean of its two neighbours, from its first layer's picks to the next pair's: 45 pairs, the mean of their middle three fifths.

| turned off in every other pair | ms a pair longer |
|---|---:|
| the head's kernels | 5.9 ±0.6 |
| no output where nobody reads it | 1.6 ±0.4 |
| the experts' additions and codes | 6.8 ±0.6 |
| all three | 16.3 ±0.4 |

(The first two with `KEYHOLE_TIMES=1`, which waits for the card once a pair; the others without it, as the app runs.)

Whole reads of 40,000 tokens, before, after, after, before: 2,254.84, 2,344.22, 2,304.25 and 2,284.82 tok/s (+2.4%), while other programs used the processor.

- **The head's products** (`k::long_q4`, `qwen4_kernels/long_q4.rs`). The head is in Q4_0, and its long pieces still went through the batch's kernel of every card. There a thread takes every 64th
  word of a row, so each thread needs another part of the input, in registers of its own, and a multiply-add takes 1.7 cycles for the 0.95 of an input the subgroup shares (`kbench fma`).
  Now a thread takes a row. For the same bits the 64 sums of a row stay as they were, words 64 apart, and 64 rows whose sums begin at the same word go together, so that their input is the same.
  That alone gained little on rows of 2,048 weights: a workgroup of 8 positions took as long as one of 16, so the kernel waited for its weights. A tile's codes are 64 KB for a first-level cache of 32 KB, and the sums' order comes
  back to every line four times. So the codes go through workgroup memory a quarter at a time, each read once, and 32 tiles of rows take one column of positions before the next.
  A code becomes a number in two operations instead of three: its top bit turned, it is a signed number of four bits.
- **Registers decide again.** 15 positions take 94 registers a thread and 16 take 99; past 96 a compute unit holds one workgroup for two, and the kernel takes a third longer.
- **No output where nobody reads it.** Every pair ended with the logits of its last position: 1.2 ms of the card, and the CPU waited for them before it gave the head's run on the second piece. Only the last pair's
  are read. `Qwen4::batch` leaves the others out, and so does a served prompt, whose calls are a pair each (`Qwen4::batch_on`). Not where a run records its layers' inputs or with `KEYHOLE_TRACE`.
- **The experts' additions.** In `kquant_many`'s kernels each addition of two of a row's sums was an addition and an OR that kept the compiler from moving it, and each sum took one more OR.
  Each is one multiply-add by a one the compiler cannot know now, as in `kquant_shared`. In Q4_K and Q6_K the driver took every code out of its word by itself before it made a float of it. It does so because
  it can prove that the byte holds only four bits or six; with an OR it cannot see through, a word's four codes become floats straight from its bytes.

The experts by expert, main's bench and this one's in the order before, after, after, before, in pieces of 1,024 (every output the same):

| file | gate or up, ms | down, ms | a pair of gate, up, the activation and down, us |
|---|---|---|---|
| UD-IQ4_XS (IQ4_XS, Q4_K) | 0.800, 0.812 for 0.827, 0.826 | 0.851, 0.851 for 0.900, 0.899 | 0.299, 0.302 for 0.312, 0.311 |
| UD-Q5_K_M (Q5_K, Q6_K) | 0.925, 0.927 for 0.963, 0.949 | 0.920, 0.914 for 0.987, 0.990 | 0.338, 0.338 for 0.356, 0.353 |

In pieces of 150, with the copy for columns of few pairs, 0.389 and 0.393 us for 0.391 and 0.393 on UD-IQ4_XS and 0.472 and 0.474 for 0.486 and 0.482 on UD-Q5_K_M. A written run of 8 on
UD-IQ4_XS takes as long as before (`kbench kqruns`, 116.7 us a layer for 116.8 and 117.1).

The head's products, ms for a piece of 1,024 positions, the best of 7 rounds (T multiply-adds a second), by shape: positions, `w` parts of the sums, `s` staged (`a`: the next quarter asked for ahead), `c` tiles
of rows a column takes before the next:

| shape | the input matrix for the four streams, 2,048 x 2,048 | for the embedding | the attention's q, k and v, 9,216 x 2,048 | a mixer's up product, 8,192 x 256 | registers |
|---|---|---|---|---|---|
| before | 2.659 (6.5) | 0.684 (6.3) | 3.145 (6.1) | 0.583 (3.7) | |
| `16w8` | 3.839 | 0.864 | 3.310 | 0.233 | 99 |
| `16w8c32` | 2.456 | 0.599 | 2.630 | 0.229 | 99 |
| `15w8s` | 2.329 | 0.532 | 2.141 | | 94 |
| `12w8sc32` | 1.835 | 0.444 | 2.058 | | 79 |
| `14w8sc32` | 1.807 | 0.436 | 1.976 | | 88 |
| **`15w8sc32`** | **1.801** (9.5) | **0.426** (10.1) | **1.958** (9.9) | | 94 |
| `15w8ac32` | 1.767 | 0.440 | 1.939 | | 95 |
| `16w8sc32` | 2.413 | 0.573 | 2.534 | | 99 |

The up product takes `16w8c128` in the engine, 0.219 ms (9.8 T): a tile of its rows is 8 KB of codes, which the first cache holds.

**The bits.** `cargo test long_q4` holds every word of the head's kernels to the batch's kernel's, for runs and numbers of rows that end inside a tile, and the tests of `kquant_many` hold the experts' as before.
The numbers saved from 90,000 tokens read and 16 written at a context of 262,144 with 16-bit keys (`--vram-gb 9 --ram-gb 16`, without the head) are as before (`93fe42b7b601510f`), and so are those of 8,830 tokens in pieces of 1,024 and 2,048
(`8513aef91ee7e1dc`, `8decd1a4b93a7657`). With the head, 12,000 tokens read and 300 drawn (`--vram-gb 8 --temperature 1 --top-p 0.95 --top-k 20 --seed 1`): the same tokens, passes and drafts
before, after, and with `KEYHOLE_HEAD_LONG=0`.

**Switches:** `KEYHOLE_HEAD_LONG=0` (the head's products by the batch's kernel), `=1` (by these on any card); `KEYHOLE_OUTPUT_ALWAYS=1` (every pair's output). The experts' change has none.

**Which cards:** the head's kernels on the RX 7700 XT to the RX 7900 XTX, whose compute units hold two such workgroups; the experts' on every AMD card that takes `kquant_many`; no output on all.

**Not checked:** any card but the RX 7900 GRE; Linux; the 8-bit head, whose long pieces keep the batch's kernel; the other files' whole reads. What lost on the way is in `docs/negative-results.md`, "Prompts".

### A read's ten largest kernels, and Q5_K's products by the subgroup's number (2026-12-25)

**Status:** On by default, the same bits. A pair of pieces of a long read takes 0.6% less time on an RX 7900 GRE: 4.9 ms (±0.6) and 5.4 (±0.8) of 820 in two reads.

UD-IQ4_XS with the 4-bit head as the app starts the engine, `ENV` as in "A weight decoded once for 64 positions". "Before" is the section above.

```
KBENCH_KIND=q5k@2048 $K mma forms $MUX 60 16x1x512/w8:y                                                          # Q5_K's products, today's form and the new one
env $ENV $E run $MUX $C4/warm-wiki-1200.bin p100k.bin --tokens 2 --ctx 262144 --batch 1024 --ram-gb 14 --head $HEAD4Q --draft 8   # KEYHOLE_SHARED_NUMBER=0: without
```

**The ten largest.** AMD's Radeon GPU Profiler over seven layers of a piece of 1,024 positions (76.6 ms; it slows a kernel, so these are shares and causes, not speeds). It names a kernel by its hash:
the four with a star are told by their sizes and registers.

| | kernel | share | registers a thread |
|---|---|---:|---:|
| 1 | the linear layers' input product, Q5_K, 12,288 x 2,048 | 14.7% | 92 |
| 2 | the output products on the matrix units, Q8_0, 2,048 x 4,096 | 11.8% | 121 |
| 3 | the experts' gate* | 9.1% | |
| 4 | the experts' up* | 8.5% | |
| 5 | the mixers' down products on the units | 8.0% | 153 |
| 6 | the experts' down | 7.9% | |
| 7 | the attention over 16-bit keys | 5.8% | 191 |
| 8 | the attention layers' input product, Q5_K, 9,216 x 2,048 | 4.6% | 92 |
| 9 | h′ to the CPU*, beside other kernels | 4.0% | 8 |
| 10 | a mixer's up product with its output* | 3.9% | |

**What three of them wait for**, by instruction timing and the cache counters:

- **Q5_K's input products** (19.3% together). A thread's input is shared by its subgroup, a compute unit holds two workgroups, and the counters show the memory unit hardly stalled. The vector units are busy
  72% of the time, 16,384 of a subgroup's 19,857 vector operations being the multiply-adds. The rest is in the form: of a step's some 7,600 clocks 17% go to its barrier, 11% to a loop in which eight subgroups
  look for their turn, and 7% to the next step's codes, asked for where they are needed.
- **The matrix units' Q8_0.** Bound by the units' own instructions, 3,712 a subgroup, with the vector units at 20%. Its last quarter runs with few subgroups. Nothing cheap was seen.
- **The attention.** The queries are shared by the subgroup, a thread uses a whole cache line of its key before the next, and a 16-bit key becomes a float inside the multiply-add. A compute unit holds two workgroups, and
  the vector units are busy 43% of the time. The longest single wait found is the barrier after the scores, 1.55% of a subgroup's time; the one seen between two portions of values takes 0.5%. Without the first
  a read would be 0.1% shorter. Only parts of its 15,000 instructions were looked at.

**What was built** (`kquant_shared::dense_numbered`). The kernel takes its subgroup's number from the card, so there are no turns, and which words and which scale a subgroup needs is worked out in scalar
registers, once for its 64 threads. The number alone lost 4%. With it, the codes of the step after the next are asked for in the middle of a step, where half of the step's weights have left their registers: the
wait for them falls from 564 clocks to 3, at 96 registers, the most that leaves two workgroups a compute unit. A subgroup does 18,443 vector operations for 19,857.

ms a piece of 512, 1,024 and 2,048 positions, 12,288 rows, 60 rounds (with 7 the two could not be told apart):

| form | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|
| before | 1.079 | 2.092 | 4.171 |
| by the subgroup's number | 1.028 | 2.015 | 4.003 |

wgpu offers a shader its subgroup's number only with its subgroup operations on, which the engine leaves off on AMD's cards. So this kernel is compiled to SPIR-V in the engine and given to the driver as
the matrix units' kernels are, in subgroups of 64. The load runs both forms on numbers made there, and takes the new one only where every word is the same. That adds some 13 ms
to a start: `keyhole-engine gpu`, which opens the card as a load does, took 218 ms for 204 with `KEYHOLE_SHARED_NUMBER=0` (six each way, in turn); four loads each way did not show it (11.4 to 11.6 s for
11.4 to 12.0, the first of each left out).

**How it was judged.** As in the section above: a build made for the measurement had the form before in every other pair of one read of 100,000 tokens, 45 pairs, in two reads.

**The bits.** `cargo test` holds every word to the form before, on the turned matrix and the plain one, for runs and rows that end inside a tile. The numbers saved are as before: `93fe42b7b601510f` from
90,000 tokens at a context of 262,144 with 16-bit keys (`--vram-gb 9 --ram-gb 16`, without the head; with `--ram-gb 14` release 0.1.26 and this engine both save `c948816679fe6676`); `8513aef91ee7e1dc` and `8decd1a4b93a7657` from 8,830 in pieces of 1,024 and 2,048, with `KEYHOLE_SHARED_NUMBER=0` too; UD-Q5_K_M `f882e57fa85ad7f2` and `baeb86872bb66705`.

**Other files.** UD-Q5_K_M has no fixed product of this kind and gains nothing. The 8-bit head's long products in the model's own shape for such rows gained nothing either: 40,000 tokens at 2,199.88 and
2,112.45 tok/s before, 2,202.87 and 2,106.16 with it. That is not kept.

**Which cards:** the RX 7700 XT to the RX 7900 XTX, as the form it stands for.

**Not checked:** any card but the RX 7900 GRE; Linux; a chat's short reads by themselves. What lost is in `docs/negative-results.md`, "Prompts".

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### A prompt's moves off the read's critical path (2026-12-06)

A prompt's piece trades experts between RAM and VRAM in each layer (module documentation of
`engine/src/qwen4.rs`, "A batch's moves and reads"). Those made once the layer is computed (the
newcomer does not lead the leaver by more than AGAIN picks) were packed by the main thread over the
pool and copied by wgpu's queue, which is the one that computes the layers. Replayed on the chat
prompt's routing, these are 6,225 of the 10,013 trades (5,388 experts in VRAM), and the next piece
is the first to use the layer again.

Where moves arrive late (RAM holds every expert VRAM lacks), those of a piece alone and of a pair's
second piece now arrive late too (`move_up_late`; KEYHOLE_LATE_PROMPTS=0: as before):

- The leaver leaves the tables at once.
- The newcomer stays RAM's, pinned there.
- The moves' thread packs it on its own thread once the GPU is done with the layer (two layers
  on), and the copy engine copies it into its slot.
- It arrives before the next piece, the next run of the model, or the next settling of a step's
  moves, whichever comes first.

No piece uses the layer in between, so every use of it finds VRAM holding what it held before, and
the read and the reply keep their bits.

A pair's first piece still makes these moves at once, because its second piece uses the layer next.
Replayed with the first piece's moves arriving only after the pair, the CPU would compute 11.68% of
the prompt's (expert, position) pairs instead of 9.17% at 5,388 experts in VRAM, and 19.27% instead
of 16.67% at 3,955.

**Exact, to the byte.** At `--vram-gb 9` (5,086 experts in VRAM, both builds), the chat prompt read
and 20 tokens written with `--save` give the same bytes as the build before (19,905,692 bytes, md5
`2fe90cc09dd787fcc23a3be3ae59ebbd`: the two runs' `--save` files, byte for byte). On the gate prompt as one piece with every
piece trading (`verify $MQ4E ... --vram-gb 9 --batch 46 --trades 0`), both builds give all 1,840
picks, KL 1.3e-9 and `401d9f82e94733f6`. Flash-Next's `--batch 46 --trades 0` still gives
`af0aea7703ac6ea4` (its moves are made as before). With the chat prompt followed by the kept drawn
reply, both builds wrote the same text.

**Speed, one sitting, both executables from the same folder, in turn** (the chat prompt, 10,000
tokens in five pairs of pieces of 1,024; the kept drawn reply followed):

| | read, tok/s | a pair's layer, ms (pairs 1 to 5) | written, tok/s |
|---|---|---|---|
| the build before | 842.62, 829.68 | 64.8 58.3 58.8 59.5 53.3; 67.4 60.6 58.7 59.5 53.2 | 103.65, 103.62 |
| moves late | 856.72, 813.73 | 62.9 57.5 58.0 58.9 52.5; 77.8 57.4 58.2 59.3 52.6 | 105.32, 102.60 |

- **Pairs 2 to 5 are 0.1 to 3.2 ms a layer shorter in all 8 comparisons.** That is about 1% of the
  read.
- **The first pair varies by more than that** (62.9 to 77.8 ms a layer), so the read's tok/s does
  not separate the two builds in two runs.
- **Here only a pair's second piece's moves leave the critical path.** In a session, where the
  prompt pieces come alone (28 to 2,100 tokens), every move made after its layer does.
- **The thread packed 200 prompt jobs** beside the written tokens' 389, at 7.1 ms a job on its own
  thread. None of them was packed while a written token's layers ran.
- **Not measured:**
  - a session's prompts (pieces alone);
  - `KEYHOLE_BAR=1`, where the moves are packed straight into VRAM;
  - the K-quant files' prompts.

### A lone piece of a prompt as its halves, the card kept busy while it waits, and a request's pictures known by their text (2026-12-07)

**What sessions read.** Three sessions served through the app at a context of 262,144 with 16-bit keys, on the
4-bit-experts file (`python -I lab/logreads.py LOG`; a request's read is what it ran): the reads of 256 to 1,024
tokens that go through the layers as one piece (a picture's 757 tokens with its line of text, a file's 330 to
480) were 53.1 of 75.6 s of reading in one session (27,507 of its 37,932 tokens), 45.4 of 85.3 s in a second and
6.2 of 19.9 s in a third, at 450 to 620 tok/s; a piece of 256 positions or more trades experts, and `halves` took
only pieces that trade nothing, so such a piece went alone. In its layers the GPU waited for the CPU's experts: a
piece of 757 at 78,085 positions 7.1 ms of a layer of 28.3 on the GPU's clock, the first request of a new chat
(331 tokens after the system text's checkpoint) 14.4 ms of 29.4. Reads under 256 tokens were 9.4 to 15.1 s of
each session. Before its read a request's body was parsed in 26 and 44 ms on the mean (at most 79 and 184 ms) in
the two sessions with pictures, whose conversations held up to nine, every one sent again with each request.

**The command**: as the round's other measures at a full context's experts (16-bit keys, a context of 262,144,
`--vram-gb 3.361`: 1,899 experts in VRAM), the most likely token, PROMPT the first N tokens of the session-like
chat prompt, so that its last piece is read 8,192 positions deep after four pairs of 1,024:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 20 --ctx 262144 --ram-gb 16 --batch 1024 \
  --head $HEAD4Q --vram-gb 3.361
# PROMPT: head -c $((4*N)) $C/qwen-keep/chat.bin; N = 8,949 (then a piece of 757), 8,523 (331), 8,232 (40), 6,000 (pairs only)
```

**Where the time went, main `8b63c8f`** (`KEYHOLE_TIMES`'s piece lines; `KEYHOLE_TIMELINE=20` for the moments):

- The lone piece of 757: 42.1 to 42.7 ms a layer on the GPU's clock: up to its picks 21.7, to its shared expert
  1.8, the shared expert 1.0, its VRAM experts by expert 5.1 to 5.2, then idle 12.3 to 12.9 until the next layer,
  while the CPU computed its experts (17.1 ms a layer, of which 1.1 packing the scratch). The piece of 331: 21.0
  and 24.8 ms in two runs (up to its picks 9.67, its shared and VRAM experts 5.0, idle 5.4 and 9.0; its CPU
  experts 10.3 and 14.0).
- Up to the picks, the lone piece of 757 took 21.7 ms where a pair's piece of 1,024 took 14.9 to 16.6: 28.7 us a
  position for 14.6 to 16.2. An idle card slows its clock, and the kernels after the wait run slower
  (`results/archive/reading-history.md`, "After an idle card": a linear layer's products 33.5 ms warm, 47.0 after 100 ms).
- The 6,000-token read (pairs of 1,024 only): 816.56 and 842.79 tok/s, a pair's layer 52.5 to 57.8 ms after the
  first (62.0 to 71.3). Bound by the CPU: a piece's layer computes 153 experts, 1,795 (expert, position) pairs, on
  the CPU in 14 to 21 ms (the scratch takes 30.6 experts, 1,321 pairs), beside 5 to 8 ms of its other work (the
  moves 0.7 to 3.2, the GPU's experts submitted with the scratch packed 1.9 to 3.7, the sum written 0.3 to 2.1),
  and the GPU idles 6 to 15 ms of a pair's layer. Not changed here: the CPU's experts are the kernels' and the
  tiers' to take; the GPU computing them from streamed copies (the scratch for all) lost already at this load
  (`docs/negative-results.md`, "The scratch for a piece's RAM experts where VRAM holds few experts").

#### What was built

- **A piece that trades goes as a pair of its halves, its choices the whole's** (`batch.rs`, `Joint`; `pairs.rs`,
  `halves`). Both halves' picks are read before the first half's experts. The first half makes the layer's choices
  by the whole piece's counts, as the piece alone makes them: the moves before its experts and after them, whether
  it is long (by expert, with the scratch), which of RAM's experts the scratch takes and which of those were still
  to be read; the second half takes them. A long piece's VRAM experts and scratch go in the whole piece's rounds
  (`grouped`), each half with its own pairs of each round, so that a position's sum takes its experts in the same
  order (`k::many_sum` leaves a position without pairs in a round as it was); the read-ahead's guesses are ten a
  position as the whole's; the moves after the layer are made once the second half is done with it, and RAM makes
  its room by both halves' uses. The second half's CPU experts run under the first half's next layer, and it
  copies the scratch's rounds from the memory the first half packed them into, where that is intact
  (`Grouped::packed`), instead of packing the same experts again (1.1 ms a layer of its CPU's part for the piece
  of 757). KEYHOLE_TRADING_HALVES=0: such a piece goes alone, as before.
- **The card kept busy while it waits for the CPU's experts** (`busy.rs`, `Busy`). Behind a piece's VRAM experts
  one workgroup waits on the GPU for a word in RAM that the CPU writes once its experts are done (memory neither
  caches, `Gpu::host_word`, as the cache warm-up's watcher reads it), or for 65,536 looks; the next layer is
  submitted after the CPU writes it. It writes nothing a kernel computes with. A piece of 128 positions or more
  has it (for a piece's halves, of a piece that long). KEYHOLE_BUSY=0: not made.
- **A request's pictures known by their text** (`server/pictures.rs`, `TEXTS`): the hash of a picture's bytes
  (the picture's name in the context) is kept for the base64 texts the server decoded lately, so that a picture
  the server holds rows of is not decoded and hashed again with every request. KEYHOLE_PICTURE_TEXTS=0: every
  picture decoded and hashed again. And a JSON string's text is passed over eight bytes at a time where it was a
  byte at a time (`json.rs`, `plain`; KEYHOLE_JSON_WORDS=0: a byte at a time).

#### The reads, main against this build

Main `8b63c8f` and this build in turn in one rig job (this build, main, this build, main), the command above at
the full context's experts, the most likely token; ms a layer of the last piece, the piece alone on main and its
halves on this build:

| the last piece | build | a layer, ms | on the GPU's clock: up to the (first half's) picks | idle for the CPU's experts | the read, tok/s |
|---|---|---|---|---|---|
| 757 | main | 42.5 (GPU's clock) | 21.7 | 12.6 | 801.58 |
| | this build | **30.4** (29.3) | 5.7 | 8.4 | 815.03 |
| 331 | main | 24.8 (GPU's clock) | 9.67 | 9.03 | 783.11 |
| | this build | **16.2** (15.4) | 2.59 | 4.17 | 850.31 |

The piece of 757 read in 1.22 s for some 1.70, the piece of 331 in 0.65 for some 0.99: 28% and 35% less. The
tok/s are of the whole prompt, of which the four pairs before the last piece are 8,192 tokens. Each part, from
builds made on the way (each beside main in a job of its own, not side by side with the table): the halves alone,
the piece of 757 at 37.1 ms a layer (its first half 10.3 ms up to its picks) for main's 42.1 in that job, the piece
of 331 at 18.6 for 21.0; with the card kept busy in the CPU's wait, the piece of 757 at 30.8; kept busy also
between a layer's picks and its experts and for pieces of every length (the negative result in
`docs/negative-results.md`), 31.4 and 17.4. The table, the verdict, the session and the gates below are of the
build before one last part (`bd0aad0`): the second half copying the first's packed scratch. Against that build,
the piece of 757 in turn in one job: 29.9 and 29.4 ms a layer for 30.2 and 30.6; in another, 32.5 for 32.9.

**A request's pictures** (`kbench pictures 9 assets/screenshots/chat.png assets/screenshots/models.png assets/screenshots/start.png`: nine pictures in
a conversation of the Messages API, each its own base64 text, a body of 4.33 MB; the best of three, ms):

| | the body parsed | its pictures looked at | the two |
|---|---|---|---|
| as before (`KEYHOLE_JSON_WORDS=0 KEYHOLE_PICTURE_TEXTS=0`) | 4.51 | 22.39 | 26.90 |
| this build | 1.65 | 0.71 | **2.36** |

A megabyte of this repository's sources as a conversation (`kbench request MODEL engine/src/qwen4 1`) parses in
1.5 ms for main's 1.6: text has escapes every line, base64 none. A session's screenshots are larger than these
three (287 to 436 KB of PNG each), so its requests should gain more; not measured in a session.

At the default load (a context of 65,536, 5,357 experts in VRAM) the lone piece of 757 is the GPU's: 19.9 ms a
layer on main's GPU clock, 20.1 as halves (19.3 on its clock); the read 1,015.73 and 1,016.11 tok/s.

**The round's verdict** (`verdict.sh`: the session-like prompt of 10,000 tokens in pairs of 1,024, the kept drawn
reply of 600 tokens followed; the full load main first, the default load this build first):

| load | build | read, tok/s | written, tok/s | ms a pass of 1, 2, 3, 4 positions |
|---|---|---|---|---|
| full (1,899 experts) | main | 843.15 | 87.05 | 13.2, 18.5, 22.9, 25.3 |
| | this build | 853.80 | 89.76 | 12.9, 18.0, 21.3, 24.2 |
| default (5,357) | this build | 1,027.65 | 107.03 | 11.2, 14.7, 17.2, 18.8 |
| | main | 1,028.74 | 106.53 | 11.2, 15.0, 17.3, 18.3 |

A prompt read in pairs of 1,024 hardly moves: no piece of it goes alone, and at the full load its pairs wait for
the CPU's experts, not for the card. The written path is not changed; the 3% written at the full load came with
main run first, which is sometimes slower.

**The scripted session** (`lab/session.py session`, eight requests of Claude Code's shape at temperature 0, with
`KEYHOLE_TIMES=1 KEYHOLE_KV16=1` and `--ctx 262144 --vram-gb 3.361`; main, then this build, in one rig job): the
same 1,054 tokens written; reading 7.8 s for 8.2. Its first request (1,241 tokens from position 0: a piece of
1,024 that trades, now halves, then 9 and 208) 2.59 s for 2.82, its third (a lone piece of 630) 1.32 for 1.59;
its second (a pair of 1,024 and a piece of 55) 2.89 for 2.75; the five short ones the same within 0.01 s. Writing
took 10.4 s for 9.7, of which 0.28 s in the second request's 61 tokens; one run each, and the written path is the
same code (the verdict above writes alike), so that is the spread of one run, not checked further.

#### Exactness

Every position is computed where the piece alone computes it, in the same order, and RAM and VRAM end as the
piece alone leaves them; the card kept busy writes nothing a kernel reads. Checked: the prompts above read with 20
tokens written, the most likely token, kept with `--save`, at the full context's experts (1,899 in VRAM in both):
the same bytes on main and on this build, 19,901,488 bytes (md5 `1863e9ace72e344d644b4b9fe8fb9016`) after the lone
piece of 757 (a long piece: by expert, with the scratch) and 19,899,784 (`f8297214849ae705b8bcbae6a6101d7a`) after
the piece of 331 (by position), with the halves alone and again with the card kept busy. And a piece of each
kind at the gate prompt's size, with no recorded hash but main's to match: `verify ... --vram-gb 9 --batch 46
--trades 0 --long 1 --scratch-from 1` (every piece of 46 trading, by expert, RAM's experts through the scratch
from one position on; now as halves of 23) gives `1109b5a92c62cd3e` on the 4-bit-experts file and
`e662763a2ace3a7e` on Flash-Next on main and on this build, every pick the lab's in all four; Flash-Next's RAM
does not hold every expert (14.7 picks a token from the drive). With the last part (the second half copying the
first's packed scratch): the same 19,901,488 bytes after the piece of 757, `1109b5a92c62cd3e`, `e662763a2ace3a7e`,
and Flash-Next's `--batch 46 --trades 0` `af0aea7703ac6ea4`.
The gates on this build (`results/README.md`, "The gates"), each its recorded
hash and every pick the lab's: the two whose pieces trade, now as halves, `verify $MQ4E ... --vram-gb 9 --batch 46
--trades 0` `401d9f82e94733f6` (234 experts moved into VRAM) and Flash-Next's `--batch 46 --trades 0`
`af0aea7703ac6ea4` (939 moved); Flash-Next with experts moving `17824bbef4fa73ec`; the 8-bit file
`c01cb1a95f03ab1d` a token at a time, with `--batch 4` and `--batch 46`, its head's cache `eed15236e4922751`; the
4-bit-experts file `7b1ae35bde8da98a` (also `--batch 46`); UD-IQ4_XS `ccedd55e2892fec9` (also `--batch 46`), by
expert `891f4e9347a00485`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_XL by expert `c09200d20c5c058d`; UD-Q4_K_M `60a33d67c58763ac`
(also `--batch 46`), with experts moving `1473da52e9df4fdb`, by expert `df8e07a8ebf5956c`; UD-Q4_K_XL
`381635b3faf68f69` and UD-Q5_K_XL `5cf04e8ebdc5db2d` (both also `--batch 46`). `cargo test`: 174 passed (one more:
`plain_stops_where_the_bytes_do`, the JSON scan's stops against every special byte at every place).

#### Not checked

- A served session in the app with this build; the sessions' reads above were replayed by their kinds of
  piece, not served again. Pictures larger than the README's screenshots in `kbench pictures`.
- Flash-Next's speed: a piece of its that trades goes as halves too (its gate with every piece trading holds), and
  its CPU part may wait for the drive, where the card kept busy stops after 65,536 looks of the word.
- The K-quant files' lone pieces (their gates with `--batch 46` hold; no read was timed).
- A read of 1,536 to 2,048 tokens still goes as a pair of a piece of 1,024 and the rest, each trading by its own
  counts, as before; of 1,025 to 1,535, as a lone piece of 1,024 and the rest, now each as its halves.

### The scratch's RAM taken when a read first needs it (2026-12-07)

"The scratch's experts from RAM without the CPU's packing" (above) had the GPU take the store's RAM at the load:
some 4 s more of every load with `KEYHOLE_SCRATCH_RAM=1`, also of a session that never reads a long prompt where
VRAM holds few experts, and 198 MB of VRAM's spare from the start. Now nothing is taken at the load, and no VRAM
set aside. Still off unless `KEYHOLE_SCRATCH_RAM=1`; off, nothing of it runs.

What was built (`engine/src/qwen4/direct.rs` `Direct::begin`, `adopt`, `Qwen4::scratch_take`; `store.rs` `Holder`;
`batch.rs` `pieces_begin`):

- **Begun by a read.** Before each piece, or pair of pieces, of a read, once VRAM is made room in: the first piece
  of 512 positions or more that meets VRAM holding less than a third of the experts makes the copy engine's two
  rooms (198 MB of VRAM) and starts a thread that has the driver take the store's RAM, 13.9 GB in 13 pieces of a
  GiB, one after the other. The read packs the scratch as before meanwhile. Before each later piece the thread is
  looked at, never waited for; once it is done, the pieces after it take the scratch's experts from RAM. Only
  there, so that a piece's layers, and both halves of a pair, all go one way. A session that never meets the
  condition takes nothing: at the default load (5,356 experts in VRAM) not until the context's keys leave VRAM
  fewer than 3,413 experts.
- **The store's lock moves with each piece**: let go of just before the driver takes it, taken again for a piece
  the driver refuses, which ends the taking (`Holder::holds`, what `Store::driver_holds` was). Only the working
  set's least moves with it, not its most (below).
- A model dropped while the thread runs stops it after its piece and gives back what it took.

What was found on the way, at the full load (262,144 positions, 16-bit keys, `--vram-gb 3.361`: 1,899 experts in
VRAM), the chat prompt with 20 tokens written (the most likely token), every row of a block in one rig job, each
variant a build made for the measurement and not kept:

| what | read, tok/s | without the switch, same job |
|---|---|---|
| the working set's most lowered with its least, as at the load | 859.22; 838.73 | 896.06; 895.64 |
| the same, the thread at the lowest priority (-15) | 843.92 | 896.06 |
| the most where the store set it | 892.91 (taken in 7.28 s) | 895.64 |
| the most kept, the rooms made at the load | 941.95 (taken in 4.80 s) | 917.38 |
| the most kept, the rooms made at the load, pieces of 256 MiB each followed by a rest as long as it took | 905.59 (not done within the read) | 917.38 |

Lowered with the least, the most had Windows take the process's other pages from its working set as each piece
lowered it: the CPU's experts took 1 to 7 ms a piece-layer more while the thread ran. Without the lock moved at all
(the driver and the lock both holding the RAM), the read failed after its first pair: "Not enough memory left" in
`Queue::submit`, as the measurement of 2026-11-30 had found at the load. Paced, the cost was spread thinner but
not smaller: pieces of 256 MiB with rests made the pairs 0.01 to 0.05 s longer each for the whole read and did not
end within it; nor within a read of 20,000 tokens (the chat prompt twice), where, the rooms made as the taking
began, the read was 867.15 and 863.35 tok/s for main's 897.87 in the same job, its pairs 2.18 to 2.46 s for 2.15
to 2.22 all through, and no faster pair after. A thread that only waited 7.3 s, the rooms made and nothing taken: the pairs as without the switch but the first,
0.40 s longer, in that executable's first run, where the driver compiles anew (not repeated). The process's VRAM
grew 179 to 200 MB during each read, also where nothing was taken: not the driver's tables of RAM's pages.

#### The speed

As built (the most kept, pieces of a GiB one after the other, the rooms made as the taking begins), against main
`2442db6` (the same engine code without this change) from the same folder, in one rig job, the full load, a
prompt of 20,000 tokens (the chat prompt twice), one token written (`--tokens 1`):

| build | read, tok/s | s a pair of pieces of 1,024, in order |
|---|---|---|
| main, without the switch | 899.68 | 2.45 2.15 2.20 2.22 2.17 2.24 2.25 2.23 2.24 1.92 |
| main with the switch (the RAM taken at the load, 14.7 s) | 974.11 | 2.37 2.00 2.02 2.04 2.03 2.04 2.03 2.04 2.04 1.77 |
| this build with the switch (loaded in 10.7 s) | 945.79 | **2.60 2.24** 2.04 2.08 2.03 2.05 2.07 2.04 2.05 1.80 |

The thread took 13.9 GB in 13 pieces in 4.88 s, from the read's position 0; the copy path from position 4,096.
The eight pairs after it took 16.16 s, for 16.01 with the RAM taken at the load (0.9% more) and 17.47 without the
switch (7.5% less). The two pairs beside the thread took 4.84 s for main's 4.60: **5.2% longer**, so a read beside
the taking is slower than main's, not as fast; the read as a whole was 5.1% faster than main's. With the chat
prompt alone (10,000 tokens, `--tokens 20 --save`, that executable's first run), 922.73 tok/s for main's 899.85.

The load, three each in turn in one rig job (a prompt of 16 tokens, after a first run had compiled the kernels):
loaded in 10.8, 10.8 and 10.8 s with the switch, for main's 10.9, 10.8 and 10.8 without it ("until the shared
buffers are sized" 7.06 s for 7.03 to 7.04); main with the switch 14.9 s (11.10).

The bits: with `--tokens 20 --save` at the full load (the copy path from position 4,096 of the chat prompt), the
same 19,905,692 bytes (MD5 `dada4b5741d0965d2893ca48e996d45c`) from main `2442db6` without the switch and from this
build with it and without it.

Following the kept drawn reply of the chat prompt (600 tokens written, `--follow`; the command of "A round on
reading and writing" with `KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`), in one rig job: main without the switch
read 899.28 tok/s and wrote 95.92; this build with it read 898.52 and wrote 94.96 (the thread done in 5.14 s, the
copy path from position 4,096); main with it (taken at the load) read 968.16 and wrote 95.69. Again, this build
first and last in one rig job: read 923.43 and 921.12 (the thread done in 4.89 and 4.94 s) for main's 899.92,
wrote 96.29 and 96.02 for main's 96.29. A read of 10,000 tokens with the taking in it is as fast as main's to 2.6%
faster (what its last three pairs gain, less what its first two lose), not as fast as with the RAM taken at the
load; the reply after it is written as fast as main's.

**The gates** on this build (the switch off, as they run): iq4 (the 4-bit-experts file `7b1ae35bde8da98a`, also
`--batch 46`; UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`), long (UD-Q4_K_XL by expert
`c09200d20c5c058d`, UD-IQ4_XS by expert `891f4e9347a00485` and `--batch 46`, the 4-bit-experts file `--trades 0`
`401d9f82e94733f6`), late (UD-Q4_K_M `1473da52e9df4fdb` twice, the 4-bit-experts file `8186ed5c33755dce` twice),
q4km (`60a33d67c58763ac`, also `--batch 46`, moving `1473da52e9df4fdb`, by expert `df8e07a8ebf5956c`): all 16
print their recorded hashes, every pick the same. `cargo test`: 175 passed, 0 failed.

#### What would still argue against turning it on

- **The read beside the taking is slower than main's**, once a session: its pairs 4 to 5% longer for the 5 to
  7 s the thread runs (0.24 s in the read above). A read that ends before the thread does is that much slower than
  main's, and so is the reply written beside the rest of it: the first 2,048 tokens of the chat prompt with 300
  tokens written (the most likely token; the same tokens in every run), A B A B in one rig job, read at 801.73 and
  799.60 tok/s for main's 837.48 and 838.35 and wrote 98.15 and 98.81 for 103.80 and 104.06 (5.3% less; a pass of
  one position 13.2 and 13.3 ms for 12.7). The pieces after the thread gain some 7%. Taken more slowly, it cost as
  much or more, spread over longer (above). Nor is it the processor's time: in another such job (a build made for
  the measurement), the thread at the lowest priority read 809.96 tok/s, in Windows' background mode 791.77, held
  to one hardware thread 789.09, as built 764.79 and 759.63, for main's 838.76; every one wrote 97.46 to 98.24 for
  main's 103.55.
- **The lock's moves bear weight.** Without them a submission failed for want of memory; if Windows refuses a
  move, the taking stops there and says so, and the store goes on as it is. Measured on this PC's driver only.
- **198 MB of VRAM's spare** go to the copy engine's rooms from the taking on (KEYHOLE_SPARE_GB is that much
  smaller), and 13.9 GB of the store's RAM are the driver's for the rest of the session.

#### Not checked

- A served session; the default load reaching the condition as a long context's keys leave VRAM (the taking then
  begins in the middle of a session);
  Flash-Next and the files other than the 4-bit-experts one (they take nothing, as before); VRAM holding between a
  third and a half of the experts. No control was run.

#### On by default

Turned on on 2026-12-07 (`KEYHOLE_SCRATCH_RAM=0` turns it off): what it costs comes once a session, in the first
long read at such a load, and what it gains comes in every long read after it. Checked on the merged build, in one
rig job at the full load (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`, the chat prompt, `--tokens 20 --save`,
the most likely token): without the variable the thread took the RAM from the read's position 0 and the read went
at 908.86 tok/s; with `KEYHOLE_SCRATCH_RAM=0`, 890.97; both kept the same 19,905,692 bytes, MD5
`dada4b5741d0965d2893ca48e996d45c`, as above. The 36 gates on the same build print their recorded hashes, every
pick the same (the 4-bit-experts file's gates at `--vram-gb 9` hold more than a third of the experts in VRAM, so
they reach the load's part of it and not the taking). `cargo test`: 175 passed, 0 failed. Still not checked: a
served session.

## unsloth's GGUF files of Qwen4-35B-A3B on the engine: the gate, the distance from the 8-bit file, the speeds

### The CPU's K-quant experts over their columns in tiles (2026-12-08)

With `main` at `13057a4`. Two changes to the CPU's K-quant and IQ4_XS kernel (`engine/src/kquants.rs`), each
keeping every product's bits:

- **Tiles.** A product of five vectors or more on rows of 2,048 columns or more (the experts' gate and up)
  goes as the IQ4_NL kernel's does since "The CPU's product of an expert over its columns in tiles"
  (`results/reading.md`): for a group of rows (the task's 32), for each tile of the columns (12 KB of the
  vectors: two blocks of 256 at six vectors), each block of each row decoded once for up to six vectors, two
  rows side by side on AVX-512 and one on AVX2, each row and vector's 16 partial sums kept from tile to tile
  (`tiled`, `tiled8`, `Tiles`). A partial sum takes its products in the same order through the same
  operations as before, so every result has the kernel's bits (the unit test `tiles_give_the_kernel_s_bits`:
  37 rows of 8 blocks, groups of 1 to 32, tiles of 1 to 8 blocks, 1 to 8 vectors a decode, every packing, both
  paths). The vectors go in runs of sizes that differ by one at most (32 vectors: four runs of 5 and two of
  6). The group's rows are as many streams of RAM, which the processor's prefetching does not follow, so each
  step asks for the bytes the same step of the next tile or group reads. `KEYHOLE_TILES=0` takes the kernel
  as before (it turns the IQ4_NL tiles off too).
- **The factors of a block in one vector.** IQ4_XS's eight sub-block factors on AVX-512, and every packing's
  on the AVX2 path, were computed a sub-block at a time in plain Rust; they are now eight lanes at once, the
  same integers times the same d, so the same values (`head`, `head8`).

**Sized in a core's cache** (`kbench kqtiles FILE gate PLAN... n=COUNTS`: the first layer of each packing's
gate, a task's 32 rows, or the down's 128 rows; ns a block of 256 weights and vector, the best of 3 runs, on
one core's first thread / each of both of its threads; every plan checked for the kernel's bits; plans as
vectors a decode x rows side by side, rows a group, KB of the vectors a tile; this sizing took runs of six and
what was left, where the build balances the runs):

| matrix, vectors | as before | 4x2, 32, 8 KB | 6x2, 32, 12 KB (built) |
|---|---|---|---|
| Q4_K gate, 4 | 5.35 / 12.29 | 5.26 / 10.58 | 5.33 / 10.58 |
| 6 | 7.88 / 18.40 | 5.87 / 11.68 | 4.67 / 9.56 |
| 8 | 8.37 / 22.19 | 5.27 / 10.85 | 5.46 / 11.39 |
| 32 | 7.37 / 17.03 | 5.17 / 10.16 | 4.87 / 9.44 |
| Q5_K gate, 4 | 5.95 / 12.44 | 6.85 / 13.29 | 6.74 / 13.20 |
| 6 | 7.66 / 23.05 | 7.80 / 16.24 | 5.44 / 12.35 |
| 32 | 8.48 / 21.47 | 6.78 / 14.46 | 5.48 / 12.57 |
| IQ4_XS gate, 4 | 5.66 / 12.75 | 5.34 / 11.20 | 5.34 / 10.83 |
| 6 | 7.38 / 17.73 | 5.97 / 12.38 | 4.85 / 10.26 |
| 32 | 7.05 / 14.33 | 5.28 / 11.12 | 4.90 / 10.20 |

A round before it, 8 vectors a decode at 8 vectors: one row at a time 6.3 to 11.0 ns (both threads 16.5 to
20.0), two rows side by side 5.2 to 6.0 (11.4 to 15.0); tiles of 16 or 24 KB within 4% of 8 or 12 KB's. On the
down's rows (512 columns, 16 KB of 8 vectors) the kernel as before was faster for Q4_K and Q6_K and slower for
Q5_K: at 32 vectors Q4_K 4.88 / 8.65 for 5.19 / 10.12 in tiles, Q6_K 5.07 / 9.63 for 5.64 / 11.10, Q5_K 6.06 /
13.01 for 5.67 / 11.66; the down keeps it. Q5_K's gate with four vectors was faster as before (above), so the tiles begin at five. On
the AVX2 path (`KEYHOLE_SIMD=avx2`, one row at a time, 6 vectors a decode, 32 rows, 12 KB): Q4_K's gate at 32
vectors 8.70 / 18.01 for 10.38 / 27.39, at 8 7.84 / 16.97 for 9.21 / 27.57; Q5_K's 7.80 / 16.24 for 9.43 /
22.09 and 8.60 / 18.65 for 9.65 / 28.51.

The factors in one vector, one input (the same command, the kernel as before against with the change, in
turn, twice): IQ4_XS's gate 10.13 / 19.14 and 10.14 / 19.21 ns for 12.83 / 26.16 and 12.48 / 25.40, two inputs
6.54 / 12.34 for 7.29 / 14.33; Q4_K's (whose factors were already a vector) as before. On the AVX2 path, one
input, each of both threads: IQ4_XS's gate 29.0 and 29.4 for 31.6 and 31.3, Q4_K's gate 29.3 and 30.5 for 35.2
and 36.2, Q4_K's down 28.9 and 29.0 for 30.9 and 31.5, Q5_K's down 35.0 for 39.7 and 38.7, Q5_K's gate 35.1
and 35.2 for 38.1 and 37.6, Q6_K's down 35.4 and 35.2 for 36.1 and 35.8; Q4_K's down with two inputs 16.8 and
16.7 for 24.8 and 22.4.

**From RAM** (`kbench kq $MUX 3 250 32`: UD-IQ4_XS's experts in 3 GB of locked RAM, calls of 1 to 10 experts
of 32 inputs each, as a prompt's piece gives the CPU's experts; `KEYHOLE_TILES=0` and the tiles in turn, twice;
a plain read of an expert 25.6 us): an expert 362 to 364 us and 328 to 342 as before, 298 to 327 and 260 to 267
in tiles; a call of 10, 3,696 to 3,724 us and 3,458 to 3,522 for 3,052 to 3,415 and 2,727 to 2,740.

**In the engine, like for like.** `13057a4` against the build (`79d4e7b`: the tiles, from four vectors; `2a0c759`: and the
factors; `9af60b8`: the tiles from five), both executables in one folder, in turn in one rig job a row, each run following the kept drawn
reply of 600 tokens to the session-like prompt of 10,000 (kept by the new build's run with `--save`), the
command of "A round on reading and writing" (`results/writing.md`) with `KEYHOLE_WARM=share`:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_WARM=share \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --batch 1024 --head $HEAD4Q \
  --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin --ctx 65536 --ram-gb 16     # the word's load
# a full context's: KEYHOLE_KV16=1 ... --ctx 262144 --vram-gb 3.787 --ram-gb 16 (UD-IQ4_XS), --vram-gb 3.78 --ram-gb 21 (UD-Q4_K_XL)
```

| file, load | pair (first, then second) | read, tok/s | written, tok/s | the CPU's experts, ms a piece's layer |
|---|---|---|---|---|
| UD-Q4_K_XL, a full context's (1,642 experts in VRAM) | `13057a4`, `79d4e7b` | 732.60 → **812.08** | 102.24, 102.01 | 23.1, 18.4 |
| | `79d4e7b`, `13057a4` | 728.24 → **800.54** | 101.50, 100.61 | 23.3, 19.1 |
| | `9af60b8`, `13057a4` | 719.69 → **788.03** | 97.38, 97.27 | 23.7, 19.7 |
| | `13057a4`, `9af60b8` | 708.59 → **790.29** | 97.00, 94.13 (below) | 24.2, 19.7 |
| UD-IQ4_XS, a full context's (2,222) | `13057a4`, `79d4e7b` | 839.38 → 850.82 | 104.65, 104.57 | 20.9, 17.0 |
| | `79d4e7b`, `13057a4` | 832.69 → 846.76 | 104.02, 104.60 | 20.8, 16.9 |
| | `13057a4`, `9af60b8` | 831.71 → 847.50 | 103.79 → **105.08** | 21.2, 16.2 |
| | `9af60b8`, `13057a4` | 832.41 → 850.45 | 103.71 → **106.04** | 20.9, 16.2 |
| UD-Q4_K_XL, the word's (4,693) | `79d4e7b`, `13057a4` | 932.09 → 968.74 | 146.40, 145.67 | 15.9, 12.5 |
| | `13057a4`, `79d4e7b` | 967.98 → 968.76 | 147.64, 148.22 | 14.2, 12.2 |
| | `9af60b8`, `13057a4` | 963.73 → 971.27 | 149.89, 147.96 | 13.9, 11.8 |
| UD-IQ4_XS, the word's (5,919) | `13057a4`, `79d4e7b` | 875.23 → 873.11 | 126.59, 126.15 | 8.8, 7.9 |
| | `13057a4`, `9af60b8` | 873.87 → 873.30 | 126.23, 126.28 | 8.9, 7.7 |

(Each row: the build before, then the build after, whatever order they ran in.)

- **The read** where VRAM holds few experts: UD-Q4_K_XL 9.5 to 11.5% faster, its CPU experts 17 to 20% shorter a
  piece's layer, which is what a pair's layer waited for (68 to 70 ms for 61 to 63); UD-IQ4_XS 1.4 to 2.2% faster,
  its CPU experts 19 to 24% shorter, its layers waiting mostly for the GPU (a pair's layer 58.4 to 58.7 ms for 59.2
  to 59.7). At the word's load the GPU is what a read waits for, and it moved by −0.2 to +3.9%.
- **The written reply**: on UD-IQ4_XS, 1.2 and 2.2% faster with the factors (its CPU's call of one expert in a
  run of one position 44.8 and 43.6 us for 49.2 and 48.5; the factors alone, `79d4e7b` against `2a0c759` in a
  sitting of their own, 101.36 → 102.31 and 101.24 → 101.69); on UD-Q4_K_XL, whose one-input kernel did not change, the same within the runs'
  spread: −0.1 to −1.3% and +0.4%, −0.4% on average over six pairs. The fourth pair's second run had its written
  passes' CPU experts 70% slower (a call of one expert 100.6 us for 58.8) and is left out of that average; the
  kernel's one-input calls through `kbench kq FILE 1 250 1` on UD-Q4_K_XL, the two builds in turn twice, gave the
  same: its Q4_K and Q5_K experts (1.90 MB) 27.2 to 30.0 us an expert for 27.6 to 30.0, a call of one 44.2 to
  52.4 for 43.6 to 50.4.
- **The AVX2 path** (`KEYHOLE_SIMD=avx2`, the read below): UD-Q4_K_XL at a full context's load read 649.73
  tok/s for 569.72, its CPU experts 27.1 ms a piece's layer for 33.0.

**The bits.** The 10,000-token read with its moves and 20 tokens of the most likely token, every token's output
kept (`--save`, `--tokens 20`, a full context's load, the experts pinned by `--vram-gb`): UD-Q4_K_XL the same
19,905,692 bytes (md5 `a46a8baa0224bdf750bac74f8ad11ff1`) on `13057a4` with AVX-512 and with AVX2, `79d4e7b` both,
`2a0c759` both and `9af60b8`; UD-IQ4_XS the same (`1e5fc8bee8eb10ef08180037b3890aee`) on `13057a4`, `79d4e7b`
both and `2a0c759` both. The gates (`--vram-gb 9 --still`, all 1,840 picks the lab's in each): on `79d4e7b` UD-Q4_K_M
`60a33d67c58763ac` a step and `--batch 46`, with experts moving `1473da52e9df4fdb`, by expert `df8e07a8ebf5956c`;
UD-IQ4_XS `ccedd55e2892fec9` both, by expert `891f4e9347a00485`; UD-Q5_K_M `bca5f6ec7b18dfa3` both; UD-Q4_K_XL
`381635b3faf68f69` both, by expert `c09200d20c5c058d`; UD-Q5_K_XL `5cf04e8ebdc5db2d` as a batch; UD-Q6_K_XL
`0327825f23a1ce3d`; and with `KEYHOLE_SIMD=avx2` UD-Q4_K_M, UD-Q5_K_M, UD-IQ4_XS and UD-Q6_K_XL a step and as a
batch, UD-Q5_K_XL and UD-Q4_K_XL as a batch, each its hash. On `2a0c759` UD-IQ4_XS a step, as a batch and by
expert, UD-Q4_K_M a step, as a batch and moving, UD-Q4_K_XL and UD-Q5_K_M as a batch, UD-Q6_K_XL a step, and the
ten with AVX2 again; on `9af60b8` UD-Q4_K_M, UD-IQ4_XS, UD-Q5_K_M and UD-Q4_K_XL as a batch, UD-IQ4_XS and
UD-Q6_K_XL as a batch with AVX2, and `check` on UD-Q4_K_M's layers 5, 20 and 35 on both paths, 7.15e-7, 7.71e-7
and 7.86e-7 of the largest output from the lab's: every hash as recorded. `cargo test`: 176 passed (with
`KEYHOLE_SIMD=avx2` too); the `kquant` tests with each fixture, 14 passed, "the same bits". The other models'
files do not reach this kernel; their gates were not run.

#### The CPU's call of one K-quant expert, again

"The CPU's call of one K-quant expert" above found a call of one 30 to 40% dearer than IQ4_NL's for 4 to 7% more
bytes, comparing `kbench kq` on UD-Q4_K_M with `kbench experts` on the IQ4_NL-experts file. With one benchmark
for both, the engine's own call through its store (`kbench experts FILE 3 250 1`, one input, in turn in one job,
on `79d4e7b`): a call of one expert 36.6 to 41.6 us on the IQ4_NL-experts file (1.77 MB), 40.5 to 47.8 on
UD-IQ4_XS (1.70 MB), 44.8 to 48.1 on UD-Q4_K_M (1.84 to 2.30 MB by layer): 22, 25 and 24 us a MB. `kbench kq` and
`kbench experts` give the same call on the same file (UD-IQ4_XS, two runs each: 38.4 to 44.9 but for one call
of 63.3, and 38.7 to 45.4); on UD-Q4_K_M `kbench kq` gave 42.3 to 49.4, 46.6 to 53.4 and 55.3 to 58.4 us by its
three groups (1.84, 1.90 and 2.30 MB), 25 to 26 us a MB. So the excess is some 10 to 18% a byte, not 30 to 40%,
and it follows the decode's speed: with the slower AVX2 path forced, UD-IQ4_XS's call of one took 49.0 to 59.9 us
for AVX-512's 40.6 to 47.8 (an expert in a call 30 to 37 us for 25 to 29), where IQ4_NL's moved less (39.3 to
53.1, an expert 24 to 31). A
call of one is not at RAM's rate all through (the threads start, wait for the gate and up, and end apart), and
there a thread's decoding is what it takes. With IQ4_XS's factors in one vector its call of one fell from 41.8 to
48.1 us to 37.5 to 42.7 (the two builds in turn, twice), IQ4_NL's 38.8 to 40.9 in the same job. Q4_K's, Q5_K's
and Q6_K's decoding of one input stayed as it was (in the cache, each of both threads of a core, ns a block:
Q4_K's gate 23.4, Q5_K's down 33.3, Q6_K's down 32.0, IQ4_XS's gate now 19.1 to 20.1), and so does the rest of
the gap on those packings. Two ways to shorten it did not
(`docs/negative-results.md`): other sizes of a call's tasks, and widening the codes within each 128-bit lane.

## What a coding client asks of the engine

### What a served request costs outside its read and its reply (2026-12-10)

A session of Claude Code or of the app is 50 to 150 requests, most of them a tool's result of a few hundred tokens
followed by a short reply. A straight line through such a session's reads (seconds = a + b × tokens) puts a near
0.15 s, which would be some 10 to 25 s of a session that no part of the log names. This section finds what that
part is made of. In short: it is not a cost a request pays once. A read of a few hundred tokens or fewer goes
through the model at half the rate of a long one, and a line through both bends upward. Outside the model's pieces
and passes a request costs the server 2 to 3 ms; the first reads after a start paid 63 ms more in all (the
checkpoints' memory), which is now made before the first request.

**Real sessions.** Three of seven sessions served through the app on 2026-12-10, all at a context of 262,144 with
16-bit keys and the old keys in RAM past 81,920 (`KEYHOLE_KVRAM`): the 4-bit-experts file (92 reads after the
first) and UD-Q6_K_XL (153 and 49). Their logs' counts and seconds only, `python -I lab/logreads.py --sizes LOG`:

| | 4-bit experts | UD-Q6_K_XL | UD-Q6_K_XL |
|---|---|---|---|
| reads of 9 to 31 tokens (a piece alone) | 7: 19 tokens in 0.049 s a read | 19: 24 in 0.103 s | 5: 24 in 0.092 s |
| reads of 32 to 2,048 (a pair of pieces or of a piece's halves) | 57: 564 in 0.708 s, 796 tok/s | 111: 497 in 0.879 s, 565 tok/s | 33: 476 in 0.739 s, 643 tok/s |
| longer reads | 28: 1,053 tok/s | 23: 835 tok/s | 11: 883 tok/s |
| a line through the reads of up to 2,048 tokens | 0.123 s + 1.02 ms a token | 0.177 s + 1.38 ms | 0.147 s + 1.22 ms |
| a line through the reads of up to 512 tokens | 0.015 s + 1.58 ms a token | 0.040 s + 2.31 ms | 0.030 s + 2.04 ms |
| a read less its one pair (median, mean) | 0.010, 0.013 s | 0.010, 0.013 s | 0.010, 0.018 s |
| the n-gram layer's rows waited for | 2.6% of the reading | 2.8% | 2.6% |
| the body parsed and the conversation rendered (mean) | 1.4 and 1.3 ms | 1.7 and 1.7 ms | 2.0 and 0.9 ms |

A line through the short reads alone starts at 15 to 40 ms, and its slope is 1.5 to 1.7 times a long read's: the
0.12 to 0.18 s of the longer line is the bend, not a cost. Outside its pieces of the model a read was some 10 ms
(the logs give a read's seconds to 0.01).

**A scripted session** (`lab/session.py session`: eight requests as Claude Code sends them, temperature 0, replies of
at most 384 tokens; UD-IQ4_XS as the word `qwen4-35b-iq4xs` serves it, a context of 32,768, 6,310 experts in VRAM),
the engine before this change with the new marks and the engine after it, then the engine of the commit before both,
in one rig job:

    KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 \
    KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 \
    python -I lab/session.py session $E OUT $MUX $C4/warm-wiki-1200.bin --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
    python -I lab/logreads.py --sizes OUT.server.log

With KEYHOLE_TIMES the server now ends each request's log with its parts ("msg_N: the request's parts, ms: the
server waiting for it, its body read, to its stream's first event, then to its read, the read, the reply, after its
last token") and each call of the model's read with its own ("the read's parts, ms: before its pieces (of it the
account of the reply before), its pieces, the head's runs, after them"). After this change, ms:

| request | tokens read | the server waiting | its body read | to the first event | the read: its pieces | the head's runs | the rest of the read | the reply | after the last token |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,241 | 0.7 | 10.6 | 0.8 | 1,478.5 | 5.7 | 1.2 | 421.1 | 0.2 |
| 2 | 2,103 | 0.6 | 10.4 | 1.3 | 1,951.0 | 10.4 | 8.1 | 215.5 | 0.2 |
| 3 | 630 | 0.7 | 23.7 | 0.8 | 758.0 | 3.1 | 2.3 | 1,889.0 | 0.2 |
| 4 | 28 | 1.6 | 16.9 | 0.4 | 60.9 | 0.5 | 1.6 | 1,323.8 | 0.2 |
| 5 | 28 | 1.6 | 17.1 | 0.5 | 59.5 | 0.4 | 1.6 | 310.3 | 0.2 |
| 6 | 153 | 0.8 | 16.1 | 0.5 | 282.0 | 0.8 | 2.2 | 759.6 | 0.3 |
| 7 | 28 | 1.2 | 0.1 | 0.4 | 56.5 | 0.3 | 2.5 | 485.9 | 0.2 |
| 8 | 15 | 1.1 | 12.6 | 0.5 | 36.4 | 0.2 | 1.2 | 469.8 | 0.2 |

"The rest of the read" is the read's time less its pieces and the head's runs: the account of the reply before (0.3
to 1.0 ms), the read's start (the second call of request 2 waited 6.8 ms there for the first call's work on the
GPU), and the first token's pick. So, request by request, the server's own part outside the model's pieces and
passes is 1.9 to 3.3 ms (the stream's first event, the rest of the read, after the last token), and the drafting
head's catch-up over what was read 0.2 ms for 15 tokens to 10 ms for 2,103. The body's 0 to 24 ms are the client's: a plain socket server, with no engine, waits as long for the same
client's bodies (`http.client`, whose connection with a time limit waits a tick of the system's clock after its
connect: median 15 to 20 ms over 20 requests), and 0.02 ms for a raw socket that sends at once.

**What was cut.** Before this change the read's part after its pieces was 7.6 to 17.4 ms in each of the first six
requests (66.7 ms in all; 0.1 ms in the 7th and 8th): `keep` made the memory of each of the first eight checkpoints
of the recurrent state (66 MB of RAM each, the GPU then copying the state into it) as a read ended. The server now
makes all eight before it serves (`Qwen4::checkpoints_ahead`, 530 MB in 34 and 56 ms in two starts, said with
KEYHOLE_TIMES as "the checkpoints' memory made"), and the part after the pieces came to 3.3 ms in all (2.9 in a
second job, on the final commit's engine). The same RAM as after eight prompt pieces, which every session above
passes; a server asked fewer prompts holds more than before. The replies: the same blocks in all three sessions,
in two runs before them and in the second job against the commit before (main's engine again), every request's text
and calls alike at temperature 0 (1,329 tokens written in each).

**What the rest is made of: the pieces themselves.** A short read's pieces, on the GPU's clock, ms a layer (the
lines with KEYHOLE_TIMES):

| a piece of | up to the picks | until the experts | the shared and VRAM experts | until the next layer | a layer | the piece, 40 layers |
|---|---|---|---|---|---|---|
| 15 positions | 0.35 | 0.12 | 0.33 | 0.07 | 0.87 | 36 ms |
| 28 | 0.53 to 0.54 | 0.12 to 0.13 | 0.54 to 0.56 | 0.07 to 0.16 | 1.31 to 1.37 | 57 to 61 ms |
| 153, as two halves of 76 and 77 (each half's layer, the other's work between) | 1.37 | 3.46 | 1.77 | 0.17 | 6.77 | 282 ms |
| 630, as a pair of 315, experts by expert | 4.9 | 8.9 (the other piece's work and the copies) | 0.2, then by expert 2.6 | 2.1 | 18.8 | 758 ms |

A line through the pieces of 15 to 153 positions is 9 ms + 1.78 ms a token. The 9 ms are the hand-offs, 0.19 to
0.28 ms a layer: the CPU reads the picks back and sends the experts' work, and the GPU waits for the CPU's sums of
its experts. The 1.78 ms a token are the GPU's work by position: up to the picks 18 to 23 µs a position a layer, and
the VRAM experts 20 to 23 µs, each position's eight read and computed apart, as a step computes them, so that a piece
gives a step's bits. A piece of 512 positions or more computes its experts by expert, 8.3 µs a position here (the
pair of 315), which is most of why a long read runs at twice the rate. So the fixed part of a short read is the
GPU's own floor for a piece computed by position, with some 9 ms of hand-offs on it.

**Priced, not built:**
- A short piece's VRAM experts by expert: built the same night for the K-quant files, with a step's bits
  ([archive/reading-history.md](archive/reading-history.md#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10)). The long piece's
  way had parted from a step at the gate only because a position's pairs fell into two rounds of its sum.
- The n-gram layer's rows, read from the drive for each new token (16 a token), were 2.6 to 2.8% of the real
  sessions' reading; a read of 630 tokens waited 51 ms for its 7,552 reads. They are asked for when a piece begins,
  a few ms after the request's body arrives, so asking earlier gains little; a cache of rows in RAM would gain what
  rows repeat from one request to the next, which was not measured.
- The 9 ms of hand-offs: 0.12 ms a layer for the picks and the experts' work is already a round trip through
  wgpu's mapping.

**Not checked:** a real client's body (Claude Code's and the app's own connections, which are not `http.client`'s);
Flash-Next's sessions (its server's start makes its checkpoints' 945 MB in 83.6 ms, after a load of 26.1 s,
`KEYHOLE_TIMES=1 $E serve $MFLASH $WARMQ --ctx 32768 --ram-gb 24`); a scripted session deep in a context;
the chat-completions API's requests, which print no line of parts.

## The GPU's part of a written token, kernel by kernel

### Built: a piece's attention by key head (`k::attend_group`)

A workgroup takes one position and one key head, with ATTEND's 256 threads: thread `lane` takes the
positions ATTEND's thread of the same lane takes, and does for each of the G query heads of the key
head (8 here, 12 at Flash-Next's shapes) what that thread did for its one: each score as ATT_SCORE's sum
of the 64 four-dim products, each key's four dims read once for the G heads and the queries from
workgroup memory, read there once by the workgroup; the maxima and the sums through FOLD's tree, the G
heads' trees side by side; the numerators and the values a chunk of 256 positions at a time, eight
values loaded and then each head's adds in ATTEND's order; each head's sums over the thread's classes,
then its output and its gate. A thread's scores are held in registers (9 a head at the file's budget),
where ATTEND kept them in workgroup memory, written and read by the same thread. At 8 query heads a key
head: 190 VGPRs, 29,696 bytes of workgroup memory, no scratch (ATTEND: 53 VGPRs, 15,872 bytes).

Bits (`kbench rewrites group`): every word of the output of ATTEND computing its own scores, at 16 and
24 query heads over 2 key heads, keys and values in 32 and in 16 bits (`KEYHOLE_KV16`), runs of 12 at
100 (every position), 64 at 1,990 and 40 at 2,040 (across the budget's edge), 300 at 8,000 and 9 at
9,100 (the indexer's blocks).

kbench, a piece of 1,024 at 8,192, up to its picks as the engine submits it (each pair of numbers two
runs in turn in one job):

| | ATTEND | by key head |
|---|---|---|
| the queries read from memory where they are used (4,608 loads a thread) | 823, 824 | 707, 705 |
| the queries read once into workgroup memory (kept) | 816.93, 820.18 | 662.37, 662.29 |
| the same at Flash-Next's shapes | 1,504.02, 1,509.86 | 1,194.43, 1,198.04 |

### Built: the halving by pairs of threads (`k::trade`)

At the halving's step of d (32, 16, ..., 1), threads l and l ^ d each keep half of the sums they hold
and give the other half to the other through workgroup memory, four to a load, and each adds what it is
given to what it kept: each add is the halving's (the sums of threads k and k + d, in either order),
and thread 2 s ends with (row, position) s. Each sum a thread keeps passes through an exclusive or with
a zero the compiler cannot see is zero, so that it cannot order a thread's chain of adds otherwise (the
halving in one thread's registers lost the bits for that reason, `spread`'s comment). The mixers' up
product (`kbench isa q8_batch_up` and `q8_batch_up_trade`): 129 instructions on workgroup memory to
24, 8,704 bytes to 4,096, 82 VGPRs both.

kbench qforms, a piece of 1,024 (us a matrix, each form checked for the step kernel's bits at every
position):

| product (runs a piece) | as built | by pairs everywhere | by pairs on rows of 512 or fewer (kept) |
|---|---|---|---|
| the mixers' up products, 8,192 × 256 (80) | 1,155 | 820 | **806** |
| the shared expert's down product, 2,048 × 512 (40) | 341 | 285 | **284** |
| the mixers' down products, 260 × 8,192 (80) | 552 | 592 | 545 |
| the linear layers' input, 12,352 × 2,048 (30) | 5,689 | 5,861 | 5,660 |
| the linear layers' output, 2,048 × 4,096 (30) | 2,005 | 2,126 | 2,007 |
| the attention's q, k, v, 9,216 × 2,048 (10) | 4,306 | 4,411 | 4,223 |
| the attention's output, 2,048 × 4,096 (10) | 2,014 | 2,137 | 2,009 |
| the shared expert's gate and up, 1,024 × 2,048 (40) | 444 | 502 | 432 |
| the piece's Q8_0 products, ms | 462.0 | 449.5 | **429.0** |

kbench engine, a piece at 8,192 up to its picks, `KEYHOLE_TRADE=0` and the kept form in turn: 1,024
positions 662.15 and 661.97 ms to 647.23 and 649.01; 300 positions 187.76 and 187.13 to 183.43 and
182.55.

## Kernels for Q4_K and Q6_K

### A read's kernels with several rows from each fetch (2026-12-17)

`engine/src/kquant_reads.rs`, off unless `KEYHOLE_READ_SHAPES` names shapes. An RTX 3090 (another PC's, `kbench card`)
fetches 468 G vec4 of input a second where the 32 threads of a subgroup fetch the same one, 437 where eight neighbours
share one, and 60 where each fetches 128 bytes from the next, as the 32 threads of a row do in this page's products: its
K-quants' product took 0.40, 0.76 and 1.50 T multiply-adds a second at 1, 2 and 4 rows a thread (`kbench kqmany`). A shape
is `THREADSxROWSxPOSITIONS`: threads a row, rows a thread computes from each fetch, positions (or pairs) it computes with
each weight; with `gGROUP` threads a workgroup (64), `/apart` (a row's threads beside each other; else the threads that
fetch the same), `/staged` (the input in workgroup memory first), `/ahead` (the next weights fetched early) and `/exp`
(codes made floats by an exponent).

`kbench reads MODEL [ROUNDS]` times some 25 to 35 shapes of each kind on the model's own tensors for pieces of 150, 512 and
1,024 positions, then the two fastest with their options, checks each for the bits of the kernel as built, and prints the
fastest set as `KEYHOLE_READ_SHAPES`. On the RX 7900 GRE with UD-IQ4_XS (4 rounds, 10 s, every shape the same bits), T
multiply-adds a second by length of piece:

| Kind | As built | Fastest | Its shape |
|---|---|---|---|
| Q5_K, rows of 2,048 | 4.84, 4.97, 4.90 | 4.90, 6.00, 6.10 | 1x1x16g128/ahead |
| Q6_K, rows of 256 | 1.17, 1.21, 1.20 | 6.90, 8.26, 8.35 | 1x2x16g128 |
| Q8_0, rows of 512 | 4.52, 5.02, 4.96 | 4.43, 5.19, 5.19 | 8x4x8 |
| Q8_0, rows of 2,048 | 4.74, 4.78, 4.89 | 5.56, 5.72, 5.74 | 16x4x8g128 |
| Q8_0, rows of 4,096 | 4.21, 4.19, 4.12 | 5.73, 6.08, 6.10 | 32x4x8g128/exp |
| Q8_0, rows of 8,192 | 3.53, 4.03, 4.13 | as built | |
| gate and up by expert, IQ4_XS | 1.54, 3.58, 4.29 | 2.78, 4.94, 5.40 | 8x4x4 |
| down by expert, Q4_K | 1.16, 3.39, 5.14 | 2.80, 5.69, 6.11 | 8x4x8/exp |

In the engine, with that value (tokens a second; the matrix units keep the dense products of pieces of 512 and more):

| Read | Without | With |
|---|---|---|
| 1,200 tokens in pieces of 300, without, with, with, without | 780.42, 753.13 | 963.21, 975.95 |
| 8,192 tokens, the same order | 1,392.47, 1,445.23 | 1,497.27, 1,424.81 |
| 1,354 tokens, `KEYHOLE_MMA=0`, one run each | 794.97 | 907.18 |
| 8,192 tokens, `KEYHOLE_MMA=0`, one run each | 1,153.76 | 1,404.28 |

The reads of 8,192 tokens with the units are inside their own spread; a pair by expert took 0.60 and 0.61 us there for 0.56
and 0.57, in pieces of 2,048.

**The bits.** UD-IQ4_XS's gate (`verify ... --vram-gb 9 --still --batch 46`) prints `ccedd55e2892fec9` without the switch,
with the value above (on the units and with `KEYHOLE_MMA=0`) and with two other sets of shapes, staged, apart and ahead among
them; the 200 tokens after reads of 1,354 and 8,192 tokens are the same without it (twice), with two sets, and with and
without the units.

**Not checked.** No shape here has run on an NVIDIA card. Shapes of more than 32 KB of workgroup memory do not run on the
RX 7900 GRE (the benchmark leaves them out, the engine refuses them with a message). Only UD-IQ4_XS's file was read with them.
`kbench mma wide`, the rate of int8 on matrix units of an inner size of 32, ran here at 16 alone: 47.8 T multiply-adds a
second, for 47.5 by `kbench mma rate`.

## A long read on the RX 9070 XT: the balance's prices and the scratch's room (2026-12-13)

### The change: `KEYHOLE_BALANCE_PRICES` (off unless set)

`KEYHOLE_BALANCE_PRICES=CPU_EXPERT,CPU_PAIR,GPU_PAIR[,UP[,LAID[,BESIDE]]]`, in ms, replaces the balance's
prices (and BALANCE_UP's, BALANCE_LAID's, BALANCE_BESIDE's) with the host's; the K-quant files' CPU
prices are still scaled by each layer's expert bytes against UD-IQ4_XS's. Unset, nothing changes: the
arithmetic of the choice is the old loop's, moved into `priced` and `balanced` so the tests can reach it.
With `KEYHOLE_TIMES` each piece now prints a line such as

```
  a pair's first piece of 2048, the balance at KEYHOLE_BALANCE_PRICES's prices, a layer: the CPU 18.1 ms for 106.4 experts of RAM, 1064 pairs; the GPU 21.7 ms meanwhile; the scratch 4.5 experts, 226 pairs; then VRAM's lent to the CPU 0.6 experts, 87 pairs
```

beside the measured "the CPU's experts ... computing and adding" of the line above it, which is what
the prices are fitted by: least squares of the measured ms on (experts, pairs) over a read's
piece-layers for the CPU, and the GPU's "VRAM experts by expert ... us a pair" and "up to the picks".
For this PC: `KEYHOLE_BALANCE_PRICES=0.04,0.0135,0.0008,0.0085`.

### On the reference PC, and the default since (2026-12-14)

The reference PC (RX 7900 GRE, Ryzen 7 7800X3D with AVX-512), UD-Q5_K_M as the app starts it at a context of
262,144 (`KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`, `--ram-gb 20`, the head), the first 20,000 tokens of the 50,000-token
text of [reading.md](#where-a-prompts-time-goes-and-what-could-halve-it) read from a fresh context, `KEYHOLE_TIMES=1`; each comparison one rig job, its
runs alternated:

- **Unset, nothing moves:** the chat prompt of 10,000 tokens and 250 tokens written (`--vram-gb 9.5`), the build
  before this change keeping its reply (`--save`) and runs following it (`--follow`): the build before again, 249 of
  249, KL 0.00e0; this change, 249 of 249, KL 0.00e0. `cargo test`: 233 passed, 0 failed.
- **The balance's line** for a pair's first piece of 1,024 past the first pairs: the CPU priced at 4.3 to 5.5 ms for
  70 to 72 experts of RAM, then 3.4 to 4.0 of VRAM's lent (385 to 505 pairs), the GPU at 12.8 ms; the CPU measured
  10.0 to 11.2 ms, the pair 34.5 ms a layer, the GPU's: the built-in prices fit this PC's CPU.
- **Prices:** the built-in ones 1,374.94 (the job's first run) and 1,339.09 tok/s; this document's
  (`0.04,0.0135,0.0008,0.0085`) 1,291.35 and 1,295.45, 4.7% slower: the scratch takes 10 to 16 of RAM's experts to a
  GPU that already sets the pace, and none are lent; the built-in ones with `UP` 0.0109, so that the GPU's prediction
  meets its 15 ms, 1,339.48 and 1,339.97: as the built-in ones.
- **The loan:** on this PC's AVX-512 kernels, lending 1,369.70 (the job's first) and 1,329.47, not lending
  (`KEYHOLE_VRAM_CPU=0`) 1,346.18 and 1,351.62: as fast either way. On the AVX2 kernels (`KEYHOLE_SIMD=avx2`), lending
  1,348.21 and 1,323.05, not lending 1,354.55 and 1,357.21: 1.5% faster without, the CPU's experts 9.0 to 11.1 ms a
  layer for 14.3 to 15.3.

So the default now follows the CPU: the CPU takes VRAM's experts in a long read only where its kernels run on AVX-512,
whose prices the balance has (`batch.rs`, `vram_to_cpu`; `KEYHOLE_VRAM_CPU=1` lends on AVX2 as well, `=0` never). On
this PC nothing changes; on the AVX2 kernels the balance's line says 0.0 of VRAM's experts lent in each of the 20
pieces, and 2.4 to 3.9 with `KEYHOLE_VRAM_CPU=1`. On this document's PC that is the 1,396 tok/s of lending off.
`KEYHOLE_BALANCE_PRICES` stays a choice for a PC's own prices. Not checked here: a PC that has AVX2 alone (this
PC's CPU on the AVX2 kernels stands in for one), and the reply after a long read.
