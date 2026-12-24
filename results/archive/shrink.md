# Smaller experts: what is free, and what fewer bits cost

Status: the engine no longer runs gpt-oss (gpt-oss-20b, gpt-oss-120b) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone.

**Status:** What a smaller expert costs, measured on gpt-oss-120b in the lab (2026-11-25), with the 3-bit form built in the engine behind `--small-ram` (last section). What 3 bits cost the answers was not scored. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

2026-11-25. The project's third aim is to make bigger models fit in VRAM. gpt-oss-120b's
experts are 61 GB at 4.25 bits per weight; VRAM holds about 980 of 4608 and RAM 1511.
This is the lab's answer to how small an expert can be made, before anything is built.

Research in the lab (`lab/shrink.py`, `lab/lossy.py`, `lab/decode/`), read against the
saved outputs in `results/cache/shrink/`; three things were repeated:
the self-check, the paired comparison from the saved scores, and the CPU decode timing.
The entropy tables, the screens and the model runs were not repeated
(the entropy table did not finish in 80 seconds on gpt-oss-20b).

`PY` and `PYCPU` as in `results/README.md`; every command below is a rig job.

## In short

1. **About 11% of an expert is free in principle, 4.3% within a kernel's reach.** The
   4-bit codes carry 3.74 bits (MXFP4 has two codes for zero, used equally). The exponents
   carry 1.14 bits in 8 once each row's lowest is known. One base byte per row and a
   2-bit difference per block takes an expert from 4.26 to 4.08 bits per weight without
   changing a weight. The rest needs variable-length codes, which the kernels cannot
   afford.
2. **Three bits hold up.** Each 4-bit code replaced by one of 8 levels fitted per layer
   and matrix, the block's exponent kept: 3.25 bits per weight, 10.14 MB per expert
   instead of 13.25. On gpt-oss-120b the output moves about as far from the exact
   model's as it does never waiting for the SSD.
3. **Two bits do not**, even though every expert then fits in memory: four times the
   distance of never waiting.
4. **Nothing is shared across the experts of a layer.** A layer's mean expert accounts
   for 3% of one expert's energy.
5. **Fewer rows lose to fewer bits.** Dropping a quarter of an expert's hidden units
   costs 40% more output error than the 3-bit table at about the same size.
6. **On the CPU a smaller expert is not computed faster.** It buys room (more experts in
   VRAM and RAM, fewer bytes from the SSD), not time per expert.
7. **By the simulator, that room is worth half the speed again** in both modes, and in
   the never-wait mode fewer substitutes (`results/archive/sim.md` section 6). What 3 bits cost
   the answers is not known: no task has been scored.

## What is free

`PYCPU lab/shrink.py bytes M20 32 12` and `... bytes M120 24 14` (not repeated; all 768
experts of gpt-oss-20b, 864 of gpt-oss-120b's 4608). Bits per weight:

| | gpt-oss-20b | gpt-oss-120b |
|---|---|---|
| entropy of the codes; of the values with the two zeros as one | 3.864; 3.736 | 3.867; 3.741 |
| a Huffman code of the values | 3.769 | 3.774 |
| entropy of the exponents; from the row's lowest exponent | 3.216; 1.154 | 2.982; 1.137 |
| rows whose exponents span at most 3 steps | 99.5% | 99.5% |

| An expert, biases included | Bits per weight |
|---|---|
| as stored | 4.261 |
| row base and a 2-bit difference per block (8 bits kept for the 0.5% of rows that span more) | 4.077 |
| that, and Huffman-coded values | 3.84 |
| the entropy bound | 3.78 |

- The first step is fixed rate and fits a kernel. The second does not: each of a GPU
  kernel's 64 threads would need its own offset into the row, which eats most of the
  gain, and a Huffman decode on the CPU would run at about a fifth of today's speed (an
  estimate). It is for storage on the SSD only.
- A fixed rate chosen per block gains nothing: every block's largest weight is at the
  top two codes by the format's own rounding rule.

## What fewer bits cost

KL of the next-token distribution from the exact model of the same size, and the share
of positions that keep its most likely token, on chats 0 to 3 (1,980 positions), by
`PY lab/lossy.py run ...` (not repeated). The paired rows are `PYCPU lab/lossy.py
compare 120b-a swap=2491`, repeated from the saved scores with the same
figures.

| gpt-oss-120b | Bits per weight | KL | Same top token | Against never waiting, paired |
|---|---|---|---|---|
| never waiting, experts as stored (2,491 held) | 4.25 | 0.115 | 90.6% | |
| 8 levels | 3.25 | 0.094 | 88.4% | KL -0.021 ± 0.019, top tokens -2.1 ± 0.9 points |
| 8 levels, the 980 most used experts as stored | | 0.068 | 89.4% | -0.048 ± 0.022, -1.1 ± 0.9 |
| 8 levels and never waiting (3,254 held) | 3.25 | 0.121 | 88.0% | +0.006 ± 0.018, -2.5 ± 0.9 |
| 4 levels | 2.25 | 0.463 | 73.7% | +0.347 ± 0.037, -16.9 ± 1.5 |
| 4 levels, the 100 most used as stored | | 0.419 | 75.7% | +0.303 ± 0.034, -14.9 ± 1.5 |

- For scale: gpt-oss-20b against exact gpt-oss-120b, Rule 2's bar, is KL 0.754 and 69%
  on 15 chats (`results/archive/prebuild.md`); it was not run on these four.
- On gpt-oss-20b (not repeated): 8 levels KL 0.107 and 85.9%; a 4,096-entry codebook over
  four weights 0.117; refitted block scales 0.142; 6 levels (2.83 bits) 0.186.
- **Weighting the fit by activation statistics changed nothing** (0.0319 against 0.0325
  layer error at 3 bits). **Damage does not depend on how often an expert is used**: the
  most and the least used quarter of gpt-oss-20b's experts get the same median error.
  So keeping some experts at full precision helps only as far as they serve reads.
- The never-wait rows are `lab/missing.py`'s swap with a plain cache, not the engine's
  mode. Four chats, written by gpt-oss-20b: ± 0.01 to 0.05 KL.
- A mistake found and reported: the first uniform 3-bit grid had no zero level, and its
  KL of 4.16 is void.

## What a smaller expert costs to compute

`cargo build --release --offline --manifest-path lab/decode/Cargo.toml`, then
`lab/decode/target/release/decode.exe` (; 2.02 G weights per format, best
of three):

```
  format   bits/w  threads       GB/s  G weights/s  ms per expert     vs MXFP4
   MXFP4     4.25       12       57.0        107.2          0.232         100%
   3-bit     3.25       12       44.0        108.4          0.230          99%
   2-bit     2.25       12       34.1        121.4          0.205          88%
```

The 3-bit code is decoded at the same weights per second as MXFP4: the engine's kernel
is bound by its arithmetic, and MXFP4 happens to sit right at the speed of RAM. Nobody
has measured a 3-bit kernel on the GPU.

## What it would buy, by the simulator

`results/archive/sim.md` section 6 has the commands. gpt-oss-120b, three chats, the clock of
2026-11-25; simulated, so not a result:

| Experts | Held in VRAM and RAM, exact | Exact | Never waiting | Its substitutes |
|---|---|---|---|---|
| as stored | 971 and 1511 | 20.5 tok/s | 29.7 | 6.6% of picks |
| exponents coded, lossless | 1016 and 1582 | 22.5 | 32.8 | 5.9% |
| RAM and SSD at 3.06 bits, VRAM as stored | 971 and 2098 | 30.8 | 42.3 | 4.1% |
| all at 3.25 bits | 1270 and 1975 | 34.0 | 45.6 | 3.5% |

The estimate with the older tier simulation agrees exact (21.8, 23.7, 30.8,
34.8) and is lower never waiting (29.9, 31.5, 36.5, 40.3). Assumed in both: a smaller
expert costs the kernels what a stored one does, and converting experts, and reading
full ones for the moves into VRAM, cost nothing.

## What to build, and how it will be judged

1. **The exponent code.** Lossless, so the exact gates stand as they are. One base byte
   per row and a 2-bit field per block, in the GPU's and the CPU's kernels. About 45 more
   experts in VRAM and 70 in RAM; by the simulator a tenth more speed in both modes.
2. **Then 3-bit experts for RAM and the SSD, VRAM as stored.** RAM holds 2,094 experts
   instead of 1,511. A conversion is a 16-entry lookup per matrix and needs no
   calibration data; the SSD copy is written once (about 44 GB: a file on the drive, a
   decision to make first). The GPU's kernel stays as it is.
3. **Judged** as the never-wait trick was: Rule 2's control on these chats, then the
   yardstick against exact gpt-oss-120b and gpt-oss-20b. Until then the 3-bit rows above
   are distances, not answers.

Prior art: `docs/prior-art.md`, "Making experts smaller". Every idea here is published;
no measurement of gpt-oss's experts below MXFP4 was found.

## Built: RAM in 3 bits, behind `--small-ram` (2026-11-25)

Item 2 above without the file on the drive: built, with the gates run and the pairs
repeated. RAM holds every expert in the 3-bit `levels8` form,
converted by the reader threads as it arrives from the SSD; VRAM and the model file stay
as they are. Off unless asked for, and then a mode that changes the output, as never
waiting is.

```
python lab/lossy.py table 120b                      -> C/levels8-120b.bin, C/expert-check-levels8-120b.bin
engine check M120 C/expert-check-levels8-120b.bin --small-ram C/levels8-120b.bin
engine chats M120 W C/chats.bin --chats 1 [--no-wait 0] [--small-ram C/levels8-120b.bin] --save OUT.bin
python lab/same.py EXACT.bin OUT.bin
```

- **Without the flag nothing changes**: the hashes of record (`c1c4771a51453915`,
  `d8bafb6830d244c0`, `72fc494df6f349db`, `9a9fa6ab5cf22dd9`), 29 tests.
- **With it the engine computes what the lab's `levels8` computes**: one expert against
  the lab's reference, 1.44e-6 of the largest output (the stored expert against its own:
  1.42e-6; the stored expert against the 3-bit reference: 0.13, so the check tells them
  apart).
- RAM holds 1977 experts in 20 GB, for 1511.

| One chat of gpt-oss-120b, the pairs, each in one rig job | Whole chat | Replies | Replies' gain |
|---|---|---|---|
| exact, main | 21.69 tok/s | 20.41 | |
| exact, `--small-ram` | 27.34 (27.13 in the other order) | 25.24 (24.75) | **+24%** |
| never waiting, main | 28.27 (29.30) | 28.52 (29.52) | |
| never waiting, `--small-ram` | 33.78 | 32.88 | **+15%** |

(Other pairs: +21.5% and +23.5% exact, +18.5% and +20% never waiting.)

- The gain is the SSD's: fewer experts are missing from RAM. The CPU's time per token is
  the same in both forms, as the lab found.
- An expert that moves into VRAM is read from the file again, since RAM's copy is no
  longer what VRAM holds: 800 experts in a chat, 26 MB more a token. Never waiting, the
  end of 48 to 76 tokens waited for one, 0.14 to 0.26 s in all.
- **What it costs the output** (`lab/same.py` against the exact run of the same chat;
  the runs, equal to the first ones to the digit):

| | Same most likely next token | Same picks of experts |
|---|---|---|
| never waiting (already in use) | 92.1% | 90.9% |
| exact with `--small-ram` | 89.7% | 93.8% |
| never waiting with `--small-ram` | 86.4% | 90.4% |

- So the 3-bit form alone strays a little further from exact than never waiting does,
  and both together further than either. **Whether answers get worse is not known**: no
  task has been answered in this mode. With the two exact models 10 points apart on the
  larger test set (`results/archive/quality.md`), a mode has to lose very little to pass Rule 2.
- Not built: the 3-bit file on the drive (44 GB, a decision needed), the exponent
  code. Not checked: `chat` and `serve` with the flag; a CPU without AVX-512 VBMI beyond
  the unit tests.
- One change in the merge: `Store::wait_stored` now waits for all its reads
  before it reports one that failed, so that none still writes into a buffer the caller
  has let go of.
