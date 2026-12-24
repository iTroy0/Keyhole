# The model files: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [files.md](../files.md).

## Other people's model files: --ple, repacking, --mtp

### The bits, without --ple and with it

```
COMMON="$F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ctx 32768 --still --batch 256 --vram-gb 9 --tokens 64"
$E0 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --save KEPT.bin
$E1 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --follow KEPT.bin
$E1 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --ple $M/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --follow KEPT.bin
$E0 run $M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf $COMMON --follow KEPT.bin
```

One rig job each, in that order, on base 4dce70b and on base 0eed395 (the branch rebased):

| Run | Against the kept run (63 tokens after the first), 4dce70b | the same, 0eed395 | `written:` |
|---|---|---|---|
| E1, no flag | 63 the same (100.0%), KL 0.00e0 | 63 the same (100.0%), KL 0.00e0 | the same 64 tokens |
| E1, `--ple` the second file | 63 the same (100.0%), KL 0.00e0 | 63 the same (100.0%), KL 4.41e-13 | the same |
| E0 again (the floor) | 63 the same (100.0%), KL 0.00e0 | 63 the same (100.0%), KL 4.41e-13 | the same |

On 0eed395 the base's own second run is 4.41e-13 from its first, and the `--ple` run sits on that floor exactly. The
`--ple` run's load said `the n-gram (engram, PLE) table from .../Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf (IQ4_NL,
11.52 GB), given with --ple`; no run repacked a tensor. `cargo test --release` on the branch, on this PC: 244 passed,
0 failed, 1 ignored on 4dce70b; 247 passed, 0 failed, 1 ignored on 0eed395 (with its test of a LoRA on K-quant
tensors); every other target 0 failed.

### What inspect says of the files

`engine inspect FILE [--ple TABLE] [--mtp default]`, on the files' headers:

| File | Table | Repacked in Q8_0 | Head by `--mtp default` |
|---|---|---|---|
| UD-IQ4_XS, first file | its second file | none | `mtp-Qwen4-35B-A3B-Q4_0.gguf` beside, Q4_0 |
| Flash-Next IQ4_NL | its second file | none | `mtp-Qwen3.8-Flash-Next-Q4_0.gguf`, Q4_0 |
| Fable-5 Q8_0, no `--ple` | missing: refused, status 1 | 220 F16 | |
| Fable-5 Q8_0, `--ple` engram IQ4_NL | the `.gguf_file`, IQ4_NL | 220 F16 | its own head layer, Q8_0 |
| Fable-5 Q4_K_M, `--ple` PLE-Q8_0 | Q8_0 | 344 Q4_K and Q6_K | none: its own head layer is Q4_K |
| Fable-5 IQ4_XS, `--ple` engram | IQ4_NL | 344 IQ4_XS and Q5_K | none in its folder |
| Fable-5 Q6_K, `--ple` engram | IQ4_NL | 220 F16 | none in its folder |

"None in its folder": these files were inspected in a folder of their own, with no `mtp-*.gguf` beside it; in the app's
`models` folder `--mtp default` finds `Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf` beside it, as for UD-IQ4_XS. The
220 are the attention's q, k, v and output (10 layers each), `attn_qkv_gate` and `ssm_out` (30 each) and the shared
expert's three (40 each), as the model card counts the tensors its LoRA touched. The 344 of Q4_K_M: the same layers'
tensors in Q4_K and Q6_K, `ssm_beta_alpha` (30), `hc_attn_down_inject` (40), `hc_ffn_up` with `output_hc_up` (41),
`hc_ffn_down_inject` (40, in two packings), `output_hc_down`, `ple_key` and `ple_value`. Refused as they should be:
Qwen4-35B-A3B's head for Flash-Next (its shapes), Qwen4-35B-A3B's vision file for Flash-Next (rows of 2,048 for 2,560),
a `--ple` file without the table, `--head` on a Q4_K head.

### Fable-5 Q4_K_M loaded, with the head and without

The file is `Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF-Q4_K_M.gguf` from
`banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF`, 21,997,876,448 bytes, SHA-256
`a4190e24de5923275d6521e2587f9408b363cafb4348f3d8f4f2ab4f203cf00d` (the hash Hugging Face lists for it), kept in
`models/Qwen4-35B-A3B-Fable-GGUF`. `T` is `$M/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`, the table alone (IQ4_NL),
since the Fable file has none; `Q4KM` the Fable file. Same PC; `E1` the branch, once on 4dce70b and once rebased on
0eed395.

```
$E1 inspect Q4KM --ple T --mtp default
KEYHOLE_HEAD_LIST=65536 KEYHOLE_SURE=0.5 KEYHOLE_DEEP=0.9 KEYHOLE_FEW=1 KEYHOLE_HALVES=0 \
$E1 run Q4KM $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ple T --ctx 32768 --ram-gb 16 --tokens 512 --mtp default --draft 8
$E1 run Q4KM $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ple T --ctx 32768 --ram-gb 16 --tokens 512 --no-mtp
```

`inspect` said: `the engine runs it (qwen4exp, 33.51 GB)`, the table from `--ple` (IQ4_NL), the head
`Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf` (Q4_0) by `--mtp default`, and the 344 tensors of the table above
repacked in Q8_0 as they load (the same on both bases). Each pair one rig job, the head's run first:

| | head, 0eed395 | no head, 0eed395 | head, 4dce70b | no head, 4dce70b |
|---|---|---|---|---|
| loaded in | 29.7 s | 24.5 s | 58.9 s | 35.8 s |
| experts in VRAM after the load | 4,757 | 5,210 | 4,000 | 4,460 |
| VRAM used of the budget | 13.19 of 13.72 GB | 13.21 of 13.72 GB | 11.75 of 12.63 GB | 11.78 of 12.61 GB |
| prompt, 1,354 tokens | 342.42 tok/s | 563.94 tok/s | 287.40 tok/s | 272.41 tok/s |
| **written, 512 tokens** | **73.17 tok/s** | **56.04 tok/s** | **50.54 tok/s** | **28.16 tok/s** |
| ms a token: GPU and hand-offs, SSD, CPU experts | 9.0, 0.6, 3.9 | 13.0, 1.1, 3.5 | 12.5, 0.7, 6.2 | 26.8, 1.4, 7.0 |
| first 50 tokens written in | 1,201 ms (53) | 813 ms | 908 ms (53) | 2,416 ms |
| expert reads written: VRAM, RAM, SSD | 89.7%, 10.1%, 0.2% | 91.8%, 8.0%, 0.2% | 86.6%, 13.3%, 0.2% | 89.2%, 10.6%, 0.2% |
| the head: passes, tokens a pass, drafts kept of made | 190, 2.69, 322 of 384 | | 190, 2.69, 322 of 381 | |
| copied from the context: kept of made | 101 of 108 | | 100 of 105 | |
| peak VRAM, the engine / the whole card | 13.01 / 16.45 GB | 12.72 / 16.19 GB | 11.66 / 15.87 GB | 11.63 / 15.82 GB |

All four runs wrote the same 512 tokens: the head drafts and the model decides, on either base. With the head 1.31 times
as fast on 0eed395 and 1.79 times on 4dce70b; with the head loaded 453 and 460 fewer experts fit in VRAM. The two pairs
are not a measure of the rebase: between them the PC was restarted, and the 4dce70b pair ran beside other programs that
held about 4.4 GB of VRAM (a browser 1.1 GB, the desktop 0.8 GB), so its budget was 1.1 GB smaller; the no-head run moved
most (28.16 to 56.04 tok/s). One pair each, so neither ratio has a spread. The drive read the file at 3.35 to 3.39 GB/s.
Every run exited with status 0 and printed no error.

The PC went down twice around these runs on 0eed395, neither inside the engine's own output: once frozen during a first
try at the head's run (reset by hand; no dump), and once with a bugcheck 0x50 (`nt!CmpCallCallBacksEx`, in a Radeon
Software call) 10 s after the pair above had ended. This PC's AMD driver (32.0.32029.2010) has bugchecked and timed out
in `amdkmdag.sys` before, under other runs of the engine. Not found: what in the load sets it off; a 22 GB file with
VRAM, 16 GB of locked RAM and the GPU's shared memory near full is the heaviest load run here.

What it wrote: after the prompt's Rust it ends the file with `<|endoftext|>` and then writes a Spring Boot
`DemoApplication.java` again and again under "Step 3", "Step 4"; the same in both runs, so it is the model's and not
the head's. Not checked: the same prompt in llama.cpp, whether a chat-templated prompt writes better, and the pair run
again or alternated in one job.

### On the reference PC (2026-12-14)

`rig.json`'s PC (RX 7900 GRE, Ryzen 7 7800X3D). `E0` is the engine of main before the branch (`9f29051`), `E1` that of
main with the branch merged (`c4542cc`) and the two changes named at the end; variables as in [README.md](../README.md),
`MU5` unsloth's UD-Q5_K_M; one rig job at a time.

**The catalog's files load as before.**

```
cargo test --release --offline --manifest-path engine/Cargo.toml     # 247 passed, 0 failed, 1 ignored; the binary's 2 passed
$E1 verify FILE WARM CHECK --vram-gb 9 --still                       # the gates of CONTRIBUTING.md, a file each
$E1 inspect FILE                                                     # each of the twelve model files here
```

Every gate printed its hash of record: the 8-bit file `c01cb1a95f03ab1d`, the 4-bit-experts file `7b1ae35bde8da98a`,
UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3` (also with `--batch 46`), UD-IQ4_XS `ccedd55e2892fec9`, the
XL files `381635b3faf68f69`, `5cf04e8ebdc5db2d` and `0327825f23a1ce3d`, Flash-Next `f6619eb5c28cdb77`, and `back` with
Flash-Next's head `44fb1d4e934ae8fc`; `tokcheck` 329 of 329, `servecheck` 27 of 27. No load said that it repacked a
tensor. `inspect` says of eleven of the twelve files that the engine runs them with nothing repacked (both models'
8-bit and 4-bit files, unsloth's six, the uncensored copy with 4-bit experts); the twelfth is below.

**A run kept before the branch, followed after it.**

```
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share"
COMMON="$F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ctx 32768 --still --batch 256 --vram-gb 9 --tokens 128"
env $ENV $E0 run $MU5 $COMMON --head $HEAD4Q --save KEPT.bin
env $ENV $E1 run $MU5 $COMMON --head $HEAD4Q --follow KEPT.bin
env $ENV $E1 run $MU5 $COMMON --mtp default --follow KEPT.bin
env $ENV $E1 run $MU5 $COMMON --head $HEAD4Q --ple SECOND --follow KEPT.bin     # SECOND: the file's own -00002-of-00002.gguf
env $ENV $E0 run $MU5 $COMMON --head $HEAD4Q --follow KEPT.bin
```

Each of the four that follow said "same most likely token at 127 (100.0%), KL 0.00e0 on average". `--mtp default` took
the 4-bit head of the folder beside the model's (`MTP: default, models\Qwen4-35B-A3B-GGUF\mtp-Qwen4-35B-A3B-Q4_0.gguf
(Q4_0)`), and `--ple` said the table came from the second file (Q5_1, 15.36 GB). They wrote at 93.33 (the job's first
run), 94.53, 100.80, 100.74 and 100.57 tok/s. These five ran before the second change below; the gates of the 8-bit,
4-bit-experts, UD-Q4_K_M, UD-Q5_K_M, UD-IQ4_XS and Flash-Next files and `back` were run again after it, with the same
hashes.

**OpenUncensored's 8-bit file.** `Qwen4-35B-A3B-Uncensored-Q8_0.gguf` (the catalog's, 59,402,710,592 bytes) holds 213
tensors in BF16. `E0` stops at its load ("blk.0.hc_attn_down_inject.weight is stored as BF16, where the engine reads
Q8_0"): the launcher's word `qwen4-35b-unc-q8` had never started. With the branch the load repacks 151 of them and
stopped at the next ("blk.1.ple_conv1d.weight is stored as BF16, where the engine reads F16"), where `inspect` had said
that the engine runs the file. With the second change below it runs:

```
env KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_WARM=64 \
$E1 run $MAIN/models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0.gguf $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --ctx 32768 --ram-gb 24 --tokens 200 --head $HEAD4
```

```
  repacked in Q8_0 as they load, 151 tensors the engine has no product for in their file's packing there: 30 ssm_beta_alpha.weight (BF16); 40 hc_attn_down_inject.weight (BF16); 40 hc_attn_up.weight (BF16); 41 hc_ffn_up.weight and output_hc_up.weight (BF16)
loaded in 18.7 s: 2812 experts in VRAM, room for 7154 in RAM (locked)
prompt, in batches of up to 1354: 1354 tokens in 2.2 s = 616.77 tok/s
written: 200 tokens in 1.5 s = 134.41 tok/s
  with the head: 64 passes, 3.12 tokens a pass; 153 drafts made, 136 kept
```

One run. The stock model's head keeps 136 of its 153 drafts on it, which a model computed wrong would not allow.

**Two changes after the merge.** The layers a load repacks for are the header's blocks less its head's by a subtraction
that saturates, and `fit` walks no more layers than the file has tensors: a header whose `nextn_predict_layers` is above
its `block_count` made the count wrap. And `load` (open.rs) widens a BF16 tensor to f32 where it is asked for F16
widened to f32, which is the n-gram layer's convolution: each weight is exactly its BF16 value, so nothing is rounded.

**Not checked.** The uncensored file's text against llama.cpp's, and a gate for it: the lab has no reference of this
file. `inspect` does not look at the tensors the load reads in one fixed packing (the norms and gates in F32, the
linear attention's convolution in F32, the indexer's projections in BF16), so a file that holds one of them otherwise
is still said to run and stops at the load. The Fable files are not on this PC.

## Qwen3.8-Flash-Next: what fewer bits cost the output

### What no rounding gives: the experts packed without loss, and as factors (2026-11-28)

Two ways to hold the 4-bit experts in fewer bytes that would leave the rounding as it is, measured on the
files themselves (no rig; `MFLASH` and `MQ8` are the second shards of the 4-bit and the 8-bit file):

```
python -I lab/qshrink.py entropy MFLASH
python -I lab/qshrink.py rank MFLASH MQ8
```

- **Packed without loss: 5.4% at most.** In 64 MB of an experts' tensor (`blk.27.ffn_up_exps`) an index
  holds 3.903 bits of its 4 and a block's scale 11.27 of its 16, so the best static code needs 4.255
  bits a weight where the file has 4.5; zlib, bz2 and lzma make 16 MB of the raw bytes 1.9, 0.0 and 1.3%
  smaller. The mixers' tensors hold a little less (3.51 and 3.80 bits an index: 12.9 and 7.1%). The
  experts are 68.15 GB of the file's 102.04 (the n-gram table 28.80, the Q8_0 tensors 4.79), and VRAM
  and RAM hold about 48% of them: a code that saved 5.4% would fit some 640 experts more, and it would
  have to be undone at every use, since the kernels read a block's indices where they lie and a code
  of varying length has no such place.
- **As two factors, or as a sum of Kronecker products: ten times further from the weights than the
  rounding is.** Eight matrices (experts 3 and 200 of `blk.9.ffn_up_exps`, `blk.27.ffn_up_exps`,
  `blk.27.ffn_down_exps`, `blk.40.ffn_gate_exps`), each 640 by 2,560 or 2,560 by 640, as the 8-bit file holds them;
  errors are of the matrix's own norm:

| the form | its size beside the 4-bit matrix | how far from the 8-bit file's matrix |
|---|---|---|
| the 4-bit file's own matrix | 1 | 7.7 to 7.8% |
| two factors of rank 271 (of 640), in Q8_0 | 1 | 55 to 59% |
| two factors of rank 135 | 0.5 | 74 to 78% |
| two factors as close as the 4-bit file: rank 622 to 625 | 2.3 | 7.7 to 7.8% |
| 330 Kronecker products (of 1,024), the best of 16 splits, in Q8_0 | 1 | 59 to 60% |
| 165 Kronecker products | 0.5 | 78% |

  A matrix's singular values run from 1.04 to 1.70 at the top to 0.28 to 0.33 at the end, 0.57 to 0.64 in
  the middle: there are no directions to drop. A sum of Kronecker products is a tensor network of two
  sites (a matrix product operator) whose bond is as wide as the sum is long; its best form comes from the
  singular values of the matrix rearranged block by block.

Not tested: other tensors and experts than these; a tensor network of more than two sites; a factored
form trained again after the cut, which a model of this size does not allow on one PC; the 8-bit file's
own distance from the weights as trained. No control was run.

## Qwen3.8-Flash-Next from its 8-bit file

### What the engine needed

The engine took an expert's format from the file already (`store.rs`), and every size from the
expert's bytes (`Store::expert_bytes`): the hot set, the slots shared with the keys and values,
the moves, the scratch of a long batch, the lent rows of `KEYHOLE_LEND`. What was written for
IQ4_NL alone:

- **The CPU's products** (`mxfp4.rs`): `Format::Q8`, a block of an fp16 scale and 32 signed bytes;
  its product as a plain loop and with AVX-512 for up to eight inputs at once, in the 4-bit
  kernel's order of operations, so that a batch's expert gives each input the bits of a step's.
- **The GPU's** (`kernels.rs`, `qwen4_kernels.rs`): the VRAM experts' two kernels and a long
  batch's by-expert kernel for Q8_0, made from the IQ4_NL ones by changing their reads only (a
  word is four weights where IQ4_NL's is eight). The IQ4_NL kernels' sources are as they were,
  byte for byte.
- **The five other tensors** that are IQ4_NL in one file and Q8_0 in the other take the product
  of the type the file has (`qwen4.rs`).
- **Packing** splits a block by its format's size (`Format::body`), where 16 was written.
- `--small-ram` (RAM's experts in 3 bits) is of the 4-bit formats and refuses an 8-bit file.

The head that drafts further tokens read its own experts at the size of the model's: with the
8-bit file it would have read the wrong bytes. It now reads them at its own size (Q4_0), but it
was not run with the 8-bit file, and `qwen-q8` runs without it. The vision encoder reads only its
own file and feeds the text model rows of its width: it serves both files as it is.

```
cargo test --release --offline --manifest-path engine/Cargo.toml     # 113: one more than without the change, the VRAM experts' kernels of both formats against the CPU's experts
```

## A LoRA adapter merged at the load (`KEYHOLE_LORA`)

### What it costs

The short code reply, never waiting (the default mode's flags), without and with the adapter, then the floor above,
one rig job:

```
KEYHOLE_TIMES=1 [KEYHOLE_LORA=$A] $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --tokens 100 --no-wait 0
```

| never waiting, 100 tokens written | without | with the adapter |
|---|---|---|
| the load | 22.9 s; 3,412 experts in VRAM | 25.9 s (the merge 2.1 s of it); 3,410 |
| written | 42.63 tok/s | 42.38 tok/s |
| the GPU's clock: the layers up to their picks; a token in all | 10.00; 22.45 ms | 10.01; 22.60 ms |
| the prompt, 1,354 tokens | 9.7 s (139.2 tok/s) | 10.9 s (124.5 tok/s) |

- **The same within a pair's noise**: the part of a token that does not vary between runs, the GPU's work up to the
  picks, is the same to 0.01 ms, as it must be: the same packings, sizes and kernels. The 0.25 tok/s written is
  under the 0.5 that runs of the same thing differ by (`results/README.md`).
- The prompt read 1.2 s slower with the adapter; the run without it right after read it in 11.0 s (122.8 tok/s), so
  that is the spread of the read itself, not the adapter's.
- The merge is 2.1 s of one thread at every load (96 tensors, 834 million weights). The loads themselves varied
  more: 22.0 to 26.2 s with it in these jobs, 22.3 to 24.7 without, 19.2 and 20.2 with the lab's bytes as a side
  file.
- VRAM: the same bytes a tensor (3,412 and 3,410 experts at the load). Only a merged F32 router would take more: it
  then loads in f32 where the file's router is bf16 values (not measured).

## unsloth's GGUF files of Qwen4-35B-A3B on the engine: the gate, the distance from the 8-bit file, the speeds

### Not checked

- **The tiles on a CPU without AVX-512**: the AVX2 path was forced on this PC's Zen 4 only.
- **A prompt of 100,000 tokens** with the tiles: at the word's load a read waits for the GPU (above); not run.
- **The drafting head against the lab's on these files** (`engine mtp` needs the lab's check file of
  each); the head drafts and the model checks every draft, as for the other files.
- **The indexer at a budget of 8** on these files: its code is the other files', but it was not
  run. (`back` was run on UD-Q4_K_M on 2026-12-06: "Slots of each layer's size".)
- **Any of these files on tasks or in a session.**
- **Never waiting's distance from exact** on these files; every expert fits VRAM and RAM at 16 GB of
  RAM (the XL files of 2.58 MB experts at 17), so it stands in for none; nor never waiting on the XL
  files at all.
- **A long context**: every check here is under 1,400 positions; the speeds at a full context of
  262,144 were run with VRAM held to what a full context leaves, not with 262,144 positions read.
- **The session-like reply like for like** on files other than UD-Q4_K_M and UD-Q4_K_XL.
- **UD-Q8_K_XL**, whose fixed weights are BF16 and its experts Q8_0: about the 8-bit file.
- **llama.cpp on these files**: not run.
- **The AVX2 path on a CPU without AVX-512**: it was run here only, forced on a CPU that has
  AVX-512; its speed on another CPU is not known, nor the scalar path's (which did not finish
  `kqcore`'s runs of 2,000 products in a minute).
- **Rows side by side for five to eight inputs** (a prompt's batch) on the down: one row at a time as before (the
  gate and up go two rows side by side over tiles since "The CPU's K-quant experts over their columns in tiles").

## Mixing Qwen3.8-Flash-Next's 4-bit and 8-bit files

### What to build

1. **`KEYHOLE_FIXED8` and the word `qwen-fixed8`** (this branch). It should give the distances above
   (2.3e-2 and 1.7e-2 from the 8-bit file in exact mode) at the speed of the file it runs, for 0.38 GB of disk
   and 0.18 GB of VRAM (about 65 experts fewer there). It failed if a pair of runs shows a speed apart by more than
   its noise, or if never waiting with it is not nearer the 8-bit file than exact on the 4-bit file is today.
   Whether it answers better is for tasks to say: no task was run.
2. **Then, if anything, the hot set from the 8-bit file**: VRAM's experts read in 8 bits, RAM's and the drive's
   in 4, the hot set's rules as they are (the store holds two packings; the kernels of both exist). By the numbers
   above: 36 to 56% of the picks in 8 bits for 15 to 21% of the written speed, and a third to a half of the
   remaining distance. It failed if the engine holds less than a third of the picks in 8 bits, or loses more than
   a fifth of the speed. Not worth building before step 1 is judged on tasks: what it removes is less than never
   waiting's own distance from exact.
3. **Not**: 8-bit experts in RAM, or a fixed set. They cost more speed for fewer picks than VRAM's (above).

## The model files made on this PC: the engine's `make` against llama-quantize's files

### Tests

`cargo test --release --offline --manifest-path engine/Cargo.toml`: 167 passed, 0 failed, 14 of them
new (`make`, `make::header`, `make::quants`): the writer, against a small GGUF written and read back
with `gguf::read`; `--against` finding a changed byte's tensor and block, and the header; the split
keys' order; Q4_0, IQ4_NL and numpy's Q8_0 on zero blocks, ties, a largest weight that is negative,
and the halves numpy rounds up where `roundf` does not; f32 to f16 against an integer rounding over
every BF16 value and 17 million f32 values.
