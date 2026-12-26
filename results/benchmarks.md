# The benchmarks in full

Each number of [docs/benchmarks.md](../docs/benchmarks.md) with the command that made it and the record that holds it, and what is known and not known of the
differences between PCs. Measured on the reference PC unless it is under "Other PCs". Most numbers are one run: a difference under
about 0.5 tok/s is not one. How to read the records: [README.md](README.md).

## The reference PC

| Part | What | Measured |
|---|---|---|
| GPU | AMD Radeon RX 7900 GRE, 16 GB, through Vulkan; driver Adrenalin 26.11.2, and since 2026-12-17 the one Windows names 32.0.32031.5009 (Qwen4-35B-A3B's numbers below ran on it) | a plain read 565 to 568 GB/s of its rated 576 (`results/writing.md`, "What holds today"); 15.46 to 15.86 GB of its VRAM for the engine (`docs/setup.md`). Writing UD-IQ4_XS (244.73 tok/s, 2026-12-12; `python -I lab/adlclocks.py`): the core at 2,406 to 2,595 MHz, past its rated boost of 2,245, and down to about 2,420 as it warms, held by the power limit (282 to 295 W), not heat; the memory at its top clock, 2,238 MHz; 98 to 99% busy. The driver's tuning at its defaults (`python -I lab/adltuning.py`): the memory's highest clock 2,250 MHz (up to 3,000 allowed), the core's 2,540 (up to 2,803), the power limit 0 (-10 to +15%); no number was measured with any changed |
| CPU | AMD Ryzen 7 7800X3D, 16 threads, AVX-512 | |
| RAM | 32 GB of DDR5-6000, two channels | 61 to 63 GB/s to the CPU of the 96 two channels carry; why is not known (`results/writing.md`, "The RAM's rate") |
| Drive | Fanxiang S790, 2 TB, NVMe | 6.5 GB/s on Flash-Next's file with 8 readers (`results/drafting.md`); random reads of 0.92 MB, 8 in flight, 4.06 to 4.70 GB/s (`results/writing.md`); a file reads slower as it ages ([limits.md](../docs/limits.md)) |
| PCIe | Gen4, set in the BIOS | uploads to the GPU at 19.1 GB/s, 7 times slower at the BIOS's Auto (`docs/setup.md`) |
| OS | Windows 11 | |

## The variables

`E` is the engine (`engine/target/release/keyhole-engine.exe`), `F` `engine/fixtures` (tracked), `C` `results/cache`
(the lab's inputs, not shipped) and `C4` `$C/qwen4-35b`. The model files, as `results/README.md` names them:

- `MUX`: Qwen4-35B-A3B's UD-IQ4_XS, `models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (the
  other UD files the same with their names); `MQ4` its 8-bit file; `HEAD4Q` its drafting head,
  `models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf`.
- `MFLASH`: Qwen3.8-Flash-Next, `models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf`
  (`ggml-org/Qwen3.8-Flash-Next-GGUF` at revision `a3e717e66206`, 102 GB); `MQ8` its 8-bit file; `HEAD` its drafting
  head, `models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf`; `WARMQ` its warm-up,
  `$F/qwen-warm-wiki-1200.bin`.
- `P`: the code prompt, `$F/qwen-code-prompt.bin` (1,354 tokens). `$C4/warm-wiki-1200.bin` is the tracked
  `$F/qwen4-35b-warm-wiki-1200.bin`.
- `L`: llama.cpp's prebuilt Vulkan build for Windows, b13358, in `tools/llama.cpp/b13358-vulkan`.

## Qwen4-35B-A3B

Release 0.1.26's engine (2026-12-24), each file as the app starts it at a context of 32,768, the most likely token
written; the writing and most of UD-IQ4_XS's reads are the faster of two runs
([vs-llamacpp.md](vs-llamacpp.md#each-release-on-its-day), "Each release on its day", with the release before it in the same
sitting). These numbers, the README's and the app's are one file, `app/numbers.json`, which `app/release/measure.mjs` writes at
a release. `R` is 16, 17 for UD-Q6_K_XL:

```
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2"
env $ENV $E run MODEL $C4/warm-wiki-1200.bin $P --tokens 3000 --ctx 32768 --ram-gb R --head $HEAD4Q --draft 8                                 # writing
env $ENV $E run MODEL $C4/warm-wiki-1200.bin $C4/wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb R --head $HEAD4Q --draft 8 --batch S   # a tool's result in pieces of S
env $ENV $E run MODEL $C4/warm-wiki-1200.bin p100k.bin --tokens 2 --ctx 131072 --ram-gb R --head $HEAD4Q --draft 8                     # a long read
```

`$C4/wiki-1200.bin` (the warm-up article's first 1,200 tokens) and `p100k.bin` (the first 100,000 tokens of `docs/*.md`
then `engine/src/`'s Rust files, in the order of their names, through `$E tokens $MUX @TEXT OUT`) are not tracked.

| File | Writing the code reply of 3,000 tokens, tok/s | Experts in VRAM, of 10,240 | A tool's result of 1,200 tokens in pieces of 150 / 300, tok/s | 100,000 tokens read at 131,072, tok/s |
|---|---:|---:|---:|---:|
| UD-IQ4_XS | **308.86** | 6,577 | 1,215.67 / 1,510.93 | **2,276.36** |
| UD-Q4_K_XL | **317.99** | 5,200 | 1,084.89 / 1,282.61 | 2,084.03 |
| UD-Q5_K_M | **272.19** | 4,736 | 1,095.77 / 1,345.80 | 1,987.08 |
| UD-Q6_K_XL | **224.88** | 4,152 | 953.35 / 1,170.04 | 1,910.09 |
| the 4-bit-experts file | | | | 1,882.74 |

**llama.cpp b13358** on the same files on 2026-12-16, on the AMD driver before 32.0.32031.5009 (on which Keyhole 0.1.26
ran), on Vulkan at the best of its placements: 250 tokens written from
an empty context, and the code prompt read (`$L/llama-bench.exe -m $MUX -ngl 99 -ncmoe 12,14,16 -p 1354 -n 250 -r 1`;
the others in `results/vs-llamacpp.md`, "llama.cpp b13358"):

| File | Written, tok/s | Keyhole, times as fast | The code prompt, tok/s | A tool's result in pieces of 150 / 300, tok/s |
|---|---:|---:|---:|---:|
| UD-IQ4_XS | 54.98 | **5.6x** | 622.92 | 258.01 / 420.26 |
| UD-Q4_K_XL | 43.94 | **7.2x** | 530.44 | 279.52 / 442.11 |
| UD-Q5_K_M | 36.76 | **7.4x** | 381.12 | 176.37 / 297.07 |
| UD-Q6_K_XL | 34.34 | **6.5x** | 238.81 | 139.24 / 166.26 |

Its 100,000-token read on UD-IQ4_XS: 196.76 tok/s, Keyhole's 11.6 times as fast. Its server on UD-IQ4_XS wrote 46.12
tok/s without a draft, 34.47 with the MTP head, 38.13 with the DFlash draft. Not run: its ROCm build.

| What | Result | Command or record |
|---|---|---|
| A chat's replies, which are drawn, so that fewer drafts are kept: twenty-four of 800 tokens on UD-IQ4_XS, served with the app's settings at a context of 262,144 (0.1.25) | **204.1 tok/s**, 2.22 tokens a pass; 202.2 on 0.1.24 in the same sitting | `results/vs-llamacpp.md`, "Keyhole 0.1.25" |
| Writing in a chat of 113,000 tokens, five minutes of tool calls on UD-IQ4_XS (2026-12-22, the engine that became 0.1.25) | **301.4 and 300.1 tok/s**, 4.90 tokens a pass; 289.4 on 0.1.24 | `results/writing.md`, "A long run's commands, the moves' gaps and a draft step without its checks" |
| A chat of 125,193 tokens taken back from the drive, with **Keep long chats ready** on (0.1.25) | **0.91 s**; read again, 62.0 s | `results/long-context.md` |
| Without the drafting head, UD-IQ4_XS (release 0.1.8) | **111.82 tok/s**; with it in the same sitting 251.20, 4.22 tokens a pass | `results/archive/writing-history.md`, "Where a written pass's time goes on release 0.1.8" |
| A scripted agent session: eight requests, each adding a tool's result (0.1.8) | UD-IQ4_XS **9.2 s** (4.5 reading, 4.5 writing), UD-Q6_K_XL 15.1 s | `lab/session.py session` at temperature 0 (`results/archive/vs-llamacpp-history.md`, "Keyhole 0.1.8") |
| Sessions in the app at a context of 262,144 (old keys in RAM past 131,072) | the 4-bit-experts file 168 to 175 tok/s, UD-Q6_K_XL 127 to 130, from 132,000 to 255,000 tokens held | `results/long-context.md`, "Two sessions in the app" |
| Exactness: each file against the lab's 32-bit reference of its own weights, 46 tokens | all 1,840 picks the lab's; the 8-bit file KL −1.2e-9, the same most likely token at 46 of 46, hash `c01cb1a95f03ab1d`; the 4-bit-experts file KL 1.3e-9, `7b1ae35bde8da98a`; UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS `ccedd55e2892fec9`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d` | `$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still`; the others in `results/README.md`, "The gates" |
| How far each file is from the 8-bit file (mean KL on the code reply) | the 4-bit-experts file 1.37e-2, UD-IQ4_XS 1.77e-2, UD-Q4_K_M 1.20e-2, UD-Q4_K_XL 9.44e-3, UD-Q5_K_M 5.90e-3, UD-Q5_K_XL 4.70e-3, UD-Q6_K_XL 5.38e-3 | [quants.md](../docs/quants.md); `results/quality.md`, "How far from the 8-bit file" |
| 16-bit keys and values against 32-bit at 120,000 positions, the 4-bit-experts file | the same most likely token at 237 of 249 (95.2%), KL 8.31e-3; written at 89.47 tok/s for 80.06 | `results/long-context.md`, "16-bit keys and values at 120,000 positions" |

**Without AVX-512** the CPU's AVX2 kernels give the same bits (every gate prints the same hash). Forced on this PC
(`KEYHOLE_SIMD=avx2`), the 4-bit-experts file wrote 136.07 and 134.02 tok/s for 142.25 and 142.49, and Flash-Next 61.79
for 63.69 (`results/cards.md`).

## Other PCs

Measured on each PC by the person who runs it, with the app's **Measure this PC** ([app.md](../docs/app.md), "The Engine
screen"), and posted as an issue under the benchmark template: the code reply above with its prompt read, then a tool's
result in pieces of 300, then (since the release after 0.1.21) a long read of 16,384 tokens, the app's own settings, one
run. The reference row is the one the app compares with (`app/bench.mjs`), its prompt's read from the faster writing run
above. The rows are of the catalog's files only: Measure also takes a file of one's own, and its report says that it does
not compare. Other PCs that have run the engine: [limits.md](../docs/limits.md).

| PC | Release, file | Writing, tok/s | Tokens a pass | The code prompt, tok/s | Pieces of 300, tok/s | A long read of 16,384, tok/s | Experts in VRAM | Record |
|---|---|---:|---:|---:|---:|---:|---:|---|
| The reference PC: RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB of DDR5 | 0.1.26, UD-IQ4_XS | 308.86 | 4.22 | 983.4 | 1,510.93 | 2,082.90 | 6,577 | above |
| The same PC | 0.1.24, UD-IQ4_XS | 290.96 | 4.22 | 841.3 | 1,485.01 | 2,088.07 | 6,386 | [archive/vs-llamacpp-history.md](archive/vs-llamacpp-history.md#keyhole-0124-the-releases-engine-beside-0123s-2026-12-22), "Keyhole 0.1.24" |
| The same PC | 0.1.24, UD-Q4_K_XL | 268.25 | 4.69 | 980.9 | 1,271.45 | 1,960.06 | 5,058 | the same |
| The same PC | 0.1.19, UD-IQ4_XS | 274.42 | 4.22 | 926.7 | 973.54 | 1,880.87 (below) | 6,471 | [archive/vs-llamacpp-history.md](archive/vs-llamacpp-history.md#keyhole-0119-the-releases-engine-2026-12-18), "Keyhole 0.1.19" |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 9800X3D, 63 GB of RAM | 0.1.19, UD-IQ4_XS | **328.3** | 4.21 | **1,166.6** | **1,201.1** | – | 5,432 | [issue #14](https://github.com/iTroy0/Keyhole/issues/14#issuecomment-7825975093) |
| The same PC | 0.1.21, UD-IQ4_XS, the card's own tune | **336.7** | 4.21 | **1,481.7** | **1,342.8** | – | 5,830 | [issue #14](https://github.com/iTroy0/Keyhole/issues/14#issuecomment-7876504961) |
| Radeon 890M, integrated in a Ryzen AI 9 HX PRO 370, 96 GB of DDR5-5600 (32 GB of it set aside for the GPU), Linux | 0.1.18, UD-IQ4_XS | **46.8** | 4.21 | **187.1** | **110.7** | – | 10,240 | [issue #17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7823217281) |
| RX 9070 XT 16 GB (Mesa 26.3.2), Ryzen 9 5900X, 31 GB of DDR4, Linux | 0.1.20, UD-IQ4_XS | **274.1** | 4.22 | **899.1** | **1,162.5** | – | 6,652 | [issue #24](https://github.com/iTroy0/Keyhole/issues/24) |
| Radeon 890M, integrated in a Ryzen AI 9 HX PRO 370, 62 GB of RAM (the GPU up to 42 GB of it), Linux | 0.1.22, UD-IQ2_XXS, the card's own tune | **73.1** | 4.87 | **281.9** | **254.4** | **262.4** | 10,240 | [issue #17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7915450344) |
| Radeon 890M, integrated in a Ryzen AI 9 HX PRO 370, one 48 GB module of RAM (16 GB of it set aside for the GPU), Linux | 0.1.22, UD-IQ2_XXS, the card's own tune | **40.8** | 4.87 | **205.2** | **194.7** | **178.7** | 10,240 | [issue #28](https://github.com/iTroy0/Keyhole/issues/28) |
| RX 7900 XTX 24 GB (driver 32.0.32031.5009), Ryzen 9 7950X, 64 GB of RAM | 0.1.24, UD-Q4_K_XL | **352.1** | 4.74 | **902.4** | **1,582.2** | **2,474.1** | 8,663 | [issue #29](https://github.com/iTroy0/Keyhole/issues/29) |
| The same PC | 0.1.24, UD-IQ4_XS | **389.7** | 4.38 | **2,799.6** | **1,868.1** | **2,769.8** | 10,240 | [issue #29](https://github.com/iTroy0/Keyhole/issues/29#issuecomment-8003180165) |
| The same PC | 0.1.27, UD-IQ4_XS | **418.8** | 4.38 | **2,988.7** | **1,962.1** | **2,989.1** | 10,240 | [issue #29](https://github.com/iTroy0/Keyhole/issues/29#issuecomment-8074948712) |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Core Ultra 7 265K, 47 GB of RAM | 0.1.25, UD-IQ4_XS | **322.4** | 4.14 | **1,678.1** | **1,609.9** | **2,536.8** | 5,948 | [issue #30](https://github.com/iTroy0/Keyhole/issues/30#issuecomment-8009440901) |
| The same PC | 0.1.25, UD-IQ4_XS, `KEYHOLE_MMA_FLOATS=1` and `KEYHOLE_TURN=1` | **324.6** | 4.18 | **1,726.2** | **1,645.4** | **2,654.9** | 5,887 | the same |
| The same PC | 0.1.26, UD-IQ4_XS | **335.6** | 4.16 | **1,231.7** | **1,177.7** | **2,571.1** | 5,744 | [issue #30](https://github.com/iTroy0/Keyhole/issues/30#issuecomment-8043755729) |
| RX 9070 XT 16 GB (driver 32.0.32031.5009), Ryzen 7 9800X3D, 31 GB of RAM | 0.1.27, UD-IQ4_XS | **359.0** | 4.37 | **1,507.5** | **1,655.2** | **2,703.8** | 5,957 | [issue #39](https://github.com/iTroy0/Keyhole/issues/39) |
| Radeon 740M, integrated in a Ryzen 5 220, 31 GB of RAM (the GPU up to 10 GB of it; driver 32.0.21032.4002) | 0.1.26, UD-Q2_K_XL, the card's own tune | **18.5** | 8.72 | **78.3** | **45.3** | **65.1** | 4,939 | [issue #37](https://github.com/iTroy0/Keyhole/issues/37) |

The long read is the first 16,384 tokens of the README's long prompt (`engine/fixtures/qwen-long-16k.bin`: `p100k.bin`'s
first 16,384, [archive/cards-history.md](archive/cards-history.md#the-engine-on-an-nvidia-card-an-rtx-4070-with-a-ryzen-7-9800x3d) says how that is made), read in the engine's own pieces of up to
2,048 as the app reads a long prompt, at the context of 32,768. The reference PC's, which the app compares with, are
release 0.1.26's: UD-IQ4_XS 2,082.90 with 6,360 experts in VRAM, UD-Q4_K_XL 2,123.79 with 5,051,
UD-Q5_K_M 1,993.62 with 4,591, UD-Q6_K_XL 2,002.93 with 4,021. In 0.1.19's row it is the engine's of 2026-12-20, after release 0.1.21, with 5,859 experts in VRAM. The code
prompt is read right after a load, when half of its time is a wait for the drive: it moves by up to a fifth from run to
run on one engine.

Each PC ran the release its row names. Against the reference PC on 0.1.19 too, and with nearly the same tokens a
pass (4.21 for 4.22), the RX 9070 XT's passes took about 17% less time; it read the code prompt 26% faster and the pieces of 300 23% faster, with 1,039 fewer experts in VRAM. With 0.1.16 (driver
32.0.32029.2010) the same PC wrote 309.3 tokens a second and read 1,312.0 and 1,026.9 with 5,795 experts in VRAM ([issue #14](https://github.com/iTroy0/Keyhole/issues/14)): 0.1.19 wrote 6.1% faster and read the
pieces of 300 17% faster with 363 fewer experts in VRAM, while the code prompt's read was 11% slower. That drop is not
explained: fewer experts in VRAM (other programs were open during the run), the newer driver and read kernels chosen on
an RDNA3 card are each possible, none measured. Where the 17% comes from is not measured either: by the makers'
ratings it moves 640 GB/s to the RX 7900 GRE's 576 at a higher clock, and the Ryzen 7 9800X3D (Zen 5) runs AVX-512 at
full width where the 7800X3D (Zen 4) takes it in two halves.

With 0.1.21 and the card's own tune (2026-12-19: reading +2.9% of the GPU's time kept, writing left at the defaults; the
matrix units on), the same PC wrote 2.6% faster than with 0.1.19, read the code prompt 27.0% faster and the pieces of 300
11.8% faster, with 398 more experts in VRAM. On the reference PC the release's prompt kernels gave 11.8% and 4.5% on those
two reads, without a tune ([reading.md](reading.md#the-four-sections-of-2026-12-19-together), "The four sections of 2026-12-19 together").
How much of the RX 9070 XT's gain is the kernels', the tune's and the extra experts' is not measured apart.

The RX 7900 XTX is the first card of 24 GB in the table, and UD-IQ4_XS on it is the fastest row. All 10,240 of that file's
experts fit its VRAM, so a token waits for neither the CPU nor the drive: against the reference PC on the same release and
file it wrote 34% faster with nearly the same tokens a pass (4.38 for 4.22), so its passes took 23% less time, read the pieces
of 300 26% and the 16,384 tokens 33% faster, and the code prompt, half of whose read the reference PC waits for the drive
(above), 3.3 times as fast. UD-Q4_K_XL does not fit whole: with 8,663 of its experts in VRAM for the reference PC's 5,058,
99.0% of a written token's picks from there, it wrote 31% faster, its passes also in 23% less time, and read the pieces of 300
24% and the 16,384 tokens 26% faster. There the code prompt was read 8% slower: that read waits for the drive, which gave this
load 2.88 GB/s; how much of the difference is the drive's is not measured. Both reports name the GPU itself as the limit; by
the makers' ratings it moves 960 GB/s to the RX 7900 GRE's 576. On 0.1.27 the same PC wrote UD-IQ4_XS 7.5% faster than on 0.1.24 and read 5.0 to 7.9% faster.

The RX 9070 XT beside a Core Ultra 7 265K is the table's first Intel processor. Against the reference PC on the same release and
file it wrote 9% faster, read the code prompt 90%, the 16,384 tokens 25% and the pieces of 300 5% faster, with 606 fewer
experts in VRAM; a tune found the engine's defaults best there ([issue #30](https://github.com/iTroy0/Keyhole/issues/30)).
Its second row has the two switches that read a long prompt as an RX 7600 to 7900 does by itself, which work on this card
since 0.1.25 and are its default in the release after it. Two runs each way, in the order without, with, with, without (the
rows are the second of each; [the first](https://github.com/iTroy0/Keyhole/issues/30#issuecomment-8006807144) had some 400 fewer experts in VRAM):
the 16,384 tokens were read 3.6 and 4.7% faster, the pieces of 300 2.5 and 2.2%, the code prompt 1.8 and 2.9%, and the reply was
written as fast (317.0 for 318.6 and 324.6 for 322.4), with 61 to 78 fewer experts in VRAM. Its third row is release 0.1.26,
where that way is this card's default, with no switch set: one run, the reply written 3 to 6% faster than in the four runs of 0.1.25, the
16,384 tokens read as fast as in them (2,444 to 2,655), and the pieces of 300 slower than in any (1,378.6 to 1,645.4). Why is not known.
On the reference PC the two releases read those pieces within 1.1% of each other (1,510.9 for 1,527.6).

The row of 0.1.27 beside a Ryzen 7 9800X3D is the fastest of an RX 9070 XT in the table for writing, the pieces of 300 and the 16,384 tokens. With no setting
changed, and with a tune that found the engine's defaults best, it wrote 16% faster than the reference PC did on 0.1.26, read the 16,384 tokens 30% and the pieces
of 300 10% faster, with 620 fewer experts in VRAM; the drive served 0.1% of the picks. So the slower pieces of 300 of the row before it are not this card's rule.

The Radeon 890M has no memory of its own: it holds all 10,240 experts, but in the PC's RAM, which moves at most 89.6 GB/s by its
rating to the RX 7900 GRE's 576. So its passes take 5.8 times as long (on 0.1.18, without 0.1.19's kernel shapes for AMD's cards). Before 32 GB were set aside for it in the BIOS and the
processor's cores were set to Linux's `performance` governor, the same PC wrote 34.2 tokens a second and read 174.4 and 101.6
([issue #17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7818575888)).

The Radeon 740M is the smallest GPU in the table: by AMD's specifications 4 compute units, where the 890M has 16 and the RX 7900 GRE 80.
It wrote a pass in some 470 ms, and the GPU's work took 90% of a written token's time. Its tokens a pass do not compare with the other rows': 8.72 is more than the 8 that a pass of the
drafting head's own drafts writes at most, so part of that reply was copied out of its own context. With a file of its owner's the same PC
wrote 5.5 tokens a second without a drafting head and 15.1 with one ([issue #36](https://github.com/iTroy0/Keyhole/issues/36), whose text now has the second run).

On Linux, an RX 9070 XT beside a Ryzen 9 5900X (Zen 3, DDR4-3200, PCIe 3.0) wrote as fast as the reference PC on 0.1.19
(274.1 tokens a second for 274.42), read the code prompt 3% slower and the pieces of 300 19% faster, with 181 more experts in VRAM. On
that PC two exact switches wrote 3.1% more together, `KEYHOLE_POOL_PIN=1` and `KEYHOLE_MADE_RUNS=8` (271.8 for 263.6 on
0.1.19's engine), and a drafting head of the release before 2026-12-07 cost a fifth of the writing (2.62 tokens a pass
for 4.21; [issue #24](https://github.com/iTroy0/Keyhole/issues/24)).

## Qwen3.8-Flash-Next

Release 0.1.15's engine (2026-12-16) as the app starts the file, the code prompt and a reply of 3,000 tokens with the
head ([archive/vs-llamacpp-history.md](archive/vs-llamacpp-history.md#keyhole-0115-the-releases-engine-2026-12-16), "Keyhole 0.1.15"). Its best, 0.1.3's of 2026-12-08, ran hours
after the file was written anew, when the drive read it at 6.21 GB/s ("Keyhole 0.1.3"):

```
env KEYHOLE_SPARE_GB=0.6 KEYHOLE_MMA=0 $E run $MFLASH $WARMQ $P --tokens 3000 --ctx 32768 --ram-gb 24 [--no-wait 0] --head $HEAD
```

| What | Result | Command or record |
|---|---|---|
| Writing, never waiting (`qwen`, the default) | **52.25 tok/s**; 61.47 on 0.1.3 | above, with `--no-wait 0` |
| Writing, exact (`qwen-exact`) | **29.58 tok/s**; 36.00 on 0.1.3 | above |
| Reading the code prompt | **196.03 tok/s** never waiting, 197.83 exact; 213.25 on 0.1.3 | above |
| Claude Code sessions, never waiting, with the head (2026-12-04) | **53.8 tok/s** over 26 requests and 58,032 tokens; 42.0 without the head | the server's log, summed ("How to repeat one"; `results/clients.md`) |
| The 8-bit file, exact (`qwen-q8`), 250 tokens | **11.3 tok/s**; the 4-bit file the same way, 21.6 | `KEYHOLE_TIMES=1 $E run $MQ8 $WARMQ $P --ctx 32768 --ram-gb 24 --follow KEPT.bin` (`results/files.md`) |
| llama.cpp b13358 on the same file | **5.36 tok/s** written (every expert on the CPU), the prompt read at 17.58: Keyhole writes 9.7 times as fast never waiting, 5.5 times exact, and reads 11 times as fast | `$L/llama-bench.exe -m $MFLASH -ngl 99 -ncmoe 48 -p 0 -n 64 -r 1 --no-warmup` (`results/vs-llamacpp.md`) |
| Exactness: 46 tokens against the lab's 32-bit reference | all 2,208 expert picks the same, KL 1.3e-9, hash `f6619eb5c28cdb77` | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still` ([CONTRIBUTING.md](../CONTRIBUTING.md) says how the check file is made) |
| Against llama.cpp on the same tokens | KL 8.42e-4 (its CPU backend) and 7.09e-4 (Vulkan), its two backends 5.42e-4 apart; the same most likely token at 46 of 46 | `$E against $MFLASH $WARMQ $F/qwen-ref-prose-tokens.bin PROSE-LLAMA-CPU.gguf PROSE-LLAMA-GPU.gguf` (`results/archive/exactness-history.md`, "Stage 1") |

Never waiting stands in for the experts neither VRAM nor RAM holds: 5.2% of a session's picks without the head, 5.9 to
6.7% with it; the mean KL from exact on the code reply is 1.58e-2 without the head, 1.63e-2 with it
([archive/now-to-0.1.25.md](archive/now-to-0.1.25.md), "How far from exact"). What each mode promises: [modes.md](../docs/modes.md).

## NemoChonk-Nano-95B-A7B

Exact, the only mode of this model, with its drafting head, at a context of 131,072 (the app's own choice) with 21 GB of RAM for experts and 0.6 GB of the GPU's memory left free.
How the model is computed and checked, and what its files are: [nemochonk.md](../docs/nemochonk.md).

**Ordinary requests**, through the server: a class to write, a question in prose, a page to write with a tool, a sum to think about, and two files of 6,107 tokens to review; 420 tokens
each, drawn at temperature 1.

| File | Written, tok/s over all five | By request | Tokens a pass | The two files read, tok/s | Experts in VRAM, and room for in RAM |
|---|---:|---:|---:|---:|---:|
| IQ3_XXS | **146.9** | 128.2 to 166.6 | 1.78 | 1,325 | 4,865 and 9,018 |
| IQ2_XXS | **171.3** | 153.8 to 192.4 | 1.78 | 1,360 | 6,721 and 11,978 |
| IQ2_XS | **164.1** | 147.5 to 175.6 | 1.84 | 1,378 | 5,947 and 10,770 |
| IQ2_S | **156.0** | 139.1 to 170.6 | 1.82 | 1,315 | 5,345 and 9,823 |
| IQ3_S | **127.2** | 108.0 to 142.0 | 1.85 | 1,329 | 4,331 and 8,327 |
| UD-Q4_K_XL | **63.0** | 55.3 to 72.4 | 1.82 | 1,092 | 2,801 and 6,267 |

The model has 14,336 experts and the drafting head 512. VRAM and RAM hold 94 of 100 of them in IQ3_XXS, 85 in IQ3_S, all in the three files of 2 bits and 61 of 100 in UD-Q4_K_XL, whose others are read from the drive as a
token picks them: that is what makes it slower.

A processor without AVX-512 takes longer for the experts in RAM, with the same text: over the class, the page and the review IQ3_XXS writes 131 tokens a second for 148 where the same Ryzen 7 7800X3D is held to AVX2
(`KEYHOLE_SIMD=avx2`).

**The app's own test**, for another PC to compare with: **Measure this PC** ([app.md](../docs/app.md), "The Engine screen") at a context of 32,768. A question about a file of code, 1,500 tokens of its
answer drawn with one seed, a tool's result of 1,197 tokens in pieces of 300, and a long read of 15,822 tokens; tokens a second.

| File | The answer | Tokens a pass | The question, 1,317 tokens | Pieces of 300 | The long read | Experts in VRAM |
|---|---:|---:|---:|---:|---:|---:|
| IQ3_XXS | **149.2** | 1.95 | 1,039 | 553 | 1,369 | 4,858 |
| IQ2_XXS | **198.3** | 2.29 | 1,247 | 881 | 1,383 | 6,731 |
| UD-Q4_K_XL | **70.7** | 2.06 | 376 | 138 | 1,369 | 2,802 |

**After long prompts**: the first 1,060, 6,579 and 12,177 tokens of a recorded coding session, not tracked, and 300 tokens written after each, the most likely one every time.

```
MN=models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf     # or $MG-IQ3_XXS.gguf
MG=models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO
MH=models/NemoChonk-Nano-95B-A7B-Preview-GGUF/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
env KEYHOLE_SPARE_GB=0.6 $E run $MN $F/nemo-warm-1200.bin PROMPT.bin --tokens 300 --ctx 131072 --ram-gb 21 --head $MH
```

| File | Prompt, tokens | Read, tok/s | 300 tokens written after it, tok/s | Tokens a pass |
|---|---:|---:|---:|---:|
| IQ3_XXS (37.0 GB) | 1,060 | 1,061.4 | 133.8 | 1.48 |
|  | 6,579 | 1,351.9 | 183.2 | 3.00 |
|  | 12,177 | 1,373.2 | 154.8 | 2.11 |
| IQ2_XXS (28.1 GB) | 1,060 | 1,237.0 | 149.8 | 1.39 |
|  | 6,579 | 1,394.7 | 220.9 | 3.03 |
|  | 12,177 | 1,412.9 | 179.1 | 2.10 |
| IQ2_XS (31.1 GB) | 1,060 | 1,224.9 | 149.5 | 1.47 |
|  | 6,579 | 1,407.5 | 205.8 | 2.91 |
|  | 12,177 | 1,426.9 | 168.8 | 2.00 |
| IQ2_S (34.1 GB) | 1,060 | 1,120.2 | 145.9 | 1.58 |
|  | 6,579 | 1,379.5 | 193.1 | 3.00 |
|  | 12,177 | 1,405.4 | 162.6 | 2.13 |
| IQ3_S (40.0 GB) | 1,060 | 923.2 | 116.4 | 1.44 |
|  | 6,579 | 1,388.1 | 153.0 | 3.00 |
|  | 12,177 | 1,418.6 | 129.9 | 1.99 |
| UD-Q4_K_XL (53.4 GB) | 1,060 | 324.9 | 62.9 | 1.65 |
|  | 6,579 | 1,229.8 | 72.8 | 3.00 |
|  | 12,177 | 1,347.3 | 65.0 | 2.04 |

One run each on 2026-12-26. The loads took 15 to 25 s (`loaded in ... s`), a file's first one some 10 to 20 s more, while the graphics driver compiles its kernels. The command prints for the prompt and for the
reply the share of the picks that came from VRAM, RAM and the drive, and the milliseconds a token waited for each.

## How to repeat one

**The quickest:** the app's **Measure this PC** on the Engine page, or `node app/bench.mjs` from a terminal, runs the
Qwen4-35B-A3B test above on your PC and gives a report to share ("Other PCs").

**From a terminal**, on a fresh clone with the model downloaded ([setup.md](../docs/setup.md), steps 1 to 5), with the tracked
fixtures and `ENV` from "Qwen4-35B-A3B" above:

```
E=engine/target/release/keyhole-engine.exe
F=engine/fixtures
MUX=models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
HEAD4Q=models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
MFLASH=models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf
env $ENV $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8   # 308.86 tok/s on 0.1.26
$E tokcheck $MFLASH $F/qwen-texts.bin                              # every text of the fixture (329 of 329) cut into tokens as llama.cpp cuts them
$E servecheck $MFLASH $F/qwen-requests.json $F/qwen-requests.bin   # 27 of 27 requests rendered as llama.cpp renders them
env KEYHOLE_SPARE_GB=0.6 KEYHOLE_MMA=0 $E run $MFLASH $F/qwen-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 24 --no-wait 0 --head models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf   # 52.25 tok/s on 0.1.15
```

The code prompt is the first 4,200 bytes of an earlier `engine/src/tiers.rs`. `KEYHOLE_TIMES=1` prints, before the
tok/s, the experts in VRAM, the picks by tier and the GPU's clock: compare those first. Never waiting, other experts in
VRAM write another text, and the text moves the tok/s (`results/quality.md`, "What a token that never waits still
waits for").

**Your own session's speed**, from the engine's log, `results/cache/code.log` (the app empties it at each start and
keeps the last one in `results/cache/logs`: [app.md](../docs/app.md)). It holds counts and seconds, never what was said:

```
python -I lab/logparts.py results/cache/code.log                               # a table by context length
grep -E '^(msg_|chatcmpl-)[0-9]+: [0-9]+ prompt tokens' results/cache/code.log   # a line a request: prompt tokens, kept, run in s, written in s, how it ended
awk 'match($0, /; [0-9]+ written in [0-9.]+ s/) { split(substr($0, RSTART + 2, RLENGTH - 2), f, " "); w += f[1]; s += f[4] } END { printf "%d tokens in %.0f s = %.1f tok/s\n", w, s, w / s }' results/cache/code.log
```

**llama.cpp on the same file.** Download `llama-b13358-bin-win-vulkan-x64.zip` from llama.cpp's release b13358 on
GitHub (SHA-256 `08af870f7cb0737cbf145788b9729a9685e4712ef1579928b710ee9ca75af2b8`), unpack it into
`tools/llama.cpp/b13358-vulkan`, then run the `llama-bench` lines above.
