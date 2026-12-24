# Other cards and PCs, and Linux: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [cards.md](../cards.md).

## The engine on an NVIDIA card: an RTX 4070 with a Ryzen 7 9800X3D

**Status:** measured on 2026-12-13, one run at a time with nothing else on the GPU but the desktop, on a PC other than
`rig.json`'s (below). This is the first time the engine has run on an NVIDIA card. Release 0.1.12's engine (the zip's
`bin/keyhole-engine.exe`) gave the speeds, and `main` at 0.1.12 built with Rust 1.100.1 gave the tests. Every run
ended without a fault. The unit tests all pass. `kbench rewrites` ends with `THE BITS DIFFER`, and only the delta
rule's rewrites differ (below, "The checks run").

| Part | This PC | `rig.json`'s |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4070, 12 GB, Ada (AD104), Vulkan through wgpu; driver 621.14; PCIe Gen4; a 200 W limit | RX 7900 GRE, 16 GB, RDNA3 |
| VRAM the driver gave the engine | 11.21 to 11.47 GB (the desktop held about 1.2 GB of the card) | 15.46 to 15.86 GB |
| CPU | Ryzen 7 9800X3D, 8 cores, 16 threads, Zen 5: AVX-512 | Ryzen 7 7800X3D, AVX-512 |
| RAM | 32 GB | 32 GB of DDR5-6000 |
| Drive | NVMe; the model's file read at 1.59 GB/s at the load (the engine's own line) | 5 to 6.6 GB/s |
| OS | Windows 11 | Windows 11 |

### The commands

Variables as in [README.md](../README.md) and [docs/benchmarks.md](../../docs/benchmarks.md), with the app's settings for
the file, exactly those of `docs/benchmarks.md`'s 0.1.12 table:

```
ENV="KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1"
env $ENV $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8                 # writing
env $ENV $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --batch S                     # a tool's result, S = 150, 300
KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share   $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q   # a long read
```

`$HEAD4Q` was made on this PC with `$E make head-q4` from the 8-bit head. Its SHA-256 is the catalog's,
`f4d475ad5dfb93a65c66a454fcb35ffa0fb6004278104513bdcdd9c05eb39988`. `wiki-1200.bin` and `p100k.bin` are not tracked,
so they were made again as `docs/benchmarks.md` describes them. `wiki-1200.bin` is the first 1,200 tokens of the first
article of WikiText-2's test set (`wikitext-2-raw-v1`, "Robert Boulter"). `p100k.bin` is the first 100,000 tokens of
`docs/*.md` and then `engine/src/`'s Rust files, each in the order of their names, as `main` held them at 0.1.12. Both
went through `$E tokens $MUX @TEXT OUT`. They may not be the same bytes as the lab's, so the two reads compare only
roughly.

### The speeds

Qwen4-35B-A3B's UD-IQ4_XS, release 0.1.12's engine, one run each unless a row says more. `rig.json`'s column is
`docs/benchmarks.md`'s row for the same release:

| What | RTX 4070 | `rig.json`'s PC | |
|---|---:|---:|---:|
| Writing: the code prompt's reply of 3,000 tokens | **108.97 tok/s**; 106.56 again, 104.69 with `KEYHOLE_TIMES=1` | 249.84 | 0.44 |
| Tokens a pass with the head | 4.21 (713 passes), 4.22 (711) | 4.22 | |
| Experts in VRAM at the load | 4,343 | 6,469 | 0.67 |
| Picks that VRAM served while writing | 91.3 to 91.4% | 96% | |
| A tool's result: 1,200 tokens in pieces of 150 | **368.99 tok/s** | 669.48 | 0.55 |
| A tool's result: in pieces of 300 | **427.43 tok/s** | 829.78 | 0.52 |
| A long read: 100,000 tokens at a context of 131,072 | **512.57 tok/s** (195.1 s) | 1,448.18 | 0.35 |
| Reading the code prompt, 1,354 tokens | 208.20, 274.59 and 109.45 tok/s in the three writing runs | | |

The code prompt's reads moved with the load. The drive gave 1.59 GB/s, and in the run that read at 109.45 the prompt
still waited for experts on their way from the SSD (`SSD 6.1` ms a token in its line). The writing did not: 0.0% of
its picks were read from the SSD.

### Where a written token's time goes

The code reply with `KEYHOLE_TIMES=1` (104.69 tok/s), set beside the RX 9070 XT's 600-token run of
[../writing.md](../writing.md#host-time-behind-a-written-token-on-an-rx-9070-xt-and-a-ryzen-9-5900x) (106.90 tok/s at `f5f837d`), the other card that writes about as fast:

| ms a token, on the GPU's clock | RTX 4070 | RX 9070 XT |
|---|---:|---:|
| the layers up to their picks | 2.61 | 2.23 |
| their shared and VRAM experts | **2.88** (30 us a layer, 9.0 us a VRAM expert) | 1.19 |
| idle until the CPU's sums | 0.51 | 2.34 |
| the output | 0.36 | 0.38 |

On the CPU's clock: 32.1 us an expert and 9 us a call (`rig.json`'s PC 27.5 and 25; the 5900X's 53 to 68). The CPU had
its sums ready before the GPU needed them for all but 0.51 ms of a token. On this card the speed is held by two things
the CPU does not touch:

- **The VRAM.** 12 GB held 4,343 experts where 16 GB holds 6,469, so 8.6 to 8.7% of picks went to the CPU instead of
  about 4%.
- **The VRAM experts' kernels.** They took 2.88 ms a token, 2.4 times the RX 9070 XT's 1.19 at much the same speed of
  writing. The layers before the picks took 2.61 ms against 2.23, so those were only 17% slower. The experts' kernels
  are where NVIDIA would pay first.

The engine also said at each load that a prompt's pieces do not keep the GPU busy while they wait for the CPU,
because the card has no `VK_AMD_device_coherent_memory`. That is an AMD extension, and the reads above ran without it.

### The checks run

| Check | Result |
|---|---|
| `cargo build --release --manifest-path engine/Cargo.toml` (Rust 1.100.1, MSVC) | `Finished`, 1 min 05 s; one warning in `kbench` |
| `cargo test --release --no-fail-fast --manifest-path engine/Cargo.toml` | **235 passed, 0 failed**, 1 ignored (`qwen4::keep::tests::a_run_after_a_failed_one_computes_what_a_fresh_one_does`, ignored in the source) |
| `engine/target/release/kbench.exe rewrites` | ends with **`THE BITS DIFFER`** (14 s) |

**What `kbench rewrites` found.** Every other rewrite gave its reference's bits: 0 words differ for the VRAM experts
against `4dce6f9`, every Q8_0, IQ4_NL and bf16 matrix at 2, 5 and 8 positions, every attention kernel, and the short
runs' attention by class. The `select` lines show 0 chosen blocks differ. Only the delta rule differs, at every length
from 1 to 300 positions, with 1 copy and with 8. `delta_runs`, `delta_pieces`, `delta_chunks`, the relay of a position
at a time, and the relays of 2, 4 and 8 all give the same output and state as each other. Against `DELTA` they differ
in 65 to 75% of the output's words (2,832 of 4,096 at 1 position, 911,759 of 1,228,800 at 300). They also differ in 5
to 60% of the state's words. The one rewrite that gives `DELTA`'s bits is "the state asked for first".

The line counts words that differ, not by how much, so this record cannot tell rounding from a fault. Two things point
to rounding: every rewrite agrees with every other, and the head keeps as many drafts a pass as on `rig.json`'s PC
(4.21 to 4.22 for 4.22). On this card the gates' hashes would then not be `rig.json`'s, as [limits.md](../../docs/limits.md)
already allows for other cards. The model gates' check files were not on this PC, so no gate was run.

### Not checked

- The other files (UD-Q4_K_XL, UD-Q5_K_M, UD-Q6_K_XL, the 8-bit and 4-bit-experts files), Qwen3.8-Flash-Next, and
  llama.cpp on this card.
- How far apart the delta rule's two results are, and which one the engine runs on this card.
- A served session in the app (the app ran on this card before the runs, and its log shows a request written at
  83.3 tok/s at a context of 98,304, with thinking, but that is not a benchmark).
- A second run of the reads.

## A second PC: RX 9070 XT (RDNA4) and Ryzen 9 5900X (no AVX-512)

### Tried here and not kept

- **The CPU's threads** (`KEYHOLE_THREADS`, a switch built for this and taken out): with the pool on
  20 threads (24 less FREE), 16, 12, 10 and 8 in one job, the code reply 120.23 and 120.71, 120.88,
  121.37 and 121.17, 118.60 and 117.16 tok/s; 12 threads 0.8 tok/s faster, about the runs' spread, and
  the CPU's experts 37 us a call and 57 an expert for 41 and 53. Not a lever on this CPU.
- **UD-IQ4_XS's experts by expert on the matrix units** (`KEYHOLE_KQ_ROWS=0`, which leaves the row
  kernel and so lets `open.rs` give them the units), the 17,814-token read, two of each in turn: read
  at 778.13 and 750.42 tok/s for the row kernel's 774.17 and 766.93. As on the RX 7900 GRE
  (`docs/negative-results.md`): the row kernel here took 0.59 to 0.66 us a pair in pieces of 2,048.
- **The scratch from RAM at the default load** (a share for `scratch_copied`'s third, built and taken
  out): the GPU took the store's 13.9 GB in 6.27 s and the scratch was laid out from RAM from position
  4,096, but no expert went through it ("for the scratch: reads 0.0") and the read was 759.71 and
  772.05 tok/s for 781.97 and 768.56: at this load the scratch has no slots in VRAM. A read here waits
  for the CPU (a piece-layer of 2,048: the CPU's experts 54 to 60 ms, the GPU's part 26), so putting
  RAM's experts through the GPU would need the scratch's room taken from VRAM's experts. Tried since:
  [../reading.md](../reading.md#a-long-read-on-the-rx-9070-xt-the-balances-prices-and-the-scratchs-room-2026-12-13) (the room costs more than it gives; the balance's
  prices for this PC read 31% faster, by no longer lending the CPU VRAM's experts).
- `$K kq` stopped with an illegal instruction on this CPU: its plain read of the experts (`sum`) was
  AVX-512 code only. It now has an AVX2 form; see "kbench on this PC" above.

## The CPU's kernels with AVX2: the same bits, 3 to 5% slower on the reference PC

### Tried and dropped: a decode by shifts

A decode with fewer shuffles: the block's 16 bytes in both halves of a register, one byte shuffle
placing each weight's code at byte 4m + p (the code of weight m + 8p), the nibbles masked, one
lookup of the 32 levels, then each vector of 8 out of the 32-bit lanes by two shifts and a
conversion. It gives the same bits (`kbench kernel` held them), and is slower on this processor
(`KEYHOLE_SIMD=avx2 kbench kernel`, the same build with either decode): in the cache 2.124 and 2.189
ns a block for 1.680 and 1.737; from RAM 49.1 us an expert on 8 threads for 42.7, 63.2 on 6 for
50.8. Why was not looked into; on another processor the two may rank otherwise. Taken out.

### What was not checked

- A processor without AVX-512. Its cores may run the AVX2 kernel faster or slower against their
  RAM than this one does, so the ratio above may not hold there; what holds is the bits (the unit
  test runs on any processor with AVX2).
- The plain-code path's speed (it is the old fallback, unchanged), and `KEYHOLE_SIMD=scalar` beyond the
  unit tests' scalar references.
- Taking 8 vectors at once on the AVX2 path against 4.
