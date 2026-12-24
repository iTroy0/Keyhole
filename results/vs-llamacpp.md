# Beside llama.cpp, and each release's speeds

Keyhole and llama.cpp on the same PC, files and prompts, and each release's own runs. The table a reader wants first: [docs/benchmarks.md](../docs/benchmarks.md).

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/vs-llamacpp-history.md).

- On UD-IQ4_XS release 0.1.26 writes 308.86 tok/s where llama.cpp b13358's best placement writes 54.98, 5.6 times as fast, and reads 100,000 tokens 11.6 times as fast ([each release](#each-release-on-its-day), [llama.cpp](#llamacpp-b13358-2026-12-16)).
- llama.cpp's own drafting wrote slower there than none ([its drafts](#llamacpp-b13358-2026-12-16)).
- Compare releases in one sitting, in both orders: two runs of one engine differ by 1 to 7%.

## Keyhole and llama.cpp on the same PC, the same files and the same prompt (2026-12-05 and 2026-12-16; Keyhole also 2026-12-08 to 2026-12-23)

### Each release on its day

What `app/release/measure.mjs` measures of a release's own engine, each Qwen4-35B-A3B file as its app starts it, with nothing else
running on the PC: the code reply of 3,000 tokens written, right after its prompt of 1,354 is read; 1,200 tokens of an article read
in pieces of 150 and of 300; 16,384 tokens read; all at a context of 32,768; and 100,000 tokens read at 131,072. The release before
it runs UD-IQ4_XS in the same sitting, since a number of another day does not compare. All in tok/s, each run's; the tokens a
pass, the experts in VRAM and the prompt are the faster writing run's. The rows of 0.1.25 and of 0.1.24 beside it are from the section below.

| Release | Date | File | Written | Tokens a pass | Experts in VRAM | The code prompt | Pieces of 150 | Pieces of 300 | 16,384 tokens | 100,000 tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1.26 | 2026-12-24 | UD-IQ4_XS | 308.86, 305.90 | 4.22 | 6,577 | 983.40 | 1,215.67 | 1,407.73, 1,510.93 | 2,033.46, 2,082.90 | 2,276.36 |
| 0.1.26 | 2026-12-24 | UD-Q4_K_XL | 315.68, 317.99 | 5.62 | 5,200 | 929.21 | 1,084.89 | 1,282.61 | 2,123.79 | 2,084.03 |
| 0.1.26 | 2026-12-24 | UD-Q5_K_M | 272.19, 270.34 | 6.73 | 4,736 | 808.13 | 1,095.77 | 1,345.80 | 1,993.62 | 1,987.08 |
| 0.1.26 | 2026-12-24 | UD-Q6_K_XL | 223.71, 224.88 | 5.96 | 4,152 | 780.66 | 953.35 | 1,170.04 | 2,002.93 | 1,910.09 |
| 0.1.25, beside 0.1.26 | 2026-12-24 | UD-IQ4_XS | 293.45, 293.11 | 4.21 | 6,415 | 1,000.16 | – | 1,465.51, 1,463.76 | 2,074.17, 2,090.77 | – |
| 0.1.25 | 2026-12-23 | UD-IQ4_XS | 296.26, 296.45 | 4.22 | 6,554 | 881.09 | 1,267.94, 1,233.73 | 1,527.63, 1,527.41 | 2,034.34, 1,964.23 | 2,166.06, 2,195.43 |
| 0.1.25 | 2026-12-23 | UD-Q4_K_XL | 279.26, 281.78 | 4.69 | 5,188 | 1,093.71 | 1,054.86 | 1,254.38 | 2,107.97, 2,102.21 | 2,000.05 |
| 0.1.25 | 2026-12-23 | UD-Q5_K_M | 249.54, 249.16 | 5.57 | 4,725 | 850.80 | 1,075.39 | 1,322.42 | 1,921.15, 1,911.18 | 1,895.07 |
| 0.1.25 | 2026-12-23 | UD-Q6_K_XL | 205.26, 215.53 | 5.20 | 4,163 | 866.46 | 950.84 | 1,202.83 | 1,878.00, 1,950.22 | 1,831.30 |
| 0.1.24, beside 0.1.25 | 2026-12-23 | UD-IQ4_XS | 291.69, 291.85 | 4.22 | | | 1,155.32, 1,189.42 | 1,392.34, 1,405.69 | 2,099.05, 1,961.35 | 2,139.72, 2,133.48 |

### Keyhole 0.1.25, the release's engine, beside 0.1.24's (2026-12-23)

The engine of the 0.1.25 release's zip (`keyhole-engine.exe`, SHA-256 `86b3e02ab2872acb...`) and release 0.1.24's own
(`434469b2618188d1...`) in one sitting, each Qwen4-35B-A3B file as its release's app starts it, with the commands, the files,
the inputs and the driver of "Keyhole 0.1.24" below. Other programs held less of the card than on 2026-12-22, so both engines had
2 to 4% more experts in VRAM than that table's.

| File | writing, the code reply of 3,000 tokens (experts in VRAM; tokens a pass; the 1,354-token prompt read) | pieces of 150; of 300 | 16,384 tokens (experts in VRAM) | the 100,000-token prompt at 131,072 |
|---|---|---|---|---|
| UD-IQ4_XS | **296.26, 296.45** tok/s (6,554; 4.22; 851.51, 881.09) | 1,267.94, 1,233.73; 1,527.63, 1,527.41 | 2,034.34, 1,964.23 (6,337) | **2,166.06, 2,195.43** (5,886) |
| UD-Q4_K_XL | **279.26, 281.78** (5,188; 4.69; 878.55, 1,093.71) | 1,054.86; 1,254.38 | 2,107.97, 2,102.21 (5,030) | **2,000.05** (4,663) |
| UD-Q5_K_M | **249.54, 249.16** (4,725; 5.57; 850.80, 849.36) | 1,075.39; 1,322.42 | 1,921.15, 1,911.18 (4,579) | **1,895.07** (4,246) |
| UD-Q6_K_XL | **205.26, 215.53** (4,104, 4,163; 5.21, 5.20; 755.47, 866.46) | 950.84; 1,202.83 | 1,878.00, 1,950.22 (4,033) | **1,831.30** (3,735) |
| the 4-bit-experts file | | | | **1,882.74** (5,438) |

**Against 0.1.24's engine in the same sitting**, tok/s, UD-IQ4_XS in the order 0.1.24, 0.1.25, 0.1.25, 0.1.24 within a job, the
pieces in two such jobs; the other files' writing on 0.1.24 after 0.1.25's:

| | 0.1.24 | 0.1.25 | the means |
|---|---|---|---|
| the code reply, written: UD-IQ4_XS | 291.69, 291.85 | 296.26, 296.45 | +1.6% |
| UD-Q4_K_XL | 276.60, 277.10 | 279.26, 281.78 | +1.3% |
| UD-Q5_K_M | 238.02, 237.08 | 249.54, 249.16 | +5.0% |
| UD-Q6_K_XL | 204.70, 204.81 | 205.26, 215.53, 217.55, 216.23 | +4.3% |
| twenty-four drawn replies served, UD-IQ4_XS | 202.17 | 204.08 | +0.9% |
| 100,000 tokens at 131,072, UD-IQ4_XS | 2,139.72, 2,133.48 | 2,166.06, 2,195.43 | +2.1% |
| 16,384 tokens, UD-IQ4_XS | 2,099.05, 1,961.35 | 2,034.34, 1,964.23 | -1.5%, less than two runs differ |
| pieces of 150, UD-IQ4_XS | 1,155.32, 1,189.42, 1,261.26, 1,264.97 | 1,267.94, 1,233.73, 1,142.53, 1,265.78 | +0.8%, less than two runs differ |
| pieces of 300, UD-IQ4_XS | 1,392.34, 1,405.69, 1,477.62, 1,522.75 | 1,527.63, 1,527.41, 1,455.16, 1,480.62 | +3.3%, less than two runs differ |

Each file's code reply is one text on both engines, in as many passes, so what differs is a pass's time. UD-Q6_K_XL's first
run on 0.1.25 had 59 experts fewer in VRAM than the others. The files of larger experts gain more: there the CPU computes
more of them, and this release's writing packs the experts on their way into VRAM while the CPU has nothing else to do
([writing.md](writing.md#a-long-runs-commands-the-moves-gaps-and-a-draft-step-without-its-checks-2026-12-22), "A long run's commands, the moves' gaps and a draft step without its checks"). A drawn
reply's pass took 10.77 ms for 11.00, with 2.22 tokens for 2.24. A long read's gain is in
[reading.md](reading.md#the-mixers-down-products-each-subgroup-by-itself-and-a-mixers-first-two-kernels-in-turns-2026-12-23), "The mixers' down products": 1.8% by the GPU's clock on the 16,384 tokens, where the clock on
the wall moves by up to 7% from run to run.

**Deep in a long chat** (`lab/writeon.py`, 50 seconds in a chat of 113,000 tokens, in the order 0.1.24, 0.1.25, 0.1.25, 0.1.24)
the two engines wrote other texts, 272.4 and 274.3 tok/s at 4.34 and 4.36 tokens a pass for 305.0 and 307.0 at 5.10 and 5.17, which do
not compare. The five minutes a side of 2026-12-22 do, 4.90 tokens a pass on both: 289.4 tok/s for 301.4 and 300.1.

**The gates.** This engine printed the hash of record on all nineteen files of Qwen4-35B-A3B's stock weights, a token at a
time and in a batch of 46 (38 runs of `verify --vram-gb 9 --still`), and Flash-Next's `16771c64595339a2` both ways; in a long
piece's kernels (`KEYHOLE_MMA_FROM=16 ... --batch 46 --long 1`) UD-IQ4_XS's `8f8134b1e8640777` and the 8-bit file's
`3b5addfe27f26683`; `tokcheck` 329 of 329 and `servecheck` 27 of 27.

**Not checked:** the other files' reads on 0.1.24 in this sitting; drawn replies on another file than UD-IQ4_XS; Flash-Next's
speed; llama.cpp again; other PCs. The logs and the scripts that ran them are in `results/cache/release/0.1.25-measure/` (not in git).

### llama.cpp b13358 (2026-12-16)

llama.cpp build b13358 (`08c00f2be`), the newest on this day, its prebuilt Vulkan build for Windows
(`tools/llama.cpp/b13358-vulkan`); its latest release marked stable, v1.1.1, is b12977, the build of the sections below. The
AMD driver of the day, Vulkan with cooperative matrices (`KHR_coopmat`), llama.cpp's CPU code for Zen 4 and its default of 8
threads. Four of unsloth's Qwen4-35B-A3B files and Flash-Next's IQ4_NL, one run a cell, as in "The sitting of 2026-12-05",
the same day as "Keyhole 0.1.15" below. `llama-bench` times the prompt (`pp`) and the writing (`tg`) as separate tests, the
writing from an empty context.

```
L=tools/llama.cpp/b13358-vulkan
# each Qwen4-35B-A3B file (MUX): its automatic fit, then experts on the CPU for some layers, three placements a rig job
$L/llama-bench.exe -m MUX -fitt 1024 -p 1354 -n 250 -r 1
$L/llama-bench.exe -m MUX -ngl 99 -ncmoe A,B,C -p 1354 -n 250 -r 1
# a tool's result in pieces of 150 and of 300, at the file's best placement for the prompt (one rig job a file)
$L/llama-bench.exe -m MUX PLACEMENT -p 1200 -n 0 -b 150 -ub 150 -r 1
$L/llama-bench.exe -m MUX PLACEMENT -p 1200 -n 0 -b 300 -ub 300 -r 1
# the long read, UD-IQ4_XS only (a long rig job)
$L/llama-bench.exe -m MUX -ngl 99 -ncmoe 16 -p 100000 -n 0 -r 1 --no-warmup
# Qwen3.8-Flash-Next, IQ4_NL (a long rig job each)
$L/llama-bench.exe -m MFLASH -fitt 1024 -p 1354 -n 0 -r 1 --no-warmup
$L/llama-bench.exe -m MFLASH -fitt 1024 -p 0 -n 128 -r 1 --no-warmup
$L/llama-bench.exe -m MFLASH -ngl 99 -ncmoe 48 -p 0 -n 64 -r 1 --no-warmup
```

#### The numbers

| File | writing 250 tokens, its best | reading the 1,354-token prompt, its best | a tool's result in pieces of 150, 300 | the 100,000-token prompt |
|---|---|---|---|---|
| UD-IQ4_XS | **54.98** tok/s (`-ncmoe 14`); b12977 45.53 (`-ncmoe 18`) | **622.92** (`-ncmoe 16`); b12977 674.49 (its fit) | 258.01, 420.26 (`-ncmoe 16`) | **196.76** (`-ncmoe 16`) |
| UD-Q4_K_XL | **43.94** (`-ncmoe 20`) | **530.44** (its fit) | 279.52, 442.11 (its fit) | not run |
| UD-Q5_K_M | **36.76** (`-ncmoe 22`) | **381.12** (`-ncmoe 24`) | 176.37, 297.07 (`-ncmoe 24`) | not run |
| UD-Q6_K_XL | **34.34** (`-ncmoe 24`) | **238.81** (`-ncmoe 24`) | 139.24, 166.26 (`-ncmoe 24`) | not run |

**Against Keyhole 0.1.15** (the next section, the same day; Keyhole's writing is the code reply of 3,000 tokens after the
prompt, with its drafting head, the better of two runs; its pieces follow a warm-up prompt; its long read is at a context of
131,072):

| File | writing | pieces of 150 | pieces of 300 | the 100,000-token prompt |
|---|---|---|---|---|
| UD-IQ4_XS | 252.61 / 54.98 = **4.6x** | 668.73 / 258.01 = **2.6x** | 832.06 / 420.26 = **2.0x** | 1,445.45 / 196.76 = **7.3x** |
| UD-Q4_K_XL | 249.84 / 43.94 = **5.7x** | 817.92 / 279.52 = **2.9x** | 917.10 / 442.11 = **2.1x** | |
| UD-Q5_K_M | 221.56 / 36.76 = **6.0x** | 790.28 / 176.37 = **4.5x** | 903.00 / 297.07 = **3.0x** | |
| UD-Q6_K_XL | 193.72 / 34.34 = **5.6x** | 810.23 / 139.24 = **5.8x** | 929.20 / 166.26 = **5.6x** | |

The Keyhole 0.1.15 section has no 1,354-token prompt read of these files, so the prompt has no ratio here. The long reads of
UD-Q4_K_XL, UD-Q5_K_M and UD-Q6_K_XL were not run this time; UD-IQ4_XS's took 508 s, and its placement was the prompt's
best at 1,354 tokens, not swept at 100,000. The README's table divides the last release's numbers
("Each release on its day", above) by these, which ran on the AMD driver before the one those runs had. With 0.1.25's: 296.45 / 54.98 = 5.4x, 281.78 /
43.94 = 6.4x, 249.54 / 36.76 = 6.8x and 215.53 / 34.34 = 6.3x written, 2.8x (UD-Q4_K_XL's pieces of 300) to 7.2x
(UD-Q6_K_XL's) on the pieces, and 2,195.43 / 196.76 = 11.2x on the long read. With 0.1.24's it was 5.3x, 6.1x, 6.2x and 5.8x
written, 2.9x to 7.3x on the pieces and 10.8x on the long read, with 0.1.19's 5.0x, 5.9x, 6.1x and 5.7x, 2.2x to 5.9x and 7.9x.

#### Every placement

The prompt (`pp1354`) and the writing (`tg250`) in tok/s, in the order of the placements, not the order run. "Its fit" is
`-fitt 1024`; at a context of 2,048, `llama-fit-params` gives it as every layer on the GPU with the experts of the last
layers on the CPU: of layers 29 to 39 and two of layer 28's three matrices for UD-IQ4_XS, 25 to 39 and all of 24 for
UD-Q4_K_XL, 21 to 39 and layer 20's down matrix for UD-Q5_K_M, 18 to 39 for UD-Q6_K_XL. (Its list names layer 40 too, the
next-token layer these files carry, which llama.cpp does not load without its drafting.) `-ncmoe N` keeps the experts of
the first N layers on the CPU.

| UD-IQ4_XS | the prompt | written | b12977, the prompt | b12977, written |
|---|---|---|---|---|
| its fit | 280.26 | 38.05 | **674.49** | 28.74 |
| `-ngl 99 -ncmoe 12` | 247.14 | 51.57 | | |
| `-ncmoe 14` | 230.17 | **54.98** | 535.99 | 38.27 |
| `-ncmoe 16` | **622.92** | 53.21 | | |
| `-ncmoe 18` | 555.22 | 48.52 | 470.17 | **45.53** |
| `-ncmoe 20` | 541.92 | 47.72 | | |
| `-ncmoe 22` | 415.91 | 43.84 | 472.53 | 39.77 |

| UD-Q4_K_XL | the prompt | written |
|---|---|---|
| its fit | **530.44** | 21.94 |
| `-ngl 99 -ncmoe 16` | 176.74 | 35.31 |
| `-ncmoe 18` | 181.20 | 36.69 |
| `-ncmoe 20` | 172.65 | **43.94** |
| `-ncmoe 22` | 443.04 | 41.95 |
| `-ncmoe 24` | 399.97 | 38.72 |
| `-ncmoe 26` | 434.03 | 37.70 |

| UD-Q5_K_M | the prompt | written |
|---|---|---|
| its fit | 162.14 | 19.97 |
| `-ngl 99 -ncmoe 20` | 143.97 | 36.10 |
| `-ncmoe 22` | 333.21 | **36.76** |
| `-ncmoe 24` | **381.12** | 35.45 |
| `-ncmoe 26` | 334.27 | 33.54 |
| `-ncmoe 28` | 311.00 | 32.55 |

| UD-Q6_K_XL | the prompt | written |
|---|---|---|
| its fit | 135.79 | 14.49 |
| `-ngl 99 -ncmoe 20` | 115.13 | 28.76 |
| `-ncmoe 22` | 104.36 | 27.94 |
| `-ncmoe 24` | **238.81** | **34.34** |
| `-ncmoe 26` | 211.98 | 32.71 |
| `-ncmoe 28` | 214.10 | 30.79 |
| `-ncmoe 32` | 177.98 | 28.76 |

Against b12977 on UD-IQ4_XS, the best writing is 20.8% faster (54.98 for 45.53), at a placement with four fewer layers'
experts on the CPU, and the best prompt 7.6% slower (622.92 for 674.49); the automatic fit reads the prompt at 280.26, 58%
below b12977's fit, and writes 32% faster than it. On each file, one or two layers fewer on the CPU than the prompt's best
placement, the prompt reads at a third to a half of its best (UD-IQ4_XS at `-ncmoe 14`, UD-Q4_K_XL at 20, UD-Q5_K_M at 20,
UD-Q6_K_XL at 22), while the writing there is at or near its best: a placement that writes fastest reads a prompt slowly. That
the card's memory then spills into system memory (Windows lends a card system memory, read over PCIe) is a guess; it was not
looked into. The automatic fit of UD-Q5_K_M and UD-Q6_K_XL wrote at 19.97 and 14.49 tok/s, half of their `-ncmoe`
placements; why was not looked into either. UD-Q6_K_XL's file (48.62 GiB) is larger than the PC's 32 GB of RAM; whether
its CPU part was read from the drive during the runs was not checked.

#### Qwen3.8-Flash-Next

| llama.cpp, Flash-Next IQ4_NL | b13358 | b12977 | Keyhole 0.1.15 / b13358 |
|---|---|---|---|
| `-fitt 1024`, the prompt of 1,354 tokens | 17.58 tok/s | 21.52 | 196.03 to 197.83 / 17.58 = **11.2 to 11.3x** |
| `-fitt 1024`, 128 tokens written | 4.61 | 4.32 | |
| `-ngl 99 -ncmoe 48` (every expert on the CPU), 64 tokens written | **5.36** | 5.28 | never waiting 52.25 / 5.36 = **9.7x**; exact 29.58 / 5.36 = **5.5x** |

The prompt read 18.3% slower than b12977's, the writing 6.7% and 1.5% faster. The drive's rate was not measured with these
runs.

#### Its server's drafting

`llama-bench` does not draft; its server does. UD-IQ4_XS at its best writing placement, the code prompt's tokens sent once
to `/completion` (`{"prompt": [the 1,354 tokens], "n_predict": 250, "temperature": 0, "cache_prompt": false}`), a rig job
each, the drafting at the server's defaults (3 tokens drafted at most):

```
$L/llama-server.exe -m MUX -ngl 99 -ncmoe 14 -c 4096 -np 1 --port 8097
$L/llama-server.exe -m MUX -ngl 99 -ncmoe 14 -c 4096 -np 1 --port 8097 -md $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf -ngld 99 --spec-type draft-mtp
$L/llama-server.exe -m MUX -ngl 99 -ncmoe 14 -c 4096 -np 1 --port 8097 -md $MAIN/models/Qwen4-35B-A3B-GGUF/dflash-Qwen4-35B-A3B-Q4_K_M.gguf -ngld 99 --spec-type draft-dflash
```

| llama-server, UD-IQ4_XS, `-ncmoe 14` | the prompt, tok/s | written, tok/s | drafts kept |
|---|---|---|---|
| without a draft | 216.83 | **46.12** | |
| the 4-bit drafting head (`draft-mtp`) | 289.39 | 34.47 | 168 of 242 |
| the DFlash draft (`draft-dflash`; the server took it as `draft-dflash2`, block size 8) | 155.69 | 38.13 | 146 of 305 |

Neither draft writes faster than the server without one, nor than `llama-bench`'s 54.98, which stays llama.cpp's best
writing here. b12977's server at `-ncmoe 18` wrote 43.86 without a draft and 32.43 with the 4-bit head. Without a draft the
server writes after the 1,354-token prompt, where `llama-bench` writes from an empty context: 46.12 against 54.98 at the same
placement. The two drafted replies part from the undrafted one at the same place, the 185th character, and agree with each
other over the 600 characters kept. Before loading the DFlash draft the server logged that the draft's memory could not be
measured and that it fitted without it.
