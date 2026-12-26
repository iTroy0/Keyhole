# Benchmarks

Tokens a second, on one PC unless a row says another: **RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB of RAM, Windows 11.** Compare
yours with **Measure this PC** on the app's Engine page. The commands, the records and what explains the differences:
[results/benchmarks.md](../results/benchmarks.md).

[Qwen4-35B-A3B](#qwen4-35b-a3b) · [NemoChonk-Nano-95B-A7B](#nemochonk-nano-95b-a7b) · [Qwen3.8-Flash-Next](#qwen38-flash-next) ·
[Other PCs](#other-pcs) · [The reference PC](#the-reference-pc) · [How to repeat one](#how-to-repeat-one)

## Qwen4-35B-A3B

Keyhole 0.1.26 and llama.cpp b13358 (Vulkan, its best placement) on the same files. Keyhole's output is exact.

| File | Writes | llama.cpp | | Reads a tool's result | llama.cpp | | Reads 100,000 tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| **UD-IQ4_XS**, 32 GB | **309** | 55 | **5.6x** | **1,511** | 420 | **3.6x** | **2,276** |
| UD-Q4_K_XL, 36 GB | **318** | 44 | **7.2x** | **1,283** | 442 | **2.9x** | **2,084** |
| UD-Q5_K_M, 42 GB | **272** | 37 | **7.4x** | **1,346** | 297 | **4.5x** | **1,987** |
| UD-Q6_K_XL, 52 GB | **225** | 34 | **6.5x** | **1,170** | 166 | **7.0x** | **1,910** |

Writes: a code reply of 3,000 tokens. A tool's result: 1,200 tokens in pieces of 300. llama.cpp reads the 100,000 tokens at 197 on
UD-IQ4_XS, so Keyhole is **11.6x** as fast there.

In a chat, with UD-IQ4_XS:

| | |
|---|---:|
| Replies of 800 tokens, drawn as a chat draws them | **204** |
| Tool calls, 113,000 tokens into the chat | **300** |
| A chat of 125,000 tokens opened again, with **Keep long chats ready** | **0.9 s**, for 62 s read again |

## NemoChonk-Nano-95B-A7B

Keyhole 0.1.28, exact, with its drafting head. Not run on llama.cpp.

| File | Writes | Slowest to fastest request | Reads 1,060 tokens | Reads 6,579 | Reads 12,177 |
|---|---:|---:|---:|---:|---:|
| **GSQ-RCO-IQ3_XXS**, 37 GB | **147** | 128 to 167 | 1,061 | **1,352** | 1,373 |
| GSQ-RCO-IQ3_S, 40 GB | **127** | 108 to 142 | 923 | **1,388** | 1,419 |
| GSQ-RCO-IQ2_S, 34 GB | **156** | 139 to 171 | 1,120 | **1,379** | 1,405 |
| GSQ-RCO-IQ2_XS, 31 GB | **164** | 148 to 176 | 1,225 | **1,407** | 1,427 |
| GSQ-RCO-IQ2_XXS, 28 GB | **171** | 154 to 192 | 1,237 | **1,395** | 1,413 |
| UD-Q4_K_XL, 53 GB | **63** | 55 to 72 | 325 | **1,230** | 1,347 |

Writes: five ordinary requests, among them a class, a page written with a tool and a review of two files. **Measure this PC** gives
149 for IQ3_XXS, 198 for IQ2_XXS and 71 for UD-Q4_K_XL.

## Qwen3.8-Flash-Next

Keyhole 0.1.15 and llama.cpp b13358 on the same file, IQ4_NL, 102 GB.

| Mode | Writes | llama.cpp | | Reads the prompt | llama.cpp | |
|---|---:|---:|---:|---:|---:|---:|
| Never waiting, the default: close to exact | **52** | 5.4 | **9.7x** | **196** | 17.6 | **11x** |
| Exact | **30** | 5.4 | **5.5x** | **198** | 17.6 | **11x** |

## Other PCs

What people sent from their own PCs with **Measure this PC**, the latest run of each, the fastest first. Yours is welcome: **Share on GitHub**
in the app fills in the report.

With UD-IQ4_XS of Qwen4-35B-A3B:

| PC | Writes | Reads a code prompt | Reads a tool's result | Reads 16,384 tokens | Keyhole |
|---|---:|---:|---:|---:|---|
| **RX 7900 XTX 24 GB**, Ryzen 9 7950X | **419** | 2,989 | 1,962 | 2,989 | [0.1.27](https://github.com/iTroy0/Keyhole/issues/29#issuecomment-8074948712) |
| **RX 9070 XT 16 GB**, Ryzen 7 9800X3D, 31 GB of RAM | **359** | 1,508 | 1,655 | 2,704 | [0.1.27](https://github.com/iTroy0/Keyhole/issues/39) |
| **RX 9070 XT 16 GB**, Ryzen 7 9800X3D, 63 GB of RAM | **337** | 1,482 | 1,343 | – | [0.1.21](https://github.com/iTroy0/Keyhole/issues/14#issuecomment-7876504961) |
| **RX 9070 XT 16 GB**, Core Ultra 7 265K | **336** | 1,232 | 1,178 | 2,571 | [0.1.26](https://github.com/iTroy0/Keyhole/issues/30#issuecomment-8043755729) |
| RX 7900 GRE 16 GB, Ryzen 7 7800X3D: the reference PC | **309** | 983 | 1,511 | 2,083 | 0.1.26 |
| **RX 9070 XT 16 GB**, Ryzen 9 5900X, DDR4, Linux | **274** | 899 | 1,163 | – | [0.1.20](https://github.com/iTroy0/Keyhole/issues/24) |
| **Radeon 890M**, integrated, Ryzen AI 9 HX PRO 370, 96 GB of RAM, Linux | **47** | 187 | 111 | – | [0.1.18](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7823217281) |

With another of its files:

| PC | File | Writes | Reads a code prompt | Reads a tool's result | Reads 16,384 tokens | Keyhole |
|---|---|---:|---:|---:|---:|---|
| **RX 7900 XTX 24 GB**, Ryzen 9 7950X | UD-Q4_K_XL | **352** | 902 | 1,582 | 2,474 | [0.1.24](https://github.com/iTroy0/Keyhole/issues/29) |
| **Radeon 890M**, integrated, Ryzen AI 9 HX PRO 370, 62 GB of RAM, Linux | UD-IQ2_XXS | **73** | 282 | 254 | 262 | [0.1.22](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7915450344) |
| **Radeon 890M**, the same processor, one 48 GB module of RAM, Linux | UD-IQ2_XXS | **41** | 205 | 195 | 179 | [0.1.22](https://github.com/iTroy0/Keyhole/issues/28) |
| **Radeon 740M**, integrated, Ryzen 5 220, 31 GB of RAM | UD-Q2_K_XL | **19** | 78 | 45 | 65 | [0.1.26](https://github.com/iTroy0/Keyhole/issues/37) |

The 740M copied a part of its reply from its own context, which is faster than writing it anew. Earlier runs, drivers, tunes and what explains the differences:
[results/benchmarks.md](../results/benchmarks.md#other-pcs).

## The reference PC

| Part | |
|---|---|
| GPU | AMD Radeon RX 7900 GRE, 16 GB, at its default clocks, through Vulkan |
| CPU | AMD Ryzen 7 7800X3D, AVX-512 |
| RAM | 32 GB of DDR5-6000, two channels |
| Drive | Fanxiang S790, 2 TB, NVMe |
| OS | Windows 11 |

What each part was measured at: [results/benchmarks.md](../results/benchmarks.md#the-reference-pc).

## How to repeat one

**Measure this PC** on the app's Engine page, or `node app/bench.mjs` in a terminal: about a minute with UD-IQ4_XS, and a report to share. Every
other number's command, llama.cpp's among them: [results/benchmarks.md](../results/benchmarks.md#how-to-repeat-one).
