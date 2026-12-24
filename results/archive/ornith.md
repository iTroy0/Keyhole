# Ornith-1.5 (`qwen35moe`): the lab's reference against llama.cpp, and the files for an engine

Status: the engine no longer runs Ornith-1.5 (Ornith-1.5-35B-A3B, Ornith-1.5-122B) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone. The K-quant kernels it measured stay (`engine/src/kquants.rs`, `kquant_kernels.rs`).

**Status:** Ornith-1.5-35B-A3B and Ornith-1.5-122B (architecture `qwen35moe`): the lab's reference against llama.cpp, the files made for the engine's gates, and the engine's own runs on both models, measured on 2026-11-28 and 2026-11-29. The opening paragraph below lists the speeds reached; as it says, the timings here were taken between other jobs, so none is a speed of record. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Main sections: [The reference](#the-reference-against-llamacpp) · [Engine on the 35B](#the-engine-on-the-35b) · [A long context](#a-long-context) · [Served](#served-the-server-the-chat-window-the-launcher-word) · [One submission a step](#one-submission-a-step-where-a-written-tokens-time-went-and-124-to-128-toks) · [Reading a prompt](#reading-a-prompt-the-experts-by-expert-the-trades-packed-in-place-780-toks) · [The drafting block](#writing-with-the-drafting-block-144-to-148-toks-on-the-code-reply-the-same-tokens) · [Engine on the 122B](#the-engine-on-the-122b-exact-its-experts-in-three-tiers-10-to-12-toks) · [Text side](#the-engines-text-side-tokens-templates-reader-sampling) · [Pictures](#pictures)

Two models of one architecture, Qwen3.5's mixture of experts (`qwen35moe`): Ornith-1.5-35B-A3B,
which the engine runs exactly (section "The engine on the 35B"), writes at 124 to 128 tok/s
(section "One submission a step") and reads a prompt at 780 (section "Reading a prompt"), at any
context up to its own ("A long context"), and serves to the chat window and to other programs
("Served"); and Ornith-1.5-122B, which it runs exactly with its experts in VRAM, RAM and on the
drive at 10 to 12 tok/s ("The engine on the 122B"). `docs/qwen35moe.md` is the architecture;
`lab/qwen35.py` reads either file and computes in f32, every size from the file's header. This
record holds the proof that the reference computes what llama.cpp computes on the same files, the
check and warm-up files it made for an engine, the routing of 1,200 tokens beside
Qwen3.8-Flash-Next's, the engine's text side for both files, and their pictures (the last two
sections). Every number names the file it is of: **35B** is `Ornith-1.5-35B-Q4_K_M.gguf`,
**122B** `Ornith-1.5-122B-Q4_K_M.gguf` (`MORN35` and `MORN` in the commands, `results/README.md`;
MODEL is either). Measured 2026-11-28, one rig job at a time on the PC of `rig.json`, with other jobs
between them, so no timing here is a speed of record. No control was run.

## The files

| | 35B | 122B |
|---|---|---|
| repository, revision | `ornith-ai/Ornith-1.5-35B-A3B-GGUF`, `12393612fd4f730ff5aadc23e9b8f9648aa49ceb` | `ornith-ai/Ornith-1.5-122B-GGUF`, `8d5893d767c449a4f18dd08f4bb6d0d6d4426175` |
| bytes | 21,713,463,040 | 75,843,911,648 |
| SHA-256, as listed and as computed here (Python's `hashlib` over the whole file) | `42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f` (16.9 s) | `729fe18c2491aaa446074a923e12f184f9f2239ffd5ce3dae47b0ce9cf8df40c` (61.2 s, `results/files.md`) |
| license | MIT (the card's `license: mit`, the header's `general.license = mit`) | MIT (the card's `license: mit`) |
| `general.name` in the file | `Ornith-1.5-35B` | `Qwen3.5-122B-A10B-ck2100-v1014-MTP1740` |
| layers (recurrent, attention), width | 40 (30, 10), 2048 | 48 (36, 12), 3072 |
| attention heads (key-value), recurrent value heads | 16 (2), 32 | 32 (2), 64 |
| experts, used, width; one expert | 256, 8, 512; 1,769,472 or 2,039,808 bytes | 256, 8, 1024; 5,308,416 or 6,119,424 bytes |
| a token reads: fixed weights, experts | 1.37 GB, 0.61 GB | 3.56 GB, 2.19 GB |

(`docs/qwen35moe.md` sections 1, 2 and 10. `$PYCPU -I lab/qwen35.py selfcheck MODEL`, one rig job,
prints the sizes it reads from the header and checks them against the tensor table, and holds its
Q4_K and Q6_K decoders against gguf-py's on the file's own blocks: equal to the bit on both files.)
The texts are the 46-token prose prompt of Flash-Next's gate (`engine/fixtures/qwen-ref-prose-tokens.json`,
a sentence about the Eiffel Tower) and the first 1,200 of the 2,743 tokens of the article that is
Flash-Next's warm-up (the first article of WikiText-2's test set). llama.cpp's `llama-tokenize`
cuts both into the same ids on the 122B file as Flash-Next's file has them (the vocabularies are
equal: `docs/qwen35moe.md` section 11), and on both files `llama-results` cut the texts below into
exactly the ids intended (the 1,200 tokens, and the prompt's with the server's written ones).

## The reference against llama.cpp

**What is compared.** llama.cpp b12675's server (Vulkan, the experts on the CPU, its working set held
to 12 GiB) writes tokens greedily after the prose prompt and gives its probabilities of the 20 most
likely at each. `llama-results` gives llama.cpp's f32 logits at every position of the prompt and the
written text, once with the GPU (`-ngl 99 --cpu-moe`: Vulkan, keys and values in f16, the experts on
the CPU) and once on the CPU alone (`-ngl 0 -dev none -fa off -ctk f32 -ctv f32`: the input of every
quantized product rounded to 8 bits, keys and values in f32). The reference runs on the same tokens.
KL is per position, natural log, KL(first ‖ second) over the whole vocabulary.

```
PY=$PYCPU bash lab/qwen35-check.sh MODEL PROMPT.txt OUT N        # all of it as rig jobs, or step by step:
$PYCPU -I lab/qwen35.py written MODEL PROMPT.txt OUT-written N
$PYCPU -I lab/qwen35.py llama $LLAMA/llama-results.exe -m MODEL -f OUT-written.txt -c 4096 -ub 2048 -b 2048 -t 8 -nr -fit off -o OUT-llama-gpu.gguf -ngl 99 --cpu-moe
$PYCPU -I lab/qwen35.py llama $LLAMA/llama-results.exe ... -o OUT-llama-cpu.gguf -ngl 0 -dev none -fa off -ctk f32 -ctv f32
$PYCPU -I lab/qwen35.py tokens OUT-llama-gpu.gguf OUT-tokens.json
$PYCPU -I lab/qwen35.py run MODEL OUT-tokens.json OUT-exact 1150 [--like-llama-cpu | --split 46 | --bug grouped-heads | --bug sigmoid-gate | --routing]
$PYCPU -I lab/qwen35.py compare OUT-exact OUT-llama-cpu.gguf OUT-llama-gpu.gguf --written OUT-written.json
$PYCPU -I lab/qwen35.py same OUT-exact OUT-split46
```

(The 122B's `llama-results` runs on the prose took `-c 512` and the default batch: one batch of its 54
positions either way. The texts of the 1,200 tokens were given as `-f`.)

**35B: the prose prompt and 64 written tokens** (110 positions; the server wrote " 1889. The tower is
324 metres (1,063 ft) tall, about the same height as a 81-storey building, and the tallest structure
in Paris. Its base is square, measuring 125 metres (410 ft) on each side"):

| pair | same most likely token | KL mean | KL median | KL max | largest logit difference |
|---|---|---|---|---|---|
| llama.cpp GPU against ours | **110 of 110** | 3.49e-3 | 2.1e-4 | 9.44e-2 | 3.852 |
| llama.cpp CPU against ours | 107 of 110 | 7.58e-3 | 4.1e-4 | 1.74e-1 | 4.899 |
| llama.cpp CPU against llama.cpp GPU | 107 of 110 | 1.46e-2 | 3.6e-4 | 5.23e-1 | 2.992 |

The three positions where llama.cpp's CPU run picks another token (53, 74 and 92) are the same three
where it parts from its own GPU run; there the CPU run's lead over its second is 0.12 to 1.29
(logits). Of the 64 written tokens we would write the server's at 63; the other, at position 92, is
one where llama.cpp disagrees with itself: its batched GPU run (`llama-results`) picks what we pick,
token 220, at 0.553 for us, while its CPU run and its server, which wrote that token one position at
a time, pick token 9057 (the server: 0.644 for 9057, 0.272 for 220). Over the server's 20 most
likely at the 64 written positions, its probabilities and ours differ by 0.281 at most (there) and
by under 0.1 everywhere else. Our smallest lead of the most likely token over the second is 0.012
(position 74, where the server's two most likely were 0.557 and 0.440).

**122B: the prose prompt and 8 written tokens** (54 positions; the server wrote " 1889 as the
centerpiece"):

| pair | same most likely token | KL mean | KL max | largest logit difference |
|---|---|---|---|---|
| llama.cpp GPU against ours | **54 of 54** | 3.18e-3 | 4.12e-2 | 2.659 |
| llama.cpp CPU against ours | **54 of 54** | 2.59e-3 | 6.29e-2 | 2.815 |
| llama.cpp CPU against llama.cpp GPU | 54 of 54 | 2.88e-3 | 3.85e-2 | 2.985 |

We would write the server's 8 tokens; at the 8 positions that wrote them, the server's probabilities
of its 20 most likely and ours differ by 0.0447 at most (the last: 0.694 for the server's token, 0.649
for us, against 0.303 for its second). Our smallest lead of the most likely token over the second is
0.291.

**1,200 tokens of the article**, llama.cpp's GPU run against ours:

| | same most likely token | KL mean | median | 90th percentile | 99th | max |
|---|---|---|---|---|---|---|
| 35B | 1,161 of 1,200 (96.8%) | 4.74e-3 | 1.5e-3 | 1.2e-2 | 4.6e-2 | 1.97e-1 |
| 122B | 1,149 of 1,200 (95.8%) | 1.28e-2 | 2.9e-3 | 3.1e-2 | 1.6e-1 | 3.27e-1 |

On the 35B, llama.cpp's CPU run over the same 1,200 tokens (16.7 s) gives the yardstick of llama.cpp
against itself:

| 35B, 1,200 tokens | same most likely token | KL mean | median | 90th percentile | 99th | max |
|---|---|---|---|---|---|---|
| llama.cpp GPU against ours | 1,161 (96.8%) | 4.74e-3 | 1.5e-3 | 1.2e-2 | 4.6e-2 | 1.97e-1 |
| llama.cpp CPU against ours | 1,159 (96.6%) | 9.63e-3 | 3.2e-3 | 2.0e-2 | 9.7e-2 | 9.30e-1 |
| llama.cpp CPU against llama.cpp GPU | 1,160 (96.7%) | 1.04e-2 | 3.5e-3 | 2.2e-2 | 1.1e-1 | 1.07 |

The distance does not grow along the text: on the 35B, KL mean 5.9e-3 over positions 0 to 99,
5.7e-3 over 100 to 499 and 4.1e-3 over 500 to 1,199; on the 122B 1.10e-2, 1.60e-2, 1.12e-2 (the same
most likely token at 95.0%, 96.5%, 95.4% of them).

**What tolerance, and why.** Our reference is as far from llama.cpp as llama.cpp's own two backends
are from each other: on the 35B nearer to its GPU run (all 110 most likely tokens, KL median 2.1e-4)
than its CPU run is (107, 3.6e-4), on the 122B between the two (all 54). llama.cpp rounds the input of
every quantized product to 8 bits and keeps keys and values in f16 on the GPU, and these models
amplify such differences, as Flash-Next does (`docs/qwen4exp.md` section 14): "the same top token at
every position" is not reachable between correct implementations at every position of a long text,
and where the three part (positions 53, 74, 92 of the 35B's prose) llama.cpp's runs part from each
other too. On 1,200 tokens of the 35B the reference is as near to each of llama.cpp's runs (96.8% and
96.6% the same most likely token, KL 4.7e-3 and 9.6e-3) as they are to each other (96.7%, 1.04e-2); on
the 122B it and llama.cpp's GPU run agree at 95.8%. For Flash-Next, llama.cpp picks another most likely token than the
exact model at 5 to 8% of the positions of a longer text (`results/quality.md`).

**The lab against itself.** The 35B's 110 tokens in two segments, the prompt and then the written
tokens, every state carried (`--split 46`, as an engine reads a prompt and then writes): the residual
at most 1.04e-6 apart (relative, layer 36), every pick the same at every layer, the same most likely
token at 110 of 110, KL mean 8.0e-13, max 2.3e-11, the largest logit difference 2.6e-5.

**llama.cpp's CPU rounding, as read from its code, is not what separates us from its CPU run.** With
`--like-llama-cpu` (every Q4_K and Q6_K product's input rounded as `quantize_row_q8_K_ref` rounds it,
which the x86 code calls) the 35B's residual moves 2.8% from the exact pass after layer 0 and 13 to 14%
by the last layers, 4.5% of the picks change, and the logits move KL 6.1e-3 (median 4.9e-4): as far as
llama.cpp's own rounding. But the pass is not nearer to llama.cpp's CPU run than the exact one (KL
mean 9.10e-3 for 7.58e-3, median 5.2e-4 for 4.1e-4, nearer at 43 of 110 positions; the same most
likely token at 108 of 110). So llama.cpp's CPU run rounds in some way this emulation does not
reproduce here; with weight repacking off (`-nr`) and no rescaling of the experts' input for this
architecture, the cause was not found. It does not decide the reference: the exact pass is as near to
both of llama.cpp's runs as they are to each other.

**A wrong reading looks different.** The reference with one deliberate mistake, against llama.cpp's
CPU run on the 35B's 110 positions: value head j reading key head j div 2 (the checkpoint's grouped
order, `--bug grouped-heads`) gives the same most likely token at 7 of 110 positions, KL mean 8.8;
Flash-Next's sigmoid output gate in place of silu (`--bug sigmoid-gate`), 0 of 110, KL mean 14.8.

## The files for an engine's gates

Made by the reference, in the formats the engine reads for Flash-Next (`lab/qwen35.py` `model-check`,
`expert-check`, `warm`; the layouts in its docstrings). Each file's folder under `results/cache/`
(not in git): `ornith-35b/` and `ornith-122b/`; an engine's gates need the files of the first five
rows from each.

| file | 35B: bytes, SHA-256 | 122B: bytes, SHA-256 | what |
|---|---|---|---|
| `model-check-ornith-35b.bin`, `model-check-ornith-122b.bin` | 89,061,360, `a92e62468b58466e4a8e61b33df90edd36899272739e0446435b8b65f702d709` | 117,379,824, `46dabc205d55017d8ea0df6a12536894d8ef45de443c4317f8d45e1db0aafc07` | the exact pass over 54 tokens (the prose prompt and the first 8 tokens the server wrote after it): for every position and layer the MoE's input h′, the 8 picks best first, the token mixer's input h, and the log-softmax of the logits (Flash-Next's layout with the header L, 54, d, 248320, 8, 256) |
| `expert-check-ornith-35b.bin`, `expert-check-ornith-122b.bin` | 16,392, `ea92dea860f5faeaaf83688f8a11de583ad47bf6076afee9d66e9f639c8cb9c5` | 24,584, `1ede87172f11c9ccc0c024bb69296287d9650fc44ea31b687c9433bac02f8822` | expert 7 of a layer whose down matrix is Q4_K (layer 5 of the 35B, layer 6 of the 122B) on the input sin(0.1 i), and its output |
| `expert-check-ornith-35b-q6k.bin`, `expert-check-ornith-122b-q6k.bin` | 16,392, `ba51d3ba61dd8b0ba1e287756924a1bcf2d38713a9f7bda3eb041cd933c821bc` | 24,584, `6e701ce47de5eedc4c68618abd64557afd7007e0a0ec85bceda0e21f377a4162` | the same for a layer whose down matrix is Q6_K (layer 4, layer 5) |
| `warm-wiki-300.bin` | 96,016, `49d5dc80e81ec246c133d9adb0503c11e77ae96d1613b0883a8d46d365ac9d87` | 115,216, `075cd387d1e860da6749445aef268fa63e44db180b29f11cb3c78d7c3af5c3b8` | the experts the article's first 300 tokens use: `tiers.rs`'s `Trace` (u32 layers, tokens, 8, 256, then one byte a pick) |
| `warm-wiki-1200.bin` | 384,016, `0ea3293e894c8f5bd6588c3f7aeed02d946f4190d47a9bb4997d0996c9aa6856` | 460,816, `cbd89882787081b60509ad5ba5f9f40febbab6c0b1a99a500f2b0a604e651bca` | the same for its first 1,200 tokens |
| `prose-tokens.bin`, `wiki-tokens.bin` | 110 and 1,200 tokens (u32) | 54 and 1,200 | the tokens of the passes; the two `wiki-tokens.bin` are the same bytes, `a6f39830cc1b47f63c35130c703d3f83ce56e208e398dba33871689f9852d82c` |

```
$PYCPU -I lab/qwen35.py model-check $C/ornith-35b/prose-exact $C/ornith-35b/model-check-ornith-35b.bin 54
$PYCPU -I lab/qwen35.py model-check $C/ornith-122b/prose-exact $C/ornith-122b/model-check-ornith-122b.bin
$PYCPU -I lab/qwen35.py expert-check MODEL OUT.bin LAYER 7
$PYCPU -I lab/qwen35.py run MODEL $C/ornith-NNN/wiki-tokens.json $C/ornith-NNN/wiki-exact 1500 --routing   # a rig job: 75 s (35B), 220 s (122B)
$PYCPU -I lab/qwen35.py warm $C/ornith-NNN/wiki-exact $C/ornith-NNN/warm-wiki-300.bin 300
$PYCPU -I lab/qwen35.py warm $C/ornith-NNN/wiki-exact $C/ornith-NNN/warm-wiki-1200.bin
```

The 35B's check file is the first 54 positions of its 110-token pass (the model is causal: a pass over
them alone computes the same, up to the order of sums); the warm-up files of 300 tokens are the first
300 positions of the 1,200-token passes. What agreement to expect of an engine in f32: Flash-Next's
engine against `lab/qwen4.py` gave every pick and a KL of about 1e-9 (`results/README.md`, the gates);
the reference against itself in two segments is 8e-13 here.

## The routing of 1,200 tokens, beside Qwen3.8-Flash-Next's

The same 1,200 token ids for all three models (Flash-Next's warm-up, `engine/fixtures/qwen-warm-wiki-1200.bin`).
"VRAM" is 8.5 GB of experts, "VRAM and RAM" 32.5 GB (8.5 and 24), filled with the most used experts
first, each model's experts at their own sizes: chosen on all 1,200 tokens (hindsight), and on the
first 600 for the picks of the next 600 (a warm-up on one part of a text, used on the next).

```
$PYCPU -I lab/qwen35.py routing $C/ornith-35b/warm-wiki-1200.bin $MORN35 $C/ornith-122b/warm-wiki-1200.bin $MORN $C/qwen-engine/warm-wiki-1200.bin $MFLASH
```

| | 35B | 122B | Qwen3.8-Flash-Next |
|---|---|---|---|
| experts, and all of them | 10,240, 19.5 GB | 12,288, 70.2 GB | 24,576, 67.9 GB |
| picks of 1,200 tokens | 384,000 (8 a layer) | 460,800 (8 a layer) | 576,000 (10 a layer) |
| distinct experts the 1,200 use | 8,721 (85.2%) | 11,051 (89.9%) | 17,025 (69.3%) |
| a layer's, on average (fewest to most) | 218.0 of 256 (193 to 255) | 230.2 of 256 (191 to 256) | 354.7 of 512 (271 to 435) |
| VRAM: experts, share of the picks in hindsight | 4,439, 91.8% | 1,487, 47.9% | 3,074, 70.7% |
| VRAM, the first 600 for the next 600 | 86.6% | 40.9% | 64.3% |
| VRAM and RAM: experts, share in hindsight | all 10,240, 100% | 5,692, 86.3% | 11,754, 98.0% |
| VRAM and RAM, the first 600 for the next 600 | 100% | 79.6% | 95.2% |

- **The 35B never needs the drive**: all its experts fit in VRAM and RAM, and VRAM alone holds 87% of
  a new text's picks where Flash-Next's holds 64%.
- **The 122B spreads its picks wider and its experts are twice as large**: VRAM holds 41% of a new
  text's picks, VRAM and RAM together 80%, so a fifth of its picks, about 78 experts or 0.45 GB a token,
  would come from the drive, where Flash-Next's are 5% (23 experts, 64 MB). At the 6.5 GB/s the drive
  gave Flash-Next's file with 8 readers (`results/drafting.md`) that is about 68 ms a token for the 122B,
  against 10 for Flash-Next: computed from counts, not measured, and before any moves of experts or a
  warm-up on the text itself.
- The method agrees with the engine on Flash-Next: its replay of the same split with the engine's
  sizes (3,021 experts in VRAM, 7,201 in RAM kept by recency) gave VRAM 63.8%, RAM 30.1%, the drive
  6.1% (`results/archive/placement-history.md`, "What each tier policy would serve").

## The engine on the 35B

Measured 2026-11-28 on this tree's engine, one rig job at a time with other jobs between them on
the PC. The engine runs `qwen35moe` on Qwen3.8-Flash-Next's path: `engine/src/qwen35.rs` loads the
file into the same `Qwen4` whose step, batch, tiers, moves and checkpoints run Flash-Next, and only
the kernels' runs a layer makes differ (`docs/architecture.md`, "Ornith-1.5"). `E` is
`engine/target/release/keyhole-engine.exe`.

```
$E check $MORN35 $C/ornith-35b/expert-check-ornith-35b.bin       # and -q6k.bin; the 122B's two with $MORN, $C/ornith-122b/
$E verify $MORN35 $C/ornith-35b/warm-wiki-300.bin $C/ornith-35b/model-check-ornith-35b.bin --vram-gb 9 --still [--batch 8 | --batch 54]
$E back $MORN35 $C/ornith-35b/warm-wiki-300.bin engine/fixtures/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40
KEYHOLE_SPARE_GB=1.2 KEYHOLE_TIMES=1 $E run $MORN35 $C/ornith-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 100 --ctx 2048 --ram-gb 10
```

**The gates.**

| gate | holds |
|---|---|
| `check`, the 35B's two files | 8.07e-7 (layer 5, down in Q4_K) and 5.15e-7 (layer 4, down in Q6_K) of the largest output |
| `check`, the 122B's two files | 8.03e-7 (layer 6) and 8.40e-7 (layer 5): its header read, its packings and sizes by layer, one expert of each computed on the CPU |
| `verify ... --vram-gb 9 --still` | all 2,160 picks the lab's, KL from it −3.6e-10, the same most likely token at 54 of 54 positions, h′ within 4.1e-6 of its size and h within 4.0e-6, the hash `94559c10398e2a9d` with 4,412 experts in VRAM; the same hash in runs of 8 (`--batch 8`) and as one batch (`--batch 54`), and on a run again |
| `back` | "the same bits at 9 of 9 rows", `d7527b2c71fc4689`: going back to a checkpoint (65,863,680 bytes of RAM; 2.8 ms to keep, 2.4 ms to go back to) gives the bits of a read from zero |

The KL is below zero by the rounding of the reference's log-softmax, kept in f32; Flash-Next's gate
on its own check file is 1.3e-9.

**Where the experts are.** With the spare the launchers leave (1.2 GB), VRAM holds 6,239 experts,
those the warm-up's 1,200 tokens used most, as for Flash-Next (14.64 GB used of a budget of 15.85),
and RAM the other 4,001 (8.16 GB of the 10 GB locked); the load says "every expert is in VRAM (6239)
or RAM (4001, 8.16 GB): no token reads the drive". It takes 9.2 s: 3.49 s until the shared buffers are
sized (the fixed weights read and placed), 1.06 s to make them, 3.19 s to fill VRAM's experts (1.99 of
them reading), 1.26 s RAM's, then the embedding table into RAM. A written token reads nothing from
the drive: its embedding row is read from RAM, and an expert a step's move takes out of VRAM goes
back into RAM from VRAM's copy of it, which keeps what a read from the file keeps (two runs pinned
with `--vram-gb 12 --save`, one with `KEYHOLE_BACK=0`: the same bytes, `cmp`). A prompt's piece drops
the experts its moves take out of VRAM, as Flash-Next's does, and some are read back behind it: 2.3
picks a prompt token, 0.03 of them waited for.

**The speed of a written token**, the run above (the prompt is Flash-Next's code prompt of record,
the same token ids in this vocabulary):

| | tok/s written | a token, ms | of it, the token's row |
|---|---|---|---|
| before the embedding table in RAM, twice | 104.22, 104.24 | 9.25, 9.26 | 0.12, 0.13 |
| after it, twice | 107.44, 105.62 | 8.98, 9.14 | 0.00, 0.00 |
| after it, `--moves 8` | 106.44 | 9.06 | 0.00 |
| after it, the run of the budget below | 106.02 | 9.10 | 0.00 |

The first four ran in turn in one rig job. The prompt is read at 399.7 tok/s (1,354 tokens in 3.4 s).
Qwen3.8-Flash-Next writes 33 to 41 tok/s (`results/drafting.md`): this model writes 2.6 to 3.2 times as
fast. No control was run.

**Where a token's 9.10 ms go** (`KEYHOLE_TIMES=1`): on the GPU's clock 8.78 ms, the 40 layers up to
their picks 3.77, their shared and VRAM experts 1.96 (21 µs a layer and 3.8 µs a VRAM expert), idle
until the CPU's sums 2.26, the output 0.79; on the CPU's, the experts RAM holds 1.06 (6.3% of the
picks: 35 µs a call and 28.3 µs an expert), encoding and submitting 2.12 (while the GPU computes),
idle until the picks 4.67. The arithmetic: a token reads 1.37 GB of fixed weights and 0.61 GB of
experts; at the 540 GB/s the card gives a large product the fixed weights take 2.5 ms and the VRAM
experts (93.7% of the picks) 1.1 ms, and the CPU's 38 MB take 0.6 ms at RAM's 62 GB/s beside them:
about 3.6 ms, 280 tok/s. What the 9.1 ms hold beyond it:

- **The hand-off, a third of a token.** Every layer hands its picks to the CPU and waits for its sum
  (two events a layer, `qwen4.rs`). The GPU is idle 2.26 ms although the CPU's experts take 1.06 ms
  and run beside the GPU's 1.96 ms of VRAM experts: from the GPU's signal to its seeing the CPU's sum
  the two events take some 75 µs a layer, 3.0 ms a token (by these sums: the idle and the VRAM
  experts less the CPU's part, not measured alone). A layer whose picks are all in VRAM pays it too.
  Measured apart since, it was the submissions, a layer each, not the events, and a step is now one
  submission (the next section: 124 to 128 tok/s).
- **The layers up to their picks**: 3.77 ms where their weights take 1.76 ms at 540 GB/s. Of the 552
  kernel runs of a token (`$E timing $MORN35 $C/ornith-35b/warm-wiki-1200.bin --ctx 2048 --ram-gb 10`
  with the spare: 5.75 ms alone), the large products run at 375 to 490 GB/s and the small ones at 92
  to 294; the picks take 0.37 ms, the delta rule 0.41, the router 0.21, the norms 0.29.
- **The VRAM experts** take 1.96 ms where their bytes take 1.1 (the 35B's down rows of 512 weights
  leave half of a row's 32 threads idle, `results/writing.md`), but they run while the GPU waits
  for the CPU: faster, they would leave it idle longer, not the token shorter.
- **The output matrix**: 0.79 ms, 528 GB/s, at its floor.

**The first tuning** was the drive (the table above): the budget showed a model whose experts all
fit VRAM and RAM reading its embedding row from the file every token (0.12 ms) and its moves'
leavers too; both now come from RAM and VRAM. Eight moves a token in place of two gave 106.44 tok/s,
within the spread of two, and VRAM's share of the picks 94.3% for 93.7%: not taken.

**Not built or not tested here**: a long piece's experts by expert on the GPU (a prompt computes its
VRAM experts position by position); the 122B's run (its header and two experts only); the drafting
block (since built: "Writing with the drafting block" below); never waiting on this model (the code is Flash-Next's, not run); `KEYHOLE_KV16`, `KEYHOLE_IQ4`,
`KEYHOLE_FIXED8`, `KEYHOLE_LORA` and `KEYHOLE_LEND`, which the load refuses. Contexts past 2,048
positions, the server and the chat came after this section: "A long context" and "Served" below.

## A long context

The attention of this model has no indexer: every position reads every position before it, up to
the model's context of 262,144. Its scores were kept in a workgroup's memory, a float a position,
which held 2,048, and the load refused more. Now a run's attention goes in sub-runs of up to 8
positions (`engine/src/qwen4_kernels.rs`, `attend_scores_run`, `attend_segment`, `attend_combine`;
`engine/src/qwen35.rs`): the scores of a sub-run's positions are filed into a buffer of 8 rows of the
context's length, each position's attention is taken in segments of 2,048 positions, a workgroup a
segment, by the old kernel's own arithmetic, and a third kernel adds a position's segments in their
order (each weighed by e^(its largest score − the largest of all), every multiply-add an explicit
`fma`). A position below 2,048 has one segment, whose output is the old kernel's to the bit. A step
is one sub-run and a batch's piece one sub-run an eight of it, through the same kernels, so a batch
gives a step's bits at any length. Measured 2026-11-28, one rig job at a time with other jobs
between them; `LONG` is `results/cache/ornith-35b-long/` in this tree. No control was run.

**What is proved, and at what length.**

- **The kernels against f64** (`cargo test`, `the_long_attention_is_attends_on_a_segment_and_the_softmax_beyond`:
  the 35B's 16 query heads and 2 key heads, random keys and values of a context of 40,000): below
  2,048 positions the bits of the old kernel (positions 5 to 7 and 2,040 to 2,047); within 2e-6 of an
  f64 softmax at positions 2,044 to 2,054 (one and two segments) and 39,997 to 39,999 (20
  segments); every position the same bits in a run of 11 (two sub-runs across the first segment's
  end), in runs of 8 and 3, and alone.
- **The short gates do not move**: `94559c10398e2a9d` a token at a time, in runs of 8 and as one
  batch, and `back` `d7527b2c71fc4689` (the table above).
- **The whole model against the lab at 4,352 positions** (three segments). The text: the warm-up's
  article (2,743 tokens), the code prompt of record (1,354), then the article's first 255 tokens
  again, so that the last positions read back 4,000 positions. The lab's pass over it (147 s, one
  rig job) and its check file of the values of positions 4,096 to 4,351 (`model-check ... --from
  4096`: 424,854,552 bytes, with the picks of every position):

```
$PYCPU -I lab/qwen35.py run $MORN35 LONG/long-tokens.json LONG/long-exact 160
$PYCPU -I lab/qwen35.py model-check LONG/long-exact LONG/model-check-long.bin 0 --from 4096
$E verify $MORN35 $C/ornith-35b/warm-wiki-300.bin LONG/model-check-long.bin --vram-gb 9 --still --batch 1024 --from 4096 --picks LONG/engine-picks.bin
$PYCPU -I lab/qwen35.py run $MORN35 LONG/long-tokens.json LONG/long-forced 160 --picks LONG/engine-picks.bin   # the lab on the engine's picks
$PYCPU -I lab/qwen35.py model-check LONG/long-forced LONG/model-check-long-forced.bin 0 --from 4096   # also 2048 --from 1792, 2304 --from 2048
$E verify $MORN35 $C/ornith-35b/warm-wiki-300.bin LONG/model-check-long-forced.bin --vram-gb 9 --still --batch 1 --from 4096   # --batch 8, --batch 1024
$PYCPU -I lab/qwen35.py model-check LONG/long-forced LONG/model-check-edge-2040.bin 2056 --from 2040   # also 4106 --from 4090
$E verify $MORN35 $C/ornith-35b/warm-wiki-300.bin LONG/model-check-edge-2040.bin --vram-gb 9 --still --batch 1 --from 2040   # --batch 1024; the same from 4090
```

| check | holds |
|---|---|
| the engine's own picks against the lab's | the lab's picks up to token 819, where layer 12's 8th and 9th experts are 4.2e-7 apart in the lab's router (probabilities 0.011152055 and 0.011152050, logits 4.8e-7 apart) and the engine takes the 9th; from there 3,863 of 174,080 picks differ, as two exact runs part after a near tie; at positions 4,096 to 4,351 the same most likely token at 256 of 256, KL 4.1e-4 |
| the lab forced to the engine's picks (`run --picks`), positions 4,096 to 4,351 | all 174,080 picks, KL 1.6e-10, the same most likely token at 256 of 256; h′ within 6.6e-6 of its size at the median position and layer, 7.6e-5 at the 99th percentile, 1.9e-3 at most, at token 4,219 |
| the same at positions 1,792 to 2,047 (one segment) and 2,048 to 2,303 (two) | h′ within 4.1e-6 and 7.0e-6 of its size, KL −2.9e-10 and 8.4e-11, 256 of 256 each |
| a step and a batch | `08cc994b1ee09d65` one token at a time (46.6 s), in runs of 8 (17.9 s) and in pieces of 1,024 (14.2 s) |
| a step's commands made during the step before (one submission a step), across each segment's edge | one token at a time, as a reply is written, against the same context read from zero in pieces of 1,024: positions 2,040 to 2,055 `6dd69a7219a23acb` either way, 4,090 to 4,105 `10a43a1bbc456bd8` either way; all picks, the same most likely token at 16 of 16 against the lab |

Token 4,219's difference grows layer by layer, 9e-7 at layer 0, 1e-5 by layer 11, 8e-5 at layer 19,
2e-4 at layer 21, and is multiplied tenfold by layer 22, a recurrent layer, not an attention layer;
it falls back to 2e-4 by the last. The lab against itself there (the forced pass again in two
segments, `--split 4096`, which orders some of its sums otherwise): 5.1e-5 at layer 23, its third
largest, a median of 1.1e-6 and KL 3.2e-12: a spot where the model multiplies small differences,
and where the engine's own differences in the recurrent layers (which two passes of the lab compute
alike) are multiplied too. The logits there stay within the window's KL of 1.6e-10.

**What a full context costs**, as the launchers serve the model (1.2 GB left on the GPU, 24 GB of
RAM, batches of 1,024):

| context | experts in VRAM at the load | leave as it fills | in VRAM at a full context | RAM then | written at a full context |
|---|---|---|---|---|---|
| 32,768 | 6,309 | 620 | 5,689 | 4,551 | **76.1 tok/s**, filled by a prompt of 32,000 tokens |
| 65,536 | 6,295 | 1,280 | 5,015 | 5,225 | about 54 tok/s (below) |
| 131,072 | 6,269 | 2,600 | 3,669 | 6,571 (13.4 GB) | about 34 tok/s (below) |

- **A position takes 40,960 bytes of VRAM** when the context reaches it: the keys and values of 10
  attention layers, 2 heads of 256 floats each (`docs/qwen35moe.md` section 9). They share 20
  buffers with the VRAM experts, as Flash-Next's do (`docs/architecture.md`, "The context"): every
  996 positions a buffer's keys reach its next slot of 2,039,808 bytes, an expert leaves VRAM for
  RAM and the one in the keys' way moves (40 left at each second slot when a prompt of 32,000 tokens
  was read in pieces of 2,048, in 0.7 to 1.9 ms each). The load takes 833 bytes a position of the
  context besides (a sub-run's scores 512, the rotary table 256, the segments' sums 65): 27 MB at
  32,768, 109 MB at 131,072. Every expert stays in VRAM or RAM at any of these sizes: no token reads
  the drive.
- **The writing speed** (2026-11-29, the engine of one submission a step with every write into host
  memory fenced, the tree of `43be649`, without `KEYHOLE_TIMES`), 100 tokens after the 1,354-token
  code prompt: 128.05, 126.32 and 128.91 tok/s at the three sizes, the context's size costing nothing
  until it fills. **At 32,768, empty and filled**: empty, 6,158 experts in VRAM (the run's rows are
  for 1,354 positions), 128.05 tok/s; the context still empty but a full one's room taken at the load
  (`KEYHOLE_ROOM_X=25`: as many experts leave as a full context makes leave), 5,539 in VRAM, 126.68
  tok/s, so the keys' room costs 1%; filled by a prompt of 32,000 tokens (the article and the code
  prompt over and over, read in 85.1 s, 376 tok/s, in pieces of 2,048), 5,452 in VRAM (6,052 at the
  load, 600 left as the keys filled), 76.08 tok/s, 41% slower than empty: 5.3 ms a token more,
  nearly all of it the attention over 32,000 positions (4.8 ms more on the GPU's clock than at
  position 1,354, below). At 65,536 and 131,072 no context was filled (a prompt that long takes
  longer than a rig job): with a full context's room taken at the load (`KEYHOLE_ROOM_X` 49 and 97)
  the code reply wrote 120.79 and 113.29 tok/s with 4,865 and 3,518 experts in VRAM, the keys' room
  costing 4% and 12% there; and the attention alone takes, on the GPU's clock, 0.43 ms a token at
  position 1,354, 5.20 at 32,767, 10.61 at 65,535 and 20.79 at 131,071 (`engine timing ... --at
  1354,32767,65535,131071`, 2026-11-28, the same kernels), 0.157 ms for every 1,000 positions held.
  The two together give 54.2 and 34.3 tok/s; the same sum at 32,768 gives 79.0 where the filled
  context wrote 76.1. On the engine before one submission a step (2026-11-28, with `KEYHOLE_TIMES`):
  106.71, 106.15 and 106.46 empty, 106.03, 100.60 and 101.03 with the room, 69.50 filled after a
  prompt read at 311 tok/s.
- **Where it could be faster**: at 131,071 the attention reads 5.37 GB of keys and values a token in
  20.4 ms, 263 GB/s, where the card gives a large product 540: a kernel that reads each key and value
  once for the 8 heads that share it, at the card's rate, would halve that. Not built.

```
KEYHOLE_SPARE_GB=1.2 $E run $MORN35 engine/fixtures/ornith-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 100 --ctx 32768 --ram-gb 24   # --ctx 65536, 131072
KEYHOLE_ROOM_X=97 KEYHOLE_SPARE_GB=1.2 $E run ... --ctx 131072 --ram-gb 24                                # 25 at 32,768, 49 at 65,536
KEYHOLE_TURNS=1 KEYHOLE_SPARE_GB=1.2 $E run $MORN35 engine/fixtures/ornith-35b-warm-wiki-1200.bin LONG/fill-32000.bin --tokens 100 --ctx 32768 --ram-gb 24
KEYHOLE_SPARE_GB=1.2 $E timing $MORN35 engine/fixtures/ornith-35b-warm-wiki-1200.bin --ctx 131072 --ram-gb 24 --at 1354,32767,65535,131071
KEYHOLE_SPARE_GB=1.2 $E serve $MORN35 engine/fixtures/ornith-35b-warm-wiki-1200.bin --ctx 131072 --ram-gb 24        # the load's lines; also 32,768, 65,536
```

## Single steps that did not repeat: the CPU's sum taken before it was all in memory

The check across 4,096 of the section above (`LONG/model-check-edge-4090.bin`: 4,106 positions, the
values of 4,090 to 4,105, from the lab's pass forced to the engine's picks), read one token at a
time, gave the hash it gives in pieces of 1,024, `10a43a1bbc456bd8`, in most runs and another in
some, with `--still`, so with no expert traded into VRAM or out of it. Each run is a process of its
own; 2026-11-28 and 29,
one rig job at a time with other jobs between them:

```
KEYHOLE_TRACE=FILE $E verify $MORN35 $C/ornith-35b/warm-wiki-300.bin LONG/model-check-edge-4090.bin --vram-gb 9 --still --batch 1 --from 4090   # 41 s, and a load of 10
```

The engine of one submission a step (`Qwen4::ahead`), and the same with each step sent a layer a
submission as before it (a local change, `let plain = false;` in `step_inner`, not kept), each
without and with a store fence between the CPU's writes into host memory and the event that tells
the GPU they are there (`_mm_sfence` in `Gpu::set`):

| engine | runs | `10a43a1bbc456bd8` | the others |
|---|---|---|---|
| one submission a step, no fence | 6 | 4 | `bc3e57e5fcdeb160` (picks differ from token 481 on), `8c24b336e60cbdad` (from token 2,629) |
| one submission a step, the fence | 12 | 12 | none |
| a layer a submission, no fence | 6 | 4 | `a6ea4ef3e942d6bf` (from token 1,205), `afee9af104ac4479` (16 picks of 164,240, KL 3.4e-8) |

`KEYHOLE_TRACE` writes a line for every layer of every step: the hash of the h′ and picks the CPU
reads, the hash of the sum it computes, how many experts it computed, the picks with their weights.
Where each traced run that differed first parts from one that did not:

| run | the first line that differs | what differs there | the line before it |
|---|---|---|---|
| one submission, no fence | position 134, layer 31 (attention) | h′ and so the sum; the same 8 experts, their weights off in the fifth digit (0.339471 against 0.339411) | layer 30, where the CPU computed 1 expert: every field the same |
| a layer a submission, no fence | position 1,188, layer 9 (recurrent) | h′ and the sum; two picks change places, the weights off in the fourth digit | layer 8, the CPU's 6 experts: the same |
| a layer a submission, no fence | position 808, layer 33 (recurrent) | h′ and the sum; the same 8 experts, the weights off in the fourth digit | layer 32, the CPU's 3: the same |

Each time the CPU computed the layer before as in a run that repeated (its sum's hash is the same),
and the GPU's next layer started from something else: the GPU took the CPU's sum otherwise than it
was written. That sum goes into host memory that the CPU does not cache, which the driver gives as
write-combined memory, and the CPU then sets the event; nothing ordered the two, so a line of the
sum could still be in the core's write-combining buffers when the GPU copied it, and the GPU took
that line as it was, the layer before's sum. With a layer a submission as with one submission a
step, at attention layers and at recurrent ones: the race was older than this model's long context
and than one submission a step, at 4 runs in 12 here, a step in some 12,000, where the gates ran 46
to 54 single steps a process. The engine now fences every write into host memory
the GPU copies from, on the thread that wrote it (`gpu::wrote_host`: in `Gpu::set`, at a run's
start, in the packing of moves, in the store's reads, in gpt-oss's hand-off), and the check across
4,096 one token at a time is a gate (`results/README.md`). What the counts show is the fence's
effect; that write-combining is the mechanism is the reading of them, not a separate proof. No
control was run but these.

## Served: the server, the chat window, the launcher word

`engine serve` and `engine chat` open the 35B as they open Flash-Next (`main.rs` `open_qwen`), and the
server is Flash-Next's (`Engine::Qwen`): the file's template and the reader of "The engine's text
side", the caps on thinking by effort, the context kept, its checkpoints, the one that stays where
the system text and the tools end, the shed, and pictures through the model's own vision part
("Pictures" below). Measured 2026-11-28, one rig job at a time with other jobs between them. No
control was run.

The lab's talks with the server, as for the other models (`results/README.md`):

```
$PYCPU -I lab/serve.py tools $E $MORN35 engine/fixtures/ornith-35b-warm-wiki-1200.bin --ram-gb 24     # all checks passed
$PYCPU -I lab/serve.py all $E $MORN35 engine/fixtures/ornith-35b-warm-wiki-1200.bin --ram-gb 24       # 25 of 27 (below)
$PYCPU -I lab/shed.py $E $MORN35 engine/fixtures/ornith-35b-warm-wiki-1200.bin --ctx 32768 --ram-gb 24  # all checks passed in 41 s
KEYHOLE_TRACE=FILE $PYCPU -I lab/start.py short $E $MORN35 engine/fixtures/ornith-35b-warm-wiki-1200.bin --ctx 4096 --ram-gb 24 --vram-gb 9 --still --batch 256   # all checks passed in 29 s
```

- **A real reply with a call parsed**: asked for the weather in Paris with a tool declared, the model
  thinks 65 tokens and calls `get_weather({"location":"Paris"})` (finish_reason `tool_calls`); with the
  call's result sent back it answers "Right now in Paris, it's **18°C** with **light rain**...", 402
  of the 433 prompt tokens kept; both replies at 104 tok/s.
- **`serve.py all`: 25 of 27.** The two that fail ask that a request sent again keep all of its
  prompt but its last token, which gpt-oss's context does: it goes back to any position. This
  model's recurrent layers go back to the latest checkpoint at or before the difference
  (`Qwen4::rewind`, as Flash-Next's): a question of 22 tokens read in one piece goes back to 0, and
  the round trip's last request of 433 to its first prompt's end, 318 kept. The rest: the answer,
  streamed and not, a chunked body, `max_tokens`, seeds, a system prompt obeyed in French, the call
  streamed, `tool_choice` none, the refusals (a conversation past the context, a body that is not
  JSON, a web page's request, another Host, a body of 100 MB), and a client that leaves.
- **`shed.py`**: the history shed at the mark twice, 4,326 tokens to 2,544 (2,154 read again from
  token 390, where the system text and the tools end) and 5,254 to 3,400 (2,177 read again from
  token 1,223, the checkpoint at the edge); asked for a line no longer shown, the model calls Read
  for the file and answers with the line.
- **`start.py`**: a second conversation's first request keeps 1,481 tokens and reads 19; from the
  kept place on, 680 of 680 lines of the engine's trace have the bits of a read from zero, every one
  of 6,400 picks the same.

**The chat window**, from end to end on the model (`chat/e2e.mjs`: code.sh's second half with the
host, in a scratch folder under the system's temporary one with `--chats` there, the questions
answered by its fixed rule):

```
bash rig.sh WHO 170 node chat/e2e.mjs --tasks write,edit,read --seconds 150 -- $MORN35 engine/fixtures/ornith-35b-warm-wiki-1200.bin --ctx 32768 --ram-gb 24
```

On the tree of `43be649` (2026-11-29: one submission a step, every write into host memory fenced),
all three tasks done in 28.3 s after a load of 15.7 s: a file written with two Write calls (then
appended to), its heading changed with Read and Edit, a fact read with Glob and Read ("teal"). Nine
requests: the first prompt (the system text, the tools, the message) 1,470 tokens read at 467 tok/s,
the later ones 18 to 68 tokens each, all else kept; replies of 26 to 168 tokens at 98.1 to 117.3
tok/s. One question was asked (writing in the folder, allowed for the session). The same run on the
engine before one submission a step (2026-11-28): 27.8 s, the first prompt at 381 tok/s, replies at
93.7 to 100.9. On the tree of `0dd884d` (the prompt read by expert), three runs: one all ok in 25.9 s
(the first prompt at 634 tok/s, replies at 98.8 to 114.4), and in two the tasks write and edit failed
the check, as the model's first Write left the file without a newline at its end, so that its append
joined step 4 to step 3's line; the calls did what they said.

**Pictures from end to end** (the launchers give `--vision` with `mmproj-Ornith-1.5-35B-BF16.gguf`;
`/v1/models` then says `"pictures": true`): the OCR picture of `docs/qwen4-vision.md` section 11
(`$C/qwen-vision/images/ocr.png`) with "What does the text in the image say? Reply with the text
only.", thinking off, temperature 0, through chat completions: "Seven red boxes ship on Tuesday at
4:15.", read right, in 1.13 s (93 prompt tokens, 64 of them the picture's; the vision part read in
0.55 s, the picture encoded in 0.11 s, VRAM 14.72 GB before and 14.88 at the most of a budget of
15.91). Asked again after some 4,950 tokens of other text, so that the picture's places lie past
2,048: the same answer (5,045 prompt tokens read at 427 tok/s, the picture's rows kept from the
first request). And the chat window's task "picture" (its Read of a picture file, `e2e.mjs --tasks
picture`): "Green.", one Read.

**The launcher word `ornith`** (`chat.sh`, and `code.sh` through it): the file, its own warm-up (the
cache's, or the repository's twin `engine/fixtures/ornith-35b-warm-wiki-1200.bin`, the lab's file of
"The files for an engine's gates"), a context of 32,768 or `KEYHOLE_CTX`, 24 GB of RAM or
`KEYHOLE_RAM_GB`, its vision part where it is there (`KEYHOLE_VISION=0`: none), and from `code.sh`
the effort medium and the shed mark the Qwen words get (16,384 with two steps whole at 32,768); exact
(no never-waiting flag: no token ever misses an expert), no drafting head, no warm-up of another
model; sampling is the file's. Its served line, with the models folder as `docs/setup.md` has it:

```
KEYHOLE_DRY=1 bash code.sh ornith
bash code.sh models/Ornith-1.5-35B-A3B-GGUF/Ornith-1.5-35B-Q4_K_M.gguf engine/fixtures/ornith-35b-warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --vision models/Ornith-1.5-35B-A3B-GGUF/mmproj-Ornith-1.5-35B-BF16.gguf --
```

Every other word's `KEYHOLE_DRY=1` line is byte for byte as before: 45 lines (`chat.sh` chatting and
serving, `code.sh` at three contexts, for each of the eight old words and none) compared with `cmp`,
and the app's own check of `code.sh`'s dry lines. The app (`Keyhole.cmd`) offers the word as a mode
with the figures of this record (`chat/web/figures.js`); `node chat/host.mjs test` and `node
chat/host.mjs test app` pass, the second starting the mode through the launch scripts with the
scripted engine: `--ctx 32768 --ram-gb 24 ... --shed 16384 --shed-whole 2`, no never-waiting flag, no
head.

## One submission a step: where a written token's time went, and 124 to 128 tok/s

A pass of 2026-11-28 over the 35B's written token, after the section above. The question: what the
2.26 ms a token that the GPU spent "idle until the CPU's sums" were made of, and what else stands
between the 9.1 ms of a token and the 3.6 ms its bytes take. Every speed here is the run of record
above (`run ... --tokens 100 --ctx 2048 --ram-gb 10`, the spare 1.2 GB), the engine before this pass
and after it in turn in one rig job; `K` is `engine/target/release/kbench.exe`. No control was run.

**In short:**
- **The idle was the submissions, not the hand-off's events.** A step went to the GPU a layer at a
  time, 41 submissions a token. Between two submissions queued in a row this GPU spends 48.8 µs
  (median; 42.8 least) whatever is in them, and a hand-off across a submission cost the CPU's part
  and 13 to 46 µs, or 61 µs flat while the CPU's part was under 40 µs; inside one command buffer the
  same hand-off costs the CPU's part and 4 to 5 µs (`$K gaps`, below).
- **Built: a step's 40 layers and its output in one submission**, made during the step before while
  its CPU waited for its picks. Written, the engine before and after in turn: 105.85 and 105.03
  tok/s against 122.07 and 123.28 with `KEYHOLE_TIMES`, the GPU idle until the CPU's sums 2.28 and
  2.35 ms a token against 0.83 and 0.82; without it 106.74 and 107.21 against 128.29 and 128.01; on
  the tree merged with the newest engine, in a later and busier hour, 104.29 against 124.15 without
  it and 104.63 against 120.64 with it. The bits are the same: every gate of both models and of
  gpt-oss gives its hash of record.
- **What is left of a token** (7.3 ms on the GPU's clock): the layers up to their picks 3.77 ms,
  where their weights take 1.76 at 540 GB/s; the shared and VRAM experts 1.92, now on the token's
  path in the layers whose picks are all in VRAM; 0.82 waiting for the CPU in the layers whose picks
  it computes (some 14 of the 40, at 23 µs a call and 30 µs an expert); the output 0.79, at its floor.
- **The first token after a prompt** comes 18 to 22 ms after it, where the engine before took 12 to
  14: making the next step's commands costs some 13 ms the first few times a process makes them, and
  1.4 to 2.0 ms from then on. Tried and dropped: below.
- **A prompt's piece** of 1,354 positions takes 84 ms a layer: 42 until its picks are read back (38
  on the GPU's clock), 7 for its trades, 35 for the CPU's experts, during which the GPU's take 29.
  Its trades pay for themselves many times over (below). llama.cpp's benchmark on the same file reads
  a prompt of 512 at 610 tok/s and writes 61 (below), where the engine reads 1,354 at 395 to 409 and
  writes 124 to 128.

### The budget of a written token, before and after

`KEYHOLE_TIMES=1`, the run of record, the two engines in turn in one job; ms a token:

| | before (two runs) | one submission a step (two runs) |
|---|---|---|
| written, tok/s | 105.85, 105.03 | 122.07, 123.28 |
| GPU: the layers up to their picks | 3.76, 3.75 | 3.78, 3.76 |
| GPU: the shared and VRAM experts | 1.96, 1.96 | 1.92, 1.92 |
| GPU: idle until the CPU's sums | 2.28, 2.35 | 0.83, 0.82 |
| GPU: the output | 0.79, 0.79 | 0.80, 0.79 |
| CPU: encoding and submitting | 2.17, 2.37 | 2.05, 2.03 |
| CPU: idle until the picks | 4.61, 4.41 | 3.57, 3.56 |
| CPU: the experts RAM holds (a call; an expert) | 1.08, 1.14 (37, 41 µs; 27.9, 28.4) | 0.94, 0.94 (24, 23 µs; 30.5, 30.2) |
| a token on the CPU's clock | 9.11, 9.18 | 7.79, 7.72 |

The run of record sets `KEYHOLE_TIMES`, and its 122 timestamps cost the one-submission step some
0.35 ms a token: without it the same two engines wrote 106.74 and 107.21, and 128.29 and 128.01
tok/s (one job, in turn). From the 10th written token to the 50th a token takes 7.7 to 8.1 ms where
it took 9.35 (the `first tokens written` line, two jobs: 10 in 98 and 99 ms, 50 in 472 and 473
before; 10 in 100 to 116, 50 in 417 to 425 after).

### The hand-off measured apart

`$K gaps` (one rig job, about 20 s; two runs gave the same to a few µs but where said). The first
rows were there before this pass; the last two are new. µs on the GPU's clock unless said:

| | median | least | beside the CPU's part |
|---|---|---|---|
| a dispatch after one it depends on, in one pass | 1.09 to 1.13 | | |
| a dispatch in a pass of its own; and a timestamp after it | 3.94 to 5.02; 5.68 to 6.93 | | |
| the signal, the wait and the copy with nothing to wait for | 3.1 | 2.6 | |
| the round trip seen from the CPU, inside one command buffer: the GPU's word in RAM; its event | 9.6; 9.9 | 7.6; 7.9 | |
| a hand-off across submissions, the CPU's part 0, 20, 40 µs | 61.2, 63.3, 60.6 | 57.5, 57.3, 58.8 | 61.2, 43.3, 20.6 |
| the same, the CPU's part 60 to 300 µs | 106.7 to 346.6 | 50.7 to 59.5 | 39.5 to 46.7 (a second run: 13.0 to 24.5) |
| **the same hand-off inside one command buffer**, the CPU's part 0 to 200 µs | 4.8 to 204.0 | 4.1 to 203.4 | **3.9 to 5.1** |
| **between two submissions queued in a row**, the last timestamp of one to the first of the next | **48.8** | 42.8 | (90th percentile 55.5) |

So a layer's submission of its own cost the GPU some 49 µs whether or not the CPU had anything to
compute: the 40 of a token are the 2.2 ms. In the step as it was, a layer whose picks were all in
VRAM paid the same as one with RAM's.

### Built: one submission a step

`Qwen4::step_inner`. A run of one position goes to the GPU as one command buffer: the embedding's
copy, then each layer up to its picks, the hand-off (h′ and the picks to RAM, the CPU's event), the
shared and VRAM experts, the GPU's wait for the CPU's sum and its copy, the next layer; then the
output. The commands are the ones the step submitted a layer at a time before, in the same order
(`encode_start`, `encode_layer`, `encode_join`, `encode_end`), so the bits are the same. They are
made during the run of one before it, a layer after each of that run's CPU parts, while its CPU
would wait for the next picks anyway; the step that finds them made submits them at once and runs
its 40 CPU parts. What the made commands depend on is their key (`Ahead`): the position they were
made for, never waiting or not, the clock of `KEYHOLE_TIMES`, `record`. Everything else that
changes from one step to the next is read by the kernels when they run (the position, the run's
length and the ring's copy from `params`; the routers' masks; VRAM's slots after the moves; a
picture's rotary rows), and a run's grids are its jobs' for one position. A run that finds no
commands made for its key (the first step after a prompt, a run of several positions, a pass of the
drafting head, another mode) is sent a layer at a time as before.

The gates, on the tree merged with the newest engine: `cargo test` 141 passed; the 35B's `verify
... --vram-gb 9 --still` all 2,160 picks, KL −3.6e-10, `94559c10398e2a9d` with 4,412 experts in
VRAM a token at a time (every token after the first in one submission) and with `--batch 8` (a layer
a submission); `back ... --at 40` the same bits at 9 of 9 rows, `d7527b2c71fc4689`; the 35B with a
picture (`verify $MORN35 $C/ornith-35b/warm-wiki-300.bin $C/ornith-vision/join/ocr-check.bin
--vram-gb 9 --still --batch 128 --picture $C/ornith-vision/join/ocr-lab-rows.bin`) all 4,240 picks,
KL −1.8e-10, `5acf0e9fb653037c`, as one batch and with `--batch 1` a token at a time; Qwen3.8-Flash-Next's `verify` all 2,208 picks, KL 1.3e-9, `f6619eb5c28cdb77` with 3,255 experts in
VRAM, the budget of 8 all 2,352 picks, `0887f49479e0968f`, `back` `2ccb92608d152a86`; gpt-oss-20b
in VRAM and on the CPU all 3,840 picks, KL 2.4e-7, `c1c4771a51453915` and `d8bafb6830d244c0`;
gpt-oss-120b `--still` all 864 picks, KL 3.2e-7, `9a9fa6ab5cf22dd9`.

### The first token after a prompt

A process's first few makings of a step's commands are slow: the next step's commands took 18.1,
12.8, 11.9 and 10.4 ms to make in the first four steps after the code prompt, then 1.5 to 2.0 ms
each. The calls that are slow are the driver's recording of commands, not wgpu's encoders: a raw
`vkCmdWaitEvents` took 78 µs a call in those steps and 1.5 µs later, its `vkCmdSetEvent` beside it
1.25 µs throughout. Tried, each in a run of the build with a switch since taken out:

| tried | the first step after the prompt |
|---|---|
| eight encoders filled with a step's commands at the load and dropped, so that the first steps find their command buffers made | each took 12.4 to 14.6 ms to fill; the first step's next commands still 10.1 to 10.5 ms |
| the same, run once on the GPU before they were dropped, every event set first and the state zeroed after (the gate's hash the same) | 10.9 ms |
| the next step's commands made in one go after the first step's layers, not between them | 11.9 ms |
| the first step's own commands made at once and sent as one submission | its own 13.3 ms, then the next step's 2.4 |
| the prompt's piece making the next step's commands while it waits for its readbacks | the first token 18 ms, as without it |

None of these made the first token sooner, so none is kept: the first step after a prompt is sent a
layer at a time, as before this pass, and pays the slow making once. It comes 18 to 22 ms after the
prompt where the engine before took 12 to 14; from the second token on the steps are the faster ones
(above). Why the driver records slowly until a large submission has run is not known.

### A prompt's piece, part by part

`KEYHOLE_TIMES=1` now gives a piece's laps without a step before it, and its GPU's clock (four
timestamps a layer). The code prompt of 1,354 tokens in one piece, ms a layer:

| | the run of record (trades) | `--trades 100000` (the piece trades nothing) |
|---|---|---|
| until the picks are read back (of it on the GPU's clock, up to the picks) | 42.2 to 42.9 (38.3 to 38.9) | 50.8 to 51.0 (47.4 to 47.7) |
| the trades and the shared expert | 6.7 to 6.9 | 0.1 |
| the CPU's experts (the GPU's shared and VRAM experts beside them) | 35.2 (28.5 to 28.6) | 66.6 (19.2 to 19.3) |
| the prompt, tok/s | 394.8 to 397.6 | 285.2 to 285.9 |
| the reply after it, 40 tokens, tok/s; VRAM's share of its first token's picks | 120.5, 120.7; 96.2% | 83.6, 84.6; 41.6% |

- **The trades are worth what they cost many times over**: a piece moves some 1,967 of the prompt's
  most picked experts into VRAM, 49 a layer, which costs it 7 ms a layer and saves it 31 of the CPU's,
  and the reply after it finds 96% of its picks in VRAM where the warm-up's hot set holds 42%.
- **The CPU's experts are the longer side** of a layer's experts: 35.2 ms against the GPU's 28.6,
  1.4 s of the prompt's 3.4. By the code (`kquants.rs`, `gemv_many`) the CPU decodes each block of an
  expert once for up to 8 of its positions, so an expert picked by 15 positions is decoded twice.
- **The GPU's part alone** (`$E timing $MORN35 $C/ornith-35b/warm-wiki-1200.bin --ctx 2048 --ram-gb 10
  --batch 1354`): 1.72 ms a position for every layer's runs, 581 positions a second; of it the Q4_K
  products 0.72 (894 GB/s of weights), the Q6_K products 0.20, the VRAM experts position by position
  0.65 (on the picks such a run makes, not a text's), the delta rule 0.23, the attention 0.05, the
  router 0.03. The products of 2,048 and 1,024 rows read 645 and 599 GB/s where the others reach 1,100
  to 1,360. The pieces' experts by expert on the GPU, Flash-Next's long way, are not built for this
  model.
- Not measured apart: what of the 3.9 ms a layer between the GPU's picks and their being read back
  is the readback (h′ and the picks of 1,354 positions, 11 MB, and the next layer's guesses, which
  read nothing ahead on a model whose experts are all in VRAM or RAM).

### llama.cpp's benchmark on the same file

One run each, its benchmark's own prompt and generation (not the code prompt):

```
$LLAMA/llama-bench.exe -m $MORN35 -p 512 -n 128 -r 1 -o md -fitt 1024                       # Vulkan, the weights placed by its own fit with 1,024 MiB spare
$MAIN/tools/llama.cpp/b12675-rocm-10.0/llama-bench.exe -m $MORN35 -p 512 -n 128 -r 1 -o md -fitt 1024   # this build loaded no GPU backend: the CPU alone
```

| | prompt of 512, tok/s | 128 written, tok/s |
|---|---|---|
| llama.cpp b12675, Vulkan | 609.69 | 60.90 |
| llama.cpp b12675, the CPU alone | 128.54 | 14.62 |
| the engine, the code prompt of 1,354 and 100 written (this pass, without `KEYHOLE_TIMES`) | 392.7 to 401.1 | 124.15 to 128.29 |

So the engine writes twice as fast as llama.cpp on this file and reads a prompt at two thirds of its
rate (lengths and texts differ).

### Not done, not checked

- **The next walls of a written token**, by the budget above: the layers up to their picks (3.77 ms
  for 1.76 of bytes; the picks 0.37, the delta rule 0.41, the router 0.21, the norms 0.29, the small
  products at 92 to 294 GB/s, `$E timing`); the VRAM experts (1.92 ms for 1.1 of bytes; the idle
  threads of down's short rows are not the cause: the kernels run at their memory's rate plus about
  2 µs a dispatch, five dispatches a layer with the shared expert's, "The K-quant kernels again"
  below), now on the path of the layers
  that need nothing of the CPU; the CPU's call (23 µs beside its experts) in the 14 layers a token
  that have RAM's picks. And for prompts: the CPU's experts of a piece, its GPU's products and its
  experts by expert.
- The first token's slower start (above): its cause in the driver is not found.
- A server session, the chat window, a context past 2,048 positions (not built on this model).
- Flash-Next's speed with one submission a step: its gates were run, not its speed.
- No control was run.

## Reading a prompt: the experts by expert, the trades packed in place, 780 tok/s

A pass of 2026-11-29 over how the 35B reads a prompt. A session reads far more than it writes (a
request's new tokens, a context read again after a shed). The prompt of record is the code prompt of
1,354 tokens read as one piece (`run ... --tokens 4`, the run of record's flags), with
`KEYHOLE_TIMES=1`, which now gives a piece's laps without a step before it and its GPU's clock at
four places a layer. Each comparison is the engine before and after in turn in one rig job, one run
each unless said. No control was run.

**In short:**
- **A piece's VRAM experts by expert.** A piece of 128 positions or more (`LONG_PIECE`) now reads
  each VRAM expert once for up to 8 of its positions (`long_experts`, `kquant_kernels::experts_many`),
  where it read it again for every position. A round of these pairs holds whole positions
  (`Grouped::whole`), so a position's experts are added in the order of its picks in one run of the
  sum: a piece keeps a step's bits, and the gate as one batch by expert gives `94559c10398e2a9d`.
- **The trades packed in place.** A piece moves the experts it picks most into VRAM, some 1,970 of the
  code prompt's. Each was packed over the threads and then copied once more into wgpu's staging
  memory on the main thread, some 100 MB a layer; it is now packed straight into it
  (`write_buffer_with`, `pack_to`): 7.0 ms a layer to 2.4.
- **No guesses where nothing is on the drive.** A piece ran the next layer's router on every
  position's h′, read it back and sorted it to name experts to read ahead; where VRAM and RAM hold
  every expert, as here, that named nothing, and it is no longer made.
- **The code prompt**, against main as it now is (its batch products in blocks of workgroups
  included), in turn: 523.54 and 523.91 tok/s against **784.44 and 778.43**. llama.cpp's Vulkan
  build reads a prompt of 512 at 609.69 (above).
- **Tried and not kept**: the scratch, which computes RAM's most picked experts on the GPU (never
  faster than none); the delta rule with its state in registers (3.1 ms a layer faster, but no form
  of it gives the kernel's bits). Both below.

### A piece of 1,354, part by part

ms a layer, the code prompt as one piece:

| | the old way, before this pass | by expert | and the trades packed in place | and no guesses | main as it now is | this pass on it |
|---|---|---|---|---|---|---|
| the prompt, tok/s | 397.20 | 429.06 | 468.35, 468.10 | 485.81, 490.20 | 523.54, 523.91 | **784.44, 778.43** |
| until the picks are read (on the GPU's clock, up to the picks) | 42.7 (38.9) | 43.4 (39.0) | 43.2, 43.3 | 40.9, 40.7 (37.7, 37.5) | 24.9 (21.0) | 23.4 (20.2, 20.1) |
| the trades and the shared expert | 6.7 | 6.8 | 2.4 | 2.4 | 6.9, 7.0 | 2.4, 2.5 |
| the CPU's experts, and the wait for the GPU's before the trades that follow them | 35.0 | 27.5 | 25.1, 25.2 | 25.2, 24.7 | 32.0, 31.9 | 16.1, 16.2 |
| the GPU's shared and VRAM experts | 28.5 | 3.8 shared, 17.5 by expert | | 3.8, 17.6 | 25.3 | 1.1 shared, 10.8 by expert |

Each column is its own job, the two runs where two are given, beside the column before it: the first
two columns in one job (`--long 100000` forces the old way), the third and fourth each against the one
before, the last two against each other (main's executable built from its tree at 680dddc). The
CPU's lap holds `settle`, which waits for the layer's VRAM experts before the trades that must follow
them, so the GPU's experts by expert also shorten it.

### The scratch, tried

The scratch carries the experts of RAM that many of a piece's positions picked to the GPU, as
Flash-Next's long pieces do (`--scratch-from N`). On the code prompt, by expert, the CPU's experts
taking 27 ms a layer against the GPU's 21:

| `--scratch-from` | 32 | 16 | 8 | 4 | 2 | none |
|---|---|---|---|---|---|---|
| the prompt, tok/s | 429.43 | 422.79 | 413.04 | 394.18 | 384.69 | 429.06 |
| waiting for the GPU to copy the round before, ms a layer | 0.0 | 0.0 | 2.4 | 15.9 | 17.5 | 0 |
| the CPU's experts, ms a layer | 27.0 | 27.3 | 24.9 | 12.4 | 10.0 | 27.5 |

A round's copy from RAM sits in the queue behind the 17 ms of VRAM experts by expert, so the next
round waits for it, and the packing takes the main thread. Never faster than none, and with it a
piece's bits follow what RAM holds: the 35B has no scratch.

### Short reads

The last piece of the code prompt after the rest of it (`--batch 1334`, `1254`, `1054`), ms a layer,
on the branch before main's blocks; the long way forced from 16 positions or left at 512:

| the last piece | position by position | by expert |
|---|---|---|
| 20 | 1.0 | 1.2 (its tables and a submission more) |
| 100 | 4.6 | 4.5 |
| 300 | 16.0 | 13.9 (the CPU's experts 6.1 to 4.5) |

So a piece goes by expert from 128 positions. On the tree merged with main (its blocks), main and
this pass in turn, ms a layer, the sum of a piece's laps:

| the last piece | main | this pass |
|---|---|---|
| 20 | 1.0 (0.7 until the picks are read, 0.3 the CPU's experts) | 1.0 (0.6, 0.1 its trades, 0.3) |
| 100 | 3.9 (2.4, 0.1, 1.4) | 3.8 (2.2, 0.1, 1.5) |
| 300 | 15.5 (6.9, 1.9 the trades, 6.7) | 10.9 (6.0, 0.9, 0.1 its tables, 3.9) |

A read of 300 new tokens after a kept context takes some 0.44 s for 0.62; one of 20 or 100 takes what
it took (some 40 and 150 ms).

### The delta rule with its state in registers, priced

DELTA reads each thread's column of a value head's state from VRAM twice a position and writes it
once. Held in 128 registers across a piece's positions (`qwen4_kernels::delta_held`, not used), the
layers up to their picks take 34.5 ms a layer for 37.6, and the code prompt was read at 519.72 tok/s
for 485.81 to 490.20. But the hashes move (the 35B's `7664bf10ada4c12d` for `94559c10398e2a9d`,
Flash-Next's `208d9605bc1fcb21` for `f6619eb5c28cdb77`, every pick the same, a step and a batch alike),
and none of 24 forms of its three sums, each product fused into its add or kept apart through a
`select`, gives DELTA's bits on random inputs (`$K rewrites delta`): the compiler's way with DELTA's own
sums is not one these forms reproduce. Not taken: it would move every hash of both models.

### What is left up to the picks, by kind

`$E timing $MORN35 $C/ornith-35b/warm-wiki-1200.bin --ctx 2048 --ram-gb 10 --batch 1354`, the GPU's part
of a run of 1,354 alone before main's blocks, ms a layer: the products 27.7 (the products of 2,048 rows
of 4,096 and of 1,024 rows of 2,048 read 645 and 599 GB/s of weights where the others read 1,060 to
1,390), the delta rule 7.8 (its 30 layers 10.4 each, the positions walked in order), the attention 1.7,
the router 1.0, the convolution and the norms 0.7: 38.9 in all, as the piece's clock. With main's
blocks the piece's clock is 20.2 ms a layer up to the picks; its split by kind was not measured
again, but with the products' share cut so, the delta rule's 7.8 ms are some two fifths of it.

### The gates

On the tree merged with main (680dddc): `cargo test` 143 passed; the 35B's `verify ... --vram-gb 9
--still` `94559c10398e2a9d` a token at a time, with `--batch 8`, as one batch (`--batch 54`) and as one
batch by expert (`--batch 54 --long 1`), every pick and KL −3.6e-10; `back` `d7527b2c71fc4689`; with a
picture `5acf0e9fb653037c`; Flash-Next's `f6619eb5c28cdb77`, the budget of 8 `0887f49479e0968f`, `back`
`2ccb92608d152a86`, and the gate of a batch's trades (`--batch 46 --trades 0`) `af0aea7703ac6ea4` on the
build that packs the trades in place; gpt-oss-20b in VRAM and on the CPU `c1c4771a51453915` and
`d8bafb6830d244c0`, gpt-oss-120b `--still` `9a9fa6ab5cf22dd9`, every pick the same.

### Not done, not checked

- The CPU's part of a piece is still the longer of its experts' two sides; what of its 16 ms is its
  experts and what the wait in `settle` was not measured apart.
- The 122B's pieces (the long way is built for its sizes, not run).
- A server session's reads; a read's pieces with the drafting block's catch-up (built since:
  "Writing with the drafting block").
- No control was run.

## The K-quant kernels again: short runs, prompts, the experts by expert

A pass of 2026-11-29 over the K-quant kernels on the 35B's own shapes (`results/archive/writing-history.md`, "The
second pass", has the kernels' numbers and commands). What it changed in the engine, the engine
before it and after it in turn in each rig job:

- **A prompt is read a third faster**: the code prompt of record at 397.73 tok/s before the blocks and
  526.09 after (the run of record with `KEYHOLE_TIMES`), 540 with down's change below; llama.cpp's
  Vulkan build reads a prompt of 512 at 610. A
  piece's products took their workgroups in the grid's order, so that every tile of rows read every
  position's input again from beyond the card's L2; in blocks the L2 holds they run 2.6 to 3.3 times
  as fast. A piece of 1,354 positions, ms a layer: until its picks are read 42.5 → 24.9 (on the GPU's
  clock up to the picks 38.7 → 21.0), the shared and VRAM experts beside the CPU's 28.5 → 25.3, the
  CPU's experts 35.0 → 31.8. The GPU's part alone (`timing --batch 1354`): 1.71 → 1.05 ms a position,
  the Q4_K products 0.72 → 0.22, the Q6_K 0.20 → 0.06; the VRAM experts position by position stay at
  0.65, now the largest part.
- **A short run is a third cheaper**: its products took the kernel of 8 positions whatever the run;
  each matrix now has a shape for runs of up to 2, 4 and 8. The drafting study's run
  (`results/archive/ornith-draft.md` section 3): a pass of 2 positions 13.38 → 10.23 ms, of 3 14.58 → 11.87,
  of 4 15.94 → 13.15, a step 7.03 and 6.97.
- **The VRAM experts' down**, which reads its slots before its loop and gives a Q6_K row of 512 eight
  threads, was the last change; the engine with the blocks (main) and with it, in turn in one job:

  | | with the blocks | and down's change |
  |---|---|---|
  | written, tok/s (two runs each) | 125.40, 124.89 | 127.95, 126.53 |
  | the code prompt read, tok/s | 522.77, 523.48 | 540.33, 538.90 |
  | with `KEYHOLE_TIMES`: written, read | 120.24, 523.75 | 120.47, 534.03 |
  | a written token on the GPU's clock, ms: up to the picks, the shared and VRAM experts, idle until the CPU's sums, the output | 3.81, 1.93, 0.97, 0.79: 7.49 | 3.80, 1.91, 0.98, 0.79: 7.48 |
  | a piece's layer on the GPU's clock: the shared and VRAM experts (position by position) | 25.3 ms | 23.4 |

  A written token's GPU time moves by what the kernels predict (some 25 µs a token, 20 seen); the
  written tok/s of the two plain pairs differ by more, the CPU's side's variation between runs. A
  piece computes its VRAM experts position by position, each position's down in these kernels, and
  reads 3% faster. A step's kernels run at their memory's rate plus about 2 µs a dispatch: what is left
  above a token's bytes is mostly its 552 dispatches.
- The gates of record give their hashes on the merged tree: `94559c10398e2a9d` a token at a time and
  with `--batch 8` (and on the way `--batch 2, 3, 4, 54`), the picture's `5acf0e9fb653037c`, `back`
  `d7527b2c71fc4689`, Qwen3.8-Flash-Next's `f6619eb5c28cdb77`; `cargo test` 143 passed.

## Writing with the drafting block: 144 to 148 tok/s on the code reply, the same tokens

Of 2026-11-29 (`results/archive/ornith-draft.md` section 7 has the build, its proof, the budget of a pass and
what did not help). With `--draft 3` the 35B writes with its own drafting block (block 40 of the
file): up to three drafts a pass while the block's confidence stays at 0.5 or above, checked in one
run of the model, the model's own pick at each position deciding what stays (`--draft K`, `--sure
P`). It is off by default: with it a prompt reads 16% slower (the code prompt at 667 tok/s for 792),
the recurrent layers keeping four copies of their state. `serve` and `chat` take the same flags. The
block on the GPU is the lab's reference of it at every draft of a check
file of 110 positions. The run of record above, main's executable and this one in turn in one job,
the same 100 tokens in every run:

| | main | with the block |
|---|---|---|
| the code prompt, tok/s | 128.36, 128.19, 125.60 | 143.55, 144.82, 146.19, 144.80 |
| the prose prompt, tok/s | 117.48 | 127.61, 127.52, 129.90 |
| tokens a pass, code and prose | | 2.50, 2.22 |
| experts in VRAM, code | 6,171 | 5,800 |

Pinned and still (`--vram-gb 9 --still --save`), the run with the block and the run without it keep
the same bytes, every logit included. Four drafts at most give 148.4 to 152.3 tok/s on the code
reply and 122.7 to 125.3 on prose; two give 146.9 and 134.5 to 137.1.

## The engine on the 122B: exact, its experts in three tiers, 10 to 12 tok/s

Measured 2026-11-29, one rig job at a time with other jobs between them on the PC. The 35B's load
(`engine/src/qwen35.rs`) opens the 122B into the same `Qwen4`, and nothing in the forward pass or
the tiers had to change for it: the experts that VRAM and RAM do not hold are read from the drive
by the store when a token picks them and waited for, as Qwen3.8-Flash-Next's are
(`docs/architecture.md`, "The three tiers"). The one change to the engine is in what
`KEYHOLE_SSD_LOG` records: each read's own bytes, where it wrote a gate's for every matrix (a Q6_K
down is 2.58 MB, a gate 1.77). The runs were made on main f39e725 with that change; on the tree
merged with main 864ad67 (sections "A long context" and "Served") the gate gave the same hash a
token at a time, in runs of 8 and as one batch. No control was run.

```
$E check $MORN $C/ornith-122b/expert-check-ornith-122b.bin       # and -q6k.bin
$E verify $MORN $C/ornith-122b/warm-wiki-300.bin $C/ornith-122b/model-check-ornith-122b.bin --vram-gb 9 --still [--batch 8 | --batch 54 | --batch 54 --long 1]
KEYHOLE_SPARE_GB=1.2 KEYHOLE_TIMES=1 $E run $MORN $C/ornith-122b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 2048 --ram-gb 24 --save KEPT.bin
KEYHOLE_SPARE_GB=1.2 KEYHOLE_TIMES=1 $E run $MORN $C/ornith-122b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --ctx 2048 --ram-gb 24 --follow KEPT.bin --no-wait 0
```

(The prose runs take `engine/fixtures/qwen-ref-prose-tokens.bin`, the 46-token prompt of the gate,
for the code prompt.)

**The gate.**

| gate | holds |
|---|---|
| `check`, the 122B's two files | 8.03e-7 (layer 6, down in Q4_K) and 8.40e-7 (layer 5, down in Q6_K) of the largest output |
| `verify ... --vram-gb 9 --still` | all 2,592 picks the lab's, KL from it 6.2e-11, the same most likely token at 54 of 54 positions, h′ within 4.6e-6 of its size and h within 3.7e-6, the hash `ea7bc934584b3c5a` with 1,470 experts in VRAM, 3,261 in RAM (20 GB) and the other 7,557 on the drive; the same hash in runs of 8 (`--batch 8`), as one batch (`--batch 54`) and as one batch by expert (`--batch 54 --long 1`) |

Each load took 14 to 18 s. The gate's run, a token at a time, wrote its 54 tokens in 5.5 s with
31.6% of the picks in VRAM, 50.5% in RAM and 17.9% from the drive (68.8 a token).

**Where the experts are**, in the runs below (the launchers' spare of 1.2 GB, 24 GB of RAM, a
context of 2,048): VRAM holds 1,733 experts beside the fixed weights with batches of up to 46
positions (14.50 GB used of a budget of 15.70), 1,638 with batches of 1,354; RAM holds 3,914, in
slots of the larger expert's size; the other 6,641 and 6,736 are read from the drive when picked.
A load takes 16.2 to 17.2 s: 8.7 to 8.9 s until the shared buffers are sized (the fixed weights
read and placed), 2.7 to 2.9 s for VRAM's experts, 3.8 to 4.3 s for RAM's; locking RAM took 4.9 to
5.0 s of asking each time (the PC had no more free at first).

**Exact mode's speed**, 250 tokens written after each prompt (one run each, with `KEYHOLE_TIMES`):

| | the code prompt (1,354 tokens) | the prose prompt (46 tokens) |
|---|---|---|
| the prompt read | 94.15 tok/s (14.4 s; 1,426 experts moved into VRAM) | 17.40 tok/s (2.6 s) |
| **written** | **10.07 tok/s** | **12.28 tok/s** |
| picks in VRAM, in RAM, from the drive | 29.4%, 53.3%, 17.2% (66.2 a token) | 41.6%, 47.5%, 10.9% (42.0 a token) |
| a token on the CPU's clock | 98.73 ms | 80.92 ms |

llama.cpp's Vulkan build wrote 2.19 tok/s on this file after the prose prompt (its server, the table
"What the runs cost"): the engine writes 4.6 to 5.6 times as fast, exactly.

**A written token's budget** (the code reply above, ms a token), beside what its bytes take:

| part | measured | its bytes | at the rate of |
|---|---|---|---|
| GPU: the 48 layers up to their picks, and the output | 8.04 + 1.18 | 3.29 GB (the fixed weights but the shared experts) | 6.1 ms at the card's 540 GB/s |
| GPU: the shared experts and VRAM's picks, beside the CPU | 2.50 (10.5 µs a VRAM expert) | 0.27 GB and 0.65 GB (112.9 picks) | 1.7 ms |
| CPU: the picks RAM holds | 22.05 (101.3 µs an expert) | 1.17 GB (204.7 picks) | 18.6 ms at RAM's 63 GB/s |
| the drive: waiting for its reads | 55.93 | 0.378 GB (66.2 picks) | 61 ms at 6.18 GB/s, 76 ms at 4.94 (below) |
| CPU: the picks read from the drive, the sum, the event | 8.23 | the same 0.378 GB from RAM | 6.0 ms |
| CPU: encoding and submitting 3.90, idle until the picks 4.96, asking the store 1.72, the moves 0.73, around the layers 1.20 | 12.51 | | |

The prose reply: the layers up to their picks 7.66 and the output 1.18 on the GPU's clock, the
shared and VRAM experts 2.99; on the CPU's, the picks RAM holds 19.49 (101.5 µs an expert),
waiting for reads 44.54, the picks read 5.33. The drive's rate is the store's own, from a run of the
code prompt and 100 tokens with `KEYHOLE_SSD_LOG` (`python ssdprobe/ssdlog.py LOG`): written at
115.25 ms a token, the drive busy 77% of it at 4.94 GB/s, 438 MB a token; reads in flight, share of
the time: none 23%, one or two 14%, three to five 30%, six to eight 33%; a wait for an expert asked
for now 2.00 ms (median 1.63), 36.4 such waits a token of 2.1 experts each. Over that run the drive
gave 1.14 GB/s with one read in flight, 2.22 with two, 4.23 with three, 5.49 with four to seven and
6.12 with eight (6.18 at the load).

- **The drive is the floor**: 0.378 GB a token is 61 ms at the drive's rate with eight reads in
  flight, 16 tok/s if everything else ran beside it. The token takes 98.7 ms because a layer's
  reads start only once its picks are known and the next layer waits for them: the drive idles
  while the GPU computes the layers up to their picks and while the CPU sums, and runs at a depth
  of three to five reads for a third of its time, where it gives 4.2 to 5.5 GB/s.
- **RAM's experts** are the second part: 22 ms for 1.17 GB, at RAM's rate (the CPU's experts read
  what a plain read of their bytes reads, `results/writing.md`); a pick in VRAM takes a tenth of
  it, but VRAM holds 14% of the experts.
- **The fixed weights** take 9.2 ms on the GPU's clock where their bytes take 6.1.

**Never waiting** (`--no-wait 0`: a written token's router picks among what VRAM and RAM hold, a
layer's heaviest wanted pick is waited for, and every wanted expert memory lacks is read into RAM
behind, `--wanted 1`), on the tokens exact mode wrote (`--follow`), one run each:

| | the code reply | the prose reply |
|---|---|---|
| written, tok/s (exact) | 13.64 (10.07) | 23.33 (12.28) |
| picks wanted and not held, stood in for | 70.4 a token, 18.3% | 39.8 a token, 10.4% |
| the same most likely token as exact | 224 of 249, 90.0% | 242 of 249, 97.2% |
| KL from exact, mean | 9.18e-2 | 3.79e-2 |
| picks in VRAM, in RAM, from the drive (the heaviest, waited for) | 48.6%, 50.0%, 1.4% | 56.6%, 42.8%, 0.6% |
| a token, ms: waiting for reads; the store's calls that admit the wanted experts | 22.61; 11.76 | 8.67; 0.35 |

Qwen3.8-Flash-Next's mode, on its replies of record, stands in for 4.8 to 6.8% of its picks and
gives exact's most likely token at 93 to 96% of the positions, KL 2 to 3e-2 (`results/drafting.md`).
Here the code reply has a fifth of its picks stood in for and parts from exact's most likely token
at one position in ten, KL four times Flash-Next's; and the mode reads about as many experts from
the drive as exact does, behind the picks rather than in their way: some 76 a token admitted on the
code reply (the run read 27,669 experts ahead, exact's run 8,583, all of those for the prompt, which
both modes read exactly), against exact's 66.2 picks a token from the drive. **It is not recommended on this model**:
on the code reply it is a third faster than exact and one token in ten is another; on the prose
reply it is twice as fast and as far from exact as Flash-Next's mode is from its own. Not tried:
`--wanted 2` or more (fewer reads, more stand-ins), more of a layer's heaviest picks waited for.

**Where the memory should go**: one job, the prose prompt and 100 tokens exact, each setting once
beside the baseline:

| setting | experts in VRAM, in RAM | picks from the drive a token (share) | written, tok/s |
|---|---|---|---|
| 24 GB of RAM, the launchers' VRAM spare of 1.2 GB (the baseline) | 1,733, 3,914 | 47.8 (12.5%) | 12.23 |
| 26 GB of RAM | 1,733, 4,240 | 42.3 (11.0%) | 13.40 |
| 24 GB of RAM, the engine's own spare of 0.5 GB | 1,847, 3,914 | 46.4 (12.1%) | 12.67 |

- **RAM is worth the most**: 2 GB more (326 experts) took 5.5 picks a token off the drive and wrote
  9.6% faster; 0.7 GB more of VRAM for experts (114 experts) wrote 3.6% faster. In the runs of record
  a pick from the drive cost 0.85 ms (code) and 1.06 ms (prose) of waiting, one from RAM 0.10 ms of
  the CPU's, one in VRAM 0.01 ms of the GPU's.
- **The best settings measured**: as much RAM as the PC lets the store lock (26 GB locked here,
  which leaves some 5 GB to Windows and everything else, where the launchers' 24 leave 7), and the
  smallest VRAM spare the other programs on the GPU allow. The two together were not run.
- **The context**: these runs were at 2,048 positions, then the most the load took for the
  architecture; since "A long context" it takes up to the model's 262,144, not run on this file. At
  32,768 the keys and values of a full context take 1.61 GB (49,152 bytes a position in f32), the
  room of some 263 experts, given up only as the context fills, since the keys share their buffers
  with VRAM's experts: computed, not run.
- **Not tried**: the embedding table (0.43 GB of RAM, some 70 experts' room) read from the drive
  again; a slot of each expert's own size (the 122B's experts are 5.31 or 6.12 MB by layer, half of
  each, and every slot of VRAM and RAM is of the larger: 6.6% of either's room unused); the output
  matrix in RAM (its 0.63 GB of VRAM are 102 experts, but at RAM's rate it would cost the CPU some 10
  ms a token).

**Since then, the word `ornith-122b`** (`chat.sh`, `serve.sh`, `code.sh`, the app's mode; `docs/modes.md`):
exact, a context of 32,768, 26 GB of RAM for experts, its own warm-up and vision part. One start through
`serve.sh ornith-122b`: loaded in 18.7 s with 1,655 experts in VRAM and 4,240 in RAM (26 GB, locked), and
a short request answered, 40 tokens at 9.3 tok/s, the first reply after the load.

**Not built or not tested here**: a session on it, or `chat`; a context past 2,048 positions filled;
the drafting block; a picture on this model; a long single-step check (thousands of positions under
`--still`, twice); a second run of any speed above; never waiting's other settings.

## What the runs cost

| | 35B | 122B |
|---|---|---|
| the reference, the prose pass | 30 s for 110 positions (its five passes 29 to 39 s) | 79 s for 54 positions, 35 GB read |
| the reference, 1,200 tokens | 75 s | 220 s, 66.1 GB read |
| llama.cpp's server: up; the prompt of 46; written | 2.6 s; 3.0 s; 22.9 tok/s | 22.1 s; 63.3 s; 2.19 tok/s |
| `llama-results`, the prose: GPU, CPU | 9.8 s, 6.4 s | 68 s, 31 s |
| `llama-results`, 1,200 tokens: GPU, CPU | 17.2 s, 16.7 s | 107 s, not run |

(Whole runs, the load included, one each; the 122B's CPU run read pages its GPU run had just left in
RAM. llama.cpp's server held its working set to 11.2 GiB (35B) and 12.0 GiB (122B) and left 14.2 and
14.4 GiB of the PC's memory available.)

## What is not tested

- The drafting block in `serve` and `chat`, which do not run this model yet (`results/archive/ornith-draft.md`,
  section 7, lists what its build has not tested).
- Chat-formatted prompts in the reference's passes, but for the two prompts with a picture of the
  section "Pictures".
- Texts longer than 1,200 tokens; llama.cpp's CPU run on the 122B's 1,200 tokens.
- The 122B with `--like-llama-cpu`, the deliberate mistakes and two segments (run on the 35B only).
- Why llama.cpp's CPU run is not nearer to the reference's Q8_K emulation (above).
- The engine on each file: what its section lists as not built or not tested.

## The engine's text side: tokens, templates, reader, sampling

What lies between the API and the tokens, for both files, built before any forward pass of them exists:
the tokenizer, each file's chat template rendered natively (`engine/src/qwen.rs`), the reader of the
replies, the cap on thinking, the sampling, and the choice of all of them by the file. Every number is
one run, in rig jobs.

- **The vocabulary is Flash-Next's** in both files, and llama.cpp and the engine cut texts on either file
  as on Flash-Next's: `tokcheck` 329 of 329, on each.
- **The two files have two templates.** The 122B's is Flash-Next's text but in four places; the 35B's is
  the 122B's with Unsloth's changes to its system messages ("Unsloth fixes - developer role, tool
  calling", its last line). Both being `qwen35moe`, the engine tells them by the template's text
  (`qwen::ornith`, a hash of its bytes) and refuses a `qwen35moe` file whose template is neither.
- **One renderer for the three templates** (`qwen::Template`), one branch of `render` for each
  difference. Each file's fixture, rendered by llama.cpp's server from the file's own template:
  `servecheck` 37 of 37 (122B) and 42 of 42 (35B). Flash-Next's rendering is the tokens it was: 27 of 27.
- **The same reader**: both templates teach calls in Flash-Next's words and render earlier calls in the
  same tags, so every hard case of a call is decided as for Flash-Next, and the cap on thinking is
  Flash-Next's, closed with the same tokens.
- **Sampling** where a request names none is the file's: 0.6, 0.95, 20 (122B), 1.0, 0.95, 20 (35B).
- **The file chooses it**: asked to run either model, every command but `tokens`, `tokcheck` and
  `servecheck` said in one line that its forward pass is not built, and exited with 1. Since the
  forward pass (section "The engine on the 35B"), `verify`, `run`, `back`, `against`, `timing` and
  `check` take the file too, and the line names serving and chatting as what is not built.

### The vocabulary

The headers, compared entry by entry (`$PYCPU -I lab/qwenfixture.py same $MORN $MFLASH`, and `same $MORN35
$MORN`; each a rig job that reads two headers and nothing else):

| | 122B | 35B | Qwen3.8-Flash-Next (first file) |
|---|---|---|---|
| `tokenizer.ggml.model`, `.pre` | `gpt2`, `qwen35` | the same | the same |
| tokens, merges, token types | 248,320, 247,587, 248,320 | the same; 0 entries differ in each | the same; 0 entries differ in each |
| eos, padding | 248046 (`<|im_end|>`), 248044 (`<|endoftext|>`) | the same | the same |
| `add_bos_token`, `bos_token_id` | false, not set | false, 248044 | false, 248044 |
| `add_eos_token` | false | not set | false |
| `normalizer.nfc`, `clean_spaces` | not set | not set | true, false |
| `general.sampling.temp`, `.top_p`, `.top_k` | 0.6, 0.95, 20 | 1.0, 0.95, 20 | 1.0, 0.95, 20 |
| `tokenizer.chat_template` | 7,594 characters | 7,828 characters | 9,004 characters |

None of the tokenizer's settings that differ cuts a text otherwise: no BOS is added to any of them, and
neither llama.cpp nor the engine applies NFC to a BPE vocabulary (`engine/src/tokenizer.rs`). The special
tokens the format needs are the same numbers: `<think>` 248068, `</think>` 248069, `<tool_call>` 248058,
`</tool_call>` 248059, `<|im_start|>` 248045, `<|vision_start|>` 248053, `<|image_pad|>` 248056,
`<|vision_end|>` 248054. Against llama.cpp (`lab/qwenfixture.py ornith`, below): the 329 texts of
`engine/fixtures/qwen-texts.bin`, decoded with the file's vocabulary and cut by llama.cpp's `/tokenize` on
the file, are 329 of 329 the sequences that fixture holds, 71,157 tokens, on each file, and each file written
of them has the fixture's bytes (`cmp`). The pre-tokenizer is the same `qwen35`, so the fixture's cases are
these models' cases: no other is needed, and no second copy of it is kept.

### The 122B's template: Flash-Next's but in four places

The 122B's `tokenizer.chat_template` against Flash-Next's, line by line (`diff -u`): the macro that writes a
message's content and its pictures, the declaration of the tools, the words that teach a call, the search for
the last query, the user's turns, the tools' results and the generation prompt are the same text. What
differs, each one branch of `qwen::render` (`Template::Ornith`):

1. **No reasoning effort.** Flash-Next's template writes words for xhigh and low into the system turn and
   refuses any other effort; this one has no effort at all. An effort is therefore the thinking's cap alone
   (below), and `none` turns the reasoning off (`enable_thinking` false: the generation prompt ends
   `<think>\n\n</think>\n\n`), as llama.cpp's server maps it.
2. **A system message without tools is a turn even when it is empty**: `<|im_start|>system\n<|im_end|>\n`,
   where Flash-Next's writes nothing for an empty one. With tools both add nothing for it.
3. **Reasoning in an earlier turn's text.** An assistant's message without reasoning of its own whose text
   holds `</think>` has its reasoning taken from that text: before the first `</think>` and after the last
   `<think>` before it, its newlines at both ends dropped, then trimmed; the text is what follows the last
   `</think>`, its leading newlines dropped. llama.cpp gives the template no reasoning that is empty, so an
   empty one counts as none. Flash-Next's template keeps such a text as it is.
4. **true, false and null in a call's arguments** are written by Jinja's `string` filter, as Python names
   them: `True`, `False`, `None`, where Flash-Next's writes JSON's. A number comes out the same in both:
   llama.cpp's filter writes a float as Python's `str` does (`1e-07`, `1e+20`, `0.1234567`), which is how
   `tojson` writes it. A string is written as it is and a list or an object as JSON in both.

The other differences give the same output: Flash-Next's `preserve_thinking` (unset, every turn's reasoning
is shown, which this template always does), its `generation` tags, and its test that the arguments are not
`''`. The 122B's template ends in a newline, which both renderers drop, as Jinja's default does.

A call, in the system turn's own words and in an earlier turn, in both files' templates:

```
<tool_call>
<function=NAME>
<parameter=KEY>
VALUE
</parameter>
</function>
</tool_call>
```

the form the cards' parsers read (`qwen3_xml`, `qwen3_coder`), and Flash-Next's to the byte. A picture is
written as Flash-Next's template writes one (`<|vision_start|><|image_pad|><|vision_end|>`, the same macro),
which the engine renders the same way for all three (section "Pictures").

### The 35B's template: the 122B's with Unsloth's changes

The 35B's template against the 122B's (`diff -u`): everything above is the same, the four differences from
Flash-Next's included. What differs, one branch each of `render` (`Template::OrnithUnsloth`):

1. **Two system messages first are one turn.** A second system or developer message right after the first is
   joined to it with a newline, each trimmed, and the system turn is written only when what they say is not
   empty: an empty system message without tools gives no turn here, where the 122B's gives an empty one.
2. **A later system or developer message is left out**, where the 122B's refuses the request ("System
   message must be at the beginning."); a tool's result after one still opens its own user turn.
3. **A conversation without a user's query is rendered**, where the 122B's refuses it ("No user query found
   in messages.").
4. **A call's arguments that are not an object** give no parameters, where the 122B's fails on them. The
   engine refuses such a call for every template, as before (its arguments are the API's object).

The Messages API sends one system text, which both templates render alike unless it is empty.

Why one renderer: the differences are a few branches in a renderer of about a hundred lines, where a sibling
would repeat all of it (the turns, the tools, the calls, the pictures, the model's own turns, `own`), and each
copy would have to be kept the same by hand. The branches leave Flash-Next's path as it was: its 27 requests
give the tokens llama.cpp gives, and `cargo test` passes all of Flash-Next's tests.

### The fixtures

```
$PYCPU -I lab/qwenfixture.py ornith $LLAMA/llama-server.exe $MORN engine/fixtures/qwen-texts.bin OUT_DIR 8137
$PYCPU -I lab/qwenfixture.py ornith $LLAMA/llama-server.exe $MORN35 engine/fixtures/qwen-texts.bin OUT_DIR 8137
```

Each one rig job of about 15 s. llama.cpp's server loads the file with `-ngl 0 -dev none --no-repack` and no
warm-up, so that its weights stay mapped and are not read (without `--no-repack` the 122B's server had not
answered after 90 s), and its working set is held to 12 GiB from its start. It renders each request with the
file's template (`/apply-template`) and tokenizes the prompt (`/tokenize`); every request is also rendered by
the template in Jinja2, as transformers renders it, and the two are compared.

- **122B**: Flash-Next's 27 requests and 10 that tell this template from Flash-Next's: an effort of max and of
  low with tools, an empty system message with and without tools, reasoning in an earlier turn's text (with
  `<think>`, with `</think>` alone, with several, before a call with and without text), and a call's
  arguments of every JSON kind and of floats whose shortest form has an exponent. Into `engine/fixtures`:
  `ornith-requests.json`, `ornith-requests.bin` (37 sequences) and `ornith-prompts.txt`.
- **35B** (its template names Unsloth, so the script names its files `ornith-unsloth-*`): the same 37 and 5
  that the 122B's template refuses: a developer message second, with tools; a second system message that is
  empty; a system message later, and one between a call and its result; a conversation of a system message and
  a tool's result alone. `ornith-unsloth-requests.json`, `.bin` (42 sequences) and `ornith-unsloth-prompts.txt`.

Jinja2 gives llama.cpp's prompt for 36 of the 37 and 41 of the 42. The one that parts in both is request 26,
Flash-Next's own case of llama.cpp's trim, which takes ASCII white space only where Python's takes a no-break
space too: the engine follows llama.cpp, as for Flash-Next. What llama.cpp does where the engine decides
otherwise or refuses is printed, not kept: a developer message first is the system message (the engine does
the same); on the 122B's file a system message after the first, arguments that are not a JSON object and a
request with no user query are refused by both; an assistant message last is continued by llama.cpp and
closed by the engine; `</think>` written in a message that has reasoning of its own stays in its text, where
llama.cpp reads it as the token and the engine as text.

Each file's fixture fails on the other file, as it must: on the 35B's file the 122B's 37 requests give their
tokens but for the three with an empty system message (34 of 37), and the 122B's file parts from the 35B's
fixture at the same three, then refuses its first request with a later system message.

### The reader and the cap on thinking

The reply opens in the thinking, after the prompt's `<think>\n`, as Flash-Next's does, and the special tokens
that structure it are the same tokens of the same vocabulary. So the server reads these replies with
`qwen::Reader` as it is (`Format::qwen()` gives it for every Qwen template), and every case its tests decide
is decided the same for these templates: a call the reply's limit cuts goes out unclosed, never as a call
that runs; a string value goes out as it comes; a value that quotes the template's own closer with a tag
after it goes out with arguments that are not JSON; a block that gives no call goes out as text; the other
shapes (JSON in the wrapper, a parameter's tag as the opener, a call without its wrapper where the turn ends
after it, openers off by a token, and the rest of `results/clients.md`, "Calls the model writes in other
shapes") are read only for a tool the request declares. One thing fits better here than for Flash-Next:
these templates render an earlier call's `true` as `True`, which the reader already takes for JSON's `true`
in a value whose schema is not a string's.

The cap on thinking is Flash-Next's (`qwen::thinking`, checked for both formats by
`ornith_renders_its_own_template`): low 1,024 tokens, medium 2,048, high and none given 4,096, xhigh 8,192,
max 16,384, at most half of the reply's room, closed with `\n</think>\n\n` (`qwen::CLOSE`), which is how these
templates close the reasoning of an earlier turn too.

### Sampling

The server takes `general.sampling.*` from the file where a request names none (`server::sampling`). The
122B's file: temperature 0.6 (the file's f32, 0.6000000238418579), top-p 0.95 (0.949999988079071), top-k 20.
Its card recommends two settings: for general tasks temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence
penalty 1.5; for precise coding temperature 0.6, top-p 0.95, top-k 20, min-p 0, presence penalty 0. The file
carries the second, whose presence penalty of 0 is what the engine's sampler does anyway; a request may name
the first's temperature and top-p, and gets them without the presence penalty of 1.5, which the sampler does
not have. The 35B's file: temperature 1.0, top-p 0.95, top-k 20. Its card recommends temperature 0.6, top-p
0.95, top-k 20 for general tasks, and temperature 1.0 to reproduce its benchmarks: the file carries the second,
and a client that wants the first names a temperature of 0.6.

### The family choice, and what is not built

`server::Format::of` maps `qwen35moe` to `Format::Ornith(template)`, the template told by `qwen::ornith` from
the FNV-1a hash of the file's `tokenizer.chat_template` (`a622d0be663dcc5f` the 122B's, `573de85860c6a8ca` the
35B's): Qwen's turn ends (`<|im_end|>`, `<|endoftext|>`), the checkpoint where the system text ends, the cap
and the reader, with that template. A `qwen35moe` file with another template is refused with its hash, so that
no prompt is rendered by rules that are not its own. `servecheck` reads only the model's header, so the format
is checked on each file before any forward pass exists. Every other command given either file stopped at once,
with one line on standard error and exit status 1 (`serve` on both files, `chat` and `verify` on the 122B's,
each in about 0.17 s). Since the forward pass and the server ("Served"), the commands that run it take the
file, and the others say:

```
MODEL.gguf: this command is not built for a model of the architecture qwen35moe (Ornith-1.5); serve, chat, verify, run, back, against, timing, check, tokens, tokcheck, servecheck take the file
```

### The checks

```
cargo test --release --offline --manifest-path engine/Cargo.toml                                       # 128 passed (2 of them new)
$E tokcheck $MORN engine/fixtures/qwen-texts.bin                                                       # 329 of 329
$E tokcheck $MORN35 engine/fixtures/qwen-texts.bin                                                     # 329 of 329
$E tokcheck $MFLASH engine/fixtures/qwen-texts.bin                                                     # 329 of 329
$E servecheck $MORN engine/fixtures/ornith-requests.json engine/fixtures/ornith-requests.bin           # 37 of 37
$E servecheck $MORN35 engine/fixtures/ornith-unsloth-requests.json engine/fixtures/ornith-unsloth-requests.bin   # 42 of 42
$E servecheck $MFLASH engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin             # 27 of 27
$E servecheck $M20 engine/fixtures/serve-requests.json engine/fixtures/serve-requests.bin              # 19 of 19
$PYCPU -I lab/serve.py all $E $M20 $C/wiki-20b.bin --ram-gb 1                                           # all checks passed (27)
```

### What the text side has not tested

- No reply of either model was read when this section was written: the reader was checked by its tests,
  which are Flash-Next's cases, and by the templates' form of a call being Flash-Next's to the byte. The 35B's
  own replies, calls among them, are read since "Served"; the 122B's are not.
- Pictures were not, when this section was written: the next section checks them.
- The Messages API's rendering for these models is checked by a unit test only
  (`ornith_renders_its_own_template`); the fixtures are of chat completions, as Flash-Next's is.

## Pictures

Each file's repository has a vision part beside it, `mmproj-Ornith-1.5-35B-BF16.gguf` (902,822,240
bytes, `VORN35`) and `mmproj-Ornith-1.5-122B-BF16.gguf` (912,263,200 bytes, `VORN`; `results/files.md`).
Measured 2026-11-28, one rig job at a time with other jobs between them; `docs/qwen4-vision.md`
section 13 has every table and command, and `$C/ornith-vision/` the outputs. No control was run.

- **What they are**: Qwen3.8-Flash-Next's encoder (`qwen3vl_merger`, 27 blocks of 1152, 16 heads, no
  deepstack features; the same 334 tensor names and shapes but two), its matrices in BF16 where
  Flash-Next's are Q8_0 and F16, and its rows as wide as the text model's: `projection_dim` 2048 and
  3072, `mm.2` [4608, 2048] and [4608, 3072]. llama.cpp b12675 reads both as `qwen3vl_merger`.
- **The engine's encoder reads them** (`engine/src/qwen4_vision.rs`: the width from the header, a
  matrix read as the file holds it): 836 MB of weights in RAM while open, 184 MB of VRAM after the
  load, a 64-token picture in 0.08 s and a 240-token page in 0.17 s on the GPU, as Flash-Next's.
- **Its rows**, against the lab's 32-bit reference (`lab/qwen4_vision.py embed`) on the four test
  pictures of `docs/qwen4-vision.md` section 11: 5.1e-6 to 1.8e-5 (35B) and 4.8e-6 to 2.4e-5 (122B) in
  relative difference, every token's cosine 1.000000; the gate of `engine vision` is 1e-4. The lab
  against llama.cpp's own projector code on the same file and picture: 5.9e-3 to 3.0e-2 (35B) and
  5.5e-3 to 4.6e-2 (122B), as near as llama.cpp's Vulkan and CPU runs are to each other (1.1e-2 to
  4.2e-2 and 6.6e-3 to 4.0e-2), but for two pictures on the 122B's file where its Vulkan run is the
  one apart.
- **The prompt**: eight chat-completions requests with pictures, rendered by llama.cpp's server with
  each file's template and vision part and cut by mtmd, are a fixture of one file for both
  (`engine/fixtures/ornith-pictures.*`: the two files give the same bytes): `servecheck` 8 of 8 on
  each file, the renderer unchanged; Jinja2 gives llama.cpp's text for all eight.
- **Into the 35B's text model**: llama.cpp's server on the 35B with its vision part reads the OCR
  picture ("Seven red boxes ship on Tuesday at 4:15.") and names the shapes; the lab's reference of
  the text model (`lab/qwen35.py run` on a prompt with a picture: mtmd's M-RoPE positions, the lab's
  rows at its places) writes the same tokens at 14 of 14 and 17 of 17 steps. The engine against that
  pass (`verify ... --picture`): all 4,240 picks, KL −1.8e-10, 106 of 106, `5acf0e9fb653037c` as one
  batch and in runs of 8; with its own encoder's rows KL 4.0e-10, all picks. The text gate keeps
  `94559c10398e2a9d` a token at a time and as one batch.

```
$E vision $VORN35 $C/qwen-vision/images/ocr.png OUT.bin --runs 2 --against $C/ornith-vision/embd-35b/ocr-ours.npy $C/ornith-vision/embd-35b/ocr-llama-gpu.npy $C/ornith-vision/embd-35b/ocr-llama-cpu.npy
$E servecheck $MORN35 engine/fixtures/ornith-pictures.json engine/fixtures/ornith-pictures.bin       # and $MORN: 8 of 8
$E verify $MORN35 $C/ornith-35b/warm-wiki-300.bin $C/ornith-vision/join/ocr-check.bin --vram-gb 9 --still --batch 128 --picture $C/ornith-vision/join/ocr-lab-rows.bin
```

What these runs cost: the lab's encoder 2 to 4 s a picture on the CPU (the 35B's file, the process
whole); llama.cpp's projector 0.05 to 0.13 s on Vulkan and 0.31 to 1.55 s on the CPU (the second
encode, both files); its server on the 35B up in 3 to 7
s, the 93-token prompt in 2.2 to 4.2 s, 16 to 25 tok/s written; the lab's text model 34 to 36 s for
106 and 109 positions.

**Not built or not tested**: when this section was written `serve` did not run these models; a
request with a picture from a client to the 35B, and one whose picture lies past 2,048 positions, are
in "Served" above. Still not: the 122B's text model with a picture (its run is not built); the 1920 x
1080 screenshot and JPEG on these files.
