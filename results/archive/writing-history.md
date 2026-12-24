# Writing a token: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [writing.md](../writing.md).

## The GPU's part of a written token, kernel by kernel

**Status:** Twenty-two passes (2026-11-26 to 2026-12-08), and between the twentieth and the twenty-first a study of a written pass's hand-off, each appended after the one before, on the GPU's part of a written token kernel by kernel, then on the drive, the RAM, the CPU and a prompt's pieces: the first eight at Qwen3.8-Flash-Next's shapes, the ninth on at Qwen4-35B-A3B's (the seventeenth and eighteenth on a prompt's piece, the nineteenth on a written pass, the twenty-second also on unsloth's UD-IQ4_XS). Later passes correct earlier ones where they say so. [What holds today](../writing.md#what-holds-today) says what the record supports as of its last pass and which claims were corrected; [The passes, by date](#the-passes-by-date) gives each pass's question and result, and whether a later pass corrected it. The opening that follows them is the first pass's, kept as written. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

In this file: [In short](#in-short) · [the second pass](../writing.md#the-second-pass) · [the RAM's rate](../writing.md#the-rams-rate-63-gbs-whatever-reads-it) · [the third pass](#the-third-pass-vram-for-experts-and-the-code-reply-at-50-toks-behind-two-switches) · [the fourth pass](../long-context.md#the-fourth-pass-the-contexts-positions-take-vram-only-as-the-context-fills) · [the fifth pass](#the-fifth-pass-the-drive-under-a-written-token-and-the-moves-leavers-taken-back-from-vram) · [the sixth pass](#the-sixth-pass-the-cpus-idle-for-its-cache-the-encoding-and-two-prices) · [the seventh pass](reading-history.md#the-seventh-pass-reading-a-prompt) · [the eighth pass](reading-history.md#the-eighth-pass-a-piece-with-the-drive-at-6-gbs) · [the ninth pass](#the-ninth-pass-qwen4-35b-a3bs-shapes) · [the tenth pass](#the-tenth-pass-fewer-dispatches-up-to-the-picks) · [the seventeenth pass](reading-history.md#the-seventeenth-pass-a-prompts-piece-kernel-by-kernel-and-its-attention-by-key-head) · [the eighteenth pass](reading-history.md#the-eighteenth-pass-a-pieces-products-and-its-delta-rules-norms) · [the nineteenth pass](#the-nineteenth-pass-a-written-passs-delta-rule-by-a-relay-down-its-rows-and-its-attention-by-class) · [a written pass's hand-off without its copies](#a-written-passs-hand-off-without-its-copies)

### The passes, by date

A row a pass, linked to its first section; the unnumbered study of a written pass's hand-off sits between the twentieth
and the twenty-first. A date is the pass's own where it gives one, otherwise the day the pass was added to this file.
"Later" names a pass that corrected the row or carried its work on.

| pass | date | shapes | the question | the main result | later |
|---|---|---|---|---|---|
| [first](#in-short) | 2026-11-26 | Flash-Next | where the GPU's part of a written token goes | four rewrites with the bits: the layers up to their picks 17.51 to 11.93 ms at 10,065 positions (kbench) | the second ("nearly mined out"), the sixteenth (the levels in workgroup memory) |
| [second](../writing.md#the-second-pass) | 2026-11-26 | Flash-Next | the CPU's experts, the wait rule, the GPU again, contexts to 131,072 | RAM 63 GB/s whatever reads it, 44.0 us an expert; the layers up to their picks 11.8 to 10.4 ms | its section of 2026-12-04 (the RAM that day), the fourth (a context's VRAM) |
| [third](#the-third-pass-vram-for-experts-and-the-code-reply-at-50-toks-behind-two-switches) | 2026-11-26 | Flash-Next | VRAM for experts, toward 50 tok/s on the code reply | exact-size memory: 3,013 experts for 2,891, 44.0 tok/s for 41.9; 50.0 and 51.0 behind two switches | |
| [fourth](../long-context.md#the-fourth-pass-the-contexts-positions-take-vram-only-as-the-context-fills) | 2026-11-26 | Flash-Next | the context's positions taking VRAM only as it fills | 3,470 experts for 1,165 at a context of 131,072; 44.4 tok/s for 36.6 | |
| [fifth](#the-fifth-pass-the-drive-under-a-written-token-and-the-moves-leavers-taken-back-from-vram) | 2026-11-28 | Flash-Next | the drive under a written token | the moves' leavers taken back from VRAM: the scripted session 30.9 to 33.6 tok/s | |
| [sixth](#the-sixth-pass-the-cpus-idle-for-its-cache-the-encoding-and-two-prices) | 2026-11-28 | Flash-Next | the CPU's idle for its cache, the encoding | the pull of 3 experts a layer 1.9% by tok/s for 3.7% priced; not kept | |
| [seventh](reading-history.md#the-seventh-pass-reading-a-prompt) | 2026-11-29 | Flash-Next | a prompt's batch kernels | a piece's products 1,685 to 1,089 ms (kbench); the prompt no faster, the drive's | the eighth (the drive at 6 GB/s); the matrix units from 512 positions ([../reading.md](../reading.md#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09)) |
| [eighth](reading-history.md#the-eighth-pass-a-piece-with-the-drive-at-6-gbs) | 2026-11-29 | Flash-Next | a piece with the drive at 6 GB/s | still the drive's: busy 6.18 s of 6.5 at 5.73 GB/s | |
| [ninth](#the-ninth-pass-qwen4-35b-a3bs-shapes) | 2026-12-04 | Qwen4-35B-A3B | its shapes' profile | the VRAM experts' gate and up asking for a thread's whole walk: 2.46 to 2.03 ms a pass of one position; the code prompt 120.59 to 128.67 tok/s | the tenth (runs of 7 and 8), the nineteenth (a step's attention) |
| [tenth](#the-tenth-pass-fewer-dispatches-up-to-the-picks) | 2026-12-04 | Qwen4-35B-A3B | fewer dispatches up to the picks | the mixers in one kernel, the picks: the code prompt 129.45 to 131.28 tok/s | the fourteenth (the write-backs) |
| [eleventh](drafting-history.md#the-eleventh-pass-the-heads-draft-step) | 2026-12-04 | Qwen4-35B-A3B, the head | the head's draft step | some 0.44 ms on the GPU against 0.25 of bytes; encoded ahead, about 0.07 ms a later step | the thirteenth (its price) |
| [twelfth](drafting-history.md#the-twelfth-pass-what-a-passs-first-draft-step-waits-for) | 2026-12-04 | Qwen4-35B-A3B, the head | what a pass's first draft step waits for | the GPU begins about 0.15 ms late after an idle; work behind the output, about 0.07 ms a pass | the thirteenth (its price); its drawn runs' budget |
| [thirteenth](../drafting.md#the-thirteenth-pass-the-next-passs-first-draft-step-on-a-guess-behind-the-output) | 2026-12-05 | Qwen4-35B-A3B, the head | the first draft step on a guess | its wait 0.47 to 0.56 ms a pass to 0.01; 1 to 2% for the 3.6% priced | its drawn runs' budget |
| [fourteenth](#the-fourteenth-pass-a-kernels-machine-code-and-two-rewrites-with-their-bits) | 2026-12-05 | Qwen4-35B-A3B | the driver's machine code | the delta rule of runs and the write-backs with their bits: `chat.bin` 115.60 and 116.26 to 118.96 tok/s, prompts read 16 to 20% faster | the nineteenth (a step's delta rule), the twenty-second (runs to eight on the relay) |
| [fifteenth](../writing.md#the-fifteenth-pass-the-routers-picks-and-what-was-priced-after-the-fourteenth) | 2026-12-05 | Qwen4-35B-A3B | the router's picks | by ranks and merges: 0.246 and 0.252 to 0.181 and 0.191 ms a step in the step | |
| [sixteenth](#the-sixteenth-pass-what-a-pass-waits-for-after-its-picks-and-the-iq4_nl-levels-in-workgroup-memory) | 2026-12-06 | Qwen4-35B-A3B | what a pass waits for after its picks | the IQ4_NL levels in workgroup memory: a pass's shared and VRAM experts 8 to 12% shorter | the nineteenth (its price of the copies) |
| [seventeenth](reading-history.md#the-seventeenth-pass-a-prompts-piece-kernel-by-kernel-and-its-attention-by-key-head) | 2026-12-06 | Qwen4-35B-A3B, a prompt's piece | a piece kernel by kernel | the attention by key head: the chat prompt 822.69 to 935.65 tok/s | the eighteenth |
| [eighteenth](reading-history.md#the-eighteenth-pass-a-pieces-products-and-its-delta-rules-norms) | 2026-12-06 | Qwen4-35B-A3B, a prompt's piece | a piece's products and its delta rule's norms | the halving by pairs, the norms eight at a time: 974.44 to 997.85 tok/s | the matrix units from 512 positions ([../reading.md](../reading.md#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09)) |
| [nineteenth](#the-nineteenth-pass-a-written-passs-delta-rule-by-a-relay-down-its-rows-and-its-attention-by-class) | 2026-12-07 | Qwen4-35B-A3B | a written pass's delta rule and attention | the relay, 0.730 to 0.521 ms of a step in the step; with the attention by class, 106.40 to 109.16 tok/s | the twentieth and the twenty-second (the relay's later forms) |
| [twentieth](#the-twentieth-pass-a-short-runs-mixers-down-products-asking-ahead-and-the-delta-rules-relay-with-a-runs-norms-outside-its-walk) | 2026-12-07 | Qwen4-35B-A3B | what is left above the floor up to the picks | runs of three and four 0.21 to 0.36 ms less up to the picks; nothing found that takes 0.4 ms off a step | the hand-off (its price of h′ and the picks) |
| [the hand-off](#a-written-passs-hand-off-without-its-copies) | 2026-12-07 | Qwen4-35B-A3B | a layer's hand-off between the GPU and the CPU | the picks written by their kernel, the CPU's sum into VRAM: 115.78 and 115.54 to 117.29 tok/s at the word's load | |
| [twenty-first](#the-twenty-first-pass-weights-read-into-the-cards-cache-beside-the-kernels-that-wait-and-a-layers-mixer-and-the-rest-in-one-compute-pass) | 2026-12-08 | Qwen4-35B-A3B | weights read into the cache beside the kernels that wait; one pass a layer | a pass of one position's layers up to their picks 5.74 and 5.75 to 5.44 and 5.45 ms | |
| [twenty-second](#the-twenty-second-pass-a-short-runs-experts-with-its-positions-together-and-unsloths-short-rows-by-eight-threads) | 2026-12-08 | Qwen4-35B-A3B, UD-IQ4_XS and the 4-bit-experts file | a short run's experts, short rows, runs of five to eight, the state's copies | written 3.9 to 4.1% more on UD-IQ4_XS; 6,297 to 6,512 experts in VRAM with the state in two copies | |

From here to its "Not done" is the first pass as it was written on 2026-11-26, at Qwen3.8-Flash-Next's shapes: its "In short" and "A written token on main now" are that day's summary, kept as written, and [What holds today](../writing.md#what-holds-today) is what holds now.

A study of 2026-11-26. The question:
where the GPU's part of a written token goes, which kernels run above the floor their bytes
set, and the largest of those rewritten, each with its gain and what it does to the bits.

### In short

- **The kernels were not at their floor, and the memory was not at its limit.** The card reads
  565 to 568 GB/s (98% of its rated 576), and the step's Q8_0 kernel reads 547 to 561 GB/s on
  any matrix of 36 MB or more. The 488 GB/s of record was the products measured alone by kind
  (8.33 ms here). Inside a step they took 10 to 10.8 ms, and the rest of the layer up to the
  picks had four kernels far above their bytes.
- **Four rewrites, all keeping the bits, are on main.** On kbench (the step
  as qwen4.rs submits it, random weights in the file's shapes, one job, all four switched off
  and on), the layers up to their picks take:

  | position | before | after |
  |---|---|---|
  | 2,000 | 15.71 ms | 11.25 |
  | 10,065 | 17.51 | 11.93 |
  | 17,000 | 17.94 | 12.21 |

  The shared and VRAM experts went from 4.26 to 2.72 ms, the output from 1.31 to 1.26. The
  real engine's numbers are in each rewrite's section. The scripted session, never
  waiting, went 26.0 → 27.6 tok/s written after the first rewrite, 29.1 after the second and
  30.8 after the third and fourth.
- **What is left** above the floor of its bytes at 540 GB/s, up to the picks: about 4.5 ms of
  11.7 at 10,000 positions, in pieces of 0.7 ms or less ("What is left", below). The largest,
  the hc products, belong to the forward pass.
- **The second position of a short run** cost 7 ms because a run of 2 to 8 positions took the
  batch's product kernel. One row and 8 positions a workgroup, the same bits, bring it to 2.4
  ms. It was built from the recipe (main 77d4b7f). On the engine, a run of
  2 went 20.8 → 16.4 ms and a run of 4 22.8 → 18.8.

### A written token on main now (bf43535 and 77d4b7f), kernel by kernel

`kbench step POS 1 10` and `kbench kinds POS`, ms a written token, at positions 2,000 and 10,065.
The columns:
- **timestamped**: the kernel in a pass of its own with a timestamp after it, which adds 1 to
  1.6 us a kernel; the rate is the bytes over this time.
- **alone**: all of a kind's runs one after another in one pass, on the step's own buffers.
- **in the step**: what leaving the kind out of the step's one pass takes off. These sum to the
  step: 14.82 ms against 14.72 at 2,000, and 15.37 against 15.37 at 10,065.
- **above**: in the step, less the floor.
- **floor**: the bytes at 540 GB/s. For a product the bytes are its weights; for the rest, what
  the kernel must touch once.

| kernel (runs a token) | MB | floor | timestamped (GB/s) | alone | in the step | above | at 10,065: in the step | above |
|---|---|---|---|---|---|---|---|---|
| linear: q,k,v,z,b,a Q8_0 16480x2560 (36) | 1,614 | 2.99 | 3.25 (497) | 2.96 | 3.05 | 0.06 | 3.03 | 0.04 |
| linear: out Q8_0 2560x6144 (36) | 602 | 1.11 | 1.45 (414) | 1.17 | 1.34 | 0.22 | 1.34 | 0.22 |
| output: logits Q8_0 248320x2560 (1) | 675 | 1.25 | 1.22 (556) | 1.21 | 1.23 | 0 | 1.21 | 0 |
| VRAM experts: gate, up IQ4_NL (48, 6 in VRAM) | 531 | 0.98 | 1.13 (468) | 1.11 | 1.10 | 0.11 | 1.09 | 0.11 |
| delta rule (36) | 226 | 0.42 | 0.55 (410) | 0.70 | 0.92 | 0.50 | 0.90 | 0.48 |
| attention: q,k,v Q8_0 13312x2560 (12) | 434 | 0.81 | 0.93 (470) | 0.82 | 0.82 | 0.01 | 0.81 | 0 |
| hc_attn_down Q8_0 324x10240 (48) | 169 | 0.31 | 0.82 (207) | 0.78 | 0.79 | 0.48 | 0.76 | 0.45 |
| attention: attend (12) | 98 / 101 | 0.18 / 0.19 | 0.79 (125) | 0.74 | 0.72 | 0.54 | 0.87 | 0.69 |
| VRAM experts: down IQ4_NL (48) | 265 | 0.49 | 0.70 (378) | 0.63 | 0.62 | 0.13 | 0.63 | 0.13 |
| hc_ffn_down IQ4_NL 324x10240 (48) | 90 | 0.17 | 0.68 (133) | 0.64 | 0.61 | 0.44 | 0.62 | 0.45 |
| indexer: select (12) | 0 / 15 | 0 / 0.03 | 0.04; 0.57 at 10,065 | 0.01 | 0.01 | 0.01 | 0.54 | 0.51 |
| router: picks (48) | 0.2 | 0 | 0.47 | 0.39 | 0.45 | 0.45 | 0.43 | 0.43 |
| hc_attn_up Q8_0 10240x320 (48) | 167 | 0.31 | 0.53 (317) | 0.43 | 0.43 | 0.12 | 0.42 | 0.11 |
| shared: gate, up Q8_0 1280x2560 (48) | 167 | 0.31 | 0.49 (339) | 0.38 | 0.37 | 0.06 | 0.39 | 0.08 |
| attention: out Q8_0 2560x6144 (12) | 201 | 0.37 | 0.42 (483) | 0.39 | 0.40 | 0.03 | 0.37 | 0 |
| hc_ffn_up IQ4_NL 10240x320 (48) | 88 | 0.16 | 0.42 (212) | 0.30 | 0.27 | 0.10 | 0.27 | 0.11 |
| router bf16 513x2560 (48) | 126 | 0.23 | 0.42 (302) | 0.31 | 0.31 | 0.08 | 0.30 | 0.07 |
| after_mixer: write-back, norm (48) | 9 | 0.02 | 0.37 | 0.21 | 0.34 | 0.32 | 0.33 | 0.32 |
| after_moe: write-back, norm (47) | 9 | 0.02 | 0.37 | 0.21 | 0.33 | 0.32 | 0.34 | 0.32 |
| shared: down Q8_0 2560x640 (48) | 84 | 0.15 | 0.33 (252) | 0.21 | 0.21 | 0.05 | 0.22 | 0.06 |
| lowrank (96) | 0.4 | 0 | 0.27 | 0.07 | 0.08 | 0.08 | 0.10 | 0.10 |
| combine (96) | 9 | 0.02 | 0.20 | 0.07 | 0.04 | 0.03 | 0.03 | 0.02 |
| swiglu (48) | 0.4 | 0 | 0.11 | 0.03 | 0.06 | 0.06 | 0.03 | 0.03 |
| indexer: q,k bf16 640x2560 (12) | 39 | 0.07 | 0.11 (371) | 0.04 | 0.07 | 0 | 0.10 | 0.02 |
| conv (36) | 15 | 0.03 | 0.09 | 0.04 | 0.07 | 0.04 | 0.07 | 0.05 |
| indexer prep, pool; attention prep (36) | 2 | 0 | 0.10 | 0.04 | 0.11 | 0.11 | 0.02 | 0.02 |
| n-gram (4), first (1), output's small (5) | 24 | 0.04 | 0.10 | 0.08 | 0.09 | 0.05 | 0.15 | 0.10 |

The delta rule's three numbers disagree (0.55 timestamped, 0.70 alone, 0.92 left out of the
step). Its cost is uncertain to 0.2 ms. Leaving it out may also take off write-backs of its
state, 3.1 MB a layer written each token, that land on later kernels.

Not in any kernel: a command buffer a layer with the CPU's sum copied in (2.45 ms with no CPU
work; 13 to 23 us a layer beside the CPU's part), h′ and the picks to RAM 0.10 ms, the logits
to RAM 0.02 ms. Totals, on the step as qwen4.rs submits it (`kbench engine POS 1 10`):

| | position 2,000 | 10,065 | 17,000 |
|---|---|---|---|
| up to the picks | 11.25 ms | 11.93 | 12.21 |
| shared and VRAM experts | 2.71 | 2.72 | 2.72 |
| output | 1.26 | 1.25 | 1.26 |

### How it was measured

`engine/src/bin/kbench` builds the step's GPU side with no model file:
- the fixed weights are random numbers in the file's shapes and qwen4.rs's layouts;
- every kernel is qwen4_kernels.rs's, built with qwen4.rs's constants;
- each layer is dispatched and submitted as qwen4.rs's `step_inner` does it (a pass for the
  mixer, one for the rest, one for the experts, a command buffer a layer, the events);
- 6 of the 10 picks are in VRAM.

It reproduces the engine's clock. Up to the picks it gives 15.17 ms at position 1,600 and
17.48 at 10,065, where the engine gives 14.9 at a context of 1,600 and 17.4 at 10,000. The
shared and VRAM experts take 4.25 (the engine 4.5) and the output 1.31 (the engine 1.3).
The benchmark began from an earlier uncommitted one (commit bbfbe14 says so).

```
K=engine/target/release/kbench.exe
$K engine POS 1 10            the step as qwen4.rs submits it: KEYHOLE_TIMES's four parts on the GPU's clock
$K step POS [COUNT] 10        every kernel and copy with a timestamp after it (about 1 us a kernel more)
$K kinds POS                  each kind alone, and what leaving it out of the step takes off
$K mem; $K chains; $K gaps    the memory's rate; 4 GB of the step's matrices shape by shape; dispatch and hand-off costs
$K rewrites                   every rewrite's bits against the kernel it replaced, on random inputs
KBENCH_ROUTED=old KBENCH_ATTEND=old KBENCH_PICK=old KBENCH_SELECT=old $K engine 10065 1 10    the kernels as they were
```

All outputs are in `results/cache/qwen-kernels/` (k2-* before the rewrites, k14-* and k15-*
after them).

### The profile, before and after

`kbench step POS 1 10`: ms a written token, each kernel in a pass of its own with a timestamp
after it. The floor is the bytes at 540 GB/s. For a product the bytes are its weights; for
the rest they are what the kernel must touch once (the attention: the keys and values it
reads).

| kernel (runs a token) | MB | floor | 2,000 before | 10,065 before | 2,000 after | 10,065 after | 17,000 after |
|---|---|---|---|---|---|---|---|
| linear: q,k,v,z,b,a Q8_0 16480x2560 (36) | 1,614 | 2.99 | 4.06 | 4.06 | 3.25 | 3.24 | 3.25 |
| attention: attend (12) | 98 | 0.18 | **2.87** | **3.90** | 0.79 | 0.90 | 0.89 |
| VRAM experts: gate, up (48) | 531 | 0.98 | 2.03 | 2.03 | 1.13 | 1.13 | 1.13 |
| VRAM experts: down (48) | 265 | 0.49 | 1.21 | 1.21 | 0.70 | 0.69 | 0.70 |
| linear: out Q8_0 2560x6144 (36) | 602 | 1.11 | 1.62 | 1.62 | 1.45 | 1.45 | 1.45 |
| router: picks (48) | 0.2 | 0 | **1.37** | **1.37** | 0.47 | 0.47 | 0.47 |
| output: logits Q8_0 (1) | 675 | 1.25 | 1.26 | 1.26 | 1.22 | 1.21 | 1.22 |
| attention: q,k,v Q8_0 13312x2560 (12) | 435 | 0.81 | 1.09 | 1.09 | 0.93 | 0.92 | 0.92 |
| hc_attn_down Q8_0 324x10240 (48) | 169 | 0.31 | 0.82 | 0.82 | 0.82 | 0.82 | 0.84 |
| indexer: select (12) | 15 at 10,065 | 0.03 | 0.04 | **0.81** | 0.04 | 0.57 | 0.88 |
| hc_ffn_down IQ4_NL 324x10240 (48) | 90 | 0.17 | 0.69 | 0.69 | 0.68 | 0.68 | 0.68 |
| delta rule (36) | 226 | 0.42 | 0.61 | 0.61 | 0.55 | 0.55 | 0.55 |
| hc_attn_up Q8_0 10240x320 (48) | 167 | 0.31 | 0.55 | 0.55 | 0.53 | 0.53 | 0.53 |
| shared: gate, up Q8_0 (48) | 167 | 0.31 | 0.52 | 0.53 | 0.49 | 0.49 | 0.49 |
| attention: out Q8_0 2560x6144 (12) | 201 | 0.37 | 0.50 | 0.50 | 0.42 | 0.41 | 0.41 |
| router bf16 513x2560 (48) | 126 | 0.23 | 0.45 | 0.45 | 0.42 | 0.41 | 0.42 |
| hc_ffn_up IQ4_NL 10240x320 (48) | 88 | 0.16 | 0.43 | 0.43 | 0.42 | 0.42 | 0.42 |
| after_moe, after_mixer (95) | 18 | 0.03 | 0.74 | 0.74 | 0.74 | 0.75 | 0.74 |
| shared: down Q8_0 (48) | 84 | 0.16 | 0.35 | 0.35 | 0.33 | 0.33 | 0.33 |
| lowrank, combine (192) | 9 | 0.02 | 0.41 | 0.41 | 0.47 | 0.41 | 0.41 |
| indexer q,k bf16, prep, pool; attention prep; conv; swiglu; n-gram; first (~180) | 60 | 0.11 | 0.51 | 0.50 | 0.47 | 0.47 | 0.48 |
| **all kernels** | 5,647 | 10.46 | 22.17 | 23.95 | 16.34 | 16.88 | 17.22 |

What is in no kernel at all:
- **A command buffer a layer and the CPU's sum copied in: 2.45 ms a token.** That is with the
  CPU's part taking no time: the GPU waits for the CPU to encode and submit the next layer. In
  the engine this time is inside "idle until the CPU's sums". When the CPU is the slower side,
  as in every written token, the hand-off adds only 13 to 23 us a layer beside the CPU's own
  work (`kbench gaps`: the round trip is 59 us at 0 us of CPU work, 113 to 123 us at 100 us),
  0.6 to 1.1 ms a token.
- **h′ and the picks copied to RAM: 0.10 ms.** There is no read-back of the picks: the CPU
  reads mapped RAM after an event.
- **The embedding and n-gram rows from RAM: 0.01 ms.** The logits to RAM: 0.02.
- **A dispatch after one it depends on costs 1.07 to 1.10 us alone** (`kbench gaps`). The step
  has 1,066 dispatches, about 650 of them before the picks. In a pass of its own a dispatch
  costs 4.0 us, and with a timestamp after it 6.6. qwen4.rs puts a part's kernels in one pass,
  so the 1.1 us applies.
- **Encoding and submitting on the CPU: 2.6 to 3.0 ms a token**, hidden behind the GPU. The
  engine's own figure is 4.2.
- **The sum.** The kernels of the layers up to their picks add to 16.76 ms with their
  timestamps, against 15.70 in the engine's way, before the rewrites at 2,000. The timestamps
  cost about 1.6 us a kernel. The shared and VRAM experts add to 4.22 against 4.25, and the
  output to 1.32 against 1.31. Without timestamps, all 1,066 kernels in one pass with no
  hand-off: 20.69 ms before and 15.37 after at 10,065 (`kbench kinds`). Leaving each kind out
  in turn, the parts sum to 15.37 after, so nothing is missing.

### The rewrites

Each rewrite replaces one kernel's text in `qwen4_kernels.rs` and nothing else. Each keeps every
sum in the order it had: `kbench rewrites` runs the kernel before (kept verbatim in kbench) and
the kernel after on random inputs, and every output word is the same in all of them. Each was
gated on the real model:
- `verify` with model-check-qwen.bin, --vram-gb 9: --still gives f6619eb5c28cdb77, --still
  --batch 46 gives f6619eb5c28cdb77, and without --still 17824bbef4fa73ec with 88 moved;
- for the attention and after it, the budget-of-8 file: --still and --batch 49 give
  0887f49479e0968f;
- all picks the same; cargo test, 63 passed.

#### 1. The VRAM experts' Routed (main 301183b, from 7e12741): 1.6 ms before the picks

**What.** The cause of the products' lost speed, found by bisection (`KBENCH_ONLY`).

**What was ruled out.**
- An input just written by the kernel before: no effect (`kbench context`).
- The clock after the GPU had little to do: no effect (`kbench ramp`).
- The IQ4_NL levels as a constant array: moving them to workgroup memory slowed the VRAM
  experts by 0.6 ms and sped the hc products by 0.27.

**What it was.** Only the VRAM experts' kernels before a product slowed it: linear in went from
3.13 to 3.94 ms. `per_position` copied each position's 112-byte Routed into a
`var<private> p: Routed`, which the kernels index at run time. That private copy most likely
lands in scratch memory, and it cost the experts' kernels and then the next layer's large reads.

**The fix.** Read the fields from the storage array where they are used. It replaces
`per_position`'s body: the private `p`, the copy `p = routeds[at]`, and the uses `p.n`,
`p.slot[`, `p.weight[`.

| on kbench | before | after |
|---|---|---|
| VRAM experts gate/up | 2.03 ms | 1.13 |
| VRAM experts down | 1.21 ms | 0.69 |
| linear in | 4.05 ms | 3.24 |
| up to the picks | 15.67 ms | 14.09 |

On the real engine (code.bin then 100 tokens never waiting, --ram-gb 24, two builds in one job):

| | before | after |
|---|---|---|
| up to the picks | 14.87 ms | 13.27 |
| shared and VRAM experts | 4.63 ms | 2.94 |
| a VRAM expert | 8.0 us | 5.6 |
| written | 32.28 tok/s | 34.89 |

Bits: act and mix are the same in every word. In the step, a product now runs within 0.1 to
0.3 ms of its time alone.

#### 2. The attention (main 40c1df9, from 47acf4d): 2.0 to 2.7 ms before the picks

**What.** ATTEND gave each (head, position) a workgroup that computed each score three times
over (for the maximum, the sum and the numerators). A thread then waited on each value before
it asked for the next.

**The fix.**
- Each score is kept in workgroup memory (an override-sized array, 8 KB at the file's budget)
  by the thread that reads it again.
- Each numerator's place in the context is staged beside it.
- A thread loads eight values before it adds them, in its old order.
- Same grid, same bindings; steps and batches both use it. It replaces ATTEND's phase loops
  (top, sum, numerators and values) and adds `whence`, `MOST` and `kept`.

**The numbers.**

| attend alone, kbench | before | after |
|---|---|---|
| position 2,000 | 2.77 ms | 0.79 |
| 10,065 | 3.61 ms | 0.90 |
| 17,000 | 3.64 ms | 0.89 |

On the real engine (wiki-tokens.bin, 2,743 tokens, then 100 written in the sparse attention):
up to the picks 15.14 → 12.57 ms, the same 100 tokens, and the prompt 168.6 → 170.8 tok/s.

**Bits.** The same in every word, dense, sparse and across the budget's edge, runs of 1 to 12.

Tried on the way:
- Two kernels, the scores into a buffer by a kernel of their own (rewrites::attend_scores,
  attend_split): the same bits and no faster than the one kernel, so not kept.
- 16 or 32 values ahead: slower (0.71 and 1.22 ms for 0.54).

#### 3. The router's picks (main bf43535, from 3e8ace9): 0.9 ms before the picks

**What.** PICK ranked each of 512 experts against all others in its one workgroup:
512 x 512 comparisons, 23 of its 28 us (timed by cutting the ranking out: `KBENCH_PICK=rank`).

**The fix.** A bitonic sort of the 512 places in workgroup memory gives the same order (logits
down, ties to the lower number). The table of VRAM slots is also read by all threads at the
start, worth 1 us. It replaces the ranking loop and the two `order[rank]` writes, and turns
`slots[e]` into `slot_of[e]`.

| | before | after |
|---|---|---|
| the picks alone, kbench | 1.375 ms | 0.472 |
| up to the picks, real engine (same run as the attention's) | 12.57 ms | 11.69 |

**Bits.** picked and Routed are the same exact and under masks (stand-in rules 0, 1, 2, with 0 or
1 waited for, tied logits). Never waiting, the KEYHOLE_TRACE of code.bin plus 60 tokens with
--vram-gb 7 --no-wait 0 is the same in all 2,989 lines, before and after.

Tried: the first thread's list of picks in workgroup memory instead of a private array: no
change.

#### 4. The indexer's select (main bf43535, from e15d285): 0.2 to 0.3 ms before the picks, growing with the context

**What.** IDX_SELECT found the BUDGET-th best block score by halving on its bits: 31 rounds,
each a count and a sum over the workgroup.

**The fix.** A radix select: 4 rounds of an 8-bit histogram in workgroup memory and a suffix
sum over its 256 bins. It finds the same threshold, so the same blocks in the same order. It
replaces the halving loop and adds `hist` and `digit`.

| the select alone, kbench | before | after |
|---|---|---|
| position 5,000 | 0.52 ms | 0.34 |
| 10,065 | 0.81 ms | 0.57 |
| 17,000 | 1.20 ms | 0.87 |

Real engine at 2,800 positions (only 700 blocks): 11.69 → 11.58 ms.

**Bits.** The chosen blocks are the same at 2,051 to 16,996 positions, with scores spread and
with most scores 0 (ties).

Most of what is left is the scores of every block, all in the one workgroup of a position. With
no rounds at all the kernel takes 0.49 ms at 10,065. Loading each block's key whole before the
products gained nothing (0.58 ms).

#### 5. A short run's second position (main 77d4b7f, built in the forward pass from this recipe)

**What.** `kbench step 2000 COUNT`, runs of 1 and 2 positions: the second position adds 8.0
ms, of which the products are 7.6:
- hc up: 0.53 → 1.98 and 0.42 → 2.01 ms
- hc down: 0.82 → 1.71 and 0.68 → 1.37
- linear out: 1.45 → 2.12
- shared down: 0.33 → 0.89

qwen4.rs's `dispatch` sends any count above 1 to the batch kernel, 8 rows by 8 positions a
workgroup. For 2 positions it computes 8, with an eighth of the step's workgroups.

**The fix.** qwen4_kernels.rs's PRODUCT with one row and 8 positions, `source(1, k::TB)`, on
the step's grid. It gives every word of y as the step kernel and the batch kernel do
(`kbench rewrites products`: Q8_0, IQ4_NL and bf16 in the step's shapes, 2, 5 and 8
positions). kbench, the step as qwen4.rs submits it, `KBENCH_SHORT=0` (the batch kernel) against the new default:

| positions | up to the picks, now | with the fix |
|---|---|---|
| 1 | 12.16 ms | 12.17 |
| 2 | 19.13 | 14.61 |
| 4 | 19.91 | 15.70 |
| 8 | 22.28 | 19.61 |

It is a third pipeline in `product()` and a branch in `dispatch()` (qwen4.rs). With main's other
kernels the same runs now take 11.25, 13.68, 14.81 and 18.75 ms (below).

### What is left, and where (at 10,065 positions, after the four rewrites)

Each kernel's cost inside the step is taken as what leaving it out takes off (`kbench kinds
10065`; these sum to the step, 15.37 ms in one pass). Up to the picks that is 11.75 ms, where the
engine's way gives 11.92 with its copies and command buffers. The floor of the same bytes at
540 GB/s is 7.3 ms. **About 4.5 ms is above it:**

| above the floor, ms a token | |
|---|---|
| hc down and up, the four narrow products (the forward pass's) | 1.13 |
| the attention's attend | 0.69 |
| the indexer's select (0.33 at 5,000, 0.83 at 17,000) | 0.51 |
| the delta rule | 0.48 |
| the two write-backs with their norms (after_mixer, after_moe: 4 workgroups each) | 0.64 |
| the router's picks | 0.43 |
| linear out | 0.22 |
| lowrank, combine, conv, n-gram, indexer prep and pool, first | 0.25 |
| router, linear in, attention in and out | 0.11 |

Roughly 0.7 ms of all this is the 1.1 us each of the some 650 dispatches cost by themselves.
**The vein is nearly mined out within qwen4_kernels.rs alone.**
- Every remaining kernel there is 0.7 ms or less above its floor.
- The two largest of those (attend, select) are each one workgroup per head or per position.
  They need more workgroups, which means a new grid or buffer in qwen4.rs.
- The narrow products are the forward pass's.
- Getting everything to its floor would give about 4.5 ms of a 34 ms token. Realistically,
  without touching qwen4.rs, 1 to 1.5 ms is left.

**The GPU is now a third of a written token.** On the real engine at 2,800 positions, never
waiting, the GPU's clock per token reads: up to the picks 11.6 ms, the shared and VRAM
experts 2.1, the output 1.25, and idle until the CPU's sums 19.0. The CPU's experts are the
larger part: 48% of the picks are RAM's in the real sessions.

### What I saw and left alone, with its numbers

- **The big products inside the step against alone, after `per_position`: 2% is left of the
  25%.** At 2,000 the Q8_0 products take 8.63 ms in the step (476 GB/s) against 8.35 alone
  (492) and a floor of 7.61. Every product with its IQ4_NL and bf16 kin takes 11.66 in the
  step against 11.43 alone. The rest of it, linear out 1.34 against 1.17 and linear in 3.05
  against 2.96, is the 2 to 3 us that a dispatch and its tail cost whatever the size.
- **The small kernels: about 1.1 ms in the step, not 2.** The 2 ms is the timestamped figure,
  each kernel paying 1 to 1.6 us for its own pass and timestamp. The kernels counted are
  lowrank, combine, conv, swiglu, the two write-backs with their norms, the attention's and
  the indexer's preps and pool, the n-gram's, and first. Together they take 1.58 ms
  timestamped, 1.07 in the step and 0.71 alone. Two thirds of it is the two write-backs
  (after_mixer, after_moe: 0.33 ms each in the step, 4 workgroups of 256 a kernel, each walking
  its stream twice around a sum over the workgroup). The rest is dispatches: a dependent
  dispatch costs 1.1 us by itself, so fusing everything small would save some 0.3 to 0.5 ms,
  and it needs qwen4.rs's jobs.
- **A new command buffer a layer.** With the CPU's part taking no time it is 2.45 ms a token:
  the GPU waits for the CPU to encode and submit. When the CPU is slower, as in every written
  token here, it costs 13 to 23 us a layer beside the CPU's own work, 0.6 to 1.1 ms a token.
  That is gpu.rs and qwen4.rs.
- **The narrow products, left to the forward pass.** hc_attn_down, hc_attn_up,
  hc_ffn_down and hc_ffn_up take 2.08 to 2.10 ms of a token in the step (timestamped 2.45),
  against a floor of 0.95: 1.13 above. The 324-row ones run at 207 and 133 GB/s with one
  workgroup a row, 324 of them. In a run of 2 positions they are 1.6 of the second position's
  2.4 ms: 0.82 → 1.17, 0.53 → 0.97, 0.68 → 0.93, 0.42 → 0.99 (`kbench step 2000 2 10`). The
  short run's kernel computes 8 positions for 2, and on rows of 320 the arithmetic shows.
- **Short runs on main (77d4b7f)**, kbench up to the picks:

  | positions | up to the picks |
  |---|---|
  | 1 | 11.25 ms |
  | 2 | 13.68 |
  | 4 | 14.81 |
  | 8 | 18.75 |

  From 1 position to 8 the largest growths are the VRAM experts (1.13 → 3.66 and 0.70 →
  2.34 ms: each position reads its own experts, even when its neighbours picked the same),
  the delta rule (0.55 → 2.55: the positions walked in order in one workgroup a head) and the
  attention (0.79 → 1.86).

### For the second pass over the kernels

**Where I would look next**, in order of ms before the picks at a real session's 5,000 to 17,000
positions:
1. **The narrow products** (1.1 ms; more in short runs). These are planned in the forward
   pass. A 324-row product needs more than one workgroup a row; a sum split over workgroups
   keeps its bits if each thread's partial stays as it is and the tree is done in its order
   in a second step.
2. **attend** (0.69 ms at 10,065). One workgroup per head is now only 24 workgroups. A head's 64
   value columns could go to 4 workgroups, each holding the head's scores (8 KB) and folding
   them in ATTEND's tree order. That keeps the bits, but it needs the grid in qwen4.rs
   ([HEADS x 4, count]).
3. **select** (0.51 ms at 10,065, 0.83 at 17,000, growing with the context). Most of it is the
   scores of every block, computed in one workgroup a position (0.49 ms with the search cut
   out). Scores computed by many workgroups into a buffer, for runs of up to 8, then the search
   in one workgroup, keep the bits (each block's score is one thread's, as now). They need a
   buffer and a dispatch in qwen4.rs.
4. **The delta rule** (0.5 ms, uncertain to 0.2), its state loaded ahead in the two walks. Then
   the two write-backs (0.64 ms together), then the picks' first-thread part (some 4.6 us a call,
   timed with `KBENCH_PICK=serial`: about 0.2 ms a token).
5. **Short runs, for the head:** a short run's VRAM experts by expert, as a long batch's are
   (`experts_many`), so that positions sharing an expert read it once.

**What I believe is not worth looking at:**
- **The large Q8_0 products.** They are within 1 to 3% of their floor in the step (linear in
  3.03 to 3.05 ms for a floor of 2.99, attention in 0.81, logits 1.21 to 1.23 for 1.25). Rows
  per workgroup (1, 2, 4, 8), workgroups of 64 to 256 threads, and an input just written by the
  kernel before all gave the same speed.
- **The memory.** No read pattern beats 566 to 568 GB/s, a grid stride with one load in flight
  a thread.
- **The VRAM experts.** 0.24 ms above their floor together, and they run beside the CPU's
  experts: off the written token's critical path whenever RAM's picks take longer.
- **The output's logits** (558 GB/s), the router (0.07 above), the n-gram's kernels.

### What was tried and did not help

| tried | what it gave |
|---|---|
| IQ4_NL levels in workgroup memory (`KBENCH_NL=shared`) | hc products 0.27 ms faster, VRAM experts 0.6 slower: not kept |
| A step's products with 2, 4 or 8 rows a workgroup (PERIOD apart), or 2 or 4 rows a workgroup of 128 or 256 threads (rewrites::q8_wide) | the same bits, the same speed alone and in context (80.7 to 84.8 us for 82 to 83) |
| The attention as two kernels | the same as one, more dispatches |
| The attention with 16 or 32 values ahead | slower |
| The picks' slot table read up front | 1 us a call |
| The picks' list in workgroup memory | nothing |
| The select's keys loaded whole before the products | nothing |

### Repeating the two most important rows (one short rig job each)

```
# 1. All four rewrites off and on, on the step as qwen4.rs submits it (some 40 s with the build):
bash $MAIN/rig.sh NAME 120 bash -c "cargo build --release --offline --manifest-path engine/Cargo.toml --bin kbench && \
  for p in 2000 10065 17000; do KBENCH_ROUTED=old KBENCH_ATTEND=old KBENCH_PICK=old KBENCH_SELECT=old $K engine \$p 1 10; $K engine \$p 1 10; done"
#    expect, up to the picks: 15.71 / 11.25, 17.51 / 11.93, 17.94 / 12.21 ms

# 2. Every rewrite's bits against the kernel it replaced (some 20 s):
bash $MAIN/rig.sh NAME 120 $K rewrites                # ends "the same bits"
```

On the real engine, a run's KEYHOLE_TIMES=1 line "the layers up to their picks" is the number
to read: main before 301183b against a build of this branch, `run MFLASH WARMQ
C/qwen-engine/wiki-tokens.bin --tokens 100 --ctx 32768 --ram-gb 24 --no-wait 0`, about 42 s each.

### Not done

- The attention split over more workgroups (its d across 4), and the select's scores over more
  workgroups: each needs a grid or a buffer in qwen4.rs.
- The two write-backs and norms with more parallelism, the delta rule with loads ahead, the
  picks' first-thread part spread over threads: each is worth 0.1 to 0.3 ms and was not tried.
- The command buffer a layer: it is 0.6 to 1.1 ms a token beside the CPU's part (gpu.rs and
  qwen4.rs).
- No control was run. The gates were run on each build here, the
  first two twice.

### The CPU's experts against it

**The kernel in the cache** (`kbench kernel`, one thread, ns a block of 32 weights, `c2-kernel.txt`):

| kernel | 32 rows of 2,560 | 128 rows of 640 |
|---|---|---|
| mxfp4.rs's gemv, as it was | 1.79 | 1.79 |
| the block's scale by the processor's fp16 conversion | 1.45 | 1.56 |
| the 4-bit codes' levels by a float lookup | 1.54 | 1.53 |
| both (main 0402b8e) | **1.25** | 1.30 |
| both, 2 or 4 runs of rows at once | 1.25 | 1.28 |
| both, prefetched 512 to 4,096 bytes ahead | 1.26 to 1.28 | 1.30 to 1.36 |

Two threads on the two logical processors of one core take 3.56 ns a block each, on two cores
1.68: a core's second thread adds nothing to this kernel.

**From RAM the kernel is not what bounds an expert** (1,440 experts in a random order, 5 a
call, us an expert at best): 44.5 as it was and 44.1 with both changes on 8 threads, 44.1 and
44.0 on 16; on 6 threads 49.1 and 44.6. The rewrite reaches the bus's rate with two cores fewer
and leaves the rate where it was.

**A call's fixed cost was the pool's wake-ups** (`kbench pool`, `kbench experts MODEL`: the
engine's own `cpu::experts_many` on the real store, the caller spinning 250 us between two
calls as the GPU's part of a layer does; `c8-*`, `c9-experts.txt`, `c11-experts.txt`):

| the pool's workers | a call, us | an expert | waking them costs the caller | the last one is back after |
|---|---|---|---|---|
| sleep at once (as it was) | 12 to 28 | 42.8 to 47.4 | 17 to 21 | 21 to 30 |
| look for the next call for 400 to 2,000 us | 0 to 19 | 43.0 to 46.1 | 0.1 to 0.2 | 0.8 |

On the real engine every worker looking made the token slower: 37.4 to 37.5 tok/s for 38.1 to
38.2. The caller's own work between two calls slowed (encoding 4.3 to 4.4 ms a token for 3.7,
waiting for reads 1.4 to 1.5 for 1.1). Three workers looking for 1 ms and the rest asleep
keep the call's gain without that (main 0402b8e). Also tried there, each slower or no faster:
workers pinned to cores (31.0 tok/s), 8 threads (a call 19 us, an expert 45.7), 4 or 6 looking.

**On the real engine** (the code reply, 200 tokens never waiting, `--ram-gb 24 --vram-gb 6.5`:
the hot set pinned at 6.5 GB so that runs compare; the builds in turn in one job; `d2-ab4.txt`,
`d6-look.txt`):

| | main 655c3a7 | the kernel | the kernel and the pool |
|---|---|---|---|
| the experts that are there, ms a token | 8.81 | 8.51 to 8.55 | 8.21 to 8.25 |
| the fit: us a call and us an expert | 34 and 45.6 | 32 and 44.3 to 44.5 | 23 to 24 and 44.6 to 45.0 |

The prompt of 1,354 tokens went from 153.3 and 153.5 tok/s to 155.6 and 159.6; gpt-oss-20b
with every expert on the CPU from 39.84 to 40.10 tok/s. Bits: `kbench bits` (the old kernel
kept verbatim, both packings, special scales) and every gate.

**The CPU's experts are at their floor, and this is the proof:** the bus gives 44.0 us an
expert, the engine takes 44.6 to 45.0 with the hot set pinned, and no kernel, thread count or
read pattern moved the bus's rate. What a call still costs beside its experts is 23 to 24 us:
the three lookers' hand-over and the last tasks' tails.

**What contradicts the numbers this study began from:**
- "71 us a call and 48.6 us an expert": I measured 34 to 37 us a call and 45.6 to 47.5 us an
  expert on main 655c3a7 (`c4-inst-run.txt`, `d2-ab4.txt`). The call was mostly the eleven
  wake-ups, which cost the caller 17 to 21 us by themselves.
- An expert's cost moves with the run by 1 to 3 us above the bus's 44.0: 44.3 to 45.0 on the
  code reply with 6.5 GB of experts in VRAM, 45.9 to 47.5 with other budgets and in the
  instrumented run (`c4-inst-run.txt`, `c7-*`). In one A/B with the reads of admitted and
  returning experts switched off, an expert cost about 3 us less (`c10-ab-noreads.txt`): what
  the drive delivers is written into RAM over the same bus. It was not taken apart further.
- In a real session the kernel was never the CPU side's largest part. Under the default
  rule a written token waits 4.9 to 5.1 ms for reads and spends 1.1 to 1.2 ms on the experts
  read meanwhile, their sum and the event, beside 11.6 to 11.8 ms on the experts that are
  there (`e2-sessions.txt`). The next section is about that wait.

**Tried on the CPU's side and not kept or not built, with its number:**

| tried | what it gave |
|---|---|
| software prefetch 512 to 4,096 bytes ahead, in the plain read and in the kernel | nothing from 2 threads on; one thread loses 11 to 18% |
| a thread a core (pinned), in the benchmarks and in the engine | the bus's rate unchanged; the engine 31.0 tok/s for 38.6 |
| 2 or 4 runs of rows at once in the kernel | 1.25 ns a block for 1.25 in the cache, 43.9 to 44.4 us an expert from RAM |
| every worker looking for the next call | a call 9 to 25 us, the token slower (above) |
| waking the workers 30 to 100 us before a call (`kbench pool`) | a call 11 to 20 us, no better than looking; and it needs to know when the picks come |
| 8 or 16 threads for 12 | 8: a call 19 us, an expert 45.7; 16: the wake-ups cost the caller 26 us |
| experts the next layer is guessed to pick, staged in the processor's cache during the GPU's part | not built: guesses from the tokens before cover 21 to 51% of the CPU's picks (`c6-picks.txt`, `picks.py`), and the cache holds 96 MB, 34 experts |

#### The processor's cache as a tier, measured again (2026-11-26)

The Dead list's verdict ("the arithmetic on bytes that are in the cache takes about 50 us too", at
most 0.9 ms a token) was measured in the engine before this pass's kernel; how is recorded nowhere
else. Measured again with `kbench cached MODEL 8 200 [mixed]`: the engine's own `cpu::experts_many`
and pool on 8 GB of the model's experts, the caller spinning 200 us before each call as it does
while the GPU computes a layer up to its picks. Then `python -I lab/qcache.py C` on one thread, no
rig. The outputs are in `results/cache/qwen-cache/` (not shipped) (`run.sh a1` and `a2`,
`b3-guesses.txt`).

| an expert, us: the fit over calls of 1 to 6, three runs | |
|---|---|
| from RAM | 42.9 to 46.2 (the engine's own clock: 44.6 to 45.0) |
| the same group again, 200 us later | 22.6 to 24.4 |
| a fresh group read first by 1, 2 or 4 other threads | 24.0 to 26.8 |

- **The reason for the old verdict is gone.** In the cache an expert takes 23 to 27 us, where
  it took about 50. The call's fixed part is larger there: 19 to 26 us, against 6 to 15 from RAM
  in the same runs.
- **What a guessed expert saves inside a call** (`mixed`: fresh groups of n, of which the first h
  were read first by two threads that sleep between pulls): 13.5 to 20.9 us at n = 2 to 5, about
  16.5 at the code reply's 2 to 3 a layer. An expert the guess missed costs the call nothing more.
- **The ceiling, a perfect guess.** The code reply reads about 133 experts a token from RAM
  (7.05 ms at 22 us a call and 45.0 an expert: the third pass's `b1-own.txt`); at 13.5 to 20.9 us
  each, that is 1.8 to 2.8 ms a token. With both switches it reads about 99 (`g2-last.txt`): 1.3 to 2.1.
- **The window.** The GPU computes a layer up to its picks in 208 us (175 with both switches). On
  the CPU's clock the pool waits 245 us (223) from its last event to the next picks, and the caller
  encodes the next layer (83 us) in that time. Two sleeping threads read one expert in 60 to 65 us
  with their wake-up and four in 217 to 222 (as a rate: 2 threads 53 to 56 GB/s, 4 threads 59 to 62).
  **So four experts a layer**, or three in the GPU's 208 us with two threads. Meanwhile the bus
  carries only the drive's writes. Whether pulling slows the caller's encoding was not measured. The
  nearest number is the second pass's: three threads spinning cost it 0.1 ms a token, eleven cost 0.6.
- **The guess**: the share of the CPU's picks named, with 3, 4 or 5 experts read ahead a layer.
  Only experts outside VRAM are named.

| guess | 3 | 4 | 5 |
|---|---|---|---|
| the next layer's router on this layer's h', its best outside VRAM; VRAM serving 71.5 or 78.2% of the picks (the code reply's shares) | 40.0 to 44.1% | 48.0 to 51.4% | 54.4 to 56.2% |
| the same, VRAM as a load of 3,013 or 3,646 experts sets it | 32.9 to 38.7% | 41.2 to 47.1% | 48.4 to 54.1% |
| the same on h' plus the mean step between the layers, or with the token before's picks raised | no better | 44.6 to 49.8% | |
| the token before's CPU picks in the layer (the session) | 11.6% | 14.7% | 17.2% |
| the layer's experts last computed by the CPU (the session) | 12.1% | 15.6% | 18.9% |
| a table of the layer before's picks, counted as the session passes | 22.0% | 27.2% | 31.6% |

  The router's rows cover 95 tokens of prompt: the lab's two check files, the only records that
  hold h'. The session's rows cover the engine's own split of the picks (`c6-picks.txt`): 976
  written tokens, at 5 CPU picks a layer.
- **The best guess gives about 1.06 ms a token on the code reply** (133 experts × 48.5% × 16.5 us;
  0.87 to 1.35 across the spread of a hit's saving) **and 0.83 with both switches** (99 × 50.5%),
  before its costs. The costs: the next layer's router on the GPU every layer (2.6 MB, in the GPU's
  idle time), a second hand-off every layer, and two to four threads reading beside the caller and
  the drive. **By the bar set beforehand (a best guess under 1 ms: stop), dead by a thin margin.** It
  comes back with a guess that names 70% of the CPU's picks with four read a layer: 1.5 ms. The
  router one layer early finds 63% of all ten here. Trained predictors in the prior art reach 90 to
  97% on other models (ProMoE, Fate), and one would need training data from the lab's reference.
- **Prior art** (`docs/prior-art.md`, expert prefetching): no prefetch of RAM-resident experts
  into the processor's cache was found. Every prefetch seen moves experts toward the GPU.

### The GPU's side, a pass of its own

**What I checked of the first pass, myself:**
- **Its profile holds.** `kbench step 10065 1 10` on main as the first pass left it gives its
  table back kernel by kernel (`g3-step.txt`): linear in 3.25 ms, attend 0.90, select 0.57,
  hc_attn_down 0.82, the delta rule 0.55, the two write-backs 0.37 each; the step as qwen4.rs
  submits it 11.92 to 11.97 ms up to the picks, where it wrote 11.93.
- **Its floor holds.** Twelve distinct matrices of the linear layers' input one after another
  (`kbench narrow`): 44.8 MB in 84.0 us, 534 GB/s; the first pass had 547. 540 GB/s is what a
  product of ours gets from this memory, to 2%.
- **"Nearly mined out" does not hold.** Four rewrites that keep the bits took the layers up to
  their picks from 11.9 to 10.4 ms at 10,065 positions, an eighth, and the first two are inside
  qwen4_kernels.rs alone. And every one of those milliseconds is off a written token: a
  layer's picks must be out before the CPU can start its experts, so a layer's time is the
  GPU's up to the picks plus the longer of the CPU's experts and the GPU's own.

**How a kernel of few workgroups spends its time on this card** (what the trials below add up
to; a third look should start here):
- **A thread that waits for each load pays 30 to 100 ns a load, from a buffer or from
  workgroup memory alike.** The attention's score loop takes 94 ns a key (512 keys a thread in
  48 us). The choice's sums done by each thread's own loop over workgroup memory, 1,276 loads,
  cost 40 us a layer more than the barriers they replaced: 31 ns a load.
- **Asking for several loads before the first is used helps where a wave's 64 threads read
  few lines of memory** (a product's row: 20 to 9 us a matrix; the write-backs: halved), **and
  does nothing where each thread reads a line of its own** (the attention's keys in its one
  kernel: 8 ahead, nothing; its query in workgroup memory: nothing).
- **The card has 80 compute units, 5,120 lanes; the choice's one workgroup a position kept
  256 of them busy,** and what a kernel does one thing after another, more workgroups do side
  by side: its scores a thread a block, 2,516 threads at 10,065 positions, 0.94 ms to 0.46.
- A barrier costs some 30 ns (the choice with 70 fewer of them: 2.3 us a layer less), a
  dispatch after one it depends on 1.1 us (the first pass's figure), the hand-off's round
  trip 10 us (below).

**The rewrites, each one commit with the bits shown and the gates run:**

| rewrite | kbench, the step as qwen4.rs submits it, ms up to the picks at 10,065 | the bits |
|---|---|---|
| a step's Q8_0 and IQ4_NL products ask for four steps of a thread's walk ahead (main 54fe209, from 1b4fc6f) | 11.80 to 11.27 | `kbench rewrites products`, the step's logits, the gates |
| the two write-backs ask for five of a thread's ten elements at a time (same merge, from 0499562) | 11.27 to 10.90 | the step's logits against the kernels as they were, the gates |
| the indexer's scores in a kernel of their own, a thread a block, in a buffer | 10.99 to 10.65; at 17,000: 11.26 to 10.63 | `kbench rewrites select`, the step's logits, the gates |
| the attention's scores in a kernel of their own for a step and a short run, a thread a score | 10.59 and 10.60 to 10.38 and 10.35 | `kbench rewrites attention`, the step's logits, the gates |

On the real engine, the hot set pinned at 6.5 GB: the first two took the layers up to their
picks from 11.09 to 10.07 ms (the code reply); the third from 11.83 to 11.03 after a prompt of
16,458 tokens (`h7-long.txt`) and nothing before a context holds 2,051 positions (10.21 and
10.18 to 10.24 and 10.25: one more dispatch a layer); the fourth from 10.47 to 10.33 after a
prompt of 2,743 (`h13-c2-real.txt`). The third and the fourth work only past the indexer's
budget: before it the scores' blocks are too few to matter and the attention's keys lie one
after another.

**Tried on the GPU's side and not kept, with its number** (kbench at 10,065; "alone" is the
kernel timestamped by itself, ms a token):

| tried | what it gave |
|---|---|
| the delta rule's two walks down a column of the state asked for 8 rows at a time | 11.95 for 11.97: nothing (it is bound by its 226 MB a token), and the bits moved |
| the bf16 products (router, indexer) asking ahead | 10.90 for 10.90 |
| a layer's two passes as one | 10.83 for 10.90, inside the runs' spread |
| 2 or 8 steps ahead in the products, for 4 | the 324-row products 10.5 to 11.8 us a matrix for 9.4 |
| the attention's keys asked for 8 ahead in its one kernel; its query in workgroup memory | nothing (1.22 alone either way) |
| the attention's scores a key a workgroup, its dims shared by the twelve heads that read it | 0.43 alone for 0.46, and the attention's output moves by up to 2.6e-8: not the same sums |
| the attention's scores from operands staged in workgroup memory | 0.61 alone, slower, and the output moves by up to 9.5e-9 |
| the attention's keys and values read once by many threads just before it | the attention 1.22 to 0.88 alone, but the reading costs 0.48 |
| the attention run twice (what the card's cache is worth to it) | the second run 0.90 for 1.20: the cache is a quarter of it |
| the choice's sums over the workgroup by each thread's own loop | the choice 0.83 alone for 0.35 |
| the choice's sums by doubling with one barrier a step where it has two | 0.32 alone for 0.35, nothing in the step |
| the hand-off watched in RAM instead of by its event | the event is seen 0.3 us after the word it follows: nothing to gain |

### What a token spends in no layer

`KEYHOLE_TIMES` now says it (main 6c7cf44). The code reply, 100 tokens never waiting, the hot
set pinned at 6.5 GB (`h20-around.txt`; and `h22-rows.txt` with the rows read while the first
layer runs, below), ms a token on the CPU's clock, one run each:

| | main 6c7cf44 | the rows under the first layer |
|---|---|---|
| the caller, between two tokens (choosing the token, printing) | 0.03 | 0.03 |
| the token's rows from the SSD | 1.64 | 0.36 |
| the read-ahead | 0.14 | 0.14 |
| from there to the first layer's submission | 0.14 | 0.12 |
| the layers | 21.71 | 21.78 |
| the moves | 0.93 | 0.99 |
| until the logits are in RAM, and copying them out | 0.38 and 0.08 | 0.33 and 0.07 |
| a token | 25.05 | 23.83 |
| tok/s | 39.3 | 41.3 |

**3.3 ms of a token were in no layer** (2.1 now), and none of it is a kernel:

- **The rows, 1.64 ms: 0.36 now, and 41.3 tok/s for 39.3** (a commit of its own). A token's
  sixteen n-gram rows (90 bytes each, of a table of 320 million rows, 28.8 GB) were read from
  the SSD and waited for before anything went to the GPU. The n-gram layer is the model's
  second, so the sixteen reads now start when the token comes in (on reader threads of their
  own: the experts' pool, which carried them, is what the first layer needs), the first
  layer is submitted at once, and the rows are taken where the first layer's CPU part ends,
  before the event behind which the GPU copies them for the second layer: the same bytes in
  the same place, so the same bits (`--still` f6619eb5c28cdb77; `back` with the head
  44fb1d4e934ae8fc). The 0.36 ms left is the wait where the second layer needs the rows: the
  sixteen reads take about 1 ms beside the experts' reads on the drive (70 us each on a quiet
  drive, by the comment in `rows`), and the first layer gives them 0.7. **Tried and not
  kept:** asking for the experts that the moves took out of VRAM only where the rows are
  taken, so that the two do not share the drive. The rows were then waited for 0.70 ms and
  the layers' own reads 1.51 ms for 1.09: 39.9 tok/s. Keeping recent rows in RAM would skip
  the drive only for a token whose pair's and triple's rows are both held: 12 to 29% of the
  tokens written in the kept runs (`ngram_hits.py`); not wanted for now.
- **The caller, 0.03 ms**, since the choice of the most likely token is one reduction for every
  caller (main 6c7cf44): `kbench argmax` has 246 us for the fold as it was and 24 now, and a
  draw at temperature 1 takes 43 us in all. A server made the fold twice a token.
- **The moves, 0.93 ms on the CPU's clock, are off a token's path already, but for 0.1 ms.**
  They are made while the GPU computes the output, and that takes 1.24 ms on the GPU's clock.
  On the CPU's clock the logits are in RAM 0.93 + 0.38 = 1.31 ms after the last layer's part
  (0.99 + 0.33 = 1.32 on the second run): without the moves they would be there some 0.08 ms
  sooner, no more. The copies that the moves leave the GPU (an expert is 2.9 MB, so 0.1 ms
  each at the rate below, 8 a token at most) run behind the output, under the CPU's first
  steps of the next token: the GPU's clock leaves 0.63 ms a token between one token's output
  and the next token's first layer, and the CPU's steps there take about 0.5 (2.27 and 2.10
  before the rows' change: the same 0.15 between the two clocks, so the copies do not show).
  **So getting the moves off the path takes nothing today.** Two changes would put them on
  it, each with its cure: an output faster than the packing (then the packing goes to the
  pool's threads, idle at that moment); and less than 0.8 ms on the CPU between two tokens
  (then the copy of a mover of layer l goes into the commands of the layers before l of the
  next token, where the GPU idles for the CPU's experts anyway: a mover must be in VRAM
  before its layer's picks of the next token, or exact mode's hash with moves changes). What
  the moves do cost is the drive's: the experts that leave VRAM are read back into RAM, up
  to 23 MB a token beside the token's own reads (the rows' trial above).
- **RAM that the GPU can read by itself: the one form of the GPU and the CPU working at once
  that is not built.** (Built: a layer's VRAM experts while the CPU computes RAM's; a layer's
  commands submitted before the CPU's part of the layer before; the moves and the n-gram rows
  under the GPU's work.) `kbench pcie` (`h18-pcie.txt`): the GPU copies RAM into VRAM at 28.8
  GB/s by itself, 27.5 in pieces of one matrix, and loses nothing of it beside 8 or 12
  threads reading RAM; those read 53.4 to 54.5 GB/s meanwhile, where they read 62.0 to 62.2
  alone. **RAM gives the two together 82 GB/s where the CPU alone gets 62**: the GPU's copies
  do not pass the core die's link. So the GPU, which idles 8 to 9 ms a token for the CPU's
  sums, could fetch some of a layer's experts from RAM and compute them itself.
  - **What it would take in store.rs:** RAM's experts in memory the GPU copies from
    (`Gpu::host`, as the moved experts' places and a checkpoint are) in place of the store's
    one locked allocation: 24 GB, which no run has asked of the driver. And laid out as VRAM
    holds them (`kernels::split`, which a move does an expert at a time today), so that the
    CPU's kernel reads that layout too, or a kernel on the GPU turns the file's.
  - **In a layer's pass:** which experts to fetch is known only with the layer's picks; a
    copy's place in RAM is fixed when its command is recorded, and a layer's commands are
    recorded and submitted before its picks exist. So a second submission a layer, after the
    picks: the copies, the experts' kernel on the places they land in, a table of which
    picks are the GPU's; and a rule that both sides follow without a word for which of the
    layer's experts in RAM those are. The GPU already adds the CPU's sums to its own.
  - **What it could give at most:** of the 8.6 ms a token that the CPU's experts take on the
    code reply, 7.3 are RAM's rate (163 experts at 45 us; the rest is 27 us a call). At 82
    GB/s for 62 that is 1.8 ms of a 24 ms token, with a perfect split and nothing paid for
    it; in a session, where the CPU has 10.8 ms of experts, 2.6 of 33. In whole experts it
    is less: a layer has 3 to 5 of them in RAM, the GPU needs 99 us to fetch one and 6 to
    compute it, and the CPU 53 us for each of its own beside that. One of a layer's experts
    given to the GPU saves 26 us a layer on the code reply: 1.2 ms a token, before what the
    second submission costs.
  - **What speaks against it:** the prize is 4 to 7% for a second submission in every layer,
    a second layout and 24 GB of RAM in the driver's hands. An expert in VRAM costs 5.6 us
    where a fetched one costs 105, and the same effort buys more experts in VRAM (the ring's
    288 at 131,072, the switch's 1,175). Exact mode's hashes would follow the split's rule as
    they follow the hot set, because the GPU's kernel and the CPU's differ in their last
    bits. And only copies in a row were measured here, none asked for in the middle of a
    layer. Not built, and not what I would build next.
- **The hand-off, 29 us a layer.** On that run the CPU spends 11.42 ms a token encoding and
  waiting for the picks where the GPU works 10.01 ms up to them: the 1.41 ms between are the
  hand-off both ways. The mechanism's own round trip is 9.5 to 9.8 us seen from the CPU
  (`kbench gaps`), a layer's commands are submitted before the CPU's part of the layer before
  begins, so nothing waits for encoding, and watching the word in RAM instead of the event
  gains 0.3 us. Nothing found to take.

### A session's speed against the short reply's 39 tok/s

The short reply (code after a prompt of 1,354 tokens, one reply from a fresh load) writes 39.2
tok/s with 68.2% of its picks in VRAM. The real sessions with Claude Code write 32 to 33
(`results/cache/client/session-4.log`, context 32,768; `session-5.log`, context
65,536 and effort high; counts and seconds only: the server's line of each request and the
line of where its reply's tokens found their experts, no rig job):

| | session 4 | session 5 |
|---|---|---|
| requests, tokens written, tok/s | 32, 53,091, 32.9 | 36, 61,031, 32.1 |
| prompt tokens read, seconds | 5,410 in 100 s | 15,890 in 205 s |
| replies with under 50% of their picks in VRAM | 9 replies, 2,340 tokens, 27.4 tok/s | 20, 6,535, 27.9 |
| with 50 to 60% | 14, 29,897, 31.9 | 14, 33,928, 33.1 |
| with 60% or more | 9, 20,854, 35.2 | 2, 20,568, 31.9 |
| replies of fewer than 600 tokens: tok/s, VRAM's share at the median | 27.7, 46.7% | 29.0, 49.0% |
| of 2,000 tokens or more | 33.2, 60.3% | 32.9, 57.5% |
| after a read of fewer than 64 tokens | 25 replies, 33.5 tok/s, 57.8% | 7, 33.8, 54.1% |
| after a read of 256 tokens or more (the context kept) | 1 reply of 185 tokens, 26.5, 37.2% | 15, 28.9, 49.3% |
| the first reply after starting from zero | 30.4 (8,192 tokens, 59.8%), 29.6 (249, 47.3%), 31.0 (3,857, 54.9%) | 26.0 (72 tokens, 35.8%), 28.6 (4,184, 61.8%) |
| reads of fewer than 64 tokens | 25, 1.57 s each at the median, 41 s in all | 7, 2.49 s each |

- **A reply's rate follows VRAM's share of its picks**: 27 to 28 tok/s under 50%, 32 to 33 at
  50 to 60%, 35 at 60% and more in session 4. By session 4's three rows a point of the share
  is some 0.5 ms a token (36.5, 31.3 and 28.4 ms at 46.6, 57.0 and 62.7%), and the short
  reply's 68.2% and 25.5 ms lie on that line. **Over all its written tokens session 4 has
  58.9% of the picks in VRAM and session 5 has 56.3%, where the short reply has 68%: that is
  their 32 to 33 tok/s for 39.**
- **A reply starts low and recovers**: the short replies are the slow ones (under 600 tokens:
  27.7 and 29.0 tok/s at 47 and 49%), the long ones reach 33 at 58 to 60%. So what a reply
  finds in VRAM when it starts is worth less than what its own steps then move in, 8 a token.
- **The reply after a long read** (session 5, where a tool's results of 300 to 2,266 tokens
  come back often): 28.9 tok/s at 49.3% for 33.8 at 54.1% after a tail. These are also the
  short replies (13 of the 15 under 800 tokens), so the two causes are not apart in the logs.
- **The first reply after a start from zero**: the two long ones are slower than their share
  says, 30.4 tok/s at 59.8% (session 4's first, 8,192 tokens) and 28.6 at 61.8% (session 5's
  after its restart, 4,184 tokens), where session 4's later replies at 59 to 61% write 34.7
  to 36.9. The three other starts from zero (72 to 3,857 tokens) are on the line or above
  it. That is 3 to 6 ms a token which the logs do not take apart: they have no clocks. It is
  not standing in (3.9 and 3.0% of the two replies' picks are stood in for, 4.4 to 6.6% of
  the later ones') and not the drive's share of the picks (0.1% as later). One real
  session with `KEYHOLE_TIMES=1` in the server's environment would say where the time
  goes.
- **Reading** is 6% of session 4's time and 10% of session 5's; the tails alone 41 s of
  session 4's 1,716.

What would move a session toward the short reply's rate, by these numbers: more experts in
VRAM (100 are 0.35 ms a token: the ring and the 16-bit keys and values below); a reply's
first hundreds of tokens, for which nothing here is built; and, far behind both, the tail's
own time (the cure tried above: 0.3 to 0.8 s a request).

### What is left above the floor on the GPU's side, and the verdict

**The profile with the four rewrites** (`kbench step 10065 1 10`, one timestamp after every
kernel, `h17-step.txt`). The layers up to their picks take 10.36 to 10.39 ms as qwen4.rs
submits them, 11.78 to 11.80 with the four rewrites off (`h16-rows.txt`); the floor of their
bytes at 540 GB/s is 7.29 ms. **3.1 ms are above the floor, where the first pass left 4.6.**
By kind, timestamped (each kernel pays 1 to 1.6 us for its own timestamp, 0.7 ms in all, so
these sum to 4.2):

| above the floor, ms a token | |
|---|---|
| the four narrow products (hc down and up): 0.15 to 0.26 each | 0.84 |
| the attention: its scores 0.31, attend 0.21 | 0.53 |
| the router's picks (one workgroup a position) | 0.47 |
| lowrank and combine (192 dispatches) | 0.39 |
| linear out | 0.34 |
| the two write-backs | 0.34 |
| the attention's and the indexer's products, preps and pool | 0.29 |
| linear in | 0.26 |
| the indexer's scores and select (at 98,000 positions: 0.31 and 0.78) | 0.20 |
| the delta rule and the convolution | 0.20 |
| the router's product | 0.18 |
| the hand-off's copies, the first kernel, the n-gram's | 0.13 |

At a long context the choice is what grows: at 98,000 positions the indexer's scores take 0.59
ms (their floor 0.28) and the choice 0.78, its 256 threads waiting for each of 96 loads a pass.
Asking ahead as the products do would take perhaps half of that; it pays only if contexts of
100,000 positions come into use.

**The verdict on the GPU's side.**
- **What I checked myself:** the first pass's profile (it holds, kernel by kernel), its floor
  (534 GB/s for its 547: it holds), and its "nearly mined out" (it did not hold: four more
  rewrites that keep the bits took 1.4 ms of 11.8 off the layers up to their picks, and every
  one of those ms is off a written token).
- **What is left above the floor after me:** 3.1 ms of 10.4 at 10,065 positions. No kernel kind
  holds more than 0.5 of it: the picks' serial part 0.47, the four narrow products 0.84
  together, the attention 0.53, the dispatches themselves some 0.7. A third pass of this kind
  would find 0.3 to 0.6 ms: the picks, the narrow IQ4_NL pair, and at 100,000 positions the
  choice.
- **Whether a third look is worth anyone's time: not on the kernels.** Half a millisecond is 2%
  of a token, and this pass's own numbers point elsewhere, each larger: the token's rows (1.64
  ms, above); VRAM as the currency (100 experts are 0.35 ms a token: the raw keys' ring and
  16-bit keys and values, below); the moves and what the GPU can read of RAM by itself (0.93
  ms, and 20 GB/s that the CPU's experts do not have); what VRAM holds when a reply starts
  (a session's 32 to 33 tok/s for the short reply's 39); a prompt's tail (0.7 to 1.5 s a
  request).

### Repeating the second pass's two rows (one short rig job each)

```
# 1. The CPU's experts against the RAM's rate (some 100 s): the RAM, then the code reply with the hot set pinned.
bash $MAIN/rig.sh NAME 170 bash -c "engine/target/release/kbench.exe ram 4 | head -12; KEYHOLE_TIMES=1 engine/target/release/keyhole-engine.exe run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 200 --ctx 32768 --ram-gb 24 --no-wait 0 --vram-gb 6.5 | grep 'clock, ms a token'"
#    expect: 62 to 63 GB/s from 2 threads on; on the CPU's clock "the experts that are there" 8.2 to 8.4 ms a
#    token, "23 to 24 us a call and 44.6 to 45.0 us an expert" (an expert's floor at 62.8 GB/s: 44.0 us)

# 2. The second pass's four GPU rewrites off and on, on the step as qwen4.rs submits it (some 40 s):
bash $MAIN/rig.sh NAME 120 bash -c 'for s in "KBENCH_AHEAD=1 KBENCH_WRITE=old KBENCH_SELECT=one KBENCH_ATTEND=one" "X=0"; do env $s engine/target/release/kbench.exe engine 10065 1 10; done'
#    expect, up to the picks: 11.8 / 10.4 ms, and d29286fdfb97a292 for the first step's logits both times

# Every rewrite's bits against the kernel it replaced (some 30 s):
bash $MAIN/rig.sh NAME 120 engine/target/release/kbench.exe rewrites
#    expect as its last line: the same bits
```

### The third pass: VRAM for experts, and the code reply at 50 tok/s behind two switches

A study of 2026-11-26. The aim: 50 tok/s on the short code reply, never waiting. The records named three things to take:
the two projections of `results/quality.md` in 4 bits, `KEYHOLE_KV16`, and the output
matrix in two steps. Outputs are in `results/cache/qwen-lean/` (not shipped) (a* the
switch, b* the allocator, c* the output matrix, d* what VRAM holds, e* the session, f* the
tasks, g* the batch's size and the last run; `run.sh` holds every engine run's command,
`vram.py` the list of buffers). Every number is one run.

**In short:**
- **The same bits, 44.0 tok/s for 41.9.** wgpu's allocator gave every buffer under 32 MiB a
  block of the next power of two. This model's buffers of 1 to 32 MiB now get memory of
  exactly their size while it loads: 3,013 experts in VRAM for 2,891, for every mode, exact
  included. It is the default (main 1e8a03a and 39f168b).
- **`KEYHOLE_IQ4`, off by default** (main 61f1267): `attn_qkv_gate` and `attn_q` from the lossy
  study's IQ4_NL copies. 944 MB less: the layers up to their picks take 8.51 ms for 9.97, and
  VRAM holds 3,355 experts. Against exact it costs a KL of 2.7e-2 on the code reply and 9.0e-3
  on the prose reply: on code, more than never waiting itself costs.
- **With `KEYHOLE_IQ4` and `KEYHOLE_KV16` the code reply is written at 50.0 and 51.0 tok/s**
  (two runs of the same text; 3,646 experts in VRAM, 78.2% of the picks from VRAM). Without a
  switch it is 44.0: 50 is not reached with the same bits.
- **The lossy study's 1.9 ms shows as 1.45**: its IQ4_NL product was assumed to read as many
  bytes a second as the Q8_0 one, and it reads fewer.
- **The output matrix in two steps was measured and not built.** For what the sampler can
  draw to be exact, no count of candidates is safe by argument, a rule that is safe given a
  bound on the error takes 80 to 430 rows a token, and the bound itself can only be measured.
  It would be worth about 0.75 ms and would move every gate.
- **A smaller batch does not pay.** A batch's rows are 620 MB; batches of 512 or 256 give VRAM
  116 or 173 more experts and read the code prompt at 78 or 64 tok/s for 112.
- **With both switches**, once each: the scripted session wrote 1,054 tokens at 36.1 tok/s
  with one reply at its limit without a call (0, 0, 1, 1, 1 without the switches), and the
  five developer tasks were solved, 5 of 5.

### The runs

`MAIN`, `C`, `MFLASH`, `WARMQ`, `E` as in `results/README.md`. The speed of a line below is always

```
KEYHOLE_TIMES=1 [KEYHOLE_IQ4=$C/qwen-lossy/iq4] [KEYHOLE_KV16=1] $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 200 --ctx 32768 --batch 1024 --ram-gb 24 --no-wait 0
```

the launcher's flags, the code prompt of 1,354 tokens, then 200 written tokens (the second
pass's tables wrote 60 or 200). The driver's budget read 15.86 GB this evening where the
second pass had 15.46, so the build as it was holds 2,891 experts here where that pass had
2,748. **Never waiting, a run with another hot set writes another text**, and the text moves
a run's tok/s by 1 to 1.5: read the experts in VRAM, the share of the picks and the GPU's
clock before the tok/s. Two runs with the same hot set write the same text.

| | as it was | exact-size memory | and `KEYHOLE_IQ4` | and `KEYHOLE_KV16` |
|---|---|---|---|---|
| experts in VRAM | 2,891 | 3,013 | 3,355 | 3,646 |
| written, tok/s | 41.9 | 44.0 | 46.2 | 50.95, 49.97 |
| written picks from VRAM | 69.2% | 71.5% | 74.3% | 78.2% |
| picks stood in for | 5.4% | 5.2% | 4.6% | 3.7% |
| the prompt, tok/s | 111.0 | 111.8 | 117.1 | 117.4, 114.7 |
| GPU's clock, ms a token: the layers up to their picks | 9.94 | 9.97 | 8.51 | 8.42 |
| their shared and VRAM experts | 2.94 | 3.01 | 3.09 | 3.20 |
| idle until the CPU's sums | 8.77 | 7.54 | 7.81 | 5.81, 6.16 |
| the output | 1.24 | 1.24 | 1.24 | 1.24 |
| a token on the GPU's clock | 22.89 | 21.75 | 20.65 | 18.67, 19.02 |

(`a1-gate-base.txt`, `b1-own.txt`, `b2-speed-switches.txt`, `g2-last.txt`. In the third
column's run the CPU's experts read 39 us a call for the usual 22: something else ran on the
PC. Its two runs before the memory change wrote 45.95 and 47.99 tok/s at 3,026 and 3,224
experts; with both switches then, 48.25 and 47.57 at 3,318 and 3,516: `a2-speed.txt`,
`a3-speed-own.txt`.)

**What a token is with both switches** (the last column): 8.4 ms of the layers up to their
picks, 3.2 of the shared and VRAM experts, 5.8 to 6.2 idle until the CPU's sums (RAM's experts:
21.7% of the picks, 104 a token), 1.24 of the output, and about 1 ms outside the GPU's clock.

### The output matrix in two steps: measured, not built

The study's third recommendation: the scores from a 4-bit copy, then the stored rows of the
best candidates. The server draws from the 20 most likely tokens (top_k 20, then top_p 0.95
among them: `sampling.rs`), so a draw is exact when the 20 best scores are the stored
matrix's, of its 20 best tokens. `lab/qwen4_outrows.py` computes every token's score from the
IQ4_NL copy on the last residuals of the exact passes the study kept (1,051 positions: the
prose reply 251, code read as text 400, Wikipedia 400) and holds them against the kept
logits (one rig job; `c1-outrows.txt`).

| over 1,051 positions | median | 99% | most |
|---|---|---|---|
| the largest error of a 4-bit score at a position, logits | 0.98 | 2.12 | 2.58 |
| the same, of the size of the output's input h | 0.0058 | 0.0099 | 0.0133 |
| root mean square error of a position's scores | 0.18 | 0.25 | 0.28 |
| the exact first token's lead over the second, logits | 4.2 | 15.5 | 19.5 |
| its lead over the 20th | 10.9 | 20.7 | 27.4 |
| the 4-bit rank of the exact most likely token | 1 | 3 | 7 |
| candidates by 4-bit rank that make the 20 best exact | 22 | 32 | 66 |

- **No count of candidates is safe by argument.** The 20 best lie half a logit apart on
  average and the tokens behind them closer, and a 4-bit score is off by 1 to 2.6 logits
  somewhere at every position. By observation 66 candidates were enough everywhere.
- **A rule that is exact given a bound E on the error**: compute again every token whose
  4-bit score is within E of the 20th best exact score found so far. No token left out can
  then be among the exact 20, and none left out scores above the 20th. Rows it takes a token:

  | E | the 20 best: mean, 99%, most | the most likely token alone: mean, most |
  |---|---|---|
  | the largest error seen, 0.0133 of the size of h | 80, 281, 818 | 3, 161 |
  | 1.5 times it | 183, 893, 2,980 | 7, 676 |
  | twice it | 430, 2,523, 8,040 | 16, 2,116 |
  | three times it | 2,365, 14,240, 32,320 | 100, 11,120 |

- **The bound can only be the measured one with a factor.** The bound that holds by proof is
  the size of a row's error times the size of h. For a typical row that is the root mean
  square error times the square root of 2,560, some 9 logits: three to four times the largest
  error seen, thousands of rows a token by the table. (Arithmetic on the measured error; the
  rows' own sizes were not measured.)
- **What it would buy**, by arithmetic on this pass's rates: the output 1.24 to about 0.77 ms,
  and 318 MB of VRAM, 115 experts, 0.4 ms; less the CPU's rows. About 0.75 ms: 44.0 to some
  45.5 tok/s. **What it would cost**: 675 MB of RAM for the stored rows, a CPU step on every
  token's path in the step, the short run and the batch's last position, and as a default
  every gate: `verify`, `back`, `mtp` and `against` hash or compare the whole logits.
- Not built: 3% for the most code of the pieces, exact only by a measured
  bound.

### Not done, not checked (the fourth pass)

- **Every number is one run.** The two runs of this build at 65,536 held the same hot set
  and agree (21.65 and 21.68 ms on the GPU's clock); the first one's tok/s line was lost to
  a filter of mine and the run was repeated.
- **Giving the room back when the context goes back**, and filling the freed slots again:
  not built. A new conversation in the same process keeps the hot set of the longest context
  before it (never fewer experts than main holds). By the session arithmetic above it would
  add some 60 experts on average to the two sessions that held a second conversation.
- **A real context filled to its end** was not run: the full context is the gate's with a
  position counted 1,000 times (`still-full`), and the largest real context here is 2,751
  positions (`cross`).
- **The head** (`--head`) was not run with the shared buffers; its own cache is not shared.
- **A session**, `engine against`, the budget-of-8 gate, the gate as a batch, a picture in the
  prompt: not run. The picture's path files its positions through the same two functions.
- **The restart's time before this work** on the same two requests was not measured, so what
  the 216 leavers and their movers add to its 3.69 s is not known apart.
- **`status.ps1` shows the load's count** of experts in VRAM, which now falls as the context
  fills; the server's load lines say how many leave, and a step's line says each time.
- **`launch.ps1`'s comment** on what a context of 131,072 costs (893 experts) is main's
  figure of before; I left the launchers alone.
- No control was run.

### The fifth pass: the drive under a written token, and the moves' leavers taken back from VRAM

A study of 2026-11-28. The question: the next gain for the default mode (never waiting, the
4-bit file) that keeps every bit, on written tokens at contexts of 32,768 and 131,072 or on
short reads (100 to 500 tokens after a kept prefix); and first, where a token's time goes today
by the engine's own clocks. Outputs are in `results/cache/tokens/` (not shipped) (p* the profile,
a* the code reply without and with, the arms in turn in one job, s* the scripted session, g* the
gates; `code.sh`, `ab.sh` and `gates.sh` hold every engine run's command). Every number is one
run.

**In short:**
- **A written token** (the code reply, 200 tokens after the code prompt, a context of 32,768,
  the launchers' flags): 24.1 ms on the CPU's clock. The GPU's layers up to their picks take
  10.0 ms on its own clock, the CPU's experts that RAM holds 6.8 (44.5 us an expert, where
  RAM's floor is 44.0), **waiting for reads 2.6**, the moves 1.0, the token's rows 0.7. In the
  scripted session a token is 32.5 ms, of which waiting for reads 7.2.
- **The drive is what a token that never waits waits for.** It is busy 96% of the writing time,
  with 6 to 8 reads in flight 92% of it, for 31.8 experts read ahead a token (89 MB). **A quarter
  of them are the moves' leavers**: 7.9 a token leave VRAM and were read back from the SSD, while
  their bytes were in VRAM.
- **Built, on by default: each leaver comes back into RAM from VRAM.** The GPU copies it into
  mapped RAM before the incoming expert takes its slot; the CPU puts it into its place in RAM,
  back in the file's layout, while it waits for the next token's picks. It takes the slot that
  its read would have taken, at the same call, so RAM holds the same experts with the same bytes:
  the same text in every pair of runs, and every gate's hash.
- **Written, without and with** (`KEYHOLE_BACK=0` reads the leavers from the file as before):
  the code reply at 32,768 37.5 and 39.8 tok/s for 41.4 and 42.9; at 131,072 36.9 and 37.1 for
  39.9; the scripted session at 32,768 30.9 for 33.6, and at 131,072 its first three replies, the
  same 534 tokens, 26.5 for 28.6. A token waits for reads 1.2 to 2.5 ms where it waited 3.0 to 4.4
  on the code reply, and 4.6 for 7.2 in the session at 32,768.
- **A short read is the drive's.** A piece of 330 positions takes 4.8 s, and the drive is busy
  4.1 s of it, at 8 reads in flight 96% of that time: a perfect overlap of everything else
  would give 14%, and the bytes are those that exact routing reads. Nothing was built for it.

### A written token, part by part (main as it was)

`bash rig.sh tokens 170 bash results/cache/tokens/code.sh p1 200 32768 131072` (`p1.txt`): the
code reply, 200 tokens written after the code prompt of 1,354, `--batch 1024 --ram-gb 24 --no-wait
0`, `KEYHOLE_SPARE_GB=1.2 KEYHOLE_TIMES=1`; 3,284 experts in VRAM at load (3,184 at 131,072). ms a
written token:

| on the CPU's clock | 32,768 | 131,072 |
|---|---|---|
| encoding and submitting | 4.26 | 4.36 |
| idle until the picks (the GPU's layers up to them: 9.96 and 9.95 on its clock) | 7.46 | 7.29 |
| the experts that are there (26 and 25 us a call, 44.5 and 44.7 us an expert) | 6.76 | 7.04 |
| **waiting for reads** | **2.59** | **3.15** |
| the experts read, the sums, the event; asking the store | 0.75 | 0.78 |
| the token's rows (the n-gram rows wait behind the drive's line) | 0.71 | 0.63 |
| the moves (behind the output, 1.24 ms on the GPU's clock) | 0.97 | 0.97 |
| the read-ahead, the first submission, the logits, outside the engine | 0.63 | 0.67 |
| a token | 24.13 | 24.85 |

On the GPU's clock the same token is 23.56 ms: its layers up to their picks 9.96, their shared
and VRAM experts 3.05, idle until the CPU's sums 9.31, the output 1.24. The scripted session's
replies 1 to 7 (`s1-off.server.log`, the session's own line before its last prompt): 32.47 ms a
token, of which the experts that are there 10.13 (VRAM held 36 to 68% of the picks, reply by
reply), **waiting for reads 7.22**, encoding 4.68, idle until the picks 6.51, the rows 1.16.

What each part leaves to gain, by the records and this profile:
- **The GPU's layers up to their picks, 10.0 ms**: four passes over the kernels; the second
  pass's verdict, 0.3 to 0.6 ms left above the memory's floor, is 1 to 2%.
- **The CPU's experts, 6.8 ms**: at RAM's floor, 44.5 us an expert for 44.0 by the bus (the
  second pass). Pinned threads, prefetches and large pages were measured or priced there; the
  processor's cache as a tier is in `docs/negative-results.md`.
- **The layer's GPU and CPU work side by side**: a layer's input is the sum of the layer before,
  so a layer's picks wait for the CPU's part of the one before; what can run beside it already
  does (the VRAM experts beside RAM's, the next layer's commands submitted before the CPU's part).
- **Fewer synchronisations**: the hand-off is 29 us a layer, of which the mechanism's own round
  trip is 10 (the second pass); 1.4 ms a token, and nothing found to take.
- **Waiting for reads, 2.6 ms here and 7.2 in the session**, and the rows' 0.7 behind it: the
  drive's (next).

### The drive under a written token

`python -I ssdprobe/ssdlog.py results/cache/tokens/p1-32768.ssd` (the same run's `KEYHOLE_SSD_LOG`):

| the 200 written tokens | |
|---|---|
| a token by the log; the drive busy | 24.62 ms; 96% of it, at 3.76 GB/s |
| reads in flight, share of the time: none, 1 to 5, 6 to 8 | 4%, 4%, 92% |
| experts a token: asked for now; read ahead | 0.41; 31.8 (89 MB) |
| of those read ahead: the moves' leavers (1,588 moves in 200 tokens) | 7.9 |
| the others: what was wanted and stood in for (23.9 picks a token), read behind | 23.9 |
| waits a token, ms waited | 1.04, 2.59 |
| for an expert asked for now: a token, ms each | 0.41, 2.47 (0.42 until a thread had it, 2.04 in the drive) |
| for experts on their way: a token, ms each | 0.62, 2.50 |
| a read ahead, queued to taken | 18.7 ms on average |

So never waiting, a token waits for the drive's line: what it asks for now finds all 8 threads at
work in 98% of the cases, behind 88 reads, and what it picks that was read ahead is often still in
that line. A quarter of the line is the leavers: a step's moves take up to 8 experts out of VRAM
(`trade`) and read each back into RAM (`left`), into the room the incoming one left there. Their
bytes are in VRAM until the incoming expert's copy lands in their slot.

### Not done, not checked (the fifth pass)

- **Every number is one run**; the code reply's pairs were run in turn in one job, the sessions in
  two jobs back to back.
- **A context filled past 6,000 positions**: the runs at 131,072 hold 1,554 positions (the code
  reply) and 5,900 (the session).
- **The drafting head with the leavers from VRAM** (`trade` with `each`): built for it, not run;
  nor `engine mtp`.
- **Exact mode's speed** with it (exact moves 2 a token; the gate with moves took 86 experts back
  from VRAM's copies, with the right hash).
- **A deeper line of reads for short pieces**: priced above, not built.
- **The session at 131,072 with the hot set pinned**, on a quiet drive (the pair above is not to be
  trusted), and a last pair against main's executable as built: the arms without are this build
  with `KEYHOLE_BACK=0`, whose path for the leavers is main's.
- No control was run.

### The sixth pass: the CPU's idle for its cache, the encoding, and two prices

A study of 2026-11-28, after the fifth pass's leavers. The questions, from that pass's budget of a
written token (encoding 4.26 ms, idle until the picks 7.46, RAM's experts 6.76 at 44.5 us an
expert): whether the CPU's wait for a layer's picks can bring that layer's experts into its cache;
whether the encoding can be cut; and, priced only, how far the GPU's part is from its floor and
what a short read would gain by standing in for what it lacks. Outputs in `results/cache/tokens/`
(q* and b1). Every number is one run. No engine change is kept: the switches of the study are in
commit 5ab5e7e and out again after it.

**In short:**
- **Named ahead: 41% of a layer's CPU experts with 3 a layer.** On the code reply's written
  tokens, the next layer's router on the layer before's h′ (the batch's own guess) names, with its
  first 1 to 8 outside VRAM and in RAM, 18.2, 31.2, 40.8, 48.3, 54.1, 59.0, 63.0 and 66.1% of the
  2.59 experts a layer that the CPU computes; the token before's CPU experts at the layer name
  12.8%.
- **In the cache an expert takes 25 us for 45 from RAM**; inside a call, an expert read first by
  two other threads saves 10 to 27 us, about 16.5 at 2 to 4 a call.
- **So 3 a layer were worth 0.84 ms a token by product (3.7%), and gave 1.1 to 1.7% measured**,
  posted at the wait for the picks; posted where the CPU's part of the layer before ends, -0.8
  and +3.8% in two jobs. The CPU's experts lose 0.5 to 1.4 ms a token, and the main thread's
  encoding gains 0.7 to 1.2 of it back. Not kept.
- **The encoding is not on a token's path**: in every run the picks of 0.0 to 0.1 of 48 layers were
  there when the CPU looked for them, so the encoding ends inside the GPU's part of the layer
  before; cutting it only lengthens the wait. Not built.
- **The GPU's layers up to their picks read 3.94 GB in 9.96 ms, 396 GB/s**: 70% of the 566 GB/s
  the card gives a plain read; 3.0 ms above that floor, which the second pass found spread over
  every kind of kernel (none more than 0.5 ms) and the dispatches (0.7 ms).
- **A short read that stood in for what RAM lacks**: at most about 44% faster (a piece of 330
  waited 2.12 s of its 4.8 for the drive), at a stand-in share of the order of the SSD's 4.8% of
  a prompt's picks, and every later token reads what it then computed. Priced, not built.

### Naming a layer's CPU experts before its picks (a)

`KEYHOLE_GUESS=1 KEYHOLE_TIMES=1` (commit 5ab5e7e): a step also runs each layer's next router on
its h′ after its VRAM experts, into mapped RAM, and the CPU counts, at the next layer's picks, how
many of the experts it computes the guess's first n (outside VRAM and in RAM) or the token
before's CPU experts at that layer would have named. The code reply, 200 tokens after the code
prompt, ctx 32,768 (`q1.txt`; the record's prompt tokens, the second pass, gave 40.0 to 44.1% for 3
and 48.0 to 51.4% for 4):

| first n named | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | the token before's (2.56 a layer) |
|---|---|---|---|---|---|---|---|---|---|
| share of the CPU's 2.59 experts a layer | 18.2% | 31.2% | 40.8% | 48.3% | 54.1% | 59.0% | 63.0% | 66.1% | 12.8% |

### An expert in the cache (b)

`kbench cached $MFLASH 8 200` and `... mixed` (`b1-cached.txt`; the engine's own call on 2,879 of the
model's experts in RAM, the caller spinning 200 us before each call as it does while the GPU computes):

| an expert, us (the fit over calls of 1 to 6) | |
|---|---|
| from RAM | 44.9 (19.5 a call) |
| the same group again | 25.3 |
| read first by 1, 2, 4 other threads | 26.6, 25.9, 25.6 |
| in a call of n, a hit read first by 2 threads saves, n = 2 to 5 | 10.5 to 26.6, about 16.5 |
| the pull itself by 2 threads: 1, 2, 3 experts | 53 to 62, 109 to 116, 158 to 172 us |

The product, before any cost: 40.8% of the some 125 experts a token that the CPU computes, at
16.5 us each, is 0.84 ms of a 22.8 ms token (3.7%); 48.3% with 4 a layer is 1.0 ms, but a pull of
4 takes longer than the 155 us a layer the CPU waits.

### Built and measured: the pull (KEYHOLE_PULL=N)

The pool's three lookers, which spin for 1 ms after a call, read the first N experts of the guess
(their three matrices, a byte of every 64) while they look; the next call ends what they have not
read (`cpu::pull`, commit 5ab5e7e). The same 200 tokens in every arm of every job (`q2` to `q4`,
the arms in turn; ms a token on the CPU's clock):

| posted | arm | written, tok/s | a token | RAM's experts (us an expert) | encoding | waiting for reads |
|---|---|---|---|---|---|---|
| where the CPU's part of the layer before ends | off; 3; off (`q2`) | 38.86; 39.68; 41.14 | | 8.20 (50.9); 6.56 (43.6); 7.64 (48.1) | 5.04; 5.88; 4.70 | 1.23; 1.78; 1.04 |
| the same | 3; off; 2 (`q3`) | 41.94; 40.41; 41.44 | 23.34; 24.26; 23.63 | 6.36 (41.0); 7.60 (45.1); 6.93 (41.4) | 5.81; 4.66; 5.86 | 1.43; 1.38; 1.29 |
| at the wait for the picks | off; 3; 2 (`q4`) | 41.17; 41.87; 41.62 | 23.80; 23.36; 23.54 | 6.83 (45.6); 6.32 (43.8); 6.56 (43.7) | 4.31; 5.02; 4.96 | 1.77; 1.46; 1.38 |

- **What the pull takes off is the CPU's experts, 0.5 to 1.4 ms a token**: the fit's cost an
  expert falls to 41 to 44 us, and a call's to 20 to 29 us.
- **What it costs is the main thread's encoding, 0.7 to 1.2 ms a token**, whether the lookers read
  while it encodes or while it waits: the 8 MB a layer they read take the room of what the
  encoding finds in the cache. The encoding is off a token's path (below), but the time it gains
  comes out of the wait for the picks, which is then too short for the pull to finish.
- Over the three jobs the pull of 3 is 1.9% faster than the runs without by tok/s (41.16 for
  40.40; job by job -0.8, +3.8 and +1.7%), against 3.7% by product; the runs without differ among
  themselves by 6% (38.86 to 41.17). Not kept.

### The encoding (2)

The CPU encodes and submits layer l + 1 between the end of its part of layer l - 1 and its wait
for layer l's picks; the GPU computes layer l meanwhile. In every run of these passes the picks of
0.0 to 0.1 of 48 layers were there when the CPU began to wait for them (the CPU's clock line), so
the encoding always ends inside the GPU's layer: 4.26 ms of it make no token longer, and less of it
would only lengthen the wait. What it is made of, by the first pass and qwen4.rs: some 1,066
dispatches a token, 22 a layer, in three passes, with 4 to 5 copies, the hand-off's events and one
submission a layer; 2.6 to 3.0 ms in kbench, 4.3 to 5.0 in the engine today. Fewer dispatches change the
GPU's work, and recording a layer's commands once is what wgpu does not offer for compute. Not built.

### Priced: the GPU's part against its floor (3a)

By the second pass's list of bytes and this pass's clock: the layers up to their picks read 3.94
GB a token (7.29 ms at the 540 GB/s a product of ours gets), in 9.96 ms, 396 GB/s: 70% of the 566
GB/s that the card gives a plain read, 3.0 ms above that rate. The second pass split what is above
its 540: no kind of kernel holds more than 0.5 ms, the dispatches themselves some 0.7 (650 at 1.1
us), and it judged 0.3 to 0.6 ms to be what another pass over the kernels would find. The shared and
VRAM experts read some 1.22 GB (351 picks of 2.76 MB, and the shared experts' 251 MB) in 3.05 ms
(400 GB/s), the output 675 MB in 1.24 (545). The whole GPU part of a token, 5.8 GB in 14.25 ms,
runs at 72% of the card's read rate.

### Not done, not checked (the eighth pass)

- **Not built, by this measure**: the card kept busy through the CPU's lap, the read-back's 5.3 ms,
  and the experts by expert in blocks (the seventh pass's 22.3 → 17.1 ms a layer, run beside the
  CPU's lap).
- **One run**, on the file some hours after its rewrite: what the drive gives it a day or more on is
  not known (`results/placement.md`, "The file written anew": 145 to 147 tok/s minutes after the
  copy, 137 two hours on, 134 here). A faster drive would leave the layer's own work, about 120 ms,
  as the bound.
- The long read at depth was not run.
- No control was run.

### The ninth pass: Qwen4-35B-A3B's shapes

A study of 2026-12-04, on Qwen4-35B-A3B with its experts in IQ4_NL ([writing-history.md](#the-experts-in-4-bits-and-what-a-pass-needs-98-to-120-toks-2026-12-04),
"The experts in 4 bits"): its GPU is the limit now, and most of a token is the layers up to their
picks and the experts VRAM holds. The question: where those go at this model's shapes (width 2,048,
the mixers' rank 256, 256 experts of 512, 8 a token, 40 layers of which 10 attention), which kernels
run above their floor, and what pays. Three changes are kept, each giving every output its bits; one
more was built and dropped. No control was run.

**In short:**
- **The VRAM experts' gate and up read 195 GB/s**: a thread waited for each word before asking for
  the next. Asking for a thread's whole walk at once (eight steps at this width), each step's add
  written as the one fused multiply-add the driver made of it, takes a pass's experts from 2.46 to
  2.03 ms (one position), 3.85 to 2.86 (two), 4.92 to 3.68 (three), 5.78 to 4.42 (four) on the
  engine. The add had to be written out: asked for eight steps ahead and left to the compiler, 14,322
  of 49,152 words came out otherwise.
- **A run of 2's products ask ahead**, as a step's do: its layers up to their picks 8.05 to 7.63 ms
  after the session-like prompt.
- **Runs of 5 and 6 take the kernel of runs of 2**, three workgroups a row, where the kernel of 8
  positions computed 8 for them: a pass of 5 positions 25.2 to 24.1 ms with seven drafts.
- **The engine, main against this branch** (the same tokens both ways): 600 tokens after the code
  prompt 120.59 to 128.67 tok/s, after the session-like prompt 102.50 to 107.57, with seven drafts
  114.64 to 119.51.
- **What is left** is spread thin: of the layers' 6.97 ms up to the picks in kbench, about 3.8 are
  their bytes' floor, and no kind holds more than 0.4 ms of the rest.

### How it was measured

`kbench` builds the step commands' model in this model's shapes with `KBENCH_MODEL=35b` (random
weights in its layouts: Q8_0 everywhere but the experts, IQ4_NL experts, 7 of a token's 8 picks in
VRAM), and its short runs now take the engine's kernels for runs of 2 and 4 (`kbench` gave them the
kernel of 8 positions before). Its clock reads the layers up to their picks at 6.97 to 7.1 ms a step
where the engine reads 6.3 to 6.5: the same kernels on random numbers, not explained here. Outputs in
the scratch folder of the study (not shipped).

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b $K step 10300 1 10      # every kernel timestamped
KBENCH_MODEL=35b $K kinds 10300          # each kind alone, and what leaving it out of the step takes off
KBENCH_MODEL=35b [SWITCH] $K engine 10300 N 10     # a run of N as qwen4.rs submits it; the switches name what was compared
```

### The profile of a step

`kinds 10300` (position 10,300, one position, ms a token), each kind's cost as what leaving it out of
the step takes off; the floor is the bytes at 540 GB/s:

| kernel (runs a token) | MB | floor | in the step | above |
|---|---|---|---|---|
| linear: q, k, v, z, b, a Q8_0 12352x2048 (30) | 806 | 1.49 | 1.47 | 0 |
| linear: out Q8_0 2048x4096 (30) | 267 | 0.50 | 0.51 | 0.02 |
| the delta rule (30) | 126 | 0.23 | 0.59 | 0.36 |
| the four hc products, 260x8192 and 8192x256 (160) | 359 | 0.67 | 0.86 | 0.19 |
| router bf16 257x2048 (40) | 42 | 0.08 | 0.28 | 0.20 |
| the router's picks (40) | 0 | 0 | 0.35 | 0.35 |
| write-backs and norms, lowrank, combine, convolution (310) | 22 | 0.04 | 0.55 | 0.51 |
| attention: q, k, v and out (20) | 290 | 0.54 | 0.57 | 0.03 |
| attention: scores and attend (20) | 84 | 0.16 | 0.52 | 0.36 |
| the indexer (50) | 39 | 0.07 | 0.37 | 0.30 |
| **up to the picks**, the kinds' sum; as qwen4.rs submits it | | 3.8 | 6.10; 6.97 | |
| the shared expert (120) | 134 | 0.25 | 0.36 | 0.11 |
| **VRAM experts: gate, up IQ4_NL** (40, 7 experts) | 330 | 0.61 | **1.69** | **1.08** |
| VRAM experts: down (40) | 165 | 0.31 | 0.40 | 0.10 |
| output: logits Q8_0 248320x2048 (1) | 540 | 1.00 | 0.97 | 0 |

All 910 kernels in one pass with no hand-off take 10.5 ms, what the engine's way takes without its
idle (6.97 + 2.63 + 1.01): the passes and the hand-off cost nothing that shows here. The kinds' sum is
less than the whole by the tails that overlap. A layer reads about 50 MB of fixed weights, 93 us at
540 GB/s; it takes 150 to 175 us.

### Built: the gate and up asking for a thread's whole walk

`experts_in` (qwen4_kernels/experts.rs `gate_up`): the same workgroups, rows and threads, the same
words to each thread and the same halving; each thread asks for its eight steps' words before it uses
the first. Asked for 2 or 4 steps at a time, the kernel was slower than as it was. Asked for all
eight with the add left as `acc += d * (...)`, 14,322 of 49,152 words of act differed: the driver
fuses that add with the scale's multiply in the loop as it was, and did not alike in the longer
straight code. Of six forms written out (`KBENCH_STEPS=1 kbench rewrites experts`), only
`fma(d, dot(lo, x) + dot(hi, x'), acc)` gives the kernel's bits, at 1 and at 8 steps ahead; written so,
every walk gives them (IQ4_NL at 2560x640 and 2048x512, the Flash-Next head's Q4_0, Q8_0 at 2048x512).

kbench, `engine 10300 N 10`, ms on the GPU's clock (shared and VRAM experts):

| | a step | a run of 2 | a run of 4 |
|---|---|---|---|
| as it was (`KBENCH_EXPERTS=plain`) | 2.63 to 2.65 | 3.52 to 3.66 | 4.45 to 4.46 |
| 2 steps ahead | 3.10 | 4.15 | 5.32 |
| 4 steps ahead | 2.88 to 2.93 | 3.63 to 3.67 | 4.95 |
| all 8 | **2.27 to 2.29** | **2.65 to 2.68** | **3.79 to 3.81** |
| all 8, 4 rows a workgroup (`KBENCH_EXPERT_ROWS=4`) | 2.55 | 2.92 | 4.11 |

The 8-bit file's Q8_0 experts (16 steps a thread, `KBENCH_MODEL=35b-q8`): 3.91 as they were, 3.66
with 8 ahead, 3.70 with 16.

### Built: short runs' products

A run of 2's products (one row and two positions a workgroup) ask for four steps of a thread's walk
ahead, as a step's do, each position's add the fused one of the walk as it was (`short_walk`;
`kbench rewrites products`: every word the step's). Runs of 5 and 6 take that kernel with three
workgroups a row. kbench, ms up to the picks + the shared and VRAM experts, single runs or pairs in
alternation:

| run | as it was | the run of 2's kernel asking ahead | the run of 4's kernel |
|---|---|---|---|
| 2 | 8.06 + 2.68, 7.99 + 2.65 | **7.54 + 2.72, 7.53 + 2.72** | |
| 3 (the kernel of 4) | 8.43 + 3.14, 8.51 + 3.18 | 8.28 + 3.28, 8.30 + 3.28 | |
| 4 | 8.96 + 3.74, 8.94 + 3.74 | 8.74 + 3.89, 8.68 + 3.89 | asking ahead: 9.52 + 4.06 |
| 5 (the kernel of 8) | 10.72 + 4.17, 10.76 + 4.18 | **9.61 + 4.34, 9.74 + 4.37** | 10.10 + 4.26 |
| 6 | 11.26 + 4.61, 11.31 + 4.64 | **10.18 + 4.80, 10.12 + 4.79** | 10.64 + 4.69 |
| 7 | 11.59 + 5.02 | 11.57 + 5.33 | 11.29 + 5.16 |
| 8 | 11.96 + 5.45 | 11.77 + 5.73 | 11.66 + 5.54 |

So runs of 2 ask ahead, runs of 5 and 6 take the run of 2's kernel (qwen4/open.rs `prod_on`), and
runs of 3, 4, 7 and 8 keep their kernels: the gains there are 0.1 to 0.2 ms, inside two runs'
spread, or losses. The output matrix keeps the kernel of 8 positions for runs of 5 and 6: with the
run of 2's, a checking run of 5's output took 1.48 ms for 1.28 on the engine.

### The engine, main against the branch

Main (e3a246e) and this branch's build in one sitting (8f0da9b's kernels for the first two prompts, whose passes have 4 positions at most; 4e90ce9 for seven drafts), one run each, the 4-bit word's settings, the
most likely token, 600 tokens; the same tokens and the same drafts both ways:

```
D=models/Qwen4-35B-A3B-GGUF
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 $E run $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf \
    engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf [--draft 7 --sure 0.15]
```

ms a pass by the positions its checking run had, all of it (on the GPU's clock: the layers up to
their picks, the shared and VRAM experts):

| positions | session-like prompt, main | branch | code prompt, main | branch | code, seven drafts, main | branch |
|---|---|---|---|---|---|---|
| 1 | 13.0 (6.47, 2.46) | **12.8** (6.46, 2.03) | 13.6 (6.31, 2.52) | **13.2** (6.31, 2.07) | | |
| 2 | 16.5 (8.05, 3.85) | **15.3** (7.63, 2.86) | 16.3 (7.75, 3.82) | **15.0** (7.32, 2.83) | 17.0 (7.65, 3.49) | **16.0** (7.25, 2.63) |
| 3 | 19.6 (8.85, 4.92) | **18.8** (8.88, 3.68) | 18.8 (8.42, 4.75) | **18.0** (8.44, 3.59) | 19.2 (8.41, 4.71) | **18.5** (8.46, 3.57) |
| 4 | 20.7 (9.38, 5.78) | **19.5** (9.37, 4.42) | 21.4 (9.02, 5.57) | **20.3** (9.05, 4.30) | 21.7 (8.98, 5.37) | **20.8** (8.98, 4.16) |
| 5 | | | | | 25.2 (10.78, 5.85) | **24.1** (10.15, 5.00) |
| 6 | | | | | 29.4 (11.46, 6.08) | **28.5** (10.81, 5.34) |
| 7 | | | | | 28.1 (11.89, 7.31) | 27.1 (11.93, 6.22) |
| tok/s | 102.50 | **107.57** | 120.59 | **128.67** | 114.64 | **119.51** |
| passes; tokens a pass | 374; 1.60 | | 298; 2.01 | | 245; 2.45 | |

(Passes of 6 and 7: 5 and 2 of them.) A pass gains less than its GPU's parts: the GPU now waits for
the CPU's sums longer (session-like prompt, ms a token: 0.50 to 0.62; code 0.54 to 0.64), the 10 to
12% of the picks RAM holds. Per token on the GPU's clock, the code prompt: 6.41 to 5.95 ms.

### Built and dropped: a step's attention in parts

ATTEND has one workgroup a head and position, 16 for a step of this model. A kernel that cuts a
head's 64 columns among four workgroups of 64 threads, each making ATTEND's sums for its columns
(the scores' sum as ATTEND's 256 threads and fold make it, four threads' worth a thread), gave every
word of ATTEND's (`kbench rewrites attention`, 7 runs from 1 to 12 positions, dense and sparse) and
nothing in time: a step's layers 7.09 ms either way, a run of 2 7.62 for 7.56, a run of 4 9.52 for
9.36. Not kept.

### Not done, not checked (the ninth pass)

- The rest of the profile: the delta rule (0.36 ms above its floor), the router's picks (0.35), the
  indexer (0.30), the write-backs and small kernels (0.51), each with its own reason in the earlier
  passes. The router's bf16 product asking for all 8 steps (`KBENCH_AHEAD_BF16=8`): 7.03 ms for 7.09
  a step, 7.78 for 7.62 a run of 2: nothing.
- Runs of 7 and 8 by the run of 4's kernel: 0.16 and 0.21 ms less in kbench, inside the spread; it
  would leave qwen4.rs's kernel of 8 positions unused, so not built.
- The VRAM experts' down kernel (0.10 ms above its floor) was not rewritten.
- One run each on the engine, in one sitting; no repeat. kbench reads a step 0.5 to 0.8 ms above the
  engine, not explained.

**The gates on the final code** (4e90ce9 and its records): `cargo test`, 146 passed; `kbench
rewrites`, the same bits; Flash-Next `verify --still` and with `--batch 2` and `--batch 5`,
`f6619eb5c28cdb77`, all 2,208 picks; its sparse attention `0887f49479e0968f`, 2,352 picks; `back
--vram-gb 5 --head` with its head, the same bits at 9 of 9 rows, `44fb1d4e934ae8fc`; Qwen4-35B-A3B's
8-bit file `c01cb1a95f03ab1d` (a step, `--batch 2`, `--batch 5`), its 4-bit file `7b1ae35bde8da98a` (a
step, `--batch 2`, `--batch 6`), all 1,840 picks, KL about 1e-9; its head's check, cache
`eed15236e4922751` both ways. Not run: `--batch 46`, the experts moving, a batch's trades, the
tokenizer and chat format (untouched).

### The tenth pass: fewer dispatches up to the picks

A study of 2026-12-04 at Qwen4-35B-A3B's shapes, after the ninth pass: of a step's 6.97 ms up to the
picks in kbench, about 3.8 are its bytes' floor and the rest is spread over small kernels and some 640
dependent dispatches. The question: which of those can go, with every output's bits kept. Three changes
are kept; a fourth (the write-backs) was built, moved the bits, and is not kept. No control was run.

**In short:**
- **The mixers' low-rank step, up product and output in one kernel** for a step and a short run
  (`k::mixer_up`): two dispatches fewer in each of a layer's two mixers and the output's, and g_up and a
  never written. kbench, a step's layers up to their picks: 6.62 and 6.65 ms to 6.46 and 6.50.
- **The router's picks** sort as many places as the layer has experts (256 here, 512 before) and work
  out each pick's weight and place in Routed in a thread of its own: 6.71 and 6.46 ms to 6.41 and 6.37.
- **Runs of 7 and 8 take the products' kernel of runs of 4**, two workgroups a row, but for the output
  matrix, which keeps the kernel of 8 positions (with the run of 4's it took 1.44 and 1.56 ms for 1.40 and
  1.47 alone).
- **The engine, main against this branch**, the same tokens both ways: after the session-like prompt
  108.70 to 110.19 tok/s, a pass of one position 12.5 to 12.3 ms, of two 15.1 to 14.9; after the code
  prompt 129.45 to 131.28 tok/s. About 0.2 ms a pass, less than kbench's 0.3.
- **The head's draft step** is a layer's kernels and its output: its waits moved by 0.01 ms or less. Its
  output matrix (75.5 MB in Q4_0 over the 65,569 tokens of its list) runs at 434 GB/s, 0.175 ms.

### How it was measured

kbench as in the ninth pass (`KBENCH_MODEL=35b`), each pair in alternation in one job, 30 runs a
number (10 runs were 0.1 to 0.3 ms apart from one another on the same build). The switches name what
was compared; with none, kbench builds the kernels as qwen4/open.rs has them.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b [KBENCH_FUSE=0|two] [KBENCH_PICK=ac13066] [KBENCH_SHORT_BY=short] $K engine 10300 N 30
$K rewrites mixer; $K rewrites picks          # each rewrite's bits against the kernels it stands for
$K outputs [ROWS] [q4]                       # the output matrix for runs of 1 to 8, by each short run's kernel
```

### The router's picks

PICK sorted all 512 places for any model; it now sorts SIZE, the experts rounded up to a power of two (36
rounds for 256, where 45). After the sort, one thread made the list of picks, their weights and Routed,
one after another; now, where the USED best are all held (always, exact), thread j takes pick j, and each
pick's weight and place in Routed is worked out by its own thread from the same sums in the same order
(each thread adds the USED terms of the softmax as the one thread did). Where a mask leaves one of the
best out, the first thread walks the order for the held as before. `kbench rewrites picks`: every word
of picked and Routed the same as at main 40c1df9 and ac13066, at 10 of 512 experts and 8 of 256, exact
and under masks with each stand-in rule. kbench (`KBENCH_PICK=ac13066` against the kernel as it is): a
step 6.71 and 6.46 ms to 6.41 and 6.37, a run of 4 8.53 and 8.51 to 8.39 and 8.39.

### Runs of 7 and 8

The ninth pass priced runs of 7 and 8 on the kernel of runs of 4 at 0.16 and 0.21 ms less. kbench,
up to the picks + the shared and VRAM experts, two pairs:

| run | the kernel of 8 positions | of 4, two workgroups a row |
|---|---|---|
| 7 | 11.61 + 5.03, 11.69 + 5.06 | 11.20 + 5.13, 11.46 + 5.22 |
| 8 | 12.23 + 5.54, 11.95 + 5.45 | 11.67 + 5.54, 11.62 + 5.52 |

So runs of 7 and 8 take the kernel of 4 for every product but the output matrix. The output's matrix
(248,320 x 2,048 in Q8_0) alone, ms by positions a workgroup (`kbench outputs`, best of 7):

| positions | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 4 | 1.383 | 1.012 | 1.023 | 1.062 |
| 5 | 1.505 | 1.118 | 1.146 | 1.130 |
| 6 | 1.727 | 1.167 | 1.251 | 1.291 |
| 7 | 2.367 | 1.670 | 1.444 | **1.403** |
| 8 | 2.538 | 1.625 | 1.560 | **1.472** |

The kernel of 8 positions stays for the output's runs of 5 to 8. (Alone, the run of 2's kernel reads a
run of 5 and 6 faster, 1.118 and 1.167; on the engine it took a checking run of 5's output 1.48 ms for
1.28, the ninth pass: not tried again.) On the engine the passes of 8 positions (the copy-again prompt,
72 of them) took 28.3 ms on main and 28.1 on this branch, the layers up to their picks 13.13 and 12.95,
the shared and VRAM experts 7.25 and 7.30: the change of kernel for runs of 7 and 8 was not timed on the
engine apart from the rest.

### Built and not kept: the write-backs asked for at once

AFTER_MOE and AFTER_MIXER ask for five of a thread's elements at a time, then the rest one at a time, and
read x and γ again for the norm. Written as one straight walk, every element and its γ asked for at once
and held in registers for the norm, kbench took a step's layers up to their picks from 6.49 and 6.43 ms
to 6.29 and 6.27. x kept its bits, n did not: with γ (or x and γ) asked for before the fold of the sum of
squares, a third of n's words moved; with the norm's loads after the fold, kbench's check on 3 positions
showed every word the same, but Qwen4-35B-A3B's 4-bit gate moved at its ninth token (KEYHOLE_TRACE:
layer 0's h′), and putting main's write-backs back gave its hash again: the sum of squares, added in
another walk, does not always round as before. Only the norm's loads asked for at once kept the bits (on
64 positions of three sizes and the gate), and gained nothing: 6.39 and 6.30 ms for 6.36 and 6.35. Both
kernels are main's.

### The engine, main against the branch

Main (ac13066) and this branch (6eca6c2) in one sitting, one run each, the most likely token, 600
tokens, the same tokens both ways:

```
D=$MAIN/models/Qwen4-35B-A3B-GGUF
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 $E run $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf \
    engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

ms a pass by the positions its checking run had (on the GPU's clock: the layers up to their picks, the
shared and VRAM experts):

| positions | session-like prompt, main | branch | code prompt, main | branch |
|---|---|---|---|---|
| 1 | 12.5 (6.45, 2.01) | **12.3** (6.25, 2.01) | 13.4 (6.27, 2.00) | **13.2** (6.06, 2.00) |
| 2 | 15.1 (7.60, 2.83) | **14.9** (7.40, 2.82) | 15.4 (7.30, 2.79) | **15.2** (7.09, 2.78) |
| 3 | 18.5 (8.80, 3.62) | **18.3** (8.56, 3.61) | 18.4 (8.43, 3.54) | **18.1** (8.20, 3.53) |
| 4 | 19.1 (9.35, 4.39) | **18.9** (9.27, 4.36) | 20.4 (8.96, 4.25) | **20.2** (8.82, 4.23) |
| tok/s | 108.70 | **110.19** | 129.45 | **131.28** |
| passes; tokens a pass | 378; 1.59 | | 285; 2.11 | |

A token on the GPU's clock: 6.72 to 6.61 ms after the session-like prompt, 5.95 to 5.86 after the code
prompt. The prompts read as fast (10,000 tokens at 486.6 and 488.5 tok/s). The copy-again prompt
(`engine/fixtures/qwen4-35b-copy-again.bin`, 7.32 tokens a pass): 266.21 to 267.45 tok/s.

The same runs, the head's waits (ms a pass): for its first draft step 0.51 both ways after the
session-like prompt, 0.42 and 0.41 after the code prompt; for the second 0.27 and 0.38 both ways. Its step
is a layer of the model's kernels (the two mixers and the output mixer, its attention over the whole
context with its indexer, the router and its picks, its experts) and its output matrix: what this pass
took off a layer, three mixers, a pick, is some 10 us of it. Its output matrix alone: 0.175 ms (best of
7, `kbench outputs 65569 q4`), 434 GB/s; at 540 GB/s it would take 0.14.

### Not done, not checked (the tenth pass)

- The write-backs asked for at once, with their sum of squares as it comes out of that walk (0.15 to 0.2
  ms a step in kbench): its picks, KL and most likely tokens against the lab were not measured.
- The shared expert's SwiGLU folded into its down product (0.02 ms a step in kbench's profile), the
  delta rule (0.36 ms above its floor), the attention and the indexer at long contexts: not tried.
- The head's step was not profiled kernel by kernel; its attention and indexer at 10,000 positions are
  the likeliest part of its 0.5 ms beyond the 0.175 of its output matrix.
- One run each on the engine; no repeat. kbench's pairs are 30 runs each, the engine's passes of 5 to 8
  positions few.

**The gates on the final code** (6eca6c2): `cargo test`, 150 passed; `kbench rewrites`, the same bits;
Flash-Next `verify --still` as a step and with `--batch 2`, `5`, `8` and `46`, `f6619eb5c28cdb77`, all
2,208 picks, KL 1.3e-9; its sparse attention `0887f49479e0968f`, 2,352 picks; `back --vram-gb 5 --head`,
the same bits at 9 of 9 rows, `44fb1d4e934ae8fc`; Qwen4-35B-A3B's 8-bit file `c01cb1a95f03ab1d` (a step,
`--batch 5`, `--batch 46`), its 4-bit file `7b1ae35bde8da98a` (a step, `--batch 2`, `--batch 7`,
`--batch 46`), all 1,840 picks; its head's check, cache `eed15236e4922751` both ways, the GPU's ten best
the CPU's at 282 of 282 steps. Not run: the experts moving, a batch's trades, `back` without the head,
the tokenizer and chat format (untouched).

### Not done, not checked (the thirteenth pass)

- The moves of a checking run packed by two threads, or on the CPU while the guessed step runs: priced
  at most at the 0.13 ms a pass the packer's wait grew by.
- Why the CPU's part of the checking runs is slower with the guess.
- Flash-Next's speed with the guess (its gates ran; its head takes the same code).

**The gates on the final code**: `cargo test`, 151 passed (`best_is_the_most_likely`: k::BEST against
`most_likely` on four rows of 248,320, ties and negative rows among them); Qwen4-35B-A3B's 4-bit `verify
--still`, all 1,840 picks, KL 1.3e-9, `7b1ae35bde8da98a`; its head check, cache `eed15236e4922751` both
ways, the same draft and ten tokens at 94 of 94 chains at each step; Flash-Next's `verify --vram-gb 9
--still` as a step and with `--batch 4` and `--batch 46`, all 2,208 picks, KL 1.3e-9, `f6619eb5c28cdb77`;
without `--still` `17824bbef4fa73ec`, with `--batch 46 --trades 0` `af0aea7703ac6ea4`; the budget of 8
(`--top-k 8 --still`) all 2,352 picks, `0887f49479e0968f`; `back --vram-gb 5 --head`, the same bits at 9
of 9 rows, `44fb1d4e934ae8fc`. A server's pass followed by a prompt: the scripted session above. Not run:
the batch sizes 2, 3, 5 to 8 and 49, `back` without the head, the tokenizer and chat format (untouched).

### The fourteenth pass: a kernel's machine code, and two rewrites with their bits

Qwen4-35B-A3B's 4-bit-experts word with its head, the command of "The thirteenth pass" (600 tokens,
the most likely token, `chat.bin` and the code prompt). Earlier passes left a rewrite of the
write-backs (0.15 to 0.2 ms a step in kbench) and of the delta rule (its state in registers, a prompt
6% faster) unbuilt because neither gave the kernels' bits, and no written form found them. This pass
reads the machine code the driver makes of a kernel, writes both rewrites as that code computes, and
keeps every bit.

**In short:**
- **`kbench isa KERNEL [CONSTANT=VALUE ...]`** prints a kernel's machine code as the driver compiles
  it for the engine (VK_AMD_shader_info). The driver reorders products and sums and fuses them into
  multiply-adds as it sees fit: DELTA never forms the source's δ = (v − Sᵀk̂) β, and AFTER_MOE adds a
  thread's squares from its second element's.
- **The delta rule of runs of more than one position** (checking runs, a prompt's pieces) holds each
  column of the state in registers (`k::delta_runs`), its row written as the driver computes DELTA's:
  every word of the output and of every copy of the state (`kbench rewrites delta`).
- **The write-backs ask for every element and its γ at once** (`k::after_moe_at`,
  `k::after_mixer_at`), the squares and the norm's products as the driver orders AFTER_MOE's and
  AFTER_MIXER's: every word of x and n (`kbench rewrites writes`).
- **The engine, main against the branch**, the same tokens: `chat.bin` 115.60 and 116.26 tok/s to
  118.96, the code prompt 134.37 to 137.69 and 137.84; the prompts read 16 to 20% faster (`chat.bin`'s 10,000
  tokens at 663 and 665 tok/s to 797, the code prompt's 1,354 at 511 to 584 and 587).

### The profile

kbench (`KBENCH_MODEL=35b kbench kinds 10300`, a step at position 10,300; ms, what leaving the kind
out of the step takes off, and the kind alone), main `1a36efd`, the kinds outside the attention, the
indexer and the experts' kernels:

| kernel (runs a token) | in the step | alone | floor at 540 GB/s |
|---|---|---|---|
| the delta rule (30) | 0.571 | 0.347 | 0.233 |
| router bf16 257x2048 (40) | 0.279 | 0.141 | 0.078 |
| the router's picks (40) | 0.251 | 0.242 | 0 |
| shared: down Q8_0 2048x512 (40) | 0.166 | 0.087 | 0.083 |
| after_mixer: write-back, norm (40) | 0.150 | 0.103 | 0.012 |
| after_moe: write-back, norm (39) | 0.145 | 0.101 | 0.011 |
| linear: convolution (30) | 0.066 | 0.037 | 0.018 |
| shared: swiglu (40) | 0.035 | 0.028 | 0 |

`kbench engine 10300 1 30` (a step as qwen4.rs submits it): up to the picks 6.41, the shared and VRAM
experts 2.14, the output 1.01 ms. On the engine (main `1a36efd`, `chat.bin`, KEYHOLE_TIMES=1), a pass of
one position took 11.8 ms: on the GPU's clock the layers up to their picks 6.24, the shared and VRAM
experts 2.03, idle until the CPU's sums 0.84, the output 1.01; a pass of two 14.8 (7.37, 2.84, 1.43,
1.02), of three 17.6 (8.56, 3.69, 1.70, 1.07). Drafting waited 0.19 ms a pass for the moves' packer and
0.08 for the copy engine.

### Built: the delta rule of runs in registers (`k::delta_runs`)

`delta_held` (each thread's column of S in 128 registers, read once from the copy the ring gives the
first position, written only where the ring keeps a copy) with the three statements as DELTA's machine
code has them: kv = fma(decay S, k̂, kv); S = fma(k̂ (v − kv), β, decay S); o = fma(S, q̂, o). `kbench
rewrites delta`: every word of the output and of the state the same as DELTA's for runs of 1, 2, 3, 5, 8
and 64 positions, with one copy of the state and with eight from copy 3. The engine runs it for every
run of more than one position (`Per::Runs`), a step keeps DELTA (`Per::Step`): held, a step was no
faster (below). kbench, the layers up to their picks, ms, pairs in alternation:

| run | DELTA | held |
|---|---|---|
| 1 | 6.38, 6.52 | 6.47, 6.55 |
| 2 | 6.93, 6.97 | 6.82, 6.80 |
| 3 | 7.87, 7.90 | 7.67, 7.64 |

A step's delta rule costs 0.571 ms in the step against 0.233 of its bytes. With both walks' reads of
the state cut out (wrong numbers, `KBENCH_DELTA=cut12`) it costs 0.344, and the step's layers up to
their picks took 6.21 and 6.36 for 6.44 and 6.45; with the first walk's alone cut, 6.47 for 6.44. Held
in registers it reads the state once, all rows at once, and still costs 0.60 in the step: it takes 256
registers and spills 80 bytes a thread to scratch (64 with eight copies; `kbench isa delta_runs ...`). Asking for the state at the kernel's start with its walks as they
were (`KBENCH_DELTA=fetch`, the same bits): 6.48 and 6.49 for 6.41 and 6.44. Where a step's 0.23 ms
goes inside the kernel was not found.

### kbench, both together

`KBENCH_MODEL=35b kbench engine 10300 N 30`, main's kernels (`KBENCH_WRITE=main KBENCH_DELTA=plain`)
against the branch's, alternating, the same logits each way; ms up to the picks:

| run | main | branch |
|---|---|---|
| 1 | 6.41, 6.44 | 6.30, 6.35 |
| 2 | 6.96, 6.96 | 6.71, 6.78 |
| 3 | 7.91, 7.92 | 7.59, 7.56 |
| 4 | 8.53, 8.41 | 8.06, 8.12 |

### The engine, main against the branch

Main (`fed3282`) and the branch's build (the engine of `b9a87d8`), the command of "The thirteenth pass" (the
most likely token, 600 tokens), one rig job a prompt, alternating; every pair wrote the same tokens and
loaded 5,531 experts into VRAM. ms a pass by the positions of its checking run, all of it (on the GPU's
clock: the layers up to their picks, the GPU idle until the CPU's sums):

**`chat.bin`** (main, the branch, main):

| positions (passes) | main | branch | main |
|---|---|---|---|
| 1 (133) | 12.2 (6.23, 1.12) | **11.9** (6.11, 1.04) | 12.1 (6.23, 1.04) |
| 2 (155) | 14.9 (7.35, 1.40) | **14.4** (6.91, 1.39) | 14.8 (7.34, 1.34) |
| 3 (43) | 17.9 (8.57, 1.89) | **17.4** (7.96, 1.93) | 17.9 (8.58, 1.90) |
| 4 (24) | 18.5 (9.26, 0.80) | **17.8** (8.45, 0.86) | 18.4 (9.24, 0.74) |
| tok/s | 115.60 | **118.96** | 116.26 |
| the prompt's 10,000 tokens, tok/s | 663.46 | **797.18** | 664.92 |

**The code prompt** (the branch, main, the branch):

| positions (passes) | branch | main | branch |
|---|---|---|---|
| 1 (45) | **12.4** (5.92, 1.53) | 12.6 (6.02, 1.58) | **12.3** (5.92, 1.46) |
| 2 (165) | **14.4** (6.62, 1.81) | 14.7 (7.06, 1.63) | **14.4** (6.62, 1.78) |
| 3 (64) | **16.6** (7.58, 1.85) | 17.1 (8.15, 1.77) | **16.5** (7.57, 1.79) |
| 4 (18) | **19.0** (8.06, 2.76) | 19.7 (8.85, 2.77) | **19.2** (8.03, 3.12) |
| tok/s | **137.69** | 134.37 | **137.84** |
| the prompt's 1,354 tokens, tok/s | **583.74** | 510.83 | **587.22** |

The layers up to their picks lost 0.1 ms a pass of one position, 0.44 of two, 0.57 to 0.61 of three,
0.8 of four; a pass lost less where the GPU now waits longer for the CPU's sums (passes of two on the
code prompt: 1.78 and 1.81 ms against 1.63), whose experts took as long as before (2.03 to 2.08 ms a
pass of two against 2.04). Per written token on the GPU's clock, the layers up to their picks 3.30 to
3.10 ms (code) and 3.80 and 3.81 to 3.61 (`chat.bin`).

### Priced, not built

- **A step's delta rule** (0.571 ms in the step against 0.233): its state's reads are 0.23 ms of it
  (the cuts above), but neither reading the state all at once (in registers) nor first (the fetch)
  took it off. A head's columns cut among more workgroups would bring more of the card to the reads; the
  output's norm then needs all 128 columns of a head across workgroups, a dispatch of its own (some 2
  us a layer). Not tried.
- **The router's picks** (0.251 ms a step, 40 kernels of one workgroup, a bitonic sort of 256 places in
  36 rounds): a pick's place by fewer rounds (the eight best of each thread's few, then merged) would
  keep the picks and weights; not tried. The router's bf16 product (0.279 in the step, 0.141 alone):
  not tried.
- **The shared expert's SwiGLU folded into its down product** (0.035 ms a step in the step) and **the
  convolution folded into the delta rule** (0.066): not built; each saves a dispatch a layer.
- **The moves' packer and the copy engine** (0.17 to 0.18 and 0.08 to 0.09 ms a pass on `chat.bin`):
  not built.
- **The GPU's wait for the CPU's sums in checking runs of two and three positions** (the thirteenth
  pass): 1.34 to 1.40 and 1.89 to 1.93 ms a pass here on both builds; not looked into further.

### Not done, not checked (the fourteenth pass)

- The scripted Claude Code session and drawn tokens were not run; Flash-Next's speed was not timed
  (its gates ran, and its width takes the new write-backs).
- The machine code was read for this driver (AMD 26.11.2, LLPC) only; another driver may compile the
  kernels as they were otherwise, and the gates would show it.
- `kbench isa` writes the SPIR-V as wgpu-hal 24 does for this engine's settings; it was not compared
  word for word with what wgpu hands the driver. The rewrites' bits were checked on the GPU, not
  through it.

**The gates on the final code**: `cargo test`, 152 passed; `kbench rewrites`, the same bits (with
`writes` and `delta` above); Qwen4-35B-A3B's 4-bit `verify --vram-gb 9 --still` as a step and with
`--batch 2`, `--batch 7` and `--batch 46`, all 1,840 picks, `7b1ae35bde8da98a` (5,086 experts in VRAM);
its 8-bit file as a step and with `--batch 46`, all 1,840 picks, `c01cb1a95f03ab1d`; its head's check,
cache `eed15236e4922751` filled by the chains and in runs of 8; Flash-Next's `verify --vram-gb 9
--still` as a step and with `--batch 46`, all 2,208 picks, `f6619eb5c28cdb77`; the budget of 8
(`--top-k 8 --still`), all 2,352 picks, `0887f49479e0968f`; `back --vram-gb 5 --head` (the head's 4-bit
file), the same bits at 9 of 9 rows, `44fb1d4e934ae8fc`. Not run: the experts moving, a batch's trades,
the batch sizes 3 to 6, 8 and 49, `back` without the head, the tokenizer and chat format (untouched).

### The engine, the fourteenth pass's build against this one

The fourteenth pass's build (the engine of `b9a87d8`, as main `fdc1dd6`) and this one (`b5b8e7c`), the
command of "The thirteenth pass", one rig job a prompt, alternating; each run wrote the same tokens.
The first run of `chat.bin` loaded 5,531 experts into VRAM and the others 5,532: its passes differ (133
of one position for 131), and it is left out of the pass-by-pass comparison. ms a pass by the positions
of its checking run (on the GPU's clock: the layers up to their picks, the GPU idle until the CPU's
sums):

| positions | `chat.bin`, before | after | code, after | before | after |
|---|---|---|---|---|---|
| 1 | 12.2 (6.11, 1.24) | **12.0** (6.05, 1.17) | 12.5 (5.86, 1.59) | 12.6 (5.90, 1.67) | 12.6 (5.87, 1.65) |
| 2 | 14.8 (6.91, 1.72) | **14.7** (6.85, 1.74) | 14.4 (6.54, 1.88) | 14.7 (6.62, 2.06) | 14.4 (6.55, 1.90) |
| 3 | 17.6 (7.95, 2.17) | **17.4** (7.89, 2.04) | 16.7 (7.47, 1.98) | 16.7 (7.54, 1.92) | 16.5 (7.48, 1.87) |
| 4 | 17.8 (8.40, 0.88) | 17.9 (8.33, 1.07) | 19.5 (8.00, 3.23) | 19.6 (8.03, 3.22) | 19.2 (7.96, 3.01) |
| tok/s | 116.47 (115.13 at 5,531) | **117.31** | **137.03** | 135.14 | **137.11** |

The layers up to their picks lost 0.04 to 0.08 ms a pass, as kbench priced the picks. The GPU's wait for
the CPU's sums was longer in this sitting than in the fourteenth pass's (passes of two on `chat.bin`:
1.72 to 1.93 ms against 1.34 to 1.40), the CPU's experts slower (2.08 to 2.35 ms a pass of two against
1.94 to 1.96): the CPU's part, not the GPU's, now sets most of a checking run's time.

### The scripted Claude Code session

`lab/session.py session` (eight requests as Claude Code sends them, temperature 0, replies of 384 tokens
at most; the command of results/archive/writing-history.md, "After the ninth kernel pass"), this pass's build, once:

```
KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_BAR=0 KEYHOLE_SPARE_GB=1.2 python -I lab/session.py session ENGINE OUT \
    $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin --ctx 32768 --ram-gb 16 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

1,018 tokens written at 148.2 tok/s, the session 14.1 s: reading 7.2 s, writing 6.9. The thirteenth
pass's build took 14.6 s and wrote at 152.2 tok/s, in another sitting; the reading is the faster for
the fourteenth pass's delta rule (7.7 s at `4d5c1ad`), the writing slower with the CPU's experts as above.
Not compared with main in one sitting.

### Measured and priced again

- **A step's delta rule with a head's columns among four workgroups** (`KBENCH_DELTA=split`, 32 threads
  a workgroup, each making the head's q and k norms with the 128-wide tree's adds; its output's norm
  left out, which would need a dispatch of its own): 0.342 ms alone for 0.357, 0.572 and 0.576 in the
  step for 0.562 and 0.586, the layers up to their picks 6.33 and 6.40 for 6.32 and 6.29. Four times the
  workgroups do not read the state faster; with the fourteenth pass's cuts and the held kernel, what a
  step's delta rule waits for is in each thread's own walks. Not built.
- **The router's bf16 product** (0.279 ms in the step, 0.141 alone, its floor 0.078): its 257 rows are
  3.5 us alone, near what any kernel with a halving takes here; most of its cost in the step is the wait
  for the mixer before it. Running the shared expert's gate and up beside it would need no barrier
  between them, and wgpu puts one before any kernel that writes a buffer read since. Not built.
- **The moves' packer** (0.13 to 0.18 ms a pass waited for): its packing already runs on the pool's
  threads (`pack_from`, a matrix a task: three tasks a move); what drafting waits for is the planning
  (0.12 to 0.16 ms on the main thread) and the packing of some three moves after a pass that drafted
  little. Packing the moves after the next run is submitted would change when experts move, and with
  it the hot set and the bits of exact runs that follow. Not built.

### Not done, not checked (the fifteenth pass)

- One job a prompt; the pairs' tok/s are inside a run's spread (the layers up to their picks are not).
- The session was run once, on this build only.
- The never-waiting mode, where the full sort still runs when one of the best is not held, was not
  timed; its picks are checked in `kbench rewrites picks` under masks.

**The gates on the final code**: `cargo test`, 152 passed; `kbench rewrites`, the same bits; Qwen4-35B-A3B's
4-bit `verify --vram-gb 9 --still` as a step and with `--batch 2`, `--batch 7` and `--batch 46`, all 1,840
picks, `7b1ae35bde8da98a`; its 8-bit file as a step and with `--batch 46`, `c01cb1a95f03ab1d`; its head's
check, cache `eed15236e4922751` both ways; Flash-Next's `verify --vram-gb 9 --still` as a step and with
`--batch 46`, all 2,208 picks, `f6619eb5c28cdb77`; the budget of 8, all 2,352 picks, `0887f49479e0968f`;
`back --vram-gb 5 --head`, the same bits at 9 of 9 rows, `44fb1d4e934ae8fc`. Not run: the experts moving,
the never-waiting mode's check, the batch sizes 3 to 6, 8 and 49, `back` without the head.

### The sixteenth pass: what a pass waits for after its picks, and the IQ4_NL levels in workgroup memory

Qwen4-35B-A3B's 4-bit-experts word with its head (the command of "The thirteenth pass" with a context
of 65,536: `chat.bin`, 600 tokens). The question: of a pass's time on the GPU (a pass of one position:
the layers up to their picks 6.1 ms, the shared and VRAM experts 2.0, the wait for the CPU's sums 0.9,
the output 1.0), what can still go with every bit kept. One change is kept; one more was built and
taken out. No control was run.

**In short:**
- **The VRAM experts' kernels take their IQ4_NL levels from a table in workgroup memory**
  (`k::levels_shared`; `KEYHOLE_LEVELS=0`: from a constant array, as before). Indexed by a code it
  reads, the constant array is a load from memory a weight to the driver, and loads from memory come
  back in order: a level waited for every weight asked for before it. The same bits; the shared and
  VRAM experts of a pass 8 to 12% shorter on the GPU's clock.
- **Alone, the passes were no shorter**: after its picks a pass waits for the CPU's experts in most
  layers, and the GPU waited for the CPU's sums for what it saved. Merged with the round's other
  changes, which shorten the CPU's part, a pass of two positions' shared and VRAM experts went from
  2.90 to 2.65 ms and the passes got shorter with them (below).
- **The delta rule's writes of its state** (the step's new state, a checking run's copies for
  `take_back`) are the one large piece of work before the picks that the picks do not need: 0.10 ms of
  a step's layers up to their picks, 0.40 of a run of two positions', 0.55 of three, 0.66 of four
  (kbench). Written while the next position is computed, they cost a little less (0.05 and 0.09 ms a
  pass of two and four on the engine, nothing at three): taken out. Behind the hand-off, where the GPU
  waits, they are priced below.
- **An engine run from a git worktree's own target folder read prompts 3% slower** than the same code
  run from another folder: builds are compared from the same kind of folder.

### How it was measured

kbench at Qwen4-35B-A3B's shapes (`KBENCH_MODEL=35b`), each pair in alternation in one job; the
engine on the command of "The thirteenth pass", one rig job a pair, alternating.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b [KBENCH_NL=const|lds|poly|cut] $K engine 10300 N 20     # the levels' forms (const: the constant array)
KBENCH_MODEL=35b KBENCH_COPIES=4 [KBENCH_DELTA=nowrite] $K engine 10300 N 20   # the delta rule with the engine's four copies of its state, and without its writes
$K rewrites nl                                                            # the table's bits against the constant array
$K isa experts_in COLS=2048 FF=512                                        # also experts_in_plain, experts_in_plain:FORM, delta_runs
```

### The engine

Main (8c85b42) and the branch, the most likely token, 600 tokens, 5,388 experts in VRAM in every run,
the same written tokens in all four; ms a pass by its positions:

| positions | main, two runs | the branch, two runs | shared and VRAM experts, main / branch | idle until the CPU's sums, main / branch |
|---|---|---|---|---|
| 1 | 11.8, 11.8 | 11.9, 12.0 | 2.03 / 1.87 | 1.04, 1.05 / 1.30, 1.47 |
| 2 | 15.2, 15.2 | 15.3, 16.6 | 2.77 / 2.49 | 2.31, 2.30 / 2.71, 3.95 |
| 3 | 16.8, 16.8 | 16.7, 17.1 | 3.66 / 3.23 | 1.63, 1.59 / 1.97, 2.29 |
| 4 | 19.1, 19.0 | 19.1, 18.9 | 4.28 / 3.77 | 2.48, 2.46 / 3.01, 2.92 |
| tok/s | 111.82, 111.72 | 111.31, 107.44 | | |

The layers up to their picks were the same on both builds (6.08, 6.91, 7.90, 8.45 ms). Drawn as the
server draws, on one text, the branch wrote 140.72, 137.25 and 137.93 tok/s against 131.26 and 132.74,
but its runs' CPU experts took 30.4 to 31.0 us an expert and main's 34.9 to 35.3: the CPU's rate moved
from 27.4 to 36.6 us an expert between runs of one build in that sitting, so these runs do not settle
it. On the final build, beside the round's other changes, which take CPU experts off a pass (more of
its picks in VRAM, moves that no longer hold a pass up), the shared and VRAM experts of a pass of two
positions went from 2.90 to 2.65 ms and the passes of one, two and three positions from 11.8, 15.5 and
17.6 ms to 11.3, 14.5 and 16.8 (the round's record of the merged build).

### What before the picks the picks do not need

Every kernel before the hand-off feeds the router or h′ but these: the delta rule's writes of its state
(2 MB a copy a layer), the convolution's window (96 KB a copy a layer), the write-back's x (32 KB),
the n-gram history (one layer). The attention's keys and values are needed (a position attends to
itself), and so are the indexer's raw keys and pooled block (a position scores the block it completes).

kbench, the layers up to their picks with the engine's four copies of the state, ms (`KBENCH_COPIES=4`;
`nowrite`: the delta rule without its writes, wrong state, to time them):

| run | with the writes | without | the writes |
|---|---|---|---|
| 1 | 6.81, 6.69 | 6.68, 6.62 | 0.10 |
| 2 | 7.33, 7.28 | 6.88, 6.93 | 0.40 |
| 3 | 8.42, 8.42 | 7.82, 7.92 | 0.55 |
| 4 | 8.60, 8.61 | 7.97, 7.92 | 0.66 |

They are bandwidth: a run of two, three and four positions writes 120, 180 and 240 MB of copies over
the 30 linear layers, 0.22, 0.33 and 0.44 ms at 540 GB/s. The held kernel (`delta_runs`) also meets a
barrier at each position's first norm, and the driver makes every barrier wait for all the
workgroup's stores first (`kbench isa delta_runs`: `s_waitcnt_vscnt null, 0x0`, then `s_barrier`), so a
copy was written out before the next position began. A form for short runs with every position's
norms before the walk and its outputs' norms after it gave every bit of DELTA's (outputs and copies,
one to eight positions, one and eight copies) and saved little: on the engine the layers up to their
picks 6.85 and 6.87 ms a pass of two for 6.90 and 6.93, 7.89 and 7.91 of three for 7.90 and 7.90,
8.35 and 8.36 of four for 8.45 and 8.45. Taken out.

### Priced, not built

- **The copies behind the hand-off**: a kernel after the VRAM experts that reads the run's first copy,
  redoes the run's k̂ norms, Sᵀk̂ and updates with the same statements (the same bits) and writes the
  copies, where the GPU waits for the CPU's sums (1.0, 2.3, 1.6 and 2.5 ms a pass of one to four
  positions on 8c85b42). At most 0.27 ms a pass by that run's passes, 1.5% of a written token. It must
  stay out of a checking run in halves (the second half reads the copy the first leaves) and out of the
  batch's pieces.
- **A checking run's submissions**: it went in six (its chunks ending at layers 1, 3, 7, 15, 31 and
  40), and two submissions queued in a row leave the GPU 44 us apart (`kbench gaps`): about 0.22 ms of
  a checking run's layers up to their picks. (A checking run's commands are now made ahead, in one
  submission.)

### Not done, not checked

- One pair on the engine for each change; Flash-Next's read was not timed (its gates ran; its
  mixers' up products, rows of 320, take the halving by pairs).
- The delta rule's chunks of 16 were not tried.
- A conversation served through the server was not timed.

### The nineteenth pass: a written pass's delta rule by a relay down its rows, and its attention by class

Qwen4-35B-A3B's 4-bit-experts file with its head as the app serves it (exact mode, drawn tokens): the
command of "A second round on reading and writing" in [../writing.md](../writing.md#qwen4-35b-a3b-on-the-engine-the-gate-and-the-first-speeds), the kept drawn reply of
600 tokens to the session-like prompt of 10,000, at a context of 65,536 (5,356 experts in VRAM) and at
262,144 with 16-bit keys and `--vram-gb 3.361` (1,899). The question: which of a written pass's kernels up
to its picks, at one to four positions, run furthest above the floor of their bytes at this model's shapes,
and what of that can go with every bit kept. Two changes are kept, each giving every word of the kernel it
replaces; two more were built and are not kept. No control was run.

**In short:**
- **A step's delta rule waited for its state 32 times a layer.** DELTA's thread walks its column of the
  state eight rows a round of loads, 16 rounds a walk, two walks, 32 workgroups of 128 threads a layer.
  `kbench kinds` at position 10,300: its 30 layers 0.730 ms in the step, 0.261 with the state's reads and
  writes cut out (wrong numbers), against 0.233 for the state's 126 MB at 540 GB/s.
- **Built: the delta rule by a relay down a head's rows** (`k::delta_relay`; `KEYHOLE_RELAY=0`: as before).
  A workgroup of 512 threads a value head, four a column, each holding 32 rows of its column in registers,
  all asked for at once. Sᵀk̂ and Sᵀq̂ are each one chain of fused multiply-adds down the 128 rows in order,
  as `delta_runs` writes DELTA's machine code; a group of 32 rows takes the chain from the group before it
  through workgroup memory and hands it on, so every sum is rounded as DELTA's. In the step 0.730 ms to
  0.521; the step's layers up to their picks 6.92 and 7.09 ms to 6.46 and 6.49 (`kbench engine`). The
  engine runs it for a step and for runs of up to 4 positions.
- **Built: a step's and a short run's attention by class** (`k::attend_class`, then `k::attend_join`;
  `KEYHOLE_CLASS=0`: ATTEND, as before). ATTEND's 256 threads a head are four classes of 64, each adding the
  values of every fourth position the query reads, then the classes are added; here each class is a
  workgroup of its own, so a head's values are read by four compute units, 32 values asked for at once a
  thread where ATTEND asks for 8. In the step 0.298 and 0.312 ms to 0.214 and 0.214 (both kernels, ten
  layers). The head's draft step takes it too.
- **The engine** (main `8b63c8f` and this build, the same tokens in the same passes): a pass of one position
  took its layers up to their picks from 6.15 to 5.83 ms at the word's load and from 6.03 to 5.71 at a full
  context's (on the GPU's clock), and the pass from 11.2 to 10.8 and from 13.6 to 13.3 ms. Passes of two to
  four positions gain 0 to 0.15 ms there. Written: 106.40 to 109.16 tok/s at the word's load, 84.88 to
  85.17 at a full context's, where the CPU's experts, not the GPU, set most of a pass.
- **Not kept**: a step's new state written behind its picks by a kernel of its own (the relay without its
  writes 0.25 ms shorter in the step, the writing kernel as long as they were, the pass 0.1 ms longer); the
  convolution folded into the relay (slower, and its bits moved); the indexer's product beside the
  attention's with no barrier between them (nothing); the attention by class with its scores read from
  memory in loops (slower).

### How it was measured

kbench at Qwen4-35B-A3B's shapes with the engine's four copies of the recurrent state, a step at position
10,300; each pair in turn in one rig job. The engine: `verdict` of the round, both builds from one folder,
each following the kept drawn reply, so both write the same tokens in the same passes.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b KBENCH_COPIES=4 [KEYHOLE_RELAY=0] [KEYHOLE_CLASS=0] $K engine 10300 N 15   # a run of N as qwen4.rs submits it
KBENCH_MODEL=35b KBENCH_COPIES=4 [KBENCH_DELTA=plain|relay|relay2|relaynowrite|cut12w|cut12wn] $K kinds 10300   # each kind alone and in the step
KBENCH_MODEL=35b KBENCH_COPIES=4 [KEYHOLE_CLASS=0] [KBENCH_AHEAD_CLASS=16] $K kinds 10300
$K rewrites delta     # DELTA, delta_runs, delta_pieces and the relays of 2, 4 and 8, every word of the output and the state
$K rewrites class     # ATTEND against the attention by class, every word of the output
$K isa delta_relay | attend_class | attend_join
```

### The delta rule by a relay (`k::delta_relay`)

`kbench kinds 10300`, the delta rule's 30 layers, ms alone and in the step (what leaving it out takes off),
each line one run of `kinds`:

| form | alone | in the step |
|---|---|---|
| DELTA (as before) | 0.580, 0.577 | 0.730, 0.730 |
| relay of 2 threads a column (64 rows each) | 0.438, 0.433 | 0.587, 0.581 |
| relay of 4 (kept) | 0.383 | 0.521 |
| DELTA without its reads and writes of the state (`cut12w`, wrong numbers) | 0.243 | 0.261 |
| and without its norms' sums (`cut12wn`, wrong numbers) | 0.206 | 0.228 |

The relay of 4 is 0.26 ms above DELTA with no state at all, about the state's 0.233 at 540 GB/s: what is
left of a step's delta rule is its bytes and the walk's fixed work. The relay of 8 (1,024 threads, 16 rows
each) took the step's layers up to their picks to 6.35 ms where the relay of 4 took 6.35 and 6.40 in the same
job: no better, and 4 is kept.

`kbench engine 10300 N 15`, ms up to the picks, `KEYHOLE_RELAY=0` and the kept build in turn, two pairs:

| run | as before | relay |
|---|---|---|
| 1 | 6.92, 7.09 | 6.46, 6.49 |
| 2 | 7.23, 7.26 | 7.15, 7.20 |
| 3 | 8.76, 8.56 | 8.72, 8.69 |
| 4 | 8.72, 8.68 | 8.65, 8.62 |

Runs of 2 to 4 gain little: there `delta_runs` already holds a thread's column in registers (with spills),
and reads it once a run. The relay serves runs of up to 4 positions (`Per::Upto(4)`); `delta_runs`, and a
prompt's pieces' `delta_pieces`, serve longer ones.

**Bits** (`kbench rewrites delta`): every word of the output and of every copy of the state the same as
DELTA's, for the relays of 2, 4 and 8, runs of 1, 2, 3, 5, 8, 9, 64 and 300 positions, one copy of the state
and eight from copy 3.

### Built and not kept

- **A step's new state written behind its picks.** With its reads and writes of the state cut out
  (`KBENCH_DELTA=relaynowrite`, wrong numbers) the relay took 0.307 and 0.308 ms of a step's 30 layers in the
  step for 0.514 and 0.523: its writes of 2 MB a layer are 0.2 ms of a step up to its picks. So the relay
  left each value head's terms of the update (Sᵀk̂ and v of each column, k̂, β, the decay, 1.5 KB a head) in
  place of its writes, and a kernel of its own wrote the new state from them, by the relay's statement,
  after the shared expert, where the GPU waits for the CPU's experts (steps alone; not where a checking run
  goes in halves, whose second half reads the state the first leaves before the first's VRAM experts run).
  Every word of the output and the state the relay's (32 and 48 value heads, one copy and four). In the step
  the relay took 0.285 ms for 0.533 and the writing kernel 0.526 (0.257 alone): the writes cost as much
  behind the picks. `kbench engine`: up to the picks 6.29 and 6.21 ms for 6.36 and 6.28, the shared and
  VRAM experts 2.46 and 2.43 for 2.01 and 1.99. The engine at the word's load, this build first: a pass of
  one position's layers up to their picks 5.72 ms for 5.84, its shared and VRAM experts 2.37 for 1.96, the
  GPU idle until the CPU's sums 0.62 for 0.83, the pass 11.0 for 10.9 ms; written 107.95 tok/s for 107.73.
  Backed out (`docs/negative-results.md`). At a full context's load, where the GPU waits 3 ms a pass for
  the CPU's sums, it was not timed.
- **The convolution folded into the relay** (each thread computing its column's q, k and v channels by
  CONV's statements and leaving CONV's window, so that a run of up to 4 has no convolution kernel): the step's
  layers up to their picks 6.60 and 6.78 ms for 6.45 and 6.59 without it, and the bits moved: of a step's
  output 1,210 of 4,096 words, of its state 43,390 of 524,288 (the window's the same). In the larger kernel
  the driver compiled CONV's sum of four products or its silu otherwise.
- **The indexer's q and k product right after the attention's, with no barrier between them**: a buffer of
  the layer's own for its output, which nothing before it in the run used, so that wgpu (which puts a barrier
  before a dispatch that writes a buffer used before in the command buffer) puts none and the card may run
  the two side by side. A step 6.34 and 6.32 ms for 6.35 and 6.40, a run of 2 7.04 and 7.11 for 7.06 and 7.09.
- **The attention by class reading its scores from memory in loops** (its first form): a step 6.91 and 6.84
  ms for 6.47 and 6.68, a run of 2 7.59 and 7.62 for 7.21 and 7.17; each class's maximum, lanes' sums and
  numerators waited for memory once a score. With the scores read once into workgroup memory it is the kept
  form.

### The engine

The round's like-for-like command (`verdict.sh` in the scratch folder of the study: `run` of the 4-bit-experts
file with its head's 4-bit copy, 16 GB of RAM, `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1
KEYHOLE_TIMES=1`, following the kept drawn reply with `--follow`, 600 tokens after the 10,000-token
session-like prompt; at a full context's load also `KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`). Main
(`8b63c8f`) and this build, both executables run from one folder, in turn in one rig job a load; every run
wrote the same tokens in the same passes. ms a pass by the positions its checking run had, all of it (on the
GPU's clock: the layers up to their picks; the GPU idle until the CPU's sums):

| positions (passes) | word's load, main | this build | full context's, main | this build |
|---|---|---|---|---|
| 1 (248; 256) | 11.2 (6.15; 0.76) | **10.8** (5.83; 0.71) | 13.6 (6.03; 3.12) | **13.3** (5.71; 3.11) |
| 2 (125; 118) | 15.0 (6.66; 1.55) | **14.6** (6.56; 1.23) | 18.8 (6.51; 5.49) | 19.7 (6.36; 6.60) |
| 3 (41; 41) | 17.4 (7.73; 2.42) | 17.1 (7.72; 2.20) | 22.0 (7.53; 7.58) | 21.8 (7.39; 7.49) |
| 4 (9; 13) | 18.3 (8.63; 1.41) | 18.2 (8.65; 1.35) | 27.6 (8.38; 11.31) | 27.4 (8.25; 11.40) |
| written, tok/s | 106.40 | **109.16** | 84.88 | **85.17** |
| read, tok/s | 1,029.08 | 1,030.10 | 852.50 | 855.63 |

This build ran first in both jobs. Per written token on the GPU's clock the layers up to their picks took
4.06 to 3.93 ms at the word's load and 4.05 to 3.89 at a full context's. At a full context's load the CPU's
experts set the pass: their time in passes of two positions was 6.59 ms a pass in main's run and 7.73 in
this build's, which the GPU waited for (5.49 against 6.60). An earlier pair with the relay alone (`b494965`,
main first) took a pass of one position's layers up to their picks from 6.15 to 5.92 ms and from 6.04 to
5.84, the pass from 11.3 to 11.2 and from 13.6 to 13.9 ms, written 104.40 to 104.79 and 83.97 to 82.36
tok/s, with the CPU's experts 3.71 and 4.15 ms a pass of one position at the full context's load. In a
later job at the word's load this build, run second, wrote 107.73 tok/s, a pass of one position 10.9 ms
(5.84 up to the picks). The final code (`3d1eb0f`, the same engine) against main at the word's load, main
first: 104.39 tok/s for main, 108.15 for this build; a pass of one position 11.6 ms (6.16 up to the picks)
for 11.1 (5.84), of two 15.0 (6.68) for 14.6 (6.55), of three 17.1 (7.77) for 16.9 (7.70), of four 18.6
(8.40) for 18.5 (8.68). In both pairs of this engine against main at the word's load, a pass of one
position's layers up to their picks took 0.32 ms less on the GPU's clock, a written token's 0.13.

### Not done, not checked (the nineteenth pass)

- One pair of runs a load for the final build; the written speeds' differences at a full context's load are
  inside what the CPU's experts move from run to run.
- The head's draft step by class was not timed alone (its share is in the passes' drafting).
- A long context: the attention by class reads a head's 2,051 positions at most past the indexer's budget,
  the same at any depth; the indexer's scores and choice, which grow with the context, were not looked at.
- Flash-Next's speed was not timed (its delta rule and attention take both changes; its gates ran).
- The relay for runs of 5 to 8 positions was not tried; the state written behind the picks was timed at
  the word's load only.

### The twentieth pass: a short run's mixers' down products asking ahead, and the delta rule's relay with a run's norms outside its walk

Qwen4-35B-A3B's 4-bit-experts file with its head as the app serves it, as in the nineteenth pass. The
question: what is left above the floor of a written pass's kernels up to its picks, at one position and at
two to four, and what of it goes with every bit kept. Two changes are kept, each giving every word of the
kernel it replaces; four more were measured and are not kept. No control was run.

**In short:**
- **Where a step's time above its floor is now** (`kbench kinds 10300`, ms of a step in the step): the
  router's bf16 product 0.279 (floor 0.078), its picks 0.185, the indexer's five kernels 0.354 (floor
  0.073), the two write-backs 0.179 (floor 0.023), the delta rule 0.512 (floor 0.233). Each small kernel
  is a few microseconds that a dispatch after the one before it pays for, forty times a step; none is
  far above what its dispatch and its waits on memory cost. Nothing here was found that takes 0.4 ms off
  a step with its bits kept.
- **Where a run of 4 goes past a step** (`kbench step 10300 4`, timestamped, ms of the layers): the
  mixers' two down products of 260 rows by 8,192 0.475 and 0.479 to 0.811 and 0.812; the delta rule
  0.597 to 1.399; the attention's scores and sums 0.297 and 0.390 to 0.767 and 0.581; the linear layers'
  input 1.666 to 1.910.
- **Built: a run of 3 and 4 asks ahead in the mixers' down products** (`k::ahead`, qwen4.rs
  `AHEAD_ROWS`; `KEYHOLE_QUAD_AHEAD=0`: as before). A Q8_0 product of 300 rows or fewer takes a run of 3
  and 4 with the walk a run of 2 has, four steps asked for at once: a thread walks 32 steps of its row of
  8,192, and 260 workgroups are too few for one's wait on memory to hide behind the others'. The same
  fused multiply-adds in the same order. Runs of 7 and 8, which take the kernel of 4 (two workgroups a
  row), take it too.
- **Built: the delta rule's relay takes a run's norms and inputs outside its walk** (`k::delta_relay`;
  `KEYHOLE_HOIST=0`: `k::delta_relay_each`, as before). Four positions at a time, their q̂ and k̂ first,
  each norm by one group of 128 threads with DELTA's tree in a part of workgroup memory of its own, so
  that the groups take up to four norms at once; their v, β and decay read and computed once; then the
  walk down the positions with only the two relays and the update; then the outputs' norms, a group a
  position. A step has 29 barriers where it had 37 (its q̂ and k̂ side by side), each further position of
  a run 10 where it had 37, and a run's inputs are asked for once.
- **The engine** (main `84b5b16` and this build, the same tokens in the same passes): at the word's
  load, two jobs with the builds in either order, the layers up to their picks took 0.21 ms less a pass of three positions (7.49 for 7.70 and 7.69), 0.36 and 0.24 less a pass
  of four, 0.05 less a pass of two and the same a pass of one (5.84); the CPU's experts set those passes
  there, and the written speed went with the place in the job (113.05 and 113.31 tok/s first, 111.47 and
  112.79 second; this build 111.47 and 113.31). At a full context's load, this build second: 94.38 to
  95.38 tok/s written, passes of two to four 0.3 to 0.4 ms shorter.
- **Not kept** (`docs/negative-results.md`): a step's state written over the copy it read (nothing), a
  short run's products with 2 or 4 rows a workgroup (slower), runs of 3 and 4 asking ahead in every
  product of up to 2,048 rows (nothing), the relay of Sᵀq̂ carrying the next position's Sᵀk̂ (slower).

### How it was measured

kbench at Qwen4-35B-A3B's shapes with the engine's four copies of the recurrent state, at position 10,300;
each pair in turn in one rig job. The engine: the round's `verdict`, both builds from one folder, each
following the kept drawn reply, so both write the same tokens in the same passes.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b KBENCH_COPIES=4 $K step 10300 N            # every kernel of a run of N timestamped
KBENCH_MODEL=35b KBENCH_COPIES=4 $K kinds 10300             # each kind alone and in the step
KBENCH_MODEL=35b KBENCH_COPIES=4 [KEYHOLE_HOIST=0] [KEYHOLE_QUAD_AHEAD=0] $K engine 10300 N 15   # a run of N as qwen4.rs submits it
KBENCH_MODEL=35b KBENCH_COPIES=1|4 $K engine 10300 1 15     # the state in place (1 copy) or the ring's next copy
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_QUAD_ROWS=1|2|4 [KBENCH_PAIR_ROWS=1|2|4] $K engine 10300 4|2 15
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_QUAD_AHEAD=0|300|2048 $K engine 10300 4 15
$K rewrites delta     # DELTA against delta_runs, delta_pieces, the relay a position at a time and the relays of 2, 4 and 8
```

### A run of 3 and 4's mixers' down products asking ahead (`k::ahead`)

`kbench engine 10300 4 15`, ms of a run of 4's layers up to their picks, one job (the kept relay in all):

| products asking ahead | | |
|---|---|---|
| none (as before) | 8.65 | 8.64 |
| of 300 rows or fewer: the mixers' down products (kept) | 8.49 | 8.38 |
| of 2,048 rows or fewer: also the linear layers' and attention's output products, the shared expert's | 8.65 | |

In a later job, with the kept relay, `KEYHOLE_QUAD_AHEAD=0` and the kept build in turn, two pairs: a run of
4 8.61 and 8.52 ms for 8.34 and 8.48; a run of 3 8.36 and 8.40 for 8.33 and 8.37.

**Bits**: the same logits hash in kbench either way (`step 2: the logits hash to 149659cb9b8a3d35` for a
run of 4, with each form); the walk is the one a run of 2 has had since the ninth pass, whose bits
`kbench rewrites products` checks; the engine's gates below.

### Not kept

- **A step's state written over the copy it read** (a step's writes over its own copy in place of the
  ring's next copy; `KBENCH_COPIES=1`, where every position writes in place, against 4): a step's layers up
  to their picks 6.45 and 6.48 ms for 6.54 and 6.39. The card writes 2 MB a layer as fast either way. Not
  built: a step would need its own place in the ring (a checking run's second half must not write over the
  first half's last copy).
- **A short run's products with several rows a workgroup** (PRODUCT's R rows `period` apart, so that a load
  of a position's input serves them all): a run of 4 8.80 and 8.91 ms (2 rows) and 9.01 and 8.94 (4 rows)
  for 8.73 and 8.68 with one; a run of 2 7.78 (2 rows) and 8.08 (4 rows) for 7.23. The same logits.
- **Runs of 3 and 4 asking ahead in every Q8_0 product of 2,048 rows or fewer**: 8.65 for 8.65 with none.
- **The relay of Sᵀq̂ carrying the next position's Sᵀk̂** (both read the state the position leaves, so a
  run has one relay a position and one more): the same bits, and in one job a run of 4 8.77 and 8.61 for
  7.86 with the kept form and 8.57 a position at a time, a run of 2 7.40 for 7.18 and 7.43, a step 6.65 for
  6.51.

### Priced, not built

A pass of one position is the GPU's: in the engine's runs below its CPU waited 7.13 ms of a pass's 10.5 for
the picks and computed its experts in 0.92 to 1.03, so what comes off a step's way to its picks comes off
the pass. These are what is left on that way, each with every bit kept:

- **h′ and the picks written into RAM by their kernels** (the mixer's output kernel and the picks writing
  to a buffer in RAM the GPU writes as storage, `Gpu::host_storage`, where the hand-off copies them after
  the picks today): the hand-off's two copies and their barriers a layer, 0.159 ms of a step's 40 layers
  timestamped (`kbench step`), stamps included. Every way a run binds `picked` (halves, pairs, the head's
  checking run) would bind the buffer in RAM.
- **The picks off the GPU's way to the CPU**: the CPU could find a step's picks itself from the router's 257
  logits (copied to RAM in place of the picks), the same comparisons, while the GPU's pick kernel runs
  behind the hand-off for the VRAM experts' list; the weights would still come from the GPU's kernel, the
  CPU's experts' sums waiting for them only at their end. 0.185 ms of a step's picks off the path up to
  them; it touches every kind of run (halves, pairs, the head) and the never-waiting rules.
- **The router's product and its picks in one dispatch** (the last of the product's workgroups to finish
  takes the picks): one dispatch after another less a layer, some 1 to 2 us, 0.05 to 0.08 ms a step.
- **The indexer's choice's two later rounds by ranks**: where the first round's bin holds a few hundred
  scores, each held score's rank among them by counting, in place of two rounds of 1,024 bins and their
  sums of 21 barriers each; some 2 to 3 us of each of ten layers.
- **A short run's VRAM experts by expert** (positions that pick one expert reading its weights once): at
  the word's load the GPU waits for the CPU's sums after its experts in passes of 2 to 4 positions (1.2 to
  2.0 ms a pass), so a shorter GPU part there would mostly lengthen that wait. Not tried.

### The engine

The round's like-for-like command, as in the nineteenth pass (`verdict.sh` in the scratch folder of the
study: `run` of the 4-bit-experts file with its head's 4-bit copy, 16 GB of RAM, `KEYHOLE_HALVES=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_TIMES=1`, following the kept drawn reply with `--follow`, 600
tokens after the 10,000-token session-like prompt; at a full context's load also `KEYHOLE_KV16=1 --ctx
262144 --vram-gb 3.361`). Main (`84b5b16`) and this build (`fbbd4c7`; the code after it takes out the relay
that was not kept and changes kbench, the unit tests and documents only), both executables run from one
folder, in turn in one rig job; every run wrote the same tokens in the same passes. ms a pass by the
positions its checking run had (on the GPU's clock: the layers up to their picks; the GPU idle until the
CPU's sums), at the word's load, two jobs, main first in the first and this build first in the second:

| positions (passes) | main | this build | this build | main |
|---|---|---|---|---|
| 1 (248) | 10.5 (5.83; 0.69) | 10.6 (5.84; 0.76) | 10.5 (5.84; 0.66) | 10.5 (5.85; 0.69) |
| 2 (125) | 14.1 (6.55; 1.17) | 14.4 (6.51; 1.36) | 14.0 (6.50; 1.08) | 14.1 (6.56; 1.10) |
| 3 (41) | 16.1 (7.70; 1.63) | 16.4 (7.49; 2.05) | 16.4 (7.49; 2.03) | 16.2 (7.69; 1.75) |
| 4 (9) | 17.8 (8.57; 1.05) | 17.3 (8.21; 0.92) | 17.3 (8.25; 0.93) | 18.0 (8.49; 1.34) |
| written, tok/s | 113.05 | 111.47 | 113.31 | 112.79 |
| read, tok/s | 1,029.17 | 1,026.04 | 1,024.60 | 1,025.51 |

On the GPU's clock the layers up to their picks took 0.21 ms less a pass of three positions in both jobs
(7.49 for 7.70 and 7.69), 0.36 and 0.24 less a pass of four, 0.04 and 0.06 less a pass of two, and a pass of
one as long (5.84 for 5.83 and 5.85): the relay's fewer barriers did not show on a step in the engine. The
passes did not follow: at the word's load the CPU's experts set a checking run's layers, and the GPU's wait
for their sums grew by what its part lost (a pass of three: 2.05 and 2.03 ms against 1.63 and 1.75), with
the CPU's experts that RAM holds at 3.08 and 3.01 ms a pass of three in this build's runs against 2.55 and
2.70 in main's. The written speed went with the order of the runs, not the build: the first run of each job
wrote faster (113.05 and 113.31 tok/s for 111.47 and 112.79).

At a full context's load (one job, main first; this build's final code, `2e83754`):

| positions (passes) | main | this build |
|---|---|---|
| 1 (256) | 12.1 (5.71; 2.27) | **12.0** (5.71; 2.23) |
| 2 (118) | 17.3 (6.36; 4.53) | **17.0** (6.31; 4.46) |
| 3 (41) | 20.9 (7.37; 6.82) | **20.5** (7.13; 6.92) |
| 4 (13) | 23.4 (8.24; 7.46) | **23.1** (7.95; 7.51) |
| written, tok/s | 94.38 | **95.38** |
| read, tok/s | 865.43 | 853.82 |

Here too the layers up to their picks lost 0.24 and 0.29 ms a pass of three and four positions, 0.05 of two,
nothing of one; the passes of two to four took 0.3 to 0.4 ms less, and the written speed was 1.1% higher
with this build in the second place of the job. The read moved with the place (the build's reading is
unchanged: a prompt's pieces of more than 8 positions, nearly all of a read, take neither change).

### A written pass's hand-off without its copies

Qwen4-35B-A3B's 4-bit-experts file with its head as the app serves it, as in the nineteenth and twentieth
passes. The question: what of a layer's hand-off between the GPU and the CPU can go, with every bit kept. Up
to now the GPU copied every position's h′ and picks from VRAM into RAM after the picks (two copies and their
barriers), set the CPU's event, and later waited for the CPU's event and copied the CPU's sum from RAM into
VRAM for the next layer's first kernel. The twentieth pass priced the first two copies at 0.159 ms of a
step's 40 layers on the GPU's clock. Two changes are kept; seven more forms were measured and are not kept.

**In short:**
- **Getting h′ and the picks into RAM costs the card some 4 to 5 us a layer however it is done**, and the
  cost moves to another column of the pass's account each time. Copied, as before: in the layers up to the
  picks. Written by the picks' kernel into memory the card caches: in the barrier that makes them visible to
  the CPU, which writes the card's cache back (the CPU sees its picks 4.4 to 5.0 us after the run's quickest
  layer, where it saw them 1.1 to 1.6 us after). Written into memory the card does not cache
  (`Gpu::host_word`): in the picks' kernel itself, which waits for its writes (2.3 us a layer for the picks
  alone, 5 with h′). So the copies' time did not come off whole.
- **Built: the picks write themselves, and h′ only where the CPU computes one of a position's picks, into
  the hand-off's memory in RAM** (`k::pick_host`, `Layer::hand`; `KEYHOLE_HAND=0`: the copies, as before).
  The memory is the kind the card caches (`Gpu::host_storage`); the event's barrier covers the kernels'
  writes (`Gpu::signal_cpu_written`). Where VRAM holds all eight of a position's picks, 25.6 of 40 layers a
  pass at the word's load, the CPU reads none of its h′ and none goes over the link. A run that records,
  keeps the router's scores or a trace has every h′ copied, as before.
- **Built: the CPU writes its sum straight into the next layer's input in VRAM** (`Qwen4::cpu_bar`, VRAM the
  CPU writes through the card's BAR, `Gpu::vram_mapped`; `KEYHOLE_JOIN=0`: into RAM, and the join copies it
  in, as before). The join is the event's wait alone, its barrier now for the kernels after it
  (`Gpu::wait_for_cpu_kernels`). Where the CPU has nothing to compute, the GPU waited 3.2 and 3.5 us a layer
  for its sum where it waited 4.3 (main) and 4.9 and 5.1 (with the first change alone).
- **The engine** (main `347f364` and this build, the same tokens in the same passes): at the word's load,
  main, this build, main in one job, written 115.78, **117.29**, 115.54 tok/s, a pass of one position 10.3,
  10.2, 10.4 ms, of two 13.7, 13.5, 13.7; at a full context's load, main, this build, main: written 95.47,
  **97.01**, 96.36 tok/s, a pass of one position 12.0, 11.9, 11.9 ms, of two 17.0, 16.7, 16.9 (in an earlier
  job with this build first and third, 97.99 and 95.99 against 93.53: the place in the job moved more than
  the build). On the GPU's clock at the word's load a pass of one position's layers up to their picks took 5.77 ms for
  5.83 and 5.84, their shared and VRAM experts 1.91 for 1.95. The read is unchanged (a prompt's pieces take
  neither change).
- **Not kept** (`docs/negative-results.md`): the hand-off's memory of the kind the card does not cache, with h′
  written by the picks' kernel, by hc_ffn_up's kernel, or only where the CPU needs it; every h′ copied by the
  picks' kernel, or written by hc_ffn_up's kernel, into cached memory; a barrier for the hand-off's buffer
  alone, and for cpu_in alone at the join. Each moved the copies' time and kept it, or was inside the spread.

### How it was measured

The round's like-for-like command, as in the nineteenth pass (`verdict.sh` in the scratch folder of the study:
`run` of the 4-bit-experts file with its head's 4-bit copy, 16 GB of RAM, `KEYHOLE_HALVES=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_TIMES=1`, following the kept drawn reply with `--follow`, 600
tokens after the 10,000-token session-like prompt; at a full context's load also `KEYHOLE_KV16=1 --ctx 262144
--vram-gb 3.361`), every executable run from one folder. The forms of the hand-off were built one at a time,
each run against the copies (`KEYHOLE_HAND=0`) by a variable in turn in one job, the same executable. The
per-layer numbers are the engine's hand-off account (`Times::hand_report`, us a layer, runs of one position):
up to the picks, the GPU's shared and VRAM experts, the GPU idle until the CPU's sum, and the way there (the
CPU seeing its picks, counted from the run's quickest layer).

### The engine

Main (`347f364`) and this build (`62683fa`; the code after it changes comments and documents only), both
executables run from one folder, in turn in one rig job a load (two at the full context's); every run wrote the same tokens in the same
passes. ms a pass by the positions its checking run had, all of it (on the GPU's clock: the layers up to their
picks; their shared and VRAM experts; the GPU idle until the CPU's sums):

| positions (passes) | word's load: main | this build | main |
|---|---|---|---|
| 1 (248) | 10.3 (5.83; 1.95; 0.53) | **10.2** (5.77; 1.91; 0.52) | 10.4 (5.84; 1.95; 0.55) |
| 2 (125) | 13.7 (6.51; 2.64; 0.86) | **13.5** (6.43; 2.60; 0.80) | 13.7 (6.50; 2.64; 0.87) |
| 3 (41) | 15.7 (7.48; 3.28; 1.39) | **15.4** (7.40; 3.19; 1.26) | 15.6 (7.46; 3.28; 1.39) |
| 4 (9) | 17.3 (8.25; 3.99; 1.00) | 17.3 (8.04; 3.91; 1.33) | 17.2 (8.24; 3.99; 0.96) |
| written, tok/s | 115.78 | **117.29** | 115.54 |
| read, tok/s | 1,028.95 | 1,028.67 | 1,029.07 |

| positions (passes) | full context's load: this build | main | this build |
|---|---|---|---|
| 1 (256) | **11.8** (5.69; 1.68; 2.11) | 12.2 (5.71; 1.72; 2.38) | **11.9** (5.69; 1.68; 2.20) |
| 2 (118) | **16.5** (6.28; 2.15; 4.13) | 17.6 (6.32; 2.19; 4.96) | **17.1** (6.27; 2.15; 4.31) |
| 3 (41) | **19.6** (7.09; 2.55; 6.27) | 20.9 (7.13; 2.58; 7.21) | **20.3** (7.08; 2.55; 6.50) |
| 4 (13) | **22.1** (7.83; 3.13; 6.80) | 22.8 (7.93; 3.16; 7.25) | **22.7** (7.86; 3.13; 6.95) |
| written, tok/s | **97.99** | 93.53 | **95.99** |
| read, tok/s | 915.15 | 915.30 | 901.84 |

| positions (passes) | full context's load, a later job: main | this build | main |
|---|---|---|---|
| 1 (256) | 12.0 (5.71; 1.72; 2.23) | **11.9** (5.69; 1.68; 2.19) | 11.9 (5.71; 1.72; 2.15) |
| 2 (118) | 17.0 (6.31; 2.19; 4.37) | **16.7** (6.28; 2.15; 4.25) | 16.9 (6.31; 2.19; 4.25) |
| 3 (41) | 20.1 (7.13; 2.58; 6.54) | **20.0** (7.09; 2.55; 6.56) | 20.1 (7.13; 2.58; 6.53) |
| 4 (13) | 24.3 (7.95; 3.15; 8.82) | **22.7** (7.93; 3.13; 7.23) | 22.6 (7.96; 3.15; 7.06) |
| written, tok/s | 95.47 | **97.01** | 96.36 |
| read, tok/s | 916.27 | 900.69 | 902.76 |

At the word's load a pass of one position took 0.1 to 0.2 ms less and the reply was written 1.3 to 1.5% faster,
this build in the middle of the job. At the full context's load the two jobs disagree by their places: with
main in the middle, this build wrote 2.6 to 4.8% faster; with this build in the middle, 0.7 to 1.6%, a pass of
one position 0 to 0.1 ms shorter and of two 0.2 to 0.3. The smaller is the one to go by: on the GPU's clock
the layers up to their picks and the experts are 0.02 to 0.04 ms shorter a pass, and the GPU's wait for the
CPU's sums moved with the run.

With the cache warm-up by the CPU's share as the app runs a 4-bit word (`KEYHOLE_WARM=share`, the same command
at the full context's load), main, this build, main in one job: written 102.63, **103.14**, 102.21 tok/s, a
pass of one position 11.1, 11.1, 11.2 ms (4.75, 4.69, 4.75 up to the picks), of three 19.3, 19.0, 19.2, of four
22.1, 21.6, 22.0.

Never waiting (`--no-wait 0`, as the app runs this model), at the word's load, this build, main, this build in
one job (the same command with `--no-wait 0`; each run 28, 119, 140 and 109 passes of one to four positions):
written 102.01, 100.46 and 99.42 tok/s (the third run read at 1,000.80 tok/s where the others read at 1,027);
a pass of one position 10.5, 10.8 and 10.6 ms (5.78, 5.83, 5.78 up to the picks; 1.88, 1.93, 1.87 the
experts; 0.70, 0.92, 0.76 idle), of four 17.3, 17.6 and 18.0.

### Priced again, not built

- **The CPU finding a step's picks from the router's logits**, the GPU's picks behind them: the logits and
  every h′ would have to be in RAM before the picks, so a second event a layer the CPU waits for, and every h′
  over the link. By the forms above such an event costs the CPU 3 to 3.5 us of the card's cache written back
  (cached memory) or the writing kernel 2 to 5 us (uncached), against the picks' 4.6 us it would take off the
  CPU's way.
- **The router's product and its picks in one dispatch**: some 1 to 2 us a layer; the picks take a workgroup
  of 256 threads, which the product's are not, and the last workgroup must see every other's sums.

### The barrier to the CPU for the hand-off's buffer alone

A buffer's barrier (`VkBufferMemoryBarrier` on the hand-off's memory) in place of the event's barrier for all
memory, measured and not kept: the CPU saw its picks as soon as with the copies (the way there 1.1 to 1.5 us),
but the GPU's experts took 2 to 2.5 us a layer longer (51.8 and 48.4 against 49.4 and 46.2 at the word's
load), as if the card waited for its cache's write-back before going on. At the word's load, A B A in one job:
116.04 and 116.08 tok/s written against 116.84, a pass of one position 10.3 ms against 10.2. At a full
context's load, the buffer's barrier first: 96.55 against 95.74, a pass of one position 11.9 against 12.0, of
two 16.8 against 17.2, the first place of a job. The same for the join's wait (a buffer's barrier on cpu_in
for the next layer's first kernel, all memory for the copies) at a full context's load: 95.45 against 95.74,
third against second. Neither was kept: what one load gains the other loses, inside the spread of a job's
places.

### Not done, not checked

- One job at the word's load against main and two at the full context's, whose places in the job moved the
  written speed by more than the build did.
- The comparisons of the forms and of `KEYHOLE_JOIN=0` are one job each, the form being compared not always
  in the same place; at the full context's load `KEYHOLE_JOIN=0` ran third.
- The forms were not timed without `KEYHOLE_TIMES`, whose stamps sit between the kernels and the barriers.
- Never waiting (`--no-wait 0`, as the app runs this model) was timed in one job at the word's load only
  (above), and no gate runs it; its picks take the same kernel.
- A card without VRAM the CPU writes, or a load whose rows are lent (`block`), keeps the join's copy; not
  timed.
- Flash-Next's speed was not timed (its gates ran).
- Why the CPU's experts took less time at the full context's load with the sum written into VRAM.

### The twenty-first pass: weights read into the card's cache beside the kernels that wait, and a layer's mixer and the rest in one compute pass

Qwen4-35B-A3B's 4-bit-experts file with its head as the app serves it, as in the passes before. The question:
what is left of a written pass's layers up to their picks above the time their bytes take, and what of it goes
with every bit kept. On main (`13057a4`) a pass of one position spent 5.74 and 5.75 ms there on the GPU's clock
(the like-for-like command, below), for some 3.6 ms of bytes at 540 GB/s. Two changes are kept, neither of which
changes a kernel's arithmetic; six more were measured and are not kept. No control was run.

**In short:**
- **Where the time above the bytes is** (`kbench kinds 10300`, ms of a step's 40 layers in the step against their
  bytes at 540 GB/s): the delta rule 0.562 (0.233), the four mixer products 0.933 (0.66), the indexer's five kernels
  0.333 (0.073), the attention's scores, classes and join 0.402, the router's product 0.272 (0.078) and its picks
  0.189, the two write-backs 0.207 (0.023), the linear layers' output product 0.590 (0.495). The large products run
  near the memory's rate (the linear layers' input 1.519 for 1.493).
- **A small product read cold waits on the memory.** Alone, its runs one after another, so that its weights were in
  the card's 64 MB cache from the round before, the router's 40 runs took 0.141 ms and the indexer's q and k
  projections' 10 runs 0.059; in the step, where every layer's weights come cold from VRAM, 0.272 and 0.154.
- **Built: weights read into the cache beside a kernel that waits** (`k::fetch`, qwen4.rs `fetches`;
  `KEYHOLE_FETCH=0`: none, as before). A kernel of 16 workgroups reads a buffer's words and writes nothing that a
  kernel reads. Dispatched right after a kernel that waits more than it reads, with a sink of its own, so that
  wgpu puts no barrier before it, it runs beside that kernel, and a product a few kernels on finds its weights in
  the cache. Five, by the trials below: the router's weights (1 MB) beside the write-back after the token mixer, in
  every layer; in the attention layers the indexer's projections (2.5 MiB) beside the attention mixer's down
  product, the attention's output product's first 2 MiB beside the indexer's choice and its next 4 MiB beside the
  attention by class; in the linear layers their output product's first 4 MiB beside the delta rule. A step and a
  short run have them; a prompt's pieces, whose products read each weight for many positions, do not.
- **Built: a layer's mixer and the rest up to its picks in one compute pass**, where the layer has the picks'
  hand-off and records nothing (encode.rs `one_pass`; `KEYHOLE_ONE_PASS=0`: two, as before). A dispatch in a pass
  of its own costs 4.06 us where one after another in a pass costs 1.13 (`kbench gaps`).
- **kbench** (`engine 10300 N 15`, ms up to the picks, as before and as built in turn, two pairs): a step 5.89 and
  5.87 to 5.64 and 5.64; a run of 2 6.63 and 6.62 to 6.40 and 6.40; of 3 7.74 and 7.75 to 7.54 and 7.54; of 4
  7.89 and 7.89 to 7.67 and 7.66. The shared and VRAM experts as they were (1.89 to 1.89 and 1.90).
- **The engine** (main and this build, the same tokens in the same passes): at the word's load a pass of one
  position's layers up to their picks took 5.74 and 5.75 ms to 5.44 and 5.45, of two 6.35 and 6.36 to 6.09, of
  three 7.28 and 7.29 to 7.06 and 7.07, of four 8.17 and 8.23 to 7.85; written 117.29 and 117.69 to 122.18 and
  119.89 tok/s. At a full context's load the layers up to their picks took 4.45 to 4.51 to 4.28 to 4.30 a pass of
  one position, and the written speed went with the place in the job: the CPU's experts set the pass there.
- **Not kept** (`docs/negative-results.md`): fetches of more bytes or with more workgroups; fetches of the mixers'
  products, the shared expert and the delta rule's state; the next layer's mixer read beside the VRAM experts; the
  shared expert's products beside the VRAM experts' with no barrier between them; the indexer's product before the
  attention's.

### How it was measured

kbench at Qwen4-35B-A3B's shapes with the engine's four copies of the recurrent state, at position 10,300; each
comparison in turn in one rig job. kbench builds a step as the engine has it, the fetches and the one pass
included (`KEYHOLE_FETCH=0 KEYHOLE_ONE_PASS=0`: as before); `KBENCH_FETCH` puts other fetches in their places for
the trials.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b KBENCH_COPIES=4 [KEYHOLE_FETCH=0] [KEYHOLE_ONE_PASS=0] $K engine 10300 N 15   # a run of N as qwen4.rs submits it
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_FETCH=PLACE:MIB[@W],... [KBENCH_FETCH_GROUPS=G] $K engine 10300 1 15
#   PLACE: the kernel a fetch goes beside (wb the write-back after the token mixer, md the attention mixer's down
#   product, delta, conv, sel the indexer's choice, sco the attention's scores, cls the attention by class, rt the
#   router, vx the VRAM experts' gate and up, which reads the next layer's mixer); W: which weights (model.rs `fetched`)
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_VRAM_ORDER=1|2|3 $K engine 10300 N 15   # the shared expert beside the VRAM experts
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_IDX_FIRST=1 $K engine 10300 1 15        # the indexer's product before the attention's
KBENCH_MODEL=35b KBENCH_COPIES=4 $K kinds 10300 ; $K gaps
```

The engine: the round's like-for-like command (`run` of the 4-bit-experts file with its head's 4-bit copy, 16 GB of
RAM, `KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1
KEYHOLE_WARM=share`, following the kept drawn reply of 600 tokens to the 10,000-token session-like prompt with
`--follow`; at a full context's load also `KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`), main `13057a4` and this
build from one folder, in turn in one rig job. Every run printed, against the kept run, the same most likely token
at 599 of 599 positions and KL 0.00e0.

### The shared expert beside the VRAM experts, and the indexer's product first

- **The shared expert's gate and up beside the VRAM experts' with no barrier between them** (`KBENCH_VRAM_ORDER`):
  a step's shared and VRAM experts 1.93 to 2.04 ms for 1.89, a run of 3's 2.60 to 2.67 for 2.54, whichever came
  first and wherever the shared expert's down went. Both read at the memory's rate, and side by side they share it.
- **The indexer's q and k product before the attention's, with no barrier between them** (`KBENCH_IDX_FIRST=1`),
  so that it runs beside the large product rather than after its last workgroups: 5.85 and 5.87 ms for 5.88 and
  5.86. Nothing, as after it (the nineteenth pass).

### The engine

At the word's load (5,457 experts in VRAM), main and this build in turn, two jobs; ms a pass by the positions its
checking run had (on the GPU's clock: the layers up to their picks; their shared and VRAM experts; the GPU idle
until the CPU's sums):

| positions (passes) | main | this build | main | this build |
|---|---|---|---|---|
| 1 (224) | 10.8 (5.75; 1.88; 1.07) | **10.3** (5.45; 1.89; 0.91) | 10.8 (5.74; 1.88; 1.03) | **10.5** (5.44; 1.89; 1.05) |
| 2 (128) | 14.0 (6.35; 2.55; 1.59) | **13.3** (6.09; 2.56; 1.31) | 14.0 (6.36; 2.56; 1.63) | **13.7** (6.09; 2.55; 1.62) |
| 3 (41) | 17.6 (7.29; 3.18; 1.76) | **16.9** (7.07; 3.17; 1.41) | 17.4 (7.28; 3.18; 1.88) | 17.6 (7.06; 3.17; 2.18) |
| 4 (9) | 18.5 (8.23; 3.76; 2.18) | 18.5 (7.85; 3.73; 2.26) | 18.3 (8.17; 3.76; 1.91) | **18.1** (7.85; 3.73; 2.22) |
| written, tok/s | 117.29 | **122.18** | 117.69 | **119.89** |
| read, tok/s | 989.17 | 992.17 | 1,026.15 | 1,027.62 |

In an earlier job the first build of this pass (the router's and the indexer's fetches and the one pass, without
the output product's) took a pass of one position's layers up to their picks from 5.75 and 5.74 ms to 5.60 and 5.60,
written 121.24 and 119.83 tok/s to 122.23 and 122.12. Each change alone, this build in one job (all on, then
`KEYHOLE_FETCH=0`, then `KEYHOLE_ONE_PASS=0`, then all on): up to the picks 5.45, 5.69, 5.49, 5.44 ms a pass of one
position; written 120.93, 120.86, 119.79, 122.11 tok/s. Of the 0.30 ms a pass of one position's layers lost, the GPU
waited longer for the CPU's sums in some runs: the CPU's experts that RAM holds took 1.07 to 1.17 ms a pass there.

At a full context's load (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`: 1,899 experts in VRAM), two jobs, this
build first in one and main first in the other:

| positions (passes) | this build | main | this build | main | this build | main |
|---|---|---|---|---|---|---|
| 1 (193) | 12.0 (4.30; 1.63; 3.51) | 11.6 (4.51; 1.63; 2.94) | 11.5 (4.29; 1.63; 3.12) | 12.0 (4.45; 1.63; 3.34) | 11.6 (4.28; 1.63; 3.16) | 12.1 (4.45; 1.63; 3.47) |
| 2 (163) | 16.9 (4.64; 2.05; 6.38) | 16.0 (4.75; 2.05; 5.39) | 16.4 (4.64; 2.05; 5.92) | 16.5 (4.73; 2.05; 5.86) | 16.7 (4.63; 2.05; 5.87) | 17.5 (4.74; 2.05; 6.82) |
| 3 (32) | 20.3 (5.55; 2.47; 8.25) | 20.2 (5.58; 2.50; 8.03) | 20.4 (5.55; 2.48; 8.26) | 21.1 (5.56; 2.50; 8.78) | 21.4 (5.54; 2.47; 8.73) | 20.8 (5.60; 2.50; 8.41) |
| written, tok/s | 102.50 | 107.03 | 105.58 | 103.43 | 103.86 | 100.17 |

There the cache warm-up already reads the next layer's weights while the GPU waits for the CPU's sums, and the
layers up to their picks lose 0.15 to 0.23 ms a pass of one position, 0.09 to 0.12 of two, 0.01 to 0.06 of three, and nothing of four (5 passes). The GPU
waits 2.9 to 3.5 ms a pass of one position for the CPU's experts (28.5 to 30.7 us an expert of RAM's, 12 to 23 us a
call, from run to run), and the written speed went with the run's place: the run in the middle of each job wrote
the fastest, main's in one and this build's in the other (this build 102.50, 105.58 and 103.86 tok/s, main 107.03,
103.43 and 100.17).

### The twenty-second pass: a short run's experts with its positions together, and unsloth's short rows by eight threads

Qwen4-35B-A3B with its head as the app runs it, on the file the app offers first (unsloth's UD-IQ4_XS) and on the
4-bit-experts file. With the head of 2026-12-07 most passes check four positions (557 of 898 on the code prompt), so the
question was the one of the passes before at one position and in runs of two to four: what of a written pass's layers on
the GPU is above the time their bytes take, and what of it goes with every bit kept. Two changes are kept, neither of
which changes a kernel's arithmetic; six more were measured and are not kept. Then, with up to 8 drafts a pass, runs of
five to eight positions were made to cost a position what shorter runs cost, and a run's recurrent state was held in two
copies, a refused draft's kept positions walked again. No control was run.

**In short:**
- **A short run's VRAM experts read an expert again for every position that picked it.** On the warm-up's routing of
  consecutive tokens (UD-IQ4_XS's experts, each run's read cold), a run of four has 32 pairs of a position and an expert a
  layer for 17.3 experts. Its gate and up took 62.6 us a layer and its down 36.6, where computing only each expert's first
  pair (wrong numbers) took 49.8 and 24.9 (`kbench kqruns`).
- **Built: a short run's gate and up with the run's positions together in the grid** (`k::together`,
  kquant_kernels::experts_in_together; `KEYHOLE_TOGETHER=0`: as before). The kernels' workgroups are taken (pick, position,
  rows) where they were (rows, pick, position), so that a block of rows' workgroups of every position and pick start
  together and positions that picked one expert ask for its rows at about the same time. Each workgroup computes what it
  computed. A run of four's gate and up 62.6 to 50.7 us a layer, of three 51.5 to 41.6, of two 39.5 to 34.4; a step's
  as before. Every file takes it: the K-quant kernels and the IQ4_NL and Q8_0 ones.
- **Built: a K-quant product of rows of fewer than 32 units by eight threads a row** (kquant_kernels::narrow_rows,
  `step_as`; `KEYHOLE_NARROW=0`: as before). UD-IQ4_XS's hc_attn_up and hc_ffn_up are Q6_K rows of 256 weights, eight
  units: PRODUCT's 32 threads a row left 24 idle in a step, and a short run's 4x4 shape 28 of 32 (`engine timing`: 218 GB/s
  in a step). By eight threads a row, a position a workgroup, a matrix took 6.49 to 5.18 us in a step, 10.96 to 7.12 in a
  run of four and 21.24 to 10.92 in a run of eight (`kbench kqnarrow`), every word the step kernel's.
- **The engine** (UD-IQ4_XS as the app starts it, the code prompt, 3,000 tokens of the most likely token with the head,
  both changes off and on in turn, two jobs): written 210.69, 209.50, 211.42 and 210.35 tok/s off, 218.09, 219.34, 220.06
  and 218.34 on, each pair writing the same tokens: 3.9 to 4.1% more. A pass of four positions on the GPU's clock: the layers
  up to their picks 7.84 to 7.88 ms to 7.61 to 7.62, the shared and VRAM experts 4.51 to 4.53 to 4.14; the pass 16.4 to
  16.6 ms to 15.8 to 15.9. On the 4-bit-experts file (the first change alone) a pass of four's experts 3.80 to 3.60 ms.
- **Not kept** (`docs/negative-results.md`): each expert a run picked read once by kernels that scan the run's picks
  (slower: a run of four's gate and up 77.4 us for 62.3); down with the positions together (nothing); down asking for all
  its picks at once (slower); the shared expert's gate and up before the picks (kbench: 0.07 to 0.11 ms off the GPU's
  part, the picks 0.15 ms later); a run of four's commands made ahead (`KEYHOLE_MADE_RUNS=4`: 211.60 and 212.93 tok/s for
  213.72 and 213.86); a short run's Q4_K down by eight threads a row (kbench 36.7 to 29.4 us a run of four, the engine's
  experts as they were).
- **Built: runs of 5 to 8 positions on the delta rule's relay, and K-quant runs of 5 and 6 in shapes of their own**
  (`KEYHOLE_RELAY_SHORT=0`, `KEYHOLE_FIVE_SIX=0`: as before). A run of five positions took 1 ms more than a run of four
  up to its picks, where a position of runs of two to four took 0.6 to 0.9: its delta rule took k::delta_runs and its
  attn_qkv_gate (Q5_K) the kernel of 8 positions. With `--draft 8`: the layers up to their picks a pass of five 8.37 to
  7.97 ms, of eight 9.96 to 9.47; written 199.36 and 201.65 tok/s to 202.45 and 202.31.
- **Built: a run's recurrent state in one copy, a refused draft's kept positions walked again, and the state in two
  copies** (k::delta_relay_once, k::delta_replay, qwen4/replay.rs; `KEYHOLE_REPLAY=0`: a copy a position, as before). With
  `--draft 8` the state was held in eight copies, 63 MB each; now two, and the experts take the rest: 6,297 experts in
  VRAM to 6,512 at the word's load, written 203.46 tok/s to 206.64; at a full context's load 127.29 to 133.48.

### How it was measured

kbench on the model's own files where the kernels are unsloth's (`kqruns`, `kqnarrow`, new), and at Qwen4-35B-A3B's shapes
with the engine's four copies of the recurrent state where they are the 4-bit-experts file's (`engine 10300 N 15`); each
comparison in turn in one rig job.

```
K=engine/target/release/kbench.exe
MUX=models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
$K kqruns $MUX $C4/warm-wiki-1200.bin 16 9      # layers 16 to 23's experts, 64 runs of consecutive tokens a length, read cold
$K kqnarrow $MUX 9                               # the file's K-quant products of rows of fewer than 32 units
KBENCH_MODEL=35b KBENCH_COPIES=1|4 $K engine 10300 4|2 15
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_SHARED=early $K engine 10300 1|4 15
$E timing $MUX $C4/warm-wiki-300.bin --at 3000 --vram-gb 9          # each kind of kernel alone, a step and (--batch 4) a run
```

The engine: `run` of UD-IQ4_XS as the app starts it (`KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share`, `--ctx 32768 --ram-gb 16 --head` the head's
4-bit copy, the warm-up of 1,200 tokens), the code prompt (`engine/fixtures/qwen-code-prompt.bin`), 3,000 tokens of the
most likely token, one executable with the switches off and on in turn. Every pair compared wrote the same tokens: the
text follows which experts VRAM holds at a near tie (`results/drafting.md`, "A hot set of another size moves a pick"), and in
one job two of the four runs wrote another text than the other two, so there each run is compared with the run of the
other setting that wrote its text.

### The positions together in the engine

The first change alone, off and on in turn in one job a file, the same tokens; ms a pass on the GPU's clock (up to the
picks; the shared and VRAM experts; the GPU idle until the CPU's sums):

| file, positions | off | on | off | on |
|---|---|---|---|---|
| UD-IQ4_XS, 2 | 6.21; 2.88; 0.68 | 6.23; **2.74**; 0.75 | 6.23; 2.89; 0.72 | 6.23; **2.74**; 0.84 |
| UD-IQ4_XS, 3 | 7.09; 3.67; 0.64 | 7.12; **3.36**; 0.69 | 7.08; 3.67; 0.67 | 7.10; **3.36**; 0.76 |
| UD-IQ4_XS, 4 | 7.79; 4.51; 0.42 | 7.83; **4.15**; 0.45 | 7.81; 4.51; 0.52 | 7.81; **4.15**; 0.59 |
| UD-IQ4_XS, written tok/s | 214.40 | 217.35 | 211.87 | 212.69 |
| 4-bit experts, 3 | 6.66; 3.11; 1.05 | 6.67; **2.97**; 1.21 | 6.65; 3.10; 1.35 | 6.67; **2.97**; 1.45 |
| 4-bit experts, 4 | 7.44; 3.80; 1.18 | 7.46; **3.60**; 1.30 | 7.44; 3.80; 1.50 | 7.44; **3.59**; 1.55 |
| 4-bit experts, written tok/s | 280.65 | 281.80 | 272.97 | 276.57 |

The experts' part of a pass of four is 0.36 ms shorter on UD-IQ4_XS and 0.20 on the 4-bit-experts file, whose IQ4_NL gate and
up already asked for a thread's whole walk at once; some of it goes to the wait for the CPU's sums, longest on the
4-bit-experts file, where with this head 289 of 588 passes check five to eight positions (5.10 tokens a pass).

### Not kept

- **Each expert a run picked read once, by kernels that scan the run's picks.** Gate and up: the workgroup whose expert an
  earlier position picked does nothing, the others compute the expert for every later position that picked it, the
  weights asked for once and each position's fused multiply-adds in its own chain. Down: the first workgroup of a block of
  rows takes every position, the run's experts listed in workgroup memory and dealt to its quarters, each position's sum
  over its picks in their order at the end. Every word the same (kqruns). A run of four: gate and up 77.4 us for 62.3,
  down 62.5 (a row a workgroup) and 89.6 (two) for 34.4; a step: gate and up 36.3 for 24.6. With the scan one pick at a
  time down took 225 to 255; with scalar loads and no barriers gate and up took 84.5. The gate and up kernel's
  workgroups take one row each and live some 2 us, and the scan's loads and barriers lengthened every one of them more
  than the reads they saved. Taken out; the positions together come to the bound with no scan.
- **Down with the positions together**: above.
- **Down asking for all its picks' weights before it uses any** (`experts_out` with the guard on a pick past the
  position's n taken off, that pick reading pick n - 1's weights, its loops to four picks a half where they went to six):
  the same bits, a step 14.0 us for 11.7, a run of four 39.9 for 36.7.
- **The shared expert's gate and up before the picks** (`KBENCH_SHARED=early`: right after the router's product, with no
  barrier between them; the picks wait for both): a step's layers up to their picks 5.78 and 5.78 ms for 5.63 and 5.64, its
  shared and VRAM experts 1.69 and 1.69 for 1.91 and 1.92; a run of four 7.83 for 7.67 and 2.14 for 2.41. The GPU's part of
  a pass 0.07 to 0.11 ms shorter and the CPU's picks some 0.15 ms later, which the layers where the CPU computes three
  experts or more pay again as a wait. Not built in the engine.
- **A run of four's commands made ahead** (`KEYHOLE_MADE_RUNS=4` against 3, the engine as above, one job): a pass of four's
  layers up to their picks 7.52 and 7.53 ms for 7.81 and 7.83 (the five later submissions' gaps gone), but the GPU idle
  until the CPU's sums 0.69 and 0.62 for 0.44 and 0.45, the run's first submission 0.27 ms after its start for 0.13, the
  pass 16.4 and 16.3 ms for 16.2 and 16.2; written 211.60 and 212.93 tok/s for 213.72 and 213.86.

### Not done, not checked (the twenty-second pass)

- kqruns's routing is the warm-up's (an article of Wikipedia), where a run of four has 19.1 experts a layer on average
  over all layers and 17.3 at layers 16 to 23; the engine's code prompt was not counted.
- The drawn text, a served session, never waiting (`--no-wait 0`) and a full context's load were not timed with either
  change; nor UD-Q4_K_M's, UD-Q5_K_M's and the XL files' speeds, nor Flash-Next's (its gate and up take the first change;
  its gate ran).
- Why down's workgroups do not wait on the experts' bytes was not looked into further than the trials above.
- The narrow shape for a batch's pieces (prompts) was not tried.
- The state in two copies on Flash-Next, in a served session and with the other files; the app's own full context; the
  replay's own time on the GPU's clock.
- Q8_0 products of runs of 5 to 8 positions were left as the ninth pass made them.
- A run of four's commands made ahead (not kept, above): its GPU side is real, the layers up to their picks 0.3 ms
  shorter a pass of four, but the GPU waited 0.2 ms more for the CPU's sums and the run's first submission came 0.14 ms
  later. For it to pay, the remake of a run of four's commands would have to come off the path of the CPU's part, where
  it now delays the first submission and the CPU's experts behind it; that lies between a pass's output and the next
  submission, and was not tried here.

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### What holds today

As of release 0.1.8 (2026-12-11), following [../../docs/benchmarks.md](../../docs/benchmarks.md); the table after this section gives each section's
standing, and a number not of release 0.1.8 names its build or date. **The model:** 40 layers of 256 experts, 8 of them
a token, 35 billion weights; block 40 is the drafting layer, which the engine reads from the head's own file.

**The files and their gates** (`verify ... --vram-gb 9 --still`, every pick the lab's; [The gate](exactness-history.md#the-gate-2)): the 8-bit
file `c01cb1a95f03ab1d` (its head's cache `eed15236e4922751`, the budget of 8 `ab9d8fa397960c8b`, the engine's reply
`46df262d3e0cafc5`); the 4-bit-experts file made on this PC (its routed experts in IQ4_NL) `7b1ae35bde8da98a`, with
experts moving `8186ed5c33755dce`; unsloth's UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS
`ccedd55e2892fec9`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d`
([../files.md](../files.md#unsloths-gguf-files-of-qwen4-35b-a3b-on-the-engine-the-gate-the-distance-from-the-8-bit-file-the-speeds)). The uncensored copy of the 4-bit-experts file has no gate hash in this record.

**The speeds that stand**, release 0.1.8, the most likely token, a context of 32,768, each file as the app starts it
([../../docs/benchmarks.md](../../docs/benchmarks.md), [vs-llamacpp-history.md](vs-llamacpp-history.md#keyhole-018-three-of-unsloths-files-2026-12-11)):
- The code prompt's reply of 3,000 tokens: UD-IQ4_XS 249.40 and 249.32 tok/s (250.41 by the release's own build),
  UD-Q4_K_XL 244.56, UD-Q6_K_XL 188.15; llama.cpp (b12977) 45.5 on UD-IQ4_XS. This record's last section, one run:
  251.20 tok/s, 711 passes of 16.8 ms, 4.22 tokens a pass, VRAM serving 96.5% of the picks; 111.82 without the head.
- Reads, the same three files: 1,200 tokens in pieces of 300 at 818.39, 865.48 and 788.45 tok/s; 100,000 tokens at a
  context of 131,072 at 1,276.57, 1,230.12 and 1,158.04.
- Drawn text keeps fewer drafts: 142 to 174 tok/s, 1.8 to 2.2 tokens a pass, on the 4-bit-experts file ([../../docs/benchmarks.md](../../docs/benchmarks.md)).
  That file and the 8-bit file were not measured on 0.1.8; the 8-bit file's exact word, drawn on the code reply on
  2026-12-11: 98.89 tok/s, and 104.65 with `KEYHOLE_REJECT=1` (two texts).

**The launch settings** of the app and `chat.sh` ("4 to 6 bits" is ../../docs/benchmarks.md's; sections of 2026-12-08 say 4 or 5):

| setting | files | measured | section |
|---|---|---|---|
| `KEYHOLE_BAR=0`, the experts' VRAM not mapped for the CPU | all | 72.90 tok/s for 52.68 mapped | [VRAM the CPU writes](#vram-the-cpu-writes) |
| the head's list of 65,536 tokens; a checking run in one piece (`KEYHOLE_HALVES=0`) | all; 4 to 6 bits | 120.30 tok/s for 110.81; 98.46 for 94.36 | [The experts in 4 bits](#the-experts-in-4-bits-and-what-a-pass-needs-98-to-120-toks-2026-12-04) |
| `KEYHOLE_WARM=64`, the 8-bit head, three drafts a pass, 24 GB of RAM | 8 bits | 77.28 tok/s for 66.54 | the same |
| `KEYHOLE_WARM=share`, the cache warm-up by the CPU's share | 4 to 6 bits | 4.4 and 5.5% at a full context's load | [The cache warm-up](../writing.md#the-cache-warm-up-where-vram-holds-few-experts-5-more-written-at-a-full-contexts-load-2026-12-07) |
| `--draft 8`, past the third draft at 0.9 (`KEYHOLE_DEEP`) | 4 to 6 bits | 220.48 and 216.86 tok/s for 211.45 and 212.39 | [Deeper drafts](../drafting.md#deeper-drafts-with-the-head-of-2026-12-07-up-to-8-a-pass-where-the-head-is-sure-2026-12-08) |
| the first three drafts from 0.5 (`KEYHOLE_SURE`, `KEYHOLE_SURE_DRAWN`) | 4 to 6 bits | 165.2 tok/s for 158.8, the same text | [The head's floor](../drafting.md#the-heads-floor-on-the-files-vram-and-ram-hold-05-2026-12-09) |
| `KEYHOLE_FEW=1`, only the logits a pick needs into RAM | 4 to 6 bits | 194.39 tok/s for 189.57 drawn | [The logits a pick needs](../writing.md#the-logits-a-pick-needs-sent-into-ram-alone-2026-12-08-night) |
| `KEYHOLE_REJECT=1`, drafts kept by rejection sampling where the text is drawn (since 2026-12-11) | exact, with the head | some 2.5% on the same passes | [built](../drafting.md#the-heads-drafts-kept-by-rejection-sampling-built-some-25-on-the-same-passes-inside-the-spread-of-direct-runs-2026-12-10) |
| `KEYHOLE_KV16=1` past a context of 131,072 | all | 95.2% the same most likely token, KL 8.31e-3 | [16-bit keys](../long-context.md#16-bit-keys-and-values-at-120000-positions-952-the-same-most-likely-token-kl-83e-3-2026-12-05) |
| `KEYHOLE_KVRAM=1` past 131,072, old positions' keys in RAM | exact | in [../long-context.md](../long-context.md#old-positions-keys-and-values-in-ram-how-the-indexers-choices-repeat-and-a-design-2026-12-05) | |

What the other sections built is on in the engine unless the section says otherwise, with the switch named there.

**The drafting head**: unsloth's release of 2026-12-07 (revision `252c8a4`) and its 4-bit copy, 13.8% more written on a
drawn chat reply than the release before; on the code reply at 0.1.8, 2,289 of its 2,796 drafts kept. Trained on the
model's own replies it kept under a point more (77.99% for 77.14%) and wrote no faster; the app keeps the stock head.

**A long context's cost.** Before the old keys went to RAM, a session at 262,144 (2026-12-05) wrote 130.60 tok/s at
prompts under 16k and 115.22 from 100k, and a full context left the 4-bit-experts file 1,899 experts in VRAM. With them
in RAM, two sessions at 262,144 wrote 168 to 175 tok/s on that file and 127 to 130 on UD-Q6_K_XL from 132,000 to
255,000 tokens ([../../docs/benchmarks.md](../../docs/benchmarks.md)). A request is rendered before its read: 79 ms at 250,000 tokens, 5 with tokens kept.

**Measured and not built** (also in [docs/negative-results.md](../../docs/negative-results.md), "Several tokens a pass"):
- The draw's number as the draft: where the head drafts nothing its most likely is written at 12.1%; 32% breaks even.
- The draw's number in the drafting rule: about 0.6%. A head trained on the model's replies: +0.7%, inside the spread.
- The matrix units on runs of 1 to 8 positions: 714 us for the engine's 121 on a product of 12352 x 2048.
- A written run's experts each read once: under 1% of the reply. A pass past 8 positions: 0.5 to 2.2%.

**Overtaken** (the later section holds):
- "Speeds" (the 8-bit file, 71.6 to 72.4 tok/s on code) and "The experts in 4 bits" (120.30 on code; a fault in its
  drawn runs, which it records): by "After the ninth kernel pass" (103.73 and 129.86); the 4-bit file and settings hold.
- "A session on the 4-bit word" (deeper drafts did not pay, 121.87 at three): by "Deeper drafts with the head of
  2026-12-07"; the 0.7 and 0.8 floors there and in "The drafting head of 2026-12-07": by "The head's floor" (0.5).
- The rounds, each by the next on a kept drawn reply: "A round on reading and writing" (107.51 written), "A second
  round" (109.81), "A fourth round" (114.73), "Weights read into the card's cache" (122.18).
- "Not checked" of 2026-12-04 (no session, no long context): by "What a long context costs a token".
- "...rejection sampling: a few points" (not built): by "..., built"; "The scratch's experts from RAM without the
  CPU's packing" (taken at the load): by "The scratch's RAM taken when a read first needs it" (on by default).

**Not checked** ([../../docs/benchmarks.md](../../docs/benchmarks.md), the latest sections): on 0.1.8 drawn text, the other files, a served session, a second
run; rejection sampling when never waiting; answers on tasks; the gates at a long context; the uncensored copy's quality.

### The sections, by date

A row a section, in the file's order. "Holds": its result stands as the engine runs today. "Overtaken": a later
section replaced its numbers. "Negative": measured and not built. "History": of an earlier build or setting, with no
later section of the same measure.

| date | section | result | standing |
|---|---|---|---|
| 2026-12-04 | [The files the gate reads](../exactness.md#the-files-the-gate-reads) | the lab's 32-bit check files; a pass of 46 tokens in 17 s | holds |
| 2026-12-04 | [The gate](exactness-history.md#the-gate-2) | the 8-bit file exact: all 1,840 picks the lab's, `c01cb1a95f03ab1d` | holds |
| 2026-12-04 | [Speeds](#speeds) | the 8-bit file, exact, 71.6 to 72.4 tok/s on code | overtaken by "After the ninth kernel pass" |
| 2026-12-04 | [VRAM the CPU writes](#vram-the-cpu-writes) | mapped VRAM experts 52.68 tok/s, not mapped 72.90 | holds (`KEYHOLE_BAR=0`) |
| 2026-12-04 | [Two sessions in the app, exact mode: 75.5 and 67.4 tok/s (2026-12-04)](#two-sessions-in-the-app-exact-mode-755-and-674-toks-2026-12-04) | two sessions of the 8-bit word, 75.53 and 67.35 tok/s | history |
| 2026-12-04 | [The experts in 4 bits, and what a pass needs: 98 to 120 tok/s (2026-12-04)](#the-experts-in-4-bits-and-what-a-pass-needs-98-to-120-toks-2026-12-04) | the 4-bit-experts file and its settings, 120.30 tok/s on code | file, gate and settings hold; speeds overtaken by "After the ninth kernel pass" |
| 2026-12-04 | [A session on the 4-bit word: 115.8 tok/s (2026-12-04)](drafting-history.md#a-session-on-the-4-bit-word-1158-toks-2026-12-04) | 115.84 tok/s; deeper drafts did not pay (121.87 at three) | overtaken by "Deeper drafts with the head of 2026-12-07" |
| 2026-12-04 | [After the ninth kernel pass and drafts copied from the context: 7.70 ms a token on code (2026-12-04)](#after-the-ninth-kernel-pass-and-drafts-copied-from-the-context-770-ms-a-token-on-code-2026-12-04) | 129.86 tok/s on code; 267.94 on a file written again | copied drafts hold; speeds overtaken by "A round on reading and writing" |
| 2026-12-04 | [On llama.cpp](vs-llamacpp-history.md#on-llamacpp) | llama.cpp b12977 on the 8-bit file, 13.8 tok/s, 19.0 with the head | history ([../vs-llamacpp.md](../vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23)) |
| 2026-12-04 | [Not checked](#not-checked) | sessions, a long context and answers not run | overtaken by "What a long context costs a token"; answers still not checked |
| 2026-12-04 | [A LoRA adapter on the 4-bit-experts file (2026-12-04)](../files.md#a-lora-adapter-on-the-4-bit-experts-file-2026-12-04) | rank 3, merged in 0.2 s, 132.58 tok/s | holds (one run) |
| 2026-12-04 | [An uncensored copy in the 4-bit-experts layout: 138.5 and 139.9 tok/s (2026-12-04)](../files.md#an-uncensored-copy-in-the-4-bit-experts-layout-1385-and-1399-toks-2026-12-04) | the same cost a token as the stock file (129.37 tok/s on another text) | holds |
| 2026-12-05 | [16-bit keys and values at 120,000 positions: 95.2% the same most likely token, KL 8.3e-3 (2026-12-05)](../long-context.md#16-bit-keys-and-values-at-120000-positions-952-the-same-most-likely-token-kl-83e-3-2026-12-05) | KL 8.31e-3; written 89.47 tok/s for 80.06 | holds (`KEYHOLE_KV16=1`) |
| 2026-12-05 | [What a long context costs a token: the experts the keys push out of VRAM (2026-12-05)](long-context-history.md#what-a-long-context-costs-a-token-the-experts-the-keys-push-out-of-vram-2026-12-05) | 130.60 tok/s under 16k, 115.22 from 100k | history: the exact words now hold old keys in RAM ([../long-context.md](../long-context.md#old-positions-keys-and-values-in-ram-how-the-indexers-choices-repeat-and-a-design-2026-12-05)) |
| 2026-12-06 | [A round on reading and writing: 848 tok/s read, 5% more written, like for like (2026-12-06)](#a-round-on-reading-and-writing-848-toks-read-5-more-written-like-for-like-2026-12-06) | 848.05 tok/s read, 107.51 written | overtaken by "A second round on reading and writing" |
| 2026-12-06 | [The moves that arrive late (2026-12-06)](../writing.md#the-moves-that-arrive-late-2026-12-06) | 8 moves a step, late: 112.90 tok/s for 107.84 | holds |
| 2026-12-06 | [A checking run's commands made ahead, and the logits no longer held up (2026-12-06)](#a-checking-runs-commands-made-ahead-and-the-logits-no-longer-held-up-2026-12-06) | 111.00 and 108.05 tok/s for 108.04 | holds |
| 2026-12-06, evening | [The head's drafts against the sampler's draws: the head is the limit (2026-12-06, evening)](drafting-history.md#the-heads-drafts-against-the-samplers-draws-the-head-is-the-limit-2026-12-06-evening) | undrafted steps: the head's most likely written at 12.1% | negative |
| 2026-12-06, night | [What a drawn pass spends around its layers: three fixed costs down (2026-12-06, night)](../writing.md#what-a-drawn-pass-spends-around-its-layers-three-fixed-costs-down-2026-12-06-night) | the guess drawn: 106.14 tok/s for 104.24 | holds |
| 2026-12-06 | [A prompt's moves off the read's critical path (2026-12-06)](../reading.md#a-prompts-moves-off-the-reads-critical-path-2026-12-06) | a read's pairs 0.1 to 3.2 ms a layer shorter, about 1% | holds |
| 2026-12-06 | [What the moves cost a written pass, and a cheaper planning (2026-12-06)](../writing.md#what-the-moves-cost-a-written-pass-and-a-cheaper-planning-2026-12-06) | read 993.70 tok/s for 976.99 | holds |
| 2026-12-06, night | [What a served request costs before its read: 79 ms at 250,000 tokens, 5 with the last render's tokens kept (2026-12-06, night)](../clients.md#what-a-served-request-costs-before-its-read-79-ms-at-250000-tokens-5-with-the-last-renders-tokens-kept-2026-12-06-night) | a turn more rendered in 6.4 ms for 101.2 from nothing | holds |
| 2026-12-06, night | [A second round on reading and writing: 1,029 tok/s read, 2% more written, like for like (2026-12-06, night)](reading-history.md#a-second-round-on-reading-and-writing-1029-toks-read-2-more-written-like-for-like-2026-12-06-night) | 1,028.95 tok/s read, 109.81 written | overtaken by "A fourth round on reading and writing" |
| 2026-12-07 | [A served session's account of its runs, reply by reply (2026-12-07)](../clients.md#a-served-sessions-account-of-its-runs-reply-by-reply-2026-12-07) | no line a draft step: a log of 160,240 bytes for 364,678 | holds |
| 2026-12-07 | [A pass's CPU side between two runs: the clock's places, the logits under an event, the n-gram rows read ahead (2026-12-07)](../writing.md#a-passs-cpu-side-between-two-runs-the-clocks-places-the-logits-under-an-event-the-n-gram-rows-read-ahead-2026-12-07) | a pass of one position 0.22 to 0.29 ms shorter | holds |
| 2026-12-07 | [A lone piece of a prompt as its halves, the card kept busy while it waits, and a request's pictures known by their text (2026-12-07)](../reading.md#a-lone-piece-of-a-prompt-as-its-halves-the-card-kept-busy-while-it-waits-and-a-requests-pictures-known-by-their-text-2026-12-07) | a lone piece of 757: 30.4 ms a layer for 42.5 | holds |
| 2026-12-07 | [The cache warm-up where VRAM holds few experts: 5% more written at a full context's load (2026-12-07)](../writing.md#the-cache-warm-up-where-vram-holds-few-experts-5-more-written-at-a-full-contexts-load-2026-12-07) | 4.4 and 5.5% more written at a full context's load | holds (`KEYHOLE_WARM=share`) |
| 2026-12-07 | [The scratch's experts from RAM without the CPU's packing (2026-12-07)](reading-history.md#the-scratchs-experts-from-ram-without-the-cpus-packing-2026-12-07) | read 927.16 tok/s for 861.73, the RAM taken at the load | overtaken by "The scratch's RAM taken when a read first needs it" |
| 2026-12-07, morning | [A fourth round on reading and writing: 10.6% more written at a full context's load, like for like (2026-12-07, morning)](#a-fourth-round-on-reading-and-writing-106-more-written-at-a-full-contexts-load-like-for-like-2026-12-07-morning) | 114.73 tok/s written, 102.21 at a full context's load | overtaken by "Weights read into the card's cache beside the kernels that wait" |
| 2026-12-07 | [The scratch's RAM taken when a read first needs it (2026-12-07)](../reading.md#the-scratchs-ram-taken-when-a-read-first-needs-it-2026-12-07) | on by default: read 908.86 tok/s for 890.97 | holds |
| 2026-12-08 | [The drafting head of 2026-12-07: 7 to 14% more written where the text is drawn (2026-12-08)](../drafting.md#the-drafting-head-of-2026-12-07-7-to-14-more-written-where-the-text-is-drawn-2026-12-08) | 147.26 tok/s on the chat for 129.85 | holds; its floor overtaken by "The head's floor" |
| 2026-12-08 | [Weights read into the card's cache beside the kernels that wait: 5% off the layers up to their picks (2026-12-08)](../writing.md#weights-read-into-the-cards-cache-beside-the-kernels-that-wait-5-off-the-layers-up-to-their-picks-2026-12-08) | the layers up to their picks 5.2% shorter; 122.18 tok/s for 117.29 | holds |
| 2026-12-08 | [A short run's experts with its positions together, and UD-IQ4_XS's short rows by eight threads: 4% more written (2026-12-08)](../writing.md#a-short-runs-experts-with-its-positions-together-and-ud-iq4_xss-short-rows-by-eight-threads-4-more-written-2026-12-08) | 3.9 to 4.1% more written on UD-IQ4_XS | holds |
| 2026-12-08 | [Deeper drafts with the head of 2026-12-07: up to 8 a pass where the head is sure (2026-12-08)](../drafting.md#deeper-drafts-with-the-head-of-2026-12-07-up-to-8-a-pass-where-the-head-is-sure-2026-12-08) | 220.48 and 216.86 tok/s for 211.45 and 212.39 | holds (`--draft 8`); its 0.7 floor overtaken by "The head's floor" |
| 2026-12-08 | [Deep passes as cheap a position as short ones, and the recurrent state in two copies (2026-12-08)](../writing.md#deep-passes-as-cheap-a-position-as-short-ones-and-the-recurrent-state-in-two-copies-2026-12-08) | 6,512 experts in VRAM for 6,297; 206.64 tok/s for 203.46 | holds |
| 2026-12-08 | [A pass's draft steps in a chain on the GPU, and the turnaround between two passes (2026-12-08)](../drafting.md#a-passs-draft-steps-in-a-chain-on-the-gpu-and-the-turnaround-between-two-passes-2026-12-08) | 212.01 and 211.23 tok/s for 210.75 and 210.15 | holds |
| 2026-12-08, night | [The logits a pick needs sent into RAM alone (2026-12-08, night)](../writing.md#the-logits-a-pick-needs-sent-into-ram-alone-2026-12-08-night) | drawn, 194.39 tok/s for 189.57 | holds (`KEYHOLE_FEW=1`) |
| 2026-12-08, night | [A pass's n-gram rows read ahead draft by draft (2026-12-08, night)](../writing.md#a-passs-n-gram-rows-read-ahead-draft-by-draft-2026-12-08-night) | 236.32 tok/s for 234.36 | holds |
| 2026-12-09 | [The head's floor on the files VRAM and RAM hold: 0.5 (2026-12-09)](../drafting.md#the-heads-floor-on-the-files-vram-and-ram-hold-05-2026-12-09) | 165.2 tok/s for 158.8 on one drawn text | holds |
| 2026-12-09 | [The head's drafts kept by rejection sampling: a few points, where the head is unsure (2026-12-09, not built)](drafting-history.md#the-heads-drafts-kept-by-rejection-sampling-a-few-points-where-the-head-is-unsure-2026-12-09-not-built) | kept 67.8% for 63.0% on average | overtaken by "The head's drafts kept by rejection sampling, built" |
| 2026-12-10 | [The draw's number in the drafting rule: about 0.6%, not built (2026-12-10)](drafting-history.md#the-draws-number-in-the-drafting-rule-about-06-not-built-2026-12-10) | about 0.6% | negative |
| 2026-12-10 | [What a pass's further positions cost, and the matrix units on short runs: 6 times slower (2026-12-10)](#what-a-passs-further-positions-cost-and-the-matrix-units-on-short-runs-6-times-slower-2026-12-10) | 714 us for 121 on 12352 x 2048 | negative |
| 2026-12-10 | [The drafting head trained on the model's own replies: drafts kept a point more, no faster (2026-12-10)](drafting-history.md#the-drafting-head-trained-on-the-models-own-replies-drafts-kept-a-point-more-no-faster-2026-12-10) | +0.7% on average, inside one run's spread | negative |
| 2026-12-10 | [The head's drafts kept by rejection sampling, built: some 2.5% on the same passes, inside the spread of direct runs (2026-12-10)](../drafting.md#the-heads-drafts-kept-by-rejection-sampling-built-some-25-on-the-same-passes-inside-the-spread-of-direct-runs-2026-12-10) | some 2.5% on the same passes | holds (`KEYHOLE_REJECT=1` in the exact words since 2026-12-11) |
| 2026-12-11 | [A written run's experts each read once: down follows its pairs, gate and up gain from six positions (2026-12-11, not built)](#a-written-runs-experts-each-read-once-down-follows-its-pairs-gate-and-up-gain-from-six-positions-2026-12-11-not-built) | under 1% of the reply | negative |
| 2026-12-11 | [A pass past 8 positions: a capped pass would keep under 2 further drafts (2026-12-11, not built)](drafting-history.md#a-pass-past-8-positions-a-capped-pass-would-keep-under-2-further-drafts-2026-12-11-not-built) | 0.5 to 2.2% of the reply | negative |
| 2026-12-11 | [Where a written pass's time goes on release 0.1.8 (2026-12-11)](#where-a-written-passs-time-goes-on-release-018-2026-12-11) | 251.20 tok/s, 4.22 tokens a pass | holds |
| 2026-12-11 | [The DFlash 2 draft model of 2026-12-09 against the drafting head: fewer tokens a pass at every depth (2026-12-11, not built)](drafting-history.md#the-dflash-2-draft-model-of-2026-12-09-against-the-drafting-head-fewer-tokens-a-pass-at-every-depth-2026-12-11-not-built) | 3.21 tokens a pass on code for the head's 4.15 | negative |
| 2026-12-11 | [The experts' VRAM buffers mapped again, on UD-IQ4_XS: the slowdown is gone, and they gain nothing (2026-12-11)](#the-experts-vram-buffers-mapped-again-on-ud-iq4_xs-the-slowdown-is-gone-and-they-gain-nothing-2026-12-11) | 246.24 and 240.28 tok/s mapped, 246.67 and 247.64 not | negative |
| 2026-12-13 | [The GPU's share of a written pass's RAM experts, priced: some 4.6% of the writing at a long context (2026-12-13, not built)](#the-gpus-share-of-a-written-passs-ram-experts-priced-some-46-of-the-writing-at-a-long-context-2026-12-13-not-built) | 4.6% of a real session's writing, priced; a fetch of 1 to 4 experts 147 to 454 us | priced; built after it and taken out: no gain on the same text |
| 2026-12-13 | [A call of the CPU's experts: its wake-ups shared, a task a thread, nothing allocated (2026-12-13)](../writing.md#a-call-of-the-cpus-experts-its-wake-ups-shared-a-task-a-thread-nothing-allocated-2026-12-13) | UD-Q5_K_M 199.76 and 201.85 tok/s for 188.45 and 193.00 | holds |
| 2026-12-13 | [The GPU's share of a written pass's RAM experts, built: no gain on the same text (2026-12-13)](#the-gpus-share-of-a-written-passs-ram-experts-built-no-gain-on-the-same-text-2026-12-13) | the same 1,100 tokens 182.27 and 185.81 tok/s with it, 182.24 and 187.20 without | negative |
| 2026-12-15 | [The drafting head's list with the tokens the context holds (`KEYHOLE_HEAD_SEEN`, 2026-12-15, off unless set)](../drafting.md#the-drafting-heads-list-with-the-tokens-the-context-holds-keyhole_head_seen-2026-12-15-off-unless-set) | 1.0 to 1.5% more written on one text written again, 1.6 to 2.9% deep in a long session | holds, off unless set |
| 2026-12-22 | [A written pass, on the CPU, on the GPU and in the app's window (2026-12-22)](../writing.md#a-written-pass-on-the-cpu-on-the-gpu-and-in-the-apps-window-2026-12-22) | drawn replies served at 199.19 tok/s for 184.19; the layers of a pass of four up to their picks 5.76 ms for 6.23; a pass's commands recorded once, 2.4 to 2.6%; the app's Measure without that 282.3 for 257.3 and 261.6 | holds, but for the recorded commands: off, they had the GPU reset in long chats |
| 2026-12-22 | [A long run's commands, the moves' gaps and a draft step without its checks (2026-12-22)](../writing.md#a-long-runs-commands-the-moves-gaps-and-a-draft-step-without-its-checks-2026-12-22) | 113,000 tokens deep 301.4 and 300.1 tok/s for release 0.1.24's 289.4, as many tokens a pass, the same bits | holds |

### Speeds

`$E run` writes 250 tokens after a prompt, the most likely each time, as chat.sh's words start the
engine: a context of 32,768, 24 GB of RAM for experts, 1.2 GB of VRAM left to other programs, and the
experts' VRAM buffers not mapped for the CPU (`KEYHOLE_BAR=0`, next section):

```
KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_TIMES=1 $E run $MQ4 $C4/warm-wiki-1200.bin PROMPT --tokens 250 --ctx 32768 --ram-gb 24 [--no-wait 0] [--head $HEAD4]
```

The code reply three rounds, the four modes in turn (the second round in the other order); the
prose reply two:

| mode | the code reply (`$F/qwen-code-prompt.bin`, 1,354 tokens) | the prose reply (`$F/qwen-ref-prose-tokens.bin`, 46) |
|---|---|---|
| exact | 71.6, 72.4, 71.9 tok/s | 67.6, 69.5 |
| exact, with the head | 80.2, 80.3, 77.8 (2.14 tokens a pass, 133 of 146 drafts kept) | 70.3, 72.5 (2.00 a pass) |
| never waiting (`--no-wait 0`) | 73.8, 73.0, 72.8 | 73.8, 74.1 |
| never waiting, with the head | 77.0, 76.9, 73.1 (2.55 tokens a pass, 152 of 209 to 217 kept) | 73.9, 74.4 (2.36 a pass) |

The code prompt was read at 387 to 452 tok/s. At the load VRAM held 3,225 experts without the head
and 2,680 with it, RAM 7,154: 9,834 to 10,379 of the 10,240, so a written token read 0.0 to 0.7
experts a token from the drive, and never waiting has almost nothing to stand in for. It gains 2%
without the head on the code reply and 8% on the prose one; with the head it drafts more (up to
three a pass where exact mode drafts fewer) and is no faster than exact mode with the head on the code
reply.

**The tokens.** Exact mode wrote the same 250 tokens in every round of the code reply and of the
prose reply. With the head it wrote them in two rounds of three on the code reply and in both of the
prose reply; in the third it parted from them at written token 162 (10027 for 75). The VRAM held
other experts in that run (the moves follow the reads), and an expert computed by the GPU and by
the CPU differ in their last bits; with the VRAM pinned (`--vram-gb 8`, one run each) the reply with
the head and without it are the same 250 tokens. Never waiting without the head wrote exact mode's
code reply three times and another prose reply; with the head another reply each time.

**Where a token's time goes**, exact, the code reply, round 1 (`KEYHOLE_TIMES=1`): on the GPU's
clock 12.6 ms a token: the layers up to their picks 5.65, the shared and VRAM experts 4.27 (14.1 us a
VRAM expert), idle until the CPU's sums 1.71, the output 1.00; on the CPU's, 51.6 us an expert of RAM.

### VRAM the CPU writes

Where the GPU has a copy engine and the CPU may write VRAM, the engine makes the experts' buffers
mapped so that a move is packed straight into its slot (`Qwen4::moves_dma`, results/writing.md, "The
moves packed straight into VRAM"). For this model, past about 2,900 experts in VRAM (9.7 GB) the
mapped buffers make the GPU's experts slow: exact, the code reply, VRAM as full as the budget allows
(`--vram-gb 15`, 0.5 GB spare, 3,404 to 3,435 experts), two rounds each:

| | tok/s | the GPU's shared and VRAM experts, ms a token |
|---|---|---|
| mapped | 52.68, 52.71 | 9.34 (107 to 112 us a layer, 16.7 to 17.5 us a VRAM expert) |
| not mapped (`KEYHOLE_BAR=0`) | 72.90, 73.42 | 4.31, 4.33 (5 us a layer, 14.1 to 14.2 us a VRAM expert) |

With the buffers mapped, one run each at a VRAM pin (`--vram-gb G`, 0.5 GB spare): without the head
2 GB 55.2, 4 GB 65.9, 6 GB 69.7, 7 GB 70.5, 8 GB 71.3 and 71.5, 9 GB 72.1, 10 GB 52.9, all 52.8 tok/s;
with it 6 GB 77.9, 7 GB 78.9, 8 GB 80.6, 9 GB 71.6, all (2,890 experts) 68.8. Never waiting with
the head at chat.sh's spare: not mapped 77.2 and 78.0 tok/s, mapped at 8 GB 75.5 and 75.3. So
`chat.sh`'s words for this model start the engine with `KEYHOLE_BAR=0`. Why a mapped buffer of
this size is slow was not looked into; Flash-Next's experts in VRAM take about 9.8 GB, near the
same size, and were not measured here.

### Two sessions in the app, exact mode: 75.5 and 67.4 tok/s (2026-12-04)

Two real sessions in the Keyhole app's own chat window, both in the mode `qwen4-35b-exact` (exact,
with the drafting head; `KEYHOLE_BAR=0`). The app's record of its loads names the mode and the
context of each; the engine's line "never waiting, the reads behind the token by ..." is printed in
every mode and says nothing of it (an exact session's lines of picks have no "stood in for"). Their
engine logs are kept as `results/cache/code-2026-12-04-app.log` and `code-2026-12-04-app2.log` (not
shipped) and read by `python -I lab/logparts.py`.

| | the first session | the second session |
|---|---|---|
| the engine as built at | `a58e47f` | `1a621e0` |
| context; experts in VRAM at the load | 98,304; 2,614 | 131,072; 2,531 |
| requests; tokens written | 20; 25,062 | 109; 81,097 |
| **written, tok/s** | **75.53** | **67.35** |
| at prompts under 16k, 16k to 32k, 32k to 48k | 78.16, 70.95, none | 70.67, 66.06, 66.85 |
| the longest prompt; sheds | 26,896; none | 49,014; 3 |
| passes; tokens a pass; drafts kept | 11,487; 2.12; 87.1% | 47,286; 1.71; 87.6% |
| the CPU's experts, us an expert | 56.1 | 55.0 |
| read | 2,556 tokens in 11.9 s | 73,400 tokens in 255.2 s (three re-reads after sheds) |

The second session is slower in the same bands by 7 to 10%: its larger context leaves 83 fewer experts
in VRAM at the load and takes more of them back as it fills, and it went deeper. Both are one mode, so
they say nothing of exact against never waiting.

**By the positions a pass checked**, ms a pass (the head drafts while its confidence stays at 0.7 or
above, so a pass checks one position when it drafts nothing):

| the first session | passes | tokens a pass | ms a pass | ms a token | drafting | the layers up to their picks | the GPU's experts | the GPU idle for the CPU's sums | the output |
|---|---|---|---|---|---|---|---|---|---|
| 1 position | 2,818 | 1.00 | 18.6 | 18.6 | 1.76 | 6.71 | 3.71 | 3.65 | 1.02 |
| 2 positions | 4,055 | 1.96 | 26.6 | 13.6 | 3.44 | 8.26 | 6.35 | 5.69 | 1.05 |
| 3 positions | 3,138 | 2.75 | 33.5 | 12.2 | 5.04 | 12.17 | 8.96 | 3.46 | 1.10 |
| 4 positions | 1,476 | 3.36 | 37.6 | 11.2 | 5.06 | 13.60 | 11.06 | 3.74 | 1.17 |

| the second session | passes | tokens a pass | ms a pass | ms a token | drafting | the layers up to their picks | the GPU's experts | the GPU idle for the CPU's sums | the output |
|---|---|---|---|---|---|---|---|---|---|
| 1 position | 20,705 | 1.00 | 18.0 | 18.0 | 1.77 | 6.79 | 3.90 | 2.91 | 1.02 |
| 2 positions | 16,883 | 1.94 | 27.4 | 14.1 | 3.47 | 8.35 | 6.29 | 6.32 | 1.05 |
| 3 positions | 7,551 | 2.70 | 36.3 | 13.4 | 5.12 | 12.36 | 8.37 | 6.51 | 1.10 |
| 4 positions | 2,147 | 3.27 | 42.7 | 13.1 | 5.09 | 13.83 | 9.91 | 9.64 | 1.18 |

- **Most passes are short.** 60% of the first session's passes and 80% of the second's checked one or
  two positions. A pass of one position takes 18.0 to 18.6 ms where a step without the head takes
  about 13.9 (72 tok/s on the code reply, above): the head's one step that drafts nothing (1.8 ms),
  and the path of a short run, on which the CPU encodes and submits the run's commands while it runs
  (3.3 to 3.6 ms a pass of one position, 6.2 to 6.4 of two, none in a run in halves).
- **A further position costs most of a step.** 8.0 to 9.4 ms for the second, 6.9 to 8.9 for the third,
  4.1 to 6.4 for the fourth: its experts are its own (8 of 256 a layer), a third of them computed
  by the CPU from RAM at 55 us each.
- **In the long passes both sides are busy.** A run in halves of the second session: the GPU 21.1 ms
  of work (the two halves' layers 12.4, their experts 8.7) and the CPU 20.8 (the experts RAM holds).

### The experts in 4 bits, and what a pass needs: 98 to 120 tok/s (2026-12-04)

The two sessions above say where a token's time goes on the 8-bit file: the CPU computes a third of a
token's experts from RAM at 55 us each (5 ms a token, the RAM's rate), and most passes are short.
What follows was measured with `engine run`, one run each, a rig job each; no control was run.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 [SWITCHES] $E run MODEL engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT \
    --tokens 600 --ctx 131072 --ram-gb 24 --batch 1024 [--head $HEAD4] [--temperature 1 --top-p 0.95 --top-k 20 --seed 1]
```

PROMPT is `$C/qwen-keep/chat.bin` (10,000 tokens of a session in the chat format: a system prompt
with tools, questions, calls, results, answers) or `$C/qwen-engine/code.bin` (the code prompt, 1,354
tokens). Without the sampling flags a run writes the most likely token.

**The file.** `MQ4E`, the 8-bit file with its routed experts in IQ4_NL and every other tensor as it
was, made by llama.cpp's own tool (b12977) in 445 s:

```
llama-quantize --allow-requantize --keep-split --tensor-type ffn_gate_exps=iq4_nl --tensor-type ffn_up_exps=iq4_nl \
    --tensor-type ffn_down_exps=iq4_nl $MQ4 $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL Q8_0 16
```

| file | bytes | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf` | 21,723,963,232 (38,232,743,776 in 8 bits) | `216a378946c5bd49c14f0da25df02e9c0d517d7b6b2e49779d7366453b8ad145` |
| `...-00002-of-00002.gguf`, the n-gram table | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`, the 8-bit file's own second part |

Its dry run converts the 123 tensors of the experts (41 blocks of three, the drafting block's
among them) and nothing else; the engine loads it with no change (it reads IQ4_NL experts as
Flash-Next's). An expert is 1.77 MB for 3.34.

**The gate**, against the lab's pass over the same file (`lab/qwen4.py run MQ4E
$F/qwen-ref-prose-tokens.json`, 16 s; `model-check`): `verify MQ4E $C4/warm-wiki-300.bin
$C4/iq4/model-check-prose.bin --vram-gb 9 --still` gives all 1,840 picks, the same most likely
token at 46 of 46, KL 1.3e-9, hash `7b1ae35bde8da98a`.

**How far from the 8-bit file.** The 8-bit file's exact run kept (`--save`, 250 tokens after the
code prompt and after the prose prompt, the most likely token, no head, `--ctx 32768`) and followed
by this file (`--follow`): the same most likely token at 241 of 249 positions (96.8%) with a mean KL
of 1.68e-2 on code, and at 243 of 249 (97.6%) with 3.86e-2 on prose. For scale, Flash-Next never
waiting against its exact mode: 97.2% and 94.8%, KL 1.35e-2 to 1.76e-2 (`results/drafting.md`). The
experts were requantized from the 8-bit file with no importance matrix; from the BF16 original, or
with one, was not tried.

**Speed.** The most likely token, 600 tokens, a context of 131,072 (the passes' costs are of one
position, two, three, four):

| after the session-like prompt | tok/s | experts in VRAM | picks from VRAM | ms a pass |
|---|---|---|---|---|
| 8 bits, no head | 72.67 | 3,202 | 77.3% | |
| 8 bits, the head as the launchers had it (halves, no warm-up) | 66.54 | 2,519 | 61.7% | 19.9, 27.6, 33.7, 38.6 |
| 8 bits, the head, `KEYHOLE_WARM=64 KEYHOLE_HEAD_LIST=65536` | **77.28** | 2,638 | 70.8% | 16.9, 23.6, 29.0, 35.4 |
| 4-bit experts, no head | 87.52 | 6,047 | 92.1% | |
| 4-bit experts, the head (halves) | 94.36 | 4,758 | 85.6% | 13.9, 18.7, 25.8, 28.6 |
| 4-bit experts, the head, `KEYHOLE_HALVES=0` | 98.46 | 4,758 | | 14.0, 18.6, 22.1, 24.0 |
| the same with `KEYHOLE_WARM=64` | 98.35 | 4,757 | | 14.0, 18.7, 21.8, 23.4 |
| 4-bit experts, the head, one piece, `KEYHOLE_HEAD_LIST=65536` | **101.61** | 4,982 | | 13.3, 17.0, 19.6, 21.0 |

| after the code prompt | tok/s | experts in VRAM | picks from VRAM | ms a pass |
|---|---|---|---|---|
| 4-bit experts, no head | 88.73 | 6,047 | 92.5% | |
| 4-bit experts, the head, `KEYHOLE_HALVES=0` | 110.81 | 4,758 | 88.0% | 14.7, 18.2, 22.0, 24.7 |
| the same with `KEYHOLE_HEAD_LIST=65536` | **120.30** | 4,982 | 88.9% | 13.9, 16.6, 19.6, 22.4 |
| the same as the first with the experts' VRAM mapped (`KEYHOLE_BAR=1`) | 107.56 | 4,758 | | 15.6, 18.7, 22.5, 25.2 |

Drawn as the server draws (seed 1), after the session-like prompt: 8 bits with the head 63.45
tok/s and without it 66.20; 4-bit experts without the head 91.02, with it 112.63, with
`KEYHOLE_HEAD_LIST=65536` 109.32 and with 32,768 104.33. Drawn texts part from run to run (a run's
sums follow where its experts sit, and a draw near a boundary falls the other way), and with the
text how often the head drafts: 15 to 49% of these runs' passes checked one position. So the
drawn runs are compared by what a pass of each length costs, not by their tok/s.

**A fault in these drawn runs, found on 2026-12-06.** `run` read the sampler's `--top-k 20` as the
attention's budget too, so they kept 20 positions of its 2,048 (`results/README.md`, "The drawn
runs' budget"): their tok/s are not the model's. With the file's budget, the 4-bit experts, the
head's 4-bit copy and its list of 65,536, at `--ctx 65536 --ram-gb 16` with `KEYHOLE_TABLE=1`:
131.52 and 135.37 tok/s after the session-like prompt, 261 passes of 2.30 tokens (44 of one
position, 112 of two, 73 of three), the same text both times with 5,388 and 5,387 experts in VRAM.
Two drawn runs of one build did not part here; the six above were not measured again.

- **The experts in 4 bits take the CPU out of the way.** VRAM holds 4,758 to 6,047 of the 10,240
  experts for 2,519 to 3,202 and serves 86 to 93% of the picks for 62 to 77%; the CPU's experts fall
  from 6.0 to 6.9 ms a pass of one position to 0.7 to 2.3. Without the head 87.5 tok/s for 72.7.
- **Then a run in halves loses.** With little left for the CPU to compute, the second half's read
  of the layers' weights is paid for nothing: a pass of three 25.8 ms in halves for 22.1 in one
  piece, of four 28.6 for 24.0. On the 8-bit file the halves and the piece are level (33.5 to 36.3
  ms a pass of three either way).
- **The head's drafts over 65,536 tokens** (`KEYHOLE_HEAD_LIST`): a draft step 0.9 to 1.0 ms for
  1.7 (its 508 MB output matrix is most of a step), 224 experts more in VRAM. On code the drafts
  are kept as before (1.93 tokens a pass of two for 1.94) and the reply gains 8.6%; after the
  session-like prompt a pass of two keeps 1.78 for 1.93 and the reply gains 3.2%.
- **The cache warm-up with the head** (`KEYHOLE_WARM=64`, which also puts a checking run in one
  piece): on the 8-bit file, where the GPU waits for the CPU in every layer, with the list a pass
  3 to 4 ms shorter and the reply 16% faster; on the 4-bit one, where it has no such wait, nothing.
- **Mapped VRAM** costs this file 3% as well (0.5 to 0.9 ms a pass).

**The head in 4 bits too** (`mtp-Qwen4-35B-A3B-Q4_0.gguf`, 1,069,870,560 bytes for 2,006,805,984:
`llama-quantize --allow-requantize --output-tensor-type q4_0 --token-embedding-type q4_0 ... Q4_0`,
3.5 s; the engine reads a Q4_0 head as Flash-Next's). With the 4-bit experts, one piece, the most
likely token: after the code prompt 115.00 tok/s for the 8-bit head's 110.81 (a pass 14.1, 17.1,
20.0 and 22.4 ms; a draft step 1.0 to 1.2 ms for 1.7; 5,143 experts in VRAM for 4,758), and with
the list 121.49 for 120.30 (13.6, 16.5, 19.3, 21.4 ms; 5,262 experts); after the session-like prompt
with the list 103.35 for 101.61 (12.9, 16.4, 19.5, 20.6 ms). Its drafts are kept about as often (a
pass of two wrote 1.91 to 1.95 tokens on code, 1.82 after the session-like prompt). Not checked:
this head against the lab's (`engine mtp` needs the lab's file for it); a wrong draft costs time,
not text.

So the launchers' and the app's words: `qwen4-35b-q4` (this file, with the head's 4-bit copy where it
is there, exact, the head,
`KEYHOLE_HALVES=0`, `KEYHOLE_HEAD_LIST=65536`, 16 GB of RAM, which hold every expert VRAM does not),
and for the 8-bit words `KEYHOLE_WARM=64` and `KEYHOLE_HEAD_LIST=65536`. With the 4-bit word's
settings and a context of 32,768 the engine loads 5,400 experts into VRAM.

**Where a token's time goes now** (4-bit experts, the head, one piece, the list; the most likely
token after the session-like prompt; 9.82 ms a token, 1.62 tokens a pass): the layers up to their
picks 4.33, the GPU's experts 2.11, drafting 0.96, the GPU idle for the CPU 0.92, the output 0.64,
the rest 0.87. Weighted by the second session's passes (44% of one position, 36% of two, 16% of
three, 4.5% of four), the costs of a pass without the list give 10.2 ms a token and with it 8.9;
by the first session's (25, 35, 27 and 13%), 9.0 and 7.9.

Not measured: a session with these settings; the files' answers on tasks; the never-waiting word
with the new switches.

### After the ninth kernel pass and drafts copied from the context: 7.70 ms a token on code (2026-12-04)

`main` at `ac13066`: the kernels' ninth pass ([../writing.md](../writing.md#the-gpus-part-of-a-written-token-kernel-by-kernel)) and drafts copied
from the context ([../drafting.md](../drafting.md#drafts-copied-from-the-context-a-file-written-again-at-240-toks-for-125-the-prompts-of-record-as-before-2026-12-04), "Drafts copied from the context"), both on by default. The
4-bit word's settings (exact, the head's 4-bit copy, one piece, the head's list, `--ram-gb 16`,
`--ctx 65536`), 600 tokens, the most likely token, one run each:

| prompt | tok/s | ms a token | tokens a pass | experts in VRAM |
|---|---|---|---|---|
| the code prompt (two runs) | 129.86, 129.89 | 7.70, 7.72 | 2.10 | 5,370 |
| the session-like prompt | 108.24 | 9.26 | 1.59 | 5,370 |
| the same, `KEYHOLE_LOOKUP=0` | 108.46 | 9.23 | 1.59 | 5,369 |
| `engine/fixtures/qwen4-35b-copy-again.bin` (a file written again) | 267.94 | 3.74 | 7.31 | 5,369 |
| `engine/fixtures/qwen4-35b-copy-edit.bin` (an edit's old lines) | 255.04 | 3.92 | 7.14 | 5,369 |

The code prompt meets the target of 7.7 ms a token; the session-like prompt, where little repeats
and the head's drafts are kept less, does not. There a pass of two positions costs 15.2 ms, of which
drafting is 1.32, the GPU's idle wait for the CPU's sums 1.00 (the CPU's experts are at RAM's rate,
some 29 us each), and the CPU's own steps between two runs (the rows, the first submission, the
picks, taking back) some 0.6.

**A scripted Claude Code session** (`lab/session.py session`: eight requests as Claude Code sends
them, its tools, fixed results, temperature 0, replies of 384 tokens at most), the 4-bit word's
settings with the embedding table in RAM (`a1cd186`, which also lets go of unused commands after a
run's first submission), against the engine before the night's merges (`9a12c15`), the same 1,018
tokens written:

```
KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_BAR=0 KEYHOLE_SPARE_GB=1.2 python -I lab/session.py session ENGINE OUT     $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin --ctx 32768 --ram-gb 16 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

| engine | written | the eight replies, tok/s |
|---|---|---|
| `9a12c15` | **123.8 tok/s** (8.2 s) | 101.6, 124.5, 115.8, 131.2, 135.7, 139.9, 130.6, 113.2 |
| `a1cd186` | **152.2 tok/s** (6.7 s, 6.57 ms a token) | 95.4, 156.4, 139.7, 166.3, 190.0, 215.1, 146.9, 120.0 |

Its replies are calls, edits of a file it has read among them, where copied drafts pay most.

At `4d5c1ad` (with the tenth kernel pass and the prompt's read of the same night), the same
session: 14.5 s in all where `9a12c15` took 17.9; reading 7.7 s for 9.6, and the 1,018 tokens
written at **154.2 tok/s** (6.48 ms a token). The same build on 600 tokens, the most likely token:
the code prompt 131.12 tok/s (7.63 ms a token by the passes), the session-like prompt 109.73 (9.11
ms); the session-like prompt's 10,000 tokens read at 679.26 tok/s, the code prompt's 1,354 at
571.92.

**The 8-bit word** (`qwen4-35b-exact`'s settings: `KEYHOLE_WARM=64 KEYHOLE_HEAD_LIST=65536
KEYHOLE_TABLE=1`, the 8-bit head, `--ram-gb 24`, `--ctx 65536`), the same build, 600 tokens, the
most likely token: the code prompt 103.73 tok/s, the session-like one 81.36 (2,695 experts in VRAM;
VRAM served 71.5 and 66.7% of the picks). The evening's runs of the same word wrote 66.5 to 77.3.

Flash-Next in exact mode with its head (the code prompt, 250 tokens, the most likely token): copied
drafts on, 32.75 tok/s; off, 33.14. Their further copies of the recurrent state take 170 experts of
VRAM there (2,205 to 2,035), and this prompt has nothing to copy.

### Not checked

- The model's answers: no task was given to it here, and the chat window, the server and Claude
  Code were not run with it (the launchers were edited, not run).
- Sessions: every speed here is of one prompt and a 250-token reply; a long context was not
  measured (its keys take VRAM from the experts, and then never waiting may matter more).
- How near the never-waiting replies are to exact mode's in KL; only whether the tokens are the same.
- The lab's lead of 10027 over 75 at the code reply's token 162, where two exact runs parted.

### A round on reading and writing: 848 tok/s read, 5% more written, like for like (2026-12-06)

Five changes went in together, each with its own section or record: a prompt's read no longer
waits for the next piece's n-gram rows nor for RAM's room (`results/archive/reading-history.md`, "Qwen4-35B-A3B's
read by length, and where a layer waits"); the moves that arrive late (the next section); a
checking run's commands made ahead (the section after it); the VRAM experts' IQ4_NL levels from
workgroup memory (`results/archive/writing-history.md`, "The sixteenth pass"); and for unsloth's files the
slots of each layer's size (`results/files.md`). This section is all of them measured at once:
the build before them (`1563cf3`, which has the slots) against the build with all (`97ceee3`). No
control was run.

**How two builds are compared here: both follow one kept text.** A written text depends on which
experts VRAM holds: where an expert is computed moves the last bits, and now and then a near tie
among a router's picks falls the other way. What VRAM holds depends on the GPU memory that is free
at the load, even with `--vram-gb` set, because the room the context's keys move experts into
differs: two runs of one build with the same 5,312 experts in VRAM at the load wrote two texts (at
the keys' fifth slot one had 20 experts leave VRAM and the other none), and the texts drawn from
this one prompt ran from 106 to 147 tok/s on one build, by how many of their passes carry drafts.
The late moves change what VRAM holds at every token, so the two builds never write the same text
of themselves. So one run keeps its text (`--save`) and every run compared writes that text
(`--follow`, with the drawn flags, so that the head's floor is the drawn one): the passes are then
the same passes. Keeping every token's logits costs each run alike. Two such runs of one build
differ by 0.3%. Both executables are run from the same folder: one run from a git worktree's own
target folder read prompts 3% slower than the same code run from elsewhere (cause not found).

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 \
  --head $HEAD4Q --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin [--vram-gb 7]
# KEPT.bin: the new build's run of the same command with --save KEPT.bin in place of --follow
```

The two builds in turn in one rig job, the session-like prompt of 10,000 tokens, 600 tokens:

| build | experts in VRAM | written, tok/s | read, tok/s | RAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions | the GPU idle for the CPU's sums, ms a token |
|---|---|---|---|---|---|---|
| before | 5,410 | 102.27, 102.58 | 799.29, 800.03 | 9.5% | 11.8, 15.5, 17.6, 18.4 | 0.68, 0.67 |
| after | 5,410 | **107.51** (106.70 in the run that kept the text) | **848.05** (824.68) | 7.1% | 11.3, 14.5, 16.8, 18.5 | 0.60 |
| before, `--vram-gb 7` | 3,955 | 97.16, 97.20 | 784.93, 785.56 | 17.1% | 12.2, 16.4, 18.9, 20.4 | 1.19, 1.19 |
| after, `--vram-gb 7` | 3,955 | **102.37, 102.50** | **827.82, 827.84** | 12.4% | 11.8, 15.3, 18.0, 19.3 | 0.96, 0.96 |

- Written 5.0% faster with VRAM's usual share and 5.4% with 3,955 experts in VRAM, which is where a
  long context leaves it ("What a long context costs a token"); the read 6.0% and 5.4%.
- The kept text is one with few drafts: 427 passes of 1.41 tokens (247 of one position, 123 of two,
  41 of three, 11 of four). A drawn text of the same prompt with more (273 passes of 2.20 tokens)
  was written at 131.28 tok/s by the build before and at 139.11 and 137.55 by a build with all but
  the late moves (`5f26ffd`), the same text in those three runs: its passes of one, two, three and
  four positions 13.3, 15.6, 17.9 and 20.0 ms before and 13.0, 14.6, 17.0 and 19.7 after.
- A pass of the new build on the kept text, ms (the GPU's clock, then what is around the layers on
  the CPU's):

| positions | passes | drafting | the layers up to their picks | shared and VRAM experts | idle for the CPU's sums | the output | the rows, the read-ahead, to the first submission, the moves, until the logits are in RAM, copying them |
|---|---|---|---|---|---|---|---|
| 1 | 247 | 0.29 | 6.13 | 1.95 | 0.75 | 1.04 | 0.14, 0.08, 0.19, 0.12, 0.55, 0.05 |
| 2 | 123 | 0.82 | 6.67 | 2.65 | 1.08 | 1.06 | 0.15, 0.08, 0.21, 0.08, 0.60, 0.09 |
| 3 | 41 | 1.37 | 7.76 | 3.28 | 1.66 | 1.11 | 0.16, 0.10, 0.25, 0.11, 0.54, 0.14 |
| 4 | 11 | 1.23 | 8.45 | 3.98 | 1.99 | 1.16 | 0.25, 0.09, 0.14, 0.04, 0.94, 0.22 |

  A pass's first position costs 11.3 ms and each further one 2 to 3: the tokens a pass writes are
  what multiplies. The CPU's experts took 25 us a call and 27.5 us an expert (RAM's rate), and
  after its picks a pass waits for them in every layer where the token picked one of RAM's
  or more: a run of one position idled 0.75 ms, of it 0.39 where the CPU's part was longer than the
  GPU's experts, 0.15 where the CPU came late for its picks, and 0.22 the hand-off itself.

**A scripted session against the server** (`lab/session.py`'s eight requests of Claude Code's
shape, temperature 0, a context of 32,768, the same eight replies from both builds):

```
KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 \
  bash rig.sh WHO 170 $PYCPU -I lab/session.py session $E OUT $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin \
  --ctx 32768 --ram-gb 16 --head $HEAD4Q
```

| build | the session | reading | writing | written |
|---|---|---|---|---|
| before | 13.6 s | 7.0 s | 6.5 s | 1,018 tokens at 157.3 tok/s |
| after | 13.0 s | 6.6 s | 6.3 s | 1,018 tokens at 161.8 tok/s |

Its reads are 1,241 tokens from zero (2.49 to 2.31 s), 2,103 (2.65 to 2.61 s), 630 (1.34 to 1.14 s),
153 (0.30 and 0.34 s) and four of 15 to 28 tokens (0.04 to 0.07 s each): a session reads pieces of
tens to two thousand tokens, at 450 to 800 tok/s, and reading takes as long as writing.

**The gates on `97ceee3`**, one run each unless said (`results/README.md`, "The gates"): the unit
tests 168 passed; the 8-bit file `c01cb1a95f03ab1d` a token at a time, `--batch 4` and `--batch
46`, its head's cache `eed15236e4922751`, the budget of 8 `ab9d8fa397960c8b`, the prompt with the
engine's reply `46df262d3e0cafc5`; the 4-bit-experts file `7b1ae35bde8da98a` (also `--batch 46`);
UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac` (also
`--batch 46`) and `df8e07a8ebf5956c` with `--batch 46 --long 1 --scratch-from 1`; UD-Q4_K_XL
`381635b3faf68f69` and UD-Q5_K_XL `5cf04e8ebdc5db2d` (both also `--batch 46`), UD-Q6_K_XL
`0327825f23a1ce3d`; Flash-Next `f6619eb5c28cdb77` (also `--batch 46`), with experts moving
`17824bbef4fa73ec`, `--batch 46 --trades 0` `af0aea7703ac6ea4`, `back` `2ccb92608d152a86`, the
budget of 8 `0887f49479e0968f`. With experts moving, the 35B's two files print the late moves'
hashes, twice each the same (the next section).

**Not checked:** unsloth's files on this build; a real session at a long context; Flash-Next's
speed (its gates hold, and its moves are as they were); the drawn profile of a served session.

### A checking run's commands made ahead, and the logits no longer held up (2026-12-06)

KEYHOLE_TIMES now prints where the GPU's wait for the CPU's sums goes, layer by layer (`Times::hand_report`:
by the positions of the run and the experts the CPU computed in the layer). On the 4-bit word's settings, the
session-like prompt, 600 tokens, the most likely token, main `8c85b42`:

| run | the GPU idle for the CPU, ms a run | of it: the CPU's experts longer than the GPU's | the CPU late for picks already there | the rest (the event there and back) |
|---|---|---|---|---|
| one position (its commands made ahead, one submission) | 0.80 to 1.06 | 0.59 to 0.83 | 0.035 to 0.04 | 0.17 to 0.20 |
| a checking run of two (made as it ran, in six submissions) | 1.82 to 2.24 | 0.92 to 1.25 | 0.69 to 0.75 | 0.21 to 0.25 |
| of three | 1.19 to 1.42 | 0.60 to 0.77 | 0.34 to 0.40 | 0.25 |

- The event there and back cost 9.4 to 11 us a layer where the GPU waited.
- A checking run's CPU came late at the layer before each of its own submissions was due: layers 2, 6 and 14
  were late in 78, 75 and 75 of 97 runs of two, where the CPU spent 275 us between two of its parts (the rest of
  the next submission's layers, and the submission) for the GPU's 156.
- Each of the five later submissions cost the GPU some 70 us: up to the picks at layers 1, 3, 7, 15 and 31, a
  run of two took 79 to 81 us more than a run of one position at the same layer (12.4 more at the other layers),
  a run of three 106 to 115 (36 elsewhere): 0.34 to 0.37 ms a checking run.
- The CPU's experts, one position: 41.3 us for one expert, 64.2 for two, 91.1 for three, 117.8 for four, 145.3
  for five, where the GPU's shared and VRAM experts take some 51 us a layer: the CPU's part is longer at the
  layers where two or more of the picks are in RAM.
- After a run of one position the output ended 1.03 ms after the CPU's last sum, the guess's part was done at
  1.14 and the logits were mapped at 1.32: the first poll of the device after the run let go of its finished
  command buffer of 40 layers (wgpu does so once it sees a submission done), some 0.2 to 0.25 ms of the CPU.

Built (main `97ceee3`):

- The next step's commands and those of a pass's checking runs of two and three positions are kept made ahead,
  for any position, a layer of them after each of a run's CPU parts; each run uses one at most and makes it again
  meanwhile (`KEYHOLE_MADE_RUNS=1`: the next step's only, as before). A checking run that finds its commands made
  goes to the GPU in one submission, and its CPU does nothing but its parts of the layers: 96 of 97 runs of two
  and 64 of 65 of three found them.
- A run made ahead has its last layer's join and its output in a command buffer of their own, submitted after its
  layers' (`KEYHOLE_TAIL=0`: in one), so that a submission while the GPU computes the output lets go of the
  layers' buffer, not the read of the logits after it.
- The logits are asked for before the guess's part, whose wait for the GPU's most likely token now polls the
  device.

The same commands in the same order: every gate prints its hash.

Main (`8c85b42` with the `run --top-k` fix) against the build, in turn in one job, the same written tokens:

| | tok/s | ms a pass of one, two, three positions | layers up to the picks, runs of two and three | ms from the layers to the logits in RAM, one, two, three |
|---|---|---|---|---|
| main | 108.04, 108.04 | 12.1, 15.9, 17.5; 12.2, 16.1, 17.0 | 6.94, 7.92; 6.91, 7.92 | 0.80, 0.93, 1.00 |
| the build | 111.00, 108.05 | 12.0, 15.0, 16.8; 12.0, 16.2, 17.4 | 6.61, 7.61 | 0.42, 0.67 to 0.69, 0.80 |

On the code prompt 133.08 and 129.64 tok/s against 130.94 and 134.94. The CPU's experts moved by up to 1.4 ms a
pass between runs of one job that day, so pairs of tok/s differ by up to 5%. Following one kept drawn text
(`--follow`) with every change of that night merged, a pass of two positions went from 15.5 to 14.5 ms (one 11.8
to 11.3, three 17.6 to 16.8), the reply from 102.3 and 102.6 tok/s to 107.5.

What the build costs: the next pass's first draft step, which starts once the GPU has found the most likely token
behind the output, is now waited for (0.00 to 0.07 ms a pass to 0.09 to 0.12), and the tail's own submission
starts the output 0.035 ms later where the GPU did not wait for the last sum anyway. What is left: a layer of the
next runs' commands takes the CPU a median 52 to 66 us, but over 150 us at 2 to 2.3% of them (the longest 1 to
1.5 ms), and the CPU is then late for its picks; a run made ahead was still late 0.07 to 0.67 ms.

Not checked: the server's sessions, the never-waiting word, Flash-Next's speed (its gates pass).

### A fourth round on reading and writing: 10.6% more written at a full context's load, like for like (2026-12-07, morning)

What went in, each in its own section above and each keeping every bit (the 36 gates print their hashes):

- **A pass's CPU side between two runs** (above): the clock's places copied into RAM on the GPU, so that a served
  pass no longer reads them from the driver (0.33 ms of KEYHOLE_TIMES, which the app sets), the logits into RAM
  under an event, the n-gram rows read while the CPU waits for a draft step.
- **A lone piece of a prompt as its halves, the card kept busy while it waits, and a request's pictures known by
  their text** (above): a piece of 256 to 1,024 tokens read 28 to 35% faster at a full context's load; a request
  with nine pictures 26.9 ms before its read to 2.4.
- **The nineteenth and twentieth kernel passes** (`results/writing.md`): the delta rule by a relay, a step's
  attention by class, runs of 3 and 4 asking ahead in the down products, the relay's norms outside its walk.
- **The cache warm-up where VRAM holds few experts** (above): the next layer's weights read while the GPU waits
  for the CPU's experts, chosen by the CPU's share (`KEYHOLE_WARM=share`, which the 4-bit and 5-bit words set).
- **The scratch's experts from RAM without the CPU's packing** (above): off unless `KEYHOLE_SCRATCH_RAM=1`; with it
  a long read at a full context's load is 7.6% faster, for some 4 s more at the load.

**Like for like.** Main `8b63c8f` (the round's start) and main `2442db6` (its merges) from the same folder, A B A in
one rig job a load, following the kept drawn reply of the session-like prompt (the command of "A round on reading
and writing", `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`, with `KEYHOLE_WARM=share` as the words set
it, which `8b63c8f` does not read):

| load | build | written, tok/s | read, tok/s | ms a pass of 1, 2, 3, 4 positions |
|---|---|---|---|---|
| the word's (5,356 experts in VRAM) | `8b63c8f` | 110.72 | 1,030.07 | 10.9, 14.2, 16.3, 17.9 |
| | `2442db6` | **114.73, 114.72** | 1,028.06, 1,026.98 | 10.4, 13.8 to 13.9, 15.7 to 15.8, 17.2 to 17.5 |
| a full context's (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`: 1,899) | `8b63c8f` | 92.02 | 897.97 | 12.6, 17.6, 20.8, 23.5 |
| | `2442db6` | **102.21, 101.64** | 898.80, 898.42 | 11.2 to 11.3, 15.9, 19.1 to 19.4, 21.7 to 21.8 |

The reply is written 3.6% faster at the word's load and 10.6% faster where a full context leaves VRAM 1,899 experts;
a read of 10,000 tokens in pieces of 1,024 is as fast as before at both (the lone pieces' and the scratch's gains are
in their own sections). unsloth's files at a full context's load, the same build without and with the warm-up:
UD-IQ4_XS 90.18 to 94.77 tok/s, UD-Q4_K_XL 79.02 to 86.15 ("The cache warm-up where VRAM holds few experts").

**The gates on `2442db6`**, every group of `CONTRIBUTING.md` and `results/files.md`: all 36 print their recorded
hashes (the 8-bit file a token at a time, with `--batch 4` and `--batch 46`, its head's cache both ways, the budget
of 8, the reply, with experts moving; the 4-bit-experts file, also `--batch 46`, with experts moving and without the
late moves, `--batch 46 --trades 0`; UD-IQ4_XS, also by expert and `--batch 46`; UD-Q5_K_M; UD-Q4_K_M, also `--batch
46`, by expert, with experts moving and without the late moves; UD-Q4_K_XL, also `--batch 46`, by expert; UD-Q5_K_XL,
also `--batch 46`; UD-Q6_K_XL; Flash-Next, also `--batch 46`, with experts moving, `back`, the budget of 8). `cargo
test`: 175 passed.

**Measured and not merged** (`docs/negative-results.md`): the head's draft step 0.04 ms shorter on the GPU (its ten
largest merged in workgroup memory, its attention in 16 parts), the written speed not up; the drawn guess from a top
20 found on the GPU; streaming a read's RAM experts to the GPU with the CPU's packing; halves at a full context in
place of the warm-up; every worker of the pool looking through a run.

**Not checked:** a served session on this build; Flash-Next's speed; where between 1,899 and 5,356 experts the
warm-up begins to pay.

### What a pass's further positions cost, and the matrix units on short runs: 6 times slower (2026-12-10)

In a served session on the 4-bit-experts file (results/cache/code-2026-12-09-2155.log, 140 requests to 255,155 tokens),
passes that checked 1, 4 and 8 positions took 11.7, 19.5 and 35.0 ms. On the GPU's clock, the layers up to their
picks 6.01, 8.38 and 11.97 ms, the shared and VRAM experts 2.04, 3.52 and 5.36, the wait for the CPU's sums 0.95, 3.54
and 10.64, the output 1.06, 1.14 and 1.57 (`Times`, summed over the session).

`kbench step POS N` in Qwen4-35B-A3B's shapes (`KBENCH_MODEL=35b`, random weights, the experts in IQ4_NL's shapes, 7 of 8
picks in VRAM, no CPU part): runs of 1, 4 and 8 positions take 12.19, 13.35 and 16.96 ms at position 4,000, and 13.24,
14.27 and 18.52 at 200,000. From 1 position to 8 at 4,000: the VRAM experts 1.57 ms more, the attention's scores and
attend by class 1.04, the large dense products (the linear layers' 12352 x 2048 and 2048 x 4096, the attention's
9216 x 2048 and 2048 x 4096, the shared expert) 1.45, the mixers' 260-row products and fused jobs 0.88, the delta rule
0.44. At 200,000 the indexer's scores add 0.75 more at 8 positions.

**The matrix units on short runs** (`kbench mma short ROWS COLS 9`: the engine's kernel of each run's length, as qwen4.rs
makes and dispatches it, against `mma::q8` in a shape of 64 rows and 32 positions a workgroup, each read after 256 MB
cleared, us at the median of 9 rounds):

| product | the engine's kernel, 1 / 2 / 4 / 8 positions | the matrix units |
|---|---|---|
| 12352 x 2048 | 121 / 120 / 126 / 118 | 714 / 715 / 711 / 700 |
| 9216 x 2048 | 91 / 90 / 94 / 90 | 550 / 547 / 552 / 556 |
| 2048 x 4096 | 42 / 43 / 43 / 51 | 208 / 204 / 203 / 202 |

A position's bits on the units are the same in a run of 1 as in a run of 8, but the units are about 6 times slower at
these lengths, and the engine's own kernels hardly grow from 1 position to 8 alone. A pass's further positions cost
what their experts cost: each brings its own picks, read by the GPU from VRAM and by the CPU from RAM at their memory's
rates. In the session, RAM's share of the picks was 6.1% under 64,000 positions and 18.6 to 19.2% past 192,000, as the
keys and values take the experts' room in VRAM; written tok/s 185.6 and 134.9. At 8 positions a further one costs some
3.9 ms where a token costs 5.0 on average, so passes past 8 would hardly pay. Not built.

### A written run's experts each read once: down follows its pairs, gate and up gain from six positions (2026-12-11, not built)

A checking run of 2 to 8 positions computes each (position, pick) of its VRAM experts apart, and consecutive positions
share experts. On the warm-up's routing of consecutive tokens at layers 16 to 23, a run of 4 has 32 pairs a layer on
17.3 experts and a run of 8 has 64 on 26.1. Computing only each expert's first pair (wrong numbers: what the run
would cost if each expert it picked were read once by today's kernels) takes a run of 4's VRAM experts from 88.1 us a
layer to 75.3 and a run of 8's from 171.2 to 112.8, some 0.5 ms of a pass of 4 and 2.3 of a pass of 8
([reading-history.md](reading-history.md#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10), "What a written run would
need", put it at 1.3 and 3.4 ms from the check files' sharing). Several kernels that read each expert once were written
and priced against today's (gate and up with the positions together, down as built) before any went into the engine.
Every one gives today's bits: kqruns compares every word of every window's sums with today's kernels at every length.

    K=engine/target/release/kbench.exe
    MUX=models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
    $K kqruns $MUX $C4/warm-wiki-1200.bin 16 9
    KBENCH_COUNTS=2,3,4,5,6,8 KBENCH_CASES="positions together,shared up,columns,each expert once,together again" $K kqruns $MUX $C4/warm-wiki-1200.bin 16 9

UD-IQ4_XS's experts (gate and up IQ4_XS, down Q4_K), 64 windows of consecutive tokens a length, each window's experts
read cold; us a layer on the GPU's clock, the median of 9 rounds. "At random": the positions after the first pick at
random, so they share almost nothing.

| run | pairs (experts) | together: gate and up, down | each expert once: gate and up, down | at random (experts): gate and up, down |
|---|---|---|---|---|
| 2 | 16 (11.8) | 34.4, 19.4 | 35.7, 15.7 | (15.7) 44.2, 21.2 |
| 3 | 24 (14.8) | 41.7, 28.5 | 43.7, 20.3 | (23.3) 59.9, 31.0 |
| 4 | 32 (17.3) | 50.7, 37.3 | 49.9, 24.8 | (30.4) 75.1, 39.3 |
| 5 | 40 (19.4) | 59.8, 46.6 | 54.5, 29.3 | (37.8) 90.2, 47.9 |
| 6 | 48 (21.9) | 73.9, 55.6 | 61.3, 33.6 | (44.5) 104.9, 56.4 |
| 8 | 64 (26.1) | 97.9, 73.5 | 72.4, 41.4 | (57.5) 134.5, 73.1 |

**Down follows its pairs, not its experts' bytes.** 32 pairs on 17.3 experts took 37.3 us, and 32 pairs on 30.4 experts
39.3, 7.7 MB more read for 2 us; at 8 positions 73.5 on 26.1 experts and 73.1 on 57.5. The bound's 24.8 is the cost of
17.3 pairs, not of 17.3 experts read for 32 pairs: a down that reads each expert once still has every pair's inputs,
products and sums to make. **Gate and up with the positions together are at the bound up to 4 positions** (50.7 for
49.9), as the twenty-second pass found ([../writing.md](../writing.md#the-gpus-part-of-a-written-token-kernel-by-kernel)): the card serves a second position's
reads of an expert from its cache. From 5 positions they are above it (97.9 for 72.4 at 8).

**The forms tried**, each against today's in the same job (us a layer):

| form | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|
| gate and up shared (`experts_in_shared`), each position's sums in an array in a loop | 47.8 | 59.8 | 71.3 | 98.3 | 100.1 | 135.7 |
| the same, each position's sums in variables of their own, a unit decoded once, a pair's 8 inputs asked for together | 35.6 | 43.0 | 50.0 | 66.2 | 66.0 | 82.4 |
| gate and up by the run's experts as columns, dispatched indirect (`experts_in_columns`) | 43.9 | 53.5 | 62.6 | 69.9 | 78.6 | 94.9 |
| gate and up together, in the same job | 34.4 | 41.7 | 50.8 | 60.1 | 74.1 | 98.4 |
| down a pair a workgroup, 16 threads a row, its rows written apart and summed by a kernel after it (`experts_out_shared`, `run_weighted`) | 27.4 | | 52.6 | 65.5 | 75.9 | 97.5 |
| down a thread a row on the run's experts as columns (`kquant_rows::run_rows`, `run_weighted_taken`) | 53.1 | | 92.0 | 108.1 | 125.7 | 155.0 |
| down as built, in the same job | 18.8 | | 37.7 | 46.9 | 57.3 | 74.9 |

Which pairs share an expert is found on the GPU from the picks, in a kernel of one workgroup after them (`run_shares`,
or `run_columns` for the columns): gate and up together took 34.3, 50.8 and 95.3 us at 2, 4 and 8 positions with it
before them, 34.3, 50.8 and 98.3 without, so it costs nothing that shows. Down a pair a workgroup with two rows a thread
took 47.7, 91.1 and 181.1 at 2, 4 and 8. Gate and up shared with each position's sums in an array indexed in a loop (which the driver
writes out at 4 sums and not at 8, `kquant_kernels::unrolled`; its registers were not looked at); written out, with each
pair's input asked for inside its own branch and used at once, it took 42.5, 66.7 and 131.2 at 2, 4 and 8, and with a
pair's 8 inputs asked for together the row above (89 registers, none put aside, `kbench isascan`). The do-nothing workgroups of the pairs whose expert an earlier
position picked leave before IQ4_XS's levels are put in workgroup memory.

**The form a build would take**, gate and up shared and down as built, both together on the GPU's clock (us a layer,
one job; "together again" is the first column's case run again at the end of each length's cases):

| run | together | gate and up shared | together again |
|---|---|---|---|
| 2 | 55.3 | 56.6 | 54.9 |
| 3 | 71.1 | 71.8 | 69.7 |
| 4 | 88.7 | 87.5 | 86.7 |
| 5 | 107.1 | 111.0 | 104.7 |
| 6 | 130.0 | 121.3 | 127.1 |
| 8 | 171.3 | 154.1 | 169.0 |

A form's place among the cases moves it by 2 to 3 us (down as built 74.1 first and 71.6 last at 8 positions). From 6
positions on, gate and up shared take 6 to 17 us a layer off; at 2 to 5 they tie or lose. On the README's writing
benchmark (release 0.1.8's engine, `KEYHOLE_TIMES=1`) passes that checked 6, 7 and 8 positions were 69, 37 and 137 of
711: at some 0.3, 0.45 and 0.65 ms a pass, about 0.1 s of the reply's 11.9 s, under 1%, before the layers where the
CPU's experts outlast the GPU's give part of it back as waiting. A run of 4 cannot get 0.3 ms by reading its experts
once: gate and up's bound is some 1 us a layer under today's, and down does not follow its experts' bytes. Not built.

**Not checked:** any form in the engine (no end-to-end run); runs of 7 in kbench; the 4-bit-experts and 8-bit files'
kernels (IQ4_NL and Q8_0, whose step is another walk) and Flash-Next; deep in a context; why down's time follows its
pairs (its inputs' reads, its decoding and its halving a pair were not timed apart); a down that reads each pair's
input once for more than two rows of a thread without holding them all.

### Where a written pass's time goes on release 0.1.8 (2026-12-11)

The 0.1.8 release's engine, UD-IQ4_XS as the app starts it, the code prompt's reply of 3,000 tokens at the most likely
token, with `KEYHOLE_TIMES=1`, one run; and the same reply without the drafting head.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_REJECT=1 \
  $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
  $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16
```

With the head: 251.20 tok/s, 6,381 experts in VRAM serving 96.5% of the picks (RAM 3.4%, the drive 0.1%), 711 passes
of 16.8 ms and 4.22 tokens a pass, 2,796 drafts made and 2,289 kept. Without it: 111.82 tok/s, 6,880 experts in VRAM
(the head's file takes the room of some 500). The passes by the positions they checked, and on the GPU's clock the
layers up to their picks, the shared and VRAM experts, the wait for the CPU's sums and the output, in ms:

| positions | passes | tokens a pass | ms a pass | up to the picks | experts | idle for the CPU | output | drafting |
|---|---|---|---|---|---|---|---|---|
| 1 | 33 | 1.00 | 10.1 | 5.33 | 2.11 | 0.61 | 0.85 | 0.46 |
| 2 | 31 | 1.68 | 11.7 | 5.82 | 2.77 | 0.62 | 0.86 | 0.74 |
| 3 | 44 | 2.64 | 13.7 | 6.60 | 3.37 | 0.77 | 0.91 | 1.19 |
| 4 | 289 | 3.26 | 14.9 | 7.19 | 4.08 | 0.47 | 0.92 | 1.42 |
| 5 | 71 | 4.56 | 16.9 | 7.84 | 4.92 | 0.48 | 0.91 | 2.04 |
| 6 | 69 | 5.19 | 18.8 | 8.51 | 5.80 | 0.41 | 0.96 | 2.26 |
| 7 | 37 | 5.70 | 20.7 | 9.30 | 6.65 | 0.33 | 0.99 | 2.62 |
| 8 | 137 | 7.03 | 22.3 | 9.79 | 7.65 | 0.29 | 1.02 | 2.75 |

A pass costs some 8.3 ms and 1.75 ms a position. The layers up to their picks are half of a pass of four and the VRAM
experts a quarter (22 us a layer and 2.7 us an expert). 137 passes made all 7 drafts a run of 8 holds, and 94 of them
kept every one. A prompt read right after a load waits for the drive, since RAM's experts are still being read then:
the code prompt's 1,354 tokens went at 998.97 tok/s here, and a read is timed on text the warm-up covers or after the
load's first seconds.

**Not checked:** drawn text, the other files, a served session, a second run (one run's spread is about 1%).

### The experts' VRAM buffers mapped again, on UD-IQ4_XS: the slowdown is gone, and they gain nothing (2026-12-11)

[VRAM the CPU writes](#vram-the-cpu-writes) found the GPU's experts twice as slow in mapped buffers past about 2,900
experts of the 8-bit file (9.7 GB), and the app and `chat.sh` start this model with `KEYHOLE_BAR=0` since. Again on
release 0.1.9's engine, UD-IQ4_XS as the app starts it (`ENV` of [docs/benchmarks.md](../../docs/benchmarks.md) with
`KEYHOLE_BAR` 0 or 1, and `KEYHOLE_TIMES=1`), the code reply of 3,000 tokens, in the order 0, 1, 1, 0, one sitting:

```
$E run $MUX $C4/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

| | mapped (`KEYHOLE_BAR=1`) | not mapped (`KEYHOLE_BAR=0`) |
|---|---|---|
| experts in VRAM at the load | 6,234 and 6,233 | 6,236 and 6,236 |
| written, tok/s | 240.28 and 246.24 | 246.67 and 247.64 |
| passes | 713 and 713 | 711 and 711 |
| a pass of 4 positions, ms: in all; the layers up to their picks; the shared and VRAM experts | 15.7, 15.2; 7.25, 7.25; 4.08, 4.09 | 15.2, 15.1; 7.26, 7.27; 4.08, 4.09 |
| a move that arrives late: packed, ms; until its copies are done | 0.95, 0.94; 0.95, 0.94 | 0.87, 0.87; 1.25, 1.25 |

- **The slowdown is gone.** With 6,233 experts mapped (some 10.6 GB, past the 9.7 GB of then), the GPU's experts take
  what they take unmapped, to the hundredth of a millisecond. What changed since 2026-12-04 (the files' packing, the
  driver, the engine's layout) was not looked into.
- **Mapped, nothing is faster.** A move is packed straight into its slot and is there 0.3 ms sooner, but nothing waits
  for it: this model's moves arrive late, on a thread of their own (4 of 688 jobs were packed while a run's layers were
  under way). Packing over the link takes 0.08 ms more a move, and the mapped buffers hold 2 or 3 experts fewer.
- **The text parts at a near tie.** With 2 or 3 experts fewer in VRAM, a few more are the CPU's, whose sums round
  otherwise, and the reply parts from the other after some 2,000 tokens (713 passes for 711), as a hot set of another size
  does ([results/drafting.md](../drafting.md#drafts-copied-from-the-context-a-file-written-again-at-240-toks-for-125-the-prompts-of-record-as-before-2026-12-04), "A hot set of another size moves a pick"). The gates, which run with the buffers
  mapped, print their hashes.

`KEYHOLE_BAR=0` stays in the app's and `chat.sh`'s words for this model: one moving part fewer, for no speed. Outputs
in `results/cache/lead/bar/` (not shipped).

### The GPU's share of a written pass's RAM experts, priced: some 4.6% of the writing at a long context (2026-12-13, not built)

Where VRAM holds few experts, the CPU's experts are what a written pass waits for. In a real session of Claude Code
on the engine (UD-Q5_K_M as the app starts it, `--ctx 262144` with `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`, 102 requests up to
153,251 tokens, 91,159 tokens written at 149.34 tok/s, `KEYHOLE_TIMES=1`), the GPU was idle until the CPU's sums for
160 s of the 610 s of writing. The CPU's link to RAM gives it some 66 GB/s, and the GPU's copies from RAM do not pass
through that link ([../writing.md](../writing.md#the-second-pass), "RAM that the GPU can read by itself"): so the GPU could fetch
a few of a layer's RAM experts over its own link and compute them while the CPU computes the rest. This section prices
that on the session's own numbers with copy times measured today. Nothing of it is built.

**What a written layer holds.** The session's log has, after each reply, the hand-off by run length and by the count
of the CPU's experts in a layer. Summed over the session (`python -I lab/shareprice.py LOG 610`; LOG is the session's
log, not shipped), us a layer:

| run length | layers | the CPU's experts a layer | the CPU's part | its experts | the GPU's experts | the GPU idle |
|---|---|---|---|---|---|---|
| 1 | 101,272 | 1.07 | 66.9 | 58.7 | 54.0 | 47.4 |
| 2 | 171,771 | 2.14 | 119.6 | 108.5 | 73.6 | 77.9 |
| 3 | 111,710 | 3.23 | 167.6 | 153.9 | 91.8 | 106.0 |
| 4 | 261,958 | 4.46 | 220.6 | 203.6 | 108.4 | 143.9 |
| 5 | 25,685 | 5.63 | 280.8 | 259.4 | 128.8 | 180.7 |
| 6 | 41,820 | 7.13 | 335.7 | 313.2 | 147.4 | 215.7 |
| 7 | 51,879 | 8.54 | 389.9 | 364.8 | 167.3 | 248.1 |
| 8 | 210,987 | 10.39 | 479.5 | 450.3 | 190.9 | 313.2 |
| all | 977,083 | 5.20 | 252.3 | 234.2 | 117.9 | 164.1 |

(A count of six experts or more is the CPU's experts' time over the session's 41.9 us an expert.)

**What a fetch takes.** `kbench dmashare 40` (`engine/src/bin/kbench/dmashare.rs`, one rig job): 1 GiB of RAM the
process allocated, taken by the GPU as the store's RAM is (`gpu::Importer`), and G experts of 2,301,952 bytes at random
places in it copied by the copy engine (`Dma::copy`) into VRAM; on the CPU's clock from the call to the CPU seeing the
copies' event, the median of 40; "beside": the copies given 30 us after a kernel that reads 192 MB of VRAM was
submitted. The call itself took 7.4 to 9.4 us.

| G | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| alone, us | 109.3 | 191.6 | 268.3 | 346.5 | 505.8 | 667.3 |
| beside a kernel reading VRAM, us | 146.9 | 265.2 | 373.1 | 454.1 | 614.0 | 776.4 |
| beside, GB/s | 15.7 | 17.4 | 18.5 | 20.3 | 22.5 | 23.7 |

Twelve threads reading 4 GB of locked RAM (as the CPU's experts read the store) read 65.9 GB/s alone, and 64.6, 64.3,
62.9 and 62.3 GB/s while the copy engine fetched 1, 2, 3 and 4 experts every 500 us: some 6 to 7% slower while the
copies run, not the 18% of copies at their full rate (28.8 GB/s, [../writing.md](../writing.md#the-gpus-part-of-a-written-token-kernel-by-kernel)).

**The price.** `lab/shareprice.py` takes each (run length, count) of the table above: before, a layer after its picks
waits for the larger of the GPU's experts and the CPU's part; with g of the CPU's n experts given to the GPU, the CPU
sees the picks and calls the copy engine (5 us), the copies take the "beside" time of g, the CPU tells the GPU (10 us),
the GPU computes them after its own VRAM experts (5 us an expert; the runs of this file's VRAM experts took 3.0 to 3.4
us an expert), while the CPU computes the other n - g, 1.07 times slower for as long as the copies run; every layer
of a run length where the share is on pays 8 us more for its dispatch and wait, and a run length where it saves
nothing keeps it off. The best g for each:

| runs of | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| us a layer saved | (off: -5.5) | 2.4 | 9.7 | 19.2 | 31.4 | 37.5 | 53.5 | 76.6 |
| s of the session | | 0.42 | 1.08 | 5.04 | 0.81 | 1.57 | 2.77 | 16.16 |

27.85 s of 610: **4.6% of the writing**, most of it in runs of 4 and 8 positions. With nothing paid for the share's
dispatch, 5.8%; with copies at the "alone" times, 7.3%; with the CPU 1.2 times slower while the copies run, 2.0%; with
copies a third slower than measured (200 us for one, 120 more each), 2.5% (the same command with `COPIES SLOW OVER`
after 610). So it pays where runs are long and the CPU's experts many: at the load of a long context, on a file whose
experts are large. The same model on single replies' own tables (`run` prints the hand-off table too; the runs of
[long-context-history.md](long-context-history.md#the-caches-size-against-the-experts-it-keeps-in-vram-under-3-on-ud-q5_k_m-2026-12-13), "The cache's size against the experts it keeps in VRAM"): 4.0% and 2.5% of the writing for a
reply of 600 tokens drawn at 106,000 positions where RAM served 17.1% of the picks, 0.7% for one of 400 tokens at
128,000 where it served 9.9%.

**What it needs, by the code as it is.**

1. **The store's RAM taken by the GPU.** `direct.rs` takes it for a long read, in pieces of a GiB up to `RAM_GB` (14 GB
   of UD-Q5_K_M's 16.3), on a thread of its own (5 to 7 s, a reply beside it some 5% slower). The share would take it
   the same way and give the GPU only experts whose slots lie in the part taken; the store already holds back its
   writes into a slot the GPU may still read (`Store::gpu_reading`).
2. **The experts laid out as the GPU's K-quant kernels read them.** The copy engine copies an expert's bytes as RAM
   holds them into a slot of VRAM, and a kernel splits them into the packing the VRAM experts have
   (`kquant_kernels.rs`: each block's body, then its tail). `direct.rs`'s `KSPLIT` does this for IQ4_XS, Q4_K and Q5_K;
   UD-Q5_K_M's down is Q6_K (its body the first 208 bytes of a block, its tail its d), which no kernel lays out yet.
3. **The written run.** On a layer's picks the CPU gives the GPU g of its experts by a rule of the run length and the
   count (the table above: none in runs of one position); writes a table of the share's picks for the GPU in the VRAM
   experts' `routed` form (the share's experts at their slots, every other pick none); calls the copy engine with an
   event; and sets the share's event once the copies' is set (an event set by the copy engine's queue is not one
   wgpu's queue may wait on). The layer's commands, and those of the runs made ahead, have after the VRAM experts a
   wait for that event, the VRAM experts' kernels bound to the share's slots and table, and the share's sum added to
   the layer's beside the CPU's. The CPU leaves those experts out of its own call.

**Exactness.** The GPU's K-quant kernels and the CPU's do not give the same bits for an expert (`results/files.md`:
within 1e-5), so a run's sums would follow the share's rule as they follow the hot set. It would be behind a switch,
off unless set, the gates run with it off as they are, and with it on a `--still` gate of its own.

**Not checked.** The model takes each (run length, count)'s mean, not each layer's; the share's own kernels were not
timed (5 us an expert taken from the VRAM experts'), nor the CPU's 10 us to relay the copies' end; the copies were
timed from RAM the process allocated, not the store's own, beside a kernel reading VRAM rather than the VRAM experts'
kernels, and not beside the moves, whose leavers the same copy engine copies (a share's copy given behind them waits);
the CPU's time an expert was taken as the same whatever the count. Measured in November on Flash-Next's 4-bit experts
(2,764,800 bytes), a share of a layer's RAM experts copied after its picks lost (one expert a submission 160 us alone
and 250 to 360 beside a queue reading VRAM, where the CPU computed a layer's RAM experts in 130 to 185 us); here a pass
of eight positions leaves the CPU 450 us of experts a layer, which is what makes room for the copies. The session and
the runs priced here predate the cheaper call of the CPU's experts (the next section): with it the CPU's part of a
layer is shorter by some of its call's cost, the GPU waits less, and the share would save somewhat less than priced.

### The GPU's share of a written pass's RAM experts, built: no gain on the same text (2026-12-13)

The share priced in the section before was built behind a switch, `KEYHOLE_GPU_SHARE=N` (a module of its own and hooks
in the written run's CPU part, its commands and the load), measured as below, and taken out: the engine as shipped
has none of it, and the commands below that set its switches ran on that build. At the load the GPU takes the store's RAM as its own (`direct.rs`, `take_now`: 13.9 GB
in 13 pieces in 3.0 to 3.9 s at `--vram-gb 9`, 10.7 GB in 10 pieces in 1.6 s at the app's load of a context of 262,144,
where the driver took no more). In a run of 3 positions or more (`KEYHOLE_GPU_SHARE_FROM`), once the CPU has a layer's
picks it gives the GPU up to N of its RAM experts, the most picked first, as many as end the layer soonest by
measured times (the copies', the CPU's experts', the GPU's own); the copy engine copies them from RAM into VRAM as
the file stores them, and the VRAM experts' kernels compute them, Q6_K read as stored (`kquant_kernels::as_stored`,
the same weights and so the same bits as VRAM's layout gives) and the down adding into the VRAM experts' sum
(`experts_out_adding`). UD-IQ4_XS's layers are laid out from a room by `direct.rs`'s kernel instead. The CPU leaves
the GPU's experts out of its own sum.

The parts, in order of a layer: the CPU sees the picks, chooses (`Sharing::give`: the experts RAM holds whole in the
RAM the GPU took, the most picked first, ties by id), writes the share's routed table into VRAM it writes, and gives
the copy engine the experts' bytes with an event; a thread of its own sees that event and sets the layer's event
for the GPU's queue, which cannot wait on one the copy engine sets. The layer's commands (`encode_layer`, so the runs
made ahead too) have, after the VRAM experts, a wait for that event and a pass of the share's two kernels, four rows
a workgroup. A layer where the CPU gives nothing sets the event at once and writes no table when the last one held
no pick.

**The bits.** With the switch off every gate prints its hash (below). With it on, the Q5 gate in runs of 8 with the
share in every layer it may (`KEYHOLE_GPU_SHARE=3 KEYHOLE_GPU_SHARE_FROM=1 KEYHOLE_GPU_SHARE_RULE=all`, 12.9% of all
picks computed by the share, 14.04 experts a token): all 1,840 picks the same, KL −2.2e-10, the same most likely
token at 46 of 46, `404f834f37e19379` on five runs of four builds (the layout from a room and the files' form read
as stored both gave it); a token at a time (18.3% of the picks) `7bdd0800297f59f4`, in runs of 4 (15.0%)
`1d513f6ed2cd6f3e`, each with every pick and the same KL. UD-IQ4_XS, its layers laid out from the room: all 1,840 picks, KL −1.0e-9, `49f373948dd4cba4` in runs of 8 (6.9% of the picks).
A run's bits now follow which experts went where: a run of 8 and eight steps do not give the same bits with the
switch on.

```
KEYHOLE_GPU_SHARE=3 KEYHOLE_GPU_SHARE_FROM=1 KEYHOLE_GPU_SHARE_RULE=all $E verify $MU5 $C4/warm-wiki-300.bin $CQ/q5km/model-check-prose.bin --vram-gb 9 --still [--batch 8 | --batch 4]
```

**The speed.** The code reply of record at the app's load (4,069 experts in VRAM, the command of the section
before with `KEYHOLE_TIMES=1`, `[KEYHOLE_GPU_SHARE=3]`, and `--tokens 1500` or `1100`), each set of runs one rig job.
On 1,500 tokens it looked like a gain: 181.56, 179.20 and 180.76 tok/s for 168.58, 166.32 and 170.41 without (off,
on, on, off, off, on), the GPU idle until the CPU's sums 1.04 to 1.10 ms a token for 1.46 to 1.58. But the text
parts at token 1,178: the share's sums round otherwise, a near tie goes the other way, and the 322 tokens after it
are other tokens in 380 passes for 384. On the same text, the first 1,100 tokens (272 passes in every run):

| runs (one rig job each, in this order) | tok/s | ms a pass | the GPU idle until the CPU's sums, ms a token |
|---|---|---|---|
| off, G=3, G=2, G=4, G=3 with copies 200/140 us, off, G=3 | 182.24; 182.27; 184.95; 184.62; 183.12; 187.20; 185.81 | 22.16; 22.18; 21.85; 21.89; 22.07; 21.59; 21.77 | 1.16; 1.12; 1.06; 1.07; 1.10; 1.04; 1.03 |
| off, the share from runs of 6, from 8, from 6 with copies 250/180, off, from 6 | 180.68; 175.25; 176.92; 177.73; 180.49; 176.66 | 22.36; 22.95; 22.81; 22.74; 22.37; 22.78 | 1.20; 1.31; 1.28; 1.26; 1.20; 1.28 |
| off, the share's commands with no expert given (copies of 99,999 us), G=3, off, the same, G=3 | 186.65; 182.00; 183.05; 185.98; 180.60; 185.56 | 21.64; 22.20; 22.06; 21.65; 22.28; 21.75 | 1.04; 1.16; 1.09; 1.05; 1.19; 1.04 |

At `--vram-gb 7.6` (3,301 experts in VRAM, as a long context leaves them), the same 1,200 tokens (off, G=3, three
times): 174.47, 171.92 and 175.48 tok/s off, 169.82, 170.40 and 175.30 on; 23.14, 23.48 and 23.02 ms a pass off,
23.62, 23.52 and 22.88 on (297 passes off, 299 on: the head's drafts differ a little with the sums).

With the day's other work merged (`direct.rs`'s scratch below half of the experts, the cheaper call of the CPU's
experts), against the engine of that main as built and this build without the switch, one rig job each
(main, off, on, main, on, off): on 1,500 tokens 172.75, 172.81, 169.74, 172.69, 167.79 and 171.26 tok/s (the share's
text parting at token 1,431, 391 passes for 381); on the same 1,100 tokens 179.23, 182.37, 184.02, 186.21, 185.13 and
185.90 (272 passes with the share, 273 without).

**Why.** The last rows of the table take it apart. The share's commands alone, with no expert ever given, cost a pass 0.56 to
0.63 ms (22.20 and 22.28 for 21.64 and 21.65): the GPU idle 0.12 to 0.14 ms a token longer (each layer's wait for its
event, a pass, and two kernels whose workgroups find no pick) and the CPU's encoding 0.10 to 0.12 longer (0.62 for
0.50 to 0.52 ms a token). Giving experts then wins back 0.14 to 0.53 ms of it (22.06 and 21.75): the GPU took 5.83
experts a token, 2.6% of the picks, and the CPU's experts took 1.26 to 1.30 ms a token for 1.41 to 1.44, but each of
its own slower beside the copies (42.5 to 43.0 us an expert for 39.4 to 39.9) and its part 0.08 ms a token longer for
choosing and giving them (`asking the store` 0.14 for 0.06). The copies were not slow: from the CPU's call to the
copy engine's event seen, 130, 208 and 288 us for 1, 2 and 3 experts (2,112, 1,274 and 587 copies), under `kbench
dmashare`'s 147, 265 and 373 beside a kernel. More experts a layer did not help (G=4 and 6: 170.67 and 170.77 tok/s
on 1,500 tokens, for 174.10 and 174.53 off and 182.49 with G=3, the text parting at token 1,241), nor the share in
long runs alone.

**Tried: the share after the layer's join.** The GPU's wait for the copies, and its pass, were taken out: the CPU
sets its own event once the copies are done (it sees the copy engine's event itself), and the share's kernels go at
the start of the next layer's first pass, behind the join, whose wait then makes all memory seen (as the copy
engine's copies need). Encoding cost nothing more (0.52 to 0.53 ms a token for 0.51), but the share now ran on the
critical path behind the CPU's sum, and the stronger join made the layers up to their picks 1.81 to 1.86 ms a token
for 1.61: on the same 1,100 tokens 179.04 and 173.38 tok/s with G=3, 177.32 with no expert given, for 185.74 and
182.60 off (one rig job: off, G=3, none given, off, G=3, G=4 at 173.70). Taken out again. Nor did making the commands
of every run length ahead (`KEYHOLE_MADE_RUNS=8`, which takes the encoding off the CPU's way): 184.59 tok/s with the
share and 186.56 without, for 184.92 and 186.46 and 184.82 as built (one job: off, off made ahead, share made ahead,
share, off).

**What it would take.** The share's experts saved the CPU 0.14 to 0.16 ms a token of its experts' 1.41 to 1.44, and
its fixed parts cost about as much. A share without them would gain some 1.5 to 2.5% here, and more only where layers
hold more RAM experts than the code reply's at this load (5.8 experts a token went to the GPU, 2.6% of the picks);
the CPU's experts' 8% slowdown beside the copies stays whatever the form. Not built: the copy engine's event set straight on the GPU's queue (Vulkan does not allow it across queues; a
semaphore splits the submission, 49 us), and a kernel spinning on a word in RAM for the copies, which would leave the
copy engine's writes unordered against the kernels' reads.

**Not checked:** a long context's load itself (`--vram-gb 7.6` stands in for it), a real session, drawn text,
Flash-Next, the 8-bit file and the 4-bit-experts file (whose experts the share does not take: IQ4_NL and Q8_0),
another card or CPU, the share on a prompt's short pieces (runs of up to 8 positions go through it as written runs
do). The rule's times are this PC's, measured on UD-Q5_K_M.

Taken out: no gain to keep it for, and some 900 lines of hooks in the written run. Outputs in
`results/cache/gpushare/` (not shipped).

## Qwen3.8-Flash-Next: numbers

**Status:** The main notebook for the model, written in order from 2026-11-25: its control on llama.cpp, the engine's first stages, exact mode, never waiting, real sessions, the drafting head and the context's checkpoints. Each section holds the state of its own day: the head, "researched, not in the engine" in its section's title, is on by default in `qwen` since 2026-11-30 (the last point of "The head in a session"). Kernel work continues in [../writing.md](../writing.md#the-gpus-part-of-a-written-token-kernel-by-kernel). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

In this file: [The control](vs-llamacpp-history.md#the-control-qwen38-27b-on-llamacpp-all-in-vram) · [Stage 1](exactness-history.md#stage-1-the-model-runs-in-our-engine-and-equals-the-labs-reference) · [Never waiting for the SSD](../quality.md#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact) · [Exact mode's SSD part](../placement.md#exact-modes-ssd-part-what-was-gained-and-what-the-drive-will-not-give) · [Real sessions](../placement.md#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram) · [The head](../drafting.md#the-head-that-proposes-further-tokens-researched-not-in-the-engine) · [Images](clients-history.md#images-researched-the-encoder-is-in-the-engine-not-yet-joined) · [Checkpoints](../long-context.md#the-context-goes-back-checkpoints-of-the-recurrent-state)

The model to run from 2026-11-25; the engine now runs Qwen4-35B-A3B beside it
([../writing.md](../writing.md#qwen4-35b-a3b-on-the-engine-the-gate-and-the-first-speeds)). What the model is:
`docs/qwen4exp.md`. This file holds what was measured, and what is only computed is
marked so. Downloads: `results/files.md`.

### What holds today

What still stands from the sections below, as of 2026-12-11. The page of record for the day's numbers is [now-to-0.1.25.md](now-to-0.1.25.md) ("Qwen3.8-Flash-Next" and "The defaults"); where it, [../vs-llamacpp.md](../vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23) or [docs/modes.md](../../docs/modes.md) has a later or other number than this file, both are given.

**The model and where its experts sit.** 48 layers of 512 experts, ten picked a token beside a shared expert ([docs/qwen4exp.md](../../docs/qwen4exp.md), section 3); the 4-bit file (IQ4_NL) is 102 GB, its routed experts 68 GB. A token reads 4.61 GB of fixed weights, all in VRAM, and 480 experts of 2.76 MB ([What a token reads](../writing.md#what-a-token-of-the-big-model-reads-computed-from-the-files-table-of-tensors)). VRAM holds what room is left: 2,307 to 2,775 experts at the loads of 2026-12-04 with the drafting head ([Copied drafts never waiting](../drafting.md#copied-drafts-never-waiting-off-by-default-on-both-models-2026-12-04)). 24 GB of locked RAM hold 8,642 ([24 GB of RAM](../placement.md#24-gb-of-ram-for-the-experts-instead-of-20)). The rest of the 24,576 are read from the drive when a token picks them.

**The modes** (what each promises today: [docs/modes.md](../../docs/modes.md)):
- `qwen`, the default: never waiting. While the model writes, a pick whose expert is in neither VRAM nor RAM is stood in for by the best expert memory holds, with its own weight, and read behind; a layer's heaviest missing pick is still waited for; a prompt is routed exactly ([Never waiting for the SSD](../quality.md#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact)). A written token moves 8 experts into VRAM ([Real sessions](../placement.md#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram)). The drafting head, three drafts a pass, is on where its file is since 2026-11-30 ([The head](../drafting.md#the-head-that-proposes-further-tokens-researched-not-in-the-engine)).
- `qwen-exact`: every expert computed, a token waits for the drive, 2 moves a token, with the head. Its output is the lab's 32-bit reference's (46 tokens: all 2,208 picks, KL 1.3e-9, [Stage 1](exactness-history.md#stage-1-the-model-runs-in-our-engine-and-equals-the-labs-reference)) until the first near tie: on 2,150 tokens none of the first 1,845 tokens' picks differed ([The indexer](../exactness.md#the-indexer-past-2050-positions-the-engine-attends-as-the-model-does)). Drafts copied from the context are on wherever a pass writes exactly ([Drafts copied from the context](../drafting.md#drafts-copied-from-the-context-a-file-written-again-at-240-toks-for-125-the-prompts-of-record-as-before-2026-12-04)).
- Measured here and in no launcher: `qwen-fast` (wait for the heaviest missing pick only at a weight of 0.16 or more), `--draft 6`, the head's list (`KEYHOLE_HEAD_LIST`), copied drafts never waiting (`KEYHOLE_LOOKUP=1`). The other words (`qwen-lean`, `qwen-fixed8`, `qwen-q8`) are measured in other records; [docs/modes.md](../../docs/modes.md) lists them.

**The speeds that stand** (with the head unless said):
- The code reply (250 tokens after the 1,354-token code prompt), never waiting: 66.78 tok/s on 2026-12-04 at night in [../../docs/benchmarks.md](../../docs/benchmarks.md) (from [../writing.md](../writing.md#the-gpus-part-of-a-written-token-kernel-by-kernel)); this file's latest are 63.88, 64.29 and 62.35 the same day ([The head's drafts over a list](drafting-history.md#the-heads-drafts-over-a-list-of-tokens-faster-on-the-code-reply-not-on-prose-or-with-the-adapter-2026-12-04), without the list), and 50.6 to 50.9 without the head (2026-11-30, [The head](../drafting.md#the-head-that-proposes-further-tokens-researched-not-in-the-engine)). [../vs-llamacpp.md](../vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23) ran it later: 69.74 on 2026-12-05, 68.51 on 2026-12-08 (61.47 over 3,000 tokens).
- Exact: 22.8 to 23.5 tok/s without the head ([A token outside the drive](#a-token-outside-the-drive-the-gpus-part-short-runs-a-steps-moves), 2026-11-25, the figure [docs/modes.md](../../docs/modes.md) gives); with the head 34.29 on 300 tokens, not pinned, under a download ([Deeper passes](drafting-history.md#deeper-passes-where-the-head-is-sure-faster-on-one-reply-not-where-it-counts), 2026-12-04); in [../vs-llamacpp.md](../vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23) 36.99 (2026-12-05), 42.92 over 250 tokens and 36.00 over 3,000 (2026-12-08).
- Claude Code sessions: 53.8 tok/s on 2026-12-04 ([../../docs/benchmarks.md](../../docs/benchmarks.md)); 46.9 with the head and 42.0 without on 2026-11-30, sessions of different work ([The head](../drafting.md#the-head-that-proposes-further-tokens-researched-not-in-the-engine)). The scripted session drawn as the server draws: 45.1 on average ([Deeper passes](drafting-history.md#deeper-passes-where-the-head-is-sure-faster-on-one-reply-not-where-it-counts), 2026-12-04).
- Reading the code prompt: 148 to 155 tok/s here ([A long prompt](reading-history.md#a-long-prompt-a-quarter-faster-and-the-drive-under-it), 2026-11-26); 190.36 on release 0.1.5's engine ([../reading.md](../reading.md#where-a-prompts-time-goes-and-what-could-halve-it), 2026-12-09); 213.25 in [../vs-llamacpp.md](../vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23) (2026-12-08).
- llama.cpp on the same file: 5.1 tok/s here (b12675); 5.28 in [../vs-llamacpp.md](../vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23) (b12977, 2026-12-05), where Keyhole wrote 13.2 times as fast never waiting and 7.0 times exact.

**How far never waiting is from exact.** Picks stood in for: 5.7% on the code reply ([Copied drafts never waiting](../drafting.md#copied-drafts-never-waiting-off-by-default-on-both-models-2026-12-04)); 5.2% of a Claude Code session's without the head, 5.9 and 6.7% with it ([../../docs/benchmarks.md](../../docs/benchmarks.md)). On exact's kept 250 tokens, 2026-12-04: the code reply 242 of 249 positions with exact's most likely token, KL 1.47e-2; prose 237 of 249, 2.22e-2 (the same section). [../../docs/benchmarks.md](../../docs/benchmarks.md) gives the code reply's KL as 1.58e-2 without the head and 1.63e-2 with it; [docs/modes.md](../../docs/modes.md) 240 to 244 of 249 and 1.5e-2, prose 233 and 2.7e-2 (earlier runs). Fifteen small tasks: exact's final answer in all fifteen, in 25 to 29% less time ([Tasks](../quality.md#tasks-answered-by-the-big-model-a-small-check)).

**What the head and the moves gave.** The head: the code reply 60.3 to 61.3 tok/s against 50.6 to 50.9 never waiting (2026-11-30); exact, the scripted session 18.6 to 22.6 at temperature 0 and 6% drawn. The moves: 8 a token never waiting took VRAM's share of a session's written picks from 40.1% to 49.7% (25.7 to 27.3 tok/s); the copy engine 55.3 against 53.6 (2026-12-01); packing straight into VRAM 63.1 against 60.9 (2026-12-02); the checking run in halves 54.7 ms a pass against 56.9 in one piece ([A pass's checking run](../writing.md#a-passs-checking-run-part-by-part-the-cpus-experts-set-its-pace-2026-12-04)).

**What limits it.**
- RAM's rate: the CPU's experts take 27.8 ms of a 53 ms pass of four, at 44.6 to 44.8 us an expert against a floor of 44.0 at 62.8 GB/s ([A pass's checking run](../writing.md#a-passs-checking-run-part-by-part-the-cpus-experts-set-its-pace-2026-12-04)); RAM gives 61 to 63 GB/s however read ([../../docs/benchmarks.md](../../docs/benchmarks.md)).
- The moves' packing: the draft steps still wait 0.75 to 0.86 ms a pass for it ([The moves packed straight into VRAM](../writing.md#the-moves-packed-straight-into-vram-about-3-more-with-the-head)).
- The drive: a layer missing n experts waits 0.23 + 0.47 n ms, 12.4 to 15.7 ms of an exact token ([Exact mode's SSD part](../placement.md#exact-modes-ssd-part-what-was-gained-and-what-the-drive-will-not-give)). The file read 6.5 GB/s when new ([The experts' bytes](#the-experts-bytes-kernels-and-one-store-for-both-models)); the drive ages it: 6.3 GB/s just after it was written again, 5.1 a day or two later ([../../docs/benchmarks.md](../../docs/benchmarks.md)).
- In sessions a reply starts with another text's experts in VRAM; the longer the context, the fewer experts VRAM holds ([Real sessions](../placement.md#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram); [../../docs/benchmarks.md](../../docs/benchmarks.md)).

**Measured and not built or not kept.**
- Each expert in one piece in the file: one read of 2,764,800 bytes 0.77 to 0.85 ms, three of 921,600 0.70 to 0.79; not written ([Exact mode's SSD part](../placement.md#exact-modes-ssd-part-what-was-gained-and-what-the-drive-will-not-give)).
- Reading ahead on the next layer's router: 20.3 tok/s for 21.6; the router's runners-up read ahead: -0.1 to +0.2 tok/s at best; guessing from the same token's last use: 2.2 of 25.6 misses caught for 11.8 reads (the same section).
- Leaving a missing expert out and rescaling the other nine: KL 5.2e-2 on the code reply for 2.3e-2 ([Never waiting for the SSD](../quality.md#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact)).
- `qwen-fast`: the scripted session at 35.7 and 35.4 tok/s for 29.7 and 29.3, but 3 to 5 of its 8 replies cut where the default cut 0 or 1; out of the launchers ([A written token kernel by kernel](#a-written-token-kernel-by-kernel-the-first-rewrite-in-work)).
- The copies out of VRAM on a compute queue: 52.7 and 52.6 tok/s for 54.1 and 55.8 ([The moves on the copy engine](../writing.md#the-moves-on-the-copy-engine-about-3-with-the-head)); packing with streaming stores: 3.94 ms for 3.43 ([The moves packed straight into VRAM](../writing.md#the-moves-packed-straight-into-vram-about-3-more-with-the-head)).
- `--draft 6`: the code reply 67.4 tok/s for 64.3, but 2% slower with the Swift adapter and the session 44.5 and 41.2 for 45.1; a gate on the measured price, taken out: sessions 44.8, 43.4 and 45.7 ([Deeper passes](drafting-history.md#deeper-passes-where-the-head-is-sure-faster-on-one-reply-not-where-it-counts)).
- The mask before B's experts: the layers 41.51 ms a pass for 42.07, inside the runs' spread; B computing A's experts first: 18.07 ms for 17.78 ([A pass's checking run](../writing.md#a-passs-checking-run-part-by-part-the-cpus-experts-set-its-pace-2026-12-04)).
- The head's list, off unless set: the code reply 66.26 to 67.16 tok/s for 62.35 to 64.29, but prose keeps fewer drafts (2.64 to 2.74 a pass) ([The head's drafts over a list](drafting-history.md#the-heads-drafts-over-a-list-of-tokens-faster-on-the-code-reply-not-on-prose-or-with-the-adapter-2026-12-04)).
- Copied drafts never waiting, off: the code reply 59.60 tok/s for 60.16 and KL 2.04e-2 for 1.47e-2; the session 39.9 and 41.8 for 42.8 and 44.3 ([Copied drafts never waiting](../drafting.md#copied-drafts-never-waiting-off-by-default-on-both-models-2026-12-04)).

**Overtaken.** Exact's 17.3 tok/s ([Stages 2 and 3](placement-history.md#stages-2-and-3-experts-in-the-tiers-exact-17-to-18-toks)), 19.8 ([Prompts in batches](reading-history.md#prompts-in-batches-exact-100-toks-and-why-replies-gained-little)), 21.1 ([24 GB of RAM](../placement.md#24-gb-of-ram-for-the-experts-instead-of-20)) and 21.5 ([Exact mode's SSD part](../placement.md#exact-modes-ssd-part-what-was-gained-and-what-the-drive-will-not-give)) by 22.8 to 23.5 ([A token outside the drive](#a-token-outside-the-drive-the-gpus-part-short-runs-a-steps-moves)). Never waiting's 28 to 30 ([Never waiting for the SSD](../quality.md#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact)), 31.7 and 34.0 (the sections after it), and 37.7 to 38.9 in [A written token kernel by kernel](#a-written-token-kernel-by-kernel-the-first-rewrite-in-work), by the head's sections from 2026-11-30 on. Prompt reading's 103.3 ([Prompts in batches](reading-history.md#prompts-in-batches-exact-100-toks-and-why-replies-gained-little)) by 148 to 155 ([A long prompt](reading-history.md#a-long-prompt-a-quarter-faster-and-the-drive-under-it)) and 190.36 on release 0.1.5's engine ([../reading.md](../reading.md#where-a-prompts-time-goes-and-what-could-halve-it)). llama.cpp's 5.1 by 5.28 ([../vs-llamacpp.md](../vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23)). The head section's title and its first readings in sessions by its own last point (on by default since 2026-11-30). "A step moves nothing" never waiting, by 8 moves in the same section ([Real sessions](../placement.md#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram)). [Images](clients-history.md#images-researched-the-encoder-is-in-the-engine-not-yet-joined): "not yet joined" by [docs/qwen4-vision.md](../../docs/qwen4-vision.md) (2026-11-26: the join and pictures in the server built). [The indexer](../exactness.md#the-indexer-past-2050-positions-the-engine-attends-as-the-model-does)'s context of 49,152 at most, by contexts up to 131,072 ([docs/modes.md](../../docs/modes.md)). [Not measured yet](#not-measured-yet): tasks are answered in [Tasks](../quality.md#tasks-answered-by-the-big-model-a-small-check), batches of 64 and 1,024 were held against the lab in [The indexer](../exactness.md#the-indexer-past-2050-positions-the-engine-attends-as-the-model-does) and [A long prompt](reading-history.md#a-long-prompt-a-quarter-faster-and-the-drive-under-it), and long Claude Code sessions are in [../../docs/benchmarks.md](../../docs/benchmarks.md).

**Not checked.** Flash-Next's speeds after 2026-12-08: [../../docs/benchmarks.md](../../docs/benchmarks.md)'s Flash-Next section was not checked again on 2026-12-11, and [../vs-llamacpp.md](../vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23) ran Flash-Next for releases 0.1.3 and 0.1.4 (2026-12-08) but not for 0.1.5 or 0.1.8, whose engine printed its gate's hash `f6619eb5c28cdb77` only; exact mode's speeds predate the last kernel work ([docs/modes.md](../../docs/modes.md)). The prose reply with the head since its last change, and a Claude Code session with the copy engine and the packing into VRAM. Copied drafts in `qwen-exact`, whose room of 170 experts was not weighed. Why 0.1.4's two never-waiting runs were 24% apart, and why 3,000 tokens write slower than 250 ([../vs-llamacpp.md](../vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23)). Video and image prompts past 2,050 positions ([Images](clients-history.md#images-researched-the-encoder-is-in-the-engine-not-yet-joined)); going back in a Claude Code session at 27,000 tokens ([The context goes back](../long-context.md#the-context-goes-back-checkpoints-of-the-recurrent-state)).

### The sections, by date

| Date | Section | Result | Standing |
|---|---|---|---|
| 2026-11-25 | [The control: Qwen3.8-27B on llama.cpp](vs-llamacpp-history.md#the-control-qwen38-27b-on-llamacpp-all-in-vram) | the dense sibling at 31.8 tok/s, about 60 on code with its head | history (the 27B is archived) |
| 2026-11-25 | [The big model on llama.cpp: 5 tok/s](vs-llamacpp-history.md#the-big-model-on-llamacpp-5-toks) | 5.1 tok/s, b12675 | overtaken by [../vs-llamacpp.md](../vs-llamacpp.md#keyhole-and-llamacpp-on-the-same-pc-the-same-files-and-the-same-prompt-2026-12-05-and-2026-12-16-keyhole-also-2026-12-08-to-2026-12-23) (5.28, b12977) |
| 2026-11-25 | [What a token of the big model reads](../writing.md#what-a-token-of-the-big-model-reads-computed-from-the-files-table-of-tensors) | 5.94 GB a token, 4.61 fixed (computed) | holds; its speed forecast overtaken by the measurements |
| 2026-11-25 | [The text side](../exactness.md#the-text-side-tokens-in-and-out-equal-to-llamacpps) | 237 of 237 texts cut as llama.cpp cuts them | holds |
| 2026-11-25 | [Stage 1](exactness-history.md#stage-1-the-model-runs-in-our-engine-and-equals-the-labs-reference) | all 2,208 picks the lab's, KL 1.3e-9 | holds (the gate); its 2.9 tok/s history |
| 2026-11-25 | [Stages 2 and 3](placement-history.md#stages-2-and-3-experts-in-the-tiers-exact-17-to-18-toks) | exact at 17.3 tok/s | overtaken by A token outside the drive |
| 2026-11-25 | [What each tier policy would serve](placement-history.md#what-each-tier-policy-would-serve-from-recorded-routing) | the prompt's moves: VRAM's share 28.8% to 54.2% (replay) | history (built in Prompts in batches) |
| 2026-11-25 | [What routing looks like](../placement.md#what-routing-looks-like-flat-weights-half-predictable-picks) | 90% of a layer's weight needs 8.8 of the ten | holds |
| 2026-11-25 | [The experts' bytes](#the-experts-bytes-kernels-and-one-store-for-both-models) | the new file read at 6.5 GB/s | holds; the rate falls as the file ages ([../../docs/benchmarks.md](../../docs/benchmarks.md)) |
| 2026-11-25 | [Prompts in batches](reading-history.md#prompts-in-batches-exact-100-toks-and-why-replies-gained-little) | a prompt at 103.3 tok/s | overtaken by A long prompt |
| 2026-11-25 | [The indexer](../exactness.md#the-indexer-past-2050-positions-the-engine-attends-as-the-model-does) | 2,150 tokens: no pick differs in the first 1,845 | holds; its context cap overtaken |
| 2026-11-25 | [What never waiting would stand in for](quality-history.md#what-never-waiting-would-stand-in-for-from-the-long-passs-routing) | 6.6% of picks stood in for (replay) | history (measured in the next section) |
| 2026-11-25 | [Never waiting for the SSD](../quality.md#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact) | 29.5 tok/s, KL 2.3e-2 | the rule holds; the speed overtaken |
| 2026-11-25 | [24 GB of RAM for the experts](../placement.md#24-gb-of-ram-for-the-experts-instead-of-20) | never waiting 31.7 tok/s, 4.8% stood in for | the setting holds; the speeds overtaken |
| 2026-11-25 | [Exact mode's SSD part](../placement.md#exact-modes-ssd-part-what-was-gained-and-what-the-drive-will-not-give) | a layer waits 0.23 + 0.47 n ms | holds; its speeds overtaken |
| 2026-11-25 | [A token outside the drive](#a-token-outside-the-drive-the-gpus-part-short-runs-a-steps-moves) | exact 22.8 to 23.5 tok/s | holds for exact without the head; never waiting's 34.0 overtaken |
| 2026-11-26 | [A long prompt](reading-history.md#a-long-prompt-a-quarter-faster-and-the-drive-under-it) | a cold prompt at 148 to 155 tok/s | overtaken by [../reading.md](../reading.md#where-a-prompts-time-goes-and-what-could-halve-it) (190.36 on release 0.1.5's engine) |
| 2026-11-26 | [Real sessions](../placement.md#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram) | 8 moves: 49.7% of written picks in VRAM | holds |
| 2026-11-26 on | [A written token kernel by kernel](#a-written-token-kernel-by-kernel-the-first-rewrite-in-work) | the scripted session 30.8 tok/s; `qwen-fast` dropped | overtaken by the head's sections; continued in [../writing.md](../writing.md#the-gpus-part-of-a-written-token-kernel-by-kernel) |
| not dated | [Tasks answered by the big model](../quality.md#tasks-answered-by-the-big-model-a-small-check) | 30 of 30 solved | holds (one run of each mode) |
| 2026-11-26 to 2026-11-30 | [The head that proposes further tokens](../drafting.md#the-head-that-proposes-further-tokens-researched-not-in-the-engine) | the code reply 60.3 to 61.3 tok/s with it | holds (its title overtaken in the section) |
| 2026-12-01 | [The moves on the copy engine](../writing.md#the-moves-on-the-copy-engine-about-3-with-the-head) | 55.3 tok/s against 53.6 | holds |
| 2026-12-02 | [The moves packed straight into VRAM](../writing.md#the-moves-packed-straight-into-vram-about-3-more-with-the-head) | 63.1 tok/s against 60.9 | holds |
| 2026-11-25 and 26 | [Images](clients-history.md#images-researched-the-encoder-is-in-the-engine-not-yet-joined) | the encoder 2.8e-5 from the lab | the encoder holds; "not yet joined" overtaken ([docs/qwen4-vision.md](../../docs/qwen4-vision.md)) |
| 2026-11-26 | [The context goes back](../long-context.md#the-context-goes-back-checkpoints-of-the-recurrent-state) | a changed reply read again in 0.97 s for 31.61 | holds |
| 2026-12-08 | [The going-back gate's rare failure](../long-context.md#the-going-back-gates-rare-failure) | with the read-back, 68 of 68 trials as the first | holds |
| 2026-12-04 | [Deeper passes where the head is sure](drafting-history.md#deeper-passes-where-the-head-is-sure-faster-on-one-reply-not-where-it-counts) | the code reply +4.9%, the session no faster | negative (three drafts stay) |
| 2026-12-04 | [A pass's checking run, part by part](../writing.md#a-passs-checking-run-part-by-part-the-cpus-experts-set-its-pace-2026-12-04) | the CPU's experts 27.8 ms of a pass | holds |
| 2026-12-04 | [The head's drafts over a list of tokens](drafting-history.md#the-heads-drafts-over-a-list-of-tokens-faster-on-the-code-reply-not-on-prose-or-with-the-adapter-2026-12-04) | the code reply 3 to 7% faster, prose not | negative (off unless set) |
| 2026-12-04 | [Drafts copied from the context](../drafting.md#drafts-copied-from-the-context-a-file-written-again-at-240-toks-for-125-the-prompts-of-record-as-before-2026-12-04) | a file written again at 239.81 tok/s for 125.40 (Qwen4-35B-A3B) | holds (on where a pass is exact) |
| 2026-12-04 | [Copied drafts never waiting](../drafting.md#copied-drafts-never-waiting-off-by-default-on-both-models-2026-12-04) | the code reply 59.60 tok/s for 60.16 | negative (off) |
| not dated | [Not measured yet](#not-measured-yet) | five open items | overtaken in part (above) |

### The experts' bytes: kernels and one store for both models

The checks below
(`mxfp4.rs`, `store.rs`, `cpu.rs`, `kernels.rs`, `gguf.rs`, `lab/qwen_experts.py`).

- The CPU kernels are one code for both 4-bit formats (a scale and a table of 16 values
  per 32 weights); the store takes an expert's shape, format and activation from the
  file; a split model reads as one. An expert here is `down · (silu(gate·x) ⊙ (up·x))`,
  no bias, no clamp.
- In VRAM a matrix is split into its codes and its scales, as MXFP4's is, at no cost in
  bytes.

```
engine check MFLASH C/expert-check-qwen-numpy.bin        (made by: python lab/qwen_experts.py check MFLASH OUT 20 300)
engine kernels MFLASH
ssdprobe MFLASH --secs 4 raw8 line one layer
```

| | Qwen3.8-Flash-Next, IQ4_NL | gpt-oss-120b, MXFP4 |
|---|---|---|
| one expert against an independent numpy decoding | 2.53e-7 (and 8.07e-7 against the lab reference's expert) | 1.42e-6 |
| GPU, a layer's experts for one token | 10 experts, 27.6 MB, in 71 us: 390 GB/s | 4 experts, 53 MB, in 110 us: 480 GB/s |
| CPU, the same | 415 us: 66.7 GB/s | 56 to 63 GB/s (not repeated) |
| the drive on the model's file, 8 readers (not repeated) | **6.5 GB/s** | 3.0 to 3.2 GB/s |
| one expert waited for from the SSD (not repeated) | 0.65 ms | 3.57 ms |
| a layer's experts waited for (not repeated) | ten: 4.5 ms | four: 13.1 ms |

- **The freshly written file reads twice as fast as gpt-oss-120b's on the same drive.**
  That fits what section 13 of `results/archive/engine.md` suspected of gpt-oss's file, and it
  means the new model starts with the drive at full speed.
- gpt-oss unchanged, the runs: 42 tests; the hashes of record on gpt-oss-20b, on
  gpt-oss-120b `--still`, and both small-RAM gates; one chat of gpt-oss-120b before and
  after the merge in one job, 20.65 and 20.89 tok/s with identical output.
- Not built: a table of 3-bit levels for this model (`--small-ram` has run only on a
  synthetic file), kernels for a batch of positions.

### A token outside the drive: the GPU's part, short runs, a step's moves

After the SSD's part (main 2d39154, 2026-11-25, night); the
repeats on that build, 24 GB of RAM, 250 tokens, the hot set not pinned (the
launchers' way), one rig job for three or four runs.

```
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 [--moves N] [--no-wait 0]     (prose: C/qwen-ref/prose-tokens.bin)
KEYHOLE_TIMES=1 $E run ...                                  the GPU's and the CPU's clocks
```

| 250 tokens at 24 GB | exact before | exact now | a token now, ms: GPU, SSD, CPU | never waiting before | now |
|---|---|---|---|---|---|
| after the code prompt | 21.5 tok/s | **22.8 to 23.5** (eight runs) | 18.0 to 18.2, 13.7 to 15.7, 9.7 to 11.0 | 31.7 | **34.0** |
| after the prose prompt | 21.6 | **21.2 to 23.2** (six runs) | 15.3 to 15.7, 12.7 to 16.1, 13.0 to 15.7 | 29.2 | **33.1** |

**What was built.** The router's picks are ranked four logits at a time, two experts a
thread (3.39 to 1.32 ms a token). The routers and the indexer's projections are read as
bf16, which is what their values are (the same numbers to the bit; 165 MB of VRAM back,
about 60 experts). The GPU's part of a token is 2.3 ms shorter in every run (20.4 to 18.1
on code, 18.0 to 15.5 on prose). A run of up to 8 positions goes through the step's
hand-off and a step moves experts (both below).

**Where a token's time goes** (the code reply, exact; two runs the same
to 0.3 ms). On the GPU's clock, Vulkan timestamps around each layer's parts: the layers up
to their picks 14.9 ms, their shared and VRAM experts 4.5 (41 us a layer and **8.0 us a
VRAM expert**, what the kernels take alone: the 25 us this file used before were a
misreading of a reply's growth), idle until the CPU's sums 25.0, the output 1.3. On the
CPU's clock: encoding and submitting 4.3 (never late: no layer's picks were there before
it asked), idle until the picks 12.6, the experts that are there 8.3 (39 us a call, the
workers' wake-up, and 48 us an expert: 2.76 MB at the memory's rate), waiting for reads
17.1, the rest 2.4. So a token is the GPU's layers, then the CPU's experts and the drive,
one after the other 48 times, and of the GPU's 14.9 ms 8.4 are the fixed Q8_0 weights at
489 GB/s: bytes at the card's rate. Tried and dropped: the output matrix in
two steps (the 4-bit kernels read 240 to 300 GB/s where Q8_0 reads 524, so half the bytes
take as long), products of 8 rows a workgroup in a step, workgroup memory left unzeroed.

**Short runs.** A run of up to 8 positions goes layer by layer through the step's events,
every position's output at once, instead of a batch's 48 round trips; each position gets
a step's bits (`verify --batch 2`, `4`, `8 --still`: the step's hash). The prose prompt,
hot set pinned and still (`run ... --still --vram-gb 7 --batch N`), the run:

| run of | tok/s | GPU and hand-offs a run | CPU experts a token | SSD a token |
|---|---|---|---|---|
| 1 (a step) | 17.7 (not repeated) | 15.3 ms | 16.5 | |
| 2 | 21.2 | 22.4 | 14.2 | 21.9 |
| 4 | 27.2 | 24.0 | 11.7 | 19.0 |
| 8 | 31.3 | 26.4 | 10.5 | 18.1 |

(Before, a piece of 4 took 52 ms of GPU and hand-offs and one of 8 56.) A second position
costs the GPU 7 ms and the next six 4 together; the CPU's part of a position falls to
0.71 at 4 and 0.64 at 8, the experts its neighbours share. This is the cost of the head's
checking runs (`results/drafting.md` section 13).

**A step's moves** (`--moves N`, default 2; `--still`: none; never waiting: none). Behind
the output, the token's pick in RAM used most lately takes the place of its layer's VRAM
expert used least lately (`tiers::trades`, as gpt-oss); the one that leaves is read back
into RAM, not waited for. Two runs with the hot set pinned repeat to the bit with moves on
(`KEYHOLE_TRACE`, 2,989 lines the same). In one rig job each, 0, 1, 2 and 4 moves a token:

| moves a token | 0 | 1 | 2 | 4 |
|---|---|---|---|---|
| code: VRAM's share of the picks | 63.3% | 65.4% | 66.5% | 67.1% |
| code: tok/s | 23.15 | 23.26 | 23.34 | 23.10 |
| prose: VRAM's share | 44.5% | 49.3% | 52.0% | 55.5% |
| prose: tok/s | 21.16 | 23.14 | 23.08 | 22.73 |

VRAM's share rises as the replay said it would; the speed of 250 tokens does not show it.
**The first reading was wrong:** a first pair of runs had the SSD's part 1 to 3 ms
higher with moves, and the dose test above took that back (the same flags gave prose
23.24 and 21.16 tok/s in two jobs). The GPU's part repeats to 0.2 ms; the drive's and the
CPU's parts move by one to two milliseconds between runs of the same thing, most likely
because other work on the PC (lab scripts) takes a core that
a worker thread then shares. A difference under about 0.5 tok/s is not one unless it
shows in the parts that do not vary. By the shares, two moves are worth 0.3 ms a token on
code and 1 ms on prose at 250 tokens, more over a long reply, where VRAM's share fell
before (62% over 250 tokens, 47% over 900). A 900-token reply after the code
prompt (hot set pinned): 19.86 tok/s and 46.8% of the picks in VRAM without moves, 19.92
and 53.3% with two: 0.8 ms less of the CPU, hidden in the speed by the drive's part.

**Through the server after the merge** (: Claude Code, `--bare`, the Read
tool only, through `code.sh`'s second half with the launchers' flags, `--ram-gb 24` and
for `qwen` `--no-wait 0`; 2,680 experts in VRAM). It reads the note and answers "The
colour of the day is **teal**" in both modes.

| launcher's word | request 1: 709 prompt tokens | written | request 2: 27 new tokens | written |
|---|---|---|---|---|
| `qwen` (never waiting) | 7.81 s (90.8 tok/s) | 51 at 24.0 tok/s | 0.88 s | 21 at 28.5 tok/s |
| `qwen-exact` | 7.93 s (89.4 tok/s) | 68 at 15.3 tok/s | 0.84 s | 25 at 22.7 tok/s |

A request's first tokens are slower than a long reply's (the experts of a new text are
not yet where they will be). The 27 new tokens of request 2 take as long as 27 written
ones: a prompt is routed exactly in both modes, and a short piece's missing experts are
all waited for (a long batch shares them among its positions).

### A written token kernel by kernel: the first rewrite (in work)

A written token profiled on the
GPU, and what runs above its floor rewritten, one small proven change at a time (the full
record is `results/writing.md`; its benchmark and outputs are in
`C/qwen-kernels/`). So far, the numbers:

- **The card reads at 565 GB/s** (a plain read over 0.4 to 4 GB, 98% of its rated 576);
  the fixed weights' 488 GB/s was never its limit. The step's Q8_0 kernel alone reaches
  547 to 561 GB/s on large matrices and 376 to 444 on the smallest.
- **Where the 15 ms up to the picks go** (context 2,000; ms a token): the attention's
  `attend` 2.87 at 34 GB/s where its bytes would allow 0.18 (3.90 at 10,000 positions);
  the linear layers' six products 4.06 where alone they take 2.96; the router's picks
  1.37 for almost no bytes; the small kernels about 2 together; a new command buffer a
  layer and the copy of the CPU's sum 2.45 when the CPU's part takes nothing (0.5 to 0.7
  when the CPU is the slower side).
- **The first rewrite, on main 301183b:** the VRAM experts' kernels copied each
  position's Routed into a private variable, which slowed them and the next layer's
  products. Read where it is used (seven lines, the same bits): on the real engine the
  layers up to their picks 14.87 to 13.27 ms, the shared and VRAM experts 4.63 to 2.94,
  a VRAM expert 8.0 to 5.6 us, the code reply 32.28 to 34.89 tok/s never waiting. The
  scripted session: **27.6 tok/s written, where it was 26.0** (both
  hashes unchanged, 63 tests):

  ```
  KEYHOLE_TURNS=1 bash lab/session.sh qwen session C/session/lead-qwen-k1
  ```
- **The second rewrite, on main 40c1df9:** the attention computed every score three
  times (for the maximum, the sum and the numerators). Computed once and kept in
  workgroup memory, every addition in its old order (the same bits; the budget-of-8
  hash, whose attention is sparse, holds too): the kernel alone 2.77 to 0.79 ms a token
  at position 2,000 and 3.64 to 0.89 at 17,000; on the real engine the layers up to
  their picks 15.14 to 12.57 ms after a 2,743-token prompt. The run of the
  scripted session: **29.1 tok/s written** (`C/session/lead-qwen-k2`), reading 42.5 s
  for 45.5.

| the scripted session, never waiting (one each) | written, tok/s |
|---|---|
| before a step's moves when never waiting | 24.7 to 25.5 |
| with them (a21edf9) | 26.0 |
| Routed read where it is used (301183b) | 27.6 |
| each attention score computed once (40c1df9) | 29.1 |
| the router's picks sorted, the indexer's blocks selected in four rounds | **30.8** |

- **The third and fourth rewrites:** the router's picks ranked each of 512 experts
  against all the others (512 x 512 comparisons): sorted instead, 1.375 to 0.472 ms a
  token; the indexer's selection found its threshold in 31 rounds: in 4 now, 0.81 to
  0.57 ms at 10,000 positions. The same bits. On the real engine the layers up to their
  picks 12.57 to 11.58 ms; the session run **30.8 tok/s** (`C/session/lead-qwen-k3`).
- **The second pass, the CPU's side first
  (main 0402b8e):** this PC's RAM gives a plain read **62.5 to 63.2 GB/s** from two
  threads on, whatever the pattern, the number of threads or software prefetch (one
  thread 52; from the cache 540 to 640): an expert's 2.76 MB cannot take less than 44.0
  us, and the CPU's experts were within 10 to 15% of that (in a session a call cost 34 us
  and an expert 48.0, not the 71 and 48.6 of an earlier fit). So the CPU's side is at its
  floor. Two rewrites with the same bits (both models' CPU kernel: gpt-oss-20b's hash
  with every expert on the CPU holds): the experts' decode by a float lookup and the
  processor's fp16 (1.79 to 1.25 ns a block in the cache; from RAM an expert 44.3 to 45.0
  us of the 44.0 the bus allows), and three of the pool's workers looking for the next
  call before they sleep (a call 34 to 23 us). On the pinned code reply the experts that
  are there take 8.81 to 8.23 ms a token and a token 24.07 to 23.54 ms on the GPU's
  clock: 0.5 ms. In the scripted session the pair in one hour gave 29.2 and 30.5
  tok/s; one more run of the new build gave 29.2 on the same 1,302 tokens: **two
  session runs an hour apart differ by more than this gain**, so the clocks are its
  measure. Also seen there: a written token waits 4.4 ms for reads in a session (the
  rule that waits for a layer's heaviest missing pick), which is being measured next.
- **What a token that never waits still waits for: 5 ms of it in a session, and a rule
  that waits a third as often at the same distance from exact** (main 70f375e; `--wait-heaviest N --wait-share S`: of a layer's N heaviest wanted
  experts that memory lacks, those are waited for whose weight among the ten is at least
  S; the default is the rule as it was, to the bit). The table, one run a cell;
  against exact on 250 tokens after each of three prompts, the hot set pinned: the share
  of exact's most likely token, the KL, the ms of a token waited:

  | rule | code | prose | encyclopedia (2,743 tokens) |
  |---|---|---|---|
  | the heaviest, always (the default, `qwen`) | 97.2%, 1.82e-2, 1.09 | 93.6%, 2.71e-2, 1.59 | 95.2%, 1.73e-2, 2.27 |
  | none | 97.2%, 1.48e-2, 0.18 | 95.6%, 2.94e-2, 0.42 | 96.0%, 3.97e-2, 0.87 |
  | **the heaviest if its weight is at least 0.16 (`qwen-fast`)** | 96.4%, 1.35e-2, 0.89 | 93.6%, 2.29e-2, 0.99 | 94.8%, 1.86e-2, 1.18 |
  | any of the ten at least 0.25 | 97.2%, 1.24e-2, 0.58 | 95.6%, 2.71e-2, 0.42 | 94.8%, 2.59e-2, 0.97 |
  | any at least 0.16 | 97.6%, 1.20e-2, 1.14 | 95.2%, 2.08e-2, 1.40 | 94.8%, 1.91e-2, 1.55 |

  | the scripted session, never waiting | written, tok/s | ms of a token waited | the third request alone |
  |---|---|---|---|
  | the heaviest, always (two runs) | 29.7, 29.3 | 5.11, 4.92 | 25.8, 25.9 |
  | none (two runs) | 36.1, 37.5 | 0.70, 0.46 | 34.0, 32.9 |
  | the heaviest if at least 0.16 (two runs) | 35.7, 35.4 | 1.34, 1.59 | 33.6, 31.8 |
  | the heaviest if at least 0.16 (one more run) | 35.6 | | **33.0** |

  The KL of 249 tokens moves by a quarter from text to text under one rule; only waiting
  for none stands out (the encyclopedia). A session's replies differ from run to run (the
  hot set is not pinned), and long thinking replies write faster a token than calls, so
  **the third request, a reply of 335 to 384 tokens in every run, is the like-for-like
  row: 26 to 33 tok/s, a quarter faster.**

  **But the rules that wait less derail the scripted session more often, in every run
  there is** (the count): replies of a
  session's 8 that ran to their 384 tokens without a call:

  | rule | ms of a token waited | replies cut, by run |
  |---|---|---|
  | the heaviest, always (the default, `qwen`) | 4.9 to 5.1 | 0, 0, 1, 1, 1 |
  | any at least 0.12 | 6.5 | 1 |
  | any at least 0.20 | 3.3 | 0 |
  | any at least 0.16 | 2.2 | 3 |
  | the heaviest if at least 0.16 (`qwen-fast`) | 1.3 to 1.6 | 5, 3, and the run 5 |
  | any at least 0.25 | 1.2 | 4 |
  | none | 0.5 to 0.7 | 2, 6 |

  0 or 1 cut replies in all 7 runs of the rules that wait 3.3 ms or more; 2 to 6 in all 7
  runs of those that wait 2.2 ms or less. After a cut third reply the default wrote a
  call next in 3 of 3 runs; the fast rules wrote another 384 tokens of thinking in 6 of
  7. One script, the hot set not pinned, and the check against exact on given tokens did
  not show it; but this is the model writing freely, which that check is not, and it
  points one way in 14 of 14 runs. It also explains part of the session's speed under
  those rules (1,850 to 2,500 tokens of mostly thinking, which writes faster a token,
  against 1,050 to 1,300). **So the first reading, that the rule is as
  near to exact as the default, holds token for token and does not hold for what the
  model then does: `qwen-fast` stays a choice marked experimental, `qwen` the default,
  until tasks are answered under it.** "Any at least 0.20" is the one point in between
  that kept the script on course (0 cut, 3.3 ms waited, 30.4 tok/s, the third request
  29.7): one run.
  **A hand test settled it (2026-11-26, one session each on the same request):** under `qwen-fast` the model thought for about 7,200
  tokens, then called Edit on a file that did not exist with the old text equal to the new
  (an error), then wrote the whole file in one call that the reply's limit of 8,192 tokens
  cut. Under `qwen` it also thought long (a first reply of 8,192 tokens, all thinking, cut
  and asked again) and then built the file in parts through Bash over 18 requests. Judged
  by hand, the model did worse under the fast rule. One sample a mode, the same way as the 14
  runs above. `qwen-fast` is out of the launchers; the engine keeps the flags
  (`--wait-heaviest 1 --wait-share 0.16`). The task yardstick under three
  rules was dropped with it: the one rule that stayed on course gained 3% (inside a
  session's spread), and those that gain a fifth are those that derail.
- **The second pass on the GPU, its first two rewrites (main 54fe209):** a kernel of few
  workgroups whose threads wait for each word before they ask for the next pays the
  memory's latency a step; asking several steps ahead gives the same words into the same
  sums (the same bits). The two narrow 324-row products 20.1 and 17.9 us a matrix to 9.4
  and 9.6; the two write-backs 0.37 ms a token each to 0.17 and 0.20. On the real engine
  (the code reply, 200 tokens never waiting, pinned, the builds in turn twice): **the
  layers up to their picks 11.09 and 11.08 ms to 10.07 and 10.06**, a token on the GPU's
  clock 23.95 and 24.21 to 23.32 and 23.00 ms, written 37.7 to 38.9 tok/s on average. The
  part up to the picks is serial with everything (the CPU cannot start a layer's experts
  before its picks are out), so this millisecond is a millisecond off every written
  token, never waiting or exact (the first note said otherwise and it took that
  back). The check: both hashes, 63 tests, and the benchmark's step at 10,065
  positions 11.87 to 10.98 ms. Tried with them and left out: the same in the delta rule
  (no gain, and the bits moved), in the bf16 products, a layer's two passes as one.
- **Found by the kernel study, built in the forward pass (main 77d4b7f):** the
  second position of a short run cost 7 to 8 ms because any run of more than one
  position went to the batch's product kernel (8 rows and 8 positions a workgroup: for 2
  positions it computes 8, on an eighth of the workgroups). With a kernel of one row and
  eight positions for runs of 2 to 8: runs of 2 take 20.8 and 16.4 ms on the engine
  (GPU and hand-offs), runs of 4 take 22.8 and 18.8; a short run still gives a step's
  bits. Every pass of the head pays this.

### Not measured yet

Tasks answered never waiting; a long session of Claude Code; any task
answered by the big model; a batch longer than 46 against the lab (only against the
engine's own steps); every row but the first of the combinations in `results/drafting.md`.

## Kernels for Q4_K and Q6_K

**Status:** kernels for ggml's Q4_K and Q6_K, the packings of the two Ornith-1.5 files, measured on 2026-11-28 and 2026-11-29: exactness, the order of the sums, speed against the memory's floor, and the interface. Its first part says no forward pass uses the kernels yet; the 35B's forward pass came after, in [ornith.md](ornith.md) ("The engine on the 35B"). "The second pass" at the end corrects two figures of the first part (see its opening paragraph). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Main sections: [In short](#in-short-1) · [Speed](#speed) · [The interface](#the-interface) · [The second pass](#the-second-pass-ornith-15-35b-a3bs-own-shapes)

2026-11-28. The two Ornith-1.5 files (architecture `qwen35moe`) hold every expert and every fixed
weight in ggml's K-quants Q4_K and Q6_K, two packings the engine did not read. This record says what
was built for them: their products on the CPU and on the GPU on one skeleton, exact in a stated
order; how a matrix lies in VRAM; the tests; the speed against the memory's floor; and the interface
a forward pass calls. No forward pass of either model uses them yet.

A second pass (2026-11-29, "The second pass" at the end) tuned them on Ornith-1.5-35B-A3B's own
shapes inside its forward pass: a short run's and a batch's products and the experts by expert. It
also corrects two figures of this first part: its experts' and small products' times were taken
after an idle card (they read 15 to 30% high), and "the arithmetic's pace" of a batch was the
cache's.

`MAIN`, `C`, `PYCPU`, `MORN` (Ornith-1.5-122B), `MORN35` (Ornith-1.5-35B-A3B) as in `results/README.md`; and `K=engine/target/release/kbench.exe`.

| | Ornith-1.5-122B (`$MORN`, 75.8 GB) | Ornith-1.5-35B-A3B (`$MORN35`, 21.7 GB) |
|---|---|---|
| width, expert's inner size | 3,072, 1,024 | 2,048, 512 |
| layers with experts (down in Q4_K, in Q6_K) | 49 (24, 25) | 41 (20, 21) |
| an expert, Q4_K down / Q6_K down | 5,308,416 / 6,119,424 bytes | 1,769,472 / 2,039,808 bytes |

(The counts are the file headers', as `kbench kq` prints them; they include each file's drafting
layer. 256 experts a layer, 8 used a token.)

### In short

- **Exact, in a stated order.** Every weight is ggml's f32 value: on 276 real rows of nine tensors
  of the 122B file the engine's weights are a numpy transliteration of ggml-quants.c's to the bit
  (`lab/kquants.py`). The CPU's AVX-512 kernel gives its scalar reference's bits on random blocks,
  edge cases and real rows; on both processors a batch gives each position the bits of the position
  alone; on the GPU a long batch computed by expert gives a run's bits. The GPU and the CPU agree to
  1e-5 of a row's largest value, as the engine's other formats do.
- **The CPU's experts are at RAM's rate.** An expert takes what a plain read of its bytes on 12
  threads takes: 85.6 to 86.9 µs for the 122B's 5.31 MB against 85.2 (Q4_K down), 97.7 to 100.1
  against 97.6 (Q6_K down); 28.4 to 30.3 µs for the 35B's 1.77 MB against 28.9, 32.9 to 34.2 against
  33.1. A call costs 8 to 24 µs beside its experts.
- **The GPU's experts in VRAM**: a layer's 8 picks for a step take 90.9 µs on the 122B with a Q4_K
  down and 100.9 with a Q6_K one, 467 and 485 GB/s against floors of 78.6 and 90.7 µs at 540 GB/s;
  the 35B's take 40.1 and 45.7 µs, 353 and 357 GB/s against 26.2 and 30.2 (its short rows leave
  threads idle; not changed here). For scale, Qwen3.8-Flash-Next's IQ4_NL experts read 435 GB/s.
  A long batch by expert runs at the arithmetic's pace, 2.2 T multiply-adds a second. A large dense
  product's step is at the floor (the output matrices at 541 and 544 GB/s).
- **A matrix takes in VRAM the bytes it takes in the file.** Q4_K's blocks are 144 bytes, whole words,
  and stay as stored; Q6_K's 210-byte blocks are split into 208 bytes of codes and scales and an
  array of the blocks' 2-byte scales. An expert in VRAM is the four sizes above, to the byte.
- **Not built here**: the forward pass (the store's experts of two sizes and two packings in one
  file, the router, the attention). What a forward pass calls, and what it does not have yet, is
  below ("The interface").

### Speed

#### The CPU's experts against RAM's rate

`$K kq $MORN 4 250 1` and `$K kq $MORN35 4 250 1` (one rig job each, about 40 s; `results/cache/kq/cpu-*.txt`):
4 GB of the file's experts of each packing of down in locked RAM as the store lays them out; a plain
read of all their bytes once in a random order on 12 threads (best of 3); then `experts_many` on calls
of 1 to 10 experts at random, one input each, the caller spinning 250 µs between two as a step's does
while the GPU computes; µs at the median of 150 calls of each size, a straight line fitted, three
times over.

| | expert | plain read | its floor | an expert, by the fit | a call | 8 experts | 10 experts |
|---|---|---|---|---|---|---|---|
| 122B, Q4_K down | 5,308,416 B | 62.3 GB/s | 85.2 µs | 85.6, 86.6, 86.9 | 10.3 to 21.2 µs | 688 to 696 µs | 890 to 897 |
| 122B, Q6_K down | 6,119,424 B | 62.7 GB/s | 97.6 µs | 97.7, 99.7, 100.1 | 9.5 to 24.1 µs | 783 to 811 µs | 1,014 to 1,019 |
| 35B, Q4_K down | 1,769,472 B | 61.3 GB/s | 28.9 µs | 28.4, 29.9, 30.3 | 7.6 to 23.1 µs | 244 to 249 µs | 312 to 330 |
| 35B, Q6_K down | 2,039,808 B | 61.6 GB/s | 33.1 µs | 32.9, 33.2, 34.2 | 10.8 to 15.4 µs | 270 to 291 µs | 338 to 358 |

For scale, the IQ4_NL expert of Qwen3.8-Flash-Next (2,764,800 bytes) takes 44.5 µs for a floor of
44.0 (`results/writing.md`, the fifth pass). A token of the 122B whose 8 experts in each of 48
layers were all in RAM would spend some 35 ms on them, of the 35B's 40 layers some 10 ms; the
drafting layer is not counted.

#### The GPU's experts in VRAM

`$K kqgpu $MORN` and `$K kqgpu $MORN35` (one rig job each, under 170 s; `results/cache/kq/gpu-*.txt`):
96 experts of one layer of each packing of down, as the file has them, in VRAM (170 to 590 MB, more
than twice the card's 64 MB cache); µs on the GPU's clock. A run is 12 layers' picks in one pass,
every expert once a run, so that the kernels run one after another as a token's do (timed one layer
at a time after an idle GPU, the same kernels read 15 to 30% slower at the median); best and median
of 20 runs. The floor is a layer's 8 experts' bytes at 540 GB/s, what a product of the engine gets
from this card's memory (`results/writing.md`).

| a layer's 8 picks, a step | bytes | floor | as built (gate and up 1 row a workgroup, down 2): best, median | GB/s | gate and up at 2 rows: median |
|---|---|---|---|---|---|
| 122B, Q4_K down | 42.5 MB | 78.6 µs | 90.9, 91.1 µs | 467 | 95.4 |
| 122B, Q6_K down | 49.0 MB | 90.7 µs | 100.9, 101.3 µs | 485 | 105.7 to 106.0 |
| 35B, Q4_K down | 14.2 MB | 26.2 µs | 40.1, 40.1 µs | 353 | 42.0 to 42.1 |
| 35B, Q6_K down | 16.3 MB | 30.2 µs | 45.7, 45.8 µs | 357 | 48.4 to 48.5 |

(The last runs of `kqgpu`; the column "at 2 rows" from these and from the run before, where 2 rows
was the default.) For scale, Qwen3.8-Flash-Next's IQ4_NL experts in VRAM read 796 MB a token in 1.83
ms in its step, 435 GB/s (`results/writing.md`, the first table: gate and up 1.13 ms, down
0.70). A token whose every pick were in VRAM would spend some 4.5 ms on the 122B's experts (48
layers) and 1.7 ms on the 35B's (40), the drafting layer not counted.

**Shapes tried for a step**, each the same bits as the kernels as built (checked in the run and by
the tests): gate and up at 1, 2 or 4 rows a workgroup, down at 1, 2 or 4, and gate and up asking for
two units of each row before using either. Gate and up at 1 row is 4 to 6% faster than at 2 by the
median in both runs of both files, which is why it was taken; the rest is not settled. The shapes
were timed one after another in a run, and in the last run of the 122B each was faster than the one
before (medians 95.4, 91.1, 86.8, 85.1 µs for its four shapes): a drift as large as the differences
sought. Down at 1 row was 1 to 5% slower than at 2 on all four kinds with gate and up at 2 rows,
and 5 to 9% faster on three of the four with gate and up at 1, timed last; asking two units ahead
was 3 to 6% faster than the kernels at 2 rows, about what 1 row gives. An A/B in alternation would
tell; it was not run. The 35B's experts stay at 65% of their floor: its rows of down have 16
units, so half of each row's 32 threads have none, and its gate and up give each thread 2 units of a
row; neither was changed here.

**Runs of 2 to 8 positions** (each position its own 8 picks, the first position's those of the
layer's window, the others' at random among the 96; the kernels as built; every expert read by
each position that picks it, which the card's cache partly serves; best of 20):

| µs a layer | 1 | 2 | 4 | 8 positions |
|---|---|---|---|---|
| 122B, Q4_K down | 90.9 | 149.5 | 284.2 | 531.9 |
| 122B, Q6_K down | 100.9 | 174.5 | 327.8 | 617.7 |
| 35B, Q4_K down | 40.1 | 47.9 | 86.8 | 162.7 |
| 35B, Q6_K down | 45.7 | 56.8 | 101.4 | 193.4 |

**A long batch by expert** (256 positions of 8 picks among the 96: 2,048 pairs, 296 columns of up to
8 pairs; gate, up, `many_act`, down, `many_sum`): 8,678 µs a layer for the 122B with a Q4_K down and
8,156 with a Q6_K one (33.9 and 31.9 µs a position), 2,656 and 2,593 for the 35B (10.4 and 10.1);
earlier runs gave 2 to 6% more. That is the arithmetic's pace, not the memory's: the 122B's pair is
9.4 million multiply-adds and takes 4.2 µs, 2.2 T a second; Qwen3.8-Flash-Next's IQ4_NL pair of 4.9
million takes 2.9 µs (`qwen4_kernels::experts_many`), 1.7 T a second. Columns of up to 4 pairs (8 rows
a half-workgroup) made twice the columns and took 27% longer on the 35B (3,554 µs for 2,804), so the
by-expert kernel keeps 4 rows and 8 pairs (`RE`, `TE`) where a dense batch takes 8 and 4.

#### The GPU's dense products

Every shape and packing of the files' matrices but the embedding, each in copies filling 256 MB (or
once, if larger) and a run the product over all copies in one pass; a step and a batch of 64
positions (8 rows a half-workgroup, 4 positions a workgroup: the matrix read once for every 4).

| matrix | packing, rows x cols | MB | floor | a step | GB/s | 64 positions | a position |
|---|---|---|---|---|---|---|---|
| 122B `output` | Q6_K 248,320 x 3,072 | 625.8 | 1,158.8 µs | 1,157.6 µs | 541 | 13,061 µs | 204 µs |
| 122B `attn_q` | Q4_K 16,384 x 3,072 | 28.3 | 52.4 | 56.2 | 503 | 827 | 12.9 |
| 122B `attn_qkv` | Q6_K 12,288 x 3,072 | 31.0 | 57.3 | 61.0 | 508 | 647 | 10.1 |
| 122B `attn_qkv` | Q4_K 12,288 x 3,072 | 21.2 | 39.3 | 43.3 | 490 | 636 | 9.9 |
| 122B `attn_gate` | Q4_K 8,192 x 3,072 | 14.2 | 26.2 | 31.1 | 455 | 408 | 6.4 |
| 122B `ssm_out` | Q4_K 3,072 x 8,192 | 14.2 | 26.2 | 34.0 | 417 | 429 | 6.7 |
| 122B `nextn.eh_proj` | Q4_K 3,072 x 6,144 | 10.6 | 19.7 | 24.8 | 428 | 320 | 5.0 |
| 122B `ffn_down_shexp` | Q6_K 3,072 x 1,024 | 2.6 | 4.8 | 8.2 | 316 | 60 | 0.9 |
| 122B `ffn_gate_shexp` | Q4_K 1,024 x 3,072 | 1.8 | 3.3 | 6.5 | 274 | 61 | 1.0 |
| 122B `attn_v` | Q6_K 512 x 3,072 | 1.3 | 2.4 | 5.6 | 231 | 37 | 0.6 |
| 122B `attn_k` | Q4_K 512 x 3,072 | 0.9 | 1.6 | 5.0 | 178 | 39 | 0.6 |
| 122B `ssm_alpha` | Q4_K 64 x 3,072 | 0.1 | 0.2 | 2.4 | 46 | 34 | 0.5 |
| 35B `output` | Q6_K 248,320 x 2,048 | 417.2 | 772.6 | 767.0 | 544 | 8,812 | 138 |
| 35B `attn_qkv` | Q6_K 8,192 x 2,048 | 13.8 | 25.5 | 29.6 | 465 | 293 | 4.6 |
| 35B `attn_q` | Q4_K 8,192 x 2,048 | 9.4 | 17.5 | 22.1 | 426 | 287 | 4.5 |
| 35B `attn_gate`, `ssm_out` | Q4_K 4,096 x 2,048, 2,048 x 4,096 | 4.7 | 8.7 | 13.2, 13.1 | 358, 361 | 145, 147 | 2.3 |
| 35B shared expert, `attn_v` | 0.6 to 0.9 MB | | 1.1 to 1.6 | 3.2 to 4.5 | 150 to 190 | 26 to 39 | 0.4 to 0.6 |

(The run before the last, with the same dense kernels; the last, in `results/cache/kq/gpu-*.txt`,
gave every step within 1% of these and every batch within 5%, `ssm_alpha`'s aside: 21 µs for 34.)
A large matrix's step is at the floor (the output matrices 541 and 544 GB/s) and a matrix of 10 to 30
MB within 7 to 30% of it. Below 3 MB a step takes 2 to 8 µs whatever its bytes: too few workgroups to
hide a load's wait. The batch's shape was chosen on two matrices of each file, 64 positions, every
shape the step's bits (µs, best of 20):

| shape (rows a half-workgroup x positions) | 1x8 | 2x8 | 4x8 | 8x4 | 2x16 | 1x32 | 4x4 |
|---|---|---|---|---|---|---|---|
| 122B `attn_gate`, Q4_K | 1,683 | 920 | 555 | **412** | 1,370 | 2,803 | 419 |
| 122B `attn_qkv`, Q6_K | 2,432 | 1,333 | 773 | **649** | 1,403 | 2,713 | 717 |
| 35B `attn_qkv`, Q6_K | 845 | 526 | 317 | 308 | 556 | 1,044 | **288** |
| 35B `attn_q`, Q4_K | 845 | 533 | 335 | 287 | 691 | 1,376 | **244** |

8x4 is taken: within 8 to 18% of 4x4 on the 35B, 2% faster and 10% faster on the 122B, and 16 to
26% faster than 4x8 on both.

### The interface

For the forward pass. Every size comes from the caller: rows of any multiple of 256 weights.

**CPU** (`engine/src/kquants.rs`):

| call | takes | gives |
|---|---|---|
| `Kq::of(ggml type)` | 12 (Q4_K) or 14 (Q6_K) | the packing; `row_bytes(cols)`, `block_bytes()` |
| `kq.dequantize(row, out)` | a row (or rows) as the file stores them | its weights, ggml's f32 values: the embedding's row of a token |
| `kq.gemv(w, x, y)`, `kq.gemv_many(w, xs, ys)` | y.len() rows as stored; x of their width | y = W x, for up to any number of vectors, W read once for every 8; each vector the bits of one alone |
| `kq.gemv_plain(w, x, y)` | the same | the scalar reference, the same bits (and the fallback without AVX-512) |
| `kq.matmul(w, xs, ys)` | the same | `gemv_many` on the engine's threads (`cpu::run`), 64 rows a task |
| `experts_many(cols, ff, jobs, x, work)` | `Expert { matrices: [(gate, Kq), (up, Kq), (down, Kq)], rows }` each as stored (gate and up ff rows of cols, down cols rows of ff), x [row][cols] | `work.out` [pair][cols]: down(silu(gate x) · up x) per (expert, input) pair, in the order of `jobs` |

**GPU** (`engine/src/kquant_kernels.rs`; buffers of f32 unless said):

| call | bindings, in order | constants | dispatch |
|---|---|---|---|
| `product(kq, 1, 1)`, `product(kq, RB, TB)`: a dense matrix, a step's or a batch's | `Pos` (`qwen4_kernels::pos`), the matrix as `pack` lays it out, x [position][cols], y [position][rows] | ROWS, BLOCKS (cols / 256) | `product_groups(rows, count, r, t)` |
| `experts_in(kq of gate and up)`: a run of positions | one `Routed` a position (`kernels::routed`: up to 12 slots and weights), the layer's experts (`pack_expert`, one after another), x [position][cols], act [position][12][ff] | `Layout::constants(cols, ff)`: COLS, FF, GATE, EXPERT | (ff / ROWS_IN, used, count) |
| `experts_out(kq of down)` | the Routed, the layer's experts, act, mix [position][cols] | the same | (cols / ROWS_OUT, count) |
| `experts_many(kq)`: a long batch by expert | columns (vec4: the expert's first vec4, the column's first pair, its pairs, 0), the layer's experts, x, y [pair][rows], xrow [pair] | ROWS, BLOCKS, AT (0 gate, `layout.gate` up, twice that down) | `product_groups(rows, columns, RE, 1)`, columns of up to TE pairs; then `qwen4_kernels::many_act` (gate and up) and `many_sum` (down's rows into mix) |

Packing: `vram_bytes(kq, rows, cols)`, `pack`, `unpack`; `Layout::new(cols, ff, [Kq; 3])` with
`gate`, `expert` (in vec4) and `bytes()`; `pack_expert(matrices, cols, ff, dst)` and
`unpack_expert(src, kinds, cols, ff, dst)`. Gate and up must have one packing (both files' are
Q4_K); down may have either, so a layer's experts have one layout and one pair of kernels (`experts_out`
compiled for the layer's down).

**Not covered**, of the files' tensors:
- The F32 tensors (norms, the router `ffn_gate_inp`, the small state tensors): not K-quants; the
  engine's f32 product (`qwen4_kernels::f32s`) is of that kind.
- The embedding (`token_embd`, Q4_K): read a row at a time, by `dequantize` of the token's row (1,728
  bytes at the 122B's width); nothing multiplies it.
- The output matrix's rows one at a time (a short list of candidates): the dense product computes all
  248,320 rows; a product of chosen rows is not written.
- The store (`store.rs`) knows experts of one packing and one size a file; these files have two of
  each, by layer. `gguf.rs`'s `Tensor::bytes` does not know Q4_K or Q6_K (the kernels and kbench
  compute bytes themselves). The 3-bit form of `--small-ram` is IQ4_NL's and MXFP4's only.
- The GPU's step products do not ask for loads ahead as `qwen4_kernels`'s `step_walk` does: a step
  on a matrix under 3 MB takes 2 to 8 µs whatever its bytes, where asking ahead halved the time of
  the IQ4_NL and Q8_0 products of few rows. Not tried here.

### Not done, not checked

- No forward pass, so no model-level gate and no tok/s: the kernels are checked against the CPU, the
  lab's numpy and their own other kernels, not against a run of the model.
- No control was run.
- The GPU's kernels were timed with nothing else on the GPU; the CPU's with the rig to themselves.
- The experts on the CPU for a batch (`experts_many` with more than one input an expert) are tested
  for their bits but not timed.

### The second pass: Ornith-1.5-35B-A3B's own shapes

2026-11-29. The 35B runs on the default model's path (`results/archive/ornith.md`), and what is its own is
these kernels, written once for any size and first timed mostly on the 122B's shapes. This pass took
them on the 35B's real shapes: a step's VRAM experts and dense products, a short run's products, a
batch's, and the experts by expert. Every kernel gives the bits it gave: each row's 32 thread-sums of
units k, k + 32, ... by fused multiply-adds in their order, halved 16, 8, 4, 2, 1, a sum with no unit
0.0 and added; each position of a run or a batch what it gets alone. The commands are kbench's on
`$MORN35` (`K` as above), one rig job each, the card warmed up by an untimed run in the same
submission and every candidate timed in turn, round after round (`alternation`, kq.rs).

### In short

- **A step's kernels run at the memory's rate, plus what a dispatch costs.** Out of the card's cache
  and with its clock up, every product of a step takes about 2.0 µs plus its bytes at 532 to 536
  GB/s: `attn_gate` (4.72 MB) 10.9 µs, `attn_q` (9.44 MB) 19.6, `attn_qkv` (13.76 MB) 27.9, the
  shared expert's gate (0.59 MB) 2.9, `ssm_alpha` (0.04 MB) 2.3. The 2 µs is the dispatch after a
  barrier, not the kernel: below 3 MB a product costs it whatever its bytes. The first part's figures
  (`attn_qkv` 29.6, a layer's 8 picks 40.1 and 45.7 µs: 65% of the floor) were timed after an idle
  card. Its VRAM experts take a layer's 8 picks in 33.1 µs with a Q4_K down and 38.1 with a Q6_K one,
  for floors of 26.2 and 30.2; gate and up are on the line, down was 2 µs above it. Two changes in
  down: every pick's slot read before its loop (with a Q4_K down 33.1 → 32.6 µs), and a Q6_K down of
  rows of 16 units on 8 threads a row (38.1 → 37.4). In the engine (`results/archive/ornith.md`, the two in
  turn in one job) a written token's shared and VRAM experts went 1.93 → 1.91 ms on the GPU's clock
  and its 7.49 ms to 7.48; a piece's, position by position, 25.3 → 23.4 ms a layer.
- **A short run's products** computed 8 positions whatever the run's length. A shape for 2, 4 and 8
  positions by matrix (`run_shape`) takes a token's products from 7.15, 7.52, 7.63 and 8.11 ms for
  runs of 2, 3, 4 and 8 to 3.03, 3.53, 3.60 and 4.62. In the engine a pass of 2 positions went 13.38
  → 10.23 ms, of 4 15.94 → 13.15, a step 7.03 and 6.97.
- **A batch was not at the arithmetic's pace but at the cache's.** The card does 15.3 T fused
  multiply-adds a second in registers; the engine's batch kernel (4 rows a half-workgroup by 8
  positions) did 1.3 to 1.7 on 1,354 positions, because each tile of rows read every position's input
  again from beyond the L2. Taken in blocks of workgroups whose weights and inputs fit the L2
  (`product_blocked`), the same kernel does 4.3 to 5.4. A piece of 1,354 positions: the layers'
  products 1,032 → 407 ms (kbench), the GPU's part 1.71 → 1.05 ms a position, the code prompt of
  record read at 397.73 → 526.09 tok/s (the engine, two executables in turn in one job).
- **The experts by expert**, in the same blocks: a piece's 10,832 pairs, 15.67 → 11.56 ms a layer.
- **What is left of a step** above its bytes is mostly dispatches: 552 a token, some 2 µs each. The
  VRAM experts and the shared expert are five a layer; fused into two they would save some 5 µs a
  layer, 0.2 ms a token (computed from these numbers, not built: it changes the forward pass's jobs).

### A step's dense products

`$K kqstep $MORN35 11` (`step5.txt`): each matrix of the file's in copies filling 256 MB, a run over
every copy after one untimed. µs a matrix, the median of 11 rounds; as built (32 threads a row, one
row a half) and the shapes, every one its bits.

| matrix | MB | floor | as built | fastest shape |
|---|---|---|---|---|
| `attn_qkv` Q6_K 8,192 x 2,048 | 13.76 | 25.5 | 27.9 | as built (32x2 28.3) |
| `attn_q` Q4_K 8,192 x 2,048 | 9.44 | 17.5 | 19.6 | as built (32x1 20.1) |
| `attn_gate` Q4_K 4,096 x 2,048 | 4.72 | 8.7 | 10.9 | as built (32x1 11.7) |
| `ssm_out` Q4_K 2,048 x 4,096 | 4.72 | 8.7 | 11.1 | 32x2 10.9 |
| `ffn_down_shexp` Q6_K 2,048 x 512 | 0.86 | 1.6 | 3.5 | 16x1 3.3 |
| `attn_v` Q6_K 512 x 2,048 | 0.86 | 1.6 | 3.4 | as built (32x1 3.5) |
| `ffn_down_shexp` Q4_K 2,048 x 512 | 0.59 | 1.1 | 2.8 | 16x1 2.6 |
| `ffn_gate_shexp` Q4_K 512 x 2,048 | 0.59 | 1.1 | 2.9 | as built (32x1 2.9) |
| `ssm_alpha` Q4_K 32 x 2,048 | 0.04 | 0.1 | 2.3 | 32x1 2.2 |

The line through them is 2.0 to 2.2 µs plus the bytes at 536 GB/s. The 0.2 µs the faster shapes give
(`ssm_out`, the shared down) were not taken: some 16 µs a token. The engine's own `timing` puts each
product a little higher (`ssm_out` 12.9 µs), its runs being many submissions in a row.

### A short run's products

A run of 2 to 8 positions (the prompt in pieces of K, and every pass of a drafting block) took for
every product the kernel of 1 row a half-workgroup and 8 positions, which computes 8 positions
whatever the run. `$K kqshort $MORN35 5` (`short1.txt`): every product a token of the layers has, as
the engine stacks them, and the output matrix, for runs of 2, 3, 4 and 8, in eleven shapes, each the
step kernel's bits at every position. The token's products, ms:

| run of | 1x8 (as it was) | 1x1 (the step's once a position) | 4x4 | each matrix its fastest | `run_shape` |
|---|---|---|---|---|---|
| 2 | 7.15 | 3.07 | 3.51 | 3.00 | **3.03** |
| 3 | 7.52 | 3.79 | 3.81 | 3.51 | **3.53** |
| 4 | 7.63 | 4.69 | 3.84 | 3.59 | **3.60** |
| 8 | 8.11 | 9.28 | 4.90 | 4.61 | **4.62** |

`run_shape(rows, cols, count)`: for 2 positions the step's kernel once a position (its second
position's weights come from the cache), 1 x 2 for the output matrix; for 3 and 4, 4 x 4 on matrices
of 4,096 rows or more, 8 x 4 on the output, 2 x 2 on 2,048 rows of 2,048 or more, 1 x 4 on rows of
512, else 1 x 1; for 5 to 8, 4 x 8 from 8,192 rows, 4 x 4 from 2,048, else 2 x 2 or 1 x 4. A product's
job now holds a kernel for runs of up to 2, 4 and 8 positions and one for a batch, each with the
positions a workgroup of it takes (qwen4.rs `Job::batch`, `dispatch`).

In the engine (the drafting study's run, `results/archive/ornith-draft.md` section 3: its 480-token code
prompt in pieces of K, `--vram-gb 12 --still`; the engine before and after in turn in one job):

| K | before: tok/s, a pass | after |
|---|---|---|
| 1 | 142.34, 7.03 ms | 143.46, 6.97 ms |
| 2 | 149.44, 13.38 ms | 195.58, 10.23 ms |
| 3 | 205.83, 14.58 ms | 252.78, 11.87 ms |
| 4 | 251.02, 15.94 ms | 304.15, 13.15 ms |

```
for K in 1 2 3 4; do KEYHOLE_SPARE_GB=1.2 $E run $MORN35 $D/code-routing.bin $D/code-480.bin --tokens 0 --batch $K --ctx 2048 --ram-gb 10 --vram-gb 12 --still; done
```

### The 122B's shapes

Two of the 122B's kernels changed with this pass: down reads its slots before its loop (its rows of
32 units keep the kernel as built), and the experts by expert take their workgroups in blocks.

- `$K kqgpu $MORN` (`kqgpu-122b.txt`), the first part's command: a layer's 8 picks for a step 90.2
  µs best and 91.0 at the median with a Q4_K down (the first part: 90.9 and 91.1), 100.4 and 101.2 with
  a Q6_K one (100.9, 101.3); runs of 2, 4 and 8 positions 149.7, 285.4, 530.3 and 175.1, 327.8, 617.4
  µs (149.5, 284.2, 531.9 and 174.5, 327.8, 617.7); every dense product's step within 1 µs or 1% of
  the first part's; 256 positions by expert 5,050 and 4,895 µs best (8,678 and 8,156), its median
  7,496 and 7,332 (this command times it after an idle card).
- `$K kqstep $MORN 21 experts` (`step-122b.txt`), in alternation: down as it was and as built 30.1 and
  30.1 µs with a Q4_K down, 41.1 and 41.0 with a Q6_K one; the 8 picks in the step's order 83.9 and
  84.0, 95.0 and 94.8 (floors 78.6 and 90.7); gate and up 53.6 µs for a floor of 52.4. No shape is
  faster on these rows (8 threads a row 34.4 and 44.5).
- `$K kqmany $MORN 1354 5` (`many-122b.txt`): 1,354 positions by expert, 53.28 → 27.93 ms a layer with
  a Q4_K down and 52.27 → 26.67 with a Q6_K one (1.9 to 3.8 T multiply-adds a second).

### What was tried and did not help

| tried | what it gave |
|---|---|
| gate and up at 16, 8 or 4 threads a row, one or two rows a group | 20.7 to 26.0 µs for 19.8 |
| gate and up with its slot read beside the count of picks | 19.8 for 19.8 |
| down at 16 threads a row (all threads busy) | Q4_K 13.6 for 12.4; Q6_K 18.5 for 18.6 |
| down at 8 threads a row with a Q4_K down | 13.4 for 12.4 (taken for Q6_K only) |
| down's halving over the picks it has only (a loop bound the compiler cannot see) | 14.0 for 13.0 |
| a thread's two sums of a row added in its registers | not the bits |
| a row's 32 sums side by side in workgroup memory | bank conflicts, 1 to 2 µs a kernel |
| a step's products at 16 or 8 threads a row | 0.5 to 6 µs slower on every matrix but the shared down |
| a batch at 2 x 16, 1 x 32, 2 x 8 in the grid's order | 0.27 to 0.82 T a second |
| a batch at 8 x 4 in blocks | 3.8 to 4.5 T a second, for 4.3 to 5.4 at 4 x 8 |

### Not done, not checked

- The shared expert in the VRAM experts' kernels (three dispatches a layer fewer): not built; it
  needs the forward pass's jobs to differ for a step and for a batch.
- The 122B's matrices in the short runs' and the batch's shapes and blocks: not run in a forward pass
  (it has none); `kqgpu` on its file checks the step's kernels and the by-expert one.
- The shapes for runs of 5 to 7 positions were timed at 8.
- No control was run.

## unsloth's GGUF files of Qwen4-35B-A3B on the engine: the gate, the distance from the 8-bit file, the speeds

### Speeds

The 4-bit-experts word's settings (`results/writing.md`; exact, the head's 4-bit copy, a
checking run in one piece, the head's list), 600 tokens, the most likely token, one run each:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 600 --ctx 32768 --ram-gb 16 --batch 1024 --head $HEAD4Q
```

After the code prompt (`$C/qwen-engine/code.bin`, 1,354 tokens):

| file | experts in VRAM | read, tok/s | written, tok/s | tokens a pass | VRAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,688 | 532.40 | 138.02 | 2.11 | 88.9% | 12.2, 14.7, 17.1, 19.1 |
| UD-Q4_K_M | 4,372 | 484.55 | 138.18 | 2.47 | 84.0% | 13.5, 15.7, 19.1, 20.7 |
| UD-Q5_K_M | 4,452 | 485.71 | 134.88 | 2.12 | 91.8% | 12.5, 14.8, 17.7, 20.5 |
| UD-IQ4_XS | 6,159 | 519.19 | 140.18 | 2.11 | 92.6% | 11.7, 14.5, 17.4, 18.4 |

After the session-like prompt (`$C/qwen-keep/chat.bin`, 10,000 tokens):

| file | experts in VRAM | read, tok/s | written, tok/s | tokens a pass | VRAM's share | ms a pass of 1, 2, 3 positions |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,688 | 671.66 | 120.91 | 1.68 | 91.3% | 11.5, 14.2, 17.2 |
| UD-Q4_K_M | 4,374 | 639.75 | 140.24 | 2.41 | 83.1% | 12.4, 16.0, 19.1 |

Each file writes its own text, and how often the head's drafts are kept follows the text: UD-Q4_K_M's
replies kept more (2.41 and 2.47 tokens a pass for 1.68 and 2.11), so its tok/s is the IQ4_NL file's
or more although its passes cost more. With the IQ4_NL file's passes (the same number of each
length) at each file's costs, the code reply would be written at 125.6 tok/s by UD-Q4_K_M, 133.6 by
UD-Q5_K_M and 137.9 by UD-IQ4_XS for 136.4 by the IQ4_NL file, and the session-like reply at about
109 by UD-Q4_K_M for 121: UD-Q4_K_M 8 to 10% slower for the same text, UD-Q5_K_M 2%, UD-IQ4_XS the
same.

**Where UD-Q4_K_M's time goes.** On the GPU its VRAM experts cost what IQ4_NL's do (2.7 and 2.9 us
a VRAM expert for 2.6 and 2.8, the experts 11% larger); its passes cost more because the CPU
computes more of the picks (16 to 17% for 9 to 11%) and each takes longer (32.9 and 33.4 us for
27.1 and 26.6: its experts are larger, and at RAM's rate, below). VRAM holds fewer of its experts
because they are larger on average (1.97 MB for 1.77) and because a slot of VRAM and of RAM holds
the largest expert of any layer (2.30 MB): 17 to 20% of the room in a slot of layers 0 to 31 is
unused. What slots of each layer's size would give, measured on the IQ4_NL file at the two numbers
(the code prompt, `--vram-gb 7.736` and `9.024`): 4,371 experts in VRAM wrote 132.15 tok/s and
5,099 wrote 135.14, both 2.05 tokens a pass, passes 0.2 to 0.6 ms cheaper: some 2%. Not built: VRAM's
slots are one size in every shared buffer, and the keys' room (`first`) is counted in that size.

**The CPU's experts at RAM's rate** (`kbench kq $MU4 2 250 1`, 1,045 to 1,082 experts of a kind in
2 GB of locked RAM, calls of 1 to 10 at random, a call's cost and an expert's fitted):

| gate and up, down | an expert's bytes | a plain read of them on 12 threads | us an expert, 3 fits |
|---|---|---|---|
| IQ4_XS, Q5_K | 1,835,008 | 66.7 GB/s: 27.5 us | 26.3, 26.4, 26.7 |
| Q4_K, Q5_K | 1,900,544 | 66.6 GB/s: 28.5 us | 28.3, 29.1, 28.5 |
| Q5_K, Q6_K | 2,301,952 | 66.6 GB/s: 34.6 us | 34.2, 34.4, 34.4 |

**A long piece's experts by expert** (`kbench kqmany $MU4 1024 5`, a layer's 256 experts in VRAM,
1,024 positions of 8 picks, 8,192 pairs; all the same bits): rows a half-workgroup by pairs a
column, 4x4 for the 4x8 the kernels had, ms a layer:

| gate and up, down | 4x8 | 4x4 | 8x4 | 2x8 | 2x4 | 1x8 |
|---|---|---|---|---|---|---|
| IQ4_XS, Q5_K | 11.63 | **9.79** | 9.97 | 18.19 | 19.27 | 36.72 |
| Q4_K, Q5_K | 9.19 | **7.78** | 10.70 | 11.20 | 12.59 | 20.70 |
| Q5_K, Q6_K | 9.41 | **8.58** | 10.14 | 11.22 | 13.34 | 21.77 |

In the engine, reading the session-like prompt: 6.7 to 6.8 ms a layer of a piece of 1,024, 0.98 us
a pair, for 7.6 to 8.0 and 1.11 with 4x8 (the IQ4_NL file's kernel: 5.3 to 5.5 and 0.71). The prompt
read at 639.75 tok/s for 631.92. The `--long 1` gate's hash is the same with either shape.

**A pass's moves.** A pass's experts that move into VRAM were packed while the moves were planned
when they are K-quants, on the way of the first draft step: on UD-Q4_K_M's code reply planning took
0.58 ms a pass and drafting 0.68, 1.21, 1.75 and 1.84 ms a pass of 1 to 4 positions (the IQ4_NL
file: 0.18; 0.55, 0.87, 1.24, 1.27). Packed on the packer's thread as IQ4_NL's are: 0.16 ms, and
0.68, 0.91, 1.28, 1.29; the same 600 tokens, at 138.18 tok/s for 136.92.

### The CPU's experts of several inputs, and an AVX2 path (2026-12-05, evening)

With `main` at `076baf4` merged. Two changes to the K-quants' CPU kernel (`kquants.rs`), each
keeping every product's bits (the unit tests against the scalar reference; the six files' gates
keep their hashes, a step and as a batch, and one expert of each kind its difference from the
lab's):

- **Rows side by side**: 4 rows at once for one input and 2 for two to four, each block of a row
  decoded once and each piece of an input loaded once for those rows; each of a row's 16 partial
  sums is still its own chain of fused multiply-adds in the same order. R rows read side by side are
  R streams, which the CPU's own prefetching did not follow: without asking for the next R rows'
  bytes ahead (a block of each a step) the experts from RAM were up to a third slower than one row
  at a time. Down's tasks take rows in fours. `KEYHOLE_KQ_ROWS=1` takes one row at a time.
- **Lookups**: Q4_K's and IQ4_XS's weights come out of a lookup in each sub-block's 16 values,
  made once by the fused multiply-subtract (Q4_K) or the product (IQ4_XS) that made each weight
  before, so the same values.

**The kernel in the core's cache** (`kbench kqcore FILE`: the first 64 rows of a layer's gate and
256 of its down, of each packing the file's experts have, through `gemv_many` for 1, 2, 3, 4 and 8
inputs; the best of 5 runs of 2,000 products, on one core's first thread and then on both of its
threads; GB/s of weights). The kernel as merged (`09d4719`) and now, back to back, on UD-Q4_K_XL's,
UD-Q6_K_XL's and UD-IQ4_XS's matrices:

| matrix | | 1 input | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|---|
| Q4_K gate | as merged | 7.9, 9.1 | 7.2, 8.9 | 7.0, 6.2 | 4.6, 4.8 | 2.1, 2.1 |
| | now | 11.7, 12.3 | 9.6, 9.9 | 8.1, 8.5 | 6.6, 7.0 | 2.4, 2.2 |
| Q5_K gate | as merged | 10.0, 9.5 | 8.8, 9.2 | 7.6, 7.5 | 6.7, 5.9 | 2.5, 2.3 |
| | now | 9.9, 10.7 | 9.3, 9.5 | 8.0, 8.5 | 6.8, 7.2 | 2.5, 2.3 |
| Q6_K gate | as merged | 10.2, 13.1 | 10.2, 11.4 | 9.1, 8.9 | 8.4, 7.1 | 3.5, 3.2 |
| | now | 11.0, 13.4 | 10.7, 10.3 | 9.9, 9.6 | 8.5, 9.1 | 3.4, 3.1 |
| IQ4_XS gate | as merged | 9.9, 11.7 | 8.8, 9.5 | 6.9, 5.8 | 4.6, 4.3 | 2.0, 2.0 |
| | now | 10.8, 11.2 | 9.2, 9.2 | 7.5, 7.8 | 5.8, 6.5 | 2.3, 2.1 |
| Q4_K down | as merged | 9.6, 8.9 | 6.8, 8.9 | 7.0, 7.4 | 5.6, 6.4 | 3.6, 3.0 |
| | now | 11.1, 11.9 | 9.0, 9.7 | 6.6, 8.2 | 6.4, 7.0 | 3.2, 3.4 |
| Q5_K down | as merged | 9.9, 9.3 | 8.5, 9.3 | 7.0, 8.1 | 6.6, 7.2 | 4.3, 3.6 |
| | now | 10.0, 10.6 | 9.0, 9.0 | 7.8, 8.1 | 6.8, 7.1 | 4.3, 4.5 |
| Q6_K down (UD-Q4_K_XL's layer 16) | as merged | 11.3, 12.7 | 9.6, 10.5 | 8.1, 9.4 | 7.5, 8.7 | 5.1, 5.1 |
| | now | 11.5, 13.1 | 10.5, 10.0 | 9.3, 10.1 | 8.0, 8.5 | 5.2, 4.4 |
| IQ4_NL gate (the 4-bit-experts file's kernel, not changed; an earlier run that day) | | 12.8, 15.0 | 10.8, 10.5 | 8.4, 6.7 | 6.4, 4.8 | 2.4, 2.2 |

Runs of one build differ by up to some 15%. To read RAM at its rate (66 GB/s on 12 threads) each of
the 8 cores must take some 8.3 GB/s: every kernel now has room for that in the cache with one and
two inputs, about that with three, and only Q6_K's (the fewest weights a byte) with four; IQ4_NL's
falls short from three inputs. The change raised Q4_K's one-input rate the most (the lookups, 35 to
48%) and the rates of two to four inputs by 0 to 40%.

**From RAM** (`kbench kq FILE 3 250 N`: 3 GB of a kind's experts in locked RAM, calls of 1 to 10 at
random, an expert's cost fitted three times; the median of the three, us an expert; the two builds
back to back):

| file, gate and up and down | a plain read | 1 input: as merged, now | 2 | 3 | 4 |
|---|---|---|---|---|---|
| UD-Q4_K_XL, Q4_K and Q5_K | 28.8 to 29.5 | 31.8, 29.8 | 30.8, 28.4 | 40.1, 37.0 | 40.1, 36.5 |
| UD-Q4_K_XL, Q4_K and Q6_K | 30.7 to 31.9 | 36.7, 34.1 | 37.3, 33.8 | 41.5, 38.1 | 52.3, 47.4 |
| UD-Q4_K_XL, Q5_K and Q6_K | 34.6 to 35.6 | 36.2, 36.8 | 40.4, 38.7 | 47.2, 43.9 | 57.0, 52.1 |
| UD-Q6_K_XL, Q6_K and Q6_K | 38.9 to 40.4 | 43.4, 42.2 | 44.3, 40.2 | 47.6, 42.9 | 52.6, 47.6 |
| UD-IQ4_XS, IQ4_XS and Q4_K | 25.8 to 26.4 | 26.7, 28.0 | 29.4, 28.6 | 33.8, 33.9 | 48.1, 39.4 |
| the IQ4_NL file (`kbench experts`, an earlier run that day) | | 24 to 26 | 23 to 25 | 27 to 31 | 35 to 39 |

So with one and two inputs the K-quants' experts now come from RAM within 0 to 10% of a plain read
of their bytes (as merged, up to 20%; UD-IQ4_XS's one-input 28.0 for 26.7 is within what repeats of
one build differ by, 24.8 to 25.4 in another run that day), with three 9 to 29% above it (IQ4_NL's
2 to 17%), and with four 20 to 53% (IQ4_NL's 32 to 47%): with three and four 0 to 18% sooner than
as merged.

**In the engine** the change is worth little. Like for like as in the section before (each file
writing the IQ4_NL file's kept code reply, with the head and the 4-bit word's settings), in one
sitting:

| file | experts in VRAM | written, tok/s | against the IQ4_NL file | VRAM's share of the written picks | ms a pass of 1, 2, 3, 4 positions | the CPU's experts, ms a written token |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 5,558 | 133.87 | | 88.3% | 12.5, 14.8, 18.5, 19.4 | 1.4 |
| UD-IQ4_XS | 6,024 | 134.91 | +1% | 90.2% | 11.8, 14.6, 19.0, 19.4 | 1.2 |
| UD-Q4_K_M | 4,276 | 118.21 | −12% | 81.0% | 13.8, 16.7, 21.0, 24.4 | 2.4 |
| UD-Q5_K_M | 4,355 | 114.99 | −14% | 82.1% | 14.1, 17.2, 21.8, 24.5 | 2.7 |
| UD-Q4_K_XL | 4,328 | 119.24 | −11% | 81.7% | 13.8, 16.5, 21.4, 22.2 | 2.4 |
| UD-Q5_K_XL | 3,811 | 106.47 | −20% | 78.6% | 15.5, 18.4, 24.0, 25.2 | 3.1 |
| UD-Q6_K_XL | 3,810 | 103.76 | −22% | 78.6% | 15.6, 19.2, 24.1, 27.3 | 3.2 |

In the same sitting, the engine with the kernel as merged: UD-Q4_K_XL 116.78 tok/s (the CPU's
experts 2.6 ms a written token), UD-Q4_K_M 119.01 (2.4); with `KEYHOLE_KQ_ROWS=1` (the lookups, one
row at a time): UD-Q4_K_M 119.43, UD-Q4_K_XL 119.76, UD-Q6_K_XL 105.22, the CPU's experts' times
the same as with rows side by side. So 2% on UD-Q4_K_XL, from the lookups (its layers with Q4_K
gate and up and a Q6_K down were the one group that did not read at RAM's rate with one input), and
nothing measurable on the others. A written token's CPU experts are mostly computed for one input:
an expert VRAM does not hold is seldom picked by two positions of one pass. The other differences
from the section before (UD-Q4_K_XL −20% there, −11% here) come from what else changed in between;
the IQ4_NL file itself wrote 128.34 tok/s there.

What still sets the K-quant files apart is how many picks fall to the CPU and the bytes of each:
VRAM holds fewer and larger experts (78.6 to 82.1% of the written picks in VRAM for 88.3%), and the
CPU's experts take 2.4 to 3.2 ms a written token for the IQ4_NL file's 1.4, at RAM's rate.

**Slots of each layer's size: not built.** VRAM holds each layer's experts in slots of its own, but
every slot, and the stride the kernels and the moves step by, is the largest expert's size
(`Store::expert_bytes`, in `room.rs`, `moves.rs`, `layout.rs` and `open.rs`), and the keys' room is
counted in slots of that size. Slots of each layer's size would hold 17% more of UD-Q4_K_M's
experts in the same bytes (1.97 MB on average for slots of 2.30), 10% more of UD-Q4_K_XL's (2.09
for 2.30) and 9% more of UD-Q5_K_XL's (2.36 for 2.58); the other three files' experts are of one
size. By the IQ4_NL file's measurement under "Speeds" (17% more experts in VRAM, 2.3% faster), that
is some 2% on UD-Q4_K_M and about 1.3% on the two XL files. It changes how VRAM's room is laid out
and lent to the keys, which other work on the keys' room changes at the same time.

#### The AVX2 path

A CPU without AVX-512 computed the K-quant experts with the scalar reference. `kquants.rs` now has
a path on AVX2 with FMA and F16C: each of a row's 16 partial sums is the same lane's chain of fused
multiply-adds, in two vectors of 8, folded the same way, and every weight the same value (Q4_K's and
Q5_K's by the fused multiply-subtract, Q6_K's codes and IQ4_XS's levels as signed bytes, the levels
by a lookup of bytes), so its bits are the AVX-512 path's and the reference's. It takes two rows at
once for one input. `engine/src/simd.rs` picks the path, the best this CPU has, which
`KEYHOLE_SIMD=avx2` or `KEYHOLE_SIMD=scalar` lowers (the same switch picks `mxfp4.rs`'s and
`sampling.rs`'s paths).

- The unit tests take each path whatever the switch says (`the_fast_kernel_gives_the_reference_to_the_bit`;
  `a_batch_gives_each_vector_its_own_bits`, 1 to 8 vectors and 11, on 7 rows), and pass with
  `KEYHOLE_SIMD=avx2` and with `scalar` set; both fixtures' real blocks give the same bits on each
  (`real_blocks_of_the_file: 10 matrices, 384 rows` and `336 rows, the same bits as the reference
  and the lab's weights`).
- With `KEYHOLE_SIMD=avx2` the gates give the hashes they give on AVX-512: UD-Q4_K_M
  `60a33d67c58763ac` a step and as a batch, UD-Q5_K_M `bca5f6ec7b18dfa3` both, UD-IQ4_XS
  `ccedd55e2892fec9` both, UD-Q5_K_XL `5cf04e8ebdc5db2d` as a batch, UD-Q6_K_XL `0327825f23a1ce3d`
  both; `check` on UD-Q4_K_M's layers 5, 20 and 35, UD-Q5_K_XL's 35 and UD-Q6_K_XL's 5: 7.15e-7,
  7.71e-7, 7.86e-7, 8.79e-7 and 4.91e-7 of the largest output from the lab's, as on AVX-512.
- Its speed here, the path forced on this PC's Zen 4: in the core's cache (as above) Q4_K's gate 8.7
  and 9.3 GB/s with one input, 6.4 with two, 4.9 and 5.1 with three, 4.5 and 4.1 with four; Q6_K's
  gate 11.5 and 11.9, 10.7 and 10.3, 9.2 and 9.0, 6.1 and 6.9; IQ4_XS's 8.7 and 9.1, 7.9, 6.5 and 6.0,
  4.8 and 4.6. From RAM, UD-Q4_K_XL's three groups with one input 32.3, 32.8 and 35.6 us an expert
  for plain reads of 29.9, 31.5 and 34.7 (one row at a time: 36.1, 37.9 and 38.2); with two, 41.4,
  44.9 and 42.2.

On the same build the files the engine ran before keep their hashes (the IQ4_NL-experts 35B's
`7b1ae35bde8da98a`, Flash-Next's `f6619eb5c28cdb77`), and the unit tests: 152 passed.

## A served token against the benchmark's: where the difference goes

**Status:** Two studies (2026-11-26 to 27) of why a served token costs more than the benchmark's: the sampler's draw was the part that lay in the server's path, and it is taken back; the rest of the difference was not found there. The second study, on what a read a token waits for costs, and two trials after it are further down; neither trial is in the engine. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

In this file: [In short](#in-short-3) · [What is left of the 3 to 4 ms](#what-is-left-of-the-3-to-4-ms) · [What a read that a token waits for costs](placement-history.md#what-a-read-that-a-token-waits-for-costs-the-drives-own-time-not-the-lines) · [Two trials outside the store](placement-history.md#two-trials-outside-the-store-fewer-moves-a-token-and-an-expert-held-later)

A study of 2026-11-26/27. The question: a real
session's replies through `engine serve` and Claude Code cost 25 to 26 ms a token where the benchmark's rule
says 22 to 24 at the same share of picks from VRAM. Is the difference in the server's path, and what of it
is cheap to take back? Outputs are in `results/cache/qwen-served/` (not shipped) (`run.sh` holds
the `engine run` side). Every number is one run.

### In short

- **On the same text the served path costs what `engine run` costs.** One reply of 1,500 tokens at
  temperature 0, served and run on the same 87 prompt tokens, the hot set pinned: the same text (the same
  shares of picks by tier and stood in for), the server's own part 0.08 ms a token where `run`'s caller
  takes 0.03. Everything else moved by the drive's usual 1 ms between two runs, the server's way the faster.
- **At temperature 1 the draw itself was the cost.** The sampler weighed and sorted every token within 25
  temperatures of the best before keeping the top 20, on the belief that those are "a few hundred". On
  this model's real logits they are 2,407 to 244,866 of 248,320, 103,351 on average over 48 positions of
  thinking. A draw took 4.46 ms on average, 9.85 at most.
- **Taken back, with the same bits.** With top-k the draw now finds the k-th largest logit in one pass and
  weighs and sorts only the tokens near it: 56 us a draw. On the server, on one reply drawn with a fixed
  seed by the old build and the new, the same reply to the token, and the server's part of a token went
  from 3.18 ms to 0.19.
- **What it is worth in a session, by arithmetic:** some 4.5 ms on a token of thinking and 0.4 ms on a
  token of code. Session 7's 91,161 tokens (27% thinking) paid about 137 s of its 2,479 s of writing for
  it, 1.5 ms a token on average, 1 to 2 ms on its long replies. That is about half of the 3 to 4 ms the
  question names. **The rest is not in the server's path** (the first point above):
  this job did not find it; what could be is under "What is left".

### The split of a token

`lab/session.py long` (`KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 WHO=qwen-served bash lab/session.sh qwen long OUT
ENGINE --vram-gb 6.5`): `engine serve` with the launchers' flags (`--ctx 32768 --ram-gb 24 --no-wait 0`), the
hot set pinned at 6.5 GB (2,350 experts) so that two loads hold the same experts, the bakery's page of
`PAGES` as the only message, effort medium (no system turn: the prompt is `<|im_start|>user\n` PAGE
`<|im_end|>\n<|im_start|>assistant\n<think>\n`, 87 tokens), 1,500 tokens at temperature 0, then the same
drawn from the same start (`keyhole_restart`), then one token, before which the server prints the times.
`results/cache/qwen-served/run.sh` renders the same 87 tokens with `engine tokens` and runs `engine run` on
them with the same flags and `--batch 1024`. ms a token; the drawn reply's column is the difference of the
server's two sums (`b1-long.server.log`, `c1-run.txt`):

| | `engine run`, temperature 0 | served, temperature 0 | served, drawn (a different text) |
|---|---|---|---|
| written, tok/s (wall clock) | 33.81 | 35.5 | 33.4 |
| picks from VRAM, RAM, the SSD; stood in for | 56.3, 43.5, 0.2%; 7.0% | 56.3, 43.5, 0.2%; 7.0% | 55.6, 44.2, 0.2%; 7.5% |
| **GPU's clock**: the layers up to their picks | 9.75 | 9.75 | 9.77 |
| their shared and VRAM experts | 2.59 | 2.59 | 2.57 |
| idle until the CPU's sums | 15.01 | 13.62 | 14.82 |
| the output | 1.24 | 1.24 | 1.24 |
| a token | 28.58 | 27.19 | 28.39 |
| **CPU's clock**: the experts that are there | 10.59 (24 us a call, 45.8 an expert) | 10.51 (25, 45.1) | 10.83 |
| waiting for reads | 4.46 | 3.36 | 4.16 |
| **around the layers**: outside the engine (the caller: the sampler, the reader, the stream) | **0.03** | **0.08** | **0.62** |
| the rows | 0.71 | 0.54 | 0.58 |
| the layers | 26.76 | 25.51 | 26.65 |
| the moves; until the logits are in RAM; copying them out | 0.97; 0.34; 0.09 | 0.95; 0.36; 0.09 | 0.97; 0.36; 0.09 |
| a token on the CPU's clock | 29.15 | 27.77 | 29.51 |

- The first two columns are one text: the server's reply and `run`'s have every share of picks the same,
  and two runs with the same hot set write the same text (`results/README.md`). The server's own work, all of it
  in "outside the engine" (the time from a step's return to the next step: the sampler, the second
  `most_likely` for the log's statistic, the reader, the event and its write, the check that the client is
  there), is **0.05 ms a token above `run`'s**. The served run was 1.4 ms a token faster than `run`, in the
  waits for the drive (3.36 ms for 4.46, the rows 0.54 for 0.71): the drive's spread between two runs.
- The drawn reply (50 tokens of thinking, 1,450 of the page's code as its answer) spends **0.62 ms**
  outside the engine: 0.54 more than the same server at temperature 0. Most of it is the draw (below). The
  rest is the stream: the reply at temperature 0 put its code into a call that went out whole at its end,
  the drawn one sent an event a token. After the cure a drawn reply that sends an event a token takes 0.19
  ms outside the engine (below), so the events and the draw's three passes are some 0.1 ms together.
- Not measured: the same at 20,000 tokens of context. Reading 20,000 tokens takes some 145 s, which with
  the load leaves no room in a job for a reply. Nothing the server does a token grows with the context
  (by reading `generate` and the reader); what the context adds to the layers is kbench's 0.015 ms for
  every 1,000 positions (results/writing.md).

### What is left of the 3 to 4 ms

Not in the server's path: at temperature 0 the served token and `run`'s are 0.05 ms apart on the same text,
and after the cure the drawn token's caller takes 0.19 ms. What else a real session's tokens have that this job's
do not, with what each would take to settle:

- **The context.** Session 7's long replies ran at 20,000 to 58,000 positions; kbench's 0.015 ms for every
  1,000 positions gives 0.3 to 0.9 ms of it. Not run on the engine here (above).
- **The text.** The rule of 0.5 ms a point of VRAM's share is a fit over session 4's replies, and session 7's
  early replies do not follow it. From the benchmark's 20.0 ms at 78.2% (both switches, the code reply),
  msg_3 wrote 42.3 tok/s at 70.9%, as the rule says, but msg_4 40.3 at 82.9% where the rule says some 56,
  and its five replies at 75 to 83% wrote 38.8 to 41.5 tok/s.
- **The desktop.** Claude Code's terminal draws every streamed piece, Windows Terminal draws on this GPU
  (`results/README.md`: another program drawing on the GPU puts every GPU column some 20% high), and the status
  window reads the whole log every 500 ms (2,799 lines by session 7's end). None was measured: the cheap way
  is `KEYHOLE_TIMES=1` in `code.sh` beside `KEYHOLE_TURNS=1` for one of the real sessions. The server then
  prints, before each prompt, the GPU's clock, the CPU's, and the caller's part (numbers only, into the log):
  a GPU column above this record's 9.75 / 2.59 / 1.24 says the desktop draws on the GPU, a CPU expert above
  45 us says the CPU is shared. That is a decision to make; `code.sh` is not changed here.

### Seen and left

- The server computes `most_likely` a second time a token for its log's statistic (24 us); left.
- At temperature 0, with no tools declared, the model wrote a call of 1,385 tokens (`long`'s first reply);
  a call's value that is not a string by a tool's schema goes out only when complete, so the stream said
  nothing for 38 s. Not this job's; noted.

### Commands

```
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)"); C=$MAIN/results/cache
MFLASH=$MAIN/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf; E=engine/target/release/keyhole-engine.exe
# served, temperature 0 then drawn (b1-long.*): about 125 s
KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 WHO=NAME bash lab/session.sh qwen long OUT $E --vram-gb 6.5
# engine run on the same prompt, and 48 tokens' logits kept (c1-run.txt, kept48.bin): about 110 s
KEPT=results/cache/qwen-served/kept48.bin bash $MAIN/rig.sh NAME 170 bash results/cache/qwen-served/run.sh OUT.txt 1500
# a draw on the kept logits (d1-gates.txt): a second
engine/target/release/kbench.exe argmax results/cache/qwen-served/kept48.bin
# the two builds on one drawn reply (e1-drawn-old.*, e2-drawn-new.*): about 70 s each
KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 WHO=NAME bash lab/session.sh qwen drawn OUT ENGINE.exe --vram-gb 6.5
```

The gates on the change (`d1-gates.txt`, `d2-old-verify.txt`): the unit tests (76 passed), `servecheck` 27 of
27, `verify --still` all 2,208 picks the same, KL 1.3e-9, `f6619eb5c28cdb77`. No control was run.

### Not done, not checked

- A session with the cure (the gain in a session is arithmetic from two replies, above).
- 20,000 tokens or more of context on the served path.
- The desktop as a cause (terminal, status window, GPU drawing): not measured.
- The unit test's temperatures stop at 0.001 and 40; the argument holds for any, the test does not show it.
- After the rebase onto main ee47d25 (since this branch's start: qwen4.rs's loading of two tensors,
  chat.sh, lab and docs) the gates were not run again: none of the changed code is this branch's.

## Host time behind a written token on an RX 9070 XT and a Ryzen 9 5900X

### Where a written token's time goes

The code reply, 600 tokens, at `f5f837d` (4,578 experts in VRAM: the driver gave the engine a budget of
13.14 GB, for 15.46 to 15.86 on `rig.json`'s PC; other programs held some 3.7 GB of the card, the
largest a desktop wallpaper's 1.08 GB and the window manager's 1.08 GB): written **106.90 tok/s**, the
prompt read at 586.11. On the GPU's clock, ms a token: the layers up to their picks 2.23, their
shared and VRAM experts 1.19, idle until the CPU's sums 2.34, the output 0.38. The CPU's experts:
52 us a call and 68.3 us an expert in that job, 41 to 50 and 53 to 64 in later ones (`rig.json`'s PC: 25
and 27.5, `results/writing.md`).

The report's line for a run's end said where a pass lost most: the logits were in RAM 1.19 ms after
the CPU's last sum, and the CPU began to wait for them 3.53 ms after it (runs of one position made
ahead; 3.55 for runs of two, 3.82 of three); on `rig.json`'s PC the CPU had them at 1.26 to 1.38
(`results/archive/writing-history.md`, "A checking run's commands made ahead"). Timed with marks that were not kept,
ms a pass, means over the 265 passes of one run:

| between the run's last CPU part and the wait for the logits | us |
|---|---|
| `guess_found`: its kernel encoded | 263 |
| `guess_found`: its submission | 1,243 |
| the same submission after an explicit `device.poll(Maintain::Poll)` just before it | 443, the poll 955 |
| `head_run` (the head's catch-up): encoding 171, submission 226, the rest | 538 in all |
| `guess_step`: the first step's commands | 240 |
| `guess_step`: the chain's 13 command buffers encoded (`Chain::encode`) | 705 |
| `guess_step`: its submission | 195 |

wgpu 24 lets go of a submission's command buffers at the first submission or poll that finds it done
(wgpu-core's `Queue::submit` ends with `Device::maintain`): for a run made ahead, all 40 layers in one
submission, that was `guess_found`'s submission, 0.95 ms of this CPU. And `chain_ahead`, which makes
the chain's command buffers while the CPU waits for the logits, made none here: the logits were
already there.

### On the reference PC

`rig.json`'s PC (RX 7900 GRE, Adrenalin 26.11.2; Ryzen 7 7800X3D, AVX-512), on 2026-12-10: this
change and the RDNA4 loops change ([../cards.md](../cards.md#a-second-pc-rx-9070-xt-rdna4-and-ryzen-9-5900x-no-avx-512)) applied together on that day's main,
against main built the same hour, one rig job at a time. Main had the head's `engine dump` by then,
whose copy of the run's residuals `catch_up` now makes; a catch-up made during the run is not taken
while a dump runs. Variables as in [README.md](../README.md) and above, with `HEAD4` the head's 8-bit
file (`$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf`) and `MQ4E` the 4-bit-experts file
(`$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf`).

**The tests and the gates.** `cargo test --release --offline --no-fail-fast`: 183 passed, 0 failed
(main's 180 and `unroll.rs`'s three). No run printed the unroll probe's line: it finds this card's
driver right, so the kernels compiled are main's. Each gate gave main's hashes with either engine:

```
$E verify $MUX $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still --batch 46   # ccedd55e2892fec9
$E verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9 --still              # 7b1ae35bde8da98a
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still --batch 46         # c01cb1a95f03ab1d
$E back $MUX $C4/warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40 --head $HEAD4Q
    # 9 of 9 rows, 2e3cf5d115934423 and d7afd732ecd24384
KEYHOLE_KVRAM=1 KEYHOLE_KVRAM_SLOTS=4 $E back $MQ4 $C4/warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 9 --still \
    --batch 4 --tokens 8 --at 40 --top-k 8 --head $HEAD4    # 9 of 9 rows, 9aef1ff30e0ac980 and c9b9c854a56c2fa1
engine/target/release/kbench.exe rewrites                  # ends with "the same bits"
```

**The bits of a pass with drafts.** As "The bits" above (the code prompt, 64 tokens, `--vram-gb 9
--still --batch 256`, `KEYHOLE_TRACE`), with the word's settings. UD-IQ4_XS: the trace `cbf93aa453454d4b`
(1,326 lines) and the text `9a43fe91f91d` for main, this change, its four switches set to 0, and
`KEYHOLE_POOL_PIN=1`; the text is the one the RX 9070 XT wrote. Flash-Next with its head, exact
(`$MFLASH`, `--ram-gb 24 --no-wait 0 --ctx 4096`): `f6712f8bbbf87656` (1,382 lines) and the text
`15ee9a67a23e` for main and this change. At `--ctx 32768` the head and the context's keys left room
for only 2,737 to 2,739 of the 3,255 experts `--vram-gb 9` asks for, and the engine says such runs do
not give the same bits: there the two traces parted at the prompt's layer 38, with the same text.

**The speed.** UD-IQ4_XS as the app starts it, the code prompt and 1,000 tokens, each in turn in one
rig job in mirrored order:

```
env KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
    KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
    $E run $MUX $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 1000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
# drawn: the same with --temperature 1 --top-p 0.95 --top-k 20 --seed 1
```

| written tok/s | the most likely token | drawn |
|---|---|---|
| main | 217.60, 217.15 | 205.61, 205.47 |
| this change | 219.19, 219.13 | 205.76, 206.50 |
| this change, its four switches set to 0 | 217.50, 217.74 | not run |
| this change, `KEYHOLE_POOL_PIN=1` | 218.27, 218.87 | not run |

The text was the same within each column (`0b1f4464641c` in 300 passes, `13c755798b28` in 357), and
the prompt was read at 987 to 997 tok/s in every run. So 0.8% more written on the most likely token
and 0.3% drawn: less than on the Ryzen 9 5900X, because this CPU spent less on those commands to
begin with. From the layers' end to the wait for the logits, passes that checked 1 to 3 positions
(the runs made ahead) took 1.12 to 1.38 ms on main and 0.47 to 0.55 with this change; passes of 4 to
8 positions, which are not made ahead, took 0.54 to 0.83 on both, and half of all passes checked 4.
The pinned pool, 7 workers for 11, wrote no faster than this change without it, so it stays off.

Flash-Next, exact with its head, following the code reply's kept 250 tokens (`results/drafting.md`), the
app's spare of 1.2 GB, in turn main, this change, this change, main:

```
KEYHOLE_HEAD_LIST=65536 KEYHOLE_SPARE_GB=1.2 $E run $MFLASH $C/qwen-engine/warm-wiki-1200.bin $C/qwen-engine/code.bin \
    --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD --follow $C/qwen-engine/exact-code-250.bin
```

62.06 and 62.61 tok/s on main, 62.09 and 63.02 with this change: the same within the runs' spread
(77 or 79 passes in both builds, as the experts in VRAM fell: 2,144 or 2,145).

**Not checked here:** Flash-Next's own gates (`verify` with and without `--still`, the sparse
attention's, going back with the head) with this change, beyond the trace above; a served session.

## What a coding client asks of the engine

### A session after the moves' copy engine and BAR: 53.8 tok/s (2026-12-04)

A real session of Claude Code on the engine, through `code.sh` in its default mode: never waiting,
the drafting head, the rank-32 Swift-1.5 LoRA, a context of 65,536 shed at 32,768 with two steps
left whole. `main` had the moves on the copy engine and packed straight into VRAM (`results/drafting.md`).

```
python -I lab/logparts.py results/cache/code.log
python -I lab/session_log.py results/cache/code.log --shed
```

- **Speed.** 26 requests wrote 58,032 tokens in 1,078 s: 53.8 tok/s. That was 56.2 tok/s at
  prompts under 16k and 52.7 from 16k to 32k; no prompt passed 29,760 tokens. Reading took 33,404
  prompt tokens in 236 s. The sessions of 2026-11-30, before the two changes, wrote 46.9 and 46.3
  tok/s, and 47.5 and 49.7 in the same two bands. They did other work. The head kept as much as
  then: 3.19 tokens a pass and 79% of drafts, against 3.12 and 78%.
- **Where a token went.** The CPU's experts took 9.42 ms of 18.6 ms a token (47.4 us an expert), and
  the GPU waited 4.39 ms for their sums. VRAM held 54.2% of the picks, RAM 45.6% and the drive
  0.15%; 4.9% were stood in for. By thirds of the session the speed was 57.1, 57.4 and 49.3 tok/s,
  as VRAM's share fell from 59.7% to 49.2% and the CPU's experts rose from 8.2 to 10.8 ms a token.
- **What was written.** Calls were 50,568 of the 58,032 tokens (87%), mostly files written whole.
  Thinking took 7,382 and answers 82. The head's first pick was the written token at 95.3% of the
  calls' tokens and 79.6% of the thinking's.
- **The calls.** The client's transcript holds 23 calls:
  - 15 ran as meant.
  - 5 were Bash calls whose whole command was the line the server puts in place of a long argument
    of an earlier step ("[N characters of this argument are no longer shown ...]"). The model wrote
    the line itself: the count in three of them was 97, and the server shortens no string of 400
    characters or fewer. Bash stopped at the line's apostrophe (exit code 2).
  - 1 file written in one call was cut by the reply's room (16,384 tokens at this context). The
    file tool kept its 30,026 characters, as built, and the next call sent the path and the mode.
  - 2 failed in a script of the model's own, written to patch a file. The server's log also counts
    2 replies with a call whose arguments were no JSON object; in one of them the client went away
    in the middle of the reply.

## Qwen3.8-Flash-Next from its 8-bit file

### How fast exact mode writes

The two kept replies, written exactly by each file in turn in one hour, with the drive quiet
(one rig job each run):

```
KEYHOLE_TIMES=1 $E run $MQ8 $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --follow $C/qwen-engine/lead-exact-code-250.bin --save $C/q8-file/q8-follow-code.bin
KEYHOLE_TIMES=1 $E run $MQ8 $WARMQ $C/qwen-ref/prose-tokens.bin --ctx 32768 --ram-gb 24 --follow $C/qwen-engine/lead-exact-prose-250.bin --save $C/q8-file/q8-follow-prose.bin
(the 4-bit file: the same with $MFLASH and no --save)
```

| exact, 250 tokens written | the 8-bit file | the 4-bit file |
|---|---|---|
| the code reply | **11.26 tok/s** | 21.59 tok/s |
| its prompt, 1,354 tokens in one batch | 86.97 tok/s | 131.56 tok/s |
| the prose reply | **9.36 tok/s** | 19.00 tok/s |
| experts a written token reads from the SSD: code; prose | 57.3; 70.0 | 20.3; 21.9 |
| ms a token, the GPU and hand-offs, the SSD, the CPU's experts: code | 12.6, 55.1, 20.2 | 12.9, 24.5, 8.3 |
| the same: prose | 11.4, 64.2, 30.5 | 11.3, 26.5, 14.1 |

So the drive decides it. The GPU's part is the same. A token reads 2.8 to 3.2 times as many
experts from the SSD, each of 1.89 times the bytes, and waits 2.2 to 2.4 times as long for them
(55 and 64 ms for 25 and 27); the CPU's experts take 2.2 to 2.4 times as long too. (A replay of recorded routing through the store's rules at
the 8-bit sizes, `lab/qkeep.py`'s `engine`, had predicted 54.9 reads a token for the code reply's
first 250 tokens; the engine read 57.3.)

**Served, in the chat window** (below, "The chat window on it"): the model's replies, drawn as the
server draws (temperature 1), were written at 7.5, 7.7 and 8.6 tok/s; the first request, 1,519
tokens of system text, tools and the question, was read in 33.3 s (45.6 tok/s), and each next one
read its 36 or 37 new tokens in 2.8 s. What to expect: about 8 tok/s written, so a reply of 300
tokens in about 40 s and 20,000 written tokens in about 40 minutes, plus what the prompts read: a
first request about 35 s, a short tail about 3 s, a long tool result at 45 to 90 tok/s. The
4-bit file in exact mode writes a session at 18.6 to 22.6 tok/s (`docs/modes.md`).
