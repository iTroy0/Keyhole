# Writing a token

What a written token costs on the GPU and the CPU, and what was done about it. Speeds by file and release: [docs/benchmarks.md](../docs/benchmarks.md).

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/writing-history.md).

- Half of a pass is the layers up to their picks, whose large products take what their bytes take: a plain read gets 565 to 568 GB/s of the RX 7900 GRE's rated 576 ([the floor](#what-holds-today)).
- RAM gives the CPU 63 GB/s from two threads on, and that sets the pace of the experts VRAM does not hold ([RAM's rate](#the-rams-rate-63-gbs-whatever-reads-it)). They are few in a short reply and more in a long chat.
- Deep in a chat of 113,000 tokens UD-IQ4_XS writes 301.4 and 300.1 tok/s for release 0.1.24's 289.4: a long run's commands are made by a thread of their own, and moves are packed while the CPU has nothing else to do ([how](#a-long-runs-commands-the-moves-gaps-and-a-draft-step-without-its-checks-2026-12-22)).
- A pass's commands go to the driver past wgpu's recording, recorded anew for every pass, kernels that need nothing of each other run beside each other, and the layers that wait for the CPU read the next one's weights into the card's cache: together some 4% a pass ([how](#a-passs-commands-past-wgpu-the-next-layer-read-ahead-by-the-layers-that-wait-and-passes-of-up-to-16-2026-12-24)). Recorded once and played again the commands had the GPU reset in long chats ([the resets](#a-written-pass-on-the-cpu-on-the-gpu-and-in-the-apps-window-2026-12-22)).
- A run's barriers name the buffers they are for: over all memory, each had AMD's driver empty the card's second-level cache, 0.65% of a pass ([how](#a-runs-barriers-name-the-buffers-they-are-for-2026-12-24)).
- A pass goes to the GPU in one submission, what lies behind its run with it: between two submissions the card stands still for 54 to 77 µs, and a pass had four. 1.5% of a pass ([how](#a-pass-in-one-submission-2026-12-24)).
- A pass copies up to 15 tokens out of the context, and from 8 positions on computes VRAM's experts by expert: a file is written again at 563 tok/s for release 0.1.25's 437 ([passes of up to 16](#a-passs-commands-past-wgpu-the-next-layer-read-ahead-by-the-layers-that-wait-and-passes-of-up-to-16-2026-12-24)).
- The kernels take shapes by the card's maker, every shape with the same bits ([a step's](#a-written-tokens-kernels-in-shapes-of-their-own-2026-12-18), [the experts'](#a-steps-vram-experts)).
- Another number of experts in VRAM is another text, so compare speeds on the same text or at the same passes ([why](#a-written-pass-on-the-cpu-on-the-gpu-and-in-the-apps-window-2026-12-22)).
- A top-k draw takes 56 us where weighing and sorting all took 4,456 ([the draw](#the-draw)).

### Where a pass's time goes

UD-IQ4_XS, the code reply ([writing-history.md](archive/writing-history.md#where-a-written-passs-time-goes-on-release-018-2026-12-11), "Where a written pass's time goes on release 0.1.8"): 711
passes of 16.8 ms, 4.22 tokens a pass, VRAM serving 96.5% of the picks. A pass costs some 8.3 ms and 1.75 ms a
position it checks. A pass of four positions, 14.9 ms: the layers up to their picks 7.19, the shared and VRAM experts
4.08, drafting 1.42, the output 0.92, the wait for the CPU's sums 0.47.

### What limits it now

- **The card's memory.** Half of a pass is the layers up to their picks, whose large products take what their bytes
  take: the linear layers' input 1.519 ms a step where its bytes at 540 GB/s take 1.493, the output matrix 0.97 for
  1.00; a plain read gets 565 to 568 GB/s of the card's rated 576 ([writing.md](#what-holds-today), "What holds
  today").
- **Many small kernels.** The router's product and picks, the indexer's kernels, the write-backs and the delta rule
  each run a few microseconds above what their bytes take, forty layers a pass; none stands out, and nothing was found
  that takes 0.4 ms off a step with its bits kept ([writing.md](#the-gpus-part-of-a-written-token-kernel-by-kernel), the twentieth pass).
- **The head.** It is one layer and drafts a token further than the model has computed: where the text is drawn a
  pass keeps about 2 tokens. Training it on the model's own replies kept a point more of its drafts.
- **On the larger files and at a long context, RAM.** The CPU computes the experts VRAM does not hold at RAM's 61 to
  63 GB/s. In a session on the 4-bit-experts file to 255,000 tokens, before the old positions' keys went to RAM, the GPU
  waited for them 10.6 of a pass of eight positions' 35.0 ms ([writing-history.md](archive/writing-history.md#what-a-passs-further-positions-cost-and-the-matrix-units-on-short-runs-6-times-slower-2026-12-10), "What a pass's further
  positions cost"). On UD-Q5_K_M at a context of 262,144 a real session's GPU waited 26% of its writing; the GPU computing a share
  of a pass's RAM experts, fetched by its copy engine, was priced on 2026-12-13 at some 4.6% of that writing and is not
  built yet ([writing-history.md](archive/writing-history.md#the-gpus-share-of-a-written-passs-ram-experts-priced-some-46-of-the-writing-at-a-long-context-2026-12-13-not-built), "The GPU's share of a written pass's RAM experts, priced"); more experts in
  VRAM by a smaller cache of old keys gave under 3% ([long-context-history.md](archive/long-context-history.md#the-caches-size-against-the-experts-it-keeps-in-vram-under-3-on-ud-q5_k_m-2026-12-13), "The cache's size against the experts it
  keeps in VRAM"), and the processor's L3 would keep none of them from one pass to the next
  ([docs/negative-results.md](../docs/negative-results.md)).
- **What was priced on 2026-12-11 and not built**, each under 2% ([docs/negative-results.md](../docs/negative-results.md)):
  a run's experts each read once and runs of more than 8 positions (both built since, [2026-12-24](#a-passs-commands-past-wgpu-the-next-layer-read-ahead-by-the-layers-that-wait-and-passes-of-up-to-16-2026-12-24)), the head's list with more tokens, a K-quant
  sub-block's scale taken out of its sum, the delta rule's sums in parallel parts.

**The AVX2 path.** A processor without AVX-512 computes the CPU's experts with AVX2 kernels that give the same bits
(every gate prints the same hash; [cards.md](cards.md#the-cpus-kernels-with-avx2-the-same-bits-3-to-5-slower-on-the-reference-pc)). Forced on this PC it cost the 4-bit-experts file's writing some
4 to 6%. It was run on a Ryzen 9 5900X with an RX 9070 XT ([writing.md](#host-time-behind-a-written-token-on-an-rx-9070-xt-and-a-ryzen-9-5900x)).

**Not re-checked for this page:** the files on tasks, never waiting's distance from exact on the K-quant files, the
8-bit and unsloth files' gates at a long context ([writing.md](#qwen4-35b-a3b-on-the-engine-the-gate-and-the-first-speeds) and [files-history.md](archive/files-history.md#not-checked), "Not
checked").

### On Qwen3.8-Flash-Next

The code reply without the head, ms a token (`KEYHOLE_TIMES=1`): on the GPU's clock, the layers up
to their picks 8.0, the shared and VRAM experts 3.1, idle until the CPU's sums 5.9, the output 1.2;
on the CPU's, the experts that RAM holds 6.3 (45.7 us an expert, the floor 44.0). In sessions the
CPU's experts take 8.4 to 9.8 ms a token: the longer the context, the fewer experts VRAM holds.

- **RAM gives the CPU 61 to 63 GB/s**, whatever reads it, where two channels carry 96. A fabric
  clock raised from 2,000 to 2,133 MHz left it the same; what holds it is not known
  ([writing.md](#the-rams-rate-63-gbs-whatever-reads-it), "The RAM's rate").
- **With the head, the moves' packing.** A pass moves about 26 experts out of VRAM and 26 in (144
  MB). The card's copy engine copies the ones that leave beside the draft steps, and the CPU packs
  the ones that come straight into their slots through the card's BAR, so the checking run no
  longer waits for copies, and the moves move about 145 MB a pass through RAM instead of 290. The
  draft steps still wait 0.75 to 0.86 ms a pass for the packing. The copy engine gained about 3%
  on the code reply with the head, and packing into VRAM about 3% more ([writing.md](#the-moves-on-the-copy-engine-about-3-with-the-head), "The
  moves on the copy engine" and "The moves packed straight into VRAM").
- **The drive ages a file.** Flash-Next's file read 6.3 GB/s just after it was written again in
  order, 5.1 a day or two later. Each start prints the rate ("the drive: ... GB/s"); written again,
  the file reads as when new ([placement.md](placement.md#the-file-written-anew), "The file written anew").

## Qwen4-35B-A3B on the engine: the gate and the first speeds

**Status:** measured from 2026-12-04 to 2026-12-13, each later section dated in its title, one rig job at a time on
the PC of `rig.json`, on the files of [docs/qwen4-35b.md](../docs/qwen4-35b.md) section 1. The engine runs the model
exactly against the lab's reference, with and without its drafting head, and never waiting. The first sections'
speeds are first measurements of each mode, not a speed of record; no control was run.

The model is Flash-Next's architecture smaller ([docs/qwen4-35b.md](../docs/qwen4-35b.md)). Variables
as in [README.md](README.md), and:

```
MQ4=$MAIN/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
HEAD4=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf
C4=$C/qwen4-35b
```

### The moves that arrive late (2026-12-06)

A written token's moves held its pass up. Before a checking run the pass waited for the packer and
the copy engine; a pass of one position packed its moves behind its output, on the CPU's path to
the logits. On the chat prompt (10,000 tokens, 600 written, the head, the 4-bit word's settings)
that was 0.3 to 0.5 ms a pass at 2 moves a step, and about a millisecond at 8.

Where RAM holds every expert VRAM lacks (this file at 16 GB of RAM: 8,979 slots for 4,852 to 7,415
lacking), a call of `trade` now settles its moves where it did, by the same rule. The expert that
leaves VRAM leaves the tables at once, as before. The one that comes stays RAM's, pinned there, and
the CPU computes it from RAM meanwhile. A thread of its own packs it over the pool once the next
run's layers are done (while the GPU computes the output and the head drafts the next pass, when
the CPU's experts do not run), and the copy engine copies it into the slot the other left, which
no run reads. It becomes VRAM's at the start of the second run of the model after the run whose
picks moved it: one run later than before, at a fixed point whatever the copies took, so that
which experts VRAM holds at each token follows from the tokens alone. A run waits there for a copy
that is late. Before anything else that reads or changes which slot an expert is in (a batch and
each of its pieces, the keys' room, the rows lent back, a restart), every move on its way is made
VRAM's at once. With RAM holding every expert, none that leaves is read from the drive again, so a
step moves up to 8 in exact mode too (`LATE_MOVES`). Elsewhere (Flash-Next, the 8-bit file, a small
RAM) the moves are as before. `KEYHOLE_LATE=0` gives the old timing everywhere
(`engine/src/qwen4/moves.rs`, `Late`).

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 \
  --head $HEAD4Q [--temperature 1 --top-p 0.95 --top-k 20 --seed 1] [--vram-gb G] [--moves N] [--follow KEPT.bin]
```

**Like for like on one kept drawn text** (`--follow`, both builds run from the same folder, in turn
in one rig job; the build before against the build with the late moves, as merged with the
session's other changes of the day):

| experts in VRAM | written, tok/s | read, tok/s | RAM's share of the written picks | a pass of 1, 2, 3 positions, ms |
|---|---|---|---|---|
| 5,410, before | 102.27, 102.58 | 799.3, 800.0 | 9.5% | 11.8, 15.5, 17.6 |
| 5,410, after | 107.51 (106.70 keeping the text) | 848.1 | 7.1% | 11.3, 14.5, 16.8 |
| 3,955, before | 97.16, 97.20 | 784.9, 785.6 | 17.1% | 12.2, 16.4, 18.9 |
| 3,955, after | 102.37, 102.50 | 827.8, 827.8 | 12.4% | 11.8, 15.3, 18.0 |

(The read and part of the written speed come from the other changes merged beside this one; RAM's
share of the written picks is this change's.)

**The late moves alone**, one run each beside the build before in the same job, the most likely
token (each run its own text, so read the shares and the passes' parts before the tok/s):

| experts in VRAM | 2 a step at once | 8 a step, late | 16 a step, late |
|---|---|---|---|
| 5,388 | 107.84 tok/s, RAM 11.9% of the picks | 112.90, 8.0% | 114.53, 7.7% |
| 3,955 | 92.44, 20.1% | 100.30, 13.4% | |
| 2,825 | 94.67, 27.4% | 104.98, 18.0% | 101.72, 16.5% |

Drawn as the server draws: 3,955 experts 107.30 tok/s (13.5%) against 99.38 (23.4%); 5,388 141.94
(11.0%) against 142.05 (11.7%), a reply that gains little from any move. With 8 a step on both
sides (3,955): the late moves 104.86 tok/s against 99.48, a pass of 1, 2, 3 positions 11.7, 15.1,
18.0 ms against 12.4, 15.9, 19.0; the pass waited 0.00 ms for the packer and 0.05 for the copy
engine against 0.49 and 0.16.

- **A pass of one position** drafts in 0.08 to 0.10 ms where it took 0.36 to 0.47, and spends 1.06
  to 1.10 ms after its layers where it spent 1.42 to 1.51.
- **The packing stays out of the CPU's experts' way.** KEYHOLE_TIMES counts the thread's jobs
  packed while a run's layers were under way: 1 of 249 to 404 in every run. A job packed in 0.5 to
  1.1 ms and its copies were done 1.0 to 1.7 ms after it began; a run waited 0.04 to 0.06 ms a pass
  for one that was late (0.11 at 16 a step).
- **What arriving a run later costs**, replayed through a copy of the rule on recorded routing (the
  passes' sizes as the engine wrote them): 0.2 to 0.6 points of the written picks on the most likely
  token's text, 0.3 to 1.0 on a drawn one. The replay's 8.21% at 5,388 experts against the engine's
  8.0%.
- **Exact.** Where an expert is computed moves the last bits and no pick. The `--still` gates print
  their hashes. With experts moving, UD-Q4_K_M prints `1473da52e9df4fdb` (306 moves; `KEYHOLE_LATE=0`
  `21dc5e3f7572de96`, 88 moves) and the 4-bit-experts file `8186ed5c33755dce` (217 moves;
  `KEYHOLE_LATE=0` `ff090eeae4de6577`, 87 moves), each twice, every one of the 1,840 picks the lab's
  and the KL as without moves (-6.7e-10, 1.3e-9). Going back with moves on their way (`back $MQ4E
  ... --vram-gb 9 --batch 4 --tokens 8 --at 40` without `--still`): all 600 and all 1,600 picks the
  same, KL 3.7e-13, `caaf998d712c834d` twice (before: `8fa68682b17d37be`). The keys' room with experts
  moving (`KEYHOLE_ROOM_X=100 verify $MQ4E ... --vram-gb 9 --ctx 32768`): all 1,840 picks, KL 1.3e-9,
  `1d6181e634248dc2` twice (the room's steps make the moves on their way VRAM's at once, so the hash is
  not the gate's; with 1,000: `f5cf17a022b9b4db`). Flash-Next's gates with experts moving are
  unchanged (`17824bbef4fa73ec`, `af0aea7703ac6ea4`): RAM lacks the room there. A scripted session of
  Claude Code against `engine serve` ran.
- **Not measured:** a session at a long context, where the gain is largest (the keys take VRAM's
  room); the K-quant files' speed; the moves packed straight into VRAM (`KEYHOLE_BAR=1`).

### What a drawn pass spends around its layers: three fixed costs down (2026-12-06, night)

A served session of 262 requests at a context of 262,144 with 16-bit keys, drawn as the server draws, made
131,664 passes for 269,308 tokens: 2.05 tokens a pass, and a pass's first position costs four of its further
ones, so 0.1 ms off every pass is 0.6% of its writing. Three of a pass's fixed costs were taken down, each with a
switch that turns it off. The kept drawn reply of the session-like prompt (600 tokens, temperature 1, top-p 0.95,
top-k 20, seed 1) followed with `--follow`, main `97ceee3` and the build in turn in one job, both with 5,407
experts in VRAM; and the same prompt drawn at seed 1 without following, where both builds wrote the same text
(md5 `940f362a2fa9`).

- **The next runs' commands on a thread of their own** (`KEYHOLE_MAKER=0`: between the run's CPU parts, as
  before). Made a layer at a time between a run's CPU parts, they took the CPU over 150 us at 2.5% of layers
  (99th percentile 322 us, the longest 1.05 ms), and the CPU then came late for its picks: 0.16 ms a run of one
  position, 0.29 of two, 0.52 of three, 0.89 of four. A thread of its own makes them now, the encoders and the
  CPU's part borrowing the model's fields apart (`Enc`, `CpuPart`); the run's own thread does nothing but its
  CPU parts. Late 0.06, 0.16, 0.38 and 0.26 ms a run; the GPU's wait for the CPU's sums 1.11, 1.55, 2.20, 2.56 to
  0.91, 1.35, 2.19, 1.58 ms; a pass 11.7, 15.2, 17.4, 19.4 to 11.5, 15.0, 17.4, 18.4 ms; 103.41 to 104.52 tok/s.
- **A drawn token's pick in one pass over the logits** (`KEYHOLE_PICK=0`: three, as before). `pick_and_best`
  went over the 248,320 logits three times (the most likely, the k-th largest, the ones it weighs); one pass finds
  all three (`drawn_in_one_pass`): a run of 64 logits below the floor so far is passed over at once, and the floor
  only rises. The same places, weights, order and number, so the same token (a unit test against the three passes
  on logits with ties at the top and at the k-th place, zeros of both signs, infinities and NaN; NaN logits take
  the three passes). `kbench argmax` on the 600 positions of the kept run: 26 to 27 us a draw for 66 to 68, the
  most 54 to 55 for 152 to 159, the same tokens. In the engine the caller's picks went from 0.09, 0.15, 0.21, 0.30
  ms a pass of one to four positions to 0.04, 0.07, 0.09, 0.11.
- **A pass's guess drawn** (`KEYHOLE_GUESS_DRAWN=0`: the most likely token, as before). The next pass's first
  draft step runs behind the output on a guess of the token the pass will end on (`KEYHOLE_GUESS`), which was the
  GPU's most likely token: where tokens are drawn the draw is another at 13 to 33% of passes, and the step then
  ran again. A caller that draws one number a token says which numbers its next draws will take
  (`Sampler::draws`; `run`, `chat` and the server where no token is forced), and the guess is now the caller's own
  draw from the run's logits once they are read (`Draws::pick_logits`). On the kept text it held at 425 of 427
  passes for 286, drawn at 267 of 268 for 233; the wait for the first draft step went from 0.18 to 0.04 ms a pass,
  drafting in a pass of one position from 0.28 to 0.10 ms; a pass of one to four positions 11.5, 14.9, 17.6, 20.8
  to 11.2, 14.9, 17.2, 18.9 ms; 104.24 to 106.14 tok/s.

**The thread of its own, on and off in turn** (`KEYHOLE_MAKER=1` and `0`, one build with all three, each run
following the kept text, one job a load): at the default load 105.91 and 104.16 tok/s on, 104.89 and 106.88 off
(a pass of one to four positions 11.2, 15.4, 16.9, 18.5 and 11.6, 15.0, 17.4, 18.6 ms on; 11.4, 15.1, 17.3, 18.8
and 11.2, 14.7, 17.1, 19.6 off); with the 1,899 experts a full context of 262,144 leaves VRAM (`KEYHOLE_KV16=1
--ctx 262144 --vram-gb 3.361`) 87.24 and 89.63 on, 87.59 and 87.96 off (13.3, 18.4, 22.5, 24.3 and 13.0, 18.0,
21.3, 24.1 ms on; 13.1, 18.7, 21.8, 25.2 and 13.2, 18.2, 22.2, 24.9 off). The run's own thread no longer makes
commands (0.3 to 0.9 ms a pass on the CPU's clock for 2.9 to 4.8) and is late for its picks less often, but the
reply's speed does not show it beyond what two runs of one setting differ by (1 to 2.5%): with the pair above,
+1.1%, +1.0% and -2.5%, and -0.4% and +1.9% at a full context. It stays on.

Where "until the logits are in RAM" goes on this build, a drawn run made ahead (ms after the CPU's last sum, a run
of one, two and four positions): the output starts at 0.09, 0.10 and 0.06 (its own submission), its kernels end at
1.12, 1.13 and 1.12, the logits' copy into RAM (1 MB a position) is done at 1.13, 1.15 and 1.21, and the CPU has
them at 1.26, 1.32 and 1.38, after the GPU's most likely token and the guess's part. The copy is 0.01 to 0.08 ms:
bringing back fewer bytes would gain little.

Not checked: Flash-Next's speed with these (its gates pass), the never-waiting mode.

### What the moves cost a written pass, and a cheaper planning (2026-12-06)

With KEYHOLE_TIMES the engine now prints, when the model goes, what the moves cost the main thread
in ms a run of the model: planning (with its parts), giving the moves' thread its jobs, and
settling what arrives (with the wait for the thread, and the part of that wait spent on a prompt's
moves).

The measurement: the chat prompt, then a kept drawn reply of 600 tokens followed (`--follow`), at
the default load (5,407 experts in VRAM) and at a full context's room (`KEYHOLE_KV16=1 --ctx 262144
--vram-gb 3.361`: 1,899 experts, where a step's 8 moves are all used).

The build before:

| | planning | of it choosing the pairs | the tables | giving the jobs | settling | of it waiting | of that for a prompt's |
|---|---|---|---|---|---|---|---|
| 5,407 experts | 0.108 | 0.083 | 0.010 | 0.024 | 0.204 | 0.151 | 0.145 |
| 1,899 experts | 0.097 | 0.059 | 0.019 | 0.029 | 0.270 | 0.201 | 0.179 |

So a written pass's own wait for its moves was 0.006 to 0.022 ms. Most of the wait was a prompt's:
a piece's last two layers' moves, which the moves' thread may copy only two layers on, were waited
for at the next piece's start and at the reply's (62 ms over the chat prompt's read).

Two changes, each keeping the same moves and the same bits:

- **A step's choosing weighs only the layers that have one to come.** It reads VRAM's experts of
  those layers alone, instead of scanning all 10,240 slots. `tiers::trades` weighs no other layer,
  so it chooses the same pairs.
- **A piece's last two layers make their moves at once**, as before the prompts' moves arrived late.

After them, in the same sitting as the build before (ms a run of the model):

| | planning | of it choosing | settling | of it waiting | of that for a prompt's |
|---|---|---|---|---|---|
| 5,407 experts | 0.067 | 0.042 | 0.060 | 0.007 | 0.000 |
| 1,899 experts | 0.098 | 0.057 | 0.091 | 0.020 | 0.000 |

At a full context nearly every layer has an expert to come, so choosing costs what it did.

- **The read:** 993.70 tok/s against 976.99 at 5,407 experts, and 727.38 against 716.93 at 1,899.
  The pairs of pieces took the same or less time a layer.
- **The written passes:** level within one pair. A pass of 1, 2, 3, 4 positions took 11.7, 15.1,
  17.4, 18.2 ms against 11.4, 14.7, 17.4, 17.8 at 5,407 experts. That run's CPU experts were slower
  (42 us a call against 29), and the GPU waited 1.10 ms for them in a pass of one position against
  0.76. At 1,899 experts: 13.3, 18.7, 22.2, 26.5 against 13.5, 18.6, 22.2, 25.2.
- **Written tok/s:** 103.82 against 106.34, and 86.58 against 86.10.
- **"The moves"** in a pass of one position: 0.08 ms against 0.13.
- **The checking run's wait** for the copy engine and the moves: 0.05 and 0.07 ms a pass against
  0.19 and 0.25.

**Exact:**

- The chat prompt read and 20 tokens written at `--vram-gb 9` (5,086 experts in VRAM): the same
  19,905,692 bytes as the build before (md5 `2fe90cc09dd787fcc23a3be3ae59ebbd`).
- The moving gates print their hashes: UD-Q4_K_M `1473da52e9df4fdb` (306 moves), the 4-bit-experts
  file `8186ed5c33755dce` (217 moves).
- The unit tests: 169 passed.

### A pass's CPU side between two runs: the clock's places, the logits under an event, the n-gram rows read ahead (2026-12-07)

What the main thread does between a run's last layer and the next run's first submission was timed mark by
mark (a temporary account, not kept), on main `8b63c8f`, the kept drawn reply of the session-like prompt
followed as in "A round on reading and writing" above (the word's load, 5,356 experts in VRAM). A pass of one
position, ms a pass:

| part | ms |
|---|---|
| the run's 123 places of the GPU's clock read from the driver (`vkGetQueryPoolResults`, KEYHOLE_TIMES), between the logits and the caller's pick | 0.33 to 0.34 |
| the logits seen through wgpu's mapping: done copying into RAM 1.147 ms after the CPU's last sum, mapped at 1.250 | 0.10 |
| the logits copied out of the mapping, then the guess's draw from them; the next pass's first draft step began after it, 1.356 ms after the last sum | 0.08 and 0.04 |
| the next run's n-gram rows asked for at its start (a checking run's 0.13 to 0.14) | 0.12 to 0.13 |
| the read-ahead (`send_back`) | 0.08 |
| the run's first submission, wgpu's submit of its 40 layers (finishing the encoder: 0.002) | 0.15 to 0.17 |

The app sets KEYHOLE_TIMES for every served session (`app/engine/serve.mjs`), so the first line is a served
pass's too. A run began on the GPU some 0.01 ms after its submission returned: no late start, unlike a draft
step's after the picks' idle (`results/archive/drafting-history.md`, "The twelfth pass").

Built, each keeping every bit (the same commands on the same inputs; the logits are the same bytes, read from
other memory):

- **The clock's places copied into RAM on the GPU.** Behind a run's last place the GPU copies the pool into RAM
  the CPU caches (`vkCmdCopyQueryPoolResults`) and sets an event; the CPU reads that RAM (`Gpu::stamps_in_ram`,
  `copy_stamps`, `stamped_in_ram`): 0.33 ms a pass to 0.001. The prompt had made the pool with 122 places, and
  a run wrote and read 123 of it; now one pool of 123.
- **The logits into RAM under an event** (`Qwen4::logits_ram`). A run in one piece copies its logits into RAM
  the CPU caches and sets an event behind the copy; the CPU polls the device once while the output is computed
  (that lets go of the layers' command buffer), then waits for the event alone, and draws the guess from that
  RAM before the logits are copied out. The copy takes the GPU 0.05 ms where the staging buffer's took 0.01,
  but the CPU has them 0.02 ms after it, and the guess's part is done 1.26 ms after the last sum for 1.33 to
  1.36. A run in halves keeps the staging buffer.
- **The n-gram rows read while the CPU waits for a draft step** (`Qwen4::drafts`, `rows_ahead`): those of the
  pass's token before the first step is waited for, those of the token and the drafts so far before each later
  one; the next run finds them asked for. A run's rows went from 0.12 to 0.34 ms a pass to 0.01 to 0.03.
- KEYHOLE_BETWEEN=0: the logits through the staging buffer and the rows asked for at the run's start, as before.
  The clock's places have no switch: only KEYHOLE_TIMES reads them.

With the clock's 0.33 ms gone, a pass of one position now waits for its first draft step (0.44 ms on the GPU):
0.21 to 0.23 ms a pass against 0.05 to 0.09 on main. So what a pass gains is the guess's earlier start (some
0.07 ms) and the rows (0.1 to 0.3), not the clock's time.

**Like for like** (the command of "A round on reading and writing" with `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536
KEYHOLE_TABLE=1`, following the kept drawn reply; the full context's load with `KEYHOLE_KV16=1 --ctx 262144
--vram-gb 3.361`; main `8b63c8f` and this build from the same folder, in turn in one rig job a pair; "less the
CPU's" is a pass less the GPU's idle while the CPU's experts took longer than its own, a part that moved by up to
0.7 ms a pass between runs of one build):

| load, order | written, tok/s: main, this build | ms a pass of 1, 2, 3, 4 positions: main; this build | the same less the CPU's: main; this build |
|---|---|---|---|
| the word's, main first (this build with the account compiled in and off) | 102.99, 106.27 | 11.6, 15.1, 18.3, 20.3; 11.1, 14.9, 17.9, 19.4 | 10.78, 13.85, 15.72, 18.10; 10.50, 13.94, 16.56, 18.14 |
| the word's, this build first | 107.41, 107.42 | 11.2, 14.7, 16.7, 18.8; 10.9, 14.8, 16.9, 17.9 | 10.67, 13.77, 15.56, 17.26; 10.40, 13.57, 15.45, 17.35 |
| the word's, main first, the final code | 102.74, 107.30 | 11.6, 15.2, 18.4, 22.7; 11.1, 14.7, 17.5, 19.0 | 10.74, 13.78, 15.55, 17.42; 10.52, 13.54, 15.46, 17.57 |
| a full context's (1,899 experts), this build first | 85.38, 85.86 | 13.7, 18.4, 22.9, 26.7; 13.5, 18.6, 23.3, 24.9 | 10.92, 13.81, 15.39, 17.17; 10.63, 13.46, 15.07, 16.76 |
| a full context's, main first, the final code | 86.73, 87.27 (read 856.81, 855.17) | 13.3, 19.0, 21.8, 24.3; 13.0, 18.8, 23.3, 24.1 | not taken |

A pass of one position, less the CPU's, is 0.22 to 0.29 ms shorter in every pair (about 2.5%); passes of two
to four positions moved by -0.35 to +0.8 ms, too few of them to say. The written tok/s differ within what
runs of one build differ by today (main wrote 102.7 to 107.4 at the word's load, against 110.62 at 05:56).

**The bits.** On this build (the code before its last commit, which only resets the logits' event with the others):
the 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4` and with `--batch 46`, all 1,840 picks; its
head's cache `eed15236e4922751` both ways, the GPU's ten the CPU's at 282 of 282 steps; the 4-bit-experts file
`7b1ae35bde8da98a` (also `--batch 46`); UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`. On the
final code: with experts moving, UD-Q4_K_M `1473da52e9df4fdb` twice and the 4-bit-experts file
`8186ed5c33755dce` twice; the reply `46df262d3e0cafc5`; `cargo test`: 173 passed.

**Tried and taken out:** the read-ahead and the n-gram rows after the run's first submission
(`docs/negative-results.md`, "A pass's commands and the CPU's pool").

**Priced, not built:**
- The guess's token found by the GPU behind the output (the top 20 of the logits, then the CPU's draw from
  those 20): the first draft step would begin some 0.05 ms sooner, the logits' copy into RAM and the draw over
  248,320 of them (0.05 + 0.06 ms) against a kernel of some 0.03 to 0.05.
- The read-ahead and the arrival of the moves (0.15 ms a pass after the first step's ten) while the CPU waits
  for the step: the read-ahead reads leavers from VRAM's copies, which must have arrived, and when the moves
  arrive moves what VRAM holds at the next run, so the written text.
- The first draft step itself, 0.44 ms on the GPU against a floor of 0.25 (`results/archive/drafting-history.md`, "The
  eleventh pass"), now what a pass of one position waits for.

**Not checked:** a served session; Flash-Next's speed (its head runs the same code); a run in halves; at the
full context's load the CPU saw the logits' event 0.09 ms after their copy (0.02 at the word's load), not
explained.

### The cache warm-up where VRAM holds few experts: 5% more written at a full context's load (2026-12-07)

Since [2026-12-24](#a-passs-commands-past-wgpu-the-next-layer-read-ahead-by-the-layers-that-wait-and-passes-of-up-to-16-2026-12-24) every run has the warm-up, beside a layer's VRAM experts, and each layer decides on
the GPU whether it reads; `KEYHOLE_WARM=share` is `card`.

At a context of 262,144 with 16-bit keys the keys take the VRAM of experts, and the 4-bit-experts file keeps 1,899 of
its 10,240 there ("What a long context costs a token", above). The CPU then computes some 28% of a written token's
picks at RAM's rate (27.5 to 31 us an expert), and in a pass of one position the GPU waits 2.7 to 3.0 ms for the CPU's
sums, against 0.75 at the word's load of 5,356 experts; the reply is written 16% slower. This section is what was
tried on that wait, the one change that pays, and what did not.

The measurement: the kept drawn reply of the session-like prompt followed (`--follow`, the command of "A round on
reading and writing", above), at a full context's load (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`, 1,899 experts)
or the word's (`--ctx 65536`, 5,356), the builds in turn in one rig job, `KEYHOLE_HALVES=0` unless said. Every run
printed the same agreement with the kept run (572 of 599 positions, KL 7.30e-3): nothing below moves a sum. The rig
was shared with other jobs that day, and a build's runs moved by up to 6% from one job to another (main at the full
load: 85.61 to 91.46 tok/s), so only runs of one job are set side by side.

**What the wait is made of.** At the full load a pass of one position spends, on the GPU's clock, 6.0 ms in the
layers up to their picks, 1.7 in the shared and VRAM experts, 2.7 to 3.0 idle for the CPU's sums and 1.1 in the
output. Of the idle, 2.2 to 2.6 ms is the CPU's part being longer than the GPU's experts (a layer with 1, 2, 3, 4 of
the CPU's experts: 43 to 64, 68 to 100, 96 to 118, 123 to 155 us against the GPU's 47, 44, 41, 37), 0.37 to 0.39 the
hand-off itself (some 10 us a layer there and back) and the rest the CPU late for its picks. The CPU's experts are
RAM's rate: the fit over a run's calls gives 9 to 36 us a call (it moved with the job) and 27.6 to 31.3 us an
expert of 1.77 MB.

**The GPU's cache warm-up, chosen by the CPU's share** (built and kept). The warm-up (`WarmUp`,
`engine/src/qwen4/warm.rs`) reads the next layer's weights into the card's 64 MB cache while the GPU waits for the
CPU's sums, and stops once the CPU says its part is done. The 8-bit words had it; the 4-bit words did not, because
at their load the GPU seldom waits. Now:

- `KEYHOLE_WARM=share` makes the warm-up at the load and puts it in a run's commands only while the CPU computed
  20% or more of the picks of the runs before (`Qwen4::cpu_share`, a running mean in which a run weighs 1/32;
  `SHARE`). The 4-bit and 5-bit words set it (`chat.sh`, the app's `modes.mjs`); `KEYHOLE_WARM=0` turns it off.
- The thread that makes the next runs' commands makes them with the warm-up too (`WarmUp` is shared with it: it only
  records commands). Before, a run with the warm-up made them between its own CPU parts, and the 8-bit words, whose
  every run has the warm-up (`KEYHOLE_WARM=64`), still do: the thread was not measured there.
- The CPU says its part is done once the last call's tasks are all taken (`cpu::run_then`), not with its sum: the
  read stops some 5 us after the word, and said with the sum it held the GPU's join that long (there and back 10.8 to
  13.2 us a layer with 2 to 4 of the CPU's experts before, 10.3 to 11.2 after; 10.1 to 10.3 without the warm-up).

At the full load the layers up to their picks take 5.0 ms a pass of one position for 6.0 (the reads 25 to 27 MiB a
layer, 63% of them stopped by the CPU), 5.1 for 6.5 in a pass of two, 6.2 for 7.5 in a pass of three, 6.7 for 8.4 in
a pass of four. The whole reply, the build before (`8b63c8f`) against this branch, in turn:

| load | job | `8b63c8f`, tok/s | this branch, `KEYHOLE_WARM=share`, tok/s |
|---|---|---|---|
| full | 1 | 86.43, 88.57 | **92.29** (`cfbf46a`) |
| full | 2 | 88.88, 89.74 | **93.28** (`aa953f1`) |
| the word's | 3 | 107.46 | 105.55, 107.90 (`cfbf46a`) |
| the word's | 4 | 110.74 | 110.35, 109.73 (`aa953f1`) |

So 4.4 and 5.5% more written at the full load: a pass of one position 12.4 ms for 13.2, of two 17.5 for 18.2 to
18.8, of four 22.5 for 24.2 to 27.8 (of three 22.0 for 21.6 to 22.4). At the word's load the warm-up stays off (no
read in job 3) and the reply is written as before: 107.90 tok/s against 107.46, where the job's first run, 105.55,
had the CPU's experts at 1.09 ms a token against 0.90 to 0.95 (a job's first run is sometimes the slower one). The
read of the prompt does not change (the warm-up is a written run's). Of the GPU's 1.0 ms a pass of one position
saved up to the picks, 0.2 came back as idle (job 1): the CPU's part longer than the GPU's experts 2.35 ms against 2.21
and 2.25, the hand-off 0.47 against 0.39 and 0.40; the CPU late for its picks 0.06 as before.

`aa953f1` weighed a run 1/8 in the CPU's share. At the word's load, where the CPU computes some 6% of the picks, a
few runs in a row of rare experts then put the warm-up on and off: its reads showed in two runs of job 4, the CPU was
late for its picks 0.12 to 0.14 ms a pass of one position against 0.05, and 5 and 6 runs of one position found no
commands made for them against 3, each change of the warm-up having made the next runs' commands for the other kind.
`cfbf46a` weighs a run 1/32. At the full load that also took back the CPU's coming late for its picks (the late layers
were among the first 16, where a run whose commands were not made ahead makes its own between its CPU parts):
`aa953f1` came late in 231 layers of the passes of one
position (0.26 ms a pass, against 0.01 to 0.04 for `8b63c8f` in its job), `cfbf46a` in 51 (0.06, against 0.05 and
0.06). How often the warm-up went on and off at the full load was not counted.

**The thread that makes the commands waiting out the pool's calls** (built, measured, taken out). It made a layer
of the next runs' commands only between two calls of the CPU's pool, spinning meanwhile, so as not to slow the CPU's
experts. Without the warm-up it looked like a small gain at the full load (91.79 and 91.34 tok/s against 91.00, a call
of 1, 2, 3 experts 43.4, 68.4, 96.9 us against 44.8, 72.2, 107.3); with the warm-up it lost 8%: 87.08 tok/s against
94.40 and 94.70 without the wait (`9219a5f`, one job), the CPU's experts 34.5 us against 30.3 and the CPU late for
its picks in 276 layers of the passes of one position against 177. With the wait, the warm-up had given 2.8 to 5.3%
in four jobs (89.12 against 86.64 and 86.69; 90.58 against 85.61 and 86.47; 91.87 and 92.26 against 87.91; 88.84 and
88.17 against the same build without the warm-up, 84.53).

**Two more trials with the warm-up, not kept** (one job, the full load, the build with the wait): the moves' leavers
put into RAM in pieces of 37 KB for 147 (`COPY_BLOCKS`), so that the CPU looks for its picks more often while it
copies them, 90.97 tok/s against 92.27 (the way there 4.0 to 4.2 us for 4.8 to 5.1, the late layers 222 for 240);
and only the next step's commands made ahead, none of the checking runs' (`KEYHOLE_MADE_RUNS=1`), 89.24.

**The checking run in halves at the full load** (measured, not kept as the words' setting). With `KEYHOLE_HALVES`
unset (the nearest to half of a run's positions that the card binds: 2 of 3 and 2 of 4) the reply was written at
93.10 tok/s against 91.46 in one piece in one job; passes of three took 20.2 ms for 21.2, of four 21.5 for 23.9, of
one 12.5 for 12.7 (the commands' thread made fewer runs' commands). A checking run of two cannot be split (a first
half of one position binds B's rows one position on, `docs/negative-results.md`). `KEYHOLE_HALVES=share` puts a
checking run in halves only while the CPU's share is 20% or more, as the warm-up; the warm-up wins over the halves
where both apply (a run in halves has none), and the words keep `KEYHOLE_HALVES=0`.

**Exact.** The gates on `cfbf46a` (and on `aa953f1` and `9219a5f` before it), each its recorded hash with every pick
the lab's: the 4-bit-experts file `7b1ae35bde8da98a` (also `--batch 46`), with experts moving `8186ed5c33755dce`
twice; UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M with experts moving `1473da52e9df4fdb`
twice; the 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4` and `--batch 46`, its head's cache
`eed15236e4922751`, the prompt with the engine's reply `46df262d3e0cafc5`. `cargo test` on `cfbf46a`: 173 passed. `node app/tests/app.mjs` (the
words' settings, `KEYHOLE_WARM=share` for unsloth's files among them), on `9219a5f`: ok. The gates run without the head, where a run's warm-up is the one it had before (`verify` makes it in
every run); the followed runs above are what put the warm-up by share and the commands' thread through a written
reply.

**unsloth's files at what a full context leaves them** (merged main `09d919f`, the same build without and with
`KEYHOLE_WARM=share` in turn in one rig job a file, following the kept drawn reply; `--ctx 262144`, 16-bit keys):
UD-IQ4_XS with 2,224 experts in VRAM (`--vram-gb 3.79`) wrote 90.18 tok/s without, 94.77 with, a pass of one
position 12.7 and 12.0 ms; UD-Q4_K_XL with 1,642 (`--vram-gb 3.78`, 21 GB of RAM) 79.02 without, 86.15 with, 14.0 and
12.4 ms, its prompt read at 702.52 and 704.55 tok/s. One run each.

**Not checked:** a served session at a long context; where between 1,899 and 5,356 experts in VRAM the warm-up
begins to pay (the 20% was not tuned; at 5,356 the share is some 6%); Flash-Next, which has none of this unless
`KEYHOLE_WARM=share` is set.

**Not checked:** unsloth's files at a full context with the warm-up (the words set it for them too); a served
session at a long context; where between 1,899 and 5,356 experts in VRAM the warm-up begins to pay (the 20% was not
tuned; at 5,356 the share is some 6%); Flash-Next, which has none of this unless `KEYHOLE_WARM=share` is set.

### Weights read into the card's cache beside the kernels that wait: 5% off the layers up to their picks (2026-12-08)

A written pass of one position spent 5.74 to 5.75 ms in its layers up to their picks at the word's load, on the GPU's
clock, for some 3.6 ms of bytes. Most of the rest is a few microseconds a kernel, small kernels after the ones they
depend on; and a small product read cold from VRAM waits on its first loads: the router's 40 runs took 0.272 ms of a
step and 0.141 alone with their weights in the card's 64 MB cache (`results/archive/writing-history.md`, "The twenty-first
pass", which has every trial). What went in, neither of which changes a kernel's arithmetic:

- **Fetches** (`k::fetch`; `KEYHOLE_FETCH=0` turns them off): a kernel of 16 workgroups that reads weights and writes
  nothing a kernel reads, dispatched with no barrier before it beside a kernel that waits more than it reads, so that
  a product a few kernels on finds its weights in the cache. The router's beside the write-back after the token
  mixer; in the attention layers the indexer's q and k projections beside the mixer's down product, the attention's
  output product's first 2 MiB beside the indexer's choice and its next 4 MiB beside the attention by class; in the
  linear layers their output product's first 4 MiB beside the delta rule. Steps and short runs only.
- **A layer's mixer and the rest up to its picks in one compute pass** where nothing is copied between them
  (`KEYHOLE_ONE_PASS=0`: two passes, as before).

**Like for like.** Main `13057a4` and this build from one folder, in turn in one rig job, following the kept drawn
reply of the session-like prompt (the command of "A round on reading and writing", `KEYHOLE_HALVES=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_WARM=share`); every run the same most likely token at 599 of 599
positions as the kept run and KL 0.00e0:

| load | build | written, tok/s | read, tok/s | ms a pass of 1, 2, 3, 4 positions | of it the layers up to their picks |
|---|---|---|---|---|---|
| the word's (5,457 experts in VRAM) | `13057a4` | 117.29, 117.69 | 989.17, 1,026.15 | 10.8, 14.0, 17.4 to 17.6, 18.3 to 18.5 | 5.74 to 5.75, 6.35 to 6.36, 7.28 to 7.29, 8.17 to 8.23 |
| | this build | **122.18, 119.89** | 992.17, 1,027.62 | 10.3 to 10.5, 13.3 to 13.7, 16.9 to 17.6, 18.1 to 18.5 | **5.44 to 5.45, 6.09, 7.06 to 7.07, 7.85** |
| a full context's (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`: 1,899) | `13057a4` | 107.03, 103.43, 100.17 | 873.62 to 884.27 | 11.6 to 12.1, 16.0 to 17.5, 20.2 to 21.1 | 4.45 to 4.51, 4.73 to 4.75, 5.56 to 5.60 |
| | this build | 102.50, 105.58, 103.86 | 873.95 to 882.70 | 11.5 to 12.0, 16.4 to 16.9, 20.3 to 21.4 | **4.28 to 4.30, 4.63 to 4.64**, 5.54 to 5.55 |

- **At the word's load** the layers up to their picks take 0.30 ms less a pass of one position (5.2%), 0.26 of two, 0.22
  of three, 0.32 to 0.38 of four, and the reply is written 1.9 to 4.2% faster in that job (pairs in turn). An earlier
  job with the first build of this change (the router's and the indexer's fetches and the one pass) wrote 122.23 and
  122.12 tok/s for main's 121.24 and 119.83, its layers up to their picks 5.60 for 5.74 to 5.75. Part of the GPU's
  time saved goes to waiting for the CPU's sums, whose experts from RAM took 1.07 to 1.17 ms a pass of one position.
- **At a full context's load** the CPU's experts set the pass (the GPU waits 2.9 to 3.5 ms a pass of one position for
  them) and the cache warm-up already reads the next layer's weights in that wait: the layers up to their picks take
  0.15 to 0.23 ms less a pass of one position, and the written speed went with the run's place in the job (two jobs,
  this build first in one and main first in the other; the run in the middle wrote the fastest in each).
- **The read** is as it was: a prompt's pieces take neither change.

**The gates** on this build's engine (`6ed81ba`): every group of `CONTRIBUTING.md` and `results/files.md`, 35 runs,
print their recorded hashes with every pick the lab's (the list in `results/archive/writing-history.md`, "The twenty-first
pass"). `cargo test`: 175 passed, 0 failed.

**Not checked:** a served session on this build; the other files' speeds (their gates ran); never waiting.

### A short run's experts with its positions together, and UD-IQ4_XS's short rows by eight threads: 4% more written (2026-12-08)

With the head of 2026-12-07 most of a written reply's passes check four positions (557 of 898 on the code prompt), and two
of their kernels did more than their bytes (`results/archive/writing-history.md`, "The twenty-second pass"):

- **A short run's VRAM experts' gate and up** read an expert's rows again for every position of the run that picked it; their
  workgroups now go with the run's positions together in the grid (`KEYHOLE_TOGETHER=0`: as before), so that those reads
  come at once and the card serves them once: a pass of four positions' shared and VRAM experts 4.51 to 4.14 ms on
  UD-IQ4_XS, 3.80 to 3.60 on the 4-bit-experts file. Every file takes it.
- **UD-IQ4_XS's hc_attn_up and hc_ffn_up**, Q6_K rows of 256 weights, ran a step at 218 GB/s with 24 of a row's 32 threads
  idle; a step and a short run now take them by eight threads a row (`KEYHOLE_NARROW=0`: as before): a pass's layers up to
  their picks 0.12 ms shorter at one position, 0.35 at two, 0.30 at three, 0.25 at four. UD-Q4_K_M and UD-Q5_K_M hold those
  matrices in Q8_0 (`results/files.md`, "The files"); the XL files' were not looked at.

Neither changes a kernel's arithmetic: the gates that ran print their hashes, in runs of two to eight positions as a token
at a time. UD-IQ4_XS as the app starts it, the code prompt, 3,000 tokens of the most likely token with the head, both off
and on in turn, two jobs, each pair writing the same tokens:

| | written, tok/s | a pass of four: ms, of it up to the picks; the shared and VRAM experts |
|---|---|---|
| both off | 210.69, 209.50, 211.42, 210.35 | 16.4 to 16.6; 7.84 to 7.88; 4.51 to 4.53 |
| this build | **218.09, 219.34, 220.06, 218.34** | **15.8 to 15.9; 7.61 to 7.62; 4.14** |

3.9 to 4.1% more written. Not checked: the drawn text, a served session, never waiting, a full context's load; the other
files' speeds (their gates ran).

### Deep passes as cheap a position as short ones, and the recurrent state in two copies (2026-12-08)

With up to 8 drafts a pass (above), passes of five to eight positions are common, and two of their kernels were the
dearer ones of runs of 2 to 4; and every pass wrote a copy of the recurrent state for each of its positions
(`results/archive/writing-history.md`, "The twenty-second pass"):

- **Runs of 5 to 8 positions take the delta rule's relay** (as runs of up to 4 did; `KEYHOLE_RELAY_SHORT=0`: as before),
  and **K-quant runs of 5 and 6 shapes of their own** on matrices of 8,192 rows or more (4 x 5 and 2 x 6 where 4 x 8
  computed eight positions; `KEYHOLE_FIVE_SIX=0`: as before): the layers up to their picks 0.40 to 0.49 ms shorter a
  pass of five to eight positions.
- **A pass writes its last position's state alone, and a refused draft's kept positions are walked again** from the
  copy the pass started from (`KEYHOLE_REPLAY=0`: a copy a position, as before). So the delta rule's state is held in two
  copies where it was held in eight with `--draft 8`, and the six others' VRAM, 378 MB, goes to the experts.

Each gives every word as before (`kbench rewrites delta`, `kbench kqshort`). UD-IQ4_XS, `--draft 8` with
`KEYHOLE_DEEP=0.9`, 600 tokens, off and on in turn in one job, the same tokens both ways:

| | experts in VRAM | written, tok/s |
|---|---|---|
| the code prompt, runs of 5 to 8 off, twice | | 199.36, 201.65 |
| the same, on, twice | | **202.45, 202.31** |
| the code prompt, the replay off | 6,297 | 203.46 |
| the same, on | **6,512** | **206.64** |
| a full context's load (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`), the chat prompt, the replay off | 1,972 | 127.29 |
| the same, on | 1,972 | **133.48** |

A drawn text (`--temperature 1 --top-p 0.95 --top-k 20 --seed 1`) is the same with the replay off and on, and with 6,294
experts in VRAM or 6,512. **Not checked:** the app's own full context (how its `--vram-gb` is reckoned was not looked
at); a served session; the other files; Flash-Next (a checking run in halves, `KEYHOLE_HALVES` other than 0, keeps a copy
a position).

### The logits a pick needs sent into RAM alone (2026-12-08, night)

A run's output sent all its logits into RAM, 1 MB a position, and the CPU copied them out; the chain's first step waited
on the GPU behind that copy (0.165 ms a run of four, 0.33 of eight), and where the text is drawn, behind the drawn
guess's scans of every logit. With `KEYHOLE_FEW=1` (off unless set; only with a checking run in one piece,
`KEYHOLE_HALVES=0`, as the app starts the files in 4 or 5 bits), where the caller writes the most likely token or draws
with top-k (64 at most), the GPU finds after the output's product each position's threshold T, which at least k of its
logits reach (k = 1, or top-k: the largest by an atomic maximum, then bins of half a logit below it), and writes into RAM
only the rows at T less 0.01 + 1e-4 temperatures or above, as pairs of row and logit; the other logits read minus
infinity. The draw weighs nothing more than 1e-4 temperatures below the k-th logit (sampling.rs), so the pick is the
same. A caller that may read every logit (`step`, a batch, a pass whose tokens are forced, top-k 0, the run command
with `--follow` or `--save`), or a position with more than 4,096 such rows, has its rows written whole, as before. `KEYHOLE_FEW=check` copies the whole rows too and
holds each position's most likely token and its draws from the few against them.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_DEEP=0.9 [KEYHOLE_FEW=1|check]   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8 --tokens 1000 --temperature 1 --top-p 0.95 --top-k 20 --seed 1
the same with --tokens 3000 and no sampling flags (the most likely token)
```

| one rig job each, on and off in turn | tok/s on | off | the same tokens | a pass of four | rows sent a position |
|---|---|---|---|---|---|
| drawn, 1,000 tokens | 194.39 | 189.57 | 396 passes, 737 drafts made, 604 kept | 15.2 ms against 15.7 | 30.1, 96 at most |
| the most likely token, 3,000 tokens | 233.93 | 231.58 | 742 passes, 2,676 drafts made, 2,258 kept | 15.7 against 15.8 | 1.0, 2 at most |

- Drawn, a pass of four's next draft step had its guess 1.047 ms after the CPU's last sum against 1.266; the output's
  kernels took 0.03 ms more for the threshold and the pairs.
- `KEYHOLE_FEW=check` in the same jobs: the picks differed at none of 1,109 positions drawn and none of 3,433 of the
  most likely token (each on a run whose hot set gave the other text of a near tie).

**Not checked:** Flash-Next; a served session (the server's passes whose tokens are forced, and its requests at
temperature 0, which go through `write`, are sent whole); top-k other than 20; a full context's load.

**What went in.** The app and the launchers set `KEYHOLE_FEW=1` for the files in 4 or 5 bits, beside `--draft 8`; the
engine's own default stays off.

### A pass's n-gram rows read ahead draft by draft (2026-12-08, night)

A pass's drafts come one by one, and while the CPU waited for each draft step it read ahead the checking run's n-gram
rows (`rows_ahead`; 16 reads a token at this model's shapes) for the drafts so far. Each such read dropped the reads
begun for the drafts before it and started them all again, and the last draft had none: the checking run dropped them
once more and started its own at its start, between the chain's last step and its first submission. Now a read ahead
whose tokens begin a later list, after the same context, is kept and the rest follow it as a batch of their own
(`RowReads::extend`: the readers take every batch in flight in order, and `finish` gives them end to end), the drafts'
final list is read ahead once they are all known, and a checking run that finds its first tokens begun adds the rest.
`KEYHOLE_ROWS_EXTEND=0`: as before; `=check`: where a run takes reads begun ahead, the rows they read, in order, are held
against those it would ask for itself, and a difference stops the engine.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_DEEP=0.9 KEYHOLE_FEW=1 [KEYHOLE_ROWS_EXTEND=0|check]   $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

- **On and off in turn in one rig job** (the same tokens: 742 passes, 2,676 drafts made, 2,258 kept): 236.32 tok/s
  against 234.36. The rows before a run's first submission took 0.05 ms a pass of four against 0.11, and 0.10 a pass of
  eight against 0.33; a pass of four 15.5 ms against 15.6, of eight 23.8 against 24.0. The wait for the rows where the
  first layer ends stayed as it was (0.21 and 0.15 ms). A first pair wrote two texts that part at a near tie, its
  hot sets 6,251 and 6,262 experts.
- `KEYHOLE_ROWS_EXTEND=check`, a run of its own: the whole reply with no difference; its text and passes those of the
  first pair's run without the change (746 passes).

**Not checked:** a prompt's batches, which start their own reads as before; Flash-Next, whose n-gram rows share the
embedding's readers and are not read ahead; a served session.

### A call of the CPU's experts: its wake-ups shared, a task a thread, nothing allocated (2026-12-13)

On UD-Q5_K_M as the app starts it, the code reply's fit of the CPU's experts (`KEYHOLE_TIMES`) gave 43 to 72 us a
call beside 41 to 47 us an expert (four runs in two sittings, below), and the GPU was idle 0.96 to 1.33 ms of a
token's 3.7 to 4.1 until the CPU's sums. An
expert of this file is 2.30 MB (gate and up in Q5_K, down in Q6_K or Q5_K), read at about RAM's rate; what a call
costs beside its experts is what was taken apart here.

**Where a call's time went.** `kbench calls`, a new command: the engine's own `cpu::experts_many` on 1,727 of the
file's experts in 4 GB of locked RAM, calls of N experts of one layer (1 to 4) with M inputs each (1, 2, 4, 8), the
experts at random (with `hot`, the same ones every call, whose bytes are then in the processor's cache), the caller
spinning 120 us between two calls as it does while the GPU computes a layer; us at the median of 150 calls a shape.
With timers in the pool and in the call, in a build that was not kept:

```
kbench calls $MU5 4 120
kbench calls $MU5 4 120 hot
```

- The call's lists before the pool's call (7 + 2N vectors, and two more in every task): 1.4 to 2.9 us.
- The three workers that look for a call between calls (cpu.rs `LOOKERS`) took their first task 0.1 to 0.2 us in.
- The caller then woke the eight sleeping workers one at a time, 17.2 to 22.4 us of every call before it took a task
  of its own, some 2.2 us an unpark; the last of them took its first task 20.8 to 27.1 us into the call.
- From the last task's end to the caller's return, 0.1 us.
- A call of one expert of one input took 68.9 us from RAM and 64.0 from the cache for its 2.30 MB, 34 GB/s: it is
  not bound by RAM. Its gate and up went in 16 tasks of 32 rows on 12 threads, two rounds, the second on 4 threads
  while the others held a task of down that waited for the last of them. Four experts took 173.2 us, 54 GB/s.

**What was built** (`engine/src/cpu.rs`, `engine/src/kquants.rs`). Every product is the one it was, on the same
rows, in the same order, so the bits do not move; where each task runs and how many rows it takes changed.

1. **Nothing allocated in a call.** Each expert's place in RAM, its pairs and its readiness count are kept in the
   call's buffers (`cpu::Many`, `kquants::Many`) from call to call, and a task's rows of its pairs are on the stack
   for up to 8 pairs (`cpu::on_rows`; a prompt's pieces, with more, take a Vec as before). The engine's K-quant call no
   longer makes a list of its experts with their rows copied (`kquants::experts_by`).
2. **The wake-ups shared.** The caller and the lookers that find the call each wake sleepers from their own place in
   the list, a sleeper claimed by a swap of its flag (`cpu::wake`). The caller still looks at every flag after it set
   the call, as before, so no worker is left asleep; the lookers only take wake-ups off it. With timers: the caller's
   wake-ups 4.1 to 7.4 us, the last worker in 9.4 to 15.8 us into the call, the lookers' first task 4.3 to 6.0 us in.
3. **A task a thread.** Each matrix of an expert goes in as many tasks as a call has threads (`cpu::task_rows`, 12 on
   this PC: gate and up 44 rows a task, down 172), where gate and up went in 16 tasks of 32 rows and down in 20 of
   104 rows (16 of 128 where down is Q5_K). A call of one expert is then one round of gate and up and one of down.

**`kbench calls` by part** (a build with a switch for each part, not kept, in one job in this order; the allocations
gone in all five; "as before" is gate and up in tasks of 32 rows and down in as many bytes, 104 rows of Q6_K, and a
task of down of 44 rows' bytes is 144 rows; from RAM, us at the median of 150 calls; two runs of one shape differed
by up to some 4 us):

| N x M | as before | wake-ups shared | tasks of 44 rows, down 144 | both | both, down in tasks of 172 (as built) |
|---|---|---|---|---|---|
| 1 x 1 | 64.1 | 68.5 | 70.3 | 61.9 | 59.3 |
| 1 x 2 | 71.6 | 75.5 | 73.3 | 69.6 | 60.7 |
| 1 x 4 | 102.2 | 100.2 | 109.4 | 95.8 | 84.2 |
| 1 x 8 | 192.4 | 192.4 | 188.6 | 172.7 | 157.2 |
| 2 x 1 | 98.3 | 91.7 | 95.6 | 94.1 | 96.4 |
| 2 x 2 | 95.4 | 101.9 | 99.1 | 95.0 | 97.2 |
| 3 x 1 | 127.2 | 125.0 | 126.4 | 122.5 | 122.4 |
| 3 x 4 | 183.7 | 174.4 | 185.1 | 183.6 | 167.7 |
| 4 x 1 | 166.3 | 161.4 | 165.9 | 161.8 | 163.3 |
| 4 x 4 | 238.5 | 229.0 | 241.4 | 219.3 | 221.9 |
| 4 x 8 | 488.4 | 505.4 | 489.8 | 488.0 | 485.3 |

Outside the engine neither part alone gains, and together they gain on calls of one expert only: there the call's
time is its critical path, the lookers' two rounds of gate and up, which shared wake-ups do not shorten and which a
task a thread shortens only once the other threads are there in time for it. From two experts on, a call is near
RAM's rate (four of one input 54 to 58 GB/s) in every form.

**The engine.** The code reply of record ([benchmarks.md](benchmarks.md#qwen4-35b-a3b), `ENV` as given there), 3,000
tokens with `KEYHOLE_TIMES=1`, the build of `6c309e3` and this one in turn, before, after, after, before, in one rig
job; in the first sitting the build with switches (above) set as built, in the second the build as committed:

```
env $ENV KEYHOLE_TIMES=1 $E run $MU5 $C/qwen4-35b/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

| | before | this change |
|---|---|---|
| written, first sitting, tok/s | 203.89, 204.96 | 211.68, 210.07 |
| written, second sitting, tok/s | 188.45, 193.00 | 199.76, 201.85 |
| the CPU's experts' fit, us a call and us an expert (second sitting) | 72 and 46.8, 68 and 46.7 | 66 and 42.0, 51 and 42.9 |
| the same, first sitting | 46 and 41.4, 43 and 42.8 | 30 and 41.1, 35 and 41.1 |
| the GPU idle until the CPU's sums, ms a token of (second sitting) | 1.33 of 4.07, 1.23 of 3.96 | 1.07 of 3.80, 1.02 of 3.75 |
| the same, first sitting | 0.99 of 3.72, 0.96 of 3.69 | 0.83 of 3.56, 0.86 of 3.59 |

All eight runs wrote the same 3,000 tokens in 540 passes, with 4,532 experts in VRAM at the load. The GPU's own parts
did not move (the layers up to their picks 1.39 to 1.40 ms a token, the shared and VRAM experts 1.12): the gain, 3.2%
and 5.3% on each sitting's means, is the GPU's wait for the CPU, 0.13 and 0.24 ms a token shorter. The two sittings
differ by some 8% in both builds (an expert 41 to 43 us in the first, 42 to 47 in the second), which is why only runs
of one job are compared.

By the RAM experts a layer's CPU computes (`KEYHOLE_TIMES`'s hand-off table, weighted over all the runs' layers), the
CPU's experts in us a layer, the second sitting, before and after:

| RAM experts in the layer | 1 | 2 | 3 | 4 | 5 | 6 or more |
|---|---|---|---|---|---|---|
| layers of the reply | 2,769 | 2,588 | 2,416 | 2,030 | 1,816 | 7,648 |
| before | 122.1, 108.1 | 162.9, 157.6 | 235.1, 203.7 | 260.7, 256.6 | 303.2, 306.5 | 515.6, 516.8 |
| this change | 96.9, 89.8 | 148.8, 135.7 | 196.2, 177.4 | 245.5, 231.1 | 281.1, 262.7 | 461.7, 456.5 |

In the engine every size of call gains, where outside it only calls of one expert did. Why was not taken apart (in
the engine the sleepers sleep through the GPU's part of a layer, and the caller, the main thread, has its own work
between calls). The parts in the engine, with the switches' build, one run each in this order in one job, the same
reply and tokens:

| the build with switches | written, tok/s | us a call and us an expert | the GPU idle, ms a token | a layer of 1, 2, 3 RAM experts, us |
|---|---|---|---|---|
| no allocations alone | 199.85 | 67 and 41.9 | 1.07 | 104.5, 149.4, 183.5 |
| and the wake-ups shared | 205.66 | 40 and 42.7 | 0.94 | 87.5, 123.6, 167.0 |
| and a task a thread (not shared) | 204.07 | 51 and 42.2 | 0.99 | 87.6, 137.9, 180.5 |
| all three | 206.25 | 38 and 43.0 | 0.93 | 75.4, 121.1, 171.4 |

So in the engine the shared wake-ups give most of it and a task a thread a part, unlike outside it; one run each,
so the order of the middle two is within the spread.

**UD-IQ4_XS**, the same reply, before, after, after, before in one job: 237.70 and 235.26 tok/s before, 239.16 and
236.14 after, the same 3,000 tokens in 711 passes, 6,294 experts in VRAM at the load. Here VRAM serves nearly all the
picks: the CPU's experts take 0.46 to 0.55 ms a token and the GPU waits 0.24 to 0.30 ms of 3.03 to 3.08 for them, and
the gain, 0.5% on the means, is inside one run's spread. A layer whose CPU computed 2 or 3 experts took 93.8 and 107.7,
120.1 and 132.4 us after, for 100.4 and 107.1, 139.9 and 151.1 before; one of one expert 62.9 and 82.4 for 67.9 and
74.6 (7,962 such layers in the reply).

```
env $ENV KEYHOLE_TIMES=1 $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

**At a full context's load** (UD-Q5_K_M, `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1` beside `ENV`, `--ctx 262144`, 1,500 tokens,
before, after, after, before in one job; 4,069 experts in VRAM): 164.00 and 157.88 tok/s before, 165.74 and 166.89
after, 3.3% on the means, the same 1,500 tokens in 384 passes; the GPU idle until the CPU's sums 1.64 and 1.84 ms a
token before, 1.58 and 1.54 after. A layer whose CPU computed 1, 2 or 3 experts took 80.1 and 80.3, 120.5 and 123.7,
163.3 and 164.3 us after, for 90.4 and 104.1, 126.8 and 150.4, 175.7 and 202.2 before.

```
env $ENV KEYHOLE_TIMES=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 $E run $MU5 $C/qwen4-35b/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 1500 --ctx 262144 --ram-gb 16 --head $HEAD4Q --draft 8
```

**The bits.** `cargo test --release --offline` every line 0 failed (`kquants`'s test of an expert's three products
now makes three calls with the same buffers, the plan of one kept for the next, and an expert of 11 inputs, whose
rows go in a Vec). The gates, the build as committed with the day's other changes merged:

```
$E verify $MU5 $C4/warm-wiki-300.bin $CQ/q5km/model-check-prose.bin --vram-gb 9 --still [--batch 46]
$E verify $MUX $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still [--batch 46]
$E verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9 --still [--batch 46]
engine/target/release/kbench.exe rewrites
```

UD-Q5_K_M with 3,909 experts in VRAM: all 1,840 picks the same, KL −2.2e-10, `bca5f6ec7b18dfa3` a token at a time and
as a batch of 46; UD-IQ4_XS with 5,281: all 1,840, KL −1.0e-9, `ccedd55e2892fec9` both; the 4-bit-experts file
(IQ4_NL, `cpu.rs`'s own call) with 5,086: all 1,840, KL 1.3e-9, `7b1ae35bde8da98a` both; `rewrites` "the same bits".

**Not checked:** a CPU of more or fewer threads (on the Ryzen 9 5900X of [writing.md](#host-time-behind-a-written-token-on-an-rx-9070-xt-and-a-ryzen-9-5900x) a call
has 20 threads, so an expert's gate and up would go in 19 tasks of 28 rows); `KEYHOLE_POOL_PIN=1`, where every
worker looks and none sleeps; `KEYHOLE_SIMD=avx2` (the same rows on the same kernels, so the same bits are expected,
not run); drawn text, a served session; Flash-Next; a prompt's read, which goes through the
same call with more inputs an expert (the code prompt was read at 822 to 872 tok/s with this change for 745 to 873
without, right after the load, where a read waits for the drive). The call of one expert of many inputs is slow for
another reason, its products: 8 inputs took 157 to 207 us of an expert's 2.30 MB, where its bytes take some 40.

### A written pass, on the CPU, on the GPU and in the app's window (2026-12-22)

UD-IQ4_XS as the app starts it at a context of 262,144 with 14 GB of RAM for experts. A pass of the model there spent
an eighth of its time neither drafting nor in its layers nor in its output. This section says what that was, and what
changed: a pass's commands are recorded once and played again (off since: in long chats it had the GPU reset, below; recorded
anew for every pass [since 2026-12-24](#a-passs-commands-past-wgpu-the-next-layer-read-ahead-by-the-layers-that-wait-and-passes-of-up-to-16-2026-12-24)), a
drawn token is chosen from the few logits the GPU sends, the server writes once a pass, the kernels up to the picks are
faster, layers that share a buffer of VRAM trade experts with each other, and the app's page draws less on the card that
computes. Every kernel's bits are as they
were; which experts VRAM holds is not, and with it a near tie's token may be.

```
export KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
  KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
$E run $MUX $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 2000 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8       # the most likely tokens
#   drawn: --temperature 1 --top-p 0.95 --top-k 20 --seed 1; deep: --vram-gb 8.6; the README's row: --tokens 3000 --ctx 32768 --ram-gb 16
# served: $E serve at the same settings (KEYHOLE_SAMPLING=model), six general questions with four seeds, thinking on, 800 tokens a reply
```

**In short.** "Before" is the engine of 2026-12-22 without these changes; it writes as 0.1.23's does. "After" is with all
of them, the recorded commands too, which are off since. The runs of a row are one rig job, in the order before, after,
after, before:

| | before, tok/s | after, tok/s | | tokens a pass, before and after | ms a pass at the same passes, before and after | |
|---|---|---|---|---|---|---|
| twenty-four drawn replies served, each side | 184.19 | 199.19 | +8.1% | 2.20, 2.21 | 11.94, 10.97 | **+8.9%** |
| 1,500 most likely tokens with `--vram-gb 8.6`, as many experts as a context of 150,000 leaves VRAM | 226.95, 233.00 | 247.86, 247.01 | +7.6% | 4.12, 4.12 | 17.91, 16.63 | **+7.7%** |
| 3,000 at a context of 32,768 with `--ram-gb 16` | 297.46, 291.97 | 310.65, 309.08 | +5.1% | 4.65, 4.67 | 15.78, 15.03 | **+5.0%** |
| 2,000 at the app's settings | 262.88, 251.08 | 338.04, 354.36 | another text | 4.25, 5.39 | 17.03, 15.26 | **+11.7%** |
| UD-Q5_K_M, 1,500 at the app's settings | 180.19, 177.43 | 227.49, 228.16 | another text | 4.10, 5.50 | 24.49, 21.98 | **+11.4%** |

Another number of experts in VRAM lets a near tie fall the other way ("The bits", below), in the fourth and fifth row
at a function's name, and the text after it is another. There tok/s says as much of how well a text drafts as of the
engine. So the last columns weigh each side's ms a pass, by the positions it checked, with the passes of both sides
together. Every run starts with a RAM that takes each expert from the drive at its first use, which adds to all of
them, most to UD-Q5_K_M's.

**Release 0.1.24's engine, which has the recorded commands off, against release 0.1.23's**, in one sitting
([archive/vs-llamacpp-history.md](archive/vs-llamacpp-history.md#keyhole-0124-the-releases-engine-beside-0123s-2026-12-22), "Keyhole 0.1.24"): twenty-four drawn replies served 197.39 tok/s for 189.84 (+4.0%; at
the same passes 11.07 ms a pass for 11.57, +4.6%), and the code reply of 3,000 tokens at a context of 32,768 290.96 and
289.01 for 283.81 and 283.12 (+2.3%).

In the app, by its *Measure this PC* (UD-IQ4_XS, a context of 32,768, the window open; one run each but for "before", 4.20
to 4.22 tokens a pass; release 0.1.22, whose engine is 0.1.23's, on 2026-12-21, the others on 2026-12-22):

| | release 0.1.22 | before | with the recorded commands | as it is now |
|---|---|---|---|---|
| the code reply of 3,000 tokens, tok/s | 267.7 | 257.3, 261.6 | 287.2 | 282.3 |
| the code prompt of 1,354 tokens, tok/s | 883 | 1,028, 1,001 | 959 | 1,001 |
| 1,200 tokens in pieces of 300, tok/s | 1,044 | 1,401, 1,426 | 1,480 | 1,491 |
| 16,384 tokens, tok/s | 1,873 | 1,950, 1,916 | 2,037 | 2,030 |
| experts in VRAM | 6,592 | 6,472, 6,429 | 6,546 | 6,429 |

#### Where a pass's time went

The log of a conversation in the app, `KEYHOLE_TIMES`' last account of 49,728 tokens written in 15,123 passes: 195.4
tok/s, 3.29 tokens and 16.83 ms a pass. ms a pass, by the positions it checked:

| positions | share of the time | tokens | all | drafting | up to the picks | experts | the GPU waiting for the CPU's sums | the output |
|---|---|---|---|---|---|---|---|---|
| 1 | 6.3% | 1.00 | 10.40 | 0.31 | 5.71 | 1.90 | 0.66 | 0.83 |
| 2 | 13.9% | 1.61 | 12.20 | 0.51 | 6.17 | 2.53 | 0.93 | 0.84 |
| 3 | 11.4% | 2.29 | 14.30 | 0.79 | 7.02 | 3.07 | 1.09 | 0.93 |
| 4 | 33.0% | 3.24 | 16.50 | 0.93 | 7.60 | 3.62 | 1.53 | 0.95 |
| 8 | 24.3% | 6.96 | 27.00 | 1.52 | 9.75 | 6.10 | 4.16 | 1.05 |
| all | | 3.29 | 16.83 | 0.88 | 7.49 | 3.65 | 1.78 | 0.94 |

2.09 ms a pass (12.4%) are in none of these columns. Two parts of it could go: choosing the tokens took 0.295 ms, and
`KEYHOLE_TIMES`' own account of the drafts, which the app always has the engine keep, 0.463 ms. The same engine's
kernels were also slower there than in `run` after a prompt of 100,000 tokens: 5.71, 7.60 and 9.75 ms up to the picks
at 1, 4 and 8 positions for 5.30, 6.99 and 8.83. The window's drawing, below, is part of that; the rest was not found.

After the changes, 3,000 most likely tokens at a context of 32,768 with `--ram-gb 16` written by both engines, two
runs each: ms a pass by the positions it checked, before and after:

| positions | share of the time | all | drafting | up to the picks | experts | the GPU waiting for the CPU's sums | the output | the CPU encoding |
|---|---|---|---|---|---|---|---|---|
| 1 | 2% | 10.05, 9.85 | 0.77, 0.82 | 4.77, 4.47 | 1.81, 1.85 | 1.04, 1.01 | 0.79, 0.78 | 1.01, 0.56 |
| 2 | 4% | 11.45, 11.30 | 0.56, 0.61 | 5.05, 4.61 | 2.33, 2.41 | 1.36, 1.56 | 0.82, 0.81 | 0.37, 0.17 |
| 4 | 29% | 14.05, 13.25 | 1.00, 1.08 | 6.22, 5.34 | 3.48, 3.62 | 1.33, 1.42 | 0.92, 0.93 | 2.69, 0.10 |
| 8 | 35% | 18.65, 17.85 | 1.68, 1.69 | 7.56, 6.71 | 6.29, 6.54 | 1.10, 1.15 | 0.98, 0.98 | 2.67, 0.13 |
| all | 100% | 15.77, 15.04 | 1.34, 1.42 | 6.67, 5.85 | 4.46, 4.64 | 1.32, 1.34 | 0.94, 0.95 | 2.40, 0.15 |

#### A pass's commands recorded once and played again

A run of the model is 825 kernels and copies here. wgpu's command buffers serve one submission, so the engine recorded
them anew for every pass: for runs of 1 to 3 positions ahead of time on a thread of its own, for longer ones while
they ran, in six submissions. But the commands are the same for every run of a length: what changes from run to run,
the kernels read from buffers.

Now the engine records each kind of run once, into a command buffer of its own (a secondary one, which stays valid
after a submission), and a pass submits one small command buffer of wgpu's that runs it (`engine/src/reel.rs`,
`engine/src/qwen4/reels.rs`). wgpu's submission still brings its pending writes first and knows when the work is done.
wgpu 24 gives no raw handle of a pipeline, a bind group or a buffer. The engine makes the Vulkan device itself, so
eight of the device's functions are wrapped: each calls the driver's and notes what it was given. No kernel is
compiled twice. A barrier comes only before a kernel or copy that uses what one since the last barrier wrote, or
writes what one read. The first run of each kind goes through wgpu, so that wgpu has seen every buffer used; the
second is the one recorded, in 2.5 to 3.8 ms, once.

It is off unless `KEYHOLE_RAW_RUNS=1`. With it every run of 1 to 8 positions goes so, with the cache's warm-up and the
old keys in RAM (`KEYHOLE_KVRAM`) too. Runs in halves, those longer than a part of that cache, and runs with
`KEYHOLE_JOBS`, `KEYHOLE_SCORES` or `KEYHOLE_TRACE` go through wgpu as before.

**Why it is off.** It was on for a day on AMD's cards under Windows, and in no release. In a chat in the app that had
passed 81,920 positions, where the cache of old keys comes into use, the driver then reset the GPU ("a GPU engine
stopped answering", Windows' LiveKernelEvent 141) in each of three sessions, 2,503, 1,197 and 2,824 tokens after that
point: some 990, 400 and 970 passes. The same chat with `KEYHOLE_RAW_RUNS=0` went on for 117,963 tokens in 34,387 passes,
up to 247,331 positions, without one. A long chat made from this repository's documents (121,992 tokens, then one long
reply, `serve` at the app's settings) died the same way after 4,702 passes, in an engine built to have the GPU set an
event before and after each command: it had done 1,010 of the pass's 1,121 commands, had begun the next, the product
of layer 36's router, and never reached the one after it. That product is a plain one, which short chats run as well,
and nothing else of the pass was under way. In short chats none was seen: some 3,070 passes of the first session before
it passed 81,920 positions, and 17,940 tokens in one reply after a prompt of 1,095.

The card's memory was not short: counted once a second through the third session it stayed at 15.39 GB for the engine
and 2.0 for the other programs. What stops the GPU was not found. Not tried: a barrier before every kernel
(`KEYHOLE_RAW_BARRIERS=every`), no warm-up beside the experts (`KEYHOLE_WARM_BESIDE=0`), and primary command buffers in
place of secondary ones.

The same text on both sides, with the same memory (`KEYHOLE_POOLS=110`), drawn, one rig job a row:

| | as before, tok/s | recorded once, tok/s | the means |
|---|---|---|---|
| 1,500 tokens, in the order 0 1 1 0 0 1 1 0 | 216.27, 212.20, 206.76, 205.34 | 217.55, 218.57, 215.11, 211.55 | +2.6% |
| 1,300 tokens, in the order 1 0 0 1 | 224.78, 209.52 | 225.63, 219.07 | +2.4% |

Equal runs spread by up to 7% within a job, and the PC slowed over the first job. Of a pass of four positions (500
most likely tokens, one run each) the layers up to their picks took 5.88 ms for 6.19 and the CPU's encoding 0.16 ms
for 3.10.

After a prompt of 100,000 tokens, with the cache of old keys in use, the same 600 drawn tokens were written at 168.14
tok/s for 162.38, a pass in 12.15 ms for 12.56 (one run each). Flash-Next's gate is right with its runs recorded
(`16771c64595339a2`, a token at a time and in batches of 8), and 200 of its tokens were written never waiting without
an error. `engine tune`'s verdict, which changes a load's kernels from run to run, drops the recordings at each change
(413 made in one verdict): the same tokens under both sets of shapes, and the same verdict as without the recordings.

**The memory.** The load makes 110 of wgpu's encoders ahead of time for what a session takes; with the recorded commands
30 are enough, and what the others took holds 97 more experts in VRAM (5,916 for 5,818 at this load). Those gained nothing measurable at this
short context (the same 1,300 tokens written by both, 20.14 ms a pass for 20.07). Over a served session (reads of
31,227 and 75,228 tokens, a reply of 1,500, a new conversation; `lab/vramgrow.py` at the app's settings) the engine's
VRAM grew by 44 MB after the load, for 37 before.

**The cache's warm-up in every pass.** With `KEYHOLE_WARM=share` one kernel reads the next layer's weights into the
card's cache while the GPU waits for the CPU, but only once the CPU computes a fifth of the picks. Below that two
layers in three do not wait, and the read, behind the layer's VRAM experts, became a wait of its own. A run that plays
recorded commands has the read beside those experts (`KEYHOLE_WARM_BESIDE=0`: none there, as before). The same
3,600 tokens written by all (5,047 experts in VRAM, 5.7% of the picks the CPU's), two jobs:

| | tok/s | ms a pass | up to the picks | experts | waiting for the CPU |
|---|---|---|---|---|---|
| no warm-up, as before | 171.42, 171.95 | 13.62 | 5.71 | 2.88 | 1.17 |
| the read behind the experts (`KEYHOLE_WARM_SHARE=0`) | 170.47, 170.35 | 13.72 | 5.35 | 2.87 | 1.62 |
| no warm-up, the second job | 171.74, 172.44 | 13.58 | 5.71 | 2.87 | 1.16 |
| the read beside them | 173.64, 172.97 | 13.46 | 5.42 | 2.96 | 1.26 |

+0.7%. The code prompt's drawn reply of 1,300 tokens said +2.1% on the means of three runs each, which overlap
(177.85, 181.34 and 182.32 tok/s for 178.28, 177.03 and 175.07).

#### The end of a pass on the CPU

- **The draw.** The GPU sends the few logits a pick needs (`KEYHOLE_FEW`), but a drawn token, and the account of the
  drafts, still went through the vocabulary's 248,320 places. Both take the few now (`sampling::Row`,
  `Sampler::pick_row`): the same token by the same number, which a unit test holds against the whole vocabulary.
- **The server.** Each token had a write of its own and three calls on its socket, one of them to see whether the
  client is still there. A pass's tokens now go in one write before the next pass, with one look at the client
  (`http::Outbox`).

1,500 drawn tokens by `run`, in the order before, after, after, before in one rig job: 208.35 and 211.73 tok/s for
207.23 and 204.34 (+2.1%, the same text and as many experts in VRAM). Served to a plain client at short contexts,
choosing the tokens took 0.022 ms a pass and the account 0.010 (4,512 passes of 11.79 ms). The account alone had cost
0.8% of a drawn reply: 220.58 and 220.38 tok/s with `KEYHOLE_TIMES=1`, 222.42 and 222.23 without.

#### The kernels up to the picks

`KEYHOLE_JOBS=1` with `KEYHOLE_TIMES=1` times every kernel of a written run. At the app's settings it had printed
zeros, since it left out every layer once the old keys were in RAM; it works there now, and prints beside each product
what its weights take at 540 GB/s. The largest parts of a pass of four positions, ms, before the changes below (1,200
tokens after the code prompt; and, with the first of them already, 600 after 100,000 tokens):

| | its weights' bytes | at 1,354 to 2,554 tokens | at 100,000 |
|---|---|---|---|
| the linear layers' input, Q5_K and Q8_0 | 0.96 | 1.41 | 1.27 |
| the mixers' down products | 0.34 | 0.75 | 0.78 |
| the mixers' up products, low-rank step and output | 0.26 | 0.67 | 0.67 |
| the token mixers' output, Q8_0 | 0.66 | 0.67 | 0.68 |
| the delta rule | | 0.53 | 0.52 |
| the attention's scores and classes | | 0.42 | 0.52 |
| the router's picks | | 0.31 | 0.33 |
| the indexer's scores and choice | | 0.21 | 0.64 |
| all of them | | 6.43 | 6.98 |

(Each kernel is in a compute pass of its own there, which adds a little to each.)

All five changes together, ms on the GPU's clock up to the picks, the two runs of each engine (800 drawn tokens after
the code prompt, the same text in all four, in the order before, after, after, before in one rig job), and one run
each after a prompt of 100,000 tokens (300 written):

| positions | before | after | at 100,000, before | after |
|---|---|---|---|---|
| 1 | 4.74, 4.74 | 4.73, 4.71 | 5.30 | 5.26 |
| 2 | 5.07, 5.06 | 4.89, 4.88 | 5.71 | 5.47 |
| 3 | 5.81, 5.81 | 5.40, 5.38 | 6.47 | 5.99 |
| 4 | 6.22, 6.23 | 5.77, 5.75 | 7.00 | 6.43 |
| 6 | 6.95, 6.94 | 6.30, 6.24 | | |
| 8 | 7.57, 7.54 | 6.87, 6.90 | 8.77 | 7.71 |

tok/s did not resolve it: 217.17 and 209.24 for 208.24 and 209.00. A prompt's piece of 1,354 tokens took 8.3 ms a
layer up to its picks for 8.9, and the 100,000 tokens were read at 2,149.78 tok/s for 2,055.25, one run each.

**The linear layers' input matrix, turned** (`KEYHOLE_TURN=0`: the file's order). In the form that reads each input
once for a subgroup (`kquant_many.rs`) 64 threads take a unit of weights each from 64 rows, which lie 1,408 bytes
apart in the file's order: every load touched 64 cache lines and used 16 bytes of each. Turned, the same units of 64
rows lie side by side, and a load reads eight whole lines. The same weights and sums in the same order, so the same
bits, and no second copy in VRAM: every kernel of that matrix finds its words by the turned formula. It is on for
`attn_qkv_gate` in Q5_K (UD-IQ4_XS) on RDNA3's cards. `kbench writes $MUX 7 only=q5k:12288x2048 all`, us a layer, read
cold:

| positions | before | turned | that form in the file's order |
|---|---|---|---|
| 1 | 34.5 | 35.8 | 78.4 |
| 2 | 37.4 | 37.8 | 57.8 |
| 4 | 44.5 | 38.5 | 44.3 |
| 6 | 50.6 | 41.3 | 74.4 |
| 8 | 50.7 | 45.2 | 77.6 |

**The indexer's scores by a thread a block** (`KEYHOLE_SHORT_SCORES=0`, `KEYHOLE_STEP_SCORES=0`: as before). Deep in a
context the indexer's scores were the largest part of the way to the picks. Their kernel read keys and queries out of
workgroup memory for every multiply-add, and the keys once for every four positions. The form of a prompt's long
pieces, where a thread holds its block's key, now serves a written pass, one position a workgroup. us a layer after
100,000 tokens, where the keys' bytes alone take 23.7:

| positions | 1 | 2 | 3 | 4 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| before | 31.5 | 37.3 | 43.0 | 49.2 | 71.4 | 80.1 | 93.9 |
| after | 29.9 | 29.7 | 32.0 | 31.0 | 31.1 | 30.6 | 31.4 |

No word differs at five depths from 4,096 to 261,120 positions (`KBENCH_LONG=p1 kbench indexerlong 1 7`, and with p2,
p4 and p8).

**The attention's sums with their loads asked for up front** (the shape `class=1a16e` of `KEYHOLE_STEP_SHAPES`, in
AMD's set). A class of the attention's scores loaded its scores, took their maximum over six barriers, loaded them
again a round at a time, and asked for its first value only then. All of these loads and the first 16 values are asked
for at the start now. With 16-bit keys (`KBENCH_KV16=1 kbench writes $MUX 7 only=class all`) 20.4, 20.9 and 22.3 us a
layer at 1, 4 and 8 positions for 22.2, 22.2 and 25.3.

**Two kernels at once.** An attention layer's input product runs beside its indexer's choice, since neither reads what
the other writes (`KEYHOLE_BESIDE=0`): priced at 0.12 to 0.15 ms a pass, it gave 0 to 0.1. And the first 2 MiB of a
token mixer's input matrix are read into the card's cache beside the mixer's up product before it
(`KEYHOLE_FETCH_IN=0`): 5.75 ms up to the picks for 5.84 at four positions, 6.87 for 6.94 at eight.

#### Which experts trade places

Where RAM holds every expert VRAM lacks, a written token's moves arrive two passes later. There the two layers whose
experts share a buffer of VRAM trade with each other now: the expert that comes takes the place of the least used of
both (`engine/src/qwen4/moves.rs`, `Rule`; `KEYHOLE_TRADES=own`: each layer by itself, as before). Before, a layer
kept for good the number of experts that the load's warm-up text gave it. A slot serves either layer, so no kernel and
no binding changes, and the counts, the margin and the number of moves are as they were. The choice costs the main
thread less: planning took 0.067 ms a pass for 0.116, one run each on one text.

A second rule stays behind a switch, `KEYHOLE_TRADES=back`. It counts the positions a pass takes back too, since the
CPU computes their experts all the same; a use fades to half in 64 tokens for 32; one that comes must lead by 4 uses
for 2; and up to 16 a position and 2 a layer may move for 8 and 1. It moves a third to a half fewer experts for about
as many picks served from VRAM.

Both came from replays, on recordings that `run --passes` makes of every pass's picks and moves: on UD-IQ4_XS three
spans that a coding client's sessions wrote, each after its own context, a text of six parts on other subjects, and a
drawn reply to a document of 5,000 tokens; and the three on UD-Q5_K_M of "Counting an expert once a pass", above.
Against each layer by itself: the RAM experts the CPU computes a token, the GPU's wait for them by a model of its
prices, and the moves a token:

| rule | after 57,788 tokens | after 8,836 | after 15,068 | six subjects | document |
|---|---|---|---|---|---|
| each layer by itself, moves | 2.12 | 2.95 | 2.51 | 3.30 | 1.89 |
| **the default** | -0.5%, -1.2%, 2.09 | -4.8%, -8.9%, 2.81 | -1.8%, -3.0%, 2.45 | 0.0%, -0.3%, 3.28 | -2.2%, -4.3%, 1.83 |
| the same, the positions taken back counted | -6.1%, -9.0%, 2.78 | -6.6%, -11.4%, 3.11 | -8.1%, -11.1%, 3.07 | -9.3%, -11.9%, 4.03 | -5.5%, -8.6%, 2.37 |
| `back` | +2.7%, +1.9%, 1.34 | +4.7%, +2.9%, 1.56 | +0.6%, -1.4%, 1.69 | +0.5%, -1.5%, 2.52 | -0.5%, -2.9%, 0.94 |

| UD-Q5_K_M | chat | chat, `--vram-gb 8` | code |
|---|---|---|---|
| each layer by itself, moves | 4.00 | 4.33 | 3.34 |
| **the default**: RAM experts, moves | -2.5%, 3.92 | -14.1%, 4.00 | -9.2%, 3.00 |
| `back` | -1.8%, -3.2%, 2.41 | -16.5%, -22.7%, 2.82 | -8.3%, -14.3%, 1.33 |

**In tok/s the default shows nothing.** The runs, tok/s, a job a row, the texts written by both but for the first
(`--follow`); one run repeated gave 173.8 to 177.8:

| text, experts in VRAM | each layer by itself | the default | RAM's share of the picks |
|---|---|---|---|
| the code prompt's 3,000 most likely tokens, 5,047 | 258.39, 260.96 | 260.11, 257.83 | 6.9%, 6.6% |
| six subjects, 5,047 | 138.56 | 139.38, 139.58 | 7.4%, 7.4% |
| the same, another job | 144.98 | 146.77 | 7.4%, 7.4% |
| the span after 15,068 tokens, 5,047 | 174.08 | 175.40 | 5.7%, 5.6% |
| the same, 4,554 | 163.21 | 163.02 | 7.2%, 7.0% |

| text, experts in VRAM | each layer by itself | `back` | moves |
|---|---|---|---|
| the span after 15,068 tokens, 4,554 | 166.03 | 168.70, 170.76 | 11,094, 7,496 |
| the same, 5,047 | 177.78 | 175.89 | 9,022, 6,109 |
| the span after 57,788 tokens, 5,511 | 186.44 | 183.67 | 7,644, 4,859 |
| the same, the other order | 188.24 | 187.87 | 7,644, 4,823 |

The default's rows differ from the rule before by no more than equal runs do. It was kept for three other reasons: in
the replays it left the CPU no more RAM experts and made no more moves on any of the eight recordings (the GPU's wait
0.3 to 8.9% less on the five of UD-IQ4_XS), planning costs less, and the rewriting mended the fault below. (A ninth
recording, 700 drawn tokens of the code prompt, replayed with moves that arrive at once, was left 1.6% more experts
for 5% fewer moves.) `back` gained with as many experts in VRAM as a full context leaves (`--vram-gb 7.76`) and lost
with as many as the load gives, so it is a switch. Its numbers were picked on the replays among some forty settings,
and three were run.

**Why not simply fewer RAM experts.** With the positions taken back counted and up to 16 moves a position, 11,925
moves for 9,022, the GPU's wait fell by 0.2 ms a pass, as the replay said, and the pass took as long as before. Over
11 runs of one text the rest of a pass grew by some 0.09 ms for each move in it, read off noisy runs: planned on the
main thread, packed by the pool, and copied both ways over the card's link while the head drafts. (No moves at all is
worse: the CPU then computes 28% of the picks, and a pass takes 15.5 ms for 13.4.)

**A fault mended on the way.** Where the moves are made at once (Flash-Next, the 8-bit file, a small RAM), an expert
that came at one position of a pass and left again at a later one would have gone back into RAM with the bytes of the
expert it had replaced. It takes a layer whose every expert in VRAM is used more than the one that just came, and was
not seen in a run. None that came in a call leaves in it now.

#### The processor's cache

A layer's likely RAM experts, named by the next layer's router one layer early, were read into the processor's cache
while the GPU computed up to the picks. By the middle nine tenths of the layers' times, with and without in turn
inside one process, the layers of a pass of four positions took 1.2 and 1.9% less and of eight 2.9 and 2.2% less where
the CPU computed 4.0 RAM experts a layer (`--vram-gb 7.0`, two runs), and 0.2% more and 1.1% less where it computed
2.6 (`--vram-gb 8.6`). Whole replies of 3,000 tokens were no faster, 231.96, 236.97 and 233.49 tok/s for 238.58,
233.08 and 233.01, so it is not in the engine ([docs/negative-results.md](../docs/negative-results.md), the rows of
2026-12-22).

#### The app's window

The page is drawn by the card that computes the model. It was told of every token, and drew its window anew with every
pass; its lamp, its spinners and the row of the speed in hand moved smoothly, at the screen's rate. The host now
gathers a text's pieces for 50 ms (`app/host/tell.mjs`), and what moves while the model works moves in steps.

- Frames a second that a headless Edge draws for one lamp of 8 pixels: 132.0 moving smoothly, 6.3 in five steps; for a
  spinner 132.0, and 19.0 in eight steps.
- The page's main thread while a scripted engine sends 200 pieces of text a second (8 s, 1,240 x 900, two runs each;
  the browser's own `Performance.getMetrics`): 33.1 and 34.0 ms of work a second for 85.7 and 87.7, 40.6 and 41.1
  layouts a second for 133.9 and 134.7. The text shown is the same.
- The engine (1,200 most likely tokens) beside two headless windows of 3440 x 1440, one run each: 221.10 and 225.30
  tok/s with the windows drawn in steps and 20 updates a second, 221.08 and 218.63 drawn smoothly with 125; 231.72
  with no window, where VRAM also held 130 more experts, since the windows took 0.22 GB of it.

#### The bits

- The gates of all nineteen files (`verify --vram-gb 9 --still`) a token at a time and in a batch of 46, UD-IQ4_XS's
  in batches of 2, 4 and 8 too, those of UD-Q5_K_M, the 8-bit file and GSQ-RCO Q3_K in batches of 4 and of the
  IQ4_NL-experts file in batches of 8: each the hash of record. Flash-Next's `16771c64595339a2` a token at a time and
  in batches of 8 and 46. The engine also compiles for Linux (`cargo check`); it was not run there. `verify` now says
  how many of its runs were played from a recording: 45 of 46 steps, 10 of 12 runs of 4, 4 of 6 runs of 8.
- With and without the recorded commands at equal memory, the same text: 500 most likely tokens; 1,000, 1,300 and
  1,500 drawn; and 700 with old keys coming from RAM (`KEYHOLE_KVRAM_SLOTS=5000`, a prompt of 21,664 tokens).
- The new kernels with the experts held in place (`--vram-gb 9 --still`) and `KEYHOLE_TRACE`: every layer of every run
  hashes as on the older engine, 5,429 lines for 100,000 tokens and 150 drawn after them. With the indexer's budget of
  8 (`verify ... --top-k 8`) `b898f3de4d09daaf` with the new scores and without, a token at a time and in batches of 4
  and 8.
- `cargo test --release`: 335 and 13 passed, none failed.
- 700 drawn tokens of the engine before these changes, kept with every token's logits and followed (`run --save`,
  `--follow`, `--vram-gb 8.6`, 5,047 experts in VRAM): that engine again gives the same most likely token at all 699
  and a KL of 0; the new one the same tokens and a KL of 1.5e-10 on average with `KEYHOLE_TRADES=own`, 3.8e-7 with
  `KEYHOLE_TRADES=back`. The older engine with 4,460 experts in VRAM (`--vram-gb 7.6`) gives 692 of the 699 and
  3.6e-4: what that rule of the moves changes is a thousandth of what another load does. The default rule was not run
  so; it wrote the code prompt's 3,000 most likely tokens as each layer by itself does, and of two drawn replies one
  parted from the old rule's at its 420th token and one at its 961st.
- **Another number of experts in VRAM is another text**, on the engine before these changes as after them. `verify` at
  `--vram-gb` 8, 9, 10 and 11 on the older engine prints four hashes (`4dc891ced5334316`, `ccedd55e2892fec9`,
  `0511e05b5ac85bd9`, `cdaa9ff162e1f81b`), each with all 1,840 picks the reference's and a KL of 1e-9: an expert's sum
  differs in its last bits between the CPU and the GPU, and a near tie falls the other way some hundreds of tokens
  later. The recorded commands free room for 97 more experts, and the moves' default rule holds others, so a seed
  writes another text than before, as it does from one load to the next. Over four seeds the texts of such a pair were
  once written at 183 to 214 tok/s for 201 to 227, because they drafted worse, not because a pass took longer (13.02
  ms for 12.90).

#### What lost, and what is left

Lower floors for a drawn reply's drafts, block verification, the card's compute-only queue, a higher class for the
engine's process, the recorded kernels put in another order, and other forms of the moves' rule, of the turned product
and of the fetches, each with its numbers, are in [docs/negative-results.md](../docs/negative-results.md) (rows of
2026-12-22). The VRAM experts with their rows turned like the linear layers' matrix are there too: priced, some 0.2 to
0.4% of the writing.

**Not checked:** AMD's other cards, which take the attention's early loads, the indexer's scores, the overlap and the
fetch unmeasured, and other makers', which take the overlap and the fetch; the recorded commands on another driver or
under Linux; Flash-Next and the 8-bit file, whose layers trade by themselves as before, for speed; the moves' default
rule against the one before with as many experts in VRAM as the load gives here (5,511), and the rules in a session of
drawn replies; the never-waiting mode; `engine tune` with the new shapes; a session in the app with all of it; why the
kernels were 4 to 10% slower in the app's log than in `run`.

### A long run's commands, the moves' gaps and a draft step without its checks (2026-12-22)

In a long chat the CPU computes more of the experts than in the benchmarks' replies: 8.0% of a session's picks for 3.3%,
because the context's keys take VRAM from the experts (4,952 of UD-IQ4_XS's stay there at a context of 262,144, where the
code reply at 32,768 has 6,386). There the CPU has more to do in each pass, and what it did beside the experts came late.
Three things that waited for it are mended, and a kernel is saved. Every kernel's bits are as they were.

1. **A long run's commands are made and sent by a thread of their own** (`qwen4/step.rs`, `writer`; `KEYHOLE_WRITER=0`: as
   before). The commands of a run of one to three positions are there before it begins. A run of four to eight made its own
   as it went: the main thread wrote them between its parts of the layers, and after the last one what goes behind the
   output, the next pass's first draft step and the chain after it. The GPU has the logits 1.0 ms after the CPU's last
   sum; the CPU looked for them after 1.1 ms in runs of four and 2.0 in runs of eight. Now the main thread sends the first
   layer's commands and does the CPU's part of the layers, and a thread beside it makes the rest.
2. **The moves are packed in the gaps between the CPU's parts** (`qwen4/moves.rs`, `Gaps`; `KEYHOLE_GAPS=0`: as before).
   From the end of one part to the next layer's picks the CPU has nothing to do, 160 to 310 us by the run's length. An
   expert on its way into VRAM takes the pool some 90 us to pack, and they were all packed once the run's layers were
   done, some twelve of them a pass, twenty after a run of eight: the main thread shared the pool and RAM's bus with them
   while it read the logits, and the next run waited for the last. The gap's length and an expert's time are averages that
   follow the runs, so that the packing fits another PC's.
3. **A chain's draft steps go past wgpu's checks on AMD's cards**, as on NVIDIA's (by `calls.rs` then, by
   `engine/src/reel.rs` [since 2026-12-24](#a-pass-in-one-submission-2026-12-24); `KEYHOLE_CHAIN_RAW=0`: as before). wgpu checks the workgroups of every indirect dispatch by a kernel of its own with a barrier on either side, and
   a draft step after the first is 33 of them: 319 us on the GPU's clock for the first step's 273.
4. **A short run's convolution is in its delta rule's kernel** (`qwen4_kernels/delta.rs`, `delta_relay_conv`;
   `KEYHOLE_CONV_IN=0`: as before): a kernel and a barrier fewer in 30 of the 40 layers. The convolution's window is held in
   nine copies for eight, since two workgroups read the copy that one of them would write.

**Against release 0.1.24's engine**, writing on for 320 s in a served chat of 113,000 tokens, a program written by a tool's
call and written again with a change (`lab/writeon.py`; the variables are those of the section above, `KEYHOLE_SAMPLING=model`
and `KEYHOLE_PARK=2`), one run after another in one sitting, in the order new, 0.1.24, new. The runs were made with the script
as it was before it went into `lab/`, the same chat, seeds and lengths; the documents in it have changed since, so that
another run writes another text (45 s with the script as it is: 304.5 tok/s at 5.28 tokens a pass):

```
python -I lab/writeon.py $E $MUX $C4/warm-wiki-1200.bin $HEAD4Q 320
```

| | tokens | passes | tokens a pass | ms a pass | tok/s |
|---|---|---|---|---|---|
| release 0.1.24 | 85,600 | 17,455 | 4.90 | 16.96 | 289.4 |
| now | 88,100, 88,100 | 17,963, 17,963 | 4.90 | 16.26, 16.37 | **301.4, 300.1** |

**In a real session** in the app's chat (UD-IQ4_XS at a context of 262,144; 75 requests, 77,398 tokens, contexts up to
171,751), beside one of the same day on the engine that became release 0.1.24 (37 requests, 56,594 tokens, up to 160,151;
another task), by `lab/logdepth.py`: calls written at 282.0 tok/s for 268.6, thinking at 194.7 for 187.8, with
RAM serving 8.4% of the picks for 8.0. A pass of one to three positions took 10.94 ms for 11.31, of four 14.36 for 14.91, of
five to seven 18.08 for 18.35, of eight 21.53 for 21.68. Its reads of 2,048 tokens and more were as fast as before (1,755
tok/s for 1,753, and 2,044 for 1,990 from 8,192 on). 19,874 passes, no reset.

**What each is worth.** Two runs of one reply differ by 1 to 3%, more than most of these, and another number of experts in
VRAM writes another text. So a build that was not kept turned a change off and on every 16 passes inside the same replies
and noted every pass: its positions, the experts the CPU computed, the time to the next pass. The change's share is fitted
beside the run's length and the CPU's experts, over the passes that waited for no read of the drive and without the first
two of each 16; the range is one standard error, from leaving out a twentieth of the passes in turn.

| the change | context, tokens | passes | us a pass | |
|---|---|---|---|---|
| 1 and 2 together, as they are | 113,000 | 617 | -828 (±238) of 17,180 | **5.1% (±1.4) shorter** |
| 1 alone, for the same commands made by the main thread in the run's last layers | 18,000 | 1,487 | -273 (±51) of 16,690 | 1.7% (±0.3) |
| 2 alone, one expert a gap | 18,000 | 1,487 | -362 (±90) of 16,690 | 2.2% (±0.5) |
| 3 | 26,000 | 1,631 | -133 (±58) of 14,970 | 0.9% (±0.4) |

The 113,000 tokens of the first row gain more than the whole of `lab/writeon.py`'s run at that depth shows, and the first
row's range is wide: 4% is the figure to go by. The runs at 18,000 tokens had the cache of the context's old keys in use, as
a long chat has, at 3,072 blocks a layer, where a run of six to eight positions takes its attention in two parts, some 2.5 ms
a pass that a long chat does not pay.

The fourth, by the GPU's clock (`KEYHOLE_TIMES=1`; the code prompt's reply, 1,500 drawn tokens, the same 401 passes in all
four runs, in the order apart, in one, in one, apart), ms up to the picks:

| positions | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| a kernel each | 4.75, 4.73 | 4.93, 4.93 | 5.43, 5.43 | 5.82, 5.83 | 6.26, 6.24 | 6.35, 6.37 | 6.81, 6.80 | 7.02, 7.03 |
| in one | 4.71, 4.72 | 4.91, 4.90 | 5.38, 5.39 | 5.82, 5.79 | 6.21, 6.21 | 6.30, 6.30 | 6.75, 6.76 | 6.94, 6.91 |

**The bits.** With the experts held in place (`--vram-gb 9 --still`) and `KEYHOLE_TRACE`, release 0.1.24's engine and this one
wrote the same drawn replies in the same passes, every layer's hashes the same: 24,065 lines for 1,500 tokens after the code
prompt, 27,999 for 1,200 after 20,000 tokens with old keys coming from RAM (`KEYHOLE_KVRAM_SLOTS=3072`). `kbench rewrites
delta` has the kernel of the convolution and the delta rule against the two apart: every word of the output, the state, the
window and what a refused draft is walked again from, for runs of one to eight positions from three copies of the window and
with two, four and eight threads a column. Two things had to be written out for that. The driver chose which products of the
convolution's sum of four it fused, so the sum is three `fma` in the order it had chosen, in the three kernels that take it.
And where the convolved value no longer went through memory, the driver made one product of its division and of the norm's
factor after it, which rounds once where the two kernels round twice; the value goes through an operation on whole numbers
with a zero that the driver cannot know for one.

**The GPU was not reset** in the 35,926 passes of the two runs of `lab/writeon.py`, all past 81,920 tokens of context, where a
pass's commands recorded once and played again had it reset after 400 to 4,702 ("A pass's commands recorded once and played
again", above). A chain's commands are recorded anew each time.

**What lost** is in [docs/negative-results.md](../docs/negative-results.md) (rows of 2026-12-22): a chain sent in two parts,
copies in RAM of the experts VRAM holds, lower floors for deep drafts, the moves packed in other places, and more experts in
VRAM while a reply is written, which is worth 1.8% for 380 of them and was not built.

**Not checked:** other cards, where the fourth and, on AMD's, the third are on unmeasured; a processor
with few cores, where the thread of the first and the one that waits for the gaps take two of them while a reply is written;
Flash-Next's speed; files other than UD-IQ4_XS for speed; Linux.

### A pass's commands past wgpu, the next layer read ahead by the layers that wait, and passes of up to 16 (2026-12-24)

UD-IQ4_XS on the PC of `rig.json`, at the app's settings: a context of 262,144, 14 GB for the experts in RAM, and the variables
below. Five changes of a written pass, each with the same bits:

1. **A run's commands go to the driver past wgpu's recording** (`engine/src/reel.rs`, `qwen4/reels.rs`;
   `KEYHOLE_RAW_RUNS=0`: through it, as before). A written run is some 900 kernels and copies, the same for every run of
   its length, and wgpu checked and tracked every one of them again for every pass: 3 ms of a core a pass here. The engine
   keeps them as a list of the driver's own commands and records the list anew for every run, on a thread, while the run
   before is computed. [A pass's commands recorded once and played
   again](#a-passs-commands-recorded-once-and-played-again) had saved as much two days before, and had the GPU reset in long
   chats. Here no command buffer is given to the GPU twice.
2. **Kernels that need nothing of each other run beside each other** (`KEYHOLE_RAW_ORDER=0`: not). With wgpu every kernel that
   uses a buffer in another way waits for all before it. With barriers of the engine's own a layer's shared expert no longer
   stands between the picks and the VRAM experts: its first product runs beside the picks, its activation and its last product
   beside the VRAM experts' two kernels, and one barrier hands the picks to the CPU and starts what follows. 561 barriers a
   run for some 620.
3. **The next layer's weights are read into the card's cache by the layers that wait** (`qwen4/warm.rs`; `KEYHOLE_WARM=0`: by
   none). Before, runs of which the CPU computed a fifth of the picks read them behind their VRAM experts. Now every run has the
   read beside the last of a layer's kernels, and each layer decides on the GPU: nothing is read where VRAM has all of the run's
   picks, or where the CPU is done at the first look. A load tries the card: it reads a layer's weights twice and takes as much
   of them as comes back in 60% of the time or less, 64 MiB on this one (39 to 56%); none on a card without such a cache, or
   where a running kernel does not see the CPU's word that ends a read.
4. **A pass copies up to 15 tokens out of the context** (`KEYHOLE_RUN=8`: 7, as before). Where a file is written again, or an
   edit names the text it replaces, the next hundreds of tokens are known, and half of a pass's time is its fixed part. A pass
   of 9 costs as much more than one of 8 as the next five positions do (its matrices are read for two tiles of positions), so
   a pass copies all 15, where the chance that every one is the text is a half or more, or stops at seven. Runs past 8 take
   the kernels chosen for 8 positions a tile after another; the mixers' down products and the output matrix have shapes of
   their own there.
5. **From 8 positions on a run's VRAM experts go by expert** (`qwen4/run_experts.rs`; `KEYHOLE_RUN_EXPERTS=0`: by position, as
   before): each expert's weights read once for all the positions that picked it, in the kernels a prompt's pieces take
   (`kquant_many.rs`), here with a row's sums in 16 parts. Positions share experts: in the routing of a coding prompt a run of
   16 has 128 picks on 54 experts. Which picks share one is known only on the GPU: a kernel lists them, and the kernels after it
   are told their workgroups by what it wrote.

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 \
  KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=card KEYHOLE_PARK=2 \
  KEYHOLE_KV16=1 KEYHOLE_KVRAM=1
# a kept text written again, the same tokens by every build (KEPT: a run's own --save of the same command)
$E run $MUX $C4/warm-wiki-1200.bin PROMPT --tokens 1500 --ctx 262144 --ram-gb 14 --head $HEAD4Q --draft 8 --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT
# every logit: the hot set pinned, the most likely token
$E run $MUX $C4/warm-wiki-1200.bin $F/qwen4-35b-copy-again.bin --tokens 300 --ctx 32768 --vram-gb 9 --still --ram-gb 14 --head $HEAD4Q --draft 8 --save OUT.bin
python -I lab/writeon.py $E $MUX $C4/warm-wiki-1200.bin $HEAD4Q 330        # writes on past 113,000 tokens
KBENCH_RAW=1 KBENCH_DOWN=16x2 $K kqruns $MUX $C4/warm-wiki-1200.bin 16 5   # a run's experts by position and by expert
```

**Against release 0.1.25** (its engine and this build in turn, each at its own load of the app's settings, the same 1,500
tokens by both; `PROMPT`: `qwen-code-prompt.bin`, `qwen4-35b-copy-again.bin` and `qwen4-35b-copy-edit.bin` of `engine/fixtures`,
and a chat's 10,000 tokens):

| text | 0.1.25, tok/s | this build | |
|---|---|---|---|
| a file written again | 437.2, 436.2 | 559.9, 565.9 | **+28.9%** |
| the code prompt | 231.9, 227.2 | 240.5, 240.0 | +4.7% |
| an edit | 228.9, 229.5 | 238.1, 231.7 | +2.5% |
| a chat | 207.3, 206.9 | 219.1, 215.9 | +5.0% |

VRAM held 5,509 to 5,815 experts with 0.1.25 and 5,577 to 5,883 with this build, whose runs take fewer of wgpu's encoders.

**Change by change.** A build that was not kept turned a change off and on every 16 passes inside the same replies of a coding
chat (18,000 to 19,400 tokens of context, a file written by a call and written again with a change), twice, the second time on
where the first was off, with the same number of experts in VRAM. The two runs write the same text in the same passes, so each pass
is held against itself with the change on and off: over 640 to 940 passes the standard error is 0.1 to 0.3%, where one run's
blocks held against each other gave 0.5% and were off by up to 0.6% themselves, since a seed's blocks fall on the same
stretches of its text.

| the change | experts in VRAM | us a pass | |
|---|---|---|---|
| 1 and 2 | 5,868 | -375 (±19) of 14,340 | **2.7% (±0.1) faster** |
| 2 alone | 5,868 | -131 (±10) of 14,050 | 0.9% (±0.1) |
| 3, against no read | 5,868 | -187 (±35) of 16,390 | 1.2% (±0.2) |
| 3, against no read | 4,108 (`--vram-gb 7`) | -588 (±43) of 15,660 | 3.9% (±0.3) |
| 5 | 5,868 | -113 (±31) of 14,880 | 0.8% (±0.2) |

Of the first, 277 us are the CPU's making of commands during a run, 180 the layers up to their picks on the GPU's clock and 177
the experts: the GPU no longer waits for a layer's commands. Here a thread of its own had made most of them ahead already; a slower
processor spends 4 to 10 ms a pass on them ([cards.md](cards.md)), and what it gains was not measured.

**Passes of up to 16** (the kept texts, two runs each, `--vram-gb 10`), tok/s with `KEYHOLE_RUN=8` and with 16:

| text | up to 8 | up to 16 | |
|---|---|---|---|
| a file written again | 458.8, 455.5 | 568.1, 563.3 | **+24%** |
| the code prompt | 242.6, 242.1 | 242.4, 242.5 | 0 |
| an edit | 233.8, 235.1 | 237.0, 232.8 | 0 |
| a chat | 218.4 | 217.6, 215.7 | -1% |

A pass of 16 takes 26.5 ms for 16.4 of 8: the layers up to their picks 9.9 ms for 6.6, the experts 9.7 for 6.0, the wait for the
CPU's 2.9 for 1.3, the output 1.3 for 1.0. With a prompt's kernels in place of the short runs' it took 30.1, and the chat wrote
5% less than with passes of 8. While the chance of the first drafts past the seventh was asked for and not that of all fifteen, code
and prose lost 0.7 to 1.4%.

**By expert** (the GPU's clock, us a layer from the picks to the last of the shared and VRAM experts' kernels, no read of the
next layer's weights beside them):

| positions | by position | by expert |
|---|---|---|
| 6 and 7 | 122.7 | 128.8 |
| 8 | 141.8 | 140.7 |
| 16 | 261.7 | 217.8 |

Gate and up of a pass of 8 read their 31 experts at 432 GB/s so, down at 435. The list of pairs costs 5 us, a stage of its own. A
card without a large cache reads an expert again for every pair by position, and may gain from shorter runs; none was tried.

**The bits.** The copy-again prompt, 300 most likely tokens with the hot set pinned (the command above), every token's logits
kept: one SHA-256 of 297,998,500 bytes (`4b2b2edb985204f6`) for the commands through wgpu with passes of 8, the experts by position
and no read ahead (`KEYHOLE_RAW_RUNS=0 KEYHOLE_RUN=8 KEYHOLE_WARM=0`), for changes 1 to 3 with passes of 8, for all five (17 passes
of 16), and with every run of two positions or more by expert (`KEYHOLE_RUN_EXPERTS=2`). The quick gates print their hashes of
record a token at a time, in runs of 8 and of 16, and as a batch (`node check.mjs engine`); a run that records its layers, as
theirs do, takes the same order of kernels now as one that does not, so they cover it.

**In a long chat.** Writing on for five minutes in a chat of 113,000 tokens (`lab/writeon.py`): 99,600 tokens at 324.2 tok/s, 18,191
passes of 16.89 ms with 5.48 tokens a pass, where release 0.1.25 wrote 301.4 and 300.1 (16.26 and 16.37 ms; another text). With
changes 1 to 3 alone: 96,600 tokens at 308.0, 20,065 passes of 15.63 ms. The GPU was not reset in either, where the commands played
again from one recording had it reset after 400 to 4,702 passes at that depth.

**Not done, not checked:**
- Any card but the RX 7900 GRE. Changes 1, 2 and 4 are on for every card, 3 where the load's trial finds the cache, 5 on AMD's.
  `engine tune` chooses no shape for runs of 9 to 16.
- Linux, the 8-bit files' and Flash-Next's speeds; a file whose experts are in Q8_0 or IQ4_NL keeps them by position.
- What else waits in a pass of 16: the GPU is idle for 2.9 ms of its 26.5, the CPU computing the eight picks a layer that VRAM lacks.

### A run's barriers name the buffers they are for (2026-12-24)

**Status:** On for every card. The same bits; 0.65% (±0.10%) more written on an RX 7900 GRE.

A written run is some 900 kernels and copies with some 550 barriers between them ([above](#a-passs-commands-past-wgpu-the-next-layer-read-ahead-by-the-layers-that-wait-and-passes-of-up-to-16-2026-12-24), change 1).
Each of those was one over all memory, a `VkMemoryBarrier`. AMD's Radeon GPU Profiler (2.7.1, 1,600 kernels of a written reply captured with the
suite's `RadeonDeveloperPanelCLI`, driver 32.0.32031.5009) showed what the driver makes of such a barrier: it writes the card's second-level
cache back and empties it, beside the smaller caches that every barrier empties. So every kernel read its descriptors, its few numbers and what
the kernel before it had just written from behind that cache. wgpu's barriers name their buffers, and the second-level cache stays.

A barrier now names the places that were written since the last one (`engine/src/reel.rs`, `Raw::Over`), which the engine knows by buffer and byte,
and a kernel whose number of workgroups a buffer holds has the barrier that covers those words serve the stage that reads them too.
`KEYHOLE_RAW_BARRIERS=all`: over all memory, as before.

| of the captured writing | over all memory | by buffer |
|---|---:|---:|
| barriers | 928 | 862 |
| that emptied the second-level cache | 784 | 180 |
| that wrote it back | 826 | 222 |

What is left are the hand-offs to the CPU, which has to see what the kernels wrote, and the first and the last barrier of a run.

**What it is worth.** Both ways in turn, every 16 passes inside the same replies (a measuring build; four drawn replies of 1,500 tokens in a chat of 17,649 to
19,199, UD-IQ4_XS as the app starts it at a context of 262,144, 5,868 experts in VRAM, once with the one way first and once with the other), the same pass
of the same text held against itself: 1,009 pairs, 88 µs (±13) less a pass of 13.58 ms. Up to the picks 94 µs less, the experts 24; by the
run's length 79, 80, 53, 75 and 256 µs for 1, 2 to 3, 4 to 5, 6 to 8 and 16 positions.

A capture is not a speed: it slows the engine, and the card runs at other clocks meanwhile. The speeds here are the engine's own.

**The bits.** A barrier computes nothing. `node check.mjs engine` prints its hashes, and every gate (`node check.mjs gates`).

**Not checked:** another card; Linux, whose driver may treat the two alike. A prompt's pieces go through wgpu but for a few barriers of the engine's own, and
barriers are 0.12% of a long read's time (a capture of 40,960 tokens read), so nothing was changed there.

### A pass in one submission (2026-12-24)

**Status:** On for every card. The same bits; 1.53% (±0.09%) more written on an RX 7900 GRE.

A capture with AMD's Radeon GPU Profiler showed some 120 µs without a kernel between the last draft step and the pass's run behind it. A
capture slows the engine, so the gap was looked for with the engine's own clock: a measuring build, not kept, wrote the GPU's clock as the GPU
came to each submission and once it was done with it, beside the moments of the CPU. The gap is real, and there was a second one behind every run. The code prompt's reply,
1,500 drawn tokens at the app's settings (the variables of
[the section above](#a-passs-commands-past-wgpu-the-next-layer-read-ahead-by-the-layers-that-wait-and-passes-of-up-to-16-2026-12-24)), 459 passes:

```
$E run $MUX $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 1500 --ctx 262144 --ram-gb 14 --vram-gb 10 --head $HEAD4Q --draft 8 --temperature 1 --top-p 0.95 --top-k 20 --seed 1
```

| submission | a pass | its commands, µs | the GPU at rest before it, µs |
|---|---:|---:|---:|
| the run | 0.98 | 11,070 | 54 |
| behind the run: the most likely tokens, the head's catch-up, the next pass's draft steps | 1.00 | 992 | 77 |
| the recurrent layers' kept positions, walked again after a refused draft | 0.32 | 214 | 70 |
| the kept positions' n-gram history and the residual the head goes on from | 0.89 | 6 | 66 |
| a barrier for the experts the copy engine brought | 0.89 | 3 | 56 |

The rests are medians over the submissions that were given 60 µs or more before the one ahead of them was done: the GPU stands still
between two submissions however early the second one comes. So a pass had four of them where it has one now:

1. **What lies behind a run goes with the run** (`engine/src/qwen4/reels.rs`, `Tail`): the head's catch-up, the first draft step, which waits
   on the GPU for the CPU's guess, and the chain's further steps are the end of the run's own list of commands. The CPU has its guess 13 µs after the logits;
   the first draft step began 213 µs after them and begins after 114 now, which is the catch-up. Where the caller's draws are known, the most likely tokens are no
   longer looked for, since nothing read them.
2. **What a pass takes back goes with the next run** (`Gpu::later`), and the residual's copy is left out where the guessed step has made it already
   (490 of 491 passes). The n-gram history has a `Pos` of its own for that.
3. **The copy engine's experts need no barrier of their own** before a run whose commands begin with one over all memory (`Gpu::copies_landed`).
4. **The draft steps' barriers name their buffers**, by the same code as the run's: a chain is a part of a reel, its kernels sorted into the order that
   takes the fewest barriers (`Act::Sorted`), and the second way of recording kernels past wgpu (`calls.rs`) is gone. The first draft step takes 260 µs
   for 272, a later one 284 for 288, and what lies between two 11 for 13.

`KEYHOLE_ONE_SUBMIT=1`: a submission behind the run and one for each of the others, as before.

**What it is worth.** Both ways in turn, every 16 passes inside the same replies (a measuring build; four drawn replies of 1,500 tokens in a chat of
17,623 to 19,173, 5,868 experts in VRAM), once with the one way first and once with the other, the same pass of the same text held against itself: 1,163
pairs, **183 µs (±11) less a pass of 12.17 ms**. By the run's length 137, 191, 193, 202 and 101 µs for 1, 2 to 3, 4 to 5, 6 to 8 and 16 positions.
Each of the two runs was made twice, since other programs disturbed one of each: those wrote at 162 to 179 and 211 to 283 tok/s, the ones counted at 270 to 317.

In a chat of 131,636 to 134,686 tokens (two replies each way, 312 pairs) the median pair is 195 µs (±24) shorter; the mean, which a few long passes
carry, 57 (±108) of 14.69 ms.

**The bits.** With the experts held in place (`--vram-gb 9 --still --ctx 32768 --save OUT.bin`) the code prompt's 700 drawn tokens, whose drafts decide what is
written (`KEYHOLE_REJECT=1`), come in the same 268 passes with every logit the same both ways (SHA-256 `2f385afe2489bcb6`).
`node check.mjs gates` prints its 29 hashes as before.

**In a long chat** of 113,000 tokens (`lab/writeon.py`, 186 s of writing): 54,100 tokens in 9,691 passes, and the GPU was not reset. Other programs shared the processor then,
so its 290.3 tok/s is no speed to compare.

**What was priced and not built**

- **The rest between two submissions is mostly wgpu's semaphore.** wgpu has each submission wait for a semaphore of the one before it. `kbench edges`, 40 fills of
  32 MiB in a row, each given while the one before runs:

  | what a submission carries | the GPU between two, µs | the CPU's call, µs |
  |---|---:|---:|
  | wgpu's submission | 42 | 9.5 |
  | the same without wgpu: a semaphore from one to the next, a timeline signalled | 42 to 50 | 6.4 |
  | a timeline signalled | 18 | 3.7 |
  | a fence, or nothing | 18 | 3.2, 2.3 |
  | nothing, behind a submission of wgpu's that brings a write of 16 bytes (2026-12-25; wgpu's own the same day: 46 and 13.3) | 43 | 12.0 |

  One such rest is left, before the run, and the engine's call takes the CPU 60 to 80 µs there: most runs are given only after the chain is done, some 45 µs after its last
  tokens are read. A run given to the queue without wgpu could save perhaps 50 µs a pass, 0.4%, but not by itself. Every pass writes numbers through wgpu's queue (the run's `Pos`, the slots
  of the experts that came, the rows of the head's list) and has commands of wgpu's (what it takes back), and with one submission of wgpu's in front the card rests as long as before: the
  last row. All of them would have to go another way, with the queue's lock, the reuse of command buffers and the order of both kinds of submission kept by the engine.
- **The kept positions walked again** take 214 µs of the GPU in a third of the passes, some 77 µs a pass, nearly all of it the state read and written once more. The next run reads
  and writes the same state, but walking them there gave 0.1 to 0.2% and was [not kept](#the-positions-kept-after-a-refused-draft-walked-by-the-next-run-measured-not-kept-2026-12-25).
- **Cancelled draft steps** and **a short kernel's first reads**: [docs/negative-results.md](../docs/negative-results.md) ("A pass's commands and the CPU's pool").

**Not checked:** another card; Linux; Flash-Next, whose passes take the same way; the 8-bit files' speeds.

### The positions kept after a refused draft, walked by the next run: measured, not kept (2026-12-25)

**Status:** Measured, not kept. 0.16% (±0.06%) more written on an RX 7900 GRE, of which the change explains 0.10%. The build that measured it is not in this tree.

After a refused draft the kept positions are walked again from the state the refused run started from, by a kernel of their own in 30 layers (`qwen4/replay.rs`), which reads
and writes the recurrent layers' whole state for them: 214 µs of the GPU before the next run ([above](#a-pass-in-one-submission-2026-12-24)). The next run reads and writes that state too, so a second form of
the delta rule's kernel walked them in front of the run's own positions, from what the refused run had saved of them and without their norms and outputs. A run refused drafts itself
saved its positions behind those it had walked. Up to three positions were left to the next run and more were walked at once as now; a run with nothing to walk kept today's kernel, since the
new one cost it 25 µs (four positions, 30 layers: 522 µs for 497).

**What it was worth.** Both ways in turn, every 16 passes inside the same replies (six drawn replies of 1,500 tokens in a chat of 17,623 to 19,173 tokens, the experts and variables of
the section above): 1,203 pairs of passes, 23 µs (±8) less a pass of 14.59 ms.

| passes | pairs | µs a pass |
|---|---:|---:|
| with one position to walk | 54 | -141 (±31) |
| with two | 75 | -83 (±23) |
| with three | 72 | -43 (±23) |
| all that walked | 201 | -84 (±15) |
| with nothing to walk | 999 | -10 (±8) |

One pass in six walked, so the walk explains 14 of the 23 µs. In the code prompt's reply it was 31 µs (±24) of 12.62 ms, 276 pairs.

**Why not the 77 µs a pass that the kernel of its own seems to cost.** Two in five of the refused passes leave more than three positions with those before them. A position takes 38 µs in the delta rule of 30
layers alone, some 50 inside a pass, and 120 more where it pushes the run past eight positions, which the kernel takes at a time: the 55 passes past it gained nothing (+9 µs, ±25). And the kernel of their own has its 30 layers
side by side, where a run goes through them one after another.

**The bits** were the same: none of 34,750,464 words of the output, the state and the convolution's window differed between the two ways, for runs of 1 to 16 positions with 1 to 8 to walk; 700 drawn
tokens of the code prompt came in the same 268 passes with every logit the same; the 29 gates printed their hashes.

**Why it is not kept.** It takes a second form of the delta rule's kernel beside the first, a second list of commands for every length of run (some 10 MB of VRAM over a reply), and a state that lacks
positions until the next run: everything that reads it, a checkpoint, a parked or saved context, a prompt's read, has to know. Every later change of the delta rule would carry that, for some 0.4 tok/s.

## The GPU's part of a written token, kernel by kernel

### What holds today

What this record supports as of its last pass (2026-12-08), at Qwen4-35B-A3B's shapes unless a line says Flash-Next's, on
the builds each pass names; release 0.1.8's numbers (2026-12-11), of a later engine, are in [../docs/benchmarks.md](../docs/benchmarks.md).

- **The card's memory.** A plain read gets 565 to 568 GB/s of the rated 576, the step's Q8_0 kernel 547 to 561 on a
  matrix of 36 MB or more ([In short](archive/writing-history.md#in-short), Flash-Next's shapes), distinct matrices in a row 534: a product's floor
  is taken at 540 ([the GPU's side](archive/writing-history.md#the-gpus-side-a-pass-of-its-own)). The large products run at it: the linear layers'
  input 1.519 ms a step for 1.493 (the twenty-first), the output matrix 0.97 for 1.00 ([the profile of a step](archive/writing-history.md#the-profile-of-a-step)).
- **A pass.** kbench: a step's layers up to their picks 5.64 ms, its shared and VRAM experts 1.89 to 1.90 (the
  twenty-first), its output 1.01 ([the profile](archive/writing-history.md#the-profile), the fourteenth). The engine, the 4-bit-experts file at the
  word's load: a pass of one position 5.44 and 5.45 ms up to the picks and 1.89 of experts, of four 7.85 and 3.73
  ([the engine](archive/writing-history.md#the-engine-4)); on UD-IQ4_XS, of eight 9.96 to 9.47 up to the picks ([runs of five to eight](#runs-of-five-to-eight-positions)).
  Release 0.1.8 on UD-IQ4_XS, a pass of four, 14.9 ms: 7.19 up to the picks, the experts 4.08, drafting 1.42, the
  output 0.92, the wait for the CPU's sums 0.47 ([above](#where-a-passs-time-goes)).
- **Above the floor of their bytes**, a step's 40 layers in the step (`kbench kinds 10300`, the twenty-first pass): the
  delta rule 0.562 ms (0.233 of bytes), the four mixer products 0.933 (0.66), the indexer's five kernels 0.333 (0.073),
  the attention's scores, classes and join 0.402, the router's product 0.272 (0.078) and its picks 0.189, the two
  write-backs 0.207 (0.023), the linear layers' output product 0.590 (0.495).
- **The VRAM experts' gate and up** read 195 GB/s, 1.69 ms of a step for 0.61 of bytes, until the ninth pass asked for
  a thread's whole walk at once ([the profile of a step](archive/writing-history.md#the-profile-of-a-step)) and the sixteenth took the levels from
  workgroup memory, 8 to 12% off ([why the constant array was slow](#why-the-constant-array-was-slow-kbench-isa)). In a
  run of four on UD-IQ4_XS, the positions together, 50.7 us a layer where each expert read once would take 49.8; down
  does not wait on the experts' bytes ([on real routing](#a-short-runs-vram-experts-on-real-routing)).
- **A prompt's piece** of 1,024 at 8,192, up to its picks in kbench: 816.93 and 820.18 ms to 662.37 and 662.29 by the
  attention by key head ([the seventeenth](reading.md#built-a-pieces-attention-by-key-head-kattend_group)), 624.04 and 626.84 with
  the halving by pairs and the norms eight at a time ([the eighteenth](archive/reading-history.md#the-eighteenth-pass-a-pieces-products-and-its-delta-rules-norms)).
  Since 2026-12-09 runs of 512 positions or more take the card's matrix units for their dense products but the output
  ([reading.md](reading.md#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09)): the batch's kernel serves shorter pieces.
- **The RAM** gives 63 GB/s to whatever reads it from two threads on, a Flash-Next expert at least 44.0 us
  ([the RAM's rate](#the-rams-rate-63-gbs-whatever-reads-it)); not the fabric clock (2,000 to 2,133 MHz, the rate stayed);
  what holds it is not known. All of 2026-12-04 it read 66.3 to 66.9, why is not known, with no drift in 33 minutes and
  the drive at 5.3 to 6 GB/s taking about 4.8 of it ([whether the rate drifts](#whether-the-rate-drifts-in-a-sitting-and-the-drives-share-of-it-2026-12-04)); ../docs/benchmarks.md gives 61 to 63.
- **Built and on**, each switch turning its change off: `KEYHOLE_BACK=0` (the leavers back from VRAM); `KEYHOLE_HEAD_AHEAD=0`,
  `KEYHOLE_BEHIND=0`, `KEYHOLE_GUESS=0` (the head's draft step encoded ahead, its catch-up behind the output, the first
  step on a guess); `KEYHOLE_LEVELS=0` (the levels in workgroup memory); `KEYHOLE_GROUP=0`, `KEYHOLE_TRADE=0`,
  `KEYHOLE_NORMS=0` (a piece's attention by key head, halving by pairs, norms eight at a time); `KEYHOLE_RELAY=0`,
  `KEYHOLE_HOIST=0`, `KEYHOLE_RELAY_SHORT=0` (the delta rule's relay, its norms outside the walk, runs to eight);
  `KEYHOLE_CLASS=0` (the attention by class); `KEYHOLE_QUAD_AHEAD=0`; `KEYHOLE_HAND=0`, `KEYHOLE_JOIN=0` (the hand-off);
  `KEYHOLE_FETCH=0`, `KEYHOLE_ONE_PASS=0`; `KEYHOLE_TOGETHER=0`, `KEYHOLE_NARROW=0`, `KEYHOLE_FIVE_SIX=0`,
  `KEYHOLE_REPLAY=0` (the twenty-second's). With no switch in the engine (kbench keeps what they replaced): the first,
  second, seventh, ninth, tenth, fourteenth and fifteenth passes' kernels, exact-size memory, the experts in the keys'
  buffers. Off unless set: `KEYHOLE_IQ4`, and `KEYHOLE_KV16`, which the app sets for Qwen4-35B-A3B past 131,072 (../docs/benchmarks.md).
- **The standing verdict.** "Nothing here was found that takes 0.4 ms off a step with its bits kept": each small kernel
  is a few microseconds a dependent dispatch pays, forty times a step (the twentieth). The twenty-first then took 0.30
  ms off a pass of one position's layers up to their picks, no kernel's arithmetic changed. Getting h′ and the picks
  into RAM costs 4 to 5 us a layer however it is done ([the hand-off](archive/writing-history.md#a-written-passs-hand-off-without-its-copies)).
  Where the CPU's experts set the pass, what the GPU gives back becomes a longer wait for their sums. Flash-Next's last
  profile is the second pass's, 3.1 ms of 10.4 above the floor ([its verdict](archive/writing-history.md#what-is-left-above-the-floor-on-the-gpus-side-and-the-verdict)).

**Corrected since** (the earlier claim, then where it was overturned):
- "Nearly mined out" ([the first pass](archive/writing-history.md#what-is-left-and-where-at-10065-positions-after-the-four-rewrites)): four more rewrites, 11.9 to 10.4 ms ([the second](archive/writing-history.md#the-gpus-side-a-pass-of-its-own)).
- The levels in workgroup memory, 0.6 ms slower ([the first](archive/writing-history.md#what-was-tried-and-did-not-help)): kept, 8 to 12% off a pass's experts ([the sixteenth](#why-the-constant-array-was-slow-kbench-isa)).
- RAM's 62.8 GB/s, 44.0 us an expert ([the second](#the-rams-rate-63-gbs-whatever-reads-it)): 66.3 to 66.9 and 41.3 to 41.7 on 2026-12-04 ([its later section](#whether-the-rate-drifts-in-a-sitting-and-the-drives-share-of-it-2026-12-04)).
- A context's size taking its VRAM at load ([the second](archive/long-context-history.md#a-context-of-up-to-131072-positions-and-what-a-size-costs)): taken as it fills, 3,470 experts for 1,165 at 131,072 ([the fourth](archive/long-context-history.md#the-gain)).
- Runs of 7 and 8 on the kernel of 4, not built ([the ninth](archive/writing-history.md#not-done-not-checked-the-ninth-pass)): built ([the tenth](archive/writing-history.md#runs-of-7-and-8)).
- A step's attention cut by columns, nothing ([the ninth](archive/writing-history.md#built-and-dropped-a-steps-attention-in-parts)): by class, 0.298 and 0.312 ms to 0.214 ([the nineteenth](#the-attention-by-class-kattend_class-kattend_join)).
- The write-backs asked for at once moved bits ([the tenth](archive/writing-history.md#built-and-not-kept-the-write-backs-asked-for-at-once)): built with them ([the fourteenth](#built-the-write-backs-asked-for-at-once-kafter_moe_at-kafter_mixer_at)).
- No faster step's delta rule ([the fourteenth](archive/writing-history.md#built-the-delta-rule-of-runs-in-registers-kdelta_runs), [the fifteenth](archive/writing-history.md#measured-and-priced-again)): the relay, 0.730 to 0.521 ms ([the nineteenth](archive/writing-history.md#the-delta-rule-by-a-relay-kdelta_relay)); later runs to eight, where `delta_runs` served ([the twenty-second](#runs-of-five-to-eight-positions)).
- The first draft step behind the output, 0.38 ms (2.8%) and 0.49 (3.6%) a pass ([the eleventh](archive/drafting-history.md#priced-not-built-the-first-draft-step-behind-a-checking-runs-output), [the twelfth](archive/drafting-history.md#priced-not-built)): built, 1 to 2% ([the thirteenth](archive/drafting-history.md#where-the-049-ms-went)).
- The delta rule's copies behind the hand-off, at most 0.27 ms ([the sixteenth](archive/writing-history.md#priced-not-built-1)): written behind the picks they cost as much ([the nineteenth](archive/writing-history.md#built-and-not-kept)).
- h′ and the picks written by their kernels, 0.159 ms ([the twentieth](archive/writing-history.md#priced-not-built-2)): the copies' time moved and did not come off whole ([the hand-off](archive/writing-history.md#a-written-passs-hand-off-without-its-copies)).
- The twelfth's and thirteenth's drawn tok/s: not the model's, the attention's budget 20 positions for 2,048 ([the twelfth](drafting.md#built-a-passs-work-behind-its-output-keyhole_behind), [the thirteenth](archive/drafting-history.md#main-against-the-branch)).

**Not checked**, from the last passes' own lists ([twenty-first](#not-done-not-checked-the-twenty-first-pass), [twenty-second](archive/writing-history.md#not-done-not-checked-the-twenty-second-pass)):
Flash-Next's speed with the nineteenth to twenty-second passes' changes (its gates ran); with the twenty-first's and
twenty-second's, drawn text, a served session, never waiting, the other files' speeds, the fetches elsewhere; why down
does not wait on the experts' bytes; the replay's own time; what holds the RAM at 63 GB/s and what moved it on
2026-12-04; why kbench reads a step 0.5 to 0.8 ms above the engine (the ninth); why a first draft step begins about
0.15 ms late after an idle (the twelfth); the machine code on another driver than AMD 26.11.2 (the fourteenth).

### The memory's rate

`kbench mem` and `kbench chains`, GB/s, best and median of 5 or 3:

- **A plain read (a sum of every word):**
  - 64, 256 or 1,024 threads a workgroup, the grid striding through the buffer: 556 to 567 at
    0.1 GB and 563 to 567 from 0.4 to 2.1 GB. Over 4 GB, as four dispatches: 566 to 568.
  - 4 loads in flight a thread with 16 groups a CU, or 1,024 threads: 538 to 544, worse.
  - A contiguous chunk for each workgroup: 424 to 554, worse.
- **A copy** (bytes read plus written): 506 to 525 by copy_buffer_to_buffer, 470 by a kernel.
- **The step's Q8_0 kernel** on one matrix of 100 MB to 2.1 GB: 546 to 561. Four rows a
  workgroup of 256 (rewrites::q8_wide): the same.
- **4 GB of distinct matrices of each of the step's shapes**, one after another with a barrier,
  so that nothing is read twice from the 64 MB cache:

  | matrix | MB | GB/s | us a matrix |
  |---|---|---|---|
  | shared down 2560x640 | 1.74 | 376 | 4.6 |
  | shared gate, up 1280x2560 | 3.48 | 444 | 7.8 |
  | hc down 324x10240 | 3.53 | 224 | 15.8 |
  | hc up 10240x320 | 3.48 | 400 | 8.7 |
  | out 2560x6144 | 16.7 | 518 | 32.3 |
  | attention q,k,v 13312x2560 | 36.2 | 541 | 66.9 |
  | linear q,k,v,z,b,a 16480x2560 | 44.8 | 547 | 81.9 |
  | logits 248320x2560 | 675 | 558 | 1,211 |

**So 488 GB/s is not the card's limit for our read.** A token's Q8_0 products, each at its
shape's rate in a chain, would take 8.28 ms (496 GB/s). That figure is held down by the small
and the 324-row matrices: a dispatch and its tail cost 2 to 3 us whatever the size, and 324
rows give 324 workgroups. Run alone by kind on the step's own buffers they take 8.33 ms, the
8.4 of record. Inside the step they took 10.1 to 10.8. That gap was not the memory: the next
section says what it was.

### The second pass

A second study of 2026-11-26, in this
order: the CPU's experts to their floor; what a token that never waits still
waits for; the GPU's side again as a pass of its own, with the first pass's floor and its
"nearly mined out" checked; then a context of up to 131,072 positions
and what a size costs, and what a token spends in no layer. Outputs are in
`results/cache/qwen-kernels/` (c* the CPU, d* its two rewrites, e* and t* the wait rule, g* the
GPU, h* the context, the last pieces and the measurements around them).

**In short:**
- **The CPU's experts are at their floor**: RAM gives 63 GB/s to whatever reads it (the core
  die's link), an expert cannot take less than 44.0 us, and the engine takes 44.6 to 45.0 with
  23 to 24 us a call (it took 45.6 and 34).
- **The GPU's layers up to their picks: 11.8 to 10.4 ms** at 10,065 positions by four rewrites
  that keep the bits; 3.1 ms are left above the memory's floor, no kernel holding more than
  0.5 of it. A third pass over the kernels is not worth the time.
- **The context's cap is gone**: 65,536, 98,304 and 131,072 positions load and run. A position
  cost 58 KB of VRAM and costs 52 with the indexer's raw keys in a ring (893 experts in VRAM
  for 605 at 131,072); 100 experts in VRAM are 0.35 ms a token, a full context adds 0.015 ms
  for every 1,000 positions. With the pass's last pieces the code reply is written at 43.2
  tok/s at a context of 32,768 and 34.1 at 131,072 (39.2 and 30.5 before them).
- **Behind a switch, off by default** (`KEYHOLE_KV16`): the attention's keys and values in 16
  bits. 2,068 experts for 893 and 41.3 tok/s for 34.1 at 131,072, nothing that shows at
  32,768, for a KL of 4 to 5e-3 from exact. A choice, not a default.
- **What is larger than any kernel left**, each with its number below: a token's n-gram rows
  read before its first layer (1.64 ms; read while that layer runs they cost 0.36, and the
  code reply is written at 41.3 tok/s for 39.3); what VRAM holds when a reply starts (a session's
  replies find 56 to 59% of their picks there and write 32 to 33 tok/s, the short reply 68%
  and 39); a prompt's tail read as a batch (0.7 to 1.5 s a request; a piece under 256
  positions now trades no experts, which takes 0.3 to 0.8 s of it); RAM that the GPU can
  read by itself beside the CPU (20 GB/s more: what it would take, and what speaks against
  it, is under "What a token spends in no layer").

### The RAM's rate: 63 GB/s, whatever reads it

`kbench ram [GB]` (cpu.rs): 4 GB locked, laid out as the store lays experts out; plain reads of
64 bytes a load, GB/s, best of 5 (`c1-ram.txt`).

| threads | as Windows places them | a core each | prefetched 512 bytes ahead | 2,048 | 4,096 |
|---|---|---|---|---|---|
| 1 | 52.3 | 51.2 | 45.7 | 42.0 | 44.0 |
| 2 | 62.7 | 62.4 | 61.4 | 60.7 | 61.1 |
| 4 | 62.7 | 63.0 | 62.7 | 62.7 | 62.6 |
| 8 | 63.2 | 62.7 | 62.8 | 62.8 | 63.1 |
| 12 | 63.1 | 62.8 | 63.1 | 62.7 | 63.1 |
| 16 | 62.8 | 63.0 | 63.2 | 62.8 | 62.7 |

- **One stream or scattered blocks: the same.** Every expert once in a random order, cut into
  runs that the threads take in turn: 62.1 to 63.1 GB/s for runs of 16 KB to a whole matrix
  (921,600 bytes), 58.0 to 61.8 for runs of 4 KB. Shared out as `cpu::experts` shares a call
  of five experts: 62.4 to 62.9 from 8 threads on (44.0 to 44.3 us an expert), 61.5 with 6.
- **From the cache the same loop reads 545 to 639 GB/s**, so the loop is not what is slow.
- **20 GB of experts or 4: the same** (`c8-pool-20gb.txt`, `c8-pool-4gb.txt`).
- **Why 63 and not the 96 GB/s that DDR5-6000 on two channels carries: not the fabric clock.**
  This processor has one core die, and a core die's link to the memory controller's die carries
  32 bytes of reads a cycle of the fabric clock: 64 GB/s at 2 GHz. That is a public measurement,
  not AMD's documentation (Chips and Cheese, "Pushing AMD's Infinity Fabric to its Limits":
  64.29 GB/s from one core die of a 7950X3D on DDR5-5600, and the ISSCC paper it cites), and
  62.5 to 63.2 was 98 to 99% of it. But with the fabric clock raised from 2,000 to 2,133 MHz
  (2,129.2 read in HWiNFO; the memory at 6,000 MT/s both times), the same loop read 61 to 63 GB/s
  from 4 threads on, and the engine's CPU took 45.2 us an expert against 45.7, where the link's
  limit would have given 42.9. What holds the rate at 63 is not known yet.

**So an expert, 2,764,800 bytes, cannot take less than 44.0 us from RAM** (62.8 GB/s), by any
kernel, on any number of threads, pinned or not, prefetched or not. (On 2026-12-04 the same
layout read 66.9 GB/s, 41.3 us an expert, all day: "Whether the rate drifts in a sitting", below.)

**Large pages** (not tried, as asked): they would matter by less than 2%. The reads already
run at the same 63 GB/s with 4 KB pages, the rate is the same over 4 GB and 20 GB, and scattered
runs of 16 KB cost nothing against one stream.

#### Whether the rate drifts in a sitting, and the drive's share of it (2026-12-04)

**In a real session it did, by a step.** A real session of Claude Code on the engine (the default
mode with the head and the rank-32 Swift-1.5 adapter, 25 requests, 22 minutes of the engine's
time, `python -I lab/logparts.py --replies LOG`, which prints a line a reply): the CPU's
milliseconds for the experts that were there in a pass of four positions, over the reply's share of
picks from RAM (ms a pass if every pick were RAM's), were about 80 for the first 11 minutes and
about 85.5 after, from the reply in which a shed history was read again (17,690 tokens in 108 s)
to the end. At the same share of RAM (36 to 50%, the replies of a thousand passes or more):
80.2 (msg 2 to 8, 9,234 passes) against 85.4 (msg 10, 14 and 19, 5,064 passes), +6.4%. The
engine's own fit of us an expert is printed as a running figure; its differences between requests
give roughly 45.5 until then and 49 to 50.5 after. The session's thirds by tokens, which mix in the share, were 8.15, 8.91 and 10.81 ms a
token. In the same replies the GPU's layers up to their picks went from 25.9 to 28.9 ms a pass
(+11%) at contexts of 15k to 30k (19.8k to 36k had cost 26.0 before), and the output only from 1.40 to
1.45: that part is not explained. Two sessions of 2026-11-30 (`code-headon.log`, `code-evening.log`)
show no such step: 81 to 88 and 83.1, 83.8, 83.8 by thirds.

**Over 33 minutes of kbench, no drift.** `kbench drift 166 4 10 0` (engine/src/bin/kbench/cpu.rs):
every expert of 4 GB read once as `cpu::experts` shares a call of 5 out, and computed by the
kernel, on 16 threads a core each first, again and again, a line every 10 s; jobs of 3 minutes
back to back from 07:33 to 08:06, with `typeperf` logging the processors' clock every 2 s and every
process's CPU seconds taken before and after each job. Means of a job's 17 windows:

| job | what else | plain read, best (median), GB/s | kernel, best (median), us an expert |
|---|---|---|---|
| 1, 07:33 | nothing | 66.3 (65.1) | 41.6 (42.4) |
| 2, 07:39 | nothing | 66.6 (65.8) | 41.4 (41.9) |
| 3, 07:44 | nothing | 66.6 (65.2) | 41.5 (42.4) |
| 4 to 6, 07:47 to 08:02 | the GPU busy: `kbench step 2000 4 N` beside it, to the job's end | 65.0 to 65.9 (62.9 to 63.6) | 42.0 to 42.5 (43.3 to 44.3) |
| 7, 08:03 | nothing, just after the GPU's | 66.8 (66.2) | 41.3 (41.7) |

The processors' "% Processor Performance" stayed at 108 to 113 (about 4.6 GHz) in every job. What
else ran: the Claude Code client 7 to 18 CPU seconds a job of 3 minutes (4 to 10% of a core), Task
Manager 6 to 12 s, the board's RGB tool 3.5 to 5.5 s; nothing else above 3 s. With the GPU busy
the CPU loses about 2% (the step's submitting thread takes a core), and gets it back at once
after. So reading at the bus's rate for half an hour, with the GPU busy beside it for 15 minutes,
does not slow the RAM: heat from that load, the guess of DDR5 refreshing twice as often above 85
°C included, did not show. The temperatures themselves were not read: HWiNFO64 (8.54) asks for an
administrator at its start (its manifest says requireAdministrator), and this PC has no thermal zone
counters for `typeperf`.

**The drive's reads take their bytes out of the same rate.** `ssdprobe $MFLASH --ram-gb 2 --secs
50 raw8` (8 reads in flight, 5.2 to 6.0 GB/s into RAM) started 50 s into a `kbench drift`:

| kbench drift's threads | drive idle: read, kernel | drive at 5.2 to 6.0 GB/s: read, kernel |
|---|---|---|
| 16, a core each first | 66.6 GB/s, 41.5 us | 61.2 to 61.6 GB/s, 44.8 to 45.0 us |
| 8, a core each (the drive's threads on the cores' second threads) | 66.9 GB/s, 41.4 us | 62.1 GB/s, 44.2 us |

The CPU loses about 4.8 GB/s for the drive's 5.3 to 6 and gets it back when the drive stops,
with the same loss on 8 threads as on 16: the bus, not the processors. An expert costs 7 to 8% more
while the drive reads at its rate.

**And the drive reads at its rate while the engine writes.** `$E run $MFLASH $WARMQ
$C/qwen-engine/code.bin --tokens 600 --ctx 32768 --no-wait 0 --head MTP` with the adapter
(`KEYHOLE_TIMES=1`), `typeperf "\PhysicalDisk(_Total)\Disk Read Bytes/sec"` every second beside it:
the drive read 4.0 to 6.0 GB/s (5.0 on average) through the whole reply, the experts it read behind
the tokens (the never-waiting mode's reads of what the router wanted and RAM lacked, 44.3 picks a
token), and the CPU took 45.2 us an expert. The same with `--wanted 0` (nothing read behind the
token): the drive went quiet 7 s into the reply (0.1 to 0.5 GB/s after), 43.2 us an expert, 65.6
tok/s against 62.4, but 66.6 picks a token wanted and not held against 44.3 (one pair, not
alternated; `--wanted 0` is a diagnosis, not a setting). So the drive's reads behind the token
explain most of the engine's 45 us against kbench's 41.5 on an idle drive. Whether they also made
the session's step is likely but not shown: its log does not count the drive's bytes a reply.
What points that way, over the replies of 3,000 tokens or more: those after the step stood in for
5.1% of their picks against 4.0% before (by tokens), and the CPU waited 2.28 ms a pass for reads
against 1.73 (by passes).

**The rate of the day.** The same layout read 66.3 to 66.9 GB/s (41.3 to 41.7 us an expert) all
through 2026-12-04, against 60.4 to 62.9 on 2026-11-26 (`c1-ram.txt`, 16 threads a core each: 60.4)
and 61 to 63 on 2026-11-30. What changed between is not known (the BIOS's settings were not read).

### Built: the leavers come back from VRAM

- **The GPU's part** (`trade`): before each incoming expert's copy into its slot, the leaver's
  bytes, as VRAM holds them, are copied from that slot into memory in RAM that the CPU reads
  (`Back`: 16 experts' room, 44 MB, `Gpu::host` with the CPU's cache), in the same submission,
  and an event follows the last copy of the call.
- **The store's part** (`Store::prefetch_from`): at the next run, where the leavers' reads were
  asked for, each takes the slot its read would have taken, counted as that read ahead would
  be, and is held and on its way from then on; its bytes come from that memory instead of the
  file, once the event says they are there. RAM after the same calls is what it was, slot by
  slot.
- **The CPU's part** (`cpu_part`, `Store::copy_some`): while it waits for a layer's picks, the CPU
  puts the leavers into their places, 8,192 blocks at a time (147 KB, a few us), back in the
  file's layout (`mxfp4::join_streamed`, the inverse of `split`, with a test), with stores that
  bypass the caches. Whatever needs a leaver before that (a pick, a slot that makes room,
  `restore`) puts it in place first; `trade` puts the last ones in place before the memory takes
  the next.
- The gates' hashes stay because nothing a kernel or the CPU computes changes: the same experts
  in the same places with the same bytes. The written text is the same in every pair below
  (one distinct list of the 200 tokens in each job; the session's 15 messages the same).

**What it gives** (the arms in turn in one job each, the same tokens in every arm; ms a token on
the CPU's clock):

| the code reply, 200 tokens | 32,768: without | with | 131,072: without | with |
|---|---|---|---|---|
| written, tok/s | 39.79 (a1), 37.49 (a2) | 42.94, 41.36 (a2) | 37.08, 36.92 (a3) | 39.86 (a3) |
| a token, ms | 24.72, 25.99 | 22.81, 23.67 | 26.49, 26.61 | 24.57 |
| waiting for reads | 3.00, 3.97 | 1.16, 1.46 | 4.24, 4.35 | 2.48 |
| the rows | 0.83, 1.04 | 0.44, 0.54 | 1.03, 0.98 | 0.53 |
| the experts that are there (us an expert) | 6.80 (44.9), 6.82 (45.0) | 6.72 (44.3), 7.13 (45.4) | 7.13 (45.3), 7.16 (45.3) | 7.10 (45.6) |
| of the idle until the picks, putting the leavers in place | | 1.43, 1.43 | | 1.51 |
| on the GPU's clock: idle until the CPU's sums | 9.93, 11.14 | 7.62, 8.49 | 11.70, 11.83 | 9.46 |

| the scripted session (8 requests, the same 15 messages in each pair) | without | with |
|---|---|---|
| 32,768 (3,538 experts in VRAM at both loads): written, tok/s; reply by reply | 30.9; 27.2, 27.0, 32.2, 28.6, 32.6, 32.3, 32.0, 36.4 | 33.6; 29.1, 31.1, 35.1, 31.1, 36.1, 35.3, 34.6, 38.1 |
| a token over replies 1 to 7, ms; waiting for reads; the rows | 32.47; 7.22; 1.16 | 29.65; 4.58; 0.78 |
| the prompts read, s | 54.3 | 53.4 |

At 131,072, as the launchers run it, the two loads held 3,438 and 3,411 experts, so the texts
parted at the fourth reply (`s2-*`, 10 of 15 messages the same): the first three replies, the same
534 tokens, were written at 26.5 tok/s without and 28.6 with; the engine's line over replies 1 to 7,
on texts that differ from the fourth on, 37.85 ms a token for 35.53, waiting for reads 10.15 for
8.06. **Not to be trusted:** the same session with the hot set pinned at 9 GB (`s3-*`, the same 15
messages both ways) gave 25.3 tok/s without and 28.3 with, but the run without lay wholly in the
half hour when a download of 76 GB wrote to the drive at some 45 MB/s, and the run with mostly
before it; it was not repeated.

```
bash $MAIN/rig.sh tokens 170 bash results/cache/tokens/ab.sh results/cache/tokens/a2 200 32768 X=1 KEYHOLE_BACK=0 X=1
bash $MAIN/rig.sh tokens 170 bash results/cache/tokens/ab.sh results/cache/tokens/a3 200 131072 KEYHOLE_BACK=0 X=1 KEYHOLE_BACK=0
[KEYHOLE_BACK=0] KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 WHO=tokens bash lab/session.sh qwen session results/cache/tokens/s1-[off|on]
[KEYHOLE_BACK=0] KEYHOLE_TIMES=1 KEYHOLE_TURNS=1 bash $MAIN/rig.sh tokens 170 $PYCPU -I lab/session.py session $E results/cache/tokens/s2-[off|on] $MFLASH $WARMQ --ctx 131072 --ram-gb 24 --no-wait 0 [--vram-gb 9: s3-*]
```

- **The runs without vary with the drive** (3.0 to 4.4 ms of waits for the same tokens); with
  the leavers off it, a token waits 1.2 to 2.5 ms. The other parts stay within 0.4 ms.
- **What it costs**: 44 MB of RAM mapped for the copies; 22 MB a token over PCIe from VRAM,
  behind the output (the GPU's clock shows no part longer: the output 1.24 ms, the layers up to
  their picks 9.97); 1.4 to 1.6 ms a token of the CPU's main thread inside its wait for the
  picks, which did not grow (7.36 to 7.75 ms with, 7.15 to 7.40 without).
- **Tried on the way and replaced: the join with ordinary stores** (`a1`): the code reply wrote
  41.40 tok/s for 39.79, but the CPU's experts took 47.2 us an expert for 44.9, and encoding 4.72
  ms for 4.37: the joined lines went to memory, and out of the main thread's caches, while the
  next layers computed. With stores that bypass the caches, 44.3 and 4.40 (`a2`'s first run).

**The gates** (`g1.txt`, `g2.txt`): `verify --vram-gb 9 --still` f6619eb5c28cdb77 (3,255 experts in
VRAM, all 2,208 picks, KL 1.3e-9); with moves 17824bbef4fa73ec, 88 moved and 86 of them taken back
from VRAM's copies, so exact mode's CPU computed those experts later from the copied bytes, with
the same hash; the budget of 8 0887f49479e0968f, all 2,352 picks; `back --at 40` 2ccb92608d152a86,
the same bits at 9 of 9 rows; `servecheck` 27 of 27; `cargo test` 124 passed (the join's test
among them).

### The mixers in one kernel

A mixer was four dispatches: the down product into c; LOWRANK, a = silu(c / 4) and w_s; the up product
into g (4 x 2,048 rows of 256 here); COMBINE, h = (1/4) Σ_s n_s σ(g_s). `k::mixer_up` takes the up
product's four rows of an element, one in each stream (PERIOD = D, four rows a workgroup), reads its
input as LOWRANK makes it straight from c, halves each row's sums as the products do, and writes h as
COMBINE does; the workgroup of element 0 writes w_s. A batch's piece (more than 8 positions) keeps the
three kernels (`Job::long`): it reads the up product's weights once for all its positions.

Bits (`kbench rewrites mixer`): every word of h and w_s the three kernels', runs of 1 to 8 positions, at
Qwen4-35B-A3B's shapes and Flash-Next's, in Q8_0, IQ4_NL and the head's Q4_0, with the inject rows and
without. COMBINE's add is written as one `fma` (the driver fused it so: the same words either way). Of
two positions a workgroup the kernel gave the same bits, of four 471 to 10,166 words other than theirs.

kbench, ms up to the picks, pairs in alternation:

| run | three kernels | one, a workgroup a position (kept) | one, two positions a workgroup |
|---|---|---|---|
| 1 | 6.62, 6.65 | 6.46, 6.50 | |
| 2 | 7.07, 7.10 | 6.97, 7.01 | 7.02, 7.15 |
| 4 | 8.57, 8.59 | 8.49, 8.49 | 8.61, 8.61 |

### How the driver compiles a kernel (`kbench isa`)

`kbench isa NAME [CONSTANT=VALUE ...]` writes the kernel to SPIR-V through naga as wgpu-hal does for the
engine (bounds checks off, workgroup memory zeroed by the driver, the constants applied), makes a compute
pipeline on a device of its own with VK_AMD_shader_info, and prints the driver's disassembly (the
registers and scratch it uses on stderr). What it showed:

- **DELTA** (`kbench isa delta KEYS=16 VALUES=32 EPS=1e-6 SCALE=0.08838834764831845 ROW=12352
  COPIES=1`): Sᵀk̂ is kv = fma(decay S, k̂, kv), row after row, eight rows a round; the second walk's row
  is fma(k̂ (v − kv), β, decay S): δ is never formed, β is taken out of the product and fused with the
  add; Sᵀq̂ is o = fma(S, q̂, o), row after row; the output ((o γ) r) σ(z), not (o r) γ as written. The
  earlier search (24 forms) wrote the row with δ formed, which no form of the row can round alike.
- **AFTER_MOE and AFTER_MIXER** at width 2,048: the walk of five elements runs once, and the squares
  start from the second element's: e₁², then fma(e₀, e₀, ·), then e₂ to e₇ in order; at 2,560 the walk
  runs twice and the squares go in order from the first. The norm is (r x) γ.

### Built: the write-backs asked for at once (`k::after_moe_at`, `k::after_mixer_at`)

A thread's elements (8 at Qwen4-35B-A3B's width, 10 at Flash-Next's) and their γ are asked for at the
start, where the kernels asked for five, then one at a time, then again for the norm after the fold. x
is written as before (fma(fma(σ(g), f, p + c), w, x); fma(y, w, x)), the squares as the driver adds
them (`squares_order`), each n as (x scale) γ. Written so with γ asked for before the fold, the driver
made the norm (x γ) scale, and a third of n's words moved; a select on a condition no workgroup fails did
not stop it (the driver saw through it); a second use of each x scale, in a least of them all that guards
a store no different from the first, did. `kbench rewrites writes`: every word of x and n the same at
widths 2,048 and 2,560, runs of 1, 3 and 8, the first layer and the others. Other widths keep the
kernels as they were. kbench, the layers up to their picks, ms (`KBENCH_WRITE=main`: as before):

| run | as before | asked for at once |
|---|---|---|
| 1 | 6.50, 6.47 | 6.36, 6.34 |
| 2 | 6.94, 6.94 | 6.84, 6.81 |
| 3 | 7.89, 7.90 | 7.47, 7.83 |

The same logits each way (`kbench engine`'s hashes).

### The fifteenth pass: the router's picks, and what was priced after the fourteenth

Qwen4-35B-A3B's 4-bit-experts word with its head, as in the fourteenth pass. The fourteenth pass priced
four things: the router's picks (0.251 ms of a step, a bitonic sort of all 256 places in 36 rounds), the
router's bf16 product (0.279 in the step against a floor of 0.078), a step's delta rule (0.571 against
0.344 with its state's reads cut out), and the moves' packer (0.17 to 0.18 ms a pass waited for). One is
built with every bit kept; the others are measured or priced again below. No control was run.

**In short:**
- **The router's picks find the best USED by ranks and merges** (`k::pick`): each expert's rank in
  its block of 16, the best USED of each block, then the lists merged two at a time (4 rounds for 256
  experts, 5 for 512). All places are put in order only where the held must be found further down
  (never waiting, one of the best not held). The same picks, weights and Routed (`kbench rewrites
  picks`); a step's picks 0.246 and 0.252 ms in the step to 0.181 and 0.191.
- **A step's delta rule with a head's columns among four workgroups** gave nothing even before its
  norm's own dispatch: 0.572 and 0.576 ms in the step for 0.562 and 0.586. Not built.
- **The engine**, the fourteenth pass's build against this one, the same tokens and the same experts in
  VRAM: the layers up to their picks 0.04 to 0.08 ms a pass less; `chat.bin` 116.47 tok/s to 117.31, the
  code prompt 135.14 to 137.03 and 137.11, each pair inside the spread of a run.
- **The scripted Claude Code session** on the final code, once: 1,018 tokens written at 148.2 tok/s, the
  session 14.1 s (reading 7.2, writing 6.9).

### The router's picks (`k::pick`)

The picks need the USED best in order (rule 0 with all of them held, always so in exact mode; the
wanted of rules 1 and 2; the heaviest waited for). Only rule 0 with one of them not held walks further
down the order, for the best of the held. So the kernel now finds the USED best first: each expert's rank
in its block of 16 (an expert comes before another with a higher logit, or the same and a lower number,
as in the sort), the USED best of each block in order, then pairs of lists merged, each kept expert's
place in the merged list its place in its own and the number of the other list's before it, until one
list is left; about 7 barriers where the sort of all places took 36. Where rule 0 finds one of the best
not held, the bitonic sort of all SIZE places runs as before (behind `workgroupUniformLoad`), its first
USED the same. `kbench rewrites picks`: every word of picked and Routed the same as main fdc1dd6's kernel
(kept verbatim as kbench's pick_fdc1dd6.wgsl) and the two before it, 8 of 256 and 10 of 512, exact and
under masks with each stand-in rule, some logits equal.

kbench (`KBENCH_PICK=fdc1dd6`: as before), ms for the 40 picks of a step: timestamped 0.560 and 0.564 to
0.432 and 0.432; alone 0.242 to 0.180; in the step (`kinds`) 0.246 and 0.252 to 0.181 and 0.191. The
layers up to their picks (`engine 10300 N 30`): a step 6.40 and 6.38 to 6.47 and 6.41, a run of 3 7.72
and 7.67 to 7.70 and 7.59: what the picks gain is inside that spread.

### Why the constant array was slow (`kbench isa`)

The VRAM experts' gate and up (`experts_in`, 2,048 by 512 in IQ4_NL, eight steps of a thread's walk
asked for at once): the driver made each `NL[code]` a `global_load_b32` from the shader's own memory
(`s_getpc_b64` then a load at an offset): 128 of a thread's 176 vector loads, beside 32 of codes and
scales and 16 of x. Loads from memory are counted together and come back in order (`s_waitcnt
vmcnt`), so a level's load waited for every weight asked for before it, and the waits came between
the weights' loads and the adds. With the table in workgroup memory, written by the first thread
before anything else, the levels are `ds_load_b32` on the other counter (`lgkmcnt`): the kernel asks
for all 27 of its weights' and inputs' loads first (87 VGPRs for 104). The same levels, so the same
bits: `kbench rewrites nl`, every word of act and mix at 2,048 by 512 and 2,560 by 640, in IQ4_NL and
the head's Q4_0.

A level computed from its code instead of looked up (the nearest whole number to a polynomial of
degree 4 in the code, exact for all 16; or the code less 8, wrong numbers, to time it) left the driver
asking for the weights a few at a time (56 to 59 VGPRs, 54 waits), and the kernel was no faster.

kbench, the shared and VRAM experts, ms (`engine 10300 N 20`):

| levels | a step | a run of 2 | a run of 4 |
|---|---|---|---|
| constant array | 2.22, 2.23; 2.28, 2.27 | 2.62, 2.62 | 3.63, 3.71; 3.65, 3.69 |
| table, the first thread writes it (kept) | 2.01, 2.04 | | 3.12, 3.13 |
| table, 16 threads write it | 2.02, 2.04; 2.05, 2.02 | 2.37, 2.38 | 3.02, 3.01; 3.08, 3.01 |
| polynomial | 2.33, 2.37 | 2.98, 2.97 | 4.32, 4.35 |
| the code less 8 (wrong numbers) | 2.24, 2.26 | 2.64, 2.62 | 3.58, 3.54 |

At Flash-Next's shapes the same table took its shared and VRAM experts from 2.97 and 2.93 ms to 2.83
and 2.86 a step, from 3.69 and 3.69 to 3.37 and 3.18 a run of 2. In Flash-Next's step products (its
mixers are IQ4_NL) it changed nothing up to the picks (10.32 and 10.23 ms for 10.33 and 10.48): the
products keep the constant array. The batch's experts by expert are untouched; a piece of fewer than
512 positions computes its VRAM experts with the step's kernels, and so takes the table too.

### The attention by class (`k::attend_class`, `k::attend_join`)

ATTEND takes a workgroup of 256 threads a head and position: thread `lane` adds, for dims `lane % 64`, the
values of the positions `lane / 64`, `lane / 64 + 4`, ... of each chunk of 256 the query reads, in order,
eight values asked for at once; then the four classes are added by a tree (0 and 2, 1 and 3, then the two),
divided by the exponentials' sum and gated. 16 workgroups a step at this model's shapes, each reading its key
head's 2 MB of values (32-bit) or 1 MB (16-bit) through its one compute unit.

`attend_class` takes a workgroup of 64 threads a head, class and position (64 a step): each workgroup reads
the head's scores (ATT_SCORES's, as ATTEND does for a step and a short run) into workgroup memory, takes
their maximum (exact in any order) and the 256 lanes' sums of exponentials, each lane's as ATTEND's thread
adds them, then FOLD's tree; its thread `d` adds the values of its class as ATTEND's thread `64 r + d` does,
32 asked for at once. `attend_join` adds a head's four classes by ATTEND's tree, each step through workgroup
memory, and divides and gates as ATTEND does.

The machine code shows why each step of that tree goes through workgroup memory (`kbench isa attend_join`):
written as `(p0 + p2) + (p1 + p3)` in registers, the driver added `((p2 + p0) + p1) + p3`, and 28% of the
output's words differed. It also showed that ATTEND's tail computes `s · 1 / (sum · (1 + e^-gate))`, one
reciprocal, which `attend_join` compiles alike.

`kbench kinds 10300`, the attention's kernels in the step (ten layers), ms:

| | ATT_SCORES | the rest | sum |
|---|---|---|---|
| ATTEND | 0.202, 0.204 | 0.298, 0.312 | 0.500, 0.516 |
| by class, 16 values asked for at once | 0.168, 0.188 | 0.252 + 0.022, 0.241 + 0.014 | 0.442, 0.443 |
| by class, 32 at once (kept) | 0.165, 0.168 | 0.198 + 0.016, 0.202 + 0.012 | 0.379, 0.382 |

**Bits** (`kbench rewrites class`): every word of ATTEND's output at 16 and 24 query heads over 2 key heads,
keys and values in 32 and 16 bits, runs of 1, 2, 3, 4 and 8 positions at 100 (dense), 1,990 to 2,047 (across
the budget's edge), 8,000, 9,100, 10,300 and 10,391 (sparse): 36 of 36.

### The delta rule's relay with a run's norms and inputs outside its walk

`k::delta_relay_each` (the nineteenth pass's relay) takes, for each position of a run in turn, q's norm,
then k's, each by DELTA's tree over the first group's 128 threads (8 barriers each), reads the position's
q, k, v and gates from memory, relays Sᵀk̂ down the four groups, updates, relays Sᵀq̂, writes the copy of
the state, then the output's norm (8 more barriers): 37 barriers and a round trip to memory a position.
The kept form takes the run four positions at a time: every group of 128 threads takes a norm of its own in
a part of workgroup memory of its own (a step's q̂ and k̂ side by side; a run of 4's eight norms in two
rounds), the positions' v, β and decay are read and computed once, then the walk does the relays and the
update alone, each output's Sᵀq̂ kept in workgroup memory, and then the outputs' norms a group a position.
Every statement is the one it was, on the same values.

`kbench engine 10300 N 15`, ms up to the picks, the kept form and the relay a position at a time
(`KEYHOLE_HOIST=0`) in turn:

| run | a position at a time (`KEYHOLE_HOIST=0`) | kept |
|---|---|---|
| 1 | 6.47, 6.56 | 6.61, 6.45 |
| 2 | 7.32, 7.17 | 7.18, 7.08 |
| 3 | 8.29, 8.41 | 8.15, 8.26 |
| 4 | 8.56, 8.47 | 8.41, 8.45 |

Runs of 2 to 4 gain 0.05 to 0.14 ms; a step, inside the runs' spread. An earlier job: a step 6.44 for 6.59, a
run of 2 7.14 for 7.27, a run of 4 8.55 for 8.60.

**Bits** (`kbench rewrites delta`): every word of the output and of every copy of the state the same as
DELTA's, for the kept relay of 2, 4 and 8 threads a column, runs of 1, 2, 3, 5, 8, 9, 64 and 300 positions,
one copy of the state and eight from copy 3.

### Not done, not checked (the twentieth pass)

- The kbench pairs of the relay are a few runs each; a run of `kbench engine` moves by 0.1 to 0.3 ms from
  one invocation to the next.
- Flash-Next's speed was not timed (its delta rule takes the kept relay; its mixers' down products have
  324 rows and keep their walk; its gates: `f6619eb5c28cdb77` a token at a time and with `--batch 46`).
- Runs of 7 and 8 (a prompt's last short piece) take the product asking ahead in its kernel of 4 and were
  not timed.

### The forms of the hand-off into RAM

At the word's load, us a layer of a run of one position, the layers where the CPU computes no expert (25.6 a
run) and one (9.6 a run); and ms a pass of one position on the GPU's clock. Each line is one run; the lines
of one job are together, the copies in each:

| form | up to the picks | the GPU's experts | the way there | a pass: up to the picks; experts; idle | written, tok/s |
|---|---|---|---|---|---|
| the copies, as before | 146.1, 145.7 | 50.7, 47.3 | 1.3, 1.5 | 5.84; 1.95; 0.56 | 115.02 |
| every h′ by the picks' kernel, cached memory | 145.5, 144.8 | 49.6, 46.2 | 4.8, 4.8 | 5.81; 1.91; 0.62 | 114.78 |
| every h′ by the picks' kernel, uncached memory | 151.4, 150.8 | 45.3, 42.0 | 0.7, 0.9 | 6.05; 1.74; 0.59 | 115.26 |
| the copies, as before | 146.3, 145.7 | 50.7, 47.3 | 1.5, 1.6 | 5.84; 1.95; 0.66 | 114.17 |
| every h′ by hc_ffn_up's kernel, uncached memory | 153.5, 152.9 | 45.7, 42.2 | 0.6, 0.7 | 6.13; 1.75; 0.63 | 111.91 |
| every h′ by hc_ffn_up's kernel, cached memory | 144.9, 144.2 | 50.0, 46.5 | 4.9, 5.0 | 5.78; 1.92; 0.54 | 116.58 |
| the copies, as before | 146.2, 145.7 | 50.7, 47.2 | 1.1, 1.3 | 5.84; 1.95; 0.59 | 114.84 |
| h′ where the CPU needs it, uncached memory | 148.5, 150.7 | 45.3, 41.9 | 0.6, 0.6 | 5.97; 1.74; 0.63 | 115.42 |
| h′ where the CPU needs it, cached memory (kept) | 144.7, 145.1 | 49.2, 46.2 | 4.4, 4.8 | 5.79; 1.90; 0.55 | 116.40 |

The copies sat in the layers up to the picks, and their barrier to the CPU wrote the card's cache back. In
uncached memory that barrier is short (the GPU's experts 5 us a layer shorter), but the kernel that writes
waits for its writes over the link: 2.3 us a layer for the picks alone, 5 with h′, 7 when hc_ffn_up's 2,048
workgroups each wrote a word of it. In cached memory the kernels write as fast as into VRAM, and the barrier
writes the card's cache back, which the CPU waits for (the way there 3 to 3.5 us longer) while the GPU goes on.
At a full context's load, where the CPU's experts set more of a pass, uncached memory lost as well (both with
the second change, one job): 95.10 tok/s written, a pass of one position 12.2 ms (5.90; 1.51; 2.43), against
97.06 and 11.8 ms (5.69; 1.68; 2.16) with cached memory. There the kept form against the copies (both with the
second change, the copies first and last in one job) wrote 95.45 tok/s against 94.91 and 96.49, a pass of one
position 12.0 ms against 12.1 and 11.9: inside the spread. Its gain is at the word's load, where the GPU sets
the pass.

### The CPU's sum into VRAM

With the first change in place, this build and `KEYHOLE_JOIN=0` in turn, one job a load: ms a pass of one
position (up to the picks; experts; the GPU idle until the CPU's sums), and us a layer of a run of one
position where the CPU computes no expert (the GPU idle) and one (the CPU's part, the GPU idle):

| load | this build | `KEYHOLE_JOIN=0` |
|---|---|---|
| the word's: a pass of one position | 10.3 (5.78; 1.91; 0.56) | 10.3 (5.79; 1.90; 0.59) |
| the word's: no expert; one | 3.5; 47.8, 15.0 | 5.1; 48.3, 14.2 |
| the word's: written, tok/s | 116.57 | 115.70 |
| a full context's: a pass of one position | 11.8 (5.69; 1.68; 2.16) | 12.1 (5.69; 1.68; 2.35) |
| a full context's: a pass of two | 16.8 (6.28; 2.15; 4.32) | 17.0 (6.28; 2.14; 4.53) |
| a full context's: no expert; one | 8.4; 44.7, 10.6 | 9.0; 50.0, 15.8 |
| a full context's: written, tok/s | 97.06 | 95.64 |

This build ran before `KEYHOLE_JOIN=0` in both jobs. The CPU writes 8 KB a position through the BAR where it
wrote them into RAM; the GPU no longer copies them in before the next layer's first kernel, which reads them in
VRAM. At the full context's load the CPU's part of a layer with one expert was 44.7 us against 50.0, its
experts 41.0 against 46.1; why was not looked into.

### The fetches

Read cold, a product of a megabyte or two spends more on its first loads than on its bytes; read beside a kernel
that waits (the write-backs, the indexer's choice, the attention's classes, the delta rule's walks), the bytes come
while the memory would idle. Each fetch must end before the kernel beside it does: the barrier before the next kernel
waits for all that runs.

`kbench engine 10300 1 15`, ms of a step's layers up to their picks and of its shared and VRAM experts; the lines
of a block are one job, in turn, 16 workgroups a fetch unless the line says otherwise:

| fetches beside the kernels that wait | up to the picks | shared and VRAM experts |
|---|---|---|
| none (two passes a layer) | 5.87, 5.87 | 1.89 |
| the linear layers' output product, 4 MiB beside the delta rule, 48 workgroups | 5.95, 5.93 | 1.90 |
| the same, 6 MiB | 5.94, 5.93 | 1.90 |
| 4 beside the delta rule, 3 beside the indexer's choice, 4 beside the attention's scores, 6 beside the classes, 48 workgroups | 6.01, 6.00 | 1.90 |
| none | 5.88, 5.88 | 1.89 |
| 2 MiB beside the delta rule, 48 workgroups; 16 | 5.92, 5.94; 5.88, 5.88 | 1.89 |
| 4 MiB beside the delta rule | 5.84, 5.85 | 1.90 |
| 2 MiB beside the indexer's choice | 5.82, 5.84 | 1.88, 1.89 |
| 3 MiB beside the attention's classes | 5.83, 5.84 | 1.89 |
| none | 5.88, 5.86 | 1.89 |
| the router's 1 MB beside the delta rule and the attention's classes | 5.79, 5.79 | 1.88 |
| the router's beside the write-back after the token mixer (kept) | 5.79, 5.78 | 1.88 |
| hc_ffn_down's, hc_ffn_up's and the router's (5.5 MiB) beside the delta rule and the classes | 5.97, 5.94 | 1.88, 1.87 |
| none | 5.89, 5.85 | 1.90, 1.88 |
| the router's beside the write-back | 5.81, 5.80 | 1.89 |
| and the indexer's projections beside the attention mixer's down product (kept) | 5.77, 5.76 | 1.89 |
| and instead beside the mixer's up product | 5.76, 5.76 | 1.89 |
| and the next layer's hc_attn_down (2.2 MiB) beside the VRAM experts' gate and up | 5.74, 5.73 | 2.01, 2.01 |
| and its hc_attn_up too (4.4 MiB) | 5.60, 5.60 | 2.18, 2.18 |
| the router's and the indexer's, one pass a layer (the first engine build) | 5.72, 5.73 | 1.88 |
| and 4 MiB of the output product beside the delta rule | 5.69, 5.71 | 1.89 |
| and 4 beside the attention's classes | 5.68, 5.69 | 1.88 |
| and 2 beside the indexer's choice, 4 beside the classes | 5.66, 5.65 | 1.88, 1.89 |
| and 4 beside the delta rule, 2 beside the choice, 4 beside the classes (kept) | 5.62, 5.62 | 1.89 |
| the router's and the indexer's, and 1 MiB beside the convolution | 5.71, 5.73 | 1.88, 1.89 |
| none (two passes) | 5.88, 5.89 | 1.89 |

- **More bytes, or more workgroups, cost more than the cache gives back.** A fetch of 48 workgroups beside the delta
  rule slowed the step where one of 16 sped it; the router's 2, 3 and 5.5 MiB beside the write-back (taking the
  shared expert's first bytes with it) took the layers up to their picks to 5.80, 5.88 and 5.97 ms for 5.75 with
  the router's alone, the shared expert's products 0.05 to 0.10 ms shorter. The shared expert's gate and up, 2 or 4.4
  MiB beside the delta rule and the classes: 5.85 and 5.94 for 5.75, the experts 1.78 and 1.80 for 1.88.
- **The next layer's mixer beside the VRAM experts** moved the time from one column to the other: 0.07 and 0.21 ms
  off the layers up to their picks, 0.12 and 0.29 onto the experts. In the engine a layer whose CPU part outlasts the
  GPU's experts would hide them, but the commands are made before the picks say which layers those are; the cache
  warm-up reads in that wait and stops when the CPU is done (`KEYHOLE_WARM`).
- **The delta rule's state** (2 MiB, the copy a step reads) beside the convolution: 5.74 and 5.73 for 5.73 and 5.71
  without it. What the delta rule waits for is its walks, not its state's reads (the nineteenth pass).
- **Flash-Next's shapes**, a step: 9.93 and 9.94 ms as before; the router's and the indexer's fetches with one pass
  9.94 and 9.94; all five 9.86 and 9.86. Its router (2.6 MB) and indexer (3.3 MB) are larger, and gain nothing.

### One pass a layer

`kbench engine 10300 1 15`, ms up to the picks, the mixer and the rest in two passes and in one, in turn, three
pairs in one job: 5.85, 5.86, 5.88 against 5.84, 5.84, 5.84; with the router's and the indexer's fetches 5.75,
5.78, 5.77 against 5.73, 5.73, 5.75. In the engine, `KEYHOLE_ONE_PASS=0` on this build took a pass of one position's
layers up to their picks to 5.49 ms for 5.44 and 5.45 (the job below).

### Not done, not checked (the twenty-first pass)

- The fetches' places and sizes were chosen by kbench at one position (10,300) and the 4-bit-experts file's shapes;
  the 8-bit file, unsloth's files and Flash-Next take the same fetches, and their speed was not timed (their gates
  ran). The head's draft step has none.
- A checking run in halves (`KEYHOLE_HALVES`) takes the fetches in both halves, each half's on the same sink; not
  timed.
- A served session, and never waiting (`--no-wait 0`), were not run on this build.
- Whether a fetch's bytes stay in the card's cache or in its L2 was not looked at; only the products' times were.

### A short run's VRAM experts on real routing

`kbench kqruns`: the experts of layers 16 to 23 in VRAM, a run's window in each layer in turn, so that a window's experts
were last read some 200 MB of other experts before, as in a pass; the picks of consecutive tokens of the warm-up at each
layer. us a layer on the GPU's clock (the median of 9 rounds); "each expert once" computes only each expert's first pair
(wrong numbers, the bound of reading each expert once); "at random" the first position's picks and the others' at random
(few repeats):

| run | pairs (experts) a layer | as built: gate and up, down | positions together | each expert once | at random |
|---|---|---|---|---|---|
| 1 | 8 (8) | 24.6, 11.6 | 24.6, 11.6 | | |
| 2 | 16 (11.8) | 39.5, 19.2 | **34.4**, 19.2 | 35.7, 15.6 | 44.1, 21.2 |
| 3 | 24 (14.8) | 51.5, 28.0 | **41.6**, 28.3 | 43.6, 20.4 | 59.9, 31.1 |
| 4 | 32 (17.3) | 62.6, 36.6 | **50.7**, 37.3 | 49.8, 24.9 | 75.0, 39.3 |

Gate and up as built read an expert's rows once a position: a block of rows' workgroups of a position's eight picks, then
the next position's, so that a second position's reads of an expert come some 4,000 workgroups after the first's. With the
positions together the second reads come with the first and the card serves them once. As built a repeated pair already
cost less than a new expert (62.6 us for 17.3 experts and 14.7 repeats, against 75.0 for 30.4 experts at random); together
the repeats cost next to nothing (50.7 against the bound's 49.8). Down does
not gain (36.6 to 37.3): its workgroups, which take two rows of every pick of a position, do not wait on the expert's
bytes. With every expert's rows read from the card's cache (the same layer's windows one after another, an earlier job),
a run of four's gate and up took 37.4 as built and 35.5 together: the gain is in the reads from VRAM.

**Bits.** kqruns compares every word of every window's sums by the two grids (`the same bits` for runs of 1 to 4); the
engine's gates below with runs of 2, 3, 4 and 8.

### A K-quant product of short rows by eight threads a row

`engine timing` of UD-IQ4_XS (a step at position 3,000, each kind of kernel alone): the Q6_K products of 8,192 rows of 256
weights (hc_attn_up and hc_ffn_up, 80 a pass) at 218 GB/s, 0.63 ms a step for 0.26 of bytes at 540 GB/s; the Q5_K linear
layers' input at 453 GB/s, the output matrix at 501. `kbench kqnarrow`, the file's hc_attn_up of layer 0 in copies filling
256 MB (read cold), us a matrix, the median of 9 rounds, every form every word of the step kernel's at every position:

| run | as built | 8 threads a row x 1 row | x 2 | x 4 | 4 threads x 1 | x 2 |
|---|---|---|---|---|---|---|
| 1 | 6.52 (1x1) | **5.19** | 5.59 | 5.89 | 5.65 | 5.82 |
| 2 | 10.92 (1x1) | **5.70** | 6.39 | 6.69 | 6.39 | 6.56 |
| 3 | 10.97 (4x4) | **6.60** | 7.39 | 7.42 | 7.46 | 7.46 |
| 4 | 10.98 (4x4) | **7.13** | 8.16 | 7.91 | 8.27 | 7.38 |
| 6 | 21.13 (4x8) | **8.76** | 9.27 | 9.36 | 9.48 | 9.26 |
| 8 | 21.24 (4x8) | **10.92** | 11.11 | 12.04 | 11.46 | 11.73 |

(2 and 1 threads a row were slower still.) `step_as` lays a row's 32 thread-sums on eight threads, four each, the sums past
the row's units 0.0, and halves them in workgroup memory as 32 threads would: product's bits whatever the shape
(kquant_kernels.rs, `Shape`). The engine takes eight threads a row, one row a group, for a step and for runs of up to 8;
a prompt's pieces keep the batch's shape. UD-Q4_K_M and UD-Q5_K_M hold these matrices in Q8_0 and do not take this
change (the XL files' were not looked at).

In the engine (both with the first change, the second off and on in turn, one job, the same tokens): the layers up to their
picks 5.34 and 5.35 ms to 5.22 and 5.22 a pass of one position, 6.25 and 6.26 to 5.90 and 5.91 of two, 7.12 and 7.14 to
6.82 and 6.83 of three, 7.84 and 7.86 to 7.59 and 7.60 of four; written 216.99 and 216.72 tok/s off, 219.99 and 218.65
on.

### Runs of five to eight positions

With `--draft 8` and `KEYHOLE_DEEP=0.9` a pass checks up to eight positions. On the engine's clock (UD-IQ4_XS, the code
prompt, 600 tokens) the layers up to their picks took 7.35 ms a pass of four and 8.37 a pass of five: 1 ms for the fifth
position where each of the second to fourth took 0.6 to 0.9. `engine timing --batch N` (each kind of kernel's time) put the
step from four to five in the delta rule (runs of more than four took k::delta_runs, where runs of up to four take the
relay) and in the K-quant products (attn_qkv_gate in Q5_K, 12,288 rows by 2,048, took the kernel of 4 rows and 8 positions
for runs of five to eight). The relay walks a run four positions at a time and gives DELTA's words at five and eight
positions, one copy and eight (`kbench rewrites delta`). The K-quant products' shapes, us a matrix (`kbench kqshort
MODEL 5 4,5,6,7,8`, the same bits in every shape):

| matrix | run | 4 x 8 (as built) | 4 x 4 | 4 x 5 | 4 x 6 | 2 x 6 |
|---|---|---|---|---|---|---|
| attn_qkv_gate, Q5_K, 12,288 x 2,048 | 4 | 51.2 | **39.7** | 45.9 | 49.8 | 48.3 |
| | 5 | 53.4 | 52.0 | **48.3** | 52.3 | 50.3 |
| | 6 | 53.9 | 53.0 | 61.1 | 53.0 | **51.1** |
| | 7 | 54.5 | 53.5 | 63.4 | 76.5 | 75.8 |
| | 8 | 55.3 | 54.1 | 65.4 | 77.0 | 78.5 |
| output, Q6_K, 248,320 x 2,048 | 5 | 966.0 | 1,116.8 | 937.5 | 1,005.0 | **927.8** |
| | 6 | 979.5 | 1,128.8 | 1,147.1 | 1,011.2 | **958.3** |

So runs of five take 4 x 5 and runs of six 2 x 6 on matrices of 8,192 rows or more (kquant_kernels::run_shape); runs of
seven and eight keep 4 x 8, within 1 us of the best. The engine, one job, off (`KEYHOLE_RELAY_SHORT=0 KEYHOLE_FIVE_SIX=0`),
on, off, on, the same tokens every run, ms a pass up to the picks:

| positions (passes) | off | on | off | on |
|---|---|---|---|---|
| 4 (54) | 7.35 | 7.28 | 7.34 | 7.27 |
| 5 (15) | 8.37 | **7.96** | 8.37 | **7.98** |
| 6 (11) | 8.82 | **8.42** | 8.81 | **8.43** |
| 7 (8) | 9.54 | **9.15** | 9.57 | **9.16** |
| 8 (13) | 9.96 | **9.46** | 9.97 | **9.49** |
| written, tok/s | 199.36 | 202.45 | 201.65 | 202.31 |

The shared and VRAM experts of a pass add 0.64 to 1.2 ms a position past the fourth, where a position of two to four adds
0.6 to 0.7: their kernels are the same at every length, and a deeper pass picks more experts; not looked into further.

### Built: the recurrent state in one copy a run, and in two copies

A run wrote a copy of each linear-attention layer's state for every position it could be taken back to: 2 MB a layer a
position, 63 MB a position. Now (`KEYHOLE_REPLAY=0`: as before) a run reads the copy it starts from and writes the state
of its last position alone, into the other of two copies (k::delta_relay_once), and saves each position's k̂, v, β and
decay as its walk takes them; where a draft is refused, `take_back` calls `replay` (qwen4/replay.rs), which walks the kept
positions again from the copy the run started from, which nothing wrote over, into the other copy (k::delta_replay: the
relay's walk and update on the same values, without its outputs). So the delta rule's state is held in two copies where
it was held in one a position a pass may check, and the load gives the rest of that VRAM to the experts (layout.rs
`beside`). The two copies' ring is the quotient of `Pos.slot` by the ring of the convolution's windows, which keep a copy
a position (three rows each); k::ring moves both. On with the relay for every short run and a checking run in one piece
(`KEYHOLE_HALVES=0`, as the app starts Qwen4-35B-A3B); a run in halves moves the copies on a half at a time and keeps
today's copies.

`kbench rewrites delta`, the state in two copies as the engine holds it: runs of two, three, five and eight positions from
the second copy, the output and the last position's state in the first, the second untouched, then every number of kept
positions walked again into the first: DELTA's words. A drawn text (`--temperature 1 --top-p 0.95 --top-k 20 --seed 1`,
`--draft 8`, 74 drafts refused) was the same with the replay off and on, and with 6,294 and 6,512 experts in VRAM. The
engine, UD-IQ4_XS, `--draft 8` with `KEYHOLE_DEEP=0.9`, 600 tokens of the most likely token, off and on in one job, the same
tokens each pair:

| | off | on |
|---|---|---|
| the word's load, the code prompt: experts in VRAM | 6,297 | **6,512** |
| written, tok/s | 203.46 | **206.64** |
| a pass of four: up to the picks; the GPU idle until the CPU's sums, ms | 7.25; 0.93 | 6.96; 0.92 |
| a pass of eight | 9.47; 1.60 | 9.10; 1.02 |
| a full context's load (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`), the chat prompt: experts in VRAM | 1,972 | 1,972 |
| written, tok/s | 127.29 | **133.48** |
| a pass of four: up to the picks; idle, ms | 6.15; 12.99 | 5.95; 12.36 |

The first build (one copy a run, the state still in eight copies) was timed alone too, off, on, off, on: 191.83, 184.00,
186.89, 191.73 tok/s, the layers up to their picks 0.3 ms shorter a pass of three positions or more, and the replay,
about a state's read and write a layer, at the start of the pass after each refused one: no gain inside the spread. The
replay is sent the moment the CPU knows what a pass kept, first in `take_back`. At a full context's load without
`--vram-gb`, 5,297 experts in VRAM off and 5,514 on, but two runs off in two jobs wrote two texts at 5,297 and 5,296
experts, so their speeds (198.76 and 234.05 tok/s off, 279.46 and 283.13 on) are not of one text.

## Kernels for Q4_K and Q6_K

### One skeleton, two decode steps

**On the CPU** (`engine/src/kquants.rs`), the format is a trait, `Decode`: its block's size, the
block's 256 weights in plain Rust (`block`, the reference, which is ggml's code line for line), and
the same with AVX-512 (`head`: the block's 16 factors, d · scale and dmin · min of its sub-blocks or
d · scale of its 16 groups; `chunk::<C>`: weights 64C to 64C + 63 as four vectors of 16). Q4_K's codes
become floats by a lookup that reads the low four bits of each widened byte; Q6_K's 64 codes of a
chunk are put together as bytes (the nibbles and their two bits, less 32) and widened 16 at a time.
Written once and compiled for each format: the rows' loop with up to 8 vectors at once, each block
decoded once for all of them (`rows`); the scalar reference (`plain`); the reduction; the
checks and the dispatch on the batch's size (`many`); the threads, for a dense matrix (`matmul`) and
for an expert's three matrices (`experts_many`, the task list of `cpu.rs`'s experts). The format is
chosen once, at the top of a call, so the hot loop has no test of it.

**On the GPU** (`engine/src/kquant_kernels.rs`), the format is a WGSL text: `matrix` (vec4 of a
matrix), `struct Unit` and `unit` (what a unit of 32 weights needs: its 16 bytes of codes and its
two sub-blocks' or groups' factors), `weights` (the unit's i-th vec4 of weights, i = 0 to 7) and
`place` (the vec4 of the row's input it multiplies). Each kernel is one text that takes either:
`PRODUCT` (a dense matrix, a step's shape or a batch's, and by expert for a long batch), `EXPERTS_IN`
(gate, up and their activation for a run of positions) and `EXPERTS_OUT` (down and the weighted sum).

**What the skeleton does not take yet.** IQ4_NL, Q8_0 and MXFP4 would each be a `Decode` and a WGSL
step of 32-weight blocks; that is all a move would write. But their kernels apply a block's scale
after the block's dot product, where this skeleton multiplies decoded weights: on it their sums
would round otherwise, so a move would give the gates new hashes. They were not moved: their
kernels, packing and gates are as they were.

**Not used, and why.** The CPU has AVX512-VNNI and VBMI (`kbench kq` prints the CPU's extensions:
F, BW, DQ, VL, CD, VBMI, VBMI2, VNNI, BF16, IFMA, BITALG, VPOPCNTDQ, GFNI, VAES, VPCLMULQDQ). VNNI
multiplies 8-bit integers, which would round the activations to 8 bits, as llama.cpp does: not
lossless. VBMI's byte permutes are not needed: Q6_K's bits are put together by 16-bit shifts and
masks on 64 bytes at a time. The kernels use F, BW, F16C and FMA.

### What lies in VRAM

- **Q4_K**: as the file stores it. A block is 9 vec4: d and dmin, the 12 bytes of scales, 8 vec4 of
  codes; unit a of a block is its code vec4 1 + a.
- **Q6_K**: split by `pack`: every block's ql, qh and scales (13 vec4), then the blocks' d, eight to
  a vec4. `vram_bytes` rounds the d's up to 16 bytes; no matrix of the two files needs it.
- **An expert**: gate, up and down one after another (`Layout::new(cols, ff, packings)`: `gate`, the
  vec4 of gate and of up; `expert`, of the whole), packed by `pack_expert` and given back as the
  file stores it by `unpack_expert` (for an expert going back from VRAM to RAM).

### A step's VRAM experts

`$K kqstep $MORN35 21 experts` (`results/cache/kq35/step7.txt`): a layer's 256 experts in VRAM (453 or
522 MB, eight times the card's 64 MB cache), 32 layers' picks of 8 in a shuffled order, a run the first
16 untimed and the last 16 timed; µs a layer at the median of 21 rounds, each the best of 3. The
floor is the bytes at 540 GB/s.

| a layer's 8 picks | floor | before | after |
|---|---|---|---|
| gate and up (9.4 MB) | 17.5 | 19.8 | 19.8 (as built) |
| down, Q4_K (4.7 MB) | 8.7 | 13.0 | 12.4: every pick's slot read before the loop |
| down, Q6_K (6.9 MB) | 12.7 | 18.6 | 17.4: 8 threads a row (`experts_out_sized`) |
| both in the step's order, Q4_K down | 26.2 | 33.1 | 32.6 |
| both in the step's order, Q6_K down | 30.2 | 38.1 | 37.4 |

The shapes (`Shape`: threads a row, rows a group), every one the bits of the kernel as built:

| µs a layer | 32x1 | 32x2 | 16x1 | 16x2 | 8x1 | 8x2 | 4x1 or 4x2 |
|---|---|---|---|---|---|---|---|
| gate and up (as built 19.8) | 20.0 | 20.7 | 21.6 | 21.0 | 24.3 | 23.1 | 26.0 |
| down, Q4_K (as built 12.4) | | | 13.6 | 14.5 | 13.4 | 15.6 | 16.8 |
| down, Q6_K (as built 18.6) | | | 18.5 | 20.3 | 17.4 | 19.5 | 21.7 |

(Down at 16 rows of 4 and at 8 of 4: 15.4 and 18.7 µs with a Q4_K down, 20.9 and 22.4 with a Q6_K
one.) More threads to a unit or more units to a thread do not help gate and up: they are on the line.
What the parts of down cost, from a run of kqstep with them cut out of the kernel as it was
(`step4.txt`; the cuts, which do not give the bits, are not kept in kbench): without its halving
12.3 µs for 13.0, without loads of its input 13.9, with a quarter of its decoding and neither 10.8;
at 1 and 4 rows a workgroup 13.9 and 20.7. So down is its memory's
time, and most of it waits: 1,024 workgroups, all resident at once, each asking for a pick after the
pick before was in.

**Two things that do not keep the bits, and one that cost speed.** A thread that holds two sums of a
row (16 threads a row or fewer) must not add them in its registers: the driver's compiler folds such
an add into the fused multiply-add that made one of them, and the row's bits change (seen on every
such shape in the first run). Every sum goes through workgroup memory and is halved there. And each
thread's sums in a column of their own (`parts[(row * S + sum) * 64 + lane]`): with a row's 32 sums
side by side, four to eight groups' threads hit one bank, and the shaped kernels ran 1 to 2 µs slower.

#### On an NVIDIA card: fewer threads a row

`kbench kqstep $MUX 21 experts` on an RTX 3070 Laptop GPU (8 GB, Ampere; its reads 391 GB/s in every
shape of `kbench mem`), round 2 of a run of two (round 1 was up to 7% slower; a second run gave the same
within 3%), against the RX 7900 GRE's; µs a layer, each floor the bytes at the card's own reads:

| µs a layer, UD-IQ4_XS | RTX 3070 Laptop GPU | its floor | RX 7900 GRE | its floor |
|---|---:|---:|---:|---:|
| gate and up, as built | 88.0 | 22.8 | 27.3 | 15.7 |
| gate and up, 4x1 | 47.9 | | 46.2 | |
| down (Q4_K), as built | 41.4 | 12.0 | 12.4 | 8.3 |
| down (Q4_K), 16x1 | 30.3 | | 13.4 | |
| the 8 picks in the step's order, as built | 131.9 | 34.8 | 40.1 | 24.0 |
| the 8 picks, 4x1 and 16x1 | 79.7 | | | |

Every shape gave the bits of the kernel as built on both cards. The NVIDIA card is fastest with fewer
threads a row where this card is fastest with 32. IQ4_XS's levels in a constant array
(`KEYHOLE_XS_LEVELS=0`) took 199 µs for gate and up in every shape there, so the table in workgroup
memory stays on both. The load now takes 4 threads a row for gate and up and 16 for down on NVIDIA's
cards (`kquant_kernels::fewer_threads`; a Q6_K down of 16 units keeps its 8), and AMD's keep the
kernels as built; `kqstep` times the load's choice beside the rest. `KEYHOLE_KQ_SHAPE=0` keeps the
kernels as built on every card, and `=1` takes the shapes on every card. On the RTX 3070 Laptop GPU the
load's choice took 47.6 µs for gate and up, 30.1 for down and 77.9 for the 8 picks (as built 87.6, 40.5
and 128.4), the same bits. With `=1` on the RX 7900 GRE,
the gates of unsloth's files (CONTRIBUTING.md, "The gates") printed their hashes, all 1,840 picks the
same: UD-IQ4_XS `ccedd55e2892fec9` a token at a time, in runs of 4 and as a batch of 46; UD-Q4_K_M
`60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL
`5cf04e8ebdc5db2d` and UD-Q6_K_XL `0327825f23a1ce3d` a token at a time. Not run: a writing run on an
NVIDIA card with the shapes, the other packings' gate and up timed on one, and Ada (the RTX 4070 of
[archive/cards-history.md](archive/cards-history.md#the-engine-on-an-nvidia-card-an-rtx-4070-with-a-ryzen-7-9800x3d)).

#### By card and packing: each input read once for several rows (2026-12-17)

In the kernels above every row's threads read the row's input for themselves. `engine/src/kquant_wide.rs` has the same sums
with each input read once for `ROWS` rows that a thread computes side by side (of gate and as many of up at once); a shape is
`THREADSxROWS`, with `gN` threads a workgroup where that is not 64, and `/gather` where one thread adds up a row's 32 sums after
one barrier, not all of them by halves. `kbench kqwide MODEL [ROUNDS]` times 46
shapes beside the kernels as built and ends with the fastest pair as `KEYHOLE_KQ_SHAPE`. Gate and up, and down, of a
layer's 8 picks, read cold, µs a layer at the median of 7 rounds, UD-IQ4_XS:

| | RTX 3090, 1 position | 8 positions |
|---|---:|---:|
| gate and up, as built | 41.6 | 328.7 |
| gate and up, fewer threads (the section above) | 27.0 | 173.3 |
| gate and up, 32x4/gather | 18.4 | 100.4 |
| down, as built | 23.2 | 134.9 |
| down, fewer threads | 16.4 | 97.5 |
| down, 16x2 | 12.0 | 64.4 |

On the RX 7900 GRE the best shape differs by packing. 9 rounds on each of unsloth's files; gate and up as built, then in
32x1g32 (one read for a row of gate and the same row of up, 32 threads a workgroup):

| gate and up, µs a layer | 1 position | 8 positions |
|---|---:|---:|
| IQ4_XS | 29.1 to 21.0 | 159 to 148 |
| Q5_K | 25.8 to 26.0 | 240 to 194 |
| Q4_K | 21.6 to 22.3 | 152 to 160 |
| Q6_K | 29.2 to 30.1 | not faster |

Down in 16x2 is faster than as built or level with it in every packing there. So the load chooses by card and packing
(`kquant_wide::shape`): NVIDIA's cards take 32x4/gather and 16x2; AMD's take 32x1g32 for gate and up in IQ4_XS and Q5_K, the
kernel as built for them in Q4_K and Q6_K, and 16x2 for down; other cards keep the kernels as built. `KEYHOLE_KQ_SHAPE=0` keeps
those everywhere, `=1` takes the fewer threads of the section above, and two shapes (`32x4/gather+16x2`) name others. The load
says which it took.

A reply of 1,500 tokens written on the RX 7900 GRE (the code prompt, 32,768 positions, 14 GB for experts in RAM), the kernels
as built and the load's choice in the order A, B, B, A, the same tokens each time; tokens a second, the mean of two runs:

| File | as built | the load's choice |
|---|---:|---:|
| UD-IQ4_XS | 224.0 | 228.6 |
| UD-Q5_K_M | 197.2 | 202.0 |
| UD-Q4_K_M | 250.2 | 253.9 |

The gates of all six of unsloth's files print their hashes with the load's choice on this card and with NVIDIA's
(`KEYHOLE_KQ_SHAPE=32x4/gather+16x2`), a token at a time and in runs of 4, all 1,840 picks the same.

### A written token's kernels in shapes of their own (2026-12-18)

`engine/src/step_shapes.rs`, `engine/src/qwen4_kernels/shaped.rs` and `kquant_wide::product_for` and `mixer_up_for`: the
kernels of a step and of a short run (up to 8 positions) with their shape as a parameter, every shape the same bits as the
kernel it stands in for. A card takes its maker's set (`step_shapes::of_card`; AMD's below, none yet for another maker);
`KEYHOLE_STEP_SHAPES=0` keeps every kernel as built, and any other value is the set itself. What the shapes are:

- the Q8_0, Q4_0 and bf16 products: rows and positions a workgroup, and the steps of a thread's walk asked for before the
  first is used (`4x2a8`), or sixteen threads a row each with four words in one fetch (`4x2a2/16g128`);
- the K-quant products: kquant_wide's threads a row and rows a thread, with positions a workgroup (`16x2t4`) and the input
  in workgroup memory (`/local`);
- the mixers' up product in a K-quant with its low-rank step and its output in one kernel (`up-q6k`), and the shared
  expert's activation with its down product in one (`glu8`, `glu4`): a kernel and a barrier a mixer fewer;
- the attention's scores with several query heads a thread, each key read once for them, and its sums with several heads a
  workgroup (`scores`, `class`); the write-backs with four elements a thread (`back`); the delta rule's relay with 2 or 8
  threads a column (`delta`).

`kbench writes MODEL HEAD [ROUNDS] [only=NAMES] [all]` times each kernel as built and in some 15 to 60 shapes for runs of
1, 2, 4, 6 and 8 positions on the model's own matrices, read cold (copies that fill 160 MB), each shape checked for the
bits of the kernel as built; a fastest within 3% of the line of taking is timed again. It takes a shape where it is at least
3% faster than as built, one shape for several lengths where it is within 2% of each one's fastest, and one shape for every
length of the kernels named for no matrix. It ran on all six of unsloth's UD files and the 8-bit file, each with its head
(the Q4_0 copy, and the 8-bit file's own), 3 rounds, 42 to 48 s a file, 1,856 to 2,001 kernels, not one shape with other
bits; the set is the same rule on the times summed over the files that have each matrix (60 entries). On the RX 7900 GRE,
us a matrix as built and in the set (one file's, or the mean of those that have it):

| Kernel | Positions: as built, in the set |
|---|---|
| Q8_0, 260 x 8,192 (the mixers' down, 80 a pass) | 2: 6.9, 5.8; 4: 8.7, 7.7; 6: 9.7, 7.8; 8: 10.1, 9.6 |
| Q8_0, 2,048 x 4,096 | 2: 21.3, 18.6; 6: 25.8, 21.6; 8: 28.0, 22.9 |
| Q8_0, 9,216 x 2,048 | 2: 41.5, 39.4; 6: 58.4, 42.7; 8: 58.1, 44.7 |
| Q8_0, 12,352 x 2,048 (five files) | 6: 75.7, 55.9; 8: 80.1, 58.4 |
| Q5_K, 12,288 x 2,048 | 4: 50.3, 46.3; 6: 57.5, 51.6 |
| Q6_K, 12,288 x 2,048 | 2: 48.5, 44.0; 4: 59.1, 53.1; 6: 66.7, 55.9 |
| the output, Q6_K | 2: 853, 790; 6: 1,141, 943 |
| the output, Q8_0 (five files) | 2: 1,042, 993; 6: 1,321, 1,044; 8: 1,583, 1,099 |
| the router, bf16 257 x 2,048 | 1: 6.6, 3.4; 4: 6.8, 3.8; 8: 8.1, 4.2 |
| the indexer's product, bf16 640 x 2,048 | 1: 14.4, 6.0; 4: 14.6, 7.0; 8: 16.8, 8.0 |
| the n-gram product, bf16 10,240 x 2,048 | 1: 151.5, 76.5; 4: 145.6, 80.8; 8: 121.1, 86.0 |
| a mixer's up step, Q6_K (three kernels, one) | 1: 6.7, 5.6; 4: 9.6, 7.1; 8: 13.7, 9.7 |
| the shared expert's activation and down | 1: 4.5, 3.3; 4: 4.9, 4.5; 6: 6.3, 5.7 |
| the attention's scores, at position 2,036 | 1: 20.5, 18.7; 4: 52.4, 28.9; 8: 79.1, 50.2 |
| its sums | 1: 28.8, 22.9; 4: 31.2, 24.0; 8: 61.1, 43.0 |
| the head's 2,048 x 4,096, Q4_0 | 1: 12.3, 9.7 |
| the head's eh_proj, streams' half, Q4_0 | 4: 16.1, 8.9 |

A pass's matrices of these kinds, ms by its positions as built and in the set (UD-IQ4_XS's run): 1: 5.91 and 5.42; 2:
6.62 and 5.70; 4: 7.57 and 6.57; 8: 9.60 and 8.13. A draft step's: 189 and 163 us.

In the engine, 1,500 tokens of the code reply (`run ... --tokens 1500 --ctx 32768 --head ... --draft 8` with the app's
settings), as built (`KEYHOLE_STEP_SHAPES=0`), the set, the set, as built:

| File | As built | The set | Text |
|---|---|---|---|
| UD-IQ4_XS | 226.22, 225.75 | 240.57, 240.61 | the same in all four |
| UD-Q4_K_M | 254.59, 256.00 | 271.93, 272.12 | the same |
| UD-Q5_K_M, `--ram-gb 17` | 203.60, 203.77 | 211.30, 210.62 | the same |

The set takes 219 kernels of the load where as built takes 199: of the kernels as built, one that no length of run takes is
no longer made, nor one asked for twice (before this change the load made 244). An earlier set of the same kernels wrote the same
text at 262,144 positions with `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1` and the experts in VRAM held at one count (`--vram-gb 9.8`):
229.88, 230.61 tok/s as built, 244.50, 243.83 with it; left to the budget, the kernels' room moved one or two experts out
of VRAM, and the text followed which the CPU computed, as it does for any build.

**What was slower, and left out.** The write-backs with four elements a thread: 43% slower summed over the lengths (3.2 us
for 1.7 after the MoE). The delta rule's relay with 8 threads a column 6% slower, with 2 no faster. Most Q8_0 products of
one position and of four were within 3%, as were Q5_K's of one and two and the output's of one, four and eight. A chain's
draft steps recorded past wgpu (`chain=raw`): a dispatch 1.02 us for 1.85 through wgpu in `kbench writes`, but
on top of the set 240.00 and 237.92 tok/s for 240.60 and 236.30, 0.2%, under the 1% it would need; it stays a switch.

**The bits.** Every UD file's gate (`verify ... --vram-gb 9 --still`) prints its hash with no flag and with `--batch 1`, 2,
4, 6, 8 and 46 (`ccedd55e2892fec9`, `60a33d67c58763ac`, `bca5f6ec7b18dfa3`, `381635b3faf68f69`, `5cf04e8ebdc5db2d`,
`0327825f23a1ce3d`); the 8-bit file's prints `e93550f604997915` with the set and with `KEYHOLE_STEP_SHAPES=0`, with no flag
and with `--batch 46` and 4; UD-IQ4_XS's with `KEYHOLE_UNROLL=1` (the loops written out, as on a card whose driver needs
them) with no flag and with `--batch 4` and 46. Flash-Next's gate prints `16771c64595339a2` with the set and without, with
no flag and with `--batch 46` and 4: its matrices have other sizes and its attention other heads, so no entry fits it.

**Not checked.** No other AMD card ran the set: an RX 9070 XT, an integrated Radeon or an older card takes it as measured on
the RX 7900 GRE, and a card with less workgroup memory or fewer threads a workgroup than a shape asks for takes none of it.
No reply longer than 1,500 tokens, and no read, was run with the set (a read's pieces past 8 positions do not use these
kernels). The sets were measured in one sitting each; the attention's times hold the keys and values of 40 copies of a
layer, at one position.

## Qwen3.8-Flash-Next: numbers

### What a token of the big model reads (computed from the file's table of tensors)

From `docs/qwen4exp.md` section 12, not measured:

| | Qwen3.8-Flash-Next | gpt-oss-120b |
|---|---|---|
| fixed weights, read by every token, in VRAM | 4.61 GB | about 1.7 GB |
| routed experts a token | 1.33 GB (480 of 2.76 MB) | 1.91 GB (144 of 13.25 MB) |
| together | 5.94 GB | about 3.6 GB |
| all routed experts | 68 GB | 61 GB |
| VRAM left for experts | about 10 GB: 15% of them | about 12.7 GB: 21% |
| keys and values per position (f32) | 49 KB | 147 KB |

- **The first arithmetic counted only the experts** and called the model "lighter
  per token". In experts it is. In all it is heavier: its linear-attention layers have
  large fixed projections (44.6 MB a layer in one tensor), and every token reads 4.61 GB
  of fixed weights on the GPU. At the 540 GB/s the engine's Q8_0 kernel reaches that is
  8.5 ms a token before anything else, where gpt-oss-120b's fixed part is about 3 ms.
- So the expectation is the speed class of gpt-oss-120b on this engine (24 exact, 32 to
  35 never waiting), not better. It is an expectation until the engine runs the model.

### The moves on the copy engine: about 3% with the head

A pass's moves, some 26 experts out of VRAM and 26 in (144 MB), were copied on wgpu's one queue
once packed, and the draft steps after them waited until they were done. The card has a queue
family that only copies (AMD's DMA engine). The engine now gives it the copies out of VRAM at the
planning, and the copies into VRAM in chunks of 7 moves, each as soon as the packer has packed it.
The checking run waits for the engine's fence, and a barrier, before it reads the slots. The
buffers the copies touch are made for both queue families (`engine/src/gpu.rs`, `Dma`;
`engine/src/qwen4/moves.rs`, `moves_dma`). `KEYHOLE_DMA=0` puts the copies back on wgpu's queue.
With it came the chained draft steps: a draft step's ten most likely found on the GPU and waited
for by an event (`KEYHOLE_HEAD_TOP=0` or `=map` for the old ways).

```
KEYHOLE_TIMES=1 [KEYHOLE_DMA=0] $E run $MFLASH $WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 --head MTP
[KEYHOLE_DMA=0] $E run $MFLASH $WARMQ $F/qwen-ref-code-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --vram-gb 6 --head MTP --save RUN.bin
```

- **Exact.** With the hot set pinned (`--vram-gb 6`; at 9 with the head the engine says the pin
  does not hold, and two runs then differ in their last bits), the saved logits are the same bits
  at 200 of 200 positions with the copy engine and without it, 396 experts moved into VRAM in
  both. The gates print what they printed: `17824bbef4fa73ec` (experts moving),
  `44fb1d4e934ae8fc` (going back, with the head); the unit tests, 151 passed.
- **Faster by about 3%.** The code reply with the head, never waiting, in five alternating pairs
  (2026-12-01): 55.99, 54.48, 55.55, 56.04, 54.53 tok/s with it against 54.11, 52.58, 54.55, 53.40,
  53.38 without, 55.3 against 53.6 on average. A pass of four positions takes 64.6 ms against 66.9.
  Drafting fell from 8.1 to 8.5 ms a pass to 6.6, the steps after the first no longer waiting
  behind the copies (3.4 ms of waiting became 1.3). The checking run now waits 1.5 to 1.6 ms for
  the copy engine instead.
- **What limits it.** Beside the draft steps' kernels the engine copies at about 21 GB/s, so a
  pass's copies take it about 6.7 ms. Its copies into and out of RAM slow the packing that shares
  RAM with them, which gave its last chunk 4.4 ms after the planning instead of 3.1. All of a
  pass's moves move some 290 MB through RAM: packing, both directions of copies.
- **Not measured.** A Claude Code session with it. These pairs ran while the CPU's experts took
  27.2 ms of a pass of four. In a sitting earlier that day they took 24.4 ms, and there a first
  version, which gave all the copies into VRAM at once after the packing, tied (59.8 and 59.8 tok/s
  against 61.1 and 59.9; the checking run waited 2.3 ms). The chunked version was not run in that
  state.
- **Taken out.** A second lane: the copies out of VRAM on a compute queue beside the copy engine,
  in chunks, each chunk's copies in waiting for its own copies out by a semaphore. The checking
  run's wait fell to 0.4 ms, but the draft steps slowed from 6.6 to 8.1 ms, as the compute queue's
  copies run on the units the steps run on: 52.7 and 52.6 tok/s against 54.1 and 55.8 with the
  copy engine alone (`docs/negative-results.md`).

### The moves packed straight into VRAM: about 3% more with the head

The card lets the CPU write its memory (Resizable BAR: a memory type in VRAM that the CPU maps,
15.98 GiB of it on this card). The buffers of the experts VRAM holds are now made of it
(`engine/src/gpu.rs`, `vram_mapped`), and the packer splits each expert that comes into VRAM
straight into its slot over PCIe, instead of into RAM for the copy engine to copy. The copy engine
copies only the experts that leave, in the same chunks of 7 moves, each chunk with its own fence:
the packer waits for a chunk's copies out before it packs the chunk's experts over them. After the
packer, a barrier makes its writes visible to the checking run (`engine/src/qwen4/moves.rs`,
`moves_dma`; `engine/src/qwen4/draft.rs`). `KEYHOLE_BAR=0` copies the experts in on the copy engine
as before, and so does the engine where the card has no such memory or the rows' block is lent
(`KEYHOLE_LEND`).

```
KEYHOLE_TIMES=1 [KEYHOLE_BAR=0] $E run $MFLASH $WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 --no-wait 0 --head MTP
[KEYHOLE_BAR=0] $E run $MFLASH $WARMQ $F/qwen-ref-code-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --vram-gb 6 --head MTP --save RUN.bin
kbench bar [MOVES] [ROUNDS]
```

- **Exact.** With the hot set pinned, the saved logits are the same bits at 200 of 200 positions
  with it and without it, 396 experts moved into VRAM in both. The gates print what they printed:
  `f6619eb5c28cdb77` (nothing moving), `17824bbef4fa73ec` (experts moving), `44fb1d4e934ae8fc`
  (going back at `--vram-gb 5`, with the head and without); the unit tests, 151 passed.
- **Faster by about 3%.** The code reply with the head, never waiting, in five alternating pairs
  (2026-12-02): 63.76, 62.42, 61.22, 63.93, 64.00 tok/s with it against 59.02, 61.01, 62.20, 59.66,
  62.45 without, 63.1 against 60.9 on average (+3.6%). In this mode what arrives in time differs
  from run to run, and so do the tokens a pass (3.16 to 3.38 both ways); the time of a pass of four
  positions depends on that less: 52.3 ms against 53.7 (51.9 to 52.9 against 53.3 to 54.1). The
  checking run no longer waits for the copy engine (0.00 ms a pass against 0.96 to 1.16), the draft
  steps' wait for the packer fell from 1.43 to 1.55 ms to 0.75 to 0.86, and drafting from 6.65 ms a
  pass to 6.32 on average.
- **Half the moves' traffic through RAM.** A pass's moves read and wrote some 290 MB of RAM: the
  store's 72 MB read by the packing, 72 MB packed into RAM, the same read again by the copy engine,
  and 72 MB copied out of VRAM. Packed into VRAM, the store's read and the copies out are left,
  about 145 MB.
- **The parts alone** (`kbench bar`: 26 moves, 71.9 MB each way, the median of 9 rounds):
  - A kernel reads the VRAM the CPU maps as fast as the rest: 1 GB at 539 GB/s against 540.
  - Packing alone at 15 threads takes 2.71 ms into RAM (26.5 GB/s) and 3.43 ms into VRAM (21.0
    GB/s); at 4 threads both take about 4.0 ms (18 GB/s).
  - The copy engine alone takes 2.6 ms each way (27.5 GB/s).
  - A whole pass, packed and every copy done: 5.1 to 5.6 ms both ways on an idle card. Beside 3 GB
    of copies from VRAM to VRAM on wgpu's queue, which stand in for the kernels' traffic, 5.2 to
    5.9 ms packed into VRAM against 6.9 ms with the copies in on the copy engine.
  - Read back, the experts are the same bytes every way.
- **What it costs.** Making the shared buffers at load takes 1.2 to 1.8 s with mapped memory (2 or
  3 tries) against 0.4 to 0.9 s without (2 to 4 tries).
- **A load that failed, fixed with it.** With the copy engine on (since the copies moved there), a
  load could stop with "VRAM for the experts and the keys". A load's first try sizes the experts
  past what VRAM holds, and is meant to try again with less once it sees VRAM past its budget. The
  buffers the copy engine needs are on memory of their own, and the driver refuses such memory
  where VRAM has no room (here at 15.48 of 15.53 GB) instead of making it past the budget, as it
  does wgpu's buffers. A refused buffer now counts as past the budget: the load frees what it made
  and tries again with less.
- **Lost.** Packing into VRAM with streaming stores, which skip the CPU's caches: 3.94 ms at 15
  threads (18.2 GB/s) against 3.43 with plain stores (`docs/negative-results.md`).
- **Not measured.** A Claude Code session with it; the prose reply.

### A pass's checking run, part by part: the CPU's experts set its pace (2026-12-04)

What a pass of four positions spends, from the stamps the engine already has, and what was
tried against it. Never waiting with the head, 24 GB of RAM, a context of 32,768; every run 600
tokens of the code reply (or prose, or with the Swift adapter where said), each one rig job of
two or three runs alternating builds.

```
KEYHOLE_TIMES=1 [KEYHOLE_LORA=models/lora/Qwen3.8-Flash-Next-Swift-1.5-LoRA.gguf] $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 600 --ctx 32768 --ram-gb 24 --no-wait 0 --head $HEAD
$E run $MFLASH $WARMQ $F/qwen-ref-prose-tokens.bin ...                                     (prose, the same flags)
$E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 200 --ctx 32768 --ram-gb 24 --vram-gb 6 --still --head $HEAD --save RUN.bin   (exact, the bits)
engine/target/release/kbench.exe gaps                                                       (the hand-off alone)
```

**Where a pass of four goes** (main 7823075, the code reply, 157 passes of four in each of two
runs, ms a pass):

| part | ms |
|---|---|
| drafting: three draft steps, the moves planned and packed beside them | 6.09 |
| the rows, the read-ahead, to the first submission | 1.25 |
| the layers: the checking run in halves | 42.13 to 42.81 |
| the moves counted | 1.35 to 1.48 |
| until the logits are in RAM (the output, 1.39 on the GPU's clock) | 1.67 |
| copying the logits out | 1.19 to 1.35 |
| the caller's picks, taking back | 0.34 |
| **the pass** | **53.4 to 54.3** |

Inside the layers, ms a run in halves over the 48 layers (`KEYHOLE_TIMES`' line "checking runs in
halves"): on the GPU's clock A up to its router 11.2 to 11.3, the wait for the mask 6.2 to 6.5, A's
picks and hand-off 0.70, B's join 0.08, B 11.7 to 11.9, both halves' experts 6.2, A's join 6.4 to
6.7; on the CPU's, idle until A's picks 6.2 to 6.4, A's part 17.8 to 18.1, idle until B's picks 1.9
to 2.0, B's part 16.9 to 17.2. The CPU's experts that RAM holds take 27.8 ms a pass at 44.6 to 44.8
us an expert, against a floor of 44.0 at the RAM's 62.8 GB/s (results/writing.md): **the pass's
pace is the CPU's, and its experts are at the RAM's rate.** Of the CPU's idle until A's picks, some 4
ms a pass is not idle: it puts the moves' leavers into RAM from VRAM's copies (1.11 to 1.16 ms a
position).

- **"The wait for the mask"** (13.6 ms a run at eight positions) is the GPU waiting for the CPU.
  Never waiting, A's picks of layer l go through layer l's mask (what VRAM and RAM hold), which the
  CPU writes at the end of B's part of layer l − 1, once B's picks are known and the store has been
  asked as for a run in one piece, so that the mask is the one-piece run's. The GPU reaches it after
  A's runs up to the router (0.23 ms a layer) and waits there while the CPU finishes B (0.36 to 0.38).
  On the pass's critical path it costs the round trip that follows: the CPU sets B's event, the GPU
  copies the mask and runs A's picks, and only then can the CPU start A's part of layer l, 0.13 ms a
  layer of the CPU's idle above.
- **The halves against a run in one piece.** On this card only a first half of two positions is made
  (a row of 112 bytes is bound 32 bytes at a time, so h must be even): `KEYHOLE_HALVES=1` or `3` runs
  in one piece. In one piece a pass of four took 56.9 ms against 54.7 in halves (one pair, main
  be574dd), and the CPU's experts 25.6 ms against 28.8: an expert both halves pick is read from RAM
  twice. The halves still win, by 2.2 ms a pass.
- **The hand-off alone is not the cost.** `kbench gaps`: the CPU sets its event, the GPU (waiting)
  runs a kernel, copies a word into RAM and signals: 7.6 us at the median. The waits above are the
  two sides waiting for each other's work, not for the events.

**Built: the logits straight into the model's list** (engine/src/qwen4/step.rs). A run's logits
were made into a list of their own first, 4 MB for four positions and new memory every time; read
straight into `logits`, which keeps its room, the copy out of a pass of four takes 0.17 to 0.22 ms
against 0.96 to 1.35 before it, in every run measured (some ten of each). The same numbers in the
same order:

| tok/s, never waiting with the head | main | the branch |
|---|---|---|
| code reply, one job: main first | 62.69 | 64.29 |
| code reply, one job: the branch first | 61.65 | 62.35 |
| code reply, the change alone on be574dd (two jobs) | 61.57, 62.10 | 63.91, 64.29, 61.38 |
| prose (the two texts differ: 196 and 200 passes) | 49.67 | 54.90 |
| code reply with the Swift adapter | 59.58 | 59.29 |

The gain is the part's 0.8 to 1.2 ms of a 53 ms pass, about 2%, at the edge of what two runs tell
apart. With the adapter the branch's load held 2,427 experts in VRAM against main's 2,461 (the
driver's budget at the load), and its layers took 45.23 ms a pass against 42.39: that pair shows the
budget, not the change.

**Exactness.** Exact, the hot set pinned at 6 GB, still, with the head (63 passes in halves): the
saved logits of 200 positions are the same 189.5 MB on main and on the branch (`cmp`). The gates
print today's hashes on the branch (main 7823075 merged): `f6619eb5c28cdb77` one token at a time,
`--batch 4` and `--batch 46`; `17824bbef4fa73ec` experts moving; `af0aea7703ac6ea4` with `--trades 0`;
`0887f49479e0968f` with a budget of 8, all picks and a KL of 1.3e-9; going back `2ccb92608d152a86`,
and `44fb1d4e934ae8fc` at `--vram-gb 5` with the head; the unit tests, 154 passed.

**Tried and taken out** (`docs/negative-results.md`):
- *The mask before B's experts.* B's part asked the store, read behind the run and wrote the next
  layer's mask before computing B's experts (the store's state at that point is the same as after
  them, so the mask and the bits are the same), with an event of its own. The GPU's wait for the mask
  fell from 6.1 to 7.0 ms a run to 0.09 to 0.11, but it then waited at B's join instead, and the
  CPU's idle until A's picks fell only from 6.0 to 6.6 to 5.2 to 5.8: A's runs of the next layer (0.23
  ms) now stood where B's CPU part is short. The layers: 41.51 ms a pass against 42.07 (the same build,
  the mask after B) and 42.85 (the build before), and in another job 42.80 against 43.42, inside the
  0.8 ms by which two runs of the same schedule differ; prose 53.66 and 48.88 tok/s against 52.16.
- *B computing A's experts first,* the last A computed first, while they may still be in the
  processor's cache: B's part 18.07 ms a run against 17.78 without (one pair). Nothing.

**Not checked:** a Claude Code session; whether the CPU's idle until A's picks could take more of the
moves' copies (it is where they are done now); a first half of one or three positions, which would
need the 112-byte rows padded to 128 (open.rs).

## Host time behind a written token on an RX 9070 XT and a Ryzen 9 5900X

**Status:** measured on 2026-12-09 and 2026-12-10, one rig job at a time, on a PC other than
`rig.json`'s (below). Where a written token's CPU time went there, four changes that move the
commands behind a pass's layers off the main thread's critical path without changing a command, one
switch, off by default, that pins the CPU's pool a worker a core, and a check that the head's
settings stay. The model gates' check files were not on this PC, so those gates were not run (below,
"The checks run").

| Part | This PC | `rig.json`'s |
|---|---|---|
| GPU | AMD Radeon RX 9070 XT, 16 GB, RDNA4 (gfx1201), Vulkan through wgpu 24 | RX 7900 GRE, RDNA3 |
| CPU | Ryzen 9 5900X, 12 cores, 24 threads, Zen 3: AVX2, FMA, F16C, no AVX-512 | Ryzen 7 7800X3D, AVX-512 |
| RAM | 32 GB of DDR4 | 32 GB of DDR5-6000 |
| Drive | the model files on G:, read at 3.37 GB/s at the load (the engine's own line) | 5 to 6.6 GB/s |

Variables as in [README.md](README.md), and:

```
MUX=$MAIN/models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
HEAD4Q=$MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf
F=engine/fixtures
K=engine/target/release/kbench.exe
# The qwen4-35b-iq4xs word as chat.sh runs it, with KEYHOLE_TIMES:
W="KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0
   KEYHOLE_WARM=share KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1"
env $W $E run $MUX $F/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

`PROMPT` is the code prompt (`$F/qwen-code-prompt.bin`, 1,354 tokens) or, for reads, the first 64,000
bytes of `docs/architecture.md`, `engine/src/qwen4/step.rs` and `docs/negative-results.md` as they were
at `f5f837d`, put together in that order (17,814 tokens, made with `$E tokens $MUX @TEXT OUT.bin`).

A run of several values "in turn" is the command above once for each value in one rig job, the
value set in the environment (`-`: not set); the text a run wrote is compared by the md5 of its
`written: [...]` line, `6c27cc72e1f3` for the code prompt's 600 tokens in every run of this record.

### Two changes, the same commands

- **The run made ahead in two submissions** (`KEYHOLE_REAP`, 8 by default; 0 as before):
  its layers before the last 8 in a submission of their own, which the thread that makes the next
  runs' commands polls every 20 us, once it has made them, until wgpu has let go of it.
- **The head's chain made by that thread** (`KEYHOLE_CHAIN_AHEAD`; 0 as before): it is idle
  once it has made the next runs' commands, and now makes the chain's as far as a chain may go.

The code reply, 600 tokens, by the command above at `f5f837d` with the two changes, the switches set
in turn in one rig job (eight runs, the mode names which switches were on):

| mode | written, tok/s | the CPU waits for the logits from, ms after its last sum (runs of 1, 2, 3) |
|---|---|---|
| both off | 111.44, 114.26, 115.29 | 3.43, 3.29, 3.28 (first of each) |
| both on (the default) | **118.67, 119.10, 118.12** | 2.01 to 2.08 |
| `KEYHOLE_CHAIN_AHEAD` alone | 120.01 | 2.39 |
| `KEYHOLE_REAP` alone | 117.02 | 2.89 |

+4.3% on the means (113.66 to 118.63). In an earlier job with the reap alone against neither: 115.90,
116.25, 117.69 for 115.26, 115.99, 116.14, 115.73, inside the spread.

**The bits.** Neither change makes, drops or reorders a command: the same command buffers reach the
same queue in the same order, the reap only puts a submission's boundary between two of them, and the
chain's command buffers are made alike for every chain (`draft.rs`, `Chain::ahead`). The eight runs
above wrote the same 600 tokens (the `written:` line's md5 `6c27cc72e1f3` in each). No gate was run
(the lab's check files are not on this PC).

**On `1b9f48f`** (the two changes on it, which brought `KEYHOLE_KVRAM`), the same command, the
modes in turn in one job: both off 134.99 and 137.50 tok/s, both on 132.67 and 142.81 (a CPU-expert time
of 63.5 us in the 132.67 run, for 49 to 50 in the others), the same 600 tokens as above in all four
(md5 `6c27cc72e1f3`); the CPU began to wait for the logits 1.55 to 1.75 ms after its last sum for 2.61 to
2.74. VRAM held 5,384 experts in that job (other programs held less of the card than earlier).

### The commands behind a run's last layer in one submission

After a pass's last layer the CPU had 1.18 to 2.28 ms of its own (median, runs of 2 to 4
positions) before it waited for the logits, which by then were mostly in RAM ("from the layers'
end to the wait for the logits" 1.28 to 2.68 ms, "until the logits are in RAM" 0.01 to 0.22):
`guess_found` 474 to 998 us, `head_run`'s catch-up 153 to 266, `guess_step` 312 to 1014. Timed
inside (a build with eprintln, not kept), `guess_found`'s 474 were 446 us of `queue.submit` for one
small command buffer and 134 of encoding it. Submitting the three as one (`one_submit`), the first
submission after the run still costs some 320 to 350 us (wgpu lets go of the run's done
submissions there), so only part comes back. The same command buffers in the same order; `head_run`'s writes to the queue now go before the
best's kernels, which read none of what they write. `KEYHOLE_ONE_SUBMIT` in turn `- 0 - 0 - 0`,
KEYHOLE_SPARE_GB=0.6, the text the same in all six:

| | written tok/s |
|---|---|
| one submission | 150.46, 154.34, 153.41 |
| three (as before) | 146.59, 150.76, 153.55 |

Some 1.6%. What is left after the last layer is encoding, which grows with the positions:
`head_run` 150 to 300 us of encoding and 80 to 240 of decoding the tokens' rows and writing them,
a few dispatches taking as long as they do because the CPU pool's three lookers spin for 1 ms after
each call (cpu.rs `LOOKERS`), into this time.

### Those commands made during the run

The thread that makes the next runs' commands while the CPU computes a run's layers now first
makes this run's commands behind its last layer (`behind_ahead`, draft.rs `Behind`):
`guess_found`'s best, `head_run`'s catch-up and `guess_step`'s first command buffer, each keyed by
the call it is for and encoded by the same functions as before (`best_commands`, `catch_up`,
`guess_first`). In one traced run (eprintln, not kept) the three were taken in 219 of 267 passes;
the rest, runs made without that thread, encode them as before. `KEYHOLE_BEHIND_AHEAD` in turn
`- 0 - 0 - 0 - 0`, KEYHOLE_SPARE_GB=0.6, the text the same in all eight; "from the layers' end to the
wait for the logits", ms, for passes that check 1, 2, 3 and 4 positions:

| | written tok/s | layers' end to the wait |
|---|---|---|
| made during the run | 150.19, 153.96, 155.20, 153.72 | 0.95-1.03, 1.01-1.08, 1.16-1.28, 2.41-2.67 |
| as before | 152.13, 152.26, 153.93, 154.52 | 1.20-1.24, 1.34-1.37, 1.49-1.52, 2.48-2.55 |

So the CPU waits 0.2 to 0.3 ms sooner after a pass's layers, but the speed did not move in this
job (153.27 against 153.21). In an earlier job with the first two of the three made (6 runs) it was
154.78 against 151.81. What the CPU saves after the last layer the GPU's output mostly spends: by
then the CPU waits for it.

### The CPU pool a core each, pinned, every worker looking

The pool here was 19 workers on 24 hardware threads (`cpu.rs`: all but FREE and the caller's),
three of them looking for a call for 1 ms after each, the rest asleep until `run` wakes them: a
call cost some 40 us beside its experts, for 25 on the RX 7900 GRE's PC. The shapes, set by
switches built for this sweep and taken out (workers, lookers, the look's time, pinning), each shape
twice in mirrored order in one rig job, KEYHOLE_SPARE_GB=0.6, the code prompt and 600 tokens, the
text the same in all ten:

| pool | written tok/s | us a call | us an expert |
|---|---|---|---|
| as before: 19 workers, 3 looking | 154.67, 155.37 | 40, 41 | 47.5, 47.3 |
| 11 workers pinned a core each, all looking | 160.52, 162.58 | 16, 16 | 46.6, 46.9 |
| 11 pinned, 3 looking | 160.51, 160.98 | 23, 24 | 46.9, 46.3 |
| 11 not pinned, 3 looking | 153.06, 153.44 | 36, 33 | 54.2, 55.5 |
| 19, none looking | 153.25, 150.01 | 48, 49 | 47.9, 48.4 |

Pinned means worker i on logical processor 2(i + 1), a core's first thread, the first core left to
the caller. The pinning does it, not the count: eleven not pinned are no better than nineteen.
`KEYHOLE_POOL_PIN=1` alone now gives the second row's pool (a worker a core but one, all looking).
Against the default, `KEYHOLE_POOL_PIN` in turn `1 - 1 - 1 -`, the text the same in all six:

| | written tok/s | read tok/s (code prompt) | us a call |
|---|---|---|---|
| KEYHOLE_POOL_PIN=1 | 162.38, 163.63, 163.14 | 722.96, 724.14, 723.75 | 14, 16, 16 |
| as before | 154.54, 152.58, 153.82 | 701.95, 693.51, 733.35 | 39, 44, 42 |

and the 17,814-token read (`1 - 1 -`, 2 tokens written) at 874.07 and 887.14 tok/s for 848.53 and 836.11,
22 to 26 us a call for 48 to 51, the same text. So 6.1% more written and 4.5% more read here. It is
not the default: on the RX 7900 GRE's PC (8 cores, where it leaves 7 workers for 11) it wrote no
faster (below, "On the reference PC"), and it is not measured on a CPU without two threads a core.

## A served token against the benchmark's: where the difference goes

### The draw

`Sampler::pick` at temperature T with top-k and top-p, as it was: the most likely token, then every token
whose logit is within 25 T of it, each weighed (`exp`), all sorted by weight, the first k kept, top-p over
those, a draw. The comment said the 25 T floor makes the sort "of a few hundred tokens". `kbench argmax`'s
synthetic logits had one in a thousand within reach and timed it at 43 us. Real logits are otherwise:
`engine run ... --tokens 48 --save kept48.bin` (the first 48 tokens of the page's thinking, greedy) and
`kbench argmax kept48.bin` (new: a draw as the server makes it, temperature 1, top-p 0.95, top-k 20, best of 5
on each position, beside the same draw without top-k, which does the work the top-k draw did before):

| | within 25 of the best | a draw, us |
|---|---|---|
| the 48 positions | 2,407 to 244,866, 103,351 on average | |
| weighing and sorting all of them (the draw as it was) | | 4,456 on average, 9,852 at most |
| with top-k 20 now | | 56 on average, 61 at most |

**The change** (`engine/src/sampling.rs`, `kth` and four lines of `pick`): with top-k, one pass over the
logits keeps the k largest of those within the floor (a run of 64 with none above the k-th so far is passed
over at once, as `at_least` does); the floor is raised to 1e-4 T below the k-th largest; what is at or
above it is weighed and sorted as before, and the first k kept. **Why it is the same draw:** a logit more
than 1e-4 T below the k-th largest weighs less than each of the k at or above it whatever the rounding (its
difference from the best is rounded by at most 3e-6 T, a weight by some 1e-16 of itself), so it is not among
the k heaviest; sorting a set that holds the k heaviest by the same order and keeping k gives the same k
tokens in the same order with the same weights, so the same total, the same top-p set and the same token for
the same random number. Without top-k the draw is as it was. A unit test
(`top_k_draws_as_the_whole_sort`) holds it against the draw it replaced, kept in the test: 300 vocabularies
of 1 to 4,000 logits with many ties and neighbouring floats at the k-th, zeros of both signs, infinities and
a NaN, at temperature 1 / top-p 0.95 / top-k 20 and six other settings from T = 0.001 to 40, three draws each.

**On the server** (`lab/session.py drawn`: the page as Claude Code asks for it, its system prompt and three
tools, effort medium, drawn with `seed` 1; the old build is main's `sampling.rs` built in this checkout;
the same flags and pin; `e1-drawn-old.*`, `e2-drawn-new.*`): both wrote the same reply, 64 tokens of
thinking and a call of 39 (the blocks compared equal; the same shares of picks, 26.6% from VRAM after a
first prompt of 1,259 tokens).

| | old | new |
|---|---|---|
| outside the engine, ms a token | 3.18 | 0.19 |
| a token on the CPU's clock | 48.18 | 45.77 |
| written, tok/s | 20.6 | 21.6 |

(The reply is short and its first, so its tok/s is low; the drive's waits read 13.27 and 14.18 ms in the
two runs.)

**What it is worth in a session.** A token of thinking cost some 4.5 ms in the draw (4.46 by kbench on 48
positions of thinking; 4.7 by the old build's drawn reply, 3.1 ms more than temperature 0 on 64 tokens of
thinking and 39 of a call), one of code some 0.4 (the long drawn reply: 0.54 ms more on 1,450 tokens of code
and 50 of thinking). Session 7 wrote 24,416 tokens of thinking and 66,745 others: about 110 + 27 = 137 s of
its 2,479 s of writing, 1.5 ms a token on average; 36.8 tok/s would have been about 39. A long reply of 3,000
tokens that thinks to the cap of effort low (1,024) pays 1.8 ms a token, one of 6,000 1.1 ms. Not run: a
session with the cure.
