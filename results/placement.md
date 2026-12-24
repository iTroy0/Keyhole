# Which experts VRAM and RAM hold, and the drive

Which experts are in VRAM, in RAM and on the drive, when they move, and the memory other programs take.

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/placement-history.md).

- VRAM holds the experts used most, RAM the rest; in 4 or 5 bits no token of Qwen4-35B-A3B reads the drive.
- Which experts VRAM holds changes the last bits, so a near tie may fall the other way hundreds of tokens later ([near ties](writing.md#a-written-pass-on-the-cpu-on-the-gpu-and-in-the-apps-window-2026-12-22)).
- RAM lets go the expert of least worth, by its uses and how long ago the last was, a use fading to half in 400 tokens ([the rule](#the-rule-its-state-and-its-work)). It is built and on.
- The app and the launchers leave 0.6 GB of the GPU's memory to other programs (`KEYHOLE_SPARE_GB`; [why](#7-the-spare-once-the-session-no-longer-grows-06-gb-2026-12-08)). Beside an engine that left 0.5, 1.07 GB taken by another program filled the card ([the test](#1-memory-taken-beside-a-writing-engine)).
- An engine is asked to stop before it is ended: 10 ends so left no GPU reset, where 2 of 4 hard kills did ([the ends](#3-how-an-engine-ends)).
- Where VRAM holds every expert, the RAM they would need is given back ([when](#ram-where-vram-holds-every-expert-2026-12-23)).
- Never waiting, a written token moves 8 experts into VRAM where exact mode keeps 2 ([the moves](#real-sessions-a-reply-starts-with-the-wrong-experts-in-vram)).
- The drive ages a file: Flash-Next's, written anew, read the code prompt at 145.34 tok/s for 84.6 to 93.0 ([written anew](#the-drive-by-read-size-one-matrix-a-read-stays-2026-11-29); `refresh.sh`).

## Another program's GPU memory beside the engine, and how an engine ends

### The card, the budget, the counters

The card has 17.163 GB: Windows' `HardwareInformation.qwMemorySize` (17,163,091,968 bytes) and
the driver's largest device-local heap say the same. A process alone on it is given a budget of
16.313 GB. The desktop alone holds 0.6 to 0.8 GB. Windows' counters (`\GPU Adapter
Memory(*)\Dedicated Usage`, `\GPU Process Memory(*)\Dedicated Usage` and `Shared Usage`) are what
`vramtake` prints each second. `KEYHOLE_BUDGET=1` makes the engine print, once a second at the end
of a written token, its own budget, use and memory in RAM as the driver gives them, the tokens of
that second, the longest, and a token's parts. With `KEYHOLE_TIMES=1` it adds the GPU's clock,
working and idle.

`vramtake` (`engine/src/bin/vramtake.rs`) takes VRAM in buffers of `--step-mb` MiB every
`--every` s and writes each byte. Each second it clears 4 KB of every buffer, as a program that
draws uses its memory. It gives everything back when asked, or with `--halve` when the engine
slows by half or a token takes more than `--longest` s.

### 1. Memory taken beside a writing engine

```
VRAMTAKE="--halve --wait 8 --step-mb 128 --every 2 --max-gb 7" bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh press q8-a $MQ8 3000 165
VRAMTAKE="--halve --longest 0.5 --wait 8 --step-mb 128 --every 2 --max-gb 7" bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh press q4-a $MFLASH 5000 165 --no-wait 0
```

Both at a context of 131,072, the code prompt and then the reply, 0.134 GB taken every 2 s from
8 s on. The 8-bit file in exact mode: 1,695 experts in VRAM, 15.14 GB used of a budget of 15.56 to
15.59, the card at 15.79 before the first step. Its rows, seconds after the tool began:

| taken (GB) | card | engine, Windows' count | engine's budget | engine's use, the driver's | tok/s | longest token (s) | a token's GPU part (ms) | GPU's clock, working / idle (ms) |
|---|---|---|---|---|---|---|---|---|
| 0 (0 to 7 s) | 15.79 | 15.17 | 15.56 | 15.14 | 10.0 to 14.3 | 0.09 to 0.18 | 12 to 13 | 15 to 16 / 52 to 84 |
| 0.13 (9 s) | 15.93 | 15.17 | 15.43 | 15.14 | 8.6 | 0.19 | 13.0 | 15.7 / 100 |
| 0.54 (15 s) | 16.33 | 15.17 | 15.02 | 15.02 | 7.3 | 0.19 | 12.9 | 15.7 / 121 |
| 0.94 (20 s) | 16.73 | 15.17 | 14.76 | 14.76 | 10.4 | 0.17 | 12.8 | 16.1 / 79 |
| 1.07 (22 to 23 s) | 16.74, 16.82 | 15.04, 15.17 | 14.62, 14.49 | the same | 14.6, 8.1 | 0.11, 0.69 | 12.5, 57.0 | 16.0 / 51, 106 |
| 1.34 (26 to 29 s) | 16.82 | 14.90, 14.77 | 14.35, 14.22 | the same | 5.8, 4.9 | 0.64, 1.27 | 108, 129 | 16.9 / 156, 189 |
| 1.75 (32 to 34 s) | 16.82 | 14.50, 14.36 | 13.95 | the same | 0.7 | 1.41 | 1,335 | 17.4 / 1,393 |
| 2.01 (36 to 37 s) | 16.82 | 14.23 | 13.68, 13.55 | the same | 0.6 | 1.72 | 1,629 | 16.6 / 1,705 |
| 2.15, then given back (38 to 41 s) | 16.82, 14.67 | 14.10, 15.17 | 13.41, 15.56 | 13.41, 15.14 | 3.8 | 1.98 | 185 | 16.1 / 247 |
| 0, from 2 s after (42 to 54 s) | 15.74 | 15.17 | 15.56 | 15.14 | 4.3 to 8.8 | 0.15 to 0.30 | 12 | 14 to 16 / 104 to 220 |

The engine's shared memory by Windows' count stayed 0.69 GB throughout: its memory was evicted,
not moved where the GPU still reads it. The GPU's clock says the kernels were not slower (15 to
17 ms of work a token); the time was idle inside the engine's own submissions. The tool gave
back late in this run (at 39.8 s, on two lines under half the speed): exact mode's speed swings
with the SSD, so the next run gave back on the first token over 0.5 s instead.

The 4-bit file never waiting (3,263 experts in VRAM, 15.15 GB used of 15.56, 32 to 46 tok/s): the
same sequence at the same amounts. The budget reached the engine's use at 0.54 GB taken. The card
was full (16.69) and the engine's memory first moved (15.18 to 15.05) at 1.07 GB. Tokens were
unchanged up to there (36 to 40 tok/s). The first token over 0.5 s (0.62 s) came at 1.07 GB, and
everything was given back at once. The engine was whole 2 s later, after one token of 0.56 s.

So beside an engine that left 0.5 GB, the room another program has is the card's 1.37 GB free,
less about 0.35 GB that Windows keeps back. The budget is crossed 0.5 GB before that, and that
crossing is a signal the engine could act on: it falls at once and by what is taken.

### 2. What a browser takes

```
bash "$MAIN/rig.sh" NAME 120 pwsh -NoProfile -File lab/vram-edge.ps1 -Out $C/vram-yield/edge.log
```

Edge with a fresh profile, no engine running, the card at 0.81 GB before. A long page of text (an
encyclopedia's article on a country): its GPU process held 0.13 to 0.38 GB. Then a video page
beside it: 0.52, 0.96 and 1.20 GB in the first 4 s, settling at 0.50 GB; the card's use rose from
0.81 to 2.08 GB at the peak. Whether the video played was not seen (the counter of video decoding
named no instance). A browser of someone's own, with its tabs and extensions, takes at least that.

### 3. How an engine ends

Every layer of a written token is a submission that begins by waiting for an event the CPU sets
when that layer's CPU experts are done (`Gpu::wait_for_cpu`). A process ended between the two
leaves its GPU queue waiting on an event that no one will set. All the ways of ending an engine
ended it hard that way: `code.sh`'s `kill` (the app's Stop closes its input, then the app's
`kill -TERM` and, 20 s later, `taskkill /F`), `rig.sh`'s `timeout` at a job's limit, and Ctrl+C's
default in a terminal.

```
bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh ends ends-a 10 165 --ctx 4096 --vram-gb 2 --ram-gb 8          # bash's kill
ASK=1 STOP_AT=1 bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh ends ends-b 10 165 --ctx 4096 --vram-gb 2 --ram-gb 8   # asked first
```

The 4-bit file in exact mode on a 55-token prompt: the same per-layer submissions, and with 2 GB
of experts in VRAM the GPU waits on the CPU for more of each token. Each engine was ended 1.0 to
2.9 s into its writing, then the Application log was read for a new live kernel report.

| ended by | ends | new reports | gone after |
|---|---|---|---|
| bash's `kill` | 4 (stopped at the second report) | 2: `WATCHDOG-20261127-1745.dmp` and `-1746.dmp`, code 141, first reported 6.5 and 5.3 s after the kill | 3.2, 2.8, 0.8, 3.0 s |
| asked first (`KEYHOLE_STOP`), ended hard only if still there 3 s later | 10 | none | 0.56 to 0.87 s, every one by itself ("the engine stops as asked, in 5 to 11 ms: nothing of the GPU's was left waiting") |

The mend (`engine/src/gpu.rs`, `stop`): Gpu keeps every event it makes. A watcher takes a stop
asked by the file `KEYHOLE_STOP` names (made or touched after the process began), or by Ctrl+C,
Ctrl+Break or the console closing (the first one asks; a second Ctrl+C ends the process as
before). It then stops resetting events, sets every event until the device has nothing left to
run (2 s at most), and ends the process. A panic of the main thread releases the GPU the same way
before the process ends. `code.sh` and `rig.sh` ask first and end hard 3 s later; `rig.sh` still
says 124 at a job's limit, and a TERM to it asks its job the same way (143 in 0.5 s). `code.sh`
writes "the engine was stopped" only once the engine is gone: the engine writes the log at its own
place in it, and its stop's line wrote over a line appended beside it a moment before.

Through the app, on the real engine: `node chat/e2e-app.mjs` (a start, a reply, a restart into
another mode, a stop) passed in 77.4 s, and the Application log named the same 54 reports before
and after it. Asked during a load with `KEYHOLE_LEND=2048`, an engine stopped by itself 0.94 s
after a stop at 8.0 s, and 3.1 s after one at 2.1 s: the watcher starts with the device, after
RAM is locked, and takes a stop asked before then at once. No report came of either.

**The resets on this PC since 2026-11-24.** The burst of reports that Windows logged with the
session's reset is Windows Error Reporting sending its queue again: each new report comes with
the old ones, so a report is known by its first time. New reports of code 141, with what was
known of an engine in the minute before them:

| report | first reported | an engine in the minute before |
|---|---|---|
| 11-24 21:14 | 21:14:38 | a job of `lab/answer.sh` on gpt-oss-20b (`$C/tasks/reuse-20b-0.log`) had written its last line at 21:14:30; its jobs end themselves at their seconds |
| 11-25 02:00 | 02:00:26 | not known |
| 11-25 04:55 | 04:55:09 | not known |
| 11-25 05:29 | 05:30:02 | not known |
| 11-26 00:41 | 00:41:46 | a session's server log was last written the same second |
| 11-26 13:35 | 13:35:23 | a session's server log was last written 54 s later |
| 11-27 16:45 | 16:45:37 | the session above: idle between two requests (its first reply ended between 16:44:51 and 16:45:29, the next began at about 16:45:54); stopped at 16:46:38 |
| 11-27 17:27 | 17:27:44 | the 4-bit run of section 1, ended by bash's kill while writing at about 17:27:38 |
| 11-27 17:45, 17:46 | 17:45:08, 17:46:37 | the ends of the table above |

Reports of codes 1a8 and 1b8 came at 05:42 and 05:43 on 11-25, 1.5 minutes after a server run's
log was last written. Three reports were made by the runs of this record: 17:27 by the press run's
end, before the mend; 17:45 and 17:46 by the test of ends.

**An idle engine under the same pressure.**

```
bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh idle idle-a 3
```

The 8-bit server at 131,072 (1,742 experts in VRAM), one short reply, 3 s idle, then 1.208 GB
taken in 3.6 s, held 10 s, given back; three times, then the engine ended idle. No report. The
engine's memory by Windows' count fell from 15.165 to 14.896 GB each time, and its next reply came
as usual. The code agrees: a step's last CPU part sets the last event before the step reads its
logits back, so between requests nothing of the engine's is queued on the GPU. So the reset of
16:45 is not explained. The engine was idle; neither an end nor memory pressure on an idle engine
reproduced it. What timed out is in the report, which needs an administrator to read.

### 6. The VRAM a session takes after the load (2026-12-08)

The load sizes its experts so that `KEYHOLE_SPARE_GB` (1.2 GB in the app) stays free of the budget.
Then the engine's own VRAM grew over a session's first requests, with no buffer of its own made: in
a served session of Qwen4-35B-A3B's 4-bit-experts word as the app starts it (a context of 262,144 in
16-bit keys, 18 GB of RAM, the head and the vision part), by 622 MB, most of the spare. Two things
of the driver's took it, both kept once made: command memory for wgpu's command encoders, and the
room for the registers a kernel puts aside (its scratch). Both are smaller now, and the load makes
what is left before it sizes the experts: the session's growth is 43 MB.

The session is `lab/vramgrow.py`: the engine served, a read of 30,413 tokens of this repository's
documents, a reply of 1,500 tokens, a new short conversation, a read of 73,727 more; Windows'
counter of the process's dedicated GPU memory (`\GPU Process Memory(*)\Dedicated Usage`, MB) after
each. `KEYHOLE_VRAM_WATCH=MB` (new) makes the engine print every change of its VRAM use (the
driver's budget and use, `Gpu::vram`) of MB or more, with the place in the engine that was about to
submit work or had just submitted it.

```
bash "$MAIN/rig.sh" NAME 178 python -I lab/vramgrow.py TAG               # MORE="KEYHOLE_VRAM_WATCH=1", EXE=..., CHARS=12000 SECOND=0
engine/target/release/kbench.exe cmdkinds 200                            # what each kind of command takes, on encoders no other used
engine/target/release/kbench.exe cmdmem 800 2                            # what an encoder keeps, and for whom
engine/target/release/kbench.exe scratchring                             # the scratch's room made by a dispatch of no workgroups
KEYHOLE_KERNELS_DIR=DIR $E run ... ; engine/target/release/kbench.exe isascan DIR   # every kernel's registers and scratch
```

**Where it went.** With the watch, the build before (main, 13057a4): 136.1 MB inside the first
submission of the first read, and the rest in steps of about 2.4 MB while commands were being made,
over the first read's pieces (70 MB) and the first hundred passes of the first reply (370 MB), then
almost none.

- **The scratch.** Of the 182 kernels the load makes, one puts registers aside: the delta rule of a
  prompt's pieces (`k::delta_pieces`), 688 bytes a thread at 256 registers (`kbench isascan`, which
  compiles each kernel as the engine does and asks the driver, VK_AMD_shader_info). The driver makes
  one room for it on the GPU, sized for the kernel that asks most, at the first submission that runs
  it, and keeps it. A dispatch of no workgroups makes it too (`kbench scratchring`). `delta_pieces`
  holds two walks, one for runs of 8 positions or fewer and one by chunks of 8; the chunks' walk alone
  (`k::delta_chunks`) puts aside 192 bytes and `k::delta_runs` 64. Runs of more than 8 positions now
  take `delta_chunks` and runs of 5 to 8 `delta_runs`: every word of the output and the state as
  DELTA's (`kbench rewrites delta`, all 16 cases), and the first submission took 38.5 MB for 136.1
  (one job, the two builds in turn). `KEYHOLE_CHUNKS=0`: `delta_pieces`, as before.
- **The command memory.** The driver gives each of wgpu's command encoders memory of its own for the
  commands it records, in blocks of 2 MiB (some 32 of Vulkan's command buffers), and keeps what an
  encoder once took for whatever it records after. wgpu makes two of Vulkan's command buffers for a
  compute pass and one for the commands after it, and keeps every encoder it made for the next command
  buffers, the last one given back first. On encoders no other had used, 200 of each (`kbench
  cmdkinds`): a pass of one dispatch 141.6 KB, of twenty 158 KB; a pass followed by a copy, an event or
  a stamp 216 to 232 KB; a copy or an event set alone 10 to 11 KB. What an encoder keeps (`kbench
  cmdmem 800 2`): an encoder of 800 passes took 115.7 MB and one of 800 passes each followed by an
  event 170.4; made again, the first took nothing and the second 50.3 MB, being the first's encoder
  now; then 2 encoders of 400 alive at once took nothing more, 4 of 200 86.2 MB and 8 of 100 90.7. A
  run's commands made ahead hold its 40 layers in one encoder, some ten blocks, and every encoder that
  ever made one kept them, whatever it made after.

**What changed** (`engine/src/qwen4/encode.rs` `piece_layers`, `engine/src/qwen4/open.rs`
`made_ahead`, `engine/src/gpu.rs` `make_pools`):

1. A run's commands made ahead, and a step's chunks, go as command buffers of 3 layers each (2 with
   the cache warm-up), submitted together in order: a layer of a step makes 8 of Vulkan's command
   buffers, 11 with the warm-up, so a piece and the one wgpu adds at the submission fit a block.
   The same commands in the same order in the same submission. `KEYHOLE_PIECES=0`: one, as before.
2. `delta_chunks`, above.
3. The load, before it sizes the experts against the budget, dispatches every kernel it has jobs for
   with no workgroups (38.5 MB: the scratch's room), and makes 110 encoders' command memory, one
   block each, by encoders of one empty pass dropped unsubmitted (224.4 MB). `KEYHOLE_POOLS=N`.

The served session, the engine's VRAM by Windows' counter (MB), each build in its own job of one
sitting:

| build | experts in VRAM at the load | the load | the first read | the reply | a new conversation | the second read | grown |
|---|---|---|---|---|---|---|---|
| before (main) | 4,970 | 14,427 | 14,681 | 15,008 | 15,008 | 15,049 | +622 |
| 1 and 2, nothing made at the load | 4,969 | 14,425 | 14,540 | 14,634 | 14,634 | 14,662 | +237 |
| 1 to 3, 80 encoders made | 4,856 | 14,425 | 14,443 | 14,598 | 14,598 | 14,603 | +178 |
| 1 to 3, 110 encoders made (this build) | **4,821** | 14,427 | 14,444 | 14,465 | 14,465 | 14,470 | **+43** |
| this build, `KEYHOLE_SPARE_GB=0.62` | **5,149** | 15,008 | 15,026 | 15,047 | 15,047 | 15,051 | +43 |

The budget was 15,553 to 15,555 MB throughout (`Gpu::vram`). Before, the session ended with 0.5 GB of
it free where the load had left 1.2; now with 1.08. The last row ends the session where the build
before ended it, at 15,051 MB, with 5,149 experts in VRAM for 4,970: 179 more experts, 3.6%, in the
same VRAM once a session has begun. Which spare the app keeps is a choice this record does not make:
with 1.2, the load now holds 149 fewer experts than it said before, and the spare it promised holds.

The two shorter sessions in one job each (a read of 3,404 tokens and the reply), the builds in turn:
the build before grew by 246 MB over the read and 327 over the reply; with 1 and 2, by 109 and 100.
With 1 alone against nothing (`KEYHOLE_PIECES=0`), the reply grew by 99 MB for 352.

The 8-bit file at the same load (`--ctx 262144 --ram-gb 18`, its Q8_0 head): 2,394 experts in VRAM
for 2,472.

**The speed, like for like.** One kept text (the new build's run with `--save`), both executables
from one folder, in turn, one job each: `KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0
KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 KEYHOLE_WARM=share $E run
$MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ram-gb 16
--batch 1024 --head $HEAD4Q --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin`, with
`--ctx 65536 --vram-gb 7` (the same 3,955 experts in both) and with `--ctx 262144` (the app's load):

| build | experts in VRAM | read, tok/s | written, tok/s | VRAM's share of the written picks |
|---|---|---|---|---|
| before, `--vram-gb 7` | 3,955 | 1,002.17, 1,026.23 | 106.48, 109.43 | 86.6% |
| this build, `--vram-gb 7` | 3,955 | 990.73, 1,046.82 | 108.52, 109.03 | 86.6% |
| before, the app's load | 4,970 | 1,004.69, 1,013.89 | 111.72, 113.37 | 90.6% |
| this build, the app's load | 4,821 | 1,022.37, 993.65 | 114.47, 110.86 | 90.1% |

The pieces cost nothing that two runs of one build do not differ by more. At this prompt of 10,000
tokens the 149 experts fewer moved half a point of the written picks to RAM and no speed that shows.

**The gates**, this build: the unit tests (175 passed, 0 failed); Flash-Next's 46 tokens `--still`,
`--batch 2` to `8` and `46` (`f6619eb5c28cdb77`, all 2,208 picks, KL 1.3e-9), moving
(`17824bbef4fa73ec`), `--batch 46 --trades 0` (`af0aea7703ac6ea4`), the budget of 8 and `--batch 49`
(`0887f49479e0968f`, all 2,352 picks), going back (`2ccb92608d152a86`; `44fb1d4e934ae8fc` at
`--vram-gb 5` with and without the head); Qwen4-35B-A3B's 46 tokens `--still` and `--batch 46`
(`c01cb1a95f03ab1d`, all 1,840 picks), unsloth's Q4_K_M (`60a33d67c58763ac`); `kbench rewrites`
("the same bits"). The other unsloth files' gates were not run.

**Not checked.** The speed deep in a long context, where the 149 experts fewer of the default spare
would show most; pictures (the vision part makes its own work); Flash-Next's experts at its loads
(its gates hold, and the load makes the same 263 MB ahead); a session with more encoders alive at
once than this one (deeper contexts, the scratch's own work): the watch shows any growth that comes
back. The blocks' sizes are this driver's; another GPU or driver was not tried. That 110 encoders
is the least that holds the session: 80 left 178 MB to grow, 110 left 43, more was not tried.

### 7. The spare once the session no longer grows: 0.6 GB (2026-12-08)

With section 6's build, the VRAM a session takes after the load is made at the load, so the same spare holds fewer
experts at the load and keeps them all through the session; before it, a spare of 1.2 GB was some 0.6 GB once a
session's first reply was written. Each model's loads, the build before section 6 (`13057a4` with the app's changes
since, which touch no engine file) and the build after it, both run from one folder:

```
# Qwen4-35B-A3B, the 4-bit-experts file, the flags of results/writing.md's head comparison, 8 tokens:
KEYHOLE_SPARE_GB=S KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 KEYHOLE_WARM=share \
  $E run $MQ4E $C/qwen4-35b/warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 8 --ctx 262144 --ram-gb 18 --batch 1024 --head $HEAD4Q
# Flash-Next, exact with its head, the code reply's kept text (results/drafting.md):
KEYHOLE_SPARE_GB=S KEYHOLE_HEAD_LIST=65536 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 \
  --no-wait 0 --head $HEAD --follow $C/qwen-engine/exact-code-250.bin
```

| build, spare | Qwen4-35B-A3B's experts in VRAM | Flash-Next's experts in VRAM | Flash-Next's code reply, written, tok/s |
|---|---|---|---|
| before, 1.2 GB | 4,970 | 2,356 | 64.10, 65.01, 64.24 |
| after, 1.2 GB | 4,821 | 2,261 | 63.08, 63.10 |
| after, 0.62 GB | 5,149 (section 6) | 2,471 | 65.83 |
| after, 0.6 GB | **5,161** | **2,478** | **65.00** |

At 1.2 GB, Flash-Next's code reply was written 2.1% slower than before, its VRAM holding 95 experts fewer, in two
rig jobs that ran the two builds in either order. At 0.6 GB, 1.5% faster than before (the mean of 65.00 and 65.83
against that of the three runs before), with 122 experts more; Qwen4-35B-A3B's load holds 191 more. Section 6's
session ended at the VRAM of the build before when its spare was 0.62. So the launchers and the app now leave 0.6 GB
(the app's setting goes by tenths); the app's "Room left on the GPU for other programs" keeps 1.2 for a program that
takes more, as a browser's video page did (section 2).

Not measured: a session's end at 0.6 GB (0.62 was the spare of section 6's served session), Flash-Next's growth
after its load (its load makes the same 263 MB ahead, and its gates hold), and the speed with a browser beside the
engine at the new spare.

### 8. What VRAM holds beside the experts and the keys at a full context's load (2026-12-08)

Deep in a long context the keys and values take the room of most of VRAM's experts, the CPU computes the rest at
RAM's rate, and a written pass waits some 3 ms for it; each expert's room that comes back (1.77 MB in the
4-bit-experts file) takes work off the CPU there. `KEYHOLE_VRAM_WATCH=1` now also prints, at the load, what VRAM holds
beside the experts and the context's keys and values, by part, as the load reckons it before it sizes the experts
(`layout.rs` `ledger`, whose sum is `beside`'s), and what was taken by then. Qwen4-35B-A3B's 4-bit-experts file as the
app loads it (the head's 4-bit copy, 16-bit keys, a context of 262,144, 18 GB of RAM, batches of 1,024, a spare of
0.6 GB), main `7d0d3e1`:

```
KEYHOLE_VRAM_WATCH=1 KEYHOLE_TIMES=1 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_KV16=1 \
  KEYHOLE_WARM=share KEYHOLE_SPARE_GB=0.6 $E run $MQ4E $C/qwen4-35b/warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 8 \
  --ctx 262144 --ram-gb 18 --batch 1024 --head $HEAD4Q
```

| part (as reckoned) | MB |
|---|---|
| the file's tensors in VRAM (the output matrix's 540 among them) | 2,540.8 |
| the batch's rows for 1,024 positions, but the indexer's scores | 449.7 |
| the indexer's scores, a row of 65,536 blocks a position of the batch | 268.4 |
| the indexer's pooled keys (10 layers) | 335.5 |
| the indexer's raw keys, in rings | 5.3 |
| the recurrent state, in its copies | 526.9 |
| the rotary table | 67.1 |
| the other tables | 12.2 |
| the head's tensors (its experts, all in VRAM, and its output matrix) | 772.9 |
| the head's cache of keys and values, its raw keys and its rows | 704.7 |
| all of it, as reckoned | 5,683.6 |
| made at the load for what a session's first requests take (section 6) | 38.5 + 224.4 |
| taken from the load's start until the experts are sized (22.0 before it) | 5,764.5 |

The reckoning comes out some 180 MB high against what was taken (the router, held in bf16, counts as the file's f32).
The load held 5,286 experts; 3,020 of them stand where a full context's keys and values go, so 2,266 stay at a full
context.

**Built: the head's raw keys in a ring** (`keep.rs` `head_ring`; `KEYHOLE_HEAD_RING=0`: as before). The indexer's raw
key of a position is read once, when its block of four is pooled (`k::IDX_POOL`). The model's attention layers keep
them in a ring of a run's positions and a block more (`k::raw_ring`, 1,028 positions here); the head's layer filed
every position's, 512 bytes a position, 134 MB at 262,144. It keeps the same ring now, and a checkpoint carries the
four keys of the head's block as it carries the layers' (`Qwen4::carried`), so that going back finds them. The head
writes the same keys and pools the same blocks: every bit is the same.

Two jobs, the two settings in turn and in either order, 600 tokens following the kept chat text (section 6's
command, `--ctx 262144` and the spare of 0.6 GB):

| | experts in VRAM at the load | at a full context | written, tok/s |
|---|---|---|---|
| `KEYHOLE_HEAD_RING=0` (as before) | 5,286, 5,289, 5,286, 5,289 | 2,266, 2,269 | 160.12, 155.35, 149.86, 144.26 |
| the ring (this build) | **5,362**, 5,365, 5,362, 5,362 | **2,342**, 2,345 | 157.78, 150.02, 152.22, 151.95 |

76 experts more, 3.4% more at a full context; in each job every run was slower than the one before, whichever it
was, and the two settings' means are 152.4 and 153.0 tok/s.

**Not built, the next largest.** The indexer's scores take a row of a context's blocks for every position a batch's
piece holds (268 MB at 262,144 and pieces of 1,024, 151 experts' worth), for a choice each position makes alone
(`k::IDX_SCORES`, `k::IDX_SELECT`): run over the piece in chunks of, say, 64 positions, scores and choice in turn,
they would take 17 MB with every bit the same and some 16 dispatches more a layer of a piece. That needs the two
kernels to take a chunk's place and the piece's dispatch to go chunk by chunk. The batch's other rows (450 MB) serve
pieces of 1,024 and their speed; the command memory (224 MB) holds a session's growth (section 6); the output matrix
and the recurrent state's copies are other work's.

Not run: the gates and the unit tests on this build (going back with the head is the gate the ring touches); the
written speed deep in a long context, where the 76 experts would show most; Flash-Next, whose head files the same
134 MB at 262,144.

## unsloth's GGUF files of Qwen4-35B-A3B on the engine: the gate, the distance from the 8-bit file, the speeds

### Slots of each layer's size: 5 to 9% on the files whose experts differ by layer (2026-12-06)

Every slot of VRAM was as large as the largest expert of any layer. UD-Q4_K_M's experts are 1.84,
1.90 and 2.30 MB by layer, so 17% of a slot of its layers 0 to 31 held nothing; UD-Q4_K_XL and
UD-Q5_K_XL are alike. Each shared buffer of VRAM now holds layers of one expert size, in slots of
that size (`engine/src/qwen4/layout.rs`: `slot_sizes`, `deal_by_size`), so the same bytes hold
more experts. The keys' room is still counted in slots of the largest expert, and a buffer's
first expert lies past it (`below`); the kernels step from an expert to the next by its layer's
slot (`quants.rs`, `EXPERT`; a batch's `units`), and the moves, the keys' room and the checkpoints
copy a slot of the layer's size. It applies where each size fills whole buffers and the batch's
rows are not lent (`KEYHOLE_LEND` keeps slots of the largest). A file with one expert size
(UD-Q5_K_M, UD-Q6_K_XL, UD-IQ4_XS, the IQ4_NL-experts file, Flash-Next) is laid out as before.
`KEYHOLE_SLOTS=0`: every slot the largest, as before.

`--vram-gb G` still counts experts of the largest size, so the gates pin the same experts and
print the same hashes (below). Without it, as the launch words and the app load, VRAM holds more.

**Like for like.** Each file follows the 600 tokens the IQ4_NL-experts file wrote after the
session-like prompt (`--save`, then `--follow`: every file writes that text and keeps every
token's logits, which costs each run alike some 10% of its speed). The 4-bit word's settings, a
context of 65,536, the build before and this one back to back in one rig job:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ctx 65536 --ram-gb 16 --batch 1024 \
  --head $HEAD4Q --follow KEPT.bin          # KEPT.bin: the same command on $MQ4E with --save KEPT.bin
```

| file, pair | experts in VRAM, before and now | VRAM's share of the written picks | the GPU's wait for the CPU's sums, ms a token | written, tok/s |
|---|---|---|---|---|
| UD-Q4_K_M, the old build first | 4,143 and 4,838 | 79.6% and 84.7% | 2.48 and 1.86 | 89.70 and **95.18** (+6.1%) |
| UD-Q4_K_M, the new build first | 4,143 and 4,838 | 79.6% and 84.7% | 2.20 and 1.69 | 92.14 and **97.07** (+5.4%) |
| UD-Q4_K_XL, one pair | 4,197 and 4,635 | 80.3% and 83.3% | 2.42 and 1.65 | 91.66 and **99.94** (+9.0%) |

- A pass of UD-Q4_K_M that checked one position took 13.4 and 13.2 ms for 14.1 and 13.9; of two,
  17.4 and 17.5 for 19.0 and 18.6; of three, 21.1 and 19.9 for 22.2 and 20.9.
- The distance from the kept text did not move: the same most likely token at 551 of 599
  positions either way, a mean KL of 5.97e-2 for 5.98e-2.
- The prompt was read 1% slower on UD-Q4_K_M (744.2 and 741.1 tok/s for 751.1 and 751.3): VRAM's
  experts take more of a piece's (expert, position) pairs (7,027 a layer for 6,716, at 0.98 us
  each), and the GPU is what limits the read. On UD-Q4_K_XL it went the other way in its one pair
  (757.6 for 730.6).
- The IQ4_NL-experts file loads and writes as before (5,388 experts both builds, the same text,
  106.03 and 107.79 tok/s in one pair).
- What the profile said before the change, on the old build: on each file's own text the files
  cannot be compared (UD-Q5_K_M 62.9 us an expert of the CPU's and UD-Q4_K_M 34.0: the passes of
  2 to 8 positions differ with the text); following one text UD-Q4_K_M takes 37 to 40 us. From
  RAM the CPU's kernel reads at the rate of a plain read of the same bytes with one input and with
  two (`kbench kq FILE 3 250 N`: UD-Q4_K_M's three groups 27.3 to 28.1, 28.3 to 30.1 and 33.7 to
  39.6 us an expert for reads of 28.3, 29.7 and 34.6; UD-Q5_K_M 32.8 to 37.4 with one input and
  35.6 to 36.8 with two, for 35.1 and 34.6). So the kernel was not what held these files back:
  it was how many of a token's picks fall to the CPU, which the experts VRAM holds decide.

**The gates on this build** (`results/README.md`, "The gates"): the unit tests 168 passed; the
`kquant` tests with the two fixtures as before (13 passed each, "the same bits", the GPU "within
1e-5"); the 8-bit file `c01cb1a95f03ab1d` a token at a time, `--batch 4` and `--batch 46`, and
its head's cache `eed15236e4922751`; the IQ4_NL-experts file `7b1ae35bde8da98a` (also `--batch
46`); UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac`
(also `--batch 46`), with experts moving `21dc5e3f7572de96`, and `--batch 46 --long 1
--scratch-from 1` `df8e07a8ebf5956c`; UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL
`5cf04e8ebdc5db2d` (both also `--batch 46`), UD-Q6_K_XL `0327825f23a1ce3d`; Flash-Next
`f6619eb5c28cdb77` (also `--batch 46`) and its `back` `2ccb92608d152a86`. Every load pinned its
hot set.

**The keys' room with slots of two sizes**, on UD-Q4_K_M (`KEYHOLE_ROOM_X=X` counts a position X
times for the room, so that the gate's few tokens reach the experts' slots; `--vram-gb 9 --still`
in each):

| check | what happened | result |
|---|---|---|
| `verify ... --ctx 32768`, X = 100, and with `--batch 46` | the keys reach slots 2 to 6; 20 experts move to other slots at each, none leaves | `60a33d67c58763ac`, the gate's hash |
| the same, X = 1,000 | the context fills; every expert in its way moves | `60a33d67c58763ac` |
| `verify ... --ctx 131072`, X = 1,000 | 40 steps of the keys to slot 41, experts move, none has left yet | `60a33d67c58763ac` |
| the same, X = 3,000 | the context fills and experts leave VRAM | all 1,840 picks, KL -6.7e-10, `13ffb46ad665b686` |
| `back $MU4 $C4/warm-wiki-300.bin $C/qwen-ref/code-tokens.bin --batch 4 --tokens 8 --at 40 --ctx 32768`, X = 100 | 5 steps of the keys, a checkpoint taken up again, the context started again | "the same bits at 9 of 9 rows", `a72705f942b1802a` |
| `back ... --ctx 131072`, X = 1,000 | 21 steps of the keys | "the same bits at 9 of 9 rows", `a72705f942b1802a` |
| `back ... --ctx 131072`, X = 2,500 | experts leave and come back when the context starts again | all 600 and all 1,600 picks, "the same bits at 9 of 9 rows", `d0b2c97494f4e6ce` |

Not measured: UD-Q5_K_XL's speed; a context past 65,536 in a run; a reply drawn as the server
draws; the batch's rows lent with these files; `back` on these files without the room's switch.

### Two more distances from the 8-bit file, and the loads against the catalog (2026-12-21)

The engine of release 0.1.22, one job at a time on the PC of `rig.json`, one run of each command unless a second is
named. Besides the variables above:

```
E=$C/release/target/release/keyhole-engine.exe                        # the engine of release 0.1.22
UNC=$MAIN/models/Qwen4-35B-A3B-Uncensored-GGUF                         # the uncensored copy's two files (results/writing.md)
# MQ8 and MFLASH: Flash-Next's 8-bit and IQ4_NL files, MQ4 and MQ4E Qwen4-35B-A3B's, as README.md defines them
```

#### The uncensored copy and Flash-Next, each against its own 8-bit file

As in "How far from the 8-bit file" above: the 8-bit file's exact run of 250 tokens after the code prompt and after the
prose prompt kept, the most likely token, no head, and the file with 4-bit experts following it. The engine prints, for
the 249 positions after the first, how many have the same most likely token in both files, and the mean of KL(8-bit
file ‖ 4-bit file):

```
KEYHOLE_TUNED=0 $E run $UNC/Qwen4-35B-A3B-Uncensored-Q8_0.gguf $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --save KEPT-CODE
KEYHOLE_TUNED=0 $E run $UNC/Qwen4-35B-A3B-Uncensored-Q8_0-experts-IQ4_NL.gguf $C4/warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 16 --follow KEPT-CODE
# the stock pair the same way, $MQ4 and $MQ4E, in the same sitting

KEYHOLE_MMA=0 KEYHOLE_SPARE_GB=0.6 $E run $MQ8 $WARMQ $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --save KEPT-CODE
KEYHOLE_MMA=0 KEYHOLE_SPARE_GB=0.6 $E run $MFLASH $WARMQ $F/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --follow KEPT-CODE
# each again with $F/qwen-ref-prose-tokens.bin for prose
```

Flash-Next's runs have the variables and flags of the words `qwen-q8` and `qwen-exact` (`chat.sh`): exact, 24 GB of
RAM, a long piece's products off the card's matrix units. `qwen-exact` drafts with the head, which does not change
exact mode's text; these runs did without it, as every distance on this page did.

| files | code: the same most likely token of 249, KL | prose |
|---|---|---|
| Qwen4-35B-A3B-Uncensored: the IQ4_NL-experts file from its 8-bit file | 244 (98.0%), 9.37e-3 | 239 (96.0%), 2.31e-2 |
| Qwen4-35B-A3B: the IQ4_NL-experts file from the 8-bit file, the same sitting | 240 (96.4%), 1.67e-2 | 243 (97.6%), 3.86e-2 |
| Qwen3.8-Flash-Next: the IQ4_NL file from the Q8_0 file | 242 (97.2%), 3.23e-2 | 232 (93.2%), 2.54e-2 |

- The stock pair's prose figure is this page's to the digit. Its code figure is the one of that file's own record
  (`results/writing.md`: 241 of 249, 1.68e-2), not the 1.37e-2 of the table above, whose kept 8-bit run was another
  day's (that table says so); the catalog's `kl` for the IQ4_NL-experts file is the table's 1.37e-2.
- The uncensored 8-bit file following its own kept code run: 249 of 249, KL 3.29e-13. Its load held 3,349 experts in
  VRAM for the kept run's 3,359, and a long piece's sums follow what RAM holds, hence not 0: the kept runs are what this
  build computes.
- The uncensored pair is nearer than the stock pair on both texts: 44% less KL on code, 40% less on prose. Each pair
  follows its own 8-bit file's reply, so the two rows differ in their replies as well as in their files. The uncensored
  file's expert gate and up matrices are the stock file's IQ4_NL bytes; its down matrices differ in 26 layers
  (`results/files.md`, "An uncensored copy in the 4-bit-experts layout").
- `results/files.md` measured Flash-Next the other way: the 8-bit file following the IQ4_NL file's kept replies, 234
  of 249 (94.0%) and KL(4-bit ‖ 8-bit) 8.04e-2 on code, 226 (90.8%) and 3.74e-2 on prose. Those are other replies and
  the KL the other way round, so the numbers do not compare one for one.
- Flash-Next's 8-bit file wrote the kept replies at 10.40 tok/s (code) and 8.99 (prose), 11.1% and 13.1% of the
  written picks read from the drive; each run took 71 and 56 s, its load included. The IQ4_NL file followed them at 29.90
  and 30.00 tok/s.

#### The loads against the catalog's counts

`app/models/catalog.mjs` gives each file `fit.vram`, the experts the records' loads held in VRAM on a 16 GB card at a
context of 32,768, and `app/fit.mjs` reckons a PC's RAM default, the experts left to the drive, and whether a file fits,
from it. Each start word of the catalog whose file is on this PC (the six Swift files other than IQ4_XS are not) was
started as the app's Measure starts its first run, writing 1 token for its 3,000: `plan` of `app/engine/modes.mjs` for
the word, `ramVars` of `app/fit.mjs` for this PC, a context of 32,768, the code prompt (`app/bench.mjs`, `runArgs`).
Just before each, the VRAM other programs held, read as Measure reads it (`othersNow`). The load line gives the count
and the VRAM used of the driver's budget:

| file | word | `fit.vram` | the load | difference | VRAM used of the budget, GB | other programs, GB | RAM asked, GB |
|---|---|---|---|---|---|---|---|
| UD-IQ4_XS | `qwen4-35b-iq4xs` | 6,159 | 6,359 | +3.2% | 14.90 of 15.52 | 1.11 | 10 |
| UD-Q3_K_XL | `qwen4-35b-q3kxl` | 6,422 | 6,607 | +2.9% | 14.84 of 15.53 | 1.08 | 10 |
| UD-Q5_K_M | `qwen4-35b-q5km` | 4,452 | 4,590 | +3.1% | 14.92 of 15.52 | 1.31 | 16 |
| UD-Q4_K_M | `qwen4-35b-q4km` | 4,372 | 5,209 | +19.1% | 14.80 of 15.51 | 1.13 | 16 |
| Q8_0-experts-IQ4_NL | `qwen4-35b-q4` | 5,400 | 5,779 | +7.0% | 14.72 of 15.52 | 1.22 | 11 |
| UD-Q4_K_XL | `qwen4-35b-q4kxl` | 4,411 | 5,020 | +13.8% | 14.87 of 15.52 | 1.12 | 16 |
| UD-Q5_K_XL | `qwen4-35b-q5kxl` | 3,885 | 4,387 | +12.9% | 14.92 of 15.52 | 1.10 | 19 |
| UD-Q6_K_XL | `qwen4-35b-q6kxl` | 3,885 | 4,020 | +3.5% | 14.92 of 15.44 | 1.03 | 19 |
| UD-Q2_K_XL | `qwen4-35b-q2kxl` | 8,046 | 8,351 | +3.8% | 14.91 of 15.49 | 1.18 | 8 |
| UD-IQ2_XXS | `qwen4-35b-iq2xxs` | 10,240 | 10,240 | 0 (all) | 14.45 of 15.55 | 1.27 | 8 |
| GSQ-RCO Q3_K | `qwen4-35b-gsq-q3k` | 8,187 | 8,477 | +3.5% | 14.95 of 15.55 | 1.06 | 8 |
| GSQ-RCO Q3_K_XL | `qwen4-35b-gsq-q3kxl` | 6,976 | 7,240 | +3.8% | 14.93 of 15.55 | 1.08 | 9 |
| GSQ-RCO Q4_K_S | `qwen4-35b-gsq-q4ks` | 6,095 | 6,284 | +3.1% | 14.88 of 15.42 | 1.18 | 10 |
| GSQ-RCO Q3_K_XXS | `qwen4-35b-gsq-q3kxxs` | 9,845 | 10,091 | +2.5% | 14.83 of 15.63 | 1.26 | 8 |
| GSQ-RCO IQ3_XXS | `qwen4-35b-gsq-iq3xxs` | 8,815 | 9,321 | +5.7% | 15.02 of 15.63 | 0.54 | 8 |
| GSQ-RCO IQ3_S | `qwen4-35b-gsq-iq3s` | 8,097 | 8,551 | +5.6% | 15.01 of 15.63 | 0.54 | 8 |
| GSQ-RCO Q2_K_XL | `qwen4-35b-gsq-q2kxl` | 9,584 | 10,155 | +6.0% | 15.03 of 15.63 | 0.54 | 8 |
| GSQ-RCO IQ2_S | `qwen4-35b-gsq-iq2s` | 10,240 | 10,240 | 0 (all) | 15.02 of 15.63 | 0.54 | 8 |
| Q8_0 | `qwen4-35b-exact` | 2,680 | 2,887 | +7.7% | 15.03 of 15.63 | 0.54 | 21 |
| Q8_0 | `qwen4-35b` (never waiting) | 2,680 | 2,964 | +10.6% | 15.02 of 15.63 | 0.54 | 21 |
| Uncensored Q8_0 | `qwen4-35b-unc-q8` | 2,680 | 2,848 | +6.3% | 14.98 of 15.52 | 0.55 | 21 |
| Uncensored Q8_0-experts-IQ4_NL | `qwen4-35b-unc` | 5,207 | 5,820 | +11.8% | 14.79 of 15.55 | 0.79 | 12 |
| Swift IQ4_XS | `qwen4-35b-swift` | 6,159 | 6,344 | +3.0% | 14.87 of 15.54 | 0.76 | 10 |
| Flash-Next IQ4_NL | `qwen` (never waiting) | 3,400 | 2,390 | −29.7% | 14.98 of 15.57 | 0.76 | 21 |
| Flash-Next IQ4_NL | `qwen-exact` | 3,400 | 2,201 | −35.3% | 14.93 of 15.57 | 0.83 | 21 |
| Flash-Next Q8_0 | `qwen-q8` | 1,800 | 1,649 | −8.4% | 14.92 of 15.56 | 0.79 | 21 |

Four of them loaded again a quarter of an hour later, other programs holding 0.67 to 0.82 GB: UD-IQ4_XS 6,397,
UD-Q4_K_M 5,298, UD-Q5_K_M 4,562, GSQ-RCO IQ3_S 8,409, within 1.7% of the first loads, the budget 15.53 to 15.59 GB.

Every file of Qwen4-35B-A3B whose experts do not all fit held more than the catalog says: 2.5% to 19.1% more, the most
on UD-Q4_K_M, UD-Q4_K_XL and UD-Q5_K_XL. Why was not looked into. Flash-Next's files held fewer: its two words with
the head 30% and 35% fewer, where this section's distance runs, without the head, held 3,198 and 3,519 experts of the
IQ4_NL file (batches of up to 1,354 and of up to 46), near the catalog's 3,400; the Q8_0 file, whose word has no head,
8% fewer: its loads for the code prompt held 1,649 here and 1,657 in the distance run, its load for the prose prompt
1,806, near the catalog's 1,800.

Then `fit(file, pc, ctx)` of `app/fit.mjs`, each file's object copied with the load's count as `fit.vram` (the catalog
not changed), against the same with the catalog's count: on this PC as `app/pc.mjs` reads it (33.91 GB of RAM, a card
of 17.16 GB), and on made-up PCs `{ ram, gpu: { bytes } }` of 16 GiB of RAM and an 8 GiB card, 24/8, 32/12, 32/16 and
64/24; at each PC's own context (Qwen4-35B-A3B's: 49,152 on the 8 GiB cards, 131,072 on the others), at 32,768 and
at 262,144.

`fits` changes for no file, on no PC, at none of the three contexts. The RAM default or the experts left to the drive
change in 178 of the 468 cases, by 1 to 3 GB but for one of 4 (below); 1 GB less in most. At each PC's own context
(blank: no change; GB):

| file (word) | this PC | 16/8 | 24/8 | 32/12 | 32/16 | 64/24 |
|---|---|---|---|---|---|---|
| UD-IQ4_XS | RAM 14 to 13 | | | | RAM 14 to 13 | |
| UD-Q5_K_M | | | | | | RAM 12 to 11 |
| UD-Q4_K_M | RAM 20 to 18 | drive 14 to 12 | drive 8 to 6 | drive 2 to 1 | RAM 20 to 18 | RAM 12 to 10 |
| Q8_0-experts-IQ4_NL | | | | RAM 20 to 19 | | |
| UD-Q4_K_XL | RAM 20 to 19 | drive 14 to 13 | drive 8 to 7 | drive 2 to 1 | RAM 20 to 19 | RAM 12 to 10 |
| UD-Q5_K_XL | | drive 17 to 16 | drive 11 to 10 | drive 5 to 4 | | RAM 15 to 13 |
| UD-Q6_K_XL | | | | | | RAM 15 to 14 |
| UD-Q2_K_XL | | | RAM 16 to 15 | RAM 15 to 14 | | |
| GSQ-RCO Q3_K | RAM 14 to 13 | | | | RAM 14 to 13 | |
| GSQ-RCO Q4_K_S | RAM 15 to 14 | | | | RAM 15 to 14 | |
| GSQ-RCO IQ3_XXS | RAM 10 to 9 | | | | RAM 10 to 9 | |
| GSQ-RCO IQ3_S | RAM 10 to 9 | | | RAM 15 to 14 | RAM 10 to 9 | |
| GSQ-RCO Q2_K_XL | RAM 9 to 8 | | | | RAM 9 to 8 | |
| Q8_0 (both words), Uncensored Q8_0 | drive 10 to 9 | | | | drive 10 to 9 | RAM 24 to 23 |
| Uncensored Q8_0-experts-IQ4_NL | RAM 16 to 15 | | | RAM 20 to 19 | RAM 16 to 15 | |
| Swift IQ4_XS | | | | | RAM 14 to 13 | |
| Flash-Next IQ4_NL (both words) | drive 45 to 47 | | | | drive 45 to 47 | drive 2 to 5 |
| Flash-Next Q8_0 | drive 105 to 106 | | | | drive 105 to 106 | drive 62 to 63 |

UD-Q3_K_XL, UD-IQ2_XXS, GSQ-RCO Q3_K_XL, Q3_K_XXS and IQ2_S change nothing there. At 32,768 and 262,144 the changes are
of the same kind and size, with one the other way: GSQ-RCO Q3_K_XXS on 24/8 at 32,768, RAM 12 to 16 GB. With more of
its experts in VRAM, whole slots of RAM hold the rest within that PC's room, so the reckoning no longer keeps each
expert at its own size (`KEYHOLE_RAM_ROOMS`) and asks for whole slots, which take more. With the counts of the second
loads the changes are the same but for a few cells at a whole GB's edge: UD-Q4_K_M leaves 1 GB less to the drive on
16/8 and 24/8 at 32,768 and 262,144 than with its first load's count; GSQ-RCO IQ3_S's RAM change on this PC and on
32/16 at their own context, and its drive's on 16/8 at 32,768, are gone; UD-IQ4_XS's drive on 16/8 at 32,768 goes
from 7 to 6.

#### An 8 GB laptop's count, and the VRAM other programs hold (2026-12-21)

A laptop of 16 GB (15.4 GiB as Windows counts it) with an RTX 3070 Laptop GPU of 8 GB beside the Radeon of its Ryzen 9
5900HS showed the app's Models page as a PC of a 16 GB card would see it. `app/pc.mjs` read the GPU from the registry
alone, and took the engine's answer (`keyhole-engine gpu`) only for an integrated GPU; that laptop's registry gave no
memory for the RTX, so the app had no GPU, its side bar named none, its VRAM bar was drawn on the engine's budget of
7.60 GB, and `app/fit.mjs` reckoned a 16 GB card for every file: UD-IQ4_XS fits with 10 GB of RAM, 6,159 experts in VRAM
at the load, an auto context of 131,072. The app's start of UD-IQ4_XS at 49,152 there, with the vision file and the
head, held 1,746 experts in VRAM, 5,826 in RAM (10 GB locked) and 2,668 on the drive (its side bar).

With the GPU read, the reckoning gave 1,118 at the load: the catalog's 6,159 less the 8 GiB the card lacks, at 1,703,936
bytes a slot (5,041). A load of the same file at 32,768 as Measure starts it, with other programs holding none of that
card's VRAM, held 1,731 (`app/tests/bench-runs/rtx-3070-laptop-write.txt`). The 613 experts between them are about
1.04 GB: the catalog's counts carry the VRAM the records' card had in other programs' hands, 1.11 GB in the loads above.
`app/fit.mjs` now moves a count by what this PC's own other programs hold (`gpu.others`, read as Measure reads it, while
no engine runs) against 1.0 GB, the same where they are not measured. The figures it gives for UD-IQ4_XS, in `node`
with `fit()` of `app/fit.mjs` and `{ ram: 15.4 * 2 ** 30, gpu: { bytes: 8 * 2 ** 30, others } }`:

| on that laptop, at 49,152 | experts in VRAM at the load | with the context full | RAM default | drive |
|---|---|---|---|---|
| no GPU read, as the app saw it | 6,159 (a 16 GB card's) | 4,981 | 10 GB | 0: fits |
| the GPU read, other programs not measured | 1,118 | 0 | 10 GB | 7 GB |
| the GPU read, other programs holding none | 1,705 | 527 | 10 GB | 7 GB |
| its own load, 1,746 (`fitHere`, this PC's loads.json) | 1,746 | 568 | 10 GB | 6 GB |

The same reckoning keeps its 1 GB more for the RAM default and no longer for whether a file fits: UD-IQ2_XXS's 10,240
experts take 9.5 GB, the laptop leaves 10, and the page said "reads 1 GB from the drive" (its `need` of 11 GB, and a
drive figure of at least 1). Without the GPU's memory the reckoning no longer stands in a 16 GB card: no file fits or
not, the context is 32,768, the RAM default what the PC leaves.

Not checked: a laptop whose RTX drives its screen (other programs then hold its VRAM, which the app now reads); the
counts of loads at other contexts on that laptop; cards other than these two.

#### Not checked

- The distances once only, on two texts, with the most likely token; the uncensored pair against the stock pair on
  the same reply; Flash-Next's head with `--follow`; answers to tasks.
- The loads at contexts other than 32,768, with settings other than the app's defaults, on another card, and through
  the app's own Measure (its plan and flags were run from a terminal here).
- Why the loads hold more experts than the catalog's counts, and whether the catalog should take them.

#### What did not work

Nothing failed: every `--save` and `--follow` ran to its end and every load to its first token.

### RAM where VRAM holds every expert (2026-12-23)

A Radeon 890M that may use 17 GB, in a PC of 31 GB, held all 10,240 experts of UD-IQ2_XXS in its memory at a context of
32,768, and 8 GB of the PC's RAM were locked for experts all the same
([issue 28](https://github.com/iTroy0/Keyhole/issues/28), Keyhole 0.1.22). RAM then holds copies of experts that the GPU
computes from its own memory: nothing reads them.

**Why.** The app reckons what a load will hold before it starts one. On an integrated GPU where every expert fits, with the
context full too, it asks for two layers' experts and 1 GB instead of its floor of 8 (`app/fit.mjs`). It reckons from the
catalog's `fit.vram`, the experts the records' 16 GB card held, less the slots a full context's keys take. Of UD-IQ2_XXS that
card held all 10,240, with room left: the count is the file's own, not the card's, and the keys taken from it (1,471 slots at
32,768) left 8,769, so that no card near 16 GB could ever hold them all. This PC's own last load did not mend it: a load that
held them all, and said of none that it leaves, was reckoned the same way. The Models page also said that PC lacked 3 GB of
RAM to load the file, against the floor of 8. And the engine locked what it was asked for, whatever its load then found.

**What changed.**

- The engine, once VRAM is sized: where VRAM holds every expert, the store gives back the slots it does not need, before an
  expert enters one (`Store::shrink`, engine/src/store.rs; engine/src/qwen4/open.rs). `--ram-gb` is then the most, not the
  amount. What stays: for each layer, as many as the most any shared buffer loses to a full context's keys (a layer may lose
  all that its buffer does, and a piece keeps every layer an equal share of RAM), a batch's two layers, and twice a pass's
  moves. Where one expert is not in VRAM, nothing is given back.
- The app: the catalog gives the two files whose every expert the records' card held the experts that card had room for
  beside a full context's keys (`room`): 12,200 for UD-IQ2_XXS (its load above left 0.50 GB of the budget past the spare,
  550 experts, beside 10,240 and the keys' 1,471 slots, rounded down) and 10,800 for GSQ-RCO IQ2_S (9,971 stay of a load
  below, of a budget of 15.65 GB, and 1,351 slots of keys, less 464 experts for 0.46 GB: other programs held 0.54 GB beside
  the load above, of 15.63, where the reckoning takes 1.0). It is used
  only to tell whether every expert fits. A load of this PC's own that held them all, none said to leave, counts as such.

`fit()` of `app/fit.mjs` for that PC, `{ ram: 31 * 2 ** 30, gpu: { bytes: 17e9, integrated: true } }`, UD-IQ2_XXS at 32,768:
RAM 8 GB before and 2 now, the RAM it lacks to load 3 GB before and 0 now. Over 356,400 made-up cases (every file of the
catalog, 9 sizes of RAM, 11 of a GPU's memory, integrated or not, other programs' VRAM, 8 contexts, with and without a load of
this PC's own) the reckoning differs from release 0.1.24's only where VRAM holds every expert with the context full.

**On the reference PC**, whose 16 GB card holds every expert of UD-IQ2_XXS at the load at each context below. The
engine before this change and with it, with the app's variables:

```
KEYHOLE_TUNED=0 KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
  $E run $MAIN/models/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N --ctx CTX --ram-gb G --head $HEAD4Q --draft 8
```

RAM locked for experts as the engine says it; the working set is the process's, as `engine watch` reads it from Windows while
the reply is written. One run each; the replies are drawn, so their speeds are of different texts.

| context, `--ram-gb` | experts that leave VRAM as it fills | locked for experts, GB: before, now | working set, GB: before, now | prompt read, tok/s: before, now | written, tok/s: before, now |
|---|---:|---:|---:|---:|---:|
| 32,768, 8 (the code prompt, 400 tokens) | 0 | 8.00, **0.71** | 10.05, 2.70 | 2,010, 1,997 | 267.2, 264.1 |
| 32,768, 2 | 0 | not run, 0.71 | not run, 2.70 | not run, 2,117 | not run, 266.6 |
| 65,536, 8 (60,000 tokens read, 1,500 written) | 1,444 and 1,384 | 8.00, **4.14** | 10.43, 6.51 | 2,038, 2,038 | 245.9, 245.2 |

No token's pick was read from the drive in any of them (0.0 a token, as the engine rounds it). A read of 16,384 tokens at
32,768: 2,015 and 2,057 tok/s before and 1,992 and 2,083 now at `--ram-gb 16`, in both orders, and 2,081 before and 2,039 now at
8, one run each. Other loads with the change: at 262,144 with `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1` and 8 GB, the old positions' pool
takes 3.69 GB, and of the 4.31 left for experts 2.75 stay (812 leave); GSQ-RCO IQ2_S at 32,768 keeps 3.08 of 8 (269 leave);
UD-IQ2_XXS at 65,536 with `KEYHOLE_RAM_ROOMS=1` 3.32 of 8. With `--vram-gb 9` (8,386 experts in VRAM) all 8 GB stay.

**The bits.** `$E verify` of UD-IQ2_XXS with every expert in VRAM (`--ctx 32768 --ram-gb 8`, no `--vram-gb`), a step at a time and
with `--batch 46`, with `--still` and without: `7e46e979f69dbdfb` in all four, before (room for 7,370 experts in RAM) and with the
change (544). The gates print what they print: UD-IQ4_XS `ccedd55e2892fec9`, UD-IQ2_XXS `acb35a8928417615`, the 8-bit file
`e93550f604997915`, each a step at a time and with `--batch 46`; Flash-Next `16771c64595339a2`, and with experts moving
`a18b7017a82183b6`.

**What did not work.** Room for just as many experts as leave in all, a batch's layers and the moves: at a context of 131,072
with 100,000 tokens read (4,920 of the 10,240 leave) 6.05 of the 8 GB stayed, and the reply of 1,500 tokens read 0.3 picks a
token from the drive, where the engine before read 0.1. With each layer given the most a buffer loses, that load keeps the
whole 8 GB.

**Not checked**: an integrated GPU, for which this was made: the 2 GB the app asks for there and what the engine then keeps
were run on a card of its own alone; Linux, where the same calls give the pages back (their test on their own passes there, a
load was not run); a PC where the RAM could not be locked; which of the two causes, a layer's share or the copies RAM no
longer holds, the 0.3 picks came of. An integrated GPU with memory the BIOS set aside for it has that memory beside the RAM
the system counts, and the reckoning still takes it out of that RAM: the PC above is given 5 GB for experts where it has some
20, which matters for a file whose experts do not all fit its GPU.

## Qwen3.8-Flash-Next: numbers

### What routing looks like: flat weights, half-predictable picks

For ideas that would read fewer experts or read them earlier. From the lab's check file
(the experts' input and the picks at every layer of 46 tokens) and the 48 routers read
from the model file; no model run, no rig. The script recomputes the picks first and
finds the check file's at 100% of (token, layer).

```
python lab/qroute.py MFLASH C/model-check-qwen.bin C/qwen-engine/warm-wiki-1200.bin
```

| The ten experts of a layer, heaviest first | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| share of the layer's weight | 22.6% | 14.8% | 11.5% | 9.7% | 8.5% | 7.6% | 7.0% | 6.5% | 6.1% | 5.8% |

- **The weights are flat, so no expert can be skipped for being light**: 90% of a layer's
  weight needs 8.8 of the ten, in every layer. An idea that would have read fewer experts
  ("leave out the light ones") is dead before it was built.
- **The router is flat beyond the ten as well**: the ten hold 14.3% of the weight over
  all 512 experts, and the eleventh would add 0.75% where the tenth holds 0.83%. Which
  experts make the cut near rank ten is close to a coin toss. That is why rounding
  changes a tenth of the picks (above), and it suggests that replacing an expert that is
  not in memory by the next best one that is (never waiting) changes little here. To be
  measured on answers, not assumed.
- **A pick that memory does not hold is not a light one**: with the tiers as the warm-up
  leaves them, the picks not held are 29.6% of picks and carry 27.6% of the weight; 26%
  of them are among their layer's three heaviest. So "the misses do not matter" is false,
  and a mode between exact and never waiting suggests itself: wait for the SSD only when
  the missing expert is heavy, replace it when it is light.
- **A layer's picks can be half told one layer early**: the next layer's router applied
  to this layer's experts' input finds 63% of the next layer's ten (80% with a guess of
  20, 90% with 40); two layers early 54%, four 48%. Reading ahead on a guess of ten would
  hide about two thirds of exact mode's waits at the price of about as many wasted reads.
- 46 tokens of one text; the shares by rank barely move between layers, the rest may.

### 24 GB of RAM for the experts instead of 20

The launchers' setting since 2026-11-25. The runs, one rig job, 100
tokens after the code prompt:

```
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 100 --ctx 32768 --ram-gb 24 [--no-wait 0]
```

| | experts RAM holds | exact, tok/s | experts a token read from the SSD | the SSD's part | never waiting, tok/s | picks stood in for |
|---|---|---|---|---|---|---|
| 20 GB | 7,201 | 19.8 | 28 to 29 | 20.4 ms | 29.5 | 6.8% |
| 24 GB | 8,642 | **21.1** | 23.0 | 17.0 ms | **31.7** | 4.8% |

The memory locks, and 24.6 GB were free again after the run. The replay of recorded
routing had said 6.1% of picks from the SSD would become 4.0% (`lab/qtiers.py`); measured:
5.9% to 4.8%. Never waiting gains twice: it is faster and nearer to exact, with a third
fewer stand-ins. It leaves about 7 GB for Windows and everything else while the model
runs.

### Exact mode's SSD part: what was gained, and what the drive will not give

The aim here is exact mode's speed, and its largest part was the wait for the
SSD. The repeats at 24 GB of RAM, 250
tokens, one rig job a pair (2026-11-25).

```
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24 [--no-wait 0]     (prose: C/qwen-ref/prose-tokens.bin)
```

| 250 tokens at 24 GB | exact before | exact now | a token now, ms: GPU, SSD, CPU | never waiting now |
|---|---|---|---|---|
| after the code prompt | 20.9 tok/s | **21.5** (another run: 22.3) | 20.4, 15.7, 10.2 | 31.7 |
| after the prose prompt | 20.3 | **21.6** (22.2) | 18.0, 13.8, 14.3 | 29.2 |

**What stays in the engine:** a layer asks for its missing experts the moment its picks
are known, computes the experts memory holds while those are on their way, and computes
the late ones last (the sum is still added in pick order: no number changes, the gates
are as they were). 3 to 4 ms of the SSD's part.

**What is left is the drive.** A layer that misses n experts waits 0.23 + 0.47 n ms: an
expert is 2.76 MB and the drive gives 4 GB/s for one and 5.8 for ten
(`ssdprobe MFLASH --ram-gb 4 --secs 3 one each2 each3 each5 layer`). The store adds
nothing (5 us from a read's end to the waiting thread). A token misses 25 experts in 16
layers at 24 GB (33 at 20 GB): 16 x 0.03 + 25 x 0.47 = 12.2 ms computed, 12.4 to 15.7
measured.

**What was tried, measured and taken out again** (not repeated; its commit 3d06bc9
holds the code):

| idea | result |
|---|---|
| a file with each expert in one piece (68 GB on C: were allowed for it) | **not written**: one read of 2,764,800 bytes takes 0.77 to 0.85 ms where three of 921,600 take 0.70 to 0.79. The time is bytes over the drive's rate, however they are asked for |
| reading ahead on the next layer's router | the router finds the picks (62% of the next ten) but not the misses: of the experts it names that RAM lacks, 18 to 31% are then picked. Reading 5 a layer ahead: 20.3 tok/s for 21.6; 10 and 10 two layers ahead: 14.0 for 20.3 |
| guessing from what the same token used last time | 2.2 of 25.6 misses caught for 11.8 reads (simulated) |
| reading ahead the router's runners-up (its 11th to 20th, recorded with `KEYHOLE_SCORES`), in the drive's idle time | 10 to 17% fewer waits if a read ahead never delays a waited one (+4 to 6%); -0.1 to +0.2 tok/s at best with what the drive measured for a waited read beside reads ahead; replayed (`results/archive/placement-history.md`, 2026-11-27) |
| other rules for what leaves RAM | at best 10% fewer reads (uses that fade); a later study found 14% (`results/placement.md`: uses that fade, weighed against the time unused), to be built. With foreknowledge 60% fewer: most misses are experts RAM had and let go, and nothing tried tells which to keep (`python lab/qram.py C/qwen-long/wiki-2150-routing.npz 1000`) |

So the estimate made before (the SSD's part under 8 ms, 26 to 28 tok/s exact) was
wrong: the wait is not a matter of when reads are asked for but of how many bytes the
drive must deliver, and that follows from how many experts memory holds.

**What would move it:** more experts held (20 to 24 GB of RAM took 33 misses a token to
25; the keys and values of old positions kept in RAM would give VRAM 1.6 GB, 580 experts);
a second drive carrying half of each expert (0.47 n would become about 0.24 n if it is as
fast: computed, not measured; it would need 68 GB written to F:, which is not to be done);
and, outside this PC, memory: with 64 GB of RAM nearly every expert a text uses would be
held and exact mode would run at never waiting's speed. Also seen: over a long reply VRAM's
share falls (62% over 250 tokens, 47% over 900), since a step moves nothing into VRAM: 4
ms a token of CPU by then (a step moves experts since the next section).

### Real sessions: a reply starts with the wrong experts in VRAM

Every speed above is of a reply that continues the text of its prompt (code after code,
prose after prose). A session of Claude Code is not like that: the model reads a tool
result and then writes something of another kind. The run, 2026-11-26, after a
real session had written at 22 to 27 tok/s where the code reply gives 34:

```
KEYHOLE_TIMES=1 $E run MFLASH WARMQ C/qwen-keep/chat.bin --tokens 150 --ctx 32768 --ram-gb 24 [--no-wait 0]
```

(`chat.bin`: the keep study's hand-built session of 10,000 tokens in the model's chat
format: a system prompt with tools, questions, calls, results (a shell script, lines of a
document, Rust, Python), answers. The 150 tokens the model then wrote were a further tool
result of numbered Rust lines.)

| after 10,000 tokens of a mixed session | the prompt | 150 tokens written | picks from VRAM, RAM, SSD | a token, ms: GPU, SSD, CPU |
|---|---|---|---|---|
| exact | 87.7 s, 114 tok/s | **16.0 tok/s** | 24.1%, 67.5%, 8.3% (39.9 reads) | 19.2, 22.8, 19.7 |
| never waiting | 89.6 s, 112 tok/s | **23.3 tok/s** | 20.0%, 79.7%, 0.3% (7.4% stood in) | 19.6, 1.9, 20.8 |
| for comparison, 250 tokens after the code prompt, exact / never waiting | | 23.2 / 34.0 | 66%, 28%, 5% | 18.1, 13.8, 10.3 |

- **The long context itself costs little:** on the GPU's clock the layers up to their
  picks take 17.4 ms at 10,000 positions where they take 14.9 at 1,600 (the attention over
  its 2,051 selected positions and the selection): 2.4 ms a token.
- **The loss is the experts' places.** VRAM serves a fifth to a quarter of the picks
  instead of two thirds, so the CPU computes twice as many experts (16.6 to 19.9 ms a
  token at 46 to 48 us each) and exact mode reads 40 experts a token instead of 25. A
  batch's piece sets VRAM by its own counts, the model then writes text of another kind,
  and a step's two moves a token catch up slowly (300 moves in 150 tokens, of 2,680 slots).

**What should VRAM hold when the model writes?** Replays of recorded routing, no clock
(the scratch scripts on the keep study's recordings; VRAM 2,560 slots, a layer
keeping its number of slots):

- *Counting recent tokens more does not help much.* Texts cut at many places, the hot set
  chosen at the cut, VRAM's share of the next 150 tokens' picks: by the last piece's
  counts (today) 45.3% on the session, 58 to 62% on code, prose and a document; by counts
  fading to half in 100 tokens 48.3% and 58 to 65%; by the next 250 tokens' own counts,
  which nobody knows, 60.7% and 67 to 73%.
- *Keeping what the model's own turns used does.* The session replayed as a server sees
  it (what is not an assistant turn arrives as prompt pieces whose batch trades by its
  counts; the ten assistant turns, 1,083 tokens, are written with a step's moves), VRAM's
  share of the written picks:

| rule for the hot set | share of the written picks | of each turn's first 50 tokens |
|---|---|---|
| today: a piece trades by its counts; two moves a token written | 33.3% | 31.0% |
| the same without moves; with four moves | 29.2%; 36.2% | 29.4%; 32.2% |
| a piece trades nothing; two moves (the warm-up's hot set to begin with) | 30.2% | 29.6% |
| the warm-up's hot set, never changed | 9.8% | 10.2% |
| **after a piece: the experts written tokens used most, then the piece's; two moves** | **42.6%** | **43.9%** |
| half the slots by what was written, half by the piece | 38.0% | 38.5% |
| VRAM set once to what all the turns will use (nobody knows it), pieces trade nothing | 48.1% | 49.5% |
| the same start, today's pieces | 33.3% | 31.0% |

  Nine points, about 1.7 ms of a token at 38 us a pick moved from the CPU to VRAM, and a
  warm-up recorded from what the model writes in sessions would give the first replies
  what the later ones learn (the encyclopedia warm-up gives a reply 10%). One session of
  ten short turns, hand-built: a direction, not a number to quote. To be built in the
  batch's trades and measured on a scripted conversation.

**Built: places in VRAM kept for what written tokens used** (main e544fb3). In a piece's trades every expert a written token used outranks every expert
none used, and among them the count decides; a step's moves are unchanged
(`KEYHOLE_WRITTEN=0`: the old trades; `KEYHOLE_TURNS=1`: at each prompt, where the tokens
written before it found their experts). The scripted session (`results/clients.md`, "A
scripted session"), never waiting, one run each way and the short one:

| the scripted session, never waiting | VRAM's share of the written picks | written, tok/s | reading |
|---|---|---|---|
| the old trades | 35.5% (a request: 40.7 34.2 34.2 36.8 33.8 38.4 45.8) | 24.9 | 46.4 s |
| written uses first | **40.6%** (40.9 59.9 33.0 44.2 37.2 41.9 42.1) | 25.5 | 43.5 s |
| written uses first, the first five requests, again | 40.8 60.0 34.3 53.4 | 25.5 | 39.0 s (40.1 s before) |

- **It is less than the replay above promised** (42.6 for 33.3), and the study says so.
  The reply after the 2,107-token file finds 59.9% for 34.2: that is the case the rule is
  made for. A reply of another kind than what was written before it finds no more than
  before (33.0 for 34.2).
- Five points of the picks are 24 experts a token moved from the CPU (47 us) to VRAM (8):
  about 1 ms of 40, which is the 2% the speed shows, inside what two runs differ by.
- Where a request's share is high the speed is: the second request wrote at 27.3
  tok/s with 60.0% of its picks in VRAM, where it wrote at 23.7 with the old trades.

**The study of the same question: it is the moves, not the rule** (a lab study,
`results/archive/placement-history.md`, main 18181f0; a replay over ten sessions, two real ones
among those held out; counts, nothing on the rig; its first rows run twice).
VRAM's share of the written picks, sessions held out and the real session:

| | held out | the real session |
|---|---|---|
| never waiting as it is: a step moves nothing | 28.6% | 16.4% |
| exact as it is: 2 moves a token | 41.3% | 47.5% |
| 4 moves a token | 45.6% | 52.9% |
| **8 moves a token** | **50.0%** | **57.0%** |
| 8 moves, with written uses first in a piece (the rule built above) | 51.5% | 57.0% |
| a hot set chosen with hindsight for each reply | 61.1% | 54.9% |

- **Never waiting, a step moves nothing, and that was decided on the wrong benchmark:**
  on the reply that continues its code prompt VRAM already serves 60 to 66% and moves
  gained nothing (32.7 tok/s without, 31.9 and 32.3 with 2 and 4). In a session the hot
  set a tool result leaves is never corrected through the reply: 16% of the picks from
  VRAM through replies of 231 to 4,096 tokens, in the mode the launcher starts.
- What is counted hardly matters once the moves are there: the rule built above adds 1.5
  points at 8 moves, a rule by the kind of token 1.4, other scores for a step half a point.
- The warm-up file does not matter under today's rule (0.3 to 0.5 points at 8 moves). A
  rule by kind whose counts are seeded from 1,000 written tokens of other sessions gives
  a coding session's first reply 17 to 19 points and takes 14.6 from a session of another
  kind: specified in the study, not recommended before the moves are measured.
- **Built: a step moves experts when never waiting too, 8 a token** (main
  a21edf9; exact mode keeps 2). The scripted session, never waiting, one run each and a
  second at the new default:

  | moves a token | VRAM's share of the written picks | written, tok/s | picks stood in for |
  |---|---|---|---|
  | 0 | 40.1% | 25.7 | 9.8% |
  | 4 | 47.4% | 26.5 | 9.6% |
  | 8 | 49.7% | 27.3 | 8.9% |
  | 8, the default, again | 52% (a reply 49.3 to 61.2) | 26.0 (a request 24.8 to 27.6) | 6.0 to 9.4% a reply |

  **About one token a second: real, and less than the replay promised** (28.6 to 50.0% of
  the picks), because places kept for written uses had already raised the start to 40%.
  Ten points of the picks are 2.3 ms of a token's 38.9. 16 moves gave no more. The mode's
  check on the replies of record, 0 and 8 moves: the same most likely token as exact at
  244 and 240 of 249 positions (code), 233 and 233 (prose). The leavers are read back
  behind the next token's own reads (at once they held the drive: 3.0 ms a token for
  1.0). Exact mode at 8 moves is slower on every request: each leaver is a read on a
  drive the token waits for.
- In a session never waiting stands in for 6 to 10% of a reply's picks, where the code
  reply of record has 5.3%: the status window shows it.

## Where a prompt's time goes, and what could halve it

### The drive by read size: one matrix a read stays (2026-11-29)

The question: a piece of 1,024 reads most experts of a layer, and a tensor holds a layer's gates (or
ups, or downs) one after another, so many of a piece's reads are neighbours in the file. On
Ornith-1.5-122B's file, whose matrices are 1.77 and 2.58 MB, the same drive gave 6.12 GB/s with eight
reads in flight (`results/archive/ornith.md`, "The engine on the 122B"), where the run of record's reads of
0.92 MB get 3.39 (`results/writing.md`, the seventh pass). Would neighbours read together, each
matrix into its own slot, give more bytes a second? Measured with `ssdprobe` on the model's file,
unbuffered as the store reads; outputs in `results/cache/drive/` (not shipped). Nothing in the engine
changed, so no gate was run. No control was run.

```
P=ssdprobe/target/release/ssdprobe.exe     # cargo build --release --offline --manifest-path ssdprobe/Cargo.toml
bash $MAIN/rig.sh WHO 120 $P $MFLASH --secs 3 raw8x1 raw8x16 raw8x2 raw8x8 raw8x4 scat8x1 scat8x16 scat8x4 scat8x2 win1 win3 raw8x1 raw8x16   # a1
bash $MAIN/rig.sh WHO 120 $P $MFLASH --secs 3 raw8 part16x2 raw16 part8x2 part32x4 raw12 part16x4 raw8x2 raw4 raw8                              # a2
```

`rawNxK`: N threads, each reading K neighbouring matrices of one tensor at once, from a random first
one; `scatNxK`: the same reads, each matrix into a place of its own as slots in RAM would hold it
(ReadFileScatter: every page straight into its place, a page two matrices share copied once);
`partNxP`: one of P pieces of a matrix a read. Each figure is one phase of 3 s, the sizes in
alternation within each job, the two jobs three minutes apart.

**In short:**
- **Neighbours read together halve the drive's rate on this file.** Eight reads in flight give 3.61
  GB/s at one matrix a read (0.92 MB), 1.94 at two, 1.55 at four, 1.51 at eight, 1.57 to 1.66 at
  sixteen. Read into their own places they give the same at each size (3.62, 1.89, 1.55, 1.69): the
  cost is the read's size, not where it lands. Not built: the store keeps one matrix a read.
- **The same bytes in flight in reads of one matrix are twice as fast**: 16 reads of 0.92 MB give 3.89
  GB/s, where 8 of 1.84 MB give 1.94. Depth gives a little: 12 in flight 3.71, 16 in flight 3.89 (8%
  over 8); halves and quarters of a matrix at the bytes in flight of 8 whole ones 3.75 and 3.54.
- **The store already gets that rate in a piece**: the run of record's piece of 1,024, by the fifth
  pass's log of 2026-11-28, kept the drive busy 10.10 of its 10.2 s, 99% of that with 8 reads in flight,
  at 3.53 GB/s, idle 0.06 s. The piece of 330 stood idle 0.69 of its 4.8 s, in 66 gaps of 10 ms on
  average, the longest 17 to 19: about one a layer, and as long as the GPU's part of such a layer up
  to its picks (20.9 ms on its clock before the seventh pass, 17.3 since), so by their size between
  layers, which only a read-ahead further ahead than the next layer would fill.
- **The drive gives this file less than it did**: 3.61 GB/s today to the reads that gave 4.43 (4.06 to
  4.70) on 2026-11-27 (`results/writing.md`), and 4.6 to 4.8 in the engine's pieces on 2026-11-26
  (section 1). Not heat, not the volume's layout (below). **It is the file as it lies in the drive**: a
  fresh copy of 8 GB of it reads at 6.6 GB/s, single matrices and pairs alike, where the same bytes of
  the file give 3.4 to 3.6 and 1.5 ("A fresh copy", below).

#### The drive by read size

At eight reads in flight (`a1-probe.txt`, `a2-probe.txt`):

| a read | as one read into one buffer, GB/s | each matrix into its own place |
|---|---|---|
| one matrix, 0.92 MB | 3.61 (a1, last), 3.61 (a2, last) | 3.62 |
| two neighbours, 1.84 MB | 1.94 (a1), 1.94 (a2) | 1.89 |
| four, 3.69 MB | 1.56 | 1.55 |
| eight, 7.37 MB | 1.51 | |
| sixteen, 14.75 MB | 1.57, 1.66 (a1, last) | 1.69 |

By depth, and by pieces of a matrix (`a2-probe.txt`):

| reads in flight, of | bytes in flight | GB/s |
|---|---|---|
| 4, a matrix | 3.7 MB | 2.91 |
| 8, half a matrix (0.46 MB) | 3.7 MB | 3.12 |
| 16, a quarter (0.23 MB) | 3.7 MB | 3.16 |
| 8, a matrix | 7.4 MB | 3.32 (its first second 2.96), 3.61 |
| 16, half a matrix | 7.4 MB | 3.75 |
| 32, a quarter | 7.4 MB | 3.54 |
| 12, a matrix | 11.1 MB | 3.71 |
| 16, a matrix | 14.7 MB | **3.89** |
| 8, two neighbours | 14.7 MB | **1.94** |

Where the reads fall barely matters today: eight reads of a matrix within 1 GB of the file gave 3.72,
within 3 GB 3.62, across all of it 3.61 (`win1`, `win3`; on gpt-oss-120b's file on 2026-11-25 it was
4.87 within 1 GB against 3.1 to 3.6 across it, `results/archive/engine.md` section 13).

**What a piece would have joined**, an estimate from the records' counts, not measured: a piece of
1,024 reads some 267 experts a layer from the drive (12,819 in the code prompt's first piece, section
1). If they fell at random among a layer's 512, an expert's neighbour would be read in the same piece
about half the time: runs of some 2.1 experts, joined reads of 1.9 MB on average, which this file
gives at about half the rate of single ones.

#### The drive under the run of record's prompt

The fifth pass's log of the run of record (`results/archive/reading-history.md`, "A short read, part by part")
read again with `ssdlog.py`, which now says how long the drive stood idle between a part's first read
and its last (`a2-2-ssdlog.txt`):

```
python -I ssdprobe/ssdlog.py results/cache/tokens/a2-2.ssd --at 19.70 29.867 34.807
```

| part | GB read | the drive busy | its rate then; 8 in flight | idle |
|---|---|---|---|---|
| the load | 32.97 | 10.70 of 11.9 s | 3.08 GB/s; 86% of that time | 1.16 s, in 206 gaps of 1 to 9 ms |
| the piece of 1,024 | 35.69 | 10.10 of 10.2 s | **3.53**; 99% | 0.06 s |
| the piece of 330 | 15.10 | 4.12 of 4.8 s | 3.66; 96% | **0.69 s, in 66 gaps of 1 ms or more, the longest 17 to 19 ms** |
| 200 tokens written | 17.79 | 5.24 of 5.4 s | 3.39; 95% | 0.13 s |

#### The drive itself

- `ssdprobe/nvmehealth.ps1 -Drive 2` (the volume's drive, a 2 TB NVMe drive): 44 C (sensors 44 and 28),
  no minute above its warning temperature and no throttle event of either level in its life;
  `nvmequery.ps1 -Drive 2`: in its full-power state (PS0); PS0 to PS2 operational at 6.5, 5.8 and
  3.6 W with no exit latency, PS3 and PS4 idle, exiting in 10 and 45 ms; a host memory buffer of 40
  MiB, its own memory none. 689 GB of the volume's 2,000 are free.
- `ssdprobe/extents.ps1`: Flash-Next's file of experts, 102.0 GB in 66 extents (median 208 MB), was
  written on 2026-11-25 between 14:36 and 15:43; the 122B's, 75.8 GB in 8 (median 457 MB), on
  2026-11-28 between 16:36 and 17:20. Neither is fragmented on the volume.
- **A slow start after the file was left alone**: a job's first phase ran its first one or two seconds
  at 1.02 to 1.04 GB/s some 20 and 8 minutes after the file's last read (`a1-probe.txt`,
  `a3-check.txt`), at 2.96 two minutes after (`a2-probe.txt`), and at 3.2 to 3.7 from then on. Power
  states that exit in 45 ms at most do not explain seconds; not studied further. A prompt served after
  a pause would meet it; the run of record does not, as its load reads first.

#### A fresh copy

Bytes 46,999,273,472 to 54,999,908,352 of the shard that holds the experts (8.00 GB, 8,236 of their
matrices) were copied in order, unbuffered, in writes of 64 MiB (6.2 s; 3 extents), and a minute later
read by the same phases as the same bytes of the file, in turn in one job (`b1-copy.txt`,
`b2-fresh.txt`): single matrices at 8 in flight 6.61 and 6.63 GB/s against 3.57 and 3.39, pairs at 8
6.49 and 6.49 against 1.50 and 1.47, single matrices at 16 6.66 and 6.65 against 3.82 and 3.59.
Ornith-1.5-122B's file, written a day before, gave 5.46 to 5.81 by the same phases (its own matrices
of 1.77 MB at 16 in flight, half of one at 8, pairs at 8; its first phase, its own at 8, 4.32: 2.86,
4.46 and 5.63 by second). So the halved rate and the cost of larger reads are this file's, as it lies
in the drive, not the drive's or the store's; a copy read two minutes after its writing may still sit
in the drive's fast cache, so the day-old file's 5.5 to 5.8 is the safer figure for a rewritten one.

```
bash $MAIN/rig.sh WHO 150 $P $MFLASH --span 47:55 --copy results/cache/drive/span.bin write              # b1, then a minute of quiet
$P $MFLASH --span 47:55 [--copy results/cache/drive/span.bin] --secs 3 raw8 | raw8x2 | raw16             # b2: one run a phase, in turn
$P $MORN --secs 3 raw8 part8x2 raw8x2 raw16                                                             # b2, after them
```

#### The file written anew

Then the whole of it. The experts' shard (`Qwen3.8-Flash-Next-IQ4_NL-00002-of-00002.gguf`,
102,037,963,584 bytes) was copied in order beside itself with `robocopy . rewrite-tmp FILE /J` (unbuffered,
the size set first; 80 s, 1.28 GB/s), compared with the file byte for byte (`cmp`: the same, 239 s), and
put in the file's place; the file as it was downloaded keeps its bytes under another name. Nothing in
the engine changed (main `e1917da`'s build). One rig job a few minutes later:

```
$E verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still
for mode in "--no-wait 0" ""; do
  $E run $MFLASH $WARMQ engine/fixtures/qwen-code-prompt.bin --tokens 150 --ctx 32768 --batch 1024 --ram-gb 24 $mode
done
```

| | the file as downloaded (the day's runs on the same build and its neighbours) | written anew |
|---|---|---|
| the gate | `f6619eb5c28cdb77`, loaded in 20.6 to 24.4 s | `f6619eb5c28cdb77`, 18.8 s |
| the code prompt read, never waiting | 84.6 to 93.0 tok/s (seventeen runs) | 145.34 tok/s |
| the reply after it, never waiting | 43.2 to 46.2 tok/s | 48.08 |
| the code prompt read, exact mode | 85.6 and 91.2 | 146.87 |
| the reply after it, exact mode | 20.9 and 21.2 | 31.25 |
| the same a quarter of an hour later, never waiting: read, written | | 147.21, 48.16 |
| the same two and a quarter hours later (07:33), after a session of 106 requests on the file | | 136.75, 47.60 |
| exact mode with its drafting head, as `qwen-exact` starts it (`--head MTP`): read, written | 15.1 to 15.9 s for the prompt (85 to 90 tok/s), 24.5 to 26.0 tok/s written (2026-11-27, "In the launchers' modes" above) | 136.41, **40.31** (45 passes, 3.33 tokens a pass, 105 of 111 drafts kept) |

A prompt reads two thirds faster, exact mode writes half again as fast, the default mode a tenth
faster, with the same bytes and so the same output. With its drafting head exact mode now writes
at 40 tok/s, about what the never-waiting mode wrote before. The drive was the floor of a piece, and the floor
moved. Each figure on the right is one run, minutes after the copy was written: the 8 GB copy's doubt
(the drive's fast write cache) holds for it too, and the 122B's day-old file, at 5.5 to 5.8 GB/s, is
the safer guide to where this settles. No control was run.

#### The other large files

The same question for two more files on the same drive, each by one run of the engine with the
store's log (`KEYHOLE_SSD_LOG=FILE`, then `python -I ssdprobe/ssdlog.py FILE`):

- **The 8-bit file** (`Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf`, 163 GB, downloaded two days
  after the 4-bit one), as `qwen-q8` runs it (`$E run $MQ8 $WARMQ engine/fixtures/qwen-code-prompt.bin
  --tokens 60 --ctx 32768 --batch 1024 --ram-gb 24`): its load read 33.44 GB at 5.24 GB/s (5.64 with
  eight reads in flight), the prompt at 52.80 tok/s, the reply at 11.95. It is near a fresh copy's rate
  already, and was left as it is.
- **gpt-oss-120b's file** (`gpt-oss-120b-MXFP4.gguf`, 63 GB, five days old), in its gate's run (`$E
  verify $M120 $C/wiki-120b.bin $C/model-check-120b.bin --still`): the load read 31.25 GB at 2.58 GB/s
  (2.62 with eight reads in flight, 3.48 with three: larger reads slower, as on Flash-Next's file), the
  run after it at 3.15. Written anew the same way (`robocopy /J`, 38 s; `cmp`: the same bytes, 122 s),
  the same job: 5.01 and 5.20 GB/s, the gate's hash `9a9fa6ab5cf22dd9` as before. Exact mode (`$E run
  $M120 $C/wiki-120b.bin $C/prompt-0.bin --tokens 60`), before and after: loaded in 24.3 and 17.6 s, the
  94-token prompt read at 13.09 and 30.06 tok/s, 60 tokens written at 13.28 and **19.12 tok/s**.

So two of the three large files that the engine reads experts from had come to read at half the
drive's rate, and one had not; their ages (five, four and two days) are the one thing that tells them
apart here. Each figure is one run. No control was run.

#### Not done, not checked

- **Joined reads in the store**: not built, by the first table.
- **A deeper line for a piece's reads** (16 in flight: 3.89 GB/s for 3.61 in the probe, at most 8% of
  a piece's drive time): not built. A written token's waited read takes longer the more reads fly
  beside it (`results/writing.md`), and a store that cannot tell a piece's reads from a token's
  would need a rule that keeps a token's reads at 8.
- The engine's own log of today's run of record, and the neighbours a piece's calls queue, counted:
  the probe answered first.
- What the rewritten file gives a day or more after its writing, and what made the downloaded file
  slow: "The file written anew", above, was measured within minutes. On the 8 GB copy neither joined
  reads nor a deeper line gave anything (pairs 6.49, 16 in flight 6.66, for 6.62 at 8 single matrices).
- Ornith-1.5-122B's downs by read size (the probe reads its gates, ups and Q4_K downs: 1.77 MB each).
- Every figure is one phase of one run.
- No control was run.

## The GPU's part of a written token, kernel by kernel

### A prompt's tail and a long read: where the hot set goes

Not kernels either: what a real session's logs and my runs show; one cure built and
measured (a short piece trades nothing), and **one cause I gave in the first version of this
section taken back** (below, "A long read").

**A prompt's tail of 19 to 59 tokens takes 0.7 to 1.5 s** (a real session: 19 tokens in
0.93 to 1.29 s, every request). A tail is a batch's piece. What its layers spend, from the
scripted sessions' server logs (`pieces.py` over `e2-session-*.server.log`; medians, ms a
layer):

| the tail's tokens | pieces | until the picks are read | the moves and the shared expert | the CPU's experts | the 48 layers, s: least, median, most |
|---|---|---|---|---|---|
| 19 | 8 | 2.5 | 4.0 | 8.4 | 0.64, 0.71, 0.91 |
| 27 | 3 | 2.7 | 3.4 | 8.3 | 0.65, 0.67, 0.72 |
| 32 | 19 | 3.5 | 4.2 | 16.5 | 0.87, 1.09, 1.70 |
| 40 | 14 | 3.8 | 4.7 | 19.3 | 0.98, 1.35, 1.60 |
| 59 | 11 | 4.8 | 0.6 | 25.8 | 1.37, 1.50, 1.56 |

A piece is routed exactly (what the drive holds is read and waited for, where a written token
stands in for it), and it trades experts into VRAM by its own picks. The first 400 tokens of
the code prompt read in pieces of N, from the warm-up's hot set (`h15-tails.txt`, one run
each):

| pieces of | tok/s | experts moved into VRAM | the picks VRAM held |
|---|---|---|---|
| 8 (they go as a step does) | 33.5 | 100 | 12.2% |
| 19 | 25.2 | 8,887 | 71.8% |
| 40 | 30.6 | 7,807 | 77.1% |

A piece of 19 moved 423 experts, 1.2 GB, on the evidence of 19 tokens, and steps of 8 read the
same text faster with an eighth of its picks in VRAM.

**A cure tried: a piece of fewer than 256 positions trades nothing** (`--trades N`, 0 for
the way before; one condition in `piece`, a commit of its own). Its picks still count for
the steps' moves that follow (`recent`). Pieces of 256 positions or more trade as before
(what written tokens used first, then the piece's own counts): the cure does not reach them.
- **Exact mode's bits** (`h23-trades.txt`): `--still` f6619eb5c28cdb77; with moves a token at a
  time 17824bbef4fa73ec and 88 moved, as before (steps trade as they did). The gate as one
  batch of 46 without `--still` then gives the `--still` hash, f6619eb5c28cdb77, because its
  piece moves nothing; with `--trades 0` it gives af0aea7703ac6ea4 and 939 moved, as before.
  Both were predicted before they were run.
- **What it gives a tail** (the scripted session's short form, the way before and the cure on
  one build, one run each; `h23-short-before.txt`, `h23-short-after.txt`): the two tails of 32
  tokens are read in 1.24 and 1.03 s for 2.05 and 1.34. Their layers' "moves and the shared
  expert" are 0.1 ms a layer for 10.0 and 1.9; the picks need not be run a second time for
  newcomers (2.7 and 2.6 ms a layer for 4.3 and 3.7). A read's last piece of 59: 0.1 for 1.1.
- **What it does not show: a faster reply.** The two runs wrote the same first two replies
  (98 and 81 tokens; VRAM 49.5% of their picks both times, then 60.6% for 61.2%) and parted
  at the third (255 tokens ended by a call for 384 cut at the limit), so the replies after
  the tails are other replies: 146 tokens at 29.4 tok/s with 49.3% of their picks in VRAM,
  where the way before had 77 tokens at 26.8 tok/s and 54.0%.
- **What a tail's trades do, and why the cure may cost the reply after it.** A piece ranks a
  layer's experts by `standing`: the conversation's written uses first, the piece's own picks
  second. While a reply is written its steps move into VRAM what was used lately (8 a token);
  the tail before the next reply then puts back each layer's most written experts of the
  whole conversation (the tail after a reply of 384 tokens moved for 10.0 ms a layer, the one
  after 77 tokens for 1.9). With the cure the next reply starts from what the last reply's
  steps left. Which of the two serves it better these two runs cannot say: the one pair of
  replies that is the same text either way differs by 0.6 points in favour of the trades
  (after a last piece of 59, which moved little), and the pair after the tail that moved
  much is of two texts.
- **The proof: the same session in exact mode**, where a reply's text does not depend on
  what memory holds (`lab/session.sh qwen-exact short` with `--moves 8`, the steps' moves of
  a never-waiting session; `h23-exact-before.txt`, `h23-exact-after.txt`, one run each). The
  five replies are the same either way (102, 87, 232, 149 and 384 tokens). **The reply after
  the tail has 46.4% of its picks in VRAM with the cure for 46.9% (149 tokens, 15.0 tok/s
  for 14.8)**; the one after a last piece of 59 has 56.7% for 56.8%; the two whose reads
  trade either way have 45.6% for 45.7% and 43.1% for 43.1%, which is what two runs differ
  by. The tails are read in 1.23 and 1.05 s for 1.56 and 1.43 (their moves 0.1 ms a layer
  for 6.8 and 4.1). Not shown by it: the last reply's share, which the server prints only at
  the next prompt; it wrote its 384 tokens in 28.93 s for 28.15, where the four before it
  are 0.3 to 1.9% faster with the cure, and the same work differs by 1.3% between the runs.

So a tail's trades cost 0.3 to 0.8 s and give the reply after them half a point of its
picks in VRAM, some 0.04 s on 149 tokens: the cure is made the default (`--trades 0` is the
way before).

| request | read, tokens | read s: before, cure | written, tok/s: before | written, tok/s: cure | VRAM's share of the reply's picks: before, cure |
|---|---|---|---|---|---|
| 1 | 1,365 | 15.45, 14.94 | 98 at 29.9 | 98 at 31.3 | 49.5%, 49.5% |
| 2 | 2,107 | 16.59, 16.02 | 81 at 30.6 | 81 at 32.1 | 61.2%, 60.6% |
| 3 | 634 | 6.03, 5.63 | 384 at 26.0 | 255 at 30.2 | 46.7%, 46.5% |
| 4 | 32 | 2.05, 1.24 | 77 at 26.8 | 146 at 29.4 | 54.0%, 49.3% |
| 5 | 32 | 1.34, 1.03 | 82 at 32.5 | 298 at 28.7 | not printed (the session's last) |

Requests 1 to 3 do the same work either way (their pieces are of 256 positions or more, but
for the 59), so their read seconds show what two runs differ by: 0.4 to 0.6 s on 6 to 16 s.

**A long read: the cause I gave was wrong.** 60 tokens after a prompt of 16,458 are written at
20.2 tok/s where the same build writes 39.2 after a prompt of 1,354: VRAM holds 24.7% of their
picks for 68.2%. I wrote that this was the read's last piece of 74 tokens re-ranking VRAM by
its own counts. With that piece trading nothing the same run gives 18.7 tok/s and 23.0%
(`h23-trades.txt`): **the short last piece is not the cause.** What stands is the module
documentation's own sentence: what VRAM holds when a reply starts is what the prompt before
it left, each layer's most picked experts of the last piece that traded.
- **What this prompt can show:** that 16,458 positions read in batches load and run, what the
  layers up to their picks cost there (10.5 ms a token), and that 60 tokens which RAM and
  VRAM were not ready for are written at half the speed: a quarter of their picks in VRAM,
  16.5% in neither, 18 ms a token waiting for reads.
- **What it cannot show:** what a real long read costs the reply after it. The prompt is one
  encyclopedia text six times over. I take it, without having looked at the 60 tokens, that
  the model goes on with the text's beginning a seventh time: a passage that the last piece
  read (the text's end) says little about. After a real file or a tool's result the reply is
  the model's own text, and a piece leaves in VRAM what the conversation's written tokens
  used before it ranks its own picks (`standing`). The real sessions are the evidence for
  that case (the next section), not this run.

### Exact-size memory: 122 experts for every mode

**What was lost.** wgpu-hal sets gpu-alloc up so that a buffer under 32 MiB that is not
transient goes to its buddy allocator: a block of the next power of two, in a chunk of twice
the block (gpu-alloc 0.6.2, `allocator.rs` and `buddy.rs`; wgpu-hal 24.0.4,
`vulkan/adapter.rs`: `dedicated_threshold: 32 * mb`; read in the vendored sources).
`MemoryHints::Manual` sets the chunks' sizes only. It showed when the 4-bit copies of 22.5 and
16.9 MiB took 32 MiB each: 549 of the switch's 944 MB were gone, 3,026 experts in VRAM where
3,224 fit. Without any switch a router of 2.5 MiB took 4, a recurrent layer's state of 3 MiB
took 4, a batch's row of 10 MiB took 16: 381 MB by the list of buffers below.

**What was built.** `Gpu::own` makes a buffer as `Gpu::host` makes its own: a Vulkan buffer on
an allocation of exactly its size, handed to wgpu and zeroed there (wgpu takes a buffer it did
not make for written: `create_buffer_from_hal`, wgpu-core 24.0.5). `Gpu::storage` uses it for
a buffer of 1 to 32 MiB while the flag `Gpu::own` is set, and `Qwen4::open_with` sets the
flag for its load and clears it before it returns. gpt-oss never sets it.
- **Such memory is never freed** (wgpu frees the buffer, not the allocation). So it is only
  for buffers that live as long as the model: the rule stands at `Gpu::own`. The hot set's
  buffers, which the load drops and makes again when the budget shrinks, are made with wgpu's
  memory whatever their size. The flag was first left set after the load (main 1e8a03a):
  anything made later with the model's Gpu and dropped, as the vision encoder makes its
  buffers for every picture, would have kept its VRAM. Found by reading before the encoder
  was joined; main 39f168b clears it.
- **It gives 337 MB, 122 experts**, of the 381 MB of rounding: 13 MB are the 400 buffers under
  1 MiB, left with wgpu, and the 470 allocations of a buffer's own cost some 31 MB at the
  driver, about 65 KB each (the driver's figures are printed to 10 MB). The gates' load
  (context 64) uses 13.72 GB for 13.95.
- **The same bits**: `verify --still` f6619eb5c28cdb77; with moves 17824bbef4fa73ec and 88
  experts moved, the recorded count, because `--vram-gb 9` pins the gates' hot set at 3,255
  experts either way. (The repeat added the head's gate, `back` and the budget-of-8
  file.) Where nothing pins it the hot set is 122 larger and a run follows it, as it follows
  free VRAM already.

## Which experts RAM should keep on Qwen3.8-Flash-Next, and what the warm-up file is worth

### The rule, its state and its work

Keep for every expert a count of its uses in which a use counts 1 and fades to half in 400
tokens, and the token of its last use. An expert's worth is

    (1 + count)^2 / (1 + tokens since its last use)

and of RAM's experts the one worth least leaves; a newly read expert is scored like any
other, so one that came for a single pick may be the next to go. (In the script:
log2(1 + count) - 0.5 log2(1 + unused), the same order.) `lab/qkeep.py`'s `Faded`.

- **State:** two numbers an expert, 24,576 experts: under 200 KB. `tiers.rs`'s `Recent` is
  this count already (with a half-life of 32 tokens, for the moves): a second one of 400.
- **Work:** a pick adds 1 and stores the token (480 a token). Once a token, at its start:
  the worth of RAM's 8,642 experts, one multiplication and one division each, and the
  lowest few dozen in order as that token's victims, skipping any the token has used by
  then. The store today scans every slot for the oldest at each read, 25 times a token;
  this is one scan a token. Deterministic if ties go to the lower expert number.
- **How the two numbers were chosen** (`tune`, tuning texts only, mean reads): half-lives
  100, 200, 400, 800, 1,600 with the best power each: 20.2, 19.4, **19.0**, 19.1, 19.2;
  at 400 the powers 0.125, 0.25, 0.5, 1: 20.4, 19.2, **19.0**, 19.4. Flat near the choice.
- **What the replay simplifies:** it lets experts go at the end of a token, as many as the
  token read; the engine would name them at the token's start. A victim picked again in
  the same token is then a read: under 0.1 a token by the comparison with `qtiers.py`
  above, which lets an expert go at each read.
