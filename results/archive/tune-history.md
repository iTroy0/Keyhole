# Tune, and the kernels' shapes: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [tune.md](../tune.md).

## Tune for this card: `keyhole-engine tune` on the reference PC

### The runs

```
KEYHOLE_TUNE_FILE=$C/tune.json $E tune $MUX --json --head $HEAD4Q --ctx 32768 --ram-gb 16
```

57 s in all. The search: 10.4 s, 285 kernels compiled and timed, one proposal, `q5k@2048=built` (Q5_K's batch product
of attn_qkv_gate as built, where AMD's set has `1x1x16g128/ahead/from41`: 147.2 us a weighted piece for the default's
166.3 in the search's timing). The verdict: 421 passes writing 960 tokens and 54 pieces reading 13,110 tokens (18 of
the pieces by the three arms, in 6 cycles) in 29.7 s, the bits the same under both sets (994 lines of hashes); writing
-0.12% (noise 0.29%) of 134 runs compared, reading -1.39% (noise 0.43%) of 18: the defaults are best here, written as
`checked`. The JSON lines on standard output, the progress cut to its first and last lines:

```json
{"event":"start","version":"0.1.20","model":"Qwen4-35B-A3B-UD-IQ4_XS","card":{"name":"AMD Radeon RX 7900 GRE","vendor":4098,"device":29772,"driver":"AMD proprietary driver 26.12.1 (LLPC)","subgroups":0},"mode":"tune","step":0,"steps":2,"said":"Qwen4-35B-A3B-UD-IQ4_XS (AMD Radeon RX 7900 GRE, driver AMD proprietary driver 26.12.1 (LLPC)) searches this card's kernel shapes, then judges them in a session"}
{"event":"searching","step":1,"steps":2,"unit":"kernels","done":1,"total":106}
{"event":"searching","step":1,"steps":2,"unit":"kernels","done":106,"total":106}
{"event":"deciding","step":2,"steps":2,"unit":"tokens","done":0,"total":14070}
{"event":"deciding","step":2,"steps":2,"unit":"tokens","done":14070,"total":14070}
{"event":"verdict","step":2,"steps":2,"state":"checked","writes":{"gain":-0.0012,"noise":0.0029,"runs":134,"kept":false},"reads":{"gain":-0.0139,"noise":0.0043,"runs":18,"kept":false},"kept":[],"said":"the defaults are best here: writing -0.1% (noise 0.3%), reading -1.4% (noise 0.4%) of the GPU's time saved","searched":{"kernels":285,"seconds":10.4,"proposed":["q5k@2048=built"]}}
{"event":"done","state":"checked","said":"the defaults are best here: writing -0.1% (noise 0.3%), reading -1.4% (noise 0.4%) of the GPU's time saved","exit_code":0}
```

The same command, other runs of the same day:

| Run | Search | Proposed | Verdict |
|---|---|---|---|
| the verdict's first form (each piece read once, by the arm of its place in its text) | 7.6 s, 216 kernels | `q5k@2048=built` | writing -0.0% (noise 0.2%), reading +0.6% (noise 0.4%): the defaults are best |
| the first form, without `--json` | 9.4 s in all | nothing | the search alone: the defaults are best (no session run) |
| the first form | 8.8 s, 216 kernels; 43.8 s in all | `q5k@2048=built` | writing +0.1% (noise 0.1%), reading +0.4% (noise 0.2%): the defaults are best |
| pieces at one depth, each judged alone | 10.5 s, 285 kernels; 57.1 s in all | `q5k@2048=built` | writing -0.1% (noise 0.3%), reading -1.2% (noise 0.3%): the defaults are best |
| pieces at one depth, each judged alone | 10.4 s, 285 kernels; 56.5 s in all | `q5k@2048=built` | writing -0.1% (noise 0.3%), reading -0.6% (noise 0.4%): the defaults are best |
| this verdict (pieces by cycles), the one above | 10.4 s, 285 kernels; 57 s in all | `q5k@2048=built` | writing -0.1% (noise 0.3%), reading -1.4% (noise 0.4%): the defaults are best |

The search proposed `q5k@2048=built` in five runs of six: in `kbench reads`' way it is 144 to 155 us a weighted piece
for the default's 164 to 167, a close call that its second timing takes or not. In the session its reading was within
1.2% of the defaults' either way, under the 2% a part must gain, and the verdict of pieces read at one depth puts it
below them ([negative-results.md](../../docs/negative-results.md#tuning-a-cards-kernel-shapes)).

**The second stage**, as a card of no known family gets it:

```
KEYHOLE_TUNED=0 $E tune $MUX --part search --neighbours --out S.json --head $HEAD4Q
```

117.4 s, 1,587 kernels; proposed `q5k@2048=built` and `down=8x8x4g128` (the experts by expert's down in Q4_K, 120.7 us for
139.0). The tune leaves the second out of the verdict: a session's pieces of 300 positions and less never take the
experts by expert (pieces of 512 and more do). No step shape and no VRAM experts' shape beat AMD's set on this card, the
card it was measured on.

**`--check`** of a tune file holding `q8:260x8192@4=2x2a2` and `q5k@2048=built` as a `tuned` entry (written by hand),
after its first load was killed (below):

```
KEYHOLE_TUNE_FILE=$C/tune.json $E tune $MUX --check --json --head $HEAD4Q --ctx 32768 --ram-gb 16
```

45.7 s in all (the load, the session, the bits): writing -0.1% (noise 0.3%), reading -1.3% (noise 0.3%): the defaults
are best here, and the entry became `checked`, judged against this engine's defaults, no longer new, the marker gone.
With the verdict's first form the same check had given writing +0.6% (noise 0.5%), reading -0.1% (noise 0.2%); with
this verdict (pieces by cycles), of the same entry judged against this engine's defaults and not new: 47 s, writing +0.2%
(noise 0.3%), reading -1.2% (noise 0.6%), `checked`.

### The verdict at one depth, and its noise

The verdict with the defaults as both sets (`SET.json` `{"step":"","read":"","kq":""}`):

```
KEYHOLE_TIMES=1 KEYHOLE_GUESS=0 KEYHOLE_KVRAM=0 KEYHOLE_PAIRS=0 KEYHOLE_TUNED=0 KEYHOLE_HALVES=0 $E tune $MUX --part verdict --out OUT.json --set SET.json --head $HEAD4Q --ctx 32768 --ram-gb 16
```

(the variables are those `tune` gives its verdict), with the build before this verdict and this one, back to back:

| Verdict | Session | Pieces: ms of the GPU's work a run, by arm | Writing | Reading |
|---|---|---|---|---|
| the first form: each piece read once, the arm by its place in its text | 19.5 s, 7,662 tokens read | 113.9, 124.7, 121.5 | -0.16% (noise 0.25%) of 133 | +0.30% (noise 0.46%) of 17 |
| every piece by the three arms at one depth | 49.5 s, 22,986 tokens read | 121.0, 120.9, 120.9 | -0.23% (noise 0.30%) of 134 | +0.03% (noise 0.11%) of 54 |
| every third piece so, each judged alone | 29.7 s, 13,110 tokens read | 127.0, 127.0, 126.9 | -0.15% (noise 0.34%) of 134 | +0.01% (noise 0.14%) of 18 |
| every third piece so, by cycles of three (this verdict) | 30.4 s, 13,110 tokens read | 127.0, 126.8, 126.8 | -0.06% (noise 0.30%) of 134 | +0.06% (noise 0.28%) of 18 |

In the first form the defaults' first arm always read a text's first piece, at position 0, and the others deeper ones,
whose attention costs more: its pieces took 8.6% less of the GPU's time than the same defaults' second arm, and the
noise it measured was of the depths it was given, not of the PC. A piece read by every arm from the same position
takes the same time under each, within 0.1%; a third of the pieces so tells 2% as well (0.14% of noise) in 20 s less of
session than all of them. Judged a piece at a time, though, a first read dearer than its repeats (moves that land,
caches) makes a gain that is not there: the candidate reads first in a third of the pieces and the defaults in two
thirds, and the median of the pieces' ratios is of the two thirds, so a first read 4% dearer gives a false gain of
1.96%. Judged by cycles, each arm reads first, second and third once a cycle, and that cost is in every arm's sum
alike; the reading noise of the six cycles is wider (0.28%), as Student's t has it for so few. The noise of the first form was one draw of the distance between two medians; this one is
the width of the gain's interval from the runs' own spread. Before each timed run started without the commands made
ahead, the first form gave writing -1.24% (noise 1.12%): the runs after a change of set had lost theirs and the others
had not ([negative-results.md](../../docs/negative-results.md#tuning-a-cards-kernel-shapes)).

The same with the kernels as built as the defaults and AMD's sets as the candidate (the three switches at `0`, the
candidate AMD's step set, its read set without `gate`, `down` and `built`, and its experts' set): writing +7.03% (noise
0.73%) of 134 runs, reading +10.37% (noise 0.85%) of 18, the bits the same: both parts would be kept. Judged a piece at
a time +7.43% (noise 0.80%) and +11.15% (noise 0.63%); the first form gave +7.91% (noise 0.09%) and +11.53% (noise
0.55%).

A first read 4% dearer than its repeats, the candidate no faster, runs 0.3% apart (made-up runs, verdict.rs
`a_first_read_s_own_cost_is_no_gain`): no gain kept and none above 0.5% in 400 verdicts, where each piece judged alone
gave more than 1% in every one.

### Through keyhole-cli

`keyhole-cli tune` (app/tune/command.mjs) runs the same tune with the file's drafting head, warm-up and switches as a start
takes them, at a context of 32,768, inside rig.sh (`KEYHOLE_RIG_HELD=1`: the rig is the job's) with the tune file kept
apart:

```
KEYHOLE_RIG_HELD=1 KEYHOLE_TUNE_FILE=$C/tune.json node app/cli.mjs tune qwen4-35b-iq4xs --models models --share
KEYHOLE_RIG_HELD=1 KEYHOLE_TUNE_FILE=$C/tune.json node app/cli.mjs tune qwen4-35b-iq4xs --models models --json
```

The first: 71 s in all, the search 18.5 s over 285 kernels, proposing `q8:260x8192@4=1x4a8` and `q5k@2048=built`; the
verdict `none`, "could not tell, the PC was busy; nothing changed": writing -0.25% (noise 0.36%, 125 runs), reading +0.14%
(noise 1.12%, 18 runs), the reading's noise over the 1% under which "the defaults are best here" is kept; nothing was
written, and `--share` printed the report and its link. The second, a few minutes later: the search 10.6 s over 285
kernels, proposing `q5k@2048=built`; the verdict `checked`, writing -0.13% (noise 0.34%), reading -1.47% (noise 0.73%):
the entry was written, and `engine inspect --json` of the file then said `"tune": "checked"` with that entry as
`tune_entry` (its date, driver, verdict, and the defaults it was judged against), and `"tune_covers": false` for the
8-bit file. The progress came as the engine's JSON lines, passed through unchanged with `--json`, and as short lines on
standard error without it. (Both runs were of the verdict's first rule, before its decision by intervals.)

A third run with `--share`, on the engine whose verdict is decided by its intervals: 54 s in all, the search 10.5 s over
285 kernels, proposing `q5k@2048=built`; the verdict `checked`, writing -0.17% (noise 0.39%, 125 runs), reading -0.37%
(noise 0.60%, 18 runs), both parts decided, the session not extended (`extensions` 0); the entry written, and the report's
table gave each part's decision beside its gain.

### Not checked

- Another card itself: every card of no known family above is this card under another PCI number, whose shapes are
  this card's; on another card the shapes that win, the search's time and the noise are its own.
- A crash during a first load with a new tune: the load was killed instead, which leaves the marker as a crash does.
- Ctrl+C in a console and SIGTERM: the tune's own handler (it passes the stop to its part, waits for it, then says it
  stopped) was not reached by a real signal; the caller's stop file, which takes the same path, and a kill were.
- A GPU that hangs in a new tune's first run (the marker kept where a stop finds the GPU still busy), and a process
  killed while it held the tune file's lock (the system lets go of it).
- NVIDIA's cards, a GPU under Linux, a laptop on battery, a busy PC (on made-up runs and with the test build's jitter
  alone, above).
- A real session that runs to the verdict's cap and ends "could not tell": its words are checked on made-up judgments
  (`a_verdict_comes_to_a_state`); a run to the cap takes longer than a rig job may on this PC.
- How long the search takes with a cold driver cache: these runs followed others of the same kernels.
- The placed kernels' and the experts by expert's parts (2026-12-19) on another card, an RX 7900 XTX, an RX 9070 XT or
  a 7800 XT among them: on this one no placed shape beat the rule's, so no real tune here ran long rounds; they ran on
  a candidate made by hand. Not run through the test build's stand-in cards, under Linux, or on UD-Q4_K_M and
  UD-Q5_K_M, where kquant_many is off and the placed kernels' search runs alone.
- Whether the products of `qwen4::shape::runs` are every product the load gives the units, product for product: it
  follows open.rs's calls; a product it misses keeps the rule's shape, one the load does not make costs only time.
