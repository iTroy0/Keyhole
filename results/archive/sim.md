# The simulator: what it predicts, and how close

Status: the engine no longer runs gpt-oss (gpt-oss-20b, gpt-oss-120b) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone.

**Status:** The simulator for gpt-oss-120b's tiers (2026-11-25): what it predicts, where it was right and where it was wrong. Its limits are in section 5, and a simulated number is a plan, not a result (section 7). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

`lab/sim.py` (2026-11-25) replays a recorded run of the engine through a
copy of the engine's tier rules and a clock, to try a change of policy without the model
and without the rig. One run takes about a second. Everything below is gpt-oss-120b on
this PC, commit `6cc9912` plus the recording flag.

`M120`, `C` and `engine` as in `results/archive/engine.md`; `W` = `results/cache/wiki-120b.bin`.

## In short

- **The bookkeeping is the engine's, exactly.** Replayed as recorded, 18 runs give the
  engine's own counts at every token: expert reads from VRAM, RAM and the SSD,
  substitutes, moves into VRAM, and every pick of four experts, in both modes.
- **Speed under settings it had not seen: mostly within 4%.** Sixteen predictions were
  written down before the engine was run. Thirteen were within 3.6% of the measured
  tok/s. Of the three outside, two (5.3% and 6.5%) were of the never-wait mode before the
  clock had seen a run of it, and one (4.6%) crossed from an exact recording to a
  never-wait setting. Substitutes per token were within 1.5% every time.
- **It was wrong three times, and those are its limits.** A first model of the SSD
  predicted 8% from fewer reader threads; the engine showed none, and that model was
  dropped. Changes to the read path's mechanics moved the engine's exact mode by 4% in
  either direction where the simulator said none. And four moves a token, twice what any
  recording had, cost the engine 10% where the simulator said 1%.
- **The clock is the day's.** With the same build the engine ran 8% slower on the
  morning of 2026-11-25 than the evening before (exact 20.1 tok/s against 21.7). Compare
  a change with its baseline inside the simulator; do not read its tok/s as the engine's
  on another day.

## 1. What it is

```
engine chats M120 W C/chats.bin --chats 3 --batch 1 --record RUN.bin [flags]      # one rig job
python lab/sim.py RUN.bin W                                              # the run as it was, against the engine
python lab/sim.py RUN.bin W --no-wait 0 --wanted 2 --ram-gb 14 ...       # the same tokens under other settings
python lab/sim.py fit RUN.bin W [RUN.bin W ...]                          # the clock's constants
```

- `--record` writes, per token: the experts each layer's router picked, every expert in
  each router's order (computed on the CPU from the layer's input once the chat's clock
  has stopped), the four experts the engine read ahead for the next layer, and the
  token's seconds and counts. 4.9 kB per token.
- The simulator holds the engine's state and nothing else: which experts VRAM holds,
  RAM's slots with their order of use, the use counts for the moves, the wants of the
  never-wait mode. Its rules are `store.rs`, `tiers.rs` and the tier logic of `model.rs`
  copied: the least recently used slot with the engine's tie-break, reads ahead, pins,
  moves decided at the start of a token and in place two tokens later, the router's best
  four among what is held.
- The clock: a layer costs the GPU side and the CPU by how many of its four experts the
  CPU computes; the SSD is a line of reads for eight threads that share one speed.
  22 constants, 19 of them fitted from recordings (section 3).

Trace-driven simulation is the standard way to evaluate a storage hierarchy
(`docs/prior-art.md`); nothing here is claimed as new.

## 2. The bookkeeping

Each recording replayed with no options, by `python lab/sim.py RUN.bin W`. "The same" is
at every token of the run.

| Run (chats 0 to 2 unless said) | Tokens | Reads from VRAM, RAM, SSD | Substitutes | Moves | Picks | Late arrivals, simulator and engine |
|---|---|---|---|---|---|---|
| exact, `--still` | 1493 | the same | | none | the same | 10,982 and 10,978 |
| exact | 1493 | the same | | 2,913, the same | the same | 8,052 and 8,049 |
| `--no-wait 0` | 1493 | the same | 14,093, the same | 2,906, the same | the same | 0.96 and 0.99 a token |
| `--no-wait 0 --wanted 2` | 1493 | the same | 18,129, the same | 2,907, the same | the same | 0.47 and 0.48 |
| chat 0: exact with `--ram-gb 14`; `--still --vram-gb 8`; `--no-wait 0 --wanted 3`; `--no-wait 1`; `--no-wait 0 --ram-gb 14` | 494 each | the same | the same | the same | the same | 9.85 and 9.85; 10.49 and 10.49; 0.11 and 0.16; 1.43 and 1.43; 1.79 and 1.98 |
| chat 3: exact; `--no-wait 0`; `--no-wait 0 --wanted 2` | 491 each | the same | the same | the same | the same | 4.04 and 4.04; 0.73 and 0.72; 0.26 and 0.30 |
| chat 0, engines built with 8, 4 and 3 reader threads, both modes | 494 each | the same | the same | the same | the same | |

- In exact mode this had to come out: the picks follow from the tokens, and the engine's
  cache was built to follow from the calls alone. It shows the copy has no mistake.
- In the never-wait mode it shows more: given the routers' rankings of a run, the
  simulator picks what the engine picked, 53,748 times of 53,748 in three chats.
- The CPU's ranking, computed after the fact, has the GPU's four picks first at every
  layer of the exact runs: no near-tie fell the other way in 53,748 layers.
- "Late arrivals" (experts held but still on their way when needed) depend on the clock.
  That they agree to a few in ten thousand in exact mode says the clock's order of
  events is right.

## 3. The clock

```
python lab/sim.py fit C/sim/still-0-2.bin W C/sim/exact-0-2.bin W C/sim/nowait-0-2.bin W C/sim/nowait-wanted2-0-2.bin W
gpu: the fit is off by 0.59 ms on a token
cpu: the fit is off by 1.24 ms on a token
COSTS = dict(gpu_layer=[0.3362, 0.1598, 0.1267, 0.1377, 0.1544], cpu_layer=[0.0, 0.2646, 0.5076, 0.7444, 0.9385], cpu_guess=0.034965, gpu_mask=0.011767, gpu_out=1.3, gpu_pos=6.3e-05, gpu_move=0.188497, cpu_move=0.081729, other=0.012817, other_move=0.01885, emb=0.3, ssd_one=2.98, ssd_all=4.35, ssd_nw=4.0)
```

(40 seconds, no rig. The four recordings are in `results/cache/sim/`.) What the constants
say about the engine, in ms:

- **The CPU's part of a layer**: nothing with no expert of its own, then 0.26, 0.51, 0.74
  and 0.94 for one to four experts: 0.23 per expert and 0.03 to start. Reading ahead adds
  0.035 per layer (the guess of the next layer's experts).
- **The GPU side of a layer**: 0.13 to 0.16 when the CPU computes any of its experts, and
  0.34 when it computes none: then nothing hides the GPU's own experts. An expert copied
  into VRAM costs the GPU side 0.19.
- **The SSD**: 4.35 GB/s to the exact mode and 4.0 to the never-wait mode, against the
  5.51 `results/rig.json` measured on an idle PC. Why the never-wait mode gets less is
  not established. Two explanations were tested against the recordings and the rig and
  do not hold: reads slowing down when eight are in flight (section 5), and reads
  slowing down while the CPU computes (it fits the four runs worse than two speeds do).

On the runs it was fitted on, simulator against engine (tok/s as tokens over the seconds
the engine's steps took; a recording run prints about 1% less, because recording works
between steps):

| | tok/s | GPU side | SSD | CPU experts |
|---|---|---|---|---|
| exact, `--still` | 14.94 against 15.06 | 5.4 and 5.4 | 33.4 and 32.6 | 28.2 and 28.4 |
| exact | 20.45 against 20.06 | 7.1 and 7.1 | 26.4 and 27.2 | 15.4 and 15.5 |
| `--no-wait 0` | 29.69 against 29.59 | 7.4 and 7.6 | 11.7 and 11.7 | 14.5 and 14.5 |
| `--no-wait 0 --wanted 2` | 39.61 against 39.65 | 7.4 and 7.3 | 3.4 and 3.5 | 14.3 and 14.3 |

Token by token the simulated SSD wait follows the engine's with a correlation of 0.96 to
0.99, the CPU column with 0.89 to 0.99.

## 4. Runs it had not seen

**Predictions written down before the engine ran.** Each was made from a recording of
other settings (`python lab/sim.py BASE.bin W FLAGS`), and its time is before the run's.
The clock changed during the morning as recordings came in; the last column is the same
prediction with the final clock of section 3, computed afterwards.

| Written | Run | From the recording of | Predicted tok/s | Engine | Off | Final clock |
|---|---|---|---|---|---|---|
| 06:30 | exact, experts moving (chats 0 to 2) | exact `--still`; clock from that run alone, move costs guessed | 20.31 | 20.06 | +1.2% | |
| 06:30 | `--no-wait 0` | the same | 31.16 | 29.59 | +5.3% | |
| 06:30 | `--no-wait 0 --wanted 2` | the same | 38.98 | 39.65 | -1.7% | |
| 06:37 | `--no-wait 0` | exact; clock from the two exact runs | 31.52 | 29.59 | +6.5% | |
| 06:37 | `--no-wait 0 --wanted 2` | the same | 40.48 | 39.65 | +2.1% | |
| 06:42 | `--no-wait 0 --wanted 2` | exact; clock with the first never-wait run in it | 39.95 | 39.65 | +0.8% | |
| 06:42 | `--no-wait 0 --wanted 2` | `--no-wait 0` | 39.59 | 39.65 | -0.2% | |
| 06:43 | exact, `--ram-gb 14`, chat 0 | exact | 14.10 | 14.62 | -3.6% | 14.27 |
| 06:43 | exact, `--still --vram-gb 8`, chat 0 | exact `--still` | 12.17 | 12.60 | -3.4% | 12.26 |
| 06:43 | `--no-wait 0 --wanted 3`, chat 0 | `--no-wait 0` | 43.99 | 44.78 | -1.8% | 44.15 |
| 06:43 | the same | exact | 43.86 | 44.78 | -2.1% | 43.99 |
| 06:43 | `--no-wait 1`, chat 0 | `--no-wait 0` | 26.30 | 27.10 | -3.0% | 25.98 |
| 06:43 | the same | exact | 25.84 | 27.10 | -4.6% | 25.53 |
| 06:43 | `--no-wait 0 --ram-gb 14`, chat 0 | `--no-wait 0` | 19.92 | 19.85 | +0.4% | 19.91 |
| 06:57 | `--no-wait 0`, chat 3 | exact, chat 3 | 34.50 | 34.44 | +0.2% | |
| 06:57 | `--no-wait 0 --wanted 2`, chat 3 | exact, chat 3 | 45.34 | 45.54 | -0.4% | |

- The two never-wait predictions that missed by 5% and 6% were made with a clock that
  had only seen exact runs: that mode gets a slower SSD and pays no guess per layer, and
  neither can be known from an exact run. Once one never-wait run was in the clock, the
  nine later never-wait predictions were within 3.0%, but for the one that also crossed
  from an exact recording to a setting that admits experts ahead (4.6%).
- **Substitutes per token**, which stand for how far the mode strays: predicted 9.36,
  11.97, 14.29, 8.09, 15.10, 7.22 and 9.75 (in the table's order, one per setting); the
  engine had 9.44, 12.14, 14.31, 8.16, 15.29, 7.11 and 9.68. Within 1.5%, although a
  prediction of the never-wait mode from an exact recording ignores what a substitute
  changes later.
- **Counts in exact mode** come out exact once the hot set's size is known: the run with
  14 GB of RAM had 9.85 late arrivals a token, predicted 9.85; the run with 8 GB of VRAM
  10.49, predicted 10.49.

**The clock on those runs, replayed as recorded** (the constants of section 3, fitted on
none of them): -2.4%, -2.7%, -1.8%, -5.2%, -0.7% for the five settings on chat 0, and
-1.6%, +1.4%, -0.5% for the three runs of chat 3. The worst is `--no-wait 1`.

**The engine's own spread.** Chat 0, exact, same build, same morning: 19.81, 19.88,
20.07, 20.21 tok/s. A difference of 2% between a prediction and one run is not a miss.

## 5. Where it was wrong

1. **A model of the SSD that the rig refuted.** To explain the never-wait mode's longer
   waits, the clock for a while let reads slow down when eight were in flight. That
   model predicted, written down before the runs, +7.5% and +9.5% for the never-wait
   mode with 4 and 3 reader threads, and +2.1% and +3.2% exact. The engine, built with 8,
   4 and 3 threads, chat 0: never waiting 28.66, 28.93, 28.64 tok/s; exact 20.21, 19.47,
   19.56. No gain in either mode. The model was dropped for one speed per mode, which
   says "no change" for the never-wait mode and was right there.
2. **The read path's mechanics, below 4%.** The same test in exact mode: the final model
   says +0.3% and +0.8% for 4 and 3 threads, the engine was 3.5% slower (single runs).
   And a change that lets awaited reads go first (`--first`): the simulator says
   no change exact (19.91 and 19.92 tok/s on chat 0) and +1.1% never waiting, with late
   arrivals up from 0.96 to 1.29 a token. The engine measured none never waiting, with
   late arrivals up from 0.94 to 1.28, which is the simulator's picture; but +4% exact
   on chat 0 (19.81 and 19.88 against 20.67 and 20.61, both orders), which is not. The
   simulator knows the order of reads and their bytes, not how threads wake up or how
   the drive serves eight reads at once. (Those pairs are not yet repeated.)
3. **Outside the range of its recordings.** At most four moves a token instead of two:
   the simulator says -0.8% exact and -1.4% never waiting. When that constant was chosen
   (model.rs), the engine was within 2% exact and 10% slower never waiting. No recording
   has more than two moves a token, so the clock has never seen what four cost.
4. **What 3-bit experts in RAM buy: promised 30%, built 15 to 24%.** The estimate in
   section 6 (20.5 to 26.8 tok/s exact, 29.7 to 38.4 never waiting) stood in for the mode
   with `--smaller`, which makes the reads from the SSD smaller too, and with the 3.06-bit
   size. As built (`--small-ram`, `results/archive/shrink.md`) the reads stay full size, RAM
   holds 1977 experts and not 2098, and an expert that moves into VRAM is read from the
   file again, which the simulator does not know. A recording of the mode replays with
   every count the same (494 of 494 tokens for VRAM, RAM, SSD, substitutes, moves and
   picks), but its clock is 19% fast never waiting (26.3 ms a token for the engine's
   32.6; the SSD column 3.4 ms for 11.2). A scratch model with the read added
   comes within 3% exact and 6% never waiting. Lesson: say what the stand-in
   leaves out before quoting its number.

## 6. What it has been used for so far

Simulated, so none of this is a result: it says what is worth building and measuring.

- **Where the never-wait mode's SSD wait comes from.** Not from the order of reads, nor
  from the number of threads (sections 5.1 and 5.2 agree with the rig on that). The mode
  admits 9.4 experts a token, 125 MB, to a drive that gives it 4 GB/s: the SSD is busy
  nine tenths of a token's time, and an expert picked a token after it was admitted is
  often still on its way.
- **What the reply after a long prompt can gain** (for the build of it). A
  981-token prompt and its 120-token reply, recorded one token at a time
  (`results/cache/sim/long-exact.bin`), and the reply replayed from several states of
  VRAM and RAM, built with `sim.plan` from the warm-up's routing or the prompt's:

  | State when the reply starts | Exact | Never waiting |
  |---|---|---|
  | both as the warm-up left them | 12.4 tok/s | 17.0 |
  | RAM from the prompt, VRAM as warmed up | 14.5 | 21.0 |
  | VRAM from the prompt, RAM as warmed up | 14.7 | 19.9 |
  | both from the prompt | 16.2 | 23.0 |
  | after the prompt one token at a time | 16.3 (engine: 17.3) | 23.4 |
  | both from the warm-up's and the prompt's counts added | 14.6 | 21.2 |

  The engine after a batch measures 13.0 and 16.3: the first row. So a batch gives the
  reply nothing, VRAM and RAM are each worth half of what there is to gain, and the
  prompt's own counts beat counts that include the warm-up. It also corrected a
  target (20 tok/s exact) that came from the chats' speed, and this
  reply does not reach it however the prompt is read.
- **An idea not worth building.** Let an admitted expert be picked only two, three or
  four tokens after it was admitted, so that its read has arrived:

  ```python
  class Ripe(sim.Engine):                      # in a scratch script; `d` tokens after admission
      def __init__(self, *a, d=1, **k):
          super().__init__(*a, **k)
          self.d, self.born, self.count, fill = d, {}, 0, self.store.fill
          self.store.fill = lambda id, ahead: (self.born.__setitem__(id, self.count), fill(id, ahead))
      def token(self, i):
          self.count += 1
          super().token(i)
      def held(self, id):
          return self.vram[id] or (self.store.slot_of[id] != sim.NONE and self.born.get(id, -99) + self.d <= self.count)
  ```

  29.69, 30.33, 30.66, 30.79 tok/s for one to four tokens, with 6.6%, 7.2%, 7.8%, 8.2% of
  picks substituted. Two percent of speed for a tenth more substitutes: dropped, in the
  time it takes to read this.
- **Smaller experts, the project's third aim** (the sizes are those of
  `lab/lossy.py`; `--smaller F` makes experts in RAM and on the SSD F times their size):

  ```
  python lab/sim.py C/sim/exact-0-2.bin W [--smaller 0.955 --vram 1016 | --smaller 0.72 | --smaller 0.765 --vram 1270]
  python lab/sim.py C/sim/nowait-0-2.bin W [--smaller 0.955 --vram 892 | --smaller 0.72 | --smaller 0.765 --vram 1114]
  ```

  | Experts | Exact | Never waiting | Its substitutes |
  |---|---|---|---|
  | as stored, 4.25 bits | 20.5 tok/s | 29.7 | 6.6% of picks |
  | exponents coded, 4.06 bits, lossless | 22.5 | 32.8 | 5.9% |
  | RAM and SSD at 3.06 bits, VRAM as stored | 30.8 | 42.3 | 4.1% |
  | all at 3.25 bits | 34.0 | 45.6 | 3.5% |

  Half as fast again, and in the never-wait mode fewer substitutes, because more experts
  are held. Assumed: a smaller expert costs the CPU and the GPU what a stored one does
  (measured for the CPU, not for the GPU), and converting experts and
  reading full ones for moves into VRAM cost nothing. What 3 bits cost the answers is not
  in this table and cannot be: that is the yardstick's to say.

## 7. Using it, and keeping it true

- **Use it for** what decides where experts are and when they are read: the sizes of the
  VRAM and RAM sets, which expert makes room, what is read ahead, the moves, the
  never-wait knobs, the size of an expert. Change the rule in `lab/sim.py`, compare with
  the recorded baseline under the present rule, and bring to the rig what wins.
- **Not for** the quality of answers (the yardstick), the speed of a kernel (`engine
  kernels`), correctness (the gates), or a change of a few percent in how reads are
  queued. Those stay on the rig.
- **A simulated number is not a result.** It goes into a plan or a decision as "the
  simulator says", never into a table of what the engine does.
- **When the engine's tier rules change**, `lab/sim.py` changes in the same branch, and a
  fresh recording replayed with no options must say "the same at N of N tokens" for every
  count. That line is the simulator's gate.
- **When the day's speeds have moved** (another warm-up state, other programs running),
  record the baseline again and run `fit`: two rig jobs of two minutes.

Not checked: gpt-oss-20b (all in VRAM, there is no tier to simulate); prompts in batches
(merged the same day: a recording is made with `--batch 1`, one token at a time, and the
simulator knows nothing of what a batch leaves in RAM and VRAM); `engine answer`, which puts RAM and VRAM back
before every prompt; more than three chats in a row; any change that makes the hidden
states differ much from the recording's, where the never-wait picks are only a first
guess.
