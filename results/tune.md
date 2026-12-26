# Tune, and the kernels' shapes

The shapes of the kernels, which differ in speed and never in bits, and the search for a card's best. How to use it: [docs/setup.md](../docs/setup.md#tune-for-this-card).

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/tune-history.md).

- `keyhole-engine tune` searches a card's shapes, judges them in a session and keeps a part only where its gain less its noise is 2% or more ([the search](#what-a-run-does), [the verdict](#a-verdict-decided-by-its-intervals)).
- Where one part loses and another gains, the one that gains is judged once more alone ([since 0.1.25](#judged-once-more-the-part-that-gains-where-another-loses-2026-12-23)).
- Every shape is checked against the kernel as built, so a tune never changes the output.
- On the RX 7900 GRE the defaults are the best found ([there](#the-placed-kernels-and-the-experts-by-expert-2026-12-19)). The Radeon 890M has a set of its own: its tunes gained 25 to 29% of the GPU's time in reading ([its set](#the-radeon-890ms-built-in-set-2026-12-21)).
- NemoChonk-Nano's tune is of its products alone, and finds the defaults best on the RX 7900 GRE too, in 74 s ([its record](#nemochonk-nanos-products-2026-12-26)).

## Tune for this card: `keyhole-engine tune` on the reference PC

`keyhole-engine tune MODEL` finds a card's own kernel shapes for a model's kernels and keeps them only where a session
writes or reads faster with them than with the defaults ([docs/setup.md](../docs/setup.md#tune-for-this-card)). This
record is its first runs: on this PC's RX 7900 GRE, whose family has a built-in set (AMD's, measured on this card), the
tune should find the defaults best or near it, and it did. Variables as [README.md](README.md) defines them; every run
here kept its tune file apart with `KEYHOLE_TUNE_FILE`.

The PC: RX 7900 GRE (PCI device 0x744C, as the engine reads it from Vulkan), Vulkan's driver "AMD proprietary driver
26.12.1 (LLPC)", Ryzen 7 7800X3D, 32 GB of RAM (`rig.json`). The model: UD-IQ4_XS (`$MUX`) with the head's 4-bit copy
(`$HEAD4Q`), a context of 32,768 and 16 GB of RAM for experts.

### What a run does

1. **The search** (engine/src/search.rs), a process of its own: every kernel of the model's five kinds of shapes (a
   written pass's, a read's, the VRAM experts', AMD's placed kernels' and kquant_many's experts by expert's: the last
   two since 2026-12-19, below), as built, in the card's default shape and in every known family's,
   each checked for the bits of the kernel as built and timed in alternation on the GPU's clock; the kernels that make
   90% of each kind's time at the defaults are the ones that may change, each only where a shape takes at most 97% of
   the default's time in two timings. Reads are weighted by pieces of 64, 150 and 300 positions (0.3 each) and 1,024
   (0.1). A shape proposed is checked again at every run length its entry covers (pieces of 9, 21, 150 and 299 for a
   read's), on random inputs and on inputs of extreme values. Where the card's family has no built-in set
   (`--neighbours` forces it), a second stage tries wider lists of shapes around the best.
2. **The verdict** (engine/src/tune/verdict.rs), a process of its own: one load holds the defaults and the defaults
   with the proposals over them (engine/src/qwen4/twin.rs), and runs a fixed session with them: the code prompt (1,354
   tokens) and a 1,200-token article each read from position 0 in pieces of 300, then 160, then 96 positions over three
   rounds, each followed by a reply of 160 tokens written with the most likely token and the head's drafts. Every third
   piece is read three times from the same position, by the defaults, the proposals and the defaults again (the arms),
   the context taken back to the piece's start between two (the bits are the same under both sets, so the context
   holds the same numbers whichever arm read last), the arm that reads first turning from one such piece to the next;
   the pieces between are read once, with the defaults (where the proposals name the placed kernels' shapes, long
   rounds too, below). The reply's passes go to the arms in threes, the first of each
   three turning, and the arm of a reply's first pass turning from reply to reply. Each timed run starts without
   commands made ahead (the head's next draft step's included). A run's time is the GPU's own work on its clock
   (`Qwen4::gpu_work`: the layers up to their picks, the shared and VRAM experts, the output and the head's draft
   steps, without the waits for the CPU). Writing and reading are judged apart. The pieces read by the three arms go
   in cycles of three, in which each arm read a piece first, second and third once: each piece's times are taken over
   their mean, summed by arm over the cycle, and the cycle gives the proposals' sum over the mean of the defaults' two,
   and the second arm's over the first, so that what a first read costs more or less than its repeats counts for no
   arm. A pass gives its time over the median of the defaults' first arm at its length of run. The gain is one less
   the median of the proposals' ratios (the cycles', the passes'); its interval two standard errors of that median from
   the ratios' own spread (1.2533 x 1.4826 MADs over the root of their count: for the reading, of each piece's own
   ratio, and widened by Student's t for the few cycles, 1.31 times for six; for the passes with the error of the
   defaults' own median beside it); the noise that half width, or the defaults' second arm's distance from the first
   where that is more. A part is kept where its gain less its noise is 2% or more, settled as no gain where its gain and
   its noise come to less than 2%, and judged at all on 9 runs or more. The session's rounds are 3 unless
   `--session-rounds` asks for more (fewer give fewer pieces by every arm than 9). Where a part is neither kept nor
   settled, the session goes on a round at a time, every piece then by all three arms, judged again after each (the
   keep's noise taken one and a half times, Z 3 for 2), until both parts are decided, or it has run four times its
   rounds, or three minutes.
3. **The bits**: the code prompt's first 300 tokens read in pieces of 9, 2, 21, 3, 4, 5, 6, 7, 8, 70 and 150 (the
   pieces of 2 to 8 run as short runs do, a step's shapes at those lengths) and 24 tokens written, nothing moving, once
   with the defaults (not compared: the session's moves still arriving make VRAM's experts settle there), then with
   each set; the tokens and every line of `KEYHOLE_TRACE`'s per-layer hashes compared, but the parts that say where
   experts are.
4. **The tune file**: writing's entries (the step's and the experts' shapes) kept where writing gained and reading did
   not clearly lose, reading's likewise; where nothing is kept and both parts are decided, "the defaults are best here"
   (`checked`); where a part is still undecided at the end, nothing written ("could not tell"); where the GPU's clock
   gave fewer than 9 runs of a part, an error and nothing written. A stop (Ctrl+C, SIGTERM, or the caller's `KEYHOLE_STOP` file) is passed to the running part
   through a stop file of its own, which it takes as an engine does; nothing is written.

### A verdict decided by its intervals

Until this, the verdict wrote `checked` only where both parts' noise was under 1%, and else said "could not tell, the PC
was busy": a run of `keyhole-cli tune` on this PC ended so with a reading noise of 1.1% and no gain, and on noisier
cards (a laptop, an integrated GPU, Windows with a desktop at work) most runs would. Now each part is decided by its
interval: kept where the gain less its noise is 2% or more, settled as no gain where the gain and its noise come to less
than 2%. Where a part is neither after the session's three rounds, the session goes on a round at a time, every piece
then read by all three arms (three times the pieces judged for 1.8 times a round's reading), judged again after each,
until both parts are decided, or it has run 12 rounds (four times its 3: four times the runs halve the interval), or
three minutes (a slower card's bound; on this PC the 12 rounds take about as long). A keep after the first judgment
takes Z 3 for 2: judging again after each round with the first judgment's bar keeps more gains that are not there than
one judgment does. Where a part is still undecided at the end, nothing is written: `could not tell: writing X% ± Y%,
reading ...: the interval spans 2%; nothing changed. Other programs at work make it wider: close them and tune again`.

On made-up sessions as `run` reads them (verdict.rs, the code prompt and the article in the session's pieces, 18 of them
by every arm in the first three rounds and every piece in a round more, 80 passes of 1 to 4 positions a reply; each run
off by a normal share), `cargo test --release --offline --manifest-path engine/Cargo.toml --lib verdict -- --nocapture`:

| Made-up PC | Verdicts | What they came to |
|---|---|---|
| no gain, runs 1.2% apart (a first judgment's noise about 1.1%) | 400 | the defaults best in all 400, 386 at the first judgment (`a_verdict_goes_on_until_it_can_tell`) |
| no gain, runs 5% apart | 400 | no part kept; the defaults best in 388, the session gone on 3.54 rounds on average; 12 undecided at the end |
| 3% faster in both parts, runs 2% apart | 400 | writing kept in 400, reading in 378, the session gone on 4.43 rounds on average |
| no gain, runs 5% apart | 20,000 | a part kept in 6 going on as the verdict does, in 8 judged once after the three rounds as before (`judging_again_keeps_no_more_false_gains`) |

The decision and its sentences (cli/tune.rs, `a_verdict_comes_to_a_state`): a part kept with the other undecided keeps
that part's entries and says `...; reading could not be told from 2% and keeps its defaults`; a gain in one part with a
clear loss in the other keeps nothing and writes `checked` (since 2026-12-23 the part that gained is judged once more alone:
"Judged once more", below); an undecided part with nothing kept writes nothing.

On this PC, `tune` three times (each in a rig job of its own, `KEYHOLE_TUNE_FILE` in a scratch folder, the command of
"The runs" above):

| Run | Time | Search | Verdict | Rounds more |
|---|---|---|---|---|
| 1 | 74.8 s | 18.5 s, 285 kernels; proposed `q8:260x8192@4=1x4a8` and `q5k@2048=built` | writing +0.1% (noise 0.4%), reading -0.8% (noise 0.7%): `checked` | 0 |
| 2 | 58.4 s | 10.7 s, 285 kernels; `q5k@2048=built` | writing -0.0% (noise 0.3%), reading -1.3% (noise 0.5%): `checked` | 0 |
| 3 | 57.2 s | 10.5 s, 285 kernels; `q5k@2048=built` | writing -0.3% (noise 0.3%), reading -1.0% (noise 0.4%): `checked` | 0 |

The first was the first run of a new build, whose kernels the driver compiled anew (its search 18.5 s for 10.5). Each
ended at its first judgment, the session 29.6 to 30.1 s. A run whose times spread more was stood in for with the test
build (below, `KEYHOLE_TEST_JITTER=0.03`: each run's time off by a normal share of 3%, the defaults against themselves,
the verdict part alone as "The verdict at one depth" runs it): the first judgment gave writing +0.52% ± 1.00% (settled)
and reading +0.62% ± 3.34%; the session went on, reading +0.14% ± 2.30% after round 4 and -0.47% ± 1.72% after round 5,
settled: 5 rounds, 56.3 s of session for 29.6, 1 min 14 s in all; the progress's total went from 14,070 tokens to 22,052
and 30,034.

### The load with a tune file

With a hand-written `tuned` entry, new (two entries with this engine's source hashes and a third with another):
`$E verify $MUX $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still --batch 46` said
`tune: this card's own kernel shapes, tuned 2026-12-19 (...); left out, their kernels changed since: out:q4k=16x4`, took
`q8:260x8192@4=2x2a2` and `q5k@2048=built`, and printed the gate's hash `ccedd55e2892fec9`. The crash marker was there
4.3 s into the load, and gone once the load had run its first piece, short run and pass with the tune's shapes; the
entry was no longer new. The first run's piece is long enough for every read shape of the set past its `/from`, also
cut in halves: with a tune of a step entry alone over AMD's set (whose `q5k@2048` serves from 41 positions) `engine serve`
said `the first run with this card's new tune: a piece of 84 positions, a short run of 4, a written pass; its crash
marker is gone`; at `--ctx 40`, `a piece of 27 positions, a short run of 4, a written pass` (what the context holds, and
no error); `verify --batch 46`, whose batch holds 46, `a piece of 46 positions, ... as this load's batch and context
hold; its crash marker is gone, and a load that holds more runs all of it`, the entry still new. Then:

- **A stop as asked during that first load** (`KEYHOLE_STOP`'s file made once the marker was there): "the engine stops
  as asked, in 0 ms: nothing of the GPU's was left waiting", the marker gone, the entry still new, so that the next load
  runs its first run again. A GPU still busy 2 s after a stop leaves the marker (not provoked here).
- **A first run that fails** (`the_tune_file_keeps_every_writer_s_change` in file.rs): the marker stays, its second
  line `failed in its first run (WHY)`, and the next load says `tune: the first load with this card's new tune (DATE)
  failed in its first run (WHY): the defaults run; ...` (`a_load_takes_the_layers_in_order`); the load that failed ends
  with `the first run with this card's new tune failed (WHY): the next load runs the defaults; ...`.
- **The first load killed** (`taskkill /F` once the marker was there, as a crash ends it): the marker stayed, and the
  next load said `tune: the first load with this card's new tune (2026-12-19) ended before its first run: the defaults
  run; keyhole-cli tune --check (30 s) checks it again`, with the same hash; `engine inspect $MUX` the same as a warning
  and `"tune":"unverified"`. The check above made it `checked`. The line now says `--check (under a minute)`, as the
  check takes 45.7 s here: `inspect` of such an entry with its marker put back by hand said `tune: the first load with
  this card's new tune (2026-12-19) ended before its first run: the defaults run; keyhole-cli tune --check (under a
  minute) checks it again`.
- With the entry's driver changed (an earlier run): `tune: the driver changed since this card was tuned (AMD
  proprietary driver 26.11.9 (LLPC) to AMD proprietary driver 26.12.1 (LLPC)): the defaults run; ...`, the same hash.
- A `tuned` entry whose every kernel changed since (three entries with other hashes): `engine inspect` said `"tune":
  "built-in"` and no warning (a card of a family takes its set and is told nothing; on a card of none the line says
  `tune: every kernel of this card's tune (DATE) changed since (...): the defaults run; keyhole-cli tune (a few minutes)
  tunes them again`). `tune --check --json` of such an entry took it out of the file, with every field of its verdict
  line (`"state":"forgotten"`, `runs` 0, `searched` null): `every kernel of this card's tune changed since it was made
  (q8:260x8192@4=2x2a2): nothing is left of it to check, and it is forgotten; the defaults run, and keyhole-cli tune
  searches this engine's kernels again`. A `checked` entry judged against other defaults: `--check` said `this card's
  tune found the engine's defaults of then best, and they changed since: a check has nothing to judge, and the tune is
  forgotten; ...`, and took it out.
- A tune file that does not read (cut short by hand): every load and `inspect` said `tune: ...tune.json does not read
  as JSON: the text ends where a value should be at byte 33: the defaults run`; `tune --forget` kept it as
  `tune.json.bad`, wrote the file anew, and said `...: it is kept as ...tune.json.bad, and the tune file was written
  anew: this card's tune of Qwen4-35B-A3B-UD-IQ4_XS, if it had one, is gone with the others, and the defaults run`.

`engine serve` with a `tuned` entry answered `GET /health` with `{"status":"ok","busy":false,"tune":"tuned"}` and `GET
/v1/models` with `"tune":"tuned"` (an earlier run). Without a tune file this card says nothing of a tune at the load: its
family has a built-in set; nor does a file a tune does not cover, on any card (`inspect` of the 8-bit file as a card of
no known family, below: `"tune":"built-in"`, no warning).

Two processes writing the tune file at once (`the_tune_file_keeps_every_writer_s_change` in file.rs): eight threads each
adding an entry under the file's lock (the system's lock of `tune.json.lock`, let go however its holder ends), all eight
kept, the lock free after and no part file left; the marker written, then gone with the entry no longer new once a first
run is done, gone where a load ends in an error of its own, and kept with why where a first run failed.

### Other cards, stood in for on this one

The tune is for cards with no built-in set. A build with the feature `tune-test` (engine/Cargo.toml; no release has it)
takes this PC's card for another in the tune's eyes alone: `KEYHOLE_TEST_CARD=VENDOR:DEVICE` gives another maker and PCI
device, `KEYHOLE_TEST_LIMITS=THREADS:BYTES` a smaller card's limits, `KEYHOLE_TEST_FREE_MB` less free memory; the rest of
the engine runs as on this card. `ET` below is that build's engine
(`cargo build --release --offline --features tune-test --manifest-path engine/Cargo.toml`, kept as
`engine/target/release/keyhole-engine-test.exe`); the release build takes none of the three (`inspect` with
`KEYHOLE_TEST_CARD=1002:7550` said `"tune":"built-in"` with it, `"tune":"none"` with `ET`).

**A card of no known family** (`KEYHOLE_TEST_CARD=1002:7550`: AMD's set as its maker's, the RX 9070 XT's PCI device),
with a tune file of its own. Before a tune `$ET verify $MUX $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin
--vram-gb 9 --still` said `tune: this card (AMD Radeon RX 7900 GRE, driver AMD proprietary driver 26.12.1 (LLPC)) has no
tuned kernel shapes for this model; keyhole-cli tune (a few minutes) may make it faster` (hash `ccedd55e2892fec9`),
`$ET inspect $MUX --json` the same as a warning and `"tune":"none"`, `$ET inspect $MQ4 --json` (the 8-bit file, which a
tune does not cover) `"tune":"built-in"` and no warning, and `$ET serve` `{"status":"ok","busy":false,"tune":"none"}` and
`"tune":"none"` in `GET /v1/models`. Then

```
$ET tune $MUX --json --search-s 70 --head $HEAD4Q --ctx 32768 --ram-gb 16
```

1 min 36 s in all: the search with its second stage, 49.0 s and 1,610 kernels, proposed `q5k@2048=built` and
`down=8x8x4` (121.2 us for 130.3); the verdict, on the first alone (the second is the experts by expert), writing -0.0%
(noise 0.3%), reading -1.4% (noise 0.4%): the defaults are best here, written as `checked`. The next load said `tune: the
defaults are best on this card, checked 2026-12-19 (KEYHOLE_TUNED=0: the file left out)` with the same hash, `inspect`
`"tune":"checked"` with no warning, and `/health` `"tune":"checked"`. Judged a piece at a time the same card had taken 1
min 35 s (reading -1.1%, noise 0.4%), and with the verdict's first form 2 min 25 s (its search 107.7 s and 1,542 kernels,
with `--search-s 90`), for the same verdict.

**The path that keeps a set** (`KEYHOLE_TEST_CARD=8086:56a0`: a maker with no set of its own, so the defaults are the
kernels as built, as on a card whose defaults are wrong), with `--search-s 90`: 1 min 48 s. The search, 59.9 s and 1,750
kernels with its second stage, proposed 38 entries, most of them AMD's set's shapes (from the known families' sets),
others its own (`q8:9216x2048@2=2x2a4`, `up-q6k:8192x256@2=8x1t2g128`, `q6k@256=1x2x16g256` ...). The verdict kept 36 (the
experts by expert's two left out): writing +6.5% (noise 0.7%), reading +9.4% (noise 1.4%), the bits the same, written as
`tuned`, new. Every load after it said `tune: this card's own kernel shapes, tuned 2026-12-19 (writing +6.5%, reading
+9.4% of the GPU's time saved, the noise 0.7% and 1.4%; KEYHOLE_TUNED=0: the defaults)` and gave the gate's hash
`ccedd55e2892fec9` a step at a time, in runs of 4 and with `--batch 46`. The first run of the first two was less than
whole (`a short run of 1, a written pass`, then `a short run of 4, a written pass`, as their batches hold): the marker
went and the entry stayed new; the third's was whole (`a piece of 16 positions, a short run of 4, a written pass`: no
read shape of this tune has a `/from`), and the entry was no longer new. `inspect` said `"tune":"tuned"` with no
warning. Judged a piece at a time the verdict had kept 37 at +6.3% (noise 0.7%) and +9.8% (noise 1.2%); its first form
37 at +6.8% (noise 0.1%) and +9.9% (noise 0.5%). With the verdict decided by its intervals, the same command took 2 min
28 s: the search 98.7 s and 1,750 kernels, 39 proposals, 37 judged and kept, writing +6.9% (noise 0.7%), reading +9.6%
(noise 1.3%), at the first judgment. The run before it, the first of a new build, spent the search's 90 s compiling
before stage 2 had raced its reads' and experts' kernels ("the search's time, 90 s, ran out after 177 kernels raced"):
32 proposals, all of them a written token's; writing +4.1% (noise 0.5%) kept, reading +0.0% (noise 0.3%) settled.

With that tune new again and a switch set, the same `verify` with `--batch 46`: with `KEYHOLE_KQ_SHAPE=0` the load's line
ended `; KEYHOLE_KQ_SHAPE gives the VRAM experts' shapes in its place`, the tune's other parts ran, and its first run took
the marker away; with the three switches the line ended `...: none of the tune runs`, no marker was written and the
entry stayed new; the hash `ccedd55e2892fec9` each time. With `--top-k 32` (the indexer's budget a load may be given) its
`class:16x2=1a16` entry was taken as at the file's own budget, not left out.

**A file of several packings**, UD-Q4_K_M (gate and up in IQ4_XS, Q4_K and Q5_K, down in Q5_K and Q6_K, by layer),
on this card with the second stage:

```
KEYHOLE_TUNE_FILE=$C/tune.json $E tune $MU4 --json --neighbours --search-s 90 --head $HEAD4Q --ctx 32768 --ram-gb 16
```

79 s: the search found no shape clearly faster than the defaults, so the defaults are best here by the search alone.
Its part run again (`KEYHOLE_TUNED=0 $E tune $MU4 --part search --neighbours --out S.json --head $HEAD4Q`): 55.5 s, 1,701
kernels; the experts by expert's shapes were checked for the bits on the file's other packings too ("the bits also
checked on the file's other packings, 2 shapes and packings, each at pieces of [9, 21, 150, 299]", for gate and for
down), none with other bits; one proposal, `gate=8x4x4` (236.0 us for 246.0), which the session does not judge.

**A smaller card.** The search's time is bounded (`--search-s`, 240 s by default: past half of it each kernel is timed
in one round, past all of it the kernels not raced keep their defaults): with `--search-s 20`, as the card of no known
family, the search part ended at 20.9 s, "the search's time, 20 s, ran out after 130 kernels raced: those not raced keep
their defaults". With `KEYHOLE_TEST_LIMITS=256:16384` (256 threads and 16 KB of workgroup memory) and the second stage:
44.1 s, 1,492 kernels, no failure, and only shapes within those limits proposed (`q6k@256=1x2x16g256`, `q8@4096=64x8x4`,
`gate=8x4x4g128`, `down=8x8x4`); a load there leaves out AMD's read set, whose `q8@2048=16x4x8g128` takes 16,448 bytes. The
search holds at once a layer's experts of each packing the file has (the reads' experts by expert are timed on one and
checked on all) or the largest matrix, 160 MB of its copies and the inputs: some 0.67 GB for UD-IQ4_XS (one packing),
0.82 GB for UD-Q5_K_M and 1.78 GB for UD-Q4_K_M, as the tune says them with `KEYHOLE_TEST_FREE_MB=1`. With
`KEYHOLE_TEST_FREE_MB=512` the tune stopped before the search made anything: `the card has 0.54 GB of its memory free,
and the search needs some 0.67 GB: close what holds it and tune again`.

**A stop.** With `KEYHOLE_STOP=FILE`, the file made 5 s into the search: `{"event":"error","message":"stopped during the
search: nothing changed","stopped":true,"exit_code":1}`; made 38 s in, at token 6,612 of 8,622 of the session: `stopped
during the verdict: nothing changed`, the engine's own line "the engine stops as asked, in 0 ms: nothing of the GPU's was
left waiting". The tune file was the same bytes after each, and no process of either part was left (with the verdict's
first form). The stop now reaches the part through a stop file of its own, which the tune makes where a stop reached it
(Ctrl+C, SIGTERM, or the caller's file; `a_stop_is_passed_to_the_part` in cli/tune.rs): with the caller's file made 5 s
in, the tune ended 6 s in, `stopped during the search`; made 30 s in, at token 2,635 of 14,070, it ended 31 s in,
`stopped during the verdict` ("the engine stops as asked, in 179 ms: nothing of the GPU's was left waiting"); no engine
process and no stop file left after either, the tune file the same bytes. The tune itself killed (`taskkill /F`) 6 s
into its search: two engine processes before, none 2 s after; its part ended with it (a job of the tune's own, whose
processes end when its last handle closes).

**Linux.** In WSL's Ubuntu (rustc 1.95.0, no GPU there):
`cargo check --release --offline --all-targets --manifest-path engine/Cargo.toml` and the same with `--features tune-test`
passed with no warning, and `KEYHOLE_NO_GPU=1 cargo test --release --offline --manifest-path engine/Cargo.toml tune`
9 and 1 passed (the stop passed to a part among them). Nothing ran on a GPU under Linux.

### The placed kernels and the experts by expert (2026-12-19)

Two kernel families of 2026-12-19 took their shapes from this card's measurements alone: AMD's placed kernels for a
long piece's fixed products on the matrix units (engine/src/mma/placed.rs: 128x32 for Q4_K and Q5_K of 4,096 rows or
more, 64x16 under 512 rows, else 64x32) and kquant_many's experts by expert (engine/src/kquant_many.rs: 16x1x512/w8
where gate and up are IQ4_XS on AMD's cards). Another card ran them in this card's shapes. They are now the fourth and
fifth parts of a set (`placed`, `many` in the tune file), with their switches `KEYHOLE_MMA_PLACED` and
`KEYHOLE_KQ_MANY`:

- **The defaults.** The RX 7900 GRE's family and AMD's set hold today's choices: no placed entry (each product in the
  rule's shape, `placed::rule`) and `gate=16x1x512/w8,down=16x1x512/w8` where kquant_many took the experts by expert
  before. A placed entry names a kind of product: its packing, row length and class of rows (`q5k@2048:tall`, classes
  few under 512 rows, mid, tall from 4,096), the classes the rule takes a shape by; a run's kernel marker carries the
  shape where a set names another than the rule's. A tune file's entry of three defaults (before these parts) reads
  with the two others empty. Each entry's source hash is of its kernel and the default's in its place (the SPIR-V
  words of the placed kernel for a product of its class; kquant_many's text for every packing).
- **The twin load.** A load of two sets holds each set's experts by expert (kquant_many's kernels, their tiles, their
  columns and their bindings) and swaps them with the jobs; where a long piece's experts take kernels of their own
  (the read shapes' `built`, the matrix units'), the two sets' must still be the same.
- **The verdict.** The placed kernels run only in pieces of 512 positions or more (`mma::from`), the session's pieces
  are shorter, so where the proposals name placed shapes the session reads its two prompts again in pieces of 677
  (1,354 = 2 x 677, 1,200 = 677 + 523), every piece by all three arms, no reply: three long rounds, 12 pieces in four
  cycles, judged as a third part with rounds of its own as the others go on. Placed entries are kept by the long
  pieces' judgment; the experts by expert's go with reading (pieces of 64 positions and more take them, so the
  session's 96 to 300 do). With long rounds the bits are checked in a piece of 600 too, and a new tune's first run is a
  piece of 512 or more.
- **The search.** The placed kernels' shapes are raced by kind of product, on the products a load gives the units
  (engine/src/qwen4/shape.rs `runs`: the mixers', the attention's, the linear attention's, the shared expert's, the
  output mixer's, the n-gram layer's, as the load makes them from the header), each kind timed on its product of the
  most multiply-adds with made-up weights in pieces of 512, 1,024 and 2,048 together: the rule's shape and
  64x32, 128x32, 64x16, 64x64 and 128x64 (kbench mma placed's), checked for the rule's bits at 512, 777 and 2,048 on
  random and extreme inputs. Proposals that together save less than 2.7% of the placed kernels' time are left out: a
  long piece's fixed products are some three quarters of its GPU work in the verdict (6.4 us a position a layer of 40
  at pieces of 677, against 0.333 ms a position of a long piece's work below), so they could not make 2% of it.
  kquant_many's shapes are raced for gate and up and for down where the defaults take its kernels, on a layer of the
  file's experts with random picks as the read's experts by expert are: 16x1x512/w8, 16x1x256/w4, 16x1x1024/w8,
  8x1x512/w8, 32x1x512/w8, 16x2x512/w8 and 16x1x512/w8/alt8; one slower than the default by more than 1% in pieces of
  1,024 positions is not proposed. Where kquant_many takes the experts by expert, the read's shapes of them, which then
  do not run, are no longer raced. Neither list has a second stage: every shape is raced on any card.

The commands, with `S` a scratch folder for the tune file and the parts' outputs:

```
KEYHOLE_TUNE_FILE=$S/tune.json $E tune $MUX --json --head $HEAD4Q --ctx 32768 --ram-gb 16
KEYHOLE_TUNED=0 $E tune $MUX --part search --out $S/s.json --head $HEAD4Q [--neighbours]
KEYHOLE_TIMES=1 KEYHOLE_GUESS=0 KEYHOLE_KVRAM=0 KEYHOLE_PAIRS=0 KEYHOLE_TUNED=0 KEYHOLE_HALVES=0 $E tune $MUX --part verdict --out $S/v.json --set $S/set.json --head $HEAD4Q --ctx 32768 --ram-gb 16
```

| run | what it found |
|---|---|
| a whole tune | 56.4 s in all (54 to 57 s before). The search 12.1 s and 333 kernels, proposing `q5k@2048=built` and `gate=16x1x512/w8/alt8`; the verdict: writing -0.0% (noise 0.3%, 134 runs), reading +0.6% (noise 0.4%, 18 runs), `checked`, "the defaults are best here"; no long rounds (`long` null) |
| the search alone | 12.2 s and 12.5 s in all (19.7 s the first time, the new kernels compiled cold), 333 kernels. Placed: 8 kinds, none faster than the rule's shape (q5k@2048:tall 3.3 us for 64x32's 3.4; q8@2048:tall 2.3, 128x32 2.3; q8@8192:few 0.4, 64x32 0.4). kquant_many: gate's 16x1x512/w8/alt8 25.8 for 28.9 us (weighted, 2 x 40 layers), down's /alt8 and 8x1x512/w8 left out as slower in pieces of 1,024 (0.117 and 0.127 us a pair for 0.110) |
| the search with stage 2 (`--neighbours`) | 107.5 s and 1,583 kernels, the same two proposals |
| a verdict of a candidate made by hand: `q8@2048:mid=128x32x2x2` and `gate=16x1x256/w4` | the session 42.9 s (3 rounds and 3 long rounds, 36,096 tokens read); writing -0.15% (noise 0.29%), reading -2.70% (noise 0.90%: gate and up in 4 parts slower, as kbench xmany found), long pieces -0.70% (noise 1.01%, 12 runs: 212.3, 213.8 and 212.0 ms of the GPU's work a long piece by arm); the bits the same, 951 lines of hashes, a piece of 600 among them |

The long rounds cost some 20 s here: the session took 42.9 s with them, about 23 s without. They run only where the
search proposes placed shapes that clear the 2.7%, which it did not on this card.

**A read of 100,000 tokens against main's executable** (b086d234, built before this change), at the 0.1.19 records'
variables (`$ENV`, [reading.md](reading.md#where-a-prompts-time-goes-and-what-could-halve-it)), one rig job each order:

```
env $ENV KEYHOLE_TUNED=0 $E run $MUX $C4/warm-wiki-1200.bin $C/lead/p100k.bin --tokens 2 --ctx 131072 --ram-gb 16 --head $HEAD4Q --draft 8
```

| order | main's | this |
|---|---|---|
| main first | 1,879.33 tok/s (5,540 experts in VRAM) | 1,869.70 (5,541) |
| this first | 1,861.53 (5,536) | 1,865.00 (5,540) |

The two orders' means, 1,870.4 and 1,867.4 tok/s, are 0.2% apart, less than either job's own (0.5% and 0.2%, the
second run of each job the slower): the same read.

### The Radeon 890M's built-in set (2026-12-21)

The first family whose set is not its maker's. Tunes posted from three of Strix Point's integrated GPUs, every one on
Linux with RADV, each in the report `keyhole-cli tune --share` writes:

| card, driver | file, release | writing | reading | long pieces | kept | report |
|---|---|---:|---:|---:|---|---|
| 890M (PCI device 0x150E), Mesa 26.3.2 | Swift's IQ4_XS, 0.1.21 | +0.3% (0.3) | **+27.9%** (3.0) | +1.0% (0.8) | reading | [#17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7875716054) |
| the same card | UD-IQ2_XXS, 0.1.22 | **+3.5%** (1.0) | **+28.9%** (0.8) | +0.3% (1.5) | writing, reading | [#17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7915450344) |
| another 890M (0x150E), Mesa 26.3.2 | UD-IQ2_XXS, 0.1.22 | +1.9% (0.6) | **+25.5%** (2.0) | +3.2% (1.6) | reading | [#27](https://github.com/iTroy0/Keyhole/issues/27) |
| 880M (its device not in the reports), Mesa 26.2.4 | UD-IQ4_XS, 0.1.21, three runs | −4.1%, −0.6%, −4.8% | +27.0%, **+24.9%**, +27.8% | +1.7%, **+5.9%**, +4.1% | none, reading and long pieces, none | [#17](https://github.com/iTroy0/Keyhole/issues/17#issuecomment-7898922243) |

Gains of the GPU's own time against AMD's set, the noise in brackets; bold where the verdict kept it. Reading gained 25 to
29% in all six runs, on both kinds of file; writing gained on UD-IQ2_XXS and lost in two of the 880M's runs of
UD-IQ4_XS, whose proposals were its own search's.

The family's set is AMD's with its own shapes over it, by the file's experts (`radeon_890m` in engine/src/tune.rs), as
AMD's set itself chooses by them:

- **Experts below 4 bits** (a packing not in `Kq::DENSE`: UD-IQ2_XXS's kind, and the other files under 4 bits): every
  entry the UD-IQ2_XXS tune of the first card kept, writing's and reading's: a written token's shapes (21 entries:
  `q8:260x8192@2=1x2a16` ... `class:16x2=4a8`), a read's (`q4k@2048=4x2x16g128,q4k@256=1x2x4/ahead,q6k@4096=8x2x8g128,
  q6k@2048=8x4x8g128`), the VRAM experts' (`in:iq2xxs=32x2g128,in:iq2xs=32x2`) and the experts by expert's
  (`gate=8x1x512/w8,down=8x1x512/w8`). The second card's tune of the same file kept reading's alone, with the same experts
  by expert's shapes and one of the read's (`q4k@2048=4x2x16g128`).
- **Gate and up in IQ4_XS in every layer** (UD-IQ4_XS's kind): the reading entries of the IQ4_XS tune
  (`q5k@2048=8x4x8g128/apart/from41,q8@8192=64x4x8/exp,q6k@256=1x2x8/ahead,q8@4096=32x4x8g32` and `down=8x1x512/w8`);
  none of writing, which gained nothing there.
- **Other files** (the K-quant files of 4 bits and more): none. A load takes AMD's set and says that a tune may make it
  faster, and a tune of such a file runs the search's second stage, as for a card of no family.

A tune judged against AMD's set before (each of the runs above) is told that its defaults changed, and runs them until
`tune --check` judges it again; a tune's search tries the family's shapes as it tries every known family's.

**Checked on this PC's card standing in for an 890M** (the `tune-test` build in its own target folder,
`KEYHOLE_TEST_CARD=1002:150E KEYHOLE_TUNED=0`): `inspect --json` said `"tune":"built-in"` for UD-IQ4_XS and UD-IQ2_XXS
and `"tune":"none"` for UD-Q4_K_M. The gate of each, a step at a time and with `--batch 46`, printed its hash with the
890M's shapes in its load lines: UD-IQ4_XS `ccedd55e2892fec9` (the read's four entries; the experts by expert gate and up
16x1x512/w8, down 8x1x512/w8), UD-IQ2_XXS `acb35a8928417615` (the experts by expert 8x1x512/w8 both; the VRAM experts
IQ2_XXS 32x2g128, IQ2_XS 32x2), all 1,840 picks the same in each. `cargo test` (`tune::tests::the_890m_takes_its_tunes_shapes_for_the_files_they_measured`):
the states and shapes above, a tune of before turned unverified, every family's lists parsed, and the RX 7900 GRE's set
AMD's as before.

**Not checked**: an 890M itself running this build; the shapes' speed with Windows' driver, or with another Mesa;
whether the 880M gives 0x150E; the files under 4 bits other than UD-IQ2_XXS, whose step's and read's entries match their
kernels only where those have the same packing and shape; a session's speed at the clock (the gains above are of the
GPU's own time, which is not all of a token's).

### Judged once more: the part that gains, where another loses (2026-12-23)

A Radeon 880M was tuned three times on UD-IQ4_XS (the table above): reading gained 27.0%, 24.9% and 27.8% of the GPU's time,
writing lost 4.1%, 0.6% and 4.8%, and in the two runs where writing's loss was clear nothing was kept. The verdict judges the
defaults against one set, every proposal in place, so a loss may come of a part's own shapes or of the set as a whole, and
what gained was never run without what lost.

Now, where one part clearly lost (the interval of its gain at or under -2%) and another clearly gained (kept by the rule of
"A verdict decided by its intervals"), the verdict runs once more as a process of its own, a load and a session, with the
entries of the parts that gained alone over the defaults (`Judgment::alone` and `Decision::of` in engine/src/cli/tune.rs).
They are kept where they still gain and nothing clearly loses then, and the tune file gets that second judging's gains;
where something loses again, or the gain is not there, the defaults are best here; where the gain cannot be told from 2%,
nothing is written. A part whose shapes are not judged again runs the defaults in every arm: it may be left undecided, and
keeps nothing whatever it measures. `--check` does the same with a saved tune. The bits are compared in both judgings.

**A run that judges twice**, on this PC as a card of a maker with no set of its own (`KEYHOLE_TEST_CARD=8086:56a0`, "Other
cards, stood in for on this one", above: the defaults are the kernels as built, so AMD's read shapes gain), its proposals
given by hand in the search's place, eight of AMD's read shapes and three shapes of a written token's largest products slower
than the kernels as built (`KEYHOLE_TEST_PROPOSE`, of the `tune-test` build alone):

```
export KEYHOLE_TEST_CARD=8086:56a0 KEYHOLE_TUNE_FILE=$S/tune.json
export KEYHOLE_TEST_PROPOSE="read:q4k@2048=1x1x16g512/w8/from16;read:q5k@2048=1x1x16g512/w8/from16;read:q6k@2048=1x1x16g512/w8/from16;read:q6k@4096=1x1x16g512/w8/from16;read:q5k@512=1x1x16g512/w8/from16;read:q8@256=8x4x8;read:q8@2048=16x4x8g128;read:q8@4096=32x4x8g128/exp;step:q6k:248320x2048=4x2;step:q5k:12288x2048=4x2;step:q6k:9216x2048=4x2"
$ET tune $MUX --json --head $HEAD4Q --ctx 32768 --ram-gb 16
```

| judging | step of steps | writing | reading |
|---|---|---:|---:|
| every proposal in place | 2 of 2 | -10.1% (noise 0.7%), 134 runs | +9.8% (noise 1.6%), 18 runs |
| reading's shapes alone | 3 of 3 | -0.1% (noise 0.4%), 134 runs | +10.1% (noise 1.4%), 18 runs |

104.1 s in all, no search among them. The bits were the same under both sets in each. The end: `kept: the shapes of reading
alone, judged again: writing -0.1% (noise 0.4%), reading +10.1% (noise 1.4%) of the GPU's time saved; writing clearly lost
with every shape in place (writing -10.1% (noise 0.7%), reading +9.8% (noise 1.6%)) and keeps its defaults`, `state` `tuned`,
the eight read entries in the tune file and none of the three others. By the rule before, nothing would have been kept.

**A stop during the second judging** (the same command, the file `KEYHOLE_STOP` names made at its sixth progress line):
`{"event":"error","message":"stopped during the verdict: nothing changed","stopped":true,"exit_code":1}` 1.4 s after, the tune
file the same bytes, no engine left.

**Tests.** `a_verdict_comes_to_a_state` (cli/tune.rs): a second judging is asked for only of a clear loss beside a clear
gain, and of the parts that gained; kept, lost again, no gain any more and could not tell, each with its sentence.
`a_verdict_s_line_has_every_field`: every field on every verdict line, `first` null where it judged once. `node
app/tests/tune.mjs` and `node app/tests/cli.mjs`, on a scripted engine: a third step whose count begins anew, the report with
both judgings, a re-check of two steps, a stop during the second judging that changes nothing.

**Not checked**: an 880M, or any card where a search's own proposals lose in one part and gain in another; a second judging
of `--check` on a GPU (its steps are checked on the scripted engine); one with the long pieces among the parts, but in the
unit tests; how often noise alone brings a second judging about.

## NemoChonk-Nano's products (2026-12-26)

NemoChonk-Nano's kernels add in an order that follows from a matrix's rows alone, so a shape changes no bit, and its tune has one kind of kernel to look at, the products of
the fixed weights (`engine/src/nemo/tune.rs`; the shapes and the commands: [docs/setup.md](../docs/setup.md#tune-for-this-card)).

```
KEYHOLE_SPARE_GB=0.6 KEYHOLE_TUNE_FILE=T.json $E tune $MN --ram-gb 21 --ctx 32768
```

On the RX 7900 GRE (driver 26.12.1), whose measured shapes are the defaults, 74 s in all:

- **The race**, some 17 s: 248 kernels, twelve sizes of matrix at eight lengths of run, by the card's clock. Every shape had the bits of the kernels' twin on the CPU. For runs of 1
  to 4 positions two shapes beat the default by the 3% it takes, of 48 cells: `m3` on 4,096 rows of 3,072 weights at three positions (27.2 us for 28.2) and `m4` on 3,072 rows of 768 at four (6.2 for
  6.5). For 64 and more none did but on the four rows of the indexer's heads. Between, where the defaults go by few sizes, several did: at 5 to 8 positions `m8` on
  4,096 rows of 3,072 took 28.9 us for 36.3, `row` on the routers' 512 rows 9.8 for 18.5, and at 16 to 63 `m8` there 14.4 for 22.7.
- **The verdict**, 44 s of session behind a load of 15.5 s: writing +0.0% (noise 0.0%: 11.985 ms of the GPU's own work a run with the defaults, 11.971 with the proposals, 11.976
  with the defaults again, 96 runs of 1 to 4 positions), reading +0.1% (noise 1.0%, 12 pieces of 24, 96 and 256). So the defaults stay. The session
  times no run of 5 to 15 positions, so what won there was not judged; what won at 16 to 63 is little of what a piece of 24 takes.

That a verdict sees a difference: with shapes known to be slower on the largest of the matrices that every block has (18,528 rows: `16x1`, `16x2` and `m8`), `--part verdict` alone says writing -3.6%
(noise 1.6%, 11.990, 12.394 and 11.986 ms) and reading -18.7% (noise 8.4%, 207.6, 252.0 and 207.2 ms).

The six gates of the model with an odd shape forced on eleven of the twelve sizes at every length (`KEYHOLE_PRODUCT_SHAPES`) print the hashes they print without: `20b6a7219fc3935f`,
and `0a210e0d63a0f8e4` for the attention's choice.

Not checked: any other card. No tune of this model has kept a shape on a real card yet; that a load takes a kept one is checked by unit tests alone.
