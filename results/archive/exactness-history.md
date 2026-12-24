# Exactness: the gates, and what keeps the bits: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [exactness.md](../exactness.md).

## A release check of main 57da17f (2026-11-27)

**Status:** a release check of the engine as it stood on 2026-11-27 (main `57da17f`): the lab's scripted checks run once each in `qwen` and `qwen-lean`, compared with earlier records. It is a snapshot of that build, and its finding was that nothing was broken. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Main's executable as it stood at 00:28
(`$MAIN/engine/target/release/keyhole-engine.exe`, nothing built; it holds 57da17f's server change, by its
strings). The lab's scripted checks, each run once, six rig jobs, the launchers' flags and effort medium.
Outputs in `results/cache/qwen-check/` (not shipped).

**In short: nothing is broken.** No refusal, no panic, no call the server mangled, no prompt read again, every
task solved at the first try in both modes. Every difference from the records below is explained by a change on
the list, by kernel work merged since the records' run, or by the PC at the time of a run. `qwen-lean` was 15%
faster than `qwen` in the session (35.5 tok/s for 30.9) and 11% faster a task, and its calls and answers were as
good.

### qwen

The session compared with `e2-session-today` and `today2` (`results/quality.md`, "What a token that never
waits still waits for": the default rule, two runs on main of 2026-11-26 08:05, effort low, `KEYHOLE_TIMES=1`). The
tasks compared with `yard-t1` (`results/archive/clients-history.md`, "Sampling: the file's", 11:32, effort low, temperature 1).

| the session | records | this build |
|---|---|---|
| replies at their limit without a whole call | 1, 1: the third, an Edit cut at 384 | 1: the third, thinking closed at 192, then an Edit cut at 384 |
| malformed calls; calls the server mangled; prompts that left the context | 0; 0; 0 | 0; 0; 0 |
| thinking closed by the server | none (the cap of 1,024 lay past 384) | 2 of 8 (replies 3 and 6, at 192), each followed by a call |
| written, tok/s; one reply's | 1,218 at 29.7 and 1,053 at 29.3; 25.8 to 33.4 | 1,264 at 30.9; 26.3 to 39.4 |
| reading, s (request 1) | 42.8 and 42.8 (13.6, 14.4) | 51.2 (19.7) |
| experts in VRAM at load | 2,706 | 3,570, of which 576 are where the keys go |
| written picks of replies 1 to 7: VRAM, RAM, SSD; stood in for | 50.8, 48.8, 0.40%; 8.8% and 50.5, 49.1, 0.47%; 9.4% | 56.7, 43.0, 0.29%; 7.2% |
| GPU's clock, ms a token: up to the picks, shared and VRAM experts, idle until the CPU's sums, output: a token | 11.55, 2.45, 16.17, 1.25: 31.41 and 11.65, 2.45, 16.30, 1.25: 31.65 | 10.23, 2.60, 17.57, 1.24: 31.65 |
| CPU's clock: the experts that are there (us an expert), waiting for reads | 11.60 (44.7), 5.11 and 11.78 (45.1), 4.92 | 11.19 (47.7), 6.43 |
| outside the engine, ms a token | not printed then | 0.14 |
| the first request's prompt | 1,365 | 1,339 |
| RAM locked at load | yes | no |

| the five tasks | records | this build |
|---|---|---|
| solved; cut off; malformed | 5 of 5; 0; 0 | 5 of 5; 0; 0 |
| tokens written (up to the right answer) | 3,487 (1,860) | 3,841 (2,255) |
| thinking closed by the server | 1, at 1,024 | 3, at 750 |
| a task, without the restore | 21.2 s | 20.0 s |
| one reply's tok/s | 36.9 to 42.3 | 41.6 to 45.4 |
| experts in VRAM at load | 2,684 | 3,570 |
| picks from VRAM; stood in for | not printed | 68.2%; 3.2% |
| GPU's clock, as above | not printed | 9.65, 2.91, 8.59, 1.24: 22.38 |
| outside the engine (temperature 1) | not printed | 0.16 |

| the server's handling of calls and thinking | records | this build |
|---|---|---|
| `cases`: the cut-off reply sent back (request 2) | kept 1,221 of 1,243, all it held; 0.89 s | kept 1,221 of 1,243, all it held; 0.73 s |
| `cases`: the call sent back with its arguments reversed (request 4) | kept 1,336 of 1,367, all it held (a Bash call); 0.79 s | kept 1,373 of 1,404, all it held (an Edit of four arguments); 0.71 s |
| `think`: the order board | cap 1,024 at low: closed there, a Bash call listing the directory; 1,096 written in 31.4 s | cap 700, half of 1,400: closed there, a Bash call (`ls -la && node -v`); 760 written in 22.0 s |
| `think`: the snake game | at 1,024 not a pair (thought 1,400, 573 and 480 tokens) | thought 352, not closed, then a Bash call cut at 1,400 by `max_tokens` |

The `cases` records are `results/clients.md`'s "A scripted session: the benchmark" (main's column), the `think`
records its "A cap on how long a reply thinks".

### The differences, and what explains each

1. **Thinking closed by the server at 192 tokens in the session, 700 in `think`, 750 in the tasks**: the cap at
   half of a reply's room (57da17f), on purpose. Every close was followed at once by a well-formed call or by
   the answer. Medium's own cap of 2,048 was never reached: no request here had room for it.
2. **The third reply still ends inside an Edit at 384 tokens**, in both modes, as in every record: the script's
   limit. The Edit of `ask` is longer than what 192 tokens of thinking leave. No change caused it, and the cut
   call costs nothing: request 4 kept all the server held (4,654 of 4,686; lean 4,620 of 4,652).
3. **The first prompt is 1,339 tokens for 1,365**: effort medium. The template gives low a sentence ("Keep your
   thinking brief ...", `qwen.rs` `LOW`) and medium none.
4. **More experts in VRAM and more picks there** (qwen 2,706 to 3,570, VRAM's share 50.7 to 56.7%, stood in for
   9.1 to 7.2%; lean 3,646 to 3,800): the context's positions take VRAM only as it fills (9bb2a4a: 576 at load
   without a switch, 288 with KV16), with exact-size memory (09714bd, 122) and the indexer's ring (b726f12, 77)
   for qwen, whose record predates both. On purpose. Lean's set is the finer one, which saves 629 MB where the old
   one saved 944, so the switch adds fewer experts than it did. More picks from VRAM is also why the GPU's shared
   and VRAM experts take 2.60 ms where they took 2.45.
5. **The GPU's layers up to their picks**: qwen 11.6 to 10.23 ms. Kernel work merged after the records' run at
   08:18 on 2026-11-26 explains it: a step's products asking four steps ahead (1b4fc6f, 0.7 ms), the two
   write-backs asking for five elements (0499562, 0.4 ms), and the attention's scores in a kernel of their own
   (da947db, 0.14 to 0.22 ms), 1.2 to 1.3 ms by their own figures. None of the five changes on the list explains it. Lean 8.64 to 9.13:
   `iq4-finer` keeps the first 15 layers' `attn_qkv_gate` in Q8_0, on purpose (`results/quality.md` has 8.43
   to 8.92 on the code reply).
6. **qwen's session read for 51.2 s where the records took 42.8, and its first two replies were slower** (26.3
   and 30.9 tok/s for 30.8 and 30.7). The PC at the time explains it, not the build. The load came right after
   another job and RAM was not locked ("room for 8642 in RAM (NOT locked)"). Through reply 2 the CPU's
   experts fit 74 to 79 us an expert, where the bus's floor is 44, and 47.7 by the end. The first batch's moves
   took 59.6 ms a layer where other runs took 14 to 20. In the same hour, lean's session and the qwen tasks
   loaded with RAM locked and read at the records' speed (request 1: 15.2 s for 15.3).
7. **Waiting for reads is 1.4 ms a token longer in qwen's session (6.43 for 4.9 to 5.1) and 0.7 in lean's (5.73
   for 5.06)**, with fewer picks from the SSD. No change on the list explains it. The drive's and the CPU's parts
   of a token move by 1 to 2 ms between runs (`results/README.md`), and qwen's run also had RAM unlocked. One run each
   does not settle it. The two builds in alternation in one job would.
8. **The tasks wrote more tokens** (qwen 3,841 for 3,487, lean 3,590 for 2,982): effort medium (no "keep it
   brief"), with three replies closed at 750. On purpose.
9. **The tasks' replies ran faster** (qwen 41.6 to 45.4 tok/s for 36.9 to 42.3, lean 43.4 to 48.0 for 39.6 to
   46.2). The sampler explains part of it: outside the engine takes 0.16 ms a token over 2,822 tokens drawn at
   temperature 1, where the old draw cost a thinking token 4.5 ms (`results/writing.md`). The rest is, for
   qwen, the 886 more experts in VRAM. One run does not split the two.
10. **The session's tok/s**: qwen 30.9 for 29.3 to 29.7 (more experts in VRAM, less the slow first two replies;
    replies 3 to 8 alone 31.5 for 29.0 to 29.5); lean 35.5 for 36.1 (the finer set's 0.5 ms more on the GPU, and
    another text). The sampler plays no part: the session runs at temperature 0.
11. **The replies differ from the first request on** (medium's prompt), so the sessions wrote other tokens
    (1,264 and 1,379). After the cut edit, the model in both modes read again the lines it had been told were
    updated. That is the script's fixed results, as the records saw ("it read where it was handed 'updated'").
12. **RAM was not locked in 2 of the 6 loads** (qwen's session and lean's tasks), each one straight after another
    job. The same happened in 3 of 36 earlier session logs in `C/session`. The lock asks for 25 GB of
    working set, and the PC had 24.9 GB free afterwards. That is the PC, not the build: a risk for a user's
    start, which the status window names when it happens.

The self-checks need no rig, and all three pass: `python -I lab/session.py check` "self-check passed";
`python -I lab/tasks.py check` "self-check passed"; `node code-tools.mjs test` "ok". The server logs hold
numbers only: the tasks' logs, without `KEYHOLE_TEXT`, have no words of a prompt or a reply. No log has a
warning, an error or a refusal.

### The commands

`lab/session.py` takes `KEYHOLE_EFFORT` for every request it sends (unset: low, as before), and
`lab/serve-tasks.sh` takes `ENGINE` (unset: the repository's build). Both are this branch's. `--vision` is passed
as the launchers pass it when serving; no picture was sent.

```
M=C:/path/to/Keyhole; E=$M/engine/target/release/keyhole-engine.exe
V=$M/models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
MFLASH=$M/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf; WARMQ=$M/results/cache/qwen-engine/warm-wiki-1200.bin
LEAN="KEYHOLE_IQ4=$M/results/cache/qwen-lossy/iq4-finer KEYHOLE_KV16=1"          # for qwen-lean only
# the session, 8 requests (a1-session-qwen; with $LEAN: a2-session-lean): 110 to 115 s with the load
KEYHOLE_EFFORT=medium KEYHOLE_TURNS=1 KEYHOLE_TIMES=1 WHO=qwen-check bash lab/session.sh qwen session OUT $E --vision $V
# the five tasks (b1-tasks-qwen; with $LEAN: b2-tasks-lean): one job of some 150 s each
KEYHOLE_TEMPERATURE=1 KEYHOLE_TURNS=1 KEYHOLE_TIMES=1 PY=$M/.venv/Scripts/python WHO=qwen-check ENGINE=$E \
  bash lab/serve-tasks.sh $M/results/cache/tasks/qwen/dev.json 0,2,3,4,5 medium OUT.jsonl $MFLASH $WARMQ --ctx 32768 --ram-gb 24 --no-wait 0 --vision $V
python -I lab/tasks.py chat-score $M/results/cache/tasks/qwen/dev.json OUT.jsonl
# the cases and the thinking, qwen (c1-cases-qwen, c2-think-qwen)
KEYHOLE_EFFORT=medium KEYHOLE_TURNS=1 KEYHOLE_TIMES=1 WHO=qwen-check bash lab/session.sh qwen cases|think OUT $E --vision $V
```

### Not tested

- Claude Code itself: the API was spoken directly. Its replies of 8,192 tokens, where medium's cap of 2,048
  applies; a session past 5,600 tokens of context, a compaction, a context filled past five slots.
- A picture (`--vision` was given, no picture was sent); a document block, which is now a line of text; the
  write tool and the web tools beyond their self-test; the session at temperature 1 (`KEYHOLE_SAMPLE`).
- `qwen-exact`, the head, contexts other than 32,768, efforts other than medium.
- One run of each line. No control was run.

## The GPU's part of a written token, kernel by kernel

### The gates

On this pass's tree merged with main (9d6b2c6), one rig job a group (`g1.txt` to `g4.txt`):
`cargo test` 148 passed; `verify $MFLASH $C/qwen-engine/warm-wiki-300.bin $C/model-check-qwen.bin
--vram-gb 9 --still` `f6619eb5c28cdb77` a token at a time and with `--batch 46` (3,255 experts in VRAM,
all 2,208 picks, KL 1.3e-9); with `--batch 46 --trades 0` and no `--still` `af0aea7703ac6ea4`; the
budget of 8 (`model-check-qa-k8.bin --top-k 8 --still`) `0887f49479e0968f` a token at a time and with
`--batch 49`, all 2,352 picks; `back` "the same bits at 9 of 9 rows", `2ccb92608d152a86`; the 8-bit
file with `--batch 46` `c275fb8359f772a7` (1,723 experts in VRAM); Ornith-1.5-35B-A3B with
`--batch 54` `94559c10398e2a9d` (4,412 in VRAM, KL -3.6e-10); `lab/start.py short` "all checks passed".

### The gates on this build

On this build before and after main (88ea084) was merged into it, the same each time: the unit tests
(168 passed, then 169, every line "0 failed"); the gates through a run of more than 8 positions,
which this change reaches: the 8-bit file `--batch 46` `c01cb1a95f03ab1d`; the IQ4_NL-experts file
`--batch 46` `7b1ae35bde8da98a`; the 8-bit file with a budget of 8 blocks (`--top-k 8 --batch 49`)
`ab9d8fa397960c8b`; UD-Q4_K_M `--batch 46 --long 1 --scratch-from 1` `df8e07a8ebf5956c`; Flash-Next
`--batch 46` `f6619eb5c28cdb77` and with a budget of 8 blocks `0887f49479e0968f`. Every one as before.
Not run: the gates of a token at a time and of `--batch 4`, whose runs keep ATTEND.

### The gates on this build

On the final build (main 6da9918 merged): the unit tests (169 passed, every line "0 failed"); the
gates through a run of more than 8 positions, which both changes reach: the 8-bit file `--batch 46`
`c01cb1a95f03ab1d`; the IQ4_NL-experts file `--batch 46` `7b1ae35bde8da98a`; the 8-bit file with a
budget of 8 blocks (`--top-k 8 --batch 49`) `ab9d8fa397960c8b`; UD-Q4_K_M `--batch 46 --long 1
--scratch-from 1` `df8e07a8ebf5956c`; Flash-Next `--batch 46` `f6619eb5c28cdb77` and with a budget of 8
blocks `0887f49479e0968f`. And the gates of runs of 8 positions or fewer, which now take the delta
rule's kernel with its old walk in a branch of its own: the 8-bit file `--batch 4`
`c01cb1a95f03ab1d`, the head's cache `eed15236e4922751` ("the same bits"), Flash-Next's `back`
`2ccb92608d152a86`. Every one as before. With main (03de0a9) merged in after them: the 8-bit file `--batch 46`, its budget of 8 and Flash-Next `--batch 46` as before (the unit tests were not run again).

### The gates

On this build's engine (`fc98ded`; the code after it changes kbench, comments and the unit tests only), each
recorded hash: Qwen4-35B-A3B's 4-bit-experts file `7b1ae35bde8da98a` a token at a time and with `--batch 46`,
with experts moving `8186ed5c33755dce` twice; its 8-bit file `c01cb1a95f03ab1d` a token at a time, with
`--batch 4` and `--batch 46`, its head's cache `eed15236e4922751` filled by the chains and in runs of 8, the
GPU's ten best the CPU's at 282 of 282 draft steps, the written reply `46df262d3e0cafc5`, the budget of 8
`ab9d8fa397960c8b`; UD-IQ4_XS `ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M with experts moving
`1473da52e9df4fdb` twice; Flash-Next `f6619eb5c28cdb77` a token at a time and with `--batch 46`, `back`
`2ccb92608d152a86`, the budget of 8 `0887f49479e0968f`; every pick the lab's in each `verify`. `cargo test`
on the final code: 173 passed, every line "0 failed". `kbench rewrites delta` and `rewrites class`: the same
bits. Not run: UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, the long pieces by expert, Flash-Next with experts
moving, `KEYHOLE_LATE=0`, the tokenizer and chat format (untouched).

### The gates

On the final code's engine (`2e83754`), each recorded hash (`gates.sh` and `gatecheck.py` of the study's
scratch folder): Qwen4-35B-A3B's 4-bit-experts file `7b1ae35bde8da98a` a token at a time and with `--batch
46`, with experts moving `8186ed5c33755dce` twice; its 8-bit file `c01cb1a95f03ab1d` a token at a time, with
`--batch 4` and `--batch 46`, its head's cache `eed15236e4922751` filled by the chains and in runs of 8, the
GPU's ten best the CPU's at 282 of 282 draft steps, the written reply `46df262d3e0cafc5`; UD-IQ4_XS
`ccedd55e2892fec9`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M with experts moving `1473da52e9df4fdb` twice;
every pick the lab's in each `verify`. Flash-Next `f6619eb5c28cdb77` a token at a time and with `--batch 46`, every pick the lab's. `cargo
test` on the final code: 174 passed, every line "0 failed". `kbench rewrites delta`: the same bits. Not run:
UD-Q4_K_M a token at a time and its long pieces, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, the budget of 8,
Flash-Next with experts moving and `back`, `KEYHOLE_LATE=0`, the tokenizer and chat format (untouched).

### The gates

On this build's engine (`62683fa`), each recorded hash (`gates.sh` and `gatecheck.py` of the study's scratch
folder): Qwen4-35B-A3B's 4-bit-experts file `7b1ae35bde8da98a` a token at a time and with `--batch 46`, with
experts moving `8186ed5c33755dce` twice; its 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4`
and `--batch 46`, its head's cache `eed15236e4922751` filled by the chains and in runs of 8, the GPU's ten best
the CPU's at 282 of 282 draft steps, the written reply `46df262d3e0cafc5`; UD-IQ4_XS `ccedd55e2892fec9`;
UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M with experts moving `1473da52e9df4fdb` twice; Flash-Next
`f6619eb5c28cdb77` a token at a time and with `--batch 46`; every pick the lab's in each `verify`. `cargo test`:
174 passed, every line "0 failed". Not run: UD-Q4_K_M a token at a time and its long pieces, UD-Q4_K_XL,
UD-Q5_K_XL, UD-Q6_K_XL, the budget of 8, Flash-Next with experts moving and `back`, `KEYHOLE_LATE=0`, the
tokenizer and chat format (untouched).

### The gates

On this build's engine (`6ed81ba`), each recorded hash with every pick the lab's: Qwen4-35B-A3B's 8-bit file
`c01cb1a95f03ab1d` a token at a time, with `--batch 4` and `--batch 46`, with experts moving `29eeef05169b0f04`, the
budget of 8 `ab9d8fa397960c8b`, the reply `46df262d3e0cafc5`, its head's cache `eed15236e4922751` filled by the
chains and in runs of 8 (the GPU's ten best the CPU's at 282 of 282 draft steps); the 4-bit-experts file
`7b1ae35bde8da98a` a token at a time and with `--batch 46`, with experts moving `8186ed5c33755dce` twice,
`KEYHOLE_LATE=0` `ff090eeae4de6577`, `--batch 46 --trades 0` `401d9f82e94733f6`; UD-IQ4_XS `ccedd55e2892fec9` (also
`--batch 46`), by expert `891f4e9347a00485`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac` (also
`--batch 46`), with experts moving `1473da52e9df4fdb` twice, `KEYHOLE_LATE=0` `21dc5e3f7572de96`, by expert
`df8e07a8ebf5956c`; UD-Q4_K_XL `381635b3faf68f69` (also `--batch 46`), by expert `c09200d20c5c058d`; UD-Q5_K_XL
`5cf04e8ebdc5db2d` (also `--batch 46`); UD-Q6_K_XL `0327825f23a1ce3d`; Flash-Next `f6619eb5c28cdb77` a token at a
time and with `--batch 46`, with experts moving `17824bbef4fa73ec`, `--batch 46 --trades 0` `af0aea7703ac6ea4`, the
budget of 8 `0887f49479e0968f`, `back` `2ccb92608d152a86`. `cargo test`: 175 passed, every line "0 failed".
`kbench rewrites`: the same bits.

### The gates

On the first pieces' code (`6ac2348`), each recorded hash with every pick the lab's: Flash-Next `f6619eb5c28cdb77` a token at a
time and with `--batch 4`; Qwen4-35B-A3B's 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4` and `--batch
46`; the 4-bit-experts file `7b1ae35bde8da98a` a token at a time, with `--batch 3`, `--batch 4` and `--batch 46` (5,086
experts in VRAM); UD-IQ4_XS `ccedd55e2892fec9` a token at a time, with `--batch 2`, `--batch 4`, `--batch 8` and `--batch
46` (5,281); UD-Q4_K_M `60a33d67c58763ac` a token at a time and with `--batch 4` (3,909). `cargo test`: 176 passed, every
line "0 failed". `kbench rewrites`: the same bits. Not run: UD-Q5_K_M, the XL files, the budget of 8, experts moving,
`back`, the head's checks (`mtp`), the tokenizer and the chat format (untouched). The later pieces (runs of five to
eight, the state in two copies) were not gated here: `kbench rewrites` printed the same bits.

## A LoRA adapter merged at the load (`KEYHOLE_LORA`)

### The gate

The lab's merge (`lab/qlora.py`, numpy, by the same rule, Q8_0 only) writes the merged tensors alone in
`KEYHOLE_FIXED8`'s format; `lab/qwen4.py --fixed8` reads them in place of the model's, and gives the gate's reference
with the adapter in. One rig job each:

```
$PYCPU -I lab/qlora.py $A $MFLASH $L/merged.gguf
# .../merged.gguf: 96 tensors merged (alpha 1), 885,719,040 bytes of weights; SHA-256 40a207e46b28e131158600e6d067bac9f38ce44e88baed0e15bac48f135ce687
#   of their 833,617,920 weights' codes 467,157,397 changed (56.04%); of their 26,050,560 blocks' scales 22,941,912 (88.07%)
#   the change in the weights, as a share of their energy: 1.239e-03
$PYCPU -I lab/qwen4.py run $MFLASH engine/fixtures/qwen-ref-prose-tokens.json $L/prose-lora 110 --fixed8 $L/merged.gguf   # 47 s
$PYCPU -I lab/qwen4.py model-check $L/prose-lora $L/model-check-lora.bin
```

A rank-1 change moves more than half of the codes by a step: it changes 88% of the blocks' largest weight, and with
it their scale.

```
$E verify $MFLASH $W $C/model-check-qwen.bin --vram-gb 9 --still                                      # unset
KEYHOLE_LORA=$A $E verify $MFLASH $W $L/model-check-lora.bin --vram-gb 9 --still [--batch 46]
KEYHOLE_FIXED8=$L/merged.gguf $E verify $MFLASH $W $L/model-check-lora.bin --vram-gb 9 --still      # the lab's bytes
KEYHOLE_LORA=$A $E verify $MQ8 $W $C/q8-file/model-check-q8.bin --vram-gb 9 --still
KEYHOLE_FIXED8=$L/merged.gguf $E verify $MQ8 $W $C/q8-file/model-check-q8.bin --vram-gb 9 --still
KEYHOLE_FIXED8=$F8 KEYHOLE_LORA=$A $E verify $MFLASH $W $C/qwen-fixed8/model-check-fixed8.bin --vram-gb 9 --still
KEYHOLE_FIXED8=$L/fixed8-and-merged.gguf $E verify $MFLASH $W $C/qwen-fixed8/model-check-fixed8.bin --vram-gb 9 --still   # F8's 100 tensors and the 96 merged in one file
```

| the run | the load | against its check file | hash |
|---|---|---|---|
| the 4-bit file, unset | 3,255 experts in VRAM | all 2,208 picks; KL 1.3e-9; 46 of 46 | `f6619eb5c28cdb77` (of record) |
| **the adapter**, a token at a time | `KEYHOLE_LORA: 96 tensors merged from ...: rank 1, scale 1 (alpha 1), in 2.1 s`; 3,255 experts in VRAM | **all 2,208 picks; KL 3.7e-9; 46 of 46** (the lab's reference with the adapter) | **`e9f28ab299af01f7`** |
| the adapter, one batch of 46 | the same | the same | `e9f28ab299af01f7` |
| the lab's merged bytes by `KEYHOLE_FIXED8` | `KEYHOLE_FIXED8: 96 tensors from .../merged.gguf`; 3,255 | the same | `e9f28ab299af01f7` |
| the 8-bit file, the adapter | 96 merged, 2.1 s; 1,723 experts in VRAM | 872 of 2,208 picks differ, KL 9.4e-4 (its reference is without the adapter) | `64126888008857da` |
| the 8-bit file, the lab's merged bytes | 1,723 | the same | `64126888008857da` |
| `KEYHOLE_FIXED8` and the adapter | `KEYHOLE_FIXED8: 100 tensors from ...`, then 96 merged; 3,255 | 846 of 2,208 picks differ, KL 8.7e-4 (its reference is `KEYHOLE_FIXED8`'s, without the adapter) | `300f589e406c9770` |
| one side file of both | `KEYHOLE_FIXED8: 196 tensors from ...`; 3,255 | the same | `300f589e406c9770` |

- **The engine's merge is the lab's to the bit**: the same hash of every position's logits and last hidden state
  from the merge and from the lab's bytes, on both files and beside `KEYHOLE_FIXED8`. The lab computes the merge
  with numpy and ggml's rule; the engine with its own code (`lora.rs`).
- **The merge is the model the reference computes**: the lab's 32-bit pass with the lab's merged tensors picks what
  the engine picks, KL 3.7e-9, the size of every gate's (1.3e-9 unset, -3.3e-9 for `KEYHOLE_FIXED8`'s mix).
- The 8-bit file's tensors that the adapter names are the 4-bit file's bytes: the lab's merge of the 4-bit file's
  gives the 8-bit file's hash.
- On the gate's 46 tokens of prose the adapter moves 846 to 872 of 2,208 picks and the next token's KL by 8.7e-4 to
  9.4e-4, at 46 of 46 top tokens: short prompts flatter a change (`results/quality.md`); the 250-token replies
  below say its size.

At the load, a file that is not an adapter and an engine of the other model family stop with one line:

```
KEYHOLE_LORA=$MFLASH $E verify $MFLASH $W $L/model-check-lora.bin --vram-gb 9 --still
# Error: Custom { kind: Other, error: "KEYHOLE_LORA: .../Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf: not a LoRA adapter (general.type \"model\", adapter.type \"\")" }
KEYHOLE_LORA=$A $E verify $M20 $C/wiki-20b.bin $C/model-check-20b-160.bin --ram-gb 1
# Error: Custom { kind: Other, error: "KEYHOLE_LORA: an adapter is merged into Qwen3.8-Flash-Next only, and this is gpt-oss" }
```

## Qwen3.8-Flash-Next: numbers

### Stage 1: the model runs in our engine and equals the lab's reference

Commit `f66d902`, before the weight format was in; the gate was run on that
build. All fixed weights in VRAM, every layer on the GPU up to the experts'
input and the router's picks, routed experts on the CPU and read from the file at each
use (a shortcut of this stage).

```
engine check MFLASH C/expert-check-qwen.bin
engine verify MFLASH C/model-check-qwen.bin        (46 tokens of prose, one at a time; the check files are the lab's, lab/qwen4.py)
```

| The run | Result |
|---|---|
| one expert (layer 5, expert 7) against the lab's reference | off by 7.85e-7 of the largest output |
| 46 tokens against the lab's reference | all 2,208 picks of 10 experts the same; the same most likely token at 46 of 46; KL 1.3e-9; the experts' input off by at most 2.9e-6 |
| hash of record for this gate | `2287413ea8ae59ea` |
| load | 3.4 s |

- **Against llama.cpp** b12675 on the same file and tokens (the run on the merged
  main, `engine against MFLASH WARM C/qwen-ref/prose-tokens.bin
  C/qwen-ref/prose-llama-cpu.gguf C/qwen-ref/prose-llama-gpu.gguf`): KL 8.42e-4 (its CPU
  backend) and 7.09e-4 (Vulkan), the same most likely token at 46 of 46. llama.cpp's two
  backends differ from each other by 5.42e-4, so the engine is as close to llama.cpp as
  llama.cpp is to itself; the gap is llama.cpp's 8-bit activations.
- The lab's reference (`lab/qwen4.py`, merged; `selfcheck` passes) on two more prompts,
  code, 55 tokens, 55 of 55 and KL 4.0e-4; question and
  answer, 49 tokens, 47 of 49 for every pair, llama.cpp against itself included (the
  flips sit at near ties). With one deliberate mistake in a layer the reference falls to
  10 of 46 and KL 5.7: a real error looks nothing like these distances.
- **This model amplifies rounding**: rounding activations as llama.cpp does moves the
  residual by 10 to 20% at the last layer and a tenth of the mid-layer picks. So the
  tight gate is the lab's f32 reference (1e-9), not llama.cpp, and past 2,050 positions
  two correct implementations may pick different blocks to attend to.

Not repeated:
- **Speed of this stage: 2.9 tok/s**, by design slow: a token is 16 ms on the GPU, 164 ms
  reading experts from the file and 149 ms computing them in plain loops.
- **The GPU's part alone is 13.3 ms a token** (15.2 at position 2,000): 8.4 ms of it the
  8-bit products over 4.11 GB at 488 GB/s, as computed beforehand (8.5).
- **VRAM:** 6.71 GB used with keys and values for 32,768 positions: room for about 3,300
  experts.
- **A first look at how well the tiers will serve this model:** 3,300 experts chosen on
  150 tokens of Wikipedia serve 76% of the next 150 tokens' picks; with 7,000 more in RAM,
  95%. (gpt-oss-120b's VRAM serves about 55 to 60% of its reads.)
- The model document needed no correction to build from.
- Not built in this stage: the experts in the tiers (stage 2), the indexer that limits
  attention past 2,050 positions (the engine attends to all positions there), batches,
  never waiting, the server.

## Host time behind a written token on an RX 9070 XT and a Ryzen 9 5900X

### The checks run

Driver: the records above were measured on driver 32.0.31044.16. The AMD installer moved this PC to
32.0.32029.2010 on 2026-12-10 (its Vulkan component then had to be installed on its device by hand:
`pnputil /add-driver amdvlk.inf /install`); the checks below are on 32.0.32029.2010, each build of
upstream `7b196ae` and of this change copied into its own worktree and built there.

**The tests.** `cargo build --release --offline` and `cargo test --release --offline --no-fail-fast`
(manifest `engine/Cargo.toml`) on 32.0.32029.2010: upstream 173 passed, 7 failed (the three K-quant
tests whose harness asserts AVX-512, and `top10_is_the_cpus`, `products_give_each_position_the_same`,
`experts_for_a_run_alone_and_by_expert`, `dense_products_of_a_step_and_of_a_batch`: on this driver
`the_kernel_lays_out_what_split_does` passes); this change the same 173 and 7; with the RDNA4 loops pull request merged, 180 passed, 3 failed. No new warning from the build. `node
docs/check-links.mjs`: 0 broken.

**The bits.** The code prompt, 64 tokens, the experts held still (`--vram-gb 9 --still`) and pieces
of 256 (`--batch 256`, so that no piece goes through the scratch, whose sums follow what RAM holds),
with `KEYHOLE_TRACE`, the rest as the command above, KEYHOLE_SPARE_GB=0.6:

| build | trace (md5 of the file, 1,662 lines) | text |
|---|---|---|
| upstream `7b196ae`, twice | `f162ca605e47e12d`, `f162ca605e47e12d` | `9a43fe91f91d` |
| this change | `f162ca605e47e12d` | `9a43fe91f91d` |
| this change, `KEYHOLE_POOL_PIN=1` | `f162ca605e47e12d` | `9a43fe91f91d` |
| this change, `KEYHOLE_REAP=0 KEYHOLE_CHAIN_AHEAD=0 KEYHOLE_ONE_SUBMIT=0 KEYHOLE_BEHIND_AHEAD=0` | `f162ca605e47e12d` | `9a43fe91f91d` |
| this change with the RDNA4 loops pull request merged | `f162ca605e47e12d` | `9a43fe91f91d` |

(Without `--batch 256`, upstream's own two runs part at the prompt's tenth layer-row: the scratch.)

**The speed.** The code prompt, 600 tokens, by the command above with KEYHOLE_SPARE_GB=0.6, in one
rig job in this order (the text `6c27cc72e1f3` in all fourteen):

| round | upstream | + loops PR | + host-time PR | host-time PR, `KEYHOLE_POOL_PIN=1` | both PRs |
|---|---|---|---|---|---|
| 1 (this order) | 140.95 | 148.37 | 145.02 | 143.70 | 145.54 |
| 2 (the reverse) | 140.00 | 146.13 | 145.26 | 148.49 | — |
| 3 (as 1) | 142.09 | 139.38 | 158.95 | 164.21 | 163.39 |

tok/s written. The job sped up some 15 tok/s within its third round, between the loops PR's run and
the host-time PR's (the CPU's experts, 24 to 40 us a call, moved with it), so the rounds are what to
compare, not the means. Every run of the host-time PR wrote faster than every run of upstream. From
the layers' end to the wait for the logits, passes of one position: upstream 2.19, 2.27, 2.25 ms;
the host-time PR 0.94, 1.02, 0.98; with `KEYHOLE_POOL_PIN=1` 0.95, 0.96, 0.81, and the pool's call
17 to 19 us for 29 to 31.

**Not checked:** the model gates (their check files were not on this PC; run since on the
reference PC, below); a CPU without two threads a core, for `KEYHOLE_POOL_PIN` (it pins worker i to
logical processor 2(i + 1), which assumes Windows' numbering of a core's two threads); Flash-Next
on this PC; a served session.

## Linux on the RX 9070 XT: the gates, pictures and the app

### The gates

The check files were made here by the lab (not tracked; `CONTRIBUTING.md`, "The gates"):

```
results/cache/.venv/bin/python -I lab/qwen4.py run $MFLASH $F/qwen-ref-prose-tokens.json $C/qwen-ref/prose-state 165   # 66 s, one job
results/cache/.venv/bin/python -I lab/qwen4.py model-check $C/qwen-ref/prose-state $C/model-check-qwen.bin             # 90,955,088 bytes, as recorded
results/cache/.venv/bin/python -I lab/qwen4.py run $MUX $F/qwen-ref-prose-tokens.json $CQ/iq4xs/state 160              # 59 s, one job
results/cache/.venv/bin/python -I lab/qwen4.py model-check $CQ/iq4xs/state $CQ/iq4xs/model-check-prose.bin             # 75,867,088 bytes, as recorded
```

UD-IQ4_XS's check file has the recorded size and another SHA-256 (`1c28588e...` here, `e37470bc...` in
[../files.md](../files.md#unsloths-gguf-files-of-qwen4-35b-a3b-on-the-engine-the-gate-the-distance-from-the-8-bit-file-the-speeds)): the lab's f32 sums on this CPU and torch differ in their last bits. Its
warm-up, `$C4/warm-wiki-300.bin`, was cut from the tracked `engine/fixtures/qwen4-35b-warm-wiki-1200.bin`
(its header's token count set to 300 and its first 300 tokens' picks kept), and has the recorded
SHA-256 `11542464...`.

| Gate | Command | Here | The reference PC |
|---|---|---|---|
| Unit tests | `cargo test --release --offline --manifest-path engine/Cargo.toml` | 232 and 1 passed, 0 failed, 1 ignored (`keep.rs`, ignored on every system) | every line `0 failed` |
| Tokenizer | `$E tokcheck $MFLASH $F/qwen-texts.bin` | 329 of 329 | 329 of 329 |
| Chat format | `$E servecheck $MFLASH $F/qwen-requests.json $F/qwen-requests.bin` | 27 of 27 | 27 of 27 |
| Flash-Next, a step | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still` | 2,208 picks, KL −1.3e-10, `363cb9133126888f` | `f6619eb5c28cdb77` |
| the same, `--batch 2`, `--batch 8` | | `363cb9133126888f` | `f6619eb5c28cdb77` |
| the same, `--batch 46` | | `2eb3233a9c05aacb` | `f6619eb5c28cdb77` |
| the same without `--still` | | 2,208 picks, `e0a67ce555979198` | `17824bbef4fa73ec` |
| UD-IQ4_XS, a step | `$E verify $MUX $C4/warm-wiki-300.bin $CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still` | 1,840 picks, KL −3.0e-10, `351aee71b486d447` (twice) | `ccedd55e2892fec9` |
| the same, `--batch 2`, `4`, `8` | | `351aee71b486d447` | |
| the same, `--batch 9`, `16`, `17`, `32`, `46` | | `2e59c139ed689541` (46 twice) | `ccedd55e2892fec9` (46) |

The other gates (the sparse attention, going back to a checkpoint, the 8-bit and other unsloth files,
one expert's `check`) were not run: their check files or models are not on this PC.

**Where the step and the batch part, ruled out.** UD-IQ4_XS, `--still --batch 46` against a step, each
run in a job of its own: the CPU's kernels (`KEYHOLE_SIMD=plain` and `avx2`: the same two hashes), the
loops written out (`KEYHOLE_UNROLL=1` and `0`: the same), the matrix units (`KEYHOLE_MMA=0`: the same),
the scratch (`--scratch-from 100000`) and its balance (`KEYHOLE_BALANCE=0`): `2e59c139ed689541` in all.
The Linux port changes no kernel and no sum: its engine changes are the file's opening, the store's
memory, thread pinning, signals and the adapter's choice (`git diff origin/main linux-app -- engine/src`).
The unit tests' own step-against-batch checks (`dense_products_of_a_step_and_of_a_batch`,
`experts_for_a_run_alone_and_by_expert`) pass on this driver. Not found: which kernel first parts
(a `KEYHOLE_TRACE` of each, compared row by row, would say), and whether Windows on this card parts
the same way ([../cards.md](../cards.md#a-second-pc-rx-9070-xt-rdna4-and-ryzen-9-5900x-no-avx-512) ran no model gate there).

With the gate's warm-up replaced by the 1,200-token one, the step's hash changed from run to run
once: the first run after a build gave `f318c9568ae465a2`, the next four `94a5d340750dce26`; with the
gate's own warm-up, every repeated run gave the same hash.

## Qwen3.8-Flash-Next from its 8-bit file

### The gate

The 4-bit file's gate, made for this file: the lab's pass of the same 46 tokens of prose, and the
engine held against it with the hot set pinned and still. The lab reads every tensor's type from
the file's table (`lab/qwen4.py`, `decode`), so it needed no change.

```
$PYCPU -I lab/qwen4.py expert-check $MQ8 $C/q8-file/expert-check-q8.bin               # layer 5, expert 7
$E check $MQ8 $C/q8-file/expert-check-q8.bin
$E kernels $MQ8
$PYCPU -I lab/qwen4.py run $MQ8 engine/fixtures/qwen-ref-prose-tokens.json $C/q8-file/prose-exact 150
$PYCPU -I lab/qwen4.py model-check $C/q8-file/prose-exact $C/q8-file/model-check-q8.bin
$E verify $MQ8 $C/qwen-engine/warm-wiki-300.bin $C/q8-file/model-check-q8.bin --vram-gb 9 --still [--batch 46]
```

| the check | result |
|---|---|
| one expert against the lab's | off by 6.67e-7 of the largest output (the 4-bit file's: 7.85e-7) |
| the GPU's Q8_0 experts against the CPU's (`kernels`) | off by 4.8e-7; ten experts a run in 68 us (the CPU: 654 us; with 8 inputs each, 1,487 us) |
| the lab's pass | one rig job: 48 layers in 41 s, 35.6 GB read; the check file is 90,955,088 bytes |
| 46 tokens against the lab's reference, a token at a time | all 2,208 picks of 10 experts the same; KL 1.0e-9; the same top token at 46 of 46; h′ within 5.8e-6 of its size, h within 8.4e-6 |
| the same as one batch of 46 | the same numbers, to the bit |
| the hash, and the load it holds for | `c275fb8359f772a7`; 1,723 experts in VRAM (`--vram-gb 9` pins 9e9 / 5,222,400 of them), room for 3,820 in RAM |
| `tokcheck`, `servecheck` on this file | 329 of 329 texts, 27 of 27 requests: its tokenizer and chat template are the 4-bit file's |

The 4-bit file's gate is off by up to 2.7e-6 in h′ for this file's 5.8e-6. The reference and
the engine add in different orders, and the larger difference is that order in more bytes of
weights; the picks and the KL are what the gate holds.

### The 4-bit file's gates on the same build

The change leaves the 4-bit file's kernels as they were and chooses its products as before; its
gates give their values of record (one rig job each pair, `results/README.md`'s commands):

| gate | this build |
|---|---|
| `verify $MFLASH ... model-check-qwen.bin --vram-gb 9 --still` | 3,255 experts in VRAM; all 2,208 picks the same, KL 1.3e-9, 46 of 46 top tokens; `f6619eb5c28cdb77` |
| the budget-of-8 file, `--top-k 8 --still` | all 2,352 picks, 49 of 49; `0887f49479e0968f` |
| `back ... --vram-gb 9 --still --batch 4 --tokens 8 --at 40` | the same bits at 9 of 9 rows; `2ccb92608d152a86` |
| `servecheck`, this model and gpt-oss-20b | 27 of 27 requests; 19 of 19 |
| gpt-oss-20b's `verify ... --ram-gb 1` (its MXFP4 experts packed for VRAM by the same code) | all 3,840 picks, KL 2.4e-7; `c1c4771a51453915` |
| `cargo test` | 113 passed |

## A second PC: RX 9070 XT (RDNA4) and Ryzen 9 5900X (no AVX-512)

### The checks run

Driver: the records above were measured on driver 32.0.31044.16. The AMD installer moved this PC to
32.0.32029.2010 on 2026-12-10 (its Vulkan component then had to be installed on its device by hand:
`pnputil /add-driver amdvlk.inf /install`); the checks below are on 32.0.32029.2010, each build of
upstream `7b196ae` and of this change copied into its own worktree and built there.

**The tests.** `cargo build --release --offline` and `cargo test --release --offline --no-fail-fast`
(manifest `engine/Cargo.toml`) on 32.0.32029.2010: upstream 173 passed, 7 failed (the three K-quant
tests whose harness asserts AVX-512, and `top10_is_the_cpus`, `products_give_each_position_the_same`,
`experts_for_a_run_alone_and_by_expert`, `dense_products_of_a_step_and_of_a_batch`: on this driver
`the_kernel_lays_out_what_split_does` passes); this change 180 passed, 3 failed, the three K-quant tests; this change with the host-time pull request merged, the same. No new warning from the build. `node
docs/check-links.mjs`: 0 broken.

**The bits.** The code prompt, 64 tokens, the experts held still (`--vram-gb 9 --still`) and pieces
of 256 (`--batch 256`, so that no piece goes through the scratch, whose sums follow what RAM holds),
with `KEYHOLE_TRACE`, the rest as the command above, KEYHOLE_SPARE_GB=0.6:

| build | trace (md5 of the file, 1,662 lines) | text |
|---|---|---|
| upstream `7b196ae`, twice | `f162ca605e47e12d`, `f162ca605e47e12d` | `9a43fe91f91d` |
| this change (loops written out: the probe found the driver wrong) | `f162ca605e47e12d` | `9a43fe91f91d` |
| this change, `KEYHOLE_UNROLL=0` | `f162ca605e47e12d` | `9a43fe91f91d` |
| this change with the host-time pull request merged | `f162ca605e47e12d` | `9a43fe91f91d` |

(Without `--batch 256`, upstream's own two runs part at the prompt's tenth layer-row: the scratch.)

**`kbench rewrites` on this card** (each part alone, 25 s at most, upstream and this change): attention,
products, select, delta, experts and writes print "the same bits". `picks` prints "THE BITS DIFFER"
for upstream as for this change, with the loops written out or not: kbench's kept PICKs of main
`40c1df9` and `ac13066` against today's, 6 to 15 of 192 to 240 words; the engine's PICK passes
`picks_the_ten_best` and `top10_is_the_cpus`. `routed` and `mixer` hang the card (upstream: no output in
25 s; this change: "the logical device has been lost" after 3 to 9 s), and after several such hangs the
driver lost Vulkan until it was installed again. Not looked into further; `kbench rewrites` with no
part runs all, so do not run it on this card.

**Not checked:** the model gates (their check files were not on this PC; run since on the
reference PC, where the probe finds the driver right: [writing-history.md](writing-history.md#on-the-reference-pc), "On
the reference PC"); Flash-Next on this PC; a served session.

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### The gate

Each line one rig job; every one held.

```
$E check $MQ4 $C4/expert-check.bin
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose.bin --vram-gb 9 --still [--batch N]
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-qa-k8.bin --vram-gb 9 --top-k 8 --still [--batch 49]
$E verify $MQ4 $C4/warm-wiki-300.bin $C4/model-check-prose-written.bin --vram-gb 9 --still [--batch 94]
$E mtp $MQ4 $C4/warm-wiki-300.bin $HEAD4 $C4/mtp-check-prose.bin --vram-gb 9 --ram-gb 10
$E back $MQ4 $C4/warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40 [--head $HEAD4]
```

| check | result | hash |
|---|---|---|
| the expert | 5.1e-7 of the largest output from the lab's | |
| the prose prompt, 46 positions, one at a time and in batches of 2, 3, 4, 5, 6, 7, 8 and 46 | all 1,840 picks of 8 the lab's; the same most likely token at 46 of 46; KL −1.2e-9 on average; the experts' input within 1.6e-6 of its size; VRAM, RAM and the drive 65, 24 to 31 and 4 to 11% of the picks | `c01cb1a95f03ab1d` at every batch size |
| the same without `--still` (experts move between VRAM and RAM as they run) | the same picks, tokens and KL | `29eeef05169b0f04` |
| the same, `--batch 46 --trades 0` | the same | `15ee193a62a6592b` |
| the indexer at a budget of 8, 49 positions, step and `--batch 49` | all 1,960 picks; 49 of 49; KL −2.7e-9; within 3.0e-6 | `ab9d8fa397960c8b` both |
| the prose prompt and the engine's exact reply, 94 positions, step and `--batch 94` | all 3,760 picks; 94 of 94; KL −7.2e-10; within 4.5e-6. The 48 tokens the engine wrote are the lab's most likely at each of the 48 positions (the first leads the second by 1.02 nats at least) | `46df262d3e0cafc5` both, and with `--ram-gb 4` (7% of the picks from the drive) |
| the same at `--vram-gb 4 --ram-gb 4 --batch 94` (26% of the picks from the drive) | the same | `0de40592d5e2ce7e` |
| the head on its check file, 94 rows of 3 steps | every draft, every list of ten in order and every set of experts the lab's at every step; log-probabilities within 5.2e-5; the GPU's ten best the CPU's at 282 of 282 steps; its cache the same bits filled by the chains and in runs of 8 | cache `eed15236e4922751` |
| going back to position 40 of the code prompt, without and with the head | the same picks and the same bits of the reply's logits as from zero | `ef9e70d34fde17a3` both |

A wrong engine looks different: the indexer's file read without `--top-k 8` (a budget of 2,048,
so every position is read where the lab's pass read 8) gives 1,172 of 1,960 picks other than the lab's,
the first at token 11, layer 4, and KL 0.14.

**Flash-Next's gates** print the hashes `CONTRIBUTING.md` lists, on the same commit (that section's
commands): the loader's changes do not reach its files (its main file has no
`nextn_predict_layers`, its n-gram table is Q4_0 in the embedding's file, its head Q4_0, its template
Flash-Next's).

## The GPU reset on Linux when the card fills during a pass (an RX 9070 XT, 2026-12-17 and 18)

### The gates (2026-12-18, this branch against upstream main `2af207d`, the same PC)

The lab's reference was run on this PC for UD-IQ4_XS and Flash-Next's IQ4_NL file (`lab/qwen4.py run` then
`model-check` and `expert-check`; CPU torch 2.16). The model checks' warm-up was the tracked
`engine/fixtures/qwen4-35b-warm-wiki-1200.bin`, because `$C4/warm-wiki-300.bin` is not on this PC. So the hashes are
this PC's. The table compares the two builds, not this PC with the reference PC.

| gate | main `2af207d` | this branch |
|---|---|---|
| `cargo test --release --offline` | 295 + 6 passed | 295 + 6 passed |
| tokenizer, chat format | 329 of 329, 27 of 27 | the same |
| UD-IQ4_XS, `verify --vram-gb 9 --still` | 1,840 of 1,840 picks, KL 1.7e-9, `94a5d340750dce26` | the same |
| the same, `--batch 46` | `234309564319701c` | the same |
| the same, without `--still` | `12f558311eb81af6` | the same |
| UD-IQ4_XS, `back ... --vram-gb 9 --still --batch 4 --tokens 8 --at 40` | 9 of 9 rows the same bits, `39ab1607268315a7` | the same |
| the same at `--vram-gb 5`, without and with `--head` | `4f9ba687c01bdbcd` both | the same |
| UD-IQ4_XS, one expert at layers 5, 20, 35 | 6.31e-7, 6.84e-7, 7.88e-7 | the same |
| Flash-Next, one expert | 8.07e-7 | the same |
| Flash-Next, `verify --vram-gb 9 --still` | 2,208 of 2,208 picks, KL 1.5e-9, `363cb9133126888f` | the same |
| the same, `--batch 46`; without `--still`; `--batch 46 --trades 0` | `2eb3233a9c05aacb`, `e0a67ce555979198`, `310c617ffd7ecc89` | the same |
| Flash-Next, `back` at `--vram-gb 9`; at 5, without and with `--head` | `7113a56b2559c6e7`; `f61a625c397bff85` both | the same |
| the code reply, 600 tokens, the app's flags | `6c27cc72e1f3` (twice) | the same (twice) |
| `node app/tests/claude-tools.mjs` | | `ok` |

Not run: the sparse-attention gate (its `QA-TOKENS.json` is not tracked), `kbench rewrites` (kbench is Windows only),
and the hashes against the reference PC's table (another warm-up and another driver).

## The CPU's kernels with AVX2: the same bits, 3 to 5% slower on the reference PC

### The checks

- `cargo test --release --offline --manifest-path engine/Cargo.toml`: 153 passed, 0 failed. Its
  `avx2_kernels_give_the_avx512_bits` runs on any processor with AVX2, whatever `KEYHOLE_SIMD` says:
  `sum16` against `_mm512_reduce_add_ps` on 10,000 random vectors of 16 lanes whose magnitudes run
  from 2^-20 to 2^19, the same bits every time; and each AVX2 kernel on 1 to 8 vectors at once, on
  random rows of 2,560 and 640 columns in both packings (fp16 scales of the files' range, every 16th
  block's a subnormal and every 64th zero), within 1e-5 of the largest output of the scalar
  reference and to the bit the AVX-512 kernel's.
- `KEYHOLE_SIMD=avx2 kbench kernel`: "every variant gives mxfp4.rs's bits on 64 rows of gate and 256
  of down", the variants being the AVX-512 kernels kbench keeps.
- The gates, each command run without the switch and then with `KEYHOLE_SIMD=avx2`, back to back in
  one rig job:

| Gate | Command | AVX-512 | AVX2 |
|---|---|---|---|
| Qwen4-35B-A3B, experts in 4 bits | `$E verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9 --still` (5,086 experts in VRAM) | all 1,840 picks the same, the same top token at 46 of 46, KL 1.3e-9, `7b1ae35bde8da98a` | the same, `7b1ae35bde8da98a`; with `--batch 46` too |
| Flash-Next, 46 tokens | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still` (3,255 experts in VRAM) | all 2,208 picks, KL 1.3e-9, `f6619eb5c28cdb77` | the same, `f6619eb5c28cdb77` |
| Flash-Next, a budget of 8 positions | `$E verify $MFLASH $F/qwen-warm-wiki-300.bin $C/qwen-engine/model-check-qa-k8.bin --vram-gb 9 --top-k 8 --still` | all 2,352 picks, 49 of 49 top tokens, `0887f49479e0968f` | the same, `0887f49479e0968f` |
| Going back to a checkpoint, with the head | `$E back $MFLASH $F/qwen-warm-wiki-300.bin $F/qwen-ref-code-tokens.bin --vram-gb 5 --still --batch 4 --tokens 8 --at 40 --head $HEAD` (1,808 experts in VRAM) | the same bits at 9 of 9 rows, `44fb1d4e934ae8fc` | the same, `44fb1d4e934ae8fc` |

The speed runs below wrote the same tokens both ways: Qwen4-35B-A3B's 600 in all four runs, and
Flash-Next's 250 never waiting, so the never-waiting mode's output does not move either.

## Tune for this card: `keyhole-engine tune` on the reference PC

### The gates

The shapes became a value of the loaded model, and every job is now made through builders that can hold a second
set: each gate of [CONTRIBUTING.md](../../CONTRIBUTING.md#the-gates) that the change touches printed what it prints. UD-IQ4_XS
`ccedd55e2892fec9` a step at a time and with `--batch 46` (and `--batch 4`); the 8-bit file `e93550f604997915` both ways;
UD-Q4_K_M `60a33d67c58763ac` (and `--batch 4`); UD-Q5_K_M `bca5f6ec7b18dfa3` a step at a time and with `--batch 46`;
Flash-Next `16771c64595339a2` a step at a time and with `--batch 46`; each again with this verdict's build, and with a new
tune's first run at the load (above); UD-IQ4_XS and the 8-bit file again both ways with the verdict by cycles and the
first run as it is. `cargo test --release --offline --manifest-path engine/Cargo.toml`: 302 passed, 0 failed, 1 ignored,
and 12 of the engine's commands passed. With the placed kernels' and the experts by expert's parts (2026-12-19), at each
of their three steps: UD-IQ4_XS `ccedd55e2892fec9` a step at a time and with `--batch 46`, and `f33cd26bc28fb37a` with
`KEYHOLE_MMA_FROM=9 --batch 46` (every product of 9 positions or more on the placed kernels); UD-Q4_K_M
`60a33d67c58763ac` and UD-Q5_K_M `bca5f6ec7b18dfa3` with `--batch 46`, UD-Q5_K_M `d3cd0fcc3e56e0e7` with
`KEYHOLE_MMA_FROM=9 --batch 46`; `cargo test` 307, 308 and 310 passed, 0 failed, 1 ignored, and 13 of the commands. `kbench rewrites` ends "THE BITS DIFFER" at "VRAM experts at
2048x512, IQ4_NL, the levels by poly" (and at 2560x640), a trial form of the levels the engine does not take; the build
before this change printed the same lines.

## Kernels for Q4_K and Q6_K

### The engine's gates, run once on this work

Nothing of the engine's existing kernels, packings or paths changed (two new modules, kbench, the
lab). The gates as `results/README.md` gives them, one rig job each:

| gate | measured |
|---|---|
| `cargo test` | 137 passed (126 before, 11 new) |
| `verify $MFLASH ... model-check-qwen.bin --vram-gb 9 --still` | 3,255 experts in VRAM; all 2,208 picks the same; KL 1.3e-9; `f6619eb5c28cdb77` |
| the budget-of-8 file, `--top-k 8 --still` | all 2,352 picks the same; KL -4.3e-9; `0887f49479e0968f` |
| `back ... --at 40` | the same bits at 9 of 9 rows; `2ccb92608d152a86` |
| gpt-oss-20b, all experts in VRAM, and on the CPU | all 3,840 picks the same, KL 2.4e-7; `c1c4771a51453915`, `d8bafb6830d244c0` |
| gpt-oss-120b, `--still` | all 864 picks the same, KL 3.2e-7; `9a9fa6ab5cf22dd9` |
