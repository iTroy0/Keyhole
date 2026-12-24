# A task yardstick: is the big model better than the small one?

Status: the engine no longer runs gpt-oss (gpt-oss-20b, gpt-oss-120b) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone.

**Status:** the task yardstick built on 2026-11-24 to tell whether gpt-oss-120b answers better than gpt-oss-20b, including never waiting for the SSD as a variant, and a second yardstick for coding agents added on 2026-11-25. It is the gpt-oss version; the same yardstick for Qwen3.8-Flash-Next against Qwen3.8-27B is in [quality-history.md](quality-history.md#the-yardstick-for-qwen38-flash-next-against-qwen38-27b). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Main sections: [What it is](#what-it-is) · [Result](#result-exact-gpt-oss-120b-is-clearly-better-than-exact-gpt-oss-20b) · [The larger set](#the-larger-set-the-gap-is-half-as-wide) · [What it can and cannot show](#what-it-can-and-cannot-show) · [A second yardstick](#a-second-yardstick-what-a-coding-agent-needs)

Rule 2 says a trick only counts if gpt-oss-120b using it beats gpt-oss-20b, the model that
simply fits in VRAM. Until now we had only distances from exact gpt-oss-120b (KL, the
share of positions with the same top token), which say how much a trick changes the
output and nothing about whether the answers are still right. This is the yardstick, and
its calibration on the two exact models. Built on 2026-11-24. The
scoring was repeated from the saved answers, recomputed what the yardstick can show,
answered gpt-oss-20b's prompts again on the final code, and checked three verdicts by hand.

`C` below is `results/cache`. Give its paths to Python as `C:/...`, not as `/c/...`.

## What it is

- `lab/tasks.py` makes questions whose answers are known by construction, from a seed:
  multiplication, addition of long numbers, word problems, sorting, counting, dates,
  reversing strings. Each asks for a last line of the form `Answer: ...`.
- `lab/answer.sh` runs `engine answer` over the prompts as rig jobs. A job stops by
  itself within 170 seconds, before a prompt it might not finish, and the next one goes
  on from there. The engine always takes the most likely token, so a run repeats exactly.
- The scorer reads the final message, and counts a reply that hit the token limit
  ("cut off") or has no answer of the asked form ("malformed") separately from a wrong one.
- `lab/judge.sh OUT` scores a variant's answers against both exact models in one command.
- Families and difficulty were fixed on a development set answered by gpt-oss-20b alone.
- Two test sets, with no question in common:

| | Made by | Tasks | State |
|---|---|---|---|
| `test1` | `python lab/tasks.py make test 10 C/tasks/test1.json` | 70 | answered by both exact models, 500 tokens per reply |
| `test2` | `python lab/tasks.py make test2 25 C/tasks/test2.json` | 175 | answered by both exact models, 500 tokens per reply (below: the gap there is half as wide) |

```
python lab/tasks.py tokenize LLAMA/llama-server.exe M20 C/tasks/test1.json 2026-11-24 C/tasks/test1-a.bin
PY=python WHO=name bash lab/answer.sh M20 C/wiki-20b.bin C/tasks/test1-a.bin C/tasks/test1-20b 500 --ram-gb 1
PY=python WHO=name bash lab/answer.sh M120 C/wiki-120b.bin C/tasks/test1-a.bin C/tasks/test1-120b 500
```

## Result: exact gpt-oss-120b is clearly better than exact gpt-oss-20b

```
python lab/tasks.py score C/tasks/test1.json C/tasks/vocab.json 500 20b=C/tasks/test1-20b-0.bin,C/tasks/test1-20b-1.bin 120b=C/tasks/test1-120b-0.bin,...,C/tasks/test1-120b-9.bin
```

| All 70 tasks of `test1` | Solved | 95% interval | Wrong | Cut off | Mean reply |
|---|---|---|---|---|---|
| gpt-oss-20b | 51, 73% | 61% to 82% | 14 | 5 | 195 tokens |
| gpt-oss-120b | 65, 93% | 84% to 97% | 1 | 4 | 243 tokens |

- Both solve 48, only gpt-oss-120b 17, only gpt-oss-20b 3, neither 2.
- **Difference +20.0 points** (95% interval +8.4 to +31.6), exact McNemar p = 0.0026.
- gpt-oss-120b gave one wrong answer in 70; its other four failures ran out of tokens.
  The three tasks only gpt-oss-20b solves are ones where gpt-oss-120b ran out of tokens.
- By hand: gpt-oss-20b gets a sum of three 13-digit numbers wrong by one digit, drops a
  number while sorting 25, and swaps two letters reversing a 9-letter string;
  gpt-oss-120b gets all three right.

| Family | Tasks | 20b | 120b |
|---|---|---|---|
| multiplication | 10 | 80% | 100% |
| addition | 10 | 80% | 100% |
| word problems | 10 | 100% | 100% |
| sorting | 10 | 60% | 90% |
| counting | 10 | 40% | 80% |
| dates | 10 | 80% | 90% |
| reversing | 10 | 70% | 90% |

**The data was looked at four times**, after 26, 32, 38 and 70 tasks. At 38 the gap was
+26.3 points (p = 0.0063), and the run was paused there, to give
the rig back; it was finished the same evening, on a faster engine. Corrected for four
looks the threshold is 0.0125, and 0.0026 passes it. The gap at 38 was the larger one:
the last 32 tasks went 29 to 25.

**A run with no real change shows no difference.** gpt-oss-20b answered the same 70 tasks
with the date in the system prompt one day later: +1.4 points (-4.8 to +7.7), p = 1,
although 24 of 70 replies differ in some token.

## The larger set: the gap is half as wide

`test2`, 175 tasks that share none with `test1`, answered by both exact models on
2026-11-25 (gpt-oss-120b with `--still`, 20 rig jobs in the rig's idle time; scored
twice):

```
python lab/tasks.py score C/tasks/test2.json C/tasks/vocab.json 500 20b=C/tasks/test2-20b-0.bin,C/tasks/test2-20b-1.bin 120b=C/tasks/test2-120b-0.bin,...,C/tasks/test2-120b-19.bin
```

| All 175 tasks of `test2` | Solved | 95% interval | Wrong | Cut off | Mean reply |
|---|---|---|---|---|---|
| gpt-oss-20b | 141, 81% | 74% to 86% | 31 | 3 | 181 tokens |
| gpt-oss-120b | 159, 91% | 86% to 94% | 9 | 7 | 224 tokens |

- Both solve 129, only gpt-oss-120b 30, only gpt-oss-20b 12, neither 4.
- **Difference +10.3 points** (95% interval +3.2 to +17.4), exact McNemar p = 0.0079.
- By family, gpt-oss-20b and gpt-oss-120b: multiplication 80% and 96%, addition 96% and
  100%, word problems 100% and 100%, sorting 84% and 96%, counting 72% and 84%, dates 80%
  and 84%, reversing 52% and 76%. No family alone is significant (25 tasks each).

**This contradicts what this file said before.** On `test1` the gap was 20 points, and
the table of what the sets can show (below) was built on that. On two and a half times
as many tasks it is 10. The two intervals overlap (+8.4 to +31.6 and +3.2 to +17.4), so
both are the same gap seen twice, and `test1` drew the high end: gpt-oss-20b solved 73%
there and 81% here, gpt-oss-120b 93% and 91%. Over all 245 tasks the gap is 13 points.

What follows for Rule 2:
- gpt-oss-120b is better than gpt-oss-20b on this yardstick; that stands on both sets.
- The room a trick has is about 10 points, not 20. A variant that loses 5 points against
  exact gpt-oss-120b is left 5 ahead of gpt-oss-20b, and 175 tasks cannot show that
  (752 would be needed for a difference of 5 points, 186 for one of 10, by the score's
  own table, with a quarter of the tasks solved by one model only).
- So on `test2` a variant passes Rule 2 only if it loses almost nothing, and even a
  variant that loses nothing is found ahead only four times in five.
- The never-wait verdict on `test1` (next section) stood on the wide gap. It has to be
  made again on the mode as it now is, and on `test2`, where it is harder to pass.

## Never waiting as it now is: 71 tasks of the larger set, then stopped

The verdict was to be made again on the mode as it is after experts began to move, prompts
went in batches and a batch began to move experts (commit `9ce7a1d`, `--no-wait 0`). The
run on `test2` was stopped after 71 of its 175 tasks on 2026-11-25, when another
model was chosen to run (`results/drafting.md`). It
was stopped before it was scored; the answers are kept (`C/tasks/test2-nowait-9ce7a1d-*.bin`)
and the run can go on from there.

```
KEYHOLE_EXE=<the engine of 9ce7a1d> polite.sh verdict M120 C/wiki-120b.bin C/tasks/test2.bin C/tasks/test2-nowait-9ce7a1d 500 --no-wait 0
python lab/tasks.py score C/tasks/test2.json C/tasks/vocab.json 500 20b=... 120b=... variant=C/tasks/test2-nowait-9ce7a1d-0.bin,...,-9.bin
```

| The first 71 tasks of `test2` | Solved | 95% interval |
|---|---|---|
| gpt-oss-20b, exact | 79% | 68% to 87% |
| gpt-oss-120b, exact | 90% | 81% to 95% |
| gpt-oss-120b, never waiting | 96% | 88% to 99% |

- **Rule 2: against gpt-oss-20b, +16.9 points** (95% interval +6.6 to +27.2), exact
  McNemar p = 0.0042. Both solve 54, only the mode 14, only gpt-oss-20b 2.
- **Against exact gpt-oss-120b, +5.6 points** (-3.0 to +14.3), p = 0.34: no loss is
  visible, and the mode is not shown to be better either. Both solve 61, only exact 3,
  only the mode 7. 65 of the 71 replies differ in some token.
- One look at the data, at the stop. It is 71 tasks, not the 175 the set was made for:
  the interval still allows a loss of 3 points.
- So the mode that the chat and Claude Code use by default passes Rule 2 on gpt-oss-120b
  as far as it was run, on the mode as it now is. The claim was open since the larger set
  halved the gap; this closes it for 71 tasks.

## The first variant judged: never waiting for the SSD

(These answers were made on 2026-11-25 before experts began to move into VRAM by use,
`results/archive/engine.md` section 9. That changes which experts the mode holds, so the verdict
below is on the mode as it was; it is to be made again on the mode as it is.)

The engine's never-wait mode (`results/archive/engine.md` section 6) lets the router pick only
among experts already in memory. It runs gpt-oss-120b at 26 tok/s instead of 16.5, and
its output differs from the exact model's in 68 of 70 replies. Are the answers worse?

```
PY=python WHO=name bash lab/answer.sh M120 C/wiki-120b.bin C/tasks/test1-a.bin C:/.../C/tasks/test1-nowait-k0 500 --no-wait 0
PY=python bash lab/judge.sh C:/.../C/tasks/test1-nowait-k0
```

| All 70 tasks of `test1` | Solved | 95% interval | Wrong | Cut off |
|---|---|---|---|---|
| gpt-oss-20b, exact | 51, 73% | 61% to 82% | 14 | 5 |
| gpt-oss-120b, exact | 65, 93% | 84% to 97% | 1 | 4 |
| gpt-oss-120b, never waiting (`--no-wait 0`) | 64, 91% | 83% to 96% | 3 | 3 |

- **Rule 2: against gpt-oss-20b, +18.6 points** (95% interval +5.3 to +31.9), exact
  McNemar p = 0.015. Both solve 45, only the mode 19, only gpt-oss-20b 6.
- **Against exact gpt-oss-120b, -1.4 points** (-8.8 to +6.0), p = 1. Both solve 61, only
  exact 4, only the mode 3, neither 2.
- So the mode passes Rule 2 on the quick look, and no loss against the exact model is
  visible. What this cannot show: a loss of a few points. The interval allows up to 9.
- Its three wrong answers are two dates and one addition; by family it is below exact
  on dates (60% against 90%) and above it on counting (100% against 80%). Ten tasks per
  family say little.
- The answers were made by the runs (nine rig jobs) and scored apart. The
  first five prompts were answered again, in another process and on another build:
  the same tokens. The mode is deterministic, so the run can be repeated.
- One look at the data before the end: the first 35 tasks were scored once while
  the jobs ran (+25.7 points over gpt-oss-20b, p = 0.022) and changed nothing.

**The faster setting does not pass as cleanly.** `--no-wait 0 --wanted 2` admits a wanted
expert at its second miss and runs at 31.5 tok/s. Two variants on one test set make two
comparisons, so the threshold for each is 0.025:

| All 70 tasks of `test1` | Solved | Against gpt-oss-20b | Against exact gpt-oss-120b |
|---|---|---|---|
| `--no-wait 0` (26.1 tok/s) | 64, 91% | +18.6 points, **p = 0.015** | -1.4 (-8.8 to +6.0) |
| `--no-wait 0 --wanted 2` (31.5 tok/s) | 62, 89% | +15.7 points (+2.2 to +29.2), p = 0.043 | -4.3 (-13.5 to +4.9) |

- The first setting passes Rule 2 at 0.025. The second does not: 0.043 would pass alone,
  not as one of two. As said above, a fail on 70 tasks means little; it is not shown to
  be worse either (against the first setting: -2.9 points, -11.7 to +6.0, p = 0.75).
- So `--no-wait 0` is the proven setting and stays the default. Whether the faster one
  costs answers can only be settled on `test2`.
- The second setting, run and scored again (seven rig jobs, 26.6 to 28.1 tok/s with
  RAM put back before every prompt).

## What it can and cannot show

```
python lab/tasks.py power
```

The chance that the exact test finds a real difference at p < 0.05:

| | 70 tasks (`test1`) | 175 tasks (`test2`) |
|---|---|---|
| Rule 2: a variant that lost nothing, 20 points ahead of gpt-oss-20b | 88% | 100% |
| Rule 2: a variant that lost 5 points, 15 ahead | 59% | 96% |
| Rule 2: a variant that lost 10 points, 10 ahead | 27% | 66% |
| A loss of 10 points against exact gpt-oss-120b (share 0.10 / 0.15 / 0.20) | 71% / 49% / 37% | 100% / 93% / 82% |
| A loss of 5 points against exact gpt-oss-120b (share 0.05 / 0.10 / 0.20) | 14% / 14% / 10% | 87% / 48% / 26% |

("Share" is the share of tasks that only one of the two compared runs solves. Between
the two exact models it is 0.29. For a variant against exact gpt-oss-120b it has not
been measured.)

- On `test1` a pass of Rule 2 means something. A fail means little, unless the variant
  is nearly as good as exact.
- "No significant loss" on `test1` only rules out losses beyond about 10 points.
- `test2` is the set for a verdict: it sees a 10-point loss against exact gpt-oss-120b.
  No affordable set sees a 5-point loss directly.
- **The Rule 2 rows of the table assume the 20-point gap of `test1`. On `test2` the gap
  between the exact models turned out to be 10 points** (above), so its column is too
  hopeful: there, a variant that lost nothing is 10 ahead (found 80% of the time), and one
  that lost 5 points is 5 ahead, which 175 tasks cannot show.
- An earlier version of this file said that a 5-point loss leaves a gap which 70 tasks
  find about 80% of the time. That used the 26-point gap seen at 38 tasks; with the
  20-point gap over all 70 it is 59%.

## What it costs

`engine answer` keeps the tokens a prompt shares at its start with the prompt before it
(the system preamble, 64 of about 125 tokens) instead of running them again: 17% less
work on gpt-oss-120b, 20% on gpt-oss-20b. The replies are the same token for token:
gpt-oss-20b's prompts answered again on the final code, 53 of them in one job, and
none differs from the answers made before (earlier: 70 of 70 on gpt-oss-20b, 7 of 7 on
gpt-oss-120b).

```
engine answer M20 C/wiki-20b.bin C/tasks/test1-a.bin OUT.bin --tokens 500 --ram-gb 1 --seconds 160
stopped before prompt 53 of 70: it might take 6 s, which would end past 160 s
prompts and answers: 13110 tokens in 145.8 s = 89.91 tok/s
  53 of 70 prompts answered, 4 replies stopped by the limit; 3352 prompt tokens kept instead of run again
python lab/tasks.py score C/tasks/test1.json C/tasks/vocab.json 500 old=C/tasks/test1-20b-0.bin,C/tasks/test1-20b-1.bin new=OUT.bin
replies that differ in any token: 0 of 53
```

| Model | While answering | `test1`, 70 tasks | `test2`, 175 tasks (estimate) |
|---|---|---|---|
| gpt-oss-120b | 18 to 19 tok/s, 18 s to load, 7 to 9 tasks per job | about 25 minutes of rig, 9 jobs | about 55 minutes, 22 jobs |
| gpt-oss-20b | 90 tok/s, 8 s to load, about 55 tasks per job | 2 jobs, 5 minutes | 4 jobs, 9 minutes |

- The speeds for gpt-oss-120b and the estimates are of one run; waiting in the queue
  comes on top. The last 32 tasks of `test1` took 5 jobs and 10.5 minutes.
- A job gives up about 20 seconds early: it does not start a prompt whose longest
  possible reply might not fit.
- A lower token limit does not make it cheaper: gpt-oss-120b writes longer replies and
  loses most (seen at 38 tasks: p = 0.006 at 500 tokens, 0.057 at 400, 0.27 at 300).

## Weaknesses

- It measures arithmetic and string handling, not reasoning: the families that needed
  longer replies (logic puzzles, program output) were left out to keep replies short.
- One scoring rule was added after test replies had been read: a reversed string written
  with spaces between letters is accepted. Over 70 tasks it helps both models; scored
  the strict way the result is +21.4 points, p = 0.0026 (not repeated).
- Difficulty levels rest on 4 development tasks per family.
- A reply that ends by itself at exactly the token limit is scored as cut off.
- The prompts were cut into tokens by llama.cpp's server. The engine's own tokenizer
  gives the same tokens for all of them (`engine tokcheck`, `results/archive/engine.md`).
- The scoring, the table of what it can show and one answering run were repeated,
  not the model runs behind the 70 answers. Exact answers repeat: every re-answered
  prompt so far came out the same.

## A second yardstick: what a coding agent needs

Merged on 2026-11-25 (`lab/agent.py` and `lab/agent.sh`; the self-check and ten tasks
repeated). `lab/tasks.py` asks one question and
reads one reply. A coding agent needs calls to tools that are well formed and right, the
right tool among several, several steps in order, code read correctly, and exact edits.

- A seeded program makes each task: a small project held in memory, a request, and what
  a right outcome is. The driver starts `engine serve` inside a rig job, sends the
  request as an OpenAI chat-completions request with five tools declared (`list_files`,
  `read_file`, `search`, `edit_file`, `create_issue`), runs the model's calls on the
  files in memory, sends the results back and judges the end.
- **Nothing the model writes is executed.** The five tools read and change a dictionary
  of texts; no real file is touched and no network is used but 127.0.0.1.
- Five families at levels fixed on gpt-oss-20b with development seeds, before the test
  set was made: adding up a parameter's defaults over a module (`read`), what a program
  prints (`output`), a one-line fix where the same line occurs twice (`fix`), changing a
  constant among look-alikes in eight files (`locate`), following imports through four
  modules (`chain`). A sixth, filing issues from prose, was left out because gpt-oss-20b
  got all 28 right.
- The server got two request fields for it: `keyhole_date` (the date in the system
  message, otherwise today's) and `keyhole_restart` (never waiting, put RAM and VRAM back
  before the request, so that a task does not depend on the tasks before it).

```
python lab/agent.py check                         # self-check passed
python lab/agent.py make test 12 C/agent/test.json
PY=python WHO=name bash lab/agent.sh M20 C/wiki-20b.bin C/agent/test.json C/agent/test-20b.jsonl --ram-gb 1
python lab/agent.py score C/agent/test.json 20b=C/agent/test-20b.jsonl
```

Exact gpt-oss-20b on the 60 test tasks (not repeated):

| Family | Solved | 95% interval | Other verdicts |
|---|---|---|---|
| chain | 92% | 65% to 99% | wrong 1 |
| fix | 75% | 47% to 91% | too many steps 3 |
| locate | 25% | 9% to 53% | wrong 1, too many steps 8 |
| output | 75% | 47% to 91% | wrong 2, cut off 1 |
| read | 100% | 76% to 100% | |
| all | 73% | 61% to 83% | wrong 4, cut off 1, too many steps 11 |

- **It repeats.** The first ten tasks, run again on the merged engine (prompts in
  batches, the new read line): the same verdicts and, call ids aside, the same
  conversations as the run, at 10 of 10. Ten tasks took 56 seconds with the load.
- No call with broken JSON and no call to an undeclared tool in 958 calls (one
  count). gpt-oss-20b's failures are edits whose `old` text occurs twice, sent again
  unchanged after the tool said so.
- **What 60 tasks can show** (`python lab/agent.py power 60`): a difference
  of 20 points is found 63% to 80% of the time, one of 10 points 17% to 56%. Enough for
  Rule 2 if the gap is large, not for a loss of 10 points.
- **gpt-oss-120b is not run yet.** A pilot of two tasks per mode (not repeated) solved all
  four. The whole set is about an hour of rig per mode, in jobs that fit two tasks each:
  with the reply after a prompt as slow as it is now (`results/archive/engine.md` section 11),
  that is not time well spent until that is fixed. Commands:

  ```
  PY=python WHO=name bash lab/agent.sh M120 C/wiki-120b.bin C/agent/test.json C/agent/test-120b.jsonl --still
  PY=python WHO=name bash lab/agent.sh M120 C/wiki-120b.bin C/agent/test.json C/agent/test-120b-nowait.jsonl --no-wait 0
  python lab/agent.py score C/agent/test.json 20b=C/agent/test-20b.jsonl 120b=C/agent/test-120b.jsonl nowait=C/agent/test-120b-nowait.jsonl
  ```
- Weaknesses: the levels rest on four development tasks per family and level (`read`
  came out at 50% there and 100% on the test set); two rules were changed during
  development, none after; only the first call of a reply is used.
