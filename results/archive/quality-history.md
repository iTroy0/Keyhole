# How far from exact, and quality: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [quality.md](../quality.md).

## The yardstick for Qwen3.8-Flash-Next against Qwen3.8-27B

**Status:** The yardstick for the big model against its dense sibling (2026-11-25): how a task is put to them, 44 development tasks answered by the sibling, and the big model's first answers through `engine serve`. No test set was answered, and nothing was repeated. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Rule 2's pair is now Qwen3.8-Flash-Next (the big model) and its dense sibling Qwen3.8-27B
(the control, all in VRAM on llama.cpp, 31.8 tok/s: `results/drafting.md`). This is the
yardstick's port: how a task is put to these models, settled on development tasks with the
control alone, what the control scores, and the big model's first answers through `engine
serve` (last section but two). No test set has been answered. Work of
2026-11-25; not repeated. Testing on llama.cpp stopped there, the control having been
tested enough, after two development rounds, 44
tasks, about 25 minutes of rig.

**In one line: in 44 development tasks the 27B gave not one wrong answer.** Every failure
was a reply still checking itself at the limit, and in all but one of those the right
answer already stood in the reply. No level tried showed real mistakes. The big model,
on five of those tasks at three efforts, solved all fifteen too, in about twice the
control's wait exact (34 to 41 s a task against 19.5) and 25 to 31 s never waiting for
the SSD, with the same answers.

`C` below is `results/cache/tasks/qwen`, `W` the repository; give paths to Python as `C:/...`.

```
M27=W/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q3_K_XL.gguf
MF=W/models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf    # its template, its vocabulary (MFLASH in results/README.md)
S=W/tools/llama.cpp/b12675-vulkan/llama-server.exe
MFLASH=$MF; WARMQ=W/results/cache/qwen-engine/warm-wiki-1200.bin                       # the big model on our engine
```

### How a task is put to them

| | Choice | Why |
|---|---|---|
| chat format | Flash-Next's own template for both: llama-server gets it with `--jinja --chat-template-file` (taken from `MF`'s metadata), the 27B serves as tokenizer | the 27B's file carries another template; the two files have the same tokens, merges, pre-tokenizer and end token (248046 `<\|im_end\|>`) (`tasks.py vocab`), and the engine renders this template token for token as llama.cpp does (`results/drafting.md`) |
| message | the task's question as the user's only message, the same words as for gpt-oss; no system message of ours | both models asked in the same words |
| thinking | on | off does not shorten the reply: the 27B writes the same column-by-column work into its answer instead (4 of the first 5 development tasks cut at 500 tokens, `dev-q27b-flashtmpl-none-500-0.bin`) |
| effort | low: the template adds "Reasoning effort is set to low. Keep your thinking brief ..." to the system message | the shortest the template offers; medium (no line) was no shorter on the three tasks tried: 348, 421 and 967 tokens against 343, 431 and 639 at low (all solved) |
| sampling | the most likely token (temperature 0), each prompt from an empty cache (`cache_prompt` off) | as the engine's `answer` does; a run repeats |
| reply limit | 1500 tokens | 500 cuts most replies (below); prompts are 63 to 235 tokens, so a prompt and its reply stay under 2,050 positions, past which the engine does not yet attend as the model does (`results/drafting.md`) |
| judging | `lab/tasks.py`'s, on what follows the last `</think>` (the prompt ends with `<think>`); no `</think>` is "malformed", the limit reached is "cut off" | as for gpt-oss, whose answer follows its final channel |

A greedy reply under the limit is the same at any higher limit, so one run at 1500 scores
at every limit below it.

### The development set: never wrong, only too long

The seven families at `test1`'s levels, from the yardstick's development seed (the same 28
questions as in the old `dev.json`; none in `test1` or `test2`):

```
python lab/tasks.py make dev 4 C/dev.json mul:9 add:5 word:9 sort:9 count:9 dates:3 reverse:3
python -I lab/tasks.py vocab M27 MF C/vocab.json                                    (rig job)
python -I lab/tasks.py tokenize-qwen S M27 MF C/dev.json low C/dev-low.bin          (rig job, 10 s)
SECS=120 WHO=qwen-quality ANSWER="python -I lab/tasks.py llama" bash lab/answer.sh M27 S C/dev-low.bin C/dev-... 1500
python -I lab/tasks.py score C/dev.json C/vocab.json 1500 27b=FILES
```

FILES: the answers came in three runs, in task order: `pilot-q27b-flashtmpl-low-1500.bin`
(tasks 0 and 1), `pilot2-q27b-flashtmpl-low-2000-0.bin,-1.bin` (2 to 6, all under 1500
tokens), `dev7on-q27b-flashtmpl-low-1500-0.bin` to `-6.bin` (7 to 27). 31.0 tok/s
written, the server up in 5 s, 10 jobs of 120 s.

| 28 tasks, effort low | Solved | Wrong | Cut off |
|---|---|---|---|
| limit 500 | 10 | 0 | 18 |
| limit 1000 | 20 | 0 | 8 |
| limit 1500 | **24, 86%** (69% to 94%) | **0** | 4 |

| Family (4 tasks each) | Reply tokens | Solved at 500 / 1000 / 1500 |
|---|---|---|
| mul:9 (6 by 6 digits) | 834, 868, 1093, 1500+ | 0 / 2 / 3 |
| add:5 (three of 13 digits) | 1019, 1500+, 1500+, 1500+ | 0 / 0 / 1 |
| word:9 | 276, 327, 343, 398 | 4 / 4 / 4 |
| sort:9 (25 numbers) | 685, 703, 708, 710 | 0 / 4 / 4 |
| count:9 (80 letters) | 431, 460, 470, 1490 | 3 / 3 / 4 |
| dates:3 | 501, 600, 639, 1088 | 0 / 3 / 4 |
| reverse:3 (9 letters) | 69, 82, 135, 568 | 3 / 4 / 4 |
| all | mean 732, median 685 | 10 / 20 / 24 |

- **Not one wrong answer in 28.** Every failure is a reply still reasoning at the limit.
  The 27B checks its work two or three times even at effort low: the cut multiplication
  had the right product, 309,805,872,180, at about token 1,100 and was cut in a third
  check; the additions re-add column by column and find their own slips.
- So on these levels the yardstick measures how soon a model reaches an answer, not
  whether it is right, and cannot show the big model's answers to be better. The levels
  had to rise until the control makes real mistakes: the second round.

Where the right answer first stands in each reply (`tasks.py table`, "right_at"), against
the reply's length: about half way, the rest is checking.

| Family | Right answer stands after (tokens) | Reply (tokens) |
|---|---|---|
| mul:9 | 411, 463, 541, 763 | 834, 868, 1093, 1500+ |
| add:5 | 112, 974, 1341, never | 1019, 1500+, 1500+, 1500+ |
| word:9 | 258, 306, 324, 377 | 276, 327, 343, 398 |
| sort:9 | 261, 267, 267, 269 | 685, 703, 708, 710 |
| count:9 | 301, 392, 425, 435 | 431, 460, 470, 1490 |
| dates:3 | 366, 375, 492, 590 | 501, 600, 639, 1088 |
| reverse:3 | 48, 48, 59, 111 | 69, 82, 135, 568 |

(Each column sorted on its own. The addition at 112 is real: it wrote the right sum at
once and checked it for 900 tokens.)

### The second round: harder levels, still never wrong

Two tasks per level, the same seed, the levels raised where the first round was solved and
lowered for addition (the costliest). All 16 ran (7 jobs of 120 s).

```
python lab/tasks.py make dev 2 C/dev2.json reverse:6 reverse:9 word:14 sort:10 count:10 dates:5 mul:10 add:3
python -I lab/tasks.py tokenize-qwen S M27 MF C/dev2.json low C/dev2-low.bin                        (rig job)
SECS=120 WHO=qwen-quality ANSWER="python -I lab/tasks.py llama" bash lab/answer.sh M27 S C/dev2-low.bin C/dev2-q27b-flashtmpl-low-1500 1500
python -I lab/tasks.py score C/dev2.json C/vocab.json 1500 27b=C/dev2-q27b-flashtmpl-low-1500-0.bin,...,-7.bin
```

| Level (2 tasks each) | Solved at 1000 / 1500 | Wrong | Cut at 1500 | Malformed | Reply tokens | Right answer stands after |
|---|---|---|---|---|---|---|
| reverse:6 (20 letters) | 2 / 2 | 0 | 0 | 0 | 222, 262 | 188, 227 |
| reverse:9 (40 letters) | 0 / 0 | 0 | 2 | 0 | 1500+, 1500+ | 457, 617 |
| word:14 (15 steps) | 2 / 2 | 0 | 0 | 0 | 395, 429 | 377, 408 |
| sort:10 (30 numbers) | 2 / 2 | 0 | 0 | 0 | 875, 885 | 313, 317 |
| count:10 (100 letters) | 0 / 2 | 0 | 0 | 0 | 1136, 1409 | 613, 778 |
| dates:5 (2,000 to 8,000 days) | 0 / 2 | 0 | 0 | 0 | 1314, 1450 | 758, 1045 |
| mul:10 (7 by 7 digits) | 0 / 1 | 0 | 1 | 0 | 1282, 1500+ | 616, 688 |
| add:3 (three of 8 digits) | 2 / 2 | 0 | 0 | 0 | 428, 646 | 107, 385 |
| all 16 | 8 / 13 | **0** | 3 | 0 | mean 952, median 1136 | |

- Harder levels make the replies longer, not wrong. The three cut replies all had the
  right answer standing, at 457, 616 and 617 tokens.
- The test of a usable level (wrong on a third to a half of the tasks at 1500, median
  reply under about 700 tokens) is met by no level of the seven families: none gave a
  single wrong answer, and above test1's levels most replies run past 700.
- Not run: a third round of the same size on the five families the yardstick has but never
  used (elements, shuffle, lies, order, program; `C/dev3.json` holds its 16 tasks, nothing
  answered). It was withdrawn from the queue before it ran when testing was stopped.

### What this says about Rule 2 on this pair

- On these families the control does not make mistakes; it only runs long. On any test set
  built from them, the big model could be shown better only by finishing more replies
  within the limit, which is a difference in length, not in answers.
- The room for that is small. At 1500 tokens the control solved 37 of 44 (24 of 28 at
  test1's levels): at equal tokens the big model can gain at most the 7 tasks (4 of 28)
  the control ran out on, and must lose none.
- Read at equal seconds (31 against 17 tok/s: 1500 tokens for the control, 823 for the big
  model), a big model as long-winded as the control would lose: the control's own replies
  judged at 823 tokens solve 18 of 28 (64%) and 6 of 16 (38%), against 24 and 13 at 1500.
  To tie there, the big model has to reach its answers in about half the control's tokens.
- So the arithmetic and string yardstick, which separated gpt-oss-120b from gpt-oss-20b by
  10 to 20 points, will most likely show no difference in answers between these two, at
  any limit, unless the big model is the one that errs. A yardstick for this pair needs
  tasks on which a model that checks its own work still fails: knowledge, which grows with
  the weights a model holds (the big model's experts alone are 120.8 billion weights,
  48 x 512 x 3 x 1,638,400, `docs/qwen4exp.md`; the control has 27.3), or long chains of
  state. Untested here.

### Where the answers are

All in `results/cache/tasks/qwen` (`C`), the engine's sequence files (u32 count, then per
reply u32 length and its tokens, the end token left out), each with a `.log` of its job:

| Run | Tasks | Files |
|---|---|---|
| round 1, low, 1500 | `dev.json` | `pilot-q27b-flashtmpl-low-1500.bin`, `pilot2-q27b-flashtmpl-low-2000-0.bin`, `-1.bin`, `dev7on-q27b-flashtmpl-low-1500-0.bin` to `-6.bin`, in that order; per task: `dev-q27b-flashtmpl-low-1500.jsonl` |
| round 2, low, 1500 | `dev2.json` | `dev2-q27b-flashtmpl-low-1500-0.bin` to `-7.bin`; per task: `dev2-q27b-flashtmpl-low-1500.jsonl` |
| thinking off, 500 | `dev.json` (first 5) | `dev-q27b-flashtmpl-none-500-0.bin`, scored with `vocab-none.json` |
| effort medium, 1500 | `effort4.json` (3 of 4 ran) | `effort4-q27b-flashtmpl-medium-1500.bin` |
| prompts | | `dev-low.bin`, `dev-medium.bin`, `dev-xhigh.bin`, `dev-none.bin`, `dev2-low.bin`; each with the template it was made with (`.server.jinja`) |

The per-task lines (`tasks.py table`) hold the whole reply as text, its tokens, its verdict
at 1500, and after how many tokens its final answer ("answer_at") and the right answer
("right_at") first stand in it. `score` reads one run at several limits:
`27b=FILES 27b@1000=FILES`; for equal seconds give the slower model its share, e.g.
`flash@823=FILES` against `27b=FILES` at 1500 (1500 x 17 / 31).

### The big model through `engine serve`: five tasks at three efforts

Qwen3.8-Flash-Next on our engine, exact, through `engine serve` (main `a26d29f`, a context of
32,768), on five development tasks the control solved at effort low in under 1,000 tokens:
the first task of five families (`dev.json` 0, 2, 3, 4, 5). Each task is the request
`{"messages": [{"role": "user", "content": QUESTION}], "reasoning_effort": EFFORT,
"max_tokens": 1500, "temperature": 0, "stream": true}`, judged by the token files' judge on
the content the server read after the reasoning. A run of 2026-11-25, 9 rig jobs
of at most 170 s (a build, a check, 7 of answering of 75 to 138 s: about 12 minutes of rig).

```
python -I lab/tasks.py chat-requests C/dev.json 0,2,3,4,5 C/serve5-requests.json low=C/dev-low.bin medium=C/dev-medium.bin high=C/dev-xhigh.bin
engine servecheck MFLASH C/serve5-requests.json C/serve5-requests.bin                              (rig job, 2 s)
PY=python WHO=qwen-quality bash lab/serve-tasks.sh C/dev.json 0,2,3,4,5 low,medium,high C/serve5-flash-exact.jsonl MFLASH WARMQ --ctx 32768
python -I lab/tasks.py chat-score C/dev.json C/serve5-flash-exact.jsonl C/dev-q27b-flashtmpl-low-1500.jsonl
```

**The same prompts as the control's:** the server renders all 15 requests as the tokens
llama.cpp made for the control (`15 of 15 requests give the tokens llama.cpp's server
gives`). "high" is the template's xhigh: the server takes it so, and the tokens equal
llama.cpp's xhigh prompts.

| 5 tasks | Solved | Wrong | Cut off | Malformed | Tokens to the right answer | Tokens to the end | Seconds to the right answer | Seconds a task |
|---|---|---|---|---|---|---|---|---|
| Flash-Next, low | 5 | 0 | 0 | 0 | about 2,275 | 2,983 | 128 | **34.4** |
| Flash-Next, medium | 5 | 0 | 0 | 0 | about 1,786 | 3,826 | 99 | 40.9 |
| Flash-Next, high (xhigh) | 5 | 0 | 0 | 0 | about 1,671 | **2,849** | 105 | 35.5 |
| control (27B on llama.cpp), low | 5 | 0 | 0 | 0 | 1,886 | 2,957 | 61 (computed) | **19.5** |

| Tokens to the end (right answer at) | mul | word | sort | count | dates |
|---|---|---|---|---|---|
| Flash-Next, low | 920 (402) | 337 (332) | 628 (494) | 421 (386) | 677 (661) |
| Flash-Next, medium | 795 (406) | 375 (359) | 797 (301) | 1185 (250) | 674 (470) |
| Flash-Next, high | 591 (327) | 360 (330) | 577 (259) | 618 (281) | 703 (474) |
| control, low | 834 (411) | 343 (324) | 710 (267) | 431 (392) | 639 (492) |

- **All 20 solved.** On tasks this easy the two models cannot be told apart by their answers;
  that was known from the control's 44 (above) and is now seen for the big model too.
- **The answers come soonest at effort low or high, alike: 34 to 36 s a task; medium is
  the slowest, 41 s.** The difference is one reply: medium counted the letters a second
  time in its visible answer (1,185 tokens, 57 s, against 421 and 618). High is not longer
  than low: 2,849 tokens against 2,983; the low line in the system message does not make
  this model think less. Five tasks cannot separate low from high.
- **The control gives the same answers in about half the wait: 19.5 s a task** (measured,
  llama.cpp's printout per prompt), against 34.4 at the big model's best. It writes as many
  tokens as the big model (2,957 against 2,849 to 3,826) at 31 tok/s against 15 to 23.
  So at equal seconds Rule 2 is lost on these tasks; at equal tokens it is a tie.
- A reply here is nearly all reasoning, and the answer comes only after it: its first
  piece arrives 0.3 to 1.2 s before the reply ends (7 to 8 s for the 25 sorted numbers,
  15 s for medium's count). The user waits for the whole reasoning in every case, even
  where the right answer stood in it far earlier (medium's sort at 15 of 42 s).
- Speeds of this run: replies at 15.2 to 22.8 tok/s, prompts of 40 to 200 tokens in 1.2 to
  4.4 s (23 to 52 tok/s: a short prompt does not fill a batch), the server up in 14.5 to
  16.9 s, 7 times. No reply looped at temperature 0, so no task needed the file's sampling.
- Tokens to the right answer are estimated (the "about" above): a stream's pieces are 4 to
  21% fewer than its tokens (the reader holds whitespace back to join it to what follows),
  so the count of pieces up to the answer is scaled by the reply's tokens over its pieces.
  The seconds are measured on the stream as it arrived. The control's are exact tokens, and
  its seconds to the right answer computed at 31.0 tok/s.

The answers are in `C/serve5-flash-exact.jsonl`: per request its pieces with their times,
its usage, finish_reason and the server's prompt and reply seconds;
`C/serve5-flash-exact.jsonl.server.log` and `.log` hold the server's and the jobs' lines.
**For never waiting, later, the same command with the server's flags at the end** and a new
OUT, e.g. `... C/serve5-flash-nowait.jsonl MFLASH WARMQ --ctx 32768 --no-wait 0`. Requests
now carry `keyhole_restart`, which never waiting puts RAM and VRAM back by before each one,
so that a reply does not depend on the requests before it in its job; the exact run above
was sent without it, which changes nothing in exact mode (`server.rs`: "Exact, the field does nothing").

### The same fifteen never waiting for the SSD

The same command, a new OUT and the mode's flag (main `a4817fe`, whose server takes it; the
loaded line ends "a reply never waits for the SSD but for a layer's 1 heaviest missing
experts"). Each request carries `keyhole_restart`: before it, the server puts RAM and VRAM
back to what the warm-up left (about 8,000 experts read back in 4.0 to 4.7 s, logged per
request), so that a reply does not depend on the requests before it. 4 rig jobs of about
130 s and a build: about 9 minutes of rig.

```
PY=python WHO=qwen-quality bash lab/serve-tasks.sh C/dev.json 0,2,3,4,5 low,medium,high C/serve5-flash-nowait.jsonl MFLASH WARMQ --ctx 32768 --no-wait 0
python -I lab/tasks.py chat-score C/dev.json C/serve5-flash-nowait.jsonl
python -I lab/tasks.py chat-same C/dev.json C/serve5-flash-exact.jsonl C/serve5-flash-nowait.jsonl
```

| 5 tasks | Solved | Wrong | Cut off | Malformed | Tokens to the end | Seconds a task | without the restore | exact, seconds a task |
|---|---|---|---|---|---|---|---|---|
| never waiting, low | 5 | 0 | 0 | 0 | 2,953 | 27.3 | **24.8** | 34.4 |
| never waiting, medium | 5 | 0 | 0 | 0 | 3,922 | 34.1 | 30.7 | 40.9 |
| never waiting, high | 5 | 0 | 0 | 0 | 2,955 | 28.8 | **25.3** | 35.5 |
| control (27B on llama.cpp), low | 5 | 0 | 0 | 0 | 2,957 | 19.5 | | |

| Tokens to the end, never waiting (exact) | mul | word | sort | count | dates |
|---|---|---|---|---|---|
| low | 614 (920) | 337 (337) | 558 (628) | 853 (421) | 591 (677) |
| medium | 840 (795) | 375 (375) | 662 (797) | 1300 (1185) | 745 (674) |
| high | 604 (591) | 374 (360) | 790 (577) | 439 (618) | 748 (703) |

- **The same answers as exact, all fifteen**, though 14 of the 15 replies are other texts
  (they part from exact's at character 15 to 528; only medium's word problem is the same
  reply to the letter). No task failed, so none was run again.
- **Seconds a task, what the mode is for: 25 to 31 s without the restore, against 34 to
  41 s exact, 25 to 29% less.** With the restore the yardstick adds (a user's chat has
  none), 27 to 34 s. Replies ran at 24.6 to 29.5 tok/s, against 15.2 to 22.8 exact; the
  replies are as long as exact's in all (2,953 to 3,922 tokens against 2,849 to 3,826), and
  prompts took the same 1.8 to 4.2 s.
- **Soonest again at low and high, alike** (24.8 and 25.3 s); medium is slowest (30.7), for
  the same reason as exact: it counted the letters again in its answer (1,300 tokens).
- **Against the control: still slower.** 25 s a task at best, against the control's 19.5 on
  the same five tasks with the same answers: the gap closes from about 15 s to about 5.
- One run is one sample: in this mode the expert that stands in for a missing one depends
  on when a read arrives, so a second run may write other replies.

The answers are in `C/serve5-flash-nowait.jsonl`, the server's lines (with each restore's
seconds) in `C/serve5-flash-nowait.jsonl.server.log`.

### The other way in: `engine answer`

From the prompt files above, through `lab/answer.sh` as for gpt-oss, once it runs this model:

  ```
  PY=python WHO=qwen-quality SECS=120 bash lab/answer.sh MFLASH WARMQ C/dev-low.bin C/dev-flash-flashtmpl-low-1500 1500
  python -I lab/tasks.py score C/dev.json C/vocab.json 1500 27b=FILES flash=C/dev-flash-flashtmpl-low-1500-0.bin,...
  ```

  What the engine lacks: `qwen4::command` has no `answer` (main.rs hands a qwen4exp file
  over before its own `answer`). Its body would work as it stands on `Qwen4`, which has
  `batch`, `step`, `rewind` (back to 0, which is what every prompt needs here) and
  `restart`; the end token is the file's `eos_token_id`, 248046 `<|im_end|>`, as `answer`
  already reads it. Prompts go one token at a time today (about 8 s a prompt at 15 tok/s),
  and at 17 tok/s a 1500-token reply is 88 s: a job of 170 s fits one or two tasks.
  (Not needed for the server route above, which now runs.)

### Not done

- No test set: neither test1 at 1500 nor a new one (decided so).
- The third development round (other families): withdrawn before it ran.
- The control at efforts other than low: medium on 3 tasks only, xhigh never.
- Repeatability: neither model's replies were made twice. llama.cpp's greedy replies are
  expected to repeat; the engine's exact replies may not to the token, because experts
  move into VRAM as each prompt passes, so what a request finds there depends on the
  requests before it in its job, and where the job boundaries fall depends on time.
- The client was not checked against llama-server's own `/v1/chat/completions` (no more
  llama.cpp runs); it was checked against a stand-in server in `tasks.py check`, and the
  prompts against llama.cpp's by `servecheck`.

### The judging on this format, by hand

All 28 replies read through the end of their reasoning:
- Every reply that ended by itself has exactly one `</think>`, then `\n\nAnswer: ...` and
  nothing else: no markdown, no restatement. No malformed reply.
- The four cut-offs stop inside the reasoning, with no `</think>`: scored as cut off, rightly.
- One right for a forgiven reason: reversing "vjgbsyoku", the 27B writes `ukoy sbgjv`,
  sees the space, says so six times ("I keep typing a space"), and answers with it. The
  letters are right; the rule added for gpt-oss (letters split by spaces are read across)
  counts it solved. It took 568 tokens for 9 letters.
- No answer came from the reasoning: the scorer reads only after `</think>`.

## Qwen3.8-Flash-Next: what fewer bits cost the output

### The experts in 3 bits

The table: `$L table MFLASH` writes `C/qwen-lossy/levels8-qwen.bin` (9,220 bytes: u32 48, then
f32 [48 layers][gate, up, down][16 codes], the format `--small-ram` reads) and
`C/qwen-lossy/expert-check-levels8-qwen.bin` (20,488 bytes: layer 5, expert 7, its input and
its output in 8 levels).

- **What had to change in `lab/lossy.py`: nothing in the file.** Its `table` is tied to
  gpt-oss at every step (the `GptOss` reader, 17-byte MXFP4 blocks with an exponent byte,
  15 distinct values with two zeros, a layer's experts on the GPU, biases and gpt-oss's
  clamped activation for the check). `lab/qwen4_lossy.py table` takes its `levels_dp` as it
  is (the best 8 levels for a set of weighted values) and does the rest for IQ4_NL: 18-byte
  blocks, an f16 scale that may be negative, 16 distinct values, each code weighed by the
  squared scales of its blocks, no biases. One shortcut: the weights are counted on every
  32nd expert of a layer (16 of 512), not on all; fitted on 16 other experts the levels
  move by at most 0.23 where the codes run from -127 to 113 (layers 0, 23, 47).
- The 8 levels are IQ4_NL's 16 taken in pairs: for a gate matrix -119.8, -72.0, -41.1,
  -15.7, 6.8, 30.9, 59.6, 97.8. They move the weights by 2.06% of their energy (for scale:
  IQ4_NL moves the fixed tensors' 8-bit weights by 0.7%), and that expert's output by 0.21
  of its largest value.
- **The engine computes it** (main's executable, read only, one rig job):

```
$MAIN/engine/target/release/keyhole-engine.exe check MFLASH C/qwen-lossy/expert-check-levels8-qwen.bin --small-ram C/qwen-lossy/levels8-qwen.bin
layer 5 expert 7: largest difference from the reference 6.59e-7 of the largest output
... the same without --small-ram:
layer 5 expert 7: largest difference from the reference 2.25e-1 of the largest output        (and it fails, as it should)
```

What it costs, rows (a) and (b) of the table. (a) takes VRAM's experts from
`lab/qtiers.py`'s `start()` on `C/qwen-engine/warm-wiki-1200.bin` with 2,700 experts in VRAM;
every other pick is computed in 3 bits, as the engine would compute what comes from RAM or
arrives from the SSD.

- How much of a text VRAM serves decides (a): 72% of the picks on Wikipedia (the warm-up's
  own article), 24% on the engine's prose, 7% on code. The engine after a prompt's moves
  serves 54 to 67% from VRAM, so its case lies between the first two columns.
- **On the tokens never waiting was judged on, (a) is where never waiting is**: KL 2.7e-2
  and the same top token at 94.0%, for 2.9e-2 and 92.8%. With every expert in 3 bits 3.0e-2
  and 93.2%. On Wikipedia with 72% as stored: twice llama.cpp's rounding (0.093 for 0.044).

### Recommendation

1. **Routers in bf16: do it.** 126 MB and 0.26 ms a token, 46 experts' room, exact. The
   only row here that needs no judgment.
2. **If the fixed weights go to 4 bits, then `attn_qkv_gate` and `attn_q`, in IQ4_NL, and
   nothing else of the stream**: 944 MB (49% of what 4 bits can save), 1.9 ms, 341 experts'
   room, behind a flag as never waiting is. On the engine's own text it is as far from
   exact as llama.cpp's rounding and a third as far as never waiting; on text the model did
   not write, 1.4 to 1.8 times llama.cpp's rounding. Beside today's never-waiting token (31
   to 35 ms) it is worth about 6%. The copies exist: `C/qwen-lossy/iq4/blk.N.attn_qkv_gate.weight.bin`
   and `blk.N.attn_q.weight.bin` are the tensors in the file's own IQ4_NL layout (1.06 GB),
   so an engine build needs no quantizer, only to read them; the lab's pass with the same
   bytes (`qkv=iq4,attnq=iq4`) is its reference.
3. **The output matrix: in two steps or not at all.** A 4-bit copy alone keeps the
   distribution (KL under 1.1e-2) and changes 8% of greedy tokens. With the exact scores of
   the few best candidates from the Q8_0 rows (2,720 bytes each; in RAM, the scores come
   back to the CPU anyway) the top token is exact, VRAM gains 318 MB and the GPU 0.65 ms,
   and RAM gives 675 MB (the room of 244 experts there). How many candidates make it exact
   was not measured (my passes kept the KL and the top token, not the largest error of a
   score).
4. **3-bit experts in RAM: not worth building for this model now.** The store, the kernels
   and the table are there and `engine check` passes; what is missing is the flag on this
   model's path. But it is as far from exact as never waiting (2.7e-2 for 2.9e-2 on the
   same tokens) for half of what never waiting saves (the SSD's share 6.1% to 3.3%, where
   never waiting waits for 2 ms of 20). Under never waiting it saves no time (the SSD's
   part is 2 ms already; on gpt-oss a 3-bit expert was computed no faster on the CPU) and
   would trade stand-ins (6.8% of picks to about half) for 3-bit noise that alone is as
   large as all of never waiting's distance (with 24% of the picks in VRAM; the engine's 54
   to 67% would make it smaller, not measured). Twenty-four GB of RAM did the same for the
   stand-ins at no cost (4.8%). This is arithmetic on the lab's distances, not a
   measurement of the two together. The one case for it: exact routing wanted, an SSD too
   slow to wait for, and never waiting refused. One engine run settles it on the same tokens
   (`run ... --follow C/qwen-engine/exact-prose-250.bin --small-ram C/qwen-lossy/levels8-qwen.bin`
   once the flag is wired).
5. **Judge any lossy mode on text of at least a few hundred tokens**, and beside llama.cpp's
   rounding on the same tokens. The prose and code prompts of 46 and 55 tokens understate
   every distance here by a factor of 40 or more.

What I would not do:

- **All fixed weights in 4 bits.** KL 0.27 and 88% on Wikipedia, 0.058 and 89.6% on the
  engine's own text: six times llama.cpp's rounding, twice never waiting, and 70% of that
  damage is bought with the last 41% of the bytes.
- **`ssm_out`, `attn_output`, the mixers `hc_attn_*`, the shared experts in 4 bits**: 0.36
  to 0.87 KL per GB on Wikipedia where the two cheap tensors cost 0.08.
- **Q4_0** (four tenths more error in the weights, a third more in the output, no product
  kernel) or **a table of levels per class** (half a percent).
- **Routers below bf16.** Q8_0 saves 59 MB more and is a lossy mode.
- **The indexer's projections in 4 bits**: 28 MB.
- **All experts in 3 bits**, VRAM's too: no GPU kernel exists, and it is further from exact
  than RAM alone.

### What contradicts the estimates this study began from

- **"Four bits would halve it and free 2 GB (740 experts)" (an earlier list, item 7); "2.3 GB,
  830 experts" (another).** Only 4.11 of the 4.61 GB are Q8_0, and 4 bits save 47% of them: 1.93 GB,
  698 experts, 4.0 ms at most. What can be had at a cost near llama.cpp's rounding is
  0.94 GB, 341 experts, 1.9 ms; with the routers in bf16 and the output matrix in two
  steps, 1.39 GB, 502 experts, 2.85 ms.
- **The last row of "Where the combinations lead" (47.7 and 57.2 tok/s with the fixed
  weights in 4 bits)** assumes all of it. With the 2.85 ms and 502 experts above, the row
  before it (38.3 and 44.2) becomes about 43 and 51 by the same arithmetic (26.1 and 22.6
  ms less 2.85, the experts' room not counted). Arithmetic on that table's numbers, not a
  measurement.
- **"The recurrent layers feed their own state and may not forgive it" (idea 7).** They
  forgive as the others do: no growth over 400 tokens, and their large projection is the
  cheapest tensor of the stream per byte. What does not forgive is whatever writes into the
  stream, recurrent or not.
- **"The routers in 16 or 8 bits" (idea 8).** bf16 is not a trade: it is the same weights.
  Eight bits is a trade and not worth 59 MB.
- **"The output matrix in two steps ... exact top tokens" (idea 9)** stands, and is needed:
  the 4-bit copy alone flips 8% of greedy tokens on the model's own text.
- **"RAM in 3 bits ... to be judged on tasks" (idea 4).** By distance it is never waiting
  again, for half the gain; see the recommendation.
- **llama.cpp's "4e-4 to 3e-2 a position" (an earlier estimate)** is from three short prompts.
  On 400 tokens it is 4.4e-2 and 4.9e-2, with another top token at 6 and 8% of positions.

### Not done, not checked

- No task has been answered with any of this: distances, not answers.
- Nothing past 400 tokens; the indexer only with a budget of 8 positions on 49 tokens.
- Never waiting is not in the lab: its row is the engine's own check, on the same tokens
  as the last column. Never waiting together with a 4-bit set or with 3-bit RAM was not
  measured; the one stacking measured (all four classes and 3-bit RAM) adds little.
- The speed of an IQ4_NL product kernel on these shapes; the candidates the two-step output
  needs; the time to make the 4-bit copies in the engine (the lab's quantizer does 19 M
  weights a second on 16 threads: 105 s for the two tensors, so read the copies).
- An importance matrix (llama.cpp's way to weigh each weight's error by its input) would
  lower what IQ4_NL costs the output; not tried, it needs activation statistics.
- A check file for `engine verify` in a 4-bit mode: my passes keep the residual and the
  picks, not each layer's mixer and MoE inputs that `lab/qwen4.py model-check` writes.
- The screen by kind of tensor (`attn_q`, `attn_output`, the mixers' halves) ran on the
  three prompts and, for `attn_q` and `attn_qkv_gate`, on Wikipedia; not on the code text.
- For (a) the hot set is fixed as `start()` leaves it; the engine's moves are not modelled.
- `C/qwen-lossy/` is 3.9 GB: `iq4/` 2.1 GB (the copies), the passes of each text (their
  exact pass with its logits: `wiki400`, `code400` and `prose250` are there for any other
  mode to be compared on), the table and its check.

### Since then, in the engine (2026-11-26)

The record is `results/archive/writing-history.md`, "The third pass".

- **Recommendation 2 is built behind `KEYHOLE_IQ4=C/qwen-lossy/iq4`, off by default.** The
  engine reads the two tensors' copies and gives this study's row back on the prose reply
  (KL 9.0e-3, the same most likely token at 97.2%; here 9.3e-3 and 97.2%). On the code reply
  the engine wrote it costs more than this study's one engine text said: KL 2.7e-2 and 96.8%,
  where never waiting itself is 1.5e-2. The 1.9 ms show as 1.45: the IQ4_NL product reads
  fewer bytes a second than the Q8_0 one, as "What the bytes are" allowed for.
- **Recommendation 3 was measured and not built** (`lab/qwen4_outrows.py`): for what the
  sampler can draw to be exact, a 4-bit score's largest error (2.6 logits) is far above the
  gaps between the 20 best, so only a rule with a measured bound on the error does it, at 80
  to 430 stored rows a token, for about 0.75 ms.

## Code and exact copying, by mode and temperature

### Two decisions, and what the numbers carry for each

**Whether `qwen-lean` may be the default mode.** These numbers do not speak against it, and cannot carry it
alone. They show no difference from exact that the sample can tell apart, in quoting (12 starts, computed) or in
code (twelve modules a mode, drawn: 4 of 12 against 3 of 12); but twelve modules only show a gap like five in
twelve, and a mode that broke one module in four more than exact would pass this test most of the time. The sign
the first six modules held against `qwen-lean` did not come again in the next six. Nothing here reached the
contexts where the real sessions went wrong (60,000 to 120,000 tokens): what is left to decide it is the long
run below.

**Whether a coding client should ask for temperature 0.6.** The numbers carry no reason to, and no measured harm.
Drawn, 0.6 wrote no better code than 1.0 in the same mode, inside the sample. Its one measured gain is computed,
not drawn: at a quote's start the expected quotes begun at another indentation, of 12, fall from 0.36 to 0.27
for the exact engine and from 0.39 to 0.13 for the default. Beyond that figure, a client that asks for 0.6
changes nothing this record can see.

### What thinking costs a module

One trial (`drafted:expr:1`: the default arm, the evaluator's spec, effort medium, seed 1): the model thought 2,057
tokens, the server closing the thinking at the cap of 2,048, and in them drafted the whole module; then it wrote the
module in the call, 1,107 tokens. 3,164 tokens in 79.0 s for a module of 1,107: 2.9 times the module, and the
draft is what filled the thinking. All 30 checks passed, 83 lines, no slip of either kind. In the thinking 1,821 of
2,057 tokens were the most likely ones (88.5%), in the call 1,096 of 1,107 (99.0%): the call copies the draft. 4.1%
of the picks were stood in for.

- It is the cost the sessions paid: there thinking was 36% and 51% of what was written, and the file's text was
  written 1.6 times.
- It is why the code trials have thinking off: the exact engine writes 21 to 30 tok/s, so 3,164 tokens are 105 to
  150 s and do not end inside a job after 45 s of loading and reading.

**With thinking on, the same specs and seeds.** Effort medium (thinking closed at 2,048 tokens), one or two
trials a rig job, the engine of main 7b09522, a context of 32,768. The queue of jobs was ended before its last
trials (the PC ran short of memory beside it), so the arms are of unequal length:

| arm | modules | a file written | every check passes | checks passed | thinking tokens, closed at the cap | call tokens | the same trials with thinking off: every check, checks |
|---|---|---|---|---|---|---|---|
| default | 10 | 10 | 7 | 218 of 238 | 12,757, 3 | 10,878 | 2 of 10, 172 of 238 |
| `qwen-fixed8` | 8 | 7 | 6 | 175 of 183 | 12,111, 3 | 9,635 | not run |

Checks passed by spec, seeds 1 to 4 (the table: 1 and 2 for the default, none for `qwen-fixed8`):

| spec (checks) | default, thinking on | default, thinking off | `qwen-fixed8`, thinking on |
|---|---|---|---|
| expr (30) | 30, 30, 30, 28 | 28, 26, 9, 28 | 30, 30, 30, 30 |
| pqueue (21) | 21, 21, 17, 21 | 0, 21, 11, 16 | 21, 21, 13, no file written |
| table (17) | 3, 17 | 16, 17 | not run |

- **With thinking on the default passed every check in 7 of 10 modules, without it in 2 of 10** on the same
  specs and seeds, and 218 against 172 of 238 checks. By Fisher's exact test, two-sided, 2 of 10 against 7 of 10
  is 0.07; on the eight trials both arms of this table ran, 1 of 8 against 6 of 8 is 0.04. The draws differ
  (another reply, another text), so the trials are not paired, and ten modules are few: it is the largest
  difference this record holds, and not a proven one.
- **`qwen-fixed8` and the default are not told apart**: 6 of 8 each on the eight trials both ran (175 of 183
  checks against 198 of 204; one of `qwen-fixed8`'s replies ended without a file written). Eight modules show
  only a gap like 0 against 5.
- **What the thinking cost**: 1.2 tokens of thinking for each token of the module (12,757 for 10,878), three of
  ten replies closed at the cap; written at 40.1 tok/s, 3.9% of the picks stood in for.
- Thinking off was run at the model file's sampling, which is what the model's makers give for thinking on;
  for thinking off they give other values ("Not tested", below), so the two columns differ in that too.

**At effort low, the same ten trials.** The template's word low and thinking closed at 1,024 tokens, the default
mode, the engine of main 6cfc4e7, one or two trials a rig job:

```
KEYHOLE_EFFORT=low python -I lab/qquality.py serve default C/drafted-low.jsonl drafted:1-4   # ten jobs: the first ten trials (the table at seeds 1 and 2)
python -I lab/qquality.py score C/drafted-low.jsonl
```

| effort | modules | a file written | `node --check` passes | every check passes | checks passed | thinking tokens, closed at the cap | call tokens |
|---|---|---|---|---|---|---|---|
| medium (above) | 10 | 10 | 10 | 7 | 218 of 238 | 12,757, 3 | 10,878 |
| low | 10 | 10 | 8 | 3 | 145 of 238 | 9,560, 8 | 12,040 |

Checks passed at effort low, seeds 1 to 4: expr 30, 0, 30, 30; pqueue 17, 0, 17, 0; table 15, 6.

- **A lower effort is no free way to a shorter session.** Effort low thought a quarter less (9,560 tokens for
  12,757) and wrote 9% fewer tokens in all (21,600 for 23,635), and it passed every check in 3 of 10 modules
  where medium passed in 7; two of its files do not parse. By Fisher's exact test, two-sided, 3 of 10 against
  7 of 10 is 0.18; the checks (145 against 218 of 238) say the same, though they are not independent.
- **The model did not choose to think less: it was cut off.** Eight of the ten replies had their thinking closed
  at the cap of 1,024 (three of ten at medium's 2,048).

### The runs left out

Each line is one rig job unless it says otherwise; a `serve` job stops itself at 165 s, and the line run again
takes the trials it left.

```
python -I lab/qquality.py serve default-t06 C/code.jsonl code:3-4                # twice: temperature 0.6 at seeds 3 and 4, 6 more modules
python -I lab/qquality.py serve default C/drafted.jsonl drafted:pqueue:1         # about 125 s, one a job; and drafted:table:1
for ARM in exact lean default-t06: python -I lab/qquality.py serve ARM C/drawn.jsonl copy:qtiers:1     # about 150 s, 4 trials a job
python -I lab/qquality.py serve default C/drawn.jsonl copy:qtiers:1,copy:qtiers:2
for FILE in gguf text: for ARM in exact lean default-t06 default: python -I lab/qquality.py serve ARM C/drawn.jsonl copy:FILE:1   # 160 s; exact may fit 3 of 4
for ARM in exact lean default-t06 default: for FILE in qtiers gguf text: python -I lab/qquality.py serve ARM C/drawn.jsonl copy:FILE:2   # 24 trials an arm
for ITEM in eight-qtiers eight-text: for ARM in exact default lean: python -I lab/qquality.py forced ARM C/forced ITEM   # exact first; 95 to 135 s
python -I lab/qquality.py serve default C/drawn.jsonl cold:q1:1-8                # copy with thinking off: the forced pass's forecast drawn; the same for exact
QQ_LONG=9000 QQ_LONG_FILES=qtiers python -I lab/qquality.py serve lean C/long-smoke.jsonl long:q1:1,long:q3:1   # the long run's path through the server, once
```

And one run that is not a job of 170 s, for the context the sessions failed at:

```
QQ_LONG=100000 python -I lab/qquality.py serve lean C/long.jsonl long:1 2400     # about 25 minutes, the rig held throughout
python -I lab/qquality.py score C/long.jsonl
```

- **What it reads**, once: a conversation of about 100,000 tokens in a context of 131,072: the host's system text
  and tools; `lab/qtiers.py`; about 43,000 tokens of the engine's sources as they stand (`engine/src/store.rs`,
  `batch.rs`, `model.rs`, `kernels.rs`, ... as the host's Read gives them, 400 lines or 16,000 characters a call);
  `engine/src/gguf.rs`; as much again; `chat/web/text.js`. The first file is then about 100,000 tokens before the
  request, the second about 50,000, the third right before it.
- **What it asks**: the twelve copy trials, seed 1, effort medium, one after the other; each re-reads at most
  1,024 tokens (the last checkpoint), about 35 s a trial.
- **How to read it**: twelve quotes right in `qwen-lean`, four of them from 100,000 tokens back, says distance
  alone does not make this mode misquote a file it was shown. Three or more wrong: the same line with `exact`
  before the mode is blamed. Twelve trials tell none from 42% or more, not finer; `long:1-2` doubles them.
- **Not yet run, at any length**: its conversation was built without a model (47 messages, 22 reads, about
  106,000 tokens by its characters); the last line of the jobs above runs its path once. If the server refuses
  the prompt, lower `QQ_LONG` to 90000; the filler files are read from the working tree, so note the commit.

## The GPU's part of a written token, kernel by kernel

### `KEYHOLE_IQ4`: the two projections in 4 bits

With `KEYHOLE_IQ4=DIR` in the environment the engine reads `attn_qkv_gate` (36 layers) and
`attn_q` (12) from `DIR/blk.N.NAME.weight.bin`, the copies `lab/qwen4_lossy.py prep` made in
the file's own IQ4_NL layout (`$C/qwen-lossy/iq4`), and refuses a copy of another size. No
quantizer in the engine. Each projection is then two products into its one row: the copy's
rows with the IQ4_NL kernel, and with the Q8_0 kernel the few rows of the tensors beside it
(`ssm_beta_alpha`; `attn_k` and `attn_v`). `k::into` is a product's source with the place it
writes swapped, as `k::kv16` does it, so without the switch every source is the gated one; a
test splits a matrix into the two formats and wants each part's rows the bits of the whole.
No launcher passes the switch.

**Speed**: the table above. 944 MB less to read take 1.43 to 1.46 ms off the layers up to
their picks (9.94 and 9.97 to 8.51), where the study has 1.9 ms. Its figure took the IQ4_NL
product to read as many bytes a second as the Q8_0 one and said so; at the expert kernel's
rate it gave 1.4. By arithmetic, not timed kernel by kernel: if the two tensors' Q8_0
products read the 545 GB/s that the output matrix's does (675 MB in 1.24 ms), their IQ4_NL
products read about 465. The room is the study's: 342 experts (3,355 for 3,013).

**What it costs the output**, as the study measures it: exact routing, the hot set pinned,
the two kept exact replies followed for 250 tokens (`$E run $MFLASH $WARMQ PROMPT --ctx 32768
--ram-gb 24 --vram-gb 6.5 --follow $C/qwen-engine/lead-exact-TEXT-250.bin`; `a4-cost-iq4.txt`,
`a5-cost-both.txt`). The same most likely token of 249 positions, and the mean KL:

| | the code reply | the prose reply |
|---|---|---|
| `KEYHOLE_IQ4` | 241, 2.69e-2 | 242, 9.02e-3 |
| `KEYHOLE_IQ4` and `KEYHOLE_KV16` | 241, 2.87e-2 | 245, 9.17e-3 |
| for scale, from the records: `KEYHOLE_KV16` alone | 245, 5.21e-3 | 242, 3.70e-3 |
| never waiting itself | 240 to 244, 1.5e-2 | 233, 2.7e-2 |

- **The engine computes what the study measured**: its row for the two tensors on the prose
  reply is 9.3e-3 and 97.2%.
- **On the code reply the switch is further from exact than the study's one engine text
  said**: 2.7e-2, where never waiting itself is 1.5e-2. The study's own code text (code read
  as text) had 6.8e-2.
- `KEYHOLE_KV16` adds nothing to it that these 500 positions show.

**With both switches, what the model then does** (once each):
- The scripted session, the full form of eight requests (`KEYHOLE_IQ4=... KEYHOLE_KV16=1
  bash lab/session.sh qwen session OUT`; `e1-session-both.txt`): **one reply ran to its limit
  without a call** (the third, 384 tokens), as in three of the five sessions without the
  switches (0, 0, 1, 1, 1). 1,054 tokens at 36.1 tok/s, the eight replies at 32.4 to 43.6;
  reading 42.5 s, writing 29.2 s. VRAM held 3,646 experts.
- The five developer tasks as `results/clients.md` ran them (`dev.json` 0, 2, 3, 4, 5, effort
  low, temperature 1, one sample each; `KEYHOLE_TEMPERATURE=1 KEYHOLE_IQ4=... KEYHOLE_KV16=1
  PY=python bash lab/serve-tasks.sh ...`, then `lab/tasks.py chat-score`;
  `f1-tasks-both.jsonl`): **5 of 5 solved**, none cut off or malformed, 2,982 tokens, 16.4 s a
  task without the restore (without the switches: 5 of 5, 3,487 tokens, 21.2 s).

## A release check of main 57da17f (2026-11-27)

### qwen-lean

`KEYHOLE_IQ4=$MAIN/results/cache/qwen-lossy/iq4-finer KEYHOLE_KV16=1`. Compared with `e1-session-both` and
`f1-tasks-both` (`results/archive/quality-history.md`, "`KEYHOLE_IQ4`: the two projections in 4 bits"; 2026-11-26 17:04,
the old set `iq4`, every layer's copy, effort low).

| the session | records | this build |
|---|---|---|
| replies at their limit without a whole call | 1: the third, an Edit cut at 384 | 1: the third, thinking closed at 192, then an Edit cut at 384 |
| malformed calls; calls the server mangled; prompts that left the context | 0; 0; 0 | 0; 0; 0 |
| thinking closed by the server | none | 2 of 8 (replies 3 and 8, at 192), each followed by a call |
| written, tok/s; one reply's | 1,054 at 36.1; 32.4 to 43.6 | 1,379 at 35.5; 28.4 to 43.4 |
| reading, s (request 1) | 42.5 (15.3) | 44.6 (15.2) |
| experts in VRAM at load | 3,646 | 3,800, of which 288 are where the keys go |
| written picks of replies 1 to 7: VRAM, RAM, SSD; stood in for | not printed | 60.2, 39.6, 0.25%; 6.4% |
| GPU's clock, as above | 8.64, 2.71, 14.58, 1.24: 27.16 | 9.13, 2.70, 15.22, 1.24: 28.29 |
| CPU's clock, as above | 9.70 (45.1), 5.06 | 9.57 (44.3), 5.73 |
| outside the engine, ms a token | 0.12 | 0.12 |
| RAM locked at load | yes | yes |

| the five tasks | records | this build |
|---|---|---|
| solved; cut off; malformed | 5 of 5; 0; 0 | 5 of 5; 0; 0 |
| tokens written (up to the right answer) | 2,982 (1,921) | 3,590 (2,126) |
| thinking closed by the server | none | 3, at 750 |
| a task, without the restore | 16.4 s | 17.8 s |
| one reply's tok/s | 39.6 to 46.2 | 43.4 to 48.0 |
| experts in VRAM at load | 3,646 | 3,800 |
| picks from VRAM; stood in for | not printed | 69.8%; 2.9% |
| GPU's clock, as above | not printed | 8.63, 2.96, 8.20, 1.24: 21.03 |
| outside the engine (temperature 1) | not printed | 0.16 |
| RAM locked at load | yes | no |

## Qwen3.8-Flash-Next: numbers

### What never waiting would stand in for, from the long pass's routing

Counts and weights, no clock, no rig: `lab/qnowait.py` replays the exact lab pass over
2,150 tokens (its picks and the weight of each, kept in `C/qwen-long/wiki-2150-routing.npz`).
The first 1,000 tokens are a prompt (VRAM takes its 2,700 most picked experts, RAM 7,201
by last use); the other 1,150 are written one at a time; a missing expert is in RAM from
the next token on. The routing is the exact model's: a mode that stands in for experts
would route a little differently after the first one.

```
python lab/qnowait.py C/qwen-long/wiki-2150-routing.npz 1000
```

| | waits a token | stand-ins a token | a layer loses of its weight | layers losing over 20% | over 50% |
|---|---|---|---|---|---|
| exact | 31.5 | 0 | 0 | 0 | 0 |
| never waiting | 0 | 31.5 (6.6% of picks) | 5.25% | 6.43% | 0.43% |
| but waiting for the heaviest missing one | 1.1 | 30.4 | 4.79% | 5.12% | 0.15% |
| but for the 3 heaviest | 4.4 | 27.1 | 3.94% | 2.68% | 0.01% |
| but for the 5 heaviest | 9.2 | 22.3 | 3.03% | 1.01% | 0.00% |

- The exact row is the engine's own count on its runs (28 to 31 experts a token).
- Never waiting gives up 5% of a layer's weight on average, and in one layer of 16 more
  than a fifth of it.
- Waiting only when the missing expert is among its layer's three heaviest keeps 86% of
  the time (4.4 waits for 31.5) and all but removes the layers that lose most of their
  weight. A candidate if plain never waiting turns out too far from exact.
