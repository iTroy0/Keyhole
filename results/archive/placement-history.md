# Which experts VRAM and RAM hold, and the drive: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [placement.md](../placement.md).

## Which experts VRAM should hold when Qwen3.8-Flash-Next writes in a session, and with what warm-up it should start

**In short:** a series of replay studies of 2026-11-26 on which experts VRAM should hold in a Qwen3.8-Flash-Next session and what a reply finds in memory when it starts; counts of recorded routing, nothing timed on the rig. Three studies follow the first (co-activation, the start of a reply, what its start waits for), and each ends in its own verdict. Where the rig measured what was built from it, see [../drafting.md](../drafting.md#qwen38-flash-next-numbers). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Main sections: [The recommendation](#the-recommendation) · [The warm-up](#the-warm-up) · [Co-activation](#co-activation-would-knowing-which-experts-are-picked-together-put-more-of-a-reply-in-vram) · [What a reply finds when it starts](#what-a-reply-finds-in-memory-when-it-starts-and-what-could-be-put-there) · [What its start waits for](#what-a-replys-start-waits-for-and-ram-kept-through-a-read)

**Status:** research in the lab, 2026-11-26. Replay of recorded routing: counts,
no clock, no engine change. The table's first rows were run twice on the sessions held
out (`lab/qhot.py C rules 1 held`: the log byte for byte) and nothing else; what
the rig says of the recommendation is in `results/drafting.md` once it is built. Every "ms" and
"s" below is a count times a constant (8 us a pick served from VRAM, 47 from RAM, 470 for
an expert read from the SSD: `results/drafting.md`; 22 us a pick outside VRAM while a prompt
is read and 150 us an expert moved: below): computed, never measured.

**In short.** It is how many experts a written token may move, not what is counted. On
sessions held out, VRAM serves 28.6% of the written picks never waiting (a step moves
nothing there), 41.3% exact (2 moves a token) and **50.0% with 8 moves a token** under
today's rule unchanged; on the real session 16.4%, 47.5% and 57.0%. At 8 moves
the written-first rule (written uses first in a piece) adds 1.5 points and takes a third of
VRAM's share away from reading; a rule that counts written uses by kind (thinking,
answers, calls) adds 1.4. Only with its counts seeded from a warm-up of what the model
wrote in other sessions does that rule gain more: 54.6 to 56.6%, and the first reply 54.5
to 60.5% for 46.7, while a session of another kind than the warm-up loses 6 to 10 points.
The bound, a hot set chosen with hindsight for each reply, is 61.1%. Two later studies
(the last two sections): a table of which experts are picked together adds 0.3 points at 8
moves; VRAM set where a reply begins, by counts of each kind's uses, gives a reply's first
50 tokens 14 points on the real sessions and a short reply 3 to 4.

### What was replayed

```
C=<the repository>/results/cache   H=$C/qwen-hot   PYCPU=<the repository>/.venv/Scripts/python   E=the engine (8c98bf4 or later: no engine code on this branch)
$PYCPU -I lab/qhot_sessions.py serve MFLASH WARMQ $H/NAME.json NAME 120 --ctx 32768 --ram-gb 24 --no-wait 0     # a rig job: the model writes session NAME
$PYCPU -I lab/qhot_sessions.py qa $C/tasks/qwen/serve5-flash-exact.jsonl $C/tasks/qwen/dev.json high $H/qa.json
$PYCPU -I lab/qhot_sessions.py tokens MFLASH $H NAME=$H/NAME.json ... real1=RECORD.jsonl chat=$C/qwen-keep/chat.bin   # a rig job: tokens and kinds
$E run MFLASH WARMQ $H/NAME.bin --tokens 1 --ctx 16384 --ram-gb 24 --learn $H/NAME-picks.bin                      # a rig job a session
$PYCPU -I lab/qhot.py                                                    # the self-check, no data needed
$PYCPU -I lab/qhot.py $C rules [1|2] [tuning|held] [lru] | tune [1|2|3] tuning | kinds past slots | starts [nowait] | lengths    # the tables; rig jobs of 30 to 100 s, one thread
```

| session | what | tokens | read | written: thinking, answers, calls | replies | set |
|---|---|---|---|---|---|---|
| write-py | the model, asked for a small Python program with tests | 3,159 | 1,535 | 552, 9, 1,063 | 9 | tuning |
| write-web | the model, asked for a one-file web page (cut off in its second reply) | 2,797 | 1,356 | 887, 15, 539 | 2 | tuning |
| rust-read | the model, asked about `engine/src/tiers.rs` and for a change | 4,624 | 3,890 | 230, 6, 498 | 6 | tuning |
| py-fix | the model, asked about `lab/same.py` and for a change | 3,235 | 1,965 | 700, 15, 555 | 7 | tuning |
| shell-doc | the model, asked about `rig.sh` and for a change | 4,341 | 3,142 | 948, 14, 237 | 4 | tuning |
| real1 | **a real session** of Claude Code on this engine, rebuilt | 14,639 | 1,946 | 1,766, 4,444, 6,483 | 11 | held out |
| real2 | real2, one request | 1,497 | 1,390 | 19, 29, 59 | 1 | held out |
| held-read | the model, asked about `engine/src/sampling.rs` and for a test | 4,331 | 3,125 | 1,001, 6, 199 | 5 | held out |
| qa | five yardstick tasks (arithmetic, words, sorting, counting, dates) as the model answered them at effort high, as one chat without tools | 3,379 | 530 | 2,684, 165, 0 | 5 | held out |
| chat | the keep study's hand-built session (its replies are a person's) | 10,000 | 8,965 | 215, 561, 259 | 10 | held out |

- **What I chose and why.** The six sessions the model wrote went through `engine serve` as
  Claude Code talks to it: the system prompt and the three tools (Bash, Edit, Read) of a
  `--bare` session (`C/client/tune-default/001.json`), over `/v1/messages`, never waiting as
  the launcher runs it, the model file's sampling. The tools are answered from this
  repository and nothing is run or changed: Read gives a file's lines (160 at most), Edit
  says whether the old string is there, Bash answers `ls`, `cat`, `grep` from the files and
  a write with no output. One rig job of 120 s a session (load 18 s, the first prompt 15 s,
  then 60 to 85 s of replies at 22 to 27 tok/s), one more to record it: 700 to 1,600
  written tokens a session, which is all a job gives. They are short and their replies are
  short; the real session's replies are 231 to 4,096 tokens.
- **The two real sessions** are rebuilt from Claude Code's own records. Only token ids, kinds and picks were kept, in `$H`, which git
  ignores; no text of them is in the repository. The rebuild writes 12,693 and 107 tokens
  where the server's log counts 12,694 and 107; each prompt is 61 to 99 tokens longer than
  the server's (the recorded system prompt is not the one those sessions had). The first
  session used Bash 7 times and Edit twice, the second Bash once.
- **Written and read.** A token is written if it stands between the template's `<think>`
  and the turn's end; all else is read (kinds: thinking up to `</think>`, a call from
  `<tool_call>`, an answer between). Rendered as `engine/src/qwen.rs` renders a request.
- **Tuning and held out.** The constants of the rule by kind were chosen on the tuning
  sessions (`tune`). The forms were explored on write-py; before that I had looked at the
  real session and at `chat` under four rules, which is where the weight of the moves
  first showed, and the length of the warm-up was looked at on the held-out sessions. The
  order of the rows is the same on both sets.

**The replay** (`lab/qhot.py`; its self-check replays today's rule against `tiers.rs`
written out one expert at a time; `Qwen4::trade` and its call of `tiers::bulk` are the
same on main 90820ae, merged here). VRAM 2,560 experts, RAM 8,642, as the keep study; the
tiers start from the launchers' warm-up, which fixes a layer's slots (`Qwen4::open`). A
request's new tokens go in pieces of up to 1,024: in each layer `tiers::bulk` by the
piece's picks, the moves made before the layer's experts are computed where qwen4.rs
makes them before (`AGAIN`); a piece of up to 8 tokens goes as a step. A written token is
computed where the experts are, then `tiers::trades` moves up to N of its own picks by
`Recent`; the leaver is read back into RAM. Not replayed: the two prompts the server ran
again whole in the real session (the server's work has that), and never waiting's
stand-ins (the picks are exact mode's).

### VRAM's share of the written picks, by rule and session

```
$PYCPU -I lab/qhot.py $C rules tuning          $PYCPU -I lab/qhot.py $C rules 1 held          $PYCPU -I lab/qhot.py $C rules 2 held
```

| | write-py | write-web | rust-read | py-fix | shell-doc | **tuning** | real1 | real2 | held-read | qa | chat | **held out** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| today, never waiting: a piece by its picks, a step moves nothing | 30.8 | 21.1 | 31.8 | 34.9 | 35.6 | **30.8** | 16.4 | 26.7 | 29.1 | 41.4 | 29.3 | **28.6** |
| today, exact: the same, 2 moves a token by recent uses | 43.6 | 38.7 | 37.8 | 44.7 | 45.5 | **42.1** | 47.5 | 31.1 | 38.0 | 56.4 | 33.4 | **41.3** |
| today's rule, 4 moves a token | 48.9 | 45.6 | 41.6 | 48.1 | 49.4 | 46.7 | 52.9 | 34.8 | 42.4 | 61.5 | 36.3 | 45.6 |
| **today's rule, 8 moves a token (recommended)** | 53.5 | 52.8 | 45.6 | 51.1 | 52.4 | **51.1** | 57.0 | 39.9 | 46.7 | 65.3 | 41.0 | **50.0** |
| written first: written uses first in a piece, never fading; 2 moves | 47.6 | 43.5 | 50.4 | 51.0 | 43.6 | 47.2 | 50.0 | 31.1 | 42.2 | 53.6 | 41.4 | 43.7 |
| written first, 8 moves | 54.5 | 53.5 | 52.2 | 53.5 | 52.6 | 53.3 | 57.0 | 39.9 | 49.5 | 63.6 | 47.8 | 51.5 |
| by kind, no moves: VRAM set where the kind changes | 41.8 | 31.3 | 49.9 | 49.9 | 31.2 | 40.8 | 34.0 | 35.2 | 33.5 | 34.0 | 39.0 | 35.1 |
| by kind, 2 moves | 49.7 | 44.1 | 51.7 | 52.5 | 45.0 | 48.6 | 51.3 | 37.4 | 43.3 | 52.5 | 42.5 | 45.4 |
| by kind, 8 moves | 55.7 | 53.7 | 54.0 | 56.1 | 52.6 | 54.4 | 56.7 | 41.6 | 49.6 | 60.5 | 48.4 | 51.4 |
| by kind, at most 512 experts set at once, 8 moves | 55.1 | 53.7 | 52.3 | 55.5 | 52.6 | 53.8 | 56.8 | 40.2 | 48.0 | 62.2 | 46.9 | 50.8 |
| by kind, 8 moves, seeded from what the tuning sessions wrote (`starts`) | | | | | | | 56.7 | 57.2 | 51.3 | 55.6 | 52.2 | 54.6 |
| the same, 1,000 tokens of it (`lengths`) | | | | | | | 57.1 | 60.5 | 52.6 | 59.6 | 53.2 | 56.6 |
| **bound: the hot set chosen with hindsight for each reply** | 61.7 | 50.4 | 62.8 | 61.7 | 58.1 | **58.9** | 54.9 | 64.3 | 54.6 | 67.6 | 64.0 | **61.1** |
| **bound: chosen once for the session** | 50.6 | 48.4 | 56.2 | 55.0 | 49.9 | **52.0** | 46.3 | 64.3 | 47.4 | 53.1 | 48.1 | **51.8** |

The means of the other counts (tuning; held out). RAM by the rule about to be the
engine's (uses fading in 400 tokens against the time unused):

| | each reply's first 50 tokens, % | the read tokens' picks, % | experts read from the SSD a written token | computed ms a written token, exact | experts set at once a reply (of those RAM lacked) | computed s of a held-out session: read, written, set |
|---|---|---|---|---|---|---|
| today, never waiting | 32.5; 34.0 | 52.3; 56.2 | 29.6; 33.4 | (17.2 never waiting, from the share) | | 15.3, 111.0, 0 |
| today, exact (2 moves) | 37.6; 37.0 | 52.3; 56.3 | 29.2; 32.7 | 27.33; 28.96 | | 15.3, 91.8, 0 |
| today's rule, 4 moves | 40.7; 39.0 | 52.2; 56.4 | 29.3; 32.6 | 26.79; 28.41 | | 15.3, 89.0, 0 |
| **today's rule, 8 moves** | **44.2; 42.0** | 52.2; 56.5 | 29.4; 32.5 | **26.65; 28.12** (13.2 + 1.2 never waiting) | | **15.3, 88.1, 0** |
| written first, 2 moves | 45.6; 36.1 | 41.4; 37.0 | 29.5; 32.5 | 26.48; 28.44 | | 23.5, 90.4, 0 |
| written first, 8 moves | 48.8; 41.2 | 41.6; 37.2 | 29.8; 32.4 | 26.38; 27.81 | | 23.2, 88.1, 0 |
| by kind, no moves | 46.2; 39.7 | 52.2; 56.4 | 29.0; 32.7 | | 1,352 (104); 2,015 (288) | 15.3, 100.4, 3.3 |
| by kind, 2 moves | 47.5; 41.4 | 52.2; 56.4 | 28.8; 32.4 | 25.93; 28.06 | 1,193 (105); 1,850 (351) | 15.3, 89.5, 3.5 |
| by kind, 8 moves | 50.0; 44.4 | 52.2; 56.5 | 28.5; 32.2 | 25.51; 27.57 | 1,067 (118); 1,720 (414) | 15.3, 86.7, 3.7 |
| by kind, at most 512 set at once, 8 moves | 48.6; 43.8 | 52.2; 56.5 | 28.5; 32.5 | 25.63; 27.79 | 734 (65); 846 (195) | 15.3, 86.9, 1.7 |
| bound for each reply (once for the session) | 63.0 (53.2); 57.3 (47.0) | | | | | |

- **The moves are the lever.** Under today's rule the tuning sessions give 30.8, 38.2, 42.1,
  46.7, 51.1, 54.5% at 0, 1, 2, 4, 8, 16 moves a token and the held-out ones 28.6, 41.3,
  45.6, 50.0 at 0, 2, 4, 8: every held-out session gains 7.6 to 9.5 points from 2 to 8 (the
  tuning ones 6.4 to 14.1), and 12 to 41 from none to 8. The launchers run never waiting, where a step moved nothing: VRAM served
  16.4% of what was written, a hot set left by a tool result of 20 to 200 tokens and never
  corrected through replies of 231 to 4,096.
- **What is counted hardly matters once the moves are there.** At 8 moves the written-first rule
  and the rule by kind are 1.5 and 1.4 points above today's on held-out sessions (2.2 and
  3.3 on tuning), and every score tried for a step is within half a point (below).
- **The first 50 tokens of a reply stay the slowest**: 42.0% at 8 moves (37.0 at 2); by kind
  44.4, the bound 57.3.
- **Reads from the SSD do not move** (32.2 to 33.4 a token on held-out, whatever VRAM
  does): as the keep study found, the moves change who computes, not what is read.
- **The bound** is 11 points above the recommended row. A dynamic rule can pass the bound
  chosen once for the session (57.0 for 46.3 on the real session).

### The recommendation

**Build this (two lines of `engine/src/qwen4.rs`, nothing else):**

1. **A step moves experts when never waiting too.** In `Qwen4::trade` the early return is
   `if self.still || self.moves == 0 || self.no_wait`: drop `|| self.no_wait`. What is
   counted (`Recent`, every token's picks, fading to half in 32 tokens), which experts may
   come (the token's own picks that RAM holds), which leaves (its layer's VRAM expert used
   least lately, if the lead is more than 2 uses), and the read-back of the leaver stay.
2. **`MOVES = 8`** (it is 2; 8 is what the hand-off's memory holds, `MOVED`). `--moves N`
   stays the switch.

A piece trades as today (`tiers::bulk` by its own picks): nothing is taken from reading.
No new state, no new constant: 8 was the best of 0, 1, 2, 4, 8, 16 on the tuning sessions
by the computed seconds with a move counted in full (241.1, 231.8, 227.7, 224.0, **222.9**,
225.4 s for the five sessions; at 16 a token makes 14.7 moves and they cost more than they
serve).

**What it gains** (held-out means; the real session in brackets):

| | VRAM's share of the written picks | computed ms of a written token's experts |
|---|---|---|
| never waiting, today | 28.6% (16.4) | 17.2 (19.5) |
| never waiting, 8 moves | 50.0% (57.0) | 13.2 (11.9), and up to 1.2 for the moves |
| exact, today | 41.3% (47.5) | 28.96 (25.71), of which 32.7 reads at 0.47 |
| exact, 8 moves | 50.0% (57.0) | 28.12 (24.54), the same reads |

Never waiting that is 2.8 to 4.0 ms of a token (6.4 to 7.6 on the real session, which ran
at 37 to 45 ms a token), exact 0.8 with the moves counted in full (1.2 on the real session)
and 1.7 if they hide behind the output. A move is 0.15 ms of the CPU (qwen4.rs) made while the GPU computes the
output (1.3 ms), so eight may cost a token little; the computed figures charge them whole.
Each move also reads the leaver back from the SSD without waiting: 8 reads a token beside
the 32 an exact token waits for, and never waiting the drive is idle. **Not known from a
replay:** what the moves do to never waiting's output (the leaver is out of memory until
its read-back lands; the mode's own check, `run --save` then `--follow`, says), and
whether 8 moves and their read-backs fit behind the output on the rig. The engine's runs
measured 0 to 4 moves on replies that continue their prompt, where VRAM already served
63%: no gain there is what this replay would predict.

**The second step, if the first tokens of a reply are wanted faster: the rule by kind,
seeded.** Not recommended before the first is measured; it is cost-neutral in computed
time and it can lose. As replayed (`Rule(kind=True, hp=1000, hs=100, g=2.0, lend=True)`):

- **Counted**, for every expert, four numbers: `short`, its uses by written tokens, each 1,
  fading to half in 100 written tokens; and `kind[k]` for k = thinking, answers, calls,
  its uses by written tokens of that kind, fading to half in 1,000 tokens of that kind.
  Read tokens count nowhere. The kind is the server's reader's state: thinking from the
  reply's start to `</think>`, a call from `<tool_call>`, an answer between.
- **Score** while kind k is written: `short + 0.2 * kind[k]` (0.2 = g * 100 / 1,000 with
  g = 2: the two counts as rates, the kind's weighted twice).
- **A step** moves up to 8 of the token's picks by that score in place of `Recent`: same
  candidates, same victim rule, lead 2.
- **A piece** trades by its own picks as today.
- **VRAM is set at once** when a reply begins (kind thinking; after the request's last
  piece), when `<tool_call>` is about to be written, and when 8 tokens of an answer are
  written: in every layer, the experts outside VRAM in order of score trade with those
  inside in reverse order while the lead is more than 2 (`tiers::bulk` on the score). The
  leavers are read back, not waited for. A cap of 512 experts, the largest leads first,
  halves the setting for 0.6 points.
- **Seeded** from the warm-up: `kind[k]` starts as the warm-up's picks by its tokens of kind
  k, times min(1, 1,443 / their number) (1,443 = 1,000 / ln 2, what the count's memory
  holds). **The engine cannot do that today**: `tiers::Trace` holds picks only and
  `Qwen4::open` uses the warm-up for `plan` alone. It would need the kind of every warm-up
  token (a file of one byte a token beside WARM.bin, as `lab/qhot.py warm` writes) and
  the three counts filled from it at `open`.
- **Constants**, on the tuning sessions at 8 moves (`tune 3`): share and setting rise
  together, the computed seconds stay within 1.2% (222.5 to 225.2 s), so the choice is the
  middle of each range: g 0.5, 1, 2, 4, 8: 53.4, 53.8, **54.4**, 55.1, 55.7%; the kind's
  half-life 250, 500, 1,000, 2,000, never: 56.0, 55.1, **54.4**, 53.9, 53.0; the written
  uses' 32, 50, 100, 200: 53.9, 54.3, **54.4**, 54.0.
- **What it gains** on held-out sessions at 8 moves: unseeded 51.4% for today's 50.0 (first
  50 tokens 44.4 for 42.0); seeded from 1,000 written tokens 56.6 (the first reply 60.5 for
  46.7). It sets 850 to 1,700 experts a reply (150 us each, 470 more for the 200 to 400
  RAM lacks): 1.7 to 3.7 s of a session whose written tokens it shortens by 1.2 to 1.4 s.
  Without moves at all it serves 35.1% unseeded and 41.9% seeded where today's serves 28.6.
- **Where it loses**: the Q&A session (60.5 for 65.3 unseeded; 55.6 to 59.6 seeded), whose
  five replies think about five different things: counts of earlier thinking displace
  what the last tokens used.

### The size of the hot set (afterwards)

```
$PYCPU -I lab/qhot.py $C sizes held          # a rig job of 100 s, one thread
```

Today's rule, the sessions held out, VRAM's share of the written picks (and of each
reply's first 50 tokens) by how many experts VRAM holds:

| experts in VRAM | a step moves nothing | 8 moves a token |
|---|---|---|
| 2,560 (the replay's; the engine holds 2,680) | 28.6% (34.0) | 50.0% (42.0) |
| 3,072: 1.4 GB more | 32.1% (37.6) | 53.7% (45.6) |
| 3,328: 2.1 GB more | 33.7% (39.3) | 55.4% (47.2) |
| 4,096: 4.2 GB more | 38.4% (43.9) | 60.1% (51.7) |

Room freed in VRAM is a weak lever beside the moves: 512 experts more are 3.7 points,
about 0.7 ms of a token at 39 us a pick moved from the CPU; the moves are 21 points at
any size. Real1: 57.0, 61.0, 62.7, 67.3% at 8 moves.

### What the kinds share, and what the past knows

```
$PYCPU -I lab/qhot.py $C kinds past slots
```

The hot set chosen with hindsight for a session's tokens of one kind (rows) serves this
share of the picks of its tokens of another (columns), mean of the ten sessions:

| chosen for | read | thinking | answers | calls | all written | first 50 of replies |
|---|---|---|---|---|---|---|
| what is read | 44.5 | 16.7 | 18.5 | 23.2 | 19.8 | 18.6 |
| thinking | 16.7 | 59.9 | 28.5 | 24.2 | 42.9 | 51.0 |
| answers | 15.9 | 27.2 | 61.3 | 28.6 | 36.9 | 22.0 |
| calls | 19.6 | 24.9 | 31.0 | 60.4 | 39.0 | 36.6 |
| all written | 19.5 | 49.9 | 43.7 | 45.5 | 51.9 | 48.6 |
| the article (the launchers' warm-up) | 14.9 | 8.3 | 9.4 | 10.4 | 9.2 | 9.1 |

- **What the model reads and what it writes use different experts**: the best hot set for
  the read tokens serves 19.8% of the written picks, the best for the written 51.9%.
- **So do the kinds of what it writes**: a set for thinking serves 60% of thinking and 24
  to 29% of calls and answers. On the real session 57.1 against 17.0 and 22.2.
- **Thinking carries over between coding sessions, the rest less**: the set chosen on what
  the other tuning sessions wrote, by kind, serves a session's thinking at 51.6% (tuning),
  50.0 (the real session), 39.2 (held-read), 44.7 (chat) and 12.6 (qa); its calls at 46.0,
  29.6, 57.5, 46.0; one set for all written tokens serves 40.9% (tuning) and 31.6
  (held out: 24.5, 46.9, 37.5, 14.6, 34.3).

**Why the bound is out of reach.** Of the picks of every reply but a session's first, the
share a hot set serves that was chosen on:

| | the reply itself (the bound) | the reply before | all written before | all written before, a set for each kind | the reply's own first 50 tokens |
|---|---|---|---|---|---|
| the five tuning sessions | 49.1 to 62.2 | 27.9 to 50.5 | 28.7 to 50.9 | 34.3 to 56.7 | 37.8 to 54.0 |
| real1 | 54.1 | 35.9 | 39.9 | 42.9 | 25.0 |
| held-read | 53.6 | 33.2 | 32.1 | 37.8 | 39.4 |
| qa | 69.1 | 32.5 | 37.2 | 37.5 | 53.2 |
| chat | 63.6 | 33.0 | 37.6 | 45.6 | 53.8 |

The past, used as well as hindsight allows, serves 34 to 57%; the reply itself 49 to 69.
The 5 to 32 points between are experts this reply uses and no earlier one did as much:
only moves made while it is written reach them, and they come after the picks they would
have served. On the real session a reply's first 50 tokens say little about the rest
(25.0%): the reply thinks, then writes code.

**A layer's slots** need not follow what is written: the two bounds with the article's
slots (34 to 69 a layer) are 61.1 and 51.8% on held-out sessions, with 54 in every layer
61.7 and 52.5, with the slots what the tuning sessions wrote would give 61.1 and 52.1.

### The warm-up

```
$PYCPU -I lab/qhot.py $C warm $H/warm-written.bin 100000        # 6,268 written tokens of the five tuning sessions, runs of 50 by turns; and warm-written-kinds.bin
$PYCPU -I lab/qhot.py $C warm $H/warm-written-1000.bin 1000     # the first 200 of each: thinking 459, answers 39, calls 502
$PYCPU -I lab/qhot.py $C starts        $PYCPU -I lab/qhot.py $C lengths        $PYCPU -I lab/qhot.py $C starts nowait
```

Both candidates are in `results/cache/qwen-hot/`, in the format the
engine reads (`lab/qkeep.py`'s `write`), each with a `-kinds.bin` of one byte a token.
Held-out sessions, 8 moves a token, VRAM's share of the written picks over the first
reply, the first three, the session:

| start | rule | real1 | real2 | held-read | qa | chat | **mean: first reply, first three, session** |
|---|---|---|---|---|---|---|---|
| the article (the launchers') | today's | 62.7 | 39.9 | 38.0 | 55.4 | 35.2 | **46.2, 50.4, 50.0** |
| what the tuning sessions wrote, 6,268 tokens | today's | 62.2 | 40.4 | 38.3 | 55.6 | 36.8 | 46.7, 50.6, 50.3 |
| the article | by kind, seeded from it | 56.9 | 18.6 | 21.2 | 45.9 | 17.3 | 32.0, 36.6, 39.8 |
| what the tuning sessions wrote | by kind, not seeded | 61.1 | 42.2 | 40.2 | 55.9 | 37.2 | 47.3, 51.3, 51.7 |
| the same | **by kind, seeded** | 61.6 | 57.2 | 57.6 | 41.0 | 55.4 | **54.5, 55.4, 54.6** |
| the same, its kinds not told | by kind, seeded | 59.9 | 51.3 | 53.5 | 45.0 | 50.3 | 52.0, 52.4, 51.9 |
| what the two write sessions wrote, 3,065 | by kind, seeded | 61.6 | 56.2 | 52.5 | 40.4 | 47.7 | 51.7, 53.9, 53.5 |
| what the three read sessions wrote, 3,203 | by kind, seeded | 61.5 | 54.8 | 58.9 | 40.8 | 58.1 | 54.8, 55.4, 54.4 |

(the columns of the sessions are the first reply.)

- **Under today's rule, also with 8 moves, the warm-up file does not matter**: half a point
  (46.2 to 46.7 over the first reply). The first prompt's pieces set VRAM by their own
  picks, whatever it held. A file of written text is worth making only with a rule that
  keeps counts from it.
- **Seeded, the first reply of a coding session gains 17 to 19 points** (real2, held-read,
  chat: 40.4, 38.3, 36.8 to 57.2, 57.6, 55.4), the real session nothing (its first reply
  is 4,096 tokens: the moves do it), and **the Q&A session loses 14.6** (55.6 to 41.0): a
  warm-up made of coding sessions does not serve another kind of session, it harms it.
  Seeded with the article the same rule loses 14 points everywhere.
- **How many written tokens**: seeded with 250, 500, 1,000, 2,000, 3,934, 6,268 tokens (equal
  parts of the five sessions from their starts) the first reply is served 57.6, 60.0,
  **60.5**, 58.7, 55.2, 54.5% and the session 54.6, 55.9, **56.6**, 56.1, 54.7, 54.6. 500 to
  1,000 are enough, and more is not better: a short file is a weak seed (its counts are
  small), which the Q&A session shows (its first reply 53.1, 52.4, 51.4, 45.5, 41.2, 41.0).
  This choice was looked at on the held-out sessions.
- **Never waiting without moves** (`starts nowait`): today's rule 22.5% over the first reply
  and 28.6 over the session; by kind unseeded 29.7 and 35.1; seeded with the 6,268 tokens
  40.5 and 41.9 (the Q&A session 9.4 and 29.9).

### What reading costs

The CPU's part of a read token is what its picks outside VRAM cost: in the four recordings
whose logs I kept (`$H/rec-*.log`: prompts at 106 to 125 tok/s) the engine's own clock
gives 5.0, 5.6, 6.1 and 4.5 ms of CPU experts a token with 52.1, 45.7, 46.5 and 57.8% of
the picks in VRAM: 21.7, 21.5, 23.8, 22.2 us a pick outside it. Hence 22 us.

| | VRAM's share of the read tokens' picks, tuning; held out | computed s of reading: the five tuning sessions; a held-out session |
|---|---|---|
| today's rule, any moves; by kind (a piece trades as today) | 52.2; 56.5 | 58.8; 15.3 |
| written first, a written use worth 8 of a piece's picks, fading in 2,000 (`tune 1`) | 47.7 | 65.5 |
| written first: written uses first, never fading | 41.5; 37.1 | 76.8; 23.5 |
| a piece trades nothing (`tune 1`) | 19.2 | 101.5 |

Protecting written experts from a piece buys 2 points of the written picks at 8 moves
(53.3 for 51.1 on tuning) and costs reading 31%: 18 s more read for 1.6 s less written on
the tuning sessions, 7.9 s for none on a held-out one. That is why the recommended piece
is today's, and why the rule by kind lets a piece take VRAM and sets it again for the
reply (with its sets at a change of kind 1,067 to 1,720 experts a reply, 118 to 414 of
them not in RAM).

### Tried, and no better

| idea (tuning sessions unless said) | VRAM's share of the written picks, % (today's rule at 8 moves: 51.1) |
|---|---|
| a step's lead 0.5 or 1 instead of 2 | 51.1, 51.1 |
| a read token's picks not counted in a step's `Recent` | 51.2 |
| a step by written uses alone, fading in 32 or 100 tokens | 51.4, 51.6 |
| a step by the keep study's worth (count against time unused) | 51.5: better for RAM, no better for VRAM |
| by kind without setting VRAM at once (the score alone) | 51.7 |
| one kind: every written token counted alike, VRAM set as a reply begins | 52.2 |
| setting at most 32, 128, 512 experts at once (all: 54.4) | 52.0, 52.6, 53.8 |
| written first, lent VRAM while a piece is read | 51.8, and 1,006 experts set a reply |
| 16 moves a token | 54.5, and 225.4 computed s for 222.9 |
| the written-first rule on the real session | each reply's first 50 tokens 23.3% for today's 36.2 at 2 moves: counts of all that was written are mostly code, and a reply begins with thinking |
| slots a layer by what is written | the bounds move by 0.0 to 0.7 points |
| a warm-up of written text under today's rule | 0.3 points |

### A finding on the side: RAM's rule in sessions

The main tables keep RAM by the rule the keep study recommends, as planned. For
the written tokens of sessions it reads as much as today's rule (`rules 1 held lru`,
`rules 1 tuning lru`; today's VRAM rule, 2 moves): tuning 29.2 a token for 29.4 (by
session 29.6, 27.1, 38.2, 24.7, 26.3 for 30.3, 25.1, 39.2, 26.8, 25.6), held out 32.7 for
30.8 (27.7, 47.6, 30.3, 21.9, 36.0 for 29.4, 37.7, 29.9, 21.1, 36.1). The real session
gains 6%; the session of one short reply after one prompt loses 26%, the case the keep
study warned of. The 14% it measured were on texts read and then written on as one kind. Main (90820ae,
merged here) has since built that rule with its counts starting with the text, not with
the warm-up (`lab/qkeep.py`'s `Store`): these replays use the lab's `Faded`, which starts
them with the warm-up, so the one-reply case may read better in the engine than here.

### What is not done

- Nothing is built or measured on the rig: every number is a replay's count, and the
  cost of a move and of setting VRAM (150 us an expert) is the engine's figure for a step,
  not a measurement of eight a token or of hundreds at once.
- Never waiting is replayed with exact mode's picks; what moves do to its stand-ins and
  its output is not known.
- Six sessions written by the model in one rig job each, with short replies; one real
  session of length. The tools were answered from files, not run, so no session holds a
  failing test and its repair. `answers` is 59 tokens in all the tuning sessions: that
  count of the rule by kind is untested there.
- The rule by kind's guard against a session of another kind (skip the setting when what
  it set last was little used) is an idea, not replayed. Nor is seeding with less weight.
- The prompts the server runs again whole are not replayed: there a piece is the model's
  own earlier text, which sets VRAM well for the reply (the server removes them since).
- The literature's rules (`docs/prior-art.md`) were read as search summaries, not papers.

### Co-activation: would knowing which experts are picked together put more of a reply in VRAM?

**Status:** research in the lab, 2026-11-26, after other developers suggested
expert co-activation profiling. Replay of the routing recorded for this study and for the
keep study: counts, no clock, no engine change, no model. Not repeated.
One job was stopped for a test by hand: the five tuning sessions were not
replayed row by row with `rules`, and their column below is the mean each `tune` command
printed.

**In short.** Co-activation is there, and it is strongest where VRAM cannot use it. Within a
token, the layer before's picks and the rule's own count name 45% of a layer's ten picks
among its ten likeliest experts where the count names 27%; from one token to the next the
gain is 27 to 35%. Of the picks VRAM lacks at a written token, 10 to 21% are among their
layer's ten likeliest outside VRAM by co-activation and not by the count. But an expert
moved into VRAM serves from the next token on, and what it is worth is how often the next
hundred tokens pick it, which co-activation knows little better than the count does. With
the table's votes added to the count, VRAM serves **57.3% of real1's written
picks for today's 57.0** (the replies' first 600 tokens 54.3 for 53.9, the rest 60.0 for
59.7); over eight recordings never counted in a table +0.3 points, between -0.5 and +0.7;
a table counted on the session itself with hindsight, which no engine can have, +0.4. The
rule that knows the next 128 tokens serves 67.3% with the same 8 moves. **Not worth
building**: 0.15 ms of a token.

```
C=<the repository>/results/cache   PYCPU=<the repository>/.venv/Scripts/python   OPENBLAS_NUM_THREADS=1 (one thread; in rig.sh where a command takes over a minute)
$PYCPU -I lab/qcoact.py                                  # the self-check, no data needed
$PYCPU -I lab/qcoact.py $C same                          # 8 s: this study's fourth row on the sessions held out, to the digit
$PYCPU -I lab/qcoact.py $C pairs tune                    # 45 s; then `pairs` (50 s): what co-activation says of a layer's picks
$PYCPU -I lab/qcoact.py $C misses                        # 55 s: which of VRAM's misses it names; `misses 32` with a table of the next 32 tokens
$PYCPU -I lab/qcoact.py $C tune ahead1|ahead32|ahead128|ahead512|raise32|more|raisemore|self|online|any|reads|slow|future|future16   # the constants, on the tuning sessions; 30 to 170 s each
$PYCPU -I lab/qcoact.py $C rules study,today,raise,ahead real1 real2 held-read qa chat python prose reply     # 70 s; rows own,future,future16,hindsight,ahead16: 75 s; next,online,self,slow,both: 160 s
```

**What was replayed.**

- **This study's replay**, with two hooks added to `lab/qhot.py` that change nothing by
  default: `same` gives 57.04, 39.90, 46.71, 65.34 and 40.97% for the five sessions held
  out under "today's rule, 8 moves a token", the log of record to the digit.
- **The engine's rule as it is now** (main 5b92f35) is that row with two things built since:
  a piece ranks what was written first (the row "written first": `standing`) and a piece of
  fewer than 256 tokens trades nothing (`TRADES`). A step moves 8 experts a token never
  waiting, each in VRAM from the next token on. That is "today" below. VRAM 2,560 experts,
  RAM 8,642 by the keep study's rule, as in the tables above.
- **The recordings**: this study's ten sessions, and the keep study's six texts taken as
  sessions of one prompt (a text's first 1,000 tokens; `reply`: its own 1,354) and one reply.
- **A table** is counted on other recordings than the one replayed: the five tuning
  sessions and the keep study's three tuning texts (wiki, rust, doc), 30,306 tokens; for one
  of those eight, the other seven. Eight recordings are never in a table: real1 and real2
  sessions, held-read, qa, chat, and the texts python, prose and reply. Every constant was
  chosen on the five tuning sessions.
- **What a table holds**: for every expert a of a layer and every expert b of the same
  layer, how much more often b is picked by the next token after a token that picked a than
  b is picked at all, P(b | a) - P(b), a's row shrunk toward P(b) by 5 uses; or the mean of
  that over the next 32 tokens. 48 layers of 512 by 512 numbers. A second table, for the
  measurement only: b of the next layer, by the same token.
- **A token's votes**: the sum of the rows of its ten picks in each layer.

#### 1. Co-activation as it is

```
$PYCPU -I lab/qcoact.py $C pairs tune          $PYCPU -I lab/qcoact.py $C pairs
```

The share of a layer's ten picks that are among the layer's first 10 experts by a score,
and among its first 53 (a layer's slots in VRAM); written tokens, layers 1 to 47, up to
2,000 tokens a recording. By chance 2% and 10%. The count is the rule's own: an expert's
uses fading to half in 32 tokens, as it stands before the token. The two weights (16 and
16) were chosen on the tuning sessions.

| first 10; first 53, % | real1 | real2 | held-read | qa | chat | python | prose | reply | mean |
|---|---|---|---|---|---|---|---|---|---|
| how often the expert is picked in other recordings | 5.8; 27.1 | 5.7; 28.6 | 7.0; 26.7 | 5.1; 18.1 | 5.9; 24.6 | 14.6; 45.3 | 1.6; 8.8 | 13.8; 37.6 | 7.4; 27.1 |
| the rule's count | 28.5; 65.5 | 23.0; 58.8 | 22.0; 58.3 | 33.1; 71.5 | 20.0; 56.4 | 31.4; 70.6 | 33.2; 66.5 | 28.1; 64.8 | 27.4; 64.1 |
| the votes of the token before, alone | 27.5; 60.2 | 32.0; 67.5 | 30.5; 67.4 | 21.6; 51.3 | 29.1; 66.6 | 34.6; 71.0 | 23.2; 55.2 | 30.1; 63.2 | 28.6; 62.8 |
| the votes of the layer before, same token, alone | 35.8; 73.4 | 46.5; 84.6 | 44.0; 82.1 | 28.0; 61.7 | 43.6; 82.8 | 45.0; 83.5 | 25.6; 59.3 | 40.4; 76.5 | 38.6; 75.5 |
| the count and the token before | 34.1; 70.6 | 34.4; 73.2 | 33.1; 72.9 | 34.6; 70.8 | 31.0; 71.3 | 38.1; 77.2 | 38.3; 72.6 | 34.8; 71.1 | 34.8; 72.5 |
| the count and the layer before | 42.8; 81.3 | 48.7; 86.8 | 46.5; 85.5 | 40.8; 78.4 | 45.2; 85.1 | 47.6; 86.8 | 42.2; 79.6 | 44.6; 82.0 | 44.8; 83.2 |
| the count and both | 42.7; 81.2 | 48.5; 87.2 | 46.4; 86.0 | 39.5; 77.4 | 45.1; 85.5 | 47.2; 86.8 | 42.5; 80.7 | 44.2; 82.1 | 44.5; 83.4 |

- **Within a token, across layers: yes, and far beyond frequency.** A layer's picks follow
  the layer before's: its votes alone name 39% of the ten in the first 10 where frequency
  names 7%, and with the count 45% for the count's 27% (83% for 64% in the first 53). No
  move can use it: a layer follows the layer before within the same token, and a move
  serves from the next token on. What reads ahead from the SSD within a token already has
  a better predictor, the next layer's own router (`docs/prior-art.md`: right at 90% and
  more one layer ahead in the literature).
- **Across tokens: yes, beyond recency.** The token before's picks add 7 points in the first
  10 and 8 in the first 53 to the count (the Q&A session, whose kind no recording of the
  pool has: 1.5 and -0.7). On real2, the read session, the chat and
  the Python file the votes alone, from a table of other recordings, name more of the next
  token's picks than the session's own count does.
- **A table over all 48 layers of the token before** is no better on balance than the
  same layer's (four layers of real1, in an exploration that is not in the
  script: the first 53 with the count 69.7, 69.8, 75.0, 75.7% for the same layer's 65.4,
  69.9, 74.5, 78.2). The replays use the same layer's.

```
$PYCPU -I lab/qcoact.py $C misses
```

Today's rule replayed, and looked at behind every written token (real1:
every fourth): of the next token's picks that VRAM lacks, the share among their layer's
first 10 experts outside VRAM by a score (a layer has 459 outside on average); a table of
the next token.

| | real1 | real2 | held-read | qa | chat | python | prose | reply |
|---|---|---|---|---|---|---|---|---|
| picks a token that VRAM lacks | 208 | 291 | 248 | 184 | 260 | 168 | 195 | 204 |
| named by the rule's count, % | 19.8 | 18.7 | 18.6 | 22.3 | 18.5 | 20.8 | 21.1 | 20.1 |
| by co-activation's votes | 23.1 | 31.6 | 31.0 | 16.2 | 30.4 | 27.1 | 21.5 | 23.9 |
| **by the votes and not by the count** | **14.1** | **20.5** | **20.7** | **9.9** | **20.4** | **16.2** | **13.5** | **14.3** |
| by count and votes together, the same ten | 23.9 | 24.7 | 24.9 | 24.8 | 23.7 | 25.7 | 25.7 | 24.5 |
| the layer's one first by the count; by count and votes | 3.4; 4.4 | 3.4; 4.9 | 3.1; 4.5 | 3.7; 4.2 | 2.8; 3.9 | 3.7; 4.9 | 3.9; 5.0 | 3.6; 4.6 |

So 10 to 21% of a reply's VRAM misses are predictable from co-activation and not from the
rule's counts, when ten experts a layer may be named; the count names 19 to 22%. Named
one a layer, which is nearer to what 8 moves a token can act on, the count with the votes
names 4 to 5% of the misses where the count names 3 to 4%.

#### 2. Rules an engine could run with it

The engine's limits throughout: the same VRAM, 8 moves a written token, a move in VRAM
from the next token on, nothing known of the future, a move only of an expert RAM holds.

- **The partners' worth raised**: behind every token, read or written, each pick adds its
  row of the table to the votes; a step trades by count + 3 * votes among the token's own
  picks, as today. The votes are the last token's (fading to half in a token); votes that
  fade as the count does gain the same.
- **Partners moved in ahead**: the same score, and a step may move any expert RAM holds,
  picked by this token or not.
- **Variants**: a table of the next token alone; 16 partners an expert kept and the rest
  dropped; no table from elsewhere, the session's own tokens counted as they pass.
- **For comparison**: a table counted on the session itself, all of it, with hindsight; no
  table but a second count of the expert's own (its written uses fading to half in 400
  tokens, a tenth of its weight beside the first); the rule that knows the future (a step
  trades by how often the next 128 written tokens pick each expert, any expert of the
  model); this study's bound (a hot set chosen with hindsight for each reply, no limit on
  moves).

VRAM's share of the written picks, %. The generated sessions' column is the mean of the
five tuning sessions, on which the constants were chosen, each with the table of the
others (`tune`).

| rule | real1 | real2 | generated, tuning | held-read | qa | chat | python | prose | reply | mean of the eight never counted |
|---|---|---|---|---|---|---|---|---|---|---|
| this study's "today's rule, 8 moves" | 57.0 | 39.9 | 51.1 | 46.7 | 65.3 | 41.0 | 65.5 | 60.0 | 57.9 | 54.2 |
| **the engine today** | **57.0** | **39.9** | **52.6** | **48.9** | **62.1** | **46.4** | **65.5** | **60.0** | **57.9** | **54.7** |
| **co-activation: the partners' worth raised** | **57.3** | **40.4** | **53.4** | **49.3** | **61.6** | **47.0** | **66.2** | **60.1** | **58.5** | **55.1** |
| co-activation: partners moved in ahead | 57.1 | 40.2 | 53.2 | 49.0 | 61.5 | 46.5 | 66.1 | 59.7 | 58.4 | 54.8 |
| the same, 16 partners an expert | 57.1 | 40.7 | | 49.0 | 61.7 | 46.3 | 65.9 | 59.4 | 58.1 | 54.8 |
| moved in ahead by a table of the next token alone | 57.1 | 40.0 | 52.9 | 49.1 | 62.1 | 46.4 | 65.9 | 60.0 | 58.2 | 54.9 |
| the same, counted in the session as it passes | 57.1 | 39.4 | 52.7 | 48.9 | 61.7 | 46.1 | 65.5 | 59.8 | 57.7 | 54.5 |
| a table of the session itself, with hindsight | 56.9 | 41.3 | 54.6 | 50.4 | 61.2 | 47.4 | 64.7 | 60.3 | 58.4 | 55.1 |
| no table: a second, slower count of the expert's own | 57.3 | 39.9 | 53.0 | 48.9 | 62.1 | 46.7 | 66.0 | 61.4 | 58.7 | 55.1 |
| the partners' worth raised and the second count | 57.8 | 40.3 | 53.7 | 49.4 | 62.1 | 47.3 | 66.6 | 61.6 | 59.1 | 55.5 |
| knows the next 128 tokens, moves only the token's own picks | 67.0 | 45.5 | | 59.1 | 69.5 | 55.1 | 73.4 | 70.3 | 68.3 | 63.5 |
| **knows the next 128 tokens, any expert, 8 moves** | **67.3** | **45.4** | **63.0** | **59.3** | **70.6** | **55.6** | **72.8** | **70.5** | **67.9** | **63.7** |
| the same, 16 moves | 66.7 | 54.8 | 64.2 | 61.3 | 72.1 | 61.6 | 71.3 | 68.3 | 65.1 | 65.2 |
| a hot set chosen with hindsight for each reply | 54.9 | 64.3 | 58.9 | 54.6 | 67.6 | 64.0 | 62.6 | 58.5 | 56.8 | 60.4 |

A reply's first 600 tokens apart from the rest, where a recording has both (real1:
5,961 written tokens in its eleven replies' starts, 6,732 after; the texts:
600 and 3,400, `reply` 600 and 600):

| first 600 tokens of a reply; the rest, % | real1 | held-read | qa | python | prose | reply |
|---|---|---|---|---|---|---|
| the engine today | 53.9; 59.7 | 50.0; 45.3 | 62.4; 54.2 | 59.1; 66.6 | 60.8; 59.9 | 60.6; 55.1 |
| the partners' worth raised | 54.3; 60.0 | 50.2; 46.3 | 62.0; 53.5 | 59.7; 67.3 | 60.9; 59.9 | 61.4; 55.5 |
| partners moved in ahead | 54.1; 59.8 | 49.8; 46.3 | 61.8; 53.3 | 59.8; 67.3 | 60.5; 59.6 | 61.4; 55.4 |
| the partners' worth raised and the second count | 54.9; 60.4 | 50.1; 47.1 | 62.4; 54.1 | 59.3; 67.9 | 61.0; 61.7 | 62.0; 56.2 |
| knows the next 128 tokens, 8 moves | 65.2; 69.2 | 58.8; 60.6 | 70.7; 68.9 | 68.8; 73.6 | 69.9; 70.6 | 69.2; 66.6 |
| a hot set chosen with hindsight for each reply | 54.2; 55.5 | 57.5; 45.2 | 68.2; 54.1 | 49.3; 65.0 | 57.4; 58.7 | 59.2; 54.5 |

- **Co-activation gains 0.3 points** over the eight recordings never counted (the partners'
  worth raised: +0.3 on real1, +0.5 on real2, +0.4 to +0.7 on
  the read session, the chat and the code, +0.1 on prose, -0.5 on the Q&A session), and 0.8
  on the tuning sessions its constants were chosen on. A reply's start gains what the rest
  gains (real1 +0.4 and +0.3).
- **Moving partners in before they are picked gains less than raising them** (+0.1): an
  expert named by its partners and not yet picked is a worse move than one this token
  picked. The count alone with any expert RAM holds: 52.3 for 52.6 (`tune any`).
- **A table of the session itself does no better** (+0.4; 54.6 for 52.6 on the tuning
  sessions, where its weight was chosen): it is not that the table comes from other text.
  Counted as the session passes it gains nothing (-0.2).
- **Sixteen partners an expert are the whole table** (54.8 for 54.8).
- **A second count of the expert's own gains as much without a table** (+0.4), and the two
  add (+0.8; real1 57.8).
- **The rule that knows the future gains 9.0** (real1 10.3), also when it may
  move only what the token picked (8.8): which experts may come is not what is missing.
  With 16 moves it gains no more on long replies (66.7 for 67.3); short replies after long
  reads gain (real2 54.8 for 45.4, the chat 61.6 for 55.6), and there
  the hot set chosen once for the reply is still ahead (64.3, 64.0).

#### 3. Why: a move is worth what the next hundred tokens pick, and that is not the next token

```
$PYCPU -I lab/qcoact.py $C tune future          $PYCPU -I lab/qcoact.py $C misses
```

The rule that knows the future, by how far it looks (the five tuning sessions, 8 moves;
today's rule 52.6):

| the next ... written tokens | 8 | 32 | 64 | 128 | 256 | 512 | 2,048 |
|---|---|---|---|---|---|---|---|
| VRAM's share of the written picks, % | 48.9 | 57.4 | 62.0 | 63.0 | 59.1 | 55.4 | 53.5 |

Knowing the next 8 tokens exactly and moving by them serves less than today's rule: what
leaves VRAM is then whatever those 8 tokens happen not to pick. What a move is worth is
decided over 64 to 128 tokens. Behind every written token, how often the next 32 written
tokens pick the expert a move would bring, each layer's first outside VRAM by a choice:

| picks by the next 32 written tokens | real1 | real2 | held-read | qa | chat | python | prose | reply |
|---|---|---|---|---|---|---|---|---|
| today's move: the token's own pick with the highest count | 2.89 | 3.81 | 2.97 | 3.07 | 3.07 | 2.37 | 2.76 | 2.81 |
| any expert, by the votes alone (a table of the next token) | 2.05 | 3.81 | 2.90 | 1.51 | 2.75 | 2.28 | 1.29 | 2.28 |
| any expert, by count and votes | 3.13 | 3.90 | 3.05 | 3.38 | 2.96 | 2.87 | 2.82 | 3.05 |
| by count and votes, a table of the next 32 tokens (`misses 32`) | 3.01 | 4.21 | 3.26 | 3.14 | 3.05 | 2.84 | 2.40 | 3.02 |
| the one the future names | 8.90 | 10.07 | 8.91 | 8.39 | 8.84 | 8.10 | 9.47 | 9.14 |
| the one that leaves (VRAM's lowest count) | 0.91 | 0.15 | 0.99 | 0.65 | 0.77 | 1.04 | 0.99 | 1.04 |

Co-activation names the next token's picks about as well as the count, and the experts it
names are picked 2 times in the next 32 tokens where the count's are picked 3 and the
future's 9. Added to the count it raises a move's worth by 8% on real1
(between -4 and +21% over the eight); the future triples it.

#### 4. What it would cost, and the verdict

- **Bytes**: 16 partners an expert and a weight each, 24,576 experts: 1.2 MB of table
  (the whole table is 12.6 million numbers, 50 MB as it is replayed), a file made per model
  from some 30,000 recorded tokens of the kind of work it is to serve, and 98 KB of votes.
- **Work a token**: 480 picks times 16 additions, and for partners moved in ahead a pass
  over the 24,576 scores where today's step looks at its own 200 picks outside VRAM: tens of
  microseconds beside a token's 30 ms. Estimated, not measured.
- **Gain**: 0.3 points of VRAM's share on real1, 0.15 ms of a written token at
  0.5 ms a point (`results/writing.md`), half a percent of its time: less than two
  runs of the same thing differ by. With the second count 0.8 points, 0.4 ms.
- **Verdict: do not build it.** The suggestion is sound as a measurement (experts are
  picked together, across layers and across tokens, far beyond their frequency) and does
  not pay as a placement rule under this engine's limits, because the knowledge it adds
  is of the next token and a move needs the next hundred. The one result that would
  change this is a source of knowledge of what a reply picks 64 to 128 tokens on: worth 10
  points, 5 ms of a token.

#### 5. Seen on the way

- **A second, slower count in a step's score** (`tiers::Worth` keeps one fading in 400
  tokens for RAM already, of every token's uses; this one is of written tokens): +0.4
  points without a table, +0.3 on real1. One number an expert more and a
  sum. Small; not worth a rig job of its own.
- **Do not move experts on the evidence of the next few tokens.** A step that knew its next
  8 tokens exactly would serve less from VRAM than today's (48.9 for 52.6). Whatever names
  only the next tokens' picks, the draft head's included, is the wrong evidence for a move.
- **More moves are no longer the lever once the right experts are known**: 16 moves for 8
  add nothing to the rule that knows the future on long replies. With today's knowledge
  they did (above: 54.5 for 51.1 on the tuning sessions).
- **Short replies after long reads are bound by where VRAM starts, not by knowledge**: on
  real2 and the chat a hot set fixed at the reply's start with
  hindsight serves 64% where knowing the future at 8 moves serves 45 and 56%. That is the
  rule by kind's setting VRAM at once (above), not a matter of co-activation.

#### Not tested

- Nothing on the rig: every number is a replay's count; the table's work a token is an
  estimate.
- A table across layers was looked at for the next token on four layers only, and not
  replayed; nor one of more than pairs (groups of experts, the main directions of co-use:
  the keep study tried those for RAM and found 0.1 to 0.2 reads a token).
- Partners that RAM lacks, read from the SSD to be moved in: moving partners RAM holds
  gains less than raising a token's own picks, so it was not tried.
- A table made of earlier real sessions: there is one long real
  session, and the table counted on that session itself with hindsight gains nothing on
  it (56.9 for 57.0).
- Two of the real sessions, six written by the model with short replies, one long
  session in all. Never waiting is replayed with exact mode's picks.
- The literature (`docs/prior-art.md`) was read as abstracts and pages through a
  summarizing tool.

### What a reply finds in memory when it starts, and what could be put there

**Status:** research in the lab, 2026-11-26, on a question a real session raised (S6 in
`results/clients.md`). Replay of the routing recorded for this study: counts, no clock, no
engine change, no model. Not repeated. Where a time is given it is a count
times a constant (0.5 ms of a written token a point of VRAM's share:
`results/writing.md`; 0.15 ms an expert moved into VRAM: above), never measured.

**In short.** In the real sessions recorded a reply's first 50 tokens find 33% of their
picks in VRAM and 10% are stood in for; from its 200th token on it is 59% and 5 to 6%. A
reply of 150 to 400 tokens is all start. What is known when a reply starts is that it
begins with thinking, and what thinking, answers and calls used earlier in the
conversation. A count of each kind's uses, and VRAM set by it where the reply begins, puts
47% of the first 50 tokens' picks in VRAM (40% if at most 512 experts are set), 50% of the
first 200 for 45, 51% of a reply of fewer than 400 tokens for 47, and 57.4% of all written
picks for 56.8: 430 to 1,150 experts moved a reply. RAM read ahead by the same counts
lowers what is stood in for over the first 50 tokens from 9.7 to 7.4% if it is all in
memory before the first token and to 8.9% at the pace the drive can give it, for 1,100
reads a reply. The rule that knows the reply's next 128 tokens and has the same moment to
act in puts 61% and 68% of the first 50 and 200 tokens' picks in VRAM and stands in for
5%. So what can be known closes half of the gap over the first 50 tokens, a fifth over the
first 200 and a sixth over a short reply; the rest is knowledge of the reply itself.
**Worth one small build and a rig test (the set where a reply begins, capped), not a
lever:** a short reply gains 3 to 4 points, some 2 ms of its 45 to 50 ms a token.

```
C=<the repository>/results/cache   PYCPU=<the repository>/.venv/Scripts/python   OPENBLAS_NUM_THREADS=1 (one thread; every command under a minute, outside rig.sh)
$PYCPU -I lab/qstart.py                                              # the self-check, no data needed
$PYCPU -I lab/qstart.py $C same                                      # 8 s: the co-activation study's row "the engine today", to the digit
$PYCPU -I lab/qstart.py $C log $C/client/session-4.log $C/client/session-5.log $C/client/session-6.log    # the server's own counts
$PYCPU -I lab/qstart.py $C start                                     # 15 s: section 1
$PYCPU -I lab/qstart.py $C know                                      # 15 s: section 2
$PYCPU -I lab/qstart.py $C tune think|k|first|all|kind|again|most|half|ram|swap    # 20 to 30 s each: the constants, on the tuning sessions
$PYCPU -I lab/qstart.py $C rules ROW,ROW,ROW [before|short] [vram=N] [NAME ...]    # 40 s for three rows on the ten sessions: section 3
#   the rows: today,start,early  256,512,think  first,seeded,again  lend,kind,fetch  swap,lately,paced  ram-early,both,both-early  future,ahead  half250,half4000
```

The logs are `results/cache/qwen-start/q_*.log` (not shipped).

**What was replayed.** The co-activation study's replay of "the engine today" (a piece
ranks what was written first, a piece of fewer than 256 tokens trades nothing, a step moves
8 experts a token never waiting; qwen4.rs's trading has not changed since), with one hook
added to `lab/qhot.py` that changes nothing by default: a rule's `begin`, called where a
reply begins. `same` gives 57.0, 39.9, 48.9, 62.1 and 46.4% for the five sessions held out:
that study's row. VRAM 2,560 experts, RAM 8,642 by the keep study's rule. A group's tokens
are taken together: the two real sessions (12 replies, 12,800 written tokens; real1 is
11 of the replies), held-read, qa and chat (20 replies, 5,090), the five tuning sessions (28
replies, 6,268). **Stood in for** is the share of picks whose expert neither VRAM nor RAM
holds when the token picks it; the replay holds it from the next token on, as never waiting
reads it in behind the token. The picks are exact mode's.

#### 1. The start as it is

The engine's own lines first: three real sessions of Claude Code (the server's
log, counts only; 97 replies, 165,689 tokens, never waiting):

| replies of | replies | tokens | tok/s | VRAM's share of their picks, % | stood in for, % |
|---|---|---|---|---|---|
| under 100 tokens | 3 | 268 | 25.4 | 40.3 | 9.7 |
| 100 to 199 | 13 | 1,863 | 25.1 | 42.1 | 10.6 |
| 200 to 599 | 33 | 10,811 | 27.9 | 48.5 | 8.0 |
| 600 to 1,999 | 20 | 25,270 | 32.1 | 56.9 | 5.9 |
| 2,000 or more | 28 | 127,477 | 33.2 | 57.8 | 4.9 |
| under 600, at a conversation's start | 3 | 434 | 27.5 | 43.2 | 8.4 |
| under 600, after a read of under 256 tokens | 33 | 8,566 | 27.2 | 47.6 | 8.4 |
| under 600, after a read of 256 tokens or more | 13 | 3,942 | 27.9 | 47.6 | 8.5 |

A reply's length says it; what it follows does not (47.6% and 8.4% after a tail, 47.6% and
8.5% after a long read). The sixth session alone, which held 2,096 experts in VRAM at a
context of 65,536: 37 to 40% and 12 to 13.5% for replies of under 200 tokens.

The replay, by what came before the reply (`start`). VRAM's share of the picks; RAM's;
stood in for, %:

| a reply's first ... tokens | the two real sessions | held-read, qa, chat | the five tuning sessions |
|---|---|---|---|
| **every reply** (12, 20, 28 replies): 50 | 32.8; 57.4; 9.7 | 42.5; 49.1; 8.4 | 48.4; 44.7; 6.9 |
| 200 | 45.0; 47.9; 7.1 | 49.8; 43.4; 6.8 | 51.4; 42.1; 6.5 |
| 600 | 53.6; 40.6; 5.8 | 56.4; 38.0; 5.5 | 52.8; 41.2; 6.0 |
| the whole reply | 56.8; 37.5; 5.7 | 55.8; 38.6; 5.6 | 52.8; 41.3; 5.9 |
| **after a read of under 256 tokens** (10, 11, 20): 50 | 33.3; 56.8; 9.9 | 42.3; 50.4; 7.2 | 52.2; 42.0; 5.8 |
| 200 | 45.3; 47.7; 7.1 | 53.0; 41.5; 5.5 | 54.1; 40.4; 5.5 |
| 600 | 54.3; 40.0; 5.8 | 60.8; 34.8; 4.4 | 54.9; 39.8; 5.3 |
| **after a read of 256 tokens or more** (0, 6, 3): 50 | | 48.1; 41.6; 10.3 | 45.6; 44.4; 10.0 |
| 200 | | 48.0; 43.8; 8.3 | 49.1; 43.4; 7.4 |
| 600 | | 49.9; 43.3; 6.8 | 51.9; 41.9; 6.1 |
| **at the conversation's start** (2, 3, 5): 50 | 30.5; 60.4; 9.1 | 31.8; 59.3; 8.9 | 35.1; 55.4; 9.5 |
| 200 | 42.9; 49.7; 7.3 | 40.2; 50.5; 9.2 | 42.0; 48.4; 9.7 |
| 600 | 48.7; 45.6; 5.7 | 49.4; 42.7; 7.9 | 42.0; 48.4; 9.7 |

By the kind of the tokens (VRAM's share; stood in for, %):

| | real1 and real2 | held-read, qa, chat | the five tuning |
|---|---|---|---|
| thinking, in a reply's first 50 tokens | 30.5; 10.0 | 41.7; 7.8 | 44.9; 6.9 |
| calls, in a reply's first 50 tokens | 43.9; 9.8 | 41.7; 10.4 | 60.6; 7.4 |
| thinking, in the whole reply | 49.9; 5.0 | 58.1; 5.1 | 52.3; 4.6 |
| answers, in the whole reply | 61.7; 4.5 | 51.6; 5.8 | 49.9; 3.9 |
| calls, in the whole reply | 55.4; 6.7 | 42.8; 10.1 | 53.4; 7.4 |

- **The real sessions**: 33% of the first 50 tokens' picks from VRAM, 49% of tokens 51 to
  200, 59 to 60% from token 201 on (by difference of the rows); stood in for 9.7%, 6.2%, 5.0
  to 5.6%. The replay and the log agree on the shape: 45.0% and 7.1% over a reply's first
  200 tokens beside the log's 42.1% and 10.6% for replies of 100 to 199 tokens and 48.5%
  and 8.0% for those of 200 to 599. The log stands in for more: its picks are never
  waiting's, and an expert asked for is not there one token later.
- **It is the start as such, whatever came before**: 33 to 52% of the first 50 tokens' picks
  after a tail, 46 to 48% after a long read, 31 to 35% at a conversation's start. After a
  long read RAM is what suffers: 10.0 to 10.3% stood in for over the first 50 tokens.
- **It is the thinking**: a reply begins with it (438 of the real sessions' 600 first-50 tokens),
  and where a reply begins VRAM holds what the call before used: 30.5% of the thinking's
  picks in a reply's first 50 tokens for 43.9% of a call's.

#### 2. What is known where a reply begins, and what each thing would serve

```
$PYCPU -I lab/qstart.py $C know
```

For VRAM: of the picks of a reply's first 50, 200 and 600 tokens, the share a hot set
would serve that was chosen where the reply begins on one thing known then and held still
(a layer's slots as they are; of equals what VRAM holds stays). Replies after a read of
under 256 tokens:

| the hot set chosen on | real1 and real2 | held-read, qa, chat | the five tuning |
|---|---|---|---|
| the reply's own first tokens (hindsight) | 74.2, 61.9, 58.9 | 73.2, 71.2, 68.7 | 74.9, 65.4, 62.8 |
| what VRAM holds (today, before any move) | 24.2, 29.8, 34.1 | 33.8, 31.7, 32.3 | 48.1, 48.2, 42.9 |
| the reply before, its last 200 tokens | 23.8, 29.1, 33.3 | 34.5, 32.3, 32.1 | 52.5, 51.1, 45.6 |
| all written before | 19.8, 30.6, 37.8 | 40.9, 38.1, 38.0 | 50.8, 50.6, 45.9 |
| all the thinking before | 45.0, 33.8, 27.4 | 40.6, 39.0, 39.0 | 55.2, 48.5, 43.1 |
| earlier replies' first 50 tokens | 45.6, 33.0, 25.8 | 48.2, 40.3, 34.4 | 55.5, 51.7, 46.2 |
| earlier replies' first 200 tokens | 39.9, 35.9, 35.3 | 43.2, 39.1, 37.1 | 53.4, 52.4, 47.1 |
| all written before, a set for each kind, each token by its kind's | 44.5, 43.5, 43.6 | 49.1, 42.1, 40.1 | 61.7, 58.6, 53.3 |
| the read before it (the tool's result) | 36.5, 26.9, 23.7 | 47.2, 48.4, 44.3 | 41.0, 39.3, 34.9 |
| other sessions' replies' first 200 tokens | 23.3, 31.2, 36.1 | 39.7, 46.3, 48.8 | 43.1, 43.6, 43.5 |

- **The kind is the best thing known**: a set for each kind serves 44 to 62% of the first 50
  tokens' picks and 42 to 59% of the first 200, where what VRAM holds serves 24 to 48%. On
  the real sessions what VRAM holds is the reply before's end, and serves as that does
  (24.2 and 23.8% of the first 50 tokens' picks).
- **The first tokens of earlier replies** serve the first 50 as the thinking does (45.6 for
  45.0) and then fall behind the kinds' sets (33.0 for 43.5 over 200): a reply's first 200
  tokens are thinking and then a call, in other proportions each time.
- **The tool's result** names 36 to 47% of the first 50 tokens' picks. A step's `Recent`
  already counts it.
- **After a long read** VRAM holds what was written most (`standing`), 43.8, 39.5, 33.0 on
  held-read, qa and chat; the kinds' sets 53.6, 47.4, 40.2.
- **A session's first reply** has nothing of its conversation: what VRAM holds serves 21.0,
  16.8, 15.9 (the real ones), other sessions' replies' first 200 tokens 51.2, 55.2, 49.0
  (held-read, qa, chat: 20.6, 19.0, 16.4 and 37.3, 38.1, 37.6).
- **No set held still reaches what the moves reach later**: the bound is 59 to 69% over 600
  tokens, the kinds' sets 40 to 53%, today's moves 54 to 61% (section 1). A set is for the
  first 50 to 200 tokens.

For RAM: the experts a reply's first tokens pick that memory lacks where it begins. Each
is stood in for once and then read, so the share stood in for at a start is a count of
experts.

| | real1 and real2, after a tail | held-read, qa, chat, after a tail | after a long read | the five tuning, after a tail | after a long read |
|---|---|---|---|---|---|
| experts the first 50 tokens pick that memory lacks | 1,938 | 1,415 | 1,905 | 1,207 | 1,917 |
| the first 200 tokens | 4,324 | 2,429 | 2,952 | 2,370 | 3,887 |
| as a share of the first 50 tokens' picks, % | 8.1 | 6.0 | 8.2 | 5.0 | 8.0 |
| of them, in memory when the reply before ended, % | 20.8 | 21.7 | 60.2 | 15.9 | 57.0 |
| used by written tokens before, % | 99.6 | 73.7 | 84.1 | 74.8 | 61.4 |
| among the 1,024 outside memory that the thinking before names first, % | 32.3 | 19.8 | 33.8 | 34.4 | 32.7 |
| of those 1,024: picked by the first 50 tokens; by the first 200, % | 61.2; 80.1 | 29.6; 44.8 | 67.4; 75.4 | 42.9; 58.7 | 61.1; 83.5 |

- They are known experts: on the real sessions written tokens had used 99.6% of them
  before, and RAM let them go while the reply before wrote its call. After a long read more
  than half were in memory when the reply before ended: the read pushed them out.
- The thinking's count names them well: of the 1,024 experts outside memory it names first,
  61% are picked within the reply's first 50 tokens on the real sessions and 80% within
  200. They are a third of what the first 50 tokens lack.

**How many moves fit in the read.** In a real session (S6) a tail of 21 to 100 tokens
is read in 0.6 to 3.0 s (41 to 44 tokens: 1.0 to 1.9 s) and a long read at 98 to 111 tok/s.
A move is 2.76 MB packed from RAM into memory the GPU copies from, 0.13 ms of the CPU as a
step makes it (0.15 ms in this document's times), and a step fits 8 behind its output. A
tail's 1.0 to 1.9 s are the time of 7,000 to 13,000 such moves on one thread; the sets
below want 400 to 1,250, which is 0.06 to 0.19 s if they are made one after another
before the first token. At a step's 8 a
token a tail of 44 tokens would fit 352: the rows "at most 256" and "at most 512". Every
move also leaves one expert to be read back from the SSD, 2.76 MB, not waited for.

#### 3. Rules an engine could run

The limits: the same VRAM and RAM, 8 moves a written token, a move in VRAM from the next
token on, nothing of the future; where a reply begins, as many moves as the rule asks for
(their number is in the tables). `Start` in `lab/qstart.py`:

- **Counted**, for every expert, three numbers: its uses by written tokens of each kind
  (thinking, answers, calls), a use 1, fading to half in 1,000 tokens of the kind. As uses
  a token: the count over what one use a token would add up to.
- **Score** while kind k is written: `recent + 2 * 46.7 * (uses a token of kind k)`.
  `Recent` (tiers.rs) and the kind's count are two estimates of how often the expert is
  picked; 46.7 is what a use a token adds up to in `Recent`, and the kind's is weighed
  twice.
- **Where a reply begins** (its request is read; it will think): in every layer the experts
  outside VRAM that RAM holds, in order of score, trade with those inside in reverse order
  while the lead is more than 2 (`tiers::bulk` on the score); with a cap, the largest leads
  of all layers. The leavers are read back, not waited for.
- **A step** trades 8 by the same score in place of `Recent` alone. A piece trades as
  today.
- **RAM, where a reply begins**: the experts outside memory, in order of the thinking's
  uses a token, take the places of RAM's experts that the three counts and `Recent`
  together name least, while they lead those. Read, not waited for. The replay has no
  clock, so they are all there for the first token; "16 arriving before each token" is the
  same with the drive's pace (it reads some 60 experts in a token's time, and a reply's
  first tokens ask it for 34 to 47 of their own).
- **For comparison**: the rule that knows the future as the co-activation study replayed
  it (a step trades by what the next 128 written tokens pick), and the same with the
  moment the rules above have: where a reply begins VRAM is set at once by what the next
  128 written tokens pick, and every expert they pick that memory lacks is read into RAM.

**The constants**, on the five tuning sessions (`tune`; chosen by VRAM's share of a reply's
first 200 tokens). VRAM's share of a reply's first 50 tokens, of its first 200, of all
written, %; experts set at once a reply; the count's weight 2 where a row names none:

| | first 50; first 200; all | set a reply |
|---|---|---|
| the engine today | 48.4; 51.4; 52.8 | 0 |
| today's count, set at once where a reply begins (weight 0) | 47.2; 50.4; 52.2 | 423 |
| by all written before, through a reply's first 50 tokens | 49.7; 52.3; 53.3 | 270 |
| by the thinking before, through a reply's first 200 tokens: weight 1; 2; 4 | 52.9; 52.4; 53.3 / 53.4; 51.7; 52.7 / 53.2; 50.5; 51.9 | 333; 325; 318 |
| by the thinking before, through a reply's first 25 tokens | 53.5; 53.2; 53.8 | 504 |
| by earlier replies' first 50 tokens, through a reply's first 50 (weight 4) | 53.1; 53.5; 54.0 | 429 |
| by earlier replies' first 200 tokens, through a reply's first 200 | 50.8; 53.0; 53.8 | 244 |
| by the thinking before, while it thinks | 53.7; 53.3; 54.1 | 491 |
| **by the count of the kind being written: weight 1; 2; 4** | 53.0; 53.7; 54.4 / **53.8; 53.7; 54.3** / 53.9; 53.4; 53.9 | 464; 528; 583 |
| the same, VRAM set also where the kind changes: weight 1; 2; 4 | 54.0; 55.4; 55.9 / 56.1; 56.8; 56.9 / 57.0; 57.3; 57.0 | 978; 1,531; 2,022 |
| that with weight 2, at most 64; 128; 256; 512 experts set at once | first 200: 52.4; 53.0; 54.0; 55.4 | 107; 215; 427; 824 |
| that, experts that RAM lacks set too (read first, waited for) | 56.7; 57.3; 57.2 | 1,703, of them 291 read |
| that, the counts fading to half in 250; 500; 2,000; 4,000 tokens | first 200: 56.9; 56.8; 56.8; 56.8 | 1,553 to 1,524 |

Weight 2 is the middle of 1, 2, 4 and one constant for both forms; the half-life cannot
be told apart on sessions that write 600 to 1,600 tokens. For RAM, the share stood in for
over a reply's first 50 tokens, its first 200, all written (today 6.9; 6.5; 5.9):

| | first 50; first 200; all | read ahead a reply |
|---|---|---|
| 256; 1,024; 2,048; 4,096 read ahead by the thinking's count, RAM making room by its own rule | first 50: 6.6; 6.3; 6.4; 6.7 | 210; 798; 1,369; 1,738 |
| for RAM's experts that the three counts name least | 5.5; 5.7; 5.5 | 940 (it stops where the lead ends) |
| the same, and what was used lately stays | 5.7; 5.8; 5.6 | 652 |
| up to 1,024; 4,096 read back that memory held when the reply before ended | first 50: 6.9; 7.0 | 607; 957 |

**The rules on every group** (`rules`). VRAM's share of the picks; the share stood in for,
%, of a reply's first 50, 200 and 600 tokens and of all written tokens; then, a reply,
experts set into VRAM at once and experts read ahead into RAM.

The two real sessions:

| rule | first 50 | first 200 | first 600 | all written | set; read ahead |
|---|---|---|---|---|---|
| **the engine today** | **32.8; 9.7** | **45.0; 7.1** | **53.6; 5.8** | **56.8; 5.7** | 0; 0 |
| **VRAM set where a reply begins, by a count of each kind's uses** | **47.1; 10.0** | **49.8; 7.3** | **55.1; 5.8** | **57.4; 5.7** | 1,146; 0 |
| the same, at most 512 experts set | 40.1; 10.0 | 49.2; 7.2 | 55.0; 5.8 | 57.3; 5.7 | 427; 0 |
| the same, at most 256 | 36.6; 10.0 | 47.9; 7.2 | 54.5; 5.8 | 57.1; 5.7 | 213; 0 |
| set when the reply before ends, before the request is read | 44.0; 9.7 | 49.4; 7.2 | 54.9; 5.8 | 57.3; 5.7 | 902; 0 |
| by one count, of the thinking | 47.5; 10.0 | 48.8; 7.2 | 54.5; 5.8 | 57.2; 5.7 | 1,104; 0 |
| by earlier replies' first 50 tokens | 46.9; 9.9 | 47.9; 7.2 | 54.2; 5.8 | 57.1; 5.7 | 1,348; 0 |
| the counts seeded from what other sessions wrote | 52.0; 9.9 | 52.4; 7.3 | 56.0; 5.8 | 57.6; 5.7 | 1,358; 0 |
| set where a reply begins and where the kind changes | 48.2; 10.0 | 51.7; 7.3 | 56.0; 5.8 | 57.8; 5.7 | 2,046; 0 |
| by kind as this document's first study replayed it (a piece by its own picks) | 43.2; 9.2 | 50.0; 6.9 | 54.7; 5.7 | 56.6; 5.7 | 2,411, of them 888 read; 0 |
| VRAM as today; RAM: 1,024 read ahead by the thinking's count | 32.8; 8.6 | 45.0; 6.8 | 53.6; 5.6 | 56.8; 5.6 | 0; 853 |
| RAM: read ahead for the experts the counts name least | 32.8; 7.3 | 45.0; 6.3 | 53.6; 5.5 | 56.8; 5.6 | 0; 1,568 |
| **RAM: the same, what was used lately stays** | **32.8; 7.4** | **45.0; 6.4** | **53.6; 5.5** | **56.8; 5.6** | 0; 1,074 |
| RAM: the same, 16 arriving before each token | 32.8; 8.9 | 45.0; 6.8 | 53.6; 5.7 | 56.8; 5.7 | 0; 1,074 |
| RAM: the same, read ahead when the reply before ends | 32.8; 9.0 | 45.0; 6.9 | 53.6; 5.7 | 56.8; 5.7 | 0; 1,115 |
| **VRAM set and RAM read ahead where a reply begins** | **47.1; 7.2** | **49.8; 6.4** | **55.1; 5.5** | **57.4; 5.6** | 1,146; 1,133 |
| both when the reply before ends | 44.0; 8.7 | 49.4; 6.9 | 54.9; 5.7 | 57.3; 5.7 | 902; 1,193 |
| knows the next 128 tokens, 8 moves a token | 45.9; 9.0 | 58.3; 6.4 | 64.9; 5.4 | 67.1; 5.4 | 0; 0 |
| **knows the next 128 tokens and has the read's moment** | **60.6; 4.8** | **67.5; 5.0** | **68.4; 4.8** | **68.8; 5.1** | 1,230, of them 396 read; 2,953 |

held-read, qa and chat:

| rule | first 50 | first 200 | first 600 | all written | set; read ahead |
|---|---|---|---|---|---|
| **the engine today** | **42.5; 8.4** | **49.8; 6.8** | **56.4; 5.5** | **55.8; 5.6** | 0; 0 |
| **VRAM set where a reply begins, by a count of each kind's uses** | **49.0; 8.6** | **52.9; 6.9** | **57.5; 5.6** | **56.8; 5.7** | 633; 0 |
| the same, at most 512 experts set | 48.1; 8.5 | 52.6; 6.9 | 57.3; 5.6 | 56.6; 5.7 | 432; 0 |
| the same, at most 256 | 46.2; 8.4 | 51.7; 6.8 | 56.9; 5.5 | 56.2; 5.6 | 218; 0 |
| set when the reply before ends, before the request is read | 46.7; 8.0 | 51.4; 6.7 | 56.7; 5.5 | 56.1; 5.6 | 391; 0 |
| by one count, of the thinking | 48.8; 8.6 | 52.5; 7.0 | 57.3; 5.6 | 56.6; 5.7 | 618; 0 |
| by earlier replies' first 50 tokens | 49.9; 8.7 | 53.2; 7.0 | 58.2; 5.6 | 57.4; 5.7 | 688; 0 |
| the counts seeded from what other sessions wrote | 51.7; 8.7 | 53.6; 7.0 | 56.8; 5.6 | 56.2; 5.7 | 874; 0 |
| set where a reply begins and where the kind changes | 53.3; 8.6 | 55.5; 6.9 | 58.9; 5.6 | 58.1; 5.7 | 1,470; 0 |
| by kind as this document's first study replayed it | 44.7; 8.0 | 50.1; 6.6 | 55.7; 5.4 | 55.1; 5.5 | 874, of them 197 read; 0 |
| VRAM as today; RAM: 1,024 read ahead by the thinking's count | 42.5; 7.9 | 49.8; 6.6 | 56.4; 5.4 | 55.8; 5.5 | 0; 804 |
| RAM: read ahead for the experts the counts name least | 42.5; 6.8 | 49.8; 5.9 | 56.4; 5.1 | 55.8; 5.2 | 0; 1,477 |
| **RAM: the same, what was used lately stays** | **42.5; 6.9** | **49.8; 6.1** | **56.4; 5.2** | **55.8; 5.3** | 0; 865 |
| RAM: the same, 16 arriving before each token | 42.5; 7.7 | 49.8; 6.4 | 56.4; 5.3 | 55.8; 5.4 | 0; 864 |
| RAM: the same, read ahead when the reply before ends | 42.5; 8.0 | 49.8; 6.6 | 56.4; 5.5 | 55.8; 5.6 | 0; 756 |
| **VRAM set and RAM read ahead where a reply begins** | **49.0; 6.9** | **52.9; 6.1** | **57.5; 5.1** | **56.8; 5.3** | 633; 859 |
| both when the reply before ends | 46.7; 7.7 | 51.4; 6.5 | 56.7; 5.4 | 56.1; 5.5 | 392; 761 |
| knows the next 128 tokens, 8 moves a token | 50.3; 7.9 | 57.8; 6.2 | 65.0; 5.1 | 64.9; 5.2 | 0; 0 |
| **knows the next 128 tokens and has the read's moment** | **67.3; 4.2** | **70.5; 4.4** | **71.8; 4.1** | **71.1; 4.3** | 1,129, of them 246 read; 2,241 |

The five tuning sessions, on which the constants were chosen:

| rule | first 50 | first 200 | first 600 | all written | set; read ahead |
|---|---|---|---|---|---|
| the engine today | 48.4; 6.9 | 51.4; 6.5 | 52.8; 6.0 | 52.8; 5.9 | 0; 0 |
| VRAM set where a reply begins, by a count of each kind's uses | 53.8; 7.1 | 53.7; 6.5 | 54.4; 6.0 | 54.3; 5.9 | 528; 0 |
| the same, at most 512; at most 256 | 53.2; 7.1 / 51.4; 7.0 | 53.7; 6.5 / 53.3; 6.5 | 54.4; 6.0 / 54.2; 6.0 | 54.3; 5.9 / 54.1; 5.9 | 391 / 210 |
| set when the reply before ends | 53.9; 6.9 | 53.8; 6.4 | 54.5; 5.9 | 54.4; 5.9 | 496; 0 |
| the counts seeded from what the other four wrote | 57.8; 7.0 | 55.7; 6.5 | 55.3; 6.0 | 54.7; 5.9 | 783; 0 |
| set where a reply begins and where the kind changes | 56.1; 7.2 | 56.8; 6.6 | 57.1; 6.1 | 56.9; 6.0 | 1,531; 0 |
| RAM: read ahead for those named least, what was used lately stays | 48.4; 5.7 | 51.4; 5.8 | 52.8; 5.5 | 52.8; 5.6 | 0; 652 |
| the same, 16 arriving before each token | 48.4; 6.4 | 51.4; 6.1 | 52.8; 5.7 | 52.8; 5.7 | 0; 650 |
| VRAM set and RAM read ahead where a reply begins | 53.8; 5.8 | 53.7; 5.9 | 54.4; 5.5 | 54.3; 5.6 | 528; 657 |
| knows the next 128 tokens, 8 moves a token | 57.7; 6.6 | 60.8; 6.1 | 62.7; 5.7 | 63.4; 5.6 | 0; 0 |
| knows the next 128 tokens and has the read's moment | 67.1; 3.9 | 66.9; 4.7 | 67.1; 4.7 | 67.0; 4.7 | 701, of them 179 read; 2,345 |

By what came before the reply, and for the replies of fewer than 400 tokens taken whole
(`rules ... before`, `rules ... short`). VRAM's share; stood in for, %:

| | the engine today | VRAM set where it begins | VRAM set and RAM read ahead | knows the next 128 tokens and has the read's moment |
|---|---|---|---|---|
| real1 and real2, after a tail: first 50; first 200 | 33.3; 9.9 / 45.3; 7.1 | 50.5; 10.2 / 51.0; 7.3 | 50.5; 6.8 / 51.0; 6.3 | 59.8; 5.2 / 66.8; 5.3 |
| held-read, qa, chat, after a tail | 42.3; 7.2 / 53.0; 5.5 | 52.3; 7.2 / 58.1; 5.5 | 52.3; 6.4 / 58.1; 5.1 | 68.6; 3.4 / 73.2; 3.3 |
| held-read, qa, chat, after a long read | 48.1; 10.3 / 48.0; 8.3 | 51.4; 11.0 / 48.9; 8.6 | 51.4; 6.9 / 48.9; 6.6 | 63.5; 6.3 / 65.4; 6.1 |
| the five tuning, after a tail | 52.2; 5.8 / 54.1; 5.5 | 59.4; 6.0 / 57.3; 5.6 | 59.5; 4.4 / 57.3; 4.8 | 68.3; 3.6 / 67.6; 4.1 |
| the five tuning, after a long read | 45.6; 10.0 / 49.1; 7.4 | 46.9; 10.7 / 50.0; 7.7 | 46.9; 8.7 / 50.0; 7.0 | 59.3; 6.9 / 64.0; 6.4 |
| real1 and real2, the session's first reply | 30.5; 9.1 / 42.9; 7.3 | 30.0; 9.1 / 42.5; 7.3 (seeded: 54.7; 7.9 / 58.1; 6.7) | 30.0; 9.1 / 42.5; 7.3 | 64.8; 2.6 / 71.9; 3.6 |
| held-read, qa, chat, the session's first reply | 31.8; 8.9 / 40.2; 9.2 | 32.3; 8.9 / 40.4; 9.2 (seeded: 53.7; 8.5 / 48.7; 9.1) | 32.3; 8.9 / 40.4; 9.2 | 70.1; 2.8 / 69.9; 5.2 |
| **replies of fewer than 400 tokens, whole: real1 and real2** | **47.4; 6.8** | **50.7; 7.1** (at most 512: 51.4; 6.9) | **50.7; 6.6** | **68.1; 5.2** |
| held-read, qa, chat | 48.1; 7.2 | 50.5; 7.3 (50.3; 7.2) | 50.5; 6.3 | 67.6; 4.7 |
| the five tuning | 51.4; 6.7 | 53.4; 6.7 (53.5; 6.7) | 53.4; 6.1 | 66.7; 4.9 |

- **VRAM set where a reply begins: the first 50 tokens gain 14 points on the real
  sessions (32.8 to 47.1%), 6.5 on held-read, qa and chat, the first 200 gain 4.8 and 3.1,
  all written 0.6 and 1.0.** After a tail, the common case, 17 and 10 points of the first 50
  and 5.7 and 5.1 of the first 200. A reply of fewer than 400 tokens gains 2 to 4 points
  over its whole length.
- **The moment is worth to past knowledge what it is worth to the future's over 50 tokens,
  and half of it over 200.** The rule that knows the next 128 tokens gains 14.7, 9.2 and
  1.7 points (first 50, first 200, all) from setting VRAM where the reply begins; the count
  by kind gains 14.3, 4.8 and 0.6. With 8 moves a token and no set, knowing the future
  serves a reply's first 50 tokens no better than the count does with a set (45.9 for 47.1).
- **What is missing is the reply.** With its next 128 tokens known where it begins, a short
  reply has 67 to 68% of its picks in VRAM and 5% stood in for; with what is knowable 50 to
  53% and 6 to 7%; today 47 to 51% and 7%.
- **Most of the gain is in the largest leads**: at most 512 experts set give the first 200
  tokens 49.2% for 49.8 on the real sessions with 427 moves for 1,146; the first 50
  tokens need them all (40.1 for 47.1).
- **One count, of the thinking, is nearly the three** (47.5; 48.8; 57.2 for 47.1; 49.8;
  57.4 on the real ones). **Earlier replies' first 50 tokens are no better** (46.9; 47.9;
  57.1).
- **Before the read or after it**: set when the reply before ends, while the client runs
  the tool and the engine is idle, VRAM serves the first 50 tokens at 44.0% for 47.1 and
  the first 200 at 49.4 for 49.8. The read's own tokens count in `Recent`, and a set made
  after them has that too. Before the read costs reading: a long piece must then rank the
  thinking first, and the read tokens' picks in VRAM fall from 22.5 to 17.7% (held-read,
  qa, chat).
- **VRAM set also where the kind changes** gains 0.4 points of all written on the real
  sessions and 1.3 on the three others for 900 and 840 experts more a reply, set while
  the reply is written. By the constants that is 0.21 s for 0.14 s and 0.17 for 0.13.
- **Seeded from other sessions**, the session's first reply gains 21 to 24 points over its
  first 50 tokens and 8 to 15 over its first 200; real2, one reply of
  107 tokens, 54.6% for 39.9. Later it costs a session of another kind: chat 48.0% of all
  written for 49.7 unseeded, qa 61.4 for 62.3 (`q_session_*.log`). As the first study
  found.
- **RAM read ahead: a quarter of the start's stand-ins at best.** 9.7 to 7.4% over the
  first 50 tokens on the real sessions, 7.1 to 6.4 over the first 200, 5.7 to 5.6 over
  all, for 1,074 reads a reply; after a long read 10.3 to 6.9% (held-read, qa, chat). It
  depends on which experts leave: with RAM making room by its own rule 8.6%. And on when
  they arrive: 16 before each token, 8.9%; asked for before the read, 9.0%, as the read
  then pushes them out again. Knowing the next 128 tokens: 4.8%.
- **It can lose on a session of another kind**: on qa, whose five replies think about five
  different tasks, reading ahead for the experts the counts name least stands in for 9.0%
  of the first 50 tokens' picks for 6.6 today; keeping what was used lately, 7.2. That
  variant was added after seeing this session, which was held out.

#### 4. Verdict: what to build, what it costs, what it gives

**Build, as a small step: VRAM set where a reply begins, at most 512 experts.**

- **In the engine** (`engine/src/qwen4.rs`; nothing here is built):
  - *The counts*: where `wrote` counts `written`, three counts an expert by the kind of
    the token, fading: 295 KB (98 KB with the thinking's alone). The engine does not know
    the kind; `server.rs` does, for its own lines, token by token: one setter.
  - *A step*: `trade` hands `tiers::trades` the `Recent`; it would hand it the score.
  - *The set*: at the first `step` after a `batch` (a server's prompt is several calls of
    `batch`, so `batch` does not know where a reply begins). In every layer `tiers::bulk`
    on the score among VRAM's experts and those the store holds, the 512 largest leads of
    all layers; `move_up` makes them, which packs over the CPU's threads and reads
    nothing for an expert RAM holds; the leavers go onto `left`, read back and not waited
    for, as `trade`'s do. `standing` and a piece's trades stay.
- **Moves**: 430 a reply on the real sessions and on the three others (1,150 and 630
  without the cap), 2.76 MB each from RAM: 0.06 s at 0.15 ms if made one after another
  (0.17 and 0.10 s), in a moment where a tail takes 1.2 to 1.9 s. And as many read-backs:
  1.2 GB of reads a reply (3.2 GB), behind the reply's first tokens, which ask the drive
  for 34 to 47 experts each themselves. The replay has every leaver back in RAM at once.
- **Points**:

  | | real1 and real2 | held-read, qa, chat |
  |---|---|---|
  | a reply's first 50 tokens | 32.8 to 40.1% (47.1 without the cap) | 42.5 to 48.1% (49.0) |
  | its first 200 | 45.0 to 49.2% (49.8) | 49.8 to 52.6% (52.9) |
  | a reply of fewer than 400 tokens | 47.4 to 51.4% (50.7) | 48.1 to 50.3% (50.5) |
  | all written | 56.8 to 57.3% (57.4) | 55.8 to 56.6% (56.8) |

- **In time, by the constants**: 0.27 s a reply on the real sessions for 0.06 s of
  moves (0.5 points over 1,067 tokens a reply); 0.10 s for 0.07 on the three others (0.8
  over 254). A reply of fewer than 400 tokens: 4 points, 2 ms a token, 22 tok/s to 23.
  Over a session under 1%.
- **512 is not a tuned constant**: the cap was looked at on every group at once.

**Do not build before more is known: RAM read ahead where a reply begins.** `Store::age`
for those that leave and `Store::prefetch` for those that come are there, and the same
counts name both. It gives no speed, costs 650 to 1,100 reads a reply (1.8 to 3.0 GB) of
which 400 to 650 spare a stand-in within the reply's first 200 tokens (those would have
been read behind it anyway), and gives 2.3 points of the first 50 tokens' picks only if
the drive has them in memory by the first token (0.8 at 16 a token). What a stood-in pick costs the output of a short reply is
not known: that number decides this.

**Do not build**: VRAM set at every change of kind (it pays for itself by the constants,
no more); the counts seeded from a file (one reply a session, and a loss on a session of
another kind); a count of earlier replies' first tokens (no better than the kinds'); the
set before the read as the only one (3 points less over the first 50 tokens, and it costs
reading).

**A result against the hope.** Nothing known where a reply begins makes a short reply as
fast as a long one. The short replies have 47% of their picks in VRAM in this replay; the
set gives 51%, knowing the reply 68%. At 0.5 ms a point that is 2 ms of the 10 that
separate them from it.

#### 5. Seen on the way

- **With a set where a reply begins, a long piece no longer needs written experts ranked
  first** (`rules lend`): let a piece of 256 tokens or more trade by its own picks again,
  read its leavers back, and set VRAM where the reply begins. The read tokens after a
  session's first reply then find 54.1% of their picks in VRAM for 22.3% (held-read, qa,
  chat; the tuning sessions 56.4 for 26.6), and the replies 56.4% for 56.8 (54.2 for
  54.3), with 839 experts set a reply for 633. The engine measured long questions read no
  slower with written experts first (qwen4.rs), so the count may be worth little in time:
  `KEYHOLE_WRITTEN=0` on a build with the set is one rig job.
- **The counts' half-life does not matter to the start** (250 and 4,000 tokens: 47.0 and
  47.1% of the first 50 on the real sessions) and matters a little later: 57.9 and
  57.2% of all written for 57.4 at 1,000. That is the co-activation study's second,
  slower count again.
- **A set by `Recent` alone, at once, is worse than no set** (47.2; 50.4; 52.2 for 48.4;
  51.4; 52.8 on the tuning sessions): it is the count by kind that helps, not the moment.
- **With more experts in VRAM the gains are the same** (`rules today,start,512,ahead
  vram=3072`; the engine holds 3,013 at a context of 32,768 since main 39f168b). The
  real sessions, a reply's first 50 tokens, its first 200, all written: today 35.9; 48.4;
  60.7%, the set 51.3; 53.7; 61.5, at most 512 experts 43.0; 52.7; 61.4, knowing the next
  128 tokens with the read's moment 66.7; 72.7; 73.6.
- **After a long read the start's stand-ins are RAM's**: more than half of the experts a
  reply's first 50 tokens lack were in memory when the reply before ended, and reading
  ahead brings the share stood in for from 10.3 to 6.9%.

#### Not tested

- Nothing on the rig. The replay has no clock: every expert set is in VRAM for the reply's
  first token, every leaver back in RAM at once, and unless a row says otherwise every
  expert read ahead is in memory at once. What 430 to 1,150 moves and as many read-backs
  do to a tail's time and to the drive in a reply's first tokens is not known.
- Never waiting is replayed with exact mode's picks. What a set or a read-ahead does to
  the mode's output is not known, nor what a stood-in pick costs a short reply.
- 0.5 ms a point is the real sessions' line across replies of different lengths
  (`results/writing.md`); by this document's constants (8 and 47 us a pick) a point is
  0.19 ms, and the set then gains what its moves cost.
- Two of the real sessions are recorded, one of length, with no reply after a long
  read; the six the model wrote have short replies. The sessions of 2026-11-26 are known
  by their logs' counts only.
- The server's rule for a prompt it runs again whole, the drafting head, a smaller VRAM
  (the sixth session held 2,096 experts at its context of 65,536; the replay 2,560, and
  3,072 for four rows).
- A set spread over the read's layers or over the reply's first tokens (16 or 32 moves a
  token until it is done); a set made before the read for a tail and after it for a long
  read.
- The read-ahead's constants (which leave, how many) beyond the rows above; the
  half-life of the counts was not chosen on the sessions held out.
- No control was run.

### What a reply's start waits for, and RAM kept through a read

**Status:** research in the lab, 2026-11-27, on a question after the
release check (`results/archive/exactness-history.md`). The replay of the study above, with a count of the
waits added, and the engine's own lines of counts and times. No engine change, no rig, no
model. Not repeated.

**In short.** Never waiting, the engine waits for a layer's heaviest pick if memory lacks it,
and for no other pick (qwen4_kernels.rs PICK, `wait` 1): about 1.2 layers a written token,
not the 17 to 25 that lack some pick. Each wait costs some 4.3 ms, not half a millisecond: in
the release check's session 5.73 ms a token of waiting over 1.20 waits a token, less the 0.6
ms a token waited when no heaviest pick is waited for. A rule by which a read takes only what
reads brought or what written tokens left 200 written tokens ago halves the waits of a reply's
first 50 tokens after a long read (3.40 to 1.69 a token on held-read, qa and chat; 2.99 to 2.23
on the tuning sessions), costs the read at most 3% more reads and later tokens nothing, and does
nothing after a short read, where a reply's start lacks what RAM let go while the reply before
was written. A short reply gains 0.2 to 0.3 ms a token on the real and the tuning sessions,
1.3 on held-read, qa and chat; a long one 0 to 0.3; a session 0 to 0.6. **Under 1 ms a token
on a real session's kind of short reply: no build.** The logs of real sessions bound it too: their short
replies wait 1.94 times a token after a long read and 1.77 after a short one.

```
C=<the repository>/results/cache   PYCPU=<the repository>/.venv/Scripts/python   OPENBLAS_NUM_THREADS=1 (one thread, outside rig.sh)
$PYCPU -I lab/qstart.py                                                          # the self-check
$PYCPU -I lab/qstart.py $C same                                                  # 8 s: the study's "engine today", to the digit
$PYCPU -I lab/qstart.py $C waits today,layered                                   # 23 s: section 1
$PYCPU -I lab/qstart.py $C waits today,layered,guard200,aside512                 # 52 s: section 2's main rows
$PYCPU -I lab/qstart.py $C waits guard50,guard200,guard800,guard3200,guardall    # 63 s
$PYCPU -I lab/qstart.py $C waits guardall,aside512,aside1024,aside2048,tguard200 # 72 s
$PYCPU -I lab/qstart.py $C waits layered,guard200 vram=3584                      # 21 s
$PYCPU -I lab/qstart.py $C waits lately,paced,lately200,set512                   # 43 s: the study's rules, their waits
$PYCPU -I lab/qstart.py $C waits early,early200 [vram=3584]                      # 23 s, 13 s
$PYCPU -I lab/qstart.py $C log $C/client/session-{3,4,5,6,7}.log ssd       # the engine's own waits, by reply
$PYCPU -I lab/qstart.py $C log $CHECK/a2-session-lean.server.log ssd             # the release check's session (qwen-lean)
#   CHECK=results/cache/qwen-check
```

The logs are `results/cache/qwen-warm/` (not shipped) (`w_*.log`, `log_*.log`).

**What was added to the replay** (`lab/qstart.py` `Ram`, `waits`). RAM by the store's rule
(lab/qkeep.py's `Faded`, which it is to the pick without a rule), and for every token the
picks memory lacked, the layers with one, and the layers whose heaviest pick it lacked (the
recorded picks put each layer's heaviest first). A prompt's piece either a token at a time,
as this document has replayed it, or **a layer at a time as qwen4.rs's batch reads it**: of a
layer, every expert the piece picks outside VRAM is in RAM before the layer is computed (those
RAM lacks read once for the piece; the layer's own stay), and once it is done all but the 158
the piece picked most make room first (`settle`'s `age`); its positions count their uses at the
end. The second is the row "today" of section 2, because it reads what the engine reads: a
read token asks the SSD for 12 to 19 experts there, for 33 to 39 a token at a time. The two
agree within half a point of the picks lacked except at the conversation's start. VRAM 2,560
experts and 8 moves a written token, RAM 8,642, the sessions and groups of the study.

#### 1. The waits today

The replay as the study had it (a piece a token at a time). Of a reply's tokens: the picks
memory lacked, %; layers a token with a pick it lacked; layers a token whose heaviest pick it
lacked, which are the engine's waits:

| a reply's first ... tokens | real1 and real2 | held-read, qa, chat | the five tuning |
|---|---|---|---|
| **every reply**: 50 | 9.75; 24.8; **3.04** | 8.38; 23.5; **1.97** | 6.94; 20.5; **1.64** |
| 200 | 7.10; 20.3; 1.54 | 6.81; 20.1; 1.38 | 6.45; 19.5; 1.24 |
| 600 | 5.76; 17.4; 0.97 | 5.55; 16.9; 1.02 | 5.96; 18.3; 1.06 |
| the whole reply | 5.71; 17.3; 0.82 | 5.64; 17.1; 1.04 | 5.92; 18.2; 1.00 |
| **after a read of under 256 tokens**: 50 | 9.88; 24.6; 3.24 | 7.22; 21.2; 1.37 | 5.84; 18.1; 1.43 |
| 200 | 7.07; 20.1; 1.58 | 5.47; 17.1; 0.91 | 5.48; 17.4; 1.03 |
| 600 | 5.77; 17.4; 0.98 | 4.44; 14.2; 0.68 | 5.27; 16.8; 0.90 |
| **after a read of 256 or more**: 50 | | 10.27; 26.8; **3.29** | 9.99; 26.5; **2.81** |
| 200 | | 8.26; 23.4; 2.29 | 7.43; 21.5; 1.78 |
| 600 | | 6.84; 20.0; 1.78 | 6.15; 18.6; 1.27 |
| **at the conversation's start**: 50 | 9.10; 25.5; 2.02 | 8.91; 25.4; 1.54 | 9.48; 26.4; 1.77 |
| 200 | 7.34; 21.8; 1.33 | 9.23; 25.7; 1.41 | 9.65; 26.6; 1.65 |
| **replies of fewer than 400 tokens, whole** | 6.81; 19.6; 1.29 | 7.18; 21.0; 1.47 | 6.65; 19.9; 1.19 |

The picks lacked are the study's "stood in for" (9.7, 7.1, 5.8, 5.7 on the real ones), so the
replay is the study's. A reply's first 50 tokens wait 1.6 to 3.0 times a token; from its
600th token 0.7 to 1.2. After a long read the first 50 wait twice as often as after a short
one on the two groups that have both.

**Against the engine.** The engine's own count of these waits is its SSD share of a reply's
picks (`KEYHOLE_TURNS`, printed to 0.1%): never waiting, the only picks it reads and waits for
are layers' heaviest. Its running averages of "waiting for reads" (`KEYHOLE_TIMES`) give each
reply's milliseconds by difference. The release check's session, `qwen-lean` (3,800 experts in
VRAM, RAM locked):

| reply | the read before | tokens | waiting, ms a token | SSD, % (waits a token) | stood in for, % | ms a wait |
|---|---|---|---|---|---|---|
| 1 | 1,339, the conversation's start | 78 | 10.96 | 0.3 (1.44) | 8.7 | 7.6 |
| 2 | 2,107 | 78 | 8.30 | 0.3 (1.44) | 7.2 | 5.8 |
| 3 | 634 | 384 | 7.37 | 0.3 (1.44) | 7.5 | 5.1 |
| 4 | 32 | 169 | 5.46 | 0.3 (1.44) | 6.0 | 3.8 |
| 5 | 32 | 83 | 3.40 | 0.2 (0.96) | 5.7 | 3.5 |
| 6 | 157 | 193 | 3.62 | 0.2 (0.96) | 4.8 | 3.8 |
| 7 | 32 | 145 | 1.65 | 0.1 (0.48) | 4.5 | 3.4 |
| **all seven** | | 1,130 | **5.73** | **0.250 (1.20)** | | **4.8; 4.3 less the floor** |
| the five tasks (four lines) | 40 to 158, memory restored | 2,824 | 1.04 | 0.1 (0.48) | 2.2 to 3.6 | 2.2 |

- **The replay counts the engine's waits**: 1.19 to 1.26 a token on the tuning sessions'
  replies of fewer than 400 tokens with 2,560 experts in VRAM and 0.94 with 3,584, for the
  session's 1.20 with 3,800; on the
  real sessions 3 to 7 the engine's are 1.72 to 2.29 a token for replies of under 600 tokens
  and 0.64 to 0.78 for longer ones, the replay's 1.29 and 0.79 on the two recorded.
- **A wait is some 4.3 ms, not 0.5.** All of the session's waiting over its waits is 4.8 ms;
  with no heaviest pick waited for at all a token still waited 0.5 to 0.7 ms
  (`results/writing.md`, the rule "none"), which leaves 4.3. A reply's own figure is 3.4
  to 7.6 ms (each SSD share is ±0.05 points, a sixth to a half of it), and it falls with what
  is stood in for: 7.6 ms at 8.7%, 3.4 at 4.5%, 2.2 in the tasks at 2.9%, some 0.6 to 0.9 ms a
  wait for every point. A read of 2.76 MB takes 0.42 ms alone at 6.5 GB/s: a waited read
  queues behind the reads of the experts stood in for, which never waiting reads in behind
  every layer (30 to 40 a token at a start, 80 to 110 MB). Counted as layers with any pick
  lacked, a wait would be 0.29 ms, but those are not what the engine waits for.
- So a reply's first 50 tokens after a long read wait 3 times a token, some 13 ms of a 30 ms
  token; from the 600th token on about 1, 4 ms.

#### 2. RAM kept through a read

Each rule replayed on every group, a piece a layer at a time. Layers a token whose heaviest
pick memory lacked, over whole replies; then experts read from the SSD a read token, and the
experts a rule had to take against itself (`forced`: nothing else was left):

| rule | short replies after a long read: held-read, qa, chat; tuning | short after a short read: real; held; tuning | short replies, all | long replies (400 or more) | experts read a read token | forced |
|---|---|---|---|---|---|---|
| today, a piece a token at a time (the study's) | 2.30; 1.47 | 1.21; 1.03; 1.01 | 1.29; 1.47; 1.19 | 0.79; 0.81; 0.78 | 39.3; 33.1; 35.1 | |
| **today**, a piece a layer at a time | **2.35; 1.50** | **1.20; 1.10; 1.01** | **1.38; 1.57; 1.26** | **0.80; 0.83; 0.78** | 18.8; 11.9; 13.9 | |
| a read takes only what reads brought or what written tokens left 50 written tokens ago | 2.01; 1.43 | 1.18; 1.07; 1.02 | 1.35; 1.45; 1.26 | | 18.8; 12.8; 14.2 | 0; 0; 0 |
| **the same, 200** | **1.45; 1.30** | **1.16; 1.04; 0.93** | **1.34; 1.27; 1.18** | **0.80; 0.76; 0.73** | 18.3; 12.3; 14.1 | 11; 0; 0 |
| the same, 800 (3,200, and "never used by a written token": the same) | 1.44; 1.30 | 1.16; 1.08; 0.91 | 1.34; 1.29; 1.17 | | 18.0; 12.1; 14.0 | 799; 580; 389 |
| 512 slots for what reads bring, the rest for written tokens | 1.45; 1.26 | 1.18; 1.10; 0.96 | 1.35; 1.36; 1.23 | 0.82; 0.78; 0.76 | 18.4; 12.1; 14.2 | 0 |
| 1,024 slots; 2,048 | | | 1.39; 1.37; 1.28 / 1.47; 1.52; 1.46 | | 18.6; 12.3; 14.2 / 19.2; 12.6; 14.5 | 0 |
| 200 written tokens, a piece a token at a time | | | 1.26; 1.25; 1.13 | | 41.2; 61.2; 42.4 | 386; 183; 0 |

A reply's first tokens after a long read, today and with the rule of 200 (the picks lacked, %;
waits a token):

| | held-read, qa, chat: first 50; 200; 600 | the five tuning: first 50; 200; 600 |
|---|---|---|
| today, a piece a layer at a time | 10.51; 3.40 / 8.33; 2.33 / 6.88; 1.80 | 10.12; 2.99 / 7.42; 1.80 / 6.13; 1.28 |
| a read takes only what reads brought or what written tokens left 200 ago | 6.72; 1.69 / 6.08; 1.36 / 5.35; 1.15 | 8.43; 2.23 / 6.74; 1.47 / 5.71; 1.09 |
| 512 slots for what reads bring | 7.02; 1.69 / 6.26; 1.36 / 5.49; 1.16 | 8.52; 2.06 / 6.73; 1.42 / 5.78; 1.08 |

- **The thesis holds after a long read and has nothing to act on after a short one.** After a
  read of 256 tokens or more the rule halves the waits of the first 50 tokens on held-read, qa
  and chat and takes a quarter on the tuning sessions; a short reply's waits fall from 2.35 to
  1.45 and from 1.50 to 1.30 a token. After a read of under 256 tokens they fall by 0.04 to 0.08:
  such a read brings too few experts to push out what matters. What a reply's start lacks
  there was let go while the reply before was written (the study: 99.6% of it had been used by
  written tokens, 21% was in memory when the reply before ended).
- **It costs the read little and later tokens nothing**: 1 to 3% more experts read a read
  token on two groups and 3% fewer on the real ones (234 and 78 more a read, 0.1 s at 6.5 GB/s;
  135 fewer); from a reply's 601st token on, the same picks lacked and the same waits (0.68,
  1.17 and 0.70 a token). Read a token at a time the same rule would cost the read 5 to 85%
  more: it is the batch's going a layer at a time that leaves the read room (the
  premise).
- **200 written tokens is enough**: 50 keeps too little; 800 and more keep no more and leave
  the reads nothing else 389 to 799 times on a group's sessions.
- **The slots set aside are no better and cost the conversation's start**: 512 gives what 200
  written tokens give after a long read, a little less after a short one, and the first reply
  lacks 12.6 to 13.3% of its first 50 tokens' picks for 10.7 to 11.4, as the first prompt then
  keeps only 512 of its experts. More slots lose more.
- **With 3,584 experts in VRAM** (the release check holds 3,570 to 3,800): short replies 1.12 to
  1.09, 1.17 to 0.96 and 0.94 to 0.89 waits a token; after a long read 1.65 to 1.01 and 1.03 to
  0.93.

#### 3. Verdict

By 4.3 ms a wait, the rule of 200 written tokens against today:

| | real1 and real2 | held-read, qa, chat | the five tuning |
|---|---|---|---|
| a short reply (under 400 tokens), ms a token | 0.04 waits: **0.2** | 0.30: **1.3** (3,584 in VRAM: 0.9) | 0.08: **0.3** (0.2) |
| of those, after a long read | none recorded | 0.90: 3.9 | 0.20: 0.9 |
| of those, after a short read | 0.04: 0.2 | 0.06: 0.3 | 0.08: 0.3 |
| a long reply | 0: 0 | 0.07: 0.3 | 0.05: 0.2 |
| a session, every written token | 0: 0 | 0.15: 0.6 | 0.07: 0.3 |

- **Under 1 ms a token on short replies of a real session's kind, so no build and no design.** Only
  held-read, qa and chat, whose short replies follow long reads more often, reach 1.3 ms, and
  0.9 with the release check's VRAM.
- **The logs of real sessions say the same** (`log ... ssd`, sessions 3 to 7, 153 replies): their
  replies of under 600 tokens wait 1.94 times a token after a read of 256 or more (16 replies,
  4,542 tokens) and 1.77 after a shorter one (49, 11,485). All a read can push out of a short
  reply is that 0.17 a token on a quarter of its tokens: 0.05 a token, 0.2 ms.
- If a wait's cost falls with what is stood in for (section 1), the rule's gains about double:
  0.2, 2.5 and 0.7 ms a short reply's token. Still under 1 ms on a real session's kind.

**What this rule is an instance of** (`docs/prior-art.md`, "Which expert leaves memory" and
"accesses of two kinds"): a replacement policy that keeps one class of accesses from flushing
another's working set. 2Q (Johnson and Shasha, 1994) keeps newcomers in a FIFO of their own so
that a scan does not flush the experts used again; segmented LRU (named there through
llama.cpp's history) has a probation and a protected segment, which the variant with slots
set aside is; S3-FIFO's small FIFO is the same idea; the two classes known in advance are
CLIC's two-class case; and VRAM already has it in this engine, where a piece's trades rank
what written tokens used first (`standing`). Nothing here is new.

#### 4. Seen on the way

- **The engine waits for the heaviest wanted pick, not for the heaviest of those missing.**
  The server's line says "a reply never waits for the SSD but for a layer's 1 heaviest missing
  experts"; PICK marks as held the layer's first-ranked wanted expert (`order[0]`), so a layer
  whose heaviest pick memory holds waits for none of its missing ones.
- **RAM read ahead while the client runs the tool, kept through the read, is worth twice the
  rule.** The study rejected reading ahead when the reply before ends because the read pushed
  those experts out again (7.4% stood in for if they are all there at the first token, 9.0%
  if they come before the read). With the read taking neither them nor what written tokens left
  200 ago, short replies wait 1.20, 1.15 and 1.06 times a token for 1.38, 1.57 and 1.26 (0.96,
  0.88 and 0.80 for 1.12, 1.17 and 0.94 with 3,584 in VRAM), what the study's read-ahead gives
  with every expert there at the first token (1.17, 1.18, 1.04) and more than it gives at the
  drive's pace (1.29, 1.39, 1.16). It helps after short reads too (0.99, 0.91, 0.75 for 1.20,
  1.10, 1.01): it brings back what the reply before let go. By 4.3 ms a wait 0.8, 1.8 and 0.9 ms
  a short reply's token (0.7, 1.2, 0.6); priced by what is stood in for, 1.3, 3.5 and 1.6. It
  costs some 760 to 1,100 reads a reply (the study's count), which must come in the moments the
  engine is idle between a reply and its tool's result: the replay has no clock to say they do.
  Under the line by the first pricing, over it by the second; one rig job with
  `KEYHOLE_SSD_LOG` (`ssdprobe/ssdlog.py`) on the scripted session would say what a wait costs
  and what the drive does between replies.
- **The study's VRAM set where a reply begins adds waits** (1.44, 1.63, 1.28 a token for 1.38,
  1.57, 1.26): its leavers come back into RAM at once and push written experts out.
- **What the start study's "no speed" missed**: it priced RAM's side by a stood-in pick's CPU
  time, and a reply's start pays for its stand-ins in waits for the layers' heaviest picks,
  1.6 to 3.4 a token at some 4 ms each, which is where the session's fifth goes; but for RAM
  kept through a read it was nearly right, because what a short reply's start lacks after a
  tool's tail was lost while the reply before was written, not while the read went through.

#### Not tested

- Nothing on the rig. The milliseconds a wait come from one session run's running averages
  and SSD shares printed to 0.1%; the floor of 0.5 to 0.7 ms from runs of 2026-11-26.
- The replay has no clock and exact mode's picks: never waiting's picks, the reads of the
  experts stood in for and when they arrive, and a read held from its start are not in it.
- The piece a layer at a time leaves out a long piece's read-ahead of each position's next
  guesses (`ahead`, aged when wrong) and the scratch's reads; both take RAM's slots during a
  read, so today's after-long-read starts may lack more than replayed.
- The rows after a long read rest on 6 replies of held-read, qa and chat and 3 of the tuning
  sessions; the two real sessions recorded have none.
- VRAM 2,560 and 3,584 only; RAM 8,642 only; the half-life and the 158 kept a layer as the
  engine has them.
- No control was run.

## A served token against the benchmark's: where the difference goes

### What a read that a token waits for costs: the drive's own time, not the line's

**Status:** a study of 2026-11-27. Twelve rig jobs, each
run once; outputs and the jobs' scripts in `results/cache/qwen-drive/` (not shipped). Not
repeated. What stays in the engine is the drive's log (below); no rule of the store changed.

**The question.** Never waiting, the release check's session waited 5.73 ms of a 29 ms token for reads (a
real session, by the reading of its timing lines: 3.46 ms a token over 83,730 tokens at 6.0% stood in for). The study of a
reply's waits (`results/archive/placement-history.md`, last section) put that on 1.2 waits a token, 4.3 ms a wait, where an expert
alone takes under a ms. The thesis: a waited read is first in the line but finds every thread busy with reads of
experts stood in for and then shares the drive with seven of them; with reads ahead held to the few in flight
that the drive's rate needs, and threads kept for what a token waits for, a wait would cost about a ms.

**In short.**

- **The mechanism is there, the cure is not.** A read asked for now finds all 8 threads at work in 88% of the
  cases and 126 reads in the line, waits 0.39 ms for a thread and then takes 1.72 ms in the drive beside 5.6
  reads ahead (1.07 ms with none beside it). But this drive's rate needs the depth, and a read's time grows with
  it: every rule that made the waited read faster or the next token's experts earlier took more from the reads
  ahead than it gave, and the token then waits for those.
- **A wait is 2.2 ms, and there are 2.1 a token, not 1.2**: 1.25 for an expert asked for now (the layer's
  heaviest missing pick) and 0.88 for experts read ahead that are still on their way. The mode counts an expert
  as held from the moment its read is asked for, so the next token's router picks what the last token stood in
  for, and the token waits for it; the engine's shares count those picks as RAM's.
- **Two regimes.** While a reply stands in for 7 to 9% of its picks, 43 to 50 experts a token are read ahead
  (120 to 138 MB) and the drive is busy 88 to 98%: the token's time there is the drive's time for what is read
  ahead, 5.4 to 9.5 ms a token of it in waits. At 4 to 6% the drive is busy 76 to 88% and a token waits 1.7 to
  2.5 ms.
- **What moves it is not the store's**: fewer reads ahead, or another rule for what counts as held. Two trials
  of that follow this section.

#### The measurement

`KEYHOLE_SSD_LOG=FILE` now leaves its file when a server is killed, as every session's is (it was written only
when the store was dropped, so no served session ever had one): the records go to the file where each position
ends. Each read says whether it was asked for now, moved to the front when something waited for it, or waited
for; each wait says for how many slots and reads; each position's end is marked, and `ssdprobe/ssdlog.py` takes
the tokens written one at a time from those (a position whose end is more than 10 ms from its neighbours').

```
MAIN=<the repository>; D=results/cache/qwen-drive      (from the repository's root)
bash $MAIN/rig.sh NAME 170 bash $D/build.sh raw1 raw2 raw3 raw4 raw5 raw6 raw8          # the build; the drive by reads in flight, 2 s each
bash $MAIN/rig.sh NAME 60 ssdprobe/target/release/ssdprobe.exe MFLASH --secs 2 raw8 raw12 raw16 raw24 raw32
[KEYHOLE_NEWEST=1] [KEYHOLE_BEHIND=N] bash $D/session.sh NAME                           # the session, pinned; the switches only at commit 20a147b
python -I ssdprobe/ssdlog.py $D/NAME.ssd                                               # the waits by kind, the drive, by reply
python -I $D/room.py $D/NAME.ssd $PWD/ssdprobe                                         # the waits for a pick apart from those that made room
python -I $D/earned.py $MAIN/results/cache vram=3584                                   # the count of reads ahead that are picked again (no rig)
```

The session is `lab/session.py session` as the launchers serve it (never waiting, effort medium, `--vision`,
`KEYHOLE_TURNS=1 KEYHOLE_TIMES=1`), with **the hot set pinned** (`--vram-gb 9`: 3,255 experts; unpinned it is
3,570) so that every run writes the same text: all four pinned runs wrote the same 1,670 tokens with the same
shares of picks reply by reply, so the stand-ins and the reads asked for now are equal by construction and only
the milliseconds and the waits for experts on their way differ.

**The drive today**, on the model's file, random matrices of 0.92 MB (`ssdprobe rawN`):

| reads in flight | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GB/s | 1.15 | 2.43 | 3.14 | 3.59 | 3.93 | 4.16 | 4.43 (4.06, 4.54, 4.70) | 4.82 | 4.84 | 4.82 | 4.80 |
| ms a read | 0.80 | 0.76 | 0.88 | 1.03 | 1.17 | 1.33 | 1.66 | 2.29 | 3.05 | | |

`store.rs` said of its 8 readers that expert-sized reads stop getting faster past 3 in flight. Today 3 give
3.14 GB/s and 8 give 4.4 to 4.7, and from 12 on nothing more comes. The comment now says so.

**The session as it is** (`a-today`, 1,670 tokens at 32.4 tok/s, 31.06 ms a token by the log):

| | |
|---|---|
| waits a token; ms waited a token (the engine's own line over replies 1 to 7: 5.41) | 2.13; 4.76 |
| for an expert asked for now: a token; ms each (until its last read had a thread; that read in the drive) | 1.25; 2.23 (0.37; 1.85) |
| for experts on their way: a token; ms each; how long before their read was queued | 0.88; 2.24; a median 51 ms |
| a read asked for now: queued to taken; taken to done | 0.39 ms; 1.72 ms |
| what it finds: threads at work; reads in the line; reads ahead in flight beside it | 7.4 (all 8 in 88%); 126; 5.6 |
| taken to done by the reads ahead beside it: none (3% of them); 1 or 2; 3 to 5; 6 to 8 | 1.07; 1.09; 1.74; 1.75 ms |
| experts a token: asked for now; read ahead | 1.25; 36.4 (104 MB) |
| a read ahead: queued to taken | a median 10.6 ms, 70 ms at the 90th of a hundred |
| the drive: busy; its rate then; 6 to 8 reads in flight | 87% of the writing time; 3.86 GB/s; 76% of the time |

| reply | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| tokens | 110 | 93 | 384 | 140 | 73 | 317 | 264 | 289 |
| stood in for, % | 7.9 | 8.4 | 8.7 | 7.3 | 6.1 | 4.3 | 4.1 | |
| experts read ahead a token | 46.1 | 48.2 | 49.7 | 43.0 | 37.2 | 28.8 | 27.6 | 24.1 |
| the drive busy, % | 96 | 98 | 94 | 88 | 88 | 81 | 79 | 76 |
| waits a token: asked for now; on their way | 1.36; 1.42 | 1.82; 2.12 | 2.01; 2.13 | 2.01; 0.91 | 0.82; 0.14 | 0.85; 0.24 | 0.78; 0.27 | 0.63; 0.03 |
| ms waited a token | 6.56 | 9.20 | 9.45 | 5.35 | 1.77 | 2.33 | 2.49 | 1.65 |
| the same with reads ahead held to 5 | 9.75 | 13.70 | 12.13 | 8.76 | 5.01 | 2.24 | 2.14 | 1.44 |

#### The rules tried, each in the same session

The switches were for the study and are gone again (they are at commit `20a147b`: `KEYHOLE_BEHIND=N`: a read
that nothing waits for starts only while nothing is waited for and fewer than N of its kind are in flight;
`KEYHOLE_NEWEST`: the newest read ahead first; and, without a switch, the reads of an expert that RAM pushes out
before a thread has taken them are not made).

| | today | the newest read ahead first | newest first, such reads not made, held back during a wait (N = 8) | held to 5 in flight and held back during a wait |
|---|---|---|---|---|
| ms waited a token | **4.76** | 5.17 | 5.52 | 6.16 |
| the engine's own "waiting for reads", replies 1 to 7 | 5.41 | 4.53, and 1.33 more asking for the admitted | 6.37 | 7.08 |
| waits a token for an expert asked for now; ms each | 1.25; 2.23 | 1.25; 2.17 | 1.25; 2.18 | 1.25; **1.54** |
| for a pick of an expert on its way; ms each | 0.87; 2.24 | 0.67; 2.33 | 1.18; 2.35 | **2.37**; 1.76 |
| to make room (an expert pushed out, its read still in the line, waited for and thrown away) | 0.00 | 0.39; 2.26 | 0.00 (1.70 experts a token left that way, 4.22 reads a token not made) | 0.04 |
| a read ahead, queued to taken: median; 90th | 10.6; 70 ms | 0.70; 13.6 | 0.92; 12.9 | 33.6; 170 |
| reads in the line when a read is asked for now | 126 | 78 | 127 | 260 |
| written, tok/s; ms a token by the log | 32.4; 31.06 | 33.2; 30.35 | 32.8; 30.68 | 32.3; 31.09 |
| the prompts read, s | 46.3 | 51.2 | 52.0 | 47.9 |

- **Reads ahead held to five in flight, the other threads kept for what is waited for** (the thesis's cure): the
  waited read starts at once and takes 1.48 ms, a wait 1.54 ms for 2.23. But five in flight give the drive 3.93
  GB/s where the session's reads ahead take 3.4 to 3.9: they fall behind (260 in the line, queued 64 ms on
  average for 25), and a token waits 2.37 times for experts on their way where it waited 0.87 times. Replies 1 to
  5 wait 2.7 to 4.5 ms a token more, replies 6 to 8 wait 0.1 to 0.35 ms less. Fewer than five would starve them
  further; a waited read is quick only beside two or fewer others, where the drive gives 2.4 GB/s.
- **Reads ahead held back while a read is waited for** does not shorten the wait (2.18 ms for 2.23): the 5.7
  already in flight take their 1.7 ms, and none can be taken back.
- **The newest read ahead first** brings what the last token stood in for sooner (queued to taken a median 0.7
  ms for 10.6), and the picks of experts on their way fall from 0.87 to 0.67 a token. But what sinks is picked
  later after all (its read queued a median 80 to 117 ms before, up to seconds), RAM pushes experts out whose
  read never started, and a prompt's pieces, which ask for their experts in the order pushed, read 10% slower.
- **More readers** would give 4.8 GB/s for 4.4 to 4.7 and 2.3 ms a read for 1.7: not tried in a session.

So the store stays as it is. The gain of the best rule is under zero over the session and 0.1 to 0.35 ms a
token in its cheap half: under the 0.5 ms set beforehand for keeping any of it.

#### Do the reads ahead earn their place? (a replay, no rig)

`earned.py`: lab/qstart.py's replay of recorded routing (a piece a layer at a time, 3,584 experts in VRAM, RAM
8,642, exact mode's picks), with a count of what becomes of every expert read into RAM behind a written token:

| of the experts ... | a written token | picked again within 1; 2; 5; 50; 500 written tokens, % | RAM lets go before any pick, % |
|---|---|---|---|
| stood in for and read behind the token: real1 and real2; held-read, qa, chat; the five tuning | 22.1; 21.3; 22.3 | 13.2, 15.4, 20.7, 46.3, 56.3; 14.7, 17.4, 23.9, 53.2, 62.1; 15.8, 18.4, 24.1, 50.1, 58.7 | **43.2; 35.4; 37.9** |
| taken out of VRAM by a move and read back | 7.9; 7.9; 8.0 | 2.6, 3.9, 7.4, 38.2, 69.3; 2.4, 3.6, 6.7, 28.5, 50.2; 2.9, 4.3, 8.1, 34.5, 54.6 | **29.7; 46.5; 39.9** |

More than a third of what is read ahead is never used, 11 to 13 of 30 experts a token. But neither way of
dropping those holds the stand-ins: admitted only at its second miss (`--wanted 2`), every expert that is picked
again (57 to 62% of 22 a token) is stood in for once more, about 12.8 picks a token or 2.7 points on today's 6;
and a read dropped for having waited too long in the line would make what RAM holds depend on the drive's speed
(two runs would no longer write the same), while under today's order a read ahead waits two tokens at most.

#### What is kept, and its checks

`engine/src/store.rs`: the log as above, `READERS`' comment; the line and every rule as main has them.
`ssdprobe/ssdlog.py`: reads the log in both forms.

| check | result |
|---|---|
| the unit tests | 83 passed |
| Qwen `verify --still`; with moves | all 2,208 picks, KL 1.3e-9, `f6619eb5c28cdb77`; `17824bbef4fa73ec` |
| gpt-oss: 20b in VRAM; 20b on the CPU; 120b | all 3,840, 3,840 and 864 picks the same; KL 2.4e-7, 2.4e-7, 3.2e-7 |
| exact mode's speed (the `--still` gate's 46 tokens): this build; main's, in one job | 16.96 tok/s, SSD 33.2 ms a token; 16.32, 35.7 |
| the code reply (1,354 tokens read, 200 written, pinned at 9 GB, the same text): main's then this build | read 99.6 and 102.0 tok/s; written 42.99 and 41.73 tok/s; waiting for reads 1.60 and 2.06 ms (0.29 and 0.47 picks a token on their way) |
| the same, this build then main's | read 100.0 and 75.6; written 41.85 and 30.47; waiting 1.93 and 9.90: something else had the drive during main's run |
| the session unpinned, as the launchers run it (3,570 experts in VRAM; 1,264 tokens, another text), this build | 31.0 tok/s; a token waits 2.88 times, 6.70 ms (the engine's line, replies 1 to 7: 7.07): 1.44 for an expert asked for now at 2.35 ms, 1.45 for experts on their way at 2.30 ms; the drive busy 94%, 41.9 experts read ahead a token; the drive's 8-in-flight rate in the two seconds before: 1.16, then 4.12 GB/s |

The store's code differs from main's only where the log is kept (off unless `KEYHOLE_SSD_LOG` is set), so the
1.2 tok/s between the two builds' code replies is the drive's: the same text, the same reads, and 0.29 against
0.47 picks a token that found their expert still on its way. One clean pair does not show that; a
repeat in alternation would.

#### Not tested

- Every number is one run. The drive was not ours alone all night: one run of main's lost a quarter of its
  speed to something else on the drive, and one probe saw 1.16 GB/s for a second.
- The lighter weights (`qwen-lean`), which a real session ran; a context past 5,700 positions; replies
  past 384 tokens; the session at temperature 1.
- gpt-oss's speed: only its gates. `lab/sim.py` is unchanged: no tier rule moved, and its clock already models
  one line of eight readers.
- The rules were tried with eight readers only, each in one form: no cap but 5, no cap without holding back,
  holding back alone only together with newest-first.
- No control was run.

### Two trials outside the store: fewer moves a token, and an expert held later

**Status:** the same study, after the section above; seven more rig jobs, each run
once but where said. Nothing of either is in the engine: the first is a flag that exists, the second was a
switch for the trial and is gone again (commits `963e364` and `c53c901`). Not repeated.

**In short.** Neither is something to make a default. **Fewer moves** take reads off the drive and experts out
of VRAM: 4 a token for 8 give a session of short replies 7% (33.3 tok/s for 31.0 and 31.1; its first three
replies 10 to 13%) and cost a long reply 4% (35.8 for 37.4). **An expert held only from the second token after its
read was asked for** changes nothing in what a token waits (4.71 ms for 4.76) and stands in for 0.4 to 1.8 points
more picks: the pick comes a token later and its expert is still on its way; from the fourth token it is worse
on every count.

#### The moves a token (`--moves N`; today 8 never waiting)

A move takes a token's pick from RAM into VRAM and reads the expert that leaves VRAM back into RAM: 8 of some
30 reads ahead a token, of which a third to a half are never picked again (the section above). The scripted
session as the launchers run it, **not pinned** (3,570 experts in VRAM at every load; two runs then write the
same text, as the two at 8 show), and the two long replies of `lab/session.py long` (1,500 tokens each, from
the warm-up's start):

```
bash $MAIN/rig.sh NAME 175 bash $D/job.sh NAME [--moves N]              # the session, with the drive's log
WHAT=long bash $MAIN/rig.sh NAME 178 bash $D/job.sh NAME [--moves N]    # the two long replies
python -I $D/moves.py $MAIN/results/cache vram=3584                     # the replay: the same recorded text at 8, 4, 2, 0 moves (no rig)
```

| the session | 8 | 8 again | 4 | 2 |
|---|---|---|---|---|
| tokens written (the texts part in the fourth reply, at 2 in the first) | 1,264 | 1,264 | 1,716 | 1,429 |
| written, tok/s | 31.0 | 31.1 | **33.3** | 33.5 |
| its first three replies, tok/s | 30.2, 30.3, 26.1 | 30.5, 32.2, 26.4 | 33.9, 35.2, 28.8 | 32.1, 33.1, 28.2 |
| VRAM's share of picks, replies 1 to 7, % | 56.2, 68.4, 50.5, 49.2, 57.9, 62.2, 62.5 | the same | 53.1, 68.1, 47.1, 55.4, 57.6, 54.0, 55.1 | 50.9, 67.4, 45.2, 59.0, 57.5, 59.7, 61.3 |
| stood in for, replies 1 to 7, % | 8.0, 8.2, 9.0, 9.2, 5.9, 4.6, 5.3 | the same | 8.0, 7.8, 8.6, 6.0, 5.1, 7.1, 6.2 | 7.4, 7.6, 8.5, 6.2, 5.8, 4.5, 5.0 |
| experts read ahead a token; the drive busy | 41.9; 94% | 41.9; 94% | 36.1; 85% | 31.7; 84% |
| waits a token; ms waited a token | 2.88; 6.70 | 2.95; 6.77 | 2.16; **4.27** | 1.86; 4.10 |
| for an expert asked for now: a token, ms each | 1.44, 2.35 | 1.44, 2.32 | 1.38, 1.94 | 1.28, 2.18 |
| for experts on their way: a token, ms each | 1.45, 2.30 | 1.51, 2.28 | 0.77, 2.05 | 0.58, 2.24 |
| ms waited a token in replies 1 to 3 | 7.76, 9.13, 11.29 | 7.58, 7.63, 11.16 | 3.74, 4.85, 7.32 | 4.57, 6.07, 7.27 |
| the engine's lines, replies 1 to 7, ms a token: waiting for reads; the experts that are there; the moves | 7.07; 10.41; 0.98 | 7.08; 10.29; 0.98 | 4.69; 11.18; 0.59 | 4.54; 11.04; 0.45 |

| two long replies | 8 | 4 |
|---|---|---|
| written, tok/s | **37.5, 37.2** | 35.8, 35.8 |
| VRAM's share of picks; stood in for, % | 62.7, 62.3; 5.9, 6.0 | 56.5, 57.1; 6.3, 6.3 |
| experts read ahead a token; the drive busy | 36.5; 92% | 34.3; 92% |
| waits a token; ms waited a token | 1.57; 3.15 | 1.40; 3.01 |
| the engine's lines, ms a token: waiting for reads; the experts that are there; the moves | 3.16; 9.05 to 9.10; 0.99 | 2.95 to 3.01; 10.27 to 10.34; 0.57 |
| a token on the GPU's clock, ms | 25.7 | 26.8 |

| the replay, the same recorded text | 8 | 4 | 2 | none |
|---|---|---|---|---|
| VRAM's share of written picks, %: real1 and real2; held-read, qa, chat; the five tuning | 64.1; 63.0; 60.5 | 60.3; 58.2; 55.5 | 56.2; 52.4; 50.1 | 15.3; 28.9; 33.3 |
| picks memory lacked, % | 4.73; 4.60; 4.81 | 4.77; 4.56; 4.82 | 4.80; 4.55; 4.86 | 5.79; 4.80; 5.20 |
| experts a written token read back after a move | 7.9 | 4.0 | 2.0 | 0 |

- **Where the drive is the limit, fewer moves win**: in the session's first replies 46 to 51 experts a token
  are read ahead and the drive is at 96 to 99%; with 4 moves a token waits 3.7 to 7.3 ms there for 7.6 to 11.3,
  half as often or less for experts on their way, and writes 10 to 13% faster although VRAM serves 0.3 to 3.4 points fewer
  picks.
- **Where it has room, they lose**: a long reply waits 0.15 ms less and computes 1.3 ms more on the CPU, VRAM's
  share 6 points lower (the replay: 3.8 to 5.0 points over whole sessions, the stand-ins the same).
- **2 moves** give the session nothing over 4 and cost VRAM twice the share.
- So no number is better than 8 everywhere, and the launchers' value should stay. What the two halves suggest
  and nothing here tried: fewer moves only in a reply's first tokens after a read, counted in tokens so that
  runs repeat. The replay can say what that costs VRAM before the rig is asked.

#### An expert read behind a token counts as held only from the N-th token after (`KEYHOLE_HELD_AFTER=N`, at commit `963e364`)

The mode counts an expert as held from the moment its read is asked for; the routers' mask says so, the next
token picks it, and if its read has not arrived the token waits: 41% of the session's waits. The switch left
such an expert out of the mask until the N-th step after its read was asked for (by the calls alone, so two
runs still write the same; unset, the mask was what it is). The pinned session of the section above; the
output changes with the switch, so the texts differ:

```
BUILD=1 KEYHOLE_HELD_AFTER=2 bash $MAIN/rig.sh NAME 178 bash $D/job.sh NAME --vram-gb 9
```

| | today | from the 2nd token after | from the 4th |
|---|---|---|---|
| tokens written; tok/s; ms a token by the log | 1,670; 32.4; 31.06 | 1,583; 33.9; 29.68 | 1,728; 28.6; 35.07 |
| stood in for, replies 1 to 7, % | 7.9, 8.4, 8.7, 7.3, 6.1, 4.3, 4.1 | 8.8, 9.9, 9.1, 6.9, 7.9, 4.9, 5.1 | 10.4, 11.1, 12.5, 12.2, 15.2, 6.5, 5.6 |
| VRAM's share, replies 1 to 7, % | 54.8, 65.3, 50.0, 54.5, 63.9, 61.9, 64.6 | 55.1, 64.9, 50.1, 61.5, 62.1, 64.9, 59.1 | 55.9, 65.4, 50.3, 57.0, 38.7, 54.0, 61.2 |
| waits a token; ms waited a token (the engine's line, replies 1 to 7) | 2.13; **4.76** (5.41) | 2.12; **4.71** (5.20) | 3.86; 8.97 (6.19) |
| waits a token for experts on their way; their read queued before, median | 0.88; 51 ms | 0.87; 83 ms | 2.22 |
| those, reply by reply | 1.42, 2.12, 2.13, 0.91, 0.14, 0.24, 0.27, 0.03 | 1.63, 2.45, 1.62, 1.03, 1.03, 0.06, 0.06, 0.04 | 1.29, 2.44, 3.26, 4.70, 3.24, 0.21, 0.17, 0.05 |
| ms waited a token, reply by reply | 6.56, 9.20, 9.45, 5.35, 1.77, 2.33, 2.49, 1.65 | 8.20, 10.51, 7.75, 4.77, 4.54, 1.91, 1.97, 1.29 | 6.53, 10.73, 13.53, 14.93, 12.40, 3.22, 1.78, 2.02 |
| experts read ahead a token; the drive busy | 36.4; 87% | 37.1; 89% | 47.0; 95% |

- **Held a token later, the pick comes a token later.** An expert the router wanted at one token it wants at
  the next two as well; kept out of the mask for one of them, it is picked at the other, and where the waits
  are (the drive busy 94 to 99%; the awaited read was queued a median 83 ms before) it is still on its way:
  0.87 waits a token for 0.88. Where the drive has room they do go (0.06 a token for 0.24 to 0.27), and there
  they were few. The price is paid everywhere: 0.4 to 1.8 points more picks stood in for in six of seven replies.
- **From the fourth token** the session is worse on every count (8.97 ms waited a token, 10 to 15% stood in
  for, 28.6 tok/s): an expert kept from the routers is wanted and stood in for again and again, and more are
  read ahead (47 a token for 36).
- The 1.5 tok/s that the second column has over the first is the text's, not the switch's: its fourth reply is
  195 tokens at 61.5% from VRAM where today's is 140 at 54.5%, and the CPU's experts take 9.99 ms a token for 10.94.
- So the mode's distance from exact with the switch was not run: there is no gain to weigh it against.
- What would take those waits is not deciding by the calls: a pick whose expert has not arrived stood in for,
  which costs about the waits themselves in stand-ins (0.9 picks a token, 0.2 points) and makes two runs differ
  with the drive's speed. Not built; it is a change of the mode's rule and of what the checks rest on.

#### Not tested

- Each row is one session but the two at 8 moves; the long replies start from the warm-up's memory, which is
  hard on few moves; no session of a real session's length, no lighter weights.
- 4 moves at a reply's start only; any number between 4 and 8.
- The mode's distance from exact with either trial (the moves do not change the rule, only where experts are).
- No control was run.

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### Counting an expert once a pass in the moves' rule: more RAM reads, not fewer (2026-12-13, replayed, not built)

Writing on UD-Q5_K_M at a long context's load waits for the CPU's RAM experts: in a real session of Claude Code on the
engine (the app's load for 262,144, `KEYHOLE_TIMES=1`) the GPU was idle until the CPU's sums for 161.5 s of the 656.6
s in which it wrote 99,873 tokens (its hand-off tables), 125.5 s of it in layers with 6 or more RAM experts. The CPU
reads a RAM expert once a run, whatever the number of the run's positions that picked it (`cpu::experts_many`; that
session's log: 22 us a call and some 43.5 us an expert), but the moves count a pick a position (`tiers::Recent`: each
use counts 1 and fades to half in 32 tokens, fed once for each position that stays): an expert five positions of one
pass picked counts 5. Counting it once a pass would weigh what it costs the CPU. And the moves never see the positions
a pass takes back, which the CPU computes all the same (the replies below checked 7,177 to 7,523 positions for 6,000
tokens written).

**What was recorded.** `engine run ... --passes OUT.bin` (`engine/src/qwen4/foresight.rs`, `Passes`; off unless given)
writes, while the reply is written, every run of the model: the experts VRAM holds as its layers find them (after the
moves that arrive late land, and after the context's keys make room), every position's picks (the ones taken back
too), the positions that stay, and each call of the moves (`trade_plan`) with its pairs. It sets no `record`: the run
computes what it computes without it. `lab/placement.py` replays the moves' rule on it, as the engine has it: `Recent`
in f32, a call a run over the positions that stayed, a position at a time, its picks counted and then `trades` (a
layer's RAM pick used most lately for its VRAM expert used least lately, where it leads by more than 2; 8 a position,
the largest leads first; 64 a call), the one leaving VRAM gone at once and the one coming VRAM's at the second run
after its call (`Late`), neither a candidate meanwhile.

```
# One rig job each. UD-Q5_K_M at the app's load for 262,144: --ram-gb 20, of which KEYHOLE_KVRAM's old keys take
# 3.69 GB and the store 16.3 (7,047 experts), as in the session (--ram-gb 16 leaves the store 12.3 GB, 5,318
# experts, too few for the moves to arrive late: 2 a position, at once).
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_REJECT=1 KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 KEYHOLE_WARM=share \
  $E run $MU5 $C/qwen4-35b/warm-wiki-1200.bin PROMPT --tokens 6000 --ctx 262144 --ram-gb 20 --head $HEAD4Q --draft 8 --passes OUT.bin
# code: PROMPT $F/qwen-code-prompt.bin (1,354 tokens), the most likely token
# chat: PROMPT $C/qwen-keep/chat.bin (10,000 tokens), --temperature 1 --top-p 0.95 --top-k 20 --seed 1
# chat at 8 GB: the chat's command with --vram-gb 8, for about the 3,432 experts VRAM keeps at a full context's load
python -I lab/placement.py OUT.bin [OUT.bin ...] --more
```

| | code | chat | chat at 8 GB |
|---|---|---|---|
| experts in VRAM at the load | 4,126 | 3,921 | 3,475 |
| written | 175.01 tok/s | 153.24 tok/s | 176.72 tok/s |
| runs (positions checked) | 1,725 (7,523) | 2,032 (7,177) | 1,558 (7,428) |
| the written picks from RAM, the engine's line | 10.7% (SSD 0.0%) | 15.9% (0.0%) | 15.6% (0.0%) |
| the GPU idle until the CPU's sums, its hand-off table | 895 us a token | 1,430 | 1,399 |

**The replay against the engine.** From the engine's own state at each call (its VRAM, the experts on their way, its
`Recent`), the replayed rule chose the engine's pairs at 1,724 of 1,724 calls of the code reply (27,489 pairs), 2,031
of 2,031 of the chat (34,994) and 1,556 of 1,557 at 8 GB (25,999 of 26,000 pairs). VRAM's experts at each run follow
from the run before's and the engine's moves at 1,721 of 1,724 runs, 2,028 of 2,031 and 1,554 of 1,557; the other three
of each are where the context's keys took a buffer's slots (`make_room`: 20 experts left VRAM, and the moves on their way
landed a run early, `copied`), which the replay takes from the recording. Replayed alone from the first run's VRAM,
the engine's rule then holds the engine's VRAM at every run (no expert differs; at 8 GB one at most), and leaves the CPU
the engine's RAM experts to the third decimal (35.374, 48.689 and 48.794 a written token, for 48.793). Its share of the
picks from RAM is the engine's line (10.77%, 15.91%, 15.64%), and its layers with 6 or more RAM experts by run length
are the hand-off table's within its rounding (runs of 8: 42.0% and 42.0% on the code, 73.8% and 73.8% on the chat; runs
of 4: 11.4% for 11.5%, 25.7% for 25.8%). The GPU's idle, priced a layer at a time as the larger of the CPU's experts (22
us and 43.5 us an expert) and the GPU's (31 us and 2.9 us a VRAM expert, the session's fits), comes out 8%, 7% and 17%
above the measured idle (967, 1,535 and 1,640 us a token): a measure between rules, not of time.

**The rules.** Each from the same first VRAM, with the engine's budget (8 moves a position, 64 a call, arriving late),
fade (half in 32 tokens) and lead (2) but where named. "w = W": an expert's first pick of a call (a run's positions that
stayed) adds 1, each further pick W: w = 0 counts it once a pass. "Taken back": what the positions a run took back do;
"once", an expert only they picked adds 1 at the call's end; "counted", each adds its picks as a position that stayed,
but the clock counts only the tokens written, and moves nothing; "each", each also moves as a position that stayed.
Moves a written token, and RAM experts a written token against the engine's rule:

| rule | code | chat | chat at 8 GB |
|---|---|---|---|
| per pick (the engine's) | 4.58; 35.374 | 5.83; 48.689 | 4.33; 48.794 |
| w = 0.5 | 4.31; +0.35% | 5.57; -0.15% | 4.05; +0.88% |
| w = 0.25 | 4.10; +0.84% | 5.38; +0.15% | 3.89; +1.58% |
| **once a pass (w = 0)** | 3.79; **+2.01%** | 5.08; **+0.78%** | 3.75; **+2.70%** |
| once a pass, taken back once | 4.33; -1.91% | 5.44; -1.05% | 4.02; -2.89% |
| per pick, taken back once | 5.01; -3.16% | 6.08; -1.62% | 4.54; -4.09% |
| per pick, taken back counted | 5.04; -3.25% | 6.09; -1.77% | 4.54; -4.34% |
| per pick, taken back each | 5.64; -6.17% | 6.74; -4.42% | 5.09; -7.95% |
| once a pass, taken back each | 4.74; -4.39% | 5.88; -3.09% | 4.36; -6.19% |
| per pick, 16 moves a position | 4.85; -2.63% | 6.71; -4.04% | 4.74; -5.22% |
| per pick, lead 1 | 7.03; -1.08% | 7.34; -0.19% | 6.60; -0.87% |
| per pick, half in 16 tokens | 3.89; +1.56% | 5.42; +1.40% | 4.18; +1.88% |
| per pick, half in 64 tokens | 4.59; -0.04% | 5.43; -0.03% | 3.87; -0.04% |
| taken back each, lead 1 | 8.41; -7.50% | 8.53; -4.59% | 7.87; -8.42% |
| taken back each, lead 4 | 2.45; +3.16% | 3.55; +3.01% | 2.62; +1.39% |
| taken back each, half in 16 | 5.01; -5.19% | 6.42; -3.55% | 5.22; -6.22% |
| taken back each, half in 64 | 5.30; -5.71% | 6.00; -3.93% | 4.31; -7.62% |
| taken back each, 4 moves a position | 4.31; +1.72% | 4.43; +5.38% | 3.93; +2.66% |

A set fixed in hindsight for the whole reply, with no moves (each layer's most picked, as many as VRAM held at the first
run), leaves the CPU 47.664, 62.108 and 69.427 RAM experts a written token ranked by picks, 47.097, 61.474 and 68.687
ranked by the runs that picked them: by runs 1.0 to 1.2% fewer, and both 26 to 42% more than the moves.

**What it says.**

1. **Counting an expert once a pass reads more, not less:** +0.8 to +2.7% RAM experts a written token, with 13 to 17%
   fewer moves. An expert several positions of a pass picked is picked again by the passes after it: within a half-life
   of 32 tokens the further picks are the locality the moves live on, and the cost's unit (a pass) predicts the next
   passes' less well than the picks do. Between the two, w = 0.5 and 0.25 land within -0.2 to +1.6%.
2. **What the moves do not see costs more: the positions taken back.** Their picks counted as positions that stayed,
   RAM's experts a written token fall 1.8 to 4.3%; moving on them too, 4.4 to 8.0%. But that also makes 16 to 23% more
   moves a token, and the engine's own rule given 16 moves a position for 8 (6 to 15% more moves a token) falls 2.6
   to 5.2%: on the chat at the app's load most of it is the moves' number (-4.04% at 6.71 moves a token for -4.42% at
   6.74). 16 moves a step for 8 was measured before: RAM's share of the picks 10% lower at 3,955 experts
   in VRAM, and the writing no faster, its planning and packing longer
   ([negative-results.md](../../docs/negative-results.md), "16 moves a step for 8, where they arrive late").
3. **In time, the best rule at the app's load ("per pick, taken back each") is worth about 1.3%.** It leaves the CPU
   100 and 98 us a token less of its experts (1,655 for 1,756 on the code, 2,257 for 2,355 on the chat), and the GPU,
   by the idle model scaled to the measured idle, about 76 and 82 us a token less of 5,714 and 6,526; at 8 GB about
   137 us of 5,659 (2.4%). That is before the cost of its 0.8 to 1.1 more moves a token (each packed from RAM, 2.30 MB,
   beside the next run, and copied over the card's link).

**Not built.** No rule cut RAM's experts a written token by 5% on both texts at the app's load: counting once a pass,
the rule asked about, read more; the best, the positions taken back counted and moved on, 6.17% on the code and 4.42%
on the chat, with 23% and 16% more moves, inside a measured record of more moves that did not pay. `--passes` and the
replay stay for the next rule.

**Not checked:** a real session's own recording (these are replies of 6,000 tokens after prompts of 1,354 and 10,000;
`--vram-gb 8` stands in for a deep context's count of VRAM experts, not for its other parts); the time of the moves
themselves (the replay counts them); the bits of the picks under another placement (a pick at a near tie may move when
an expert is computed elsewhere; the replay holds the recorded picks); the experts RAM did not hold (up to 960 at the
code's first runs, read from the drive when picked: the replay treats every expert VRAM lacks as RAM's, which the
engine's pairs agreed with at every call but one); the half-life and `LEAD` beyond the values in the table, each
alone; Flash-Next and the other files. Recordings in `results/cache/placement/` (not shipped).

#### Two losing rules together, priced in time before building (2026-12-13, later)

Counting once a pass reads more but moves less; moving on the positions taken back reads less but moves more. Together
("once a pass, taken back each") the table above gives 4.39%, 3.09% and 6.19% fewer RAM experts a written token with
0.7 to 3.5% more moves, the way two parts of the CPU's call (its wake-ups shared, a task a thread) each lost alone and
won together. Before building it, it was priced in time with the replay's own model, with "once a pass, taken back
once" beside it, against a bar set first: about 1% of a written token at the app's load.

The first recordings were not kept, so the three replies were recorded again with the commands above on release
0.1.11's engine. The chat at 8 GB followed the first recording run for run (48.793 RAM experts a written token, 177.84
tok/s); the code reply and the chat parted from theirs (the code reply 1,075 runs for 1,725 at 236.02 tok/s, the chat
2,421 runs for 2,032 at 156.85 tok/s with 3,904 experts in VRAM), so their rows are new texts. Each rule's GPU idle
by the model is scaled to the idle each reply measured (its hand-off table: 661.1, 770.0 and 1,347.7 us a token,
against the model's 856.5, 891.3 and 1,639.9 for the engine's rule) and taken as a share of the reply's time a token
(4,236.9, 6,375.5 and 5,623.0 us):

| rule | code: moves a token; RAM experts a written token; the time a token saved | chat | chat at 8 GB |
|---|---|---|---|
| per pick (the engine's) | 3.34; 30.171; - | 4.01; 32.831; - | 4.33; 48.794; - |
| once a pass, taken back each | 2.78; -1.86%; **0.41%** | 4.15; -1.32%; **0.19%** | 4.36; -6.19%; **1.91%** |
| once a pass, taken back once | 2.66; -1.24%; 0.28% | 3.86; -0.18%; -0.02% | 4.02; -2.89%; 0.95% |
| per pick, taken back each | 3.80; -1.34%; 0.19% | 4.85; -2.90%; 0.46% | 5.09; -7.95%; 2.34% |
| taken back each, half in 64 tokens | 3.30; -4.13%; 0.78% | 4.33; -2.70%; 0.41% | 4.31; -7.62%; 2.14% |

```
python -I lab/placement.py results/cache/placement/code.bin results/cache/placement/chat.bin results/cache/placement/chat8.bin --more
```

**Not built.** At the app's load as a session begins (3,900 to 4,100 experts in VRAM) no rule is worth 1% of a written
token (0.2 to 0.8%); only at the deep context's count are they worth 1 to 2.3%, before the moves' own time. A rule's
replay also moves with its text: counting once a pass alone read 2.01% more on the first code text and 0.20% less on
this one, so differences of a point or two between rules on one text are not settled.

### The drafting head's keys and values as homes of experts (`KEYHOLE_HEAD_ROOM`, 2026-12-13, off unless set)

The head's keys and its values are two buffers made at the load for the whole `--ctx`, at the same 1,024 bytes a
position (16-bit keys) as a layer's: 268 MB each at 262,144, so 537 MB of VRAM that a context of 100,000 positions
uses less than half of. The ten attention layers' keys share their buffers with experts already, the experts above the
keys' reach and leaving as it grows (`room.rs`, `make_room`). `KEYHOLE_HEAD_ROOM=1` does the same with the head's two:
each is the home of whole layers whose experts fit its slots past the head's first batch, the head's keys reach their
own slots (every position's, whatever `KEYHOLE_KVRAM` caps, and 16 more for the draft steps past a run's), the experts
below it move up or leave VRAM as a layer's do, and they come back when a context starts again at position 0. The
kernels and their bindings are unchanged: the head's buffers stay its keys and values from byte 0, and the layers
homed there read their experts from them by slot. Not taken where the experts differ in size by layer (the shared
buffers' dealing by size wants every buffer's layers), with `KEYHOLE_LEND`, or with the moves packed straight into
VRAM (`KEYHOLE_BAR`, which the 35B words set to 0); the load says so.

Measured on UD-Q5_K_M with the app's settings at 262,144 (KV16, KVRAM, the head's 4-bit copy, `KEYHOLE_BAR=0`), the
first 99,820 tokens of a Claude Code session served by the engine (`lab/qhot_sessions.py tokens`) and 1,500 tokens
drawn as the app draws, kept once and followed by every run (scratch `run.sh`, the command of "The head's floors
raised deep in a context" in `docs/negative-results.md`):

| run | experts in VRAM at the load, after the prompt | RAM's share of the reply's picks | per token: ms, the CPU's experts, the GPU idle for them | written tok/s |
|---|---|---|---|---|
| off | 4,201, 3,481 | 14.5% | 7.261, 1.982, 1.334 | 137.56 |
| off, again | 4,200, 3,480 | 14.6% | 7.007, 1.859, 1.262 | 142.70 |
| on, the layers with most experts that fit (`lenders`) | 4,429, 3,620 | 14.9% | 7.292, 2.025, 1.413 | 137.10 |
| on, the layers with fewest experts first (`fewest`) | 4,377, 3,614 | 14.3% | 7.086, 1.825, 1.259 | 140.93 |

Two runs without it differ by 3.6% in time a token (the experts a load fits follow the VRAM free then), so the times
do not resolve the change; the picks do, as the text is the same. The first choice, two layers of some 114 experts
each, the ones whose picks spread widest, kept 139 experts more in VRAM after the prompt and gave VRAM fewer of the
reply's picks: those two layers held 73 experts each where the others held some 91. Three layers with fewest experts
(176 at the load, 134 more than without it after the prompt) took 2% of the picks off RAM at 99,820 positions, which at this depth is worth some 0.5 to 1% of the writing;
earlier in a context more of the head's slots are free (up to 234 experts at the start), at a full context none. The
choice is `fewest` (`layout.rs`).

The bits. With `--vram-gb 9 --still` the same 3,909 experts are in VRAM either way, 149 of them in the head's buffers
with the switch: the code prompt and 64 tokens with the head at a context of 262,144 followed the run without it at
63 of 63 tokens, KL 0.00e0. Deep, the followed reply above was 99.3 and 99.5% the same token (KL 1.68e-3 with the first
choice), as a run whose VRAM holds other experts is (`--still`, the warm-up's experts: 99.5%, KL 1.02e-3; the second
run without the switch: 99.5%). A context grown into the head's buffers, parked, another read from position 0 and the
first taken back (`KEYHOLE_PARK_PROBE`, 20,000 positions): 139 experts came back with the restart and left again with
the take-back, every assertion held, and the 64 tokens followed the kept run at 63 of 63, KL 5.92e-5. Without the
switch the gates print their hashes (UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS `ccedd55e2892fec9`); `cargo test` 231
passed.

What the emulation promised and why this is less: `--ctx 131072` in place of 262,144 kept 273 experts more in VRAM,
spread over all 40 layers by the load, and the reply that copies its context wrote 9.3% faster at 85,354 positions
("A real session on the half cache and the pinned pool"). Here the room is in two buffers, so it goes to whole
layers, and those layers lose it as the context grows. Spread over every layer, it would need a layer's experts in
two buffers, which every expert kernel would have to read.

**In a real session** (the same evening, UD-Q5_K_M in the app at 262,144, one task given twice; `lab/logdepth.py`):
with the switch the load kept 4,368 experts in VRAM for 4,189, 176 of them in the head's buffers, and the session's 94
requests wrote 68,797 tokens at 160.6 tok/s. Against the same task's first 24 requests without it, by kind and depth:
calls under 40,960 positions 175.6 tok/s for 179.8, thinking 156.1 for 156.4, calls from 40,960 to 81,920 176.8 for
176.7; RAM's share of the picks under 40,960 10.6% for 13.1%. Past 81,920 only the run with it has requests: calls
160.6, where a session of the morning without it (another task) wrote 159.6. So nothing a session shows: the speeds
by kind are those without it, within some 2%. The run took 502 s of the model's time where the afternoon's took 574,
but it wrote 12% fewer tokens (the draw took another path), and the afternoon's had the half cache, which was slower
from 40,960 to 81,920 ("A real session on the half cache and the pinned pool"). Left off.

Two more sessions in the app's chat on 2026-12-14, on the build with the read rules of
[../reading.md](../reading.md#a-sessions-reads-after-its-replies-2026-12-14), one without the switch (134 requests) and
the next with it (105 requests; the load kept 4,424 experts in VRAM for 4,262): VRAM served 0.1 to 0.8 points more of
a reply's picks by depth (under 48,000 positions, 48,000 to 100,000, past 100,000), a written token's time by depth
was within the drafts' spread (6.18 ms for 6.19 from 48,000 to 100,000), and the reads by size took 1.8% more on the
same mix (`lab/readcycle.py session`). Again nothing a session shows.

### A second home for experts on the drafting head's idle keys and values (2026-12-17): built, measured, not kept

What the section above ends on, built behind `KEYHOLE_SECOND_HOME=1` in a build that was not kept. The drafting head's
keys and its values lay on one block of VRAM, and the block whole was a fifth binding of every layer's two expert
kernels of a written run. An expert of any layer could lie in a slot of it past the head's reach: its layer's table
named that slot with bit 31 set, and the kernels' decode read each word through a function that picks the buffer, so
the same bits came from either home (a test over four pairs of packings, both orders of the grid and mixed picks). At
a context of 524,288 it had 628 slots of UD-IQ4_XS at the load and 526 at 85,354 positions. It held what a step's
moves took out of the layers' own homes: each expert that left was copied into it inside VRAM by the copy engine,
before the one that came filled its slot, in place of the expert there that was picked least. RAM took the leaver back
as before, so each expert there was a copy. A prompt's piece ran without it, since its kernels by expert read one
home, and the first token written after a piece had it back, its free slots filled from RAM. A check read every
expert of it back from VRAM and compared it with what RAM packs of it: the same bytes in 522 of 522 and in 520 of 520,
twice in a reply of 2,000 tokens.

A recorded coding session's requests, read and written again from position 80,000 on as the app starts UD-IQ4_XS
(`KEYHOLE_READS`, [../reading.md](../reading.md#a-sessions-reads-after-its-replies-2026-12-14), "A session's reads after its replies"): 19 reads of 6,591
tokens and 19 replies of 20,039, between positions 80,000 and 103,003; one run a rig job of 300 s, one sitting.

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=0.6 KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_BAR=0 \
KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_KV16=1 KEYHOLE_KVRAM=1 \
KEYHOLE_READS=@$C/qwen-hot/cc-engine-kinds.bin KEYHOLE_READS_WRITE=1 KEYHOLE_READS_FROM=80000 \
  $E run $MUX $C/qwen4-35b/warm-wiki-1200.bin $C/qwen-hot/cc-engine.bin --tokens 2 --ctx 524288 --ram-gb 21 --batch 1024 --head $HEAD4Q --draft 8
# the other rows: --ctx 262144; KEYHOLE_SECOND_HOME=1, and with it KEYHOLE_SECOND_PROMOTE=0
```

| build and context | written, tok/s | the reads, s (less their waits for the n-gram rows' reads from the drive) | both, s | a written token's layers, ms | of them the GPU waiting for the CPU's sums |
|---|---|---|---|---|---|
| main, 524,288: the sitting's first run and its last | 189.16, 187.16 | 6.85 (6.84), 7.54 (7.30) | 112.8, 114.6 | 4.09, 4.10 | 0.47, 0.53 |
| main, 262,144 | 200.28 | 6.71 (6.69) | 106.8 | 3.86 | 0.26 |
| the second home, 524,288, its experts coming into the layers' own homes as their picks say | 191.92 | 7.15 (6.88) | 111.6 | 3.99 | 0.32 |
| the second home, 524,288, its experts staying in it | 192.98 | 7.65 (7.64) | 111.5 | 3.98 | 0.35 |

- **The shorter context is worth 5.9% of this session's writing** (200.28 tok/s for 189.16; 7.0% over the last run)
  and some 2% of its reading: 5.3% of its time. The reply that copies its context said 12% (the section above): it
  writes 7.0 tokens a pass, this session 3.4, and what a pass costs wherever the experts are is then the larger part
  of a token (the layers up to their picks 2.39 ms of a token's 5.29 here, 1.50 of 4.02 there).
- **The second home wrote 1.5 to 3.1% faster** (191.92 and 192.98 against 189.16 and 187.16), and the session took 1.1
  to 2.7% less time. The two runs of main differ by 1.1% in the writing and by 6.7% in the reads, so no more than that
  is said. Of a written token's layers it took 0.10 ms where the shorter context took 0.23.
- **Why so little.** It has 526 slots where the shorter context gives the layers' own homes 731, and those serve a
  prompt's pieces too. A piece cannot read it, which leaves two ways, and both were run. Where the moves take its
  experts for RAM's, the layers' own homes hold what they hold without it (the reads' first pieces had 477 pairs a
  layer on the GPU for main's 476, and 1,000 for 998) and the reads cost what they cost; but then it holds only what
  those homes just put out, and 2.2% of the written picks were computed from it. Where its experts stay in it, 17.0%
  of the written picks were, but the layers' own homes then hold colder experts: the reads' first pieces had 424
  pairs a layer on the GPU for 476 and 880 for 998, and the reads took 7.64 s for main's 6.84 and 7.30. And it has
  costs of its own: the down kernel took 14.0 us a layer's 8 picks for 12.4 with the fifth binding (gate and up 27.4
  either way; `kbench kqstep`), and planning the copies 0.02 ms a token.
- **The reply that copies its context** (the section above, 2,000 tokens at 85,354): 248.51 tok/s on main; 244.75
  where its experts come into the layers' own homes (RAM's share of the picks 11.1% for 13.0%: a trade of an expert it
  holds is the mover's work for no pick gained); 253.71 where they stay (10.7%); 256.91 in a first form that also
  brought RAM's most picked experts into it every 16 passes (9.8%).
- **A first form of the kernels** wrote the decode's loop twice, once a home, under a branch: the driver then asked
  for one copy's loads one at a time, and a layer's gate and up took 35.1 us for 27.4, its down 16.5 for 12.4. One
  loop whose loads go through a function that picks the buffer cost the gate and up nothing.
- **Not tried**: a piece's kernels reading it; the batch's rows past a written run's eight positions as some 395
  more slots, emptied by every piece; a form of the kernels for a down of 16 units a row (UD-Q5_K_M's Q6_K) and for
  the other cards' shapes. At a context of 262,144 the head's idle keys are 210 slots at this depth.
- **Not kept.** Whoever does not need more than 262,144 tokens gets more than all of it by choosing that context
  ([docs/modes.md](../../docs/modes.md), "Context: how much it holds, and what that costs").

## Reading experts ahead in exact mode: what the router's runners-up know

**In short:** a replay study of 2026-11-27 with a negative answer: the router's runners-up catch some waits but not enough to pay for their reads, and nothing but the recording switch is in the engine (see its "In short" and "Not tried"). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

**Status:** a study of 2026-11-27. The router's best 64 experts were recorded at every position and layer of four
texts (a switch, `KEYHOLE_SCORES`, that is off unless set and changes no number), then replayed: counts, and a
clock of the drive's idle time. Ten rig jobs in all (a build, recordings, gates, two runs and a probe); every
number is one run or one replay. The recordings are in `results/cache/precache/` (not shipped). Nothing of it is in
the engine but the recording switch.

**The question.** Exact mode computes every expert a token picks and waits for the drive when one is in neither VRAM
nor RAM: about 25 a token in 16 layers, 12 to 16 ms of a 44 ms token (`results/placement.md`, "Exact mode's SSD part").
The drive is idle most of a token, so there is room to read several experts ahead for every one waited for, if one
knew which. Three ways of knowing lost before (the next layer's router a layer early, the same token's last experts,
other rules for what leaves RAM). Not tried until now: the router's own ranking beyond its ten picks. At every layer
it scores all 512 experts; are the ones just below the cut the ones the next tokens pick, and can reading those that
memory lacks, in the drive's idle time, take the waits away? And do the same scores make a better rule for what RAM
keeps? (`docs/prior-art.md` has prefetching from the next layer's router, trained gates, tables and traces, one to
three layers ahead within a token; reading a layer's runners-up for the tokens after is not among what it found.)

### In short

It catches some, not enough to pay for its reads.

- **The signal is there but weak.** Of the experts ranked 11th and 12th that memory lacks, 4 to 6% are picked at the
  next token, 12 to 15% within 8 and 24 to 29% within 32. Of a token's misses, 26 to 31% were ranked 11th to 20th
  (and not held) at some token of the 8 before. 31 to 33% were not among the 64 best at any of them.
- **With the drive's idle time free, it is worth 10 to 17% fewer waits.** Reading the 11th to 20th (those the text
  has used lately: 33 to 53 reads a token), a token catches 8 to 11 of its 17 to 30 misses. It still waits for
  14.4 to 26.8: the reads ahead push other experts out of RAM, and those are missed in their turn. Exact mode would go
  from 25.2 to 26.2 tok/s on code, 24.9 to 26.2 on prose, 21.1 to 22.0 on the session and 21.5 to 22.7 on the
  model's own reply. That clock is ideal: a read ahead never delays a read that is waited for.
- **The drive takes the gain back.** Charge each layer that waits while reads ahead are in flight what the drive was
  measured to cost (a waited read 1.72 ms beside reads ahead, 1.07 alone: `results/writing.md`), and the
  cheapest row (the 11th and 12th, 3.5 to 3.7 reads ahead a catch) is worth -0.1 to +0.2 tok/s. Anything that reads
  more is slower than no reads ahead (24.2 tok/s for 25.2 on code, 19.3 for 21.1 on the session).
- **Scores as worth, for what RAM keeps, are worth 2% at best** (17.0 reads a token to 16.7 on code).
- **What is missing is still foresight.** Knowing the next token's picks, with the same idle time, would leave 0.3
  to 1.1 waits a token and 34 tok/s, about never-waiting's speed. The runners-up catch up to half the misses, but
  only 16 to 27% of what they read is ever picked, and each wrong read costs an expert that RAM held. What the idea
  needs is a ranking that names most of a token's misses without naming many more experts than it catches; the
  router's names a quarter of them for three to six reads each.
- So nothing was built behind a switch. What a GB of RAM buys could not be measured: the PC had 22.3 to 22.6 GB free
  before a load, and 26 GB was not asked for. The replay says 2.8 to 4.5 fewer waits a token from 24 to 26 GB (1.7 to
  2.6 ms), as much as the best read ahead gives on the ideal clock, and with no reads to pay.

### What was recorded

`engine/src/scores.rs`: with `KEYHOLE_SCORES=FILE`, every step, short run and batch of the model writes for each of
its positions and layers the router's best 64 experts, best first, their logits, the log of the sum of the
exponentials of all 512 logits (so that any expert's share of the softmax is exp(logit - that)), and the GPU's ten
picks. The logits are computed again on the CPU from the layer's h′ as the CPU already receives it, with the routers'
f32 weights (the GPU reads the same values as bf16, which they are; 251 MB of RAM while the switch is on), on 8
threads, after the layer's sums have gone back to the GPU. Nothing the model computes reads them. 408 bytes a position
and layer: 98 MB for 5,000 tokens.

```
MAIN=<the main checkout>; C=$MAIN/results/cache; D=results/cache/precache
KEYHOLE_SCORES=$D/NAME.scores $E run $MFLASH $WARMQ TOKENS.bin --ctx 12288 --ram-gb 24 --learn $D/NAME-picks.bin --tokens 1    # a rig job; 36 to 42 s for 5,000 tokens
KEYHOLE_SCORES=$D/reply.scores $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 12288 --ram-gb 24 --tokens 1200         # the model's own reply
```

| text | what | tokens | prompt; written (replayed) |
|---|---|---|---|
| python | `lab/sim.py` (`C/qwen-keep/python.bin`, the keep study's held-out code) | 5,000 | 1,000; 4,000 |
| prose | an article of the WikiText-2 test set (`C/qwen-keep/prose.bin`) | 5,000 | 1,000; 4,000 |
| chat | the first 5,000 tokens of the keep study's session in the model's chat format, with tool calls and their results (`C/qwen-keep/chat.bin`) | 5,000 | 1,000; 4,000 |
| reply | the code prompt of record and 1,200 tokens the model wrote after it, exact | 2,554 | 1,354; 1,200 |

The first three were read as prompts (pieces of up to 2,048); the reply's 1,200 tokens were written one at a time.
The routing of a text read as a prompt is the routing of the same text written: exact mode picks the same experts
for the same tokens.

| check | result |
|---|---|
| the CPU's best ten against the GPU's picks (`qahead.py D check`) | the same ten at 99.9992%, 99.9992%, 99.9996%, 99.9992% of (position, layer); where not, a gap of 5e-7 to 7e-7 between the CPU's tenth and eleventh |
| `verify ... --vram-gb 9 --still`, without and with the switch | both: 3,255 experts in VRAM, all 2,208 picks, KL 1.3e-9, `f6619eb5c28cdb77` |
| with the switch: `verify` with moves; `verify --still --batch 46` | `17824bbef4fa73ec`; `f6619eb5c28cdb77`, the same picks and KL |
| the file a step wrote against the file a batch wrote (`--still`, 46 tokens) | the same bytes: the batch path records what the step records |
| `cargo test` | 106 passed; merged with main 7bcb810, 111 passed and the three gates above the same again |

The softmax over 512 is flat: the ten picks hold 14 to 16% of it, ranks 11 to 20 another 6 to 7%, ranks 21 to 64
18%. The 10th has 0.76 to 0.87% on average, the 11th 0.72 to 0.82%, the 20th 0.53 to 0.58%.

### What the ranks say of the next tokens

```
$PYCPU -I lab/qahead.py $D signal python,prose,chat,reply        # 30 s a text, one thread, no rig
```

The holdings are the engine's (below). After each written token: of the experts each layer ranked in a band, the
share memory holds, and of those it does not, the share picked at that layer within so many tokens. Then, of each
written token's misses, the best rank its expert had (while not held) at any of the 8 tokens before.

| ranks | held (python, prose, chat, reply) | not held, a token | picked within 1; 8; 32; 128 tokens: python | prose | chat | reply |
|---|---|---|---|---|---|---|
| 11 to 12 | 90, 89, 86, 86% | 9.5 to 13.5 | 3.9; 12.2; 24.3; 43.7% | 5.9; 14.8; 25.8; 44.0% | 4.8; 14.6; 29.0; 54.0% | 4.2; 14.6; 28.9; 49.1% |
| 13 to 15 | 87, 85, 82, 82% | 19 to 26 | 2.8; 9.6; 20.3; 39.4% | 4.1; 11.2; 21.4; 39.5% | 3.6; 12.0; 25.2; 49.1% | 3.7; 12.3; 25.6; 46.2% |
| 16 to 20 | 82, 79, 77, 77% | 44 to 55 | 1.9; 7.2; 16.3; 34.5% | 2.4; 8.0; 17.0; 34.1% | 2.6; 9.6; 21.3; 44.3% | 2.5; 9.5; 21.5; 41.5% |
| 21 to 32 | 72, 69, 69, 69% | 159 to 180 | 1.0; 4.7; 12.0; 28.3% | 1.2; 5.0; 12.1; 28.0% | 1.5; 6.5; 16.3; 37.3% | 1.5; 6.7; 16.7; 36.1% |
| 33 to 64 | 58, 56, 56, 57% | 650 to 682 | 0.4; 2.5; 7.5; 20.6% | 0.5; 2.6; 7.9; 21.4% | 0.7; 3.8; 11.1; 28.7% | 0.7; 4.0; 11.5; 29.1% |

| of a token's misses, ranked (not held) at one of the 8 tokens before among the best ... | 11 | 12 | 15 | 20 | 32 | 64 | never |
|---|---|---|---|---|---|---|---|
| python (17.0 misses a token) | 3.2% | 6.3% | 14.7% | 26.3% | 45.5% | 68.6% | 31.4% |
| prose (17.5) | 4.1% | 7.9% | 18.1% | 30.8% | 49.2% | 69.5% | 30.5% |
| chat (29.5) | 3.1% | 6.2% | 14.4% | 25.7% | 44.2% | 67.1% | 32.9% |
| reply (28.3) | 3.3% | 6.4% | 15.2% | 27.0% | 45.7% | 68.2% | 31.8% |

- **A runner-up that memory lacks is 20 to 45 times likelier to be picked next than any expert it lacks** (4 to 6%
  against 0.13 to 0.22%: 17 to 30 misses among the 13,374 experts not held), and likelier the nearer the cut. That is
  the model's own foresight, and it is real.
- **But it is short and thin.** Picked at the next token: one in 17 to 26 of the 11th and 12th. Over the 32 tokens an
  expert read ahead stays in RAM, a quarter. Those ranks are 10 to 14 experts a token not held, so reading them all
  names 2 to 4 of the 17 to 29 misses that come; reaching half of the misses needs the 11th to the 32nd, some 230
  experts a token, of which 80 to 90% are not picked within 32 tokens.
- **A third of the misses come from nowhere the router showed.** 30 to 33% were not among a layer's best 64 at any of
  the 8 tokens before. No predictor built from the router's ranking of those tokens can catch them.

### The replay: reads ahead in the drive's idle time

```
$PYCPU -I lab/qahead.py $D replay NAME none,11-12,11-15,11-20,gap0.3,last8,known11-20,future1        # 25 s a row
COST=0.65 $PYCPU -I lab/qahead.py $D replay NAME 11-12,11-15                                          # the drive's measured cost
```

**The holdings** are `lab/qkeep.py`'s `engine`, the store's way as the engine has it: VRAM 2,560 experts, RAM 8,642
(24 GB) kept by worth (uses fading to half in 400 tokens against the time unused), the launchers' warm-up, the prompt's
batch trading each layer's most picked experts into VRAM, then a token at a time with two moves a token whose leavers
are read back into RAM. Without reads ahead it counts what `lab/qkeep.py`'s own replay counts to 0.1 (`bounds`, below).

**The clock.** A token is 29 ms of the GPU's and the CPU's work (18 and 10.4 on the code reply of record), spread
evenly over its 48 layers, plus each layer's wait for the n experts it misses, 0.23 + 0.47 n ms (the fit of
`results/drafting.md`). Reads ahead get only the drive's idle time: in each layer's 0.60 ms the drive delivers experts
at 0.476 ms each (5.8 GB/s, the rate of ten in flight) from a queue in the order asked; the moves' read-backs go
first; idle time is not saved up; a read ahead not served by the end of the next token is dropped. **A read ahead
never delays a read that is waited for**: an ideal, since a read in flight cannot be taken back. A read ahead that
arrives enters RAM as a read-back does (as if just used, with the count it had) in the place of the expert the keep
rule ranks last; an expert still in the queue when it is picked is a miss like any other.

**The predictors**, each asked after a layer's router at a written token, of that layer's experts that memory lacks:

| row | reads ahead |
|---|---|
| 11-12, 11-15, 11-20 | the experts ranked 11th to 12th, 15th, 20th |
| gap0.3 | those of the 11th to 64th whose logit is within 0.3 of the tenth's |
| last8 | each expert's softmax share at ranks 11 to 32, summed and fading to half in 8 tokens: those above 1% |
| known11-20 | the 11th to 20th whose count of uses (the keep rule's, fading in 400 tokens) is at least 0.5: experts the text has used lately |
| future1 | the experts the layer picks at the next token: no engine knows them; the reach of the idle time itself |

Misses a token (waited reads); reads ahead a token; picks they served (caught); reads ahead a catch; the wait; tok/s by
the clock. "none" is the engine as it is.

| row | python | prose | chat | reply |
|---|---|---|---|---|
| none | **17.0**; 0; 0; -; 10.7 ms; **25.2** | **17.6**; 0; 0; -; 11.1 ms; **24.9** | **29.6**; 0; 0; -; 18.3 ms; **21.1** | **28.4**; 0; 0; -; 17.5 ms; **21.5** |
| 11-12 | 15.9; 8.7; 2.4; 3.7; 10.1; 25.6 | 16.3; 9.4; 2.7; 3.5; 10.3; 25.4 | 28.3; 12.6; 3.5; 3.7; 17.5; 21.5 | 26.7; 12.4; 3.5; 3.5; 16.5; 22.0 |
| 11-15 | 15.0; 24.2; 5.3; 4.6; 9.5; 26.0 | 15.0; 25.7; 5.8; 4.4; 9.5; 26.0 | 27.0; 34.3; 7.7; 4.5; 16.7; 21.9 | 24.9; 33.1; 7.7; 4.3; 15.4; 22.5 |
| 11-20 | 14.5; 51.1; 8.2; 6.3; 9.1; 26.2 | 14.5; 52.3; 8.6; 6.1; 9.2; 26.2 | 27.3; 57.3; 9.8; 5.8; 16.8; 21.8 | 24.6; 57.0; 10.2; 5.6; 15.2; 22.6 |
| gap0.3 | 15.0; 53.1; 7.5; 7.1; 9.4; 26.0 | 15.4; 56.6; 7.8; 7.3; 9.7; 25.8 | 27.5; 57.1; 9.2; 6.2; 17.0; 21.8 | 25.6; 57.7; 9.0; 6.4; 15.7; 22.4 |
| last8 | 15.0; 34.6; 5.9; 5.9; 9.4; 26.0 | 15.3; 42.7; 6.5; 6.6; 9.7; 25.9 | 27.0; 51.2; 8.5; 6.0; 16.7; 21.9 | 24.8; 44.7; 8.4; 5.4; 15.3; 22.6 |
| **known11-20** | **14.5**; 33.4; 8.1; 4.1; 9.1; **26.2** | **14.4**; 35.0; 8.6; 4.1; 9.2; **26.2** | **26.8**; 53.0; 11.4; 4.7; 16.5; **22.0** | **24.4**; 47.3; 11.2; 4.2; 15.1; **22.7** |
| future1 (knows the next token) | 0.3; 16.8; 16.8; 1.0; 0.2; 34.3 | 0.3; 17.3; 17.3; 1.0; 0.2; 34.3 | 1.1; 28.9; 28.7; 1.0; 0.7; 33.7 | 0.9; 27.7; 27.7; 1.0; 0.5; 33.9 |

- **The best rows take 10 to 17% of the waits away** (known11-20: 17.0 to 14.5, 17.6 to 14.4, 29.6 to 26.8, 28.4 to
  24.4), 1.6 to 2.5 ms of a token: **+4%, +5%, +4%, +6% tok/s**, with the drive's idle time free.
- **Half of what is caught is paid back in RAM.** known11-20 catches 8 to 11 misses a token and saves 2.5 to 4.0: its
  33 to 53 reads ahead a token, three quarters of them never picked, each push an expert out of RAM, and some of
  those are wanted again before they would have left. Reading more (11-20, gap0.3) catches little more and pushes
  more out; on the session 11-20 does worse than 11-15.
- **A catch comes late**: a median 9 to 14 tokens after its read was asked for, a quarter more than 23 to 36 tokens
  after. The runners-up of a token are not the next token's picks (4 to 6%) so much as the next 32 tokens' (24 to
  29%): what is read ahead is a bet that RAM must hold for dozens of tokens.
- **The idle time itself would do it**: knowing the next token, the same budget leaves 0.3 to 1.1 waits a token, and
  exact mode would run at 34 tok/s. The budget (about 57 reads a token at 5.8 GB/s) is not what is short.

### The drive's own cost, another day's drive, and where reads ahead live

```
COST=0.65 ...; RATE=0.63 ...; FIXED=0.6 EACH=0.72 RATE=0.78 ...; ENTRY=N ...; POOL=N ...      # lab/qahead.py's switches, as above
```

| python unless said: misses; reads ahead; caught; wait; tok/s | 11-12 | 11-15 | 11-20 |
|---|---|---|---|
| the ideal clock (above) | 15.9; 8.7; 2.4; 10.1; 25.6 | 15.0; 24.2; 5.3; 9.5; 26.0 | 14.5; 51.1; 8.2; 9.1; 26.2 |
| **0.65 ms to a layer that waits while reads ahead are queued** | 15.9; 8.7; 2.4; 10.5; **25.3** | 15.0; 24.2; 5.3; 12.3; **24.2** | 14.5; 51.1; 8.2; 15.2; **22.6** |
| the same, prose; chat; reply (none: 24.9; 21.1; 21.5) | 25.1; 21.1; 21.6 | 24.1; 19.3; 19.9 | |
| reads ahead at 0.63 ms (4.4 GB/s, the drive of `results/writing.md`) | 25.6 | 26.0 | 26.0 (42.4 reads ahead) |
| the drive of this day (`ssdprobe`, below: 0.6 + 0.72 n, reads ahead at 0.78 ms); python, chat (none: 20.7, 16.2) | 21.2, 16.6 | 21.7, 16.9 | known11-20: 21.8, 16.7 |
| a read ahead enters RAM as unused for 20 tokens (0: as a read-back) | | 15.3; 25.5; 3.8; 9.7; 25.9 | 15.0; 53.7; 5.5; 9.5; 26.0 |
| reads ahead in a room of their own, 432 experts out of RAM's 8,642 (none: 18.9 misses, 24.5 tok/s) | | 15.2; 24.8; 3.7; 9.6; 25.9 | 15.1; 53.4; 3.9; 9.5; 26.0 |
| the same, 1,296 experts (none: 23.4 misses, 23.0 tok/s) | | 16.1; 23.9; 7.3; 10.1; 25.6 | 15.3; 50.7; 8.0; 9.6; 25.9 |

- **With what the drive costs, the gain is gone.** A read ahead in flight cannot be taken back, and a waited read
  beside reads ahead was measured at 1.72 ms where it takes 1.07 alone (`results/writing.md`, a session of the
  mode that never waits). Charged that, the cheapest row (11-12, 9 to 13 reads ahead a token) is worth -0.1 to +0.2
  tok/s, and every row that reads more is slower than none, by up to 10%. Reading ahead on the next layer's router
  lost the same way (`results/drafting.md`).
- **A slower drive changes nothing**: at 4.4 GB/s the idle time still holds 42 reads ahead a token, and on this
  day's drive, half as fast, the ideal gain is the same share (+4 to +5%) of a slower token.
- **Where they live does not help**: entering RAM less protected keeps fewer of the right ones (5.5 caught for 8.2);
  a room of their own takes its size out of what RAM keeps (432 experts: 1.9 more misses before any read ahead) and
  gives no more back.

### Scores as worth: what RAM keeps

```
$PYCPU -I lab/qahead.py $D replay python w11-20x0.25,w11-20x0.5,w11-20x1,w11-32x0.25,w11-12x1,w11-20x0.5fresh,11-15+w11-20x0.5
```

An expert the router ranks 11th to 20th (or 32nd, or 12th) at a layer counts a quarter, a half or a whole use in the
keep rule's count; "fresh": its time unused starts again too. No reads ahead.

| python: misses a token (keep rule: 17.03) | w11-20 ×0.25 | ×0.5 | ×1 | w11-32 ×0.25 | w11-12 ×1 | w11-20 ×0.5, fresh | 11-15 read ahead and w11-20 ×0.5 |
|---|---|---|---|---|---|---|---|
| | 16.77 | 16.90 | 17.23 | 17.33 | **16.73** | 16.90 | 15.25 (11-15 alone: 14.98) |

**1.8% fewer reads at best**, 0.14 ms a token, and worse as the runners-up weigh more. An expert that keeps being
ranked just below the cut is not an expert that will be picked: its count is the wrong thing to raise. The nearest
published rule, SMoE's eviction by average activation score (`docs/prior-art.md`), was not replayed as such.

### The bounds, and what a GB of RAM buys

```
$PYCPU -I lab/qahead.py $D bounds python,prose,chat,reply      # lab/qkeep.py's replay: the keep rule; the rule that knows the future
$PYCPU -I lab/qahead.py $D ram python,prose,chat,reply         # the holdings at 20, 24, 26 and 28 GB
KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 250 --ctx 32768 --ram-gb 24     # a rig job; the PC's free RAM read first, and 26 only with 27 free
ssdprobe/target/release/ssdprobe.exe $MFLASH --ram-gb 4 --secs 3 one each2 each3 each5 layer
```

| reads a token written | python | prose | chat | reply | mean |
|---|---|---|---|---|---|
| this file's holdings, no reads ahead | 17.03 | 17.56 | 29.64 | 28.39 | 23.2 |
| `lab/qkeep.py`'s replay, the keep rule | 16.97 | 17.51 | 29.51 | 28.30 | 23.1 |
| the rule that knows the future (no reads ahead) | 8.15 | 8.60 | 13.70 | 14.26 | 11.2 |
| the best read ahead (known11-20, ideal clock) | 14.49 | 14.41 | 26.79 | 24.36 | 20.0 |
| this file's holdings with RAM of 20; 26; 28 GB (24: the first row) | 24.2; 14.2; 11.8 | 24.9; 14.6; 12.0 | 40.6; 25.2; 21.4 | 37.3; 24.8; 21.5 | 31.8; 19.7; 16.6 |

The runners-up close a quarter of the distance between the keep rule and the rule that knows the future (23.2 to
20.0 of 23.2 to 11.2), and only with the drive's idle time given free; the keep study's best rule closed a quarter too
(`results/placement.md`).

**What a GB of RAM buys exact mode, measured:** 26 GB could not be asked for. Before each load the PC had 22.3 and
22.6 GB free (Windows and everything else running beside the rig), and even 24 GB was locked only after 5.6 s of
asking. At 24 GB, the code prompt and 250 tokens written (exact, the hot set not pinned): 3,206 experts in VRAM,
8,642 in RAM (locked); **19.93 tok/s, 20.9 experts read a token, 23.3 ms a token waiting for reads**, 49.8 ms a token
in all. That wait is twice what the fit says for 21 misses (13 ms): the drive gave 2.10 GB/s to one expert and 3.55 to
ten that day (`ssdprobe`: 1.31 ms one, 2.06 two, 2.88 three, 4.24 five, 7.78 ten), where it gave 4 and 5.8 on
2026-11-25. By the replay, 2 GB more take 2.8 to 4.5 waits a token away (1.4 to 2.2 a GB; 1.7 to 2.6 ms of a token
at the fit's 0.47 ms an expert, +4.5 to +6% tok/s), and the next 2 GB another 2.4 to 3.8: the same as the best read
ahead on the ideal clock, without its reads.

### Not tried

- **The engine build.** It was to be built only if the replay said it catches enough to matter, and it does not: +4
  to 6% on an ideal clock, nothing or less on the drive's.
- **Other foresight from the scores**: a pick's score falling over tokens before it leaves the ten (for what RAM
  keeps), and the indexer's choice of earlier positions. Both were to come after the runners-up and scores as worth
  were answered; the signal table bounds anything built from the router's ranking of the last 8 tokens: a third of
  the misses were not among the 64 best at any of them.
- **A schedule that keeps reads ahead out of the way of waited ones** better than the ideal clock assumes: none can
  do better than that clock, which already gives them only idle time at no cost.
- **Never waiting with the runners-up**: there a read ahead would lower the stand-ins, not the waits; not replayed.
- Two moves a token only; VRAM's moves were not given the scores. One warm-up; prompts of 1,000 (reply: 1,354).
- The clock knows no cost of a read ahead beyond the drive's: no CPU, no memory traffic, no thread of the store.
- No control was run.

## Which experts RAM should keep on Qwen3.8-Flash-Next, and what the warm-up file is worth

**Status:** A replay of recorded routing (2026-11-25) of which experts RAM should keep, and of what the warm-up file is worth: counts only, no engine change, no clock. Its last section says the router's runners-up were tested afterwards and gave at best 1.8% fewer reads ([placement-history.md](#reading-experts-ahead-in-exact-mode-what-the-routers-runners-up-know)). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

**Status:** research in the lab, 2026-11-25. The self-check and three
rows of the main table were run again (today's rule, the recommended one, the bound: the same to the
digit on all seven texts) and the two rules with the engine's read-back (held out 27.1 and
23.3); the other tables are of one run. Replay of
recorded routing: counts, no clock, no engine change. Every "ms" below is a count times
0.47 ms a read (`results/placement.md`, "Exact mode's SSD part"): computed, never measured.

**In short.** A rule that needs two numbers an expert beats today's (the one unused the
longest leaves) by 14% of the reads on texts it was not tuned on: 27.8 reads a token to
23.9, about 1.8 ms of a token. The rule that knows the future would read 12.4. Nothing
tried closes more of that gap, and the reasons are below: the gap is foresight, not a
better rule. The warm-up file is worth less than half a read a token of what is written,
whatever its kind or length; it shows only while the first prompt is read.

### What was replayed

```
C=<the repository>/results/cache        PYCPU=<the repository>/.venv/Scripts/python
$PYCPU lab/qkeep_texts.py MFLASH $C/qwen-keep                                   # a rig job: the five texts, cut into tokens by the engine
$E run MFLASH $C/qwen-engine/warm-wiki-1200.bin $C/qwen-keep/NAME.bin --tokens 1 --ctx 16384 --learn $C/qwen-keep/NAME-picks.bin     # a rig job a text, about 57 s for 5,000 tokens
$E run MFLASH $C/qwen-engine/warm-wiki-1200.bin $C/qwen-engine/code.bin --tokens 1200 --ctx 8192 --ram-gb 24 --learn $C/qwen-keep/reply-picks.bin
$PYCPU lab/qkeep.py                                                             # the self-check, no data needed
$PYCPU lab/qkeep.py $C rules|tune|sizes|learned|why|nowait|starts|lengths|same  # the tables below; no rig, one thread, a few minutes each
```

| text | what | tokens | set |
|---|---|---|---|
| wiki | the lab's exact pass over the encyclopedia article (the only one with weights) | 2,150 | tuning |
| rust | `engine/src/store.rs` | 5,000 | tuning |
| doc | `docs/qwen4exp.md` | 5,000 | tuning |
| python | `lab/sim.py` | 5,000 | held out |
| prose | another article of the WikiText-2 test set (Olmec colossal heads) | 5,000 | held out |
| chat | a session in the model's chat format: a system prompt with four tools, questions, calls of Read, Grep and Bash, their results (a shell script, lines of a document, Rust, Python), answers | 10,000 | held out |
| reply | the 1,354-token code prompt of record and the 1,200 tokens the model wrote after it | 2,555 | held out |

Nine rig jobs in all. The texts are the repository's files as they were at 3de276c (some
have changed since): the token files and the recorded picks in `C/qwen-keep` are the
record. The two numbers of the recommended rule (`tune`) and the learned rules' weights
were chosen on the tuning texts alone. "Held out" holds for those numbers, not for the
choice of the rule's form: while the forms were explored, every one was replayed on all
seven texts and the held-out counts were seen. The order of the forms is the same on
both sets.

The setting is `lab/qtiers.py`'s `run` with `bulk` and `moves=2`: VRAM 2,560 experts, RAM
8,642 (24 GB); the tiers start from the launchers' warm-up; the first 1,000 tokens of a
text are a prompt read as one batch, after which each layer's most picked experts trade
into VRAM; the rest is written a token at a time with up to two moves into VRAM a token.
A rule sees the warm-up and the prompt as tokens too. On today's rule the replay gives
`qtiers.py`'s counts (`same`; wiki: 23.25 reads a token for its 23.3, VRAM 53.6% for 53.6%;
the first 3,000 tokens of python 19.37 for 19.4; reply 33.45 for 33.5), and the engine
itself counted 29.5 reads a token on the run that wrote `reply` (with more experts in VRAM
than the replay's 2,560).

### Reads from the SSD a token written, by rule and text

```
$PYCPU lab/qkeep.py $C rules learned
```

| which expert leaves RAM | wiki | rust | doc | **tuning** | python | prose | chat | reply | **held out** |
|---|---|---|---|---|---|---|---|---|---|
| the one unused the longest (**today**) | 23.2 | 25.5 | 17.0 | **21.9** | 21.0 | 22.4 | 34.1 | 33.4 | **27.8** |
| the same, a newly read one counted as 100 tokens unused | 21.9 | 24.2 | 16.5 | 20.8 | 19.9 | 21.1 | 32.1 | 30.9 | 26.0 |
| the one whose second last use is oldest (LRU-2) | 25.6 | 26.9 | 18.9 | 23.8 | 21.3 | 23.9 | 36.5 | 34.3 | 29.0 |
| 2Q, a quarter for newcomers (a tenth) | 23.7 | 26.8 | 18.4 | 23.0 (22.6) | 22.0 | 22.9 | 35.9 | 33.8 | 28.7 (27.8) |
| LIRS, 1% for long gaps (10%) | 24.3 | 25.9 | 18.5 | 22.9 (20.9) | 20.8 | 23.0 | 36.0 | 34.2 | 28.5 (26.0) |
| ARC | 23.3 | 26.0 | 17.7 | 22.3 | 21.6 | 23.4 | 34.8 | 34.1 | 28.5 |
| LFU with dynamic aging | 22.4 | 23.8 | 16.1 | 20.7 | 19.9 | 19.9 | 35.5 | 30.8 | 26.5 |
| LeCaR | 22.4 | 23.8 | 16.4 | 20.9 | 19.4 | 21.2 | 32.9 | 32.2 | 26.4 |
| S3-FIFO | 21.1 | 23.8 | 16.0 | 20.3 | 18.9 | 19.9 | 32.4 | 30.5 | 25.4 |
| the one whose uses, fading to half in 100 tokens, sum to least (LRFU) | 20.9 | 23.2 | 15.9 | 20.0 | 18.9 | 19.8 | 32.2 | 30.0 | 25.3 |
| the same, fading in 400 tokens | 28.3 | 25.6 | 17.3 | 23.7 | 20.2 | 20.9 | 40.4 | 34.7 | 29.1 |
| **uses fading in 400 tokens, against the time unused (recommended)** | 20.2 | 21.9 | 14.9 | **19.0** | 17.8 | 18.4 | 30.5 | 28.9 | **23.9** |
| the same, each use counted by its pick's weight | 20.2 | 21.8 | 14.8 | 18.9 | 17.7 | 18.3 | 30.5 | 28.9 | 23.9 |
| learned on seven of an expert's own numbers | 21.0 | 21.6 | 14.9 | 19.2 | 17.7 | 18.3 | 30.6 | 29.4 | 24.0 |
| learned, and its use smoothed through the co-use of other texts | 20.8 | 21.5 | 14.7 | 19.0 | 17.5 | 18.3 | 30.0 | 29.0 | 23.7 |
| **the one needed furthest ahead (knows the future)** | 10.1 | 11.5 | 8.2 | **9.9** | 9.5 | 9.9 | 14.9 | 15.4 | **12.4** |

- **The recommended rule reads 14% less than today's on held-out text** (27.8 to 23.9: 3.9
  reads, 1.8 ms a token; by text 11 to 18%) and 13% less on the texts it was tuned on
  (21.9 to 19.0). At 21.5 tok/s a token is 46.5 ms: 22.4 tok/s, if the count is all.
- **It holds across kinds of text**: code, a technical document, prose, a session with
  tool calls, and the model's own writing all gain, the tuning set no more than the rest.
- **The literature's rules gain half of that or nothing.** The best of them here are the
  simplest: LRFU and S3-FIFO (9%), a penalty for newcomers (6%). ARC, 2Q, LIRS and LRU-2,
  made for scans and for blocks used once, do not help or hurt.
- **The bound is 55% below today's rule** (12.4: 7.2 ms a token). The best rule recovers a
  quarter of that distance.

### Other prompts, less RAM, and the moves

```
$PYCPU lab/qkeep.py $C sizes
```

| mean of the texts long enough | today | recommended | knows the future |
|---|---|---|---|
| RAM 8,642 (24 GB), a prompt of 500 tokens | 23.8 | 20.5 | 10.7 |
| a prompt of 1,000 | 25.2 | 21.8 | 11.4 |
| a prompt of 3,000 | 25.6 | 21.7 | 11.7 |
| RAM 7,201 (20 GB), a prompt of 500 | 32.5 | 28.2 | 14.7 |
| a prompt of 1,000 | 33.9 | 29.6 | 15.5 |
| a prompt of 3,000 | 34.4 | 29.5 | 16.0 |

- The gain is 13 to 15% at every prompt length and at both sizes of RAM.
- **Moves do not change the reads; they change who computes.** Without moves and with two
  a token, today's rule reads 25.4 and 25.2 a token (only `chat`, whose prompt is a system
  prompt unlike what follows, gains: 38.8 to 34.1), while VRAM's share of the picks
  written rises from 40 to 54% (wiki), 29 to 61% (python), 18 to 48% (chat), 46 to 55%
  (reply).
- **The engine on main (2d39154) reads the expert a move takes out of VRAM back into RAM;
  `qtiers.py` lets it leave memory.** Replayed the engine's way (prompt 1,000): today's
  rule 24.6, the recommended 21.2. The gain is the same.

### Why the bound is out of reach

```
$PYCPU lab/qkeep.py $C why learned
```

| | wiki | python | chat |
|---|---|---|---|
| today's rule; the bound | 23.2; 10.1 | 21.0; 9.5 | 34.1; 14.9 |
| experts never used before, a token | 2.4 | 0.4 | 0.1 |
| the 11,202 experts most used over what is written, held throughout | 22.8 | 19.6 | 50.9 |
| today's victims were last used, tokens before (quartiles) | 138, 163, 198 | 168, 197, 226 | 100, 118, 135 |
| the bound's victims are needed again in, tokens (quartiles); or never | 443, 552, 676; 75% | 558, 748, 1,102; 34% | 348, 507, 819; 10% |
| a use is followed by another within 1, 10, 100, 400 tokens | 34, 64, 92, 98% | 33, 69, 92, 98% | 27, 61, 91, 98% |
| picks read, of those outside VRAM, by place among the ten: first, fifth, tenth (today) | 4.3, 8.8, 17.1% | 5.8, 9.3, 16.9% | 7.6, 12.1, 19.7% |
| the same under the bound | 1.4, 3.5, 8.2% | 1.9, 3.9, 8.3% | 2.8, 5.0, 9.4% |

- **It is not new experts**: 0.1 to 2.4 reads a token are of experts the text never used
  before. Nearly every read is of an expert RAM held and let go.
- **It is not knowing which experts a text uses most.** The best fixed set, chosen with
  hindsight, reads as much as today's rule or far more. What matters is when, not which.
- **The bound keeps an expert three to four times as long.** Today's rule drops what was
  idle for 100 to 230 tokens; the bound drops what will be idle for the next 350 to 1,100.
  To do that it must tell, among experts idle for 150 tokens, the two in five that will
  not return within 400 from the three that will. From an expert's own past (seven numbers:
  time unused, the use before, counts fading at four rates) a learned rule orders them
  with an area under the curve of 0.80, where time unused alone gives 0.76 and the best
  single count 0.80; adding the picks' weights, visits, use in other texts or the co-use
  of other texts gives 0.80 to 0.81. The past is used up at about that point.
- **Who returns is decided at the router's cut.** The picks read are the light ones: a
  layer's tenth pick is read three to four times as often as its first, under the bound
  too. The
  router is flat around the cut (`results/drafting.md`: the eleventh expert would carry 0.75%
  where the tenth carries 0.83%), so whether a rarely used expert makes the ten at a given
  token is close to a draw that only the token itself settles.
- The literature says the same of its own traces: learned rules built to imitate the
  bound stay well above it (`docs/prior-art.md`, LRB and Hawkeye).

### Tried, and no better

| idea | held out, reads a token (recommended: 23.9) |
|---|---|
| a use counted by the weight of its pick (its place among the ten, kept in every trace) | 23.9 |
| learned on seven of an expert's own numbers (logistic, "returns within 400 tokens") | 24.0 |
| and its picks' mean place, and uses by weight | 24.0 |
| and visits (returns after 50 idle tokens), their fading count, uses this visit | 25.4: orders the rows better, replays worse |
| and its use in other texts (a prior, from the warm-up and the tuning texts) | 23.8 |
| and its recent use smoothed through the 32 main directions of co-use in other texts | 23.7 |
| a count fading in 400 tokens alone, the longer memory without the time unused | 29.1 |
| a rule per layer | not tried: today's reads are even over the layers, 0.4 to 0.6 a layer a token on wiki and rust (seen in an exploration that is not in the script) |

A prior and co-use are worth 0.1 to 0.2 reads a token for a table of 24,576 by 32 numbers
that would have to be made per model: not worth it.

### Never waiting

```
$PYCPU lab/qkeep.py $C nowait
```

There a pick memory lacks is stood in for, so the same count is distance from exact. On
the one text with recorded weights (wiki, a prompt of 1,000):

| | picks stood in for, a token | of all picks | of a layer's weight |
|---|---|---|---|
| today's rule | 23.2 | 4.84% | 3.80% |
| recommended | 20.2 | 4.21% | 3.21% |
| the same, a use counted by its weight | 20.2 | 4.20% | 3.15% |
| knows the future | 10.1 | 2.10% | 1.58% |

An eighth fewer stand-ins and a sixth less weight lost, for the same change. Counting by
weight ("a cache that counts weight", an earlier list's item 13) adds almost nothing: the
picks missed are light already. What that does to the output is for the mode's own check
(`run --save`, `run --follow`) to say.

### What the warm-up file is worth

```
$PYCPU lab/qkeep.py $C starts lengths
```

Each held-out text (of `chat` its first 5,000 tokens) from four starts: the launchers'
article; a recording of the text's own kind from another file (code for code: `rust`;
prose: the lab's article; conversation: the session's later 5,000 tokens); and a mixed
one, equal parts of code, document, prose and conversation in runs of 50 tokens by turns,
never the text itself. Mean of the four texts, today's rule:

| prompt | start | reads a token, first 250 written | first 1,000 | VRAM's share, first 250 | first 1,000 | while the prompt is read: reads a token | experts its batch trades into VRAM |
|---|---|---|---|---|---|---|---|
| 50 tokens | the article, 1,200 tokens (today) | 31.2 | 27.1 | 48.8% | 49.9% | 73.2 | 1,783 |
| | its own kind, up to 5,000 | 30.7 | 27.1 | 50.0% | 50.6% | 62.0 | 1,438 |
| | mixed, 5,000 | 30.6 | 27.1 | 49.1% | 50.0% | 60.9 | 1,443 |
| | mixed, 20,000 | 30.5 | 27.1 | 49.1% | 50.1% | 58.1 | 1,678 |
| 500 tokens | the article | 29.5 | 26.4 | 53.7% | 51.2% | 36.8 | 2,110 |
| | its own kind | 29.1 | 26.3 | 54.0% | 51.5% | 32.7 | 1,563 |
| | mixed, 5,000 | 28.8 | 26.2 | 53.7% | 51.3% | 33.6 | 1,723 |
| | mixed, 20,000 | 29.0 | 26.2 | 53.7% | 51.4% | 34.3 | 1,836 |
| 3,000 tokens (reply: 1,354) | the article | 27.4 | 27.1 | 56.0% | 57.1% | 30.7 | 2,243 |
| | its own kind | 27.3 | 27.0 | 56.1% | 57.3% | 26.2 | 1,133 |
| | mixed, 5,000 | 27.1 | 27.0 | 55.7% | 56.9% | 28.0 | 1,556 |
| | mixed, 20,000 | 27.3 | 27.0 | 55.7% | 56.9% | 28.6 | 1,521 |

- **A start of the right kind is not worth a read a token of what is written**: at most
  0.7 over the first 250 tokens, nothing over the first 1,000, at any prompt length; and
  VRAM's share moves by a point at most. The prompt washes the start out, a short one
  too: its batch trades 1,100 to 2,200 experts into VRAM by its own counts, two more move
  a token, and RAM turns over in 150 tokens.
- **It shows while the first prompt is read**: 10 to 15% fewer reads (30.7 to 26.2 a token
  of a long prompt, counted a token at a time; a batch reads an expert once for all its
  positions, so fewer in the engine) and a third to a half fewer trades into VRAM. That is
  the time before the first token of a session, once.
- **Length does not matter, nor mixed against one per kind**: mixed warm-ups of 300 to
  20,000 tokens give 26.8 to 27.3 reads over the first 250 after a long prompt and 30.1 to
  31.4 after 50 tokens; the differences between kinds are of that size. If a file is
  made for the first prompt's sake, one mixed file of 5,000 tokens is enough.
- **The recordings are warm-up files as they are**: `--learn` writes what `WARM` reads
  (`tiers.rs`'s `Trace`: four u32, then the picks as u16), which is how the article's was
  made. A mixed one: `$PYCPU lab/qkeep.py warm OUT.bin A-picks.bin B-picks.bin ...` (equal
  parts in runs of 50 tokens by turns, so that the file's last tokens, which RAM starts
  with, are of every kind; `A-picks.bin:FIRST:TOKENS` takes a part).
- **A caution for the recommended rule**: its counts start from the warm-up, and after a
  prompt of 50 tokens they mislead it for a while: 35.3 reads over the first 250 tokens
  where today's rule reads 31.2 (27.6 and 27.1 over 1,000); from 500 tokens of prompt on
  it is ahead (28.7 for 29.5, 25.6 for 27.4). In the engine the counts should start with
  the conversation, not with the warm-up: not replayed.

### What the engine does not record, and what is not done

- **The router's scores beyond the ten picks.** `--learn` keeps the picks, in order of
  weight. Whether an expert that nearly made the ten (the eleventh to the thirtieth) is
  one that returns could not be tested: a trace of each layer's thirty best experts would
  allow it. It is the one source of knowledge left that the picks do not hold. (Tested since, with the router's
  best 64 recorded: as worth in this rule, 1.8% fewer reads at best; `results/archive/placement-history.md`.)
- The engine's batch leaves RAM otherwise than the replay's prompt does (of each layer
  its 158 most picked experts of the last batch, `cpu_layer`); by the table above, how RAM
  starts is gone within 150 tokens.
- Not built, not measured on the rig: every number is a replay's count.
- One conversation, written by hand around real files, and one text the model wrote
  itself; no recorded session of Claude Code.
- The rules of the literature follow their papers' summaries (`docs/prior-art.md` says how
  each was checked), not their authors' code.

## Qwen3.8-Flash-Next: numbers

### Stages 2 and 3: experts in the tiers, exact: 17 to 18 tok/s

Commit `5d71af3`: the gate and the speed run on
that build. A hot set from a recorded warm-up fills what VRAM has left beside the
fixed weights, the state and the keys and values; the GPU computes the picks it holds,
the CPU the rest from RAM; a miss is read from the SSD and waited for. No moves, no
read-ahead, no batches yet, and nothing tuned.

```
engine verify MFLASH C/qwen-engine/warm-wiki-300.bin C/model-check-qwen.bin --vram-gb 9.9534
engine run MFLASH C/qwen-engine/warm-wiki-1200.bin C/qwen-ref/prose-tokens.bin --tokens 100 --ctx 32768
```

| The runs, one job | Result |
|---|---|
| 46 tokens against the lab's reference, experts in three tiers | all 2,208 picks the same, KL 1.3e-9, the same top token at 46 of 46 |
| hash of record for this gate (3,600 experts in VRAM, pinned with `--vram-gb`) | `14cda30d5048164a` |
| load, context of 32,768 | 17.4 s; VRAM 15.07 GB of 15.57; 3,021 experts in VRAM, 7,201 in RAM |
| 100 tokens written | **17.3 tok/s** (other runs: 18.2 to 18.4) |
| a token: GPU and hand-offs, SSD, CPU experts | 15.4, 23.8 and 17.8 ms |
| a token's experts by tier | VRAM 28.8%, RAM 64.8%, SSD 6.4% |
| the 46-token prompt, one token at a time | 15.0 tok/s |
| tests; gpt-oss's hashes of record on this build | 46; unchanged |

- **Three and a half times llama.cpp** on the same file (5.1 tok/s), with the same
  tokens as the reference. Below the control's speed (Qwen3.8-27B in VRAM: 31.8 tok/s).
- Where a token's 57 ms go, and what each is waiting for (not repeated):
  - **SSD, 24 ms:** 31 experts a token read in their layer's turn and waited for. Never
    waiting removes it; reading ahead shortens it.
  - **CPU, 18 ms:** 311 experts a token from RAM at RAM's speed (47 GB/s). VRAM serves
    only 28.8% of the picks because the hot set was chosen on Wikipedia and the text is
    another: chosen from the prompt itself it would serve 56.5%. Experts that follow use
    (during the prompt above all) are worth about twice VRAM's share.
  - **GPU, 15 ms:** 8.4 ms of it the 8-bit products at 487 GB/s, which is the floor; the
    rest is the mixers' awkward shapes, kernels of one workgroup, and 1,016 dispatches a
    token.
- **Prompts are read one token at a time, at 15 tok/s.** For a coding client, whose
  tokens are mostly prompt, that is the first thing to fix (in work: batches).
- **Past 2,050 positions the engine is not the model yet**: the model's attention reads
  only the blocks its indexer picks, the engine reads all. Not built.

### What each tier policy would serve, from recorded routing

Counts, not time, and no rig: `lab/qtiers.py` replays the routing the engine recorded
(`engine run --learn`) through a hot set in VRAM and an LRU cache in RAM of the engine's
sizes (3,021 and 7,201 experts at a context of 32,768). Routing is exact, so it does not
depend on the tiers that recorded it. **On the run the engine measured (the 100 tokens
after a 46-token prompt, hot set from Wikipedia) it gives the engine's own counts: VRAM
28.8%, RAM 64.8%, SSD 6.4%, 30.7 experts read a token.**

```
python lab/qtiers.py C/qwen-engine/warm-wiki-1200.bin C/qwen-engine/prose-146.bin 46
```

| Another text than the warm-up's: shares of what is written | VRAM | RAM | SSD |
|---|---|---|---|
| hot set stays (what the engine does now) | 28.8% | 64.8% | 6.4% |
| 2 moves a token, from the prompt on | 42.6% | 51.0% | 6.3% |
| the prompt read in a batch, its most picked experts moved into VRAM (1,072 moves) | 54.2% | 39.1% | 6.6% |
| the same, then 2 moves a token | 57.4% | 35.9% | 6.7% |
| the same, then 8 moves a token | 62.8% | 30.2% | 6.9% |
| hindsight's hot set | 78.7% | 15.6% | 5.7% |

| The same article (warm-up on 600 tokens, shares over the next 600) | VRAM | RAM | SSD |
|---|---|---|---|
| hot set stays | 63.8% | 30.1% | 6.1% |
| 2 or 8 moves a token | 66.0% and 66.2% | | 6.3% and 6.9% |
| hindsight's hot set | 69.4% | 24.2% | 6.5% |
| RAM's 20 GB in 3 bits (9,260 experts) | 63.8% | 32.9% | **3.3%** |
| 24 GB of RAM as stored (8,641) | 63.8% | 32.2% | 4.0% |
| 24 GB of RAM in 3 bits (11,112) | 63.8% | 34.5% | 1.7% |
| 2 GB more of VRAM for experts (3,760) | 68.9% | 26.1% | 4.9% |

| Tokens read together | Experts a layer needs, of 512 | In all |
|---|---|---|
| 8 | 44 | 5.7 GB |
| 64 | 153 | 19.8 GB |
| 256 | 254 | 32.9 GB |
| 1,024 | 345 | 44.8 GB |

What it says for the order of work:
- **Moving the prompt's experts into VRAM is worth the most**: VRAM's share of a new
  text nearly doubles, and with it the CPU's 18 ms a token falls by about 40%. Moves a
  token add 3 to 9 points more on a new text, 2 on a text the hot set already fits.
- **The SSD's share does not move with the hot set**: 6 to 7%, about 30 experts a token,
  is set by how many experts RAM holds. Exact mode pays for them in every token (24 ms
  today); what removes them is never waiting, or shortens them reading ahead, or halves
  them a smaller form in RAM or 4 GB more of it.
- **A batch is bounded by experts, not by positions**: 1,024 positions need two thirds
  of every layer's experts, 45 GB, of which RAM and VRAM hold 28 GB at best; a layer at a
  time, as gpt-oss's batch goes, a layer's 345 experts (0.95 GB) fit in RAM easily.
- One article and one short text; the counts are exact for those, the shares on other
  texts will differ.

## Another program's GPU memory beside the engine, and how an engine ends

**Status:** What another program's use of the GPU's memory does to the engine, and how an engine is ended without a reset of the GPU (2026-11-27). Its outcome is in the launchers: they leave 1.2 GB of GPU memory for other programs, as [../../docs/benchmarks.md](../../docs/benchmarks.md) lists among the defaults, and ask an engine to stop before ending it. Since 2026-12-08 the load also makes the VRAM the driver took at a session's first requests, which had used up most of that spare (section 6). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

2026-11-27. In a real session of Claude Code on the engine (the 8-bit file, a context of
131,072, 1,724 experts in VRAM), a browser was opened beside the engine. Windows wrote a live
kernel report of a GPU engine's timeout (code 141); then the engine's next reply had one tick
of 2.6 s, and the engine was stopped. This record says what another program's use of the GPU's
memory does to an engine, measured with a tool that takes memory in steps. It also says how an
engine is ended without a reset, and what the spare that the launchers now leave costs.

`MAIN`, `C`, `E`, `MFLASH` as in `results/README.md`, `MQ8` as in `results/files.md`. Every run
is one rig job of `lab/vram.sh` (its header says the modes) or `lab/vram-edge.ps1`; logs are in
`$C/vram-yield/`. GB are 1e9 bytes throughout, as the engine's own lines have them.

### The findings

1. **Memory pressure stalls the engine; in these runs it reset nothing.** Another program's
   allocation lowers the engine's budget (VK_EXT_memory_budget) at once, by the amount taken.
   Nothing of the engine's moves, and its speed does not change, until the card is full. That came
   at 1.07 GB taken beside an engine that left 0.5 GB. From there Windows evicts the engine's
   memory and each token waits inside its submissions for it: 0.6 to 2.0 s a token. Given back,
   the engine is whole again in 2 s.
2. **A browser's first seconds with a video page took 1.2 GB.** A page of text took 0.13 to
   0.38 GB.
3. **An engine ended in the middle of its GPU work makes Windows reset the GPU's engine.** A
   writing engine ended by bash's `kill` did so 2 times in 4. Each of its submissions waits, at
   every layer, for an event the CPU sets. Asked first instead (the new `KEYHOLE_STOP`, which the
   scripts now use), 0 times in 10.
4. **The reset of the session is not explained.** By its log's own seconds the engine was idle
   between two requests then, with nothing of its own on the GPU. Three bursts of 1.2 GB in 4 s
   beside an idle engine reset nothing.
5. **The launchers now leave 1.2 GB** (`KEYHOLE_SPARE_GB`). That costs 254 experts of the 4-bit
   file in VRAM, and the speed written moved no more than runs of the same thing differ.

### 4. The spare: `KEYHOLE_SPARE_GB`

The VRAM the load leaves free beside the engine, in GB. Both model families read it. Unset it is
0.5, as before, and every gate is as it was. `chat.sh` and `code.sh` set 1.2 unless it is set;
the app has it as "Room left on the GPU for other programs". With 1.2 GB left, a browser's 1.2 GB
reaches about the budget's room (1.13 GB) and stays about 0.5 GB below the card's filling (1.77 GB).

```
bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh spares q4 $MFLASH "0.5 1.2 2.0" --no-wait 0
CTX=131072 bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh spares q4-131k $MFLASH "0.5 1.2" --no-wait 0
bash "$MAIN/rig.sh" NAME 170 bash lab/vram.sh spares q8 $MQ8 "0.5 1.2"
```

The speed run of record (the 1,354-token code prompt, then 100 tokens), one run each:

| file, mode, context | spare (GB) | experts in VRAM | prompt (tok/s) | written (tok/s) |
|---|---|---|---|---|
| 4-bit, never waiting, 32,768 | 0.5 | 3,379 | 135.6 | 44.2 |
| | 1.2 | 3,125 | 122.8 | 42.6 |
| | 2.0 | 2,836 | 125.9 | 41.3 |
| 4-bit, never waiting, 131,072 | 0.5 | 3,267 | 124.5 | 39.8 |
| | 1.2 | 3,014 | 135.3 | 43.2 |
| 8-bit, exact, 32,768 | 0.5 | 1,757 | 75.4 | 11.00 |
| | 1.2 | 1,623 | 76.4 | 11.02 |

Each 0.1 GB is 36 experts of the 4-bit file, 19 of the 8-bit one. The speeds moved both ways by
less than two runs of the same thing differ, so their cost is not shown at this many runs.

### 5. What is not done

- **Giving VRAM back while the engine runs** is the next step, and is built only if resets or
  stalls are still seen with the spare. The bar is that no submission of the engine's idles more
  than about 0.5 s because another program took memory. The design: at the load, the VRAM experts
  of whole layers (7 layers is about 1.3 GB) go in buffers of their own, one a layer, so no kernel
  changes. A thread reads the budget every 100 ms. When it is under the engine's use plus
  0.25 GB, the engine gives back as many of those layers as it must at its next token, its next
  layer of a prompt's piece, or its next tick while idle: their slots empty, their jobs point at a
  stand-in, the buffer is destroyed. It takes them back from RAM once 0.5 GB more than a layer's
  buffer has been free for 10 s. Its price when nothing presses: no compute, nothing at a context
  of 32,768, and at 131,072 the key room the moved layers leave empty in their shared buffers:
  about 16 experts a layer of the 8-bit file and 28 of the 4-bit one, about what the spare costs.
  About 300 lines in the load, the moves and the server.
- The time Windows takes to lower a budget after another program allocates was read only once a
  second (it had fallen by the next second).
- Ctrl+C in a terminal was not run here (the console's handler is the stop's other way in); the
  forced ends and the app's checks used the file the scripts make.
- No control was run.

## The GPU's part of a written token, kernel by kernel

### Not done, not checked (the second pass)

- **Large pages**: not tried, as asked; by the RAM's numbers they would matter by less than 2%.
- **A context past 16,458 positions filled by a real prompt**: minutes of reading, past a job's
  limit. Beyond that size: loads, short runs, and kbench's step on random keys up to 131,000.
- **The head's yardstick** (the scripted session sampled, with and without `--head`) and the
  head's pass taken apart by the new timing lines: dropped for the rig's time. The head was
  measured once more, on the code reply with the 16-bit switch (above): it still loses.
- **The 16-bit switch** is measured on 500 tokens under exact routing, one session and three
  loads. Not with it on: the context going back, the head's gate, the contexts between
  32,768 and 131,072, the lossy yardstick's tasks.
- **The rows' last 0.36 ms** (the sixteen reads take about 1 ms beside the experts' reads):
  no cure found but the cache of recent rows, which was not wanted.
- **The ring's own share of the tok/s** at each context is not apart from the rows' in the
  size table; its experts are (77 more at 32,768, 126 at 49,152, 127 at 65,536, 221 at
  98,304, 288 at 131,072).
- **A prompt's tail as short runs** (a step's way, 8 positions at a time): seen to read faster
  on one run from a cold hot set (`h15-tails.txt`), not built. The piece that trades nothing
  below 256 positions is built and measured (above), on one reply after one tail with the
  same text either way; the session's last reply, 2.8% slower with the cure on one run, has
  no line of its picks.
- **What a real long read costs the reply after it**: my synthetic prompt cannot show it, and
  the logs of real sessions do not part it from the reply's length. The 60 tokens written after the
  synthetic prompt were not looked at.
- **The two long first replies** (3 to 6 ms a token slower than their share of picks in VRAM
  says) were not taken apart: the logs have no clocks.
- **The task yardstick under the wait rules**: not run to its end (the rule was withdrawn).
- **AMD's page** for the card's memory rate did not load; the 576 GB/s is the first pass's.
- No control was run. A subset of every piece's gates was run twice.

### What VRAM holds, by kind

By reading: `vram.py` lists the buffers `Qwen4::open_with` makes with the sizes of the
model's tensor listing (`$C/qwen4exp-tensors.txt`), at `--ctx 32768`, batches of up to 1,024,
no head, no switch (`d1-vram.txt`; with both switches `d2-vram-both.txt`). No rig.

| kind | buffers | MB | in wgpu's blocks, as it was | behind a switch |
|---|---|---|---|---|
| the routed experts in VRAM, 3,013 | 48 | 8,330.3 | 8,330.3 | |
| `attn_qkv_gate` with `ssm_beta_alpha` (Q8_0) | 36 | 1,613.7 | 1,613.7 | `KEYHOLE_IQ4`: 849.3 and 9.4 |
| keys and values of the context | 24 | 1,610.6 | 1,610.6 | `KEYHOLE_KV16`: 805.3 |
| the output matrix (Q8_0) | 1 | 675.4 | 675.4 | |
| a batch's rows, 1,024 positions | 34 | 619.9 | 703.3 | |
| `ssm_out` (Q8_0) | 36 | 601.6 | 604.0 | |
| `attn_q`, `attn_k`, `attn_v` (Q8_0) | 12 | 434.5 | 434.5 | `KEYHOLE_IQ4`: 212.3 and 33.4 |
| the mixers `hc_attn_*` (Q8_0) | 96 | 336.3 | 402.7 | |
| the shared experts (Q8_0) | 96 | 250.7 | 302.0 | |
| `attn_output` (Q8_0) | 12 | 200.5 | 201.3 | |
| the mixers `hc_ffn_*` (IQ4_NL) | 96 | 178.1 | 201.3 | |
| the routers (bf16) | 48 | 126.1 | 201.3 | |
| the recurrent layers' state and the n-gram layer's history | 73 | 118.0 | 156.2 | |
| the indexer's keys: the raw ring and the pooled keys | 24 | 56.6 | 62.9 | |
| the indexer's projections (bf16) | 12 | 39.3 | 50.3 | |
| the n-gram layer's projections (IQ4_NL) | 1 | 18.4 | 33.6 | |
| a step's and a short run's outputs, the long batch's lists | 9 | 10.7 | 11.7 | |
| norms and small weights | 291 | 10.3 | 16.4 | |
| the rotation table | 1 | 8.4 | 8.4 | |
| the output mixer (IQ4_NL) | 2 | 3.7 | 4.2 | |
| all but the routed experts | 952 | 6,913.0 | 7,294.0 | both switches: 5,164.0 |

- **Against the driver**: with the experts the buffers are 15.243 GB and the driver says
  15.36 used: some 104 MB more (73 before the memory change). Named: 13 MB of rounding left
  under 1 MiB; some 31 MB for the 470 allocations of a buffer's own. Not split by
  reading: the unused halves of the buddy chunks (at most 32 MiB), the 130 large
  allocations' granularity, and what wgpu and the driver keep for the process.
- **500 MB are kept free** (`MARGIN`), the room of 181 experts, so that Windows does not move
  the process's memory into RAM.
- **What is there to take next, by this list.** The two largest kinds have their switches.
  Then the output matrix (above: not worth it). Then a batch's rows: a smaller batch does not
  pay (above), but the rows of the linear attention, of the attention and of the n-gram layer
  are never in use in the same layer and could share memory, some 240 MB (87 experts). That
  is unverified: it needs a look at what the long batch's scratch borrows, and was not
  started. The fixed weights that are left (`ssm_out`, the mixers, the shared experts,
  `attn_output`: 1.57 GB) are the ones the lossy study says not to touch.

## Naming a token's misses ahead: the trace and the lab (2026-12-11; two traces on an RX 9070 XT, no gain)

`docs/negative-results.md` ends two searches the same way: what RAM and VRAM hold lacks foresight, not a
better rule, and the processor's cache as a tier "would come back with a guess that names 70%" of the CPU's
picks, where the next layer's router run one layer early names 48 to 51% with four a layer. Published
predictors (`docs/prior-art.md`, "Reading experts ahead of need") are the next layer's router, tables, an
LSTM and trained gates; none was measured on a model whose expert use is as flat as Qwen4-35B-A3B's. This
is the harness to ask it here, offline, before anything goes into the engine's passes, and its first answer:
a probe on h′ does not name the misses well enough.

### What was built

- **`engine run ... --foresight OUT.bin`** (engine/src/qwen4/foresight.rs; off unless given). Once the
  prompt is read the command sets the existing `record` (as `verify` does), and between two passes it
  writes, for every written position, h′ of every layer (the experts' input, which the router reads), the
  picks, and which experts VRAM held as the pass began (`Qwen4::vram_held`). Nothing in a pass changes and
  without the flag nothing of it runs; with it a token pays the copies and the writes (some 0.33 MB a
  position for Qwen4-35B-A3B), so a traced run's tok/s is not the engine's.
- **`lab/foresight.py`** (numpy only). A miss is a pick VRAM did not hold. For two horizons, the next
  token at the same layer and the same token at the next layer, it trains a linear probe and a two-layer
  MLP a layer at a time on the first 75% of the positions (the traces given, in order), and on the rest
  scores the recall of the misses among the k experts VRAM did not hold that it ranks highest, against the
  70% bar, beside two rules with no training (the experts picked now; those picked most in the last 64
  tokens). It prints what the probes would cost a written token: their weights in f16 and the time to read
  them from VRAM or RAM.

Checked on the CPU: `qwen4::foresight::tests` writes a file of two passes and reads it back by the layout,
and `python -I lab/foresight.py self-check FILE` reads that same file (`KEYHOLE_FORESIGHT_TEST=FILE`); on a
synthetic trace whose next picks are planted in h′ the linear probe names 72.5% of 331 misses at k = 4
where chance is 25%.

### Two traces on the card

UD-IQ4_XS on an RX 9070 XT with a Ryzen 9 5900X, without the head (with drafts the next token is often run
in the same pass, where no move made between passes could serve it), `KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2
KEYHOLE_BAR=0 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_FEW=1 $E run $MUX engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N
--ctx 32768 --ram-gb 16 --foresight OUT.fs`:

- the code prompt (1,354 tokens), 600 written: the same text traced and not (the `written:` line's md5
  `6c27cc72e1f3`, main's), 26.20 tok/s traced for 79.96; VRAM held 57.4% of the experts and 94.2% of the
  picks.
- 17,814 tokens of this repository's text, 900 written: VRAM held 51.5% of the experts and 95.6% of the
  picks.

`python -I lab/foresight.py eval code.fs,long64.fs --ahead both --k 2,4,8,16`: trained on the code reply and
first 525 or so positions of the second, scored on its last 375 (1,500 positions x 40 layers; 4,403 misses
held out, 0.29 to 0.30 a layer a token). Recall of the misses among the k free experts ranked highest:

| a token ahead (the next token, the same layer) | k = 2 a layer | 4 | 8 | 16 |
|---|---|---|---|---|
| the experts picked now | 9.8% | 15.8% | 24.3% | 35.6% |
| those picked most in the last 64 tokens | 10.2% | 16.1% | 24.4% | 35.7% |
| linear probe | 9.4% | 15.0% | 22.8% | 33.4% |
| MLP, 128 hidden | 6.2% | 10.6% | 17.6% | 28.9% |

| a layer ahead (the same token, the next layer) | k = 2 a layer | 4 | 8 | 16 |
|---|---|---|---|---|
| the experts picked now (the token before's at that layer) | 9.8% | 15.8% | 24.3% | 35.6% |
| those picked most in the last 64 tokens | 10.2% | 16.1% | 24.4% | 35.7% |
| linear probe | 29.1% | 39.2% | 49.4% | 60.6% |
| MLP, 128 hidden | 16.3% | 24.0% | 34.5% | 46.0% |

- A token ahead, neither probe does better than the rule with no training: h′ says little of the next
  token's misses beyond what the picks now say.
- A layer ahead, the linear probe names more than the rules, but at four a layer 39.2%, under the next
  layer's router run one layer early (48 to 51% of the CPU's picks, `docs/negative-results.md`), which
  costs one small product; at sixteen a layer 60.6%, under the 70% the cache tier needs, and its weights
  (47 MB in f16, some 74 us a token from VRAM, by arithmetic) would cost more than such a tier saves.
- The MLP does worse than the linear probe everywhere: 1,500 positions are few for 2,304 features a layer,
  and both probes overfit. More traces, of several kinds of text, before this comes back.

Not done: the misses are VRAM's as the host's map saw them at the pass's start (a move that lands during the
pass counts as held); the probes see one token's h′, not earlier tokens', the drafts' or the head's states.

## A second PC: RX 9070 XT (RDNA4) and Ryzen 9 5900X (no AVX-512)

### The VRAM left spare: 1.2 GB against 0.6

The benchmarks' `KEYHOLE_SPARE_GB=1.2` (docs/benchmarks.md) against the engine's own 0.5 and the
app's 0.6: with `KEYHOLE_VRAM_WATCH=256`, the code prompt and 600 tokens, `KEYHOLE_SPARE_GB` in turn
`1.2 1.0 0.8 0.6 0.6 0.8 1.0 1.2`, the text the same in all eight. Other programs held some 1.8 GB of the card's 16, so the budget was 14.2 to 14.4 GB.

| spare GB | experts in VRAM | picks from VRAM, read / written | written tok/s | read tok/s |
|---|---|---|---|---|
| 1.2 | 5236, 5286 | 94.4-94.5% / 92.3-92.4% | 120.92, 145.97 | 685.96, 696.12 |
| 1.0 | 5385, 5349 | 94.6-94.7% / 92.5-92.6% | 145.93, 139.34 | 696.00, 685.34 |
| 0.8 | 5489, 5442 | 94.8-95.0% / 92.8-93.0% | 148.78, 144.94 | 703.25, 693.58 |
| 0.6 | 5601, 5568 | 95.0-95.1% / 93.2-93.3% | 149.24, 144.51 | 696.39, 684.65 |

From 1.2 to 0.6, some 330 experts more in VRAM and 0.9 points more of the written picks there. The
tok/s moved less than between two runs of one setting (the first run of the job, 120.92, is the
outlier). After each load VRAM_WATCH saw no change of 256 MB or more, so nothing was moved out to
RAM at 0.6 with no other program starting meanwhile. The engine's default stays 0.5 GB; only the
benchmarks' 1.2 costs those experts.

## Qwen3.8-Flash-Next from its 8-bit file

### What memory holds

An 8-bit expert is 1.89 times a 4-bit one, so the same VRAM and the same 24 GB of RAM hold about
half as many. The load lines of the runs below, at the launchers' settings (context 32,768,
24 GB of RAM; one run each):

| the load | the 8-bit file | the 4-bit file, the same hour |
|---|---|---|
| for the code reply (batches of up to 1,354) | 21.6 s: 1,715 experts in VRAM, room for 4,584 in RAM (locked) | 25.0 s: 3,310 and 8,642 |
| for the prose reply (batches of up to 46) | 18.7 s: 1,876 and 4,584 | 23.6 s: 3,629 and 8,642 |
| served to the chat window (`code.sh`, batches of up to 1,024) | 19.6 s: 1,761 and 4,584; the window ready after 22.1 s | |

In the same runs a VRAM expert took the GPU 11.4 to 12.3 us where a 4-bit one took 5.2 to 5.6,
and a RAM expert took the CPU 86.4 to 87.8 us where a 4-bit one took 43.5 to 44.2: both in
proportion to the bytes.
