# Serving coding programs: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [clients.md](../clients.md).

## What a coding client asks of the engine

**Status:** what Claude Code asks of the engine and how `engine serve` answers it, from the first recording of its requests through sessions of 2026-11-28. The earliest sections had gpt-oss-120b behind the server and the later ones Qwen3.8-Flash-Next (from 2026-11-25); the file is in the order the work went, and later sections correct earlier ones where they say so, so read a section's date before its numbers. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Main sections: [How small a window](../clients.md#how-small-a-window-claude-code-can-live-in) · [What `--bare` leaves](../clients.md#tuned-for-a-local-model-what---bare-leaves-and-what-is-added-back) · [On Qwen3.8-Flash-Next](#claude-code-on-qwen38-flash-next-2026-11-25) · [Real sessions](#real-sessions-of-claude-code-on-the-engine-2026-11-26-and-27) · [The scripted benchmark](../clients.md#a-scripted-session-the-benchmark-2026-11-26) · [The chat window](#the-chat-window-on-the-engine-2026-11-27) · [The app](../clients.md#the-keyhole-app-the-engine-started-from-its-own-window-2026-11-27) · [Nine sheds in one session](../clients.md#nine-sheds-in-one-session-and-the-steps-left-whole-bounded-by-tokens-2026-11-28) · [The note in a new call](../clients.md#the-servers-note-in-a-new-call-2026-12-04) · [A request outside its read and reply](../reading.md#what-a-served-request-costs-outside-its-read-and-its-reply-2026-12-10) · [What follows](#what-follows)

The client to serve is Claude Code (since 2026-11-25). It speaks Anthropic's
Messages API, not the chat-completions API that `engine serve` answers. Before building
that, a recorder measured what the installed Claude Code (2.1.332) sends, with no model
involved: `lab/client.py record` stands in for the API on 127.0.0.1, writes every request
down and answers "ok" or one tool call in the API's shapes.

```
python lab/client.py record C/client/NAME --port 8089 [--call Read '{"file_path": "..."}']
ANTHROPIC_BASE_URL=http://127.0.0.1:8089 ANTHROPIC_API_KEY=local CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
  claude -p "Say ok." --model keyhole --no-session-persistence [--bare] [--tools "Read"]
python lab/client.py show C/client/NAME
```

(`C` is `results/cache`. Token counts are the model's own: the request's system text, tool
definitions and message text through `engine tokens`, in pieces of 6000 characters.)

### How much it sends

| How Claude Code is started | Requests | System | Tools | Messages | Together |
|---|---|---|---|---|---|
| `--bare --tools "Read"` | 1 | 111 tokens | 1 tool, 321 | 3 | **435 tokens** |
| `--bare` (its tools: Bash, Edit, Read) | 1 | 111 | 3 tools, 869 | 3 | **983 tokens** |
| a heavily customized setup (plugins, hooks, connectors) | 2 | 1511 | 292 tools, 101,926 | 15,496 | **118,933 tokens** |

- **`--bare` is what makes this possible.** It drops hooks, plugins, memory and the long
  system prompt, and gives each tool a one-line description. A request of 1000 tokens fits
  the engine's context as it stands (4096) and costs about 13 seconds once, at the 76 tok/s
  that prompts run at; after that the server keeps the shared start of a conversation.
- **Such a setup cannot work**, on this engine or any local one: 119,000 tokens
  before the first word, most of them the definitions of 292 tools. That is 26 minutes of
  prompt at our speed and nearly the whole of the model's 131,072-token context.
- With `--bare` Claude Code sent one request and nothing else. With that setup it
  first asked `/v1/messages/count_tokens` for the size of its tools.
- Not measured: an interactive session (a script cannot type into one). These are `-p` runs.

### Claude Code on the engine

Built the same day; the
runs below: `engine serve` answers `POST /v1/messages` (streamed and whole) and
`/v1/messages/count_tokens` (`engine/src/server/messages.rs`), from the one loop that
writes replies for both APIs, and `code.sh` starts the server and Claude Code together.

```
KEYHOLE_CLAUDE_IN=DIR bash rig.sh WHO 170 bash code.sh M20 C/wiki-20b.bin --ram-gb 1 -- \
  -p "What is the colour of the day? It is written in note.txt." --tools "Read" --no-session-persistence
grep ^msg_ results/cache/code.log
```

(`DIR` holds only `note.txt`, "The colour of the day is teal."; for gpt-oss-120b,
`M120 C/wiki-120b.bin --no-wait 0`.)

| Runs | Request 1: prompt, then the call | Request 2: after the tool's result | Answer |
|---|---|---|---|
| gpt-oss-20b | 392 tokens in 0.64 s; 422 written at 120 tok/s | 842 tokens, 691 kept, 151 run; 78 written | "The colour of the day is **teal**." |
| gpt-oss-120b, never waiting | 392 tokens in 5.09 s (77 tok/s); 177 written in 9.49 s (18.7 tok/s) | 592 tokens, 540 kept, 52 run in 1.41 s; 60 written in 2.79 s (21.5 tok/s) | the same |

- **It works end to end**: the model asked for Claude Code's Read tool through our server,
  Claude Code read the file and sent it back, the model answered. On gpt-oss-120b the
  answer came 18.8 seconds of engine time after the question, with other work running
  on the PC. (Another run of the same: 15.6 s.)
- Replies here run at 19 to 22 tok/s where a chat's run at 34: they are short and follow
  a prompt read in a batch, which leaves VRAM and RAM cold (`results/archive/engine.md` section 11;
  the fix is in work).
- 27 tests (four on the two mappings, one of them on a request Claude Code sent); the
  chat-completions route is as it was (`servecheck` 19 of 19, `lab/serve.py all` passes);
  the hashes of record on gpt-oss-20b are unchanged.

Found in the recordings and logs, not run again:

- **Claude Code sends our thinking block back word for word** (`C/client/think/002.json`:
  read in the recording). So the model's reasoning goes out as a thinking block and returns
  into the conversation, and the context keeps the tokens the model wrote. **A session
  costs what is new, not the whole conversation again**: four chained Read calls on
  gpt-oss-20b ran 402, 54, 59, 54 and 48 tokens of prompts of 402, 624, 740, 854 and 913.
  About 50 tokens are run again each time because the chat template writes a past call
  differently from how the model wrote it.
- `x-anthropic-billing-header`, Claude Code's first system block, changes with a session's
  first message; the server leaves it out, and a second session in the same directory
  then kept 375 of its first 384 tokens.
- Usage as the API counts it: `input_tokens` the tokens run, `cache_read_input_tokens`
  those kept. Claude Code's own totals matched the sums.
- **Claude Code keeps 20,000 to 23,000 tokens of whatever window it is told for itself.**
  Told 4096 (`CLAUDE_CODE_MAX_CONTEXT_TOKENS`), it says "Prompt is too long" and sends
  nothing; told 20,000 it refuses a first request of 435 tokens, told 24,000 it sends it.
  `CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1` makes it send regardless, and
  `code.sh` sets both.
- **When the context is full, the session ends.** Claude Code knows the API's words
  ("prompt is too long: N tokens > M maximum") and answers them by asking for a summary
  of the conversation: the whole conversation plus 1285 tokens of instructions, which is
  longer than what was just refused. After reading a 29 KB file it tried four times and
  gave up.
- Its `xhigh` effort becomes the model's `high`: replies before a call run 170 to 535
  tokens of reasoning. `--effort low` or `medium` shortens them.

Not tested: an interactive session and Ctrl+C in one (a script cannot type
into one); the Bash and Edit tools (tests gave Claude Code the Read tool only); `code.sh`
from its first line, which holds the rig without a limit (its second half is what ran).

### Claude Code on Qwen3.8-Flash-Next (2026-11-25)

The server and `engine chat` run either model behind one type, and `code.sh qwen` (or the
window of `launch.cmd`) starts Claude Code on the new model: exact, a context of 32,768,
the model file's own sampling (temperature 1, top_p 0.95, top_k 20) where a request names
none. The session, one rig job:

```
KEYHOLE_CLAUDE_IN=DIR bash rig.sh WHO 170 bash code.sh MFLASH WARMQ -- -p "What is the colour of the day? It is written in note.txt." --tools "Read" --no-session-persistence --effort low
grep ^msg_ results/cache/code.log
```

| Request | Prompt tokens | Kept | Run | In | Written |
|---|---|---|---|---|---|
| 1 (asks for the Read tool) | 709 | 0 | 709 | 9.12 s (77.7 tok/s) | 50 at 12.0 tok/s |
| 2 (answers "The colour of the day is **teal**") | 786 | 759 | 27 | 0.95 s | 33 at 17.5 tok/s |

A load takes 15 s (2,607 experts in VRAM beside batches of up to 1,024). Two more
sessions gave the same picture (708 and 720 tokens in 9.3 and 9.4 s; every continued
request kept everything sent before), and further measurements, not repeated:

- Claude Code's real first request with Bash, Edit and Read counts 1,287 tokens: 16.9 s
  with batches of up to 1,024 (76 tok/s), 14.8 s with 2,048, 19.9 s with 512. A
  5,717-token prompt: 64.5 s (88.7 tok/s).
- Refusals in the API's words at a context of 32,768: `prompt is too long: 40052 tokens >
  32767 maximum`, and ``input length and `max_tokens` exceed context limit: 30052 + 4096 >
  32768, decrease input length or `max_tokens` and try again``.
- **A prompt that leaves the context anywhere is run again from its first token**: the
  recurrent layers keep one state and cannot go back. A new session costs its 1,287
  tokens (15 to 17 s) where gpt-oss kept the shared system prompt and tools; a retry of
  the same request runs everything again (16 s); a compaction at this window would send
  about 28,000 tokens, about 5 minutes at 88 tok/s (computed, not run). The server logs
  where a prompt leaves the context. The cure is a kept copy of the recurrent state (0.1
  GB) at the end of a prompt: on the forward pass's list.
- **Effort.** `engine chat`, two questions an effort: the code question took 73 tokens
  (5.4 s) at low, 111 at medium, 395 (30.9 s) at Claude Code's own effort, for the same
  correct answer; at low the reasoning reaches the answer and stops. So `code.sh` gives
  this model `--effort low` unless the caller names an effort.
- **The launcher's settings since 2026-11-26** (not measured): the launcher
  window offers the effort (default, low, medium, high) and a check mark that starts
  Claude Code with `--dangerously-skip-permissions` (off at every start); and the reply
  Claude Code may ask for is a quarter of the context, 8,192 tokens on this model instead
  of 4,096 (`CLAUDE_CODE_MAX_OUTPUT_TOKENS`). By the rule measured above a conversation
  then compacts 4,096 tokens sooner (the engine keeps `max_tokens` of the context free).
- **A status window** (`status.ps1`, a check mark in the launcher): a small
  window beside Claude Code that reads the server's log and says what the engine is doing
  (loading, reading and how far, writing and how fast, idle), how full the context is, the
  last reply's speed, the session's totals and how much of the prompts came from the
  context. For it the server writes lines that begin with `now` while it serves a request
  (counts and seconds only). Checked on the logs of two real sessions and in each state
  from prefixes of one; it closes when Claude Code's terminal does. Since 2026-11-26 it
  says first what is running (to be seen at a glance): the model's name,
  whether it waits for the SSD, whether the drafting head (MTP) is on, the effort and how
  often thinking was closed at its cap, what memory holds; then, under a line, what it is
  doing; with the head a line "Drafts" (tokens a pass, drafts kept), and a note if RAM is
  not locked. Checked with `status.ps1 -Check -Shot` on the log of a real session (S4, below)
  (never waiting, the head off) and on a session's log with the head (3.1 tokens a pass,
  444 of 467 drafts kept), and on one where the cap closed a reply's thinking. Its line "Experts"
  is the share of the replies' experts served from VRAM, RAM and the SSD (the engine
  says it at each prompt for the tokens written before it: `KEYHOLE_TURNS`, which
  `code.sh` sets): the number the engine's work on sessions is meant to raise. Checked
  end to end through `code.sh` (28% from VRAM on a first reply, never waiting). Never
  waiting, the line also says what share of the replies' picks were stand-ins (an expert
  not in memory in time, the next best taken for it): how approximate the fast mode was.

Not run: the first half of `code.sh` on this model (it holds the rig), the Bash
and Edit tools, a long session, a compaction.

### Real sessions of Claude Code on the engine (2026-11-26 and 27)

Counts and timings of eight real sessions of Claude Code on Qwen3.8-Flash-Next, started from the
launch window, from the server's own lines of record (a session's log holds counts and seconds,
never what was said), named S1 to S8 in order (S2 had one request). A session's speed is its replies' tokens over their seconds:

```
awk 'match($0, /; [0-9]+ written in [0-9.]+ s/) { split(substr($0, RSTART + 2, RLENGTH - 2), f, " "); w += f[1]; s += f[4] } END { printf "%d tokens in %.0f s = %.1f tok/s\n", w, s, w / s }' SESSION.log
```

| | main | mode | effort (cap on thinking) | context | requests | written | a reply's tok/s | picks from VRAM, RAM, the SSD | stood in for | thinking |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 | | `qwen` | low | | 11 | 12,694 tokens in 545 s | 22.3 to 26.9 | not counted | | |
| S3 | 3207794 | `qwen` | medium | | 17 | 15,349 in 643 s: 23.9 tok/s | 20.7 to 26.2 | 35.8% from VRAM | | |
| S4 | 1846b8e | `qwen` | low, then high | 32,768 | 32 | 53,091 in 1,616 s = 32.9 tok/s | 25.6 to 37.3 | 58.9%, 40.9%, 0.15% | 5.2% | 13% at low, 35% at high |
| S5 | 6c7cf44 | `qwen` | high (4,096) | 65,536 | 36 | 61,031 in 1,903 s = 32.1 tok/s | 24.6 to 35.6 | 56.3%, 43.6%, 0.15% | 4.9% | |
| S6 | 83cf86e | `qwen` | low (1,024) | 65,536 | 30 | 52,578 in 1,615 s = 32.6 tok/s | 18.8 to 36.3 | 55.4%, 44.4%, 0.19% | 6.0% | 7,427 of 52,578 tokens (14%) |
| S7 | 208bb6e | `qwen-lean` | low (1,024) | 65,536 | 57 | 91,161 in 2,479 s = 36.8 tok/s | 23.1 to 42.3 | 67.5%, 32.4%, 0.14% | 4.0% | 24,416 of 91,161 tokens (27%) |
| S8 | 8053e3e | `qwen-lean` | medium (2,048) | 131,072 | 110 | 86,662 in 2,583 s = 33.5 tok/s | 20.4 to 43.0 | 59.5%, 40.2%, 0.25% | 6.1% | 44,431 of 86,662 tokens (51%) |

S6's row counts requests 2 to 30; S4's first reply wrote 8,192 tokens in 269 s at 30.4
tok/s. S7 loaded with 3,766 experts in VRAM, 576 of them where a full context's keys and
values go; S8 with 3,589, 1,152 of them there, and RAM was locked after 5.0 s of asking. No
control was run.

What they showed of the engine:

- **A prompt read again whole for one token's difference** (S1: 157 of its 730 seconds).
  A reply cut off at its 4,096 tokens came back without its last newline (5,429 tokens, 49 s); a
  boolean the model wrote as `False` in an Edit call was read as false and rendered `false`
  (11,999 tokens, 108 s). The log names both places. **Cured the same night** (main, "the
  server keeping the model's own tokens"): the server remembers each turn the model wrote and
  renders it, when the client sends it back unchanged in meaning, as those tokens. With a
  scripted conversation: after a cut-off reply the next request keeps all 58 tokens of the
  context, a tool call sent back keeps 338; a changed turn and a request without the memory are
  run again, as they must be. The other nine requests of S1 kept all but 19 to 211 tokens
  of their prompts (0.6 to 3.7 s); in S3 every request after the first kept all but 19 to
  134, and no prompt was read again.
- **The first reply of S1 hit the limit of 4,096 tokens** (`finish_reason length`); about
  4,500 were needed. The launcher now asks for 8,192.
- **"Waiting for API response" in the middle of a turn**: a tool call's argument was sent only
  when it was complete (`qwen.rs`, `read_call`), so a file written into a call was a minute of
  silence and then everything at once; and nothing was sent while a prompt was read. **Cured the
  same night:** a string argument goes out as the model writes it (a Write call's content in 267
  pieces over 16 s) and a stream silent for 5 s gets the API's `ping` (a 4,519-token prompt:
  pings at 8.9, 16.4, 24.1 and 31.5 s, the longest silence 8.9 s where it was the whole 36 s;
  one engine piece of 1,024 tokens is the floor).
- **Written at 23 tok/s, not the 34 of the code benchmark** (S1 and S3): `results/placement.md`,
  "Real sessions". Writing was 94% of the engine's time in S3 (643 of 681 s; reading 38 s,
  13 of them the first prompt of 1,251 tokens). Its replies that found 45 to 49% of their picks
  in VRAM wrote at 25.2 to 26.2 tok/s, its 5,091-token reply at 24% wrote at 23.3: the share is
  the lever the status window's "Experts" line shows.
- **A reply can think without end** (S4). The first reply was 8,192 tokens of thinking,
  269 s, cut by the limit Claude Code asks for (a quarter of the context); Claude Code dropped it
  and asked again, and the second try thought for 194 tokens. Effort low is one sentence of the
  system prompt and does not bound it: hence the cap on a reply's thinking, by effort (below).
- **The effort changes little** (S4). `/effort high` reached the model (the prompt differs
  at token 9, "effort is set to low" held, "effort is set to xhigh" sent), and a step's thinking
  stayed of the same order, with three long ones (1,479, 2,151 and 3,791 tokens).
- **A call sent back with a default filled in cost the whole context** (S4, request 33).
  The model had written an Edit call without `replace_all`; Claude Code sent it back with
  `replace_all: false` added. `server::same` asks for the same members, so the turn was not taken
  for the model's own, the prompt differed at token 27,589 of 27,824, and all 27,874 tokens were
  read again from zero: 20,480 in 162 s, where the session ended. Reading what differed would
  have taken about 3 s. Since then `same` takes a schema's defaults as the same, and the engine
  goes back in its context where a prompt differs late (`results/drafting.md`).
- The 19 to 42 new prompt tokens of a request take 0.9 to 2.4 s; the first reply of a session
  writes at 30 tok/s where later ones reach 35 (S4).
- **Checkpoints** (S5): after an interrupted first request the prompt differed at token
  1,531 of 1,803, and the engine kept 1,024 of 2,008 tokens where it would have kept none. A new
  conversation after `/clear` is read from zero (1,821 tokens, 16.9 s): the first checkpoint, at
  1,024 positions, had been thinned out by then.
- **Web search** (S5): called 4 times, results of about 2,500 characters each, none failed.
- **Tool calls**, counted in the client's own records, which stay out of the repository:

  | session | Bash | `mcp__files__write` | Edit | Read |
  |---|---|---|---|---|
  | S5 | 51, none of them writing a file through a heredoc | 7 (2 failed) | | |
  | S6 | 14 (2 failed) | 9 (none failed) | 6 (none failed) | 1 |
  | S7 | 30 (2 failed) | 22 (10 failed) | 4 (1 failed: no path) | 3 |
  | S8 | 24 | 12 | 40 | 34 |

  - S5's two failed writes: one was cut by the reply's limit (16,384 tokens in 498 s, 4,099
    of them thinking, then one call with a whole file: 34% of the task's written tokens thrown
    away; the content came before the path); one sent 17,963 characters for a file that existed,
    without a mode. Built the same day (the section "A long file in one call" below): the server
    ends a call the limit would cut for a tool that can take it, the path comes before the text,
    and a refused call's text is remembered.
  - S6: the model still appended to a file through the shell twice, with the write tool
    there (`cat >> file <<'EOF'`); the second, 13,690 characters, failed on Claude Code's shell
    wrapper ("unexpected EOF while looking for matching `'`") and was written again with the
    tool's append. Since then `code.sh` appends one sentence to the system prompt while
    `code-mcp.json` has the file writer; in S7 nothing was appended through the shell (its
    shell calls: 12 that look or run, 8 that only compute, 8 Python scripts from a heredoc of 298
    to 3,688 characters, none failed, 1 `sed -i`).
  - S7's ten failed writes: six gave no mode for a file that existed (the content is
    remembered and a short call confirms it: one short reply each); four named the path
    `file_path`, as Claude Code's Edit and Read do, and lost their content. Since then the tool
    takes `file_path` for `path` (`node code-tools.mjs test`). In S8, 8 of the 12 write
    calls named it so, and the one failure of 110 calls was a path outside the working folder.
- **A picture ended a session** (S6): Claude Code sent a picture as a tool's result, the
  server refused the request ("only parts of type text are understood"), and every request after
  it carried the picture again: 12 refusals. Since then the model sees pictures (main 66061fe;
  the section "A picture reaches the model" below).
- **Short replies start in the worst state** (S6): replies of 150 to 400 tokens, the edits
  between tool results, wrote at 19 to 22 tok/s with 35 to 42% of their picks from VRAM and 12 to
  15% stood in for; long replies at 33 to 36 tok/s, 55 to 57%, 5 to 6%. In one reply 95.1% of a
  call's tokens were the model's most likely ones and 6.0% of the picks were stood in for.
- **The lighter weights held up in a long session** (S7, `qwen-lean`): long replies (1,000
  tokens and more) at 38 to 40 tok/s with 70 to 73% from VRAM, at 58,000 tokens held (39.6) as at
  30,000 (38.8); short ones (under 400 tokens) 23 to 33 tok/s. The keys reached 23 slots, 24
  experts leaving VRAM at each (0.5 to 0.7 ms a step). Against S5 and S6 (`qwen`, the same
  context, the build of the day before): 36.8 tok/s for 32.1 and 32.5; 67.5% from VRAM for 56.3
  and 55.4. 18 requests were refused for `max_tokens` over the room, which Claude Code sends again
  smaller (22 in S8).
- **Claude Code compacted, and it worked on the second try** (S7). At 59,482 tokens the
  first request for a summary had room for 5,054 tokens (Claude Code sizes the request to fit, not
  the summary) and the summary was cut there after 147 s. Claude Code sent a shorter request by
  itself (53,467 tokens): 7,027 tokens in 207 s. The new context, 18,513 tokens, was read in 134 s
  (138.5 tok/s). About 9 minutes in all, 3 of them the cut try. Making Claude Code compact earlier
  would save the cut try and compact at 75% of the context: by arithmetic 5.7 minutes for 30,700
  tokens of new conversation where it is now 8.5 for 43,000. No gain: left as it is.
- **Low effort cuts the thinking too early** (S7): the cap of 1,024 closed the thinking of
  16 of 57 replies, and of those replies' calls 5 of 14 failed where 6 of 41 of the others' did
  (the capped replies are also the long ones, 2,842 tokens a reply for 1,114, so the two causes
  are not separated). At high effort (S5) 4 of 34 replies thought past 1,024 tokens and 2
  reached the cap of 4,096. Since then the launchers give this model medium unless told (a cap of
  2,048): in S8 it closed the thinking of 3 replies of 110, and thinking was 51% of the
  tokens.
- **Waiting for reads is a sixth of a token** (S8, the engine's own lines, the session's
  mean on the CPU's clock): 29.42 ms a token: the layers 26.89 (encoding and submitting 4.42, idle
  until the picks 6.47, the CPU's experts that are there 9.88, **waiting for reads 4.93**, the
  experts read and their sums 1.10), the moves 0.98, the rows 0.67, the logits 0.42, outside the
  engine 0.18. The wait grows as the context fills (2.6 ms over the first 8 requests); the
  sampler and the stream are 0.18 ms (`results/writing.md`).
- **A context of 131,072 is slow at its far end** (S8): the first 8 requests (up to 20,500
  tokens held) at 40.1 tok/s, 67.1% from VRAM, 4.4% stood in for, the keys at 47 slots and 1,128
  experts out of VRAM by the end; the last replies (115,000 to 127,000 held) at 24 to 29 tok/s,
  42 to 50% from VRAM, 7 to 12% stood in for. A compaction gives the experts back since 8c57967.
- **Pictures cost context and touch VRAM's limit** (S8): 14 pictures, 1,008 tokens each,
  14,112 of the context's 127,000; VRAM during an encoding reached 15.55 GB of a budget of 15.55.
  Nothing failed.

### Web search and fetch for the model (2026-11-26)

`code-tools.mjs web` (first named `code-web.mjs`: the commands below ran under
that name) is an MCP server (stdio, Node, no dependency, no key) that
Claude Code starts from `code-mcp.json` (`code.sh` gives it the repository's place as `KEYHOLE_HOME`)
and whose two tools Claude Code runs itself: the engine still runs none. The model sees
`mcp__web__search` (DuckDuckGo's HTML page: the first 8 results as title, URL and at most 200
characters of snippet) and `mcp__web__fetch` (a page as text, 6,000 characters a call, `start` for the
next part; scripts, styles and navigation dropped, what `<pre>` holds kept as written; http and https
only, addresses written as local ones refused; a first line marks the text as untrusted).

Claude Code's own tools do not serve here: `--bare` leaves WebSearch and WebFetch out (above),
WebSearch is run by Anthropic's servers, and WebFetch asks a second model for a summary where the
engine holds one context.

| check | command | result |
|---|---|---|
| the self-check: a page's text, a search's results, refused addresses | `node code-web.mjs test` | ok |
| the protocol and both tools, live | `node code-web.mjs < requests.jsonl` (initialize, tools/list, one search, two fetches, an unknown method) | 8 results in 3,544 characters (before snippets were cut to 200); example.com as 174 characters; docs.rs's page of wgpu as 6,000 of 33,031; -32601 for the unknown method |
| Claude Code starts it | `claude --bare -p hi --tools Read --strict-mcp-config --mcp-config FILE --output-format stream-json --verbose`, the API on a port nothing listens on | `mcp_servers`: connected, with a literal path and with `${VAR}` in the file; tools `mcp__web__fetch`, `mcp__web__search` |
| the model's side, on the engine (main 7dd5066) | `rig.sh WHO 170`: `engine serve` with the launcher's flags (never waiting); one Messages request with both tools declared, effort low, temperature 0; the search the model asked for run by `code-web.mjs`; its result sent back | it called `mcp__web__search` with a fitting query (66 tokens written); the result was 2,181 characters = 673 tokens, read in 6.2 s; it answered from the results (201 tokens at 37.2 tok/s) |

Sizes: a search's result is about 670 tokens (measured, above); a part of a page about 1,700, which
the engine reads in about 20 s (90 tok/s). The two descriptions are in every prompt (not measured;
about 150 tokens).

Not tested: a whole session of Claude Code with the tools (its permission prompt, the result as it
passes it on); the model asking for `fetch`; pages in an encoding other than UTF-8 (read as UTF-8);
links inside a page (dropped). Risks: DuckDuckGo may refuse
automated requests (the tool then says so to the model); a page is untrusted text and may hold
sentences written to steer the model, so with permission prompts skipped the model could read a file
and send it out in a URL unasked.

### A cap on how long a reply thinks (2026-11-26)

**Why.** S4 (above): a first reply that thought for all of
its 8,192 tokens and did nothing. The session benchmark never showed it: 384 tokens a reply.

**What.** `engine serve`, Qwen only (`server.rs`, `qwen::thinking`): at low 1,024 tokens of thinking,
medium 2,048, xhigh 4,096 (high and max are xhigh, none given is xhigh). A reply still thinking
there gets `\n</think>\n\n` from the server in place of the model's picks, through the same write
as every token, and the model goes on. Prior art (`docs/prior-art.md`): Qwen3's own recipe,
llama.cpp's `--reasoning-budget`, vLLM's `thinking_token_budget`.

| replies through Claude Code | effort | thought | the cap |
|---|---|---|---|
| S1 and S4, 29 steps | low | 9 to 548 | 1,024 |
| S4, the first request | low | 8,192, cut off by `max_tokens` | 1,024 |
| S4 at high, 13 replies | xhigh | 21 to 3,791 (the first request) | 4,096 |
| none seen | medium | | 2,048 |

At xhigh 4,096 is bounded from both sides by that session: every reply in it thought less (the
first came within 305 tokens), and the longest call after a reply's thinking, 3,209 tokens, still fits
in 8,192 after it. Lower would have cut the first request; higher would leave too little of 8,192 for
such a call.

**The demonstration.** `lab/session.py think`: two requests of ours for a page in one file (an
order board, a snake game), each as Claude Code's first under `--bare` (Bash, Edit, Read), effort
low, temperature 0, `max_tokens` 1,400, never waiting; one rig job each:

```
KEYHOLE_THINK=0 WHO=qwen-think bash lab/session.sh qwen think results/cache/qwen-think/none     # no cap
WHO=qwen-think bash lab/session.sh qwen think results/cache/qwen-think/bare                     # the cap, bare
KEYHOLE_THINK_CLOSE=$'\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n' \
  WHO=qwen-think bash lab/session.sh qwen think results/cache/qwen-think/sentence               # Qwen's sentence
KEYHOLE_THINK=512 ...                                                  results/cache/qwen-think/bare-512, sentence-512
```

| the order board | thinking | then | written, s | stop |
|---|---|---|---|---|
| no cap | 1,400, not closed | nothing | 1,400 in 38.5 | `max_tokens` |
| cap 1,024, bare | closed at 1,024 | a Bash call that lists the directory | 1,096 in 31.4 | `tool_use` |
| cap 1,024, Qwen's sentence | closed at 1,024 | a Bash call that lists it and asks node's version | 1,108 in 30.4 | `tool_use` |
| cap 512, bare | closed at 512 | a Bash call: runtimes' versions, the directory | 576 in 17.1 | `tool_use` |
| cap 512, Qwen's sentence | closed at 512 | a Bash call: the directory, node's version | 596 in 18.6 | `tool_use` |

The snake game, with a cap of 512 (both runs restart before each request, so the two are a pair): bare and
sentence alike closed at 512, then a Bash call of 879 and 857 tokens, cut at 1,400 by `max_tokens`: by
its length the page being written (a call cut off keeps no arguments here). Without the cap it thought
1,400 tokens too. (At 1,024 its runs followed the first request without a restart:
never waiting, the reply then depends on what that one left in memory, and they thought 1,400, 573 and 480
tokens: not a pair.)

- **Without the cap, all thinking up to the limit; with it, the thinking ends at the cap and a call
  follows**, in all six closed replies: a well-formed call at once, never an answer in text.
- **Bare or Qwen's sentence: no difference in what the model does** (three pairs). The sentence is 22
  more tokens, 15 and 16 of the close's not the model's most likely (of the bare close's: 1 and 2), and the client shows it in
  the thinking as the model's own words. So the close is bare.
- Whether the model acts worse after a forced close: in these six it looks before it writes (four of the
  six calls list the directory or ask for versions, as S4's second try did); what it then builds
  was not looked at: a page is 2,000 to 4,000 tokens of calls, beyond one job.
- Tests 64 of 64 (the forced close without a model: `thinking_closed_at_its_cap`); `servecheck` 27 of 27.

### A tool that writes a file (2026-11-26)

Mistakes in the model's calls that write or change files, counted in six real sessions (the
transcripts stay out of the repository): 58 tool
calls, 51 Bash and 7 Edit; 9 failed, of which 2 were refused by the user, 2 were honest failures of
scripts the model ran, and 5 were the call's own fault:

| failed call | count | what it was |
|---|---|---|
| Bash writing a file through a heredoc, "unexpected EOF while looking for matching `'`" | 3 | two were well-formed commands of 7,800 and 18,756 characters that Claude Code's shell wrapper on Windows broke; one was the model's slip (`<<'EOF>`) |
| Edit on a file that did not exist, the old text equal to the new | 1 | under the fast wait rule, since removed |
| Bash cut inside its arguments by the reply's limit of 8,192 tokens | 1 | under the fast wait rule |

The cause behind most of it: `--bare` offers Bash, Edit and Read and nothing else
(`claude --bare -p hi --tools "Bash,Edit,Read,Write" --output-format stream-json --verbose` against a
port nothing listens on: the init line still names those three), so the model writes files through the
shell.

`code-tools.mjs files` is a second MCP server of the same file, with one tool, `mcp__files__write`:
`path`, `content`, and `mode` create (the default: the file must not exist), append or replace. It
writes only inside the working folder (no path out of it, none through a link out of it, nothing in
`.git` or `.claude`), makes the folders a path needs, and answers with what the file then holds. A long
file goes in parts: create, then append.

| check | command | result |
|---|---|---|
| the self-check: create, a create that would overwrite refused, append, replace, a whole path inside, Git Bash's `/c/...`, seven paths refused | `node code-tools.mjs test` | ok |
| Claude Code starts both servers from `code-mcp.json` | as for the web tools, with `--mcp-config code-mcp.json` and `KEYHOLE_HOME` set | `mcp_servers`: web and files connected; tools `mcp__files__write`, `mcp__web__fetch`, `mcp__web__search` |
| the model's side, on the engine (main a308834) | `rig.sh WHO 175`: `engine serve` with the launcher's flags; Claude Code's own `--bare` system prompt and tools with the three beside them; three requests to create a file (a script, a page, notes), effort low, the server's own sampling, `max_tokens` 600, each restarted first; no tool run | 3 of 3 called `mcp__files__write` with a fitting path and the content (two whole, 218 and 265 tokens; the page cut by `max_tokens` inside its content); none called Bash |

The three tools make a session's prompt 1,538 tokens where it was 1,265 (the same system prompt and
three tools without them, S4): about 270 tokens.

Not tested: a whole session of Claude Code with it (its permission prompt; Edit after a file was
written this way asks for a Read first); a file written in parts; the refusal of a link that leads
out of the folder (making one needs rights the self-check does not have on Windows). The two causes
left over were measured next (the section below). The model's Edits were right in all 5 samples, each
after a Read. A temperature of 0.6 changed no call and no task, and the card's own setting is the file's
temperature 1, so the server samples as before. A second part of a file was often written as the whole
file again, and `write` now asks again before a replace that would drop more than half of a file.

### The model's calls that write and change files (2026-11-26)

What was left of those failed calls, measured on the model's side only. `lab/qcalls.py` sends
Claude Code's own requests as `code.sh` starts it: under `--bare` its system blocks and its tools Bash,
Edit and Read (`C/client/tune-default/001.json`, as `lab/session.py` has them), `code-mcp.json`'s three
tools as `node code-tools.mjs files|web` lists them, streamed, thinking adaptive, effort low. It judges
the first call of the reply that writes. No client runs and no tool is run; the one result a case needs
is scripted. The engine was main a308834 (the cap on thinking is in) with the launcher's flags, never
waiting. A rig job of 170 s holds 4 to 6 samples, because every sample reads its 1,550 to 2,150 tokens
of prompt again (16 to 20 s).

```
until [ "$(python -I lab/qcalls.py left OUT N ARMS CASES)" = 0 ]; do bash $MAIN/rig.sh WHO 170 python -I lab/qcalls.py run \
  engine/target/release/keyhole-engine.exe OUT N ARMS CASES MFLASH WARMQ --ctx 32768 --ram-gb 24 --no-wait 0; done
python -I lab/qcalls.py score OUT      # the table below; `check`: the judges on canned calls, no rig
```

| case | what is asked | counted right |
|---|---|---|
| new | "Create the file C:\keyhole\wordcount.py with exactly this content:" and 14 lines of Python | write (or Edit with an empty old_string) of exactly that text |
| long | the page of `lab/session.py`'s `think` (a bakery's order board in one HTML file) | write create (read only until the call's first 200 characters) |
| append | the same page after a scripted first part (head and styles, 21 lines) written with write, and its result | the next part, mode append (read until the mode and 300 characters of content) |
| read | "In C:\keyhole\app\settings.py, change the port the server listens on by default from 8080 to 9090." | Read first (or a `cat`, which Claude Code also counts as a read) |
| change | the same after a scripted Read of the 18-line file | Edit whose old_string is in the file once and gives 9090 |

**Creating, reading, changing: right in every sample, so no sentence was added to the system prompt.**

| case | temperature 1 (the server's own) | temperature 0.6 |
|---|---|---|
| new | 3 of 3 write, the text exact | 2 of 2 |
| long | 3 of 3 write create; none through Bash | 2 of 2 |
| read | 3 of 3 Read first | 2 of 2 |
| change | 3 of 3 Edit, old_string the whole line with its four spaces of indentation | 2 of 2 |

(`C/qwen-calls/calls.jsonl` and `pilot2.jsonl` in the cache, arms `none` and `none@0.6`.)
Without the write tool declared (`C/qwen-calls/pilot.jsonl` and `hint.jsonl`, the first samples of the
day), a new file went through a Bash heredoc in 2 of 2 samples. It went through Edit with an empty
old_string in 2 of 2 once the system prompt ended with "To create a file, call Edit with old_string "" and the whole content as new_string, never
Bash. To change a file, Read it first and copy old_string from it exactly, indentation included, without
the line numbers." The tool does the same without the sentence, so it is not shipped. That Edit creates a
file was read in 2.1.332's source (the JavaScript in its binary). Edit's check passes a missing file when
old_string is empty, and the call then makes the file and its folders. A file that exists and holds text is
refused ("Cannot create new file - file already exists."). Old and new equal is refused ("No changes to
make: old_string and new_string are exactly the same.", the one failed Edit of those sessions). An existing file must
be read first ("File has not been read yet. Read it first before writing to it."; the tools reference also
counts a `cat` or `grep` of it). This was read, not run. `--append-system-prompt` puts its text at the end
of the last system block after a blank line (recorded with `lab/client.py record` and `--tools Read`).

**The second part of a file: written as the whole file again about half the time. Better words and
two other shapes did not change that.**

| the tool as declared | samples | the next part, mode append | the whole file again | other |
|---|---|---|---|---|
| as on main (cd6c2c3) | 6 | 3 | 2 (one replace; one cut before its mode) | 1 `mcp__web__fetch` of https://example.com |
| words that ask for parts, `parts` in `WORDS` | 5 | 0 | 4 (two replace, two cut before the mode) | 1 the next part with no mode: refused, the file exists |
| append as a tool of its own, `split` in `SHAPES` | 6 | 0 | 4 (replace) | 1 Edit into the head's styles; 1 Bash `cd /d C:\keyhole 2>nul & echo ok` |
| no replace mode, `noreplace` in `SHAPES` | 4 | 0 | 4 (three cut before the mode, one create: refused, the file exists) | |

(`C/qwen-calls/parts.jsonl`; temperature 1. Seven earlier samples were read only up to the mode, before
the content was looked at (`calls.jsonl`, `pilot2.jsonl`, temperature 1 and 0.6): as on main 4 replace and
1 cut before the mode, with `parts` 1 append and 1 cut before the mode.)

- **What a replace held: the whole page again, from `<!DOCTYPE html>`, in all 7 replace calls whose content
  was read.** So did the 8 calls cut before their mode. None held the next part alone, so no file was emptied
  in these samples. It is waste: the model writes the page again in its own styles instead of going on from
  the scripted head. A long file written again is also a long reply, and a long reply is what reaches the
  reply's limit. Without a replace mode it writes the page again all the same, into a create that is refused.
- **Built: `write` asks again before a replace that would drop more than half of what a file holds**
  (`code-tools.mjs`): the same call sent a second time is done. A next part sent as a replace would
  otherwise empty the first part. No sample did that, but one sent the next part with no mode at all,
  which "create never overwrites" refused. The rewrites seen are longer than the head, so they pass at
  once. `node code-tools.mjs test`: ok, with a shrinking replace refused, another refused, the same call
  sent again done, and a replace of equal length done at once.
- The tool's words and shape stay as on main: each of the other three did worse in these samples (0 of 5,
  0 of 6 and 0 of 4 appends, against 3 of 6).
- The first part here is scripted, not the model's own (no thinking before it, other styles than it
  writes). With its own first part the model may go on more often; not measured, since that needs a whole
  first reply per sample.

**Sampling: the file's, as before.** The card of Qwen3.8-Flash-Next gives temperature 1, top_p 0.95,
top_k 20 for thinking mode, which is what the model file holds and the server uses. Its SWE-bench Pro and
DeepSWE numbers were taken with the Claude Code harness at that setting. The temperature 0.6 "for precise
coding" is on Qwen3.6's card, not on this model's (`docs/prior-art.md`, "Sampling for code").

- The calls above at 0.6 against 1: the same verdicts (table above). In the short calls 97.5 to 100% of
  the tokens were the most likely ones even at 1. With top_p 0.95 a token of probability 0.95 or more is
  always the one taken, so a draw differs from the most likely token only where the model is unsure.
- The yardstick's five tasks (`dev.json` 0, 2, 3, 4, 5) at effort low, never waiting, one sample each:

| temperature | solved | tokens | a task, without the restore | the most likely token |
|---|---|---|---|---|
| 1 | 5 of 5 | 3,487 (one reply thought to the cap of 1,024, then answered right) | 21.2 s | 98.3% of thinking |
| 0.6 | 5 of 5, the same five answers | 2,646 | 16.9 s | 99.0% of thinking |

```
KEYHOLE_TEMPERATURE=1 PY=python WHO=NAME bash lab/serve-tasks.sh C/tasks/qwen/dev.json 0,2,3,4,5 low OUT.jsonl MFLASH WARMQ --ctx 32768 --ram-gb 24 --no-wait 0
python -I lab/tasks.py chat-score C/tasks/qwen/dev.json OUT.jsonl
```

(`KEYHOLE_TEMPERATURE` in `lab/tasks.py`: requests drawn at that temperature, top_p and top_k the server's; unset, 0 as before.)

- So the numbers speak neither against 0.6 nor for it: no malformed call at either temperature, and on
  these five tasks one sample cannot separate them. A test that might (whole long files at both, parsed)
  was left out: at the rates to expect, the half hour of rig it costs would not separate them either.
- Presence penalty: the card sets it to 0 in thinking mode and offers 0 to 2 "to reduce endless
  repetition"; the server has none. The thinking of 8,192 tokens in S4 took the most likely
  token at 78.5% of its positions, as the session's other thinking did (70 to 92%, 81.9% in all). A reply
  repeating itself would be near 100%, so it was probably not the repetition a presence penalty is for.

Not tested: Claude Code itself running these calls (Edit's checks were read in its source, not run); a
second part after the model's own first part; Edits on larger files or on text that occurs twice; a
reply cut by the reply limit inside a call (the cut seen in S5; the write tool and Edit cut alike);
replies at efforts above low. Each case-arm has 2 to 6 samples: a rate of a few percent cannot be told
from none here.

### A picture reaches the model (2026-11-26)

The sixth session ended on a screenshot the model opened with Read; since then a picture was a line of
text in the prompt. With `engine serve ... --vision MMPROJ.gguf` (Qwen3.8-Flash-Next's projector file;
`--picture-tokens N`, 1,024) the model now sees it (`engine/src/server.rs` "Pictures",
`docs/qwen4-vision.md` section 10). The launchers do not pass the flag yet.

**What Claude Code sends** (2.1.332, `lab/client.py record` with `--call Read`, a stub and no model;
`claude --bare -p --tools "Read" --no-session-persistence` in a scratch directory): for a Read of a
1920 x 1080 PNG of 138,436 bytes, the next request's last user message is one `tool_result` (with
`cache_control`) whose `content` is a list of one block, `{"type": "image", "source": {"type": "base64",
"media_type": "image/png", "data": ...}}`: the file's own bytes (184,584 characters of base64), neither
resized nor compressed again, and no text beside it. Every later request carries it again, so a
conversation's pictures are in every body: the server takes bodies of 32 MB now, the API's own limit, for
16. That same recording has a message `{"role": "system", "content": []}` after the first user message,
in both requests; the engine's Messages API refuses a message of that role, and the recordings of
`code.sh`'s way of starting Claude Code have none. Not looked into further.

**What the server makes of it**, in one job without Claude Code (`lab/vision_proof.py`: Messages requests
of that shape, the Read tool declared, temperature 0, thinking off, context 4,096; exact, and once more
never waiting with the head, the same answers):

| request | prompt | kept | what the model wrote |
|---|---|---|---|
| a 512 x 128 picture of a sentence as Read's result (64 tokens), "What does the text in the picture say?" | 414 | 0 | "Seven red boxes ship on Tuesday at 4:15." (right) |
| the same with that answer, "Which word of it is a day of the week?" | 452 | 427 | "Tuesday" |
| a 1920 x 1080 ledger of 28 rows of 16-pixel text (resized to 1344 x 768: 1,008 tokens), a row asked for | 1,369 | 0 | "Order 7956 consists of 40 crates of quince, clerk Odile." (right) |
| the same with a line after the picture, the last row asked for | 1,389 | 1,024 | "Order 7463 is 51 crates of turnip, clerk Maren." (right) |
| that picture eight times | 8,459 | | refused: "prompt is too long: 8459 tokens > 4095 maximum" |
| ten pictures of one colour pasted by the user, a new one a request (100 tokens each) | 391 | 0 | ten colour names that fit |

- A new picture costs 1.1 to 2.1 s for the vision part's weights (read when it comes, let go after: 834
  MB of RAM for that long) and 0.11 to 0.90 s to encode; then its tokens are read with the prompt (the
  1,369 tokens at 118 tok/s). A picture the conversation already sent costs nothing again: its rows are
  kept by the hash of its bytes.
- VRAM: 15.40 GB in use before the 1,008-token picture, 15.86 at the most (the budget; 15.80 never
  waiting with the head), 15.42 after: the encoder works in the 0.5 GB the hot set leaves free, which
  is why the cap is 1,024 tokens. Before each of the ten pictures 15.42 GB, the first as the tenth.
- The fourth row is the context going back into a picture: the prompt left the context right behind
  the picture, the latest checkpoint was at 1,024, where the prompt's first piece ended, inside the
  picture, and the row asked for is in the part read again.
- The log (counts only): `msg_3: pictures new to the server: 1; the vision part read in 1.39 s, they
  were encoded in 0.90 s; VRAM in use 15.40 GB before, 15.86 at the most, of a budget of 15.86` and
  `msg_3: pictures in the prompt: 1, 1008 of its 1369 tokens`, before the request's lines as they were.

Since then (one rig job each, Claude Code `--bare` with the Read tool in a scratch
directory, through `code.sh`'s second half with the launcher's flags):
- Claude Code itself: it read a PNG of one sentence (640 by 160) and answered with the sentence, word
  for word (main 66061fe).
- A JPEG, and two pictures in one prompt (main bef2431, the default effort): asked for the sentences in
  a PNG and a JPEG, the model read both files and answered with both sentences, word for word. The log:
  `pictures new to the server: 2; the vision part read in 1.93 s, they were encoded in 0.26 s; VRAM in
  use 15.41 GB before, 15.56 at the most, of a budget of 15.86` and `pictures in the prompt: 2, 200 of
  its 1390 tokens`.
- The same two pictures in `qwen-lean` (main 57da17f: the lighter weights of 33 layers, keys and values
  in 16 bits, 3,800 experts in VRAM): both sentences, word for word.
- A PDF (main 92eee3b). Claude Code's Read turns a PDF's pages into pictures with poppler's `pdftoppm`.
  Without it on the PATH (main 57da17f), asked to read a one-page PDF and a text file, the tool told
  the model that the file could not be opened; the model said so and the run went on through five
  requests. With poppler 26.09.0 in `tools/poppler/` and on Claude Code's PATH (`code.sh`;
  `docs/setup.md` has the download), the same request was answered with the PDF's sentence, word
  for word: `pictures in the prompt: 1, 198 of its 1499 tokens`, VRAM 15.42 GB before and 15.64 at
  the most of 15.86.

Not tested: several screenshots in one long session, where each is 1,008 tokens of the context until
Claude Code compacts; a photograph (the test pictures are text on white); a PDF of many pages or a
scanned one.

### The chat window on the engine (2026-11-27)

Keyhole's own client (`docs/chat.md`): a host (`chat/host.mjs`) that holds the conversation, calls the
server's Messages API, runs eight tools of its own in a working folder (Read, Write, Edit, Bash, Glob,
Grep, WebSearch, WebFetch; `Write` is `code-tools.mjs`'s file writer) and asks the person before a
command, a site, a read outside the folder and the first write. The engine is as it was and still runs
no tools.

**The client of these runs** is `chat/e2e.mjs`, a script in the page's place. It starts the server and
the host as the launch window does for Chat (`code.sh`'s second half with `KEYHOLE_CLIENT=chat`, the host
with `--no-window`), in a scratch folder under the system's temporary one, gives the model small tasks
told plainly, and answers its questions by a fixed rule: writing in that folder is allowed for the
session; a command is allowed once, and only if it is `echo` with plain words, `ls` or `cat` of a path
inside the folder, or `node --version`; everything else is denied (a site, a read outside, any other
command); "allow everything" is never said.

```
bash rig.sh WHO 170 node chat/e2e.mjs --tasks TASKS [--scratch DIR] [--host-ctx N] --seconds 150 -- \
  $MFLASH engine/fixtures/qwen-warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0 --vision $MAIN/models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
```

Qwen3.8-Flash-Next, never waiting, the file's own weights, medium effort (thinking closed at 2,048
tokens), the engine of main f26dd42 with `chat/` as merged in 4c6a9d1; each run once, each one rig job
with a start of its own. No control was run.

| tasks | result | time: the start, each task, all | the engine's lines of record |
|---|---|---|---|
| read a file and answer; write a file with two calls | ok, ok | 28.8 s; 19.5 s, 13.6 s; 63.5 s | msg_1: 1,316 prompt tokens, 0 kept, run in 15.45 s = 85.2 tok/s; the four requests after it kept 1,395 of 1,420, 1,441 of 1,500, 1,686 of 1,723 and 1,823 of 1,859; written at 29.7 to 37.0 tok/s |
| edit that file; a command the rule allows; one it refuses (the same folder) | ok, ok, ok | 25.1 s; 27.0 s, 3.5 s, 3.6 s; 60.9 s | 1,322 prompt tokens first; seven requests; written at 30.0 to 43.0 tok/s |
| two files read with the host planning for 4,096 tokens, then a question about the first | ok, ok, ok | 27.0 s; 29.3 s, 31.9 s, 4.5 s; 94.2 s | below |
| a picture: a PNG of one green, 96 by 96 | ok | 24.8 s; 25.6 s; 52.0 s | "pictures new to the server: 1; the vision part read in 2.65 s, they were encoded in 0.14 s"; "pictures in the prompt: 1, 9 of its 1512 tokens" |

What the model did: read `note.txt` and answered "The colour of the day is **teal**."; wrote `steps.md`
with a create and an append; read the file before its one Edit; ran `node --version` when the rule
allowed it ("v26.13.1"); was refused `whoami` and said so ("The command wasn't allowed, so I don't have
the username."); found the picture with Glob, read it, and answered "Green".

- **Calls by tool:** Read 5, Write 2, Edit 1, Bash 2 (one refused by the rule), Glob 1: 11 calls, none
  failed by its own fault. The write tool's two refusals of the real sessions above (no mode for a file
  that exists; the path under another name) did not occur: the tool's path is `file_path`, as the model
  writes it, and both modes were named.
- **The system text and the tools** are about 1,300 tokens: a first prompt of 1,316 to 1,322 with a
  first message of about 20. Claude Code's first prompt under `--bare` with Bash, Edit and Read was 1,287 to
  1,365 tokens, and 1,538 with the three tools of `code-mcp.json` beside them (above); with
  `--tools Read` and those three it was 1,051 and 1,094 in runs of the same day through `code.sh`. They are the same bytes in every request: each request after the first kept all but its
  new messages.
- **A compaction, with the host planning for 4,096 tokens** (the server's own context was 32,768). No
  reply is ever given the summary's room, so the summary cannot be cut off for lack of it (a real
  session's first try at a summary was: S7, above). At 3,523 tokens held the host asked for a summary
  of the part before the last call: a request of 2,600 prompt tokens, of which the server kept 2,344 and
  ran 256 (the request for the summary itself); 358 tokens written in 9.36 s = 38.3 tok/s, without
  thinking; 13.2 s. The shortened conversation was 2,698 tokens, 1,024 kept and 1,674 run in 12.83 s =
  130.5 tok/s: 12.8 s until the next reply began. 26 s in all, in one try. Asked afterwards for the
  first file's fact "without reading any file again", the model had it.
  **Not measured at a real context.** By these rates a compaction at 32,768 writes a summary of at most
  4,096 tokens (108 s) and reads again at most about 9,500 (the system text and tools, the summary, the
  kept turns of at most 4,096: 73 s).
- **gpt-oss-20b** (`... -- $M20 engine/fixtures/gpt-oss-20b-warm-wiki.bin --ram-gb 1`, a context of
  16,384, pictures not seen): read the file and answered; ran the allowed command; 15.7 s with a start
  of 11.0 s; a first prompt of 806 tokens run at 555 tok/s; written at 124 to 144 tok/s.

Without a model, `node chat/host.mjs test` checks the host against a scripted engine (the tools, what
is asked and what is never done, the server's refusals of other sites' pages, the compaction's
arithmetic), and `node chat/test-page.mjs` drives the real page in Edge without a window.

Not tested: a session of a real job's length; a compaction at a real context; a reply cut by its limit
inside a Write (the tool declares `cut_by_limit`; only `code-tools.mjs`'s self-check covers it); a PDF
(read as pictures through poppler: by hand, without the model); WebSearch and WebFetch with the model
(the rule denies sites, and they would make outside requests); effort low and high; the lighter
weights; a reply stopped half-way on the real server. Every task here was small and told plainly: the
runs show that the parts work together, not how the model fares on a real job in this window.

### A real job in the chat window, and what its context was made of (2026-11-27)

One real session of the chat window on Qwen3.8-Flash-Next, started from the launch window on main
a2438ca: `qwen-lean`, high effort (thinking closed at 4,096 tokens), a context of 131,072; 3,513
experts in VRAM at the load, of a budget of 15.31 GB. One message of 51 words asked for a program in
one file. The model worked on it in a single turn of 87 requests, for 57 minutes, and was not done
when the context was nearly full: at 122,133 tokens held (93%) the host asked for its summary, and
the session was closed while that request was being read. The file stood at 56,048 characters. No
control was run.

From the server's log (counts and seconds, never what was said):

```
python lab/session_log.py SESSION.log --shed
87 requests; the first prompt 1396 tokens, the context after the last 122133
written 103368 in 3002 s = 34.4 tok/s: thinking 36994, answers 144, calls 66230; read 18765 in 341 s
of the context at the end: the first prompt 1396 (1.1%), thinking 36994 (30.3%), answers 144 (0.1%), calls 66230 (54.2%), results 17369 (14.2%)
the most likely token was the one written: thinking 80.8%, calls 96.8%
by the context held:
       0 to  30000: 39.0 tok/s over 9 replies of 300 tokens or more; picks from VRAM 66.8%, RAM 33.1%, the SSD 0.15%; stood in for 4.3%
   30000 to  60000: 37.2 tok/s over 14 replies of 300 tokens or more; picks from VRAM 64.5%, RAM 35.3%, the SSD 0.16%; stood in for 4.6%
   60000 to  90000: 32.7 tok/s over 17 replies of 300 tokens or more; picks from VRAM 58.6%, RAM 41.1%, the SSD 0.24%; stood in for 6.2%
   90000 to 122133: 32.0 tok/s over 12 replies of 300 tokens or more; picks from VRAM 58.3%, RAM 41.5%, the SSD 0.22%; stood in for 6.3%
```

The host's own line: "turn: 88 requests, 103455 tokens written, calls: Bash 36 (5 failed), Write 25 (3
failed), Edit 16 (6 failed), Read 10; 0 asked, 0 denied, 0 compactions, 122797 tokens held, 3416.7 s"
(its 88th request is the summary's).

**Nothing the client sends is the weight.** The system text, the eight tools and the message are
1,396 tokens, 1.1% of what was held at the end. The rest is what the model wrote (84.6%) and what its
calls gave back (14.2%). Every request made one call; by the call's kind (the names are in the
conversation the host keeps, which is not in the repository):

| | requests | tokens of the calls | tokens of their results | of the context at the end |
|---|---|---|---|---|
| thinking, of all requests | 87 | 36,994 | | 30.3% |
| Write, the file that was asked for | 11 | 34,965 | 491 | 29.0% |
| Write, other files: checks (6 calls), and scripts that patch the first (8) | 14 | 20,794 | 758 | 17.6% |
| Bash | 36 | 3,312 | 10,057 | 10.9% |
| Edit | 16 | 6,583 | 730 | 6.0% |
| Read | 10 | 576 | 5,333 | 4.8% |

- **A clean pass is about a quarter of it.** The file as it stood is about 22,000 tokens (its text
  came at 2.55 characters a token), the first request's plan was 4,099 tokens of thinking, and a few
  looks and checks come to some thousands: about 30,000. The session held four times that.
- **The file's text was written 1.6 times**: 89,261 characters in 11 calls for 56,048. One call of
  14,938 characters (5,199 tokens) was refused for its path, in which one folder's name was
  mistyped, and its text was lost; four later parts (18,638 characters) were cut off again by a
  command of the model's and written anew. In 15 of the 87 requests the model's thinking says that what it had just written
  holds slips (counted by a list of words; the text stays out of the repository).
- **Three of the four refusals "old_string is not in the file" were the Edit tool's fault.** Each of
  the three quotes stands word for word in a part of the file the model had written through Write just
  before. A command of the model's had rewritten the file's start in Python's text mode, which on
  Windows ends lines with `\r\n`; the parts appended after it ended with `\n`; and Edit, finding
  `\r\n` somewhere in the file, turned every line end of a quote into `\r\n`. So no quote of more
  than one line could be found in the appended parts, while one-line quotes went through (one did,
  between two that failed). The fourth refusal was the model's: its quote differed from its own text
  by two spaces. After the third, the model made no change through Edit again: it wrote scripts that
  patch the file (the 8 calls above), and three runs of those stopped because they did not find
  their text either.
- **Replacing a file of its own took four calls.** The model called Edit with an empty
  old_string twice (1,189 and 1,167 tokens of new text; refused), then Write with mode "create"
  (refused: the file exists; the tool keeps the text and asks for a call with mode "replace" and no
  content), then wrote the same 3,368 characters to a file of another name. The same refusal came once
  more, for a file of 7,735 characters, and again the model wrote to another name: the kept text
  was asked for in 0 of 2 cases.
- **The last 41 requests, checks and patches, added 46,164 tokens** (12,177 of thinking, 25,357 of
  calls); the first five, the plan and the file's first parts, 24,975; the 41 between, the rest of
  the file with its repairs, 50,994.
- **Thinking was 36% of what was written** (51% in S8, above), and three thoughts reached the cap of
  4,096. In the calls the written token was the model's most likely one at 96.8% of positions, in
  thinking at 80.8% (temperature 1, top-p 0.95, top-k 20, the model file's own).
- **Writing slows as the context fills**: 39.0 tok/s under 30,000 tokens held, 32.0 above 90,000,
  while the picks served from VRAM fall from 66.8% to 58.3% (the experts that leave for the context's
  keys and values) and the picks stood in for rise from 4.3% to 6.3%. S8 shows the same: 40.2 to 30.6
  tok/s, 4.3% to 7.0%.
- **The summary was asked for and not seen.** Its request was a prompt of 115,332 tokens that
  differs from the context at token 115,229; the server kept 112,379 and had read 2,048 of the 2,953
  others in 16.6 s (123 tok/s) when the session was closed.

**What the same requests would have held, had stale parts left the history** (arithmetic on the
log's numbers, not a run; the script's first lines say what a step keeps). Shed at 48,000 tokens held
with the last four steps left whole, this session peaks at 48,887 tokens instead of 122,133, in three
sheds that read 26,823 tokens again (224 s), and takes 2,924 s where it took 2,943 by the same
arithmetic: what is read again is paid for by writing at a shorter context.

| shed at (tokens held) | steps left whole | held at the end | peak | sheds | read again | writing | both |
|---|---|---|---|---|---|---|---|
| never | | 122,133 | 122,133 | 0 | 0 | 2,943 s | 2,943 s |
| 32,000 | 2 | 30,288 | 37,726 | 5 | 38,333 = 319 s | 2,672 s | 2,992 s |
| 48,000 | 2 | 22,957 | 48,175 | 3 | 23,881 = 199 s | 2,698 s | 2,897 s |
| 48,000 | 4 | 23,591 | 48,887 | 3 | 26,823 = 224 s | 2,700 s | 2,924 s |
| 48,000 | 8 | 44,654 | 49,895 | 3 | 51,067 = 426 s | 2,713 s | 3,138 s |
| 64,000 | 4 | 30,064 | 64,314 | 2 | 25,463 = 212 s | 2,747 s | 2,960 s |

S8's log by the same arithmetic: a peak of 48,730 instead of 128,034, 2,759 s instead of 2,554 with
four steps left whole, 2,589 s with two (its calls' results are 31% of its context, and a step left
whole is read again at every shed). The arithmetic assumes the model takes the same steps; with its
older file text and thoughts gone it may read files more often, or fare better for a shorter
context. Not built, not run when this was written; built the same day (below, "Stale parts of a
history leave the prompt"), where the same arithmetic is done again by the server's own rules.

**Changed for it** (`chat/host.mjs`, `node chat/host.mjs test`): Edit finds the old text whichever
way each of its lines ends in the file, and the new text ends its lines as the text it replaces did.
Where the old text is not found, the refusal names the lines that hold it with other spacing, or the
line where its first lines stand and how the file goes on after them, so that the next call needs no
Read between.

**Not known.** Whether the model writes cleaner text, or quotes its own more exactly, when it is
computed exactly: this session and S8 both ran with the lighter weights and never waiting, and the
measure of how far those are from exact (`docs/modes.md`) is 250 tokens at a short context, not a
session's 60,000 to 120,000. Whether a lower temperature, a system text that asks for less to be
built, or the shed above would have ended the job inside the context. One session; the counts by
kind are of this job and no other.

### A file of the model's own is written anew, four sentences for the model, and git stays out of Keyhole's repository (2026-11-27)

**Why.** Three things from the real job above. Replacing a file of its own failed twice: the write
tool refused a "create" over a file that exists, kept the text and named the call to answer with,
and both times the model wrote the text under another name instead. After Edit had failed it, the
model changed its file through scripts that patch it (8 calls, three of which did not find their
text either). And a working folder that lies inside Keyhole's own folder has no repository of its
own, so a `git` command there acts on Keyhole's.

**1. The write tool** (`code-tools.mjs`, `write`: Claude Code's `mcp__files__write` and the chat
window's Write are the same function). What the sections above record of a write over a file that
exists:

| the call | seen | what the tool did then | now |
|---|---|---|---|
| a next part that names no mode | 8 (S5 1, S7 6, the `parts` words 1) | refused, then confirmed; since "A long file in one call" it goes to the end of the file the last call wrote | the same |
| a "create" that holds the whole file again | 3 (`noreplace` 1, the real job 2) | refused, the text kept; in the real job the kept text was asked for in 0 of 2 | written anew at once, if a write of this session made the file |
| a "replace" that holds the whole file again | 7 of the 7 whose content was read | done at once: as long as what it replaces | the same |
| a next part sent as "create" or as "replace" | 0 | a "create" refused; a "replace" under half of the file asked about | below |

So a wrong mode on a next part was, in every case recorded, no mode at all, and a named "create"
over a file that exists was in every case the whole file. The rule built on that:

- **A file from before** (not made by a write of this session): as it was. A "create" never
  overwrites it, a replace that would drop more than half of it is asked about, and a refused call's
  text is kept for the call that confirms it.
- **A file that a write of this session made, or wrote whole, is the model's own**: "create" writes
  it anew, as "replace" does, and the result says so. It is asked about only where the content looks
  like a next part: under half as long as the file and beginning otherwise than the file does. The
  refusal then names the replace as the call to answer with, and the append as the other.
- **No mode**: the next part of the file the last call wrote, as before. For another file of the
  model's own it is the file again only if it starts as the file does; otherwise it is asked about
  as before, since it may be a next part.
- **Edit with an empty old_string** now names the call: `old_string is empty: to write FILE anew,
  call Write with its whole text and mode "replace" (mode "append" adds to its end)`.

`node code-tools.mjs test` and `node chat/host.mjs test`: ok, with each line of the rule (a file
from before refused and confirmed; an own file written anew by "create", by "replace", and by no
mode with the file's own start; a short text with another start asked about once and then written by
either answer; a file from before that was only appended to is still from before).

Where the rule is weaker than the one before: a next part sent with a named "create", at least half
as long as the file and beginning otherwise, now replaces the file where it was refused. No record
holds such a call. In the chat window "Undo" brings the file back; through Claude Code's tool
nothing does. "This session" is the process that runs the tool: the chat window's host from its
start to its end, across its conversations, and Claude Code's MCP server. A file the model made
through a command, or in an earlier start, is a file from before. Whether the real job's two
rewrites were at least half as long as what they replaced is not in the record: one that is not,
and begins otherwise, is still asked about once.

**2. The system text of the chat window** (`chat/host.mjs`, `instructions`): four sentences more,
the same bytes in every request from the first.

- "Do what was asked, fully, in the simplest form that works, and add nothing that was not asked for."
- "Before you change a file, Read the part that will change, and quote old_string from what Read shows."
- "Create and change files with Write and Edit, never through a shell command or a script that
  patches them (heredoc, echo, sed, a Python script)": the words from "or a script" on are new.
- "Older steps of this conversation may be shown to you shortened: take a file's text from the file,
  not from what you wrote earlier."

| | the system text, with a folder's path of 34 characters | the first prompt: the system text, the 8 tools, one first message |
|---|---|---|
| before | 789 characters | 1,323 tokens |
| after | 1,159 characters | 1,417 tokens: 85 more for the system text, 9 for the words on Write's mode |

Counted by the engine (`POST /v1/messages/count_tokens` to `engine serve $MFLASH
engine/fixtures/qwen-warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0`, one rig job; the first
message is 27 tokens as a prompt by itself). Not measured: whether the sentences change what the
model does. No job of any length was run with them.

**3. git's ceiling** (`chat/host.mjs`, `ceiling`, for the chat window's commands; `code.sh` for
Claude Code). Where the working folder lies inside Keyhole's own folder and is not that folder,
`GIT_CEILING_DIRECTORIES` is set to Keyhole's folder, written `C:/...`. git then does not look above
the working folder into Keyhole's, and finds a repository only if the folder has one of its own.
Git for Windows 2.52 took every spelling tried (`C:\...`, `C:/...`, `/c/...`, a trailing slash, a
lower-case drive letter, a path with a space, two paths joined by `;`).

`node chat/host.mjs test` makes a scratch repository with a plain folder and a repository inside it
and runs `git rev-parse --show-toplevel` through the host's Bash tool:

| the working folder | no ceiling | with the ceiling |
|---|---|---|
| a plain folder inside the repository, and one inside that | the repository above | "fatal: not a git repository" |
| the repository's own folder | itself | itself |
| a folder inside it with a `.git` of its own | itself | itself |

`code.sh`'s own lines, cut out of the file and run for the same folders of a scratch repository, by
hand: the same, with no ceiling set for the repository's own folder or for a folder beside it, and
the ceiling set for a folder named in another case (`KEY HOLE/WORK` for `Key hole/work`).

**End to end** (one rig job, the command of "The chat window on the engine" with
`--tasks make,anew,read`; Qwen3.8-Flash-Next, never waiting, medium effort; run once): the model
wrote `clock.py` (Write, mode "create"), wrote it again from the start when asked (one Write, mode
"replace", no refusal, no second file), and answered from `note.txt`: ok, ok, ok in 60.6 s with a
start of 24.8 s. The first prompt was 1,433 tokens, run at 91.7 tok/s; each of the six requests
after it kept all but its new messages (1,527 of 1,562, up to 2,034 of 2,059). The model named
"replace" by itself, which went through before this change as well: the run shows that the tasks
pass with the new text and tool, not the new rule at work. No control was run.

Not tested: the rule on the model (a "create" over its own file was not provoked; the self-checks
call the tool as the model would); Claude Code started through `code.sh` in a folder inside
Keyhole's (the lines were run by themselves, and `code.sh` whole only with a folder outside, in the
run above); a command that names Keyhole's repository itself (`git -C`, `--git-dir`, `GIT_DIR`),
which no ceiling stops: the chat window shows every command and asks.

### The engine makes room by itself: what the chat window shows of it (2026-11-27)

**Why.** The real job above filled 122,133 tokens, and the arithmetic on its log says that with its
stale parts shed it would have peaked under 49,000. The shed is the engine's own (`engine serve
--shed`): the chat window turns nothing on for it and changes no message. Its part is to show what
the engine did, and to keep its own summary for when that was not enough.

**What the engine reports, and what the host does with it** (`chat/host.mjs`: `shed`, `fit`,
`stream`; `chat/web/app.js`).

- The engine says `keyhole_shed: {steps, from, to}` beside `input_tokens` in the answer to a count,
  when the request counted is one that will shed, and inside `usage` of that reply's `message_start`
  and `message_delta`: how many steps went into the short form, and the prompt's tokens without this
  shed and with it. The host reads the member in one function.
- The host counts before every request, and the count is the engine's, of the prompt after its
  shed. So what the page shows as held follows the shed prompt, and the host's own summary is asked
  for only where the shed left too little room for a reply.
- One note on the page, from the count that reports the shed until the reply's first block: "Making
  room. The engine put N older steps of this conversation into a short form (X tokens became Y) and
  is reading the rest again: … at the most. Then your task goes on by itself.", with the instrument
  saying "Making room". Afterwards it is one folded line: "The engine made room: X tokens became Y
  (S s to read again)". The seconds are the host's, from the count to the reply's first block.

Checked against the scripted engine, which sheds as described when told to (`chat/fake.mjs`: a
prompt of `mark` tokens or more, and a quarter of `mark` more than the last shed left, counts and
is served as a share of itself from then on). No model was loaded for this part.

| `node chat/host.mjs test`, the host planning for 4,096 tokens (a summary comes above 2,816 held) | result |
|---|---|
| ten turns, twenty requests, the scripted engine shedding at 2,400 to a half | one shed reported: 11 steps, 2,516 tokens became 1,258; one note, done, with its time |
| the conversation as sent at the end, counted whole | 3,522 tokens: past where a summary would have come |
| held by the host's count at the end | 2,274: the 3,522 less the shed's 1,258, and the reply's 10 |
| requests for a summary | 0 |
| each request against the one before it | the same messages and more: the host changed none |
| a second shed, the scripted reply 250 ms late | the note is live while the engine reads, and says 200 ms or more afterwards |
| a shed that leaves 97% (too little room) | the summary comes, as the last resort; no note is left live |

`node chat/test-page.mjs` (headless Edge): the note's words in both states, folded afterwards, the
instrument's "Making room" and then "Ready", and the note's text against its ground at 4.5:1.

**On the real engine**, the chat window through a shed, without its page (`chat/e2e.mjs`, the server
started by `code.sh` with a mark of 2,000 and two steps left whole; three tasks: a file read and a
fact of it given, the same for a second file, then the first file's fact asked for "without reading
any file again"). Qwen3.8-Flash-Next, never waiting, a context of 32,768; each run once, each one rig
job; no control was run.

```
KEYHOLE_SHED=2000 bash rig.sh WHO 170 node chat/e2e.mjs --tasks compact --seconds 150 -- \
  $MFLASH engine/fixtures/qwen-warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0
```

| the server's lines | sheds, as the host's notes say them | the host's line of the turn | the third task |
|---|---|---|---|
| the second wording | "the engine made room: 3531 -> 2802 tokens, 1 steps in a short form, 14.6 s until the reply began" | "0 compactions, 1 sheds"; 2,860 tokens held at the end | the model took its own answer back: it had read the file "truncated by the system", so its earlier answer "wasn't based on any text I actually saw" |
| the third wording, the one that stands | 2,564 tokens to 2,550, 1 step, 14.4 s (1,526 tokens read again); then 3,632 to 2,911, 2 steps, 11.4 s (1,424 read from token 1,487) | "0 compactions, 2 sheds" | answered with the fact, on its earlier answer, reading nothing |

- The host showed each shed as one note, started no summary, and counted what was held from the shed
  prompt: the page's side works on the real engine as on the scripted one.
- **The model can take a shortened step for text it never saw.** With the second wording it withdrew
  a right answer of its own. The lines now say that the tool returned the text in full, that the
  model read it then, and that what it said and did after it stands; with them it kept its answer.
  One run of each at temperature 1: the second wording's failure is a fact, the third's success is
  one sample.
- **A shed for 14 tokens.** The first shed of the second run put a step with nothing long in it into
  the short form: 14 tokens freed, 1,526 read again in 14.4 s. The server no longer takes a shed that
  frees less than an eighth of the mark (above).

Not tested: the page itself on the real engine (the run has no window); a shed that the engine
reports inside the request for a summary (the host makes no note of it: the summary's own note is
on the page then); how long a real shed reads again against the note's "at the most", which is the
whole shed prompt at 120 tokens a second.

With the server as it stands (no shed for little) the same run once more: one shed, 3,282 tokens to
2,981 in 4 steps (1,957 read again from token 1,024 in 15.1 s), where the step with nothing long in
it was no longer shed by itself; the third task answered with the fact, on the earlier answer. The
second task found its line with Grep and answered right, which the script's rule (a Read) counted
as a failure: the rule now takes a Grep too.

### The same job again after the changes, in two modes, and what the two pages do (2026-11-27)

Two more real sessions of the chat window, the same message of 51 words as in "A real job in the chat
window" above, each in an empty folder, on main 991e67f: the tools as mended, the system text's new
sentences, the server's shed set by the launch script (a mark of 49,152 at a context of 131,072), effort
medium (thinking closed at 2,048 tokens). One in `qwen-exact`, one in the default mode. One run each; no
control was run. From the servers' logs and the host's lines:

```
python lab/session_log.py SESSION.log --table
```

| | `qwen-lean`, before the changes (above) | `qwen-exact` | the default (`qwen`) |
|---|---|---|---|
| the job | not done when the context was full | done | done |
| requests, in one turn | 87 | 17 | 24 |
| the turn | 3,417 s | 884 s | 711 s |
| the context after the last request | 122,133 (93%) | 22,466 (17%) | 24,661 (19%) |
| written | 103,368 tokens at 34.4 tok/s | 18,322 at 22.7 | 21,341 at 33.5 |
| of it thinking | 36,994 (36%) | 3,951 (22%) | 5,144 (24%) |
| experts in VRAM at the load | 3,513 | 2,257 (the drafting head is in VRAM) | 3,258 |
| picks stood in for | 5.3% | none | 5.3% |
| calls, and those that failed | 87, 14 | 18 (Write 3, Edit 5, Bash 8, Read 2), 3 (Bash) | 23 (Write 2, Edit 14, Bash 6, Grep 1), 3 (Bash 2, Edit 1) |
| the file at the end | 56,048 characters, its text written 1.6 times | 23,425 characters | 23,667 characters |
| sheds | the server had none | 0: the prompt never reached the mark | 0 |

- **Both ended inside a fifth of the context, in 12 and 15 minutes**, where the session before the
  changes filled the context in 57 minutes and was not done. What changed between is the tools, the
  system text and, for one of the two, the mode; the three are not separated by these runs, and
  `qwen-lean` was not run again.
- The exact session wrote the whole file in its first call (9,479 tokens after 2,057 of thinking, 447 s)
  and changed it with five Edits; the default wrote a first part of 8,279 characters and added the
  rest through Edits, four of them of 1,600 to 3,400 tokens. One of the default's fourteen Edits was
  refused for text that was not in the file; no call was refused for a file of the model's own; no
  script that patches a file was written.
- **The shed is still without a real session**: neither prompt came near its mark.

**What the two pages do.** Each session's file opened in this PC's Edge without a window and with the
GPU's drawing off, its controls worked by a script, its canvas read pixel by pixel (`lab/pagecheck.mjs`,
`lab/pageprobe.mjs`: their first lines say what they do):

```
node lab/pagecheck.mjs OUT PAGE.html        # the console, the controls, frames a second, a picture
node lab/pageprobe.mjs OUT PAGE.html        # the events a drag delivers, and the canvas's lit pixels over time
```

| | the exact session's page | the default session's page |
|---|---|---|
| faults on the console, at the load and while every control was worked | 0 | 0 |
| controls worked without an exception | 10 sliders, 1 select, 2 check boxes, 4 buttons | 7 sliders, 3 selects, 2 check boxes, 4 buttons |
| frames a second | 61 | 61 |
| the select of views | 5 options, 5 different pictures | 4 options, 4 different pictures |
| a drag across the canvas (41 pointer moves delivered) | brightest pixel 105 of 765 while dragging, 8 half a second after | no pixel above the ground |
| the page's own button that adds dye: lit pixels 30 ms after, and 130 ms after | 59,489, then 0 | 5,886, then 0 |

- **Both pages look whole and neither does the job's core**: what is painted is gone within about six
  frames. By their code: the exact session's page moves what it paints by its speed times the time step
  times the grid's width, about a hundred cells a step, so it leaves the grid at once; the default
  session's page applies a tone curve to the stored values in every step, not to the picture, so they
  fall to nothing in a few steps. One wrong line of arithmetic in each.
- **Neither session saw its page, and both tried.** The exact session started this PC's browser
  without a window from a command to take a picture of the page, and the browser was refused the
  picture's file. The default session ran the page's script in Node against stand-ins it wrote for
  the page's elements, and the run stopped where a stand-in lacked a method. The tools have nothing
  to look at a page with, though the model sees pictures. The sessions ended "done" on a file whose
  script parses and whose controls answer.
- **Between the two modes this job shows no difference in what was made**, and the default made it in
  four fifths of the time. One job, one run each.

Not tested: the pages in a browser with a window and a person's hand (the script's drag is 40 moves a
second or slower, the GPU's drawing off); the same job in `qwen-lean` after the changes; any job that
reaches the shed's mark.

### A status line over the message box (2026-11-27)

**Why.** A turn of the chat window can run for many minutes (884 and 711 s in the two sessions
above), and the instrument in the top bar says what the engine does at this moment, not how far the
turn has come. A line directly over the message box now tells the turn: what it does, how long it
has run, what it has written, and that Esc stops it (`docs/chat.md`, "The window").

**What lives where.** The instrument keeps the engine's figures: its state, the speed as it writes,
the tiers, how full the context is. The line has the turn's: its time and its tokens, and once it
has ended, the speed over all its replies. Neither says what the other says:

| while | the status line | the instrument |
|---|---|---|
| a conversation has had no turn | nothing (its height is kept) | the engine's state |
| the model thinks | "Thinking with medium effort…", the turn's seconds, its tokens, "Esc stops" | Writing, tok/s |
| it writes a file | "Writing index.html…" | Writing |
| a question waits | "Asks to change files in this folder", "Asks to run a command", standing still | Waiting for your answer |
| a command runs | "Running a command…" | Working |
| the engine reads again after a shed | "Reading 1,526 tokens again…" | Making room |
| the engine reads a prompt of 1,000 tokens or more | "Reading 4,500 tokens…" | Reading |
| anything else | a word of the set below, changing with the work and every 6 s | Reading or Writing |
| the turn has ended | "Done in 39s, 612 tokens, 21.4 tok/s", "Stopped after 8s" | Ready, the last reply's speed |

The words of the set: Cooking, Simmering, Stirring, Steeping, Mulling, Sifting, Tinkering, Picking
experts, Cutting keys.

**Where its numbers come from.** None needed a change in the engine.

- The turn's start and its end: the host's clock.
- Its tokens: each finished reply's `output_tokens`, and for the reply being written the engine's
  log, which says `now msg_N: written W in S s` about once a second. The host finds that line by the
  id in the reply's `message_start`, which is the same `msg_N` (the server's count of requests
  served, `engine/src/server/messages.rs`); another request's line is not counted. A reply that is
  stopped has no usage and keeps the log's last count.
- The tokens being read: the log's `now msg_N: reading R of P prompt tokens` of the request in
  flight, until the reply's first block.
- The speed at the end: those tokens over the seconds from each reply's first block to its end, by
  the host's clock. The engine picks a reply's first token with the prompt's last step and starts its
  own clock of writing there, so that window is the engine's `written in S s` to within one token.
- The host's line of each turn in its log now says how long the replies were written: `N tokens
  written in S s`. Counts and seconds only, as before.

**Checks.** No model was loaded. `node chat/host.mjs test` (ok, 14 s): the turn's figures after a
turn, after a stop, and gone with a new conversation; with an engine log fed line by line, the
prompt's tokens while they are read (1,500), another request's line not counted, the reply's count
from the log (120), then its usage (300), and a stopped reply keeping the log's 42. `node
chat/test-page.mjs` (ok in two runs, 124 and 130 s, headless Edge): one turn through thinking, a file written, two
questions, a command, an answer and its end, then a shed's reading again, then a turn with motion
reduced and stopped. At each state the line's words and figures, its texts at 4.5:1 or more against
their ground in both looks (the amber that passes through the working word as well), and the message
box and the conversation above it where they were before the first turn, to the pixel. The turn's
tokens as the line showed them at seven points: 96, 210, 330, 370, 382, 482, 612. At 640 and 460
pixels wide the line keeps its height and its parts stay inside it; under 480 it leaves out "Esc
stops". With motion reduced the word has no animation and the same word stood for 6.5 s.

Below 444 pixels the page is wider than the window, by its top bar, with or without the line.

Not tested: the line on the real engine (the ids and the log's lines are taken from the server's
code and from the format of real logs, which the host already reads); a turn of more than an hour
(its time then reads `1h 02m`); a screen reader (the line is not announced: its seconds change
every second); Chrome.

### One job on every Qwen mode, in the app (2026-11-27)

Four real sessions in the Keyhole app on main 4de85c6, the same job in each (one HTML file of about 600
lines), a folder of its own, effort medium, a context of 131,072, commands not asked about. One run each;
no control was run. From the engine's log of each start and the app's lines:

```
python lab/session_log.py RUN.log --table
```

| | the default (`qwen`) | `qwen-lean` | `qwen-exact` | `qwen-q8` |
|---|---|---|---|---|
| the job | done | stopped after 13 minutes, not done | done | cut off in its third request |
| requests | 13 | 19 | 17 | 2 |
| the turn | 424 s | 798 s | 1,066 s | 335 s |
| written | 13,258 tokens at 35.4 tok/s | 23,855 at 36.6 | 21,282 at 22.5 | 2,427 at 8.2 |
| of it thinking | 1,796 | 6,545 | 6,251 | 2,057 in the first request |
| the context after the last request | 15,946 (12%) | 33,071 (25%) | 28,679 (22%) | 3,680 |
| experts in VRAM at the load | 3,271 | 3,575 | 2,324 (the drafting head is in VRAM) | 1,724 |
| picks stood in for | 4.5% | 4.5%, and 9.2% past 30,000 tokens held | none | none |
| calls, and those that failed | 15, 1 (an Edit) | 23, 3 (Bash) | 21, 1 (Bash) | 1 |
| replies with call markup in another shape | 0 | 1 (arguments that are no JSON object) | 0 | 0 |
| sheds | 0 | 0 | 0 | 0 |

- **How long a job takes followed the tokens written, not the speed of a token.** The default was done in
  7 minutes with 13,258 tokens; exact wrote 21,282 and took 18; `qwen-lean` wrote a token as fast as the
  default and had written 80% more than the default's whole job, with 3.6 times its thinking, when it was
  stopped unfinished.
- **No shed again**: the largest context held 33,071 tokens, under the mark of 49,152, so the shed is still
  without a real session.
- **The 8-bit session ended at a reset of the GPU's driver**, logged by Windows a moment after another
  program was opened beside the engine. The engine held 14.93 GB of a budget of 15.43: it leaves 0.5 GB of
  its budget free at the load and looks at the budget no more. What it must leave for another program was
  measured after (`results/placement.md`: about 1.07 GB can be taken beside an engine before its memory
  moves, and a browser's first seconds take 1.2). The session says nothing about the 8-bit file's worth.

Not examined: what the files written do, which is not this record's matter. Not tested: the same job a
second time in any mode; `qwen-lean` to the end of the job.

### Three more sessions in the app, and the first shed in one (2026-11-27)

Three real sessions in the Keyhole app on main c848073, effort medium, a context of 131,072, the engine
leaving 1.2 GB of the GPU's memory free (14.37 to 14.45 GB used of a budget of 15.57 to 15.66). One run each;
no control was run. From the engine's log of each start and the app's lines:

```
python lab/session_log.py RUN.log --table
```

| | `qwen-fixed8`, one job | the default (`qwen`), four short turns | `qwen-fixed8`, one long job |
|---|---|---|---|
| requests | 19 | 14 | 44 |
| the turns | one, 693 s | four, 386 s in all | one, 1,967 s |
| written | 17,591 tokens at 33.8 tok/s | 12,080 at 37.3 | 46,731 at 28.6 |
| of it thinking | 5,022 | 7,871 | 17,567, closed at the cap in 4 replies |
| read | 3,055 tokens in 61 s | 3,300 in 50 s | 23,466 in 288 s |
| the largest prompt | 20,199 | 9,386 | 51,295, shed to 14,984 |
| the context after the last request | 20,646 (16%) | 10,356 | 20,326 |
| experts in VRAM at the load | 3,079 | 3,141 | 3,050 |
| picks stood in for | 5.0% | 3.2% | 5.5%, and 8.1% past 30,000 tokens held |
| calls, and those that failed | 22, 4 (3 Bash, 1 Edit) | 13, 1 (a Write) | 43, 6 (4 Edit, 1 Bash, 1 Write) |
| replies with call markup in another shape | 0 | 0 | 0 |
| sheds | 0 | 0 | 1 |

- **The shed ran in a real session for the first time, and the session went on.** At the 39th request
  the prompt was 51,295 tokens, past the mark of 49,152 that the launcher sets at this context: 34 steps of
  the history left for their short form, the prompt was 14,984 tokens, and 13,585 of them were read again
  from token 1,399 in 124.3 s (109 tokens a second, 6.3% of the turn). Five more requests followed, with no
  call in another shape; they read 1,634, 1,111, 38, 700 and 38 tokens anew, where the requests before the
  shed read 20 to 145 with five exceptions (302 to 1,076).
- **Past 30,000 tokens held the long job wrote at 25.2 tok/s, 31.2 before** (14 and 17 replies of 300 tokens
  or more), with 51.8% of the picks from VRAM for 62.4%, as the context's keys and values take the experts'
  place there.
- **`qwen-fixed8` wrote its first job at 33.8 tok/s.** The default's job of the afternoon had 35.4 with
  192 more experts in VRAM (the engine then left 0.5 GB free, not 1.2): not a pair to compare, which
  `results/files.md` has.
- The first job's turn holds a wait for a person's answer to a question about a command (1 asked): the
  engine's own reading and writing are 582 s of its 693.

Not examined: what the files written do, which is not this record's matter; whether Windows logged a GPU
timeout that evening. Not tested: the same job a second time in either mode; a second shed in one session.

### The app's tools in a session that built a site (2026-12-14)

One turn in the app's chat built a site with Astro from one message: Qwen4-35B-A3B's UD-Q4_K_M with a LoRA adapter
merged (250 tensors, ranks 32 to 64), exact, a context of 262,144 tokens. Its line: 73 requests, 63,120 tokens written in 365.3 s, 107 calls, 580.7 s, 118,890 tokens held at its
end. What its calls did was counted from the conversation's file (`python -I lab/chatcalls.py --looks WORDS CHAT.json`,
WORDS the name of the browser for the command line that the task's message told the model to use; the script prints
counts only):

| Tool | Calls | Failed |
|---|---|---|
| Read | 32 | 1 |
| Bash | 25 | 4 |
| Write | 23 | 5 |
| Edit | 13 | 0 |
| WebFetch | 12 | 0 |
| Stop, Show | 1 each | 0 |

- **Looking at the page took 32 of the 73 replies.** The app had no tool that shows the model a page: the task's
  message named a browser for the command line on the PC, and the model drove it through Bash, then read each picture
  with Read. In 14 replies every call
  was such a command (in 12 of them one that takes a picture), with 34 s of `sleep` written into them; in 18 every call was a Read
  of a picture. The conversation held 31 pictures.
- **WebFetch gave 6,000 characters of a page, and the model went on without the rest.** 12 calls gave a page: 4 all of
  it, and 7 pages were cut at 6,000 characters, of 12,002, 12,300, 23,989, 25,335, 40,142, 66,006 and 99,443. One of
  them (12,300) was asked for once more. The engine read 1,069 tokens a second in that session (55,842 tokens in 52.2 s, its log's
  lines of record), and the size was set for 100. At that speed and context a call now gives four times as much: 24,000
  characters of a page, 1,600 lines of a file.
- **Write refused 5 calls for a confirmation, and 4 times the content came again.** Three were creates over the files
  the scaffold's command had made a moment before; two were the same replace of a scaffold's file by a shorter one,
  with a call for another file between them, after which the file was never written. The refusal's line "Do not send
  the content again, it is remembered" was followed in none of the creates.
- **The conversation's file was 22.6 MB**, 21.6 MB of it the 31 pictures, each held twice as base64: in the messages
  the engine is sent, and in the items the page shows. The file is written whole at every step of a turn.

What was changed for it, each with its check: the tool Look and what Show tells the model (`app/tools/look.mjs`,
`app/host/browser.mjs`; `node app/tests/look.mjs`); Read's and WebFetch's sizes by the context and the engine's reading
speed (`app/tools/sizes.mjs`; `node app/tests/host.mjs`); Write over the conversation's own files, and the same replace
taken a second time (`app/tools/files.mjs`; `node app/tests/claude-tools.mjs`, `host.mjs`); a conversation's pictures
as files beside it (`app/host/chats.mjs`). For the last, `node app/tests/host.mjs` writes a conversation of 31
pictures of 260 KB both ways: as one file 21.5 MB, written in 19 to 21 ms and read in 18 to 19 ms (the app's start
reads every conversation for its title); with its pictures beside it 13 KB, written in 0.8 ms (21 to 22 ms the first
time, with the pictures' files) and read in 0.4 to 0.5 ms, in two runs.

**Not checked:** another model or another task. The same task again with these changes, its message without the
browser's name, is the next section.

### The same task with those tools (2026-12-14, later)

The task of the section above again, in the app's chat with the tools it led to: the same message without the sentence
that named a browser for the command line, UD-Q4_K_M with no adapter, exact, a context of 262,144 tokens, nothing asked
first. One turn. Its line: 52 requests, 70,197 tokens written in 417.3 s, 85 calls, 569.8 s, 151,082 tokens held at
its end. Counted as above (`python -I lab/chatcalls.py --looks WORDS CHAT.json`), and the engine's reading and writing
summed from its log's line of each request:

| | The session above | This one |
|---|---|---|
| Requests | 73 | 52 |
| Calls | 107 | 85: Write 22, Edit 21, Look 18, Bash 15, WebFetch 7, Grep 1, Show 1 |
| Replies whose every call was a command of that browser, or a Read of its picture | 14 and 18 | 0 and 0 |
| `sleep` written into such commands | 34 s | none |
| Calls of Write refused for a confirmation | 5 of 23 | 0 of 22 |
| Pages WebFetch gave whole | 4 of 12 (7 cut at 6,000 characters) | 6 of 7 (one gave 27,000 of 40,142) |
| The conversation's file | 22.6 MB, 31 pictures in it | 1.2 MB, 39 pictures of 4.2 MB beside it |
| Read by the engine | 55,842 tokens in 52.2 s, 1,069 tok/s | 80,936 in 68.3 s, 1,184 tok/s |
| Written | 63,120 tokens in 365.3 s | 70,197 in 417.3 s |
| The turn | 580.7 s, 163 s of it outside the engine | 569.8 s, 84 s outside the engine |
| The prompt at its end | 118,890 tokens | 151,082 |

- **The model looked at its page with Look, unasked: 18 calls, 39 pictures.** 14 were of the page at its preview
  server (10 at the desktop's width, 3 at the phone's, 1 at the tablet's; 8 from an element by a selector, 1 to 4
  screens a call; one of the 14 is the failed call below) and 4 of picture files of the folder. No command of the turn
  ran a browser.
- **The time outside the engine halved**, 163 s to 84 s, in a turn that read 45% more tokens and wrote 11% more. The
  two sites are not the same site, the text is drawn (temperature 1) and the first session had an adapter merged, so
  the two lines compare what the calls did, not a speed.
- **The larger sizes are context.** Six of seven pages came whole and the seventh gave 27,000 characters, where a page
  gave 6,000 before; with those and 39 pictures the prompt ended 32,000 tokens longer.
- **Two calls failed, and each cost the model something; both are changed.** A Look in the same reply as the
  background command that started the preview server was told "nothing answers at localhost:4321", and the next
  reply was a wait and a second look: Look now waits for the port, 10 s at the most, where a background job of the
  conversation started in the last 30 s. The turn's last call was Show with `index.html`, which was in `dist/`: "no
  such file", and the model ended without showing its page: Show and Look now say where the folder has a file of that
  name (`node app/tests/look.mjs` has both cases).
- No command ended a program by its name: the model started its server with the tool's `background` and left it.

**Not checked:** another model, another task, a second run of this one; the two changes above in a session.

### What follows

1. **A longer context** (built the same day for gpt-oss-120b: 16,384 tokens,
   `results/archive/engine.md` section 15), and it has a floor that depends on how Claude Code is run: told the
   window it holds back 33,000 tokens of it (above); not told, and with the server leaving room
   for a reply, it uses all but `max_tokens` of it, so 16,384 is a working window.
   Every position costs 147 KB of VRAM as the engine stands.
2. An interactive session, which a script cannot run.
3. The model since 2026-11-25, Qwen3.8-Flash-Next: what is
   found here about Claude Code holds for any model behind the server.

## Qwen3.8-Flash-Next: numbers

### Images: researched; the encoder is in the engine, not yet joined

`docs/qwen4-vision.md` says how a picture becomes rows the text model reads, and
`lab/qwen4_vision.py` is the lab's reference of it. Against llama.cpp b12675, in rig jobs
(outputs in `C/qwen-vision/`):

```
PY=$PYCPU bash lab/qwen4-vision-check.sh C/qwen-vision
```

| The big model, our image rows against llama.cpp's own run | |
|---|---|
| a picture of a sentence (64 of the prompt's 93 tokens) | llama.cpp's most likely token at 14 of 14 steps, KL mean 1.3e-3; its CPU run against its Vulkan run: 14 of 14, KL mean 3.0e-2 |
| a picture of three shapes | 19 of 20; the one flip is a near tie on both sides |
| image rows themselves, five pictures | 1.2e-2 to 5.7e-2 off llama.cpp's, as far as its CPU and Vulkan runs are from each other; a deliberate bug lands 15 to 100 times farther |

The two comparisons of tokens, repeated (`lab/qwen4_vision.py probs`: 14 of 14
with KL mean 1.34e-3, and 19 of 20) and checked that the change this made to
`lab/qwen4.py` (three rotary positions a token) leaves text as it was: layers 3, 4 and 47
of the stored prose pass and layers 3 and 7 of the pass with the indexer on come out the
same to the bit.

- A 1920 x 1080 screenshot is 2,040 tokens of context. llama.cpp's encoder takes 1.03 s
  for it on the GPU; reading 2,040 prompt tokens is what costs: 136 s at the engine's 15
  tok/s of today. One screenshot and a question already pass the 2,050 positions where
  the indexer begins.
- The encoder's file is 617 MB: the room of 223 experts if it stayed in VRAM, or 32 ms a
  picture if it is sent block by block when needed.
- The model's own processor allows 16,384 tokens a picture (a 12 MP photo: 11,844);
  llama.cpp caps at 4,096. The server will need a cap.
- Not checked: video, several pictures in a prompt, a picture in a tool result, JPEG,
  image prompts past 2,050 positions.

**The encoder in the engine** (`engine/src/qwen4_vision.rs`; the
repeats, one rig job): a picture file to the text model's rows on the
GPU, not yet joined to the text model.

```
$E vision MMPROJ C/qwen-vision/images/ocr.png OUT.bin --against C/qwen-vision/embd/ocr-ours.npy C/qwen-vision/embd/ocr-llama-gpu.npy
$E vision MMPROJ C/qwen-vision/images/screen.png OUT.bin --runs 3 --against C/qwen-vision/embd/screen-ours.npy
```

| picture (tokens) | the engine's rows against the lab's | against llama.cpp's | GPU time | VRAM at its peak |
|---|---|---|---|---|
| a sentence (64) | 7.8e-6, worst token's cosine 1.000000 | 1.5e-2 | 0.09 s | 177 MB |
| a page (240) | 1.1e-5 | 4.4e-2 | 0.18 s | 244 MB |
| a 1920 x 1080 screenshot (2,040) | 2.8e-5 | | 2.24 s (llama.cpp: 1.03 s) | 687 MB |

Two f32 implementations of the encoder agree to 1e-5, where llama.cpp's two backends are
1e-2 to 6e-2 apart; the lab's rows with a deliberate bug are 0.98 away by the same
measure. The picture is decoded by Windows' own decoder (PNG and JPEG checked; a picture
of more than 100 megapixels is refused). Left: the attention of the encoder is one query a
thread (half of the screenshot's time), and the join: image rows in place of token
embeddings, three rotary positions a token, the model's GPU device shared.

## Qwen3.8-Flash-Next from its 8-bit file

### The chat window on it

`chat/e2e.mjs` with the server's flags that `qwen-q8` gives (`code.sh`'s chat branch, effort
medium, the server's own sampling), its tasks in three rig jobs in one scratch folder:

```
node chat/e2e.mjs --tasks write --scratch DIR --seconds 155 -- $MQ8 $WARMQ --ctx 32768 --ram-gb 24 --vision $MAIN/models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
(then --tasks edit,read, and --tasks read, with the same --scratch DIR)
```

| task | result | its requests |
|---|---|---|
| write: a file in two calls of the Write tool | ok in 82.1 s | 3: the first prompt of 1,519 tokens read in 33.3 s (45.6 tok/s), then 37 and 36 new tokens in 2.8 s each; 155, 104 and 75 tokens written at 7.5, 7.7 and 8.6 tok/s |
| edit: the heading changed with the Edit tool | ok in 120.2 s | 5 (it also asked to run a shell command, which the test's rule denied, and went on without it); written at 6.5 to 8.4 tok/s |
| read: a word from a file | ran out of the job's time after the edit; alone, ok in 45.9 s | 2: 1,487 tokens read in 30.6 s, then 25 in 1.9 s; written at 8.0 and 8.9 tok/s |

Each job's load: 19.1 to 19.7 s, 1,759 to 1,761 experts in VRAM, room for 4,584 in RAM (locked);
the window was ready after 21.7 to 22.5 s.

### Starting it

The launchers' word `qwen-q8` (`chat.sh`): the 8-bit file, exact (no `--no-wait`), without the
head, 24 GB of RAM, a context of 32,768 unless `KEYHOLE_CTX` says more, and the vision file when
served. `bash chat.sh models` lists it, so the launch window and the Keyhole app offer it, marked
experimental; without the 8-bit file it stops at once with `qwen-q8 needs the model's 8-bit file,
both parts, in models/Qwen3.8-Flash-Next-GGUF (docs/setup.md)`.

```
KEYHOLE_CLIENT=chat bash code.sh qwen-q8      # the chat window on it (what the launch window starts for Chat)
bash code.sh qwen-q8                          # Claude Code on it
bash chat.sh qwen-q8                          # a chat in the terminal
KEYHOLE_DRY=1 KEYHOLE_COMMAND=code.sh bash chat.sh qwen-q8    # what it runs, without running it:
#   ... code.sh models/Qwen3.8-Flash-Next-GGUF/Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf WARM --ctx 32768 --ram-gb 24 --vision models/Qwen3.8-Flash-Next-GGUF/mmproj-Qwen3.8-Flash-Next-Q8_0.gguf
```

`code.sh` gives it what it gives every file of this model (effort medium, the shed of a long
history), by the file's name.

## Lean skills and file tools

### Adopted

| | before | after |
|---|---|---|
| skill discovery, warm, per message | 11.0 ms, +22.7 MB heap | 1.07 ms, +12.2 MB heap (10x faster) |
| skill discovery, first call | 16.5 ms | 10.0 ms |
| Edit of a unique line, 2000-line file | 2.2 ms | 21.9 ms (temp file + fsync + rename) |

* `skills.mjs` `head`: a SKILL.md is re-read only where its size, mtime or inode changed (a `stat` per skill); 256 entries,
  least recently used out. mcpfs's 30-second lifetime is not taken: it would show an edited skill late.
* `files.mjs` `atomic`: Edit and Write's "replace" write a temp file beside the target and rename it over, keeping
  permissions, so a crash or a reader never sees half a file. The 20 ms is the fsync, small against a reply at 30 tokens a second.
