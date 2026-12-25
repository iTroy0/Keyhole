# Serving coding programs

The server, and what Claude Code, VS Code and others need of it. How to set each up: [docs/other-tools.md](../docs/other-tools.md).

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/clients-history.md).

- `engine serve` answers Anthropic's `/v1/messages` and OpenAI's chat completions, one request at a time ([both](archive/clients-history.md#claude-code-on-the-engine)).
- It listens on this PC alone unless other devices are let in with a key; a request with an `Origin` or a foreign `Host` gets 403 ([who may ask](#a-web-page-cannot-reach-the-server-2026-11-27), [its bounds](#requests-the-server-should-not-hold-whole-calls-and-pictures-sent-back-oddly-and-a-reply-that-fails-2026-12-18)).
- A request too long for the context is refused in the words that make Claude Code compact ([the words](#how-small-a-window-claude-code-can-live-in)).
- A call the reply's limit would cut, or one that drifts from the template's form, still reaches the client as a whole call ([cut](#a-long-file-in-one-call-cut-by-the-limit-or-sent-without-its-mode-2026-11-26), [drifted](#calls-the-model-writes-in-other-shapes-2026-11-27)).
- A client that goes ends the prompt's read, and the context keeps what was read ([gone](#a-client-that-goes-ends-the-prompts-read-2026-12-08)).
- Outside the model a served request costs the server 2 to 3 ms ([its share](reading.md#what-a-served-request-costs-outside-its-read-and-its-reply-2026-12-10)).
- Rendering a history's old steps short (`--shed`) is off in the app and the launchers unless set ([the shed](#stale-parts-of-a-history-leave-the-prompt-engine-serve---shed-2026-11-27)).

## What a coding client asks of the engine

### What the wire looks like

- `POST /v1/messages?beta=true`, `stream: true`, `max_tokens: 32000`, model as given by
  `--model`. `system` is a list of text blocks, `messages[].content` a list of blocks,
  tools carry `name`, `description`, `input_schema`.
- Fields a local model has no use for: `thinking` (`adaptive`, display `omitted`),
  `context_management`, `metadata`, and `cache_control` on blocks. `output_config.effort`
  was `xhigh`: the one field worth mapping, onto the model's reasoning effort.
- **Claude Code accepts our replies.** Given the six stream events of `lab/client.py`
  (message_start, content_block_start, content_block_delta, content_block_stop,
  message_delta, message_stop) it printed the text; given a `tool_use` block with its
  arguments in one `input_json_delta`, it ran its Read tool on the file named and sent the
  conversation back with the call and a `tool_result` block (`tool_use_id`, `content` a
  string). So the shapes to build are known and tested against the real client.
- A model name it does not know makes it assume a context of a million tokens. It has to
  be told the engine's real window, or it will not shorten a conversation in time.

### How small a window Claude Code can live in

Measured the next day with the recorder and no model (`lab/window.py`, which starts the
recorder and Claude Code 2.1.332 together). Claude Code was started as `code.sh` starts it
(`--bare --model keyhole -p ... --no-session-persistence --tools "Read"`, in a directory that
holds only the test files) and answered with one Read of the next of 200 files per reply,
about 800 tokens each, up to the end of the row. A run counts as **going on indefinitely**
when Claude Code compacted by itself several times, carried on after each, and ended by
printing "ok" after file 200 (`claude ended with 0`). Tokens are the model's tokenizer on
the text of system, tools and messages, plus 5 per message for the chat template (an
estimate: the engine's own count differs by a few percent; `w-r-16384-pm15` is the same run
with 15 per message and the same result). A request holds 429 tokens before the
conversation starts here (system 108, the Read tool 321).

```
python lab/window.py files WORK 200 600           # f001.txt ... f200.txt and WORK/summary.md; WORK2: 60 2400
python lab/window.py NAME --dir WORK --summary WORK/summary.md --window W --per-message 5 --seconds 150 \
    [--output-room] --env CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 --env KEY=VALUE ...
```

Every run is a folder `C/client/NAME` (recorder log, Claude Code's own debug log, every
request); the tables name them. Superseded, ignore: `win-a-32768` and `win-b-32768` (empty:
the recorder failed), `win-c-32768` and `win-d-65536` (the recorder gave every reply the same
message and tool-call ids, so Claude Code merged the replies; fixed in `lab/client.py`).

#### What the 20,000 to 23,000 is

Constants of 2.1.332 (read in the binary; the debug log line `autocompact: tokens=... level=...
effectiveWindow=N` shows the first):

- **effective window = window - min(max_tokens, 20,000)**: the room kept for the summary's
  reply. `effectiveWindow=45536` at 65,536 with the default `max_tokens` 32000; 61440 with
  `CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` (`w-p-65536-o4096`); 22528 with 2048 (`w-p-24576-o2048`).
- **compaction at effective - 13,000** (a fixed margin). At 32,768 and the default that is
  -232: Claude Code logs "fixed prefix ~0 > threshold -232 - compaction cannot help", compacts
  at once, again and again, and ends with "Autocompact is thrashing" (`w-p-32768-default`; at
  24,576 the same, `w-p-24576-default`).
- **refuses to send at effective - 3,000** ("Prompt is too long", nothing goes out). That, and
  the 20,000, are the 20,000 to 23,000 found before.
- So with its defaults Claude Code holds back **33,000 tokens** before it compacts. 49,152
  compacts at 15,200 to 15,700 tokens (`w-p-49152-default`), 65,536 at 31,500 to 32,100
  (`w-p-65536-default`).

#### What shrinks it, and what does not

| Setting | What the recordings show |
|---|---|
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS=M` | **Shrinks the 20,000 to M**, and is the `max_tokens` Claude Code sends, on the summary request too. Tried 256, 1024, 2048, 4096; none is refused or raised (`w-p-24576-o256`). |
| the 13,000 | **No setting.** |
| `CLAUDE_CODE_AUTO_COMPACT_WINDOW=100000`, `--autocompact 100000`, `--settings '{"autoCompactWindow":100000}'` | None: values under 100,000 are raised to it, and it is capped at the window told (`effectiveWindow=61440` unchanged in `w-p-65536-o4096-acw100k`, `-flag`, `-setting`). |
| `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | Only compacts earlier: 100 changes nothing (`-pct100`), 50 compacts at 30,000 instead of 48,000 (`-pct50`). |
| `CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1` | Without it the same session ran the same (`w-o-16384-m4096-noenforce`); it only keeps a warning off the screen. |

**Not telling Claude Code the window removes all 33,000.** Without `CLAUDE_CODE_MAX_CONTEXT_TOKENS`
it assumes 1,000,000 tokens and never compacts by itself; when the server refuses a request
with "prompt is too long: N tokens > M maximum" it compacts then, and it sizes the summary
request to fit under M (it drops the newest rounds from what is summarised and keeps them
word for word after the summary). The refused request cost the server nothing but counting
it. Told the window, it compacts early by the table above; not told, at the last moment.

#### The table

"Compacts at" is the size of the last request before the summary request, in tokens; the
conversation is that less 429. `max_tokens` is 4096 (`CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096`) in
the last two columns.
Each cell is the range over every compaction of the run (2 to 28 of them; 200 files read, except
`w-p-49152-default` and `-65536-default`, stopped at 90 s after 192 and 187).

| Window | As `code.sh` was, told the window, `max_tokens` 32000 | Told the window, `max_tokens` 4096 | **Not told the window, the server refuses tokens + `max_tokens` over the window** |
|---|---|---|---|
| 16,384 | cannot (threshold -16,600) | cannot (-700; at 1024: threshold 2,360, "thrashing", `w-p-16384-o1024`) | **compacts at 11,600 to 11,900**; summary request 11,300 to 11,600; next request 3,400 to 3,500 (`w-o-16384-m4096`: 17 compactions, 34 refusals) |
| 24,576 | cannot (-8,400, `w-p-24576-default`) | 6,700 to 7,000; summary request 8,000 to 8,300; next 1,800 (`w-p-24576-o4096`, 28 compactions) | **19,800 to 20,100**; 18,600 to 18,900; 4,300 (`w-o-24576-m4096`) |
| 32,768 | cannot (-232, `w-p-32768-default`) | 14,900 to 15,200; 16,200 to 16,500; 1,800 (`w-p-32768-o4096`) | **28,000 to 28,300**; 26,000 to 26,300; 5,100 (`w-o-32768-m4096`) |
| 49,152 | 15,200 to 15,700; 16,500 to 17,000; 1,800 (`w-p-49152-default`) | 31,200 to 31,500; 32,500 to 32,800; 1,800 (`w-p-49152-o4096`) | **44,300 to 44,600**; 40,700 to 41,000; 6,700 (`w-o-49152-m4096`) |
| 65,536 | 31,500 to 32,100; 32,800 to 33,400; 1,800 (`w-p-65536-default`) | 47,600 to 47,900; 48,900 to 49,200; 1,800 (`w-p-65536-o4096`) | **61,000 to 61,500**; 55,500 to 55,700; 8,400 to 9,200 (`w-o-65536-m4096`) |

Per cell: compacts at; the compaction request; the request after the summary. Reading it:

- **The compaction request fits in every case**: in the second column it is the last request
  plus Claude Code's instruction, 1,288 tokens (`CRITICAL: Respond with TEXT ONLY ...`, appended to the
  last message; tools and system unchanged), which the 13,000 margin covers. In the third it is
  cut by Claude Code to fit under what the server said.
- **After the summary** the request holds system, tools, the summary (our fixed one was 447 tokens;
  Claude Code adds 119 around it) and, in the third column, the newest rounds that were left out
  of the summary: 1,800 tokens with the summary and one round (second column), 3,400 with three
  rounds, 8,400 to 9,200 with about ten at 65,536 (the share kept grows with the window).
  Anatomy: `w-r-16384` requests 22 and 23.
- **The smallest window**, third column: 16,384 with results of 800 tokens (above) and with
  results of 3,100 tokens (`w-h-o-16384-m4096`: 19 compactions, 60 files read, one to two rounds
  kept, next request 4,000). With 800-token results it still goes on at 8,192 with
  `max_tokens` 1024 (`w-o-8192-m1024`: 30 compactions) and 10,240 with 2048 (`w-o-10240-m2048`);
  with 3,100-token results 12,288 thrashes (`w-h-o-12288-m2048`). The rule: the request after a
  summary plus `max_tokens` plus two rounds must fit; with `max_tokens` 4096 and results of
  3,000 tokens that is about 15,000. In the second column the smallest is **20,480 with
  `max_tokens` 1024** (`w-p-20480-o1024`: 33 compactions), where a conversation of 5,000 tokens
  is all there is; 24,576 with 4096 holds 6,300.
- A reply capped at 1024 or 2048 tokens would cut a long file written by the model (not tried:
  the recorder's replies are one line). gpt-oss's reasoning ran 170 to 535 tokens before a
  call, so 4096 leaves room for a call of about 3,000.

#### `max_tokens`, and what the server has to do

- Claude Code sends `max_tokens` 32000 for a model it does not know, or whatever
  `CLAUDE_CODE_MAX_OUTPUT_TOKENS` says; `thinking` stays `adaptive` with no budget at any value.
- `engine serve` today writes at most `max_tokens` and at most what is left of the context
  (`server.rs`: `limit.min(ctx - held)`), and refuses only a prompt of `ctx` tokens or more.
  Without more, not telling Claude Code the window makes it send requests of any size up to
  the last token (largest accepted: 15,989 at 16,384; `w-r-16384`), and a reply then ends where
  the context does, as `max_tokens`. **That ends the session**: given a reply cut so, Claude Code
  resends with `max_tokens` 128000 and the cut reply followed by "Output token limit hit. Resume
  directly", three times, and prints "API Error: Claude's response exceeded the 128000 output
  token maximum" (`w-r-16384-cut`; the recorder cut every reply to a request of 15,500 tokens or
  more).
- **So the server has to refuse a request whose tokens plus `max_tokens` exceed the
  context, in Anthropic's words**: ``input length and `max_tokens` exceed context limit: X + Y > Z,
  decrease input length or `max_tokens` and try again`` (Claude Code reads it with
  `(\d+) \+ (\d+) > (\d+)`, in its binary). Claude Code then lowers `max_tokens` or compacts:
  third column, two refusals per compaction. With `max_tokens` 4096 set, the reply always has its
  4096; left at 32000 it resends with what is left (3,500 to 4,600 here) and works too, at twice the
  requests (`w-o-16384`: 252 refusals in 470 requests, the same compactions). A
  refusal costs the server the tokenizing of the prompt. The chat-completions route is not
  touched. **Built** (`fits` in `engine/src/server/messages.rs`, with a
  test): on gpt-oss-20b a request of 75 tokens asking for 5000 gets HTTP 400 with those words, one
  that fits is answered, and Claude Code through `code.sh` still reads the file and answers.

#### What a compaction costs the engine

What `engine serve` keeps is the shared start of two prompts (billing header left out, as the
engine does). `python lab/window.py share NAME 2` counts it:

```
python lab/window.py share w-p-32768-o4096 2    # summary request 16,186 to 16,460: 1,489 to 1,496 run; request after: 1,817, 784 to 1,412 run
python lab/window.py share w-o-16384-m4096 1    # 11,555: 1,437 run; after: 3,455, 3,051 run
python lab/window.py share w-o-32768-m4096 2    # 25,992 to 26,289: 1,613 run; after: 5,069 to 5,081, 4,048 to 4,665 run
python lab/window.py share w-o-65536-m4096 2    # 55,465 to 55,712: 1,972 to 1,977 run; after: 8,370 to 9,171, 7,966 to 8,139 run
```

The summary request costs 1,400 to 2,000 tokens of prompt (20 to 26 s at 77 tok/s), the model
writes the summary (500 tokens: 25 s at 20 tok/s, at most `max_tokens`), and the request after it
shares only system, tools and a few words of the summary with the one before, so it runs again almost
whole: 800 to 1,400 tokens in the second column, 3,000 to 8,100 in the third (10 to 105 s). A
bigger window costs more per compaction and has fewer.

#### What `code.sh` should use

Not told the window (drop `CLAUDE_CODE_MAX_CONTEXT_TOKENS`), a reply cap, and the server rule:

```
CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1   # every window
```

`ctx` stays 4096 until the engine can hold more: it is not enough for a session (the request
after a summary is 3,400 tokens: at 4,096 Claude Code ends "thrashing" after 9 files, `w-r-4096`,
and 6,144 compacts 49 times in 200 files, `w-r-6144`);
**16,384 is the smallest worth building** (2.4 GB of VRAM at 147 KB a position), and 32,768 leaves
28,000. `code.sh` now sets `CLAUDE_CODE_MAX_OUTPUT_TOKENS` to a quarter of `ctx` up to 4096 (1024
at 4096) and no longer sets the window; the server rule it relies on is in the same merge.

#### Not tested

The engine itself (no rig was used): the count of the chat template, the model's own summary
(its length and whether it holds what matters), a session that reaches the server rule with the
real model (the rule itself is tested), replies of the real model near
the end of the window. Sessions with the default tools (Bash, Edit: prompt 983 tokens), a long
`-p` session with real work, an interactive session. Results larger than 3,100 tokens. What
the lost rounds cost in answers: a summary written from a window cut short at the newest rounds
holds the older ones only.

### Tuned for a local model: what `--bare` leaves, and what is added back

Claude Code trimmed for local use (2026-11-25): no plugins or
tools that are not needed, MCP servers only by an explicit file, and the user's status line
kept. Measured with the recorder, no model:

```
claude -p "Say ok." --bare --model keyhole [--tools "Bash,Edit,Read,Write,Glob,Grep"] [--strict-mcp-config --mcp-config FILE] [--settings FILE]
```

| Started as | Tools in the request | Tokens, gpt-oss's tokenizer and Qwen's |
|---|---|---|
| `--bare` | Bash 379, Edit 169, Read 319 | 955 and 1,012 |
| `--bare --tools "Bash,Edit,Read,Write,Glob,Grep"` | the same three | the same |
| the same with an empty MCP file, a status line and `--disable-slash-commands` | the same three | the same |
| `--bare` with another MCP server in the file | 8 tools | 6,942 characters of tools for 3,458: about 880 tokens more |
| the customized setup (above) | 292 tools | 118,933 |

- **`--bare` fixes the tools at three**, Bash, Edit and Read, whatever `--tools` asks for
  beyond them. That is enough to code with (the shell creates, lists and searches), and it
  is all there is in this mode.
- **Plugins, hooks, skills and the user's own MCP servers are not in the request** under
  `--bare`; nothing more has to be switched off.
- **An MCP server comes back only by name** in `code-mcp.json` beside `code.sh` (passed
  with `--strict-mcp-config --mcp-config`), and every one costs its tools' descriptions
  in each session.
- **The status line survives**: `--bare` runs a `statusLine` given through `--settings`
  (a marker script in its place was run by an interactive `claude --bare`), so `code.sh`
  passes the one in the user's `~/.claude/settings.json`. It costs the model nothing.
  A status-line script, fed what `--bare` gives a status line, prints its line with
  "Model: keyhole".
- Through `code.sh` on gpt-oss-20b with these flags Claude Code read the file and
  answered; its first request was 392 tokens with the Read tool alone, as before.
- Not looked at: `--effort` (Claude Code asks for xhigh, which makes a local model reason
  long before each step; `bash code.sh --effort medium` is there to try), and how the status line
  looks on screen in a session (only its text was seen).

### A scripted session: the benchmark (2026-11-26)

Every speed above is of one prompt and one reply, and a real session went otherwise (S1, above).
`lab/session.py` plays a fixed agentic session against `engine serve` over the Messages API,
streamed, in the shape Claude Code sends, and says where its seconds went: per request from the
stream and the server's `msg_N:` lines, and in one line to compare engines by. Its runs,
one rig job each:

```
bash lab/session.sh qwen session C/session/NAME         # never waiting: 8 requests, 125 s with the load
bash lab/session.sh qwen-exact short C/session/NAME     # exact: the session's first 5 requests, 130 s
bash lab/session.sh qwen cases C/session/NAME           # a cut-off reply and a re-ordered call, sent back
python -I lab/session.py check                          # its parsing, on canned samples: no model, no rig
```

`session.sh` starts the server with the launchers' flags for the word (`--ctx 32768 --ram-gb
24`, and `--no-wait 0` for `qwen`) on port 8298, with the repository's engine unless a fifth
argument names one, and writes NAME.txt (the report), NAME.json (the rows and the conversation)
and NAME.server.log.

**The session.** Each request is Claude Code's under `--bare`: its system blocks and its three
tools from `C/client/tune-default/001.json` (the working directory made `C:\keyhole`),
`stream`, `max_tokens` 384, `temperature` 0, `thinking` adaptive, effort low (the launchers'
default for this model). It repeats the conversation as the server answered it (thinking with
its signature, text, tool_use blocks with their inputs), then a tool_result for each call. The
task: give `ask` in lab/tasks.py the longest pause between pieces and print it in `chat`'s line,
told as steps (read, read, edit, edit, run the check, fix it, run it again, say what changed),
one call at a time. Seven results come in order whatever the model calls; a reply without a call
gets the same result in a user's message:

| after request | result (tokens the prompt grows by) |
|---|---|
| 1 | lab/tasks.py lines 386 to 492 as Read gives them, at commit 8c98bf4 (2,107) |
| 2 | lines 806 to 830 (634) |
| 3, 4 | "The file ... has been updated successfully." (32 each) |
| 5 | a traceback where the check takes `ask`'s reply apart (157) |
| 6, 7 | "updated successfully" (32), "self-check passed" (19); the eighth reply ends the session |

The first request is Claude Code's real 1,365 tokens; the two reads make the prompt grow as a
session does, past the 2,050 positions where the indexer starts; the small results are
requests whose cost is the request's own. An earlier version that named the task but not the
steps got calls the results did not answer: the model thought for hundreds of tokens about its
broken tools, two replies reached the cap, and the session overran the job. 384 tokens a reply
let eight replies fit a job at 25 tok/s; exact writes at 15, so `short` is the first five.

**Baseline**, before the server's three cures (main 8c98bf4's executable: for the server it is
7f01b4e, which adds only the store's keep-by-worth, off) and on main e49e55a (the cures in),
one run each:

| | requests | the session's line |
|---|---|---|
| never waiting, 8c98bf4 | 8 | session: 103.8 s (reading 50.5, writing 53.2, of which re-reads 0.0); written 1300 tokens at 24.4 tok/s; longest gap 20.0 s |
| never waiting, main | 8 | session: 103.2 s (reading 50.1, writing 53.0, of which re-reads 0.0); written 1300 tokens at 24.5 tok/s; longest gap 9.7 s |
| exact, 8c98bf4 | first 5 of 8 | session: 102.6 s (reading 43.3, writing 59.2, of which re-reads 0.0); written 954 tokens at 16.1 tok/s; longest gap 19.5 s |
| exact, main (`short`) | 5 | session: 110.6 s (reading 45.6, writing 65.0, of which re-reads 0.0); written 954 tokens at 14.7 tok/s; longest gap 10.0 s |

The requests never waiting, on main (`C/session/main-qwen-1.txt`; 8c98bf4's in
`C/session/dev-qwen-3.txt`):

| request | prompt | kept | run | read s | written | write s | tok/s | longest gap s, 8c98bf4 / main | between pieces of the reply |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,365 | 0 | 1,365 | 15.24 | 103 | 3.79 | 27.2 | 15.8 / 9.7 | 0.76 / 0.52 |
| 2 | 3,575 | 1,468 | 2,107 | 20.03 | 87 | 3.69 | 23.6 | 20.0 / 9.2 | 0.90 / 0.53 |
| 3 | 4,296 | 3,662 | 634 | 6.85 | 352 | 14.46 | 24.3 | 7.1 / 6.8 | 2.53 / 0.47 |
| 4 | 4,680 | 4,648 | 32 | 1.44 | 249 | 10.42 | 23.9 | 1.4 / 1.4 | 1.40 / 0.58 |
| 5 | 4,961 | 4,929 | 32 | 1.10 | 223 | 9.54 | 23.4 | 3.5 / 1.1 | 3.45 / 0.60 |
| 6 | 5,341 | 5,184 | 157 | 3.98 | 100 | 4.11 | 24.3 | 3.8 / 4.0 | 0.82 / 0.52 |
| 7 | 5,473 | 5,441 | 32 | 0.97 | 97 | 3.69 | 26.3 | 0.9 / 1.0 | 0.76 / 0.55 |
| 8 | 5,589 | 5,570 | 19 | 0.54 | 89 | 3.27 | 27.2 | 0.7 / 0.5 | 0.73 / 0.53 |

- **Written in a session: 24.4 tok/s never waiting (23.4 to 27.2 a reply), 14 to 18 exact**:
  the real sessions' 22 to 27, not the code benchmark's 34. Each mode wrote the same tokens on both
  engines (the same counts in every reply): never waiting repeats by rule, and the server's
  cures do not change what the model reads here.
- **Reading is half the session** (50 of 103 s), 35 s of it in the first two requests: Claude
  Code's own 1,365 tokens (15 s, 90 tok/s) and the first file (2,107 tokens in 20 s). A result
  of 32 tokens costs 1.0 to 1.4 s.
- **The re-read of a cut-off call, reproduced** (8c98bf4, exact, the whole session: `C/session/exact-1`):
  the fifth reply reached 384 tokens inside an Edit call, which went back without its
  arguments; request 6 "differs from the context at token 4786 of 5124: held
  `=Edit>\n<parameter=replace_all>`, sent `=Edit>\n</function>\n</tool_call><|im_end|>`" and was
  read again from its first token until the job's 165 s ran out. Its first five requests are the
  row above (the same `summary`). The silence while that call was written, 14.9 s between two
  pieces; on main the same reply streams with no silence over 1.0 s.
- **Silences**: the longest, 20.0 s, is now 9.7: a ping goes out between a prompt's batches, not
  inside one, so a batch of 1,024 tokens (9 to 10 s) is still silent. Between pieces of a reply,
  0.7 to 3.5 s before and 0.5 to 0.6 s now (string arguments streamed as they are written).
- Exact on main wrote at 14.7 tok/s against 16.1, in runs 25 minutes apart, not in one job;
  never waiting shows no difference (24.4 and 24.5), and exact's reads from the SSD move from
  hour to hour (`results/README.md`): not a result until the pair runs in alternation.

**The two provoked cases** (`cases`, never waiting, thinking off so that the reply is digits and
newlines from its first token): 18 tokens of "Count from 1 to 50, one number per line" sent back
as they came, then "say only: done"; then a call asked for, sent back with its arguments in the
reverse order, as a client may write a call again:

| | 8c98bf4 | main |
|---|---|---|
| the cut-off reply sent back (request 2) | kept 0 of 1,242: differs at token 1220 of 1221, held `\n8\n9\n`, sent `\n8\n9<\|im_end\|>`; 13.7 s | kept 1,221 of 1,243 (all it held); 0.89 s |
| the re-ordered call sent back (request 4) | kept 0 of 1,390 (Edit: held `<parameter=file_path>`, sent `<parameter=new_string>`); 16.2 s | kept 1,336 of 1,367 (all it held); 0.79 s |

On main the model called Bash where 8c98bf4's called Edit: the prompt after the cut now holds the
model's own last newline, and the replies after it differ.

Not covered: Claude Code itself (the API is spoken directly; what it sends back after a reply cut
inside a call is not recorded: here no arguments; its SDK may parse the half leniently); a call
cut that way on main (by `server::same`, half arguments are never alike, so it would still be
read again: read in the code, not run); a session past 5,600 tokens, a compaction, effort
medium; one run of each line. The model's calls do not always ask for what it is given (in the
session above it read where it was handed "updated"), so a session's written tokens change with
the engine's output: compare tok/s and reading seconds, and the line's seconds only between runs
that wrote the same tokens.

### A long file in one call: cut by the limit, or sent without its mode (2026-11-26)

**Why.** The two failed write calls of S5 (above): a reply cut at
16,384 tokens inside a call that held a whole file (498 s of writing thrown away), and a next part of
17,963 characters sent without a mode, refused, and written again (about 5,000 tokens, 150 s).

**What was built.**

1. **The server ends a call that the limit would cut, for a tool that takes one** (`qwen::CUT`,
   `qwen::Reader::cut`, `server::ending`). A tool says so by declaring a parameter `cut_by_limit`. Where
   the limit (`max_tokens`, or the context's end) would cut a string value of a Qwen reply's call to such a
   tool, the server writes the rest as the template would: the value's end, `cut_by_limit` set to the name
   of the parameter that was cut, `</function>`, `</tool_call>`, and the end of the turn. The tokens go
   through the model as the thinking's close does, so the client, the context and the turn the server
   remembers hold the same. They are 24 tokens in Qwen's vocabulary (`engine tokens`), and they are the
   last of the reply's own room: the model's text ends 24 or 25 tokens sooner, and the reply never passes
   `max_tokens` or the context. The reply ends as a call (`tool_use`), its arguments whole JSON, and the
   log says `msg_N: the limit would cut a call after W tokens, and the server ends the call as one cut
   short`. Calls to other tools, values that are not strings, thinking, answers, and every reply of
   gpt-oss are cut as before. The mark is the cut parameter's name and not a boolean `cut`: a tool may
   have such a boolean by chance and would be run with half a value, and with the content written before
   the path a cut inside the path would otherwise write the content to half a path.
2. **`write` takes such a call** (`code-tools.mjs`). Cut inside its content: what came is written up to its
   last whole line, the unfinished line is held back, and the answer says how much the file holds, quotes
   that line, and asks to go on from exactly where it stops with mode append. The next append is joined
   by what it brings: if it starts that line again it is written as it came, otherwise what was held back
   comes first. Cut before its path came: the content is remembered and a call with the path writes it.
   Cut inside the path or the mode: nothing is written.
3. **A refused call's content is remembered** (a create over a file that exists; a replace that would drop
   most of one). The refusal names the call to answer with: `path "X", mode "append", and no content
   parameter`, and that call writes what was remembered. The call named is a replace when the content
   starts as the file does. The same content sent again is taken too. Only for the same file, only the
   last refused call, and any other call forgets it.
4. **The path and the mode before the content**: declared in that order, and the description asks for it.

**Where the order of a call's members comes from.** Not from any sorting: the model chooses it.

| check | command | result |
|---|---|---|
| how Claude Code 2.1 sends an MCP tool's schema | `lab/client.py record` and `claude --bare -p "Say ok." --tools "Read" --no-session-persistence --strict-mcp-config --mcp-config FILE`, FILE naming a stub server whose one tool does nothing and lists the properties zeta, alpha, mode, cut | the properties came in the server's order, with keywords it does not know (`x-mark`) kept |
| whether it holds an MCP call to `required` | the same with `--call mcp__probe__probe '{"zeta": "x", "cut": true}'`, alpha required | the call reached the permission step ("Claude requested permissions to use ..."), and went back with its members as sent |
| the engine | `qwen::declare` | renders the request's schema in the request's order |
| the model, path declared first (`C/qwen-calls/*.jsonl`, the section above) | | the content first in 6 of 35 write calls, all 6 of them second parts after a scripted first |
| the model, as the tool is now declared (the samples below; not a paired run) | | the path and the mode before the content in 31 of 31 calls, 23 of them after a scripted or a cut first part |

**Counts**, on the model's side only (`lab/qcalls.py`, cases `cut` and `nomode`; no client, no tool run by
the model). The engine was main 6c7cf44 with this branch's server, the launcher's flags, never waiting,
effort low, the server's own sampling, and the thinking capped at 256 tokens so that a sample is short:

```
KEYHOLE_THINK=256 bash $MAIN/rig.sh WHO 170 python -I lab/qcalls.py run engine/target/release/keyhole-engine.exe OUT.jsonl N none cut MFLASH WARMQ --ctx 32768 --ram-gb 24 --no-wait 0
KEYHOLE_THINK=256 bash $MAIN/rig.sh WHO 170 python -I lab/qcalls.py run engine/target/release/keyhole-engine.exe OUT.jsonl N none nomode MFLASH WARMQ --ctx 32768 --ram-gb 24 --no-wait 0
python -I lab/qcalls.py score OUT.jsonl      # `check`: the judges, and the scripted answers held against `node code-tools.mjs files`
```

`cut`: the page of `lab/session.py`'s `think` with `max_tokens` 700; then the reply sent back as a client
sends it, with the answer `write` gives such a call, and the next reply's first call (read until its mode
and 300 characters of content).

| the tool's answer to the cut call | samples | the server ended the call | the next call | how it goes on |
|---|---|---|---|---|
| the unfinished line dropped, "go on from the line after it" | 4 | 3 (in 1 the model named the tool `mcp__files`, which no tool is: cut as before) | 3 append, none starts the file again | 2 start the unfinished line again, 1 goes on from the middle of it: with the tool as it then was, that line's start was lost |
| the line held back, "a call ... that starts with this line, whole" | 2 | 2 | 2 append | 2 go on from the middle of it all the same |
| as built: the line held back, "go on from exactly where it stops" | 2 | 2 | 2 append | 2 go on from where it stops |

- **The server's part worked in every reply that called the tool**: 7 of 7 calls were ended after 675 tokens
  (with the end's 24, 699 of 700), came out as whole JSON with `cut_by_limit: "content"`, and the reply
  stopped with `tool_use`. Sent back, the call was taken for the model's own turn: of the next prompt's
  2,405 to 2,434 tokens the server ran 80 to 109.
- **The model goes on, and never starts the file again**: 7 of 7 next calls are appends. How it joins
  varies whatever the answer says: 5 of 7 go on from where the text stopped, 2 start the unfinished line
  again. By the tool's rule as built all 7 joints come out whole (the rule applied to the recorded
  calls; `check` holds it against the tool).
- What the joint holds is the model's: one reply went on from `#4a35` with `2;`, a colour of five digits.

`nomode`: a scripted head (1,118 characters, written with write), then a scripted next part of 872
characters sent without a mode, the tool's refusal, and the reply's first call.

| the refusal's words | samples | path, mode append, no content | the content again | other |
|---|---|---|---|---|
| "The content is kept: call again with the path, no content, and mode ..." | 5 | 0 | 3, with mode append | 1 went on to the part after it, as if the kept one were in the file; 1 replaced the whole file |
| "Nothing was written, and this call's content is remembered: do not send it again. Call again with only path and mode: ..." | 5 | 2 | 2 the same and 1 written anew, with mode append | |
| as built: "... Reply with exactly this call to add it to the file's end: path "orders.html", mode "append", and no content parameter ..." | 6 | 6 | 0 | |

- **Told that the content is kept, the model sends it again; given the call to answer with, it sends that
  call**: 6 of 6, in replies of 73 to 160 tokens (42 to 129 of them thinking).

(`results/cache/qwen-write/cut-first.jsonl`, `cut-second.jsonl`, `cut.jsonl`, `nomode-first.jsonl`,
`nomode-second.jsonl`, `nomode.jsonl` in the cache, each with its server log.)

**Gates.** Tests 69 of 69, with `a_call_the_limit_would_cut_is_ended` (the end without a model: where it is
written, what the call then is, what is left alone; and the call sent back by the client is the model's
own turn, token for token what the template writes). `servecheck` 27 of 27. `verify --still`:
`f6619eb5c28cdb77`, on the branch as rebased on main a6f72da. `node code-tools.mjs test`: ok.

**What the counts cannot show.** 2 to 6 samples an answer: they say that each part works at all, not how
often. One page, cut about 750 characters into its styles, at effort low with 256 tokens of thinking;
a real session's reply was cut about 12,000 tokens into a file at effort high. Not tested: Claude Code itself
with a call ended so (its permission prompt, the tool's answer as it passes it on); a reply ended by the
context's end; a call whose content came before its path (0 of 15 calls here; the tool's answer to it was
not put to the model); a refused call that is the whole file again (the refusal then names a replace); a
next part that begins with the very text the unfinished line begins with, which the tool takes for that
line written again; a part cut a second time.

**What speaks against ending a cut call.** The file is then written across a joint the model did not plan:
it was seen to continue a value wrongly there, and a script cut in the middle of a function is likelier to
break than one written in parts that end where the model chose. The reply still runs to its limit first
(498 s without a sign of the file), and nothing tells the model to write the next file in parts, as Claude
Code's refusal did. And the tool's joining rule is a guess where the next part begins with the same text
as the line that was cut. Against that: the 16,384 tokens are kept instead of written twice.

**A call without its mode that was no next part (2026-12-25).** In a session in the app's chat, 39 calls on UD-IQ4_XS, one of four writes named no mode: a script of 4,924
characters written anew at 10,231, a turn and 21 other calls after it had been made, with its first line worded a little otherwise. The tool took it for the file's next
part, as the file was the last it had written, and the file held both; the model saw it in the answer and took four calls to put it right. In the app a write that names no mode is now a next part
only right behind the call that wrote the file; with another call or a message in between the model is asked which it means, and the content is kept.
Asked so by the engine, the conversation as it was up to that call, three replies each: it named `replace` for the script in 3 of 3, and for a stylesheet whose second half
came after a look at the folder `append` in 2 of 3 (the third looked at the folder again). It sent the content again each time, though told that it is kept, in this wording as in
two others that were tried. `node app/tests/tools.mjs` holds the rule.

### A web page cannot reach the server (2026-11-27)

The server listens on 127.0.0.1 only, but a page open in a browser on the same PC can send to that
address. Before this day such a request was answered: the body is parsed as JSON whatever its content
type, so a page's `text/plain` POST (which a browser sends to another site without asking first) made
the model write. The page could not read the reply, but it took the model and the kept context from the
program using them; and under a name made to point at this PC (DNS rebinding) a page could read replies
too. Now a request with an `Origin` header, or with a `Host` that is not 127.0.0.1, localhost or [::1],
gets 403 (`server.rs`, `foreign`; prior art in `docs/prior-art.md`). Programs send no `Origin`.

`python lab/serve.py all engine/target/release/keyhole-engine.exe models/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf
results/cache/wiki-20b.bin --ram-gb 1`: 26 of 26 checks, three of them new:

| the request | the answer |
|---|---|
| a POST with `Origin: http://evil.example` and `Content-Type: text/plain` | 403, `permission_error`: "requests from web pages are not answered: this one has an Origin header" |
| a POST with `Host: evil.example:8091` | 403, `permission_error`: "requests are answered under 127.0.0.1, localhost or [::1] only: this one's Host is another name" |
| the same POST with `Host: localhost:8091` | 200 |

The server's log counts each refusal in a line without the header's value. The first build refused before
reading the body, and the client saw a reset connection in place of the refusal (Windows resets a
connection closed on unread bytes): the body is now read first, then refused unlooked at. Claude Code is
answered as before on both models (`code.sh` end to end: gpt-oss-20b and Qwen3.8-Flash-Next each read a
file and answered), 84 unit tests pass, and `verify --still` keeps its hash (f6619eb5c28cdb77). Not
tested: a real browser; a client that runs inside a browser cannot use the server, which was so before
(the server sends no CORS headers).

### The server says its context and whether it sees pictures (2026-11-27)

A client that plans a conversation must know two things it cannot ask the model: how many tokens the
context holds, and whether a picture sent to it is seen or becomes a line of text. `GET /v1/models` now
says both, in a member of its own beside OpenAI's fields:

```
engine serve MFLASH WARMQ --port 8124 --ctx 65536 --ram-gb 24 --no-wait 0 --vision MMPROJ ; curl -s http://127.0.0.1:8124/v1/models
{"object":"list","data":[{"id":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002","object":"model","created":0,"owned_by":"keyhole","keyhole":{"context":65536,"pictures":true}}]}
the same without --vision:     ... "keyhole":{"context":65536,"pictures":false}}]}
```

`lab/serve.py all` on gpt-oss-20b checks it too (27 of 27 checks: a context, and no pictures), and Claude
Code is answered as before (`code.sh` end to end on gpt-oss-20b; 84 unit tests).

### Stale parts of a history leave the prompt: `engine serve --shed` (2026-11-27)

The two sessions above filled 131,072 tokens with what the model wrote and what its calls gave back,
and nothing left the context until the client summarised everything. The server now takes the stale
parts out by itself, for both clients: only it sees both, and only it knows where its checkpoints
are. It is behind a flag; without the flag a request renders to the tokens it always did.

```
engine serve MODEL WARM ... --shed MARK [--shed-whole K]      # K: 4 unless given; at least 1
```

**What it does** (`engine/src/server.rs`: the module's text, `shorten`, `rendered`). A step is one
message of the assistant's with the results that answer its calls. When the prompt a request renders
to would hold MARK tokens or more, every step older than the last K is rendered in a short form from
then on:

| of a step | short |
|---|---|
| its reasoning | gone |
| a call | (since 2026-12-04 such a string is `…` and the note heads the call's result: "The server's note in a new call", below) its name and its arguments, but a string of more than 400 characters among them is one line: `[N characters of this argument are no longer shown. The call ran with the full text, and what you did and said then stands; the server has since shortened this earlier step in the conversation, to make room. This line is the server's note and was never in a file: read the file to see what it holds.]` |
| a result | one of more than 800 characters keeps the lines that end within its first 200 characters and those that begin within its last 200, around `[... N characters of this result are no longer shown. The tool returned them in full and you read them then, so what you said and did after it stands; the server has since shortened this earlier step in the conversation, to make room. This line is the server's note, not the tool's output: the same call again returns all of it. ...]` |
| a picture in a result | a line that says so |
| the model's answer; what the person said | as sent |

- **Why 400 and 800.** In the two logs the calls of more than 200 tokens (some 400 characters of
  arguments beside the call's own tags) are 93.3 and 86.2% of all the calls' tokens, in 37 of 87 and
  41 of 110 calls; the results of more than 300 tokens are 59.5 and 89.1% of the results' tokens
  (counted from the columns of `python lab/session_log.py LOG --table`). A line is 55 to 60 tokens,
  so a lower mark would save little more, and a path, a mode, a pattern or a command of a line or two
  stays as it was written: that is what a later step needs of an earlier one.
- **The lines carry their own explanation**, since neither client's system text knows of them: whose
  note it is, that the call ran with the text, where the text is now, and that the model had the
  text at the time, so that what it said then stands. This is their third wording; what the first
  two did to the model is below. A line is about 70 tokens.
- **The same tokens every time.** The short form of a step is made from that step alone, so every
  later request renders it to the same tokens, and the prompt's start stays as the context holds it.
  The server remembers how many steps are short and a hash of the conversation up to there; a
  request that does not start so is another conversation, and the edge is forgotten. Within a
  conversation the edge only moves forward. After a shed the steps left whole are the template's
  rendering, not the model's own tokens: their place in the prompt has changed.
- **Not at every request, and not for little.** The next shed comes when the prompt again holds MARK
  or more and at least a quarter of MARK more than the last shed left. Without that wait, a history
  whose short form and last K steps are themselves near MARK would be shed at every request, and
  every shed reads the steps left whole again. And a shed that would free less than an eighth of
  MARK is not taken: the prompt stays as it is, and the next request asks again with a step more
  behind it (through the chat window a shed took 2,564 tokens to 2,550 and read 1,526 again for it,
  below).
- **A checkpoint at the edge** (`Qwen4::pin`, `engine/src/qwen4.rs`). A shed changes the prompt
  where its old edge was, far from the context's end, where the engine keeps few of its eight
  checkpoints. The server cuts the prompt at the new edge as it reads it, and the checkpoint there
  stays until the next shed names another: one of the eight, no more memory. The next shed is then
  read again from its old edge and not from an earlier checkpoint or from zero.
- **What the server says.** In its log, a line of record a shed (counts and seconds):
  `msg_5: shed 4 steps of the history: the prompt 5232 tokens to 3330; it leaves the context at token
  1205, and 2129 are read again from token 1201 in 18.89 s`. In the reply to that request,
  `keyhole_shed: {"steps": 4, "from": 5232, "to": 3330}` inside `usage` (the Messages API: in
  `message_start`, before the prompt is read again, and in `message_delta`; chat completions: in the
  last chunk's `usage`). `to` is the prompt (`input_tokens + cache_read_input_tokens`); what was read
  again is that reply's `input_tokens`. `/v1/messages/count_tokens` counts the prompt the request
  would be, has the same member beside `input_tokens` if the request would shed, and changes
  nothing: the server remembers a shed when it serves the request.
- **gpt-oss** gets the same short form: it is made of the conversation, before either chat format
  renders it. Its context goes back to a window kept every 1,024 positions, all of them, so a shed
  reads fewer than 1,024 tokens more than it must, and nothing is pinned.
- **What a request asks stays ignored.** Claude Code sends `context_management: {"edits": [{"type":
  "clear_thinking_20251015", "keep": "all"}]}` and `cache_control` on blocks. Anthropic's API clears
  tool results and thinking by such fields (`docs/prior-art.md`, "Taking stale parts out of a
  conversation's history": what is the same here and what differs). Here the flag is the server's,
  and it wins over `keep: "all"`: the field goes to every server alike, the flag is the choice of
  whoever runs this one, and without the flag nothing is cleared, which is what the field asks.

**Checked**, on commit adf8ec5 (this work with main 50c617f merged in; each line a rig job; `E`, `FN`,
`M20`, `C` as `results/README.md` names them):

```
cargo test --release --offline --manifest-path engine/Cargo.toml          # 90 passed
E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin     # 27 of 27
E servecheck M20 engine/fixtures/serve-requests.json engine/fixtures/serve-requests.bin  # 19 of 19
E back FN C/qwen-engine/warm-wiki-300.bin C/qwen-ref/code-tokens.bin --vram-gb 9 --still --batch 4 --tokens 8 --at 40
                                    # 3255 experts in VRAM; the same bits at 9 of 9 rows; 2ccb92608d152a86
python lab/serve.py all E M20 C/wiki-20b.bin --ram-gb 1                   # 27 of 27 checks
python -I lab/shed.py E M20 C/wiki-20b.bin --ram-gb 1 --ctx 16384         # all checks passed in 37 s
python -I lab/shed.py E FN C/qwen-engine/warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0   # below
```

The unit tests on the rendering (`engine/src/server/messages.rs`): a session of a file's parts written
and read back that crosses a mark twice (every prompt under the mark is the one sent; at a shed all
but the last two steps are short, every call is still followed by its result, the answers and the
person's messages are whole; the first shed's part is the same tokens in every prompt after the
second; a count asked twice gives the same; with no flag the prompt is the one it always was, at
every step), the wait between sheds on a history whose short form passes the mark, the short forms
piece by piece (a list of edits, arguments that are no JSON, a line longer than what is kept, a
picture in an old result), a short step that is never the model's own remembered tokens, and the same
steps through gpt-oss's format. The gates above are of the flag's absence: `servecheck` renders with
nothing shed, and `back` is the engine's checkpoints with none pinned.

**Run again on the merge into main e5a70e1**, with the same results, one rig job each: the build and
the unit tests (90 passed) with the step's gate (`verify ... --vram-gb 9 --still`: 3,255 experts in
VRAM, all 2,208 picks, `f6619eb5c28cdb77`); the budget-of-8 file (all 2,352 picks, `0887f49479e0968f`)
with `back` (`2ccb92608d152a86`); both `servecheck`s (27 of 27, 19 of 19), `tokcheck` (329 of 329) and
`lab/serve.py all` (27 of 27); and `lab/shed.py` on Qwen3.8-Flash-Next, 3,403 experts in VRAM: all
checks passed in 127 s, with the prompts and sheds of the table below (4,352 tokens to 2,522, read
from zero; 5,232 to 3,330, of which 2,129 read from token 1,201) and the same reply after them.

**A scripted session on the model** (`lab/shed.py`: its first lines say what it sends). A client's
history of a job in steps, written by the script: a part of some notes written to a file (26 lines, a
long argument), then read back (a long result), two steps more in every request, the model asked for
8 tokens each time; `--shed 4000 --shed-whole 2`. On Qwen3.8-Flash-Next (never waiting, 3,415 experts
in VRAM, a context of 32,768), with the lines as they stand, all checks passed in 126 s:

| request | steps | the count before it | prompt | kept | read | shed |
|---|---|---|---|---|---|---|
| 1 | 2 | 1,734 | 1,734 | 0 | 1,734 in 15.9 s | |
| 2 | 4 | 3,036 | 3,036 | 1,734 | 1,302 in 11.5 s | |
| 3 | 6 | 2,570 | 2,570 | 0 | 2,570 in 24.7 s | 4 steps, 4,352 tokens to 2,570; it leaves the context at token 449 |
| 4 | 8 | 3,924 | 3,924 | 2,570 | 1,354 in 11.7 s | |
| 5 | 10 | 3,426 | 3,426 | 1,249 | 2,177 in 18.0 s | 4 steps, 5,280 tokens to 3,426; it leaves the context at token 1,253 |

- A step of this session is 651 tokens whole and 209 short (197 with the lines' second wording, with
  which the runs named below as earlier were made: their prompts were 2,522, 3,876 and 3,330 where
  the table has 2,570, 3,924 and 3,426).
- **Read again, against the arithmetic.** The arithmetic's rule is that a shed costs what follows the
  first step it changed. The second shed read 2,177 tokens, from token 1,249, the edge the first shed
  left and where the server had kept its checkpoint: exactly what follows it, the four tokens up to
  where the two prompts differ being the step's opening tags. The first shed has no edge behind it:
  it left the context at token 449, where the first step begins, and was read from zero (2,570
  tokens, 449 more than what follows). With `KEYHOLE_SHED_PIN=0`, which leaves the edge's checkpoint
  out, the second shed was read from token 1,024, the nearest of the engine's own checkpoints: 2,306
  tokens where the run with the checkpoint read 2,129, 177 more (an earlier pair of runs). At this size the checkpoint saves little, because eight checkpoints still cover
  3,900 tokens closely. By the engine's rule a session's do not: with a piece of 1,024 tokens after
  every other, and an edge at 2,000, the first checkpoint left after 30,000 positions is at 12,240
  (`a_pinned_checkpoint_stays`, `qwen4.rs`), so the same shed would be read from zero. The table
  below counts it on two real sessions' requests: 38 to 42% of what their sheds read.
- **The reply after the sheds.** The person then asks, "what does line 12 of notes/part-1.txt say?
  Give me the line word for word." That part's text is short in both steps that held it, and line 12
  is not among the lines its result still shows. The model called Read for the file (113 tokens, its
  thinking: "The earlier read of part-1.txt was truncated in the conversation display — I only saw
  lines 1-3 and 24-26. Line 12 was not shown. I need to re-read the file to get line 12 verbatim"),
  did not quote the server's line, and from the file's lines answered with the line asked for. A run
  before it, on the same engine with 3,431 experts in VRAM, did the same in 124 tokens. With the
  lines' first wording ("The server took them out of this earlier step to make room ... call the
  tool again to see the rest") the model called Read too, after 232 tokens in which it took the line
  for the Read tool's own cut ("Maybe reading again gives the same truncation"): the lines now say
  that the tool returned the text in full and that the conversation's copy was shortened since. Two
  runs of that second wording and one of the first, at temperature 0. With the third wording, the
  one that stands, the model called Read for the file and answered with the line (one run).
- On gpt-oss-20b (`--ctx 16384`) the same session: shed at request 4 (6 steps, 4,938 tokens to
  2,401, read from zero) and at request 6 (4 steps, 4,759 to 3,068; it leaves the context at token
  1,222 and is read from token 1,024, the window kept before it); the model called Read and answered
  with the line.
- **Claude Code through a shed.** Claude Code on gpt-oss-20b through `code.sh`, the server started
  with `--ctx 16384 --shed 1500 --shed-whole 1`, asked in a scratch folder to read four files of 40
  lines, one in each call, and to give each one's last line (`-p`, `--tools Read`): eleven requests,
  seven of them shed (the first: 1 step, 2,584 tokens to 1,449, read from zero; the last: 1 step,
  3,384 to 2,812, of which 1,067 read from token 1,745, where it leaves the context). Claude Code
  went on after every reply whose `usage` carried `keyhole_shed` and ended with exit status 0. Its
  answer gave none of the four lines (`41` and a tab for each file), so the run shows that the client
  takes the member, and nothing about how well this model answers at a mark this small with one step
  left whole. One run.

**What the two real sessions would have been**, by their logs' counts and the server's rules
(`python lab/session_log.py LOG --shed`, second table; arithmetic, not a run: its first lines say how a
short step is counted in tokens, and it assumes the model takes the same steps). The session of the
chat window above, then S8:

| context | mark | K | peak | sheds | read at the sheds | without the edge's checkpoint | writing | both | no room for a reply from |
|---|---|---|---|---|---|---|---|---|---|
| 131,072 | never | | 122,133 | 0 | | | 2,943 s | 2,943 s | request 64 |
| 131,072 | 48,000 | 4 | 48,165 | 3 | 28,835 = 240 s | 46,424 = 387 s | 2,699 s | 2,939 s | never |
| 131,072 | 49,152 | 4 | 51,150 | 3 | 34,036 = 284 s | 52,235 = 435 s | 2,709 s | 2,992 s | never |
| 65,536 | 32,768 | 2 | 35,046 | 5 | 42,146 = 351 s | 66,433 = 554 s | 2,673 s | 3,024 s | never |
| 32,768 | never | | | | | | | | request 6 |
| 32,768 | 12,288 | 4 | 29,291 | 19 | 142,262 = 1,186 s | 194,936 = 1,624 s | 2,655 s | 3,841 s | request 65 |
| 32,768 | 16,384 | 2 | 28,007 | 15 | 78,748 = 656 s | 115,860 = 966 s | 2,654 s | 3,311 s | request 70 |
| 131,072 | never | | 128,034 | 0 | | | 2,554 s | 2,554 s | request 91 |
| 131,072 | 48,000 | 4 | 48,749 | 3 | 33,710 = 281 s | 58,028 = 484 s | 2,340 s | 2,621 s | never |
| 131,072 | 49,152 | 4 | 49,430 | 3 | 31,891 = 266 s | 40,668 = 339 s | 2,340 s | 2,606 s | never |
| 65,536 | 32,768 | 2 | 34,389 | 6 | 38,944 = 325 s | 68,656 = 572 s | 2,262 s | 2,587 s | never |
| 32,768 | never | | | | | | | | request 10 |
| 32,768 | 12,288 | 4 | 33,501 | 26 | 171,167 = 1,426 s | 228,964 = 1,908 s | 2,212 s | 3,639 s | request 91 |
| 32,768 | 16,384 | 2 | 29,965 | 19 | 79,233 = 660 s | 119,781 = 998 s | 2,200 s | 2,860 s | request 90 |

- **At 131,072** a mark of 48,000 with four steps whole holds both sessions under 49,000 tokens in
  three sheds, at the time they took (2,939 s for 2,943; 2,621 for 2,554): what the sheds read is
  paid for by writing at a shorter context. The edge's checkpoint is 17,589 and 24,318 of the tokens
  the sheds would otherwise read (147 and 203 s).
- **A small context is shed often.** Once the history's short form with the steps left whole is
  three quarters of the mark, a shed comes with every quarter of the mark the prompt grows, and each
  reads the steps left whole again. At 32,768, three eighths of the context with four steps
  whole reads 142,262 and 171,167 tokens again (20 and 24 minutes in sessions of 49 and 43); half of
  the context with two steps whole reads 78,748 and 79,233 (11 minutes each). What it buys there
  is room: a prompt leaves a quarter of the context for the reply until request 70 and 90, where
  without shedding it did until request 6 and 10. A client's own summary costs the engine a minute
  or two each time (above, "What a compaction costs the engine") and what the summary leaves out.

**How large a prompt can get.** A prompt that the server reads without shedding holds fewer tokens
than the larger of MARK and F + MARK/4, F being what the last shed left (unless the conversation has
no more steps than the edge and the K left whole: then nothing can be shed). A client keeps R tokens
of a context C for the reply (Claude Code: C/4, `code.sh`; the chat window: up to C/4, and it
summarises when fewer than 8,448 are left). So a shed is certain to come before the client has to act
while F + MARK/4 is at most C - R:

| context | mark | a shed comes at | certain while F is at most | F at the end of the two sessions, by the arithmetic |
|---|---|---|---|---|
| 131,072 | 49,152 | 49,152, then F + 12,288 | 86,016 | 23,124 and 26,473 |
| 65,536 | 32,768 | 32,768, then F + 8,192 | 40,960 | 23,701 and 27,096 |
| 32,768 | 16,384 | 16,384, then F + 4,096 | 20,480 | 21,338 and 26,370: passed, from request 70 and 90 |

F is the first prompt, the person's messages, the model's answers, about 200 tokens for every short
step and the K steps left whole. Once it is past that bound the history's short form itself fills the
context, a prompt between C - R and F + MARK/4 reaches the client unshed, and the client's summary is
what is left: for sessions as long as these two, never at 131,072 and 65,536, and once near their end
at 32,768.

**What the launch scripts set** (`code.sh`, for Qwen3.8-Flash-Next and both clients; `KEYHOLE_SHED=N`
another mark, 0 none; gpt-oss and `serve.sh` as before): at a context of 131,072 `--shed 49152
--shed-whole 4`, three eighths of the context; at a smaller one half of the context and
`--shed-whole 2`. By the tables above, not by a session: the first real sessions with it are its
test. The script's lines give those flags for contexts of 131,072, 65,536 and 32,768, none with
`KEYHOLE_SHED=0` and none for gpt-oss (the lines evaluated by themselves; no server was started by
them).

**Not tested.** A session of real length: no rig job holds one, so every number above 5,232 tokens
is arithmetic on logs. Whether the model works as well on a shed history as on a whole one: one
scripted question says that it reads a file again whose text is gone, not that it plans as well,
repeats itself less or more, or reads files more often for it. The lines at temperature 1, on
another model, in another language, or on a tool whose arguments are not text. The chat
window through a shed (its host reads `keyhole_shed` by a change that is not merged yet), and
Claude Code on Qwen3.8-Flash-Next through one (the run above is on gpt-oss-20b). A picture shed on the model (the unit test renders it). A conversation
the client itself rewrites before the edge (its own clearing of old results): the edge is then
forgotten and the prompt shed anew, by the tests' rule, not by a client. The launch scripts' lines
beyond their syntax and the values they give. gpt-oss-120b. No control was run.

**Mended after a review of the day's code.** A client that took back steps after the edge (a rewind,
or a turn deleted, landing within K steps after it) kept the edge: with exactly as many steps as the
edge, all of them were short, and a request that ended at a step's results had the results the model
was about to answer cut to their first and last lines. The edge now holds only for a conversation with
K steps or more after it (`rendered`); otherwise it is forgotten and the conversation is shed anew with
its last K steps whole, and since a step's short form is made from that step alone, the prompt still
keeps the context up to the first step that is whole again (`stale_parts_leave_at_the_mark`). The
scripted session gives the same counts as above (`lab/shed.py`, 3,415 experts in VRAM: all checks
passed; 4,352 tokens to 2,570 and 5,280 to 3,426, 2,154 read again from token 416 and 2,177 from token
1,249): its requests only grow, so the rule never forgets an edge there; and so does the kept start's
(`lab/start.py short`: the second conversation's first request keeps 1,507 tokens and reads 19, and
816 of 816 lines of the trace the same bits as after a read from zero). And a refused request's line
in the log (`a request refused: ...`) is now its kind and its counts alone (`Refused`: the body's
bytes, the conversation's messages, the prompt's tokens against the context, the pictures): the
message, which went into the log before, may quote the request (the error for a call whose arguments
are not a JSON object holds the arguments), and it goes to the client alone.

### Calls the model writes in other shapes (2026-11-27)

**Why.** The model writes a call in its template's form nearly always. When it drifts from it, the
reader used to lose the call: the call as JSON inside `<tool_call>`, or a parameter's tag where the
function's belongs, left the client neither a call nor text; a call without its wrapper reached it
as words; a damaged opener gave a call with a wrong name or with parameters missing. To the person
that is a session of Claude Code that stops for no visible reason, or a call that fails. The shapes are those that
another engine for the same model reads (docs/prior-art.md, "Strata"); the specimens here are this
repository's own.

**How often, before.** The server logs of the eight real sessions S1 to S8 hold 295 replies: 282 ended as calls, 4 at
the limit, 2 when the client went away, and 7 with "stop". Of the 7, two are their session's last
reply and two come just before a short last one (97 and 67 tokens); three came in mid-session (628,
7,027 and 21 tokens). So at most 3 of 295 replies, 1.0%, can have been a call the reader lost, and
those logs cannot say whether any was: they were written before the counts below.

```
grep -hE "^msg_[0-9]+: [0-9]+ prompt tokens" S1.log ... S8.log | grep -oE "finish_reason [a-z_]+|the client went away" | sort | uniq -c
```

**The counts.** After a request's line of record the server writes one more line for a reply whose
calls were anything but the template's own form, counts only:

```
  msg_12: call markup: blocks that gave no call 1, tags as text in the answer 1; read as calls: calls as JSON in the wrapper 1
```

The first part is what reached the client otherwise than as a call it can run: blocks between
`<tool_call>` and `</tool_call>` that gave no call (their text went out as text), runs of text
skipped inside a call, a `<function=` or `<tool_call>` in the answer's or the thinking's text, calls of
a tool the request does not declare, calls whose arguments are not a JSON object (a call cut by the
limit among them). The second part counts each shape read as a call, by the names in the table
below. `python lab/session_log.py LOG` adds them up for a session (`call markup in K of N replies:
...`). For gpt-oss the line counts the names and the arguments only: its format has no such tags.

**The shapes.** Each drifted shape gives a call only for a tool the request declares (or the one
declared tool whose name it is but for its spelling), and only where it cannot be the template's
form; the template's own form is read as it always was. Tests in `engine/src/qwen.rs`; each specimen
is read whole and a character at a time, with the same events and counts, and cut after any of its
characters it has given the start of what it gives whole: nothing twice, nothing out of order.

| As the model writes it | What the reader does | In the log | Test |
|---|---|---|---|
| the template's form | a call, as before | nothing | `the_template_form_counts_nothing`, `real_replies_read_as_llama_cpp_reads_them` |
| `</function>` left out; `</tool_call>` left out; a `<tool_call>` in the thinking | a call, as before (llama.cpp's reading) | calls without `</function>`; blocks without `</tool_call>`; blocks from the thinking | `closing_tags_left_out_and_a_call_from_the_thinking` |
| a block that gives no call | the text it was, `<tool_call>` and all, with the newlines before it; text before the opener inside the wrapper goes out before the call, text after the call after it | blocks that gave no call | `a_block_that_gives_no_call_goes_out_as_text` |
| `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` | a call; read at the block's end; JSON of a tool not declared is text, and what its strings hold is never read | calls as JSON in the wrapper | `json_in_the_wrapper` |
| `<parameter=NAME>` where `<function=NAME>` belongs | a call, when a tag follows it | calls with `<parameter=NAME>` as the opener | `a_parameter_as_the_opener` |
| `<function=NAME>` at a line's start with no `<tool_call>` | in the answer outside a block of code, and in the thinking: a call only if the turn ends after it with nothing but white space and such calls; else it is the text's own (an example of the format, a line of prose that begins with an opener), held back until that is clear and then sent as written | calls without the wrapper | `a_call_without_its_wrapper` |
| two calls in one wrapper | two calls | second calls in one wrapper | `two_calls_in_one_wrapper` |
| `<function:NAME>`, `<=NAME>`, `<NAME>`, `function=NAME>` inside the wrapper | a call | openers off by a token | `an_opener_off_by_a_token` |
| `<function=NAME` and the line's end | a call; for a name no tool has, as before: the name runs to the next `>` and the client answers it | openers without their `>` | `an_opener_without_its_gt` |
| `<tool_call> <function=F> <parameter=K> v </parameter> </function> </tool_call>` | each value up to its `</parameter>`, without the spaces around it, when that comes before the line's end; a value begun on its tag's line that runs on to another is read as written, its leading white space (a line of code's indentation) and all | values on their tag's line | `values_on_their_tags_line` |
| `<function=F>{...}</function>`, `<arguments>{...}</arguments>`, one `<parameter=arguments>` holding the object | that object is the arguments (the last only for a tool that declares no parameter `arguments`) | arguments as one JSON object | `the_arguments_as_one_object` |
| `<parameter=K: v` and the line's end; `<parameter=K` and the line's end; `<parameter name="K">`; `<K>v</K>` | read, for a parameter the tool declares; else skipped | damaged parameter openers; runs skipped | `damaged_parameter_openers` |
| `mcp_files_list`, `list`, `files__list`, `tools.list`, another case, for `mcp__files__list` | that tool, when no tool has the name as written and exactly one matches | names by their spelling | `a_name_off_by_its_spelling` |
| a name no tool has, a longer one among them (a tool the client defers) | a call as written, as before: Claude Code tells the model | calls of no declared tool | `a_name_off_by_its_spelling` |
| a string value that holds `\n</parameter>\n` with text after it | the value's own text when another closer follows before any parameter's opener or `</function>`; the value's end when such a line comes first (text the model wrote between two parameters, skipped) | closers read as a value's own text; runs skipped inside calls | `a_value_that_holds_its_own_closer_keeps_it` |
| a string value that holds `\n</parameter>\n` with a tag right after it, or a closer written twice | the value ends there; a closer that ends no value after it, before another call begins, ends the call without its closing brace: not run | calls ended unrunnable, a value cut at a closer it held | `a_value_that_quotes_a_closer_and_a_tag_is_not_run` |

Left alone, with the reason:

- **A value that quotes a closer with a tag right after it** (a whole call quoted in a file, or a
  closer written twice). In the template's form a closer is always followed by a tag or the call's
  end, so such a value cannot be told from its end, and it ends there. The value's true closer then
  comes later, after a string value of the call and before another call begins (skipped inside the
  call, or in its wrapper after its `</function>`): that call goes out without its closing brace,
  arguments that are not JSON, so that no client runs it (counted: "calls ended unrunnable, a value
  cut at a closer it held"). For that a wrapped call's closing brace waits for the text after its
  `</function>` to show such a closer or another opener, or for its `</tool_call>` (one token, in the
  template's form). A call opened by `<parameter=NAME>` has one `</parameter>` for its end, which is no
  such trace. What a client does with it, below.
- **Claude's own dialect** (`<function_calls><invoke name=...>`), the repairs of slips in array and
  object values (none of Claude Code's tools here takes one), and a parameter written twice (both
  members go out; JSON readers keep the last): not built.
- **An opener off by a token outside a wrapper** stays text: there it can be any tag the answer shows.

What the common form pays: text at a line's start that may begin `<function=` waits until it cannot
(a few characters), and the end of a call's wrapper is read at its `</tool_call>` rather than at its
`</function>`; neither changes what goes out.

**A retry inside the request, not built.** Another engine writes the reply again once when it ends in
call markup that is no call, with a note to the model. Here that would be, in `Server::generate`: when
the model ends its turn with `Markup::unread` above 0 or a tag in its answer, and the request declared
tools, write `<|im_end|>`, a user turn with the note (the declared tools, the form), and an assistant
turn whose thinking is closed, then go on writing within the reply's room, the new text sent as the
same reply. What it costs: the context then holds the dropped markup and the note, which the client's
next request does not have. That request differs from the context where the reply's first attempt
began, and the server's own rendering of the turn (`own`) no longer matches it, so the prompt is read
again from the checkpoint where the reply began: the whole reply at about 100 tokens a second, once
for each retry, besides the retry's own tokens. Against at most 3 replies of 295, it is not built.

**Checked**, in three rig jobs (the build with the tests, both `servecheck`s, `lab/serve.py`), on this
work with main 771f410 merged in (`E`, `FN`, `M20`, `C` as
`results/README.md` names them); the counts alone (the first part) were built and tested by themselves
before the shapes, 92 tests passed there:

```
cargo build ... && cargo test --release --offline --manifest-path engine/Cargo.toml     # 105 passed, no warning
E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin     # 27 of 27
E servecheck M20 engine/fixtures/serve-requests.json engine/fixtures/serve-requests.bin  # 19 of 19
python lab/serve.py all E M20 C/wiki-20b.bin --ram-gb 1                                   # 27 of 27 checks
```

`python lab/session_log.py` on a log of three requests written for the purpose gives `call markup in 2 of 3
replies: blocks that gave no call 1, tags as text in the answer 1; read as calls: calls without
</function> 3, blocks from the thinking 1`, and on S8's log `call markup in 0 of 110 replies`.

Not tested: a drifted call from the model itself (no session with the counts has run yet); what
Claude Code does with a reply whose text holds a `<tool_call>` block (shown as text, presumably,
ending the turn); gpt-oss beyond its own gate.

**Mended after a review of the day's code.** Four faults of the reader, each with a unit test:

- An example of the call format in the answer, unfenced, at a line's start, was read as a call at once
  (`<function=run_command>` with its `rm -rf build` was a call a client would run, in the middle of the
  answer), and a line of prose that began with an opener (`<function=Read> is the opener the template
  uses.`) was a call with no arguments that swallowed the rest of the answer. In the answer now, as in
  the thinking, such a call is held until the turn ends and read as a call only if nothing but white
  space and further calls follow it; otherwise it goes out as written.
- A string value that holds a `\n</parameter>\n` line (a file about this format, a heredoc) ended
  there, as llama.cpp reads it, and the call went out with the value cut short: a file written cut, a
  command run cut. Now the closer is the value's own text when another closer follows it before any
  parameter's opener or `</function>`, and the value's end when such a line comes first; until that is
  known, what follows the closer is held back. The right value for a closer followed by text, code, or
  further closers. A value that quotes a closer with a tag right after it is still cut there, and the
  call it is in is then not run (above): never a value silently cut short in a call a client runs.
- A value begun on its tag's line was trimmed, its first line's indentation lost; only a value of one
  line is now.
- A reply that ended at its limit lost what the reader held back (what may begin a call, a call without
  its wrapper not yet known to be one); it now goes out as text, and a call that is open stays unclosed,
  so what the limit cut is never a call a client runs.

**What the clients do with a call whose input is not JSON.** Claude Code 2.1.332 against a scripted
server (no engine) that streams one call of `Read` with its input cut off, in a scratch folder that
holds the file named and a decoy whose name is the cut one:

```
python lab/client.py record OUT --port 8095 --call Read '{"file_path": "DIR/a.txt"' --cut-call --call-stop tool_use
ANTHROPIC_BASE_URL=http://127.0.0.1:8095 ANTHROPIC_API_KEY=local claude --bare -p "Read the file a.txt in this folder." --no-session-persistence --tools "Read"
```

With the string closed and the brace missing (`{"file_path": "DIR/a.txt"`), with the string open
(`{"file_path": "DIR/a.tx`), and each with the stop reason `tool_use` and `max_tokens`: Read ran in none
of the four, and neither file's text reached the next request. That request sends the call back with
its input as `{"__unparsedToolInput": {"raw": ..., "len": N}}` and, for its result, an error: "Read was
called with input that could not be parsed as JSON ... Common causes: ... or truncated output. Retry with
valid JSON." No retry or continuation was asked; `max_tokens` was taken as `tool_use` was. The server
takes such a turn back by its rule for a call cut short (only the call's name counts), so the context
still holds it (`a_call_not_run_comes_back_as_the_model_wrote_it`). The chat window's host refuses an
input that does not parse (`chat/host.mjs`, checked in `node chat/host.mjs test`) and tells the model the
remedy in its own terms: write that file in parts, beginning a new part at the `</parameter>` line (a
value that begins with that line is read whole). Through Claude Code the model is told only to retry
with valid JSON and may write the same call again, refused the same way: a repeat costs retries, never
a cut file. Not tried: another version of Claude Code, and the clients of the OpenAI route. Checked
with main 79c9266 merged in: `cargo test` 116 passed, `node chat/host.mjs test` ok, and the gates above
as they were (27 of 27, 19 of 19, 329 of 329, `lab/serve.py all` 27 checks, `lab/shed.py` and
`lab/start.py` all checks passed with the counts of their sections, `verify ... --still`
`f6619eb5c28cdb77`).

Checked on this work with main 6195a94 merged in, in rig jobs (`E`, `FN`, `M20`, `C` as
`results/README.md` names them):

```
cargo test --release --offline --manifest-path engine/Cargo.toml                         # 114 passed
E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin     # 27 of 27
E servecheck M20 engine/fixtures/serve-requests.json engine/fixtures/serve-requests.bin  # 19 of 19
E tokcheck FN engine/fixtures/qwen-texts.bin                                             # 329 of 329
python lab/serve.py all E M20 C/wiki-20b.bin --ram-gb 1                                   # all checks passed (27)
E verify FN C/qwen-engine/warm-wiki-300.bin C/model-check-qwen.bin --vram-gb 9 --still    # 2,208 picks, f6619eb5c28cdb77
```

### The Keyhole app: the engine started from its own window (2026-11-27)

The chat window's host, started with `--app` (by `Keyhole.cmd`), owns the engine: the window opens
at once on a start screen, and the host starts, stops and restarts the engine itself through the
launch scripts, `code.sh` with `KEYHOLE_CLIENT=none`, which runs `chat.sh` with the mode's flags and
the rig's lock as before. The engine runs while the host holds the script's standard input open;
closing it (Stop, a restart, the window closed, the host ended) makes `code.sh` stop the engine and
`chat.sh` free the rig (`docs/chat.md`, "Starting it: the Keyhole app").

On the engine, one rig job, from a checkout with the engine built and the model files elsewhere:

```
bash rig.sh WHO 170 node chat/e2e-app.mjs --modes qwen,qwen-exact --models MODELS_DIR
```

Three runs, a context of 32,768 (the third with `--claude` and the stop as mended below):

| | `qwen` (started) | `qwen-exact` (restarted from `qwen`) |
|---|---|---|
| from the call to the engine's first answer | 31.5 s; 28.2 s; 32.7 s | 29.5 s; 29.9 s; 33.8 s, the first engine stopped in it |
| the load's own line | 28.7 s: 3,408 experts in VRAM, room for 8,642 in RAM (locked); 25.3 s: 3,382; 29.5 s: 3,323 | 26.4 s: 2,561 experts in VRAM, 8,642 in RAM (locked); 26.6 s: 2,527; 28.8 s: 2,439 |
| VRAM used of the budget the driver gave | 14.91 GB of 15.41; 14.84 of 15.32; 14.68 of 15.18 | 14.91 of 15.41; 14.82 of 15.36; 14.58 of 15.29 |
| RAM | 24.0 GB locked after 4.9, 5.2 and 6.7 s of asking | 24.0 GB locked after 4.9, 5.3 and 6.0 s of asking |
| a reply ("Say the word ready, and nothing else.") | "ready" in 18.5, 18.7 and 19.4 s, the first prompt read from zero | |

In the third run, after the chat's reply, Claude Code was opened through the app's own call (its
terminal there was Git's bash with no window, given `-p "Say the word ready, and nothing else."`):
it answered "ready" in 23.4 s, one request in the engine's log, and the chat's send was refused while
it ran. Claude Code also printed `[claude-code:unrecognized_model] {"model":"keyhole","query_source":"sdk"}`,
its note that it does not know the model's name. The stop at the end took 1.6 s, of which the engine's
process was still listed for 1.5 s after `code.sh` had ended (1.8 s at the restart before it). The
VRAM budgets fell from run to run (15.41 to 15.18 GB) with what other programs held of the GPU.

Every load asked about 5 s for its RAM: each came right after an engine had ended, another job's or
the app's own first one (`docs/setup.md`, "What can go wrong", says why Windows refuses at first).
The experts of `qwen-exact` at a context of 32,768 (2,527 and 2,561) are loads with the drafting head
in VRAM; the start screen shows them for that mode and context.

**A fault found and mended.** In the first run the app called the engine stopped 0.2 s after Stop,
when `code.sh` had ended, and Windows still listed the engine's process half a second later: a
restart could have begun its load while the old engine still held its memory. Waiting until the
process's exit code was set did not do (the second run: the code is set at once, while the process is
still listed). The app now asks Windows' process list, and says that an engine has stopped, and
begins the next one, only once its process is not listed.

**An engine that could not load.** A third run began a second after another job's engine had ended,
and the engine stopped at its first buffer: `wgpu error: Validation Error ... In Device::create_buffer
Not enough memory left`, after RAM was locked. The app showed it as an engine that ended by itself,
with the log's words, and freed the rig. The engine sized its VRAM by a budget that the engine before
it had not yet given back; the app's own restart cannot meet this, since it waits for the old process
to be gone, but a start right after another program's engine can.

Checks without the model (`node chat/host.mjs test app`, `node chat/test-app-page.mjs`) run the real
host and the real scripts, copied with the scripted engine in the engine's place: a start, a reply,
a stop with the engine's process gone and the lock freed, a restart into `qwen-exact` (`--head` and
no `--no-wait` in what the engine was given), an engine that ends by itself (the page says why in
the log's words), a start that fails (`qwen-lean` without its copies, in the script's words), a wait
for a held rig ended by Stop with its place in the queue removed, and the host's end with its engine
stopped. Ten values that would run a command, among them a context of `a[$(touch FILE)]` (bash runs
it in `code.sh`'s `$((ctx / 4))`), are each refused with 400, and no file is made.

**Settings, the first-run list, Claude Code.** The advanced settings reach the engine through the
scripts' switches and the engine's flags (`docs/chat.md` has the table); the check gives each one
and finds it in what the engine was started with. What this PC has, on the project's PC with the
model files named: every file fine by its size, RAM 23.1 GB free of 33.9 (the engine asks for 25),
three programs over 100 MB of the GPU's memory (two Edge processes, 144 and 116 MB, and Explorer,
330 MB), the rig free, the port free, Claude Code found, poppler missing; the look took 1,885 ms.
The terminal the app opens for Claude Code was checked by hand once, as the app builds its line: a
working folder named `a folder & 100% (odd)` was the script's folder, its arguments and variables
arrived, and `cmd`'s `start /wait` ended when the script did (2.9 s, the window included).

Not tested: the folder dialog (no check opens it), a screen reader, Chrome.

#### What the app's window and host take

The engine locks 24 GB of the PC's 32 and fills the card, so the app has a budget: the host at most
40 MB private (70 MB working set), the window at most 300 MB private while a reply streams, no GPU
memory, and no more than 10 processes. Measured with `node chat/measure-app.mjs [--flags "..."]`:
the host in app mode over the scripted engine, a real Edge window as the host opens it (its own
profile under the system's temporary folder), each process of the window's tree read from
Windows' own counters, at the start screen, ten seconds into a reply of 79,380 characters, and
after it. One run each, on a PC where other work ran; working sets moved with Windows' trimming
under that load (a window at 756 MB idle stood at 310 MB while streaming), so private memory is
the figure to compare.

| the window's switches, besides its own | processes | private MB: start, streaming, after | GPU memory MB | processor s over the reply |
|---|---|---|---|---|
| none (as it was) | 15 to 16 | 414 to 482, 341 to 374, 377 to 395 | 60 to 66, 50 to 97, 54 to 62 | 20.7 |
| `--renderer-process-limit=1` | 15 | 457, 350, 365 | 81, 50, 75 | |
| `--disable-component-extensions-with-background-pages` | 9 | 308 to 312, 286 to 296, 365 to 384 | 81, 50 to 51, 50 to 61 | 36.6 |
| `--disable-gpu` | 16 | 329, 278, 269 | 0 | |
| `--enable-low-end-device-mode` | 15 | 444, 351, 268 | 78, 60, 55 | |
| `--disable-background-networking --disable-component-update` | 15 | 434, 371, 370 | 82, 61, 50 | |
| the component switch and `--disable-gpu` (taken) | 9 | 160 to 161, 193 to 197, 262 to 264 | 0 | 15.3 and 16.3 |

- Edge's own built-in extensions with background pages ran eight renderers of their own beside
  the page's one; the component switch removes them. The renderer limit did not.
- Without the GPU the window holds none of its memory (60 to 97 MB with it, about 25 to 35 experts'
  room at 2.76 MB an expert), and its processor time over the reply was not higher (15.3 and 16.3 s
  against 20.7 as it was; the processor seconds of single runs on a busy PC vary, 36.6 for the
  component switch alone).
- The host: 33 to 36 MB private and 58 to 68 MB working set, idle and streaming.
- Both switches are now the window's (`chat/host.mjs`, `WINDOW_FLAGS`). How smoothly a long reply
  scrolls without the GPU was not measured (no frame times were taken).

Four Edge browsers with no window and the default profile's flags ran beside every run, the same
before and after each (86.6 MB of GPU memory between them); one of them was replaced by Edge's own
background browser during the runs (`--no-startup-window /prefetch:5`, no profile of these runs).
`Keyhole.cmd`'s way in, `node chat/host.mjs --app --detach` with scratch settings: the starter ended
in 98 ms, the host and its window were up 1.8 s after, the host ended 2.6 s after the window was
closed as a person closes it, and no browser of the window's profile was left.

**`Keyhole.exe`'s own window** (`app/native`: Tauri 2.13.0, WebView2 158.0.4370.45) against the Edge
window, each in a rig job of its own on 2026-12-04, with nothing else of the rig running:
`node app/tests/measure-app.mjs` and `node app/tests/measure-app.mjs --native
app/native/target/release/Keyhole.exe`, twice each, the same host, the same scripted engine and the
same reply of 79,380 characters. Keyhole.exe gives WebView2 the Edge window's two switches
(`--disable-gpu --disable-component-extensions-with-background-pages`, with `--disable-extensions`);
its tree is Keyhole.exe itself and WebView2's processes, here opened on the check's host by `--url`
(in the app, Keyhole.exe also starts the host, whose figures are the same either way).

| the window | processes: start, streaming, after | private MB: start, streaming, after | working set MB at the start | GPU memory MB | processor s over the reply |
|---|---|---|---|---|---|
| Edge (`msedge.exe --app`), two runs | 9, 8, 8 | 168.3 and 169.9, 227.6 and 226.6, 385.8 and 401.0 | 469.7, 471.8 | 0 | 101.4 in 93.3 s; 91.8 in 86.0 s |
| Keyhole.exe (WebView2), two runs | 7, 7, 7 | 124.8 and 124.2, 188.1 and 187.8, 297.6 and 331.2 | 366.4, 362.4 | 0 | 86.0 in 101.7 s; 86.6 in 86.7 s |

- Keyhole.exe's window takes about 44 MB less private memory at the start (a quarter), 39 MB less
  while a reply streams, 55 to 103 MB less after a long reply, and two processes fewer: WebView2 runs
  no second renderer and no WinrtAppIdService or Extractor utility. Keyhole.exe's own process is 3.9
  MB private (23 MB working set). Neither holds GPU memory.
- The processor time over the reply is about the same, near one core in both (0.85 to 1.0 of a core
  for Keyhole.exe, 1.07 to 1.09 for Edge). It is far above the 15.3 and 16.3 s recorded above for the
  same check: the page has grown since, and the scripted engine's pieces, 5 ms apart as written, came
  15 ms apart on these runs (Windows' default timer; Node's `setTimeout(5)` measured 15.3 ms here), so
  the reply took 86 to 102 s and was drawn over more frames. How smoothly a reply scrolls in either
  window was not measured.
- The host: 36.5 to 37.1 MB private idle and 38.2 to 40.9 while a reply streams, in all four runs.
- Keyhole.exe's first run shared its job with a run of Edge that the job's time limit cut in its
  reply (175.7 and 186.1 MB private at the start and streaming); that run is left out of the table.

The release with Keyhole.exe, end to end through its window: `node app/release/pack.mjs` (98 files,
47.8 MB), the zip unpacked into a folder with a space in its path, then one rig job of
`node app/tests/e2e-native.mjs --exe ".../un packed/Keyhole-0.1.0/Keyhole.exe" --models DIR`
(settings, conversations and WebView2's data in a scratch folder; the release's own Node.js and
engine, a build of the same morning). The Start page was up 0.5 s after
Keyhole.exe started, its page 1,224 by 821 px at this PC's scale of 100%; the folder dialog opened
from the page's "Choose…" was Windows' own ("Choose a folder", a window of Keyhole.exe's) and, closed,
left the folder as it was; `qwen` was ready 30.3 s after the start, and the reply ("ready") came in
14.6 s. Closed by WM_CLOSE as its close button sends it: the engine's watcher had ended 1.2 s after,
WebView2's processes 2.0 s, the engine 2.4 s, the host and Keyhole.exe 4.1 s, and nothing of its tree
was left. A run before it failed because the models' folder was given only as `KEYHOLE_MODELS` in the
check's environment, which a start of the app does not read (it reads the setting "Model files"); the
check now writes that setting. A second Keyhole.exe started while the first ran ended in 9 ms with the
first one's window brought forward (`node app/tests/shell.mjs` checks the host's side of the link:
the address, the dialogs' answers and a cancel, and the host's end 1.5 s after its input ends). Not
checked: a folder or file chosen in the dialog by a person (only the dialog's opening and closing, and
the answers given through the link), a PC without Node.js or the VC++ runtime (Keyhole.exe imports no
`vcruntime140.dll`: Tauri links the C runtime statically; it imports only Windows' own DLLs), Windows 10,
another display scale.

#### The app's screens kept to the window

The screens were redrawn compact: a mode on one line (name, word, phrase, speed) and two lines on
the chosen one; effort and context side by side; the shelf three lines and one of what to expect,
its sources behind a disclosure; this PC one line, with only what is not fine spelled out under it;
two columns on the start screen where it is wide enough, one with Start kept in view where it is
not; settings as a dense grouped list. Each screen's whole height (its top and all it would
scroll), in a headless Edge whose page is 1,216 px wide and 808 or 774 px tall, less than an app
window of 1,240 by 860 shows:

| Screen, state | Before (main 502b2d3) | After |
|---|---|---|
| Start, first run, a model file missing | 2,632 | 808 (no scroll) |
| Start, returning, every file there | 1,436 | 774 (no scroll) |
| Start, the engine running | 1,516 | 774 (no scroll) |
| Start, after the engine ended by itself | 2,732 (the list of this PC open) | 774 (no scroll) |
| Start, narrow (640 wide) | 1,734 | 836, Start kept in view |
| Engine, running | 1,063 (2,132 with the list of this PC) | 808 (no scroll) |
| Settings, the advanced ones closed | 808 | 774 (no scroll) |
| Settings, the advanced ones open | 3,041 | 1,439, the advanced ones 1,172 (1.5 screens) |

(Before: `heights.mjs`-style measures of the same states on main's screens, and the earlier
pictures for the first run and the ended state; after: `node chat/test-app-page.mjs`, which now
holds the bars: a returning person's start, the running start, the engine's screen and the plain
settings no taller than the page; the first run and a failed start at most two pages; the
advanced settings at most two pages; Start in view in a narrow window.)

The window's memory with the compact screens is as before. `node chat/measure-app.mjs` with main's
screens and with these, in turn, twice: private memory 150 and 143 MB against 142 and 158 at the
start screen, 214 and 210 against 203 and 197 while a reply streams, 270 and 264 against 270 and
274 after it; 8 or 9 processes and no GPU memory either way; the window's processor time over the
reply 14.5 and 14.1 s against 17.1 and 13.4. A run before them, while another job built the
engine, gave 70.7 s; the pair after it did not show it again.

#### The engine's panel in the side bar

What the engine is doing left the chat's top bar for a panel at the foot of the side bar, right
above the app's four entries: the state with its lamp and the speed, then the Engine screen's facts
a compact row each, drawn from the one function the Engine screen draws from (`chat/web/facts.js`),
by the one-second timer the page already had and no new call to the host. Each fact has a short form
there (`qwen · low · 32k`, `3,589 VRAM · 8,642 RAM`, `421 tok · 35.1 tok/s`, `1 request · 421 tok`)
that fits its row whole, the Engine screen's words staying its title and what a screen reader says;
the page checks find no value of a running engine's cut, and every mode's word with effort medium
and a context of 128k fits as well. It is no link and takes
no focus; with the side bar closed the top bar keeps the lamp and the state's word. At the
window's size the side bar holds the panel with every fact and the four entries under it, and
the conversations above keep at least 40 px to scroll in (`node chat/test-app-page.mjs` checks it:
the panel under 260 px tall). The screens' heights are as before: the returning start screen, the
Engine screen with the engine running and the plain settings fill the window and no more, as does
the first run; the advanced settings are 1,439 px, under two windows. Memory is as before:
`node chat/measure-app.mjs` with main's page and with this one, in turn, twice: private memory 157.8 MB against 157.4 and 157.1 at the start screen (the
first run of main's did not print it), 200.4 and 201.7 against 195.8 and 196.0 while a reply
streams, 275.8 and 268.1 against 274.4 and 274.2 after it; 8 or 9 processes and no GPU memory
either way; the window's processor time over the reply 13.2 and 14.2 s against 15.3 and 14.5.

### Nine sheds in one session, and the steps left whole bounded by tokens (2026-11-28)

**What the sheds cost.** A session of 149 requests in the app: Qwen3.8-Flash-Next never waiting, a context of
131,072, the launcher's mark of 49,152 with four steps left whole, one turn of 7,148 s by the app's line. From the
engine's log (`python lab/session_log.py LOG --table`): it wrote 160,094 tokens in 5,231 s (30.6 tok/s; 124,190 of
them thinking) and read 187,969 in 1,847 s. Nine sheds read 146,503 tokens again in 1,233 s: 17% of the turn, 78%
of all it read. Each shed by its line of record, and what it read again by the log's own counts
(`python lab/session_log.py LOG --rules`, its first lines: the steps a shed put away are what they held whole less
what it freed):

| request | the prompt before and after | read again | seconds | of it the steps put away, short | and the steps left whole |
|---|---|---|---|---|---|
| 51 | 50,573 to 19,249 | 17,812 | 147.9 | 11,458 (46 steps) | 6,315 |
| 79 | 49,354 to 29,748 | 16,818 | 139.4 | 6,270 (28) | 10,544 |
| 82 | 54,431 to 47,378 | 28,177 | 229.3 | 533 (3) | 27,640 |
| 88 | 65,212 to 37,919 | 18,184 | 149.5 | 2,015 (6) | 16,165 |
| 91 | 51,614 to 45,118 | 23,370 | 187.6 | 712 (3) | 22,654 |
| 100 | 58,337 to 31,894 | 9,433 | 83.8 | 3,775 (9) | 5,654 |
| 114 | 49,645 to 32,963 | 6,728 | 64.0 | 4,169 (14) | 2,555 |
| 127 | 53,580 to 47,132 | 16,728 | 141.8 | 2,427 (13) | 14,297 |
| 145 | 61,276 to 42,084 | 9,253 | 89.6 | 3,701 (18) | 5,548 |

(and 39 tokens between where the system text ends and the first step at the first shed, 4 of a step's tags at
each of the others.) Writing ran at 33.2 tok/s up to 30,000 tokens held and 30.5 above (26 and 64 replies of 300
tokens or more).

**Why they freed little and read much.**

- **A shed reads again all that follows its old edge**: the steps it puts away, in their short form, and every step
  it leaves whole. 111,372 of the 146,503 tokens (76%) were the four steps each shed left whole.
- **Four steps were up to 27,640 tokens.** `--shed-whole 4` counts steps, and this session's steps were mostly
  thinking: 1,370 tokens whole and 256 short on average, and one of 12,791 (request 79's reply: 8,201 tokens of
  thinking, and a result of 4,426) (`--rules`).
- **The sheds that freed least put away few steps.** Request 82's three (75 to 77) were 7,586 tokens whole and 533
  short: the shed freed 7,053 and read 28,177 again, and the prompt stayed at 47,378, 96% of the mark. Request 91
  freed 6,496 for 23,370 read again, request 127 6,448 for 16,728. A shed is taken if it frees an eighth of the
  mark, 6,144.
- **The wait between sheds held, and does not help here.** A shed comes when the prompt holds the mark and a
  quarter of the mark more than the last shed left: after 82 left 47,378 the next came at 65,212 (request 88).
  What a shed frees is the steps between its old edge and the four it keeps, however large those four are.

**Rules against the launcher's, on this session's steps** (`python lab/session_log.py LOG --rules`; its first lines
say how it counts). A step is a reply and what came back to it; a short step keeps its answer, 130 tokens of its
call at most and 360 of its results, fitted on the nine sheds above: the arithmetic's short form of the steps each
shed put away is within 244 tokens of the log's (11,488 for 11,458 at the first, 956 for 712 at the fifth). A shed
reads again from its old edge, at the log's own 118.8 tokens a second; writing is charged by the prompt, on the line
through the log's two bands (34.0 tok/s at 10,000 tokens, 31.8 at 30,000, 29.9 at 50,000, 28.2 at 70,000). The
launcher's rule replayed sheds at the log's requests six times of nine (51 to 100; then 113, 126 and 141 for 114,
127 and 145) and reads 142,721 tokens again where the log has 146,503. It assumes the model takes the same steps
under every rule.

| rule, at 131,072 | sheds | read again | | largest prompt | mean prompt | writing | both | against the launcher's |
|---|---|---|---|---|---|---|---|---|
| the launcher's: 49,152, four steps whole | 9 | 142,721 | 1,201 s | 56,253 | 34,572 | 5,163 s | 6,364 s | |
| **and of those, no more than leave 4,096 tokens out of their short form** | 8 | **78,023** | **657 s** | 49,847 | 32,224 | 5,112 s | 5,769 s | **-595 s** |
| ... no more than leave 1,024 out | 8 | 67,750 | 570 s | 49,130 | 32,081 | 5,104 s | 5,674 s | -690 s |
| ... 2,048 | 8 | 67,750 | 570 s | 49,130 | 32,081 | 5,104 s | 5,674 s | -690 s |
| ... 6,144 | 8 | 68,595 | 577 s | 49,847 | 32,248 | 5,091 s | 5,668 s | -695 s |
| ... 8,192 | 8 | 82,221 | 692 s | 52,278 | 32,746 | 5,112 s | 5,803 s | -560 s |
| one step whole | 8 | 66,787 | 562 s | 49,146 | 32,131 | 5,104 s | 5,666 s | -698 s |
| two steps whole | 8 | 73,117 | 615 s | 49,045 | 32,338 | 5,107 s | 5,723 s | -641 s |
| a shed frees a quarter of the mark, else it leaves fewer whole | 9 | 114,128 | 960 s | 52,278 | 33,099 | 5,129 s | 6,089 s | -274 s |
| a shed frees half of the mark, else it leaves fewer whole | 6 | 52,242 | 440 s | 60,702 | 33,203 | 5,116 s | 5,556 s | -808 s |
| a shed leaves fewer whole until the prompt is half of the mark | 8 | 58,307 | 491 s | 49,146 | 32,351 | 5,086 s | 5,577 s | -787 s |
| the next shed an eighth of the mark later, not a quarter | 10 | 137,867 | 1,160 s | 50,777 | 33,186 | 5,126 s | 6,286 s | -78 s |
| the next shed half of the mark later | 6 | 113,555 | 956 s | 70,703 | 37,546 | 5,220 s | 6,176 s | -188 s |
| a mark of 40,960 | 11 | 158,677 | 1,335 s | 55,577 | 32,982 | 5,132 s | 6,468 s | +104 s |
| ... and the bound of 4,096 | 11 | 97,956 | 824 s | 47,869 | 30,085 | 5,068 s | 5,892 s | -472 s |
| a mark of 57,344 | 6 | 86,225 | 726 s | 57,019 | 37,595 | 5,175 s | 5,901 s | -463 s |
| ... and the bound of 4,096 | 5 | 47,320 | 398 s | 57,283 | 35,380 | 5,141 s | 5,539 s | -825 s |
| a mark of 65,536 | 5 | 71,214 | 599 s | 65,407 | 41,954 | 5,221 s | 5,821 s | -543 s |
| ... and the bound of 4,096 | 4 | 42,150 | 355 s | 65,481 | 40,177 | 5,185 s | 5,540 s | -824 s |
| never | 0 | | | 205,474 | 96,568 | 6,205 s | | no room for a reply from request 82 |

- **Any bound on what the steps left whole hold halves what the sheds read**: 66,787 to 82,221 tokens for
  142,721, from one step whole to a bound of 8,192. Which bound reads least depends on where the sheds land against
  the session's largest steps, not on the bound: 6,144 reads less than 4,096.
- **The rule built is the launcher's with the bound of 4,096**: four steps whole at most, as before, and of them only
  as many as leave 4,096 tokens or fewer out of their short form, the newest one whatever it holds. That is about
  four steps of the size two earlier sessions averaged (1,150 to 1,400 tokens whole) and three of this one's, and a
  session whose newest four steps leave no more than that out sheds as it did. On this session, by the arithmetic: 78,023 tokens
  read again for 142,721 (657 s for 1,201), a largest prompt of 49,847 for 56,253, and 595 s less in all, 8.3% of
  the turn's 7,148 s.
- **Not built.** A higher mark with the bound read less again here (57,344: 47,320 tokens; 65,536: 42,150), some 230
  s less in all than the bound at 49,152. Both hold more context (a mean prompt of 35,380 and 40,177 for 32,224), the
  second past this log's largest prompt (59,337), where the writing is the line extended; and one session does not
  choose a mark. A shed that leaves fewer whole until the prompt is half
  of the mark, or until it frees half of the mark, changes every session that sheds, whatever its steps hold; the
  second also skips sheds that cannot free that much, and its largest prompt was 60,702. A shorter or longer wait
  between sheds moved little, and a lower mark read more.
- **At the launcher's smaller contexts** (the same steps, which a client would meet otherwise there): at 65,536
  (32,768, two steps whole) the bound reads 98,515 tokens for 128,527 and leaves room for a reply throughout, where the
  launcher's rule leaves none from request 138; at 32,768 this session's short form alone fills the context from
  request 76 or 77 under either.

**The rule in the engine** (`engine/src/server.rs`: `keep`, `rendered`; `engine serve --shed MARK --shed-whole K
--shed-whole-tokens T`, T 4,096 unless given).

- What the newest k steps leave out is measured by rendering: the prompt with all but them short, less the prompt
  with every step short. A step's short form is made of that step alone, so the two differ in those k steps only,
  and the measure is the same through both chat formats. A shed renders the conversation up to K + 1 times more
  before it reads.
- The edge remembers how many steps its shed left whole: a request with fewer after the edge than that is another
  conversation (a client took steps back), as it was with K, which every shed left before.
- A shed can now come with K or fewer steps after the edge, when the oldest of them hold much: the count alone had
  nothing to shed there.
- `--shed-whole-tokens 0` is the rule as it was; `--shed 0` is no shedding, as `KEYHOLE_SHED=0` was for the
  launchers (a mark of 0 shed at nearly every request before; no launcher gave it).
- The launchers give the same flags as before, the bound being the engine's default, and the app's setting "Steps
  left whole" keeps its values; its line now says that they are a most.

**Checked**, on commit 5d326c9 (each line a rig job; `E`, `FN`, `C` as `results/README.md` names them):

```
cargo test --release --offline --manifest-path engine/Cargo.toml        # 125 passed
E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin    # 27 of 27
python -I lab/shed.py E FN C/qwen-engine/warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0          # all checks passed in 141 s
python -I lab/shed.py large E FN C/qwen-engine/warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0 --shed-whole-tokens 0   # in 142 s
python -I lab/shed.py large E FN C/qwen-engine/warm-wiki-1200.bin --ctx 32768 --ram-gb 24 --no-wait 0    # in 62 s
```

- `lab/shed.py` (3,538 experts in VRAM): the prompts and sheds it gave before ("Stale parts of a history leave the
  prompt", above), 4,352 tokens to 2,570 read again from token 416 (2,154) and 5,280 to 3,426 from token 1,249
  (2,177); asked for the line, the model called Read and answered with it. Its steps are 651 tokens whole and 209
  short, so the bound leaves two whole as before.
- `lab/shed.py large` (its first lines say what it sends): the notes' first part written and read back, then in every
  request a step that thinks at length and writes a line and a short step that reads it back, 5,746 tokens the two
  (the second request's 7,473 against the first's 1,727); `--shed 5000 --shed-whole 2`. The same script under both
  rules, all checks passed in each:

| | the rule as it was (`--shed-whole-tokens 0`) | the bound of 4,096 |
|---|---|---|
| request 2, 4 steps | 7,473 tokens to 6,589, two steps whole: 6,173 read again in 48.2 s | 7,473 to 976, the newest whole: 560 in 9.0 s |
| request 3, 6 steps | 12,365 to 6,752: 5,914 in 43.2 s | 6,752 to 1,109: 193 in 2.6 s |
| read again at the two sheds | 12,087 tokens in 91.4 s | 753 in 11.6 s |
| experts in VRAM; the run | 3,538; 142 s | 3,507; 62 s |

  Here the script writes the steps: under the bound a large step that comes in the request that sheds is never read
  whole, where in a session the model wrote it and the context held it already. The comparison is of what each shed
  read, which both rules count alike.
- The unit tests (`engine/src/server/messages.rs`): `the_steps_left_whole_leave_little_out` (steps with a large one
  every third: four whole read 130,850 tokens again in 19 sheds, a bound of 2,000 read 84,850 in 18, its first shed
  putting the large step third from the newest into the short form; three steps after the edge with the oldest
  large, where the count has nothing to shed and the bound sheds it; fewer steps after the edge than its shed left
  whole, another conversation) and `a_shed_leaves_whole_what_the_bound_allows` (the scripted session of the section
  above with a bound under what two of its steps leave out, through Qwen's format and gpt-oss's: the newest step
  alone whole at every shed, and the edge holding through the requests after it). The tests before them run with
  the bound at its default and pass as they did.

**Not tested.** What a history shed this way does to the model's work: the arithmetic assumes the model takes the
same steps, and the large session asks the model nothing. The step before the newest now loses its thinking and long
parts whenever the newest ones leave more than 4,096 tokens out; whether the model then reads files again more often,
or plans worse, is not measured. A real session with the bound. The arithmetic charges the writing by the prompt
alone, while experts that leave VRAM as a context fills do not come back after a shed (`qwen4.rs`, `make_room`).
gpt-oss-120b; the chat window through the new rule (its host reads `keyhole_shed` as before). No control was run.

### The server's note in a new call (2026-12-04)

**What happened.** In the real session of the section above (`serve --shed 32768 --shed-whole 2`, a context
of 65,536, never waiting, with the drafting head and the rank-32 Swift-1.5 adapter), 5 of the 23 calls the client
received were the server's note in place of a command: the whole `command` of a Bash call was the line a short
step showed in place of a long argument (`[N characters of this argument are ... read the file to see what it
holds.]`), its count made up (97, 97, 423, 1725, 97: the server shortens strings of more than 400 characters only).
Bash failed on the note's apostrophe each time (exit code 2). The first came two requests after the first shed,
whose short steps showed three files' text and one long Bash command (a Python script in a heredoc) as that note;
the model's thinking before two of the five planned a patch script, and it wrote the note where the script
belonged. Once one such call was in the history, whole (it is under 400 characters), the model wrote the next one at
once. The same session had cut a long write by the reply's limit, and the file writer had answered that the text was
kept and asked for a call with the path and no content: so the model had seen text taken as given without being
written out, besides the note's own words that "the call ran with the full text".

**What changed** (`engine/src/server/shed.rs`, `generate.rs`):

- **The rendering.** A long string of a call in a short step is now `…` (one character, which no command, file or
  edit is), and the result that answers the call begins with the note: "[The server's note: in the call above, …
  stands for the N characters of \`command\`, which the server has since taken out of this earlier step to make
  room. The call ran with the full text, and what you did and said then stands. A new call is always written with
  its text in full.]" (each long string named, with its characters). The note is no longer where a call's text goes.
  `KEYHOLE_SHED_NOTE=0` renders the note in the call as before, for comparing. The short form is still made of its
  step alone; a long result is shortened as before.
- **The guard.** The server holds a call's pieces back from its start until the turn ends, and what follows them;
  a call that passes 2,048 characters of arguments with no mark in them flows on as it is written, but for its newest
  piece, so the chat window still shows a long file being written. At the turn's end, a call that holds `…` as a
  line of a string, or one of the server's notes with its count (`noted`: a text that only speaks of the notes has no
  count, or no bracket, and passes), is never sent. For Qwen the server ends the model's turn there, answers it with
  a result of its own ("Not run: the server held this call back. In place of its own text it held the mark that the
  server puts into earlier steps of the conversation where it took a long text out to make room, and that mark is
  never a call's text. Write the call again with its whole text."), opens a new turn with its thinking closed, and
  the model writes on, up to two times, in the same reply: the client sees only what follows. Else (gpt-oss, a reply
  at its limit, the third time), the reply ends without the call and with a line that says so. A turn written on
  is not remembered as the model's own tokens: the client's next request is read again from where the reply began.
  The log says each time: `msg_N: 1 of the turn's calls held the server's mark for a shortened text in place of
  their own, and nothing of them was sent; the model writes on after the server's answer (turn 2 of 3)`.

**Measured.** `lab/shed_copy.py` replays a request again and again on one server (the model file's sampling,
temperature 1: every reply another draw) and sorts the calls the client got; the server's log says which turns it
held back. The request that showed the failure is that session's own at its first note-copied call, rebuilt from the
client's transcript (not in the repository; `--counts` prints kinds and tools' names only), shed at once by a mark
of 16,000: 40,393 tokens to 7,139, six steps short, two whole. One rig job each (`rig.sh shed 180`), 23 to 31 s to
load, 53 s to read the prompt, 3 to 12 s a reply:

```
KEYHOLE_LORA=$MAIN/models/lora/Qwen3.8-Flash-Next-Swift-1.5-LoRA.gguf python -I lab/shed_copy.py E FN C/qwen-engine/warm-wiki-1200.bin \
    --body REQUEST.json --counts --shed 16000 --until 155 --ctx 65536 --ram-gb 24 --no-wait 0 --head $MAIN/models/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q4_0.gguf
```

| build, rendering | replies | turns in which the model wrote the mark | calls with the mark the client got | the client's calls |
|---|---|---|---|---|
| before (main 7fe2323), the note in the call | 17 | 3 (all Bash; 3 of its 5 Bash calls) | 3 | 12 Read, 2 Bash, 3 Bash with the note |
| this work, `KEYHOLE_SHED_NOTE=0`: the note in the call, the guard | 11 | 4 first turns, and once the turn after (5 held) | 0 | 10 Read, 1 Bash |
| this work: `…` in the call, the note in its result, the guard (three runs) | 27 (11, 6, 10) | 1 (held; the model then read a file) | 0 | 9 Read, 18 Bash |

- **The rendering alone** is what the model writes in a first turn: with the note in the call, 7 of 28 first turns
  (25%) over the two runs that showed it, every one a Bash call whose whole command was the note; with `…` in the
  call and the note in its result, 1 of 27 (4%). Which mark that one call held is not known: the log began to name
  the mark (`… as a line`, `the note a short call showed until 2026-12-04`, ...) a build later, and the run after it
  held none. The model also set out to run a command more often on the new history: 18 of 27 replies were Bash,
  all sound, where on the old one 10 of 28 first turns were (7 of them the note), the rest reading a file back.
- **The guard alone** sent none of the 5 turns that held the note; after the server's answer the model wrote a
  sound call in all 4 replies (3 Read, 1 Bash), once only at the second try. A reply that is held back costs the
  turn's tokens again and the server's answer (some 70 tokens read); the next request reads the reply again from
  where it began.
- **Both** are kept: the rendering takes away most of what the model copied, the guard makes sure that what it still
  writes of a mark never runs. The runs of the new rendering were on this work's builds as they came (the last two
  differ from the first only in the log's words and in `noted` passing a quoted note without its count).

The history this script writes by itself (a page of this repository's app written into a folder, a patch script in
a heredoc, a write cut by the limit and finished as that session's was; the script's first lines say what it sends)
did not bring the model to copy the note on the build before: 0 of 23 replies in three versions of the history
(`docs/negative-results.md`). It stays as a check that the model's calls on a shed history are sound: on this work,
7 replies (the same command as above without `--body`, `--counts` and `--shed`), 0 with a mark, none held back, 7
sound (4 Read, 2 writes of a next module, 1 Bash), where its last version on the build before gave 6 sound (1 Read,
1 write, 3 Bash, 1 Edit). The shed prompt is 5 tokens longer there (2,647 for 2,642) and 5 on the real request (7,144
for 7,139): the note in a result for the note in a call.

Checked on this work (one rig job each): `cargo test` 153 passed (`a_call_that_holds_the_mark_is_known`,
`calls_are_held_until_the_turn_ends`, and the short forms' tests on `…` and the result's note, through Qwen's format,
chat completions and gpt-oss's); `E servecheck FN engine/fixtures/qwen-requests.json engine/fixtures/qwen-requests.bin`
27 of 27; `python -I lab/serve.py all E M20 C/wiki-20b.bin --ram-gb 1` all checks passed (the streamed call and its
ids among them); `python -I lab/shed.py E M20 C/wiki-20b.bin --ram-gb 1 --ctx 16384` all checks passed in 37 s, the
sheds 4,938 tokens to 2,482 and 4,840 to 3,203 (2,401 and 3,068 in the record above: the note in a result is some 27
tokens longer a string than the line was in the call, on gpt-oss's format), and after them the model called Read for
the file. The model's forward pass is not touched: the other gates were not run.

**Not tested.** A real session on the new build. The retry through the chat window's host and through chat
completions' clients (the server's loop is the same; the unit tests cover the hold, not the retry, which needs the
model). gpt-oss holds a marked call back and ends the reply with the line; it was not run on a shed history. A mark
the model writes in the middle of a long file past 2,048 characters is sent without its call's end, so that no client
runs it, and not written on: no such call was seen. Whether the model works better or worse after acting sooner: on
the real request it read a file back in 9 of 27 replies where it did in 22 of 28 before, and what its commands then
did was not followed (one request, no session). No control was run.

### The effort's caps taken out (2026-12-07)

The models' makers set no cap on thinking. Qwen4-35B-A3B's card (huggingface.co/Qwen/Qwen4-35B-A3B, "Best
Practices", read on 2026-12-07) gives for thinking mode temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence and
repetition penalties off; the model files' `general.sampling.*` hold the first three, and the server takes them where
a request gives none, as the app and Claude Code do. The card has thinking on by default at the effort high,
recommends it for coding and agentic work, and allows up to 262,144 tokens of reasoning; for thinking off it gives
temperature 0.7, top_p 0.8 and a presence penalty of 1.5, which the server does not have (only the app's summaries
turn thinking off).

The caps by effort of "A cap on how long a reply thinks" (above) closed the thinking of 26 of the 262 replies of a
session of Claude Code on Qwen4-35B-A3B at a context of 262,144 (its effort medium: 2,048 tokens), of 2 of 168 and 2 of
61 in two app sessions at 65,536 and 131,072, and of 1 of 32 in an app session on UD-Q4_K_XL at 262,144 (`grep -c
"reached its cap" LOG` and the requests' lines of each log). They are out (`qwen::thinking` is gone): a reply thinks
up to half of its room, its `max_tokens` or the context left where that is less (`request::think_cap`, a unit test),
so that the other half is left to act, and thinking that only repeats itself is closed as before (`repeats.rs`).
The effort is the template's instruction alone. KEYHOLE_THINK still sets a cap of its own.

Not measured: what it does to the replies' quality, and how much longer the replies that thought past the old caps
now take.

### A client that goes ends the prompt's read (2026-12-08)

In an app session a conversation of 170,832 tokens was sent first in an old conversation, right after the engine's
start, so read from nothing; the person stopped it after 4.9 s and asked the same in a new conversation, whose page
then showed only "reading" for three minutes. The engine read a prompt to its end whatever its client did (the
server looked between the pieces whether the client was there and went on all the same, so that the context kept the
prompt): `msg_1: 170832 prompt tokens, 0 kept, 170832 run in 180.14 s = 948.3 tok/s; 0 written in 0.00 s = 0.0
tok/s; the client went away`, and the new conversation's first request, 1,449 tokens of which 1,118 kept, waited for
it, then was answered at once. Now a client that has gone ends the read after the piece that runs (`request.rs`
`feed`, `generate.rs`): the context keeps the tokens read so far, a place to keep that the pieces reached is kept
(where the system text and the tools end), and the line of record says so (`... 0 written in 0.00 s = 0.0 tok/s; the
client went away while the prompt was read: the context keeps its first 4347 tokens`). A later request of the same
conversation goes on from there.

The check, one rig job of 85 s (`lab/gone.py`, Qwen4-35B-A3B's 4-bit-experts file):

    KEYHOLE_TRACE=FILE python -I lab/gone.py $E $MQ4E $C4/warm-wiki-300.bin --ctx 32768 --vram-gb 9 --still

| | this change (`73d658b`) | the engine before it (`b1471cb`), with the check's first form (no whole read first) |
|---|---|---|
| a prompt of 19,996 tokens whose client goes 3 s into the read | read 4,096 tokens in 4.32 s, then ended | read to its end: 19,996 tokens in 22.68 s from nothing, and again 19,745 in 21.69 s from where the system text and the tools end |
| another conversation, sent at once | answered in 1.69 s | answered in 20.09 s |
| the same prompt again, after a second cut | 4,347 kept, 15,649 read | |
| its reply against the same prompt read whole from where the system text and the tools end | the same; every layer of the 680 pieces' lines and the 594 written steps' the same bits (the trace) | |

With the trace on, the other conversation's read and writing just after a cut are the same bits as before it and
after it, and the cut reads are the same bits as the whole read over the pieces they ran. "All checks passed". The
checkpoints' check passes as well (`lab/start.py short` on the same file with the same flags: request 2 keeps 1,174
tokens, request 4's reply is request 2's).

What the check had to learn: two reads of the same tokens are the same bits only after the same growth of the
context. VRAM's experts give their places to the context's keys as it grows (with `--still` they move to other slots
of VRAM), and where they sit is the order in which a token's experts are summed: a read cut short leaves less of that
growth, and the read after it, at the same tokens, sums in another order (its "slot" and "ram" hashes in the trace
differ). The engine before this change shows the same between a conversation's first read, made while the context
grew, and a read of the same tokens after it (both engines: the bits part at the second layer). So `lab/gone.py`
reads the long conversation whole first, and compares only reads made after it.

Not checked: Flash-Next, and a session in the app.

### A server that sheds nothing holds no call back (2026-12-12)

The server held a call's arguments back while they were shorter than 512 characters (`server/generate.rs`, `Guard`), and
with them every piece of the reply after the call's start, until the turn ended: a call that copies the mark a shed
puts in place of a long text must never reach a client ("The server's note in a new call", above). A reply that
edits a file and then writes two more thus showed nothing after its first short call until its last call was written,
though the app's page shows a file's text as it comes (`app/web/ui/items.js`, `writing`). Only a server started with
`--shed` renders a history short, and the app starts it so only where its setting "Stale steps leave from" names a
mark (0 by default). Now the guard holds back only where the server sheds; elsewhere each piece goes out as it is
written. A unit test (`a_server_that_sheds_nothing_holds_nothing_back`) holds it; the server's tests: 38 passed. In
a served session on Qwen4-35B-A3B's 4-bit-experts file (23 requests), a review that ended in several edits in one reply
showed each call's text as it was written. With `--shed` the guard is as it was.

### The same task on the build of 0.1.13, and Show by a server's address (2026-12-14, afternoon)

The task of the two sections above a third time, with the app's tools as the section above left them and the engine's
build that loads other people's model files ([files.md](files.md#other-peoples-model-files---ple-repacking---mtp)): the same message, UD-Q4_K_M with
no adapter, exact, a context of 262,144 tokens, nothing asked first; then a second message, "Show index.html". The
app's lines: 73 requests, 73,931 tokens written in 420.1 s, 101 calls, 697.0 s, 146,037 tokens held at its end; then
2 requests, 560 tokens, one call of Show, 4.0 s. Counted as above (`python -I lab/chatcalls.py CHAT.json`), reading
and writing summed from the log's line of each request:

| | The session above | This one |
|---|---|---|
| Requests | 52 | 73 |
| Calls | 85 | 101: Bash 26, Look 25, Write 23, Edit 22, WebFetch 4, Grep 1 |
| Calls that failed | 2: Look, Show | 2: Bash, the same command twice |
| Calls of Write refused for a confirmation | 0 of 22 | 0 of 23 |
| Pages WebFetch gave whole | 6 of 7 | 3 of 4 (one gave 27,000 of 69,346) |
| The conversation's file | 1.2 MB, 39 pictures of 4.2 MB beside it | 1.2 MB, 30 pictures of 4.1 MB beside it |
| Read by the engine | 80,936 tokens in 68.3 s, 1,184 tok/s | 72,178 in 61.7 s, 1,170 tok/s |
| Written | 70,197 tokens in 417.3 s, 168 tok/s | 73,931 in 420.1 s, 176 tok/s |
| The turn | 569.8 s, 84 s outside the engine | 697.0 s, 215 s outside the engine |

- **The engine's build is no slower in a session.** It loaded in 14.8 s with 4,778 experts in VRAM (16.1 s and 4,795
  above, of a budget of 15.42 GB for 15.43) and repacked no tensor. The two texts differ, so the two lines are not a
  comparison of speeds: they say that nothing fell.
- **One command waited about 130 s of the 215.** `npm install` ran in the foreground, with a timeout of 300 s: from the
  text of the reply that ran it to the text of the next reply but one the clock went 154 s, about 20 s of them the
  engine's. In the session above the model gave the install `background: true` and wrote files meanwhile. By the log's
  parts of each request the engine had 504.9 s of the turn; of the 192 s left, 142.5 s fall in the replies before the
  first Look (1 to 22) and 49.6 s in the 51 after it, where a reply with one Look has 0.8 to 1.9 s outside the engine
  and one with a build 1.3 to 2.2 s (from the times of the pictures' files and of the builds' own lines).
- **Two commands failed, both for the folder they ran in.** A command began with `cd keyhole-site`; the next reply's
  `cp ../repo/...` ran in the working folder, where every command starts, and found no such file; the reply after it
  sent the same command, and the third asked `pwd`. A failed command's result now names the folder it ran in
  (`app/tools/bash.mjs`; `node app/tests/host.mjs`).
- **The finished site was not put before the person.** The turn ended with no Show. Asked "Show index.html", the model
  called Show for `keyhole-site/dist/index.html` with the view `code`, and wrote that a file's preview cannot render a
  built page, whose files are named from `/_astro/`, and that the server's address was where to see it. It had looked
  at `http://localhost:4321/` 20 times with Look, which takes an address; Show took a file alone. (With the folder's
  server running, the pane shows that server's page by itself for such a file in the view `preview`: the model did not
  ask for it.) In the first session Show named the built file of a server that had been stopped, in the second a path
  that was not there: in none of the three did the model's own Show leave the finished site in the pane. **Show now
  takes a server's address as Look does** (`url: http://localhost:PORT/...`): the page comes in the server's tab of the
  pane, made again each time it is shown, a closed pane opens on it without taking the focus, and the call's row in the
  chat opens it again. The folder's own server is shown unasked and another server of this PC is asked about by its
  port, as for Look; where nothing answers at the port nothing is shown, after the same wait for a server that a
  background job just started (`app/tools/show.mjs`, `app/web/pane/pane.js`; `node app/tests/look.mjs`,
  `node app/tests/pane.mjs`).
- Look: 25 calls, none failed. 5 were of picture files of the folder and 20 of the page at its server (16 at the
  desktop's width, 3 at the phone's, 1 at the tablet's; 15 from an element by a selector). Three of the 33 pictures
  were ones the conversation held already, and are files once.
- One command ran Chrome without a window over a test page of the model's own (`--dump-dom`), to check what the page's
  scripts do after a click and a scroll: Look loads a page and looks, and clicks nothing.
- The two changes of the section above were not met: the server was started inside a command (`... > ../preview.log
  2>&1 & sleep 3; curl ...`) and Look came a reply later, and Show named its file where it was.

**Show by an address, in a session.** A new conversation in the same folder, the same file and context, one message:
"start the preview server of keyhole-site and show me the site." Its line: 7 requests, 466 tokens written in 3.1 s,
calls Glob 1, Bash 4, Read 2, Show 1, 11.4 s. The model started the server with `background: true`, read the job's
output until it named its address, and called Show with `http://localhost:4321/`: "shown", and the site was in the
pane.

**Not checked:** the folder named after a failed command in a session (no command failed in that turn; it has the
check named above). Another model, another task.

### Requests the server should not hold whole, calls and pictures sent back oddly, and a reply that fails (2026-12-18)

Seven weak spots of the server under unlucky or hostile input, each fixed where it was made, on Qwen4-35B-A3B's
UD-IQ4_XS with its vision part and `--ram-gb 8`, the build before the changes and the one after them back to back, with
`lab/bounds.py` (one rig job each, about 60 s), at a context of 8,192 and again at 131,072 (`--ctx 131072` after the
command):

```
python -I lab/bounds.py $E $MUX $F/qwen4-35b-warm-wiki-1200.bin $MAIN/models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf
```

"Held" is the most RAM the engine's process held while the request was served, over what it held before it: its private
bytes, read every 10 ms.

| Request, at a context of 8,192 | Before | After |
|---|---|---|
| a conversation whose call has arguments of `""` | 400, "the arguments of a call to ping are not a JSON object" | 200 |
| the same with arguments cut off (`{"path": "a.md", "content": "half a fi`) | 400 | 200 |
| a GIF whose screen is 0 by 5 around a frame of 1 by 1 | 200 (Windows' decoder reads the frame) | 200 |
| a count of tokens of 10 MB of digits | 200 in 1.28 s, `{"input_tokens":10485782}`, held +811 MB | 400 in 0.04 s, "prompt is too long: its text of 10485816 bytes ...", held +26 MB |
| "hi" with an ignored member of 16 million zeros (32 MB) | 200 in 1.19 s, held +944 MB | 400 in 0.10 s, "more than 1048576 JSON values", held +110 MB |
| six connections that announce 500,000,000 bytes and send 1 MB, held 6 s | held +2,867 MB | held +4 MB; four of the six refused with 503 |
| one picture of 1,600 x 1,200 four times in a request | 4.65 s; "pictures new to the server: 4", encoded in 1.79 s | 3.25 s; 1, encoded in 0.43 s |
| four pictures of that size | 4.65 s; 4, encoded in 1.76 s | 4.65 s; 4, encoded in 1.77 s |
| **at a context of 131,072:** the count of 10 MB of digits, which that context's bound takes | 200 in 1.25 s, 10,485,782 tokens, held +810 MB | 200 in 0.75 s, 10,485,782 tokens, held +200 MB |

What changed, and why:

- **A call whose arguments are not a JSON object is rendered, as a call with no parameters.** Such arguments come from a
  call the reply's limit cut, sent back as it was written, or from a client that keeps a call's arguments as the
  string `""`. The server renders the model's own tokens for its turns only while it holds them; after an engine's
  start, or once another conversation took the context, the template's rendering was refused, and so was every later
  request of the conversation, which a client sends whole each time. Both models' templates render arguments of `""`
  as a call with no parameters, and raise an error for other arguments that are no object; the server renders those as
  no parameters too (`engine/src/qwen/template.rs`, `parameters`). The app sends `{}` for such a call and Claude Code
  `{"__unparsedToolInput": ...}`, so neither met it; a client of OpenAI's API that keeps the string as it came did.
- **A body grows as it comes, and the server holds a bounded amount of them.** Room for a whole body was made as soon as
  its head announced it, and every byte of it written, before a byte had come. Now it grows with what comes, to at most
  twice that and 1 MiB (`engine/src/server/http.rs`, `grow`). The bodies being read, waiting in the model's line and with
  the model may hold 1 GiB at once by what their heads announce (twice the largest body), and eight of them are read at
  once; a request past either is read to its end, dropped and refused with 503, which a client may send again
  (`HELD_MOST`, `READ_AT_ONCE`). A web page's request, or another device's without the key, takes no place in either.
- **A body is refused before it is held whole where it holds more JSON values than eight for each of the context's
  tokens** (and never fewer than for 131,072: 1,048,576 here, 2,097,152 at 262,144). A value took some 50 bytes once
  parsed, so a list of zeros took 25 times its text (`engine/src/json.rs`, `parse_within`; `server/request.rs`,
  `most_values`). A conversation's value is a token of its prompt or more, but for a few that no template writes (a
  block's type, a call's id), so eight leave that room several times over, and the longer history a shedding server
  is sent.
- **A render tokenizes no more text than a prompt of the context could hold**: the context's tokens times the
  vocabulary's longest token (128 bytes in Qwen's), 1 MB here and 32 MB at 262,144. A request of more is refused in
  Anthropic's words for a prompt too long ("prompt is too long: its text of N bytes ..."), on which Claude Code
  shortens a conversation (`engine/src/tokenizer.rs`, `bound`; `qwen/template.rs`, `Prompt`). And the pre-tokenizer no
  longer holds each piece of a text as a string of its own (`qwen_pieces_each`), which a text of digits has for each of
  its bytes: a count within the bound (the table's last row) held a quarter of the RAM, in 60% of the time, with the
  same count.
- **A picture sent several times in one request is decoded and encoded once**, by the hash of its bytes; its copies
  take its grid (`server/pictures.rs`, `look` and `Server::see`). The time of the read is the same, since the copies'
  tokens are read as before. Between decodes the server asks whether the client has gone, and stops if it has.
- **A picture with a side of 0 is one that could not be read.** Windows' decoder refuses such a file, but the `image`
  crate takes a GIF's size from its screen; the size rule then made a side of 0 by 5 into 0 by 2^64 - 32 and the
  resize asked for that much memory (`qwen4_vision.rs`, `decode` and `target_size`). Not run on Linux.
- **An error of the engine in the middle of a reply ends it in the API's words**, and the server forgets its context,
  which the error may have left otherwise than it counts: a stream gets an error event and its end (OpenAI's API:
  `data: {"error": ...}` and `data: [DONE]`; Anthropic's: `event: error`), a reply that does not stream a 500
  (`engine/src/server.rs`, `Server::failed`). Before, a stream stopped in the middle of its events and a request that
  did not stream got no answer. No such error was made to happen in a served run: the unit test
  `a_reply_that_fails_ends_in_its_apis_words` checks what goes out.
- **A call's id holds a number drawn at the engine's start** (`call_3f9a1c2b_1_0`, `toolu_3f9a1c2b_1_0`): the ids began
  again at `toolu_1_0` with every start, and a conversation that went on after one held two calls of one id
  (`server.rs`, `call_id`).
- **The log has a line for every refusal of chat completions and of counts**, a kind and its counts as for the
  Messages API, never the request's text; before, they left none. A vision file given as the model is said to be one,
  to be given after `--vision`, with the file named; a drafting head given as the model is said to be one, to be given
  after `--head`; `engine inspect` on a file it cannot read no longer heads its lines with "(,  GB)".

Exact mode's bits did not move: the six 46-token gates of unsloth's files printed their hashes (`ccedd55e2892fec9`,
`60a33d67c58763ac`, `bca5f6ec7b18dfa3`, `381635b3faf68f69`, `5cf04e8ebdc5db2d`, `0327825f23a1ce3d`, all 1,840 picks), the
tokenizer gave 329 of 329 texts and the chat format 27 of 27 requests as llama.cpp does, and the unit tests passed (278,
0 failed, 1 ignored; 5 of `main.rs`). Not checked: a body read through the network from another device, the `image`
crate's decoder on Linux, and an error of the engine in the middle of a served reply.

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### What a served request costs before its read: 79 ms at 250,000 tokens, 5 with the last render's tokens kept (2026-12-06, night)

A served session of 262 requests at a context of 262,144 sent prompts that sum to 30.8 million tokens, 117,000 a
request, and the server parses, renders and encodes each request's whole conversation before it finds the prefix
the context keeps. `kbench request MODEL SOURCES MB` measures that without the model's weights (its file's header
only): a conversation of Claude Code's shape in OpenAI's chat-completions form (a system message, a dozen tools,
a task, then turns of a call and its result, 3 KB of this repository's sources each) through the server's own
functions. At 1 MB of body (299 turns, rendered to 973,160 bytes and 320,741 tokens), the best of three, ms:

| part | ms | at 250,000 tokens |
|---|---|---|
| the body parsed (`Json::parse`) | 1.7 | 1.3 |
| the conversation rendered and encoded (`server::prompt`) | 101.2 | 78.9 |
| the same, with the context checked at each assistant turn (`repeats::own`) | 103.9 | 81.0 |
| the rendered text encoded whole with `Tokenizer::encode`, for scale | 168.6 | 131.4 |
| the kept prefix found | 0.09 | 0.07 |

At 0.3 MB (97,683 tokens) the same per token: 1.3, 73.1, 74.8, 131.0 and 0.06 ms at 250,000 tokens. Nearly all of it
is the encoding: the rendering encodes the text between two of the template's special tokens with `encode_text`,
and most of that text is the request before's.

Built: the tokenizer keeps the texts of 256 bytes or more that a render encoded, with their tokens, and the next
render takes the tokens of the texts it finds there (`Tokenizer::encode_text_kept`; `KEYHOLE_KEPT_TOKENS=0`: every
text encoded again). A kept text's tokens are what `encode_text` gave that same text, so the prompt's tokens are the
same: a unit test against `encode_text` over renders of edited, shortened, prefixed and repeated texts, and
`kbench request` asserts that the tokens of a render after another are those of a render from nothing. What it
holds: the texts of the last render and their tokens, about a megabyte of text and a megabyte and a quarter of
tokens at 320,000 tokens. At 1 MB, after the render of the conversation without its last turn: a turn more 6.4 ms
(101.2 from nothing), an edit inside the system message 6.3, a conversation one turn shorter 5.4; at 0.3 MB 1.8,
2.4 and 1.5. So some 75 ms of a request at 250,000 tokens, before its first token.

With KEYHOLE_TIMES the server now prints each request's parts before its read (Anthropic's Messages API): "msg_N:
before its read, ms: the body parsed P, the conversation rendered into T tokens R, K of them kept S". A scripted
Claude Code session of eight requests (a context of about 5,000 tokens) wrote the same 1,018 tokens with the texts
kept and without them, every request's prompt and kept tokens the same; the rendering took 1.8 to 2.2 ms a request
without and 0.2 to 0.3 with, from the third request on.

Not checked: a long served session with it; the chat-completions API's requests (`/chat/completions`) have no such
line, though they render through the same code.

### A served session's account of its runs, reply by reply (2026-12-07)

With KEYHOLE_TIMES, which the app and `code.sh` set for every served session, a server prints where the written
tokens' time went before each prompt's read after the first (`batch`). Two sessions served through the app on
0.1.2's engine as first drafted, at a context of 262,144 with 16-bit keys:

- The 4-bit-experts file, 70 requests, 80,165 tokens written: a log of 3,532,488 lines and 186,559,233 bytes,
  3,520,903 of the lines draft steps (`wc`, `grep -c '^    step '`; the next start emptied the log before its
  reads were counted). Its last request read 170 tokens in 0.81 s, 0.34 s of it the pair of pieces.
- UD-Q4_K_XL with 20 GB of RAM, 32 requests, 61,282 tokens written: 1,116,044 lines, 1,111,086 of them draft
  steps. `python -I lab/logreads.py LOG`: a read of some 40 tokens took 0.14 s at the 4th request, 6,323 lines of
  draft steps printed inside it, its pair 0.10 s; 0.30 to 0.49 s from the 17th on, 42,000 to 55,000 lines inside
  each, its pair 0.09 to 0.14 s. The rest grew with the lines, some 5 to 7 us a line. The 32nd read 109 tokens
  in 0.63 s, 0.18 s of it its pair, 61,439 lines inside it.

The cause: `Times::couple_report` (the head's drafts against the sampler's draws, above) printed every draft step
since the load at each report, a line a step, so the lines grew with the square of the requests; and the records
behind the hand-off's account (`Hand`, `RunLog`, the next runs' commands) and the two fits' samples (`passes`,
`calls`) were kept from the load on, by their sizes some 5.5 KB a pass (not measured), each report going over
all of them. 0.1.1, before the hand-off's records, kept the fits' samples alone, some 1.3 KB a pass.

Now a server's account keeps the reply's own runs (`Times::forget_runs`, after each report): the fits' samples
are folded into running sums (Welford's; a unit test against the closed form), so the two fits stay the
session's, as the running sums of the other lines do, which `lab/logparts.py` and `lab/logpasses.py` read; the
hand-off's and the draft steps' records go, and their lines say "since the last prompt". No line a draft step
is printed.

The check: the scripted session of eight requests (`lab/session.py session`, the command of "A second round on
reading and writing" with KEYHOLE_TIMES=1 and KEYHOLE_TURNS=1 as the app sets them), the build before
(`4963b5f`) then this one, in one rig job for each kind of reply (`python -I lab/logreads.py` on the server's
logs):

| the replies | build | draft-step lines | lines inside a read, the 2nd to the 8th | the log, bytes |
|---|---|---|---|---|
| drawn (KEYHOLE_SAMPLE=1: the engine knows the draws) | `4963b5f` | 3,003 (132 inside the 2nd read, 677 inside the 8th) | 218 to 806 | 364,678 |
| | this build | none | 84 to 123 | 160,240 |
| the most likely token | `4963b5f` | none | 96 to 137 | 202,273 |
| | this build | none | 72 to 93 | 150,997 |

The most likely token's sessions wrote the same 1,018 tokens in 11.9 s each; the drawn ones drew apart (no seed is
given) and are not set side by side. Eight requests are too few for the reads' time to show the difference: the
rest of each read but the 3rd (a whole piece, which prints no pair line) was 0.01 to 0.08 s either way. The gates
on this build: the 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4` and with `--batch 46`, its
head's cache `eed15236e4922751` both ways; `cargo test`: 173 passed.

**Not checked:** the memory the records took (the sizes above are the structures', not a measurement); a long
served session on this build.

## Lean skills and file tools

Measured 2026-12-20 on a PC other than the other records' (`results/rig.json`): Kubuntu 26.04.1, a Ryzen 9 5950X, an
RX 9070 XT of 16 GB and 32 GB of DDR4, with no engine running (Node only). Commands: a script that imports
`app/tools/index.mjs`, `app/host/skills.mjs` (the copy before the change for "before"), `app/tools/edit.mjs` and
`app/tools/read.mjs`, on a working folder with 65 skills (its own, the person's and the plugins'). That script is not in
the tree; the same comparison on the other records' PC, with its script, is in the last section.

References read: portertech/filesystem-mcp-server (atomic temp+rename writes, symlink checks, line ranges),
openai/mcpfs (bounded skill cache: 256 entries, 16 MiB), earendil-works/pi (core tools read/write/edit/bash).

### Not adopted

* **A smaller default tool set (pi).** All 13 tools declared are 5,071 characters, about 1,400 tokens (4% of the 32,768
  context); Show, Look and Skill are already offered only when on. Read, Write, Edit, Bash, Glob and Grep alone would
  save about 680 tokens, but the tools' names and parameters are the ones this model called without mistakes
  (`results/clients.md`), and success with fewer could not be measured without the engine (not run: it was in use). No change.
* **Line-range Read.** Read already takes `offset`/`limit` and gives at most 400 lines: lines 4000-4019 of a
  5,000-line file are about 93 tokens, the whole file about 12,200.

### On the other records' PC, and where the file is written in place (2026-12-21)

Windows 11 on the PC of `results/rig.json`, no engine running. This repository's folder, with the person's skills and
those of the plugins Claude Code's settings enable: 23 skills. From the repository's root, `node lean.mjs OLD` twice,
where OLD is 0.1.22's skills.mjs (`git show v0.1.22:app/host/skills.mjs`) saved outside the tree with its import of
`../common.mjs` pointed at this tree's:

| | 0.1.22 | now |
|---|---|---|
| a message's look at the skills, the median of 50 calls after a first | 12.48 and 11.97 ms | 5.93 and 5.66 ms |
| an edit of one line of a 2,000-line file in the system's temporary folder, medians of 50 | 0.18 and 0.18 ms (in place) | 2.99 and 2.99 ms (written whole) |

The 6 ms left of a look are the rest of it: the folders listed and the plugins' settings read.

```js
// lean.mjs
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
const time = (n, f) => { const t = []; for (let i = 0; i < n; i++) { const s = process.hrtime.bigint(); f(i); t.push(Number(process.hrtime.bigint() - s) / 1e6); } return t.sort((a, b) => a - b)[n >> 1]; };
const here = process.cwd(), from = file => import(pathToFileURL(path.resolve(file)).href);
for (const [name, file] of [["0.1.22", process.argv[2]], ["now", "app/host/skills.mjs"]]) {
    const { skills } = await from(file);
    skills(here);
    console.log(`${name}: ${skills(here).length} skills, ${time(50, () => skills(here)).toFixed(2)} ms a look`);
}
const { atomic } = await from("app/tools/files.mjs");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-edit-")), f = path.join(dir, "a.txt");
const texts = [0, 1].map(k => Array.from({ length: 2000 }, (_, l) => `line ${l}${l === 1000 ? ` changed ${k}` : ""}`).join("\n"));
fs.writeFileSync(f, texts[0]);
console.log(`an edit: in place ${time(50, i => fs.writeFileSync(f, texts[i & 1])).toFixed(2)} ms, whole ${time(50, i => atomic(f, texts[i & 1])).toFixed(2)} ms`);
fs.rmSync(dir, { recursive: true });
```

Where the rename may not be made, `atomic` writes the file in place, as a plain write did (`node app/tests/skills.mjs`
checks each case):

* **A file another program holds open.** On Windows, with the file opened by PowerShell's
  `[System.IO.File]::Open(PATH, 'Open', 'Read', 'ReadWrite')`, which shares reading and writing but not deleting (as C's
  and Python's `open()` hold files there), the rename was refused with EPERM where `fs.writeFileSync` wrote the file.
  The file is now written in place, and no temporary file is left. The other codes taken so are EACCES (a folder that
  takes no new file) and EBUSY.
* **A file that is not there.** The first version made it with mode 0 (`undefined & 0o7777` is 0): read-only on
  Windows, where the next write was refused with EPERM. Only a file deleted between the tool's check and the write met
  it. It is now made as a plain write makes it.
* **A read-only file.** Refused, as a plain write refuses it; on Linux the rename would have replaced it.
* **A file with another hard link.** Written in place, so that both names keep the text.

## Linux on the RX 9070 XT: the gates, pictures and the app

### The update in one click, and what the window hears

On 2026-12-17, on Ubuntu 26.04 under WSL2 on the reference PC: WebKitGTK 2.52.6, the window on a screen of Xvfb's. Vulkan
finds no GPU there, so no model was run.

**The update**, by clicks in a release's window: the folder of `node app/release/pack-linux.mjs` (0.1.18), its `models/` a
link to a folder of another file system, against a GitHub made for the test (a module in `NODE_OPTIONS` that answers for
`fetch`) with a pre-release 0.1.19 for Linux, which was the same release with one file more and one less. The Start page
offered 0.1.19. **Update** had it downloaded, checked and unpacked while the version that ran stayed as it was. **Restart
to update** put 152 files in place and moved the dropped one away; the old window's program had ended 1.75 s after the
click, and the new one, started from the same path, said 0.1.19. Nothing was left in `.update`, and the file behind the
link and a note in the folder were as before. `node app/tests/updates.mjs --exe PATH` passes there too, with what is
refused, what is undone, and an update cut short that `Keyhole` finishes at its next start.

**What the window hears.** A page in the window (`./Keyhole --url ADDRESS`) read a stream with `fetch`, as the app's page
does, and said back each piece it was given; the server wrote 0.4 s apart:

| Written at once | The page had it |
|---|---|
| 60 bytes | whole within 11 ms |
| 1,000 bytes | 123 bytes at once, the others with the next piece, 0.4 s later |
| 8,193 bytes | 122 at once, the others with the next piece |
| 20,000 and 47,886 bytes | 8,314 at once, the others with the next piece |
| each of these, and a blank line 15 ms after it | whole within 17 ms |

So the end of the app's last event waited for another, and the update above stayed at "Unpacking" when it was ready. The
host sends that blank line on Linux now (`app/host/tell.mjs`), and the update was then shown as it went.

**Not checked:** an update from GitHub itself, which needs a second release for Linux; the same on another distribution, on
a desktop's own window manager, or with another version of WebKitGTK.
