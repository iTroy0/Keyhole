# Keyhole from other programs

The engine serves OpenAI's chat-completions API and Anthropic's Messages API on this PC's own address, 127.0.0.1: the
app's engine and `bash serve.sh` on port 8080 (`KEYHOLE_PORT` for another). A program that speaks either can use it.
This page gives the settings of some coding tools. The app gives the same, filled in with the running engine's
address, model and context, on the Engine screen under "Use it from other programs", each ready to copy; and the engine
says where it is reached when it begins to serve (`other programs: ...` in its log). Only OpenCode's settings are
written by Keyhole, at your word, and taken out again the same way (below); every other program's are yours to paste.

## What every program needs

| What | Value |
|---|---|
| OpenAI's API, the base URL | `http://127.0.0.1:PORT/v1` |
| Anthropic's API, the base URL | `http://127.0.0.1:PORT` |
| The model | the id `GET /v1/models` gives: the model file's name without `.gguf` and a split's `-00001-of-00002`, such as `Qwen4-35B-A3B-UD-IQ4_XS` (`serve --name` for another); the engine serves one model, whatever name a request gives. `GET /v1/models/ID` gives it alone, and 404 for another id |
| The context | the engine's, in tokens: `GET /v1/models` gives it as `context_length`, `context_window` and `max_model_len` |
| Whether it is up | `GET /health` (since 0.1.17): 503 with `{"status":"loading"}` while the model loads, then 200 with `{"status":"ok","busy":false}`, `busy` true while a request is with the model. It and `GET /v1/models` are answered while a reply is written |
| A reply's length | a quarter of the context, as the launchers give Claude Code (`code.sh`): the rest is the prompt's |
| The API key | none on this PC; where a program asks for one, any text. On another device, the key ("From another device on the network") |
| Sampling | the model's own (temperature 1, top_p 0.95, top_k 20 for the Qwen models; temperature 1, min_p 0.005 for NemoChonk-Nano; temperature 1, top_p 0.95, top_k 64 for Muse Glimmer), whatever a program asks: the app and `chat.sh` set `KEYHOLE_SAMPLING=model` (below, VS Code) |

Below, `PORT`, `MODEL`, `CONTEXT` and `REPLY` stand for those values (on port 8080 at a context of 262,144 with
UD-IQ4_XS: `8080`, `Qwen4-35B-A3B-UD-IQ4_XS`, `262144`, `65536`).

While a long prompt is read there is nothing to answer yet. A streamed request hears every few seconds that the engine
works: a `ping` event in Anthropic's API, and since 0.1.19 a comment in OpenAI's (a line `: working`, which clients
skip), so that a proxy or a forwarder in between does not end a connection that says nothing. The same goes for one that
waits for the request before it ("One conversation at a time"). A request that does not
stream hears nothing until its reply is whole: such a forwarder needs a timeout as long as the longest reply.

### What a request may ask

The fields of either API that change what comes back, beside the messages, the tools, `stream` and the tokens' limit.
**Taken** is done as the API has it. **Refused** is a 400 that names the field (in `param` too, through OpenAI's API) and
says what to send instead. **Left out** is answered without, and the engine's log names it on a line of that request. A
field that is not here is passed over.

| OpenAI's field | Anthropic's | | What comes of it |
|---|---|---|---|
| `stop` | `stop_sequences` | taken | The answer ends before the first of the texts, wherever it falls: `finish_reason` `stop`, or `stop_reason` `stop_sequence` with the text in `stop_sequence`. The thinking is not searched, nor what a call holds |
| `tool_choice` `"required"` | `{"type": "any"}` | taken | The answer is a call. The model thinks first all the same, where its thinking is on; its answer then begins with a call, with no words before it |
| `tool_choice` with a function's name | `{"type": "tool", "name": ...}` | taken | The same, a call of that tool and no other behind it. A tool that the request does not declare is refused |
| `tool_choice` `allowed_tools` | | taken | The model is told of those tools alone |
| `tool_choice` `"none"` | `{"type": "none"}` | taken | The answer is text. The tools stay in the prompt, so that a chat goes on from what the engine holds of it; where the model would begin a call, its next most likely token is written instead |
| no `tools` | no `tools` | taken | No call: a reply ends where the model would begin one |
| `parallel_tool_calls` `false` | `disable_parallel_tool_use` in `tool_choice` | taken | One call at most: the reply ends behind its first |
| `stream_options.include_usage` | | taken | The usage comes in a chunk of its own behind the last, with no choice. Without it, it is in the last chunk |
| `reasoning_effort` | `output_config.effort` | taken | `none` (or `off`), `minimal`, `low`, `medium`, `high`, `xhigh` and `max`, each as the nearest of the model's own efforts ([modes.md](modes.md#effort-how-hard-a-reply-thinks)). Another word is answered at the model's default, and the log says so |
| `reasoning` `{"effort": ...}`, `chat_template_kwargs` `{"reasoning_effort": ...}` | the same | taken | The same, where the field above is not there |
| `preserve_thinking` `false`, alone or in `chat_template_kwargs` | the same | taken | The thinking of the replies before the person's last message leaves the prompt, as Qwen's own templates have it ([modes.md](modes.md#old-thinking)); `true` keeps it where the engine was started with `KEYHOLE_PRESERVE_THINKING=0`. NemoChonk-Nano's and Muse Glimmer's formats have no such word and keep it, which the log says |
| `thinking` `{"type": "disabled"}`, `reasoning` `{"enabled": false}`, `enable_thinking` `false`, alone or in `chat_template_kwargs` | the same | taken | No thinking, whatever the effort. NemoChonk-Nano always thinks: its lowest effort; so does Muse Glimmer where the request has tools |
| `seed` | | taken | |
| `temperature`, `top_p`, `top_k` | the same | taken, or not | Where `KEYHOLE_SAMPLING=model` is set, as the app and the launchers set it, the model's own hold whatever a request asks (above) |
| `min_p` | the same | taken, or not | The same. A number from 0 (none) to 1: only the tokens that are at least this share as likely as the most likely one can be drawn, before the temperature. The drafting head then drafts without knowing the draws ahead, which can make writing slower (not measured) |
| `response_format` `json_object`, `json_schema` | `output_config.format` | asked of the model | The model is asked for JSON at the end of the system text, with the schema. **It is not held to it**, `strict` or not: a program that needs valid JSON has to check what it gets |
| `n` above 1 | | refused | One answer a request |
| `max_tokens` 0 | the same | refused | At least 1: the engine reads no prompt ahead of its question |
| `logprobs`, `top_logprobs` (0 to 20) | | taken | Each token of the answer's text with the logarithm of its probability among the whole vocabulary, before the temperature and the other settings of the draw, and as many of the likeliest beside it as asked for. Neither the thinking nor the calls are listed. A stream brings the list in its last chunk. The Messages API refuses both |
| `functions`, `function_call` | | refused | Send `tools` and `tool_choice` |
| `presence_penalty`, `repetition_penalty` (or `repeat_penalty`) | the same | taken, or not | From -2 to 2, and above 0 to 2. **They act while the model thinks, on the tokens that this reply's thinking has written already**, and on nothing else: not in the answer or a call, and not on what stands in the prompt ([modes.md](modes.md#thinking-that-goes-round-in-circles)). Where `KEYHOLE_SAMPLING=model` is set the engine's own hold, `KEYHOLE_PRESENCE_PENALTY` and `KEYHOLE_REPETITION_PENALTY`, which are the app's two settings |
| `frequency_penalty`, `logit_bias` | | left out | |
| | `thinking.budget_tokens` | left out | The thinking may take half of the reply's room |
| | tools of Anthropic's own (`web_search_...`, `bash_...`) | left out | The engine runs no tools, and the model is told such a tool's name alone |
| | `thread`, `mcp_servers` | left out | The engine keeps no thread: a request holds its whole conversation |

What else a program may meet:

- **A refusal's shape** is that of the API it was asked by: Anthropic's under `/v1/messages`, and for any request with the
  header `anthropic-version`, else OpenAI's. Its status is 400 for a request that cannot be taken as it is, 401 and 403 for
  one that may not ask, 404 for a path or a model that is not there, 405 for a method that is not taken, 408 for a request
  that did not come whole in time (10 s for its head, 60 s for its body), 413 for a body past 512 MB, 415 for a compressed
  one, and 500 where the engine failed.
- **503**, `overloaded_error`: the engine holds the bodies of other requests (1 GiB in all, by what their heads announce)
  or reads eight at once. Send the request again once those are answered; clients retry a 503 by themselves, after the
  seconds its `Retry-After` names.
- **A conversation longer than the context** gets a 400 in the words by which each API's clients know it, and shorten the
  conversation or say what to do: from chat completions "This model's maximum context length is N tokens. However, your
  messages resulted in M tokens ..." with the code `context_length_exceeded`, from the Messages API "prompt is too long: M
  tokens > N maximum", or, where the prompt fits and `max_tokens` does not, "input length and `max_tokens` exceed context
  limit: M + A > N ...". Chat completions takes a `max_tokens` past the context, and a reply that reaches the context's end
  ends there with `finish_reason` `length`.
- **An error in the middle of a reply** (the drive, the GPU) ends a stream with an error event and its end: `data:
  {"error": ...}` and `data: [DONE]` in OpenAI's API, `event: error` in Anthropic's. A reply that does not stream gets a
  500. The next request is read whole.
- **A reply's id** (`msg_4711300012`, `chatcmpl-4711300012`) and **a call's** (`toolu_3f9a1c2b_12_0`, `call_3f9a1c2b_12_0`)
  hold a number drawn at the engine's start, so ids do not repeat across starts. A reply's last five digits count the
  requests since the start, and the engine's log names the request by the same id.
- **Results of calls made together** are put in the order of their calls by their ids (`tool_call_id`, `tool_use_id`), since
  the models' own format pairs the two by order alone. Where one of them names no call of the reply before it, they stay as
  they were sent.
- **A document in a message** (Anthropic's `document` and `search_result` blocks) is read where the request holds its text, as
  text or as blocks of it, under its title. Of a PDF or another file the model is told in a line that one was there.
- **A call whose arguments are not a JSON object** (one the reply's limit cut, sent back as it came, or `""`) is taken
  as a call with no parameters, as the models' templates take `""`.
- **400 before the prompt is read** for a body of more JSON values than eight for each of the context's tokens, and
  for a conversation of more text than a prompt of the context could hold (the context's tokens times 128 bytes, the
  longest of the vocabulary's tokens), in the words for a conversation too long, with the tokens its text is at least.

## From another device on the network

Since 0.1.19 the programs of your network's other devices can use the model too. It is off unless you turn it on, and
every one of their requests must carry a key.

- **In the app**: on the Engine screen, under "Use it from other programs", turn on "Other devices on the network" (the
  same switch is on the Settings screen). The engine that runs takes it at once: the model stays loaded and the
  conversation keeps its context. The card then has **On another device**: this PC's address in the network, the key,
  and the settings of each program below with both filled in. "Make a new key" there shuts out whoever has the old one,
  at once too. Windows asks once whether the engine may be reached on the network.
- **Without the window**: `keyhole-cli serve NAME --lan` says the address and the key as it starts. The key is kept, so
  the next start has the same one.
- **From the launch scripts**: `KEYHOLE_LAN_KEY` with a key of your own, 16 characters or more ([setup.md](setup.md)).

**Which of this PC's addresses.** A PC has an address in each network it is in, and some of those networks are not
the home's. The app lets other devices in on the addresses of a home or office network alone: a private address
(192.168.x.x, 10.x.x.x, 172.16.x.x to 172.31.x.x) of an adapter that is neither a VPN's nor a virtual machine's. It
leaves closed the addresses of Hyper-V's and WSL's switches, VirtualBox's, VMware's, Parallels', QEMU's and Docker's
adapters, of VPNs (WireGuard, Tailscale, ZeroTier, OpenVPN and the VPN apps' own adapters, and Tailscale's range,
100.64.0.0/10), an address Windows gave an adapter that no network answered (169.254.x.x), and a public address,
which the internet may reach. The adapters are told apart by their names and by the first half of their MAC addresses
(`app/engine/lan.mjs`); a VPN whose adapter passes for a network card, with another name and a private address, is not,
so the card shows every address with its adapter's name: under the switch, the addresses other devices are let in at,
and those left closed, with why. While the switch is on, the app looks at the addresses every 3 seconds and gives the
engine that runs the new ones as they change: on another Wi-Fi, with a new address from the router, a cable plugged in
or out, a VPN turned on or off, other devices reach the engine again within seconds, at the address the card then
shows, with no start. With no address of a home network (the cable out, the Wi-Fi off), the card says so, and they are
let in again once there is one. IPv6 addresses are left out.

`keyhole-cli serve --lan` and `KEYHOLE_LAN_KEY` alone let them in on every address of the PC, a VPN's too, and stay so
whatever changes; `KEYHOLE_LAN_AT=ADDRESS,...` beside the key names the addresses instead (a VPN's, to use the model
through it, or a home network's alone). The engine's log names no address in any case.

A program gives the key as its API key. It is taken as either API sends it (`Authorization: Bearer KEY` or
`x-api-key: KEY`); without it the answer is 401. This PC's own programs need none, as before.

- Windows asks once whether `keyhole-engine` may be reached through its firewall: allow it on private networks. If you
  closed that question, allow the program in Windows Security, "Allow an app through firewall".
- **Nothing is encrypted.** Whoever can read the network's traffic can read the key and the conversations, so use it in
  a network you trust. From outside, go through a VPN or an SSH tunnel, which needs neither the switch nor a key: on the
  other device `ssh -N -L 8080:127.0.0.1:8080 USER@PC`, then `http://127.0.0.1:8080` there (not tried here).
- The engine still serves one request at a time: two devices at once wait for each other, as two programs do (below).
- Web pages are refused there too, so a client that runs inside a browser's page cannot use it.

## One conversation at a time

The engine keeps the context of the last request and runs only what follows the longest start the next one shares with
it ([architecture.md](architecture.md), "Only what is new is read"). A program that sends requests of another prompt
between its conversation's own (a title for the chat, a summary, a helper's conversation of its own), or two programs
at once, make the engine read a conversation again from where the two differ: at some 1,000 to 1,300 tokens a second
on the reference PC ([docs/benchmarks.md](benchmarks.md)), a conversation of 50,000 tokens takes 40 to 50 s.
`KEYHOLE_PARK=N` keeps up to N other conversations in RAM and puts each back when it comes again, in about a second
([setup.md](setup.md)). The launchers and the app set `KEYHOLE_PARK=2` for the exact modes where it can park
(`KEYHOLE_PARK=0` under the app's "Further switches" turns it off); it parks none in
the never-waiting mode or with `--shed`; past a context of 131,072, where the launchers keep the old keys in RAM
(`KEYHOLE_KVRAM`), it parks those too. The engine's log has a line for every request
(`results\cache\code.log` in the app): where the tokens it kept are far fewer than the prompt's, the program changed its
prompt from the request before.

A request that comes while another is served waits for its turn, in the order they came. What is wrong with it is said at
once all the same (JSON that does not parse, a field that is refused, a conversation longer than the context). A streamed
one gets its answer's head after 2 s and a sign of life every 5 s from then on, `ping` or a comment (`: waiting for the
request before it`), so that neither the program nor a proxy gives the connection up; what only the engine finds at its turn,
a picture it cannot take or a prompt a few tokens too long, comes after that as an error event of the stream. A request that
does not stream hears nothing until its answer is whole. A program that closes the connection gives up its place.

A program of your own can have its long conversations kept on the drive, as the app's are
([app.md](app.md), "Long chats kept ready"), so that they go on after a new start of the engine without being read again:
start the engine with `KEYHOLE_SAVED=DIR` ([setup.md](setup.md)) and name the conversation in each request's body,
`"keyhole_chat": "ID"`, up to 64 letters, digits and hyphens, on either API. When it is deleted, `POST /keyhole/forget
{"chat": "ID"}` deletes what was kept of it. A request without a name works as ever and is not written to the drive,
unless the engine was started with `KEYHOLE_SAVED_UNNAMED=1` too. That is for programs that cannot send the field: the engine makes a name for each
conversation itself, and a request goes on with the one whose text it holds up to where its last reply begins.

## VS Code: Copilot Chat through GitHub Copilot LLM Gateway

The extension's command "GitHub Copilot LLM Gateway: Configure Server" takes the address `http://127.0.0.1:PORT`,
without `/v1`, and no API key. It reads a model's context from the server's `GET /v1/models`, which gives it. Where it
does not, this line in `settings.json` does:

```json
"github.copilot.llm-gateway.modelContextWindows": { "MODEL": CONTEXT }
```

Copilot asks for nearly the most likely token at every step: its requests carry a temperature of its own (0.1, or 0),
which no setting of VS Code's changes. A thinking model decoded so repeats itself without end, as its makers warn: in a
session of VS Code's agent on Qwen4-35B-A3B at a context of 524,288, every written token of the agent's requests was the
most likely one, and from its 17th request on the model wrote the same call of 84 tokens and read the same result of
3,703, 42 times, until it was stopped. So the engine draws every request at the model's own sampling, whatever it
asks (`KEYHOLE_SAMPLING=model`, which the app and `chat.sh` set; the log says what a request asked for); an engine
started by hand needs it set, and `KEYHOLE_SAMPLING=request` gives a program its own way.

## Cline

Cline's settings, with the API provider "OpenAI Compatible": Base URL `http://127.0.0.1:PORT/v1`, API Key any text,
Model ID `MODEL`, and under Model Configuration the Context Window Size `CONTEXT` and the Max Output Tokens `REPLY`.

## Continue

`config.yaml` in the `.continue` folder of the user's folder (`%USERPROFILE%\.continue`); where it has models already,
the entry joins them:

```yaml
name: Keyhole
version: 1.0.0
schema: v1
models:
  - name: Keyhole
    provider: openai
    model: MODEL
    apiBase: http://127.0.0.1:PORT/v1
    apiKey: keyhole
    roles:
      - chat
      - edit
      - apply
    defaultCompletionOptions:
      contextLength: CONTEXT
      maxTokens: REPLY
```

## Aider

In PowerShell, in the project's folder:

```powershell
$env:OPENAI_API_BASE = "http://127.0.0.1:PORT/v1"
$env:OPENAI_API_KEY = "keyhole"
aider --model openai/MODEL
```

and, for its context, `.aider.model.metadata.json` in the user's folder (the context less the reply is what the prompt
may take):

```json
{
  "openai/MODEL": {
    "max_input_tokens": CONTEXT_LESS_REPLY,
    "max_output_tokens": REPLY,
    "max_tokens": REPLY,
    "litellm_provider": "openai",
    "mode": "chat"
  }
}
```

## OpenCode

Keyhole sets OpenCode up itself: on the Engine screen, "Use it from other programs", OpenCode, **Set up OpenCode**; or,
for an engine started by `serve.sh` or `code.sh`, from a terminal in Keyhole's folder (the address is the engine's, the
port 8080 if none is given):

```
node app/opencode.mjs http://127.0.0.1:PORT
node app/opencode.mjs --undo
```

It adds a provider named `keyhole` to OpenCode's own settings file, the one OpenCode reads for your user:
`opencode.json` in `.config\opencode` in your user folder (`$XDG_CONFIG_HOME/opencode` where that is set), or
`opencode.jsonc` there if that is the one you have. The provider is the running engine's address, model and context,
whether the model sees pictures, and replies of up to a quarter of the context; the model is made OpenCode's. The file
as it was is kept beside it as `opencode.json.before-keyhole` (or `.jsonc.before-keyhole`), and Undo takes out what was
added, putting back the model OpenCode had where you did not change it since. A file with comments is left as it is,
since writing it again would lose them; the card shows the lines to add by hand, which also go in a project's own
`opencode.json`:

```json
{
  "provider": {
    "keyhole": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Keyhole",
      "options": { "baseURL": "http://127.0.0.1:PORT/v1" },
      "models": {
        "MODEL": {
          "name": "MODEL (Keyhole)",
          "tool_call": true,
          "limit": { "context": CONTEXT, "output": REPLY },
          "modalities": { "input": ["text", "image"], "output": ["text"] }
        }
      }
    }
  },
  "model": "keyhole/MODEL"
}
```

This is the form OpenCode 1 reads (`provider`, `npm`, `options.baseURL`), which OpenCode 2 reads too, as its guide to
moving from version 1 says; OpenCode 2's own form (`providers`, `package`, `settings.baseURL`) would stop OpenCode 1 from
starting. Fields that OpenCode 2 warns about (`attachment`, `reasoning`) are left out. `"input": ["text"]` where the
model does not see pictures, so that OpenCode does not send them.

## Claude Code

`code.sh` and the app's Claude Code button start Claude Code set up for the engine, with Keyhole's tools
([app.md](app.md)). One started by hand, from PowerShell in the project's folder, takes what `code.sh` sets:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:PORT"
$env:ANTHROPIC_API_KEY = "local"
$env:CLAUDE_CODE_MAX_OUTPUT_TOKENS = "REPLY"
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
$env:CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT = "1"
claude --model keyhole
```

## A program that starts the engine itself

`keyhole-cli`, in Keyhole's folder since 0.1.17 (typed `.\keyhole-cli` in PowerShell), does without the window
what the app does with it: for a terminal, and for a program that keeps several engines and starts the one it needs. It
is `app/cli.mjs` on a release's own Node.js; such a program does best to start `runtime\node.exe app\cli.mjs` itself (in a clone `node
app/cli.mjs`), so that the process it holds is the one that serves.

| Command | What it does |
|---|---|
| `keyhole-cli list` | the model files Keyhole runs: name, size, whether each is here (or how much of it), whether it fits this PC, its short name; below them which of those not here another program has on this PC (`--from DIR`: in that folder too), and the files of your own that the app has by a name; with `--json` as below |
| `keyhole-cli pull NAME [--from DIR] [--quiet] [--json]` | downloads a file with its drafting head and its vision file, each checked as the app checks it, and makes the head's 4-bit copy. A file that Lemonade, LM Studio or Hugging Face's tools have on this PC already is linked to and not downloaded ([app.md](app.md#models), "Files that another program has"); `--from DIR` names one more folder to find it in, and then nothing is downloaded where no part of the file is there. Before anything comes it looks whether the drive has room for all of it. Where the network drops in the middle it tries again by itself, for ten minutes, and goes on from what came; stopped, the next pull does. What it does now is said on standard error (with `--quiet` without the progress), or with `--json` as JSON lines on standard output (below). Refused while the app downloads the same file (and the app is refused while it does), and where the app's models' folder is on a drive that is not plugged in: `--models DIR` names another |
| `keyhole-cli serve [NAME] [--port N] [--ctx TOKENS] [--ram-gb N] [--presence-penalty N] [--repetition-penalty N] [--drop-old-thinking] [--no-faster-reading] [--lan] [--json]` | serves a file as the app would start it, until Ctrl+C; with `--lan` to the network's other devices too (above). Without NAME, the file the app would start. The two penalties act on the model's thinking ([modes.md](modes.md#thinking-that-goes-round-in-circles)), `--drop-old-thinking` is the app's **Keep old thinking** switched off ([modes.md](modes.md#old-thinking)) and `--no-faster-reading` its **Faster reading** switched off ([modes.md](modes.md#faster-reading); `--faster-reading` switches it on where the app's setting is off, and the engine's lines say whether the card takes it); without them the app's settings hold. `GET /health` says when the model is loaded, and so does `--json` ([below](#a-serve-as-json-lines)). One engine runs at a time: beside the app's, it waits for that one to end, and says so. A port that another program holds is said before the model is read, with that program's name. The engine's lines come through as it prints them, its `tune:` line among them where a tune could make this card faster ([setup.md](setup.md#tune-for-this-card)) |
| `keyhole-cli status [--json]` | what runs now: the model that is served, where, whether it is loaded and who started it, the app or `keyhole-cli`; another job of Keyhole's that an engine would wait for (a tune, an update); the downloads under way. With `--json` as [below](#what-runs-as-json) |
| `keyhole-cli stop [--json]` | asks the engine that `keyhole-cli serve` runs, in another terminal or for another program, to end as Ctrl+C there would, and waits until it has; that `serve` ends with status 0. Where none runs it says so, with status 0 too. The app's engine is stopped in the app |
| `keyhole-cli remove NAME [--yes] [--json]` | deletes a file, and with it what its `pull` brought that no other file here uses: its drafting head, that head's 4-bit copy, its vision file. It lists them with their sizes and what the drive gets back, and asks first; where there is no terminal to ask on, `--yes` must say it. A part that another file here has too, under its own name, stays that file's. Refused while an engine or another job runs, which may read the file, and while a part of it is being downloaded |
| `keyhole-cli tune [NAME] [--check \| --forget] [--json] [--share]` | this card's own kernel shapes for the file, kept where a session writes or reads faster with them than with the defaults: the engine's `tune` ([setup.md](setup.md#tune-for-this-card)) with the file's drafting head, warm-up and switches as `serve` takes them, at a context of 32,768 unless `--ctx` says another (a few minutes). `--check` judges a saved tune again after a driver update (under a minute), `--forget` takes it out (the defaults run). Without NAME, the file the app would start. Refused while an engine answers on the app's port or another job holds the rig, and on a laptop's battery. Its progress is short lines on standard error; with `--json` the engine's lines on standard output, every one passed through as it is (below), and a failure of the command's own (a refusal, a file that is not here, an engine that could not start or ended without its error line) written as an `error` line too, as the engine writes its own. Ctrl+C stops it and changes nothing. `--share` prints, after it, the report of the run and the link that opens GitHub's form for a new issue with it filled in (the "Tune result" template): the card, its driver, the system, Keyhole's version, the file, the verdict and the shapes kept, no path and no name |
| `keyhole-cli update [--check] [--json]` | puts the newest release of Keyhole in place in this folder, as the app's own **Update** does it ([app.md](app.md#updates)): downloaded from GitHub, checked against the SHA-256 GitHub gives for it and by its signature with the project's own key ([SECURITY.md](../SECURITY.md#the-signature-of-an-update)), unpacked, then each file moved into place, every move undone where one fails; the models' folder, the settings and what else is in the folder stay as they are, and nothing is started after it. With `--check` it only says whether a newer release is out. In a release's folder only: a clone is updated by git. Refused while the app is open, which updates itself, and while an engine or another job holds the rig: stop it first. Its progress is short lines on standard error and its outcome one on standard output; with `--json` it is JSON lines (below) |

NAME is a file's name as `list` gives it, or its short name, the word that starts it ([modes.md](modes.md)), which says
its mode too: `Qwen4-35B-A3B-UD-IQ4_XS` and `qwen4-35b-iq4xs` are one. For a person at a terminal the start that most of
them share may be left out (`UD-IQ4_XS`, `iq4xs`); a program does best to give the whole name. `nemochonk` alone is the file of NemoChonk-Nano, and `muse-glimmer` that of Muse Glimmer, that suits this PC's VRAM and RAM
([app.md](app.md#defaults-from-this-pc)), for `pull`, and for `serve` and `tune` the one of the model's files here that suits it best.

`serve` and `tune` take **a model file of your own** too, by the name it has in the app under **Use own model**
([app.md](app.md)), where it is added and taken out. Its start is the app's: the engine looks at its files first, and what
would stop its load is said. Such a name may be one of the list's as well, for the same file kept in another folder: it is
the list's file where that is here, else yours. `pull` and `remove` do not take one: Keyhole neither downloads nor deletes it.

To type it from any folder, put Keyhole's folder on the PATH; on Linux a link in a folder that is there already does as
well (`ln -s ~/Keyhole-X.Y.Z/keyhole-cli ~/.local/bin/`).

`keyhole-cli --help` lists the commands, and `keyhole-cli COMMAND --help` says more of one, its flags and an example. A
flag's value comes after it, as `--port 8099` or `--port=8099`; a context may be given as `64k`. A flag comes before the
launchers' variable of the same name ([setup.md](setup.md), "The launch scripts' switches"), that before the app's
setting, and that before this PC's own default. `--models DIR` names the folder of the models' files, in which each model
has a folder of its own.

**The Tab key.** `keyhole-cli completion bash` and `keyhole-cli completion powershell` print a script by which the shell completes
the commands, their flags and the models' names (for `pull` those not here, for the others those that are). For every
shell, the line that the script begins with goes into the shell's start file: `eval "$(~/Keyhole-X.Y.Z/keyhole-cli completion bash)"`
in `~/.bashrc`, or `& 'C:\Keyhole-X.Y.Z\keyhole-cli.cmd' completion powershell | Out-String | Invoke-Expression` in the file that `$PROFILE` names.

**Behind a proxy.** Where the environment names one as curl and git read it, `HTTPS_PROXY=http://proxy.example:3128` (with
`NAME:PASSWORD@` before the host where it wants a login), the models' downloads and Keyhole's updates go by it, the app's as
`keyhole-cli`'s, but for the hosts that `NO_PROXY` names. Nothing else does: what is said on this PC stays on it, and the
model's web tools and MCP servers go out as before. A release's Node.js does this by itself; in a clone your own has to know
it (22.22 and 26.13 do; one that does not goes direct).

A command's result goes to standard output, everything else it says to standard error. **The exit status** means the same
on every command:

| Status | What it means |
|---|---|
| 0 | it did what was asked: a `serve` that was asked to stop, a `tune` whatever it found, an `update` with the newest release in place, there already or only looked for (`--check`) |
| 1 | it failed, was refused, or was stopped before its end, and standard error says why; a `serve` whose engine ended by itself; an `update` leaves the folder as it was |
| 2 | it did not understand its command line, and did nothing: standard error names the word, and what was likely meant |

**Stopping.** Ctrl+C or SIGTERM asks a command to stop, and a second one ends it at once; one whose reader is gone (its
standard output closed) stops as if asked. A program on Windows, which has no signals, asks a command it started by
Ctrl+Break to its process group (Python's `CREATE_NEW_PROCESS_GROUP` and `CTRL_BREAK_EVENT`), or a `serve` by `keyhole-cli
stop`. A `serve` that is ended hard leaves no engine behind: on Windows the engine ends with it, in the middle of the GPU's
work, and elsewhere a watcher stops the engine about a second later.

`list --json` gives `version`, `folder` (where the models' files are), `own` (below) and `models`, each with:

| Field | What it says |
|---|---|
| `name` | what `pull` and `serve` take, and the model's id in `GET /v1/models` once it is served |
| `family`, `quant` | the model, and what the file's weights are packed in |
| `size`, `installed`, `bytes_here` | its bytes, whether all of it is in the folder, and how many of them are, a download's part included |
| `found_in` | only where another program has all of a file that is not in the folder: that program's folder in words, or the one `--from` names; a `pull` links to it |
| `url`, `made_from` | its repository on Hugging Face; or no `url` and the name of the file it is made from on this PC, which `pull` makes |
| `context`, `context_max` | the tokens of context a `serve` of it takes unless told, and the most it takes |
| `ram_gb`, `fits` | the RAM it locks for experts at most, in GB (less where the load finds that VRAM holds every expert), as the app reckons it: from the app's last load of the file at that context on this PC, where there was one, else from this PC's parts; whether VRAM and RAM hold all of them at that context, so that no token waits for the drive |
| `nearly`, `loads`, `about` | only where there is something to say: `nearly` is true where a file of NemoChonk-Nano does not fit and VRAM and RAM hold all but the experts used least, so that a token seldom waits for the drive; `loads` is false where this PC has not the VRAM or the RAM to load one at that context, and `why` says what is missing or the longest context at which it does (a `pull` of it says so too, and brings it all the same); `about` says which PC a file is for, and what it says of a file's quality is by its makers' own tests |
| `modes` | the word that starts it in each of its modes ([modes.md](modes.md)); its name alone starts the first |

`own` lists the files of your own, apart from the others: each with `name` (what `serve` takes, and the served model's id),
`path`, `installed` (whether the file is there now), `family` (null until the engine has checked it once), and `context`,
`context_max` and `ram_gb` as above.

## The progress of a pull, as JSON lines

`keyhole-cli pull NAME --json` says what the pull does as one JSON object a line on standard output, for a program that
shows a model's download: first every file the pull covers, with its exact size, then each file's steps and bytes as
they go, then one line that ends it. Nothing else is written on standard output; an error's words go to standard error
too. The exit status is the one without the flag: 0 when the pull is done, 1 when it failed or was stopped (Ctrl+C,
SIGTERM), 2 for a command it does not take (said on standard error, with no JSON).

A pull covers the file named; then the extras a start of it uses, its drafting head and its vision file; then, for the
files with 4- and 5-bit experts, the drafting head's 4-bit copy, made on this PC from the head. A file made on this PC
(`made_from` in `list --json`) comes after the file it is made from. A file in several parts counts here as a file a
part: each part is a file on the drive, downloaded and checked by itself.

Every line has `event`. A line about one file has `index` (from 1, in the pull's order), `file_count`, `name` (the
file's name on the drive) and `item` (the name `list` gives the file it is a part of). Every line from `start` to `done`
has `bytes_done` of `bytes_total`: the bytes of all the pull's files, the extras included. `bytes_done` counts a file
that is here already, a download's part that is here already (the download goes on from its end), a download's bytes as
they come, and a file made on this PC once it is made; `bytes_total` stays what `start` said. Every such line has
`files_done` too: the files finished of `file_count`, those here already counted from `start` on, as their bytes are.

| `event` | When | Its fields besides those above |
|---|---|---|
| `start` | first, once | `version` (Keyhole's), `model`, `mode` (the start's word), `folder` (the models' folder), `file_count`, `bytes_to_download` (the bytes still to come from the network), and `files`, each with `index`, `name`, `item`, `role`, `required`, `how`, `bytes`, `bytes_done` and `path` (where it is, or goes) |
| `downloading` | a file's bytes coming: at its start, then about every 0.5 s while bytes come, and once more with `done` equal to `total` when all of it has come | `done` and `total`: the file's bytes here and all of them, `unit` (`bytes`), `rate` (bytes a second, over the last second; 0 in a download's first second). Where the network ended the download and it is tried again: `retry_in` (the seconds until then) and `why` (words to show), with a `rate` of 0; the lines after it go on from the same bytes |
| `checking` | the file's SHA-256 read and compared with the catalog's, after its download or its make: at its start, then about every 0.5 s | `done` and `total`: the bytes read and the file's, `unit` (`bytes`) |
| `making` | a file made on this PC by the engine: at its start, then about every 0.5 s while the engine says it goes on | `done` and `total`: the tensors written and all of them, as the engine says them (0 of 0 until its first), `unit` (`tensors`) |
| `file_done` | a file whose bytes are all here, in the pull's order | `how`: `present` (here already, left as it is and not read again), `downloaded`, `linked` (to the same bytes here, under another file's name or in another program's folder; those of another program are read in `checking` first), `copied` (from another program's folder on another drive, where no link could be made; its bytes come as `downloading`) or `made`; `bytes` |
| `file_failed` | a file that the pull goes on without (`required` false: the head's 4-bit copy) could not be made | `required`, `message` (why) |
| `done` | last, when the pull is done | `model`, `file_count`, `failed` (the names of the files of `file_failed`, whose bytes `bytes_done` lacks), `exit_code` (0) |
| `error` | last, when the pull failed or was stopped | `message` (words to show), `stopped` (true where it was asked to stop: the next pull goes on from what came), the `index`, `file_count`, `name` and `item` of the file it was at where there was one, `exit_code` (1) |

In `start`'s `files`, `role` is `model` (the file named), `source` (a file the file named is made from), `head` (a
drafting head) or `vision`; `required` is false for what the pull goes on without; and `how` is what the pull does with
it: `present` (here already), `download`, `update` (an earlier release of it is here: downloaded over it), `link` (to the
same bytes here, under another file's name or in another program's folder) or `make`. Where another program's file turns out to have other bytes, that part
is downloaded after all, beyond `bytes_to_download`. `from`, only with a `link` to another program's file, is that program's folder in words, or the folder that `--from` names. `bytes` is the file's size on the drive where it is here, else
its size in the catalog, which a download or a make reaches exactly. A pull whose files are all here gives `start`, a
`file_done` for each, and `done`.

These lines are of `app/tests/cli.mjs`'s repository, which sends zeros in place of the file (so its check fails), for a
pull of Flash-Next's 4-bit file whose first part had 3 MB here already; `start`'s `files` and the folder are cut short:

```json
{"event":"start","version":"0.1.20","model":"Qwen3.8-Flash-Next-IQ4_NL","mode":"qwen","folder":"...","file_count":4,"files_done":3,"bytes_done":104857319328,"bytes_total":104865264896,"bytes_to_download":7945568,"files":[{"index":1,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","role":"model","required":true,"how":"download","bytes":10945568,"bytes_done":3000000,"path":"..."},...]}
{"event":"downloading","index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","done":3000000,"total":10945568,"unit":"bytes","rate":0,"files_done":3,"bytes_done":104857319328,"bytes_total":104865264896}
{"event":"downloading","index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","done":7370069,"total":10945568,"unit":"bytes","rate":3079682,"files_done":3,"bytes_done":104861689397,"bytes_total":104865264896}
{"event":"downloading","index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","done":10945568,"total":10945568,"unit":"bytes","rate":2918487,"files_done":3,"bytes_done":104865264896,"bytes_total":104865264896}
{"event":"checking","index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","done":0,"total":10945568,"unit":"bytes","files_done":3,"bytes_done":104865264896,"bytes_total":104865264896}
{"event":"error","message":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf is not the file expected (its SHA-256 differs), so it was deleted: start the download again","stopped":false,"index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","exit_code":1}
```

A download that the network cut, tried again two seconds later from what had come (the same repository, which cuts its
first answer there):

```json
{"event":"downloading","index":1,"file_count":4,"name":"Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002.gguf","item":"Qwen3.8-Flash-Next-IQ4_NL","done":1641837,"total":10945568,"unit":"bytes","rate":0,"retry_in":2,"why":"the connection to huggingface.co was cut","files_done":3,"bytes_done":104855961165,"bytes_total":104865264896}
```

A pull that ends well ends so (UD-IQ4_XS with its extras here, the head's 4-bit copy made by a stand-in of the engine,
whose bytes are not the file's):

```json
{"event":"file_done","index":4,"file_count":5,"name":"mmproj-F16.gguf","item":"mmproj-F16","how":"present","bytes":899283200,"files_done":4,"bytes_done":34942629888,"bytes_total":36012500448}
{"event":"making","index":5,"file_count":5,"name":"mtp-Qwen4-35B-A3B-Q4_0.gguf","item":"mtp-Qwen4-35B-A3B-Q4_0","done":2,"total":3,"unit":"tensors","files_done":4,"bytes_done":34942629888,"bytes_total":36012500448}
{"event":"file_failed","index":5,"file_count":5,"name":"mtp-Qwen4-35B-A3B-Q4_0.gguf","item":"mtp-Qwen4-35B-A3B-Q4_0","required":false,"message":"the file made is not the bytes expected (its SHA-256 differs), so it was deleted: the engine's make of head-q4 did not match this PC's source","files_done":4,"bytes_done":34942629888,"bytes_total":36012500448}
{"event":"done","model":"Qwen4-35B-A3B-UD-IQ4_XS","file_count":5,"files_done":4,"bytes_done":34942629888,"bytes_total":36012500448,"failed":["mtp-Qwen4-35B-A3B-Q4_0.gguf"],"exit_code":0}
```

Without `--json` the lines on standard error say it for a person: first what will be downloaded and how much, then on a
terminal one line, written over, of what the pull does now, with how much of all it has and the time left; into a pipe or a
file a line when the file or its step changes and every 2 s, and with `--quiet` none of these.

## A serve, as JSON lines

`keyhole-cli serve NAME --json` says how a serve stands as one JSON object a line on standard output, for a program that
starts the engine and waits for it: no polling, and no reading of the engine's own lines, which go to standard error then.
Words for a person go there too. The last line is `done` or `error`.

| `event` | When | Its fields |
|---|---|---|
| `start` | first, once the command is understood and the file is found here | `version` (Keyhole's), `model` (the id `GET /v1/models` will give), `mode` (the start's word; `own` for a file of your own), `url` (of OpenAI's API, with `/v1`), `port`, `context` (tokens), `ram_gb` (the most RAM it locks for experts), `lan` (null; with `--lan` `url` and `key`, for the network's other devices: the key is said here and nowhere else), `without` (the names of the extras that are not here, which `pull` brings; `mtp` for the drafting head's own file of a model of your own) |
| `waiting` | another engine or job of Keyhole's runs on this PC, and this start waits for its end | `for` (what runs, in words) |
| `loading` | the engine was started; a second time where it ended as it loaded with Faster reading on, and was started again without it | `pid` (its process) |
| `ready` | the model is loaded: requests are answered from here on | `model`, `url`, `context` |
| `done` | last, when it was asked to stop: Ctrl+C, SIGTERM, `keyhole-cli stop` | `model`, `stopped` (true), `exit_code` (0) |
| `error` | last, when it could not start, or the engine ended by itself | `message` (words to show; the engine's own last ones where it ended), `stopped` (false), `exit_code` (1) |

These lines are of the scripted engine of the checks (`keyhole-cli serve qwen4-35b-iq4xs --ctx 65536 --port 8099 --json`, the
file here without its extras, ended by `keyhole-cli stop`):

```json
{"event":"start","version":"0.1.26","model":"Qwen4-35B-A3B-UD-IQ4_XS","mode":"qwen4-35b-iq4xs","url":"http://127.0.0.1:8099/v1","port":8099,"context":65536,"ram_gb":11,"lan":null,"without":["mtp-Qwen4-35B-A3B-Q8_0","mmproj-F16"]}
{"event":"loading","pid":35868}
{"event":"ready","model":"Qwen4-35B-A3B-UD-IQ4_XS","url":"http://127.0.0.1:8099/v1","context":65536}
{"event":"done","model":"Qwen4-35B-A3B-UD-IQ4_XS","stopped":true,"exit_code":0}
```

## What runs, as JSON

`keyhole-cli status --json` gives one JSON object on standard output, and the status 0 whatever runs:

| Field | What it says |
|---|---|
| `version` | Keyhole's |
| `engine` | null where no engine runs, else `state` (`starting` until it answers, `loading`, `ready`, or `busy` while a request is with the model), `model`, `url` (with `/v1`), `port`, `context` (tokens), `lan` (whether the network's other devices were let in at its start), `by` (`keyhole-cli`, `app`, or null for one that was started by a script or from another folder of Keyhole, which has no `lan`, `pid` and `since`), `pid` (the process of the `serve` or the app that holds it) and `since` (when it was started, UTC) |
| `job` | null, or another job of Keyhole's that a `serve` would wait for: `what` (in words) and `pid` |
| `downloads` | each file that the app or a `pull` downloads now: `name`, `item` (the name `list` gives the file it is a part of), `bytes_done`, `bytes_total` and `pid` |

`keyhole-cli stop --json` gives one line: `{"event":"done","model":"...","stopped":true,"exit_code":0}`, `stopped` false (and
`model` null) where none ran.

`keyhole-cli remove NAME --yes --json` gives one line too: `event` (`done`), `model`, `folder`, `removed` (the paths of the
files deleted), `freed` (the bytes the drive gets back) and `exit_code` (0).

**A failure has one shape** on every command that takes `--json`: the line `{"event":"error","message":"...","stopped":false,"exit_code":1}`,
last on standard output, `message` in words to show and `stopped` true where a stop was asked, with the same words on
standard error. A command line that is not understood (status 2) has no such line.

Later versions may add fields to what `--json` gives, and lines with another `event`; none is renamed or taken out. So a
program skips what it does not know.

## The progress of a tune, as JSON lines

`keyhole-engine tune MODEL --json` ([setup.md](setup.md#tune-for-this-card)), and `keyhole-cli tune NAME --json` which
passes its lines through, says what the tune does as one JSON object a line on standard output, for a program that shows
it, as `pull --json` does (`keyhole-cli` adds an `error` line of its own where it fails before or around the engine: then
the last line is always `done` or `error`); what its two parts print goes to
`tune-last.log` beside the tune file, and nothing else to standard output. The exit status is 0 when the tune ended
(whatever it found), 1 when it failed.

Every line has `event`; the lines between `start` and the verdict have `step` (1 the search, 2 the verdict; with
`--check`, 1 the verdict) of `steps`.

**A second judging.** Where writing, reading or the long pieces clearly lost and another of them clearly gained, the
verdict judges once more, with only the shapes of the parts that gained over the defaults, and keeps them where they still
gain and nothing clearly loses. It adds one step, which no line before it announces: its `deciding` lines have `step` 3 of
`steps` 3 (with `--check`, 2 of 2) and `again` true, and count `done` from 0 to a `total` of their own. A program that
draws the progress takes `steps` from each line, not from `start`. There is one `verdict` line all the same, of the second
judging, with the first in its `first`. A stop during it changes nothing, as at any other time.

**Shapes with other bits.** A shape must give the bits of the kernel as built. Where those that were found do not, or a default of the card does not,
the verdict loads the model again, once or more, to find which ([setup.md](setup.md#tune-for-this-card)). The `deciding` lines of such a load
have `bits` true and count `done` from 0 to a `total` of their own, in the step they are in; the session's lines follow. The `verdict` line then has the entries
that were left out in `left_out`, and in `odd_defaults` the defaults that the search found to give other bits.

| `event` | When | Its fields besides those above |
|---|---|---|
| `start` | first, once | `version`, `model`, `card` (`name`, `vendor` and `device` by their PCI numbers, `driver`, `subgroups`: the threads of a subgroup whose operations the kernels use, 0 where they use none), `mode` (`tune` or `check`), `said` (a sentence to show) |
| `searching` | the search's kernels: at its first and last, and about every 0.5 s between | `done` and `total`, `unit` (`kernels`) |
| `deciding` | the verdict's session: likewise | `done` and `total`, `unit` (`tokens`, read and written); `total` grows where the session goes on (a part undecided after a judgment): each round more adds its tokens, up to four times the session's rounds; `again` (true) on the lines of a second judging alone; `bits` (true) on those of a load that compares the shapes' bits and times nothing |
| `verdict` | once the verdict is in | `state`: `tuned` (shapes kept), `checked` (the defaults are best here), `none` (nothing written: could not tell, as a part's interval still spanned 2% where the session ended, or every shape gave other bits) or, of `--check`, `forgotten` (nothing of the tune was left to judge: every kernel it named changed since, or the defaults it found best are no longer the engine's; its entry is taken out of the file and the defaults run); `writes` and `reads`, each with `gain` and `noise` (fractions of the GPU's time; the noise is the half width of the gain's interval), `runs`, `kept` (its shapes are kept: false for a part that gained while another clearly lost) and `decided` (its gain told from 2%, either way), with `runs` 0 where no session ran; `long`, the same of the long pieces where the session judged the placed kernels' shapes on them, else null; `extensions` (the rounds the session went on for, 0 where it did not or none ran) and `long_extensions` (its long rounds' likewise); `kept` (the entries kept); `said`; `searched` (`kernels`, `seconds`, `proposed`), null where no search ran (`--check`); and `first`, null where the verdict judged once: else what the first judging, with every shape in place, found, its `writes`, `reads`, `long`, `extensions` and `long_extensions` as above, `kept` there saying which parts' shapes were judged again; `left_out`, the entries that gave other bits in the session, with the others of their kernels, and were not judged; and `odd_defaults`, the entries of the card's defaults that the search found to give other bits than their kernels as built (both empty lists where there are none) |
| `done` | last, when it ended | `state`, `said`, `exit_code` (0) |
| `error` | last, when it failed or was stopped | `message`, `stopped` (true where a stop was asked: Ctrl+C, or the file `KEYHOLE_STOP` names; the tune waits for its part to end first), `exit_code` (1) |

`--forget` gives `done` alone, with `state` `forgotten`; where the tune file did not read, its `said` says that it was
kept as `tune.json.bad` and written anew, every tune in it gone. A run on the reference PC, its progress cut to the first and last
lines, is in [results/tune.md](../results/tune.md#tune-for-this-card-keyhole-engine-tune-on-the-reference-pc).

## The progress of an update, as JSON lines

`keyhole-cli update --json` says what an update of Keyhole does as one JSON object a line on standard output, for a
program that keeps Keyhole up to date; with `--check` it says whether a newer release is out and changes nothing. The
last line is always `done` or `error`; an error's words go to standard error too. The question to GitHub carries nothing
about the PC or the person, and GitHub answers some 60 such questions an hour from one address: a look once a day is
enough.

| `event` | When | Its fields |
|---|---|---|
| `start` | first, once GitHub has answered | `version` (the one in this folder), `latest` (the newest release's), `newer` (whether that one is later), `can` (whether this command can put it here: a release's folder, and a file with a checksum and a signature), `bytes` (its download's size), `page` (its page on GitHub), `notes` (its notes, Markdown) |
| `downloading` | at its start, then about every 0.5 s, and once all of it has come | `name` (the release's file), `done` and `total`, `unit` (`bytes`), `rate` (bytes a second since the line before) |
| `checking` | its SHA-256 compared with GitHub's, and its signature checked with the project's key | `name` |
| `unpacking` | the release unpacked beside the files that run | `name` |
| `installing` | its files moved into place | `latest` |
| `done` | last, when it ended | `version` (the one in this folder now), `updated` (whether it changed), `was` (the version before, where it did), `exit_code` (0) |
| `error` | last, when it failed, was refused or was stopped | `message`, `stopped` (true where a stop was asked), `exit_code` (1) |

A release without a signature, or with one that is not the project's for that file, ends with `error` before anything is
unpacked, and the folder stays as it was; no flag turns the check off. Its `message` is a sentence to show, as in this
line of a copy whose release's file was replaced for the check:

```json
{"event":"error","message":"Keyhole 0.1.25 was not installed, because the signature beside its file (Keyhole-0.1.25-windows-x64.zip.sig) is not the project's for that file, so the project may not have made it. The version here stays as it is; the release's page has the file for those who want to look at it","stopped":false,"exit_code":1}
```

An update whose release was checked and unpacked before (its moves failed then) goes from `start` to `installing`. On Windows the
old version's Node.js, which ran the command, stays in `.update` until the next `serve`, `update` or start of the app,
which deletes it. Should the PC lose power while the files are moved, `Keyhole.exe` started once finishes the update.

These lines are of a copy of 0.1.24's folder that said it was 0.1.23, updated from GitHub in 24 s on the reference PC
(the notes cut, most of the download's 44 lines left out):

```json
{"event":"start","version":"0.1.23","latest":"0.1.24","newer":true,"can":true,"bytes":50247071,"page":"https://github.com/iTroy0/Keyhole/releases/tag/v0.1.24","notes":"## What changed..."}
{"event":"downloading","name":"Keyhole-0.1.24-windows-x64.zip","done":0,"total":50247071,"unit":"bytes","rate":0}
{"event":"downloading","name":"Keyhole-0.1.24-windows-x64.zip","done":915668,"total":50247071,"unit":"bytes","rate":1644423}
{"event":"checking","name":"Keyhole-0.1.24-windows-x64.zip"}
{"event":"unpacking","name":"Keyhole-0.1.24-windows-x64.zip"}
{"event":"installing","latest":"0.1.24"}
{"event":"done","version":"0.1.24","was":"0.1.23","updated":true,"exit_code":0}
```

## What was checked

The settings are those each program's own documentation gives (read in December 2026), and `code.sh`'s for Claude
Code, whose sessions on the engine are recorded in [results/clients.md](../results/clients.md#what-a-coding-client-asks-of-the-engine). VS Code's
gateway was run against the engine by a user, who found that the engine's `GET /v1/models` lacked the context's length
under the names it reads; it gives them since. OpenCode's settings as Keyhole writes them were checked against
OpenCode 2.5.1's source (how it finds its files and reads a version 1 provider), and the writing and Undo by
`app/tests/opencode.mjs` and `app/tests/app-page.mjs`; OpenCode itself was not run against the engine. Cline, Continue,
Aider and OpenCode were not run against the engine for this page: how fast each is and how well the model does with its
prompts and tools is not measured.

`keyhole-cli serve` was run on the reference PC with UD-IQ4_XS at a context of 32,768. While the engine read a prompt of
12,307 tokens and wrote 600, `GET /health` and `GET /v1/models` were asked every 100 ms: 188 answers, all 200, the slowest
after 2.2 ms. Release 0.1.16 has no `/health`, and names its model only once the reply has ended. `app/tests/cli.mjs` checks the commands with a
scripted engine, on Windows and on Linux; no program that keeps several engines was run with them. `serve --json`, `status`,
`stop`, `remove` and the tries of a `pull` after a cut were run with that engine and a stand-in of the network alone, by hand
in Windows' cmd, Windows PowerShell 5.1, PowerShell 7 and Git Bash and in bash on Ubuntu 26.04 (WSL). With the real engine `serve --json`, `status` and
`stop` were run once on the reference PC (UD-IQ4_XS at a context of 65,536: the wait behind another job, the load, a request answered, a clean end); a real
download that was cut was not tried. It checks `pull --json` with a stand-in of the
repository that sends zeros: the lines all JSON and in order, a download stopped and then gone on from its part with its
bytes adding up to the totals, files here already, a make's steps, a failure's line and status. No `pull --json` has
downloaded a model from Hugging Face yet, so a check that passes and a `file_done` of a download were not seen.

`keyhole-cli serve --lan` was run there too, and asked at this PC's own address in the network, which the engine takes for
another device's: 401 without the key and with a wrong one, on `/health` and `/v1/models` alike; with it, both APIs
answered. A streamed prompt of 12,552 tokens was read and answered in 9.5 s, one line `: working` after 5 s. No second
device was used.

### Experimental native JSON constraints

A build with `cargo build --release --offline --manifest-path engine/Cargo.toml --features structured-json` and
`KEYHOLE_STRUCTURED_JSON=1` enables native constraints for NemoChonk-Nano's
OpenAI Chat Completions requests with `response_format` of type
`json_object` or `json_schema`. Ordinary requests and the default engine
still follow the existing sampling path. The capability is advertised as
`keyhole.structured_json: true` in `/v1/models` only when enabled. The experiment rejects incompatible
formats, custom stop sequences, tools, prefilled assistant replies and logprobs (the
reported probability distribution would otherwise be the unconstrained one).
Only the final text is JSON-constrained; thinking uses the normal sampler.
The experiment uses llguidance's byte tokenizer and strict schema grammar;
its supported schema subset and property order are documented upstream.
A token limit can still truncate JSON and is reported as `length`, not
successful completion. The grammar does not turn corrupt model logits into a
valid token. A row with no finite model score, NaN or positive infinity fails
the request with `engine_invalid_logits`; following generation requests return
503 `engine_restart_required` until the operator restarts the engine. A valid
model row with no finite grammar-compatible token fails that request instead.
The /v1/models capability describes support at load time, not health. No
unconstrained fallback or automatic restart. This is not a tool-arguments grammar.
