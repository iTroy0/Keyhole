# The archive of records

Records and data about models the engine no longer runs. They are kept as they were written: they
are the history of how the engine came to be, and the numbers in them were measured. The engine
today runs Qwen3.8-Flash-Next and Qwen4-35B-A3B (with its uncensored copy) only.

The commands inside these records name paths and commands of their time (`engine chats`,
`lab/gptoss.py`, `--small-ram` and others), which may no longer exist. A record's own links and the
paths of its data files were updated to this folder; the code they ran was not kept. How to read
the records in general is in [../README.md](../README.md).

## gpt-oss-20b and gpt-oss-120b (the engine's first target)

| file | what it holds |
|---|---|
| [engine.md](engine.md) | the engine's own measurements on both models, from the first kernels to speed, never waiting, `engine serve` and context limits |
| [targets.md](targets.md) | what the real targets read per token, from the GGUF headers |
| [reference.md](reference.md) | whether the lab's gpt-oss reference is right (against transformers and llama.cpp) |
| [baselines.md](baselines.md), `baselines/` | llama.cpp on this PC (the numbers to beat), and its raw output |
| [tiers.md](tiers.md), `tiers-120b-chat.txt`, `tiers-engine.txt` | where each expert of gpt-oss-120b is when a token needs it: the replay of recorded routing, and its outputs |
| [prebuild.md](prebuild.md), `missing-120b.txt` | five checks made before the engine was built |
| [quality.md](quality.md) | the task yardstick: is the big model better than the small one |
| [sim.md](sim.md) | the simulator of the tier rules and how close it comes |
| [shrink.md](shrink.md) | smaller experts: what is free and what fewer bits cost |
| `traces/` | routing traces of gpt-oss (numpy) and the chats they were recorded on |

## Ornith-1.5-35B-A3B and Ornith-1.5-122B (discontinued)

| file | what it holds |
|---|---|
| [ornith.md](ornith.md) | the lab's reference against llama.cpp, the engine's runs on both models, their long context, server, text side and pictures |
| [ornith-draft.md](ornith-draft.md) | the 35B-A3B's drafting block: what it drafts, what a pass costs, what it would give |

The K-quant kernels these records measured are still in the engine (they read unsloth's files of
Qwen4-35B-A3B); their record, [../writing.md](../writing.md#kernels-for-q4_k-and-q6_k), stays with the current ones.

## OLMoE-1B-7B (the first studies)

| file | what it holds |
|---|---|
| `frontier.csv` | the sweep of bytes read a token against how far the output moves, per trick (made by `lab/archive/frontier.py`) |

The scripts of the lab's first studies are in [../../lab/archive/](../../lab/archive/README.md).

## The variables of that time

The commands in these records, and in the older sections of some current ones, name these files as
the records' [README](../README.md) names the current ones (`MAIN` is the checkout's root):

```
M20=$MAIN/models/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf
M120=$MAIN/models/gpt-oss-120b-GGUF/gpt-oss-120b-MXFP4.gguf
M27=$MAIN/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q3_K_XL.gguf             # the control that fitted in VRAM; llama.cpp only
MORN=$MAIN/models/Ornith-1.5-122B-GGUF/Ornith-1.5-122B-Q4_K_M.gguf        # Ornith-1.5-122B (qwen35moe), 76 GB
MORN35=$MAIN/models/Ornith-1.5-35B-A3B-GGUF/Ornith-1.5-35B-Q4_K_M.gguf    # Ornith-1.5-35B-A3B (qwen35moe), 22 GB
VORN=$MAIN/models/Ornith-1.5-122B-GGUF/mmproj-Ornith-1.5-122B-BF16.gguf   # Ornith-1.5-122B's vision part
VORN35=$MAIN/models/Ornith-1.5-35B-A3B-GGUF/mmproj-Ornith-1.5-35B-BF16.gguf   # Ornith-1.5-35B-A3B's vision part
```

## Earlier states of pages that are kept current

| file | what it holds |
|---|---|
| [now-qwen4-35b-to-0.1.7.md](now-qwen4-35b-to-0.1.7.md) | the Qwen4-35B-A3B section of [../../docs/benchmarks.md](../../docs/benchmarks.md) as it stood on 2026-12-10: the rounds of 2026-12-05 to 2026-12-10, each with its builds and tables |
