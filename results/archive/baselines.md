# llama.cpp on this PC: the numbers to beat

Status: the engine no longer runs gpt-oss (gpt-oss-20b, gpt-oss-120b) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone.

**Status:** llama.cpp build b12675 on this PC, measured on 2026-11-24: gpt-oss-20b all in VRAM (the control) and gpt-oss-120b with llama.cpp's defaults, the speeds the engine is compared with in [engine.md](engine.md). One build, one PC, gpt-oss models only. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

Measured 2026-11-24. llama.cpp build b12675 (commit c212d25a), prebuilt from
https://github.com/ggml-org/llama.cpp/releases/tag/b12675, unpacked under `tools/llama.cpp/`:

| Zip | sha256 (matches the digest GitHub lists) |
|---|---|
| `llama-b12675-bin-win-vulkan-x64.zip` | `b3285ef7e298fb292b971b79c3bad9a50ea79c470b1e83721dd0ebf4783d71a5` |
| `llama-b12675-bin-win-rocm-10.0-x64.zip` | `4cf637cffcd42fe2b13872d2e4be6a1f3241be8e5ba6fe85ab4f04ac41d44a0e` |

The ROCm build needs `hipblas.dll`, which its zip does not ship. AMD's HIP SDK is not
needed: the PyTorch ROCm install already has it. Put
`.venv-rocm\Lib\site-packages\_rocm_sdk_libraries\bin` and `..\_rocm_sdk_core\bin` on PATH
and `--list-devices` shows `ROCm0: AMD Radeon RX 7900 GRE`.

## gpt-oss-20b, the control that fits in VRAM (Rule 2)

| Where the model is | Build | Generation | Prompt processing | Command |
|---|---|---|---|---|
| All in VRAM | Vulkan | **153.28 ± 0.45 tok/s** | 4056 ± 180 tok/s | `llama-bench -m M20 -ngl 99 -p 512 -n 128 -r 3` |
| All in VRAM, the 16 chat prompts | Vulkan | **147.38 tok/s** (6247 tokens) | | `llama-server -m M20 -ngl 99 -c 4096 -np 1 --port 8090`, then `lab/chat.py` |
| All in VRAM | ROCm | 127.17 ± 4.34 tok/s | 3951 ± 142 tok/s | same `llama-bench`, ROCm build |
| All in RAM, CPU only, 8 threads | CPU | **20.37 ± 0.54 tok/s** | 86.15 ± 1.72 tok/s | same `llama-bench`, no GPU backend loaded |

Vulkan is the faster GPU build here, so Vulkan is the control.

What these say about this PC, with 2.575 GB of weights read per token (`results/archive/targets.md`):

- **VRAM: 395 GB/s of weights** (153.28 x 2.575). rigprobe's naive GEMV gets 139 GB/s, so
  that number was a floor 2.8x too low. Reading weights from VRAM is not what limits us.
- **RAM on the CPU: 52.5 GB/s of weights** (20.37 x 2.575). RAM read bandwidth is 57.4 GB/s
  (`results/rig.json`), so llama.cpp's CPU path runs at 91% of memory bandwidth. Here the
  thesis holds as stated: speed is bandwidth over bytes read.

## gpt-oss-120b, 63 GB on 16 GB VRAM + 32 GB RAM

| Setup | Generation | Prompt processing | Command |
|---|---|---|---|
| Defaults, first start | 6.15, 6.26, 6.64, 7.81 tok/s over 4 prompts: **6.61 tok/s** overall | 2.5 to 3.3 tok/s | `llama-server -m M120 -c 4096 -np 1 --port 8090`, then `lab/chat.py URL OUT 4` |
| Defaults, second start (file partly in the OS cache) | 7.81, 7.03, 8.25, 8.86, 11.10, **12.05 tok/s** over 6 prompts: 8.73 tok/s overall, still rising when stopped | 2.6 to 3.1 tok/s | same, 16 prompts asked, stopped after 6 |
| Defaults, third start, 12 prompts in a row (the evening of 2026-11-24) | 8.48, 7.84, 8.69, 9.33, 11.53, 11.89, 6.01, 10.31, 5.84, 7.43, 10.29, 8.60 tok/s: **8.35 tok/s** overall (4497 tokens in 538.4 s) | 2.3 to 3.7 tok/s | same, `lab/chat.py URL OUT 12` |
| MoE expert cache, experts in host memory | 1.65 tok/s (1 prompt, 400 tokens) | 2.2 tok/s | `llama-server -m M120 -ngl 99 --cpu-moe --moe-cache-mib 6000 -c 4096 -np 1 --port 8090` |

- **Defaults run at 8.4 tok/s, between 6 and 12 depending on the prompt, and do not warm
  up further.** llama.cpp puts what fits in VRAM and leaves the rest as the
  memory-mapped file; Windows' file cache keeps recently used expert pages in RAM. The
  second start was cut at 6 prompts and read as "still rising". The third start, 12
  prompts and 16 minutes, shows it was not: prompts 5 and 6 are the fast ones in both
  runs (11.1 and 12.05 then, 11.5 and 11.9 now), and the six prompts after them average
  7.6 tok/s against 9.3 for the first six. The file is 63 GB and RAM is 32: the cache
  cannot hold what the next prompt needs, whatever came before.
- On the first three prompts alone, the ones the engine is timed on: 1200 tokens in
  144.2 s, **8.3 tok/s**.
- Prompt processing stays at 2.3 to 3.7 tok/s on every prompt of the run: 25 to 40
  seconds for 80 to 117 tokens.
- Not checked in the third start: which other programs used the GPU meanwhile. Its
  numbers match the second start's on the same prompts. The server prints a hint that
  was not followed, as tuning is not our deliverable ("tensor overrides to CPU are used
  with mmap enabled - consider using --load-mode none"); without the memory-mapped file,
  61 GB of experts would have to fit in 32 GB of RAM.
- Defaults held 12.5 GB of VRAM plus 1.7 GB of shared GPU memory, a 22.4 GB working set,
  and left 0.4 GB of RAM free. Prompt processing is slow (about 3 tok/s, 30 s for a
  90-token prompt): every prompt touches many experts at once.
- The expert cache is slower here, not faster. It keeps every expert in host memory, and
  61 GB of experts do not fit in 32 GB of RAM, so they page. `--moe-cache-mib 9000` failed
  to start ("failed to allocate buffer for MoE cache"); 6000 started. One prompt was enough
  to see it; the run was stopped there.
- Raw output: `results/archive/baselines/`.

Not tried: `--moe-cache-cpu-share`, other `-ngl` values, the ROCm build on 120b. Tuning
llama.cpp is not our deliverable; these two are its defaults and its headline feature.
