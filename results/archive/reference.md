# Is our gpt-oss reference right?

Status: the engine no longer runs gpt-oss (gpt-oss-20b, gpt-oss-120b) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone.

**Status:** A check of the lab's gpt-oss reference (2026-11-24, gpt-oss-20b): its math against transformers, and the whole against llama.cpp. The reference holds; the file also records that about 0.02 KL is the noise floor between correct implementations. gpt-oss-120b was not checked. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

`lab/gptoss.py` runs gpt-oss straight from the GGUF file: MXFP4 experts and Q8_0 attention
decoded to fp32 where they are used, all math in fp32. Two checks, 2026-11-24, on
gpt-oss-20b.

## 1. The math, against transformers: exact

```
.venv-rocm\Scripts\python lab/gptoss.py reference models/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf
first 2 layers, 300 tokens: relative error against transformers 1.07e-06
```

The first two layers (one with the 128-token sliding window, one without) are loaded into
transformers' `GptOssModel` with the same weights, both in fp32, 300 tokens so the window
is exercised. The check is sensitive: a window of 127 instead of 128 gives 7.95e-03, and
llama.cpp's YaRN rounding gives 8.93e-03. It does not test how the file is unpacked.

## 2. The whole thing, against llama.cpp: as close as llama.cpp is to itself

WikiText-2 test, 16 chunks of 512 tokens, the 4080 positions llama.cpp scores (second half
of each chunk). llama.cpp is build b12675.

```
.venv-rocm\Scripts\python lab/gptoss.py text results/cache/wikitext2-test.txt
llama-perplexity -m MODEL -f results/cache/wikitext2-test.txt -c 512 --chunks 16 -ngl 0 -dev none -fa off -ctk f32 -ctv f32 -t 8 --save-all-logits results/cache/gpt-oss-20b-wikitext-cpu.logits
llama-perplexity -m MODEL -f results/cache/wikitext2-test.txt -c 512 --chunks 16 -ngl 99 --save-all-logits results/cache/gpt-oss-20b-wikitext.logits
.venv-rocm\Scripts\python lab/gptoss.py check MODEL results/cache/gpt-oss-20b-wikitext-cpu.logits results/cache/gpt-oss-20b-wikitext.logits
```

| Against llama.cpp on CPU | perplexity | KL | top-1 agreement |
|---|---|---|---|
| llama.cpp on CPU (the reference here) | 262.17 | 0 | 1 |
| llama.cpp on Vulkan | 262.17 | 0.0184 | 91.8% |
| ours, reference YaRN | 267.04 | 0.0242 | 91.2% |
| ours, llama.cpp's rounded YaRN | 266.48 | 0.0231 | 91.6% |

Read this as: llama.cpp's own two backends disagree with each other by KL 0.018 and pick
a different top token at 8% of positions. Ours sits at the same distance. A wrong unpacking
of the file would give a KL of several nats, not 0.02.

Two differences between llama.cpp and the reference math, both found in llama.cpp's source
and both confirmed by experiment:

- llama.cpp rounds the YaRN correction range to whole dimensions (8 to 18 instead of 8.09
  to 17.40). Emulating it moves our perplexity from 267.04 to 266.48.
- llama.cpp computes attention scores in bfloat16 (`ggml_prec_set_acc(kq, GGML_PREC_BF16)`).
  Rounding our queries and keys to bfloat16 moves our perplexity from 266.48 to 262.55,
  which closes the gap to llama.cpp's 262.17.

## What this says about gpt-oss

- **About 0.02 KL is the noise floor between correct implementations.** One bfloat16
  rounding of the attention inputs moves our own output by KL 0.0127. Top-4-of-32 routing
  turns small numeric differences into different experts. So a trick with KL under 0.02
  against our reference is inside the gap between llama.cpp on CPU and llama.cpp on GPU.
  Tricks must be compared inside one implementation, and what counts as "minimal change"
  for gpt-oss needs a better yardstick than KL on this text.
- **WikiText is the wrong eval text for gpt-oss.** Perplexity is 262 with 512 tokens of
  context and 43 with 64 tokens: more raw text makes it worse. The model is trained on its
  chat format. Quality measurements on gpt-oss need chat-formatted text.
- **"Exact" needs a definition.** The model was trained in bfloat16; fp32 math on the
  stored weights is not what it was trained with, and bfloat16 attention scores give a
  lower perplexity here than fp32 ones. Our reference is fp32 math on the stored weights.

Not checked: gpt-oss-120b against llama.cpp (same code path as 20b, different sizes).
