# What the real targets read per token

Status: the engine no longer runs gpt-oss (gpt-oss-20b, gpt-oss-120b) since 2026-12-04; this record stays as the project's history, and its commands name code and files that are gone.

**Status:** What the real gpt-oss targets read per token, from the GGUF headers (2026-11-24). The file's closing estimates are kept as written before the first measurements, which it states above them. Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

From the GGUF headers (no weights loaded). Command:

```
python lab/gguf_bytes.py models/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf models/gpt-oss-120b-GGUF/gpt-oss-120b-MXFP4.gguf
```

| | gpt-oss-20b | gpt-oss-120b |
|---|---|---|
| File | 12.11 GB | 63.39 GB |
| Layers x experts, used per token | 24 x 32, 4 | 36 x 128, 4 |
| Expert weights, total | 10.18 GB at 4.25 bits (MXFP4) | 61.07 GB at 4.25 bits (MXFP4) |
| One expert | 13.25 MB | 13.25 MB |
| Fixed weights, read in full by every token | 1.302 GB | 1.686 GB |
| Token embedding table (one row per token) | 0.62 GB | 0.62 GB |
| **Exact inference, bytes per token** | **2.575 GB** = 1.272 experts + 1.302 fixed | **3.594 GB** = 1.909 experts + 1.686 fixed |

Fixed weights are attention (Q8_0), the output matrix (Q8_0, 0.615 GB), routers, norms and
biases (fp32).

## Against this PC's budget (`results/rig.json`)

At 10 tok/s a token may read 13.93 GB from VRAM, 5.74 GB from RAM, 0.668 GB from the C:
drive, and the GPU can take 1.915 GB of new weights. (That last number was 0.322 GB until
the PCIe slot was forced to Gen4 in BIOS; `docs/setup.md` says how.)

For gpt-oss-120b, exact:

- The fixed 1.686 GB belongs in VRAM. It is 12% of the VRAM budget.
- A token's 1.909 GB of experts is 144 experts of 13.25 MB. The SSD can supply 0.668 GB of
  that, 50 experts, **35%**. So at 10 tok/s at least 65% of expert reads must be served
  from VRAM or RAM. At 5 tok/s the SSD can supply 70%.
- The GPU can take 145 new experts per token, which is a whole token's worth (144). So
  experts held in RAM can be computed on the GPU without living in VRAM. The SSD, not the
  path into the GPU, is the limit.

**Since measured (2026-11-24), see `results/archive/tiers.md` and `results/archive/baselines.md`:** expert
use is not uniform in time, an LRU cache of half the pool leaves 6.4% of expert reads for
the SSD (0.125 GB per token, not 0.82 to 0.88), expert-sized reads from the real model file
run at 5.55 GB/s (not 6.68), and our MXFP4 kernel on the CPU runs at 60.6 GB/s. Predicted
exact speed: about 15 tok/s. llama.cpp's defaults measured 12.1 tok/s warm. The estimates
below are kept as they were written, before those measurements:

- How much of the 61 GB expert pool fits in fast memory. Roughly 11 to 13 GB of VRAM after
  the fixed weights and the desktop, plus about 22 GB of RAM: 54% to 57% of the pool.
- How concentrated expert use is. If it were uniform, 43% to 46% of reads would miss to
  SSD: 0.82 to 0.88 GB per token, an SSD-bound 7.6 to 8.1 tok/s. Concentration would help,
  but the outside evidence is mixed (`docs/prior-art.md`): one report claims 98% cache hits
  for this model, another measures 27% hits with a 2 GB cache, a third says its routing is
  flat. Plan on close to uniform until we measure it.
- How fast the CPU turns MXFP4 bytes into dot products. RAM read bandwidth says 5.74 GB
  per token is available; the decode-and-multiply kernel will deliver less.
