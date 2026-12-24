"""A LoRA adapter merged into Qwen3.8-Flash-Next's tensors outside the engine: the reference for KEYHOLE_LORA
(engine/src/lora.rs; results/files.md).

For each tensor W the adapter names (NAME.lora_a, NAME.lora_b; llama.cpp's GGUF format for adapters), W' = W +
(alpha / rank) * B A, as llama.cpp applies an adapter, and put back into W's own packing as ggml rounds: Q8_0 by
ggml-quants.c's quantize_row_q8_0_ref (a block's scale d = amax / 127, stored in f16; its codes roundf(x * (1 / d))).
In ggml's order of dimensions, innermost first, W is [cols, rows], A [cols, rank] and B [rank, rows]; the sum over
the rank is taken in its order, then scaled, then added, each step in f32, as the engine takes it. OUT is a GGUF of
the merged tensors alone, as lab/qfixed8.py writes one: the engine takes it in with KEYHOLE_FIXED8, and lab/qwen4.py
with --fixed8. Only Q8_0 tensors and F32 adapters: what the adapter of the record holds and names.

    python -I lab/qlora.py ADAPTER MODEL OUT.gguf      # either shard of the model; prints OUT's SHA-256 and the change
"""
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from gguf_bytes import header
from qfixed8 import second, write

Q8_0, F32 = 8, 0


def roundf(x):
    """C's roundf: halves away from zero (gguf-py's np_roundf)."""
    a = np.abs(x)
    whole = np.floor(a)
    return np.sign(x) * (whole + np.floor(2 * (a - whole)))


def from_q8_0(raw):
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, 34)
    return (blocks[:, :2].copy().view(np.float16).astype(np.float32) * blocks[:, 2:].copy().view(np.int8).astype(np.float32)).reshape(-1)


def to_q8_0(x):
    blocks = x.reshape(-1, 32)
    d = np.abs(blocks).max(axis=1, keepdims=True) / np.float32(127)
    with np.errstate(divide="ignore"):
        inv = np.where(d == 0, np.float32(0), np.float32(1) / d)
    codes = roundf(blocks * inv).astype(np.int8)
    return np.concatenate([d.astype(np.float16).view(np.uint8), codes.view(np.uint8)], axis=1).tobytes()


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    adapter, model, out = sys.argv[1:]
    meta, held = header(adapter)
    assert meta.get("general.type") == "adapter" and meta.get("adapter.type") == "lora", f"{adapter} is not a LoRA adapter"
    alpha = np.float32(meta.get("adapter.lora.alpha", 0.0))
    first = model.replace("-00002-of-", "-00001-of-")
    tensors = {}
    for shard in (first, second(first)):
        tensors.update({name: (dims, typ, at, shard) for name, (dims, typ, at, _) in header(shard)[1].items()})
    assert meta["general.architecture"] == header(first)[0]["general.architecture"], "an adapter for another model"
    bases = sorted({name.rsplit(".lora_", 1)[0] for name in held})
    rows_out, raws, codes, scales, energy, moved = [], [], 0, 0, [0.0, 0.0], 0
    with open(adapter, "rb") as f:
        def floats(name):
            dims, typ, at, _ = held[name]
            assert typ == F32, f"{name} is not F32"
            f.seek(at)
            return np.frombuffer(f.read(4 * dims[0] * dims[1]), np.float32).reshape(dims[1], dims[0])  # rows of dims[0]
        for base in bases:
            a, b = floats(base + ".lora_a"), floats(base + ".lora_b")  # A: rank rows of cols; B: rows rows of rank
            dims, typ, at, shard = tensors[base]
            rank, (cols, rows) = a.shape[0], dims
            assert typ == Q8_0 and "_exps." not in base and a.shape == (rank, cols) and b.shape == (rows, rank), f"{base} does not fit"
            with open(shard, "rb") as m:
                m.seek(at)
                raw = m.read(rows * cols // 32 * 34)
            w = from_q8_0(raw).reshape(rows, cols)
            delta = np.zeros((rows, cols), np.float32)
            for j in range(rank):
                delta += np.outer(b[:, j], a[j])
            scale = alpha / np.float32(rank) if alpha else np.float32(1)
            merged = to_q8_0(w + scale * delta)
            old, new = np.frombuffer(raw, np.uint8).reshape(-1, 34), np.frombuffer(merged, np.uint8).reshape(-1, 34)
            codes += int((old[:, 2:] != new[:, 2:]).sum())
            scales += int((old[:, :2] != new[:, :2]).any(axis=1).sum())
            change = from_q8_0(merged) - from_q8_0(raw)
            energy[0] += float((change.astype(np.float64) ** 2).sum())
            energy[1] += float((w.astype(np.float64) ** 2).sum())
            moved += w.size
            rows_out.append((base, dims, Q8_0, 0, len(merged)))
            raws.append(merged)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write(out, rows_out, raws, f"{os.path.basename(adapter)} merged into {os.path.basename(first)}")
    digest = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print(f"{out}: {len(raws)} tensors merged (alpha {float(alpha):g}), {sum(map(len, raws)):,} bytes of weights; SHA-256 {digest}")
    print(f"  of their {moved:,} weights' codes {codes:,} changed ({100 * codes / moved:.2f}%); of their {moved // 32:,} blocks' scales {scales:,} ({100 * scales / (moved // 32):.2f}%)")
    print(f"  the change in the weights, as a share of their energy: {energy[0] / energy[1]:.3e}")


if __name__ == "__main__":
    main()
