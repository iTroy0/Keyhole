"""Whether the 4-bit experts of Qwen3.8-Flash-Next could be held smaller without a new rounding (results/archive/files-history.md,
"What no rounding gives").

    python -I lab/qshrink.py entropy MODEL-IQ4_NL                  # packed without loss: what an entropy code could save
    python -I lab/qshrink.py rank MODEL-IQ4_NL MODEL-Q8_0          # as two factors: how far a form of rank r is from the weights

MODEL is the shard of a file that holds the tensors (the second). `entropy` reads 64 MB of three IQ4_NL tensors (a block
is a 16-bit scale and 32 indices of 4 bits: 18 bytes for 32 weights) and prints the entropy of the indices and of the
scales, the bits a weight the best static code would need, and what zlib, bz2 and lzma make of 16 MB of the raw bytes.
`rank` takes two experts' matrices from four tensors as the 8-bit file holds them, and prints: how far the 4-bit file's
matrix is from the 8-bit one (the error a smaller form may not exceed if it is to cost nothing), the error of the best
form of rank r (by the singular values) at the rank where two factors in Q8_0 are as large as the 4-bit matrix and at
half of that, and the rank a factored form needs to be as close as the 4-bit file is. Errors are of the matrix's own
norm. No rig: both read a few MB to 200 MB from the files.
"""
import bz2
import collections
import lzma
import os
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from gguf_bytes import header

LEVELS = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)  # ggml's kvalues_iq4nl
IQ4_NL, Q8_0 = 20, 8  # ggml's type numbers


def read(path, offset, n):
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(n)


def bits(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def entropy(path):
    _, tensors = header(path)
    by_kind = collections.Counter()
    for dims, kind, offset, size in tensors.values():
        by_kind[kind] += size
    print("bytes by ggml type:", {k: f"{v / 1e9:.2f} GB" for k, v in sorted(by_kind.items())})
    some = sorted((size, name) for name, (dims, kind, offset, size) in tensors.items() if kind == IQ4_NL)
    for size, name in some[:: max(1, len(some) // 3)][:3]:
        dims, kind, offset, size = tensors[name]
        raw = read(path, offset, min(size, 64 << 20) // 18 * 18)
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        scales, qs = blocks[:, :2].copy().view(np.uint16).ravel(), blocks[:, 2:]
        index = bits(np.bincount(np.concatenate([(qs & 15).ravel(), (qs >> 4).ravel()]), minlength=16).astype(np.float64))
        scale = bits(np.bincount(scales, minlength=65536).astype(np.float64))
        coded = (32 * index + scale) / 32
        line = f"{name} {dims}: an index holds {index:.3f} bits of 4, a scale {scale:.2f} of 16; the best static code {coded:.3f} bits a weight for 4.5 ({100 * (1 - coded / 4.5):.1f}% smaller)"
        sample = raw[: 16 << 20]
        for label, pack in (("zlib -9", lambda b: zlib.compress(b, 9)), ("bz2 -9", lambda b: bz2.compress(b, 9)), ("lzma -6", lambda b: lzma.compress(b, preset=6))):
            t = time.time()
            out = pack(sample)
            line += f"; {label} {100 * (1 - len(out) / len(sample)):.1f}% in {time.time() - t:.0f} s"
        print(line)


def iq4nl(raw, rows, cols):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:]
    return (np.concatenate([LEVELS[q & 15], LEVELS[q >> 4]], axis=1) * d).reshape(rows, cols)  # weights 0..15 in the low nibbles


def q8(raw, rows, cols):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    return (b[:, 2:].view(np.int8).astype(np.float32) * d).reshape(rows, cols)


def rank(four, eight):
    _, t4 = header(four)
    _, t8 = header(eight)
    for name in ("blk.9.ffn_up_exps.weight", "blk.27.ffn_up_exps.weight", "blk.27.ffn_down_exps.weight", "blk.40.ffn_gate_exps.weight"):
        (d4, k4, o4, _), (d8, k8, o8, _) = t4[name], t8[name]
        assert k4 == IQ4_NL and k8 == Q8_0 and d4 == d8, (name, k4, k8, d4, d8)
        cols, rows = d4[0], d4[1]  # dims are innermost first: a row is one output's weights
        n4, n8 = rows * cols // 32 * 18, rows * cols // 32 * 34
        for e in (3, 200):
            w4, w8 = iq4nl(read(four, o4 + e * n4, n4), rows, cols), q8(read(eight, o8 + e * n8, n8), rows, cols)
            norm = np.linalg.norm(w8)
            off = np.linalg.norm(w4 - w8) / norm
            s = np.linalg.svd(w8.astype(np.float64), compute_uv=False)
            tail = np.sqrt(np.maximum(0, (s ** 2).sum() - np.cumsum(s ** 2))) / norm  # tail[r - 1]: the best rank-r form's error
            whole, a_rank = rows * cols * 4.5, (rows + cols) * 8.5                    # bits: the 4-bit matrix; one rank's two vectors in Q8_0
            same, half = int(whole // a_rank), int(whole / 2 // a_rank)
            need = int(np.argmax(tail <= off)) + 1 if (tail <= off).any() else len(s)
            print(f"{name} expert {e} ({rows} x {cols}): the 4-bit file is {100 * off:.1f}% from the 8-bit one; rank {same} of {len(s)} (the 4-bit matrix's size): {100 * tail[same - 1]:.0f}% off; "
                  f"rank {half} (half of it): {100 * tail[half - 1]:.0f}% off; as close as the 4-bit file only from rank {need}, {need * a_rank / whole:.2f} times its size; "
                  f"singular values {s[0]:.2f} at the top, {np.median(s):.2f} in the middle, {s[-1]:.2f} at the end")
            # The other family: a sum of Kronecker products, which is a tensor network of two sites (a matrix product operator)
            # with as many terms as its bond is wide. The best such sum comes from the singular values of the matrix rearranged
            # so that a row is one small block (Van Loan and Pitsianis).
            best = None
            for r1 in (8, 16, 32, 64):
                for c1 in (8, 16, 32, 64):
                    if rows % r1 or cols % c1:
                        continue
                    r2, c2 = rows // r1, cols // c1
                    moved = w8.astype(np.float64).reshape(r1, r2, c1, c2).transpose(0, 2, 1, 3).reshape(r1 * c1, r2 * c2)
                    sk = np.linalg.svd(moved, compute_uv=False)
                    left = np.sqrt(np.maximum(0, (sk ** 2).sum() - np.cumsum(sk ** 2))) / norm
                    a_term = (r1 * c1 + r2 * c2) * 8.5
                    terms, fewer = int(whole // a_term), int(whole / 2 // a_term)
                    if 1 <= fewer and terms <= len(sk) and (best is None or left[terms - 1] < best[0]):
                        best = (left[terms - 1], left[fewer - 1], terms, fewer, len(sk), r1, c1, r2, c2)
            print(f"    as Kronecker products, the best split of 16 ({best[5]} x {best[6]} blocks of {best[7]} x {best[8]}): {best[2]} terms of {best[4]} (the 4-bit matrix's size): {100 * best[0]:.0f}% off; {best[3]} terms (half of it): {100 * best[1]:.0f}% off")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "entropy":
        entropy(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "rank":
        rank(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
