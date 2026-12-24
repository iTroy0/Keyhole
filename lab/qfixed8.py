"""The always-used tensors of Qwen3.8-Flash-Next's 8-bit file, alone in a small GGUF that the 4-bit file runs with
(the engine's KEYHOLE_FIXED8, lab/qwen4.py's --fixed8; results/files.md).

The publisher's two files of the model differ only in the tensors the 4-bit file holds in IQ4_NL: the routed experts,
and 100 tensors every token uses (the second mixer's hc_ffn_down_inject and hc_ffn_up of each of the 48 layers, the
output mixer's output_hc_down and output_hc_up, the n-gram layer's ple_key and ple_value). This copies those 100, as
the 8-bit file holds them (Q8_0), into OUT: a GGUF of those tensors alone, in the 8-bit file's order, and a key that
names where they came from. It reads 0.38 GB of the 8-bit file and needs no rig beyond that read.

    python -I lab/qfixed8.py MODEL-Q8_0 MODEL-IQ4_NL OUT.gguf      # either shard of each; prints OUT's SHA-256
    python -I lab/qfixed8.py --fetch MODEL-IQ4_NL OUT.gguf         # without the 8-bit file: 0.38 GB from the publisher

It also prints where those bytes are in the 8-bit file's second shard (one run of bytes for each tensor, joined where
they touch). `--fetch` takes just those runs from the publisher's file (`SOURCE`, at the revision this project used)
by HTTP range requests, after the first 128 KiB that hold its table, at most RATE MB/s (40 unless the environment
says), and writes the same file: it must give `SHA256`, and says so. It sends the file's address and the ranges,
nothing else; a reply that is not the range asked for stops it before its body is read.
"""
import hashlib
import os
import struct
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from gguf_bytes import header

BYTES32 = {0: 128, 1: 64, 30: 64, 2: 18, 8: 34, 20: 18}  # ggml types: bytes per 32 weights (lab/qwen4.py)
STRING = 8  # GGUF's type of a string value
SOURCE = "https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF/resolve/a3e717e66206086bffa2be26abbbf22e84e93f36/Qwen3.8-Flash-Next-Q8_0-00002-of-00002.gguf"
SHA256 = "63337a727792a2d1bc2a5aa950f2aeb0be87a861461a548b92b1e5cfda42541b"  # what the copy from the 8-bit file gives


def second(path):
    return path.replace("-00001-of-", "-00002-of-")


def chosen(q8_tensors, iq4_tensors):
    """The tensors that the two files pack otherwise, but the experts: [(name, dims, type, offset, bytes)] in the
    8-bit file's order, offsets in its second shard. Each path is a file that starts as that file's second shard."""
    q8, iq4 = header(q8_tensors)[1], header(iq4_tensors)[1]
    assert set(q8) == set(iq4), "the two files do not hold the same tensors"
    out = []
    for name, (dims, typ, at, _) in sorted(q8.items(), key=lambda kv: kv[1][2]):
        if typ != iq4[name][1] and "_exps." not in name:
            assert iq4[name][0] == dims, f"{name} is of another shape in the two files"
            n = 1
            for d in dims:
                n *= d
            out.append((name, dims, typ, at, n * BYTES32[typ] // 32))
    return out


def write(path, tensors, raws, source):
    """A GGUF (version 3) of these tensors alone, each at a multiple of 32 bytes, and one key: where they came from."""
    s = lambda text: struct.pack("<Q", len(text.encode())) + text.encode()
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + s("keyhole.fixed8.source") + struct.pack("<I", STRING) + s(source)
    at = 0
    for (name, dims, typ, _, size) in tensors:
        head += s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", typ, at)
        at += (size + 31) // 32 * 32
    head += bytes(-len(head) % 32)
    with open(path, "wb") as f:
        f.write(head)
        for raw in raws:
            f.write(raw + bytes(-len(raw) % 32))


def ranged(start, end, rate):
    """Bytes start..end-1 of SOURCE, at most `rate` bytes a second."""
    req = urllib.request.Request(SOURCE, headers={"Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{end - 1}/"):
            raise SystemExit(f"the publisher answered {r.status} ({r.headers.get('Content-Range')}) to bytes {start} to {end}: stopped")
        out, t0 = bytearray(), time.time()
        while len(out) < end - start:
            block = r.read(min(1 << 20, end - start - len(out)))
            if not block:
                raise SystemExit(f"the publisher's reply ended after {len(out)} of {end - start} bytes")
            out += block
            ahead = len(out) / rate - (time.time() - t0)
            if ahead > 0:
                time.sleep(ahead)
    return bytes(out)


def runs_of(tensors):
    """The tensors' bytes as runs [start, length], joined where one ends within 32 bytes of the next."""
    runs = []
    for (_, _, _, at, size) in tensors:
        if runs and at - (runs[-1][0] + runs[-1][1]) < 32:
            runs[-1][1] = at + size - runs[-1][0]
        else:
            runs.append([at, size])
    return runs


def main():
    a = sys.argv[1:]
    fetch = a[:1] == ["--fetch"]
    if len(a) != 3:
        raise SystemExit(__doc__)
    t0 = time.time()
    if fetch:
        (iq4_path, out), q8_name, rate = a[1:], os.path.basename(SOURCE), float(os.environ.get("RATE", 40)) * 1e6
        with tempfile.TemporaryDirectory() as d:  # the 8-bit shard's table, from its first 128 KiB
            table = os.path.join(d, q8_name)
            with open(table, "wb") as f:
                f.write(ranged(0, 1 << 17, rate))
            tensors = chosen(table, second(iq4_path))
        got = [(start, ranged(start, start + size, rate)) for start, size in runs_of(tensors)]
        raws = [next(b[at - s:at - s + size] for s, b in got if s <= at < s + len(b)) for (_, _, _, at, size) in tensors]
    else:
        q8_path, iq4_path, out = a
        q8_name = os.path.basename(second(q8_path))
        tensors = chosen(second(q8_path), second(iq4_path))
        raws = []
        with open(second(q8_path), "rb") as f:
            for (_, _, _, at, size) in tensors:
                f.seek(at)
                raws.append(f.read(size))
                assert len(raws[-1]) == size, "the 8-bit file ends early"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write(out, tensors, raws, q8_name)
    runs = runs_of(tensors)
    digest = hashlib.sha256(open(out, "rb").read()).hexdigest()
    total = sum(size for *_, size in tensors)
    print(f"{out}: {len(tensors)} tensors, {total:,} bytes of weights, {os.path.getsize(out):,} bytes in all; SHA-256 {digest}")
    if fetch:
        took = time.time() - t0
        print(f"fetched {(1 << 17) + total:,} bytes in {len(runs) + 1} requests in {took:.1f} s ({((1 << 17) + total) / took / 1e6:.1f} MB/s) from {SOURCE}")
        if digest != SHA256:
            raise SystemExit(f"{out}: SHA-256 {digest}, not the {SHA256} of the copy from the 8-bit file: do not use it")
        print("the same file as the copy from the 8-bit file (its SHA-256)")
    print(f"of {q8_name}: {len(runs)} runs of bytes, {sum(r[1] for r in runs):,} bytes, from byte {runs[0][0]:,} to {runs[-1][0] + runs[-1][1]:,}")
    for name, dims, typ, at, size in tensors[:3] + tensors[-2:]:
        print(f"  {name}: type {typ}, {dims}, bytes {at:,} to {at + size:,}")


if __name__ == "__main__":
    main()
