"""NemoChonk-Nano-95B-A7B (the architecture nemochonk) read straight from its GGUF files: exact inference on the CPU.

This is the slow reference that the engine is held against: the whole model in 32-bit floats, from the weights as the
file stores them. The graph is llama.cpp's (src/models/nemochonk.cpp). Shapes and settings come from the header, so a
small made-up model of the same architecture runs through the same code (`selfcheck` makes some).

A token is three residual streams s[0], s[1], s[2] of 3,072 numbers, each of them the token's embedding at first.

    READ(r, w)       RMS(r[0] s[0] + r[1] s[1] + r[2] s[2]) * w                    what a part of a block takes in
    WRITE(M, w, u)   s[j] = M[j][0] s[0] + M[j][1] s[1] + M[j][2] s[2] + w[j] u    what it leaves, all from the old streams

    a block          x = READ and z = READ, both from the streams as the block receives them; WRITE(mixer(x));
                     then y = READ from the streams just written; WRITE(feed-forward(y, z))
    the mixer        a Gated DeltaProduct (`delta`, 32 blocks) or attention with a sparse indexer (`attention`, 8)
    feed-forward     a dense part (4 blocks), or a shared expert on y and ten of 512 experts on z (`moe`, 28 blocks);
                     8 blocks have none, and no second WRITE
    the end          logits = output * READ

All positions of a text go through a block together, one block after the other, every state kept, so a text can be gone
on with: as another batch (`run ... --after`) or one token at a time (`write`). A product decodes its weights a piece at
a time, side by side in threads; the same command gives the same bits, whatever the number of threads. A pass reads nearly
the whole file, so it works in jobs: `run` stops between two blocks when its seconds are over, and the same command goes on
from what STATE_DIR holds, until it says done. On the reference PC (results/rig.json) and the 4-bit file, UD-Q4_K_XL, `run`
took 43 s for 438 positions and 166 s, in two jobs, for 4,096; `write` takes some 2 s a token.

    python -I lab/nemochonk.py selfcheck                                    # no model: decoders, the rule for ties, small models
    python -I lab/nemochonk.py run MODEL TOKENS STATE_DIR SECONDS [--logits all|last|0,7,100-120] [--tensors all|3,4,7]
                                   [--after EARLIER_STATE_DIR] [--top-k N] [--f64] [--like-llama-cpu] [--threads N]
                                   [--rows ROWS --at N]
    python -I lab/nemochonk.py write MODEL STATE_DIR OUT_DIR COUNT SECONDS  # COUNT tokens more, the likeliest each time
    python -I lab/nemochonk.py counts STATE_DIR                             # what a finished pass counted, block by block
    python -I lab/nemochonk.py same STATE_A STATE_B                         # two passes over the same tokens against each other
    python -I lab/nemochonk.py compare STATE_DIR RESULTS.gguf               # a pass against llama.cpp's logits
    python -I lab/nemochonk.py check STATE_DIR OUT.bin                      # a pass as one file for the engine to reproduce
    python -I lab/nemochonk.py expert-check MODEL OUT.bin [BLOCK EXPERT]    # one expert's input and output, for the engine
    python -I lab/nemochonk.py text MODEL TOKENS                            # the tokens as text

MODEL is the file, or the first part of a split one. TOKENS is a JSON list (what `llama-tokenize --ids` prints) or a .bin
of u32, as the engine reads a prompt. `--rows` puts a picture's rows, f32 [places, width] as the vision part leaves them (a .npy, or the file
that `engine vision` writes), in the place of the embeddings from position N on. `--top-k N` sets how many positions the indexer keeps (2,048 in the file), so that a
short text exercises the choice; llama.cpp takes `--override-kv nemochonk.attention.indexer.top_k=int:N`. `--f64` does all
arithmetic in 64-bit floats: how far the 32-bit pass is from it is what rounding does. `--like-llama-cpu` rounds the input of
every product with a Q8_0 or MXFP4 matrix to 8 bits, as llama.cpp's CPU code does. That is not the model: it shows whether
what separates a pass from llama.cpp is that rounding and nothing else. RESULTS.gguf is what `llama-results -m MODEL -p TEXT
-o RESULTS.gguf` writes, the text's tokens and llama.cpp's logits at every position (with `-fa off -ctk f32 -ctv f32`, for its
caches are 16-bit floats otherwise; it takes the marks of a chat for plain text).

A finished STATE_DIR holds, all little-endian and f32 unless said:

    run.json              the setting: the model's file name, all tokens of the text, the first one of this pass; the seconds by part
    head.npz              nll [T] (of each token given those before it; NaN for a text's first), total [T] (the log of the
                          sum of the exponentials of the logits), top_ids and top_logits [T, 8]
    logits.npy            [positions asked for, vocabulary], and logits-positions.npy, their places in the text; last.npy: the last's
    final.npy             [T, 3072] the last READ, which the output matrix and the drafting head take
    block-NN.npz          the block's state after the last position: S [head, value, key] and window [3, channels], or K, V
                          and I [positions, width]; and what was counted: picks [T, 10] u16, weights [T, 10], zeros [T, 10]
                          u16 (how many of a pick's hidden values are exactly 0), shared_zeros or dense_zeros [T] u16,
                          and for attention edge, left_out and positive [T] (see `best`)
    trace.bin             the picks as the engine's tiers.rs reads a routing trace: u32 expert blocks, tokens, picks, experts,
                          then the picks [token][expert block][pick], u16; trace-weights.f32: their weights in the same order
    tensors-NN.npz        for the blocks named by --tensors, every inner tensor by name (`block` lists them)
"""
import hashlib
import json
import math
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: every product is cut into pieces here, a thread each

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # python -I leaves the script's own folder off the path
import kquants  # noqa: E402
from gguf_bytes import header  # noqa: E402

F32, F16, Q8_0, BF16, MXFP4 = 0, 1, 8, 30, 39  # ggml tensor types
# (weights, bytes) of a block of each packing; kquants.BLOCK has the bytes of 256 weights of the K-quants and IQ packings.
BLOCK = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), Q8_0: (32, 34), MXFP4: (32, 17), **{t: (256, n) for t, n in kquants.BLOCK.items()}}
PIECE = 3 << 17  # weights decoded at a time: 1.5 MB of floats, which stay in the processor's cache until they are multiplied


class Room(threading.local):
    """Memory that a thread uses again for every piece it decodes: asking for new memory each time took longer than the decoding."""
    def __init__(self):
        self.of = {}

    def __call__(self, use, n, dtype):
        if use not in self.of or self.of[use].size < n:
            self.of[use] = np.empty(n, dtype)
        return self.of[use][:n]


ROOM = Room()


# ---- the packings
LEVEL = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32)  # what a 4-bit code of MXFP4 is worth
CODES = np.arange(256)
PAIR = np.stack([LEVEL[CODES & 15], LEVEL[CODES >> 4]], 1).copy().view(np.uint64)[:, 0]  # a byte's two weights, moved as one 8-byte word
# MXFP4's factor, 2^(e - 128) for the exponent byte e, by its bits.
POWER = np.where(CODES < 2, 0x00200000 << np.minimum(CODES, 1), (CODES - 1) << 23).astype(np.uint32).view(np.float32)


def row_bytes(typ, n):
    """Bytes of a row of n weights of ggml type typ as the file stores it."""
    weights, size = BLOCK[typ]
    assert n % weights == 0, f"a row of {n} weights is no whole number of blocks of type {typ}"
    return n // weights * size


def decode(raw, typ, room=None):
    """The weights that packed bytes (flat uint8, whole blocks) hold, flat, in fp32: exact for every packing of the 4-bit file, and
    ggml's own fp32 numbers for the K-quants and IQ packings of the small one. With `room` (flat fp32) the result may lie in it."""
    if typ == MXFP4:  # an exponent byte, then 16 bytes: byte j has weight j in its low half and weight j + 16 in its high half
        b = raw.reshape(-1, 17)
        codes = ROOM("codes", 16 * len(b), np.intp).reshape(-1, 16)
        np.copyto(codes, b[:, 1:])
        pairs = PAIR[codes].view(np.float32).reshape(-1, 16, 2)  # [block, byte, its two weights]
        out = (np.empty(32 * len(b), np.float32) if room is None else room).reshape(-1, 2, 16)
        return np.multiply(pairs.transpose(0, 2, 1), POWER[b[:, 0]][:, None, None], out=out).reshape(-1)
    if typ == Q8_0:  # a half float, then 32 signed bytes it multiplies
        b = raw.reshape(-1, 34)
        out = (np.empty(32 * len(b), np.float32) if room is None else room).reshape(-1, 32)
        return np.multiply(b[:, 2:].view(np.int8), np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float32), out=out).reshape(-1)
    if typ == F32:
        return raw.view("<f4")
    if typ == F16:
        return raw.view("<f2").astype(np.float32)
    if typ == BF16:  # the upper half of an fp32
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    return kquants.dequantize(typ, raw)


def eight_bits(x):
    """x rounded as llama.cpp's CPU code rounds what it multiplies with a Q8_0 or MXFP4 matrix: each 32 numbers to whole multiples, at
    most 127, of a scale of their own, which it keeps in fp16 (ggml-cpu/arch/x86/quants.c, quantize_row_q8_0). Where that scale is 0
    in fp16, for numbers below some 4e-6, the 32 numbers count as 0."""
    b = x.reshape(len(x), -1, 32)
    most = np.abs(b).max(-1, keepdims=True)
    scale = (most / 127).astype(np.float16).astype(x.dtype)
    return (np.rint(b * np.divide(127, most, out=np.zeros_like(most), where=scale > 0)) * scale).reshape(x.shape)


# ---- small functions; sums of squares are added up in fp64 and rounded once
def sigmoid(v):
    return 1 / (1 + np.exp(-v))


def silu(v):
    return v / (1 + np.exp(-v))


def softplus(v):
    """log(1 + exp(v)), right also far below 0, where 1 + exp(v) is 1 in fp32: the file's ssm_dt goes down to -19."""
    return np.logaddexp(0, v)


def phi(v):
    """The activation of every expert and dense part: a squared ReLU that a tanh bends towards 16 first, so at most 256."""
    return np.square(np.maximum(np.tanh(v / 16) * 16, 0))


def squares(v):
    return np.einsum("...i,...i->...", v, v, dtype=np.float64)


def rms(v, eps):
    """v / sqrt(mean of v^2 + eps) over the last axis."""
    return v * (1 / np.sqrt(squares(v) / v.shape[-1] + eps)).astype(v.dtype)[..., None]


def l2(v, eps):
    """v / sqrt(sum of v^2 + eps) over the last axis."""
    return v * (1 / np.sqrt(squares(v) + eps)).astype(v.dtype)[..., None]


def layernorm(v, eps):
    """(v - mean) / sqrt(variance + eps) over the last axis; the variance divides by n."""
    return rms(v - v.mean(-1, keepdims=True, dtype=np.float64).astype(v.dtype), eps)


def softmax(v):
    e = np.exp(v - v.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True, dtype=np.float64).astype(v.dtype)


def best(score, k):
    """The indexer's choice among the positions 0, 1, 2, ... of a query's scores: (the k positions with the greatest scores,
    in rising order; the k-th greatest score, the edge; how many positions have the edge's score and are left out).

    OF EQUAL SCORES THE EARLIER POSITION IS KEPT. Neither the model nor llama.cpp has a rule for that (its result there depends
    on the order of a library's heap), so this one is ours; the score's ReLU makes scores of exactly 0, and those are equal.
    -0 and 0 are equal scores here."""
    edge = np.partition(score, len(score) - k)[len(score) - k]
    keep, equal = score > edge, np.flatnonzero(score == edge)
    room = k - np.count_nonzero(keep)
    keep[equal[:room]] = True
    return np.flatnonzero(keep), edge, len(equal) - room


def walk(S, q, k, v, beta, decay, out):
    """The recurrence of a Gated DeltaProduct for some heads, position after position. S [head, value, key] is moved on in place;
    q [T, head, key], k [T, update, head, key], v [T, update, head, value], beta [T, update, head], decay [T, head]; out [T, head, value]."""
    delta, change = np.empty(S.shape[:2] + (1,), S.dtype), np.empty_like(S)
    scale = S.dtype.type(1 / math.sqrt(S.shape[2]))
    for t in range(len(q)):
        np.multiply(S, decay[t, :, None, None], out=S)  # once a token, before its first update
        for u in range(k.shape[1]):  # each update reads the state that the one before it has left
            np.matmul(S, k[t, u, :, :, None], out=delta)
            np.subtract(v[t, u, :, :, None], delta, out=delta)
            np.multiply(delta, beta[t, u, :, None, None], out=delta)
            np.add(S, np.multiply(delta, k[t, u, :, None, :], out=change), out=S)
        out[t] = np.matmul(S, q[t, :, :, None])[..., 0] * scale  # once a token, after its last update


# ---- the model
class Model:
    def __init__(self, path, threads=0, f64=False, top_k=None):
        parts = [path]
        if "-00001-of-" in path:  # a split file: the settings are in its first part, the tensors in all
            parts = [path.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, int(path.split("-00001-of-")[1][:5]) + 1)]
        lists = ("attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length")
        held = [header(p, keep=tuple("nemochonk." + k for k in lists)) for p in parts]
        meta = held[0][0]
        assert meta["general.architecture"] == "nemochonk", f"{path} is a model of the architecture {meta['general.architecture']}"
        self.at = {}  # tensor -> (dims, the contiguous one first; type; file; offset)
        for p, (_, tensors) in zip(parts, held):
            for name, (dims, typ, offset, _) in tensors.items():
                while len(dims) > 1 and dims[-1] == 1:  # today's writer stores four dims for every tensor
                    dims = dims[:-1]
                self.at[name] = (dims, typ, p, offset)
        assert len(self.at) == meta.get("split.tensors.count", len(self.at)), f"{len(self.at)} tensors of {meta['split.tensors.count']}: a part is missing"

        def m(key, *default):
            return meta.get("nemochonk." + key, *default) if default else meta["nemochonk." + key]

        self.blocks = m("block_count") - m("nextn_predict_layers", 0)  # a drafting head's block is not one of the model's

        def each(key):  # one number a block
            v = m(key)
            return v[:self.blocks] if isinstance(v, list) else [v] * self.blocks

        self.recurrent = [n == 0 for n in each("attention.head_count_kv")]
        self.dense, self.ff = each("feed_forward_length"), each("expert_feed_forward_length")
        self.width, self.streams, self.vocab = m("embedding_length"), m("hyper_connection.count"), self.at["output.weight"][0][1]
        self.eps, self.eps_ln, self.eps_l2 = m("attention.layer_norm_rms_epsilon"), m("attention.layer_norm_epsilon"), float(np.float32(1e-6))
        self.heads, self.key, self.taps = m("ssm.group_count"), m("ssm.state_size"), m("ssm.conv_kernel")  # the DeltaProduct's
        self.value, self.decay_min = m("ssm.inner_size") // self.heads, m("ssm.decay_min", None)
        self.queries, self.head = m("attention.head_count"), m("attention.key_length")  # the attention's
        self.idx_heads, self.idx_key = m("attention.indexer.head_count"), m("attention.indexer.key_length")
        self.top_k = top_k or m("attention.indexer.top_k")
        self.experts, self.used, self.latent, self.scale = m("expert_count"), m("expert_used_count"), m("moe_latent_size"), m("expert_weights_scale")
        assert set(each("attention.head_count_kv")) <= {0, 1} and m("attention.value_length") == self.head and m("ssm.time_step_rank") == self.heads
        assert (m("expert_gating_func"), m("expert_weights_norm"), m("expert_shared_count"), m("router_bias_space")) == (2, True, 1, "score"), "a router of another kind"

        self.eos = meta.get("tokenizer.ggml.eos_token_id")
        self.F = np.float64 if f64 else np.float32  # the arithmetic
        self.threads = threads or os.cpu_count()
        self.pool, self.local, self.lock = ThreadPoolExecutor(self.threads), threading.local(), threading.Lock()
        self.like_llama_cpu = False  # True: every product rounds as `eight_bits` says; that is not the model
        self.files = []  # every open file, to close
        self.held = {}  # packed tensors kept in RAM (`hold`), for a pass a token
        self.read_bytes, self.read_seconds = 0, 0.0  # from the files, the seconds of all threads together
        self.seconds, self.since = {}, time.perf_counter()  # by part of the pass

    # ---- reading the file, and products with what it holds
    def raw(self, name, start=0, count=None):
        """The packed bytes of rows start..start+count-1 of a tensor, by default all."""
        dims, typ, path, offset = self.at[name]
        row = row_bytes(typ, dims[0])
        count = math.prod(dims[1:]) - start if count is None else count
        if name in self.held:
            return self.held[name][start * row:(start + count) * row]
        files, t0 = self.local.__dict__, time.perf_counter()
        if path not in files:  # each thread has a place of its own in the file
            files[path] = open(path, "rb", buffering=0)
            self.files.append(files[path])
        files[path].seek(offset + start * row)
        buf = np.empty(count * row, np.uint8)
        assert files[path].readinto(buf) == buf.size, f"{name}: the file ends early"
        with self.lock:
            self.read_bytes += buf.size
            self.read_seconds += time.perf_counter() - t0
        return buf

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown()
        for f in self.files:
            f.close()

    def hold(self):
        """Keeps every tensor packed in RAM but the experts and the embedding, of which a token needs little."""
        names = [n for n in self.at if "_exps." not in n and n != "token_embd.weight"]
        self.held = dict(zip(names, self.pool.map(self.raw, names)))
        return sum(v.size for v in self.held.values())

    def rows(self, name, start=0, count=None):
        """Rows start..start+count-1 of a tensor, by default all, decoded: [count, row length]."""
        dims, typ = self.at[name][:2]
        return decode(self.raw(name, start, count), typ).reshape(-1, dims[0]).astype(self.F, copy=False)

    def vec(self, name):
        return self.rows(name)[0]

    def times(self, x, name, start, count, out):
        """x [n, columns] times rows start..start+count-1 of a matrix, in one thread: out [n, count]."""
        dims, typ = self.at[name][:2]
        raw, row, step = self.raw(name, start, count), row_bytes(typ, dims[0]), max(1, PIECE // dims[0])
        if self.like_llama_cpu and typ != F32:
            assert typ in (Q8_0, MXFP4), "llama.cpp rounds in another way beside this packing"
            x = eight_bits(x)
        for a in range(0, count, step):
            room = ROOM("weights", (min(a + step, count) - a) * dims[0], np.float32)
            w = decode(raw[a * row:(a + step) * row], typ, room).reshape(-1, dims[0]).astype(self.F, copy=False)
            np.matmul(x, w.T, out=out[:, a:a + step])
        return out

    def product(self, x, name, out=None):
        """x [n, columns] times a whole matrix: [n, rows], its rows cut into pieces for the threads."""
        dims = self.at[name][0]
        rows = math.prod(dims[1:])
        out = np.empty((len(x), rows), self.F) if out is None else out
        self.side_by_side(lambda a, b: self.times(x, name, a, b - a, out[:, a:b]), rows, max(1, PIECE // dims[0]))
        return out

    def side_by_side(self, f, n, step):
        """f(a, b) for each piece a..b-1 of 0..n-1, in the pool's threads (in this one where there is one piece)."""
        cuts = [(a, min(a + step, n)) for a in range(0, n, step)]
        return [f(*cuts[0])] if len(cuts) == 1 else list(self.pool.map(lambda c: f(*c), cuts))

    def lap(self, part):
        """Books the time since the last lap to a part of the pass."""
        now = time.perf_counter()
        self.seconds[part] = self.seconds.get(part, 0.0) + now - self.since
        self.since = now

    # ---- the streams
    def embed(self, tokens):
        """[T, streams, width]: every stream begins as the token's row of the embedding, as it is."""
        e = {t: self.rows("token_embd.weight", t, 1) for t in set(tokens)}
        return np.repeat(np.concatenate([e[t] for t in tokens])[:, None, :], self.streams, axis=1)

    def read(self, weights, norm, s):
        r, w, out = self.vec(weights), self.vec(norm), np.empty((len(s), self.width), self.F)

        def some(a, b):
            out[a:b] = rms(sum(r[j] * s[a:b, j] for j in range(self.streams)), self.eps) * w
        self.side_by_side(some, len(s), 64)
        return out

    def write(self, mix, weights, u, s):
        """In place: all streams from the old ones. Number k + streams * j of the mix says how much of stream k goes into stream j."""
        M, w = self.rows(mix), self.vec(weights)

        def some(a, b):
            s[a:b] = np.stack([sum(M[j, k] * s[a:b, k] for k in range(self.streams)) + w[j] * u[a:b] for j in range(self.streams)], 1)
        self.side_by_side(some, len(s), 64)

    # ---- the Gated DeltaProduct
    def delta(self, b, x, st, keep):
        """24 heads, each with a state S of 64 values by 128 keys that every token decays, corrects three times and reads once."""
        p, T, H, D, J = f"blk.{b}.", len(x), self.heads, self.key, self.value
        n, U = H * D, self.at[p + "attn_k.weight"][0][1] // (H * D)  # the updates a token: 3 by the shapes, no setting names it
        # The raw projections q, k and v of the three positions before and of these; the last three are what the next pass needs.
        c, back, at = np.empty((self.taps - 1 + T, n * (1 + U) + H * J * U), self.F), self.taps - 1, 0
        c[:back] = st["window"]
        for name in ("attn_q", "attn_k", "attn_v"):
            rows = self.at[f"{p}{name}.weight"][0][1]
            self.product(x, f"{p}{name}.weight", out=c[back:, at:at + rows])
            at += rows
        st["window"] = c[-back:].copy()
        self.lap("mixer: products")
        # Each channel is convolved over four positions, the tap of the oldest first, and bent; keys and queries then have length 1.
        # Keys, values and betas lie as (update, head, number).
        tap = self.rows(p + "ssm_conv1d.weight").T.copy()  # [tap, channel]
        q, k, v = (np.empty((T,) + shape, self.F) for shape in ((H, D), (U, H, D), (U, H, J)))
        mixed = np.empty((T, c.shape[1]), self.F) if keep is not None else None

        def convolve(a, z):
            e = silu(sum(tap[i] * c[a + i:z + i] for i in range(self.taps)))
            q[a:z] = l2(e[:, :n].reshape(-1, H, D), self.eps_l2)
            k[a:z] = l2(e[:, n:n * (1 + U)].reshape(-1, U, H, D), self.eps_l2)
            v[a:z] = e[:, n * (1 + U):].reshape(-1, U, H, J)
            if keep is not None:
                mixed[a:z] = e
        self.side_by_side(convolve, T, 32)
        beta = sigmoid(self.product(x, p + "ssm_beta.weight")).reshape(T, U, H)
        g = softplus(self.product(x, p + "ssm_alpha.weight") + self.vec(p + "ssm_dt.bias")) * self.vec(p + "ssm_a.weight")  # at most 0
        if self.decay_min is not None and self.decay_min < 0:
            g = np.clip(g, self.F(self.decay_min), self.F(0))
        decay, o = np.exp(g), np.empty((T, H, J), self.F)
        self.lap("mixer: convolution")
        half = H if T < 16 else (H + 1) // 2  # heads do not meet, so two threads take half each; more only wait for one another
        self.side_by_side(lambda a, z: walk(st["S"][a:z], q[:, a:z], k[:, :, a:z], v[:, :, a:z], beta[:, :, a:z], decay[:, a:z], o[:, a:z]), H, half)
        self.lap("mixer: recurrence")
        gate = silu(self.product(x, p + "attn_gate.weight")).reshape(T, H, J)
        y = (rms(o * gate, self.eps) * self.vec(p + "ssm_norm.weight").reshape(H, J)).reshape(T, H * J)  # the gate first, then a norm a head
        u = self.product(y, p + "attn_output.weight")
        self.lap("mixer: products")
        if keep is not None:
            keep.update(projected=c[back:].copy(), convolved=mixed, q=q, k=k, v=v, beta=beta, decay=decay, read=o, gate=gate, normed=y, S=st["S"].copy(), window=st["window"])
        return u

    # ---- attention with the sparse indexer
    def attention(self, b, x, st, keep, rec):
        """16 heads of queries on one key and one value a position, nothing rotated. A position sees itself and all before it while
        they are at most 2,048, and after that the 2,048 of them that its indexer scores best."""
        p, T, Q, D = f"blk.{b}.", len(x), self.queries, self.head
        q = self.product(x, p + "attn_q.weight").reshape(T, Q, D)
        new = {"K": self.product(x, p + "attn_k.weight"), "V": self.product(x, p + "attn_v.weight")}
        new["I"] = layernorm(self.product(x, p + "indexer.attn_k.weight"), self.eps_ln) * self.vec(p + "indexer.k_norm.weight") + self.vec(p + "indexer.k_norm.bias")
        before = len(st["K"])
        for name, rows in new.items():
            st[name] = np.concatenate([st[name], rows])  # filed first, all of them; a position looks no further than itself
        K, V, I = st["K"], st["V"], st["I"]
        choice = len(K) > self.top_k
        if choice or keep is not None:
            y = layernorm(x, self.eps_ln) * self.vec(p + "indexer.q_norm.weight") + self.vec(p + "indexer.q_norm.bias")
            iq = self.product(y, p + "indexer.attn_q_b.weight").reshape(T, self.idx_heads, self.idx_key)
            iw = self.product(x, p + "indexer.proj.weight") * self.F(1 / math.sqrt(self.idx_heads * self.idx_key))  # from x, not from its LayerNorm
        self.lap("mixer: products")
        o, scale = np.empty((T, Q * D), self.F), self.F(1 / math.sqrt(D))
        edge, left_out, positive = np.full(T, np.nan, self.F), np.zeros(T, np.int32), np.zeros(T, np.int32)
        if keep is not None:
            scores, chosen = np.full((T, len(K)), -np.inf, self.F), np.full((T, self.top_k), -1, np.int32)

        def look(a, z):
            for t in range(a, z):
                n = before + t + 1  # how many positions this one may see
                seen = slice(0, n)
                if n > self.top_k or keep is not None:
                    match = np.maximum(iq[t] @ I[:n].T, 0)  # [indexer head, position]
                    score = sum(match[h] * iw[t, h] for h in range(self.idx_heads))
                    positive[t] = np.count_nonzero(score > 0)
                    if n > self.top_k:
                        seen, edge[t], left_out[t] = best(score, self.top_k)
                    if keep is not None:
                        scores[t, :n], chosen[t, :min(n, self.top_k)] = score, np.arange(n)[seen]
                o[t] = (softmax((q[t] @ K[seen].T) * scale) @ V[seen]).reshape(-1)
        self.side_by_side(look, T, 8)
        self.lap("mixer: attention")
        u = self.product(o, p + "attn_output.weight")
        self.lap("mixer: products")
        rec.update(edge=edge, left_out=left_out, positive=positive)
        if keep is not None:
            keep.update(q=q, K=K, V=V, I=I, indexer_q=iq, indexer_w=iw, scores=scores, chosen=chosen, attended=o)
        return u

    # ---- the feed-forward parts
    def two(self, y, up, down):
        """down phi(up y): (the output, the hidden values)."""
        h = self.product(y, up)

        def bend(a, b):
            h[a:b] = phi(h[a:b])
        self.side_by_side(bend, len(h), 64)
        return self.product(h, down), h

    def expert(self, b, e, c):
        """Expert e of block b on rows c [n, latent], in one thread: (its outputs, its hidden values)."""
        up, down, ff = f"blk.{b}.ffn_up_exps.weight", f"blk.{b}.ffn_down_exps.weight", self.ff[b]
        h = phi(self.times(c, up, e * ff, ff, np.empty((len(c), ff), self.F)))
        return self.times(h, down, e * self.latent, self.latent, np.empty((len(c), self.latent), self.F)), h

    def moe(self, b, y, z, keep, rec):
        """The shared expert works on y in the full width; the router reads z, and so do the ten experts it picks, in a latent of 768."""
        p, T, lat = f"blk.{b}.", len(y), self.latent
        logits = self.product(z, p + "ffn_gate_inp.weight")
        prob = sigmoid(logits)
        order = prob + self.vec(p + "exp_probs_b.bias")  # the bias has a say in the choice and none in the weights
        picks = np.argsort(-order, axis=1, kind="stable")[:, :self.used]  # the greatest first, of equal ones the lower expert
        w = np.take_along_axis(prob, picks, 1)
        w = w / np.maximum(w.sum(1, keepdims=True, dtype=np.float64), 2.0 ** -14).astype(self.F) * self.F(self.scale)
        c = self.product(z, p + "ffn_latent_down.weight")
        self.lap("router and latent")
        # Every expert is read and decoded once, for all positions that picked it; each pick's output is kept apart.
        flat = picks.reshape(-1)
        by = np.argsort(flat, kind="stable")
        names, first = np.unique(flat[by], return_index=True)
        out, zeros = np.empty((T * self.used, lat), self.F), np.empty(T * self.used, np.uint16)

        def one(e, at):
            out[at], h = self.expert(b, e, c[at // self.used])
            zeros[at] = np.count_nonzero(h == 0, axis=1)
        list(self.pool.map(one, names.tolist(), np.split(by, first[1:])))
        out = out.reshape(T, self.used, lat)
        r = out[:, 0] * w[:, 0, None]
        for i in range(1, self.used):  # added in the order of the picks
            r += out[:, i] * w[:, i, None]
        self.lap("experts")
        n = rms(r, self.eps) * self.vec(p + "ffn_routed_norm.weight")
        routed = self.product(n, p + "ffn_latent_up.weight")
        self.lap("router and latent")
        shared, h = self.two(y, p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight")
        self.lap("shared expert")
        rec.update(picks=picks.astype(np.uint16), weights=w, zeros=zeros.reshape(T, self.used), shared_zeros=np.count_nonzero(h == 0, axis=1).astype(np.uint16))
        if keep is not None:
            keep.update(router=logits, picks=rec["picks"], weights=w, latent=c, expert_out=out, routed_sum=r, routed_normed=n, routed_out=routed, shared_hidden=h, shared_out=shared)
        return shared + routed

    # ---- a block, and the two ends
    def fresh(self, b):
        """The state of block b before a text's first token."""
        if self.recurrent[b]:
            channels = self.at[f"blk.{b}.ssm_conv1d.weight"][0][1]
            return {"S": np.zeros((self.heads, self.value, self.key), self.F), "window": np.zeros((self.taps - 1, channels), self.F)}
        return {name: np.zeros((0, n), self.F) for name, n in (("K", self.head), ("V", self.head), ("I", self.idx_key))}

    def block(self, b, s, st, keep=None):
        """Block b for the T positions whose streams are s [T, 3, 3072]: s and the block's state st are moved on in place. Returns what
        was counted. Into `keep`, if it is a dict, go the inner tensors, a row a position:

            every block      streams_in, mixer_in (x), mixer_out, streams_mid (after the mixer's WRITE), ffn_in (y), ffn_out, streams_out
            DeltaProduct     S_before and window_before, the state the first position finds; projected (raw q, k, v), convolved (after the kernel
                             and the silu), q, k (of length 1), v, beta, decay (exp of g), read (what S gives, scaled), gate (after its
                             silu), normed; S and window after the last position
            attention        q; K, V, I of all positions so far; indexer_q, indexer_w, scores (-inf for positions not seen), chosen (in rising
                             order, -1 where fewer are seen), attended
            experts          router_in (z), router (its raw output), picks, weights, latent, expert_out [T, pick, 768] (before the weights),
                             routed_sum, routed_normed, routed_out, shared_hidden, shared_out
            dense            dense_hidden"""
        p, rec = f"blk.{b}.", {}
        if keep is not None:
            keep.update(streams_in=s.copy(), **({k + "_before": v.copy() for k, v in st.items()} if self.recurrent[b] else {}))
        x = self.read(p + "hc_attn_read.weight", p + "attn_norm.weight", s)
        z = self.read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight", s) if self.ff[b] else None  # before the mixer writes
        self.lap("streams")
        u = self.delta(b, x, st, keep) if self.recurrent[b] else self.attention(b, x, st, keep, rec)
        self.write(p + "hc_attn_mix.weight", p + "hc_attn_write.weight", u, s)
        if keep is not None:
            keep.update(mixer_in=x, mixer_out=u, streams_mid=s.copy())
        if self.ff[b] or self.dense[b]:
            y = self.read(p + "hc_ffn_read.weight", p + "ffn_norm.weight", s)
            self.lap("streams")
            if self.ff[b]:
                u = self.moe(b, y, z, keep, rec)
            else:
                u, h = self.two(y, p + "ffn_up.weight", p + "ffn_down.weight")
                rec["dense_zeros"] = np.count_nonzero(h == 0, axis=1).astype(np.uint16)
                self.lap("dense part")
            self.write(p + "hc_ffn_mix.weight", p + "hc_ffn_write.weight", u, s)
            if keep is not None:
                keep.update(ffn_in=y, ffn_out=u, **({"router_in": z} if self.ff[b] else {"dense_hidden": h}))
        if keep is not None:
            keep["streams_out"] = s.copy()
        self.lap("streams")
        return rec

    def final(self, s):
        """What the output matrix and a drafting head take: [T, width]."""
        return self.read("hc_head_read.weight", "output_norm.weight", s)

    def logits(self, f):
        """[T, vocabulary] for final states f."""
        return self.product(f, "output.weight")

    def judge(self, f, targets, want, top=8):
        """For final states f [T, width], without holding all logits: a dict of `total` [T], the log of the sum of the exponentials of a
        position's logits; `nll` [T], what the position gives its target, a token (NaN where that is -1); `top_ids` and `top_logits` [T, top], the
        greatest first; and `logits` [len(want), vocabulary] of the positions `want`."""
        T, targets, some = len(f), np.asarray(targets), np.empty((len(want), self.vocab), self.F)
        hit = np.full(T, np.nan)

        def rows(a, b):
            y = self.times(f, "output.weight", a, b - a, np.empty((T, b - a), self.F))
            some[:, a:b] = y[want]
            inside = np.flatnonzero((targets >= a) & (targets < b))
            hit[inside] = y[inside, targets[inside] - a]
            most = y.max(1).astype(np.float64)
            ids = np.argpartition(-y, min(top, b - a) - 1, axis=1)[:, :top]
            return most, np.exp(y - most[:, None]).sum(1), ids + a, np.take_along_axis(y, ids, 1)
        parts = self.side_by_side(rows, self.vocab, 1024)
        most, sums = np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts])
        peak = most.max(0)
        total = peak + np.log((np.exp(most - peak) * sums).sum(0))
        ids, y = np.concatenate([p[2] for p in parts], 1), np.concatenate([p[3] for p in parts], 1)
        order = np.lexsort((ids, -y), axis=1)[:, :top]
        self.lap("output matrix")
        return {"nll": total - hit, "total": total, "top_ids": np.take_along_axis(ids, order, 1), "top_logits": np.take_along_axis(y, order, 1), "logits": some}


# ---- a pass over a text, in jobs
def read_tokens(path):
    if path.endswith(".bin"):
        return np.fromfile(path, "<u4").tolist()
    with open(path, encoding="utf-8") as f:
        return [int(t) for t in json.load(f)]


def places(spec, last):
    """'3,4,10-12' -> [3, 4, 10, 11, 12]; 'all' -> 0..last; 'last' -> [last]."""
    if spec in ("all", "last"):
        return list(range(last + 1)) if spec == "all" else [last]
    ends = [part.split("-") for part in spec.split(",")]
    return sorted({i for e in ends for i in range(int(e[0]), int(e[-1]) + 1)})


def option(opts, name, default=None):
    return opts[opts.index(name) + 1] if name in opts else default


def store(path, save, *args, **arrays):
    """Writes a file whole or not at all: under another name first."""
    with open(path + ".part", "wb") as f:
        save(f, *args, **arrays)
    os.replace(path + ".part", path)


def store_json(path, value):
    store(path, lambda f: f.write(json.dumps(value).encode()))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def agree(info, setting):
    """Whether a pass was made with this setting."""
    return all(info.get(k, False) == v for k, v in setting.items())


def load_block(state_dir, b, names=None):
    with np.load(os.path.join(state_dir, f"block-{b:02d}.npz")) as f:
        return {k: f[k] for k in f.files if names is None or k in names}


STATE = ("S", "window", "K", "V", "I")


def load_state(m, state_dir):
    """The state of every block after a finished pass, to go on from."""
    return [load_block(state_dir, b, STATE) for b in range(m.blocks)]


def picture_rows(path, width):
    """A picture's rows of a .npy, or of the engine's file: its columns and rows of tokens, then f32."""
    return np.load(path).astype(np.float32) if path.endswith(".npy") else np.fromfile(path, "<f4", offset=8).reshape(-1, width)


def run(model_path, tokens_path, state_dir, seconds=100, *opts):
    """One resumable pass over the tokens of a file; see the top of this file."""
    t0, seconds, tokens, after = time.time(), float(seconds), read_tokens(tokens_path), option(opts, "--after")
    earlier = load_json(os.path.join(after, "run.json")) if after else {"text": []}
    text = earlier["text"] + tokens
    rows, at = option(opts, "--rows"), int(option(opts, "--at", 0))
    os.makedirs(state_dir, exist_ok=True)
    with Model(model_path, int(option(opts, "--threads", 0)), "--f64" in opts, int(option(opts, "--top-k", 0)) or None) as m:
        m.like_llama_cpu = "--like-llama-cpu" in opts
        how = {"model": os.path.basename(model_path), "top_k": m.top_k, "f64": "--f64" in opts, "like_llama_cpu": m.like_llama_cpu}
        assert not after or (earlier["done"] and agree(earlier, how)), f"{after} holds an unfinished pass, or one of another setting"
        setting = {**how, "text": text, "first": len(earlier["text"])}
        rows = picture_rows(rows, m.width) if rows else None
        if rows is not None:
            assert rows.shape[1] == m.width and 0 <= at <= len(tokens) - len(rows) and not after, f"rows {rows.shape} at {at} of {len(tokens)} tokens"
            setting["rows"] = [at, len(rows), hashlib.sha256(rows.tobytes()).hexdigest()]
        info = {**setting, "hidden": m.ff, "hidden_dense": m.dense, "experts": m.experts, "seconds": {}, "read_gb": 0, "wall": 0, "done": False}
        info_path = os.path.join(state_dir, "run.json")
        if os.path.exists(info_path):
            info = load_json(info_path)
            assert agree(info, setting), f"{state_dir} holds another pass"
            if info["done"]:
                return print(f"done before: {state_dir}")
        store_json(info_path, info)
        show = places(option(opts, "--tensors"), m.blocks - 1) if "--tensors" in opts else []
        states = load_state(m, after) if after else [m.fresh(b) for b in range(m.blocks)]
        streams = {int(f[8:10]): os.path.join(state_dir, f) for f in os.listdir(state_dir) if f.startswith("streams-") and f.endswith(".npy")}
        begun = done = max(streams, default=0)  # blocks finished; the streams after them are kept, for the next job
        s = np.load(streams[done]) if done else m.embed(tokens)
        if rows is not None and not done:
            s[at:at + len(rows)] = rows[:, None]
        m.lap("reading the streams back" if done else "embedding")
        longest = 0.0
        while done < m.blocks and (done == begun or time.time() - t0 + 1.3 * longest < seconds):  # one block a job at the least
            b, t1, before = done, time.time(), (dict(m.seconds), m.read_bytes, m.read_seconds)
            keep = {} if b in show else None
            rec = m.block(b, s, states[b], keep)
            store(os.path.join(state_dir, f"block-{b:02d}.npz"), np.savez, **states[b], **rec)
            if keep is not None:
                store(os.path.join(state_dir, f"tensors-{b:02d}.npz"), np.savez, **keep)
            states[b], done = None, b + 1
            streams[done] = os.path.join(state_dir, f"streams-{done:02d}.npy")
            store(streams[done], np.save, s)
            if b in streams:
                os.remove(streams.pop(b))
            m.lap("writing the state")
            longest = max(longest, time.time() - t1)
            kind = ("DeltaProduct" if m.recurrent[b] else "attention") + (" + experts" if m.ff[b] else " + dense" if m.dense[b] else "")
            parts = {k: v - before[0].get(k, 0) for k, v in m.seconds.items()}
            print(f"block {b:2d} {kind:22} {time.time() - t1:6.2f} s: " + ", ".join(f"{k} {v:.2f}" for k, v in parts.items() if v >= 0.05)
                  + f" | {(m.read_bytes - before[1]) / 1e9:.2f} GB read in {(m.read_seconds - before[2]) / m.threads:.2f} s a thread", flush=True)
        head = 3 + len(tokens) * m.vocab * m.width / 2e11  # seconds the output matrix may take: 2e11 products a second and its decoding
        info["done"] = done == m.blocks and (begun == done or time.time() - t0 + head < seconds)
        if info["done"]:
            finish(m, state_dir, s, tokens, setting["first"], option(opts, "--logits", "last"), after)
            os.remove(streams[done])
        book(info, m, t0)
        store_json(info_path, info)
        if not info["done"]:
            return print(f"stopped after {done} of {m.blocks} blocks and {time.time() - t0:.0f} s: run again to go on", flush=True)
    with np.load(os.path.join(state_dir, "head.npz")) as f:
        nll, top = f["nll"], f["top_ids"][:, 0]
    known = nll[np.isfinite(nll)]
    print(f"done: {len(tokens)} positions in {info['wall']:.0f} s of all jobs, {info['read_gb']:.1f} GB read. By part: {by_part(info)}")
    if len(known):
        print(f"mean negative log-likelihood of {len(known)} tokens: {known.mean():.4f} nats (perplexity {math.exp(known.mean()):.2f}); "
              f"the likeliest token was the right one {np.count_nonzero(top[:-1] == np.array(tokens[1:]))} times of {len(tokens) - 1}")
    counts(state_dir)


def finish(m, state_dir, s, tokens, first, asked, after):
    """After the last block: the final states, the logits at the positions asked for, every token's likelihood, the trace."""
    T, f = len(tokens), m.final(s)
    ask = [p for p in places(asked, first + T - 1) if first <= p < first + T]
    want = sorted({p - first for p in ask} | {T - 1})
    out = m.judge(f, tokens[1:] + [-1], want)
    nll = np.concatenate([[np.nan], out["nll"][:-1]])  # of each token of this pass, by the position before it
    if after:  # of the first one by the last logits of the pass before
        y = np.load(os.path.join(after, "last.npy")).astype(np.float64)
        nll[0] = np.log(np.exp(y - y.max()).sum()) + y.max() - y[tokens[0]]
    store(os.path.join(state_dir, "head.npz"), np.savez, nll=nll, total=out["total"], top_ids=out["top_ids"].astype(np.int32), top_logits=out["top_logits"])
    store(os.path.join(state_dir, "logits.npy"), np.save, out["logits"][[want.index(p - first) for p in ask]])
    store(os.path.join(state_dir, "logits-positions.npy"), np.save, np.array(ask, np.int64))
    store(os.path.join(state_dir, "last.npy"), np.save, out["logits"][-1])
    store(os.path.join(state_dir, "final.npy"), np.save, f)
    trace(m, state_dir)
    m.lap("writing the state")


def book(info, m, t0):
    """Adds a job's times and bytes to those of the jobs before it."""
    info["seconds"] = {k: round(info["seconds"].get(k, 0) + m.seconds.get(k, 0), 3) for k in {**info["seconds"], **m.seconds}}
    info["read_gb"], info["wall"] = round(info["read_gb"] + m.read_bytes / 1e9, 3), round(info["wall"] + time.time() - t0, 1)


def by_part(info):
    return ", ".join(f"{k} {v:.1f}" for k, v in sorted(info["seconds"].items(), key=lambda kv: -kv[1]))


def trace(m, state_dir):
    """The picks of a pass as the engine reads a routing trace (tiers.rs, `Trace`), and their weights beside them."""
    recs = [load_block(state_dir, b, ("picks", "weights")) for b in range(m.blocks) if m.ff[b]]
    if not recs:
        return
    picks, weights = (np.stack([r[k] for r in recs], 1) for k in ("picks", "weights"))  # [token, expert block, pick]
    wide = "<u2" if m.experts > 256 else np.uint8
    head = np.array([picks.shape[1], picks.shape[0], picks.shape[2], m.experts], "<u4").tobytes()
    store(os.path.join(state_dir, "trace.bin"), lambda f: f.write(head + picks.astype(wide).tobytes()))
    store(os.path.join(state_dir, "trace-weights.f32"), lambda f: f.write(weights.astype("<f4").tobytes()))


def counts(state_dir):
    """What a finished pass counted: the hidden values that are exactly 0, and the ties of the indexer's choice."""
    info = load_json(os.path.join(state_dir, "run.json"))
    print("Hidden values that are exactly 0 after the activation, in %: of a pick of an expert (mean, 10th and 90th percentile of the picks), of the shared\n"
          "expert, of the dense part. Choices of the indexer; those where the last position kept and the first left out score the same; those of them at 0;\n"
          "how many scores are above 0 (least, median).")
    all_picks = []
    for b, (ff, dense) in enumerate(zip(info["hidden"], info["hidden_dense"])):
        r, line = load_block(state_dir, b, ("picks", "zeros", "shared_zeros", "dense_zeros", "edge", "left_out", "positive")), f"block {b:2d}:"
        if ff:
            z = r["zeros"] / ff * 100
            line += (f" picks {z.mean():.1f} ({np.percentile(z, 10):.0f} to {np.percentile(z, 90):.0f}), shared {r['shared_zeros'].mean() / ff * 100:.1f},"
                     f" {len(np.unique(r['picks']))} experts picked")
            all_picks.append(z.mean())
        if dense:
            line += f" dense {r['dense_zeros'].mean() / dense * 100:.1f}"
        at = np.isfinite(r["edge"]) if "edge" in r else np.zeros(1, bool)
        if at.any():
            tied = r["left_out"][at] > 0
            line += (f"; {at.sum()} choices, {tied.sum()} tied, {(tied & (r['edge'][at] == 0)).sum()} at 0,"
                     f" above 0: {r['positive'][at].min()}, {np.median(r['positive'][at]):.0f}")
        if not line.endswith(":"):
            print(line)
    if all_picks:
        print(f"all expert blocks: {np.mean(all_picks):.1f}% of a pick's hidden values are exactly 0")


# ---- going on, a token at a time
def write(model_path, state_dir, out_dir, count, seconds=100, *opts):
    """COUNT tokens more after a finished pass, each the likeliest one (of equal ones the lowest number), one token at a time; an end of
    sequence ends it. OUT_DIR gets the state after them, itself a finished pass to go on from, so the same command goes on where
    it was stopped by its SECONDS."""
    t0, seconds, count, longest = time.time(), float(seconds), int(count), 0.0
    again = os.path.exists(os.path.join(out_dir, "run.json"))
    source = out_dir if again else state_dir
    info = load_json(os.path.join(source, "run.json"))
    assert info["done"], f"{source} holds an unfinished pass"
    if not again:
        info.update(first=len(info["text"]), seconds={}, read_gb=0, wall=0)
    with Model(model_path, int(option(opts, "--threads", 0)), info["f64"], info["top_k"]) as m:
        m.like_llama_cpu = info.get("like_llama_cpu", False)
        states, last = load_state(m, source), np.load(os.path.join(source, "last.npy"))
        recs = [{k: [v] for k, v in load_block(source, b).items() if again and k not in STATE} for b in range(m.blocks)]
        print(f"{m.hold() / 1e9:.2f} GB of fixed weights held after {time.time() - t0:.1f} s", flush=True)
        m.lap("reading the fixed weights")
        had = len(info["text"])
        while len(info["text"]) - info["first"] < count and info["text"][-1] != m.eos and time.time() - t0 + 1.3 * longest < seconds:
            t1 = time.time()
            info["text"].append(int(np.argmax(last)))
            s = m.embed(info["text"][-1:])
            m.lap("embedding")
            for b in range(m.blocks):
                for k, v in m.block(b, s, states[b]).items():
                    recs[b].setdefault(k, []).append(v)
            last = m.logits(m.final(s))[0]
            m.lap("output matrix")
            longest = max(longest, time.time() - t1)
        os.makedirs(out_dir, exist_ok=True)
        for b in range(m.blocks):
            store(os.path.join(out_dir, f"block-{b:02d}.npz"), np.savez, **states[b], **{k: np.concatenate(v) for k, v in recs[b].items()})
        store(os.path.join(out_dir, "last.npy"), np.save, last)
        new = info["text"][info["first"]:]
        if new:
            trace(m, out_dir)
        m.lap("writing the state")
        book(info, m, t0)
        store_json(os.path.join(out_dir, "run.json"), info)
        over = len(new) >= count or new[-1:] == [m.eos]
    print(f"{len(new)} tokens written, {len(info['text']) - had} of them in this job of {time.time() - t0:.1f} s{'' if over else ': run again to go on'}."
          f" By part, of all jobs: {by_part(info)}")
    print("tokens: " + json.dumps(new))
    print("text: " + spell(model_path, new))


def spell(model_path, tokens):
    """The text of tokens. The vocabulary holds each token's bytes as the characters GPT-2's table gives them; a file without one gives numbers."""
    vocab = header(model_path, keep=("tokenizer.ggml.tokens",))[0].get("tokenizer.ggml.tokens")
    if vocab is None:
        return " ".join(map(str, tokens))
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]  # these stand for themselves, the other bytes for 256, 257, ...
    byte = {chr(c): c for c in plain} | {chr(256 + i): c for i, c in enumerate(c for c in range(256) if c not in plain)}
    return b"".join(bytes(byte[c] for c in vocab[t]) if all(c in byte for c in vocab[t]) else vocab[t].encode() for t in tokens).decode("utf-8", "replace")


def distance(ref, other):
    """Rows of logits against each other: (KL(ref || other) in nats, the same likeliest token, the largest difference once each row is centred)."""
    ref, other = (np.asarray(v, np.float64) - np.mean(v, axis=-1, keepdims=True, dtype=np.float64) for v in (ref, other))
    lp, lq = (v - np.log(np.exp(v - v.max(-1, keepdims=True)).sum(-1, keepdims=True)) - v.max(-1, keepdims=True) for v in (ref, other))
    return (np.exp(lp) * (lp - lq)).sum(-1), ref.argmax(-1) == other.argmax(-1), np.abs(ref - other).max(-1)


def same(a, b):
    """Two finished passes over the same text, however each was cut (one batch, several, a token at a time; 32 or 64 bits): how far apart
    their states are, and on the positions both of them ran, their picks, final states and logits."""
    A, B = (load_json(os.path.join(d, "run.json")) for d in (a, b))
    assert A["done"] and B["done"] and A["text"] == B["text"], "not the same text"
    first, n = max(A["first"], B["first"]), len(A["text"])
    worst, sets, orders, total = {}, 0, 0, 0
    for i in range(len(A["hidden"])):
        x, y = load_block(a, i), load_block(b, i)
        for k in STATE:
            if k in x:
                worst[k] = max(worst.get(k, (0, 0)), (float(np.abs(x[k] - y[k]).max() / np.abs(x[k]).max()), i))
        if "picks" in x:
            p, q = x["picks"][first - n:], y["picks"][first - n:]
            sets, orders, total = sets + int((np.sort(p, 1) == np.sort(q, 1)).all(1).sum()), orders + int((p == q).all(1).sum()), total + len(p)
    print("states, the largest difference as a share of the largest number: " + ", ".join(f"{k} {v:.1e} (block {i})" for k, (v, i) in worst.items()))
    print(f"picks of positions {first} to {n - 1}: {total} choices, the same experts in {sets}, in the same order in {orders}")
    tell("the last position", *(np.load(os.path.join(d, "last.npy"))[None] for d in (a, b)))
    if all(os.path.exists(os.path.join(d, "logits-positions.npy")) for d in (a, b)):
        at = [np.load(os.path.join(d, "logits-positions.npy")) for d in (a, b)]
        both = np.intersect1d(*at)
        if len(both):
            tell("the positions both hold logits of", *(np.load(os.path.join(d, "logits.npy"), mmap_mode="r")[np.searchsorted(p, both)] for d, p in zip((a, b), at)))


def tell(what, ref, other):
    kl, top, most = distance(ref, other)
    print(f"logits of {what} ({len(kl)}): KL {kl.mean():.2e} on average, {kl.max():.2e} at most; the same likeliest token at {np.count_nonzero(top)};"
          f" largest difference {most.max():.2e} of numbers up to {np.abs(ref).max():.1f}")


def compare(state_dir, results):
    """A finished pass (--logits all) against the logits llama-results wrote for the same tokens."""
    at = header(results)[1]
    with open(results, "rb") as f:
        f.seek(at["tokens"][2])
        tokens = np.fromfile(f, "<i4", math.prod(at["tokens"][0])).tolist()
        f.seek(at["logits"][2])
        theirs = np.fromfile(f, "<f4", math.prod(at["logits"][0])).reshape(len(tokens), -1)
    ours, places_ = (np.load(os.path.join(state_dir, n)) for n in ("logits.npy", "logits-positions.npy"))
    assert load_json(os.path.join(state_dir, "run.json"))["text"] == tokens, "other tokens"
    tell("this pass, and llama.cpp's", ours, theirs[places_])


# ---- files for the engine
def check(state_dir, out_path):
    """A finished pass (--tensors all --logits all) as one file for the engine to reproduce. Little-endian, in this order:

        u32 [8]              blocks B, blocks with experts L, tokens T, width d, latent width c, vocabulary V, picks K, experts E
        u32 [L]              which blocks have experts
        u32 [T]              the tokens
        f32 [T][B][d]        the mixer's input x of every block
        f32 [T][L][d]        the router's input z
        f32 [T][L][c]        the experts' input, z in the latent
        u16 [T][L][K]        the experts picked, best first
        f32 [T][V]           the natural log-softmax of the logits"""
    info = load_json(os.path.join(state_dir, "run.json"))
    blocks, of = range(len(info["hidden"])), [b for b, n in enumerate(info["hidden"]) if n]

    def stack(name, some):  # [token, block, ...]
        rows = []
        for b in some:
            with np.load(os.path.join(state_dir, f"tensors-{b:02d}.npz")) as f:
                rows.append(f[name])
        return np.stack(rows, 1)
    x, z, c, picks = stack("mixer_in", blocks), stack("router_in", of), stack("latent", of), stack("picks", of)
    y = np.load(os.path.join(state_dir, "logits.npy")).astype(np.float64)
    assert info["first"] == 0 and len(y) == len(x) == len(info["text"]), "a pass from a text's first token, with the logits of all"
    y -= y.max(1, keepdims=True)
    y -= np.log(np.exp(y).sum(1, keepdims=True))
    counts_ = [x.shape[1], z.shape[1], len(x), x.shape[2], c.shape[2], y.shape[1], picks.shape[2], info["experts"]]
    with open(out_path, "wb") as f:
        for a in (np.array(counts_, "<u4"), np.array(of, "<u4"), np.array(info["text"], "<u4"), x.astype("<f4"), z.astype("<f4"), c.astype("<f4"), picks.astype("<u2"), y.astype("<f4")):
            a.tofile(f)
    print(f"{out_path}: {os.path.getsize(out_path):,} bytes; blocks, those with experts, tokens, width, latent, vocabulary, picks, experts: {counts_}")


def expert_check(model_path, out_path, block=5, expert=7):
    """One expert on one input: u32 block, u32 expert, then its input and its output, f32 [768] each."""
    b, e = int(block), int(expert)
    with Model(model_path, 1) as m:
        x = np.sin(np.arange(m.latent) * 0.1).astype(np.float32)[None]
        with open(out_path, "wb") as f:
            for a in (np.array([b, e], "<u4"), x.astype("<f4"), m.expert(b, e, x)[0].astype("<f4")):
                a.tofile(f)


# ---- checks without the model
def tiny(path, seed=1, blocks=("M-", "M", "*E", "ME", "M", "*E", "M-"), small=False, parts=1, top_k=6, streams_mixed=True):
    """Writes a small random model of this architecture, with real packings (small: those of the 2-bit file, else those of the 4-bit
    file), four stored dims and, if parts is 2, split. blocks: M a DeltaProduct, * attention; - a dense part, E experts, nothing: neither.
    Without `streams_mixed` a stream keeps a share of itself alone, as in the makers' file: the engine refuses any other."""
    r, tensors = np.random.default_rng(seed), []
    W, H, D, J, U, Q, HD, h, d, E, lat, ff, wide, vocab = 256, 2, 128, 64, 3, 2, 32, 2, 32, 12, 256, 256, 256, 64

    def put(name, typ, dims, raw):
        tensors.append((name, list(dims) + [1] * (4 - len(dims)), typ, raw))

    def plain(name, a, typ=F32):
        a = np.ascontiguousarray(a, np.float32)
        raw = {F32: a, F16: a.astype("<f2"), BF16: (a.view(np.uint32) >> 16).astype("<u2")}[typ]
        put(name, typ, a.shape[::-1], raw.tobytes())

    def matrix(name, typ, dims, gain=1.0):
        """Random bytes whose scales make a product of this matrix with numbers near 1 come out near `gain`."""
        n, size = math.prod(dims), gain / math.sqrt(dims[0])
        if dims[0] % BLOCK[typ][0]:
            typ = Q8_0
        if typ in (F32, F16, BF16):
            return plain(name, r.standard_normal(dims[::-1]) * size, typ)
        if typ in kquants.BLOCK:
            b = np.frombuffer(kquants.random_blocks(typ, n // 256, r), np.uint8).reshape(n // 256, -1)
            scales = dict(zip(kquants.HALVES[typ], (1.0, {13: 15.5, 10: 1.5}.get(typ))))  # Q5_K and Q2_K: a minimum that brings the mean to 0
            unit = float(np.sqrt(np.mean(np.square(decode(halves(b, scales).reshape(-1), typ)))))
            b = halves(b, {at: v * size / unit for at, v in scales.items()})
        else:
            b = r.integers(0, 256, (n // 32, BLOCK[typ][1]), dtype=np.uint8)
            if typ == Q8_0:
                b = halves(b, {0: size / 74})
            else:
                b[:, 0] = round(math.log2(size / 5.9)) + 128 + r.integers(-1, 2, len(b))
        put(name, typ, dims, b.tobytes())

    def halves(blocks_, values):
        """The blocks with the half floats at these bytes of each set to these values."""
        b = blocks_.copy()
        for at, v in values.items():
            b[:, at:at + 2] = np.frombuffer(np.array(v, "<f2").tobytes(), np.uint8)
        return b

    def norm(name, n, bias=0.0):
        plain(name + ".weight", 1 + 0.2 * r.standard_normal(n))
        if bias:
            plain(name + ".bias", bias * r.standard_normal(n))

    def streams(p, part):
        some = lambda: 1 / (1 + np.exp(-r.standard_normal(3)))  # noqa: E731
        plain(f"{p}hc_{part}_read.weight", some())
        plain(f"{p}hc_{part}_write.weight", 2 * some())
        plain(f"{p}hc_{part}_mix.weight", np.diag(1 - 0.1 * some()) + (0.05 * r.standard_normal((3, 3)) if streams_mixed else 0))  # not diagonal, so that it shows which way it lies
    six, five, up, down = (14, 13, (18, 21), (10, 21, 18, 22, 17)) if small else (Q8_0, Q8_0, (MXFP4,), (MXFP4,))  # Q6_K, Q5_K, IQ3_XXS, IQ3_S; Q2_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS
    matrix("token_embd.weight", five, (W, vocab), math.sqrt(W))
    matrix("output.weight", five, (W, vocab), 2)
    norm("output_norm", W)
    plain("hc_head_read.weight", [0.78, 0.055, 0.52])
    for b, kind in enumerate(blocks):
        p = f"blk.{b}."
        norm(p + "attn_norm", W)
        streams(p, "attn")
        if kind[0] == "M":
            for name, typ, dims, gain in (("attn_q", six, (W, H * D), 1), ("attn_k", five, (W, U * H * D), 1), ("attn_v", six, (W, U * H * J), 1),
                                          ("attn_gate", six, (W, H * J), 2), ("attn_output", six, (H * J, W), 1),
                                          ("ssm_alpha", BF16 if small else Q8_0, (W, H), 1), ("ssm_beta", BF16 if small and b % 2 else Q8_0, (W, U * H), 1)):
                matrix(f"{p}{name}.weight", typ, dims, gain)
            plain(p + "ssm_conv1d.weight", 0.5 * r.standard_normal((H * (D + U * (D + J)), 4)))
            plain(p + "ssm_a.weight", -np.exp(0.5 * r.standard_normal(H)))
            plain(p + "ssm_dt.bias", r.standard_normal(H) * 3 - 6)
            norm(p + "ssm_norm", H * J)
        else:
            for name, typ, dims, gain in (("attn_q", six, (W, Q * HD), 3), ("attn_k", Q8_0, (W, HD), 2), ("attn_v", Q8_0, (W, HD), 1),
                                          ("attn_output", six, (Q * HD, W), 1), ("indexer.attn_q_b", Q8_0, (W, h * d), 1), ("indexer.attn_k", Q8_0, (W, d), 1),
                                          ("indexer.proj", F32, (W, h), 1)):
                matrix(f"{p}{name}.weight", typ, dims, gain)
            norm(p + "indexer.q_norm", W, 0.1)
            norm(p + "indexer.k_norm", d, 1.0)  # a bias this large makes keys alike, and scores of exactly 0 common
        if kind[1:]:
            norm(p + "ffn_norm", W)
            streams(p, "ffn")
        if kind[1:] == "-":
            matrix(p + "ffn_up.weight", five, (W, wide), 3)
            matrix(p + "ffn_down.weight", five, (wide, W))
        if kind[1:] == "E":
            plain(p + "hc_moe_read.weight", 1 / (1 + np.exp(-r.standard_normal(3))))
            norm(p + "ffn_pre_exp_norm", W)
            norm(p + "ffn_routed_norm", lat)
            plain(p + "exp_probs_b.bias", 0.05 * r.standard_normal(E))
            for name, typ, dims, gain in (("ffn_gate_inp", F32, (W, E), 2), ("ffn_latent_down", Q8_0, (W, lat), 3), ("ffn_latent_up", Q8_0, (lat, W), 1),
                                          ("ffn_up_shexp", six, (W, ff), 3), ("ffn_down_shexp", six, (ff, W), 1),
                                          ("ffn_up_exps", up[b % len(up)], (lat, ff, E), 3), ("ffn_down_exps", down[b % len(down)], (ff, lat, E), 1)):
                matrix(f"{p}{name}.weight", typ, dims, gain)

    def text(v):
        return len(v.encode()).to_bytes(8, "little") + v.encode()

    def setting(key, v):
        if isinstance(v, list):
            return text(key) + np.array([9, 5], "<u4").tobytes() + np.array(len(v), "<u8").tobytes() + np.array(v, "<i4").tobytes()
        of = {bool: (7, lambda: bytes([v])), int: (4, lambda: np.array(v, "<u4").tobytes()), float: (6, lambda: np.array(v, "<f4").tobytes()), str: (8, lambda: text(v))}
        typ, raw = of[type(v)]
        return text(key) + np.array(typ, "<u4").tobytes() + raw()
    settings = {
        "block_count": len(blocks), "embedding_length": W, "feed_forward_length": [wide * (k[1:] == "-") for k in blocks],
        "expert_feed_forward_length": [ff * (k[1:] == "E") for k in blocks], "attention.head_count": Q, "attention.head_count_kv": [int(k[0] == "*") for k in blocks],
        "attention.key_length": HD, "attention.value_length": HD, "attention.layer_norm_rms_epsilon": 1e-5, "attention.layer_norm_epsilon": 1e-6,
        "attention.indexer.head_count": h, "attention.indexer.key_length": d, "attention.indexer.top_k": top_k, "expert_count": E, "expert_used_count": 3,
        "expert_shared_count": 1, "expert_weights_scale": 3.16, "expert_weights_norm": True, "expert_gating_func": 2, "moe_latent_size": lat,
        "router_bias_space": "score", "ssm.conv_kernel": 4, "ssm.group_count": H, "ssm.state_size": D, "ssm.time_step_rank": H, "ssm.inner_size": H * J,
        "hyper_connection.count": 3}
    settings = {"general.architecture": "nemochonk", **{"nemochonk." + k: v for k, v in settings.items()}}
    names = [path] if parts == 1 else [f"{path[:-5]}-{i + 1:05d}-of-{parts:05d}.gguf" for i in range(parts)]
    for i, name in enumerate(names):
        mine = tensors[len(tensors) * i // parts:len(tensors) * (i + 1) // parts]
        keys = (settings if i == 0 else {}) | ({"split.no": i, "split.count": parts, "split.tensors.count": len(tensors)} if parts > 1 else {})
        head, data = b"GGUF" + np.array(3, "<u4").tobytes() + np.array([len(mine), len(keys)], "<u8").tobytes() + b"".join(setting(k, v) for k, v in keys.items()), b""
        for tensor, dims, typ, raw in mine:
            head += text(tensor) + np.array(len(dims), "<u4").tobytes() + np.array(dims, "<u8").tobytes() + np.array(typ, "<u4").tobytes() + np.array(len(data), "<u8").tobytes()
            data += raw + bytes(-len(raw) % 32)
        with open(name, "wb") as f:
            f.write(head + bytes(-len(head) % 32) + data)
    return names[0]


def passes(m, tokens, cuts):
    """The tokens in batches of the given sizes: (logits at every position, the blocks' states, the picks, how many choices of the indexer were tied)."""
    states, at, out, picks, tied = [m.fresh(b) for b in range(m.blocks)], 0, [], [], 0
    for n in cuts:
        s = m.embed(tokens[at:at + n])
        recs = [m.block(b, s, states[b]) for b in range(m.blocks)]
        out.append(m.logits(m.final(s)))
        picks.append(np.stack([rec["picks"] for rec in recs if "picks" in rec], 1))
        tied += sum(np.count_nonzero(rec["left_out"]) for rec in recs if "left_out" in rec)
        at += n
    return np.concatenate(out), states, np.concatenate(picks), tied


def selfcheck():
    """What can be checked without the model file."""
    # The packings, on blocks made by hand.
    e, codes = 126, bytes((j | (15 - j) << 4) for j in range(16))
    want = [v / 4 for v in (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)]
    assert decode(np.frombuffer(bytes([e]) + codes, np.uint8), MXFP4).tolist() == want + want[::-1]
    assert np.array_equal(POWER[1:255], np.exp2(np.arange(1, 255) - 128.0).astype(np.float32)) and POWER[0] == 2.0 ** -128
    raw = np.frombuffer(np.array(0.5, "<f2").tobytes() + np.arange(-16, 16, dtype=np.int8).tobytes(), np.uint8)
    assert decode(raw, Q8_0).tolist() == [v / 2 for v in range(-16, 16)]
    assert decode(np.array([0x3FC0, 0xC010], "<u2").view(np.uint8), BF16).tolist() == [1.5, -2.25] == decode(np.array([1.5, -2.25], "<f2").view(np.uint8), F16).tolist()
    kquants.selfcheck()
    x = np.array([[1, -0.5, 0.25, 1 / 254] + [0] * 28 + [1e-38, -1e-6] + [0] * 30], np.float32)  # 0.5 is 63.5 of 127 and goes to 64, the even one
    assert eight_bits(x).tolist() == [[c * float(np.float16(np.float32(1) / 127)) for c in (127, -64, 32, 0)] + [0] * 60]

    # The rule for ties, against sorting by (score, position); softplus where 1 + exp(v) is 1.
    r = np.random.default_rng(5)
    for n in (7, 30, 200):
        for k in (1, 6, n - 1):
            for spread in (1, 3, 40):
                score = np.maximum(r.integers(-spread, spread + 1, n), 0).astype(np.float32) * r.choice([1, -1], n).astype(np.float32)
                order = sorted(range(n), key=lambda j: (-score[j], j))
                got, edge, left = best(score, k)
                assert got.tolist() == sorted(order[:k]) and edge == score[order[k - 1]] and left == sum(score[j] == edge for j in order[k:])
    v = np.array([-60, -19.1, -1, 0, 3, 20, 90], np.float32)
    assert np.allclose(softplus(v), [math.log1p(math.exp(x)) for x in v.tolist()], rtol=2e-7, atol=0)

    # Small models: a text in one batch, in several and a token at a time; in 32 and in 64 bits.
    with tempfile.TemporaryDirectory() as folder:
        for small in (False, True):
            path = tiny(os.path.join(folder, f"tiny{small:d}.gguf"), 3 + small, small=small, parts=2)
            tokens = np.random.default_rng(2).integers(0, 64, 40).tolist()
            for f64, limit in ((True, 1e-12), (False, 1e-4)):
                with Model(path, threads=2, f64=f64) as m:
                    whole, states, picks, tied = passes(m, tokens, [40])
                    far = []
                    for cuts in ([1] * 40, [1, 5, 2, 32], [30, 10]):
                        y, st, q, _ = passes(m, tokens, cuts)
                        far.append(max(np.abs(y - whole).max() / np.abs(whole).max(), *(np.abs(a[k] - b[k]).max() / np.abs(a[k]).max() for a, b in zip(states, st) for k in a)))
                        assert np.array_equal(q, picks) and far[-1] < limit, (small, f64, cuts, far)
                    print(f"small model, packings {sorted({t[1] for t in m.at.values()})}, {64 if f64 else 32} bits, 40 tokens, {len(np.unique(picks.reshape(-1, 3), axis=0))}"
                          f" sets of experts, {tied} ties at the indexer's edge: one at a time, in batches of 1, 5, 2, 32 and of 30, 10 against one batch: the same picks;"
                          f" the largest difference of logits and states, as a share of the largest number, {', '.join(f'{x:.1e}' for x in far)}")
        # The jobs: a pass stopped after every block and gone on with, a second text after it, tokens written after it.
        out = [os.path.join(folder, n) for n in ("a", "b", "c", "d")]
        for name, some in (("all", tokens), ("head", tokens[:25]), ("tail", tokens[25:])):
            store_json(os.path.join(folder, name + ".json"), some)
        while not os.path.exists(os.path.join(out[0], "run.json")) or not load_json(os.path.join(out[0], "run.json"))["done"]:
            run(path, os.path.join(folder, "all.json"), out[0], 0, "--logits", "all", "--tensors", "all", "--threads", "2")
        run(path, os.path.join(folder, "head.json"), out[1], 100, "--threads", "2")
        run(path, os.path.join(folder, "tail.json"), out[2], 100, "--after", out[1], "--logits", "all", "--threads", "2")
        same(out[0], out[2])
        a, c = (np.load(os.path.join(d, "head.npz"))["nll"] for d in (out[0], out[2]))
        y = np.load(os.path.join(out[0], "logits.npy")).astype(np.float64)
        p = y - np.log(np.exp(y).sum(1, keepdims=True))
        assert np.allclose(a[1:], -p[np.arange(39), tokens[1:]], atol=1e-5) and np.allclose(a[25:], c, atol=1e-4) and np.isnan(a[0])
        write(path, out[0], out[3], 3, 100, "--threads", "2")
        info = load_json(os.path.join(out[3], "run.json"))
        with Model(path, threads=2) as m:
            y = passes(m, info["text"], [43])[0]
        assert info["text"][40:] == y[39:42].argmax(1).tolist() and np.allclose(y[42], np.load(os.path.join(out[3], "last.npy")), atol=1e-4 * np.abs(y).max())
        check(out[0], os.path.join(folder, "check.bin"))
        size = 4 * (8 + 3 + 40 + 40 * (7 * 256 + 3 * 256 + 3 * 256 + 64)) + 2 * 40 * 3 * 3
        assert os.path.getsize(os.path.join(folder, "check.bin")) == size
        t = np.fromfile(os.path.join(out[0], "trace.bin"), np.uint8)
        assert t[:16].view("<u4").tolist() == [3, 40, 3, 12] and np.array_equal(t[16:].reshape(40, 3, 3), picks)
        # Rows in the place of embeddings: with other tokens' embeddings there the text is those tokens'.
        with Model(path, threads=2) as m:
            rows = m.embed(tokens[5:16])[:, 0]
        np.save(os.path.join(folder, "rows.npy"), rows)
        with open(os.path.join(folder, "rows.bin"), "wb") as f:
            f.write(np.array([10, 1], "<u4").tobytes() + rows.astype("<f4").tobytes())
        assert np.array_equal(*(picture_rows(os.path.join(folder, name), rows.shape[1]) for name in ("rows.npy", "rows.bin")))
        store_json(os.path.join(folder, "marks.json"), tokens[:5] + [3] * 11 + tokens[16:])
        run(path, os.path.join(folder, "marks.json"), os.path.join(folder, "e"), 100, "--rows", os.path.join(folder, "rows.npy"), "--at", "5", "--threads", "2")
        assert np.array_equal(*(np.load(os.path.join(d, "final.npy")) for d in (out[0], os.path.join(folder, "e"))))
    print("selfcheck: decoders, the rule for ties, small models in batches and token by token, jobs, going on, writing and rows given: all right")


if __name__ == "__main__":
    commands = {"selfcheck": selfcheck, "run": run, "write": write, "counts": counts, "same": same, "compare": compare, "check": check, "expert-check": expert_check}
    commands["text"] = lambda model, tokens: print(spell(model, read_tokens(tokens)))
    if sys.argv[1:2] and sys.argv[1] in commands:
        commands[sys.argv[1]](*sys.argv[2:])
    else:
        sys.exit(__doc__)
