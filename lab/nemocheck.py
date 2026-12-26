"""The files that hold the engine's NemoChonk against the reference (nemochonk.py): made from passes that it has stored, and read
back equal to them. And one question to the reference itself: which rule for equal scores of the indexer the model was made with.

    python -I lab/nemocheck.py tokens TOKENS|STATE_DIR OUT.bin [COUNT]      # a text's tokens (its first COUNT), as the engine reads a prompt
    python -I lab/nemocheck.py warm IMATRIX.gguf OUT.bin                    # the makers' counts of every expert's uses as a warm-up file
    python -I lab/nemocheck.py parts STATE_DIR OUT.bin all|0,3,36-38        # inner tensors of these blocks (a pass run with --tensors)
    python -I lab/nemocheck.py trace STATE_DIR OUT.bin                      # the experts picked, as `engine trace` reads them
    python -I lab/nemocheck.py small OUT_DIR                                # a small made-up model that the engine takes, with all its files
    python -I lab/nemocheck.py ties MODEL STATE_DIR OUT_DIR SECONDS         # the text again with the later of equal scores kept, in jobs
    python -I lab/nemocheck.py selfcheck [REFERENCE_DIR FILES_DIR IMATRIX]  # every file against what it was made from

TOKENS is a JSON list or a .bin of u32. A prompt's file is its tokens, u32 each. A trace and a warm-up file are what tiers.rs
reads: u32 expert blocks, tokens, picks, experts, then the picks [token][expert block][pick], u16 (a byte where there are 256
experts or fewer). A file of parts, little-endian, everything at a multiple of 4 bytes:

    u32 [4]     1, the positions the indexer keeps, tokens T, tensors
    u32 [T]     the tokens
    a tensor    u32 [3]: the bytes of its name, 0 for f32 or 1 for u32, how many dimensions; then the dimensions, the longest
                stride first; the name, zeros up to a multiple of 4; the numbers

`selfcheck` alone looks at a small model's files; with the folder of the reference's passes (t46, t46-top8, long, session-f64), the
folder where the engine's files lie and the imatrix, at those too.
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # python -I leaves the script's own folder off the path
import nemochonk as lab  # noqa: E402  (before numpy: it says how many threads a product takes)
import numpy as np  # noqa: E402
from gguf_bytes import header  # noqa: E402

# What the engine holds too, by the reference's names (nemochonk.py, `Model.block`). `chosen` is cut to the positions there are.
PARTS = ("mixer_in mixer_out streams_mid ffn_in ffn_out streams_out projected normed S window K V I indexer_q indexer_w scores chosen "
         "attended router_in router weights picks latent expert_out routed_normed routed_out shared_hidden shared_out dense_hidden").split()


def text_of(path):
    return lab.load_json(os.path.join(path, "run.json"))["text"] if os.path.isdir(path) else lab.read_tokens(path)


def tokens(path, out, count=None):
    some = text_of(path)[:None if count is None else int(count)]
    np.array(some, "<u4").tofile(out)
    print(f"{out}: {len(some)} tokens")


def finished(state_dir):
    info = lab.load_json(os.path.join(state_dir, "run.json"))
    assert info["done"] and info["first"] == 0, f"{state_dir} is not a finished pass from a text's first token"
    return info


# ---- the warm-up
def uses(imatrix):
    """[expert block, expert]: how often each expert was picked while the makers took their statistics."""
    at, found = header(imatrix)[1], {}
    with open(imatrix, "rb") as f:
        for name, (dims, typ, offset, _) in at.items():
            part = re.fullmatch(r"blk\.(\d+)\.ffn_(up|down)_exps\.weight\.counts", name)
            if part:
                assert typ == lab.F32
                f.seek(offset)
                found[part[2], int(part[1])] = np.fromfile(f, "<f4", int(np.prod(dims))).astype(np.int64)
    blocks = sorted(b for part, b in found if part == "up")
    assert blocks and all(np.array_equal(found["up", b], found["down", b]) for b in blocks), "an expert's two matrices were used equally often"
    return np.stack([found["up", b] for b in blocks])


def made_up(counts, used=10, count=1200):
    """A routing [count, expert block, used] that says what the counts say, to a load that puts the most picked experts into VRAM and
    the last picked into RAM (tiers.rs, `plan`): first every expert as often as its share of the picks, then each once more,
    the least used first."""
    blocks, experts = counts.shape
    tail = -(-experts // used)
    body = count - tail
    out = np.empty((count, blocks, used), np.int64)
    for s, of in enumerate(counts):
        want = of / of.sum() * body * used
        n = np.floor(want).astype(int)
        n[np.argsort(-(want - n), kind="stable")[:body * used - n.sum()]] += 1
        assert n.sum() == body * used and n.max() <= body
        out[:body, s] = np.repeat(np.arange(experts), n).reshape(used, body).T  # down the tokens, so that no token has an expert twice
        rising = np.argsort(of, kind="stable")
        spare = tail * used - experts  # places left over: some of the least used stand twice, in two tokens
        out[body:, s] = np.concatenate([rising[2 * used:2 * used + spare], rising]).reshape(tail, used)
    ordered = np.sort(out, 2)
    assert (ordered[:, :, 1:] > ordered[:, :, :-1]).all(), "a token names an expert twice"
    return out


def write_trace(out, picks, experts):
    count, blocks, used = picks.shape
    with open(out, "wb") as f:
        np.array([blocks, count, used, experts], "<u4").tofile(f)
        picks.astype("<u2" if experts > 256 else np.uint8).tofile(f)
    print(f"{out}: {count} tokens, {blocks} expert blocks, {used} of {experts} experts, {os.path.getsize(out):,} bytes")


def read_trace(path):
    raw = np.fromfile(path, np.uint8)
    blocks, count, used, experts = raw[:16].view("<u4").tolist()
    return raw[16:].view("<u2" if experts > 256 else np.uint8).reshape(count, blocks, used), experts


def warm(imatrix, out):
    counts = uses(imatrix)
    write_trace(out, made_up(counts), counts.shape[1])


def trace(state_dir, out):
    info = finished(state_dir)
    recs = [lab.load_block(state_dir, b, ("picks",))["picks"] for b, n in enumerate(info["hidden"]) if n]
    write_trace(out, np.stack(recs, 1), info["experts"] if "experts" in info else read_trace(os.path.join(state_dir, "trace.bin"))[1])


# ---- inner tensors
def inner(state_dir, block, count):
    """The tensors of a block that go into a file of parts: (name, array of fp32 or u32)."""
    path = os.path.join(state_dir, f"tensors-{block:02d}.npz")
    assert os.path.exists(path), f"{path} is not there: the pass was run without --tensors for block {block}"
    with np.load(path) as f:
        for name in PARTS:
            if name in f.files:
                a = f[name]
                if name == "chosen":  # -1 where fewer are seen than the attention reads
                    a = a[:, :count].astype("<i4").view("<u4")
                elif name == "picks":
                    a = a.astype("<u4")
                else:
                    a = a.astype("<f4")
                yield f"blk.{block}.{name}", np.ascontiguousarray(a)


def parts(state_dir, out, blocks):
    info = finished(state_dir)
    text = info["text"]
    all_ = [t for b in lab.places(blocks, len(info["hidden"]) - 1) for t in inner(state_dir, b, len(text))]
    with open(out, "wb") as f:
        np.array([1, info["top_k"], len(text), len(all_)], "<u4").tofile(f)
        np.array(text, "<u4").tofile(f)
        for name, a in all_:
            raw = name.encode()
            np.array([len(raw), int(a.dtype.kind == "u"), a.ndim, *a.shape], "<u4").tofile(f)
            f.write(raw + bytes(-len(raw) % 4))
            a.tofile(f)
    print(f"{out}: {len(all_)} tensors of the blocks {blocks} at {len(text)} positions, {info['top_k']} kept by the indexer, {os.path.getsize(out):,} bytes")


def read_parts(path):
    """(positions the indexer keeps, tokens, {name: array}) of a file of parts."""
    raw, at = np.fromfile(path, "<u4"), 4
    one, top, count, tensors = raw[:4].tolist()
    assert one == 1
    text, at, held = raw[at:at + count].tolist(), at + count, {}
    for _ in range(tensors):
        name_bytes, kind, ndim = raw[at:at + 3].tolist()
        shape, at = raw[at + 3:at + 3 + ndim].tolist(), at + 3 + ndim
        words = (name_bytes + 3) // 4
        name, at = raw[at:at + words].tobytes()[:name_bytes].decode(), at + words
        n = int(np.prod(shape))
        held[name], at = raw[at:at + n].view("<u4" if kind else "<f4").reshape(shape), at + n
    assert at == raw.size, f"{path}: {raw.size - at} words too many"
    return top, text, held


# ---- a small model
def small(out_dir, count=100):
    """small.gguf (blocks of every kind, two with experts, the indexer keeping 6 positions), and of a text of `count` tokens
    small-check.bin, small-parts.bin (all blocks), small-tokens.bin and small-trace.bin, which serves as its warm-up too."""
    os.makedirs(out_dir, exist_ok=True)
    at = lambda name: os.path.join(out_dir, name)  # noqa: E731
    lab.tiny(at("small.gguf"), 3, streams_mixed=False)
    np.random.default_rng(2).integers(0, 64, count).astype("<u4").tofile(at("small-tokens.bin"))
    with tempfile.TemporaryDirectory() as state, contextlib.redirect_stdout(io.StringIO()):
        lab.run(at("small.gguf"), at("small-tokens.bin"), state, 100, "--logits", "all", "--tensors", "all")
        lab.check(state, at("small-check.bin"))
        parts(state, at("small-parts.bin"), "all")
        trace(state, at("small-trace.bin"))
        checked(state, at("small-check.bin"), at("small-parts.bin"), at("small-trace.bin"), at("small-tokens.bin"))
    print(f"{out_dir}: a small model, {count} tokens, its files read back equal to the pass")


# ---- each file against the pass it was made from
def checked(state_dir, check=None, some=None, routing=None, prompt=None):
    info = finished(state_dir)
    of = [b for b, n in enumerate(info["hidden"]) if n]

    def tensor(b, name):
        with np.load(os.path.join(state_dir, f"tensors-{b:02d}.npz")) as f:
            return f[name]
    if check:
        raw, at = np.fromfile(check, np.uint8), 0

        def take(typ, *shape):
            nonlocal at
            n = int(np.prod(shape)) * np.dtype(typ).itemsize
            at += n
            return raw[at - n:at].view(typ).reshape(shape)
        B, L, T, d, c, V, K, E = take("<u4", 8).tolist()
        assert take("<u4", L).tolist() == of and take("<u4", T).tolist() == info["text"] and (B, E) == (len(info["hidden"]), info["experts"])
        x, z, latent, picks = take("<f4", T, B, d), take("<f4", T, L, d), take("<f4", T, L, c), take("<u2", T, L, K)
        assert all(np.array_equal(x[:, b], tensor(b, "mixer_in")) for b in range(B))
        for s, b in enumerate(of):
            assert np.array_equal(z[:, s], tensor(b, "router_in")) and np.array_equal(latent[:, s], tensor(b, "latent"))
            assert np.array_equal(picks[:, s], lab.load_block(state_dir, b, ("picks",))["picks"])
        y, logits = take("<f4", T, V), np.load(os.path.join(state_dir, "logits.npy"))
        assert at == raw.size
        assert np.abs(np.exp(y.astype(np.float64)).sum(1) - 1).max() < 1e-5 and lab.distance(logits, y)[0].max() < 1e-12
    if some:
        top, text, held = read_parts(some)
        assert (top, text) == (info["top_k"], info["text"])
        for name, a in held.items():
            _, b, what = name.split(".", 2)
            mine = tensor(int(b), what)
            if what == "chosen":
                assert (mine[:, a.shape[1]:] == -1).all()
                a, mine = a.view("<i4"), mine[:, :a.shape[1]]
            assert np.array_equal(a, mine), name
    if routing:
        picks, experts = read_trace(routing)
        kept, theirs = read_trace(os.path.join(state_dir, "trace.bin"))
        assert experts == theirs and np.array_equal(picks, kept)
        assert all(np.array_equal(picks[:, s], lab.load_block(state_dir, b, ("picks",))["picks"]) for s, b in enumerate(of))
    if prompt:
        some = np.fromfile(prompt, "<u4").tolist()
        assert some and some == info["text"][:len(some)]


def selfcheck(reference=None, files=None, imatrix=None):
    with tempfile.TemporaryDirectory() as folder:
        small(folder, 40)
    counts = np.random.default_rng(1).integers(1, 1000, (3, 512))
    picks = made_up(counts)
    share = np.stack([np.bincount(picks[:1148, s].reshape(-1), minlength=512) for s in range(3)]) / 11480
    assert np.abs(share - counts / counts.sum(1, keepdims=True)).max() <= 1 / 11480
    if reference:
        at, out = (lambda n: os.path.join(reference, n)), (lambda n: os.path.join(files, n))
        checked(at("t46"), out("check-46.bin"), out("parts-46.bin"))
        checked(at("t46-top8"), out("check-46-top8.bin"), out("parts-46-top8.bin"))
        # The conversation's picks are those of the pass in 64-bit floats: at its token 702 the tenth and the eleventh expert of a block lie
        # 3e-8 apart, the pass in 32 bits takes the other one, and 126 choices behind it follow. The article's are the same in both.
        for name, of in (("long", "long"), ("session", "session-f64")):
            checked(at(of), routing=out(f"{name}-trace.bin"), prompt=out(f"{name}-tokens.bin"))
        fixtures = os.path.join(HERE, "..", "engine", "fixtures")
        checked(at("long"), prompt=os.path.join(fixtures, "nemo-prose-tokens.bin"))
        counts = uses(imatrix)
        picks, experts = read_trace(os.path.join(fixtures, "nemo-warm-1200.bin"))
        assert experts == counts.shape[1] and np.array_equal(picks, made_up(counts))
        # The experts a load starts with in VRAM are the most used by the counts.
        n = np.stack([np.bincount(picks[:, s].reshape(-1), minlength=experts) for s in range(len(counts))]).reshape(-1)
        most, true = (np.argsort(-v.reshape(-1).astype(np.int64), kind="stable")[:2716] for v in (n, counts))
        print(f"the warm-up: {np.isin(most, true).sum()} of the 2,716 experts it names most are the counts' own")
    print(f"selfcheck: {'every file is' if reference else 'the files of a small model are'} equal to what {'it was' if reference else 'they were'} made from: all right")


# ---- the rule for equal scores
def later(score, k):
    """`nemochonk.best` with the other rule: of equal scores the later position is kept."""
    kept, edge, left = EARLIER(score[::-1], k)
    return len(score) - 1 - kept[::-1], edge, left


EARLIER = lab.best


def ties(model, state_dir, out_dir, seconds):
    """Runs the text of a stored pass, whose rule is the earlier position, with the later one, then compares how likely each makes the
    tokens behind the first 2,048, where the indexer chooses. The two runs are the same up to the first block with a tie."""
    info = finished(state_dir)
    os.makedirs(out_dir, exist_ok=True)
    text = os.path.join(out_dir, "text.json")
    lab.store_json(text, info["text"])
    lab.best = later
    try:
        lab.run(model, text, out_dir, seconds)
    finally:
        lab.best = EARLIER
    if not lab.load_json(os.path.join(out_dir, "run.json"))["done"]:
        return
    first = info["top_k"]
    a, b = (dict(np.load(os.path.join(d, "head.npz"))) for d in (state_dir, out_dir))
    x, y = (-v["nll"][first:] for v in (a, b))
    d = y - x
    print(f"tokens {first} to {len(info['text']) - 1}: mean log-likelihood {x.mean():.6f} with the earlier of equal scores kept, {y.mean():.6f} with the later: "
          f"later - earlier {d.mean():+.6f} (standard error {d.std(ddof=1) / len(d) ** 0.5:.6f})")
    print(f"tokens whose likelihood is not the same: {np.count_nonzero(d)} of {len(d)}; by more than 0.001: {np.count_nonzero(np.abs(d) > 1e-3)}, more than 0.1: "
          f"{np.count_nonzero(np.abs(d) > 0.1)}; likelier with the earlier {np.count_nonzero(d < 0)}, with the later {np.count_nonzero(d > 0)}; the likeliest token is another one at "
          f"{np.count_nonzero(a['top_ids'][first:, 0] != b['top_ids'][first:, 0])}")
    early = np.nan_to_num(a["nll"][:first] - b["nll"][:first])
    if early.any():  # a product of one position alone is added up in another order, and who shares an expert follows from the choices
        print(f"before token {first}, where both rules read every position, {np.count_nonzero(early)} differ too, by {np.abs(early).max():.1e} at most: the reference's rounding")
    p, q = (read_trace(os.path.join(s, "trace.bin"))[0] for s in (state_dir, out_dir))
    other = (np.sort(p, 2) != np.sort(q, 2)).any(2)
    print(f"choices of experts that differ: {other.sum()} of {other[first:].size}, {other[:first].sum()} of them before token {first}")
    for i in range(len(info["hidden"])):
        r, s = (lab.load_block(d, i, ("edge", "left_out")) for d in (state_dir, out_dir))
        if "edge" in r and (r["left_out"] > 0).any():
            t = r["left_out"] > 0
            print(f"block {i}: {t.sum()} choices tied with the earlier kept ({(r['edge'][t] == 0).sum()} at a score of 0), {(s['left_out'] > 0).sum()} with the later")


if __name__ == "__main__":
    commands = {"tokens": tokens, "warm": warm, "parts": parts, "trace": trace, "small": small, "ties": ties, "selfcheck": selfcheck}
    if sys.argv[1:2] and sys.argv[1] in commands:
        commands[sys.argv[1]](*sys.argv[2:])
    else:
        sys.exit(__doc__)
