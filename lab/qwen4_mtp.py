"""The multi-token-prediction head of Qwen3.8-Flash-Next, on top of lab/qwen4.py (results/drafting.md).

The head is one more block of the model (attention, its own 512 experts) fed with the main
model's four-stream residual after its last layer, h_{q-1}, and the embedding of the token at
q; it gives the logits for the token after q and its own residual, which feeds its next step.
Weights are the sidecar's (`mtp-Qwen3.8-Flash-Next-Q4_0.gguf`: its own Q4_0 copies of the
embedding and the output matrix), decoded to fp32; all math is fp32, as in lab/qwen4.py.

    python -I lab/qwen4_mtp.py run MODEL HEAD MAIN_STATE OUT.pt [STEPS]     # the head on a finished pass
    python -I lab/qwen4_mtp.py check MODEL HEAD MAIN_STATE OUT.pt CHECK.bin FIRST [--main-io]   # run, then the check file (qwen4_mtp_check.py)
    python -I lab/qwen4_mtp.py compare OUT.pt LLAMA_RUN NAME                 # its drafts against llama.cpp's
    python -I lab/qwen4_mtp.py accept OUT.pt [START]                         # acceptance on our main model
    python -I lab/qwen4_mtp.py all MODEL HEAD MAIN_STATE OUT.pt LLAMA_RUN NAME START   # the three above
    python -I lab/qwen4_mtp.py share MAIN_STATE...                           # experts a verify batch reads
    python -I lab/qwen4_mtp.py selfcheck                                     # no model: the chained attention

MAIN_STATE is a finished `lab/qwen4.py run` over a prompt and its reply (its L47.pt holds the
residual after the last layer at every position, its logits.npy the main model's logits).
`run` computes, for every position q, what llama.cpp's head would draft from q: step 0 is the
head on (token q, h_{q-1}) with the head's cache holding the same pairs for every earlier
position (as llama.cpp fills it); step j > 0 is the head on (draft j, the head's own residual of
step j - 1) at position q + j, its cache holding the earlier steps of the same chain. It keeps
the 10 best tokens and their log-probabilities per step and position, and every vector the
check file holds. LLAMA_RUN is what
lab/qwen4_mtp_llama.py wrote (its -drafts.json); NAME the request in it.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's own directory out
from gguf_bytes import header
from qwen4 import Qwen4, load_pass, rms, rope

torch.set_grad_enabled(False)
TOP = 10  # llama.cpp drafts from a top-k of 10


class Head(Qwen4):
    def __init__(self, model_path, head_path, main_io=False):
        super().__init__(model_path, tensors_path=head_path)
        self.l = next(int(n.split(".")[1]) for n in self.tensors if n.endswith("nextn.eh_proj.weight"))  # 48
        self.main_io = main_io  # the main model's Q8_0 embedding and output matrix in place of the head's Q4_0 copies
        if main_io:
            shard = model_path.replace("-00001-of-", "-00002-of-")
            self.main_tensors, self.main_file = header(shard)[1], open(shard, "rb")

    def rows(self, name, start, count):
        if self.main_io and name in ("token_embd.weight", "output.weight"):
            saved, (self.tensors, self.file) = (self.tensors, self.file), (self.main_tensors, self.main_file)
            try:
                return super().rows(name, start, count)
            finally:
                self.tensors, self.file = saved
        return super().rows(name, start, count)

    def inputs(self, tokens, h):
        """The block's input x [T, 4, d] from token ids [T] and the main residual h [T, 4, d] of the
        position before: per stream, eh_proj . [RMS(e) * enorm ; RMS(h_s) * hnorm_s]."""
        p, T = f"blk.{self.l}.nextn.", len(tokens)
        e = rms(self.embed(tokens)[:, 0]) * self.vec(p + "enorm.weight")
        hn = rms(h) * self.vec(p + "hnorm.weight").view(self.streams, self.d)
        z = torch.cat([e[:, None, :].expand(T, self.streams, self.d), hn], dim=-1)
        return self.mm(z.reshape(T * self.streams, 2 * self.d), p + "eh_proj.weight").view(T, self.streams, self.d)

    def layer_on(self, x, attend):  # not `block`: Qwen4 keeps the indexer's block size under that name
        """The head's one layer on x [T, 4, d]; `attend(h)` is its attention. Returns the residual after
        it, the token mixer's input h, the MoE's input h' and the experts picked."""
        p = f"blk.{self.l}."
        h1, w = self.mix(x, p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight")
        x = x + w[..., None] * attend(h1)[:, None, :]
        h, w = self.mix(x, p + "hc_ffn_norm.weight", p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight")
        y, picks, _ = self.moe(self.l, h)
        return x + w[..., None] * y[:, None, :], h1, h, picks

    def top(self, x):
        """The 10 best tokens and their natural log-probabilities over the vocabulary [T, 10], from the
        head's residual x [T, 4, d]."""
        p = f"blk.{self.l}.nextn."
        h = self.mix(x, p + "hc_head_norm.weight", p + "hc_head_down.weight", p + "hc_head_up.weight")[0]
        n = self.tensors["output.weight"][0][1]
        logits = torch.cat([self.mm(h, "output.weight", i, min(16384, n - i)) for i in range(0, n, 16384)], dim=-1)
        v, i = logits.double().log_softmax(-1).topk(TOP, dim=-1)
        return i, v.float()

    def chain_attention(self, h, pos, start, tf, own):
        """Attention of chain entries h [C, d] at positions pos [C]: chain c reads the cache's entries
        0..start[c] (`tf`: k, v [T, 2, 256]), its own earlier steps (`own`: lists of [C, 2, 256]) and
        itself. Dense, as the model is below 2,051 positions (docs/qwen4exp.md section 7)."""
        p, C = f"blk.{self.l}.", h.shape[0]
        assert int(pos.max()) <= 2050, "past 2,050 positions the indexer would pick blocks: not done here"
        H, KV, D, G = self.heads, self.kv, self.dim, self.heads // self.kv
        Q = self.mm(h, p + "attn_q.weight").view(C, H, 2 * D)
        q = rope(rms(Q[..., :D]) * self.vec(p + "attn_q_norm.weight"), pos, self.base)
        k = rope(rms(self.mm(h, p + "attn_k.weight").view(C, KV, D)) * self.vec(p + "attn_k_norm.weight"), pos, self.base)
        own["k"].append(k)
        own["v"].append(self.mm(h, p + "attn_v.weight").view(C, KV, D))
        ok, ov = torch.stack(own["k"], 1).repeat_interleave(G, 2), torch.stack(own["v"], 1).repeat_interleave(G, 2)  # [C, j, H, D]
        s_tf = torch.einsum("chd,shd->chs", q, tf["k"].repeat_interleave(G, 1)) / 16
        s_tf = s_tf.masked_fill(torch.arange(tf["k"].shape[0])[None, None, :] > start[:, None, None], float("-inf"))
        s_own = torch.einsum("chd,cjhd->chj", q, ok) / 16
        a = torch.cat([s_tf, s_own], -1).softmax(-1)
        T = tf["k"].shape[0]
        o = torch.einsum("chs,shd->chd", a[..., :T], tf["v"].repeat_interleave(G, 1)) + torch.einsum("chj,cjhd->chd", a[..., T:], ov)
        o = o * torch.sigmoid(Q[..., D:])
        return self.mm(o.flatten(1), p + "attn_output.weight")


def run(model_path, head_path, main_state, out_path, steps=3, main_io=False):
    tokens, logits, layers = load_pass(main_state)
    T, steps = len(tokens), int(steps)
    head = Head(model_path, head_path, main_io)
    h = torch.cat([torch.zeros(1, head.streams, head.d), layers[-1]["x"][:-1]])  # h_{q-1}; llama.cpp starts with zeros
    pos = torch.arange(T)
    st = {}
    x, h1, h2, picks = head.layer_on(head.inputs(tokens, h), lambda h1: head.attention(head.l, h1, st, pos))  # step 1: llama.cpp's own cache
    ids, vals = head.top(x)
    main = torch.from_numpy(logits).double().log_softmax(-1).topk(2, dim=-1)
    out = {"tokens": tokens, "h_in": h, "main_top": (main.values.float(), main.indices), "ids": [ids], "vals": [vals],
           "mix": [h1], "moe": [h2], "picks": [picks], "out": [x]}
    own = {"k": [], "v": []}
    start = torch.arange(T)
    for j in range(1, steps):  # every chain at once, one step at a time
        x, h1, h2, picks = head.layer_on(head.inputs(ids[:, 0].tolist(), x), lambda h1: head.chain_attention(h1, start + j, start, st, own))
        ids, vals = head.top(x)
        for key, v in (("ids", ids), ("vals", vals), ("mix", h1), ("moe", h2), ("picks", picks), ("out", x)):
            out[key].append(v)
        print(f"step {j + 1} done", flush=True)
    torch.save(out, out_path)
    print(f"{out_path}: {T} positions, {steps} steps", flush=True)


def check(model_path, head_path, main_state, out_path, check_path, first, *opts):
    """The head's check file (lab/qwen4_mtp_check.py holds its layout): `run` unless OUT.pt is there,
    then every block from it. FIRST is the first written position (the prompt's length). `--main-io`:
    the main model's Q8_0 embedding and output matrix in place of the head's Q4_0 copies."""
    from qwen4_mtp_check import write
    if not os.path.exists(out_path):
        run(model_path, head_path, main_state, out_path, main_io="--main-io" in opts)
    r = torch.load(out_path)
    assert "h_in" in r, f"{out_path} is from before the check file: run again"
    arrays = {"tokens": np.array(r["tokens"]), "h_in": r["h_in"].numpy(), "main_ids": r["main_top"][1].numpy(), "main_logp": r["main_top"][0].numpy()}
    for s in range(len(r["ids"])):
        arrays.update({f"ids_{s + 1}": r["ids"][s].numpy(), f"logp_{s + 1}": r["vals"][s].numpy(), f"mix_{s + 1}": r["mix"][s].numpy(),
                       f"picks_{s + 1}": r["picks"][s].numpy(), f"moe_{s + 1}": r["moe"][s].numpy(), f"out_{s + 1}": r["out"][s].numpy()})
    write(check_path, int(first), arrays)
    print(f"{check_path}: {os.path.getsize(check_path):,} bytes", flush=True)


def compare(out_path, llama_run, name):
    """The head's drafts against llama.cpp's, round by round: the same best token at each step,
    and where not, how close the head's first two were and what llama.cpp gave."""
    r = torch.load(out_path)
    rounds = json.load(open(llama_run + "-drafts.json"))[name]
    seq = json.load(open(llama_run + ".json"))["requests"][name]
    assert r["tokens"][: len(seq["prompt"]) + len(seq["reply"])] == seq["prompt"] + seq["reply"], "another sequence"
    same, n, ptop = [0] * len(r["ids"]), [0] * len(r["ids"]), []
    for pos0, call in rounds:
        for j, cands in enumerate(call):
            if pos0 + j >= len(r["tokens"]) or j >= len(r["ids"]):
                continue
            if j > 0 and call[j - 1][0][0] != int(r["ids"][j - 1][pos0, 0]):
                break  # the chains part: a later step would start from another token
            ours = r["ids"][j][pos0]
            n[j] += 1
            if int(ours[0]) == cands[0][0]:
                same[j] += 1
                p = (r["vals"][j][pos0] - r["vals"][j][pos0].max()).softmax(-1)  # over the 10 best, as llama.cpp's top-k sampler
                ptop.append((float(p[0]), cands[0][1]))
            else:
                v = r["vals"][j][pos0]
                print(f"  round at {pos0}, step {j}: llama.cpp {cands[0][0]} (p {cands[0][1]:.3f}), {cands[1][0]} (p {cands[1][1]:.3f});"
                      f" ours {int(ours[0])} then {int(ours[1])}, lead {float(v[0] - v[1]):.3f} (llama.cpp's first is our rank "
                      f"{(ours == cands[0][0]).nonzero().flatten().tolist() or ['>10']})")
    for j in range(len(n)):
        print(f"step {j}: the same draft as llama.cpp in {same[j]} of {n[j]} rounds")
    if ptop:
        d = np.array([a - b for a, b in ptop])
        print(f"probability of the drafted token, ours minus llama.cpp's: mean {d.mean():+.4f}, largest {np.abs(d).max():.4f} over {len(d)} drafts")


def accept(out_path, start=None):
    """How many of the head's drafts our exact main model accepts, teacher-forced on the pass's
    tokens. alpha_j: step j's draft is the main model's argmax, given steps before it were (only
    where the pass's tokens are the main model's argmax, so that the main logits verify the chain).
    Then the rounds of greedy decoding with drafts of 1, 2 and 3 tokens, walked along the tokens."""
    r = torch.load(out_path)
    toks, (_, main) = r["tokens"], r["main_top"]
    main = main[:, 0]
    T, K = len(toks), len(r["ids"])
    start = int(start) if start is not None else 0
    greedy = [main[q].item() == toks[q + 1] for q in range(T - 1)]  # the tokens follow our argmax at q
    print(f"positions {start}..{T - 2}: the tokens are our main model's argmax at {sum(greedy[start:])} of {T - 1 - start}")
    for j in range(K):
        hit = tot = 0
        for q in range(start, T - 1 - j):
            if not all(greedy[q:q + j]):
                continue  # the main logits at q + j are conditioned on the tokens, not on the drafts
            if all(int(r["ids"][i][q, 0]) == main[q + i].item() for i in range(j)):
                tot += 1
                hit += int(r["ids"][j][q, 0]) == main[q + j].item()
        print(f"alpha_{j + 1} = {hit}/{tot} = {hit / max(tot, 1):.3f}")
    # the first draft's probability over the head's 10 best (what --spec-draft-p-min tests) against whether it is accepted
    p1 = (r["vals"][0] - r["vals"][0][:, :1]).softmax(-1)[:, 0]
    for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)):
        qs = [q for q in range(start, T - 1) if lo <= p1[q] < hi]
        ok = sum(int(r["ids"][0][q, 0]) == main[q].item() for q in qs)
        print(f"first draft with probability {lo:.2f} to {min(hi, 1):.2f}: {len(qs)} positions, accepted {ok}")
    for k in range(1, K + 1):
        q, rounds, made, left = start, 0, 0, 0
        while q < T - 1:
            a = 0  # drafts accepted; draft a is checked by the main logits at q + a, valid while the tokens before it are ours
            while a < k and q + a < T - 1 and (a == 0 or greedy[q + a - 1]) and int(r["ids"][a][q, 0]) == main[q + a].item():
                a += 1
            rounds += 1
            made += a + 1  # and the main model's own token at q + a
            # where that own token is not the pass's next token, the next round starts from the pass's token instead
            left += not greedy[q + a] if q + a < T - 1 else 0
            q += a + 1
        print(f"drafts of {k}: {rounds} passes made {made} tokens from position {start}, {made / max(rounds, 1):.3f} a pass"
              f" ({left} rounds ended where the tokens leave our argmax; the next went on from the tokens)")


def share(*state_dirs):
    """What a verify batch of w consecutive positions reads in experts: per layer, the distinct
    experts the w positions pick, against 10 w picks, averaged over every window and layer of the
    finished passes given (their picks are the exact model's)."""
    for w in (1, 2, 3, 4, 6, 8):
        distinct = picks = 0
        for d in state_dirs:
            for l in range(48):
                p = torch.load(os.path.join(d, f"L{l:02d}.pt"))["picks"]  # [T, 10]
                for q in range(p.shape[0] - w + 1):
                    distinct += p[q:q + w].unique().numel()
                    picks += p[q:q + w].numel()
        print(f"w = {w}: {distinct / picks:.3f} of the picks are distinct experts, {distinct / picks * 10 * w:.2f} experts a layer for {w} positions")


def selfcheck():
    """The chained attention against the block's own attention: a chain step that reads the cache up
    to q and its own entry must equal the cache's next position when its input is the same."""
    m = Head.__new__(Head)
    m.l, m.base, m.idx_budget, m.block, m.like_llama_cpu = 48, 1e7, 2048, 4, False
    m.heads, m.kv, m.dim = 24, 2, 256
    g = torch.Generator().manual_seed(0)
    shapes = {"attn_q": (12288, 64), "attn_k": (512, 64), "attn_v": (512, 64), "attn_output": (64, 6144),
              "attn_q_norm": (1, 256), "attn_k_norm": (1, 256), "indexer.q_proj": (512, 64), "indexer.k_proj": (128, 64),
              "indexer.q_norm": (1, 128), "indexer.k_norm": (1, 128)}
    m.cache = {f"blk.48.{n}.weight": torch.randn(*s, generator=g) * (0.1 if s[0] > 1 else 1) + (1 if s[0] == 1 else 0) for n, s in shapes.items()}
    m.tensors = {n: ([], 0) for n in m.cache}
    h = torch.randn(7, 64, generator=g)
    st = {}
    ref = m.attention(48, h, st, torch.arange(7))  # the cache's own pass over 7 positions
    tf = {"k": st["k"][:6], "v": st["v"][:6]}
    for q in (2, 5):  # chain from q: its step 1 sits at q + 1 and reads 0..q, then itself
        own = {"k": [], "v": []}
        got = m.chain_attention(h[q + 1:q + 2], torch.tensor([q + 1]), torch.tensor([q]), tf, own)
        assert torch.allclose(got[0], ref[q + 1], atol=1e-5), (q, (got[0] - ref[q + 1]).abs().max())
    print("selfcheck: a chain step reads what the cache's next position reads")


if __name__ == "__main__":
    def everything(model, head, main_state, out, llama_run, name, start):  # one rig job: run (unless done), compare, accept
        if not os.path.exists(out):
            run(model, head, main_state, out)
        compare(out, llama_run, name)
        accept(out, start)

    commands = {"run": run, "check": check, "compare": compare, "accept": accept, "share": share, "selfcheck": selfcheck, "all": everything}
    commands[sys.argv[1]](*sys.argv[2:])
