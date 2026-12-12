# Naming a token's misses ahead: the trace and the lab (2026-12-11; two traces on an RX 9070 XT, no gain)

`docs/negative-results.md` ends two searches the same way: what RAM and VRAM hold lacks foresight, not a
better rule, and the processor's cache as a tier "would come back with a guess that names 70%" of the CPU's
picks, where the next layer's router run one layer early names 48 to 51% with four a layer. Published
predictors (`docs/prior-art.md`, "Reading experts ahead of need") are the next layer's router, tables, an
LSTM and trained gates; none was measured on a model whose expert use is as flat as Qwen4-35B-A3B's. This
is the harness to ask it here, offline, before anything goes into the engine's passes, and its first answer:
a probe on h′ does not name the misses well enough.

## What was built

- **`engine run ... --foresight OUT.bin`** (engine/src/qwen4/foresight.rs; off unless given). Once the
  prompt is read the command sets the existing `record` (as `verify` does), and between two passes it
  writes, for every written position, h′ of every layer (the experts' input, which the router reads), the
  picks, and which experts VRAM held as the pass began (`Qwen4::vram_held`). Nothing in a pass changes and
  without the flag nothing of it runs; with it a token pays the copies and the writes (some 0.33 MB a
  position for Qwen4-35B-A3B), so a traced run's tok/s is not the engine's.
- **`lab/foresight.py`** (numpy only). A miss is a pick VRAM did not hold. For two horizons, the next
  token at the same layer and the same token at the next layer, it trains a linear probe and a two-layer
  MLP a layer at a time on the first 75% of the positions (the traces given, in order), and on the rest
  scores the recall of the misses among the k experts VRAM did not hold that it ranks highest, against the
  70% bar, beside two rules with no training (the experts picked now; those picked most in the last 64
  tokens). It prints what the probes would cost a written token: their weights in f16 and the time to read
  them from VRAM or RAM.

Checked on the CPU: `qwen4::foresight::tests` writes a file of two passes and reads it back by the layout,
and `python -I lab/foresight.py self-check FILE` reads that same file (`KEYHOLE_FORESIGHT_TEST=FILE`); on a
synthetic trace whose next picks are planted in h′ the linear probe names 72.5% of 331 misses at k = 4
where chance is 25%.

## Two traces on the card

UD-IQ4_XS on an RX 9070 XT with a Ryzen 9 5900X, without the head (with drafts the next token is often run
in the same pass, where no move made between passes could serve it), `KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2
KEYHOLE_BAR=0 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_FEW=1 $E run $MUX engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N
--ctx 32768 --ram-gb 16 --foresight OUT.fs`:

- the code prompt (1,354 tokens), 600 written: the same text traced and not (the `written:` line's md5
  `6c27cc72e1f3`, main's), 26.20 tok/s traced for 79.96; VRAM held 57.4% of the experts and 94.2% of the
  picks.
- 17,814 tokens of this repository's text, 900 written: VRAM held 51.5% of the experts and 95.6% of the
  picks.

`python -I lab/foresight.py eval code.fs,long64.fs --ahead both --k 2,4,8,16`: trained on the code reply and
first 525 or so positions of the second, scored on its last 375 (1,500 positions x 40 layers; 4,403 misses
held out, 0.29 to 0.30 a layer a token). Recall of the misses among the k free experts ranked highest:

| a token ahead (the next token, the same layer) | k = 2 a layer | 4 | 8 | 16 |
|---|---|---|---|---|
| the experts picked now | 9.8% | 15.8% | 24.3% | 35.6% |
| those picked most in the last 64 tokens | 10.2% | 16.1% | 24.4% | 35.7% |
| linear probe | 9.4% | 15.0% | 22.8% | 33.4% |
| MLP, 128 hidden | 6.2% | 10.6% | 17.6% | 28.9% |

| a layer ahead (the same token, the next layer) | k = 2 a layer | 4 | 8 | 16 |
|---|---|---|---|---|
| the experts picked now (the token before's at that layer) | 9.8% | 15.8% | 24.3% | 35.6% |
| those picked most in the last 64 tokens | 10.2% | 16.1% | 24.4% | 35.7% |
| linear probe | 29.1% | 39.2% | 49.4% | 60.6% |
| MLP, 128 hidden | 16.3% | 24.0% | 34.5% | 46.0% |

- A token ahead, neither probe does better than the rule with no training: h′ says little of the next
  token's misses beyond what the picks now say.
- A layer ahead, the linear probe names more than the rules, but at four a layer 39.2%, under the next
  layer's router run one layer early (48 to 51% of the CPU's picks, `docs/negative-results.md`), which
  costs one small product; at sixteen a layer 60.6%, under the 70% the cache tier needs, and its weights
  (47 MB in f16, some 74 us a token from VRAM, by arithmetic) would cost more than such a tier saves.
- The MLP does worse than the linear probe everywhere: 1,500 positions are few for 2,304 features a layer,
  and both probes overfit. More traces, of several kinds of text, before this comes back.

Not done: the misses are VRAM's as the host's map saw them at the pass's start (a move that lands during the
pass counts as held); the probes see one token's h′, not earlier tokens', the drafts' or the head's states.
