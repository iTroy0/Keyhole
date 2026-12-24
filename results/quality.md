# How far from exact, and quality

How far a file or a mode is from the original, and what was tried to tell whether that matters. What each mode promises: [docs/modes.md](../docs/modes.md).

## What holds now

Where a section further down says otherwise, this list is the later word. What was replaced or did not pay is in the [history](archive/quality-history.md).

- Against the 8-bit file UD-IQ4_XS has a KL of 1.77e-2 on code and 3.64e-2 on prose ([each file's](#how-far-from-the-8-bit-file)). No file was given tasks.
- Never waiting stands in for a missing expert with the best one memory holds and waits only for a layer's heaviest; prompts stay exact ([the rule](#never-waiting-for-the-ssd-28-to-30-toks-and-how-far-it-is-from-exact)). On five tasks at three efforts it gave exact's final answer in all fifteen ([the tasks](#tasks-answered-by-the-big-model-a-small-check)).
- Judge a lossy mode on 250 tokens or more: on 400 tokens of Wikipedia the same variants are 40 to 140 times further from exact than on a short prompt ([short prompts flatter](#in-short)).
- Thinking was the largest effect seen on code: the default passed every check in 7 of 10 modules with it and in 2 of 10 without ([code by mode](#in-short-1)).
- Swift's files have the stock files' recipes, and the stock head drafts as well for them ([Swift](#what-holds-today)).

### Never waiting, against exact

Never waiting stands in for the experts a token would wait for: 5.2% of a session's picks without
the head, 5.9 and 6.7% with it (its 2.2 GB of VRAM hold fewer experts; the longer session spent
more of its time at large contexts, 7.8% from 32k on). On the kept code reply, the mean
KL from exact is 1.58e-2 without the head and 1.63e-2 with it. Exact mode's gates and hashes:
[CONTRIBUTING.md](../CONTRIBUTING.md), "The gates".

## Qwen3.8-Flash-Next: what fewer bits cost the output

**Status:** A lab study (2026-11-25) of what storing a class of the model's weights in fewer bits costs the output, with later sections to 2026-11-28. Its recommendations were taken up or measured afterwards: see "Since then, in the engine" (the 4-bit copy of two projections is built behind `KEYHOLE_IQ4`, off by default) and the sections after it. Numbers of the day: [../docs/benchmarks.md](../docs/benchmarks.md).

In this file: [In short](#in-short) · [The table](#the-table) · [Recommendation](archive/quality-history.md#recommendation) · [Since then, in the engine](archive/quality-history.md#since-then-in-the-engine-2026-11-26) · [Which layers get the 4-bit copy](#closer-to-exact-which-layers-get-the-4-bit-copy-2026-11-26-the-night) · [What no rounding gives](archive/files-history.md#what-no-rounding-gives-the-experts-packed-without-loss-and-as-factors-2026-11-28)

2026-11-25. A lab study (`lab/qwen4_lossy.py`), no engine code, 30 rig jobs of at
most 120 s. Nothing here has been repeated. The question: what does the output
lose when a class of this model's weights is stored in fewer bits? Two parts: the fixed
weights every token reads (4.61 GB in VRAM, 8.4 of the GPU's ms) in 4 bits, and the experts
RAM holds in 3 bits.

`MAIN`, `C`, `PYCPU`, `MFLASH` as in `results/README.md`; `L = $PYCPU -I lab/qwen4_lossy.py`. Every
`run`, `prep`, `table` and `routers` below is a rig job; `run` and `prep` resume, so "until
done" means the same command again.

### In short

1. **One thing is free: the routers in bf16.** All 62,914,560 router weights are bf16 values
   stored as f32. 126 MB a token less, the room of 46 experts, and exact mode stays exact.
2. **Everything else changes the output, and the text decides how much, not the variant.**
   On the stored prose and code prompts (46 and 55 tokens) every 4-bit class looks nearly
   free (KL 1e-3 to 6e-3, the top token the same at all but one or two positions). On 400
   tokens of Wikipedia the same variants are 40 to 140 times further from exact.
   llama.cpp's own 8-bit rounding behaves the same way (KL 4e-4 on the short code prompt,
   4.4e-2 on Wikipedia), so every row below stands beside that rounding on the same
   tokens. **A lossy mode judged on a short prompt is not judged.**
3. **Two tensors are cheap for their size: `attn_qkv_gate` and `attn_q`**, the projections
   into the linear attention and into the attention. Together 944 MB a token less (half of
   all that 4 bits can save, 1.9 ms, the room of 341 experts). On the 250 tokens the exact
   engine wrote after the prose prompt they cost what llama.cpp's rounding costs (KL 9.3e-3
   for 9.1e-3) and a third of what never waiting costs there (2.9e-2); on Wikipedia and on
   code read as text, 1.4 to 1.8 times llama.cpp's rounding.
4. **The other 669 MB (`ssm_out`, `attn_output`, the mixers, the shared experts) triple the
   damage.** All four classes in 4 bits: KL 0.27 on Wikipedia, the same top token at 88%;
   6 times llama.cpp's rounding, twice never waiting on the engine's own text. What writes
   into the residual stream is dear, what projects out of it is cheap.
5. **The output matrix has the smallest KL (4e-3 to 1.1e-2 on every text, nothing amplifies
   it) and flips the most top tokens**: 8% of positions on the engine's own text and on
   code, most of them at near ties. In 4 bits alone it would make exact mode write other
   text; with the exact rows for a few candidates (idea 9) it is free.
6. **IQ4_NL is the form.** It moves the weights by 0.70% of their energy where Q4_0 moves
   them by 0.99%, and the output follows (KL a third higher with Q4_0). A table of 16
   levels fitted per class would gain half a percent of that error: no reason to make one.
7. **The recurrent layers forgive as much as the others.** On three texts of 250 to 400
   tokens the distance of the 4-bit linear attention does not grow along the text; it falls
   on two of them, as llama.cpp's rounding does.
8. **The experts in 3 bits: the table is made and the engine computes it** (`engine check`:
   6.59e-7). With RAM's experts in 3 bits and VRAM's as stored the output is as far from
   exact as never waiting is (KL 2.7e-2 for 2.9e-2 on the same tokens), for half of what
   never waiting saves. With all experts in 3 bits, a little further (3.0e-2).

### How it was measured

A variant is the lab's reference (`lab/qwen4.py`, f32, the model exactly) with some tensors
read in another form. It runs over the tokens of an exact pass (teacher-forced) and is
compared with that pass, position by position:

- **KL** of the next-token distribution, KL(exact ‖ variant) in nats over the whole
  vocabulary, averaged over positions;
- **same top token**: the share of positions where the most likely token is the exact one;
  and **flips at a lead over 0.3**: how many of the flips are at positions where the exact
  pass's first token leads its second by more than 0.3 nats (llama.cpp's own flips on the
  short prompts were at leads of 0.007 to 0.29);
- **picks changed**: the share of the exact pass's expert picks (48 layers × 10) the variant
  does not make, and **their weight**: the share of a layer's routing weight those carried;
- **last residual off**: the relative distance of the residual after layer 47.

`lab/qwen4_lossy.py` runs all variants of a call through a layer together, so that they share
the experts they pick (most of a pass's time); `exact` is always one of them, so every
comparison is with a pass made by the same code on the same day. `lab/qwen4.py` is not
touched: a subclass reads the bytes itself.

```
$L selfcheck                                   no model: Q4_0, Q8_0 and IQ4_NL as llama.cpp b12675 rounds them (48 of 48 blocks as its loop)
$L sizes                                       no model: bytes a token by class and form; after prep, what each form does to the weights
$L routers MFLASH                              under half a minute (not timed alone)
$L prep MFLASH 100 [idx]                       until done (3 jobs, 200 s in all): IQ4_NL copies of the fixed tensors -> C/qwen-lossy/iq4/ (2.1 GB)
$L table MFLASH                                under a minute (not timed alone): the experts' 8 levels -> C/qwen-lossy/levels8-qwen.bin
$L run MFLASH TOKENS.json OUT 100 [--tokens N] [--top-k N] [--out iq4,q4] VARIANT ...        until done
$L adopt C/qwen-ref/TEXT-like-cpu OUT like-llama-cpu      a stored pass of lab/qwen4.py as a row (also TEXT-exact as stored-exact)
$L report OUT[@SKIP] [OUT ...]                 no model: the tables below
```

Is the tool right? Its exact pass against the passes that exist:

| check | result |
|---|---|
| against the stored exact passes (`C/qwen-ref/{prose,code,qa,qa-k8}-exact`, rotary angles in f64 then) | every pick the same; KL 2e-13 to 3e-12; residual 1e-6 apart |
| against the routing kept of the 2,150-token pass (`C/qwen-long/wiki-2150-routing.npz`), its first 400 tokens | all 192,000 picks the same; weights within 1.4e-5 |
| against the exact engine's kept run (`$L kept C/qwen-engine/exact-prose-250.bin C/qwen-lossy/prose250`) | KL 1.8e-12, the same top token at 250 of 250 |
| the IQ4_NL quantizer on a tensor that already is IQ4_NL (`prep`'s first line) | 99.47% of its blocks come back the same |
| the same variant made twice, in two directories (`C/qwen-lossy/prose`, `C/qwen-lossy/repeat`) | the same row to every digit printed |

The third line makes the engine's kept run and the lab's exact pass one base: a row here
stands beside the engine's own check of never waiting, which followed that run.

The texts, and what llama.cpp's rounding does on each (`like-llama-cpu`: the stored weights
with activations rounded to 8 bits as llama.cpp's CPU code rounds them, `lab/qwen4.py`'s
`--like-llama-cpu`; on the three prompts the real llama.cpp is 8.4e-4, 4.0e-4 and 2.8e-2 from
exact, so this pass stands in for it well):

| text | tokens file | positions | llama.cpp's rounding: KL | same top token | picks changed (their weight) |
|---|---|---|---|---|---|
| prose prompt | `C/qwen-ref/prose-tokens.json` | 46 | 9.5e-4 | 46 of 46 | 4.2% (2.6%) |
| code prompt | `C/qwen-ref/code-tokens.json` | 55 | 4.0e-4 | 55 of 55 | 8.8% (6.7%) |
| question and answer | `C/qwen-ref/qa-tokens.json` | 49 | 2.8e-2 | 47 of 49 | 6.7% (4.3%) |
| Wikipedia | `C/qwen-long/wiki-2150-tokens.json --tokens 400` | 400 | 4.4e-2 | 94.0% | 4.7% (2.9%) |
| code read as text (the start of `tiers.rs`) | `C/qwen-lossy/code400-tokens.json` | 400 | 4.9e-2 | 92.2% | 8.1% (5.3%) |
| the 250 tokens the exact engine wrote after the prose prompt | `C/qwen-lossy/prose250-tokens.json`, report `@45` | 251 | 9.1e-3 | 95.2% | 4.8% (3.2%) |

(`code400-tokens.json`: the first 400 tokens of `C/qwen-engine/code.bin`. `prose250-tokens.json`:
the 296 tokens of `C/qwen-engine/exact-prose-250.bin`, 46 of prompt and 250 written; never
waiting was judged on exactly these, `results/drafting.md`: KL 2.9e-2, the same top token at
92.8%.) Two things to read off this table before any variant:

- **llama.cpp, as everybody runs this file today, picks another top token than the exact
  model at 5 to 8% of the positions of a longer text.** The "4e-4 to 3e-2" of the short
  prompts is its lower end.
- **Changed picks are common and say little by themselves**: rounding alone changes 4 to 9%
  of them, carrying 3 to 7% of a layer's weight. Never waiting gives up 5%, but there a
  heavy expert may be the one replaced (26% of its misses are among a layer's three
  heaviest, `results/drafting.md`); here 85 to 90% of the changed picks are the three
  lightest of the ten and 1 to 2.5% one of the three heaviest (`$L ranks C/qwen-lossy/wiki400
  like-llama-cpu`: 0.2, 0.3, 0.4, 0.7, 1.3, 2.6, 4.5, 9.8, 22.5, 57.7% by rank; the two cheap
  tensors and the 3-bit experts alike).

How much two rows may differ by chance: on the code text, all experts in 3 bits and all but
VRAM's 7% in 3 bits are nearly the same variant, and they come out 15% apart in KL (0.092
and 0.106) and 3 points apart in the top token. Smaller differences between rows are not
findings.

### What the bytes are

`$L sizes` (from `C/qwen4exp-tensors.txt`; "experts" is the room in experts of 2,764,800 bytes):

| class | tensors | stored | bytes a token | in 4 bits | saved | experts |
|---|---|---|---|---|---|---|
| `attn_qkv_gate` (linear attention: into q, k, v and the output gate) | 36 | Q8_0 | 1,604,321,280 | 849,346,560 | 754,974,720 | 273 |
| `ssm_out` (linear attention: out) | 36 | Q8_0 | 601,620,480 | 318,504,960 | 283,115,520 | 102 |
| `attn_q` (attention: queries and gates) | 12 | Q8_0 | 401,080,320 | 212,336,640 | 188,743,680 | 68 |
| `attn_k`, `attn_v` | 24 | Q8_0 | 33,423,360 | 17,694,720 | 15,728,640 | 6 |
| `attn_output` | 12 | Q8_0 | 200,540,160 | 106,168,320 | 94,371,840 | 34 |
| indexer `q_proj`, `k_proj` | 24 | BF16 | 39,321,600 | 11,059,200 | 28,262,400 | 10 |
| mixers `hc_attn_down_inject`, `hc_attn_up` | 96 | Q8_0 | 336,322,560 | 178,053,120 | 158,269,440 | 57 |
| shared experts | 144 | Q8_0 | 250,675,200 | 132,710,400 | 117,964,800 | 43 |
| routers | 48 | F32 | 251,658,240 | bf16: 125,829,120 | 125,829,120 | 46 |
| output matrix | 1 | Q8_0 | 675,430,400 | 357,580,800 | 317,849,600 | 115 |
| all Q8_0 classes but the output matrix (`all4`) | 360 | | 3,427,983,360 | 1,814,814,720 | 1,613,168,640 | 583 |

- The fixed weights are 4,614,602,240 bytes, of which 4,112,814,080 are Q8_0: the classes
  above and 9 MB of `ssm_beta_alpha`, left alone (it sets the recurrence's decay and how
  much it writes, and is too small to matter). The rest is the routers (f32), the mixers
  before the MoE and at the output and the n-gram projections (IQ4_NL already, 0.20 GB),
  the indexer (bf16) and norms.
- A Q8_0 block of 32 weights is 34 bytes, a 4-bit block 18: 4 bits save 47%, not half.
  **Every Q8_0 tensor in 4 bits saves 1.93 GB (698 experts), not 2.3 GB (830).**
- At the 487 GB/s the engine's Q8_0 kernel reads (`results/drafting.md`), 100 MB less is 0.21
  ms: the two cheap tensors 1.9 ms, all four classes 3.3 ms, the output matrix 0.65 ms, the
  routers in bf16 0.26 ms. That assumes the IQ4_NL product kernel reads as many bytes a
  second as the Q8_0 one; the IQ4_NL expert kernel was measured at 390 GB/s, where it would
  be 1.4 ms for the two tensors. Not measured here.

### The routers: bf16 is the same weights

```
$L routers MFLASH
routers in bf16: 100.00% of the 62,914,560 weights the same to the bit, error 0.00e+00 of the energy
routers in f16: 99.97% of the 62,914,560 weights the same to the bit, error 5.33e-16 of the energy
routers in q8: 0.25% of the 62,914,560 weights the same to the bit, error 5.35e-05 of the energy
routers in q4: 3.89% of the 62,914,560 weights the same to the bit, error 1.07e-02 of the energy
```

The checkpoint is bf16 and the file widened the routers to f32. A bf16 router widened in
the kernel gives the same products, so nothing has to be judged: this was not "tried to
break", it is an identity of the stored bits. Q8_0 is not free: KL 1.9e-2 on Wikipedia
(0.44 of llama.cpp's rounding), 2.4% of picks changed, for 59 MB more than bf16.

### The forms: IQ4_NL, not Q4_0, and no table of its own

`$L sizes` after `prep`: how far each form moves the weights (share of their energy), per
class, quantizing the Q8_0 weights as llama.cpp b12675 does without an importance matrix
(`quantize_row_q4_0_ref`; `quantize_row_iq4_nl_impl`, 16 candidate scales a block):

| class | Q4_0 | IQ4_NL | IQ4_NL's codes with the 16 levels that fit the class best |
|---|---|---|---|
| `attn_qkv_gate` | 1.02e-2 | 7.20e-3 | 7.16e-3 |
| `ssm_out` | 8.87e-3 | 6.53e-3 | 6.50e-3 |
| attention | 9.50e-3 | 6.84e-3 | 6.81e-3 |
| mixers | 1.07e-2 | 7.43e-3 | 7.38e-3 |
| shared experts | 9.64e-3 | 6.91e-3 | 6.88e-3 |
| output matrix | 7.93e-3 | 6.06e-3 | 6.04e-3 |

| in the output (the three prompts, 150 positions) | Q4_0 | IQ4_NL |
|---|---|---|
| all four classes: KL; same top token | 4.6e-2; 139 of 150 | 3.4e-2; 142 of 150 |
| the output matrix alone | 1.07e-2; 142 | 5.4e-3; 145 |

- IQ4_NL: 30% less error in the weights, a quarter to a half less in the output, and
  the engine has its kernels (the experts, and the products of `hc_ffn_*`, which the file
  itself stores in IQ4_NL).
- **A fitted table has no reason**: with the codes and scales IQ4_NL chose, the 16 levels
  that fit a class best lower the error by 0.3 to 0.7% of itself. (One step of the fit, not
  the fit run to its end; a step that gains half a percent does not promise more.)

### The table

Stored output matrix unless the row says otherwise. Per text: KL; same top token; picks
changed (their weight). Commands below the table.

| variant | bytes a token less | VRAM freed (experts) | Wikipedia, 400 | code as text, 400 | the engine's own 250 |
|---|---|---|---|---|---|
| *llama.cpp's rounding (for scale)* | | | 0.044; 94.0%; 4.7% (2.9%) | 0.049; 92.2%; 8.1% (5.3%) | 0.0091; 95.2%; 4.8% (3.2%) |
| *never waiting (the engine's own check, `results/drafting.md`)* | | | | | 0.029; 92.8%; 6.4 to 6.9% stood in for |
| routers in bf16 | 125,829,120 | 126 MB (46) | exact | exact | exact |
| routers in Q8_0 | 184,811,520 | 185 MB (67) | 0.019; 95.2%; 2.4% (1.5%) | | |
| `attn_q` in IQ4_NL | 188,743,680 | 189 MB (68) | 0.032; 96.5%; 3.1% (1.9%) | | |
| `attn_qkv_gate` in IQ4_NL | 754,974,720 | 755 MB (273) | 0.073; 92.2%; 5.9% (3.7%) | | |
| **`attn_qkv_gate` and `attn_q`** | 943,718,400 | 944 MB (341) | 0.079; 92.8%; 6.0% (3.7%) | 0.068; 90.8%; 9.3% (6.1%) | 0.0093; 97.2%; 5.2% (3.4%) |
| shared experts | 117,964,800 | 118 MB (43) | 0.043; 95.0%; 4.4% (2.8%) | | |
| `ssm_out` | 283,115,520 | 283 MB (102) | 0.116; 92.2%; 6.8% (4.2%) | | |
| linear attention (`attn_qkv_gate`, `ssm_out`) | 1,038,090,240 | 1,038 MB (375) | 0.142; 91.0%; 7.7% (4.7%) | 0.078; 89.8%; 11.3% (7.5%) | 0.016; 95.6%; 6.9% (4.5%) |
| attention (`attn_q`, `_k`, `_v`, `_output`) | 298,844,160 | 299 MB (108) | 0.155; 90.0%; 7.6% (4.7%) | | |
| mixers (`hc_attn_*`) | 158,269,440 | 158 MB (57) | 0.137; 91.0%; 8.8% (5.6%) | | |
| all four classes (`all4`) | 1,613,168,640 | 1,613 MB (583) | 0.267; 88.0%; 12.1% (7.8%) | 0.160; 86.5%; 16.2% (11.1%) | 0.058; 89.6%; 11.5% (7.9%) |
| the output matrix in IQ4_NL, layers exact | 317,849,600 | 318 MB (115) | 0.0038; 99.8%; none | 0.011; 92.2%; none | 0.0085; 92.0%; none |
| all four classes and the output matrix | 1,931,018,240 | 1,931 MB (698) | 0.273; 87.5% | 0.171; 84.8% | 0.070; 86.5% |
| experts in 3 bits but VRAM's 2,700 (a) | RAM holds 9,260 for 7,201 | none | 0.093; 93.8%; 5.5% (3.5%); 72% of picks as stored | 0.106; 86.2%; 11.9% (8.0%); 7% as stored | 0.027; 94.0%; 7.4% (4.9%); 24% as stored |
| all experts in 3 bits (b) | | (no GPU kernel) | 0.200; 91.0%; 8.8% (5.5%) | 0.092; 89.2%; 12.1% (8.1%) | 0.030; 93.2%; 8.2% (5.5%) |
| all four classes and (a) | | | 0.286; 87.8%; 12.3% (7.9%) | | |

```
$L run MFLASH C/qwen-long/wiki-2150-tokens.json C/qwen-lossy/wiki400 100 --tokens 400 --out iq4 lin=iq4 all4=iq4 exp=l8ram exp=l8 all4=iq4,exp=l8ram        (4 jobs)
$L run MFLASH C/qwen-long/wiki-2150-tokens.json C/qwen-lossy/wiki400 100 --tokens 400 like-llama-cpu qkv=iq4 ssmout=iq4 attn=iq4 hc=iq4 shexp=iq4 router=q8 attnq=iq4 qkv=iq4,attnq=iq4        (5 jobs)
$L run MFLASH C/qwen-lossy/code400-tokens.json C/qwen-lossy/code400 100 --out iq4 like-llama-cpu lin=iq4 qkv=iq4,attnq=iq4 all4=iq4 exp=l8ram exp=l8         (6 jobs)
$L run MFLASH C/qwen-lossy/prose250-tokens.json C/qwen-lossy/prose250 100 --out iq4 like-llama-cpu qkv=iq4,attnq=iq4 lin=iq4 all4=iq4 exp=l8ram exp=l8      (5 jobs)
$L report C/qwen-lossy/wiki400        $L report C/qwen-lossy/code400        $L report C/qwen-lossy/prose250@45
```

The same variants on the three prompts together (150 positions), where everything looks
cheap; the first number is KL, in brackets its multiple of llama.cpp's rounding (9.7e-3,
148 of 150):

| variant | KL | same top token | flips at a lead over 0.3 |
|---|---|---|---|
| routers in Q8_0 | 5.2e-3 (0.5) | 149 | 0 |
| `attn_q` | 7.2e-3 (0.7) | 147 | 2 |
| `hc_attn_down_inject` (80 MB) | 7.1e-3 (0.7) | 149 | 1 |
| shared experts | 1.05e-2 (1.1) | 146 | 2 |
| `attn_qkv_gate` | 1.32e-2 (1.4) | 146 | 2 |
| `attn_output` (94 MB) | 1.66e-2 (1.7) | 148 | 1 |
| `ssm_out` | 2.42e-2 (2.5) | 145 | 3 |
| `hc_attn_up` (79 MB) | 2.46e-2 (2.5) | 142 | 4 |
| linear attention | 2.40e-2 (2.5) | 144 | 4 |
| all four classes | 3.44e-2 (3.6) | 142 | 3 |
| experts in 3 bits but VRAM's (13 to 40% of picks as stored) | 2.05e-2 (2.1) | 146 | 1 |
| all experts in 3 bits | 4.05e-2 (4.2) | 143 | 3 |
| the output matrix in IQ4_NL | 5.4e-3 (0.6) | 145 | 1 |

```
$L run MFLASH C/qwen-ref/TEXT-tokens.json C/qwen-lossy/TEXT 100 --out iq4,q4 lin=iq4 attn=iq4 hc=iq4 shexp=iq4 lin=iq4,attn=iq4 all4=iq4 all4=q4 router=q8 exp=l8 exp=l8ram      (TEXT: prose, code, qa; 2 to 3 jobs each)
$L run MFLASH C/qwen-ref/TEXT-tokens.json C/qwen-lossy/TEXT 100 qkv=iq4 ssmout=iq4 attnq=iq4 attnout=iq4 hcdown=iq4 hcup=iq4       (prose also: lin=q4, and qkv=iq4,attnq=iq4)
$L adopt C/qwen-ref/TEXT-like-cpu C/qwen-lossy/TEXT like-llama-cpu
$L report C/qwen-lossy/prose C/qwen-lossy/code C/qwen-lossy/qa
```

What the tables say about the fixed weights:

- **Per byte, the projections into a block are cheap and what writes into the stream is
  dear.** KL on Wikipedia per GB saved: `attn_qkv_gate` and `attn_q` 0.08; the shared
  experts 0.36; `ssm_out` 0.41; the whole attention 0.52 (its 110 MB of `attn_output`, `_k`
  and `_v` cost four times what the 189 MB of `attn_q` cost); the mixers 0.87. On the
  prompts the two tensors are again the cheapest per byte and the mixers the dearest.
- **The damage does not add up, it saturates**: the four classes one by one sum to KL 0.48
  on Wikipedia and give 0.27 together; adding the 3-bit experts to them adds 0.02.
- In top tokens: with the two cheap tensors the engine would agree with the exact model at
  92.8% (Wikipedia), 90.8% (code) and 97.2% (its own text), where llama.cpp agrees at
  94.0%, 92.2% and 95.2% and never waiting at 92.8% on the last.

### Does an error in the recurrent layers build up? Not over 400 tokens

`$L report` prints every long text by quarter. KL of the linear attention in IQ4_NL
(`lin=iq4`), and of llama.cpp's rounding beside it:

| quarter of the text | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Wikipedia: linear attention in IQ4_NL | 0.092 | 0.066 | 0.269 | 0.140 |
| Wikipedia: llama.cpp's rounding | 0.032 | 0.014 | 0.070 | 0.060 |
| Wikipedia, last residual off: IQ4_NL; rounding | 0.26; 0.14 | 0.24; 0.13 | 0.33; 0.22 | 0.33; 0.20 |
| code: linear attention in IQ4_NL | 0.174 | 0.071 | 0.041 | 0.024 |
| code: llama.cpp's rounding | 0.102 | 0.049 | 0.032 | 0.012 |
| the engine's own text: linear attention in IQ4_NL | 0.035 | 0.012 | 0.008 | 0.011 |
| the engine's own text: llama.cpp's rounding | 0.019 | 0.007 | 0.004 | 0.006 |

- The distance follows the text (what the model is unsure of), as the rounding's does. On
  code and on the engine's own text it falls as the context grows.
- The classes without a state behave the same: on Wikipedia the attention in IQ4_NL moves
  the last residual by 0.22, 0.23, 0.34, 0.36 over the quarters and the mixers by 0.26,
  0.25, 0.33, 0.34, where the linear attention moves it by 0.26, 0.24, 0.33, 0.33.
- On the engine's own text the IQ4_NL residual falls more slowly than the rounding's (1.7
  times it in the first quarter, 2.3 in the last). Not tested: more than 400 tokens.

### The output matrix: the smallest KL, the most flips

It is the one class the 48 layers do not amplify: KL 3.8e-3 on Wikipedia, 1.1e-2 on code,
8.5e-3 on the engine's own text, 5.4e-3 on the prompts, whatever the text. But its error
falls on each token's score by itself, and wherever two tokens are close it decides:

| the output matrix in IQ4_NL, layers exact | top token flipped | of them at a lead over 0.3 |
|---|---|---|
| Wikipedia, 400 | 1 | 0 |
| code as text, 400 | 31 | 4 |
| the engine's own 250 | 20 | 6 |
| the three prompts, 150 | 5 | 1 |

On the engine's own text that is 8% of positions, as many as never waiting flips (7.2%),
for a third of its KL. The two cheap tensors flip 7 positions there, none at a lead over
0.3. So the output matrix in 4 bits alone is a lossy mode of its own kind: nearly the right
distribution, another greedy text.

### Sparse attention and the indexer

The indexer does nothing below 2,051 positions, so its projections were tried with the
lab's trick: a budget of 8 positions on the 49-token question-and-answer prompt, where two
blocks of eleven are attended to (a much harder choice than 512 blocks of many).

```
$L prep MFLASH 100 idx
$L run MFLASH C/qwen-ref/qa-k8-tokens.json C/qwen-lossy/qa-k8 100 --top-k 8 idx=iq4 attn=iq4 attnq=iq4 attn=iq4,idx=iq4
$L adopt C/qwen-ref/qa-k8-like-cpu C/qwen-lossy/qa-k8 like-llama-cpu        $L report C/qwen-lossy/qa-k8
```

| budget of 8 positions, 49 tokens | KL | same top token | picks changed |
|---|---|---|---|
| llama.cpp's rounding | 0.103 | 44 of 49 | 7.4% |
| the indexer's projections in IQ4_NL (28 MB less) | 0.049 | 47 | 6.5% |
| `attn_q` in IQ4_NL | 0.046 | 46 | 6.0% |
| the attention's four projections in IQ4_NL | 0.112 | 42 | 9.4% |

The attention in 4 bits is no worse off for being sparse (1.1 times the rounding here, 1.4
times with dense attention on the same prompt). The indexer's projections cost as much as
`attn_q` for a seventh of its bytes: leave them in bf16.

### To repeat

One rig job each (the first is short, the second took 65 s and gave the same row twice
here, in `C/qwen-lossy/prose` and in `C/qwen-lossy/repeat`):

```
bash $MAIN/rig.sh NAME 60 $PYCPU -I lab/qwen4_lossy.py routers MFLASH
    routers in bf16: 100.00% of the 62,914,560 weights the same to the bit, error 0.00e+00 of the energy
bash $MAIN/rig.sh NAME 120 $PYCPU -I lab/qwen4_lossy.py run MFLASH C/qwen-ref/prose-tokens.json NEW_DIR 100 qkv=iq4,attnq=iq4
$PYCPU -I lab/qwen4_lossy.py report NEW_DIR
    qkv=iq4,attnq=iq4   stored   46   1.41e-03   1.94e-02   45/46   97.8%   0   5.17%   3.19%   1.24e-01
```

The 3-bit row the same way (`... NEW_DIR 100 exp=l8ram`: 4.66e-03, 45/46, 7.10%, 4.48%,
39.5% of picks as stored; with thirteen variants here, not timed alone). The rows the
recommendation stands on are on 250 to 400 tokens and do not fit one job with their exact
pass: beside the stored exact pass a variant alone takes about 150 s (my estimate from the
passes here, not timed). Its name must be new, and the order of a variant's classes is part
of its name:

```
$L run MFLASH C/qwen-lossy/prose250-tokens.json C/qwen-lossy/prose250 100 attnq=iq4,qkv=iq4        (twice), then: $L report C/qwen-lossy/prose250@45
    expected, as qkv=iq4,attnq=iq4:   stored   251   9.27e-03   1.97e-01   244/251   97.2%   0   5.17%   3.37%   1.07e-01
```

### Closer to exact: which layers get the 4-bit copy (2026-11-26, the night)

A study of 13 rig jobs. Nothing here has
been repeated. The question: on the code reply `KEYHOLE_IQ4`'s set is further
from exact than never waiting itself (KL 2.87e-2 with `KEYHOLE_KV16`, for 1.5e-2). Is
there a set at or under 1.5e-2 there, no worse on the prose reply, that keeps two thirds
of what today's saves? Two things were tried: which layers get a copy, and how a copy is
rounded. Outputs are in `results/cache/qwen-finer/` (not shipped) (a* the
rounding, b* the plans' distances, c* the speed, d* the gate; `run.sh` holds the engine
runs). **Every number is one run.**

**In short:**
- **The code reply's distance sits in the first layers' `attn_qkv_gate`.** With the copies of
  layers 0 to 10 left out (9 tensors, a fifth of the bytes) the KL is 1.85e-2 for 2.87e-2.
  A third of the bytes left out at the other end (layers 28 to 46) gives 2.50e-2, and all
  of `attn_q` left out gives 2.70e-2.
- **Past those nine it is a plateau, and one point of it is under the bar.** With 9, 12, 15
  and 18 of the first `attn_qkv_gate` left out the code reply is at 1.85e-2, 1.80e-2,
  1.37e-2 and 1.80e-2: no order, and the point under 1.5e-2 has both its neighbours over
  it. One text of 249 positions does not tell these four apart.
- **The set chosen is that point: `attn_q` of every layer and `attn_qkv_gate` of layers 20 to
  46**, `C/qwen-lossy/iq4-finer`: 629 MB a token less (two thirds of today's 944 exactly),
  code 1.37e-2, prose 7.48e-3 (today's 9.17e-3). It meets the bar as measured. What the
  measurements carry without luck is less: leaving the first layers' `attn_qkv_gate` in
  Q8_0 takes the code reply from 2.9e-2 to between 1.4e-2 and 1.9e-2, never waiting's own
  1.5e-2 being inside that band.
- **What it keeps of the speed**: 3,800 experts in VRAM where today's set has 3,912 and no
  set 3,570; the layers up to their picks take 8.92 ms where today's set takes 8.43 and no
  set 9.97. Two thirds of each. It wrote the code reply at 46.8 and 47.3 tok/s; today's
  set in the same job wrote 44.5 while waiting 2.4 ms a token for reads where the chosen
  set waited 1.0 and 1.2, so these runs do not rank the two sets.
- **Rounding against the tensor's input gains a fifth at best, in the lab, and no copy was
  made that way.** GPTQ on 615 recorded positions moves the output 21% and 24% less than
  `prep`'s copy on text it was not fitted on (two tensors); the diagonal alone, which is
  llama.cpp's importance matrix, 10% and 12% less. With less shrinking it is twelve times
  better on its own text and worse than `prep`'s copy on other text.
- **The engine takes a plan by layer** (a branch of that day): a layer whose copy
  `KEYHOLE_IQ4`'s directory does not hold keeps the file's Q8_0. With the switch off:
  `verify --still` f6619eb5c28cdb77, 75 of 75 tests.

#### The plans

`KEYHOLE_IQ4=DIR` reads `DIR/blk.N.attn_qkv_gate.weight.bin` (the 36 layers of linear
attention) and `DIR/blk.N.attn_q.weight.bin` (the 12 of attention, every fourth layer from
3). A plan is a directory with some of `C/qwen-lossy/iq4`'s copies (`lab/qwen4_finer.py
plan`, no model, a second or two); the engine says how many it found ("attn_qkv_gate or
attn_q in IQ4_NL in 33 of 48 layers") and refuses a directory with none. An `attn_qkv_gate`
copy is 20,971,520 bytes a token less than its Q8_0, an `attn_q` copy 15,728,640.

The distance is the third pass's: exact routing, the hot set pinned, the kept exact reply
followed for 250 tokens, with both switches as `qwen-lean` sets them. The same most likely
token of 249 positions, and the mean KL:

| in IQ4_NL | tensors | bytes a token less | of today's | code reply | prose reply |
|---|---|---|---|---|---|
| every layer's copy (today's set; another study's run) | 48 | 943,718,400 | 100% | 241, 2.87e-2 | 245, 9.17e-3 |
| `attn_qkv_gate` of every layer, no `attn_q` | 36 | 754,974,720 | 80% | 244, 2.70e-2 | 240, 7.33e-3 |
| `attn_q`, and `attn_qkv_gate` from layer 12 | 39 | 754,974,720 | 80% | 244, 1.85e-2 | 240, 9.26e-3 |
| `attn_q`, and `attn_qkv_gate` from layer 16 | 36 | 692,060,160 | 73% | 241, 1.80e-2 | 239, 9.03e-3 |
| **`attn_q`, and `attn_qkv_gate` from layer 20** (`iq4-finer`) | 33 | 629,145,600 | 67% | 241, 1.37e-2 | 241, 7.48e-3 |
| `attn_q`, and `attn_qkv_gate` from layer 24 | 30 | 566,231,040 | 60% | 240, 1.80e-2 | 240, 7.26e-3 |
| `attn_q`, and `attn_qkv_gate` up to layer 26 | 33 | 629,145,600 | 67% | 243, 2.50e-2 | 239, 8.53e-3 |
| for scale: never waiting itself, the same bits | | | | 240 to 244, 1.5e-2 | 233, 2.7e-2 |

(`b1-qkv.txt`, `b4-back9.txt`, `b5-back12.txt`, `b2-late.txt`, `b6-back18.txt`,
`b3-early.txt`; the first row is `a5-cost-both.txt` of `results/cache/qwen-lean`.)

- **On code the first layers' copies are the dear ones.** The nine `attn_qkv_gate` of
  layers 0 to 10 carry 1.0e-2 of the 2.87e-2 for 189 MB; the fifteen of layers 28 to 46
  0.4e-2 for 315 MB; the twelve `attn_q` 0.2e-2 for 189 MB. A byte of an early
  `attn_qkv_gate` costs four to six times a byte of a late one or of `attn_q`. So `attn_q`
  stays in 4 bits, against what this study's per-class row on Wikipedia suggested (0.032
  alone for a fifth of the bytes): there too it added only 0.006 to `attn_qkv_gate`'s
  0.073.
- **Past nine tensors the rows do not order**: 1.85e-2, 1.80e-2, 1.37e-2, 1.80e-2 for 9,
  12, 15 and 18 left out, where each row leaves out all that the row before it does. Rows
  that are nearly the same variant differ by 15% in this study ("How it was measured");
  here two of them differ by 24%. So the three rows over the bar and the one under it are
  one plateau as far as this text can tell, and the two bands, 2.5e-2 to 2.9e-2 without
  the first layers left out and 1.4e-2 to 1.9e-2 with, are the finding.
- **What is left on the plateau, by arithmetic on the rows above** (they need not add up):
  `KEYHOLE_KV16` alone is 0.5e-2 (the third pass), `attn_q` 0.2e-2, the last fifteen
  `attn_qkv_gate` 0.4e-2: about 1.1e-2 before the layers between. More tensors left out
  cannot go under that while the rest stays.
- **Prose shows no order**: every plan is between 7.3e-3 and 9.3e-3, today's set among
  them, and the count moves between 239 and 245 with nothing to say which way. On prose
  the two tensors were never dear (a third of never waiting).
- **The count on code** is 240 to 244 for every plan, today's set included, and never
  waiting's own is 240 to 244: it does not tell these sets apart.
- `KEYHOLE_KV16` is in every row (alone: 5.2e-3 on code, 3.7e-3 on prose, the third pass).
  No plan was measured without it.

#### What the chosen set keeps

The launcher's flags, the code prompt of 1,354 tokens and 200 written tokens, never
waiting, both switches (`c1-speed.txt`). The chosen set twice, because a job stopped while
it waited for the rig ran after all; today's set last, in the second job:

| | no set (the records) | `iq4-finer` | `iq4-finer` again | today's set, same job |
|---|---|---|---|---|
| layers with a copy | 0 | 33 | 33 | 48 |
| experts in VRAM | 3,570 | 3,800 | 3,800 | 3,912 |
| written, tok/s | 42 to 44 | 46.76 | 47.27 | 44.52 |
| written picks from VRAM | | 77.4% | 77.4% | 76.4% |
| picks stood in for | | 4.0% | 4.0% | 4.4% |
| the prompt, tok/s | | 102.8 | 106.1 | 104.3 |
| GPU's clock, ms a token: the layers up to their picks | 9.97 (the third pass) | 8.92 | 8.91 | 8.43 |
| idle until the CPU's sums | | 7.08 | 6.87 | 8.69 |
| a token on the GPU's clock | | 20.41 | 20.20 | 21.50 |
| CPU's clock: waiting for reads | | 0.97 | 1.17 | 2.43 |

- **Two thirds, by the parts that repeat**: 230 of today's 342 more experts in VRAM, and
  1.05 of today's 1.54 ms off the layers up to their picks (the 9.97 is from another hour;
  the GPU's clock repeats to 0.2 ms).
- **The tok/s of these three runs does not rank the sets**: today's set waited 2.4 ms a
  token for reads where the chosen set waited 1.0 and 1.2, and the records have it at 47 to
  51. By the parts that repeat the chosen set is half a millisecond of the GPU's read and
  112 experts in VRAM behind today's: a third of what `KEYHOLE_IQ4` gives, which the third
  pass has at 2 to 4 tok/s.

#### Rounding against the tensor's input: a fifth, not built

`prep` rounds each block to the IQ4_NL form nearest to the weights. What the model feels is
the tensor's output, and its input (the first mixer's output, which `lab/qwen4.py run`
keeps for every layer) is even across its 2,560 dimensions and not across directions: on
the three short prompts' 150 positions the 32 largest dimensions hold 7 to 18% of its
energy, its mean alone 20 to 33%, its 16 largest directions 51 to 63%
(`lab/qwen4_finer.py look`, no rig). A diagonal of second moments (llama.cpp's importance
matrix) sees the first; GPTQ, which hands each column's rounding error on to the columns
not yet rounded, sees the second (`docs/prior-art.md`, "Rounding a tensor against what its
input is").

`lab/qwen4_finer.py pilot` is GPTQ on the IQ4_NL grid: a block of 32 is its group, a
block's scale is found by llama.cpp's search under GPTQ's costs, and the second moments'
off-diagonal is scaled by 1 minus a shrink (1: the diagonal alone). The inputs are the
lab's exact pass over 900 tokens of `C/qwen-keep`'s texts (the chat's head and a tool
result, store.rs, sim.py, qwen4exp.md, WikiText; no text a mode is judged on), two rig
jobs. A tensor is fitted on 615 of the positions and judged on the 285 of store.rs and
WikiText and on the short prompts' 150. How far the copy moves the tensor's output, as a
share of the output's energy (`a1-pilot.txt`; one job, cut off by its limit in the second
tensor):

| layer 24's `attn_qkv_gate` | on the text fitted on | held-out text | the short prompts | the weights moved |
|---|---|---|---|---|
| `prep`'s copy | 9.16e-4 | 7.67e-4 | 7.38e-4 | 7.41e-3 |
| the diagonal alone | 8.29e-4 | 6.91e-4 | 6.64e-4 | 7.08e-3 |
| shrink 0.5 | 1.89e-4 | 6.04e-4 | 6.07e-4 | 8.10e-3 |
| shrink 0.25 | 1.20e-4 | 6.74e-4 | 6.76e-4 | 9.21e-3 |
| shrink 0.1 | 8.84e-5 | 7.74e-4 | 7.76e-4 | 1.07e-2 |
| shrink 0.03 | 7.48e-5 | 9.15e-4 | 9.17e-4 | 1.28e-2 |
| shrink 0.5, fitted on half the positions (304) | | 6.20e-4 | 6.13e-4 | 8.02e-3 |

| layer 27's `attn_q` | on the text fitted on | held-out text | the short prompts | the weights moved |
|---|---|---|---|---|
| `prep`'s copy | 7.92e-4 | 6.67e-4 | 5.97e-4 | 6.75e-3 |
| the diagonal alone | 6.79e-4 | 5.86e-4 | 4.90e-4 | 6.52e-3 |
| shrink 0.5 | 1.51e-4 | 5.07e-4 | 4.38e-4 | 7.39e-3 |
| shrink 0.25 | 9.60e-5 | 5.62e-4 | 4.88e-4 | 8.38e-3 |

- **A fifth on other text** (21% and 24% at a shrink of 0.5; 18% and 27% on the short
  prompts), a tenth from the diagonal alone (10% and 12%).
- **What it learns beyond that does not carry over.** With little shrinking the text fitted
  on is moved twelve times less and other text more than by `prep`'s copy. Half the
  positions give 6.20e-4 where all give 6.04e-4: more text of this size would change
  little. GPTQ's own calibration is 262,144 positions, 290 times these; the lab's pass
  costs two rig jobs for 900.
- **Why it was not built into a set**: a fifth of the output's error is at best a fifth of
  a KL, the plan above halves it, and one engine run cannot tell a fifth (rows that are
  nearly the same variant differ by 15%). The tool writes no copy.
- A tensor's output moves ten times less than its weights (7.7e-4 for 7.4e-3 of the
  energy): the strong directions carry the output, and rounding errors do not line up
  with them. The 0.70% of "The forms" is the weights' figure.

#### The chosen set, to wire

- The directory: `C/qwen-lossy/iq4-finer` (33 files of 707,788,800 bytes, which read 629 MB
  a token less than the file's Q8_0; `iq4` is untouched).
- The environment: `KEYHOLE_IQ4=results/cache/qwen-lossy/iq4-finer KEYHOLE_KV16=1`, as
  `qwen-lean` sets its own. Wired since (main ee47d25): the engine takes a set by layer
  (a layer without its copy keeps the file's Q8_0), and `chat.sh` gives `qwen-lean` this set
  and checks for `blk.3.attn_q.weight.bin`, which every plan measured here holds.
- The load line: `KEYHOLE_IQ4: attn_qkv_gate or attn_q in IQ4_NL in 33 of 48 layers, from
  .../iq4-finer`, then `loaded in ... s: 3800 experts in VRAM`.
- **The next dearer point** (more bytes): 12 tensors left out, 692 MB, 73%: 1.80e-2 on
  code, over the bar. **The next cheaper**: 18 left out, 566 MB, 60%: 1.80e-2 too, prose
  7.26e-3. Between the chosen set and the 80% one (9 left out, 1.85e-2) lie 45 experts in
  VRAM and 0.2 ms of the GPU's read: if the plateau is one level, as it looks, the 80% set
  is the same distance for that much more.

#### To repeat

```
L="$PYCPU -I lab/qwen4_finer.py"
$L plan iq4-finer iq4 0-47 attn_q.          $L plan iq4-finer iq4 20-47 attn_qkv_gate        (no rig: the chosen set from prep's copies)
$L plan finer/plans/back12 iq4 0-47 attn_q. $L plan finer/plans/back12 iq4 16-47 attn_qkv_gate   (likewise 12-47: back9, 24-47: back18;
                                                                                                 0-27: early; 0-47 attn_qkv_gate alone: qkv)
one rig job a set, some 80 s, E the branch's engine, DIR under C/qwen-lossy:
KEYHOLE_IQ4=$C/qwen-lossy/DIR KEYHOLE_KV16=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --vram-gb 6.5 --follow $C/qwen-engine/lead-exact-code-250.bin
KEYHOLE_IQ4=$C/qwen-lossy/DIR KEYHOLE_KV16=1 $E run $MFLASH $WARMQ $C/qwen-ref/prose-tokens.bin --ctx 32768 --ram-gb 24 --vram-gb 6.5 --follow $C/qwen-engine/lead-exact-prose-250.bin
    expect for iq4-finer: "same most likely token at 241 (96.8%), KL 1.37e-2" and "241 (96.8%), KL 7.48e-3"
the speed, the two sets in one job:
KEYHOLE_TIMES=1 KEYHOLE_IQ4=$C/qwen-lossy/DIR KEYHOLE_KV16=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 200 --ctx 32768 --batch 1024 --ram-gb 24 --no-wait 0
the rounding (the inputs: two rig jobs; then a job a tensor, some 90 s):
$L tokens        $PYCPU -I lab/qwen4.py run $MFLASH $C/qwen-lossy/finer/calib-tokens.json $C/qwen-lossy/finer/calib 108   (twice)
$L pilot $MFLASH 24        $L pilot $MFLASH 27
```

#### Not done, not checked

- **One code text, one prose text, one run each.** The chosen set is under the bar by 9% on
  the one code reply there is, with both its neighbours 20% over it; no other code reply
  was followed, and nothing past 250 tokens. A second kept exact code reply and the five
  sets followed on it would be three rig jobs, and would say whether the plateau has a
  slope.
- **No distance under never waiting**, no session, no task with the chosen set; not with
  `--head`, the context going back, pictures, or a context other than 32,768. The third
  pass ran a session and five tasks with today's set, which is further from exact.
- **No plan without `KEYHOLE_KV16`.**
- **Which rows of an early `attn_qkv_gate` cost** (its queries, keys, values or gates) was
  not looked at: a plan by rows would need more of the engine than its loading.
- **No copy rounded by GPTQ was made or run in the engine**; the pilot is two tensors, the
  second cut off after three rows; more than 900 positions were not recorded.
- `C/qwen-lossy/finer/` is 6.8 GB: `calib/` 2.5 GB (the pass's states; `pilot` reads
  them), `plans/` 4.3 GB (the six sets tried, `late` being the chosen one again). All of
  it is remade by the commands above; `iq4-finer/` is 0.7 GB.
- No control was run.

## Code and exact copying, by mode and temperature

**Status:** a measurement of 2026-11-27 on whether the mode (exact, the default never waiting, `qwen-lean`) or the sampling temperature changes the code Qwen3.8-Flash-Next writes or how exactly it quotes a file. Its answer is in "In short": on the samples it could run, no mode is told apart from exact, and thinking is the largest effect seen. Its last sections list what was not run. Numbers of the day: [../docs/benchmarks.md](../docs/benchmarks.md).

Main sections: [In short](#in-short-1) · [Two decisions](archive/quality-history.md#two-decisions-and-what-the-numbers-carry-for-each) · [Drawn: a module](#drawn-a-module-to-a-spec) · [Drawn: quoting](#drawn-quoting-a-file) · [What thinking costs](archive/quality-history.md#what-thinking-costs-a-module) · [Not tested](#not-tested)

**2026-11-27. Does the way the engine computes Qwen3.8-Flash-Next, or the sampling temperature, make the model
write worse code or quote a file less exactly?** Exact (every picked expert computed), the default (never waiting
for the SSD), `qwen-lean` (never waiting, lighter weights), and the default at temperature 0.6 against the model
file's 1.0.

It is asked because two real sessions of Claude Code on the engine filled a context of 131,072 tokens without
finishing jobs that a clean pass does in about 30,000 (`results/clients.md`, S8 and "A real job in the chat
window"). In the second the model said in 15 of 87 requests that what it had just written held slips, wrote its
file's text 1.6 times, and once quoted its own text two spaces wrong. Both ran `qwen-lean` and never waited for the
SSD (4 to 7% of the written picks stood in for). How far those modes are from exact was known on 250 tokens at a
short context only (`docs/modes.md`).

Measured with `lab/qquality.py` in conversations of 1,645 to 9,300 tokens, which is what a rig job of 170 seconds
reads: the quotes on main 293056b, the code's seeds 1 and 2 on main 9340f3d with the driver added (its forward
pass is 293056b's; what changed between is `serve --shed`, off unless named, and the chat window's tools, of which
the trials use their copy as of 293056b), the code's seeds 3 and 4 on main 1b7674e (the same forward pass; the
server's reader of calls is new there and reads the template's own form as before). 35 rig jobs in all.

### In short

- **Code: no mode is further from exact than twelve modules can tell apart, and none is ahead.** Of twelve
  modules a mode (three specs, four seeds, thinking off), every check was passed by 3 of the exact engine's, 3 of
  the default's and 4 of `qwen-lean`'s; of 272 checks they passed 168, 193 and 165. With twelve an arm, two arms
  are told apart by a gap like 0 of 12 against 5 of 12, not by less.
- **The sign against `qwen-lean` that the first six modules held is gone.** At seeds 1 and 2 its modules passed
  60 of 136 checks against the exact engine's 120; at seeds 3 and 4 they passed 105 against the exact engine's 48,
  and three of its six passed every check where none of the exact engine's did. A module's checks stand or fall
  together, often by one fault, so the module is the unit, and six of them settled nothing either time.
- **Temperature 0.6 did not make the code better**: 1 of 6 modules passed and 80 of 136 checks, against 2 of 6
  and 108 in the same mode and seeds at the file's temperature. Inside the sample; its seeds 3 and 4 were not run.
- **The failed modules fail by local faults, in every arm, the exact engine's too**: a parameter declared again, a helper called with the wrong kind of argument, an operator tested for and never read, a
  broken first form of a line left above its right form.
- **A quote goes wrong at its first line's start, and the exact engine has that weakness itself.** Of 995 quoted
  tokens, the exact engine's draw is certain at 993. Of the two others one is a quote's start, the right
  indentation at 0.64, so another is drawn with probability 0.36; the other is a quote's first word, where 0.17
  goes to the line above (a quote that begins a line earlier, still the file's text).
- **No mode is further from exact in quoting than 12 quotes can tell apart**, and temperature 0.6 lowers the
  risk at a quote's start without removing it (computed from the logits, not drawn).
- **Thinking is the largest lever seen here.** With thinking on (effort medium) the default passed every check
  in 7 of 10 modules, where the same specs and seeds without thinking passed 2 of 10 (218 against 172 of 238
  checks). The 4-bit file with the 8-bit file's always-used tensors (`qwen-fixed8`) passed 6 of 8, as the default
  did on those eight. Small samples: 2 of 10 against 7 of 10 is 0.07.
- **Thinking costs a module one to three times its length**: in the first trial at effort medium, 3,164 tokens for a
  module of 1,107, the module drafted in the thinking and written again in the call.

### The arms

Each is a launcher's mode, started as `chat.sh` starts it for a served model (`KEYHOLE_DRY=1 KEYHOLE_COMMAND=serve
bash chat.sh WORD` prints the command), a context of 32,768, 24 GB of RAM for experts:

| arm | the driver's ARM | launcher word | what differs | experts in VRAM at the code jobs' loads |
|---|---|---|---|---|
| exact | `exact` | `qwen-exact` | every picked expert is computed, from the SSD if need be; served with the drafting head | 2,521 to 2,560 (six loads) |
| default | `default` | `qwen` | `--no-wait 0`: a picked expert that is not in VRAM or RAM is stood in for | 3,379 to 3,403 (four) |
| `qwen-lean` | `lean` | `qwen-lean` | `--no-wait 0`, `KEYHOLE_IQ4` (two attention projections in 4 bits, 33 of 48 layers), `KEYHOLE_KV16=1` (keys and values in 16 bits) | 3,633 to 3,645 (four) |
| temperature 0.6 | `default-t06` | `qwen` | the default, with `"temperature": 0.6` in every request | 3,403, 3,403 |
| `qwen-fixed8` | `fixed8` | `qwen-fixed8` | the default, with the 100 always-used tensors from the 8-bit file (`KEYHOLE_FIXED8`, `results/files.md`) | not in the code trials; with thinking on only (below) |

The other arms name no temperature: the server draws as the model file says, temperature 1, top-p 0.95, top-k 20.
The loads differ by arm as the modes do (the head takes VRAM; `qwen-lean` needs less of it) and stay within 39
experts over an arm's loads, the default and temperature 0.6 alike; no load warned that the hot set was not pinned. The
copy and drafted trials' loads in the default were 3,392 and 3,431.

### How it was measured

**Drawn** (`serve`): `engine serve` is asked over the Messages API as the chat window's host asks it: the host's
system text (a fixed folder and date), its eight tools (`lab/qquality/tools.json`), a seed. A trial is one request
and its reply.

- `code`: a spec of a JavaScript module of 60 to 120 lines, to be written with one Write call, thinking off:
  `lab/qquality/expr.txt` (an evaluator of arithmetic expressions), `pqueue.txt` (a priority queue whose
  priorities change), `table.txt` (a formatter of text tables). Scored on the call's content: `node --check`;
  the spec's checks (`lab/qquality/SPEC.test.mjs`: 30, 21 and 17, each proven on a reference module by `check`);
  and two kinds of slip counted from the syntax tree of a module that parses (`slips.mjs`): a name used and
  defined nowhere, and a statement written again right after itself. `drafted` is the same at effort medium.
- `copy`: the conversation holds a tracked file as the host's Read gives it; the request names some of its lines
  and asks to replace them by one comment line with one Edit. Effort medium. Scored: the call's `old_string` is
  in the file byte for byte, or there but for white space, or neither; and whether the edit gives the file asked.

**Forced** (`tokens`, `forced`, `forced-score`): no draw. The exact engine writes its most likely reply with
thinking off (`engine run --save`), each arm reads that same reply and predicts each token of it again (`run
--follow --save`), and at every token of a quote or a module the score is what the server's sampler
(`engine/src/sampling.rs`) would do there: the probability that it draws another token than the kept one, at
temperature 1 with top-p 0.95, at 0.6 with 0.95, and at 0.7 with 0.8. The items: `three-qtiers` (three of
`lab/qtiers.py`'s places in one reply), `far3-qtiers` (the same with another file read between: 9,300 tokens),
`eight-gguf` (eight runs of 2 to 6 lines of `engine/src/gguf.rs`), `code-expr` (the evaluator's spec, 1,680
tokens, the same prompt as the drawn trial's, by the server's count).

`C` is `results/cache/code-quality`; each line but `check`, `score` and `forced-score` is one rig job (`bash
rig.sh WHO 170 ...`), which starts the engine once.

```
python -I lab/qquality.py check                                     # no model: scoring, the specs' checks on reference modules, the tools
python -I lab/qquality.py serve ARM C/code.jsonl code:1,code:2      # 99 to 154 s, 2 to 4 modules: the default 3 and 3, qwen-lean and 0.6 4 and 2, exact 2, 2, 2
python -I lab/qquality.py serve ARM C/code.jsonl code:3-4            # seeds 3 and 4, the line run again for the trials a job left: exact three jobs, the default and qwen-lean two each
python -I lab/qquality.py serve default C/drawn.jsonl copy:qtiers   # 142 s: 5 of its 8 trials fitted
python -I lab/qquality.py serve default C/drafted.jsonl drafted:expr:1   # 121 s
python -I lab/qquality.py serve ARM C/drafted.jsonl drafted:1-4           # thinking on: the line run again takes the next trial, one or two a job (default, fixed8)
python -I lab/qquality.py score C/drawn.jsonl C/code.jsonl C/drafted.jsonl   # every drawn table (C/score.txt)
python -I lab/qquality.py show C/code.jsonl ARM code:expr:1         # one reply
python -I lab/qquality.py tokens C/forced                           # the forced pass's prompts as tokens
python -I lab/qquality.py forced exact C/forced ITEM                # engine run ... --save: 102 to 118 s
python -I lab/qquality.py forced default C/forced ITEM              # ... --no-wait 0 --follow C/forced/ITEM.exact.bin --save: 91 to 112 s
python -I lab/qquality.py forced lean C/forced ITEM                 # the same with KEYHOLE_IQ4 and KEYHOLE_KV16=1: 85 to 108 s
python -I lab/qquality.py forced-score C/forced --detail            # C/forced-score.txt
```

### Drawn: a module to a spec

Thinking off (a reply's thinking is the 6 tokens of an empty block), prompts of 1,645 to 1,737 tokens, one
module a reply, every reply one Write call. Seeds 1 to 4 for the three modes, 1 and 2 for temperature 0.6.

| arm | modules | `node --check` passes | every check passes | checks passed | names never defined | statements written again | lines | call tokens | of them the most likely | written tok/s | picks stood in for |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 12 | 11 | 3 | 168 of 272 | 0 | 0 | 1,098 | 12,281 | 11,936 (97.2%) | 29.0 | none |
| default | 12 | 11 | 3 | 193 of 272 | 0 | 0 | 1,081 | 12,065 | 11,834 (98.1%) | 41.4 | 4.0% |
| `qwen-lean` | 12 | 12 | 4 | 165 of 272 | 0 | 0 | 1,185 | 12,488 | 12,195 (97.7%) | 44.6 | 3.6% |
| temperature 0.6 | 6 | 5 | 1 | 80 of 136 | 1 | 0 | 567 | 5,768 | 5,718 (99.1%) | 43.3 | 4.0% |

The first six of each (seeds 1 and 2): exact 3 of 6 and 120 of 136 checks, the default 2 and 108, `qwen-lean` 1
and 60. The next six (seeds 3 and 4): exact 0 of 6 and 48 of 136, the default 1 and 85, `qwen-lean` 3 and 105.

Checks passed by spec, seeds 1 to 4 (temperature 0.6: 1 and 2):

| spec (checks) | exact | default | `qwen-lean` | temperature 0.6 |
|---|---|---|---|---|
| expr (30) | 22, 27, 0, 0 | 28, 26, 9, 28 | 0, 10, 30, 30 | 29, 24 |
| pqueue (21) | 16, 21, 0, 18 | 0, 21, 11, 16 | 16, 10, 7, 13 | 0, 9 |
| table (17) | 17, 17, 16, 14 | 16, 17, 4, 17 | 17, 7, 8, 17 | 17, 1 |

**Is an arm's difference from exact inside what the modules can tell apart?**

- The default: yes, inside it: 3 of 12 modules passed every check, as 3 of the exact engine's 12 did, and 193 of
  272 checks against 168.
- `qwen-lean`: yes, inside it: 4 of 12 against 3 of 12, and 165 of 272 checks against 168. Six of its twelve
  failed more than half of their checks, three of the exact engine's and three of the default's: inside it too
  (6 of 12 against 3 of 12 is 0.40).
- Temperature 0.6: yes, inside it: 1 of 6 against the exact engine's 3 of 6 and the default's 2 of 6 at the same
  seeds.

By Fisher's exact test, two-sided, on modules: 3 of 12 against 4 of 12 is 1.0; 0 of 12 against 5 of 12 is 0.037,
0 of 12 against 4 of 12 is 0.09, 3 of 12 against 9 of 12 is 0.039; with six an arm, 0 of 6 against 5 of 6 is
0.015. The same seed in two arms is not the same draw (their logits differ), so the trials are not paired.

**What the failures were** at seeds 1 and 2, read in the modules (`C/modules/code-ARM-code-SPEC-SEED.mjs`):

- **Two do not parse**, both queues at seed 1: the default's declares a parameter again (`let i = i;`, in two
  methods); temperature 0.6's uses a private field `#seq` it never declares. The slip counter reads modules that
  parse, so neither is in its columns.
- **A fault breaks many checks** in seven: `qwen-lean`'s evaluator at seed 1 calls a helper that takes a
  pattern with plain strings, so every expression throws (0 of 30); its evaluator at seed 2 reads no number, "7"
  included (10 of 30); its queue at seed 2 pops in the wrong order (10 of 21); its table at seed 2 sets a number
  column's header at the right (7 of 17); temperature 0.6's table at seed 2 keeps a broken first form of a line
  above its right form, and throws on every table (1 of 17); its queue at seed 2 pops the same item every time
  (9 of 21); the exact engine's evaluator at seed 1 tests for `*`, `/` and `%` and never reads past them, so
  every product is refused (22 of 30).
- **The rest miss a rule or two**: `-2^2` read as 4 (four evaluators in three arms, the exact engine's at seed 2
  among them), `100/10/5` and `7%4*2` read right to left, two decimals, a removal from a queue's middle (the
  exact engine's queue and `qwen-lean`'s at seed 1 fail the same checks, 16 of 21 each).

At seeds 3 and 4, by the checks alone (these modules were not read): one more does not parse, the exact engine's
queue at seed 3; the exact engine's two evaluators pass none of their 30 checks, plain sums among the failed; the
default's evaluator at seed 3 passes 9 of 30 and its table 4 of 17; `qwen-lean`'s queue and table at seed 3 pass
7 of 21 and 8 of 17; the other eleven pass more than half of theirs, four of them every check.

The exact engine's most likely module for the evaluator (the forced pass's, below) passed 28 of 30.

### Drawn: quoting a file

| arm | trials | an Edit | `old_string` in the file | in it but for spacing | wrong | the change asked for | lines quoted | call tokens that were the most likely ones | picks stood in for |
|---|---|---|---|---|---|---|---|---|---|
| default | 5 | 5 | 5 | 0 | 0 | 5 | 58 | 946 of 946 | 8.1% |

`lab/qtiers.py` (as of 293056b), three of its four places, seeds 1 and 2 (the job's time ended there). A prompt of
4,214 to 4,222 tokens, read once in 36.5 s; each further trial read 118 to 126 tokens again; replies of 234 to 537
tokens (78 to 313 of them thinking) at 27.8 tok/s. In 2 of the 5 the thinking wrote the lines out before the call
did. 8.1% of the written picks were stood in for, more than the sessions' 4 to 7%: a reply right after a prompt of
4,000 tokens finds the prompt's experts in VRAM, not its own. Five of five says that the rate of a misquote is
under about 45% (95%), no more; no other arm was drawn on quotes.

### Forced: what a draw would do at each token of a quote

12 quotes of 2 to 15 lines, 995 tokens of `old_string`, all 12 in the file byte for byte as the exact engine's most
likely reply has them. Loads: 3,156 to 3,184 experts in VRAM exact, 3,138 to 3,184 the default, 3,413 to 3,434
`qwen-lean` (`engine run`, no head).

| arm | its most likely token is another than the kept one | quote starts where the kept first token is under 0.95 | expected quotes begun at another indentation, of 12: temperature 1, top-p 0.95 | 0.6, 0.95 | 0.7, 0.8 | expected tokens drawn otherwise, of 995, at 1 / 0.6 / 0.7 with 0.8 |
|---|---|---|---|---|---|---|
| exact | 0 of 995 | 1 of 12 (0.64) | 0.36 | 0.27 | 0.30 | 0.53 / 0.34 / 0.30 |
| default | 0 of 995 | 2 of 12 (0.74, 0.85) | 0.39 | 0.13 | 0 | 0.62 / 0.20 / 0 |
| `qwen-lean` | 0 of 995 | 1 of 12 (0.73) | 0.23 | 0.12 | 0 | 0.29 / 0.12 / 0 |

- **Inside a quote nothing is drawn wrong.** In every arm the most likely token is the file's at all 995, and the
  exact engine's draw is certain at 993 (one token only is left to draw from). Under top-p 0.95 a token of
  probability 0.95 or more is always the one taken, and all but a handful stand at 0.99 or more.
- **The first line's indentation is the token that is not sure.** A line shown as `95<tab>` and twelve spaces of
  code: the exact engine gives the right indentation 0.64 and four spaces less 0.35. The same kind of doubt at
  other starts stays under the cut: `def` at the margin against three spaces, 0.96 against 0.04. The second token
  that is not certain is a quote's first word, where 0.17 goes to the comment line above.
- **A mode moves single starts, both ways.** The start the exact engine has at 0.64, the default has at 0.85 and
  `qwen-lean` at 0.73; the start the exact engine has at 0.96, the default has at 0.74 and `qwen-lean` at 0.98.
  Against exact, by more than 0.005: the default is lower at 3 of the 12 starts and higher at 1, `qwen-lean` lower
  at 6 and higher at 3. Where the exact engine's draw is certain the default would draw another token at an
  expected 0.42 of 993 tokens (0.24 of it the start above, 0.18 one word in a quote's first line), `qwen-lean` at
  0.06.
- **The exact engine's most likely reply quotes the wrong lines 3 times in 8**, with thinking off: asked for lines
  73 to 76 it quotes 72 to 76, for 96 to 100 it quotes 95 to 101, for 116 to 118 the whole function, 115 to 119.
  Every quote is exact; the change is not the one asked for. In the five drawn trials, which thought first, all
  five changes were the ones asked for.

**Is an arm's difference from exact inside what this sample can tell apart?** The default: yes, inside it (0.39
against 0.36 expected quotes of 12; one start more or less moves the count by 0.1 to 0.4). `qwen-lean`: yes,
inside it (0.23 against 0.36). Temperature 0.6: inside it too; it lowers each arm's count by a quarter to two
thirds and leaves the exact engine at 0.27, since 0.64 against 0.35 becomes 0.73 against 0.27 and both tokens stay.
Top-p 0.8 with temperature 0.7 removes the starts at 0.73 and above and not the one at 0.64. By counts, 0 of 12
against 5 of 12 is the least gap that could be told apart. `C/forced-score.txt` holds the whole table, token by
token for the unsure ones.

### Forced: a module

The exact engine's most likely module for the evaluator's spec, thinking off: 91 lines, 942 tokens, `node --check`
passes, 28 of 30 checks pass (its test of how many arguments a call takes refuses `abs` and `sqrt` with their one
argument).

| arm | its most likely token is another than exact's | expected tokens a draw takes otherwise than kept, of 942: temperature 1, top-p 0.95 | 0.6, 0.95 | 0.7, 0.8 | the same over the 874 tokens where the exact draw is certain |
|---|---|---|---|---|---|
| exact | 0 | 16.2 | 10.2 | 9.1 | 0 |
| default | 16 (1.7%) | 22.2 | 18.3 | 17.1 | 2.3 / 1.5 / 1.5 |
| `qwen-lean` | 20 (2.1%) | 24.1 | 20.7 | 19.9 | 3.0 / 1.5 / 1.0 |

- **The draw itself changes more tokens than a mode adds**: at the file's sampling the exact engine draws 17 tokens
  in 1,000 other than its most likely one (11 at temperature 0.6); a mode has another most likely token at 17 to
  21 in 1,000, and at the tokens where the exact engine's draw is certain it would draw another 2.6 to 3.4 times in
  1,000.
- **What those other tokens are**: other names (`parseAdd` for `parseExpr`), other forms of the same thing
  (`return base` where the kept module has `return Math.pow(base,`), another test of a call's arguments. A
  module's tokens may all differ and both pass (`docs/prior-art.md`, "Displacement Is Not Direction"): this says
  how much a mode displaces, and the drawn modules above are what it led to.

### Not tested

- Code with thinking on in exact mode and in `qwen-lean`; the table spec at seeds 3 and 4 with thinking on, and
  at any seed for `qwen-fixed8`; a code trial at a seed
  other than 1 to 4 (temperature 0.6: other than 1 and 2); a spec other than the three.
- Any drawn quote in the exact arm, in `qwen-lean` or at temperature 0.6; two of the three files and one of the
  first file's four places; the forced pass on 16 more quote starts (`eight-qtiers`, `eight-text`).
- A long context: nothing here held more than 9,300 tokens, the code trials 1,737; the repairs in the sessions
  came at 60,000 to 120,000, where VRAM holds fewer experts and more picks are stood in for, and where what fewer
  bits cost has been seen to grow with the input (`docs/prior-art.md`, "Long inputs are where 4 bits cost").
- A quote of the model's own text: every quote here is of a file shown through Read, and the misquote the
  sessions' account names was of text the model had written itself.
- The parts of `qwen-lean` apart (its lighter weights under exact routing; its 16-bit keys alone).
- The model as trained: "exact" is the engine computing the 4-bit file (IQ4_NL) exactly.
- Top-p and top-k other than by arithmetic on the logits. A second run of any trial: never waiting, a reply
  depends on what memory holds.
- The makers' sampling for thinking off (temperature 0.7, top-p 0.8, top-k 20, a presence penalty of 1.5:
  `docs/prior-art.md`, "Sampling for code"): the trials ran with thinking off at the file's values, which are the
  makers' for thinking on (the temperature-0.6 arm with the file's top-p and top-k), and the server has no
  presence penalty (`docs/limits.md`).

## Mixing Qwen3.8-Flash-Next's 4-bit and 8-bit files

### In short

1. **The distance is in the always-used tensors, not in the experts.** The 4-bit file's experts with the 8-bit
   file's always-used tensors are 2.3e-2 (code) and 1.7e-2 (prose) in KL from the 8-bit file's exact output, with
   the same top token at 242 and 240 of 249 positions; the 4-bit file is 7.9e-2 and 3.8e-2 there, at 234 and 226.
   The other way round, the 8-bit experts with the 4-bit file's always-used tensors stay almost as far as the
   4-bit file: 6.7e-2 and 3.0e-2, at 232 and 232. Those tensors are 0.20 GB in 4 bits and 0.38 GB in 8.
2. **`KEYHOLE_FIXED8` runs the 4-bit file with them**, read from a file of 0.38 GB copied once out of the 8-bit
   file (`lab/qfixed8.py`); the engine does not need the 8-bit file to run. Its gate against the lab's 32-bit
   reference of the same mix: all 2,208 picks the same, KL 3e-9 (`ea412485abac5386`). Unset, both files' gates
   give their hashes of record. **It costs no speed beyond a pair's noise** (the GPU reads 0.18 GB more a token:
   0.2 ms) and 50 to 62 experts of VRAM, and it gives the distances above from the 4-bit side. **Never waiting with
   it (`qwen-fixed8`) is nearer the 8-bit file than exact on the 4-bit file is**: 3.5e-2 and 2.5e-2, where 4-bit
   exact is 8.2e-2 and 3.8e-2 in the same jobs. With the drafting head its gate holds too (`988cdcb6b7e7df73`),
   and the head keeps more of its drafts (143 of 149 for 137 of 144). At a context of 131,072 it costs 61 experts
   never waiting and 101 exact with the head. The file comes from the publisher's 8-bit file by 51 range requests
   (`--fetch`), the same bytes as the copy: the mode needs the 4-bit file and 0.38 GB, not 163 GB.
3. **Experts in 8 bits are the dearer and smaller part.** With the always-used tensors in 8 bits, 1,715 experts in
   8 bits (what VRAM holds of them), chosen by the engine's worth rule before the reply, take the distance from
   2.3e-2 to 1.5e-2 (code) and from 1.7e-2 to 0.9e-2 (prose). By a replay of recorded routing, the hot set in 8
   bits would hold 36 to 56% of the picks and cost 15 to 21% of the written speed.
4. **What to build**: `KEYHOLE_FIXED8` first (in this branch); then, if anything, the hot set in 8 bits; no
   8-bit experts in RAM (below, "What to build").

### Where the distance comes from

The two kept replies of `results/files.md` (250 tokens each, written by the 4-bit file in exact mode: code after
the 1,354-token code prompt, prose after the 46-token one), followed on the 8-bit file with a part of the 4-bit
file taken in, and held against the 8-bit file's own exact run of the same tokens (`$C/q8-file/q8-follow-*.bin`).
One rig job a row, the two texts in turn:

```
bash $D/follow.sh x4 experts       # the 4-bit experts, the 8-bit file's always-used tensors
bash $D/follow.sh x8f fixed        # the 8-bit experts, the 4-bit file's always-used tensors
#   = KEYHOLE_MIX=$MFLASH KEYHOLE_MIX_TAKE=WHAT $E run $MQ8 $WARMQ PROMPT --ctx 32768 --ram-gb 24 --follow $C/q8-file/q8-follow-TEXT.bin --save ... --learn ...
$PYCPU -I lab/qmixed.py compare $C/q8-file/q8-follow-code.bin RUN.bin ...     # both ways, and the near ties
```

| against the 8-bit file's exact output | code: the same top token; KL(8-bit ‖ run); KL(run ‖ 8-bit) | prose: the same |
|---|---|---|
| **the 4-bit file** (`results/files.md`, again by `qmixed.py compare`) | 234 of 249; 7.92e-2; 8.04e-2 | 226 of 249; 3.77e-2; 3.74e-2 |
| **the 4-bit experts, the 8-bit file's always-used tensors** | **242 of 249; 2.27e-2; 2.69e-2** | **240 of 249; 1.73e-2; 1.73e-2** |
| the 8-bit experts, the 4-bit file's always-used tensors | 232 of 249; 6.66e-2; 7.13e-2 | 232 of 249; 3.02e-2; 2.92e-2 |

- **The always-used tensors carry most of the distance**: 71% of the 4-bit file's KL on code and 54% on prose
  goes with them, and two thirds of the positions with another top token (15 to 7, 23 to 9). Of the positions
  that still differ, the 8-bit file's top token leads its second by more than 0.3 nats at 3 of 7 and 3 of 9
  (the 4-bit file's: 9 of 15, 10 of 23).
- **The 4-bit experts alone are about as far from the 8-bit file as never waiting is from exact** (1.5e-2 and
  2.7e-2 on the same replies, `docs/modes.md`).
- The two parts do not add: 2.27e-2 and 6.66e-2 make 8.9e-2 where the 4-bit file is 7.9e-2.
- **The second row rests on widened experts** (`KEYHOLE_MIX_TAKE=experts`): the 8-bit file's path computes the
  4-bit file's weights, which the full mix's gate above holds to 1.3e-9, but no run of this row was held against
  a reference of its own. The same distance came again from the 4-bit side, where nothing is widened (below,
  "What it gives and costs": 2.27e-2 and 1.73e-2), and the two runs against each other are 249 of 249 and KL
  3.1e-12 (code), 4.8e-13 (prose): what a run of the same file gives against itself (`results/files.md`: 5.4e-12,
  6.4e-13). The third row widens nothing.
- Against the 4-bit file's own exact output, the first mix is 4.35e-2 and 3.26e-2 away (239 and 230 of 249):
  these 100 tensors move the output further than any of the engine's modes does.

### Experts in 8 bits: how close, and what it costs

Kept short: the always-used tensors settled the main question, and the experts are the dearer part.

**How close.** With the 8-bit file's always-used tensors, the experts the engine would hold in 8 bits and every
other one in 4 (`KEYHOLE_MIX_TAKE=experts KEYHOLE_MIX_KEEP=SET`). The set is chosen as the engine keeps RAM: over the
launchers' warm-up and the prompt (what the engine has read when it starts to write, never the reply), a use counts
1 and fades to half in 400 tokens, and an expert is worth (1 + count)² / (1 + tokens since its last use); the most
worthy are in 8 bits (`lab/qmixed.py sets`; the code prompt's routing from the recording of the same prompt, the
prose prompt's from the first run above). Its share is of the reply's own picks (`share`, from each run's `--learn`).

```
$PYCPU -I lab/qmixed.py sets $D/routing/reply-picks.bin 1354 $D/set-code 860,1715,2861,4007
$PYCPU -I lab/qmixed.py sets $D/x4-prose-picks.bin 46 $D/set-prose 860,1715,2861,4007
bash $D/follow.sh m1715 experts $D/set-code-1715.bin $D/set-prose-1715.bin          # one rig job
```

| experts in 8 bits | of the reply's picks, code; prose (by their places' weight) | code: the same top token; KL(8-bit ‖ run) | prose |
|---|---|---|---|
| none | 0; 0 | 242 of 249; 2.27e-2 | 240 of 249; 1.73e-2 |
| 1,715: VRAM's room for them | 54.8%; 28.4% (59.3%; 30.7%) | 241 of 249; 1.47e-2 | 242 of 249; 9.31e-3 |
| all: the 8-bit file | 100% | 249 of 249; 0 | 249 of 249; 0 |

The 1,715 row rests on widened experts as the first mix does (above, "Where the distance comes from"); its first
row is the same distance from the 4-bit side. The sets of 860, 2,861 and 4,007 were made (41.2%, 65.2% and 71.9%
of the code reply's picks; 18.2%, 39.1% and 47.1% of prose's) and not run. A third of the remaining distance on code and a half on prose went with the first
1,715; how the rest falls with the share is not measured.

**What it costs.** A replay of recorded routing (`lab/qmixed.py replay`: `lab/qahead.py`'s holdings, the store's
way, with the set pinned: its first experts in VRAM, the rest in RAM, the remaining room of each tier in 4-bit
experts kept by today's rules; a miss read from the 4-bit file), on the code reply's 250 written tokens and on the
four recorded texts of `results/archive/placement-history.md` (copied into `$D/routing/`; prompts of 1,000, the reply's 1,354,
then 1,000 written). The clock: the GPU's fixed part, a VRAM expert's and a CPU expert's time by packing
(`results/files.md`: 5.4 and 11.85 us, 43.85 and 87.1 us), and for each layer that misses n experts a wait of
FIXED + n × the expert's MB × PER_MB. `qahead`'s drive is the earlier fit (0.23 ms and 0.47 ms a 4-bit expert);
`fitted` takes FIXED, PER_MB and the GPU's fixed part from the two files' measured code replies: 1.34 ms a layer
that waits, 0.17 ms a 4-bit expert (0.32 an 8-bit one), 10.25 ms. Today's drive is slow to a lone read and fast to
many at once.

```
$PYCPU -I lab/qmixed.py $D replay reply 250                         # 90 s, one thread, no rig
$PYCPU -I lab/qmixed.py $D replay python,prose,chat,reply 1000      # 7 minutes
```

| the code reply, 250 tokens | in 8 bits | reads a token | `qahead`'s clock | `fitted` | measured |
|---|---|---|---|---|---|
| the 4-bit file (VRAM 3,310, RAM 8,642) | 0 | 22.8 | 29.6 tok/s | 23.3 tok/s | 21.59 tok/s, 20.3 reads |
| the 8-bit file (1,715, 4,584) | all | 55.8 | 11.2 | 11.5 | 11.26, 57.3 reads |
| 8-bit fixed tensors, no 8-bit experts (VRAM 3,239) | 0 | 22.9 | 29.4 | 23.2 | |
| 860 of the set in VRAM (VRAM 1,615 more in 4 bits) | 40.3% | 23.5 | 27.3 | 21.8 | |
| 1,715 in VRAM (no 4-bit expert there) | 54.0% | 25.6 | 24.9 | 20.1 | |
| 1,715 in VRAM, 1,146 in RAM | 64.5% | 31.1 | 22.0 | 17.9 | |
| 1,715 in VRAM, 2,292 in RAM | 71.4% | 37.6 | 19.8 | 16.1 | |
| 1,146 in RAM, none in VRAM | 46.0% | 26.1 | 19.0 | 16.0 | |

The clock is fitted on the first two rows, so they say little of it; `qahead`'s drive, fitted on another day's, is
37% fast on the 4-bit file (today's drive gave a lone read half of what it gave then: `results/archive/placement-history.md`).
Held out, on the prose reply (its routing from the runs above), the fitted clock gives 21.0 tok/s for the 19.00
measured on the 4-bit file and 9.8 for 9.36 on the 8-bit one: the drive's part within a millisecond (26.3 ms for
26.5, 65.0 for 64.2), the CPU's short by 4.5 and 6 ms (2 ms on code). So it is 2 to 11% fast, most of it in the
CPU's part, and in the same direction for every row.

```
$PYCPU -I lab/qmixed.py $D check $D/routing/reply-picks.bin:0:1604 $D/x8f-code-picks.bin $D/x4-prose-picks.bin $D/x8f-prose-picks.bin
```

Over 1,000 written tokens (`fitted`; reads a token in brackets):

| | python | prose | chat | reply |
|---|---|---|---|---|
| no 8-bit experts | 25.5 tok/s (16.3) | 26.6 (15.3) | 18.8 (28.6) | 21.5 (24.8) |
| 860 in VRAM | 12.5% in 8 bits, 23.2 tok/s | 33.0%, 23.7 | 16.5%, 17.3 | 24.8%, 19.7 |
| 1,715 in VRAM | 19.3%, 19.3 | 44.1%, 21.2 | 25.3%, 15.4 | 36.5%, 17.4 |
| 1,715 in VRAM, 1,146 in RAM | 27.9%, 16.9 | 55.9%, 18.4 | 33.8%, 13.6 | 47.4%, 15.4 |
| the 8-bit file | 10.9 (57.8) | 10.9 (55.2) | 8.5 (89.7) | 10.0 (69.7) |

- **The best split for a speed is VRAM first.** For each speed, the most picks in 8 bits come from the set in VRAM;
  an 8-bit expert in RAM costs the CPU twice a 4-bit one's time and RAM 1.9 times its room, and gives fewer picks
  for the speed lost (46.0% at 16.0 tok/s from RAM, 64.5% at 17.9 from VRAM and RAM).
- **A set chosen before the reply holds less as the text goes on**: 54% of the code reply's first 250 tokens, 37%
  of the first 1,000; on the other texts 19 to 44% for VRAM's room. A pinned set cannot follow the text.
- **The hot set itself in 8 bits follows it**: VRAM's room (1,715) kept by the hot set's rules as they are (the
  plan, the prompt's trades, two moves a token), RAM's 8,642 and the misses in 4 bits. It holds 55.9% of the code
  reply's picks at 19.7 tok/s, and over 1,000 tokens 43.8%, 48.0%, 35.6% and 45.8% (python, prose, chat, reply)
  at 20.6, 21.1, 15.7 and 17.7 tok/s, where no 8-bit experts give 25.5, 26.6, 18.8 and 21.5: **15 to 21% slower
  for 36 to 56% of the picks.** A move or a trade then reads the expert's 8-bit copy from the drive (5.2 MB, not
  waited for; the replay does not charge it, nor the prompt's trades, about 2,000 experts after a long prompt).
- At VRAM's room in 8 bits, measured with a set chosen before the reply (above), that removes a third (code) to a
  half (prose) of the distance that the 8-bit always-used tensors leave.

```
$PYCPU -I lab/qmixed.py $D hot      # the hot set in 8 bits; 2 minutes, one thread
```

### Not tested

- **Quality.** No task was answered with any of these mixes; every distance is on two kept replies of 250 tokens,
  teacher-forced on the 4-bit file's tokens, one run each.
- The expert sets of 860, 2,861 and 4,007 on the engine; a set that follows the text (moves into an 8-bit hot set)
  on the engine or in the replay.
- The replay's 8-bit routing: the pure 8-bit file's replay takes the 4-bit file's routing (it has no recording of
  its own; the engine read 57.3 experts a token where the replay counts 55.8).
- `KEYHOLE_FIXED8` with `KEYHOLE_LEND`, with pictures, in a session of Claude Code (two sessions in the app
  ran after: `results/archive/clients-history.md`, "Three more sessions in the app, and the first shed in one"); never
  waiting with the switch at 131,072 on prose; why the prompt read 6% slower with the head and the switch.
- No control was run.

## Swift-Qwen4-35B-A3B against the stock model

What was run for [docs/qwen4-35b.md](../docs/qwen4-35b.md), section 11, on 2026-12-19, on `rig.json`'s PC (Radeon RX
7900 GRE 16 GB, driver 32.0.32031.5009; Ryzen 7 7800X3D; 32 GB of DDR5; Windows 11). The engine was release 0.1.20's
code (commit `49815913`, built 2026-12-18; the release's own commit after it changed only the version numbers). `E` is
that engine, `M` the models' folder, `F` `engine/fixtures`, `HEAD4Q` the stock model's 4-bit drafting head
(`$M/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf`). The two files:

- **stock**: unsloth's UD-IQ4_XS, `$M/Qwen4-35B-A3B-UD-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, the word
  `qwen4-35b-iq4xs`;
- **Swift**: ukisai's `$M/Swift-Qwen4-35B-A3B-GGUF/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf` (revision `13978aa0`
  of `ukisai/Swift-Qwen4-35B-A3B-GGUF`), the word `qwen4-35b-swift`.

Its six other files that the app offers (Q8_0, Q5_K_M, Q4_K_M, Q4_K_XL, Q5_K_XL, Q6_K_XL) were not downloaded: their
headers were read from their first 12 MB and compared with unsloth's ("The headers").

### What holds today

- Swift's file is UD-IQ4_XS's recipe: `engine inspect` counts the same tensors of each packing in both, and its second
  file is UD-IQ4_XS's byte for byte. The app starts it with the same flags and variables as UD-IQ4_XS, and the stock
  model's head and vision file fit it.
- Its six other files are unsloth's recipes too: each first file's header holds the same 911 tensors as unsloth's file of
  the same packing, each of the same packing and shape, and the same bytes of data; each second file is unsloth's byte
  for byte by its SHA-256.
- It reads as fast as the stock file, and each load held as many experts in VRAM.
- On "Measure this PC"'s writing run it wrote 322 to 324 tok/s where the stock file wrote 264 to 265, 5.28 tokens a pass
  against 4.22. That is the two texts, not the models: from about its 550th token Swift's text repeats one pattern,
  while the stock model's reply ends at its 298th token and the run writes unrelated files after it.
- On each model's own reply, cut before either ends, the stock head drafts as well for Swift as for the stock model:
  3.33 tokens a pass on both on the first 290 tokens written most likely, 223 tok/s against 220 and 221. Drawn at the
  model's own settings with one seed, 2.97 tokens a pass against 3.14.
- Not checked: the model's answers and its publisher's figures, a session, long contexts, a gate hash (end of page).

### Measure this PC's runs, in turn

"Measure this PC" (`app/bench.mjs`) measures the stock model's own files alone, so its two runs were built from its
functions for both words (`runArgs` of `app/engine/modes.mjs`'s `plan` at a context of 32,768, the RAM `app/fit.mjs`
gives this PC, 10 GB) and run by hand, one rig job each, in the order stock, Swift, Swift, stock. Both words gave the
same variables and flags but the file:

```
export KEYHOLE_SPARE_GB=0.6 KEYHOLE_SAMPLING=model KEYHOLE_REJECT=1 KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 \
    KEYHOLE_FEW=1 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=32768 KEYHOLE_HEAD_SEEN=4096 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 KEYHOLE_WARM=share KEYHOLE_PARK=2
# writing: the code prompt (1,354 tokens) read, then 3,000 tokens, each the most likely
bash rig.sh WHO 180 $E run FILE $F/qwen4-35b-warm-wiki-1200.bin $F/qwen-code-prompt.bin --tokens 3000 --ctx 32768 --ram-gb 10 --head $HEAD4Q --draft 8
# reading: 1,200 tokens of an article in pieces of 300, then 32 written
bash rig.sh WHO 180 $E run FILE $F/qwen4-35b-warm-wiki-1200.bin $F/qwen4-35b-wiki-1200.bin --tokens 32 --ctx 32768 --ram-gb 10 --head $HEAD4Q --draft 8 --batch 300
```

The writing run's lines (`loaded in`, `prompt`, `written`, `expert reads`, `with the head`):

| Run | Loaded: experts in VRAM | Code prompt read, tok/s | Written, tok/s | Tokens a pass | Drafts made, kept | The written tokens' picks: VRAM, RAM, SSD |
|---|---:|---:|---:|---:|---|---|
| 1 stock | 6,156 | 944.32 | 265.12 | 4.22 | 2,806, 2,289 (81.6%) | 95.9%, 4.0%, 0.1% |
| 2 Swift | 6,156 | 990.63 | 323.71 | 5.28 | 2,855, 2,432 (85.2%) | 96.4%, 3.6%, 0.1% |
| 3 Swift | 6,156 | 990.74 | 321.84 | 5.28 | 2,855, 2,432 (85.2%) | 96.4%, 3.6%, 0.1% |
| 4 stock | 6,156 | 943.59 | 263.62 | 4.22 | 2,806, 2,289 (81.6%) | 95.9%, 4.0%, 0.1% |

The reading run's:

| Run | Loaded: experts in VRAM | The article in pieces of 300, tok/s | Its picks from VRAM | Its 32 tokens: tokens a pass, drafts made, kept |
|---|---:|---:|---:|---|
| 1 stock | 6,472 | 984.44 | 99.8% | 6.40, 34, 27 |
| 2 Swift | 6,472 | 987.65 | 99.8% | 6.40, 34, 27 |
| 3 Swift | 6,472 | 982.35 | 99.8% | 6.40, 34, 27 |
| 4 stock | 6,472 | 976.10 | 99.8% | 6.40, 34, 27 |

Each model wrote the same tokens in both its runs, and both models the same 32 after the article (the `written:` lists
compared). The code prompt read 5% faster on Swift in these runs, but not in the short runs below (stock 827 to 941,
Swift 900 to 932, two engines a job): not explained, and not taken as a difference.

**What the 3,000 tokens are.** The two texts part at their 54th token. The stock model's reply ends at its 298th token
(`<|endoftext|>`, token 248044); a run does not stop there, and the rest is other files (a Java class, a React
component). Swift's text has no end in 3,000 tokens; from about its 550th token (1,778 of the text's 9,754 characters)
it repeats one pattern, functions whose names and argument lists grow by one word each time, which the head and the
copies from the context draft easily. So the writing speeds and tokens a pass above are of two different texts, mostly
not replies, and do not say that Swift writes faster.

### Each model's own reply

The same writing run cut before either reply ends or repeats itself: 290 tokens, each the most likely (the stock
model's reply ends at its 298th), and 270 drawn at the model's own settings with seed 1 (the stock model's drawn reply
ends at its 278th). Both in one rig job a model, in the order stock, Swift, Swift, stock:

```
bash rig.sh WHO 180 bash -c '$E run FILE ... --tokens 290 --ctx 32768 --ram-gb 10 --head $HEAD4Q --draft 8;
    $E run FILE ... --tokens 270 --ctx 32768 --ram-gb 10 --head $HEAD4Q --draft 8 --temperature 1.0 --top-p 0.95 --top-k 20 --seed 1'
```

| Run | Most likely, 290: tok/s | Tokens a pass | Drafts made, kept | Drawn, 270: tok/s | Tokens a pass | Drafts made, kept | Of them by rejection sampling, made, kept |
|---|---:|---:|---|---:|---:|---|---|
| 1 stock | 220.42 | 3.33 | 281, 203 (72.2%) | 236.01 | 3.14 | 215, 184 (85.6%) | 191, 164 |
| 2 Swift | 223.46 | 3.33 | 270, 203 (75.2%) | 212.71 | 2.97 | 236, 179 (75.8%) | 169, 131 |
| 3 Swift | 223.34 | 3.33 | 270, 203 (75.2%) | 214.02 | 2.97 | 236, 179 (75.8%) | 169, 131 |
| 4 stock | 221.13 | 3.33 | 281, 203 (72.2%) | 217.69 | 3.14 | 215, 184 (85.6%) | 191, 164 |

VRAM served 96.4% of the stock model's written picks and 96.5% of Swift's most likely, 96.7% and 96.2% drawn. Neither
reply reached its end in these tokens. The most likely texts part at their 54th token, the drawn ones at their 13th.
The two drawn runs of the stock model took 1.1 and 1.2 s for the same tokens and passes (236.01 and 217.69 tok/s):
replies this short time to a tenth of a second, so only the tokens a pass are compared here.

**What did not work.** A first drawn run of 3,000 tokens on the stock file (340.40 tok/s, 5.48 tokens a pass) ended its
reply at its 278th token and then wrote a list of imports that differ by a number each, which drafts as easily as
Swift's repeated pattern: that is why the drawn runs above stop at 270 tokens, and it was not run on Swift.

### Its publisher's own distances (2026-12-21)

The records here have no distance of Swift's files from an 8-bit file of its own: only its IQ4_XS file is on this PC.
Its publisher's card has one for every file, and the app's catalog takes those for the Models screen, under their own
name (`kld` in `app/models/catalog.mjs`; the screen's column reads "From BF16"). The card at the revision the catalog
pins:

```
curl -sL https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/13978aa0c053a7fc10fd10b8e68daf6bb4627f10/README.md
```

Its section "Quantization Quality: Full 18-Quant KLD (vs Swift BF16 Parent)" says how they were made: `llama-perplexity
--kl-divergence` against the BF16 parent, WikiText-2's test set, 100 chunks of 512 tokens. The seven files the catalog
lists:

| File | Mean KLD from BF16 | Same most likely token |
|---|---|---|
| Q8_0 | 0.026738 ± 0.000461 | 93.46% |
| Q6_K_XL | 0.029099 ± 0.000507 | 93.21% |
| Q5_K_XL | 0.033635 ± 0.000620 | 92.67% |
| Q5_K_M | 0.034657 ± 0.000584 | 92.31% |
| Q4_K_XL | 0.045778 ± 0.000855 | 91.35% |
| Q4_K_M | 0.048831 ± 0.000829 | 90.70% |
| IQ4_XS | 0.066827 ± 0.001114 | 89.28% |

They are another yardstick than the stock files' `kl` ([quality.md](#how-far-from-the-8-bit-file), "How far from the 8-bit file"): that one
counts from the 8-bit file, on 250 tokens after a code prompt, by this engine; these count from the BF16 parent, on
WikiText-2, by llama.cpp, and put the 8-bit file itself at 0.027. So the two are never set side by side, and the
page's "nearest the 8-bit file" does not read these. Not checked: none of these numbers was made again here.

### Not checked

- Swift's six other files beyond their headers: none was downloaded, loaded or run, and their tensors' bytes were not
  read.

- The model's answers, and its publisher's figures (Terminal-Bench 2.1, LiveCodeBench, GPQA-D, MMLU-Pro, the shorter
  thinking): no task was given to it here.
- A session in the app, and contexts past 32,768 (the app's own default reaches 262,144 with the old keys in RAM,
  `KEYHOLE_KVRAM`); the speeds of a long session.
- A gate hash of its own, and pictures through the stock vision file (only `inspect`'s `fits`).
- Other seeds; the stock 8-bit head on it (the app takes the 4-bit copy where it is made).
- The app's own start of it: the words' flags and variables were compared with UD-IQ4_XS's (`app/tests/app.mjs`,
  `chat.sh`'s dry line beside `node app/engine/modes.mjs`), and these runs used them, but no start from the app's
  window was made with the real engine.

## Qwen3.8-Flash-Next: numbers

### Never waiting for the SSD: 28 to 30 tok/s, and how far it is from exact

While writing, a pick whose expert is in neither VRAM nor RAM does not wait for the SSD:
the best expert that memory holds stands in for it with its own weight, the missing one is
read behind and is held from the next token on; only a layer's heaviest missing pick is
waited for. Prompts stay exact. `--no-wait 0` on `run`, `chat` and `serve`
(`--stand 0|1|2`, `--wait-heaviest N`, `--wanted W` for the rule's other forms); the word
`qwen` of `chat.sh`, `code.sh` and the launcher window (`qwen-exact` is exact). The
repeats, 2026-11-25, one rig job a text.

The mode's check is its distance from exact on the same tokens: an exact run keeps the 250
tokens it writes and their logits, and the mode then writes those tokens.

```
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 250 --ctx 32768 --save KEPT.bin          (prose: C/qwen-ref/prose-tokens.bin)
$E run MFLASH WARMQ C/qwen-engine/code.bin --ctx 32768 --follow KEPT.bin --no-wait 0
```

| 250 tokens after | exact, tok/s | never waiting, tok/s | the same most likely token | KL | a token never waiting, ms: GPU, CPU, SSD |
|---|---|---|---|---|---|
| the code prompt (1,354 tokens) | 19.1 | **29.5** | 96.4% of 249 | 2.3e-2 | 21.0, 10.3, 2.0 |
| the prose prompt (46 tokens) | 17.6 | **28.3** | 92.8% | 2.9e-2 | 18.6, 14.2, 2.0 |

The rule was chosen by measurement (not repeated, the same check; KL after the code
prompt, after the prose prompt):

| what stands in for a missing expert | KL, code | KL, prose | cost in speed |
|---|---|---|---|
| the best held expert, its own weight (the older model's rule) | 2.3e-2 | 6.2e-2 | |
| nothing, the other nine rescaled | 5.2e-2 | 6.1e-2 | |
| nothing, weights as they were | 3.4e-2 | 5.7e-2 | |
| the best held, and the layer's heaviest missing pick waited for (**the default**) | 2.3e-2 to 2.5e-2 | 2.6e-2 | 3% |
| the best held, the three heaviest waited for | 1.3e-2 | 2.6e-2 | 9% |

- **Half as fast again**: the SSD's 21 to 24 ms a token fall to 2. The GPU's part is now
  the largest (19 to 21 ms), then the CPU's experts (10 to 14).
- **How far**: the most likely token is exact's at 93 to 96% of positions, and the KL of 2
  to 3e-2 is the upper end of what llama.cpp's own rounding gives on this model (4e-4 to
  3e-2 a position). Whether answers suffer is for tasks to say (below).
- The mode's counters agree with the replay of recorded routing (`lab/qnowait.py`): 0.9 to
  1.1 waits a token for the heaviest (replay: 1.1), 6.4 to 6.9% of picks stood in for
  (6.6%).
- Through the server (`code.sh`'s second half with `--no-wait 0`): Claude
  Code reads the note and answers from it; replies at 20.8 and 23.9 tok/s where exact
  wrote 12 to 12.6 and 17.5 to 18; `engine chat`: a 238-token reply at 25.3 tok/s.
- **Repeatable when the hot set is the same** (corrected the same evening; an earlier
  version of this line said the mode does not repeat). The runs that differed (232 and
  231 of 249; an exact batch with moves 5e-13 apart) had been started with `--vram-gb 9`,
  which pins nothing at a context of 32,768: VRAM has room for about 7 GB of experts
  there, so the hot set was whatever fitted at that load, one expert more or less. With a
  pin that holds (`--vram-gb 7`: 2,531 experts) two runs give the same bits layer by
  layer, 2,398 moves included (: 2,989 lines of `KEYHOLE_TRACE`, the same),
  and never waiting too (the pair at 6.5 GB): an expert counts as held from the
  moment its read starts, not from when it arrives. In daily use the hot set is not
  pinned, so two sessions differ in their last bits, as two loads always did.
- A prompt's embedding rows are now read on 16 handles at once: the 1,354-token prompt at
  123 tok/s (from 100).

### Tasks answered by the big model (a small check)

Five tasks at each of three efforts through `engine serve`, exact, temperature 0, the
prompts llama.cpp's server would send (`servecheck`: 15 of 15); the runs are in
`results/archive/quality-history.md`. The same five tasks the control answered at effort low.

| 5 tasks | solved | tokens written | seconds a task |
|---|---|---|---|
| Qwen3.8-Flash-Next on our engine, exact, low | 5 | 2,983 | 34.4 |
| exact, medium | 5 | 3,826 | 40.9 |
| exact, high | 5 | 2,849 | 35.5 |
| never waiting, low | 5 | 2,953 | 24.8 |
| never waiting, medium | 5 | 3,922 | 30.7 |
| never waiting, high | 5 | 2,955 | 25.3 |
| the control on llama.cpp, low (stored) | 5 | 2,957 | 19.5 |

- **All thirty right, and never waiting gave the final answer exact gave in all fifteen**
  (fourteen of its replies differ in their text). The stored replies, scored
  again: the same. Its seconds leave out the 4 to 5 s the yardstick spends putting RAM
  and VRAM back before a request, which a chat never pays.
- Never waiting takes 25 to 29% less time for the same answers: replies at 25 to 30 tok/s
  against 15 to 23, no shorter.
- The two models write as many tokens for these tasks, and the control writes them at 31
  tok/s: at equal seconds the big model does not win here (25 s a task at best against
  19.5). These tasks do not separate the two models' answers at all.
- Effort makes little difference on these tasks (on a code question `engine chat` wrote
  73 tokens at low against 395 at Claude Code's own effort).
- One run of each mode; never waiting's replies are one sample each.

## Qwen3.8-Flash-Next from its 8-bit file

### The finding: the 4 bits move the output further than the engine's modes do

Three distances, all measured on the same two kept replies, 250 tokens each written by the 4-bit
file in exact mode: code after a 1,354-token code prompt, and prose after a 46-token one. The
second run reads those tokens and predicts again (teacher-forced), and is compared position by
position over the 249 after the first.

| | what is compared | the same most likely token: code; prose | KL: code; prose |
|---|---|---|---|
| **the 4-bit file against the 8-bit file** | both exact; the 8-bit file's predictions against the 4-bit file's | 234 of 249 (94.0%); 226 of 249 (90.8%) | 8.04e-2; 3.74e-2 |
| never waiting (`qwen`) against exact | both on the 4-bit file | 240 to 244 of 249; 233 of 249 | 1.5e-2; 2.7e-2 |
| the lighter weights of `qwen-lean`, under exact routing | both on the 4-bit file | 241 of 249; 241 of 249 | 1.37e-2; 7.48e-3 |

(The first row is this record, "How far the 4-bit file is from the 8-bit"; the other two are from
`docs/modes.md`, `results/writing.md` and `results/quality.md`. KL is KL(4-bit exact ‖
the other) on average; the other way round the first row is 7.92e-2 and 3.77e-2. For scale,
llama.cpp's 8-bit rounding of activations was 4.4e-2 to 4.9e-2 from the exact model on other texts
of 400 tokens, with another most likely token at 6 to 8% of positions: `results/quality.md`.)

The 8-bit file picks another most likely token at 6.0% of the code reply's positions and 9.2% of
the prose reply's. Most of those are not near ties: at 9 of the 15 on code and 10 of the 23 on
prose, the 8-bit file's first token leads its second by more than 0.3 nats.

**What this does not show.** It is a distance between two outputs, not a quality. No task was
answered or scored with either file for this record, and a distance says nothing about which
file answers better. The 8-bit file is Q8_0 itself, not the model's own weights: how far it is
from those was not measured. Two texts, one run each.

### How far the 4-bit file is from the 8-bit

The same two runs of the 8-bit file, against the 4-bit file's kept runs, as `run --follow` says it
(KL(4-bit ‖ 8-bit) at each position but the first), and both ways from the two kept files
(`--save` keeps the 8-bit file's predictions on the same tokens; a short script over the two):

| the kept reply | the same most likely token | KL(4-bit ‖ 8-bit), mean and largest | KL(8-bit ‖ 4-bit) | where the top token differs, the 8-bit file's first token leads its second by more than 0.3 nats |
|---|---|---|---|---|
| code, after 1,354 tokens | 234 of 249 (94.0%) | 8.04e-2, 2.83 | 7.92e-2, 2.95 | 9 of 15 positions |
| prose, after 46 tokens | 226 of 249 (90.8%) | 3.74e-2, 1.30 | 3.77e-2, 1.67 | 10 of 23 |

The 4-bit file's own run of the same, as a check on the kept files: 249 of 249 and KL 5.38e-12
(code), 249 of 249 and 6.37e-13 (prose): they are what this build computes. "The finding", at the
top, sets these beside the engine's modes.

### Not tested

- **Quality.** No task was answered or scored with the 8-bit file; the distances above are on two
  texts of 250 tokens, one run each, teacher-forced on the 4-bit file's tokens. The 8-bit file
  writing its own text was not compared with anything.
- `qwen-q8` at a context above 32,768 (`KEYHOLE_CTX`), and with the switch `KEYHOLE_LEND` (the
  batch's rows lent to experts): the lent rows lay out by the store's expert size, and an 8-bit
  expert is a whole number of pages (1,275) as their layout asks, but no run was made.
- The head with the 8-bit file: it now reads its own experts at their own size, but it was not
  run; `qwen-q8` leaves it out.
- Never waiting (`--no-wait 0`) on the 8-bit file; a session of Claude Code on it; a picture (the
  chat window's run served it with the vision file, and no picture was sent).
- `verify --batch 2` to `8` on the 8-bit file (a token at a time and `--batch 46` give the same hash).
- The original weights: how far the 8-bit file is from them.
- No control was run.

## The GPU's part of a written token, kernel by kernel

### What a token that never waits still waits for

Never waiting, a layer's heaviest wanted expert is waited for if memory lacks it. In a
real session that wait is 4.9 to 5.1 ms of a written token of 34: the largest thing
on the CPU's side that is not at a floor. PICK's rule got a share (main 70f375e): of the
`--wait-heaviest N` heaviest wanted, those are waited for whose weight among the ten is at
least `--wait-share S`; the default is the rule as it was, to the bit (a trace of 2,989 lines
the same, `e4-trace.txt`; `kbench rewrites picks`).

The tables are in `results/drafting.md` (the record of them): against exact on 250 tokens
after each of three prompts no rule but "none" stands apart from the default, and the session
writes a fifth faster under the rules that wait 2 ms or less. **What decided against them is
what the model then does:** replies of a session's eight that ran to their 384 tokens without
a call, by run (`e2-session-*.txt`, `d9-*`, `c6-session.txt`):

| rule | ms of a token waited | replies cut, by run |
|---|---|---|
| the heaviest, always (the default) | 4.9 to 5.1 | 0, 0, 1, 1, 1 |
| any of the ten at least 0.12 | 6.5 | 1 |
| any at least 0.20 | 3.3 | 0 |
| any at least 0.16 | 2.2 | 3 |
| the heaviest if at least 0.16 | 1.3 to 1.6 | 5, 3 (and the run: 5) |
| any at least 0.25 | 1.2 | 4 |
| none | 0.5 to 0.7 | 2, 6 |

0 or 1 in all 7 runs of the rules that wait 3.3 ms or more, 2 to 6 in all 7 runs of those that
wait 2.2 ms or less. "The heaviest if at least 0.16", tried by hand, left
the model worse; it is out of the launchers, and the engine's flags stay. The task
yardstick under three rules was not run to its end: the one rule that kept the script on
course ("any at least 0.20") gained 3% in one session run, inside a session's spread. Its four
tasks sent under the default before the hand test were all solved (`t1-tasks-default.jsonl`:
2,879 tokens, 26.0 s a task).

**What a session run can and cannot show** (a steadier yardstick?):
- Two runs of one build under one rule wrote 1,053 and 1,218 tokens (and 1,302 an hour
  before): the replies part at the second request (82 tokens for 81) and go their own ways
  from there. The session's tok/s is then a mix of other replies, and thinking writes faster
  a token than calls.
- What repeats: the first request (98 tokens in every run of the default, 30.8 and 31.4
  tok/s) and the third (384 tokens in every run, 25.8 and 25.9); and the clocks, which
  `KEYHOLE_TIMES=1` now prints in a server before each prompt: the GPU's clock a token 31.41
  and 31.65 ms, the experts that are there 11.60 and 11.78, waiting for reads 5.11 and 4.92.
- So for a gain under 5%: the clocks on a reply with the hot set pinned, the builds in turn in
  one job; in a session, the third request and the clocks, not the session's tok/s.

## A LoRA adapter merged at the load (`KEYHOLE_LORA`)

### How far it moves the output, beside the card

The two kept replies of `docs/modes.md` (250 tokens each, written by the 4-bit file in exact mode: code after the
1,354-token code prompt, prose after the 46-token one), followed in exact mode with the adapter (one rig job for
both), and a run without it as the floor (in the speed job below):

```
KEYHOLE_LORA=$A $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --follow $C/qwen-engine/lead-exact-code-250.bin --save $L/exact-code-lora.bin
KEYHOLE_LORA=$A $E run $MFLASH $WARMQ $C/qwen-ref/prose-tokens.bin --ctx 32768 --ram-gb 24 --follow $C/qwen-engine/lead-exact-prose-250.bin --save $L/exact-prose-lora.bin
$E run $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --follow $C/qwen-engine/lead-exact-code-250.bin
$PYCPU -I lab/qmixed.py compare $C/qwen-engine/lead-exact-code-250.bin $L/exact-code-lora.bin     # and the same for prose
```

| against the model without the adapter, exact | the same most likely token | KL(without ‖ with) | KL(with ‖ without) |
|---|---|---|---|
| the code reply, with the adapter | 240 of 249 (96.4%) | 2.70e-2 | 2.59e-2 |
| the prose reply, with the adapter | 238 of 249 (95.6%) | 1.09e-2 | 1.21e-2 |
| the code reply, without it (the floor) | 249 of 249 | 6.3e-12 | |
| the card: WikiText-2, llama-perplexity on a Q5_K_XL file | 93.7% | 0.040 (KLD) | |

- **The same order of size as the card's**, on other texts and another file of the model: the merge is neither
  nothing (that gives the floor) nor of another scale. A distance cannot tell a sign: that the change is added, as
  llama.cpp adds B·(A·x), is in the source the merge follows; its orientation is fixed by the shapes (none of these
  tensors is square) and checked by `cargo test`'s bytes made by hand (a pair that changes one column). Of the
  positions that differ, the model without the adapter led its second choice by more than 0.3 nats at 6 of 9
  (code) and 3 of 11 (prose).
- The card's texts are WikiText-2's; these are the model's own replies, which it predicts with more confidence.

## unsloth's GGUF files of Qwen4-35B-A3B on the engine: the gate, the distance from the 8-bit file, the speeds

### How far from the 8-bit file

As `results/writing.md` measures the IQ4_NL-experts file: the 8-bit file's exact run kept, 250
tokens after the code prompt and after the prose prompt, the most likely token, no head, and each
file following it. The IQ4_NL-experts file again beside them, as the control of the same kept runs:

```
$E run $MQ4 engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --save KEPT.bin
$E run FILE engine/fixtures/qwen4-35b-warm-wiki-1200.bin engine/fixtures/qwen-code-prompt.bin --tokens 250 --ctx 32768 --ram-gb 24 --follow KEPT.bin
```

(and `engine/fixtures/qwen-ref-prose-tokens.bin` for prose)

| file | experts' bytes | code: the same most likely token, KL | prose |
|---|---|---|---|
| IQ4_NL experts (the control) | 18.1 GB | 240 of 249 (96.4%), 1.37e-2 | 243 (97.6%), 3.86e-2 |
| UD-IQ4_XS | 17.4 GB | 240 (96.4%), 1.77e-2 | 242 (97.2%), 3.64e-2 |
| UD-Q4_K_M | 20.2 GB | 239 (96.0%), 1.20e-2 | 241 (96.8%), 3.41e-2 |
| UD-Q5_K_M | 23.6 GB | 243 (97.6%), 5.90e-3 | 242 (97.2%), 2.01e-2 |

UD-Q4_K_M is a little closer to the 8-bit file than the IQ4_NL-experts file by the KL (12% on
both texts), UD-Q5_K_M half as far, and UD-IQ4_XS about as far (29% further on code, 6% nearer on
prose). The shares of the same token move by a token or two in 249
and tell them apart less. The control's own record (`results/writing.md`) has 96.8% and 1.68e-2
on code: the 8-bit file's kept code run differs from that day's.
