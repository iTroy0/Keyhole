# Where things stood: Qwen4-35B-A3B, to release 0.1.7

The Qwen4-35B-A3B section of [../../docs/benchmarks.md](../../docs/benchmarks.md) as it was on 2026-12-10, kept as written: the rounds of 2026-12-05 to
2026-12-10 one after another, each with its builds and tables. The page itself now holds release 0.1.8's numbers only.
Links were moved to this folder; nothing else was changed.

## Qwen4-35B-A3B (as of 2026-12-10)

Flash-Next's architecture smaller: 40 layers of 256 experts, 35 billion weights; its record is
[../writing.md](../writing.md#qwen4-35b-a3b-on-the-engine-the-gate-and-the-first-speeds), its files [../files.md](../files.md#unsloths-gguf-files-of-qwen4-35b-a3b-on-the-engine-the-gate-the-distance-from-the-8-bit-file-the-speeds) (unsloth's) and [../files.md](../files.md#downloaded-models).
The numbers below are single runs of the most likely token, a context of 32,768 unless a line says
otherwise.

**0.1.5** (2026-12-09; the release's engine as the app starts each file, [vs-llamacpp-history.md](vs-llamacpp-history.md#keyhole-015-writing-3000-tokens-2026-12-09), "Keyhole
0.1.5"): UD-IQ4_XS writes the code prompt's 3,000-token reply at **244.37 and 243.76 tok/s** and reads that prompt at
957.24 and 934.09; a 100,000-token prompt is read at **1,219.30 tok/s** on UD-IQ4_XS and 1,308.08 on the
4-bit-experts file (a context of 131,072).

**Since 0.1.7** (2026-12-10): on the K-quant files a prompt's piece of 64 to 511 positions computes its VRAM experts by
expert, as a long piece does, and keeps a step's bits (the gates' hashes below, also with the path forced from 9
positions, and by position and by expert the same hash where every piece trades experts). On UD-IQ4_XS with the app's
switches the wiki text read in pieces of 150 went from 557.39 and 556.66 to 667.85 and 668.21 tok/s (559.55 and 559.91
to 674.30 and 674.26 at a context of 262,144 with the old keys in RAM), and the code prompt in pieces of 300 from 420.85
and 419.49 to 542.20 and 542.15, the same text written after each: the rate a tool's result of some hundred tokens is
read at in a session ([reading-history.md](reading-history.md#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10), "A short piece's experts by expert, with a step's bits"). On the
4-bit-experts and the 8-bit file, whose step adds the down of all of a position's experts in one sum, only gate and up
go by expert (2026-12-11): the 4-bit-experts file read the wiki text in pieces of 300 at 918.96 and 923.08 tok/s for
825.29 and 827.24, the 8-bit file at 740.09 for 679.89, their gates' hashes the same, by position and by expert the
same hash where every piece trades, and Flash-Next's gate as before ([../reading.md](../reading.md#the-4-bit-experts-and-8-bit-files-short-pieces-gate-and-up-by-expert-with-a-steps-bits-2026-12-11), "The 4-bit-experts
and 8-bit files' short pieces"). Where a reply's text is drawn,
`KEYHOLE_REJECT=1` (off in the engine unless set; `chat.sh` and the app set it for Qwen4-35B-A3B's exact words with the
head since 2026-12-11) keeps the head's drafts by rejection sampling: some 2.5% more written on the same passes, and
another text for a seed ([../drafting.md](../drafting.md#the-heads-drafts-kept-by-rejection-sampling-built-some-25-on-the-same-passes-inside-the-spread-of-direct-runs-2026-12-10), "The head's drafts kept by rejection sampling,
built").

**The gate.** Each file against the lab's 32-bit reference of its own weights, `verify ... --vram-gb 9
--still`, a token at a time and as a batch: the 8-bit file all 1,840 picks the lab's, the same most
likely token at 46 of 46, KL −1.2e-9, hash `c01cb1a95f03ab1d`; the 4-bit-experts file KL 1.3e-9,
`7b1ae35bde8da98a`; unsloth's UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS
`ccedd55e2892fec9`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL
`0327825f23a1ce3d` (the commands: [CONTRIBUTING.md](../../CONTRIBUTING.md), "The gates"; the results:
[exactness-history.md](exactness-history.md#the-gate-2), "The gate", [../exactness.md](../exactness.md#the-gate), "The gate").

**Each file's speed, like for like** (every file writes the same 600 tokens, the IQ4_NL-experts file's
reply after the code prompt, with the head and the 4-bit word's settings, in one sitting;
[writing-history.md](writing-history.md#the-cpus-experts-of-several-inputs-and-an-avx2-path-2026-12-05-evening), "The CPU's experts of several inputs, and an AVX2 path"), with the file's mean
KL from the 8-bit file on the code reply:

| File | Written, tok/s | Experts in VRAM | VRAM's share of the written picks | Mean KL from the 8-bit file |
|---|---|---|---|---|
| IQ4_NL experts (made on this PC) | 133.87 | 5,558 | 88.3% | 1.37e-2 |
| UD-IQ4_XS | 134.91 | 6,024 | 90.2% | 1.77e-2 |
| UD-Q4_K_M | 118.21 | 4,276 | 81.0% | 1.20e-2 |
| UD-Q4_K_XL | 119.24 | 4,328 | 81.7% | 9.44e-3 |
| UD-Q5_K_M | 114.99 | 4,355 | 82.1% | 5.90e-3 |
| UD-Q5_K_XL | 106.47 | 3,811 | 78.6% | 4.70e-3 |
| UD-Q6_K_XL | 103.76 | 3,810 | 78.6% | 5.38e-3 |

The K-quant files lose to the IQ4_NL file for two reasons the record gives: VRAM holds fewer and larger
experts, and the CPU's experts take 2.4 to 3.2 ms a written token for its 1.4.

Since 2026-12-06 a slot of VRAM is as large as its layer's expert, not the file's largest: UD-Q4_K_M,
UD-Q4_K_XL and UD-Q5_K_XL, whose experts differ in size by layer, hold more of them. After the
session-like prompt at a context of 65,536, following one kept text: UD-Q4_K_M 4,838 experts in VRAM
for 4,143 and 95.18 and 97.07 tok/s for 89.70 and 92.14; UD-Q4_K_XL 4,635 for 4,197 and 99.94 for 91.66
([../placement.md](../placement.md#slots-of-each-layers-size-5-to-9-on-the-files-whose-experts-differ-by-layer-2026-12-06), "Slots of each layer's size"). The table above was measured before it.

**Reading and writing after the round of 2026-12-06** (the 4-bit-experts file; the build before against
the build after, in turn, both following one kept drawn text of 600 tokens after the session-like prompt
of 10,000, a context of 65,536; [writing-history.md](writing-history.md#a-round-on-reading-and-writing-848-toks-read-5-more-written-like-for-like-2026-12-06), "A round on reading and writing"):

| | Written, tok/s | Read, tok/s | RAM's share of the written picks |
|---|---|---|---|
| before, 5,410 experts in VRAM | 102.27, 102.58 | 799.29, 800.03 | 9.5% |
| after | 107.51 | 848.05 | 7.1% |
| before, 3,955 experts in VRAM (`--vram-gb 7`, as a long context leaves it) | 97.16, 97.20 | 784.93, 785.56 | 17.1% |
| after | 102.37, 102.50 | 827.82, 827.84 | 12.4% |

What went in: a prompt's read no longer waits for the next piece's n-gram rows nor for RAM's room; an
expert's move no longer holds a pass up, and a step moves up to 8; a checking run's commands are made
ahead; the VRAM experts' kernels take their levels from workgroup memory. The kept text has few drafts
(1.41 tokens a pass); a drawn text with more (2.20 a pass) was written at 131.28 tok/s before and 139.11
and 137.55 after all but the moves. A scripted session of eight requests against the server took 13.0 s
for 13.6 (6.6 s of it reading, 6.3 writing). What limits a written token now: a pass's first position
costs 11.3 ms and each further one 2 to 3, and after its picks a pass waits for the CPU's experts at
RAM's rate. Comparing two builds' writing needs one text followed by both: a text depends on which
experts VRAM holds, and that on the GPU memory free at the load.

**A long read at a full context's load** (2026-12-08, 16-bit keys, a context of 262,144, `--vram-gb 3.361`, one run
each; [reading-history.md](reading-history.md#a-long-read-deep-in-a-context-the-scratch-from-ram-the-indexers-scores-the-k-quant-experts-2026-12-08), "A long read deep in a context"): UD-IQ4_XS read the first 100,000 tokens of this
repository's text at **1,059.98 tok/s** where main `306a229` read them at 838.37, and 120,000 at 1,037.83; the
4-bit-experts file read 140,000 at 1,070.39 for the 996.52 of the build before the indexer's scores of a long run had a
kernel of their own. What went in: UD-IQ4_XS's scratch laid out by the GPU from RAM; the scratch sized so that the
CPU's predicted time is no longer than the GPU's; the store's RAM given to the scratch as the GPU takes it; the CPU
taking VRAM's experts where a pair waits for the GPU; the indexer's scores of a long run in a kernel of their own
(21.83 ms a layer to 4.40 at 261,120 positions, the same words); UD-IQ4_XS's experts by expert a thread a row (two
thirds of the time, the same sums). UD-IQ4_XS's pair-layer now grows from 46 to 50 ms over 120,000 positions where it
grew from 57 to 64 over 100,000; the GPU's part up to the picks is two thirds of it.

**After the fifth round of 2026-12-08, with the drafting head of 2026-12-07** (the 4-bit-experts file, the chat prompt
of 10,000 tokens and 600 tokens drawn, one kept text followed by both builds, the head's 4-bit copy made of its new
release in both; the build before the round, `13057a4`'s engine, with the spare of 1.2 GB it was run with, against
`da90ee6` with the 0.6 GB the launchers and the app now leave; A B A B in one rig job, with the command of
[../drafting.md](../drafting.md#the-drafting-head-of-2026-12-07-7-to-14-more-written-where-the-text-is-drawn-2026-12-08), "The drafting head of 2026-12-07", and `KEYHOLE_SPARE_GB` as below):

| | experts in VRAM at the load | Written, tok/s | Read, tok/s |
|---|---|---|---|
| `13057a4`, spare 1.2 GB | 4,970 | 152.04, 151.77 | 1,019.31, 1,015.18 |
| `da90ee6`, spare 0.6 GB | 5,160 | **158.06, 157.75** | **1,033.17, 1,029.84** |

Written 3.9% faster and read 1.4% faster. The round's three parts: a written pass's weights read into the card's cache
beside the kernels that wait ([../writing.md](../writing.md#weights-read-into-the-cards-cache-beside-the-kernels-that-wait-5-off-the-layers-up-to-their-picks-2026-12-08), "Weights read into the card's cache"), the VRAM a session
takes made at the load and the spare that follows ([../placement.md](../placement.md#another-programs-gpu-memory-beside-the-engine-and-how-an-engine-ends), sections 6 and 7), and the CPU's
K-quant experts in tiles, for unsloth's files ([../files.md](../files.md#unsloths-gguf-files-of-qwen4-35b-a3b-on-the-engine-the-gate-the-distance-from-the-8-bit-file-the-speeds)). The new head itself writes drawn text 7 to 14%
faster than the one before it ([../drafting.md](../drafting.md#the-drafting-head-of-2026-12-07-7-to-14-more-written-where-the-text-is-drawn-2026-12-08), "The drafting head of 2026-12-07"). Every gate printed
its hash on `da90ee6`, but the going-back gate (CONTRIBUTING.md) once in 23 runs: its first run gave "the same bits at
0 of 9 rows" and `566e9443fe2b84f3`, after a job of the 4-bit-experts file; the 22 runs after it, three of them after
such a job, gave `2ccb92608d152a86`, as did 6 runs of the build before the round, and one each of the round's
branches alone and of `da90ee6` with `KEYHOLE_FETCH=0` or `KEYHOLE_ONE_PASS=0`. Repeated in one process
(`back --trials`) it parted in none of 64 trials alone and in 6 of 113 with 12 busy loops on the CPU, each time
at a layer whose CPU sums before it were the same, once with the GPU's copy of the layer before's sum other than
the CPU wrote it. The sum goes into VRAM over the card's BAR and the event that tells the GPU is set in RAM: the
engine now reads the sum's last word back before setting it, and 68 trials under the same load all held, at no
cost to the 35B's written speed beyond the runs' spread ([../long-context.md](../long-context.md#the-going-back-gates-rare-failure)).

**Reading and writing after the fourth round of 2026-12-07** (the same file and text; the round's start `8b63c8f`
against `2442db6`, A B A in one job a load; [writing-history.md](writing-history.md#a-fourth-round-on-reading-and-writing-106-more-written-at-a-full-contexts-load-like-for-like-2026-12-07-morning), "A fourth round on reading and writing";
every gate holds its hash):

| | Written, tok/s | Read, tok/s |
|---|---|---|
| `8b63c8f`, 5,356 experts in VRAM | 110.72 | 1,030.07 |
| `2442db6` | 114.73, 114.72 | 1,028.06, 1,026.98 |
| `8b63c8f`, the 1,899 experts a full context of 262,144 leaves VRAM (16-bit keys) | 92.02 | 897.97 |
| `2442db6` | 102.21, 101.64 | 898.80, 898.42 |

A tool result of 256 to 1,024 tokens reads 28 to 35% faster at a full context's load; a long read there is 7.6% faster
once the GPU has taken the store's RAM, some 5 s into the first such read (`KEYHOLE_SCRATCH_RAM=0` turns it off).

**Reading and writing after the second round of 2026-12-06** (the same file, the first round's build
`97ceee3` against `4963b5f`, in turn, the same kept text followed; [reading-history.md](reading-history.md#a-second-round-on-reading-and-writing-1029-toks-read-2-more-written-like-for-like-2026-12-06-night), "A second
round on reading and writing"; every change keeps the sums and their order, and every gate its hash):

| | Written, tok/s | Read, tok/s |
|---|---|---|
| the first round's build, 5,404 experts in VRAM | 106.99, 107.48 | 846.67, 845.24 |
| the second round's | 109.81, 109.66, 109.97 | 1,028.95, 1,029.94, 1,026.11 |
| the first round's, 3,955 experts (`--vram-gb 7`) | 101.89, 102.84 | 805.25, 823.88 |
| the second round's | 104.01, 104.97 | 975.96, 1,015.42 |
| the first round's, the 1,899 experts a full context of 262,144 leaves VRAM (16-bit keys) | 90.28, 91.03 | 666.31, 658.10 |
| the second round's | 91.83, 92.61 | 823.13, 838.99 |

A prompt of 100,000 tokens is read in 100.8 s, 992 tok/s, for 122.8 s, 814; a scripted session of eight
requests takes 11.7 to 11.8 s for 13.0 to 13.1 (reading 5.4 to 5.5 s for 6.7). What went in: a piece's
attention by key head and two more of its kernels, the CPU's product of an expert in tiles of the first-level
cache, a prompt's moves off the read's path, three of a pass's fixed costs, and a served request's
conversation no longer encoded whole (79 ms a request at 250,000 tokens, now 5). The read went 22 to 26%
faster and the written reply 2%: a written token is bound by its pass's layers on the GPU (6.1 ms of a pass
of one position's 11.0) and, at a full context, by the CPU's experts at RAM's rate (the reply 16% slower
there than at the word's load, the read 19%). Of unsloth's files at a full context UD-IQ4_XS wrote 90 tok/s
and read at 792, UD-Q4_K_XL (with 21 GB of RAM, which the launcher now locks for it and UD-Q4_K_M past a
context of 131,072) 79 and 640; the 4-bit-experts file 92 and 831
([reading-history.md](reading-history.md#a-context-of-262144-with-16-bit-keys), "A context of 262,144 with 16-bit keys").

**Longer replies on the 4-bit and 8-bit files** (600 tokens, the head; [writing-history.md](writing-history.md#after-the-ninth-kernel-pass-and-drafts-copied-from-the-context-770-ms-a-token-on-code-2026-12-04),
"After the ninth kernel pass and drafts copied from the context", on `4d5c1ad`, a context of 65,536):

| Word | After the code prompt | After the session-like prompt |
|---|---|---|
| 4-bit experts (`qwen4-35b-q4`: the 4-bit head, one piece, the head's list, 16 GB of RAM) | 131.12 tok/s | 109.73 |
| 8-bit (`qwen4-35b-exact`: the 8-bit head, 24 GB of RAM) | 103.73 | 81.36 |

On the same build a file written again (`engine/fixtures/qwen4-35b-copy-again.bin`) goes at 267.94 tok/s
and an edit's old lines at 255.04, where drafts are copied from the context; a scripted Claude Code
session wrote 1,018 tokens at 154.2 tok/s. A real session through the app on the 4-bit word on
2026-12-04 (20 requests, 31,096 tokens): 115.84 tok/s ([../writing.md](../writing.md#qwen4-35b-a3b-on-the-engine-the-gate-and-the-first-speeds)). Before the
copied drafts and the kernels' later passes the 4-bit word wrote 98 to 120 tok/s
([writing-history.md](writing-history.md#the-experts-in-4-bits-and-what-a-pass-needs-98-to-120-toks-2026-12-04), "The experts in 4 bits"), and the 8-bit file 66 to 77.

**What a long context costs a token.** The keys and values of a full context take the room of experts
that VRAM would hold: at a context of 262,144 with 16-bit keys, 3,020 of the 4,934 experts a load put
in VRAM are where the keys go and leave as the context fills. A real session of 262 requests wrote 269,694
tokens at 119.43 tok/s: 130.60 under 16k tokens of prompt, 115.22 from 100k, 108.6 for the 42 requests of
200,000 tokens or more; the GPU's own layers grew 0.19 ms a token across that range, its wait for the
CPU's experts 0.81 and the CPU's experts 1.19 ([long-context-history.md](long-context-history.md#what-a-long-context-costs-a-token-the-experts-the-keys-push-out-of-vram-2026-12-05), "What a long context costs
a token"). With 16-bit keys at 120,000 positions: 89.47 tok/s for 80.06 with 32-bit ones, the same most
likely token at 237 of 249 and KL 8.31e-3 ("16-bit keys and values at 120,000 positions"); the engine
holds them in 16 bits past a context of 131,072 (`KEYHOLE_KV16`, set by the app and by `chat.sh`). Keeping
the old keys in RAM, exact, gained nothing on balance as first built; built again to cost nothing until the context
passes its cache of 81,920 positions, with a pool of only the blocks the cache does not hold, a reply's passes at
230,000 positions are some 10% shorter for the same prompt speed, even at 128,000, some 2% slower at 96,000
(`KEYHOLE_KVRAM=1`, which Qwen4-35B-A3B's exact modes set past a context of 131,072; [../long-context.md](../long-context.md#ported-free-below-its-cache-and-a-pool-of-the-blocks-it-does-not-hold-2026-12-10), "Ported"). Where VRAM
holds a full context's 1,899 experts, the GPU's cache warm-up now reads the next layer's weights while it waits for
the CPU's experts, in the runs where the CPU computes a fifth of the picks or more (`KEYHOLE_WARM=share`, which the
4-bit and 5-bit words set): 4.4 and 5.5% more written there in two jobs, no loss at the word's load
([../writing.md](../writing.md#the-cache-warm-up-where-vram-holds-few-experts-5-more-written-at-a-full-contexts-load-2026-12-07), "The cache warm-up where VRAM holds few experts").

**Where its experts sit.** In the 4-bit word VRAM holds about 5,000 of the 10,240 experts (5,400 at a context of
32,768 with the word's settings) and serves 86 to 93% of a token's picks, and 16 GB of RAM holds every other expert, so no token
reads the drive; the CPU computes the rest at RAM's rate (28.6 us an expert in the session of
2026-12-04). In the 8-bit word VRAM holds 2,680 to 3,225 experts, 24 GB of RAM holds 7,154, and a written
token read 0.0 to 0.7 experts from the drive ([writing-history.md](writing-history.md#speeds), "Speeds"; the 4-bit word's
figures in "The experts in 4 bits" and [docs/qwen4-35b.md](../../docs/qwen4-35b.md), section 9).

**The AVX2 path.** A processor without AVX-512 computes the CPU's experts with AVX2 kernels that give the
same bits (every gate above prints the same hash). Forced on this PC (`KEYHOLE_SIMD=avx2`), the 4-bit word
wrote 136.07 and 134.02 tok/s for 142.25 and 142.49, and Flash-Next's default mode 61.79 for 63.69
([../cards.md](../cards.md#the-cpus-kernels-with-avx2-the-same-bits-3-to-5-slower-on-the-reference-pc)). A processor without AVX-512 was not tried.

**Not re-checked here:** the files on tasks or in a session of the app, never waiting's distance from
exact on the K-quant files, and the 8-bit and unsloth files' gates at a long context
([../writing.md](../writing.md#qwen4-35b-a3b-on-the-engine-the-gate-and-the-first-speeds) and [files-history.md](files-history.md#not-checked), "Not checked").

