# Reading a prompt: history

Records that later ones replaced, of what was taken out or did not pay, and of older releases, as they were written; only their links
follow the pages. What holds now is in [reading.md](../reading.md).

## Where a prompt's time goes, and what could halve it

**Status:** A study of where a prompt's time goes (2026-11-26), written as measurement with nothing built, then extended. Where its first sections say a lever was not built, the later sections report what was: see "The batch's rows lent to experts" and, for the drive after the file was written anew, "The file written anew" and "The drive by read size" (2026-11-29). Numbers of the day: [../../docs/benchmarks.md](../../docs/benchmarks.md).

In this file: [In short](#in-short) · [The ranked list](#3-the-ranked-list) · [The batch's rows lent to experts](#the-batchs-rows-lent-to-experts-2026-11-27) · [The file written anew](../placement.md#the-file-written-anew) · [The drive by read size](../placement.md#the-drive-by-read-size-one-matrix-a-read-stays-2026-11-29) · [Two pieces a layer at a time](../reading.md#two-pieces-a-layer-at-a-time-2026-12-04) · [Qwen4-35B-A3B's read: the GPU's part](#qwen4-35b-a3bs-read-the-gpus-part-2026-12-04) · [A long piece's products on the card's matrix units](../reading.md#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09) · [A long piece's delta rule by chunks](../reading.md#a-long-pieces-delta-rule-by-chunks-2026-12-12) · [A session's reads after its replies](../reading.md#a-sessions-reads-after-its-replies-2026-12-14)

A study of 2026-11-26. A prompt is read in
pieces of up to 1,024 positions; the kernel work of the last two days went into a written token. The
question: where a piece's time goes, and what each way of making it shorter would give, cost and risk.
Nothing was built: every run is main's engine as built at 18:15 (main 2d2c8fd's code, `208bb6e` now).
Outputs are in `results/cache/qwen-read/` (not shipped) (a1 to a4 the runs; `run.sh` holds every
engine run's command, `drive.py` splits a run's SSD log by piece, `route.py` counts what pieces of each
size pick; `session-*.txt` are a real session's count lines, below). Every number is one run.

### What holds today

How the engine reads a prompt as it stands (release 0.1.8, 2026-12-11), in the order a piece goes. The sections below
are appended by date; where two disagree the later one holds, and the table after this section gives each one's standing.

**The cut.** Pieces of up to 1,024 positions (`--batch`). Two pieces of 512 or more go through the layers as a pair, the
GPU on one piece's layer up to its picks while the CPU computes the other's experts, the drive reading a layer's experts
once for both: the default since 2026-12-04 (`KEYHOLE_PAIRS=0` off), Flash-Next's 12,500-token read 24 to 25% shorter
([2026-12-04](../reading.md#two-pieces-a-layer-at-a-time-2026-12-04)); a server's call carries a pair, so checkpoints come every 2,048
positions. A shorter piece of 32 or more goes as its two halves, one half's CPU experts under the other's layer
(`KEYHOLE_HALVES_FROM=N`, 0: none; [2026-12-06](#what-a-session-reads-2026-12-06)); from 2026-12-07 to 2026-12-14 one that trades
too, which now goes alone where it is long.

**The path, by length** (a piece read as halves counts a half's positions). Up to 8 positions: as a step goes
(`step_inner`). 9 to 63: the VRAM experts position by position, with a step's bits. 64 to 511: by expert, each expert's
rows read once for the positions that picked it, a step's bits still (`KEYHOLE_BY_EXPERT_FROM=N`, 0: by position); a K-quant
file's on AMD's cards from 32, or 24 in halves, and with a piece's K-quant products and delta rule in faster kernels, the
same bits ([2026-12-22](../reading.md#short-pieces-in-the-experts-form-and-long-pieces-in-f32-2026-12-22)): all of
the experts' work on unsloth's K-quant files, UD-IQ4_XS in pieces of 300 at 798.32 tok/s for 524.19
([2026-12-10](#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10)), gate and up alone on the 4-bit-experts and
8-bit files, 3.8 to 10.0% on the first ([2026-12-11](../reading.md#the-4-bit-experts-and-8-bit-files-short-pieces-gate-and-up-by-expert-with-a-steps-bits-2026-12-11));
Flash-Next keeps the way by position. 512 or more, a long piece: the VRAM experts by expert; RAM's most picked through a
scratch the GPU lays out from RAM, as many as leave the CPU no longer than the GPU (`KEYHOLE_BALANCE=0`: from 32
positions), the RAM taken at the first long piece and the CPU's K-quant experts priced by their bytes, so that unsloth's
files with Q6_K get it too ([2026-12-13](../reading.md#ud-q5_k_ms-long-read-the-scratch-from-ram-and-the-balance-2026-12-13)); where a pair waits for the GPU and RAM holds every expert VRAM lacks, the CPU takes VRAM's experts that RAM
holds (`KEYHOLE_VRAM_CPU=0`); the indexer's scores in a kernel of their own (`KEYHOLE_LONG_SCORES=0`); UD-IQ4_XS's
experts a thread a row (`KEYHOLE_KQ_ROWS=0`; [2026-12-08](#a-long-read-deep-in-a-context-the-scratch-from-ram-the-indexers-scores-the-k-quant-experts-2026-12-08)).
On Qwen4-35B-A3B the dense products (but the output matrix) and the experts by expert (but UD-IQ4_XS's) go on the
matrix units (`KEYHOLE_MMA=0` off, `KEYHOLE_MMA_FROM=N`, 512), +13.2 to +24.2% on 50,000 tokens at a full context's load
([2026-12-09](../reading.md#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09)); on RDNA3's and RDNA4's cards all but Q8_0's longest rows,
and the K-quants' experts, are faster in f32 off them (`KEYHOLE_MMA_FLOATS=0`: on them; [2026-12-22](../reading.md#short-pieces-in-the-experts-form-and-long-pieces-in-f32-2026-12-22));
Flash-Next is started with `KEYHOLE_MMA=0`.
A long piece's delta rule goes by chunks of 32 positions, every chunk's own part at once, and a pair's balance prices the
GPU's layer at what it then takes (`KEYHOLE_DELTA_CHUNK=0` off, `KEYHOLE_DELTA_CHUNK_FROM=N`, 512): 50,000 tokens at a
full context's load +17.0% on UD-IQ4_XS and +7.9% on the 4-bit-experts file; UD-Q5_K_M, whose pairs wait for the
CPU's experts, no faster in the last pairs ([2026-12-12](../reading.md#a-long-pieces-delta-rule-by-chunks-2026-12-12)). Its walk
and prep hold fewer registers and less workgroup memory, so that the card runs more of their workgroups at once: 0.79
and 0.46 ms a layer-piece of 2,048 for 1.04 and 0.63, the same words
([2026-12-19](../reading.md#a-long-pieces-delta-rule-with-every-workgroup-at-once-and-where-the-attentions-time-goes-2026-12-19)).
**Its trades.** A piece of 1,024 positions trades experts between RAM and VRAM, a shorter one nothing, where RAM holds
every expert VRAM lacks (`--trades N`; elsewhere from 256); the experts written tokens used keep their places
(`KEYHOLE_WRITTEN=rank`: ranked first by their written uses), and the others trade by the piece's picks for a lead of a
64th of its positions (`KEYHOLE_PICKS_LEAD=2`: of 2). A long piece that trades goes alone (`KEYHOLE_TRADING_HALVES=1`: as its halves), and a long
piece's scratch experts in RAM the GPU does not reach go through the copy engine as the file has them
(`KEYHOLE_SCRATCH_RAW=0`): reads after a reply 8.4% shorter in a cycle of them on UD-Q5_K_M, a fresh 50,000 tokens 8.2%
faster, and in real sessions the reads 6.4% shorter on UD-IQ4_XS and 7.8% on UD-Q5_K_M on the same mix of reads
([2026-12-14](../reading.md#a-sessions-reads-after-its-replies-2026-12-14)).
A long piece's last bits are not a step's: its sums follow what RAM holds and how the work is split. A piece that trades
has its moves copied by the card's copy engine beside the queue's work, the layer's next experts waiting on the GPU for
them (`KEYHOLE_READ_MOVES_DMA=0` off): UD-Q5_K_M's 50,000 tokens at a full context's load +3.6%, a pair's layer 1.6 ms
shorter ([2026-12-12](../reading.md#a-long-pieces-moves-by-the-copy-engine-2026-12-12)).

**The speeds that stand**, release 0.1.8 as the app starts each file ([../../docs/benchmarks.md](../../docs/benchmarks.md); [vs-llamacpp-history.md](vs-llamacpp-history.md#keyhole-018-three-of-unsloths-files-2026-12-11)),
tok/s for UD-IQ4_XS, UD-Q4_K_XL and UD-Q6_K_XL: 1,200 tokens in pieces of 150, 669.40, 827.90 and 814.14; in pieces of
300, 818.39, 865.48 and 788.45; 100,000 tokens at a context of 131,072, 1,276.57, 1,230.12 and 1,158.04. A scripted
session: 9.2 s on UD-IQ4_XS, 4.5 of it reading. Not measured on 0.1.8, this record's latest: the 4-bit-experts and 8-bit
files in pieces of 300, 908.38 and 740.09 (2026-12-11); 50,000 tokens at a full context's load (16-bit keys, 262,144),
the 4-bit-experts file 1,317.58 (2026-12-09). Flash-Next's code prompt:
last on 0.1.5's engine, 190.36 with the CPU's VRAM experts limited as they now are (2026-12-09).

**Deep in a context**, at a full context's load, UD-IQ4_XS's pair-layer took 46.3-46.9 ms at the start of 100,000 tokens
and 48.2-49.8 at the end, where before 2026-12-08's six changes it went from 56.9-58.5 to 63.1-64.5. **Right after a
load** a read waits for the drive, since RAM's experts are still being read from it: the code prompt at 998.97 tok/s on
0.1.8 ([writing-history.md](writing-history.md#where-a-written-passs-time-goes-on-release-018-2026-12-11), "Where a written pass's time goes on release 0.1.8"). The embedding table (515 MB)
is read during the load, where a process's first call paid 207 to 225 ms (2026-12-06); where VRAM holds under a third of
the experts, the first long piece has the driver take the store's RAM, some 5 s, its pairs 4 to 5% slower meanwhile.

**Measured and not built or not kept**: batches of 2,048 as the default, 176.5 tok/s for 150.7 but 247 experts out of
VRAM; `KEYHOLE_LEND`, reads 17 to 26% shorter but the exact reply after one 3.7 to 6.0% slower ([the refill](#the-refill-that-leaves-ram-whole));
the scratch from 8 positions, Flash-Next's code prompt 13.7 s for 12.3, and at 1,899 experts from 16 and 8, 653.97 and
680.40 tok/s for 732.05; neighbouring matrices read together, 1.94 GB/s for 3.61; Flash-Next's experts on the matrix
units, 1.50 and 1.91 µs a pair for 1.12 and 1.15; the step's gate and up looped pair after pair, 685 tok/s for 804; four
pieces a layer at a time, estimated at about 80 s for 133.7. [What a written run would need](#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10)
was priced since and does not pay: down's cost follows its pairs, gate and up gain only from 6 positions ([writing-history.md](writing-history.md#a-written-runs-experts-each-read-once-down-follows-its-pairs-gate-and-up-gain-from-six-positions-2026-12-11-not-built)).

**Overtaken.** The 2026-11-26 study's drive as the floor and its 110.0 tok/s, by [The file written anew](../placement.md#the-file-written-anew)
(145.34); its items 1 and 3 and its 20 ms a layer not timed apart, by "Two pieces a layer at a time" (the GPU's own, 66
to 74 of 70 to 78 ms); the lent rows' first verdict, by [In the launchers' modes](#in-the-launchers-modes); Qwen4-35B-A3B's
read figures, by each later section (668.82 tok/s on 2026-12-04, 847.97 on 2026-12-06); 2026-12-06's short piece by expert, not taken, by 2026-12-10.

**Not checked**: a real session on the 4-bit-experts and 8-bit files' short path, or deep in a context by expert;
Flash-Next by expert; the threshold below halves of 32; on 0.1.8, those files' short reads, Flash-Next and a context of
262,144; why Flash-Next's experts are slower on the matrix units, and whether the units help its read; 254,000 tokens.

### The sections, by date

| Date | Section | Result | Standing |
|---|---|---|---|
| 2026-11-26 | [In short](#in-short) | Flash-Next's piece of 1,024: 111 to 165 ms a layer, the drive busy 73 to 97% | overtaken by "The file written anew" and "Two pieces a layer at a time" |
| 2026-11-26 | [A real session, by its count lines](#a-real-session-by-its-count-lines) | reading 13% of a session, long reads at 138 tok/s | history |
| 2026-11-26 | [1. The split of a piece of 1,024](#1-the-split-of-a-piece-of-1024) | the code prompt at 110.0 tok/s | overtaken by "The file written anew" and "Two pieces a layer at a time" |
| 2026-11-26 | [2. What it could become](#2-what-it-could-become) | batches of 2,048: 176.5 tok/s for 150.7, 247 experts out of VRAM | negative (a flag); the pairs took its place |
| 2026-11-26 | [3. The ranked list](#3-the-ranked-list) | two pieces a layer at a time first, about 102 s for 133.7 | overtaken by "Two pieces a layer at a time" |
| 2026-11-26 | [What is not tested](#what-is-not-tested) | every number one run | history |
| 2026-11-27 | [The batch's rows lent to experts](#the-batchs-rows-lent-to-experts-2026-11-27) | `KEYHOLE_LEND`: the exact reply after a lent read 3.7 to 6.0% slower | negative: a switch no launcher sets |
| 2026-11-29 | [The drive by read size](../placement.md#the-drive-by-read-size-one-matrix-a-read-stays-2026-11-29) | joined reads 1.94 GB/s for 3.61; the file written anew, 145.34 tok/s | holds (joined reads negative) |
| 2026-12-04 | [Two pieces a layer at a time](../reading.md#two-pieces-a-layer-at-a-time-2026-12-04) | a read 24 to 25% shorter | holds: the default |
| 2026-12-04 | [Qwen4-35B-A3B's read: the GPU's part](#qwen4-35b-a3bs-read-the-gpus-part-2026-12-04) | 483.46 to 668.82 tok/s | holds; its numbers overtaken by the later sections |
| 2026-12-06 | [Qwen4-35B-A3B's read by length](#qwen4-35b-a3bs-read-by-length-and-where-a-layer-waits-2026-12-06) | its three changes, the n-gram rows read ahead among them: 800.39 to 847.97 tok/s | holds; its numbers overtaken |
| 2026-12-06 | [What a session reads](#what-a-session-reads-2026-12-06) | halves: a session's reading 6.2 s for 6.7 | holds; its numbers overtaken by 0.1.8's |
| 2026-12-06 | [A read where VRAM holds few experts](#a-read-where-vram-holds-few-experts-2026-12-06) | at 1,899 experts 755.33 tok/s for 727.91 | holds; overtaken by the tiles and the later sections |
| 2026-12-06 | [The CPU's product in tiles](../reading.md#the-cpus-product-of-an-expert-over-its-columns-in-tiles-2026-12-06) | at 1,899 experts 822.29 tok/s for 736.20 | holds |
| 2026-12-08 | [A long read deep in a context](#a-long-read-deep-in-a-context-the-scratch-from-ram-the-indexers-scores-the-k-quant-experts-2026-12-08) | UD-IQ4_XS, 100,000 tokens: 1,059.98 tok/s for 838.37 | holds; its speeds overtaken by the matrix units |
| 2026-12-09 | [A long piece's products on the matrix units](../reading.md#a-long-pieces-products-on-the-cards-matrix-units-2026-12-09) | the 4-bit-experts file 1,317.58 tok/s for 1,116.23 | holds, on Qwen4-35B-A3B |
| 2026-12-09 | [Flash-Next on the 0.1.5 release's engine](#flash-next-on-the-015-releases-engine-the-cpus-vram-experts-and-the-matrix-units-2026-12-09) | the CPU's VRAM experts limited: 190.36 tok/s for 173.39 | holds |
| 2026-12-10 | [A short piece's experts by expert](#a-short-pieces-experts-by-expert-with-a-steps-bits-2026-12-10) | pieces of 300: 798.32 tok/s for 524.19 | holds; its written run priced since, negative |
| 2026-12-11 | [The 4-bit-experts and 8-bit files' short pieces](../reading.md#the-4-bit-experts-and-8-bit-files-short-pieces-gate-and-up-by-expert-with-a-steps-bits-2026-12-11) | pieces of 300: 908.38 tok/s for 825.58 | holds |
| 2026-12-12 | [Even pieces](../reading.md#even-pieces-a-lone-piece-and-a-short-last-one-cut-into-a-pair-2026-12-12) | 1,300 and 1,500 tokens: 906.6 and 966.0 tok/s for 769.2 and 773.0; the code prompt in pieces of 1,024 960.28 for 810.45 | holds |
| 2026-12-12 | [A long piece's moves by the copy engine](../reading.md#a-long-pieces-moves-by-the-copy-engine-2026-12-12) | UD-Q5_K_M's 50,000 tokens: 1,251.41 tok/s for 1,208.35; UD-IQ4_XS +1.4% | holds: the default |
| 2026-12-12 | [A long piece's products on the matrix units: where the time goes](#a-long-pieces-products-on-the-matrix-units-where-the-time-goes-and-the-limbs-made-once-2026-12-12) | limbs made once: Q8_0's and Q5_K's largest product 9.5 and 12.6% faster, Q6_K and IQ4_XS not; some 2% of a read | negative: not taken |
| 2026-12-12 | [A long piece's delta rule by chunks](../reading.md#a-long-pieces-delta-rule-by-chunks-2026-12-12) | 50,000 tokens: UD-IQ4_XS 1,441.09 tok/s for 1,231.47; UD-Q5_K_M no faster | holds: the default |
| 2026-12-13 | [UD-Q5_K_M's long read: the scratch from RAM and the balance](../reading.md#ud-q5_k_ms-long-read-the-scratch-from-ram-and-the-balance-2026-12-13) | a session-shaped 50,000 tokens: UD-Q5_K_M 1,124.1 tok/s for 1,068.3, UD-Q4_K_M 1,329.7 for 1,268.8; UD-IQ4_XS as before | holds: the default |
| 2026-12-13 | [A long piece's moves packed on the copy engine's thread](../reading.md#a-long-pieces-moves-packed-on-the-copy-engines-thread-2026-12-13) | a session-shaped 50,000 tokens: UD-Q5_K_M 1,154.48 and 1,162.71 tok/s for 1,101.10 and 1,108.48, UD-Q4_K_M 1,303.15 for 1,238.12, UD-IQ4_XS 1,344.39 and 1,346.54 for 1,285.52 and 1,297.73 | holds: the default |
| 2026-12-14 | [A session's reads after its replies](../reading.md#a-sessions-reads-after-its-replies-2026-12-14) | after a reply, with the replies written: the cycle's 24 reads 22.28 s for 24.32 on UD-Q5_K_M (reads of 330 and 700 tokens 21 and 19% shorter, a whole pair as before), 20.75 for 22.11 on UD-IQ4_XS; a fresh 50,000 tokens 1,269 tok/s for 1,173; in real sessions, the reads of the session before 6.4% shorter at its speeds by size on UD-IQ4_XS, 7.8% on UD-Q5_K_M | holds: the defaults |
| 2026-12-18 | [A long piece's products on NVIDIA's matrix units](../cards.md#a-long-pieces-products-on-nvidias-matrix-units-the-same-arithmetic-in-products-of-16-x-16-x-32-2026-12-18) | the kernels for int8 products of 16 x 16 x 32, every output the CPU's on this card in NVIDIA's arrangement and on an RTX 3070 Laptop GPU; AMD's kernels word for word as before | on by default on NVIDIA's cards where the load's own check passes: the laptop's read of 8,192 tokens 40% faster |
| 2026-12-19 | [UD-IQ4_XS's experts by expert a thread a row](#ud-iq4_xss-experts-by-expert-a-thread-a-row-a-rows-sums-in-eight-parts-2026-12-19) | 0.298 us a pair for 0.563 in pieces of 2,048, every output the read's kernel's; 100,000 tokens 1,787.65 tok/s for 1,666.05 and 1,686.73; pieces of 150 and 300 3 to 9% faster | on by default on AMD's cards where gate and up are IQ4_XS; slower on the other files' short pieces |
| 2026-12-19 | [A run's products on AMD's units in kernels placed for their threads](../reading.md#a-runs-products-on-amds-units-in-kernels-placed-for-their-threads-2026-12-19) | a layer's fixed products 5.79 us a position at 2,048 positions for 6.74 (-14%), -20% at 512; the 100,000-token read 1,583.56 and 1,591.17 tok/s for 1,522.59 and 1,525.86 | holds: the default on AMD's units |
| 2026-12-19 | [A long read's hand-offs, its convolution and where its time goes kernel by kernel](../reading.md#a-long-reads-hand-offs-its-convolution-and-where-its-time-goes-kernel-by-kernel-2026-12-19) | the CPU's sums into VRAM, the convolution a thread a channel and position, h′ read where the GPU copied it, the guesses left out where they ask for nothing, a piece's rows and the head's over the pool: the long read 1,597.65 and 1,585.77 tok/s for 1,529.94 and 1,525.99, the app's 1,603.53 for 1,546.89; `KEYHOLE_TIMES=3` | holds: the defaults; the copy engine's h′ not kept |
| 2026-12-19 | [A long piece's delta rule with every workgroup at once](../reading.md#a-long-pieces-delta-rule-with-every-workgroup-at-once-and-where-the-attentions-time-goes-2026-12-19) | the walk 0.79 ms a layer-piece of 2,048 for 1.04, the prep 0.46 for 0.63, the same words; the attention's time measured on a real read, not changed | holds: the default |
| 2026-12-19 | [The four sections together](../reading.md#the-four-sections-of-2026-12-19-together) | 100,000 tokens 1,857.82 and 1,856.99 tok/s for 1,531.67 and 1,547.84 (+20.0 to +21.3%), the app's configuration +19.4%, pieces of 150 and 300 +4.9 and +4.5%, UD-Q5_K_M's long read +7.7%, writing as before; every gate as before | holds: the default |
| 2026-12-22 | [Short pieces in the experts' form, and long pieces in f32](../reading.md#short-pieces-in-the-experts-form-and-long-pieces-in-f32-2026-12-22) | on UD-IQ4_XS, UD-Q5_K_M, UD-Q4_K_M and GSQ-RCO Q3_K pieces of 150 19 to 26% faster with the same bits, 16,384 tokens 10 to 25% with other last bits; a chat's reads of 96 and 330 tokens 28 and 21% shorter | holds: the default on AMD's cards, the long pieces' on RDNA3's and, since 2026-12-23, RDNA4's |
| 2026-12-22 | [A prompt's n-gram rows: held, asked for first, and before the experts that leave](../reading.md#a-prompts-n-gram-rows-held-asked-for-first-and-before-the-experts-that-leave-2026-12-22) | a chat's reads of 330 and 700 tokens 7 and 6% shorter, waiting 12 and 33 ms for their rows for 29 and 61; 16,384 tokens 0.5%; where a served long read is slower than `run`'s | holds: the default |
| 2026-12-23 | [The mixers' down products, and a mixer's first two kernels in turns](../reading.md#the-mixers-down-products-each-subgroup-by-itself-and-a-mixers-first-two-kernels-in-turns-2026-12-23) | the down products 30.4 us a position for 40.1 with every bit as before; 16,384 tokens 2,080 tok/s for 2,029 (the mean of nine runs each), 100,000 tokens 0.9% faster | holds: the default on RDNA3's cards |

### In short

- **A piece of 1,024 is three things one after the other, with the drive under all of them**: the
  GPU's fixed part and the read-back of the picks (58 to 64 ms a layer), the moves (0 to 25), the CPU's
  experts (52 to 76); 111 to 165 ms a layer, 5.3 to 7.9 s a piece. The GPU's kernels alone take 37 of
  those 58 to 64 ms (`engine timing`); 20 to 26 ms a layer are the hand-off and the CPU's work on what
  comes back, not timed apart.
- **The drive is the floor, and it is nearly reached.** A piece reads 6,600 to 12,800 experts (18 to 35
  GB) from the SSD at 4.6 to 4.8 GB/s: the drive is busy 73 to 97% of the piece. The code prompt's
  first piece: 7.66 s of 7.93. The records' "SSD 2.4 to 4.6% of the picks" are only the picks whose
  read had not begun when they were wanted: the read-ahead brings the rest into RAM first, and they
  count as RAM's. So anything that makes the GPU or the CPU faster gains at most what the drive leaves:
  0.3 s of the code piece's 7.9, 0.7 to 1.5 s of an encyclopedia piece's 5.2 to 7.0.
- **What moves the floor is reading each expert for more positions.** Batches of up to 2,048 (a flag,
  measured): the 2,743-token text in 15.5 s for 18.2 and 17.7 (176 tok/s for 151 and 155), the code
  prompt in 9.5 s for 12.3 and 12.4 (143 for 110 and 109); the drive read 25% fewer experts in both.
  But it takes 247 experts from VRAM, and over real1 that costs the replies about what
  it gives the reading: not worth it as a default. (Built since, behind a switch: the rows' part past
  1,024 positions holds experts while no longer piece runs, which keeps that read's speed for all but
  13 to 30 experts: "The batch's rows lent to experts", below.)
- **What could halve it**, by these numbers (estimated, nothing built): a piece read layer by layer
  over several pieces of 1,024 positions (the rows stay as they are; each expert read from the drive
  once for all of them), with the GPU's fixed part of one piece under the CPU's experts of another.
  Ranked list and its seconds below. The one to build first is the first half of that: two pieces of
  1,024 a layer at a time, whose gain the batch of 2,048 has already measured (24% of a piece),
  without its VRAM.

### A real session, by its count lines

The server's log (`results/cache/code.log`) holds a line of record for each request
and a line where each piece ends ("now msg_N: read D of F in S s"): counts and seconds only, which is
all that was read of it (`grep -E` on those two forms; `session-requests.txt`, `session-pieces.txt`).
47 requests, context 65,536, `KEYHOLE_IQ4` and `KEYHOLE_KV16` (3,766 experts in VRAM at load):

| reads | requests | tokens | seconds | tok/s |
|---|---|---|---|---|
| fewer than 256 tokens (a tail: one piece that trades nothing, the old way) | 33 | 1,801 | 51.4 | 35 |
| 256 to 1,023 | 7 | 4,286 | 44.5 | 96 |
| 1,024 or more | 7 | 36,924 | 267.7 | 138 |
| all | 47 | 43,011 | **363.5** | 118 |

Writing took 2,358.9 s (86,940 tokens): reading is 13% of the session, and the long reads three
quarters of it. The read of 18,513 tokens after Claude Code compacted the conversation, by piece:
9.5 and 9.3 s for the first two, then 5.7 to 8.2 s (7.0 on average, 146 tok/s) for the next 16 out to
position 18,432, and 3.1 s for the tail of 81. The pieces do not slow as the context grows past 2,050
positions (where the indexer starts choosing). The first request of 1,682 tokens: 8.5 s for its first
1,024 and 7.3 s for the other 658.

### 1. The split of a piece of 1,024

The `read` and `code` words of `results/cache/qwen-read/run.sh` (the `read` word of an earlier study as it
was, plus the SSD log and the routing):

```
KEYHOLE_TIMES=1 KEYHOLE_SSD_LOG=OUT.bin $E run $MFLASH $WARMQ $C/qwen-engine/wiki-tokens.bin --tokens 20 --ctx 32768 --batch 1024 --ram-gb 24 --no-wait 0 --learn ROUTE.bin
KEYHOLE_TIMES=1 KEYHOLE_SSD_LOG=OUT.bin $E run $MFLASH $WARMQ $C/qwen-engine/code.bin      --tokens 20 --ctx 32768 --batch 1024 --ram-gb 24 --no-wait 0 --learn ROUTE.bin
python -I ssdprobe/ssdlog.py OUT.bin          # where the run starts in the log's clock (its longest idle gap)
python -I results/cache/qwen-read/drive.py OUT.bin START SECONDS...    # each piece's reads, from its ms a layer x 48
```

(`a1-split.txt`; the same two runs again in `a2-timing-repeat.txt`: 17.7 s for 18.2 and 12.4 for
12.3, the drive's reads 24,144 for 23,729 and 17,973 for 18,039.) The code prompt's split was already
in the records (`d3-code-mine.txt` of another study: the same build at a context of 65,536, 58.3,
21.6 and 77.6 ms a layer where this run has 59.6, 24.6 and 75.6); what is new is the drive under it
and the text.

| ms a layer (x 48 = the piece) | the text, 0 to 1,024 | the text, 1,024 to 2,048 | the text, 2,048 to 2,743 | the code, 0 to 1,024 | the code, 1,024 to 1,354 |
|---|---|---|---|---|---|
| until the picks are read: the GPU's fixed part, the read-back, the CPU's look at it | 57.6 | 63.5 | 49.5 | 59.6 | 23.5 |
| the moves (and the shared expert's submission) | 0.1 | 9.0 | 5.6 | 24.6 | 0.8 |
| the scratch (RAM's experts that 32 positions or more picked, through the GPU) and VRAM's experts' tables | 1.4 | 5.1 | 1.4 | 5.4 | 0 |
| the CPU's experts, with the waits for the drive | 51.8 | 67.2 | 50.9 | 75.6 | 59.5 |
| a layer | 110.9 | 144.8 | 107.4 | 165.2 | 83.8 |
| the piece, s | 5.32 | 6.95 | 5.16 | 7.93 | 4.02 |
| VRAM's experts on the GPU's clock (by expert) | 16.0 ms, 2.11 us a pair | 15.1, 2.34 | 11.6, 2.38 | 23.2, 3.36 | (the old way) |
| of the piece's picks, VRAM's | 74.0% | 62.7% | 69.9% | 67.4% | |
| the drive: experts read during the piece | 6,737 (18.6 GB) | 9,412 (26.0) | 7,580 (21.0) | 12,819 (35.4) | 5,220 (14.4) |
| the drive busy | 3.86 s, 73% | 5.48, 79% | 4.50, 87% | 7.66, 97% | 3.16, 79% |
| the main thread waited for it | 0.02 s | 0.05 | 0.18 | 1.07 | 1.51 |

The prompts as a whole: the text 2,743 tokens in 18.2 s = 150.7 tok/s, picks VRAM 68.7%, RAM 28.9%,
SSD 2.4%; the code 1,354 in 12.3 s = 110.0 tok/s, picks 67.7%, 27.7%, 4.6%. Experts in VRAM 3,473 (the
budget read 15.61 GB on that load) and 3,570.

- **The GPU's fixed part**: `engine timing $MFLASH $WARMQ --ctx 4096 --batch 1024` (`a2-timing-repeat.txt`):
  a run of 1,024 from position 0 alone takes 2.06 ms a position, of which 0.35 are VRAM's experts the
  old way (a piece of 512 or more computes them by expert instead) and 1.15 the Q8_0 products (2.8 T
  multiply-adds a second, a quarter of the card's fp32 rate); the delta rule 0.28, the IQ4_NL products
  0.29, the attention 0.07, all else 0.11. So 36.5 ms a layer for 1,024 positions, and about 0.9 more
  for the router run ahead on h′ (the guesses); the piece measures 57.6. **The other 20 ms a layer were
  not timed apart.** By reading `piece`: the copies of the picks, h′ and the guesses to RAM (12.7 MB,
  some 0.5 ms), turning 2.6 million words of h′ into floats, and choosing the ten guesses of each of
  1,024 positions (a sort of 512 a position) are all on the main thread, perhaps 7 to 9 ms; the rest
  is not accounted for (the GPU's clock between two layers, its kernels slower after 50 ms idle, or
  something else). At 2,048 positions it is 111.1 ms for some 78 by the kernels: it grows with the
  positions, so it is not a fixed latency. One timing line (GPU timestamps around a piece's first
  submission of a layer, the CPU's clock around the parse and the guesses) would settle it.
- **The CPU's experts**: 2,300 to 2,700 picks a layer outside VRAM and the scratch, 22 to 27 us a pick
  with the expert's read from RAM (45 us, shared by its picks) included: the records' 24. The waits
  for the drive are inside this line: 1 to 4 ms a layer on the text, 22 on the code's first piece.
- **The drive**: 921,600-byte reads, eight in flight, 4.6 to 4.8 GB/s (4.2 to 4.3 in the runs of 2,048, beside
  other work). The read-ahead (the next layer's router on this layer's h′, ten guesses a
  position) asks for 25,858 experts in the text's run, 20,211 of them already in RAM. A piece needs
  about 280 experts a layer that VRAM lacks (`route.py`: the text 278, the code 273, with VRAM holding
  each piece's own most picked); RAM, 8,642 experts for all 48 layers, cannot keep a piece's 13,000:
  as the piece goes through the layers RAM makes room with the layers it is done with, so the next
  piece finds the first layers' experts gone and reads them again.
- **The moves** are worth their time when the text is unlike what VRAM holds: on the code (a warm-up of
  encyclopedia text) VRAM holds 10% of the picks by the warm-up's own choice and 67% after the moves
  (`route.py`, the warm-up's hot set against the piece's own); they cost 1.2 s of the 7.9.
- **A piece under 512 positions goes the old way** (VRAM's experts by position, no scratch) and re-reads
  what the piece before read: the code's last 330 positions take 4.0 s (82 tok/s), 5,220 experts read;
  in the session, 490 positions in 7.7 s and 329 in 6.6.

### 2. What it could become

#### A batch's RAM experts on the GPU

It is half built: a piece of 512 or more sends RAM's experts that 32 positions or more picked
through a scratch to the GPU (qwen4.rs, "A long piece"). The premise, an expert serving about
20 positions in a batch of 1,024, holds for all of a layer's picked experts (26 on the text, 19 on the
code); **for those VRAM lacks it is 7 to 10** (`route.py`, VRAM holding each piece's most picked): of
their picks, 83% (text) and 73% (code) are of experts picked 8 times or more, 14% and 11% of 32 or more.

What an expert costs each way, from these runs and the records: on the CPU 45 us and 17 to 22 us a
pick; through the scratch 0.09 ms of packing on the CPU (from the store into memory the GPU copies
from: the memory's rate, both ways) and 0.096 ms of the GPU's copy (2.76 MB at 28.8 GB/s), then 2.1
to 3.4 us a pick on the GPU. The scratch is packed before the CPU starts its own experts and each round
waits for the copy of the one before, so it is on the layer's path: it pays for an expert of 8 picks
or more on the CPU's side, and the GPU idles 36 to 52 ms a layer while the CPU works.

**Where the scratch's room comes from** is not the question: it lives in the mixers' and the VRAM
experts' rows, idle between a layer's router and the next layer, and holds 32 experts at 1,024
positions (more at 2,048: the rows grow). The 500 MB kept free (`MARGIN`) are for Windows and the
allocator; a batch's rows (620 MB) are what a batch of 2,048 doubles.

**What it can give: the drive's slack, no more.** The code's first piece has 0.3 s of it; the text's
pieces 0.7 to 1.5 s.

**Measured with the switch that exists** (`read:--scratch-from,8 code:--scratch-from,8`,
`a4-scratch8.txt`): RAM's experts of 8 picks or more through the scratch.

| ms a layer | the text's three pieces: from 32 (a1) | from 8 | the code's first piece: from 32 | from 8 |
|---|---|---|---|---|
| until the picks are read | 57.6, 63.5, 49.5 | 49.8, 57.9, 47.3 | 59.6 | 57.9 |
| the scratch: waiting for the GPU's copy before, packing, the rest | 0, 0.9, 0.5; 0.2, 4.1, 0.8; 0, 1.0, 0.4 | 16.0, 17.7, 1.9; 16.3, 23.0, 4.0; 8.0, 13.6, 3.6 | 0, 3.7, 1.7 | 26.4, 22.1, 7.5 |
| the CPU's experts | 51.8, 67.2, 50.9 | 20.6, 30.5, 37.2 | 75.6 | 46.3 |
| a layer | 110.9, 144.8, 107.4 | 106.1, 139.1, 114.1 | 165.2 | 181.5 |
| the prompt | 18.2 s (17.7 the repeat) | 18.1 | 12.3 (12.4) | **13.7** |

The CPU's part falls by 30 to 34 ms a layer and the scratch's takes all of it back. Two things put the
scratch on the layer's path: the CPU packs every scratch expert before it starts its own (0.09 to 0.11
ms each, at the memory's rate), and a round's copy waits in the GPU's one queue behind the layer's VRAM
experts, so the next round's packing waits for it (16 to 26 ms a layer). On the code, where the drive
is the path, it is 11% slower, as the record said of 16 and 8 before. The cure would be RAM the GPU
copies from by itself (the store's 24 GB as `Gpu::host` memory in VRAM's layout, the second pass's
"What a token spends in no layer": no packing, the copy alone), and even then it gives the drive's
slack: not worth its 24 GB in the driver's hands at 1,024. At 2,048 and more an expert serves twice
as many positions and the scratch already pays as it is (the batch of 2,048 below).

One thing this run shows beside its question: "until the picks are read" is 2 to 8 ms a layer shorter
when the GPU computes the scratch's experts while the CPU works. The GPU then idles less before the
next layer's kernels. That fits part of the 20 ms being the GPU's state after 50 ms idle; one run,
a hint and not a measurement.

#### Which experts VRAM holds while a long prompt is read

Every piece of 256 positions or more trades by `standing`: the experts written tokens used, then the
piece's own most picked. After a compaction the read starts from zero and `reset` puts the written
counts back to the seeded ones (none), so the 18,513-token read traded by its own pieces' counts.
That is right for the read itself: the moves are what makes VRAM serve two thirds of a piece's picks
on a text it was not warmed for (the code: 10% by the warm-up's set, 67% after the moves; the moves
cost 1.2 s of 7.9), and on text it was warmed for they cost nothing (0.1 to 9 ms a layer). Trading
only in a read's last piece would save the moves' 0 to 1.2 s a piece and lose that share. No change
priced here gains; what VRAM should hold for the reply after a long read is the hot-set study's
question (`results/archive/placement-history.md`), not the read's.

#### The batch's size

Measured, the same build, both prompts in batches of up to 2,048 (`read:--batch,2048 code:--batch,2048`,
`a3-batch2048.txt`):

| | text, 1,024 (two runs) | text, 2,048 | code, 1,024 (two runs) | code, 2,048 |
|---|---|---|---|---|
| experts in VRAM | 3,473; 3,570 | 3,323 | 3,570 | 3,323 |
| the prompt | 18.2 s, 17.7 | **15.5** | 12.3, 12.4 | **9.5** |
| tok/s | 150.7, 154.8 | 176.5 | 110.0, 109.4 | 143.0 |
| experts read from the drive | 23,729; 24,144 | 17,968 | 18,039; 17,973 | 13,467 |
| the drive busy | 13.8 s; 14.4 | 11.7 | 10.8; 10.8 | 8.6 |

The piece of 2,048 of the text, ms a layer: until the picks 111.1, the moves 3.0, the scratch 20.5,
the CPU's experts 60.3: 195 ms for 2,048 positions where two pieces of 1,024 take 256. The CPU's part
halves because the scratch takes more (experts picked 32 times or more carry 50% of the outside picks
at 2,048, 15% at 1,024). The code as one piece of 1,354: 9.0 s where 7.9 + 4.0 were.

Smaller batches, measured in another study: 512 and 256 read the code at 77.9 and 63.7 tok/s.

**Against the replies**: a batch's rows are 605 KB a position (at 65,536 positions 637: the scores' row
grows with the context), so 2,048 takes 247 experts from VRAM, worth 0.3 to 0.9 ms of a written token by
the records (100 experts are 0.13 to 0.35 ms): 1.3 to 3.7% of the session's 2,359 s of writing, 31 to
87 s, against 20 to 25% of its 268 s of long reads, 54 to 67 s. A wash; not a default. (The written
tokens of the 2,048 runs are not comparable: other work ran beside them, 81 us a call.)

### 3. The ranked list

Seconds on a real session's 18,513-token read (133.7 s; 130.6 of it in 18 pieces of 1,024) and on a first
request of 1,700 tokens (1,682: 15.8 s, a piece of 1,024 and one of 658). Estimates scale each piece
by what the runs above measured; "the same bits" is exact mode's: routing exact and waited for, the
lab's picks, the `--still` gates' hashes unmoved (a piece of fewer than 512 positions keeps a step's
bits; a longer one has given a sum order that follows what RAM holds since the long way was built,
and keeps that).

| | what it could give | cost to build | what could go wrong |
|---|---|---|---|
| **1. Two pieces of 1,024 read a layer at a time** (layer-major: the GPU's fixed part of each, then each expert read and computed once for both; the rows stay at 1,024, the second piece's residual, 40 KB a position, waits in a buffer of its own) | the batch of 2,048's 24% of a piece, without its 247 experts: the 18,513 read 133.7 → about 102 s (−31); the first request 15.8 → about 12 (−3.9, one call of 1,682 as the code's 1,354 measured) | high: `piece` becomes a loop of sub-pieces inside each layer (their own read-backs, the trades by both counts, the indexer's ring and the rows' liveness per sub-piece); the server's `feed` sends two pieces a call, so checkpoints and "read D of F" come every 2,048 | a liveness misread hides where only picks and KL guard; checkpoints twice as far apart (a prompt that differs reads up to 2,047 positions again, not 1,023); the head and pictures run through the same functions |
| **2. The same over four pieces** | `route.py`: experts needed outside VRAM fall from 14.6 a position (1,024) to 10.3 (2,048) and 6.2 (4,096); by the measured share the drive reads (0.6 to 0.85 of what is needed), about half of today's; with the scratch taking 75 to 80% of the outside picks the CPU's part falls again. About 4.1 s per 1,024 positions where the text's middle piece takes 6.95 (the session's pieces 7.0): the 18,513 read about 80 s (−54); the first request as item 1 (1,682 positions are two sub-pieces) | item 1's, with 120 MB more for the waiting residuals (about 45 experts) | as item 1; RAM must hold a layer's 355 outside experts at once (1 GB: it does) |
| **3. The GPU's fixed part under the CPU's experts** (the second sub-piece's or the next layer's GPU work while the CPU computes) | at 1,024 today only the drive's slack: 0.3 s of the code's piece, 0.7 to 1.5 s of the text's; over items 1 and 2, where the drive has room, a layer would take about the larger of the GPU's 75 to 80 ms (fixed part and its experts) and the CPU's 20 to 30: about 3.7 s per 1,024 positions, the 18,513 read about 73 s (−61: **the half**); the first request about 9 s (−7), where the drive's reads for 1,682 positions in one go, some 14,500 experts, take 8.7 s | medium on top of item 1 (two sub-pieces' state in flight, events between them) | the CPU's sums reach the next layer later than they are ready; a CPU expert computed for one sub-piece and again for the other is read from RAM twice (45 us each, cheap) |
| **4. The 20 ms a layer between the GPU's kernels and the picks in hand** | up to 0.96 s a piece of 1,024 where the drive leaves room (the text's pieces, not the code's): the 18,513 read 0 to −17 s | small for the timing line that says what it is; small to medium for the cure (the guesses' sort and h′'s parse over the pool's threads, if that is it) | none to the bits (bookkeeping), if the read-ahead keeps its order |
| **5. RAM's experts of 8 picks or more through the scratch** (`--scratch-from 8`, a flag) | measured: nothing on the text (18.1 s for 18.2 and 17.7), 11% slower on the code (13.7 for 12.3); with RAM the GPU copies from by itself, at most the drive's slack (0.3 to 1.5 s a piece) | none as a flag; high for the RAM the GPU reads (24 GB of `Gpu::host`, a second layout) | the packing and the GPU's one queue put the scratch on the layer's path |
| **6. A tiled kernel for the batch's Q8_0 products** (1.15 of the GPU's 1.71 ms a position, at a quarter of the card's fp32 rate) | about 12 ms a layer per 1,024 (−0.6 s a piece) once items 1 to 3 make the GPU the path; nothing before | medium: a kernel, each output's sum in the step kernel's order (the fma rule) | tiling the inner dimension would break a batch's bits against a step's; the batch's and the step's kernels then differ in code |
| **7. Batches of 2,048 (a flag)** | measured: 24% of a piece, the 18,513 read −31 s, a first request −3.9 s | none | the replies lose 247 experts: 31 to 87 s of the session's writing against 54 to 67 s of its reading |
| **8. Tails (33 reads of fewer than 256 tokens, 51 s of the session)** | nothing found: a tail's expert serves one or two positions, which the CPU computes for less than the GPU's copy alone (45 + 22 us against 96) | | |
| **9. No trades in a long read but its last piece** | negative on text unlike VRAM's (the code's VRAM share 10% for 67%); 0 to 1.2 s a piece saved | | |

**The one I would build first: item 1**, two pieces of 1,024 positions a layer at a time. Of all
the list, it is the only gain that is already measured (the batch of 2,048: 24% of a piece, 25% fewer
reads from the drive), it reaches the code-like reads where the drive leaves nothing for items 3 to
6, and it is the frame that items 2 and 3, which together make the half, are built in. Before it, the
timing line of item 4 (one rig job), since it says what an eighth to a sixth of every piece is. Not before it:
anything that only makes the GPU or the CPU faster at 1,024.

### What is not tested

- **Every number is one run** (the 1,024 runs twice, within 3%). Item 1's to item 3's seconds are
  estimates scaled from the batch of 2,048 and `route.py`'s counts; nothing of them is built. The 4,096
  case's drive reads are a ratio carried over from 1,024 and 2,048, not measured.
- **The real session's configuration** (`KEYHOLE_IQ4`, `KEYHOLE_KV16`, a context of 65,536) was not run: the
  runs are at 32,768 without switches. The session's pieces (7.0 s for 1,024) were taken from its log
  with nothing of its text or its routing, so the drive's share in a session's piece is not known; the
  two texts here bracket it (73 to 97% busy).
- **The 20 ms a layer** in "until the picks are read" are not taken apart (it needs a build; none was
  made).
- **Contexts past 2,743 positions** were not run: the session's pieces out to 18,432 positions (5.7 to
  8.2 s, no slower late than early) are the only evidence that a piece costs the same deep in a context.
- **The bits of items 1 to 3** are argued, not shown: the batch kernels give a step's numbers whatever
  the run's length, and the sub-pieces of a layer would run in the order its pieces run now.
- **A batch of 2,048's replies** were not measured beside other work; their cost is the
  records' rate for experts in VRAM.
- No control was run.

### The batch's rows lent to experts (2026-11-27)

The question: pieces of 2,048 read a long prompt faster, but their rows keep experts out of VRAM for
good ("The batch's size", above). Could the rows' part for positions past 1,024 hold experts while no
long piece runs, give them up when one comes and take them back when the reply starts, and what would
that cost the reply's first tokens? Outputs are in `results/cache/read-lend/` (not shipped); `run.sh`
holds every engine run's command.

#### The batch's size on the engine as it stands

Main 1b7674e, with one line added to `run` (when the reply's 1st, 10th and 50th tokens were written, and
VRAM's share of their picks so far), one rig job each (`a1` to `a4`):

```
KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/wiki-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --no-wait 0 --batch 1024
KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/wiki-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --no-wait 0 --batch 2048
# and the same two on $C/qwen-engine/code.bin
```

| | text, 1,024 | text, 2,048 | code, 1,024 | code, 2,048 |
|---|---|---|---|---|
| experts in VRAM at load | 3,368 | 3,120 | 3,409 | 3,161 |
| the prompt (2,743 and 1,354 tokens) | 19.5 s, 140.9 tok/s | **16.6 s**, 165.7 | 14.4 s, 94.2 | **10.5 s**, 128.8 |
| the reply, 200 tokens | 35.1 tok/s | 32.7 | 38.1 | 39.1 |
| VRAM's share of the reply's picks | 55.3% | 53.1% | 73.2% | 73.0% |
| the reply's 1st, 10th and 50th token written at | 59, 541, 1,953 ms | 55, 558, 2,050 | 35, 235, 1,263 | 42, 241, 1,243 |
| VRAM's share of the picks up to them | 17.3, 15.1, 37.1% | 16.0, 14.5, 36.0% | 70.2, 80.2, 72.3% | 61.0, 77.8, 74.7% |

- **The gain holds**: 2.9 s of the text's 19.5 (15%) and 3.9 s of the code's 14.4 (27%), where the
  study above had 14 to 17% and 23%. Both prompts read slower than then at either size (18.2 and
  12.3 s at 1,024 then): the hour's PC, not the size.
- **What it costs**: 248 experts fewer in VRAM at both loads, 224 of them the rows' room (1,024
  positions more at 605 KB) and 24 the keys' (at load the keys' room is a batch's, and 2,048 positions
  reach a second slot of each of the 24 shared buffers). After the text the reply found 2.2 points fewer
  of its picks in VRAM, some 10 picks a token more for the CPU: 0.5 ms a token at its 46 to 51 µs an
  expert. It wrote 2.4 tok/s slower, most of it the CPU's rate (45.7 µs an expert in the first run, 51.1
  in the second, with other work on the PC). After the code, 0.2 points fewer and no slower.
- **What a long read leaves the reply.** After the encyclopedia text VRAM held 15 to 17% of the first
  ten tokens' picks at either size: the read's trades fill VRAM with what the text picked, and the
  reply's moves bring in its own (37% by the 50th token, 53 to 55% over 200). After the code, 61 to 80%.

#### Built: `KEYHOLE_LEND=N`

A switch, off unless the environment sets it, read where a command asks for pieces of 1,024 or more
(`run`, `serve`, `chat`, `back`; `verify` with `--batch 1024`): the batch's rows are made for N positions
(at most the context's) and a prompt goes in pieces of up to N (`engine/src/qwen4.rs`, the module's
text, `Lend`).

- **Where the rows are.** The rows are 33 buffers (605 KB a position in all), so their part for
  positions past 1,024 is not one piece of memory but 33. All of them go on one block of VRAM, each a
  buffer of its own over the block's memory (`Gpu::block`, `Gpu::alias`), laid out so that each row's
  part past 1,024 positions starts on an expert's slot of 2.76 MB, the shorter rows in the gaps
  (`lay_out`). The slots wholly inside those parts, 208 of them at 2,048 with a context of 32,768 (the
  parts' 224 less what each row's part leaves of a slot), hold experts while no longer piece runs: the
  block is one more home after the 24 shared buffers, of whole layers whose VRAM experts fill the slots,
  the most that any choice of layers fits (`lenders`; 3 layers at 2,048). The kernels are unchanged:
  a layer's experts are in one buffer, as before.
- **Taking and giving back.** A piece of more than 1,024 positions first empties the slots: their
  experts leave VRAM as the ones the keys reach do, counted as gone and read back into RAM behind
  (`lend_out`). The first token written after it fills them again from RAM, of those layers' experts
  the ones written tokens used most, then the ones used most lately (`lend_back`, as `come_back` gets a
  context's experts back): nothing is read from the drive for it. The keys' first room is a piece of
  1,024 positions', and a longer piece makes more (`make_room`).
- **What orders it.** To wgpu the rows and the block's home are separate buffers, so it orders nothing
  between them: a Vulkan barrier (all that was submitted before is done and seen) comes at each change
  of hands, before the rows' first write over the slots and before the first expert written back.
- **The guard.** The kernels check no index. Every run asserts that it files no more positions than
  the rows have room for now (1,024 while the slots are lent: `rows_room`), and after every change the
  table of where experts are is checked against the rows' layout: every expert of the block lies
  inside it and clear of every row's positions a run may file, and none is there while a long piece
  has the room (`lent_right`, `clear_of`). Unit tests: the layout on 2,000 random sets of rows (no two
  rows over each other; every slot lent clear of the first 1,024 positions of every row and in the way
  of some row's whole run; as many slots as the parts hold), the overlap rule at its edges, and the
  choice of layers against every choice on 3,000 small cases (`cargo test`: all 110 pass).

Measured: a prompt and a reply of 200 tokens with the rows lent and as the engine reads by default,
in one rig job each pair, never waiting, a context of 32,768, 24 GB of RAM (`run2.sh`'s words
`text-pair`, `code-pair`, `code-pair2`; outputs `b1` to `b3`):

```
KEYHOLE_LEND=2048 KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/wiki-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --no-wait 0 --batch 2048
KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/wiki-tokens.bin --tokens 200 --ctx 32768 --ram-gb 24 --no-wait 0 --batch 1024
# and on $C/qwen-engine/code.bin: 1,024 first then lent, and again lent first
```

| | text: lent | text: 1,024 | code: 1,024 | code: lent | code: lent | code: 1,024 |
|---|---|---|---|---|---|---|
| order in the job | first | second | first | second | first | second |
| experts in VRAM at load | 3,383 (208 in the rows' block) | 3,413 | 3,406 | 3,392 (208) | 3,383 (208) | 3,396 |
| the prompt | **16.3 s**, 167.9 tok/s | 19.6 s, 139.8 | 13.9 s, 97.1 | **11.0 s**, 123.2 | **10.5 s**, 128.6 | 14.2 s, 95.6 |
| the slots emptied; filled again from RAM | 0.5 ms; 69.1 ms | | | 0.5 ms; 87.1 ms | 0.6 ms; 68.1 ms | |
| the reply | 31.9 tok/s | 31.1 | 40.0 | 31.8 | 36.4 | 36.9 |
| VRAM's share of the reply's picks | 53.6% | 54.3% | 73.2% | 72.5% | 72.1% | 72.7% |
| the reply's 1st, 10th, 50th token at | 122, 617, 2,060 ms | 55, 543, 2,017 | 30, 226, 1,255 | 145, 396, 1,677 | 111, 323, 1,406 | 32, 299, 1,402 |
| the GPU idle until the CPU's sums, ms a token | 15.95 | 17.10 | 9.74 | 15.52 | 11.83 | 11.77 |

- **The read is the batch of 2,048's.** 16.3 s for the text (16.6 at `--batch 2048` an hour before),
  10.5 and 11.0 s for the code (10.5): 17% and 21 to 26% less than at 1,024 in the same job.
- **The load keeps all but 13 to 30 experts** of what it holds at 1,024, where `--batch 2048` gives up 248:
  the rows' 224 slots less the 208 lent, and the gaps of the block's layout (1.27 GB for 1.24 GB of rows).
- **What the refill costs the reply: its first token, 68 to 87 ms**, the time of writing 208 experts
  from RAM back into the slots (the 1st token at 111 to 145 ms for 30 to 55). Past it the reply finds
  VRAM as the default does, less those 13 to 30 experts: 0.6 to 0.7 points less of its picks in VRAM in
  all three pairs, which by the records' rate (a point is about 0.5 ms a token) is 0.3 ms of a 25 to 32
  ms token. That is under what a run can tell: the reply wrote 0.8 tok/s faster lent on the text and
  0.5 slower on the code when the lent run came first. In the one pair where the lent run came second
  it wrote 31.8 tok/s for 40.0, with the GPU's part the same to 0.1 ms and VRAM's share 0.7 points less;
  what grew was the CPU's experts (54.6 µs an expert for 46.1) and the waits for the drive (7.1 ms a
  token for 3.6, though fewer picks were read from it): the PC in that minute, which the same pair the
  other way round does not show.
- **Why the 12 to 18% of decode that another engine's notes give for a large loan does not hold here**
  (`docs/prior-art.md`, "Strata": a loan of 3.5 GB or more out of 16 GB, its slots also copied into host
  RAM): this loan is 0.57 GB at 2,048, it is given back before the first token is written, and nothing
  of it stays in RAM. The reply then runs with the hot set the load made, less 13 to 30 experts.

**What is the same, and what is not.**

- Without the switch nothing of it is made: the rows are made as before, in the same order and sizes,
  and the gates this can touch hold with their values (`gates.sh`, `g3` and `g4`, on the branch with
  main 9db23e2 merged): `cargo test` 110 passed; `verify ... --vram-gb 9 --still`: 3,255 experts in VRAM,
  all 2,208 picks, `f6619eb5c28cdb77`; the budget-of-8 file: 3,255, all 2,352 picks, `0887f49479e0968f`;
  `back ... --vram-gb 9 --still --batch 4 --tokens 8 --at 40`: the same bits at 9 of 9 rows,
  `2ccb92608d152a86`.
- With the rows lent and their slots holding experts (no piece longer than 1,024), the step's gate
  holds to the bit (`run2.sh verify-lent`, `c1`): `KEYHOLE_LEND=2048 $E verify $MFLASH
  $C/qwen-engine/warm-wiki-300.bin $C/model-check-qwen.bin --vram-gb 9 --still --batch 1024 --ctx 2048`:
  3,255 experts in VRAM, 196 of them in the rows' block (3 layers), all 2,208 picks, KL 1.3e-9,
  `f6619eb5c28cdb77`; the same command without the switch, the control at that context, the same.
- With long pieces, which add their sums in an order that follows what RAM holds whether lent or not,
  the picks are what must hold (`run2.sh back-lent`, `c2`): `KEYHOLE_LEND=2048 $E back $MFLASH $WARMQ
  $C/qwen-engine/code.bin --tokens 8 --ctx 32768 --ram-gb 24`, three reads of 1,354 tokens, each taking
  the slots (0.1 to 0.8 ms) and each reply giving them back (63.5 to 70.0 ms): all 64,992 picks after
  going back are those of the read from zero, all 56,880 of the control (the first read against the
  last), and the reply's logits the same most likely token at 9 of 9 rows, KL 2.7e-12 (not the same
  bits, as for any read through the scratch).

**A shed's re-read** (`run2.sh shed-lent` and `shed`, `c3` and `c4`, one job each, ten minutes apart):
`KEYHOLE_LEND=2048 python -I lab/shed.py $E $MFLASH $WARMQ --ctx 32768 --ram-gb 24 --no-wait 0`, and the
same without the switch. All checks passed both times (in 119 s and 137 s), with the gate's counts: 4,352
tokens shed to 2,570, and 5,280 to 3,426 with 2,177 read again from token 1,249.

| request | tokens read | lent | not lent |
|---|---|---|---|
| 1 | 1,734 | 11.5 s | 17.8 s |
| 2 | 1,302 | 8.7 | 12.4 |
| 3: the first shed, read from zero | 2,570 | **19.7** | 26.2 |
| 4 | 1,354 | 10.3 | 13.0 |
| 5: the second shed, read from its edge | 2,177 | **15.4** | 19.5 |
| the five | 9,137 | 65.6 s | 88.8 s |

The five requests whose prompts are the same in both runs read in 26% less time, the two sheds' reads
in 25 and 21% less. (These two runs were before the server kept a checkpoint where the system text and
the tools end. With that merged in, main 9db23e2, the run with the rows lent passes all its checks again
with the gate's new counts, `c5`: the first shed read again from token 416, 2,154 tokens in 16.2 s, the
second 2,177 tokens from token 1,249 in 16.1 s.)

**What did not hold: a checkpoint is where a piece ends.** The sixth request's prompt differed from the
context 4 tokens before the end of the fifth's read, and the context went back to its latest checkpoint
before that: 2,065 lent, where the rest of that read (1,361 tokens after the shed's edge, which is kept)
had been one piece, and 3,089 without the switch (pieces of 1,024 and 337). Lent it read 1,392 tokens
again in 8.1 s, for 368 in 4.4. That is a cost of pieces of 2,048, lent or not: a prompt that differs
inside a read's last piece reads up to 2,047 positions again, where pieces of 1,024 read up to 1,023
(the ranked list above names it for its item 1). Here it took back 3.7 s of the 23.2 s the five
requests saved.

**Larger loans** (`run3.sh`, `d2`, one job: `KEYHOLE_LEND=4096`, then `3072` on both prompts, as above).

- **4,096 positions do not fit.** The rows would take 2,525,036,544 bytes of their block, and a buffer,
  here the home of the block's experts, binds at most 2,147,483,647 bytes on this card: the load stops
  with that line before anything is made of it. The largest N that fits is about 3,480. The block's
  slots split over two homes would lift it; that is not built.
- **3,072**:

| | text, lent 3,072 | code, lent 3,072 |
|---|---|---|
| experts in VRAM at load | 3,346 (432 in the rows' block, 5 layers) | 3,341 (432) |
| the prompt | **13.4 s**, 204.0 tok/s (one piece) | 11.6 s, 116.7 |
| the slots filled again | 141.2 ms | 144.5 ms |
| the reply | 32.1 tok/s, VRAM 51.8% of its picks | 39.3 tok/s, 73.4% |
| the reply's 1st, 10th, 50th token at | 192, 634, 1,916 ms | 192, 396, 1,424 ms |

  The text in one piece of 2,743 reads 18% faster than lent at 2,048 (16.3 s) and 32% faster than at
  1,024 (19.6), both from the job of the text pair, 40 minutes before. The code prompt is one piece at
  either size and gains nothing (11.6 s for 10.5 and 11.0), while it does without 432 experts in its
  read rather than 208. The refill doubles with the slots (141 and 145 ms), a checkpoint can be 3,071
  positions back, and the loads held 3,341 and 3,346 experts where the loads lent at 2,048 held 3,383 to
  3,392 (on budgets of 15.30 and 15.41 GB for 15.41 to 15.44: not one job, not taken apart).

**Whether a launcher should set it** (as first judged by these numbers; see "In the launchers' modes"
below for the verdict). A long read takes 17 to 26% less (the shed session 26%); what is written after
it is as fast as without the switch within what a run can tell (VRAM's share of the reply's picks 0.6
to 0.7 points less, about 0.3 ms a token); the first token after a long read comes 68 to 87 ms later;
the picks are the default's. Against it, a prompt that differs inside a long read's last piece reads up
to 1,024 tokens more again (once in the shed session: 3.7 s, where the session saved 23.2). At 3,072 a
read of more than 2,048 tokens gains about a fifth more, a read of fewer nothing, and the refill and the
checkpoints' distance grow: not without a session that shows which reads it serves.

#### In the launchers' modes

The modes as the launch scripts start them, each a pair in one rig job, lent first (`run4.sh`'s words;
outputs `e1` to `e7`). **The drive:** from 12:46 to about 14:15 a download wrote to the same drive at
about 30 MB/s, which read at about half its usual speed meanwhile (one expert in 1.31 ms, ten in 7.78).
A pair in one job is slowed alike on both sides, so its ratio stands and its seconds do not; every run
in this part and the run of 3,072 above were taken in that time.

**A context of 131,072, never waiting** (the text; `ctx131k`).

- **What did not hold at first: the dealing** (`e1`). The lent load held 2,898 experts where the same
  load without the switch held 3,198. With 4 layers homed in the rows' block, the other 44 were dealt to
  the 24 shared buffers two at a time, as 48 are without the switch, and 4 buffers got one small layer
  each. At 131,072 a buffer is as long as its keys, 97 slots of an expert, so such a buffer held some 45
  experts and kept the rest of its length empty: room for about 185. At 32,768 the keys are 24 slots
  and no buffer is that short of experts. Mended on the lending path alone: each layer, the most experts
  first, goes to the buffer that holds the fewest so far (`deal_lent`); without the switch the dealing
  is as before. A unit test holds it to the load's own arithmetic at 32,768 and 131,072, keys of 32 and
  16 bits and experts of 4 and 8 bits: no buffer as long as its keys keeps whole slots free that a layer
  of a buffer its experts make longer could take.
- **After the mend** (`e2`):

| | lent | not lent |
|---|---|---|
| experts in VRAM at load (budget) | 3,226 (244 in the rows' block, 3 layers; 15.27 GB) | 3,252 (15.23 GB) |
| the prompt | 18.2 s | 20.1 s |
| the slots filled again | 86.8 ms | |
| the reply | 30.2 tok/s, VRAM 51.4% of its picks | 29.7 tok/s, 52.8% |
| the reply's 1st, 10th, 50th token at | 156, 680, 2,208 ms | 62, 582, 2,170 ms |

  The load keeps all but 26 experts and the reply writes as fast. VRAM's share of its picks is 1.4
  points less, more than the 0.6 to 0.7 at 32,768 and near what two loads without the switch differed
  by there (1.0). The read's gain, 9.5% here, waits for a quiet drive.
- **The shed session** (`shed131k` and `shed131k-off`, `e6` and `e7`). Lent, every check of the sheds
  passed, with the gate's counts (the first shed read again from token 416, the second from 1,249), but
  the session's last check failed: asked for a line of a file, at temperature 0, the model spent its 400
  tokens thinking (the server closed the thinking at 200) and answered nothing. Without the switch every
  check passed (the line, in 62 tokens). The loads held 3,250 experts lent and 3,315 not; the server's
  log does not give the budget. One run each: a never-waiting reply's text follows what memory holds,
  and at 32,768 the lent session passed the same check twice.

**`qwen-exact`: exact, with the drafting head** (the code prompt, a context of 32,768; `exact`,
`exact-gate`; `e4`, `e3`):

| | lent | not lent |
|---|---|---|
| experts in VRAM at load | 2,542 (208 in the block, 4 layers), the head loaded | 2,560 |
| the prompt | 10.2 s | 14.8 s |
| the slots filled again | 96.7 ms | |
| the reply | 26.37 tok/s, VRAM 64.2% of its picks | 26.54 tok/s, 64.7% |
| passes, tokens a pass, drafts kept | 63, 3.17, 137 of 144 | 63, 3.17, 137 of 144 |

The gate written with the head, its pieces short (`verify ... --head MTP --steps 46 --batch 1024 --ctx
2048 --vram-gb 7 --still`), lent and not: 2,531 experts each (196 in the block lent), 18 passes with 28
of 30 drafts kept, all 2,208 picks, the same bits (`f1cf5e16b255d9c3`).

**`qwen-lean`** (`KEYHOLE_IQ4`, `KEYHOLE_KV16=1`; the text, a context of 32,768; `lean`, `e5`):

| | lent | not lent |
|---|---|---|
| experts in VRAM at load (budget) | 3,584 (208 in the block; 15.35 GB) | 3,613 (15.40 GB) |
| the prompt | 16.3 s | 30.5 s |
| the slots filled again | 71.9 ms | |
| the reply | 33.5 tok/s, VRAM 55.5% of its picks | 31.0 tok/s, 55.4% |

The second run's read (30.5 s, where reads of this text at 1,024 took 19.5 to 20.3 s in the hours
before) was slowed by the drive: not a number of the switch.

**`--still`.** With the rows lent a piece of more than 1,024 positions would empty the slots, which
`--still` then never fills again: such a piece is refused, with the way round in the message
(`KEYHOLE_LEND=0`, or pieces of 1,024). Short pieces run lent, as the gates above did.

**A load that found VRAM full** (`e3`, `f1` to `f3`). Once a lent load, first in its job, ended at a
buffer with "Not enough memory left". It did not happen again in 9 loads, 5 of them lent, in two jobs
that tried for it, and a load elsewhere met it without the switch. A load that begins within about two
seconds of another engine's end finds the card still held: Windows' counter of the card's dedicated
memory read 16.1 GB while an engine ran, 8.65 GB about 2 s after it ended and 1.41 GB a second later.
Every allocation of VRAM now waits for room up to ten seconds and says so (`docs/setup.md`, "What can
go wrong"): a load started while another still held the card waited 4.5 s and 4 tries at its first
shared buffer (417 MB) and then held 3,385 experts, as the same load does on a free card.

**Never waiting is lossy as built.** In that mode a reply's text follows what VRAM and RAM hold, and
the share of a reply's picks that the mode stood in for (`run`'s "picks wanted and not held") was
higher lent in all five pairs: 4.9% for 4.8% (the text at 32,768), 5.1% for 4.9% (the code, in both
orders), 5.2% for 5.1% (the text at 131,072), 4.8% for 4.7% (qwen-lean). Every run filled all its slots
at the first written token (208 of 208, 244 at 131,072, 432 at 3,072), but from RAM, which the comers
then leave: right after the refill VRAM and RAM together hold some 230 to 240 experts fewer than without
the switch, and never waiting stands in for what neither holds. So the launchers do not set it for
`qwen` and `qwen-lean`.

**`qwen-exact` on a quiet drive** (`exact` again after the download, the engine of 9afcb9f; `h1` at the
download's end, while its file was still read for its hash, and `h2` after):

| | `h1` lent | `h1` not lent | `h2` lent | `h2` not lent |
|---|---|---|---|---|
| experts in VRAM at load (budget) | 2,537 (208 in the block; 15.44 GB) | 2,564 (15.43 GB) | 2,534 (15.41 GB) | 2,559 (15.41 GB) |
| the prompt, 1,354 tokens | **10.4 s** | 14.8 s | **10.4 s** | 14.4 s |
| the slots filled again | 81.1 ms | | 119.6 ms | |
| the reply, 200 tokens | 25.15 tok/s | 25.66 tok/s | 26.82 tok/s | 27.27 tok/s |
| VRAM's and the drive's share of its picks | 64.1%, 5.8% | 64.7%, 5.6% | 64.1%, 5.8% | 64.7%, 5.6% |
| the reply's 1st, 12th, 53rd token at | 217, 641, 2,182 ms | 86, 479, 2,106 ms | 248, 643, 2,096 ms | 82, 443, 1,816 ms |

Both ways the head made 144 drafts in 63 passes and kept 137, and the text was the same. The read takes
28 to 30% less; the reply's first token comes 131 to 166 ms later, and over 200 tokens it writes 0.45 to
0.5 tok/s slower (2%), the same both times. In exact mode the RAM the refill takes costs no stand-in but
reads from the drive: 5.8% of the reply's picks for 5.6%.

**`qwen-exact` at a context of 131,072** (`exact131k`, the same engine; `h3`): the lent load held 2,329
experts (244 in the block, 5 layers) and used **15.42 GB of a budget of 15.42**; without the switch
2,257, and 14.95 of 15.42. At that context, with the head in VRAM, the 24 key and value buffers are as
long as their keys (6.44 GB in all) whatever the budget, so they could not give the rows' block its
extra 0.75 GB, and it came out of the 0.5 GB the load keeps free. The read took 11.1 s for 15.5, and the
reply wrote the same text and drafts 5% slower (23.81 tok/s for 25.10), its first token at 258 ms for 92.

**Lent only where the budget keeps its margin.** So the load now reckons, before it makes anything,
what it will hold lent (`beside`: the file's tensors it loads, the head's with its experts, the rows'
block, the context's tables) and the shared buffers at their least length, and lends only where that
leaves MARGIN of the budget; otherwise it loads as without the switch. The budget is the one the load
will have: Windows reports 16.31 GB before a load and lowers it to 15.41 once about 12 GB are taken
(`results/archive/engine.md`), and the rule held against the budget read before the load still lent at 131,072
(`g1`: 15.41 GB used of 15.41). So the load makes the reckoned VRAM for a moment, in pieces of a GiB,
reads the budget, and gives the memory back in reverse order before it makes anything else
(`Gpu::vram_holding`); where the card has no room for a piece and the budget then has none either, it
stops at once. Its line says what it found and in how long, lent or not. With `KEYHOLE_TIMES=1` the load
prints the sum beside the card's use before the shared buffers: high by 31 to 39 MB in every load
(8.535 GB for 8.504 unlent at 131,072, 8.728 for 8.690 lent at 65,536, 8.445 for 8.407 lent at 32,768).
A unit test (`the_rows_are_lent_only_where_the_budget_keeps_its_margin`) runs the sum at contexts of
32,768 to 131,072 in steps of 4,096, with and without the head, keys of 32 and 16 bits, experts of 4
and 8 bits: wherever it lends, MARGIN is left, and no context lends that a smaller one does not. On the
budget of 15.41 GB a load with the head lends up to about 117,000 positions, one without it at every
context to 131,072.

`qwen-exact` as launched (`run14.sh`: the code prompt, `--batch 1024` as `chat.sh`'s loads, the head;
three loads a job, the switch asked in the middle; `g3` a pair, the switch asked first):

| context | the load's line, asked | experts in VRAM, asked / not | the load, asked / not (s) | the read (s) | the reply (tok/s) |
|---|---|---|---|---|---|
| 32,768 (`g4`) | lent; holding 10.06 GB the budget was 16.31; 0.30 s | 2,536 / 2,562 | 24.6 / 25.5, 24.7 | 10.8 / 15.8, 15.3 | 24.46 / 25.47, 25.97 |
| 65,536 (`g3`, `g5`, `g7` to `g9`) | lent; holding 11.95 GB the budget was 16.31; 0.34 to 0.40 s | 2,446 to 2,447 / 2,472 to 2,473 | 25.3 to 26.3 / 23.9 to 26.3 | 10.2 to 11.0 / 15.1 to 15.9 | 23.77 to 25.95 / 24.68 to 25.51 |
| 131,072 (`g6`) | not lent; no room for 15.73 GB, holding 15.05 with a budget of 15.41; 0.44 s | 2,257 / 2,257 | 25.0 / 24.8, 26.4 | 15.0 / 15.5, 15.9 | 24.70 / 24.69, 23.83 |

Every run wrote the same text, the head making 144 drafts in 63 passes and keeping 137. Every lent load
used 14.91 or 14.92 GB of its budget of 15.41, and the refused one is the load without the switch, to
its 14.95 GB. At 32,768 and 131,072 the load with the switch asked came within the loads without it;
at 65,536 in one job of five (`g9`: 25.5 s for 25.9 and 26.3), and in the other four 1.1 to 1.5 s over
their mean, where the loads without it ranged from 23.9 to 26.3 s. `g9`'s times put 0.45 to 0.53 s of
the lent load beside the probe's 0.34 in filling VRAM's experts (3.23 s for 2.70 and 2.79). The reply
after a lent read wrote 1.7 to 5.8% slower in six of seven jobs (`h1`, `h2`, `g4`, `g5`, `g7`, `g8`)
and 1.7% faster in one (`g3`); the replies without the switch differ among themselves by up to 3.5%.
The step's gate with the head (`exact-gate`, the switch asked, so the probe ran: 0.25 s) gave the same
bits lent and not (`f1cf5e16b255d9c3`).

With the switch, then, the load decides by itself: lent at 32,768 and 65,536 (and by the sum at 49,152
and 98,304, not run), not at 131,072. The launcher sets it for no word (below).

#### The refill that leaves RAM whole

When a long piece takes the rows' whole room, the experts in its slots go to RAM, and RAM gives up as
many of its own for them. Those are now kept, and read again from the drive behind the reply's own reads
once the slots are filled at the first written token, into the RAM slots the experts going back to VRAM
leave (`lend_back`). With `KEYHOLE_TIMES=1` a run says when they are all there: 113 to 131 experts, within
1 to 3 tokens, in every run below.

Every job is three runs with `--batch 1024`, as `chat.sh`'s loads are: without the switch, with it asked,
without again, or the other order where it says so (`run15.sh`, `run16.sh`). Never waiting, the first
run keeps its reply (`--save`) and the two after it write that reply (`--follow`): all three write the
same tokens, so their shares of picks stood in for compare. Exact writes the same text anyway, and the
head made 144 drafts in 63 passes and kept 137 in every run. "Stood in" is the reply's share of picks
never waiting stood in for; "the drive" is exact's share read from it.

| job | the reply, tok/s: without (spread) / lent | stood in, or the drive | the read (s): without / lent | the load (s): without / lent |
|---|---|---|---|---|
| `qwen`, text, 32,768 (`m1`) | 32.28, 31.62 (2.1%) / **29.11** | 5.1%, 5.1% / **5.2%** | 19.8, 19.3 / 17.2 | 24.7, 26.5 / 25.0 |
| `qwen`, code, 32,768 (`m-code`) | 39.82, 39.08 (1.9%) / 39.78 | 4.8%, 4.8% / 4.8% | 14.6, 14.5 / 10.8 | 23.6, 24.2 / 24.6 |
| `qwen`, code, lent first (`m-code2`) | 41.48 / **36.68, 40.06** | 4.4% / **4.5%, 4.6%** | 14.2 / 10.2, 11.0 | 24.4 / 25.9, 26.2 |
| `qwen`, text, 131,072 (`m-ctx131k`, its third run a job of its own) | 31.33, 33.82 (7.9%) / 31.28 | 4.4%, 4.4% / **4.5%** | 20.2, 18.8 / 17.2 | 25.3, 24.2 / 25.2 |
| `qwen-lean`, text, 32,768 (`m-lean`) | 33.87, 30.14 (11.7%) / 32.77 | 5.1%, 5.1% / 5.1% | 19.5, 19.6 / 17.7 | 26.2, 24.4 / 24.6 |
| `qwen-lean`, lent first (`m-lean2`) | 34.32 / **32.08, 31.93** | 5.0% / **5.1%, 5.1%** | 19.8 / 16.9, 16.7 | 25.7 / 26.4, 24.3 |
| `qwen-exact`, code, 32,768 (`m-exact`) | 25.44, 25.29 (0.6%) / **24.16** | 5.5%, 5.5% / **5.8%** | 15.3, 15.7 / 11.2 | 25.6, 25.0 / 25.9 |
| `qwen-exact`, code, 65,536 (`m-exact65k`) | 24.68, 25.30 (2.5%) / **23.77** | 5.6%, 5.6% / **5.9%** | 15.6, 15.9 / 11.0 | 27.6, 25.5 / 25.7 |

So RAM is whole again within three tokens, and the reply after a lent read is still slower than the
spread of the replies without the switch, or its share higher, in six jobs of eight (bold). In exact
mode it wrote 3.7 to 6.0% slower and read 0.3 points more of its picks from the drive. There VRAM held
24 to 28 experts fewer lent (2,598 for 2,624 and 2,626 at 32,768; 2,510 for 2,536 and 2,534 at 65,536), and
VRAM's share of the reply's picks was 0.7 to 0.8 points lower: what the block costs beside its holes, and
the experts the refill puts back, which are those RAM holds of the block's layers and not the ones that
left. Never waiting, the code reply and `qwen-lean` met both bars in their first order and not with
the switch first (the code 3 to 12% slower, `qwen-lean` 6.5 to 7.0%, each standing in for 0.1 to 0.2
points more); the text at 32,768 wrote 8 to 10% slower. One lent text run spent 13.33
ms a token on the CPU's experts against 11.52 and 11.61, at 65 µs a call for 24 and 30 (the workers'
wake-up: `Times::fit`); the code runs did not (27 µs for 22 and 27). So the launchers set the switch for
no word, and what is left is VRAM's side: the experts it holds fewer, and which ones come back.

**The load's extra second at 65,536** (`KEYHOLE_TIMES=1`'s four parts; the fill of VRAM's experts split
into reading them and packing and writing them, and the pieces into the rows' block counted apart). It did
not come back in these jobs: the lent load at 65,536 took 25.7 s for 27.6 and 25.5. Writing costs the same
lent and not (0.75 s for 0.77 and 0.77 in 157 to 159 pieces of 16 experts; the block's 16 pieces 0.09 s),
so the dealing places no more or smaller fills; where a lent load was slower it was in reading the hot set
from the drive (2.41 s for 2.01 and 2.18 at 32,768) and in learning the budget (0.25 to 0.44 s). Beyond
that, measured and unexplained.

#### Not tested

- The measurement on the engine as it stands is one run each, the two sizes not run in turn in one
  job; the pairs with the switch are one job each, three pairs in all; 3,072 once, beside nothing.
- A real session; `qwen-exact` at 49,152 and 98,304, and its replies drawn with the server's sampling
  (the pairs wrote the most likely token); a card other than this one, whose budget may move otherwise.
- How often a client's prompt differs inside the last piece of the read before it, which decides what
  the checkpoints' distance costs a session.
- The layout's gaps (the block is 2.5% larger than its rows) were not packed tighter, and the choice of
  which layers the block homes was not weighed by what long reads pick.
- No control was run.

### Qwen4-35B-A3B's read: the GPU's part (2026-12-04)

On Qwen4-35B-A3B's 4-bit-experts file, RAM and VRAM hold nearly every expert, so a read waits for the
GPU, not the drive. Every figure is one run; outputs are not kept. No control was run. The read of
record, 10,000 tokens of a chat (`$C/qwen-keep/chat.bin`) in pairs of pieces of 1,024:

```
D=models/Qwen4-35B-A3B-GGUF
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 $E run $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 50 --ctx 65536 --ram-gb 16 --batch 1024 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
K=engine/target/release/kbench.exe
$K qmany 1024 5        # a piece's VRAM experts by expert at this model's shapes, by the kernel's shape
$K qshapes 1024 5      # a piece's dense products at this model's shapes, by rows x positions a workgroup ([flash]: Flash-Next's)
```

**Where a pair's layer went** (main, the GPU's clock where it says so; `KEYHOLE_TIMES` now prints the
GPU's whole time from a layer's start to the next, and the wait before a pair's first layer):

| part | main | now |
|---|---|---|
| a pair, a layer | 104.5 to 106.1 ms | 75.4 to 76.3 |
| a piece's layer up to its picks, on the GPU's clock | 26.1 to 30.8 | 23.1 to 27.9 |
| the VRAM experts by expert, a piece's layer | 11.9 ms, 1.60 to 1.64 us a pair | 5.0 to 5.2 ms, 0.69 us |
| the GPU idle while the CPU made a layer's moves | some 13 ms a pair's layer | none: the CPU waits for the picks |
| the n-gram layer's rows, a pair (32,768 reads of a page) | 290 to 520 ms before the first layer, the GPU idle | 140 to 290 ms, of which the first layer hides some 70 |

**What was changed**, each with the same sums in the same order:
- **The moves after a layer no longer wait for the GPU** (moves.rs `settle`). They are written through
  wgpu's queue, which runs them after the layer's VRAM experts behind a barrier; the wait left the card
  idle until the CPU had packed them and submitted the next layer. 469 → 491 to 505 tok/s alone.
- **The VRAM experts by expert in blocks, spread, and 4 rows a workgroup** (`experts_many`). The
  kernel's halving of 64 sums by 32 to 1 threads was most of down's time (its rows are a word a
  thread), and a workgroup of 8 rows and 8 pairs took 16 KB of workgroup memory. `qmany`, 8,192 pairs
  among 136 experts: as built 13.3 ms (gate 2.4, up 2.4, down 8.3); in blocks and spread 8.9 (down 4.5);
  with 4 rows so 5.6 (gate 1.5, up 1.5, down 2.2). 8 × 4 gave 6.5, 4 × 4 6.8, 4 × 16 9.4, 2 × 8 7.5 to 9.0.
- **A batch's products 4 rows a workgroup, not 8** (`qwen4_kernels::RB`), the same: `qshapes`, a
  piece's products 635 ms with 8 × 8, 424 with 4 × 8 (8 × 4 448, 4 × 4 522, 4 × 16 601, 2 × 8 683;
  each matrix in its fastest 406). The bf16 routers went from 600 to 187 us a run, the mixers' up
  (8,192 × 256) from 1,738 to 754, the linear layers' input from 6,587 to 4,949. Flash-Next's shapes:
  1,156 → 932 ms a piece. Every product of both kept a step's bits at every position.
- **The n-gram rows are taken before the n-gram layer**, not before the first layer, so that the first
  layer runs while they are read; a row the text asks for twice is read once (28 to 40% of a chat's
  rows in pieces of 2,048), and 64 readers read them, not 16. The readers and the reads read once were
  measured together: the wait varied from 140 to 320 ms between runs of the same build, so what each
  gives was not taken apart.

**The read, main against this build, in turn in one job** (main's executable first, then this build's):

| | main | this build |
|---|---|---|
| Qwen4-35B-A3B, 10,000 tokens (command above) | 20.7 s, **483.46 tok/s** | 15.0 s, **668.82 tok/s** |
| the same, the 50 tokens written after it | 108.86 tok/s | 108.49 tok/s, the same tokens |
| Flash-Next, the code prompt (`$E run $MFLASH $F/qwen-warm-wiki-1200.bin $C/qwen-engine/code.bin --tokens 20 --ctx 32768 --ram-gb 24 --no-wait 0`) | 7.9 s, 172.10 tok/s | 7.2 s, 187.56 tok/s |

Earlier single runs of the 35B read in the same session: main 469.25 tok/s, this build 669.75. On
Flash-Next's code prompt, one piece of 1,354, its VRAM experts by expert took 14.0 ms a layer for 27.7
and its layer up to the picks 59.4 for 67.7 on the GPU's clock; the drive takes most of the rest.

**The bits.** A long read's logits are the same bytes on main and on this build: the 2,743-token text
(`$C/qwen-engine/wiki-tokens.bin`, a pair of 1,024 and a piece of 695) with `--vram-gb 7 --still
--tokens 8 --batch 1024 --save`, 7,957,256 bytes, `cmp` silent (and 586.55 → 817.83 tok/s read). The
gates, on this build: Flash-Next `f6619eb5c28cdb77` (`--still --batch 46` and `--batch 8`),
`af0aea7703ac6ea4` (`--batch 46 --trades 0`), `17824bbef4fa73ec` (no `--still`), `0887f49479e0968f`
(the budget of 8, `--batch 49`), `back` the same bits at 9 of 9 rows, `2ccb92608d152a86`, and at
`--vram-gb 5 --head` `44fb1d4e934ae8fc`; Qwen4-35B-A3B `c01cb1a95f03ab1d` (8-bit file, `--batch 46`),
`7b1ae35bde8da98a` (4-bit file, `--batch 46`), `29eeef05169b0f04` (no `--still`), `15ee193a62a6592b`
(`--batch 46 --trades 0`), `0de40592d5e2ce7e` (`model-check-prose-written.bin --vram-gb 4 --ram-gb 4
--still --batch 94`); every pick the lab's. `cargo test`: 150 passed. The unit test
`products_give_each_position_the_same` holds the experts' kernel (now in blocks, spread, 4 rows) and
every batch product (4 rows) to a step's bits.

**What is left of a pair's layer** (75 ms, this build): each piece's layer up to its picks 23 to 28 ms
on the GPU's clock (of which the linear layers' delta rule some 7.5 ms, one workgroup a head walking
the positions in order; the products some 10.6), its experts by expert 5, the copies after the picks
(h′ to the CPU, the CPU's sums and the moves to the GPU) some 5, and the n-gram rows' wait, 0.07 to
0.15 s a pair.

#### Not done, not checked

- **The n-gram rows of the next call read ahead.** A server's prompt goes in calls of 2,048 positions,
  so a call cannot read the next one's rows while it computes unless the server says what comes next;
  with it, the 140 to 290 ms a pair would go under the layers (some 5% of a pair).
- **The delta rule over more workgroups** (a head's value columns are independent): its bits are a
  minefield (`delta_held` gave none of 24 forms its bits), not tried.
- **Per-matrix shapes**: 8 × 4 was the fastest on the wide products (2,048 × 4,096: 1,617 us for 1,984),
  4 × 8 on the rest; one shape for all gave 424 ms a piece of the 406 the fastest of each would.
- The 8-bit file's experts by expert (`experts_many_q8`, now the same shape) were checked by the unit
  test and its gate only, not timed. A real session through the server was not run.

### Qwen4-35B-A3B's read by length, and where a layer waits (2026-12-06)

The 4-bit-experts file, the settings of the launch word `qwen4-35b-q4` (the head's 4-bit copy, 16 GB of
RAM, a context of 65,536, `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`), the most likely
token, 20 to 50 tokens written; every figure is one run unless a line says otherwise, the load holding
5,388 experts in VRAM. No control was run.

```
D=models/Qwen4-35B-A3B-GGUF
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run $D/Qwen4-35B-A3B-Q8_0-experts-IQ4_NL-00001-of-00002.gguf engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT \
  --tokens 50 --ctx 65536 --ram-gb 16 --batch 1024 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

PROMPT is the first N tokens of `$C/qwen-keep/chat.bin` (`head -c $((4*N))`: a prompt file is its tokens,
four bytes each).

#### The read by length (main)

| tokens | read | tok/s | of it before the first layer | the n-gram rows waited for | a layer |
|---|---|---|---|---|---|
| 100 | 0.69 s | 145.29 | 225 ms | 3 ms | 11.1 ms (CPU's experts 7.4, of it 2.8 waiting for the drive) |
| 400 | 1.44 | 276.94 | 207 | 18 | 30.3 (on the GPU's clock: up to the picks 10.8, the VRAM experts by position 9.2) |
| 1,000 | 2.08 | 480.65 | 211 | 76 | 45.6 |
| 2,048 | 2.56 | 799.77 | 211 | 157 | a pair: 63.6 |
| 4,096 | 5.09 | 804.99 | 211 | 2 x 155 to 190 | a pair: 63.5 |
| 10,000 | 12.5 | 798.70 | 216 | 5 x 146 to 179 | a pair: 62.7 to 64.6 |
| the code prompt, 1,354 | 2.27 | 596.68 | | | 1,024 alone, then 330 |

The 207 to 225 ms before the first layer are the embedding table's one read into RAM (`KEYHOLE_TABLE=1`,
515 MB), which the first call of a process pays: the 10,000-token read pays it too. A short read from
position 0 is mostly that and a cold RAM (the 100-token read waited 2.8 ms a layer for the drive).

A short read deep in a context, as a session's requests are: the first 8,192 tokens, then N more in a
piece of their own (`chat8292.bin`, `chat8492.bin`, `chat9192.bin`):

| the piece | ms a layer | on the GPU's clock | the n-gram rows |
|---|---|---|---|
| 100 | 4.2 | up to the picks 1.90, until the experts 0.22, the shared and VRAM experts (by position) 1.58, until the next layer 0.14: busy 91% | 1 ms |
| 300 | 13.9 | 6.06, 1.65, 4.71, 1.24: busy 79% | 25 ms |
| 1,000 | 37.5 | up to the picks 21.3, the copies back 0.3, until the experts 2.2, the shared and VRAM 0.7, by expert 5.4, idle 7.7: busy 74% | 81 ms |

#### Where a layer waits

`KEYHOLE_TIMELINE=L` (with `KEYHOLE_TIMES=1`) prints, for every piece or pair, layer L's moments on the
CPU's clock and the GPU's clock in its queue's order, and every layer's mean time between them.

**A pair's layer** (the first pair of the 2,048-token read; ms a pair-layer, the GPU's clock in its order):
A up to its picks 15.95; its picks, h' and guesses copied back 0.34; B's experts of the layer before (the
moves' copies 1.86, the shared and VRAM experts 0.72, the tables 0.12, by expert 5.30); idle 1.68; B up
to its picks 17.78; copied back 0.34; A's moves' copies 1.94; A's shared and VRAM experts 0.72; tables
0.18; A's by expert 5.24; idle 6.29 until A's next layer is submitted: 58.0. The CPU, A and B: waiting
for the picks 8.44 and 6.61; reading them back 0.66, 0.71; the guesses and counts 0.77, 0.78; the moves
2.76, 2.10; submitting the GPU's experts 0.80, 0.49; asking the store 0.79, 0.25; the CPU's experts
12.04, 10.15; their sums 0.55, 0.48; RAM's room 2.08, 1.93; the sum written for the GPU 0.97, 0.31. So
the CPU is busy 38.6 of 58 ms and the GPU 50 (the moves' copies 3.8 of it); each waits for the other
some 8 to 15 ms.

**A short piece's layer** (300 positions at 8,192, layer 20, ms from its start on the GPU's clock): the
picks done 4.32, the shared and VRAM experts begin 5.59 (1.27 idle: the read-back, 0.67 ms of the CPU's
work, the moves 0.39 of it, and the submission), they end 9.66, the next layer begins 10.09. The CPU's
experts, 2.85 ms, hide under the GPU's VRAM experts by position, 4.07.

#### What was changed

- **The n-gram rows read ahead.** A piece or pair asks for the next one's rows (`rows_ahead`) once its
  own are taken, at its n-gram layer, so that they are read during its other 39 layers; `rows_ask` takes
  them where it is asked for the same tokens after the same two (the rows depend on nothing else). A
  server's prompt goes in calls of 2,048 (`call_size`): the server says what the next call starts with
  (`Qwen4::batch_next`), and the call reads its rows. Rows read for tokens that do not come are dropped
  (`RowReads::cancel`). `KEYHOLE_ROWS_AHEAD=0` turns it off.
- **The rows decoded over 8 threads** where a run has 4,096 or more (`rows_take`): a pair's 32,768 took
  the main thread some 17 ms, the GPU idle.
- **RAM's room after a layer made once the next layer is submitted** (`layer_settle`): nothing between
  the two asks the store or moves an expert, so RAM and VRAM end as before. `KEYHOLE_SETTLE_FIRST=1`
  turns it off.

**The merged engine (97ceee3)** against the one before (1563cf3), both run from one folder, in turn in
one rig job, each following one kept drawn reply of 600 tokens to the 10,000-token chat prompt
(`--follow`): the read at 799.3 and 800.0 tok/s → 848.1 with 5,410 experts in VRAM, and at 784.9 and
785.6 → 827.8 and 827.8 with 3,955 (`--vram-gb 7`). That build holds other changes of the same day
beside these (the VRAM experts' kernels, the moves of a written token); this section's changes alone
are measured below. **The bits:** with 5,086 experts pinned, the 10,000-token
read with its moves and 20 tokens written, the two engines kept the same 19,905,692 bytes of the 20
tokens' logits (`--save`), reading at 798.35 and 844.63 tok/s.

**This build on main 1563cf3** (that executable against this build, in turn in one rig job, 5,388 experts
in VRAM in all four runs): the 10,000-token read 12.5 s, 800.39 tok/s → 11.8 s, **847.97**, the same 20
tokens written; the benchmark's command with a draw (600 tokens, `--temperature 1 --top-p 0.95 --top-k 20
--seed 1`): the read 800.33 → 846.37 tok/s, the same 600 tokens written, the reply's passes the same (261,
2.30 tokens a pass, 411 drafts made, 339 kept, VRAM 88.5%, 84.9% and 86.7% of the first 2, 10 and 51
tokens' picks), written at 139.79 and 135.77 tok/s (main first; the GPU's parts of a pass the same to
0.01 ms).

**Before the merge** (main 8c85b42's executable against this build, in turn, one run each, 20 tokens
written; the logs give 5,388 experts in VRAM, main's 5,389 in three of the four; every pair wrote the
same 20 tokens):

| prompt | main | this build | the n-gram rows waited for, main and this build | ms a layer |
|---|---|---|---|---|
| 10,000 tokens | 12.6 s, 793.54 tok/s | 11.9 s, **840.03** | 153 to 186 ms each pair; 144 ms the first pair, then 2.8 to 3.6 | |
| 8,192, then a piece of 1,000 | 777.14 | **828.03** | the piece 81 ms; 1.8 | a pair 63.1 to 63.9 → 58.4 to 59.6; the piece of 1,000 on the GPU's clock 37.7 → 32.9 |
| 8,192, then a piece of 300 | 790.21 | **832.03** | the piece 24 ms; 0.8 | a pair 62.1 → 57.7 on the GPU's clock |
| the code prompt, 1,354 | 591.61 | **618.39** | the piece of 330 29 ms; 0.8 | the piece of 1,024 37.1 → 36.0 |

The rows read ahead alone (a build without the threads' decoding and with RAM's room first): 10,000
tokens 795.46 → 830.94, 8,192 + 1,000 778.99 → 817.09 (the pairs after the first waited 16 to 21 ms for
the decoding, a pair-layer 58.5 to 60.2 ms). So the rows give most of a pair's gain, and RAM's room
after the next submission most of a single piece's (its "until the next layer" 6.4 → 3.5 ms).

#### Exactness

The gates on this build (merged with main 1563cf3), one run each: Qwen4-35B-A3B's 8-bit file
`c01cb1a95f03ab1d` a token at a time, with `--batch 4` and `--batch 46` (2,692 experts in VRAM, all 1,840
picks, KL −1.2e-9); the 4-bit-experts file `7b1ae35bde8da98a`, also `--batch 46` (5,086); its head's
`mtp`, the cache `eed15236e4922751` both ways; UD-IQ4_XS `ccedd55e2892fec9` (5,281); UD-Q4_K_M
`60a33d67c58763ac` (3,909); Flash-Next `f6619eb5c28cdb77`, also `--batch 46` (3,255, all 2,208 picks, KL
1.3e-9), and its `back` the same bits at 9 of 9 rows, `2ccb92608d152a86`; `cargo test` 168 passed. A long
read's logits, the 2,743-token text (`$C/qwen-engine/wiki-tokens.bin`: a pair of 1,024 and a piece of 695;
`run $MQ4E ... --tokens 8 --ctx 32768 --ram-gb 16 --vram-gb 7 --still --batch 1024 --save`): the same
7,957,256 bytes on main and on this build (3,955 experts in VRAM).

#### Tried and not kept

- **More reader threads, and readers without a lock.** `kbench pages FILE` (32,768 random rows of the
  n-gram table's file, unbuffered): 64 threads 250,000 to 268,000 reads a second, 128 260,000, 256
  208,000 to 215,000, 16 102,000 to 149,000; one thread through a completion port 133,000 to 172,000. In
  the engine the same 32,768 rows (22,230 reads) were done 200 to 228 ms after they were asked for,
  some 105,000 a second, with 16, 64, 128 or 256 threads alike (285, 215, 220, 228 ms), with the reads
  taken under a lock or by an atomic count (the build keeps the atomic count, which lets rows read for
  tokens that do not come be dropped at once). The drive also reads experts during a read; that was not
  measured apart.
- **A short piece's VRAM experts by expert** (`--long 64`, which changes the sums' order): a piece of 300
  at 8,192, 12.7 ms a layer for 13.66 (the VRAM experts 2.2 ms for 4.71, but the CPU's experts then
  wait); a piece of 100, 4.8 for 3.84. Not taken.

#### Not done, not checked

- A real session through the server: `feed` now says each call's next (`batch_next`), so a long prompt's
  calls after the first read their rows ahead; a request's first call, and a short request, still wait
  for theirs (25 ms for 300 tokens deep in a context, 1 ms for 100).
- Flash-Next's speed (its gates were run; its rows share the embedding's readers unless the table is in
  RAM, and are then not read ahead).
- The first pair of a read still waits some 145 ms for its rows, and the first call of a process some
  210 ms for the embedding table (`KEYHOLE_TABLE=1`); reading the table during the load would take the
  second off a session's first request.
- What is left of a pair's layer (58 ms): the GPU busy some 50 (its moves' copies 3.8 of it), the CPU
  some 39, of which the CPU's experts 22, the moves 4.9, RAM's room 4.0, the read-backs, guesses and sums
  4.2. No control was run.

### What a session reads (2026-12-06)

A scripted session of Claude Code's shape against `engine serve` (`lab/session.py session`: eight
requests, temperature 0) on the 4-bit-experts file with the launch word's settings (`KEYHOLE_TABLE=1
KEYHOLE_HEAD_LIST=65536 KEYHOLE_HALVES=0`, the 4-bit head, 16 GB of RAM, a context of 32,768):

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_HALVES=0 \
  $PYCPU -I lab/session.py session $E OUT $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin \
  --ctx 32768 --ram-gb 16 --head $D/mtp-Qwen4-35B-A3B-Q4_0.gguf
```

It reads for as long as it writes (main 97ceee3: 13.5 s, reading 6.7, writing 6.7), and what it reads are
pieces of 9 to 1,024 positions deep in a context, not a long prompt's pairs:

| request | read | how it is cut | ms a layer on the GPU's clock, and where the GPU waits |
|---|---|---|---|
| 1: 1,241 from zero | 2.32 to 2.36 s | the system text and tools end at 1,033, where a checkpoint stays: a piece of 1,024 alone, one of 9, one of 208 | before the first layer the embedding table, 214 ms (the first call of a process); the 1,024: 35.0 (up to the picks 16.5, until its experts 6.7: the read-back and the moves, until the next layer 4.4), the n-gram rows 66 ms; the 208: 15.7 (up to the picks 6.2, its experts 3.05, idle 6.0 while the CPU computes its experts, 8.3 ms) |
| 2: 2,103 after 1,303 kept | 2.62 to 2.64 | a pair of 1,024, a piece of 55 | the pair 61 to 62 a pair-layer, the n-gram rows 159 ms; the 55: 2.8 (idle 0.7 + 0.2) |
| 3: 630 | 1.10 to 1.12 | a piece alone | 26.9 to 27.3 (up to the picks 14.6, until its experts 2.1, by expert 3.9, idle 5.7), the n-gram rows 54 ms |
| 4, 5, 7: 28 each | 0.06 to 0.09 | a piece | 1.4 to 1.6 (up to the picks 0.6, its experts 0.43, idle 0.2 to 0.6) |
| 6: 153 | 0.32 to 0.34 | a piece | 7.7 to 8.1 (up to the picks 3.7, its experts 2.1, idle 1.5 + 0.3) |
| 8: 15 | 0.04 to 0.05 | a piece | 0.8 to 1.1 |

So in a session's pieces the GPU waits for the CPU's experts 20 to 38% of a layer, where after 8,192
tokens of the chat prompt (whose experts the warm-up's hot set serves better) a piece of 208 waited 5%
(7.38 ms a layer, its experts 2.55). The hot set comes from the warm-up's text, and a session's text is
another.

#### What was changed

- **A short piece as a pair of its halves** (`pairs.rs`, `halves`): a piece of 32 positions or more that
  trades nothing and computes its VRAM experts by position (fewer than `trades` positions, or `--still`,
  and fewer than `long`) goes through the layers as a pair of its two halves (`pair`), one half's CPU
  experts under the other's layer. Each position gets the operations it gets in one piece, in the same
  order; nothing moves in either; the keys' room is made for the whole piece before its first layer in
  both; RAM makes its room after a layer by both halves' uses together, as by the whole's.
  `KEYHOLE_HALVES_FROM=N` sets the least piece (0: none).
- **The embedding table read during the load** (`RowReads::span_ahead`, called by `open`): with
  `KEYHOLE_TABLE=1`, a thread of its own reads the 515 MB while the experts load, and the first prompt takes
  it (`embed_table`). The load took 11.4 s for 11.6.

#### The session, main's executable against this build

One rig job, this build, main 97ceee3's, this build again (the same 1,018 tokens written in each, 5,542
experts in VRAM at each load):

| | this build | main | this build |
|---|---|---|---|
| the session | 12.9 s | 13.6 | 13.1 |
| reading | **6.2** | 6.7 | **6.2** |
| writing | 6.6 | 6.8 | 6.8 |
| request 1 (1,241) | 1.94 | 2.32 | 1.95 |
| request 6 (153) | 0.25 | 0.34 | 0.26 |
| request 2 (2,103) | 2.62 | 2.64 | 2.62 |
| a layer of the piece of 208, of 153, of 55 (GPU's clock) | 11.39, 6.07, 2.37 | 15.66, 8.13, 2.82 | |

The pieces of 28 and 15 are not halved; their reads moved by ±0.02 s between runs of one build. Where the
CPU's experts are quick, halves cost a little: after 8,192 tokens of the chat prompt a piece of 208 took
7.7 ms a layer as halves for 7.38 as one piece (8,400 tokens read at 821.91 tok/s for 825.85, one run each).

#### Exactness

The gates a piece's halves reach, on this build: `verify ... --still --batch 46` (now a pair of 23 and
23) prints `c01cb1a95f03ab1d` on the 8-bit file, `7b1ae35bde8da98a` on the 4-bit-experts file,
`60a33d67c58763ac` on UD-Q4_K_M, `ccedd55e2892fec9` on UD-IQ4_XS and `f6619eb5c28cdb77` on Flash-Next, all
picks the lab's; the head's `mtp` `eed15236e4922751`; `cargo test` 168 passed. The read of 8,192 tokens of
the chat prompt and a piece of 208 (halved), 8 tokens written, `--vram-gb 7 --save`: the same 7,979,884
bytes of logits on main and on this build (3,955 experts in VRAM), read at 834.82 and 858.99 tok/s.

#### Not done, not checked

- A request's first call still waits for its own n-gram rows (159 ms in request 2's pair, 54 ms in request
  3, 66 ms in request 1's first piece): they are asked for when the call starts, and only the first layer
  runs before the n-gram layer.
- The lone long pieces (request 1's 1,024, cut so by the checkpoint where the system text ends, and request
  3's 630): the GPU idles 7.8 to 11 ms of their 27 to 35 ms layers, the moves (2.3 ms on the CPU and their
  copies on the GPU) and the CPU's experts. Halves of such pieces would trade by each half's counts, and
  move other experts.
- Flash-Next's speed with halves; a real session. No control was run.

### A read where VRAM holds few experts (2026-12-06)

In a served session at a context of 262,144 with 16-bit keys, reads of 1,024 tokens or more were 77 to
86% of the reading, and the keys take the experts' VRAM as the context fills: of the 4-bit-experts file's
4,919 experts in VRAM at the load, 1,899 stay at a full context. The chat prompt read with those 1,899
(`KEYHOLE_KV16=1 ... --ctx 262144 --vram-gb 3.361`) and at the default load (`--ctx 65536`), on main
6da9918, the most likely token, `KEYHOLE_TIMES=1 KEYHOLE_TIMELINE=20`, one run each in one rig job:
**720.20 tok/s with 1,899 experts, 987.21 with 5,407**; VRAM served 62.5% of the read's picks for 90.5%.

**What the 27% is made of** (the fourth pair, ms a pair-layer, and of a piece-layer where it says so):

| | 5,407 experts | 1,899 experts |
|---|---|---|
| a pair-layer | 50.5 | 71.5 |
| the GPU: up to the picks, A and B | 16.6, 16.5 | 18.4, 18.9 |
| the GPU: the VRAM experts by expert, A and B | 5.4, 5.3 | 3.7, 3.6 |
| the GPU idle, waiting for a piece's next layer | 1.0 | 19.9 |
| a piece-layer's CPU experts (experts, their pairs) | 9.6 to 12.5 ms | 22 to 26 ms (145 to 150 experts, 1,650 to 1,780 pairs) |
| a piece-layer's scratch (RAM's experts that 32 positions or more picked, on the GPU) | none | 32 to 33 experts, 1,370 to 1,510 pairs, packed in 3.0 ms |
| the CPU's other work a piece-layer: the read-back and the guesses, the moves, submitting, the sums | 3.7 to 6.0 | 7.0 to 7.3 |

So at the full context's experts a pair's layer waits for the CPU: two pieces' CPU experts, some 48 ms,
and their bookkeeping, some 14, against the GPU's 49. An expert on the CPU costs 0.17 ms there (11.5
positions on average; 27.5 us an expert alone at RAM's rate): the CPU's experts are bound by their
arithmetic, not by RAM. The GPU computes an (expert, position) pair in 0.72 us by expert in VRAM.

**What was changed**, with the same sums in the same order: the picks, h′ and the guesses are copied
back with a copy each instead of a word at a time; each position's guesses are chosen over the pool's
threads (each as alone, then taken in the positions' order: 0.7 to 0.9 ms a piece-layer → 0.2); the
positions' sums of the CPU's experts are added over the pool's threads by positions (each its positions'
pairs in their order: 0.65 to 0.83 ms → 0.4). The timeline counts a run's CPU experts and pairs.

**Main's executable against this build**, in turn in one rig job, the same 20 tokens written:

| load | main 6da9918 | this build |
|---|---|---|
| 1,899 experts (full context) | 727.91 tok/s; pair-layers 66.0 to 71.0 ms | **755.33**; 64.8 to 66.9 |
| 5,407 experts (default) | 992.63 | 994.17 |

and in the bit check's job 732.81 and 754.64. **The bits:** at the full context's experts (`--vram-gb
3.361`, 1,899 pinned alike), the read with its moves and 20 tokens written kept the same 19,905,692 bytes
(`--save`) on main and on this build. The gates a piece's path reaches, on this build: `verify ... --still
--batch 46` `c01cb1a95f03ab1d` (8-bit file), `7b1ae35bde8da98a` (4-bit experts), `f6619eb5c28cdb77`
(Flash-Next); `cargo test` 169 passed.

**The scratch at 1,899 experts** (`--scratch-from N`, which changes which experts the GPU computes and the
sums' order; a flag): from 32 positions (as built) 732.05 tok/s, from 16 653.97, from 8 680.40. From 8 the
CPU computes 61 to 63 experts a piece-layer (212 to 220 pairs, 3.7 ms) and the scratch 115 to 120 (2,870
to 2,980 pairs), but packing them and waiting for their copies takes 26 to 28 ms a piece-layer on the
main thread.

**What the position costs a read** (a prompt of 100,000 tokens of this repository's text, the default load
at a context of 131,072: 5,137 experts in VRAM; this build, one run): 104.6 s, 955.75 tok/s. A pair-layer
takes 49.7 ms at 2,000 positions, 52.5 at 50,000, 56.0 at 95,000; a piece's layer up to its picks on the
GPU's clock 16.6, 18.3 and 19.0 ms.

#### Not done, not checked

- The CPU's experts of a piece where VRAM holds few experts: 0.17 ms an expert of 11.5 positions; the
  next section takes a part of it.
- The scratch's packing on a thread of its own beside the CPU's experts: the store's RAM a call hands out
  stays valid only until its next call, which the CPU's experts make meanwhile.
- A served session at a full context with this build. No control was run.

### A long read deep in a context: the scratch from RAM, the indexer's scores, the K-quant experts (2026-12-08)

A long prompt read at a full context's load (16-bit keys, a context of 262,144, 3.361 GB of experts in
VRAM: 1,899 of the 4-bit-experts file's experts, 1,972 of UD-IQ4_XS's) slowed as it went: on main
`306a229`, UD-IQ4_XS's pair-layer took 56.9 to 58.5 ms at the start of a prompt of 100,000 tokens of this
repository's text and 63.1 to 64.5 at its end. Six changes went in, in this order:

1. **UD-IQ4_XS's scratch laid out by the GPU from RAM** (`7d14a5b`), as the 4-bit-experts file's was
   (direct.rs): a kernel splits an IQ4_XS matrix into codes and factors as `pack_expert` does, to the
   byte, and copies Q4_K and Q5_K as stored; a Q6_K matrix (blocks of 210 bytes) is packed as before.
   The chat prompt of 10,000 tokens: 867.48 and 868.46 tok/s for 853.91, the same saved logits.
2. **The scratch takes as many experts as leave the CPU no longer than the GPU** (`4cd3519`), RAM's
   most picked first, by the counts alone and costs measured on this PC (`Balance` in batch.rs); with
   a fixed threshold of 32 the scratch made a text whose picks VRAM serves well (84%) 3.8% slower than
   no scratch. Switch on against off (`KEYHOLE_BALANCE=0`), one job each: chat 10,000 4-bit experts
   922.18 for 875.86 tok/s, UD-IQ4_XS 862.25 for 845.26; code 20,000 UD-IQ4_XS 912.62 for 881.59,
   4-bit experts 1,046.26 for 1,031.43; at the default load 1,008.65 for 987.50 and 883.45 for
   874.61. Another split between the GPU and the CPU, so a long piece's last bits are other ones.
3. **The store's RAM given to the scratch piece by piece as the GPU takes it** (`ff6e303`): the scratch
   reads RAM from position 2,048, where it waited for all 13 pieces until 6,144. Chat 10,000: 939.69
   for 927.89 (4-bit experts), 873.04 for 861.68 (UD-IQ4_XS), the same bytes.
4. **The CPU takes VRAM's experts that RAM holds where a pair waits for the GPU** (`f7d6934`,
   `fbb06aa`; `KEYHOLE_VRAM_CPU=0` off): code 20,000 UD-IQ4_XS 922.85 for 913.02; the 4-bit-experts
   file 1,026.36 for 1,027.27, whose GPU pair costs a fourteenth of the CPU's.
5. **The indexer's scores of a long run in a kernel of their own** (`10a97ac`, long_scores.rs;
   `KEYHOLE_LONG_SCORES=0` off). IDX_SCORES took a piece of 1,024 in two million workgroups, nearly all
   empty, each key read 256 times: 4.76 ms a layer at position 4,096, 13.40 at 131,072 and 21.83 at
   261,120 (`kbench indexerlong 1024 3`, each kernel after 256 MiB of other reads); IDX_SCORES_LONG,
   a thread a block holding its key, the queries read at one address for all threads: 0.25, 2.30 and
   4.40, every word IDX_SCORES's (0 of 1.2 to 67 million differ at each of five places). Of what grew
   with the context it was most: 8.6 ms of the 11.6 by which a layer of attention had its picks later at
   137,000 positions than at 4,096; the choice took 0.15 to 0.65 ms.
6. **A long piece's K-quant experts by expert a thread a row** (`d56cb24`, `747c6d1`, `c44e7bc`;
   kquant_rows.rs; `KEYHOLE_KQ_ROWS=0` off): experts_many's sums bit for bit (the same 32 partial sums
   of each row and pair, added in the same tree as they come), each unit decoded once for 16 pairs and
   read a sum ahead. A layer of 8,192 pairs (`kbench kqmany`): 6.09 ms for experts_many's 9.20 on
   UD-IQ4_XS. Only where every gate and up is IQ4_XS: on Q4_K and Q5_K it lost (negative-results).

**Measured**, `KEYHOLE_KV16=1 KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 KEYHOLE_WARM=share $E run MODEL
engine/fixtures/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens 1 --ctx 262144 --ram-gb 16 --batch 1024
--head $MAIN/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q4_0.gguf --vram-gb 3.361 --save OUT`, the
prompts the first N tokens of this repository's text (its docs and the engine's source, put into tokens
with `$E tokens`), one run each, the two of a line in one rig job but for 100,000 and 140,000 tokens
(a job each):

| | before | after |
|---|---|---|
| UD-IQ4_XS, 100,000 tokens: main `306a229` against `c44e7bc` | 838.37 tok/s, pair-layers 56.9-58.5 to 63.1-64.5 ms | **1,059.98**, 46.3-46.9 to 48.2-49.8 |
| UD-IQ4_XS, 120,000 tokens, `c44e7bc` | | 1,037.83, 47.0 to 50.5-51.6 |
| 4-bit experts, 140,000 tokens: `fbb06aa` against `10a97ac` | 996.52, 46.9-47.5 to 54.1-55.8 | **1,070.39**, 44.7-46.0 to 48.2-49.4 |
| UD-IQ4_XS, 50,000 tokens, `10a97ac`: `KEYHOLE_LONG_SCORES=0` against on | 915.36 | 949.25 |
| UD-IQ4_XS, 50,000 tokens, `d56cb24`: `KEYHOLE_KQ_ROWS=0` against on | 880.12 (949.25 in a run an hour before) | 1,020.96 |
| UD-IQ4_XS, 50,000 tokens: the row kernel (`747c6d1`) against it read ahead (`c44e7bc`) | 1,033.89 | 1,055.43 (1,064.52 run again) |

At 137,000 positions a layer of attention had its picks 29.03 ms into the layer before `10a97ac` and
17.13 after (17.40 and 12.69 at 4,096). What a pair-layer of UD-IQ4_XS is now (50,000 tokens, the last pair):
each piece's layer up to its picks 16.5 to 16.7 ms, its experts by expert 3.9, the CPU's experts 19 to 20
ms a piece's layer beside them: the GPU's dense part is the bound.

**Exactness.** Items 1, 3, 5 and 6 keep every sum and its order: the saved logits of the reads above were
the same bytes with each switch on and off (882bf6dd6ac6 for the 50,000 tokens of UD-IQ4_XS; one run of
`c44e7bc` gave others and its next run and two at 20,000 tokens the same, on a build without `7ef6dd6`,
whose race gives such a run). Items 2 and 4 move a long piece's last bits; the reply after a read of the
chat prompt kept the same most likely token at 597 of 599 positions (4-bit experts, KL 3.9e-3) and 593 of
599 (UD-IQ4_XS, KL 1.3e-3) against main's. `verify ... --vram-gb 9 --still --batch 23 --long 1`, on
`c44e7bc`: UD-IQ4_XS every one of 1,840 picks the lab's, KL −1.0e-9, `a1f2936bbd439681`, and with
`KEYHOLE_BALANCE_SLACK=-1000` (the CPU takes every VRAM expert RAM holds) `e218805667bbaf7a`; the
4-bit-experts file KL 1.3e-9, `a906e5add8298ef9` and `30ba9cb9711a6419`; the same as before the kernels.

#### Not done, not checked

- A read of 254,000 tokens: a rig job is at most 180 s, and 120,000 tokens take 116 s.
- The written reply after a deep read on the final build; the gates (run on the merged build).
- The row kernel on UD-Q4_K_M and the XL files (they keep experts_many); Q6_K's scratch from RAM.
- The attention's own growth with the context (a layer of attention's picks 4.4 ms later at 137,000
  positions than at 4,096, of which the long scores take about 2.3 and the choice 0.37).
- The K-quant dense products of a piece. `KEYHOLE_KV16=1 KEYHOLE_SPARE_GB=1.2 $E timing MUX
  engine/fixtures/qwen4-35b-warm-wiki-1200.bin --ctx 262144 --ram-gb 16 --batch 1024 --vram-gb 3.361`
  (a piece of 1,024 at position 0, ms a position over the 40 layers): the layers up to their picks take
  0.60, and UD-IQ4_XS's K-quant products 0.26 of it. Its two Q6_K mixer-up products (8,192 rows of 256
  inputs, 80 runs) take 0.124 at 1.35 T multiply-adds a second: the batch kernel gives a row 32 threads,
  and with 8 units a row only 8 of them have one. Its Q5_K attn_qkv_gate (12,288 rows of 2,048) takes
  0.138 at 5.5 T. A thread a row (kquant_rows.rs) would fit both with PRODUCT's sums; by an estimate, not
  a measurement, it is worth about a tenth of the read while the GPU is its bound. Not built here.

### Flash-Next on the 0.1.5 release's engine: the CPU's VRAM experts and the matrix units (2026-12-09)

Flash-Next's code prompt (1,354 tokens, read as one piece) and 3,000 tokens never waiting, as the app starts the file
(`results/cache/lead/flash014.sh`: `$E run $MFLASH $WARMQ $P --tokens 3000 --ctx 32768 --ram-gb 24 --no-wait 0 --head
$HF`, spare 0.6), one run a rig job, the release engine of 0.1.5 against 0.1.4's (`Keyhole-0.1.4/bin`), the drive at
5.54 to 5.67 GB/s at each load:

| Engine, switches | the prompt, tok/s | written, tok/s |
|---|---|---|
| 0.1.4 | 194.99 | 59.42 |
| 0.1.5 | 173.39 | 55.92 |
| 0.1.5, `KEYHOLE_MMA=0` | 181.05 | 55.90 |
| 0.1.5, the round's fourteen new switches at 0 | 193.29 | 59.12 |
| 0.1.5, `KEYHOLE_BALANCE`, `VRAM_CPU`, `LONG_SCORES`, `MMA` at 0 | 183.99 | 58.79 |
| 0.1.5, `KEYHOLE_VRAM_CPU=0` | 196.48 | 57.54 |
| 0.1.5 with the CPU's VRAM experts only where RAM holds every expert VRAM does not (`batch.rs` `vram_to_cpu`) | 190.36 | 51.72 |

The CPU taking VRAM's experts that RAM holds, priced on Qwen4-35B-A3B's files where RAM holds every expert VRAM lacks,
made Flash-Next's read 12% slower: its CPU also reads the experts only the drive holds. It now applies only where RAM
holds them all. Never waiting, a run's written speed follows the drive's timing (the text is its own; 0.1.4's sitting
had two runs of one engine 24% apart, `results/vs-llamacpp.md`), so exact mode, which writes the same text every run,
compared the writing (`results/cache/lead/flashx.sh`, 1,000 tokens, one rig job): 0.1.5 32.59 tok/s, 0.1.4 32.25.

The matrix units on the same prompt in exact mode, 200 tokens, in turn in one rig job (the same text in all three): on
181.23 tok/s (the job's first load, the drive at 5.20 GB/s), off 193.14 (5.64), the dense products alone 185.80 (5.63).
The units were measured a gain on Qwen4-35B-A3B's files only; the app and the launchers start Flash-Next with
`KEYHOLE_MMA=0`. Not settled: a run's spread here is near the difference, and the first load of a rig job reads the
drive slower.

### A short piece's experts by expert, with a step's bits (2026-12-10)

A tool's result is a read of a few dozen to a few hundred tokens, and such a read went through the model at about
half a long read's rate ([../reading.md](../reading.md#what-a-served-request-costs-outside-its-read-and-its-reply-2026-12-10)):
a piece under 512 positions (`LONG`) computed each position's VRAM experts apart, as a step computes them, at 20 to
23 µs a position a layer, where a long piece computes them by expert, each expert's rows read once for all the
positions that picked it, at 8.3 µs. The long way was kept from short pieces because it does not give a step's bits.

**Where the long way parted from a step.** UD-IQ4_XS's gate as a batch of 46 (`$E verify $MUX $C4/warm-wiki-300.bin
$CQ/iq4xs/model-check-prose.bin --vram-gb 9 --still --batch 46`) printed `ccedd55e2892fec9`, and with the long way
forced on short pieces and nothing through the scratch (`--long 9 --scratch-from 100000`) `10c42b97c632d27a`, all
1,840 picks the same both ways. With `KEYHOLE_TRACE`, the first layer's h′, picks and CPU sums were the same and the
second layer's h′ not; the GPU's sum of the first layer's VRAM experts, read back, differed in 39,395 of its 94,208
words, by one to a few units of the last place, at 44 of the 46 positions. The kernels were not the cause: a new unit
test (`kquant_kernels.rs`, `experts_by_expert_at_the_models_shapes`) runs the engine's kernels for a run of
positions (`experts_in_together`, `experts_out_sized`) and by expert (`kquant_rows::experts_rows_for` and
`experts_many`, `many_act`, `many_sum`) at Qwen4-35B-A3B's shapes, 2,048 by 512 and 8 picks of 12 experts at 6
positions, gate and up in IQ4_XS or Q4_K and down in IQ4_XS, Q4_K, Q5_K or Q6_K: every activation, every pick's down
and every sum the same bits. The cause was the rounds: the long way takes its pairs (position, pick) in rounds of
as many as the buffer of their outputs holds (`room`, four times the batch's positions: 256 at the gate's context of
64), each round by expert, and `many_sum` adds a round's picks to what the rounds before left. A position whose
picks fall into two rounds has its experts added in another order than its picks' (`Grouped::whole`, rounds of whole
positions, was written for this and never set). With rounds of whole positions the gate printed the step's
`ccedd55e2892fec9`.

**Built.** A piece of 64 positions or more and under `LONG` whose experts are K-quants (unsloth's files) computes its
VRAM experts by expert, every position's pairs in one round, so a position's experts are added in its picks' order
from zero as the step's kernel adds them; the CPU's experts, the scratch (none for such a piece) and the moves are as
before (`Qwen4::by_expert`; `KEYHOLE_BY_EXPERT_FROM=N` sets the least piece, 0: by position as before). A piece
that goes as two halves (32 positions and more) counts each half. The 4-bit-experts and 8-bit files' experts (IQ4_NL,
Q8_0) keep the way by position: by expert with rounds of whole positions their gate gave `6bbda8d62e4ab4a9` for
`7b1ae35bde8da98a`. Their kernels by expert give a pair the batch product's rows to the bit (the test in
`qwen4_kernels/tests.rs`), but a step's VRAM experts are another walk (`experts.rs` `gate_up`, a word's two
levels' sums fused with its scale), whose rounding differs.

**The bits**, every load line without "NOT pinned", the path forced on from 9 positions (`KEYHOLE_BY_EXPERT_FROM=9`;
the gate's halves of 23 are under the default):

| file | `verify ... --vram-gb 9 --still --batch 46` |
|---|---|
| UD-IQ4_XS (5,281 experts in VRAM), as one piece of 46 and as halves | `ccedd55e2892fec9`, `ccedd55e2892fec9` |
| UD-Q4_K_M (3,909) | `60a33d67c58763ac` |
| UD-Q5_K_M (3,909) | `bca5f6ec7b18dfa3` |
| UD-Q4_K_XL (3,909) | `381635b3faf68f69` |
| UD-Q5_K_XL (3,487) | `5cf04e8ebdc5db2d` |
| UD-Q6_K_XL (3,487) | `0327825f23a1ce3d` |
| the 4-bit-experts file (5,086; not taken) | `7b1ae35bde8da98a` |
| the 8-bit file (2,692; not taken) | `c01cb1a95f03ab1d` |

All 1,840 picks the same in each. A pass with drafts, at the default ([writing-history.md](writing-history.md#on-the-reference-pc), "The
bits of a pass with drafts": the code prompt in pieces of 256, so halves of 128 by expert, and 64 tokens written with
the head, `KEYHOLE_TRACE`): the trace `cbf93aa453454d4b` (1,326 lines, the same file as main's engine's in the same
job) and the same 64 tokens. `cargo test`: 184 passed. The chat format's gate: 27 of 27.

**The speed.** The first 1,200 tokens of the wiki text read in pieces of S tokens (halves from 32, as a prompt
goes), UD-IQ4_XS, a context of 4,096, by position (`KEYHOLE_BY_EXPERT_FROM=0`) then by expert from 9, both in one
rig job for each three sizes:

    KEYHOLE_TABLE=1 KEYHOLE_WARM=share KEYHOLE_BAR=0 KEYHOLE_BY_EXPERT_FROM=[0|9] \
        $E run $MUX $C4/warm-wiki-1200.bin $C4/wiki-1200.bin --tokens 1 --ctx 4096 --ram-gb 16 --batch S

| S (a half's positions) | by position, tok/s | by expert, tok/s | a piece's share of the read over its 40 layers, ms a layer, by position and by expert |
|---|---|---|---|
| 28 (one piece; rounds of 112 pairs, a short batch's room) | 516.06 | 357.41 | 1.36, 1.96 |
| 64 (32) | 570.93 | 488.80 | 2.80, 3.27 |
| 100 (50) | 572.40 | 580.30 | 4.37, 4.31 |
| 150 (75) | 561.37 | 675.57 | 6.68, 5.55 |
| 300 (150) | 524.19 | 798.32 | 14.31, 9.40 |
| 500 (250) | 528.29 | 876.95 | 23.66, 14.25 |

By expert pays from a half of some 50 positions, hence 64. Under it the way by expert costs more than its reads
save: its pairs are laid out by the CPU and go in a submission of their own, five kernels with a clear, where the way
by position is two kernels in the layer's submission. The scripted session of eight requests
([../clients.md](../clients.md#a-scripted-session-the-benchmark-2026-11-26), the command of
[../reading.md](../reading.md#what-a-served-request-costs-outside-its-read-and-its-reply-2026-12-10) with `--vram-gb 10`, so
that both loads hold the same 5,868 experts), by position then at the default in one rig job: the same blocks in all
eight replies (1,329 tokens), and its one read in this range, 153 tokens as halves of 76 and 77, 274.5 ms of pieces
for 241.9; the reads of 15 and 28 tokens are under the threshold, the 630 and 2,103 over `LONG`.

A check of the merged build, each pair of numbers two runs: with every piece trading (`--batch 46 --trades 0`, no
`--still`), by position and from 9 positions print the same hash, UD-IQ4_XS `4f2f1d4867e48014` and UD-Q4_K_M
`98d8563afc15f84a`; with the app's switches and the drafting head, the wiki text in pieces of 150 went from 557.39
and 556.66 tok/s to 667.85 and 668.21 at a context of 32,768, and from 559.55 and 559.91 to 674.30 and 674.26 at
262,144 with `KEYHOLE_KVRAM=1`; the code prompt in pieces of 300 from 420.85 and 419.49 to 542.20 and 542.15; the
same text written each time.

Deeper and on the real sessions' file: the 10,000-token chat prompt (`$C/qwen-keep/chat.bin`) read in pieces of
300 (halves of 150), so from the context's start to 9,700 tokens deep, a context of 16,384, by position then at the
default, in one rig job (the command above with `--ctx 16384 --batch 300`, `--ram-gb 17` for UD-Q6_K_XL):

| file, experts in VRAM | by position, tok/s | by expert, tok/s |
|---|---|---|
| UD-IQ4_XS, 7,032 | 450.15 | 590.98 (+31%) |
| UD-Q6_K_XL, 4,464 | 483.09 | 508.35 (+5%) |

Where VRAM holds fewer of the experts the CPU's take the time the GPU saves: UD-Q6_K_XL's GPU waits for them.

**Where the time goes.** The same reads with `KEYHOLE_TIMES=1` (one rig job, every pair of pieces averaged; "the
pair" is the wall clock of both halves' layer; "by expert" the GPU's clock from before the first of its calls to
after the last; the CPU's grouping of the pairs, their three tables and the submission are in the CPU's "moves and
the shared expert"):

| pieces of S (halves) | the pair, ms a layer: by position, by expert | a half's VRAM experts on the GPU's clock, ms: by position (with the shared expert), by expert | by expert, µs a pair (pairs a half) | the CPU's grouping and submission, ms a layer a half |
|---|---|---|---|---|
| 64 (32) | 2.72, 3.34 | 0.68, 0.95 | 3.81 (253) | 0.1 |
| 150 (75) | 6.58, 5.65 | 1.80, 1.29 | 2.16 (600) | 0.1 |
| 300 (150) | 14.15, 9.12 | 4.38, 1.68 | 1.40 (1,199) | 0.1 to 0.2 |

The way by expert costs some 0.76 ms a call on the GPU's clock whatever its pairs (a line through the three: 0.76 ms
+ 0.77 µs a pair), where by position a pair costs some 2.3 µs and nothing else; they meet near 500 pairs, a half of
some 62 positions. The CPU's part is 0.1 ms. The fixed part is the GPU's: the call goes in a submission of its own
after the shared expert's, with a clear and five kernels, three of them on few columns. Made on the GPU from the
picks in its memory (a count of each expert's pairs and their places, then the kernels dispatched indirectly in the
layer's own submission), the grouping would take the CPU's 0.1 ms and the submission's gap off; the five kernels'
own cost would stay.

**What a written run would need.** A checking run of 2 to 8 positions (`step_inner`) pays some 2.4 µs for each of
its (position, pick) pairs: 77 µs a layer for 4 positions and 154 for 8. Consecutive positions share experts (on
the check file's picks, a run of 4 has 0.586 distinct experts a pair and a run of 8 has 0.45), so reading each
expert's rows once would save some 1.3 ms of a pass of 4 positions and 3.4 of a pass of 8. The way above cannot get
there: its fixed 0.76 ms a layer is five times a run of 8's whole VRAM experts. It would need one kernel in the
run's commands, made ahead as they are, that takes an expert's rows and every position of the run that picked it,
from the picks in the GPU's memory with no table from the CPU, each pair's sums in a step's order and written apart,
so that the step's sum over the picks stays as it is. Measured since: the bound above takes down to follow its
experts' bytes, and it follows its pairs; kernels that read each expert once gain only in gate and up and only from 6
positions ([writing-history.md](writing-history.md#a-written-runs-experts-each-read-once-down-follows-its-pairs-gate-and-up-gain-from-six-positions-2026-12-11-not-built)).

**Not checked:** a session deep in a context, where the attention's part of a layer is larger and the experts'
smaller; a real session's reads (in the logs of the real sessions above the reads of 32 to 2,048 tokens averaged
476 to 564 tokens; those of 128 to 511 go as halves of 64 to 255, where the table gives up to 1.66 times the rate);
Flash-Next, whose experts are IQ4_NL and so keep the way by position.

### A long piece's products on the matrix units: where the time goes, and the limbs made once (2026-12-12)

The units' products of the section from 2026-12-09 run at some 55% of what four limbs allow: `kbench mma rate` gives
the units 49.1 T int8 multiply-adds a second, so a product of f32 inputs in four limbs could do some 12.3 T, and `kbench
mma q8 1024 5 all` gives the Q8_0 products of a piece of 1,024 5.5 to 6.7 T. A workgroup makes its positions' limbs
(the block's power of two, each number's int32, its four bytes, and for Q4_K and Q5_K the block's Σx) for every block
it multiplies, so each position's limbs are made once for each tile of 64 rows: 193 times for a product of 12,352 rows.
This section measures where the kernel's time goes and builds the limbs made once, ahead of the products, with the same
bits. They pay on some packings and not on others; the engine does not take them.

**In short:**
- **Where the time goes.** The driver's machine code of the engine's Q8_0 kernel (`kbench mma isa`): a block's loop is,
  for each subgroup, 32 products of 16 × 16 × 16 on the units and some 230 other vector instructions. Some 65 make the
  limbs; some 112 add the block into the outputs (each output's two conversions from int32 to f32, its fma, multiply
  and fma, and the int32 sums' shifts by 2^8: 7 instructions an output a block, 14 for Q6_K, whose two halves of a
  block are added apart); the rest are addresses and the weights' bytes. Each subgroup also loads 20 operands of 1 KB a
  block from workgroup memory. 116 registers.
- **The limbs made once** (`mma::limbs`, then `mma::product` with `made`): every output the same bits as the engine's
  kernel, on every product shape and packing measured. The largest product, 12,352 × 2,048 for a piece of 1,024: Q8_0
  3,765 → 3,408 us (-9.5%), Q5_K 4,225 → 3,692 (-12.6%), Q4_K 4,069 → 3,655 (-10.2%), but Q6_K 4,167 → 4,249 (+2.0%)
  and IQ4_XS 3,488 → 3,542 (+1.5%). Q5_K gains on every product but the 260-row ones; Q8_0's products of 2,048 rows
  gain about what the extra pass costs; every packing's 260-row products lose.
- **Not taken.** On Qwen4-35B-A3B's files the products that gain are a small part of a long read: from kbench's piece
  totals it would take some 18 ms off a piece of 1,024 on the 4-bit-experts file and on UD-IQ4_XS (2.3% and 2.2% of a
  read at their 1,317.58 and 1,232.75 tok/s), and some 3 ms on UD-Q5_K_M (0.4%), whose attn_qkv_gate is Q6_K. The
  engine's kernels are left as they were, to the word.

#### Where the time goes

`kbench mma isa [SHAPE] [made|limbs] [CODES]` prints the driver's code of the kernel for the product of 12,352 rows of
2,048 (`made`: the product that copies limbs made ahead in; `limbs`: the kernel that makes them). Counted over the loop
of one block of the engine's Q8_0 kernel, for a subgroup: 32 `v_wmma_i32_16x16x16_iu8`; 32 `v_cvt_f32_i32`, 32
`v_fmac_f32` and 16 of its 24 `v_mul_f32`, the outputs' sums; 32 of its 33 `v_lshlrev_b32`, the shifts by 2^8; 8
`v_mul_f32`, 8 `v_cvt_i32_f32`, 12 `v_perm_b32` and some 20 16-bit and logic instructions, the limbs; 20
`ds_load_b128`, the operands; 2 barriers. The compiler already stores a word of Q8_0 codes as one word, and gathers
four numbers' bytes of a limb into one word before storing it.

Where the time goes was measured by a build with parts of the kernel cut out (the outputs then wrong, the time
alone read; the build not kept), `kbench mma q8 1024 5` and `kbench mma kq KIND 1024 5` on the product of 12,352 ×
2,048, in one rig job each:

| packing | the engine's kernel, us | the outputs' sums cut (an integer add each) | the shifts cut | the limbs made ahead | made ahead, the outputs' sums cut |
|---|---|---|---|---|---|
| Q8_0 | 3,913 | 3,633 (-7.2%) | 3,802 (-2.8%) | 3,630 (-7.2%) | 3,262 (-16.6%) |
| Q5_K | 4,189 | 3,868 (-7.7%) | 4,043 (-3.5%) | 3,690 (-11.9%) | 3,675 (-12.3%) |
| Q6_K | 4,260 | 3,753 (-11.9%) | 3,917 (-8.1%) | 4,233 (-0.6%) | 3,911 (-8.2%) |
| IQ4_XS | 3,504 | 3,342 (-4.6%) | 3,347 (-4.5%) | 3,566 (+1.8%) | 3,246 (-7.4%) |

The parts do not add up: what bounds the kernel differs by packing. Q6_K's outputs' sums are twice the others' and
cost it 12%; its limbs cost it nothing. With Q8_0's limbs made ahead and its outputs' sums cut, the product does 7.94 T,
65% of what four limbs allow: what is left is the units fed from workgroup memory and the block's two barriers. The
outputs' sums are the arithmetic that gives the bits (two conversions, fma, multiply, fma an output a block); no way
to do them in fewer instructions with the same roundings was found.

#### The limbs made once

`mma::limbs` makes the limbs of every row of x (a position's, or a pair's) once: eight threads a block of 32 numbers,
the same arithmetic as the product's own (`block_limbs`), written as a record of 9 vec4 a row and block: the four limbs'
32 bytes each, the block's 2^-S and its Σx. `mma::product` with `made` takes these records where x was and copies each
block's chunks of 16 bytes into its limbs in workgroup memory, a limb a subgroup; the rest of the kernel is the
engine's. A piece of 1,024 rows of 2,048 takes 16 us to make; of 8,192, 67.

`kbench mma q8 1024 5 all` (Q8_0) and `kbench mma kq KIND 1024 5 all` (the K-quants and IQ4_XS: random blocks with sane
scales packed as the engine lays them out), each product's outputs from the limbs made ahead compared with the
engine's kernel's at every output, one rig job each; the engine's kernel and the made ahead in the engine's shape, us:

| product (runs a piece) | Q8_0 | Q5_K | Q6_K | IQ4_XS |
|---|---|---|---|---|
| hc_attn_down, hc_ffn_down 260 × 8,192 (80) | 418 → 510 | 555 → 563 | 512 → 598 | 418 → 511 |
| hc_attn_up, hc_ffn_up 8,192 × 256 (80) | 301 → 293 | 354 → 315 | 376 → 380 | 300 → 289 |
| linear: q, k, v, z, b, a 12,352 × 2,048 (30) | 3,889 → 3,430 | 4,147 → 3,658 | 4,314 → 4,243 | 3,524 → 3,536 |
| linear: out 2,048 × 4,096 (30) | 1,261 → 1,255 | 1,541 → 1,352 | 1,489 → 1,497 | 1,248 → 1,271 |
| attention: q, k, v 9,216 × 2,048 (10) | 2,875 → 2,600 | 3,117 → 2,751 | 3,075 → 3,179 | 2,609 → 2,631 |
| attention: out 2,048 × 4,096 (10) | 1,288 → 1,277 | 1,537 → 1,348 | 1,494 → 1,508 | 1,264 → 1,295 |
| shared: gate, up 1,024 × 2,048 (40) | 376 → 366 | 451 → 410 | 448 → 447 | 373 → 377 |
| shared: down 2,048 × 512 (40) | 167 → 163 | 212 → 184 | 208 → 200 | 169 → 168 |
| the piece, ms | 275.4 → 264.7 | 316.4 → 285.3 | 317.0 → 323.2 | 261.0 → 269.3 |

Every output was the engine's kernel's on every line. Q4_K's largest product: 3,888 → 3,641 us. Made ahead, other
shapes were tried beside the engine's (64 × 64, tiles of 2 × 2 a subgroup): 64 × 128 (2 × 4) was slower on every
product of every packing; 128 × 64 (4 × 2) was faster on a few, by 2 to 7% (Q8_0's 8,192 × 256 and 1,024 × 2,048,
Q5_K's attention q, k, v and shared gate and up, IQ4_XS's three largest) and slower on the rest; for Q8_0, 64 × 64
with 4 × 1 and 128 × 64 with 8 × 1 were slower or the same. The copy's choice of limb follows the subgroup
(`SubgroupId`), so that the compiler branches once a subgroup; chosen by thread, every branch was masked.

Q8_0, Q4_K and Q5_K gain where the rows are many (Q4_K and Q5_K make Σx for each tile too); Q6_K and IQ4_XS do not:
what bounds them is elsewhere (above). Made ahead for the products of 1,024 rows or more, the Q8_0 piece would go from
275.4 to 257.4 ms, some 18 ms. On the files: the 4-bit-experts file's dense products are Q8_0 (18 ms of a piece's 777
at 1,317.58 tok/s: 2.3%); UD-IQ4_XS's attn_qkv_gate is Q5_K and most of the rest Q8_0 (some 18 ms of 831: 2.2%);
UD-Q5_K_M's attn_qkv_gate is Q6_K, which does not gain (its Q8_0 attention and shared expert some 3 ms of 930: 0.4%).
These are kbench's numbers, one run each, not the engine's. Under a twentieth of the units' time, the limbs made ahead
were not taken into the engine.

#### The bits

- The limbs made ahead, then the product: every output of every product above the engine's kernel's, to the bit, at
  every shape tried, for Q8_0, Q4_K (the largest product), Q5_K, Q6_K and IQ4_XS; again on the final code for the
  largest product of each.
- The engine's kernels: the code that writes them is as it was. A test (run once with `cargo test`, not kept)
  compared the SPIR-V words of 576 kernels (six packings, four shapes, six sizes, four ways of taking rows) and of
  three markers with those the code before writes: every word the same. So the engine runs the same kernels; no gate,
  read or comparison of saved replies was run for it. `cargo test`: 219 passed, 1 ignored.

#### Not done, not checked

- The experts by expert with their limbs made ahead: not measured. Each (position, pick) pair's limbs are made for
  every tile of 128 rows, for gate and for up (8 times for an expert 512 wide); made once a position they would serve
  every pick. On UD-Q5_K_M (gate and up Q5_K, down Q6_K) gate and up are some two thirds of the experts' 5.3 ms of a
  piece's layer; at the dense products' 12% that is some 0.4 ms of a pair of pieces' 41.1 ms layer.
- Q6_K's outputs' sums, twice the others' (its scales are of 16 weights), cost it 12%; the arithmetic that gives the
  bits needs them all.
- The IQ4_NL and IQ4_XS codes' levels are read from a table in workgroup memory, two reads a byte; not looked at.
- The 260-row products (the mixers' down) keep their kernel in any case: the limbs of 8,192 numbers made ahead cost
  more than the 5 tiles of rows save.

### UD-IQ4_XS's experts by expert a thread a row, a row's sums in eight parts (2026-12-19)

A piece's experts by expert on UD-IQ4_XS took the read's kernels (`kquant_reads`, gate and up `8x4x4`, down `8x4x8` on
this card) or, in pieces of 2,048, `kquant_rows`' thread a row: some 5.4 T fused multiply-adds a second for gate and up
and 6.2 for down, 0.54 to 0.56 us a pair of gate, up and down in pieces of 1,024 and 2,048. This section measures what
the card's arithmetic gives in their form and builds kernels with the same sums, bit for bit
(`engine/src/kquant_many.rs`): a thread a row of an expert's matrix for a column of 16 of its pairs, the row's 32 sums
made by 8 subgroups, so that every thread of a subgroup takes the same pair and unit at once and the compiler reads a
pair's input once for the subgroup into scalar registers. The engine takes them on AMD's cards where every layer's gate
and up are IQ4_XS (`KEYHOLE_KQ_MANY=0`: the kernels before), and the balance prices such a pair at 0.0004 ms for 0.00113.

**In short:**
- **The card's pace.** `kbench xtile`: a thread's own weight times an input the same in every thread, read from memory
  as it goes, 22.9 T fused multiply-adds a second with a row and 16 pairs a thread in workgroups of 256 (the compiler
  reads the input with `s_buffer_load`); the same input from workgroup memory 4.2 T a row a thread, 8.3 at two rows, 11.1
  at four rows by eight pairs. So the 11.5 T taken for the floor before (the seventeenth pass of
  [../writing.md](../writing.md#the-gpus-part-of-a-written-token-kernel-by-kernel)) is that kernel's form, with two constants, not the card's.
- **The kernels.** 0.637, 0.580, 0.570 and 0.563 us a pair of gate, up, the activation and down in pieces of 150, 512,
  1,024 and 2,048 (the read's kernels, on layer 20's picks of the routing trace `$C4/warm-wiki-1200.bin`) become
  0.434, 0.335, 0.315 and 0.298, every output of every pair the read's kernel's.
- **The engine.** UD-IQ4_XS, 100,000 tokens at 131,072, against main with the first form of these kernels (four parts)
  in one sitting: 1,666.05 and 1,686.73 tok/s for main, 1,787.65 for this build (+6.7%); against main before them
  (c5b9cf84), the first form alone took the read from 1,539.00 to 1,605.05. Pieces of 150: 926.75 and 929.73 for 868.18
  and 873.87 (c5b9cf84); pieces of 300: 1,038.73 and 1,035.67 for 964.76 and 937.61. The same tokens written each time.
- **Not taken elsewhere.** On UD-Q5_K_M and UD-Q4_K_XL the engine's short pieces were slower with these kernels, though
  kbench timed them faster alone; their long pieces keep the matrix units' kernels, whose bits these kernels do not give.

#### The card's pace

`kbench xpeak` and `kbench xtile` (new, `engine/src/bin/kbench/xmany.rs`), one rig job, 4,096 workgroups:

| form (`kbench xtile`) | workgroups of 64 | of 256 |
|---|---|---|
| a row, 8 pairs a thread, inputs over 256 vec4, read by the subgroup | 9.38 T | 20.38 T |
| a row, 16 pairs, inputs over 256 vec4 | 13.23 | 22.93 |
| a row, 16 pairs, inputs over 65,536 vec4 | 9.82 | 22.88 |
| two rows, 16 pairs, inputs over 65,536 vec4 | 14.88 | 21.88 |
| four rows, 8 pairs, inputs over 65,536 vec4 | 15.33 | 20.07 |
| a row, 16 pairs, inputs from workgroup memory | 3.97 | 4.19 |
| two rows, 16 pairs, from workgroup memory | 7.93 | 8.35 |
| four rows, 8 pairs, from workgroup memory | 9.76 | 11.08 |

The workgroups of 64 hold 16 KB of workgroup memory each in this kernel, which leaves a compute unit fewer of them.
`kbench xpeak`: 16 sums of a thread's own two operands 14.8 T, of one operand read by the subgroup 17.5 T.

#### The kernels

`engine/src/kquant_many.rs`. A row of a pair is 32 sums, sum j of the units j and j + 32 in order (a unit's 8 vec4 by
DOT4's four fused multiply-adds), from a zero the compiler cannot know, then the sums by halves, j and j + 16, then 8,
4, 2 and 1 on: kquant_rows' and kquant_reads' order. A workgroup of 512 threads takes 64 rows of one expert's matrix
for a column of up to 16 of its pairs, eight subgroups of 64 threads, a thread a row; subgroup k makes the row's sums j
of j % 8 = k (four, in the halving's order among them, two levels waiting in registers) and the halvings between
subgroups (k and k + 4, then 2, 1) go through workgroup memory at the end, the first subgroup's threads adding their
own to the others'. As every thread of a subgroup takes the same pair and unit at once, a pair's input is the same for
all of them, and the compiler reads it with `s_buffer_load`: a fused multiply-add takes it from a scalar register,
the weight from the thread's own. Which subgroup a thread is in is not known to the compiler: each subgroup's work
goes in a loop over the parts, taken where the part is the loop's, the test through the unknown zero (the plain test
let the compiler put the thread's own part for the loop's, and read the inputs thread by thread). A column's pairs
past its last are computed again as its last, and not written. The driver's code (`kbench isa
xmany_iq4xs@2048@16x1x512/w8 ROWS=512 BLOCKS=8 AT=0`): 95 registers a thread, a sum's loop 1,008 `v_fmac_f32` with a
scalar operand and 16 `v_fma_f32` among some 280 other vector instructions, 128 `s_buffer_load_b256`, 64 `ds_load_b32`
(IQ4_XS's levels).

`kbench xmany MODEL [ROUNDS] [SHAPE ...]` times a layer's experts by expert (the file's first layer's, packed as VRAM
holds them) in pieces of 150, 512, 1,024 and 2,048 positions, the read's kernels on this card against these, and
holds every output of the piece of 2,048 against the read's kernel's; `KBENCH_TRACE=FILE:LAYER` takes a routing
trace's picks (a piece past the trace's 1,200 tokens takes them again from the first), else 8 experts at random. On
layer 20's picks (`KBENCH_TRACE=$C4/warm-wiki-1200.bin:20 $K xmany $MUX 3 ...`), us a pair of gate, up, the activation
and down:

| kernels | 150 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| the read's (gate `8x4x4`, down `8x4x8`) | 0.637 | 0.580 | 0.570 | 0.563 |
| as built (`kquant_rows`, 16 pairs a column) | 0.826 | 0.605 | 0.532 | 0.468 |
| a thread a row, 16 pairs, the sums in 4 parts (`16x1x256/w4`, main's since its merge) | 0.447 | 0.360 | 0.336 | 0.319 |
| the same in 8 parts (`16x1x512/w8`, taken) | 0.434 | 0.335 | 0.315 | 0.298 |

With 8 experts at random (`$K xmany $MUX 3 ...`) the read's 1.174, 0.651, 0.587 and 0.557, the taken 0.999, 0.404,
0.336 and 0.313. Where the time goes, from kernels with a part cut out (their outputs wrong), the same run at random:
without decoding the weights 0.303 us a pair at 2,048, without reading the inputs as it goes 0.296, without both 0.231;
the fused multiply-adds alone at 22.9 T would take 0.138.

Other packings (gate and up of UD-Q4_K_XL's first layers Q4_K, of UD-Q5_K_M Q5_K, of UD-Q6_K_XL Q6_K), the same command
on each file, us a pair for the read's kernels as the engine takes them and for these in the shapes measured fastest
by packing (`kquant_many::amd`: gate and up of Q4_K and Q5_K in 4 parts, every other matrix in 8):

| file | the read's | these |
|---|---|---|
| UD-Q4_K_XL | 0.912, 0.819, 0.776, 0.751 | 0.482, 0.372, 0.353, 0.331 |
| UD-Q5_K_M | 0.997, 0.881, 0.835, 0.806 | 0.610, 0.419, 0.383, 0.355 |
| UD-Q6_K_XL | 1.701, 1.492, 1.421, 1.365 | 0.557, 0.414, 0.376, 0.346 |

But in the engine (below) these files' short pieces were slower with them, and their long pieces take the matrix units.

#### The bits

- kbench: every output of every pair of the piece of 2,048 the read's kernel's, for every shape and packing timed here
  (the lines "the same bits"); gate and up with the activation in one kernel gave every activation many_act's.
- The gates (`CONTRIBUTING.md`), this build on the newer driver: UD-IQ4_XS as a step and with `--batch 46`
  `ccedd55e2892fec9`; with `KEYHOLE_BY_EXPERT_FROM=9` (its halves of 23 by expert, through these kernels)
  `ccedd55e2892fec9`; with `--batch 46 --long 1` `b1ebbd1b4c0f5633`, main's in the same sitting. A build
  that took these kernels on every K-quant file, in the shapes of `kquant_many::amd`, by expert from 9: every file of
  unsloth's printed its gate's hash through them: UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-Q4_K_XL
  `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL `0327825f23a1ce3d`; all 1,840 picks the same in each.
- `cargo test`: 302 passed, 1 ignored; `mma::tests::amd_words_as_before` failed in the full run and passed alone (its
  markers' words follow the process's `mma::way`, which a test on the GPU sets first: not this change's).

#### The engine's reads

0.1.19's commands ([vs-llamacpp-history.md](vs-llamacpp-history.md#keyhole-0119-the-releases-engine-2026-12-18), "Keyhole 0.1.19"), one rig job a run. UD-IQ4_XS, 100,000 tokens at
131,072 (`--ram-gb 16`):

| engine | tok/s (experts in VRAM) |
|---|---|
| main at c5b9cf84, before this work | 1,539.00 (5,441) |
| the first form (4 parts) on it | 1,605.05 (5,441) |
| main at cba30450 (with the first form, the placed kernels and the CPU's sums into VRAM) | 1,686.73 (5,480), 1,666.05 (5,551) |
| 8 parts on it, the balance's price as before | 1,730.39, 1,725.38 (5,551) |
| and the balance's GPU pair at 0.0004 ms (taken) | 1,787.65 (5,551) |

`KEYHOLE_BALANCE_PRICES=0.009,0.0088,0.0005` gave 1,782.43, `...,0.0003` 1,780.76. Timed (`KEYHOLE_TIMES=2
KEYHOLE_TIMELINE=20`, the GPU's queue summed over the pairs): the first form's experts by expert 0.0991 ms a token,
where main at c5b9cf84 timed the same way took 0.151, but its GPU waited for the CPU's sum 0.0232 ms a token for 0.015;
the build taken, 1,782.8 tok/s timed: the experts by expert 0.1006 ms a token, with more of the pairs (VRAM's and the
scratch's 89% of the expert reads for 84%), and the waits for the CPU's sum 0.0059.

At the app's configuration (50,000 session-shaped tokens at 262,144 with `KEYHOLE_KV16=1 KEYHOLE_KVRAM=1`, `--ram-gb 14`,
`KEYHOLE_TUNED=0`; two jobs, main then this build, then the other order): main at cba30450 1,750.33 and 1,777.39 tok/s,
this build 1,751.07 and 1,801.12 (+0.7% on the means; 5,280 to 5,286 experts in VRAM, the expert reads from VRAM 87.6% for
84.7%). There the first form, which main has, takes most of what these kernels give; this build's eight parts and price
add little.

Pieces of 150 and 300 (1,200 tokens, `--ctx 32768`, each build twice, in the order main, this, this, main):

| | pieces of 150 | pieces of 300 |
|---|---|---|
| main at c5b9cf84 | 868.18, 873.87 | 964.76, 937.61 |
| 8 parts, on c5b9cf84 | 926.75, 929.73 | 1,038.73, 1,035.67 |
| main at cba30450 | 895.69, 876.50 | 1,032.04, 1,034.01 |
| 8 parts on it | 932.56, 909.96 | 1,064.45, 1,063.78 |

**The other files.** UD-Q5_K_M in pieces of 150, this build with and without these kernels (`KEYHOLE_KQ_MANY=0`) in one
job: 768.09 and 765.49 tok/s with, 845.61 and 845.96 without; the experts by expert 1.0 ms a layer for 0.8
(`KEYHOLE_TIMES=1`). In 8 parts throughout 815.65, 4 pairs a column 738.20. Pieces of 300: 919.27 with, 977.69
without. UD-Q4_K_XL in pieces of 150: 788.19 with, 868.70 without, 830.86 in 8 parts. So the engine takes them where gate
and up are IQ4_XS alone; the others' pieces of 150 went back to 843.81 (UD-Q5_K_M) and 876.59 (UD-Q4_K_XL). Main at
cba30450 has them on every K-quant file (its UD-Q5_K_M in pieces of 150: 756.87 and 756.97). Why the engine and kbench
disagree on these packings was not found: kbench's weights are partly in the card's cache from its rounds, and Q4_K's
and Q5_K's units read their block's scales again for each unit.

UD-Q5_K_M's long read (100,000 tokens, its long pieces' experts on the matrix units, which these kernels do not stand in
for): main at cba30450 1,430.56 (4,000 experts in VRAM), this build 1,415.10 (3,998). With `KEYHOLE_MMA=dense` (the
units for the dense products alone, so these kernels for every piece's experts, at the balance's new price) 1,482.02:
+4.2%, but a long piece's experts then have these kernels' bits and not the units'. With the units' experts in columns
of 16 pairs (`KEYHOLE_MMA_MANY=128,16,4,1`, every output the CPU's in `kbench mma exact`) 1,436.08; in kbench 0.939 and
0.647 us a pair at 1,024 and 2,048 for 128,32,2,2's 1,064 and 0.744.

#### Not done, not checked

- NVIDIA's cards: not measured, they keep the read's kernels.
- The 4-bit-experts and 8-bit files (IQ4_NL, Q8_0): their short pieces' arithmetic is the step's word by word, not these
  sums; their long pieces take the units. Not served.
- The app's configuration against main before this work (c5b9cf84), a real session, UD-IQ4_XS's reads of 512 to 1,023
  tokens.
- Whether `KEYHOLE_MMA=dense` should be the default for unsloth's other files (it moves their long pieces' bits).
- `engine tune` and Tune for this card do not search these shapes; where they are taken, a tune's gate and down entries
  are set aside.
- Gate and up in one kernel (`kbench xmany ... fused:SHAPE`): every activation many_act's, 3.545 ms for 3.605 at 2,048
  in kbench; not tried in the engine.

## The GPU's part of a written token, kernel by kernel

### A batch's size: 1,024 stays

A batch's rows are 34 buffers of `--batch` positions, 620 MB at 1,024 (the list below), and
a written token uses one position of them. Smaller batches, the same bits, no switch
(`g1-batch.txt`; 1,024 is `b1-own.txt`):

| `--batch` | experts in VRAM | the prompt of 1,354 tokens | experts moved by it | its reads waited for, a token | written, tok/s | written picks from VRAM |
|---|---|---|---|---|---|---|
| 1,024 | 3,013 | 12.1 s, 111.8 tok/s | 3,395 | 2.8 | 44.0 | 71.5% |
| 512 | 3,129 | 17.4 s, 77.9 tok/s | 4,704 | 6.6 | 42.3 | 72.3% |
| 256 | 3,186 | 21.2 s, 63.7 tok/s | 6,483 | 10.7 | 44.3 | 73.9% |

116 and 173 more experts are 0.4 and 0.6 ms of a written token by the second pass's rule,
which these runs' tok/s do not show beside their texts; the prompt takes 5.3 and 9.1 s
longer. A reply would have to be 13,000 tokens long for the 512 to pay. The longer read (the
2,743-token text) was not run: the short one decides it.

### A short read, part by part

The code prompt's last piece of 330 positions, after a piece of 1,024 (`p1.txt`; the drive's log
split at the pieces' ends, `python -I ssdprobe/ssdlog.py results/cache/tokens/a2-2.ssd --at 19.70
29.867 34.807`):

| a piece of 330 | |
|---|---|
| ms a layer: until the picks are read; the moves and the shared expert; the CPU's experts with the drive's waits | 23.5; 0.9; 71.6 (96 ms, 4.8 s the piece) |
| the drive: experts read; bytes | 5,460; 15.1 GB |
| the drive busy; its rate then; 8 reads in flight | 4.12 s of 4.8 (86%); 3.66 GB/s; 96% of that time |
| the main thread waited for it | 2.12 s in 250 waits |

The piece of 1,024 before it took 10.2 s, the drive busy 10.1 s of it (99%) at 3.54 GB/s. A short
piece picks a few hundred experts a layer, and those RAM lacks are read whatever computes them,
since a prompt is routed exactly; RAM's contents decide which, and a change there is a change of
what the reply then finds and stands in for. What is left to take is the drive's idle 14% of a
piece, at most, and its rate at 8 reads in flight (3.7 GB/s here; alone 4.4 to 4.7, and 4.8 at
12 to 32: `results/writing.md`). 15% would need both, and the overlap perfect. Not built: a
deeper line of reads for pieces alone (a waited read takes 2.3 ms at 12 in flight for 1.7 at 8,
which a written token pays).

### Priced: a short read that stands in (3b)

The piece of 330 positions of the fifth pass took 4.8 s, of which the main thread waited 2.12 s for
the drive. Routed as a written token is (a mask of what VRAM and RAM hold, a stand-in for the
rest), it would wait only for what it picks among experts on their way, which RAM counts as held
from their read's start: at most the 2.12 s less, 44% faster, and less by what of that wait was
for reads ahead. What it would stand in for is of the order of the picks whose read had not begun
when a piece wanted them, 4.8% of the code prompt's picks; and a prompt's stand-ins are in the
keys, values and recurrent state that every later token reads, where a written token's are in its
own position only. Not built: it changes the bits, and its cost to the output was not measured.

### Not done, not checked (the sixth pass)

- **The pull in a session**, where the CPU computes more experts a token: the code reply only.
- **A pull by other threads than the lookers**, or of fewer bytes than the whole expert.
- **The encoding's own split** by part: not timed, as it is off the path.
- No control was run.

### The seventh pass: reading a prompt

A study of 2026-11-29. The question: whether Qwen3.8-Flash-Next's batch kernels, which were never
looked at for it, read every position's input again from beyond the card's L2 for every tile of
rows, as Ornith-1.5's K-quant kernels did before their second pass (`results/archive/writing-history.md`, "The
second pass"), and whether a prompt reads faster once they do not. The run of record is the code
prompt of 1,354 tokens with `--tokens 100 --ctx 32768 --no-wait 0 --batch 1024 --ram-gb 24`, read in
a piece of 1,024 and one of 330. Outputs are in `results/cache/flashread/` (not shipped). No control
was run.

```
K=engine/target/release/kbench.exe
KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ $C/qwen-engine/code.bin --tokens 100 --ctx 32768 --no-wait 0 --batch 1024 --ram-gb 24   # the run of record; KEYHOLE_SSD_LOG=FILE for the drive's log
$E timing $MFLASH $WARMQ --ctx 32768 --batch 1024 --ram-gb 24     # the GPU's part of a run of 1,024 alone, by kind
$K qlong 1024 5                                                    # a piece's dense products by candidate, each checked for a step's bits
```

**In short:**
- **A piece of 1,024 was mostly the CPU's lap, and that lap mostly the drive.** On main, ms a
  layer: until the picks are read 61.0 (the GPU's clock up to the picks 56.0), the moves and the
  shared expert 17.8, the scratch 7.6, the CPU's experts 117.5. The GPU's experts by expert took
  21.6 ms beside that lap, so the lap is not a wait for them; split (this pass's `KEYHOLE_TIMES`
  line, the same code), 124.3 ms of it were 71.9 waiting for the drive, 50.8 computing and adding,
  1.6 `settle`. The dense products were 1.48 of the GPU's 2.07 ms a position (`timing`), some 29 ms
  of the 56 a layer up to the picks.
- **They walked beyond the cache.** In the grid's order the attention's q, k, v (13,312 rows of
  2,560) ran at 2.17 T multiply-adds a second, 4.71 in blocks the L2 holds; and every product halved
  its 64 thread-sums with 32 to 1 threads while the rest waited, which made the products of narrow
  rows (320 and 640 weights) the slowest of all at 0.7 to 1.0 T. Both are mended with the same bits
  (`qwen4_kernels::batch`, below): a piece's products 1,685 → 1,089 ms, `timing` 2.07 → 1.53 ms a
  position, a piece's layer on the GPU's clock up to the picks 56.0 → 44.1 ms.
- **The prompt does not read faster.** The drive makes 60,828 to 60,849 reads, 56.06 to 56.08 GB,
  in every run of record, and is busy 94% of the run's 17.5 s at 3.39 GB/s; the 12 ms a layer the
  GPU gives back are spent waiting for it. Main, this pass, main in turn in one job: 85.75, **87.02**, 86.20
  tok/s read, 45.32, **45.11**, 44.75 written. Two earlier jobs in the two orders gave 90.88 and
  87.00, 92.96 and 86.90 (the first of a job reads faster, whichever it is: its drive gave 3.58
  GB/s, the second 3.41).
- **A long read at depth** (10,000 tokens of this repository's code and prose, read once): 84.8 s,
  **117.93 tok/s**, where main's executable takes 85.6 s, 116.76 (each first in a job of its own).
  The GPU's part is 9 to 13 ms a layer shorter in every piece and the drive takes it back there too.
- **The card after it idled**: a layer's products, run after the same work, took 33.5 ms; run after
  100 ms of an idle card, 47.0 (kbench). A piece's layer starts after its CPU's lap, which is where
  most of the 22 ms between the piece's clock (56.0) and `timing` (33.9) go.
- **Tried and not kept**: the halving by one thread in its registers (not the bits); the experts
  by expert in blocks and spread (22.3 → 17.1 ms a layer, the same sums, but beside a CPU lap five
  times as long).

### A piece's budget

`KEYHOLE_TIMES=1`, the run of record, ms a layer (`m1.txt`, main at c3724ae; `r1.txt`, the last
pair: main at 9d6b2c6 and this pass in turn):

| | main (`m1`) | main (`r1`) | this pass (`r1`) |
|---|---|---|---|
| piece of 1,024: until the picks are read (on the GPU's clock up to the picks) | 61.0 (56.0) | 61.1 (56.0) | **49.1 (44.1)** |
| the moves and the shared expert | 17.8 | 20.2 | 23.7 |
| the scratch: reads, packing, the copy and tables | 3.9, 3.3, 0.4 | 5.2, 3.0, 0.4 | 5.6, 3.1, 0.4 |
| the CPU's experts (waiting for the drive, computing and adding, `settle`) | 117.5 | 130.2 | 137.9 (86.1, 50.2, 1.6) |
| a layer, all of it | 204.3 | 220.5 | 220.1 |
| the VRAM experts by expert, on the GPU's clock | 21.6 ms, 3.14 µs a pair | 22.0, 3.20 | 22.5, 3.28 |
| piece of 330: until the picks are read (GPU's clock); the CPU's experts | 23.6 (20.9); 73.1 | 23.7 (21.0); 73.6 | 20.1 (17.3); 73.5 (49.3 the drive) |
| the prompt read, tok/s; written | 90.48; 43.52 | 85.75; 45.32 | 87.02; 45.11 |
| ms a token of the prompt: GPU and hand-offs, SSD, CPU experts | 3.0, 4.9, 3.1 | 3.0, 5.5, 3.0 | 2.5, 5.9, 3.0 |

A layer of the piece takes as long either way: what the GPU gives back reappears in the moves (which
wait for the reads of the experts they move in) and in the CPU's waits. The drive's log of each run
(`python -I ssdprobe/ssdlog.py r1-N.ssd`): 60,849 reads, 56.08 GB, the drive busy 16.57, 16.56 and
16.52 s of the run's 17.6, 17.5 and 17.6, at 3.39 GB/s, 95% of that time with 8 in flight. The
store's note (store.rs `READERS`) has this file at 4.4 to 4.7 GB/s with 8 in flight on 2026-11-27
and 4.8 with 12 to 32: the rate is the drive's state that day, not the depth.

`timing --batch 1024` (`m1.txt`, `a1.txt`), ms a position:

| | main | this pass |
|---|---|---|
| the GPU's part of a run of 1,024 alone | 2.07 | **1.53** |
| Q8_0 products (3.437 GB of weights) | 1.15 | 0.79 |
| IQ4_NL products (0.196 GB) | 0.29 | 0.16 |
| the routers (0.126 GB) | 0.04 | 0.02 |
| the VRAM experts position by position; the delta rule; the attention; norms and gates | 0.35; 0.29; 0.06; 0.05 | 0.35; 0.30; 0.07; 0.05 |

### The dense products

`kbench qlong 1024 5` (`k2.txt`; kbench's own model: random weights in the file's shapes and the
4-bit file's formats, qwen4.rs's layouts): every product a piece of 1,024 positions runs, µs at the
median of 5 rounds in alternation, each the best of 3 runs after the same work; every candidate
checked for the step kernel's bits at every position.

| product (runs a piece) | as built | in blocks of 64x16 | spread | both | `batch` takes |
|---|---|---|---|---|---|
| hc_attn_down Q8_0 324 x 10,240 (48) | 2,119 | 1,156 | 1,233 | 964 | both |
| hc_attn_up Q8_0 10,240 x 320 (48) | 4,750 | 4,725 | 2,956 | 2,474 | both |
| linear q,k,v,z,b,a Q8_0 16,480 x 2,560 (36) | 10,307 | 9,928 | 11,701 | 10,337 | blocks |
| linear out Q8_0 2,560 x 6,144 (36) | 4,767 | 3,658 | 4,617 | 3,739 | blocks |
| attention q,k,v Q8_0 13,312 x 2,560 (12) | 16,052 | 7,404 | 15,207 | 8,222 | blocks |
| attention out Q8_0 2,560 x 6,144 (12) | 4,876 | 3,655 | 4,654 | 3,745 | blocks |
| indexer q,k bf16 640 x 2,560 (12) | 993 | 798 | 599 | 499 | both |
| hc_ffn_down IQ4_NL 324 x 10,240 (48) | 1,849 | 1,123 | 1,207 | 855 | both |
| hc_ffn_up IQ4_NL 10,240 x 320 (48) | 4,813 | 4,808 | 2,929 | 2,533 | both |
| routers bf16 513 x 2,560 (95: 48, and the next layer's on h′) | 919 | 766 | 533 | 431 | both |
| shared gate, up Q8_0 1,280 x 2,560 (48) | 1,078 | 940 | 1,010 | 855 | both |
| shared down Q8_0 2,560 x 640 (48) | 1,713 | 1,708 | 913 | 896 | both |
| n-gram key, value IQ4_NL 12,800 x 2,560 (1) | 8,247 | 7,626 | 8,352 | 7,303 | blocks |
| **a piece's products, ms** | **1,684.7** | 1,405.9 | 1,383.8 | 1,116.3 | **1,088.1** (summed from these) |

- **Blocks** (`qwen4_kernels::blocked`): PRODUCT's workgroups taken in blocks of 64 tiles of rows by
  16 tiles of positions, kquant_kernels.rs's BLOCKED over this kernel's PERIOD classes of rows; each
  workgroup computes what it computed in the grid's order. Of the other blocks tried (32x16, 16x16,
  128x8, 32x32), none was faster than 64x16 by more than 3% on any matrix (32x16 on the linear
  layers' input, by 2.6%).
- **Spread** (`spread`): PRODUCT halved each (row, position)'s 64 thread-sums with 32, 16, ..., 1
  threads, each taking all 64 (row, position) pairs in turn while the rest waited at the barrier;
  spread, thread s takes the halving of pair s, every step of it, with the same barrier between
  steps, each add on two sums read from workgroup memory and written back. A pair's sums are 65
  apart, so that a wave's 32 threads reach theirs in 32 banks. It halves the time of the narrow
  products, whose walk is one or two words a thread, and costs the three largest shapes 2 to 11%.
- `batch(source, rows, cols)` spreads where a matrix has fewer than 2,560 rows or its rows fewer
  than 2,560 weights, and takes blocks always: qwen4.rs `product` makes every batch kernel so
  (Flash-Next's products, its head's, the 35B's routers). The test
  `products_give_each_position_the_same` holds `batch`, `spread`, and blocks cut by the grid's edges
  (3x1, 7x2) to the step kernel at every position, in IQ4_NL, Q8_0, f32 and Q4_0.
- **The halving in one thread's registers** (the first try, `k1.txt`) was faster still on the narrow
  products (hc_attn_up 2,876 µs alone, 2,309 in blocks) but not the bits on any matrix: the adds
  were the halving's, written as 63 lets after one barrier, and the driver's compiler orders such a
  chain as it likes. Spread keeps every add in workgroup memory.

**After an idle card** (`k2.txt`, the last line): a linear-attention layer's ten products in one
pass, ms, the same work in the same submission before it, or after the card idled 100 ms:

| | warm | after 100 ms idle |
|---|---|---|
| as built | 33.50 | 46.99 |
| each in its fastest form | 22.17 | 36.90 |

A piece's layer on the GPU starts after the CPU's lap of the layer before (70 to 140 ms, the GPU
idle for most of it once its experts by expert are done), and its clock up to the picks (56.0 ms on
main) is 22 ms above what `timing`, which runs every layer back to back, gives the same kernels
(33.9 ms: 1.59 ms a position without the VRAM experts and the shared expert). About 14 of the 22
are the idle card's; the rest was not taken apart. Not built: a card kept busy through the CPU's
lap spends power for a part of the piece the drive bounds.

### The run of record

The prompt and the written tokens, tok/s, each run with `KEYHOLE_TIMES=1`, the executables in turn in
one job:

| job | first | second | third |
|---|---|---|---|
| `p1`: main (c3724ae), this pass | 90.88; 44.38 | 87.00; 44.19 | |
| `c1`: this pass, main (c3724ae) | 92.96; 45.47 | 86.90; 45.10 | |
| `r1`: main (9d6b2c6), this pass, main | 85.75; 45.32 | **87.02; 45.11** | 86.20; 44.75 |

In `c1` the drive gave the first run 3.58 GB/s (busy 15.67 s) and the second 3.41 (16.46 s) for the
same 56.08 GB; what decides a run's read is where it stands in its job (each run reads about 90
GB, its load included), not its build. Job by job this pass reads 4.3% slower, 7.0% faster and 1.2%
faster than main, 1.3% faster on average: less than the first and the second run of a job differ.
A written token does not run these kernels.

**A read again**, `engine back $MFLASH $WARMQ $C/qwen-engine/code.bin --ctx 32768 --ram-gb 24 --batch
1024 --tokens 1` (`e1.txt`: the prompt from zero, the context taken back to 1,024 and the rest read,
then the prompt from zero once more with what the reads before left in VRAM and RAM): main 14.40 s,
3.90, **12.50 (108.3 tok/s)**; this pass, second in the job, 14.62, 3.77, **12.29 (110.2)**. The
last read's piece of 1,024 still waits 50.9 ms a layer for the drive (of a CPU lap of 102.6).

### A long read at depth

`KEYHOLE_TIMES=1 $E run $MFLASH $WARMQ long-10000.bin --tokens 1 --ctx 32768 --no-wait 0 --batch 1024
--ram-gb 24` (`l1-b4.txt`, `l1-main2.txt`, one job each). The prompt: `engine/src/tiers.rs`, then
`docs/architecture.md` as of c3724ae, 52,941 characters, cut at line ends into 8 chunks of at most
7,000 characters, each cut into tokens by `engine tokens $MFLASH "$(cat CHUNK)"`, joined: 16,267
tokens, of which the first 10,000 (u32 each). Ten pieces, the last of 784; the indexer chooses
from position 2,050 on.

| | main (9d6b2c6) | this pass |
|---|---|---|
| 10,000 tokens read | 85.6 s, 116.76 tok/s | **84.8 s, 117.93 tok/s** |
| the GPU's clock up to the picks, ms a layer, pieces 1 to 10 | 56.0, 60.1, 63.6, 64.0, 63.8, 63.4, 63.6, 62.6, 61.6, 50.3 | 44.1, 48.1, 50.8, 51.0, 51.1, 51.1, 51.0, 50.4, 50.0, 41.5 |
| the CPU's experts, ms a layer | 124.8, 96.9, 107.4, 110.0, 101.9, 90.2, 108.3, 77.8, 66.8, 71.3 | 133.5, 109.6, 121.4, 121.9, 113.5, 102.8, 115.3, 87.9, 75.3, 76.0 |
| of it waiting for the drive | | 83.1, 57.9, 68.2, 64.8, 58.6, 50.2, 59.5, 39.0, 30.0, 31.8 |
| ms a token: GPU and hand-offs, SSD, CPU experts | 3.2, 2.6, 2.7 | 2.6, 3.1, 2.7 |
| experts moved into VRAM; the picks VRAM, RAM, SSD held | 11,394; 63.5%, 33.4%, 3.1% | 11,396; the same |

Deeper in the context the GPU's part grows (the attention, the indexer) and the drive's waits
shrink as VRAM and RAM come to hold the text's experts, but in no piece do the waits fall below
what the GPU gives back: the pieces take as long either way.

### Tried and not kept

| tried | what it gave |
|---|---|
| each output's halving by one thread, in registers after one barrier | not the bits on any of 13 matrices (`k1.txt`) |
| spread on the largest products (16,480 and 13,312 rows of 2,560, 2,560 of 6,144) | 2 to 11% slower than blocks alone |
| `experts_many` and `experts_many_q8` in blocks of 64x16 and spread | the code prompt's piece of 1,024: 17.1 ms a layer for 22.3 on the GPU's clock, 2.49 µs a pair for 3.25 (`f1.txt`), the same sums (the products' test); beside a CPU lap of 124 to 132 ms the prompt cannot read faster by it |

### Not done, not checked (the seventh pass)

- **The drive**, which a read waits for: its rate by depth today (`ssdprobe rawN`) was not probed,
  and nothing here reads less from it. The levers are those of `results/reading.md`'s list (two
  pieces a layer at a time: each expert read once for both).
- **The gates with the head** (`back --vram-gb 5 --head MTP`, `44fb1d4e934ae8fc`), whose fanned
  product runs a batch's kernel: the test holds the Q4_0 kernels to a step's bits, the engine with
  the head was not run.
- **`KEYHOLE_IQ4`'s products into a row** (`into`), made through the same `batch`: not run (no gate
  asks for them); the 8-bit file and the 35B a token at a time and in runs of 8 (their batches only).
- **The idle card**: priced in kbench, not met in the engine.
- No control was run.

### The eighth pass: a piece with the drive at 6 GB/s

A study of 2026-11-29. Since the model's file was written anew in order (`results/placement.md`, "The
file written anew"), the drive reads it at about 6 GB/s where it read it at 3.4 to 3.5, and the run of
record's prompt reads at 134 to 147 tok/s where it read at 85 to 93. The question: whether a piece of
1,024 positions is still bounded by the drive, or whether the GPU's and the CPU's parts, which the
drive hid in the seventh pass, now bound it. One rig job on main as it is (2d479c9, whose engine is
e1917da's: the seventh pass merged, nothing in `engine/` changed since); outputs in
`results/cache/piece/` (not shipped). Nothing in the engine changed, so no gate was run. No control
was run.

```
KEYHOLE_TIMES=1 KEYHOLE_SSD_LOG=m1.ssd $E run $MFLASH $WARMQ engine/fixtures/qwen-code-prompt.bin --tokens 100 --ctx 32768 --no-wait 0 --batch 1024 --ram-gb 24
$E timing $MFLASH $WARMQ --ctx 32768 --batch 1024 --ram-gb 24
python -I ssdprobe/ssdlog.py m1.ssd --at 16.29 22.815 26.161   # the load, the piece of 1,024, the piece of 330, the written tokens
```

(The load ends at the log's longest idle gap; each piece where the log marks the ends of its 1,024
and then its 330 positions together.)

**In short:**
- **A piece of 1,024 is still the drive's.** It reads 35.42 GB (38,436 reads: 12,812 experts, 267 a
  layer) in 6.5 s, and the drive is busy 6.18 s of it, 95%, at 5.73 GB/s, 99% of that time with eight
  reads in flight; it stands idle 0.32 s. Before the rewrite the same piece read 35.69 GB with the
  drive busy 10.10 s of 10.2 at 3.53 GB/s (the fifth pass's log, as `results/reading.md` reads it
  in "The drive under the run of record's prompt"): the floor moved, and the piece moved with it.
- **A layer of it** takes 136.2 ms where it took 220.1: the drive's reads are 129 ms of it, the
  layer's own work without its waits for the drive about 120. So anything that makes the GPU or the
  CPU faster gives such a piece at most the 0.32 s the drive idles, 5%. Its 267 experts a layer are
  about as many as it needs outside VRAM (`route.py`'s 273 a layer for this prompt's first piece,
  `results/reading.md` section 1): reading less means reading each expert for more positions.
- **The piece of 330** (the old way): 14.62 GB in 3.3 s, the drive busy 2.69 s of it (81%) at 5.44
  GB/s, idle 0.56 s in 55 gaps of a millisecond or more, the longest 16 ms: about one a layer, as long
  as the GPU's part of such a layer up to its picks (16.5 ms on its clock), as before the rewrite.
- **The prompt**: 1,354 tokens in 10.1 s, 133.53 tok/s; 100 tokens written at 46.20. The room a
  faster GPU or CPU could use in it is what the drive idles: 0.88 s.
- **The card is still slow after its idle**: the piece's kernels up to the picks take 42.5 ms a layer
  on its clock where `timing`, which runs them back to back, gives about 24 (1.53 ms a position less
  the VRAM experts by position, 0.35, and the shared expert, 0.08, for 1,024 positions, and the next
  layer's router on h′); the piece of 330's take 16.5 for about 8. The hand-offs around them (the
  CPU's sums written, the picks, h′ and the guesses read back, the CPU's look at them) add 5.3 ms a
  layer (47.8 against 42.5). None of it was built: in the piece of 1,024 the drive would take it
  back as waits, and the piece of 330's 0.56 s of idle is the most it could give there.

### A piece's budget, before the rewrite and after

`KEYHOLE_TIMES=1`, the run of record, ms a layer: the seventh pass's build in its last pair (`r1`,
the file as downloaded) and the same code today (`m1-run.txt`):

| | before (the seventh pass, `r1`) | after (`m1`) |
|---|---|---|
| piece of 1,024: until the picks are read (on the GPU's clock up to the picks) | 49.1 (44.1) | **47.8 (42.5)** |
| the moves and the shared expert | 23.7 | 9.9 |
| the scratch: reads, packing, the copy and tables | 5.6, 3.1, 0.4 | 0.9, 3.6, 0.5 |
| the VRAM experts' tables | | 0.4 |
| the CPU's experts (waiting for the drive, computing and adding, `settle`) | 137.9 (86.1, 50.2, 1.6) | **73.1 (15.0, 56.3, 1.8)** |
| a layer, all of it | 220.1 | **136.2** |
| the VRAM experts by expert, on the GPU's clock | 22.5 ms, 3.28 µs a pair | 18.0, 2.60 µs a pair of 6,920 |
| piece of 330: until the picks are read (GPU's clock); the CPU's experts (the drive) | 20.1 (17.3); 73.5 (49.3) | 19.0 (16.5); 48.0 (22.2) |
| the prompt read, tok/s; written | 87.02; 45.11 | **133.53; 46.20** |
| ms a token of the prompt: GPU and hand-offs, SSD, CPU experts | 2.5, 5.9, 3.0 | 2.4, 1.7, 3.3 |

The moves fell with the drive: they wait for the reads of the experts they move in. The whole run's
reads are what they were (60,531 and 55.79 GB for 60,849 and 56.08), the drive busy 10.18 s of the
run's 12.0 at 5.48 GB/s where it was busy 16.56 of 17.5 at 3.39.

The drive's log by part (`m1-ssdlog.txt`):

| part | GB read | the drive busy | its rate then; 8 in flight | idle | the main thread waited |
|---|---|---|---|---|---|
| the load | 33.85 | 5.67 of 6.7 s | 5.97 GB/s; 88% of that time | 1.06 s | |
| the piece of 1,024 | 35.42 | **6.18 of 6.5 s** | 5.73; 99% | 0.32 s, in 18 gaps, the longest 46 ms | 0.75 s in 100 waits |
| the piece of 330 | 14.62 | 2.69 of 3.3 s | 5.44; 97% | 0.56 s, in 55 gaps, the longest 16 ms | 1.01 s in 192 waits |
| 100 tokens written | 5.74 | 1.31 of 2.2 s | 4.38; 42% | 0.85 s | 0.04 s |

What would move the floor is fewer bytes: the levers of `results/reading.md`'s ranked list that
read each expert once for more positions (two pieces of 1,024 a layer at a time; batches of 2,048,
a flag, which read 25% fewer experts and take 247 from VRAM).

### Not done, not checked

- The table in the head's Q4_0 products (its draft step) and in the K-quant files' IQ4_XS kernels.
- Why an engine run from a worktree's target folder reads prompts slower: the same code read the
  10,000-token prompt at 762 to 775 tok/s from there and 794 to 799 from the scratch folder, the GPU's
  clock the same; its waits for the n-gram layer's rows were longer (182 to 318 ms a pair against 155
  to 195).

**The gates on the final code** (merged with main 8ed25c6): `cargo test`, 168 passed; `kbench rewrites
nl`, the same bits; Qwen4-35B-A3B's 8-bit file `c01cb1a95f03ab1d` (a step, `--batch 4`, `--batch 46`, all
1,840 picks, 2,692 experts in VRAM), its 4-bit-experts file `7b1ae35bde8da98a` (a step, `--batch 46`,
5,086), its head's check, cache `eed15236e4922751` both ways; UD-IQ4_XS `ccedd55e2892fec9` (5,281),
UD-Q4_K_M `60a33d67c58763ac` (3,909); Flash-Next `f6619eb5c28cdb77` (a step, `--batch 46`, all 2,208
picks, 3,255), `back` the same bits at 9 of 9 rows, `2ccb92608d152a86`. Not run: the experts moving, the
budget of 8, the tokenizer and chat format (untouched).

### The seventeenth pass: a prompt's piece kernel by kernel, and its attention by key head

Qwen4-35B-A3B's 4-bit-experts word, a prompt read in pieces of up to 1,024 positions. In kbench a
piece's kernels up to its picks take 18.5, 19.0 and 19.7 us a position a layer for pieces of 100, 300
and 1,024 at position 8,192 (74.1, 227.7 and 806.2 ms for the 40 layers, each kernel timestamped); in
the engine's read of the chat prompt a layer of a piece of 1,024 takes 31.9 to 47.0 ms until its picks
are read, its CPU's experts 11.0 to 20.5. The question: where the GPU's part goes at this model's
shapes, which kernel is furthest from its floor, and how to cut it with every bit kept. One change is
kept. No control was run.

**In short:**
- **The attention is the furthest from its floor.** In a piece of 1,024 at position 8,192 (past the
  indexer's budget: a position attends to some 2,050), the attention took 216.1 ms of the 806.2, 21.6
  ms an attention layer against 1.5 of its multiply-adds. ATTEND takes a workgroup a query head and
  position, and each reads its key head's keys and values for itself, 8 times over for the 8 query
  heads of a key head: 4.2 MB a workgroup, 69 GB a layer from the card's caches.
- **Built: a piece's attention by a workgroup a position and key head** (`k::attend_group`;
  `KEYHOLE_GROUP=0`: ATTEND for every run, as before). Each key and value read serves the query heads
  that read it; each head's scores, maxima, sums and values are added in ATTEND's order, so every word
  of its output is ATTEND's. A step and any run of up to SHORT (8) positions keep ATTEND with their
  scores from ATT_SCORES, as before.
- **kbench**, a piece of 1,024 at 8,192, up to its picks as the engine submits it: 816.93 and 820.18
  ms to 662.37 and 662.29 (−19%); at Flash-Next's shapes (24 query heads over 2 key heads) 1,504.02
  and 1,509.86 to 1,194.43 and 1,198.04 (−21%).
- **The engine**: the 10,000-token chat prompt read at 935.65 tok/s for 822.69 (+13.7%), its first
  8,492 tokens (eight pieces of 1,024, then a piece of 300) at 938.66 for 831.71 (+12.9%); the same
  written text.
- **What is left**, by its gap to its floor (below): the delta rule (149.1 ms of a piece of 1,024, 45
  of it in its norms' sums), the linear layers' input product (156.8 for 67.6 of multiply-adds), the
  mixers' up and down products (108.6 for 30.1).

### How it was measured

kbench builds a piece's commands as the engine has them at this model's shapes. For a piece of more
than SHORT positions that now means the mixers' three kernels (low-rank step, up product, combine);
kbench had run a step's fused mixer for every run, which the engine never does for a piece: the
mixers' rows of a batch in earlier passes are a step's mixer's. Random weights in the file's layouts; the
engine's four copies of the recurrent state.

```
K=engine/target/release/kbench.exe
KBENCH_MODEL=35b KBENCH_COPIES=4 $K step 8192 N 3              # every kernel of a piece of N at 8,192, timestamped (N = 100, 300, 1,024)
KBENCH_MODEL=35b KBENCH_COPIES=4 [KBENCH_GROUP=0] $K engine 8192 1024 3   # the piece as the engine submits it; KBENCH_GROUP=0: ATTEND for every run
[KBENCH_GROUP=0] $K engine 8192 1024 3                          # the same at Flash-Next's shapes
KBENCH_MODEL=35b KBENCH_COPIES=4 KBENCH_DELTA=heldcutn $K engine 8192 1024 3   # the delta rule without its norms' sums (wrong numbers)
$K rewrites group                                               # the attention by key head against ATTEND, word for word
$K isa attend_group                                             # its registers and workgroup memory, 8 query heads a key head
```

The engine: `run` of the 4-bit word's file (`Qwen4-35B-A3B-Q8_0-experts-IQ4_NL`), the head's 4-bit
copy, 16 GB of RAM, a context of 65,536, the most likely token, 8 tokens written, `KEYHOLE_HALVES=0
KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`, on the chat prompt (`chat.bin`, 10,000 tokens) and on its
first 8,492 tokens; main (97ceee3) and this build in turn in one job, both executables run from the
same folder outside the repository.

### A piece, kernel by kernel

kbench, pieces at position 8,192, ms for the 40 layers, one timestamp after every kernel. The floor:
the multiply-adds at 11.5 T a second (80 compute units, 64 lanes, about 2.25 GHz). The bytes a piece
reads take 6.3 ms of it at 540 GB/s: no kernel is bound by its weights.

| kernel (runs a piece) | a piece of 100 | of 300 | of 1,024 | floor at 1,024 |
|---|---|---|---|---|
| the attention: attend (10) | 16.4 | 59.3 | **216.1** | 15.0 |
| linear: q, k, v, z, b, a, Q8_0 12,352 × 2,048 (30) | 15.0 | 45.2 | 156.8 | 67.6 |
| linear: the delta rule (30) | 13.4 | 40.7 | 149.1 | a chain down the positions |
| the mixers' up products, Q8_0 8,192 × 256 (80) | 6.5 | 18.9 | 63.1 | 14.9 |
| linear: out, Q8_0 2,048 × 4,096 (30) | 6.2 | 18.4 | 62.2 | 22.4 |
| the mixers' down products, Q8_0 260 × 8,192 (80) | 5.4 | 13.9 | 45.5 | 15.2 |
| attention: q, k, v, Q8_0 9,216 × 2,048 (10) | 3.8 | 11.5 | 40.0 | 16.8 |
| attention: out (10) | 2.1 | 6.2 | 20.6 | 7.5 |
| linear: the convolution (30) | 0.8 | 2.3 | 10.2 | |
| the indexer: scores (10) | 0.8 | 2.3 | 8.1 | |
| the rest: write-backs, low-rank steps, combines, router and picks, n-gram rows, the indexer's q, k and choice | 3.8 | 8.9 | 34.5 | |
| up to the picks | 74.1 | 227.7 | 806.2 | |

The attention is 14 times its floor. The delta rule's three norms a position (q̂ and k̂, and the gated
norm of its output: each a sum across the workgroup) are 45 ms of its 149.1 (`KBENCH_DELTA=heldcutn`:
820 to 775 ms up to the picks).

### The engine, main against this build

| | main (97ceee3) | this build |
|---|---|---|
| `chat.bin`, 10,000 tokens | 12.2 s, 822.69 tok/s | **10.7 s, 935.65 tok/s** |
| its 9 pieces of 1,024, ms a layer until the picks are read | 40.6 on average (31.9 to 47.0) | 34.1 (30.3 to 44.0) |
| the same pieces' CPU's experts | 14.4 (11.0 to 20.5) | 13.9 (10.9 to 19.0) |
| its first 8,492 tokens | 10.2 s, 831.71 tok/s | **9.0 s, 938.66 tok/s** |
| its 8 pieces of 1,024, until the picks are read | 41.0 (33.5 to 43.7) | 34.3 (30.7 to 38.1) |
| its piece of 300 at 8,192, until the picks are read | 8.4 | 7.3 |
| experts in VRAM | 5,407 and 5,407 | 5,406 and 5,407 |
| the 8 tokens written after: text, tok/s | the same text; 70.96 and 41.38 | the same text; 66.82 and 41.12 |

The 8 written tokens are no measure of writing: a step's kernels are not changed.

### What is left, for the next pass (priced, not built)

- **The delta rule of a piece**, 149.1 ms of a piece of 1,024: its three norms a position are sums
  across the workgroup inside the walk down the positions, 45 ms of it. The q̂ and k̂ norms do not
  depend on the state; taken for every position before the walk, in the same order, they would leave
  the walk the state's own work (built for runs of up to eight in the sixteenth pass, where it gave 0
  to 3%, and taken out).
- **The products of a piece** run at 2.3 to 4.2 times their multiply-adds: the linear layers' input
  156.8 ms for 67.6, the mixers' up products 63.1 for 14.9 and down products 45.5 for 15.2, the
  linear layers' output 62.2 for 22.4, the attention's q, k, v 40.0 for 16.8 and out 20.6 for 7.5. Each
  is tiles of 4 rows by 8 positions.
- **The attention by key head** itself: if the 158 ms that went are all the attention's, some 58 of its
  216.1 are left, four times its floor. Every position still reads its own 2,050 keys and values, where
  neighbouring positions choose mostly the same blocks.
- **A short piece's VRAM experts** (fewer than 512 positions) go by position: 1.26 to 1.28 us an
  (expert, position) pair with the IQ4_NL levels in workgroup memory (the sixteenth pass), where the
  experts by expert of a long piece take 0.71. A kernel by expert with the step's walk would read each
  expert once for several positions and keep a step's bits.

### Not done, not checked

- One pair of engine runs; Flash-Next's read in the engine was not timed (kbench's piece was).
- The registers at 12 query heads a key head were not taken (`kbench isa attend_group` builds 8).
- A conversation served through the server was not timed.

### The eighteenth pass: a piece's products, and its delta rule's norms

With the attention by key head, a piece of 1,024 at position 8,192 spends 662 ms up to its picks
(kbench engine). Six of the rows the seventeenth pass listed are products of one kernel, a batch's
tiles of 4 rows by 8 positions (`k::batch`): 388 ms for 144 of multiply-adds. The question: what
that gap is made of in the machine code, and which rewrite of the kernel, with every bit kept,
the machine code points to; then, the time allowing, the delta rule's norms. Two changes are kept,
each behind a switch. No control was run.

**In short:**
- **What a word of a thread's walk costs** (`kbench isa q8_batch`, the linear layers' input product,
  12,352 rows of 2,048): 16 loads, then about 230 instructions, of which 160 are the sums' own fused
  multiply-adds and multiplies, 32 the int8 weights made floats, and about 34 addresses. Every add of
  a word waits for that word's loads, asked for together just before it. After the walk, the
  halving: 129 instructions on workgroup memory and 8,704 bytes of it, in 6 dependent steps on one
  thread a (row, position).
- **Where a thread walks one or two words** (rows of 256 and 512 weights: the mixers' up products, the
  shared expert's down product), the halving is most of its work. **Built: the halving by pairs of
  threads** (`k::trade`; `KEYHOLE_TRADE=0`: as before) for rows of 512 weights or fewer: 24
  instructions on workgroup memory and 4,096 bytes. The mixers' up products 806 us for 1,155, the
  shared expert's down product 284 for 341 (kbench qforms); a piece of 1,024 up to its picks 647.23
  and 649.01 ms for 662.15 and 661.97.
- **Built: a piece's delta rule takes its norms eight positions at a time** (`k::delta_pieces`;
  `KEYHOLE_NORMS=0`: inside the walk, as before): a piece of 1,024 624.04 and 626.84 ms for 644.06
  and 647.40, a piece of 300 178.94 and 178.65 for 184.29 and 184.07.
- **The engine**: the 10,000-token chat prompt read at 997.85 tok/s for 974.44 (+2.4%); the same text.
- **Not kept**: the walk asking for the next word before this word's adds (the compiler put the
  waits back; 1 to 3%, inside the runs' spread), and the halving by pairs on longer rows (2 to 7%
  slower).

### How it was measured

```
K=engine/target/release/kbench.exe
$K isa q8_batch ROWS=12352 BLOCKS=64 PERIOD=8          # the batch's product as built, at the linear input's shape
$K isa q8_batch_up ROWS=8192 BLOCKS=8 PERIOD=1         # the mixers' up product, as built and by pairs (q8_batch_up_trade)
$K qforms 1024 5                                        # each Q8_0 product of a piece by form, the step kernel's bits checked at every position
$K rewrites delta                                       # the delta rule's forms against DELTA, every word of the output and of the state
KBENCH_MODEL=35b KBENCH_COPIES=4 [KEYHOLE_TRADE=0] [KEYHOLE_NORMS=0] $K engine 8192 N 3   # a piece of N at 8,192 up to its picks
```

The engine: as in the seventeenth pass, main (6da9918) and this build in turn in one job, both run
from the same folder outside the repository.

### The batch's product in the machine code

The kernel is compiled for one wave of 64 threads (its barriers left out by the driver): 106 VGPRs,
8,704 bytes of workgroup memory, no scratch. A thread takes every 64th word of its 4 rows, for 8
positions. One word, in the order the driver issues it:

| | instructions |
|---|---|
| loads: the 8 positions' inputs (16 bytes each), the 4 rows' weights and scales (a word each) | 16, asked for together |
| the waits | `vmcnt(15)` to `vmcnt(0)`: each add waits for the word's load it uses, the last for all |
| the sums' own: each dot4's first product, its three fused multiply-adds, the scale's fused multiply-add with its fp16 read in place | 32 `v_mul_f32`, 96 `v_fmac_f32`, 32 `v_fma_mix_f32` |
| the int8 weights made floats | 12 `v_bfe_i32`, 4 `v_ashrrev_i32`, 16 `v_cvt_f32_i32` |
| addresses and the walk | about 34 (16 `v_lshl_add_u32`) |

A thread's walk has 8 words at the linear layers' input (rows of 2,048 weights), 16 at the outputs
(4,096), 32 at the mixers' down products (8,192), 2 at the shared expert's down product (512) and 1
at the mixers' up products (256). The halving that follows (`spread`) writes the 32 sums, then adds
each (row, position)'s 64 on one thread: 63 `ds_load_2addr_b32`, 47 `ds_store_2addr_b32`, 63 adds
and 40 waits on workgroup memory, in six dependent steps, threads 32 to 63 idle; the driver zeroes the
8,704 bytes first (17 stores). On rows of 2,048 and more the walk is most of a thread's work; on rows
of 256 and 512, the halving is.

### Built: a piece's delta rule with its norms eight positions at a time (`k::delta_pieces`)

The delta rule of a run walks its positions in order, and at each took three sums across the
workgroup (q̂'s and k̂'s norms, and its output's), each with eight barriers (`total`). The q and k
norms do not depend on the state: a run of more than 8 positions now takes its positions eight at a
time, the eight positions' sixteen sums of squares by `total`'s tree side by side before the walk down
them, their eight outputs' after it, and each q̂, k̂ and ô the same expression of its sum. A run of 8 or
fewer walks as before. Bits (`kbench rewrites delta`): every word of the output and of each copy of the
state is DELTA's, runs of 1, 2, 3, 5, 8, 9, 64 and 300, one copy and eight. kbench engine, both with the
halving by pairs, `KEYHOLE_NORMS=0` and the kept form in turn: a piece of 1,024 644.06 and 647.40 ms to
624.04 and 626.84; a piece of 300 184.29 and 184.07 to 178.94 and 178.65.

### The engine, main against this build

The 10,000-token chat prompt, the 4-bit word's settings as in the seventeenth pass:

| | main (6da9918) | this build |
|---|---|---|
| with the halving by pairs alone: the read | 10.4 s, 958.90 tok/s | 10.2 s, 977.23 tok/s |
| its pieces of 1,024, ms a layer until the picks are read | 33.6 on average | 33.0 |
| with both: the read | 10.3 s, 974.44 tok/s | **10.0 s, 997.85 tok/s** |
| its pieces of 1,024, until the picks are read | 33.9 (28.9 to 44.4) | 32.6 (27.2 to 45.1) |
| their CPU's experts | 13.2 | 13.1 |
| experts in VRAM; the text written after | 5,404; the same | 5,407; the same |

The two jobs' main differ by 1.6% between them (958.90 and 974.44).

### What is left, for the next pass (priced, not built)

- **A word's instructions**: of about 230, 160 are the sums' own; the int8 conversion (32) and the
  addresses (about 34: 8 for the positions' inputs, 12 for the rows' weights and scales, the rest the
  walk's) are a quarter. The inputs' addresses differ by a uniform offset a position, which the
  loads' scalar offset could carry.
- **The products' waits**: a word's adds wait for its own loads. Asking for the next word first was
  measured (below) and the compiler did not keep it; a walk written out two words at a time, without a
  branch between its loads and its adds, was not tried.
- **The mixers' up products** are still 806 us for 187 of multiply-adds: a thread walks one word; of
  the kernel's about 430 instructions (`kbench isa q8_batch_up_trade`), 162 are the sums' own and
  about 130 the halving's (62 selects, 36 exclusive ors, 32 adds). A thread that kept its sums in an
  order of its own from the walk on would need no selects.

## Qwen4-35B-A3B on the engine: the gate and the first speeds

### A second round on reading and writing: 1,029 tok/s read, 2% more written, like for like (2026-12-06, night)

What a served session spends its time on set the round's aims (`python -I lab/logpasses.py LOG`, on the log of a
session of 262 requests at a context of 262,144 with 16-bit keys): 131,664 passes wrote 269,308 tokens, 2.05 a
pass, 30.7% of the passes with no draft and 39.3% with one, so a pass's fixed cost is what writing is made of
(0.1 ms a pass is 0.6% of the writing); reading was 20.6% of that session's time and 35 to 39% of two others',
77 to 86% of it in reads of 1,024 tokens or more; and at a full context the keys leave VRAM 1,899 of the
4-bit-experts file's 4,919 experts.

What went in, each with its own section or record, every one keeping the sums and their order:

- **The read's kernels**: a piece's attention by a workgroup a position and key head, the halving of a
  product's sums by pairs of threads where a row has 512 weights or fewer, the delta rule's norms eight
  positions at a time (`results/writing.md`, the seventeenth and eighteenth passes).
- **The read's CPU side**: a short piece as a pair of its halves, the embedding table read during the load, a
  piece's picks copied back as they are and its guesses and sums over the pool, and the CPU's product of an
  expert's gate and up over its columns in tiles, 4 vectors a decode (`results/reading.md`, "What a session
  reads", "A read where VRAM holds few experts", "The CPU's product of an expert over its columns in tiles").
- **The moves**: a prompt's moves that arrive late, a step's planning by the layers with an expert to come
  (above, "A prompt's moves off the read's critical path", "What the moves cost a written pass").
- **A pass's fixed costs**: the next runs' commands on a thread of their own, a drawn token's pick in one pass
  over the logits, the pass's guess by the caller's own draw (above, "What a drawn pass spends around its
  layers").
- **The server**: a request's conversation takes the tokens of the texts the render before encoded (above,
  "What a served request costs before its read").
- **unsloth's files**: IQ4_XS's levels from workgroup memory, a K-quant expert's read serving 6 pairs of a
  piece (`results/archive/reading-history.md`, "The files after the round on reading and writing, and at a full context").

What was measured and not built is in `docs/negative-results.md`: the head's drafts coupled to the sampler's
draw, the processor's cache as a tier by a layer's lately used experts, a piece's moves in chunks, the scratch
where VRAM holds few experts, all of an expert's vectors in one decode, and the kernels' rewrites that did not
pay.

**Like for like.** The build before the first round (`1563cf3`), the first round's (`97ceee3`) and this
round's (`4963b5f`), each from the same folder, in turn in one rig job a row, every run following the kept
drawn reply of 600 tokens to the session-like prompt of 10,000 (the command of "A round on reading and
writing", above; a context of 65,536 unless the row says otherwise). No control was run.

| load | build | written, tok/s | read, tok/s | ms a pass of 1, 2, 3, 4 positions |
|---|---|---|---|---|
| the word's (5,404 experts in VRAM) | `1563cf3` | 102.44 | 767.73 | 11.8, 15.5, 17.8, 18.3 |
| | `97ceee3` | 106.99, 107.48 | 846.67, 845.24 | 11.3, 14.5 to 14.7, 16.7 to 16.8, 18.3 to 18.5 |
| | `4963b5f` | **109.81, 109.66, 109.97** | **1,028.95, 1,029.94, 1,026.11** | 10.9 to 11.0, 14.3 to 14.4, 16.5 to 16.6, 18.0 |
| `--vram-gb 7` (3,955) | `97ceee3` | 101.89, 102.84 | 805.25, 823.88 | 11.7, 15.2 to 15.4, 17.8 to 18.4 |
| | `4963b5f` | **104.01, 104.97** | **975.96, 1,015.42** | 11.4 to 11.6, 14.9 to 15.1, 17.7 to 17.8 |
| a full context's experts (`KEYHOLE_KV16=1 --ctx 262144 --vram-gb 3.361`: 1,899) | `97ceee3` | 90.28, 91.03 | 666.31, 658.10 | 12.8 to 12.9, 17.8, 20.9 to 21.1 |
| | `4963b5f` | **91.83, 92.61** | **823.13, 838.99** | 12.6 to 12.7, 17.4, 20.9 |

- **The read**: 21.6% faster at the word's load, 22% at 3,955 experts, 25.5% where a full context leaves 1,899;
  against the build before the first round, 34% at the word's load.
- **The written reply**: 2.4% faster at the word's load, 2.1% at 3,955 experts, 1.7% at a full context's;
  against the build before the first round, 7.2%. A pass of one position takes 11.0 ms for 11.3.
- **A prompt of 100,000 tokens** (this repository's text, a context of 131,072, the word's load, one run each):
  100.8 s, 992.00 tok/s, for 122.8 s, 814.36 tok/s on `97ceee3`; a pair's layer 53.3, 51.2 and 55.1 ms at the
  first, the 25th and the 48th pair for 63.9, 62.7 and 65.7.
- **A scripted session** of eight requests against `engine serve` (`lab/session.py session`, the two builds in
  turn, twice): 11.8 and 11.7 s (reading 5.5 and 5.4, writing 6.2) for 13.1 and 13.0 (reading 6.7, writing
  6.3), the same 1,018 tokens.
- **unsloth's files at what a full context leaves them** (`--ctx 262144`, 16-bit keys, the same kept text,
  `97ceee3` then `4963b5f`): UD-IQ4_XS with 2,222 experts in VRAM (`--vram-gb 3.787`) wrote 88.35 then 90.04
  and 89.54 tok/s and read at 700.74 then 786.12 and 797.69; UD-Q4_K_XL with 1,642 (`--vram-gb 3.78`, 21 GB of
  RAM) wrote 78.16 then 79.48 and read at 580.09 then 640.28. The 4-bit-experts file is the fastest of the
  three there (92 tok/s written, 830 read).

**What a full context still costs**: against the word's load the reply is written 16% slower (92 tok/s for
110) and the prompt read 19% slower (831 for 1,029). The GPU waits 2.1 ms a written token for the CPU's sums
(0.5 at the word's load): the CPU computes 30% of the picks there, at RAM's rate, 2.9 ms a pass of one position
for 111 experts of 1.77 MB. Kernels do not reach that; holding more of the experts in VRAM at a full context
would (old positions' keys and values in RAM, `docs/negative-results.md`, "A long context's old keys and
values in RAM", measured before these rounds).

**The bits.** The 10,000-token read with its moves and 20 tokens written with the most likely token, kept
with `--save`, on `97ceee3` and on `4963b5f`: the same 19,905,692 bytes with 5,086 experts pinned (`--vram-gb
9`; md5 `2fe90cc09dd787fcc23a3be3ae59ebbd`), read at 847.22 and 1,030.56 tok/s; and the same 19,905,692 bytes
at a full context's 1,899 experts (md5 `dada4b5741d0965d2893ca48e996d45c`), read at 664.80 and 850.40.

**The gates on `4963b5f`**, each recorded hash: the 8-bit file `c01cb1a95f03ab1d` a token at a time, with
`--batch 4` and `--batch 46`, its head's cache `eed15236e4922751` both ways, the budget of 8
`ab9d8fa397960c8b`, the reply `46df262d3e0cafc5`, with experts moving `29eeef05169b0f04`; the 4-bit-experts file
`7b1ae35bde8da98a` (also `--batch 46`), with experts moving `8186ed5c33755dce` twice (`KEYHOLE_LATE=0`
`ff090eeae4de6577`), `--batch 46 --trades 0` `401d9f82e94733f6`; UD-IQ4_XS `ccedd55e2892fec9` (also `--batch
46`), by expert `891f4e9347a00485`; UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac` (also `--batch
46`), with experts moving `1473da52e9df4fdb` three times (`KEYHOLE_LATE=0` `21dc5e3f7572de96`), by expert
`df8e07a8ebf5956c`; UD-Q4_K_XL `381635b3faf68f69` (also `--batch 46`), by expert `c09200d20c5c058d`; UD-Q5_K_XL
`5cf04e8ebdc5db2d` (also `--batch 46`); UD-Q6_K_XL `0327825f23a1ce3d`; Flash-Next `f6619eb5c28cdb77` (also
`--batch 46`), with experts moving `17824bbef4fa73ec` and `af0aea7703ac6ea4`, `back` `2ccb92608d152a86`, the
budget of 8 `0887f49479e0968f`; every pick the lab's in each `verify`. `cargo test`: 172 passed.

**Not checked:** a served session at a full context with this build (the full context's rows above hold VRAM
to what a full context leaves, they do not read 262,144 positions); Flash-Next's speed (its gates pass); the
never-waiting word; UD-Q5_K_M's, UD-Q5_K_XL's and UD-Q6_K_XL's speed on this build.

### The scratch's experts from RAM without the CPU's packing (2026-12-07)

At a full context's experts (262,144 positions with 16-bit keys, `--vram-gb 3.361`: 1,899 experts in VRAM) a long
read's pair of pieces waits for the CPU: of a piece-layer of 1,024 positions the CPU's experts took 18 to 22 ms, and
the main thread packed the scratch's experts (RAM's that 32 positions or more picked, some 30 a piece-layer) into
memory the GPU copies from, 2.2 to 3.3 ms more (`results/archive/reading-history.md`, "A read where VRAM holds few experts").

**Off by default: on with `KEYHOLE_SCRATCH_RAM=1`.** Off, nothing of it runs: no RAM is taken at the load, no VRAM
set aside, the load as fast as without it, every output as before. On, the output is the same to the bit too
(from 32 positions, as without it); the cost is some 4 s of the load and 198 MB of VRAM's spare. What would make it
a default: the RAM taken lazily, once a long read first has a scratch of some size. On, at the full load, the chat
prompt read at 927.16 tok/s for main 09d919f's 861.73 (7.6% faster), written 92.72 for 92.96 (below).

What was built (`engine/src/qwen4/direct.rs`, `batch.rs` `scratch_plan`, `gpu.rs` `Importer`, `store.rs`):

- **The store's RAM is the GPU's own memory too** (VK_EXT_external_memory_host): 13.9 GB of the 16 GB store in 13
  pieces of whole slots, from its first byte (RAM_GB, 14). The driver keeps what it takes in place, so the store's
  lock and the working set it asked for let go of those bytes (`Store::driver_holds`), as a measurement of 2026-11-30
  found they must; nothing more of RAM is held. The driver's tables of RAM's pages took less VRAM than shows at a
  thousandth of a GB. The taking costs the load some 4 s: until the shared buffers were sized 11.50 and 11.82 s
  for main's 7.18 to 7.81 at the full load, a build's later runs; on a thread of its own beside the pipelines'
  making, which then took as long. A build's first run on this PC also has the driver compile its kernels anew
  (12.51 s with the switch off, 15.37 with it on): any new executable pays that once.
- **A long piece's scratch is laid out among the indexer's scores** (`Grouped::big`): a layer's attention writes
  them before it reads them, and between a run's picks and its next layer nothing reads them, so each round of the
  scratch's experts gets places of its own there (151 experts at a context of 262,144), the GPU lays all of them out
  before the layer's VRAM experts, and `long_experts` computes them in the same rounds, in the same order, as before.
- **The copy engine copies the 56 most picked** of them from RAM into a room of the run's own (A's and B's, 99 MB of
  VRAM each, beside the experts' room), as the file has them; a thread waits for each copy and sets the run's
  event, wgpu's queue waits for it (`Gpu::wait_for_copies`), and a kernel lays them out from the room as
  `kernels::split` lays a matrix out (a unit test: the same bytes). It lays any others out from RAM itself, a
  workgroup reading its 576 words in order. An expert in a slot past the RAM the GPU took is packed as before.
- **RAM's slots the GPU still reads are not written until it has** (`Store::gpu_reading`): which expert takes which
  slot is as it was, so RAM holds what it held; only a write into such a slot waits for the event.
- **All of it only while VRAM holds less than a third of the experts** (`scratch_copied`): there the CPU's experts
  are what a pair waits on. Otherwise the GPU is, and the scratch is packed as before (the default load: 5,356
  experts in VRAM). The rule counts experts in VRAM, so what each piece takes follows from the calls alone.
- **From 32 positions, as without it** (`SCRATCH_FROM_COPIED`). From 24 the read was faster still (below), but a
  long piece's sums then follow another split between the GPU and the CPU and its last bits move: measured, not a
  default.

Only for IQ4_NL experts as the file has them, and where RAM holds three quarters of the model's experts or more
(this file at 16 GB: 8,979 of 10,240), where it was measured: Flash-Next, the 8-bit file and unsloth's files take
no RAM and pack as before, also with the switch. `--scratch-from N` sets the threshold for every piece.

#### The speed

Each build follows one kept drawn reply of 600 tokens to the 10,000-token chat prompt (`--follow`), both run from
one folder, in turn in one rig job; the full load adds `KEYHOLE_KV16=1`, `--ctx 262144` and `--vram-gb 3.361`:

```
KEYHOLE_TIMES=1 KEYHOLE_SPARE_GB=1.2 KEYHOLE_BAR=0 KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1 \
  $E run $MQ4E engine/fixtures/qwen4-35b-warm-wiki-1200.bin $C/qwen-keep/chat.bin --tokens 600 --ctx 65536 \
  --ram-gb 16 --batch 1024 --head $HEAD4Q --temperature 1 --top-p 0.95 --top-k 20 --seed 1 --follow KEPT.bin
```

As it is, merged with main 09d919f, against that main in one rig job (one run each): with the switch off, the full
load's long read with 20 tokens written (`--tokens 20 --save`, the most likely token) kept the same 19,905,692
bytes on both; with `KEYHOLE_SCRATCH_RAM=1` (from 32 positions), at the full load, read 927.16 tok/s for 861.73,
written 92.72 for 92.96, the same passes.

As first built, on and from 24 positions (measured, not a default), merged with main 84b5b16, against that main,
in turn in one rig job each:

| load | build | read, tok/s | written, tok/s |
|---|---|---|---|
| full: 262,144 positions, 16-bit keys, `--vram-gb 3.361` (1,899 experts in VRAM) | main 84b5b16 | 877.16, 865.33 | 93.46, 92.08 |
| | this build | **973.14, 969.87** | 94.09, 89.84 |
| default: 65,536 positions (5,356 experts in VRAM) | main 84b5b16 | 1,025.31, 992.91 | 112.15, 110.00 |
| | this build | 996.40, 1,020.69 | 109.28, 111.01 |

Merged again with main 09d919f (the GPU's cache warm-up by the CPU's share), so, at the full load in one rig job:
read 973.77 and 938.78 tok/s for 856.29 and 859.40, written 93.74 and 91.37 for 93.22 and 92.57; the long read's
bytes the same as that main's from 24 positions, and the IQ4_NL file's scratch gate `1d3fc418c1c8fda7` on both.

At the default load VRAM holds more than a third of the experts, so the build packs as main does, to the bit; the
two read and wrote alike within what two runs of one build differ by. From 24 the read at the full load was 11.5%
faster, but its written passes were not quite the same ones: the read's last bits differ there, and three of the
reply's drafts were taken otherwise (passes of 3 and 4 positions: 3 and 2 for 1 and 3); a pass of one position
took 12.1 and 12.5 ms for 12.2 and 12.3.

What each step gave at the full load (read, tok/s; each against the build before in the same rig job):

| build | this build | the one before (8b63c8f) |
|---|---|---|
| the kernel lays the scratch out from RAM, in place; RAM's room waits for its reads | 904.62 | 862.94 |
| among the scores before the VRAM experts; writes into read slots wait instead | 888.94, 884.51 | 879.47, 832.55 |
| the kernel's reads through workgroup memory | 901.17, 874.64 | 869.77 |
| the copy engine, rooms of 32, from 32 positions | 929.62, 917.35 | 854.36, 853.43 |
| rooms of 56 from 24; rooms of 32 from 24; rooms of 32 from 32 | 971.80; 908.75; 894.17 | 855.08 |
| rooms of 56 from 24 (alone in a job, the first run of it) | 969.24 | |
| rooms of 96 from 16; rooms of 128 from 10 (the same job) | 935.86; 890.67 | |

Why the kernel alone gave little (`docs/negative-results.md`): its reads over the card's link took wgpu's queue as
long as the copy from packed memory had, and RAM's slots wait for them, which come after the layer the GPU is
running. The copy engine reads RAM within some milliseconds of the picks, beside the queue's kernels. Below 24
positions the GPU's part of a pair-layer grows past the CPU's (on the GPU's clock a pair-layer took 49.1 ms from
24, 51.0 from 16, 52.7 from 10; the CPU's experts of a piece-layer 14.6 to 15.3 ms, 9.7 to 10.6, 6.8 to 7.4). At
the default load (5,356 experts in VRAM) the GPU is the one waited on already: with the copy engine from 24
positions the read lost 1.6 and 3.5% (1,015.90 and 986.71 tok/s for 1,032.66 and 1,022.68), and from 32, one run
of each, 2.2% (1,005.79 for 1,028.05): hence the third, from which up none of it runs.

#### Exactness

- At a given threshold the scratch holds the same bytes and the same kernels compute them. The long read with its
  moves and 20 tokens written (the full load's command with the most likely token, `--tokens 20 --save FILE`) kept
  the same 19,905,692 bytes on the build before and on this one from 32 positions (the scratch among the scores,
  with and without the copy engine), and from 24 positions on this build and on the build before with
  `--scratch-from 24` (packing); so did this build merged with main 84b5b16 and that main from 24. Two runs of
  this build kept the same bytes. At the default load (a context of 65,536, 5,356 experts in VRAM, the same command
  without `KEYHOLE_KV16` and `--vram-gb`) the merged build packs as main does: the same 19,905,692 bytes on both.
  The IQ4_NL file's scratch gate, `verify $MQ4E $C4/warm-wiki-300.bin $C4/iq4/model-check-prose.bin --vram-gb 9
  --still --batch 46 --long 1 --scratch-from 1` (5,086 experts in VRAM, so the merged build packs there):
  `1d3fc418c1c8fda7`, all 1,840 picks, on the build before, on this one as built before the rule of a third (the
  kernel laying every round out from RAM, with and without the copy engine), and merged. A read that ends in a lone piece of 757 positions
  (the chat prompt's first 8,949 tokens), which goes as its halves of 378 and 379 (`Joint`), kept the same
  19,901,488 bytes at the full load on main 84b5b16 from 24 positions and on the merged build.
- From 24 positions at a full context's experts the GPU computes experts the CPU computed before, so a long piece's
  sums follow another split, as at any other threshold: that read's logits differ from the build before's from the
  first token written (the largest difference 1.25, the KL 1.45e-3 on average and 1.1e-2 at most, the most likely
  token the same at 20 of 20).
- No gate runs a piece of 512 positions or more but the `long` group's, which sets `--scratch-from 1`. On this
  build merged with main 84b5b16: the 8-bit file `c01cb1a95f03ab1d` a token at a time, with `--batch 4` and with
  `--batch 46`, its head's `mtp` `eed15236e4922751`, its reply `46df262d3e0cafc5` (all 3,760 picks); the 4-bit-experts
  file `7b1ae35bde8da98a` (also `--batch 46`), `--trades 0` `401d9f82e94733f6`, its experts moving
  `8186ed5c33755dce` twice; UD-IQ4_XS `ccedd55e2892fec9` (also `--batch 46`) and its long `891f4e9347a00485`;
  UD-Q5_K_M `bca5f6ec7b18dfa3`; UD-Q4_K_M `60a33d67c58763ac` (also `--batch 46`), moving `1473da52e9df4fdb` (three
  times), its long `df8e07a8ebf5956c`; UD-Q4_K_XL's long `c09200d20c5c058d`; the 8-bit file moving `29eeef05169b0f04`;
  `KEYHOLE_LATE=0` `21dc5e3f7572de96` (UD-Q4_K_M) and `ff090eeae4de6577` (4-bit experts); Flash-Next `f6619eb5c28cdb77`
  (also `--batch 46`), moving `17824bbef4fa73ec` and `af0aea7703ac6ea4` (`--batch 46 --trades 0`), its `back` the same
  bits at 9 of 9 rows, `2ccb92608d152a86`. `cargo test`: 175 passed.

#### Not done, not checked

- Flash-Next with this path (its 24 GB of RAM hold a third of its experts, and its long reads wait on the drive);
  a kernel for the 8-bit file's and unsloth's experts (not built); a served session at a full context; reads of
  other lengths; VRAM holding between a third and a half of the experts. No control was run.
- The load's 4 s: the taking could wait until a long read first has a scratch of some size.
- The rooms' 198 MB are VRAM beside the experts' room: at the default load the experts are as many as before, and
  the spare (KEYHOLE_SPARE_GB) is that much smaller.

## A long read on the RX 9070 XT: the balance's prices and the scratch's room (2026-12-13)

The question (after [cards-history.md](cards-history.md#tried-here-and-not-kept), "Tried here and not kept"): a long read on this PC
waits for the CPU (a piece-layer of 2,048: the CPU's experts 54 to 60 ms, the GPU's part 26), the
scratch gets no room in VRAM so no expert of RAM goes through the GPU, and the balance of a long piece's
experts (`engine/src/qwen4/batch.rs`, `Balance`, `scratch_choice`) is priced for the reference PC's CPU.
Proposed: give the scratch VRAM, and price the balance for the CPU it runs on.

Found: the balance's prices are the problem, though not in the direction expected. At the reference PC's
prices the balance takes **the GPU** for a pair's bound on this PC and **lends the CPU some 4 of VRAM's
hottest experts every piece-layer** (about 1,300 expert-position pairs, as many again as its own RAM
experts), which doubles the CPU's part. Priced for this PC, the CPU keeps its own experts, the scratch
takes 5 to 7 of RAM's, and a read of 17,814 tokens goes **31% faster** (1,409 tok/s for 1,072, three
runs each, alternated, on `6584162`; 21% in two rounds on `c956b67`, which this change is on). The scratch's own room in VRAM is not needed for that and costs more than it gives.

### The PC and the commands

RX 9070 XT (16 GB, PCIe 3.0 on this board), Ryzen 9 5900X (AVX2, no AVX-512), 32 GB DDR4; driver
32.0.32029.2010. UD-IQ4_XS as the qwen4-35b-iq4xs word runs it, with the head:

```
KEYHOLE_TIMES=1 KEYHOLE_BAR=0 KEYHOLE_TABLE=1 KEYHOLE_HEAD_LIST=65536 KEYHOLE_HALVES=0 KEYHOLE_WARM=share \
KEYHOLE_DEEP=0.9 KEYHOLE_SURE=0.5 KEYHOLE_SURE_DRAWN=0.5 KEYHOLE_FEW=1 KEYHOLE_SPARE_GB=1.2 \
$E run $MUX $F/qwen4-35b-warm-wiki-1200.bin PROMPT --tokens N --ctx 32768 --ram-gb 16 --head $HEAD4Q --draft 8
```

`PROMPT` is the 17,814-token prompt of this repository's text (`N` 64, or 32 in the sweeps) or the code
prompt (`$F/qwen-code-prompt.bin`, 1,354 tokens, `N` 256). Peak VRAM and RAM were sampled every ~1.5 s
by Windows' GPU memory counters beside each run. Other programs held about 4.2 GB of the card throughout
(a browser, the desktop, Steam): the budget at the load gave 4,112 to 4,524 experts in VRAM. Every
comparison below is within one rig job, its settings alternated.

### Before: where a piece-layer goes

Main (`6584162`), two runs each:

| | read tok/s | written tok/s | engine VRAM, peak | card, peak |
|---|---|---|---|---|
| 17,814 tokens | 921.45, 944.49 | 81.79, 84.06 | 11.82, 11.86 GB | 15.30, 15.25 GB |
| code prompt | 548.20, 546.70 | 119.36, 107.50 | 11.86, 12.51 GB | 15.24, 15.87 GB |

From the read's `KEYHOLE_TIMES` lines (pieces of 2,048 in pairs, the four whole pairs): the CPU's experts
**37.6 to 50.4 ms** a piece-layer; on the GPU's clock the other piece's layer up to its picks 18.6 to
20.3 ms and the VRAM experts by expert 11.3 to 12.2 ms (0.81 to 0.87 us a pair of some 13,900); a pair's
layer 92.7 to 125.1 ms; **for the scratch: reads 0.0**.

The balance's own numbers (printed by the change below): the CPU priced at 9.9 to 13.1 ms for its 102 to
124 RAM experts and 1,016 to 1,374 pairs, the GPU at 24.8 to 25.5 ms meanwhile. With the CPU that much
"shorter", `scratch_choice` gives it VRAM's experts that RAM holds as well ("the CPU taking VRAM's
experts", `docs/negative-results.md`, kept on 2026-12-08 for a gain within noise on the reference PC):
2.5 to 4.8 experts a piece-layer, 1,097 to 1,588 pairs, the most picked of VRAM's. Fitted to the CPU's
measured time over 40 piece-layers, a pair costs this CPU about **0.0135 ms** (the reference price
0.0088) and an expert about 0.04 (0.009); the GPU's pair about **0.0008 ms** (1.13 us) and its layer up to
the picks about 0.0085 ms a position (BALANCE_UP_CHUNKED 0.0088). The CPU is 1.5 times the price the
balance thinks, the GPU 0.7 times: the balance lends work in the wrong direction.

### The result

One rig job, three rounds, each round in the order OFF, ON, ON with the room, lending off (`KEYHOLE_VRAM_CPU=0`,
the engine's existing switch), then the code prompt OFF, ON, ON with the room. ON is
`KEYHOLE_BALANCE_PRICES=0.04,0.0135,0.0008,0.0085`.

**17,814 tokens, 64 written:**

| | read tok/s | written tok/s | CPU's experts, ms a piece-layer | the scratch / lent, experts a piece-layer | a pair's layer, ms | engine VRAM / host-visible, peak GB |
|---|---|---|---|---|---|---|
| OFF | 991.50, 1,102.39, 1,121.45 | 102.93, 104.30, 107.37 | 39.5, 35.5, 34.2 | 0.0 / 3.4 to 3.9 | 96.0, 86.9, 84.4 | 11.62 to 12.02 / 1.0 to 1.07 |
| **ON** | **1,410.83, 1,417.66, 1,399.74** | 98.38, 100.72, 85.67 | **17.5, 17.0, 17.7** | 5.1 to 7.5 / 0.4 to 0.6 | **66.3, 66.1, 67.2** | 11.54 to 11.90 / 1.0 to 1.07 |
| ON + room 56 | 925.38, 1,167.73, 1,070.54 | 97.61, 92.02, 82.95 | 27.5, 19.3, 21.7 | 5.8 to 7.4 / 0.4 to 0.6 | 97.2, 74.6, 80.7 | 11.87 to 12.15 / **13.88 to 15.02** |
| lending off | 1,373.75, 1,483.09, 1,332.76 | 99.82, 118.34, 89.45 | 20.5, 18.1, 20.8 | 0.0 / 0 | 68.6, 63.3, 69.4 | 11.82 to 12.04 / 1.07 |

Mean read: OFF 1,071.8, ON 1,409.4 (+31.5%), lending off 1,396.5 (+30.3%), ON with the room 1,054.6.
The GPU's own parts barely move (up to the picks 15.7 to 17.4 ms, experts by expert 10.2 to 10.7): the
pair's layer shortens by what the CPU no longer does.

**The code prompt, 256 written** (one piece, which is not a pair: the balance does not run, and the text is
the same in all nine runs):

| | read tok/s | written tok/s | engine VRAM / host-visible, peak GB |
|---|---|---|---|
| OFF | 568.03, 649.38, 548.49 | 114.91, 133.36, 130.61 | 11.82 to 11.86 / 0.93 |
| ON | 610.77, 629.31, 585.93 | 94.15, 133.93, 126.88 | 11.66 to 11.86 / 0.93 |
| ON + room 56 | **392.59, 400.16, 333.53** | **43.27, 67.14, 63.65** | 12.01 to 12.13 / 6.30 to 7.37 |

ON leaves the code prompt as it was (its spread is the runs'). Earlier sweeps of the same kind (two runs
each, 32 tokens written): OFF 1,016.50 and 1,007.03, prices `0.03,0.014,0.00084,0.0093` 1,356.12 and
1,548.53, lending off 1,298.13 and 1,544.88, those prices with the room 1,165.58 and 1,138.76.

#### Again on newer upstream: `dcd2b02` and `c956b67`

The runs above are on `6584162`; upstream moved twice while this was written up, and this change now sits
on `c956b67` (a long trading piece alone, the scratch's unreachable experts through the copy engine, the
copy engine's round after the packed ones). Each base built and checked in one rig job of its own:

- the code prompt, pinned as under "Exactness" below, upstream's `--save` against upstream, this change
  OFF and ON: KL 0.00e0, 63 of 63 each, at both bases;
- the 17,814 tokens, two rounds of upstream, ON, OFF (same settings as above):

| base | | read tok/s | written tok/s | CPU's experts, ms a piece-layer | scratch / lent | a pair's layer, ms |
|---|---|---|---|---|---|---|
| `dcd2b02` | upstream | 953.87, 1,005.71 | 82.20, 87.63 | 41.4, 39.7 | – | 98.8, 94.5 |
| | ON | **1,107.37, 1,305.18** | 88.41, 86.23 | 22.9, 18.8 | 5.3, 6.7 / 0.5, 0.4 | 84.8, 70.8 |
| | OFF | 1,056.82, 1,065.52 | 85.64, 85.20 | 38.0, 37.6 | 0.1, 0.0 / 3.5, 3.7 | 90.8, 89.5 |
| `c956b67` | upstream | 1,013.97, 1,005.58 | 99.52, 91.48 | 39.9, 40.1 | – | 95.0, 95.4 |
| | ON | **1,235.06, 1,213.94** | 94.58, 82.70 | 22.0, 19.1 | 5.6, 5.6 / 0.6, 0.5 | 75.6, 75.8 |
| | OFF | 914.47, 966.19 | 73.97, 62.91 | 44.6, 39.7 | 0.0, 0.0 / 3.7, 3.6 | 106.0, 97.6 |

The same mechanism at every base. On `c956b67` ON reads 21% faster than upstream (1,224.5 mean for
1,009.8). OFF runs upstream's code (unset, the choice is the same; bit-identical where checked), so its
slower runs there (914.47 and 966.19, its replies 62.91 and 73.97) are not the switch; it ran last in
each round, and why those runs were slower was not looked into. ON's replies after the read were again a little slower than
upstream's (82.70 to 94.58 for 91.48 to 99.52), as on `6584162`.

### The scratch's own room in VRAM: built, measured, taken out

Not part of this change. Built for the measurement as a switch (`KEYHOLE_SCRATCH_ROOM=N`, since
removed) that made a VRAM buffer of N experts for the scratch that the GPU lays out from RAM itself
(`direct.rs`; until now among the indexer's scores, which at a context of 32,768 hold none, the "no slots" of ../cards.md), counts it in the load's ledger so it is taken from VRAM's
experts (56 experts = 95.4 MB, some 56 experts fewer in VRAM), and takes that path at any count of
experts in VRAM. It works (the scratch was laid out from RAM from position 4,096 of the read on), but:

- **The room was not what was missing.** The scratch the CPU packs already has room in the batch's rows
  (`Grouped::to`): with the host's prices and no room the scratch took 5 to 7 experts a piece-layer that
  way, packing 1.1 to 1.6 ms of the CPU's time. The "no slots" applied only to the GPU-from-RAM path.
- **That path costs this PC more than it saves.** It has the GPU take the store's RAM (13.9 GB in 13
  pieces, on a thread, from the first long piece): the engine's host-visible GPU memory went from about
  1 GB to 13.9 to 15.0 GB, the read lost 25% against the same prices without it, and on the code prompt,
  where the taking runs beside the reply, the reply was written at half the speed. Reading RAM over
  PCIe 3.0 (13.5 GB/s, 0.13 ms an expert) is fast enough; taking the RAM for it is the cost.

So the switch was dropped; its numbers are kept here and in `docs/negative-results.md`. The "ON + room 56"
rows above are that switch's runs.

### Exactness

`--save` with main, `--follow` with each build, the experts held still:

| check | main → main | OFF → main | ON → main |
|---|---|---|---|
| code prompt, `--tokens 64 --still --batch 256 --vram-gb 9` (no head) | KL 0.00e0, 63 of 63 | **KL 0.00e0, 63 of 63** | KL 0.00e0, 63 of 63 |
| 17,814 tokens, `--tokens 32 --still --vram-gb 12` (no head) | KL 1.45e-3 (96.8%), 5.86e-4 (100%) | 1.59e-3, 3.09e-3 (96.8%) | 3.84e-3 (93.5%), 1.74e-3, 3.07e-3 (96.8%) |
| the same with `KEYHOLE_VRAM_CPU=0` in every run | 9.11e-4 (96.8%) | 9.90e-4 (96.8%) | 6.60e-4 (96.8%) |

Off, the code prompt is bit-identical with main; the long read is not repeatable even main against main
(its pairs read RAM's experts through the scratch and the moves as RAM holds them when they get there),
so OFF and ON there are judged against that floor: both lie inside main's own spread. ON is not exact by
design: experts computed by the GPU instead of the CPU, and the CPU no longer computing VRAM's lent
experts, sum in another order. The plain runs' 64-token replies after the long prompt differ between any
two runs, OFF included (text hashes repeat only by chance), for the same reason.

`cargo test --release --offline --no-fail-fast` (manifest `engine/Cargo.toml`), this change on `c956b67`:
233 passed, 0 failed, 1 ignored. Two new unit tests: the prices' parsing; the balance on a piece-layer
shaped as this PC's (the reference prices send nothing, this PC's send the most picked until the CPU is
no longer the bound, at most `most`, nothing where the GPU is the bound). No new build warning.

### What it means

- **The gain is in the prices, and most of it is stopping the loan.** Lending off alone gives 1,396 tok/s
  of the prices' 1,409: on this PC the CPU should never take VRAM's experts in a long read. The prices
  also let the scratch take the few most-picked RAM experts the CPU would otherwise compute.
- **The reply after a long read:** ON 94.9 tok/s mean for OFF's 104.9, lending off 102.5. Within the
  runs' spread (85.67 to 118.34) and not explained; the code prompt's replies, where the balance does not
  run, are unchanged. Worth a longer check before anything is turned on by default.
- **What this change ships:** `KEYHOLE_BALANCE_PRICES`, off by default (unset, the choice and the bits are
  as before), and the balance's line under `KEYHOLE_TIMES`; not the room. Two ways a default could follow, both
  to be judged on the reference PC: prices fitted at the load (the CPU's expert kernel timed on a few
  experts, the GPU's on its stamps) instead of a variable, or the loan turned off where the host has no
  AVX-512. The balance's choice then follows timing, so a read's bits would vary more between PCs; within
  one PC, fixed prices keep the choice a function of the counts alone, as now.
- **For this PC today**, with no new code: `KEYHOLE_VRAM_CPU=0` in the app's switches gives the same
  read speed.

**Not checked:** the reference PC (its CPU is the one the built-in prices fit, so it should see nothing
from OFF and the same as before from its own prices); other model files (UD-Q5_K_M's larger experts move
the prices); contexts past 32,768 (BALANCE_DEPTH not refitted); a served session; with the browser and
Steam closed (about 4.2 GB of other programs' VRAM, the same for every run of a job).

## unsloth's GGUF files of Qwen4-35B-A3B on the engine: the gate, the distance from the 8-bit file, the speeds

### The files after the round on reading and writing, and at a full context (2026-12-06, night)

The build before (1563cf3, with slots of each layer's size) and 97ceee3 (moves that arrive late and up
to 8 a step, the read's waits gone, a checking run's commands made ahead), both run from one folder,
one after the other in one job, each file following one kept text: the IQ4_NL-experts file's reply to
the session-like prompt with the most likely token (`--follow`, `GREEDY=1`), and its drawn reply
(`--follow`, temperature 1, top-p 0.95, top-k 20, seed 1). A context of 65,536, the 4-bit head, 16 GB
of RAM, `KEYHOLE_HALVES=0 KEYHOLE_HEAD_LIST=65536 KEYHOLE_TABLE=1`, every token's logits kept (which
costs every run alike). One run of each:

| file, text | experts in VRAM | written, tok/s | read, tok/s | RAM's share of the written picks | a pass of 1, 2, 3 positions, ms |
|---|---|---|---|---|---|
| UD-Q4_K_M, most likely | 4,859 | 99.13 → 105.50 (+6.4%) | 765.6 → 792.4 | 15.2% → 9.9% | 13.0, 17.3, 19.2 → 12.3, 15.6, 18.5 |
| UD-Q4_K_M, drawn | 4,859 | 93.28 → 98.86 (+6.0%) | 761.2 → 789.9 | 12.5% → 9.2% | 12.7, 17.2, 19.9 → 12.1, 16.0, 18.3 |
| UD-Q4_K_XL, most likely | 4,654 | 98.17 → 105.72 (+7.7%) | 763.9 → 792.1 | 16.2% → 10.6% | 13.2, 17.5, 19.6 → 12.2, 16.1, 18.2 |
| UD-Q4_K_XL, drawn | 4,654 | 93.07 → 97.65 (+4.9%) | 749.6 → 759.5 | 13.5% → 10.0% | 12.6, 17.5, 19.9 → 12.2, 16.6, 18.6 |
| UD-IQ4_XS, most likely | 5,871 | 106.08 → 107.23 (+1.1%) | 700.9 → 726.0 | 9.6% → 6.7% | 12.0, 15.9, 18.4 → 12.0, 15.3, 18.2 |
| UD-IQ4_XS, drawn | 5,871 | 96.07 → 102.73 (+6.9%) | 700.3 → 726.4 | 7.7% → 5.9% | 12.2, 16.8, 19.9 → 11.5, 15.5, 18.4 |
| UD-Q5_K_M, most likely | 4,239 | 88.71 → 90.59 (+2.1%) | 739.4 → 770.2 | 19.6% → 12.2% | 14.2, 19.1, 23.4 → 14.5, 18.9, 19.9 |
| UD-Q5_K_M, drawn | 4,239 | 86.65 → 86.28 (−0.4%) | 733.4 → 768.3 | 16.3% → 12.0% | 13.3, 18.9, 22.4 → 13.7, 18.3, 23.1 |

The moves that arrive late are made on every one of these files at these settings: 16 GB of RAM holds
every expert VRAM lacks and twice the moves' room (370 to 414 jobs in 600 tokens), and RAM's share of
the written picks falls by a quarter to a third. The read is 3 to 5% faster on every file but one
drawn run of UD-Q4_K_XL (+1.3%).

**UD-Q5_K_M's runs repeat less.** Two runs of 97ceee3 on one text wrote 90.59 and 95.74 tok/s (most
likely) and 86.28 and 87.73 (drawn), where two runs of one build on the IQ4_NL-experts file differ by
0.3%. With `KEYHOLE_LATE=0` the same job gave 87.40 and 74.57. The CPU's experts are what varies:
a layer whose one expert the CPU computes took it 89 to 135 us with late moves and 94 to 190 without
(UD-Q4_K_M's: 67 us; the same expert's bytes read from RAM, 36 us; `kbench kq` on this file's
experts, a call of one: 52 to 58 us). Not explained here.

**The read's experts by expert** (the GPU's clock, 97ceee3, a piece of 1,024 positions, the drawn
text): the IQ4_NL-experts file 5.2 ms a layer, 0.71 us an (expert, position) pair; UD-Q4_K_M 7.0 ms,
0.98 us; UD-Q4_K_XL 6.8 ms, 0.95 us; UD-IQ4_XS 9.0 ms, 1.20 us, for experts smaller than the
IQ4_NL file's (1.70 MB for 1.77). A pair of pieces takes 58 to 64 ms a layer on the IQ4_NL-experts
file, 63 to 67 on UD-Q4_K_M and 69 to 71 on UD-IQ4_XS.

#### A context of 262,144 with 16-bit keys

Each file's load at `--ctx 262144` with `KEYHOLE_KV16=1` and the word's settings (16 GB of RAM), on
97ceee3, and what the load says of a full context's keys:

| file | experts in VRAM at the load | at a full context | RAM's slots | experts VRAM then lacks | left to the drive at 16 GB | RAM that holds them all |
|---|---|---|---|---|---|---|
| IQ4_NL experts | 4,919 | 1,899 | 8,979 | 8,341 | none | 16 GB |
| UD-Q4_K_M | 4,390 | 1,666 | 6,913 | 8,574 | 1,661 | 20 GB (19.84) |
| UD-Q4_K_XL | 4,214 | 1,642 | 6,913 | 8,598 | 1,685 | 20 GB (19.90; 8,642 slots) |

A RAM slot of either K-quant file is 2,314,240 bytes, the largest expert's; the moves that arrive late
also want twice the moves' room beside every expert VRAM lacks, so 21 GB keeps them on through a full
context. RAM's slots are still of the largest expert's size: slots of each layer's size would hold
some 7,650 of UD-Q4_K_XL's experts in 16 GB, still some 950 short. Not built.

Its speed there (4d0280d, one job, each run following the kept drawn reply of the session-like
prompt with the drawn flags, `--ctx 262144`, `KEYHOLE_KV16=1`, the word's settings; VRAM held what a
full context leaves each file, by `--vram-gb 3.78`, 1,642 of UD-Q4_K_XL's experts, and `--vram-gb
3.361`, 1,899 of the IQ4_NL-experts file's; `--vram-gb` counts experts of a file's largest size):

| file, RAM | written, tok/s | read, tok/s | the written picks: VRAM, RAM, the drive | moves that arrive late | a pass of 1, 2, 3 positions, ms | the GPU idle for the CPU's sums, ms a token | the CPU's experts, ms a token |
|---|---|---|---|---|---|---|---|
| UD-Q4_K_XL, 16 GB | 70.55 | 599.3 | 57.6%, 41.8%, 0.6% (2.1 picks a token) | off: RAM holds 6,913 of the 8,598 VRAM lacks | 16.1, 22.4, 28.9 | 5.04 | 4.88 |
| UD-Q4_K_XL, 21 GB | 74.13 | 587.9 | 66.5%, 33.5%, 0 | on (624 jobs) | 15.1, 22.5, 27.1 | 3.80 | 4.34 |
| IQ4_NL experts, 16 GB | 88.41 | 694.5 | 70.2%, 29.8%, 0 | on (627 jobs) | 13.2, 18.3, 21.4 | 2.42 | 2.89 |

At 21 GB UD-Q4_K_XL wrote 5% faster than at 16, most of it the moves that arrive late, which 16 GB
leaves off (VRAM's share 57.6% to 66.5%); the drive's reads at 16 GB were few (none waited for). At a
full context it stays 16% slower to write and 14 to 15% slower to read than the IQ4_NL-experts file:
the CPU's experts, 4.3 to 4.9 ms a written token for 2.9. Single runs.

#### IQ4_XS's levels from workgroup memory

The GPU's kernels that decode IQ4_XS (UD-IQ4_XS's experts, UD-Q4_K_M's in layers 0 to 7) took a
code's level from a constant array, which this card's driver reads from memory with the weights'
loads; they now take it from a table in workgroup memory that each workgroup's first thread fills
(`kquant_kernels.rs` `shared`, as `qwen4_kernels/products.rs` `levels_shared` does for IQ4_NL). The
same levels, so the same bits: UD-IQ4_XS's gate `ccedd55e2892fec9` a step and as a batch of 46, its
experts by expert (`--batch 46 --long 1 --scratch-from 1`) `891f4e9347a00485` on both builds,
UD-Q4_K_M's `df8e07a8ebf5956c`; the `kquant` tests with UD-IQ4_XS's rows. `KEYHOLE_XS_LEVELS=0` takes
them from the constant array as before.

UD-IQ4_XS, 97ceee3 and the change in turn in one job, following the drawn and the most likely kept
texts: the GPU's shared and VRAM experts 1.74 and 1.69 ms a written token for 1.60 and 1.56 (8%
shorter, 3.0 us a VRAM expert for 2.9 and 2.8); written 104.38 → 105.01 and 110.41 → 111.94 tok/s
(+0.6%, +1.4%), passes of one position 11.5 and 11.6 ms for 11.4. A pass waits for the CPU's experts
after its picks, so only its layers whose experts are all in VRAM gain. The read is as fast as before
(728.4 and 728.0 tok/s): the experts by expert of a piece take 1.20 us a pair with either table.

#### What the read's experts by expert are made of on K-quants

`kbench isa` (the machine code the driver makes, as the engine's kernels are built) of the experts by
expert at the 35B's shapes: IQ4_NL's gate (`many`, ROWS=512 BLOCKS=64 PERIOD=9) and Q4_K's
(`many_q4k`, ROWS=512 BLOCKS=8), Q5_K's and Q6_K's down (ROWS=2048 BLOCKS=2):

| kernel | registers | workgroup memory | its loop | multiply-adds in it | the loop's instructions a weight and pair |
|---|---|---|---|---|---|
| IQ4_NL gate (4 rows, 8 pairs a workgroup) | 154 | 8,704 B | 480 instructions | 224 `v_fmac`, 32 `v_fma_mix`, 32 `v_mul` | 1.9 |
| Q4_K gate (8 rows, 4 pairs) | 131 | 4,096 B | 1,158 | 520 `v_fmac`, 120 `v_fma_f32` (the weights) | 2.3 |

Each IQ4_NL weight is a level looked up (32 `global_load_b32` a loop: its constant table, which the
experts by expert still read from memory) and the block's scale multiplies a dot product of 8, so its
decoding is shared by 8 pairs; each Q4_K weight is a four-bit extraction, a conversion and a fused
multiply-subtract of its own (144 `v_bfe_u32`, 144 `v_cvt_f32_ubyte0`, 120 `v_fma_f32` a loop), shared
by 4 pairs, and a weight's value must be that multiply-subtract for the step's bits. The loops'
density differs by a fifth, the pairs' cost by 35 to 40% (0.95 to 0.98 us for 0.71). Taking the
extractions away (the mask from workgroup memory, 49 of 144 left, the same bits) made the kernel 1
to 2% faster (0.94 us for 0.95 and 0.96 on UD-Q4_K_XL, the read unchanged): the kernel does not wait
for its instructions. Backed out (`docs/negative-results.md`). Its 4 pairs a column are the measured
best of 4x8, 8x4, 2x8, 2x4 and 1x8 (above, "Speeds"); what else it waits for, its loads' order or the
workgroups a compute unit holds, was not found in this sitting. (It is the bytes: below, "6 pairs a
read".)

#### The CPU's call of one K-quant expert

In a written pass a layer whose one expert the CPU computes waits 67 us for it on UD-Q4_K_M and 54 on
the IQ4_NL-experts file (`KEYHOLE_TIMES`'s table of the GPU's wait by layer, on 4d0280d), for experts 4 to 7% larger. `kbench kq` gives the
same gap outside the engine (calls of 1 to 10 experts of one input in 3 GB of locked RAM, the caller
spinning 250 us between two, the median of 150 calls a size): a call of one 52 to 58 us on
UD-Q4_K_M's Q4_K and Q5_K experts, 59 to 70 on its Q5_K and Q6_K ones (2.30 MB), 36 to 45 on the
IQ4_NL-experts file's (`kbench experts`); an expert more in a call costs at about RAM's rate on both
(29 to 34 us on 1.84 and 1.90 MB, a plain read of them 28.6 and 29.3; 25 to 29 on 1.77). So the excess is a call's, not its bytes': taking
a K-quant expert's rows one at a time (`KEYHOLE_KQ_ROWS=1`) or its down in 16 tasks as the IQ4_NL call
does, for 20, changed nothing (`docs/negative-results.md`). Not found.

#### 6 pairs a read: the experts by expert's loop written out

A piece of 1,024 positions on UD-Q4_K_M has some 7,150 (expert, position) pairs a layer on the GPU;
at 4 pairs a column a layer reads an expert's 1.90 MB some 1,790 times, 3.4 GB, 6.3 ms at the card's
540 GB/s of the 7.0 the layer takes; the IQ4_NL-experts file's kernel serves 8 pairs a read (3.0 ms
of bytes in 5.2). The shapes of 8 pairs had lost in `kbench kqmany` (Q4_K 4x8 9.16 ms a layer for
4x4's 8.01) with half the bytes: they were bound by something else. `kbench isa many_q4k@4x8` says
what: at 4 pairs the driver writes the loop over a unit's 8 vec4 out by itself, at 6 and 8 it does
not, and then picks a unit's words by a run-time index (20 `v_cndmask` a vec4) and waits for each
vec4's inputs as they come (12 `s_waitcnt` a vec4); no registers spill (149 at 4x8, 131 at 4x4,
`many` 154).

The kernel's text now writes that loop out, a copy for each vec4 with its number a constant
(`kquant_kernels.rs` `unrolled`): the same operations in the same order, so the same bits. `kbench
kqmany` on UD-Q4_K_M's file, a layer of 1,024 positions (gate, up, the activation, down and the sum),
in one run:

| gate and up, down | 4x4 | 4x6 | 4x8 | before, 4x4 |
|---|---|---|---|---|
| IQ4_XS, Q5_K | 10.44 ms | **8.93** | 9.34 | 10.10 |
| Q4_K, Q5_K | 8.28 | **7.56** | 8.91 | 8.01 |
| Q5_K, Q6_K | 8.83 | **8.43** | 8.98 | 8.56 |

Written out, 4x8 takes 218 registers, and 4x6 is the fastest: the columns are now of up to 6 pairs
(`kquant_kernels::TE`; `KEYHOLE_KQ_UNROLL=0`: the loop and 4 pairs, as before). Every shape gave
the grid order's sums to the bit, and the engine's gates of the experts by expert keep their hashes:
UD-Q4_K_XL `c09200d20c5c058d`, UD-Q4_K_M `df8e07a8ebf5956c`, UD-IQ4_XS `891f4e9347a00485`
(`verify ... --vram-gb 9 --still --batch 46 --long 1 --scratch-from 1`); the `kquant` tests with
both fixtures.

In the engine (one build, `KEYHOLE_KQ_UNROLL=0` and not in turn, each run following the kept drawn
reply of the session-like prompt): UD-Q4_K_XL's experts by expert 0.89 to 0.92 us a pair for 0.95 to
0.98, 6.3 to 6.6 ms a piece's layer for 6.7 to 7.0; the read 906.5 and 920.8 tok/s for 894.5 and
897.2 (+1 to 3%); the written speed as before (94.40 and 95.99 for 94.37 and 93.24).
UD-IQ4_XS, the same way: 1.12 to 1.14 us a pair for 1.21 to 1.23, 8.3 to 8.7 ms a piece's layer for
9.0 to 9.4; the read 855.6 and 856.4 tok/s for 834.4 and 826.1 (+3%); the written speed as before
(103.43 and 104.63 for 105.19 and 104.09).

**IQ4_XS beyond its bytes.** At 6 pairs a column UD-IQ4_XS's experts by expert still take a layer
some 1.4 ms more than UD-Q4_K_M's Q4_K ones in `kbench kqmany` (8.93 ms for 7.56) for fewer bytes
(1.70 MB for 1.90). Its loop looks each weight's level up in the workgroup table one load at a time
(`kbench isa many_iq4xs@4x6`: 249 `ds_load_b32` and 244 `s_waitcnt` in the kernel, for Q4_K's
conversions with no loads). Each level picked instead from four words of signed bytes by the code's
bits (no memory, the same values and bits: `891f4e9347a00485` by expert, `ccedd55e2892fec9` a step)
gave 392 `v_cndmask` and 187 registers, and a layer of 9.41 ms for the table's 9.23 at 4x6 (10.80
for 9.44 at 4x8, UD-IQ4_XS's file, one run each): not kept (`docs/negative-results.md`).

## Qwen3.8-Flash-Next: numbers

### Prompts in batches, exact: 100 tok/s; and why replies gained little

In `engine/src/qwen4.rs` and `qwen4_kernels.rs` every layer runs for all of
a prompt's positions at once, through the kernels a single token uses, and each layer's
most picked experts move into VRAM as the batch passes (the older model's rule,
`tiers::bulk`). The repeats, 2026-11-25, one rig job each.

```
$E verify MFLASH C/qwen-engine/warm-wiki-300.bin C/model-check-qwen.bin --vram-gb 9 [--batch 46 --still | --batch 46]
```

| 46 tokens against the lab's reference, 3,255 experts pinned in VRAM | picks | KL | hash |
|---|---|---|---|
| one token at a time | all 2,208 the same | 1.3e-9 | `f6619eb5c28cdb77` |
| one batch, nothing moves (`--still`) | the same | 1.3e-9 | `f6619eb5c28cdb77` |
| one batch with its 939 moves | the same | 1.3e-9 | `af0aea7703ac6ea4` |

A batch and a step give the same bits because every multiply-add in the kernels is written
in one fixed order (`fma`); the step's hash moved once for that (it was `14cda30d5048164a`
with another pin), its picks and KL did not. `--vram-gb 9` is the pin now (9.9534 no
longer holds one). A long batch has no reference, so it was compared with the engine
itself: the 1,354-token prompt read one token at a time and as one batch, tiers pinned
(2,531 experts in VRAM both times), and **the 100 tokens written after it are the same**.

```
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 100 --ctx 32768 --still --vram-gb 7 [--batch 1]     14.3 and 72.1 tok/s for the prompt
$E run MFLASH WARMQ C/qwen-engine/code.bin --tokens 100 --ctx 32768          (code.bin: the first 4,200 bytes of tiers.rs)
$E run MFLASH WARMQ C/qwen-ref/prose-tokens.bin --tokens 100 --ctx 32768
```

| With the defaults (moves on) | prompt, tok/s | reply, tok/s | the reply's experts: VRAM, RAM, SSD | a reply token, ms: GPU, SSD, CPU |
|---|---|---|---|---|
| code, 1,354 tokens in one batch | **103.3** (13.1 s) | 19.8 | 67.4%, 26.7%, 5.9% | 20.0, 20.4, 9.3 |
| prose, 46 tokens | 28.8 | 19.1 | 54.0%, 39.4%, 6.5% | 17.7, 22.1, 11.7 |
| before: one token at a time, the warm-up's hot set | 15 | 17.3 | 28.8%, 64.8%, 6.4% | 15.4, 23.8, 17.8 |

- **Prompts: 15 to 103 tok/s.** A prompt token costs 3.1 ms of GPU, 2.2 of SSD and 4.3 of
  CPU experts. Cut into pieces it is slower, since each piece reads its experts again (other
  runs: pieces of 256, 56.6 tok/s; of 512, 72.4). The control reads a prompt at
  740 tok/s.
- **The prompt's moves do what the replay said** (`lab/qtiers.py`: 54.2%): VRAM serves
  54.0% of the reply's picks after the short prose prompt, 67.4% after the long code one.
- **The reply gained 2 tok/s all the same**, for two reasons that are now the list of
  work. The SSD's 20 to 22 ms did not move, as predicted: 28 to 31 experts a token are
  read and waited for whatever VRAM holds. And the GPU's token grew by 4.6 ms for 185
  more experts: an expert in VRAM costs 25 us in a real token where the kernel alone
  takes 7 (a dispatch a layer, whatever the count).
- When the reply does not continue the prompt, the moves do not help it: after a
  Wikipedia prompt the model answered in an assistant's voice, and VRAM served 28.8% (another
  run: prompt 112 tok/s, reply 15.2).
- A batch costs VRAM: 0.57 MB a position of the longest batch allowed. 2,700 experts fit
  beside batches of up to 1,354, 2,978 beside 46, 3,022 beside single tokens.
- A batch call has a fixed cost of about 24 ms (48 round trips to the CPU), so pieces of
  one or two tokens run as steps. The head's short checking batches would pay it in full.
- The older model's gates on this build: `c1c4771a51453915`, `d8bafb6830d244c0`,
  `9a9fa6ab5cf22dd9` with `--still`, 46 tests.

### A long prompt: a quarter faster, and the drive under it

Prompt reading (main 93a8dc2, 2026-11-26). Its measure
on the 1,354-token code prompt, cold, hot set pinned at 2,350 experts, 24 GB, main's
engine and the new one in the same jobs; the check is the scripted session
(`results/clients.md`).

| a cold prompt | before | now |
|---|---|---|
| 1,354 tokens of code | 117 to 125 tok/s | **148 to 155** |
| 2,743 tokens of the encyclopedia | 129.0 | 149.8 |
| the scripted session's reading, never waiting | 49.3 to 50.1 s | **45.0 s** |

- **What was built.** A piece of 512 positions or more computes its experts on the GPU by
  expert, one read of an expert for up to 8 of its positions (2.9 us a position on the
  GPU's clock, 8 in a step): VRAM's experts, and through a scratch those of RAM that 32
  positions or more picked. The scratch and the results live in mixer buffers that are
  idle between a layer's router and the next layer: nothing is taken from the hot set.
  Such a piece reads ahead ten guesses a position for the next layer, a tenth of them for
  nothing. Its bits are not a step's, so shorter pieces go the old way (`--long N`,
  `--scratch-from N`); its gate is the picks and the KL (all 2,208, 1.3e-9, the run
  with every RAM expert through the scratch).
- **Why not twice, as computed before.** Two things measured. The GPU's
  fixed part of a batch is 63 ms a layer, not 22 (2.23 ms a position: Q8_0 products 1.39,
  arithmetic there at 3.7 T multiply-adds a second). And **under the CPU's time sat the
  drive**: 1,354 positions pick 405 of a layer's 512 experts, 19,440 in all (54 GB of the
  file's 68); 13,700 of them are read, 38 GB, 6.5 of the 9.0 seconds the prompt now
  takes. Taking the CPU's work away only uncovers that wait. The floor for such a prompt
  with this drive is about 190 tok/s; the experts picked by few positions each must come
  off the SSD whatever computes them, in exact routing.
- A layer of that prompt now takes 176 ms: 79 until its picks are read back, 15 the
  batch's moves, 15 the scratch, 67 the CPU's experts and their reads.
- **RAM kept by worth is on** (`store.keep_by_worth(400)`; `--keep lru` for the old rule).
  On the two 250-token replies of record it is worth a few percent either way (reads a
  token: code 25.5 by worth and 26.4 by last use, prose 26.8 and 26.4; never waiting's
  picks not held 5.3 and 5.4%, 5.6 and 5.4%): not the study's 14%, whose texts are long
  and whose counts had time to form. Left on; the gates do not move with it.
- **The long way, checked past 2,050 positions** (2026-11-26; the runs and scripts in
  `C/qwen-review3/`). The
  2,743-token encyclopedia prompt in pieces of 1,024, the third piece 695 positions from
  2,048, the hot set pinned (`--vram-gb 7`), moves on:

  ```
  $E run MFLASH WARMQ C/qwen-engine/wiki-tokens.bin --batch 1024 --vram-gb 7 --tokens 40 --learn OUT.bin [--long 100000 for the old way]
  ```

  The long way gives the lab's picks at all 103,200 picks of the first 2,150 positions
  (`C/qwen-long/wiki-2150-routing.npz`), the 4,800 past 2,050 among them, repeats to the
  bit, and writes the same 40 tokens as the old way (the same most likely token at 39 of
  39, KL 3.8e-4). The old way parts from the lab at 169 tenth picks with these settings:
  its own near ties. Not repeated.
- **What that check found, mended since (main a21edf9):** after a restart the counts of
  written uses were not put back, so a reply that never waits no longer repeated
  (confirmed by a run; exact output was not affected): what was written is now forgotten
  with the context. In a long piece an expert that went through the scratch and was then
  moved into VRAM was read a second time (up to 887 extra reads on that prompt): mended,
  and no faster for it on the two cold prompts (149.3 and 148.7 tok/s for 145.5 and
  149.4; 134.6 and 136.1 for 138.0 and 135.2: the runs). The long way counted
  such experts' picks as RAM's; the rule for written uses compared by a factor of 1,000
  that a long piece could pass. `verify --steps N` is the new gate of a piece's trades
  by written counts with experts moved (: all 2,208 picks, 1,709 moved).

## Kernels for Q4_K and Q6_K

### A batch

**The ceiling.** `$K kqbatch $MORN35 1354 5` (`batch1.txt`, `batch2.txt`): the card's fused
multiply-adds in registers (eight chains a thread, 2,048 workgroups of 256), 15.3 and 15.4 T a
second. The products' skeleton over plain f32 rows (a 4 MB matrix of 512 x 2,048, no decoding, every
row and input in the card's cache), 1,354 positions: 0.58 T a second at 4 rows a half-workgroup by 8
positions, 1.16 at 8 x 4. With no decoding at all the skeleton was slower than the K-quant kernels:
what a batch's product spent was not arithmetic.

**Why.** The grid's order takes a tile of rows for every tile of positions before the next tile of
rows, so every tile of rows reads every position's input once more. For `attn_qkv` and 1,354
positions at 4 x 8: 1,024 tiles of rows each read the 11 MB of inputs, 11.3 GB, beside 2.3 GB of
weights, and the 64 MB cache beyond the L2 served it at about 1 TB/s. Taken in blocks of 64 tiles of
rows by 16 tiles of positions (`product_blocked`: a workgroup computes what it did, in another
order), a block's weights and inputs (some 2 MB) stay in the 6 MB L2 while the card runs its 1,024
workgroups. T multiply-adds a second, 1,354 positions, each the step's bits:

| | 4x8 | 8x4 | 4x4 | 4x8 in blocks of 64x16 | 4x4 in blocks of 64x16 | 8x4 in blocks of 64x16 |
|---|---|---|---|---|---|---|
| `attn_qkv` Q6_K 8,192 x 2,048 | 1.64 | 3.42 | 2.02 | **4.29** | 3.83 | 3.82 |
| `attn_q` Q4_K 8,192 x 2,048 | 1.65 | 3.82 | 3.22 | **5.42** | 4.49 | 4.12 |
| `ssm_out` Q4_K 2,048 x 4,096 | 1.38 | 4.32 | 2.28 | 4.81 | **5.53** | 4.45 |

`$K kqlong $MORN35 1354 5` (`long1.txt`): every product of a piece's layers but the output, 12
candidates. A piece's products, ms: 4 x 8 in the grid's order (as it was) 1,032; 8 x 4 545; 4 x 8 in
blocks of 64x16 407, of 32x16 444, of 64x8 428, of 128x16 430, of 32x32 458; 4 x 4 in blocks 431 to
436; 2 x 8 in blocks 703 to 798; each matrix its fastest 395. `batch_shape` takes 4 x 8 in blocks of
64x16, and 2 x 8 in blocks of 128x16 for rows of 512 inputs (the shared expert's down: 552 µs for 766).

In the engine (the speed of record's command, `results/archive/ornith.md`; the engine before and after in
turn in one job; `timing --batch 1354` the GPU's part alone):

| | before | after |
|---|---|---|
| the GPU's part of a piece of 1,354, a position | 1.71 ms | 1.05 |
| of it the Q4_K products (0.645 GB of weights) | 0.72 ms, 897 GB/s | 0.22, 2,895 |
| the Q6_K products (0.215 GB) | 0.20 ms | 0.06 |
| the VRAM experts, position by position | 0.64 ms | 0.65 |
| a piece's layer on the GPU's clock: up to the picks, the shared and VRAM experts | 38.7, 28.5 ms | 21.0, 25.3 |
| the CPU's experts, a layer | 35.0 ms | 31.8 |
| the code prompt (1,354 tokens) read | 397.73 tok/s | 526.09 |
| 100 tokens written (`KEYHOLE_TIMES` on) | 121.95 tok/s | 120.79 |

The piece's layer is now its GPU's 21 ms up to the picks, then the longer of the GPU's experts and
the CPU's. llama.cpp's Vulkan build reads the same prompt at 610 tok/s (`results/archive/ornith.md`).

### The experts by expert

`$K kqmany $MORN35 1354 5` (`many2.txt`): 1,354 positions of 8 picks at random among a layer's 256
experts in VRAM, 10,832 pairs in 1,466 columns of up to 8; gate, up, the activation, down and the sum
in the engine's order. A layer, ms, and T multiply-adds a second:

| | the grid's order (as it was) | `experts_many`: blocks of 64x16 | 64x32 | 128x16 | 32x16 |
|---|---|---|---|---|---|
| Q4_K down | 15.67, 2.17 | **11.56, 2.95** | 11.60 | 11.65 | 11.78 |
| Q6_K down | 15.75, 2.16 | **11.61, 2.93** | 11.66 | 11.69 | 11.78 |

The same positions' sums in every order (`experts_for_a_run_alone_and_by_expert` holds the kernel,
the grid's order and blocks cut by the grid's edges to a run's bits). The engine does not compute a
35B piece's experts by expert yet.
