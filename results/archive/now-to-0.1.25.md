# Where things stood, to release 0.1.25

The page of record until 2026-12-24. Its speeds are in [docs/benchmarks.md](../../docs/benchmarks.md) now, what limits a token in
[writing.md](../writing.md), and what holds of the rest at the top of each topic's page.

The current numbers in one place, each with where it was measured. The records around this page
say how each came to be; when a newer measurement replaces one here, this page changes with it.
Last brought up to date: on 2026-12-23, Qwen4-35B-A3B's table, with release 0.1.25's numbers (its section's other lines
name their release). The Qwen3.8-Flash-Next
sections were not measured again then, but the latest release numbers were put at their top: Flash-Next's sessions are of 2026-12-04, its code reply with the
head and the moves of 2026-12-02 and 2026-12-04, the rest of 2026-11-30. The engine runs two families: Qwen4-35B-A3B and
Qwen3.8-Flash-Next. The records of the models it no longer runs (gpt-oss, Ornith-1.5, Qwen3.8-27B) are in
[archive/](README.md).

The reference PC: AMD Radeon RX 7900 GRE (16 GB), Ryzen 7 7800X3D, 32 GB of DDR5-6000, Fanxiang
S790 2 TB NVMe, Windows 11 (`rig.json`).

## Qwen4-35B-A3B

Flash-Next's architecture smaller: 40 layers of 256 experts, 8 of them a token, 35 billion weights. Its record is
[../writing.md](../writing.md#qwen4-35b-a3b-on-the-engine-the-gate-and-the-first-speeds), its files [../files.md](../files.md#unsloths-gguf-files-of-qwen4-35b-a3b-on-the-engine-the-gate-the-distance-from-the-8-bit-file-the-speeds) (unsloth's) and [../files.md](../files.md#downloaded-models). In 4 or 5 bits
all its experts fit VRAM and RAM, so no token reads the drive. The numbers are release 0.1.25's engine (2026-12-23) as
the app starts each file, the most likely token written, a context of 32,768 unless a line says otherwise: one run a
cell, the writing and UD-IQ4_XS's reads the faster of two ([../vs-llamacpp.md](../vs-llamacpp.md#keyhole-0125-the-releases-engine-beside-0124s-2026-12-23), "Keyhole 0.1.25"). How they came to be, round by round from 2026-12-05:
[archive/now-qwen4-35b-to-0.1.7.md](now-qwen4-35b-to-0.1.7.md).

| | UD-IQ4_XS | UD-Q4_K_XL | UD-Q5_K_M | UD-Q6_K_XL |
|---|---|---|---|---|
| Writing: the code prompt's reply of 3,000 tokens, tok/s | **296.45** | 281.78 | 249.54 | 215.53 |
| Experts in VRAM, of 10,240 | 6,554 | 5,188 | 4,725 | 4,163 |
| A tool's result: 1,200 tokens read in pieces of 150, tok/s | 1,267.94 | 1,054.86 | 1,075.39 | 950.84 |
| The same in pieces of 300 | 1,527.63 | 1,254.38 | 1,322.42 | 1,202.83 |
| 16,384 tokens, tok/s | 2,034.34 | 2,107.97 | 1,921.15 | 1,950.22 |
| A long read: 100,000 tokens at a context of 131,072, tok/s | **2,195.43** | 2,000.05 | 1,895.07 | 1,831.30 |

The 4-bit-experts file read the same 100,000 tokens at 1,882.74 tok/s. A chat's replies are drawn, and fewer drafts are
kept: twenty-four of them on UD-IQ4_XS, served with the app's settings at a context of 262,144, were written at 204.08
tok/s, 2.22 tokens a pass for the code reply's 4.22. Which experts VRAM holds moves a product's last bits, and with them a
near tie: UD-Q5_K_M's two runs of the code reply on 0.1.24 were two texts, one with an expert more in VRAM.

- **In 0.1.25** (2026-12-23): writing where the CPU has much to do, and long chats kept on the drive. Against 0.1.24's engine
  in one sitting the code reply is written 1.6% faster on UD-IQ4_XS, 1.3% on UD-Q4_K_XL, 5.0% on UD-Q5_K_M and 4.3% on
  UD-Q6_K_XL, with the same texts; five minutes deep in a chat of 113,000 tokens 4% (301.4 and 300.1 tok/s for 289.4); 100,000
  tokens are read 2.1% faster ([../vs-llamacpp.md](../vs-llamacpp.md#keyhole-0125-the-releases-engine-beside-0124s-2026-12-23), "Keyhole 0.1.25"; how: [../writing.md](../writing.md#a-long-runs-commands-the-moves-gaps-and-a-draft-step-without-its-checks-2026-12-22), "A long run's
  commands, the moves' gaps and a draft step without its checks", and [../reading.md](../reading.md#the-mixers-down-products-each-subgroup-by-itself-and-a-mixers-first-two-kernels-in-turns-2026-12-23), "The mixers' down
  products"). A chat of 125,193 tokens kept on the drive was back in 0.91 s, where reading it took 62.0 ([../long-context.md](../long-context.md#chats-kept-on-the-drive-keyhole_saveddir-off-unless-set)).

- **In 0.1.24** (2026-12-22): a prompt's kernels and a written pass's end. Against 0.1.23's engine in the same rig jobs, on
  UD-IQ4_XS: a tool's result in pieces of 150 and of 300 32 and 35% faster, with the same bits; 16,384 and 100,000 tokens
  11% faster each (on RDNA3's cards, by products in 32-bit floats: a long piece's last bits moved once); drawn replies
  served 4.0% faster (197.39 tok/s for 189.84) and the code reply 2.3%. On UD-Q5_K_M the pieces 19 and 28% and the long
  reads 23 and 26% ([vs-llamacpp-history.md](vs-llamacpp-history.md#keyhole-0124-the-releases-engine-beside-0123s-2026-12-22), "Keyhole 0.1.24"; how: [../reading.md](../reading.md#where-a-prompts-time-goes-and-what-could-halve-it), the sections of
  2026-12-22, and [../writing.md](../writing.md#a-written-pass-on-the-cpu-on-the-gpu-and-in-the-apps-window-2026-12-22), "A written pass, on the CPU, on the GPU and in the app's window").

- **In 0.1.21** (2026-12-19): a prompt's read up to 21% faster on this card, with the same bits: the matrix units' products
  in kernels placed for their threads, UD-IQ4_XS's experts by expert in a kernel of their own, a leaner long read. Against
  the engine before them, back to back on one day (other programs held some of the card, so 5,552 to 5,563 experts in
  VRAM for the table's 5,817): 100,000 tokens at 131,072 at 1,857 tok/s for 1,532 to 1,548, 50,000 session-shaped
  tokens at the app's 262,144 at 1,842 for 1,543, a tool's result in pieces of 150 and 300 at 920 and 1,028 for 877 and
  984, UD-Q5_K_M's long read at 1,447 for 1,343; writing as before (273.07 for 273.15)
  ([../reading.md](../reading.md#the-four-sections-of-2026-12-19-together)). Tune for this card searches these kernels'
  shapes too ([../tune.md](../tune.md#tune-for-this-card-keyhole-engine-tune-on-the-reference-pc)).

- **In 0.1.19** (2026-12-18): the VRAM experts' products, a written token's reads and a prompt's reads in kernels of
  shapes chosen for the card's maker. Against 0.1.15's engine in the same rig jobs, the code reply 9.3% faster on
  UD-IQ4_XS and 3.4% on UD-Q5_K_M (two runs each; one text in all four on UD-Q5_K_M, and on UD-IQ4_XS one of 0.1.19's
  runs parts from the others at its 2,277th token); against 0.1.15's table of 2026-12-16, the writing
  0.9 to 8.6% faster, the pieces of 150 1.8 to 30.1%, of 300 4.5 to 17.0%, the long reads 1.8 to 6.9%, on a newer
  driver and with more experts in VRAM ([vs-llamacpp-history.md](vs-llamacpp-history.md#keyhole-0119-the-releases-engine-2026-12-18), "Keyhole 0.1.19").

- **In 0.1.15** (2026-12-16): the drafting head drafts from its list of 32,768 tokens and from up to 4,096 tokens the
  context holds (`KEYHOLE_HEAD_SEEN`): the code reply 1.3% faster on UD-IQ4_XS against 0.1.14's engine in the same rig
  jobs (the same text, 4.20 to 4.22 tokens a pass on both), UD-Q4_K_XL and UD-Q6_K_XL 0.8 and 0.9% in one pair each;
  a long session's writing from its 60,000th token on 2 to 3% faster ([../drafting.md](../drafting.md#the-drafting-heads-list-with-the-tokens-the-context-holds-keyhole_head_seen-2026-12-15-off-unless-set), "The drafting
  head's list with the tokens the context holds"). The reads as before. A program's side requests no longer make the
  engine read a conversation again: two conversations taking turns at a context of 262,144 took 29.0 s for 114.5
  ([../long-context.md](../long-context.md#conversations-parked-in-ram-keyhole_parkn-off-in-the-engine-alone)).

- **In 0.1.11** (2026-12-13): UD-Q5_K_M writes 3.2 to 5.3% faster at a context of 32,768 and 3.3% at a load of
  262,144, from a call of the CPU's experts that shares its wake-ups and gives a task to a thread without allocating
  ([../writing.md](../writing.md#a-call-of-the-cpus-experts-its-wake-ups-shared-a-task-a-thread-nothing-allocated-2026-12-13), "A call of the CPU's experts: its wake-ups shared, a task a thread, nothing
  allocated"); UD-Q6_K_XL writes 2.5% more than on 0.1.8 and the other files as before. The long read of 100,000 tokens
  is 11 to 13% faster than on 0.1.8. A session-shaped read of 50,000 tokens at 262,144 on UD-Q5_K_M: 1,167.7 tok/s for
  0.1.10's 1,035.4 ([../reading.md](../reading.md#where-a-prompts-time-goes-and-what-could-halve-it), the sections of 2026-12-13).

- **In 0.1.12** (2026-12-14): a session's reads after its replies. With the replies written between
  them, a cycle of 24 reads took 8.4% less on UD-Q5_K_M at a context of 262,144 and 6.1% less on UD-IQ4_XS (reads of
  300 to 700 tokens some 20% less, a whole pair of pieces as before), the replies written as fast, and a fresh read
  of 50,000 tokens went at 1,269 tok/s for 1,173: a read no longer puts back the experts the reply before moved out
  ([../reading.md](../reading.md#a-sessions-reads-after-its-replies-2026-12-14)). In a real session on UD-IQ4_XS, reads of
  512 to 1,023 tokens went at 1,121 tok/s for 759, and the reads of the session before would take 6.4% less, some
  0.9% of a session; on UD-Q5_K_M 7.8% less, the reads of 2,048 to 4,095 tokens at 1,142 tok/s for 1,024.
- **Reads in 0.1.10** (2026-12-12, against 0.1.9 in one sitting, as the app starts each file): 50,000 tokens at a
  context of 262,144 at 1,456.63 tok/s on UD-IQ4_XS (0.1.9: 1,252.19) and 1,333.94 on UD-Q5_K_M (1,202.39); the code
  prompt in the app's pieces of 1,024 at 1,022.53 (797.85); pieces of 300 as before (587.51 for 587.42); writing as
  before (the code reply 248.92, the same text). What changed: a long piece's delta rule by chunks, its moves by the
  copy engine, a lone piece and a short last one read as a pair ([../reading.md](../reading.md#where-a-prompts-time-goes-and-what-could-halve-it), the sections of
  2026-12-12).
- **Against llama.cpp** (b13358, its newest build on 2026-12-16, the same files and PC, its best placement for each):
  written 54.98 tok/s on UD-IQ4_XS, 43.94 on UD-Q4_K_XL, 36.76 on UD-Q5_K_M, 34.34 on UD-Q6_K_XL, where 0.1.25 writes 5.4 to 6.8 times as
  fast (on the driver installed after llama.cpp's runs); 100,000 tokens read at 196.76 on UD-IQ4_XS, for 0.1.25's 11.2 times as fast; its own drafting (MTP, DFlash) wrote slower than without
  ([../vs-llamacpp.md](../vs-llamacpp.md#llamacpp-b13358-2026-12-16), "llama.cpp b13358"). b12977 wrote 45.53 on 2026-12-05. Without its drafting head the engine writes that reply at 111.82 tok/s.
- **A scripted agent session** of eight requests with tools' results: 9.2 s on UD-IQ4_XS (4.5 reading, 4.5 writing),
  15.1 s on UD-Q6_K_XL.
- **Where the reply is drawn** (a chat, a session's thinking) a pass keeps fewer drafts: on the 4-bit-experts file
  drawn replies were written at 142 to 174 tok/s with 1.8 to 2.2 tokens a pass, where the code reply above has 4.2
  ([drafting-history.md](drafting-history.md#the-drafting-head-trained-on-the-models-own-replies-drafts-kept-a-point-more-no-faster-2026-12-10), "The drafting head trained on the model's own replies"). `KEYHOLE_REJECT=1`, which
  the app and `chat.sh` set for the exact words with the head, keeps the head's drafts by rejection sampling: some 2.5%
  more written on the same passes, and another text for a seed ("The head's drafts kept by rejection sampling, built").
- **A long context.** Past a context of 131,072 the exact words hold the keys and values in 16 bits and the old positions' in RAM
  (`KEYHOLE_KV16`, `KEYHOLE_KVRAM`), so that they do not take the experts' room in VRAM. Two sessions in the app at a
  context of 262,144 wrote 168 to 175 tok/s on the 4-bit-experts file and 127 to 130 on UD-Q6_K_XL from 132,000 to
  255,000 tokens ([../long-context.md](../long-context.md#ported-free-below-its-cache-and-a-pool-of-the-blocks-it-does-not-hold-2026-12-10), "Two sessions in the app"). The app offers 524,288 for the exact words of the
  files in 4 to 6 bits: a session there on UD-IQ4_XS wrote 157.6 tok/s from 262,144 to 388,292 tokens and read at 809
  ([../long-context.md](../long-context.md#longer-contexts-524288-and-1048576), "A session in the app at 524,288").
- **The other files** were not measured on 0.1.12. Each file's mean KL from the 8-bit file on the code reply
  ([../files.md](../files.md#unsloths-gguf-files-of-qwen4-35b-a3b-on-the-engine-the-gate-the-distance-from-the-8-bit-file-the-speeds)): the IQ4_NL-experts file made on this PC 1.37e-2, UD-IQ4_XS 1.77e-2, UD-Q4_K_M 1.20e-2,
  UD-Q4_K_XL 9.44e-3, UD-Q5_K_M 5.90e-3, UD-Q5_K_XL 4.70e-3, UD-Q6_K_XL 5.38e-3. The larger a file's experts, the
  fewer VRAM holds and the more the CPU computes at RAM's rate.

**The gate.** Each file against the lab's 32-bit reference of its own weights, `verify ... --vram-gb 9
--still`, a token at a time and as a batch: the 8-bit file all 1,840 picks the lab's, the same most
likely token at 46 of 46, KL −1.2e-9, hash `e93550f604997915` (`c01cb1a95f03ab1d` on AMD's driver before 2026-12-17);
the 4-bit-experts file KL 1.3e-9, `2aeeb9fab5c7f800` (`7b1ae35bde8da98a`); unsloth's UD-Q4_K_M `60a33d67c58763ac`, UD-Q5_K_M `bca5f6ec7b18dfa3`, UD-IQ4_XS
`ccedd55e2892fec9`, UD-Q4_K_XL `381635b3faf68f69`, UD-Q5_K_XL `5cf04e8ebdc5db2d`, UD-Q6_K_XL
`0327825f23a1ce3d` (the commands: [CONTRIBUTING.md](../../CONTRIBUTING.md), "The gates"; the results:
[exactness-history.md](exactness-history.md#the-gate-2), "The gate", [../exactness.md](../exactness.md#the-gate), "The gate"). Release 0.1.25's own engine printed
every one of them, the eleven below and Flash-Next's, a token at a time and in a batch of 46
([../vs-llamacpp.md](../vs-llamacpp.md#keyhole-0125-the-releases-engine-beside-0124s-2026-12-23), "Keyhole 0.1.25").

**The files with packings under 4 bits** (2026-12-20, in the releases since 0.1.22): the same command against each file's own
reference, a step and a batch the same hash, every pick the lab's and a KL of about 1e-9 on each, their fixed weights
in their files' packings: UD-Q3_K_XL `daf2f2585054ae49`, UD-Q2_K_XL `a924dbce46f8426d`, UD-IQ2_XXS
`acb35a8928417615`, and of GSQ-RCO Q4_K_S `032586e621ce7fbd`, Q3_K_XL `75cd273a91991297`, Q3_K `4adf4dfd6a50d748`,
Q3_K_XXS `f301e0d66b569e62`, IQ3_S `45d7fa331a63d7af`, IQ3_XXS `e73214eb4b1653b3`, Q2_K_XL `0f73c25812215d8b`, IQ2_S
`da95289ab7c01991` ([../files.md](../files.md#the-files-with-packings-under-4-bits-2026-12-20), "The files with packings under 4 bits").

## Qwen3.8-Flash-Next

### Speed

**The latest measured on a file just written anew, release 0.1.3's engine on 2026-12-08** ([vs-llamacpp-history.md](vs-llamacpp-history.md#keyhole-013-writing-3000-tokens-2026-12-08),
"Keyhole 0.1.3"): with the head, the code prompt's reply of 3,000 tokens at **61.47 tok/s** never waiting and 36.00
exact, a reply of 250 tokens at 68.51 and 42.92, the prompt read at 213.25 tok/s, the file read at 6.21 GB/s. Release
0.1.15's engine on 2026-12-16, on the same file not written anew since (the drive at 5.3 to 5.5 GB/s) and as the app
starts it (0.6 GB of VRAM left free, where those runs left 0.5): 52.25 tok/s never waiting, 27.05 and 29.58 exact, with
0.1.14's engine at 29.61 between those two, the same text, picks and moves; the prompt at 196 to 198 tok/s
([vs-llamacpp-history.md](vs-llamacpp-history.md#keyhole-0115-the-releases-engine-2026-12-16), "Keyhole 0.1.15"). llama.cpp b13358 writes 5.36 tok/s on the same file that day
(every expert on the CPU) and reads the prompt at 17.58: 9.7 times never waiting, 5.5 times exact, 11 times the
prompt; b12977 on 2026-12-08's fresh file gave 5.28 and 21.52 against 0.1.3's 61.47 never waiting. The table below is older, of 2026-11-30 to 2026-12-04.

The default mode (`qwen`): never waiting for the drive, with the drafting head where its file is.
`run` writes 250 tokens after the prompt: `$E run $MFLASH $WARMQ PROMPT --tokens 250 --ctx 32768
--ram-gb 24 --no-wait 0 [--head $HEAD]`, with `KEYHOLE_TIMES=1` for the parts.

| What | With the head | Without |
|---|---|---|
| The code reply (`$F/qwen-code-prompt.bin`, 1,354 tokens) | 66.78 tok/s on `4d5c1ad` (2026-12-04, night: the ninth and tenth kernel passes), where the engine at `9a12c15` wrote 66.24 in the same job (a first pair of the same two engines read 61.70 and 65.46: the job's first run was the slower, so the kernels gave Flash-Next's reply about 1%); 61.2 to 64.0 on 2026-12-02 | 50.6 to 50.9 tok/s |
| The prose reply (`$F/qwen-ref-prose-tokens.bin`, 46 tokens) | not measured since the head's last change | 47.7 to 48.2 tok/s |
| Claude Code sessions (`lab/logparts.py`) | 53.8 tok/s on 2026-12-04, 26 requests and 58,032 tokens (56.2 and 52.7 at contexts under 16k and 16k to 32k; 3.19 tokens a pass, 79% of drafts kept; [../clients.md](../clients.md#what-a-coding-client-asks-of-the-engine)). Before the moves' copy engine and BAR, on 2026-11-30, 46.9 and 46.3 tok/s in two sessions: 17 requests and 48,788 tokens (47.5, 49.7 and 44.4 at contexts under 16k, 16k to 32k and 32k to 48k; 3.12 tokens a pass, 78% of drafts kept), and 96 requests and 152,696 tokens (47.4, 46.0 and 46.3) | 42.0 tok/s: 51 requests, 62,052 tokens; 44.3, 40.7 and 41.3 |
| Reading a prompt (the code prompt, 1,354 tokens) | | 190.36 tok/s on release 0.1.5's engine (2026-12-09), and 213.25 on 0.1.3's with the file just written anew (2026-12-08, above); 172.10 to 187.56 on 2026-12-04 ([../reading.md](../reading.md#where-a-prompts-time-goes-and-what-could-halve-it)); 170 to 176 before. An earlier figure here, 178.05, is in no record and was taken out |

The sessions did different work, so they compare roughly; the replies are one run each in one
sitting. Exact mode and the other modes: [docs/benchmarks.md](../../docs/benchmarks.md).

