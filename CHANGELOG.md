# Changelog

## 0.1.37 (2027-01-02)

### The engine (`engine/`)

- **Fixed: ISTA-DASLab's GSQ-RCO files of Qwen4-35B-A3B and the uncensored copy were written to in Qwen3.8-Flash-Next's chat format.** The engine knew Qwen4-35B-A3B's by the exact text of the template in unsloth's files. Those files hold Qwen's own text of it, which writes the same prompts, and were taken for the other model.
  So the model read other words for its tools and its effort than it was trained on, a tool's results in your turn in place of one of their own, and `xhigh` as the effort where none was set, for `high`. Replies came all the same, so nothing showed it. Fine-tunes that kept that text had it too: Agent-Venus-35BA3B ended its turn in the middle of its thinking in 23 of 60 replies to requests of a chat with tools, and in none of 60 in its own format. It now goes by what a template writes, and a fine-tune with a template of its own, or none, by which of the two models it is. Every version that runs these files does this; a chat begun before is read anew once.
- **Fixed: an expert of NemoChonk-Nano could go wrong in RAM.** From then on a reply or a long prompt that used it ended in "no score of the next token is a number", or went wrong without a word. An expert that leaves the graphics card for the PC's RAM is laid out anew by the processor when it has time. One that went back to the card and left it again before its turn came stood in the line twice and was laid out twice.
  It happens most where a long chat and small ones take turns, as with an agent that has each command checked in a chat of its own, and on a PC whose memory holds every expert, so that nothing waits for the drive: one with a card of 20 or 24 GB, or with much RAM. All earlier versions do this. Most likely what [@niclashoyer](https://github.com/niclashoyer) met, whose logs led to it ([#127](https://github.com/iTroy0/Keyhole/issues/127), [results/exactness.md](results/exactness.md#nemochonk-nano-an-expert-laid-out-twice-for-the-processor-2027-01-02)).
- **Fixed: NemoChonk-Nano with its drafting head could end the engine in the middle of a reply** with "the store reads what left VRAM before it has landed", on a graphics card whose copies go through its one queue: AMD's cards under Linux with Mesa's driver, and graphics built into the processor.
  An expert that the head had just drafted with could be chosen to come back to the card in the very moment in which it left.
- **NemoChonk-Nano looks after itself where its numbers break.** Where a score of the next token is no number, something in memory is most likely damaged, and the engine ended there. Now it holds every expert in VRAM and RAM against the file, loads the damaged ones anew and goes on. Only the reply at hand ends, with an error that says to send it again, and nothing that was computed before is used any more, chats kept on the drive among it.
  The log says which experts were damaged and how, so that a report of such a line shows the cause. With 81 of 13,551 experts damaged on purpose the engine found those 81 in 28 s, and its replies were the same as before to the letter ([results/exactness.md](results/exactness.md#nemochonk-nano-an-expert-laid-out-twice-for-the-processor-2027-01-02)).
- **Other makers' files of Muse Glimmer 1.5 and NemoChonk-Nano run**, uncensored copies and fine-tunes among them, each computed in the packings its file has. Of 35 files of Muse Glimmer in the 45 most downloaded repositories 34 are taken, by their headers, and of 53 files of NemoChonk-Nano in 21 repositories 43, for 12 before.
  What is not taken says why in a sentence. New for Muse Glimmer are matrices in the older packings Q4_0, Q4_1, Q5_0, Q5_1 and IQ4_NL and an embedding in any packing; for NemoChonk-Nano experts in Q3_K and Q2_K, matrices in Q2_K to Q6_K, small tensors in 16 bits, and files that hold a drafting block of their own, which is passed over
  ([docs/custom-models.md](docs/custom-models.md), [results/glimmer.md](results/glimmer.md#other-makers-files)).
- **Fixed: a model file of your own with a damaged or unusual header could end the engine, or run and write nonsense.** It is refused before it loads now, with a sentence that says what is wrong: a tensor of another shape than the file's settings give it, a vocabulary of another length than the model's, a tensor with nothing in it, settings that no kernel takes. So are drafting heads of another model, and vision files, of which a wrong one ended the engine when the first picture came.
  A control token without a name, with which the first request never ended and took ever more memory, is passed over. Of 188 files and headers at hand the engine takes the same as before.
- **A fine-tune that stops while it thinks goes on.** Some end their turn in the middle of their thinking, with no answer and no call. The reply came back empty, and asked to continue they did the same again. The engine now closes the thinking in the place of that end, as the model's own chat format does, and the model goes on.
  Agent-Venus-35BA3B did so in the other model's chat format (above), and all 23 such replies went on to a call of a tool. A model that closes its thinking itself is not touched ([docs/custom-models.md](docs/custom-models.md#a-fine-tune-that-stops-while-it-thinks)).
- **The draft model, the drafting head and the vision file are found by themselves** for both models, as for Qwen4-35B-A3B: `--mtp default` and `--vision default` take the first that fits beside the model's file or in the models' folder. `engine inspect` says of any file which model it is of, its packings, what it takes of VRAM and what goes with it.
- **Fixed: a chat changed in an earlier place was written to the drive whole again**, with Keep long chats ready and any model: where a message some 1,000 tokens or more back was edited, or a long reply asked for again, 1.3 to 6 GB for 100,000 tokens. What stands behind the change is written now.
- **Fixed: with Keep long chats ready, a chat with Muse Glimmer was written to the drive whole again** at its first save behind every change of chat and every start, 1.3 GB for 100,000 tokens, where the tokens added since are enough. While that went on the chat was not on the drive, so a stop in the middle of it lost the kept one, and it was read anew.
  A chat in which a reply had several texts or several thoughts was not known there at all: behind a start of the engine it was read from its beginning. All versions since 0.1.34 do both.
- **Fixed: Muse Glimmer did not start with a context of, say, 6,000 tokens.** Between 3,073 and 8,064 tokens the engine ended in a panic at the load, unless the length came out near a multiple of 1,024. A card with AMD's matrix units that reads and writes faster, as it does by default, was not affected. Such a context is filled up to the next 1,024 now. All versions since 0.1.34 do this.
- **Muse Glimmer reads long prompts 21 to 24% faster on an RX 6800 XT, with the same bits** ([#137](https://github.com/iTroy0/Keyhole/issues/137)). With Faster reading, a card without AMD's matrix units reads 128 tokens a run where it read 32, and under Linux asks for fewer inputs ahead: 364 tok/s for 297 on 1,354 tokens, 334 for 276 on 16,384 (by [@Sharkjpg](https://github.com/Sharkjpg), [#140](https://github.com/iTroy0/Keyhole/pull/140)).
  On Windows an RX 7900 GRE without its matrix units read the same two 16 and 12% faster; no RX 6000 card has run it there yet. The longer runs take some 300 MiB more of the card's memory: where that would push a block of the model into RAM, a load keeps to runs of 32.
- **Qwen3.8-Flash-Next from a slower drive** (by [@theexitisnear](https://github.com/theexitisnear)). `KEYHOLE_WAVEFRONT=1`, off unless set, looks at the next layer's picks while the last experts of this one still come from the drive, and asks for what is missing at once: 3 to 10% more written from a Crucial P3 Plus, with the same bits ([#120](https://github.com/iTroy0/Keyhole/pull/120)).
  With `KEYHOLE_LEND` a long prompt's pieces go in pairs, as they do without it: on the reference PC 3,320 tokens were read at 359 tokens a second for 226, with the same tokens written behind them ([#121](https://github.com/iTroy0/Keyhole/pull/121)).
  `kbench halves` and `kbench walk` run on Linux too ([#123](https://github.com/iTroy0/Keyhole/pull/123)), and [docs/negative-results.md](docs/negative-results.md) has what a compressed Btrfs volume and a drive's fast cache do to a measurement ([#122](https://github.com/iTroy0/Keyhole/pull/122)).
- **Fixed: Qwen3.8-Flash-Next did not start where the graphics memory has room for three quarters of its experts** (more than 18,600 of 24,576, 51 GB of the 4-bit file's), as a Ryzen AI Max with 96 GB given to its graphics has, or a card of 64 GB or more: the load ended in "the experts and keys of a buffer do not fit one binding". It now holds as many as the card's largest buffers take and says so.
  A context or a `--batch` whose own buffers are too large for the card is refused with the most that fits, where it ended in a panic: keys and values in 32 bits at a context of 1,048,576, say. Found by reading; no such PC has run it yet.
- **Mends from an RX 9070 XT under Linux** (by [@Sharkjpg](https://github.com/Sharkjpg), [#133](https://github.com/iTroy0/Keyhole/pull/133)). Each graphics device that the engine opened on Linux left a thread behind that read every program's memory use once a second; it ends with the device now.
  On a card without an instruction for four bytes, where Mesa's driver left -0 among Muse Glimmer's numbers, they have 0, as on every other card. `engine close --writes` runs on a card of 16 GB again, and the unit tests finish and pass on that PC.
- **The card's copy engine on Linux, behind a switch** (`KEYHOLE_DMA=1`, off by default; by [@Sharkjpg](https://github.com/Sharkjpg), [#126](https://github.com/iTroy0/Keyhole/pull/126)). Mesa's driver hides it from programs that do not ask. On an RX 9070 XT UD-IQ4_XS writes 2.6% faster with it (nine runs each), VRAM's share held the same, and reads 17,814 tokens 4.0% faster; there it is faster than `KEYHOLE_DMA=compute`. The load says which queue makes the copies ([results/writing.md](results/writing.md#the-cards-copy-engine-under-linux-2026-12-30)).
- **A copy engine or a thread that stops answering ends the engine with a message** after `KEYHOLE_GPU_WAIT_S` (30 s), where it waited for good. So does a run of Muse Glimmer's that the graphics card never ends, as after a reset under Linux. A panic on a thread that the model waits for ends it at once. The copy engine's queue is given no command any more that Vulkan does not allow on it.

### The app (`app/`)

- **Fixed: Keyhole did not open with "Let the model pick skills" on.** With that setting on and any skill installed, Claude Code's plugins' among them, it ended at every start before its window came, since 0.1.25; and from the moment it was switched on until Keyhole was closed, the model was not told how to work in the folder. Unpacked over the folder of an earlier version, this one opens with everything as it was.
- **Files of your own start from the same card as every other file.** The Start page has one list: the files of Keyhole's list that are on the PC, then yours, and **Add a file...** beside it. The engine looks at the file and says which model it is of; its context, RAM, fit and start words then go as for a listed file, and so do Measure, Tune, the terminal app and
  `keyhole-cli serve` and `tune`. Muse Glimmer's and NemoChonk-Nano's files are taken beside the two Qwen models'. The card **Use own model** is gone, and what was set there is kept. Asked for by @2spring for Muse Glimmer ([#88](https://github.com/iTroy0/Keyhole/issues/88)).
- **The Models page goes by model.** A tab for each, and under it the model's kinds: original, GSQ-RCO, uncensored, Swift. Its extras, the drafting head and the vision file, stand on the tab of every kind. Your own files have a tab too. **Import from a folder...** finds model files that are not in the list as well, and offers to add them where they are.
- **Fifteen more files to download.** Muse Glimmer 1.5: Meta's own 4-bit file, unsloth's UD-Q5_K_M and Q8_0, and four uncensored ones by AtomicChat and Kujirachan, 10 to 30 GB. NemoChonk-Nano: unsloth's UD-Q3_K_XL, UD-IQ3_XXS, UD-Q2_K_XL and UD-IQ2_XXS, and four uncensored ones by Abiray and Kujirachan, 27 to 53 GB. Each was run here but Kujirachan's UD-Q4_K_XL: the seven of NemoChonk-Nano write 77 to 159 tokens a second on an RX 7900 GRE beside 32 GB of RAM
  ([results/benchmarks.md](results/benchmarks.md#nemochonk-nano-95b-a7b)). The Models page picks one for your PC among the uncensored files as well.
- **Other people's graphics cards for Muse Glimmer** stand beside yours on the Benchmark tab: RX 9070 XT, RX 9070, RX 6800 XT, Radeon 780M and Vega Frontier Edition.
- In the terminal app **+** adds a file of your own by its path, and Delete takes one off the list; the file itself stays.
- **Less RAM on a PC whose graphics are built into the processor.** There the graphics memory is the PC's RAM, and Keyhole locked at least 8 GB more of it for experts, most of which that memory held already. With Qwen4-35B-A3B's UD-IQ2_XXS on a Radeon 740M it locked 11 GB, and the whole PC was slow; now it locks 8 at the first start and 6 after it, with every expert still in memory.
  Found by @philippe-granet ([#128](https://github.com/iTroy0/Keyhole/issues/128)). Reckoned from that PC's report; no such PC has run it yet.
- **Fixed: a model file from before its maker's newer release stood as a paused download.** UD-Q4_K_XL, UD-Q3_K_XL and UD-Q2_K_XL were released anew in 0.1.35's list with a new first part and the same second one. The Models page took the part that stayed for the beginning of a download and offered **Resume**, which would have fetched the newer release over the file.
  It says "an earlier release" now and offers **Update**; the file runs as it is either way. Found by @2spring ([#130](https://github.com/iTroy0/Keyhole/issues/130)).
- **The whole app was read through for faults, part by part, and those found are mended.** What people may have met:
  - **A long chat on the next day.** The first lines that the model is sent named the day on which the app was started, so a chat opened again on another day was read anew from its beginning, also where **Keep long chats ready** had it on the drive. The day is the conversation's own now, and a later one is told with your message. Muse Glimmer's chat format has a line with the day too, which changed after a start of the engine on another day, and after 24 hours. It stays the conversation's now as well.
  - **The app did not open** where the Documents folder's path has a letter like ü in it, as it can once OneDrive keeps that folder, or where that folder takes no new one.
  - **Under Linux the preview beside the chat stayed blank** in Keyhole's own window, and its page opened in the browser instead. Now it stands where it belongs.
  - **The window.** Two starts right behind each other opened Keyhole twice, and every dialog for a file was titled "A LoRA adapter".
  - **An update failed** where an antivirus looked through the new files, and in a folder named in another script than the PC's.
  - **Stop and restart.** Stop, or closing the window, during a restart ends the restart too. The app no longer stays at "Stopping" where a backup has one of its files open. An engine that an antivirus took away or holds back is said so, with what to do. What is switched off while a start waits is off in the engine too.
  - **Conversations.** A reply that a restart for another folder stops ends in its own conversation. Deleting a conversation ends its background commands. A picture that a full drive cut short is written whole later. Stop ends a reply also while the app looks for servers on this PC or waits for one of MCP.
  - **The chat.** One text that could not be drawn, a JSON file written as an object among them, stopped the whole chat, and a reload showed an empty page. A program inside a numbered step and a table right behind a sentence are drawn whole. What you type while a message is on its way stays in the box, and cells from a spreadsheet are pasted as text. **Stop** on a background command that writes is taken at the first press. Once Keyhole itself has ended the page says so, with no button left that does nothing.
  - **The pane beside the chat.** A file of 40,000 lines opens in 1.2 s, for 15.7 before. A page that writes to its console without end no longer holds the window, and deleting the chat that is shown asks about an edit that is not saved.
  - **The screens.** A number half typed in a setting stays as it is while the app works. With the RAM set by hand the Start page's words go by it. A start that could not begin, for another program has its port, say, is no longer said to be an engine that stopped by itself. **Start** of a file of your own works from the Models page while an engine runs, and a file chosen while Keyhole still reads your PC stays chosen.
  - **The model's tools.** It can write where the working folder is a whole drive (`D:\`), and write a file again that was deleted since. WebFetch reads pages that stand in a form, and says when a page has only its title.
  - **Downloads and made files.** A download that was paused before its file was released anew begins again; it went on in the middle of the newer file. One keeps to the models' folder it began in when another is chosen. A file made on this PC is whole or not there. **Import from a folder** took Keyhole's own files for another program's: Delete said that it frees nothing, and deleted the only copy.
  - **MCP servers.** Closing Keyhole waited up to 71 s for a server that was still starting. A server is started again only once the one before it has ended, and one whose script lies in a folder with a space starts. The app's own list is never written over where it cannot be read. A tool on the web may take the 600 s it is given; it failed after 300.
  - **Privacy and safety.** An edit that the model asks for is shown with every character in it, those too that turn the direction of writing or are drawn as nothing and could make the code look like another than it is. With the preview's network off an XML file still reached the network. A measurement's report for GitHub could hold a folder's path where the tune file did not read. In a folder as wide as your home folder any program's server counted as the folder's own, and the model was shown its page unasked. Under Linux other users of the PC could read the settings' file, which holds the network switch's key.
  - **The terminal app.** A key pressed before a question was drawn counted as its answer, and control codes in the model's words reached the terminal. It closed its picture after five minutes without an engine, sent one of two messages written while the model loads, and lost letters of a long paste. Whatever ends it, the terminal is given back as it was.

## 0.1.36 (2027-01-01)

### The engine (`engine/`)

- **Fixed: Measure of Muse Glimmer failed on an RX 9070 under Windows**, in 0.1.34 and 0.1.35. The engine did all the work, printed the result, and crashed only while it ended, in giving the driver back what it held; chatting was not affected, for a stop never gives anything back. Now every command of the engine ends like a stop.
  The crash could not be made to happen on an RX 7900 GRE, and no RX 9000 card has run the mend yet. Found through @webFF723's report ([#117](https://github.com/iTroy0/Keyhole/issues/117)).

### The app (`app/`)

- **Tune for a file of your own.** The Benchmark tab's **Tune this card** takes the files under **Use own model** too, where they are Qwen4-35B-A3B's by their check, as `keyhole-cli tune` did already. Its state, Re-check, Forget and the report work as for the list's files. Asked for by @2spring ([#88](https://github.com/iTroy0/Keyhole/issues/88)).
- **Fixed: a model file of your own could be replaced or deleted.** A file put into Keyhole's models folder under the name of one of its list, but of another size (another release of it, for example), was taken for a download that had been paused, where the file's second part lay beside it.
  **Resume** then put the list's file in its place, and **Cancel** deleted it. Now Keyhole writes over no file there that it does not know and deletes none: **Download** says that another file has the name. All earlier versions do this; with them, keep your own files in another folder. Found by @2spring
  ([#88](https://github.com/iTroy0/Keyhole/issues/88)).

## 0.1.35 (2027-01-01)

### The engine (`engine/`)

- **Muse Glimmer writes 20 to 59% faster**, measured on an RX 7900 GRE. With Faster reading on, its replies go over the matrix units of AMD's RX 7000 and RX 9000 cards and the Radeon 780M, 880M and 890M in 16 bits too, as its long prompts do since 0.1.34. On an RX 7900 GRE with GSQ-RCO-IQ3_XXS the Benchmark tab's reply comes at 190 tok/s for 134, a snake game at 237 for 165, a maths problem at 245 for 176, an explanation at 119 for 89, an essay at 97 for 81 and rows of JSON at 492 for 309;
  IQ2_XS writes that reply at 259 for 184. A run of 16 tokens takes 25 ms of the card's time for 42, little more than one of a single token, so all 15 guesses of the draft model are always tried. It needs the draft model. No loss of quality in our tests: over 320 tokens it is as near to a reference in 32-bit floats as plain 32-bit floats are (a KL of 1.43e-6 for 9.60e-7, 6.75e-7 in exact mode), with the same likeliest token
  at all of them; behind a long prompt 2,044 of 2,048 likeliest tokens were exact mode's, and 48 of 48 questions about facts hidden in 132,103 tokens were answered right. The same file, prompt and seed still give one text on a card, but another than exact mode's. `KEYHOLE_WRITE16=0` leaves replies exact ([docs/modes.md](docs/modes.md#faster-reading), [results/glimmer.md](results/glimmer.md#replies-in-16-bits)).
  On other cards replies are written as before. Only the RX 7900 GRE has run it so far. The RX 9000 cards have kernels of their own for it, which gave right numbers in an emulator of an RX 9070 as two of AMD's drivers build them; how fast they are there nobody has measured yet
  ([results/cards.md](results/cards.md#muse-glimmers-written-runs-in-16-bits-as-an-rx-9000-card-runs-them-2027-01-01)).
- **Faster reading is faster for two files**: Muse Glimmer's long prompts by 4% (16,384 tokens at 1,128 tok/s for 1,085), and those of NemoChonk-Nano's UD-Q4_K_XL, whose experts go in 16 bits now too, by 4 to 10% (2,449 to 2,507 for 2,353; [results/reading.md](results/reading.md#nemochonk-nanos-experts-in-mxfp4-in-16-bits-too-2027-01-01)).
- **Muse Glimmer no longer leans on an instruction that older Radeon cards lack.** Its products multiply four signed bytes at once. A Radeon RX Vega or RX 5000 cannot, and a Vega Frontier Edition wrote at 9.6 tok/s with the whole model in its memory ([#88](https://github.com/iTroy0/Keyhole/issues/88)). On such a card they now go one weight at a time in 32-bit floats, with the same bits.
  For an RX 5700 AMD's compiler makes less than half the instructions of it for a written token; an RX 7900 GRE that leaves its own instruction out writes at 78 tok/s so, for 102 with it. How fast it is on a card that needs it nobody has measured yet. A card whose driver does not offer that product at all runs the model now too ([results/glimmer.md](results/glimmer.md#on-a-card-without-the-instruction-for-four-bytes)).
- Where 8.7 GB of RAM are free at the load, Muse Glimmer's table of tokens is read into it, and no written token waits for a drive that has gone to sleep.
- **A conversation too large to park no longer costs another one its place.** With every slot of `KEYHOLE_PARK` taken, the oldest parked conversation was let go before the engine asked whether the new one fits (`KEYHOLE_PARK_GB`, 1.5 GB of RAM left free). Where it did not, that conversation was lost for nothing and read again at its next request. The slots,
  the cap and the free RAM are now looked at first, together. Where the RAM is refused all the same, only the conversations whose room the copy needed are gone.
- **A context past the old keys' cache can no longer go wrong in silence.** Past a context of 131,072 the old keys and values are in RAM and a cache of them in VRAM (`KEYHOLE_KVRAM`). Were a run ever to need more of them than the cache has room for, its attention would have read wrong ones and nothing said so.
  The engine now sees it at that run, stops the request with an error that says what happened, and reads the conversation again. No text is known that does this at the cache's own size, and a chat grown to 369,625 tokens did not. The same bits and the same speed otherwise ([results/long-context.md](results/long-context.md#too-few-slots-the-request-is-stopped-2026-12-30-an-rx-9070-xt-under-linux)).
- **Two conversations in turn change places faster** (`KEYHOLE_PARK`). The graphics card and the processor now copy a parked conversation at the same time, each through its half of the buffer they took turns with. On a Ryzen 9 5900X and an RX 9070 XT under Linux a switch between 17,500 and 7,300 tokens takes 0.43 to 1.02 s for 0.70 to 1.30, and six of eight with
  one of 92,600 tokens were 21 to 30% shorter (the other two 5% shorter and 3% longer). No more memory, and the same bits. Under Windows, on an RX 7900 GRE, a chat of 100,000 tokens is taken back in 0.25 s for 0.33 to 0.35 ([results/long-context.md](results/long-context.md#conversations-parked-in-ram-keyhole_parkn-off-in-the-engine-alone)).
- **More reads at once from a slower drive** (by [@theexitisnear](https://github.com/theexitisnear), [#99](https://github.com/iTroy0/Keyhole/pull/99)): where the load reads the model's file at under 4 GB/s, up to 16 reads of experts are under way for 8 while many wait. On a drive of 1.9 GB/s NemoChonk-Nano's IQ2_S read a prompt of 1,354 tokens up to 18% faster; on the reference PC, whose drive gave 3.5 GB/s at that load, UD-Q4_K_XL read it at 325 tok/s for 317 and wrote 32 tokens at 28.8 for 26.4, two runs each, the same text.
  `KEYHOLE_DEEP_QD` sets the number by hand, and `KEYHOLE_STREAM_SSD=1`, off unless set, computes Flash-Next's experts as each of them arrives ([docs/setup.md](docs/setup.md)).
- **RAM that cannot be locked whole is locked in part** (by [@theexitisnear](https://github.com/theexitisnear), [#102](https://github.com/iTroy0/Keyhole/pull/102)), with 2 GB left free for other programs, and the load and the app say how much of it is. With 15 GB of the RAM held by another program Flash-Next met 65% fewer page faults that read from the drive on their PC. Files whose experts differ in size, as NemoChonk-Nano's GSQ-RCO files have them, take less RAM instead, as before.
- **Processors with more than 16 cores** compute the experts in RAM with one thread a core by themselves, as `KEYHOLE_POOL_PIN=1` does: on a Threadripper 2990WX NemoChonk-Nano's IQ3_XXS wrote 134 tok/s for 121, measured by its owner. `KEYHOLE_POOL_PIN=0` is as before ([results/writing.md](results/writing.md#host-time-behind-a-written-token-on-an-rx-9070-xt-and-a-ryzen-9-5900x)).

### The app (`app/`)

- **The app itself takes less of the processor while a reply is written** (by [@theexitisnear](https://github.com/theexitisnear), [#106](https://github.com/iTroy0/Keyhole/pull/106)): the page gets the engine's last lines alone, not the app's whole state of 213 KB once a second: 0.65% of a core for 1.8 on the reference PC.
- **Keyhole in a terminal.** `keyhole-cli` with no command is now the whole app drawn as text: pick a model with its effort and context, download and start it, chat, and let the model work in the folder you are in, with the same chats, tools and questions as in the window. A dashboard shows the engine's speed, memory, experts and log as it works, beside the chat on a wide terminal and on screens of its own ([docs/terminal.md](docs/terminal.md)).
  [@niclashoyer](https://github.com/niclashoyer)'s [terminal dashboard](https://github.com/niclashoyer/keyhole-dashboard) gave the push for it and the idea of its look ([#108](https://github.com/iTroy0/Keyhole/issues/108)).
- **The effort can be changed in the middle of a chat**, beside Send in the window and with Ctrl+E in the terminal. It took a new start of the engine before. It counts from your next message on, and the engine reads the chat again once, since every model's prompt begins with its effort: a chat of 2,988 tokens took 1.1 s on the reference PC.
- **Five of unsloth's new files of Qwen4-35B-A3B** (Dynamic v3.5, of 28 December): UD-Q4_K_XL, UD-Q3_K_XL and UD-Q2_K_XL in place of the earlier ones, and UD-IQ3_S and UD-Q6_K, which the list did not have. v3.5 stands beside their names, on the Models screen, in the menus of the Start page and the Benchmark tab and in the terminal, and the Models screen offers them over the earlier ones where these are on the PC; only the first part comes again. The earlier ones run as before, and in a short test both are about as near to the 8-bit file. UD-IQ3_S wrote the Benchmark tab's reply at 393 tok/s on the reference PC, and at 67.7 on a Vega Frontier Edition; UD-Q6_K was not run here, and nobody has reported it yet ([results/files.md](results/files.md#unsloths-dynamic-v35-2027-01-01)).
- **A model file of one's own asks for no more RAM than the PC leaves.** It asked for 16 GB (a Flash-Next 24) on any PC. On one with 16 GB a tune of such a file locked 13.9 of them, and ended, as Measure did, with "Not enough memory left" ([#88](https://github.com/iTroy0/Keyhole/issues/88)). It is 10 GB there now; the files of the list were reckoned for each PC already.
- **The switch Faster reading** counts for Muse Glimmer's replies too, and the Engine page says "faster reading and writing" where the engine does both. An engine that ends by itself is started again without it, as before, until a long prompt was read so on this PC and its reply written. That is now asked of each release anew, since a release brings kernels that a card has not run.
- **Measure this PC** writes Muse Glimmer's reply as the app does, in 16 bits where the card can, and the report says so.
- **An engine that crashes is no longer given a wrong reason.** One that ends without a word on why, as where the card's driver falls, had its last line shown as the cause, whatever it said ([#117](https://github.com/iTroy0/Keyhole/issues/117)), and the Start page
  could give advice for that line. Measure, the Start page and `keyhole-cli serve --json` now say that the engine gave no reason, with its status and that line, and what a failed Measure printed is kept in `results\cache\measure-last.log`.

## 0.1.34 (2026-12-31)

### The engine (`engine/`)

- **A fourth model: Muse Glimmer 1.5 30B**, by Meta, under Apache 2.0. It is the first one here without experts: each of its 28 billion weights is used for every token, so it lies on the graphics card. ISTA-DASLab's GSQ-RCO-IQ3_XXS (13 GB) is for a card of 16 GB or more, which holds it with its draft model and a context of 131,072 tokens, and IQ2_XS (11 GB) for 12 and 8 GB.
  On an RX 7900 GRE IQ3_XXS writes at 134 tok/s in the Benchmark tab's test, and reads that test's long prompt at 379; IQ2_XS writes at 183. A short program, the likeliest token each time, comes at 174, thinking at 128 and prose at 89. It has exact mode alone: one file, one prompt and one seed give one text to the last bit, however the prompt was cut and whatever lies in RAM. What goes into its products is rounded to 16-bit whole numbers, which came as near to a reference
  in 32-bit floats as 32-bit floats did (a KL of 6.75e-7 for 9.60e-7 over 320 tokens, the same likeliest token at all of them). It has run on that one card so far, under Windows ([docs/muse-glimmer.md](docs/muse-glimmer.md), [results/glimmer.md](results/glimmer.md)).
- **Its draft model** guesses up to 15 tokens at once, and the engine runs as many of them as pay. Where the draft model is unsure, its second and third choice for a place are run beside the first in the same pass, which brings 5 to 10%: 6.9 tokens a pass on that short program, 3.0 on prose. The text is the same without all this, and comes at less than half the speed
  ([results/glimmer.md](results/glimmer.md#guesses-side-by-side)).
- **What the card has no room for lies in RAM.** Of a context longer than the card holds, up to 1,048,576 tokens, the older part does, and a chat slows down faster once it is that long. On a card with too little room for the model its last blocks do, and that costs every token: IQ2_XS told to take 11.2 GB of that card wrote the first 500 tokens of a program at 74 tok/s for 130, and with 7.1 GB at 24.
- **It sees pictures**: a screenshot of 1920 x 1080 is encoded in 1.15 s, for 0.22 GB of VRAM from the first picture on ([docs/muse-glimmer-vision.md](docs/muse-glimmer-vision.md)).
- **Faster reading for Muse Glimmer** (`KEYHOLE_READ16=1`). On AMD's RX 7000 and RX 9000 cards and the Radeon 780M, 880M and 890M its products and its attention go over the matrix units in 16 bits: 16,384 tokens at 1,088 tok/s for 379 on the RX 7900 GRE. On any other card what goes into a product is rounded to one byte,
  548 on the same card. Behind that prompt the likeliest token was the same as without it at all of 200 places in 16 bits, at 197 in one byte. No loss of quality in our tests: of 48 questions about facts hidden in 175,989 tokens it answered 48 right, with the first answer after 213 s
  ([docs/modes.md](docs/modes.md#faster-reading)).
- **Faster reading is faster for the other two as well**, with the same rounding: NemoChonk-Nano's messages of 5,400 tokens and more by 8% (60,405 tokens at 3,097 tok/s for 2,860, 1,608 without it), Qwen4-35B-A3B's by 1 to 3%, whose numbers are the same as before. The matrix units get their inputs in an order that suits the card
  ([results/reading.md](results/reading.md#faster-readings-inputs-by-tiles-in-subgroups-of-32-threads-2026-12-31)).
- Muse Glimmer's conversations are parked in RAM and its long chats kept on the drive like the other models': one of 14,578 tokens was back in 0.12 s, where reading it takes 40.
- **Qwen4-35B-A3B's wrong output with a small `--batch` is mended** (found and mended by [@Sharkjpg](https://github.com/Sharkjpg), [issue #90](https://github.com/iTroy0/Keyhole/issues/90), [#91](https://github.com/iTroy0/Keyhole/pull/91)). With a `--batch` below 32, set by hand, the experts of a run of written tokens could take more room than the buffer they borrow has:
  with `--batch 8` 1,257 of 1,840 picks of experts went wrong in a check of 46 tokens. All are right now. The app reads 1,024 tokens at a time and was not affected.
- **Long chats of programs that name none can be kept on the drive too** (by [@theexitisnear](https://github.com/theexitisnear), [#94](https://github.com/iTroy0/Keyhole/pull/94); asked for in [issue #84](https://github.com/iTroy0/Keyhole/issues/84)). `KEYHOLE_SAVED_UNNAMED=1` beside `KEYHOLE_SAVED`, off by default: the engine makes the names itself. Two such chats of 6,510 and 9,214 tokens in turn
  went on after 0.82 and 0.47 s, where their first messages had taken 5.39 and 4.50 ([docs/other-tools.md](docs/other-tools.md), [results/long-context.md](results/long-context.md#chats-that-no-program-names-keyhole_saved_unnamed1-2026-12-31)).
- Where the graphics card stops answering, the engine's last line says at which place it waited ([#93](https://github.com/iTroy0/Keyhole/pull/93)), and `ssdprobe` builds on Linux, and under Windows again ([#92](https://github.com/iTroy0/Keyhole/pull/92); both by [@theexitisnear](https://github.com/theexitisnear)).
- **The tokens' probabilities** (by [@theexitisnear](https://github.com/theexitisnear), [#95](https://github.com/iTroy0/Keyhole/pull/95)): a chat completion with `logprobs`, and `top_logprobs` up to 20, brings each token of the answer with the logarithm of its probability and the likeliest beside it. A stream has them in its last chunk ([docs/other-tools.md](docs/other-tools.md)).
- **A load leaves more RAM free** (by [@theexitisnear](https://github.com/theexitisnear), [#103](https://github.com/iTroy0/Keyhole/pull/103)). The Qwen models' large matrices go to the card in pieces of 16 MB, no longer whole and in two copies: at the tightest moment of Flash-Next's load a PC with 32 GB of RAM has 2.08 and 2.16 GB free for 1.67 and 1.71
  ([results/placement.md](results/placement.md#a-large-matrix-loaded-in-pieces-of-16-mb-2026-12-31)).
- **On Linux NemoChonk-Nano's experts can move beside a pass too** (by [@theexitisnear](https://github.com/theexitisnear), [#101](https://github.com/iTroy0/Keyhole/pull/101)): by the card's copy engine where the driver shows one, and with `KEYHOLE_DMA=compute` by the compute queue of Mesa's driver, which shows none (74.35 tok/s for 73.30 on one such PC). A long read there and under Windows goes on with
  whichever expert the drive brings first ([docs/setup.md](docs/setup.md)).
- `KEYHOLE_POOL_PIN=1` is measured on Linux too: 3 to 5% more written on a Ryzen 9 5900X, and 40% beside six threads of other work (by [@Sharkjpg](https://github.com/Sharkjpg), [#89](https://github.com/iTroy0/Keyhole/pull/89); [results/writing.md](results/writing.md#the-pinned-pool-alone-on-linux-3-to-5-more-written-and-40-beside-other-work-2026-12-30)).

### The app (`app/`)

- **Faster reading is on by default**, for every model that has it, and no longer called an experiment: long prompts of Qwen4-35B-A3B go in 17 to 49% faster on AMD's RX 7000 and RX 9000 cards, NemoChonk-Nano's 40 to 97% and Muse Glimmer's 2.9 times as fast, with no loss of quality in our tests ([docs/modes.md](docs/modes.md#faster-reading)). It has been faster on every card that tried it so far: the RX 7800 XT, RX 7900 GRE, RX 9070 and RX 9070 XT.
  An update switches it on once for everybody. Its switch is under Settings, Chat, and no longer on the Start page. `keyhole-cli serve` follows the setting, and `--no-faster-reading` leaves it out. The launch scripts and the engine by itself read so with `KEYHOLE_READ16=1`, as before.
- **A card that does not bear it still runs its model.** Where the engine ends by itself before it has read a long prompt so on this PC, or the card's scores are no numbers, the app starts it again without, sends the message under way to that one, switches the setting off and says so on the Engine page. `keyhole-cli serve` and **Measure this PC** go on without it too.
- **The Benchmark tab measures with it**, as the app reads now, beside the reference PC's and the other cards' prompts read so. A run waits for the load's last work first, as a chat's first message comes after it: beside that work the reference PC read pieces of 300 tokens at 1,184 tok/s for 1,640 with the switch on, so such reports from 0.1.33 and before read a little low.
- **Muse Glimmer 1.5** has a tab on the Models page, which names the file for this PC, and the Start page shows how it lies here before a start: in VRAM, with its context, and what of either in RAM. Its efforts are low, medium, high and xhigh. In a terminal `keyhole-cli pull muse-glimmer` brings the file that suits the PC, and `muse-glimmer-gsq-iq3xxs` and
  `muse-glimmer-gsq-iq2xs` start the two.
- **Measure this PC** on the Benchmark tab takes its files too, by the same test, and says how many of the model's blocks lie in VRAM and in RAM. There is nothing to tune for it: its kernels are the same on every card.
- **Less work while nothing happens** (by [@theexitisnear](https://github.com/theexitisnear), [#104](https://github.com/iTroy0/Keyhole/pull/104), [#105](https://github.com/iTroy0/Keyhole/pull/105)): the page is drawn anew once a second only while something in it counts the seconds, and on Linux each card's memory is read once a sample, not twice.

## 0.1.33 (2026-12-30)

### The engine (`engine/`)

- **Long prompts are read faster on a processor without AVX-512 whose graphics card holds few of the experts** (by [@Sharkjpg](https://github.com/Sharkjpg), [#57](https://github.com/iTroy0/Keyhole/pull/57)). The CPU decodes each weight once for up to 16 inputs, not again for every six. 16,384 tokens of a Q4_K_M file on a Ryzen 9 5900X,
  573 of the 10,240 experts in VRAM: 1,047 tok/s for 972 (+7.7%); of UD-Q4_K_XL on a Ryzen 7 7800X3D kept to AVX2, 515 in VRAM: 1,028 for 982 (+4.7%). Where the card holds 3,400 experts or more there is little or no gain, and none for experts in IQ4_XS or MXFP4, which are computed as before. The same bits everywhere.
  `KEYHOLE_DECODED=0`: as before ([results/reading.md](results/reading.md#on-avx2-a-weight-decoded-once-for-up-to-16-inputs-and-activations-at-a-cache-line-2026-12-28)).
- **Faster reading for NemoChonk-Nano.** The experimental switch, off by default, that reads long prompts in 16 bits on AMD's RX 7000 and RX 9000 cards and the Radeon 780M, 880M and 890M, takes this model too (`KEYHOLE_READ16=1`). GSQ-RCO-IQ3_XXS on an RX 7900 GRE reads a message of 1,055 tokens at 1,769 tok/s for 1,406 (+26%), one of 5,437 at 2,976 for 1,654 (+80%) and one of
  60,405 at 2,863 for 1,609 (+78%); the other files gain 40 to 81% on 16,384 tokens. It is not exact mode: behind long texts the most likely next token was the exact read's at 99.4% of the positions, and our tests found no loss of quality. Not run on another card yet; what AMD's drivers make of its kernels for an RX 9070 gives right numbers in an emulator of the chip ([results/reading.md](results/reading.md#nemochonk-nanos-prompts-in-16-bits-2026-12-29)).
- **NemoChonk-Nano reads long prompts 1% faster in exact mode**, with the same bits: the card gets its next commands before it has none ([results/reading.md](results/reading.md#nemochonk-nanos-long-runs-the-next-commands-before-the-card-has-none-2026-12-29)).
- **Faster reading works on an RX 9000 card with an older AMD driver too** ([issue #76](https://github.com/iTroy0/Keyhole/issues/76), reported by [@Amplii420](https://github.com/Amplii420)). Under Windows with driver 32.0.32029.2010 (Adrenalin 26.11.2) or older a prompt of Qwen4-35B-A3B read with the switch on ended in "no score of the next token is a number":
  that driver puts some of a kernel's own numbers into other threads' memory. The engine works around it since 0.1.7, but not in one kernel that Faster reading alone has. Exact mode was right, and the driver 26.12.1 does not have the fault. Found and checked by that driver's own compiler and an emulator of the chip, not on such a card yet
  ([results/cards.md](results/cards.md#what-the-driver-does-wrong-on-the-rx-9000-cards-2026-12-29)).
- **A load of Qwen4-35B-A3B on Linux no longer leaves half of the card empty now and then** ([issue #70](https://github.com/iTroy0/Keyhole/issues/70), reported by [@Sharkjpg](https://github.com/Sharkjpg)). Five of some 160 loads on an RX 9070 XT ended with 1,450 to 2,177 experts in VRAM for 3,300 to 4,050, and read 30 to 40% slower. Mesa's driver counts
  memory as taken for a moment after it was given back, and a load that makes its buffers in several tries took the next one's size from that. It waits until the memory counts as free now, for 2 s at most. Under Windows nothing changes ([results/cards.md](results/cards.md#the-same-between-the-tries-of-a-qwen4-35b-a3b-load-2026-12-29)).
- **On Linux an engine that was started to run only while the PC is idle takes the usual scheduling** (by [@Sharkjpg](https://github.com/Sharkjpg), [#71](https://github.com/iTroy0/Keyhole/pull/71)). Some systems put every Node.js program into SCHED_IDLE (CachyOS's `ananicy-cpp` does), and the engine took that over from the app. On a Ryzen 9 5900X
  with an RX 9070 XT, beside programs of its own cgroup that kept all 24 threads busy, such an engine had not loaded after 120 s, and writes 35 to 41 tok/s now. Where they keep half of the threads busy it writes less than before, 60 to 73 tok/s for 88 to 101, and why is not known. Where the system does not let it out, the engine says so. The same bits.
  `KEYHOLE_AT_ONCE=0`: as before. `KEYHOLE_AT_ONCE=1`: the CPU's threads also run ahead of ordinary programs, some 138 tok/s written for 98 beside 12 busy threads, but beside a long prompt a game's frames come late more than twice as often ([docs/setup.md](docs/setup.md)).

### The app (`app/`)

- **Faster reading** is under NemoChonk-Nano's files on the Start page too, where the card can do it, and the Benchmark tab measures them with it.
- **Measure's writing speed is right with Faster reading on** ([issue #63](https://github.com/iTroy0/Keyhole/issues/63), [issue #65](https://github.com/iTroy0/Keyhole/issues/65)). Behind a prompt read in 16 bits the test's reply is another text, and one that repeats itself is written faster: 328 to 496 tok/s on the reference PC, where exact mode writes 325. The reply is written
  behind the prompt read exactly now, and the prompt's speed with the switch on has a run of its own, some ten seconds more. A result with Faster reading that was kept before is not compared with ([docs/app.md](docs/app.md#measure-this-pc)).

## 0.1.32 (2026-12-29)

### The engine (`engine/`)

- **Faster reading computes right numbers on AMD's RX 9000 cards** ([issue #58](https://github.com/iTroy0/Keyhole/issues/58), [issue #60](https://github.com/iTroy0/Keyhole/issues/60); by [@Sharkjpg](https://github.com/Sharkjpg), [#61](https://github.com/iTroy0/Keyhole/pull/61)). It was written for the order in which an RX 7000's matrix units hold a matrix's numbers. The RX 9000
  cards hold them in another, and 0.1.31 offered the switch there without asking: a prompt of some length ended in "no score of the next token is a number". The kernels take the order the card has now, which the engine asks at the start; where it knows neither, prompts are read exactly and the load says so. Tried on an RX 9070 XT under Linux, where it was
  not shown to be faster yet; on Windows nobody has run it on such a card. On an RX 7900 GRE not a bit changed. Exact mode was right on all of them ([results/cards.md](results/cards.md#where-a-cards-threads-hold-a-matrix-by-chip-2026-12-29)).
- `engine run` says at its load whether long prompts are read in 16 bits, as `serve` does.
- **A run can say how far it is.** With `KEYHOLE_PROGRESS=1` `keyhole-engine run` prints a line of JSON at most every 100 ms: the experts loaded into VRAM and RAM for each layer, how much of the prompt is read and in which pieces, the
  text as it is written, and where the time and the picks went so far ([docs/setup.md](docs/setup.md#the-launch-scripts-switches)). The app's Benchmark tab reads them. Without the variable a run is as it was.

### The app (`app/`)

- **Measure this PC says when Faster reading was on.** In 0.1.31 the report of such a measurement called it exact, and the result kept on the PC did too. If you shared one from 0.1.31 with the switch on, please say so there.
- **Measure this PC says why a run ended.** It showed the last line of the engine's log, whatever that was ("read ahead: 3280 experts, ..."), and shows the error now.
- **A tab for benchmarks.** **Benchmark**, between Models and Settings, has what was **Measure this PC** on the Engine page and **Tune this card** in the Settings. Choose a file and press Measure: the tab shows the engine at work, the model's experts as they fill
  the card's memory and the RAM layer by layer, the text as it is written, a long prompt as it is read. Then it has the three speeds, the milliseconds a token by GPU, CPU and drive, what limits this PC, and this PC among the graphics cards that others
  measured with the same file. The last result of each file is still there after a restart ([docs/app.md](docs/app.md#benchmark)).
- **Save** is gone from a measurement's report: **Copy report** gives the same text, and **Share on GitHub** stays.
- **`node app/bench.mjs` prints its report again.** Since 0.1.29 it measured the PC and then ended in an error.

## 0.1.31 (2026-12-29)

### The engine (`engine/`)

- **Penalties for thinking that goes round in circles** ([issue #48](https://github.com/iTroy0/Keyhole/issues/48)): `presence_penalty` and `repetition_penalty` of a request are taken, where they were left out, and `KEYHOLE_PRESENCE_PENALTY` and
  `KEYHOLE_REPETITION_PENALTY` set them for every request. They act on what a reply's thinking has written already and nowhere else: an answer, a file and a call are drawn as before
  ([docs/modes.md](docs/modes.md#thinking-that-goes-round-in-circles)). Off by default, and then not a bit of the output changes.
- **Old thinking can leave a chat** ([issue #48](https://github.com/iTroy0/Keyhole/issues/48)): `preserve_thinking` `false`, which was passed over without a word, or `KEYHOLE_PRESERVE_THINKING=0`. At each new message the thinking before it goes from the prompt, as the templates of
  Qwen4-35B-A3B and Qwen3.8-Flash-Next have it; answers, calls, results and the thinking of the task that goes on stay. It has two prices, less thinking on follow-up questions and a longer read at each new message ([docs/modes.md](docs/modes.md#old-thinking)). Kept by default, as before.
- **Prompts are read faster, if you want it: an experiment** (Qwen4-35B-A3B on AMD's RX 7000 and RX 9000 cards; off by default). While a prompt is read, 26 of the 40 layers multiply 16-bit numbers on the card's matrix units. With UD-IQ4_XS on an RX 7900 GRE prompts of
  600 to 1,300 tokens go in 10 to 31% faster and longer ones 40 to 49%: a message of 55,561 tokens at 3,639 tokens a second for 2,533. The other files that fit its memories gained 17 to 40%. It rounds, so a reply can be worded otherwise than exact mode words it. At the ends of four texts of 100,000 tokens such a read was as far
  from an exact one as two exact ones were from each other. That is one card. If you have another, please try it and share **Measure this PC**'s report with it off and with it on. **Faster reading** on the Start page, `keyhole-cli serve --faster-reading` or `KEYHOLE_READ16=1`
  ([docs/modes.md](docs/modes.md#faster-reading), [results/reading.md](results/reading.md#prompts-read-in-16-bits-faster-reading-2026-12-28)).
- **Exact mode reads long prompts of Qwen4-35B-A3B some 1.6% faster**, with the same bits. The card no longer stands still between two of a read's submissions, and the expert that every token shares runs beside the others
  ([results/reading.md](results/reading.md#exact-long-reads-16-faster-with-the-same-bits-2026-12-28)).
- **AMD's cards before the RX 5000 no longer read their own numbers too early** ([issue #56](https://github.com/iTroy0/Keyhole/issues/56)). On a Vega Frontier Edition Qwen4-35B-A3B wrote its words two and three times over, and NemoChonk-Nano ended in a panic right behind the prompt. The engine is told by the card
  when a result lies in RAM, and on those cards AMD's driver said so before it was there. It is told to wait for the kernels first now. On all other cards not a command changes. Nobody has tried it on such a card yet ([results/cards.md](results/cards.md#cards-before-rdna-a-hand-off-that-did-not-wait-2026-12-29)).
- An engine that finds no number among the scores of the next token says so in its last line, where it ended with "index out of bounds".

### The app (`app/`)

- **Faster reading** (above) is a switch right under the model on the Start page, marked experimental, on a PC whose card can do it. While it is on, the page says so where it otherwise says Exact, and a report of **Measure this PC** says so in its title. `keyhole-cli serve` has `--faster-reading`.
- **Three settings under Replies**: Presence penalty, Repetition penalty and Keep old thinking, each with the makers' own value as its default ([docs/app.md](docs/app.md#settings)). `keyhole-cli serve` takes them too, and has `--presence-penalty`, `--repetition-penalty` and `--drop-old-thinking`.
- **A new chat begins without what the old ones left running.** A server that a chat had started ran on until the app was closed. The next chat's model was told of its port, looked at the other chat's page and took it for an example. The first message of a new
  chat now ends the servers and background commands that the others left running, and says so in a line. A chat is told only of the ports that open while it goes on, and a server that you started yourself stays ([docs/app.md](docs/app.md#background-commands)).

## 0.1.30 (2026-12-28)

### The engine (`engine/`)

- **Qwen4-35B-A3B writes some 3.5% faster**: with UD-IQ4_XS on an RX 7900 GRE the 3,000 tokens of code of **Measure this PC** at 326 tokens a second for 314, and at a context of 262,144 a coding reply at 251.8 for 243.5 and a chat reply at 232.6 for 224.4. The model's bits are the same. The drafting head finds its ten most likely
  tokens by a first look at its list in few numbers and computes only the rows that stand out, which takes a third off a draft step ([results/drafting.md](results/drafting.md#the-heads-ten-found-by-a-first-look-at-its-list-keyhole_head_look-2026-12-28));
  the router picks its experts in half of the time, and the small sums between the large products wait less ([results/writing.md](results/writing.md#the-routers-picks-in-two-rounds-and-sums-by-halves-in-fewer-barriers-2026-12-28)). A drawn reply with a fixed
  seed may come out in other words than before, since its drafts decide part of what is drawn; how replies are distributed is the same.
- **NemoChonk-Nano fills the card on Linux.** Its load tries how much VRAM the card gives, hands that back and then reads what is free, and Mesa's driver went on counting the memory as taken for some 0.2 s: so the load found little room for
  experts and left over half of the card empty. It waits until the memory counts as free now, for 2 s at most. On an RX 7900 GRE with GSQ-RCO-IQ2_S, 5,383 experts are in VRAM for 1,022, writing goes at 177.1 tokens a second for 82.5, and a
  tool's result is read at 817.1 for 155.1. Found, mended and measured by theexitisnear ([results/cards.md](results/cards.md#nemochonk-nano-on-linux-a-budget-read-too-soon-an-rx-7900-gre-2026-12-27), [issue #46](https://github.com/iTroy0/Keyhole/issues/46), [pull request #47](https://github.com/iTroy0/Keyhole/pull/47)).
- **The RX 5000 and RX 6000 cards on Windows take the linear attention's delta rule in the form that fits their registers**, which the RX 7600 has since 0.1.27, with the same bits. AMD's compiler kept part of it in memory on those chips, at every token written.
  A few percent faster writing at best; nobody has measured it on such a card yet ([results/cards.md](results/cards.md#an-rx-6950-xt-rdna2-half-the-arithmetic-and-one-kernel-out-of-registers-2026-12-27), [issue #45](https://github.com/iTroy0/Keyhole/issues/45)).
- **A tune no longer fails because one shape gives other bits** ([issue #45](https://github.com/iTroy0/Keyhole/issues/45)). It compares the bits before it times anything, leaves out the shapes that differ, replaces a default of the card that does, as on
  an RX 6950 XT, judges the rest and says which they were ([docs/setup.md](docs/setup.md#tune-for-this-card); its JSON lines have new fields for it, [docs/other-tools.md](docs/other-tools.md#the-progress-of-a-tune-as-json-lines)). The two kernels
  that differed on that card leave its driver less choice in how to round now; whether that is enough there is not known yet. The same bits on an RX 7900 GRE.

### The app (`app/`)

- **Model files that another program has already are used, not downloaded again.** The app finds the files it runs in Hugging Face's cache, which Lemonade uses too, in Lemonade's and LM Studio's own folders, and in one you name with
  **Import from a folder…** on the Models page. **Use it** checks such a file by its SHA-256 and links to it: no download, and no room on the drive. `keyhole-cli pull` does the same,
  with `--from DIR` from a folder you name, and `keyhole-cli list` names what it found ([docs/app.md](docs/app.md#models), [issue #43](https://github.com/iTroy0/Keyhole/issues/43)).
- **Measure this PC is one test for both models now**: 3,000 tokens of code written behind a prompt of 1,354, a tool's result of 1,200 tokens and a long prompt of 16,384 read. NemoChonk-Nano's was another before, 1,500 tokens of an answer
  and texts of other lengths, so its earlier numbers do not compare, and the app does not compare a result kept from then. On an RX 7900 GRE its GSQ-RCO-IQ3_XXS writes 183 tokens a second in it and reads the long prompt at 1,648
  ([docs/benchmarks.md](docs/benchmarks.md#nemochonk-nano-95b-a7b)).
- **The words of a tune that failed stay inside their box**, and are short: what happened, and that nothing changed.
- **Use own model takes a split file from Hugging Face's cache.** The files there are links, and the app went by the name of the file behind one, so that the engine did not find the second part.

## 0.1.29 (2026-12-27)

### The engine (`engine/`)

- **NemoChonk-Nano reads a prompt 14 to 27% faster**, the short ones most, the same text: IQ3_XXS 1,060 tokens at 1,292 tokens a second for 1,107, 6,579 at 1,564 for 1,354 and 12,177 at 1,565 for 1,377, on an RX 7900 GRE with 21 GB of RAM for experts. A tool's
  result of 400 tokens, which took over 0.6 s, takes 0.48. The card no longer stands still between the hundreds of submissions of a prompt; the processor computes some experts while it lays out others for the card; the card leaves out the hidden values that are 0 where
  a prompt has 1,024 tokens or more; and on the RX 7700 XT to the RX 7900 XTX the model's large products decode each weight once for 64 positions
  ([results/reading.md](results/reading.md#nemochonk-nanos-long-runs-a-card-that-no-longer-stands-still-and-experts-without-their-zeros-2026-12-27), and [the products](results/reading.md#nemochonk-nanos-long-products-with-every-weight-decoded-once-for-64-positions-2026-12-27)).
- **NemoChonk-Nano writes 4 to 6% faster**, the same text: IQ3_XXS 163.7 tokens a second for 156.5 over three ordinary replies, and 124.8 for 120.4 behind 104,000 tokens, on an RX 7900 GRE with 21 GB of RAM for experts. Experts trade places between VRAM and RAM beside
  the passes now, by the card's copy engine, where the card stood still for it between them, and of a pass's logits the processor gets the few that a pick can weigh
  ([results/writing.md](results/writing.md#between-a-pass-and-the-next-draft-trades-beside-the-passes-and-the-few-logits-a-pick-weighs-2026-12-27)). On Linux and on integrated graphics the copies stay where they were, and the gain is under 1%.
- **A picture is encoded for NemoChonk-Nano in 2.1 s for 3.7** (1920 x 1080 pixels), 1.7 for 3.0 (1280 x 800), on an RX 7900 GRE, the same bits
  ([docs/nemochonk.md](docs/nemochonk.md#13-pictures)).
- **A model is loaded sooner**: NemoChonk-Nano's IQ3_XXS in 11 s for 17, Qwen4-35B-A3B's UD-IQ4_XS in 10.7 for 13.5, on a Ryzen 7 7800X3D with 32 GB of RAM. The RAM for the experts is brought in by all threads before it is
  locked, and the drive reads the next experts while the last are packed ([results/placement.md](results/placement.md#a-shorter-load-ram-brought-in-by-all-threads-and-a-drive-that-does-not-wait-2026-12-26)). The same bits.
- **NemoChonk-Nano's other three GSQ-RCO files were run and measured**: IQ3_S (40 GB) writes 127 tokens a second, IQ2_S (34 GB) 156 and IQ2_XS (31 GB) 164 on an RX 7900 GRE with 21 GB of RAM for
  experts, each exact against a reference made from the file itself ([docs/benchmarks.md](docs/benchmarks.md#nemochonk-nano-95b-a7b)). The app recommends them now where they suit the PC.

### The app (`app/`)

- **One lost connection no longer ends a turn.** The app said "The engine does not answer" and stopped in the middle of a task though the engine ran on, after a single request whose
  connection had failed. It sends such a request again now, up to three times within some 1.3 s, and its log says why the connection failed
  ([results/clients.md](results/clients.md#one-lost-connection-ended-a-turn-2026-12-26)).
- **Share on GitHub works for a tune of NemoChonk-Nano.** Its report made a link that GitHub refused as too long. The form opens with the verdict and the card now, and the rest is on the clipboard, for you to
  paste where the form asks for it. The form also has the "Tune result" template again, which its link had named wrongly ([docs/app.md](docs/app.md)).
- **The notice that Windows reset the GPU before a start can be dismissed**, and the name of a long file no longer runs under the buttons of **Tune this card**.

## 0.1.28 (2026-12-26)

### The engine (`engine/`)

- **A third model: NemoChonk-Nano-95B-A7B**, a preview by Mistral AI and NVIDIA with 95 billion weights, in six files: unsloth's UD-Q4_K_XL (53 GB) and ISTA-DASLab's five GSQ-RCO files of
  2.25 to 3.25 bits a weight (28 to 40 GB), of which IQ3_XXS and IQ2_XXS were run. It has exact mode alone, and one text for a file, a prompt and a seed whatever the memory it is given. On an RX 7900 GRE with 21 GB of RAM for
  experts IQ3_XXS (37 GB) writes 147 tokens a second over five ordinary requests and reads a prompt of 6,500 tokens at 1,352; IQ2_XXS (28 GB) writes 171 and reads at 1,395; UD-Q4_K_XL, two in five of
  whose experts stay on the drive until a token picks them, 63 and 1,230. Its context goes to 262,144 tokens at the same speed until it fills. It thinks, calls tools, sees pictures and serves both APIs, and drafts with the head its
  makers trained for it, the same text faster. Other conversations are kept in RAM while one is served, and long chats on the drive with **Keep long chats ready**, as for the other models. **Tune for this card** takes it too. In a
  terminal: `keyhole-cli pull nemochonk`, and `nemochonk-gsq-iq3xxs`, `nemochonk-gsq-iq2xxs` and `nemochonk-q4kxl` for its files. Its licence has a condition for large companies and for those who sell it as a
  service: read it first ([docs/nemochonk.md](docs/nemochonk.md)).
- **Model files written by today's llama.cpp load.** Since 15 December 2026 its programs store four dimensions for every tensor, a 1 for each
  that the tensor does not have, and the engine refused a file of Qwen4-35B-A3B made since then as "a qwen4exp of another shape
  (token_embd.weight is [2048, 248320, 1, 1])". It reads such a file now as the same file in the older form: the same bits and the same tune
  ([docs/custom-models.md](docs/custom-models.md#files-written-by-llamacpp-since-15-december-2026)).
- **A request's own `min_p` is honoured**, by both APIs: only the tokens stay that are at least that share as likely as the most likely one.
  It was left out before, and only the log said so. One outside 0 to 1 is refused, and a model file that sets one (`general.sampling.min_p`) has it where a request gives none.
  With `KEYHOLE_SAMPLING=model`, which the app and the launchers set, the model's own settings hold as before
  ([docs/other-tools.md](docs/other-tools.md#what-a-request-may-ask)).
- **The effort is taken however a program says it**, by both APIs: also in `reasoning` and `chat_template_kwargs`, with
  `off` as well as `none`. Each word is the nearest effort that the model's makers gave it, medium being high and max being xhigh for Qwen4-35B-A3B; one that is no
  effort is answered at the model's default, where it was refused before ([docs/modes.md](docs/modes.md#effort-how-hard-a-reply-thinks)).
- **More files of Qwen4-35B-A3B load**: those whose n-gram table is in Q4_1 or Q5_0, or whose embedding is in Q4_0. `keyhole-engine inspect` also says now
  what only the load said before: that a file has some layers' experts in Q8_0 and others in a K-quant, which the engine does not take together.

### The app (`app/`)

- **NemoChonk-Nano's tab names the file for your PC**, reckoned from its VRAM and RAM on Radeon cards from 8 GB up and on integrated Radeon graphics: IQ3_XXS on a 16 GB card with 32 GB of RAM, IQ2_XXS on 8 and 12 GB. Each file has
  a line that says which PC it is for, and **Measure this PC** measures them.
- **AtomicChat's uncensored files of Qwen4-35B-A3B** are in the list, under **Qwen4 Uncensored**: AD-IQ2_XXS, IQ2_XS, IQ3_S, IQ4_XS, Q4_K_M and Q5_K_M, 23 to 44 GB. Their
  headers were checked and no file was run ([docs/qwen4-35b.md](docs/qwen4-35b.md#10-an-uncensored-copy)).
- **The Start page offers the efforts that the model has**, three of them: low, high and xhigh for Qwen4-35B-A3B, low, high and max for NemoChonk-Nano. It
  showed five, of which some did the same. The effort chosen before stays, as the nearest of them.
- **A reply at the highest effort may think twice as long** in a context of 131,072: up to 32,768 tokens.
- **The Models screen's tabs name their model**: **Qwen4 Uncensored**, **Qwen4 Swift** and **Qwen4 GSQ-RCO**, where they said "Uncensored", "Swift" and "GSQ-RCO" alone.
- **A chat longer than the context goes on.** Opened after a start at a shorter context, it ended at the next message with "prompt is too long". Its older
  part is summarised now from as far back as fits.
- **A summary that was stopped or failed no longer leaves "Making room" on the screen** for the rest of the chat, and a call that the window's close cut
  short is marked so when the chat is opened again.
- **A tool's row shows a file of your folder by its path in the folder** where the model wrote the whole path, whose end, the file's name, was cut off.
- **While a long prompt is read, the line over the message box says about how long the rest takes**, also where a chat is read again for its summary.
- **Formulas are drawn.** What a model writes in LaTeX (`$..$`, `\(..\)`, `$$..$$`, `\[..\]`) shows as mathematics in the chat and in a Markdown file's preview, by the
  window's own browser. Amounts like $5 and $10 stay text, and a command it does not know stays as it was written.
- **Restart with other choices** counts the experts that the RAM set there holds, where it showed the running load's, and offers a tune only of files that have one.

## 0.1.27 (2026-12-25)

### The engine (`engine/`)

- **Replies are written some 1.5% faster** (±0.1% on an RX 7900 GRE, the same bits). The graphics card stands still for some 50 millionths of a second between two portions of work,
  and each pass came in four of them. It comes in one now, the next pass's draft steps with it ([results/writing.md](results/writing.md#a-pass-in-one-submission-2026-12-24), "A pass in one
  submission"; `KEYHOLE_ONE_SUBMIT=1`: as before).
- **Replies are written a little faster on AMD's cards** (0.65% ±0.10% on an RX 7900 GRE, the same bits). Between two steps of a pass the driver
  no longer empties the card's second-level cache: the engine now names the memory each step has to wait for, where it had named all of it
  ([results/writing.md](results/writing.md#a-runs-barriers-name-the-buffers-they-are-for-2026-12-24), "A run's barriers name the buffers they are for").
- **Long reads are a little faster past 81,920 tokens** in a context of 262,144 (a layer 2.2% shorter on an RX 7900 GRE, the same bits): the attention over old positions
  goes in bigger parts where what they read fits the card's memory at once
  ([results/reading.md](results/reading.md#past-the-cache-of-old-positions-four-parts-of-a-pieces-attention-as-one-2026-12-24), "Past the cache of old positions").
- **Long prompts are read 2% faster with the drafting head's 4-bit file** (UD-IQ4_XS on an RX 7900 GRE as the app starts the engine, the same bits). After each piece of
  a prompt the head goes over it too, and its largest matrices now take two thirds of the time there, on the RX 7700 XT to the RX 7900 XTX. On every card a prompt's pieces no longer
  compute the next word's scores where more of the prompt follows; and on AMD's cards the experts add up their sums in fewer operations
  ([results/reading.md](results/reading.md#the-drafting-heads-part-of-a-read-an-output-nobody-reads-and-the-experts-additions-2026-12-24), "The drafting head's part of a read").
- **Long prompts are read another 0.6% faster with UD-IQ4_XS** (on an RX 7900 GRE, the same bits): the largest matrices, in Q5_K, wait less for their next numbers. On the
  RX 7700 XT to the RX 7900 XTX ([results/reading.md](results/reading.md#a-reads-ten-largest-kernels-and-q5_ks-products-by-the-subgroups-number-2026-12-25), "A read's ten largest kernels"; `KEYHOLE_SHARED_NUMBER=0`: as before).
- **The RX 7600 and the Radeon 740M to 890M on Windows take the linear attention's delta rule in a form that fits their registers**, with the same bits. AMD's compiler
  kept part of it in memory there, at every token. How much faster it writes is not known, since nobody has measured it on such a card: `KEYHOLE_DELTA_FEW=0` is the form as it
  was, to compare ([results/cards.md](results/cards.md#the-delta-rule-for-chips-with-fewer-registers-2026-12-24), "The delta rule for chips with fewer registers").
- **The engine started by hand on a K-quant file no longer fails at its first reply** with a drafting head and none of the launchers' switches
  (`a product's kernel for every length of run`): a run checked in two halves had left out the kernels that serve short and long runs alike. The app
  and the launch scripts check such a run in one piece (`KEYHOLE_HALVES=0`) and were never affected.

### The command line (`keyhole-cli`; [docs/other-tools.md](docs/other-tools.md#a-program-that-starts-the-engine-itself))

- **Help, and a word on what was mistyped.** `keyhole-cli COMMAND --help` says what a command does, its flags and an example;
  `keyhole-cli serve ... --prot 9000` is answered `serve has no flag --prot: did you mean --port?`, where it got the whole usage and no word
  of what was wrong. `--version`, and `--port=9000` beside `--port 9000`. The exit status means the same on every command: 0 done, 1 failed,
  refused or stopped, 2 a command line not understood; a flag without its value is 2 now, and help asked for is 0.
- **Short names.** `keyhole-cli pull iq4xs`, `UD-IQ4_XS` or `Q5_K_M` name a file as `qwen4-35b-iq4xs` and the whole name do, and a name that is
  nearly right is answered with the ones it is near.
- **The list says what fits.** `keyhole-cli list` shows which files this PC's VRAM and RAM hold whole, each one's short name, and how much is here of a
  file that came in part, and folds no row on a narrow terminal (`--json`: `bytes_here`). A models' folder on a drive that is not plugged in is
  named as such by `list`, `serve` and `tune`, where they said that the files were not there and to download them.
- **A download survives the network.** Where the connection drops in the middle of a `pull`, it tries again by itself for ten minutes and goes on from what
  came, where it ended with `aborted`. It says first how much will come and refuses at once where the drive lacks room for all of it, not after
  the first 32 GB; its line shows the whole pull's share and the time left, and fits the terminal. `--quiet` leaves the progress out. What the network
  or the drive refuses is said in words ("huggingface.co was not found: is this PC online?"), on every command.
- **Through a proxy.** The models' downloads and Keyhole's updates, the app's as `keyhole-cli`'s, go by the proxy that `HTTPS_PROXY` names, but for the
  hosts in `NO_PROXY`; where a proxy is the only way out, neither came through.
- **It ends when it should.** A second Ctrl+C ends a command at once, and one whose reader is gone (`keyhole-cli pull NAME --json | head`) stops as if
  asked, where it ended in a page of Node.js's own words. Ctrl+Break, by which a program on Windows asks one it started, is a stop too: it ended the
  engine hard.
- **A serve for programs.** `keyhole-cli serve NAME --json` says as JSON lines when it waits for another engine, when the model is loaded, and why
  it ended ([docs/other-tools.md](docs/other-tools.md#a-serve-as-json-lines)). Without a name it serves the file the app would start. A port in use is said before the
  model is read, by the name of the program that holds it, where the engine ended in Windows' own words; so are an engine's program that is missing and what holds
  the rig.
- **What runs, and stopping it.** `keyhole-cli status` says which model is served, where, whether it is loaded and who started it, the app or `keyhole-cli`,
  and what is being downloaded; `keyhole-cli stop` ends, from any terminal, the engine that `keyhole-cli serve` runs. Both take `--json`.
- **A model file deleted.** `keyhole-cli remove NAME` lists what goes, the file and what no other file here uses of what came with it, says what that frees,
  and asks first (`--yes` for a script). It is refused while an engine runs.
- **Your own files too.** `keyhole-cli serve` and `tune` take a model file that the app has under **Use own model**, by its name there, and start it
  as the app does; `keyhole-cli list` shows them below its table, and `--json` in a list of their own (`own`).
- **The RAM the app takes.** `keyhole-cli serve` reckons the RAM it locks from the app's last load of that file at that context on this PC, as the app
  does; it reckoned from this PC's parts alone, a few GB off where a load had found more or less room in VRAM.
- **The Tab key** completes commands, flags and models' names in bash and PowerShell, by the script of `keyhole-cli completion bash` or `powershell`.
- **From any folder.** `keyhole-cli` works through a link in a folder of the PATH on Linux, and in Windows' cmd by a name in quotes from the PATH, as some
  programs start it; both ended in Node.js's own words.

### For other programs (the engine's server)

- **A program is told that a chat has outgrown the context in words it knows.** Through OpenAI's API the engine said so in a
  sentence of its own, which Aider's library took for any other bad request. It is OpenAI's own sentence now, with its code
  and its field, so a program that shortens a chat by itself on OpenAI's servers can do it here too.
- **A program that waits for another's reply hears so.** The engine serves one request at a time, and one behind a long reply
  heard nothing until that had ended. A streamed request gets a sign of life while it waits now, what is wrong with a request
  is said at once, and a program that goes gives up its place, also one that sent more than its request before it went.
- **The engine's address answers as programs expect one to**: the model by its id (`GET /v1/models/ID`), a HEAD request, and
  a refusal in Anthropic's own shape where Anthropic's API was asked. A request with a header in another encoding than UTF-8
  (a folder's or a person's name in it) is no longer refused, and a refused one is told so, where its connection broke off.
- **A program's stop texts end an answer** (`stop`, `stop_sequences`): the answer went on past them. They are found wherever
  they fall between the model's tokens, and the thinking is not searched for them.
- **A program that asks for a tool call gets one** (`tool_choice` `required` or a tool's name, Anthropic's `any` and `tool`): the
  model could answer in words, which VS Code's own requests of that kind take for a failure.
- **A program that wants JSON has the model asked for it**, with its schema (`response_format`, `output_config.format`). The
  model never saw the schema before. It is asked and not held to it: a program that needs valid JSON has to check it.
- **What the engine cannot give is refused by name**, and not passed over: several answers (`n`), the tokens' probabilities
  (`logprobs`), and functions in their old form (send `tools`). What a request is answered without is named in the engine's log.
- **The usage of a stream comes as OpenAI sends it** where a program asks for it (`stream_options.include_usage`), and says how
  many tokens the thinking took.
- **One tool call at a time, where a program asks for it** (`parallel_tool_calls` false, `disable_parallel_tool_use`): the
  reply ends with its first call. It was passed over, and a program that runs one call a reply got several.
- **A chat of Claude Code's that goes on after the engine was started again keeps its replies apart.** The replies' ids began
  at 1 with every start, and Claude Code puts two replies of one id together as one.
- **The results of tools that ran side by side reach the model with their own calls**, also where a program sends them as they
  came in: a result was read as that of the call in its place.
- **A document that a program sends as text is read** (Anthropic's `document` and `search_result` blocks), under its title. The
  model was told that something was there which the engine cannot read, as it still is of a PDF.
- **A summary of a long chat goes on from what the engine holds of it** where a program asks for text alone (`tool_choice` none, as
  VS Code does for its summaries). The tools were taken out of the prompt, so that the whole chat was read again from its
  start, and a reply in which the model began a call ended there, or was empty.
- **No tool call where a program declared no tools**, and none half begun in the chat that goes on.

### The app (`app/`)

- **The model's searches find what is there.** Glob and Grep told the model "no files" and "no matches" of files that were there: in a
  folder of more than 20,000 files, where a build's output came before the sources; in files over 2 MB; for patterns such as `./src/*.js`,
  `*.[jt]s`, `*.js,*.ts` or a file's whole path; for `(?i)` and `[[:space:]]`; for `^using` in the first line of a C# file that begins with a
  byte-order mark. They now look at the project's own files first and at what `.gitignore` names last, take those patterns, and say what they
  passed over or did not come to. Of a long line they give what is around the match, and they read files in UTF-16 and in Windows' older
  encodings.
- **Read helps itself past a wrong path**: a file that is not where the model names it is said with where the folder has one of its name,
  and a folder with what it holds. Files in UTF-16 (what PowerShell 5 writes with `>`) and in Windows' older encodings are read, where the
  first were "not a text file" and the second showed � for every letter with an accent.
- **Write leaves a file as your programs and git have it.** A file whose lines end in CR LF, as git for Windows checks them out, keeps them
  where the model writes it anew or adds to it, and so it keeps its byte-order mark and its encoding (UTF-16, Windows' older ones). What is
  added begins a line of its own: `node_modules/` added to a `.gitignore` whose last line had no end made `distnode_modules/` of it. A new
  `.bat` or `.cmd` gets the line ends that `cmd` needs.
- **The model does not write over work it has not seen.** A file that you changed in another program since the model last read it was written
  anew without a word. The write is now refused, its content remembered, until the model has read the file again. An edit is made, as the
  text it replaces is still there, and the model is told that the file has changed. Where the model would make a file that is there and that
  it has not read, it is told to read it first; the answer named a call that adds the text to the file's end, a second README under yours.
- **A file that the model writes anew is not put under the old one.** Where its call named no mode, the new text went to the file's end if that file was the last one written, however
  much had come in between, and the file held both. The model is now asked which it means.
- **Edits go through at the first try more often**: where the model's quote of the old text differs from the file only in blank space at the
  ends of lines, in quotes, dashes and spaces made for print (’ for ', a no-break space) or by the line numbers it read, and the file
  has it once. A call that came without its new text took the old one out of the file; it is refused. On Windows an edit no longer gives
  `README.md` the name `readme.md`.
- **Commands say what they did.** The model gets a command's output as a terminal shows it at its end: without colours, and one line of a
  progress bar where hundreds took the place of the error. What is cut from a long output is in a file the model can read, so it need not
  run the command again. On Windows the letters of `cmd`, PowerShell and Python arrive (a `✓` printed by a Python script had ended it with an
  error). `git commit` without a message no longer waits two minutes in an editor nobody sees; a command that asked a question or ran out of
  its time is told what to do instead. `cmd /c` and `> nul`, which Git's bash reads as something else, are refused before you are asked.
- **A failure is said in words**: that another program holds a file open, that the drive is full, or that the working folder is gone (its
  drive unplugged), where the model got the system's code for it, or a command that had failed without a word.
- **Stop ends a command whole, and a read of the web at once.** On Windows a command that was stopped, or that ran out of its time, could go
  on for a moment with its next part: of `npm test; rm -r dist`, stopped in the tests, the `rm` could run (`node app/tests/tools.mjs` holds
  it). A command that wrote faster than the app takes its output, as `cat` of a large file that is no text does, held the whole app for as
  long as it wrote, the Stop button and the time limit with it; so did a web page of 2 MB whose tags are never closed, for minutes. While a
  site did not answer, a stopped reply went on for up to 20 s. Pages in older encodings keep their letters, and a page that only its scripts
  fill is said to be one.
- **Look and Show say what is wrong with a page that does not come.** A server that takes the request and answers nothing, and a page whose
  script runs without end, are told as such; the first was "shown" after 45 s, the second "went to another address by itself". An element
  that the page's scripts make a moment later is waited for, and `localhost:5173` is an address without its `http://` too.
- **The tools' descriptions say more in as many tokens** (1,223, counted by `engine tokens`): that each command starts in the working folder
  and nobody answers what it asks, that part of a file is changed with Edit, that a quote goes without Read's line numbers. A chat kept ready
  is read again once.
- **What the model wrote is not lost where its call is refused**: a long file sent to a path with one folder's name wrong had to be written
  again whole; the app now says which path was meant and remembers the content. A call that came without its content no longer empties the
  file it names, and `~/notes.txt` no longer makes a folder named `~` in your project. In a question of the model's, an option that came as an
  object shows its label on the button, where `[object Object]` stood.
- **Measure this PC names a missing drafting head, and is right about integrated GPUs.** Without a head every pass of the GPU writes one
  token, and the report showed a dash where the tokens a pass stand: it now says that this is the main limit and where to get a head. On a
  GPU that uses the PC's RAM (a Radeon 740M) it said that the GPU's memory was overfull and to lower **VRAM for experts, at most**, which
  would have made it slower: it took the driver's budget for a card's own memory
  ([#36](https://github.com/iTroy0/Keyhole/issues/36), [#37](https://github.com/iTroy0/Keyhole/issues/37)).

## 0.1.26 (2026-12-24)

### The engine (`engine/`)

- **Replies are written faster** ([results/writing.md](results/writing.md#a-passs-commands-past-wgpu-the-next-layer-read-ahead-by-the-layers-that-wait-and-passes-of-up-to-16-2026-12-24), "A
  pass's commands past wgpu"). On UD-IQ4_XS and an RX 7900 GRE as the app starts the engine, the same tokens by 0.1.25 and
  by this build: the code prompt 240 for 230, an edit 235 for 229, a chat 217 for 207, with the same
  bits. A pass's commands go to the graphics driver without a second check of each, which spares a slow processor the most (a driver that
  freezes or resets on it: `KEYHOLE_RAW_RUNS=0`, in Settings, "Further switches");
  where a layer waits for the processor's experts the GPU reads the next layer's weights into its cache, on any card whose
  cache is worth it; and a pass copies up to 15 tokens that the chat already holds, where 7 were the most.
- **Long prompts are read faster, and in a context of 262,144 tokens a chat's reads too, some 8%** ([results/reading.md](results/reading.md#a-weight-decoded-once-for-64-positions-a-pieces-experts-in-the-submission-before-them-and-small-rests-as-written-runs-2026-12-24), "A
  weight decoded once for 64 positions"). On UD-IQ4_XS and an RX 7900 GRE as the app starts the engine, in the larger context: 40,000 tokens in 17.5 s
  for 19.0 with 0.1.25, 100,000 in 44 s for 47, and what a chat reads between replies, 43 to 3,000 tokens, 5 to 9% sooner. In a context of up to 131,072 the gain is a long prompt's: 100,000 tokens some 4% sooner, while
  16,384 tokens and pieces of 300 took as long as with 0.1.25. The same bits. The graphics card unpacks each weight of a long prompt once for 64 tokens, where it did for every 16, on the RX 7700 XT
  to the RX 7900 XTX. Every card, measured on the RX 7900 GRE alone, is given its work in fewer portions, no longer stands still while a
  long prompt's numbers cross to the processor, and reads a prompt's last few tokens the way it writes. Past 131,072 tokens of context, where the
  model's memory of a chat is held in 16 bits, a long read's attention takes half its time on the RX 7700 XT to the RX 7900 XTX on
  Windows ([how](results/reading.md#a-long-reads-attention-with-keys-in-16-bits-2026-12-24)).
  An RX 9000 card takes the first with `KEYHOLE_SHARED=1` (Settings, "Further switches"), unmeasured.
- **RDNA4's cards (RX 9000) read long prompts faster, an RX 9070 XT some 4%** (#30; [results/reading.md](results/reading.md#asked-for-on-a-card-the-placed-kernels-do-not-fit-2026-12-23), "Asked for on a card
  the placed kernels do not fit"). They read them as an RX 7600 to 7900 does since 0.1.24, most of a long piece's products in
  32-bit floats off the card's matrix units, which 0.1.25 did there only with `KEYHOLE_MMA_FLOATS=1`. An RX 9070 XT on
  Windows with UD-IQ4_XS, two runs each way: 16,384 tokens at 2,531 and 2,655 tok/s for 2,444 and 2,537, pieces of 300 at 1,413
  and 1,645 for 1,379 and 1,610, and a reply written as fast, with 61 to 78 fewer experts in VRAM. The RX 9070, 9060 XT and 9060 and the Radeon AI PRO cards take it unmeasured. A long
  piece's last bits are others than before there, as on RDNA3's cards; `KEYHOLE_MMA_FLOATS=0` keeps every product on the units.

## 0.1.25 (2026-12-23)

### The engine (`engine/`)

- **A reply deep in a long chat is written some 4% faster** ([results/writing.md](results/writing.md#a-long-runs-commands-the-moves-gaps-and-a-draft-step-without-its-checks-2026-12-22), "A long run's
  commands, the moves' gaps and a draft step without its checks"). On UD-IQ4_XS and an RX 7900 GRE, writing for five minutes
  in a chat of 113,000 tokens: 301.4 and 300.1 tok/s for 0.1.24's 289.4, with as many tokens a pass and the same bits. The
  code reply of the README, right after a load: UD-IQ4_XS 296 tok/s for 292 and UD-Q4_K_XL 281 for 277, UD-Q5_K_M 249 for 238
  and UD-Q6_K_XL 214 for 205 ([results/vs-llamacpp.md](results/vs-llamacpp.md#keyhole-0125-the-releases-engine-beside-0124s-2026-12-23), "Keyhole 0.1.25"). A
  pass's commands are made and sent by a thread of their own, experts on their way into VRAM are packed while the CPU has
  nothing else to do, a draft step leaves out checks it does not need (on AMD's cards, as NVIDIA's had it), and two of a
  layer's kernels are one.
- **A long text is read 1 to 2% faster** on RDNA3's cards (RX 7000), with the same bits
  ([results/reading.md](results/reading.md#the-mixers-down-products-each-subgroup-by-itself-and-a-mixers-first-two-kernels-in-turns-2026-12-23), "The mixers' down products"). On UD-IQ4_XS and an RX 7900 GRE 16,384 tokens go at
  2,080 tok/s for 2,029 (means of nine runs each; 1.8% by the GPU's clock), 100,000 tokens at 2,147 for 2,127 (of two).
- **A chat can be kept on the drive** (`KEYHOLE_SAVED=DIR`, off unless set; [results/long-context.md](results/long-context.md#chats-kept-on-the-drive-keyhole_saveddir-off-unless-set)): what the
  engine has read of it is written when another chat takes its place, after two minutes without a request and as the engine
  ends, and taken back when it goes on. On an RX 7900 GRE 125,000 tokens came back in 0.9 s where the read took 62 s, with
  the same bits, and a chat's pictures are not encoded again. A request names its chat (`keyhole_chat`); other programs'
  conversations are not written.
- **Conversations with pictures are parked in RAM too** (`KEYHOLE_PARK`), as those without have been.
- **The second new chat of a session starts at once.** A checkpoint stays where the person's last message begins, so the
  next new chat reads its own message alone, 25 tokens in 0.11 s for 2,062 in 1.23 on an RX 7900 GRE at a context of 262,144,
  and a last message sent again is not read with what came before it. Every later message is read some 15 ms slower for it.
- **RAM is no longer locked for experts that are all in the GPU's memory** (#28; [results/placement.md](results/placement.md#ram-where-vram-holds-every-expert-2026-12-23),
  "RAM where VRAM holds every expert"). Where the GPU's memory holds every expert of the file, the load gives back the RAM
  it was given but for the experts that leave as a long context fills, and a batch's: UD-IQ2_XXS on a 16 GB card at a
  context of 32,768 keeps 0.71 GB locked of the 8, at 65,536 4.14, at the same speed and with the same bits. `--ram-gb`
  (**RAM for experts**) is then the most, not the amount. Where not every expert fits, nothing changes.
- **Tune keeps the part that gains** (#17; [results/tune.md](results/tune.md#judged-once-more-the-part-that-gains-where-another-loses-2026-12-23), "Judged once more"). Where a card's shapes
  gained clearly in one part, reading say, and lost clearly in another, a tune kept none of them. It now judges the shapes
  of what gained once more, alone, and keeps them if they still gain and nothing clearly loses; the sentence at the end says
  what was kept and what lost. Programs that read a tune's JSON lines find a step more and what the first judging found
  ([docs/other-tools.md](docs/other-tools.md), "The progress of a tune, as JSON lines").

### The app (`app/`)

- **Keep long chats ready**, a setting, off by default: a long chat opened again, after Keyhole was closed or after other
  chats, goes on at once instead of being read again. 100,000 tokens take some 2.7 GB on the drive at a context of 262,144
  (5 GB up to 131,072); you set how much all of them may take (20 GB), the ones used longest ago leave first, and turning
  it off deletes what was kept, never the chats ([docs/app.md](docs/app.md), "Long chats kept ready").
- **Try again and Edit.** The last reply has a button that drops it and sends your message again, also after a reply that
  was stopped, failed or never came; your last message has one that lets you change it in its place and send it anew.
  Where the dropped reply changed files, the app says how many and asks whether to keep those changes or undo them; the
  background commands it left running are stopped ([docs/app.md](docs/app.md), "The window").
- **The instructions the model is given name the working folder and the day in their last line**, so that all before it is the
  same in every chat and the engine reads it once.
- **It asks before it reads a file that may hold secrets**: `.env` and the like, private keys, `credentials.json` and other
  kept sign-ins, also in the working folder. A search of the folder passes such files over and says which; `.env.example`
  is read as before.
- **An update is installed only if the project signed it.** Each file of a release has a signature beside it, made with a
  key that is never on GitHub; the app checks it before it unpacks anything, and refuses a release without a good one,
  saying why, with the version you have left as it is. So someone who got into the project's GitHub account could no
  longer send you a program of theirs through **Update**. This version checks the updates after it; the update to it from
  0.1.24 is still checked by GitHub's SHA-256 alone. [SECURITY.md](SECURITY.md#the-signature-of-an-update) says what the
  signature does not cover, and how to check a file by hand.
- **`keyhole-cli update`** puts the newest release in place without the window, checked as the app's own update checks it;
  `--check` only says whether one is out, and `--json` says what it does as JSON lines, for other programs
  ([docs/other-tools.md](docs/other-tools.md), "The progress of an update, as JSON lines").
- **`KEYHOLE_MMA_FLOATS` and `KEYHOLE_TURN` are among the Further switches**, so that a card nobody has measured can try the
  way an RX 7600 to 7900 reads a long prompt (#14, #30): set the first to 1, and compare **Measure this PC** with it and
  without. On an RX 9070 XT it did nothing before, whatever [docs/setup.md](docs/setup.md) said; it stays off there unless
  set, and whether it reads faster there is not known.
- **On an integrated GPU that holds every expert of UD-IQ2_XXS** a start asks for 2 GB of RAM for experts, not 8, and the
  Models page no longer says that the PC lacks RAM to load the file (#28: a Radeon 890M that may use 17 GB in a PC of 31).

## 0.1.24 (2026-12-22)

### The engine (`engine/`)

- **A prompt reads faster on AMD's cards, short pieces and long ones** ([results/reading.md](results/reading.md#short-pieces-in-the-experts-form-and-long-pieces-in-f32-2026-12-22), "Short
  pieces in the experts' form, and long pieces in f32"). Against 0.1.23 in one sitting on an RX 7900 GRE
  ([results/archive/vs-llamacpp-history.md](results/archive/vs-llamacpp-history.md#keyhole-0124-the-releases-engine-beside-0123s-2026-12-22), "Keyhole 0.1.24"): 1,200 tokens in pieces of 150 at 1,248 tok/s for
  946 on UD-IQ4_XS and at 1,020 for 857 on UD-Q5_K_M, in pieces of 300 at 1,484 for 1,100 and 1,265 for 991, 16,384 tokens
  at 2,042 for 1,843 and 1,867 for 1,521, 100,000 at 2,124 for 1,905 and 1,848 for 1,461. Pieces of up to 511 tokens, most
  of what a chat reads, keep their bits: the linear attention's delta rule, the K-quants' fixed products and their experts
  have faster kernels. Longer pieces on RDNA3's cards (RX 7600 to 7900): most of a layer's products leave the card's
  matrix units for kernels in 32-bit floats, and the K-quants' experts too. A long piece's last bits are others than
  before; its picks and its most likely tokens are the reference's as they were. `KEYHOLE_MMA_FLOATS=0` keeps every
  product on the units.
- **The Radeon 890M has kernel shapes of its own built in** (PCI device 0x150E), from the tunes posted on two 890Ms
  (#17, #27): for a file whose experts are below 4 bits, such as UD-IQ2_XXS, its tune's shapes of a written token and of
  a read (on that card writing +3.5% and reading +28.9% of the GPU's time; the second card's tune of the same file kept
  reading +25.5%); for a file whose gate and up are IQ4_XS in every layer, such as UD-IQ4_XS, a read's shapes from a tune
  of Swift's IQ4_XS file (reading +27.9%; an 880M's three tunes of UD-IQ4_XS read 24.9 to 27.8% faster). An 890M
  without a tune takes them; other files keep AMD's set and are told that a tune may make them faster. An 890M tuned
  before is told that its defaults changed: `keyhole-cli tune --check` checks its tune again
  ([results/tune.md](results/tune.md#the-radeon-890ms-built-in-set-2026-12-21), "The Radeon 890M's built-in set").
- **A reply is written faster** ([results/writing.md](results/writing.md#a-written-pass-on-the-cpu-on-the-gpu-and-in-the-apps-window-2026-12-22), "A written pass, on the CPU, on the GPU
  and in the app's window"). On UD-IQ4_XS and an RX 7900 GRE, twenty-four drawn replies served with the app's settings
  at 197.4 tok/s for 189.8 on 0.1.23, as many tokens a pass, and the code reply of 3,000 tokens at 290.0 for 283.5. The
  next two entries say from what; and a fault in the moves of experts between RAM and VRAM, never seen in a run, is
  mended.
- **Faster kernels for a written pass on AMD's cards**, with the same bits: on an RX 7900 GRE the layers of a pass of
  four positions reach their picks in 5.76 ms for 6.23, of eight in 6.89 for 7.56, and 100,000 tokens deep 8 to 12%
  sooner. Most of it is the linear attention's largest matrix, laid out in VRAM as its kernel reads it (RDNA3's cards,
  the files that hold it in Q5_K, such as UD-IQ4_XS), and the search for what a pass attends to in a long context.
- **The end of a pass costs the CPU less.** A drawn token is chosen among the few tokens the GPU sends, not by going
  through all 248,320, and the server writes a pass's tokens to its client at once, not one by one: some 2% more
  written, the same text for the same seed.
- **A prompt waits less for the drive** ([results/reading.md](results/reading.md#a-prompts-n-gram-rows-held-asked-for-first-and-before-the-experts-that-leave-2026-12-22), "A prompt's n-gram rows"). The
  n-gram rows read lately are held in 64 MB of RAM, and the others are asked for first. On top of the faster kernels
  above, a chat's read of 330 tokens takes 252 ms for 271 and one of 700 takes 451 for 478: they wait 12 and 33 ms for
  those rows, where it was 29 and 61. A long read waits for them some 2% of its time and gains 1% at most.
  `KEYHOLE_ROWS_CACHE=0`: no rows held.

### The app (`app/`)

- **More room on every screen**: the Models table is in view at the window's first size, the Settings are in two columns
  there, the Engine screen has three in a wide window, and the left bar shows more of each title.
- **Auto stays chosen as the context.** On the Start page, picking "Auto: 128k tokens" after a start at another context went
  back to that one at once, so the engine started with, say, 512k tokens. Auto now stays until something else is picked.
- **The Models screen reckons each file at a context it takes.** The fit is reckoned at the last start's context; after one
  at 524,288 tokens the 8-bit files, which take 262,144 at most, and Flash-Next's, 131,072, were reckoned there too: on a
  PC of 32 GB with a 16 GB card Q8_0 was said to read 17 GB from the drive, where its longest start reads 11. They are
  reckoned at their longest now, and the line on this PC says so.
- **The side panel's speeds are there from the start**, with dashes until the first reply has ended, so the panel no
  longer moves then.
- **The window draws less while the model writes**, on the GPU that computes the next token. The text grows 20 times a
  second at most, where each token had the page drawn anew, and what blinks or turns moves in steps. While 200 pieces
  of text a second arrive the page works 34 ms of each second for 87. An engine beside two windows of 3440 x 1440
  wrote 221.10 and 225.30 tok/s for 221.08 and 218.63 beside windows drawn as before.
- **Measure this PC compares with this release** on the reference PC, all of one day: UD-IQ4_XS writes at 291.0 tok/s
  there, reads a tool's result at 1,485 and 16,384 tokens at 2,088 ([docs/benchmarks.md](docs/benchmarks.md), "Other
  PCs"). It was 0.1.19 until now, and a later engine for the long read.

## 0.1.23 (2026-12-21)

### The app (`app/`)

- **The app reads the GPU from the engine on Windows too.** On a laptop with an integrated GPU beside its NVIDIA card,
  the registry can give no memory for the card: the app found no GPU and reckoned every file for a 16 GB card, so an
  RTX 3070 Laptop GPU of 8 GB was told that UD-IQ4_XS fits, with 6,159 experts in VRAM and a context of 131,072, where its
  load held 1,746 and read 2,668 of them from the drive. Without the GPU's memory no file is said to fit, and the
  context is the shortest.
- **The fit follows this PC.** The VRAM other programs hold on its card, read while no engine runs, stands in for the
  1.0 GB the records' card had beside its loads: that laptop's UD-IQ4_XS is reckoned at 1,705 experts in VRAM, where it
  was 1,118. A file this PC has started takes its own load's count. A file fits where RAM holds every expert VRAM lacks:
  the 1 GB more is for the RAM default alone, so UD-IQ2_XXS fits that laptop's 10 GB, where the page said "reads 1 GB
  from the drive". The tags **fastest** and **nearest the 8-bit file** compare two files that fit, or more.
- **The Start card**: the mode is a small switch, and the experts' row is under it: one bar of VRAM, RAM and the drive
  with their counts, whether a token reads the drive, and where the figures come from (this load, this PC's last start
  of the file, or the reckoning for this PC). The card at the foot of the page, which gave the records' load on any PC,
  is gone.
- **The Models page**: a download has a line over the tabs on every tab, with how far it is on its model's tab and on
  the top bar's **Models**; the model's extras are over the table, with the line of what a start goes without; where
  none of the 4- and 5-bit files fits, the picks are the files that read the least from the drive; the table's bars are
  on one scale, in the side bar's colours of VRAM, RAM and the drive; where the window is too narrow for the table and
  the panel side by side, the panel is over the table, and a row's click scrolls to it; a narrow table drops the
  distance's bar before any column; the stock model's line says the PC its "nothing from the drive" holds for.
- **The top bar**: the places keep their width and the running chip's file name shortens with an ellipsis. Between
  1,001 and 1,286 pixels the chip covered **Settings** and cut its own words; the places' words give way to their signs
  at 1,080.
- **Skills are read again only when they change.** Each message looks at the skills; a `SKILL.md` is read again only
  where its size, time or file changed. A look took 11.0 ms with 65 skills on a Ryzen 9 5950X, 1.07 ms now; 12.48 ms
  with 23 skills on the records' PC, 5.93 ms now ([results/clients.md](results/clients.md#lean-skills-and-file-tools)).
  Contributed by Kyszi (pull request #26).
- **Edit, and Write's replace, write a file whole or not at all.** The text goes to a new file beside it, which is
  synced and renamed over it: a crash or a program reading the file never sees half of it, and a full drive leaves it
  as it was. It is written in place, as before, where the rename is refused (on Windows, while another program holds
  the file open), where the file has other hard links, and where it is read-only. An edit of a 2,000-line file takes
  2.99 ms for 0.18 ms here. Contributed by Kyszi (pull request #26).
- Tests: `app/tests/small-pc.mjs`, the app on a stand-in laptop of 16 GB with an 8 GB card; the preview's pictures at
  1,100, 1,000 and 900 pixels too.

## 0.1.22 (2026-12-21)

### The app (`app/`)

- **The Models page shows one model at a time, with files picked for this PC.** Over the tabs (a model each), a line
  on this PC and up to three files of those that fit it: the fastest, the nearest the 8-bit file, the smallest. A
  model's files are a table that sorts by size, by distance from the 8-bit file and by the RAM a file takes here (a
  bar, with what would come from the drive: `21 GB RAM + 10 GB drive`), and narrows to the files that fit or are
  here. The file shown stands in a panel beside the table: its state and buttons, the experts VRAM holds at a load and
  with the context full, the RAM a start locks, what a download would fetch where a part is another file's already
  here, its packing, its words and its repository. Swift-Qwen4-35B-A3B's table gives its publisher's own distances
  (from the BF16 parent, marked as theirs); the uncensored copy's and Qwen3.8-Flash-Next's 4-bit files have theirs from
  their own 8-bit files, measured for this page (a KL of 0.0094 and 0.0323 on the code reply:
  [results/placement.md](results/placement.md#two-more-distances-from-the-8-bit-file-and-the-loads-against-the-catalog-2026-12-21)). The page does what it did: one download at a time, Pause, Resume, Cancel,
  Check, Make, and Delete, which removes that file alone (a part shared with another file here stays for that file,
  and the panel says what a delete frees).
- **Eleven files of Qwen4-35B-A3B with packings under 4 bits, for a PC that holds no 4-bit file.** The Models page, the
  Start page and `keyhole-cli` list three more of unsloth's files (UD-Q3_K_XL, UD-Q2_K_XL, UD-IQ2_XXS: 19.4, 16.2 and
  11.9 GB with the n-gram table UD-IQ4_XS has) and, as a model of their own, the eight builds of ISTA-DASLab's GSQ-RCO
  (2.75 to 4.5 bits a weight, 13.4 to 20.9 GB with the 8-bit file's n-gram table, which a download links where it is
  here). Each has a launcher word (`qwen4-35b-q3kxl`, `qwen4-35b-gsq-q3k`, ...), in `chat.sh` too, and runs as
  UD-IQ4_XS runs, with the stock model's drafting head and vision file. UD-IQ4_XS stays the file the app starts with:
  the page's "nearest the 8-bit file" goes to one of these only where no file of 4 bits fits the PC. Measure this PC
  takes them, without a reference yet.
- **A start reckons such a file's RAM at each expert's own size where the PC needs it.** Their layers' experts differ
  by half their bytes; where whole slots of the start's RAM would not hold the experts VRAM lacks, the app and
  `keyhole-cli` ask the engine to keep each at its own size (`KEYHOLE_RAM_ROOMS=1`): GSQ-RCO Q3_K then fits a PC of
  24 GB with an 8 GB card in 14 GB of RAM, where 4 GB of its experts were left to the drive.
- **Measure this PC reads a long prompt too.** A third run reads the first 16,384 tokens of the README's long prompt as
  the app reads a long prompt, where the card's matrix units take the pieces, so the report shows a long read beside
  the reference PC's (1,880.87 tok/s on UD-IQ4_XS, the engine of 2026-12-20). The card's numbers have a comma at each
  thousand, as the report's.
- **Measure this PC takes a file of one's own too.** A Qwen4-35B-A3B file added with Use own model (a fine-tune, as
  [#17](https://github.com/iTroy0/Keyhole/issues/17)'s) is offered by its name and marked "own file": it runs as a start of
  it does, its numbers stand beside no reference, and its report says that they do not compare with the reference PC's
  or with the table of other PCs.

### The engine (`engine/`)

- **Ten more packings of experts: Q2_0, Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S.** Each
  weight is ggml's own f32 value, held to ggml's C decoders to the bit on real rows of eleven files, on the CPU
  (AVX-512, AVX2 and one weight at a time give the same bits) and on the GPU, where the IQ packings' tables are
  constants of the kernel's text. A step and a batch of 46 print the same hash on each of the eleven files, and
  each is the lab's reference of its own weights (every pick, a KL of about 1e-9; below). Written like for like on an
  RX 7900 GRE they were from 2% under UD-IQ4_XS to 13% over it, with their fixed weights in Q8_0; a read of 16,384 tokens ran at 1,836 to 1,903 tok/s on the three measured for its
  1,902, their experts by expert in the shape a tune finds for AMD's cards (1,896 tok/s on GSQ-RCO Q3_K for 1,211 as
  built). The files the engine ran before keep their hashes ([results/files.md](results/files.md#the-files-with-packings-under-4-bits-2026-12-20)).
- **RAM can keep each expert at its own size (`KEYHOLE_RAM_ROOMS=1`), for a file with a packing under 4 bits whose
  layers differ.** A slot of RAM sets aside room for the largest expert of any layer: 19.5 GB for GSQ-RCO Q3_K's
  12.8 GB of experts. Asked, the store reserves its slots' addresses and a slot takes only its own expert's pages,
  which the thread that reads the expert locks; RAM of some GB holds as many experts as fit it whichever they are.
  With 5 GB of RAM and 2 GB of VRAM GSQ-RCO Q3_K kept 3,584 experts in RAM for 2,625 and wrote a fifth faster, the
  same bits as whole slots of the same count. It is asked for, not the default: the first read after a load is 15
  to 23% slower with it (each expert's pages are made as it comes from the drive), a load takes 3 s longer, and the
  GPU cannot take such RAM as its own.
- **The fixed weights of the files under 4 bits in their own packings, so each file is exact to itself.** GSQ-RCO's
  BF16 attn_k, attn_v, ssm_beta_alpha and output_hc_up, its IQ builds' attention and ssm_out in K-quants by layer,
  UD-Q2_K_XL's shared expert in Q5_K and UD-IQ2_XXS's attention in Q6_K each have a product in their packing: every
  pick the lab's reference of the file and a KL of about 1e-9, a step and a batch the same bits. OpenUncensored's
  8-bit file computes its BF16 ssm_beta_alpha in BF16 too.
- **A projection in two packings as one kernel for a written token.** UD-IQ4_XS and UD-Q5_K_M hold attn_qkv_gate in
  a K-quant beside a Q8_0 ssm_beta_alpha: two products in each of their 30 linear layers, with a barrier between two
  dispatches that write one row. One kernel now runs both parts' code for a step and a short run, the same bits
  (`KEYHOLE_JOINED=0`: a kernel each, as before). The code reply of 3,000 tokens: UD-IQ4_XS 267.5 tok/s for 264.3.
  The files under 4 bits take the same kernels where their layers hold such pairs.
- **`engine tune` on a file whose attention holds BF16 tensors.** The search read the file's header as stored and
  stopped ("not a whole number of blocks"); it reads it as the load fits it, and searches a projection in two
  packings by part.
- **VRAM's slots by layer where the layers' sizes do not fill whole buffers.** A size's layers past its last whole
  buffer take the next size up: 8,186 of GSQ-RCO Q3_K's experts in VRAM at a context of 32,768 for 5,696.
- **A prompt's read waits less beside its kernels.** After each pair of pieces the engine counted the experts every
  position used, a position at a time on one thread, the card idle: 18 to 20 ms of a pair's 2.16 s. Each layer's
  experts are now counted by a task of the pool's (2.6 to 2.8 ms, every number the same). A read's first pieces move
  some 30 experts a layer into VRAM, and one thread packed them: four do now. A run's n-gram rows are read in the
  file's order, whatever order its tokens ask for them in (the code prompt's 15,942 reads in 97 to 104 ms for 124 to
  200). The long read as it was within a percent (1,857 and 1,849 tok/s for 1,846 and 1,840 with the first change);
  the code prompt 1,052 tok/s for 992 and 1,033 with the second
  ([results/reading.md](results/reading.md#what-a-read-waits-for-beside-its-kernels-a-pairs-uses-a-first-pieces-moves-and-rows-and-what-ram-holds-after-a-load-2026-12-20)).
- **A prompt's pieces make a mixer's output in the kernel of its up product.** Each of a layer's two mixers ended, for
  a piece of a prompt, in a product of 8,192 rows and a kernel that read those rows again to make the mixer's output:
  67 MB written and read again for a piece of 2,048 positions. Where the up product is a K-quant's (UD-IQ4_XS), the
  product's kernel now makes the output itself, on the card's matrix units for the long pieces and in a kernel of the
  shader language for shorter ones of 128 positions or more, every word the same (the load checks that on the card, and
  keeps the two kernels where one differs). On an RX 7900 GRE: a read of 16,384 tokens at 1,914 and 1,908 tok/s for
  1,876 and 1,874, the read of 100,000 at 1,899 and 1,892 for 1,876 and 1,870, 50,000 tokens at a context of 262,144 at
  1,882, 1,876 and 1,859 for 1,844, 1,810 and 1,811. `KEYHOLE_UP_FUSED=0`: as before
  ([results/reading.md](results/reading.md#a-mixers-up-product-and-its-output-in-one-kernel-on-the-matrix-units-and-off-them-2026-12-20)).
- **`KEYHOLE_RAM_FILL=1`, off by default: every expert VRAM lacks is read into RAM behind the load.** A process's
  first read otherwise waits for the drive at each expert the warm-up did not use. It is off because a long read's
  numbers then follow other copies in RAM than before (the record says how, and what `KEYHOLE_VRAM_CPU=0` changes).
- **Tune's check of the bits compares the model alone.** The check's reply is written a token at a step with no drafts,
  and its runs compare the model's numbers and the tokens written, which are all of the output. The drafting head's
  guesses only choose what a pass checks: on an RX 9070 XT with a fine-tune's file, the guesses at one place differed
  between two runs of the same settings while the model gave the same numbers, and the tune stopped with nothing changed
  ([#17](https://github.com/iTroy0/Keyhole/issues/17)). The reply now also checks a step's shapes at one position, which
  only the head's draft steps ran before; where runs differ, the message names both differences.

## 0.1.21 (2026-12-19)

### The app (`app/`)

- **A new look.** The app's colours follow the banner: a teal-black ground, rules of one grey and orange for what acts
  (in the light look a darker orange on a warm white, for its contrast). The mark is a memory tile with two corners
  clipped and a keyhole cut out of it in straight edges (a chamfered head over a flared slot, which stays sharp at 16
  pixels), at the head of the left bar, on an empty conversation, and as the window's and the page's icon. The places, **Chat**, **Engine**,
  **Models** and **Settings**, are tabs in the top bar, each with its sign (the signs alone in a narrow window), and the
  left bar opens with Keyhole's mark, name and version, then **New chat** in the accent. Every text keeps a contrast of
  5:1 or more on the dark grounds; the 118 pictures of `node app/tests/preview.mjs` report no contrast under 4.5.

- **Swift-Qwen4-35B-A3B, a model of its own.** ukisai's fine-tune of Qwen4-35B-A3B is on the Models screen after the
  uncensored copy, with the stock card's files but the one made on this PC: IQ4_XS, Q8_0, Q5_K_M, Q4_K_M, Q4_K_XL,
  Q5_K_XL and Q6_K_XL, each unsloth's recipe of that packing by its header, pinned to the repository's revision and
  SHA-256, with its publisher's own figures marked as theirs. Its words (`qwen4-35b-swift` for IQ4_XS,
  `qwen4-35b-swift-exact` for the 8-bit file, `qwen4-35b-swift-q5km` and so on; the app, `chat.sh` and `keyhole-cli`)
  start each file as the stock word of its packing starts unsloth's, with the stock model's drafting head and vision
  file. Each second part is unsloth's of the same packing byte for byte: a download of either links it to the other's
  where that is here, whichever came first (fetched where the link cannot be made). On each model's own reply the stock head drafts as many tokens a pass
  for it as for the stock model ([docs/qwen4-35b.md](docs/qwen4-35b.md#11-swift-qwen4-35b-a3b),
  [results/quality.md](results/quality.md#swift-qwen4-35b-a3b-against-the-stock-model)). The default stays UD-IQ4_XS.
- **A part two files share says so on the Models screen.** A file here whose part is one file with another file's
  (a hard link) says which part, with which file, and what **Delete** frees, since the part stays for the other file;
  the folder's total counts it once (it counted it for each file). **Download**'s title says what is linked rather than
  fetched.
- **`keyhole-cli pull --json`: a download's progress for a program** (issue #22). One JSON object a line on standard
  output and nothing else there: first every file the pull covers, the extras and each part of a file included, with
  its exact bytes, what is here already and what is still to come; then each file's `downloading`, `checking` and
  `making`, about every 0.5 s while bytes move; a `file_done` for each file (here already, downloaded, linked or made);
  and `done` or `error` last, with the exit status. Every line from the first to `done` carries the files finished and
  the bytes here, of all of them. A download that goes on from its part counts from there. Without
  the flag the lines on standard error stay as they were, those into a pipe every 2 s instead of every 10, and a pull
  also says which of the extras it uses are here already
  ([docs/other-tools.md](docs/other-tools.md#the-progress-of-a-pull-as-json-lines)).
- **Tune for this card, in the app.** The Start page has one small line under the file chosen, for every card a tune
  covers: **Tune for this card**, which opens Settings at the card **This card** with its **Tune** button ready, and the
  card's state for the file (tuned on a date; checked, the defaults best; built-in shapes for its family; not tuned yet;
  unverified since the driver changed, the last two marked); a card of a family whose shapes are built in may tune too,
  and nothing pops up. Settings has **Tune this card** for every card: the state in one line (built-in,
  tuned on a date with its gains, checked, unverified, not tuned), **Tune**, **Re-check** and **Forget**. The state is
  the engine's: the running engine's `tune`, else `engine inspect` of each of Qwen4-35B-A3B's files here. A tune runs as
  Measure this PC does: the engine stopped first and started again after, the rig held, one line of progress with
  **Stop** (nothing changes), then the verdict in a sentence and **Share on GitHub**, a filled-in issue under the new
  "Tune result" template (the card and its PCI numbers, its driver, the system, the file, the verdict, the shapes kept;
  every absolute path in the engine's words put as a stand-in, no name). Refused at once while another job holds the rig,
  and on a laptop's battery (on Linux a wireless mouse's battery does not count, a USB-C charger does); the progress is
  written in place, so a field being typed in keeps its text ([docs/app.md](docs/app.md#tune-for-this-card)).
- **Tune for this card, in `keyhole-cli`.** `keyhole-cli tune [NAME]` runs the engine's tune of a file with its drafting
  head, warm-up and switches as a start takes them, at a context of 32,768 (without NAME, the file the app would
  start): with the engine stopped (refused while one answers or another job holds the rig, and on a laptop's battery),
  its progress on standard error or, with `--json`, the engine's lines passed through as they are, and each failure of
  its own (a refusal, a file not here, an engine that ended without saying why) as an `error` line too; `--check` and
  `--forget` as the engine's; `--share` prints the run's report and the link that opens GitHub's form for a new issue
  with it, under a new "Tune result" template. `keyhole-cli serve` passes the engine's `tune:` line through as it is
  ([docs/other-tools.md](docs/other-tools.md#a-program-that-starts-the-engine-itself)).
- **Measure this PC says which kernel shapes ran**: its report has a line "Kernel shapes" (this card's own tune, the
  defaults a tune found best, the card family's built-in set, or the defaults with the reason the load gave), so that
  shared numbers compare.

### The engine (`engine/`)

- **A prompt read up to 21% faster on AMD's cards, with the same bits.** A long piece's fixed products on the matrix units
  in kernels placed for their threads (`engine/src/mma/placed.rs`, each product in its own shape; `KEYHOLE_MMA_PLACED=0`:
  the kernels before); UD-IQ4_XS's experts by expert a thread a row, a row's sums in eight parts, every pair's input read
  once a subgroup (`engine/src/kquant_many.rs`, AMD's cards; `KEYHOLE_KQ_MANY=0`: the kernels before), and the balance of
  a long piece's RAM experts priced for it; each piece's CPU sums written straight into VRAM, its next layer's guesses
  left out where RAM holds every expert they would ask for, the drafting head's n-gram rows decoded over the pool; the
  linear attention's convolution of a long piece a thread a channel and position; the delta rule's walk and prep without
  the register and workgroup-memory cliffs that held a quarter of their workgroups back. On the RX 7900 GRE against the
  engine before them, back to back: 100,000 tokens at a context of 131,072 at 1,857 tok/s for 1,532 to 1,548 (+20 to
  +21%), 50,000 session-shaped tokens at the app's 262,144 +19.4%, the 1,354-token code prompt +11.8%, a tool's result
  in pieces of 150 and 300 +4.9 and +4.5%, UD-Q5_K_M's long read +7.7%; writing as before; every gate's hash as before
  ([results/reading.md](results/reading.md#the-four-sections-of-2026-12-19-together)).
- **`engine inspect --json` says the tune file's entry** (`tune_entry`: the entry of this card and model that the load's
  rule finds, its date, driver, verdict and shapes as the file holds them) and whether a tune covers the file at all
  (`tune_covers`), beside the state it said (`tune`): the app's account of a tune comes from them.
- **Tune for this card: `keyhole-engine tune MODEL`.** A card's fastest kernel shapes differ by card and driver (an
  RTX 3090 wrote 41 to 60% faster with its own than with the RX 7900 GRE's). A load now takes, in order: this card's
  tune of the model from the tune file, a built-in set by the card's PCI device (the RX 7900 GRE's family, the RTX
  3090's), its maker's set, or the kernels as built; the shapes are a value of the loaded model, no longer of the
  process. `tune` searches the kernels that make most of the GPU's time (the search moved from `kbench writes`, `reads`
  and `kqwide` into the engine, which kbench now calls), then loads the model with the defaults and the proposals and
  runs a fixed session on the GPU's clock: every third piece of its prompts read by the defaults, the proposals and the
  defaults again from the same position, the reply's passes by the three in turn. Writing and reading are each kept
  where the gain less its noise (the half width of its interval, from the runs' own spread) is 2% or more, and settled
  as no gain where the gain and its noise come to less than 2%; where a part is neither, the session goes on a round
  at a time until both are decided (at most four times its rounds, or three minutes), and only a part still undecided
  then leaves the file as it was ("could not tell"). The session's tokens and every layer's numbers must be the same
  under both. `--check` judges a saved tune again after a
  driver update, `--forget` drops it, `--json` says the progress as JSON lines. On the RX 7900 GRE a run took 57 s and
  found the defaults best (writing -0.1%, reading -1.4%, the noise 0.3% and 0.4%); judged against the kernels as built,
  AMD's sets saved 7.0% of writing's GPU time and 10.4% of reading's ([results/tune.md](results/tune.md#tune-for-this-card-keyhole-engine-tune-on-the-reference-pc)). Where a card
  has no built-in set and no tune of the model, or its tune was made with another driver or other defaults, the load
  says so in one line and `engine inspect` as a warning (only for the files a tune covers: Qwen4-35B-A3B's in K-quants
  or IQ4_XS); `GET /health` and `/v1/models` say `"tune"`. `KEYHOLE_TUNED=0` leaves the file out
  ([docs/setup.md](docs/setup.md#tune-for-this-card)). A new tune's first load runs a piece, a short run and a pass with
  it before its crash marker goes, so that a tune whose kernels end the process stays off by itself. The search's time
  is bounded (`--search-s`, 240 s), a card with too little free memory is told so first, a stop (Ctrl+C, SIGTERM or the
  stop file) reaches the process that runs and changes nothing, and the tune's processes end with it. Stood in for on
  this PC as a card of no known family, and as one whose defaults are the kernels as built (where the tune kept 37
  shapes: writing +6.9%, reading +9.6%), and run on UD-Q4_K_M's several packings. The gates print what they printed.
- **Tune for this card covers the placed kernels and the experts by expert.** The shapes of AMD's placed kernels for a
  long piece's fixed products, and those of kquant_many's experts by expert, are two more parts of a card's set: the
  RX 7900 GRE's family and AMD's set hold the shapes chosen on that card, so a load without a tune takes what it took
  (the gates print what they printed; a read of 100,000 tokens 1,867 tok/s for main's 1,870, the mean of two orders),
  and `tune` searches them on any AMD card, by kind of product for the placed kernels. `KEYHOLE_MMA_PLACED` and
  `KEYHOLE_KQ_MANY` give their parts where set. The placed kernels run only in pieces of 512 positions or more, so where
  their shapes are proposed the verdict's session also reads its prompts in pieces of 677, judged apart as long pieces
  (`long` and `long_extensions` in the `verdict` line); the experts by expert are judged with reading. On the RX 7900
  GRE a tune took 56 s and found the defaults best (writing -0.0%, reading +0.6%, the noise 0.3% and 0.4%): no placed
  shape beat this card's, and kquant_many's `/alt8` for gate and up was proposed and not kept
  ([results/tune.md](results/tune.md#tune-for-this-card-keyhole-engine-tune-on-the-reference-pc), [docs/setup.md](docs/setup.md#tune-for-this-card)).
- **Fewer GPU resets on Linux when the card fills during a pass.** amdgpu could evict one of the engine's buffers while
  its GPU work waited for the CPU, and reset the GPU after 10 s (`ring gfx_0.0.0 timeout`); the engine then spun on a
  core. On Linux the VRAM budget now counts the memory amdgpu moved out of VRAM for other programs (a load right after
  another program had read a budget of 17.10 GB on a 16 GB card, and wrote 73 to 85 tokens a second for 210), checking
  runs of up to 8 positions have their commands made ahead (3 elsewhere), and 0.4 GB is kept beside the spare for the
  engine's own growth (`KEYHOLE_GROWTH_GB`; 1.5% of the writing beside a light desktop). An event the GPU has not set
  for 30 s now ends the engine with one line (`KEYHOLE_GPU_WAIT_S`, 0: forever), on every system. On an RX 9070 XT
  under a test that took 3 GB beside the engine, 1 run in 12 reset where 4 in 10 had; the gates give the same bits
  ([results/cards.md](results/cards.md#the-gpu-reset-on-linux-when-the-card-fills-during-a-pass-an-rx-9070-xt-2026-12-17-and-18), [docs/setup.md](docs/setup.md)). Contributed by Sharkjpg
  (pull request #23).
- **An earlier release of Qwen4-35B-A3B's drafting head is said at the load.** A head file with the size of unsloth's
  release of 2026-12-07, or of its 4-bit copy, and other bytes is the release before, which drafted 2.62 tokens a pass
  for 4.21 on the code reply on an RX 9070 XT (issue #24): `run`, `serve`, `chat` and `engine inspect` now say so, as
  the app's Models screen did. The check reads the first 64 KiB of each tensor, 0.16 s for both heads here.

## 0.1.20 (2026-12-19)

For Windows and Linux.

### The app (`app/`)

- **Qwen4-35B-A3B's UD-IQ4_XS is the default, and nothing is settled before a file is chosen.** The first open settled
  the context and the RAM from Flash-Next's file, the default then, before any file was downloaded, and kept them for
  every file started after: 21 GB of RAM locked on a PC of 32 GB with a 16 GB card, where UD-IQ4_XS takes 14, and a
  context of 65,536 on an 8 GB card, where 49,152 fits. The default mode is now UD-IQ4_XS, exact, first on the Models
  screen and in the Start page's list; a mode chosen before stays chosen. The context and the RAM stay "auto" until you
  set them, each start reckoning them from its own file, and the settings an earlier version settled so are put back
  to auto once ([docs/app.md](docs/app.md), "Defaults from this PC").
- **What to do when the engine stops.** Where the engine's last words name a cause the app knows, the Start page says
  what to do before them: out of the GPU's memory ("VRAM for experts" at a figure 1 GB under what the experts took), the
  GPU lost to a driver's reset, a file that is not the model's or is damaged, RAM refused, no Vulkan GPU found; with
  **Open the log**. The Engine screen's log card has **Open the logs**. Where the app's last run ended without closing,
  the next start says so with **Open the log**, and the host's log writes your home folder as `~`
  ([docs/app.md](docs/app.md), "The Start page").
- **The look at this PC says what stops a start.** The RAM line is the RAM the next start locks (the setting, or this
  PC's figure for the file), not a fixed 24 GB; new lines say the GPU the engine finds through Vulkan and the CPU's
  AVX-512 or AVX2; on Linux the render node's rights, RLIMIT_MEMLOCK and the Vulkan loader; what other programs hold of
  the GPU is read through the engine, by Windows' counters' English names, so a Windows in another language says it too
  ([docs/app.md](docs/app.md), "Models").
- **An integrated GPU that holds every expert locks little RAM.** Its memory is the PC's RAM and the engine's budget of
  it is its size (not the part the BIOS sets aside, on Windows too); where it holds every expert a start locks only what
  the load needs beside them (2 GB of UD-IQ4_XS at 131,072 on a Radeon 890M with 96 GB, where 0.1.19 locked 8 and
  0.1.18 19), and "Measure this PC"'s report names that budget. Not yet run on such a PC ([docs/setup.md](docs/setup.md)).
- **Measure this PC says why.** A verdict above the numbers names the main limit on this PC's writing (the GPU itself,
  the CPU's experts, the drive's reads, or the GPU's memory overfull beside other programs') and one change where the
  numbers back one (other programs' VRAM, **VRAM for experts, at most**, **RAM for experts**); **Where the time goes**,
  folded under them and in the shared report, gives each run's token on the CPU's clock, where the experts' picks came
  from, the drive's rate, the VRAM other programs held, the matrix units and the kernels' shapes, all from what the same
  two runs print (no run added; `KEYHOLE_TIMES` stays off, as it cost a read 1.6 to 2.4%). Each result is kept beside the
  settings, and the card says what the last one gave and what changed since: a new driver or app version shows at once.
  The engine's load says why the matrix units are not taken on any card that does not offer them.
- **The Settings screen, easier to read.** The groups most used come first (MCP servers, Chat, Memory, Files and port,
  Replies, Window, Updates); Exact mode, Making room, Never waiting and the further switches are folded under
  **Advanced**, open while one of their settings is changed, and the filter finds settings there too. Group names are a
  step larger and brighter, a setting's name is in the text's colour and medium weight, and what it does shows its first
  sentence whole, the rest on **more** (by mouse or keyboard), where two lines were cut short before. A row that waits
  for the engine's next start has a **next start** tag, so the screen's head says it in one line; a changed row has a
  mark in the accent, its default and its own **reset**. Fields end at one edge with their units after them, numbers to
  the right, every field and switch has a visible focus ring, and the cards stand in two columns only where the screen
  is wide. No setting changed its meaning, default or rule. At the window's first size with the engine's panel open, the
  screen is 1,701 pixels tall where it was 2,198, with nothing under Advanced changed ([docs/app.md](docs/app.md),
  "Settings").
- **The app survives the drive.** A start that fails inside the app (the settings' file refused by an antivirus or a
  backup program, a full drive, the engine's log that cannot be opened) says the error's words on the Start page and
  frees the rig; before, the app's host ended, and the page said only that it was gone. A failure that nothing waits for
  is a line of `app.log`, and the app goes on. A download whose drive takes no more of it (full, gone in the middle, a
  FAT32 drive past 4 GB) ends with the drive's own code, its part kept for the next start; before, it ended the app and
  `keyhole-cli pull`. A conversation that cannot be saved is a note in it, once, and the turn ends as it would; before,
  the app stayed busy until it was closed, refusing every message, Stop and New conversation
  ([docs/app.md](docs/app.md), "The Start page", "Models", "A conversation").
- **Nothing lost to an unplugged drive or a damaged settings file.** A folder or a file the settings name that is not
  there when the app opens (the models' folder, the working folder, a LoRA adapter on a drive not plugged in) stays the
  setting, marked **not there** on the page, and nothing is downloaded, made or started in its place; before, it went
  back to its default, and the next downloads went to Keyhole's own drive. A settings file that is damaged, of a later
  version, or holds a value this version does not take is kept as it was beside it (`settings.json.bad`, or
  `settings.json.v3`) before anything is written over it, a later version's settings this version knows are read, and
  the Start page says so; before, every setting went back to its default and the file was written over at the next
  change. Every write of the settings is flushed to the drive before it takes the file's name ([docs/app.md](docs/app.md),
  "Settings").
- **One downloader a file.** The app and `keyhole-cli pull` downloading the same file wrote one part twice, and the next
  start deleted it after a message that promised to go on from it. A shard's part is now held by its downloader
  (`NAME.part.lock`, with its process id): the other is refused with that id, and so are its Cancel and Delete of the
  file ([docs/app.md](docs/app.md), "Models").
- **A damaged conversation is refused, not half opened.** A conversation's file that is not in the form the app writes
  is not opened, the app says so, and the file stays as it is; before, opening one answered with an internal error, or
  opened it and a message sent there was shown but never sent.
- **MCP servers, several at once.** The setting **MCP servers** is a card of its own on the Settings screen: each server
  switched on or off, starting at once and ending at once, its tools offered from the next message. They come from the
  app's own list (a server added by a form, or by the `{"mcpServers": {...}}` snippet pasted from its README; kept beside
  the settings, keys in variables and headers whose values the page never sees), Claude Code's servers for the working
  folder, and its own; `${VAR}` and `${VAR:-default}` are expanded as Claude Code expands them. A server may be a
  program or a server on the web, by streamable HTTP with its headers or by the older SSE; signing in (OAuth) is not
  offered. Each row says how the server stands (starting, ready with its tools, failed with why, ended), lists its
  tools, and starts it again. The servers' tools are offered as they are while together they fit a tenth of the context
  (24,000 to 100,000 characters), the smallest first; the rest through one search across servers
  (`mcp__keyhole__find_tools`, `describe_tool`, `call_tool`), which names each tool's server. A server that fails or is
  slow leaves the others and the message alone. The client speaks the protocol's revision 2026-07-28 to a server that
  answers `server/discover`, and the hello of 2024-11-05 to 2025-11-25 otherwise; a server's changed list is taken at
  once; a picture from a call reaches a model that sees pictures. A call is asked as before, and may now be allowed for
  that tool in this chat, or always (Settings, **MCP servers**, takes it back). **Open in Claude Code** and
  `KEYHOLE_MCP=a,b,c` give Claude Code the same servers, one `app/mcp.mjs serve` each ([docs/app.md](docs/app.md), "MCP
  servers"; [docs/limits.md](docs/limits.md), "MCP servers").
- **Other devices on the network, switched on where their address is, and at once.** The Engine screen's card **Use it
  from other programs** has the setting's switch, with a line of what it does, and the engine that runs takes it at
  once, the model loaded and the conversation's context kept (`POST /keyhole/lan` below): the card shows the address and
  the key as soon as it is on, and a new key counts at once too. The switch stays on the Settings screen
  ([docs/other-tools.md](docs/other-tools.md), "From another device on the network").
- **Other devices follow this PC's addresses, and not a VPN's.** While the switch is on, the app looks at this PC's
  network addresses every 3 seconds and gives the engine that runs the new ones as they change (another Wi-Fi, a new
  address from the router, a cable plugged in or out), with no start; before, other devices were shut out after such a
  change until the switch was turned off and on. They are let in on the addresses of a home or office network alone (a
  private address, of an adapter that is neither a VPN's nor a virtual machine's: not Hyper-V's or WSL's, VirtualBox's,
  VMware's, Docker's, WireGuard's, Tailscale's or OpenVPN's), where before every address of the PC was opened, a VPN's
  included, and with a VPN up the address shown could be the VPN's. Under the switch, the card says the addresses they
  are let in at, each with its adapter's name, and those left closed, with why ([docs/other-tools.md](docs/other-tools.md),
  "From another device on the network"). The Start page's card has **On another device** too, before a start: the
  address and the key the engine will have, with the word that other devices can use them once it runs.
- **Changed settings say what changed, and restart at once.** Where settings changed since the engine started, the line
  that says so names each, from what to what ("Drafts a pass: 3 → 5"), with **Restart now**, which starts the engine
  again with them and the same model and mode; before, it led to the Start page, which did not say what had changed.
- **Use it from other programs open, and on the Start page too.** The card is open until folded, and the Start page has
  it as well, for the engine it will start. The Start page's **Use own model** is folded until opened, unless a model of
  one's own was saved. A block of code with a scroll of its own (OpenCode's file) keeps its scroll while the screen is
  drawn again twice a second, and scrolling it holds the drawing, as scrolling the screen does; before, it jumped back
  to its top.
- **The live figures twice a second.** The side panel's and the Engine screen's graphs of the GPU's, the CPU's and the
  drives' loads, the engine's VRAM and RAM, and the speed of the reply being written now change every 0.5 s, Task
  Manager's fastest pace, where the graphs took a second and the memory 5 s; a graph still shows the last minute. The
  same counters as before, so the same numbers as Task Manager, read in place by the engine's own `watch` at below-normal
  priority: a quarter of a second of the CPU when it starts and about 1 ms a second after, where the `typeperf` and
  `tasklist` runs it replaces took 50 ms a second ([docs/app.md](docs/app.md), "The side panel"). On Linux the kernel's
  files, at the same pace.
- **The folded left bar works on every screen.** The top bar's fold, the places' signs, New chat and the button at the
  bar's foot work on the Engine, Models and Settings screens as in the chat; before, they did nothing there. Where a
  screen shows no engine's panel, the right bar's fold waits.
- **The Settings place's sign is a gear.** Its rays read as a sun in the folded bar.
- **Measure this PC says what it is doing.** Each run's line says whether the engine is loading the model or reading and
  writing, with the seconds that has taken; before, the second run said it read the tool's result while the model was
  still loading, and its words stood still until it ended. The measurement is the same.
- **No word of the drive's speed as a fault, and no Write anew.** The Engine screen shows the drive's rate at a load as a
  plain figure, no longer in red below 4 GB/s, and the Models screen's **Write anew** is gone (`bash refresh.sh WORD`
  still writes a word's files anew from a terminal: [docs/setup.md](docs/setup.md), step 4).
- **No note that the GPU has no memory it does not cache.** Every card without `VK_AMD_device_coherent_memory`, NVIDIA's
  among them, showed it on the Engine screen, and nothing could be done about it; the engine's log keeps its line.
- **The notice of a new release has no Download button.** A small line under it leads to the release's page, the one way
  in a folder that is not a release's; it goes while an update is under way or waits for its restart.
- **The tools do what was asked, and no more.** Each fix has a check that failed before it (`app/tests/host.mjs`,
  `skills.mjs`, `page.mjs`):
  - a skill of the working folder that is a link to a file outside its `.claude/skills` is passed over. The model loads
    a skill without asking, while a Read of that file is asked: a repository's skill linked to `~/.ssh/id_rsa` put the
    key before the model unasked. The person's own skills may still be links;
  - Edit, and Write's mode "append", leave a file that is not UTF-8 (Windows-1252, UTF-16) as it is and tell the model
    to ask. One Edit of one line of such a file turned every character of it that is not ASCII into `�`, with no undo;
  - the content of a refused Write is kept for a file of its name, in its own conversation, and for no other: it went
    into the next empty file made (an empty `__init__.py`);
  - a read outside the folder shows the file's whole path, and where a link on the way leads, and **Allow reading in
    ... for the session** names the folder whole; there is none for a folder too wide (the home folder, a drive,
    Windows', where programs keep their settings), and the question says why. A read of `~/.gitconfig` offered "Allow
    reading in NAME for the session", which freed the whole home folder;
  - a working folder where programs keep their settings (`%APPDATA%`, `%LOCALAPPDATA%` and Keyhole's own folder there,
    or one that holds them; `~/.config` and `~/.local/share` on Linux) is wide: each read and write there is asked;
  - Glob, the preview's probe of a page and Show's look for files named from a site's root take time in proportion to
    what they read. A pattern of 14 stars over a name of 44 characters, and the probe of a page of 1 MB of tags not
    closed, each take under a millisecond on the reference PC, where neither had ended after 20 s and either held the
    app, Stop included (`app/tests/host.mjs` checks each against a second). A pattern of Glob has 256 characters at most;
  - Read reads only a file that is one: a FIFO, a named pipe or a device held the app until something wrote to it.
- **A dev server's Stop ends it.** A server started from the preview pane outlived its **Stop** and the app's quit on
  Windows, with npm, and held its port, so the next start found the port taken: Git's bash handed `npm run dev` to a
  process of its own that the stop no longer found. It now runs as the model's commands run, and its Stop and the quit end
  it with all it started; the app ends only once they have.
- **Closing the window while Claude Code's terminal is open keeps the engine.** `Keyhole.exe` ended its host 30 s after
  its window closed, and the engine with it, though Claude Code still used it. It now waits for as long as that terminal
  is open, then the engine is stopped as at any close; Keyhole started again meanwhile says why it does not open
  ([docs/app.md](docs/app.md), "Claude Code").
- **Measure this PC's engine is asked to stop.** Its Stop, the window closed or a restart ended its engine in the middle
  of its GPU work, where an engine so ended had Windows reset the GPU 2 times in 4 ([docs/limits.md](docs/limits.md), "End
  an engine through its script"); it is now asked first, through its stop file, as the app's engine is. A host that is
  gone no longer leaves a measurement or a model file's make running on Linux, or the rig held until the next start
  notices: a watcher ends their engine and frees the rig.
- **The rig's lock knows a holder by when its process began.** A lock left by a process that ended without freeing it
  was kept for 12 minutes after a reboot when another process had its id; the lock's line now holds when its holder
  began, and a holder whose id another process has is taken for gone.
- **More checks on every change.** The host's, the tools' for Claude Code, Look's, the preview pane's and the page's
  checks run on GitHub's machines too, on Windows and Linux, each to its end whatever an earlier one did; the check of
  the window's link to its host makes no request outside the PC, and shows it.

### The engine (`engine/`)

- **Wrong inputs are said before the load, in words.** `serve` and `chat` read and check every flag before anything
  loads (`--vision` without a file, `--picture-tokens x`, `--shed many`, `--batch big`, `--head` with nothing after it...),
  the model file's settings and every tensor the load reads in a packing it reads (`engine/src/qwen4/shape.rs`), its
  tokenizer's pre-tokenizer and the chat format's special tokens, the warm-up trace against the model, and the vision
  file's header: each ends the start in under 0.2 s with the file or flag named, where some ended after 11 to 12 s of
  loading and others in a panic ("index out of bounds", "the warm-up trace is from another model"). `engine inspect`
  makes the same checks, with `--warm FILE` and serve's flags. The VRAM that cannot hold a context's keys is an error,
  not a panic.
- **A lost GPU is one line.** Where the driver resets the GPU while the engine runs, the engine ends with `error: the GPU
  stopped answering (ERROR_DEVICE_LOST) while ...: the driver reset it. Start the engine again`, where it ended on a
  panic's "reading an event: ERROR_DEVICE_LOST".
- **`keyhole-engine gpu`** also says the CPU kernels' path (`simd`: `avx512`, `avx2` or `scalar`), and where no GPU can
  be had prints `{"error": ..., "simd": ...}` with status 1. **`keyhole-engine watch --users`**: every process's
  dedicated VRAM, one JSON line, by Windows' counters' English names.
- **`POST /keyhole/lan`**, from this PC's own programs alone: `{"key": KEY, "at": [ADDRESS, ...]}` lets the network's
  other devices in with KEY on each ADDRESS of this PC at the engine's port, and on no other, while it runs; sent again
  with other addresses, it closes those no longer named and opens the new ones; without `"at"`, the addresses stay; a
  KEY of "" shuts them out again and closes what was opened for them (`engine/src/server/door.rs`). Its answer names the
  addresses they are let in on and those that could not be opened, with why. The log says neither the key nor an address.
- **`KEYHOLE_LAN_AT`**: with `KEYHOLE_LAN_KEY`, the addresses of this PC (separated by commas) that other devices are let
  in on; a connection to another address of the PC is closed unread. The app sets it to the addresses of the home or
  office network; unset, every address of the PC, as before ([docs/setup.md](docs/setup.md)).
- **`keyhole-engine watch PID [EVERY_MS]`**: what a process puts on the PC and holds of it (the GPU's load by it, the
  CPU's, the drives' reads, its working set, its VRAM and the card's), a line of JSON every 500 ms, from Windows'
  performance counters, until the process ends or the command's input closes (`engine/src/cli/watch.rs`). A reply being
  written is said in the log twice a second (`now ID: written N in T s`, its seconds to the hundredth). Nothing a model
  computes changes.
- **`kbench` on Linux.** The five benchmarks that find a card's fastest kernel shapes, `kbench card`, `mma wide`,
  `kqwide`, `reads` and `writes`, build and run on Linux as on Windows; the others stay Windows' only. Built for Linux,
  not yet run there on a GPU.
- **A long prompt's products on NVIDIA's matrix units, by default**, with the arithmetic of AMD's, so that every output
  has their bits: int8 by int8 products of 16 × 16 × 32 in subgroups of 32, which every NVIDIA driver lists
  (`engine/src/mma.rs`, `mma::Units`). They are taken at the load only once one product of every kind has given every
  output the CPU's bits (`engine/src/mma/check.rs`, 17 ms on an RTX 3070 Laptop GPU); on any other bits they stay off and
  the load says why. On that laptop a text of 8,192 tokens read at 549.53 and 550.67 tok/s with them for 391.90 without, and on
  an RTX 3090 at 1,302.31 and 1,314.45 for 687.60, every read the same numbers where the same experts are in VRAM, and the two
  cards' bits the same as each other's. A run's products take them from 512 positions on, the
  experts by expert (UD-IQ4_XS's too) in pieces from 1,024 on (`KEYHOLE_MMA_MANY_FROM`); `KEYHOLE_MMA=0` keeps them off,
  `KEYHOLE_MMA_SHAPE` and `KEYHOLE_MMA_MANY` give their workgroups' shapes. The first load after the update compiles their
  kernels once, some 12 s more on the laptop. AMD's kernels are the same to the word, and every gate prints its hash.
  `kbench mma exact` holds every kind of the units' kernel against the CPU's arithmetic bit for bit; `kbench mma read`,
  `shapes` and `parts` time them against a read's kernels and by their parts ([results/cards.md](results/cards.md#a-long-pieces-products-on-nvidias-matrix-units-the-same-arithmetic-in-products-of-16-x-16-x-32-2026-12-18),
  "A long piece's products on NVIDIA's matrix units").
- **A call whose arguments are not a JSON object is rendered, not refused.** A call the reply's limit cut, sent back as it
  was written, or arguments a client keeps as `""`, render as a call with no parameters, as both models' templates
  render `""`. After an engine's start, or once another conversation had taken the context, such a call had every later
  request of its conversation refused with 400 (`engine/src/qwen/template.rs`; [results/clients.md](results/clients.md#requests-the-server-should-not-hold-whole-calls-and-pictures-sent-back-oddly-and-a-reply-that-fails-2026-12-18),
  "Requests the server should not hold whole").
- **What a request makes the engine hold is bounded.** A body grows as it comes, where room for all a head announced was
  made at once: six connections that announced 500 MB each and sent 1 MB took 2,867 MB of RAM, and take 4 MB. The
  bodies held at once (being read, waiting, with the model) may come to 1 GiB, and eight are read at once; a request
  past either gets 503 and may be sent again. A body of more JSON values than eight for each of the context's tokens is
  refused as the parser reaches the bound (16 million zeros in an ignored member took 944 MB), and a conversation of
  more text than a prompt of the context could hold is refused before it is tokenized, in the words on which Claude
  Code shortens a conversation. Tokenizing holds no piece of a text as a string of its own: a count of 10 MB of digits
  takes 200 MB where it took 810 (`engine/src/server/http.rs`, `json.rs`, `tokenizer.rs`).
- **An error of the engine in the middle of a reply ends it in the API's words**: a stream with an error event and its end
  (`data: {"error": ...}` and `data: [DONE]` in OpenAI's API, `event: error` in Anthropic's), a reply that does not
  stream with a 500, and the context is read whole at the next request. Before, a stream stopped in the middle and a
  request that did not stream got no answer.
- **Calls' ids differ from one start of the engine to the next** (`call_3f9a1c2b_1_0`, `toolu_3f9a1c2b_1_0`): they
  began again at `toolu_1_0`, and a conversation that went on after a start held two calls of one id.
- **A picture sent several times in one request is decoded and encoded once**: four copies of a picture of 1,600 x 1,200
  took 3.25 s where they took 4.65. A picture with a side of 0, which the decoder off Windows could give, is one that
  could not be read, where it made the engine ask for 2^64 bytes.
- **The log has a line for every refused request of chat completions and of counts** (kinds and counts, no text), and
  plainer words for a vision file or a drafting head given as the model; `engine inspect` on a file it cannot read no
  longer heads its lines with "(,  GB)".

## 0.1.19 (2026-12-18)

For Windows and Linux.

### The engine (`engine/`)

- **Other devices on the network, with a key.** With `KEYHOLE_LAN_KEY` set, `engine serve` also answers programs on the
  network's other devices that send that key as their API key; the others get 401. Off unless set, and this PC's programs
  need no key, as before ([docs/other-tools.md](docs/other-tools.md), "From another device on the network";
  [SECURITY.md](SECURITY.md)).
- **A streamed reply of OpenAI's API says that it is alive** every few seconds while a long prompt is read (a comment,
  which clients skip), as Anthropic's did already: a proxy or forwarder between ended connections that said nothing for a
  minute.
- **Writing is faster with unsloth's files, the text the same.** The kernels of the experts in VRAM now come in the shape a card
  computes fastest for each packing: on the RX 7900 GRE UD-IQ4_XS writes 228.6 tokens a second for 224.0, UD-Q5_K_M 202.0 for
  197.2 and UD-Q4_K_M 253.9 for 250.2 ([results/writing.md](results/writing.md#by-card-and-packing-each-input-read-once-for-several-rows-2026-12-17), "By card and packing"). On an RTX 3090
  gate and up of a layer's eight experts take 18.4 µs for 27.0, and down 12.0 for 16.4.
- **An NVIDIA card is no longer filled past what it holds.** Windows' driver there gives each program a budget that leaves out
  about half of what the others hold: on an RTX 3090 the engine asked for 1.1 GB too much, and reads fell to 189 tokens a second
  for 451. The engine counts the other programs' memory itself now ([docs/setup.md](docs/setup.md)).
- **Writing is faster again on AMD's cards, the text the same.** A written token's own kernels (the fixed products, the mixers'
  up step, the shared expert, the attention) take the shapes measured fastest on the RX 7900 GRE over unsloth's six files: 1,500
  tokens of UD-IQ4_XS at 236.1 tokens a second for 221.9, UD-Q4_K_M at 275.1 for 254.2 ([results/writing.md](results/writing.md#a-written-tokens-kernels-in-shapes-of-their-own-2026-12-18),
  "A written token's kernels in shapes of their own"). `KEYHOLE_STEP_SHAPES=0`: as built.
- **Short reads are faster on AMD's cards.** A read's products and its experts by expert compute several rows from each fetch of
  their input: after a reply, a tool's result of 180 tokens was read in 218 ms for 284, one of 330 in 350 for 431; longer ones as
  before ([results/reading.md](results/reading.md#a-reads-kernels-with-several-rows-from-each-fetch-2026-12-17), "A read's kernels with several rows from each fetch"). `KEYHOLE_READ_SHAPES=0`:
  as built.
- **NVIDIA's cards take their own kernels.** The shapes measured fastest on an RTX 3090 for a written token's kernels and a read's,
  with the card's subgroup operations on (`KEYHOLE_SUBGROUPS=0`: off). There 1,500 tokens were written at 245.5 and 249.2 tokens
  a second for 174.5 and 155.6, a text in pieces of 300 read at 887 for 494 and 8,192 tokens at 1,140 for 433, the text the same
  as on the RX 7900 GRE ([results/cards.md](results/cards.md#an-rtx-3090)).
- **A card's own shapes, measured on it.** `kbench writes MODEL HEAD` and `kbench reads MODEL` time every shape of those kernels
  on the model's own matrices, each checked for the bits as built, and print the set that is fastest on that card, for
  `KEYHOLE_STEP_SHAPES` and `KEYHOLE_READ_SHAPES`. `kbench watch` says, twice a second beside a run, how much of the card's memory
  the engine and all other programs hold, and how busy they keep it.

### The app (`app/`)

- The setting **Other devices on the network** (off) makes the key; the Engine screen's "Use it from other programs" then has
  each program's settings for another device, with this PC's address and the key. `keyhole-cli serve NAME --lan` does the
  same without the window.
- **Linux: an integrated GPU's memory is read right.** The kernel names only the part of RAM the BIOS set aside for it, so a
  Radeon 890M in a PC with 96 GB counted as a card with 1 GB: too much RAM was locked and the context stayed at 32,768. The app asks
  the engine now, and Automatic means 8 GB and 131,072 tokens there.

## 0.1.18 (2026-12-17, a preview for Linux)

A pre-release with a file for Linux alone. On Windows 0.1.17 stays the latest; the changes below that are Windows' too
come with its next release.

### The engine (`engine/`)

- **A checkpoint stays where prompts part.** A program that sends one long start with many endings (a template's rules,
  then a case) had the start read again with every request. From the third such request on the read goes on from where
  they part: twelve requests with 1,445 tokens in common took 22.8 and 23.6 s for 30.4 and 31.5 on the reference PC, the
  replies the same ([results/long-context.md](results/long-context.md#conversations-parked-in-ram-keyhole_parkn-off-in-the-engine-alone)). Contributed by Kyszi (pull request #16). Off Windows a
  conversation is also parked on the CPU pool's threads, and `KEYHOLE_POOL_PIN=1` takes Linux's numbering of a core's
  two threads.

### The app (`app/`)

- **An update leaves the models' folder as it is**, the release's note in it too. The folder may be a link to another
  drive, where no file can be moved to: the update failed there and was undone.

### Linux, a preview ([docs/linux-app.md](docs/linux-app.md))

The port was contributed by Sharkjpg and edfriedman1996 (pull request #16).

- **The engine on Linux**, with its server and `keyhole-cli`. The store's memory is mmap and mlock there, its reads are
  O_DIRECT where the file system takes it, a stop is SIGINT or SIGTERM asked the same way Ctrl+C asks, and a CPU adapter
  is never taken for a GPU (`docs/setup.md`, "Linux"). Run on an RX 9070 XT and a Radeon 890M
  ([results/cards.md](results/cards.md#linux-on-the-rx-9070-xt-the-gates-pictures-and-the-app)).
- **Pictures on Linux.** Off Windows a picture is decoded by the `image` crate (PNG, JPEG, GIF, WebP, BMP; TIFF, which
  Windows' decoder reads, is refused by name). PNG, GIF, BMP and lossless WebP give the file's pixels as Windows' decoder
  does; a JPEG's may differ from it by a few values, and the model's words about it with them.
- **The app on Linux**: its own window on WebKitGTK 4.1 (`app/native`, built as `Keyhole`), the host's Windows-only parts
  given Linux counterparts (this PC's figures from `/sys` and `/proc`, `app/pc-linux.mjs`; the folder chooser by zenity or
  kdialog; the terminal for Claude Code), settings and conversations under `$XDG_DATA_HOME`, and a release as a `.tar.gz`
  folder with its own Node.js (`node app/release/pack-linux.mjs`, `install-desktop.sh` for the desktop's menu). Its
  limits: `docs/linux-app.md`, "Known limits".
- **The update in one click on Linux too**: a later release is offered on the Start page, downloaded, checked by its
  SHA-256 and put in place in the same folder at the restart, as on Windows. The app there asks for the newest
  releases, pre-releases too, and takes the latest that has a file for Linux ([docs/app.md](docs/app.md#updates)).
- **The window shows what the app says at once.** WebKitGTK 2.52 gave the page the end of an event only once the next one
  came, and not at all where none followed: an update stayed at "Unpacking" after it was ready. Of an event of 1,000
  bytes the first 123 came at once and the others 0.4 s later, with the next. The host sends a blank line 15 ms after
  its events there, and the page has each event whole within 20 ms.

## 0.1.17 (2026-12-17)

### The engine (`engine/`)

- **`GET /health`, and the model list, answered while a reply is written.** The server took one connection at a time, so a
  program that only asked which model is served waited for the reply's end. Each connection is now read on a thread of its
  own (`server/door.rs`): asked every 100 ms during a read of 12,307 tokens and a reply of 600, both addresses gave 188
  answers, the slowest after 2.2 ms. `/health` says 503 and `{"status":"loading"}` while the model loads, then 200 and
  `{"status":"ok","busy":false}` (`true` while a request is with the model). A request whose client went away while it
  waited is dropped: before, one that did not stream took the context from the conversation that held it.
- **Side requests in twos go on from what they share.** Where a program sends two requests of side conversations in a row
  between its main one's (VS Code's Copilot does), the next side request was read whole: the conversation put back for it
  was the one that had nothing to go on from at that place. The one the prompt goes on from the furthest is put back now:
  2.2 s for 5.3 a request of 6,100 tokens on the reference PC, the same replies
  ([results/long-context.md](results/long-context.md#conversations-parked-in-ram-keyhole_parkn-off-in-the-engine-alone)).
- **A picture is encoded in six tenths of the time.** A screenshot (1,008 tokens) takes 0.48 s for 0.81 on the reference
  PC, one at no cap (2,040 tokens) 1.32 s for 2.18, a small one (64 tokens) 0.06 s for 0.07, and the rows are the same
  bytes. The vision encoder's products waited for memory twelve times a block where twice does; its attention made every
  thread load the same key from workgroup memory, and reads it once a wave now; the resize before it runs on several
  threads ([docs/qwen4-vision.md](docs/qwen4-vision.md#16-the-encoders-kernels-a-second-pass-2026-12-17)).
  `KEYHOLE_VISION_TILES=1` gives the attention as it was, to compare on another card.

### The app (`app/`)

- **`keyhole-cli`, Keyhole without its window**: `keyhole-cli list` names the model files and says which are here (`--json`
  for a program), `keyhole-cli pull NAME` downloads one with its drafting head and vision file, and `keyhole-cli serve NAME`
  serves it to other programs with the app's settings, for a terminal or a program that starts the engine itself. It needs
  no Git ([docs/other-tools.md](docs/other-tools.md)).
- **A start no longer waits up to 12 minutes for a holder that is gone.** After a crash of the PC, or an app ended together
  with everything it had started, the lock that keeps one engine running at a time stayed. It names its process now, and
  the next start clears it once that process has been gone for 10 s.
- **The Engine page counts every request, whatever program sent it.** The engine's log names a request through
  OpenAI's API (VS Code, OpenCode and most other programs) `chatcmpl-N`, and the app looked for Anthropic's `msg_N`
  alone: with such a program the session's writing and reading speeds, each request's graph and the context held stayed
  empty. A request whose client went away (a stop) counts now too.

### The records

- **Other PCs** ([docs/benchmarks.md](docs/benchmarks.md)): the first, an RX 9070 XT with a Ryzen 7 9800X3D, measured
  with Measure this PC on 0.1.16 (issue #14): UD-IQ4_XS's code reply written at 309.3 tok/s where the reference PC
  writes 252.61, the code prompt read at 1,312.0 tok/s (951.2), a tool's result at 1,026.9 (832.06).
- **What a longer context costs, filled or not** ([docs/modes.md](docs/modes.md), "Context: how much it holds, and what
  that costs"): a recorded coding session on UD-IQ4_XS, from 80,000 tokens on, wrote 189 tok/s with a context of 524,288
  and 200 with 262,144. The shortest context that holds the work is the fastest one.

## 0.1.16 (2026-12-16)

### The engine (`engine/`)

- **Every request drawn at the model's own sampling, whatever a program asks** (`KEYHOLE_SAMPLING=model`; the engine
  alone keeps a request's own, `request`). VS Code's Copilot asks for nearly the most likely token at every step, and a
  thinking model decoded so repeats itself without end, as its makers warn: in a session of VS Code's agent on
  Qwen4-35B-A3B the model wrote the same call 42 times, until it was stopped. The log says what a request asked for
  where it differs ([docs/other-tools.md](docs/other-tools.md)).

### The app (`app/`)

- **The app and `chat.sh` set `KEYHOLE_SAMPLING=model`** for every start, and "Further switches" take it (`request`: a
  program's own sampling).

- **Measure this PC**, on the Engine page: the README's own measurement of a Qwen4-35B-A3B file on your PC in one click
  (the code prompt's reply of 3,000 tokens, the prompt read, a tool's result read 300 tokens at a time; about a minute),
  each number beside the reference PC's, and a report to share: **Share on GitHub** opens a new issue under the
  benchmark template with it filled in, for you to read and send; **Copy the report**; **Save** as a file. It holds your
  PC's parts and the numbers, no folder or name of yours. From a terminal: `node app/bench.mjs`. The release carries
  its two prompts (`engine/fixtures/qwen-code-prompt.bin`, `qwen4-35b-wiki-1200.bin`).

### The records

- **llama.cpp's newest build, b13358, against Keyhole 0.1.15** on the same PC, files and prompt, the same day
  ([results/vs-llamacpp.md](results/vs-llamacpp.md#llamacpp-b13358-2026-12-16), "llama.cpp b13358"): it writes 20.8% faster than b12977 on
  UD-IQ4_XS (54.98 tok/s), Keyhole 4.6 to 6.0 times as fast on the four files, 7.3 times on a 100,000-token read, 9.7
  and 5.5 times on Flash-Next; its own drafting (MTP, DFlash) wrote slower than without. The README's table and
  [docs/benchmarks.md](docs/benchmarks.md) carry it, Flash-Next's rows with Keyhole's numbers of that day.
- **SoloSpec** (the model as its own block drafter) priced for this engine and not built
  ([docs/negative-results.md](docs/negative-results.md)).

## 0.1.15 (2026-12-16)

### The engine (`engine/`)

- **The drafting head's list with the tokens the context holds** (`KEYHOLE_HEAD_SEEN=N`, off unless set). Beside its
  list of the vocabulary's first tokens (`KEYHOLE_HEAD_LIST`), the head drafts from each token the context comes to
  hold, up to N of them. A reply's rarer tokens are mostly ones its context already holds: of the code reply's 2,309
  kept drafts the list of 65,536 cannot make 32, and 12 with the context's tokens. With `KEYHOLE_HEAD_LIST=32768
  KEYHOLE_HEAD_SEEN=4096`, one text written again: the code reply at 248.7 and 249.8 tok/s for 242.8 to 246.2, a
  conversation of 12,693 written tokens at 215.4 and 214.3 for 210.3 to 212.9, a long session from its 60,000th token
  on at 179.9 to 181.3 for 175.8 to 176.8. The same text: the model checks every draft
  ([results/drafting.md](results/drafting.md#the-drafting-heads-list-with-the-tokens-the-context-holds-keyhole_head_seen-2026-12-15-off-unless-set), "The drafting head's list with the tokens the context holds").
  `chat.sh` and the app set those two for the exact words of the files in 4 to 6 bits; `KEYHOLE_HEAD_SEEN=0` keeps
  the list of 65,536 alone, as before. The engine alone has the switch off.
- **Where a picture's encode goes** (`KEYHOLE_VISION_PROFILE=1`, a measurement): `engine vision` prints each kind of
  kernel's time on the GPU's clock. A screenshot of 1,008 tokens on Qwen4-35B-A3B's vision file takes 0.77 s, of it
  the attention 0.32 and the four products 0.39 ([docs/qwen4-vision.md](docs/qwen4-vision.md), section 15). The rows
  are the same bytes.
- **The server's account of a reply** says how many of the context's tokens the head's list holds, where it takes them.
- **`GET /v1/models` gives the context's length under the names other servers give it**: `context_length`,
  `context_window` and `max_model_len`, beside `keyhole.context`. A client that finds none of them assumes a window of
  its own: VS Code's LLM Gateway did, and could not tell how long the context was.
- **Parking past a context of 131,072**: with the old keys in RAM (`KEYHOLE_KVRAM`) a conversation is parked with
  the VRAM cache's slots and the RAM pools' blocks it holds, and taken back to the same places. Two conversations
  interleaved at 262,144: 29.0 s for 114.5; with the long one past a small cache, 31.0 s for 101.4. The same bits
  (`KEYHOLE_PARK_PROBE`, KL 0, before and past the cache).
- **Parking no longer keeps 128 MB of RAM at every switch**: a park and a take back each made a staging buffer of 64 MB
  that was never freed; the two are made once.
- **The engine says where other programs reach it** when it begins to serve (`other programs: ...`), and points to
  [docs/other-tools.md](docs/other-tools.md): the settings of VS Code's gateway, Cline, Continue, Aider, OpenCode and
  Claude Code, and why the engine wants one conversation at a time.

### The app (`app/`)

- **Use it from other programs**, on the Engine screen while an engine runs (folded): the addresses of its two APIs,
  the model's id and context, and each of those programs' settings filled in, ready to copy.
- **OpenCode set up in one click**: **Set up OpenCode** on that card, or `node app/opencode.mjs [URL]` for an engine
  started from a terminal, adds a provider named `keyhole` to OpenCode's own settings file (the engine's address, model,
  context and whether it sees pictures) and makes its model OpenCode's; the file as it was is kept beside it, and
  **Undo** (`--undo`) takes out what was added. It writes the form OpenCode 1 reads and OpenCode 2 reads too, and leaves
  a file with comments as it is, showing the lines to add by hand ([docs/other-tools.md](docs/other-tools.md)). No
  other program's settings are written.
- **The Engine screen and the side bar hold still while you use them**: while the engine works they were drawn again
  several times a second, which took away the text you selected and pulled against the mouse wheel. Now a drawing waits
  while you scroll them, hold the mouse down in them or have text selected there, and what is newest is drawn once you
  let go (`app/web/ui/hold.js`).
- **Conversations parked by default** (`KEYHOLE_PARK=2`, set by the app's table and `chat.sh` for the exact modes
  where nothing is shed): programs that send requests of their own between a conversation's turns no longer make the
  engine read it again. VS Code's Copilot through its gateway sent one between every two, and the engine read 22,000
  to 44,000 tokens again each time; two conversations interleaved so took 30.9 s for 118.4 at a context of 65,536 and
  29.0 s for 114.5 at 262,144 ([results/long-context.md](results/long-context.md#conversations-parked-in-ram-keyhole_parkn-off-in-the-engine-alone)). Same bits. "Further switches" take `KEYHOLE_PARK`
  (`0`: none).
- **The launch table sets the head's list with the context's tokens** for the exact words of Qwen4-35B-A3B's files
  in 4 to 6 bits (above), and "Further switches" take `KEYHOLE_HEAD_SEEN` (`0`: the list as before).

### The records

- Release 0.1.15's engine measured as the app starts each file, against 0.1.14's in the same sitting, with every
  gate's hash ([results/archive/vs-llamacpp-history.md](results/archive/vs-llamacpp-history.md#keyhole-0115-the-releases-engine-2026-12-16), "Keyhole 0.1.15"); the README's table and
  [docs/benchmarks.md](docs/benchmarks.md) carry its numbers.
- Runs of every length made ahead, a chain of fewer draft steps after a short run, and the head's list cut to its
  first 16,384 tokens, each measured on release 0.1.14's engine and not kept
  ([docs/negative-results.md](docs/negative-results.md)). `lab/headlist.py` counts the drafts a list of the head's
  cannot make; `lab/adltuning.py` reads what the driver's tuning page allows on the reference PC's card and what is
  set (nothing is set: every number in the records is at the card's defaults).

## 0.1.14 (2026-12-15)

### The engine (`engine/`)

- **NVIDIA's cards: the VRAM experts' kernels with fewer threads a row.** For unsloth's files (their K-quant and
  IQ4_XS experts), gate and up take 4 threads a row and down 16, in place of 32, every row's sums halved in
  workgroup memory as before: the same bits. On an RTX 3070 Laptop GPU, UD-IQ4_XS, a layer's 8 picks: gate and up
  87.6 to 47.6 us, down 40.5 to 30.1, both 128.4 to 77.9 (`kbench kqstep`, the load's choice;
  [results/writing.md](results/writing.md#on-an-nvidia-card-fewer-threads-a-row), "On an NVIDIA card: fewer threads a row"). AMD's cards keep the
  kernels as built, where the fewer threads are slower (the RX 7900 GRE: 46.2 us for 27.3, 13.4 for 12.4).
  `KEYHOLE_KQ_SHAPE=0` keeps them as built on every card, `=1` takes the fewer threads on every card; with `=1` the
  K-quant files' gates print their hashes on the RX 7900 GRE. What it gives the writing on a desktop NVIDIA card is
  not measured: at most some 14% by the RTX 4070's record, whose VRAM experts' kernels took 2.88 of its 9.55 ms a
  token ([results/archive/cards-history.md](results/archive/cards-history.md#the-engine-on-an-nvidia-card-an-rtx-4070-with-a-ryzen-7-9800x3d)), nothing where the processor holds the writing back.
- **A context too long for VRAM says so.** Where the context's keys and values alone outgrow what VRAM has beside
  the model's other parts, the load ends saying what they take, what VRAM has for them (its budget less the other
  parts and the 0.5 GB kept spare) and the longest context whose keys fit, where it said "no room for the experts
  and the keys".
- **Resizable BAR off.** Where the processor writes only a window of VRAM (256 MB on most cards without Resizable
  BAR), the shared buffers are made in VRAM alone and the experts' moves copied there, as with `KEYHOLE_BAR=0`, and
  the load says so: made in that window, which they outgrow, they found no room. A driver that refuses the VRAM the
  processor writes at the first buffer gets the same.
- **VRAM's budget from VRAM's own heap**, where a driver lists the VRAM the processor writes as a heap of its own;
  the mapped buffers come from the largest heap that fits. `kbench mem` lists each heap with its size, budget, use
  and memory types, and how much of VRAM the processor writes.

### The app (`app/`)

- **The auto context of Qwen4-35B-A3B on an 8 GB card: 49,152** (it was 65,536). Its full keys and values now also
  fit what the driver's budget leaves beside the model's other parts: 4.61 GB with the drafting head, the engine's
  0.5 GB spare, and a budget of 88.5% of the card (an RTX 3070 Laptop GPU's 7.60 GB of 8.59). On that laptop the
  load at 131,072 ended for want of room and 49,152 loaded with 1,915 experts in VRAM. 10 to 16 GB cards, and a card
  not read, get what they got; Flash-Next's is as it was. A context saved before is kept
  ([docs/app.md](docs/app.md), "Defaults from this PC").
- **RAM for experts up to all of the PC's RAM but 4 GB**, where the setting and the figure the app reckons stopped
  at 28 GB, a 32 GB PC's most: 44 on a 48 GB PC, 60 on a 64 GB one. Qwen4-35B-A3B's 8-bit file on a 16 GB card needs
  32 GB to hold every expert at 131,072; a 48 GB PC now gives it that, where the rest was read from the drive. The
  figure the app reckons still leaves Windows and the other programs 12 GB, and is no more than the file needs.
- **`KEYHOLE_KQ_SHAPE` among the Further switches**, to compare the VRAM experts' kernels as built with the fewer
  threads on one card. [CONTRIBUTING.md](CONTRIBUTING.md), "Runs on other hardware", says what a run on another card
  is worth sending and how.

## 0.1.13 (2026-12-14)

### The engine (`engine/`)

- **A LoRA adapter on unsloth's UD-IQ4_XS and UD-Q5_K_M.** These files hold the attention's 30 `attn_qkv_gate` tensors
  in Q5_K and Q6_K, which the merge had no packing to round back into, so an adapter that names them stopped the
  engine at the load. Such a tensor is now taken in Q8_0: each row as ggml decodes it, the adapter added, then packed
  as Q8_0, and computed as the files that hold it in Q8_0 compute it; 283 and 183 MB more of VRAM. An adapter of ranks
  32 to 64 for 250 tensors loads and writes on both files.

- **Other people's files of the same models** ([docs/custom-models.md](docs/custom-models.md)): `--ple FILE` gives the
  n-gram table (`per_layer_token_embd`) from a file of its own, for the fine-tunes whose files leave it out (a table
  alone, unsloth's `engram/*.gguf_file`, or the second file of unsloth's split files); a file without the table stops
  before the load and says which files hold one. Fixed weights of packings with no product where they are (a merged
  LoRA's F16 tensors, a Q4_K_M file's K-quant mixers) are repacked in Q8_0 as they load, and the load says which.
  `--mtp default|off|FILE` and `--no-mtp` choose the drafting head, one that does not fit said and left out.
  `engine inspect` says all of it from the headers before a start. `serve --name`; `/v1/models` names a split model
  without its `-00001-of-0000N` and says its files. Without the flags a load is the same to the bit: UD-IQ4_XS's run
  followed the base's at KL 0.00e0, and with `--ple` naming its second file as closely as the base's own second run
  (KL 4.41e-13 both). The Fable-5 distill's Q4_K_M, with that file as its table, writes the same 512 tokens with the
  stock head and without it, 73.17 and 56.04 tok/s on an RX 9070 XT ([results/files.md](results/files.md#other-peoples-model-files---ple-repacking---mtp)).

- **OpenUncensored's 8-bit file starts** (`qwen4-35b-unc-q8`, and the app's start of that file). It holds its mixers,
  `ssm_beta_alpha` and the n-gram layer's convolution in BF16, and the load stopped at the first of them: the start
  never ran. The 151 mixer and `ssm_beta_alpha` tensors now load repacked in Q8_0, as a fine-tune's do (above), and the
  convolution is widened to f32, each weight exactly its BF16 value. 200 tokens after the code prompt: 134.41 tok/s,
  the stock head keeping 136 of 153 drafts ([results/archive/files-history.md](results/archive/files-history.md#on-the-reference-pc-2026-12-14), "On the reference
  PC"). The layers a load repacks for can no longer wrap or outrun the file's tensors on a header that states a wrong
  count of blocks.

### The app (`app/`)

- **The model can look at the page it builds: the tool Look.** It gives the model a page as pictures, with what went
  wrong as the page loaded (what its scripts threw, the files it could not load, the sites the network kept it from):
  a page of the working folder, or of a server on this PC, at a desktop's, a tablet's or a phone's width, from its top
  or from an element, up to 4 screens a call. The page is loaded in a browser of the app's own without a window (this
  PC's Edge or Chrome), under the preview's sandbox and its **Network** switch; a page of the folder and of the
  folder's own server is looked at without a question, another server of this PC is asked about, and the web is not
  looked at. In one recorded session without it, 32 of 73 replies went into looking at the page through a
  browser for the command line: running its commands, then reading the pictures they took. A call took 0.9 s with the browser's start and 0.65 s after it
  (`node app/tests/look.mjs`). Offered where the model sees pictures.
- **Read and WebFetch give more a call on a fast engine with a long context.** Their sizes (400 lines or 16,000
  characters of a file, 6,000 characters of a page) were set for an engine that reads 100 tokens a second into 32,768
  tokens of context; in one recorded session the model read the first 6,000 characters of each of five pages of 24,000
  to 99,000 and went on without the rest. Now a call gives up to five times as much, as the context is longer and as
  the engine has read faster in the session: 1,800 lines and 27,000 characters at 262,144 tokens of context and 1,200
  tokens a second; the same as before with Flash-Next. The other tools' sizes are as they were.
- **Write takes a file over a scaffold's.** A create over a file that exists is refused and asked about, so that a
  file from before is not overwritten blindly; in one recorded session that refused the three files a scaffold's
  command had just made, and the model sent each one's content again. Now a file made since the conversation's first
  message, and one the model has read in the conversation, are written anew at once, as its own files are. A replace
  by name of the model's own file is done at once however short, and where a replace by name is asked about (a file
  from before, by less than half of it), the answer names the replace to confirm, not an append.
- **A conversation's pictures are files beside it.** A conversation's file held every picture twice as base64 (in
  what the engine is sent and in what the page shows) and was written whole at every step of a turn: a session's 31
  pictures of a page made it 22.6 MB. Now each picture is a file in `ID.pictures` beside the conversation, written
  once, and the conversation's file holds its name: 13 KB for such a conversation, written in 0.8 ms for 20
  (`node app/tests/host.mjs` prints it). A conversation kept before opens as it is and is kept so from its next save.
- Calls of one reply that only read and are not asked about run together: several pages fetched in one reply take as
  long as the slowest one, not as their sum. Grep gives up to 10 lines around each match where the model asks for them
  (`context`), as grep does, so that it need not Read around every match.
- **A command of the model's can no longer end Keyhole itself.** The app's host is a node.exe, so `taskkill /F /IM node.exe`,
  meant for a site's server the model left running, ends Keyhole with it. In a session, the host, the engine's watcher
  and another program's node.exe ended in the same second as a call of the model's began: the window said its host
  was gone, and the rig stayed held. A command that ends programs by such a name (taskkill by image name, PowerShell's
  `Stop-Process -Name`, `pkill`, `killall`) is now never run, also where nothing is asked, and the model is told to end
  its server by its process id or to start it with `background` and end it with Stop.
- Look gives a picture file of the folder as Read gives it: a model asked it to see a `.png`.
- **The same task with these tools: 52 replies for 73, and none spent looking through a command.** The model called Look
  18 times unasked, no Write was refused, six of seven pages came whole, and the turn's time outside the engine fell
  from 163 s to 84 s ([results/archive/clients-history.md](results/archive/clients-history.md#the-same-task-with-those-tools-2026-12-14-later), "The same task with those tools"). Two calls of it failed,
  and both are changed: Look waits up to 10 s for the port of a server that a background job of the conversation
  started a moment ago, where a look in the same reply as the job was told that nothing answers; and Show and Look say
  where the folder has a file of the name asked for, where a model named `index.html`, which was in `dist/`, got "no
  such file" and ended without showing its page.
- **Show takes a server's address, as Look does.** A site of a build tool runs only through its server, and Show took a
  file alone: in three sessions that built such a site the model's own Show never left the finished site in the pane.
  In the third it had looked at `http://localhost:4321/` 20 times with Look, ended without showing it, and, asked to,
  showed the built file's text and wrote that the server's address was where to see it
  ([results/clients.md](results/clients.md#the-same-task-on-the-build-of-0113-and-show-by-a-servers-address-2026-12-14-afternoon), "The same task on the build of 0.1.13"). Now `url` puts the server's page
  in the pane, in the server's own tab, loaded again each time it is shown; the call's row in the chat opens it again.
  The folder's own server is shown unasked, another server of this PC is asked about by its port, and nothing is shown
  where nothing answers. In a session after it, told to start the site's server and show the site, the model called
  Show with the server's address, and the site was in the pane.
- A command that fails is told the folder it ran in: each one starts in the working folder, and in that session a
  model that had changed folder in one command failed twice in the next ones and then asked `pwd`.
- **Show tells the model what you will see wrong.** Of a page it shows, the model is now told what went wrong as the
  page loaded: a file it could not load, an error of its scripts, a site the preview's network kept it from. Told only
  "shown", it took a page for seen as it meant it.
- A page's errors in the preview's console name the lines of the page's own file: the script the preview puts before
  the page's own took 19 lines, by which every line of the page's inline scripts was told too high.
- On the Start page, a LoRA adapter's file no longer runs over the boxes beside the settings: its path takes what the
  column leaves, cut short at its start.
- **A built site in the preview.** A page a build tool made (Astro's or Vite's `dist/index.html`) names its files from
  its site's root (`/_astro/site.css`), which the preview's server has not: it showed without its styles and pictures
  and nothing said why. Now the pane's bar of servers opens by itself with the reason and the offer to start the
  project's dev server, as for a build tool's source; the tool Show tells the model that the page is shown without those
  files, and its description says to leave a build tool's dev server running.
- **Fixed: a file the model meant to replace was never written.** A replace by less than half of a file's size is asked
  about once, and the same call again confirms it; where a call for another file ran between the two (a reply's calls run
  one after another), the same replace was refused again each time. It is taken now.

## 0.1.12 (2026-12-14)

### The engine (`engine/`)

- **A session's reads after its replies are shorter**, on the files whose experts VRAM and RAM hold (Qwen4-35B-A3B
  in 4 to 6 bits). Once a session had written, the first piece of a read put back the experts written most often
  over the ones the reply before had moved in, some 800 to 1,900 experts a read. Now the experts written tokens used
  keep their places, a piece of fewer than 1,024 positions trades nothing, a long piece that trades goes alone and
  not as its halves, a trade by picks takes a lead of a 64th of the piece's positions, and a long piece's scratch
  experts in RAM the GPU does not reach go through the copy engine. With a session's replies written between the
  reads, a cycle of 24 reads took 8.4% less on UD-Q5_K_M (reads of 330 and 700 tokens 21 and 19% less, a whole pair
  of pieces as before) and 6.1% less on UD-IQ4_XS, the replies written as fast; a fresh read of 50,000 tokens went
  at 1,269 tok/s for 1,173. The gates print their hashes. Each has a switch (`--trades 256`, `KEYHOLE_WRITTEN=rank`,
  `KEYHOLE_TRADING_HALVES=1`, `KEYHOLE_PICKS_LEAD=2`, `KEYHOLE_SCRATCH_RAW=0`). In a real session on UD-IQ4_XS, reads
  of 256 to 1,023 tokens went 23 to 48% faster by their size, and the reads of the session before would take 6.4% less;
  on UD-Q5_K_M 7.8% less, the reads of 1,024 to 4,095 tokens 9 to 12% faster.
- `engine run` replays a session's reads with `KEYHOLE_READS` (its replies written with `KEYHOLE_READS_WRITE=1`), and
  `lab/readcycle.py` makes a cycle of reads after replies from a session's tokens and sums a run's log.

- **On a CPU without AVX-512, a long read no longer lends the CPU VRAM's experts.** The balance's prices are an
  AVX-512 CPU's; on a Ryzen 9 5900X beside an RX 9070 XT the loan doubled the CPU's part, and a read of 17,814 tokens
  went at 1,396 tok/s without it for 1,072. On the reference PC nothing changes (AVX-512); on its AVX2 kernels the
  read was 1.5% faster. `KEYHOLE_VRAM_CPU=1` lends on AVX2 too, `=0` never. And `KEYHOLE_BALANCE_PRICES` sets the
  balance's prices for the PC it runs on, its line under `KEYHOLE_TIMES` priced beside the CPU's measured time to
  fit them by (`results/reading.md`). Contributed by Sharkjpg (pull request #8), the default after it
  from its numbers.
- **Fixed: a long read could wait for good** on UD-Q5_K_M in the first prompts after the load, in the change above
  before any release: where a long piece's scratch had more experts the GPU does not reach yet than the copy engine's
  room and one round, its second packed round waited for memory that only the end of the same call frees. The copy
  engine's round now comes after the packed ones; the reply is the same to the bit.
- **Fixed: a run could stop with `allocating a host buffer: ERROR_OUT_OF_DEVICE_MEMORY`** after a long read on a file
  with K-quant experts, where the pools of old keys and values were larger than the default's. The GPU took pieces of
  the experts' RAM until the driver refused one, which left what came after as little room as the sizes' chance gave;
  a piece is now taken only while a GiB more would be given after it.
- `KEYHOLE_POOL_PIN=1` is taken only on a processor whose every core has two threads numbered side by side.
- `run --follow` takes a text without logits, and `lab/copytext.py` makes one that copies pieces of its prompt: a reply
  written in the long passes a session's calls get, the same in every run.
- **The drafting head's keys and values as homes of experts** (`KEYHOLE_HEAD_ROOM=1`, off unless set; also among the
  app's further switches). The head's two buffers, made for the whole context, hold the experts of a few layers,
  those with fewest in VRAM, in what the context has not reached, as the attention layers' do; they leave as its keys
  reach them. On UD-Q5_K_M at 262,144: 176 experts more at the load, 134 after 99,820 positions, where they took 2% of
  a reply's picks off RAM; the same bits for the same experts in VRAM (`results/writing.md`).
- **Conversations parked in RAM** (`KEYHOLE_PARK=N`, off unless set). Where a client sends two conversations in turn,
  as Claude Code's main agent and its side requests can, `engine serve` copies the context a prompt would throw away
  into RAM and puts the same bytes back in the same places when its conversation returns, instead of reading its
  prompt again: the bits of a context never parked. A scripted session of two conversations on an RX 9070 XT took
  116.7 s for 270.8. Not with `--shed`, `KEYHOLE_KVRAM` in use (the exact Qwen4-35B-A3B words past a context of
  131,072), the never-waiting mode, or after a picture; it parks only where 1.5 GB of RAM stays free
  (`results/long-context.md`). Contributed by Sharkjpg (pull request #7). A copy back into the GPU now checks the parked
  bytes' length before it copies.

### Records

- `results/archive/long-context-history.md`, "What a session's calls cost deep in a context, and a reply that copies its context" and "A
  real session on the half cache and the pinned pool": a cache of half the size and the pinned pool won 7% on that
  reply and nothing in a real session, and are not the default; `lab/logdepth.py` reads a session's log a kind of pass
  at a time. `docs/negative-results.md`: both entries, a pass of eight in halves (no gain as built), and the buffers
  sized for the whole context, which the copied reply prices at 7 to 9%.
- `docs/negative-results.md`: copies from the context that run on past the line numbers Claude Code's Read puts before
  a file's lines, replayed on four sessions (`lab/qlookup.py C lines`, `lab/qhot_sessions.py lines`): nothing on two
  sessions served by the engine, at most 1.3% more tokens a pass on calls. `lab/qkeep_texts.py` cuts a rendering at
  each message's start when asked, so that two renderings cut a reply alike, and never starts a piece with `@`, which
  the engine's command line reads as a file's name.
- `docs/negative-results.md`: the head's floors raised deep in a context, measured on a drawn reply after 99,820
  tokens of a Claude Code session: 0.75 for the first three drafts 1.3% slower, 0.95 past the third the same passes;
  the floors of 0.5 and 0.9 stay. Also there: the moves kept out of the CPU's expert window (the CPU's experts some
  2.5% slower beside them, under 1% of a pass), draft trees (a second candidate brings some 0.07 tokens a position
  where 0.3 to 0.65 pay), and a checkpoint at any position by replaying the delta rule (bounded by a session's reads,
  12% of its time); the summary tables list the five.

## 0.1.11 (2026-12-13)

### The engine (`engine/`)

- **Contexts past 262,144.** The engine loads a context past 262,144 positions: naga no longer panics at 524,288;
  the indexer's choice takes 32,688 bytes of workgroup memory at every context up to some 780,000 (it took 36.9 to
  45.1 KB up to 262,144, more than the 32 KB the RX 9070 XT's and the RX 7900 GRE's drivers give); `KEYHOLE_KVRAM` is
  on by itself past 262,144; and the load names the largest context that fits where one does not. The same blocks
  are chosen, and every gate prints the hash it printed. On the reference PC a prompt of 280,000 tokens at 524,288
  was read at 1,337.90 tok/s and written after at 120.98, 0 faults (`results/long-context.md`, "Past 262,144 in the
  engine"). Contributed by Sharkjpg (pull request #3).
- **`run --foresight`**: every written position's h′, picks and the experts VRAM held, for `lab/foresight.py`, which
  asks whether a small network could name a token's misses ahead: not with h′ alone (`results/archive/placement-history.md`). Off
  unless given. Contributed by Sharkjpg (pull request #4).
- **A call of the CPU's experts costs less beside its bytes**: the workers asleep are woken by every thread of the
  call that finds it, not by the caller alone; a matrix goes in as many tasks as the call has threads; and a call
  allocates nothing. A reply on UD-Q5_K_M is written 3.2 to 5.3% faster, the GPU waiting less for the CPU's sums
  (the code reply 199.76 and 201.85 tok/s for 188.45 and 193.00); UD-IQ4_XS as before. No bit moves
  (`results/writing.md`, "A call of the CPU's experts: its wake-ups shared, a task a thread, nothing allocated").
- **UD-Q5_K_M's long reads, and UD-Q4_K_M's**: the GPU lays Q6_K experts out from RAM (`KEYHOLE_SCRATCH_Q6K=0`: not),
  so these files get the balance of a long piece's experts between the GPU and the CPU, priced by their experts'
  bytes (`KEYHOLE_BALANCE_BYTES=0`); the scratch is laid out from RAM while VRAM holds under half of the experts on
  the K-quant files with experts larger than UD-IQ4_XS's (`KEYHOLE_SCRATCH_SHARE`); and RAM's slots the GPU has read
  are freed as each piece of its work ends (`KEYHOLE_SCRATCH_EARLY=0`). A session-shaped read of 50,000 tokens at
  262,144: UD-Q5_K_M 1,124.1 tok/s for 1,068.3, UD-Q4_K_M 1,329.7 for 1,268.8; this repository's text as before
  (`results/reading.md`, "UD-Q5_K_M's long read: the scratch from RAM and the balance").
- **A long piece's moves packed on the copy engine's thread** (`KEYHOLE_MOVES_PACKER=0`: on the main thread), for the
  K-quant files: 3.8 to 5.3% more read on every file and both texts tried (UD-Q5_K_M's session-shaped 50,000 tokens
  1,154.48 and 1,162.71 tok/s for 1,101.10 and 1,108.48); a shorter piece packs its moves on the main thread, as before
  (`results/reading.md`, "A long piece's moves packed on the copy engine's thread"). With the changes above, that read
  on UD-Q5_K_M goes at 1,167.7 tok/s for 0.1.10's 1,035.4, and the 100,000-token prompt at 1,307 to 1,469 tok/s on the
  files of the README's table (`results/archive/vs-llamacpp-history.md`, "Keyhole 0.1.11").
- **`KEYHOLE_WARM_SHARE`**: the CPU's share of the picks from which `KEYHOLE_WARM=share` gives a written run the cache
  warm-up (a fifth, as before). Measured: in every run it wrote no faster (`docs/negative-results.md`).
- **`kbench calls`** and **`kbench dmashare`**: the CPU experts' call in a written pass's shapes, and the copy engine
  fetching experts from RAM beside a kernel.

### The app (`app/`)

- **A context of 524,288** ("512k tokens") for Qwen4-35B-A3B's exact modes of the files in 4 to 6 bits, chosen by
  hand: the old positions' keys and values in RAM, 9.06 GB of the RAM for experts there, so that a file holds every
  expert only with more RAM locked (the RAM row offers the figure). Not for the 8-bit files or the never-waiting mode.
- **This PC's RAM figure past 131,072** counts the old keys and values the RAM holds and, past 262,144, the VRAM the
  load reserves a position (`app/fit.mjs`): at 524,288 on a PC of 32 GB with a 16 GB card, 21 GB for UD-IQ4_XS where it
  said 19. The figures up to 262,144 are as they were there.
- **The Start page** shows the RAM's figure for the context chosen on it, before a start, and also has the **Vision**
  switch and the mode's **LoRA adapter**, as the Settings screen has them.

### Records

- `docs/negative-results.md`: a learned guess of a token's misses (pull request #4), and a run that finds every block
  in the cache stopping its slots' choice there, measured as too small (pull request #5); both by Sharkjpg.
- What a written token reads from RAM on UD-Q5_K_M, priced: the KVRAM cache's size, the processor's level-3 cache,
  buffers grown with the context, under 3% each (`results/long-context.md`, `results/writing.md`); the GPU computing a
  share of a written pass's RAM experts, priced at 4.6%, built, and no faster on the same text (`docs/negative-results.md`).
- The drafting head past 262,144 on an RX 9070 XT (`results/long-context.md`; pull request #6 by Sharkjpg).

## 0.1.10 (2026-12-12)

Faster prompt reads, and a reply's calls shown as they are written. Writing is as in 0.1.9 (the code reply at 246.3 tok/s
for 246.2, the same text), and every gate prints the hash it printed. A long piece's last bits are its own, as before:
they may part from 0.1.9's at a near tie.

### The engine (`engine/`)

- **A long piece's delta rule by chunks.** A piece of 512 positions or more computes the linear-attention layers' delta
  rule in chunks of 32, many workgroups at once (`qwen4_kernels/delta_chunk.rs`; `KEYHOLE_DELTA_CHUNK=0` off): 6.9 to
  1.7 ms a layer of a piece of 2,048. The pair's balance between the GPU and the CPU is priced at that layer's measured
  time. A read of 50,000 tokens at a context of 262,144: UD-IQ4_XS 1,456.63 tok/s for 1,252.19, UD-Q5_K_M 1,333.94 for
  1,202.39 (with the next two changes).
- **A long piece's moves by the copy engine.** The experts a piece moves into VRAM are copied by the card's copy engine
  beside its other work, the layer's experts waiting for them on the GPU (`qwen4/moves.rs`, `Pieces`;
  `KEYHOLE_READ_MOVES_DMA=0` off): every output the same to the bit.
- **A lone piece and a short last one go as a pair.** A read of 1,025 to 1,535 tokens went as 1,024 alone and a rest read
  the short way; such reads now go as two even pieces in a pair (`qwen4.rs`, `pieces`; `KEYHOLE_EVEN=0` off). The code
  prompt in the app's pieces of 1,024: 1,022.53 tok/s for 797.85; reads of 1,300 and 1,500 tokens 18 and 25% faster.
- **A reply's calls stream where the server sheds nothing.** The server held a reply's short calls back, and all after
  them, until the turn ended, against copies of a shed's note; it now does so only where it sheds (`server/generate.rs`).

### Records

- `results/reading.md`: the three reads' sections; the matrix units' products measured (limbs made once save some 2%
  of a read at most: not built).
- `results/clients.md`: the calls' guard. `docs/benchmarks.md`: the GPU's clocks while the engine writes.
- `docs/negative-results.md`: the night's measured losses; `docs/prior-art.md`: MFlashKV, and four searches for exact
  speed, priced.

## 0.1.9 (2026-12-11)

A release of fixes. The whole code, the app's and the engine's, was reviewed for what a model's output, a web page, a
model file or a picture could make it do, and what was found is fixed, each fix with a check. No speed changed: the
gates print the hashes they printed, and the code reply is written at 250.93 tok/s (0.1.8: 251.20).

### The app (`app/`)

- **Write and Edit hold to the folder's real names.** `.git` and `.claude` could be reached through Windows' other
  names for them (a short name such as `GIT~1`, a stream, a trailing dot or space, a link): once writes were allowed
  for the session, a hook or a setting could be written with no question. The rule now holds for the folder a write
  really lands in, and so do the preview's server and a folder allowed for reading.
- **Windows' own programs are never taken from the working folder.** The host starts `git`, `where`, `powershell`
  and others by name, and a same-named program in the folder it works in ran in their place.
- **A command runs exactly as its question showed it.** Git's bash parsed some commands a second time.
- **The preview's network is off at each start.** A page the model writes and shows could read the folder's files
  and send them to any site, unasked. With the network off the pane names the sites a page was kept from, beside
  the switch that turns it on for the session; **Open in the browser** waits for it. `docs/app.md` says what still
  leaves with it off.
- **A command's question waits until its whole subject could be seen**, measured as it is drawn; characters that
  look blank or cannot be seen are shown as their numbers, in code blocks too.
- **A dev server started from the preview pane is asked as a command is**, with its pre and post scripts, and runs
  only while the package says what was shown.
- **Updates.** A restart into an update happens once (a double click moved the new release's files aside). The plan
  is on the drive before its first move, `Keyhole.exe` finishes an update that was cut short before the host starts,
  and a plan that cannot be read keeps everything. A download gives up after 60 s without a byte and writes nothing
  past the release's size. The last run's `app.log` is kept under `Keyhole.exe` too, and **Write anew** stops when told.
- **Grep runs in a thread of its own**, for 30 s at most: a pattern that backtracks no longer holds the page.
- **The look.** A model's files are a table. The top bar keeps the speed the last reply was written at and shows the
  version. The switch beside the message box is **Ask first**, on or off. A call's verb is coloured by what it does.
  The engine's panel says when RAM was locked short of what was asked, or the card lacks something the engine uses.

### The engine and the lab

- **No request ends or stalls the server.** A `top_k` of any size is taken as the vocabulary at most (one request
  could end the engine), and each number of a request has a range: a `temperature` above 2 is refused, where it was
  taken. A request's head has 10 s and its body 60 s, a reply's write 60 s; a web page's request is refused without
  its body being held; an object's keys are parsed in time as their count.
- **Pictures.** Each is resized as it is decoded (twenty large ones in a request asked for gigabytes at once), a
  request holds 256 at most, and only PNG, JPEG, GIF, WebP, BMP and TIFF files reach Windows' decoders.
- **The tokenizer's merges go by a heap** and give the same tokens: a run of 100,000 of one character, which a
  tool's result can hold, took 104 s and takes 28 ms.
- **A model file is checked as it is opened.** The header's lengths are held against the file before anything is
  allocated, and a file that is cut short, of version 1, of a type the engine does not read (Q3_K, IQ3_S, ...) or
  missing a part is refused by name with what is wrong; an error ends the engine with `error: ...` and status 1.
- **After a run that fails half way** (a drive's error) nothing of it is in flight when the next begins: forced in
  nine places of a written token, the tokens after it are a fresh run's to the bit.
- **Smaller things.** `KEYHOLE_HEAD_LIST=0` is the whole vocabulary, as the documents said (it was the control tokens
  alone). A flag's number and the drafting floors' variables are checked at the load. `engine make` writes
  `OUT.part` and names it OUT once whole. A LoRA half given alone must be of its own rows.
- **A record:** unsloth's DFlash 2 draft model for Qwen4-35B-A3B (2026-12-09), measured in llama.cpp against the
  drafting head, writes fewer tokens a pass at every depth (3.21 of code for 4.15) and is not built
  (`docs/negative-results.md`).

## 0.1.8 (2026-12-11)

### The engine and the lab

- **A tool's result read faster.** A prompt's piece of 64 to 511 positions computes its VRAM experts by expert, as a
  piece of 512 or more does, with every position's experts added in the order a step adds them, so that the output
  is a step's to the bit. On unsloth's UD files (K-quants) all of an expert goes that way: 1,200 tokens read in
  pieces of 150 to 300 went 20 to 57% faster on UD-IQ4_XS, 27 to 35% on UD-Q4_K_XL and 28 to 33% on UD-Q6_K_XL. On
  the 4-bit-experts and 8-bit files gate and up go that way, with the step's own arithmetic, and down stays by
  position: 4 to 11%. Under 64 positions a piece goes by position, which is faster there. `KEYHOLE_BY_EXPERT_FROM=N`
  sets the threshold (0: by position as before) (`results/reading.md`, `results/vs-llamacpp.md`).
- **The drafting head's drafts kept by rejection sampling** where a reply's text is drawn (`KEYHOLE_REJECT=1`): each
  draft is drawn from the head's ten most likely tokens and kept with probability min(1, p/q), else the token written
  is drawn from what the model's distribution has above the head's. Every token is still a draw from the model's
  own distribution; a seed now gives another text than without the head. Some 2.5% more written on the same passes;
  in a scripted session with tool calls, 80 replies well formed (`results/writing.md`). Off in the engine unless
  set.
- **A server's first requests no longer pay for its checkpoints' memory**: the eight checkpoints are made before the
  first request (530 MB of RAM on Qwen4-35B-A3B, 945 MB on Flash-Next, 34 to 84 ms at the start), where each of the
  first eight reads paid 8 to 17 ms. With `KEYHOLE_TIMES` a served request prints its parts outside its read and its
  reply, and `lab/logreads.py --sizes` turns a session's log into reads by size (`results/clients.md`).

### The app (`app/`)

- **Drafts kept by rejection sampling** in Qwen4-35B-A3B's exact modes with the drafting head (as above; the
  never-waiting mode stays without it). The engine's line about the head says when it is on; `KEYHOLE_REJECT=0` in
  the environment turns it off.

## 0.1.7 (2026-12-10)

### The engine and the lab

- **`engine dump`** writes the model's residual at every position of given token sequences, what the drafting head
  reads and what the output layer makes the logits of, and **`lab/headtrain.py`** trains Qwen4-35B-A3B's head on the
  model's own replies with it: requests, the model's answers from a served engine, the model's distribution at every
  position, distillation through the head's 4-bit grid, and the head's file written again. A first head trained so
  kept a point more drafts on held-out replies but wrote no faster; the app keeps the stock head
  (`results/archive/drafting-history.md`, "The drafting head trained on the model's own replies").
- **RDNA4 cards.** On an RX 9070 XT's driver, a kernel's arrays indexed by a loop's counter came out wrong,
  and five unit tests failed there. At start the engine now runs one kernel against the CPU and, only where it
  comes out wrong, compiles kernels with those loops written out; a card that passes, as the RX 7900 GRE does,
  compiles the same kernels as before (`engine/src/unroll.rs`, `KEYHOLE_UNROLL`; `results/cards.md`).
  Contributed by Sharkjpg (pull request #1).
- **A CPU without AVX-512.** `kbench`'s plain read has an AVX2 form, so `kbench ram`, `pcie` and `kq` run on
  such a CPU (pull request #1), and the K-quant unit tests check the AVX2 path alone there instead of failing.
- **Less of the CPU's time behind a written token.** The commands behind a pass's last layer go to the GPU in
  one submission, made by the thread that makes the next runs' commands while the CPU computes the layers, and a
  run made ahead goes in two submissions, so that the main thread does less between the layers' end and the
  logits: 3 to 4% more written on a Ryzen 9 5900X, 0.3 to 0.8% on the reference PC's Ryzen 7 7800X3D, the same
  bits. Each part has a switch (`KEYHOLE_REAP`, `KEYHOLE_CHAIN_AHEAD`, `KEYHOLE_ONE_SUBMIT`,
  `KEYHOLE_BEHIND_AHEAD`); `KEYHOLE_POOL_PIN=1` pins the CPU's pool a worker a core, off by default
  (`results/writing.md`). Contributed by Sharkjpg (pull request #2).

### The app (`app/`)

- **A log for every start.** The engine's log (`results/cache/code.log`, emptied at each start of the engine) and
  the app's (`app.log`, at each start of the app) are kept first in `results/cache/logs`, named by the time of their
  last line, the newest 40 of each; a session's log is no longer lost to the next start.

- **A long context's keys and values in RAM in every exact mode of Qwen4-35B-A3B** past a context of 131,072, where
  0.1.6 had it on the 4-bit-experts file alone: on UD-Q6_K_XL a session wrote 127 to 130 tok/s from 132,000 to
  255,000 tokens (`results/long-context.md`). The never-waiting mode has it only where `KEYHOLE_KVRAM=1` is set.

- **Replies read better.** Headings larger with room above them, more air between blocks, tables the column's
  width with a shaded head and round corners, a quote as a callout, and code blocks under a bar with the language
  and a Copy button with its sign. A shell's code (bash, PowerShell, cmd) is coloured: commands, flags, strings,
  variables, comments. The model is asked to answer in that shape: the answer first, steps numbered, code in fenced
  blocks named by language, tables to compare.
- **Times.** Each message you send shows its time, and under a turn's end its time, how long it took and how fast
  it wrote (`05:31 · 48.2 s · 180 tok/s`); the whole date on hover. Kept in the conversation's file; conversations
  saved before have none.
- **Copy a whole message.** A copy sign on a turn's line copies what the model wrote as its Markdown; on your own
  messages, the same sign on hover or keyboard focus.
- **Update notice.** With the setting **Check for updates** (on), the app asks GitHub for its latest release once at
  each launch, and says on the Start page when a newer one is out, with its notes and a Download link;
  the notice can be dismissed for that version. The app's version is in one place, `app/version.mjs`.
- **Update in one click**, in a release's folder: the zip downloaded with its progress, checked against the
  release's SHA-256 and unpacked into the folder's `.update`; then **Restart to update** puts it in place in the
  same folder (the old files moved aside, the new ones moved in, every move undone if one fails) and starts it from
  the same path. The models, the settings and anything else of yours stay where they are.
- **Background commands.** The tool Bash takes `background`: the command, asked for as every command is, runs on
  in the host's job while the model works, its output in a file of the app's own (10 MB at most) that the model reads
  with Read; the new tool Stop ends one. At most 4 at once. When one ends, the model is told with its next tool result
  or your next message. The command's row shows the job running with its last lines and a Stop, then how it ended.

## 0.1.6 (2026-12-10)

A long conversation on Qwen4-35B-A3B's 4-bit-experts file keeps its writing speed past 131,072 tokens, making room
in a full context keeps its summary again, and the app reads skills, lets the model ask with options and shows the
engine in a new panel.

### The app (`app/`)

- **Making room keeps the summary.** In 0.1.5 the request for the summary turned thinking off at the effort medium,
  which on Qwen4-35B-A3B changes the prompt's first line: the whole conversation was read again (255,155 tokens in
  238.6 s), and the model, not thinking, called a tool and wrote no summary. The request now keeps the
  conversation's effort with room for its thinking, and where no summary is written all the same, the person's own
  messages of the part replaced stand in for it.
- **Skills**, as Claude Code reads them: its enabled plugins', `~/.claude/skills` and the working folder's
  `.claude/skills`. `/NAME` at the start of a message sends a skill's instructions with it, and `/` opens a list of
  all of them in the message box; a skill's name in a message sends it once a conversation. The setting **Let the
  model pick skills** (off) tells the model every skill's name and what it is for, and offers it the tool Skill
  (`docs/app.md`, "Skills").
- **The model can ask you to choose** (its tool Ask): a question with 2 to 6 options, shown as buttons under its row,
  with a line for your own words and Skip; your answer is the call's result.
- **The engine panel, redone.** The speed now over two graphs of the last requests' writing and reading; a table of
  writing and reading with writing's three kinds (thinking, text, tool calls), the last request's, the session's and
  the best, the row of what the engine does now lit; the head's and the session's counts in a row; the model and
  its file with pills for the effort, the drafting head and pictures; the context window; and the hardware in one
  section: the GPU's load over VRAM beside the CPU's over RAM, each with its last minute and the experts it holds,
  the drives' reads, where the picks came from, and this PC in one line (Windows' counts, from one `typeperf`). The
  words of each figure are in its hover text. A fold button for each side bar, at the top bar's ends.

### The engine (`engine/`)

- **A long context's old keys and values in RAM** (`KEYHOLE_KVRAM=1`), which the word `qwen4-35b-q4` (the app's
  "Exact, 4-bit experts") turns on past a context of 131,072 (`0`: off, in the app among the further switches). Past
  a cache of 20,480 blocks of four positions a sparse layer, no more experts leave VRAM for keys: the blocks the
  cache does not hold sit in RAM, and the GPU fetches a run's misses inside the layer. Exact: every gate prints its
  hash with caches small enough to miss. Until the context passes the cache it costs nothing. On the 4-bit-experts
  file at a context of 262,144, a reply at 230,000 positions was written about 10% faster for the same prompt speed,
  even at 128,000 and about 2% slower at 96,000 (`results/long-context.md`, "Ported"); a whole session in the app wrote
  168 to 175 tok/s from 132,000 to 255,000 tokens. A served request's record ends with the cache's counts, and
  `kbench kvcache` times its kernels.
- A line after each request's record, `written by kind: thinking N in S s, answers N in S s, calls N in S s`: each
  kind's tokens and the seconds of the passes that wrote them. It moves no output; the panel's speeds by kind come
  from it.

## 0.1.5 (2026-12-09)

Qwen4-35B-A3B writes and reads faster. On the README's code prompt UD-IQ4_XS writes 244 tok/s, where 0.1.4 wrote 214,
and reads a 100,000-token prompt at 1,219 tok/s, where 0.1.4 read 830 (the 4-bit-experts file 1,308 for 987;
`results/archive/vs-llamacpp-history.md`, "Keyhole 0.1.5"). Short runs and K-quant rows take kernels of their own, a pass's draft
steps run in a chain on the GPU, the head drafts deeper where it is sure and from a confidence of 0.5 where a reply
thinks, the recurrent state is kept in two copies where it took nine (VRAM for some 215 experts more), and a long
prompt's products run on the card's matrix units with exact integer sums. A rare fault that could part a reply from
its exact text under load on the CPU is fixed, and the matrix units stay off on a GPU whose subgroups their kernels
are not written for. The gates print the hashes they printed; a long prompt read on the matrix units keeps every
pick of the reference at the same KL, its last bits its own.

### The engine (`engine/`)

- **A rare fault fixed.** The CPU writes a layer's sum into VRAM over the BAR and then sets an event for the GPU; under
  CPU load the GPU could see the event before the last of the sum arrived, and a reply could part from its exact
  text: the going-back check parted in 6 of 113 trials with 12 busy loops on the CPU. The CPU now reads the last word
  back before it sets the event (`KEYHOLE_JOIN_READ=0`: as before): none of 68 such trials parted, at the same written
  speed. `back --trials` and `kbench barrace` diagnose such a fault (`results/long-context.md`, "The going-back gate's rare
  failure").
- **A long prompt read faster deep in a context.** UD-IQ4_XS at a full context's load reads 100,000 tokens of this
  repository's text at 1,059.98 tok/s where 0.1.4's engine read 838.37 (`results/archive/reading-history.md`, "A long read deep in a
  context"): a piece's indexer scores in a kernel of their own, the same words in a fifth of the time at 261,000
  positions (`KEYHOLE_LONG_SCORES`); UD-IQ4_XS's experts of a piece a thread a row (`KEYHOLE_KQ_ROWS`); the scratch
  balanced against the CPU by counts (`KEYHOLE_BALANCE`), the K-quant files' scratch laid out by the GPU, and the CPU
  taking some of VRAM's experts where the GPU sets the pace (`KEYHOLE_VRAM_CPU`), only where RAM holds every expert
  VRAM does not: on Flash-Next, whose CPU also reads experts from the drive, it read the code prompt at 173.39 tok/s
  for 196.48 without. Every pick holds against the reference; the balance moves a long read's last bits, as the
  scratch did.
- **A long prompt on the card's matrix units.** The engine writes its own SPIR-V for `VK_KHR_cooperative_matrix` and
  enables the units where the driver offers them and a probe finds the 64-thread subgroups their kernels are written
  for (`KEYHOLE_MMA=0`: off; `=dense`: the experts off). A piece of 512 positions or more computes every dense product
  in Q8_0 and the K-quants (but the output) and Qwen4-35B-A3B's experts by expert there (UD-IQ4_XS's keep their row
  kernel), with each block's activations as int8 limbs and exact int32 sums, so a position's bits do not depend on how
  many positions it is computed with. 50,000 tokens at a full context's load, off and on: the 4-bit-experts file
  1,116.23 to 1,317.58 tok/s, UD-IQ4_XS 1,089.09 to 1,232.75, UD-Q4_K_M 912.57 to 1,133.84, UD-Q5_K_M 898.54 to
  1,100.67. Every pick holds against the reference, and two runs give the same bytes (`results/reading.md`). The app
  and the launchers keep them off for Flash-Next (`KEYHOLE_MMA=0`), whose code prompt they read no faster.
- Qwen4-35B-A3B's UD-IQ4_XS writes 3.9 to 4.1% faster (210.69, 209.50, 211.42 and 210.35 tok/s to 218.09, 219.34,
  220.06 and 218.34 on the code prompt, the same tokens): a short run's positions that picked one expert ask for its
  rows together (`KEYHOLE_TOGETHER=0`: as before), and K-quant products of rows of fewer than 32 units take 8 threads
  a row, where 32 left 24 idle (`KEYHOLE_NARROW=0`). The same bits (`results/archive/writing-history.md`, "The twenty-second
  pass").
- A pass's further draft steps run on the GPU behind its first, with no word from the CPU between two of them
  (`KEYHOLE_CHAIN=0`: as before): drafting 1.27 ms a pass of four for 1.44 to 1.46, 0.5% more written.
- The Qwen4-35B-A3B files in 4 or 5 bits draft up to 8 tokens a pass, past the third only while the head's confidence
  stays at 0.9 or above and never while a reply's text is drawn (`--draft 8`, `KEYHOLE_DEEP=0.9`, set by the app and
  the launchers): UD-IQ4_XS wrote the code reply at 220.48 and 216.86 tok/s for 211.45 and 212.39 with three drafts;
  the 4-bit-experts file's and a drawn text's speed stayed as they were.
- Their first three drafts are made while the head's confidence stays at 0.5 or above (`KEYHOLE_SURE`,
  `KEYHOLE_SURE_DRAWN`, set by the app and the launchers), where the engine's floors (0.7; 0.8 where a reply's text is
  drawn) were set for Flash-Next, whose drafts taken back cost reads from the drive. A reply that thinks wrote 165.2
  tok/s for 158.8 with the same text (its thinking in 386 passes for 470), the code reply 244.75 for 243.26.
- Passes of five to eight positions cost a position about what shorter ones cost: their delta rule takes the relay
  (`KEYHOLE_RELAY_SHORT=0`: as before), and K-quant runs of 5 and 6 take shapes of their own (`KEYHOLE_FIVE_SIX=0`):
  the layers up to their picks 0.4 to 0.5 ms shorter a pass of five to eight. The same bits.
- Qwen4-35B-A3B's recurrent state is held in two copies where it was held in one a position a pass may check: a pass
  writes its last position's state, and a refused draft's kept positions are walked again (`KEYHOLE_REPLAY=0`: as
  before). UD-IQ4_XS holds 6,512 experts in VRAM for 6,297 and wrote the code reply at 206.64 tok/s for 203.46, at a
  full context's load 133.48 for 127.29. The same bits (`results/archive/writing-history.md`, "The twenty-second pass").
- Only the logits a pick needs go into RAM after a pass (`KEYHOLE_FEW`, set by the app and the launchers for the 4- and
  5-bit Qwen4-35B-A3B files): drawn text 2.5% faster and the most likely token 1%, the same tokens (`KEYHOLE_FEW=check`
  compares: 0 of 4,542 positions differed).
- A run's token-free work is done while the draft chain runs (`KEYHOLE_READY`), the head's ten largest are found by
  merges, and a pass's n-gram rows are read ahead draft by draft (`KEYHOLE_ROWS_EXTEND`): a pass of four 16.2 to 16.0
  ms, and 0.8% more written.
- The drafting head's indexer keeps its raw keys in a ring, as the model's layers do (`KEYHOLE_HEAD_RING`): 134 MB back
  at a context of 262,144, 76 more experts in VRAM at a full context. `KEYHOLE_VRAM_WATCH` prints the load's VRAM
  beside the experts by part (`results/placement.md`, section 8).
- As the app starts UD-IQ4_XS, the README's code reply is written at 242.73 tok/s (one run), where 0.1.4 wrote 214.4.

## 0.1.4 (2026-12-08)

Qwen4-35B-A3B drafts with unsloth's new drafting head, whose drafts are kept more often: on the README's code prompt
UD-IQ4_XS writes 214 tok/s, where 0.1.3 wrote 177.5 with the head before it and 209 with the new one
(`results/archive/vs-llamacpp-history.md`, "Keyhole 0.1.4"). The engine makes at its load the VRAM a session takes later, so the
0.6 GB it now leaves to other programs stays free and its load holds some 190 experts more; its written passes are 2
to 4% faster; unsloth's K-quant files read up to 11.5% faster at a full context; a picture no longer ends the engine
when VRAM is full; and the app's downloads come at the network's pace, where Node's fetch had held them to 0.8 MB/s.
Every gate prints the hash it printed; the going-back gate failed once in 23 runs on the merged build, and not in any
run since (`docs/benchmarks.md`).

### The engine (`engine/`)

- Qwen4-35B-A3B's written passes spend 5% less in their layers up to their picks: 0.30 ms less a pass of one position at
  the word's load, where the reply is written 1.9 to 4.2% faster; at a full context's load, where the CPU's experts set
  the pass, as fast as before (the 4-bit-experts file, one kept reply followed by both builds; `results/writing.md`,
  "Weights read into the card's cache beside the kernels that wait"). A small kernel that writes nothing a kernel reads
  reads five products' weights into the card's cache beside kernels that wait more than they read (`KEYHOLE_FETCH=0`
  turns it off), and a layer's mixer and the rest up to its picks go in one compute pass (`KEYHOLE_ONE_PASS=0`). No
  kernel's arithmetic changes, and every gate prints the hash it printed.
- A picture no longer ends the engine when VRAM is full. The vision part makes all of its VRAM when it is read, 224 MB
  for pictures of 1,024 tokens, and no picture after makes any: before, each encode made 245 MB and freed them, and an
  encode deep in a long session found no room and stopped the engine with the context it held. Where VRAM has no room
  for the part, the request is refused with what was lacking, and the engine goes on. The pictures' rows are the same
  bytes (`docs/qwen4-vision.md`).
- The VRAM the load leaves free for other programs stays free once a session has begun. The engine's VRAM grew by
  622 MB over a session's first requests (Qwen4-35B-A3B's 4-bit-experts file as the app loads it), into the 1.2 GB
  left free: the driver's command memory, which it keeps for each of wgpu's command encoders, and its room for the
  registers one kernel put aside. A run's commands now go as command buffers of three layers, runs of more than 8
  positions take a delta-rule kernel that puts aside 192 bytes a thread for 688 (the same bits), and the load makes
  what is left (263 MB) before it sizes the experts: the session grows by 43 MB. The load holds 4,821 experts in VRAM
  where it said 4,970; with a spare of 0.62 GB the session ends in the VRAM it ended in before, with 5,149
  (`results/placement.md`, section 6). `KEYHOLE_VRAM_WATCH=MB` prints each change of the engine's VRAM use and
  where it came.
- The launchers and the app leave 0.6 GB of VRAM to other programs, for 1.2: what the 1.2 GB left once a session's
  first reply had grown the engine, from the start. The load holds 5,161 experts of the 4-bit-experts file in VRAM
  where it held 4,970, and 2,478 of Flash-Next's 4-bit file for 2,356, whose code reply is then written 1.5% faster
  (`results/placement.md`, section 7). The app's "Room left on the GPU for other programs" keeps 1.2 GB for a
  program that wants it, a browser with a video page among them.
- unsloth's K-quant and IQ4_XS files: the CPU computes an expert's gate and up for five positions or more over tiles
  of its columns that stay in a core's first-level cache, six positions a decode, as the 4-bit-experts file's kernel
  does; and IQ4_XS's block factors (and every packing's on the AVX2 path) are made in one vector. Where a full
  context leaves VRAM few experts, a prompt is read 9.5 to 11.5% faster on UD-Q4_K_XL and 1.4 to 2.2% faster on
  UD-IQ4_XS, whose reply is written 1.2 to 2.2% faster; the same bits (`results/reading.md`, "The CPU's K-quant
  experts over their columns in tiles"). `KEYHOLE_TILES=0` takes the kernel as before.

### The app (`app/`)

- While a reply is written, the speed shown is its pace over the last three seconds, not its average since it began:
  a slower start no longer holds the figure down until the reply ends. Each reply's average is still in the speed
  graphs and the Engine screen's last reply.
- Closing the preview pane ends the page it showed: it ran on in a hidden frame, its scripts and WebGL included.
- A drag of the pane's divider ends whenever the divider loses the pointer, not only at a release it hears: a drag left
  open kept the divider's cursor over the whole page.
- Downloads come at the network's pace: the app read them with Node's fetch, whose body came from Hugging Face's CDN
  at 0.8 MB/s on the project's PC whatever the request's headers, and now reads them with Node's own https, 15.2 MB/s
  there, as curl's 15.0.
- Qwen4-35B-A3B's drafting head is unsloth's release of 7 December, whose drafts are kept more often: replies drawn as
  the app draws them are written 7 to 14% faster; a session of tool calls at temperature 0 was no faster
  (`results/writing.md`). The app reads the head on this PC once to know its release by its SHA-256; where it is the
  earlier one, the Start page and the Models screen offer the new one (2.0 GB, downloaded over it while no engine
  runs), and the head's 4-bit copy is made again from it after. The model files are unchanged for the engine: none
  needs downloading again.

## 0.1.3 (2026-12-08)

Qwen4-35B-A3B writes 10.6% faster deep in a long context and 3.6% faster otherwise, and reads a tool's result 28 to 35%
faster at a long context's load; the 4-bit-experts file, one kept reply followed by both builds in one sitting
(`results/archive/writing-history.md`, "A fourth round on reading and writing"). Every gate prints the hash it printed. A stopped
request no longer holds the next one, and a reply thinks as long as the model's makers let it. The app's preview runs
a page made for a build tool through the project's own dev server, and the engine's panel graphs reading's speed
beside writing's.

### The engine (`engine/`)

- **Qwen4-35B-A3B writes 10.6% faster deep in a long context, 3.6% faster otherwise.** Where a long context leaves
  VRAM few experts, the GPU reads the next layer's weights into its cache while it waits for the CPU's
  (`KEYHOLE_WARM=share`, set by the 4-bit and 5-bit words: UD-IQ4_XS +5%, UD-Q4_K_XL +9% there too); a pass's CPU side
  between two runs is shorter (the clock's places no longer read from the driver, the logits under an event); the
  delta rule's and a step's attention kernels ask for their memory at once. Every bit as before (36 gates).
- **Reading:** a tool result of 256 to 1,024 tokens reads 28 to 35% faster at a long context's load (as two halves
  with the whole's choices, the card kept busy while it waits for the CPU); a request with pictures spends 2.4 ms
  before its read where it spent 26.9. A long read's RAM experts are copied to the GPU without the CPU's packing where VRAM
  holds less than a third of the experts: some 7% faster at a full context, once the first such read has had the GPU
  take the store's RAM (some 5 s beside it, its pieces 5% slower meanwhile); nothing more at the load.
  `KEYHOLE_SCRATCH_RAM=0` turns it off.
- **A stopped request no longer holds the next one.** The engine read a prompt to its end even after its client had
  gone: a conversation of 170,832 tokens, stopped five seconds into its read after the engine's start, held a new
  conversation's first reply for 180 s. Now the read ends after the piece that runs, and the context keeps what was
  read.
- **Thinking as the models' makers have it.** The effort no longer caps how long a reply thinks: the caps (1,024
  tokens at low to 16,384 at max, 2,048 at the default medium) closed the thinking of a tenth of the replies of a long
  session, where the makers set none. The effort is the template's instruction to the model (on Qwen4-35B-A3B low,
  high or xhigh; medium is high), and a reply thinks up to half of its room, the rest left to act. The sampling was
  already the makers' (temperature 1.0, top_p 0.95, top_k 20, from the model files) (`results/clients.md`, "The
  effort's caps taken out").
- **A conversation with many pictures no longer stops the engine's answers.** Every request sends all of its
  pictures: one with 36 screenshots was 34.4 MB, past the server's limit of 32 MB, and the refusal reached the app as
  "The engine does not answer". The limit is 512 MB, and a request past it is told why.
- **The vision part stays loaded after the first picture.** It was read again for each request with a new picture
  (0.33 to 0.61 s) and let go after; it now holds 834 MB of RAM and some 95 MB of VRAM from the first picture on.

### The app (`app/`)

- **The preview shows a page from its own server.** A page made for a build tool (Vite's `index.html` loads
  `/src/main.ts`) could not run in the preview, whose server gives the folder's files as they are: it said "could
  not load main.ts". Now a bar over such a page says why and lists the servers on this PC that began to listen
  since the app started, with their programs; one click shows that server's page in a tab of its own, at
  localhost, in a frame sandboxed with its own origin (never the app's), where the dev server's modules and live
  reload work. Where the working folder's own dev server runs, its page is shown by itself; where none runs, the bar
  offers to start the page's package's dev script (**Start npm run dev**), and a server started so has a **Stop**.
  A button opens the bar for any page, and a port can be named for a server that ran before the app.
- **Reading's speed beside writing's.** The right bar and the Engine screen show the last requests' speeds as two
  graphs, writing over reading the prompt, each on its own scale from 0 (a prompt is read five to ten times faster
  than a reply is written: one graph would need two scales). The pointer over either marks one request in both, with
  its values and a note of the context it held and the tokens it read and wrote. While the engine reads a prompt, its
  speed is the big figure, in the top bar and in the folded strip too, where only writing's was before.
- **The model is told what its commands left listening.** A command's result says what began or stopped listening
  on a port since the conversation was last told, with the program and its command line (`app/tools/listening.mjs`).
  In one session the model started a second dev server on a port the first still held; the second failed, a check
  of the port found the first one answering, and when that one ended the model took the refused connections for a
  fault of its page.
- **What the model's commands leave running ends with the app.** A server or a browser a command started in the
  background ran on after the app had closed (a session's browser automation left 11 processes, 900 MB). The
  commands now run in one Windows job that ends with the app (`engine job`, `app/tools/job.mjs`), and a command
  killed at its time limit or by a stop takes all it started with it. The engine is not in it.
- **A note when a conversation nears its compaction.** At nine tenths of the size at which the older part is
  replaced by a summary, the page says so once, with the count, so that a new conversation can be begun before
  anything is lost. The model is not sent the note.

## 0.1.2 (2026-12-07)

Qwen4-35B-A3B reads and writes faster on the same PC. Its 4-bit-experts file, one kept reply followed by both
builds in one sitting: a prompt of 10,000 tokens read at 1,029 tok/s for 768 with 0.1.1's engine, the reply
written at 110 tok/s for 102 (`results/archive/writing-history.md`, "A round on reading and writing" and "A second round on
reading and writing"). Every change keeps the model's sums and their order: with experts held still each gate
prints the hash it printed; with experts moving, a move now arrives a run later, so where an expert is computed,
and with it the last bits, can differ, every pick and the KL as before (those gates' new hashes are in
`results/README.md` and `results/files.md`).

### The engine (`engine/`)

- A prompt's read: the attention takes a workgroup a position and key head, so each key and value is read once
  for the query heads that use it (the read +14%); the CPU's product of an expert goes over tiles of its columns
  that stay in a core's first-level cache (+12% where VRAM holds few experts); the delta rule's norms eight
  positions at a time and a short row's sums halved by pairs of threads (+2.4%); the next piece's n-gram rows and
  RAM's room no longer hold the read up; a prompt's moves arrive late, off its path; a short read goes as a pair
  of its halves. A prompt of 100,000 tokens reads in 101 s.
- A written pass: the checking runs' commands made ahead on a thread of their own, a drawn token picked in one
  pass over the logits, the next pass's guess taken from the caller's own draw, a step's planning only over the
  layers with a move to come, and moves that arrive late rather than hold the pass.
- unsloth's files: each layer's slots of their own size, so VRAM holds more of a K-quant file's experts (UD-Q4_K_M
  writes 5 to 6% faster, UD-Q4_K_XL 9%); IQ4_XS's levels from workgroup memory; a K-quant expert's read in a
  prompt serves 6 positions where it served 4.
- The server: a request's conversation takes the tokens of the texts the request before it encoded, so a long
  conversation is not encoded again with each request (79 ms a request at 250,000 tokens, now 5). Its account of
  where a reply's time went (KEYHOLE_TIMES, which the app and `code.sh` set) keeps the reply's own runs and no
  more: 0.1.1's kept every pass's samples from the load on, some 1.3 KB a pass, and went over all of them before
  each prompt's read.
- `run --top-k K` is the sampler's alone: it was the attention's budget too, so a drawn `run` kept 20 positions
  of 2,048. The server and the app never had it.

### The launchers

- `chat.sh` locks 21 GB of RAM for UD-Q4_K_M and UD-Q4_K_XL past a context of 131,072: at 16 GB a full context
  left some 1,700 of their experts to the drive.

The app is as in 0.1.1, with this engine.

## 0.1.1 (2026-12-06)

### The engine (`engine/`)

- `keyhole-engine make RECIPE IN OUT`: the files the Models page lists as made on this PC, made by the engine
  from their sources: the drafting head's 4-bit copy (`head-q4`), Qwen4-35B-A3B's file with its experts in IQ4_NL
  (`experts-iq4nl`) and the uncensored copy's (`uncensored-iq4nl`, OpenUncensored's BF16 tensors written as the
  stock file has them in the same pass). Each is the same file, byte for byte, as llama.cpp's `llama-quantize`
  (b12977) made on the project's PC (`results/files.md`): Q4_0 and IQ4_NL rounded as ggml's own code rounds,
  the file laid out as llama-quantize lays it out. No existing command changed.

### The app (`app/`)

- **Make** on the Models page: the app runs the engine's `make` for a file made on this PC once its source is here
  and while no engine runs, holding the rig, with its progress and **Stop**; the file takes its name once its SHA-256
  is the one in the catalog, so a made file is checked and written anew like a download. The 4-bit-experts file's
  second part is the 8-bit file's own, linked to it. Before, the page gave llama-quantize's command, a tool the
  release does not include.
- Downloads go one at a time: a file asked for meanwhile is queued, with **Pause** (it leaves the queue) and
  **Cancel**, so that a part two files share comes once. The drive's room is checked when a download is asked for,
  for what is still to come of it and of the downloads before it; before, it was checked shard by shard, so a
  two-part file could stop after its first part.
- A model with a file here says which of its drafting head and vision file are missing and what each gives, with
  **Download them**. The uncensored copy's card says that its starts use the stock model's head and vision file.
- The Start page says what the chosen start would go without (the drafting head: replies come slower; the vision
  file: the model does not see pictures), with a button that downloads them, and offers to make the head's 4-bit copy
  where it would draft faster.
- Flash-Next's exact mode starts without its drafting head where the head's file is not there, as never waiting
  does: the same text, written slower. It stopped at its load before; `chat.sh`'s `qwen-exact` does the same now.
- This PC's look takes the model files from the catalog: the line "The model files" says which files a start can
  run, and a line for each model with one says whether its head and vision file are here. A PC with Qwen4-35B-A3B's
  files alone was told before that "the model's weights" were missing.
- **Write anew** of a part that two files share, linked, links the copy for both; before, the other file kept the
  old copy, read slowly.
- The modes "Lighter weights" (`qwen-lean`) and "8-bit always-used" (`qwen-fixed8`), and the setting for the
  lighter weights' folder, are no longer in the app: each needed a file made with the lab's tools. The launchers
  keep both words.

## 0.1.0 (2026-12-05)

The first release: an engine and one reference setup, measured on one PC
(`docs/benchmarks.md`).

### Removed (2026-12-04)

- The engine runs the Qwen models alone: Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`).
  gpt-oss (gpt-oss-20b, gpt-oss-120b: its forward pass, the harmony format, its commands and
  fixtures, MXFP4) and Ornith-1.5 (`qwen35moe`: its load and forward pass, its templates, its
  launcher words `ornith` and `ornith-122b`, its fixtures and lab scripts) are gone, and so are the
  launcher words `120b`, `exact` and `20b`. The K-quants' kernels (Q4_K, Q6_K) stay. The entries
  below that name either model are the history of what was built then; their records and lab scripts
  moved to `results/archive/` and `lab/archive/` (2026-12-05), each with a README, and the entries'
  links point there.

### The engine (`engine/`)

- Qwen3.8-Flash-Next (`qwen4exp`, the IQ4_NL GGUF of `ggml-org`) on the GPU through Vulkan (wgpu)
  and on the CPU, with its experts in three tiers: a hot set in VRAM, 24 GB of locked RAM kept by
  worth, and reads straight from the SSD.
- Exact mode, checked against a 32-bit reference of the lab (`lab/qwen4.py`): the same expert picks
  and a KL of about 1e-9 on the gate's 46 tokens; a batch gives a step's bits, except a long piece
  whose RAM experts go through the GPU's scratch, which gives the same picks.
- The model's 8-bit file (Q8_0 experts, from the same repository), computed exactly: all 2,208 picks
  of the gate the same as the reference on that file, KL 1.0e-9. Memory holds about half as many of
  its experts, and exact mode on it writes at about half the 4-bit file's speed (`results/files.md`).
- `KEYHOLE_FIXED8`: the 4-bit file with the 100 small tensors every token uses read in 8 bits, from a
  file of 0.38 GB taken once from the 8-bit file, with a gate of its own against the reference of the
  same mix; off unless set (`results/files.md`).
- `KEYHOLE_LORA`: one LoRA adapter in llama.cpp's GGUF format, merged at the load into the tensors it
  names, each put back into its own packing (Q8_0 rounded as ggml rounds), so that the engine runs at
  its own speed; the gate against the lab's reference with the same merge, all 2,208 picks; a line for
  each adapter it refuses; the app's setting "LoRA adapter". Off unless set (`results/files.md`).
  An adapter that names the two halves of a tensor the model's file holds as one (`attn_qkv` and
  `attn_gate` for `attn_qkv_gate`, and the converter's three other such pairs) is merged into each
  half's rows; the merge runs on every core, the same f32 steps for each weight (an adapter of rank
  32 over 264 tensors: 1.9 s where it took 131.5).
- Never waiting for the SSD while writing (`--no-wait 0`; only a layer's heaviest missing expert is
  waited for), the mode the scripts and the app start with no word.
- Experts that move into VRAM as a text uses them: by a prompt's counts during a batch, and up to 8
  a written token (2 in exact mode). An expert a written token's moves take out of VRAM comes back
  into RAM from the GPU's copy of it, not from the drive, with the same bytes in the same place:
  the same text, and a quarter fewer reads behind a token that never waits; the code reply 37.5
  to 39.8 tok/s for 41.4 to 42.9 at a context of 32,768 and 36.9 to 37.1 for 39.9 at 131,072, the
  scripted session 30.9 for 33.6 at 32,768 (`KEYHOLE_BACK=0` reads them from the drive again;
  `results/writing.md`, the fifth pass).
- Kernels for ggml's K-quants Q4_K and Q6_K, the packings of the Ornith-1.5 files (`qwen35moe`), on
  the CPU (AVX-512) and the GPU, built on one skeleton with the format's decode step substituted:
  a dense matrix and an expert's three, for one position and for a batch, each weight ggml's f32
  value and every sum in a stated order (the CPU's fast kernel gives its scalar reference's bits, a
  batch a step's on both). A matrix takes in VRAM the bytes it takes in the file. On the CPU an
  expert takes what a plain read of its bytes from RAM takes (86 µs for Ornith-1.5-122B's 5.3 MB);
  on the GPU a layer's 8 experts in VRAM read 467 to 485 GB/s for a step on the 122B and 353 to 357
  on the 35B-A3B (`results/writing.md`; the lab's numpy reference is `lab/kquants.py`).
- Ornith-1.5-35B-A3B (`qwen35moe`) runs exactly, on Qwen3.8-Flash-Next's step, batch, tiers and
  checkpoints (`engine/src/qwen35.rs` loads it): all 2,160 picks of the lab's check file and a KL of
  −3.6e-10, a step and a batch to the bit, going back to a checkpoint as a read from zero. All its
  experts are in VRAM (6,239) and RAM (4,001, 8.2 GB) and its embedding table in RAM, so nothing is
  read from the drive after the 9-second load; it writes 106 tok/s on the code prompt of record and
  reads the prompt at 400. `verify`, `run`, `back`, `against`, `timing` and `check`
  (`results/archive/ornith.md`, "The engine on the 35B").
- A written token's 40 layers and its output go to the GPU as one submission, made during the token
  before, where they went a layer at a time: between two submissions this GPU spends some 49 µs
  whatever the CPU does (`kbench gaps`), 2.2 ms of the 35B's 9.1 ms token. Ornith-1.5-35B-A3B writes
  124 to 128 tok/s on the code prompt where the engine before wrote 104 to 107 (the two in turn in
  each job), every gate's hash the same; the first token after a prompt still goes a layer at a time
  and comes 18 to 22 ms after it, where it came after 12 to 14 (`results/archive/ornith.md`, "One submission
  a step"). With `KEYHOLE_TIMES` a prompt's piece also gives its GPU's clock.
- Every write into host memory that the GPU copies from is fenced on the thread that wrote it
  (`gpu::wrote_host`), in the hand-off every model's step uses among others: without it a layer's
  CPU sum was now and then taken with some values of the layer before, on the 35B in 4 of 12 runs of
  4,106 single steps, a step a layer at a time or one submission a step alike; with it in 0 of 12
  (`results/archive/ornith.md`, "Single steps that did not repeat").
- Its context up to its own 262,144 positions: the attention, which has no indexer, in sub-runs of 8
  positions and segments of 2,048 (`attend_scores_run`, `attend_segment`, `attend_combine`), the old
  kernel's bits below 2,048 and a step's bits in a batch at any length; on 4,352 positions forced to
  the engine's picks the lab's KL is 1.6e-10, and a GPU test holds the kernels to f64 at 40,000. A
  position's keys and values, 40,960 bytes, take VRAM from the experts as the context fills, which go
  to RAM: at a full 131,072, 3,669 stay in VRAM. Filled to 32,768 it writes 76 tok/s where it writes
  128 at the start, at 65,536 and 131,072 about 54 and 34 by the parts measured (`results/archive/ornith.md`,
  "A long context"). `verify --from F` and `--picks`, the lab's `model-check --from F` and `run
  --picks`: a long text's check; across 4,096 one token at a time, a gate of 4,106 single steps.
- Served and chatted with (`serve`, `chat`), with its own template, the caps on thinking, the
  checkpoints and the shed of Flash-Next's server, and its own vision part: the OCR test picture read
  right at a prompt's start and past 2,048 positions; the launcher word `ornith` and the app's mode
  (`results/archive/ornith.md`, "Served").
- Ornith-1.5-35B-A3B reads a prompt's pieces of 128 positions or more with their VRAM experts by
  expert, each read once for up to 8 positions, a position's experts still summed in the order of its
  picks, so that a piece keeps a step's bits; a piece's trades pack their experts straight into the
  memory wgpu copies them from; and where VRAM and RAM hold every expert a piece guesses at no next
  layer's picks. The code prompt of 1,354 tokens reads at 778 to 784 tok/s where main read it at 524,
  a read of 300 new tokens after a kept context takes 0.44 s for 0.62 (`results/archive/ornith.md`, "Reading
  a prompt").
- Ornith-1.5-35B-A3B writes with its own drafting block (block 40 of its file, llama.cpp's `nextn`)
  where `--draft 3` asks for it (`--draft K`, `--sure P`; in `run`, `serve` and `chat`): up to three drafts a pass while
  the block's confidence stays at 0.5, checked in one run of the model, the model's own pick at each
  position deciding what stays, so the text is the text without it (greedy token for token; drawn,
  the same draws for the same seed where the logits are a step's bits). The block is the lab's
  reference of it at every draft of a check file of 110 positions (`engine mtp`); its ten best and a
  greedy caller's most likely token are found on the GPU, and a run of several positions goes in a
  few submissions. The code reply of record: 140.4 tok/s where main writes 126.5, prose 126.1 where
  main writes 116.9 (with `KEYHOLE_TIMES`, the two in turn); the block takes 373 experts' room of
  VRAM, and the code prompt reads at 667 to 679 tok/s where main reads it at 791 to 794, most of it
  the recurrent layers' four copies of their state: so it is off by default
  (`results/archive/ornith-draft.md`, section 7).
- The K-quant kernels tuned on Ornith-1.5-35B-A3B's own shapes, every one the bits it gave: a batch's
  products and the experts by expert take their workgroups in blocks that the card's L2 holds, where
  in the grid's order every tile of rows read every position's input again from beyond it (a piece's
  products of 1,354 positions 1,032 to 407 ms; the code prompt read at 526 tok/s where it was 398); a
  short run of 2 to 8 positions has products of its own shapes, where it computed 8 positions
  whatever its length (a pass of 2 positions 13.4 to 10.2 ms, of 4 15.9 to 13.2); and down, the VRAM
  experts' second kernel, reads its slots before its loop and takes 8 threads to a Q6_K row of 512.
  A step's kernels run at their memory's rate plus some 2 µs a dispatch (`results/archive/writing-history.md`,
  "The second pass").
- Ornith-1.5-122B (`qwen35moe`) runs exactly on the same path, its experts in three tiers: VRAM and
  RAM hold some 5,650 of its 12,288 and the rest are read from the drive when a token picks them.
  All 2,592 picks of the lab's check file and a KL of 6.2e-11, a step and a batch to the bit; 10.07
  tok/s written after the code prompt and 12.28 after the prose prompt, exact, where llama.cpp's
  Vulkan build writes 2.2; never waiting stands in for 10 to 18% of the picks and is not offered for
  it. `KEYHOLE_SSD_LOG` records each read's own bytes (a file of K-quants has matrices of two sizes)
  (`results/archive/ornith.md`, "The engine on the 122B"). Served from the launcher word `ornith-122b` and the
  app's mode, with its own vision part.
- Prompts in pieces of up to 1,024 positions; pieces of 512 or more compute their experts on the
  GPU expert by expert. With `KEYHOLE_LEND=N` (off unless set, and set by no launcher word) pieces of
  up to N positions, whose rows lend their room to experts while no long piece runs: a 1,354-token
  prompt read in 10.2 to 11.2 s for 14.2 to 15.9, but the reply after it slower than replies differ
  among themselves, 3.7 to 6.0% in exact mode (`results/reading.md`).
- Two long pieces of a prompt go through the layers together, the GPU running one piece's layer
  while the CPU computes the other's experts, and the drive reading a layer's experts once for
  both: a 12,500-token prompt in 69.5 to 71.8 s for 91.6 to 94.4 (`KEYHOLE_PAIRS=0` reads them one
  after the other; `results/reading.md`, "Two pieces a layer at a time").
- Qwen4-35B-A3B (`qwen4exp`, unsloth's Q8_0 GGUF) on the same engine, exact and never waiting, with
  its drafting head, from the launcher words `qwen4-35b` and `qwen4-35b-exact`: the lab's picks on
  the gate's prompt, and 78 to 80 tok/s on the code reply in exact mode with the head
  (`docs/qwen4-35b.md`, `results/writing.md`); 67.4 and 75.5 tok/s in two sessions in the app, in
  exact mode. It sees
  pictures through its F16 vision part, its rows the lab's to 2.1e-5 (`docs/qwen4-vision.md`, section
  14), in the app and the launchers' served words.
- Qwen4-35B-A3B with its experts in 4 bits, the launcher word `qwen4-35b-q4` and the app's "Exact,
  4-bit experts": a file made once from the 8-bit one by llama.cpp's `llama-quantize` (the experts in
  IQ4_NL, everything else as it was). VRAM holds about half of the experts and serves 86 to 93% of a
  token's picks; 98 to 120 tok/s on a 600-token reply for the 8-bit file's 66 to 77, the most likely
  token the 8-bit file's at 97% of the positions (`docs/qwen4-35b.md`, section 9).
- unsloth's own GGUF files of Qwen4-35B-A3B, UD-Q4_K_M, UD-Q5_K_M and UD-IQ4_XS, exact to each
  file: experts by layer in Q4_K, Q5_K, Q6_K and IQ4_XS (Q5_K and IQ4_XS new beside the K-quants'
  kernels, on the CPU and the GPU), some fixed weights and the output in K-quants, the embedding in
  Q5_K, the n-gram table in IQ4_NL or Q5_1. The lab's picks and a KL of about 1e-9 on each file; on
  the code reply 138, 135 and 140 tok/s with the 4-bit word's settings; UD-Q5_K_M half as far from
  the 8-bit file as the 4-bit-experts file by the KL (`docs/quants.md`, `results/files.md`). No
  launcher word starts them yet. Then the XL files, UD-Q4_K_XL, UD-Q5_K_XL and UD-Q6_K_XL, exact
  too (the embedding in IQ4_NL, experts with Q6_K gate and up), each nearer to the 8-bit file than
  the file of its name without XL; like for like 19 to 21% slower than the 4-bit-experts file, the
  CPU's K-quant experts slower a byte than IQ4_NL's in a pass of several positions.
- The CPU's K-quant experts: a few rows side by side and Q4_K's and IQ4_XS's weights by lookup, the
  same bits; from RAM within 10% of its rate for one and two inputs, up to 18% sooner for three and
  four. In the engine 2% on UD-Q4_K_XL and nothing measurable on the other files, whose CPU experts
  are mostly of one input: what they lose is how many picks fall to the CPU (like for like 11 to 22%
  slower than the 4-bit-experts file, UD-IQ4_XS 1% faster). The same kernels on AVX2 with FMA and
  F16C for a CPU without AVX-512, the same bits; `KEYHOLE_SIMD=avx2` or `scalar` takes a lower path
  than the CPU has, to check one (`results/files.md`).
- The 8-bit words of Qwen4-35B-A3B set `KEYHOLE_WARM=64` and `KEYHOLE_HEAD_LIST=65536`: 77.3 tok/s
  for 66.5 after a session-like prompt, the same model and mode.
- Drafts copied from the context beside the head's, wherever a pass writes exactly
  (`KEYHOLE_LOOKUP=0` turns them off): up to 7 a pass, as far as a guard that counts how often such
  copies were kept lets them go. On Qwen4-35B-A3B's 4-bit file a file written again with a change
  ran at 239.8 tok/s for 125.4 and an edit's old text at 245.4 for 131.0 (7.4 and 7.5 tokens a
  pass); the prompts of record as fast as before (`results/drafting.md`, "Drafts copied from the
  context"). `engine tokens MODEL @FILE OUT.bin` makes a prompt file from a text.
- The ninth kernel pass, at Qwen4-35B-A3B's shapes (`results/writing.md`): the VRAM experts'
  gate and up ask for a thread's whole walk at once, runs of 2 ask ahead in their products, runs of
  5 and 6 take the 2-position products' kernel; the same bits. With copied drafts, the 4-bit word
  wrote the code reply at 129.9 tok/s (7.70 ms a token) and a scripted Claude Code session at 152.2
  tok/s, where the engine of the evening before wrote 123.8 (`results/writing.md`).
- The tenth kernel pass: a step's or short run's mixer in one kernel, the router's picks sorting as
  many places as there are experts, runs of 7 and 8 on the 4-position products' kernel (about 1.5%
  on Qwen4-35B-A3B's 4-bit word). A draft step's commands are encoded while the step before runs
  (`KEYHOLE_HEAD_AHEAD=0`: as before); `KEYHOLE_HEAD_PROFILE` times a draft step kernel by kernel.
  The same bits.
- A prompt's read on Qwen4-35B-A3B's 4-bit word 483 → 669 tok/s, Flash-Next's code prompt 172 → 188:
  the VRAM experts of a piece by expert in blocks with the halving spread, a batch's products in
  rows of 4, the moves after a piece's layer no longer waiting for the GPU first, and the n-gram rows
  taken just before their layer, a repeated row read once (`results/reading.md`). The same bits.
- Between two passes: the next step's commands a checking run did not use are let go after the run's
  first submission, not before it (0.15 ms a pass); with `KEYHOLE_TABLE=1`, which the Qwen4-35B-A3B
  words set, exact mode keeps the embedding table in RAM as never waiting does, and a pass's rows
  are not read from the drive first. The server's count of drawn tokens that were the most likely
  one takes the sampler's own, not a second pass over the logits.
- The vision encoder reads F16 matrices as stored, as it reads BF16 ones: the same bytes on
  Flash-Next's pictures, with 576 MB of its weights in RAM where they took 845.
- A piece's dense products (Qwen3.8-Flash-Next's Q8_0, IQ4_NL and bf16, its head's Q4_0, the
  Ornith-1.5 routers) take their workgroups in blocks that the card's L2 holds, and give each output's
  halving to one thread where a matrix is narrow, with the same bits: a piece of 1,024 positions on
  the GPU's clock 56.0 → 44.1 ms a layer up to the picks, its products alone 1,685 → 1,089 ms. A
  prompt reads no faster for it on this PC: the drive is busy 94% of the code prompt's read (56 GB
  at 3.39 GB/s) and takes the time back (86.0 → 87.0 tok/s; 10,000 tokens at 116.8 → 117.9).
  `KEYHOLE_TIMES` splits a piece's CPU lap into the drive's waits, computing and `settle`
  (`results/writing.md`, the seventh pass).
- The model's sparse attention past 2,050 positions (its indexer), and contexts of up to 131,072
  positions whose room in VRAM is taken from the experts only as the context fills.
- Checkpoints of the recurrent state (up to eight, in RAM), so that a prompt that differs from the
  context is read on from the latest checkpoint before the difference; one is kept where the system
  text and the tools end, so a new conversation's first request read 19 tokens in 0.81 s where it
  read 1,526 from zero in 17.29 s.
- The model's drafting head (`--head`): the same text as without it, shown at temperature 0 with
  the experts held still. Drawn as the server draws, exact mode gains 3 to 10% on two replies and 6%
  in a scripted session; the never-waiting mode loses 3% and 20% on a code reply and 23% in the
  session, so only `qwen-exact` uses the head (`results/drafting.md`, section 14). `engine run` draws
  as the server does with `--temperature`, `--top-p`, `--top-k` and `--seed`.
- Pictures (`--vision`): the model's vision encoder, up to 1,024 tokens a picture; Windows' decoder
  takes PNG, JPEG, GIF, BMP and TIFF, and PNG and JPEG were tested.
- Ornith-1.5's vision parts (`mmproj-Ornith-1.5-35B-BF16.gguf`, `mmproj-Ornith-1.5-122B-BF16.gguf`):
  Flash-Next's encoder in BF16 with rows of 2,048 and 3,072, which the encoder now reads, the width
  from the file and each matrix as stored. Its rows are 4.8e-6 to 2.4e-5 from the lab's 32-bit
  reference on four test pictures, and the reference is as near to llama.cpp's as llama.cpp's two
  backends are to each other; Flash-Next's rows are the bytes they were. The 35B-A3B's text model
  takes them at a picture's places with its M-RoPE positions, exactly as the lab's reference does
  (KL −1.8e-10 on an OCR prompt the model reads right); prompts with pictures render as llama.cpp's
  server and mtmd render them on both files (8 of 8). Served for the 35B-A3B (above;
  `docs/qwen4-vision.md`, section 13).
- Lighter weights behind switches that are off by default (`KEYHOLE_IQ4`, `KEYHOLE_KV16`):
  experimental, and not the same bits.
- A load leaves `KEYHOLE_SPARE_GB` of VRAM to other programs (0.5 unless set), and waits up to ten
  seconds for a card that an engine which has just ended is still giving back. An engine asked to
  stop (by the file `KEYHOLE_STOP` names) ends between its GPU submissions: ended in the middle of
  them, a writing engine made Windows reset the GPU's engine 2 times in 4, asked first 0 times in 10
  (`results/placement.md`).
- Switches that only record, for studies: `KEYHOLE_SCORES` (the router's best experts, a file) and
  `KEYHOLE_BUDGET` (VRAM's budget and use, a line a second).
- gpt-oss-120b and gpt-oss-20b, exact and never waiting, kept working under their gates.
- Ornith-1.5-122B and Ornith-1.5-35B-A3B (`qwen35moe`), their text side only: the file's architecture
  picks Qwen's format and the file's template, told by its text, rendered natively beside
  Flash-Next's in one renderer (every fixture request as llama.cpp's server renders it from the
  file); their vocabulary is Flash-Next's (329 of 329 texts); their replies are read by Flash-Next's
  reader, the form of a call being the same; and the file's sampling is taken (`results/archive/ornith.md`,
  "The engine's text side"). The 35B-A3B is served since (above).
- The experts' products in IQ4_NL and Q8_0, and the choice of the most likely token, run with AVX2,
  FMA and F16C where the processor has no AVX-512, with the AVX-512 kernels' bits (the same 16 lanes
  as two vectors of 8, added in the same order); `KEYHOLE_SIMD=avx2` or `scalar` forces a lower path.
  On the reference PC, forced, the gates kept their hashes and the 4-bit Qwen4-35B-A3B wrote 134 to
  136 tok/s for 142, Flash-Next's default mode 61.8 for 63.7 (`results/cards.md`).
- The eleventh to fifteenth kernel passes (`results/writing.md`), each with the same bits: the
  head's first draft step runs behind a pass's output, on the token a greedy pass would write next
  (`KEYHOLE_GUESS=0` and `KEYHOLE_BEHIND=0` turn them off); a run's delta rule is held in registers
  and its write-backs are asked for at once; the router's picks find their best by ranks in blocks
  and merges, not by a sort of every place. On Qwen4-35B-A3B's 4-bit word, the fourteenth pass wrote
  the code reply at 137.7 tok/s for 134.4 and the session-like reply at 119.0 for 115.6, and the
  fifteenth 137.1 for 135.1 and 117.3 for 116.5, each against the engine before it, in one sitting.
- Qwen4-35B-A3B's uncensored copy (OpenUncensored's 8-bit file) runs in the 4-bit-experts layout,
  exact, with the stock model's drafting head and vision part: 138.5 and 139.9 tok/s on the code
  reply (`qwen4-35b-unc`; `results/files.md`, "An uncensored copy").
- The launchers and the app's starts take unsloth's files and the uncensored copy by words of
  `chat.sh` (`qwen4-35b-iq4xs`, `-q4km`, `-q4kxl`, `-q5km`, `-q5kxl`, `-q6kxl`, `qwen4-35b-unc`,
  `qwen4-35b-unc-q8`), each exact to its file with the drafting head.
- Past 131,072 positions of context the 35B's keys and values are held in 16 bits
  (`KEYHOLE_KV16=1`, set by `chat.sh` there), which moves exact mode's output: at 120,000 positions
  the same most likely token at 95.2% of positions, KL 8.3e-3; the experts a full context's keys push
  out of VRAM are counted in the RAM a start locks (`results/writing.md`).
- The shed of stale steps (`KEYHOLE_SHED`) is off by default, in `code.sh` and in the app (2026-12-05):
  making room this way lowered the quality.
- A negative result: keeping a long context's old keys and values in RAM, exact, shortens a pass by
  5% at 230,000 positions (15.5 to 14.7 ms) and lengthens it at 96,000 (20.7 to 21.4 ms); on balance
  no gain, left on its branch (`docs/negative-results.md`, "A long context's old keys and values in
  RAM").

### The server (`engine serve`)

- OpenAI's chat completions and Anthropic's Messages API on 127.0.0.1, with streaming, tool calls
  and pictures, one request at a time. Requests from web pages (an `Origin` header, or a `Host` that
  is not this PC's) are refused.
- Only what is new in a request is read; the model's own turns are kept as it wrote them.
- A cap on thinking by effort (low 1,024 tokens, medium 2,048, high 4,096, xhigh 8,192, max 16,384,
  and at most half of a reply's room); the app offers all five, and gives a reply at xhigh and max
  twice its cap, up to half of the context.
- A guard against a reply that only repeats itself, for every model served: 600 tokens in a row each
  the token up to 200 before them close Qwen's thinking as its cap does, and 2,000 with a period of
  up to 400 anywhere else end the reply as its limit does (`length`, `max_tokens`). Exact repeats
  only; on unless `KEYHOLE_LOOP_GUARD=0`.
- Stale parts of a session's history leave the prompt from a mark on (`--shed MARK`): the reasoning,
  long arguments and long results of all but the newest steps, for any client; off unless the flag
  is given (a mark of 0 is none), and given by `code.sh` for Qwen3.8-Flash-Next. The newest steps
  stay whole, four at most and only as many as leave 4,096 tokens or fewer out of their short form
  (`--shed-whole-tokens`), the newest one whatever it holds: in a session of 149 requests in the app
  nine sheds read 146,503 tokens again, 76% of them the four steps each left whole, and by that
  log's arithmetic the bound reads 78,023 again (`lab/session_log.py LOG --rules`). A shed that would
  free less than an eighth of the mark is not taken, and the short form says that the model read the
  text in full then. A long argument of a short step shows as `…`, and the note that says what it
  stands for heads the call's result; a call the model writes with `…` as a line or with one of the
  server's notes is never sent, and the model writes on after a short answer of the server's (the
  model had copied the note into 5 of 23 calls of a real session: `results/clients.md`, "The
  server's note in a new call").
- Tool calls that the model writes in other shapes than its template's (JSON in the wrapper, a
  parameter's tag as the opener, a call without its wrapper, and more) are read,
  each only for a tool the request declares, and counted in the log; a call without its wrapper
  counts only where the turn ends after it, so an example quoted in an answer is not sent as a call.
- A tool call that the reply's limit would cut is ended whole, for a tool that declares it can take
  such a call. A call whose value may have been cut at a closer it quoted goes out with arguments
  that are not JSON, so that no client runs it.
- A log of counts and seconds; words only where `KEYHOLE_TEXT` asks for them, and a refused
  request's line is its kind and counts, never its message.
- `GET /v1/models` says the model's context and whether it sees pictures.

### Around it

- The Keyhole app (`Keyhole.cmd`): one window that starts, stops and restarts the engine, with a
  start screen and the engine's screen, each kept to the window; Claude Code can be opened from it
  in a terminal on the same engine. The start screen holds the model's mode, the effort and the
  context as a list each on one line, the folder, where the experts will sit, and the settings: the
  four most reached for in view (whether the model asks, the MCP server, the RAM, a LoRA adapter),
  the others folded away as a ledger, a group a line. A setting that a mode's engine does not take is
  left out of that mode's start, kept for the modes that take it, and named under the mode on the
  start screen: one rule gives what each setting's row says and what a start passes (a LoRA adapter
  set for Qwen3.8-Flash-Next no longer stops a start of Ornith-1.5, and `qwen-lean`'s lighter
  weights no longer reach the other Flash-Next modes). A conversation with nothing said yet moves
  with the tools when a start names another folder, so its first message is no longer shown as
  "held" in the folder the window opened in. A command the model runs that leaves something in the
  background (a web server started with `&`) comes back when the command itself ends; the tool's
  call had waited for the background job, and a server kept a session from going on.
- Each conversation keeps the engine's log lines of its turns beside its file (`ID.log` in the
  chats folder: each engine start's own lines first, and the host's line of each turn), so that a
  restart of the engine, which empties `results/cache/code.log`, loses none of them; deleting the
  conversation deletes its log. Qwen4-35B-A3B's modes take a context of 262,144, with the
  attention's keys and values in 16 bits there: in 32 they would take 10.7 GB of VRAM. Not yet
  measured on a load.
- The right bar and the Engine screen show the engine's memory from its load on, before any reply:
  VRAM and RAM, each a bar of the engine's part, the other programs' and what is free, by Windows'
  own counts taken every 5 s (the process's working set, its dedicated VRAM and the card's in all;
  `app/pc.mjs`), with the experts each holds and those on the drive; and this PC's parts (the GPU and
  its memory, the CPU, RAM, the drive's rate at the load). One reading of a load's lines serves the
  app and the page (`app/engine/load.mjs`); RAM's experts are counted as RAM holds them (no more than
  VRAM leaves), where the bar said RAM's room. Before the first reply the bar gives the mode's speed
  from the records. The dark look's grounds are a step lighter.
- The app's look made strict: one type scale (11, 12, 13, 15, 18, 26) and one set of corners; one lamp,
  a dot with its word (the lamp of a question had taken the question card's own class name and was
  drawn as a large diamond). The places are one switch on top of the left bar (Chat, Engine, Models);
  Open in Claude Code is in the top bar, and what runs there opens the Engine screen. The right bar in
  the order it is looked at, a fact a line where chips wrapped. Replies at 15 px, a run of tool calls
  as one card, the folder by its name, a question's buttons in their order of safety. The Engine screen
  has four figures across, the speed of each reply on a scale with its axis, the log folded, and the
  right bar folds away while it is shown. The Start page's modes are cards under their models, the
  experimental ones folded, and Start stays in view. The Models screen in the same manner: a card a
  model under its name, its state a dot and a word, a file a row (what it is, its name, its size), the
  folder under the title and **Change folder…** beside it, and the two cards side by side where there is
  room, so that every model's button is in view at the window's first size; its buttons no longer take
  the Start page's foot, which stays in view, and so stuck to the window's foot in each card.
- The app in narrow windows and the light look, after pictures of every screen in both looks at 1240,
  760 and 480 pixels (`app/tests/preview.mjs`, which now also lists any text under 4.5:1, any text cut
  with no sign and any control past the window's edge): with no engine running, or on the Engine screen,
  a window of 760 pixels or less drew the screen in a column of 236 pixels (the left bar's, which had
  folded away); the placeholders ("default", the message box's) were 3.5:1 in the dark look and 4.2:1 in
  the light, now 5:1 or more; the folder's chip over the chat no longer loses its name to a long title; a
  mode's name wraps in a narrow window where it was cut; the shelf's three tracks are of one length, as
  one scale must be. `Keyhole.exe`'s window can be made no smaller than 480 by 560.
- The Start page as one list of model, file and mode, with downloads and defaults from this PC: under each
  model its files by their published names (one catalog, `app/models/catalog.mjs`: a file's shards with their
  paths, sizes and SHA-256, its packing in a line, its modes), each with its size, packing, state (on this PC,
  download, progress, pause, made here, being checked) and modes as the choices; no speed estimates. Files
  added: unsloth's UD-Q5_K_M, UD-Q4_K_M and UD-IQ4_XS of Qwen4-35B-A3B (exact, as the 4-bit-experts file runs),
  OpenUncensored's 8-bit file; the XL files listed greyed while the engine is checked on them. The engine
  starts from a file and a mode (`app/engine/modes.mjs`, the flags by the file's kind), each pair a word of
  `chat.sh`'s, which gains `qwen4-35b-q5km`, `qwen4-35b-q4km`, `qwen4-35b-iq4xs` and `qwen4-35b-unc-q8`; a kept
  word is the same file and mode. From this PC's RAM and GPU (`app/fit.mjs`): the RAM to lock, the VRAM, the
  longest context in 32-bit keys, reckoned once (at the first run they become the settings: every field shows a
  number, a default one dimmer; the RAM's row offers the figure where the RAM set leaves a chosen file's experts on
  the drive; the RAM counts the experts a full context's keys push out of VRAM), a mark on each file ("fits this PC", or "reads N GB from the drive") and two
  tags among the files that fit: "fastest" (the like-for-like times of results/files.md) and "nearest the 8-bit file" (the
  lowest KL). unsloth's UD-Q4_K_XL, UD-Q5_K_XL and UD-Q6_K_XL, exact (`qwen4-35b-q4kxl`, `-q5kxl`, `-q6kxl`; 16, 17 and 17 GB). A shard two files share is fetched once and hard-linked;
  the Models screen checks a file by its SHA-256 and deletes one.
- The GPU's resets in the app: at each start of the engine, for the time since its last look, and when
  an engine ends by itself, the app reads Windows' record of the display driver's resets without admin
  rights (`app/resets.mjs`: the System log's event 4101, and Windows Error Reporting's `LiveKernelEvent`
  reports with code 141 or 117, a report sent again counted once) and tells each reset once, with its
  time to the second: a line in the engine's log and so in the conversation's, under the engine's end on
  the Start page, and on the Engine screen. On the project's PC the reports had the resets and the
  System log had no 4101.
- `Keyhole.exe` (`app/native`, Tauri 2 on WebView2): the app in a window of its own, in place of the
  Edge window, around the same host and page. It starts the host with no console, opens Windows' own
  folder and file dialogs for the page (no PowerShell 7 needed for them), opens a reply's links in the
  default browser, runs once at a time, and when it is closed lets the host stop the engine and end.
  WebView2 draws without the GPU and runs no extension, as the Edge window did; it takes fewer
  processes and less memory than the Edge window (`results/clients.md`, "What the app's window and host
  take"). `node app/main.mjs` still opens the Edge window, and `Keyhole.cmd` with it.
- `code.sh` (Claude Code on the engine, started with `--bare`), `chat.sh`, `serve.sh`. Their words
  for Qwen3.8-Flash-Next: `qwen` (the default), `qwen-exact`, and, experimental, `qwen-lean`,
  `qwen-fixed8` and `qwen-q8` (`docs/modes.md`); for Ornith-1.5, `ornith` and `ornith-122b`, both
  exact, the 122B with 26 GB of RAM for experts and its warm-up's tracked twin. The scripts and the app
  leave 1.2 GB of VRAM to other programs, and ask an engine to stop before they end it.
- Three tools for Claude Code (`code-tools.mjs`): a file writer for the working folder, web search
  and web fetch.
- Keyhole's own chat window (`chat/`, `docs/chat.md`): a page in a window of its own and a host that
  runs the model's tool calls (read, write, edit, commands, search, the web) and asks first where
  `SECURITY.md` says; a change the file tools made can be undone; the app offers it beside
  Claude Code. A status line over the message box says what the turn does, its time and its tokens;
  the engine's figures stand in a panel of the side bar; the page follows the end only while the
  reader is there.
- The app's page, after a review: an undo in a conversation that went on after the engine was
  started again puts back the file of the row it was asked on (the engine numbers its calls anew at
  each start; the host now gives each call an id of its own); an Esc that closes a picture no longer
  stops the reply too; a thinking cut off by a stop says "Thought"; the left bar, the right bar's
  card and the Engine screen are no longer drawn again under a focused row, a "Delete?" or a
  half-typed folder; the Start page takes one column wherever its middle is narrower than 860
  pixels (at the window's first size with the engine running, the effort's "max" was under the
  settings); a host that does not answer, a picture that cannot be read, a copy the clipboard
  refused and a folder dialog that failed are said, no longer silent.
- One MCP server for the chat window and for Claude Code (`chat/mcp.mjs`): the app's setting "MCP
  server" picks a stdio server of Claude Code's configuration by name, and `KEYHOLE_MCP` gives the
  same one to Claude Code through `code.sh`. A server whose tool definitions are 24,000 characters
  or fewer is offered as it is; a larger one through three tools that find, describe and call its
  tools (one of 263 tools: 316,471 characters of definitions offered in 1,248). In the chat window
  every call is asked first, as a command is; Claude Code asks by its own rules.
- The lab (`lab/`): the 32-bit reference, the studies of every record, and a simulator of the tier
  rules (`lab/sim.py`); `lab/qfixed8.py` takes `KEYHOLE_FIXED8`'s 0.38 GB from the publisher's 8-bit
  file by range requests, checked by its SHA-256.
- Probes of the PC (`rigprobe/`, `ssdprobe/`, and `engine/src/bin/vramtake.rs`, which takes the
  GPU's memory in steps beside an engine) and a kernel benchmark (`engine/src/bin/kbench`).
  `ssdprobe` times reads by size (neighbouring matrices read together, as one read or each into a
  place of its own, and pieces of one), within a span of the file or a fresh copy of it (`--span`,
  `--copy`, `write`), and builds against the store as it is; `ssdprobe/ssdlog.py` says how long the
  drive stood idle within each part of a run.
- Documents: setup, architecture, modes, benchmarks, limits, negative results, prior art, and the
  records of every measurement (`results/`), among them studies whose answer was no: reading experts
  ahead by the router's runners-up (`results/archive/placement-history.md`), the drafting head in the
  never-waiting mode (`results/drafting.md`, section 14), and reading an expert's neighbours in the
  file together, which halves the drive's rate on Flash-Next's file as it lies on the drive, where
  a fresh copy of it reads twice as fast (`results/placement.md`, "The drive by read size").
- Setup: the model's large file written anew in order after its download (`docs/setup.md`, step 4).
  On the project's drive a prompt then reads at 145 to 147 tok/s where it read at 85 to 93, a
  never-waiting reply writes at 48 tok/s for 43 to 46 and an exact one at 31 for 21 (40 with its
  drafting head, for 25), with the same bytes (`results/placement.md`, "The file written anew": 137
  and 47.6 two hours later; gpt-oss-120b's file gained as much, the 8-bit file did not need it).
  A prompt's piece of 1,024 positions is still the drive's after it: busy 95% of the piece at 5.7
  GB/s, so a faster GPU or CPU could give it 5% at most (`results/writing.md`, the eighth pass).
  `refresh.sh WORD` does it in one command for each of a launcher word's files over 1 GB, safely: it
  holds the rig, refuses when space is short, compares the copy byte for byte before it takes the
  name, and keeps the old file as `.as-downloaded` unless told `--delete-old`. Every load says the
  rate the drive gave its reads (`the drive: ... GB/s`), and the app's look at this PC says when the
  last load's was under 4 GB/s, with that command.
- `rig.sh`: a job's timers no longer hold the caller's pipe open, so a call whose output is piped
  returns when its job ends, not at its time limit.
- The app's preview pane, its first part: the files the model writes and edits, beside the chat
  (`docs/app.md`, "Files beside the chat"). The right bar has a switch, Engine and Files: the files the
  conversation changed, newest first, with what happened last and when, and those it only read, folded.
  **Open** on each write's and edit's row opens the file in the pane, between the chat and the right bar,
  with a divider whose width is kept; the left bar folds to its signs and the right bar to a strip while
  it is open, and Esc closes it. **Code**: the text coloured and numbered, Wrap and Copy, following the
  end while the model writes it; read only until **Edit**, then Save (Ctrl+S) and Cancel (Esc), which
  asks first where changes would be lost; a save never goes over a change it has not seen: where the model
  changed the file meanwhile, the pane says so and offers Keep mine or Take theirs. **Changes**: each write
  and edit of the conversation's and each save of yours as a line diff of its own (`app/web/diff.js`),
  unified or side by side, and **Undo this edit**, which asks first where later changes would go with it or
  the file would be removed. The host keeps each change's text before and after (up to 1 MB), and the
  model is told of a save or an undo with the next message. Files over 1 MB, binary files, files outside
  the folder and files through a link out of it are not shown.
- The preview pane's live preview: a page of the folder with its CSS and scripts, run in a frame from a
  second server of the host's (`app/host/preview.mjs`: 127.0.0.1, a port and a random path of its own, read
  only, the folder alone, no part with a leading dot), sandboxed with scripts alone, so it cannot reach the
  app; Sandboxed and Network on say so. It is loaded again when a file of the folder changes (the host
  watches the folder, `app/host/watch.mjs`), its errors and warnings counted under it (a short script the
  server puts before the page's own sends them to the app's page alone, and gives the page storage the
  sandbox refuses it), at desktop, tablet and phone widths. Markdown is drawn as replies are, SVG and
  pictures as pictures. The model's tool Show opens a file there (never asked, once a reply, without the
  focus), offered while the setting "Let the model open the preview" is on, and the system text names what
  the person can preview. The right bar stays beside the chat with no engine running, so a conversation's
  files open without one; the Edge window asks before it closes with an edit not saved.
- The preview pane's third part: **Preview** on a reply's code blocks of HTML, SVG and Markdown, each in a tab of
  its own (a page served from the app's memory by the preview's server, in the same sandbox, its relative
  addresses the folder's files); JSON pretty-printed, CSV and TSV as a table, a PDF in the browser's own viewer.
  **Network on** is a switch: off, a page and an SVG are served with a content security policy of the
  preview's server alone, so that a page cannot send the folder's files elsewhere (one that goes to another
  address itself still can). `Keyhole.exe`'s close button asks the page first and waits while the person is
  asked about an edit not saved, or 3 s for a page that does not answer (`app/native/src/window.rs`; checked by
  `cargo check`, not yet run). A conflict under an edit names the model once the conversation's record of its
  change has come, which the folder's watch can tell of first.
- The app's settings are a place of their own, **Settings**, the fourth in the left bar's switch (`docs/app.md`,
  "Settings"): a card a group in two columns, each setting with two lines of what it does, the settings the
  chosen start does not take folded at the end, and **Find a setting**, a filter by name or words (`/` or Ctrl+F,
  Enter to the first found, Esc to empty it). The Start page keeps what a start needs beside the files, pinned
  while they scroll: the effort, the context, the RAM (the same field and note as in Settings), the folder and
  **All settings**. Its list is shorter: only the chosen model's files open, the other models a line each with how
  many of their files are on this PC; in a model, the files on this PC first, a download on its way and the chosen
  file, the rest folded under "N more to download". The settings card was at the foot of the Start page, below
  the window's first size.
- The Start page lists only the model files on this PC (a Model list, then its modes with a line of what each
  does), and says "No models detected" with **Go to Models** where there are none. The Models screen is in the
  catalog's order (Qwen4-35B-A3B, its uncensored copy, Qwen3.8-Flash-Next), downloads each file with Pause,
  Resume, Cancel and Retry, checks each shard by its SHA-256, and says how a file made on this PC is made
  (the IQ4_NL-experts file, the head's 4-bit copy). This PC's defaults (RAM, VRAM, context) are reckoned at the
  first run (`app/fit.mjs`); an earlier build's function of that name never ran, and now does.
- The records and lab scripts of the models the engine no longer runs moved to `results/archive/` and
  `lab/archive/`, each folder with a README, and every reference to them was fixed. `docs/check-links.mjs`
  checks every relative link and anchor of the repository's Markdown files as GitHub reads them
  (`node docs/check-links.mjs`). The README opens with a banner (`assets/banners/keyhole/`), and its
  numbers table and its model files section cover both families.

### Known limits

One PC, Windows only, one request at a time, a full context slower than an empty one, no task
answered with any of the models' files or `qwen-fixed8` (so which file answers better is not
known), and a mode writing code better or worse than exact not tested: `docs/limits.md`.
