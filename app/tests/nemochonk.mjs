// NemoChonk-Nano in the app, a family in exact mode alone: `node app/tests/nemochonk.mjs [DIR]`. First by the app's own
// modules: its entry in the catalog, its start's command line word for word, the app's and chat.sh's; that no setting, switch
// or variable of the other families reaches it, and none of its files reach them; and what it takes on PCs of several
// sizes. Then on the page, in a browser without a window, with the scripted engine: the Start page, the Settings and the
// running engine of such a start, which say nothing of picks stood in for and list no setting that it does not take. While
// the catalog has the file as one being checked, nobody can start it: the page's part then runs a copy of the app whose
// catalog has that mark taken out. No model, no outside request. With DIR, pictures of those screens go there.
import "./pc32.mjs";
import assert from "node:assert";
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { shellEnv } from "../app.mjs";
import { APP, KEYHOLE } from "../common.mjs";
import { advice } from "../engine/advice.mjs";
import { WORDS, plan, served } from "../engine/modes.mjs";
import { fit, fitHere, ramVars, vramShort } from "../fit.mjs";
import { FILES, KNOWN, MODELS, STARTS, bytes, longest } from "../models/catalog.mjs";
import { downloads } from "../models/download.mjs";
import { ADVANCED, SWITCHES, launch } from "../settings.mjs";
import { gitBash } from "../tools/run.mjs";
import { open } from "./browser.mjs";
import { removed, scratch, sparse } from "./scratch.mjs";

const WORD = "nemochonk-q4kxl", file = FILES.find(f => f.kind === "nemo"), others = KNOWN.filter(s => s.file.kind !== "nemo");
const GGUF = "models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", GIB = 2 ** 30;
const [head, eyes, ...more] = MODELS.find(m => m.id === file.model).extras, [HEAD, EYES] = [head, eyes].map(x => GGUF.replace(/[^/]+$/, x.shards[0].name));
delete process.env.KEYHOLE_NO_GPU; // for the engine's unit tests alone, set for every job on GitHub: the starts below are held to their variables, one by one
const box = await scratch("keyhole-nemochonk-");
let host = null, page = null;
try {
    // 1. The catalog's entry: the 4-bit file, of two parts and one mode, first of the model's six, and the drafting head and the vision file beside it. While it is being checked no start has its word, and
    // a download of it is refused.
    assert.deepStrictEqual([FILES.filter(f => f.model === file.model).length, file.modes, file.shards.length, bytes(file), longest(file, file.modes[0]), STARTS.some(s => s.word === WORD), WORDS.some(w => w.word === WORD)],
        [6, [{ word: WORD, name: "Exact" }], 2, 53382844864, 262144, !file.checking, !file.checking]);
    assert.deepStrictEqual([more, ...[head, eyes].map(x => [x.kind, x.folder, x.repo, x.revision, bytes(x)])], [[], ...[["head", 3530492736], ["vision", 3375479264]].map(([kind, size]) => [kind, file.folder, file.repo, file.revision, size])]);
    if (file.checking) assert.throws(() => downloads({ folder: () => path.join(box.home, "none"), tell: () => {} }).start(file.id), /is being checked on the engine: not offered yet/);

    // 2. Its command line, and the variables of its process: the two that every start has, and the conversations parked in RAM that every
    // exact one has. With its drafting head where that file is, whatever the context and unless it is off, and its vision file where
    // that is and unless it is off; else the start says what it lacks. Nothing else that the caller's environment holds of the others' switches adds a word or a variable, whatever files are
    // there; nor does a mark of the shed.
    const words = p => p.args.map(a => a.replaceAll("\\", "/")).join(" ");
    const bare = plan(WORD, {}, box.repo), ALL = ["HEAD", "VISION", "HEAD_LIST", "HEAD_SEEN", "HEAD_ROOM", "KV16", "KVRAM", "HALVES", "BAR", "TABLE", "WARM", "REJECT", "DEEP", "SURE", "SURE_DRAWN", "FEW", "MMA", "PARK", "SHED", "LORA"];
    assert.deepStrictEqual([words(bare), bare.env, bare.used, bare.without, bare.faster, bare.error], [`${GGUF} engine/fixtures/nemo-warm-1200.bin --ctx 32768 --ram-gb 24`, { KEYHOLE_SPARE_GB: "0.6", KEYHOLE_SAMPLING: "model", KEYHOLE_PARK: "2" }, [], [head.id, eyes.id], [], undefined]);
    const loud = { ...Object.fromEntries(ALL.map(name => [`KEYHOLE_${name}`, "1"])), KEYHOLE_CTX: "131072", KEYHOLE_RAM_GB: "21", KEYHOLE_SPARE_GB: "1.2" };
    const all = plan(WORD, loud, box.repo, ["--vram-gb", "7"], () => true);
    assert.deepStrictEqual([words(all), all.env, all.used, all.without], [`${GGUF} engine/fixtures/nemo-warm-1200.bin --ctx 131072 --ram-gb 21 --head ${HEAD} --vision ${EYES} --vram-gb 7`, { KEYHOLE_SPARE_GB: "1.2", KEYHOLE_SAMPLING: "model" }, [head.id, eyes.id], []]);
    for (const [env, uses] of [[{ KEYHOLE_HEAD: "0" }, [eyes.id]], [{ KEYHOLE_CTX: "262144" }, [head.id, eyes.id]], [{ KEYHOLE_VISION: "0" }, [head.id]]]) {
        const p = plan(WORD, env, box.repo, [], () => true);
        assert.deepStrictEqual([p.args.includes("--head"), p.args.includes("--vision"), p.used, p.without], [uses.includes(head.id), uses.includes(eyes.id), uses, []]);
    }
    assert.strictEqual(served(all.args, { KEYHOLE_SHED: "8192" }, 8080).slice(-4).join(" "), "--port 8080 --ctx 131072");
    // Nor is it told as another family by a models' folder that is named after one.
    assert.ok(!served(plan(WORD, { KEYHOLE_MODELS: "D:/Qwen4-35B-A3B" }, box.repo).args, { KEYHOLE_SHED: "8192" }, 8080).includes("--shed"));
    // Its own files are in no other start.
    for (const s of others) assert.ok(!/nemo/i.test(words(plan(s.word, {}, box.repo, [], () => true))), s.word);

    // 3. The settings, every one set away from its default: this start gets those that every start takes (the pictures' switch is one), those of every exact mode
    // and the drafting head's switch, and none that is for the other families; the others get what they got.
    const set = { saved: true, savedGb: 30, shed: 8192, shedWhole: 3, ramGb: 20, vramGb: 9, spareGb: 2, think: 1536, head: false, headNever: false, draft: 4, vision: false, waitHeaviest: 2, waitShare: 0.16, port: 8099, models: "M", lora: "F.gguf", lora35: "Q.gguf",
        switches: SWITCHES.map(sw => ({ name: sw.name, value: "1" })) };
    assert.deepStrictEqual(launch(set, WORD), { env: { KEYHOLE_RAM_GB: "20", KEYHOLE_SPARE_GB: "2", KEYHOLE_THINK: "1536", KEYHOLE_HEAD: "0", KEYHOLE_VISION: "0", KEYHOLE_PORT: "8099", KEYHOLE_SAVED_GB: "30", KEYHOLE_MODELS: "M", KEYHOLE_PARK: "1", KEYHOLE_SAMPLING: "1", KEYHOLE_SSD_LOG: "1" }, flags: ["--vram-gb", "9"] });
    assert.deepStrictEqual([...Object.entries(ADVANCED), ...SWITCHES.map(sw => [sw.name, sw])].filter(([, x]) => x.only?.words.includes(WORD)).map(([name]) => name), ["saved", "savedGb", "head", "KEYHOLE_PARK"]);
    for (const [word, lora, park, more] of [["qwen4-35b-iq4xs", "Q.gguf", "1", ["--draft", "4"]], ["qwen", "F.gguf", undefined, ["--wait-heaviest", "2", "--wait-share", "0.16"]]]) {
        const got = launch(set, word);
        assert.deepStrictEqual([got.env.KEYHOLE_LORA, got.env.KEYHOLE_SHED, got.env.KEYHOLE_VISION, got.env.KEYHOLE_HEAD, got.env.KEYHOLE_PARK, got.env.KEYHOLE_RAM_GB, got.env.KEYHOLE_THINK, got.flags], [lora, "8192", "0", "0", park, "20", "1536", ["--vram-gb", "9", ...more]], word);
    }

    // 4. chat.sh's word gives the engine what the app gives it: the same line, and the same variables (its engine here a
    // script that prints them).
    const spy = path.join(box.home, "spy.sh"), sh = (env, word = WORD) => new Promise(resolve => execFile(gitBash(), [path.join(KEYHOLE, "chat.sh"), word], { encoding: "utf8", env: shellEnv(gitBash(), { KEYHOLE_RIG_HELD: "1", ...env, KEYHOLE_ENGINE: spy, KEYHOLE_COMMAND: "serve" }) }, (error, out, err) => resolve([out, err, error ? 1 : 0])));
    fs.writeFileSync(spy, "#!/usr/bin/env bash\necho \"$*\"\nenv | grep ^KEYHOLE_ | grep -vE '^KEYHOLE_(ENGINE|COMMAND|RIG_HELD|MODELS)=' | sort\n", { mode: 0o755 });
    // In a models' folder without the drafting head and the vision file, which this checkout's own may have.
    const none = path.join(box.home, "none").replaceAll("\\", "/"), of = line => line.replaceAll("models/", `${none}/`);
    assert.deepStrictEqual(await sh({ KEYHOLE_MODELS: none }), [`serve ${of(words(bare))}\nKEYHOLE_PARK=2\nKEYHOLE_SAMPLING=model\nKEYHOLE_SPARE_GB=0.6\n`, "", 0]);
    assert.strictEqual((await sh({ KEYHOLE_MODELS: none, KEYHOLE_CTX: "131072", KEYHOLE_RAM_GB: "21" }))[0].split("\n")[0], `serve ${of(GGUF)} engine/fixtures/nemo-warm-1200.bin --ctx 131072 --ram-gb 21`);
    const there = path.join(box.home, "there");
    sparse(path.join(there, head.folder), { [head.shards[0].name]: bytes(head), [eyes.shards[0].name]: bytes(eyes) });
    const asked = async env => (await sh({ KEYHOLE_MODELS: there.replaceAll("\\", "/"), ...env }))[0].split("\n")[0].split(" --ram-gb 24")[1];
    const [drafting, seeing] = [["--head", head], ["--vision", eyes]].map(([flag, x]) => ` ${flag} ${there.replaceAll("\\", "/")}/${x.folder}/${x.shards[0].name}`);
    assert.deepStrictEqual(await Promise.all([asked({}), asked({ KEYHOLE_HEAD: "0" }), asked({ KEYHOLE_CTX: "262144" }), asked({ KEYHOLE_VISION: "0" })]), [drafting + seeing, seeing, drafting + seeing, drafting]);

    // ISTA-DASLab's files of the same model: each its own word and one file, started as the 4-bit file is, with the model's own drafting head and vision file.
    const gsq = FILES.filter(f => f.model === file.model && f !== file);
    assert.deepStrictEqual(gsq.map(f => [f.kind, f.modes, f.shards.length, longest(f, f.modes[0]), f.fit.sizes.reduce((n, [, layers]) => n + layers, 0), f.fit.sizes[0][0] === f.fit.slot]),
        ["iq3xxs", "iq3s", "iq2s", "iq2xs", "iq2xxs"].map(kind => ["nemo", [{ word: `nemochonk-gsq-${kind}`, name: "Exact" }], 1, 262144, 28, true]));
    for (const f of gsq) {
        const word = f.modes[0].word, line = `models/${f.folder}/${f.shards[0].name} engine/fixtures/nemo-warm-1200.bin --ctx 32768 --ram-gb 24`;
        assert.deepStrictEqual([words(plan(word, {}, box.repo)), words(plan(word, {}, box.repo, [], () => true)), (await sh({ KEYHOLE_MODELS: none }, word))[0].split("\n")[0]], [line, `${line} --head ${HEAD} --vision ${EYES}`, `serve ${of(line)}`]);
        // RAM keeps each expert at its own size without being asked, so more of them than slots of the largest would.
        const at = { ram: 32 * GIB, gpu: { bytes: 16 * GIB } }, got = fit(f, at);
        assert.deepStrictEqual([got.context, got.ram, got.rooms, ramVars(f, at, 131072), got.drive < fit(file, at).drive / 2], [131072, got.fits ? Math.min(21, got.need) : 21, true, { KEYHOLE_RAM_GB: String(got.ram) }, true], word);
    }

    // 5. What it takes, whose figures by PC are held to the engine's in nemo-fit.mjs: here what a load of this PC's own changes in them, and what a
    // start is told that has not the VRAM.
    const pc = (ram, card, more) => ({ ram: ram * GIB, gpu: card ? { bytes: card * GIB, ...more } : null });
    assert.deepStrictEqual([fit(file, pc(32, 0)).context, fit(file, pc(32, 0)).fits, fit(file, null).ram], [32768, null, null]);
    assert.deepStrictEqual([fitHere(file, pc(32, 16), 524288).full, ramVars(file, pc(32, 16), 65536)], [262144, { KEYHOLE_RAM_GB: "21" }]);
    // Other programs that hold less than the records' leave a load no more experts, and those that hold more take theirs.
    assert.deepStrictEqual([0, 0.55e9, 0.92e9].map(others => fit(file, pc(32, 16, { others })).loaded), [2760, 2760, 2760]);
    assert.ok(fit(file, pc(32, 16, { others: 3e9 })).loaded < 2200);
    // This PC's own last load of it stands in for the reckoning, with the engine's own count of those that stay.
    const own = fitHere(file, pc(32, 16), 0, { [`${WORD} 131072`]: { vram: 2772, stay: 1949, when: 1 } });
    assert.deepStrictEqual([own.loaded, own.lacks, own.seen], [2772, 14336 - 1949, 1]);
    // A card with no room for its parts, the context's keys and an expert a layer does not load it, and is said not to: 6 GB
    // at any context, 8 GB at 131,072. A load this PC has made is believed over that. No other family is said to lack VRAM.
    const short = (at, ctx) => { const { short, fits } = fit(file, at, ctx); return [short, fits]; };
    assert.deepStrictEqual([[4, 0], [6, 0], [6, 131072], [8, 0], [8, 65536], [8, 131072], [12, 131072], [12, 262144], [16, 262144]].map(([card, ctx]) => short(pc(64, card), ctx)[0]), [4, 2, 4, 0, 0, 2, 0, 1, 0]);
    assert.deepStrictEqual([short(pc(128, 6), 0), short(pc(128, 8), 0)], [[2, false], [0, true]]);
    assert.strictEqual(fit(file, pc(64, 6), 32768, { vram: 28, when: 1 }).short, 0);
    for (const f of FILES.filter(f => f.kind !== "nemo")) assert.strictEqual(vramShort(f, pc(32, 4), 131072), 0, f.id);
    // Out of VRAM: its load takes what the card gives, so no cap on its experts is offered, but a shorter context and other programs closed.
    const said = (card, context) => advice("Not enough memory left", { pc: pc(32, card), file, context }).says;
    assert.match(said(6, 32768), /takes 2 GB of VRAM more than this PC's card has\. It is too large for this card at any context/);
    assert.match(said(8, 131072), /takes 2 GB of VRAM more than this PC's card has\. Choose a shorter context, and start again\.$/);
    assert.deepStrictEqual([said(16, 131072), said(8, 49152), said(8, 32768)].map(s => s.slice(0, 62)), ["The GPU ran out of memory. Choose a shorter context, or close ", "The GPU ran out of memory. Choose a shorter context, or close ", "The GPU ran out of memory. Close the programs that use the GPU"]);

    // 6. The page. The app as it is, or its copy with the file no longer being checked.
    process.env.FAKE_LOG = path.join(box.home, "session.log");
    fs.writeFileSync(process.env.FAKE_LOG, ["loaded in 21.0 s: 2492 experts in VRAM, room for 6267 in RAM (locked)", "  drafting head: at most 3 tokens a pass, while its confidence stays at 0.85 or above; 86 of its 512 experts in VRAM", "  823 of the experts in VRAM are where a full context's keys and values go: they leave as it fills, one every 154 positions, and 1949 stay", "  VRAM: 14.73 GB used of a budget of 15.42 GB, keys and values for 131072 positions, batches of up to 1024",
        "serving NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002 on http://127.0.0.1:8080/v1, a context of 131072 tokens; unless a request says otherwise",
        "msg_1: 5000 prompt tokens, 0 kept, 5000 run in 20.00 s = 250.0 tok/s; 400 written in 10.00 s = 40.0 tok/s; finish_reason end_turn",
        "msg_2: 5600 prompt tokens, 5400 kept, 200 run in 1.00 s = 200.0 tok/s; 300 written in 7.50 s = 40.0 tok/s; finish_reason end_turn",
        "  the 400 tokens written before this prompt: VRAM 61.0%, RAM 37.5%, SSD 1.5% of their picks", ""].join("\n"));
    process.env.FAKE_LOAD_MS = "300";
    let app = APP;
    if (file.checking) {
        app = path.join(box.home, "app");
        fs.cpSync(APP, app, { recursive: true, filter: from => !/^(native|release|tests)([\\/]|$)/.test(path.relative(APP, from)) });
        const at = path.join(app, "models", "catalog.mjs"), text = fs.readFileSync(at, "utf8");
        assert.strictEqual(text.split(" checking: true,").length, 2);
        fs.writeFileSync(at, text.replace(" checking: true,", ""));
    }
    const part = name => import(pathToFileURL(path.join(app, name)).href), { start } = await part("host/start.mjs"), { store } = await part("settings.mjs");
    const settings = store(box.settings), models = path.join(box.home, "models");
    sparse(path.join(models, file.folder), Object.fromEntries([file, head, eyes].flatMap(x => x.shards).map(s => [s.name, s.size])));
    // Settings changed that it does not take: those of other modes are said to be left out, the never-waiting modes' are not named.
    settings.set({ models, mode: WORD, shed: 8192, draft: 5, waitHeaviest: 2, headNever: false });
    process.chdir(box.work);
    host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: true,
        claudeConfig: path.join(box.home, "claude.json"), app: { repo: box.repo, bash: gitBash(), settings, engine: box.engine } });
    page = await open(host.url + "/", box.home, { width: 1240, height: 860, motion: "reduce" });
    const out = process.argv[2] && path.resolve(APP, "..", process.argv[2]), field = name => `document.querySelector("[data-name=${name}]")`;
    const shot = async name => { if (!out) return; fs.mkdirSync(out, { recursive: true }); await new Promise(resolve => setTimeout(resolve, 400)); await page.shot(path.join(out, `${name}.png`)); };
    const go = name => page.run(`[...document.querySelectorAll(".place")].find(b => b.textContent.startsWith(${JSON.stringify(name)})).click()`);
    /** What the page holds, shown or folded, its titles too, that speaks of never waiting or of picks stood in for. */
    const NEVER = `[...document.body.outerHTML.matchAll(/.{0,60}(?:never[- ]wait|stood in|stand(?:s|ing)? in for|heaviest).{0,60}/gi)].map(m => m[0])`;
    const silent = async screen => assert.deepStrictEqual(await page.run(NEVER), [], screen);

    // The Start page: its one mode, its context, no row for an adapter, nothing it starts without, the smaller file that suits this PC better, and the experts that leave as the context fills.
    await page.until(`document.querySelector("[data-name=spread] .spread-source .fit")`, "the experts' row with this PC's figures");
    assert.deepStrictEqual(await page.run(`[${field("file")}.value, document.querySelector(".mode-one").textContent, [...${field("context")}.options].map(o => o.textContent), [...document.querySelectorAll(".form .setting")].map(r => r.dataset.key), document.querySelector(".mode-left").textContent,
        document.querySelector(".start-lacks")?.textContent ?? null, document.querySelector(".sp-leaves").style.width, /^Of 14,336: /.test(document.querySelector(".spread-source").lastChild.textContent)]`),
        [file.id, "Exactthis file's one mode", ["Auto: 128k tokens", "32k tokens", "48k tokens", "64k tokens", "96k tokens", "128k tokens", "256k tokens"], ["ramGb", "vision"],
            "Left out for this mode: Stale steps leave from (Qwen3.8-Flash-Next and Qwen4-35B-A3B only); Drafts a pass (The exact modes of Qwen3.8-Flash-Next and Qwen4-35B-A3B only).", "GSQ-RCO-IQ3_XXS is the file for this PC: a token of it seldom waits for the drive. See Models", "5.96%", true]);
    await silent("the Start page");
    await shot("nemo-start");
    // The Settings: what it takes, the drafting head's switch among it, with no fold of other modes' settings, and its own switches alone;
    // and "Tune this card", which can be pressed for its file.
    await go("Settings");
    await page.until(`document.querySelector(".settings-screen")`, "the Settings");
    const taken = Object.entries(ADVANCED).filter(([, item]) => (!item.only || item.only.words.includes(WORD)) && item.with !== "saved").map(([key]) => key);
    assert.deepStrictEqual(await page.run(`[!!document.querySelector(".others"), [...document.querySelectorAll(".setting[data-key]")].map(r => r.dataset.key).filter(k => !["look", "asks", "updates", "mcp", "tune"].includes(k)).sort(), [...${field("switch-name")}.options].map(o => o.value)]`),
        [false, taken.sort(), ["KEYHOLE_PARK", "KEYHOLE_SAMPLING", "KEYHOLE_SSD_LOG"]]);
    await page.until(`document.querySelector("[data-name=tune-state]")?.textContent.startsWith("Built-in shapes for this card's family")`, "its file's tune, as the engine says it");
    assert.deepStrictEqual(await page.run(`["tune-go", "tune-recheck", "tune-forget"].map(name => document.querySelector("[data-name=" + name + "]").disabled)`), [false, true, true]);
    // What a chat kept ready takes, by this model's own bytes a position, its drafting head's among them.
    assert.match(await page.run(`document.querySelector("[data-name=saved-note]").textContent`), /^100,000 tokens ≈ 2\.5 GB on the drive\./);
    // The amounts its settings name are of its own experts: 3,342,336 bytes each in VRAM, as many of each of 28 layers.
    assert.deepStrictEqual(await page.run(`["ramGb", "vramGb"].map(key => /hold ([\\d,]+)/.exec(document.getElementById("says-" + key).textContent)[1])`), ["7,163", (28 * Math.floor(9e9 / 28 / file.fit.mean)).toLocaleString("en-US")]);
    // They are of the 53 GB file, and are said so: the same words stand there for the smaller ones.
    assert.deepStrictEqual(await page.run(`["ramGb", "vramGb"].map(key => /of the 53 GB file's/.test(document.getElementById("says-" + key).textContent))`), [true, true]);
    await silent("the Settings");
    await shot("nemo-settings");
    // The Models screen, its model shown.
    await go("Models");
    await page.until(`document.querySelector("[data-name=family-nemochonk]")`, "the Models");
    await page.run(`document.querySelector("[data-name=family-nemochonk]").click()`);
    await page.until(`document.querySelector(".model .file-panel, .file-panel .panel-fit")`, "its panel");
    assert.deepStrictEqual(await page.run(`[...document.querySelectorAll(".model, .file-panel")].map(e => /never[- ]wait|stood in|stands? in for/i.test(e.outerHTML))`).then(l => l.includes(true)), false);
    await shot("nemo-models");
    // Started: the scripted engine is given the command above, this PC's context and RAM in it, and none of the settings that
    // were left out; the running engine's screen has the session's table without the column of picks stood in for.
    await go("Engine");
    await page.until(`${field("start")} && !${field("start")}.disabled`, "Start");
    await page.run(`${field("start")}.click()`);
    await page.until(`document.querySelector(".screen").hidden && document.querySelector(".top-state .state").textContent === "Ready"`, "the chat, the engine ready");
    await silent("the chat");
    // The side bar: its short name, its file's type, and the pills of the drafting head and of pictures.
    assert.deepStrictEqual(await page.run(`[document.querySelector(".run-model").textContent, document.querySelector(".run-file").textContent, document.querySelector(".run-mode").textContent, [...document.querySelectorAll(".run-pill")].map(p => p.textContent)]`),
        ["NemoChonk-Nano", "UD-Q4_K_XL", "Exact", ["high effort", "head 3 drafts", "vision"]]);
    await shot("nemo-chat");
    const [begun] = box.starts(), given = begun.args.map(a => a.replaceAll("\\", "/"));
    assert.ok(given[0].endsWith(GGUF.replace(/^models/, "")), given[0]);
    assert.strictEqual(given.slice(1).join(" ").replace(/--ram-gb \d+/, "--ram-gb N"), `engine/fixtures/nemo-warm-1200.bin --ctx 131072 --ram-gb N ${[["--head", head], ["--vision", eyes]].map(([flag, x]) => `${flag} ${path.join(models, file.folder, x.shards[0].name).replaceAll("\\", "/")}`).join(" ")} --port ${box.port} --ctx 131072`);
    assert.deepStrictEqual(Object.keys(begun.env).sort(), ["KEYHOLE_CTX", "KEYHOLE_MODELS", "KEYHOLE_PARK", "KEYHOLE_PORT", "KEYHOLE_RAM_GB", "KEYHOLE_SAMPLING", "KEYHOLE_SAVED", "KEYHOLE_SAVED_GB", "KEYHOLE_SPARE_GB", "KEYHOLE_STOP", "KEYHOLE_TIMES", "KEYHOLE_TURNS"]);
    await go("Engine");
    await page.until(`document.querySelector("[data-part=session] table")`, "the session's table");
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll("[data-part=session] th")].map(h => h.textContent), [...document.querySelectorAll("[data-part=session] tbody tr:first-child td")].length, [...document.querySelectorAll(".fact")].find(f => f.textContent.startsWith("Experts")).querySelector("dd").textContent]`),
        [["Context", "Requests", "Tokens", "tok/s", "From VRAM"], 5, "2,492 in VRAM, 6,267 in RAM (locked), 5,577 on the drive, of 14,336; loaded in 21.0 s"]);
    // The tile of its tokens a pass, as every model's, and no count of the sheds it does not take.
    assert.deepStrictEqual(await page.run(`[[...document.querySelectorAll(".kpi > span")].map(t => t.textContent), [...document.querySelectorAll(".fact")].find(f => f.textContent.startsWith("Made room")).querySelector("dd").textContent]`),
        [["Writing, this session", "Reading prompts, this session", "Tokens a pass", "Picks from VRAM"], "0 summaries"]);
    await silent("the running engine");
    await shot("nemo-engine");
    // Another amount of RAM set while it runs: the choices of a restart have the experts that it would hold, not this load's.
    const ROW = `[...document.querySelectorAll("[data-name=spread] [data-tier]")].map(t => t.querySelector("b").textContent)`;
    await page.click("Restart with other choices");
    await page.until(`${ROW}.join(" ") === "2,492 6,267 5,577"`, "the choices, with this load's own line");
    assert.match(await page.run(`document.querySelector("[data-name=tune-line]")?.textContent ?? ""`), /^Tune for this card · /);
    await fetch(`${host.url}/api/app/settings`, { method: "POST", headers: { authorization: `Bearer ${host.token}`, "content-type": "application/json" }, body: JSON.stringify({ set: { ramGb: 18 } }) });
    await page.until(`/its RAM reckoned for the setting now/.test(document.querySelector(".spread-source").textContent)`, "the RAM set now");
    assert.deepStrictEqual(await page.run(ROW), ["2,492", "5,372", "6,472"]);
    if (page.errors.length) throw new Error("the page's errors:\n" + [...new Set(page.errors)].join("\n"));
    console.log("ok: NemoChonk-Nano's entry, its command line in the app and in chat.sh, no other family's setting or switch, its fit on 8, 16 and 24 GB cards, and its screens without a word of never waiting");
} finally {
    page?.close();
    host?.quit();
    await host?.ended;
    process.chdir(path.dirname(box.home));
    await removed(box.home);
}
process.exit(0);
