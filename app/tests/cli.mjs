// keyhole-cli (app/cli.mjs), with the scripted engine (app/tests/fake.mjs) and model files that take no disk: the list, the
// names a start takes, what a start is planned from (a flag over the caller's variable over the app's setting over this
// PC's default), a serve (its arguments and variables, a stop, a caller ended hard, an engine that ends by itself, what
// is refused) and a pull (what is here, what does not come, what is not made; with --json its events: a download stopped
// and resumed, its check, files here, a make); and, in parts of their own (app/tests/cli/), the rest, the proxy of downloads
// and updates among them. No model, no GPU, no window, no outside request:  node app/tests/cli.mjs
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import "./pc32.mjs";
import { address } from "../engine/lan.mjs";
import { models } from "../cli/list.mjs";
import { choices, startOf } from "../cli/plan.mjs";
import { KEYHOLE, WINDOWS } from "../common.mjs";
import { loadsKept } from "../engine/load.mjs";
import { fitHere } from "../fit.mjs";
import { FILES, ITEMS } from "../models/catalog.mjs";
import { VERSION } from "../version.mjs";
import { completions } from "./cli/completion.mjs";
import { line } from "./cli/line.mjs";
import { LISTED, lists } from "./cli/list.mjs";
import { names } from "./cli/names.mjs";
import { owns } from "./cli/own.mjs";
import { proxies } from "./cli/proxy.mjs";
import { removals } from "./cli/remove.mjs";
import { statuses } from "./cli/status.mjs";
import { tunes } from "./cli/tune.mjs";
import { words as errors } from "./cli/words.mjs";
import { store } from "../settings.mjs";
import { MODEL_FILES, removed, sparse } from "./scratch.mjs";

const top = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-cli-")), folder = path.join(top, "models"), seen = path.join(top, "seen.jsonl");
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const IQ4 = "Qwen4-35B-A3B-UD-IQ4_XS", HEAD = "Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf", VISION = "Qwen4-35B-A3B-GGUF/mmproj-F16.gguf";
const alive = pid => { try { process.kill(pid, 0); return true; } catch { return false; } };
const until = async (test, what) => { for (let i = 0; i < 300; i++, await sleep(50)) if (await test()) return; throw new Error(`waited in vain for ${what}`); };
/** The repository's stand-in, in the command's own process: every file answered 404 (or GET_STATUS); with GET_OFFLINE, no
 *  network; with GET_SIZE set, that many bytes of zeros from where a range asks, in 20 pieces over GET_MS ms, ended where the
 *  download is stopped, and in the first GET_CUTS answers cut after three pieces. */
async function repository(url, { headers = {}, signal } = {}) {
    if (process.env.GET_OFFLINE) throw Object.assign(new Error("getaddrinfo ENOTFOUND huggingface.co"), { code: "ENOTFOUND", syscall: "getaddrinfo", hostname: "huggingface.co" });
    if (!process.env.GET_SIZE) return { ok: false, status: +(process.env.GET_STATUS ?? 404), headers: {} };
    const cut = (globalThis.answers = (globalThis.answers ?? 0) + 1) <= +(process.env.GET_CUTS ?? 0);
    const { Readable } = await import("node:stream"), size = +process.env.GET_SIZE, from = +(/^bytes=(\d+)-$/.exec(headers.range ?? "")?.[1] ?? 0);
    const each = Math.max(1, Math.ceil((size - from) / 20)), body = Readable.from((async function* () {
        for (let at = from, n = 0; at < size; at += each, n++) {
            await new Promise(resolve => setTimeout(resolve, +process.env.GET_MS / 20));
            if (cut && n === 3) throw Object.assign(new Error("aborted"), { code: "ECONNRESET" });
            yield Buffer.alloc(Math.min(each, size - at));
        }
    })());
    signal?.addEventListener("abort", () => body.destroy(new Error("aborted")), { once: true });
    return { ok: true, status: from ? 206 : 200, headers: from ? { "content-range": `bytes ${from}-${size - 1}/${size}` } : {}, body };
}
/** The JSON lines of a command's output that are whole, each read. */
const lines = text => text.split("\n").slice(0, -1).map(line => JSON.parse(line));
/** The events' names in their order, each run of one name once. */
const phases = events => events.map(e => e.event).filter((e, i, all) => e !== all[i - 1]);
const freePort = () => new Promise(resolve => { const s = net.createServer().listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => resolve(p)); }); });
const started = new Set(); // the commands' processes, ended with this one's end where a check failed in the middle
try {
    line(); // the command line as it is read, and the help
    names(fs.mkdtempSync(path.join(top, "names-")), sparse); // the names a model goes by
    errors(); // the system's errors in words, and the line of progress
    lists(fs.mkdtempSync(path.join(top, "list-")), sparse); // the list as a table, and what is said of a file not here
    await proxies(); // the proxy that the environment names, for downloads and updates
    sparse(folder, Object.fromEntries(Object.entries(MODEL_FILES).filter(([name]) => name.includes("IQ4_XS"))));
    // The settings the app would have written: a context and a port of its own.
    const port = await freePort();
    fs.mkdirSync(path.join(top, "Keyhole"));
    const kept0 = { v: 2, context: 65536, port, models: folder, switches: [{ name: "KEYHOLE_HEAD_SEEN", value: "0" }] };
    fs.writeFileSync(path.join(top, "Keyhole", "settings.json"), JSON.stringify(kept0));
    const settings = store(path.join(top, "Keyhole", "settings.json")).get(), pc = { ram: 34e9, gpu: { name: "a card", bytes: 16 * 2 ** 30 } };

    // 1. A name: a start's word, or a file's name in its first mode, in any case of letters.
    assert.deepEqual(["qwen4-35b-iq4xs", IQ4.toLowerCase(), "Qwen3.8-Flash-Next-IQ4_NL", "qwen-exact"].map(n => startOf(n).word), ["qwen4-35b-iq4xs", "qwen4-35b-iq4xs", "qwen", "qwen-exact"]);
    assert.throws(() => startOf("gpt"), /^Error: there is no model gpt: keyhole-cli list names them$/);
    assert.throws(() => startOf(undefined), /^Error: which model\? keyhole-cli list names them$/);

    // 2. What a start is planned from: a flag, else the caller's variable, else the app's setting, else this PC's default.
    const start = startOf(IQ4), of = given => { const { KEYHOLE_CTX, KEYHOLE_PORT, KEYHOLE_HEAD_SEEN } = choices(start, { settings, pc, env: {}, ...given }).vars; return [KEYHOLE_CTX, KEYHOLE_PORT, KEYHOLE_HEAD_SEEN]; };
    assert.deepEqual(of({}), ["65536", String(port), "0"]);
    assert.deepEqual(of({ env: { KEYHOLE_CTX: "49152", PATH: "x" } }), ["49152", String(port), "0"]);
    assert.deepEqual(of({ env: { KEYHOLE_CTX: "49152" }, flags: { KEYHOLE_CTX: "8192", KEYHOLE_PORT: "9000" } }), ["8192", "9000", "0"]);
    const fresh = choices(start, { settings: store(path.join(top, "none.json")).get(), pc, env: {} }).vars;
    assert.deepEqual([fresh.KEYHOLE_CTX, fresh.KEYHOLE_MODELS, +fresh.KEYHOLE_RAM_GB >= 8], ["131072", path.join(KEYHOLE, "models"), true]);
    assert.equal(choices(startOf("qwen"), { settings: { ...settings, context: 524288 }, pc, env: {} }).vars.KEYHOLE_CTX, "131072", "a context the file does not take is not the setting's");
    for (const flags of [{ KEYHOLE_CTX: "1000" }, { KEYHOLE_CTX: "many" }, { KEYHOLE_CTX: "600000" }]) assert.throws(() => choices(start, { settings, pc, env: {}, flags }), /is a whole number of tokens from 4096 to 524288/);
    // A value refused is said with where it came from.
    for (const [given, said] of [[{ flags: { KEYHOLE_PORT: "80" } }, "--port 80: the port is a whole number from 1024 to 65535"], [{ env: { KEYHOLE_PORT: "x" } }, "KEYHOLE_PORT=x: the port is a whole number from 1024 to 65535"],
        [{ flags: { KEYHOLE_CTX: "600000" } }, `--ctx 600000: the context of ${IQ4} is a whole number of tokens from 4096 to 524288`]]) assert.throws(() => choices(start, { settings, pc, env: {}, ...given }), { message: said });
    assert.throws(() => choices(start, { settings, pc, env: { KEYHOLE_RAM_GB: "4" } }), /^Error: KEYHOLE_RAM_GB=4: the RAM is a whole number from 8 to \d+$/);
    // The RAM by this PC's own last load of the file at that context where the app has kept one, as the app reckons it (its
    // loads.json beside the settings; none, or one that is damaged, is no load); the list says the same.
    const loads = { "qwen4-35b-iq4xs 65536": { vram: 7000, stay: 6400, when: 1 }, "qwen4-35b-iq4xs 32768": { vram: 1, when: 2 } }, ramOf = (loads, more) => +choices(start, { settings, pc, env: {}, loads, ...more }).vars.KEYHOLE_RAM_GB, inData = path.join(top, "Keyhole", "settings.json");
    assert.deepEqual(loadsKept(inData), {});
    fs.writeFileSync(path.join(top, "Keyhole", "loads.json"), JSON.stringify(loads));
    assert.deepEqual([loadsKept(inData), ramOf(loads), ramOf(loads) < ramOf({}), ramOf({}) === ramOf(undefined), ramOf(loads, { flags: { KEYHOLE_RAM_GB: "20" } })], [loads, fitHere(start.file, pc, 65536, loads).ram, true, true, 20]);
    assert.equal(models({ settings, pc, env: {}, loads }).models.find(m => m.name === IQ4).ram_gb, ramOf(loads));
    fs.writeFileSync(path.join(top, "Keyhole", "loads.json"), "{ half");
    assert.deepEqual(loadsKept(inData), {});

    // 3. The list, as a program reads it: every file of the catalog once, with what is here, but for one still being checked.
    const list = models({ settings, pc, env: { KEYHOLE_CTX: "300000" } }); // a variable for one start is not the list's
    assert.deepEqual(list.models.map(m => m.name), LISTED.map(f => f.id));
    assert.deepEqual(list.models.filter(m => m.installed).map(m => m.name), [IQ4]);
    const { ram_gb, quant, ...row } = list.models.find(m => m.name === IQ4);
    assert.deepEqual(row, { name: IQ4, family: "Qwen4-35B-A3B", size: 32036540704, installed: true, bytes_here: 32036540704, url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF", made_from: null,
        context: 65536, context_max: 524288, fits: true, modes: [{ word: "qwen4-35b-iq4xs", name: "Exact" }] });
    assert.deepEqual([list.folder, ram_gb >= 8], [folder, true]);
    const made = list.models.find(m => m.name === "Qwen4-35B-A3B-Q8_0-experts-IQ4_NL");
    assert.deepEqual([made.url, made.made_from], [null, "Qwen4-35B-A3B-Q8_0"]);
    assert.equal(models({ settings, pc: null, env: {} }).models[0].fits, null);

    // The command itself, with the scripted engine in the engine's place and no repository to download from: each run a
    // process of its own, its settings the ones above. A line on its standard input is Ctrl+C in its terminal, one of "b"
    // Ctrl+Break.
    const runner = path.join(top, "runner.mjs"), fake = path.join(import.meta.dirname, "fake.mjs");
    const starter = (file, root) => fs.writeFileSync(file, `import { main } from ${JSON.stringify(pathToFileURL(path.join(root, "app", "cli.mjs")).href)};\nprocess.stdin.on("data", typed => process.emit(String(typed).startsWith("b") ? "SIGBREAK" : "SIGINT")).unref();\n`
        + `main(process.argv.slice(2), { engine: [process.execPath, ${JSON.stringify(fake)}], get: ${repository}, waits: [+(process.env.GET_WAIT ?? 0.2), 0.3], ...(process.env.ANSWER && { answer: async () => process.env.ANSWER }) }).then(code => (process.exitCode = code), e => { console.error(e.message); process.exitCode = 1; });\n`);
    const env = { ...Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith("KEYHOLE_"))), HOME: top,
        ...(process.platform === "win32" ? { LOCALAPPDATA: top } : { XDG_DATA_HOME: top }), KEYHOLE_RIG_HELD: "1", FAKE_SEEN: seen, FAKE_LOAD_MS: "200" };
    const runs = (file, own) => (args, more = {}) => {
        const child = spawn(process.execPath, [file, ...args], { env: { ...own, ...more }, stdio: ["pipe", "pipe", "pipe"], windowsHide: true }), r = { child, out: "", err: "" };
        started.add(child);
        child.stdout.setEncoding("utf8").on("data", chunk => (r.out += chunk));
        child.stderr.setEncoding("utf8").on("data", chunk => (r.err += chunk));
        r.ended = new Promise(resolve => child.on("close", code => { started.delete(child); resolve(code); }));
        return r;
    };
    const wholly = run => async (args, more) => { const r = run(args, more); return [await r.ended, r.out, r.err]; };
    starter(runner, KEYHOLE);
    const run = runs(runner, env), whole = wholly(run);
    /** The app copied into a folder of its own, which is no git checkout: its rig, its logs and what its commands leave are
     *  there, and beside them a data folder with settings like the ones above, a port and a models' folder with UD-IQ4_XS, so
     *  that what is checked on it runs beside the rest. */
    const copy = async name => {
        const own = path.join(top, name), home = path.join(own, "Keyhole"), file = path.join(own, "runner.mjs"), folder = path.join(own, "models"), port = await freePort(), { KEYHOLE_RIG_HELD, ...free } = env;
        await fs.promises.cp(path.join(KEYHOLE, "app"), path.join(home, "app"), { recursive: true, filter: f => !/[\\/]app[\\/](tests|native|release)([\\/]|$)/.test(f) });
        sparse(folder, Object.fromEntries(Object.entries(MODEL_FILES).filter(([name]) => name.includes("IQ4_XS"))));
        starter(file, home);
        const seen = path.join(own, "seen.jsonl"), data = path.join(own, "data", "Keyhole"), its = { ...free, [WINDOWS ? "LOCALAPPDATA" : "XDG_DATA_HOME"]: path.dirname(data), FAKE_SEEN: seen }, run = runs(file, its);
        fs.mkdirSync(data, { recursive: true });
        fs.writeFileSync(path.join(data, "settings.json"), JSON.stringify({ ...kept0, port, models: folder }));
        return { home, run, whole: wholly(run), env: its, top: own, data, seen, port, folder, until, lines, phases, sparse, fake, IQ4 };
    };
    // Beside what follows: the Tab key; what runs, and a stop of it from another terminal; a file deleted; the tunes; the files
    // of one's own.
    const beside = Promise.all([completions, statuses, removals, tunes, owns].map(async part => part(await copy(part.name))));
    beside.catch(() => {}); // heard at the end
    const answers = () => fetch(`http://127.0.0.1:${port}/v1/models`, { signal: AbortSignal.timeout(500) }).then(res => res.ok, () => false);

    let [code, out, err] = await whole(["list", "--json"]);
    assert.deepEqual([code, err, JSON.parse(out).models.filter(m => m.installed).map(m => m.name)], [0, "", [IQ4]]);
    [code, out] = await whole(["list"]);
    assert.ok(code === 0 && new RegExp(`^${IQ4} +32\\.0 GB  yes   (yes|no |-  )   qwen4-35b-iq4xs +experts IQ4_XS`, "m").test(out) && out.trim().endsWith(`The models' folder: ${folder}`), out);
    // The command a terminal finds in Keyhole's folder: keyhole-cli.cmd on Windows, which cmd runs, the shell script keyhole-cli elsewhere.
    const [program, before] = WINDOWS ? [process.env.ComSpec ?? "cmd.exe", ["/d", "/c", path.join(KEYHOLE, "keyhole-cli.cmd")]] : [path.join(KEYHOLE, "keyhole-cli"), []];
    const command = spawnSync(program, [...before, "list", "--json"], { encoding: "utf8", env: { ...env, KEYHOLE_MODELS: folder }, windowsHide: true });
    assert.equal(command.status, 0, command.stderr || String(command.error));
    assert.equal(command.stderr, "");
    assert.deepEqual(JSON.parse(command.stdout).models.filter(m => m.installed).map(m => m.name), [IQ4]);
    // Found on the PATH from another folder: by a name in quotes in cmd, which then gives a file the wrong folder for its
    // own; elsewhere by a link in a folder of the PATH.
    {
        const bin = path.join(top, "bin"), name = Object.keys(env).find(key => key.toUpperCase() === "PATH") ?? "PATH", on = dir => ({ cwd: top, encoding: "utf8", env: { ...env, [name]: `${dir}${path.delimiter}${env[name]}` }, windowsHide: true });
        fs.mkdirSync(bin);
        if (!WINDOWS) fs.symlinkSync(path.join(KEYHOLE, "keyhole-cli"), path.join(bin, "keyhole-cli"));
        const found = WINDOWS ? spawnSync(program, ["/d", "/s", "/c", '"call "keyhole-cli" --version"'], { ...on(KEYHOLE), windowsVerbatimArguments: true }) : spawnSync("keyhole-cli", ["--version"], on(bin));
        assert.deepEqual([found.status, found.stdout, found.stderr], [0, `keyhole-cli ${VERSION}\n`, ""]);
    }
    if (!WINDOWS) {
        const xdg = path.join(top, "xdg-data"), common = pathToFileURL(path.join(KEYHOLE, "app", "common.mjs")).href;
        const data = spawnSync(process.execPath, ["--input-type=module", "-e", `import { DATA } from ${JSON.stringify(common)}; console.log(JSON.stringify(DATA));`],
            { encoding: "utf8", env: { ...env, HOME: top, XDG_DATA_HOME: xdg, LOCALAPPDATA: "" } });
        assert.equal(JSON.parse(data.stdout), path.join(xdg, "Keyhole"), "Linux app data follows XDG_DATA_HOME");
    }
    // Help and the version are results: on standard output, with status 0. A command line that is not understood: nothing on
    // standard output, status 2, and on standard error the word at fault.
    for (const [args, said] of [[["--help"], /^keyhole-cli [\d.]+: .*\n\nusage: keyhole-cli COMMAND/], [["serve", "-h"], /^usage: keyhole-cli serve /], [["--version"], new RegExp(`^keyhole-cli ${VERSION.replaceAll(".", "\\.")}\n$`)]]) {
        [code, out, err] = await whole(args);
        assert.ok(code === 0 && err === "" && said.test(out), `${args}: ${code} ${out}${err}`);
    }
    for (const args of [[], ["list", "x"], ["serve", IQ4, "x"], ["make"], ["serve", IQ4, "--fast"], ["list", "--lan"], ["update", IQ4], ["update", "--forget"], ["update", "--check", "--share"], ["update", "--lan"], ["update", "--unsigned"], ["update", "--key", "x"], ["pull", IQ4, "--check"]]) assert.deepEqual((await whole(args)).slice(0, 2), [2, ""], args.join(" "));
    assert.deepEqual(await whole(["serve", IQ4, "--ctx"]), [2, "", "--ctx needs a value after it\nkeyhole-cli serve --help says how it is used\n"]);
    assert.deepEqual(await whole(["serve", "qwen4-35b-q5km"]), [1, "", `Qwen4-35B-A3B-UD-Q5_K_M is not in ${folder}: keyhole-cli pull Qwen4-35B-A3B-UD-Q5_K_M brings it\n`]);

    // 4. A serve: the app's start of the file, flag for flag, the engine's lines on the command's own output, without the
    // app's switches; the parts that are not here said; asked to stop, the engine ends and the status is 0.
    let r = run(["serve", IQ4, "--ctx", "8192"]);
    await until(answers, "the engine's answer");
    const [first] = fs.readFileSync(seen, "utf8").trim().split("\n").map(line => JSON.parse(line));
    assert.deepEqual([first.args[0], first.args.slice(-4)], [path.join(folder, "Qwen4-35B-A3B-UD-GGUF", `${IQ4}-00001-of-00002.gguf`), ["--port", String(port), "--ctx", "8192"]]);
    assert.deepEqual([first.env.KEYHOLE_SAMPLING, first.env.KEYHOLE_PARK, first.env.KEYHOLE_HEAD_SEEN, first.env.KEYHOLE_TURNS, first.env.KEYHOLE_TIMES], ["model", "2", "0", undefined, undefined]);
    r.child.stdin.write("\n");
    assert.deepEqual([await r.ended, alive(first.pid)], [0, false]);
    assert.ok(r.out.includes("serving ") && r.err.includes("the engine stops as asked"), r.out + r.err);
    assert.ok(r.err.includes(`the drafting head is not here, so replies come slower: keyhole-cli pull ${IQ4} brings it`) && r.err.includes("the vision file is not here, so the model does not see pictures"), r.err);
    // A real SIGTERM is also handled: the serving process ends cleanly and its engine is gone. (Windows has no signals:
    // Node ends a process there at once, which is the caller that ends it hard, below.)
    if (!WINDOWS) {
        r = run(["serve", IQ4]);
        await until(answers, "the SIGTERM test engine's answer");
        const termPid = JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)).pid;
        r.child.kill("SIGTERM");
        assert.deepEqual([await r.ended, alive(termPid)], [0, false]);
        assert.equal(await answers(), false, "the server's port is released");
    }
    // To the network's other devices too: the engine is given a key, which the command says with this PC's address there;
    // it is kept, so that the next start has the same, and the app's own setting stays off. A caller's own key goes first.
    const file = path.join(top, "Keyhole", "settings.json"), lan = async more => {
        r = run(["serve", IQ4, "--lan"], more);
        await until(answers, "the engine's answer");
        r.child.stdin.write("b\n");
        assert.equal(await r.ended, 0);
        const key = JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)).env.KEYHOLE_LAN_KEY;
        assert.ok(r.err.includes(`other devices on the network reach it at http://${await address()}:${port}/v1, with the API key ${key}\n`), r.err);
        return key;
    };
    const key = await lan(), kept = JSON.parse(fs.readFileSync(file, "utf8"));
    assert.match(key, /^[A-Za-z0-9_-]{32}$/);
    assert.deepEqual([first.env.KEYHOLE_LAN_KEY, kept.lanKey, kept.lan, await lan(), await lan({ KEYHOLE_LAN_KEY: "a-key-of-the-callers" })], [undefined, key, false, key, "a-key-of-the-callers"]);
    // Its caller ends it hard, as a program that starts engines may: the engine's watcher stops the engine.
    r = run(["serve", IQ4]);
    await until(answers, "the second engine's answer");
    const pid = JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)).pid;
    r.child.kill("SIGKILL");
    await until(() => !alive(pid), "the engine's end after its caller's");
    // An engine that ends by itself: status 1, and what to do after the engine's own words.
    [code, out, err] = await whole(["serve", IQ4], { FAKE_END_MS: "100" });
    assert.ok(code === 1 && out.includes("Error: the device was lost") && err.endsWith(`the engine ended by itself, with status 1: its last lines above say why, and "What can go wrong" in docs/setup.md what to do\n`), `${code}: ${out}${err}`);
    // For a program (docs/other-tools.md, "A serve, as JSON lines"): its lines alone on standard output, the engine's on
    // standard error; when the model is loaded; the key of --lan in them and nowhere else; its end as asked, here through
    // the engine's stop file as `keyhole-cli stop` asks it, or by itself with the engine's words. Without a name, the file
    // the app would start.
    const stopFiles = () => fs.readdirSync(path.join(KEYHOLE, "results", "cache")).filter(f => new RegExp(`^code-${r.child.pid}-\\d+\\.stop$`).test(f));
    r = run(["serve", "--json", "--lan"], { FAKE_DOOR: "1", FAKE_LOAD_MS: "900" });
    await until(() => lines(r.out).some(e => e.event === "ready"), "the engine's readiness");
    let told = lines(r.out);
    const url = `http://127.0.0.1:${port}/v1`, enginePid = JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)).pid;
    assert.deepEqual(told.map(({ ram_gb, ...e }) => e), [{ event: "start", version: VERSION, model: IQ4, mode: "qwen4-35b-iq4xs", url, port, context: 65536, lan: { url: `http://${await address()}:${port}/v1`, key }, without: ["mtp-Qwen4-35B-A3B-Q8_0", "mmproj-F16"] },
        { event: "loading", pid: enginePid }, { event: "ready", model: IQ4, url, context: 65536 }]);
    assert.ok(told[0].ram_gb >= 8 && r.err.startsWith(`${IQ4}: no name was given, so the file that the app would start\n`) && r.err.includes("serving ") && !r.err.includes(key), r.err);
    assert.deepEqual(stopFiles(), []);
    fs.writeFileSync(path.join(KEYHOLE, "results", "cache", `code-${r.child.pid}-1.stop`), "");
    assert.deepEqual([await r.ended, lines(r.out).at(-1), alive(enginePid), stopFiles()], [0, { event: "done", model: IQ4, stopped: true, exit_code: 0 }, false, []]);
    [code, out] = await whole(["serve", IQ4, "--json"], { FAKE_END_MS: "100" });
    assert.deepEqual([code, lines(out).at(-1)], [1, { event: "error", message: "the device was lost", stopped: false, exit_code: 1 }]);
    [code, out, err] = await whole(["serve", "q5km", "--json"]);
    assert.deepEqual([code, lines(out).map(e => e.event), err], [1, ["error"], `Qwen4-35B-A3B-UD-Q5_K_M is not in ${folder}: keyhole-cli pull Qwen4-35B-A3B-UD-Q5_K_M brings it\n`]);
    // A port another program listens on is said before the engine is started, by that program's name where the system says it.
    const taken = net.createServer();
    await new Promise(resolve => taken.listen(port, "127.0.0.1", resolve));
    const starts = fs.readFileSync(seen, "utf8");
    [code, out, err] = await whole(["serve", IQ4]);
    taken.close();
    assert.ok(code === 1 && new RegExp(`\\nport ${port} is in use( by \\S+ \\(process ${process.pid}\\))?: stop that program, or name another port with --port\\n$`).test(err), err);
    if (WINDOWS) assert.ok(err.includes(`(process ${process.pid})`), err);
    assert.equal(fs.readFileSync(seen, "utf8"), starts, "no engine was started");


    // 5. A pull: what is here is left, then the first part a start lacks is asked for; its failure is the command's.
    sparse(folder, { [HEAD]: 2006805984 });
    [code, out, err] = await whole(["pull", IQ4]);
    assert.deepEqual([code, out, err.split("\n").slice(0, 2), err.trim().split("\n").at(-1)], [1, "", [`the vision file of ${IQ4}: 0.9 GB to download into ${folder}`, `${IQ4} is here`],
        "the server answered 404 for mmproj-F16.gguf: it may have moved, and a newer Keyhole may know where to (keyhole-cli update --check)"]);
    // With every part here, the head's 4-bit copy is made by the engine (this one makes nothing): a start does without it.
    sparse(folder, { [VISION]: 899283200 });
    [code, out, err] = await whole(["pull", "qwen4-35b-iq4xs"]);
    assert.ok(code === 0 && /^mtp-Qwen4-35B-A3B-Q4_0 was not made, and replies come a little slower without it: /m.test(err) && err.trim().endsWith(`keyhole-cli serve ${IQ4} starts it`), err);

    // 6. A pull's progress as JSON lines on standard output and nothing else there (docs/other-tools.md): its files and
    // bytes first, the phases in order, bytes that add up to the totals, a download stopped and then resumed from its
    // part, files here already, a make's steps, a failure's event and status.
    [code, out, err] = await whole(["pull", "nothing", "--json"]);
    assert.deepEqual([code, lines(out), err], [1, [{ event: "error", message: "there is no model nothing: keyhole-cli list names them", stopped: false, exit_code: 1 }], "there is no model nothing: keyhole-cli list names them\n"]);
    // Flash-Next's 4-bit file, its second part here, its first (10.9 MB) to come, and its head and vision file.
    const FLASH = "Qwen3.8-Flash-Next-IQ4_NL", flash = FILES.find(f => f.id === FLASH), [one, two] = flash.shards;
    sparse(folder, { [`${flash.folder}/${two.name}`]: two.size });
    const part = path.join(folder, flash.folder, `${one.name}.part`), extras = ["mtp-Qwen3.8-Flash-Next-Q4_0", "mmproj-Qwen3.8-Flash-Next-Q8_0"].map(id => ITEMS.find(i => i.id === id));
    const fromNothing = [two.size, one.size + extras[0].shards[0].size + extras[1].shards[0].size];
    r = run(["pull", FLASH, "--json"], { GET_SIZE: String(one.size), GET_MS: "8000" });
    await until(() => lines(r.out).some(e => e.event === "downloading" && e.done > 0), "the download's first bytes");
    r.child.stdin.write("\n"); // stopped: what came is kept
    assert.equal(await r.ended, 1);
    let events = lines(r.out), [begun] = events;
    assert.deepEqual(begun.files.map(f => [f.index, f.name, f.item, f.role, f.required, f.how, f.bytes, f.bytes_done]), [[1, one.name, FLASH, "model", true, "download", one.size, 0],
        [2, two.name, FLASH, "model", true, "present", two.size, two.size], ...extras.map((x, i) => [3 + i, x.shards[0].name, x.id, x.kind, true, "download", x.shards[0].size, 0])]);
    assert.deepEqual([begun.event, begun.model, begun.mode, begun.folder, begun.file_count, begun.bytes_total, begun.bytes_done, begun.bytes_to_download, begun.files[1].path],
        ["start", FLASH, "qwen", folder, 4, fromNothing[0] + fromNothing[1], fromNothing[0], fromNothing[1], path.join(folder, flash.folder, two.name)]);
    assert.deepEqual([phases(events), events.at(-1), r.err], [["start", "downloading", "error"],
        { event: "error", message: "stopped: the next pull goes on from what came", stopped: true, index: 1, file_count: 4, name: one.name, item: FLASH, exit_code: 1 }, "stopped: the next pull goes on from what came\n"]);
    const came = fs.statSync(part).size;
    assert.ok(came > 0 && came < one.size && came >= events.at(-2).done, `${came} bytes came`);
    // Again: the download goes on from the part, its bytes counted from there to the file's size, then its check, which
    // fails (these bytes are not the file's), and the part is deleted.
    [code, out, err] = await whole(["pull", FLASH, "--json"], { GET_SIZE: String(one.size), GET_MS: "2000" });
    events = lines(out);
    const fetched = events.filter(e => e.event === "downloading"), checked = events.filter(e => e.event === "checking");
    assert.deepEqual([code, phases(events), err], [1, ["start", "downloading", "checking", "error"], `${one.name} is not the file expected (its SHA-256 differs), so it was deleted: start the download again\n`]);
    assert.deepEqual([events[0].files[0].bytes_done, events[0].bytes_done, events[0].bytes_to_download], [came, fromNothing[0] + came, fromNothing[1] - came]);
    assert.ok(fetched.length >= 4, `${fetched.length} downloading events in 2 s`);
    assert.deepEqual([fetched[0].done, fetched.at(-1).done, fetched.at(-1).bytes_done], [came, one.size, fromNothing[0] + one.size]);
    for (const [i, e] of fetched.entries()) {
        assert.deepEqual([e.index, e.name, e.total, e.unit, e.bytes_total, e.bytes_done - e.done, typeof e.rate], [1, one.name, one.size, "bytes", begun.bytes_total, fromNothing[0], "number"]);
        assert.ok(i === 0 || e.done >= fetched[i - 1].done, "the bytes only grow");
    }
    assert.ok(checked.every(e => e.total === one.size && e.done <= e.total && e.unit === "bytes" && e.bytes_done === fromNothing[0] + one.size), JSON.stringify(checked));
    assert.ok(events.filter(e => e.event !== "error").every((e, i, a) => typeof e.files_done === "number" && e.files_done >= (a[i - 1]?.files_done ?? 0)), out); // never fewer
    assert.deepEqual([events.at(-1).stopped, events.at(-1).index, fs.existsSync(part)], [false, 1, false]);
    // The network cut twice in the middle: each time tried again from what came, said as a line of the download with the wait
    // and why, its bytes never fewer, and the file whole at the end (these zeros are not its bytes, so its check fails).
    // Stopped while it waits before a new try: at once, not once the wait is over.
    fs.rmSync(part, { force: true });
    r = run(["pull", FLASH, "--json"], { GET_SIZE: String(one.size), GET_MS: "400", GET_CUTS: "9", GET_WAIT: "60" });
    await until(() => lines(r.out).some(e => e.retry_in === 60), "the wait before a new try");
    const asked = Date.now();
    r.child.stdin.write("\n");
    assert.deepEqual([await r.ended, lines(r.out).at(-1).stopped, Date.now() - asked < 5000], [1, true, true]);
    // A program that reads the lines and goes away: the pull stops as if asked, and what came is kept.
    fs.rmSync(part, { force: true });
    r = run(["pull", FLASH, "--json"], { GET_SIZE: String(one.size), GET_MS: "8000" });
    await until(() => lines(r.out).some(e => e.event === "downloading" && e.done > 0), "the download's first bytes");
    r.child.stdout.destroy();
    assert.deepEqual([await r.ended, r.err, fs.statSync(part).size > 0], [1, "stopped: the next pull goes on from what came\n", true]);
    // No network at all: said at once, in words. A server that is busy: tried again twice.
    fs.rmSync(part, { force: true });
    const retried = await whole(["pull", FLASH, "--json"], { GET_SIZE: String(one.size), GET_MS: "400", GET_CUTS: "2" }), cuts = lines(retried[1]);
    assert.deepEqual([retried[0], phases(cuts), cuts.filter(e => e.retry_in).map(e => [e.event, e.done, e.retry_in, e.why, e.rate])], [1, ["start", "downloading", "checking", "error"],
        [1641837, 3037398].map(done => ["downloading", done, 0.2, "the connection to huggingface.co was cut", 0])], retried[1]); // three of 20 pieces, then three of the rest's 20
    assert.ok(cuts.filter(e => e.event === "downloading").every((e, i, a) => !i || e.done >= a[i - 1].done), "the bytes only grow");
    [code, out, err] = await whole(["pull", FLASH], { GET_SIZE: String(one.size), GET_MS: "400", GET_CUTS: "1" });
    assert.ok(code === 1 && err.startsWith(`${FLASH}, with the drafting head and the vision file: 2.8 GB to download into ${folder}\n`) && err.includes("the connection to huggingface.co was cut: trying again in 0.2 s\n"), err);
    assert.match(err, new RegExp(`^${one.name}: 0\\.0 GB of 0\\.0 GB(, \\d+ MB/s)?; 97% of all`, "m"));
    assert.deepEqual((await whole(["pull", FLASH, "--quiet"], { GET_OFFLINE: "1" })).map(x => typeof x === "string" ? x.trim().split("\n").at(-1) : x), [1, "", "huggingface.co was not found: is this PC online?"]);
    [code, out] = await whole(["pull", FLASH, "--json"], { GET_STATUS: "503" });
    assert.deepEqual([code, lines(out).filter(e => e.retry_in).map(e => e.retry_in), lines(out).at(-1).message], [1, [0.2, 0.3], `the server answered 503 for ${one.name}: it is busy or down for now, so try again later`]);
    // UD-IQ4_XS with its head and vision file here (5. left them): each told as here, then the head's 4-bit copy made, in
    // the engine's steps, and checked; it is not the file (the scripted engine's), so the pull goes on without it, and ends
    // well.
    [code, out, err] = await whole(["pull", IQ4, "--json"], { FAKE_MAKE_MS: "1500" });
    events = lines(out);
    const small = ITEMS.find(i => i.id === "mtp-Qwen4-35B-A3B-Q4_0").shards[0], all = events[0].bytes_total;
    assert.deepEqual([code, err, phases(events)], [0, "", ["start", "file_done", "making", "checking", "file_failed", "done"]]);
    assert.deepEqual(events[0].files.map(f => [f.item, f.role, f.required, f.how]), [[IQ4, "model", true, "present"], [IQ4, "model", true, "present"],
        ["mtp-Qwen4-35B-A3B-Q8_0", "head", true, "present"], ["mmproj-F16", "vision", true, "present"], ["mtp-Qwen4-35B-A3B-Q4_0", "head", false, "make"]]);
    assert.deepEqual([all, events[0].bytes_done, events[0].bytes_to_download], [events[0].files.reduce((n, f) => n + f.bytes, 0), all - small.size, 0]);
    assert.deepEqual(events.filter(e => e.event === "file_done").map(e => [e.index, e.how, e.bytes_done]), [1, 2, 3, 4].map(i => [i, "present", all - small.size]));
    const steps = events.filter(e => e.event === "making");
    assert.ok(steps.every((e, i) => e.index === 5 && e.unit === "tensors" && [0, 3].includes(e.total) && (i === 0 || e.done >= steps[i - 1].done)) && steps.some(e => e.done > 0), JSON.stringify(steps));
    assert.ok(events.filter(e => e.event === "checking").every(e => e.index === 5 && e.total === small.size), out);
    const [lost, end] = events.slice(-2);
    assert.deepEqual([lost.index, lost.name, lost.required, lost.bytes_done], [5, small.name, false, all - small.size]);
    assert.match(lost.message, /^the file made is not the bytes expected/);
    assert.deepEqual(end, { event: "done", model: IQ4, file_count: 5, files_done: 4, bytes_done: all - small.size, bytes_total: all, failed: [small.name], exit_code: 0 });
    // The files finished, of file_count, on every line: the four here from the start, none added by the copy that failed.
    assert.deepEqual([...new Set(events.map(e => e.files_done))], [4]);

    // 7. A file whose second part another file here has, the same bytes by the catalog (Swift's IQ4_XS and unsloth's
    // UD-IQ4_XS, one n-gram table): its own word and name, that part told as "link" before anything comes and "linked"
    // once it is here, nothing downloaded, one file under the two names; and the other way round, the stock file's part
    // linked from Swift's. Then a serve of it, with the stock model's head and vision file.
    const SWIFT = "Swift-Qwen4-35B-A3B-IQ4_XS", swift = FILES.find(f => f.id === SWIFT), iq4 = FILES.find(f => f.id === IQ4);
    const ino = file => fs.statSync(file, { bigint: true }).ino, second = f => path.join(folder, f.folder, f.shards[1].name);
    assert.deepEqual([startOf("qwen4-35b-swift").file.id, startOf(SWIFT.toLowerCase()).word, swift.shards[1].sha256 === iq4.shards[1].sha256], [SWIFT, "qwen4-35b-swift", true]);
    sparse(folder, { [`${swift.folder}/${swift.shards[0].name}`]: swift.shards[0].size });
    [code, out, err] = await whole(["pull", "qwen4-35b-swift", "--json"], { FAKE_MAKE_MS: "200" });
    events = lines(out);
    assert.deepEqual([code, err, events[0].files.slice(0, 2).map(f => [f.item, f.how, f.bytes_done]), events[0].bytes_to_download,
        events.filter(e => e.event === "file_done").slice(0, 2).map(e => [e.index, e.how]), ino(second(swift)) === ino(second(iq4)), events.at(-1).event],
        [0, "", [[SWIFT, "present", swift.shards[0].size], [SWIFT, "link", 0]], 0, [[1, "present"], [2, "linked"]], true, "done"]);
    fs.rmSync(second(iq4));
    [code, out, err] = await whole(["pull", IQ4, "--json"], { FAKE_MAKE_MS: "200" });
    events = lines(out);
    assert.deepEqual([code, events[0].files[1].how, events.find(e => e.event === "file_done" && e.index === 2)?.how, ino(second(iq4)) === ino(second(swift))], [0, "link", "linked", true]);
    assert.deepEqual(models({ settings, pc, env: {} }).models.filter(m => m.installed).map(m => [m.name, m.modes.map(x => x.word)]), [[IQ4, ["qwen4-35b-iq4xs"]], [SWIFT, ["qwen4-35b-swift"]]]);
    r = run(["serve", "qwen4-35b-swift", "--ctx", "8192"]);
    await until(answers, "the engine's answer for Swift");
    const served = JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)), arg = flag => served.args[served.args.indexOf(flag) + 1];
    r.child.stdin.write("\n");
    assert.deepEqual([await r.ended, served.args[0], arg("--head"), arg("--vision"), served.env.KEYHOLE_HEAD_LIST, served.env.KEYHOLE_HALVES],
        [0, path.join(folder, swift.folder, swift.shards[0].name), path.join(folder, HEAD), path.join(folder, VISION), "65536", "0"]); // the settings here say KEYHOLE_HEAD_SEEN=0
    // Swift's other files: each word names its file, each second part is unsloth's of the same packing, and its 8-bit file's
    // part is linked from the stock 8-bit file's (another n-gram table than UD-IQ4_XS's) by a pull of its exact word.
    const words = { "qwen4-35b-swift-exact": "Q8_0", "qwen4-35b-swift-q5km": "UD-Q5_K_M", "qwen4-35b-swift-q4km": "UD-Q4_K_M", "qwen4-35b-swift-q4kxl": "UD-Q4_K_XL",
        "qwen4-35b-swift-q5kxl": "UD-Q5_K_XL", "qwen4-35b-swift-q6kxl": "UD-Q6_K_XL" };
    for (const [word, quant] of Object.entries(words)) {
        const f = startOf(word).file, stock = FILES.find(x => x.id === `Qwen4-35B-A3B-${quant}`);
        assert.deepEqual([f.id, f.shards[1].sha256, f.shards[1].size], [`Swift-Qwen4-35B-A3B-${quant.replace(/^UD-/, "")}`, stock.shards[1].sha256, stock.shards[1].size], word);
    }
    const q8 = FILES.find(f => f.id === "Qwen4-35B-A3B-Q8_0"), swift8 = startOf("qwen4-35b-swift-exact").file;
    sparse(folder, { [`${q8.folder}/${q8.shards[1].name}`]: q8.shards[1].size, [`${swift8.folder}/${swift8.shards[0].name}`]: swift8.shards[0].size });
    [code, out, err] = await whole(["pull", "qwen4-35b-swift-exact", "--json"]);
    events = lines(out);
    assert.deepEqual([code, err, events[0].mode, events[0].files.map(f => [f.item, f.how]), events.filter(e => e.event === "file_done").map(e => e.how), ino(second(swift8)) === ino(second(q8))],
        [0, "", "qwen4-35b-swift-exact", [[swift8.id, "present"], [swift8.id, "link"], ["mtp-Qwen4-35B-A3B-Q8_0", "present"], ["mmproj-F16", "present"]], ["present", "linked", "present", "present"], true]);

    // The command as a person types it, in Windows' own shell.
    if (process.platform === "win32") {
        const typed = spawnSync("cmd.exe", ["/d", "/c", path.join(KEYHOLE, "keyhole-cli.cmd"), "list", "--json", "--models", folder], { env, encoding: "utf8", windowsHide: true });
        assert.deepEqual([typed.status, JSON.parse(typed.stdout).folder], [0, folder], typed.stderr);
        const wrong = spawnSync("cmd.exe", ["/d", "/c", path.join(KEYHOLE, "keyhole-cli.cmd"), "serve", "nothing"], { env, encoding: "utf8", windowsHide: true });
        assert.deepEqual([wrong.status, wrong.stdout, wrong.stderr.trim()], [1, "", "there is no model nothing: keyhole-cli list names them"]);
    }
    await beside;
    console.log("ok: the list, names, a start's choices, a serve stopped, its caller ended, its engine's own end, a pull, a pull's JSON lines, a part linked both ways, a tune and its refusals");
} finally {
    for (const child of started) child.kill("SIGKILL"); // of a check that failed: their engines' watchers end the engines
    await removed(top);
}
