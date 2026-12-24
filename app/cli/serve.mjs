// `keyhole-cli serve` (app/cli.mjs): a model file served to other programs as the app would start it.
import fs from "node:fs";
import path from "node:path";
import { KEYHOLE, engineExe } from "../common.mjs";
import { address } from "../engine/lan.mjs";
import { plan, served } from "../engine/modes.mjs";
import { says, take } from "../engine/rig.mjs";
import { running } from "../engine/running.mjs";
import { launch as launchEngine } from "../engine/serve.mjs";
import { releaseHome, tidy } from "../host/update-install.mjs";
import { appOpen } from "../logs.mjs";
import { ITEMS } from "../models/catalog.mjs";
import { SIGNS, say } from "../terminal.mjs";
import { VERSION } from "../version.mjs";
import { choices, here, missing, startFor } from "./plan.mjs";
import { portTaken } from "./port.mjs";
import { inWords } from "./words.mjs";

/** Why there is no engine to start: `program` is its file. */
const noEngine = program => new Error(releaseHome(KEYHOLE) ? `the engine is not in Keyhole's folder (${path.join(KEYHOLE, "bin", path.basename(program))}): an antivirus may have taken it, or the folder was not unpacked whole; unpack the release over it again`
    : `the engine is not built: cargo build --release --manifest-path engine/Cargo.toml in ${KEYHOLE} (docs/setup.md, step 5)`);
/** The words an engine ended with, of the last of what it wrote: under a panic the lines that say its cause, else its last
 *  line of an error, else its last line. */
function lastWords(text) {
    const lines = text.split(/\r?\n/).map(l => l.trim()).filter(l => l && !/^note: run with/.test(l)), at = lines.findLastIndex(l => / panicked at /.test(l));
    return (at >= 0 && lines.slice(at + 1).join("; ").slice(0, 400)) || (lines.findLast(l => /^error/i.test(l)) ?? lines.at(-1) ?? "").replace(/^error: /i, "");
}
/** Whether the engine at `port` has loaded its model (GET /health, 503 until then). */
const ready = port => fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(2000) }).then(r => r.status === 200, () => false);

/** Serves a file as the app would start it, its engine's lines on this terminal, until it is asked to stop (Ctrl+C, a
 *  signal, `keyhole-cli stop`) or ends by itself; gives the exit status. Without `name`, the file the app would start.
 *  The rig is held meanwhile, as for every start (engine/rig.mjs); should this process be ended hard, the engine's watcher
 *  stops the engine and frees it (engine/watch.mjs). With `json` it says what it does as one JSON object a line on standard
 *  output (docs/other-tools.md, "A serve, as JSON lines"), and the engine's lines go to standard error. */
export async function serve(name, given, { engine = [engineExe()], json = false } = {}) {
    const line = json ? event => process.stdout.write(`${JSON.stringify(event)}\n`) : () => {};
    const start = startFor(name, given), { vars, flags } = choices(start, given), { file } = start, folder = vars.KEYHOLE_MODELS;
    if (!here(folder, file)) throw missing(given, file, folder);
    if (!name) say(`${file.id}: no name was given, so the file that the app would start`);
    const made = plan(start.word, vars, KEYHOLE, flags);
    if (made.error) throw new Error(made.error);
    if (path.isAbsolute(engine[0]) && !fs.existsSync(engine[0])) throw noEngine(engine[0]);
    const lacks = [...made.without, ...made.faster].map(id => ITEMS.find(i => i.id === id));
    for (const x of lacks) say(`${x.what} is not here${x.lack ? `, so ${x.lack}` : ", which writes faster"}: keyhole-cli pull ${file.id} brings it`);
    const end = new AbortController(), port = +(vars.KEYHOLE_PORT ?? 8080), url = `http://127.0.0.1:${port}/v1`, context = +vars.KEYHOLE_CTX, key = vars.KEYHOLE_LAN_KEY;
    let run = null;
    const stop = () => { end.abort(); run?.stop(); };
    for (const sign of SIGNS) process.on(sign, stop);
    const lan = key ? { url: `http://${await address()}:${port}/v1`, key } : null;
    line({ event: "start", version: VERSION, model: file.id, mode: start.word, url, port, context, ram_gb: vars.KEYHOLE_RAM_GB == null ? null : +vars.KEYHOLE_RAM_GB, lan, without: lacks.map(x => x.id) });
    const over = () => { line({ event: "done", model: file.id, stopped: true, exit_code: 0 }); return 0; };
    const rig = await take(KEYHOLE, { signal: end.signal, told: async who => {
        if (!who) return;
        line({ event: "waiting", for: says(who) });
        // By whom it was started, for how it is ended: the app open beside this terminal is the likeliest.
        const how = json ? "" : { app: "the app's Engine page stops it, ", "keyhole-cli": "keyhole-cli stop ends it, " }[(await running(KEYHOLE)).engine?.by] ?? "";
        if (!json) say(`waiting for the rig, held by ${says(who)}: this start goes on once that has ended; ${how}Ctrl+C ends this wait`);
    } });
    if (!rig) return over();
    try {
        const taken = await portTaken(port);
        if (taken) throw new Error(taken);
        // What an update left to finish or to delete here: no other update runs while the rig is held, but the app's own.
        if (releaseHome(KEYHOLE) && !(await appOpen(path.join(KEYHOLE, "results", "cache", "app.running")))) tidy(KEYHOLE, { say });
        if (lan && !json) say(`other devices on the network reach it at ${lan.url}, with the API key ${lan.key}`);
        let words = "";
        run = launchEngine({ root: KEYHOLE, program: engine, args: served(made.args, vars, port), env: { ...process.env, ...vars, ...made.env }, rig, by: "keyhole-cli",
            ...(json && { heard: text => { process.stderr.write(text); words = (words + text).slice(-8192); } }) });
        if (end.signal.aborted) run.stop(); // asked while the engine was being started
        if (run.child.pid) line({ event: "loading", pid: run.child.pid });
        // A stop asked by `keyhole-cli stop`, through the engine's stop file, is taken as this command's own: an engine that
        // does not see it (it looks from its GPU's opening on) is ended a little later. And, for a program, the model loaded.
        let loaded = false;
        const looking = setInterval(async () => {
            if (!end.signal.aborted && fs.existsSync(run.file)) return stop();
            if (json && !loaded && !end.signal.aborted && await ready(port) && !loaded) { loaded = true; line({ event: "ready", model: file.id, url, context }); }
        }, 250);
        const code = await run.ended;
        clearInterval(looking);
        loaded = true;
        if (!run.child.pid) throw new Error(`the engine could not be started: ${run.error() ? inWords(run.error()) : engine[0]}`);
        if (end.signal.aborted || run.stopped()) return over();
        throw new Error(json && words ? lastWords(words) : `the engine ended by itself, with status ${code}: its last lines above say why, and "What can go wrong" in docs/setup.md what to do`);
    } finally {
        rig.release();
    }
}
