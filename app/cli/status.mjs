// `keyhole-cli status` (app/cli.mjs): what runs now on this PC of Keyhole's, the engine with its model and address, another
// job that holds the rig, and the downloads, whoever started them, the app or keyhole-cli.
import fs from "node:fs";
import path from "node:path";
import { KEYHOLE } from "../common.mjs";
import { says } from "../engine/rig.mjs";
import { running } from "../engine/running.mjs";
import { ITEMS, where } from "../models/catalog.mjs";
import { holder } from "../models/download.mjs";
import { gb } from "../terminal.mjs";
import { VERSION } from "../version.mjs";
import { folderOf } from "./plan.mjs";

const PORT = 8080;
/** The port a start here would take: a flag's, the caller's variable's, the app's setting, else 8080. */
const portOf = (given, env = process.env) => +(given.flags.KEYHOLE_PORT ?? env.KEYHOLE_PORT ?? given.settings.port ?? PORT) || PORT;

/** What the engine at `port` says of itself: { state, model, context }, `state` "loading", "ready" or "busy" (a request is
 *  with the model); null where nothing of Keyhole's answers there. `known`: that an engine of Keyhole's is at that port. */
async function asked(port, known) {
    const get = path => fetch(`http://127.0.0.1:${port}${path}`, { signal: AbortSignal.timeout(1500) }).catch(() => null), health = await get("/health");
    if (!health) return null;
    if (known && health.status === 503) return { state: "loading" }; // GET /v1/models waits for the load
    const models = await get("/v1/models").then(r => r?.json()).catch(() => null), served = models?.data?.[0];
    if (served?.owned_by !== "keyhole") return known ? { state: "loading" } : null; // another program's server
    const busy = health.ok && (await health.json().catch(() => ({}))).busy === true;
    return { state: busy ? "busy" : "ready", model: served.id, context: served.context_length ?? served.keyhole?.context ?? null };
}

/** The downloads under way, by whichever of Keyhole's programs: each file's name, its item's, its bytes here and in all, and
 *  the process that writes it. */
const coming = folder => ITEMS.flatMap(item => item.shards.flatMap(s => {
    const part = `${path.join(where(folder, item), s.name)}.part`, pid = holder(part);
    return pid > 0 ? [{ name: s.name, item: item.id, bytes_done: Math.min(s.size, fs.statSync(part, { throwIfNoEntry: false })?.size ?? 0), bytes_total: s.size, pid }] : [];
}));

/** What runs now: `engine` (its `state` "starting" until it answers; `by`, who started it: "keyhole-cli", "app", or null
 *  where that is not known), the `job` that holds the rig in an engine's place, and the `downloads`. */
export async function now(given, root = KEYHOLE) {
    const { line, engine } = await running(root), port = engine?.port ?? portOf(given), pid = +(/ \(process (\d+)\)$/.exec(line)?.[1] ?? 0) || null, serves = !!engine || /: (serve|chat)( \(|$)/.test(line);
    const said = line && !serves ? null : await asked(port, !!engine);
    const url = `http://127.0.0.1:${port}/v1`, since = engine ? new Date(engine.since).toISOString() : null;
    return {
        version: VERSION,
        engine: engine || said ? { state: said?.state ?? "starting", model: said?.model ?? engine?.model ?? null, url, port, context: said?.context ?? engine?.context ?? null, lan: engine?.lan ?? null, by: engine?.by ?? null, pid, since } : null,
        job: line && !engine && !said ? { what: says(line), pid } : null,
        downloads: coming(folderOf(given)),
    };
}

/** A time of today by its hour, another day's with its date before it. */
const clock = iso => { const at = new Date(iso), day = at.toDateString(); return `${day === new Date().toDateString() ? "" : `${day.slice(4, 10)}, `}${at.toTimeString().slice(0, 5)}`; };

/** `now` in words, a line each. */
export function sentences({ engine: e, job, downloads }) {
    const lines = [];
    if (e) {
        const to = `${e.url}${e.context ? `, with a context of ${e.context.toLocaleString("en-US")} tokens` : ""}`, name = e.model ?? "a model";
        lines.push(e.state === "starting" || e.state === "loading" ? `${name} is being loaded, to be served at ${to}.` : `${name} is served at ${to}${e.state === "busy" ? ", and is answering a request now" : ""}.`);
        const who = { "keyhole-cli": "keyhole-cli serve", app: "The app" }[e.by];
        lines.push(who ? `${who} started it at ${clock(e.since)}${e.pid ? ` (process ${e.pid})` : ""}: ${e.by === "app" ? "it is stopped on the app's Engine page" : "keyhole-cli stop ends it"}.` : "It was started by a script or from another folder of Keyhole, and is stopped there.");
    } else lines.push(job ? `No engine runs, but another job of Keyhole's does: ${job.what}. An engine started now waits for it to end.` : "No engine runs. keyhole-cli serve starts one.");
    return [...lines, ...downloads.map(d => `${d.name} is being downloaded: ${gb(d.bytes_done)} of ${gb(d.bytes_total)} (process ${d.pid}).`)];
}

/** Prints what runs, as one JSON object with `json`; gives the exit status, 0 whatever runs. */
export async function status(name, given, { json = false } = {}) {
    const found = await now(given);
    console.log(json ? JSON.stringify(found, null, 2) : sentences(found).join("\n"));
    return 0;
}
