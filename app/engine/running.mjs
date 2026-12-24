// Which engine runs for whoever holds the rig: a record beside its lock, written as the app or keyhole-cli starts an engine
// (serve.mjs, `launch`), by which `keyhole-cli status` says what is served and where, and `keyhole-cli stop` asks an engine
// of its own to end. It counts only while the lock is held under the line it was written with, so that one a process left
// as it was ended hard says nothing. It is not in the lock's folder: the scripts clear a lock left behind with rmdir, which
// a second file there would stop. It holds no key.
import fs from "node:fs";
import path from "node:path";
import { nameOf } from "./modes.mjs";
import { alive, holder, shared, shown } from "./rig.mjs";

const RECORD = "rig.engine.json";

/** Writes the record of the engine `pid` for the holder `rig` ({ lock, line }): who started it (`by`: "app" or
 *  "keyhole-cli"), its stop file, and of its `serve` arguments and variables the model it names itself by, its port, its
 *  context, and whether the network's other devices are let in. A start never fails for it. */
export function note(rig, { by, pid, stop, args, env }) {
    if (!rig?.lock || !pid) return;
    const flag = name => { const at = args.lastIndexOf(name); return at < 0 ? undefined : args[at + 1]; };
    const said = { line: rig.line, by, pid, stop, since: Date.now(), model: flag("--name") ?? nameOf(args[0] ?? ""), port: +(flag("--port") ?? 8080), context: +(flag("--ctx") ?? 0), lan: !!env.KEYHOLE_LAN_KEY };
    try { fs.writeFileSync(path.join(path.dirname(rig.lock), RECORD), JSON.stringify(said)); } catch {}
}

/** Who holds the rig of Keyhole's folder `root` now, and the engine they started, if they noted one: { line, engine },
 *  `line` as `holder` gives it ("" for nobody), `engine` the record, or null. An engine that has a record and still runs
 *  is taken at its word; where there is none the holder's process is looked at (`holder`). */
export async function running(root) {
    if (process.env.KEYHOLE_RIG_HELD) return { line: "", engine: null };
    const base = shared(root), read = file => { try { return fs.readFileSync(path.join(base, file), "utf8").trim(); } catch { return ""; } }, line = read(path.join("rig.lock", "who"));
    let engine = null;
    try { engine = JSON.parse(read(RECORD)); } catch {}
    if (line && engine?.line === line && alive(engine.pid)) return { line: shown(line), engine };
    return { line: line ? await holder(root) : "", engine: null };
}
