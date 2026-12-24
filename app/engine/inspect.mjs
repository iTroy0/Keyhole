// The engine's check of a model file of one's own (`keyhole-engine inspect`), which the app asks for before it keeps or starts
// one (app.mjs) and keyhole-cli before it serves or tunes one (cli/plan.mjs); and `brief`, a short run of a program.
import { spawn } from "node:child_process";

/** Runs a short script to its end and gives its standard output and error, and its exit status; with `ms`, ends it
 *  if it is still there after that many milliseconds (its status is then -2). */
export function brief(program, args, options, ms = 0) {
    return new Promise(resolve => {
        const child = spawn(program, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], ...options });
        let out = "", err = "", late = false;
        const timer = ms ? setTimeout(() => { late = true; child.kill(); }, ms) : null;
        child.stdout.setEncoding("utf8").on("data", chunk => (out += chunk));
        child.stderr.setEncoding("utf8").on("data", chunk => (err += chunk));
        child.on("error", () => { clearTimeout(timer); resolve({ out, err, code: -1 }); });
        child.on("close", code => { clearTimeout(timer); resolve({ out, err, code: late ? -2 : code }); });
    });
}

/** What `keyhole-engine inspect` says of a model of one's own (`files`, as settings.mjs's `ownFiles` gives them): the
 *  engine's one JSON object (engine/src/cli/inspect.rs: ok, the family, the n-gram table, the drafting head chosen or
 *  refused, the vision file, errors and warnings), read from the files' headers alone, so in a second or two and with no
 *  GPU. `program` is the engine's command ([the exe], or a stand-in's [node, script]); it is run with no shell, each
 *  file one argument. An exit status of 1 (a start would stop) still gives the object; an engine that says nothing a
 *  reading takes, or takes more than `ms`, gives an object of the same form with the reason in `errors`. `repacked`
 *  sums the engine's `repacked_q8_0` by tensor: its tensors in all and each name's count and packings. */
export async function inspect(program, files, ms = 30000) {
    const head = files.mtp === "off" ? ["--no-mtp"] : ["--mtp", files.mtp === "custom" ? files.mtpFile : "default"];
    const args = ["inspect", files.model, ...(files.ple ? ["--ple", files.ple] : []), ...head, ...(files.vision ? ["--vision", files.vision] : []), "--json"];
    const done = await brief(program[0], [...program.slice(1), ...args], {}, ms);
    let said = null;
    try { said = JSON.parse(done.out.trim().split(/\r?\n/).filter(line => line.startsWith("{")).at(-1)); } catch {}
    if (!said || typeof said !== "object") {
        const why = done.code === -2 ? `the engine's check took more than ${ms / 1000} s` : done.code === -1 ? "the engine's program was not found"
            : `the engine's check said no result: ${(done.err.trim().split(/\r?\n/).at(-1) || `status ${done.code}`).slice(0, 300)}`;
        return { ok: false, file: files.model, errors: [why], warnings: [], repacked: { tensors: 0, by: [] } };
    }
    const by = [];
    for (const r of Array.isArray(said.repacked_q8_0) ? said.repacked_q8_0 : []) {
        const same = by.find(b => b.tensors === r.tensors);
        if (same) { same.count += +r.count || 0; same.from = [...new Set([...same.from, ...(r.from ?? [])])]; } else by.push({ tensors: String(r.tensors), count: +r.count || 0, from: [...(r.from ?? [])] });
    }
    return { ...said, ok: said.ok === true, errors: said.errors ?? [], warnings: said.warnings ?? [], repacked: { tensors: by.reduce((n, b) => n + b.count, 0), by } };
}
