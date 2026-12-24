// The engine's process, as the app starts and stops it, with no shell (code.sh's second half did this before): its
// log emptied first, its lines appended to the log, the switches it reads for the app (KEYHOLE_TURNS and KEYHOLE_TIMES:
// where each reply's experts and milliseconds went), and a stop asked through a file before the process is ended.
//
// Stopping: once the file KEYHOLE_STOP names is there, the engine stops by itself, leaving the GPU nothing to wait on
// (engine/src/gpu.rs, `stop`). Ended in the middle of a GPU submission instead, an engine often left Windows to reset the
// GPU (results/placement.md). So the file comes first, and the process is ended only if it is still there 3 s later;
// one that keeps chats on the drive writes the last of them first, within 20 s, and has 25 (`patience`).
// When it has ended, a line in the log says how: "the engine was stopped" or "error: the engine has ended".
//
// A watcher of its own (watch.mjs, apart from the app's process) frees the rig if the app is gone without stopping the
// engine, and on Linux does the same as a stop: the engine is never left running with nobody to use it. On Windows the
// engine ends with the app's process itself, hard (Node keeps the processes it starts in a job that Windows ends with
// it); it is not started apart from that job, since an engine that outlived both the app and its watcher (`taskkill /IM
// node.exe` ends both) would hold the RAM and VRAM the next start needs. The app's other engines, a measurement's runs
// (bench.mjs) and a file's make (models/make.mjs), are started with the same stop file and watcher (`stopFile`,
// `watched`, `ask`).
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { keepLog } from "../logs.mjs";
import { note } from "./running.mjs";

const WATCH = path.join(path.dirname(fileURLToPath(import.meta.url)), "watch.mjs");
let made = 0;

/** Whether anything answers on this port of 127.0.0.1 as the engine would. */
export const answers = port => fetch(`http://127.0.0.1:${port}/v1/models`, { signal: AbortSignal.timeout(2000) }).then(() => true, () => false);

/** A stop file for one engine of this process's, in `folder`, named for `what` it is: none there yet. Each engine has its
 *  own, so that a restart's next engine does not take the last one's for its own. */
export function stopFile(folder, what) {
    fs.mkdirSync(folder, { recursive: true });
    const file = path.join(folder, `${what}-${process.pid}-${++made}.stop`);
    fs.rmSync(file, { force: true });
    return file;
}

/** How long an engine asked to stop has, in ms: 3 s, or 25 where it may write a chat first (KEYHOLE_SAVED). */
const ENDS = 3000, SAVES = 25000;
export const patience = env => (env.KEYHOLE_SAVED && +(env.KEYHOLE_SAVED_GB ?? 20) > 0 ? SAVES : ENDS);

/** Starts the watcher of the engine `child` (watch.mjs), a process apart from this one: if this process is gone while the
 *  engine runs, the watcher makes `stop` (the engine's stop file; with none it ends the engine at once), ends the engine
 *  `ms` later if it is still there, and frees `rig` ({ lock, line }) if the lock is still under that line. */
export function watched(child, stop = "", rig = null, ms = ENDS) {
    if (!child.pid) return;
    spawn(process.execPath, [WATCH, String(process.pid), String(child.pid), stop, rig?.lock ?? "", rig?.line ?? "", String(ms)], { detached: true, stdio: "ignore", windowsHide: true }).unref();
}

/** Asks the engine `child` to stop through its file `stop`, and ends it if it is still there `ms` later; resolves with
 *  `ended`, its end. */
export async function ask(child, stop, ended, ms = ENDS) {
    if (child.exitCode !== null || child.signalCode !== null) return ended;
    fs.writeFileSync(stop, "");
    const gone = await Promise.race([ended.then(() => true), new Promise(resolve => setTimeout(() => resolve(false), ms).unref())]); // a process with nothing else to do ends with the engine
    if (!gone) child.kill();
    return ended;
}

/** Starts the engine: `program` is its command ([the exe] or a stand-in's [node, script]), `args` what follows
 *  `serve`. `rig`: the lock held for it ({ lock, line }), which the watcher frees if the app is gone. `first`: the
 *  app's own lines that open the log, before the engine's. With no `log` the engine's lines go where this process's own
 *  go, or to `heard(text)` as they come, without the app's switches (app/cli.mjs). `ends`: how long it has once it is asked
 *  to stop, asked then, since the app may switch the chats kept on the drive while it runs. `by`: who starts it, for the
 *  record beside the lock (running.mjs). Gives the child process, `file` (its stop file), `stop()` (asks, then ends;
 *  resolves once the process is gone), `ended` (resolves to the exit code), `stopped()`, whether it was asked to end by
 *  then, by whomever, and `error()`, why it could not start. */
export function launch({ root, program, args, env, log = null, rig, first = "", ends = () => patience(env), by = "app", heard = null }) {
    const folder = log ? path.dirname(log) : path.join(root, "results", "cache");
    fs.mkdirSync(folder, { recursive: true });
    if (log) {
        keepLog(log); // the last engine's lines, kept in results/cache/logs (app/logs.mjs)
        fs.writeFileSync(log, first); // emptied before the engine starts: whoever reads it from now on reads this engine's lines
    }
    const file = stopFile(folder, "code");
    const out = log ? fs.openSync(log, "a") : heard ? "pipe" : "inherit";
    const child = spawn(program[0], [...program.slice(1), "serve", ...args], { cwd: root, env: { ...env, KEYHOLE_STOP: file, ...(log && { KEYHOLE_TURNS: "1", KEYHOLE_TIMES: "1" }) },
        stdio: ["ignore", out, out], windowsHide: true });
    if (log) fs.closeSync(out);
    else if (heard) for (const stream of [child.stdout, child.stderr]) stream.setEncoding("utf8").on("data", heard);
    note(rig, { by, pid: child.pid, stop: file, args, env });
    let error = null, stopped = false;
    const ended = new Promise(resolve => {
        child.on("error", e => { error ??= e; resolve(-1); });
        child.on("exit", code => {
            stopped = fs.existsSync(file);
            // A log whose folder has gone takes no line: the host stays up and the end is still said to its waiters.
            if (log) try { fs.appendFileSync(log, stopped ? "the engine was stopped\n" : "error: the engine has ended\n"); } catch {}
            fs.rmSync(file, { force: true });
            resolve(code ?? -1);
        });
    });
    watched(child, file, rig, env.KEYHOLE_SAVED ? SAVES : ENDS);
    let stopping = null;
    return { child, file, stop: () => (stopping ??= ask(child, file, ended, ends())), ended, stopped: () => stopped, error: () => error };
}
