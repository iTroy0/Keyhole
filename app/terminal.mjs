// What keyhole-cli's commands print (app/cli.mjs, app/tune/command.mjs, app/host/update-command.mjs): their progress on
// one line of a terminal, and a failure as the JSON line that ends a command run with --json (docs/other-tools.md).
import { inWords } from "./cli/words.mjs";

/** The signals that ask a command to stop: Ctrl+C, a kill, the terminal closed, and on Windows Ctrl+Break, the one that a
 *  program there can send to another it started (Python's CTRL_BREAK_EVENT). Unheard, it ends the command hard, and its
 *  engine with it in the middle of the GPU's work. */
export const SIGNS = ["SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"];
/** A line for the person, on standard error: standard output is a command's result alone. */
export const say = line => console.error(line);
/** Bytes in GB, as the commands say them. */
export const gb = n => `${(n / 1e9).toFixed(1)} GB`;

/** `text` in `columns` letters at most: `name`, a long part of it, is shortened in its middle first, then the end is cut. */
export function fitted(text, columns, name = "") {
    const over = text.length - columns, keep = Math.max(12, name.length - over - 1), at = name ? text.indexOf(name) : -1;
    const short = over > 0 && at >= 0 && keep < name.length ? text.slice(0, at) + name.slice(0, Math.ceil(keep / 2)) + "\u2026" + name.slice(name.length - Math.floor(keep / 2)) + text.slice(at + name.length) : text;
    return short.length > columns ? short.slice(0, Math.max(0, columns - 1)) + "\u2026" : short;
}
/** One line of the progress, over the last one on a terminal, inside its width (a line folded there could not be written
 *  over); elsewhere a line when the step changes and every 2 s. `name`: the part of the text that may be shortened
 *  (`fitted`). `clear()` takes the line off the terminal, before a line that stays. With `quiet`, nothing. */
export function progress(out = process.stderr, { quiet = false } = {}) {
    let last = "", at = 0;
    const show = (step, text, name = "") => {
        if (quiet) return;
        if (out.isTTY) out.write(`\r${fitted(text, (out.columns || 80) - 1, name)}\x1b[K`);
        else if (step !== last || Date.now() - at > 2000) { out.write(`${text}\n`); at = Date.now(); }
        last = step;
    };
    show.clear = () => { if (out.isTTY && !quiet) out.write("\r\x1b[K"); };
    return show;
}
/** A time to wait, from its seconds: "under a minute", "12 min", "1 h 20 min". */
export const span = seconds => { const min = Math.ceil(seconds / 60); return seconds < 60 ? "under a minute" : min < 60 ? `${min} min` : `${Math.floor(min / 60)} h${min % 60 ? ` ${min % 60} min` : ""}`; };

/** The JSON line of a failure, the last of a command that runs with --json: a refusal (the rig held, an engine answering,
 *  the battery), a file that is not here, an engine that could not start or ended without its error line. None where the
 *  command wrote its own, or passed the engine's on (`told`). `stopped`: a stop was asked. */
export function errorLine(e) {
    if (e.told) return;
    process.stdout.write(`${JSON.stringify({ event: "error", message: inWords(e), stopped: !!e.stopped, exit_code: 1 })}\n`);
}
