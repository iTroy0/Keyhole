// How a command of keyhole-cli is ended before its time: Ctrl+C, a signal or its terminal closed, and a reader that went
// away (`keyhole-cli pull NAME --json | head`).
import { SIGNS, say } from "../terminal.mjs";
import { inWords } from "./words.mjs";

const STATUS = { SIGINT: 130, SIGTERM: 143, SIGHUP: 129, SIGBREAK: 130 }; // as a shell gives a program that the signal ended

/** Hears the signals for the command that runs. The first is the command's own to take, where it has a way to stop (a pull
 *  keeps what came, an engine is asked to end); a second one ends the program at once, and so does the first where the
 *  command has no such way. Where the program that reads what the command says is gone, it is stopped as if asked: standard
 *  output's reader, or standard error's where `lines()` does not say that standard output is what is read. */
export function hearEnds(lines = () => false) {
    let asked = 0, alone = false;
    for (const sign of SIGNS) process.on(sign, () => {
        if (++asked > 1 || process.listenerCount(sign) === 1) process.exit(STATUS[sign]);
        if (process.stderr.isTTY) setTimeout(() => say("stopping; Ctrl+C again ends it at once"), 1500).unref();
    });
    const gone = e => {
        if (alone) return;
        if (e.code !== "EPIPE" && e.code !== "EOF" && e.code !== "ERR_STREAM_DESTROYED") { say(`what this command says could not be written: ${inWords(e)}`); process.exit(1); } // into a file, on a full drive
        alone = true;
        if (process.listenerCount("SIGINT") === 1) process.exit(1);
        process.emit("SIGINT");
    };
    process.stdout.on("error", gone);
    process.stderr.on("error", e => { if (!lines()) gone(e); });
}
