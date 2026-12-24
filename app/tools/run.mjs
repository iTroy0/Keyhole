// Programs the tools run: Git's bash, found by its whole path, and a run of a program to its end, killed with all
// it started when it takes too long or the person stops it.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { WINDOWS } from "../common.mjs";
import { output } from "./output.mjs";
import { letters } from "./text.mjs";

const AFTER_MS = 250; // the output still taken once the program itself has ended (`run`)
const PLACED_MS = 1000; // the age at which a runner has surely put its program into its job (`endTree`)

/** Git's own bash on Windows, by its whole path: the one beside `given` (Git\bin\bash.exe),
 *  or beside the git.exe that the PATH has (in Git\cmd or Git\mingw64\bin). Never a plain "bash", which can be
 *  the one in System32, WSL's. It is the shell itself, Git\usr\bin\bash.exe, not its starter in Git\bin: a
 *  command is killed with all it started, and for that the process this program starts must be the shell (`run`). */
export function gitBash(given) {
    if (!WINDOWS) return given || "/bin/bash";
    const from = given ? [path.dirname(given)] : (process.env.PATH ?? "").split(path.delimiter).filter(dir => dir && fs.existsSync(path.join(dir, "git.exe")));
    for (const dir of from) {
        for (let home = dir; home !== path.dirname(home); home = path.dirname(home)) {
            if (fs.existsSync(path.join(home, "usr", "bin", "bash.exe"))) return path.join(home, "usr", "bin", "bash.exe");
        }
    }
    return "";
}

// On Windows the console that a command gets, which has no window, speaks UTF-8: cmd, PowerShell and the programs of
// Windows' own write to a pipe in their console's code page, and "né.txt" of a `cmd //c dir` came with � for its é. It
// takes some 15 ms.
const SPEAKS = WINDOWS ? "chcp.com 65001 > /dev/null 2>&1; " : "";

/** Git's bash's arguments and environment (`env`, the command's own: bash.mjs's `shellEnv`) that make it run `command`
 *  exactly as it is written. bash is an MSYS program, whose runtime parses its own command line again: a command given
 *  as an argument was not always the command that ran (one without a space lost its quotes and backslashes, had its *
 *  and ~ expanded and was cut at a newline, and in any one a doubled backslash was halved). A variable of the
 *  environment reaches bash as it is: bash takes the command from there and runs it (`eval`), and does not pass the
 *  variable on to the programs the command starts. */
export const exactly = (command, env) => ({ args: ["-c", `declare +x KEYHOLE_SHELL_COMMAND; ${SPEAKS}eval "$KEYHOLE_SHELL_COMMAND"`], env: { ...env, KEYHOLE_SHELL_COMMAND: command } });

/** Gives `take` what the program `child` writes, as text (text.mjs's `letters`), and gives what to call once it has ended, for
 *  the rest. A piece is taken a round of the event loop: on Windows a pipe that is filled again before its last piece is taken
 *  is read on and on, and a program that writes faster than that (cat of a large file that is no text) held the host's only
 *  thread for as long as it wrote: no Stop, no time limit, no page. */
export function hear(child, take) {
    const pipes = [child.stdout, child.stderr].map(pipe => {
        const read = letters();
        pipe.on("data", bytes => { take(read(bytes)); pipe.pause(); setImmediate(() => pipe.resume()); });
        return { pipe, read };
    });
    return () => { for (const { pipe, read } of pipes) { pipe.destroy(); take(read(null)); } };
}

/** A program `run` started (or a background job, host/jobs.mjs, or a dev server, host/dev-server.mjs), ended with
 *  everything it started: through its runner's own job where it is `jobbed`; else, for Git's bash (`shell`), with what
 *  Git's own `ps` knows it started (`run` says why); else by its process id and the tree Windows knows. Resolves once
 *  the end is made (the runner or taskkill has ended), so that a host that quits does not end before it.
 *  Of a runner nothing but itself is ended: with it goes the only handle of its job, and Windows ends all that is in the
 *  job at once. taskkill /T ended the last started first and the shell some milliseconds later, which could go on in
 *  between: of "npm test; rm -r dist", stopped in the tests, the rm could run (a file written in its place was there after
 *  1 stop of 180, and 35 of 560 on a busy PC; now after none of as many). A runner younger (`since`: its start) than
 *  PLACED_MS is ended at that age: one that has not yet put the program into its job leaves it behind, never begun and in
 *  no job, until the person signs out (4 of 200 commands stopped in their first 80 ms). */
export function endTree(child, { program, env, shell, jobbed, since = 0 }) {
    const end = pids => new Promise(resolve => spawn("taskkill", ["/F", "/T", ...pids.flatMap(pid => ["/PID", String(pid)])], { stdio: "ignore", windowsHide: true }).on("error", resolve).on("close", resolve));
    if (!WINDOWS) { try { process.kill(-child.pid, "SIGKILL"); } catch {} return Promise.resolve(); }
    if (jobbed) return new Promise(resolve => {
        child.once("exit", resolve);
        setTimeout(() => child.kill() || resolve(), Math.max(0, since + PLACED_MS - Date.now()));
        setTimeout(resolve, PLACED_MS + 2000).unref();
    });
    if (!shell) return end([child.pid]);
    return new Promise(resolve => {
        let listed = "", once = false;
        const then = pids => { if (!once) { once = true; end(pids).then(resolve); } };
        const ps = spawn(program, ["-c", "ps -e"], { windowsHide: true, stdio: ["ignore", "pipe", "ignore"], env });
        ps.stdout.on("data", chunk => (listed += chunk));
        ps.on("error", () => then([child.pid])).on("close", () => {
            const rows = listed.split("\n").map(line => line.trim().split(/\s+/).slice(0, 4).map(Number)).filter(row => row.length === 4 && !row.some(isNaN)); // PID PPID PGID WINPID
            const top = rows.find(row => row[3] === child.pid), mine = new Set(top ? [top[0]] : []);
            for (let grew = !!top; grew;) {
                grew = false;
                for (const [pid, parent, group] of rows) if (!mine.has(pid) && (group === top[0] || mine.has(parent))) grew = !!mine.add(pid);
            }
            then([child.pid, ...rows.filter(row => mine.has(row[0])).map(row => row[3])]);
        });
    });
}

/** Runs a program to its end and gives its output (standard output and error as they came, as output.mjs gives them, with
 *  its `keep`; up to AFTER_MS after the program itself ended: what it left running in the background runs on, unwaited
 *  for), its exit status, or the signal that ended it (`by`), and why it was killed if it was: after `seconds`, or when
 *  `signal` says stop. It is killed by its process id, with everything it started. `job` (job.mjs): on Windows the
 *  program runs through the engine's `job run`, in the host's job and in one of its own, so that killing that
 *  runner ends the program with all it started, and what it leaves running ends with the host. Without a job,
 *  `shell`: the program is Git's bash. What that starts, Windows does not know as its children (a program of Git's
 *  replaces the shell's copy that started it, and the trace of whose child it was goes with that copy), so
 *  `taskkill /T` alone left a `sleep` running; Git's own `ps` knows them: all in the shell's process group, and
 *  their children. */
export function run(program, args, { seconds, signal, env, shell, job, keep }) {
    return new Promise(resolve => {
        const jobbed = WINDOWS && !!job, since = Date.now();
        const child = jobbed
            ? spawn(job.exe, ["job", "run", job.name, program, ...args], { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], env })
            : spawn(program, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"], env, detached: !WINDOWS });
        const said = output(keep), rest = hear(child, said.take);
        let why = "";
        const kill = reason => {
            if (why || !child.pid) return;
            why = reason;
            endTree(child, { program, env, shell, jobbed, since });
        };
        const stop = () => kill("stopped by the user");
        const timer = setTimeout(() => kill(`killed after ${seconds} s: it took too long`), seconds * 1000);
        signal?.addEventListener("abort", stop, { once: true });
        if (signal?.aborted) stop();
        let over = false, after;
        const done = more => {
            if (over) return;
            over = true;
            clearTimeout(timer);
            clearTimeout(after);
            signal?.removeEventListener("abort", stop);
            rest();
            resolve({ ...said.end(), why, ...more });
        };
        child.on("error", e => {
            const missing = e.code === "ENOENT";
            if (!missing) said.take(`[it could not start: ${e.message}]\n`);
            done({ code: 1, missing });
        });
        child.on("close", (code, signal) => done({ code: code ?? 1, by: signal })); // `by`: the signal that ended it, where one did (Linux)
        // The program has ended, but what it left running in the background holds the output's pipes open, and
        // "close" would wait for that to end: a web server a command started with `&` in Git's bash kept a
        // command from ever coming back (its shell had ended; the server and the shell's copies that started it
        // had not, and a kill at the time limit found no shell left to start from). So the output is taken for a
        // moment more, then the pipes are let go and the run is over; what runs in the background runs on.
        child.on("exit", (code, signal) => { after = setTimeout(() => done({ code: code ?? 1, by: signal }), AFTER_MS); });
    });
}
