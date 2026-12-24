// The tool Bash: a command in Git's bash, in the working folder.
import fs from "node:fs";
import path from "node:path";
import { WINDOWS, slash } from "../common.mjs";
import { exactly, run } from "./run.mjs";

/** The environment a command gets: the one this program was started in, without what is the host's or a client's own,
 *  and on Windows with what Git's starter of bash would add (Git's programs on the PATH); git stops below the folder's
 *  ceiling (`env.ceiling`, folder.mjs). The host's dev servers (host/dev-server.mjs) run in the same.
 *  And it says that nobody sits at a terminal. git opens no editor (a `git commit` without a message opened vim, which
 *  waited for its keys until the time limit) and asks for no password, but fails and says so; it names files with letters
 *  beyond ASCII as they are, not as "n\303\251.txt". Python writes to a pipe as it would to a terminal: in UTF-8, where a ✓
 *  ended the script with an error in Windows' older encoding, and each line at once, where a server's log stayed empty and
 *  a script ended at the time limit had said nothing. */
export function shellEnv(env) {
    const own = Object.fromEntries(Object.entries(process.env).filter(([name]) => !/^(KEYHOLE_|ANTHROPIC_|CLAUDE)/i.test(name)));
    if (WINDOWS && env.bash) {
        const git = path.resolve(env.bash, "..", "..", ".."), name = Object.keys(own).find(key => key.toUpperCase() === "PATH") ?? "PATH";
        own[name] = [path.join(git, "mingw64", "bin"), path.join(git, "usr", "bin"), own[name]].join(path.delimiter);
        own.MSYSTEM ??= "MINGW64";
    }
    if (env.ceiling) own.GIT_CEILING_DIRECTORIES = [own.GIT_CEILING_DIRECTORIES, env.ceiling].filter(Boolean).join(path.delimiter); // `ceiling`
    const set = Math.trunc(Number(own.GIT_CONFIG_COUNT)) || 0; // settings of git's that the environment names already
    Object.assign(own, { GIT_EDITOR: "true", GIT_SEQUENCE_EDITOR: "true", GIT_TERMINAL_PROMPT: "0", GIT_CONFIG_COUNT: String(set + 1), [`GIT_CONFIG_KEY_${set}`]: "core.quotepath", [`GIT_CONFIG_VALUE_${set}`]: "off" });
    own.PYTHONIOENCODING ??= "utf-8";
    own.PYTHONUNBUFFERED ??= "1";
    return own;
}

/** A command without what it quotes and the texts it carries (here-documents): what bash itself reads of it. */
const bare = command => command.replace(/<<-?\s*(['"]?)([A-Za-z_]\w*)\1[^\n]*\n[^]*?(\n[ \t]*\2(?=\s|$)|$)/g, " ").replace(/'[^']*'|"(?:\\[^]|[^"\\])*"/g, "''");

/** Why a command would do something else in Git's bash than what it says, or "": told before the person is asked about it
 *  (host/allow.mjs), since they would allow a command that does nothing, or does harm.
 *  - cmd /c ...: bash hands /c on as C:/, the drive, so cmd runs nothing, shows its first lines and ends without an error.
 *  - > nul: bash makes a file named nul, which Explorer cannot delete and git cannot add. */
export function misread(command) {
    if (!WINDOWS) return "";
    const text = bare(String(command ?? "")), kept = process.env.MSYS_NO_PATHCONV || process.env.MSYS2_ARG_CONV_EXCL || /\bMSYS(_NO_PATHCONV|2_ARG_CONV_EXCL)=/.test(text);
    const cmd = kept ? null : /(?:^|[\s;|&(`])cmd(?:\.exe)?((?:\s+\/[a-z](?::\w+)?)*\s+\/[ck])(?=[\s']|$)/i.exec(text);
    if (cmd) return `Git Bash turns cmd's${cmd[1]} into a path, and cmd would run nothing: it was not run. Write cmd${cmd[1].replaceAll("/", "//")}, or run the program without cmd`;
    if (/>\s*nul(?=$|[\s;|&)])/i.test(text)) return "in Git Bash > nul makes a file named nul, which Windows can hardly delete: it was not run. Write > /dev/null";
    return "";
}

/** What a command that did not do what it was for is told besides, by what shows in it (`done`: run.mjs's): that it asked,
 *  also where it then ended without an error, by a last line without its end that ends as a question does ("Go on? (y/N) ",
 *  "name: "; not the ] of a JSON answer). */
function hint(command, done) {
    const asked = /^.{0,200}(?:[?:] ?|[>)\]] |[[(]y(?:es)?\/no?[\])]:? ?)$/i.test(done.open) ? "it seems to have asked, and nobody answers a command here: give the answer in the command, by a flag such as --yes or as echo y | ..." : "";
    if (/^killed after/.test(done.why)) return asked || "a server, or a job of minutes: background: true. One that takes longer: timeout, up to 600. One that asks something: nobody answers here, give the answer in the command";
    if (asked || !done.code) return asked;
    if (/\b(?:powershell|pwsh)\b[^\n]*"(?:[^"\\]|\\.)*\$[\w{]/i.test(command)) return "in bash, $ inside double quotes is bash's own: put PowerShell's code in single quotes";
    if (WINDOWS && /(?:^|[\s=])[a-z]:\\[^\s\\]/i.test(bare(command))) return "in bash a \\ outside quotes is dropped: write the path with /";
    return "";
}

export async function bash(a, env) {
    if (!String(a.command ?? "").trim()) throw new Error("no command");
    if (!env.bash) throw new Error("Git for Windows' bash was not found on this PC: commands cannot run");
    // In the background (host/jobs.mjs): the job's number and its output's file, at once.
    if (a.background === true) {
        if (!env.jobs) throw new Error("background commands run in the app's chat only");
        return env.jobs.start(String(a.command), { chat: env.chat ?? "", call: env.call ?? "", env });
    }
    const seconds = Math.min(600, Math.max(1, Math.trunc(Number(a.timeout) || 120)));
    const { args, env: shell } = exactly(String(a.command), shellEnv(env));
    fs.statSync(process.cwd()); // where the folder is gone, that is said (words.mjs), and not a command that failed
    const done = await run(env.bash, args, { seconds, signal: env.signal, env: shell, shell: true, job: env.job, keep: env.jobs?.store && (() => env.jobs.store(env.chat ?? "")) });
    if (done.missing) throw new Error(`the shell could not start: ${env.bash} is not there any more. Commands cannot run until the app is started again: tell the user`);
    const ports = env.listening ? await env.listening.told(env.chat ?? "") : ""; // what began or stopped listening (listening.mjs)
    // A failed command's result names the folder it ran in: every command starts in the working folder, and a model that
    // had changed folder in one command took the next for being there, failed twice and asked `pwd` (results/clients.md).
    const more = hint(String(a.command), done);
    const text = (done.text || "(no output)") + (done.why ? `\n[${done.why}]` : done.code ? `\n[exit status ${done.by ?? done.code}, run in ${slash(process.cwd())}: each command starts there]` : "") + (more ? `\n[${more}]` : "") + (ports ? "\n" + ports : "");
    if (done.why || done.code) throw new Error(text);
    return text;
}
