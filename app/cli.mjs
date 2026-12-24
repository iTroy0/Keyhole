#!/usr/bin/env node
// Keyhole without its window, for a terminal and for a program that starts the engine itself: the model files it runs and
// which of them are here, their downloads, and the engine served to other programs. It is the app's own catalog
// (models/catalog.mjs), downloads (models/download.mjs), settings (settings.mjs) and starts (engine/modes.mjs), so a file
// that came by one is there for the other, and a start here is the app's, flag for flag. docs/other-tools.md, "A program
// that starts the engine itself", says what a program reads of it.
//
//   node app/cli.mjs COMMAND [NAME] [FLAGS]      `node app/cli.mjs --help` lists the commands, COMMAND --help says more of one
//
// The commands and their flags are the table of cli/commands.mjs, by which the command line is read (cli/args.mjs) and the
// help written (cli/help.mjs). Each command is a file of cli/, read when it is asked for alone, so that the program is
// quick to begin; an update is host/update-command.mjs, a tune's run tune/command.mjs.
//
// NAME is a name of the list, which is also the model's id on the server; or a start's word (chat.sh's, such as
// qwen4-35b-iq4xs), which names the mode too, where a file's name alone is the first mode the app lists for it; or either
// in short, iq4xs or UD-IQ4_XS (cli/plan.mjs, `startOf`). What no
// flag says is what chat.sh's variable says (KEYHOLE_CTX, KEYHOLE_PORT, KEYHOLE_RAM_GB, KEYHOLE_MODELS and the others of
// docs/setup.md), else the app's setting, else this PC's own default (fit.mjs). `keyhole-cli` in Keyhole's folder
// (keyhole-cli.cmd) is this program, on a release's own Node.js.
//
// The exit status: 0, it did what was asked (a serve that was asked to stop, a tune whatever it found); 1, it failed, was
// refused, or was stopped before its end; 2, the command line was not understood, and nothing was done. A command's result
// goes to standard output, everything else it says to standard error.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DATA, fold } from "./common.mjs";
import { hearEnds } from "./cli/ends.mjs";
import { inWords, isFault } from "./cli/words.mjs";
import { errorLine, say } from "./terminal.mjs";
import { VERSION } from "./version.mjs";

/** One command; gives its exit status. `own`: the engine's program and the downloads' GET of a check (app/tests/cli.mjs),
 *  and the folder, version, fetch and public keys of an update's (app/tests/updates.mjs). */
export async function main(argv, own = {}) {
    let asked = null;
    hearEnds(() => !!asked?.on?.has("--json"));
    if (argv[0] === "__complete") return (await import("./cli/completion.mjs")).answer(argv.slice(1)); // a shell's Tab key
    const { read } = await import("./cli/args.mjs");
    try { asked = read(argv); } catch (e) {
        if (!e.usage) throw e;
        if (!argv.length) say((await import("./cli/help.mjs")).overview());
        else say(`${e.message}\n${e.of ? `keyhole-cli ${e.of} --help says how it is used` : "keyhole-cli --help lists the commands"}`);
        return 2;
    }
    const { command, name, vars: flags, on } = asked;
    if (asked.help) {
        const { helpOf, overview } = await import("./cli/help.mjs");
        console.log(command ? helpOf(command) : overview());
        return 0;
    }
    if (!command) { console.log(`keyhole-cli ${VERSION}`); return 0; } // --version
    try { return await run(command, name, flags, on, own); } catch (e) {
        if (on.has("--json")) errorLine(e); // a failure is a line on standard output too, the same on every command
        throw e;
    }
}

/** The command itself. An update and a shell's script read nothing of the models, the settings or this PC's parts. */
async function run(command, name, flags, on, own) {
    const how = { ...own, ...Object.fromEntries(["json", "quiet", "yes", "check", "forget", "share"].map(f => [f, on.has(`--${f}`)])) }, lan = on.has("--lan");
    if (command.name === "update") return (await import("./host/update-command.mjs")).updateCommand({ ...how, get: own.fetched });
    if (command.name === "completion") return (await import("./cli/completion.mjs")).completion(name);
    const { store } = await import("./settings.mjs"), { loadsKept } = await import("./engine/load.mjs");
    const kept = store(path.join(DATA, "settings.json")), trouble = kept.trouble();
    if (trouble) say(trouble.says);
    if (lan && !kept.get().lanKey) kept.set({ lanKey: null }); // one is made, and kept for the next start
    const given = { flags, settings: { ...kept.get(), ...(lan && { lan }) }, absent: kept.absent(), loads: loadsKept(kept.file), pc: command.pc ? await (await import("./pc.mjs")).parts() : null };
    return (await import(`./cli/${command.name}.mjs`))[command.name](name, given, how);
}

if (process.argv[1] && fold(fs.realpathSync(process.argv[1])) === fold(fileURLToPath(import.meta.url))) {
    // The status is left to the process's own end: a long list into a pipe is still being written here.
    main(process.argv.slice(2)).then(code => (process.exitCode = code), async e => {
        // A failure in words; one of the program's own making (a TypeError) with where it was, the home folder as ~.
        say(!isFault(e) ? inWords(e) : `${(await import("./logs.mjs")).tilde(e.stack)}\nThis is a fault in keyhole-cli itself: please tell of it, with these lines, at https://github.com/iTroy0/Keyhole/issues`);
        process.exitCode = 1;
    });
}
