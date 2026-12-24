// keyhole-cli's command line, read by the table of its commands (commands.mjs): flags in any order, before or after the
// words, --flag VALUE or --flag=VALUE, and -- before a word that begins with a dash. What it does not understand is an
// error that names the word at fault and what was likely meant; nothing is done then, and the status is 2 (app/cli.mjs).
import path from "node:path";
import { COMMANDS, SHORT, VALUES } from "./commands.mjs";
import { all, meant, near } from "./near.mjs";

/** An error of the command line itself (`usage`), of the command `of` where one was named. */
const wrong = (message, of = "") => Object.assign(new Error(message), { usage: true, of });

/** What `argv` asks for: { command, name, vars, on, help, version }. `command` is one of COMMANDS, null where none is
 *  named; `name`, the word after it; `vars`, the values given, by the launch scripts' variables; `on`, the other flags. */
export function read(argv) {
    const words = [], vars = {}, on = new Set(), flags = [];
    let ends = false, help = false, version = false, lacks = "";
    for (let i = 0; i < argv.length; i++) {
        const typed = argv[i], at = typed.startsWith("--") ? typed.indexOf("=") : -1, said = at < 0 ? typed : typed.slice(0, at), flag = SHORT[said] ?? said;
        if (ends || (!flag.startsWith("-") || flag === "-")) { words.push(typed); continue; }
        if (typed === "--") { ends = true; continue; }
        if (flag === "--help") help = true;
        else if (flag === "--version") version = true;
        else if (VALUES[flag]) {
            // The word after it, unless that is a flag too: a value was forgotten there.
            const value = at >= 0 ? typed.slice(at + 1) : argv[i + 1];
            if (!value || (at < 0 && value.startsWith("--"))) { lacks ||= flag; continue; }
            if (at < 0) i++;
            vars[VALUES[flag].env] = flag === "--models" ? path.resolve(value) : flag === "--ctx" && /^\d+k$/i.test(value) ? String(parseInt(value, 10) * 1024) : value; // 64k, as the app writes a context
        } else flags.push([flag, at >= 0]);
    }
    if (words[0] === "help") { help = true; words.shift(); }
    const [word, name, more] = words, command = COMMANDS.find(c => c.name === word) ?? null;
    if (word === "version" && !name) version = true;
    else if (word !== undefined && !command) throw wrong(`there is no command ${word || '""'}${meant(near(word, COMMANDS.map(c => [c.name, ...c.also])))}`);
    if (help || (version && !command)) return { command, help, version };
    if (!command) throw wrong(flags.length ? `${flags[0][0]} comes with a command` : "which command?");
    for (const [flag, valued] of [...flags, ...(version ? [["--version", false]] : [])]) {
        if (!command.flags[flag]) {
            const others = COMMANDS.filter(c => c.flags[flag]).map(c => c.name), close = near(flag, Object.keys(command.flags).map(f => [f]));
            throw wrong(`${command.name} has no flag ${flag}${close.length ? meant(close) : others.length ? `, ${all(others)} ${others.length > 1 ? "have" : "has"}` : ""}`, command.name);
        }
        if (valued) throw wrong(`${flag} takes no value`, command.name);
        on.add(flag);
    }
    if (lacks) throw wrong(`${lacks} needs a value after it`, command.name);
    const over = command.takes ? more : name;
    if (over !== undefined) throw wrong(`${command.name} takes ${command.takes ? "one" : "no"} name: "${over}" is one too many${vars.KEYHOLE_MODELS ? " (a folder with a space in its name goes in quotes)" : ""}`, command.name);
    if (/^\w/.test(command.takes) && !name) throw wrong(command.lacks ?? `which model? ${command.name} needs its name, and keyhole-cli list names them`, command.name);
    const both = command.wrong?.(on);
    if (both) throw wrong(both, command.name);
    return { command, name, vars, on, help, version };
}
