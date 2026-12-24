// What keyhole-cli says of itself: the list of its commands, and each command's help, written from the table (commands.mjs).
import { VERSION } from "../version.mjs";
import { COMMANDS, VALUES } from "./commands.mjs";

/** `text` in lines of `width` letters at most, each after `before`, the first after `first` where it is given. */
export function wrap(text, width, before = "", first = before) {
    const lines = [];
    let line = first, bare = true;
    for (const word of text.split(" ")) {
        if (!bare && line.length + 1 + word.length > width) { lines.push(line); [line, bare] = [before, true]; }
        line += (bare ? "" : " ") + word;
        bare = false;
    }
    return [...lines, line].join("\n");
}
/** Rows of [term, text], the texts side by side in lines of `width` letters. */
function rows(list, width) {
    const wide = Math.max(...list.map(([term]) => term.length)) + 4;
    return list.map(([term, text]) => wrap(text, width, " ".repeat(wide), `  ${term}`.padEnd(wide))).join("\n");
}
/** A terminal's width for reading, 80 letters at most. */
const reading = (out = process.stdout) => Math.max(40, Math.min(80, out.columns || 80));

/** The commands, a line each, and how to begin. */
export function overview(width = reading()) {
    return [wrap(`keyhole-cli ${VERSION}: Keyhole's models and engine, without its window`, width), "",
        "usage: keyhole-cli COMMAND [NAME] [FLAGS]", "",
        rows(COMMANDS.map(c => [`${c.name} ${c.takes}`.trim(), c.says]), width), "",
        wrap("NAME is a file's name in the list, or its short name, such as qwen4-35b-iq4xs or iq4xs alone.", width), "",
        wrap("To begin, a download of some 35 GB, once, and then the model served until Ctrl+C:", width), "",
        "  keyhole-cli pull qwen4-35b-iq4xs", "  keyhole-cli serve qwen4-35b-iq4xs", "",
        wrap("keyhole-cli COMMAND --help says more of a command. For a program: --json, docs/other-tools.md. The exit status is 0 where it did what was asked, 1 where it failed, was refused or was stopped before its end, and 2 for a command line it did not understand.", width)].join("\n");
}

/** One command's help: its usage, what it does, its flags and examples. */
export function helpOf(command, width = reading()) {
    const flag = name => (VALUES[name] ? `${name} ${VALUES[name].value}` : name), flags = Object.entries(command.flags);
    return [wrap(["keyhole-cli", command.name, command.takes, ...flags.map(([name]) => `[${flag(name).replace(" ", "\u00a0")}]`)].filter(Boolean).join(" "), width, "         ", "usage: ").replaceAll("\u00a0", " "), "",
        ...command.help.flatMap(text => [wrap(text, width), ""]),
        ...(flags.length ? [rows(flags.map(([name, text]) => [flag(name), text]), width), ""] : []),
        ...command.examples.map(line => `  ${line}`)].join("\n");
}
