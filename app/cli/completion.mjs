// `keyhole-cli completion` (app/cli.mjs): the script by which bash or PowerShell completes keyhole-cli's commands, flags and
// models' names at the Tab key. The script asks this program at each Tab (`__complete`, the word's place and the words), by
// the table of the commands (commands.mjs) and what is in the models' folder, so that it holds after an update too. It
// starts Node.js itself, not keyhole-cli.cmd: cmd would read a half-typed word, and run what stands after an & in it.
import fs from "node:fs";
import path from "node:path";
import { DATA, KEYHOLE, WINDOWS } from "../common.mjs";
import { gb } from "../terminal.mjs";
import { COMMANDS, SHORT, VALUES } from "./commands.mjs";

const PROGRAM = path.join(KEYHOLE, WINDOWS ? "keyhole-cli.cmd" : "keyhole-cli"), CLI = path.join(KEYHOLE, "app", "cli.mjs");
/** A text as bash and as PowerShell take it whole, in single quotes. */
const sh = text => `'${text.replaceAll("'", "'\\''")}'`, ps = text => `'${text.replaceAll("'", "''")}'`;

const SCRIPTS = {
    bash: `# Completes keyhole-cli's commands, flags and names at the Tab key. For every shell, a line of ~/.bashrc:
#   eval "$(${sh(PROGRAM)} completion bash)"
_keyhole_cli() {
    local line IFS=$'\\n'
    COMPREPLY=()
    for line in $(${sh(process.execPath)} ${sh(CLI)} __complete "$((COMP_CWORD - 1))" "\${COMP_WORDS[@]:1}" 2> /dev/null); do COMPREPLY+=("\${line%%$'\\t'*}"); done
    [ \${#COMPREPLY[@]} -gt 0 ] || compopt -o default 2> /dev/null
}
complete -F _keyhole_cli keyhole-cli keyhole-cli.cmd`,
    powershell: `# Completes keyhole-cli's commands, flags and names at the Tab key. For every shell, a line of the file that $PROFILE names:
#   & ${ps(PROGRAM)} completion powershell | Out-String | Invoke-Expression
Register-ArgumentCompleter -Native -CommandName 'keyhole-cli' -ScriptBlock {
    param($word, $ast, $cursor)
    $words = @($ast.CommandElements | Select-Object -Skip 1 | Where-Object { $_.Extent.StartOffset -lt $cursor } | ForEach-Object { $_.Extent.Text.Trim([char]34, [char]39) })
    $at = if ($word) { $words.Count - 1 } else { $words.Count }
    & ${ps(process.execPath)} ${ps(CLI)} __complete $at @words 2>$null | ForEach-Object {
        $text, $tip = $_ -split [char]9, 2
        [System.Management.Automation.CompletionResult]::new($text, $text, 'ParameterValue', $tip)
    }
}`,
};
export const SHELLS = Object.keys(SCRIPTS);

/** Prints a shell's script; gives the exit status. */
export function completion(shell) {
    const script = SCRIPTS[String(shell).toLowerCase()] ?? (/^(pwsh|powershell\.exe)$/i.test(shell) ? SCRIPTS.powershell : null);
    if (!script) throw new Error(`there is no completion for ${shell}: ${SHELLS.join(" and ")} have one`);
    console.log(script);
    return 0;
}

/** What may stand at the place `at` of the `words` after keyhole-cli, each as [word, what it is]: a command, a flag of the
 *  command before it, or a name that `names(command, vars)` gives. A word that begins none but is a part of one name alone
 *  is that name (iq4x: qwen4-35b-iq4xs). A flag's value is the shell's to complete, as a folder's name. */
export async function complete(words, at, names) {
    const typed = words[at] ?? "", vars = {};
    let command = null, over = false;
    for (let i = 0; i < Math.min(at, words.length); i++) {
        const flag = VALUES[words[i]];
        if (flag) { if (words[i + 1] === "=") i++; if (++i >= at) return []; vars[flag.env] = words[i]; } // bash gives --port=1 as three words
        else if (words[i].startsWith("-") || words[i] === "=") continue;
        else if (!command) command = words[i] === "help" ? { name: "help" } : COMMANDS.find(c => c.name === words[i]) ?? { name: "" };
        else over = true;
    }
    const starting = list => list.filter(([word]) => word.startsWith(typed));
    if (typed.startsWith("-")) return starting([...Object.entries(command?.flags ?? {}), ["--help", "says how it is used"], ...(command ? [] : [["--version", "Keyhole's version"]])]);
    if (!command || (command.name === "help" && !over)) return starting([...COMMANDS.map(c => [c.name, c.says]), ...(command ? [] : [["help", "says more of a command"]])]);
    if (command.name === "completion" && !over) return starting(SHELLS.map(s => [s, `the script for ${s}`]));
    if (!/NAME/.test(command.takes ?? "") || over) return [];
    const all = await names(command.name, vars), found = starting(all), short = ([word, , own]) => own || word === word.toLowerCase();
    if (found.length) return typed ? found : found.filter(short); // the files' own names, the short ones' again, once a letter of them is typed
    const part = all.filter(name => short(name) && name[0].includes(typed.toLowerCase()));
    return part.length === 1 ? part : [];
}

/** The names for a command: of the files here for one that takes them from there, of the others for a pull; the words, and
 *  the files' own names after them; then, for a serve or a tune, those of the files of one's own that are there (`own`). */
async function names(command, vars) {
    const [{ STARTS, bytes }, { store }, { bytesHere, folderOf, here }] = await Promise.all([import("../models/catalog.mjs"), import("../settings.mjs"), import("./plan.mjs")]);
    const settings = store(path.join(DATA, "settings.json")).get(), folder = folderOf({ flags: vars, settings }), own = ["serve", "tune"].includes(command) ? settings.own.filter(p => fs.existsSync(p.model)) : [];
    const fit = STARTS.filter(({ file }) => (command === "pull" ? !here(folder, file) : command === "remove" ? bytesHere(folder, file) > 0 : here(folder, file)));
    return [...fit.map(s => [s.word, `${s.file.id}, ${s.mode.name.toLowerCase()}, ${gb(bytes(s.file))}`]), ...[...new Set(fit.map(s => s.file))].map(f => [f.id, `${f.quant}, ${gb(bytes(f))}`]), ...own.map(p => [p.name, "a file of your own", true])];
}

/** `__complete AT WORDS...`, what the scripts ask: a line for each word that may stand at AT, with what it is after a tab. */
export async function answer([at, ...words]) {
    process.stdout.write((await complete(words.map(w => SHORT[w] ?? w), +at, names)).map(([word, what]) => `${word}\t${what}\n`).join(""));
    return 0;
}
