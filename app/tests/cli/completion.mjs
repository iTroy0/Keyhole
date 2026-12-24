// keyhole-cli's completion (app/cli/completion.mjs): what may stand at a place of the line, and the script in the system's own
// shell, PowerShell on Windows, bash elsewhere. app/tests/cli.mjs runs it with its kit.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { complete } from "../../cli/completion.mjs";
import { COMMANDS } from "../../cli/commands.mjs";
import { WINDOWS } from "../../common.mjs";

export async function completions({ whole, env, top, folder, IQ4 }) {
    const asked = [], names = async (command, vars) => { asked.push([command, vars]); return [["qwen4-35b-iq4xs", "a"], ["qwen4-35b-q5km", "b"], ["Qwen4-35B-A3B-UD-IQ4_XS", "c"]]; };
    const at = async (line, i = line.length - 1) => (await complete(line, i, names)).map(([word]) => word), commands = COMMANDS.map(c => c.name);
    assert.deepEqual([await at([""]), await at(["st"]), await at(["--json", "st"]), await at(["nothing", ""]), await at([], 0)], [[...commands, "help"], ["status", "stop"], ["status", "stop"], [], [...commands, "help"]]);
    assert.deepEqual([await at(["-"]), await at(["update", "--"]), await at(["serve", "m", "--p"])], [["--help", "--version"], ["--check", "--quiet", "--json", "--help"], ["--port"]]);
    assert.deepEqual([await at(["serve", ""]), await at(["serve", "Q"]), await at(["serve", "iq4"]), await at(["serve", "xs"]), await at(["serve", "zz"]), await at(["serve", "m", ""]), await at(["list", ""])],
        [["qwen4-35b-iq4xs", "qwen4-35b-q5km"], ["Qwen4-35B-A3B-UD-IQ4_XS"], ["qwen4-35b-iq4xs"], ["qwen4-35b-iq4xs"], [], [], []]);
    // A flag's value is the shell's to complete, --flag=value of bash's three words among them; the folder given is asked for.
    assert.deepEqual([await at(["serve", "--port", ""]), await at(["serve", "--models", "x"]), await at(["serve", "--port", "=", "8"]), await at(["serve", "--port", "=", "80", "qwen4-35b-q"]), await at(["remove", "--models", "D:\\x", "q"])],
        [[], [], [], ["qwen4-35b-q5km"], ["qwen4-35b-iq4xs", "qwen4-35b-q5km"]]);
    assert.deepEqual(asked.at(-1), ["remove", { KEYHOLE_MODELS: "D:\\x" }]);
    assert.deepEqual([await at(["help", "t"]), await at(["help", "tune", ""]), await at(["completion", ""])], [["tune"], [], ["bash", "powershell"]]);

    // The command itself: a serve's names are the files here, a pull's the others; each with what it is.
    assert.deepEqual(await whole(["__complete", "1", "serve"]), [0, `qwen4-35b-iq4xs\t${IQ4}, exact, 32.0 GB\n`, ""]);
    const [, others] = await whole(["__complete", "1", "pull"]);
    assert.ok(others.includes("qwen4-35b-q5km\t") && !others.includes("qwen4-35b-iq4xs\t"), others);
    assert.deepEqual(await whole(["completion"]), [2, "", "which shell? bash or powershell\nkeyhole-cli completion --help says how it is used\n"]);
    assert.deepEqual(await whole(["completion", "fish"]), [1, "", "there is no completion for fish: bash and powershell have one\n"]);
    // The script in a shell, which asks this program; a word half typed with an & in it is a word, and runs nothing.
    const [code, script] = await whole(["completion", WINDOWS ? "powershell" : "bash"]), ran = path.join(top, "ran.txt"), file = path.join(top, WINDOWS ? "tab.ps1" : "tab.sh");
    assert.equal(code, 0);
    fs.writeFileSync(file, WINDOWS ? `${script}\n(TabExpansion2 '.\\keyhole-cli serve iq' 22).CompletionMatches.CompletionText\n(TabExpansion2 'keyhole-cli serve ''x&echo 1>"${ran}"''' ${30 + ran.length}).CompletionMatches.CompletionText\n'end'\n`
        : `${script}\nfor word in iq 'x&echo 1>${ran}'; do COMP_WORDS=(./keyhole-cli serve "$word") COMP_CWORD=2; _keyhole_cli 2> /dev/null; echo "\${COMPREPLY[*]}"; done\ncomplete -p keyhole-cli\n`);
    const shell = WINDOWS ? spawnSync("powershell", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", file], { env, encoding: "utf8", windowsHide: true }) : spawnSync("bash", [file], { env, encoding: "utf8" });
    assert.deepEqual([shell.stdout.trim().split(/\r?\n/).filter(Boolean), fs.existsSync(ran)], [["qwen4-35b-iq4xs", WINDOWS ? "end" : "complete -F _keyhole_cli keyhole-cli"], false], shell.stderr);
}
