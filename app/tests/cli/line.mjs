// keyhole-cli's command line as it is read (app/cli/args.mjs), what it says to a mistyped one, and its help. No process, no
// file: app/tests/cli.mjs runs it.
import assert from "node:assert/strict";
import path from "node:path";
import { read } from "../../cli/args.mjs";
import { COMMANDS } from "../../cli/commands.mjs";
import { helpOf, overview, wrap } from "../../cli/help.mjs";
import { distance, near } from "../../cli/near.mjs";

export function line() {
    const of = typed => { const { command, name, vars, on, help, version } = read(typed); return [command?.name ?? null, name, vars, [...on ?? []], !!help, !!version]; };
    // Flags before or after the words, with = or a space, the last of two the one that counts; a word after -- is no flag.
    assert.deepEqual(of(["serve", "m", "--port", "9000", "--ctx=8192", "--lan"]), ["serve", "m", { KEYHOLE_PORT: "9000", KEYHOLE_CTX: "8192" }, ["--lan"], false, false]);
    assert.deepEqual(of(["--json", "--models=a=b", "list"]), ["list", undefined, { KEYHOLE_MODELS: path.resolve("a=b") }, ["--json"], false, false]);
    assert.deepEqual(of(["serve", "m", "--port", "1", "--port", "2"])[2], { KEYHOLE_PORT: "2" });
    assert.deepEqual(of(["serve", "--", "--odd"])[1], "--odd");
    assert.deepEqual([of(["serve", "--ctx", "64k"])[2], of(["serve", "--ctx=256K"])[2], of(["serve", "--ctx", "6k4"])[2]].map(v => v.KEYHOLE_CTX), ["65536", "262144", "6k4"]);
    assert.deepEqual(of(["pull", "m", "--ctx", "8192"]).slice(0, 3), ["pull", "m", { KEYHOLE_CTX: "8192" }], "a value for another command is taken, as before");
    // Help and the version, however they are asked for, whatever else is on the line.
    for (const typed of [["--help"], ["-h"], ["/?"], ["help"]]) assert.deepEqual([of(typed)[0], of(typed)[4]], [null, true], typed.join(" "));
    for (const typed of [["serve", "--help"], ["serve", "m", "--odd", "-h"], ["help", "serve"], ["--help", "serve"]]) assert.deepEqual([of(typed)[0], of(typed)[4]], ["serve", true], typed.join(" "));
    for (const typed of [["--version"], ["-v"], ["version"]]) assert.deepEqual([of(typed)[0], of(typed)[5]], [null, true], typed.join(" "));
    // What is not understood is named, with what was likely meant.
    const says = typed => { try { read(typed); } catch (e) { assert.ok(e.usage, e.stack); return e.message; } throw new Error(`${typed.join(" ")} was taken`); };
    for (const [typed, message] of [
        ["lst", "there is no command lst: did you mean list?"], ["Serve m", "there is no command Serve: did you mean serve?"], ["download m", "there is no command download: did you mean pull?"],
        ["run m", "there is no command run: did you mean serve?"], ["frobnicate", "there is no command frobnicate"], ["help nothing", "there is no command nothing"],
        ["serve m --prot 9000", "serve has no flag --prot: did you mean --port?"], ["serve m -port 9000", "serve has no flag -port: did you mean --port?"], ["list --lan", "list has no flag --lan, serve has"],
        ["pull m --check", "pull has no flag --check, tune and update have"], ["update --key x", "update has no flag --key"], ["serve m --version", "serve has no flag --version"],
        ["serve m --ctx", "--ctx needs a value after it"], ["serve m --port --lan", "--port needs a value after it"], ["serve m --port=", "--port needs a value after it"], ["serve m --lan=yes", "--lan takes no value"],
        ["serve m n", "serve takes one name: \"n\" is one too many"], ["list m", "list takes no name: \"m\" is one too many"], ["list --models a b", "list takes no name: \"b\" is one too many (a folder with a space in its name goes in quotes)"],
        ["pull", "which model? pull needs its name, and keyhole-cli list names them"], ["--json", "--json comes with a command"], ["tune --check --forget", "--check judges a saved tune and --forget drops it: give one of them"],
    ]) assert.equal(says(typed.split(" ")), message);
    assert.throws(() => read([]), /which command/);
    assert.deepEqual([distance("serve", "serve"), distance("srve", "serve"), distance("prot", "port"), distance("", "abc"), distance("kitten", "sitting")], [0, 1, 1, 3, 3]);
    assert.deepEqual([near("ls", [["list", "ls"], ["ps"]]), near("iq4", [["a-iq4xs"], ["b-iq4nl"], ["c"]]), near("zz", [["list"]])], [["list"], ["a-iq4xs", "b-iq4nl"], []]);
    // The help: every command in the list of them, every flag of a command in its own, each line inside its width.
    for (const width of [80, 60]) {
        const whole = overview(width), pages = COMMANDS.map(c => [c, helpOf(c, width)]);
        for (const c of COMMANDS) assert.ok(new RegExp(`^  ${c.name}\\b`, "m").test(whole), c.name);
        for (const [c, page] of pages) for (const flag of Object.keys(c.flags)) assert.ok(page.includes(`\n  ${flag}`) && page.includes(`[${flag}`), `${c.name} ${flag}`);
        for (const c of COMMANDS) for (const example of c.examples) assert.ok(!example.includes("  ") && read(example.replace(/"[^"]*"/, "DIR").split(" ").slice(1)).command === c, example);
        const long = [whole, ...pages.map(([, page]) => page)].join("\n").split("\n").filter(l => l.length > width && !/^  keyhole-cli /.test(l));
        assert.deepEqual(long, []);
    }
    assert.equal(wrap("one two three", 8, "  ", "- "), "- one\n  two\n  three");
}
