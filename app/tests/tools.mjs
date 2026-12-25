// The model's tools against what real folders hold: `node app/tests/tools.mjs`. No model and no outside request. Each check
// is a fault that a tool had: it said that nothing was there where something was, lost what a file held, or told the model
// neither what had happened nor what to do. host.mjs has the tools' plain work, the questions and the conversation.
// Everything happens in a folder of its own under the system's temporary one, which is removed at the end.
import assert from "node:assert";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { WINDOWS, slash } from "../common.mjs";
import { decide } from "../host/allow.mjs";
import { jobs } from "../host/jobs.mjs";
import { start } from "../host/start.mjs";
import { TOOLS } from "../tools/index.mjs";
import { toolJob } from "../tools/job.mjs";
import { output } from "../tools/output.mjs";
import { gitBash } from "../tools/run.mjs";
import { walk } from "../tools/walk.mjs";
import { text } from "../tools/web.mjs";
import { words } from "../tools/words.mjs";
import { engine } from "./fake.mjs";
import { page, sleep } from "./side.mjs";

const home = fs.mkdtempSync(path.join(fs.realpathSync.native(os.tmpdir()), "keyhole-tools-")), folder = path.join(home, "project"), outside = path.join(home, "outside");
for (const dir of [folder, outside]) fs.mkdirSync(dir);
process.chdir(folder);
const root = fs.realpathSync(folder);
const env = { bash: gitBash(), ports: [], sees: false, signal: null, chat: "tools" };
/** A file of the folder, with the folders its path needs. */
const put = (name, text) => { fs.mkdirSync(path.dirname(path.resolve(name)), { recursive: true }); fs.writeFileSync(name, text); };
/** What the model is told of a call: its result, or its failure after "failed: ". */
const told = async (name, input, more) => {
    try { const out = await TOOLS[name].run(input, { ...env, ...more }); return typeof out === "string" ? out : out.text; } catch (e) { return "failed: " + (e.cause?.message ?? e.message); }
};
/** Each of `cases`, [what a call is given, what the model is told]: a text whole, or a pattern. */
const all = async (name, cases) => {
    for (const [input, said, more] of cases) {
        const got = await told(name, input, more), what = `${name} ${JSON.stringify(input)}: ${got}`;
        if (typeof said === "string") assert.strictEqual(got, said, what); else assert.match(got, said, what);
    }
};
const sorted = text => text.split("\n").sort().join("\n");
const holds = (name, text) => assert.strictEqual(fs.readFileSync(name, typeof text === "string" ? "utf8" : null).toString(typeof text === "string" ? "utf8" : "latin1"), text.toString(typeof text === "string" ? "utf8" : "latin1"), name);
// The same through the host, as the app runs them: `calls`, a reply's calls each [name, input], and what the model is sent
// back for each. Nothing is asked, but for what is never allowed.
const fake = await engine(), host = await start({ engine: fake.url, ctx: 32768, effort: "medium", log: "", bash: gitBash(), chats: path.join(home, "chats"), quiet: true, listening: null, look: null, job: null }), side = await page(host);
await side.post("/api/allow", { all: true });
const another = async () => { await side.post("/api/new"); await side.until(s => !s.chat.items.length, "a new conversation"); };
const reply = async (...calls) => {
    fake.script.push({ blocks: calls.map(([name, input]) => ({ name, input })) }, { blocks: [{ text: "ok" }] });
    await side.turn("go");
    return fake.seen.at(-1).messages.at(-1).content.filter(b => b.type === "tool_result").map(b => (b.is_error ? "failed: " : "") + b.content);
};

try {
    // 1. Glob: the ways a model writes a pattern, each of which gave "no files" of files that were there; a folder that is
    // not there, or is a file; and what a search passed over.
    for (const name of ["src/app.js", "src/app.test.ts", "src/[slug]/page.tsx", "README.md", "node_modules/lib/index.js", "target/notes.js"]) put(name, "teal\n");
    const found = async (pattern, ...files) => assert.strictEqual(sorted(await told("Glob", { pattern })), sorted(files.join("\n")), pattern);
    await found("./src/*.js", "src/app.js");
    await found(slash(root) + "/src/*.js", "src/app.js");
    if (WINDOWS) await found("/" + slash(root).replace(":", "") + "/src/*.js", "src/app.js"); // as Git Bash writes it
    await found("/src/*.js", "src/app.js");
    await found("./*.*", "README.md"); // the folder's own files alone
    await found("**/*.[jt]s", "src/app.js", "src/app.test.ts", "target/notes.js");
    await found("**/*.[!j]*", "README.md", "src/app.test.ts", "src/[slug]/page.tsx");
    await found("src/[slug]/*", "src/[slug]/page.tsx"); // a folder of that very name
    await found("{src/**/*.js,**/*.md}", "README.md", "src/app.js");
    await found("**/*.{js,{test.ts,tsx}}", "src/app.js", "src/app.test.ts", "src/[slug]/page.tsx", "target/notes.js");
    await found("*.md, src/*.js", "README.md", "src/app.js");
    put("a b, c.txt", "x");
    await found("a b, c.txt", "a b, c.txt"); // a name with a space and a comma is no list
    await found("node_modules/lib/*.js", "node_modules/lib/index.js"); // passed over but where it is named
    await all("Glob", [
        [{ pattern: "src/*.js", path: "src" }, "src/app.js"], // the folder named twice
        [{ pattern: "*.rs" }, "no files\n[not searched: node_modules. Name one in path to search it]"],
        [{ pattern: "src" }, "no files\n[src is a folder: src/** lists its files]"],
        [{ pattern: "*.js", path: "srcc" }, "failed: srcc: no such folder"],
        [{ pattern: "*.js", path: "~/none" }, `failed: ~/none: no such folder. ~ is the home folder in commands alone: give the whole path, ${slash(os.homedir())}/none`],
        [{ pattern: "*.js", path: "src/app.js" }, "failed: src/app.js is a file: path names the folder to look in"],
        [{ pattern: "../outside/*" }, /^failed: the pattern \.\.\/outside\/\* leads out of .+\/project: name the folder in path, and the files in it in the pattern$/],
    ]);

    // 2. The order of a search: the folder's own files, then a level at a time, and last what .gitignore names. A build's
    // folder of 30,000 files that stood before src had ended the search, with "no files" for a file of src. `target` is
    // passed over where a build made it, and searched where it is the project's own.
    put("walked/.gitignore", "# made\n/build/\n*.cache\nout/deep\n!kept\n");
    for (const name of ["build/a/made.js", "a.cache/made.js", "out/deep/made.js", "out/own.js", "src/deep/app.js", "top.js", "rust/Cargo.toml", "rust/target/made.js"]) put("walked/" + name, "x");
    const walked = more => { const seen = { over: new Set(), cut: false }; return [[...walk(path.join(root, "walked"), { told: seen, ...more })].map(file => slash(path.relative(path.join(root, "walked"), file))), [...seen.over], seen.cut]; };
    assert.deepStrictEqual(walked(), [[".gitignore", "top.js", "out/own.js", "rust/Cargo.toml", "src/deep/app.js", "a.cache/made.js", "out/deep/made.js", "build/a/made.js"], ["target"], false]);
    assert.deepStrictEqual(walked({ entries: 8 }).slice(1), [[], true]); // it ends early, and says so
    fs.rmSync("walked", { recursive: true });
    // A search that is not over in the moment it may take of the host's only thread goes on in one of its own.
    {
        const now = performance.now.bind(performance);
        let late = 0;
        performance.now = () => now() + (late += 60);
        let going;
        try { going = TOOLS.Glob.run({ pattern: "src/**/*.js" }, env); } finally { performance.now = now; }
        assert.ok(going instanceof Promise, "the search went on on the host's thread");
        assert.strictEqual(await going, "src/app.js");
    }

    // 3. Grep: the same patterns in `glob`, one with a file's path; patterns as grep and ripgrep read them; what cannot be
    // found, said with why; the part of a long line that matches; large files; other encodings.
    put("src/two.js", "function  go(a) { return foo(a); }\nconst Teal = 1;\n");
    put("dist/bundle.js", "x".repeat(3000) + " needle " + "y".repeat(3000) + "\n");
    await all("Grep", [
        [{ pattern: "teal", path: "src/app.js", glob: "*.js" }, "src/app.js:1: teal"],
        [{ pattern: "^teal", glob: "*.md,*.ts" }, "README.md:1: teal\nsrc/app.test.ts:1: teal"],
        [{ pattern: "^teal", glob: "./src/*.js" }, "src/app.js:1: teal"],
        [{ pattern: "^teal", glob: "!*.js" }, "README.md:1: teal\nsrc/app.test.ts:1: teal\nsrc/[slug]/page.tsx:1: teal"],
        [{ pattern: "teal", glob: "*.tsxx" }, "no matches\n[no file matches the glob *.tsxx]\n[not searched: node_modules. Name one in path to search it]"],
        [{ pattern: "(?i)TEAL =" }, "src/two.js:2: const Teal = 1;"],
        [{ pattern: "function[[:space:]]+go" }, "src/two.js:1: function  go(a) { return foo(a); }"],
        [{ pattern: "foo(" }, "failed: the pattern is not a regular expression: /foo(/: Unterminated group. To find it as plain text: foo\\("],
        [{ pattern: "a;\\n}" }, /^failed: a search looks at one line at a time, so a pattern with \\n finds nothing/],
        [{ pattern: "foo[^\\n]*;" }, "src/two.js:1: function  go(a) { return foo(a); }"], // a class that leaves line ends out asks for none
        [{ pattern: "teal", path: "app.js" }, "failed: app.js: no such file or folder. The folder has src/app.js"],
        [{ pattern: "teal", path: "src/*.js" }, "failed: src/*.js: no such file or folder. A pattern goes into glob"],
        [{ pattern: "needle" }, /^dist\/bundle\.js:1: …x+ needle y+…$/],
    ]);
    assert.ok((await told("Grep", { pattern: "needle" })).length < 340, "a long line comes whole");
    put("big.log", ("z".repeat(99) + "\n").repeat(90000) + "the needle\n" + ("z".repeat(99) + "\n").repeat(500)); // 9 MB, more than is read at once
    fs.rmSync("dist", { recursive: true });
    assert.strictEqual(await told("Grep", { pattern: "needle", path: "big.log" }), "big.log:90001: the needle"); // files over 2 MB were left out without a word
    assert.strictEqual(await told("Grep", { pattern: "needle", glob: "*.log", context: 1 }), `big.log-90000- ${"z".repeat(99)}\nbig.log:90001: the needle\nbig.log-90002- ${"z".repeat(99)}`);
    fs.rmSync("big.log");
    put("wide.txt", ("w".repeat(290) + " hit\n").repeat(500));
    assert.ok((await told("Grep", { pattern: "hit", path: "wide.txt", context: 10 })).length < 17000, "a result holds as many characters as a Read's");
    assert.ok((await told("Grep", { pattern: "hit", path: "wide.txt", context: 10 }, { scale: () => 3 })).length > 30000); // and more as a Read does
    put("old.txt", Buffer.from("needle caf\xe9\n", "latin1"));
    put("wide16.txt", Buffer.from("\ufeffneedle café\r\n", "utf16le"));
    put("bytes.dat", Buffer.from("needle\0\x01"));
    put("mark.txt", "\ufeffa = 1\nb = 2\n");
    assert.strictEqual(await told("Grep", { pattern: "^[ab] =" }), "mark.txt:1: a = 1\nmark.txt:2: b = 2"); // the first line begins after the byte-order mark
    assert.strictEqual(sorted(await told("Grep", { pattern: "needle café" })), "old.txt:1: needle café\nwide16.txt:1: needle café");
    assert.strictEqual(await told("Grep", { pattern: "needle", path: "bytes.dat" }), "no matches: bytes.dat is not a text file");

    // 4. Read: a file in another encoding is read as what it is, and said to be so; a byte-order mark is no character of the
    // first line; a long line's cut says how the rest is reached; the end of a file by a negative offset; a path that leads
    // to no file is told where one of its name is; a folder is told with what it holds.
    put("long.json", `{"a":"${"x".repeat(5000)}"}\nend\n`);
    put("ten.log", Array.from({ length: 10 }, (x, i) => `line ${i + 1}\n`).join(""));
    put("logs/cut.log", Buffer.concat([Buffer.from("é ✓ ü\n"), Buffer.from([0xe2, 0x9c]), Buffer.from("\n")])); // UTF-8, but for a character cut in two
    const notUtf8 = as => `[read as ${as}: Edit leaves such a file as it is, since it is not UTF-8]\n`;
    await all("Read", [
        [{ file_path: "wide16.txt" }, "1\tneedle café\n" + notUtf8("UTF-16")],
        [{ file_path: "old.txt" }, /^1\tneedle caf.\n\[read as [\w-]+: Edit leaves such a file as it is, since it is not UTF-8\]\n$/], // Windows' older encoding of the PC's own language
        [{ file_path: "logs/cut.log" }, "1\té ✓ ü\n2\t\ufffd\n"],
        [{ file_path: "mark.txt" }, "1\ta = 1\n2\tb = 2\n"],
        [{ file_path: "long.json" }, `1\t{"a":"${"x".repeat(1994)} [line cut]\n2\tend\n[lines are cut at 2000 characters: Grep gives what is around a match in one]\n`],
        [{ file_path: "ten.log", offset: -2 }, "9\tline 9\n10\tline 10\n"],
        [{ file_path: "ten.log", offset: -99, limit: 1 }, "1\tline 1\n[lines 1 to 1 of 10: offset 2 gives the next]"],
        [{ file_path: "app.js" }, "failed: app.js: no such file. The folder has src/app.js"],
        [{ file_path: "lib/App.tsx:12" }, /^failed: lib\/App\.tsx:12: no such file\. The folder has src\/app\.(js|test\.ts)/], // another ending, and Grep's line number after it
        [{ file_path: "nowhere.rs" }, "failed: nowhere.rs: no such file"],
        [{ file_path: "ten.log/x.txt" }, "failed: ten.log/x.txt: no such file"], // a path through a file
        [{ file_path: "https://x.example/a.js" }, "failed: https://x.example/a.js: no such file. WebFetch reads a page of the web"],
        [{ file_path: "~/.keyhole-none" }, `failed: ~/.keyhole-none: no such file. ~ is the home folder in commands alone: give the whole path, ${slash(os.homedir())}/.keyhole-none`],
        [{ file_path: "src" }, "failed: src is a folder with [slug]/, app.js, app.test.ts, two.js. Glob lists the files below it"],
        [{}, "failed: no file_path: name the file to read"],
    ]);
    // Of several files of the name, first the one whose folders are named as the ones asked for.
    for (const at of ["a/Button/index.tsx", "b/Card/index.tsx"]) put(at, "x\n");
    assert.strictEqual(await told("Read", { file_path: "components/Card/index.tsx" }), "failed: components/Card/index.tsx: no such file. The folder has b/Card/index.tsx, a/Button/index.tsx");
    if (WINDOWS) { // Git Bash's /tmp is the folder of temporary files, for Read as for the commands
        put(path.join(os.tmpdir(), path.basename(home) + ".txt"), "from a command\n");
        assert.strictEqual(await told("Read", { file_path: `/tmp/${path.basename(home)}.txt` }), "1\tfrom a command\n");
        fs.rmSync(path.join(os.tmpdir(), path.basename(home) + ".txt"));
    }

    // 5. Write: what the model wrote is not lost where its call is refused. In the app a path out of the folder is refused
    // before the tool runs (allow.mjs), which left out which path was meant and that the content is kept.
    fs.mkdirSync("made");
    const wrongly = path.join(home, "projekt", "made", "kept.js"), long = "const a = 1;\n".repeat(50);
    assert.deepStrictEqual(await reply(["Write", { file_path: wrongly, mode: "create", content: long }]),
        [`failed: ${wrongly}: give a file inside the working folder ${root}, by its path from there (as "made/kept.js"). Do not send the content again, it is remembered (650 characters). Reply with a call that has the path "made/kept.js", the mode, and no content parameter`]);
    assert.deepStrictEqual(await reply(["Write", { file_path: "made/kept.js", mode: "create" }]), [`wrote 650 characters: ${path.join("made", "kept.js")} now holds 650 characters in 50 lines`]);
    holds("made/kept.js", long);
    await all("Write", [
        [{ mode: "create", content: "no path\n" }, /^failed: no path: give a file inside the working folder .+\. Do not send the content again, it is remembered \(8 characters\)\. Reply with a call that has the path, the mode, and no content parameter$/],
        [{ file_path: "made/path.txt", mode: "create" }, /^wrote 8 characters/],
        [{ file_path: "made/mode.txt", mode: "write", content: "mode\n" }, 'failed: mode is create, append or replace. Do not send the content again, it is remembered (5 characters). Reply with a call that has the path "made/mode.txt", one of these modes, and no content parameter'],
        [{ file_path: "made/mode.txt", mode: "Create" }, /^wrote 5 characters/],
        [{ file_path: "made", mode: "create", content: "folder\n" }, "failed: made is a folder. Do not send the content again, it is remembered (7 characters). Reply with a call that has the path with the file's name in it, the mode, and no content parameter"],
        [{ file_path: "made/folder.txt", mode: "create" }, /^wrote 7 characters/],
        [{ file_path: "made/mode.txt/x.txt", mode: "create", content: "x" }, "failed: made/mode.txt is a file, so made/mode.txt/x.txt cannot be in it: give another path"],
        // ~ is no folder of the project: `rm -r ~`, to remove the one that this made, removes the home folder.
        [{ file_path: "~/notes.txt", mode: "create", content: "x\n" }, /^failed: ~\/notes\.txt: give a file inside the working folder .+ \(as "notes\.txt"\)/],
        [{ file_path: "$HOME/notes.txt", mode: "create", content: "x\n" }, /^failed: \$HOME\/notes\.txt: give a file inside the working folder .+ \(as "notes\.txt"\)/],
        [{ file_path: "made/data.json", mode: "create", content: { a: 1 } }, /^wrote 12 characters/], // JSON that came as an object was written as "[object Object]"
        // No content came, and none is remembered: the model's own file was emptied, or "appended 0 characters".
        [{ file_path: "made/kept.js", mode: "replace" }, "failed: this call has no content, and none is remembered for made/kept.js: nothing was written. Send the call with its content"],
        [{ file_path: "made/kept.js", mode: "append" }, /^failed: this call has no content/],
        [{ file_path: "made/kept.js", mode: "replace", content: "" }, /^failed: made\/kept\.js holds 650 characters and this content 0: mode "replace" would drop the rest, so nothing was written/], // emptied on purpose: asked about
        [{ file_path: "made/kept.js", mode: "replace" }, /^wrote 0 characters: .+ now holds 0 characters in 0 lines$/],
    ]);
    assert.deepStrictEqual(["~", "$HOME"].filter(name => fs.existsSync(name)), []);
    { // A Write that names no mode is its file's next part right behind the call that wrote the file, in the same reply or in
        // the next. With another call or a message in between the model is asked, and the content kept: a script written anew
        // was put under the old one.
        const site = "made/site.js", [old, more, anew] = ["/* Site interactions */\nlet a = 1;\n", "let b = 2;\n", "/* Site: interactions */\nlet a = 3;\nlet b = 4;\n"];
        const which = size => `failed: ${site} exists (${size} bytes) and this call named no mode, so nothing was written. Do not send the content again, it is remembered. Reply with path "${site}", no content parameter and the mode you mean: "replace" if the content is the whole file written anew, "append" if it goes on from the file's end`;
        assert.match((await reply(["Write", { file_path: site, content: old }], ["Write", { file_path: site, content: more }]))[1], /^appended 11 characters: .+ \(the call named no mode/);
        fake.script.push({ blocks: [{ name: "Write", input: { file_path: "made/parts.js", content: old } }] }, { blocks: [{ name: "Write", input: { file_path: "made/parts.js", content: more } }] }, { blocks: [{ text: "ok" }] });
        await side.turn("go");
        holds("made/parts.js", old + more);
        assert.strictEqual((await reply(["Write", { file_path: site, mode: "replace", content: old }], ["Read", { file_path: site }], ["Write", { file_path: site, content: anew }]))[2], which(old.length));
        holds(site, old);
        assert.match((await reply(["Write", { file_path: site, mode: "replace" }]))[0], /^wrote 47 characters/);
        holds(site, anew);
        assert.deepStrictEqual(await reply(["Write", { file_path: site, content: more }]), [which(anew.length)]); // a message came in between
        assert.match((await reply(["Write", { file_path: site, mode: "append" }]))[0], /^appended 11 characters/);
        holds(site, anew + more);
    }
    { // a drive that is full in the middle of a write: no half of a new file, nor of what was to be added
        const write = fs.writeFileSync, full = () => { throw Object.assign(new Error("ENOSPC: no space left on device, write"), { code: "ENOSPC", syscall: "write" }); };
        put("made/log.txt", "whole\n");
        fs.writeFileSync = (file, text, how) => { write(file, text.slice(0, 2), how); full(); };
        try { for (const [name, mode] of [["made/half.txt", "create"], ["made/log.txt", "append"]]) assert.match(await told("Write", { file_path: name, mode, content: "some text\n" }), /^failed: ENOSPC/); } finally { fs.writeFileSync = write; }
        assert.ok(!fs.existsSync("made/half.txt"));
        holds("made/log.txt", "whole\n");
    }
    holds("made/data.json", '{\n  "a": 1\n}');
    if (WINDOWS) await all("Write", [ // a file named nul can be made, and neither Explorer deletes it nor git adds it
        [{ file_path: "made/nul", mode: "create", content: "x" }, "failed: made/nul: a name that Windows keeps for a device is no file's"],
        [{ file_path: "made/what?.md", mode: "create", content: "x" }, 'failed: made/what?.md: a name on Windows holds none of < > " | ? *'],
    ]);

    // 6. Write leaves a file as its programs and git have it: what is added begins a line of its own, the lines end as the
    // file's do, and a file written anew keeps its byte-order mark and its encoding, or the person is asked.
    const read = { own: () => true }; // as the host says of a file that the model has read
    put(".gitignore", "dist");
    assert.match(await told("Write", { file_path: ".gitignore", mode: "append", content: "node_modules/\n" }), /^appended 14 characters: \.gitignore now holds 19 characters in 2 lines \(the file's last line had no end: one was put before this\)$/);
    holds(".gitignore", "dist\nnode_modules/\n");
    fs.rmSync(".gitignore");
    put("win/a.txt", "one\r\ntwo\r\n");
    assert.match(await told("Write", { file_path: "win/a.txt", mode: "append", content: "three\n" }), / \(its lines end in CR LF, as the file's do\)$/);
    holds("win/a.txt", "one\r\ntwo\r\nthree\r\n");
    await told("Write", { file_path: "win/a.txt", mode: "replace", content: "one\n2\n3\n" }, read);
    holds("win/a.txt", "one\r\n2\r\n3\r\n");
    await told("Write", { file_path: "win/a.txt", mode: "replace", content: "one\r\nand as it is\n" }, read); // with line ends of its own: as they came
    holds("win/a.txt", "one\r\nand as it is\n");
    assert.match(await told("Write", { file_path: "win/run.bat", mode: "create", content: "@echo off\ngoto end\n:end\n" }), / \(its lines end in CR LF, as cmd needs them\)$/);
    holds("win/run.bat", "@echo off\r\ngoto end\r\n:end\r\n");
    put("win/script.ps1", "\ufeffWrite-Host 'é'\n");
    await told("Write", { file_path: "win/script.ps1", mode: "replace", content: "Write-Host 'è'\n" }, read);
    holds("win/script.ps1", "\ufeffWrite-Host 'è'\n"); // without its mark PowerShell 5 reads è as Ã¨
    for (const swap of [false, true]) {
        const bytes = text => { const b = Buffer.from("\ufeff" + text, "utf16le"); return swap ? b.swap16() : b; };
        put("win/keys.reg", bytes("[é]\r\n"));
        assert.match(await told("Write", { file_path: "win/keys.reg", mode: "replace", content: "[é]\n1\n" }, read), / \(in UTF-16, as it was\)$/);
        holds("win/keys.reg", bytes("[é]\r\n1\r\n"));
    }
    put("win/old.ini", Buffer.from("name=caf\xe9\n", "latin1"));
    if (/^1\tname=café\n/.test(await told("Read", { file_path: "win/old.ini" }))) { // on a PC whose older encoding has é there
        assert.match(await told("Write", { file_path: "win/old.ini", mode: "replace", content: "name=été\n" }, read), / \(in windows-125\d, as it was\)$/);
        holds("win/old.ini", Buffer.from("name=\xe9t\xe9\n", "latin1"));
        assert.match(await told("Write", { file_path: "win/old.ini", mode: "replace", content: "name=→\n" }, read), /^failed: win\/old\.ini is in windows-125\d, which has no sign for some of this content, and mode "replace" would make UTF-8 text of it, so nothing was written\. Ask the user/);
        holds("win/old.ini", Buffer.from("name=\xe9t\xe9\n", "latin1"));
        assert.match(await told("Write", { file_path: "win/old.ini", mode: "replace" }, read), /^wrote 7 characters: .+ \(in UTF-8 now\)$/);
        holds("win/old.ini", "name=→\n");
    }
    put("win/data.bin", Buffer.from([1, 0, 2, 0]));
    assert.match(await told("Write", { file_path: "win/data.bin", mode: "replace", content: "text\n" }, read), /^failed: win\/data\.bin is no text file, and mode "replace" would make UTF-8 text of it/);

    // 7. What another hand has put into a file since the model last read or wrote it is not written over unseen: the write is
    // refused, its content kept, until the model has read the file again; an edit is made, and says so.
    const created = (file_path, content) => ["Write", { file_path, mode: "create", content }];
    put("theirs.md", "first\n");
    assert.deepStrictEqual(await reply(["Read", { file_path: "theirs.md" }]), ["1\tfirst\n"]);
    put("theirs.md", "first\nan hour of the user's work in another program\n");
    const unseen = name => `failed: ${name} was changed since you last read or wrote it, by the user, a command or another program, so nothing was written. Read it first. Do not send the content again, it is remembered: after that Read, a call with path "${name}", mode "replace" and no content parameter writes it`;
    assert.deepStrictEqual(await reply(created("theirs.md", "mine\n")), [unseen("theirs.md")]);
    assert.deepStrictEqual(await reply(["Write", { file_path: "theirs.md", mode: "replace" }]), [unseen("theirs.md")]); // not without the Read
    holds("theirs.md", "first\nan hour of the user's work in another program\n");
    assert.deepStrictEqual((await reply(["Read", { file_path: "theirs.md" }], ["Write", { file_path: "theirs.md", mode: "replace" }]))[1], "wrote 5 characters: theirs.md now holds 5 characters in 1 lines");
    assert.deepStrictEqual(await reply(created("theirs.md", "mine again\n")), ["wrote 11 characters: theirs.md now holds 11 characters in 1 lines (the file was written earlier in this session: it is written anew)"]); // as its own call left it
    fs.appendFileSync("theirs.md", "theirs\n");
    assert.deepStrictEqual(await reply(["Edit", { file_path: "theirs.md", old_string: "again", new_string: "too" }], ["Edit", { file_path: "theirs.md", old_string: "too", new_string: "as well" }]),
        ["edited theirs.md: line 1 (the file was changed since you last read it, by the user, a command or another program: Read it before you change more)", "edited theirs.md: line 1"]);
    holds("theirs.md", "mine as well\ntheirs\n");
    // A create over a file from before that the model has not read: it is told to read it, and no longer to answer with
    // "exactly this call" that adds a second README to the end of the first.
    await another();
    assert.deepStrictEqual(await reply(created("README.md", "# Mine\n")), ['failed: README.md exists (5 bytes) and mode "create" never overwrites, so nothing was written. You have not read it: Read it first. Do not send the content again, it is remembered: after that, a call with path "README.md", mode "replace" and no content parameter writes it in the file\'s place (mode "append": at its end)']);
    assert.deepStrictEqual(await reply(["Read", { file_path: "README.md" }], ["Write", { file_path: "README.md", mode: "replace" }]), ["1\tteal\n", "wrote 7 characters: README.md now holds 7 characters in 1 lines"]);
    // In another conversation, a file that the model made in this one and someone else has changed since is as any from before.
    await another();
    assert.match((await reply(created("made/kept.js", "x\n")))[0], /^wrote 2 characters/); // as the model left it
    await another();
    put("made/kept.js", "theirs now\n");
    assert.match((await reply(created("made/kept.js", "y\n")))[0], /^failed: made\/kept\.js exists \(11 bytes\) and mode "create" never overwrites/);

    // 8. Edit: a call without its new text took the old one out of the file. A quote that differs from the file only in what
    // nobody sees, in the signs of print, or by Read's line numbers is taken where the file has it once, and the file keeps
    // its own signs and blank space but in what is changed; any other is refused, with the places or the file of the name.
    const swap = (old_string, new_string, more) => ({ file_path: "e.js", old_string, new_string, ...more });
    const edits = async (text, input, said, after) => { put("e.js", text); const got = await told("Edit", input); assert.strictEqual(got, said, JSON.stringify(input)); holds("e.js", after ?? text); };
    await edits("a\nb\n", { file_path: "e.js", old_string: "b\n" }, 'failed: Edit needs old_string and new_string, and new_string is missing: nothing was changed (new_string "" takes the old text out)');
    await edits("a\nb\n", { file_path: "e.js", old_text: "b", new_string: "c" }, 'failed: Edit needs old_string and new_string, and old_string is missing: nothing was changed (new_string "" takes the old text out)');
    await edits("a\nb\n", swap("b\n", ""), "edited e.js: line 2", "a\n");
    await edits("f(  \n  a,\t\n  b);\n", swap("f(\n  a,\n  b);", "f(\n  a,\n  c);"), "edited e.js: line 1 (blank space at the ends of lines aside)", "f(  \n  a,\t\n  c);\n");
    await edits("  f(\r\n    a, \r\n  );\r\n", swap("f(\n    a,\n  );", "f(\n    a,\n    b,\n  );"), "edited e.js: line 1 (blank space at the ends of lines aside)", "  f(\r\n    a, \r\n    b,\r\n  );\r\n");
    const signs = " (the file has other quotes, dashes or spaces there: they stay but in what you changed)";
    await edits("It\u2019s \u201cfine\u201d \u2013 so\u00a0far\n", swap("It's \"fine\" - so far", "It's \"good\" - so far"), "edited e.js: line 1" + signs, "It\u2019s \u201cgood\u201d \u2013 so\u00a0far\n");
    await edits("a \u2019b\nc 'b\n", swap("\u2018b", "x"), "failed: old_string is not in e.js: Read the file and copy the text exactly, with its indentation"); // there twice so: not taken
    await edits("const a = 1;\nconst b = 2;\n", swap("1\tconst a = 1;\n2\tconst b = 2;", "1\tconst a = 1;\n2\tconst b = 3;\nlet c;"), "edited e.js: line 1 (without Read's line numbers)", "const a = 1;\nconst b = 3;\nlet c;\n");
    await edits("const a = 1;\nconst b = 2;\n", swap("const a = 1;\n    2\tconst b = 2;", "both"), "edited e.js: line 1 (without Read's line numbers)", "both\n"); // the first line's number left out
    await edits("1\ta\n2\tb\n", swap("2\tb", "2\tc"), "edited e.js: line 2", "1\ta\n2\tc\n"); // a file that holds such numbers itself
    await edits("x\n".repeat(10), swap("x", "y"), "failed: old_string is in e.js 10 times (lines 1, 2, 3, 4, 5, 6, 7, 8, ...): add lines around it until it is there once, or set replace_all");
    await edits("x\n".repeat(3), swap("x", "y", { replace_all: true }), "edited e.js: 3 places, the first at line 1", "y\n".repeat(3));
    await all("Edit", [
        [{ file_path: "lib/two.js", old_string: "a", new_string: "b" }, "failed: lib/two.js: no such file. The folder has src/two.js"],
        [{ file_path: "nowhere.rs", old_string: "a", new_string: "b" }, "failed: nowhere.rs: no such file (Write creates one)"],
        [{ file_path: "src", old_string: "a", new_string: "b" }, "failed: src is a folder: name a file in it"],
    ]);
    if (WINDOWS) { // a file keeps its name where it is named in another case
        put("Named.TXT", "one\n");
        await told("Edit", { file_path: "named.txt", old_string: "one", new_string: "two" });
        await told("Write", { file_path: "NAMED.txt", mode: "replace", content: "three\n" }, read);
        assert.deepStrictEqual(fs.readdirSync(".").filter(name => /^named/i.test(name)), ["Named.TXT"]);
    }

    // 9. A command's output as a terminal shows it at its end: no colours, one state of a line that is drawn over, no bytes of
    // a file that is no text; signs and line ends cut anywhere between two pieces of it.
    const shown = (...pieces) => { const o = output(); for (const piece of pieces) o.take(piece); return o.end().text; };
    assert.deepStrictEqual([shown("\x1b[32mok\x1b[39m \x1b]8;;http://x\x07link\x1b]8;;\x07\n"), shown("a\x1b", "[3", "2mb\x1b]8;;http://x", "y\x1b", "\\c\n"), shown("a\r", "\nb\r\nc\r\r\n"), shown("N\bNA\bA\n")], ["ok link\n", "abc\n", "a\nb\nc\n", "NA\n"]);
    assert.strictEqual(shown("start\n", ...Array.from({ length: 5000 }, (x, i) => `Receiving objects: ${i + 1}/5000\r`), "\ndone\n"), "start\nReceiving objects: 5000/5000\ndone\n");
    assert.strictEqual(shown("before\n", "\ufffd\0\ufffd\x01\ufffd".repeat(1000), "\nafter\n"), "before\nafter\n[5000 characters that are no text are left out]");
    assert.strictEqual(shown("caf\ufffd au lait\n"), "caf\ufffd au lait\n"); // a word in another encoding is no such line
    { // a long line after a progress bar's, and returns alone, take no time by the square of their length
        const t0 = performance.now(), long = "y".repeat(65000);
        assert.strictEqual(shown("50%\r" + long + "\n"), shown(long + "\n"));
        shown("\r".repeat(65000) + "\n");
        assert.ok(performance.now() - t0 < 1000, `${performance.now() - t0} ms`);
    }
    { // a program that writes faster than its output is taken holds neither the host nor its own time limit
        let ticks = 0;
        const t0 = Date.now(), ticking = setInterval(() => ticks++, 50);
        assert.match(await told("Bash", { command: "cat /dev/urandom", timeout: 2 }), /\[killed after 2 s: it took too long\]/);
        clearInterval(ticking);
        assert.ok(Date.now() - t0 < 10000 && ticks > 8, `${Date.now() - t0} ms, ${ticks} ticks`);
    }

    // 10. A command whose output is cut: all of it is in a file of the conversation's, which Read reads unasked; the newest
    // ten stay. A drive that is full ends the file and not the host, which a write that failed there ended.
    await another();
    const cut = (await reply(["Bash", { command: "seq 1 5000" }]))[0], kept = /\n\[\.\.\. \d+ characters left out: all of it is in (.+command-1\.log), for Read \.\.\.\]\n/.exec(cut)?.[1];
    assert.ok(kept?.startsWith(path.join(home, "jobs")) && cut.startsWith("1\n2\n") && cut.endsWith("\n5000\n"), cut);
    assert.strictEqual(fs.readFileSync(kept, "utf8"), Array.from({ length: 5000 }, (x, i) => i + 1 + "\n").join(""));
    await side.post("/api/allow", { all: false });
    assert.match((await reply(["Read", { file_path: kept, offset: 2500, limit: 1 }]))[0], /^2500\t2500\n\[lines 2500 to 2500 of 5000/);
    await side.post("/api/allow", { all: true });
    const own = jobs({ folder: path.join(home, "own-jobs"), update() {} });
    for (let i = 0; i < 12; i++) own.store("c").close();
    assert.deepStrictEqual(fs.readdirSync(path.join(home, "own-jobs", "c")).sort(), Array.from({ length: 10 }, (x, i) => `command-${i + 3}.log`).sort());
    const job = command => new Promise(resolve => jobs({ folder: path.join(home, "own-jobs"), update: (j, view) => view.state === "running" || resolve(view) }).start(command, { chat: "full", call: "x", env }));
    {
        const write = fs.writeSync, ended = job("echo a; echo b");
        fs.writeSync = () => { throw Object.assign(new Error("ENOSPC: no space left on device, write"), { code: "ENOSPC", syscall: "write" }); };
        try { assert.deepStrictEqual([(({ code, tail }) => [code, tail])(await ended)], [[0, "a\nb"]]); } finally { fs.writeSync = write; }
    }

    // 11. What a command finds around it: no editor and no question of git's that wait until the time limit; letters beyond
    // ASCII from git, from Windows' own programs and from Python as they are; and what is said of a command that waited,
    // asked, or was read by bash otherwise than it was meant.
    for (const name of ["GIT_EDITOR", "GIT_SEQUENCE_EDITOR", "VISUAL", "EDITOR", "PYTHONIOENCODING", "PYTHONUNBUFFERED", "GIT_TERMINAL_PROMPT"]) delete process.env[name];
    const ran = async (command, more) => told("Bash", { command, timeout: 20, ...more });
    const began = Date.now();
    assert.match(await ran("git init -q repo && cd repo && git config user.name a && git config user.email a@b && echo 1 > né.txt && git add . && git status --short && git commit"), /^failed: [^]*A  né\.txt\nAborting commit due to empty commit message\./);
    assert.ok(Date.now() - began < 10000, "git waited for an editor");
    process.env.GIT_CONFIG_COUNT = "1"; process.env.GIT_CONFIG_KEY_0 = "user.name"; process.env.GIT_CONFIG_VALUE_0 = "of the host's"; // settings the host was started with stay
    assert.strictEqual(await ran("git config user.name; git config core.quotepath"), "of the host's\noff\n");
    for (const name of ["COUNT", "KEY_0", "VALUE_0"]) delete process.env["GIT_CONFIG_" + name];
    if (WINDOWS) assert.strictEqual(await ran("cmd //c 'echo é → ✓' && powershell -NoProfile -Command \"'é → ✓'\""), "é → ✓\né → ✓\n");
    const python = ["python3", "python"].find(name => spawnSync(name, ["-c", "print(1)"], { encoding: "utf8" }).stdout?.trim() === "1");
    if (python) {
        assert.strictEqual(await ran(`${python} -c "print('é → ✅')"`), "é → ✅\n");
        assert.match(await ran(`${python} -c "print('listening'); import time; time.sleep(20)"`, { timeout: 2 }), /^failed: listening\n\n\[killed after 2 s: it took too long\]\n\[a server, or a job of minutes: background: true\./);
    }
    if ((await told("Read", { file_path: "old.txt" })).startsWith("1\tneedle café\n")) assert.strictEqual(await ran("cat old.txt; printf 'é'; sleep 0.3; printf '\\xc3'; sleep 0.3; printf '\\xa9\\n'"), "needle café\néé\n"); // a line in the PC's older encoding among UTF-8, a character cut between two pieces
    // UTF-16, as wsl -l writes it, and the next program's UTF-8 in the same piece; for a job as for a command.
    const both = `node -e "process.stdout.write(Buffer.concat([Buffer.from('Ubuntu (Default)\\r\\nn\\u00e9\\r\\n', 'utf16le'), Buffer.from('done \\u2713\\n')]))"`;
    assert.deepStrictEqual([await ran(both), (await job(both)).tail], ["Ubuntu (Default)\nné\ndone ✓\n", "Ubuntu (Default)\nné\ndone ✓"]);
    const asks = "[it seems to have asked, and nobody answers a command here: give the answer in the command, by a flag such as --yes or as echo y | ...]";
    assert.strictEqual(await ran("printf 'Go on? (y/N) '"), "Go on? (y/N) \n" + asks);
    assert.match(await ran("printf 'package name: '; exit 1"), /^failed: package name: \n\[exit status 1, run in .+\]\n\[it seems to have asked/);
    for (const plain of ["printf '[1, 2]'", "printf '<p>a</p>'", "echo 'Go on?'", "printf 'f(x)'"]) assert.ok(!(await ran(plain)).includes("asked"), plain);
    assert.match(await ran('powershell -Command "$x = 1; exit 1"; exit 1'), /\n\[in bash, \$ inside double quotes is bash's own: put PowerShell's code in single quotes\]$/);
    if (WINDOWS) assert.match(await ran("cd C:\\Users\\Public"), /\n\[in bash a \\ outside quotes is dropped: write the path with \/\]$/);
    if (!WINDOWS) assert.match(await ran("kill -9 $$"), /^failed: \(no output\)\n\[exit status SIGKILL,/); // it was given as a success
    assert.strictEqual(await TOOLS.Bash.run({ command: `: '${"x".repeat(200000)}'` }, env).catch(e => words(e)), WINDOWS ? "(no output)" : "the command is too long for this system: write its text to a file with Write, and run that");
    // A command that is stopped does not go on to its next part: the program it waited for was ended some milliseconds
    // before its shell, which could begin the next one in between. In the engine's job, where its program is built; some
    // stopped as they run, some as they start.
    const held = toolJob();
    if (held) {
        await Promise.all(Array.from({ length: 8 }, (x, i) => {
            const halt = new AbortController();
            setTimeout(() => halt.abort(), i < 6 ? 2000 : (i - 6) * 40);
            return assert.rejects(TOOLS.Bash.run({ command: `node -e 'setTimeout(() => {}, 9000)'; echo next > next-${i}.txt` }, { ...env, job: held, signal: halt.signal }), /\[stopped by the user\]/);
        }));
        await sleep(500);
        assert.deepStrictEqual(fs.readdirSync(".").filter(name => name.startsWith("next-")), [], "stopped commands went on");
        held.end();
    }
    // Refused before the person is asked: they would allow a command that does nothing, or makes a file hard to delete.
    const allowed = { all: true, commands: new Set(), sites: new Set(), folders: [], ports: [] }, refused = command => { try { decide("Bash", { command }, allowed); return ""; } catch (e) { return e.message; } };
    if (WINDOWS) {
        for (const [command, write] of [["cmd /c dir", "cmd //c"], ['cd src && cmd.exe /C "npm run build"', "cmd //C"], ["cmd /d /s /c 'x'", "cmd //d //s //c"]]) assert.ok(refused(command).endsWith(`it was not run. Write ${write}, or run the program without cmd`), command);
        for (const command of ["dir > nul", "npm test 2>nul", "a >nul 2>&1", "x >> NUL; y"]) assert.strictEqual(refused(command), "in Git Bash > nul makes a file named nul, which Windows can hardly delete: it was not run. Write > /dev/null", command);
    }
    for (const command of ["cmd //c dir", 'cmd //c "dir > nul"', "echo 'cmd /c dir > nul'", "x > nul.txt", "MSYS_NO_PATHCONV=1 cmd /c dir", "cat > run.bat <<'EOF'\n@echo off\ncmd /c dir > nul\nEOF\necho made", "echo a > annul"]) assert.strictEqual(refused(command), "", command);

    // 12. A failure of the system's, in words: a file that another program holds, one that is read-only, a full drive, and a
    // working folder that is gone, which was "ENOENT: no such file or directory, lstat 'E:\\'" or a command without a word.
    const code = (c, more) => Object.assign(new Error(`${c}: the system's words`), { code: c, syscall: "open", ...more });
    assert.deepStrictEqual([words(code("EBUSY"), "a.txt"), words(code("ENOSPC", { path: path.join(root, "b.txt") })), words(code("ENOENT"), "a"), words(new Error("plain"), "a"), words(new Error("fetch failed", { cause: Object.assign(new Error("getaddrinfo ENOTFOUND x.example"), { code: "ENOTFOUND", syscall: "getaddrinfo" }) }))],
        ["a.txt is held open by another program: ask the user to close it there, or try again in a moment", `${slash(root)}/b.txt could not be written: the drive is full. Tell the user`, "ENOENT: the system's words", "plain", "getaddrinfo ENOTFOUND x.example"]);
    assert.deepStrictEqual(await reply(["Write", { file_path: "n".repeat(300) + ".txt", content: "x" }]), [`failed: ${"n".repeat(200)}… has a longer path than the system takes: give a shorter one`]);
    if (WINDOWS) {
        put("held.txt", "one\n");
        const holder = spawn("powershell", ["-NoProfile", "-Command", `$f = [System.IO.File]::Open('${path.resolve("held.txt")}', 'Open', 'ReadWrite', 'None'); 'held'; Start-Sleep 60`]);
        try {
            await new Promise(resolve => holder.stdout.once("data", resolve));
            const says = "held.txt is held open by another program: ask the user to close it there, or try again in a moment";
            assert.deepStrictEqual(await reply(["Read", { file_path: "held.txt" }], ["Edit", { file_path: "held.txt", old_string: "one", new_string: "two" }], ["Write", { file_path: "held.txt", mode: "append", content: "two\n" }], ["Grep", { pattern: "one", path: "held.txt" }]),
                [`failed: ${says}`, `failed: ${says}`, `failed: ${says}`, "no matches\n[could not be read, held by another program or not this user's: held.txt]"]);
        } finally { holder.kill(); }
        // The folder of a drive that goes: a letter of subst's for one of the folders here.
        const letter = [..."QRSTUVWXYZ"].map(l => l + ":").find(l => !fs.existsSync(l + "\\"));
        spawnSync("subst", [letter, outside]);
        process.chdir(letter + "\\");
        spawnSync("subst", [letter, "/D"]);
        const gone = `failed: the working folder ${letter}/ is not there: its drive is unplugged, or it was moved. Nothing can be done in it until it is back: tell the user`;
        try { assert.deepStrictEqual(await reply(["Read", { file_path: "a.txt" }], ["Glob", { pattern: "*" }], ["Write", { file_path: "a.txt", content: "a" }], ["Bash", { command: "echo hi" }]), Array(4).fill(gone)); } finally { process.chdir(folder); }
    } else if (process.getuid?.() !== 0) {
        put("locked.txt", "one\n");
        fs.chmodSync("locked.txt", 0o444);
        assert.deepStrictEqual(await reply(["Edit", { file_path: "locked.txt", old_string: "one", new_string: "two" }]), ["failed: locked.txt is read-only, or not this user's: nothing was done with it. Tell the user"]);
    }

    // 13. The web: a page whose tags are never closed is read in the time of any other, where 2 MB of them took minutes, on the
    // host's only thread.
    for (const tag of ["<form>a ", "<!-- a ", "a < b ", "<article>a ", "<title>a "]) {
        const t0 = performance.now();
        text(tag.repeat(2e6 / tag.length));
        assert.ok(performance.now() - t0 < 3000, `${tag}: ${performance.now() - t0} ms`);
    }
    // A stop ends a fetch at once, where a site that did not answer held the turn for 20 s; one that takes too
    // long is said by its name; a page in an older encoding is read in it; one that only its scripts fill is said to be so.
    // Public addresses written as numbers lead to a server here: nothing goes out.
    {
        const pages = { "/old": ["text/html; charset=iso-8859-1", Buffer.from("<p>caf\xe9</p>", "latin1")], "/meta": ["text/html", Buffer.from('<head><meta charset="windows-1251"></head><p>\xcf\xf0\xe8</p>', "latin1")],
            "/odd": ["text/plain; charset=none-such", Buffer.from("plain é")], "/app": ["text/html", Buffer.from('<title></title><div id="root"></div><script>draw()</script>')] };
        const site = http.createServer((q, r) => { const [type, body] = pages[q.url] ?? []; if (type) r.writeHead(200, { "Content-Type": type }).end(body); }); // no answer to any other
        await new Promise(resolve => site.listen(0, "127.0.0.1", resolve));
        const really = globalThis.fetch, timeout = AbortSignal.timeout, at = name => "http://93.184.216.34/" + name;
        globalThis.fetch = (url, options) => really(String(url).replace(/^http:\/\/93\.184\.216\.34\//, `http://127.0.0.1:${site.address().port}/`), options);
        try {
            await all("WebFetch", [
                [{ url: at("old") }, /\]\ncafé$/], [{ url: at("meta") }, /\]\nПри$/], [{ url: at("odd") }, /\]\nplain é$/],
                [{ url: at("app") }, `failed: ${at("app")} has no text of its own: its scripts write it in a browser. Read another page`],
                [{ url: at("odd"), start: 99 }, `failed: ${at("odd")} has 7 characters: start=99 is past its end`],
            ]);
            fake.script.push({ blocks: [{ name: "WebFetch", input: { url: at("never") } }] });
            const from = side.items().length;
            await side.post("/api/send", { text: "go" });
            await side.until(s => s.chat.items[from + 1]?.state === "running", "the fetch");
            const t0 = Date.now();
            await side.post("/api/stop");
            await side.until(s => !s.busy, "the stop");
            assert.ok(Date.now() - t0 < 3000 && side.items()[from + 1].result === "stopped by the user", `${side.items()[from + 1].result} after ${Date.now() - t0} ms`);
            AbortSignal.timeout = () => timeout.call(AbortSignal, 200);
            assert.strictEqual(await told("WebFetch", { url: at("never") }), "failed: 93.184.216.34 did not answer in 20 s: try again later, or read another page");
        } finally {
            [globalThis.fetch, AbortSignal.timeout] = [really, timeout];
            site.close();
            site.closeAllConnections();
        }
    }

    // 14. Ask: an option that came as an object is its label ("[object Object]" stood on the page's button), and the model is
    // told where it gave more options than the person was shown.
    {
        fake.script.push({ blocks: [{ name: "Ask", input: { question: "Which?", options: [{ label: "A", description: "the first" }, "B", "C", "D", "E", "F", "G"] } }] }, { blocks: [{ text: "ok" }] });
        const from = side.items().length, question = () => side.items().slice(from).find(item => item.name === "Ask");
        await side.post("/api/send", { text: "go" });
        await side.until(() => question()?.ask, "the question");
        assert.deepStrictEqual(question().ask.options, ["A", "B", "C", "D", "E", "F"]);
        await side.post("/api/choose", { id: question().id, text: "A" });
        await side.until(s => !s.busy, "the answer");
        assert.strictEqual(fake.seen.at(-1).messages.at(-1).content[0].content, "The user's answer: A (they were shown the first 6 of 7 options)");
    }

    console.log("tools: all checks passed");
} finally {
    side.close();
    host.quit();
    await host.ended;
    fake.close();
    process.chdir(os.tmpdir());
    try { fs.rmSync(home, { recursive: true, force: true, maxRetries: 20, retryDelay: 250 }); } catch (e) { console.error(`the scratch folder was left: ${e.code}`); }
}
process.exit(process.exitCode ?? 0);
