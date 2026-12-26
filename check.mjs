// What a change needs checked before it goes in, and nothing that has passed already:
//
//   node check.mjs                  each part whose files are not those it last passed with here
//   node check.mjs app engine       these parts alone (docs, app, window, engine, gates)
//   node check.mjs --all            the gates of every file too, as a release needs (about 6 minutes more)
//   node check.mjs --again [PART]   also what has passed
//
//   docs     the links of every page, and the reference PC's numbers in them (1 s, so always)
//   app      the app's suites (app/tests), as many at a time as this PC has threads; one that fails beside the others runs
//            once more alone, and that counts; without Edge or Chrome, those that need no page
//   window   Keyhole.exe, or Keyhole on Linux, built (app/native)
//   engine   built; its unit tests; the quick gates (engine/fixtures/gates.json)
//   gates    every gate, only when asked for; of the engine that KEYHOLE_GATES_ENGINE names, where it is set (a release's)
//
// A part is known by its files' contents as git has them, those not committed too. So a branch that has passed and is
// merged with nothing else changed is not checked again, in whichever worktree: what passed is kept in the repository's
// .git, in keyhole-checks.json. A gate needs its model and the lab's check file (CONTRIBUTING.md, "The gates"): one that
// lacks them here is said and left out. The window, the engine and the gates hold the rig, as rig.sh's jobs do.
import { spawn, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { take } from "./app/engine/rig.mjs";
import { appBrowser } from "./app/host/window.mjs";

const HERE = import.meta.dirname, WINDOWS = process.platform === "win32", SECONDS = 600;
/** The app's suites, the longest first, so that none is left to run alone at the end (`cli` is, by far, on GitHub's Windows); those
 *  that drive a page in a browser. */
const SUITES = ["cli", "page", "app-page", "host", "app", "page-line", "look", "tools", "updates", "pane", "mcp", "tune", "models", "bench", "own", "small-pc", "nemochonk", "nemo-start", "shell", "opencode", "claude-tools", "skills", "side", "nemo-fit", "formulas"];
const BROWSER = ["page", "page-line", "app-page", "look", "updates", "pane", "small-pc", "nemochonk", "nemo-start"];
/** Each part's files. */
const PARTS = {
    docs: ["*.md", "docs", "app/numbers.json"],
    app: ["app", "chat.sh", "code.sh", "code-mcp.json", "keyhole-cli", "keyhole-cli.cmd", "engine/fixtures/qwen*", "engine/fixtures/nemo-*"],
    window: ["app/native"],
    engine: ["engine"],
    gates: ["engine"],
};

const args = process.argv.slice(2), asked = args.filter(a => !a.startsWith("--")), again = args.includes("--again"), all = args.includes("--all");
const unknown = [...asked.filter(a => !PARTS[a]), ...args.filter(a => a.startsWith("--") && !["--again", "--all"].includes(a))];
if (unknown.length) { console.error(`${unknown.join(" ")}? The parts: ${Object.keys(PARTS).join(", ")}; --all, --again`); process.exit(2); }

const git = (a, env) => spawnSync("git", a, { cwd: HERE, encoding: "utf8", env: { ...process.env, ...env }, maxBuffer: 1 << 26, windowsHide: true });
const shared = git(["rev-parse", "--path-format=absolute", "--git-common-dir"]).stdout?.trim();
const KEPT = shared ? path.join(shared, "keyhole-checks.json") : null;
/** The contents of the parts' files now, a hash a part: from an index of its own that holds the working tree; {} without git. */
function contents() {
    if (!shared) return {};
    const index = path.join(os.tmpdir(), `keyhole-check-${process.pid}`), env = { GIT_INDEX_FILE: index };
    try {
        fs.copyFileSync(git(["rev-parse", "--path-format=absolute", "--git-path", "index"]).stdout.trim(), index);
        git(["add", "-A"], env);
        return Object.fromEntries(Object.entries(PARTS).map(([part, files]) => [part, crypto.createHash("sha256").update(git(["ls-files", "-s", "--", ...files], env).stdout).digest("hex").slice(0, 24)]));
    } finally { fs.rmSync(index, { force: true }); }
}
const kept = () => { try { return JSON.parse(fs.readFileSync(KEPT, "utf8")); } catch { return {}; } };
const place = part => `${part} ${process.platform}`;
function passed(part, hash) {
    const now = kept(), list = Object.entries({ ...now[place(part)], [hash]: new Date().toISOString() });
    fs.writeFileSync(KEPT, JSON.stringify({ ...now, [place(part)]: Object.fromEntries(list.slice(-40)) }, null, 1) + "\n");
}

/** A command run to its end, its output kept: { ok, out, s }. */
function run(file, a, { env, seconds = SECONDS } = {}) {
    const since = Date.now();
    return new Promise(resolve => {
        const child = spawn(file, a, { cwd: HERE, env: { ...process.env, ...env }, stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
        let out = "";
        const end = (ok, more = "") => { clearTimeout(late); resolve({ ok, out: out + more, s: (Date.now() - since) / 1000 }); };
        const late = setTimeout(() => { child.kill(); end(false, `\nstopped after ${seconds} s`); }, seconds * 1000);
        for (const stream of [child.stdout, child.stderr]) stream.setEncoding("utf8").on("data", d => { out += d; });
        child.on("error", e => end(false, e.message));
        child.on("close", code => end(code === 0));
    });
}
const say = (ok, what, s, more = "") => console.log(`  ${ok ? "ok  " : "FAIL"} ${what}${s == null ? "" : `, ${s < 10 ? s.toFixed(1) : Math.round(s)} s`}${more}`);
/** The lines of a failure worth reading: from its first error on, or its last ones. */
const tail = (out, n = 30) => { const lines = out.trimEnd().split(/\r?\n/), at = lines.findIndex(l => /Error|error(\[|:)|FAILED|panicked/.test(l)); return (at < 0 ? lines.slice(-n) : lines.slice(at, at + n)).map(l => "       " + l.slice(0, 400)).join("\n"); };
const one = async (what, file, a, options) => { const r = await run(file, a, options); say(r.ok, what, r.s, r.ok ? "" : "\n" + tail(r.out)); return r; };
const cargo = (what, a) => one(what, "cargo", [...a, "--release", "--locked"]);

async function app() {
    const browser = appBrowser(), left = SUITES.filter(s => browser || !BROWSER.includes(s)), failed = [], since = Date.now();
    if (!browser) console.log(`  no Edge or Chrome here: without ${BROWSER.join(", ")}`);
    const worker = async () => { for (let suite; (suite = left.shift());) { const r = await run(process.execPath, [`app/tests/${suite}.mjs`]); if (!r.ok) failed.push(suite); say(r.ok, suite, r.s, r.ok ? "" : "\n" + tail(r.out)); } };
    await Promise.all(Array.from({ length: Math.max(2, os.availableParallelism()) }, worker));
    // Beside the others a suite shares the PC's ports and its processor, with other programs too: what failed there has a second try alone.
    for (const suite of failed.splice(0)) if (!(await one(`${suite}, alone`, process.execPath, [`app/tests/${suite}.mjs`])).ok) failed.push(suite);
    console.log(`  the app's suites: ${Math.round((Date.now() - since) / 1000)} s${failed.length ? `; failed: ${failed.join(", ")}` : ""}`);
    return !failed.length;
}

/** The gates of engine/fixtures/gates.json, the quick ones or all: each prints the hash, or the words, it must. */
async function gates(quick) {
    const list = JSON.parse(fs.readFileSync(path.join(HERE, "engine", "fixtures", "gates.json"), "utf8")).gates.filter(g => !quick || g.quick);
    // The models and the lab's files are the main checkout's: a worktree has none of its own.
    const main = shared && path.basename(shared) === ".git" ? path.dirname(shared) : HERE, models = process.env.KEYHOLE_MODELS ?? path.join(main, "models");
    const at = { "M/": models, "C/": path.join(main, "results", "cache"), "F/": path.join(HERE, "engine", "fixtures") };
    const engine = process.env.KEYHOLE_GATES_ENGINE ?? path.join(HERE, "engine", "target", "release", WINDOWS ? "keyhole-engine.exe" : "keyhole-engine"), lacking = [];
    let good = true;
    for (const g of list) {
        const words = g.run.split(" ").map(w => (at[w.slice(0, 2)] ? path.join(at[w.slice(0, 2)], w.slice(2)) : w));
        if (words.some(w => path.isAbsolute(w) && !fs.existsSync(w))) { lacking.push(g.name); continue; }
        const r = await run(engine, words, { env: g.env }), hashes = [...r.out.matchAll(/hash to ([0-9a-f]{16})/g)].map(m => m[1]), ways = words.includes("--ways") ? words[words.indexOf("--ways") + 1].split(",").length : 1;
        const right = r.ok && (g.says ? r.out.includes(g.says) : hashes.length === ways && hashes.every(h => h === g.hash) && r.out.match(/routing: all \d+ picks/g)?.length === ways);
        say(right, g.name, r.s, right ? "" : `: ${g.hash ? `${hashes.join(", ") || "no hash"} for ${g.hash}` : `without "${g.says}"`}\n${tail(r.out, 12)}`);
        good &&= right;
    }
    if (lacking.length) console.log(`  left out, their model or check file is not here: ${lacking.join(", ")}`);
    return good;
}

const DO = {
    docs: async () => (await Promise.all([one("links", process.execPath, ["docs/check-links.mjs"]), one("numbers", process.execPath, ["docs/numbers.mjs", "--check"])])).every(r => r.ok),
    app,
    window: async () => (await cargo("the window built", ["build", "--manifest-path", "app/native/Cargo.toml"])).ok,
    engine: async () => (await cargo("the engine built", ["build", "--manifest-path", "engine/Cargo.toml"])).ok && (await cargo("unit tests", ["test", "--manifest-path", "engine/Cargo.toml"])).ok && await gates(true),
    gates: () => gates(false),
};
const RIG = ["window", "engine", "gates"];

const before = contents(), past = kept(), since = Date.now(), failed = [];
const wanted = asked.length ? Object.keys(PARTS).filter(p => asked.includes(p)) : Object.keys(PARTS).filter(p => p !== "gates" || all);
const todo = wanted.filter(part => {
    const when = !again && part !== "docs" && past[place(part)]?.[before[part]];
    if (when) console.log(`${part}: passed with these files on ${when.slice(0, 16).replace("T", " ")} UTC`);
    return !when;
});
// The window and the engine before the app, whose suites run them.
for (const part of todo.sort((a, b) => (RIG.indexOf(b) >= 0) - (RIG.indexOf(a) >= 0))) {
    console.log(`${part}:`);
    const rig = RIG.includes(part) ? await take(HERE, { what: `check ${part}`, told: who => console.log(`  waiting for: ${who}`) }) : null;
    let ok = false;
    try { ok = await DO[part](); } finally { rig?.release(); }
    if (!ok) failed.push(part);
    else if (before[part] && contents()[part] === before[part]) passed(part, before[part]);
    else if (before[part]) console.log(`  its files changed meanwhile: not counted as passed`);
}
console.log(failed.length ? `FAILED: ${failed.join(", ")}` : `all right${todo.length ? `, ${Math.round((Date.now() - since) / 1000)} s` : ""}`);
process.exit(failed.length ? 1 : 0);
