// The reference PC's numbers for a release: its engine's runs of Qwen4-35B-A3B's four files, each as the app starts it, written
// into app/numbers.json, from there into the README and the documents (docs/numbers.mjs), and as rows of "Each release on its
// day" in results/vs-llamacpp.md. Some sixteen minutes, most of them loads, with nothing else running on the PC:
//
//   node app/release/measure.mjs [--before FOLDER] [--only FILE]
//
// The engine is the release's own, built as pack.mjs says. FOLDER is the release before it, unpacked: its engine and its app's
// starts run UD-IQ4_XS's writing, pieces and long read in the same sitting, in the order before, now, now, before, since a number
// of another day does not compare; the table of both, for the release's notes, is printed at the end. --only UD-IQ4_XS measures
// that file alone and writes nothing. The runs' logs are kept in results/cache/release, by the release and its engine's contents:
// a run that has its log is not run again, so that a measurement that was stopped goes on.
import { spawn, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { CTX, LONG, PIECE, PROMPT, TOOL, WRITTEN, parse } from "../bench.mjs";
import { KEYHOLE } from "../common.mjs";
import { take } from "../engine/rig.mjs";
import { VERSION } from "../version.mjs";

const args = process.argv.slice(2), option = name => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
const before = option("--before") && path.resolve(option("--before")), only = option("--only");
// The models and results/cache are the main checkout's: a worktree has none of its own.
const shared = spawnSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd: KEYHOLE, encoding: "utf8", windowsHide: true }).stdout?.trim() ?? "";
const MAIN = path.basename(shared) === ".git" ? path.dirname(shared) : KEYHOLE;
const stop = why => { console.error(why); process.exit(1); };
const NUMBERS = path.join(KEYHOLE, "app", "numbers.json"), RECORD = path.join(KEYHOLE, "results", "vs-llamacpp.md");
const numbers = JSON.parse(fs.readFileSync(NUMBERS, "utf8")), files = Object.entries(numbers.keyhole.files);
if (only && !files.some(([, f]) => f.name === only)) stop(`--only takes one of ${files.map(([, f]) => f.name).join(", ")}`);
const sha = file => crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");

/** Each run: its prompt, the tokens it writes, its pieces' length (0: the engine's own) and its context. The long prompt of
 *  100,000 tokens is not tracked (docs/benchmarks.md says how it is made). */
const KINDS = { writing: [PROMPT, WRITTEN, 0, CTX], p150: [TOOL, 32, 150, CTX], tool: [TOOL, 32, PIECE, CTX], long: [LONG, 2, 0, CTX], deep: [path.join(MAIN, "results", "cache", "lead", "p100k.bin"), 2, 0, 131072] };
/** The two sides: a folder of Keyhole's, its engine, and what that release says of its start and its runs. */
async function side(root, engine) {
    if (!fs.existsSync(engine)) stop(`${engine} is not there`);
    const has = file => import(pathToFileURL(path.join(root, "app", ...file.split("/"))));
    return { root, engine, sha: sha(engine), version: (await has("version.mjs")).VERSION, plan: (await has("engine/modes.mjs")).plan, runArgs: (await has("bench.mjs")).runArgs };
}
const sides = { now: await side(KEYHOLE, path.join(KEYHOLE, "results", "cache", "release", "target", "release", "keyhole-engine.exe")), ...(before && { before: await side(before, path.join(before, "bin", "keyhole-engine.exe")) }) };

const [first] = files[0], legs = [];
for (const s of before ? ["before", "now", "now", "before"] : ["now", "now"]) for (const kind of ["writing", "tool", "long"]) legs.push([s, first, kind]);
legs.push(["now", first, "p150"], ["now", first, "deep"]);
for (const [word] of files.slice(1)) for (const kind of ["writing", "p150", "tool", "long", "deep", "writing"]) legs.push(["now", word, kind]);

const rig = await take(MAIN, { what: "measure a release", told: who => console.log(`waiting for: ${who}`) }), since = Date.now(), got = { now: {}, before: {} };
process.on("exit", () => rig.release());
for (const [s, word, kind] of legs) {
    const { root, engine, version, plan, runArgs, sha: id } = sides[s], file = numbers.keyhole.files[word];
    if (only && file.name !== only) continue;
    const runs = ((got[s][word] ??= {})[kind] ??= []), dir = path.join(MAIN, "results", "cache", "release", `${version}-runs-${id.slice(0, 8)}`), log = path.join(dir, `${file.name}-${kind}-${runs.length + 1}.txt`);
    let text = fs.existsSync(log) ? fs.readFileSync(log, "utf8") : "";
    if (!text.endsWith("\nended with 0\n")) {
        const [prompt, tokens, piece, ctx] = KINDS[kind];
        // 16 GB of RAM for experts, 17 for the largest file, as every release's numbers were taken.
        const env = { KEYHOLE_MODELS: path.join(MAIN, "models"), KEYHOLE_CTX: String(ctx), KEYHOLE_RAM_GB: word.endsWith("q6kxl") ? "17" : "16" }, made = plan(word, env, root, []);
        if (made.error) stop(made.error);
        const clean = Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith("KEYHOLE_")));
        fs.mkdirSync(dir, { recursive: true });
        const out = fs.openSync(log, "w"), child = spawn(engine, runArgs(made.args, path.resolve(KEYHOLE, prompt), tokens, piece), { cwd: KEYHOLE, env: { ...clean, ...env, ...made.env }, stdio: ["ignore", out, out], windowsHide: true });
        const code = await new Promise(resolve => child.on("close", resolve).on("error", e => resolve(e.code)));
        fs.writeSync(out, `\nended with ${code}\n`);
        fs.closeSync(out);
        text = fs.readFileSync(log, "utf8");
        if (code !== 0) stop(`${file.name}, ${kind}: the engine ended with ${code}; ${log}`);
    }
    const r = parse(text), rate = kind === "writing" ? r.written?.rate : r.prompt?.rate;
    if (!rate || !r.vram) stop(`${log} does not say how fast it went`);
    runs.push({ rate, vram: r.vram, pass: r.pass, prompt: r.prompt?.rate });
    console.log(`${version} ${file.name} ${kind}: ${rate} tok/s, ${r.vram} experts in VRAM${kind === "writing" ? `, ${r.pass} tokens a pass` : ""} (${Math.round((Date.now() - since) / 1000)} s)`);
}

const two = x => x.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }), whole = x => Math.round(x).toLocaleString("en-US");
const mean = runs => runs.reduce((all, r) => all + r.rate, 0) / runs.length;
if (before) {
    const [a, b] = [got.before[first], got.now[first]];
    // A difference smaller than that of two runs of one engine is no difference, nor is one under 1.5%: two sittings of one engine give that.
    const more = (x, y) => { const d = 100 * (mean(y) / mean(x) - 1), noise = Math.max(1.5, ...[x, y].map(v => 100 * Math.abs(v[0].rate / v[1].rate - 1))); return Math.abs(d) <= noise ? "the same" : `${d > 0 ? "+" : "−"}${Math.abs(d).toFixed(1)}%`; };
    console.log(["", `${files[0][1].name} on the reference PC, the means of two runs each:`, "", `| | ${sides.before.version} | ${VERSION} | |`, "|---|---:|---:|---:|",
        ...[["Writing a code reply", "writing"], ["Reading a tool's result, 300 tokens at a time", "tool"], ["Reading 16,384 tokens", "long"]].map(([what, kind]) => `| ${what} | ${whole(mean(a[kind]))} tok/s | **${whole(mean(b[kind]))} tok/s** | ${more(a[kind], b[kind])} |`), ""].join("\n"));
}
if (only) { console.log("one file alone: nothing written"); process.exit(0); }

const day = new Date(), date = [day.getFullYear(), day.getMonth() + 1, day.getDate()].map(n => String(n).padStart(2, "0")).join("-");
const best = runs => runs.reduce((a, b) => (b.rate > a.rate ? b : a));
/** One line a file, as app/numbers.json is written by hand. */
let text = fs.readFileSync(NUMBERS, "utf8");
for (const [word, { name }] of files) {
    const g = got.now[word], w = best(g.writing), l = best(g.long);
    const row = { name, writing: w.rate, pass: w.pass, prompt: w.prompt, vram: w.vram, p150: best(g.p150).rate, tool: best(g.tool).rate, long: l.rate, longVram: l.vram, deep: best(g.deep).rate };
    text = text.replace(new RegExp(`("${word}": )\\{ "name"[^}]*\\}`), (all, key) => `${key}{ ${Object.entries(row).map(([k, v]) => `"${k}": ${JSON.stringify(v)}`).join(", ")} }`);
}
text = text.replace(/("keyhole": \{\s*"version": )"[^"]*"(,\s*"date": )"[^"]*"/, (all, v, d) => `${v}"${VERSION}"${d}"${date}"`);
JSON.parse(text);
fs.writeFileSync(NUMBERS, text);

const rates = runs => (runs ? runs.map(r => two(r.rate)).join(", ") : "–");
const rows = [["now", files.map(([word]) => word)], ...(before ? [["before", [first]]] : [])].flatMap(([s, words]) => words.map(word => {
    const g = got[s][word], w = best(g.writing);
    return `| ${sides[s].version}${s === "before" ? `, beside ${VERSION}` : ""} | ${date} | ${numbers.keyhole.files[word].name} | ${rates(g.writing)} | ${two(w.pass)} | ${whole(w.vram)} | ${two(w.prompt)} | ${rates(g.p150)} | ${rates(g.tool)} | ${rates(g.long)} | ${rates(g.deep)} |`;
}));
const record = fs.readFileSync(RECORD, "utf8"), head = /(### Each release on its day\n[\s\S]*?\n\|---[^\n]*\n)/;
if (!head.test(record)) stop(`${RECORD} has no table "Each release on its day": the numbers are in app/numbers.json, the rows are\n${rows.join("\n")}`);
fs.writeFileSync(RECORD, record.replace(head, (all, table) => `${table}${rows.join("\n")}\n`));
process.exitCode = spawnSync(process.execPath, ["docs/numbers.mjs"], { cwd: KEYHOLE, stdio: "inherit" }).status;
