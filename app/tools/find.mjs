// The tools Glob and Grep: files by a pattern of their paths (glob.mjs), and lines by a regular expression, in the order in
// which walk.mjs gives a folder's files. What a search passed over or did not come to is said with its result, so that "no
// files" and "no matches" mean that there are none: told so of files that were there, the model takes it for a fact and
// writes them anew, or looks no further.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { slash, under } from "../common.mjs";
import { locate, piped, secret, statOf } from "./files.mjs";
import { wanted } from "./glob.mjs";
import { decoded, unmarked } from "./text.mjs";
import { walk } from "./walk.mjs";

const HELD_MS = 150; // how long a search for files runs on the host's only thread; a longer one goes on in a thread of its own
const GLOB_S = 20, GREP_S = 30, SPARE_S = 5; // seconds a search may take in its thread; and how much sooner it ends itself, with what it has
const NAMES = 200; // files Glob gives
const MATCHES = 100, AROUND = 10, LINES = 400, ROOM = 16000; // of Grep: its matches, the lines around each that may be asked for, and the lines and characters it gives in all (the characters as Read's: sizes.mjs)
const WIDE = 300; // characters of a line
const WHOLE = 4e6, LARGE = 32e6; // bytes: a larger file is searched in pieces of that size; one larger still only where it is asked for by its path
const AHEAD = 8; // files that are being read while one is searched

const name = (file, root) => slash(under(file, root) ? path.relative(root, file) : file);
const some = (all, most = 5) => all.slice(0, most).join(", ") + (all.length > most ? ` and ${all.length - most} more` : "");

/** Runs a search in a thread of its own (this file as a worker: the end of it), ended after `seconds` or when the turn is
 *  stopped. A pattern that backtracks without end, such as (a+)+$ over a long line, or a search of a big tree or of many
 *  large files, so holds nothing else of the host: its page's calls, Stop and the window's close are answered. */
function apart(asked, seconds, signal) {
    return new Promise((resolve, reject) => {
        const worker = new Worker(new URL(import.meta.url), { workerData: asked });
        const end = (e, text) => { clearTimeout(timer); signal?.removeEventListener("abort", halt); worker.terminate(); e ? reject(e) : resolve(text); };
        const halt = () => end(new Error("stopped by the user"));
        const timer = setTimeout(() => end(new Error(`the search took longer than ${seconds} s: narrow the pattern, the path or the glob`)), seconds * 1000);
        signal?.addEventListener("abort", halt, { once: true });
        if (signal?.aborted) halt();
        worker.once("message", text => end(null, text)).once("error", e => end(e));
    });
}

/** The files under `target` that the glob `pattern` names, newest first, NAMES at most, as Glob gives them; null where the
 *  search had not ended after `ms`, unless this is its `last` try. */
function files({ pattern, root, target }, ms, last) {
    const until = performance.now() + ms, told = { over: new Set(), cut: false }, want = wanted(pattern, root, target), found = [];
    for (const file of walk(target, { names: want.names, until, told })) if (want.test(file)) found.push([0, file]);
    for (const one of found) if (performance.now() < until) one[0] = fs.statSync(one[1], { throwIfNoEntry: false })?.mtimeMs ?? 0; else if (!last) return null;
    if (told.cut && !last) return null;
    const notes = [found.length > NAMES && `[${found.length - NAMES} more, older: narrow the pattern]`,
        told.cut && `[the search ended after ${ms / 1000} s, with part of ${name(target, root) || "the folder"} not looked at: name a folder in path]`];
    if (!found.length) {
        const folder = want.texts.map(text => text.replace(/\/+$/, "")).find(text => text && !/[*?[{]/.test(text) && [target, root].some(dir => statOf(path.join(dir, text))?.isDirectory()));
        notes.push(folder ? `[${folder} is a folder: ${folder}/** lists its files]` : told.over.size && `[not searched: ${some([...told.over])}. Name one in path to search it]`);
    }
    return [found.length ? found.sort((x, y) => y[0] - x[0]).slice(0, NAMES).map(([, file]) => name(file, root)).join("\n") : "no files", ...notes.filter(Boolean)].join("\n");
}

const starred = (given, where) => (/[*?]/.test(given) ? `. A pattern goes into ${where}` : "");
/** Glob: at once where the folder is soon looked through, as nearly every project's is; else in a thread of its own. */
export function glob(a, env = {}) {
    const { root, target } = locate(String(a.path ?? ".")), asked = { find: "files", pattern: String(a.pattern ?? ""), root, target };
    wanted(asked.pattern, root, target); // one that is refused is refused here
    const stat = statOf(target);
    if (!stat?.isDirectory()) throw new Error(stat ? `${a.path} is a file: path names the folder to look in` : `${a.path}: no such folder${starred(a.path, "pattern") || nowhere(String(a.path))}`);
    return files(asked, HELD_MS) ?? apart(asked, GLOB_S + SPARE_S, env.signal);
}

/** Where the working folder has a file of the name asked for, or of that name with another ending, to say with "no such
 *  file"; or "". A model that built a site named its page where the sources are (index.html), the page was in the build's
 *  folder (dist/index.html), and it ended without showing it. Five at most: those whose folders are named as the ones asked
 *  for first, then the newest. */
export function elsewhere(given) {
    const plain = text => slash(text).toLowerCase().normalize(), stemOf = text => text.replace(/(?<=.)\.[^.]+$/, "");
    const parts = plain(given).replace(/^["'`\s]+|(:\d+)*["'`\s]*$/g, "").split("/").filter(part => part && part !== "." && part !== ".."), asked = parts.at(-1) ?? "";
    try {
        const { root } = locate("."), found = [];
        for (const file of asked ? walk(root, { until: performance.now() + HELD_MS }) : []) {
            const own = plain(name(file, root)).split("/"), last = own.at(-1);
            if (stemOf(last) !== stemOf(asked)) continue;
            let like = +(last === asked);
            while (like && like < parts.length && own.at(-1 - like) === parts.at(-1 - like)) like++;
            found.push([like, fs.statSync(file, { throwIfNoEntry: false })?.mtimeMs ?? 0, file]);
        }
        const best = found.some(([like]) => like) ? found.filter(([like]) => like) : found;
        return best.length ? `. The folder has ${best.sort((a, b) => b[0] - a[0] || b[1] - a[1]).slice(0, 5).map(([, , file]) => name(file, root)).join(", ")}` : "";
    } catch { return ""; }
}

/** What a call is told besides that its path leads to nothing: where the working folder has a file of its name, or what ~ or
 *  a web address is to be. The home folder is not read by its sign: the whole path is asked about, as any file outside the
 *  working folder is. */
export const nowhere = given => (/^https?:\/\//i.test(given) ? ". WebFetch reads a page of the web" : "") || elsewhere(given)
    || (/^~([\\/]|$)/.test(given) ? `. ~ is the home folder in commands alone: give the whole path, ${slash(path.join(os.homedir(), given.slice(1)))}` : "");

// The names of grep's classes ([[:space:]]), as JavaScript writes them inside [ ].
const CLASSES = { alpha: "a-zA-Z", digit: "0-9", alnum: "a-zA-Z0-9", upper: "A-Z", lower: "a-z", space: "\\s", blank: " \\t", xdigit: "0-9a-fA-F", word: "\\w", punct: "!-\\/:-@\\[-`{-~" };

/** A pattern of the model's as JavaScript's regular expression: { source, flags }. What grep and ripgrep read otherwise is
 *  put as they read it: (?i) at its start, and the classes of [[:space:]]. One that asks for a line's end is refused, since
 *  a search looks at one line at a time and would find nothing. */
function expression(given, ignoreCase) {
    const inline = /^\(\?([imsux]+)\)/.exec(given)?.[1] ?? "", flags = ignoreCase || inline.includes("i") ? "i" : "";
    const source = given.slice(inline && inline.length + 3).replace(/\[:(\w+):\]/g, (all, name) => CLASSES[name] ?? all);
    if (/\\n|\n/.test(source.replace(/\\\\/g, "").replace(/\[(?:\\.|[^\]\\])*\]/g, ""))) throw new Error("a search looks at one line at a time, so a pattern with \\n finds nothing: search for one of the lines, with context for those around it");
    try { new RegExp(source, flags); } catch (e) {
        throw new Error(`the pattern is not a regular expression: ${e.message.replace(/^Invalid regular expression: /, "")}. To find it as plain text: ${given.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`);
    }
    return { source, flags };
}

/** Grep: the call is checked here, and the search (`search`) runs in a thread of its own. */
export function grep(a, env = {}) {
    if (!a.pattern) throw new Error("no pattern");
    const { source, flags } = expression(String(a.pattern), a.ignore_case);
    const { root, target } = locate(String(a.path ?? "."));
    const stat = statOf(target);
    if (!stat) throw new Error(`${a.path}: no such file or folder${starred(a.path, "glob") || nowhere(String(a.path))}`);
    if (!stat.isDirectory() && piped(target, stat)) throw new Error(`${a.path} is not a file but a pipe or a device: it is not read`);
    if (a.glob) wanted(String(a.glob), root, target);
    return apart({ find: "lines", pattern: source, flags, glob: a.glob ? String(a.glob) : "", root, target, file: !stat.isDirectory(),
        context: Math.min(AROUND, Math.max(0, Math.trunc(Number(a.context) || 0))), wished: Math.trunc(Number(a.context) || 0), room: Math.round(ROOM * (env.scale?.() ?? 1)) }, GREP_S, env.signal);
}

/** The files of `list` in their order, each with a promise of what it holds: { size, bytes }, the bytes only of one of WHOLE
 *  bytes at most. AHEAD of them are being read while one is searched: an antivirus looks at each file as it is opened, some
 *  0.3 ms a file, and eight at once took a third of that time over 12,000 files. */
function* loading(list) {
    const load = async file => { const { size } = await fs.promises.stat(file); return { size, bytes: size > WHOLE ? null : await fs.promises.readFile(file) }; };
    for (const going = [], left = list[Symbol.iterator](); ;) {
        for (let next; going.length < AHEAD && !(next = left.next()).done;) { const loaded = load(next.value); loaded.catch(() => {}); going.push([next.value, loaded]); }
        if (!going.length) return;
        yield going.shift();
    }
}

/** The lines of a file, { lines, before } a piece: the lines of the piece, and how many came before it. A file of WHOLE
 *  bytes at most is one piece (`bytes`); a larger one is read a piece at a time, each cut at a line's end, so that a log of
 *  any size is searched without being held whole beside an engine that has locked most of the PC's memory. Nothing where the
 *  file is no text. */
function* pieces(file, bytes) {
    // Without the byte-order mark, before which ^using found nothing in a C# file's first line; the last line's end begins no line.
    const split = held => { const it = decoded(held), lines = it && unmarked(it.text).split(/\r?\n/); if (lines?.at(-1) === "") lines.pop(); return lines; };
    if (bytes) { const lines = split(bytes); if (lines) yield { lines, before: 0 }; return; }
    const from = fs.openSync(file, "r");
    try {
        const head = Buffer.alloc(8192), kind = decoded(head.subarray(0, fs.readSync(from, head, 0, head.length, 0)));
        if (!kind) return;
        if (kind.as === "UTF-16") { yield { lines: split(fs.readFileSync(file)) ?? [], before: 0 }; return; } // its line ends are of two bytes: taken whole
        for (let rest = Buffer.alloc(0), before = 0, at = 0; ;) {
            const next = Buffer.alloc(WHOLE), got = fs.readSync(from, next, 0, WHOLE, at), all = Buffer.concat([rest, next.subarray(0, got)]);
            const cut = got ? all.lastIndexOf(10) + 1 || (all.length > LARGE ? all.length : 0) : all.length, lines = split(all.subarray(0, cut)) ?? [];
            if (lines.length) yield { lines, before };
            if (!got) return;
            [at, before, rest] = [at + got, before + lines.length, all.subarray(cut)];
        }
    } finally { fs.closeSync(from); }
}

/** The lines of the files under `target` (or of the file) that match, MATCHES at most, as `file:line: text`; of a long line,
 *  what is around its match. With `context`, that many lines before and after each as well, as grep gives them: a line around
 *  a match as `file-line- text`, lines that follow one another together, and `--` between such groups; LINES at most in all.
 *  The model then need not Read around every match it finds. `room`: the characters of a result. A folder's files that hold
 *  secrets by their names (`secret`) are passed over and named at the end, whether or not one would match: the person is
 *  asked about each (host/allow.mjs). So are the files that it could not search. `wished`: the lines around a match that were
 *  asked for; where they are more than `context` gives, the result says so. */
async function search({ pattern: source, flags, glob, root, target, file, context, wished, room }) {
    const matching = new RegExp(source, flags), want = glob && !file ? wanted(glob, root, target) : null, until = performance.now() + (GREP_S - SPARE_S) * 1000;
    const lines = [], told = { over: new Set(), cut: false }, passed = [], held = [], large = [];
    let found = 0, taken = 0, looked = 0, full = false;
    const add = line => { lines.push(line); taken += line.length + 1; };
    // A line as it is given: whole, or WIDE characters of it from a little before its match, with … where it goes on.
    const shown = (line, at = 0) => {
        const from = line.length <= WIDE ? 0 : Math.max(0, Math.min(at - 100, line.length - WIDE));
        return (from ? "…" : "") + line.slice(from, from + WIDE) + (from + WIDE < line.length ? "…" : "");
    };
    function* searched() {
        for (const f of file ? [target] : walk(target, { names: want?.names, until, told })) {
            if (want && !want.test(f)) continue;
            if (!file && secret(path.basename(f))) passed.push(name(f, root));
            else yield f;
        }
    }
    each: for (const [f, loaded] of loading(searched())) {
        const its = name(f, root);
        looked++;
        try {
            const { size, bytes } = await loaded;
            if (!file && size > LARGE) { large.push(its); continue; }
            let any = false;
            for (const { lines: all, before } of pieces(f, bytes)) {
                any = true;
                if (performance.now() > until) { told.cut = true; break each; }
                const hits = new Map(); // the lines that match, by where in each
                for (const [i, line] of all.entries()) { const m = matching.exec(line); if (m) hits.set(i, m.index); if (found + hits.size > MATCHES) break; }
                let last = -2; // the last line of this piece given
                for (const [i, at] of hits) {
                    if (found === MATCHES || lines.length >= LINES || taken > room) { full = true; break each; }
                    found++;
                    if (!context) { const line = all[i].trim(); add(`${its}:${before + i + 1}: ${shown(line, at - all[i].indexOf(line))}`); continue; }
                    // From the line after the last one given, so that no line comes twice: a match among the lines after
                    // another match is there already, and brings only the lines after itself.
                    const first = Math.max(last + 1, i - context, 0), end = Math.min(all.length - 1, i + context);
                    if (lines.length && first > last + 1) add("--"); // not the next line: a new group, in this file or the next
                    for (let k = first; k <= end; k++) add(hits.has(k) ? `${its}:${before + k + 1}: ${shown(all[k].trimEnd(), hits.get(k))}` : `${its}-${before + k + 1}- ${shown(all[k].trimEnd())}`);
                    last = Math.max(last, end);
                }
            }
            if (file && !any) return `no matches: ${its} is not a text file`;
        } catch { held.push(its); }
    }
    const notes = [lines.length && wished > context && `[context is ${context} lines at most: for more of a file, Read it from an offset]`, full && "[more matches: narrow the pattern, the path or the glob]", told.cut && `[the search ended after ${GREP_S - SPARE_S} s, with part of it not looked at: narrow the path or the glob]`,
        passed.length && `[not searched, since they may hold passwords or keys: ${some(passed)}. A Read or Grep of one by its path asks the user]`,
        large.length && `[not searched, larger than ${LARGE / 1e6} MB: ${some(large)}. Name one in path to search it]`, held.length && `[could not be read, held by another program or not this user's: ${some(held)}]`];
    if (!lines.length) notes.push(want && !looked && !passed.length && !told.cut && `[no file matches the glob ${glob}]`, told.over.size && `[not searched: ${some([...told.over])}. Name one in path to search it]`);
    return [lines.join("\n") || "no matches", ...notes.filter(Boolean)].join("\n");
}

if (!isMainThread && workerData?.find) parentPort.postMessage(workerData.find === "files" ? files(workerData, GLOB_S * 1000, true) : await search(workerData));
