// The tool Read: a file's lines, a picture, or a PDF's pages as pictures.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { file } from "../common.mjs";
import { locate, piped, statOf } from "./files.mjs";
import { nowhere } from "./find.mjs";
import { run } from "./run.mjs";
import { decoded, unmarked } from "./text.mjs";

// Of a file a call, at the base: about 4,500 tokens, for an engine that reads a result at about 100 tokens a second
// into a context of 32,768. A faster engine with a longer context gets more a call (`env.scale`, sizes.mjs).
export const LINES = 400, TEXT = 16000;
const WIDE = 2000, HELD = 100; // characters of a line; names of a folder
export const PICTURES = { ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".bmp": "image/bmp" }; // what the engine decodes
const picture = (media_type, bytes) => ({ type: "image", source: { type: "base64", media_type, data: bytes.toString("base64") } });

/** What a folder holds, its folders first, for a call that names one: the model asks for it so. */
function held(target) {
    const list = fs.readdirSync(target, { withFileTypes: true }).map(e => (e.isDirectory() ? [0, e.name + "/"] : [1, e.name])).sort(([a], [b]) => a - b).map(([, name]) => name);
    return list.length ? ` with ${list.slice(0, HELD).join(", ")}${list.length > HELD ? ` and ${list.length - HELD} more` : ""}. Glob lists the files below it` : " with nothing in it";
}

/** A file's lines from `offset` on (from the end where it is negative), numbered as `cat -n` numbers them, LINES of them or
 *  TEXT characters a call at the base and `env.scale()` times that where the host says so; a picture as a picture; pages of
 *  a PDF as pictures. Only a file that is one (a link to one too, `piped`): a read of a FIFO, or of a device, would wait on
 *  the host's only thread. A text that is not UTF-8 is read as what it is, and the model told (text.mjs). */
export async function read(a, env) {
    const given = file(a), { target } = locate(given);
    if (!given) throw new Error("no file_path: name the file to read");
    const stat = statOf(target);
    if (!stat) throw new Error(`${given}: no such file${nowhere(given)}`);
    if (stat.isDirectory()) throw new Error(`${given} is a folder${held(target)}`);
    if (piped(target, stat)) throw new Error(`${given} is not a file but a pipe or a device: it is not read`);
    const kind = path.extname(target).toLowerCase();
    if (PICTURES[kind] || kind === ".pdf") {
        if (!env.sees) throw new Error(`${given} is a ${kind === ".pdf" ? "PDF, which is read as pictures of its pages" : "picture"}, and this model does not see pictures`);
        if (kind === ".pdf") return pdf(given, target, a.pages, env);
        if (stat.size > 8e6) throw new Error(`${given}: a picture of ${stat.size} bytes is too large (8 MB at most)`);
        return { text: `${given}: a picture of ${stat.size} bytes`, pictures: [picture(PICTURES[kind], fs.readFileSync(target))] };
    }
    if (stat.size > 32e6) throw new Error(`${given} holds ${stat.size} bytes, too many to read: Grep finds lines in it`);
    const it = decoded(fs.readFileSync(target));
    if (!it) throw new Error(`${given} is not a text file`);
    const lines = unmarked(it.text).split(/\r?\n/);
    if (lines.at(-1) === "") lines.pop();
    const times = env.scale?.() ?? 1, room = Math.round(LINES * times), text = Math.round(TEXT * times);
    const asked = Math.trunc(Number(a.offset) || 1), from = Math.max(1, asked < 0 ? lines.length + 1 + asked : asked), most = Math.min(room, Math.max(1, Math.trunc(Number(a.limit) || room)));
    if (from > lines.length) return lines.length ? `[${given} has ${lines.length} lines]` : `[${given} is empty]`;
    let out = "", n = from, cut = false;
    for (; n <= lines.length && n < from + most && out.length < text; n++) {
        const line = lines[n - 1], long = line.length > WIDE;
        out += `${n}\t${long ? line.slice(0, WIDE) + " [line cut]" : line}\n`;
        cut ||= long;
    }
    return out + (it.as ? `[read as ${it.as}: Edit leaves such a file as it is, since it is not UTF-8]\n` : "") + (cut ? `[lines are cut at ${WIDE} characters: Grep gives what is around a match in one]\n` : "")
        + (n <= lines.length ? `[lines ${from} to ${n - 1} of ${lines.length}: offset ${n} gives the next]` : "");
}

/** Up to four pages of a PDF as pictures, through poppler's pdftoppm if the PATH has it. */
async function pdf(given, target, pages, env) {
    const [, a, b] = /^(\d+)(?:\s*-\s*(\d+))?$/.exec(String(pages ?? "1").trim()) ?? [];
    if (!a) throw new Error('pages is a number or a range: "3", "2-5"');
    const first = Math.max(1, +a), last = Math.min(Math.max(first, +(b ?? a)), first + 3);
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-pdf-"));
    try {
        const done = await run("pdftoppm", ["-png", "-r", "100", "-f", String(first), "-l", String(last), target, path.join(folder, "p")], { seconds: 60, signal: env.signal });
        if (done.missing) throw new Error("a PDF is read through poppler's pdftoppm, which this PC does not have: the file cannot be opened");
        const made = fs.readdirSync(folder).sort();
        if (!made.length) throw new Error(`${given}: pages ${first} to ${last} could not be read`);
        return { text: `${given}: ${made.length === 1 ? `page ${first} as a picture` : `pages ${first} to ${first + made.length - 1} as pictures`} (4 a call; "pages" names others)`, pictures: made.map(f => picture("image/png", fs.readFileSync(path.join(folder, f)))) };
    } finally {
        fs.rmSync(folder, { recursive: true, force: true });
    }
}
