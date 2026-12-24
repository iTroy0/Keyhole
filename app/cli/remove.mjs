// `keyhole-cli remove` (app/cli.mjs): a model file deleted, and with it what a pull of it brought that no other file here
// uses: its drafting head, that head's 4-bit copy, its vision file. What goes, what stays and what that frees is said
// first, and asked about on a terminal; elsewhere --yes is asked for.
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { KEYHOLE } from "../common.mjs";
import { FAMILIES } from "../engine/modes.mjs";
import { says } from "../engine/rig.mjs";
import { running } from "../engine/running.mjs";
import { FILES, ITEMS, MODELS, where } from "../models/catalog.mjs";
import { downloads, holder } from "../models/download.mjs";
import { gb, say } from "../terminal.mjs";
import { all } from "./near.mjs";
import { bytesHere, folderOf, listed, notThere } from "./plan.mjs";

/** The model whose extras a file's starts use, by its id: its own, or the one that model names (catalog.mjs, `uses`). */
const kin = file => { const m = MODELS.find(m => m.id === file.model); return m.uses ?? m.id; };
const stat = file => fs.statSync(file, { bigint: true, throwIfNoEntry: false });

/** What a removal of `file` deletes in `folder`, and what stays: { items, files, freed, stays, by }. `items`: the catalog's
 *  items that go, the file first; `files`: each of their files here, a download's part among them, as { name, path, size,
 *  what, with }, `what` naming an extra and `with` the other files of the list that are the same file under another name
 *  (a hard link: it stays theirs); `freed`: the bytes the drive gets back; `stays`: the extras that are left, for `by`, the
 *  other files here that use them, or a model of one's own (the settings' `own`) that may. */
export function leaves(file, folder, own = []) {
    const extras = ITEMS.filter(i => i.extra && i.model === kin(file) && bytesHere(folder, i) > 0), others = FILES.filter(f => f.id !== file.id && kin(f) === kin(file) && bytesHere(folder, f) > 0).map(f => f.id);
    const mine = own.filter(p => !p.family || p.family === Object.keys(FAMILIES).find(name => name === MODELS.find(m => m.id === kin(file)).name)).map(p => p.name), by = [...others, ...mine];
    const items = [ITEMS.find(i => i.id === file.id), ...(by.length ? [] : extras)], ident = s => `${s.dev}:${s.ino}`;
    const files = items.flatMap(item => item.shards.flatMap(s => [s.name, `${s.name}.part`].flatMap(name => {
        const at = path.join(where(folder, item), name), here = stat(at);
        if (!here) return [];
        const twins = ITEMS.filter(o => o !== item && o.shards.some(x => x.sha256 === s.sha256 && x.name !== s.name && (t => t && ident(t) === ident(here))(stat(path.join(where(folder, o), x.name))))).map(o => o.id);
        return [{ name, path: at, size: Number(here.size), what: item.extra ? item.what : "", with: twins, links: Number(here.nlink), id: ident(here) }];
    })));
    // A file with another name on the drive, in the list or not, gives nothing back until its last name goes.
    const freed = [...new Set(files.map(f => f.id))].reduce((n, id) => { const same = files.filter(f => f.id === id); return n + (same.length >= same[0].links ? same[0].size : 0); }, 0);
    return { items, files: files.map(({ links, id, ...f }) => f), freed, stays: by.length ? extras.map(i => i.what) : [], by };
}

/** A question on the terminal; its answer, "" for none (Enter, Ctrl+C, the input's end). */
const ask = question => new Promise(resolve => {
    const rl = readline.createInterface({ input: process.stdin, output: process.stderr });
    rl.on("SIGINT", () => { process.stderr.write("\n"); rl.close(); }).on("close", () => resolve(""));
    rl.question(question, answer => { resolve(answer); rl.close(); });
});

/** Deletes the file that `name` names, once `yes` is given or the question is answered so; gives the exit status, 1 where
 *  nothing was deleted. Refused while an engine or another job runs, which may read the file, and while one of its parts
 *  is being downloaded. */
export async function remove(name, given, { json = false, yes = false, answer = null } = {}) {
    const { file } = listed(name, given, "Keyhole does not delete it, you do; \"Use own model\" in its window forgets the name"), folder = folderOf(given), away = notThere(given, folder);
    if (away) throw new Error(away);
    const { items, files, freed, stays, by } = leaves(file, folder, given.settings.own);
    if (!files.some(f => !f.what)) {
        const here = FILES.filter(f => bytesHere(folder, f) > 0).map(f => f.id);
        throw new Error(`${file.id} is not in ${folder}, so there is nothing to delete${here.length ? `: ${all(here)} ${here.length > 1 ? "are" : "is"} there` : ""}`);
    }
    const { line } = await running(KEYHOLE);
    if (line) throw new Error(`${says(line)} runs and may read ${file.id}: it can be deleted once that has ended${/: serve/.test(line) ? " (keyhole-cli stop, or the app's Engine page)" : ""}`);
    for (const item of items) for (const s of item.shards) {
        const pid = holder(`${path.join(where(folder, item), s.name)}.part`);
        if (pid) throw new Error(`${s.name} is being downloaded${pid > 0 ? ` (process ${pid})` : ""}: stop that first`);
    }
    if (!json) {
        const wide = Math.max(...files.map(f => f.name.length));
        say(`This deletes ${files.length === 1 ? "one file" : `${files.length} files`} in ${folder} and frees ${gb(freed)}:`);
        for (const f of files) say(`  ${f.name.padEnd(wide)}  ${gb(f.size).padStart(8)}${f.with.length ? `  the same file as ${all(f.with)}'s, which keeps it` : f.what ? `  ${f.what}, which no other file here uses` : ""}`);
        if (stays.length) say(`${all(stays).replace(/^t/, "T")} ${stays.length > 1 ? "stay" : "stays"}, which ${all(by)} may use.`);
    }
    if (!yes) {
        if (json || !(answer || (process.stdin.isTTY && process.stderr.isTTY))) throw new Error("nothing was deleted: this asks first, and there is no terminal to ask on; --yes deletes without the question");
        if (!/^y(es)?$/i.test(String(await (answer ?? ask)("Delete them? [y/N] ")).trim())) throw new Error("nothing was deleted");
    }
    const d = downloads({ folder: () => folder, tell: () => {} });
    for (const item of items) d.remove(item.id);
    if (json) console.log(JSON.stringify({ event: "done", model: file.id, folder, removed: files.map(f => f.path), freed, exit_code: 0 }));
    else say(`${file.id} is deleted: ${gb(freed)} freed`);
    return 0;
}
