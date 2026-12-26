// `keyhole-cli pull` (app/cli.mjs): a model file downloaded with what a start of it uses, and what is made of them made here,
// by the app's own downloads and makes (app/models/download.mjs, make.mjs).
import fs from "node:fs";
import path from "node:path";
import { DATA, KEYHOLE, engineExe, fold } from "../common.mjs";
import { plan } from "../engine/modes.mjs";
import { shared } from "../engine/rig.mjs";
import { fitHere } from "../fit.mjs";
import { ITEMS, where } from "../models/catalog.mjs";
import { downloads, free } from "../models/download.mjs";
import { maker } from "../models/make.mjs";
import { SIGNS, gb, progress, say, span } from "../terminal.mjs";
import { VERSION } from "../version.mjs";
import { choices, here, listed, misplaced, namesNano, nanoStart, noLoad, notThere } from "./plan.mjs";
import { inWords, offline, passing } from "./words.mjs";

const SPARE = 2e9; // the bytes a download leaves free on the drive (models/download.mjs, MARGIN)
/** The seconds before each new try of a download that the network ended, while no byte comes: ten minutes in all where some
 *  came in this pull (a router that starts again, a night's reconnect), seven seconds where the server never sent any. */
const WAITS = [2, 5, 10, 20, 30, 30, ...Array(8).fill(60)], FIRST = 2;

/** What a pull of a start brings, item by item in order, each once: the file (after the file it is made from, where it is
 *  made here and is not here yet), then the extras a start of it uses (its drafting head, its vision file), then what is
 *  made here to write faster (the head's 4-bit copy), after its own source. Reckoned before anything comes, as plan()
 *  finds them one after another: each as if what comes before it were here. `required`: false for what a pull goes on
 *  without. `older(id)`: the file here is an earlier release, which comes again. */
function wanted(start, vars, older = () => false) {
    const folder = vars.KEYHOLE_MODELS, list = [], coming = new Set(), item = id => ITEMS.find(i => i.id === id);
    const add = (id, required) => {
        const it = item(id);
        if (list.some(w => w.id === id)) return;
        if (it.made && !(here(folder, it) && !older(id))) add(it.from, required);
        list.push({ id, required });
        for (const s of it.shards) coming.add(fold(path.join(where(folder, it), s.name)));
    };
    const exists = file => coming.has(fold(file)) || fs.existsSync(file);
    add(start.file.id, true);
    const uses = plan(start.word, vars, KEYHOLE, [], exists);
    for (const x of ITEMS.filter(i => uses.used?.includes(i.id) || uses.without?.includes(i.id))) add(x.id, true);
    for (const id of plan(start.word, vars, KEYHOLE, [], exists).faster ?? []) add(id, false);
    return list;
}

/** Whether another file's shard with the same bytes (the catalog's SHA-256) is here at its full size: a download links to
 *  it rather than fetch it again (models/download.mjs). */
const twin = (folder, shard) => ITEMS.some(o => o.shards.some(s => s !== shard && s.sha256 && s.sha256 === shard.sha256
    && fs.statSync(path.join(where(folder, o), s.name), { throwIfNoEntry: false })?.size === s.size));

/** Brings a file, then what a start of it uses (its drafting head, its vision file), then what is made here to write
 *  faster (the head's 4-bit copy). A file made on this PC is made from its source, which comes first. What is here
 *  already is left as it is. Refused before anything comes where the drive lacks the room for all of it; a download that the
 *  network ends is tried again, from what came. What it does now is said on standard error, its progress not with `quiet`;
 *  with `json`, as one JSON object a line on standard output instead, and nothing else there (docs/other-tools.md, "The
 *  progress of a pull, as JSON lines"). `get` and `engine`: the downloads' and the makes' own, or a check's stand-ins;
 *  `waits`: WAITS, or a check's shorter ones. */
export async function pull(name, given, { engine = [engineExe()], get, json = false, quiet = false, waits = WAITS } = {}) {
    const line = json ? event => process.stdout.write(`${JSON.stringify(event)}\n`) : () => {}, told = json ? () => {} : say;
    const files = [], failed = [], item = id => ITEMS.find(i => i.id === id);
    let current = "", stopped = false, over = false, tick = null, lost = null, wake = () => {}; // lost: the error a download ended with
    try {
        const start = namesNano(name) ? nanoStart(given) : listed(name, given, "there is nothing to download"), { vars } = choices(start, given), folder = vars.KEYHOLE_MODELS, lock = path.join(shared(KEYHOLE), "rig.lock");
        // The app's models' folder on a drive that is not plugged in: nothing goes to another drive in its place. One that is
        // named for this pull is made where it is not there.
        const away = notThere({ absent: given.absent, env: {} }, folder);
        if (away) throw new Error(away);
        const lies = misplaced(start.file, folder);
        if (lies) say(lies); // a download of it again, tens of GB, may not be what is wanted: Ctrl+C keeps it from coming
        const not = noLoad(start.file, fitHere(start.file, given.pc, +vars.KEYHOLE_CTX, given.loads));
        if (not) say(not); // said before tens of GB come; another PC may be what they are for
        const running = () => !process.env.KEYHOLE_RIG_HELD && fs.existsSync(lock); // an engine may read the files, or a job holds this PC
        const show = progress(process.stderr, { quiet: json || quiet });
        const d = downloads({ folder: () => folder, tell: () => look(), running, sums: path.join(DATA, "sums.json"), failed: (id, e) => (lost = e), ...(get && { get }) });
        const makes = maker({ folder: () => folder, root: KEYHOLE, engine, tell: () => look(), running, kept: d.keep, older: d.older });

        // Every file the pull covers, each shard of each item, as it is now: here already (`present`), to download (or to
        // `update`, an earlier release here), to `link` to the same bytes here under another file's name, or to `make`.
        // `done`: its bytes here, a download's part included, from which the download goes on.
        const now = new Map(d.view().map(v => [v.id, v])), list = wanted(start, vars, d.older);
        for (const { id, required } of list) {
            const it = item(id), role = id === start.file.id ? "model" : it.extra ? it.kind : "source";
            it.shards.forEach((s, k) => {
                const v = now.get(id).shards[k], file = path.join(where(folder, it), s.name);
                const how = v.here && !v.older ? "present" : it.made ? "make" : v.older ? "update" : twin(folder, s) ? "link" : "download";
                const bytes = how === "present" ? fs.statSync(file).size : s.size;
                files.push({ index: files.length + 1, name: s.name, item: id, role, required, how, bytes, path: file,
                    done: how === "present" ? bytes : ["download", "update"].includes(how) ? Math.min(v.part, s.size) : 0, ended: false, seen: false, was: false });
            });
        }
        // Overall: the files finished (those here from the start among them, as their bytes are) and the bytes.
        const total = files.reduce((n, f) => n + f.bytes, 0), overall = () => ({ files_done: files.filter(f => (f.ended && !f.failed) || f.how === "present").length,
            bytes_done: files.reduce((n, f) => n + f.done, 0), bytes_total: total });
        const which = f => ({ index: f.index, file_count: files.length, name: f.name, item: f.item });
        line({ event: "start", version: VERSION, model: start.file.id, mode: start.word, folder, file_count: files.length, ...overall(),
            bytes_to_download: files.filter(f => ["download", "update"].includes(f.how)).reduce((n, f) => n + f.bytes - f.done, 0),
            files: files.map(f => ({ index: f.index, name: f.name, item: f.item, role: f.role, required: f.required, how: f.how, bytes: f.bytes, bytes_done: f.done, path: f.path })) });

        // The room for all that must come, looked at before any of it does: each file's own look (download.mjs) would find
        // the last one's missing only after hours of the first.
        const coming = files.filter(f => ["download", "update"].includes(f.how)), making = list.filter(w => w.required && item(w.id).made && files.some(f => f.item === w.id && f.how === "make"));
        const left = () => coming.reduce((n, f) => n + f.bytes - f.done, 0), need = left() + making.reduce((n, w) => n + item(w.id).shards[0].size, 0), room = need ? free(where(folder, start.file)) : 0;
        if (need && room < need + SPARE) throw new Error(`${start.file.id} with what a start of it uses needs ${gb(need)} more on the drive and 2 GB to spare, and the drive of ${folder} has ${gb(room)} free: make room there, or name a folder on another drive with --models`);
        if (coming.length) {
            const extras = [...new Set(coming.map(f => item(f.item)).filter(i => i.extra).map(i => i.what))].join(" and "), source = coming.find(f => f.role === "source")?.item;
            const whole = coming.some(f => !item(f.item).extra), what = whole ? `${start.file.id}${source ? `, made here from ${source}` : ""}${extras ? `, with ${extras}` : ""}` : `${extras} of ${start.file.id}`;
            told(`${what}: ${gb(left())} to download into ${folder}`);
        }

        /** A file of the pull whose bytes are all here: `how` it came (present, downloaded, linked, made). */
        const finish = (f, how) => {
            if (f.ended) return;
            Object.assign(f, { ended: true, done: f.bytes });
            line({ event: "file_done", ...which(f), how, bytes: f.bytes, ...overall() });
        };
        /** A step's progress: its first event and its last at once, others at most every 0.4 s and only where it moved. A
         *  download that ends in its check is told whole first, so that its bytes add up to its size. */
        let last = null, speed = 0, rated = 0; // speed: the bytes a second, smoothed, for the time left
        const report = (f, phase, done, of, unit, rate) => {
            const t = Date.now(), same = last?.f === f && last.phase === phase;
            if (!same && last?.f === f && last.phase === "downloading" && phase === "checking" && last.done < f.bytes) {
                line({ event: "downloading", ...which(f), done: f.bytes, total: f.bytes, unit: "bytes", rate: Math.round(last.rate ?? 0), ...overall() });
            }
            if (same && (done === last.done || t - last.at < 400)) return;
            last = { f, phase, done, rate, at: t };
            line({ event: phase, ...which(f), done, total: of, unit, ...(phase === "downloading" && { rate: Math.round(rate ?? 0) }), ...overall() });
        };
        /** Looks at the item under way: its step's progress, and its shards that came (in their order). Called by the
         *  downloads and the makes as they go, and every 0.5 s. */
        const look = () => {
            const it = item(current);
            if (!it || over) return;
            if (it.made) {
                const j = makes.view(), f = files.find(x => x.item === it.id);
                if (!j || j.id !== it.id || !f) return;
                if (["waiting", "making"].includes(j.state)) report(f, "making", j.got, j.of, "tensors");
                else if (j.state === "checking") report(f, "checking", j.got, j.of, "bytes");
                if (j.state === "making") show(j.id + j.state, `making ${j.id}${j.of ? `: ${Math.floor((100 * j.got) / j.of)}%` : ""}`);
                else if (j.state === "checking") show(j.id + j.state, `checking ${j.id}${j.of ? `: ${Math.floor((100 * j.got) / j.of)}%` : ""}`);
                return;
            }
            const v = d.view().find(i => i.id === it.id), j = v.job;
            if (j?.file && ["downloading", "checking"].includes(j.state)) {
                const f = files.find(x => x.item === it.id && x.name === j.file);
                if (f) {
                    f.seen = true;
                    f.done = j.state === "downloading" ? Math.max(f.done, Math.min(j.got, f.bytes)) : f.bytes; // a new try begins a little before the last one's end
                    report(f, j.state, j.state === "downloading" ? f.done : j.got, j.of, "bytes", j.rate);
                }
                if (j.rate && j.rate !== rated) speed = speed ? 0.8 * speed + 0.2 * j.rate : j.rate;
                rated = j.rate;
                const all = overall();
                if (j.state === "downloading") show(j.file, `${j.file}: ${gb(j.got)} of ${gb(j.of)}${j.rate ? `, ${(j.rate / 1e6).toFixed(0)} MB/s` : ""}; ${Math.floor((100 * all.bytes_done) / all.bytes_total)}% of all${speed ? `, ${span(left() / speed)} left` : ""}`, j.file);
                else show(j.file + j.state, `checking ${j.file}${j.of ? `: ${Math.floor((100 * j.got) / j.of)}%` : ""}`, j.file);
            }
            for (const s of v.shards) {
                const f = files.find(x => x.item === it.id && x.name === s.name);
                if (!(s.here && !s.older) || !f) break;
                finish(f, f.was ? "present" : f.seen ? "downloaded" : "linked");
            }
        };
        tick = setInterval(() => { try { look(); } catch {} }, 500); // a look that fails is only a line not written
        tick.unref();

        let came = false; // whether the server has sent anything in this pull
        const bring = async id => {
            const it = item(id), mine = files.filter(f => f.item === id);
            current = id;
            if (stopped) throw new Error("stopped: the next pull goes on from what came"); // asked between two files
            if (here(folder, it) && !d.older(id)) {
                told(`${id} is here`);
                for (const f of mine) finish(f, "present");
                return;
            }
            const before = d.view().find(i => i.id === id).shards;
            mine.forEach((f, k) => (f.was = before[k].here && !before[k].older));
            for (let tries = 0; ; tries++) {
                const had = left();
                lost = null;
                await (it.made ? makes.start(id, { again: here(folder, it) }) : d.start(id)); // here, but an earlier release: again
                const job = it.made ? makes.view() : d.view().find(i => i.id === id).job;
                show.clear();
                if (stopped) throw new Error("stopped: the next pull goes on from what came");
                if (!job?.error) break;
                // What came by now, as the drive has it: the last look at the download may be half a second old.
                d.view().find(i => i.id === id).shards.forEach((s, k) => { if (!s.here || s.older) mine[k].done = Math.max(mine[k].done, Math.min(s.part, mine[k].bytes)); });
                if (left() < had) { tries = 0; came = true; } // bytes came since the last try: the count begins anew
                const f = mine.find(x => !x.ended), wait = lost && passing(lost) && (came || (!offline(lost) && tries < FIRST)) ? waits[tries] : undefined;
                const why = !lost ? job.error : wait && lost.answered ? lost.message : inWords(lost, "huggingface.co"); // while it tries again, no word of what to do
                if (wait === undefined) throw new Error(`${why}${lost && passing(lost) && f?.done ? `; what came of ${f.name} is kept, and the next pull goes on from there` : ""}`);
                show(`${id} ${tries}`, `${why}: trying again in ${wait} s`);
                if (f) line({ event: "downloading", ...which(f), done: f.done, total: f.bytes, unit: "bytes", rate: 0, retry_in: wait, why, ...overall() });
                await new Promise(resolve => { const timer = setTimeout(resolve, 1000 * wait); wake = () => { clearTimeout(timer); resolve(); }; }); // a stop ends the wait too
                if (stopped) throw new Error("stopped: the next pull goes on from what came");
            }
            look();
            for (const f of mine) finish(f, f.was ? "present" : it.made ? "made" : f.seen ? "downloaded" : "linked");
            told(`${id} ${it.made ? "was made" : "is downloaded"}`);
        };
        const stop = () => { stopped = true; d.pause(current); makes.stop(); wake(); };
        for (const sign of SIGNS) process.on(sign, stop);
        for (const { id, required } of list) {
            if (required) { await bring(id); continue; }
            try { await bring(id); } catch (e) {
                if (stopped) throw e;
                told(`${id} was not made, and replies come a little slower without it: ${e.message}`);
                for (const f of files.filter(x => x.item === id && !x.ended)) {
                    Object.assign(f, { ended: true, failed: true, done: 0 });
                    failed.push(f.name);
                    line({ event: "file_failed", ...which(f), required: false, message: e.message, ...overall() });
                }
            }
        }
        over = true;
        told(`keyhole-cli serve ${start.file.id} starts it`);
        line({ event: "done", model: start.file.id, file_count: files.length, ...overall(), failed, exit_code: 0 });
        return 0;
    } catch (e) {
        over = true;
        const f = files.find(x => x.item === current && !x.ended);
        line({ event: "error", message: inWords(e), stopped, ...(f && { index: f.index, file_count: files.length, name: f.name, item: f.item }), exit_code: 1 });
        throw Object.assign(e, { told: true });
    } finally {
        clearInterval(tick);
    }
}
