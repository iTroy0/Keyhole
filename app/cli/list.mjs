// `keyhole-cli list` (app/cli.mjs): the model files Keyhole runs, for a person as a table, for a program as JSON; and, apart
// from them, the files of one's own that the app has by a name ("Use own model").
import fs from "node:fs";
import { FAMILIES } from "../engine/modes.mjs";
import { fastest, fitHere } from "../fit.mjs";
import { FILES, STARTS, bytes } from "../models/catalog.mjs";
import { OWN, contexts } from "../settings.mjs";
import { gb, say } from "../terminal.mjs";
import { VERSION } from "../version.mjs";
import { wrap } from "./help.mjs";
import { bytesHere, choices, here, noLoad, notThere, ownStart, startOf } from "./plan.mjs";

/** The list: the models' folder, and each file of the catalog as a program reads it. `size`: its bytes; `installed`: all of
 *  it is here, and `bytes_here`, how much of it is, a download's part included; `url`: where it comes from, or `made_from`, the file it is made from on this PC; `context` and `ram_gb`: the
 *  tokens and the GB of RAM a `serve` of it takes here unless told, `context_max` the most tokens; `fits`: VRAM and RAM
 *  hold all its experts at that context, so that no token waits for the drive (null where this PC's parts could not be
 *  read), and `nearly`, only where it is true, that they hold all but those used least, so that a token seldom waits; `loads`, only where it is false: a
 *  file of NemoChonk-Nano that this PC has not the VRAM or the RAM for at that context, `why` in words; `about`: what a file is for, where its
 *  model's files say it; `modes`: its starts' words, the first the one its name alone starts. `own`: the files of one's own, each by the name
 *  a `serve` takes: its `path`, whether it is there now (`installed`), its family by the engine's last check (null before
 *  one), and the tokens and the RAM a `serve` of it takes. */
export function models({ flags = {}, env = process.env, settings, pc, loads }) {
    const only = from => (from.KEYHOLE_MODELS == null ? {} : { KEYHOLE_MODELS: from.KEYHOLE_MODELS }), given = { flags: only(flags), env: only(env), settings, pc, loads };
    const rows = FILES.filter(f => !f.checking).map(f => {
        const { vars } = choices(STARTS.find(s => s.file.id === f.id), given), ctx = +vars.KEYHOLE_CTX, fit = fitHere(f, pc, ctx, loads), why = noLoad(f, fit);
        return { name: f.id, family: f.family, quant: f.quant, size: bytes(f), installed: here(vars.KEYHOLE_MODELS, f), bytes_here: bytesHere(vars.KEYHOLE_MODELS, f),
            url: f.made ? null : `https://huggingface.co/${f.repo}`, made_from: f.made ? f.from : null, context: ctx, context_max: contexts(f.modes[0].word).at(-1),
            ram_gb: vars.KEYHOLE_RAM_GB == null ? null : +vars.KEYHOLE_RAM_GB, fits: fit.fits, ...(fit.nearly && { nearly: true }), ...(why && { loads: false, why }), ...(f.says && { about: f.says }), modes: f.modes.map(m => ({ word: m.word, name: m.name })) };
    });
    const own = (settings.own ?? []).map(p => {
        const { vars } = choices(ownStart(p), given);
        return { name: p.name, family: p.family || null, path: p.model, installed: fs.existsSync(p.model), context: +vars.KEYHOLE_CTX, context_max: contexts(OWN, p.family).at(-1), ram_gb: +(vars.KEYHOLE_RAM_GB ?? FAMILIES[p.family]?.ram ?? 0) || null };
    });
    return { version: VERSION, folder: choices(STARTS[0], given).vars.KEYHOLE_MODELS, models: rows, own };
}

/** The list as a table. The first columns stand as they always have (the name, the size, whether it is here), for whoever
 *  cuts them out of a pipe. On a terminal, `columns` wide, no row is folded: the last column is cut, and one too narrow for
 *  the names has the short ones in their place, which name a file as well; under it, what the columns mean and, with
 *  nothing here, which file to begin with (`first`). Below it all the files of one's own, a line each. */
export function table({ models: rows, folder, own }, columns = Infinity, first = "") {
    const cells = rows.map(m => ({
        NAME: m.name, SIZE: gb(m.size).padStart(8), HERE: m.installed ? "yes" : m.bytes_here ? `${Math.min(99, Math.floor((100 * m.bytes_here) / m.size))}%` : "no", FITS: m.fits == null ? "-" : m.fits ? "yes" : m.nearly ? "near" : m.loads === false ? "too big" : "no", "SHORT NAME": m.modes[0].word,
        "WHAT IT IS": [m.about, m.made_from && `made here from ${m.made_from}`, m.quant, ...m.modes.slice(1).map(x => `${x.word} starts it ${x.name.toLowerCase()}`)].filter(Boolean).join("; "),
    }));
    const wide = name => Math.max(name.length, ...cells.map(c => c[name].length)), all = ["NAME", "SIZE", "HERE", "FITS", "SHORT NAME"], sum = names => names.reduce((n, name) => n + wide(name) + 2, 0);
    const names = columns >= sum(all) ? all : ["SHORT NAME", "SIZE", "HERE", "FITS"], left = columns - sum(names) - 1, last = left >= 16 ? "WHAT IT IS" : "";
    const line = of => (names.map(name => (name === "SIZE" ? of(name).padStart(wide(name)) : of(name).padEnd(wide(name)))).join("  ") + (last && `  ${of(last).length > left ? `${of(last).slice(0, left - 1)}\u2026` : of(last)}`)).trimEnd();
    const under = columns === Infinity ? [] : ["", wrap(`FITS: this PC's VRAM and RAM hold all of its experts. A file that does not fit runs too, slower, since it reads the drive (near: seldom)${rows.some(m => m.loads === false) ? "; one too big for it does not load at the context a serve would take" : ""}.`, Math.min(columns - 1, 100)),
        ...(first && !rows.some(m => m.installed) ? [`keyhole-cli pull ${first} brings the one to begin with.`] : [])];
    const mine = own.length ? ["", wrap("Your own files, by their names in Keyhole's window (\"Use own model\"), which serve and tune take:", Math.min(columns - 1, 100)), ...own.map(p => `${p.name.padEnd(Math.max(...own.map(o => o.name.length)))}  ${p.path}${p.installed ? "" : " (not there now)"}`)] : [];
    return [line(name => name), ...cells.map(c => line(name => c[name])), ...under, `The models' folder: ${folder}`, ...mine].join("\n");
}

/** Prints the list, as JSON with `json`; gives the exit status. */
export function list(name, given, { json = false } = {}) {
    const all = models(given), away = notThere(given, all.folder);
    if (json) console.log(JSON.stringify(all, null, 2));
    else console.log(table(all, process.stdout.isTTY ? process.stdout.columns || 80 : Infinity, away ? "" : startOf(fastest(given.pc, 0, given.loads) ?? STARTS[0].word).word));
    if (away) say(away); // a drive not plugged in: that none of them is here says nothing of what is on it
    return 0;
}
