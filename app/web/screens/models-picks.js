// The Models screen's first band: a line on this PC as the fit is reckoned for it, and three files picked for it of
// those that fit (app/fit.mjs): the fastest, the nearest the 8-bit file, and the smallest, all of the stock model's. Where none of the stock
// model's files of 4 bits and more fits, the files that read the least from the drive in their place: the least, then
// each nearer the 8-bit file than those before it, a small PC's choice between speed and nearness. A pick is a button
// that shows its file in the table and the panel. NemoChonk-Nano's tab has its own files' picks there (models-picks-nano.js).
import { el, number } from "../ui/dom.js";
import { gb, itemOf } from "./files.js";
import { nanoPicks } from "./models-picks-nano.js";

const GIB = 1024 ** 3;
/** A file that this PC's card does not load at the context chosen: the longest it does, else the VRAM it lacks. */
export const shortWords = f => (f.loadsAt ? `loads at up to ${number(f.loadsAt / 1024)}k` : `needs ${f.short} GB more VRAM`);
/** A file's fit on this PC in a few words. */
export const fitWords = f => (!f || f.fits == null ? "" : f.short > 0 ? shortWords(f) : f.fits ? `fits, ${f.ram} GB of RAM` : f.nearly ? `nearly fits, ${f.ram} GB of RAM` : f.more > 0 ? `needs ${f.more} GB more RAM` : `${f.ram} GB of RAM and ${f.drive} GB from the drive`);

/** This PC in a line: its card and RAM, what of the RAM the experts may take, and the context the fit is reckoned at. */
function thisPc(app, m = null) {
    const pc = app.pc, f = (m ? m.files.map(e => app.fits?.byFile?.[e.id]) : Object.values(app.fits?.byFile ?? {})).find(x => x?.room != null);
    if (!pc?.ram) return el("p", { class: "models-pc" }, el("b", {}, "This PC: "), "not read yet. The fit of each file shows once it is.");
    const ram = `${Math.round(pc.ram / GIB)} GB of RAM${f ? `, ${f.room} GB of it for experts` : ""}`;
    if (!pc.gpu) return el("p", { class: "models-pc" }, el("b", {}, "This PC: "), `its GPU not read; ${ram}. Without the GPU's memory no file is said to fit: a start shows where its experts sit.`);
    const others = pc.gpu.others != null && !pc.gpu.integrated ? `, ${(pc.gpu.others / 1e9).toFixed(1)} GB of it held by other programs` : "";
    // At the last start's context, or auto; a file that takes no context so long is reckoned at its longest (app/fit.mjs).
    const asked = app.settings?.context, less = !!asked && Object.values(app.fits?.byFile ?? {}).some(x => x?.full < asked);
    const at = f ? ` Fit is reckoned at a context of ${number(asked || (f.full ?? f.context))}${less ? ", or a file's longest where that is less" : ""}.` : "";
    // NemoChonk-Nano's files at auto: each at the longest context that its size leaves this card the room for.
    const own = m && !asked ? [...new Set(m.files.map(e => app.fits?.byFile?.[e.id]?.context))].sort((a, b) => a - b) : [];
    const each = own.length > 1 ? ` Fit is reckoned at the context that Auto gives each file, ${number(own[0])} to ${number(own.at(-1))}.` : at;
    return el("p", { class: "models-pc" }, el("b", {}, "This PC: "), `${pc.gpu.name}, ${pc.gpu.integrated ? "integrated" : `${Math.round(pc.gpu.bytes / GIB)} GB`}${others}; ${ram}.${each}`);
}

/** `files`: the catalog's files (not its extras), in its order; `stock`: the stock model's. `pick(id)` shows a file. `m`: the model shown. */
export function picks(app, files, pick, stock = [], m = null) {
    const by = app.fits?.byFile ?? {}, size = e => itemOf(app, e.id)?.size ?? 0;
    const find = id => files.find(e => e.id === id), fastest = find(app.fits?.fastest), nearest = find(app.fits?.nearest);
    const smallest = stock.filter(e => by[e.id]?.fits && !e.checking && !e.made).sort((a, b) => size(a) - size(b))[0];
    const tile = (kind, name, entry, tone, says) => entry && el("button", { type: "button", class: "model-pick", "data-name": `pick-${name}`, title: `Show ${entry.id}`, onclick: () => pick(entry.id) },
        el("span", { class: "pick-kind" + (tone ? ` ${tone}` : "") }, kind), el("span", { class: "pick-name num" }, entry.id),
        el("span", { class: "pick-says" }, says ?? [gb(size(entry)), fitWords(by[entry.id]), itemOf(app, entry.id)?.here ? "on this PC" : ""].filter(Boolean).join(" · ")));
    const own = app.fits?.picks?.[m?.id];
    if (own) return [thisPc(app, m), nanoPicks(app, m, own, tile, fitWords)];
    const reckoned = stock.filter(e => !e.checking && !e.made && by[e.id]?.fits != null);
    if (reckoned.length && !reckoned.some(e => !e.low && by[e.id].fits)) {
        const order = [...reckoned].sort((a, b) => (by[a.id].drive ?? 0) - (by[b.id].drive ?? 0) || (a.fit?.kl ?? 1) - (b.fit?.kl ?? 1)), chain = [];
        for (const e of order) if (!chain.length || (e.fit?.kl != null && e.fit.kl < Math.min(...chain.map(c => c.fit?.kl ?? Infinity)))) { chain.push(e); if (chain.length === 3) break; }
        const first = by[chain[0].id].fits ? ["Fits this PC", "good"] : ["Least from the drive", "warm"], kinds = [first, ["Nearer the 8-bit file", ""], ["Nearest of the three", ""]];
        return [thisPc(app), el("p", { class: "picks-note" }, "None of the 4- and 5-bit files fits this PC whole: these read the least from the drive, each nearer the 8-bit file than the one before."),
            el("div", { class: "model-picks" }, chain.map((e, i) => tile(kinds[i][0], ["least", "nearer", "nearest"][i], e, kinds[i][1])))];
    }
    return [thisPc(app), el("div", { class: "model-picks" }, tile("Fastest here", "fastest", fastest, "good"), tile("Nearest the 8-bit file", "nearest", nearest, "good"),
        smallest && smallest !== fastest && smallest !== nearest && tile("Smallest that fits", "smallest", smallest, ""))];
}
