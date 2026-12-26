// The Models screen's first band where NemoChonk-Nano's tab is shown: its files picked for this PC (app/fit/picks.mjs), as the other
// tabs' band has Qwen4-35B-A3B's (models-picks.js). The file to begin with, then the fastest, the nearest the full model and the
// smallest, a tile a file: one that is two of them says both. Where this PC holds none of them, those that read the least from the drive;
// where none loads, what would.
import { el, number } from "../ui/dom.js";
import { gb, itemOf } from "./files.js";
import { scoreWords, short } from "./models-shared.js";

const SCORES = "The scores are its makers' own tests, not Keyhole's.";
const many = n => ["none", "one", "two", "three"][n];
/** Why no file loads here, and what would: a shorter context, else the VRAM or the RAM that the one that lacks the least lacks; `others`: whether a file of
 *  Qwen4-35B-A3B loads here (it takes the same 8 GB of RAM at least). */
function none(m, by, full, auto, others) {
    const known = m.files.filter(e => !e.checking && by[e.id]?.fits != null), longest = Math.max(0, ...known.map(e => (by[e.id].more > 0 ? 0 : by[e.id].loadsAt ?? 0)));
    if (!known.length) return "";
    if (longest) return `No file of this model loads on this PC's card at a context of ${number(full)}: ${number(longest)} is the longest it has the VRAM for.${auto ? ` At the context that Auto takes on the Start page, ${short(m, auto)} is the one for this PC.` : ""}`;
    const lack = known.map(e => by[e.id]).sort((a, b) => a.short + a.more - b.short - b.more)[0];
    return `No file of this model loads on this PC: the one that needs the least lacks ${[lack.short > 0 && `${lack.short} GB of VRAM`, lack.more > 0 && `${lack.more} GB of RAM`].filter(Boolean).join(" and ")}.${others ? " Qwen4-35B-A3B has files for smaller PCs." : ""}`;
}

/** `m`: the model, `p`: its picks (`app.fits.picks`), `tile(kind, name, entry, tone, says)`: a pick's button (models-picks.js), `fitWords`: a fit in
 *  a few words. Gives the band's parts under this PC's line. */
export function nanoPicks(app, m, p, tile, fitWords) {
    const by = app.fits?.byFile ?? {}, entryOf = id => m.files.find(e => e.id === id);
    const says = e => [gb(itemOf(app, e.id)?.size ?? 0), scoreWords(e), fitWords(by[e.id]), itemOf(app, e.id)?.here ? "on this PC" : ""].filter(Boolean).join(" · ");
    if (p.least.length) {
        const kinds = ["Least from the drive", "Nearer the full model", "Nearest of the three"], n = p.least.length;
        return [el("p", { class: "picks-note" }, `No file of this model fits this PC whole. ${n > 1 ? `These ${many(n)} read` : "This one reads"} the least from the drive${n > 1 ? ", each nearer the full model than the one before" : ""}. ${SCORES}`),
            el("div", { class: "model-picks" }, p.least.map((id, i) => tile(kinds[i], ["least", "nearer", "nearest"][i], entryOf(id), i ? "" : "warm", says(entryOf(id)))))];
    }
    if (!p.begin) { const why = none(m, by, Object.values(by).find(f => f?.atOnce)?.full ?? 0, p.auto, Object.entries(by).some(([id, f]) => id.startsWith("Qwen4-35B-A3B-") && f?.fits != null && !(f.more > 0))); return why ? [el("p", { class: "picks-note", "data-name": "picks-none" }, why)] : []; }
    const roles = [["begin", "Best for this PC", "good"], ["fastest", "Fastest here", "good"], ["nearest", "Nearest the full model", "good"], ["smallest", "Smallest", ""], ["nearer", "Nearer the full model, slower", "warm"]].filter(([key]) => p[key]);
    const ids = [...new Set(roles.map(([key]) => p[key]))];
    return [el("div", { class: "model-picks" }, ids.map(id => {
        const mine = roles.filter(([key]) => p[key] === id);
        return tile(mine.map(([, words], i) => (i ? words.replace(/^./, c => c.toLowerCase()) : words)).join(", "), mine[0][0], entryOf(id), mine[0][2], says(entryOf(id)));
    })), el("p", { class: "picks-note" }, `${short(m, p.begin)}: ${p.keeps ? "the fastest here that keeps 99% of the full model's score" : "this PC's memory holds its experts, or nearly"}. ${SCORES}`)];
}
