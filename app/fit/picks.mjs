// The files of NemoChonk-Nano picked for this PC out of the reckoned figures of each (app/fit.mjs, `fits`): the one to begin with, the
// fastest, the nearest the full model and the smallest, of those whose experts VRAM and RAM hold or nearly hold; where they hold none
// so, those that load and read the least from the drive. A file being checked, one whose speed was not measured, or one that does not load here, is never picked.
// Two things order them: `tps`, the tok/s a file wrote on the reference PC over ordinary requests, where the drive was hardly read; and `score`,
// which is its makers' own and was not measured here.

/** A file's nearness to the full model, in percent of its makers' score of it; the file whose experts are the ones the makers released
 *  (`released`) stands for the full model. */
export const nearnessOf = f => (f.fit?.released ? 100 : f.fit?.score ?? 0);
/** The least of that score that the file to begin with keeps, where one here does. */
export const KEEPS = 99;

/** `files`: the model's, from the catalog. `by`: the figures of each by its id. Returns ids, null where there is none: { begin, fastest, nearest,
 *  smallest, nearer, least: [ids], keeps }. `keeps`: whether the one to begin with is held here and keeps `KEEPS`. `least` is empty where a file is held; `fastest` needs a speed of each file it stands above; `nearer`, where
 *  none of those held keeps `KEEPS`, is the one that does and reads the least from the drive. */
export function picksOf(files, by) {
    const size = f => f.shards.reduce((n, s) => n + s.size, 0), first = (list, better) => [...list].sort(better)[0]?.id ?? null;
    const near = (a, b) => nearnessOf(b) - nearnessOf(a), quick = (a, b) => (b.fit.tps ?? 0) - (a.fit.tps ?? 0) || near(a, b);
    const loads = files.filter(f => !f.checking && f.fit.tps && by[f.id]?.fits != null && !(by[f.id].short > 0) && !(by[f.id].more > 0));
    const held = loads.filter(f => by[f.id].fits || by[f.id].nearly);
    if (held.length) {
        const keep = held.filter(f => nearnessOf(f) >= KEEPS), others = keep.length ? [] : loads.filter(f => nearnessOf(f) >= KEEPS);
        return { begin: first(keep.length ? keep : held, keep.length ? quick : near), fastest: held.length > 1 && held.every(f => f.fit.tps) ? first(held, quick) : null,
            nearest: held.length > 1 ? first(held, near) : null, smallest: held.length > 1 ? first(held, (a, b) => size(a) - size(b)) : null, nearer: first(others, (a, b) => by[a.id].drive - by[b.id].drive), least: [], keeps: keep.length > 0 };
    }
    // The least from the drive, then each nearer the full model than those before it: three at most.
    const least = [];
    for (const f of [...loads].sort((a, b) => by[a.id].drive - by[b.id].drive || near(a, b))) if (least.length < 3 && least.every(l => nearnessOf(f) > nearnessOf(l))) least.push(f);
    return { begin: least[0]?.id ?? null, fastest: null, nearest: null, smallest: null, nearer: null, least: least.map(f => f.id), keeps: false };
}
