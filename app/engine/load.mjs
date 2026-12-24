// What the engine says of its load, read from its log's lines (counts and seconds, as engine/src/qwen4/commands.rs and
// engine/src/store.rs write them). One reading for the app (app.mjs: the start screen's figures and loads.json) and for
// the page's status (host/status.mjs), which shows the load the moment it is there, before any reply.
import fs from "node:fs";
import path from "node:path";

/** The file the app keeps this PC's loads in, beside its settings `settings`; and what it holds: the last load (`loadOf`, with
 *  its time, `when`) of each start's word and context, as { "WORD CONTEXT": load }, by which a start's RAM is reckoned
 *  (fit.mjs, `fitHere`). {} where there is none yet. */
export const loadsFile = settings => path.join(path.dirname(settings), "loads.json");
export const loadsKept = settings => { try { return JSON.parse(fs.readFileSync(loadsFile(settings), "utf8")) ?? {}; } catch { return {}; } };

/** What the drive gave a load, from the line store.rs writes in every load (before "loaded in"), or null. */
export function driveOf(lines) {
    const m = lines.map(line => /^\s*the drive: ([\d.]+) GB read from the model's file of ([\d.]+) GB in ([\d.]+) s of reading: ([\d.]+) GB\/s/.exec(line)).find(Boolean);
    return m ? { gb: +m[1], file: +m[2], seconds: +m[3], rate: +m[4] } : null;
}

/** A load, or null until its line "loaded in" is there: its seconds; the experts it put in VRAM (`vram`) and RAM's room
 *  for experts (`ram`, as many as RAM can hold: those VRAM does not hold, up to that); whether RAM is locked; VRAM used
 *  and the budget, in GB of 1e9 bytes as the engine says them; the context's keys and values (`positions`, `kv16` where
 *  they are in 16 bits); of VRAM's experts, how many stay once the context is full (`stay`, where some leave as it
 *  fills); RAM locked where the engine says it locked less than asked or took long to, or kept less because VRAM holds every
 *  expert (`lockedGb`); and the drive. */
export function loadOf(lines) {
    const find = rule => lines.map(line => rule.exec(line)).find(Boolean);
    const loaded = find(/^loaded in ([\d.]+) s: (\d+) experts in VRAM, room for (\d+) in RAM( \(NOT locked\))?/);
    if (!loaded) return null;
    const vram = find(/^\s*VRAM: ([\d.]+) GB used of a budget of ([\d.]+) GB(?:, keys and values for (\d+) positions( in 16 bits)?)?/);
    const leave = find(/^\s*\d+ of the experts in VRAM are where a full context's keys and values go: .* and (\d+) stay/);
    const locked = find(/^\s*RAM: VRAM holds every expert: ([\d.]+) GB of the /) ?? find(/^\s*RAM: ([\d.]+) GB locked of the [\d.]+ asked for/);
    const drive = driveOf(lines);
    return { seconds: +loaded[1], vram: +loaded[2], ram: +loaded[3], locked: !loaded[4],
        ...(vram && { used: +vram[1], budget: +vram[2], ...(vram[3] && { positions: +vram[3] }), ...(vram[4] && { kv16: true }) }),
        ...(leave && { stay: +leave[1] }), ...(locked && { lockedGb: +locked[1] }), ...(drive && { drive }) };
}
