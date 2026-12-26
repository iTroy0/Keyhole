// What NemoChonk-Nano's files take on PCs of many sizes, and which of them the app leads a person to: `node app/tests/nemo-fit.mjs`.
// The experts in VRAM, with a short text and with the context full, and the cards that do not load a file, beside the engine's own reckoning of its loads
// (nemo-fit.json says how it was made); RAM's room beside lines that loads printed; the context, the RAM and the share held by PC, integrated
// graphics among them; and the picks (app/fit/picks.mjs). No engine, no model, no page.
import "./pc32.mjs";
import assert from "node:assert";
import { fit, fits, fitsAt, vramShort } from "../fit.mjs";
import { nearnessOf, picksOf } from "../fit/picks.mjs";
import { FILES } from "../models/catalog.mjs";
import { asideOf } from "../pc.mjs";
import { holdsEvenly } from "../web/figures.js";
import ENGINE from "./nemo-fit.json" with { type: "json" };

const [UD, X3, X2] = ["UD-Q4_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ2_XXS"];
const GIB = 2 ** 30, NAME = "NemoChonk-Nano-95B-A7B-Preview-", ALL = FILES.filter(f => f.kind === "nemo"), of = name => ALL.find(f => f.id === NAME + name);
const pc = (card, ram, more) => ({ ram: ram * GIB, gpu: { bytes: card * GIB, ...more } }), shared = ram => pc(ram * 0.52, ram, { integrated: true });

// 1. The engine's own reckoning. The app never says more experts than a load would hold, and at most 140 fewer (1% of all); a card that the engine
// refuses is said not to load, by the GB it lacks, rounded up; and one that it loads is not, but where it has less than 0.1 GB to spare.
const near = [];
for (const [name, cards] of Object.entries(ENGINE.files)) for (const [card, contexts] of Object.entries(cards)) for (const [ctx, [held, full]] of Object.entries(contexts)) {
    const f = fit(of(name), pc(+card, 32), +ctx), what = `${name}, ${card} GB, ${ctx}: ${held}/${full ?? "short"}, the app ${f.loaded}/${14336 - f.lacks}, short ${f.short}`;
    if (full == null) { assert.ok(f.short >= held && f.short <= held + 1.2 && !f.fits && !f.nearly, what); continue; }
    if (f.short) { near.push(`${name} ${card} ${ctx}`); continue; }
    assert.ok(f.loaded <= held && f.loaded >= held - 140, what);
    assert.ok(14336 - f.lacks <= full && 14336 - f.lacks >= Math.max(0, full - 140), what);
}
assert.deepStrictEqual(near, ["GSQ-RCO-IQ3_S 6 65536"]);

// 2. RAM's room as the loads' lines say it: 21 GB of the 4-bit file and of IQ3_XXS.
assert.deepStrictEqual([holdsEvenly(of("UD-Q4_K_XL").fit, 21e9), holdsEvenly(of("GSQ-RCO-IQ3_XXS").fit, 21e9)], [6267, 9018]);

// 3. By PC: the auto context (in 1,024s), the RAM to lock, and whether it fits, or the share of the experts held at a load (%) and the GB the drive is
// read for once the context is full.
const says = (name, at) => { const f = fit(of(name), at); return [f.context / 1024, f.ram, f.fits || [Math.floor(100 * f.held), f.drive, f.nearly]]; };
const TABLE = [
    [8, 16, [64, 10, [22, 40, false]], [64, 10, [38, 23, false]], [96, 10, [53, 14, false]]],
    [16, 16, [128, 10, [39, 33, false]], [128, 10, [62, 16, false]], [128, 10, [84, 7, false]]],
    [8, 32, [64, 21, [45, 29, false]], [64, 21, [70, 12, false]], [96, 21, [95, 3, true]]],
    [12, 32, [128, 21, [52, 26, false]], [128, 21, [81, 9, false]], [128, 21, [100, 1, true]]],
    [16, 32, [128, 21, [61, 22, false]], [128, 21, [94, 5, true]], [128, 18, true]],
    [24, 32, [128, 21, [78, 14, false]], [128, 19, true], [128, 10, true]],
    [16, 48, [128, 38, [95, 5, true]], [128, 27, true], [128, 18, true]],
    [8, 64, [64, 51, true], [64, 34, true], [96, 26, true]],
    [16, 64, [128, 45, true], [128, 27, true], [128, 18, true]],
    [16, 128, [128, 45, true], [128, 27, true], [128, 18, true]],
];
for (const [card, ram, ...wants] of TABLE) assert.deepStrictEqual(["UD-Q4_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ2_XXS"].map(name => says(name, pc(card, ram))), wants, `${card} GB beside ${ram} GB`);
// Integrated graphics take their memory out of the PC's RAM: what is locked beside it, and that no start asks for more than the PC leaves.
for (const ram of [32, 64, 96, 128]) for (const f of ALL) {
    const at = shared(ram), got = fit(f, at), took = Math.min(at.gpu.bytes, 14336 * f.fit.mean + 1.8e9 + f.fit.fixed + 1.5e9 + got.context * 23296);
    assert.ok(got.more > 0 || got.ram * 1e9 + took <= at.ram - 11 * GIB, `${f.id} on a PC of ${ram} GB: ${got.ram} GB beside ${(took / 1e9).toFixed(1)}`);
}
assert.deepStrictEqual([32, 64, 96].map(ram => ["UD-Q4_K_XL", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ2_XXS"].map(name => { const f = fit(of(name), shared(ram)); return f.more ? `lacks ${f.more}` : f.fits ? `fits, ${f.ram}` : `${f.ram}, ${Math.floor(100 * f.held)}%`; })),
    [["lacks 1", "4, 51%", "4, 69%"], ["20, 99%", "fits, 7", "fits, 3"], ["fits, 7", "fits, 4", "fits, 3"]]);
// RAM that the BIOS set aside for the GPU is none of the PC's as the system counts it, and is not taken from it a second time: a PC of 32 GB with 8 of
// them set aside, whose GPU may use those and half of the other 24, and one of 96 with 32 set aside.
const given = (ram, aside, more) => pc(aside + (ram - aside) / 2, ram - aside, { integrated: true, ...more }), held = at => [UD, X3, X2].map(name => { const f = fit(of(name), at); return f.more ? `lacks ${f.more}` : f.fits ? "fits" : `${Math.floor(100 * f.held)}%`; });
assert.deepStrictEqual([held(given(32, 8)), held(given(32, 8, { aside: 8 * GIB }))], [["lacks 10", "lacks 9", "lacks 8"], ["lacks 2", "lacks 1", "80%"]]);
assert.deepStrictEqual([held(given(96, 32)), held(given(96, 32, { aside: 32 * GIB }))], [["lacks 8", "fits", "fits"], ["fits", "fits", "fits"]]);
assert.deepStrictEqual([["AMD Radeon 890M Graphics", 8], ["AMD Radeon(TM) 780M", 0]].map(([name]) => asideOf(name, [{ name: "AMD Radeon(TM) 890M Graphics", bytes: 8 }])), [8, 0]);
// The longest context that a card loads a file at, said where the one asked for is longer; and none.
assert.deepStrictEqual([[8, "UD-Q4_K_XL"], [8, "GSQ-RCO-IQ2_XXS"], [4, "GSQ-RCO-IQ2_XXS"]].map(([card, name]) => { const f = fit(of(name), pc(card, 32), 262144); return [f.short > 0, f.loadsAt]; }), [[true, 65536], [true, 131072], [true, 0]]);

// 4. The picks: of the files whose speed was measured, by PC. The one to begin with keeps 99% of the full model's score where this PC holds
// such a file; a file being checked, or one that does not load, is never picked; every one picked is said for the PC it is on.
const name = id => id?.slice(NAME.length) ?? null, picked = (at, ctx = 0) => { const p = fits(at, ctx).picks.nemochonk; return { ...p, ...Object.fromEntries(["begin", "fastest", "nearest", "smallest", "nearer"].map(k => [k, name(p[k])])), least: p.least.map(name) }; };
for (const [at, want] of [
    [pc(16, 32), { begin: X3, fastest: X2, nearest: X3, smallest: X2 }], [pc(24, 32), { begin: X3, fastest: X2, nearest: "GSQ-RCO-IQ3_S", smallest: X2 }], [pc(8, 48), { begin: X3, fastest: X2, nearest: "GSQ-RCO-IQ3_S", smallest: X2 }],
    [pc(16, 64), { begin: X3, fastest: X2, nearest: UD, smallest: X2 }], [pc(8, 32), { begin: X2, nearer: X3 }], [pc(12, 32), { begin: X2, fastest: X2, nearest: X2, smallest: X2, nearer: X3 }],
    [pc(16, 16), { begin: X2, least: [X2, "GSQ-RCO-IQ2_S", X3] }], [shared(32), { begin: X2, least: [X2, "GSQ-RCO-IQ2_S", X3] }], [shared(64), { begin: X3, fastest: X2, nearest: UD, smallest: X2 }], [pc(4, 32), {}],
]) assert.deepStrictEqual(picked(at), { begin: null, fastest: null, nearest: null, smallest: null, nearer: null, least: [], keeps: want.begin === X3, ...want }, `${Math.round(at.gpu.bytes / GIB)} GB beside ${Math.round(at.ram / GIB)} GB`);
assert.ok(!ALL.some(f => !f.fit.tps && Object.values(picked(pc(16, 64))).flat().includes(name(f.id))));
// Where the one to begin with keeps less than 99% and no nearer one loads, nothing says that it keeps them.
const alone = picked(pc(10.6, 32), 262144);
assert.deepStrictEqual([alone.begin, alone.nearer, alone.keeps], [X2, null, false]);
// At a context that no file loads at, the one for the auto context is still named; a PC not read has no pick.
assert.deepStrictEqual([picked(pc(8, 32), 262144).begin, name(picked(pc(8, 32), 262144).auto), picked(null).begin], [null, X2, null]);
// Once each has a speed the fastest is told too, and it is not the one to begin with where it keeps less of the score.
const timed = ALL.map(f => ({ ...f, fit: { ...f.fit, tps: f.fit.tps ?? 150 } })), byFile = fits(pc(16, 32)).byFile, p = picksOf(timed, byFile);
assert.deepStrictEqual([name(p.fastest), name(p.begin)], [X2, X3]);
// Every file says in a line which PC it is for, has a nearness, and is reckoned at each context that the Start page offers.
for (const f of ALL) assert.ok(f.says.length > 20 && f.says.length < 70 && nearnessOf(f) >= 90 && f.fit.head.experts === 512, f.id);
assert.strictEqual(fitsAt(pc(8, 32), [262144])[262144][NAME + X2].short, vramShort(of(X2), pc(8, 32), 262144));
// Qwen4-35B-A3B's tags and figures know nothing of all this.
assert.deepStrictEqual([fits(pc(16, 32)).fastest, fits(pc(16, 32)).nearest], ["Qwen4-35B-A3B-UD-IQ4_XS", "Qwen4-35B-A3B-UD-Q5_K_M"]);
console.log("ok: NemoChonk-Nano's files on cards of 6 to 24 GB beside the engine's own reckoning, RAM's room, the context, RAM and share held by PC, integrated graphics, and the picks for each");
