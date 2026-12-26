// keyhole-cli's list as a table (app/cli/list.mjs, `table`), in a pipe and on terminals of several widths, and what is said
// of a file that is not wholly here (app/cli/plan.mjs, `missing`, `notThere`). app/tests/cli.mjs runs it, with `folder`, an
// empty folder of its own, and `sparse` (app/tests/scratch.mjs).
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { models, table } from "../../cli/list.mjs";
import { choices, missing, notThere, startOf } from "../../cli/plan.mjs";
import { FILES } from "../../models/catalog.mjs";
import { store } from "../../settings.mjs";

/** The files the list has: the catalog's without one that is still being checked on the engine, which nobody can start. */
export const LISTED = FILES.filter(f => !f.checking);

export function lists(folder, sparse) {
    const settings = { ...store(path.join(folder, "none.json")).get(), models: folder }, pc = { ram: 34e9, gpu: { name: "a card", bytes: 16 * 2 ** 30 } }, given = { settings, pc, env: {} };
    const q5 = startOf("q5km").file, name = `${q5.folder}/${q5.shards[0].name}`;
    sparse(folder, { [`${name}.part`]: 13508911408 }); // half of the first of two parts
    const list = models(given), row = id => list.models.find(m => m.name === id);
    assert.deepEqual([row(q5.id).installed, row(q5.id).bytes_here, row("Qwen4-35B-A3B-Q8_0").bytes_here], [false, 13508911408, 0]);
    // In a pipe: a heading, a row a file in the catalog's order, the folder; the first columns as they always were.
    const lines = table(list).split("\n");
    assert.deepEqual([lines.length, lines.at(-1)], [LISTED.length + 2, `The models' folder: ${folder}`]);
    assert.ok(lines[0].startsWith("NAME ") && /^Qwen4-35B-A3B-UD-Q5_K_M +42\.4 GB  31%   yes   qwen4-35b-q5km +experts Q5_K and Q6_K, the rest Q8_0 and Q6_K$/.test(lines.find(l => l.startsWith(q5.id))), lines.find(l => l.startsWith(q5.id)));
    assert.ok(lines.find(l => l.startsWith("Qwen4-35B-A3B-Q8_0 ")).endsWith("every matrix Q8_0; qwen4-35b starts it never waiting"));
    // On a terminal: no row wider than it, the names whole where they have the room, else the short ones in their place.
    for (const columns of [72, 80, 100, 120, 200]) {
        const shown = table(list, columns, "a-word").split("\n"), rows = shown.slice(0, LISTED.length + 1), whole = columns >= 100;
        assert.ok(rows.every(l => l.length < columns), `${columns}: ${rows.find(l => l.length >= columns)}`);
        assert.deepEqual([rows[0].startsWith("NAME "), rows[1].split(" ")[0]], [whole, whole ? "Qwen4-35B-A3B-UD-IQ4_XS" : "qwen4-35b-iq4xs"], String(columns));
        assert.ok(shown.join(" ").includes("FITS: this PC's VRAM and RAM hold all of its experts.") && shown.includes("keyhole-cli pull a-word brings the one to begin with."), shown.join("\n"));
    }
    // A file of NemoChonk-Nano that does not load here is not said to run slower: it is too big, with what is missing or the longest context it loads at;
    // where all of them load, nothing is said of it.
    const small = (bytes, ram = 34e9, context = 0) => models({ settings: { ...settings, context }, pc: { ram, gpu: { name: "a card", bytes: bytes * 2 ** 30 } }, env: {} }), nano = (of, name) => of.models.find(m => m.name === `NemoChonk-Nano-95B-A7B-Preview-${name}`);
    assert.deepEqual([nano(small(4), "GSQ-RCO-IQ2_XXS").why, nano(small(8, 34e9, 131072), "UD-Q4_K_XL").why, nano(small(8, 8e9), "GSQ-RCO-IQ3_XXS").why], ["NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS does not load on this PC: it lacks 1 GB of VRAM",
        "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL does not load on this PC's card at a context of 131,072: 65,536 is the longest it has the VRAM for", "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS does not load on this PC: it lacks 3 GB of RAM"]);
    assert.ok(!list.models.some(m => "loads" in m || "why" in m) && !small(4).models.some(m => m.name.startsWith("Qwen") && "loads" in m));
    assert.deepEqual([small(4), list].map(l => [/IQ2_XXS +28\.1 GB +no +too big /.test(table(l)), /too big for it does not load/.test(table(l, 200).replaceAll("\n", " "))]), [[true, true], [false, false]]);
    // A file not here, one here in part, a folder that is not there: named for this command, or the app's.
    const says = (of, file = q5) => missing(of, file, choices(startOf(file.id), of).vars.KEYHOLE_MODELS).message, gone = path.join(folder, "gone");
    assert.equal(says(given, startOf("iq4xs").file), `Qwen4-35B-A3B-UD-IQ4_XS is not in ${folder}: keyhole-cli pull Qwen4-35B-A3B-UD-IQ4_XS brings it`);
    assert.equal(says(given), `only 13.5 GB of ${q5.id}'s 42.4 GB are in ${folder}: keyhole-cli pull ${q5.id} brings the rest`);
    assert.equal(says({ ...given, flags: { KEYHOLE_MODELS: gone } }), `there is no folder ${gone}, which --models names`);
    assert.equal(says({ ...given, env: { KEYHOLE_MODELS: gone } }), `there is no folder ${gone}, which KEYHOLE_MODELS names`);
    assert.equal(says({ ...given, settings: { ...settings, models: gone }, absent: [{ key: "models", path: gone }] }), `${gone}, the models' folder of the app's settings, is not there: plug in its drive, or name another with --models`);
    assert.equal(notThere(given, folder), "");
    // Its files whole, but one folder too high, or its own folder named for the models': where they are and what to do.
    const flat = path.join(folder, "flat"), own = path.join(flat, q5.folder);
    for (const dir of [flat, own]) sparse(dir, Object.fromEntries(q5.shards.map(s => [s.name, s.size])));
    assert.equal(says({ ...given, flags: { KEYHOLE_MODELS: own } }), `${q5.id} is in ${own}, but the models' folder is the one above it, where each model has a folder of its own: --models "${flat}"`);
    fs.rmSync(own, { recursive: true });
    assert.equal(says({ ...given, flags: { KEYHOLE_MODELS: flat } }), `${q5.id} lies in ${flat} itself, where Keyhole does not look for it: move its files into ${own}`);
    fs.rmSync(path.join(folder, q5.folder), { recursive: true });
}
