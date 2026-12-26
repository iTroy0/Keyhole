// The names keyhole-cli takes a model by (app/cli/plan.mjs, `startOf`): a start's word, a file's name, each without what
// every one of them begins with, a file as it is on the drive; and what it says to one there is not. app/tests/cli.mjs runs it.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { NAMES, namesNano, nanoStart, startFor, startOf } from "../../cli/plan.mjs";
import { STARTS } from "../../models/catalog.mjs";

/** `folder`: an empty folder of its own, `sparse`: app/tests/scratch.mjs. */
export function names(folder, sparse) {
    // No name is two starts', whatever stands between its parts: a file added to the catalog cannot take another's.
    const seen = new Map();
    NAMES.forEach((list, i) => { for (const n of new Set(list.map(x => x.toLowerCase().replace(/[^a-z0-9]/g, "")))) { assert.ok(!seen.has(n), `${n}: ${STARTS[i].word} and ${seen.get(n)}`); seen.set(n, STARTS[i].word); } });
    for (const [i, list] of NAMES.entries()) for (const n of list) assert.equal(startOf(n), STARTS[i], n);
    for (const [name, word] of [["iq4xs", "qwen4-35b-iq4xs"], ["UD-IQ4_XS", "qwen4-35b-iq4xs"], ["IQ4_XS", "qwen4-35b-iq4xs"], ["q5_k_m", "qwen4-35b-q5km"], ["Q8_0", "qwen4-35b-exact"], ["swift", "qwen4-35b-swift"],
        ["Swift-Qwen4-35B-A3B-Q5_K_M", "qwen4-35b-swift-q5km"], ["qwen4-35b", "qwen4-35b"], ["qwen", "qwen"], ["Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "qwen4-35b-iq4xs"]]) assert.equal(startOf(name).word, word, name);
    // NemoChonk-Nano by its own name: the file picked for the PC, and of a serve one that is here.
    const pc = (card, ram) => ({ ram: ram * 2 ** 30, gpu: { bytes: card * 2 ** 30 } }), given = more => ({ settings: {}, env: { KEYHOLE_MODELS: "none/there" }, ...more });
    assert.deepEqual(["nemochonk", "NemoChonk-Nano", "nemochonk-q4kxl", "", undefined].map(namesNano), [true, true, false, false, false]);
    assert.deepEqual([[16, 32], [8, 32], [16, 64]].map(([card, ram]) => nanoStart(given({ pc: pc(card, ram) })).word), ["nemochonk-gsq-iq3xxs", "nemochonk-gsq-iq2xxs", "nemochonk-gsq-iq3xxs"]);
    assert.equal(startFor("nemochonk", given({ pc: pc(16, 32) })).word, "nemochonk-gsq-iq3xxs");
    // Of the files that are here, the one that suits the PC: IQ3_XXS before the 53 GB file on 8 GB, where that one reads twice as much from the drive, and
    // on 6 GB, where it does not load at all; the 53 GB one where RAM holds it. One alone here is taken, whatever this PC.
    const put = word => { const { file } = startOf(word); sparse(folder, Object.fromEntries(file.shards.map(s => [`${file.folder}/${s.name}`, s.size]))); }, among = (card, ram) => startFor("nemochonk", { ...given({ pc: card ? pc(card, ram) : null }), env: { KEYHOLE_MODELS: folder } }).word;
    put("nemochonk-q4kxl");
    assert.deepEqual([among(4, 32), among(0), among(16, 32)], Array(3).fill("nemochonk-q4kxl"));
    put("nemochonk-gsq-iq3xxs");
    assert.deepEqual([[6, 32], [8, 32], [16, 32]].map(([card, ram]) => among(card, ram)), Array(3).fill("nemochonk-gsq-iq3xxs"));
    fs.rmSync(path.join(folder, startOf("nemochonk-gsq-iq3xxs").file.folder), { recursive: true });
    put("nemochonk-gsq-iq2xxs");
    assert.deepEqual([[16, 32], [16, 64]].map(([card, ram]) => among(card, ram)), ["nemochonk-gsq-iq2xxs", "nemochonk-q4kxl"]);
    assert.throws(() => nanoStart(given({ pc: pc(4, 32) })), /no file of NemoChonk-Nano loads on this PC/);
    assert.throws(() => nanoStart(given({ pc: null })), /could not be read/);
    for (const [name, message] of [
        ["nothing", "there is no model nothing: keyhole-cli list names them"], [undefined, "which model? keyhole-cli list names them"],
        ["qwen4-35b-iq4sx", "there is no model qwen4-35b-iq4sx: did you mean qwen4-35b-iq4xs? keyhole-cli list names them"],
        ["q4_k_l", "there is no model q4_k_l: did you mean qwen4-35b-q4km or qwen4-35b-q4kxl? keyhole-cli list names them"],
        ["q5", "there is no model q5: did you mean qwen4-35b-q5km, qwen4-35b-q5kxl or qwen4-35b-unc-q5km? keyhole-cli list names them"],
        ["D:\\models\\my finetune.gguf", "my finetune.gguf is not a file of Keyhole's list: a model file of your own is added in Keyhole's window, with \"Use own model\", and served here by the name it has there"],
        ["/home/me/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf", "a model is given by its name, not by its path: qwen4-35b-q5km, and --models for the folder of the models' files where it is another than the app's"],
    ]) assert.throws(() => startOf(name), { message }, name);
}
