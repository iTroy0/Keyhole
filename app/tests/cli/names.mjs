// The names keyhole-cli takes a model by (app/cli/plan.mjs, `startOf`): a start's word, a file's name, each without what
// every one of them begins with, a file as it is on the drive; and what it says to one there is not. app/tests/cli.mjs runs it.
import assert from "node:assert/strict";
import { NAMES, startOf } from "../../cli/plan.mjs";
import { STARTS } from "../../models/catalog.mjs";

export function names() {
    // No name is two starts', whatever stands between its parts: a file added to the catalog cannot take another's.
    const seen = new Map();
    NAMES.forEach((list, i) => { for (const n of new Set(list.map(x => x.toLowerCase().replace(/[^a-z0-9]/g, "")))) { assert.ok(!seen.has(n), `${n}: ${STARTS[i].word} and ${seen.get(n)}`); seen.set(n, STARTS[i].word); } });
    for (const [i, list] of NAMES.entries()) for (const n of list) assert.equal(startOf(n), STARTS[i], n);
    for (const [name, word] of [["iq4xs", "qwen4-35b-iq4xs"], ["UD-IQ4_XS", "qwen4-35b-iq4xs"], ["IQ4_XS", "qwen4-35b-iq4xs"], ["q5_k_m", "qwen4-35b-q5km"], ["Q8_0", "qwen4-35b-exact"], ["swift", "qwen4-35b-swift"],
        ["Swift-Qwen4-35B-A3B-Q5_K_M", "qwen4-35b-swift-q5km"], ["qwen4-35b", "qwen4-35b"], ["qwen", "qwen"], ["Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "qwen4-35b-iq4xs"]]) assert.equal(startOf(name).word, word, name);
    for (const [name, message] of [
        ["nothing", "there is no model nothing: keyhole-cli list names them"], [undefined, "which model? keyhole-cli list names them"],
        ["qwen4-35b-iq4sx", "there is no model qwen4-35b-iq4sx: did you mean qwen4-35b-iq4xs? keyhole-cli list names them"],
        ["q4_k_l", "there is no model q4_k_l: did you mean qwen4-35b-q4km or qwen4-35b-q4kxl? keyhole-cli list names them"],
        ["q5", "there is no model q5: did you mean qwen4-35b-q5km, qwen4-35b-q5kxl or qwen4-35b-swift-q5km? keyhole-cli list names them"],
        ["D:\\models\\my finetune.gguf", "my finetune.gguf is not a file of Keyhole's list: a model file of your own is added in Keyhole's window, with \"Use own model\", and served here by the name it has there"],
        ["/home/me/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf", "a model is given by its name, not by its path: qwen4-35b-q5km, and --models for the folder of the models' files where it is another than the app's"],
    ]) assert.throws(() => startOf(name), { message }, name);
}
