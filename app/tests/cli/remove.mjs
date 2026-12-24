// keyhole-cli's remove (app/cli/remove.mjs): what goes with a file and what stays for the others here, a part that is one
// file under two names, what the drive gets back; the question's answers, none without a terminal, and its refusals.
// app/tests/cli.mjs runs it with its kit, on a copy of the app with a rig and a models' folder of its own.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { startOf } from "../../cli/plan.mjs";
import { leaves } from "../../cli/remove.mjs";
import { FILES, ITEMS } from "../../models/catalog.mjs";

export async function removals({ home, whole, folder, sparse, lines, IQ4 }) {
    const item = id => ITEMS.find(i => i.id === id);
    const at = (i, k = 0) => path.join(folder, i.folder, i.shards[k].name), here = i => sparse(folder, Object.fromEntries(i.shards.map(s => [`${i.folder}/${s.name}`, s.size]))), whats = l => l.files.map(f => f.what);
    const iq4 = item(IQ4), swift = startOf("swift").file, q5 = startOf("q5km").file, extras = ["mtp-Qwen4-35B-A3B-Q8_0", "mtp-Qwen4-35B-A3B-Q4_0", "mmproj-F16"].map(item), bytes = i => i.shards.reduce((n, s) => n + s.size, 0);
    // The one file here takes its extras with it; another file of the family here, or a model of one's own that may use them,
    // keeps them; Flash-Next's are its own.
    [iq4, ...extras].forEach(here);
    let l = leaves(iq4, folder);
    assert.deepEqual([l.items.map(i => i.id), whats(l), l.freed, l.stays, l.by], [[IQ4, ...extras.map(x => x.id)], ["", "", ...extras.map(x => x.what)], [iq4, ...extras].reduce((n, i) => n + bytes(i), 0), [], []]);
    assert.deepEqual([leaves(iq4, folder, [{ name: "mine", family: "Qwen4-35B-A3B" }]).stays.length, leaves(iq4, folder, [{ name: "mine", family: "Qwen3.8-Flash-Next" }]).stays.length], [3, 0]);
    // Swift's second part is this file's under another name: it stays there, and frees nothing; a part of a download is
    // the file's own and goes with it; that file, though here in part alone, keeps the extras.
    fs.mkdirSync(path.dirname(at(swift, 1)), { recursive: true });
    fs.linkSync(at(iq4, 1), at(swift, 1));
    fs.writeFileSync(`${at(swift)}.part`, Buffer.alloc(3000));
    l = leaves(iq4, folder);
    assert.deepEqual([whats(l), l.files.map(f => f.with), l.freed, l.stays, l.by], [["", ""], [[], [swift.id]], iq4.shards[0].size, extras.map(x => x.what), [swift.id]]);
    assert.deepEqual([leaves(swift, folder).files.map(f => [f.name, f.size, f.with]), leaves(swift, folder).freed], [[[`${swift.shards[0].name}.part`, 3000, []], [swift.shards[1].name, swift.shards[1].size, [IQ4]]], 3000]);

    // The command: asked about, and nothing goes but by a yes; without a terminal --yes says it.
    const all = () => FILES.concat(extras).flatMap(i => i.shards.map((s, k) => at(i, k))).filter(f => fs.existsSync(f)).length, before = all();
    let [code, out, err] = await whole(["remove", "iq4xs"], { ANSWER: "n" });
    assert.deepEqual([code, out, err.split("\n")], [1, "", [`This deletes 2 files in ${folder} and frees 20.5 GB:`, `  ${iq4.shards[0].name}   20.5 GB`, `  ${iq4.shards[1].name}   11.5 GB  the same file as ${swift.id}'s, which keeps it`,
        `The drafting head, the drafting head's 4-bit copy and the vision file stay, which ${swift.id} may use.`, "nothing was deleted", ""]]);
    const unasked = "nothing was deleted: this asks first, and there is no terminal to ask on; --yes deletes without the question";
    [code, out, err] = await whole(["remove", "iq4xs"]);
    assert.ok(code === 1 && err.endsWith(`${unasked}\n`), err);
    [code, out, err] = await whole(["remove", "iq4xs", "--json"]);
    assert.deepEqual([code, lines(out), err, all()], [1, [{ event: "error", message: unasked, stopped: false, exit_code: 1 }], `${unasked}\n`, before]);
    // Refused while an engine runs, while a part of it is being downloaded, and of a file that is not here.
    const lock = path.join(home, "results", "cache", "rig.lock"), part = `${at(iq4)}.part.lock`;
    fs.mkdirSync(lock, { recursive: true });
    fs.writeFileSync(path.join(lock, "who"), `owner, since 10:00:00: serve (process ${process.pid})\n`);
    assert.deepEqual(await whole(["remove", "iq4xs", "--yes"]), [1, "", `an engine (since 10:00:00, process ${process.pid}) runs and may read ${IQ4}: it can be deleted once that has ended (keyhole-cli stop, or the app's Engine page)\n`]);
    fs.rmSync(lock, { recursive: true });
    fs.writeFileSync(part, `${process.pid} x`);
    assert.deepEqual(await whole(["remove", "iq4xs", "--yes"]), [1, "", `${iq4.shards[0].name} is being downloaded (process ${process.pid}): stop that first\n`]);
    fs.rmSync(part);
    assert.deepEqual(await whole(["remove", "q5km", "--yes"]), [1, "", `${q5.id} is not in ${folder}, so there is nothing to delete: ${IQ4} and ${swift.id} are there\n`]);
    assert.equal(all(), before);
    // Yes, by an answer and by the flag: the file goes, its twin's part stays; then the last one, with the extras.
    [code, , err] = await whole(["remove", "iq4xs"], { ANSWER: "Yes" });
    assert.deepEqual([code, err.trim().split("\n").at(-1), all(), fs.existsSync(at(swift, 1)), fs.existsSync(at(extras[0]))], [0, `${IQ4} is deleted: 20.5 GB freed`, before - 2, true, true]);
    [code, out, err] = await whole(["remove", "swift", "--yes", "--json"]);
    const gone = [`${at(swift)}.part`, at(swift, 1), ...extras.map(x => at(x))];
    assert.deepEqual([code, lines(out), err, all()], [0, [{ event: "done", model: swift.id, folder, removed: gone, freed: 3000 + swift.shards[1].size + extras.reduce((n, x) => n + bytes(x), 0), exit_code: 0 }], "", 0]);
}
