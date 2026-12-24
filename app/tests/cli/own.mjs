// The files of one's own that the app has by a name ("Use own model") in keyhole-cli: their part of the list and of the Tab
// key, a serve of one and a tune of it, planned as the app plans its start, what the engine's check of its files refuses,
// the names, and a pull and a remove, which are not for them. app/tests/cli.mjs runs it with its kit, on a copy of the app.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { startFor, startOf } from "../../cli/plan.mjs";
import { plan, served } from "../../engine/modes.mjs";
import { FILES } from "../../models/catalog.mjs";
import { launch, store } from "../../settings.mjs";

export async function owns({ home, run, whole, until, lines, top, data, seen, port, folder }) {
    // As the scripted engine reads them (app/tests/fake.mjs, `inspect`): one with its table apart, one without a table.
    const files = path.join(top, "own files"), put = (name, text) => { const file = path.join(files, name); fs.writeFileSync(file, text); return file; };
    fs.mkdirSync(files);
    const table = put("Table.gguf", "table"), eyes = put("mmproj.gguf", "eyes"), head = put("mtp-Mine.gguf", "head"), gone = path.join(files, "gone.gguf"), Q5 = "Qwen4-35B-A3B-UD-Q5_K_M";
    const of = (id, name, model, more) => ({ id, name, model, ple: "", mtp: "default", mtpFile: "", vision: "", family: "", ...more });
    const fable = of("fable", "Fable-5", put("Fable-Q4_K_M.gguf", "no-table"), { ple: table, mtp: "custom", mtpFile: head, vision: eyes }), flash = of("flash", "Flash-Tune", put("Flash.gguf", "flash"), { family: "Qwen3.8-Flash-Next" });
    const own = [fable, of("bare", "Bare", put("Bare.gguf", "no-table")), of("gone", "Gone", gone), flash, of("same", Q5, put(`${Q5}.gguf`, "whole"), { family: "Qwen4-35B-A3B" })];
    const file = path.join(data, "settings.json"), set = more => fs.writeFileSync(file, JSON.stringify({ ...JSON.parse(fs.readFileSync(file, "utf8")), ...more }));
    set({ own, context: 262144 });

    // 1. The list: they are apart from the catalog's, each with what a serve of it takes; in the table a line each, below it.
    let [code, out, err] = await whole(["list", "--json"]);
    const list = JSON.parse(out), row = (p, installed, family, max, ram_gb) => ({ name: p.name, family, path: p.model, installed, context: max, context_max: max, ram_gb });
    assert.deepEqual([code, list.models.map(m => m.name)], [0, FILES.map(f => f.id)]);
    assert.deepEqual(list.own, [row(fable, true, null, 262144, null), row(own[1], true, null, 262144, null), row(own[2], false, null, 262144, null), row(flash, true, "Qwen3.8-Flash-Next", 131072, 24), row(own[4], true, "Qwen4-35B-A3B", 262144, 16)]);
    [code, out] = await whole(["list"]);
    const said = out.trimEnd().split("\n"), at = said.indexOf(`The models' folder: ${folder}`);
    assert.deepEqual([at, said.slice(at + 1, at + 3), said[at + 5]], [FILES.length + 1, ["", "Your own files, by their names in Keyhole's window (\"Use own model\"), which serve and tune take:"], `${"Gone".padEnd(Q5.length)}  ${gone} (not there now)`]);
    [code, out] = await whole(["__complete", "1", "serve", "F"]);
    assert.equal(out, "Fable-5\ta file of your own\nFlash-Tune\ta file of your own\n");
    assert.ok(!(await whole(["__complete", "1", "pull", "F"]))[1]);

    // 2. A serve by its name: the app's start of it (app/app.mjs, `beginning`), flag for flag, with the family that the
    // engine's check found; what it is, to a program; its own drafting head's file gone, it goes on without and says so.
    const start = async (args, more) => {
        const r = run(["serve", ...args, "--json"], more);
        await until(() => lines(r.out).some(e => e.event === "ready") || r.child.exitCode !== null, `the serve of ${args}`);
        r.child.stdin.write("\n");
        assert.equal(await r.ended, 0, r.err);
        return { ...JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)), said: lines(r.out), err: r.err };
    };
    const given = launch(store(file).get(), "own"), vars = { ...given.env, KEYHOLE_CTX: "262144" }, made = plan({ own: { ...fable, family: "Qwen4-35B-A3B" } }, vars, home, given.flags);
    let ran = await start(["fable-5"]);
    assert.deepEqual(ran.args, served(made.args, vars, port, made.family));
    for (const [name, value] of Object.entries({ ...vars, ...made.env })) assert.equal(ran.env[name], value, name);
    const { version, url, lan, ...first } = ran.said[0];
    assert.deepEqual(first, { event: "start", model: "Fable-5", mode: "own", port, context: 262144, ram_gb: 16, without: [] });
    fs.rmSync(head);
    ran = await start(["Fable-5", "--ctx", "64k", "--ram-gb", "9"]);
    assert.deepEqual([ran.args.slice(2, 6), ran.args.includes("--no-mtp"), ran.said[0].without], [["--ctx", "65536", "--ram-gb", "9"], true, ["mtp"]]);
    assert.ok(ran.err.includes(`the drafting head is not here, so replies come slower: there is no ${head}\n`), ran.err);
    // Without a name: the one the app's settings have chosen.
    set({ mode: "own", ownId: "flash" });
    ran = await start([]);
    assert.deepEqual([ran.args[0], ran.said[0].model, ran.said[0].context, ran.said[0].ram_gb], [flash.model, "Flash-Tune", 131072, 24]);

    // 3. What the engine's check says no to does not start; nor does a pull or a remove take one of them.
    assert.deepEqual(await whole(["serve", "Bare"]), [1, "", `Bare would not start: ${own[1].model} has no per_layer_token_embd.weight, the model's n-gram (engram, PLE) table: give it with --ple FILE\n`]);
    assert.deepEqual(await whole(["serve", "gone"]), [1, "", `the file of Gone is not there now: ${gone}\n`]);
    assert.deepEqual(await whole(["serve", "Flash-Tune", "--ctx", "262144"]), [1, "", "--ctx 262144: the context of Flash-Tune is a whole number of tokens from 4096 to 131072\n"]);
    const theirs = `Fable-5 is a file of your own (${fable.model}), not one of Keyhole's list: `;
    assert.deepEqual(await whole(["pull", "Fable-5"]), [1, "", `${theirs}there is nothing to download\n`]);
    assert.deepEqual(await whole(["remove", "Fable-5", "--yes"]), [1, "", `${theirs}Keyhole does not delete it, you do; "Use own model" in its window forgets the name\n`]);
    assert.ok(fs.existsSync(fable.model));

    // 4. A tune: the same start at the tune's context, without the served name and the vision file.
    [code, out, err] = await whole(["tune", "Fable-5", "--json"], { FAKE_TUNE: path.join(top, "tune.json"), FAKE_TUNE_MS: "100", KEYHOLE_TEST_BATTERY: "0" });
    assert.deepEqual([code, err, lines(out).at(-1).event], [0, "", "done"]);
    assert.deepEqual(JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1)).tune, [fable.model, "--warm", made.args[1], "--ctx", "32768", "--ram-gb", "16", "--ple", table, "--no-mtp", "--json"]);

    // 5. The names: in any case of letters, as the catalog's; the file's own; a word near one; a path, which is no name. One
    // that is a name of the list's too is the list's file where that is here, else one's own.
    const named = name => startOf(name, own).own?.id, settings = { ...store(file).get(), models: folder };
    assert.deepEqual([named("FABLE_5"), named("flash-tune"), named("Flash-Tune.gguf"), named("iq4xs")], ["fable", "flash", "flash", undefined]);
    assert.throws(() => startOf("Fabel-5", own), { message: "there is no model Fabel-5: did you mean Fable-5? keyhole-cli list names them" });
    for (const typed of [fable.model, fable.model.replaceAll("\\", "/")]) assert.throws(() => startOf(typed, own), { message: "a model is given by its name, not by its path: Fable-5" });
    const whose = (name, own) => { const s = startFor(name, { settings: { ...settings, own }, env: {} }); return s.own?.id ?? s.word; }, twin = { ...own[4], name: "Qwen4-35B-A3B-UD-IQ4_XS" };
    assert.deepEqual([whose(Q5, own), whose("q5km", own), whose(twin.name, [twin])], ["same", "qwen4-35b-q5km", "qwen4-35b-iq4xs"]);
}
