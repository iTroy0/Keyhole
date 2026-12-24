// keyhole-cli's tune (app/cli/tune.mjs, app/tune/command.mjs): the start's file and flags at a context of 32,768 unless
// --ctx says another, no vision file; with --json the engine's lines passed through as they are, without it short lines on
// standard error; a report to share with --share; --check and --forget; a stop that changes nothing; refused while an engine
// answers, on the battery, and where the file is not one a tune covers; without a name, the app's own start. A serve passes
// the engine's tune line through as it is. app/tests/cli.mjs runs it with its kit, on a copy of the app.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { KEYHOLE } from "../../common.mjs";
import { began, holder } from "../../engine/rig.mjs";
import { PLUG_IN } from "../../tune/power.mjs";

export async function tunes({ run, whole, until, lines, phases, port, folder, top, data, seen, IQ4 }) {
    const answers = () => fetch(`http://127.0.0.1:${port}/v1/models`, { signal: AbortSignal.timeout(500) }).then(res => res.ok, () => false), sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
    const file = path.join(top, "tune.json"), T = { FAKE_TUNE: file, FAKE_TUNE_MS: "300", KEYHOLE_TEST_BATTERY: "0", KEYHOLE_RIG_HELD: "1" }, tuneKept = () => JSON.parse(fs.readFileSync(file, "utf8"));
    const lastSeen = () => JSON.parse(fs.readFileSync(seen, "utf8").trim().split("\n").at(-1));
    fs.writeFileSync(file, JSON.stringify({ untuned: "none", driver: "D2" }));
    for (const args of [["tune", IQ4, "--check", "--forget"], ["tune", IQ4, "--share", "--json"], ["tune", IQ4, "--forget", "--share"], ["serve", IQ4, "--check"], ["list", "--share"], ["tune", IQ4, "x"]])
        assert.deepEqual((await whole(args, T)).slice(0, 2), [2, ""], args.join(" "));
    let [code, out, err] = await whole(["tune", IQ4, "--json"], T), events = lines(out);
    assert.deepEqual([code, phases(events), err], [0, ["start", "searching", "deciding", "verdict", "done"], ""]);
    assert.equal(out, events.map(e => JSON.stringify(e) + "\n").join(""), "the engine's lines, as they are");
    assert.deepEqual([events[0].card.name, events[0].card.driver, events.at(-2).state, tuneKept().entry.state], ["AMD Radeon RX 7900 GRE", "D2", "tuned", "tuned"]);
    let asked = lastSeen(), arg = name => asked.tune[asked.tune.indexOf(name) + 1];
    assert.deepEqual([asked.tune[0], asked.tune[1], arg("--ctx"), asked.tune.at(-1), asked.tune.includes("--vision"), asked.env.KEYHOLE_SAMPLING, asked.env.KEYHOLE_HEAD_SEEN, !!asked.env.KEYHOLE_STOP],
        [path.join(folder, "Qwen4-35B-A3B-UD-GGUF", `${IQ4}-00001-of-00002.gguf`), "--warm", "32768", "--json", false, "model", "0", true]);
    assert.ok(fs.existsSync(path.resolve(KEYHOLE, arg("--warm"))), arg("--warm"));
    // Without --json: the start's sentence, the progress, the verdict's sentence, on standard error; --ctx as asked.
    [code, out, err] = await whole(["tune", IQ4, "--ctx", "8192"], { ...T, FAKE_TUNE_VERDICT: "checked" });
    asked = lastSeen();
    assert.deepEqual([code, out, arg("--ctx")], [0, "", "8192"]);
    assert.ok(err.startsWith(`tune: ${IQ4} (AMD Radeon RX 7900 GRE, driver D2) searches this card's kernel shapes`) && err.includes("tune: searching: kernel 0 of 106\n")
        && err.includes("tune: deciding: tokens 0 of 14,070\n") && err.endsWith("tune: the defaults are best here: writing -0.1% (noise 0.3%), reading -1.4% (noise 0.4%) of the GPU's time saved\n"), err);
    // --share: the report and its link, after the tune; no path and no name of the person's.
    [code, out, err] = await whole(["tune", IQ4, "--share"], T);
    const link = out.trim().split("\n").at(-1), form = new URL(link);
    assert.ok(code === 0 && out.startsWith(`# Tune result: AMD Radeon RX 7900 GRE, IQ4_XS, Keyhole `) && out.includes("| Writing | **+3.10%** | 0.29% | 134 | yes | yes |"), out);
    assert.deepEqual([form.origin + form.pathname, form.searchParams.get("template"), form.searchParams.get("body").includes("`keyhole-cli tune`")], ["https://github.com/iTroy0/Keyhole/issues/new", "results/tune.md", true]);
    for (const own of [os.homedir(), os.userInfo().username, top]) assert.ok(!out.slice(0, out.indexOf(link)).includes(own) && !decodeURIComponent(link).includes(own), own);
    // The verdict by intervals: a part undecided keeps its defaults while the other is kept, after the session went on (a
    // total that grew); the report says each part's decision and the rounds more. Could not tell: the engine's sentence as
    // it is, nothing written.
    [code, out] = await whole(["tune", IQ4, "--share"], { ...T, FAKE_TUNE_VERDICT: "tuned-one", FAKE_TUNE_GROW: "1" });
    assert.ok(code === 0 && out.includes("| Reading | **+0.60%** | 0.43% | 18 | no | no |") && out.includes("| Writing | **+3.10%** | 0.29% | 134 | yes | yes |")
        && out.includes("; the session went on for 1 round more, a part being undecided") && out.includes("reading could not be told from 2% and keeps its defaults") && out.includes('"extensions":1'), out);
    const beforeNone = fs.readFileSync(file, "utf8");
    [code, out, err] = await whole(["tune", IQ4], { ...T, FAKE_TUNE_VERDICT: "none" });
    assert.ok(code === 0 && err.endsWith("tune: could not tell: writing -0.1% \u00b1 5.2%, reading -1.4% \u00b1 6.1% of the GPU's time saved: the interval spans 2%; nothing changed. Other programs at work make it wider: close them and tune again\n"), err);
    assert.equal(fs.readFileSync(file, "utf8"), beforeNone);
    // Judged twice (one part lost, another gained): a step more, its lines marked, one verdict with the first judging in it;
    // without --json its progress in words of its own.
    [code, out] = await whole(["tune", IQ4, "--json"], { ...T, FAKE_TUNE_VERDICT: "again" });
    events = lines(out);
    const deciding = events.filter(e => e.event === "deciding");
    assert.deepEqual([code, phases(events), [...new Set(deciding.map(e => `${e.step} of ${e.steps}${e.again ? ", again" : ""}`))], deciding.filter(e => e.done === 0).length, events.at(-2).first.reads.kept],
        [0, ["start", "searching", "deciding", "verdict", "done"], ["2 of 2", "3 of 3, again"], 2, true]);
    [code, out, err] = await whole(["tune", IQ4], { ...T, FAKE_TUNE_VERDICT: "again" });
    assert.ok(code === 0 && err.includes("tune: deciding: tokens 0 of 14,070\n") && err.includes("tune: deciding once more: tokens 0 of 14,070\n") && err.includes("tune: kept: the shapes of reading alone, judged again: "), err);
    // --check judges the saved tune again: one step, no search; --forget takes it out; a check then has nothing to judge.
    [code, out] = await whole(["tune", IQ4, "--check", "--json"], T);
    events = lines(out);
    assert.deepEqual([code, phases(events), events[0].mode, events[0].steps, events.at(-2).searched, lastSeen().tune.includes("--check")], [0, ["start", "deciding", "verdict", "done"], "check", 1, null, true]);
    [code, out, err] = await whole(["tune", IQ4, "--forget"], T);
    assert.deepEqual([code, out, err, tuneKept().entry, lastSeen().tune.slice(1)], [0, "", `tune: this card's tune of ${IQ4} is forgotten: the defaults run\n`, null, ["--forget", "--json"]]);
    [code, out, err] = await whole(["tune", IQ4, "--check", "--json"], T);
    assert.deepEqual([code, lines(out).map(e => e.event), err], [1, ["error"], "this card has no tune of this model to check: keyhole-cli tune makes one\n"]);
    // Stopped (Ctrl+C) in its search: the tune ends as the engine's does, an error that says so, the tune file as it was.
    const before = fs.readFileSync(file, "utf8");
    let r = run(["tune", IQ4, "--json"], { ...T, FAKE_TUNE_MS: "20000" });
    await until(() => lines(r.out).some(e => e.event === "searching"), "the tune's search");
    r.child.stdin.write("\n");
    assert.equal(await r.ended, 1);
    assert.deepEqual([lines(r.out).at(-1), r.err, fs.readFileSync(file, "utf8")], [{ event: "error", message: "stopped during the search: nothing changed", stopped: true, exit_code: 1 }, "stopped during the search: nothing changed\n", before]);
    // Ctrl+C twice: the tune, whose engine takes its time to end, is ended at once.
    r = run(["tune", IQ4], { ...T, FAKE_TUNE_MS: "30000" });
    await until(() => r.err.includes("searching"), "the tune's search again");
    r.child.stdin.write("\n");
    await sleep(100);
    r.child.stdin.write("\n");
    assert.equal(await r.ended, 130);
    // Refused: on the battery, and while an engine answers on the app's port (the tune would time the GPU under it).
    assert.deepEqual(await whole(["tune", IQ4], { ...T, KEYHOLE_TEST_BATTERY: "1" }), [1, "", "this PC runs on its battery: plug it in first, then tune (on the battery the GPU's clocks are not those it runs at plugged in)\n"]);
    r = run(["serve", IQ4], T);
    await until(answers, "the engine's answer before a tune");
    assert.ok(r.out.split(/\r?\n/).includes("tune: this card (AMD Radeon RX 7900 GRE, driver D2) has no tuned kernel shapes for this model; keyhole-cli tune (a few minutes) may make it faster"), r.out);
    assert.deepEqual(await whole(["tune", IQ4], T), [1, "", `an engine answers on port ${port}: a tune runs with the engine stopped; stop it first, then tune\n`]);
    const failed = message => [{ event: "error", message, stopped: false, exit_code: 1 }];
    [code, out] = await whole(["tune", IQ4, "--json"], T);
    assert.deepEqual([code, lines(out)], [1, failed(`an engine answers on port ${port}: a tune runs with the engine stopped; stop it first, then tune`)]);
    r.child.stdin.write("\n");
    assert.equal(await r.ended, 0);
    // Without a name: the file the app would start (its settings' mode); a name the catalog has not is refused.
    const file7 = path.join(data, "settings.json"), was7 = fs.readFileSync(file7, "utf8");
    fs.writeFileSync(file7, JSON.stringify({ ...JSON.parse(was7), mode: "qwen4-35b-iq4xs" }));
    [code, out] = await whole(["tune", "--json"], T);
    assert.deepEqual([code, lines(out)[0].model], [0, IQ4]);
    fs.writeFileSync(file7, was7);
    assert.deepEqual(await whole(["tune", "gpt"], T), [1, "", "there is no model gpt: keyhole-cli list names them\n"]);
    // With --json every failure is a JSON line on standard output as well, the command's own as the engine's: on the
    // battery, a name the catalog has not, a file that is not here, an engine that ends without its error line.
    for (const [args, more, message] of [[["tune", IQ4, "--json"], { KEYHOLE_TEST_BATTERY: "1" }, PLUG_IN], [["tune", "gpt", "--json"], {}, "there is no model gpt: keyhole-cli list names them"],
        [["tune", "qwen4-35b-q5km", "--json"], {}, `Qwen4-35B-A3B-UD-Q5_K_M is not in ${folder}: keyhole-cli pull Qwen4-35B-A3B-UD-Q5_K_M brings it`]]) {
        [code, out, err] = await whole(args, { ...T, ...more });
        assert.deepEqual([code, lines(out), err], [1, failed(message), `${message}\n`], args.join(" "));
    }
    [code, out, err] = await whole(["tune", IQ4, "--json"], { ...T, FAKE_TUNE_CRASH: "1" });
    assert.deepEqual([code, phases(lines(out)), lines(out).at(-1), err], [1, ["start", "searching", "error"], failed("the engine's tune ended with status 3 without saying why")[0], "the engine's tune ended with status 3 without saying why\n"]);
    // The engine's lines pass through as they are, a blank one and one that is not JSON among them, and a last line
    // without its newline; a total that grows comes as it is.
    [code, out] = await whole(["tune", IQ4, "--json"], { ...T, FAKE_TUNE_RAW: "1", FAKE_TUNE_GROW: "1" });
    const rawLines = out.split("\n");
    assert.deepEqual([code, rawLines.includes(""), rawLines.includes("not a JSON line"), JSON.parse(rawLines.at(-2)).event, rawLines.at(-1)], [0, true, true, "done", ""]);
    assert.deepEqual([...new Set(rawLines.filter(l => l.startsWith("{")).map(l => JSON.parse(l)).filter(e => e.event === "deciding").map(e => e.total))], [14070, 20000]);
    // The stop files of commands that ended hard are swept at a tune's start; a live process's stays.
    const stops = data, deadStop = path.join(stops, `tune-${spawnSync(process.execPath, ["-e", ""]).pid}-1.stop`), liveStop = path.join(stops, `tune-${process.pid}-7.stop`);
    for (const f of [deadStop, liveStop]) fs.writeFileSync(f, "");
    assert.equal((await whole(["tune", IQ4], { ...T, FAKE_TUNE_VERDICT: "checked" }))[0], 0);
    assert.deepEqual([fs.existsSync(deadStop), fs.existsSync(liveStop)], [false, true]);
    fs.rmSync(liveStop);
    // Who holds the rig, without waiting (engine/rig.mjs, `holder`), which the tune is refused by: nobody, a holder that
    // runs (said without when its process began), and none where its process has ended.
    const rigRoot = path.join(top, "rig-root"), lock = path.join(rigRoot, "results", "cache", "rig.lock");
    assert.equal(await holder(rigRoot), "");
    fs.mkdirSync(lock, { recursive: true });
    fs.writeFileSync(path.join(lock, "who"), `owner, since 10:00:00: serve (process ${process.pid}, began ${await began(process.pid)})\n`);
    assert.equal(await holder(rigRoot), `owner, since 10:00:00: serve (process ${process.pid})`);
    const ended = spawnSync(process.execPath, ["-e", ""]).pid;
    fs.writeFileSync(path.join(lock, "who"), `owner, since 10:00:00: serve (process ${ended})\n`);
    assert.equal(await holder(rigRoot), "");
}
