// keyhole-cli's status and stop (app/cli/status.mjs, stop.mjs, app/engine/running.mjs), and a second serve that waits, on a
// copy of the app in a folder of its own, so that it has a rig of its own: what is served and where as it loads and once it
// is loaded, a stop from another terminal, the app's engine and other jobs left alone, a download under way, an engine that
// holds no rig. app/tests/cli.mjs runs it with its kit on such a copy: `run` and `whole` run a command of it.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { FILES } from "../../models/catalog.mjs";

export async function statuses({ home, run, whole, until, lines, port, folder, fake, IQ4 }) {
    const base = path.join(home, "results", "cache"), lock = path.join(base, "rig.lock"), url = `http://127.0.0.1:${port}/v1`;
    const json = async () => { const [code, out, err] = await whole(["status", "--json"]); assert.deepEqual([code, err], [0, ""]); return JSON.parse(out); };
    // Nothing runs: no error, of a stop neither.
    assert.deepEqual(await whole(["status"]), [0, "No engine runs. keyhole-cli serve starts one.\n", ""]);
    assert.deepEqual(await whole(["stop"]), [0, "", "no engine runs\n"]);
    assert.deepEqual(await whole(["stop", "--json"]), [0, '{"event":"done","model":null,"stopped":false,"exit_code":0}\n', ""]);
    // One that loads for as long as the checks of it take, then the same loaded; a second that waits for it, and says so.
    const loaded = path.join(home, "loaded"), first = run(["serve", IQ4, "--ctx", "8192"], { FAKE_DOOR: "1", FAKE_LOAD_FILE: loaded });
    await until(() => fs.existsSync(path.join(base, "rig.engine.json")), "the engine's record");
    let now = await json();
    const { since, ...engine } = now.engine;
    assert.deepEqual([engine, now.job, now.downloads], [{ state: engine.state, model: IQ4, url, port, context: 8192, lan: false, by: "keyhole-cli", pid: first.child.pid }, null, []]);
    assert.ok(["starting", "loading"].includes(engine.state) && Math.abs(Date.now() - new Date(since)) < 20000, JSON.stringify(now));
    const second = run(["serve", IQ4, "--json"]);
    await until(() => lines(second.out).some(e => e.event === "waiting"), "the second's wait");
    assert.match(lines(second.out).at(-1).for, new RegExp(`^an engine \\(since [\\d:]+, process ${first.child.pid}\\)$`));
    // For a person, with how that one is ended.
    const third = run(["serve", IQ4]);
    await until(() => third.err.includes("Ctrl+C"), "the third's wait");
    assert.match(third.err, new RegExp(`\\nwaiting for the rig, held by an engine \\(since [\\d:]+, process ${first.child.pid}\\): this start goes on once that has ended; keyhole-cli stop ends it, Ctrl\\+C ends this wait\n$`));
    third.child.stdin.write("\n");
    assert.equal(await third.ended, 0);
    fs.writeFileSync(loaded, "");
    await until(async () => (await json()).engine.state === "ready", "the first one loaded");
    now = await whole(["status"]);
    assert.match(now[1], new RegExp(`^scripted is served at ${url}, with a context of 8,192 tokens\\.\nkeyhole-cli serve started it at \\d\\d:\\d\\d \\(process ${first.child.pid}\\): keyhole-cli stop ends it\\.\n$`));
    const [refused, , why] = await whole(["tune", IQ4], { KEYHOLE_TEST_BATTERY: "0" });
    assert.ok(refused === 1 && new RegExp(`^the rig is held by an engine \\(since [\\d:]+, process ${first.child.pid}\\): a tune runs with the engine stopped and no other job running; stop it first, then tune\n$`).test(why), why);
    // Stopped from here: that one ends as if by Ctrl+C, and the one that waited goes on; then it too.
    assert.deepEqual([await whole(["stop"]), await first.ended], [[0, "", `${IQ4} is no longer served\n`], 0]);
    await until(() => lines(second.out).some(e => e.event === "ready"), "the second one's turn");
    assert.deepEqual([await whole(["stop", "--json"]), await second.ended, lines(second.out).at(-1).event], [[0, `{"event":"done","model":"${IQ4}","stopped":true,"exit_code":0}\n`, ""], 0, "done"]);
    assert.deepEqual([fs.existsSync(lock), (await json()).engine], [false, null], "a record left behind says nothing");
    // The app's engine (its record, held under this process's line): said as the app's, and not stopped from here. Another
    // job: no engine, but why one would wait. A line that names no process (chat.sh's) with no engine to be asked: the job.
    const held = (what, more) => { fs.mkdirSync(lock, { recursive: true }); const line = `owner, since 10:00:00: ${what}`; fs.writeFileSync(path.join(lock, "who"), line + "\n"); if (more) fs.writeFileSync(path.join(base, "rig.engine.json"), JSON.stringify({ line, ...more })); };
    held(`serve (process ${process.pid})`, { by: "app", pid: process.pid, stop: path.join(base, "x.stop"), since: Date.now() - 86400e3, model: IQ4, port, context: 65536, lan: true });
    now = await whole(["status"]);
    assert.match(now[1], new RegExp(`^${IQ4} is being loaded, to be served at ${url}, with a context of 65,536 tokens\\.\nThe app started it at \\w{3} \\d\\d, \\d\\d:\\d\\d \\(process ${process.pid}\\): it is stopped on the app's Engine page\\.\n$`));
    assert.deepEqual([await whole(["stop"]), fs.existsSync(path.join(base, "x.stop"))], [[1, "", "the engine that runs is the app's: stop it on the app's Engine page, or close Keyhole\n"], false]);
    held(`tune this card (process ${process.pid})`);
    const words = `a tune of this card (since 10:00:00, process ${process.pid})`;
    assert.deepEqual([(await json()).job, (await json()).engine], [{ what: words, pid: process.pid }, null]);
    assert.deepEqual(await whole(["status"]), [0, `No engine runs, but another job of Keyhole's does: ${words}. An engine started now waits for it to end.\n`, ""]);
    assert.deepEqual(await whole(["stop"]), [0, "", `no engine runs, but ${words} does: it is stopped where it was started\n`]);
    held("serve");
    assert.deepEqual(await whole(["stop"]), [1, "", "an engine runs that keyhole-cli serve did not start: stop it where it was started\n"]);
    fs.rmSync(lock, { recursive: true });
    // An engine that holds no rig here (another folder's, one started by hand) is found at the port a start would take; and a
    // download by another of Keyhole's programs, by the lock of its part.
    const loose = spawn(process.execPath, [fake, "serve", `${IQ4}.gguf`, "warm", "--port", String(port), "--ctx", "4096"], { env: { ...process.env, FAKE_LOAD_MS: "0", FAKE_SEEN: "" }, stdio: "ignore", windowsHide: true });
    const flash = FILES.find(f => f.id === "Qwen3.8-Flash-Next-Q8_0"), part = path.join(folder, flash.folder, `${flash.shards[0].name}.part`);
    fs.mkdirSync(path.dirname(part), { recursive: true });
    fs.writeFileSync(part, Buffer.alloc(5000));
    fs.writeFileSync(`${part}.lock`, `${process.pid} x`);
    try {
        await until(async () => (await json()).engine, "the engine that holds no rig");
        now = await json();
        assert.deepEqual([now.engine, now.downloads], [{ state: "ready", model: "scripted", url, port, context: 4096, lan: null, by: null, pid: null, since: null }, [{ name: flash.shards[0].name, item: flash.id, bytes_done: 5000, bytes_total: flash.shards[0].size, pid: process.pid }]]);
        assert.ok((await whole(["status"]))[1].endsWith(`It was started by a script or from another folder of Keyhole, and is stopped there.\n${flash.shards[0].name} is being downloaded: 0.0 GB of 0.0 GB (process ${process.pid}).\n`));
    } finally {
        loose.kill();
        for (const f of [part, `${part}.lock`]) fs.rmSync(f, { force: true });
    }
}
