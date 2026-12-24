// `keyhole-cli stop` (app/cli.mjs): the engine that `keyhole-cli serve` runs, in another terminal or for another program,
// asked to end as Ctrl+C there asks it: through its stop file (engine/running.mjs has where), so that it leaves its GPU
// nothing to wait on.
import fs from "node:fs";
import { KEYHOLE } from "../common.mjs";
import { says } from "../engine/rig.mjs";
import { running } from "../engine/running.mjs";
import { say } from "../terminal.mjs";

const WAIT = 40000; // the ms an engine has to end: one that keeps chats on the drive writes the last of them first, in up to 25 s

/** Stops the engine that keyhole-cli serves and waits for its end; gives the exit status, 0 too where none runs. The app's
 *  engine is the app's to stop, which holds a conversation on it. */
export async function stop(name, given, { json = false, wait = WAIT } = {}) {
    const done = (stopped, words, model = null) => { if (json) console.log(JSON.stringify({ event: "done", model, stopped, exit_code: 0 })); else say(words); return 0; };
    const { line, engine } = await running(KEYHOLE);
    if (!engine && !/: (serve|chat)( \(|$)/.test(line)) return done(false, line ? `no engine runs, but ${says(line)} does: it is stopped where it was started` : "no engine runs");
    if (engine?.by !== "keyhole-cli") throw new Error(engine ? "the engine that runs is the app's: stop it on the app's Engine page, or close Keyhole" : "an engine runs that keyhole-cli serve did not start: stop it where it was started");
    fs.writeFileSync(engine.stop, "");
    for (const by = Date.now() + wait; Date.now() < by; await new Promise(resolve => setTimeout(resolve, 100))) {
        const now = await running(KEYHOLE);
        if (now.engine?.pid === engine.pid || now.line === line) continue;
        fs.rmSync(engine.stop, { force: true }); // where the engine had ended by itself in that very moment, nobody took it
        return done(true, `${engine.model} is no longer served`, engine.model);
    }
    throw new Error(`the engine (process ${engine.pid}) did not end within ${wait / 1000} s of being asked: end it with Ctrl+C in its terminal`);
}
