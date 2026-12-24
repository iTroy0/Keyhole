// What keyhole-cli says where the system gives a code (app/cli/words.mjs), and its line of progress on a terminal
// (app/terminal.mjs). No process, no network: app/tests/cli.mjs runs it.
import assert from "node:assert/strict";
import os from "node:os";
import path from "node:path";
import { inWords, isFault, offline, passing } from "../../cli/words.mjs";
import { KEYHOLE, WINDOWS } from "../../common.mjs";
import { fitted, progress, span } from "../../terminal.mjs";

export function words() {
    const of = (code, more = {}) => Object.assign(new Error(`${code}: something`), { code, ...more }), fetched = cause => Object.assign(new TypeError("fetch failed"), { cause });
    const there = path.join(os.tmpdir(), "somewhere else");
    for (const [e, says] of [
        [of("ENOTFOUND", { hostname: "huggingface.co" }), "huggingface.co was not found: is this PC online?"], [fetched(of("ENOTFOUND", { hostname: "api.github.com" })), "api.github.com was not found: is this PC online?"],
        [of("ECONNRESET"), "the connection to HOST was cut"], [of("ETIMEDOUT"), "HOST did not answer in time"],
        [of("SELF_SIGNED_CERT_IN_CHAIN"), "the connection to HOST is not to be trusted (SELF_SIGNED_CERT_IN_CHAIN): an antivirus or a company's proxy answers in its place, or this PC's clock is wrong"],
        [Object.assign(new Error("the server answered 503 for x"), { answered: 503 }), "the server answered 503 for x: it is busy or down for now, so try again later"],
        [of("EACCES", { syscall: "mkdir", path: path.join(there, "x") }), `this user may not write ${path.join(there, "x")}`],
        [of("EACCES", { syscall: "open", path: path.join(KEYHOLE, "results", "x") }), `this user may not write in Keyhole's folder, ${KEYHOLE}, where it keeps its locks and logs: unpack Keyhole into a folder of your own`],
        [of("ENOENT", { syscall: "mkdir", path: there }), `${there} cannot be made: there is no such drive or folder to make it in`], [of("ENOENT", { syscall: "open", path: there }), `${there} is not there`],
        [of("EACCES", { syscall: "spawn /k/bin/keyhole-engine", path: "/k/bin/keyhole-engine" }), `/k/bin/keyhole-engine may not be run by this user${WINDOWS ? ", or an antivirus holds it back" : ": chmod +x makes it a program"}`],
        [of("ENOENT", { syscall: "spawn x" }), "x is not there"], [of("ENOSPC", { syscall: "write", path: there }), `the drive of ${there} is full`], [new Error("the port is a whole number"), "the port is a whole number"], [of("EODD"), "EODD: something"],
    ]) assert.equal(inWords(e, "HOST"), says);
    // A fault of the program's own is told from a failure: it is said with where it was (app/cli.mjs).
    assert.deepEqual([new TypeError("x is not a function"), fetched(of("ENOTFOUND")), of("ERR_INVALID_URL"), new Error("no")].map(isFault), [true, false, false, false]);
    // What may pass by itself is tried again; what will not (a file that is gone, a certificate, a full drive) is not.
    assert.deepEqual([of("ECONNRESET"), fetched(of("EAI_AGAIN")), { passes: true }, { answered: 502 }, { answered: 404 }, of("CERT_HAS_EXPIRED"), of("ENOSPC"), new Error("x"), null].map(passing), [true, true, true, true, false, false, false, false, false]);
    assert.deepEqual([of("ENOTFOUND"), of("ECONNRESET"), null].map(offline), [true, false, false]);

    // The line of progress: its file's name shortened in the middle before anything of its end is lost, never past the
    // terminal's width; whole in a pipe, a line at a new step and then one every 2 s; nothing where it is quiet.
    const name = "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf", text = `${name}: 12.3 GB of 14.5 GB, 112 MB/s; 34% of all, 1 h 20 min left`;
    assert.equal(fitted(text, 79, name), "Qwen4-35B-\u20260002.gguf: 12.3 GB of 14.5 GB, 112 MB/s; 34% of all, 1 h 20 min left");
    for (const columns of [20, 40, 60, 79, 99, 108, 109, 200]) assert.ok(fitted(text, columns, name).length <= columns && (columns < text.length || fitted(text, columns, name) === text), String(columns));
    assert.deepEqual([5, 59, 60, 61, 3600, 4800].map(span), ["under a minute", "under a minute", "1 min", "2 min", "1 h", "1 h 20 min"]);
    const shown = (isTTY, quiet) => { let out = ""; const show = progress({ isTTY, columns: 60, write: s => (out += s) }, { quiet }); show("a", text, name); show("a", text, name); show("b", "next"); show.clear(); return out; };
    assert.equal(shown(false), `${text}\nnext\n`);
    assert.equal(shown(true), `\r${fitted(text, 59, name)}\x1b[K`.repeat(2) + "\rnext\x1b[K\r\x1b[K");
    assert.equal(shown(true, true), "");
}
