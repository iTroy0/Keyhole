// The signatures of a release's files, made on the PC that makes the releases and nowhere else. The app installs an update
// only where the release has one, NAME.sig beside NAME, by a key of the app's own list (app/host/update-key.mjs says what
// is signed).
//
//   node app/release/sign.mjs --new-key FILE.key              makes a pair of keys: the private one into FILE.key, which
//                                                             this user alone can read; prints the public one, for KEYS
//   node app/release/sign.mjs [--key FILE.key] ARCHIVE ...    writes ARCHIVE.sig beside each file of a release
//
// Without --key, the variable KEYHOLE_RELEASE_KEY names the private key's file. That file is never one in a git checkout,
// where a commit could take it: a new key is not written into one, and a key that lies in one is not used. A new key's
// name must end in .key, which git ignores in this repository. Each signature is checked, before any is written, by the
// function the app checks it with and against the app's own list, so that a release signed with a key the app does not
// know is caught here and not on the PCs it is for.
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { KEYHOLE, WINDOWS, fold, sum, under } from "../common.mjs";
import { KEYS, SIG, keysWrong, signed, signedText } from "../host/update-key.mjs";

const USAGE = `node app/release/sign.mjs --new-key FILE.key            a new pair of keys
node app/release/sign.mjs [--key FILE.key] ARCHIVE ...  signs a release's files (or KEYHOLE_RELEASE_KEY names the key)`;
const spki = key => crypto.createPublicKey(key).export({ type: "spki", format: "der" }).toString("base64");

/** Refuses a key's file in a git checkout, or in Keyhole's folder, links followed. */
function outside(file) {
    const dir = fs.realpathSync.native(path.dirname(path.resolve(file)));
    let at = dir;
    while (!fs.existsSync(path.join(at, ".git")) && path.dirname(at) !== at) at = path.dirname(at);
    if (fs.existsSync(path.join(at, ".git")) || under(dir, fs.realpathSync.native(KEYHOLE))) throw new Error(`${file} is in a repository's folder, where a commit could take it: keep the private key elsewhere`);
}

/** On Windows, the rights to `file` left to this user alone (on Linux its mode says so from the start). */
function alone(file) {
    const system = name => path.join(process.env.SystemRoot ?? "C:\\Windows", "System32", name);
    const who = /"(S-1-[\d-]+)"/.exec(spawnSync(system("whoami.exe"), ["/user", "/fo", "csv", "/nh"], { encoding: "utf8", windowsHide: true }).stdout)?.[1];
    const rights = (...how) => spawnSync(system("icacls.exe"), [file, ...how], { encoding: "utf8", windowsHide: true });
    // Reset first: where its folder hands no rights down, a new file has some of its own, the administrators' among them.
    const reset = who && rights("/reset"), set = reset?.status === 0 ? rights("/inheritance:r", "/grant:r", `*${who}:F`) : reset;
    if (set?.status !== 0) throw new Error(`the rights to ${file} could not be left to this user alone, so no key was written: ${(set?.stderr || set?.stdout || "whoami gave no user").trim()}`);
}

function newKey(file, say) {
    if (!/\.key$/i.test(file)) throw new Error(`${file}: the private key's file has a name that ends in .key, which git ignores in this repository`);
    outside(file);
    let out;
    try { out = fs.openSync(file, "wx", 0o600); } catch (e) { throw e.code === "EEXIST" ? new Error(`${file} is there already: a key is never written over`) : e; }
    const { privateKey } = crypto.generateKeyPairSync("ed25519");
    try {
        if (WINDOWS) alone(file); // before the key is in it
        else if (fs.fstatSync(out).mode & 0o077) throw new Error(`the drive of ${file} keeps no rights of its files, so others could read the key: no key was written`);
        fs.writeSync(out, privateKey.export({ type: "pkcs8", format: "pem" }));
        fs.fsyncSync(out);
        fs.closeSync(out);
    } catch (e) {
        try { fs.closeSync(out); } catch {}
        fs.rmSync(file, { force: true });
        throw e;
    }
    say(`The private key is in ${path.resolve(file)}, which this user alone can read. Whoever has it can sign an update of Keyhole: keep a copy off this PC, and never put it in a repository, on GitHub or in a message.`);
    say(`The public key, a line of KEYS in app/host/update-key.mjs:\n    "${spki(privateKey)}",`);
}

function sign(files, keyFile, keys, say) {
    const real = fs.realpathSync.native(keyFile);
    outside(real);
    const wrong = keysWrong(keys);
    if (wrong) throw new Error(`nothing is signed: ${wrong}`);
    const key = crypto.createPrivateKey(fs.readFileSync(real));
    if (key.asymmetricKeyType !== "ed25519") throw new Error(`${keyFile} is not an Ed25519 key`);
    const made = files.map(file => {
        const name = path.basename(file), version = /^Keyhole-(\d+\.\d+\.\d+)-(?:windows-x64\.zip|linux-x64\.tar\.gz)$/.exec(name)?.[1];
        if (!version) throw new Error(`${name} is not the name of a release's file, which the app would ask for: nothing is signed`);
        const about = { version, name, sha: sum(fs.readFileSync(file)) }, signature = crypto.sign(null, Buffer.from(signedText(about)), key).toString("base64") + "\n";
        if (!signed(about, signature, keys)) throw new Error(`the app would refuse this signature of ${name}: the key's public half ${spki(key)} is not in KEYS (app/host/update-key.mjs). Nothing is signed`);
        return { ...about, file: file + SIG, signature };
    });
    for (const { version, name, sha, file, signature } of made) {
        fs.writeFileSync(file, signature);
        say(`${file}\n  signs ${name}, version ${version}, SHA-256 ${sha}`);
    }
    say(`Signed with the key whose public half is ${spki(key)}, number ${keys.indexOf(spki(key)) + 1} of the app's ${keys.length}; checked as the app checks it.`);
}

/** One command; gives its exit status, a failure thrown in words. `keys` are the app's own list but in the checks
 *  (app/tests/updates.mjs), which make theirs; `say` prints a line. */
export function main(argv, { keys = KEYS, env = process.env, say = text => console.log(text) } = {}) {
    if (argv[0] === "--new-key" && argv.length === 2) { newKey(argv[1], say); return 0; }
    const given = argv[0] === "--key", keyFile = given ? argv[1] : env.KEYHOLE_RELEASE_KEY, files = given ? argv.slice(2) : argv;
    if (!files.length || files.some(f => f.startsWith("-"))) { say(USAGE); return 2; }
    if (!keyFile) throw new Error("which key? --key FILE.key, or KEYHOLE_RELEASE_KEY=FILE.key");
    sign(files, keyFile, keys, say);
    return 0;
}

if (process.argv[1] && fold(fs.realpathSync(process.argv[1])) === fold(fileURLToPath(import.meta.url))) {
    try { process.exitCode = main(process.argv.slice(2)); } catch (e) { console.error(e.message); process.exitCode = 1; }
}
