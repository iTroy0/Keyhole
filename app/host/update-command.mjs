// `keyhole-cli update` (app/cli.mjs): the newest release put in place in this folder, as the app's own update in one click
// does it (update-install.mjs): asked of GitHub (updates.mjs), downloaded, checked against the SHA-256 GitHub gives and by
// its signature with the project's own keys (update-key.mjs), unpacked into .update, then each file moved into place,
// every move undone where one fails. Nothing is started after it. Refused while the app is open, which updates itself,
// and while an engine or another job of Keyhole's holds the rig, which is held meanwhile. With --check it only says
// whether a newer release is out. With --json it says what it does as one JSON object a line on standard output
// (docs/other-tools.md, "The progress of an update, as JSON lines").
import path from "node:path";
import { inWords } from "../cli/words.mjs";
import { KEYHOLE } from "../common.mjs";
import { says, take } from "../engine/rig.mjs";
import { appOpen } from "../logs.mjs";
import { SIGNS, progress } from "../terminal.mjs";
import { VERSION } from "../version.mjs";
import { installer, releaseHome, tidy } from "./update-install.mjs";
import { fetched, latestRelease, later } from "./updates.mjs";

const mb = n => `${(n / 1e6).toFixed(0)} MB`;

/** Updates the release in the folder `home`, or with `check` only looks; gives the exit status 0, else throws in words
 *  (`stopped` where a stop was asked: nothing was changed). With `quiet` its progress is not said. `get`: the network's
 *  fetch, or a check's stand-in; `keys`: the public keys of a check's own signatures, else the app's list. */
export async function updateCommand({ check = false, json = false, quiet = false, home = KEYHOLE, version = VERSION, get = fetched, keys } = {}) {
    const line = json ? event => process.stdout.write(`${JSON.stringify(event)}\n`) : () => {}, told = json ? () => {} : text => console.log(text);
    const end = new AbortController();
    for (const sign of SIGNS) process.on(sign, () => end.abort());
    // Each request ends with the stop, beside its own reasons to end; one that the network fails says so in words.
    const asked = (url, how) => get(url, { ...how, signal: AbortSignal.any([how.signal, end.signal]) }).catch(e => { throw new Error(inWords(e, new URL(url).hostname)); });
    const over = e => (end.signal.aborted ? Object.assign(new Error("stopped: nothing changed"), { stopped: true }) : e);
    const r = await latestRelease(asked).catch(e => { throw over(new Error(`GitHub did not say what the latest release is (${e.message})`)); });
    const newer = later(r.version, version), can = releaseHome(home) && !!r.archive?.sha && !!r.archive.sig;
    line({ event: "start", version, latest: r.version, newer, can, bytes: r.archive?.size ?? null, page: r.page, notes: r.notes });
    if (check || !newer) {
        told(newer ? `Keyhole ${r.version} is out; this is ${version}. ${can ? "keyhole-cli update installs it" : releaseHome(home) ? "Its page has the download" : "This is a git checkout, which git updates"}. What is new: ${r.page}`
            : `Keyhole ${version} is the latest release.`);
        line({ event: "done", version, updated: false, exit_code: 0 });
        return 0;
    }
    if (await appOpen(path.join(home, "results", "cache", "app.running"))) throw new Error("Keyhole is open in its window: update it there, or close it first");
    let holder = "";
    const held = new AbortController(), rig = await take(home, { what: "update", signal: AbortSignal.any([held.signal, end.signal]), told: who => { if (who) { holder = who; held.abort(); } } });
    if (!rig) throw holder ? new Error(`the rig is held by ${says(holder)}: an update runs with the engine stopped and no other job running; stop it first, then update`) : over();
    const show = progress(process.stderr, { quiet: json || quiet });
    try {
        // The installer's steps as they come: the download's first and last line at once, others about every 0.5 s.
        let last = { phase: "", at: 0, got: 0 }, settled;
        const ready = new Promise(resolve => (settled = resolve));
        const install = installer({ home, fetch: asked, keys, restart: () => {}, tell: () => {
            const v = install.view(), t = Date.now(), first = v.phase !== last.phase, file = r.archive.name;
            if (v.phase === "downloading" && (first || t - last.at >= 500 || v.got === v.of)) {
                const rate = first ? 0 : Math.round((1000 * (v.got - last.got)) / Math.max(1, t - last.at));
                line({ event: "downloading", name: file, done: v.got, total: v.of, unit: "bytes", rate });
                show(v.phase, `${file}: ${mb(v.got)} of ${mb(v.of)}`);
                last = { phase: v.phase, at: t, got: v.got };
            } else if (["checking", "unpacking"].includes(v.phase) && first) {
                if (v.phase === "checking" && last.got < v.got) line({ event: "downloading", name: file, done: v.got, total: v.of, unit: "bytes", rate: 0 });
                line({ event: v.phase, name: file });
                show(v.phase, `${v.phase} ${file}`);
                last = { ...last, phase: v.phase };
            } else if (["ready", "failed"].includes(v.phase)) settled();
        } });
        install.tidy(); // an update cut short finished, and what the last one moved aside deleted
        install.install(r);
        await ready;
        show.clear();
        if (end.signal.aborted) throw over();
        if (install.view().phase === "ready") {
            line({ event: "installing", latest: r.version });
            install.restart(); // the moves alone: nothing is started here
        }
        const { phase, why } = install.view();
        if (phase === "failed") throw new Error(why === "terminated" ? "the connection to GitHub was cut: nothing was changed, so run it again" : why); // fetch's one word for it
        tidy(home, { version: r.version }); // the old version's files; on Windows this program's own Node.js stays till the next start here
    } finally {
        rig.release();
    }
    told(`Keyhole ${r.version} is in place in ${home} (it was ${version}). What is new: ${r.page}`);
    line({ event: "done", version: r.version, was: version, updated: true, exit_code: 0 });
    return 0;
}
