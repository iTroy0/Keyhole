// The files under a folder, in the order in which a search wants them: a folder's own files, then its folders, a level at a
// time, and last of all the folders that .gitignore names (dist, build, .next: what a build made). So a search that ends
// early, for its time or for its count of matches, has looked at the project's own files first. In the order the drive names
// them, a build's folder of 30,000 files stood before `src`: the search gave up inside it, and the model was told that
// nothing was found.
import fs from "node:fs";
import path from "node:path";
import { slash } from "../common.mjs";
import { pattern } from "./glob.mjs";

/** Folders that hold no source of the project's own: passed over, unless the search names one of them. */
const SKIP = new Set([".git", "node_modules", "target", "__pycache__", ".venv"]);
/** What stands beside a `target` that a build made (Cargo's, Maven's, sbt's), or in it: another folder of that name is the
 *  project's own, and is searched. */
const BUILDS = ["Cargo.toml", "pom.xml", "build.sbt"], MARKS = ["CACHEDIR.TAG", ".rustc_info.json"];

/** The folders that the .gitignore in `dir` names, as a test of a folder by its name and its whole path, or null. Only the
 *  order of a search hangs on it, so a line that it reads otherwise than git (one that begins with !) hides nothing. */
function ignored(dir) {
    let text = "";
    try { text = fs.readFileSync(path.join(dir, ".gitignore"), "utf8"); } catch { return null; }
    const names = new Set(), ends = [], paths = new Set(), rules = []; // by what is quickest to test: whole names, a name's end (*.egg-info), whole paths, the rest
    for (const line of text.split(/\r?\n/, 1000)) {
        const rule = line.trim().replace(/^\//, "").replace(/\/\*{0,2}$/, "");
        if (!rule || /^[#!]/.test(rule)) continue;
        if (!/[*?[{\\]/.test(rule)) (rule.includes("/") ? paths : names).add(rule);
        else if (/^\*[^*?[{\\/]+$/.test(rule)) ends.push(rule.slice(1));
        else try { rules.push(pattern(rule)); } catch {}
    }
    const from = dir.endsWith(path.sep) ? dir.length : dir.length + 1;
    return (name, whole) => {
        if (names.has(name) || ends.some(end => name.endsWith(end))) return true;
        if (!paths.size && !rules.length) return false;
        const rel = slash(whole.slice(from));
        return paths.has(rel) || rules.some(rule => rule.test(rel));
    };
}

/** Gives each file under `folder` by its whole path. No link is followed, so none leads out of it. `names(name)`: whether
 *  the search names a folder that is passed over otherwise. It ends once it has looked at `entries` files and folders, or at
 *  the time `until` (performance.now's). `told` is what the caller learns of what was left out: `over`, the names of the
 *  folders passed over (but .git), and `cut`, whether it ended before its end. */
export function* walk(folder, { names = () => false, entries = 1e6, until = Infinity, told = { over: new Set(), cut: false } } = {}) {
    let now = [{ dir: folder, rules: [] }], later = [], left = entries;
    for (let at = 0; ; at++) {
        if (at === now.length) { [now, later, at] = [later, [], 0]; if (!now.length) return; }
        const { dir, rules } = now[at];
        now[at] = null; // a big tree's folders are not all held to its end
        if (left <= 0 || performance.now() > until) { told.cut = true; return; }
        let list = [];
        try { list = fs.readdirSync(dir, { withFileTypes: true }); } catch {}
        left -= list.length;
        for (const e of list) if (e.isFile()) yield path.join(dir, e.name);
        const own = list.some(e => e.name === ".gitignore") ? ignored(dir) : null, here = own ? [...rules, own] : rules;
        for (const e of list) {
            if (!e.isDirectory()) continue;
            const whole = path.join(dir, e.name);
            const built = () => list.some(f => BUILDS.includes(f.name)) || MARKS.some(mark => fs.existsSync(path.join(whole, mark)));
            if (SKIP.has(e.name) && !names(e.name) && (e.name !== "target" || built())) { if (e.name !== ".git") told.over.add(e.name); }
            else (here.some(rule => rule(e.name, whole)) ? later : now).push({ dir: whole, rules: here });
        }
    }
}
