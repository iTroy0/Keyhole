// The patterns of Glob and of Grep's `glob`: one pattern as a test of a path (`pattern`), and what a model writes as a
// test of a search's files (`wanted`): a list of patterns, one that begins with the folder's own path or with ./, one with
// ! that leaves files out. Each of those found nothing before, and the model was told "no files" of files that are there.
import fs from "node:fs";
import path from "node:path";
import { WINDOWS, fold, slash } from "../common.mjs";
import { meant } from "./files.mjs";

/** The longest glob taken, in characters: no path of a project needs more, and the match's time grows with it. */
const GLOB_MOST = 256;

/** A glob as a test of paths written with /: ** any folders, * and ? within a name, {a,b} either (each a pattern itself),
 *  [ab] and [a-z] one of these characters ([!ab]: none of them) or that very text, since folders are named so too
 *  (app/[slug]/page.tsx). One without a / is a file's name, in any folder unless `top` says that it is in the first.
 *  Every other character stands for itself; on Windows a letter's case does not count. The test runs in time proportional
 *  to the path's length times the pattern's: a regular expression in which every * was [^/]* backtracked without end on a
 *  pattern of many stars (one of 12 stars over a name of 44 characters did not end within minutes), and Glob begins on the
 *  host's only thread. So the pattern is a set of places (a Thompson automaton), all of which are followed at once, one
 *  character of the path at a time. */
export function pattern(glob, top = false) {
    if (!glob.trim()) throw new Error("no pattern");
    if (glob.length > GLOB_MOST) throw new Error(`the pattern is longer than ${GLOB_MOST} characters`);
    const low = ch => [...(WINDOWS ? ch.toLowerCase() : ch)]; // a character as compared: its code points
    // The places: one takes a character (`c`, that one; `any`, any but /; `all`, any; `one`, one its test takes) and goes
    // on to `next`; from each, the places of `also` are reached with no character (a * goes on, or takes one more; a {a,b}
    // goes into either).
    const places = [], place = () => places.push({ also: [] }) - 1, start = place();
    const take = (from, how, to = place()) => { Object.assign(places[from], how, { next: to }); return to; };
    // Characters taken over and over, from `from`, or none: a * (`any`), a ** (`all`). Gives the place after them.
    const many = (from, how) => {
        const loop = place(), out = place();
        places[from].also.push(loop, out);
        take(loop, how, loop);
        places[loop].also.push(out);
        return out;
    };
    // Any folders, or none: what (?:.*/)? matches. Gives the place after them.
    const folders = from => {
        const loop = place(), out = place();
        places[from].also.push(loop, out);
        take(loop, { all: true }, loop);
        const slashed = place();
        places[loop].also.push(slashed);
        take(slashed, { c: "/" }, out);
        return out;
    };
    const plain = (from, text) => { for (const ch of text) for (const c of low(ch)) from = take(from, { c }); return from; };
    // Either of several ways from `from`, each a function of the place it begins at. Gives the place after them.
    const either = (from, ways) => {
        const out = place();
        for (const way of ways) {
            const begins = place();
            places[from].also.push(begins);
            places[way(begins)].also.push(out);
        }
        return out;
    };
    // A class's inside ("a-z_", "!ab") as a test of one character.
    const inside = text => {
        const not = /^[!^]/.test(text), chars = [...(not ? text.slice(1) : text)].map(ch => low(ch)[0]), ranges = [];
        for (let i = 0; i < chars.length; i++) ranges.push(chars[i + 1] === "-" && i + 2 < chars.length ? [chars[i], chars[(i += 2)]] : [chars[i], chars[i]]);
        return c => c !== "/" && ranges.some(([a, b]) => c >= a && c <= b) !== not;
    };
    // The } that closes the { at `i`, past those of the braces within it; -1 where none does.
    const closing = (chars, i) => { for (let deep = 0; i < chars.length; i++) if (chars[i] === "{") deep++; else if (chars[i] === "}" && !--deep) return i; return -1; };
    // The texts between a brace's commas, those of the braces within it left whole.
    const parts = chars => {
        const list = [[]];
        let deep = 0;
        for (const ch of chars) { deep += (ch === "{") - (ch === "}"); if (ch === "," && !deep) list.push([]); else list.at(-1).push(ch); }
        return list;
    };
    /** The places of `chars` after `end`; gives the last. */
    function lay(chars, end) {
        for (let i = 0; i < chars.length;) {
            if (chars[i] === "*" && chars[i + 1] === "*" && chars[i + 2] === "/") { end = folders(end); i += 3; continue; }
            if (chars[i] === "*") {
                const every = chars[i + 1] === "*";
                end = many(end, every ? { all: true } : { any: true });
                i += every ? 2 : 1;
                continue;
            }
            if (chars[i] === "?") { end = take(end, { any: true }); i++; continue; }
            if (chars[i] === "{" && closing(chars, i) > 0) {
                const close = closing(chars, i);
                end = either(end, parts(chars.slice(i + 1, close)).map(part => from => lay(part, from)));
                i = close + 1;
                continue;
            }
            const close = chars[i] === "[" ? chars.indexOf("]", i + 2) : -1;
            if (close > 0 && !chars.slice(i, close).includes("/")) {
                const text = chars.slice(i, close + 1);
                end = either(end, [from => plain(from, text), from => take(from, { one: inside(text.slice(1, -1).join("")) })]);
                i = close + 1;
                continue;
            }
            end = plain(end, chars[i++]);
        }
        return end;
    }
    const chars = [...slash(glob)], end = lay(chars, top || chars.includes("/") ? start : folders(start));
    // The places each place reaches with no character, itself among them, worked out once: those that take one, and the end.
    const closure = places.map((x, from) => {
        const list = [], todo = [from], met = new Set();
        while (todo.length) {
            const p = todo.pop();
            if (met.has(p)) continue;
            met.add(p);
            if (places[p].next !== undefined || p === end) list.push(p);
            todo.push(...places[p].also);
        }
        return list;
    });
    // For the loop below, the places as numbers: what each takes (0 nothing, 1 its character, 2 any but /, 3 any, 4 one its
    // test takes), its character or its test, and where it goes.
    const kind = Uint8Array.from(places, x => (x.next === undefined ? 0 : x.one ? 4 : x.all ? 3 : x.any ? 2 : 1)), one = places.map(x => x.one ?? x.c), to = Int32Array.from(places, x => x.next ?? -1);
    const seen = new Uint32Array(places.length); // the character (its round) at which each place was last reached: once each
    let round = 0;
    return {
        test(name) {
            let now = closure[start];
            for (const ch of name) {
                for (const c of low(ch)) {
                    if (!now.length) return false;
                    round++;
                    const next = [];
                    for (const p of now) {
                        const k = kind[p];
                        if (k === 0 || (k === 1 && one[p] !== c) || (k === 2 && c === "/") || (k === 4 && !one[p](c))) continue;
                        for (const q of closure[to[p]]) if (seen[q] !== round) { seen[q] = round; next.push(q); }
                    }
                    now = next;
                }
            }
            return now.includes(end);
        },
    };
}

/** The patterns of a list with commas or spaces between them ("*.js, *.ts"), those in braces left whole. */
function listed(text) {
    const list = [""];
    let deep = 0;
    for (const ch of text) { deep += (ch === "{") - (ch === "}"); if (deep <= 0 && /[\s,]/.test(ch)) list.push(""); else list[list.length - 1] += ch; }
    return list.filter(Boolean);
}

/** A glob of the model's as a test of the files under `target`, given as whole paths: { test, names, texts }. It is read
 *  from the folder searched and from the working folder `root` alike (path: "src" is written with src/** and with **); a
 *  pattern that begins with either folder's whole path, with ./ or with / goes on from there. `names`: whether it names a
 *  folder of this name, so that one passed over otherwise (walk.mjs) is searched; `texts`: its patterns, without that
 *  beginning. One that leads out of the folder is refused: which folder is searched is `path`'s to say, for which the
 *  person may be asked (host/allow.mjs). */
export function wanted(glob, root, target) {
    if (!glob.trim()) throw new Error("no pattern");
    /** A pattern from the folder's top on, and whether it says so itself (`top`). */
    const from = one => {
        const text = slash(meant(one)), first = text.split("/")[1] ?? "";
        for (const dir of [target, root].map(d => slash(d).replace(/\/$/, "") + "/")) if (fold(text).startsWith(fold(dir))) return { text: text.slice(dir.length), top: true };
        // /src/*.js: from the folder's top, as a site's or .gitignore's paths are, where the folder has it or it is a pattern.
        const rest = /^\/[^/]/.test(text) && (WINDOWS || /[*?[{]/.test(first) || fs.existsSync(path.join(root, first))) ? text.slice(1) : text.replace(/^(\.\/)+/, "");
        if (/^(([a-z]:)?\/|~\/)/i.test(rest) || rest.split("/").includes("..")) throw new Error(`the pattern ${one} leads out of ${slash(target)}: name the folder in path, and the files in it in the pattern`);
        return { text: rest, top: rest !== text };
    };
    // A list only where every part of it is a pattern: a name may hold a space or a comma itself (Annual Report*.docx).
    const parts = listed(glob), list = parts.length > 1 && !parts.every(one => /[*?./{[]/.test(one)) ? [glob] : parts;
    const [out, yes] = [list.filter(one => one.startsWith("!")).map(one => from(one.slice(1))), list.filter(one => !one.startsWith("!")).map(from)];
    if (list.length > 1 && !out.length) yes.push(from(glob));
    const [take, leave] = [yes, out].map(all => all.filter(one => one.text).map(one => pattern(one.text, one.top))), heads = [...new Set([target, root].map(dir => (dir.endsWith(path.sep) ? dir : dir + path.sep)))];
    const paths = file => heads.filter(head => file.startsWith(head)).map(head => slash(file.slice(head.length)));
    const texts = yes.map(one => one.text), named = new Set(texts.flatMap(text => text.split(/[/{},]/)));
    return {
        test(file) { const at = paths(file); return (!take.length || take.some(t => at.some(p => t.test(p)))) && !leave.some(t => at.some(p => t.test(p))); },
        names: name => named.has(name),
        texts,
    };
}
