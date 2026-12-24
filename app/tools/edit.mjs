// The tool Edit: a text replaced in a file the model may write.
import { file } from "../common.mjs";
import { atomic, edited, statOf, utf8, writable } from "./files.mjs";
import { elsewhere } from "./find.mjs";

const lf = s => String(s).replace(/\r\n/g, "\n");

/** Replaces `old_string` by `new_string` in a file the model may write, where the old text is there once (or
 *  everywhere, with `replace_all`). The model writes lines with \n. A file ends its lines with \r\n, with \n, or
 *  with both: a command that rewrites a file's start in Python's text mode on Windows leaves \r\n there, and
 *  what Write appends after it ends with \n. So the old text is found whichever way each of its lines ends in
 *  the file, and the new text ends its lines as the text it replaces did (as the file's first line does, where
 *  that text held no line end). Taking one ending for the whole file made every quote of several lines fail in
 *  such a file, word for word as it was (results/clients.md). A file that is not UTF-8 is not changed (`utf8`). One that
 *  someone else has changed since the model last saw it (`env.stale`, the host's word) is edited, since the old text is
 *  there, and the model told. */
export function edit(a, env = {}) {
    const given = file(a), { target } = writable(given), moved = env.stale?.(target) === true;
    const stat = statOf(target);
    if (!stat?.isFile()) throw new Error(stat ? `${given} is a folder: name a file in it` : `${given}: no such file${elsewhere(given) || " (Write creates one)"}`);
    // A call without new_string took the old text out of the file: the model had named it otherwise, or forgotten it.
    if (a.old_string == null || a.new_string == null) throw new Error(`Edit needs old_string and new_string, and ${a.old_string == null ? "old_string" : "new_string"} is missing: nothing was changed (new_string "" takes the old text out)`);
    const before = utf8(given, target, "Edit"), [old, text] = [lf(a.old_string), lf(a.new_string)];
    if (!old) throw new Error(`old_string is empty: to write ${given} anew, call Write with its whole text and mode "replace" (mode "append" adds to its end)`);
    if (old === text) throw new Error("old_string and new_string are the same");
    const bare = unnumbered(old), hit = placed(before, old, text) ?? (bare && placed(before, bare, text.replace(/^[ \t]*\d+\t/gm, ""), " (without Read's line numbers)"));
    if (!hit) throw new Error(`old_string is not in ${given}: ${near(lf(before), bare ?? old)}`);
    const { places, put, said } = hit, line = at => before.slice(0, at).split("\n").length;
    if (places.length > 1 && !a.replace_all) throw new Error(`old_string is in ${given} ${places.length} times (lines ${places.slice(0, 8).map(([, at]) => line(at)).join(", ")}${places.length > 8 ? ", ..." : ""}): add lines around it until it is there once, or set replace_all`);
    const first = before.match(/\r?\n/)?.[0] === "\r\n";
    let after = "", from = 0;
    for (const [was, at] of places) {
        after += before.slice(from, at) + ((was.includes("\n") ? was.includes("\r\n") : first) ? put(was).replace(/\n/g, "\r\n") : put(was));
        from = at + was.length;
    }
    after += before.slice(from);
    atomic(target, after);
    edited(target, Buffer.from(after));
    const where = line(places[0][1]);
    return { text: `edited ${given}: ${places.length === 1 ? `line ${where}` : `${places.length} places, the first at line ${where}`}${said}${moved ? " (the file was changed since you last read it, by the user, a command or another program: Read it before you change more)" : ""}`, diff: { line: where, old: String(a.old_string), new: String(a.new_string) } };
}

// Signs that a model writes one for another, the plain one first: the quotes, dashes and spaces of a text made for print.
const SIGNS = ["'\u2018\u2019\u201a\u201b\u2032", '"\u201c\u201d\u201e\u201f\u2033', "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212", " \u00a0\u2002\u2003\u2007\u2008\u2009\u200a\u202f"];

/** Where the text `old` is in the file's text `before`, by the first of these ways that finds it: { places: [what is there,
 *  where], put: the new text for what is there, said: what the model is told of it }; null by none. Word for word, it may
 *  be there several times. Any other way is taken only where it finds one place:
 *  - without the blank space at the ends of its lines, which nobody sees and the model leaves out of its quote;
 *  - with another indentation of its first line: where a quote copied from Read's lines goes wrong is its first token, how
 *    deep that line is indented (results/quality.md: the model computed exactly, made to predict its own quotes again, is
 *    certain at 993 of 995 quoted tokens; one quote start of 12 would be drawn at another depth with probability 0.36).
 *    That line keeps the file's indentation, and the new text's first line gets it too. Every other line has to stand as it
 *    is, and a quote that starts inside a line is not looked for;
 *  - with other quotes, dashes or spaces than the file's (’ for ', a no-break space for a space). What the new text leaves
 *    as it was at its start and its end keeps the file's. */
function placed(before, old, text, how = "") {
    const escaped = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), loose = s => s.replace(/^[ \t]+/, "");
    const whole = s => escaped(s).replace(/\n/g, "\\r?\\n"), ends = s => s.split("\n").map((l, i, all) => (i < all.length - 1 ? escaped(l.trimEnd()) + "[ \\t]*\\r?\\n" : escaped(l))).join("");
    // The new text with the file's own lines for those that the model left as they were.
    const own = (o, t) => was => { const its = lf(was).split("\n"), lines = new Map(o.split("\n").map((l, i) => [l.trimEnd(), its[i]])); return t.split("\n").map(l => (l.trim() && lines.get(l.trimEnd())) || l).join("\n"); };
    const signs = was => {
        const its = lf(was), most = Math.min(old.length, text.length);
        let a = 0, b = 0;
        while (a < most && old[a] === text[a]) a++;
        while (b < most - a && old.at(-1 - b) === text.at(-1 - b)) b++;
        return its.slice(0, a) + text.slice(a, text.length - b) + its.slice(its.length - b);
    };
    const depth = " (the first line's indentation is the file's)", indented = "(?<=^[ \\t]*)";
    const ways = [[whole(old), () => text, ""], [ends(old), own(old, text), " (blank space at the ends of lines aside)"],
        ...(loose(old) ? [[indented + whole(loose(old)), () => loose(text), depth], [indented + ends(loose(old)), own(loose(old), loose(text)), depth]] : []),
        [[...old].map(ch => { const all = SIGNS.find(s => s.includes(ch)); return all ? `[${all.replace("-", "\\-")}]` : whole(ch); }).join(""), signs, " (the file has other quotes, dashes or spaces there: they stay but in what you changed)"]];
    for (const [i, [find, put, said]] of ways.entries()) {
        const places = [...before.matchAll(new RegExp(find, "gm"))].map(m => [m[0], m.index]);
        if (places.length === 1 || (places.length && !i)) return { places, put, said: said + how };
    }
    return null;
}

/** A quote with Read's line numbers before its lines (its first line's may have been left out), without them; null where it
 *  has none: numbers that follow one another, each before a tab. */
function unnumbered(text) {
    const lines = text.split("\n"), numbers = lines.map(l => +(/^[ \t]*(\d+)\t/.exec(l)?.[1] ?? NaN)), last = lines.at(-1) === "" ? lines.length - 1 : lines.length;
    const from = Number.isNaN(numbers[0]) ? 1 : 0, begins = numbers[from];
    if (Number.isNaN(begins ?? NaN) || !numbers.slice(from, last).every((n, i) => n === begins + i)) return null;
    return lines.map((l, i) => (i >= from && i < last ? l.replace(/^[ \t]*\d+\t/, "") : l)).join("\n");
}

/** What to tell the model when its old text is not in the file `held`: where the text's lines stand with other
 *  spacing, or where its first lines stand and how the file goes on after them, with the file's own lines to
 *  copy; so that the next call needs no Read between. Whole lines only: a piece of a line is not looked for. */
function near(held, old) {
    const want = old.split("\n"), have = held.split("\n"), same = (a, b) => a.trim() === b.trim();
    const from = want.findIndex(l => l.trim());
    let at = -1, n = 0;
    for (let i = 0; from >= 0 && i < have.length; i++) {
        if (!same(have[i], want[from])) continue;
        let k = 1;
        while (from + k < want.length && i + k < have.length && same(have[i + k], want[from + k])) k++;
        if (k > n) [at, n] = [i, k];
    }
    const lines = (a, b) => have.slice(a, b).map((l, k) => `${a + k + 1}\t${l}`).join("\n").slice(0, 1200);
    if (at < 0) return "Read the file and copy the text exactly, with its indentation";
    if (from + n === want.length) return `lines ${at + 1} to ${at + n} hold it with other spacing. Copy them as they are:\n${lines(at, at + Math.min(n, 12))}`;
    return `its first ${n === 1 ? "line is" : `${n} lines are`} at line ${at + 1}, and then the file goes on differently:\n${lines(at + n, at + n + 3)}`;
}
