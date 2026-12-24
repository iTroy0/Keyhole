// What a mistyped word was meant to be, for keyhole-cli's "did you mean": of a command, a flag or a model's name.

/** How many letters are put in, left out or changed to make `b` of `a`, two neighbours swapped counting once. */
export function distance(a, b) {
    let before = [], last = Array.from({ length: b.length + 1 }, (_, j) => j);
    for (let i = 1; i <= a.length; i++) {
        const row = [i];
        for (let j = 1; j <= b.length; j++) {
            row[j] = Math.min(last[j] + 1, row[j - 1] + 1, last[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
            if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) row[j] = Math.min(row[j], before[j - 2] + 1);
        }
        [before, last] = [last, row];
    }
    return last[b.length];
}

/** Of `things`, each [the word to show, its other forms], those near `typed`, the nearest first, `most` at most: those with a
 *  form that is what was typed; else those with one that holds it; else those within a letter in three of it, and of these
 *  none more than a letter further off than the nearest. */
export function near(typed, things, most = 3) {
    const t = typed.toLowerCase(), far = Math.max(1, Math.floor(t.length / 3));
    const by = form => (form === t ? 0 : t.length > 1 && form.includes(t) ? 0.5 : distance(t, form));
    const found = things.map((forms, i) => ({ shown: forms[0], i, by: Math.min(...forms.map(f => by(f.toLowerCase()))) })).filter(x => x.by <= far).sort((a, b) => a.by - b.by || a.i - b.i);
    const best = found[0]?.by;
    return found.filter(x => x.by <= (best >= 1 ? best + 1 : best)).slice(0, most).map(x => x.shown);
}

/** "a, b or c", and "a, b and c". */
const joined = joint => words => (words.length > 1 ? `${words.slice(0, -1).join(", ")} ${joint} ${words.at(-1)}` : words[0] ?? "");
export const either = joined("or"), all = joined("and");
/** The end of an error's line: ": did you mean a or b?", or "" where nothing is near. */
export const meant = words => (words.length ? `: did you mean ${either(words)}?` : "");
