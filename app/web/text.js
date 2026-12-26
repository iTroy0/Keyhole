// The model's text as the page shows it: Markdown read into a small tree, which the page then builds out of
// DOM nodes. No text of the model's is ever given to the browser as HTML, so nothing the model writes can
// become a script or a form. These functions touch no document: the host's self-check runs them in Node.

/** Whether what stands between a formula's marks is one, and not words, amounts of money or a pattern: it has a command, something
 *  raised, lowered or equal, or no word of three letters. */
const isFormula = s => /[\p{L}\d\\]/u.test(s) && (/\\[A-Za-z]|[\^_=]/.test(s) || !/\p{L}{3}/u.test(s));

/** A line's inline marks: `code`, a formula (\(..\), \[..\], $..$ or $$..$$), **bold**, *italic*, [text](address) and a bare address.
 *  Gives strings and { t: "code" | "math" | "b" | "i" | "a", ... }. Only http and https addresses become links. A dollar begins a formula where no
 *  space follows it, and ends one where none stands before it and no digit behind it: "$5 and $10" are amounts. */
export function inline(text) {
    const out = [], say = s => (typeof out.at(-1) === "string" ? (out[out.length - 1] += s) : out.push(s));
    const marks = /(`+)([^]*?)\1|(\\\(|\\\[|\$\$|(?<![\\$\w])\$(?=[^\s$]))|\*\*(?=\S)([^]*?\S)\*\*|(?<![\w*])\*(?=[^\s*])([^*]*?[^\s*])\*(?!\w)|(?<![\w_])_(?=[^\s_])([^_]*?[^\s_])_(?!\w)|\[([^\]\n]+)\]\(([^)\s]+)\)|(https?:\/\/[^\s<>"')\]]+)|\\([\\`*_[\]#>~$-])/g;
    let at = 0;
    for (let m; (m = marks.exec(text)); at = marks.lastIndex) {
        if (m.index > at) say(text.slice(at, m.index));
        if (m[1]) out.push({ t: "code", text: m[2].replace(/^ (.*) $/s, "$1") });
        else if (m[3]) {
            const [, tex, end] = ENDS[m[3]].exec(text.slice(marks.lastIndex)) ?? [];
            if (tex && isFormula(tex)) {
                out.push({ t: "math", tex, written: m[3] + tex + end, ...((m[3] === "\\[" || m[3] === "$$") && { own: true }) });
                marks.lastIndex += tex.length + end.length;
            } else say(m[3] === "\\[" ? "[" : m[3]);
        } else if (m[4] !== undefined) out.push({ t: "b", inl: inline(m[4]) });
        else if (m[5] !== undefined || m[6] !== undefined) out.push({ t: "i", inl: inline(m[5] ?? m[6]) });
        else if (m[7] !== undefined) /^https?:\/\//i.test(m[8]) ? out.push({ t: "a", href: m[8], inl: inline(m[7]) }) : say(m[0]);
        else if (m[9]) {
            const href = m[9].replace(/[.,;:!?]+$/, ""); // a sentence's end is not the address's
            out.push({ t: "a", href, inl: [href] });
            marks.lastIndex -= m[9].length - href.length;
        } else say(m[10]);
    }
    if (at < text.length) say(text.slice(at));
    return out;
}

// What closes a formula by what opened it: the formula, then the closing mark.
const ENDS = { "\\(": /^([^]+?)(\\\))/, "\\[": /^([^]+?)(\\\])/, "$$": /^((?:\\[^]|[^\\$])+)(\$\$)/, "$": /^((?:\\[^]|[^\\$\n])*?(?:\\[^\s]|[^\s\\$]))(\$)(?![\d$])/ };
// Where a formula with lines of its own begins, and how many lines it has at most.
const DISPLAY = /^ {0,3}(\$\$|\\\[|\\begin\{((?:equation|align|gather|multline|eqnarray|alignat|flalign)\*?)\})/, LONGEST = 80;

/** The formula that begins in line `i` and has its lines to itself: [its block, the line behind it]. Null where it has not: it stands in
 *  a sentence, is no formula, or never ends. One not closed yet at the text's end (a reply still being written) is shown as it is written. */
function displayed(lines, i, [, open, name]) {
    const close = open === "$$" ? "$$" : open === "\\[" ? "\\]" : `\\end{${name}}`, body = [];
    for (let j = i; j < lines.length && j < i + LONGEST; j++) {
        const line = j > i ? lines[j] : lines[i].trimStart().slice(open.length), end = line.indexOf(close);
        if (end < 0) { body.push(line); continue; }
        const behind = line.slice(end + close.length).trim(), tex = [...body, line.slice(0, end)].filter(l => l.trim()).join("\n");
        if (behind.length > 1 || /[^.,;:]/.test(behind) || !isFormula(tex)) return null;
        const written = [...lines.slice(i, j), lines[j]].join("\n");
        return [{ t: "math", tex: (name ? open + tex + close : tex) + behind, written }, j + 1];
    }
    return i + body.length === lines.length && body.slice(1).every(l => l.trim()) ? [{ t: "math", written: lines.slice(i).join("\n"), open: true }, lines.length] : null;
}

const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([\w+#.-]*)/, ITEM = /^( *)([-*+]|\d{1,9}[.)])( +|$)/, RULE = /^ {0,3}([-*_])( *\1){2,} *$/;
const cells = line => line.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map(cell => inline(cell.trim().replaceAll("\\|", "|")));

/** Markdown as blocks: { t: "p" | "h" | "code" | "math" | "ul" | "ol" | "quote" | "table" | "hr", ... }. A fence that has
 *  not been closed yet (a reply still being written) is code to the end. */
export function parse(text) {
    const lines = text.replaceAll("\r", "").split("\n"), blocks = [];
    for (let i = 0; i < lines.length;) {
        const line = lines[i], fence = FENCE.exec(line), item = ITEM.exec(line), begun = DISPLAY.exec(line), shown = begun && displayed(lines, i, begun);
        if (!line.trim()) i++;
        else if (shown) {
            blocks.push(shown[0]);
            i = shown[1];
        }
        else if (fence) {
            const body = [];
            for (i++; i < lines.length && !new RegExp(`^ {0,3}${fence[1][0]}{${fence[1].length},}\\s*$`).test(lines[i]); i++) body.push(lines[i]);
            i++;
            blocks.push({ t: "code", lang: fence[2].toLowerCase(), text: body.join("\n") });
        } else if (/^ {0,3}#{1,6}\s/.test(line)) {
            const [, marks, words] = /^ *(#+)\s+(.*?)\s*#*$/.exec(line);
            blocks.push({ t: "h", n: marks.length, inl: inline(words) });
            i++;
        } else if (RULE.test(line)) {
            blocks.push({ t: "hr" });
            i++;
        } else if (/^ {0,3}>/.test(line)) {
            const body = [];
            for (; i < lines.length && /^ {0,3}>/.test(lines[i]); i++) body.push(lines[i].replace(/^ {0,3}> ?/, ""));
            blocks.push({ t: "quote", blocks: parse(body.join("\n")) });
        } else if (item) {
            // A list: its items begin at this indent with the same kind of mark; what is indented under an item is the item's.
            const ordered = /\d/.test(item[2]), list = { t: ordered ? "ol" : "ul", ...(ordered && { start: parseInt(item[2]) }), items: [] };
            for (let m; i < lines.length && (m = ITEM.exec(lines[i])) && m[1].length === item[1].length && /\d/.test(m[2]) === ordered;) {
                const body = [lines[i].slice(m[0].length)], inner = m[1].length + m[2].length + 1;
                for (i++; i < lines.length && (/^\s*$/.test(lines[i]) ? /^ +\S/.test(lines[i + 1] ?? "") && lines[i + 1].search(/\S/) > item[1].length : lines[i].search(/\S/) > item[1].length); i++) body.push(lines[i].slice(Math.min(inner, lines[i].search(/\S|$/))));
                list.items.push(parse(body.join("\n")));
            }
            blocks.push(list);
        } else if (line.includes("|") && /^ *\|? *:?-+:? *(\| *:?-+:? *)*\|? *$/.test(lines[i + 1] ?? "")) {
            const table = { t: "table", head: cells(line), rows: [] };
            for (i += 2; i < lines.length && lines[i].includes("|") && lines[i].trim(); i++) table.rows.push(cells(lines[i]));
            blocks.push(table);
        } else {
            const body = [];
            for (; i < lines.length && lines[i].trim() && !FENCE.test(lines[i]) && !(body.length && DISPLAY.test(lines[i])) && !/^ {0,3}(#{1,6}\s|>)/.test(lines[i]) && !RULE.test(lines[i]) && !(ITEM.test(lines[i]) && body.length && /^ {0,3}([-*+]|1[.)]) /.test(lines[i])); i++) body.push(lines[i].trim());
            blocks.push({ t: "p", inl: inline(body.join("\n")) });
        }
    }
    return blocks;
}

// What cannot be seen in a text, by code point: control characters but the tab and the line's end, the soft
// hyphen, spaces of no width, the marks that turn the direction of writing around or isolate a part of it, the
// line and paragraph separators, the byte order mark, and the rest of Unicode's characters that are drawn as nothing
// (the combining grapheme joiner, the Hangul and Khmer fillers, the Mongolian selectors, the variation selectors,
// the shorthand and musical format marks, the tag characters). Also the spaces other than the plain one, which look
// blank but do not collapse or wrap as a space does (the no-break space and its kin, the ideographic space, the
// Braille blank): a run of them pushes what follows out of sight.
const UNSEEN = [[0x00, 0x08], [0x0b, 0x1f], [0x7f, 0xa0], [0xad, 0xad], [0x34f, 0x34f], [0x61c, 0x61c], [0x115f, 0x1160], [0x1680, 0x1680],
    [0x17b4, 0x17b5], [0x180b, 0x180f], [0x2000, 0x200f], [0x2028, 0x202f], [0x205f, 0x206f], [0x2800, 0x2800], [0x3000, 0x3000], [0x3164, 0x3164],
    [0xfe00, 0xfe0f], [0xfeff, 0xfeff], [0xffa0, 0xffa0], [0xfff0, 0xfffb], [0x1bca0, 0x1bca3], [0x1d173, 0x1d17a], [0xe0000, 0xe0fff]];
// One test for all of them, so that a text without any (nearly every one) is passed over at once: code is marked too.
const ANY_UNSEEN = new RegExp(`[${UNSEEN.map(([from, to]) => `\\u{${from.toString(16)}}-\\u{${to.toString(16)}}`).join("")}]`, "u");

/** A text with what cannot be seen made visible: such a character can make a command read as another one.
 *  Gives strings and { odd: "U+202E" }. A character beyond the first 65,536 is read whole, as its code point. */
export function visible(text) {
    if (!ANY_UNSEEN.test(text)) return text ? [text] : [];
    const out = [];
    let at = 0;
    for (let i = 0; i < text.length;) {
        const code = text.codePointAt(i), size = code > 0xffff ? 2 : 1;
        if (UNSEEN.some(([from, to]) => code >= from && code <= to)) {
            if (i > at) out.push(text.slice(at, i));
            out.push({ odd: "U+" + code.toString(16).toUpperCase().padStart(4, "0") });
            at = i + size;
        }
        i += size;
    }
    if (at < text.length) out.push(text.slice(at));
    return out;
}

/** An edit as the lines it took away and the lines it put there, with up to two unchanged lines around them:
 *  [sign, number, text] with sign " ", "-" or "+", numbered from `line`, the old text's first line in the file. */
export function difference({ line, old, new: text }) {
    const [a, b] = [old.split("\n"), text.split("\n")];
    let head = 0, tail = 0;
    while (head < Math.min(a.length, b.length) && a[head] === b[head]) head++;
    while (tail < Math.min(a.length, b.length) - head && a.at(-1 - tail) === b.at(-1 - tail)) tail++;
    const same = (from, to, shift) => a.slice(from, to).map((words, i) => [" ", line + from + i + shift, words]);
    return [...same(Math.max(0, head - 2), head, 0), ...a.slice(head, a.length - tail).map((words, i) => ["-", line + head + i, words]),
        ...b.slice(head, b.length - tail).map((words, i) => ["+", line + head + i, words]), ...same(a.length - tail, Math.min(a.length, a.length - tail + 2), b.length - a.length)];
}

// Code's colours: comments, strings, numbers and a family's own words, found by one pattern a family. Not a
// parser: a string's inside is not read, and a word is coloured wherever it stands.
const words = list => `\\b(?:${list.trim().split(/\s+/).join("|")})\\b`;
const QUOTED = { '"': '"(?:\\\\.|[^"\\\\\\n])*"?', "'": "'(?:\\\\.|[^'\\\\\\n])*'?", "`": "`(?:\\\\[^]|[^`\\\\])*`?", '"""': '"""[^]*?(?:"""|$)', "'''": "'''[^]*?(?:'''|$)", char: "'(?:\\\\.[^']{0,8}|[^'\\\\\\n])'" };
const SLASHES = "\\/\\/[^\\n]*|\\/\\*[^]*?(?:\\*\\/|$)", HASH = "(?<![^\\s;(])#[^\\n]*", NUMBER = "\\b\\d[\\w.]*";
const family = (comment, quotes, known, more = "") => new RegExp(`(?<c>${comment})|(?<s>${quotes.map(q => QUOTED[q]).join("|")})|(?<n>${NUMBER})|(?<k>${known}${more})`, "g");
// A shell's colours: besides its comments, strings, numbers and own words, its variables ("v"), its flags (coloured as
// numbers are), and the command that begins a line or a part of one (after a pipe, ;, &&, a parenthesis or such a word
// as `then` and `do`), as "f". A word followed by = is a variable being set, not a command. `start`: what may stand
// before a command; `word`: a command's characters; `ends`: what may follow it.
const shell = ({ comment, quotes, variable, flag, known, start, word, ends, flags = "gm" }) => new RegExp(`(?<c>${comment})|(?<s>${quotes.map(q => QUOTED[q]).join("|")})`
    + `|(?<v>${variable})|(?<n>${flag}|${NUMBER})|(?<k>${known})|(?<f>(?<=${start})${word}(?=${ends}))`, flags);
const FAMILIES = {
    js: family(SLASHES, ['"', "'", "`"], words("async await break case catch class const continue default delete do else export extends false finally for from function if import in instanceof let new null of return static super switch this throw true try typeof undefined var void while yield interface type enum implements readonly declare namespace as")),
    py: family(HASH, ['"""', "'''", '"', "'"], words("and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield match case self")),
    rust: family(SLASHES, ['"', "char"], words("as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while")),
    c: family(SLASHES, ['"', "'"], words("auto bool break case catch char class const constexpr continue default defer delete do double else enum extern false final float for func go goto if import inline int interface long namespace new nil null nullptr override package private protected public return short signed sizeof static struct switch template this throw true try typedef union unsigned using var virtual void volatile while"), "|#\\s*(?:include|define|ifdef|ifndef|endif|pragma|if|else)\\b"),
    // Bash and its kin: a console's prompt ("$ ") may stand before a line's command.
    sh: shell({ comment: HASH, quotes: ['"', "'"], variable: "\\$(?:\\{[^}\\n]*\\}?|[A-Za-z_]\\w*|[0-9@#?$!*-])", flag: "(?<=[\\s(])--?[A-Za-z][\\w-]*",
        known: words("if then else elif fi for in do done while until case esac function return exit export local readonly set unset shift source"),
        start: "^[ \\t]*(?:\\$[ \\t]+)?|[|&;(`][ \\t]*|\\b(?:then|do|else|elif|sudo|time|exec|xargs|env|nohup|command)[ \\t]+", word: "[A-Za-z_.~/][\\w.~/:\\\\+-]*", ends: "[ \\t;|&)]|$" }),
    // PowerShell: its block comments, its variables of a scope ($env:PATH), a cmdlet's parameters as flags; its words in any
    // case. Its prompt ("PS C:\> ") is no command.
    ps: shell({ comment: "<#[^]*?(?:#>|$)|(?<![^\\s;(])#[^\\n]*", quotes: ['"', "'"], variable: "\\$(?:\\{[^}\\n]*\\}?|[A-Za-z_]\\w*(?::[A-Za-z_]\\w*)?|[_?$^])", flag: "(?<=\\s)-[A-Za-z][\\w-]*",
        known: words("begin break catch class continue do else elseif end exit filter finally for foreach function if in param process return switch throw trap try until using while"),
        start: "^[ \\t]*(?:PS[^\\n>]*>[ \\t]*)?|[|;({][ \\t]*|&[ \\t]+", word: "(?!PS\\b[^\\n>]*>)[A-Za-z_.~\\\\/][\\w.~\\\\/:-]*", ends: "[ \\t;|)}]|$", flags: "gmi" }),
    // cmd's batch files: REM and :: as comments, %VAR%, %%i and !VAR! as variables, /S as a flag; its words in any case.
    cmd: shell({ comment: "(?<=^[ \\t]*@?)(?:rem\\b[^\\n]*|::[^\\n]*)", quotes: ['"'], variable: "%%~?[A-Za-z]|%~?\\d|%[A-Za-z_][\\w:~,.=-]*%|![A-Za-z_]\\w*!", flag: "(?<=\\s)(?:\\/[A-Za-z?][\\w:]*|--?[A-Za-z][\\w-]*)",
        known: words("if else for in do goto call exit not exist defined errorlevel equ neq lss leq gtr geq setlocal endlocal enabledelayedexpansion off"),
        start: "^[ \\t]*@?|[|&(][ \\t]*|\\b(?:do|else)[ \\t]+", word: "[A-Za-z_.\\\\][\\w.\\\\:-]*", ends: "[ \\t|&)<>]|$", flags: "gmi" }),
    json: family("(?!)", ['"'], words("true false null")),
    html: family("<!--[^]*?(?:-->|$)", ['"', "'"], "<\\/?[A-Za-z][\\w:-]*|\\/?>"),
    css: family("\\/\\*[^]*?(?:\\*\\/|$)", ['"', "'"], "@[\\w-]+|![a-z]+"),
};
const NAMES = { js: "js javascript jsx mjs cjs ts typescript tsx", py: "py python", rust: "rs rust", c: "c h cpp c++ cc cxx hpp java cs csharp c# go kotlin kt swift", sh: "sh bash shell zsh console terminal", ps: "ps1 powershell pwsh psm1", cmd: "cmd bat batch", json: "json jsonc", html: "html htm xml svg vue", css: "css scss less" };
const FAMILY = Object.fromEntries(Object.entries(NAMES).flatMap(([name, langs]) => langs.split(" ").map(lang => [lang, FAMILIES[name]])));

/** Code as pieces to colour: [kind, text] with kind "c" (a comment), "s" (a string), "n" (a number, or a shell's flag), "k"
 *  (one of the language's words), in a shell "f" (a command) and "v" (a variable), or "" (the rest). `lang` is a fence's word or a file's ending; one that is not known gives
 *  the code as one plain piece. */
export function paint(code, lang) {
    const pattern = FAMILY[String(lang ?? "").toLowerCase().replace(/^.*\./, "")], out = [];
    let at = 0;
    for (const m of pattern ? code.matchAll(pattern) : []) {
        if (m.index > at) out.push(["", code.slice(at, m.index)]);
        out.push([Object.keys(m.groups).find(kind => m.groups[kind] !== undefined), m[0]]);
        at = m.index + m[0].length;
    }
    if (at < code.length) out.push(["", code.slice(at)]);
    return out;
}

/** A call's arguments as far as they have been written: the text of a JSON object that may end anywhere, also
 *  inside a string or one of its escapes. Gives its members read so far: strings (the last one as far as it
 *  goes), numbers, true, false and null. A member of another kind ends the reading. With it the page shows a
 *  file's content while the model is still writing the call. */
export function partial(json) {
    const out = {};
    let i = json.indexOf("{") + 1;
    const space = () => { while (i < json.length && /\s/.test(json[i])) i++; };
    const string = () => { // from an opening quote: [the text up to the closing quote or the end, whether it was closed]
        let text = "";
        for (i++; i < json.length && json[i] !== '"'; i++) {
            if (json[i] !== "\\") { text += json[i]; continue; }
            const next = json[++i];
            if (next === "u") {
                if (i + 4 >= json.length) { i = json.length; break; }
                text += String.fromCharCode(parseInt(json.slice(i + 1, i + 5), 16));
                i += 4;
            } else if (next !== undefined) text += { n: "\n", t: "\t", r: "\r", b: "\b", f: "\f" }[next] ?? next;
        }
        return [text, json[i++] === '"'];
    };
    while (i > 0) {
        space();
        if (json[i] !== '"') break;
        const [name, named] = string();
        space();
        if (!named || json[i++] !== ":") break;
        space();
        if (json[i] === '"') {
            const [text, whole] = string();
            out[name] = text;
            if (!whole) break;
        } else {
            const plain = /^(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)/.exec(json.slice(i, i + 40));
            if (!plain) break;
            out[name] = JSON.parse(plain[1]);
            i += plain[1].length;
        }
        space();
        if (json[i++] !== ",") break;
    }
    return out;
}
