// A formula of LaTeX as the elements of MathML, which the window's browser draws by itself, with no library and no font of
// ours. The elements are plain data here ({ m: name, a: attributes, k: children }), so that the host's self-check runs this
// in Node; ui/blocks.js makes nodes of them. Every name and attribute is from this file, and what the model wrote becomes
// text alone. A command that is not known, or a bracket that does not close, gives null: the page then shows what was written.
import { ACCENTS, BRACKETS, CLOSES, FONTS, FUNCTIONS, IGNORED, INTEGRALS, LARGE, LETTERS, LIMITS, LONG_ARROWS, NAMED, OPENS, OPERATORS, SPACES, UNDER, UPRIGHT, WIDE, lettered } from "./formula-signs.js";

const MOST = 6000, DEEP = 40;
const FAILED = new Error("not a formula this file reads");
const fail = () => { throw FAILED; };
const has = (names, name) => Object.hasOwn(names, name); // a command may be called as an object's own parts are

const node = (m, kids, a) => ({ m, ...(a && { a }), k: Array.isArray(kids) ? kids : [kids] });
const row = kids => (kids.length === 1 ? kids[0] : node("mrow", kids));
const ord = n => ({ n, c: "ord" });
const space = em => ({ n: node("mspace", [], { width: `${em}em` }), c: "space" });
const thin = () => space(0.1667).n;
/** A bracket as tall as what stands inside it. */
const fence = (sign, form) => node("mo", sign, { form, stretchy: "true", lspace: "0", rspace: "0" });
/** A bracket by itself, as tall as a line. */
const bracket = sign => (sign === "|" || sign === "‖" ? { n: node("mo", sign, { stretchy: "false", lspace: "0", rspace: "0" }), c: "bar" }
    : { n: node("mo", sign, { stretchy: "false" }), c: OPENS.includes(sign) ? "open" : CLOSES.includes(sign) ? "close" : "op" });
const over = (of, sign, wide) => node("mover", [of, node("mo", sign, { stretchy: String(wide) })], { accent: "true" });

/** A row's atoms with what stands between them: a plus or minus with nothing before it that it could join keeps close to what
 *  follows, and a function's name keeps a thin space from a letter or number beside it. */
function spaced(items) {
    const out = [];
    let bars = 0;
    items.forEach(({ n, c }, at) => {
        const before = items[at - 1]?.c;
        if (c === "sign" && n.m === "mo" && (!before || ["op", "sign", "open", "punct", "fn", "large"].includes(before) || (before === "bar" && bars % 2))) n = { ...n, a: { ...n.a, form: "prefix" } };
        if (c === "bar") bars++;
        if ((c === "fn" && ["ord", "close", "fn"].includes(before)) || (c === "ord" && before === "fn")) out.push(thin());
        out.push(n);
    });
    return out;
}

const SIZES = { big: 1.2, Big: 1.8, bigg: 2.4, Bigg: 3 };
const STYLES = { displaystyle: { displaystyle: "true" }, textstyle: { displaystyle: "false" }, scriptstyle: { displaystyle: "false", scriptlevel: "1" }, scriptscriptstyle: { displaystyle: "false", scriptlevel: "2" } };
const NEGATED = { "=": "≠", "∈": "∉", "⊂": "⊄", "⊆": "⊈", "≡": "≢", "∃": "∄", "∣": "∤", "∥": "∦", "<": "≮", ">": "≯", "≤": "≰", "≥": "≱", "∼": "≁", "≈": "≉" };
/** An environment: the brackets round it, how its columns stand ("rl": right and left in turn), whether its rows are set as formulas of their own. */
const TABLES = {
    matrix: ["", "", "c"], smallmatrix: ["", "", "c"], pmatrix: ["(", ")", "c"], bmatrix: ["[", "]", "c"], Bmatrix: ["{", "}", "c"], vmatrix: ["|", "|", "c"], Vmatrix: ["‖", "‖", "c"],
    cases: ["{", "", "l"], dcases: ["{", "", "l", true], rcases: ["", "}", "l"], array: ["", "", ""], subarray: ["", "", ""],
    aligned: ["", "", "rl", true], align: ["", "", "rl", true], split: ["", "", "rl", true], eqnarray: ["", "", "rcl", true], alignedat: ["", "", "rl", true], alignat: ["", "", "rl", true], flalign: ["", "", "rl", true],
    gathered: ["", "", "c", true], gather: ["", "", "c", true], equation: ["", "", "c", true], multline: ["", "", "c", true], displaymath: ["", "", "c", true],
};

function table(rows, columns, display) {
    const of = j => columns[j % columns.length] || "c";
    return node("mtable", rows.map(cells => node("mtr", cells.map((cell, j) => node("mtd", cell, { class: `tex-${of(j)}` })))), { ...(display && { displaystyle: "true" }), class: `tex-table${display && columns.startsWith("r") ? " tex-aligned" : ""}` });
}

/** The formula `tex` (what stands between its marks) as a tree, `display`: on a line of its own. Null where it cannot be read whole. */
export function formula(tex, display = false) {
    if (tex.length > MOST) return null;
    let i = 0, deep = 0, font = "", stopping = [];

    const blank = () => { while (i < tex.length && /\s/.test(tex[i])) i++; };
    /** The next token: a command with its backslash, or one sign. "" at the end. */
    const peek = () => {
        blank();
        if (i >= tex.length) return "";
        return tex[i] === "\\" ? /^\\(?:[A-Za-z]+|[^]|$)/.exec(tex.slice(i, i + 40))[0] : String.fromCodePoint(tex.codePointAt(i));
    };
    const take = () => { const t = peek(); i += t.length; return t; };
    /** What stands between the braces that follow, as it is written. */
    const raw = () => {
        if (take() !== "{") fail();
        const from = i;
        for (let open = 1; i < tex.length; i++) {
            if (tex[i] === "\\") i++;
            else if (tex[i] === "{") open++;
            else if (tex[i] === "}" && !--open) return tex.slice(from, i++);
        }
        return fail();
    };
    const plain = text => text.replace(/\\(?:text(?:bf|it|rm|sf|tt|normal)|mathrm|emph)\{([^{}]*)\}/g, "$1").replace(/\\[,;: ]|~/g, "\u00a0").replace(/\\([#$%&_{}])/g, "$1").replace(/^ +| +$/g, "\u00a0");
    /** Words in a formula, which may hold formulas again: \text{if $x > 0$}. */
    const words = text => {
        const parts = text.split(/(?<!\\)\$/);
        if (parts.length % 2 === 0) fail();
        return row(parts.flatMap((part, at) => {
            if (at % 2) return formula(part)?.k ?? fail();
            const said = plain(part);
            return said.includes("\\") ? fail() : said ? [node("mtext", said)] : [];
        }));
    };

    /** The atoms up to a token of `stops`, which is left. */
    const run = stops => {
        if (++deep > DEEP) fail();
        const [kept, outer, items] = [font, stopping, []];
        stopping = stops;
        for (let t; !stops.includes((t = peek()));) {
            if (["", "}", "&", "\\\\", "\\end", "\\right", "\\middle"].includes(t)) fail();
            const one = scripted();
            if (one) items.push(one);
        }
        [font, stopping] = [kept, outer];
        deep--;
        return spaced(items);
    };
    const group = () => { i++; const kids = run(["}"]); i++; return row(kids); };
    /** A command's argument: a group, or the one sign that follows. */
    const argument = () => {
        const t = peek();
        if (t === "{") return group();
        if (/^\d$/.test(t)) { i++; return node("mn", lettered(t, font)); }
        if (++deep > DEEP || ["", "}", "&", "\\\\", "^", "_"].includes(t)) fail();
        const n = atom()?.n ?? fail();
        deep--;
        return n;
    };
    const inFont = (which, read) => { const kept = font; font = which; const n = read(); font = kept; return n; };
    /** The bracket that \left, \right or \big is said of; "" for the full stop that stands for none. */
    const named = () => {
        const t = take(), sign = t[0] === "\\" ? (has(BRACKETS, t.slice(1)) ? BRACKETS[t.slice(1)] : fail()) : { ".": "", "<": "⟨", ">": "⟩" }[t] ?? t;
        return sign === "" || OPENS.includes(sign) || CLOSES.includes(sign) || "|‖/\\↑↓↕⇑⇓".includes(sign) ? sign : fail();
    };
    /** Rows of cells up to `end`, which is taken. */
    const rows = end => {
        const all = [[]];
        for (;;) {
            all.at(-1).push(run(["&", "\\\\", end]));
            const t = take();
            if (t === "&") continue;
            if (t !== "\\\\") break;
            if (tex[i] === "*") i++;
            i += /^\s*\[\s*-?[\d.]+\s*[a-z]{2}\s*\]/.exec(tex.slice(i, i + 24))?.[0].length ?? 0; // how far the next row keeps away
            all.push([]);
        }
        if (all.length > 1 && all.at(-1).every(cell => !cell.length)) all.pop();
        return all;
    };
    const environment = name => {
        const kind = name.replace(/\*$/, "");
        if (!has(TABLES, kind)) fail();
        let [open, close, columns, set] = TABLES[kind];
        i += /^\s*\[[tbclr]\]/.exec(tex.slice(i, i + 12))?.[0].length ?? 0;
        if (kind === "array" || kind === "subarray") columns = raw().replace(/[^lcr]/g, "") || "c";
        else if (kind.endsWith("at")) raw();
        const all = rows("\\end");
        if (raw() !== name) fail();
        const body = table(all, columns, set);
        return ord(open || close ? node("mrow", [open && fence(open, "prefix"), body, close && fence(close, "postfix")].filter(Boolean)) : body);
    };

    const COMMANDS = {
        frac: () => ord(node("mfrac", [argument(), argument()])),
        binom: () => ord(node("mrow", [fence("(", "prefix"), node("mfrac", [argument(), argument()], { linethickness: "0" }), fence(")", "postfix")])),
        sqrt: () => {
            if (peek() !== "[") return ord(node("msqrt", argument()));
            i++;
            const root = row(run(["]"]));
            i++;
            return ord(node("mroot", [argument(), root]));
        },
        text: () => ord(words(raw())),
        operatorname: () => {
            const limits = tex[i] === "*" && !!++i, name = plain(raw());
            return name.includes("\\") ? fail() : { n: limits ? node("mo", name, { form: "prefix", movablelimits: "true", lspace: "0", rspace: "0" }) : node("mi", name, { mathvariant: "normal" }), c: "fn", limits };
        },
        overline: () => ord(node("mrow", argument(), { class: "tex-over" })),
        underline: () => ord(node("mrow", argument(), { class: "tex-under" })),
        boxed: () => ord(node("mrow", argument(), { class: "tex-boxed" })),
        cancel: () => ord(node("mrow", argument(), { class: "tex-cancel" })),
        overset: () => { const above = argument(), of = argument(); return { n: node("mover", [of, above]), c: of.m === "mo" ? "op" : "ord" }; },
        underset: () => { const below = argument(), of = argument(); return { n: node("munder", [of, below]), c: of.m === "mo" ? "op" : "ord" }; },
        substack: () => { if (take() !== "{") fail(); return ord(table(rows("}"), "c")); },
        left: () => {
            const open = named(), kids = [];
            for (;;) {
                kids.push(...run(["\\right", "\\middle"]));
                if (take() === "\\right") break;
                kids.push(fence(named(), "infix"));
            }
            const close = named();
            return ord(node("mrow", [open && fence(open, "prefix"), ...kids, close && fence(close, "postfix")].filter(Boolean)));
        },
        begin: () => environment(raw()),
        not: () => { const one = atom(), sign = one?.n.k[0]; return typeof sign === "string" ? { ...one, n: { ...one.n, k: [NEGATED[sign] ?? sign + "\u0338"] } } : fail(); },
        pmod: () => ord(node("mrow", [space(1).n, node("mo", "(", { stretchy: "false" }), node("mi", "mod"), thin(), argument(), node("mo", ")", { stretchy: "false" })])),
        bmod: () => ({ n: node("mo", "mod", { form: "infix", lspace: "0.2222em", rspace: "0.2222em" }), c: "op" }),
        color: () => (raw(), null),
        label: () => (raw(), null),
        textcolor: () => (raw(), ord(argument())),
        tag: () => ord(node("mrow", [space(2).n, node("mtext", `(${plain(raw())})`)])),
        phantom: () => ord(node("mphantom", argument())),
        hspace: () => {
            const [, much, unit] = /^\s*(-?[\d.]+)\s*(em|ex|pt|cm|mm|in|mu)\s*$/.exec(raw()) ?? fail();
            return space(Math.max(-2, Math.min(10, much * { em: 1, ex: 0.45, pt: 0.09, cm: 2.6, mm: 0.26, in: 6.6, mu: 0.0556 }[unit])).toFixed(3));
        },
        mathop: () => ({ n: argument(), c: "fn", limits: true }),
        mathbin: () => ({ n: argument(), c: "op" }),
        mathord: () => ord(argument()),
    };
    const SAME = { dfrac: "frac", tfrac: "frac", cfrac: "frac", dbinom: "binom", tbinom: "binom", stackrel: "overset", fbox: "boxed", bcancel: "cancel", xcancel: "cancel", mod: "bmod", hphantom: "phantom", vphantom: "phantom",
        mathrel: "mathbin", mathinner: "mathord", smash: "mathord", textnormal: "text", textup: "text", textbf: "text", textit: "text", textsf: "text", texttt: "text", mbox: "text", hbox: "text", colorbox: "textcolor" };
    // Those that say how all behind them in their group is set, and take no argument.
    const SWITCHES = ["rm", "it", "bf", "sf", "tt", "cal"];

    const command = name => {
        if (!name) return fail();
        if (has(LETTERS, name)) return ord(node("mi", lettered(LETTERS[name], font), UPRIGHT.test(LETTERS[name]) ? { mathvariant: "normal" } : undefined));
        if (has(OPERATORS, name)) return { n: node("mo", OPERATORS[name], /dots/.test(name) ? { lspace: "0.1667em", rspace: "0.1667em" } : undefined), c: /dots/.test(name) ? "ord" : /[±∓]/.test(OPERATORS[name]) ? "sign" : "op" };
        if (has(LARGE, name)) return { n: node("mo", LARGE[name]), c: "large", limits: true };
        if (has(INTEGRALS, name)) return { n: node("mo", INTEGRALS[name]), c: "large" };
        if (FUNCTIONS.has(name)) {
            const limits = LIMITS.has(name), said = NAMED[name] ?? name;
            return { n: limits ? node("mo", said, { form: "prefix", movablelimits: "true", lspace: "0", rspace: "0" }) : node("mi", said), c: "fn", limits };
        }
        if (has(SPACES, name)) return space(SPACES[name]);
        if (has(BRACKETS, name)) return bracket(BRACKETS[name]);
        if (has(ACCENTS, name)) return ord(over(argument(), ACCENTS[name], false));
        if (has(WIDE, name)) return { ...ord(over(argument(), WIDE[name], true)), limits: name.startsWith("overb") };
        if (has(UNDER, name)) return { ...ord(node("munder", [argument(), node("mo", UNDER[name], { stretchy: "true" })], { accentunder: "true" })), limits: true };
        if (has(LONG_ARROWS, name)) {
            const arrow = node("mo", LONG_ARROWS[name], { stretchy: "true", minsize: "1.8em" }), room = n => node("mrow", n, { class: "tex-room" });
            let below = null;
            if (peek() === "[") { i++; below = row(run(["]"])); i++; }
            const above = room(argument());
            return { n: below ? node("munderover", [arrow, room(below), above]) : node("mover", [arrow, above]), c: "op" };
        }
        if (SWITCHES.includes(name)) { font = FONTS[name]; return null; }
        if (has(FONTS, name)) return ord(inFont(FONTS[name], argument));
        if (has(STYLES, name)) return ord(node("mstyle", run(stopping), STYLES[name]));
        if (IGNORED.has(name) || name === "/" || name === "-") return null;
        const big = /^(big|Big|bigg|Bigg)([lrm]?)$/.exec(name);
        if (big) {
            const sign = named(), size = `${SIZES[big[1]]}em`;
            return { n: node("mo", sign, { stretchy: "true", minsize: size, maxsize: size, lspace: "0", rspace: "0" }), c: { l: "open", r: "close", m: "op" }[big[2]] ?? bracket(sign).c };
        }
        if ("#$%&_".includes(name)) return ord(node("mi", name, { mathvariant: "normal" }));
        if (name === "\n") return space(0.3333);
        const known = SAME[name] ?? name;
        return has(COMMANDS, known) ? COMMANDS[known]() : fail();
    };

    /** One atom, taken; null for what draws nothing. */
    const atom = () => {
        const t = peek();
        if (t === "{") return ord(group());
        i += t.length;
        if (t[0] === "\\") return command(t.slice(1));
        if (/\d/.test(t) || (t === "." && /\d/.test(tex[i] ?? ""))) {
            i -= t.length;
            const [number] = /^(?:[1-9]\d{0,2}(?:(?:\{,\}|,)\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)/.exec(tex.slice(i, i + 80));
            i += number.length;
            return ord(node("mn", [...number.replaceAll("{,}", ",")].map(sign => lettered(sign, font)).join("")));
        }
        if (/[A-Za-z]/.test(t)) return ord(node("mi", lettered(t, font), font === "rm" ? { mathvariant: "normal" } : undefined));
        if (t === "+") return { n: node("mo", "+"), c: "sign" };
        if (t === "-" || t === "−") return { n: node("mo", "−"), c: "sign" };
        if (t === "±" || t === "∓") return { n: node("mo", t), c: "sign" };
        if (t === "*") return { n: node("mo", "∗"), c: "op" };
        if (t === "/") return { n: node("mo", "/", { lspace: "0", rspace: "0" }), c: "op" };
        if (t === "|" || OPENS.includes(t) || CLOSES.includes(t)) return bracket(t);
        if (t === "," || t === ";") return { n: node("mo", t), c: "punct" };
        if (t === "!") return { n: node("mo", t, { form: "postfix", lspace: "0", rspace: "0" }), c: "close" };
        if (t === "~") return space(0.3333);
        if (t === "$" || t === "#") return fail();
        if (/[.%?"@`]/.test(t)) return ord(node("mi", t, { mathvariant: "normal" }));
        if (Object.values(LARGE).includes(t)) return { n: node("mo", t), c: "large", limits: true };
        if (Object.values(INTEGRALS).includes(t)) return { n: node("mo", t), c: "large" };
        return /[\p{L}\p{N}\p{M}∞∂∇∅ℏ∀∃∠°]/u.test(t) ? ord(node("mi", t)) : { n: node("mo", t), c: "op" };
    };

    /** An atom with what is raised and lowered beside it, or stands over and under it. */
    const scripted = () => {
        const base = ["^", "_", "'"].includes(peek()) ? ord(node("mrow", [])) : atom();
        if (!base) return null;
        let { limits = false } = base, up = null, down = null, primes = 0;
        for (;;) {
            const t = peek();
            if (t === "'" || t === "’") { i++; primes++; }
            else if (t === "^" && !up) { i++; up = argument(); }
            else if (t === "_" && !down) { i++; down = argument(); }
            else if (t === "^" || t === "_") fail();
            else if (t === "\\limits" || t === "\\nolimits") { i += t.length; limits = t === "\\limits"; }
            else break;
        }
        if (primes) { const sign = node("mo", "′".repeat(primes), { lspace: "0", rspace: "0" }); up = up ? node("mrow", [sign, up]) : sign; }
        if (!up && !down) return base;
        const [below, above, both] = limits ? ["munder", "mover", "munderover"] : ["msub", "msup", "msubsup"];
        return { ...base, n: up && down ? node(both, [base.n, down, up]) : up ? node(above, [base.n, up]) : node(below, [base.n, down]) };
    };

    try {
        // Rows without an environment round them, as models write them: under one another, or by their &.
        const all = rows(""), [first] = all, body = all.length === 1 && first.length === 1 ? first[0] : [table(all, all.some(cells => cells.length > 1) ? "rl" : "c", true)];
        return body.length ? node("math", body, { ...(display && { display: "block" }), alttext: tex.trim() }) : null;
    } catch (e) {
        if (e === FAILED) return null;
        throw e;
    }
}
