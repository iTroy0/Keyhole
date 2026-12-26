// Formulas in a reply: which of a text's marks hold one (web/text.js), and what of LaTeX is read into the browser's own
// elements (web/formula.js). No engine, no window:  node app/tests/formulas.mjs
import assert from "node:assert/strict";
import { formula } from "../web/formula.js";
import { inline, parse } from "../web/text.js";

const T = String.raw;
/** A tree in short: the elements' names without their m, the children between brackets. */
const short = n => (typeof n === "string" ? n : `${n.m === "mrow" ? "" : n.m.slice(1)}(${n.k.map(short).join(" ")})`);
const read = tex => { const tree = formula(tex); return tree && short(tree); };

// 1. What a formula's marks hold, in a line: the four kinds of marks, inside other marks, and beside the text around them.
const maths = text => inline(text).filter(part => part.t === "math").map(part => part.tex);
assert.deepStrictEqual(inline(T`so \(x + 1\), \[y^2\] and $z$.`), ["so ", { t: "math", tex: "x + 1", written: T`\(x + 1\)` }, ", ", { t: "math", tex: "y^2", written: T`\[y^2\]`, own: true }, " and ", { t: "math", tex: "z", written: "$z$" }, "."]);
assert.deepStrictEqual(inline("**bold $a_1$** and `$x$`"), [{ t: "b", inl: ["bold ", { t: "math", tex: "a_1", written: "$a_1$" }] }, " and ", { t: "code", text: "$x$" }]);
assert.deepStrictEqual([maths(T`the $n$th of $x_1$, $x_2$ and $$a^b$$`), maths(T`$\{a_1, b\}$ \$5 $O(n \log n)$`), maths("$x_a$_b_")], [["n", "x_1", "x_2", "a^b"], [T`\{a_1, b\}`, T`O(n \log n)`], ["x_a"]]);
// Amounts of money, variables of a shell, words, patterns and a formula that never closes are none.
for (const text of ["it costs $5 and $10, or US$100", "$5-$10", "from $20 to $30 a month, $x", "$HOME/$USER", "$ and $", "a \\(see below\\) b", "\\(.*\\)", "\\(x + 1", "$$", "$x + $5"]) assert.deepStrictEqual(maths(text), [], text);
assert.deepStrictEqual([inline(T`\[not a link\](u) \$5 \*`), inline(T`\(see\)`)], [["[not a link](u) $5 *"], [T`\(see\)`]]); // as it was read before

// 2. A formula with lines of its own, whose lines are no list, no quote and no heading; its marks alone on a line or not; in a list; an
// environment without marks; the full stop behind it.
const own = (tex, written) => ({ t: "math", tex, written });
assert.deepStrictEqual(parse(T`so
$$
a = 1
- b
> 2
$$
then`), [{ t: "p", inl: ["so"] }, own("a = 1\n- b\n> 2", "$$\na = 1\n- b\n> 2\n$$"), { t: "p", inl: ["then"] }]);
assert.deepStrictEqual(parse(T`\[ x = 1 \].`), [own(" x = 1 .", T`\[ x = 1 \].`)]);
assert.deepStrictEqual(parse("1. one:\n   $$x^2$$\n2. two"), [{ t: "ol", start: 1, items: [[{ t: "p", inl: ["one:"] }, own("x^2", "$$x^2$$")], [{ t: "p", inl: ["two"] }]] }]);
assert.deepStrictEqual(parse(T`\begin{align*}
a &= b
\end{align*}`).map(b => [b.t, b.tex]), [["math", T`\begin{align*}a &= b\end{align*}`]]);
assert.deepStrictEqual(parse("$$x^2$$ is a square").map(b => [b.t, b.inl[0].tex, b.inl[0].own]), [["p", "x^2", true]]);
// Still being written: as it is until it closes, or until an empty line says that it was none.
assert.deepStrictEqual(parse("so\n$$\n- a"), [{ t: "p", inl: ["so"] }, { t: "math", written: "$$\n- a", open: true }]);
assert.deepStrictEqual(parse("$$ later\n\nwords").map(b => b.t), ["p", "p"]);
// At every length of a reply the text is read, and none of it is lost.
const reply = T`You have \(x^2\) and:

\[ \frac{a}{b} = \sqrt{2} \]

| a | $\pi$ |
|---|---|
| 1 | $$x$$ |

- $\alpha$ costs $5
  \begin{align} a &= b \\ c &= d \end{align}`;
for (let n = 0; n <= reply.length; n++) for (const block of parse(reply.slice(0, n))) if (block.t === "math" && !block.open) formula(block.tex, true);

// 3. What is read of LaTeX.
assert.deepStrictEqual([T`\frac{-b \pm \sqrt{b^2 - 4ac}}{2a}`, T`x^{10}_1`, "x^10", "f''(x)", T`\sum_{i=1}^n i`, T`\int_0^1 x`, T`\lim_{x \to 0} x`, T`\sqrt[3]{x}`, T`\frac12`, T`\hat{x}_1`].map(read), [
    "ath(frac((o(−) i(b) o(±) sqrt((sup(i(b) n(2)) o(−) n(4) i(a) i(c)))) (n(2) i(a))))", "ath(subsup(i(x) n(1) n(10)))", "ath(sup(i(x) n(1)) n(0))", "ath(sup(i(f) o(′′)) o(() i(x) o()))",
    "ath(underover(o(∑) (i(i) o(=) n(1)) i(n)) i(i))", "ath(subsup(o(∫) n(0) n(1)) i(x))", "ath(under(o(lim) (i(x) o(→) n(0))) space() i(x))", "ath(root(i(x) n(3)))", "ath(frac(n(1) n(2)))", "ath(sub(over(i(x) o(^)) n(1)))"]);
assert.deepStrictEqual([T`\left(\frac{1}{2}\right)^n`, T`\left.x\right|_0`, T`\begin{pmatrix} 1 & 2 \\ 3 & 4 \\ \end{pmatrix}`, T`\begin{cases} 1 & \text{if $x > 0$} \\ 2 \end{cases}`, T`a = 1 \\ b = 2`, T`\binom{n}{k}`].map(read), [
    "ath(sup((o(() frac(n(1) n(2)) o())) i(n)))", "ath(sub((i(x) o(|)) n(0)))", "ath((o(() table(tr(td(n(1)) td(n(2))) tr(td(n(3)) td(n(4)))) o())))",
    "ath((o({) table(tr(td(n(1)) td((text(if\u00a0) (i(x) o(>) n(0))))) tr(td(n(2))))))", "ath(table(tr(td(i(a) o(=) n(1))) tr(td(i(b) o(=) n(2)))))", "ath((o(() frac(i(n) i(k)) o())))"].map(s => s.replace("(i(x) o(>) n(0))", "i(x) o(>) n(0)")));
assert.deepStrictEqual([T`\mathbb{R} \mathbf{x1} \mathcal{L} \boldsymbol{\alpha\Omega}`, T`\not= \not\in`, T`1{,}000 + 2,500.5 + .5`, T`50\% \$5 \{a\} \|`, T`\text{a \& b}`, T`\operatorname{arg\,max}_x`].map(read), [
    "ath(i(ℝ) (i(𝐱) n(𝟏)) i(ℒ) (i(𝜶) i(𝜴)))", "ath(o(≠) o(∉))", "ath(n(1,000) o(+) n(2,500.5) o(+) n(.5))", "ath(n(50) i(%) i($) n(5) o({) i(a) o(}) o(‖))", "ath(text(a & b))", "ath(sub(i(arg\u00a0max) i(x)))"]);
// A minus in front keeps close to its number and one between two has room; a function's name keeps its distance from a letter.
const forms = tex => formula(tex).k.filter(n => n.m === "mo").map(n => n.a?.form ?? "");
assert.deepStrictEqual([forms("-x - y"), forms("a = -1"), forms("(-1, -2)"), forms("|-3| - 1")], [["prefix", ""], ["", "prefix"], ["", "prefix", "", "prefix", ""], ["", "prefix", "", ""]]);
assert.deepStrictEqual([T`2\sin x`, T`\sin(x)`, T`\log_2 n`].map(tex => formula(tex).k.map(n => n.m)), [["mn", "mspace", "mi", "mspace", "mi"], ["mi", "mo", "mi", "mo"], ["msub", "mspace", "mi"]]);
assert.deepStrictEqual([formula("x", true).a, formula(" x ").a], [{ display: "block", alttext: "x" }, { alttext: "x" }]);

// 4. What cannot be read whole gives nothing, and the page shows it as it was written: unknown commands, names that every object
// has, what does not close or stands where it cannot, what is too long or too deep.
for (const tex of [T`\ce{H2O}`, T`\constructor`, T`\begin{toString}x\end{toString}`, T`\frac{1}{2`, T`\frac{1}`, "x^2^3", "x^", "}", "{x", T`\left(x`, T`\left x\right)`, T`\begin{cases}x\end{matrix}`, T`\begin{cases}x`, T`\end{cases}`, "a # b", "\\", "", "  ", T`{a & b}`, T`\def\x{1}`,
    T`\href{javascript:alert(1)}{x}`, "x".repeat(6001), "{".repeat(60) + "x" + "}".repeat(60), T`\sqrt`.repeat(900) + "x"]) assert.strictEqual(formula(tex), null, tex.slice(0, 60));
// Whatever the text, the elements and their attributes are the file's own.
const seen = new Set(), walk = n => { if (typeof n === "string") return; seen.add(n.m); Object.keys(n.a ?? {}).forEach(a => seen.add("@" + a)); n.k.forEach(walk); };
for (const tex of [T`<img src=x onerror=alert(1)>`, T`\text{<script>alert(1)</script>}`, T`\textcolor{red" onclick="x}{y}`, T`\hspace{1em}\color{x}y`, T`\begin{array}{l" onclick=} x \end{array}`]) walk(formula(tex) ?? "");
assert.deepStrictEqual([...seen].filter(name => !/^(m[a-z]+|@(alttext|form|class|stretchy|lspace|rspace|mathvariant|width|displaystyle))$/.test(name)), []);
console.log("the formulas of a reply are read");
