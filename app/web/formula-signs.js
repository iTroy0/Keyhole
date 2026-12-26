// What formula.js knows of LaTeX by name: signs, functions, accents, brackets, spaces and alphabets. Each list is read as
// pairs, a command's name and the sign it stands for.
const pairs = text => Object.fromEntries(text.trim().split(/\s+/).flatMap((word, i, all) => (i % 2 ? [] : [[word, all[i + 1]]])));

/** Letters: Greek and the few signs that stand as a letter does. The capitals and what is named in UPRIGHT are not slanted. */
export const LETTERS = pairs(`alpha α beta β gamma γ delta δ epsilon ϵ varepsilon ε zeta ζ eta η theta θ vartheta ϑ iota ι kappa κ varkappa ϰ lambda λ mu μ nu ν xi ξ
    omicron ο pi π varpi ϖ rho ρ varrho ϱ sigma σ varsigma ς tau τ upsilon υ phi ϕ varphi φ chi χ psi ψ omega ω Gamma Γ Delta Δ Theta Θ Lambda Λ Xi Ξ Pi Π Sigma Σ
    Upsilon Υ Phi Φ Psi Ψ Omega Ω infty ∞ partial ∂ nabla ∇ emptyset ∅ varnothing ∅ hbar ℏ ell ℓ Re ℜ Im ℑ aleph ℵ beth ℶ wp ℘ forall ∀ exists ∃ nexists ∄ angle ∠
    measuredangle ∡ triangle △ square □ Box □ blacksquare ■ diamond ⋄ Diamond ◇ clubsuit ♣ diamondsuit ♢ heartsuit ♡ spadesuit ♠ top ⊤ bot ⊥ prime ′ degree ° checkmark ✓
    imath ı jmath ȷ eth ð complement ∁ surd √ flat ♭ sharp ♯ natural ♮ pounds £ euro € yen ¥ copyright © S § P ¶`);
export const UPRIGHT = /[^α-ωϑϕϖϰϱϵ∂ℓıȷ]/u;

/** Operators and relations. How far each keeps from what stands beside it is the browser's own table. */
export const OPERATORS = pairs(`times × div ÷ cdot ⋅ pm ± mp ∓ ast ∗ star ⋆ circ ∘ bullet ∙ oplus ⊕ ominus ⊖ otimes ⊗ oslash ⊘ odot ⊙ wedge ∧ land ∧ vee ∨ lor ∨ cap ∩ cup ∪ uplus ⊎
    sqcap ⊓ sqcup ⊔ setminus ∖ smallsetminus ∖ wr ≀ amalg ⨿ dagger † ddagger ‡ ltimes ⋉ rtimes ⋊ triangleleft ◁ triangleright ▷ neg ¬ lnot ¬
    leq ≤ le ≤ leqslant ⩽ geq ≥ ge ≥ geqslant ⩾ neq ≠ ne ≠ ll ≪ gg ≫ lll ⋘ ggg ⋙ approx ≈ equiv ≡ sim ∼ simeq ≃ cong ≅ propto ∝ asymp ≍ doteq ≐ triangleq ≜ coloneqq ≔ lt < gt >
    prec ≺ succ ≻ preceq ⪯ succeq ⪰ lesssim ≲ gtrsim ≳ approxeq ≊ in ∈ notin ∉ ni ∋ subset ⊂ supset ⊃ subseteq ⊆ supseteq ⊇ subsetneq ⊊ supsetneq ⊋ nsubseteq ⊈ sqsubseteq ⊑ sqsupseteq ⊒
    mid ∣ nmid ∤ parallel ∥ nparallel ∦ perp ⟂ vdash ⊢ dashv ⊣ models ⊨ vDash ⊨ Vdash ⊩ bowtie ⋈ smile ⌣ frown ⌢ therefore ∴ because ∵ colon :
    to → rightarrow → gets ← leftarrow ← leftrightarrow ↔ Rightarrow ⇒ Leftarrow ⇐ Leftrightarrow ⇔ implies ⟹ impliedby ⟸ iff ⟺ mapsto ↦ longrightarrow ⟶ longleftarrow ⟵ longleftrightarrow ⟷
    Longrightarrow ⟹ Longleftarrow ⟸ Longleftrightarrow ⟺ longmapsto ⟼ uparrow ↑ downarrow ↓ updownarrow ↕ Uparrow ⇑ Downarrow ⇓ Updownarrow ⇕ nearrow ↗ searrow ↘ swarrow ↙ nwarrow ↖
    hookrightarrow ↪ hookleftarrow ↩ rightharpoonup ⇀ leftharpoonup ↼ rightleftharpoons ⇌ leftrightharpoons ⇋ rightsquigarrow ⇝ twoheadrightarrow ↠ rightleftarrows ⇄ nrightarrow ↛ nRightarrow ⇏
    ldots … dots … dotsc … dotso … dotsb ⋯ dotsm ⋯ dotsi ⋯ cdots ⋯ vdots ⋮ ddots ⋱`);
/** Signs that carry their limits over and under them in a formula of its own, and beside them in a line. */
export const LARGE = pairs(`sum ∑ prod ∏ coprod ∐ bigcup ⋃ bigcap ⋂ bigsqcup ⨆ bigvee ⋁ bigwedge ⋀ bigoplus ⨁ bigotimes ⨂ bigodot ⨀ biguplus ⨄`);
export const INTEGRALS = pairs(`int ∫ iint ∬ iiint ∭ oint ∮ oiint ∯ smallint ∫`);

/** Functions by their names; those of LIMITS carry what stands under them there. */
export const FUNCTIONS = new Set(`sin cos tan cot sec csc sinh cosh tanh coth arcsin arccos arctan log ln lg exp det dim ker deg gcd lcm hom arg Pr max min sup inf lim limsup liminf argmax argmin`.split(" "));
export const LIMITS = new Set(`det gcd Pr max min sup inf lim limsup liminf argmax argmin`.split(" "));
export const NAMED = { limsup: "lim sup", liminf: "lim inf", argmax: "arg max", argmin: "arg min" };

/** A sign over what it is said of; `wide` ones stretch over all of it. */
export const ACCENTS = { hat: "^", check: "ˇ", tilde: "˜", acute: "´", grave: "`", dot: "˙", ddot: "¨", dddot: "⃛", breve: "˘", bar: "¯", vec: "→", mathring: "˚" };
export const WIDE = { widehat: "^", widetilde: "~", overrightarrow: "→", overleftarrow: "←", overleftrightarrow: "↔", overbrace: "⏞", overbracket: "⎴" };
export const UNDER = { underbrace: "⏟", underbracket: "⎵", underrightarrow: "→", underleftarrow: "←" };
export const LONG_ARROWS = { xrightarrow: "→", xleftarrow: "←", xleftrightarrow: "↔", xRightarrow: "⇒", xLeftarrow: "⇐", xmapsto: "↦" };

/** Brackets by name, for \left, \right, \big and by themselves. */
export const BRACKETS = { "{": "{", "}": "}", "|": "‖", lbrace: "{", rbrace: "}", lbrack: "[", rbrack: "]", langle: "⟨", rangle: "⟩", lfloor: "⌊", rfloor: "⌋", lceil: "⌈", rceil: "⌉", lvert: "|", rvert: "|", vert: "|",
    lVert: "‖", rVert: "‖", Vert: "‖", lgroup: "⟮", rgroup: "⟯", backslash: "\\", uparrow: "↑", downarrow: "↓", updownarrow: "↕", Uparrow: "⇑", Downarrow: "⇓" };
export const OPENS = "([{⟨⌊⌈⟮", CLOSES = ")]}⟩⌋⌉⟯";

/** Spaces, in em. */
export const SPACES = { ",": 0.1667, thinspace: 0.1667, ":": 0.2222, ">": 0.2222, medspace: 0.2222, ";": 0.2778, thickspace: 0.2778, " ": 0.3333, "~": 0.3333, "!": -0.1667, negthinspace: -0.1667, enspace: 0.5, enskip: 0.5, quad: 1, qquad: 2 };

/** Commands that say nothing of the formula's own: how it is set, numbered or referred to. */
export const IGNORED = new Set(`nonumber notag displaylimits hfill hline allowbreak nobreak noindent centering strut mathstrut relax`.split(" "));

// The alphabets of mathematics: where the letters, the digits and Greek of each begin among Unicode's own (U+1D400 on), and the
// letters that stand elsewhere.
const ALPHABETS = { bf: [0x1d400, 0x1d7ce, 0x1d6a8], bi: [0x1d468, 0x1d7ce, 0x1d71c], cal: [0x1d49c], bcal: [0x1d4d0], frak: [0x1d504], bb: [0x1d538, 0x1d7d8], sf: [0x1d5a0, 0x1d7e2], tt: [0x1d670, 0x1d7f6] };
const ELSEWHERE = { cal: pairs("B ℬ E ℰ F ℱ H ℋ I ℐ L ℒ M ℳ R ℛ e ℯ g ℊ o ℴ"), frak: pairs("C ℭ H ℌ I ℑ R ℜ Z ℨ"), bb: pairs("C ℂ H ℍ N ℕ P ℙ Q ℚ R ℝ Z ℤ") };
/** Which of them a command asks for: "rm" is upright, "it" slanted as letters are. */
export const FONTS = { mathrm: "rm", rm: "rm", textrm: "rm", mathnormal: "it", mathit: "it", it: "it", mathbf: "bf", bf: "bf", bold: "bf", boldsymbol: "bi", bm: "bi", pmb: "bi", mathcal: "cal", cal: "cal", mathscr: "cal", mathfrak: "frak", frak: "frak",
    mathbb: "bb", Bbb: "bb", mathsf: "sf", sf: "sf", mathtt: "tt", tt: "tt" };
/** A letter or digit in one of the alphabets; one it does not have stays as it is. */
export function lettered(sign, font) {
    const of = ALPHABETS[font], code = sign.charCodeAt(0);
    if (!of || sign.length > 1) return sign;
    if (ELSEWHERE[font]?.[sign]) return ELSEWHERE[font][sign];
    if (/[A-Z]/.test(sign)) return String.fromCodePoint(of[0] + code - 65);
    if (/[a-z]/.test(sign)) return String.fromCodePoint(of[0] + 26 + code - 97);
    if (/[Α-ΡΣ-Ωα-ω]/.test(sign) && of[2]) return String.fromCodePoint(of[2] + code - 0x391 - (code >= 0x3b1 ? 6 : 0));
    return /\d/.test(sign) && of[1] ? String.fromCodePoint(of[1] + code - 48) : sign;
}
