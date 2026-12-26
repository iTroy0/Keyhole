#!/usr/bin/env node
// The reference PC's numbers (app/numbers.json) put into the pages that give them:
//
//   node docs/numbers.mjs           writes them into the pages
//   node docs/numbers.mjs --check   changes nothing; says which page gives another number, and exits with 1 (check.mjs runs it)
//
// A place is the page's own words with the numbers between them. Its words must stand in the page exactly once, so that a
// page whose words change cannot keep an old number unseen: mend the place here with the page.
import fs from 'node:fs';
import path from 'node:path';

const root = path.join(import.meta.dirname, '..');
const { keyhole, nemochonk, llamacpp } = JSON.parse(fs.readFileSync(path.join(root, 'app', 'numbers.json'), 'utf8'));
const { version, date } = keyhole;

const places = (n) => (x) => x.toLocaleString('en-US', { minimumFractionDigits: n, maximumFractionDigits: n });
const [whole, one, two] = [places(0), places(1), places(2)];
/** A file's numbers here (`k`) and llama.cpp's on it (`l`), by the end of its word. */
const file = (id) => ({ k: keyhole.files[`qwen4-35b-${id}`], l: llamacpp.files[`qwen4-35b-${id}`] });
const [xs, q4, q5, q6] = ['iq4xs', 'q4kxl', 'q5km', 'q6kxl'].map(file), all = [xs, q4, q5, q6];
const faster = (f, what) => one(f.k[what] / f.l[what]);
/** The least and the most of what `of` gives for each file, in pieces of 150 and of 300. */
const range = (of) => { const v = all.flatMap((f) => ['p150', 'tool'].map((what) => of(f, what))); return [Math.min(...v), Math.max(...v)]; };
const [ours, theirs, times] = [range((f, w) => f.k[w]), range((f, w) => f.l[w]), range((f, w) => f.k[w] / f.l[w])];

/** A place: `find` finds its words whatever numbers stand between them, `now` is what it must be. */
const at = (words, ...numbers) => ({
  find: new RegExp(words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('[\\d.,-]+'), 'g'),
  now: words.reduce((text, w, i) => text + w + (numbers[i] ?? ''), ''),
});

const PAGES = {
  'README.md': [
    at`it writes **${whole(xs.k.writing)} tok/s** on Qwen4-35B-A3B`,
    at`at **52 tok/s**: ${faster(xs, 'writing')} and 9.7 times llama.cpp's writing speed`,
    at`the same files: Keyhole ${version} answering a`,
    at`writing: UD-IQ4_XS (32 GB) | **${one(xs.k.writing)}** | ${one(xs.l.writing)} | **${faster(xs, 'writing')}x** |`,
    at`| UD-Q4_K_XL (36 GB) | **${one(q4.k.writing)}** | ${one(q4.l.writing)} | **${faster(q4, 'writing')}x** |`,
    at`| UD-Q5_K_M (42 GB) | **${one(q5.k.writing)}** | ${one(q5.l.writing)} | **${faster(q5, 'writing')}x** |`,
    at`| UD-Q6_K_XL (52 GB) | **${one(q6.k.writing)}** | ${one(q6.l.writing)} | **${faster(q6, 'writing')}x** |`,
    at`| Reading a 100,000-token prompt, UD-IQ4_XS | **${whole(xs.k.deep)}** | ${one(xs.l.deep)} | **${faster(xs, 'deep')}x** |`,
    at`the four files | **${whole(ours[0])} to ${whole(ours[1])}** | ${whole(theirs[0])} to ${whole(theirs[1])} | **${one(times[0])} to ${one(times[1])}x** |`,
    at`VRAM holds the ${whole(xs.k.vram)} most used of the 10,240 experts`,
  ],
  'docs/benchmarks.md': [
    at`Release ${version}'s engine (${date}), each file as the app starts it`,
    ...all.map((f) => ({
      find: new RegExp(`\\| ${f.k.name} \\| \\*\\*[\\d.,]+\\*\\* \\| [\\d,]+ \\| [\\d.,]+ / [\\d.,]+ \\| \\**[\\d.,]+\\** \\|`, 'g'),
      now: `| ${f.k.name} | **${two(f.k.writing)}** | ${whole(f.k.vram)} | ${two(f.k.p150)} / ${two(f.k.tool)} | ${f === xs ? `**${two(f.k.deep)}**` : two(f.k.deep)} |`,
    })),
    ...Object.values(nemochonk.files).map((f) => ({
      find: new RegExp(`\\| ${f.name.replace('GSQ-RCO-', '')} \\| \\*\\*[\\d.,]+\\*\\* \\| [\\d.]+ \\| [\\d,]+ \\| [\\d,]+ \\| [\\d,]+ \\| [\\d,]+ \\|\\n`, 'g'),
      now: `| ${f.name.replace('GSQ-RCO-', '')} | **${one(f.writing)}** | ${two(f.pass)} | ${whole(f.prompt)} | ${whole(f.tool)} | ${whole(f.long)} | ${whole(f.vram)} |\n`,
    })),
    at`(on which Keyhole ${version}
ran)`,
    at`| UD-IQ4_XS | ${two(xs.l.writing)} | **${faster(xs, 'writing')}x** |`,
    at`| UD-Q4_K_XL | ${two(q4.l.writing)} | **${faster(q4, 'writing')}x** |`,
    at`| UD-Q5_K_M | ${two(q5.l.writing)} | **${faster(q5, 'writing')}x** |`,
    at`| UD-Q6_K_XL | ${two(q6.l.writing)} | **${faster(q6, 'writing')}x** |`,
    at`Its 100,000-token read on UD-IQ4_XS: ${two(xs.l.deep)} tok/s, Keyhole's ${faster(xs, 'deep')} times as fast.`,
    at`32 GB of DDR5 | ${version}, UD-IQ4_XS | ${two(xs.k.writing)} | ${two(xs.k.pass)} | ${one(xs.k.prompt)} | ${two(xs.k.tool)} | ${two(xs.k.long)} | ${whole(xs.k.vram)} | above |`,
    at`release ${version}'s: UD-IQ4_XS ${two(xs.k.long)} with ${whole(xs.k.longVram)} experts in VRAM, UD-Q4_K_XL ${two(q4.k.long)} with ${whole(q4.k.longVram)},
UD-Q5_K_M ${two(q5.k.long)} with ${whole(q5.k.longVram)}, UD-Q6_K_XL ${two(q6.k.long)} with ${whole(q6.k.longVram)}.`,
    at`--draft 8   # ${two(xs.k.writing)} tok/s on ${version}`,
  ],
  'docs/app.md': [at`stand beside the reference PC's (release ${version}'s, the README's:`],
  'results/vs-llamacpp.md': [
    at`- On UD-IQ4_XS release ${version} writes ${two(xs.k.writing)} tok/s where llama.cpp b13358's best placement writes ${two(xs.l.writing)}, ${faster(xs, 'writing')} times as fast, and reads 100,000 tokens ${faster(xs, 'deep')} times as fast`,
  ],
};

const check = process.argv.includes('--check');
let wrong = 0;
for (const [page, list] of Object.entries(PAGES)) {
  const name = path.join(root, page), before = fs.readFileSync(name, 'utf8');
  let text = before;
  for (const { find, now } of list) {
    const found = text.match(find) ?? [];
    if (found.length !== 1) { wrong++; console.error(`${page}: these words stand there ${found.length} times, not once (docs/numbers.mjs): ${now}`); continue; }
    if (found[0] === now) continue;
    if (check) { wrong++; console.error(`${page}: "${found[0]}" is not app/numbers.json's "${now}": run node docs/numbers.mjs`); }
    text = text.replace(find, () => now);
  }
  if (!check && !wrong && text !== before) { fs.writeFileSync(name, text); console.log(`${page}: written`); }
}
console.log(wrong ? `${wrong} places are not right` : `the numbers of ${version} are in ${Object.keys(PAGES).length} pages`);
process.exit(wrong ? 1 : 0);
