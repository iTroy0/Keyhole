// What "Measure this PC" (app/bench.mjs) gives each model to read and write, and which of the catalog's files it measures: the same three texts, cut into
// tokens by the model's own tokenizer, so that every PC's numbers of a file are of the same tokens. Qwen4-35B-A3B's are the README's. NemoChonk-Nano's were
// made from the texts of those by `engine tokens MODEL @TEXT OUT.bin`, each behind the mark its texts begin with (`<s>`); they are of fewer
// tokens, so the two models' speeds do not compare token by token. Its code prompt is that file in a question, in the model's chat format and with a short thought
// begun: what the file is for, and a Python program that plays its rules through. The reply is drawn as the app has it draw (the makers' temperature and `min_p`,
// with one seed). Behind the bare file, with the likeliest token every time, two of the model's files wrote most of it again, by drafts copied from the
// context: three tokens a pass, where its replies have less than two.
import { STARTS } from "../models/catalog.mjs";

const at = name => `engine/fixtures/${name}`;
/** `code`: the prompt whose reply is written, `tool`: the article read 300 tokens at a time, `long`: the long read, each with its tokens (`count`);
 *  `written`: the reply's tokens, and `draw`: how they are drawn (none: the likeliest every time); `experts`: all of the model's. */
const QWEN4 = { code: at("qwen-code-prompt.bin"), tool: at("qwen4-35b-wiki-1200.bin"), long: at("qwen-long-16k.bin"), count: { code: 1354, tool: 1200, long: 16384 }, written: 3000, draw: [], experts: 40 * 256 };
const NEMO = { code: at("nemo-code-prompt.bin"), tool: at("nemo-wiki-1200.bin"), long: at("nemo-long-16k.bin"), count: { code: 1317, tool: 1197, long: 15822 }, written: 1500, draw: ["--temperature", "1", "--min-p", "0.005", "--seed", "1"], experts: 28 * 512, nemo: true };
/** The texts for a start's word; a file of one's own is Qwen4-35B-A3B's. */
export const testOf = word => (STARTS.find(s => s.word === word)?.file.kind === "nemo" ? NEMO : QWEN4);

/** The starts that can be measured: the files of Qwen4-35B-A3B's own weights in exact mode (unsloth's, the one made here, ISTA-DASLab's GSQ-RCO builds)
 *  and NemoChonk-Nano's, those of the words `first`, which have a reference, before the others. */
export const measured = first => [...first, ...STARTS.filter(s => ["qwen4-35b", "qwen4-35b-gsq", "nemochonk"].includes(s.file.model) && s.mode.name === "Exact").map(s => s.word)]
    .filter((w, i, all) => all.indexOf(w) === i).map(w => STARTS.find(s => s.word === w)).filter(Boolean);
