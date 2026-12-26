// The Start page of a PC that has files of NemoChonk-Nano and none of the mode in its settings, while the app still reads the PC (the engine's
// answer on the GPU takes FAKE_GPU_MS): it offers a file at once, and the one that suits the PC as soon as that is known; a file that the person
// chose stays. An 8 GB card beside 16 GB of RAM (pc16.mjs), where the file to begin with, IQ2_XXS, is not here: IQ3_XXS then reads the drive for
// less than the 53 GB file, which stands first in the catalog. A real browser without a window, the real host.
//
//   node app/tests/nemo-start.mjs
import "./pc16.mjs";
import assert from "node:assert";
import path from "node:path";
import { start } from "../host/start.mjs";
import { FILES } from "../models/catalog.mjs";
import { store } from "../settings.mjs";
import { gitBash } from "../tools/run.mjs";
import { open } from "./browser.mjs";
import { removed, scratch, sparse } from "./scratch.mjs";

process.env.FAKE_GPU = JSON.stringify({ name: "Radeon RX 7600", bytes: 8589934592, budget: 7600000000, integrated: false, simd: "avx2" });
process.env.FAKE_GPU_MS = "6000";
const box = await scratch("keyhole-nemo-start-"), settings = store(box.settings), models = path.join(box.home, "models"), NAME = "NemoChonk-Nano-95B-A7B-Preview-";
const [big, small] = ["UD-Q4_K_XL", "GSQ-RCO-IQ3_XXS"].map(name => FILES.find(f => f.id === NAME + name));
for (const f of [big, small]) sparse(path.join(models, f.folder), Object.fromEntries(f.shards.map(s => [s.name, s.size])));
settings.set({ models });
process.chdir(box.work);
const host = await start({ engine: `http://127.0.0.1:${box.port}`, ctx: 0, effort: "medium", log: box.log, bash: gitBash(), chats: path.join(box.home, "chats"), quiet: true, window: true,
    claudeConfig: path.join(box.home, "claude.json"), app: { repo: box.repo, bash: gitBash(), settings, engine: box.engine } });
const page = await open(host.url + "/", box.home, { width: 1240, height: 860 });
const field = `document.querySelector("[data-name=file]")`, choose = id => page.run(`(() => { const s = ${field}; s.value = ${JSON.stringify(id)}; s.dispatchEvent(new Event("change", { bubbles: true })); })()`);
try {
    await page.until(`${field}?.value`, "a file offered before this PC is read");
    assert.deepStrictEqual(await page.run(`[${field}.value, !!document.querySelector(".spread-source .fit")]`), [big.id, false]);
    await page.until(`document.querySelector(".spread-source .fit")`, "this PC read");
    assert.strictEqual(await page.run(`${field}.value`), small.id);
    // The other one chosen stays, whatever the app looks at after.
    await choose(big.id);
    await page.until(`${field}.value === ${JSON.stringify(big.id)}`, "the file chosen");
    await page.run(`fetch("/api/app/settings", { method: "POST", headers: { authorization: "Bearer " + sessionStorage.getItem("keyhole"), "content-type": "application/json" }, body: JSON.stringify({ set: { ramGb: 9 } }) }).then(r => r.status)`);
    await page.until(`/9 GB/.test(document.querySelector("[data-tier=ram]").textContent)`, "a setting changed");
    assert.strictEqual(await page.run(`${field}.value`), big.id);
    if (page.errors.length) throw new Error("the page's errors:\n" + [...new Set(page.errors)].join("\n"));
    console.log("ok: the Start page with files of NemoChonk-Nano alone offers the one that suits the PC once that is read, and keeps the one chosen");
} finally {
    page?.close();
    host?.quit();
    await host?.ended;
    process.chdir(path.dirname(box.home));
    await removed(box.home);
}
process.exit(0);
