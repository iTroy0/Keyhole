// What the checks of the chat's page share (page.mjs, page-line.mjs): a page in a browser of its own, how a text stands out from
// the ground it is on, and the clearing up.
import fs from "node:fs";
import path from "node:path";
import { open } from "./browser.mjs";

export const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
/** --shots DIR on the command line: pictures of the page go there. */
export const shots = process.argv.includes("--shots") ? path.resolve(process.argv[process.argv.indexOf("--shots") + 1]) : "";
if (shots) fs.mkdirSync(shots, { recursive: true });

/** Pages of a host's, each in a browser of its own (browser.mjs) with its profile under `home`, at the app's first size. */
export function opener(home) {
    const tabs = [];
    return { tabs, tab: async address => {
        const opened = await open(address, path.join(home, "browser-" + tabs.length), { width: 1240, height: 860, scheme: "light" });
        tabs.push(opened);
        return { ...opened, shot: async name => { if (shots) await opened.shot(path.join(shots, name + ".png")); } };
    } };
}
export const look = (page, which) => page.run(`document.documentElement.dataset.theme = "${which}"`); // the page's own look, which the system's does not change

/** In the page: each text's contrast with the ground it stands on (the nearest one that is not see-through), as WCAG counts it. */
export const contrast = selectors => `(() => {
    const light = c => { const [r, g, b] = c.map(v => (v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const parts = s => { const n = s.match(/[\\d.]+/g).map(Number); return n.length > 3 ? n : [...n, 1]; };
    const ground = node => { for (; node; node = node.parentElement) { const c = parts(getComputedStyle(node).backgroundColor); if (c[3] > 0.99) return c; } return [255, 255, 255, 1]; };
    return ${JSON.stringify(selectors)}.map(selector => {
        const node = document.querySelector(selector);
        if (!node) return selector + ": not on the page";
        const [a, b] = [light(parts(getComputedStyle(node).color)), light(ground(node))].sort((x, y) => y - x), ratio = (a + 0.05) / (b + 0.05);
        return ratio >= 4.5 ? "" : selector + ": " + ratio.toFixed(2);
    }).filter(Boolean);
})()`;
export const QUESTION = [".ask-title", ".ask .exact", ".ask-why", ".ask-buttons .btn", ".ask-buttons .risky", ".ask-buttons .deny", ".tool.asking .verb", ".tool.asking .went"];

/** The end of a check: its browsers, its hosts, its scripted engine and its scratch folder. A browser is asked to close, so
 *  that all its processes end and let go of its profile (one that is only killed left a helper holding the profile for
 *  seconds), and killed if it has not ended in five. On a busy PC the browser's helpers can hold files of its profile for many
 *  seconds after it has ended: the folder is tried for 15 s, and then left with a line that says so, since the check is done. */
export async function clear(tabs, hosts, fake, home) {
    await Promise.all(tabs.map(opened => { opened.close(); return Promise.race([opened.exited, sleep(5000)]); }));
    for (const host of hosts) host?.quit();
    fake.close();
    process.chdir(path.dirname(home));
    for (let i = 0; ; i++) {
        try { fs.rmSync(home, { recursive: true, force: true }); break; } catch (e) {
            if (i === 30) { console.error(`the scratch folder could not be removed (${e.code}): ${home}`); break; }
            await sleep(500);
        }
    }
}
