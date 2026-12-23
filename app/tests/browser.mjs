// A browser without a window for the page's checks and pictures: this PC's Edge or Chrome, headless, driven over its
// debugging port. `open` starts it on a page and gives `run` (an expression evaluated in the page), `until` (waits
// for one to be true), `shot` (a picture of the window) and `close`.
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { PAGE_FLAGS, appBrowser } from "../host/window.mjs";

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

/** A browser's debugging port as a way to send it commands. */
function connect(address, errors) {
    const socket = new WebSocket(address), waiting = new Map();
    let last = 0;
    socket.onmessage = e => {
        const m = JSON.parse(e.data);
        // What the page threw, or wrote to its console as an error.
        if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
        if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") errors.push(m.params.args.map(a => a.description ?? a.value).join(" "));
        if (m.method === "Log.entryAdded" && m.params.entry.level === "error") errors.push(`${m.params.entry.text} ${m.params.entry.url ?? ""}`); // a rule of the page's own that refused something
        if (!m.id) return;
        const [done, failed] = waiting.get(m.id);
        waiting.delete(m.id);
        m.error ? failed(new Error(m.error.message)) : done(m.result);
    };
    const send = (method, params = {}, sessionId) => new Promise((done, failed) => { waiting.set(++last, [done, failed]); socket.send(JSON.stringify({ id: last, method, params, sessionId })); });
    return new Promise(resolve => (socket.onopen = () => resolve({ send })));
}

/** Opens `address` in a headless browser of its own (its profile under `home`), at this size; or with `native`
 *  (Keyhole.exe's path) in Keyhole.exe's own window at the window's own size, its WebView2 driven over a debugging
 *  port that WebView2's own variable opens: on `address` (`--url`), or with no address the whole app, Keyhole.exe
 *  given `args`. */
export async function open(address, home, { width = 1440, height = 900, scheme = "dark", motion = "no-preference", native = "", args = [] } = {}) {
    const program = native || appBrowser();
    if (!program) throw new Error("this needs Edge or Chrome installed");
    const profile = path.join(home, "browser");
    // The headless browser has a mouse whatever the machine has: with none, as on GitHub's Linux runner, a page shows at once
    // what it else shows under the pointer (chat.css, `hover`), and the checks of that failed there.
    const child = native
        ? spawn(native, address ? ["--url", address] : args, { stdio: "ignore", env: { ...process.env, WEBVIEW2_USER_DATA_FOLDER: profile, WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: "--remote-debugging-port=0" } })
        : spawn(program, ["--headless=new", "--blink-settings=primaryHoverType=2,availableHoverTypes=2,primaryPointerType=4,availablePointerTypes=4", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check", "--disable-extensions", ...PAGE_FLAGS,
            `--window-size=${width},${height}`, "about:blank"], { stdio: "ignore" });
    // The browser writes its port and route into this file: read it until it says both, not the moment it exists.
    let number = "", route = "";
    for (let i = 0; i < 300 && !(number && route); i++) {
        try { [number, route] = fs.readFileSync(path.join(profile, ...(native ? ["EBWebView"] : []), "DevToolsActivePort"), "utf8").trim().split("\n"); } catch {}
        if (!(number && route)) await sleep(50);
    }
    const errors = [];
    const browser = await connect(`ws://127.0.0.1:${number}${route}`, errors);
    let targetId;
    for (let i = 0; i < 300 && !targetId; i++) { // the window's page, once it has one; or a new page of the headless browser
        targetId = native ? (await browser.send("Target.getTargets")).targetInfos.find(t => t.type === "page")?.targetId : (await browser.send("Target.createTarget", { url: "about:blank" })).targetId;
        if (!targetId) await sleep(50);
    }
    const { sessionId } = await browser.send("Target.attachToTarget", { targetId, flatten: true });
    const send = (method, params) => browser.send(method, params, sessionId);
    for (const part of ["Page", "Runtime", "Log"]) await send(part + ".enable");
    const look = value => send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value }, { name: "prefers-reduced-motion", value: motion }] });
    await look(scheme);
    if (!native) {
        await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
        await send("Page.navigate", { url: address });
    }
    const run = async expression => {
        const answer = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
        if (answer.exceptionDetails) {
            const shown = await send("Runtime.evaluate", { expression: "document.body.innerText.slice(0, 700)", returnByValue: true }).catch(() => null);
            throw new Error(`${expression}: ${answer.exceptionDetails.exception?.description ?? answer.exceptionDetails.text}\nthe page says: ${shown?.result?.value ?? "?"}`);
        }
        return answer.result.value;
    };
    const until = async (expression, what, tries = 400) => {
        for (let i = 0; i < tries; i++, await sleep(50)) if (await run(expression).catch(() => false)) return;
        throw new Error("waited in vain for " + what + "; the page says: " + await run("document.body.innerText.slice(0, 900)"));
    };
    const shot = async file => file && fs.writeFileSync(file, Buffer.from((await send("Page.captureScreenshot", { format: "png" })).data, "base64"));
    const resize = (w, h) => send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: false });
    // A key pressed, a turn of the mouse's wheel over a part of the page, words typed into the message box and sent,
    // and a button clicked by its words once it is live: as a person does them.
    const key = async (name, text) => {
        for (const type of ["keyDown", "keyUp"]) await send("Input.dispatchKeyEvent", { type, key: name, code: name, text: type === "keyDown" ? text : undefined, windowsVirtualKeyCode: { Enter: 13, Escape: 27, Tab: 9, " ": 32 }[name] });
    };
    const wheel = async (selector, deltaY) => {
        const [x, y] = await run(`(() => { const r = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()`);
        await send("Input.dispatchMouseEvent", { type: "mouseWheel", x, y, deltaX: 0, deltaY });
        await sleep(500); // a wheel's scroll may glide
    };
    const say = async words => {
        await run(`(() => { const box = document.querySelector(".box"); box.focus(); box.value = ${JSON.stringify(words)}; box.dispatchEvent(new Event("input")); })()`);
        await key("Enter", "\r");
    };
    const live = label => `[...document.querySelectorAll("button")].find(b => b.textContent === ${JSON.stringify(label)} && !b.disabled)`;
    const click = async label => { await until(live(label), `the button "${label}" to be live`); await run(live(label) + ".click()"); };
    const reload = () => send("Page.reload");
    const close = () => { try { child.kill(); } catch {} };
    return { run, until, shot, look, resize, close, errors, send, key, wheel, say, click, reload, pid: child.pid, exited: new Promise(resolve => child.once("exit", resolve)) };
}
