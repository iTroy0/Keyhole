// The check of the status line over the chat's message box, of a context that fills, and of the question an MCP tool's call
// asks, in a real browser without a window (page.mjs has the rest of the chat's page). The host is the real one; the engine is the scripted one
// (app/tests/fake.mjs). No model, no outside request.
//
//   node app/tests/page-line.mjs [--shots DIR]     with --shots, pictures of the page (light, dark) go to DIR
import assert from "node:assert";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { engine } from "./fake.mjs";
import { start } from "../host/start.mjs";
import { QUESTION, clear, contrast, look, opener, shots, sleep } from "./pages.mjs";
import { gitBash } from "../tools/run.mjs";

const home = fs.mkdtempSync(path.join(os.tmpdir(), "keyhole-line-")), folder = path.join(home, "shop-page");
fs.mkdirSync(folder);
process.chdir(folder);
fs.writeFileSync("page.css", "body {\n  margin: 0;\n  background: #fff;\n  color: #111;\n}\n");
const { tabs, tab } = opener(home), fake = await engine();
let third, small, mcpHost; // a host for the status line; one with a small context; one with an MCP server switched on
try {
    // 1. The status line over the message box: the turn's story, where the panel in the side bar is the engine's
    // state. A host of its own, a fresh session with an engine log of its own, so that the turn's figures can be fed
    // to it line by line. Each state: its words, its figures, its texts at 4.5:1 in both looks (the amber that passes
    // through the working word too), a picture of each look; and the message box and the conversation above it never
    // move by a pixel while the line changes.
    const WORDS = JSON.parse(/const WORDS = (\[[^\]]*\]);/.exec(fs.readFileSync(new URL("../web/ui/line.js", import.meta.url), "utf8"))[1]);
    const storyLog = path.join(home, "story.log");
    fs.writeFileSync(storyLog, "serving Qwen3.8-Flash-Next-IQ4_NL-00001-of-00002 on http://127.0.0.1:8080/v1, a context of 32768 tokens\n");
    third = await start({ engine: fake.url, ctx: 0, effort: "medium", log: storyLog, bash: gitBash(), chats: path.join(home, "chats-story"), quiet: true, window: true });
    const line = await tab(third.url + "/");
    await line.until(`document.querySelector(".top-state .state")?.textContent === "Ready"`, "the page");
    const LINE = `[...document.querySelector(".status-line").children].filter(c => !c.hidden).map(c => c.textContent)`;
    const WORD = `document.querySelector(".status-line .word").textContent`, TOKENS = `+(document.querySelector(".status-line .tokens").textContent.replace(/\\D/g, "") || 0)`;
    const PLACE = `[document.querySelector(".entry").getBoundingClientRect().top, document.querySelector(".log").clientHeight, document.querySelector(".status-line").getBoundingClientRect().height]`;
    const STATUS = [".status-line .word", ".status-line .time", ".status-line .tokens", ".status-line .esc", ".status-line .esc kbd"];
    const at = await line.run(PLACE); // where the message box and the conversation stand, before the first turn
    const crop = async name => { // the message box and the line, twice as large
        if (!shots) return;
        const [x, y, width, height] = await line.run(`(() => { const r = document.querySelector(".composer").getBoundingClientRect(); return [r.left, Math.max(0, r.top - 80), r.width, r.height + Math.min(80, r.top)]; })()`);
        fs.writeFileSync(path.join(shots, name + ".png"), Buffer.from((await line.send("Page.captureScreenshot", { format: "png", clip: { x, y, width, height, scale: 2 } })).data, "base64"));
    };
    let motion = [{ name: "prefers-reduced-motion", value: "no-preference" }]; // what the emulated media says of motion, kept as the look changes
    const looks = async (name, where = at) => { // the state in the light look and in the dark one
        for (const which of ["light", "dark"]) {
            await look(line, which);
            await line.send("Emulation.setEmulatedMedia", { features: motion });
            await sleep(250);
            assert.deepStrictEqual(await line.run(contrast(STATUS)), [], `${name}, ${which}`);
            assert.deepStrictEqual(await line.run(PLACE), where, `${name}, ${which}: the message box or the conversation moved`);
            await line.shot(`status-${name}-${which}`);
            await crop(`status-${name}-${which}-near`);
        }
        await look(line, "light");
    };
    // Before the first turn the line is quiet: nothing in it, and its height kept.
    assert.deepStrictEqual([await line.run(LINE), at[2] > 20], [[""], true]);
    await looks("0-before-first-turn");

    // One turn that goes through the line's states: thinking, a file being written, a question, a command running, an
    // answer, done. The scripted engine's usage says what each reply wrote; the log says it while the reply is written.
    // Each state lasts until the check has seen it: the scripted engine holds a block open, and the command waits for a
    // file, until the check lets them go. (States of a fixed length lost the race to a busy PC.)
    const gate = () => { let open; const shut = new Promise(resolve => (open = resolve)); return Object.assign(shut, { open }); };
    const [thought, writ, answered, reread] = [gate(), gate(), gate(), gate()];
    const thinking = "The page should show the time. One file is enough: an HTML file with a script that sets the text every second. ".repeat(4);
    const html = "<!doctype html>\n<title>Clock</title>\n<p id=\"t\"></p>\n<script>\nsetInterval(() => (t.textContent = new Date().toLocaleTimeString()), 1000);\n</script>\n" + "<!-- a line of the page -->\n".repeat(60);
    const told = "The page is index.html. It shows the time and sets it anew every second. ".repeat(15);
    fake.script.push({ slow: 400, tokens: 210, blocks: [{ thinking, hold: thought }, { name: "Read", input: { file_path: "page.css" } }] },
        { slow: 80, tokens: 160, blocks: [{ name: "Write", input: { file_path: "index.html", content: html }, hold: writ }] },
        { slow: 30, tokens: 12, blocks: [{ name: "Bash", input: { command: "while [ ! -e go ]; do sleep 0.1; done; echo served" } }] },
        { slow: 160, tokens: 230, blocks: [{ text: told, hold: answered }] });
    const counts = []; // the turn's tokens, as the line says them, at each step
    await line.say("Make a page that shows the time");
    await line.until(`${WORD} === "Thinking with medium effort…"`, "the thinking");
    const ran = await line.run(`document.querySelector(".status-line .time").textContent`);
    fs.appendFileSync(storyLog, `now msg_${fake.seen.length}: written 96 in 2.8 s\n`); // the engine's count while it writes
    await line.until(`${TOKENS} === 96`, "the log's count in the line");
    counts.push(96);
    await line.until(`/^\\d+s$/.test(document.querySelector(".status-line .time").textContent) && document.querySelector(".status-line .time").textContent !== ${JSON.stringify(ran)}`, "the turn's seconds to count up");
    assert.deepStrictEqual(await line.run(`[document.querySelector(".top-state .state").textContent, ${LINE}.slice(2), getComputedStyle(document.querySelector(".status-line .word"), "::before").animationName, getComputedStyle(document.querySelector(".status-line .time")).fontVariantNumeric]`),
        ["Writing", ["96 tokens", "Esc stops"], "breathe", "tabular-nums"]); // the engine's state is the panel's word; the line's is the turn's
    await looks("1-thinking");
    thought.open();
    await line.until(`${WORD} === "Writing index.html…" && ${TOKENS} === 210`, "the file being written, after the first reply's usage");
    counts.push(await line.run(TOKENS));
    fs.appendFileSync(storyLog, `now msg_${fake.seen.length}: written 120 in 4.0 s\n`);
    await line.until(`${TOKENS} === ${counts.at(-1) + 120}`, "the second reply's count");
    counts.push(await line.run(TOKENS));
    await looks("2-writing-a-file");
    writ.open();
    await line.until(`${WORD} === "Asks to change files in this folder"`, "the question");
    counts.push(await line.run(TOKENS));
    assert.deepStrictEqual(await line.run(`[document.querySelector(".top-state .state").textContent, !!document.querySelector(".status-line.live:not(.working)"), getComputedStyle(document.querySelector(".status-line .word"), "::before").animationName]`),
        ["Waiting for your answer", true, "none"]); // the panel says that it waits; the line says for what, and stands still
    await looks("3-question-open");
    // Narrow: one line still, of the same height; under 480 pixels without "Esc stops", the word cut short if it must be.
    // (Below 444 pixels the page itself is wider than the window, by its top bar: the line is not the cause.)
    for (const width of [640, 460]) {
        await line.send("Emulation.setDeviceMetricsOverride", { width, height: 800, deviceScaleFactor: 1, mobile: false });
        await sleep(200);
        const narrow = await line.run(PLACE);
        assert.deepStrictEqual(await line.run(`(() => { const l = document.querySelector(".status-line"); return [l.getBoundingClientRect().height, [...l.children].every(c => c.hidden || getComputedStyle(c).display === "none" || c.getBoundingClientRect().right <= l.getBoundingClientRect().right + 0.5), getComputedStyle(l.querySelector(".esc")).display !== "none"]; })()`),
            [at[2], true, width > 480], `the line at ${width} pixels`);
        await looks(`4-narrow-${width}`, narrow);
    }
    await line.resize(1240, 860);
    await sleep(200);
    await line.click("Allow for the session");
    await line.until(`${WORD} === "Asks to run a command"`, "the question before the command");
    await line.click("Run once");
    await line.until(`${WORD} === "Running a command…"`, "the command");
    counts.push(await line.run(TOKENS));
    const served = fake.seen.length;
    await looks("5-command-running");
    fs.writeFileSync("go", ""); // the command's end
    // The answer: a word of the set, which changes by itself every few seconds while nothing else changes.
    await line.until(`document.querySelector(".reply") && document.querySelector(".status-line.working") && ${JSON.stringify(WORDS)}.includes(${WORD}.slice(0, -1))`, "the answer, in a word of the set");
    const first = await line.run(WORD);
    for (let i = 0; fake.seen.length === served && i < 100; i++) await sleep(50);
    fs.appendFileSync(storyLog, `now msg_${fake.seen.length}: written 100 in 3.5 s\n`);
    await line.until(`${TOKENS} === ${counts.at(-1) + 100}`, "the last reply's count");
    counts.push(await line.run(TOKENS));
    await looks("6-answering");
    await line.until(`document.querySelector(".status-line.working") && ${WORD} !== ${JSON.stringify(first)}`, "the word to change by itself");
    assert.ok(WORDS.includes((await line.run(WORD)).slice(0, -1)), "the new word is of the set");
    answered.open();
    // Done: the line is empty again, its figures and "Esc stops" gone, and the box is where it was. The panel says the
    // engine is ready, with the speed of its last reply; the turn's time, tokens and speed are under its last item.
    const END = `([...document.querySelectorAll(".turn-end")].at(-1)?.textContent ?? "")`;
    await line.until(`!document.querySelector(".stop") && ${WORD} === "" && ${END} !== ""`, "the turn's end, under its last item");
    fs.appendFileSync(storyLog, `msg_${fake.seen.length}: 3100 prompt tokens, 3000 kept, 100 run in 1.00 s = 100.0 tok/s; 230 written in 7.40 s = 31.1 tok/s; finish_reason stop\n`);
    await line.until(`document.querySelector(".top-state .state").textContent === "Ready"`, "the engine's line of record");
    counts.push(await line.run(`+${END}.match(/·([\\d,]+) tokens/)[1].replace(/,/g, "")`));
    assert.match(await line.run(END), /^\d{1,2}:\d\d[^·]*·(\d+ min \d+|\d+\.\d) s·612 tokens·\d+(\.\d)? tok\/s$/);
    assert.deepStrictEqual([await line.run(LINE), counts.every((n, i) => i === 0 || n > counts[i - 1]), counts.at(-1)], [[""], true, 210 + 160 + 12 + 230], `the tokens counted up: ${counts}`);
    await looks("7-done");

    // A question of the model's, with its answers to choose from: the line says so.
    fake.script.push({ blocks: [{ name: "Ask", input: { question: "Which clock?", options: ["Digital", "With hands"] } }] }, { blocks: [{ text: "With hands, then." }] });
    await line.say("Ask me which clock");
    await line.until(`${WORD} === "Asks you to choose"`, "the model's question in the line");
    await line.click("With hands");
    await line.until(`!document.querySelector(".stop")`, "the answer's end");

    // The engine makes room by itself: the line says how much it reads again (the log's count of the request in flight),
    // where the panel says "Making room".
    fake.shed = { mark: 400, to: 0.5 };
    fake.script.push({ wait: reread, blocks: [{ text: "after the engine made room" }] });
    const sent = fake.seen.length;
    await line.say("And now in red");
    await line.until(`${WORD} === "Reading the conversation again…"`, "the shed's note in the line");
    for (let i = 0; fake.seen.length === sent && i < 100; i++) await sleep(50);
    fs.appendFileSync(storyLog, `now msg_${fake.seen.length}: reading 1526 of 2550 prompt tokens\n`);
    await line.until(`${WORD} === "Reading 1,526 tokens again…"`, "the count of what is read again");
    fs.appendFileSync(storyLog, `now msg_${fake.seen.length}: read 600 of 1526 in 12.0 s\n`);
    await line.until(`${WORD} === "Reading 1,526 tokens again, about 20 s left…"`, "how long the rest of it takes");
    assert.strictEqual(await line.run(`document.querySelector(".top-state .state").textContent`), "Making room");
    await looks("8-reading-again");
    reread.open();
    await line.until(`!document.querySelector(".btn.stop")`, "the reply after the shed");
    fake.shed = null;
    // Reduced motion: the working word stands still, its light does not pass, and it does not change by itself; a stop
    // ends the turn, which the line then says.
    motion = [{ name: "prefers-reduced-motion", value: "reduce" }];
    await line.send("Emulation.setEmulatedMedia", { features: motion });
    // The reply never begins before the stop: a block that began would change the word as the work moves on, rightly,
    // and the 6.5 s below must hold nothing but time.
    fake.script.push({ wait: gate(), blocks: [{ text: "too late" }] });
    await line.say("Wait a while");
    // The line can be drawn by its timer a frame before the message's own node is placed: the reference is taken once both are.
    await line.until(`document.querySelector(".status-line.working") && [...document.querySelectorAll(".user-text")].at(-1)?.textContent === "Wait a while"`, "the turn to work");
    const ITEMS = `document.querySelector(".log .column").children.length`, stood = await line.run(`[${WORD}, ${ITEMS}]`);
    assert.deepStrictEqual(await line.run(`[getComputedStyle(document.querySelector(".status-line .word"), "::before").animationName]`), ["none"]); // the dot stands still
    await looks("9-reduced-motion");
    await sleep(6500);
    assert.deepStrictEqual(await line.run(`[${WORD}, ${ITEMS}]`), stood, "the word changed by itself where motion is to be reduced");
    await line.key("Escape");
    await line.until(`/^Stopped after \\d+s$/.test(${WORD})`, "the stopped turn's words");
    await line.send("Emulation.setEmulatedMedia", { features: [] });
    await line.close();

    // 2. A context that fills (a host that plans with 4,096 tokens). Making room takes a minute and more on the real engine, and
    // nothing else happens meanwhile: the note says in full what is going on, about how long it takes, and that the task
    // goes on by itself afterwards; the summary shows as it is written. Afterwards it is one folded line.
    small = await start({ engine: fake.url, ctx: 4096, effort: "medium", log: "", bash: gitBash(), chats: path.join(home, "chats-small"), quiet: true, window: true });
    const room = await tab(small.url + "/");
    await room.until(`document.querySelector(".top-state .state")?.textContent === "Ready"`, "the second host's page");
    fake.summary = { slow: 500, blocks: [{ text: "The user asked for the long file, twenty lines at a time, and got them. ".repeat(10) }] };
    fs.writeFileSync("long.txt", "a line of a long file\n".repeat(60));
    for (let i = 1; i <= 16 && !(await room.run(`!!document.querySelector(".note.compact")`)); i++) {
        fake.script.push({ blocks: [{ name: "Read", input: { file_path: "long.txt", limit: 20 } }] }, { blocks: [{ text: "answer " + i }] });
        await room.say("question " + i);
        await room.until(`document.querySelector(".note.compact") || (!document.querySelector(".btn.stop") && [...document.querySelectorAll(".reply")].at(-1)?.textContent === "answer ${i}")`, "the turn's end, or the making of room");
    }
    await room.until(`document.querySelector(".note.compact.busy .think-text")?.textContent.length > 100`, "the summary to be under way");
    assert.match(await room.run(`document.querySelector(".note.compact summary").textContent`), /^Making room\. The context is nearly full, so the model is writing a summary of the earlier conversation: up to \d+ s\. Then the engine reads the summary and the last turns again, about \d+ s, and your task goes on by itself\.$/);
    assert.deepStrictEqual(await room.run(`[document.querySelector(".note.compact").open, /^[\\d,]+ of 4,096 tokens/.test(document.querySelector(".side .meter + .legend")?.textContent ?? ""), document.querySelector(".top-state .state").textContent, document.querySelector(".lamp").className]`), [true, true, "Making room", "lamp write"]);
    assert.deepStrictEqual(await room.run(contrast([".note.compact summary", ".note.compact .think-text"])), []);
    await room.shot("15-making-room-light");
    // A conversation that the engine does not hold (it was started again) is read whole before its summary: the line says so,
    // and about how long it takes, where it said "Summarising" for minutes.
    assert.deepStrictEqual(await room.run(`(async () => {
        const { page } = await import("/ui/page.js"), { drawLine } = await import("/ui/line.js"), t = page.state.turn, said = () => (drawLine(), ${WORD}), was = said();
        Object.assign(t, { reading: 27373, left: 130 });
        const reads = said();
        delete t.reading; delete t.left;
        return [was, reads];
    })()`), ["Summarising the conversation…", "Reading 27,373 tokens to summarise them, about 2 minutes left…"]);
    await room.until(`document.querySelector(".note.compact:not(.busy)") && !document.querySelector(".btn.stop")`, "the room to be made and the turn to go on");
    assert.match(await room.run(`document.querySelector(".note.compact summary").textContent`), /^The earlier conversation was replaced by a summary: [\d,]+ tokens became [\d,]+ \(\d+ s to summarise/);
    assert.deepStrictEqual(await room.run(`[document.querySelector(".note.compact").open, /^answer \\d+$/.test([...document.querySelectorAll(".reply")].at(-1).textContent)]`), [false, true]); // folded, and the task went on by itself
    // An engine that makes room by itself (started with --shed): while it reads again, the note says what it did and that
    // the task goes on, and the panel says "Making room"; afterwards it is one folded line with the tokens before
    // and after and the seconds it took.
    fake.shed = { mark: 400, to: 0.5 };
    fake.script.push({ slow: 1500, blocks: [{ text: "after the engine made room" }] });
    await room.say("one more question");
    await room.until(`document.querySelector(".note.shed.busy")`, "the note of the engine's shed");
    assert.match(await room.run(`document.querySelector(".note.shed summary").textContent`), /^Making room\. The engine put \d+ older steps? of this conversation into a short form \([\d,]+ tokens became [\d,]+\) and is reading the rest again: \d+ s at the most\. Then your task goes on by itself\.$/);
    assert.deepStrictEqual(await room.run(`[document.querySelector(".note.shed").open, document.querySelector(".top-state .state").textContent]`), [true, "Making room"]);
    assert.deepStrictEqual(await room.run(contrast([".note.shed summary", ".note.shed .think-text"])), []);
    await room.shot("16-engine-makes-room-light");
    await room.until(`document.querySelector(".note.shed:not(.busy)") && !document.querySelector(".btn.stop")`, "the reply after the shed");
    fake.shed = null;
    assert.match(await room.run(`document.querySelector(".note.shed summary").textContent`), /^The engine made room: [\d,]+ tokens became [\d,]+ \([12] s to read again\)$/);
    assert.deepStrictEqual(await room.run(`[document.querySelector(".note.shed").open, [...document.querySelectorAll(".reply")].at(-1).textContent, document.querySelector(".top-state .state").textContent]`), [false, "after the engine made room", "Ready"]);
    await room.close();

    // 3. A call of an MCP server's tool, asked (a host of its own, with a scripted server switched on): the tool, its
    // server and its arguments whole, and beside "once" and "for the session" the answers that allow that tool alone, in
    // this chat or always. Allowed in this chat, the same tool with other arguments runs unasked.
    const mcpHome = path.join(home, "mcp"), claudeJson = path.join(mcpHome, "claude.json");
    fs.mkdirSync(mcpHome);
    fs.writeFileSync(claudeJson, JSON.stringify({ mcpServers: { fake: { command: process.execPath, args: [path.join(path.dirname(fileURLToPath(import.meta.url)), "fake-mcp.mjs"), "small"] } } }));
    mcpHost = await start({ engine: fake.url, ctx: 0, effort: "medium", log: "", bash: gitBash(), chats: path.join(mcpHome, "chats"), quiet: true, window: true, mcp: ["fake"], claudeConfig: claudeJson, mcpOwn: path.join(mcpHome, "own.json") });
    const asks = await tab(mcpHost.url + "/");
    await asks.until(`document.querySelector(".top-state .state")?.textContent === "Ready"`, "the page with an MCP server");
    fake.script.push({ blocks: [{ name: "mcp__fake__echo", input: { text: "hello" } }] }, { blocks: [{ name: "mcp__fake__echo", input: { text: "again" } }] }, { blocks: [{ text: "Echoed twice." }] });
    await asks.say("Echo hello");
    await asks.until(`document.querySelector(".tool.asking") && [...document.querySelectorAll(".ask-buttons button")].every(b => !b.disabled)`, "the question, its buttons alive");
    assert.deepStrictEqual(await asks.run(`[document.querySelector(".ask-title").textContent, document.querySelector(".ask .exact").textContent, [...document.querySelectorAll(".ask-buttons button")].map(b => b.textContent), document.querySelector(".tool.asking .about").textContent]`),
        ["Call echo, a tool of the MCP server fake, with these arguments?", '{\n  "text": "hello"\n}', ["Call once", "Deny", "Allow this exact call for the session", "Allow echo in this chat", "Always allow echo", "Allow everything"], 'fake: echo {"text":"hello"}']);
    for (const which of ["light", "dark"]) {
        await look(asks, which);
        assert.deepStrictEqual(await asks.run(contrast(QUESTION)), [], which);
    }
    await asks.shot("7b-asks-mcp-tool");
    await asks.run(`[...document.querySelectorAll(".ask-buttons button")].find(b => b.textContent === "Allow echo in this chat").click()`);
    await asks.until(`!document.querySelector(".btn.stop") && [...document.querySelectorAll(".reply")].at(-1)?.textContent === "Echoed twice."`, "both calls, the second unasked");
    assert.deepStrictEqual(await asks.run(`[...document.querySelectorAll(".tool")].map(t => [t.classList.contains("done"), t.querySelector(".about").textContent])`), [[true, 'fake: echo {"text":"hello"}'], [true, 'fake: echo {"text":"again"}']]);
    await asks.close();

    // 4. Nothing was refused by the page's own rules (no inline script or style, nothing loaded from elsewhere), and the host
    // whose window is gone has ended by itself, 5 s after (a reload comes back sooner).
    assert.deepStrictEqual(tabs.flatMap(t => t.errors).filter(e => !/403|claim/.test(e)), []);
    assert.strictEqual(await Promise.race([third.ended.then(() => "ended"), sleep(9000).then(() => "still there")]), "ended");
    console.log("ok" + (shots ? `: pictures in ${shots}` : ""));
} finally {
    await clear(tabs, [third, small, mcpHost], fake, home);
}
process.exit(0);
