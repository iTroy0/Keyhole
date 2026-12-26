// The message box: what the person writes, the pictures they add (pasted, dropped or picked), whether the model asks
// first, and Send, which is Stop while a reply is written. Enter sends; Shift+Enter starts a new line; Esc stops.
import { el, fill, sign } from "./dom.js";
import { follow, jump } from "./log.js";
import { statusLine } from "./line.js";
import { page, post, redraw } from "./page.js";
import { viewable, viewing } from "./viewer.js";

const pending = []; // pictures waiting to be sent
let added = 0, drawnAdded = -1; // a count of the changes to `pending`, and the one its thumbnails were drawn at
const box = el("textarea", { class: "box", rows: 2, placeholder: "Ask Keyhole to change, explain or run something… (/ for a skill)", "aria-label": "Your message",
    oninput: () => { tall(); drawComposer(); drawMenu(); }, onkeydown: e => { if (!steer(e) && e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } },
    onblur: () => { if (!menu.matches(":hover")) menu.hidden = true; } }); // a click in the menu (its scroll bar too) keeps it

// The skills "/" offers at the start of a message (host/skills.mjs), as the host lists them, asked again after some
// seconds: one installed meanwhile comes in. All of them, those whose name begins with the words typed first, in a list
// that scrolls; Up and Down move through it (the one chosen kept in view), Enter or Tab takes one, Esc closes it. A press
// in the list leaves the focus in the message box.
const menu = el("div", { class: "slash-menu", role: "listbox", "aria-label": "Skills", hidden: true, onmousedown: e => e.preventDefault() });
let skillList = null, skillAsked = 0, menuAt = 0, menuShown = [], menuWord = null;
const slashWord = () => /^\/([A-Za-z0-9._-]*)$/.exec(box.value)?.[1].toLowerCase() ?? null;
async function drawMenu() {
    const word = slashWord();
    if (word === null) return void (menu.hidden = true);
    if (!skillList || Date.now() - skillAsked > 10000) {
        skillAsked = Date.now();
        const answer = await post("/api/skills");
        skillList = answer.status === 200 ? answer.skills : [];
        if (slashWord() !== word) return; // typed on meanwhile: that input draws it
    }
    const name = s => s.name.toLowerCase();
    menuShown = [...skillList.filter(s => name(s).startsWith(word)), ...skillList.filter(s => !name(s).startsWith(word) && name(s).includes(word))];
    if (word !== menuWord) [menuAt, menuWord] = [0, word]; // other words typed: the list's first is chosen
    menuAt = Math.min(menuAt, Math.max(0, menuShown.length - 1));
    fill(menu, menuShown.length ? menuShown.map((s, i) => el("div", { class: "slash-item" + (i === menuAt ? " on" : ""), role: "option", "aria-selected": String(i === menuAt),
        onmousedown: e => { e.preventDefault(); take(s.name); } }, el("span", { class: "slash-name" }, "/" + s.name), el("span", { class: "slash-says" }, s.description)))
        : el("div", { class: "slash-none" }, skillList.length ? "No skill of that name." : "No skills installed. Keyhole reads them from ~/.claude/skills and the working folder's .claude/skills."));
    menu.hidden = false;
    menu.querySelector(".slash-item.on")?.scrollIntoView({ block: "nearest" });
}
const take = name => { box.value = `/${name} `; menu.hidden = true; tall(); drawComposer(); box.focus(); };
/** A key the open menu takes: true where it did. */
function steer(e) {
    if (menu.hidden) return false;
    if (e.key === "Escape") { menu.hidden = true; e.preventDefault(); e.stopPropagation(); return true; }
    if (!menuShown.length) return false;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { menuAt = (menuAt + (e.key === "ArrowDown" ? 1 : menuShown.length - 1)) % menuShown.length; drawMenu(); }
    else if ((e.key === "Enter" && !e.shiftKey && !e.isComposing) || e.key === "Tab") take(menuShown[menuAt].name);
    else return false;
    e.preventDefault();
    return true;
}
const waiting = el("div", { class: "pending" }), action = el("span", { class: "action" });
const picker = el("input", { type: "file", accept: "image/*", multiple: true, hidden: true, onchange: e => { attach(e.target.files); e.target.value = ""; } });
const more = el("button", { type: "button", class: "icon-btn", "aria-label": "Add a picture",
    onclick: () => (page.state.status.sees ? picker.click() : ((page.hint = "This model does not see pictures."), drawComposer())) }, sign("attach"));
const asks = el("input", { type: "checkbox", checked: true, onchange: e => post("/api/allow", { all: !e.target.checked }) }), asksWords = el("span");
const asksSwitch = el("label", { class: "switch asks" }, asks, asksWords);
const under = el("p", { class: "under" });
const claudeBar = el("p", { class: "claude-bar", role: "status", hidden: true });
export const composer = el("footer", { class: "composer" }, jump, el("div", { class: "column" }, claudeBar, statusLine, waiting,
    el("div", { class: "entry" }, menu, box, el("div", { class: "controls" }, more, picker, asksSwitch, action)), under));
export const focusBox = () => box.focus();

function tall() { box.style.height = "auto"; box.style.height = Math.min(box.scrollHeight, 260) + "px"; }

export function drawComposer() {
    const state = page.state, s = state.status, can = s.ready && !state.busy && (box.value.trim() || pending.length);
    // The thumbnails are built again only when the pictures have changed, not at each of the engine's figures: a remove
    // button keeps its focus, and the pictures are not decoded again many times a second.
    if (drawnAdded !== added) {
        drawnAdded = added;
        fill(waiting, pending.map((p, i) => el("span", { class: "shot" }, viewable(`data:${p.media_type};base64,${p.data}`, `Picture ${i + 1} to send`),
            el("button", { type: "button", "aria-label": `Remove picture ${i + 1}`, onclick: () => { pending.splice(i, 1); added++; drawComposer(); } }, "×"))));
        waiting.hidden = !pending.length;
    }
    const now = state.busy ? "stop" : "send";
    if (action.dataset.now !== now) { // only when it changes: a button that is being pressed is not replaced under the pointer
        action.dataset.now = now;
        fill(action, state.busy ? el("button", { type: "button", class: "btn danger stop", onclick: () => post("/api/stop") }, sign("stop", 14), "Stop")
            : el("button", { type: "button", class: "btn primary send", "aria-label": "Send", onclick: send }, sign("send", 15)));
    }
    if (!state.busy) action.firstChild.disabled = !can;
    more.classList.toggle("off", !s.sees);
    more.title = s.sees ? "Add a picture (or paste one, or drop it on the window)" : "This model does not see pictures";
    asks.checked = !state.allow;
    asksWords.textContent = state.allow ? "Ask first: off" : "Ask first"; // the switch keeps its name; what each state means is in its title
    asksSwitch.title = state.allow ? "Commands run at once, and a command can do whatever you can do on this PC" : "Asks before commands, new sites and files outside this folder";
    asksSwitch.classList.toggle("off", !!state.allow);
    const claude = state.app?.claude?.open;
    claudeBar.hidden = !claude;
    claudeBar.textContent = claude ? "Claude Code is using the engine in its terminal. The chat waits until that terminal is closed." : "";
    under.textContent = page.hint || (!s.ready ? "Send waits for the model." : state.busy ? "" : "Enter sends, Shift+Enter starts a new line."); // while a turn runs, the status line says that Esc stops it
}
redraw.composer = drawComposer;
/** A starter's words put in the box, ready to send. */
redraw.write = words => { box.value = words; tall(); drawComposer(); box.focus(); };

let sending = false; // a message on its way: a second Enter or click before the host has answered sends nothing more
async function send() {
    const state = page.state;
    if (sending || !state.status.ready || state.busy || (!box.value.trim() && !pending.length)) return;
    sending = true;
    const answer = await post("/api/send", { text: box.value, images: pending });
    sending = false;
    page.hint = answer.status === 200 ? "" : `Not sent: ${answer.error}.`;
    if (answer.status === 200) { box.value = ""; pending.length = 0; added++; tall(); follow(); }
    drawComposer();
}

/** A picture pasted, dropped or picked, made no larger than the model looks at anyway, as a PNG. */
async function attach(files) {
    for (const picture of [...files].filter(f => f.type.startsWith("image/"))) {
        if (!page.state.status.sees) { page.hint = "This model does not see pictures."; break; }
        if (pending.length === 8) { page.hint = "Eight pictures a message at most."; break; }
        const bitmap = await createImageBitmap(picture).catch(() => null);
        if (!bitmap) { page.hint = `Not added: ${picture.name || "a picture"} is of a kind this window cannot read.`; continue; }
        const scale = Math.min(1, 1568 / Math.max(bitmap.width, bitmap.height));
        const side = n => Math.max(1, Math.round(n * scale)); // a strip a pixel wide stays one
        const canvas = el("canvas", { width: side(bitmap.width), height: side(bitmap.height) });
        canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
        pending.push({ media_type: "image/png", data: canvas.toDataURL("image/png").split(",")[1] });
        added++;
        page.hint = "";
    }
    drawComposer();
}
box.addEventListener("paste", e => { if ([...e.clipboardData.files].some(f => f.type.startsWith("image/"))) { e.preventDefault(); attach(e.clipboardData.files); } });
// Only files from outside the page are added: a drag that began in the page (a picture of the conversation, text)
// is not one, and nothing is added while a picture is open whole (viewer.js). Text dropped into the message box goes
// in as the browser puts it; whatever else is dropped is kept from the browser, which would open it in the window.
let inside = false;
document.addEventListener("dragstart", () => { inside = true; });
document.addEventListener("dragend", () => { inside = false; });
document.addEventListener("dragover", e => e.preventDefault());
document.addEventListener("drop", e => {
    if (e.target.closest?.("textarea, input") && !e.dataTransfer.types.includes("Files")) return void (inside = false);
    e.preventDefault();
    if (!inside && !viewing()) attach(e.dataTransfer.files);
    inside = false;
});
