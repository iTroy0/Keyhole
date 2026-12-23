// The last message sent again (host/message.mjs): "Try again" on the line under the last reply, which drops that reply and
// sends the message as it was, and "Edit" beside the time of the person's last message, which turns the message into a box
// in its place. The host says which message that is (`last`), if there is one to go back to; both are there only while no
// reply is written and the engine is ready. Where the reply changed files, the host answers with how many before it does
// anything, and the page asks in place whether those changes stay. The two buttons, the box and the question are put into
// the conversation's nodes, which are drawn anew by themselves (log.js), so they are put there again after each drawing.
import { ask } from "../pane/ask.js";
import { el, sign } from "./dom.js";
import { follow, nodeOf } from "./log.js";
import { page, post, redraw } from "./page.js";
import { viewable } from "./viewer.js";

const button = (cls, icon, label, title, onclick) => el("button", { type: "button", class: "msg-act " + cls, "aria-label": label, title, onclick }, sign(icon, 13));
const retry = button("again", "reload", "Try again", "Try again: drop this reply and send your message again", () => again());
const edit = button("edit", "edit", "Edit your message", "Edit your message and send it again", () => begin());
const bare = el("div", { class: "turn-end bare" }); // the line of a reply that has none: one that never came, or was cut off as the app ended
const slot = el("div", { class: "again-ask", hidden: true }); // the question about the files

let editing = null; // the message being edited: its conversation, its item's number, the box with its buttons (`node`) and its text's field
let sending = null; // the message on its way, or asked about: its conversation and its item's number

/** The buttons where they belong now, or nowhere; the box and the question with them. */
export function drawAgain() {
    const st = page.state, n = st.last, there = n != null && !st.busy && !page.gone, can = there && st.status.ready;
    if (editing && !(there && editing.chat === st.chat.id && editing.n === n)) end();
    if (sending && !(there && sending.id === st.chat.id && sending.n === n)) slot.answer?.(slot.safe); // it is another conversation now, or another message
    if (bare.parentElement && !(can && bare.parentElement === endOf(n))) bare.parentElement.replaceWith(bare.parentElement.firstChild);
    if (!can) { retry.remove(); edit.remove(); }
    else {
        const foot = nodeOf(n)?.querySelector(".user-foot"), line = lineOf(n);
        if (foot && edit.parentElement !== foot) foot.prepend(edit);
        if (line && retry.parentElement !== line) line.append(retry);
    }
    if (!editing) return void (can && slot.parentElement !== endOf(n) && endOf(n)?.append(slot));
    const user = nodeOf(n).matches(".user") ? nodeOf(n) : nodeOf(n).firstChild;
    editing.send.disabled = !can || !(editing.field.value.trim() || editing.kept.size);
    if (editing.node.parentElement === user) return;
    user.classList.add("editing");
    user.append(editing.node);
    tall();
}
/** The node of the last reply's last item, which has the line of its end under it: the item that has the turn's end, else
 *  the conversation's last. */
function endOf(n) {
    const items = page.state.chat.items, at = items.findLastIndex(item => item.end);
    return nodeOf(at > n ? at : items.length - 1);
}
/** The line under it, made where there is none. */
function lineOf(n) {
    const node = endOf(n);
    if (!node || node.classList.contains("turn-last")) return node?.querySelector(":scope > .turn-end");
    const wrap = el("div", { class: "turn-last" });
    node.replaceWith(wrap);
    wrap.append(node, bare);
    return bare;
}

/** The message sent again, with what the box holds where it was edited (`changed` gives it, as it is when it is sent); and
 *  what is asked before. Gives whether it was sent. */
async function again(changed = () => ({})) {
    if (sending) return false;
    sending = { id: page.state.chat.id, n: page.state.last };
    try {
        let answer = await post("/api/again", { ...sending, ...changed() });
        if (answer.status === 200 && !answer.done) {
            const files = `${answer.files} file${answer.files === 1 ? "" : "s"}`;
            const words = `The last reply changed ${files}${answer.jobs ? ` and left ${answer.jobs === 1 ? "a background command" : `${answer.jobs} background commands`} running, which will be stopped` : ""}.`
                + (answer.why ? ` They cannot be undone in one go: ${answer.why}.` : "");
            const choice = await ask(slot, words, [["keep", "Keep the changes"], !answer.why && ["undo", "Undo the changes"], ["no", "Cancel", "quiet"]].filter(Boolean), "no");
            if (choice === "no") return false;
            answer = await post("/api/again", { ...sending, ...changed(), changes: choice });
        }
        page.hint = answer.status === 200 ? "" : `Not sent: ${answer.error}.`;
        redraw.composer();
        if (answer.status === 200) follow();
        return answer.status === 200;
    } finally { sending = null; }
}

/** The person's last message as a box in its place: its pictures, each with a button that takes it off, its words, and Send
 *  and Cancel. Enter sends and Shift+Enter starts a new line, as in the message box; Esc cancels. */
function begin() {
    slot.answer?.(slot.safe);
    if (editing) end();
    const st = page.state, n = st.last, item = st.chat.items[n], pictures = item.pictures ?? [], kept = new Set(pictures.keys());
    const field = el("textarea", { class: "edit-text", rows: 1, value: item.text, "aria-label": "Your message", oninput: () => { tall(); drawAgain(); } });
    const shots = pictures.map((p, i) => el("span", { class: "shot" }, viewable(`data:${p.media_type};base64,${p.data}`, `Picture ${i + 1} of your message`),
        el("button", { type: "button", "aria-label": `Remove picture ${i + 1}`, title: "Remove the picture", onclick: e => { kept.delete(i); e.currentTarget.parentElement.remove(); field.focus(); drawAgain(); } }, "×")));
    const send = el("button", { type: "button", class: "btn small primary", onclick: () => submit() }, "Send");
    const box = el("div", { class: "edit-box" }, field, el("div", { class: "edit-acts" }, el("button", { type: "button", class: "btn small quiet", onclick: () => cancel() }, "Cancel"), send));
    const node = el("div", { class: "edit-message", role: "group", "aria-label": "Edit your message", onkeydown: e => {
        if (e.isComposing) return;
        if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); cancel(); }
        else if (e.key === "Enter" && !e.shiftKey && e.target === field) { e.preventDefault(); submit(); }
    } }, shots, box, slot);
    editing = { chat: st.chat.id, n, node, field, send, kept };
    drawAgain();
    new ResizeObserver(() => { if (editing?.field === field) tall(); }).observe(box); // a narrower box: its words take more lines
    field.focus();
    field.setSelectionRange(field.value.length, field.value.length);
}
async function submit() {
    if (!editing || editing.send.disabled) return;
    const box = editing, { field, kept } = box;
    if (!await again(() => ({ text: field.value, pictures: [...kept] }))) return field.focus();
    // Sent, it goes at once: the message in its place has the same number, so a page that drew nothing meanwhile (its window
    // out of sight) could not tell it from the one that was edited.
    if (editing === box) { end(); drawAgain(); }
}
/** The box away and the message as it was. */
function end() {
    editing.node.parentElement?.classList.remove("editing");
    editing.node.remove();
    editing = null;
}
function cancel() { end(); drawAgain(); edit.focus(); }
function tall() { const { field } = editing; field.style.height = "auto"; field.style.height = field.scrollHeight + "px"; }
