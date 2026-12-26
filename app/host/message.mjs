// The person's message: sent, and the last one sent again, as it was ("Try again") or changed ("Edit"). Sent again, it goes
// back to where it was first sent: what came after it, the whole reply, leaves the conversation, and what came before it
// stays to the letter, so that the engine keeps its context up to there. Only the last message, only while no reply is
// written, and only while the model still holds it: once a summary has taken its place (turn.mjs, `compact`), there is
// nothing to go back to. What the dropped reply did beyond the conversation:
//  - the files it wrote and edited: the person chooses, before anything is dropped, whether those changes stay or are
//    undone (changes.mjs, `stands`); the model is told of the ones that stay, since it no longer knows it made them;
//  - its background commands that still run are stopped (jobs.mjs, `drop`): their rows, which hold their Stop, go with it;
//  - what its other commands did stays, as it does where a call is undone.
import { fail } from "../common.mjs";
import { forget } from "../tools/files.mjs";
import { PICTURES } from "../tools/read.mjs";
import { titled } from "./chats.mjs";
import { sent, skills, wanted } from "./skills.mjs";

const NAMED = 20; // the files a note names at most

/** Where the person's last message is in the conversation `chat`: its item (`n`), and in what the model is sent its message
 *  (`at`) and the first block of it there (`from`: its pictures, the skills sent with it, its words; what the host told
 *  the model before them stays). Null where there is none, or where the model no longer holds it word for word. */
export function lastSent(chat) {
    const n = chat.items.findLastIndex(item => item.t === "user"), item = chat.items[n];
    const at = chat.messages.findLastIndex(m => m.role === "user" && m.content.at(-1)?.type !== "tool_result");
    if (!item || at < 0) return null;
    const words = !!item.text?.trim(), pictures = item.pictures?.length ?? 0, blocks = chat.messages[at].content;
    let own = pictures + words;
    for (let i = n + 1; chat.items[i]?.kind === "skill"; i++) own++;
    const from = blocks.length - own;
    if (!own || from < 0 || (words && blocks.at(-1).text !== item.text) || blocks.slice(from, from + pictures).some(b => b.type !== "image")) return null;
    return { n, at, from };
}

/** The calls that send a message, for the host's state `h` (start.mjs), with the page's events, the conversations' files, the
 *  turns and the record of what the calls did to files. */
export function messages(h, { tell, chats, turns, changes }) {
    const idle = () => { if (h.busy) throw fail(409, "a reply is being written: stop it first"); };
    /** Refuses a message that cannot be sent now. */
    function sendable(words, pictures) {
        const app = h.app;
        if (!tell.view().ready) throw fail(409, app && !app.looking() ? "the engine is not running: start it first" : h.status.view().ended ? "the engine has stopped" : "the engine is still loading the model");
        if (app?.claudeOpen()) throw fail(409, "Claude Code is using the engine: close its terminal first"); // one client at a time on one context
        if (!words.trim() && !pictures.length) throw fail(400, "nothing to send");
        if (pictures.length && !h.env.sees) throw fail(400, "this model does not see pictures");
    }

    /** Puts a message into the conversation: into what the model is sent first, and on the page only once it is there, so
     *  that the page never shows a message the model was not sent. */
    function put(words, pictures) {
        const chat = h.chat;
        chat.before = { skills: chat.skills ?? [], reads: chat.reads?.length ?? 0, saw: { ...chat.saw } }; // what the model had by then, for a message sent again
        // The skills this message asks for (skills.mjs): "/NAME" at its start, sent each time; a skill named in it,
        // once a conversation. Their instructions go before the person's words.
        const taken = wanted(words, skills(h.root)).filter(w => w.how === "slash" || !chat.before.skills.includes(w.skill.name)).flatMap(w => {
            try { return [{ name: w.skill.name, text: sent(w.skill) }]; } catch { return []; }
        });
        const ended = h.jobs?.told(chat.id, true); // background jobs that ended since the model was last told (jobs.mjs)
        turns.push("user", [...[...h.notes.map(note => note.text), ...(ended ? [ended] : [])].map(text => ({ type: "text", text })), ...pictures.map(source => ({ type: "image", source: { type: "base64", ...source } })),
            ...taken.map(s => ({ type: "text", text: s.text })), ...(words.trim() ? [{ type: "text", text: words }] : [])]);
        h.notes = [];
        chat.title ||= titled(words) || "A picture";
        chat.skills = [...new Set([...chat.before.skills, ...taken.map(s => s.name)])];
        tell.add({ t: "user", text: words, at: Date.now(), ...(pictures.length && { pictures }) }); // `at`: when it was sent, in ms
        for (const s of taken) tell.add({ t: "note", kind: "skill", text: `The skill ${s.name} goes to the model with this message.` });
    }
    const go = dropped => { turns.turn(dropped).catch(() => h.log("a turn ended with a failure of the host's own")); };

    /** Takes the last message (`last`, where `lastSent` found it) and all that came after it out of the conversation, with
     *  what the model learnt there. The note of a summary made since stays, before the message: the summary does too. */
    function drop(last, calls) {
        const chat = h.chat, m = chat.messages, gone = chat.items.slice(last.n), held = m[last.at].content.slice(0, last.from);
        m.length = last.at;
        if (held.length) m.push({ role: "user", content: held });
        chat.dropped = [...(chat.dropped ?? []), ...calls]; // no later call takes one of their ids (turn.mjs, `unused`)
        chat.skills = chat.before?.skills ?? [];
        if (chat.before) Object.assign(chat, { reads: chat.reads?.slice(0, chat.before.reads), saw: { ...chat.before.saw } });
        if (gone.some(item => item.kind === "full")) chat.full = false; // told again if it holds again
        if (!chat.items.slice(0, last.n).some(item => item.t === "user")) chat.title = ""; // the first message gives it
        h.notes = h.notes.filter(note => !calls.has(note.call));
        tell.drop(last.n);
        for (const item of gone) if (item.kind === "compact" && item.state !== "summarising" && !item.failed) tell.add(item);
        tell.emit({ type: "files", files: changes.summary() });
    }

    return {
        "POST /api/send": b => {
            idle();
            const words = String(b.text ?? "").slice(0, 1e6), images = Array.isArray(b.images) ? b.images.slice(0, 8) : [];
            if (images.some(i => !Object.values(PICTURES).includes(i?.media_type) || typeof i.data !== "string" || !/^[A-Za-z0-9+/]*=*$/.test(i.data))) throw fail(400, "a picture is png, jpeg, gif or bmp, in base64");
            const pictures = images.map(i => ({ media_type: i.media_type, data: i.data }));
            sendable(words, pictures);
            put(words, pictures);
            chats.save();
            go();
            return {};
        },
        // The last message again: `id` and `n`, its conversation and its item as the page has them; `text` and `pictures` (which of its pictures stay, by
        // their places), where it was edited. Where the reply to it changed files and `changes` does not say whether to
        // "keep" or to "undo" those changes, nothing is done and the answer says what stands, for the page to ask.
        "POST /api/again": b => {
            idle();
            const last = lastSent(h.chat);
            if (!last || b.id !== h.chat.id || b.n !== last.n) throw fail(409, last ? "it is no longer the last message" : "the last message is no longer there to go back to");
            const item = h.chat.items[last.n], words = b.text === undefined ? item.text : String(b.text).slice(0, 1e6);
            const pictures = (item.pictures ?? []).filter((picture, i) => !Array.isArray(b.pictures) || b.pictures.includes(i));
            sendable(words, pictures);
            const calls = new Set(h.chat.items.slice(last.n).filter(i => i.t === "tool").map(i => i.id)), stand = changes.stands(calls);
            if (stand.length && b.changes !== "keep" && b.changes !== "undo") {
                return { done: false, files: stand.length, why: stand.find(f => f.why)?.why ?? "", jobs: h.jobs?.of(h.chat.id, calls).length ?? 0 };
            }
            if (b.changes === "undo") changes.takeBack(stand); // refused, or cut short by a file that cannot be written: the reply stays
            else if (stand.length) h.notes.push({ text: `[The user dropped an earlier reply of yours to this message and kept its changes to ${stand.length === 1 ? "this file" : "these files"}: ${stand.slice(0, NAMED).map(f => f.name).join(", ")}`
                + `${stand.length > NAMED ? ` and ${stand.length - NAMED} more` : ""}. Read ${stand.length === 1 ? "it" : "them"} before you change ${stand.length === 1 ? "it" : "them"}.]` });
            forget(stand.map(f => f.target));
            const ended = h.jobs?.drop(h.chat.id, calls);
            drop(last, calls);
            put(words, pictures);
            chats.save(true);
            go(ended ?? Promise.resolve());
            return { done: true };
        },
    };
}
