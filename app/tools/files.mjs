// Where a path leads from the working folder, whether a tool may write there, and the tool Write.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { WINDOWS, fold, slash, sum } from "../common.mjs";
import { decoded, encoded } from "./text.mjs";

// The content of the last call that was refused (a create over a file, a replace that would drop most of one, a path
// out of the folder) or that the reply's limit cut off before its path: { chat, fits, text, frag, replace }. The model
// wrote it at 30 tokens a second, so it is not asked for again: a call of the same conversation (`chat`) for a file it
// was meant for (`fits(target)`: that file; for a path out of the folder, a file of the same name; any file where the
// call had no path) with no content, or with the same, writes it. A call for another file, such as an empty file that
// is meant to be empty, does not.
let kept = null;
/** Keeps a refused call's content for the files that `fits` takes, and gives the words that say so, up to what the next
 *  call has to have in it. */
const remember = (chat, text, frag, fits) => { kept = { chat, fits, text, frag }; return `Do not send the content again, it is remembered (${text.length} characters). Reply with a call that has`; };
// The refusal names the call to answer with: left to its habit, the model sends the content again (results/clients.md).
// `over`: the content starts as the file does, so it is the whole file again and not a next part: the call named replaces.
const confirm = (given, over) => {
    const [append, replace] = [`add it to the file's end`, `replace the file with it`];
    return `Do not send the content again, it is remembered. Reply with exactly this call to ${over ? replace : append}: path "${given}", mode "${over ? "replace" : "append"}", `
        + `and no content parameter (mode "${over ? "append" : "replace"}" would ${over ? append : replace} instead)`;
};
const first = text => text.trimStart().split("\n", 1)[0].trim(); // a text's first line that is not blank
// After a call cut inside its content: { chat, target, text }, the unfinished last line that was held back, for the next
// part of that file in that conversation; "" where the file itself ends inside that line.
let tail = null;
// The file the last call wrote: the one the model is in the middle of, if any.
let last = null;
/** The model has called another tool, or answers a new message (host/turn.mjs): it is in the middle of no file any more. */
export const elsewhere = () => { last = null; };
// The files that a write of this process made, or wrote whole: the model's own, which it may write anew; each with the
// digest of what the model's last call left in it, by which the host knows whether another hand has changed it since.
const made = new Map();
/** An edit of the model's has left `bytes` in the file `target` (edit.mjs): its own file is still its own. */
export const edited = (target, bytes) => { if (made.has(fold(target))) made.set(fold(target), sum(bytes)); };
// The replaces that were asked about (one that would drop most of a file), by file: the content each came with. The same
// call a second time is its confirmation, as `kept` has it, also where calls for other files came between, which forget
// what was kept: a reply's calls run one after another, and in one session a scaffold's favicon.svg of 749 characters
// was to be replaced by one of 354, refused, a call for another file ran, and the same replace in the next reply was
// refused again; the file was never written.
const refused = new Map();
/** A reply of the model's was dropped (host/message.mjs): it is in the middle of no file, and what that reply wrote to the
 *  files `targets` is no longer the model's own to write anew. */
export function forget(targets) {
    kept = tail = last = null;
    for (const target of targets) { made.delete(fold(target)); refused.delete(fold(target)); }
}
/** What the model is told of `write`'s modes, where the tool is declared (here, and by the chat window's host). */
export const MODES = "create: a new file (one you wrote or read earlier is written anew); append: add to a file's end; replace: overwrite a file. With no mode: create, or the next part of the file your last call wrote";

/** A path that the model has from a command, as Windows names it: Git Bash's /c/... is C:/..., and its /tmp is the folder of
 *  temporary files (a file that a command had put there was looked for in C:\tmp). */
export const meant = given => (WINDOWS ? given.replace(/^\/([a-z])(?=\/)/i, "$1:").replace(/^\/tmp(?=\/|$)/, () => os.tmpdir()) : given);

/** What is at `target` (fs.statSync's), or undefined: also where its path goes through a file, which Linux tells otherwise. */
export function statOf(target) {
    try { return fs.statSync(target, { throwIfNoEntry: false }); } catch (e) { if (e.code === "ENOTDIR") return undefined; throw e; }
}
const linkAt = target => { try { return fs.lstatSync(target).isSymbolicLink(); } catch { return false; } };

/** Where `given` (`meant`) leads from the working folder, which is the process's: the folder as it really is, the file's
 *  whole path, whether that path is inside the folder by its name, and, if it is, whether a link on the way leads out of it
 *  all the same. */
export function locate(given) {
    const root = fs.realpathSync(process.cwd());
    const within = p => fold(p) === fold(root) || fold(p).startsWith(fold(root) + path.sep);
    const target = path.resolve(root, meant(given));
    const inside = within(target);
    let folder = fold(target) === fold(root) ? root : path.dirname(target); // the nearest folder that exists, as it really is
    while (inside && !fs.existsSync(folder)) folder = path.dirname(folder);
    const linked = inside && (!within(fs.realpathSync(folder)) || linkAt(target));
    return { root, target, inside, linked };
}

/** Whether what is at `target` (`stat`: what fs.statSync says of it) is no file but a FIFO, a named pipe or a device, whose
 *  read waits until something writes to it, perhaps for good. On Windows a named pipe (\\.\pipe\NAME) is told from a file
 *  only by its name: one that begins \\.\ or \\?\ is a device's, but for a drive's path (\\?\C:\...). */
export const piped = (target, stat) => !stat.isFile() || /^[\\/]{2}[.?][\\/](?![a-z]:[\\/])/i.test(target);

/** Whether a file holds secrets, by its name: an environment file (.env, .env.local, prod.env), a private key, a kept
 *  sign-in. Not the example that goes with one (.env.example). Such a file's text goes to the model only at the person's
 *  word (host/allow.mjs), and a search of a folder passes it over (find.mjs). A net for the usual names, not a wall. */
export const secret = name => !/(^|\.)(example|sample|template|dist)(\.|$)/i.test(name)
    && /^(\.env(rc|\..+)?|.+\.env|.+\.(pem|key|pfx|p12|ppk|jks|keystore)|id_(rsa|dsa|ecdsa|ed25519)(_sk)?|[._]netrc|\.(pgpass|pypirc|npmrc|htpasswd|git-credentials)|credentials(\.json)?|client_secret.*\.json|secrets?\.(json|ya?ml|toml))$/i.test(name);

/** The codes of a temporary file or a rename refused where the file itself may still be written in place: on Windows a
 *  file that another program holds open without leave to delete it (C's and Python's open() hold files so there) refuses
 *  the rename with EPERM, where a plain write goes through; a folder that takes no new file refuses the temporary one. */
const HELD = new Set(["EPERM", "EACCES", "EBUSY"]);
const mayWrite = file => { try { fs.accessSync(file, fs.constants.W_OK); return true; } catch { return false; } };

/** Writes `text` over the file `target` so that no reader, and no crash, sees half of it: to a temporary file beside it
 *  (same folder, so the same file system), synced, then renamed over it, which is one step (portertech/filesystem-mcp-server's
 *  atomic write). The file keeps its permissions, and its name as the folder has it: on Windows an edit of readme.md gave
 *  README.md that name, which TypeScript refuses where another file imports it by the old one. It is written in place, as
 *  before, where it is not there (nothing to keep), where it is read-only (a rename would replace it on Linux; in place it
 *  is refused, as it was), where it has other hard links (a rename would part it from them), and where the temporary file
 *  or the rename is refused (`HELD`). Used where a file that is there is changed whole (Edit, Write's "replace");
 *  `writable` has already refused a link, so the rename never replaces one. */
export function atomic(target, text) {
    const st = fs.statSync(target, { throwIfNoEntry: false });
    if (!st || st.nlink > 1 || !mayWrite(target)) return fs.writeFileSync(target, text);
    const mode = st.mode & 0o7777, temp = path.join(path.dirname(target), `.${path.basename(target)}.${process.pid}.${Date.now().toString(36)}.tmp`);
    try {
        const fd = fs.openSync(temp, "wx", mode);
        try { fs.writeFileSync(fd, text); fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
        fs.chmodSync(temp, mode);
        fs.renameSync(temp, path.join(path.dirname(target), path.basename(fs.realpathSync.native(target))));
    } catch (e) {
        fs.rmSync(temp, { force: true });
        if (!HELD.has(e.code)) throw e;
        fs.writeFileSync(target, text);
    }
}

/** `target` as the file system names it: the nearest part of it that is there, by its own name (`realpathSync.native`
 *  gives .git for GIT~1, its 8.3 short name, for .GIT and for .git::$INDEX_ALLOCATION, and the place a link or a
 *  junction leads to), then the parts that are not there yet, as they are written. */
export function actual(target) {
    const rest = [];
    for (let up = path.dirname(target); !fs.existsSync(target) && up !== target; [target, up] = [up, path.dirname(up)]) rest.unshift(path.basename(target));
    return path.join(fs.realpathSync.native(target), ...rest);
}

/** The text of the file `target`, where its bytes are UTF-8 that reads back to the same bytes; else a refusal, as an
 *  error the model reads (`what`: the tool or the mode that would change the file). Read as UTF-8, every byte of another
 *  encoding (an é of Windows-1252, every character of UTF-16) becomes U+FFFD, and writing the text back puts that in
 *  place of each of them, in the whole file; appending UTF-8 to such a file mixes two encodings in it. */
export function utf8(given, target, what) {
    const bytes = fs.readFileSync(target), text = bytes.toString("utf8");
    if (!Buffer.from(text, "utf8").equals(bytes)) throw notText(given, what);
    return text;
}
const notText = (given, what) => new Error(`${given} is not UTF-8 text (it may be Windows-1252 or UTF-16): ${what} would change every character of it that is not ASCII, `
    + "so nothing was changed. Tell the user; whether to convert the file is theirs to decide");

const STANDS = /^(~|\$\{?(HOME|PWD|USER|USERPROFILE|TE?MP)\}?|%\w+%)([\\/]|$)/i; // a path that begins with what stands for a folder in a command
/** The whole path of the file `given` if a tool may write it, with the working folder: a file inside the folder,
 *  not through a link out of it, not in .git or .claude (what is written there can run as code or change what
 *  the model is allowed), by whatever name the path reaches them. Otherwise the refusal, as an error the model reads.
 *  ~, $HOME or %TEMP% is what a command has it for: taken for a name, ~/notes.txt made a folder named ~ in the project, and
 *  the `rm -r ~` that is to remove it removes the home folder. On Windows a name holds no ":" (a stream of a file, or
 *  .git::$INDEX_ALLOCATION, the folder .git itself), does not end in a dot or a space (which Windows' programs drop, so
 *  that ".git." is .git to them), and is not one that Windows keeps for a device: a file named nul can be made, but
 *  Explorer cannot delete it and git cannot add it. */
export function writable(given) {
    const { root, target, inside, linked } = locate(given);
    if (!given || !inside || fold(target) === fold(root) || (STANDS.test(given) && !fs.existsSync(path.join(root, given.split(/[\\/]/)[0])))) throw new Error(`${given || "no path"}: give a file inside the working folder ${root}`);
    const parts = path.relative(root, target).split(path.sep);
    if (WINDOWS && parts.some(part => part.includes(":") || /[. ]$/.test(part))) throw new Error(`${given}: a name on Windows holds no ":" and does not end in a dot or a space`);
    if (WINDOWS && parts.some(part => /[<>"|?*\x00-\x1f]/.test(part))) throw new Error(`${given}: a name on Windows holds none of < > " | ? *`);
    if (WINDOWS && parts.some(part => /^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/i.test(part))) throw new Error(`${given}: a name that Windows keeps for a device is no file's`);
    const real = path.relative(fs.realpathSync.native(root), actual(target)).split(path.sep);
    if ([...parts, ...real].some(part => /^\.(git|claude)$/i.test(part))) throw new Error("nothing is written into .git or .claude");
    if (linked) throw new Error(`${given}: a link leads out of the working folder`);
    return { root, target };
}

/** A call's content up to its last whole line, and that line's unfinished rest, where the reply's limit cut the call inside
 *  it (`cut`: the member that was cut); the content whole and null where it did not. */
function parted(content, cut) {
    if (!cut) return [content, null];
    const frag = content.slice(content.lastIndexOf("\n") + 1);
    if (frag.length === content.length || frag.length > 400) return [content, ""]; // no whole line before it, or too long to say again: written as it came
    return [content.slice(0, content.length - frag.length), frag];
}
/** What a call gives as content, as text: the JSON of an object (a file's own, written without quotes); "" where there is none. */
const textOf = content => (content !== null && typeof content === "object" ? JSON.stringify(content, null, 2) : String(content ?? ""));

/** The words for a Write whose path may not be written (`e`: `writable`'s refusal), its content kept. One was seen with a
 *  single folder's name wrong in a whole path, and the file's 14,938 characters were written again (two minutes): the
 *  answer names the path that the wrong one's last parts make under the folder, where its folder is there. The host refuses
 *  such a call before the tool runs, as it is never allowed (host/allow.mjs), and takes its words from here (host/turn.mjs). */
export function misplaced(given, content, e, { chat = "", cut = "" } = {}) {
    const [text, frag] = parted(textOf(content), cut);
    if (!text || !/give a file inside the working folder/.test(e.message)) return e;
    if (!given) return new Error(`${cut ? "the reply's length limit cut this call off before its path, so nothing was written" : e.message}. ${remember(chat, text, frag, () => true)} the path, the mode, and no content parameter`);
    const parts = given.split(/[\\/]+/).filter(part => part && part !== "." && part !== ".." && !/^([a-z]:|~|\$\{?\w+\}?|%\w+%)$/i.test(part)), here = fs.realpathSync(process.cwd());
    const right = parts.map((part, i) => parts.slice(i).join("/")).find(rest => fs.existsSync(path.dirname(path.join(here, rest))));
    // For the file the wrong path meant: one of its name, in whichever folder the model then names.
    const name = fold(parts.at(-1) ?? "");
    return new Error(`${e.message}, by its path from there${right ? ` (as "${right}")` : ""}. ${remember(chat, text, frag, t => fold(path.basename(t)) === name)} `
        + `${right ? `the path "${right}"` : "a path inside the working folder"}, the mode, and no content parameter`);
}

/** Writes `content` to the file `given` inside the working folder: mode "create" (the file must not exist yet,
 *  unless a write of this process made it, or `known` says it is the conversation's own: then it is written anew),
 *  "append" or "replace". `known(target)`, the host's word (start.mjs): the file was made since the conversation began
 *  (a scaffold's file, a build's) or the model has read it there, so a write over it is meant and not blind. In one
 *  session three creates over the files a scaffold's command had just made were refused, and the model sent each
 *  file's content again. Nothing outside the folder, through a link out of it, or in .git or .claude (`writable`). A
 *  replace by less than half of what the file holds is done only when confirmed: a next part sent with the wrong mode
 *  would lose the file's first part. A refused call's content is kept for its confirmation (`kept`); any other call
 *  forgets it. `cut`: the member inside which the reply's limit cut the call off (the server ended the call there and
 *  names the member, server.rs). Inside the path or the mode, nothing is written. Inside the content, what came is
 *  written up to its last whole line, and the answer says which line is unfinished and where it stops. That line is held
 *  back (`tail`) because the model goes on in one of two ways (both seen, results/clients.md): from where its text
 *  stopped, and then what was held back is put before the next part; or with that line written again, whole.
 *  `chat`: the conversation the call is of, whose alone the kept content and the held back line are. A file that is
 *  not UTF-8 is not appended to (`utf8`). What is written ends its lines as the file does and stays in its encoding.
 *  `stale(target)`, the host's word too (changes.mjs): the file is not as the model last read or wrote it; then it is
 *  written over only once the model has read it again. Says what the file then holds. */
export function write(given, content, mode = "create", cut = "", known = null, chat = "", stale = null) {
    if (cut && cut !== "content") throw new Error(`the reply's length limit cut this call off inside its ${cut}: nothing is written. Send the call again`);
    mode = mode.trim().toLowerCase();
    const unsaid = mode === "", none = content === undefined || content === null; // a call that named no mode; one with no content, not even an empty one
    if (unsaid) mode = "create";
    const flags = { create: "wx", append: "a", replace: "w" }, sent = content;
    let frag; // of a call that was cut: its unfinished last line, held back
    [content, frag] = parted(textOf(content), cut);
    if (!flags[mode]) throw new Error("mode is create, append or replace" + (content && given ? `. ${remember(chat, content, frag, t => fold(t) === fold(locate(given).target))} the path "${given}", one of these modes, and no content parameter` : ""));
    let place;
    try { place = writable(given); } catch (e) { throw misplaced(given, sent, e, { chat, cut }); }
    const { root, target } = place;
    // The kept content confirmed: a call of its conversation for its file (`fits`) without content, or with it again.
    const again = kept && !cut && kept.chat === chat && kept.fits(target) && (content === "" || content === kept.text) ? kept : null;
    kept = null;
    if (again) [content, frag] = [again.text, again.frag];
    const keep = replace => (kept = { chat, fits: t => fold(t) === fold(target), text: content, frag, replace });
    const stat = statOf(target), there = !!stat?.isFile(), raw = there ? fs.readFileSync(target) : null;
    const text = raw && decoded(raw), held = text?.text ?? raw?.toString("utf8") ?? ""; // what the file holds, in whichever encoding (text.mjs)
    // A path that is a folder's, or that goes through a file: the system's words for either say something else.
    if (stat?.isDirectory()) throw new Error(`${given} is a folder` + (content && `. ${remember(chat, content, frag, t => fold(t).startsWith(fold(target) + path.sep))} the path with the file's name in it, the mode, and no content parameter`));
    for (let up = path.dirname(target); fold(up) !== fold(root); up = path.dirname(up)) if (statOf(up)?.isFile()) throw new Error(`${slash(path.relative(root, up))} is a file, so ${given} cannot be in it: give another path`);
    // A call without content is the confirmation of a refused one, or it makes an empty file. Where nothing is remembered
    // for it, because another file's call came between, it emptied the model's own file or "appended 0 characters", and the
    // model took the text for written.
    if (none && !again && held) throw new Error(`this call has no content, and none is remembered for ${given}: nothing was written. Send the call with its content`);
    const same = first(content) !== "" && first(content) === first(held); // it starts as the file does: the whole file again, not a next part
    // A call that named no mode, for the file the last call wrote: that file's next part, unless the content starts as
    // the file does. The model left the mode out in 6 of 22 calls of one session, each the next part of the file it
    // was writing (results/clients.md). A file from before that exists is asked about, as a create over it is: content
    // added by mistake to a file from before would have to be written again. So is one where anything came in between
    // (`elsewhere`): a script written anew a turn and 21 calls later, its first line worded a little otherwise, was put
    // under the old one, and the file held both.
    const next = unsaid && last === fold(target) && there && !same;
    if (next) mode = "append";
    // A file that a write of this process made is the model's to write anew, by "create" as by "replace": refused, it
    // wrote the same text under another name (twice in one session, and the kept text was asked for in neither case:
    // results/clients.md). In the records a next part with the wrong mode came with no mode at all (8 of 8), and a
    // "create" over a file that exists held the whole file (3 of 3). So a mode has to be named, or the content has to
    // start as the file does: a call with no mode and another start, for a file that the last call did not write, is
    // asked about as before, since it may be a next part.
    // In the app, whose person may change it in between (or in another conversation), it is so only while it is as a call
    // of the model's left it.
    const wrote = there && (known ? made.get(fold(target)) === sum(raw) : made.has(fold(target))), own = wrote || (there && !!known?.(target)), named = mode;
    if (own && mode === "create" && (!unsaid || same)) mode = "replace";
    // What another hand has put into a file since the model last saw it is not written over unseen: the person's own work
    // of an hour in another program was, without a word.
    if (mode === "replace" && stale?.(target)) {
        keep(true);
        throw new Error(`${given} was changed since you last read or wrote it, by the user, a command or another program, so nothing was written. Read it first. Do not send the content again, it is remembered: after that Read, a call with path "${given}", mode "replace" and no content parameter writes it`);
    }
    // A replace that would drop more than half of what the file holds is done only when confirmed: a next part sent with
    // the wrong mode would lose the file's first part. For the model's own file that is asked only where the content
    // looks like a next part: under half as long, beginning otherwise than the file does, and not sent as a "replace"
    // by name, which no next part was (those of the records came with no mode at all, 8 of 8). Nor is it asked for a
    // file that is the conversation's own by the host's word alone (`known`): no write of this process made it, so the
    // model is not in the middle of writing it in parts. A call that names "replace" is answered with the replace to
    // confirm, also over a file from before: told to append, the model sent a scaffold's shorter file again and again. An
    // empty content is asked about over any file.
    const twice = content !== "" && refused.get(fold(target)) === content; // this replace, with this content, was asked about before
    if (mode === "replace" && !again?.replace && !twice && content.length < held.length / 2 && !(own && content && (same || named === "replace" || !wrote))) {
        keep(true);
        refused.set(fold(target), content);
        throw new Error(`${given} holds ${held.length} characters and this content ${content.length}: mode "${named}" would ${named === "create" ? "write the file anew and " : ""}drop the rest, so nothing was written. ${confirm(given, own || named === "replace")}`);
    }
    // The next part after a cut call. It starts the unfinished line again (with that line; after blank space only, with
    // blank space of its own), or it goes on from where the model's text stopped: then what was held back comes first.
    if (mode === "append" && raw && !Buffer.from(held, "utf8").equals(raw)) throw notText(given, 'mode "append"');
    const lead = mode === "append" && tail?.chat === chat && tail.target === fold(target) ? tail.text : null; // null: no call for this file was cut
    if (lead && !(lead.trim() ? content.replace(/^\n+/, "").startsWith(lead) : /^\s/.test(content))) content = lead + content;
    let out = content; // as the file gets it
    const notes = [];
    // What is added begins a line of its own. After a last line without an end, "node_modules/" added to a .gitignore made
    // "distnode_modules/" of its last line; only a call that was cut inside a line goes on in it.
    if (mode === "append" && lead === null && held && !held.endsWith("\n") && out && !/^\r?\n/.test(out)) {
        out = "\n" + out;
        notes.push("the file's last line had no end: one was put before this");
    }
    // The lines end as the file's do: the model writes \n, git for Windows checks files out with \r\n, and a file with some
    // lines of each, or with all of them changed, is what the person's next diff shows. cmd reads a batch file whose lines
    // end in \n alone wrongly at times (a label not found: 3 of 120 files).
    const batch = /\.(bat|cmd)$/i.test(target) && (!held || mode === "replace");
    if ((batch || /\r?\n/.exec(held)?.[0] === "\r\n") && out.includes("\n") && !out.includes("\r\n")) {
        out = out.replaceAll("\n", "\r\n");
        notes.push(`its lines end in CR LF, as ${batch ? "cmd needs them" : "the file's do"}`);
    }
    // And a file written anew stays in its encoding, or the person is asked: a program that reads UTF-16 or Windows' older
    // encoding (a .reg file, an old program's .ini) does not take UTF-8.
    const bytes = mode === "replace" && raw?.length ? encoded(out, raw) : out;
    if (bytes === null && !again?.replace && !twice) {
        keep(true);
        refused.set(fold(target), content);
        throw new Error(`${given} is ${text ? `in ${text.as}, which has no sign for some of this content` : "no text file"}, and mode "replace" would make UTF-8 text of it, so nothing was written. Ask the user whether that may be. If so, reply with path "${given}", mode "replace" and no content parameter: the content is remembered`);
    }
    if (mode === "replace" && text?.as) notes.push(bytes ? `in ${text.as}, as it was` : "in UTF-8 now");
    fs.mkdirSync(path.dirname(target), { recursive: true });
    try {
        if (mode === "replace" && there) atomic(target, bytes ?? out); else fs.writeFileSync(target, out, { flag: flags[mode] });
    } catch (e) {
        // A write that failed in the middle (the drive is full) leaves no half of a new file, nor of what was to be added.
        if (e.code !== "EEXIST") { try { if (!there) fs.rmSync(target, { force: true }); else if (mode === "append") fs.truncateSync(target, raw.length); } catch {} throw e; }
        keep(false);
        // In the app a file from before that the model has not read is the person's, and what is in it decides what is right.
        // The answer was "exactly this call", mode "append": a second README under the one that is there.
        const next = own ? `Do not send the content again, it is remembered. Reply with path "${given}", no content parameter and the mode you mean: "replace" if the content is the whole file written anew, "append" if it goes on from the file's end`
            : known ? `You have not read it: Read it first. Do not send the content again, it is remembered: after that, a call with path "${given}", mode "replace" and no content parameter writes it in the file's place (mode "append": at its end)` : confirm(given, same);
        throw new Error(`${given} exists (${fs.statSync(target).size} bytes) and ${own ? "this call named no mode" : 'mode "create" never overwrites'}, so nothing was written. ${next}`);
    }
    if (tail?.chat === chat && tail.target === fold(target)) tail = null;
    last = fold(target);
    refused.delete(last);
    const left = fs.readFileSync(target), now = decoded(left)?.text ?? "";
    if (!there || mode === "replace" || wrote) made.set(last, sum(left)); // made by this call, or written whole by it: the model's own from now on
    const holds = `${path.relative(root, target)} now holds ${now.length} characters in ${now ? now.split("\n").length - now.endsWith("\n") : 0} lines`;
    if (frag === null) return `${mode === "append" ? "appended" : "wrote"} ${content.length} characters: ${holds}`
        + notes.map(note => ` (${note})`).join("")
        + (next ? ` (the call named no mode and the file exists, so the content went to its end; mode "replace" writes a file anew)` : "")
        + (own && named === "create" ? ` (the file was ${wrote ? "written earlier in this session" : "made or read in this conversation"}: it is written anew)` : "");
    if (frag || !now.endsWith("\n")) tail = { chat, target: fold(target), text: frag };
    // The answer asks for what the model does by itself more often than not: to go on from where its text stopped.
    return `the reply's length limit cut this call off: ${holds}`
        + (frag.trim() ? `. The content stopped inside this line:\n${frag}\nGo on from exactly where it stops`
            : ` and ends with the line:\n${now.trimEnd().split("\n").pop().slice(-200)}\nGo on from ${now.endsWith("\n") ? "the line after it" : "exactly there"}`)
        + `, in a call with mode "append"; do not write again what the file holds`;
}
