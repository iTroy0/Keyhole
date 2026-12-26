// What a command of keyhole-cli is about (app/cli.mjs): the start a name asks for, what that start is planned from, a
// flag's value over the caller's own variable over the app's setting over this PC's default (app/fit.mjs), and its plan.
import fs from "node:fs";
import path from "node:path";
import { KEYHOLE, fold } from "../common.mjs";
import { inspect } from "../engine/inspect.mjs";
import { nameOf, plan } from "../engine/modes.mjs";
import { beginNano, earlierFigures, fit, ramVars } from "../fit.mjs";
import { releaseHome } from "../host/update-install.mjs";
import { STARTS, bytes, where } from "../models/catalog.mjs";
import { present } from "../models/download.mjs";
import { ADVANCED, OWN, contexts, launch, ownFiles } from "../settings.mjs";
import { gb } from "../terminal.mjs";
import { VALUES } from "./commands.mjs";
import { meant, near } from "./near.mjs";

const LEAST = 4096; // the shortest context, as the app's own --ctx has it (main.mjs)

/** A name by its letters and digits alone, in small letters: "UD-IQ4_XS" and "ud-iq4-xs" are one. */
const bare = name => String(name).toLowerCase().replace(/[^a-z0-9]/g, "");
/** The names each start goes by, its word first: the word, and without its "qwen4-35b-"; and of a file's first mode the
 *  file's name, and without its "Qwen4-35B-A3B-". Each is one start's alone, by its letters and digits (app/tests/cli/names.mjs). */
export const NAMES = STARTS.map(s => [s.word, s.word.replace(/^qwen4-35b-/, ""), ...(s === STARTS.find(o => o.file === s.file) ? [s.file.id, s.file.id.replace(/^Qwen4-35B-A3B-/, "")] : [])]);
const named = name => STARTS[NAMES.findIndex(names => names.some(n => bare(n) === bare(name)))];
/** The start of a model file of one's own, `p` of the settings' `own` ("Use own model" in the app): its name is its file's. */
export const ownStart = p => ({ word: OWN, own: p, file: { id: p.name, quant: "a file of one's own" } });

/** The start a name asks for: a start's word, else a file's first mode, in any case of letters and whatever stands between
 *  its parts; the word may go without its "qwen4-35b-" (iq4xs), the file's name without its "Qwen4-35B-A3B-" (UD-IQ4_XS),
 *  and a part of the file as it is on the drive (NAME-00001-of-00002.gguf) names it too. Else one of `own`, the files of
 *  one's own, by the name the app shows. */
export function startOf(name, own = []) {
    if (!name) throw new Error("which model? keyhole-cli list names them");
    const typed = String(name), last = typed.split(/[\\/]/).at(-1), forms = [typed, nameOf(last)].map(bare), found = named(typed) ?? named(nameOf(last));
    const file = /\.gguf(_file)?$/i.test(typed), at = /^([A-Za-z]:|[.~]*)[\\/]/.test(typed);
    const mine = own.find(p => p.name.toLowerCase() === typed.toLowerCase()) ?? own.find(p => forms.includes(bare(p.name)) || fold(p.model) === fold(path.resolve(typed)));
    if ((found || mine) && !at) return found ?? ownStart(mine);
    if (found || mine) throw new Error(`a model is given by its name, not by its path: ${found ? `${found.word}, and --models for the folder of the models' files where it is another than the app's` : mine.name}`);
    if (file || at) throw new Error(`${last} is not a file of Keyhole's list: a model file of your own is added in Keyhole's window, with "Use own model", and served here by the name it has there`);
    throw new Error(`there is no model ${typed}${meant(near(bare(typed), [...NAMES, ...own.map(p => [p.name])].map(names => [names[0], ...names.map(bare)]))) || ":"} keyhole-cli list names them`);
}
/** Whether a name is NemoChonk-Nano's own, no file's: a pull, a serve or a tune then takes the file of it that suits this PC. */
export const namesNano = name => ["nemochonk", "nemochonknano", "nemochonknano95ba7bpreview"].includes(bare(name ?? ""));
/** The start of the file of NemoChonk-Nano picked for this PC (app/fit/picks.mjs); with `folder` the one picked of its files there, where there are
 *  any: the first of them where none of those loads here or this PC is not read, whose start then says why it does not. */
export function nanoStart(given, folder = null) {
    const all = STARTS.filter(s => s.file.kind === "nemo"), there = folder ? all.filter(s => here(folder, s.file)) : [];
    const id = beginNano(given.pc, 0, given.loads, there.length ? there.map(s => s.file.id) : null), pick = all.find(s => s.file.id === id) ?? there[0];
    if (pick) return pick;
    throw new Error(given.pc?.gpu ? "no file of NemoChonk-Nano loads on this PC: keyhole-cli list says which files fit it" : "which file of NemoChonk-Nano? This PC's GPU could not be read, so none is picked for it: keyhole-cli list names them");
}
/** Why a file of NemoChonk-Nano does not load on this PC, by its figures `f` (app/fit.mjs) at the context they are of, and what would; "" where it does,
 *  where this PC's parts are not read, and for the other models. */
export function noLoad(file, f) {
    if (file.kind !== "nemo" || f?.fits == null || !(f.short > 0 || f.more > 0)) return "";
    if (!(f.more > 0) && f.loadsAt) return `${file.id} does not load on this PC's card at a context of ${f.full.toLocaleString("en-US")}: ${f.loadsAt.toLocaleString("en-US")} is the longest it has the VRAM for`;
    return `${file.id} does not load on this PC: it lacks ${[f.short > 0 && `${f.short} GB of VRAM`, f.more > 0 && `${f.more} GB of RAM`].filter(Boolean).join(" and ")}`;
}
/** `startOf` for a command of the list's files alone, which refuses a file of one's own: `why` ends the sentence. */
export function listed(name, { settings }, why) {
    const start = startOf(name, settings?.own);
    if (start.own) throw new Error(`${start.own.name} is a file of your own (${start.own.model}), not one of Keyhole's list: ${why}`);
    return start;
}

/** The start of a serve or a tune, which may go without a name: then the app's own, its settings' mode where that file is
 *  here, else the first file here, as its Start page has it (app/web/screens/engine.js); with none here, the settings'
 *  mode. A file of one's own may have the name of one of the list's, being the same file in another folder: that name is
 *  the list's file where it is here, else one's own. */
export function startFor(name, given) {
    const { mode, own = [], ownId } = given.settings ?? {};
    if (namesNano(name)) return nanoStart(given, folderOf(given));
    if (name) {
        const start = startOf(name, own), mine = !start.own && own.find(p => bare(p.name) === bare(name));
        return mine && !here(folderOf(given), start.file) ? ownStart(mine) : start;
    }
    const chosen = mode === OWN && own.find(p => p.id === ownId);
    if (chosen && fs.existsSync(chosen.model)) return ownStart(chosen);
    const set = STARTS.find(s => s.word === given.settings?.mode) ?? STARTS[0], folder = choices(set, given).vars.KEYHOLE_MODELS;
    return here(folder, set.file) ? set : STARTS.find(s => here(folder, s.file)) ?? set;
}

/** What a start of `start` is planned from, on this PC `pc`: the variables (a flag's value over the caller's own variable
 *  over the app's setting), with the models' folder, the context and the RAM always named; and the app's further flags.
 *  `loads`: this PC's own past loads (engine/load.mjs), by which the RAM is reckoned where there are some, as the app does.
 *  For a file of one's own, as the app has it: the settings' context, or the longest its family takes below it, else
 *  32,768, and the family's own RAM, which the plan names. */
export function choices(start, { flags = {}, env = process.env, settings: kept, pc, loads }) {
    // The context and the RAM an earlier version of the app settled from Flash-Next's file are auto here too, as the app
    // makes them at its next open (fit.mjs, `earlierFigures`).
    const settings = { ...kept, ...(!kept.fixed?.includes("figures") && earlierFigures(kept, pc)) };
    const set = launch(settings, start.word), own = Object.fromEntries(Object.entries(env).filter(([name]) => name.startsWith("KEYHOLE_")));
    const vars = { ...set.env, ...own, ...flags }, takes = contexts(start.word, start.own?.family), longest = takes.at(-1), file = start.own ? undefined : start.file;
    const ctx = +(vars.KEYHOLE_CTX ?? takes.findLast(n => (start.own ? n <= settings.context : n === settings.context)) ?? fit(file, pc).context ?? 32768);
    /** A value that does not do, said with where it came from: its flag, the caller's variable, or the app's setting. */
    const refused = (name, words) => new Error(`${flags[name] != null ? `${Object.keys(VALUES).find(flag => VALUES[flag].env === name)} ${flags[name]}` : own[name] != null ? `${name}=${own[name]}` : `${vars[name]}, the app's setting`}: ${words}`);
    const checked = (name, item, value) => { try { item.check(value); } catch (e) { throw refused(name, e.message); } };
    if (!Number.isInteger(ctx) || ctx < LEAST || ctx > longest) throw refused("KEYHOLE_CTX", `the context of ${start.file.id} is a whole number of tokens from ${LEAST} to ${longest}`);
    const { KEYHOLE_RAM_GB: ram, KEYHOLE_RAM_ROOMS: rooms } = ramVars(file, pc, ctx, vars, loads);
    if (vars.KEYHOLE_RAM_GB != null) checked("KEYHOLE_RAM_GB", ADVANCED.ramGb, +ram); // a figure given; this PC's own may be less (an integrated GPU that holds every expert)
    checked("KEYHOLE_PORT", ADVANCED.port, +(vars.KEYHOLE_PORT ?? 8080));
    Object.assign(vars, { KEYHOLE_MODELS: path.resolve(KEYHOLE, vars.KEYHOLE_MODELS || "models"), KEYHOLE_CTX: String(ctx), ...(ram != null && { KEYHOLE_RAM_GB: String(ram) }), ...(rooms && { KEYHOLE_RAM_ROOMS: rooms }) });
    return { vars, flags: set.flags };
}

/** Why there is no engine to start: `program` is its file. */
const noEngine = program => new Error(releaseHome(KEYHOLE) ? `the engine is not in Keyhole's folder (${path.join(KEYHOLE, "bin", path.basename(program))}): an antivirus may have taken it, or the folder was not unpacked whole; unpack the release over it again`
    : `the engine is not built: cargo build --release --manifest-path engine/Cargo.toml in ${KEYHOLE} (docs/setup.md, step 5)`);
/** What a start with those `choices` runs on `engine`, its command (engine/modes.mjs, `plan`), once its file is here; else an
 *  error in words. A file of one's own is looked at by the engine first, as the app has it do before each start: what would
 *  stop at its load is said here, and the family that it finds gives the flags. */
export async function planned(start, { vars, flags }, given, engine) {
    const { own, file } = start;
    if (!own && !here(vars.KEYHOLE_MODELS, file)) throw missing(given, file, vars.KEYHOLE_MODELS);
    if (path.isAbsolute(engine[0]) && !fs.existsSync(engine[0])) throw noEngine(engine[0]);
    if (own && !fs.existsSync(own.model)) throw new Error(`the file of ${own.name} is not there now: ${own.model}`);
    const said = own && (await inspect(engine, ownFiles(own, false)));
    if (said && !said.ok) throw new Error(`${own.name} would not start: ${said.errors.join("; ") || "the engine's check says so"}`);
    const made = plan(own ? { own: { ...own, family: said.family } } : start.word, vars, KEYHOLE, flags);
    if (made.error) throw new Error(made.error);
    return made;
}

/** The models' folder of a command: a flag's, the caller's variable's, the app's setting, else models in Keyhole's folder. */
export const folderOf = ({ flags = {}, env = process.env, settings }) => path.resolve(KEYHOLE, flags.KEYHOLE_MODELS || env.KEYHOLE_MODELS || settings?.models || "models");
/** Whether all of an item of the catalog is in the models' folder; and how many of its bytes are, its parts that are whole
 *  and what came of the others' downloads. */
export const here = (folder, item) => item.shards.every(s => present(folder, item, s));
export const bytesHere = (folder, item) => item.shards.reduce((n, s) => {
    const file = path.join(where(folder, item), s.name);
    return n + (present(folder, item, s) ? s.size : Math.min(s.size, fs.statSync(`${file}.part`, { throwIfNoEntry: false })?.size ?? 0));
}, 0);

/** Why nothing can be said, brought or started of the models' folder `folder`, or "": it is the one of the app's settings
 *  and is not there (its drive not plugged in; `given.absent`), so nothing goes to another drive in its place; or it is one
 *  named for this command, by a flag or a variable, that is not there. */
export function notThere(given, folder) {
    const away = (given.absent ?? []).find(a => a.key === "models"), named = given.flags?.KEYHOLE_MODELS ?? (given.env ?? process.env).KEYHOLE_MODELS;
    if (away && fold(path.resolve(away.path)) === fold(folder)) return `${away.path}, the models' folder of the app's settings, is not there: plug in its drive, or name another with --models`;
    return named && !fs.existsSync(folder) ? `there is no folder ${folder}, which ${given.flags?.KEYHOLE_MODELS ? "--models" : "KEYHOLE_MODELS"} names` : "";
}
/** Where a file's parts lie, all of them at their sizes, though not where Keyhole looks: in the models' folder itself, as
 *  one has them who named the file's own folder, or whose other programs keep them so. A sentence, or "". */
export function misplaced(file, folder) {
    if (!file.shards.every(s => fs.statSync(path.join(folder, s.name), { throwIfNoEntry: false })?.size === s.size)) return "";
    return fold(path.basename(folder)) === fold(file.folder) ? `${file.id} is in ${folder}, but the models' folder is the one above it, where each model has a folder of its own: --models "${path.dirname(folder)}"`
        : `${file.id} lies in ${folder} itself, where Keyhole does not look for it: move its files into ${path.join(folder, file.folder)}`;
}
/** The error of a start whose file is not wholly in `folder`: how it comes there, or that the folder is not there. */
export function missing(given, file, folder) {
    const some = bytesHere(folder, file), part = some ? `only ${gb(some)} of ${file.id}'s ${gb(bytes(file))} are in ${folder}: keyhole-cli pull ${file.id} brings the rest` : `${file.id} is not in ${folder}: keyhole-cli pull ${file.id} brings it`;
    return new Error(notThere(given, folder) || misplaced(file, folder) || part);
}
