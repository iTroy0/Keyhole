// What a command of keyhole-cli is about (app/cli.mjs): the start a name asks for, and what that start is planned from, a
// flag's value over the caller's own variable over the app's setting over this PC's default (app/fit.mjs).
import fs from "node:fs";
import path from "node:path";
import { KEYHOLE, fold } from "../common.mjs";
import { nameOf } from "../engine/modes.mjs";
import { earlierFigures, fit, ramVars } from "../fit.mjs";
import { STARTS, bytes, where } from "../models/catalog.mjs";
import { present } from "../models/download.mjs";
import { ADVANCED, contexts, launch } from "../settings.mjs";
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

/** The start a name asks for: a start's word, else a file's first mode, in any case of letters and whatever stands between
 *  its parts; the word may go without its "qwen4-35b-" (iq4xs), the file's name without its "Qwen4-35B-A3B-" (UD-IQ4_XS),
 *  and a part of the file as it is on the drive (NAME-00001-of-00002.gguf) names it too. */
export function startOf(name) {
    if (!name) throw new Error("which model? keyhole-cli list names them");
    const typed = String(name), last = typed.split(/[\\/]/).at(-1), found = named(typed) ?? named(nameOf(last));
    const file = /\.gguf(_file)?$/i.test(typed), at = /^([A-Za-z]:|[.~]*)[\\/]/.test(typed);
    if (found && !at) return found;
    if (found) throw new Error(`a model is given by its name, not by its path: ${found.word}, and --models for the folder of the models' files where it is another than the app's`);
    if (file || at) throw new Error(`${last} is not a file of Keyhole's list, and keyhole-cli serves those alone: a model file of your own is started in Keyhole's window, with "Use own model"`);
    throw new Error(`there is no model ${typed}${meant(near(bare(typed), NAMES.map(names => [names[0], ...names.map(bare)]))) || ":"} keyhole-cli list names them`);
}

/** The start of a command that may go without a name: the app's own, its settings' mode where that file is here, else the
 *  first file here, as its Start page has it (app/web/screens/engine.js); with none here, the settings' mode. */
export function startFor(name, given) {
    if (name) return startOf(name);
    const set = STARTS.find(s => s.word === given.settings?.mode) ?? STARTS[0], folder = choices(set, given).vars.KEYHOLE_MODELS;
    return here(folder, set.file) ? set : STARTS.find(s => here(folder, s.file)) ?? set;
}

/** What a start of `start` is planned from, on this PC `pc`: the variables (a flag's value over the caller's own variable
 *  over the app's setting), with the models' folder, the context and the RAM always named; and the app's further flags. */
export function choices(start, { flags = {}, env = process.env, settings: kept, pc }) {
    // The context and the RAM an earlier version of the app settled from Flash-Next's file are auto here too, as the app
    // makes them at its next open (fit.mjs, `earlierFigures`).
    const settings = { ...kept, ...(!kept.fixed?.includes("figures") && earlierFigures(kept, pc)) };
    const set = launch(settings, start.word), own = Object.fromEntries(Object.entries(env).filter(([name]) => name.startsWith("KEYHOLE_")));
    const vars = { ...set.env, ...own, ...flags }, longest = contexts(start.word).at(-1);
    const ctx = +(vars.KEYHOLE_CTX ?? (contexts(start.word).includes(settings.context) ? settings.context : fit(start.file, pc).context ?? 32768));
    /** A value that does not do, said with where it came from: its flag, the caller's variable, or the app's setting. */
    const refused = (name, words) => new Error(`${flags[name] != null ? `${Object.keys(VALUES).find(flag => VALUES[flag].env === name)} ${flags[name]}` : own[name] != null ? `${name}=${own[name]}` : `${vars[name]}, the app's setting`}: ${words}`);
    const checked = (name, item, value) => { try { item.check(value); } catch (e) { throw refused(name, e.message); } };
    if (!Number.isInteger(ctx) || ctx < LEAST || ctx > longest) throw refused("KEYHOLE_CTX", `the context of ${start.file.id} is a whole number of tokens from ${LEAST} to ${longest}`);
    const { KEYHOLE_RAM_GB: ram, KEYHOLE_RAM_ROOMS: rooms } = ramVars(start.file, pc, ctx, vars);
    if (vars.KEYHOLE_RAM_GB != null) checked("KEYHOLE_RAM_GB", ADVANCED.ramGb, +ram); // a figure given; this PC's own may be less (an integrated GPU that holds every expert)
    checked("KEYHOLE_PORT", ADVANCED.port, +(vars.KEYHOLE_PORT ?? 8080));
    Object.assign(vars, { KEYHOLE_MODELS: path.resolve(KEYHOLE, vars.KEYHOLE_MODELS || "models"), KEYHOLE_CTX: String(ctx), ...(ram != null && { KEYHOLE_RAM_GB: String(ram) }), ...(rooms && { KEYHOLE_RAM_ROOMS: rooms }) });
    return { vars, flags: set.flags };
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
