// `keyhole-cli tune` (app/cli.mjs): what a tune is planned from, as a start is; the tune itself is app/tune/command.mjs.
import { KEYHOLE, engineExe } from "../common.mjs";
import { plan } from "../engine/modes.mjs";
import { tuneCommand } from "../tune/command.mjs";
import { choices, here, missing, startFor } from "./plan.mjs";

/** A tune of a start's file on this card (app/tune/command.mjs): `name` as `serve` takes it, else the start the app
 *  would make (plan.mjs, `startFor`); its files and flags as a start's, at a context of 32,768 unless a flag says another
 *  (a tune's session is short: a longer context only holds VRAM from the experts). */
export async function tune(name, given, { engine = [engineExe()], json = false, quiet = false, check = false, forget = false, share = false } = {}) {
    const start = startFor(name, given), { vars, flags } = choices(start, { ...given, flags: { KEYHOLE_CTX: "32768", ...given.flags } }), { file } = start;
    if (!here(vars.KEYHOLE_MODELS, file)) throw missing(given, file, vars.KEYHOLE_MODELS);
    delete vars.KEYHOLE_LORA; // the model as it is released, as "Measure this PC" runs it
    const made = plan(start.word, vars, KEYHOLE, flags);
    if (made.error) throw new Error(made.error);
    return await tuneCommand({ file, args: made.args, env: { ...process.env, ...vars, ...made.env }, port: +(vars.KEYHOLE_PORT ?? 8080), engine, check, forget, json, quiet, share });
}
