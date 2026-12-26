// What a start of NemoChonk-Nano takes on this PC: `fit` of app/fit.mjs for its files, reckoned as its load lays VRAM and RAM out
// (engine/src/nemo/ledger.rs, room.rs, open.rs). It differs from the other families' in three things. The room of a
// context's keys is made whole at the load, and experts lie in it, and in the rows of a long run, until the text comes: so a
// load holds as many experts at any context, a full one fewer, and a card that has not the room does not load at all
// (`vramShort`). VRAM holds about as many experts of each layer, so those that RAM is left with are of a layer's mean size.
// And the drafting head has 512 experts of its own, which want room as the model's do. app/tests/nemochonk.mjs holds the
// figures to the engine's own for cards of 6 to 32 GB.
import { evenly } from "../web/figures.js";
import { BUDGET, CARD, CONTEXTS, GB, GIB, KV_SHARE, OTHERS, ramMost, reserve } from "./pc.mjs";

const LAYERS = 28;
/** Bytes of VRAM a context's position takes, made at the load: 20,480 for the model's keys, 2,560 for its drafting head's and
 *  256 for the numbers that 64 positions at a time are sorted by. */
const KEYS = 20480 + 2560 + 256;
/** The least that a load takes beside keys, experts and the file's own fixed weights (its `fixed`), with the shortest runs
 *  and the drafting head; and what the app leaves free (KEYHOLE_SPARE_GB). */
const BESIDE = 0.85e9, SPARE = 0.6e9;
/** Positions of text that a load leaves room for before any expert lies there. */
const FREE = 4096;
/** Bytes of a row of a long run, and the rows that a run of 8,192 has more than the shortest: a prompt read in runs that
 *  long is read at nearly twice the speed of one in runs of 4,096 (docs/nemochonk.md, section 10). The load halves its runs
 *  where VRAM has not the room for them and 16 experts a layer (open.rs, `shorter`). */
const LONG = 95352 * (8192 - 1024), FEW = 16;
/** What a card's budget leaves out, at most: 1.0 GB that other programs held and 0.5 GB that Windows keeps (the RX 7900 GRE's
 *  budget was 15.55 to 15.76 GB of 17.16). A small card's leaves out a share (`BUDGET`). */
const KEPT = 1.46e9;
/** A file "nearly fits" where a load holds this share of the experts: 94% held, IQ3_XXS's on the reference PC, had a written token wait 0.1 to 0.2 ms
 *  of 7.7 for the drive, since those left out are the ones used least; at 60%, UD-Q4_K_XL's, 5.5 of 16 ms. */
const NEARLY = 0.9;

/** The bytes that a load may take of the GPU's memory. An integrated GPU's are the driver's budget already (app/pc.mjs). */
const budget = gpu => (gpu.integrated ? gpu.bytes : gpu.bytes - Math.min(gpu.bytes * (1 - BUDGET), KEPT));
/** The bytes of VRAM an expert of the file takes with its share of the head's: a load gives the head as many as a layer. */
const each = f => f.mean + (f.head.experts * f.head.mean) / f.experts;

/** The GB of VRAM that this PC's card lacks for a load of `file` at a context of `ctx`, whatever other programs hold: its
 *  parts, the context's keys and an expert a layer. 0 where it has them, or where the card is not read. */
export const vramShort = (file, pc, ctx) => (pc?.gpu?.bytes ? Math.max(0, Math.ceil((BESIDE + SPARE + file.fit.fixed + ctx * KEYS + LAYERS * file.fit.slot - budget(pc.gpu)) / GB)) : 0);
/** The longest context at which it loads on this PC's card, or 0. */
const loadsAt = (file, pc) => CONTEXTS.filter(n => !vramShort(file, pc, n)).at(-1) ?? 0;

/** The context "auto" comes to: the longest up to 131,072 whose keys take at most `KV_SHARE` of the card and which leaves the
 *  room for long runs; where none does, the longest that loads. */
function autoContext(file, pc) {
    const f = file.fit, gpu = pc.gpu;
    if (!gpu?.bytes) return 32768;
    const loads = CONTEXTS.filter(n => n <= 131072 && n * KEYS <= gpu.bytes * KV_SHARE && !vramShort(file, pc, n));
    return loads.findLast(n => BESIDE + SPARE + f.fixed + n * KEYS + LONG + FEW * LAYERS * each(f) <= budget(gpu)) ?? loads.at(-1) ?? 32768;
}

/** `fit` of app/fit.mjs, the same figures by the same names, and three more: `held`, the share of the experts that VRAM and RAM
 *  hold at a load, `nearly` (above; false where the file fits), and `loadsAt`, the longest context at which the card loads it. */
export function fitNano(file, pc, ctx = 0, seen = null) {
    const f = file.fit, { gpu } = pc, total = pc.ram, card = gpu?.bytes, context = autoContext(file, pc), full = ctx || context, inRam = evenly(f);
    const left = Math.floor((total - reserve(total)) / GB), keys = full * KEYS;
    const base = { context, pool: 0, full, rooms: !!f.sizes, atOnce: true, seen: null };
    if (!card) {
        const room = Math.max(8, Math.min(ramMost(total), left));
        return { ...base, ram: room, need: null, room, fits: null, more: Math.max(0, 8 - left), drive: null, vram: null, lacks: null, loaded: null, short: 0, held: null, nearly: false, loadsAt: null };
    }
    // An integrated GPU's memory is the PC's RAM: what the load takes of it is no longer there to lock, but for the part that the BIOS set aside
    // (`gpu.aside`), which `total` does not have.
    const taken = gpu.integrated ? Math.max(0, Math.min(budget(gpu) - SPARE, BESIDE + f.fixed + keys + f.experts * each(f)) - (gpu.aside ?? 0)) : 0;
    const free = Math.floor((total - reserve(total) - taken) / GB);
    // The experts in VRAM: this PC's own last load's, else the records' count on their card, moved by what this one's budget has
    // more or less, and by what its other programs hold beyond the records' (less than theirs left the loads there no more).
    const others = gpu.integrated ? OTHERS : gpu.others ?? OTHERS;
    const most = f.vram + (budget(gpu) - budget({ bytes: CARD }) - Math.max(0, others - OTHERS)) / each(f), leave = (Math.max(0, full - FREE) * KEYS) / each(f);
    const loaded = seen?.vram ?? Math.min(f.experts, Math.max(0, Math.round(most)));
    const whole = seen ? seen.vram >= f.experts && seen.stay == null : Math.round(most - leave) >= f.experts;
    const inVram = whole ? f.experts : seen?.stay ?? Math.min(loaded, Math.max(0, Math.round(most - leave))), lacks = f.experts - inVram;
    // The head's own that VRAM lacks: it has as many there as a layer of the model.
    const heads = f.head.experts - Math.min(f.head.experts, Math.floor(inVram / LAYERS)), want = lacks * inRam.own + heads * f.head.slot, need = Math.ceil(want / GB + 1);
    // An integrated GPU's load needs of RAM what is computed at once, two layers' experts, and 1 GB more; a card's locks 8 at least.
    const least = gpu.integrated ? Math.ceil(((2 * f.experts) / LAYERS) * inRam.own / GB) + 1 : 8;
    const room = Math.max(least, Math.min(ramMost(total), free)), ram = Math.max(least, Math.min(room, need));
    const more = Math.max(0, least - free), short = seen ? 0 : vramShort(file, pc, full), over = want - ram * GB, loads = !short && !more, fits = loads && over <= 0;
    const held = loads ? Math.min(1, (loaded * (1 + f.head.experts / f.experts) + (ram * GB) / inRam.all) / (f.experts + f.head.experts)) : 0;
    return { ...base, ram, need, room, fits, more, drive: fits ? 0 : Math.max(1, Math.round(over / GB)), vram: Math.round((card / GIB - 0.6) * 10) / 10, lacks, loaded, short,
        seen: seen ? seen.when ?? 0 : null, held, nearly: !fits && held >= NEARLY, loadsAt: seen ? Math.max(full, loadsAt(file, pc)) : loadsAt(file, pc) };
}
