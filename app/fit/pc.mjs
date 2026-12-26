// What a PC leaves the engine, whichever model it runs (app/fit.mjs, app/fit/nemochonk.mjs): the RAM that Windows and the
// other programs keep, the most a start may lock, and the contexts a start can choose.
export const GB = 1e9, GIB = 2 ** 30;
/** What Windows and the other programs keep of RAM: about 12 GB of a 32 GB PC was used by everything but the engine in a
 *  real session; three eighths of a smaller PC's. */
export const reserve = total => Math.min(12 * GIB, (3 * total) / 8);
/** The most RAM, in whole GB, a start may lock on a PC of `total` bytes: all but 4 GB, which Windows keeps; 8 at least.
 *  28 on a 32 GB PC, 44 on a 48 GB one, 60 on a 64 GB one. The figure reckoned for a file leaves more (`reserve`). */
export const ramMost = total => Math.max(8, Math.round(total / GIB) - 4);
/** The records' card: the experts in VRAM that the catalog gives were held by a 16 GB GPU. */
export const CARD = 16 * GIB;
/** The VRAM other programs held on that card beside those loads: 1.11 GB in the loads that checked the catalog's counts
 *  (results/placement.md, "The loads against the catalog's counts"), Windows' desktop among them. 1.0 GB is taken: with
 *  what this PC's other programs hold in its place (`gpu.others`), the reckoning stays under a load where they held
 *  none, an RTX 3070 Laptop GPU's (UD-IQ4_XS: 1,731 experts at 32,768 in app/tests/bench-runs/rtx-3070-laptop-write.txt,
 *  1,746 at 49,152 as the app started it; 1,705 reckoned). Where this PC's are not measured, the same 1.0 GB. */
export const OTHERS = 1.0e9;
/** The lowest share of a card seen in a driver's budget: an RTX 3070 Laptop GPU's 7.60 GB of 8.59 (`kbench mem`; the RX 7900 GRE's 0.949). */
export const BUDGET = 0.885;
/** "auto" is the longest context whose full keys take at most this share of the card in 32 bits. */
export const KV_SHARE = 0.45;
export const CONTEXTS = [32768, 49152, 65536, 98304, 131072, 262144];
