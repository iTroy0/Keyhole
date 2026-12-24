// What the model is told of a failure that no tool foresaw: the system's own codes in words, with what to do. "EBUSY:
// resource busy or locked, open 'C:\...'" does not say that another program holds the file, nor "ENOENT: no such file or
// directory, lstat 'E:\'" that the whole working folder is gone, nor either what to do about it.
import fs from "node:fs";
import { slash } from "../common.mjs";

const SAYS = {
    EBUSY: "is held open by another program: ask the user to close it there, or try again in a moment",
    EPERM: "is read-only, or not this user's: nothing was done with it. Tell the user",
    EACCES: "is read-only, or not this user's: nothing was done with it. Tell the user",
    ENOSPC: "could not be written: the drive is full. Tell the user",
    EROFS: "could not be written: its drive is read-only. Tell the user",
    ENAMETOOLONG: "has a longer path than the system takes: give a shorter one",
};
const FILES = /^(open|read|write|fsync|rename|mkdir|unlink|scandir|l?stat|access|chmod|copyfile|uv_cwd)$/; // the calls whose codes are a file's or a folder's, not a site's

const short = name => (name.length > 200 ? name.slice(0, 200) + "…" : name);

/** The words for the failure `e` of a call about `given` (its file, or "" where it names none). */
export function words(e, given = "") {
    const cause = e?.cause ?? e;
    if (cause?.code === "E2BIG") return "the command is too long for this system: write its text to a file with Write, and run that"; // Linux takes 128 KB
    if (!FILES.test(cause?.syscall ?? "")) return cause?.message ?? String(e);
    // The working folder itself: its drive was unplugged, or it was moved while the app is open.
    let here = "the working folder";
    try { here += " " + slash(process.cwd()); fs.statSync(process.cwd()); } catch { return `${here} is not there: its drive is unplugged, or it was moved. Nothing can be done in it until it is back: tell the user`; }
    const at = String(cause.path ?? "a file"), code = cause.code === "ENOENT" && at.split(/[\\/]/).some(part => part.length > 255) ? "ENAMETOOLONG" : cause.code; // Windows says of too long a name that it is not there
    return SAYS[code] ? `${short(given || slash(at))} ${SAYS[code]}` : cause.message;
}
