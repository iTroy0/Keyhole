// The system's errors in words, for keyhole-cli: what happened and what to do, where Node.js gives a code and a call
// ("getaddrinfo ENOTFOUND huggingface.co", "EACCES: permission denied, mkdir '...'"). An error of Keyhole's own is in
// words already and stays as it is.
import path from "node:path";
import { KEYHOLE, WINDOWS, under } from "../common.mjs";

/** The network's codes, each with what it means of the server `at`. All of them may pass by themselves. */
const NETWORK = {
    ENOTFOUND: at => `${at} was not found: is this PC online?`, EAI_AGAIN: at => `${at} was not found: is this PC online?`,
    ENETUNREACH: at => `${at} could not be reached: is this PC online?`, EHOSTUNREACH: at => `${at} could not be reached: is this PC online?`, ENETDOWN: at => `${at} could not be reached: is this PC online?`,
    ECONNREFUSED: at => `${at} refused the connection`, ETIMEDOUT: at => `${at} did not answer in time`, UND_ERR_CONNECT_TIMEOUT: at => `${at} did not answer in time`,
    ECONNRESET: at => `the connection to ${at} was cut`, ERR_STREAM_PREMATURE_CLOSE: at => `the connection to ${at} was cut`, EPIPE: at => `the connection to ${at} was cut`, UND_ERR_SOCKET: at => `the connection to ${at} was cut`,
};
/** The certificates' codes: the connection is not trusted, and trying again does not help. */
const CERTIFICATE = /^(CERT_|ERR_TLS_CERT|DEPTH_ZERO|SELF_SIGNED|UNABLE_TO_(GET|VERIFY))/;
/** The drive's and the folders' codes. */
const DRIVE = {
    ENOSPC: at => `the drive of ${at} is full`, EROFS: at => `${at} is on a drive that takes no writes`,
    EBUSY: at => `another program has ${at} in use: close it, and try again`,
    ENOTDIR: at => `${at} cannot be made: a part of its path is a file, not a folder`, EEXIST: at => `${at} cannot be made: a file of that name is there`,
    ENOENT: (at, call) => (call === "mkdir" ? `${at} cannot be made: there is no such drive or folder to make it in` : `${at} is not there`),
};

/** The error the system gave: `e` itself, or the one Node's fetch wraps in "fetch failed". */
const inner = e => (e?.cause?.code ? e.cause : e);
/** Whether an error is a program's own fault, not a failure of what it was asked: one of JavaScript's, with no cause. */
export const isFault = e => !e?.code && !e?.cause && ["TypeError", "ReferenceError", "RangeError", "SyntaxError"].includes(e?.name);
/** Whether what failed may work a little later, untouched: the network, a server that is busy or stopped sending. */
export const passing = e => !!NETWORK[inner(e)?.code] || !!e?.passes || [408, 425, 429, 500, 502, 503, 504].includes(e?.answered);
/** Whether the network was not there at all: another try in a second is no use. */
export const offline = e => ["ENOTFOUND", "ENETUNREACH", "ENETDOWN"].includes(inner(e)?.code);

/** What went wrong, in words; `host`: the server that was asked, where the error does not name it. */
export function inWords(e, host = "the server") {
    const { code, syscall, hostname, path: file } = inner(e) ?? {}, at = inner(e)?.at ?? hostname ?? host; // `at`: a proxy, which is named (app/proxy.mjs)
    if (e?.answered) return `${e.message}${e.answered === 429 || e.answered >= 500 ? ": it is busy or down for now, so try again later" : e.answered === 404 || e.answered === 410 ? ": it may have moved, and a newer Keyhole may know where to (keyhole-cli update --check)" : ""}`;
    if (NETWORK[code] && !file) return NETWORK[code](at);
    if (code === "ERR_PROXY_TUNNEL") return inner(e).message; // in words already (app/proxy.mjs)
    if (CERTIFICATE.test(code ?? "")) return `the connection to ${at} is not to be trusted (${code}): an antivirus or a company's proxy answers in its place, or this PC's clock is wrong`;
    // A program that was to be started, by the call's name ("spawn /x/bin/keyhole-engine").
    if (/^spawn\b/.test(syscall ?? "")) return `${file ?? syscall.slice(6)} ${code === "EACCES" || code === "EPERM" ? `may not be run by this user${WINDOWS ? ", or an antivirus holds it back" : ": chmod +x makes it a program"}` : code === "ENOENT" ? "is not there" : `could not be run (${code})`}`;
    // Keyhole's own folder: the locks and logs are in it (results/cache), and the models too unless another is named.
    if ((code === "EACCES" || code === "EPERM") && file) return under(file, KEYHOLE) ? `this user may not write in Keyhole's folder, ${KEYHOLE}, where it keeps its locks and logs: unpack Keyhole into a folder of your own` : `this user may not write ${file}`;
    if (DRIVE[code] && file) return DRIVE[code](path.normalize(file), syscall);
    return String(e?.message ?? e);
}
