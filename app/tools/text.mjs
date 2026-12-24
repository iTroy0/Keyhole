// A file's bytes as text, in the encodings that the files of a project really have: UTF-8; UTF-16 with its byte-order mark
// (what > writes in PowerShell 5, .reg files, SQL Server's scripts); and the one-byte or two-byte encoding of the PC's own
// language (old .ini, .rc and .bat files: Windows-1252 in the West). The tools Read and Grep share it. Taken as UTF-8 alone,
// a file of the second kind was "not a text file", one of the third showed � for every letter with an accent, and Grep found
// nothing in either and said so. The tool Write keeps the encoding of a file that it writes anew.

// The encoding of Windows' older programs by the PC's language, as TextDecoder names it.
const OLD = { ja: "shift_jis", ko: "euc-kr", zh: "gb18030", ru: "windows-1251", uk: "windows-1251", be: "windows-1251", bg: "windows-1251", sr: "windows-1251", el: "windows-1253", tr: "windows-1254", he: "windows-1255",
    ar: "windows-1256", fa: "windows-1256", lt: "windows-1257", lv: "windows-1257", et: "windows-1257", vi: "windows-1258", th: "windows-874", pl: "windows-1250", cs: "windows-1250", sk: "windows-1250", hu: "windows-1250",
    ro: "windows-1250", hr: "windows-1250", sl: "windows-1250" };
const speaks = Intl.DateTimeFormat().resolvedOptions().locale, old = new TextDecoder(/^zh-(TW|HK|MO|Hant)/.test(speaks) ? "big5" : OLD[speaks.split("-")[0]] ?? "windows-1252");

/** The text of `bytes`, and what they were read as where that is not UTF-8 ("" where it is): { text, as }; null where they
 *  are no text (a zero byte among the first 8 KB). A file with some characters of UTF-8 beyond ASCII and fewer bytes that are
 *  not (a log cut inside a character) stays UTF-8, with � for those; one with none is of the older encoding. */
export function decoded(bytes) {
    if (bytes[0] === 0xff && bytes[1] === 0xfe) return { text: bytes.toString("utf16le", 2), as: "UTF-16" };
    if (bytes[0] === 0xfe && bytes[1] === 0xff) return { text: Buffer.from(bytes.subarray(2, bytes.length & ~1)).swap16().toString("utf16le"), as: "UTF-16" };
    if (bytes.subarray(0, 8192).includes(0)) return null;
    const text = bytes.toString("utf8");
    if (!text.includes("\ufffd") || Buffer.from(text, "utf8").equals(bytes)) return { text, as: "" };
    const some = text.slice(0, 1e6), good = some.match(/[^\x00-\x7f\ufffd]/g)?.length ?? 0, bad = some.match(/\ufffd/g)?.length ?? 0; // by its first million characters
    return good >= bad ? { text, as: "" } : { text: old.decode(bytes), as: old.encoding };
}

/** Whether bytes are text in UTF-16 without a mark, as some of Windows' programs write it into a pipe (`wsl -l`): every
 *  second byte of plain letters is a zero. */
const wide = bytes => { const some = [...bytes.subarray(0, 64)]; return some.length > 3 && some.filter((byte, i) => i % 2 && !byte).length > some.length * 0.35 && !some.some((byte, i) => i % 2 === 0 && byte < 9); };

/** Takes a program's output as bytes, a piece at a time, and gives its text: UTF-8, but a line that is not in the older
 *  encoding, which Java and some of Windows' own programs write into a pipe, and git of a file that is in it, or a piece in
 *  UTF-16 (`wide`) up to its last zero byte: what follows may be the next program's. The bytes of a character that is cut
 *  between two pieces wait for their rest; no piece (null) ends it. A line with control characters is no text of any
 *  encoding, and is left with � for its bytes. */
export function letters() {
    let rest = Buffer.alloc(0);
    return piece => {
        const all = piece ? Buffer.concat([rest, piece]) : rest;
        let cut = all.length;
        if (wide(all)) { cut = all.lastIndexOf(0) + 1 & ~1; rest = all.subarray(cut); return unmarked(all.toString("utf16le", 0, cut)); }
        for (let back = 1; piece && back <= Math.min(3, all.length); back++) { // a character's first byte, whose others are not here yet
            const byte = all[all.length - back];
            if (byte < 0x80) break;
            if (byte >= 0xc0) { if (back < (byte >= 0xf0 ? 4 : byte >= 0xe0 ? 3 : 2)) cut = all.length - back; break; }
        }
        rest = all.subarray(cut);
        const held = all.subarray(0, cut), text = held.toString("utf8");
        if (!text.includes("\ufffd") || held.includes(0)) return text; // a piece with a zero byte is of a file that is no text
        const lines = [];
        for (let from = 0, end; from < held.length; from = end) {
            end = held.indexOf(10, from) + 1 || held.length;
            const line = held.subarray(from, end);
            lines.push(line.some(byte => byte < 32 && ![9, 10, 13, 27].includes(byte)) ? line.toString("utf8") : decoded(line).text);
        }
        return lines.join("");
    };
}

/** `text` as bytes in the encoding that a file's bytes `was` are in, with the byte-order mark they begin with, so that a
 *  file written anew stays what its program reads: PowerShell 5 takes a script without its mark for the older encoding, and
 *  breaks each letter with an accent in it. Null where that encoding lacks one of the text's characters, or is of two bytes
 *  a character, and where `was` is no text. */
export function encoded(text, was) {
    const as = decoded(was)?.as;
    if (as === "") return Buffer.from((was[0] === 0xef && was[1] === 0xbb && was[2] === 0xbf ? "\ufeff" : "") + unmarked(text), "utf8");
    if (as === "UTF-16") { const bytes = Buffer.from("\ufeff" + unmarked(text), "utf16le"); return was[0] === 0xff ? bytes : bytes.swap16(); }
    if (!/^windows-/.test(as ?? "")) return null;
    const table = new Map(Array.from({ length: 256 }, (x, byte) => [old.decode(Uint8Array.of(byte)), byte])), bytes = [...text].map(ch => table.get(ch));
    return bytes.includes(undefined) ? null : Buffer.from(bytes);
}

/** A text without the byte-order mark that it may begin with, which is no character of its first line. */
export const unmarked = text => (text.charCodeAt(0) === 0xfeff ? text.slice(1) : text);
