// A command's output as the model is given it: what a terminal would show at its end. The signs that only a terminal reads
// go (colours, which some programs write into a pipe too; links; moves of the cursor); of a line that is drawn over again
// and again (the progress of git, curl or pip) the last state stays; the bytes of a file that is no text are left out. What
// there is then is cut to its first HEAD and its last TAIL characters, and all of it is kept in a file that the model can
// read (`keep`): the lines in the middle were to be had only by running the command again.
const HEAD = 2000, TAIL = 6000; // of a command's output: its start, and its end, where the error is
const LINE = 65536; // characters of a line without its end that are held, since it may be drawn again

const SIGNS = /\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[PX^_][^\x1b]*\x1b\\|[ -/]*[0-~])/g;
const BEGUN = /\x1b(?:\[[0-?]*[ -/]*|\][^\x07\x1b]*\x1b?|[PX^_][^\x1b]*\x1b?|[ -/]*)$|\r+$/; // a sign, or a line's end, whose rest is not here yet
const NONE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]/; // what no text holds: control characters, and bytes that are not UTF-8
/** How many of those a line has: counted in a loop, since a list of a pattern's matches took milliseconds a piece. */
const strange = line => { let n = 0; for (let i = 0; i < line.length; i++) { const c = line.charCodeAt(i); if (c < 32 ? c !== 9 && c !== 10 && c !== 13 : c === 127 || c === 0xfffd) n++; } return n; };

/** What stays of a line that was drawn over: what follows its last return to its start, but for those at its very end. No
 *  pattern: one took the square of a line's length, seconds for a line of 64 KB. */
const redrawn = line => { let end = line.length; while (line[end - 1] === "\r") end--; return line.slice(line.lastIndexOf("\r", end - 1) + 1, end); };

/** Takes a program's output a piece at a time and gives each piece without a terminal's signs, its lines ended by \n. A
 *  sign that is cut between two pieces is held until its rest comes. */
export function plain() {
    let held = "";
    return piece => {
        const text = held + piece, begun = BEGUN.exec(text.slice(-4096)), end = text.length - (begun ? begun[0].length : 0);
        held = text.slice(end);
        return text.slice(0, end).replace(SIGNS, "").replace(/(?<!\r)\r+\n/g, "\n");
    };
}

/** An output taken as it comes (`take`) and given at its `end`: { text, open }, its text, cut as said above, and its last
 *  line where that has no end, as a question's has none. `keep`, where it is given, makes the file for an output that is
 *  cut: { path, write(text), close() }, or null. */
export function output(keep) {
    const clean = plain();
    let head = "", tail = "", left = 0, line = "", none = 0, file = null;
    const put = text => {
        const room = HEAD - head.length;
        head += text.slice(0, room);
        tail += text.slice(room);
        file?.write(text);
        if (tail.length <= TAIL) return;
        if (!left && keep) { file = keep(); file?.write(head + tail); } // the first time that something is cut
        [left, tail] = [left + tail.length - TAIL, tail.slice(-TAIL)];
    };
    /** Whole lines as a terminal shows them: what follows a line's last return to its start; a line that is no text counted
     *  and left out, and a stray character of the kind left out of its line. */
    const shown = text => {
        if (text.includes("\r")) text = text.split("\n").map(redrawn).join("\n");
        for (let n = 0; n < 9 && text.includes("\b"); n++) text = text.replace(/[^\n\x08]\x08/g, ""); // a character struck over, as man's bold ones are
        if (!NONE.test(text)) return text;
        const lines = text.split("\n").filter(l => { const odd = strange(l), is = odd < 4 || odd < l.length / 5; none += is ? 0 : l.length; return is; });
        return lines.join("\n").replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, "");
    };
    return {
        take(piece) {
            const text = line + clean(piece), cut = text.length - text.lastIndexOf("\n") > LINE ? text.length : text.lastIndexOf("\n") + 1;
            line = text.slice(cut).replace(/^[^]*\r(?=[^\r])/, "");
            if (cut) put(shown(text.slice(0, cut)));
        },
        end() {
            const open = shown(line), over = () => (/(^|\n)$/.test(tail || head) ? "" : "\n");
            put(open);
            file?.close();
            return { open, text: head + (left ? `\n[... ${left} characters left out${file ? `: all of it is in ${file.path}, for Read` : ""} ...]\n` : "") + tail + (none ? `${over()}[${none} characters that are no text are left out]` : "") };
        },
    };
}
