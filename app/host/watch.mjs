// The folder the tools work in, watched for the preview pane: whatever changes a file there (the model's write or edit, a
// command it ran, the person's save, another program) is told to the page, which loads a live preview again and reads a
// file it shows anew. The system's own watch of the folder and what is under it (fs.watch, recursive: one call on
// Windows); its news are gathered for 150 ms after the last, and for 1 s at most, so that a burst of changes (a build, an
// install) is told once. Folders that hold no page of the person's (.git, node_modules, target and the like) are passed
// over, as the tools Glob and Grep pass over them.
import fs from "node:fs";
import { fold, slash } from "../common.mjs";

const QUIET = 150, MOST = 1000;
const SKIP = /(^|\/)(\.git|node_modules|target|__pycache__|\.venv|dist|\.next)(\/|$)/i;
/** The name a file is written under for a moment before it takes its own (tools/files.mjs, `atomic`): no change of the
 *  person's folder, and the pane said that it was what had changed. */
const MOMENT = /(^|\/)\.[^/]+\.\d+\.[0-9a-z]+\.tmp$/;

/** The watch of the host's state `h` (start.mjs), told to the page through `tell`: a `changed` event with the files that
 *  changed (their paths in the folder; at most 200, `many` when there were more) and when. */
export function watcher(h, tell) {
    let watch = null, root = "", held = new Set(), timer = 0, first = 0, many = false;
    const flush = () => {
        clearTimeout(timer);
        timer = first = 0;
        if (!held.size && !many) return;
        tell.emit({ type: "changed", changed: { files: [...held], many, at: Date.now() } });
        [held, many] = [new Set(), false];
    };
    const heard = (kind, name) => {
        if (!name) return;
        const rel = slash(String(name));
        if (SKIP.test(rel) || MOMENT.test(rel)) return;
        if (held.size < 200) held.add(rel); else many = true;
        const now = Date.now();
        first ||= now;
        clearTimeout(timer);
        timer = now - first >= MOST ? (flush(), 0) : setTimeout(flush, QUIET);
    };
    function stop() {
        clearTimeout(timer);
        watch?.close();
        watch = null;
    }
    /** Watches the folder the tools work in now, if it is not the one watched already. */
    function follow() {
        if (watch && fold(root) === fold(h.root)) return;
        stop();
        root = h.root;
        try {
            watch = fs.watch(root, { recursive: true }, heard);
            watch.on("error", () => stop()); // the folder is gone, or the system's watch failed: nothing more is told
        } catch { watch = null; }
    }
    return { follow, stop };
}
