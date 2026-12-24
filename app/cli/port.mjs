// Whether the engine can listen on its port, looked at before it reads its model: a port that is taken would end it in the
// system's own words ("Only one usage of each socket address ...").
import { execFile } from "node:child_process";
import net from "node:net";
import { WINDOWS } from "../common.mjs";
import { listeners } from "../tools/listening.mjs";

const out = (program, args) => new Promise(resolve => execFile(program, args, { windowsHide: true, timeout: 5000, maxBuffer: 8 << 20 }, (e, text) => resolve(e ? "" : String(text))));

/** The program that listens on `port` of this PC, "NAME (process N)", or "" where the system does not say. */
async function holds(port) {
    if (!WINDOWS) return /users:\(\("([^"]+)",pid=(\d+)/.exec(await out("ss", ["-Hltnp", `sport = :${port}`]))?.slice(1).join(" (process ").concat(")") ?? "";
    const pid = [...listeners(await out("netstat", ["-ano"])).values()].find(l => l.port === port)?.pid;
    const name = pid ? /^"([^"]+)"/.exec(await out("tasklist", ["/FI", `PID eq ${pid}`, "/FO", "CSV", "/NH"]))?.[1] : "";
    return pid ? `${name || "a program"} (process ${pid})` : "";
}

/** Why the engine could not listen on `port` of this PC's own address, in words, or "". */
export async function portTaken(port) {
    const code = await new Promise(resolve => {
        const s = net.createServer().once("error", e => resolve(e.code)).listen({ port, host: "127.0.0.1", exclusive: true }, () => s.close(() => resolve("")));
    });
    if (!code) return "";
    if (code === "EACCES") return `port ${port} may not be listened on${WINDOWS ? ": Windows keeps ranges of ports for Hyper-V and WSL, and this one is in such a range" : " by this user"}; name another with --port`;
    const who = await holds(port);
    return `port ${port} is in use${who ? ` by ${who}` : ""}: stop that program, or name another port with --port`;
}
