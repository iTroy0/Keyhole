#!/usr/bin/env node
// Tools for Claude Code on the engine that --bare leaves out: MCP servers (stdio) that Claude Code starts from
// code-mcp.json and whose tools it runs itself, so the engine still runs none. The app's own tools use the same
// functions (app/tools).
//
//   node app/claude/tools-server.mjs web     `search` and `fetch`: the web
//   node app/claude/tools-server.mjs files   `write`: a text file in the working folder, created, appended to or replaced
//
// The self-check is app/tests/claude-tools.mjs.
//
// Why `write`: --bare offers Bash, Edit and Read only, so the model wrote files through shell heredocs (51
// Bash calls for 7 Edits in real sessions), and of 5 calls that failed by their own fault 3 were
// those (results/clients.md). Why not Claude Code's WebSearch and WebFetch: --bare leaves them out, the
// first is run by Anthropic's servers and the second asks a second model for a summary (the engine holds
// one context).
//
// Results are small on purpose: the engine reads a tool's result at about 90 tokens a second into a context
// of 32,768 tokens, so a page comes PART characters at a time and a search gives its first 8 results.
import fs from "node:fs";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { fold } from "../common.mjs";
import { MODES, write } from "../tools/files.mjs";
import { PART, page, search } from "../tools/web.mjs";
import { words } from "../tools/words.mjs";

// The servers by the word they are started with; a tool's `run` gets the call's arguments and gives its text.
export const SERVERS = {
    web: [
        { name: "search", description: "Search the web. Gives the titles, URLs and snippets of the first results.", inputSchema: { type: "object", properties: { query: { type: "string" } }, required: ["query"] },
          run: a => search(String(a.query ?? "")) },
        { name: "fetch", description: `Read a web page as text, ${PART} characters a call.`, inputSchema: { type: "object", properties: { url: { type: "string" }, start: { type: "integer", description: "the character to start at, for a later part" } }, required: ["url"] },
          run: a => page(String(a.url ?? ""), Math.max(0, Math.trunc(Number(a.start) || 0))) },
    ],
    files: [
        // The path and the mode are declared before the content and asked for first: a call the reply's limit cuts
        // then holds them. Claude Code sends the properties in this order and the engine declares them so; the model
        // mostly follows (results/clients.md). `cut_by_limit` is the engine's mark on such a call: by declaring it the
        // tool says that it takes one, and the engine sets it to the member that was cut (qwen.rs, `CUT`).
        { name: "write", description: "Write a text file in the working folder. Use this, not a shell command, to create a file, and to write a long file in parts (create, then append). Give path and mode before content.",
          inputSchema: { type: "object", properties: { path: { type: "string" }, mode: { type: "string", enum: ["create", "append", "replace"], description: MODES },
                                                       content: { type: "string" }, cut_by_limit: { type: "string", description: "set by the server, never by you" } }, required: ["path"] },
          // `file_path` is taken for `path`: Claude Code's own Edit and Read name it so, and the model mixed the two up
          // in 4 of 22 calls of one session, each of which lost its content and was written again (results/clients.md).
          run: a => write(String(a.path ?? a.file_path ?? ""), a.content, String(a.mode ?? ""), String(a.cut_by_limit ?? "")) },
    ],
};

/** The answer to a request of the Model Context Protocol; a tool's failure is an answer the model reads. */
export async function answer(tools, { method, params }) {
    if (method === "initialize") return { protocolVersion: params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "keyhole-tools", version: "1" } };
    if (method === "ping") return {};
    if (method === "tools/list") return { tools };
    if (method !== "tools/call") throw new Error("no such method: " + method);
    try {
        const tool = tools.find(t => t.name === params.name);
        if (!tool) throw new Error("no such tool: " + params.name);
        return { content: [{ type: "text", text: await tool.run(params.arguments ?? {}) }] };
    } catch (e) {
        return { content: [{ type: "text", text: "failed: " + words(e, String(params.arguments?.path ?? params.arguments?.file_path ?? "")) }], isError: true };
    }
}

if (process.argv[1] && fold(fs.realpathSync(process.argv[1])) === fold(fileURLToPath(import.meta.url))) {
    if (!SERVERS[process.argv[2]]) {
        console.error("usage: node app/claude/tools-server.mjs web|files");
        process.exit(2);
    }
    createInterface({ input: process.stdin }).on("line", async line => {
        let m;
        try {
            m = JSON.parse(line);
        } catch {
            return;
        }
        if (m.id === undefined || !m.method) return; // a notification, or an answer to nothing we asked
        const reply = await answer(SERVERS[process.argv[2]], m).then(result => ({ result }), e => ({ error: { code: -32601, message: e.message } }));
        process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: m.id, ...reply }) + "\n");
    });
}
