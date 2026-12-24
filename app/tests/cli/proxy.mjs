// A proxy that the environment names (app/proxy.mjs), for the downloads and the updates of the app and of keyhole-cli: a small
// proxy of the check's own on 127.0.0.1 and hosts that are nowhere, so that nothing leaves this PC. app/tests/cli.mjs runs it.
import assert from "node:assert/strict";
import http from "node:http";
import { inWords, passing } from "../../cli/words.mjs";
import { fetched } from "../../host/updates.mjs";
import { httpGet } from "../../models/download.mjs";
import { proxyOf } from "../../proxy.mjs";

export async function proxies() {
    // A Node.js whose agents know no proxy, an old one, goes direct: nothing to look at. One that does refuses an address that is none.
    try { new http.Agent({ proxyEnv: { HTTP_PROXY: "http://" } }); return; } catch {}
    const NAMES = ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy"], was = Object.fromEntries(NAMES.map(n => [n, process.env[n]]));
    const set = more => { for (const n of NAMES) delete process.env[n]; Object.assign(process.env, more); };
    const heard = [], server = http.createServer((req, res) => {
        heard.push([req.method, req.url, req.headers["proxy-authorization"] ?? ""]);
        if (req.url.endsWith("/cut")) { res.writeHead(200, { "content-length": 100 }); res.write("half"); return setTimeout(() => res.destroy(), 50); }
        if (req.url.endsWith("/moved")) return res.writeHead(302, { location: "http://files.invalid/there" }).end();
        res.end(req.url.startsWith("/") ? "here" : JSON.stringify({ by: "the proxy" }));
    });
    let answer = ""; // to a CONNECT, which an https address begins with; "": none at all
    server.on("connect", (req, socket) => { heard.push([req.method, req.url, req.headers["proxy-authorization"] ?? ""]); socket.on("error", () => {}); if (answer) socket.end(`HTTP/1.1 ${answer}\r\n\r\n`); });
    await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
    const at = `127.0.0.1:${server.address().port}`, text = async res => { let all = ""; for await (const piece of res.body) all += piece; return all; };
    const fails = async (url, how) => { try { await text(await httpGet(url, how)); } catch (e) { return e; } throw new Error(`${url} did not fail`); };
    try {
        // Without one, and to this PC itself: no proxy, whatever the environment says; one of another kind is not used.
        set({});
        assert.equal(proxyOf("https://files.invalid/x"), null);
        set({ HTTPS_PROXY: `http://${at}`, HTTP_PROXY: `http://${at}` });
        for (const url of ["http://127.0.0.1:1/", "https://localhost/", "http://[::1]:8080/"]) assert.equal(proxyOf(url), null, url);
        assert.deepEqual([await text(await httpGet(`http://${at}/x`)), heard.splice(0)], ["here", [["GET", "/x", ""]]]);
        assert.equal(proxyOf("https://files.invalid/x", { HTTPS_PROXY: "socks5://127.0.0.1:1" }), null);

        // A download by it, each address of a redirect too; with its login, in small letters, without its http://; and an
        // update's request, as fetch answers and fails.
        assert.deepEqual([await text(await httpGet("http://files.invalid/moved")), heard.splice(0)], ['{"by":"the proxy"}', [["GET", "http://files.invalid/moved", ""], ["GET", "http://files.invalid/there", ""]]]);
        set({ http_proxy: `http://me:s%40cret@${at}` });
        await text(await httpGet("http://files.invalid/x"));
        set({ HTTP_PROXY: at });
        const res = await fetched("http://api.invalid/latest", { headers: { accept: "x/y" } });
        assert.deepEqual([res.ok, res.status, await res.json(), heard.splice(0)], [true, 200, { by: "the proxy" }, [["GET", "http://files.invalid/x", `Basic ${Buffer.from("me:s@cret").toString("base64")}`], ["GET", "http://api.invalid/latest", ""]]]);
        await assert.rejects(async () => { for await (const piece of (await fetched("http://api.invalid/cut")).body) void piece; }, { name: "TypeError", message: "terminated" });
        const stop = AbortSignal.abort(new Error("asked to stop"));
        await assert.rejects(fetched("http://api.invalid/x", { signal: stop }), { message: "asked to stop" });

        // A host that NO_PROXY names is asked itself (this one is nowhere, which no proxy says).
        set({ HTTP_PROXY: `http://${at}`, NO_PROXY: "other.example,.invalid" });
        heard.length = 0;
        assert.deepEqual([(await fails("http://files.invalid/x")).at, heard], [undefined, []]);

        // An https address begins with a CONNECT. What the proxy says no to, one that answers nothing, a stop meanwhile, one
        // that is not there: in words that name it, and never its login.
        set({ HTTPS_PROXY: `http://me:secret@${at}`, NO_PROXY: "other.example" });
        answer = "407 Proxy Authentication Required";
        let e = await fails("https://files.invalid/x");
        assert.deepEqual([heard.splice(0), inWords(e), passing(e)], [[["CONNECT", "files.invalid:443", `Basic ${Buffer.from("me:secret").toString("base64")}`]], `the proxy ${at} (HTTPS_PROXY) refused the connection: 407 Proxy Authentication Required`, false]);
        answer = "503 Service Unavailable";
        assert.equal(passing(await fails("https://files.invalid/x")), true); // tried again
        await assert.rejects(fetched("https://api.invalid/x"), e => e.message === "fetch failed" && inWords(e) === `the proxy ${at} (HTTPS_PROXY) refused the connection: 503 Service Unavailable`);
        answer = "";
        e = await fails("https://files.invalid/x", { stall: 200 });
        assert.deepEqual([inWords(e), passing(e)], [`the proxy ${at} (HTTPS_PROXY) gave no answer`, true]);
        const began = Date.now();
        e = await fails("https://files.invalid/x", { stall: 3000, signal: AbortSignal.timeout(100) });
        assert.ok(e.name === "TimeoutError" && Date.now() - began < 2000, `${e.name} after ${Date.now() - began} ms`);
        const nothing = await new Promise(resolve => { const s = http.createServer().listen(0, "127.0.0.1", () => { const { port } = s.address(); s.close(() => resolve(port)); }); });
        for (const host of ["127.0.0.1", "localhost"]) {
            set({ HTTPS_PROXY: `http://me:secret@${host}:${nothing}` });
            assert.equal(inWords(await fails("https://files.invalid/x"), "files.invalid"), `the proxy ${host}:${nothing} (HTTPS_PROXY) refused the connection`);
        }
        set({ HTTPS_PROXY: "http://me:secret@" });
        await assert.rejects(httpGet("https://files.invalid/x"), { message: "HTTPS_PROXY does not name a proxy: it takes an address, as http://proxy.example:3128" });
    } finally {
        set(Object.fromEntries(Object.entries(was).filter(([, v]) => v !== undefined)));
        server.closeAllConnections();
        server.close();
    }
}
