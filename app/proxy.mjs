// The proxy that the environment names for what this PC asks of the outside, as curl and git read it: HTTPS_PROXY for https
// addresses, HTTP_PROXY for http ones, in capitals or small letters, and NO_PROXY for the hosts that are reached without it.
// The models' downloads (models/download.mjs, `httpGet`) and Keyhole's updates (host/updates.mjs, `fetched`) go by it, the
// app's and keyhole-cli's alike. Node.js does the work, by an agent that is given these variables: a release's own does, and
// 22.22 of a clone's PATH; one that does not know them goes direct. Nothing else of Keyhole's goes by it: what is said on this
// PC (the engine, the page) stays on it, and the model's web tools check each address themselves.
import http from "node:http";
import https from "node:https";

/** How a request for `url` goes by the proxy that `env` names for it, or null: none is named, it is of a kind that Node.js
 *  does not know (socks), or the address is this PC's own. `agent`: the request's; `worded(e)`: the request's error, one of the
 *  proxy's own with the proxy named in it. The login that the proxy's address may hold is in no word of either. */
export function proxyOf(url, env = process.env) {
    const { protocol, hostname } = new URL(url), name = (protocol === "https:" ? ["https_proxy", "HTTPS_PROXY"] : ["http_proxy", "HTTP_PROXY"]).find(n => env[n]);
    if (!name || /^(localhost|127\.[\d.]+|\[::1\])$/.test(hostname)) return null;
    const given = /^[a-z][a-z\d+.-]*:\/\//i.test(env[name]) ? env[name] : `http://${env[name]}`; // as curl takes one without its http://
    if (!/^https?:/i.test(given)) return null;
    if (!URL.canParse(given)) throw new Error(`${name.toUpperCase()} does not name a proxy: it takes an address, as http://proxy.example:3128`);
    const proxy = new URL(given), says = `the proxy ${proxy.host} (${name.toUpperCase()})`;
    return {
        agent: new (protocol === "https:" ? https : http).Agent({ proxyEnv: { [name]: given, no_proxy: env.no_proxy ?? env.NO_PROXY } }),
        worded(e) {
            if (e.code === "ERR_PROXY_TUNNEL") {
                const answer = /HTTP\/1\.\d (\d{3}.*)$/.exec(e.message)?.[1]; // none: it said nothing in time, or closed the connection
                return Object.assign(new Error(answer ? `${says} refused the connection: ${answer.trim()}` : `${says} gave no answer`), { code: e.code, passes: !(parseInt(answer, 10) < 500) });
            }
            const { hostname, port } = e.errors?.[0] ?? e; // a host of several addresses: an error for each
            return hostname === proxy.hostname || (port && port === +(proxy.port || (proxy.protocol === "https:" ? 443 : 80))) ? Object.assign(e, { at: says }) : e;
        },
    };
}
