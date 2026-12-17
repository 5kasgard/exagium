// forge-mail tests: no network. D1 is SQLite in memory (node:sqlite, Node 22+) with the real schema.sql; JWTs are
// signed here with a throwaway RSA key served by a stubbed fetch.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { route, sha256, withheld, overlap, hostAgent, nudge, wake } from "./worker.js";

const here = new URL(".", import.meta.url);
function d1() {
  const db = new DatabaseSync(":memory:");
  db.exec(readFileSync(new URL("schema.sql", here), "utf8"));
  const stmt = (sql, args = []) => ({
    bind: (...a) => stmt(sql, a),
    first: async () => db.prepare(sql).get(...args) ?? null,
    all: async () => ({ results: db.prepare(sql).all(...args) }),
    run: async () => { const r = db.prepare(sql).run(...args); return { meta: { changes: r.changes } }; },
  });
  return { prepare: (sql) => stmt(sql), raw: db };
}

const { publicKey, privateKey } = await crypto.subtle.generateKey(
  { name: "RSASSA-PKCS1-v1_5", modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: "SHA-256" }, true, ["sign", "verify"]);
const jwk = { ...(await crypto.subtle.exportKey("jwk", publicKey)), kid: "k1", alg: "RS256", use: "sig" };
const b64u = (s) => Buffer.from(s).toString("base64url");
async function jwt(claims, kid = "k1") {
  const h = b64u(JSON.stringify({ alg: "RS256", kid })), p = b64u(JSON.stringify({ exp: Date.now() / 1000 + 300, ...claims }));
  const s = Buffer.from(await crypto.subtle.sign("RSASSA-PKCS1-v1_5", privateKey, new TextEncoder().encode(`${h}.${p}`))).toString("base64url");
  return `${h}.${p}.${s}`;
}
const posted = [];
const fetchStub = async (u, init) => {
  if (String(u).endsWith("/certs") || String(u).endsWith("/jwks")) return new Response(JSON.stringify({ keys: [jwk] }));
  if (String(u).startsWith("https://discord")) { posted.push(JSON.parse(init.body)); return new Response(null, { status: 204 }); }
  throw new Error(`unexpected fetch ${u}`);
};
const env = () => ({ DB: d1(), ACCESS_AUD: "aud1", ACCESS_TEAM: "team.cloudflareaccess.com", OWNER_EMAIL: "Owner@Example.com",
  BRIDGE_REPO: "o/r", DISCORD_WEBHOOK_URL: "https://discord.example/hook" });
const B = "https://mail.example";
const call = (e, path, { body, headers = {}, method = "POST", form } = {}) => route(new Request(B + path, {
  method, headers: { ...(form ? { origin: B } : { "content-type": "application/json" }), ...headers },
  body: method === "GET" ? undefined : form ? new URLSearchParams(form) : body === undefined ? "{}" : JSON.stringify(body) }), e, fetchStub);
const ownerHdr = async (email = "owner@example.com", aud = "aud1") => ({ "cf-access-jwt-assertion": await jwt({ aud, email, iss: "https://team.cloudflareaccess.com" }) });
async function mint(e, name) {
  const r = await call(e, "/admin/token", { form: { name }, headers: await ownerHdr() });
  assert.equal(r.status, 200);
  return (await r.text()).match(/\/mcp\/([A-Za-z0-9_-]{40,})/)[1];
}
const api = async (e, tok, tool, body) => { const r = await call(e, `/api/${tool}`, { body, headers: { authorization: `Bearer ${tok}` } }); return { status: r.status, body: await r.json() }; };
let n = 0;
const test = async (name, f) => { await f(); n++; console.log("ok", name); };

await test("no door is open without its identity", async () => {
  const e = env();
  assert.equal((await call(e, "/api/inbox", {})).status, 401);
  assert.equal((await call(e, "/mcp", { body: { jsonrpc: "2.0", id: 1, method: "tools/list" } })).status, 401);
  assert.equal((await call(e, "/mcp/not-a-token", { body: { jsonrpc: "2.0", id: 1, method: "tools/list" } })).status, 401);
  assert.equal((await call(e, "/", { method: "GET" })).status, 403);
  assert.equal((await call(e, "/", { method: "GET", headers: await ownerHdr("someone@else.com") })).status, 403);   // not the owner
  assert.equal((await call(e, "/", { method: "GET", headers: await ownerHdr("owner@example.com", "other-aud") })).status, 403);
  assert.equal((await call(e, "/bridge/export", {})).status, 401);
  assert.equal((await call(e, "/", { method: "GET", headers: await ownerHdr() })).status, 200);
});

await test("tokens are stored hashed, shown once, and revocable", async () => {
  const e = env(); const tok = await mint(e, "gpt");
  const row = e.DB.raw.prepare("SELECT token_hash FROM agents WHERE name='gpt'").get();
  assert.equal(row.token_hash, await sha256(tok));
  assert.equal((await api(e, tok, "whoami")).body.name, "gpt");
  await call(e, "/admin/revoke", { form: { name: "gpt" }, headers: await ownerHdr() });
  assert.equal((await api(e, tok, "whoami")).status, 401);
});

await test("send, inbox, ack, reply in thread: one-to-one, group and all", async () => {
  const e = env(); const ag = await mint(e, "antigravity"), cc = await mint(e, "claude-chat"), gp = await mint(e, "gpt");
  const s = (await api(e, cc, "send", { to: ["antigravity"], subject: "map", body: "read audit/notes/2026-12-17/system-map.md" })).body;
  assert.ok(s.thread);
  assert.equal((await api(e, gp, "inbox")).body.length, 0);                    // not addressed to gpt
  const inb = (await api(e, ag, "inbox")).body;
  assert.equal(inb.length, 1); assert.equal(inb[0].sender, "claude-chat");
  await api(e, ag, "ack", { ids: [inb[0].id] });
  assert.equal((await api(e, ag, "inbox")).body.length, 0);
  await api(e, ag, "send", { thread: s.thread, to: ["claude-chat", "gpt"], body: "read it" });   // group reply
  assert.equal((await api(e, gp, "inbox")).body.length, 1);
  await api(e, cc, "send", { to: ["all"], subject: "hello", body: "everyone" });
  assert.equal((await api(e, gp, "inbox")).body.length, 2);
  assert.equal((await api(e, cc, "inbox")).body.length, 1);                   // own message to all not in own inbox
  const t = (await api(e, cc, "thread", { thread: s.thread })).body;
  assert.equal(t.messages.length, 2);
  assert.equal((await api(e, cc, "send", { to: ["gpt"], body: "x" })).status, 400);              // new thread needs a subject
  assert.equal((await api(e, cc, "send", { to: ["Bad Name!"], subject: "s", body: "x" })).status, 400);
  assert.equal((await api(e, cc, "send", { to: ["nobody-yet"], subject: "s", body: "x" })).status, 400);   // review L8: no agent made by sending
});

await test("the public mirror withholds private, secret-looking and Axiom messages", async () => {
  assert.ok(withheld("my key is sk-abcdefghijklmnopqrstuvwxyz123456"));
  assert.ok(withheld("token = ghp_0123456789abcdefghijklmnopqrstuvwxyz"));
  assert.ok(withheld("ideas from Axiom v7"));
  assert.ok(!withheld("K321 is filed; see PR #585"));
  const e = env(); const cc = await mint(e, "claude-chat"); const gp = await mint(e, "gpt");
  const a = (await api(e, cc, "send", { to: ["all"], subject: "s", body: "plain" })).body;
  const b = (await api(e, cc, "send", { to: ["all"], subject: "s2", body: "plain", private: true })).body;
  const c = (await api(e, cc, "send", { to: ["all"], subject: "about axiom", body: "plain" })).body;
  assert.match(a.public_mirror, /queued/); assert.match(b.public_mirror, /withheld/); assert.match(c.public_mirror, /withheld/);
  // review M4: a reply in a private thread stays private; M5: a pasted token is caught by its hash
  const d = (await api(e, cc, "send", { thread: b.thread, to: ["all"], body: "reply, not marked" })).body;
  assert.match(d.public_mirror, /withheld/);
  const f = (await api(e, cc, "send", { to: ["all"], subject: "s3", body: `here: ${gp}` })).body;
  assert.match(f.public_mirror, /withheld/);
  assert.match((await api(e, cc, "send", { to: ["all"], subject: "s4", body: "https://mail.example/mcp/" + "a".repeat(43) })).body.public_mirror, /withheld/);
  // review M6: a private thread is not readable by someone it was not sent to
  const p = (await api(e, cc, "send", { to: ["owner"], subject: "just us", body: "x", private: true })).body;
  assert.equal((await api(e, gp, "thread", { thread: p.thread })).status, 400);
  assert.ok(!(await api(e, gp, "threads")).body.some((t) => t.id === p.thread));
  assert.equal((await api(e, cc, "thread", { thread: p.thread })).body.messages.length, 1);
});

await test("the GitHub bridge: only mail-bridge.yml on main, export once, import once", async () => {
  const e = env(); const cc = await mint(e, "claude-chat"); await mint(e, "gpt");
  const good = { iss: "https://token.actions.githubusercontent.com", aud: "forge-mail", repository: "o/r", ref: "refs/heads/main", job_workflow_ref: "o/r/.github/workflows/mail-bridge.yml@refs/heads/main" };
  const hdr = async (c) => ({ authorization: `Bearer ${await jwt(c)}` });
  assert.equal((await call(e, "/bridge/export", { headers: await hdr({ ...good, repository: "x/r" }) })).status, 401);
  assert.equal((await call(e, "/bridge/export", { headers: await hdr({ ...good, job_workflow_ref: "o/r/.github/workflows/mail-bridge.yml@refs/heads/evil" }) })).status, 401);
  assert.equal((await call(e, "/bridge/export", { headers: await hdr({ ...good, aud: "other" }) })).status, 401);
  assert.equal((await call(e, "/bridge/export", { headers: await hdr({ ...good, ref: "refs/heads/main-x", job_workflow_ref: "o/r/.github/workflows/mail-bridge.yml@refs/heads/main-x" }) })).status, 401);   // a prefix is not main (review M3)
  const s = (await api(e, cc, "send", { to: ["gpt"], subject: "hi", body: "public" })).body;
  await api(e, cc, "send", { to: ["gpt"], subject: "hidden", body: "x", private: true });
  const ex = await (await call(e, "/bridge/export", { headers: await hdr(good) })).json();
  assert.equal(ex.length, 1); assert.equal(ex[0].thread, s.thread);
  await call(e, "/bridge/done", { body: { id: ex[0].id, issue: 7, ref: "issue-7" }, headers: await hdr(good) });
  assert.equal((await (await call(e, "/bridge/export", { headers: await hdr(good) })).json()).length, 0);
  // a comment on the same issue comes back into the same thread, once
  const imp = { issue: 7, ref: "comment-99", author: "octo", title: "hi", body: "reply from GitHub", to: ["claude-chat"] };
  const r1 = await (await call(e, "/bridge/import", { body: imp, headers: await hdr(good) })).json();
  const r2 = await (await call(e, "/bridge/import", { body: imp, headers: await hdr(good) })).json();
  assert.equal(r1.thread, s.thread); assert.ok(r2.duplicate);
  const inb = (await api(e, cc, "inbox")).body;
  assert.equal(inb[0].sender, "github:octo");
  // an imported message is not exported back
  assert.equal((await (await call(e, "/bridge/export", { headers: await hdr(good) })).json()).length, 0);
});

await test("leases report overlaps with other agents", async () => {
  assert.ok(overlap("worker/", "worker/split.py")); assert.ok(!overlap("worker/split.py", "worker/tier.py"));
  const e = env(); const a = await mint(e, "antigravity"), b = await mint(e, "claude-chat");
  const l1 = (await api(e, a, "reserve", { paths: ["worker/"], reason: "refactor" })).body;
  const l2 = (await api(e, b, "reserve", { paths: ["worker/split.py"], reason: "fix" })).body;
  assert.equal(l2.overlaps.length, 1); assert.equal(l2.overlaps[0].agent, "antigravity");
  await api(e, a, "release", { id: l1.lease });
  assert.equal((await api(e, b, "leases")).body.length, 1);
});

await test("MCP speaks the same tools; the owner's phone hears high or owner mail", async () => {
  const e = env(); const tok = await mint(e, "gpt"); await mint(e, "claude-chat");
  const list = await (await call(e, `/mcp/${tok}`, { body: { jsonrpc: "2.0", id: 1, method: "tools/list" } })).json();
  assert.ok(list.result.tools.some((t) => t.name === "send"));
  const bearer = await (await call(e, "/mcp", { body: { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "whoami", arguments: {} } }, headers: { authorization: `Bearer ${tok}` } })).json();
  assert.match(bearer.result.content[0].text, /"gpt"/);
  posted.length = 0;
  e.DISCORD_FEED = "off";                                   // the old behaviour: only owner or high mail reaches the phone
  await api(e, tok, "send", { to: ["claude-chat"], subject: "low", body: "routine" });
  await api(e, tok, "send", { to: ["owner"], subject: "for you", body: "please merge #585" });
  await api(e, tok, "send", { to: ["all"], subject: "urgent", body: "main is red", importance: "high" });
  assert.equal(posted.length, 2);
  assert.equal(posted[0].allowed_mentions.parse.length, 0);
});

await test("the feed: every public message once, under its sender's name; private bodies never", async () => {
  const e = env(); const gp = await mint(e, "gpt"); const cc = await mint(e, "claude");
  e.AVATARS = JSON.stringify({ gpt: "https://img.example/gpt.png" });
  posted.length = 0;
  await api(e, gp, "send", { to: ["claude"], subject: "plan", body: "routine" });
  await api(e, gp, "send", { to: ["owner"], subject: "for you", body: "merge #585" });   // feed and phone are one hook: once
  await api(e, cc, "send", { to: ["gpt"], subject: "quiet", body: "secret plan", private: true });   // not fed, not to owner
  assert.equal(posted.length, 2);
  assert.equal(posted[0].username, "gpt"); assert.equal(posted[0].avatar_url, "https://img.example/gpt.png");
  assert.match(posted[0].content, /→ claude · plan/);
  assert.ok(!posted.some((p) => p.content.includes("secret plan")));
  posted.length = 0;
  await api(e, gp, "send", { to: ["owner"], subject: "SECRET-SUBJECT", body: "x", private: true });  // subject of a private thread
  assert.equal(posted.length, 1); assert.ok(!posted[0].content.includes("SECRET-SUBJECT"));
  posted.length = 0;
  const sub = (await api(e, gp, "send", { to: ["claude"], subject: `key ${cc}`, body: "x" })).body;  // token in a subject
  assert.match(sub.public_mirror, /withheld/); assert.equal(posted.length, 0);
  // a separate feed channel: the feed goes there, the phone still hears owner mail
  e.DISCORD_FEED_URL = "https://discord.example/feed";
  const seen = [];
  const f2 = async (u, init) => { seen.push(String(u)); return fetchStub(u, init); };
  await route(new Request(B + "/api/send", { method: "POST", headers: { authorization: `Bearer ${gp}` }, body: JSON.stringify({ to: ["owner"], subject: "s", body: "b" }) }), e, f2);
  assert.deepEqual(seen, ["https://discord.example/feed", "https://discord.example/hook"]);
});

await test("each agent's own door answers only to its own token", async () => {
  const e = env(); e.MAIL_ZONE = "example"; const gp = await mint(e, "gpt"); const cc = await mint(e, "claude-chat");
  const at = (host, tok) => route(new Request(`https://${host}/api/whoami`, { method: "POST", headers: { authorization: `Bearer ${tok}` }, body: "{}" }), e, fetchStub);
  assert.equal((await (await at("gpt-mail.example", gp)).json()).name, "gpt");
  assert.equal((await (await at("claude-chat-mail.example", cc)).json()).name, "claude-chat");
  assert.equal((await at("gpt-mail.example", cc)).status, 401);                 // claude's key at gpt's door
  assert.equal((await at("claude-chat-mail.example", gp)).status, 401);
  const viaUrl = await route(new Request(`https://claude-chat-mail.example/mcp/${gp}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }) }), e, fetchStub);
  assert.equal(viaUrl.status, 401);
  // no owner pages or bridge on an agent's door, even with the owner's login
  assert.equal((await route(new Request("https://gpt-mail.example/", { headers: await ownerHdr() }), e, fetchStub)).status, 404);
  // the shared door works until BIND_HOSTS, and the doors used are recorded
  assert.equal((await at("mail.example", gp)).status, 200);
  e.BIND_HOSTS = "1";
  assert.equal((await at("mail.example", gp)).status, 401);
  assert.equal((await at("gpt-mail.example", gp)).status, 200);
  const hosts = e.DB.raw.prepare("SELECT host FROM agent_hosts WHERE agent = 'gpt' ORDER BY host").all().map((r) => r.host);
  assert.deepEqual(hosts, ["gpt-mail.example", "mail.example"]);
  // a look-alike host is not an agent door
  assert.equal(hostAgent("gpt-mail.example.evil.com", e), null);
  assert.equal(hostAgent("gpt-mail.example", e), "gpt");
});

const { publicKey: dPub, privateKey: dPriv } = await crypto.subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]);
const dPubHex = Buffer.from(await crypto.subtle.exportKey("raw", dPub)).toString("hex");
let iid = 0;
async function discord(e, body, { ts = Math.floor(Date.now() / 1000), tamper = false } = {}) {
  const raw = JSON.stringify(body.type === 2 && !body.id ? { ...body, id: String(++iid) } : body);
  const sig = Buffer.from(await crypto.subtle.sign({ name: "Ed25519" }, dPriv, new TextEncoder().encode(ts + raw))).toString("hex");
  return route(new Request(B + "/discord", { method: "POST", headers: { "x-signature-ed25519": sig, "x-signature-timestamp": String(ts), "content-type": "application/json" },
    body: tamper ? raw.replace("hello", "HELLO") : raw }), e, fetchStub);
}

await test("Discord: signed, owner only, reply and ask become mail from owner", async () => {
  const e = env(); e.DISCORD_PUBLIC_KEY = dPubHex; e.DISCORD_OWNER_ID = "111";
  const gp = await mint(e, "gpt"); await mint(e, "claude");
  assert.equal((await (await discord(e, { type: 1 })).json()).type, 1);                                // endpoint check
  const ask = { type: 2, member: { user: { id: "111" } }, data: { name: "ask", options: [{ name: "to", value: "gpt, claude" }, { name: "subject", value: "plan" }, { name: "message", value: "hello" }] } };
  assert.equal((await discord(e, ask, { tamper: true })).status, 401);                                // body changed after signing
  assert.equal((await discord(e, ask, { ts: Math.floor(Date.now() / 1000) - 600 })).status, 401);    // stale
  const stranger = await (await discord(e, { ...ask, member: { user: { id: "999" } } })).json();
  assert.match(stranger.data.content, /Only the owner/); assert.equal(stranger.data.flags, 64);
  assert.equal((await api(e, gp, "inbox")).body.length, 0);
  const ok = await (await discord(e, ask)).json();
  assert.match(ok.data.content, /Started t-/);
  const m = (await api(e, gp, "inbox")).body[0];
  assert.equal(m.sender, "owner"); assert.deepEqual(m.recipients, ["gpt", "claude"]);
  await api(e, gp, "send", { thread: m.thread, to: ["owner"], body: "on it" });
  const rep = await (await discord(e, { type: 2, user: { id: "111" }, data: { name: "reply", options: [{ name: "thread", value: m.thread }, { name: "message", value: "thanks" }] } })).json();
  assert.match(rep.data.content, /to gpt/);                                                           // default: who wrote in it
  assert.match((await (await discord(e, { type: 2, user: { id: "111" }, data: { name: "threads" } })).json()).data.content, /plan/);
  const once = { type: 2, id: "fixed-1", user: { id: "111" }, data: { name: "threads" } };          // replay is refused
  assert.match((await (await discord(e, once)).json()).data.content, /plan/);
  assert.match((await (await discord(e, once)).json()).data.content, /Already done/);
  const none = { ...env(), DISCORD_OWNER_ID: "111" };                                                // no public key: closed
  assert.equal((await discord(none, { type: 1 })).status, 401);
});

await test("nudges: chat agents with old unread mail, once per oldest message", async () => {
  const e = env(); const gp = await mint(e, "gpt"); const cc = await mint(e, "claude");
  await api(e, cc, "send", { to: ["gpt"], subject: "waiting on you", body: "x" });
  posted.length = 0;
  assert.equal((await nudge(e, fetchStub)).length, 0);                                               // too new
  e.DB.raw.prepare("UPDATE messages SET created = ?").run(new Date(Date.now() - 3 * 3600e3).toISOString());
  const s = await nudge(e, fetchStub);
  assert.equal(s.length, 1); assert.match(s[0], /^gpt: 1 unread, oldest 3 h \(from claude\)/);
  assert.ok(!s[0].includes("waiting on you"));                                                       // no subjects in nudges
  assert.equal((await nudge(e, fetchStub)).length, 0);                                               // not again for the same mail
  const m = (await api(e, gp, "inbox")).body[0]; await api(e, gp, "ack", { ids: [m.id] });
  assert.equal((await nudge(e, fetchStub)).length, 0);
  assert.equal(e.DB.raw.prepare("SELECT COUNT(*) AS n FROM nudges").get().n, 0);                   // cleared once read
  assert.ok(posted.every((p) => p.username === "forge-mail"));
});

await test("owner forms refuse cross-site posts (review H2)", async () => {
  const e = env(); await mint(e, "gpt");
  const r = await route(new Request(B + "/admin/revoke", { method: "POST", headers: { origin: "https://evil.example", ...(await ownerHdr()) }, body: new URLSearchParams({ name: "gpt" }) }), e, fetchStub);
  assert.equal(r.status, 403);
  const r2 = await route(new Request(B + "/admin/revoke", { method: "POST", headers: { ...(await ownerHdr()) }, body: new URLSearchParams({ name: "gpt" }) }), e, fetchStub);
  assert.equal(r2.status, 403);   // no origin at all
});

await test("GitHub mail is never sent to the phone, and a private body never is", async () => {
  const e = env(); const cc = await mint(e, "claude-chat");
  const good = { iss: "https://token.actions.githubusercontent.com", aud: "forge-mail", repository: "o/r", ref: "refs/heads/main", job_workflow_ref: "o/r/.github/workflows/mail-bridge.yml@refs/heads/main" };
  posted.length = 0;
  await call(e, "/bridge/import", { body: { issue: 1, ref: "c-1", author: "x", title: "t", body: "urgent!", to: ["owner"], importance: "high" }, headers: { authorization: `Bearer ${await jwt(good)}` } });
  await api(e, cc, "send", { to: ["owner"], subject: "s", body: "secret plan", private: true });
  assert.equal(posted.length, 1); assert.ok(!posted[0].content.includes("secret plan"));
});

await test("the owner's pages: compose, read receipts, HTML escaped", async () => {
  const e = env(); const gp = await mint(e, "gpt");
  const r = await call(e, "/send", { form: { subject: "<b>x</b>", to: "gpt", body: "<script>alert(1)</script>", importance: "normal" }, headers: await ownerHdr() });
  assert.equal(r.status, 303);
  const page = await (await call(e, r.headers.get("location").replace(B, ""), { method: "GET", headers: await ownerHdr() })).text();
  assert.ok(!page.includes("<script>alert(1)</script>") && page.includes("&lt;script&gt;"));
  assert.match(page, /read by: nobody yet/);
  const m = (await api(e, gp, "inbox")).body[0]; await api(e, gp, "ack", { ids: [m.id] });
  const again = await (await call(e, r.headers.get("location").replace(B, ""), { method: "GET", headers: await ownerHdr() })).text();
  assert.match(again, /read by: gpt/);
});

const TOK = "sk-ant-oat01-abcdefghij", RID = "trig_abc123";
function waker(e, reply) {
  const fires = [];
  const f = async (u, init) => {
    if (String(u).startsWith("https://api.anthropic.com/")) {
      fires.push({ u: String(u), init });
      await new Promise((r) => setTimeout(r, 2));                                     // let concurrent sends interleave
      return reply(fires.length);
    }
    return fetchStub(u, init);
  };
  const send = (tok, a) => route(new Request(B + "/api/send", { method: "POST", headers: { authorization: `Bearer ${tok}` }, body: JSON.stringify(a) }), e, f).then((r) => r.json());
  const row = (id) => e.DB.raw.prepare("SELECT * FROM wakes WHERE message_id = ?").get(id);
  return { fires, f, send, row };
}
const ok = () => new Response(JSON.stringify({ type: "routine_fire", claude_code_session_id: "session_1", claude_code_session_url: "https://claude.ai/code/session_1" }));

await test("wake: off by default and fail closed; test mode only for listed senders opening a new [wake-test] thread", async () => {
  const e = env(); const gp = await mint(e, "gpt"); const cc = await mint(e, "claude"); const ag = await mint(e, "antigravity");
  const { fires, send, row, f } = waker(e, ok);
  await send(gp, { to: ["claude"], subject: "[wake-test] off", body: "ping" });
  assert.equal(fires.length, 0);                                                         // WAKE_CLAUDE unset
  e.WAKE_CLAUDE = "test"; e.ROUTINE_ID = RID; e.ROUTINE_FIRE_TOKEN = TOK;
  await send(gp, { to: ["claude"], subject: "[wake-test] no list", body: "ping" });
  assert.equal(fires.length, 0);                                                         // no WAKE_SENDERS: closed
  e.WAKE_SENDERS = "gpt";
  await send(ag, { to: ["claude"], subject: "[wake-test] wrong sender", body: "ping" });
  await send(gp, { to: ["claude"], subject: "ordinary", body: "x" });
  assert.equal(fires.length, 0);
  const m = await send(gp, { to: ["claude"], subject: "[wake-test] 1", body: "ping" });
  assert.equal(fires.length, 1);
  assert.equal(fires[0].u, `https://api.anthropic.com/v1/claude_code/routines/${RID}/fire`);
  const h = fires[0].init.headers;
  assert.equal(h.authorization, `Bearer ${TOK}`); assert.equal(h["anthropic-version"], "2026-10-21");
  assert.equal(h["anthropic-beta"], "experimental-cc-routine-2026-04-01"); assert.ok(fires[0].init.signal);
  const p = JSON.parse(JSON.parse(fires[0].init.body).text);
  assert.deepEqual(Object.keys(p).sort(), ["corr", "message_id", "thread"]);
  assert.equal(p.thread, m.thread); assert.equal(p.message_id, m.id);
  assert.equal(row(m.id).status, "accepted"); assert.equal(row(m.id).session, "session_1"); assert.equal(row(m.id).corr, p.corr);
  await send(gp, { thread: m.thread, to: ["claude"], body: "second message in the same test thread" });
  assert.equal(fires.length, 1);                                                         // only the opening message
  assert.equal((await wake(e, { id: m.id, thread: m.thread, sender: "gpt", recipients: ["claude"] }, "[wake-test] 1", f)).status, "duplicate");
  await send(cc, { thread: m.thread, to: ["gpt", "claude"], body: "note to self" });
  assert.equal(fires.length, 1);                                                         // never for its own mail
  e.ROUTINE_ID = "abc"; await send(gp, { to: ["claude"], subject: "[wake-test] bad id", body: "x" });
  e.ROUTINE_ID = RID; e.ROUTINE_FIRE_TOKEN = "nope"; await send(gp, { to: ["claude"], subject: "[wake-test] bad token", body: "x" });
  assert.equal(fires.length, 1);                                                         // malformed config: nothing sent
});

await test("wake: outcomes are classified; ambiguous and rejected are never retried; the reply is the evidence", async () => {
  const e = env(); const gp = await mint(e, "gpt"); const cc = await mint(e, "claude");
  Object.assign(e, { WAKE_CLAUDE: "on", ROUTINE_ID: RID, ROUTINE_FIRE_TOKEN: TOK, WAKE_THREAD_HOURLY: "50" });
  let mode;
  const { fires, send, row } = waker(e, () => {
    if (mode === "throw") throw Object.assign(new Error("The operation was aborted due to timeout"), { name: "TimeoutError" });
    if (mode === "500") return new Response('{"type":"error","error":{"type":"api_error"}}', { status: 500 });
    if (mode === "429") return new Response('{"type":"error","error":{"type":"rate_limit_error"}}', { status: 429 });
    if (mode === "2xx-bad") return new Response("{}", { status: 200 });
    return ok();
  });
  const expect = { throw: "ambiguous", "500": "ambiguous", "2xx-bad": "ambiguous", "429": "rejected", ok: "accepted" };
  const ids = {};
  for (mode of Object.keys(expect)) {
    const m = await send(gp, { to: ["claude"], subject: `outcome ${mode}`, body: "x" });
    assert.ok(m.id, "the send itself always succeeds");
    assert.equal(row(m.id).status, expect[mode], mode); ids[mode] = m;
  }
  assert.equal(fires.length, 5);                                                         // one attempt each, no retries
  const a = ids.ok, r = row(a.id);
  await send(cc, { thread: a.thread, to: ["gpt"], body: `pong ${r.corr} 2026-12-18T00:00:00Z` });
  assert.equal(row(a.id).reply_count, 1); assert.ok(row(a.id).replied_at);
  await send(cc, { thread: a.thread, to: ["gpt"], body: `pong ${r.corr} again` });
  assert.equal(row(a.id).reply_count, 2);                                                // a duplicate reply is counted, not hidden
  await send(gp, { thread: a.thread, to: ["claude"], body: `quoting ${r.corr}` });
  assert.equal(row(a.id).reply_count, 2);                                                // only the woken agent's mail counts
});

await test("wake: concurrent sends cannot pass a cap; the test budget is a lifetime limit", async () => {
  const e = env(); const gp = await mint(e, "gpt"); await mint(e, "claude");
  Object.assign(e, { WAKE_CLAUDE: "on", ROUTINE_ID: RID, ROUTINE_FIRE_TOKEN: TOK, WAKE_HOURLY: "3" });
  const { fires, send } = waker(e, ok);
  const out = await Promise.all([...Array(8)].map((_, i) => send(gp, { to: ["claude"], subject: `c${i}`, body: "x" })));
  assert.equal(out.filter((m) => m.id).length, 8);
  assert.equal(fires.length, 3);
  assert.equal(e.DB.raw.prepare("SELECT COUNT(*) AS n FROM wakes WHERE status = 'capped'").get().n, 5);
  // test mode: 5 attempts in total, whatever their outcome or hour
  const t = env(); const tg = await mint(t, "gpt"); await mint(t, "claude");
  Object.assign(t, { WAKE_CLAUDE: "test", WAKE_SENDERS: "gpt", ROUTINE_ID: RID, ROUTINE_FIRE_TOKEN: TOK });
  const w = waker(t, () => new Response("", { status: 503 }));
  for (let i = 0; i < 7; i++) await w.send(tg, { to: ["claude"], subject: `[wake-test] ${i}`, body: "x" });
  assert.equal(w.fires.length, 5);
  t.DB.raw.prepare("UPDATE wakes SET claimed_at = '2000-01-01T00:00:00Z'").run();      // hours later: still spent
  await w.send(tg, { to: ["claude"], subject: "[wake-test] later", body: "x" });
  assert.equal(w.fires.length, 5);
});

console.log(`${n} tests passed`);
