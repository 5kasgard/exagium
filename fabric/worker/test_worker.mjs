// Tests for the connector (fabric/worker/worker.js) with GitHub stubbed: node fabric/worker/test_worker.mjs
import assert from "node:assert/strict";
const W = (await import("./worker.js")).default;

const RAW = {
  "router-runs/experiments/minif2f_lean_goedel1_diag/48263618544/verdict.json": '{"verdict": {"verdict": "holds"}}',
};
const COMMITS = [
  { commit: { message: "experiment minif2f_lean_goedel1_diag: holds (run 48263618544)", committer: { date: "2026-12-09T08:49:15Z" } } },
  { commit: { message: "kaggle prover_timing (run 48263621712)", committer: { date: "2026-12-09T09:00:29Z" } } },
  { commit: { message: "modal hello (run 48263408937)", committer: { date: "2026-12-09T08:43:04Z" } } },
  { commit: { message: "router probe, run 48162674274", committer: { date: "2026-12-08T21:18:21Z" } } },
];
const seen = [];
globalThis.fetch = async (url) => {
  seen.push(String(url));
  if (String(url).startsWith("https://api.github.com/")) return new Response(JSON.stringify(COMMITS), { status: 200 });
  const key = String(url).replace("https://raw.githubusercontent.com/5kasgard/exagium/", "");
  return key in RAW ? new Response(RAW[key], { status: 200 }) : new Response("nf", { status: 404 });
};
async function call(name, args) {
  const r = await W.fetch(new Request("https://x/mcp", { method: "POST",
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name, arguments: args } }) }));
  return (await r.json()).result.content[0].text;
}

const latest = JSON.parse(await call("latest_results", {}));
assert.deepEqual(latest.map((x) => [x.lane, x.name, x.verdict, x.run]), [
  ["experiment", "minif2f_lean_goedel1_diag", "holds", "48263618544"],
  ["kaggle", "prover_timing", null, "48263621712"],
  ["modal", "hello", null, "48263408937"]]);   // the probe commit has no lane pattern: left out, not guessed
assert.equal(latest[0].path, "experiments/minif2f_lean_goedel1_diag/48263618544/");
assert.equal(JSON.parse(await call("latest_results", { lane: "kaggle" })).length, 1);

assert.match(await call("read_result", { path: "experiments/minif2f_lean_goedel1_diag/48263618544/verdict.json" }), /holds/);
assert.match(await call("read_result", { path: "router-runs:experiments/minif2f_lean_goedel1_diag/48263618544/verdict.json" }), /holds/);
for (const bad of ["../main/README.md", "experiments/../../x", "/etc/passwd", "audit/notes/x.md", "kaggle/", "kaggle\\x",
  "experiments/%2e%2e/%2e%2e/main/README.md", "experiments/.\n./.\n./main/x", "experiments/a?b", "experiments/a#b",
  "experiments//x", "experiments/./x"])
  assert.match(await call("read_result", { path: bad }), /^refused/, bad);
for (const bad of ["audit/notes/%2e%2e/%2e%2e/main/README.md", "audit/notes/../../x"])
  assert.match(await call("read_note", { path: bad }), /^refused/, bad);
assert.ok(seen.every((u) => /^https:\/\/(api\.github\.com\/|raw\.githubusercontent\.com\/5kasgard\/exagium\/router-runs\/(experiments|kaggle|modal|router)\/)/.test(u)), seen.join(" "));

const list = await W.fetch(new Request("https://x/mcp", { method: "POST",
  body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" }) }));
const names = (await list.json()).result.tools.map((t) => t.name);
for (const n of ["queue_summary", "queue_item", "queue_search", "recent_events", "findings", "read_note", "latest_results", "read_result"])
  assert.ok(names.includes(n), n);
for (const n of ["capability_discover","capability_describe","capability_query"]) assert.ok(names.includes(n), n);

// Full Worker JSON-RPC path with fixed GitHub responses; no real network.
const mainSha="a".repeat(40), pilotSha="b".repeat(40);
const currentCatalog=JSON.stringify({version:1,entries:[{id:"queue.search",adapter:"queue_search",title:"Queue search",state:"active",fixed:{}}]});
const wireSeen=[];
globalThis.fetch=async url=>{
  const u=String(url);wireSeen.push(u);
  if(u.endsWith("/git/ref/heads/main"))return Response.json({ref:"refs/heads/main",object:{type:"commit",sha:mainSha}});
  if(u.endsWith("/git/ref/heads/pilot/lgn-20261115"))return Response.json({ref:"refs/heads/pilot/lgn-20261115",object:{type:"commit",sha:pilotSha}});
  if(u.endsWith(mainSha+"/fabric/mcp/capabilities.v1.json"))return new Response(currentCatalog);
  if(u.endsWith(pilotSha+"/audit/2026-11-17/queue.json"))return Response.json({items:[{id:"R10",status:"parked",title:"Temporal graph",blocked_by:[],touches:[]}]});
  throw Error("unexpected fetch: "+u);
};
const discovered=JSON.parse(await call("capability_discover",{}));
assert.equal(discovered.entries[0].id,"queue.search");
assert.match(discovered.revision,/^read-gateway-v6:[a-f0-9]{40}:[a-f0-9]{64}$/);
const observed=JSON.parse(await call("capability_query",{id:"queue.search",revision:discovered.revision,arguments:{text:"Temporal"}}));
assert.equal(observed.data_revision,pilotSha);
assert.equal(observed.result[0].id,"R10");
assert.ok(wireSeen.includes("https://raw.githubusercontent.com/5kasgard/exagium/"+pilotSha+"/audit/2026-11-17/queue.json"));

await import("../mcp/test_capability_gateway.mjs");
await import("./test_capability_transport.mjs");
await import("./test_repository_read.mjs");
await import("./test_repository_queries.mjs");
await import("../mcp/test_gap_diagnosis.mjs");
await import("../mcp/test_gap_packet.mjs");
console.log("worker tests: ok");
