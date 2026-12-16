// Adapter-level tests using real catalog parsing/validation; no network.
import assert from "node:assert/strict";
import { buildTransport } from "./capability_transport.mjs";
const main="a".repeat(40), state1="b".repeat(40), state2="c".repeat(40);
const digest="d".repeat(64);
let state=state1;
const seen=[],calls=[];
const manifest={version:1,entries:[{id:"queue.search",adapter:"queue_search",title:"Queue search",state:"active",fixed:{}}]};
const fetcher=async url=>{
  seen.push(url);
  if(url.endsWith("/git/ref/heads/main"))return {ok:true,json:async()=>({ref:"refs/heads/main",object:{type:"commit",sha:main}})};
  if(url.endsWith("/git/ref/heads/pilot/lgn-20261115"))return {ok:true,json:async()=>({ref:"refs/heads/pilot/lgn-20261115",object:{type:"commit",sha:state}})};
  if(url.endsWith(main+"/fabric/mcp/capabilities.v1.json"))return {ok:true,text:async()=>JSON.stringify(manifest)};
  throw Error("unexpected fetch "+url);
};
const t=buildTransport({queue_search:{run:async (args,ref)=>{calls.push({args,ref});return [{id:"R10"}]}}},fetcher,async()=>digest);
const d=await t.discover();
assert.equal(d.entries[0].id,"queue.search");
assert.equal(d.revision,"read-gateway-v3:"+main+":"+digest);
const a=await t.query({id:"queue.search",revision:d.revision,arguments:{}});
assert.equal(a.data_revision,state1);
assert.equal(calls[0].ref,state1);
state=state2;
assert.equal((await t.query({id:"queue.search",revision:d.revision,arguments:{},expected_data_revision:state1})).error,"stale_data");
assert.equal(calls.length,1);
assert.equal((await t.query({id:"queue.search",revision:d.revision,arguments:{},expected_data_revision:state2})).data_revision,state2);
assert.equal(calls[1].ref,state2);
assert.ok(seen.every(u=>u.startsWith("https://api.github.com/repos/5kasgard/exagium/git/ref/heads/")||u.endsWith(main+"/fabric/mcp/capabilities.v1.json")));
console.log("capability transport: 9 fixture assertions passed");
