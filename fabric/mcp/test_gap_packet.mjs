import assert from "node:assert/strict";
import { gapAdapter } from "./gap_packet.mjs";
import { readGateway } from "./capability_gateway.mjs";
let reads=0;
const hash=async raw=>{
  // Stable injected hash for identity behaviour only, not a cryptographic test.
  let h=2166136261;for(const c of raw)h=Math.imul(h^c.charCodeAt(0),16777619)>>>0;
  return h.toString(16).padStart(8,"0").repeat(8);
};
const entries=[
{id:"gap.prepare",adapter:"gap_prepare",title:"Prepare gap",state:"active",fixed:{}},
{id:"repo.tree_query",adapter:"tree",title:"Recursive tree search",state:"active",fixed:{}},
{id:"repo.tree",adapter:"tree",title:"Nonrecursive tree traversal",state:"active",fixed:{}},
{id:"repo.old",adapter:"tree",title:"Retired tree reader",state:"retired",fixed:{}}];
const adapters={gap_prepare:gapAdapter(hash),tree:{source:"fixture",properties:{},required:[],defaults:{},run:async()=>{reads++;return {};}}};
const g=readGateway(async()=>({revision:"r",manifest:{version:1,entries}}),adapters);
const base={need:"git-tree",input_type:"git/tree",output_contract:"complete-tree.v1",capability_id:"repo.tree_query",
error:"upstream_tree_incomplete",evidence_commit:"a".repeat(40),evidence_path:"fabric/worker/repository_read.mjs",search:"tree"};
const q=async args=>g.query({id:"gap.prepare",revision:"r",arguments:{...base,...args}});
let r=(await q({})).result;
assert.equal(r.next,"evaluate_known_fallback");assert.equal(r.fallback.id,"repo.tree");assert.equal(r.fallback.available,true);
assert.equal(r.catalogue.matched,3);assert.equal(r.evidence_status,"reporter_supplied_not_verified");
assert.equal(r.novelty,"not_assessed");assert.equal(r.build_authorized,false);assert.equal(r.execution_authorized,false);
assert.equal(r.checker.status,"not_supplied");
assert.equal((await q({})).result.observation_id,r.observation_id);
let other=(await q({evidence_commit:"b".repeat(40)})).result;
assert.equal(other.need_id,r.need_id);assert.notEqual(other.observation_id,r.observation_id);
assert.notEqual((await q({output_contract:"other.v1"})).result.need_id,r.need_id);
entries[2].state="retired";
r=(await q({})).result;assert.equal(r.fallback.available,false);assert.equal(r.next,"inspect_known_capability_and_alternatives");
r=(await q({capability_id:"repo.unknown",error:"unknown_capability",search:"missing"})).result;
assert.equal(r.catalogue.exact,null);assert.equal(r.catalogue.matched,0);assert.equal(r.next,"search_existing_capabilities_and_prior_art");assert.equal(r.novelty,"not_assessed");
r=(await q({error:"stale_data"})).result;assert.equal(r.next,"repair_observation");
r=(await q({error:"github_http_403"})).result;assert.equal(r.next,"inspect_existing_failure");
r=(await q({checker_id:"known-answers.v1"})).result;assert.equal(r.checker.status,"reporter_supplied_not_verified");
assert.equal((await q({evidence_path:"../secret"})).result.error,"invalid_arguments");
assert.equal((await q({evidence_commit:"main"})).result.error,"invalid_arguments");
assert.equal((await q({command:"exec"})).error,"invalid_or_fixed_arguments");
assert.equal(reads,0);
console.log("gap packet fixtures: passed");
