import assert from "node:assert/strict";
import { diagnoseGap } from "./gap_diagnosis.mjs";
import { readGateway } from "./capability_gateway.mjs";
const entries=[
 {id:"read.known",adapter:"known",title:"Known read",state:"active",fixed:{}},
 {id:"read.old",adapter:"known",title:"Retired read",state:"retired",fixed:{}},
 {id:"read.missing",adapter:"not-installed",title:"Known adapter gap",state:"active",fixed:{}}
];
let calls=0;
const adapter={source:"fixture",properties:{},required:[],defaults:{},run:async()=>{calls++;return {error:"unsupported_format"};}};
const g=readGateway(async()=>({revision:"r1",manifest:{version:1,entries}}),{known:adapter});
const q=id=>g.query({id,revision:"r1",arguments:{}});
let r=await g.discover({text:"nonexistent"});
assert.equal(r.total,0);assert.equal(r.diagnosis.category,"catalogue_gap");assert.equal(r.diagnosis.novelty,"not_assessed");
assert.equal(r.search_scope,"literal catalogue ID/title match only");
r=await g.discover({offset:4,revision:"r1"});
assert.equal(r.entries.length,0);assert.equal(r.total,3);assert.equal(r.diagnosis,undefined);
r=await q("read.unknown");assert.equal(r.reason,"not_registered");assert.equal(r.diagnosis.category,"catalogue_gap");
r=await q("read.old");assert.equal(r.reason,"retired");assert.equal(r.diagnosis.category,"known_retired");
r=await q("read.missing");assert.equal(r.reason,"adapter_missing");assert.equal(r.diagnosis.category,"known_unavailable");
assert.equal(calls,0);
r=await q("read.known");assert.equal(r.result.error,"unsupported_format");assert.equal(r.diagnosis.category,"reported_capability_gap");assert.equal(r.diagnosis.automatic_action,false);assert.equal(calls,1);
r=await g.query({id:"read.known",revision:"old",arguments:{}});assert.equal(r.diagnosis.category,"observation_consistency");assert.equal(calls,1);
r=await g.query({id:"read.known",revision:"r1",arguments:{command:"shell"}});assert.equal(r.diagnosis.category,"request_contract");assert.equal(calls,1);
assert.equal(diagnoseGap("github_http_403").category,"upstream_http_failure");
assert.equal(diagnoseGap("upstream_tree_incomplete").category,"representation_or_resource_limit");
assert.equal(diagnoseGap("new unexpected error").category,"unclassified_failure");
assert.equal(diagnoseGap("__proto__").novelty,"not_assessed");
assert.equal(diagnoseGap("field_not_found").category,"record_or_field_not_observed");
assert.equal(diagnoseGap("unsupported_language").next,"search_existing_capabilities");
console.log("gap diagnosis fixtures: passed");
