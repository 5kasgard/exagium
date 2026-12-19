import assert from "node:assert/strict";
import { recordQuery } from "./record_query.mjs";
let observed=9;const calls=[];
const events=[{id:9,action:"pr",actor:"claimed",verified:0},{id:8,action:"run",agent:"a",verified:1},{id:7,action:"pr",actor:"claimed",verified:0}];
const db={
 prepare(sql){return {sql,bind(...args){return {all:async()=>{
  calls.push({sql,args});
  assert.match(sql,/^SELECT /);
  if(sql.startsWith("SELECT coalesce(max(id)"))return {results:[{high_water:observed}]};
  if(sql.includes("FROM events WHERE id = ?"))return {results:events.filter(x=>x.id===args[0])};
  if(sql.includes("FROM events WHERE id <= ?")){
    let rows=events.filter(x=>x.id<=args[0]),i=1;
    if(sql.includes("id < ?")){const before=args[i++];rows=rows.filter(x=>x.id<before);}
    for(const [key,expression] of [["agent","agent = ?"],["actor","actor = ?"],["action","action = ?"],["verified","verified = ?"],["at","at >= ?"]]){
      if(sql.includes(expression)){const value=args[i++];rows=rows.filter(x=>key==="at"?x[key]>=value:x[key]===value);}
    }
    return {results:rows.slice(0,args.at(-1))};
  }
  if(sql.includes("FROM agents WHERE"))return {results:[{id:"a",can:"read"},{id:"b",can:"read"}].filter(x=>x.id>args[0]).slice(0,args.at(-1))};
  throw Error("unexpected SQL "+sql);
 }};}}},
 async batch(stmts){calls.push(...stmts.map(x=>({sql:x.sql})));return [{results:[{total:2,active:1,service_verified:1}]},{results:[{total:3,service_verified:1,high_water:observed}]}];}
};
let r=await recordQuery(db,{kind:"summary"});assert.equal(r.events.total,3);
r=await recordQuery(db,{kind:"events",limit:1});assert.equal(r.rows[0].id,9);assert.equal(r.high_water,9);assert.equal(r.next_before_id,9);
observed=10;events.unshift({id:10,action:"run",verified:1});
r=await recordQuery(db,{kind:"events",high_water:9,before_id:9,limit:1});assert.equal(r.rows[0].id,8);assert.equal(r.observed_high_water,10);
r=await recordQuery(db,{kind:"events",high_water:9,before_id:8,limit:1});assert.equal(r.rows[0].id,7);assert.equal(r.next_before_id,null);
r=await recordQuery(db,{kind:"agents",limit:1});assert.equal(r.rows[0].id,"a");assert.equal(r.next_after,"a");
r=await recordQuery(db,{kind:"agents",after:"a"});assert.equal(r.rows[0].id,"b");
r=await recordQuery(db,{kind:"event",id:7});assert.equal(r.record.id,7);
r=await recordQuery(db,{kind:"events",agent:"a",verified:1});assert.equal(r.rows.length,1);assert.equal(r.rows[0].id,8);
r=await recordQuery(db,{kind:"events",high_water:11});assert.equal(r.error,"stale_high_water");
const before=calls.length;
for(const a of [{kind:"events",before_id:2},{kind:"events",limit:99},{kind:"summary",sql:"DELETE FROM events"},{kind:"__proto__"},{kind:"event",id:0},{kind:"events",verified:2}]){
 r=await recordQuery(db,a);assert.ok(r.error);
}
assert.equal(calls.length,before);
r=await recordQuery(db,{kind:"events",agent:"' OR 1=1 --"});assert.equal(r.rows.length,0);
assert.ok(calls.at(-1).sql.includes("agent = ?"));assert.ok(calls.at(-1).args.includes("' OR 1=1 --"));
assert.ok(calls.every(c=>!c.sql||c.sql.startsWith("SELECT ")));
assert.equal((await recordQuery(null,{kind:"events"})).error,"record_not_configured");
events.unshift({id:11,action:"x".repeat(3000)});observed=11;
assert.equal((await recordQuery(db,{kind:"events"})).error,"row_too_large");
assert.equal((await recordQuery(db,{kind:"event",id:11})).error,"row_too_large");
console.log("record query fixtures: passed");
