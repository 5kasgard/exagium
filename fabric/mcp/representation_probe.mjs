// Representation probe, not a database-engine benchmark. No network or model calls.
// Run on a pinned source queue read by the host; no client-provided snapshot required.
export const PLAN = {
  question:"Do row, column and reverse-index projections answer the same fixed queue questions, and how much logical work/storage does each require?",
  workloads:["status counts","exact item lookup for all observed IDs and one absent control","direct dependents for all observed IDs and one absent control","transitive dependents for P11/P13/P20/P24/P36/P40"],
  decision:"Reject any representation whose answers differ from direct source-record scans. Report logical operations and serialized UTF-8 bytes; an index is a candidate for repeated reverse traversal only if it reduces comparisons/edge visits at an explicit storage/build cost. No database engine selection, latency or total cost claim from this probe.",
  exclusions:"File contents, event history, other relation types, concurrency, disk I/O, compression, SQL engines, update/maintenance cost and unknown graph edges are not tested."
};
const bytes=s=>{let n=0;for(const c of s){const k=c.codePointAt(0);n+=k<128?1:k<2048?2:k<65536?3:4;}return n;};
const ordered=xs=>[...xs].sort();
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const count=()=>({status_reads:0,id_comparisons:0,edge_checks:0,index_lookups:0,index_entries_read:0});
function validated(q){
  if(!q||!Array.isArray(q.items))throw Error("invalid queue");
  const seen=new Set();
  return q.items.map(x=>{
    if(typeof x.id!=="string"||!x.id||seen.has(x.id)||typeof x.status!=="string"||
       (x.blocked_by!=null&&(!Array.isArray(x.blocked_by)||x.blocked_by.some(v=>typeof v!=="string"))))throw Error("invalid queue item");
    seen.add(x.id);
    return [x.id,x.status,[...new Set(x.blocked_by||[])]];
  });
}
function direct(q,id){return ordered(q.items.filter(x=>(x.blocked_by||[]).includes(id)).map(x=>x.id));}
function closure(get,start){
  const seen=new Set([start]),queue=[start];
  for(let i=0;i<queue.length;i++)for(const next of get(queue[i]))if(!seen.has(next)){seen.add(next);queue.push(next);}
  seen.delete(start);return ordered(seen);
}
function summaries(values,c){
  const out=new Map();
  for(const v of values){c.status_reads++;out.set(v,(out.get(v)||0)+1);}
  return [...out].sort((a,b)=>a[0]<b[0]?-1:a[0]>b[0]?1:0);
}
export function probe(q){
  const rows=validated(q),cols={ids:rows.map(x=>x[0]),statuses:rows.map(x=>x[1]),blockers:rows.map(x=>x[2])};
  const byId=new Map(),reverse=new Map();let buildEdgeChecks=0;
  for(const [id,status,blockers] of rows){
    byId.set(id,status);
    for(const b of blockers){buildEdgeChecks++;if(!reverse.has(b))reverse.set(b,[]);reverse.get(b).push(id);}
  }
  let absent="__absent_control__";while(byId.has(absent))absent+="_";
  const queries=[...cols.ids,absent],roots=["P11","P13","P20","P24","P36","P40"].filter(x=>byId.has(x));
  const c1=count(),c2=count(),c3=count();
  const row={summary:()=>summaries(rows.map(x=>x[1]),c1),
    lookup:id=>{for(const x of rows){c1.id_comparisons++;if(x[0]===id)return x[1];}return null;},
    dependents:id=>{const out=[];for(const x of rows){for(const b of x[2]){c1.edge_checks++;if(b===id){out.push(x[0]);break;}}}return ordered(out);}};
  const column={summary:()=>summaries(cols.statuses,c2),
    lookup:id=>{for(let i=0;i<cols.ids.length;i++){c2.id_comparisons++;if(cols.ids[i]===id)return cols.statuses[i];}return null;},
    dependents:id=>{const out=[];for(let i=0;i<cols.blockers.length;i++)for(const b of cols.blockers[i]){c2.edge_checks++;if(b===id){out.push(cols.ids[i]);break;}}return ordered(out);}};
  const indexed={summary:()=>summaries(cols.statuses,c3),
    lookup:id=>{c3.index_lookups++;return byId.get(id)??null;},
    dependents:id=>{c3.index_lookups++;const out=reverse.get(id)||[];c3.index_entries_read+=out.length;return ordered(out);}};
  const oracleStatus=summaries(q.items.map(x=>x.status),count());
  const expectedLookup=new Map(q.items.map(x=>[x.id,x.status]));
  const oracleReverse=new Map(queries.map(x=>[x,direct(q,x)]));
  let comparisons=0;
  for(const rep of [row,column,indexed]){
    if(!equal(rep.summary(),oracleStatus))throw Error("status mismatch");comparisons++;
    for(const id of queries){
      if(rep.lookup(id)!==(expectedLookup.get(id)??null))throw Error("lookup mismatch");comparisons++;
      if(!equal(rep.dependents(id),oracleReverse.get(id)))throw Error("reverse mismatch");comparisons++;
    }
    for(const root of roots){
      if(!equal(closure(rep.dependents,root),closure(x=>direct(q,x),root)))throw Error("closure mismatch");comparisons++;
    }
  }
  const rowBytes=bytes(JSON.stringify(rows)),columnBytes=bytes(JSON.stringify(cols));
  const indexesBytes=bytes(JSON.stringify({byId:[...byId],reverse:[...reverse]}));
  return {scope:"queue ID/status/prerequisite projection only",items:rows.length,unique_edges:buildEdgeChecks,
    missing_blocker_ids:[...reverse.keys()].filter(x=>!byId.has(x)).length,roots,
    correctness:{comparisons,all_equal:true},workloads:{lookup_queries:queries.length,direct_queries:queries.length,closure_queries:roots.length},
    representation_bytes:{rows:rowBytes,columns:columnBytes,indexes_only:indexesBytes,columns_plus_indexes:columnBytes+indexesBytes},
    operations:{rows:c1,columns:c2,indexed:c3,index_build:{item_entries:rows.length,edge_entries:buildEdgeChecks}},
    limitations:PLAN.exclusions};
}
