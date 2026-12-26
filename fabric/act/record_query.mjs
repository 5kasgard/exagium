// Authenticated, source-local reads of forge-record. No arbitrary SQL or write tools.
const MAX_BYTES=2048; // same compact-response precedent as graph_q/shift_brief, P21
const MAX_PAGE=8; // provisional pilot, not a measured optimum
const BASE={source:"forge-record",scope:"recorded D1 events/agents only; not a complete runtime audit"};
const err=(error,detail={})=>({...BASE,error,...detail});
const own=(o,k)=>Object.prototype.hasOwnProperty.call(o,k);
const positive=n=>Number.isSafeInteger(n)&&n>0;
const str=v=>typeof v==="string"&&v.length<=128&&!/[\u0000-\u001f]/.test(v);
function byteCount(s){let n=0;for(const c of s){let v=c.codePointAt(0);n+=v<128?1:v<2048?2:v<65536?3:4;}return n;}
const fits=o=>byteCount(JSON.stringify(o))<=MAX_BYTES;
function page(base,rows,limit,key,cursorName){
  let out={...BASE,...base,rows:[],[cursorName]:null};
  for(const row of rows.slice(0,limit)){
    const candidate={...out,rows:[...out.rows,row],[cursorName]:row[key]};
    if(!fits(candidate)){
      if(!out.rows.length)return err("row_too_large",{hint:"Use exact event lookup or existing record reader."});
      break;
    }
    out=candidate;
  }
  if(rows.length<=out.rows.length)out[cursorName]=null;
  return out;
}
const FIELDS={
  discover:[],summary:[],
  agents:["after","class","include_retired","limit"],
  events:["high_water","before_id","agent","actor","action","verified","since","limit"],
  event:["id"]
};
export const RECORD_QUERY_SCHEMA={type:"object",required:["kind"],additionalProperties:false,properties:{
  kind:{type:"string",enum:Object.keys(FIELDS)},limit:{type:"integer",minimum:1,maximum:MAX_PAGE},
  after:{type:"string",maxLength:128},class:{type:"string",maxLength:128},include_retired:{type:"boolean"},
  high_water:{type:"integer",minimum:0},before_id:{type:"integer",minimum:1},
  agent:{type:"string",maxLength:128},actor:{type:"string",maxLength:128},action:{type:"string",maxLength:128},
  verified:{type:"integer",enum:[0,1]},since:{type:"string",maxLength:128},id:{type:"integer",minimum:1}
}};
export async function recordQuery(db,a){
  if(!a||typeof a!=="object"||Array.isArray(a)||typeof a.kind!=="string"||!own(FIELDS,a.kind)||Object.keys(a).some(k=>k!=="kind"&&!FIELDS[a.kind].includes(k)))return err("invalid_arguments");
  if(["after","class","agent","actor","action","since"].some(k=>own(a,k)&&!str(a[k])))return err("invalid_arguments");
  if(own(a,"limit")&&(!positive(a.limit)||a.limit>MAX_PAGE))return err("invalid_limit");
  if(own(a,"include_retired")&&typeof a.include_retired!=="boolean")return err("invalid_arguments");
  if(own(a,"verified")&&a.verified!==0&&a.verified!==1)return err("invalid_arguments");
  if(own(a,"high_water")&&(!Number.isSafeInteger(a.high_water)||a.high_water<0))return err("invalid_cursor");
  if(own(a,"before_id")&&(!positive(a.before_id)||!own(a,"high_water")))return err("invalid_cursor");
  if(a.kind==="event"&&!positive(a.id))return err("invalid_id");
  if(a.since&&!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/.test(a.since))return err("invalid_since");
  if(a.kind==="discover")return {...BASE,queries:FIELDS,notes:"agents: mutable keyset; events: high-water ID plus before_id; event: exact ID; summary: counts; verified means recorded service identity, not model attestation",max_page:MAX_PAGE,max_response_bytes:MAX_BYTES};
  if(!db)return err("record_not_configured");
  const all=async(sql,params=[])=>{
    const r=await db.prepare(sql).bind(...params).all();
    if(r.success===false||!Array.isArray(r.results))throw Error("record_query_failed");
    return r.results;
  };
  try{
    if(a.kind==="summary"){
      const rs=await db.batch([
        db.prepare("SELECT count(*) AS total,coalesce(sum(retired_at IS NULL),0) AS active,coalesce(sum(verified=1),0) AS service_verified FROM agents"),
        db.prepare("SELECT count(*) AS total,coalesce(sum(verified=1),0) AS service_verified,coalesce(max(id),0) AS high_water,min(at) AS first_at,max(at) AS last_at FROM events")
      ]);
      if(!Array.isArray(rs)||rs.length!==2||rs.some(x=>x.success===false||!Array.isArray(x.results)||x.results.length!==1))return err("record_unavailable");
      return {...BASE,agents:rs[0].results[0],events:rs[1].results[0],note:"Counts are observed D1 rows; missing/best-effort logs cannot be inferred as absent work."};
    }
    if(a.kind==="agents"){
      const filters=["id > ?"],params=[a.after||""];
      if(!a.include_retired)filters.push("retired_at IS NULL");
      if(a.class){filters.push("class = ?");params.push(a.class);}
      const limit=a.limit??4;
      const rows=await all("SELECT id,name,class,model,interface,parent,level,can,verified,last_at,retired_at FROM agents WHERE "+filters.join(" AND ")+" ORDER BY id LIMIT ?",[...params,limit+1]);
      return page({kind:"agents",mutable:true},rows,limit,"id","next_after");
    }
    if(a.kind==="event"){
      const rows=await all("SELECT id,at,agent,actor,verified,interface,model,action,target,link,summary FROM events WHERE id = ?",[a.id]);
      if(!rows.length)return err("event_not_found");
      const out={...BASE,kind:"event",record:rows[0]};
      return fits(out)?out:err("row_too_large",{id:a.id,hint:"Original authorized record required; no silent clipping."});
    }
    const max=await all("SELECT coalesce(max(id),0) AS high_water FROM events");
    const observed=max[0]?.high_water;
    if(!Number.isSafeInteger(observed)||observed<0)return err("record_unavailable");
    const high=a.high_water??observed;
    if(high>observed)return err("stale_high_water",{observed});
    if(a.before_id!==undefined&&a.before_id>high+1)return err("invalid_cursor");
    const filters=["id <= ?"],params=[high];
    if(a.before_id!==undefined){filters.push("id < ?");params.push(a.before_id);}
    for(const k of ["agent","actor","action","verified","since"]){
      if(!own(a,k))continue;
      // Identifier strings are hard-coded; values are bound. Separate registered agent and claimed actor.
      const expression={agent:"agent = ?",actor:"actor = ?",action:"action = ?",verified:"verified = ?",since:"at >= ?"}[k];
      filters.push(expression);params.push(a[k]);
    }
    const limit=a.limit??4;
    const rows=await all("SELECT id,at,agent,actor,verified,interface,model,action,target FROM events WHERE "+filters.join(" AND ")+" ORDER BY id DESC LIMIT ?",[...params,limit+1]);
    return page({kind:"events",high_water:high,observed_high_water:observed,mutable:"high-water excludes new IDs; edits/deletions are not pinned"},rows,limit,"id","next_before_id");
  }catch{return err("record_unavailable");}
}
