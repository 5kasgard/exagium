import { diagnoseGap } from "./gap_diagnosis.mjs";
// Read-only capability gateway pilot (P21/P36/P40). No arbitrary dispatch.
function byteCount(s) {let n=0;for(const c of s){const k=c.codePointAt(0);n+=k<128?1:k<2048?2:k<65536?3:4;}return n;}
export function readGateway(load, adapters) {
  const plain = x => x !== null && typeof x === "object" && !Array.isArray(x);
  const own = (x,k) => Object.prototype.hasOwnProperty.call(x,k);
  const idOK = x => typeof x==="string" && /^[a-z][a-z0-9_.-]{0,63}$/.test(x);
  const fail = (error,extra={}) => ({error,...extra,diagnosis:diagnoseGap(error,extra.reason)});
  // 2048 bytes is the existing graph_q/shift_brief decision-response budget; this pilot
  // uses it as a hypothesis, not a measured MCP limit. No silent truncation.
  const bounded = v => byteCount(JSON.stringify(v))<=2048?v:fail("response_too_large",{bytes:byteCount(JSON.stringify(v)),hint:"Narrow the query or reduce limit."});
  const fields = (obj, allowed) => plain(obj) && Object.keys(obj).every(k=>allowed.includes(k));
  const validate = (a, spec) => {
    if (!fields(a,Object.keys(spec))) return false;
    for (const [k,v] of Object.entries(a)) {
      const s=spec[k];
      if (s.type==="string" && (typeof v!=="string" || v.length>s.maxLength)) return false;
      if (s.type==="integer" && (!Number.isInteger(v)||v<s.minimum||v>s.maximum)) return false;
      if (s.enum && !s.enum.includes(v)) return false;
    }
    return true;
  };
  const snapshot = async () => {
    const s=await load();
    if(!plain(s)||typeof s.revision!=="string"||!s.revision||!plain(s.manifest)||s.manifest.version!==1||!Array.isArray(s.manifest.entries)) throw Error("invalid catalog");
    const map=new Map();
    for(const e of s.manifest.entries) {
      if(!fields(e,["id","adapter","title","state","fixed"])||!idOK(e.id)||!idOK(e.adapter)||typeof e.title!=="string"||e.title.length>160||!["active","retired"].includes(e.state)||!plain(e.fixed)||map.has(e.id)) throw Error("invalid catalog entry");
      const a=own(adapters,e.adapter)?adapters[e.adapter]:null;
      if(a&&!validate(e.fixed,a.properties)) throw Error("invalid fixed arguments");
      map.set(e.id,{...e,available:e.state==="active"&&!!a,adapterInfo:a});
    }
    return {revision:s.revision,map};
  };
  const short = e => ({id:e.id,title:e.title,state:e.state,available:e.available});
  const guard = async fn => {try{return bounded(await fn());}catch{return fail("catalog_or_adapter_unavailable");}};
  return {
    discover: (args={}) => guard(async()=>{
      if(!fields(args,["text","offset","limit","revision"])||("text" in args&&(typeof args.text!=="string"||args.text.length>160))||("offset" in args&&(!Number.isSafeInteger(args.offset)||args.offset<0))||("limit" in args&&(!Number.isInteger(args.limit)||args.limit<1||args.limit>10)))return fail("invalid_arguments");
      const {revision,map}=await snapshot();
      if((args.offset||0)>0&&!args.revision)return fail("revision_required");
      if(args.revision!==undefined&&args.revision!==revision)return fail("stale_catalog",{revision});
      const q=(args.text||"").toLowerCase(),offset=args.offset||0,limit=args.limit||4;
      const rows=[...map.values()].filter(e=>(e.id+" "+e.title).toLowerCase().includes(q)).sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0);
      return {revision,entries:rows.slice(offset,offset+limit).map(short),total:rows.length,next_offset:offset+limit<rows.length?offset+limit:null,
        ...(rows.length===0?{search_scope:"literal catalogue ID/title match only",diagnosis:diagnoseGap("unknown_capability","not_registered")}:{})};
    }),
    describe: (args={}) => guard(async()=>{
      if(!fields(args,["id","revision"])||!idOK(args.id))return fail("invalid_arguments");
      const {revision,map}=await snapshot();
      if(args.revision!==undefined&&args.revision!==revision)return fail("stale_catalog",{revision});
      const e=map.get(args.id);if(!e)return fail("unknown_capability",{revision});
      return {revision,...short(e),contract:{effect:"read_only",adapter:e.adapter,properties:e.adapterInfo?.properties||null,required:e.adapterInfo?.required||[],fixed:e.fixed,source:e.adapterInfo?.source||null,data_revision:e.adapterInfo?.pin?"source Git object or observed commit; query may require same revision":"not pinned"}};
    }),
    query: (args={}) => guard(async()=>{
      if(!fields(args,["id","revision","arguments","expected_data_revision"])||!idOK(args.id)||typeof args.revision!=="string"||!plain(args.arguments)||("expected_data_revision" in args&&(typeof args.expected_data_revision!=="string"||!args.expected_data_revision)))return fail("invalid_arguments");
      const {revision,map}=await snapshot();
      if(args.revision!==revision)return fail("stale_catalog",{revision});
      const e=map.get(args.id);
      if(!e||!e.available)return fail("unavailable_capability",{revision,reason:!e?"not_registered":e.state==="retired"?"retired":"adapter_missing"});
      const a=e.adapterInfo;
      if(!validate(args.arguments,a.properties)||Object.keys(args.arguments).some(k=>own(e.fixed,k)))return fail("invalid_or_fixed_arguments");
      const input={...a.defaults,...args.arguments,...e.fixed};
      if(!validate(input,a.properties)||a.required.some(k=>!own(input,k)))return fail("invalid_arguments");
      const dataRevision=a.pin?await a.pin(input):null;
      if(a.pin&&(typeof dataRevision!=="string"||!dataRevision))return fail("source_revision_unavailable");
      if(args.expected_data_revision!==undefined&&args.expected_data_revision!==dataRevision)return fail("stale_data",{revision,data_revision:dataRevision});
      // Provide only compact catalogue metadata to adapters, never caller-selected authority.
      const result=await a.run(input,dataRevision,{catalogue:[...map.values()].map(short)});
      // A returned error is an adapter-reported observation, not a verified diagnosis.
      const reported=plain(result)&&own(result,"error")&&typeof result.error==="string";
      return {revision,id:e.id,source:a.source,data_revision:dataRevision,result,
        ...(reported?{diagnosis:diagnoseGap(result.error)}:{})};
    })
  };
}
export function connectorAdapters(tools, resolveRef) {
  // The catalog cannot install adapters, change argument rules, add secrets, invoke
  // a shell, or grant authority. New execution mechanisms require reviewed code.
  const str=(maxLength)=>({type:"string",maxLength});
  const lim={type:"integer",minimum:1,maximum:10}; // proposed pilot bound, not an MCP protocol limit
  const make=(name,source,properties,defaults={},required=[])=>({
    source,properties,defaults,required,
    pin:resolveRef?()=>resolveRef(source.split(":")[0]):null,
    run:(args,revision)=>tools[name].run(args,revision||undefined)
  });
  return Object.freeze({
    queue_search:make("queue_search","pilot/lgn-20261115:audit/2026-11-17/queue.json",{text:str(160),status:str(64),limit:lim},{limit:3}),
    queue_item:make("queue_item_brief","pilot/lgn-20261115:audit/2026-11-17/queue.json",{item_id:str(64)},{},["item_id"]),
    findings:make("findings","pilot/lgn-20261115:audit/findings/register.jsonl",{status:str(64),series:str(64),limit:lim},{limit:3}),
    latest_results:make("latest_results","router-runs:commit log",{lane:{...str(32),enum:["","experiment","kaggle","modal"]},limit:lim},{limit:3})
  });
}
