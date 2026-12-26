// Fixed, public repository read surface. No arbitrary URLs, credentials, shell, writes,
// signed downloads or private service access. All fetched content is untrusted data.
const ROOT="https://api.github.com/repos/5kasgard/exagium";
const SHA=/^[a-f0-9]{40}$/;
const HEADERS={"User-Agent":"forge-connector",Accept:"application/vnd.github+json"};
// Proposed pilot bound, not a provider guarantee: 4 MiB JSON (covers ~3 MiB of base64
// blob bytes). Larger records require a separately governed bulk reader. See docs.
const MAX_RESPONSE=4*1024*1024;
const str=n=>({type:"string",maxLength:n});
const integer=(min,max)=>({type:"integer",minimum:min,maximum:max});
const choice=(...values)=>({type:"string",maxLength:64,enum:values});
const sha=v=>{if(typeof v!=="string"||!SHA.test(v))throw Error("invalid_object_id");return v;};
const num=v=>{if(!Number.isSafeInteger(v)||v<1)throw Error("invalid_numeric_id");return String(v);};
const sourceError=(error,extra={})=>({error,...extra});
function refPath(ref) {
  if(typeof ref!=="string"||ref.length>240||!/^(heads|tags|pull)\//.test(ref)||ref.includes("..")||ref.includes("@{")||/[\u0000-\u0020\u007f~^:?*\[\\]/.test(ref))throw Error("invalid_ref");
  const parts=ref.split("/");
  if(parts.some(p=>!p||p.startsWith(".")||p.endsWith(".")||p.endsWith(".lock")))throw Error("invalid_ref");
  if(parts[0]==="pull"&&!/^pull\/[1-9][0-9]*\/(head|merge)$/.test(ref))throw Error("invalid_pull_ref");
  return parts.map(encodeURIComponent).join("/");
}
async function boundedText(r) {
  if(Number(r.headers.get("content-length")||0)>MAX_RESPONSE){await r.body?.cancel();throw Error("upstream_response_too_large");}
  if(!r.body)throw Error("upstream_body_missing");
  const reader=r.body.getReader(), decoder=new TextDecoder("utf-8",{fatal:true});
  let bytes=0, out="";
  try {
    for(;;){const {done,value}=await reader.read();if(done)break;
      bytes+=value.byteLength;
      if(bytes>MAX_RESPONSE){await reader.cancel();throw Error("upstream_response_too_large");}
      out+=decoder.decode(value,{stream:true});
    }
    return out+decoder.decode();
  }finally{reader.releaseLock();}
}
async function digest(raw) {
  const bytes=new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(raw)));
  return Array.from(bytes,v=>v.toString(16).padStart(2,"0")).join("");
}
function decodeBlob(content,offset,count,encoding) {
  // Decode only the aligned base64 substring for the requested byte range.
  const start=Math.floor(offset/3)*4, end=Math.ceil((offset+count)/3)*4;
  const aligned=atob(content.slice(start,end)), skip=offset%3;
  const raw=aligned.slice(skip,skip+count);
  if(raw.length!==count)throw Error("blob_length_mismatch");
  if(encoding==="base64")return {encoding,content:btoa(raw)};
  try {
    const text=new TextDecoder("utf-8",{fatal:true}).decode(Uint8Array.from(raw,c=>c.charCodeAt(0)));
    if(text.includes("\u0000"))throw Error("binary");
    return {encoding:"utf8",content:text};
  }catch{return {encoding:"base64",content:btoa(raw),note:"Not a complete UTF-8 slice; base64 preserves exact bytes."};}
}
const collectionKinds=["branches","tags","pulls","issues","workflows","runs","artifacts","jobs","issue_comments","pr_reviews","timeline","check_runs"];
const detailKinds=["pull","issue","workflow","run","job","artifact","issue_comment","check_run","review_comment"];
const pageSpec={page:integer(1,1000000),limit:integer(1,8)};
const offsetSpec={offset:integer(0,1000000000),limit:integer(1,8)};
const idSpec=integer(1,Number.MAX_SAFE_INTEGER);
const short=(x,n=90)=>typeof x==="string"?Array.from(x).slice(0,n).join(""):null;
function projection(x) {
  return {id:x.id??x.number??null,number:x.number??null,name:short(x.name??x.title??x.event),
    sha:x.commit?.sha??x.head_sha??x.head?.sha??x.sha??null,state:x.state??x.status??null,
    conclusion:x.conclusion??null,at:x.updated_at??x.created_at??x.started_at??null};
}
export function repositoryAdapters(fetcher=(...a)=>fetch(...a), read=boundedText, hash=digest, decode=decodeBlob) {
  async function request(path,immutable=false) {
    // Only internal path constructors reach this function. Do not add caller-selected
    // origins, headers or endpoint strings. Reject redirects (including signed URLs).
    const r=await fetcher(ROOT+path,{headers:HEADERS,redirect:"error",cf:{cacheTtl:immutable?3600:300}});
    if(!r.ok)return {error:"github_http_"+r.status};
    try {const raw=await read(r);return {raw,value:JSON.parse(raw)};}
    catch(e){return {error:e.message==="upstream_response_too_large"?"upstream_response_too_large":"upstream_invalid_response"};}
  }
  const adapter=(source,properties,required,defaults,run,pin=null)=>({source,properties,required,defaults,run,pin});
  const fixed=arg=>async input=>sha(input[arg]);
  const object=async (kind,s)=>request("/git/"+kind+"/"+sha(s),true);
  function collection(a) {
    switch(a.kind){
      case "branches":case "tags":return ["/"+a.kind,null];
      case "pulls":case "issues":return ["/"+a.kind+"?state=all",null];
      case "workflows":return ["/actions/workflows","workflows"];
      case "runs":return ["/actions/runs","workflow_runs"];
      case "artifacts":return ["/actions/artifacts","artifacts"];
      case "jobs":return ["/actions/runs/"+num(a.id)+"/jobs?filter=all","jobs"];
      case "issue_comments":return ["/issues/"+num(a.id)+"/comments",null];
      case "pr_reviews":return ["/pulls/"+num(a.id)+"/reviews",null];
      case "timeline":return ["/issues/"+num(a.id)+"/timeline",null];
      case "check_runs":return ["/commits/"+sha(a.sha)+"/check-runs","check_runs"];
      default:throw Error("unknown_collection");
    }
  }
  function detail(a) {
    const id=num(a.id);
    switch(a.kind){
      case "pull":return "/pulls/"+id;
      case "issue":return "/issues/"+id;
      case "workflow":return "/actions/workflows/"+id;
      case "run":return "/actions/runs/"+id;
      case "job":return "/actions/jobs/"+id;
      case "artifact":return "/actions/artifacts/"+id;
      case "issue_comment":return "/issues/comments/"+id;
      case "check_run":return "/check-runs/"+id;
      case "review_comment":return "/pulls/comments/"+id;
      default:throw Error("unknown_record");
    }
  }
  return Object.freeze({
    repo_resolve:adapter("GitHub:refs",{ref:str(240)},["ref"],{},async ({ref})=>{
      const r=await request("/git/ref/"+refPath(ref));
      if(r.error)return sourceError(r.error);
      const v=r.value;
      if(v.ref!=="refs/"+ref||!SHA.test(v.object?.sha||"")||!["commit","tag","tree","blob"].includes(v.object?.type))return sourceError("invalid_ref_response");
      return {ref:v.ref,sha:v.object.sha,type:v.object.type,mutable_ref:true};
    }),
    repo_commit:adapter("GitHub:git/commits",{sha:str(40),...offsetSpec},["sha"],{offset:0,limit:4},async a=>{
      const r=await object("commits",a.sha);if(r.error)return sourceError(r.error);
      const v=r.value;
      if(v.sha!==a.sha||!SHA.test(v.tree?.sha||"")||!Array.isArray(v.parents)||v.parents.some(p=>!SHA.test(p.sha||"")))return sourceError("invalid_commit_response");
      return {sha:v.sha,tree:v.tree.sha,parents:v.parents.slice(a.offset,a.offset+a.limit).map(p=>p.sha),parent_count:v.parents.length,
        next_offset:a.offset+a.limit<v.parents.length?a.offset+a.limit:null,at:v.committer?.date??null,message_excerpt:short(v.message,160)};
    },fixed("sha")),
    repo_tag:adapter("GitHub:git/tags",{sha:str(40)},["sha"],{},async a=>{
      const r=await object("tags",a.sha);if(r.error)return sourceError(r.error);
      const v=r.value;
      if(v.sha!==a.sha||!SHA.test(v.object?.sha||"")||!["commit","tag","tree","blob"].includes(v.object.type))return sourceError("invalid_tag_response");
      return {sha:v.sha,tag:v.tag,target:v.object.sha,type:v.object.type,message_excerpt:short(v.message,160)};
    },fixed("sha")),
    repo_tree:adapter("GitHub:git/trees",{sha:str(40),...offsetSpec},["sha"],{offset:0,limit:4},async a=>{
      const r=await object("trees",a.sha);if(r.error)return sourceError(r.error);
      const v=r.value;
      if(v.sha!==a.sha||!Array.isArray(v.tree))return sourceError("invalid_tree_response");
      if(v.truncated!==false)return sourceError("upstream_tree_incomplete",{received:v.tree.length});
      const entries=v.tree.slice(a.offset,a.offset+a.limit).map(e=>({path:e.path,mode:e.mode,type:e.type,sha:e.sha,size:e.size??null}));
      return {sha:v.sha,total:v.tree.length,entries,next_offset:a.offset+a.limit<v.tree.length?a.offset+a.limit:null};
    },fixed("sha")),
    repo_blob:adapter("GitHub:git/blobs",{sha:str(40),offset:integer(0,1000000000),count:integer(1,512),encoding:choice("utf8","base64")},["sha"],{offset:0,count:256,encoding:"utf8"},async a=>{
      const r=await object("blobs",a.sha);if(r.error)return sourceError(r.error);
      const v=r.value;
      if(v.sha!==a.sha||v.encoding!=="base64"||!Number.isSafeInteger(v.size)||v.size<0||typeof v.content!=="string")return sourceError("invalid_blob_response");
      if(a.offset>v.size)return sourceError("offset_out_of_range",{size:v.size});
      const count=Math.min(a.count,v.size-a.offset), clean=v.content.replace(/\s/g,"");
      if(clean.length!==Math.ceil(v.size/3)*4)return sourceError("invalid_blob_length");
      return {sha:v.sha,size:v.size,offset:a.offset,bytes:count,...decode(clean,a.offset,count,a.encoding),next_offset:a.offset+count<v.size?a.offset+count:null};
    },fixed("sha")),
    repo_records:adapter("GitHub:public metadata collections",{kind:choice(...collectionKinds),id:idSpec,sha:str(40),...pageSpec},["kind"],{page:1,limit:3},async a=>{
      const [path,key]=collection(a),r=await request(path+(path.includes("?")?"&":"?")+"per_page="+a.limit+"&page="+a.page);
      if(r.error)return sourceError(r.error);
      const rows=key?r.value[key]:r.value;
      if(!Array.isArray(rows))return sourceError("invalid_collection_response");
      return {kind:a.kind,page:a.page,entries:rows.map(projection),total_reported:r.value.total_count??null,next_page:rows.length===a.limit?a.page+1:null,summary_only:true,mutable_pagination:true};
    }),
    // Filter a complete immutable recursive tree at source. Never claim completeness
    // when GitHub truncates or the bounded upstream reader refuses the response.
    repo_tree_query:adapter("GitHub:git/trees recursive",{sha:str(40),prefix:str(240),contains:str(120),suffix:str(80),type:choice("any","blob","tree","commit"),...offsetSpec,mode:choice("summary","entries")},["sha"],{prefix:"",contains:"",suffix:"",type:"any",offset:0,limit:3,mode:"summary"},async a=>{
      const r=await request("/git/trees/"+sha(a.sha)+"?recursive=1",true);
      if(r.error)return sourceError(r.error,{complete:false,fallback:"repo.tree (walk individual trees)"});
      const v=r.value;
      if(v.sha!==a.sha||!Array.isArray(v.tree))return sourceError("invalid_tree_response",{complete:false});
      if(v.truncated!==false)return sourceError("upstream_tree_incomplete",{complete:false,received:v.tree.length,fallback:"repo.tree (walk individual trees)"});
      const counts={blob:0,tree:0,commit:0,other:0},matched=[];
      let blobBytes=0,unknownSizes=0;
      const prefix=a.prefix.replace(/\/$/,"");
      for(const e of v.tree){
        if(typeof e.path!=="string"||!SHA.test(e.sha||""))return sourceError("invalid_tree_entry",{complete:false});
        if((prefix&&e.path!==prefix&&!e.path.startsWith(prefix+"/"))||!e.path.includes(a.contains)||!e.path.endsWith(a.suffix)||(a.type!=="any"&&e.type!==a.type))continue;
        counts[Object.hasOwn(counts,e.type)?e.type:"other"]++;
        if(e.type==="blob"){
          if(Number.isSafeInteger(e.size)&&e.size>=0)blobBytes+=e.size;else unknownSizes++;
        }
        matched.push(e);
      }
      const entries=a.mode==="entries"?matched.slice(a.offset,a.offset+a.limit).map(e=>({path:e.path,sha:e.sha,type:e.type,mode:e.mode,size:e.size??null})):undefined;
      return {sha:v.sha,complete:true,scope:"one recursive Git tree; not history or other refs",scanned:v.tree.length,matched:matched.length,counts,blob_bytes:blobBytes,unknown_blob_sizes:unknownSizes,
        ...(entries?{offset:a.offset,entries,next_offset:a.offset+a.limit<matched.length?a.offset+a.limit:null}:{})};
    },fixed("sha")),
    // Digest the sorted visible ref identities; a changed observed inventory
    // cannot silently be continued. Hidden/deleted refs are not covered.
    repo_ref_inventory:adapter("GitHub:git/matching-refs",{namespace:choice("heads","tags","pull"),contains:str(120),mode:choice("summary","entries"),...offsetSpec,expected_digest:str(64)},["namespace"],{contains:"",mode:"summary",offset:0,limit:3},async a=>{
      if(a.offset>0&&!/^[a-f0-9]{64}$/.test(a.expected_digest||""))return sourceError("digest_required");
      const r=await request("/git/matching-refs/"+a.namespace);
      if(r.error)return sourceError(r.error,{complete:false});
      if(!Array.isArray(r.value)||r.value.some(x=>typeof x.ref!=="string"||!x.ref.startsWith("refs/"+a.namespace+"/")||!SHA.test(x.object?.sha||"")))return sourceError("invalid_ref_inventory",{complete:false});
      const rows=r.value.map(x=>({ref:x.ref,sha:x.object.sha,type:x.object.type})).sort((x,y)=>x.ref<y.ref?-1:x.ref>y.ref?1:0);
      if(new Set(rows.map(x=>x.ref)).size!==rows.length)return sourceError("duplicate_ref",{complete:false});
      const observed=await hash(JSON.stringify(rows));
      if(a.expected_digest!==undefined&&a.expected_digest!==observed)return sourceError("stale_inventory",{digest:observed});
      const matched=rows.filter(x=>x.ref.includes(a.contains)),types={};
      for(const row of matched){const t=["commit","tag","tree","blob"].includes(row.type)?row.type:"other";types[t]=(types[t]||0)+1;}
      const entries=a.mode==="entries"?matched.slice(a.offset,a.offset+a.limit):undefined;
      return {namespace:a.namespace,digest:observed,visible_returned:rows.length,matched:matched.length,types,coverage:"observed API response; not hidden/deleted refs or atomic across namespaces",
        ...(entries?{offset:a.offset,entries,next_offset:a.offset+a.limit<matched.length?a.offset+a.limit:null}:{})};
    }),
    // RFC 6901 JSON Pointer navigation of own fields in a public response.
    // Containers return bounded child-key/type pages, not entire records.
    repo_record_field:adapter("GitHub:public metadata detail",{kind:choice(...detailKinds),id:idSpec,pointer:str(240),expected_digest:str(64),...offsetSpec},["kind","id"],{pointer:"",offset:0,limit:4},async a=>{
      if(a.offset>0&&!/^[a-f0-9]{64}$/.test(a.expected_digest||""))return sourceError("digest_required");
      if(a.pointer!==""&&(!a.pointer.startsWith("/")||/~(?![01])/.test(a.pointer)))return sourceError("invalid_pointer");
      const r=await request(detail(a));if(r.error)return sourceError(r.error);
      const observed=await hash(r.raw);
      if(a.expected_digest!==undefined&&a.expected_digest!==observed)return sourceError("stale_record",{digest:observed});
      let value=r.value;
      for(const p of a.pointer===""?[]:a.pointer.slice(1).split("/").map(x=>x.replace(/~1/g,"/").replace(/~0/g,"~"))){
        if(value===null||typeof value!=="object"||!Object.hasOwn(value,p)||(Array.isArray(value)&&(!/^(0|[1-9][0-9]*)$/.test(p)||Number(p)>=value.length)))return sourceError("field_not_found",{digest:observed,pointer:a.pointer});
        value=value[p];
      }
      const type=value===null?"null":Array.isArray(value)?"array":typeof value;
      const base={kind:a.kind,id:a.id,digest:observed,pointer:a.pointer,type};
      if(type==="array"||type==="object"){
        const keys=type==="array"?null:Object.keys(value).sort();
        const total=keys?keys.length:value.length;
        const children=Array.from({length:Math.max(0,Math.min(a.limit,total-a.offset))},(_,i)=>{
          const k=keys?keys[a.offset+i]:String(a.offset+i),v=value[k];
          return {key:k,type:v===null?"null":Array.isArray(v)?"array":typeof v};
        });
        return {...base,total,offset:a.offset,children,next_offset:a.offset+a.limit<total?a.offset+a.limit:null};
      }
      if(typeof value==="string"&&value.length>400)return {...base,length:value.length,value_omitted:true,fallback:"repo.record with digest-checked chunks"};
      return {...base,value};
    }),
    repo_record:adapter("GitHub:public metadata detail",{kind:choice(...detailKinds),id:idSpec,offset:integer(0,1000000000),count:integer(1,400),expected_digest:str(64)},["kind","id"],{offset:0,count:200},async a=>{
      if(a.offset>0&&!/^[a-f0-9]{64}$/.test(a.expected_digest||""))return sourceError("digest_required");
      const r=await request(detail(a));if(r.error)return sourceError(r.error);
      const revision=await hash(r.raw);
      if(a.expected_digest!==undefined&&a.expected_digest!==revision)return sourceError("stale_record",{digest:revision});
      if(a.offset>r.raw.length)return sourceError("offset_out_of_range",{length:r.raw.length});
      const end=Math.min(a.offset+a.count,r.raw.length);
      return {kind:a.kind,id:a.id,digest:revision,offset:a.offset,length:r.raw.length,offset_unit:"utf16_code_units",content:r.raw.slice(a.offset,end),next_offset:end<r.raw.length?end:null};
    })
  });
}
