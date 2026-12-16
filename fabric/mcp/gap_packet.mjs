// Prepare a reviewable requirement/observation, not an executable request.
// Source references are reporter-supplied until independently checked.
import { diagnoseGap } from "./gap_diagnosis.mjs";
const ID=/^[a-z][a-z0-9_.-]{0,63}$/;
const SHA=/^[a-f0-9]{40}$/;
const TOKEN=/^[A-Za-z0-9][A-Za-z0-9._/+:-]{0,95}$/;
const str=maxLength=>({type:"string",maxLength});
const fail=error=>({error});
export function gapAdapter(hash){
  return {source:"current catalogue; reporter-supplied public evidence address",
    properties:{need:str(64),input_type:str(96),output_contract:str(96),capability_id:str(64),
      error:str(64),evidence_commit:str(40),evidence_path:str(160),checker_id:str(96),search:str(80)},
    required:["need","input_type","output_contract","capability_id","error","evidence_commit","evidence_path"],
    defaults:{checker_id:"",search:""},
    run:async(a,_revision,context)=>{
      if(!ID.test(a.need)||!ID.test(a.capability_id)||!ID.test(a.error)||!TOKEN.test(a.input_type)||
        !TOKEN.test(a.output_contract)||!SHA.test(a.evidence_commit)||
        !a.evidence_path||a.evidence_path.startsWith("/")||a.evidence_path.includes("\\")||
        a.evidence_path.split("/").some(p=>!p||p==="."||p==="..")||
        /[\u0000-\u001f?#]/.test(a.evidence_path)||
        (a.checker_id&&!TOKEN.test(a.checker_id))||/[\u0000-\u001f]/.test(a.search))return fail("invalid_arguments");
      if(!context||!Array.isArray(context.catalogue))return fail("catalogue_context_unavailable");
      const requirement={need:a.need,input_type:a.input_type,output_contract:a.output_contract};
      // Exact identity only. Equivalent behaviour and novelty require evidence.
      const needDigest=await hash(JSON.stringify(requirement));
      const evidence={commit:a.evidence_commit,path:a.evidence_path,capability:a.capability_id,error:a.error};
      const observationDigest=await hash(JSON.stringify({needDigest,evidence}));
      if(!/^[a-f0-9]{64}$/.test(needDigest)||!/^[a-f0-9]{64}$/.test(observationDigest))return fail("digest_unavailable");
      const exact=context.catalogue.find(x=>x.id===a.capability_id);
      const reason=!exact?"not_registered":exact.state==="retired"?"retired":!exact.available?"adapter_missing":undefined;
      const diagnosis=diagnoseGap(a.error,reason);
      const search=a.search.toLowerCase();
      const matches=search?context.catalogue.filter(x=>(x.id+" "+x.title).toLowerCase().includes(search)): [];
      // One existing, specific recovery route tested by the original tree reader.
      // An available alternative still has to be validated on the actual task.
      const suggested=a.capability_id==="repo.tree_query"&&["upstream_tree_incomplete","upstream_response_too_large"].includes(a.error)?"repo.tree":null;
      const alternative=suggested?context.catalogue.find(x=>x.id===suggested):null;
      const next=diagnosis.category==="observation_consistency"?"repair_observation":
        ["request_contract","upstream_http_failure","observation_unavailable"].includes(diagnosis.category)?"inspect_existing_failure":
        alternative?.available?"evaluate_known_fallback":
        exact?.available?"inspect_known_capability_and_alternatives":"search_existing_capabilities_and_prior_art";
      return {packet_version:1,need_id:"sha256:"+needDigest,observation_id:"sha256:"+observationDigest,
        requirement,evidence,evidence_status:"reporter_supplied_not_verified",
        catalogue:{exact:exact?{id:exact.id,state:exact.state,available:exact.available}:null,
          search:a.search,matched:matches.length,ids:matches.slice(0,3).map(x=>x.id),scope:"literal current catalogue only"},
        diagnosis:diagnosis.category,next,
        ...(alternative?{fallback:{id:alternative.id,available:alternative.available,compatibility:"requires test"}}:{}),
        checker:a.checker_id?{id:a.checker_id,status:"reporter_supplied_not_verified"}:{status:"not_supplied"},
        disposition:"observation_only",novelty:"not_assessed",pipeline:["P40","P13","P20"],
        execution_authorized:false,build_authorized:false};
    }};
}
