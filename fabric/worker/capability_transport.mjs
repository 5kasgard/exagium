import { gapAdapter } from "../mcp/gap_packet.mjs";
import { repositoryAdapters } from "./repository_read.mjs";
// Fixed public sources only. Ref cache is an observation cache, not a freshness guarantee.
import { readGateway, connectorAdapters } from "../mcp/capability_gateway.mjs";

export const CONTRACT_VERSION = "read-gateway-v6";
const REPO = "5kasgard/exagium";
const REFS = new Set(["main","pilot/lgn-20261115","router-runs"]);
const SHA = /^[a-f0-9]{40}$/;
const HEADERS = {"User-Agent":"forge-connector",Accept:"application/vnd.github+json"};

export function buildTransport(tools, fetcher = (...a)=>fetch(...a), hash = async (raw)=>{
  const bytes=new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(raw)));
  return Array.from(bytes,x=>x.toString(16).padStart(2,"0")).join("");
}) {
  async function resolveRef(ref) {
    if(!REFS.has(ref))throw Error("unapproved source ref");
    const r=await fetcher(`https://api.github.com/repos/${REPO}/git/ref/heads/${ref}`,{headers:HEADERS,cf:{cacheTtl:300}});
    if(!r.ok)throw Error("source revision unavailable");
    const j=await r.json();
    if(j.ref!==`refs/heads/${ref}`||j.object?.type!=="commit"||!SHA.test(j.object?.sha||""))throw Error("invalid source revision");
    return j.object.sha;
  }
  async function load() {
    const sha=await resolveRef("main");
    const r=await fetcher(`https://raw.githubusercontent.com/${REPO}/${sha}/fabric/mcp/capabilities.v1.json`,{cf:{cacheTtl:300}});
    if(!r.ok)throw Error("catalog unavailable");
    const raw=await r.text();
    const digest=await hash(raw);
    if(!/^[a-f0-9]{64}$/.test(digest))throw Error("invalid digest");
    return {revision:`${CONTRACT_VERSION}:${sha}:${digest}`,manifest:JSON.parse(raw)};
  }
  return readGateway(load,{...connectorAdapters(tools,resolveRef),...repositoryAdapters(fetcher),gap_prepare:gapAdapter(hash)});
}
const str={type:"string"};
const props=(p,required=[])=>({type:"object",properties:p,required,additionalProperties:false});
export function gatewayTools(tools) {
  const gate=buildTransport(tools);
  return {
    capability_discover:{description:"Discover bounded pages of versioned read capabilities; use revision to continue a page.",schema:props({text:{...str,maxLength:160},offset:{type:"integer",minimum:0},limit:{type:"integer",minimum:1,maximum:10},revision:str}),run:gate.discover},
    capability_describe:{description:"Describe a discovered read capability, argument contract and evidence source.",schema:props({id:str,revision:str},["id"]),run:gate.describe},
    capability_query:{description:"Query an approved capability at a catalog revision. Return observed source revision when available. Supply expected_data_revision to reject changed source state.",schema:props({id:str,revision:str,arguments:{type:"object"},expected_data_revision:str},["id","revision","arguments"]),run:gate.query}
  };
}
