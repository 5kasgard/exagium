import {readFileSync} from "node:fs";
import {probe,PLAN} from "./representation_probe.mjs";
if(process.argv.length!==3)throw Error("Usage: node fabric/mcp/run_representation_probe.mjs <host-read-queue.json>");
console.log(JSON.stringify({plan:PLAN,result:probe(JSON.parse(readFileSync(process.argv[2],"utf8")))},null,2));
