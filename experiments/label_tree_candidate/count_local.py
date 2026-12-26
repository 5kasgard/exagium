"""Q104 exploratory same-host Cachegrind counts; NOT the guarded production runner.
Use measure.py's built train/dev candidate binaries/weights/answers. No test data.
Usage: python count_local.py --measure DIR --valgrind /path/to/valgrind
Optionally --valgrind-lib /path/to/verified/tool-directory for a standalone install.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

# counter/count.py REFERENCE at source pin dffb80ec3031d8b65ab4b863931d736a1298dd84
CACHE=["--I1=32768,8,64","--D1=49152,12,64","--LL=8388608,16,64"]

def sha(b): return hashlib.sha256(b).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--measure",type=Path,required=True)
    p.add_argument("--valgrind",type=Path,required=True)
    p.add_argument("--valgrind-lib",type=Path);a=p.parse_args()
    root=a.measure.resolve()
    exe=a.valgrind.resolve()
    env={"PATH":"/usr/local/bin:/usr/bin:/bin","LC_ALL":"C","LANG":"C","TZ":"UTC",
         "HOME":"/tmp","TMPDIR":"/tmp","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    if a.valgrind_lib: env["VALGRIND_LIB"]=str(a.valgrind_lib.resolve())
    report=json.loads((root/"result.json").read_text())
    out={"valgrind":subprocess.check_output([exe,"--version"],env=env,text=True).strip(),
         "executable_sha256":sha(exe.read_bytes()),"cache":CACHE,"source_commit":report["source_commit"],"tasks":{}}
    for task,t in report["tasks"].items():
        rows={}
        for c,e in t["candidates"].items():
            count=[]
            b=root/c; w=root/task/(c+".bin"); data=root/task/"dev.in"
            assert sha(w.read_bytes())==e["weights_sha256"] and sha(data.read_bytes())==t["hashes"]["dev.in"]
            for N in (0,t["dev"]):
                values=[]
                for r in range(2):
                    with tempfile.TemporaryDirectory() as tmp:
                        cg=Path(tmp)/"cg"
                        cmd=[exe,"--command-line-only=yes","--tool=cachegrind","--cache-sim=yes","--trace-children=yes",
                             *CACHE,"--cachegrind-out-file="+str(cg),"--",b,w,data,str(N)]
                        v=subprocess.run([str(x) for x in cmd],capture_output=True,check=True,env=env)
                        assert sha(v.stdout)==(e["pred_sha256"] if N else sha(b""))
                        lines=cg.read_text().splitlines()
                        ev=next(x.split()[1:] for x in lines if x.startswith("events:"))
                        val=next(list(map(int,x.split()[1:])) for x in lines if x.startswith("summary:"))
                        assert len(ev)==len(val) and "Ir" in ev
                        values.append(dict(zip(ev,val)))
                assert values[0]["Ir"]==values[1]["Ir"],(task,c,N,values)
                count.append(values)
            ir0,irN=[x[0]["Ir"] for x in count]
            rows[c]={"ir0":ir0,"irN":irN,"ir_per_item":(irN-ir0)/t["dev"],"reps":[x for x in count],
                     "dev_accuracy":e["accuracy"]}
        tree=rows["label-tree"]
        blockers=[c for c,r in rows.items() if c!="label-tree" and r["dev_accuracy"]>=tree["dev_accuracy"] and r["ir_per_item"]<=tree["ir_per_item"]]
        out["tasks"][task]={"candidates":rows,"dominated_by":blockers,"local_pareto":not blockers}
        print(task,{c:(round(r["dev_accuracy"],5),round(r["ir_per_item"],2)) for c,r in rows.items()},blockers,flush=True)
        (root/"local_counts.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__": main()
