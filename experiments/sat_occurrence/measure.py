"""Compare pinned WalkSAT and occurrence-indexed WalkSAT, without generating test.
Run: python experiments/sat_occurrence/measure.py --root . --out /tmp/sat-occ
Requires numpy, cc, source tree; no downloads or paid calls.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time

import numpy as np

PIN = "4cee43d41d5934576843598887b9edd2e82d5c83"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def run(*args):
    return subprocess.run([str(a) for a in args], check=True, capture_output=True)

def pack(rows):
    return b"".join(struct.pack("<I", len(r)) + r for r in rows)

def instrument(src, indexed):
    # Instrument only the compared work and state path; use unmodified binaries for timing.
    src = src.replace("static uint64_t rs;", "static uint64_t rs;\nstatic uint64_t visits, flips, trace;")
    src = src.replace("        rs = 0x", "        trace = 14695981039346656037ULL;\n        rs = 0x")
    if indexed:
        src = src.replace("int p = occ[i], d = p / 3, l = L[p];", "visits++; int p = occ[i], d = p / 3, l = L[p];")
    else:
        src = src.replace("int l = L[3 * d + q];", "visits++; int l = L[3 * d + q];")
    assert src.count("visits++;") == 2
    src = src.replace("            a[pick] ^= 1;", """            a[pick] ^= 1;
            flips++;
            trace = (trace ^ (uint64_t)pick) * 1099511628211ULL;
            trace = (trace ^ (uint64_t)unsat) * 1099511628211ULL;
            trace = (trace ^ a[pick]) * 1099511628211ULL;""")
    src = src.replace("        put_rec(stdout, best, n);", """        fprintf(stderr, "%016llx\\n", (unsigned long long)trace);
        put_rec(stdout, best, n);""")
    end = src.rfind("    return 0;")
    src = src[:end] + '    fprintf(stderr, "%llu %llu\\n", (unsigned long long)visits, (unsigned long long)flips);\n' + src[end:]
    return src

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root, out = a.root.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    card = json.loads((root/"tasks/sat/card.json").read_text())
    source = (root/"tasks/build.py").read_text()
    f = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "planted_3sat")
    env = {"np":np}
    exec(compile(ast.Module(body=[f],type_ignores=[]), "<planted_3sat>", "exec"),env)
    datasets = {}
    for split, seed, count in [("train",101,100),("dev",102,200)]:
        rng = np.random.default_rng(seed)
        rows = [env["planted_3sat"](rng,50,210) for _ in range(count)]
        datasets[split] = rows
        for ext,data in [("in",pack(rows)),("key",pack([b""]*count))]:
            assert sha(data) == card["data"][split+"."+ext]
            (out/(split+"."+ext)).write_bytes(data)
    # Explicit non-card stress, including repeats, opposite signs, empty clausesets,
    # literal -128 and unused variables. Budgeted so contradictory instances terminate.
    rng = np.random.default_rng(89231)
    def raw(n, clauses):
        return bytes([n,len(clauses)%256,len(clauses)//256])+bytes(l%256 for clause in clauses for l in clause)
    edge = [raw(1,[]),raw(1,[[1,1,1],[-1,-1,-1]]),raw(1,[[1,-1,1]]),raw(255,[[-128,127,-128]])]
    for _ in range(200):
        n = int(rng.integers(1,31))
        m = int(rng.integers(0,100))
        clauses = rng.integers(1,n+1,(m,3))*rng.choice([-1,1],(m,3))
        edge.append(raw(n,clauses))
    (out/"edge.in").write_bytes(pack(edge))
    (out/"edge.key").write_bytes(pack([b""]*len(edge)))
    datasets["edge"]=edge
    weights = out/"weights.bin"
    run(sys.executable,root/"runner/candidates/sat-walksat/train.py","unused","unused","unused",weights)
    budget = out/"edge-weights.bin"; budget.write_bytes(struct.pack("<II",500,1000))
    paths = {}
    sources = {}
    for name,directory in [("baseline","sat-walksat"),("indexed","sat-walksat-indexed")]:
        src = root/"runner/candidates"/directory/"infer.c"
        ss=src.read_text(); sources[name]=sha(src.read_bytes())
        binary=out/name
        run("cc","-O2","-Wall","-Wextra","-Werror",src,"-o",binary)
        ins=out/(name+"-instrumented.c"); ins.write_text(instrument(ss,name=="indexed"))
        run("cc","-O2",ins,"-o",out/(name+"-instrumented"))
        paths[name]=binary
    results = {"source_commit":PIN,"numpy":np.__version__,"cc":run("cc","--version").stdout.decode().splitlines()[0],"source_sha256":sources,"weights_sha256":sha(weights.read_bytes()),"regions":{}}
    for split in ("train","dev","edge"):
        w=budget if split=="edge" else weights
        count=len(datasets[split])
        inputs=out/(split+".in"); keys=out/(split+".key")
        preds={}; counts={}; traces={}
        for name in paths:
            pred=run(paths[name],w,inputs,count).stdout
            inst=run(out/(name+"-instrumented"),w,inputs,count)
            assert pred==inst.stdout
            preds[name]=pred
            lines=inst.stderr.decode().splitlines()
            counts[name]=list(map(int,lines[-1].split())); traces[name]=lines[:-1]
        assert preds["baseline"]==preds["indexed"]
        assert counts["baseline"][1]==counts["indexed"][1]
        assert traces["baseline"]==traces["indexed"] and len(traces["baseline"])==count
        predfile=out/(split+".out");predfile.write_bytes(preds["indexed"])
        scores=[json.loads(line) for line in run(sys.executable,"-I",root/"tasks/sat/check.py",inputs,keys,predfile).stdout.splitlines()]
        assert len(scores)==count and not any(s["malformed"] for s in scores)
        result={"input_sha256":sha(inputs.read_bytes()),"n":count,"solved":sum(s["score"] for s in scores),"output_sha256":sha(preds["indexed"]),"trajectory_hashes_sha256":sha("\n".join(traces["indexed"]).encode()),"visits":{k:v[0] for k,v in counts.items()},"flips":counts["indexed"][1]}
        if split=="dev":
            timings={name:[] for name in paths}
            for j in range(7):
                for name in (["baseline","indexed"] if j%2==0 else ["indexed","baseline"]):
                    t0=time.perf_counter()
                    assert run(paths[name],w,inputs,count).stdout==preds[name]
                    timings[name].append(time.perf_counter()-t0)
            result["seconds"]=timings
            result["median_seconds"]={k:statistics.median(v) for k,v in timings.items()}
        results["regions"][split]=result
        print(split,result,flush=True)
    for name in paths:
        assert run(paths[name],weights,out/"nonexistent",0).stdout==b""
        for bad in [b"\x00",pack([raw(1,[[0,1,1]])]),pack([raw(1,[[2,1,1]])]),pack([bytes([0,0,0])]),pack([bytes([1,1,0])])]:
            p=out/"bad.in";p.write_bytes(bad)
            q=subprocess.run([paths[name],weights,p,"1"],capture_output=True)
            assert q.returncode != 0
    results["n_zero_and_malformed_rejections"]="pass (both binaries, 5 cases each)"
    (out/"result.json").write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    main()
