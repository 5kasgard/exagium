"""Frozen-model anomaly confirmation; see RULE.md. Run from a checkout of source pin."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import numpy as np

SOURCE = "2c05ccabd6e91be9ae8512f47fa3269ec9aad982"
PINS = {
    "tasks/anomaly.py": "4603697ad63a301551b09357b116b5215038a4c9",
    "tasks/anomaly/card.json": "6dff543bea7532076a9b29da06818187dbb5a887",
    "runner/candidates/majority/train.py": "4608bec865f00335f60e602646ab03a3972f631c",
    "runner/candidates/majority/infer.c": "079f685880828e76e08ac4aadc4cbf8e3e68ca9f",
    "runner/candidates/label-linear/train.py": "517cb55450a8fe1188e5fdd6767229d859ce6414",
    "runner/candidates/label-linear/infer.c": "29f473ffd2b442dbc60bcca7b521e557eca2ac3a",
    "runner/candidates/label-tree/train.py": "c5803c6af21a1c581fb957387aee8917cdcd1e0c",
    "runner/candidates/label-tree/infer.c": "9f59ca0adf020ee128cec25195dc991b5eb433e7",
}
FAMS = ("majority", "label-linear", "label-tree")
N, LENGTH, RATE = 2000, 64, .1
SCALES = (2.0, 1.0, 4.0)
SEEDS = [int.from_bytes(hashlib.sha256(f"exagium/q104/fresh-anomaly/v1/{i}".encode()).digest()[:8], "big") for i in range(24)]

def sha(b):
    return hashlib.sha256(b).hexdigest()

def blob(b):
    return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()

def records(X):
    return b"".join(struct.pack("<I", len(x))+x.tobytes() for x in X)

def decode(b, n):
    a = np.frombuffer(b, dtype=np.uint8)
    assert len(b) == n*5
    a = a.reshape(n,5)
    assert np.all(a[:,:4] == [1,0,0,0]) and np.all(a[:,4] <= 1)
    return a[:,4]

def confusion(y, p):
    return {"correct": int(np.sum(y==p)), "tp": int(np.sum((y==1)&(p==1))),
            "tn": int(np.sum((y==0)&(p==0))), "fp": int(np.sum((y==0)&(p==1))),
            "fn": int(np.sum((y==1)&(p==0)))}

def sign_test(wins, losses):
    n = wins+losses
    return sum(math.comb(n,k) for k in range(wins,n+1))/2**n if n else 1.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    root, train = a.root.resolve(), a.train_dir.resolve()
    assert len(SEEDS)==len(set(SEEDS))==24 and 2027 not in SEEDS
    for p,h in PINS.items():
        assert blob((root/p).read_bytes())==h, p
    card = root/"tasks/anomaly/card.json"
    c = json.loads(card.read_text())
    train_hash = {f:sha((train/f).read_bytes()) for f in ("train.in","train.key")}
    assert all(c["data"][f]==h for f,h in train_hash.items())
    assert c["baselines"]==["majority"] and c["input"]["bytes"]==64
    spec=importlib.util.spec_from_file_location("generator",root/"tasks/anomaly.py")
    g=importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    out={"source":SOURCE,"source_blobs":PINS,"train_hash":train_hash,"n_per_seed":N,
         "seeds":SEEDS,"scale_primary":2.0,"runtime":{"python":platform.python_version(),
         "numpy":np.__version__,"compiler":subprocess.check_output(["cc","--version"],text=True).splitlines()[0],
         "machine":platform.machine()},"weights":{},"rows":[],"summary":{}}
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        for f in FAMS:
            src=root/"runner/candidates"/f
            w=d/(f+".bin"); again=d/(f+".repeat.bin")
            for p in (w, again):
                subprocess.run([sys.executable,"-s","-P",str(src/"train.py"),str(card),
                                str(train/"train.in"),str(train/"train.key"),str(p)],
                               env=env,check=True,stdout=subprocess.DEVNULL)
            assert w.read_bytes()==again.read_bytes(),f
            out["weights"][f]={"sha256":sha(w.read_bytes()),"bytes":w.stat().st_size}
            subprocess.run(["cc","-O2",str(src/"infer.c"),"-o",str(d/f)],check=True)
        for scale in SCALES:
            for i,seed in enumerate(SEEDS):
                X,y=g.generate(seed,N,LENGTH,RATE,scale)
                assert X.shape==(N,LENGTH) and X.dtype==np.uint8 and int(y.sum())==200
                inp=records(X); (d/"windows.in").write_bytes(inp)
                row={"scale":scale,"i":i,"seed":seed,"input_sha256":sha(inp),
                     "labels_sha256":sha(y.tobytes()),"metrics":{}}
                predictions={}
                for f in FAMS:
                    raw=subprocess.check_output([str(d/f),str(d/(f+".bin")),str(d/"windows.in"),str(N)])
                    p=decode(raw,N)
                    predictions[f]=p
                    row["metrics"][f]={**confusion(y,p),"output_sha256":sha(raw)}
                ok=predictions["label-tree"]==y
                row["paired"]={}
                for f in ("majority","label-linear"):
                    other=predictions[f]==y
                    row["paired"][f]={"wins":int(np.sum(ok & ~other)),
                                      "losses":int(np.sum(~ok & other)),
                                      "ties":int(np.sum(ok==other))}
                out["rows"].append(row)
    for scale in SCALES:
        rows=[r for r in out["rows"] if r["scale"]==scale]
        tot={f:{k:sum(r["metrics"][f][k] for r in rows) for k in ("correct","tp","tn","fp","fn")} for f in FAMS}
        contrasts={}
        for b in ("majority","label-linear"):
            ds=[r["metrics"]["label-tree"]["correct"]-r["metrics"][b]["correct"] for r in rows]
            w=sum(x>0 for x in ds); l=sum(x<0 for x in ds)
            contrasts[b]={"delta_correct":sum(ds),"wins":w,"losses":l,"ties":len(ds)-w-l,
                          "sign_p_one_sided":sign_test(w,l) if scale==2.0 and b=="majority" else None}
        out["summary"][str(scale)]={"n":len(rows)*N,"metrics":tot,"tree_contrasts":contrasts}
    m=out["summary"]["2.0"]["tree_contrasts"]["majority"]
    out["primary_gate_pass"]=m["delta_correct"]>0 and m["sign_p_one_sided"]<=.05
    a.out.write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    print(json.dumps({"primary_gate_pass":out["primary_gate_pass"],"summary":out["summary"]},sort_keys=True))
if __name__=="__main__":
    main()
