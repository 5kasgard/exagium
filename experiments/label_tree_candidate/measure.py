"""Q104 direct local dev-only port check, using pinned task-card train/dev bytes.
Formal test data is neither loaded nor generated. Requires pinned source files in
--cache (only adult.data and tinyshakespeare.txt); optdigits.tra is in the repo.
No official instruction ranking here; runner/run.py does that separately.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time

import numpy as np

SOURCE = "dffb80ec3031d8b65ab4b863931d736a1298dd84"
THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
TASKS = ("optdigits","text","adult","anomaly")

def sha(b): return hashlib.sha256(b).hexdigest()

def pack(rows): return b"".join(struct.pack("<I",len(r))+bytes(r) for r in rows)

def unpack(b):
    out=[]; i=0
    while i<len(b):
        if len(b)-i<4: raise ValueError("truncated header")
        n=struct.unpack_from("<I",b,i)[0]; i+=4
        if n>len(b)-i: raise ValueError("truncated record")
        out.append(b[i:i+n]); i+=n
    return out

def check_source(path, expected):
    b=path.read_bytes()
    assert sha(b)==expected, (str(path),sha(b))
    return b

def anomaly_prefix():
    # tasks/anomaly.py generate, fixed n=8000 required by stream ordering,
    # but allocate windows/label arrays for the first 6000 rows only.
    # Discard random draws for future rows to keep the original stream.
    rng=np.random.default_rng(2027); n=8000; keep=6000; length=64; t=np.arange(length)
    def prefix_uniform(lo,hi):
        x=rng.uniform(lo,hi,size=keep); rng.uniform(lo,hi,size=n-keep); return x
    period=prefix_uniform(8.,24.); phase=prefix_uniform(0.,2.*np.pi); amp=prefix_uniform(.5,2.)
    sd=.3
    X=amp[:,None]*np.sin(2.*np.pi*t[None,:]/period[:,None]+phase[:,None])
    X+=rng.normal(scale=sd,size=X.shape); rng.normal(scale=sd,size=(n-keep,length))
    y=np.zeros(keep,dtype=np.uint8)
    for i in rng.choice(n,size=800,replace=False):
        pos=int(rng.integers(0,length)); kind=int(rng.integers(0,3))
        if kind==0:
            v=rng.choice([-1.,1.])*4.*sd*2.
            if i<keep: X[i,pos]+=v
        elif kind==1:
            if i<keep: X[i,pos:]+=3.*sd*2.
        else:
            tt=t[pos:]; noise=rng.normal(scale=sd,size=tt.size)
            if i<keep:
                X[i,pos:]=amp[i]*np.sin(2.*np.pi*tt/(2.*period[i])+phase[i])+noise
        if i<keep: y[i]=1
    return np.clip(np.round((X+4.)/8.*255.),0,255).astype(np.uint8), y

def data(root,cache,task):
    if task=="optdigits":
        p=root/"loop/task/optdigits.tra"
        check_source(p,"e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd")
        rows=np.loadtxt(p,delimiter=",",dtype=np.int64)
        return rows[:,:64].astype(np.uint8),rows[:,64].astype(np.uint8)
    if task=="text":
        raw=np.frombuffer(check_source(cache/"tinyshakespeare.txt","86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"),np.uint8)
        cut=len(raw)*9//10; vocab=np.unique(raw[:cut])
        cls=np.full(256,255,dtype=np.uint8); cls[vocab]=np.arange(len(vocab))
        p=np.sort(np.random.default_rng(1).choice(np.arange(16,cut),size=30000,replace=False))
        return np.stack([raw[i-16:i] for i in p]),cls[raw[p]]
    if task=="anomaly":
        return anomaly_prefix()
    b=check_source(cache/"adult.data","5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d")
    rows=[]
    for line in b.decode("ascii").splitlines():
        fields=[s.strip() for s in line.strip().split(",")]
        if len(fields)==15: rows.append(fields)
    X=np.zeros((len(rows),14),dtype=np.uint8)
    for j in range(14):
        if j in (0,2,4,10,11,12):
            a=np.array([float(r[j]) for r in rows]); edges=np.unique(np.quantile(a,np.arange(1,255)/255.))
            X[:,j]=np.searchsorted(edges,a,side="right")
        else:
            idx={c:i for i,c in enumerate(sorted({r[j] for r in rows}))}
            X[:,j]=[idx[r[j]] for r in rows]
    return X,np.array([r[14].rstrip(".")==">50K" for r in rows],dtype=np.uint8)

def run(*args):
    return subprocess.run([str(a) for a in args],capture_output=True,check=True,
                          env={**os.environ,**THREADS})

def read_model(blob):
    magic,d,C,n,root=struct.unpack_from("<5i",blob)
    assert magic==0x54524545 and len(blob)==20+20*n
    return {"root":root,"C":C,"nodes":np.frombuffer(blob[20:],dtype="<i4").reshape(n,5).tolist()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    a=p.parse_args(); root=a.root.resolve(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    tree=root/"runner/candidates/label-tree"
    spec=importlib.util.spec_from_file_location("tree_train",tree/"train.py")
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    exes={}
    for c in ("label-tree","majority","label-linear"):
        exe=out/c; run("cc","-O2","-std=c11","-ffp-contract=off",root/"runner/candidates"/c/"infer.c","-o",exe); exes[c]=exe
    raw_walk=out/"transfer-infer-tree"; run("cc","-O2","-std=c11","-ffp-contract=off",root/"transfer/infer_tree.c","-o",raw_walk)
    result={"source_commit":SOURCE,"source_sha256":{f:sha((tree/f).read_bytes()) for f in ("train.py","infer.c")},
            "numpy":np.__version__,"compiler":run("cc","--version").stdout.decode().splitlines()[0],
            "tasks":{}}
    for task in a.tasks:
        cardpath=root/"tasks"/task/"card.json"; card=json.loads(cardpath.read_text())
        X,y=data(root,a.cache,task)
        n=card["items"]["train"]; dev=card["items"]["dev"]
        assert X.shape==(n+dev,card["input"]["bytes"]) and len(y)==n+dev
        folder=out/task; folder.mkdir(exist_ok=True)
        hashes={}
        for split,z,k in [("train",X[:n],y[:n]),("dev",X[n:],y[n:])]:
            for ext,b in [("in",pack(z)),("key",pack([bytes([v]) for v in k]))]:
                name=split+"."+ext; hashes[name]=sha(b); assert hashes[name]==card["data"][name], (task,name,hashes[name])
                (folder/name).write_bytes(b)
        raws=folder/"dev.raw"; raws.write_bytes(X[n:].tobytes())
        report={"hashes":hashes,"train":n,"dev":dev,"candidates":{}}
        predictions={}
        for c in ["label-tree"]+card["baselines"]:
            weight=folder/(c+".bin"); cmd=[sys.executable,"-s","-P",root/"runner/candidates"/c/"train.py",cardpath,folder/"train.in",folder/"train.key"]
            t0=time.perf_counter(); r=run(*cmd,weight); train_s=time.perf_counter()-t0
            blob=weight.read_bytes()
            pred=run(exes[c],weight,folder/"dev.in",dev).stdout
            assert run(exes[c],weight,folder/"nonexistent",0).stdout==b""
            bs=unpack(pred); assert len(bs)==dev and all(len(b)==1 and b[0]<card["classes"] for b in bs)
            labels=np.frombuffer(b"".join(bs),dtype=np.uint8); hits=int((labels==y[n:]).sum())
            predictions[c]=pred
            entry={"correct":hits,"accuracy":hits/dev,"weights_bytes":len(blob),"weights_sha256":sha(blob),
                   "pred_sha256":sha(pred),"train_seconds":train_s}
            if c=="label-tree":
                rep=folder/"repeat.bin"; run(*cmd,rep); assert rep.read_bytes()==blob
                model=read_model(blob)
                assert np.array_equal(mod.tree_predict(model,X[n:]),labels)
                assert run(raw_walk,weight,raws,dev).stdout==labels.tobytes()
                # Count tests performed by the same tree, not CPU instructions.
                depth=[]
                for row in X[n:]:
                    k=model["root"]; count=0
                    while k>=0:
                        j,lo,span,left,right=model["nodes"][k]
                        k=left if lo<=int(row[j])<=lo+span else right; count+=1
                    depth.append(count)
                entry.update({"fitted_leaves":len(model["nodes"])+1,"tune_log":r.stderr.decode().strip(),
                              "mean_tests":statistics.mean(depth),"max_tests":max(depth),"byte_reproduction":"pass",
                              "python_and_transfer_output":"byte-identical"})
                for bad in (b"",b"\0",pack([b"\0"])):
                    path=folder/"bad.in"; path.write_bytes(bad)
                    assert subprocess.run([exes[c],weight,path,"1"],capture_output=True).returncode!=0
            report["candidates"][c]=entry
            print(task,c,{k:v for k,v in entry.items() if k in ("accuracy","weights_bytes","train_seconds","fitted_leaves","mean_tests")},flush=True)
        # Exploratory native end-to-end subprocess wall time, repeated dataset.
        # Does not subtract N=0 or stand in for a Cachegrind IR ranking.
        bench=folder/"bench.in"; bench.write_bytes((folder/"dev.in").read_bytes()*16)
        timings={c:[] for c in predictions}
        names=list(timings)
        for i in range(7):
            for c in names[i%len(names):]+names[:i%len(names)]:
                t0=time.perf_counter()
                got=run(exes[c],folder/(c+".bin"),bench,dev*16).stdout
                timings[c].append(time.perf_counter()-t0)
                assert got==predictions[c]*16
        for c,ts in timings.items():
            report["candidates"][c]["batch_seconds_16x_dev"]=ts
            report["candidates"][c]["median_seconds"]=statistics.median(ts)
        result["tasks"][task]=report
        (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print("all selected task comparisons pass",flush=True)

if __name__=="__main__": main()
