"""P19 exploratory static layout comparison (read-only, no model calls).
Question: does a compact directory preserve the exact KNL1 decision map while
reducing weights? First half-table branch rejected if occupancy > .80.
For both fixed-geometry alternatives, require exact all-slot decoding, exact
6000 dev and 20000 seeded control outputs, <= .75x weight bytes. Timing
guardrail separately <=1.20x median paired wall time for 150000 repeated dev
items, 15 alternating pairs under -O3 and -O3 -march=native. These are
exploratory thresholds, not a calibrated hardware meter. Only train/dev
pins used, no test set sampled or scored. Existing candidate trainer and
baseline C used unchanged. No model calls.
"""
import argparse, hashlib, json, pathlib, statistics, struct, subprocess, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORK = None
CORPUS = None
DIR = ROOT / "runner/candidates/label-kn-lut"
CARD = ROOT / "tasks/text/card.json"
MASK64 = (1<<64)-1
MUL = 0x9E3779B97F4A7C15
EXPECTED = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
def sha(b): return hashlib.sha256(b).hexdigest()
def pack(xs): return b"".join(struct.pack("<I",len(x))+x for x in xs)

def data():
    raw_bytes=CORPUS.read_bytes()
    assert sha(raw_bytes)==EXPECTED
    # EXACT transfer/tasks.py first-90% training selection, then tasks/build.py label_splits.
    # Do not sample, score or access the separately reserved evaluation split.
    raw=np.frombuffer(raw_bytes,dtype=np.uint8); raw=raw[:len(raw)*9//10]
    vocab=np.unique(raw); cls=np.full(256,255,dtype=np.int64); cls[vocab]=np.arange(len(vocab))
    pos=np.sort(np.random.default_rng(1).choice(np.arange(16,len(raw)),30000,replace=False))
    xs=[bytes(raw[p-16:p]) for p in pos]; ys=[bytes([int(cls[raw[p]])]) for p in pos]
    data={split+"."+fn:pack(arr[a:b]) for split,a,b in (("train",0,24000),("dev",24000,30000)) for fn,arr in (("in",xs),("key",ys))}
    card=json.loads(CARD.read_text())
    for p,blob in data.items():
        assert sha(blob)==card["data"][p], f"data pin failed {p}: {sha(blob)}"
        (WORK/p).write_bytes(blob)
    return ys[24000:]

def mapping(w):
    magic, order,C,n,shift,dc=struct.unpack_from("<6I",w)
    assert magic==0x314c4e4b and len(w)==24+8*n+C*C+2*C
    tab=struct.unpack_from(f"<{n}Q",w,24)
    d={s&~255:s&255 for s in tab if s}
    assert len(d)==sum(s!=0 for s in tab)
    # Every key must be reachable with the original inference loop.
    for key, pred in d.items():
        index=((key*MUL)&MASK64)>>shift
        for _ in range(n):
            slot=tab[index]
            if not slot: raise AssertionError("unreachable key")
            if slot&~255==key:
                assert (slot&255)==pred; break
            index=(index+1)&(n-1)
        else: raise AssertionError("unreachable key")
    return (magic,order,C,n,shift,dc),d,w[24+8*n:]

def compact(w):
    (magic,order,C,n,shift,dc),d,tail=mapping(w)
    n2=n//2
    if not n2 or len(d)>0.8*n2:
        return None, {"entries":len(d),"slots":n,"half_load": len(d)/n2 if n2 else None}
    newshift=shift+1
    tab=[0]*n2
    for key,pred in sorted(d.items()):
        index=((key*MUL)&MASK64)>>newshift
        while tab[index]: index=(index+1)&(n2-1)
        tab[index]=key|pred
    b=struct.pack("<6I",magic,order,C,n2,newshift,dc)+struct.pack(f"<{n2}Q",*tab)+tail
    _,d2,tail2=mapping(b)
    assert d2==d and tail2==tail
    return b,{"entries":len(d),"slots":n,"half_slots":n2,"half_load":len(d)/n2}

def prepare():
    ys=data()
    baseline=WORK/"baseline.bin"
    subprocess.run([sys.executable,"-s","-P",str(DIR/"train.py"),str(CARD),str(WORK/"train.in"),str(WORK/"train.key"),str(baseline)],check=True)
    base=baseline.read_bytes()
    candidate,stats=compact(base)
    print("half-table geometry",json.dumps(stats),flush=True)
    if candidate is not None:
        raise RuntimeError("half-table rival passed occupancy guard; separate experiment needed for its performance")
    return ys, stats

MAGIC=0x324C4E4B

def pack_layout(old,kind):
    (_,order,C,n,shift,dc),d,tail=mapping(old)
    slots=struct.unpack_from(f"<{n}Q",old,24)
    dense=[s for s in slots if s]
    assert n>=64 and n%64==0 and len(dense)<65536
    hdr=struct.pack("<8I",MAGIC,order,C,n,shift,dc,len(dense),kind)
    if kind==1:
        ids=[]; j=0
        for s in slots:
            if s: j+=1; ids.append(j)
            else: ids.append(0)
        directory=struct.pack(f"<{n}H",*ids)
        decoded=[dense[i-1] if i else 0 for i in ids]
    else:
        bits=[]; offsets=[]; j=0
        for i in range(0,n,64):
            bits.append(sum((1<<k) for k,s in enumerate(slots[i:i+64]) if s))
            offsets.append(j); j+=bits[-1].bit_count()
        directory=struct.pack(f"<{len(bits)}Q",*bits)+struct.pack(f"<{len(bits)}I",*offsets)
        directory+=b"\0"*((-len(directory))%8)
        decoded=[]
        for i in range(n):
            b=bits[i//64]; bit=1<<(i%64)
            decoded.append(dense[offsets[i//64]+(b&(bit-1)).bit_count()] if b&bit else 0)
    assert tuple(decoded)==slots
    blob=hdr+directory+struct.pack(f"<{len(dense)}Q",*dense)+tail
    # Decode from the serialized bytes, not just the intermediate Python arrays.
    h=struct.unpack_from("<8I",blob)
    assert h==(MAGIC,order,C,n,shift,dc,len(dense),kind)
    payload=32+len(directory)
    packed_dense=struct.unpack_from(f"<{len(dense)}Q",blob,payload)
    if kind==1:
        packed_ids=struct.unpack_from(f"<{n}H",blob,32)
        actual=tuple(packed_dense[i-1] if i else 0 for i in packed_ids)
    else:
        packed_bits=struct.unpack_from(f"<{n//64}Q",blob,32)
        packed_rank=struct.unpack_from(f"<{n//64}I",blob,32+8*(n//64))
        actual=tuple(packed_dense[packed_rank[i//64]+(packed_bits[i//64]&((1<<(i%64))-1)).bit_count()]
                     if packed_bits[i//64]&(1<<(i%64)) else 0 for i in range(n))
    assert actual==slots and blob[payload+8*len(dense):]==tail
    return blob

def check(ys, half_table):
    baseline=WORK/"baseline.bin"; base=baseline.read_bytes()
    weights={"baseline":baseline}
    for kind,name in ((1,"index16"),(2,"bitmap_rank")):
        p=WORK/(name+".bin"); p.write_bytes(pack_layout(base,kind)); weights[name]=p
    result={"source_baseline_sha256":sha(base),"input_pins_verified":True,"half_table":half_table,
       "weights":{k:{"bytes":w.stat().st_size,"sha256":sha(w.read_bytes())} for k,w in weights.items()},
       "measurements":{}}
    dev=WORK/"dev.in"
    bench=WORK/"bench.in"; bench.write_bytes(dev.read_bytes()*25)
    # Independent stress sample: valid vocabulary, random unseen contexts plus short repetitive patterns.
    import random
    rng=random.Random(19)
    card=json.loads((ROOT/"tasks/text/card.json").read_text()); vocab=bytes(map(ord,card["class_chars"]))
    stress=WORK/"stress.in"
    stress.write_bytes(b"".join(struct.pack("<I",16)+bytes(rng.choice(vocab) for _ in range(16)) for _ in range(20000)))
    for flagset in (("portable",["-O3"]),("native",["-O3","-march=native"])):
        key,flags=flagset
        exes={"baseline":WORK/("base_"+key),"index16":WORK/("compact_"+key),"bitmap_rank":WORK/("compact_"+key)}
        for name,src in (("baseline",DIR/"infer.c"),("index16",ROOT/"distill/p19_compact/infer.c")):
            subprocess.run(["cc",*flags,"-std=c11","-Wall","-Wextra",str(src),"-o",str(exes[name])],check=True)
        def invoke(name,path,n,capture):
            start=time.perf_counter_ns()
            p=subprocess.run([str(exes[name]),str(weights[name]),str(path),str(n)],stdout=subprocess.PIPE if capture else subprocess.DEVNULL,check=True)
            return p.stdout,(time.perf_counter_ns()-start)/1e6
        expected,_=invoke("baseline",dev,6000,True)
        stress_expected,_=invoke("baseline",stress,20000,True)
        assert len(expected)==6000*5 and len(stress_expected)==20000*5
        result["dev_accuracy"] = sum(expected[i*5+4]==y[0] for i,y in enumerate(ys))/6000
        for name in ("index16","bitmap_rank"):
            observed,_=invoke(name,dev,6000,True)
            observed_stress,_=invoke(name,stress,20000,True)
            agreement=(observed==expected and observed_stress==stress_expected)
            for n in ("baseline",name): invoke(n,bench,150000,False)
            pairs=[]
            for i in range(15):
                order=("baseline",name) if i%2==0 else (name,"baseline")
                t={n:invoke(n,bench,150000,False)[1] for n in order}
                pairs.append([t["baseline"],t[name]])
            ratio=statistics.median(y/x for x,y in pairs)
            res={"all_slot_map_equal":True,"dev_outputs_equal":observed==expected,
                "stress_outputs_equal":observed_stress==stress_expected,
                "dev_stdout_sha256":sha(observed),"baseline_dev_stdout_sha256":sha(expected),
                "weight_ratio":weights[name].stat().st_size/baseline.stat().st_size,
                "baseline_ms_median":statistics.median(x for x,y in pairs),
                "candidate_ms_median":statistics.median(y for x,y in pairs),
                "paired_median_ratio":ratio,"pairs_ms":pairs}
            res["function_space_gate"]=agreement and res["weight_ratio"]<=.75
            res["timing_guardrail"]=ratio<=1.2
            result["measurements"][key+"/"+name]=res
            print(key,name,json.dumps({k:v for k,v in res.items() if k!="pairs_ms"}),flush=True)
    (WORK/"layout_result.json").write_text(json.dumps(result,indent=2)+"\n")

def main():
    global WORK, CORPUS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=pathlib.Path,required=True,help="pinned tinyshakespeare.txt (see transfer/tasks.py)")
    p.add_argument("--work",type=pathlib.Path,required=True,help="scratch directory outside the repo")
    args=p.parse_args()
    WORK=args.work.resolve(); CORPUS=args.corpus.resolve()
    WORK.mkdir(parents=True,exist_ok=True)
    ys,stats=prepare()
    check(ys,stats)

if __name__=="__main__": main()
