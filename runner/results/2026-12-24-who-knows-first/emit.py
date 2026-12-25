
"""Turns a program found by search.py into SSE2 C and weights, counts its instructions, and scores it."""
import importlib.util, json, os, re, struct, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recipes as R
_s = importlib.util.spec_from_file_location("emit0", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "2026-12-24-no-model-search", "emit.py")); _m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m); HEAD = _m.HEAD
I = {"add": "_mm_add_epi8", "adds": "_mm_adds_epi8", "addus": "_mm_adds_epu8", "sub": "_mm_sub_epi8", "subs": "_mm_subs_epi8", "subus": "_mm_subs_epu8", "avg": "_mm_avg_epu8", "max": "_mm_max_epu8", "min": "_mm_min_epu8",
     "eq": "_mm_cmpeq_epi8", "gt": "_mm_cmpgt_epi8", "and": "_mm_and_si128", "andn": "_mm_andnot_si128", "or": "_mm_or_si128", "xor": "_mm_xor_si128"}
def offs(n): return list(range(0, n-15, 16)) + ([n-16] if n % 16 else [])
def csrc(rs, feats, D, T):
    L, have = [], {}
    def blk(i, b):
        if (i, b) in have: return have[i, b]
        r = rs[i]; o = offs(64-max(r["loads"]))[b]; v = [f"LD({o+k})" for k in r["loads"]]; V = lambda a: f"_mm_set1_epi8((char){a[1:]})" if isinstance(a, str) else v[a]
        for s, (op, a, c) in enumerate(r["steps"]): L.append(f"    const __m128i r{i}_{b}_{s} = {I[op]}({V(a)}, {V(c)});"); v.append(f"r{i}_{b}_{s}")
        if not r["steps"]: L.append(f"    const __m128i r{i}_{b} = {v[0]};"); v = [f"r{i}_{b}"]
        have[i, b] = v[-1]; return v[-1]
    def red(j):
        i, rd, bl = feats[j]; vs = [blk(i, b) for b in bl]; vs = [f"SAD({v})" for v in vs] if rd == "sum" else vs; e = vs[0]
        for v in vs[1:]: e = f"{'_mm_add_epi32' if rd == 'sum' else 'MX'}({e}, {v})"
        return e
    mx, sm = [j for j, f in enumerate(feats) if f[1] == "max"], [j for j, f in enumerate(feats) if f[1] == "sum"]; slot, at = {}, 0
    for g in range(0, len(mx), 8):
        grp = mx[g:g+8]; a = [red(j) for j in grp]+["z"]*(8-len(grp)); L.append(f"    max8(f + {at}, "+", ".join(a)+");"); slot.update({j: at+q for q, j in enumerate(grp)}); at += 8
    for g in range(0, len(sm), 8):
        grp = sm[g:g+8]; a = [red(j) for j in grp]+["z"]*(8-len(grp))
        L.append(f"    _mm_storeu_si128((__m128i *)(f + {at}), _mm_packs_epi32(sum4({', '.join(a[:4])}), "+(f"sum4({', '.join(a[4:])})" if len(grp) > 4 else "z")+"));"); slot.update({j: at+q for q, j in enumerate(grp)}); at += 8
    idx = " | ".join(f"(f[a[{d}]] > th[{d}]) << {d}" if d else "(f[a[0]] > th[0])" for d in range(D)); c = HEAD
    for a, b in (("@BODY@", "\n".join(L)+"\n"), ("@D@", str(D)), ("@T@", str(T)), ("@NFP@", str(at)), ("@NF@", str(at)), ("@IDX@", idx)): c = c.replace(a, b)
    return c, slot
def build(rs, g, T, dst):   # trained on all 4,000 training windows
    X, y = R.load(); lib, FX = R.blocks(X, rs); B, E = R.bins(FX); feats = [lib[j] for j in g["f"]]; D = g["D"]; os.makedirs(dst, exist_ok=True)
    c, slot = csrc(rs, feats, D, T); open(dst+"/infer.c", "w").write(c)
    s, sf, sb, leaf, _, _ = R.fit(B, y, R.folds(len(y)), 255, g["f"], T, D, g["lr"], g["lam"]); fi = [slot[int(j)] for j in sf]
    th = [int(E[g["f"][j]][b]) if b < len(E[g["f"][j]]) else 65535 for j, b in zip(sf, sb)]; lf = [int(round(x*2048)) for t in range(T) for x in leaf[t*16:t*16+(1 << D)]]; bias = np.log(y.sum()/(len(y)-y.sum()))
    open(dst+"/weights.bin", "wb").write(struct.pack("<4i", 0x31454D4E, D, T, int(round(bias*2048)))+struct.pack(f"<{len(fi)}B", *fi)+bytes(-len(fi) % 4)+struct.pack(f"<{len(th)}H", *th)+struct.pack(f"<{len(lf)}h", *lf))
    subprocess.run(["gcc", "-O2", "-std=c11", "-o", dst+"/infer", dst+"/infer.c", "-lm"], check=True); return dst
def predict(dst, path, n): o = subprocess.run([dst+"/infer", dst+"/weights.bin", path, str(n)], capture_output=True, check=True).stdout; return np.frombuffer(o, np.uint8).reshape(-1, 5)[:, 4]
def count(dst, path, n=1000):
    def ir(k):
        e = subprocess.run(["valgrind", "--tool=cachegrind", "--cache-sim=no", "--cachegrind-out-file=/dev/null", dst+"/infer", dst+"/weights.bin", path, str(k)], capture_output=True).stderr.decode(); return int(re.search(r"I\s+refs:\s+([\d,]+)", e).group(1).replace(",", ""))
    return (ir(n)-ir(0))/n
def write(X, path): open(path, "wb").write(b"".join(struct.pack("<I", 64)+x.tobytes() for x in X))
