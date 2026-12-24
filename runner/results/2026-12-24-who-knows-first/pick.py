
"""The training windows pick 46 recipes out of a pool of random ones: python3 pick.py SEED POOL out.json
Forward selection: each time, the recipe whose best single split explains most of the mistakes that the recipes chosen so far leave in 4-fold cross-validation."""
import json, os, sys, time
import ctypes as ct
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recipes as R
seed, size, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; t0 = time.time()
X, y = R.load(); n = len(y); fold = R.folds(n); rs, drawn = R.pool(X, seed, size)
B = np.zeros((size*14, n), np.uint8); own = np.zeros(size*14, np.int32); at = 0
for i in range(0, size, 500):
    lib, FX = R.blocks(X, rs[i:i+500]); b, _ = R.bins(FX); B[at:at+len(lib)] = b; own[at:at+len(lib)] = [i+l[0] for l in lib]; at += len(lib)
B, own = B[:at], own[:at]; t1 = time.time(); s = np.full(n, np.log(y.sum()/(n-y.sum()))); chosen, trail = [], []
for r in range(46):
    p = 1/(1+np.exp(-s)); gh = np.empty(2*n, np.float32); gh[::2] = p-y; gh[1::2] = p*(1-p); g = np.zeros(at, np.float32)
    R.C.gains(B.ctypes.data, at, n, gh.ctypes.data, 3.0, g.ctypes.data); g[np.isin(own, chosen)] = -1
    j = int(g.argmax()); chosen.append(int(own[j])); sel = B[np.isin(own, chosen)]
    for k in range(4): z = R.fit(sel, y, fold, k, np.arange(len(sel)), 48, 3, .3, 3.)[0]; s[fold == k] = z[fold == k]
    trail.append([chosen[-1], round(float(g[j]), 3), round(float(((s > 0) == y).mean()), 4)])
json.dump([rs[i] for i in chosen], open(out, "w")); json.dump({"seed": seed, "pool": size, "drawn": drawn, "blocks": at, "seconds_blocks": round(t1-t0, 1), "seconds_picking": round(time.time()-t1, 1), "trail": trail}, open(out.replace("recipes_", "pick_"), "w"))
