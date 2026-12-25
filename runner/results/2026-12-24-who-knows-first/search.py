
"""This morning's MAP-Elites search with the recipes as an input: python3 search.py recipes.json SEED PROGRAMS out.json"""
import json, os, random, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recipes as R
rs, seed, N, out = json.load(open(sys.argv[1])), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
X, y = R.load(); lib, FX = R.blocks(X, rs); B, E = R.bins(FX); F, n = B.shape; fold = R.folds(n)
unit = [len(r["loads"]) + len(r["steps"]) for r in rs]; kind = [json.dumps(r["steps"]) for r in rs]
Ts = [4, 6, 8, 12, 16, 24, 32, 48, 64]
def cv(g):
    acc, ll = np.zeros(64), np.zeros(64)
    for k in range(4): _, _, _, _, a, l = R.fit(B, y, fold, k, g["f"], 64, g["D"], g["lr"], g["lam"]); acc += a; ll += l
    return acc/n, ll/n
def cost(g, T):   # an estimate that only steers the search; the programs that count are measured
    seqs = {}
    for j in g["f"]: i, red, bl = lib[j]; seqs.setdefault(i, set()).update(bl)
    c = 40 + sum(unit[i]*len(b) for i, b in seqs.items())
    for j in g["f"]: i, red, bl = lib[j]; c += (11 if red != "sum" else 6) + (1 if red != "sum" else 2)*len(bl)
    return c + T*(6*g["D"]+4)
CELLS = [int(300*1.18**i) for i in range(24)]
cell = lambda c: next((i for i, x in enumerate(CELLS) if c <= x), None)
rng = random.Random(seed); arch = {}
def new(): return {"f": rng.sample(range(F), rng.choice([4, 6, 8, 12, 16, 24])), "D": rng.choice([2, 3, 4]), "lr": rng.choice([.1, .2, .3, .5]), "lam": rng.choice([1., 3., 10.])}
def near(j):   # another block of the same kind, or the same recipe reduced differently
    i, red, bl = lib[j]; c = [q for q, (i2, red2, bl2) in enumerate(lib) if q != j and (i2 == i or kind[i2] == kind[i] and red2 == red and bl2 == bl)]
    return rng.choice(c) if c else rng.randrange(F)
def mutate(g):
    g = {**g, "f": list(g["f"])}
    for _ in range(rng.choice([1, 1, 2, 3])):
        r = rng.random()
        if r < .3 and len(g["f"]) < 48: g["f"].append(rng.randrange(F))
        elif r < .5 and len(g["f"]) > 2: g["f"].pop(rng.randrange(len(g["f"])))
        elif r < .7: g["f"][rng.randrange(len(g["f"]))] = near(rng.choice(g["f"]))
        elif r < .8: g["f"][rng.randrange(len(g["f"]))] = rng.randrange(F)
        elif r < .87: g["D"] = rng.choice([2, 3, 4])
        elif r < .94: g["lr"] = rng.choice([.1, .2, .3, .5])
        else: g["lam"] = rng.choice([1., 3., 10.])
    g["f"] = sorted(set(g["f"])); return g
def cross(a, b):
    u = sorted(set(a["f"]) | set(b["f"])); return {**a, "f": sorted(rng.sample(u, min(len(u), rng.randint(3, 40))))}
t0 = time.time(); hist = []
for e in range(N):
    if e < N//10 or not arch: g = new()
    else:
        ks = list(arch); g = arch[rng.choice(ks)][1]
        g = mutate(g) if rng.random() < .8 else cross(g, arch[rng.choice(ks)][1])
    acc, ll = cv(g)
    for T in Ts:
        c = cell(cost(g, T))
        if c is None: continue
        fit = acc[T-1] - .1*ll[T-1]
        if c not in arch or fit > arch[c][0]: arch[c] = (fit, g, T, float(acc[T-1]), float(ll[T-1]), cost(g, T))
    if (e+1) % (N//8) == 0: hist.append((e+1, round(time.time()-t0), round(max(v[3] for v in arch.values()), 4), round(max([v[3] for k, v in arch.items() if CELLS[k] <= 2310] or [0]), 4)))
json.dump({"recipes": os.path.basename(sys.argv[1]), "seed": seed, "programs": N, "blocks": F, "seconds": time.time()-t0, "history": hist, "archive": [[CELLS[c], *arch[c]] for c in sorted(arch)]}, open(out, "w"))
