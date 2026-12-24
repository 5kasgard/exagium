
import numpy as np, ctypes, json, sys, time, random, math
seed, N, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
Z = np.load("train_features.npz"); FX, y = Z["FX"], Z["y"].astype(np.uint8); lib = [tuple(x) for x in json.load(open("lib.json"))]
F, n = FX.shape
edges = [np.unique(np.quantile(FX[j], np.linspace(0, 1, 65)[1:-1], method="lower")) for j in range(F)]
B = np.stack([np.searchsorted(edges[j], FX[j], side="left") for j in range(F)]).astype(np.uint8)   # bin > b  <=>  value > edges[b]
fold = np.random.default_rng(0).permutation(np.arange(n) % 4).astype(np.uint8)
C = ctypes.CDLL("./gb.so"); P = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
S = np.zeros(n); sf = np.zeros(64*4, np.int32); sb = np.zeros(64*4, np.int32); leaf = np.zeros(64*16)
Ts = [4, 6, 8, 12, 16, 24, 32, 48, 64]
def cv(g):
    feat = np.array(g["f"], np.int32); acc, ll = np.zeros(64), np.zeros(64)
    for k in range(4):
        C.train(P(B, ctypes.c_uint8), P(y, ctypes.c_uint8), P(fold, ctypes.c_uint8), k, n, P(feat, ctypes.c_int32), len(feat), 64, g["D"],
                ctypes.c_double(g["lr"]), ctypes.c_double(g["lam"]), P(S, ctypes.c_double), P(sf, ctypes.c_int32), P(sb, ctypes.c_int32), P(leaf, ctypes.c_double), P(acc, ctypes.c_double), P(ll, ctypes.c_double))
    return acc/n, ll/n
OPS = {"x": 1, "D": 5, "C": 5, "M": 8, "U": 3, "W": 3}
def cost(g, T):   # an estimate that only steers the search; the programs that count are measured
    seqs = {}
    for j in g["f"]:
        ty, k, red, bl = lib[j]; seqs.setdefault((ty, k), set()).update(bl)
    c = 40 + sum(OPS[ty]*len(b) for (ty, k), b in seqs.items())
    for j in g["f"]:
        ty, k, red, bl = lib[j]; c += (11 if red != "sum" else 6) + (1 if red != "sum" else 2)*len(bl)
    return c + T*(6*g["D"]+4)
CELLS = [int(300*1.18**i) for i in range(24)]
cell = lambda c: next((i for i, x in enumerate(CELLS) if c <= x), None)
rng = random.Random(seed); arch = {}
def new():
    return {"f": rng.sample(range(F), rng.choice([4, 6, 8, 12, 16, 24])), "D": rng.choice([2, 3, 4]), "lr": rng.choice([.1, .2, .3, .5]), "lam": rng.choice([1., 3., 10.])}
def near(j):   # another feature of the same kind, or the same sequence reduced differently
    ty, k = lib[j][:2]; c = [i for i, l in enumerate(lib) if i != j and (l[0] == ty and l[2:] == lib[j][2:] or l[:2] == (ty, k))]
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
    if (e+1) % (N//8) == 0: hist.append((e+1, round(time.time()-t0), round(max(v[3] for v in arch.values()), 4)))
json.dump({"seed": seed, "programs": N, "seconds": time.time()-t0, "history": hist, "archive": [[CELLS[c], *arch[c]] for c in sorted(arch)]}, open(out, "w"))
print(hist)
