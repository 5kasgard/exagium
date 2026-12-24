
"""Recipes: short programs of SSE2 byte instructions over a 64-byte window; blocks made from them; the shared C code."""
import ctypes as ct, json, os, random, struct
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
OPS = ["add", "adds", "addus", "sub", "subs", "subus", "avg", "max", "min", "eq", "gt", "and", "andn", "or", "xor"]
C = ct.CDLL(os.path.join(HERE, "rec.so")); P = lambda a, t: a.ctypes.data_as(ct.POINTER(t))
C.run.restype = C.binit.restype = ct.c_int; C.gains.argtypes = [ct.c_void_p, ct.c_long, ct.c_int, ct.c_void_p, ct.c_double, ct.c_void_p]
def recs(p):
    b = open(p, "rb").read(); i = 0; out = []
    while i < len(b): n = struct.unpack_from("<I", b, i)[0]; out.append(b[i+4:i+4+n]); i += 4+n
    return out
def load(d=os.environ.get("BUILT", "built")+"/anomaly"):   # the folder that tasks/build.py wrote
    return (np.frombuffer(b"".join(recs(d+"/train.in")), np.uint8).reshape(-1, 64).copy(), np.frombuffer(b"".join(recs(d+"/train.key")), np.uint8).copy())
val = lambda v: 1000 + int(v[1:]) if isinstance(v, str) else int(v)
def live(r):   # drop steps whose result is never used; returns the recipe with values renumbered
    L, S = r["loads"], r["steps"]
    if not S: return {"loads": [0], "steps": []}
    need = {len(L)+len(S)-1}; keep = []
    for s in range(len(S)-1, -1, -1):
        if len(L)+s in need: keep.append(s); need |= {v for v in S[s][1:] if not isinstance(v, str)}
    keep.sort(); used = [k for k in range(len(L)) if k in need]; m = {k: i for i, k in enumerate(used)}
    for i, s in enumerate(keep): m[len(L)+s] = len(used)+i
    return {"loads": [L[k] for k in used], "steps": [[S[s][0]]+[v if isinstance(v, str) else m[v] for v in S[s][1:]] for s in keep]}
def code(r):
    L, S = r["loads"], r["steps"]; assert 1 <= len(L) <= 3 and len(S) <= 7 and all(0 <= k <= 24 for k in L)
    p = [len(L)] + L + [0]*(3-len(L)) + [len(S)]
    for i, (o, a, b) in enumerate(S):
        for v in (a, b): assert (isinstance(v, str) and 0 <= int(v[1:]) <= 255) or 0 <= v < len(L)+i, (r, v)
        p += [OPS.index(o), val(a), val(b)]
    return np.array(p, np.int32)
def raw(X, r):
    n = len(X); mx, sm = np.zeros((n, 4), np.int32), np.zeros((n, 4), np.int32); p = code(r)
    nb = C.run(P(X, ct.c_uint8), n, P(p, ct.c_int32), P(mx, ct.c_int32), P(sm, ct.c_int32)); return nb, mx, sm
def parts(nb):   # window, halves, quarters, as this morning's library
    out = []
    for bl in [list(range(nb)), list(range((nb+1)//2)), list(range(nb//2, nb))] + [[b] for b in range(nb)]:
        if tuple(bl) not in out: out.append(tuple(bl))
    return out
def blocks(X, rs):   # (list of (recipe, reduction, 16-byte blocks), values)
    lib, F = [], []
    for i, r in enumerate(rs):
        nb, mx, sm = raw(X, r)
        for red, a in (("max", mx), ("sum", sm)):
            for bl in parts(nb): lib.append((i, red, bl)); F.append(a[:, bl].max(1) if red == "max" else a[:, bl].sum(1))
    return lib, np.stack(F).astype(np.int32)
def bins(FX):
    F, n = FX.shape; B, E = np.zeros((F, n), np.uint8), []; e = np.zeros(64, np.int32)
    for j in range(F): k = C.binit(P(FX[j], ct.c_int32), n, P(B[j], ct.c_uint8), P(e, ct.c_int32)); E.append(e[:k].copy())
    return B, E
def fit(B, y, fold, hold, feat, T, D, lr, lam):
    n = B.shape[1]; feat = np.asarray(feat, np.int32); s = np.zeros(n); sf, sb = np.zeros(T*D, np.int32), np.zeros(T*D, np.int32); leaf = np.zeros(T*16); acc, ll = np.zeros(T), np.zeros(T)
    C.train(P(B, ct.c_uint8), P(y, ct.c_uint8), P(fold, ct.c_uint8), hold, n, P(feat, ct.c_int32), len(feat), T, D, ct.c_double(lr), ct.c_double(lam), P(s, ct.c_double), P(sf, ct.c_int32), P(sb, ct.c_int32), P(leaf, ct.c_double), P(acc, ct.c_double), P(ll, ct.c_double))
    return s, sf, sb, leaf, acc, ll
def folds(n): return np.random.default_rng(0).permutation(np.arange(n) % 4).astype(np.uint8)
def rand_recipe(g):
    nl = g.randint(1, 3); L = [0] + g.sample(range(1, 25), nl-1); S = []; free = list(range(nl))
    for s in range(g.randint(1, 7)):
        def draw(no=None):
            pool = [v for v in free if v != no] if g.random() < .7 else []
            pool = pool or [v for v in range(nl+s) if v != no]
            return g.choice(pool) if pool else f"c{g.randint(0, 255)}"
        a = draw(); b = f"c{g.randint(0, 255)}" if g.random() < .1 else draw(a)
        S.append([g.choice(OPS), a, b]); free = [v for v in free if v not in (a, b)] + [nl+s]
    return live({"loads": L, "steps": S})
def pool(X, seed, n):   # n random recipes, all different, none constant on the training windows (labels not used)
    g = random.Random(seed); out, seen = [], set(); drawn = 0
    while len(out) < n:
        r = rand_recipe(g); drawn += 1; k = json.dumps(r)
        if k in seen: continue
        seen.add(k); nb, mx, sm = raw(X, r)
        if (mx[:, :nb] == mx[0, 0]).all() and (sm[:, :nb] == sm[0, 0]).all(): continue
        out.append(r)
    return out, drawn
def written():   # this morning's 46 sequences (emit.py, KS), as recipes
    KS = {"x": [0], "D": [1,2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24], "C": [1,2,3,4,5,6,7,8,10,12], "M": [1,2,3,4,5,6,8], "U": [1,2,4,8,16], "W": [1,2,4,8,16]}
    f = {"x": lambda k: {"loads": [0], "steps": []},
         "D": lambda k: {"loads": [0, k], "steps": [["subus", 0, 1], ["subus", 1, 0], ["or", 2, 3]]},
         "C": lambda k: {"loads": [0, 2*k, k], "steps": [["avg", 0, 1], ["subus", 3, 2], ["subus", 2, 3], ["or", 4, 5]]},
         "M": lambda k: {"loads": [0, k, 2*k], "steps": [["subus", 0, 1], ["subus", 1, 0], ["or", 3, 4], ["subus", 1, 2], ["subus", 2, 1], ["or", 6, 7], ["min", 5, 8]]},
         "U": lambda k: {"loads": [0, k], "steps": [["subus", 1, 0]]}, "W": lambda k: {"loads": [0, k], "steps": [["subus", 0, 1]]}}
    return [f[t](k) for t in KS for k in KS[t]]
