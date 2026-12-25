import sys, glob, json, base64, numpy as np
sys.path.insert(0, "/home/claude/forge/wt/q54m/transfer")
import decide_cp as D
b = lambda a: base64.b64encode(np.asarray(a, np.uint8).tobytes()).decode()
N = 10000
def res(task, fam):   # fam: name -> (list of 3 correct-vectors, Ir)
    return dict(task=task, eval_y_b64=b(np.zeros(N)), problems=[], artifacts={f"{f}-s{s}": dict(family=f, seed=s, pred_b64=b(1 - c[s - 1]), ir_per_item=ir, ns_rounds=[1, 1], train={}) for f, (c, ir) in fam.items() for s in (1, 2, 3)})
def se(a, c):   # PLAN step 1's SE, written here independently
    d = a.mean(0) - c.mean(0)
    return d.mean(), (d.var(ddof=1) / N + a.mean(1).var(ddof=1) / 3 + c.mean(1).var(ddof=1) / 3) ** .5
def plan(fam):
    c = {f: np.array(v[0], float) for f, v in fam.items()}
    best = "mlp16" if c["mlp16"].mean() > c["linear"].mean() else "linear"
    near = lambda f: (lambda g: g[0] >= -2 * g[1])(se(c[f], c[best]))
    clear = lambda f, g: f != g and (lambda x: x[0] < -2 * x[1])(se(c[f], c[g]))      # f is more than 2 SE behind g
    return near("cp512") and all(fam["cp512"][1] * 1.10 < fam[f][1] for f in ("linear", "mlp16") if not (clear(f, best) and clear(f, "cp512")))
rng = np.random.default_rng(0); bad = dom = 0
for t in range(4000):
    base = rng.random(N)
    fam = {}
    for f in ("linear", "mlp16", "cp512"):
        right = int(rng.choice([8600, 8599, 8601, 8595, 8605, 8570, 8630])); mix = rng.choice([0, .001, .05, 1])
        order = np.argsort((1 - mix) * base + mix * rng.random(N))
        v = []
        for s in range(3):
            x = np.zeros(N, int); x[order[:right + (int(rng.integers(-3, 4)) if t % 3 == 0 else 0)]] = 1; v.append(x)
        fam[f] = (v, int(rng.choice([100, 300, 330, 331, 600])))
    got = D.compare(res("adult", fam))["cp512"]["leads"]
    bad += got != plan(fam)
    if got: dom += any(np.mean(fam[f][0]) >= np.mean(fam["cp512"][0]) and fam[f][1] <= fam["cp512"][1] for f in ("linear", "mlp16"))
print("disagree with PLAN", bad, "| leads while a baseline is at least as accurate and no dearer", dom)
def nested(n): x = np.zeros(N, int); x[:n] = 1; return [x] * 3
r = np.zeros(N, int); r[rng.permutation(N)[:8590]] = 1
ex = {"linear": (nested(8620), 100), "mlp16": (nested(8627), 600), "cp512": ([r] * 3, 300)}
T = {t: D.compare(res(t, ex)) for t in ("optdigits", "text", "adult")}
x = T["adult"]["cp512"]; print("example:", D.verdict(T, []), {k: x[k] for k in ("accuracy", "baseline", "se", "cost_against", "leads")})
R = {t: D.compare(json.load(open(f"/home/claude/forge/risk/cp/reh/result-{t}.json"))) for t in ("optdigits", "text", "adult")}
print("rehearsal:", D.verdict(R, []), {t: (v["cp512"]["leads"], v["cp512"]["cost_against"]) for t, v in R.items()})
