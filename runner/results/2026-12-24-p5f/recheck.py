"""P5f, checked again from the 8,000 results per item in confirm.json, without decide.py: python3 recheck.py confirm.json"""
import json, math, sys
d = json.load(open(sys.argv[1]))["candidates"]; n = 8000
F = ["prop-50388001848-1", "prop-51300380520-1", "prop-51204074474-0", "prop-51217519837-0", "prop-50380682638-0"]
B = ["label-gbdt", "label-mlp16", "label-linear", "label-mlp2l"]
DEV = dict(zip(F + B, (.9595, .9625, .9640, .9700, .9770, .9315, .9345, .9290, .9500)))   # PLAN-P5f.md
X = {k: [round(i["score"]) for i in v["items"]] for k, v in d.items()}


def paired(a, b):
    D = [p - q for p, q in zip(X[a], X[b])]
    m = sum(D) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in D) / (n - 1) / n)


ps = []
for f in F:
    z, m, s, b = min((lambda m, s, b: (m / s, m, s, b))(*paired(f, b), b) for b in B)
    ps.append(0.5 * math.erfc(z / math.sqrt(2)))
    print(f"{f}: {sum(X[f]) / n:.4f} at {d[f]['ir_per_item']:.0f}; closest family {b}: {m:+.4f} +- {s:.4f} = {z:.1f} SE, rule 1 {'holds' if z > 2 else 'fails'}")
print("not in the plan: all five also pass Holm's correction at 0.05:", all(p <= 0.05 / (5 - i) for i, p in enumerate(sorted(ps))))
a, b = (sum(DEV[k] - sum(X[k]) / n for k in K) / len(K) for K in (F, B))
print(f"rule 3: mean drop, proposals {a:+.4f}, families {b:+.4f}, excess {a - b:+.4f}")
print("the next cheaper beaten by each:", ", ".join("%+.4f +- %.4f" % paired(F[i + 1], F[i]) for i in range(4)))
