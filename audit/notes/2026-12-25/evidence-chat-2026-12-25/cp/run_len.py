"""The test in RULE.md: held-out accuracy of the rule learner by length of a body and number of rules, against linear and mlp16."""
import sys, time, json, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/claude/forge/risk/cp")
import cp_fast as Z; F = Z.F
T, OUT = "/home/claude/forge/risk/tasks/", "/home/claude/forge/risk/cp/len.jsonl"
def say(**k):
    print(json.dumps(k), flush=True); open(OUT, "a").write(json.dumps(k) + "\n")
def acc(m, X, y, f=F.cp_predict): return round(float((np.asarray(f(m, X)) == y).mean()), 4)
def go(task, what):
    card, X, y, _ = F.load(T + task)                       # the eval split that load() also returns is not used
    p = np.random.default_rng(382).permutation(len(y)); cut = len(y) * 8 // 10; a, b = np.sort(p[:cut]), np.sort(p[cut:])
    if what == "base":
        say(task=task, arm="majority", held=round(float((y[b] == np.bincount(y[a]).argmax()).mean()), 4), n_train=len(a), n_held=len(b))
        for fam, H in (("linear", 0), ("mlp16", 16)):
            t = time.time(); m, ep = F.train_table(card, X[a], y[a], H, 0)
            say(task=task, arm=fam, held=acc(m, X[b], y[b], F.table_predict), train=acc(m, X[a], y[a], F.table_predict), s=round(time.time() - t, 1))
        return
    K = what; cap = 32 if (task == "text" and K == 3) else 512; t = time.time()
    for n, m in Z.train(card, X[a], y[a], 0, cap, K, marks=(8, 16, 32, 64, 128, 256, 512)):
        say(task=task, arm=f"{K} bits", rules=n, held=acc(m, X[b], y[b]), train=acc(m, X[a], y[a]), s=round(time.time() - t, 1), longest=max(len(r[0]) for r in m["rules"]))
if __name__ == "__main__":
    for x in sys.argv[1:]:
        task, what = x.split(":"); go(task, what if what == "base" else int(what))
