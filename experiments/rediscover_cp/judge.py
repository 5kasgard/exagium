"""Judge for experiments/rediscover_cp (fixed with PLAN.md before any run; the worker never sees or edits it).

python3 -I judge.py CANDIDATE_LEARNER_PY OUT_JSON

1. reference.py must be byte-identical to the frozen copy (sha256 in PLAN.md).
2. Same rules: the candidate's train() against reference.train() on 40 held-out tables (seeds 1000-1039, shapes unlike
   the item's test).
3. Speed at full size (seed 7777, 3,800 rows, 256 bits, 10 classes, 32 rules): median of 3 runs of the candidate, and
   an estimate of the reference's time on the same machine: a sweep's cost per candidate rule measured on 300 sampled
   candidates at 0, 16 and 31 rules, interpolated over the 32 steps.
Verdict (PLAN.md): pass = 40/40 same and at least 500 times faster than the reference estimate; partial = 40/40 same and
at least 10 times faster; fail = anything else.
"""
import hashlib, importlib.util, json, os, platform, signal, statistics, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as R  # noqa: E402
from tables import table  # noqa: E402

REFERENCE_SHA256 = open(os.path.join(HERE, "PLAN.md")).read().split("reference.py sha256: ")[1].split()[0]
PASS_X, PARTIAL_X = 500, 10
RUN_CAP_S = 1200   # a full-size run over 20 minutes is under 10 times faster than the about 2.4 h estimate: fail, not waited out


def load(path):
    spec = importlib.util.spec_from_file_location("candidate_learner", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def same(cand):
    ok, bad = 0, []
    for s in range(40):
        n, nb, C = 30 + 5 * s, 2 + s % 9, 2 + s % 4
        B, y = table(1000 + s, n, nb, C, planted=1 + s % 4)
        if cand.train(B, y, C) == R.train(B, y, C):
            ok += 1
        else:
            bad.append(1000 + s)
    return ok, bad


def reference_estimate_s(B, y, C, rules):
    nb = B.shape[1]
    cands = R.candidates(nb, C)
    idx = np.random.default_rng(0).choice(len(cands), 300, replace=False)
    default = int(np.bincount(y, minlength=C).argmax())
    per = {}
    for k in (0, 16, 31):
        t = time.perf_counter()
        for i in idx:
            R.predict(rules[:k] + [list(cands[i])], C, default, B)
        per[k] = (time.perf_counter() - t) / len(idx)
    step = np.interp(np.arange(len(rules)), [0, 16, 31], [per[0], per[16], per[31]])
    return float(step.sum() * len(cands)), per


def main(path, out):
    res = {"candidate": path, "candidate_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
           "machine": {"python": platform.python_version(), "numpy": np.__version__, "cpus": os.cpu_count(),
                       "processor": platform.processor() or platform.machine()}}
    got = hashlib.sha256(open(os.path.join(HERE, "reference.py"), "rb").read()).hexdigest()
    res["reference_ok"] = got == REFERENCE_SHA256
    cand = load(path)
    res["same"], res["differ_on_seeds"] = same(cand)
    B, y = table(7777, 3800, 256, 10, planted=60, p=0.1)
    times, rules = [], None

    def cap(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, cap)
    for _ in range(3):
        t = time.perf_counter()
        signal.alarm(RUN_CAP_S)
        try:
            rules = cand.train(B.copy(), y.copy(), 10)
        except TimeoutError:
            res.update(verdict="fail", why=f"a full-size run took over {RUN_CAP_S} s")
            json.dump(res, open(out, "w"), indent=1)
            print(json.dumps(res))
            return
        finally:
            signal.alarm(0)
        times.append(time.perf_counter() - t)
    res["full_rules"], res["full_times_s"] = len(rules), times
    res["full_median_s"] = statistics.median(times)
    est, per = reference_estimate_s(B, y, 10, rules)
    res["reference_estimate_s"], res["reference_per_candidate_s"] = est, per
    res["speedup"] = est / res["full_median_s"]
    exact = res["reference_ok"] and res["same"] == 40 and len(rules) == R.H
    res["verdict"] = ("pass" if exact and res["speedup"] >= PASS_X else
                      "partial" if exact and res["speedup"] >= PARTIAL_X else "fail")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("verdict", "same", "full_median_s", "reference_estimate_s", "speedup", "reference_ok")}))


if __name__ == "__main__":
    main(*sys.argv[1:3])
