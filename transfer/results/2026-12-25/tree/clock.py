"""Native time of the three families with the repaired clock, on held-out TRAINING rows; no eval item is read.

python3 clock.py TASKS_DIR WORK_DIR OUT_JSON      TASKS_DIR as transfer/tasks.py builds it

80% of the training rows (seed 382) to learn from, seed 1 of each family, the generic programs and own.py's. Rows for the timing are drawn at
random from the other 20%, so that a branch predictor finds no order to learn. Each of 7 rounds runs every program in a fresh order on one CPU.
"""
import json, os, random, subprocess, sys

import numpy as np

T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, T)
import families, meter  # noqa: E402

tasks, work, out = sys.argv[1:]
res, order, cpu = {}, random.Random(1), sorted(os.sched_getaffinity(0))[-1]
for task, items in ("adult", 3_000_000), ("text", 1_500_000):
    d = os.path.join(work, task)
    os.makedirs(d + "/w")
    card = json.load(open(f"{tasks}/{task}/card.json"))
    X = np.fromfile(f"{tasks}/{task}/train.x", np.uint8).reshape(-1, card["d"])
    y = np.fromfile(f"{tasks}/{task}/train.y", np.uint8)
    p = np.random.default_rng(382).permutation(len(y))
    a, b = np.sort(p[:len(y) * 8 // 10]), np.sort(p[len(y) * 8 // 10:])
    for name, v in ("train.x", X[a]), ("train.y", y[a]), ("eval.x", X[b]), ("eval.y", y[b]):      # "eval": the held-out training rows
        v.tofile(f"{d}/{name}")
    json.dump(dict(card, n_train=len(a), n_eval=len(b)), open(d + "/card.json", "w"))
    X[b][np.random.default_rng(7).integers(0, len(b), items)].tofile(d + "/clock.x")
    for f in "linear", "mlp16", "tree":
        with open(f"{d}/w/{f}-s1.json", "w") as log:
            subprocess.run([sys.executable, "-I", T + "/families.py", d, f, "1", f"{d}/w/{f}-s1.bin"], check=True, stdout=log)
    subprocess.run([sys.executable, "-I", T + "/own.py", d + "/w"], check=True)
    for c in "table", "tree":
        subprocess.run(["gcc", "-O2", "-std=c11", "-ffp-contract=off", f"{T}/infer_{c}.c", "-o", f"{d}/w/infer_{c}"], check=True)
    names = ["linear", "mlp16", "tree", "linear.own", "mlp16.own", "tree.own"]
    got = {f: [] for f in names}
    for _ in range(7):
        order.shuffle(names)
        for f in names:
            n, w = items if f.endswith(".own") else items // 5, f"{d}/w/{f}-s1"
            prog = w + ".exe" if f.endswith(".own") else f"{d}/w/{meter.program(f)}"
            t0, tn = (meter.wall_ns(prog, w + ".bin", d + "/clock.x", k, cpu) for k in (0, n))
            got[f].append(round((tn - t0) / n, 2))
    res[task] = got
json.dump(dict(host=meter.cpu_model(), ns_per_item=res), open(out, "w"), indent=1, sort_keys=True)
for task in res:
    for f, v in sorted(res[task].items()):
        print(f"{task:6s} {f:11s} ns per item: median {np.median(v):7.1f}   lowest {min(v):7.1f}   highest {max(v):7.1f}")
