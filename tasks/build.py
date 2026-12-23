"""Build every task's splits as record files (runner/CONTRACT.md).

python3 tasks/build.py OUT_DIR [--cache DIR] [--only NAME ...]

Writes OUT_DIR/<task>/{train,dev,test}.{in,key} and OUT_DIR/<task>/manifest.json (sha256 of each file, item counts).
The label tasks reuse transfer/tasks.py's pinned downloads and byte encodings:
  optdigits: train = first 75% of optdigits.tra, dev = last 25% (loop.py's dev split), test = optdigits.tes;
  text, adult: train and dev = the first 80% and last 20% of transfer's training items, test = transfer's eval items
    (step 1 reported on them with nothing tuned; they are test from here on, behind the gate).
sat: planted random 3-SAT, generated here from fixed seeds; no download, no key (the checker verifies).
Deterministic: the same inputs give the same bytes; check_built() compares them with the cards' "data" digests.
"""
import argparse, hashlib, json, os, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "transfer"))
sys.path.insert(0, os.path.join(REPO, "runner"))
import records  # noqa: E402
import tasks as T  # noqa: E402  (transfer/tasks.py)
sys.path.insert(0, HERE)
import drift  # noqa: E402  (tasks/drift.py)
import anomaly  # noqa: E402  (tasks/anomaly.py)

OPTDIGITS_TES = ("loop/task/optdigits.tes", "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8")
ANOMALY = dict(seed=2027, n=8000, length=64, rate=0.1)   # queue P3/K192: iid windows, rows 0-3999 train, 4000-5999 dev, rest test
DRIFT = dict(seed=2026, n=8000, dim=16, segments=4)   # queue K88: stream order kept, train blocks 0-1, dev 2, test 3
SAT = dict(n=50, ratio=4.2, k=3, seeds={"train": 101, "dev": 102, "test": 103},
           counts={"train": 100, "dev": 200, "test": 200})
DEFAULT_ONLY = ["optdigits", "text", "adult", "sat", "drift", "anomaly"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def save(out, name, splits):
    """splits: {split: (inputs list[bytes], keys list[bytes])}"""
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    man = {"task": name, "files": {}, "items": {}}
    for s, (ins, keys) in splits.items():
        assert len(ins) == len(keys)
        for ext, recs in (("in", ins), ("key", keys)):
            p = os.path.join(d, f"{s}.{ext}")
            records.write(p, recs)
            man["files"][f"{s}.{ext}"] = sha(p)
        man["items"][s] = len(ins)
    json.dump(man, open(os.path.join(d, "manifest.json"), "w"), indent=1, sort_keys=True)


def from_transfer(tmp, name):
    d = os.path.join(tmp, name)
    card = json.load(open(os.path.join(d, "card.json")))
    rd = lambda f: np.fromfile(os.path.join(d, f), dtype=np.uint8)
    X, y = rd("train.x").reshape(-1, card["d"]), rd("train.y")
    EX, ey = rd("eval.x").reshape(-1, card["d"]), rd("eval.y")
    return X, y, EX, ey


def label_splits(X, y, cut, TX, ty):
    rec = lambda A, b: ([bytes(r) for r in A], [bytes([int(v)]) for v in b])
    return {"train": rec(X[:cut], y[:cut]), "dev": rec(X[cut:], y[cut:]), "test": rec(TX, ty)}


def build_label(out, cache, only):
    with tempfile.TemporaryDirectory() as tmp:
        if "optdigits" in only:
            T.optdigits(tmp, cache)
            X, y, EX, ey = from_transfer(tmp, "optdigits")   # transfer's train/eval = loop's train/dev
            path = os.path.join(REPO, OPTDIGITS_TES[0])
            if sha(path) != OPTDIGITS_TES[1]:
                sys.exit("optdigits.tes: sha256 does not match the pin")
            tes = np.loadtxt(path, delimiter=",", dtype=np.int64)
            AX, Ay = np.concatenate([X, EX]), np.concatenate([y, ey])
            save(out, "optdigits", label_splits(AX, Ay, len(X), tes[:, :64].astype(np.uint8), tes[:, 64]))
        for name, fn in (("text", T.text), ("adult", T.adult)):
            if name in only:
                fn(tmp, cache)
                X, y, EX, ey = from_transfer(tmp, name)
                save(out, name, label_splits(X, y, len(X) * 4 // 5, EX, ey))


def planted_3sat(rng, n, m):
    """One satisfiable instance: a hidden assignment, and m clauses of 3 distinct variables it satisfies."""
    truth = rng.integers(0, 2, n)
    clauses = []
    while len(clauses) < m:
        v = rng.choice(n, 3, replace=False)
        s = rng.integers(0, 2, 3)          # 1 = positive literal
        if any((truth[v[i]] == 1) == (s[i] == 1) for i in range(3)):
            clauses.append([int(v[i] + 1) * (1 if s[i] else -1) for i in range(3)])
    lits = np.array(clauses, dtype=np.int8).ravel()
    return bytes([n, m % 256, m // 256]) + lits.tobytes()


def build_sat(out):
    n, m = SAT["n"], int(round(SAT["n"] * SAT["ratio"]))
    splits = {}
    for s in ("train", "dev", "test"):
        rng = np.random.default_rng(SAT["seeds"][s])
        ins = [planted_3sat(rng, n, m) for _ in range(SAT["counts"][s])]
        splits[s] = (ins, [b""] * len(ins))
    save(out, "sat", splits)


def build_drift(out):
    """Drifting stream (tasks/drift.py), split in stream order and never shuffled: train = blocks 0-1, dev = block 2,
    test = block 3, so dev and test come from rules train never saw (queue P3, K88)."""
    X, y, _ = drift.generate(DRIFT["seed"], DRIFT["n"], DRIFT["dim"], DRIFT["segments"])
    b = DRIFT["n"] // DRIFT["segments"]
    rec = lambda A, v: ([bytes(r) for r in A], [bytes([int(t)]) for t in v])
    save(out, "drift", {"train": rec(X[:2 * b], y[:2 * b]), "dev": rec(X[2 * b:3 * b], y[2 * b:3 * b]),
                        "test": rec(X[3 * b:], y[3 * b:])})


def build_anomaly(out):
    """Anomaly windows (tasks/anomaly.py, K192): rows are independent, so the split is by row order: train 4000,
    dev 2000, test 2000. One byte per sample in, the label (1 = an injected anomaly) as the key."""
    X, y = anomaly.generate(ANOMALY["seed"], ANOMALY["n"], ANOMALY["length"], ANOMALY["rate"])
    rec = lambda A, v: ([bytes(r) for r in A], [bytes([int(t)]) for t in v])
    save(out, "anomaly", {"train": rec(X[:4000], y[:4000]), "dev": rec(X[4000:6000], y[4000:6000]),
                          "test": rec(X[6000:], y[6000:])})


def build_minif2f(out, cache, with_verifier=True):
    """queue K123: miniF2F's Metamath statements (openai 4e433ff; 2 not well-formed left out), dev = its valid split,
    test = its test split, train = set.mm's proved theorems (K128); each input is the statement with its proof replaced by '?', keys are
    empty (the checker verifies). with_verifier also puts set.mm and metamath-knife in tasks/minif2f/source.CACHE for
    check.py (needs cargo)."""
    sys.path.insert(0, os.path.join(HERE, "minif2f"))
    import source as M, train_split as TS
    rows = M.statements(cache)
    # K128: train = set.mm's own proved theorems, minus any whose conclusion is a miniF2F conclusion
    concl = {TS.conclusion(r[1]) for sp in rows.values() for r in sp}
    tr_in, tr_key, _ = TS.build(open(M.setmm(), encoding="utf-8").read(), concl)
    splits = {"train": (tr_in, tr_key),
              "dev": ([r[1].encode() for r in rows["valid"]], [b""] * len(rows["valid"])),
              "test": ([r[1].encode() for r in rows["test"]], [b""] * len(rows["test"]))}
    save(out, "minif2f", splits)
    if with_verifier:
        M.verifier()


def build_minif2f_lean(out, with_toolchain=True):
    """queue P34: miniF2F's Lean 4 statements (google-deepmind/miniF2F f0a20e1), dev = Valid.lean (256), test =
    Test.lean (244), no train items (Mathlib is the knowledge); each input is a self-contained Lean file ending in
    '  sorry', keys are empty (the checker elaborates). with_toolchain also sets up elan, Mathlib's cache, the
    imports and SafeVerify's safe_verify binary (K147: GasStationManager/SafeVerify at its pinned commit, built with the
    same Lean 4.27 toolchain, refused if its lean-toolchain differs) in tasks/minif2f_lean/lean_source.CACHE for check.py."""
    sys.path.insert(0, os.path.join(HERE, "minif2f_lean"))
    import lean_source as LS
    LS.checkout()
    rows = {sp: LS.statements(os.path.join(LS.PROJECT, f)) for sp, f in LS.SPLITS.items()}
    splits = {"train": ([], [])}
    for sp, r in rows.items():
        splits[sp] = ([x[1].encode() for x in r], [b""] * len(r))
    save(out, "minif2f_lean", splits)
    if with_toolchain:
        LS.setup()
        if not os.access(LS.SAFE_VERIFY, os.X_OK):   # check.py's phase 2 cannot run without it
            raise SystemExit(f"safe_verify is not built at {LS.SAFE_VERIFY}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cache", default=os.path.join(REPO, "transfer", ".cache"))
    ap.add_argument("--only", nargs="*", default=DEFAULT_ONLY)
    a = ap.parse_args()
    build_label(a.out, a.cache, set(a.only))
    if "sat" in a.only:
        build_sat(a.out)
    if "drift" in a.only:
        build_drift(a.out)
    if "anomaly" in a.only:   # default since K364: anomaly_baseline held (run 50355254700)
        build_anomaly(a.out)
    if "minif2f" in a.only:   # not in the default list: it needs cargo to build the verifier
        build_minif2f(a.out, a.cache)
    if "minif2f_lean" in a.only:   # not in the default list: it installs a Lean toolchain and Mathlib's cache
        build_minif2f_lean(a.out)
    bad = []
    for name in a.only:
        man = json.load(open(os.path.join(a.out, name, "manifest.json")))
        card = json.load(open(os.path.join(HERE, name, "card.json")))
        if card.get("data") and card["data"] != man["files"]:
            bad.append(name)
        print(name, man["items"])
    if bad:
        sys.exit(f"built data differs from the card's pinned digests: {bad}")


if __name__ == "__main__":
    main()
