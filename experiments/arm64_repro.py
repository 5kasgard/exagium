"""K173: retrain runner candidates on this host and compare their weights with Q55's x86 digests."""
import importlib.util, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PLAN = ("Retrain every runner candidate twice on this host with OpenBLAS auto, sha256 each weights file, "
        "and compare it with the x86 weights digest recorded by Q55. Rule fixed before running: invalid if any "
        "candidate lacks an x86 digest or either rep; holds only if all three digests agree per candidate; "
        "otherwise fails, naming the mismatched candidates.")


def _is_sha(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _q55_result():
    paths = [os.environ.get("Q55_X86_JSON"), os.path.join(ROOT, "runner", "q55_x86.json"),
             os.path.join(ROOT, "runner", "q55.json"), os.path.join(HERE, "q55_x86.json")]
    for p in paths:
        if p and os.path.exists(p):
            return json.load(open(p))
    raise FileNotFoundError("Q55 x86 weights JSON not found; set Q55_X86_JSON")


def run():
    q = _q55_result()
    task = q["task"]
    built = os.environ.get("BUILT", os.path.join(ROOT, "built"))
    task_dir = os.path.join(built, task)
    card = os.path.join(ROOT, "tasks", task, "card.json")
    spec = importlib.util.spec_from_file_location("q55", os.path.join(ROOT, "runner", "q55.py"))
    q55 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q55)
    weights = q.get("weights", {})
    out = {}
    for cand in q55.CANDS:
        reps = []
        for _ in range(2):
            h, _ = q55.train(cand, task_dir, card, "auto")
            reps.append(h if _is_sha(h) else None)
        x86 = weights.get(cand + "/auto")
        if not _is_sha(x86):
            x86 = next((v for k, v in weights.items() if k.startswith(cand + "/") and _is_sha(v)), None)
        out[cand] = [reps[0], reps[1], x86]
    return out


def rule(result):
    if not isinstance(result, dict) or not result:
        return {"verdict": "invalid", "why": "no candidates"}
    bad = []
    for cand, v in result.items():
        if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(_is_sha(x) for x in v):
            return {"verdict": "invalid", "why": f"{cand}: missing digest or rep"}
        if not (v[0] == v[1] == v[2]):
            bad.append(cand)
    if bad:
        return {"verdict": "fails", "why": "mismatched: " + ", ".join(bad)}
    return {"verdict": "holds", "why": "all digests match"}
