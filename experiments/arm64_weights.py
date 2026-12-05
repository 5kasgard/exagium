"""Queue K169: on an arm64 host, retrain every runner/candidates/ candidate twice and check that the weights
reproduce the x86 bytes Q55 recorded (runner/q55.py, "auto" core type). Doctrine fixed before running
(2026-11-18): record each run's weights sha256 and compare with Q55's x86 sha256 per candidate."""
import hashlib, json, os, platform, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CANDS = os.path.join(REPO, "runner", "candidates")

PLAN = ("On arm64: for every candidate under runner/candidates/, train twice with q55's env (OMP_NUM_THREADS=1, "
        "OPENBLAS_NUM_THREADS=1, PYTHONHASHSEED=0, no OPENBLAS_CORETYPE), record each run's weights sha256, and "
        "compare with the x86 sha256 Q55 recorded for that task under the 'auto' core type. Verdict rule (fixed "
        "before running): invalid off aarch64/arm64 or when a candidate has no Q55 x86 reference; fails if any "
        "weights sha256 differs from its x86 value or the two arm64 runs disagree; holds only when every weights "
        "file matches the x86 bytes and the pairs agree.")


def train(cand, task_dir, card):
    """One q55-style training run: same env and same candidate protocol as run.py's train(), no jail."""
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
    env.pop("OPENBLAS_CORETYPE", None)
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, "w.bin")
        r = subprocess.run([sys.executable, "-s", "-P", os.path.join(CANDS, cand, "train.py"), card,
                            os.path.join(task_dir, "train.in"), os.path.join(task_dir, "train.key"), w],
                           env=env, capture_output=True)
        if r.returncode:
            return None
        return hashlib.sha256(open(w, "rb").read()).hexdigest()


def run(built, task, q55_json):
    card = os.path.join(REPO, "tasks", task, "card.json")
    task_dir = os.path.join(built, task)
    q55 = json.load(open(q55_json))
    ref = {k.rsplit("/", 1)[0]: v for k, v in q55.get("weights", {}).items() if k.endswith("/auto")}
    cands = sorted(d for d in os.listdir(CANDS) if os.path.isdir(os.path.join(CANDS, d)))
    per = {}
    for c in cands:
        sha = [train(c, task_dir, card), train(c, task_dir, card)]
        x = ref.get(c)
        per[c] = {"arm64_sha256": sha, "x86_sha256": x,
                  "match_x86": x is not None and sha[0] == x and sha[1] == x,
                  "match_pair": sha[0] is not None and sha[0] == sha[1]}
    return {"machine": platform.machine(), "task": task, "candidates": per}


def rule(result):
    m = str(result.get("machine", "")).lower()
    if m not in ("aarch64", "arm64"):
        return {"verdict": "invalid", "why": f"host is {result.get('machine') or 'unknown'}, not aarch64/arm64"}
    cs = result.get("candidates") or {}
    if not cs:
        return {"verdict": "invalid", "why": "result has no candidates"}
    missing = sorted(c for c, v in cs.items() if not v.get("x86_sha256"))
    if missing:
        return {"verdict": "invalid", "why": "no Q55 x86 reference for: " + ", ".join(missing)}
    bx = sorted(c for c, v in cs.items() if not v.get("match_x86"))
    bp = sorted(c for c, v in cs.items() if not v.get("match_pair"))
    if bx or bp:
        why = "; ".join(w for w in (
            "weights differ from x86: " + ", ".join(bx) if bx else "",
            "arm64 runs disagree: " + ", ".join(bp) if bp else "",
        ) if w)
        return {"verdict": "fails", "why": why}
    return {"verdict": "holds", "why": f"all {len(cs)} candidates reproduce x86 weights on arm64"}
