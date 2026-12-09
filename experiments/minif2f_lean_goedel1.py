"""P34: does any proof Goedel-Prover-V2-8B wrote on Kaggle's free T4s pass the K147 two-phase checker?"""
import hashlib, json, os, re, shutil, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minif2f_lean_spoof4 as K, minif2f_lean_task as T  # noqa: E402

ROOT = T.ROOT
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "goedel_prover_v2_8b_kaggle_48214872850.json")
SHA256 = "b58e86475f1cde6d7fe6d481babaa10d97f68076b58500af61fca64f49aefd5d"   # router-runs kaggle/prover_timing/48214872850
PLAN = ("Why: P34's rule keeps the Lean domain if a free model's proofs check. Kaggle run 48214872850 (kaggle.yml, job "
        "prover_timing; T4 x2, fp16, transformers 5.20.2; vLLM did not start) gave Goedel-Prover-V2-8B (Apache-2.0) two "
        "attempts on fixed miniF2F dev statements at 8,192 new tokens: amc12a_2019_p21 ended with a lean4 block after "
        "6,068 tokens (895 s); mathd_numbertheory_24.variants.digits hit the cap (1,367 s) with no proof. Method: the "
        "frozen outputs (experiments/data, sha256 above) are checked as they are; from each output's last lean4 block "
        "the proof is the text after the first ':= by' of the theorem with the statement's name, dedented; lemmas the "
        "model put before the theorem are dropped (the checker composes only the trusted statement and the body). Each "
        "body goes through check.py's score() (K147: jailed compile, then SafeVerify against the trusted statement). "
        "Controls on test's mathd_numbertheory_66: its shipped proof must score 1 and 'sorry' 0. Rule, fixed before the "
        "run: invalid if the build fails, the data's sha256 differs or a control is wrong; holds if at least one model "
        "proof scores 1, else fails. Reported: per statement the extracted body's length, whether extraction worked, and "
        "the score. This is one dev statement from one sampled attempt: a first signal, not P34's held-out test.")


def body(output, name):
    """The tactic body after ':= by' of `theorem <name>` in the output's last lean4 block, dedented; None if absent."""
    blocks = re.findall(r"```lean4\n(.*?)```", output, re.S)
    if not blocks:
        return None
    m = re.search(rf"theorem\s+{re.escape(name)}\b.*?:=\s*by\s*\n", blocks[-1], re.S)
    if not m:
        return None
    lines = blocks[-1][m.end():].rstrip().splitlines()
    pad = min((len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0)
    text = "\n".join(l[pad:] for l in lines).strip("\n")
    return text or None


def run():
    with open(DATA, "rb") as fh:
        raw = fh.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        return {"error": "frozen data's sha256 differs"}
    outputs = json.loads(raw)
    npd = tempfile.mkdtemp(prefix="np-")
    T.sh(sys.executable, "-m", "pip", "install", "-q", "--target", npd, "--break-system-packages", T.NUMPY)
    sys.path[:0] = [npd, os.path.join(ROOT, "tasks"), os.path.join(ROOT, "tasks", "minif2f_lean")]
    import build as B, lean_source as S
    built = tempfile.mkdtemp(prefix="built-")
    t0 = time.time()
    try:
        B.build_minif2f_lean(built)
        if not (os.path.exists("/usr/bin/valgrind") and os.path.exists("/usr/bin/bwrap")):
            T.sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "update", "-qq")
            T.sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "install", "-y", "-qq", "valgrind", "bubblewrap")
        T.sh("sudo", "sysctl", "-q", "-w", "kernel.apparmor_restrict_unprivileged_userns=0")
        C = K.lean_check()
        tools = C.get_tools()
        C.ensure_jail()
    except BaseException as e:
        return {"error": f"task or checker not built: {e}"}
    out = {"build_min": round((time.time() - t0) / 60, 2)}
    test = {r[0]: r for r in S.statements(os.path.join(S.PROJECT, S.SPLITS["test"]))}
    dev = {r[0]: r for r in S.statements(os.path.join(S.PROJECT, S.SPLITS["dev"]))}
    work = tempfile.mkdtemp(prefix="g1-")
    a = test["mathd_numbertheory_66"]
    out["controls"] = {"shipped_66": C.score(a[1], a[2].replace(" ; ", "\n"), work, tools),
                       "sorry": C.score(a[1], "sorry", work, tools)}
    out["controls_expected"] = {"shipped_66": 1, "sorry": 0}
    items = {}
    for o in outputs:
        name = o["name"]
        row = dev.get(name)
        b = body(o["output"], name) if row else None
        t = time.time()
        score = C.score(row[1], b, work, tools) if b else 0
        items[f"{o['engine']}:{name}"] = {"in_dev": row is not None, "extracted": b is not None,
                                          "body_chars": len(b) if b else 0, "score": score,
                                          "seconds": round(time.time() - t, 2)}
    shutil.rmtree(work, ignore_errors=True)
    out["items"] = items
    out["proved"] = sum(v["score"] == 1 for v in items.values())
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    c, e = result["controls"], result["controls_expected"]
    wrong = {k: c.get(k) for k in e if c.get(k) != e[k]}
    if wrong:
        return {"verdict": "invalid", "why": f"controls wrong (expected {e}): {wrong}"}
    p, n = result["proved"], len(result["items"])
    if p >= 1:
        return {"verdict": "holds", "why": f"{p} of {n} model outputs pass the K147 checker (controls right)"}
    return {"verdict": "fails", "why": f"0 of {n} model outputs pass the K147 checker (controls right): "
                                       f"{ {k: (v['extracted'], v['score']) for k, v in result['items'].items()} }"}
