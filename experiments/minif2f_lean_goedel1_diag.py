"""P34: why did Goedel-Prover-V2-8B's complete amc12a_2019_p21 proof score 0 in 3.95 s (minif2f_lean_goedel1, run 48240895755)?"""
import json, os, re, shutil, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minif2f_lean_goedel1 as G, minif2f_lean_spoof4 as K, minif2f_lean_task as T  # noqa: E402

ROOT = T.ROOT
NAME = "amc12a_2019_p21"
# Lean's messages that say a name the proof uses does not exist in this Lean/Mathlib
MISSING = re.compile(r"unknown (identifier|constant|namespace|tactic)|invalid field|deprecated", re.I)
PLAN = ("Why: minif2f_lean_goedel1 (run 48240895755) failed with its controls right: the one complete model proof, for "
        "amc12a_2019_p21 (4,599 chars), scored 0 in 3.95 s, and score() keeps no compiler message. Hypothesis: a "
        "version mismatch (Goedel-Prover-V2 was trained against an older Lean and Mathlib; the checker runs Lean 4.27, "
        "and Mathlib renames and removes lemmas). Method: the same frozen proof (G.DATA, sha256 checked) is composed "
        "with the trusted statement exactly as score() does and compiled by phase 1's own command in the same jail; "
        "Lean's output is recorded (last 4,000 characters, untrusted text, never used to grant anything) and each error "
        "message is classed: 'missing name' (unknown identifier, constant, namespace or tactic, invalid field, "
        "deprecated) or 'other'. Rule, fixed before the run: invalid if the build fails, the data's sha256 differs or "
        "the proof can not be extracted; if the proof compiles (exit 0), fails ('compiled, so phase 2 rejected it: not a "
        "compile error'); else holds (mismatch supported) if at least one error is a missing name, fails if every error "
        "is another kind. Reported: exit code, error counts by class, the first 10 error lines.")


def classify(output):
    errs = [l for l in output.splitlines() if re.search(r"\berror\b", l)]
    missing = [l for l in errs if MISSING.search(l)]
    return {"errors": len(errs), "missing_name": len(missing), "other": len(errs) - len(missing), "first": errs[:10]}


def run():
    with open(G.DATA, "rb") as fh:
        raw = fh.read()
    if G.hashlib.sha256(raw).hexdigest() != G.SHA256:
        return {"error": "frozen data's sha256 differs"}
    out = next((o["output"] for o in json.loads(raw) if o["name"] == NAME), None)
    proof = G.body(out or "", NAME)
    if not proof:
        return {"error": "proof not extracted"}
    npd = tempfile.mkdtemp(prefix="np-")
    T.sh(sys.executable, "-m", "pip", "install", "-q", "--target", npd, "--break-system-packages", T.NUMPY)
    sys.path[:0] = [npd, os.path.join(ROOT, "tasks"), os.path.join(ROOT, "tasks", "minif2f_lean")]
    import build as B, lean_source as S
    built = tempfile.mkdtemp(prefix="built-")
    try:
        B.build_minif2f_lean(built)
        if not (os.path.exists("/usr/bin/valgrind") and os.path.exists("/usr/bin/bwrap")):
            T.sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "update", "-qq")
            T.sh("sudo", "apt-get", "-o", "Acquire::Retries=5", "install", "-y", "-qq", "valgrind", "bubblewrap")
        T.sh("sudo", "sysctl", "-q", "-w", "kernel.apparmor_restrict_unprivileged_userns=0")
        C = K.lean_check()
        tools = C.get_tools()
        J = C.ensure_jail()
    except BaseException as e:
        return {"error": f"task or checker not built: {e}"}
    stmt = {r[0]: r for r in S.statements(os.path.join(S.PROJECT, S.SPLITS["dev"]))}[NAME][1]
    composed = C.compose(stmt, proof)
    if composed is None:
        return {"error": "compose() refused the proof (a command word): score 0 came from the word filter"}
    box = tempfile.mkdtemp(prefix="diag-")
    try:
        os.mkdir(os.path.join(box, "jail"))
        with open(os.path.join(box, "jail", "sub.lean"), "w", encoding="utf-8") as fh:
            fh.write(composed[0])
        cmd, binds = C.phase1_command(tools)
        r = J.jail(cmd, [(os.path.join(box, "jail"), "/w", True)] + binds, C.ITEM_TIMEOUT, cwd="/w", seccomp=False,
                   limits=C._lean_limits())
        text = "".join(x.decode(errors="replace") if isinstance(x, bytes) else str(x or "") for x in (r.stdout, r.stderr))
    finally:
        shutil.rmtree(box, ignore_errors=True)
    return dict(classify(text), exit=r.returncode, output_tail=text[-4000:], proof_chars=len(proof))


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    if result["exit"] == 0:
        return {"verdict": "fails", "why": "compiled, so phase 2 (SafeVerify) rejected it: not a compile error"}
    if result["missing_name"] >= 1:
        return {"verdict": "holds", "why": f"{result['missing_name']} of {result['errors']} errors are missing names "
                                           f"(version mismatch supported): {result['first'][:3]}"}
    return {"verdict": "fails", "why": f"{result['errors']} errors, none a missing name: {result['first'][:3]}"}
