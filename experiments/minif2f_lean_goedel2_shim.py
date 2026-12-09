"""P34: do Goedel-Prover-V2-8B's proofs pass the K147 checker once their Lean/Mathlib drift is fixed mechanically?"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minif2f_lean_goedel1 as G, minif2f_lean_spoof4 as K, minif2f_lean_task as T  # noqa: E402

ROOT = T.ROOT
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = {   # frozen model outputs: router-runs kaggle/prover_timing/<run>/proofs.json
    os.path.join(HERE, "data", "goedel_prover_v2_8b_kaggle_48214872850.json"): G.SHA256,
    os.path.join(HERE, "data", "goedel_prover_v2_8b_kaggle_48263621712.json"):
        "73cb5d303091c35915bf1664e1185ae9e715ff6547872ce5714080d6eee1a79a"}
ROUNDS = 3   # compile-and-drop rounds per proof; a guess: each round removes every name Lean reported in that round
# up to the closing quote, so primed Mathlib names (pow_le_pow_left') stay whole (review finding 2)
UNKNOWN = re.compile(r"[Uu]nknown (?:constant|identifier) (?:`([^`]+)`|‘([^’]+)’|'([^'\s]+(?:'+(?=\s|$))?)')")
# lemma lists of tactics where dropping an argument only weakens the tactic (the kernel still checks the result)
# the prefix stops at ';' (so '<;> rw [..]' is never touched) and at a line end; a list may span lines
LISTS = re.compile(r"\b(simp_all|simp|field_simp|norm_num|dsimp|nlinarith|linarith|positivity)\b([^\n\[;]*?)\[([^\]]*)\]")
DEADLINE_S = 45 * 60   # experiment.yml's job cap is 60 min (timeout-minutes: 60); items past this are recorded as skipped
# positive control: a stale name in a simp list that only the shim can remove (raw 0, shimmed 1)
STALE = "have _shim_control : True := by simp [Nat.no_such_lemma_xyz]\n"
BIGOP = re.compile(r"([∑∏])\s*(\w+)\s+in\s+")
PLAN = ("Why: minif2f_lean_goedel1_diag (run 48263618544) held: the Goedel proof of amc12a_2019_p21 fails Lean 4.27 on "
        "Lean/Mathlib drift (an unknown lemma name, the old '∑ k in s' syntax), not visibly on its mathematics. This "
        "asks whether a mechanical modernisation makes the model's proofs pass, which decides whether P34 needs a pinned "
        "older checker or only a shim before scoring. Data: the frozen outputs of Kaggle runs 48214872850 (2 "
        "transformers) and 48263621712 (5 vLLM, 2 transformers), sha256 checked. Each proof is extracted as in "
        "goedel1, scored as it is, then shimmed: '∑ x in s' and '∏ x in s' become '∑ x ∈ s' and '∏ x ∈ s'; then up to "
        "3 rounds of a phase-1 compile in the jail, each dropping every name Lean calls unknown from the lemma lists of "
        "simp, simp_all, field_simp, norm_num, dsimp, nlinarith, linarith and positivity (only weakens a tactic; names "
        "used elsewhere stay, and fail). The shimmed proof then goes through the full score() (compile, then SafeVerify "
        "against the trusted statement). Controls on test's mathd_numbertheory_66: shipped proof 1, 'sorry' 0, and the "
        "shimmed shipped proof 1. Rule, fixed before the run: invalid if the build fails, a sha256 differs or a control "
        "is wrong, plus a positive control: the shipped proof with a stale name in a simp list must score 0 raw and 1 "
        "shimmed (else the shim does not see this Lean's messages, and a 'fails' would mean nothing). Rule, as above: "
        "holds if at least one model proof scores 0 raw and 1 shimmed; fails otherwise. Reported per output: extracted, "
        "contains sorry, raw and shimmed score, names dropped, unknown names left, rounds, last errors; items past a "
        "45-minute deadline are marked skipped. Small sample: 9 outputs of 5 distinct dev statements, of which about 5 "
        "extracted bodies are real candidates (2 contain sorry, 1 does not extract): a direction for P34, not its "
        "held-out test. A 'fails' with unknown names left means drift the shim did not reach, not wrong mathematics.")


def modernise(text):
    return BIGOP.sub(lambda m: f"{m.group(1)} {m.group(2)} ∈ ", text)


def drop(text, names):
    """Remove `names` (also as `← name`) from tactic lemma lists; returns (text, removed names)."""
    removed = set()

    def fix(m):
        items = [x.strip() for x in m.group(3).replace("\n", " ").split(",")]
        keep = [x for x in items if x and x.lstrip("← ").strip() not in names]
        removed.update(x.lstrip("← ").strip() for x in items if x and x.lstrip("← ").strip() in names)
        return f"{m.group(1)}{m.group(2)}[{', '.join(keep)}]" if keep else f"{m.group(1)}{m.group(2).rstrip()}"
    return LISTS.sub(fix, text), removed


def unknown_names(output):
    return {next(g for g in t if g) for t in UNKNOWN.findall(output)}


def errors(output):
    return [l for l in output.splitlines() if re.search(r"\berror\b", l)]


def run():
    outputs = []
    for path, sha in DATA.items():
        with open(path, "rb") as fh:
            raw = fh.read()
        if hashlib.sha256(raw).hexdigest() != sha:
            return {"error": f"frozen data's sha256 differs: {os.path.basename(path)}"}
        run_id = path.rsplit("_", 1)[1].split(".")[0]
        outputs += [dict(o, run=run_id) for o in json.loads(raw)]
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
        J = C.ensure_jail()
    except BaseException as e:
        return {"error": f"task or checker not built: {e}"}

    def compile_only(stmt, proof):
        composed = C.compose(stmt, proof)
        if composed is None:
            return None
        box = tempfile.mkdtemp(prefix="shim-")
        try:
            os.mkdir(os.path.join(box, "jail"))
            with open(os.path.join(box, "jail", "sub.lean"), "w", encoding="utf-8") as fh:
                fh.write(composed[0])
            cmd, binds = C.phase1_command(tools)
            try:
                r = J.jail(cmd, [(os.path.join(box, "jail"), "/w", True)] + binds, C.ITEM_TIMEOUT, cwd="/w",
                           seccomp=False, limits=C._lean_limits())
            except subprocess.TimeoutExpired:   # review finding 1: check.phase1 catches this, so must we
                return "error: phase-1 compile timed out"
            return "".join(x.decode(errors="replace") if isinstance(x, bytes) else str(x or "")
                           for x in (r.stdout, r.stderr))
        finally:
            shutil.rmtree(box, ignore_errors=True)

    def shim(stmt, proof):
        p, dropped, rounds, out = modernise(proof), set(), 0, ""
        for rounds in range(1, ROUNDS + 1):
            out = compile_only(stmt, p)
            if out is None:
                return p, dropped, rounds, ["compose() refused the shimmed proof"], []
            p, gone = drop(p, unknown_names(out))
            dropped |= gone
            if not gone:
                break
        return p, dropped, rounds, errors(out)[:5], sorted(unknown_names(out))

    out = {"build_min": round((time.time() - t0) / 60, 2)}
    test = {r[0]: r for r in S.statements(os.path.join(S.PROJECT, S.SPLITS["test"]))}
    dev = {r[0]: r for r in S.statements(os.path.join(S.PROJECT, S.SPLITS["dev"]))}
    work = tempfile.mkdtemp(prefix="g2-")
    a = test["mathd_numbertheory_66"]
    shipped = a[2].replace(" ; ", "\n")
    stale = STALE + shipped
    out["controls"] = {"shipped_66": C.score(a[1], shipped, work, tools), "sorry": C.score(a[1], "sorry", work, tools),
                       "shimmed_shipped_66": C.score(a[1], shim(a[1], shipped)[0], work, tools),
                       "stale_raw": C.score(a[1], stale, work, tools),
                       "stale_shimmed": C.score(a[1], shim(a[1], stale)[0], work, tools)}
    out["controls_expected"] = {"shipped_66": 1, "sorry": 0, "shimmed_shipped_66": 1, "stale_raw": 0, "stale_shimmed": 1}
    items = {}
    for o in outputs:
        name, row = o["name"], dev.get(o["name"])
        b = G.body(o["output"], name) if row else None
        rec = {"in_dev": row is not None, "extracted": b is not None, "raw": 0, "shimmed": 0,
               "has_sorry": bool(b and re.search(r"\bsorry\b", b))}
        if b and time.time() - t0 > DEADLINE_S:
            rec["skipped"] = "deadline"
        elif b:
            rec["raw"] = C.score(row[1], b, work, tools)
            p, dropped, rounds, last, still = shim(row[1], b)
            rec.update(shimmed=C.score(row[1], p, work, tools), dropped=sorted(dropped), rounds=rounds,
                       last_errors=last, unknown_left=still, changed=p != b)
        items[f"{o['run']}:{o['engine']}:{name}"] = rec
    shutil.rmtree(work, ignore_errors=True)
    out["items"] = items
    out["raw_proved"] = sum(v["raw"] == 1 for v in items.values())
    out["shim_rescued"] = sum(v["raw"] != 1 and v["shimmed"] == 1 for v in items.values())
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    c, e = result["controls"], result["controls_expected"]
    wrong = {k: c.get(k) for k in e if c.get(k) != e[k]}
    if wrong:
        return {"verdict": "invalid", "why": f"controls wrong (expected {e}): {wrong}"}
    n, r, s = len(result["items"]), result["raw_proved"], result["shim_rescued"]
    summary = {k: (v["raw"], v["shimmed"]) for k, v in result["items"].items() if v["extracted"]}
    if s >= 1:
        return {"verdict": "holds", "why": f"the shim rescues {s} of {n} outputs (raw passes: {r}): {summary}"}
    return {"verdict": "fails", "why": f"the shim rescues none of {n} outputs (raw passes: {r}): {summary}"}
