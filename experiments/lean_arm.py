"""K127/K131/K132: is a Lean arm worth adding? Stage A: setup cost; stage B: do the statements elaborate?"""
import os, re, shutil, subprocess, tempfile, time

SPLITS = {"valid": "MiniF2F/Valid.lean", "test": "MiniF2F/Test.lean"}
MINIF2F = ("https://github.com/google-deepmind/miniF2F", "f0a20e14c1eeccd859d51bb4c2b3ee487889c303")   # Lean 4.27, Mathlib via formal_conjectures
ELAN = "https://raw.githubusercontent.com/leanprover/elan/v4.5.0/elan-init.sh"
NEED = 200                 # statements that must elaborate per split
COLD_MIN = 30              # experiment.yml's run job has 60 minutes (timeout-minutes: 60); half is left for stage B
CACHE_GIB = 5              # half of GitHub's 10 GB Actions cache quota per repository (docs; one Lean project on CI hit about 4 GB)

PLAN = ("Question (K127, owner 2026-12-02: a Lean arm for proof tasks if the data supports it): what does a Lean arm cost "
        "on the Forge's CI, and do miniF2F's Lean statements elaborate there? Why Lean: on miniF2F, GPT-f reached Pass@1 "
        "1.0% (valid) in Metamath but 23.9% in Lean, where the deterministic tidy baseline alone reached 16.8% (arXiv "
        "2109.00110): Lean's automation is where proving gets traction, Metamath's cheap exact checking is the other arm. "
        "Method, one experiment job: install elan, clone google-deepmind/miniF2F f0a20e1 (the AlphaProof evaluation's "
        "fork; Lean 4.27; its own CI builds on GitHub Actions), fetch Mathlib's prebuilt cache, build the imports; time "
        "it all (cold setup) and measure the cache's bytes (stage A). Then elaborate Valid.lean and Test.lean (every "
        "statement closed with 'sorry') and count statements with no error attributed to their lines (stage B). Rule, "
        "fixed before the run (changed from PR #315's draft before any run: a cached start cannot be measured inside "
        "one experiment job without a workflow change, so the gate is the cold setup, which needs none): holds if cold "
        "setup is at most 30 minutes, the cache at most 5 GiB, and at least 200 statements elaborate in each split. "
        "Fails otherwise (stage B is skipped when stage A fails). Invalid if a tool cannot be fetched or built.")


def sh(cmd, cwd=None, env=None, timeout=3000):
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, shell=isinstance(cmd, str))


def du(*paths):
    return sum(os.path.getsize(os.path.join(d, f)) for p in paths if os.path.exists(p)
               for d, _, fs in os.walk(p) for f in fs if not os.path.islink(os.path.join(d, f)))


def theorem_lines(path):
    """-> [(name, first line, last line)] of each top-level theorem in a file."""
    lines = open(path, encoding="utf-8").read().splitlines()
    starts = [(i + 1, m.group(1)) for i, l in enumerate(lines) if (m := re.match(r"theorem\s+(\S+)", l))]
    return [(n, s, (starts[k + 1][0] - 1) if k + 1 < len(starts) else len(lines)) for k, (s, n) in enumerate(starts)]


def failed_theorems(output, spans, fname):
    """Theorems with an error reported on one of their lines (Lean prints 'FILE:LINE:COL: error: ...')."""
    bad = set()
    for m in re.finditer(re.escape(fname) + r":(\d+):\d+: error", output):
        ln = int(m.group(1))
        for n, s, e in spans:
            if s <= ln <= e:
                bad.add(n)
    return bad


def run():
    home = tempfile.mkdtemp(prefix="lean-")
    env = dict(os.environ, ELAN_HOME=os.path.join(home, "elan"))
    env["PATH"] = os.path.join(env["ELAN_HOME"], "bin") + os.pathsep + env["PATH"]
    t0 = time.time()
    r = sh(f"curl -sSfL {ELAN} | sh -s -- -y --no-modify-path --default-toolchain none", env=env)
    if r.returncode:
        return {"error": "elan not installed: " + r.stderr[-300:]}
    src = os.path.join(home, "miniF2F")
    if sh(["git", "clone", "-q", MINIF2F[0], src]).returncode or sh(["git", "-C", src, "checkout", "-q", MINIF2F[1]]).returncode:
        return {"error": "miniF2F not fetched"}
    steps = {}
    for name, cmd in (("cache_get", ["lake", "exe", "cache", "get"]), ("build_imports", ["lake", "build", "MiniF2F.ProblemImports"])):
        t = time.time(); r = sh(cmd, cwd=src, env=env); steps[name] = round((time.time() - t) / 60, 2)
        if r.returncode:
            return {"error": f"{name} failed: " + (r.stdout + r.stderr)[-400:], "steps_min": steps}
    out = {"stage": "A", "setup_cold_min": round((time.time() - t0) / 60, 2), "steps_min": steps,
           "cache_bytes": du(os.path.join(src, ".lake"), os.path.join(env["ELAN_HOME"]), os.path.expanduser("~/.cache/mathlib")),
           "disk_free_gib": round(shutil.disk_usage(home).free / 2**30, 1)}
    if out["setup_cold_min"] > COLD_MIN or out["cache_bytes"] > CACHE_GIB * 2**30:
        return out
    out["stage"] = "B"
    for split, f in SPLITS.items():
        spans = theorem_lines(os.path.join(src, f))
        t = time.time(); r = sh(["lake", "env", "lean", f], cwd=src, env=env); sec = time.time() - t
        bad = failed_theorems(r.stdout + r.stderr, spans, f)
        out[split] = {"total": len(spans), "elaborated": len(spans) - len(bad), "exit": r.returncode,
                      "sec_per_statement": round(sec / max(len(spans), 1), 3), "failed": sorted(bad)[:20]}
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    bad = []
    if result["setup_cold_min"] > COLD_MIN:
        bad.append(f"cold setup {result['setup_cold_min']} min > {COLD_MIN}")
    if result["cache_bytes"] > CACHE_GIB * 2**30:
        bad.append(f"cache {result['cache_bytes'] / 2**30:.1f} GiB > {CACHE_GIB}")
    if result.get("stage") == "B":
        for split in SPLITS:
            n = result[split]["elaborated"]
            if n < NEED:
                bad.append(f"{split}: {n} statements elaborate < {NEED}")
    if bad:
        return {"verdict": "fails", "why": "; ".join(bad)}
    return {"verdict": "holds", "why": f"cold setup {result['setup_cold_min']} min, cache {result['cache_bytes'] / 2**30:.1f} GiB, "
                                       f"valid {result['valid']['elaborated']}, test {result['test']['elaborated']} elaborate"}
