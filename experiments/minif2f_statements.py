"""Are miniF2F's Metamath statements well-formed against a pinned set.mm? (queue K123, step 1)"""
import concurrent.futures as cf, hashlib, json, os, re, subprocess, tempfile, urllib.request

UPSTREAMS = {"openai": ("https://github.com/openai/miniF2F", "4e433ff5cadff23f9911a2bb5bbab2d351ce5554"),
             "facebookresearch": ("https://github.com/facebookresearch/miniF2F", "e4f113090ad82d64f8ce064d2f55b613a9b6bded")}
SETMM = ("https://raw.githubusercontent.com/metamath/set.mm/58e397fb4323ed30244325a266f78e2271fa0956/set.mm",
         "58e397fb4323ed30244325a266f78e2271fa0956")
KNIFE = ("https://github.com/metamath/metamath-knife", "5268bcfccbbea251e9b24568938c184ee17fb604")   # tag v0.3.9
SPLITS = ("valid", "test")
NEED = 200   # per split, of 244

# known answers: a statement every set.mm accepts (a restatement of id), and one whose formula is not a wff
GOOD = "${ k123-good.0 $e |- ph $. k123-good $p |- ph $= ? $. $}"
BAD = "${ k123-bad $p |- ( ph -> ) $= ? $. $}"

PLAN = ("Question: K123's first proof task would use miniF2F's Metamath statements, but upstream ships each one "
        "commented out with a '?' proof, and a Metamath list post (Dec 2022) knew of no check of them; the two upstreams "
        "(openai 4e433ff, facebookresearch e4f1130) differ on 31 of 488 files. Some files are plain, uncommented Metamath (a few with proofs); they are used as they are. Method: for each upstream and split "
        "(valid, test; 244 each), un-escape each statement (inside its $( $) comment, '@' stands for '$'), append it alone "
        "to set.mm pinned at 58e397f, and run metamath-knife built from its v0.3.9 commit with -g -p (check grammar, parse "
        "every statement); no proof is checked, so '?' proofs are not errors. A statement is well-formed if the run's "
        "output and exit equal the run on set.mm alone. Controls, fixed: set.mm alone must give exit 0; a known-good "
        "statement (|- ph from |- ph) must pass and a known-bad one (|- ( ph -> )) must be flagged. Rule, fixed before the "
        "run: holds if, for at least one upstream, at least 200 of 244 statements are well-formed in each split; the "
        "upstream with more well-formed statements is then pinned for the task (ties: facebookresearch, the maintained "
        "fork). Fails otherwise: Metamath miniF2F is dropped as K123's source and another verifier-scored source is "
        "chosen. Invalid if a control fails, or the data or verifier cannot be fetched or built. 200 of 244 (82%) is "
        "chosen so each split keeps at least 200 items, enough to tell candidates 5 points apart (SE at most 0.035).")


LEAN = ("https://raw.githubusercontent.com/google-deepmind/miniF2F",
        "f0a20e14c1eeccd859d51bb4c2b3ee487889c303")
LEAN_SPLITS = {"dev": ("MiniF2F/Valid.lean", 256), "test": ("MiniF2F/Test.lean", 244)}


def _lean_ids(name):
    with urllib.request.urlopen(f"{LEAN[0]}/{LEAN[1]}/{LEAN_SPLITS[name][0]}", timeout=300) as r:
        text = r.read().decode()
    return re.findall(r"^\s*theorem\s+(\S+)", text, re.M)


def load_split(name):
    """Theorem ids of miniF2F's Lean dev (Valid.lean, 256) or test (Test.lean, 244) split."""
    if name not in LEAN_SPLITS:
        raise ValueError(f"unknown split {name!r}")
    ids = {n: _lean_ids(n) for n in LEAN_SPLITS}
    for n, (_, want) in LEAN_SPLITS.items():
        if len(ids[n]) != want:
            raise ValueError(f"{n} split has {len(ids[n])} statements, expected {want}")
    if set(ids["dev"]) & set(ids["test"]):
        raise ValueError("dev and test statements overlap")
    return ids[name]


def unescape(text):
    """miniF2F's commented statement -> the Metamath it stands for, or None if the file has no $( ... $) body.
    Inside the outer comment every '$' is written '@' ('@e', '@p', '@{', '@(' ...), and a statement's end '$.' is
    written '$@'; older files also write a comment as '$@ ... $@', so '$@' outside a statement opens or closes one."""
    t = text.split()
    if t and t[0] == "${" and t[-1] == "$}":   # some files are plain Metamath, a few with real proofs: used as they are
        return " ".join(t)
    if not t or t[0] != "$(" or t[-1] != "$)":
        return None
    out, in_stmt, in_comment = [], False, False
    for tok in t[1:-1]:
        if tok == "$@":
            if in_stmt:
                out.append("$."); in_stmt = False
            else:
                out.append("$)" if in_comment else "$("); in_comment = not in_comment
        elif len(tok) == 2 and tok[0] == "@" and not (in_comment and tok not in ("@)",)):
            k = tok[1]
            out.append("$" + k)
            if k in "efap":
                in_stmt = True
            elif k == ".":
                in_stmt = False
            elif k == "(":
                in_comment = True
            elif k == ")":
                in_comment = False
        else:
            out.append(tok)
    return " ".join(out)


def sh(*a, **k):
    return subprocess.run(list(a), capture_output=True, text=True, **k)


def fetch(url, path):
    with urllib.request.urlopen(url, timeout=300) as r, open(path, "wb") as f:
        f.write(r.read())
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def knife(exe, setmm_path, extra, d):
    """One run of metamath-knife -g -p on set.mm plus EXTRA. The database is a small file that includes set.mm
    ($[ $], Metamath's file inclusion), so set.mm (about 45 MB) is never copied per statement."""
    p = os.path.join(d, "db.mm")
    with open(p, "w") as f:
        f.write(f"$[ {setmm_path} $]\n" + (extra + "\n" if extra else ""))
    r = sh(exe, "-g", "-p", p, timeout=600)
    os.remove(p)
    return r.returncode, (r.stdout + r.stderr).replace(p, "DB")


def run():
    work = tempfile.mkdtemp(prefix="k123-")
    root = os.path.join(work, "knife")
    r = sh("cargo", "install", "--quiet", "--locked", "--git", KNIFE[0], "--rev", KNIFE[1], "--root", root)
    if r.returncode:
        return {"error": "metamath-knife did not build: " + r.stderr[-400:]}
    exe = os.path.join(root, "bin", "metamath-knife")
    try:
        sha = fetch(SETMM[0], os.path.join(work, "set.mm"))
    except Exception as e:
        return {"error": f"set.mm not fetched: {e}"}
    setmm = os.path.join(work, "set.mm")
    base = knife(exe, setmm, "", work)
    out = {"setmm_sha256": sha, "baseline_exit": base[0], "baseline_lines": len(base[1].splitlines())}
    def check(stmt):
        with tempfile.TemporaryDirectory(dir=work) as d:
            return knife(exe, setmm, stmt, d) == base
    out["control_good"], out["control_bad"] = check(GOOD), check(BAD)
    for name, (url, rev) in UPSTREAMS.items():
        src = os.path.join(work, name)
        if sh("git", "clone", "-q", url, src).returncode or sh("git", "-C", src, "checkout", "-q", rev).returncode:
            return dict(out, error=f"{name} not fetched")
        for split in SPLITS:
            files = sorted(os.listdir(os.path.join(src, "metamath", split)))
            stmts = {f: unescape(open(os.path.join(src, "metamath", split, f)).read()) for f in files}
            with cf.ThreadPoolExecutor(4) as ex:
                ok = dict(zip(stmts, ex.map(lambda s: bool(s) and check(s), stmts.values())))
            out[f"{name}/{split}"] = {"files": len(files), "well_formed": sum(ok.values()),
                                      "not_well_formed": sorted(f for f, v in ok.items() if not v)}
    return out


def rule(result):
    if "error" in result:
        return {"verdict": "invalid", "why": result["error"]}
    if result.get("baseline_exit") != 0 or not result.get("control_good") or result.get("control_bad"):
        return {"verdict": "invalid", "why": "a control failed: baseline exit {}, good passed {}, bad passed {}".format(
            result.get("baseline_exit"), result.get("control_good"), result.get("control_bad"))}
    score = {u: [result[f"{u}/{s}"]["well_formed"] for s in SPLITS] for u in UPSTREAMS}
    ok = [u for u, v in score.items() if min(v) >= NEED]
    if not ok:
        return {"verdict": "fails", "why": f"no upstream has {NEED}+ well-formed statements in both splits: {score}"}
    best = max(ok, key=lambda u: (sum(score[u]), u == "facebookresearch"))
    return {"verdict": "holds", "why": f"pin {best}: {score}"}
