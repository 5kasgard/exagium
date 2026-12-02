"""miniF2F's Metamath statements, set.mm and the verifier, all pinned (queue K123). Trusted build-side code.

Pins from K123 step 1 (experiments/minif2f_statements.py, run 46827575580): openai/miniF2F 4e433ff (486 of 488
statements well-formed against set.mm 58e397f; the two that are not are left out here), set.mm 58e397f (sha256 below),
metamath-knife v0.3.9 (commit below; about 0.6 s for all of set.mm on the Metamath list's benchmarks, 2025).
check.py finds set.mm and the verifier in CACHE, never next to its inputs (the runner may pass reordered copies).
"""
import hashlib, os, subprocess, urllib.request

MINIF2F = ("https://github.com/openai/miniF2F", "4e433ff5cadff23f9911a2bb5bbab2d351ce5554")
SETMM = ("https://raw.githubusercontent.com/metamath/set.mm/58e397fb4323ed30244325a266f78e2271fa0956/set.mm",
         "98e5bda245eb87cba1dd6ad92974f057dc9c5caefa74a8f1b1fd60f20d9a5c26")
KNIFE = ("https://github.com/metamath/metamath-knife", "5268bcfccbbea251e9b24568938c184ee17fb604")   # tag v0.3.9
DROPPED = {"valid": ["amc12a-2002-p21.mm"], "test": ["aime-1994-p3.mm"]}   # not well-formed (run 46827575580)
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "exagium", "minif2f", SETMM[1][:12] + "-" + KNIFE[1][:12])
PLACEHOLDER = "$= ? $."


def unescape(text):
    """A miniF2F file -> the Metamath statement it holds, or None. Inside the outer $( $) comment every '$' is written
    '@', a statement's end '$.' is written '$@', and older files write a comment as '$@ ... $@'. Some files are plain
    Metamath (a few with proofs); those are returned as they are. (Same rules as experiments/minif2f_statements.py.)"""
    t = text.split()
    if t and t[0] == "${" and t[-1] == "$}":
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
        elif len(tok) == 2 and tok[0] == "@" and not (in_comment and tok != "@)"):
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


def split_proof(stmt):
    """-> (statement with its proof replaced by '?', the proof it shipped with or None if it was '?')."""
    t = stmt.split()
    i = t.index("$=")
    j = len(t) - 1 - t[::-1].index("$.")
    proof = t[i + 1:j]
    return " ".join(t[:i] + ["$=", "?"] + t[j:]), (None if proof == ["?"] else " ".join(proof))


def statements(cache):
    """{split: [(file name, statement with '?' proof, shipped proof or None)]} from the pinned commit."""
    src = os.path.join(cache, "miniF2F-" + MINIF2F[1][:12])
    if not os.path.isdir(os.path.join(src, "metamath")):
        subprocess.run(["git", "clone", "-q", MINIF2F[0], src], check=True)
        subprocess.run(["git", "-C", src, "checkout", "-q", MINIF2F[1]], check=True)
    if subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() != MINIF2F[1]:
        raise SystemExit("miniF2F checkout is not the pinned commit")
    out = {}
    for split in ("valid", "test"):
        d = os.path.join(src, "metamath", split)
        rows = []
        for f in sorted(os.listdir(d)):
            if f in DROPPED[split]:
                continue
            s = unescape(open(os.path.join(d, f)).read())
            if s is None:
                raise SystemExit(f"{split}/{f}: not a miniF2F statement")
            rows.append((f,) + split_proof(s))
        out[split] = rows
    return out


def setmm(cache=CACHE):
    p = os.path.join(cache, "set.mm")
    if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != SETMM[1]:
        os.makedirs(cache, exist_ok=True)
        with urllib.request.urlopen(SETMM[0], timeout=300) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != SETMM[1]:
            raise SystemExit("set.mm: sha256 does not match the pin")
        with open(p, "wb") as f:
            f.write(data)
    return p


def verifier(cache=CACHE):
    exe = os.path.join(cache, "bin", "metamath-knife")
    if not os.path.exists(exe):
        subprocess.run(["cargo", "install", "--quiet", "--locked", "--git", KNIFE[0], "--rev", KNIFE[1],
                        "--root", cache], check=True)
    return exe
