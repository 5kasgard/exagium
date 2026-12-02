"""miniF2F's Lean 4 statements (google-deepmind/miniF2F), the toolchain and Mathlib, all pinned (queue P34, K127).

Pins from K127's arm test (experiments/lean_arm_elaborate.py, run 46843018314): google-deepmind/miniF2F f0a20e1
(Lean 4.27, Mathlib through formal_conjectures), elan v4.5.0; cold setup 1.73 min, 500 of 500 statements elaborate.
setup() puts the project, elan and Mathlib's cache under CACHE; check.py reads them there, never beside its inputs.
"""
import os, re, subprocess

MINIF2F = ("https://github.com/google-deepmind/miniF2F", "f0a20e14c1eeccd859d51bb4c2b3ee487889c303")
ELAN = "https://raw.githubusercontent.com/leanprover/elan/v4.5.0/elan-init.sh"
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "exagium", "minif2f_lean", MINIF2F[1][:12])
PROJECT = os.path.join(CACHE, "miniF2F")
SPLITS = {"dev": "MiniF2F/Valid.lean", "test": "MiniF2F/Test.lean"}
SLOT = "  sorry"   # every input ends with this line; a candidate's output replaces it


def env():
    e = dict(os.environ, ELAN_HOME=os.path.join(CACHE, "elan"))
    e["PATH"] = os.path.join(e["ELAN_HOME"], "bin") + os.pathsep + e["PATH"]
    return e


def checkout():
    if not os.path.isdir(os.path.join(PROJECT, ".git")):
        os.makedirs(CACHE, exist_ok=True)
        subprocess.run(["git", "clone", "-q", MINIF2F[0], PROJECT], check=True)
    subprocess.run(["git", "-C", PROJECT, "checkout", "-q", MINIF2F[1]], check=True)
    head = subprocess.run(["git", "-C", PROJECT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != MINIF2F[1]:
        raise SystemExit("miniF2F checkout is not the pinned commit")


def setup():
    """Toolchain, Mathlib cache and the imports, for check.py (about 1.7 min cold on CI, K127)."""
    checkout()
    e = env()
    if not os.path.exists(os.path.join(e["ELAN_HOME"], "bin", "lake")):
        subprocess.run(f"curl -sSfL {ELAN} | sh -s -- -y --no-modify-path --default-toolchain none",
                       shell=True, check=True, env=e)
    subprocess.run(["lake", "exe", "cache", "get"], cwd=PROJECT, env=e, check=True, capture_output=True)
    subprocess.run(["lake", "build", "MiniF2F.ProblemImports"], cwd=PROJECT, env=e, check=True, capture_output=True)


def header(lines):
    """The file's lines before its first declaration: imports and 'open scoped' lines."""
    out = []
    for line in lines:
        if line.startswith(("/--", "theorem ")):
            break
        out.append(line)
    return out


def statements(path):
    """-> [(name, input text ending in SLOT, shipped proof or None)] for each theorem of a Lean file.
    A statement runs from its docstring and any 'open ... in' lines just above it, through ':= by' (or ':='); what
    follows up to the next declaration is its proof ('sorry' if none was shipped) and trailing notes, not input."""
    lines = open(path, encoding="utf-8").read().splitlines()
    head = header(lines)
    out = []
    for i, line in enumerate(lines):
        m = re.match(r"theorem\s+(\S+)", line)
        if not m:
            continue
        s = i                                            # walk up over 'open ... in' lines and one docstring
        while s > 0 and lines[s - 1].startswith("open ") and lines[s - 1].rstrip().endswith(" in"):
            s -= 1
        if s > 0 and lines[s - 1].rstrip().endswith("-/"):
            j = s - 1
            while not lines[j].startswith("/--"):
                j -= 1
            s = j
        e = i
        while not re.search(r":=\s*(by)?\s*$", lines[e]):
            e += 1
        stmt = lines[s:e + 1]
        stmt[-1] = re.sub(r":=\s*(by)?\s*$", ":= by", stmt[-1])
        k = e + 1                                        # the proof: indented lines after the statement
        proof = []
        while k < len(lines) and lines[k].startswith("  "):
            proof.append(lines[k].strip()); k += 1
        shipped = " ; ".join(proof) if proof and proof != ["sorry"] else None
        text = "\n".join(head + [""] + stmt + [SLOT]) + "\n"
        if len(re.findall(r"^theorem\s", text, re.M)) != 1 or text.count("sorry") != 1:   # review of PR #337, 4
            raise SystemExit(f"{m.group(1)}: input does not hold exactly one theorem and one sorry slot")
        out.append((m.group(1), text, shipped))
    return out
