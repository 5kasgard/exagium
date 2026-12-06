"""miniF2F's Lean 4 statements (google-deepmind/miniF2F), the toolchain and Mathlib, all pinned (queue P34, K127).

Pins from K127's arm test (experiments/lean_arm_elaborate.py, run 46843018314): google-deepmind/miniF2F f0a20e1
(Lean 4.27, Mathlib through formal_conjectures), elan v4.5.0; cold setup 1.73 min, 500 of 500 statements elaborate.
setup() puts the project, elan and Mathlib's cache under CACHE; check.py reads them there, never beside its inputs.

SafeVerify (queue K147): check.py's second phase replays the candidate's compiled proof with GasStationManager/SafeVerify,
pinned to commit b291b588 (main on 2026-04-22; 29 commits after its tag v4.27.0, dbe482f). Why this one: its
lean-toolchain is leanprover/lean4:v4.27.0, the same as miniF2F's (setup() refuses a mismatch), so safe_verify reads
the oleans that the pinned Lean 4.27 writes; it requires lean4-cli and mathlib only at v4.27.0 in its lakefile (its
sources import Lean and Cli, not Mathlib), and lake's manifest fixes every dependency's revision. The commits after the
tag are hardening that matters here: kernel replay refuses unsafe/partial constants, an unsafeCast or
compacted-region forgery, suspicious Nat literals, and a submission that omits imports the target has. The
mistralai/LeanstralSafeVerify fork (fb9c583, toolchain v4.29.1) is not used: its toolchain differs from the pinned
Lean's, and an olean is only readable by the Lean that wrote it. The binary is built by setup() under CACHE; check.py
runs it directly, never through lake.
"""
import os, re, subprocess

MINIF2F = ("https://github.com/google-deepmind/miniF2F", "f0a20e14c1eeccd859d51bb4c2b3ee487889c303")
ELAN = "https://raw.githubusercontent.com/leanprover/elan/v4.5.0/elan-init.sh"
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "exagium", "minif2f_lean", MINIF2F[1][:12])
PROJECT = os.path.join(CACHE, "miniF2F")
SPLITS = {"dev": "MiniF2F/Valid.lean", "test": "MiniF2F/Test.lean"}
SAFEVERIFY = ("https://github.com/GasStationManager/SafeVerify", "b291b588a53999a7e837dda61c7dbfe8c550c814")
SAFEVERIFY_TOOLCHAIN = "leanprover/lean4:v4.27.0"   # SafeVerify's lean-toolchain at the pinned commit
SAFEVERIFY_DIR = os.path.join(CACHE, "SafeVerify")
SAFE_VERIFY = os.path.join(SAFEVERIFY_DIR, ".lake", "build", "bin", "safe_verify")
TARGETS = os.path.join(CACHE, "targets")   # trusted target .olean files, one per statement (check.py phase 2)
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


def toolchain(path):
    return open(os.path.join(path, "lean-toolchain"), encoding="utf-8").read().strip()


def safeverify_checkout():
    """SafeVerify at its pinned commit, and only if it builds with the same Lean as the project (else SystemExit)."""
    if not os.path.isdir(os.path.join(SAFEVERIFY_DIR, ".git")):
        os.makedirs(CACHE, exist_ok=True)
        subprocess.run(["git", "clone", "-q", SAFEVERIFY[0], SAFEVERIFY_DIR], check=True)
    subprocess.run(["git", "-C", SAFEVERIFY_DIR, "checkout", "-q", SAFEVERIFY[1]], check=True)
    head = subprocess.run(["git", "-C", SAFEVERIFY_DIR, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != SAFEVERIFY[1]:
        raise SystemExit("SafeVerify checkout is not the pinned commit")
    if toolchain(SAFEVERIFY_DIR) != SAFEVERIFY_TOOLCHAIN or toolchain(PROJECT) != SAFEVERIFY_TOOLCHAIN:
        raise SystemExit(f"toolchains differ: SafeVerify {toolchain(SAFEVERIFY_DIR)!r}, miniF2F {toolchain(PROJECT)!r}, "
                         f"pinned {SAFEVERIFY_TOOLCHAIN!r}: an olean is only readable by the Lean that wrote it")


def safeverify_setup():
    """Build safe_verify with the project's toolchain (lake runs here, outside any jail, never at check time)."""
    safeverify_checkout()
    e = env()
    subprocess.run(["lake", "build", "safe_verify"], cwd=SAFEVERIFY_DIR, env=e, check=True, capture_output=True)
    if not os.access(SAFE_VERIFY, os.X_OK):
        raise SystemExit(f"safe_verify was not built at {SAFE_VERIFY}")


def setup():
    """Toolchain, Mathlib cache, the imports and SafeVerify, for check.py (about 1.7 min cold on CI, K127, before SafeVerify)."""
    checkout()
    e = env()
    if not os.path.exists(os.path.join(e["ELAN_HOME"], "bin", "lake")):
        subprocess.run(f"curl -sSfL {ELAN} | sh -s -- -y --no-modify-path --default-toolchain none",
                       shell=True, check=True, env=e)
    subprocess.run(["lake", "exe", "cache", "get"], cwd=PROJECT, env=e, check=True, capture_output=True)
    subprocess.run(["lake", "build", "MiniF2F.ProblemImports"], cwd=PROJECT, env=e, check=True, capture_output=True)
    safeverify_setup()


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
