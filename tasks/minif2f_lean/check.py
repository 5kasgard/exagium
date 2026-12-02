"""Checker for minif2f_lean (queue P34): python3 -I check.py IN KEY OUT -> one {"score": 0 or 1} line per item.

Trusted task code; the candidate's output is untrusted text. Each output record is a tactic proof (UTF-8). It replaces
the item's 'sorry' line (indented two spaces), so the statement cannot change, and '#print axioms <theorem>' is
appended. Score 1 if Lean exits 0 with no error and the printed axioms are only Lean's standard three (propext,
Classical.choice, Quot.sound): that rules out sorry (sorryAx), any axiom a proof adds, native_decide's trust in
compiled code (Lean.ofReduceBool), and a proof that stops the file before the print. The toolchain, Mathlib and the
project come from lean_source.CACHE (tasks/build.py --only minif2f_lean); if they are missing the checker fails closed.
"""
import concurrent.futures as cf, json, os, re, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lean_source as S  # noqa: E402

STANDARD = {"propext", "Classical.choice", "Quot.sound"}
WORKERS = 4            # GitHub's standard Linux runner has 4 CPUs
ITEM_TIMEOUT = 60      # seconds per item: Mathlib import load is seconds (500 statements elaborated in 10.7 s, run 46843018314); Lean heartbeat limits bound each proof


def records(path):
    b, i, out = open(path, "rb").read(), 0, []
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little")
        out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def compose(stmt, proof):
    """The item's text with the proof in its slot and the axioms print after it, or None if it cannot be filled."""
    if stmt.count(S.SLOT + "\n") != 1 or not stmt.endswith(S.SLOT + "\n") or not proof.strip() or "\x00" in proof:
        return None
    name = re.search(r"^theorem\s+(\S+)", stmt, re.M).group(1)
    body = "\n".join("  " + line for line in proof.splitlines())
    return stmt[:-len(S.SLOT) - 1] + body + f"\n\n#print axioms {name}\n", name


def verdict(output, exit_code, name):
    """1 if the run proved the theorem with only the standard axioms, else 0."""
    if exit_code != 0 or re.search(r":\d+:\d+: error", output):
        return 0
    if re.search(rf"'{re.escape(name)}' does not depend on any axioms", output):
        return 1
    m = re.search(rf"'{re.escape(name)}' depends on axioms: \[(.*?)\]", output, re.S)
    return int(bool(m) and {a.strip() for a in m.group(1).split(",") if a.strip()} <= STANDARD)


def run_lean(text, work):
    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=work, delete=False, encoding="utf-8") as f:
        f.write(text)
    try:
        r = subprocess.run(["lake", "env", "lean", f.name], cwd=S.PROJECT, env=S.env(), capture_output=True,
                           text=True, timeout=ITEM_TIMEOUT)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return None, "timeout"
    finally:
        os.unlink(f.name)


def score(stmt, proof, work):
    c = compose(stmt, proof)
    if c is None:
        return 0
    code, out = run_lean(c[0], work)
    return 0 if code is None else verdict(out, code, c[1])


def main(a):
    if not os.path.exists(os.path.join(S.env()["ELAN_HOME"], "bin", "lake")) or not os.path.isdir(S.PROJECT):
        print(f"toolchain or project missing in {S.CACHE}: run tasks/build.py --only minif2f_lean", file=sys.stderr)
        return 2
    ins, outs = records(a[0]), records(a[2])
    if len(ins) != len(outs):
        print("item counts differ", file=sys.stderr)
        return 2
    work = tempfile.mkdtemp(prefix="leancheck-", dir=S.PROJECT)
    try:
        with cf.ThreadPoolExecutor(WORKERS) as ex:
            scores = list(ex.map(lambda p: score(p[0].decode("utf-8"), p[1].decode("utf-8", "replace"), work),
                                 zip(ins, outs)))
    finally:
        os.rmdir(work) if not os.listdir(work) else None
    for s in scores:
        print(json.dumps({"score": s}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
