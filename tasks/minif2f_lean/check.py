"""Checker for minif2f_lean (queue P34): python3 -I check.py IN KEY OUT -> one {"score": 0 or 1} line per item.

Trusted task code; the candidate's output is untrusted text. Each output record is a tactic proof (UTF-8). It replaces
the item's 'sorry' line (indented two spaces), so the statement cannot change, and '#print axioms <theorem>' is
appended. Score 1 if Lean exits 0 with no error and the axioms message reported on the print's own line (Lean's
--json messages carry positions) names only Lean's standard three (propext, Classical.choice, Quot.sound): that rules
out sorry (sorryAx), any axiom a proof adds, native_decide's trust in compiled code (Lean.ofReduceBool), a proof that
stops the file before the print, and a proof that prints a fake axioms line elsewhere. A proof holding a command-level
word (COMMANDS) is scored 0 unrun, so it cannot run commands after the theorem or redefine the print. The toolchain, Mathlib and the
project come from lean_source.CACHE (tasks/build.py --only minif2f_lean); if they are missing the checker fails closed.
"""
import concurrent.futures as cf, json, os, re, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lean_source as S  # noqa: E402

STANDARD = {"propext", "Classical.choice", "Quot.sound"}
WORKERS = 4            # GitHub's standard Linux runner has 4 CPUs
ITEM_TIMEOUT = 60      # seconds per item: Mathlib import load is seconds (500 statements elaborated in 10.7 s, run 46843018314); Lean heartbeat limits bound each proof
# A proof is tactics only. Command-level words would let it run commands after the theorem (print a fake axioms line,
# redefine '#print axioms' with macro_rules, change options): independent review of PR #337, finding 1-2. Refused as
# whole words anywhere in the text; 'set_option ... in' inside tactics stays allowed except debug.* options.
COMMANDS = re.compile(r"(?<![\w.'])(#[A-Za-z_]+|macro|macro_rules|elab|elab_rules|syntax|declare_syntax_cat|notation|"
                      r"infix|infixl|infixr|prefix|postfix|initialize|builtin_initialize|run_cmd|run_elab|run_meta|"
                      r"attribute|instance|axiom|opaque|def|theorem|lemma|abbrev|structure|class|inductive|namespace|"
                      r"section|variable|universe|unsafe|implemented_by|extern|import|debug\.[\w.]+)(?![\w'])")


def records(path):
    b, i, out = open(path, "rb").read(), 0, []
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little")
        out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def compose(stmt, proof):
    """-> (text with the proof in its slot and '#print axioms' after it, theorem name, line of the print), or None if
    the output may not be used as a proof."""
    if stmt.count(S.SLOT + "\n") != 1 or not stmt.endswith(S.SLOT + "\n") or not proof.strip() or "\x00" in proof:
        return None
    if COMMANDS.search(proof):
        return None
    name = re.search(r"^theorem\s+(\S+)", stmt, re.M).group(1)
    body = "\n".join("  " + line for line in proof.splitlines())
    text = stmt[:-len(S.SLOT) - 1] + body + f"\n\n#print axioms {name}\n"
    return text, name, text.count("\n")   # the print is the last line


def verdict(messages, exit_code, name, print_line):
    """1 if Lean proved the theorem with only the standard axioms. MESSAGES are Lean's --json messages; only the one
    reported on the appended print's own line counts, and there must be exactly one."""
    if exit_code != 0 or any(m.get("severity") == "error" for m in messages):
        return 0
    at = [m for m in messages if (m.get("pos") or {}).get("line") == print_line]
    if len(at) != 1:
        return 0
    data = str(at[0].get("data", ""))
    if data.strip() == f"'{name}' does not depend on any axioms":
        return 1
    m = re.fullmatch(rf"\s*'{re.escape(name)}' depends on axioms: \[(.*?)\]\s*", data, re.S)
    return int(bool(m) and {a.strip() for a in m.group(1).split(",") if a.strip()} <= STANDARD)


def parse(output):
    out = []
    for line in output.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if isinstance(m, dict) and "severity" in m:
            out.append(m)
    return out


def run_lean(text, work):
    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=work, delete=False, encoding="utf-8") as f:
        f.write(text)
    try:
        r = subprocess.run(["lake", "env", "lean", "--json", f.name], cwd=S.PROJECT, env=S.env(), capture_output=True,
                           text=True, timeout=ITEM_TIMEOUT)
        return r.returncode, parse(r.stdout)
    except subprocess.TimeoutExpired:
        return None, []
    finally:
        os.unlink(f.name)


def score(stmt, proof, work):
    c = compose(stmt, proof)
    if c is None:
        return 0
    code, msgs = run_lean(c[0], work)
    return 0 if code is None else verdict(msgs, code, c[1], c[2])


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
