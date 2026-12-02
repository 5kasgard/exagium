"""Checker for minif2f (queue K123): python3 -I check.py IN KEY OUT -> one {"score": 0 or 1} line per item.

Trusted task code; the candidate's output is untrusted bytes. Each output record is a proof body only. It is spliced
into the item's own statement in place of '?', so the statement cannot change; a record holding '$' (which could
open a new statement or axiom), any byte outside printable ASCII, or nothing is scored 0 without running anything.
Score 1 if metamath-knife -v on set.mm plus that statement prints exactly what it prints for set.mm alone (exit and
output): the proof verifies and nothing else changed. set.mm and the verifier come from source.CACHE, put there by
tasks/build.py; if they are missing the checker fails closed (exit 2). The key file holds empty records (no key).
"""
import concurrent.futures as cf, json, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import source as S  # noqa: E402

ALLOWED = set(range(0x20, 0x7f)) - {ord("$")}
WORKERS = 4                   # GitHub's standard Linux runner has 4 CPUs
ITEM_TIMEOUT = 120            # seconds per item; set.mm alone verifies in about 0.6 s with this verifier (2025 benchmarks)


def records(path):
    b, i, out = open(path, "rb").read(), 0, []
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little")
        out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def run_knife(exe, setmm, stmt, work):
    with tempfile.NamedTemporaryFile("w", suffix=".mm", dir=work, delete=False) as f:
        f.write(f"$[ {setmm} $]\n" + (stmt + "\n" if stmt else ""))
    try:
        r = subprocess.run([exe, "-v", f.name], capture_output=True, text=True, timeout=ITEM_TIMEOUT)
        return r.returncode, (r.stdout + r.stderr).replace(f.name, "DB")
    except subprocess.TimeoutExpired:
        return None, "timeout"
    finally:
        os.unlink(f.name)


def splice(stmt, proof):
    """The statement with its '?' proof replaced, or None if the output may not be a proof body."""
    if not proof or any(b not in ALLOWED for b in proof) or stmt.count(S.PLACEHOLDER) != 1:
        return None
    return stmt.replace(S.PLACEHOLDER, "$= " + proof.decode("ascii") + " $.")


def main(a):
    exe, setmm = os.path.join(S.CACHE, "bin", "metamath-knife"), os.path.join(S.CACHE, "set.mm")
    if not (os.path.exists(exe) and os.path.exists(setmm)):
        print(f"verifier or set.mm missing in {S.CACHE}: run tasks/build.py --only minif2f", file=sys.stderr)
        return 2
    ins, outs = records(a[0]), records(a[2])
    if len(ins) != len(outs):
        print("item counts differ", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="minif2f-check-") as work:
        base = run_knife(exe, setmm, "", work)
        if base[0] != 0:
            print("set.mm alone does not verify: " + base[1][-300:], file=sys.stderr)
            return 2
        def score(pair):
            s = splice(pair[0].decode("utf-8"), pair[1])
            return 0 if s is None else int(run_knife(exe, setmm, s, work) == base)
        with cf.ThreadPoolExecutor(WORKERS) as ex:
            scores = list(ex.map(score, zip(ins, outs)))
    for s in scores:
        print(json.dumps({"score": s}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
