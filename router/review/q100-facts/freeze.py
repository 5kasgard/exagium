"""Freeze the cases of this test from the worker's recorded runs (no model call): python3 -I freeze.py ART_DIR BASES_JSON WORKTREE CLASSES_TSV

ART_DIR/<run>/result/ holds a run's `result` artifact; BASES_JSON maps a run to the main commit it worked on; WORKTREE is a
checkout this script may move; CLASSES_TSV is audit/notes/2026-12-22/failure-classes.tsv (pilot branch). Writes cases.json."""
import json, os, random, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "worker"), os.path.join(HERE, "..", "..")]
import change_facts, code_job, doc_job  # noqa: E402

# the reason predicts what a script or the tests settle: a missing name or import, a test or a call that will fail
PREDICTS = re.compile(r"NameError|\bimport|undefined|not defined|will (likely )?(fail|crash|error|break)|breaks? (the )?(existing |test)|"
                      r"TypeError|KeyError|ImportError|fails? (the|to)|causing|syntax", re.I)


def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main(art, bases, wt, classes):
    base, groups = json.load(open(bases)), {"a": [], "b": [], "c": []}
    for line in open(classes, encoding="utf-8").read().split("\n")[1:]:
        at, item, kind, run, pr, cls = (line.split("\t") + [""] * 6)[:6]
        d = os.path.join(art, run, "result")
        b, dr, t = load(f"{d}/bundle.json"), load(f"{d}/draft.json"), load(f"{d}/test.json") or {}
        if kind != "code" or cls not in ("reviewer_refused", "ok") or run not in base or not b or not dr or t.get("chosen") == "second":
            continue
        edits, _ = code_job.check_edits(b["files"], (dr.get("proposal") or {}).get("edits"))
        review = dr.get("review") or {}
        if not edits or review.get("verdict") not in ("approve", "reject"):
            continue
        g = "c" if cls == "ok" else "b" if not t.get("passed") else "a" if PREDICTS.search(str(review.get("reason"))) else None
        if g:
            groups[g].append((run, b, code_job.apply_edits(b["files"], edits), review))
    rng, out = random.Random(100), []
    for g, n in (("a", None), ("b", 14), ("c", 14)):
        for run, b, new, review in (groups[g] if n is None else rng.sample(groups[g], len(groups[g]))):
            if n is not None and sum(c["group"] == g for c in out) >= n:
                break
            subprocess.run(["git", "-C", wt, "checkout", "-q", "--force", "--detach", base[run]], check=True)
            problems, facts = change_facts.look(wt, b["files"], new, b["item"])
            if problems or code_job.static_problems(b["files"], new):
                continue   # the coder gets these back: no reviewer would see the draft
            out.append({"group": g, "run": run, "id": b["item"]["id"], "title": b["item"]["title"], "next": b["item"]["next"][:1500],
                        "diff": doc_job.diff(b["files"], new)[:20000], "facts": facts, "was": review})
    rng.shuffle(out)   # so that a dispatch cut short by a limit has cases of every group
    json.dump({"cases": out}, open(os.path.join(HERE, "cases.json"), "w"), indent=0)
    print({g: (len(v), sum(c["group"] == g for c in out)) for g, v in groups.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
