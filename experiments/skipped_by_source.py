"""P44 measurement: exercise the existing store builder, not a guessed helper."""
import importlib.util
from contextlib import closing
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PLAN = ("At the checked-out main revision and pinned proposals/router-runs/worker-runs/pilot refs, build "
        "a fresh temporary store and measure its recorded skipped rows by source using skipped_report. "
        "Holds iff source counts are nonempty, nonnegative integers and sum to both the report and raw "
        "SQLite totals; invalid on missing inputs, build error or empty counts; otherwise fails. "
        "This measures reported debt, not completeness of all possible sources or successful ingestion.")

REFS = {
    "proposals": ("proposals", "proposals"),
    "router_runs": ("router-runs", "experiments"),
    "worker_runs": ("worker-runs", "ledger/calls.jsonl"),
    "pilot": ("pilot/lgn-20261115", "audit/2026-11-17/queue.json"),
}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args],
                                   stderr=subprocess.PIPE, text=True).strip()


def resolve(repo, branch, path):
    for ref in ("refs/remotes/origin/" + branch, "refs/heads/" + branch):
        try:
            sha = git(repo, "rev-parse", "--verify", ref + "^{commit}")
        except subprocess.CalledProcessError:
            continue
        try:
            git(repo, "cat-file", "-e", sha + ":" + path)
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"{branch} at {sha} lacks {path}") from exc
        return sha
    raise ValueError(f"missing branch {branch}")


def load_builder():
    spec = importlib.util.spec_from_file_location("p44_store_build", ROOT / "store/build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def report(builder, db):
    lines = builder.skipped_report(db)
    counts = {}
    for line in lines[:-1]:
        source, sep, n = line.removeprefix("skipped ").rpartition(": ")
        if not line.startswith("skipped ") or not source or not sep or source in counts:
            raise ValueError("malformed or duplicate source in skipped_report")
        counts[source] = int(n)
    if not lines or not lines[-1].startswith("skipped total: "):
        raise ValueError("missing report total")
    return {"by_source": counts, "sources": len(counts),
            "total_skipped": int(lines[-1].removeprefix("skipped total: ")),
            "db_count": db.execute("select count(*) from skipped").fetchone()[0]}


def run(repo=ROOT):
    refs = {}
    try:
        refs["head"] = git(repo, "rev-parse", "--verify", "HEAD")
        if git(repo, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError("tracked checkout has uncommitted changes")
        # run_one creates its output folder before calling run(); check only untracked build inputs.
        if git(repo, "status", "--porcelain", "--untracked-files=normal", "--",
               "store", "tasks", "runner", "ledger", "research", "authors", "distill", "compose", "worker", "router"):
            raise ValueError("checkout has untracked build inputs")
        for key, source in REFS.items():
            refs[key] = resolve(repo, *source)
        builder = load_builder()
        with tempfile.TemporaryDirectory(prefix="p44-store-") as tmp:
            with closing(builder.build(str(repo), str(Path(tmp) / "forge.db"), refs["proposals"],
                                       refs["router_runs"], refs["worker_runs"], refs["pilot"])) as db:
                result = report(builder, db)
        return {"refs": refs, **result}
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        return {"refs": refs, "error": str(exc)}


def rule(r):
    bs = r.get("by_source") if isinstance(r, dict) else None
    if not isinstance(bs, dict) or not bs:
        return {"verdict": "invalid", "why": str(r.get("error", "no source counts") if isinstance(r, dict) else "no result")}
    vals = [*bs.values(), r.get("sources"), r.get("total_skipped"), r.get("db_count")]
    if (not all(type(v) is int and v >= 0 for v in vals)
            or r["sources"] != len(bs)
            or sum(bs.values()) != r["total_skipped"]
            or r["total_skipped"] != r["db_count"]):
        return {"verdict": "fails", "why": "source counts, report total or raw SQLite total disagree"}
    top = max(bs, key=lambda k: (bs[k], k))
    return {"verdict": "holds", "why": f"largest source {top}: {bs[top]} of {r['total_skipped']} skipped"}
