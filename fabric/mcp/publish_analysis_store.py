"""Operator-only publication of a canonical, revision-addressed knowledge store.

Run after the host fetches Exagium's refs. Never invoked by a query or model input.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import sqlite3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_read import SHA, _hash

REFS = {"main": "main", "pilot": "pilot/lgn-20261115", "proposals": "proposals",
        "router_runs": "router-runs", "worker_runs": "worker-runs"}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE, timeout=30).decode().strip()


def resolve(repo):
    sources = {}
    for key, name in REFS.items():
        for ref in ("refs/remotes/origin/" + name, "refs/heads/" + name):
            try:
                sha = git(repo, "rev-parse", "--verify", ref + "^{commit}")
            except subprocess.CalledProcessError:
                continue
            if SHA.fullmatch(sha):
                sources[key] = sha
                break
        else:
            raise ValueError("required source ref unavailable: " + name)
    return sources


def publish_db(db_path, root, sources):
    """Only a closed, integrity-checked DB enters the immutable publication directory."""
    db_path, root = Path(db_path), Path(root)
    if set(sources) != set(REFS) or any(not SHA.fullmatch(v) for v in sources.values()):
        raise ValueError("invalid source revisions")
    if any(Path(str(db_path)+s).exists() for s in ("-wal", "-shm", "-journal")):
        raise ValueError("database sidecar present")
    with sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("database integrity check failed")
    db.close()
    rev = _hash(db_path)
    root.mkdir(parents=True, exist_ok=True)
    final = root/(rev+".sqlite")
    if final.exists():
        if final.is_symlink() or _hash(final) != rev:
            raise ValueError("existing object differs")
    else:
        # Same-filesystem temporary object; atomic pointer publication occurs last.
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
            tmp = Path(out.name)
            try:
                with db_path.open("rb") as src:
                    import shutil
                    shutil.copyfileobj(src,out)
                out.flush(); os.fsync(out.fileno())
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        try:
            if _hash(tmp) != rev:
                raise ValueError("source DB changed")
            tmp.chmod(0o444)
            os.replace(tmp, final)
        finally:
            tmp.unlink(missing_ok=True)
    manifest = {"revision": rev, "sources": dict(sorted(sources.items()))}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as out:
        tmp = Path(out.name)
        json.dump(manifest,out); out.flush(); os.fsync(out.fileno())
    try:
        os.replace(tmp,root/"current.json")
    finally:
        tmp.unlink(missing_ok=True)
    return manifest


def build(repo, root, timeout):
    # Host-owned clean worktree at the observed main commit. No query-selected code,
    # shell interpolation, or fetch. All other inputs are exact source commits.
    repo, root = Path(repo).resolve(), Path(root).resolve()
    sources = resolve(repo)
    with tempfile.TemporaryDirectory(prefix="forge-store-") as tmp:
        work = Path(tmp)/"main"
        db = Path(tmp)/"forge.sqlite"
        git(repo, "-c", "core.hooksPath=/dev/null", "worktree", "add", "--detach", str(work), sources["main"])
        try:
            subprocess.run([sys.executable, "-I", str(work/"store/build.py"), str(work),
                            "--proposals-ref", sources["proposals"], "--router-runs-ref", sources["router_runs"],
                            "--worker-runs-ref", sources["worker_runs"], "--pilot-ref", sources["pilot"],
                            "--out", str(db)], check=True, timeout=timeout, stdout=subprocess.DEVNULL)
            return publish_db(db, root, sources)
        finally:
            git(repo, "worktree", "remove", "--force", str(work))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", required=True, type=int, help="operator-approved build seconds")
    a = p.parse_args()
    if a.timeout < 1:
        p.error("timeout must be positive")
    print(json.dumps(build(a.repo,a.out,a.timeout)))
