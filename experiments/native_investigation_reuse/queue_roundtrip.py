"""Validate actual full recorded queue + pinned renderer; local Git only, no push."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from worker import queue_ops as Q
from experiments.native_process_formulation.replay import blob

QUEUE_BLOB = "87b404a20e7dbb8b8bf1a83432e3d4c885c11991"
RENDER_BLOB = "e1afe283e6deba3de9fef174f3ca08d0a79db365"

def run(queuefile, renderer, resultfile):
    raw, render = queuefile.read_bytes(), renderer.read_bytes()
    assert blob(raw) == QUEUE_BLOB and blob(render) == RENDER_BLOB
    records = json.loads(resultfile.read_bytes())["records"]
    before = json.loads(raw)
    with tempfile.TemporaryDirectory() as wt:
        home = Path(wt)
        queue_path = home / Q.QUEUE
        queue_path.parent.mkdir(parents=True)
        queue_path.write_bytes(raw)
        (home / Q.RENDER).write_bytes(render)
        subprocess.run(["git", "-C", wt, "init", "-q"], check=True)
        subprocess.run(["git", "-C", wt, "add", "."], check=True)
        subprocess.run(["git", "-C", wt, "-c", "user.name=fixture", "-c",
                        "user.email=fixture@example.invalid", "commit", "-qm", "historical queue"], check=True)
        q = Q.load(wt)
        parent = next(i for i in q["items"] if i["id"] == "P13")
        parent["investigation_records"] = records
        Q.save(wt, q)
        reloaded = Q.load(wt)
        assert reloaded == q
        after = copy.deepcopy(reloaded)
        recovered = next(i for i in after["items"] if i["id"] == "P13").pop("investigation_records")
        assert after == before and recovered == records
        return {"queue_blob": QUEUE_BLOB, "renderer_blob": RENDER_BLOB,
                "items": len(before["items"]), "records_reloaded": len(recovered),
                "other_queue_fields_unchanged": True,
                "rendered_markdown_exists": (home / Q.QUEUE_MD).is_file()}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queuefile", "renderer", "resultfile"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.queuefile, args.renderer, args.resultfile), sort_keys=True, indent=2))
