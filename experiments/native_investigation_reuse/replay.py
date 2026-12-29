"""Exact historical source replay of derived scoped questions and procedure reuse."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.native_process_formulation.replay import SOURCE_BLOBS, SOURCE_COMMIT, blob
from worker import reference_investigation as R, result_evidence as E

def run(source_tree):
    recorded = ROOT / "experiments/native_observation_replan"
    fixture = json.loads((recorded / "recorded.json").read_bytes())
    q = fixture["queue"]
    child = next(i for i in q["items"] if i["id"] == "K590")
    ref = E.latest(child)
    def read(commit, path):
        assert commit == fixture["result_commit"]
        raw = (recorded / Path(path).name).read_bytes()
        assert blob(raw) == fixture["blobs"][Path(path).stem]
        return raw
    observation = E.observe(q, ref, fixture["result_commit"], read)
    assert observation["status"] == "recorded"
    sources = {p: (source_tree / p).read_bytes() for p in SOURCE_BLOBS}
    assert all(blob(raw) == SOURCE_BLOBS[p] for p, raw in sources.items())
    previous = []
    with tempfile.TemporaryDirectory() as work:
        retained = Path(work) / "records.json"
        for test in ("worker/test_provenance.py", "worker/test_worker.py"):
            paths = list(R.claim_paths(observation)) + [test]
            context = {"commit": SOURCE_COMMIT, "sources": {p: sources[p] for p in paths},
                       "blobs": {p: SOURCE_BLOBS[p] for p in paths}}
            report = R.consider(observation, context, previous)
            assert report["status"] == "verified"
            assert len(report["output"]["paths"]) == 2
            assert report["followup_questions"][0]["status"] == "unresolved"
            previous.append(report)
            retained.write_text(json.dumps(previous, sort_keys=True))
            previous = json.loads(retained.read_text())
        assert previous[0]["method"] == "formulate" and previous[1]["method"] == "reuse"
        assert previous[1]["attempts"][0]["record"] == previous[0]["record_sha256"]
        assert not previous[0]["output"]["paths"].keys() & previous[1]["output"]["paths"].keys()
        assert R.consider(dict(observation, name="unknown"), context, previous) is None
        assert R.consider(observation, dict(context, commit="0"*40), previous) is None
    return {"observation": {k: v for k, v in observation.items() if k != "data"},
            "records": previous, "unknown_observation": "abstained", "wrong_scope": "abstained"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_tree", type=Path)
    print(json.dumps(run(parser.parse_args().source_tree), indent=2, sort_keys=True))
