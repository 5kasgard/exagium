"""Replay the predeclared source scope, no execution of historical sources."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from worker import process_formulation as pf, repo_index as ri

SOURCE_COMMIT = "eb45f2cf23ebdf751602cb569bf03fe2f516897e"
CLAIMS_BLOB = "4cabaf1a7a75290db346e1ace5f374730268fb5b"
SOURCE_BLOBS = {
    "worker/admission_probe.py": "de4972af8c9603bc891293e785851e44f84761c4",
    "worker/note.py": "d9a36b609df912aaad669ee5e279f348c2c77554",
    "worker/pick_arm.py": "0e7f000e72daa97ab68e2f4200cb722bb5778b78",
    "worker/shadow_sched.py": "784a2c319947f74b9fbf27cfbbff77c2b53c5a21",
    "worker/source_ledger.py": "53104a769fbafe2b064b8426a95b2d8e4a4b336e",
    "worker/spine.py": "fa1baeb38c63ea7f32d3f5a131b00dda7a749d58",
    "worker/state_session.py": "df9a44095e80609434d09ca59eda14acb7a213a9",
    "worker/test_provenance.py": "ef5d6bd64f76c9e4d224bbb2e5a505664b3a97aa",
    "worker/test_worker.py": "fde4b45a9bd9d4afe2c8ef18659dfbe09646df09",
}


def blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def independent_expected(claims, sources):
    """Direct qualified/from-member syntax check, deliberately not repo_index's linker."""
    targets = {p[:-3].replace("/", "."): p for p in json.loads(claims)["untested"]}
    expected = {}
    for path, raw in sources.items():
        if not Path(path).name.startswith("test_"):
            continue
        imported = set()
        for node in ast.walk(ast.parse(raw)):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module)
                imported.update(node.module + "." + a.name for a in node.names)
        for name in imported & targets.keys():
            expected.setdefault(targets[name], []).append(path)
    return {"kind": "contradictions", "paths": {p: sorted(v) for p, v in expected.items()}}


def run(source_tree, claims_path):
    claims = claims_path.read_bytes()
    sources = {p: (source_tree / p).read_bytes() for p in SOURCE_BLOBS}
    if blob(claims) != CLAIMS_BLOB or any(blob(raw) != SOURCE_BLOBS[p] for p, raw in sources.items()):
        raise ValueError("historical input blob mismatch")
    expected = independent_expected(claims, sources)
    verify = lambda raw: json.loads(raw) == expected
    rank = lambda recipe: (len(recipe["steps"]), json.dumps(recipe, sort_keys=True))
    roots = ri.reference_process_inputs(claims, sources)
    results = {}
    available = ri.reference_process_operators()
    specification = [{"operator": op.name, "revision": op.revision} for op in available]
    for bulk in (True, False):
        config = [item for item in specification if bulk or item["operator"] != "bulk-read"]
        ops = pf.select_operators(available, config)
        capacity = 3 * (len(sources) + len(ops) + len(roots))
        retention = dict(max_states=capacity, max_events=capacity,
                         max_bytes=2 * sum(map(len, roots)) * capacity)
        limits = dict(retention, max_probes=len(ops) * capacity ** 2)
        search = ri.formulate_reference_process(claims, sources, verify, rank, operators=ops, **limits)
        if search["status"] != "saturated" or not search["recipes"]:
            raise AssertionError(search)
        first = search["recipes"][0]
        actual = pf.replay(first, roots, ops, verify, **retention)
        results["bulk_available" if bulk else "bulk_removed"] = {
            "catalogue_specification": config, "limits": limits, "search": search,
            "verified_output": json.loads(actual)}
    with_bulk = results["bulk_available"]["search"]["recipes"][0]
    without_bulk = results["bulk_removed"]["search"]["recipes"][0]
    assert len(with_bulk["steps"]) == 4
    assert sum(s["operator"] == "incremental-read" for s in without_bulk["steps"]) == len(sources)
    assert len(without_bulk["steps"]) == len(sources) + 3
    # Scope and revision negative controls are exercised by the regression tests.
    return {"source_commit": SOURCE_COMMIT, "claims_blob": CLAIMS_BLOB,
            "source_blobs": SOURCE_BLOBS, "independent_expected": expected,
            "cases": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_tree", type=Path)
    parser.add_argument("claims_path", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.source_tree, args.claims_path), indent=2, sort_keys=True))
