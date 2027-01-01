"""Independent fixed-point reachability check for the predeclared snapshot replay.
Run against a pinned source checkout; the implementation can reside in another
checkout. Only repository source, fact metadata and status are read.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from facts.impact import reconcile, timestamp  # noqa: E402
from facts.provenance import ProvenanceGraph  # noqa: E402


def fixed_point(graph, root):
    """Reference closure by scanning the entire edge relation, not graph BFS."""
    reached = {root}
    while True:
        next_set = reached | {dst for src, dests in graph.edges.items()
                              if src in reached for dst in dests}
        if reached == next_set:
            return reached - {root}
        reached = next_set


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("status", type=Path)
    p.add_argument("--as-of", required=True)
    p.add_argument("--expect", nargs="*", required=True)
    args = p.parse_args()
    register = json.loads((args.root / "facts/register.json").read_text())
    status = json.loads(args.status.read_text())
    start = time.perf_counter_ns()
    graph = ProvenanceGraph.from_repo(args.root)
    graph_ns = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    report = reconcile(register, status, graph, timestamp(args.as_of))
    reconcile_ns = time.perf_counter_ns() - start
    assert set(report["review_intents"]) == set(args.expect)
    edges_traversable, checked_paths = 0, 0
    for fid, row in report["review_intents"].items():
        seed = "fact:" + fid
        oracle = fixed_point(graph, seed)
        assert set(row["review_targets"]) == set(row["paths"]) == oracle
        for target, path in row["paths"].items():
            assert path[0] == seed and path[-1] == target
            assert all(dst in graph.edges.get(src, {}) for src, dst in zip(path, path[1:]))
            checked_paths += 1
        edges_traversable += sum(len(graph.edges.get(x, {})) for x in oracle | {seed})
    report["replay"] = {"checked_paths": checked_paths, "reachable_edges": edges_traversable,
                        "source_graph_build_ns": graph_ns, "reconcile_ns": reconcile_ns,
                        "report_bytes": len(json.dumps(report, sort_keys=True).encode()),
                        "expected_roots": sorted(args.expect), "closure_equal": True}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
