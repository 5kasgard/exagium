"""Replay current history exposure over a pinned historical queue, not actual past prompts."""
import argparse
import ast
import collections
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "worker"))
import split as SP
import repo_index as RI
import code_job as CJ


def size(obj):
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def run(repo, queue, inventory):
    items = queue["items"]
    by_id = {i["id"]: i for i in items}
    histories = collections.defaultdict(list)
    derived, derived_resolved, generated = 0, 0, 0
    for i in items:
        if i.get("split_from"):
            histories[i["split_from"]].append(i)
        generated += i.get("origin") == "generated"
        for ev in i.get("runs") or []:
            for ref in ev.get("derived_from") or []:
                derived += 1
                derived_resolved += SP.G.resolve_event(queue, ref) is not None
    # Compare exact text to original main's trusted outcome_line function.
    namespace = {"CJ": CJ}
    src = ast.parse((pathlib.Path(repo) / "worker/split.py").read_text())
    func = next(n for n in src.body if isinstance(n, ast.FunctionDef) and n.name == "outcome_line")
    exec(compile(ast.Module(body=[func], type_ignores=[]), "pinned outcome_line", "exec"), namespace)
    old = namespace["outcome_line"]
    mods = RI.build(repo)
    preferred = {m["path"] for m in mods if CJ.allowed(m["path"])}
    rows = []
    for pid, children in sorted(histories.items()):
        if pid not in by_id:
            rows.append({"parent": pid, "missing_parent": True, "children": len(children)})
            continue
        p = by_id[pid]
        hist = [(k["id"], *SP.outcome_observation(k)) for k in children]
        txt = "\n".join(line for _, line, _ in hist)
        qry, explicit = RI.context_query(p, inventory)
        selected = RI.context_rank(mods, inventory, qry, 8, preferred=preferred, explicit=explicit)
        # Do not mislabel a materialized history replay as the real full prompt.
        manifest = SP.formulation_inputs(p, hist, selected, "history replay only\n" + txt)
        manifest["at_enqueue"] = SP.formulation_snapshot_check(manifest, queue)
        checks = manifest["at_enqueue"]
        ref = {"formulation_inputs_ref": {"item": children[0]["id"], "sha256": SP.formulation_digest(manifest)}}
        rows.append({"parent": pid, "children": len(children),
                     "history_bytes": len(txt.encode("utf-8", errors="surrogatepass")),
                     "manifest_bytes": size({"formulation_inputs": manifest}), "sibling_reference_bytes": size(ref),
                     "history_without_event": len(checks["history_without_event"]),
                     "unresolved": len(checks["unresolved_history"]),
                     "changed_at_same_snapshot": len(checks["history_changed"]),
                     "text_matches_old": sum(line == old(k) for k, (_, line, _) in zip(children, hist)),
                     "pinned_artifacts": sum("artifact" in m for m in selected)})
    ok = [r for r in rows if not r.get("missing_parent")]
    metrics = dict(items=len(items), events=sum(len(i.get("runs") or []) for i in items),
                   generated=generated, recorded_derived_event_refs=derived, resolved_derived_event_refs=derived_resolved,
                   split_children=sum(len(v) for v in histories.values()), parents=len(histories),
                   missing_parent=sum(bool(r.get("missing_parent")) for r in rows),
                   history_without_event=sum(r["history_without_event"] for r in ok),
                   unresolved=sum(r["unresolved"] for r in ok),
                   changed_at_same_snapshot=sum(r["changed_at_same_snapshot"] for r in ok),
                   old_text_matches=sum(r["text_matches_old"] for r in ok),
                   history_bytes=sum(r["history_bytes"] for r in ok), manifest_bytes=sum(r["manifest_bytes"] for r in ok),
                   median_manifest_bytes=statistics.median(r["manifest_bytes"] for r in ok),
                   max_manifest_bytes=max(r["manifest_bytes"] for r in ok),
                   median_sibling_reference_bytes=statistics.median(r["sibling_reference_bytes"] for r in ok))
    metrics["resolvable_history_events"] = sum(r["children"] for r in ok) - metrics["history_without_event"] - metrics["unresolved"]
    return {"metrics": metrics, "parents": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--queue-file", type=pathlib.Path, required=True)
    ap.add_argument("--inventory", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    result = run(a.repo, json.loads(a.queue_file.read_bytes()), json.loads(a.inventory.read_bytes()))
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["metrics"]))
