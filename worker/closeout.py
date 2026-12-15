"""Deterministic session closeout generator from one structured JSON delta (zero LLM calls).

    python3 -I worker/closeout.py --in DELTA.json [--repo .] [--write-author-log] [--handoff-out PATH]
                                  [--queue-wt WT] [--print-readme-row] [--dry-run]
"""
import argparse, datetime as dt, glob, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROLE_REL = {"author", "verifier", "integrator"}
ATTRIBUTION_SOURCES = {"runtime-api", "owner-declared", "unexposed-harness"}


def _now_iso():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _nonempty_str(x):
    return isinstance(x, str) and bool(x.strip())


def _str_list(x, nonempty=True):
    return isinstance(x, list) and (not nonempty or len(x) > 0) and all(_nonempty_str(v) for v in x)


def known_author_cards(repo):
    known = set()
    for p in sorted(glob.glob(os.path.join(repo, "authors", "cards", "*.json"))):
        stem = os.path.basename(p)[:-5]
        try:
            with open(p, encoding="utf-8") as fh:
                c = json.load(fh)
        except ValueError:
            continue
        if (isinstance(c, dict) and c.get("id") == f"author:{stem}"
                and all(_nonempty_str(c.get(k)) for k in ("name", "provider", "kind", "first_seen", "source"))
                and "model" in c and (c["model"] is None or _nonempty_str(c["model"]))
                and _str_list(c.get("harnesses")) and _str_list(c.get("roles"))):
            known.add(c["id"])
    return known


def build_author_log(delta, repo):
    lid = delta.get("id")
    if not _nonempty_str(lid):
        raise ValueError("delta.id must be a non-empty string")
    now = _now_iso()
    started = delta.get("started_at") or now
    finished = delta.get("finished_at") or now
    harness = delta.get("harness")
    summary = delta.get("summary")
    if not all(_nonempty_str(v) for v in (started, finished, harness, summary)):
        raise ValueError("started_at, finished_at, harness, and summary must be non-empty strings")

    sref = delta.get("session_ref")
    cseg = delta.get("context_segment")
    via = delta.get("via_account")
    asrc = delta.get("attribution_source")
    for field_name, val in (("session_ref", sref), ("context_segment", cseg), ("via_account", via)):
        if val is not None and not _nonempty_str(val):
            raise ValueError(f"{field_name} must be null or a non-empty string")
    if asrc is not None and (not isinstance(asrc, str) or asrc not in ATTRIBUTION_SOURCES):
        raise ValueError(f"attribution_source must be one of {sorted(ATTRIBUTION_SOURCES)}, got {asrc!r}")

    commits = [] if delta.get("commits") is None else delta.get("commits")
    files = [] if delta.get("files") is None else delta.get("files")
    if not (_str_list(commits, nonempty=False) and _str_list(files, nonempty=False)):
        raise ValueError("commits and files must be lists of non-empty strings")

    parts = delta.get("participants")
    if not isinstance(parts, list) or not parts:
        raise ValueError("participants must be a non-empty list")
    known = known_author_cards(repo)
    for p in parts:
        if not (isinstance(p, dict) and _nonempty_str(p.get("author"))
                and p.get("role") in ROLE_REL and _str_list(p.get("targets"))):
            raise ValueError(f"invalid participant entry: {p!r}")
        if p["author"] not in known:
            raise ValueError(f"unknown author card {p['author']!r} (not valid under authors/cards/)")

    out = {
        "id": lid,
        "started_at": started,
        "finished_at": finished,
        "harness": harness,
    }
    if sref is not None:
        out["session_ref"] = sref
    if cseg is not None:
        out["context_segment"] = cseg
    if via is not None:
        out["via_account"] = via
    if asrc is not None:
        out["attribution_source"] = asrc
    out.update({
        "summary": summary,
        "participants": parts,
        "commits": commits,
        "files": files,
    })
    return out


def format_readme_row(row, repo="."):
    if not (isinstance(row, dict) and all(_nonempty_str(row.get(k)) for k in ("date", "summary", "evidence"))):
        raise ValueError("readme_row requires non-empty date, summary, and evidence fields")
    line = f"| {row['date'].strip()} | {row['summary'].strip()} | {row['evidence'].strip()} |"
    ind_path = os.path.join(repo, "audit", "periodic", "indicators.py")
    if os.path.isfile(ind_path):
        ind = _load_mod("_closeout_ind", ind_path)
        if ind.NUMBER.search(line) and not ind.EVIDENCE.search(line):
            raise ValueError("README row states a measured number without an evidence pointer")
    return line


def render_handoff(delta):
    authors = ", ".join(p["author"] for p in delta.get("participants", []))
    when = delta.get("finished_at") or _now_iso()
    sref = delta.get("session_ref") or "none"
    lines = [
        f"<!-- recorded_by: {authors} (session {sref}) · when: {when} · kind: generated (worker/closeout.py) -->",
        f"# Handoff: {delta['id']}",
        "",
        "## Summary",
        f"- {delta['summary']}",
    ]
    prs = delta.get("prs") or []
    if prs:
        lines += ["", "## PRs", "| PR | Title | Merge SHA | `unit` run |", "|---|---|---|---|"]
        for pr in prs:
            lines.append(
                f"| #{pr['number']} | {pr.get('title', '')} | `{pr.get('merge_sha', 'open')}` | `{pr.get('unit_run', '-')}` |"
            )
    runs = delta.get("runs") or []
    if runs:
        lines += ["", "## Measured Runs"]
        for r in runs:
            lines.append(f"- `{r.get('name', 'run')}` (run `{r.get('id', '?')}`): **{r.get('verdict', '?')}** — {r.get('note', '')}")
    prios = delta.get("next_priorities") or []
    if prios:
        lines += ["", "## Next Priorities"] + [f"- {x}" for x in prios]
    lines += ["", "## Spend", f"- {delta.get('spend') or '$0 paid API calls'}", ""]
    return "\n".join(lines)


def add_note(nxt, note):
    """Append a shift note to an item's spec, once. Notes used to be prepended, which pushed K201's pre-registered
    rule past the 1500 chars the code reviewer reads (tier.py next[:1500]; backlog.REVIEW_SEEN): PR #493 was refused
    for a 'truncated' rule on 2026-12-11. The spec stays first; the note goes after it."""
    nxt = nxt or ""
    if note[:40] in nxt:
        return nxt
    return (nxt.rstrip() + " " + note.strip()).strip()


def apply_queue_updates(wt, moves=None, notes=None):
    sys.path.insert(0, HERE)
    import queue_ops as Q  # noqa: E402
    moved = []
    for m in (moves or []):
        rc = Q.move(wt, m["actor"], m["id"], m["outcome"], m["reason"])
        if rc != 0:
            raise RuntimeError(f"queue_ops.move failed for {m['id']}")
        moved.append(m["id"])
    updated_notes = []
    if notes:
        pushed = False
        for _ in range(Q.TRIES):
            Q.sync(wt)
            q = Q.load(wt)
            by = {i["id"]: i for i in q["items"]}
            updated_notes = []
            for iid, prefix in notes.items():
                if iid not in by:
                    raise ValueError(f"queue item not found for note update: {iid}")
                nxt = add_note(by[iid].get("next", ""), prefix)
                if nxt != by[iid].get("next", ""):
                    by[iid]["next"] = nxt
                    updated_notes.append(iid)
            Q.save(wt, q)
            if not updated_notes:
                pushed = True
                break
            if Q.commit_push(wt, f"closeout: update queue notes ({', '.join(updated_notes)})"):
                pushed = True
                break
        if not pushed:
            raise RuntimeError("Q.commit_push failed after TRIES")
    return {"moved": moved, "updated_notes": updated_notes}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--write-author-log", action="store_true")
    ap.add_argument("--handoff-out")
    ap.add_argument("--queue-wt")
    ap.add_argument("--print-readme-row", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    repo = os.path.abspath(args.repo)
    with open(args.in_path, encoding="utf-8") as fh:
        delta = json.load(fh)

    author_log = build_author_log(delta, repo)
    handoff_text = render_handoff(delta)
    readme_row = format_readme_row(delta["readme_row"], repo=repo) if delta.get("readme_row") else None
    moves = delta.get("queue_moves") or []
    notes = delta.get("queue_notes") or {}

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "author_log_id": author_log["id"],
            "handoff_bytes": len(handoff_text.encode("utf-8")),
            "readme_row": readme_row,
            "queue_moves": [m.get("id") for m in moves],
            "queue_notes": sorted(notes),
        }, indent=1))
        return 0

    if args.write_author_log:
        out_p = os.path.join(repo, "authors", "log", f"{author_log['id']}.json")
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as fh:
            json.dump(author_log, fh, indent=2)
            fh.write("\n")
    if args.handoff_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.handoff_out)), exist_ok=True)
        with open(args.handoff_out, "w", encoding="utf-8") as fh:
            fh.write(handoff_text)
    if args.queue_wt and (moves or notes):
        res = apply_queue_updates(args.queue_wt, moves=moves, notes=notes)
        print(json.dumps(res))
    if args.print_readme_row and readme_row:
        print(readme_row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
