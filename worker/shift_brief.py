"""Deterministic <2 KB cold-start shift brief and single-item lookup (zero LLM calls).

    python3 -I worker/shift_brief.py [--repo .] [--queue-ref origin/pilot/lgn-20261115 | --queue-file PATH]
                                     [--prs-json PATH | --no-gh] [--item ID] [--max-bytes 2048]
"""
import argparse, datetime as dt, importlib.util, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAX_BYTES = 2048  # 2026-12-07 audit: queue.json 1.68 MB, QUEUE.md 495 KB, digest 24 KB -> <= 2 KB (~500 tok) brief
ITEM_MAX_BYTES = 1600     # single-item lookup cap so agents never dump queue.json in full
PRIORITY_PILLARS = ("P19", "P34", "P12", "P5e", "P42")


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _core_prefixes(repo):
    wi_path = os.path.join(repo, "worker", "indicators.py")
    if not os.path.isfile(wi_path):
        wi_path = os.path.join(HERE, "indicators.py")
    wi = _load_mod("_shift_worker_ind", wi_path)
    return tuple(wi.GROUPS["core"]) + ("distill/", "compose/")


def _git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)


def load_queue(repo, queue_ref="origin/pilot/lgn-20261115", queue_file=None):
    if queue_file:
        if not os.path.isfile(queue_file):
            return None
        with open(queue_file, encoding="utf-8") as fh:
            return json.load(fh)
    r = _git(repo, "show", f"{queue_ref}:audit/2026-11-17/queue.json")
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        return json.loads(r.stdout)
    except ValueError:
        return None


def format_item(queue, item_id, max_bytes=ITEM_MAX_BYTES):
    if not queue:
        raise SystemExit(f"queue unavailable while looking up {item_id}")
    item = next((i for i in queue.get("items", []) if i.get("id") == item_id), None)
    if item is None:
        raise SystemExit(f"queue item not found: {item_id}")
    by = {i.get("id"): i for i in queue.get("items", [])}
    waits = [b for b in item.get("blocked_by", []) if by.get(b, {}).get("status") != "done"]
    runs = item.get("runs") or []
    recent = [f"{r.get('at', '?')[:10]}:{r.get('outcome') or r.get('result', '?')[:30]}" for r in runs[-3:]]
    head = "\n".join([
        f"# {item['id']} [{item.get('status')}, value={item.get('value')}]",
        f"title: {item.get('title', '').strip()}",
        f"touches: {', '.join(item.get('touches') or []) or '(none)'}",
        f"blocked_by: {', '.join(item.get('blocked_by') or []) or '(none)'} | waiting: {', '.join(waits) or 'none'}",
        f"where: {item.get('where') or 'none'}",
        f"recent_runs ({len(runs)}): {'; '.join(recent) or 'none'}",
        "next:",
    ])
    nxt = (item.get("next") or "").strip()
    budget = max(80, max_bytes - len(head.encode("utf-8")) - 24)
    raw_nxt = nxt.encode("utf-8")
    if len(raw_nxt) > budget:
        nxt = raw_nxt[:budget].decode("utf-8", errors="ignore").rstrip() + " ... (truncated)"
    return f"{head}\n{nxt}\n"


def top_core_items(repo, queue, limit=5):
    if not queue:
        return []
    prefixes = _core_prefixes(repo)
    items = queue.get("items", [])
    by = {i.get("id"): i for i in items}
    scored = []
    for it in items:
        if it.get("status") != "open":
            continue
        iid = it.get("id", "")
        touches = it.get("touches") or []
        is_core = iid in PRIORITY_PILLARS or any(any(str(t).startswith(p) for p in prefixes) for t in touches)
        if not is_core:
            continue
        waits = [b for b in it.get("blocked_by", []) if by.get(b, {}).get("status") != "done"]
        unblocked = 0 if not waits else 1
        val = {"high": 0, "medium": 1, "low": 2}.get(it.get("value"), 3)
        pillar = 0 if iid in PRIORITY_PILLARS else (1 if iid.startswith("P") else 2)
        scored.append(((unblocked, val, pillar, iid), it, waits))
    scored.sort(key=lambda row: row[0])
    out = []
    for _, it, waits in scored[:limit]:
        out.append({
            "id": it["id"],
            "waits": waits,
            "touches": it.get("touches") or [],
            "title": (it.get("title") or "").split(":", 1)[0][:68],
        })
    return out


def store_baselines(repo):
    b_path = os.path.join(repo, "store", "build.py")
    q_path = os.path.join(repo, "store", "query.py")
    if not (os.path.isfile(b_path) and os.path.isfile(q_path) and os.path.isfile(os.path.join(repo, "store", "seeds.json"))):
        return []
    sb = _load_mod("_shift_store_build", b_path)
    sq = _load_mod("_shift_store_query", q_path)
    with tempfile.TemporaryDirectory() as td:
        db = sb.build(repo, os.path.join(td, "brief.db"), ref="nonexistent")
        try:
            w = sq.wins(db)
        finally:
            db.close()
    keys = [k for k in sorted(w) if k.endswith(" dev")] or sorted(w)
    lines = []
    for k in keys:
        row = w[k]
        best = row["parts"][0]
        part = str(row["best_single"]).replace("part:", "")
        ir = f"{best['ir_per_item']:.0f}" if best.get("ir_per_item") is not None else "n/a"
        task_name = k.replace("task:", "").replace(" dev", "")
        lines.append(f"- {task_name}: {part} {best['mean']:.3f} ({ir} Ir/it), oracle +{row['oracle_gap']:.3f}")
    return lines


def _run_json(cmd, repo):
    try:
        r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout or "null")
    except ValueError:
        return None


def open_prs(repo, prs_json=None, no_gh=False):
    """Open PRs, or None when they could not be read (never [] for a failure: "none" must mean none).
    gh pr list needs GraphQL, which Claude sessions cannot reach (2026-12-08: the brief said "none" with 6 open),
    so the REST list is tried next."""
    if prs_json:
        with open(prs_json, encoding="utf-8") as fh:
            return json.load(fh)
    if no_gh:
        return []
    got = _run_json(["gh", "pr", "list", "--limit", "8", "--json", "number,title,headRefName"], repo)
    if isinstance(got, list):
        return got
    got = _run_json(["gh", "api", "repos/{owner}/{repo}/pulls?state=open&per_page=8",
                     "--jq", "[.[] | {number, title, headRefName: .head.ref}]"], repo)
    return got if isinstance(got, list) else None


def _indicators_line(repo, queue):
    ind_path = os.path.join(repo, "audit", "periodic", "indicators.py")
    if not os.path.isfile(ind_path):
        return "State: indicators.py unavailable"
    ind = _load_mod("_shift_audit_ind", ind_path)
    parts = []
    conn = ind.connectors(repo)
    if conn:
        not_yet = [k.split(" (", 1)[0] for k, v in conn["by_connector"].items() if v != "used"]
        parts.append(f"conn {conn['used']}/{conn['total']} (not yet: {', '.join(not_yet) or 'none'})")
    if os.path.isfile(os.path.join(repo, "README.md")):
        cwe = ind.claims_without_evidence(repo)
        parts.append(f"claims_no_ev={cwe['count']}")
    prog = ind.progress(queue) if queue else None
    if prog:
        parts.append(
            f"7d: closed={prog['closed']} res_share={prog['result_share']} fail={prog['failed_attempts']}/{prog['worker_attempts']}"
        )
    return "State: " + " | ".join(parts) if parts else "State: (minimal)"


def _spine_line(repo, queue):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isfile(os.path.join(root, "worker", "spine.py")):
        return ""
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from worker import spine as S
        calls = S.load_calls(repo) if repo else []
        return S.format_one_liner(S.audit(queue or {"items": []}, calls, repo=repo))
    except Exception:
        return ""


def render_brief(repo, queue=None, prs=None, max_bytes=DEFAULT_MAX_BYTES):
    head = _git(repo, "rev-parse", "--short", "HEAD")
    sha = head.stdout.strip() if head.returncode == 0 else "no-git"
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    sl = _spine_line(repo, queue)
    lines = [
        f"# Shift Brief ({sha} @ {now_utc})",
        _indicators_line(repo, queue),
    ] + ([sl] if sl else []) + [
        "Next question: python3 -I worker/graph_q.py item|why|file|finding|tree|path|orphans|spine ARG (<=2 KB, not the queue)",
        "",
        "## Top Core Items",
    ]
    top = top_core_items(repo, queue, limit=5)
    if top:
        for it in top:
            w = f" waits={','.join(it['waits'])}" if it["waits"] else " ready"
            t = ",".join(it["touches"][:2]) or "-"
            lines.append(f"- {it['id']} ({w.strip()}; {t}): {it['title']}")
    else:
        lines.append("- (queue unavailable or no open core items)")

    base_lines = store_baselines(repo)
    lines += ["", "## Store Dev Baselines"] + (base_lines or ["- (none)"])

    lines += ["", "## Open PRs"]
    if prs is None:
        lines.append("- unavailable (gh could not list them; check before assuming none)")
    elif prs:
        for p in prs[:6]:
            lines.append(f"- #{p['number']}: {str(p.get('title', ''))[:58]}")
    else:
        lines.append("- none")

    out = "\n".join(lines) + "\n"
    while len(out.encode("utf-8")) > max_bytes and len(lines) > 5:
        lines.pop()
        out = "\n".join(lines + ["... (trimmed)"]) + "\n"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--queue-ref", default="origin/pilot/lgn-20261115")
    ap.add_argument("--queue-file")
    ap.add_argument("--prs-json")
    ap.add_argument("--no-gh", action="store_true")
    ap.add_argument("--item")
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    args = ap.parse_args(argv)

    repo = os.path.abspath(args.repo)
    queue = load_queue(repo, queue_ref=args.queue_ref, queue_file=args.queue_file)
    if args.item:
        sys.stdout.write(format_item(queue, args.item, max_bytes=min(args.max_bytes, ITEM_MAX_BYTES)))
        return 0
    prs = open_prs(repo, prs_json=args.prs_json, no_gh=args.no_gh)
    sys.stdout.write(render_brief(repo, queue=queue, prs=prs, max_bytes=args.max_bytes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
