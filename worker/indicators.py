"""K151: count non-blank added code lines per area from `git log -p` output (pure functions; no I/O)."""

GROUPS = {
    "ops": ["worker/", "router/", "fabric/", "agent/", ".github/"],
    "core": ["runner/", "tasks/", "counter/", "probe/", "record/", "store/", "experiments/"],
}


def parse_added(diff_text):
    """{path: non-blank added line count} from `git log -p --since=7.days` output."""
    counts = {}
    path = None
    for line in (diff_text or "").splitlines():
        if line.startswith("+++ "):
            raw = line[4:].strip()
            if raw == "/dev/null":
                path = None
            else:
                path = raw[2:] if raw.startswith(("a/", "b/")) else raw
            continue
        if path is None or not line.startswith("+") or line.startswith("+++"):
            continue
        if line[1:].strip():
            counts[path] = counts.get(path, 0) + 1
    return counts


def group_counts(per_path):
    """{group: total} for paths under each group prefix; unmatched paths are ignored."""
    out = {name: 0 for name in GROUPS}
    for path, n in per_path.items():
        for name, prefixes in GROUPS.items():
            if any(path.startswith(prefix) for prefix in prefixes):
                out[name] += n
                break
    return out
