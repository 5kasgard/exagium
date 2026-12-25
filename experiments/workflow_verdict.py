"""Workflow verdict: keep, merge or archive each workflow file, from hand-written rows (no network, no secrets)."""

import re

PLAN = """Verdict per workflow file, from its row {name, idle_days, refs, named_by_open_item, shape_twin}.
archive = no run in 14 days AND no code reference AND no open or parked item naming it.
merge = same job shape as another workflow, differing only by target (the 7 *-deploy.yml).
keep = otherwise. Pure: the rows below are hand-written, so nothing is read from the network or the repository."""

ROWS = [
    {"name": "old-report.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "a-deploy.yml", "idle_days": 1, "refs": ["x.py"], "named_by_open_item": False, "shape_twin": True},
    {"name": "live.yml", "idle_days": 1, "refs": [], "named_by_open_item": False, "shape_twin": False},
]


def triggers(text):
    """Sorted event names under the top-level `on:` key, found by indentation (no yaml library)."""
    keys, on = [], False
    for line in text.splitlines():
        if re.match(r"^on:", line):
            rest = line.split(":", 1)[1].strip()
            if rest:
                return sorted(k.strip() for k in rest.strip("[]").split(",") if k.strip())
            on = True
            continue
        if on and line and line[0] not in " #":
            break
        m = re.match(r"^  ([A-Za-z_]+):", line)
        if on and m:
            keys.append(m.group(1))
    return sorted(keys)


def verdict(row):
    if row["idle_days"] >= 14 and not row["refs"] and not row["named_by_open_item"]:
        return "archive"
    if row["shape_twin"]:
        return "merge"
    return "keep"


def run():
    return {"verdicts": {r["name"]: verdict(r) for r in ROWS},
            "triggers": {r["name"]: triggers(r.get("text", "")) for r in ROWS}}


META = {"experiment": "workflow_verdict"}
OK_VERDICTS = ("keep", "merge", "archive")


def rule(result):
    rows = result.get("rows") if isinstance(result, dict) else None
    if not isinstance(rows, list) or not rows:
        return {"verdict": "invalid", "why": "no rows in result"}
    for r in rows:
        if not isinstance(r, dict):
            return {"verdict": "fails", "why": f"row is not a dict: {r!r}"}
        name = r.get("name")
        if r.get("verdict") not in OK_VERDICTS:
            return {"verdict": "fails", "why": f"{name}: verdict {r.get('verdict')!r} is not keep, merge or archive"}
        if r["verdict"] == "archive":
            days = r.get("last_run_days")
            if not isinstance(days, (int, float)) or days < 14:
                return {"verdict": "fails", "why": f"{name}: archived but last_run_days is {days!r}, not >= 14"}
            if r.get("refs"):
                return {"verdict": "fails", "why": f"{name}: archived but has references {r['refs']}"}
            if r.get("items"):
                return {"verdict": "fails", "why": f"{name}: archived but named by open items {r['items']}"}
    return {"verdict": "holds", "why": f"{len(rows)} rows, each keep, merge or a valid archive"}
