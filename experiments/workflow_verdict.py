"""Workflow verdict: keep, merge or archive each workflow file, from hand-written rows (no network, no secrets)."""

PLAN = """Verdict per workflow file, from its row {name, idle_days, refs, named_by_open_item, shape_twin}.
archive = no run in 14 days AND no code reference AND no open or parked item naming it.
merge = same job shape as another workflow, differing only by target (the 7 *-deploy.yml).
keep = otherwise. Pure: the rows below are hand-written, so nothing is read from the network or the repository."""

ROWS = [
    {"name": "old-report.yml", "idle_days": 30, "refs": [], "named_by_open_item": False, "shape_twin": False},
    {"name": "a-deploy.yml", "idle_days": 1, "refs": ["x.py"], "named_by_open_item": False, "shape_twin": True},
    {"name": "live.yml", "idle_days": 1, "refs": [], "named_by_open_item": False, "shape_twin": False},
]


def verdict(row):
    if row["idle_days"] >= 14 and not row["refs"] and not row["named_by_open_item"]:
        return "archive"
    if row["shape_twin"]:
        return "merge"
    return "keep"


def run():
    return {"verdicts": {r["name"]: verdict(r) for r in ROWS}}


def rule(result):
    return {"verdict": "invalid", "why": "stub until the trap rows are checked"}
