"""P5e experiment: replay scored proposals on origin/proposals through staged selection (staged.py)."""
import base64
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(REPO, "runner", "proposals") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "runner", "proposals"))

from staged import staged_select  # noqa: E402

TASKS = ("optdigits", "text", "adult")
BATCH_SIZE = 16
LAM = 0.5
CUT = 0.1
MIN_PROPOSALS = 100
MAX_COST_RATIO = 0.60
MIN_BEATS_LINEAR_RECALL = 0.90
NAME_RE = re.compile(r"^prop-(\d+)-(\d+)$")

PLAN = (
    "P5e cheapest no-model-call test: replay every proposal on origin/proposals that has both peritem.json "
    "and result.json (matched in item count to runner/results/2026-11-20-p5a/dev-{task}.json label-linear) "
    "through runner/proposals/staged.py staged_select on centered per-item differences d_i = cand_i - linear_i "
    "across 4 folds [n//8, n//4, n//2, n] (lam=0.5, cut=0.1). Compare two protocols: (1) batch_halving in "
    "chronological batches of 16 per task (keep=0.5) and (2) online_evalue one proposal at a time (keep=1.0). "
    "Decision rule, fixed before the run: invalid if data cannot be read or total_proposals < 100; "
    "holds if at least one protocol achieves cost_ratio <= 0.60, front_recall == 1.0 (all Pareto-front valid "
    "proposals kept), and beats_linear_recall >= 0.90; fails otherwise."
)


def _unpack_peritem(p):
    if not isinstance(p, dict) or "n" not in p:
        return None
    n = int(p["n"])
    if "score_bits" in p:
        bits = base64.b64decode(p["score_bits"])
        return [(bits[i // 8] >> (i % 8)) & 1 for i in range(n)]
    scores = p.get("scores")
    return list(scores) if isinstance(scores, list) and len(scores) == n else None


def _sort_key(name):
    m = NAME_RE.match(name)
    return (1, int(m.group(1)), int(m.group(2)), name) if m else (0, 0, 0, name)


def _git_batch(repo, ref, paths):
    if not paths:
        return []
    inp = "".join(f"{ref}:{p}\n" for p in paths).encode("utf-8")
    p = subprocess.run(["git", "-C", repo, "cat-file", "--batch"], input=inp, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"git cat-file --batch failed: {p.stderr.decode(errors='replace').strip()}")
    raw = p.stdout
    out = []
    idx = 0
    for _ in paths:
        nl = raw.index(b"\n", idx)
        header = raw[idx:nl].decode("utf-8", "replace").split()
        if len(header) >= 2 and header[1] == "missing":
            idx = nl + 1
            out.append(None)
            continue
        size = int(header[2])
        body = raw[nl + 1:nl + 1 + size]
        idx = nl + 1 + size + 1
        try:
            out.append(json.loads(body))
        except ValueError:
            out.append(None)
    return out


def _ensure_proposals_ref(repo):
    for ref in ("origin/proposals", "proposals"):
        r = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "--quiet", ref],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return ref
    f = subprocess.run(["git", "-C", repo, "fetch", "-q", "origin", "proposals:refs/remotes/origin/proposals"],
                       capture_output=True, text=True)
    if f.returncode != 0:
        raise RuntimeError(f"could not fetch origin/proposals: {f.stderr.strip()}")
    return "origin/proposals"


def _load_live(repo=REPO):
    linear = {}
    for t in TASKS:
        path = os.path.join(repo, "runner", "results", "2026-11-20-p5a", f"dev-{t}.json")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        linear[t] = [int(it["score"]) for it in data["candidates"]["label-linear"]["items"]]
    ref = _ensure_proposals_ref(repo)
    ls = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only", ref, "proposals/"],
                        capture_output=True, text=True)
    if ls.returncode != 0:
        raise RuntimeError(f"git ls-tree failed: {ls.stderr.strip()}")
    names = ls.stdout.split()
    per_paths = {}
    res_paths = {}
    for p in names:
        parts = p.split("/")
        if len(parts) != 3:
            continue
        if parts[2] == "peritem.json":
            per_paths[parts[1]] = p
        elif parts[2] == "result.json":
            res_paths[parts[1]] = p
    both = sorted(set(per_paths) & set(res_paths), key=_sort_key)
    per_objs = _git_batch(repo, ref, [per_paths[n] for n in both])
    res_objs = _git_batch(repo, ref, [res_paths[n] for n in both])
    records = []
    skipped = 0
    for name, per, res in zip(both, per_objs, res_objs):
        scores = _unpack_peritem(per)
        if not isinstance(res, dict) or scores is None:
            skipped += 1
            continue
        task = res.get("task")
        if task not in linear or len(scores) != len(linear[task]):
            skipped += 1
            continue
        records.append({
            "name": name,
            "task": task,
            "valid": bool(res.get("valid")),
            "beats_linear": bool(res.get("beats_linear")),
            "mean": res.get("mean"),
            "se": res.get("se"),
            "ir_per_item": res.get("ir_per_item"),
            "ir_per_item_with_startup": res.get("ir_per_item_with_startup"),
            "scores": scores,
        })
    return f"{ref}:proposals/", linear, records, skipped


def _load_fixture(path):
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    linear = {t: [int(x) for x in v] for t, v in raw["linear"].items()}
    records = []
    skipped = 0
    for r in sorted(raw["proposals"], key=lambda x: _sort_key(x["name"])):
        scores = r.get("scores")
        if scores is None and r.get("peritem") is not None:
            scores = _unpack_peritem(r["peritem"])
        task = r.get("task")
        if scores is None or task not in linear or len(scores) != len(linear[task]):
            skipped += 1
            continue
        records.append({
            "name": r["name"],
            "task": task,
            "valid": bool(r.get("valid")),
            "beats_linear": bool(r.get("beats_linear")),
            "mean": r.get("mean"),
            "se": r.get("se"),
            "ir_per_item": r.get("ir_per_item"),
            "ir_per_item_with_startup": r.get("ir_per_item_with_startup"),
            "scores": [int(x) for x in scores],
        })
    return path, linear, records, skipped


def _front_names(records):
    valid = []
    for r in records:
        cost = r.get("ir_per_item_with_startup")
        if cost is None:
            cost = r.get("ir_per_item")
        if r.get("valid") and cost is not None and r.get("mean") is not None and r.get("se") is not None:
            valid.append(dict(r, _cost=float(cost)))
    front = set()
    for p in valid:
        beaten = any(
            b is not p
            and b["task"] == p["task"]
            and b["mean"] >= p["mean"] - p["se"]
            and b["_cost"] < p["_cost"]
            for b in valid
        )
        if not beaten:
            front.add(p["name"])
    return front


def _folds(n):
    return [n // 8, n // 4, n // 2, n]


def _eval_protocol(by_task, linear, front, proto):
    per_task = {}
    tot_props = 0
    tot_full = 0
    tot_scored = 0
    tot_bl = 0
    tot_bl_kept = 0
    tot_front = 0
    tot_front_kept = 0

    for task, recs in sorted(by_task.items()):
        n = len(linear[task])
        folds = _folds(n)
        diffs = {r["name"]: [float(c - l) for c, l in zip(r["scores"], linear[task])] for r in recs}
        kept = set()
        scored = 0
        if proto == "batch_halving":
            for start in range(0, len(recs), BATCH_SIZE):
                batch = recs[start:start + BATCH_SIZE]
                sub = {r["name"]: diffs[r["name"]] for r in batch}
                res = staged_select(sub, folds, lam=LAM, cut=CUT, keep=0.5)
                kept.update(res["survivors"])
                scored += res["scored_items"]
        elif proto == "online_evalue":
            for r in recs:
                res = staged_select({r["name"]: diffs[r["name"]]}, folds, lam=LAM, cut=CUT, keep=1.0)
                kept.update(res["survivors"])
                scored += res["scored_items"]
        else:
            raise ValueError(proto)

        full = len(recs) * n
        bl_names = {r["name"] for r in recs if r["beats_linear"]}
        fr_names = {r["name"] for r in recs if r["name"] in front}
        bl_kept = len(bl_names & kept)
        fr_kept = len(fr_names & kept)
        per_task[task] = {
            "proposals": len(recs),
            "kept": len(kept),
            "full_items": full,
            "scored_items": scored,
            "cost_ratio": round(scored / full, 6) if full else 0.0,
            "beats_linear_total": len(bl_names),
            "beats_linear_kept": bl_kept,
            "beats_linear_recall": round(bl_kept / len(bl_names), 6) if bl_names else 1.0,
            "front_total": len(fr_names),
            "front_kept": fr_kept,
            "front_recall": round(fr_kept / len(fr_names), 6) if fr_names else 1.0,
        }
        tot_props += len(recs)
        tot_full += full
        tot_scored += scored
        tot_bl += len(bl_names)
        tot_bl_kept += bl_kept
        tot_front += len(fr_names)
        tot_front_kept += fr_kept

    return {
        "total_proposals": tot_props,
        "full_items": tot_full,
        "scored_items": tot_scored,
        "cost_ratio": round(tot_scored / tot_full, 6) if tot_full else 0.0,
        "beats_linear_total": tot_bl,
        "beats_linear_kept": tot_bl_kept,
        "beats_linear_recall": round(tot_bl_kept / tot_bl, 6) if tot_bl else 1.0,
        "front_total": tot_front,
        "front_kept": tot_front_kept,
        "front_recall": round(tot_front_kept / tot_front, 6) if tot_front else 1.0,
        "by_task": per_task,
    }


def run():
    override = os.environ.get("EXAGIUM_STAGED_FIXTURE")
    try:
        source, linear, records, skipped = _load_fixture(override) if override else _load_live(REPO)
    except Exception as exc:
        return {"status": "invalid", "reason": f"failed to load proposals replay data: {exc}"}

    if len(records) < MIN_PROPOSALS:
        return {
            "status": "invalid",
            "source": source,
            "total_proposals": len(records),
            "skipped": skipped,
            "reason": f"need >= {MIN_PROPOSALS} matched proposals, found {len(records)}",
        }

    by_task = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(r)
    front = _front_names(records)
    protocols = {
        "batch_halving": _eval_protocol(by_task, linear, front, "batch_halving"),
        "online_evalue": _eval_protocol(by_task, linear, front, "online_evalue"),
    }
    return {
        "status": "ok",
        "source": source,
        "total_proposals": len(records),
        "skipped": skipped,
        "front_names": sorted(front),
        "protocols": protocols,
    }


def rule(result):
    if not isinstance(result, dict) or result.get("status") != "ok":
        why = result.get("reason", "non-ok status") if isinstance(result, dict) else "invalid result"
        return {"verdict": "invalid", "why": str(why)}
    n = result.get("total_proposals") or 0
    if n < MIN_PROPOSALS or not isinstance(result.get("protocols"), dict):
        return {"verdict": "invalid", "why": f"need >= {MIN_PROPOSALS} proposals and protocols dict (got {n})"}

    passing = []
    summaries = []
    for name in ("batch_halving", "online_evalue"):
        p = result["protocols"].get(name)
        if not isinstance(p, dict):
            return {"verdict": "invalid", "why": f"missing protocol {name}"}
        summaries.append(
            f"{name}: cost_ratio={p['cost_ratio']:.4f}, front_recall={p['front_recall']:.4f} "
            f"({p['front_kept']}/{p['front_total']}), beats_linear_recall={p['beats_linear_recall']:.4f} "
            f"({p['beats_linear_kept']}/{p['beats_linear_total']})"
        )
        if (p["cost_ratio"] <= MAX_COST_RATIO
                and p["front_recall"] == 1.0
                and p["beats_linear_recall"] >= MIN_BEATS_LINEAR_RECALL):
            passing.append((p["cost_ratio"], name))

    if passing:
        passing.sort()
        winners = [name for _, name in passing]
        return {
            "verdict": "holds",
            "why": f"{', '.join(winners)} passed (n={n}): " + "; ".join(summaries),
        }
    return {
        "verdict": "fails",
        "why": f"no protocol met cost_ratio <= {MAX_COST_RATIO}, front_recall == 1.0, "
               f"beats_linear_recall >= {MIN_BEATS_LINEAR_RECALL} (n={n}): " + "; ".join(summaries),
    }
