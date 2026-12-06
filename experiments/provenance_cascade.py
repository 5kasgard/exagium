"""P26d experiment: derivation-aware provenance graph with revocation/invalidation cascade.

Tests ProvenanceGraph against the real repository and a planted controlled experiment
inside a temporary copy of the real repository (all 21 real facts and 76 real cards
acting as live decoys), planting one changed fact and one refuted card claim.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from facts.provenance import ProvenanceGraph, SCAN_EXTS, SKIP_DIRS  # noqa: E402

PLAN = (
    "Build ProvenanceGraph on the real repo (facts/register.json + research/cards/*.md) "
    "to record real node/edge counts, and run a planted controlled experiment in a temp "
    "copy of the real repo (all real facts, cards, and repo files as live decoys) with "
    "one changed fact (multi-hop dependants) and one refuted card claim (multi-hop "
    "dependants). Rule, fixed before the run: holds iff misses == 0 and extras <= 1 on "
    "both planted cases AND the real-repo graph has non-zero facts and cards; fails "
    "otherwise; invalid on missing data or error."
)


def _copy_repo_for_experiment(src_root: Path, dst_root: Path) -> None:
    """Copy real facts, research cards, workflows, and scannable repo files into dst_root."""
    for dirpath, dirnames, filenames in os.walk(src_root):
        rel_dir = Path(dirpath).relative_to(src_root)
        # Keep .github/workflows for path resolution, skip other hidden/heavy dirs
        if rel_dir == Path("."):
            dirnames[:] = sorted(
                d for d in dirnames if d not in (SKIP_DIRS - {".github"})
            )
        elif rel_dir == Path(".github"):
            dirnames[:] = [d for d in dirnames if d == "workflows"]
        else:
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)

        out_dir = dst_root / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            if fn.endswith(SCAN_EXTS) or (rel_dir / fn).as_posix() in {
                "router/bench4",
                "router/review/checker-consistency",
            }:
                shutil.copy2(Path(dirpath) / fn, out_dir / fn)


def _eval_case(graph: ProvenanceGraph, seed: str, expected: set[str], decoys: set[str]) -> dict:
    res = graph.invalidate_cascade(seed)
    flagged = set(res["affected"])
    misses = sorted(expected - flagged)
    extras = sorted(flagged - expected)
    decoy_hits = sorted(decoys & flagged)
    return {
        "seed": seed,
        "expected": sorted(expected),
        "flagged": sorted(flagged),
        "misses": misses,
        "extras": extras,
        "miss_count": len(misses),
        "extra_count": len(extras),
        "decoy_hits": decoy_hits,
        "paths": res["paths"],
    }


def run() -> dict:
    # 1. Real repository graph
    real_graph = ProvenanceGraph.from_repo(REPO_ROOT)
    real_summary = real_graph.summary()

    # 2. Planted controlled experiment in a temp copy of the real repo
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _copy_repo_for_experiment(Path(REPO_ROOT), root)

        # Append planted-dataset fact to the copied real facts/register.json
        reg_path = root / "facts" / "register.json"
        register = json.loads(reg_path.read_text(encoding="utf-8"))
        register["facts"].append(
            {
                "id": "planted-dataset",
                "probe": {"kind": "sha256_url", "url": "https://example.org/planted.csv"},
                "value": "abc123",
                "recheck_days": 1,
                "cited_by": ["worker/planted_train.py", "queue P901"],
            }
        )
        reg_path.write_text(json.dumps(register, indent=1), encoding="utf-8")

        (root / "worker" / "planted_train.py").write_text(
            '"""Planted consumer of planted-dataset."""\n',
            encoding="utf-8",
        )

        # Card R900 shares the planted-dataset URL and informs P902
        (root / "research" / "cards" / "R900.md").write_text(
            "# Literature card R900: Planted dataset card\n\n"
            "Made by the queue worker (P7 in P8).\n\n"
            "Informs: P902\n\n"
            "## Measured (1)\n"
            "- **result**: Baseline accuracy on planted dataset. — \"quote\" "
            "[paper: Planted, 2025; https://example.org/planted.csv]\n",
            encoding="utf-8",
        )
        # Card R901 cites R900 (cross-card hop)
        (root / "research" / "cards" / "R901.md").write_text(
            "# Literature card R901: Downstream synthesis\n\n"
            "Made by the queue worker (P7 in P8).\n\n"
            "Builds on R900.\n\n"
            "## Reported (1)\n"
            "- **result**: Follow-up finding. — \"quote\" "
            "[paper: Synthesis, 2025; https://example.org/synth.pdf]\n",
            encoding="utf-8",
        )
        # Repo file referencing research/cards/R900.md
        (root / "router" / "planted_eval.py").write_text(
            '"""Uses research/cards/R900.md for scoring."""\n',
            encoding="utf-8",
        )

        # Refuted card claim case: R800#1 is refuted, R800#2 is valid
        (root / "research" / "cards" / "R800.md").write_text(
            "# Literature card R800: Claim refutation target\n\n"
            "Made by the queue worker (P7 in P8).\n\n"
            "Informs: P801\n\n"
            "## Reported (2)\n"
            "- **result**: Refuted claim one. — \"bad quote\" "
            "[paper: Retracted, 2024; https://example.org/retracted.pdf]\n"
            "- **method**: Unrelated valid claim two. — \"good quote\" "
            "[paper: Valid, 2024; https://example.org/valid.pdf]\n",
            encoding="utf-8",
        )
        # R801 cites R800 and informs P802
        (root / "research" / "cards" / "R801.md").write_text(
            "# Literature card R801: Cites R800\n\n"
            "Made by the queue worker (P7 in P8).\n\n"
            "Informs: P802\n\n"
            "Depends on R800.\n\n"
            "## Reported (1)\n"
            "- **result**: Downstream claim. — \"quote\" "
            "[paper: Downstream, 2025; https://example.org/down.pdf]\n",
            encoding="utf-8",
        )
        # R802 has a claim sharing the retracted URL
        (root / "research" / "cards" / "R802.md").write_text(
            "# Literature card R802: Shares retracted URL\n\n"
            "Made by the queue worker (P7 in P8).\n\n"
            "Informs: P803\n\n"
            "## Reported (1)\n"
            "- **result**: Also cites retracted source. — \"bad quote\" "
            "[paper: Retracted, 2024; https://example.org/retracted.pdf]\n",
            encoding="utf-8",
        )

        planted_graph = ProvenanceGraph.from_repo(root)
        planted_summary = planted_graph.summary()

        changed_fact = _eval_case(
            planted_graph,
            seed="fact:planted-dataset",
            expected={
                "doc:worker/planted_train.py",
                "item:P901",
                "claim:R900#1",
                "card:R900",
                "item:P902",
                "card:R901",
                "doc:router/planted_eval.py",
            },
            decoys={"fact:uci-adult-data", "fact:or-decider-free", "card:R1", "card:R2", "claim:R800#1"},
        )

        refuted_claim = _eval_case(
            planted_graph,
            seed="claim:R800#1",
            expected={
                "card:R800",
                "item:P801",
                "card:R801",
                "item:P802",
                "claim:R802#1",
                "card:R802",
                "item:P803",
            },
            decoys={"claim:R800#2", "card:R1", "card:R2", "fact:uci-adult-data", "card:R900"},
        )

    return {
        "real_repo": real_summary,
        "planted_repo": planted_summary,
        "changed_fact": changed_fact,
        "refuted_claim": refuted_claim,
    }


def rule(result: dict) -> dict:
    if not isinstance(result, dict):
        return {"verdict": "invalid", "why": "result must be a dict"}

    real_repo = result.get("real_repo")
    cf = result.get("changed_fact")
    rc = result.get("refuted_claim")
    if not isinstance(real_repo, dict) or not isinstance(cf, dict) or not isinstance(rc, dict):
        return {"verdict": "invalid", "why": "missing real_repo, changed_fact, or refuted_claim"}

    facts_n = real_repo.get("facts")
    cards_n = real_repo.get("cards")
    if not isinstance(facts_n, int) or not isinstance(cards_n, int) or facts_n <= 0 or cards_n <= 0:
        return {
            "verdict": "invalid",
            "why": f"real_repo graph missing non-zero facts/cards (facts={facts_n!r}, cards={cards_n!r})",
        }

    for label, case in (("changed_fact", cf), ("refuted_claim", rc)):
        if "miss_count" not in case or "extra_count" not in case:
            return {"verdict": "invalid", "why": f"{label} missing miss_count or extra_count"}

    cf_ok = cf["miss_count"] == 0 and cf["extra_count"] <= 1
    rc_ok = rc["miss_count"] == 0 and rc["extra_count"] <= 1

    detail = (
        f"real_repo=({real_repo.get('nodes')} nodes, {real_repo.get('edges')} edges, "
        f"{facts_n} facts, {cards_n} cards); "
        f"changed_fact(misses={cf['miss_count']}, extras={cf['extra_count']}); "
        f"refuted_claim(misses={rc['miss_count']}, extras={rc['extra_count']})"
    )
    if cf_ok and rc_ok:
        return {"verdict": "holds", "why": f"Both planted cases pass (0 misses, <=1 extra): {detail}"}
    return {"verdict": "fails", "why": f"Planted cascade outside rule bounds: {detail}"}
