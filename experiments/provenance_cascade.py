"""P26d experiment: derivation-aware provenance graph with revocation/invalidation cascade.

Tests ProvenanceGraph against the real repository and a planted controlled experiment
with one changed fact and one refuted card claim, each with multi-hop dependants and
unrelated decoys.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from facts.provenance import ProvenanceGraph  # noqa: E402

PLAN = (
    "Build ProvenanceGraph on the real repo (facts/register.json + research/cards/*.md) "
    "to record real node/edge counts, and run a planted controlled experiment in a temp "
    "copy with one changed fact (multi-hop dependants + decoys) and one refuted card claim "
    "(multi-hop dependants + decoys). Rule, fixed before the run: holds iff misses == 0 "
    "and extras <= 1 on both planted cases AND the real-repo graph has non-zero facts and "
    "cards; fails otherwise; invalid on missing data or error."
)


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

    # 2. Planted controlled experiment in an isolated temp copy
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "facts").mkdir()
        (root / "research" / "cards").mkdir(parents=True)
        (root / "worker").mkdir()
        (root / "router").mkdir()

        register = {
            "facts": [
                {
                    "id": "planted-dataset",
                    "probe": {"kind": "sha256_url", "url": "https://example.org/planted.csv"},
                    "value": "abc123",
                    "recheck_days": 1,
                    "cited_by": ["worker/train.py", "queue P901"],
                },
                {
                    "id": "decoy-fact",
                    "probe": {"kind": "tls_valid", "host": "decoy.example.org"},
                    "value": True,
                    "recheck_days": 1,
                    "cited_by": ["worker/decoy.py", "queue P999"],
                },
            ]
        }
        (root / "facts" / "register.json").write_text(json.dumps(register), encoding="utf-8")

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
        (root / "router" / "eval.py").write_text(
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
        # Decoy card R999 completely unrelated
        (root / "research" / "cards" / "R999.md").write_text(
            "# Literature card R999: Unrelated decoy\n\n"
            "Made by the queue worker (P7 in P8).\n\n"
            "Informs: P998\n\n"
            "## Reported (1)\n"
            "- **result**: Unrelated claim. — \"quote\" "
            "[paper: Decoy, 2025; https://example.org/decoy.pdf]\n",
            encoding="utf-8",
        )

        planted_graph = ProvenanceGraph.from_repo(root)

        changed_fact = _eval_case(
            planted_graph,
            seed="fact:planted-dataset",
            expected={
                "doc:worker/train.py",
                "item:P901",
                "claim:R900#1",
                "card:R900",
                "item:P902",
                "card:R901",
                "doc:router/eval.py",
            },
            decoys={"fact:decoy-fact", "doc:worker/decoy.py", "item:P999", "card:R999", "claim:R999#1", "item:P998"},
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
            decoys={"claim:R800#2", "card:R999", "claim:R999#1", "item:P998", "fact:decoy-fact"},
        )

    return {
        "real_repo": real_summary,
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
