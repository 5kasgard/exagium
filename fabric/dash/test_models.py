"""Tests for fabric/dash/models.py in_use reporting (queue S1-09). Run: python3 -m unittest fabric/dash/test_models.py"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import models  # noqa: E402


class TestModelsInUse(unittest.TestCase):
    def test_in_use_outside_top_20_and_better_ranking(self):
        # 25 scored AA models (indices 25..1); ranks 1..22 have higher scores than #23 (in-use paid)
        raw = []
        cat_or = {}
        cat_nv = {}
        for rank in range(1, 26):
            idx = 26 - rank
            slug = f"model-{rank:02d}"
            name = f"Model {rank:02d}"
            or_id = f"prov/{slug}"
            if rank == 23:
                slug = "paid-in-use-1017"
                name = "Paid In Use"
                or_id = "prov/paid-in-use-1017"
                price_in = 0.20
                price_out = 0.20
            elif rank == 15:
                slug = "free-challenger"
                name = "Free Challenger"
                or_id = "prov/free-challenger"
                price_in = 0.0
                price_out = 0.0
                cat_nv[or_id] = {"cost": {"input": 1.0, "output": 1.0}, "tool_call": True}
            elif rank == 10:
                slug = "cheaper-paid"
                name = "Cheaper Paid"
                or_id = "prov/cheaper-paid"
                price_in = 0.10
                price_out = 0.10
            elif rank == 1:
                slug = "expensive-top"
                name = "Expensive Top"
                or_id = "prov/expensive-top"
                price_in = 5.0
                price_out = 5.0
            else:
                price_in = 2.0
                price_out = 2.0
            raw.append({
                "name": name,
                "slug": slug,
                "openrouter_api_id": or_id,
                "evaluations": {"artificial_analysis_intelligence_index": idx},
                "pricing": {"price_1m_input_tokens": price_in},
            })
            cat_or[or_id] = {"cost": {"input": price_in, "output": price_out}, "tool_call": True}

        cat = {"openrouter": {"models": cat_or}, "nvidia": {"models": cat_nv}}
        specs = [
            {"pool": "openrouter_paid", "model": "prov/paid-in-use-1017", "used_in": ["coder"]},
            {"pool": "nvidia", "model": "prov/free-challenger", "used_in": ["drafter"]},
        ]
        rep = models.build_report(raw, cat, in_use_specs=specs)

        top20 = rep["by_job"]["overall intelligence"]
        self.assertEqual(len(top20), 20)
        self.assertNotIn("Paid In Use", [r["name"] for r in top20])

        by_model = {e["model"]: e for e in rep["in_use"]}
        paid_entry = by_model["prov/paid-in-use-1017"]
        self.assertEqual(paid_entry["matched_name"], "Paid In Use")
        self.assertEqual(paid_entry["score"], 12)  # 3 / 25 = 12%
        self.assertEqual(paid_entry["price"], 0.2)
        self.assertFalse(paid_entry["free"])

        better_names = [b["name"] for b in paid_entry["better"]]
        self.assertEqual(better_names[0], "Free Challenger")
        self.assertIn("Cheaper Paid", better_names)
        self.assertNotIn("Expensive Top", better_names)

        # Free in-use model only accepts free higher-scoring replacements
        free_entry = by_model["prov/free-challenger"]
        self.assertTrue(free_entry["free"])
        self.assertEqual(free_entry["price"], 0.0)
        self.assertEqual(free_entry["better"], [])

    def test_discover_in_use_finds_slots_tier_and_split(self):
        specs = models.discover_in_use(REPO)
        found = {(s["pool"], s["model"]): s["used_in"] for s in specs}
        self.assertEqual(found[("anthropic", "claude-haiku-5-5")], ["coder", "split", "tier"])   # coder since 2026-12-16 (router/slots.py)
        for pool, model in (
            ("groq", "openai/gpt-oss-120b"),
            ("cloudflare", "@cf/openai/gpt-oss-120b"),
            ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
            ("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017"),
            ("openrouter_paid", "z-ai/glm-5.3-flash"),
            ("openrouter", "nvidia/nemotron-3.5-super-vl:free"),
        ):
            self.assertIn((pool, model), found)


if __name__ == "__main__":
    unittest.main()
