"""Unit tests for worker/spine.py cross-stage connective-tissue checker."""
import json
import os
import sys
import unittest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from worker import spine  # noqa: E402


class TestSpine(unittest.TestCase):
    def test_clean_fixture_passes_with_zero_contradictions(self):
        q = {"items": [
            {
                "id": "K1",
                "status": "open",
                "kind": "fix",
                "work_types": {"code_change": 0.9},
                "touches": ["experiments/exp_a.py"],
                "code": {"files": ["experiments/exp_a.py"], "test": "experiments/test_experiments.py", "lane": "auto"},
                "runs": [{"at": "2026-12-14T10:00:00Z", "worker": "worker-run101",
                          "from": "proposed", "to": "open", "outcome": "accept", "result": "ok"}],
            },
            {
                "id": "W1",
                "status": "waiting on the owner",
                "next": "owner-only: credentials required",
                "touches": [],
                "runs": [],
            },
        ]}
        calls = [
            {"t": "2026-12-14T10:01:00Z", "engine": "openrouter", "model": "m:free", "ok": True,
             "status": 200, "latency_s": 1.0, "usage": {"total_tokens": 50}, "run": "worker-101"},
        ]
        rep = spine.audit(q, calls)
        self.assertEqual(rep["status"], "ok")
        self.assertEqual(rep["contradictions_total"], 0)
        self.assertTrue(all(v["ok"] for v in rep["checks"].values()))
        self.assertLessEqual(len(spine.format_brief(rep).encode("utf-8")), 2048)
        one = spine.format_one_liner(rep)
        self.assertTrue(one.startswith("Spine: "))
        self.assertLessEqual(len(one.encode("utf-8")), 180)

    def test_planted_contradiction_check_catches_all_four(self):
        res = spine.planted_contradiction_check()
        self.assertEqual(res["caught"], 4)
        self.assertEqual(res["total"], 4)
        self.assertTrue(res["passed"])

    def test_concurrent_in_progress_invalid_state_and_degraded_pool(self):
        q = {"items": [
            {"id": "A", "status": "in progress", "touches": ["x.py"], "runs": [
                {"at": "2026-12-14T09:00:00Z", "worker": "worker-run1", "from": "open", "to": "bogus_state",
                 "outcome": "claim"},
            ]},
            {"id": "B", "status": "in progress", "touches": ["x.py"], "runs": []},
        ]}
        calls = [
            {"t": f"2026-12-14T10:0{k}:00Z", "engine": "openrouter", "model": "m:free", "ok": False,
             "status": 429, "latency_s": 0.5, "usage": {}, "run": f"worker-{k}"}
            for k in range(6)
        ]
        rep = spine.audit(q, calls)
        self.assertEqual(rep["status"], "contradiction")
        self.assertFalse(rep["checks"]["touch_piles"]["ok"])
        self.assertEqual(len(rep["checks"]["touch_piles"]["concurrent_in_progress"]), 1)
        self.assertFalse(rep["checks"]["event_spine"]["ok"])
        self.assertEqual(len(rep["checks"]["event_spine"]["invalid_states"]), 1)
        self.assertFalse(rep["checks"]["pool_health"]["ok"])
        self.assertEqual(rep["checks"]["pool_health"]["degraded_pools"][0]["pool"], "openrouter")

    def test_actor_stamping_and_post_cutover_provenance_gate(self):
        from unittest import mock
        from worker import digest, drain, pr_sync
        from fabric.dash import snapshot
        with mock.patch.dict(os.environ, {"GITHUB_RUN_ID": "9876"}):
            self.assertEqual(drain._actor(), "drain-script-run9876")
            self.assertEqual(pr_sync._actor(), "pr-sync-run9876")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GITHUB_RUN_ID", None)
            self.assertEqual(drain._actor(), "drain-script")
            self.assertEqual(pr_sync._actor(), "pr-sync")
        self.assertEqual(digest.actor("drain-script-run99"), "drain script")
        self.assertEqual(digest.actor("pr-sync-run99"), "PR sync")
        self.assertEqual(digest.no_human_count([digest.actor("drain-script-run99"), digest.actor("pr-sync-run99")]), (2, 2))
        self.assertEqual(snapshot.who("drain-script-run99"), "drain script")
        self.assertEqual(snapshot.who("tier-claude-haiku-5-5-run99"), "tier (claude-haiku-5-5)")

        cut = "2026-12-16T00:00:00Z"
        # Pre-cutover gaps + post-cutover interactive/pending_owner_guard stay tolerated; post-cutover migrated gaps fail.
        q_ok = {"items": [
            {"id": "K1", "status": "done", "runs": [
                {"at": "2026-12-15T23:00:00Z", "worker": "drain-script", "outcome": "decide_done"},
                {"at": "2026-12-16T01:00:00Z", "worker": "claude-shift", "from": "open", "to": "done", "outcome": "decide_done"},
                {"at": "2026-12-16T01:05:00Z", "worker": "tier-claude-haiku-5-5", "outcome": "redo"},
                {"at": "2026-12-16T02:00:00Z", "worker": "drain-script-run42", "from": "parked", "to": "done", "outcome": "decide_done"},
            ]},
        ]}
        r_ok = spine.audit(q_ok, [], provenance_cutover=cut)
        es_ok = r_ok["checks"]["event_spine"]
        self.assertTrue(es_ok["ok"], es_ok)
        self.assertEqual(es_ok["post_cutover_guard_pending_from_to"], 1)
        self.assertEqual(es_ok["post_cutover_guard_pending_run_id"], 1)

        q_bad = {"items": [
            {"id": "K2", "status": "done", "runs": [
                {"at": "2026-12-16T02:00:00Z", "worker": "pr-sync", "outcome": "decide_done"},
            ]},
        ]}
        r_bad = spine.audit(q_bad, [], provenance_cutover=cut)
        es_bad = r_bad["checks"]["event_spine"]
        self.assertFalse(es_bad["ok"])
        self.assertEqual(es_bad["post_cutover_missing_from_to"], 1)
        self.assertEqual(es_bad["post_cutover_migrated_missing_run_id"], 1)
        self.assertGreaterEqual(r_bad["contradictions_total"], 2)

    def test_load_helpers_handle_missing_repo_gracefully(self):
        self.assertEqual(spine.load_queue(None), {"items": []})
        self.assertEqual(spine.load_calls(None), [])

    def test_system_views_integration(self):
        from worker import graph_q, shift_brief
        from fabric.dash import snapshot
        q = {"items": [{"id": "K1", "status": "open", "touches": ["x.py"], "runs": []}]}
        rec = graph_q.Record(q, [])
        g_lines = rec.spine(repo=None)
        g_text = graph_q.cap(g_lines, 2048)
        self.assertIn("Spine status:", g_text)
        self.assertLessEqual(len(g_text.encode("utf-8")), 2048)

        brief = shift_brief.render_brief(_REPO, queue=q, prs=[], max_bytes=2048)
        self.assertIn("Spine:", brief)
        self.assertLessEqual(len(brief.encode("utf-8")), 2048)

        snap = snapshot.spine_part(q, calls=[], repo=_REPO)
        self.assertTrue(snap["available"])
        self.assertIn("checks_ok", snap)
        json.dumps(snap)


if __name__ == "__main__":
    unittest.main()
