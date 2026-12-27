"""Known-answer controls for the P30/P26d snapshot feedback follow-up."""
import copy
import datetime as dt
import unittest
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from facts.impact import reconcile
from facts.provenance import ProvenanceGraph

NOW = dt.datetime(2026, 12, 28, 0, 0, tzinfo=dt.timezone.utc)
PAST = (NOW - dt.timedelta(hours=2)).isoformat()
LATER = (NOW - dt.timedelta(hours=1)).isoformat()
FUTURE = (NOW + dt.timedelta(seconds=1)).isoformat()


def obs(value, same, at=PAST, **more):
    return {"value": value, "same": same, "at": at, **more}


class Impact(unittest.TestCase):
    def setUp(self):
        self.register = {"facts": [
            {"id": "dataset", "value": "old", "recheck_days": 1, "cited_by": ["dataset card"]},
            {"id": "hardware", "value": 8, "recheck_days": 1, "cited_by": ["memory"]},
            {"id": "license", "value": "allowed", "recheck_days": 1},
        ]}
        g = self.graph = ProvenanceGraph()
        for row in self.register["facts"]:
            g.add_node("fact:" + row["id"])
        for a, b in [("fact:dataset", "card:source"), ("card:source", "part:derived"),
                     ("part:derived", "part:composed"), ("part:composed", "card:source"),
                     ("fact:hardware", "part:composed"), ("fact:license", "doc:other")]:
            g.add_edge(a, b)
        self.status = {"dataset": obs("new", False), "hardware": obs(4, False)}

    def run_projection(self, status=None, register=None):
        return reconcile(self.register if register is None else register,
                         self.status if status is None else status, self.graph, NOW)

    def test_multiple_roots_transitive_cycle_and_decoy(self):
        r = self.run_projection()
        self.assertEqual(set(r["review_intents"]), {"dataset", "hardware"})
        self.assertEqual(r["distinct_review_targets"], ["card:source", "part:composed", "part:derived"])
        self.assertEqual(r["review_intents"]["dataset"]["paths"]["part:composed"],
                         ["fact:dataset", "card:source", "part:derived", "part:composed"])
        self.assertEqual(r["observations"]["license"]["state"], "unknown")

    def test_retains_mismatch_through_error_then_recovers_one_root(self):
        error = {**self.status, "dataset": {**self.status["dataset"], "error": "offline", "error_at": LATER}}
        e = self.run_projection(error)
        self.assertEqual(set(e["review_intents"]), {"dataset", "hardware"})
        self.assertIn("later_probe_failed", e["observations"]["dataset"]["uncertainty"])
        recovered = {**error, "dataset": obs("old", True, LATER)}
        r = self.run_projection(recovered)
        self.assertEqual(set(r["review_intents"]), {"hardware"})
        # Shared target remains affected by the independent hardware root.
        self.assertIn("part:composed", r["distinct_review_targets"])

    def test_register_comparison_is_not_the_historical_same_flag(self):
        reg = copy.deepcopy(self.register)
        reg["facts"][0]["value"] = "new"
        r = self.run_projection(register=reg)
        self.assertEqual(r["observations"]["dataset"]["state"], "observed_match")
        self.assertIn("register_comparison_changed", r["observations"]["dataset"]["uncertainty"])
        self.assertNotIn("dataset", r["review_intents"])
        self.assertFalse(self.status["dataset"]["same"])

    def test_unknown_and_future_records_do_not_assert_change(self):
        for bad in (None, {}, {"error": "unavailable", "error_at": LATER},
                    obs("new", False, FUTURE), obs("new", False, "bad-time"),
                    obs("new", False, "2026-12-27T23:00:00"), obs("new", "false")):
            with self.subTest(record=bad):
                r = self.run_projection({**self.status, "dataset": bad})
                self.assertEqual(r["observations"]["dataset"]["state"], "unknown")
                self.assertNotIn("dataset", r["review_intents"])

    def test_old_mismatch_is_advisory_and_stale(self):
        status = {**self.status, "dataset": obs("new", False, (NOW - dt.timedelta(days=1)).isoformat())}
        r = self.run_projection(status)
        self.assertIn("dataset", r["review_intents"])
        self.assertIn("due_for_recheck", r["observations"]["dataset"]["uncertainty"])

    def test_pure_repeatable_no_probes(self):
        before = copy.deepcopy((self.register, self.status, self.graph.nodes, self.graph.edges))
        with patch("socket.create_connection", side_effect=AssertionError("network")), \
                patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            self.assertEqual(self.run_projection(), self.run_projection())
        self.assertEqual(before, (self.register, self.status, self.graph.nodes, self.graph.edges))

    def test_probe_revision_binding_is_explicitly_unverified(self):
        self.register["facts"][0]["probe"] = {"kind": "sha256_url", "url": "https://example.org/new"}
        r = self.run_projection({**self.status, "dataset": obs("old", True)})
        self.assertIn("probe_identity_unverified", r["observations"]["dataset"]["uncertainty"])

    def test_interval_never_overflows_or_asserts_invalid_interval(self):
        self.register["facts"][0]["recheck_days"] = 10**999
        self.assertEqual(self.run_projection()["observations"]["dataset"]["state"], "observed_mismatch")
        for bad in (float("nan"), float("inf"), 0, -1, True, "1"):
            self.register["facts"][0]["recheck_days"] = bad
            self.assertEqual(self.run_projection()["observations"]["dataset"]["state"], "unknown")

    def test_recorded_status_against_checkout_graph(self):
        """Replay recorded (not live) observations on the actual checkout tree."""
        root = Path(__file__).resolve().parents[1]
        raw = (root / "facts/register.json").read_bytes()
        register = json.loads(raw)
        fixture = (root / "experiments/fact_impact_replay/recorded-status.snapshot").read_bytes()
        self.assertEqual(hashlib.sha1(b"blob " + str(len(fixture)).encode() + bytes([0]) + fixture).hexdigest(),
                         "8e49aed5b117cba626cb6d0f9b6e870a6cc3b3aa")
        status = json.loads(fixture)
        as_of = dt.datetime(2026, 12, 27, 20, 15, tzinfo=dt.timezone.utc)
        # All fixture entries are successful past observations. Assert that
        # independently, then compare them with the current register.
        for rec in status.values():
            self.assertIs(type(rec["same"]), bool)
            self.assertLessEqual(dt.datetime.fromisoformat(rec["at"]), as_of)
            self.assertIn("value", rec)
        roots = {f["id"] for f in register["facts"]
                 if f["id"] in status and status[f["id"]]["value"] != f["value"]}
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + bytes([0]) + raw).hexdigest()
        if blob == "00b6806170dafed938f67011c37a5d406c50a5c8":
            self.assertEqual(roots, {"or-particle1-free", "or-reranker-free"})
        g = ProvenanceGraph.from_repo(root)
        self.assertGreater(g.summary()["cards"], 0)
        report = reconcile(register, status, g, as_of)
        self.assertEqual(set(report["review_intents"]), roots)
        all_targets = set()
        for fid, row in report["review_intents"].items():
            seed = "fact:" + fid
            reached = {seed}
            while True:
                larger = reached | {dst for src, dests in g.edges.items()
                                    if src in reached for dst in dests}
                if larger == reached:
                    break
                reached = larger
            other = reached - {seed}
            self.assertEqual(set(row["review_targets"]), other)
            self.assertEqual(set(row["paths"]), other)
            for target, path in row["paths"].items():
                self.assertEqual((path[0], path[-1]), (seed, target))
                self.assertTrue(all(b in g.edges.get(a, {}) for a, b in zip(path, path[1:])))
            all_targets |= other
        self.assertEqual(set(report["distinct_review_targets"]), all_targets)
        print("FACT_IMPACT_CHECKOUT", json.dumps({"graph": g.summary(), "roots": sorted(roots),
                                                   "targets": len(all_targets)}, sort_keys=True))

    def test_missing_graph_root_fails_closed(self):
        self.graph.nodes.pop("fact:dataset")
        with self.assertRaises(ValueError):
            self.run_projection()


if __name__ == "__main__":
    unittest.main()
