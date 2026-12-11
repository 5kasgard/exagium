import os, sys, unittest

sys.path.insert(0, os.path.dirname(__file__))
import flowmap


class FlowmapTests(unittest.TestCase):
    def test_failed_loop_and_pair(self):
        q = {"items": [{"id": "A", "runs": [{"outcome": o} for o in ("failed", "failed", "pr")]}]}
        r = flowmap.build(q, [])
        self.assertEqual((r["loops"], r["transitions"][("failed", "failed")]), (["A"], 1))

    def test_call_joins_on_run_id(self):
        q = {"items": [{"id": "A", "runs": [{"worker": "worker-123", "outcome": "done"}]}]}
        r = flowmap.build(q, [{"run": "worker-123", "tokens": 7}])
        self.assertEqual((r["per_item"]["A"]["calls"], r["per_item"]["A"]["tokens"]), (1, 7))


if __name__ == "__main__":
    unittest.main()
