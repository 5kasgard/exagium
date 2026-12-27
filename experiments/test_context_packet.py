import json
import unittest

import context_packet as C


class ContextPacket(unittest.TestCase):
    def test_budget_and_exact_spans(self):
        s = "α" * 1500 + " 2026-01-01 " + "older " * 650 + "2026-12-22 " + "latest " * 10
        packet = C.packet(s)
        self.assertEqual(packet[:1500], s[:1500])
        self.assertIn("2026-12-22 latest", packet)
        self.assertLessEqual(len(packet), len(s[:3000]))
        self.assertLessEqual(len(packet.encode()), len(s[:3000].encode()))
        import re
        for m in re.finditer(r"\[next chars (\d+):(\d+)\]\n", packet):
            a,b = map(int, m.groups())
            self.assertEqual(packet[m.end():m.end()+b-a], s[a:b])

    def test_short_and_null(self):
        source = "operative requirement"
        f = [{"id":"x","baseline":[{"start":0,"end":9,"quote":"operative"}],"late":None}]
        r = C.evaluate([{"id":"x","title":"x","next":source,"history":"(none)"}], f)
        self.assertEqual(r["baseline_lost"], 0)
        self.assertEqual(r["late_total"], 0)
        self.assertEqual(C.rule(r)["verdict"], "invalid")

    def test_rule_and_full_visible_loss(self):
        base = {"scope":"full splitter prompt","anchors":5,"all_visible_lost":0,"late_recovered":1}
        self.assertEqual(C.rule(base)["verdict"], "holds")
        self.assertEqual(C.rule(dict(base, all_visible_lost=1))["verdict"], "fails")
        self.assertEqual(C.rule(dict(base, late_recovered=0))["verdict"], "fails")

    def test_history_and_anchors(self):
        items = [{"id":"K1","split_from":"P1","title":"child","status":"done",
                  "runs":[{"worker":"drain-script-x","result":"evidence"}]}]
        self.assertEqual(C.history(items,"P1"), "- K1 (failed, closed): child | last: evidence")
        f = [{"id":"x","baseline":[{"start":0,"end":2,"quote":"wrong"}],"late":None}]
        with self.assertRaises(ValueError):
            C.evaluate([{"id":"x","title":"x","next":"abc","history":"(none)"}], f)


if __name__ == "__main__":
    unittest.main()
