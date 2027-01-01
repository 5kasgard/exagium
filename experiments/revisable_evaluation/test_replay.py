import json
import unittest

from . import replay as r


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = r.load()

    def test_independent_enumeration(self):
        m, e, b = map(json.loads, self.sources)
        observed = r.replay(self.sources)
        for task in m["tasks"]:
            dev = m["tasks"][task]["rows"]["uniform"]
            expanded = e["tasks"][task]["uniform"]
            rows = dict(original=dev["original"], shared=dev["shared_dictionary"], materialized=expanded)
            scores = {
                "Ir/item": {k: v["ir_per_item"] for k, v in rows.items()},
                "payload bytes": {k: v["weights_bytes"] for k, v in rows.items()},
                "total Ir": {k: v["total_Ir"] for k, v in b["tasks"][task]["rows"].items()},
            }
            for metric, candidates in scores.items():
                order = sorted(candidates, key=candidates.get)
                optimum = candidates[order[0]]
                d = observed["decisions"][metric][task]
                self.assertEqual(d["scores"], candidates)
                self.assertEqual(d["optima"], sorted(k for k in order if candidates[k] == optimum))
        self.assertEqual(len(observed["lineage"]), 9)
        for i, event in enumerate(observed["lineage"]):
            if i in (4, 6, 8):
                self.assertEqual(event["inputs"], (0, 1, 2, i - 1))
                self.assertEqual(event["outputs"], (i,))
        self.assertTrue(any(v["disjoint_optima"] for rows in observed["contrasts"].values() for v in rows.values()))
        self.assertEqual(r.replay(self.sources), observed)

    def change_batch(self, edit):
        b = json.loads(self.sources[2])
        edit(b)
        return self.sources[:2] + (r.encode(b),)

    def reject_each(self, payloads, error, message=None):
        for spec, fn in ((r.RECURRENT, r.recurrent), (r.ARTIFACT, r.artifact), (r.BATCH, r.batch_total)):
            with self.subTest(spec=spec):
                context = self.assertRaisesRegex(error, message) if message else self.assertRaises(error)
                with context:
                    fn(payloads + (r.encode(spec),))

    def test_scope_mismatch(self):
        self.reject_each(self.change_batch(lambda b: b.update(N=32767)), ValueError, "scope")

    def test_artifact_identity_mismatch(self):
        self.reject_each(self.change_batch(lambda b: b["tasks"]["text"]["rows"]["materialized"].update(
            binary_sha256=b["tasks"]["text"]["rows"]["original"]["binary_sha256"])), ValueError, "identity")

    def test_missing_measurement(self):
        self.reject_each(self.change_batch(lambda b: b["tasks"]["adult"]["rows"]["original"].pop("total_Ir")), KeyError)

    def test_repeated_measurement_disagrees(self):
        self.reject_each(self.change_batch(lambda b: b["tasks"]["adult"]["rows"]["original"]["counts"][0].update(Ir=0)),
                         ValueError, "repetitions")

    def test_evidence_link_mismatch(self):
        self.reject_each(self.change_batch(lambda b: b.update(measured_sha256="0" * 64)), ValueError, "link")

    def test_old_callable_cannot_consume_revised_spec(self):
        session = r.Session(max_bytes=sum(map(len, self.sources)) + len(r.encode(r.BATCH)),
                            max_states=4, max_events=5)
        inputs = tuple(session.capture(p, n) for p, n in zip(self.sources, r.NAMES))
        spec = session.capture(r.encode(r.BATCH))
        prior = session.events
        with self.assertRaisesRegex(ValueError, "specification mismatch"):
            session.apply(inputs + (spec,), "stale call", r.recurrent)
        self.assertEqual(session.events, prior)
        self.assertEqual(session.state_count, 4)


if __name__ == "__main__":
    unittest.main()
