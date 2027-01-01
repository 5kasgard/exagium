"""Offline tests for facts/check.py (queue P30)."""
import datetime as dt, json, os, sys, tempfile, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import check  # noqa: E402

REG = {"facts": [{"id": "a", "probe": {"kind": "x"}, "value": 1, "recheck_days": 1, "cited_by": ["thing A"]},
                 {"id": "b", "probe": {"kind": "y"}, "value": "v", "recheck_days": 7, "cited_by": ["thing B"]}]}


class Check(unittest.TestCase):
    def go(self, values, status=None, now=None):
        with tempfile.TemporaryDirectory() as d:
            r, s = os.path.join(d, "r.json"), os.path.join(d, "s.json")
            json.dump(REG, open(r, "w"))
            if status:
                json.dump(status, open(s, "w"))

            def probe(p):
                v = values[p["kind"]]
                if isinstance(v, Exception):
                    raise v
                return v
            with mock.patch.object(check, "probe", probe):
                rc = check.run(r, s, now)
            return rc, json.load(open(s))

    def test_same_passes(self):
        rc, st = self.go({"x": 1, "y": "v"})
        self.assertEqual(rc, 0)
        self.assertTrue(st["a"]["same"])

    def test_change_fails_and_names_dependants(self):
        rc, st = self.go({"x": 2, "y": "v"})
        self.assertEqual(rc, 2)
        self.assertFalse(st["a"]["same"])

    def test_probe_error_is_not_a_change(self):
        rc, _ = self.go({"x": RuntimeError("down"), "y": "v"})
        self.assertEqual(rc, 3)

    def test_not_due_is_skipped(self):
        now = dt.datetime(2026, 11, 20, tzinfo=dt.timezone.utc)
        recent = {"at": (now - dt.timedelta(hours=1)).isoformat(), "value": 1, "same": True}
        rc, _ = self.go({"x": 999, "y": 999}, status={"a": recent, "b": recent}, now=now)
        self.assertEqual(rc, 0)   # neither probed: both checked within their recheck window

    def test_keyed_facts_only_with_keyed(self):
        reg = {"facts": REG["facts"] + [{"id": "k", "keyed": True, "probe": {"kind": "z"}, "value": 5, "recheck_days": 1, "cited_by": ["K"]}]}
        seen = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(check, "probe", lambda p: seen.append(p["kind"]) or {"x": 1, "y": "v", "z": 6}[p["kind"]]):
            r = os.path.join(d, "r.json"); json.dump(reg, open(r, "w"))
            self.assertEqual(check.run(r, os.path.join(d, "s1.json")), 0)                 # keyless run: k untouched
            self.assertEqual(check.run(r, os.path.join(d, "s2.json"), keyed=True), 2)     # keyed run: only k, and it changed
        self.assertEqual(seen, ["x", "y", "z"])

    def test_sha256_url_does_not_fall_back_on_bad_certificate(self):
        import ssl, urllib.error
        err = urllib.error.URLError(ssl.SSLCertVerificationError("certificate verify failed"))
        with mock.patch.object(check, "get", side_effect=err), \
             mock.patch.object(check.urllib.request, "urlopen") as urlopen:
            with self.assertRaises(urllib.error.URLError):
                check.probe({"kind": "sha256_url", "url": "https://bad"})
            urlopen.assert_not_called()

    def test_field(self):
        self.assertEqual(check.field({"a": {"b": 3}}, "a.b"), 3)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import provenance  # noqa: E402
from experiments import provenance_cascade  # noqa: E402
from facts.test_impact import Impact  # noqa: E402,F401 - explicit CI unittest discovery


class Provenance(unittest.TestCase):
    def test_real_repo_graph(self):
        g = provenance.ProvenanceGraph.from_repo(REPO_ROOT)
        s = g.summary()
        self.assertGreater(s["facts"], 0)
        self.assertGreater(s["cards"], 0)
        self.assertGreater(s["claims"], 0)
        self.assertGreater(s["urls"], 0)
        self.assertGreater(s["edges"], 0)

        fact_res = g.invalidate_cascade("fact:uci-adult-data")
        self.assertIn("doc:transfer/tasks.py", fact_res["affected"])
        self.assertIn("item:P3", fact_res["affected"])
        self.assertEqual(fact_res["paths"]["doc:transfer/tasks.py"], ["fact:uci-adult-data", "doc:transfer/tasks.py"])

        # R2 and R3 share https://doi.org/10.48550/arxiv.2410.11112 on claim R2#3
        claim_res = g.invalidate_cascade("claim:R2#3")
        self.assertIn("card:R2", claim_res["affected"])
        self.assertIn("card:R3", claim_res["affected"])

    def test_multihop_changed_fact_and_refuted_claim_with_decoys(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "facts"))
            os.makedirs(os.path.join(d, "research", "cards"))
            os.makedirs(os.path.join(d, "worker"))
            with open(os.path.join(d, "worker", "job.py"), "w", encoding="utf-8") as fh:
                fh.write("# job\n")
            reg = {
                "facts": [
                    {
                        "id": "f1",
                        "probe": {"kind": "sha256_url", "url": "https://example.org/dataset.csv"},
                        "value": "v1",
                        "cited_by": ["worker/job.py", "queue P10"],
                    },
                    {
                        "id": "decoy",
                        "probe": {"kind": "tls_valid", "host": "decoy.org"},
                        "value": True,
                        "cited_by": ["worker/decoy.py"],
                    },
                ]
            }
            with open(os.path.join(d, "facts", "register.json"), "w", encoding="utf-8") as fh:
                json.dump(reg, fh)
            with open(os.path.join(d, "research", "cards", "R10.md"), "w", encoding="utf-8") as fh:
                fh.write(
                    "# Literature card R10: Title\n\nMade by the queue worker (P7 in P8).\n\n"
                    "Informs: P20\n\n## Reported (2)\n"
                    "- **result**: Claim 1. — \"q1\" [paper: A, 2025; https://example.org/dataset.csv]\n"
                    "- **method**: Claim 2. — \"q2\" [paper: B, 2025; https://example.org/clean.pdf]\n"
                )
            with open(os.path.join(d, "research", "cards", "R11.md"), "w", encoding="utf-8") as fh:
                fh.write(
                    "# Literature card R11: Downstream\n\nMade by the queue worker (P7 in P8).\n\n"
                    "Cites R10.\n\nInforms: P21\n\n## Reported (1)\n"
                    "- **result**: Claim 1. — \"q\" [paper: C, 2025; https://example.org/c.pdf]\n"
                )
            with open(os.path.join(d, "research", "cards", "R99.md"), "w", encoding="utf-8") as fh:
                fh.write(
                    "# Literature card R99: Decoy\n\nMade by the queue worker (P7 in P8).\n\n"
                    "Informs: P99\n\n## Reported (1)\n"
                    "- **result**: Decoy. — \"q\" [paper: D, 2025; https://example.org/decoy.pdf]\n"
                )

            g = provenance.ProvenanceGraph.from_repo(d)

            # Changed fact cascade
            f_res = g.invalidate_cascade("fact:f1")
            self.assertEqual(
                f_res["affected"],
                ["card:R10", "card:R11", "claim:R10#1", "doc:worker/job.py", "item:P10", "item:P20", "item:P21"],
            )
            self.assertEqual(f_res["paths"]["card:R11"], ["fact:f1", "claim:R10#1", "card:R10", "card:R11"])
            self.assertNotIn("doc:worker/decoy.py", f_res["affected"])
            self.assertNotIn("card:R99", f_res["affected"])

            # Refuted claim cascade (claim:R10#1 should not flag claim:R10#2 or R99)
            c_res = g.invalidate_cascade("claim:R10#1")
            self.assertEqual(c_res["affected"], ["card:R10", "card:R11", "item:P20", "item:P21"])
            self.assertNotIn("claim:R10#2", c_res["affected"])
            self.assertNotIn("card:R99", c_res["affected"])

            # URL seed reaches both fact:f1 and claim:R10#1
            u_res = g.invalidate_cascade("url:https://example.org/dataset.csv")
            self.assertIn("fact:f1", u_res["affected"])
            self.assertIn("claim:R10#1", u_res["affected"])
            self.assertIn("card:R11", u_res["affected"])

            # CLI smoke check
            rc = provenance.main([d, "--invalidate", "claim:R10#1"])
            self.assertEqual(rc, 0)

    def test_cycle_safety_and_shortest_path(self):
        g = provenance.ProvenanceGraph()
        g.add_edge("claim:A#1", "card:A", "supports")
        g.add_edge("card:A", "card:B", "informs")
        g.add_edge("card:B", "card:A", "informs")
        g.add_edge("card:B", "item:P1", "informs")
        g.add_edge("card:A", "item:P1", "informs")

        res = g.invalidate_cascade("card:A")
        self.assertEqual(res["affected"], ["card:B", "item:P1"])
        self.assertEqual(res["paths"]["item:P1"], ["card:A", "item:P1"])
        self.assertEqual(res["paths"]["card:B"], ["card:A", "card:B"])

    def test_false_positive_regressions(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "facts"))
            os.makedirs(os.path.join(d, "research", "cards"))
            os.makedirs(os.path.join(d, ".github", "workflows"))
            os.makedirs(os.path.join(d, "worker"))
            with open(os.path.join(d, ".github", "workflows", "rerank-arm.yml"), "w", encoding="utf-8") as fh:
                fh.write("name: rerank\n")
            with open(os.path.join(d, "worker", "ledger.py"), "w", encoding="utf-8") as fh:
                fh.write("CAPS = {}\n")
            with open(os.path.join(d, "worker", "test_worker.py"), "w", encoding="utf-8") as fh:
                fh.write('FACT = "decoy"\n')

            reg = {
                "facts": [
                    {
                        "id": "decoy",
                        "probe": {"kind": "openrouter_key", "field": "x"},
                        "value": False,
                        "cited_by": [
                            "worker/ledger.py (1,000/day, decides keep/drop live, nvidia/nemotron-3.5-super-vl)",
                            "rerank-arm.yml reader",
                        ],
                    }
                ]
            }
            with open(os.path.join(d, "facts", "register.json"), "w", encoding="utf-8") as fh:
                json.dump(reg, fh)
            with open(os.path.join(d, "research", "cards", "R1.md"), "w", encoding="utf-8") as fh:
                fh.write(
                    "# Literature card R1: Base\n\nMade by the queue worker (P7 in P8).\n\n"
                    "## Reported (1)\n"
                    "- **result**: Wiki claim. — \"quote\" [wiki: Foo, 2025; https://en.wikipedia.org/wiki/Foo_(bar)]\n"
                )
            with open(os.path.join(d, "research", "cards", "R2.md"), "w", encoding="utf-8") as fh:
                fh.write(
                    "# Literature card R2: Quotes R1 and URL with decoy\n\nMade by the queue worker (P7 in P8).\n\n"
                    "> Untrusted R1 mention\n\n"
                    "## Reported (1)\n"
                    '- **result**: Result. — "Table R1 shows x." [paper: Decoy, 2025; https://example.org/decoy.pdf]\n'
                )

            g = provenance.ProvenanceGraph.from_repo(d)

            # Balanced parentheses in Wikipedia URL
            self.assertIn("url:https://en.wikipedia.org/wiki/Foo_(bar)", g.nodes)

            # No bogus doc:000/day, doc:keep/drop, doc:nvidia/nemotron-3.5-super-vl, test_worker.py, or card:R2
            f_res = g.invalidate_cascade("fact:decoy")
            self.assertEqual(
                f_res["affected"],
                ["doc:.github/workflows/rerank-arm.yml", "doc:worker/ledger.py"],
            )

            # Quoted "Table R1" and blockquote "> Untrusted R1" must not link card:R1 -> card:R2
            r1_res = g.invalidate_cascade("card:R1")
            self.assertEqual(r1_res["affected"], [])


class ProvenanceCascadeRule(unittest.TestCase):
    def _base(self, cf_miss=0, cf_extra=0, rc_miss=0, rc_extra=0, facts=5, cards=10):
        return {
            "real_repo": {"nodes": 100, "edges": 200, "facts": facts, "cards": cards},
            "changed_fact": {"miss_count": cf_miss, "extra_count": cf_extra},
            "refuted_claim": {"miss_count": rc_miss, "extra_count": rc_extra},
        }

    def test_rule_holds_exact_and_one_extra(self):
        self.assertEqual(provenance_cascade.rule(self._base())["verdict"], "holds")
        self.assertEqual(provenance_cascade.rule(self._base(cf_extra=1, rc_extra=1))["verdict"], "holds")

    def test_rule_fails_on_miss_or_two_extras(self):
        self.assertEqual(provenance_cascade.rule(self._base(cf_miss=1))["verdict"], "fails")
        self.assertEqual(provenance_cascade.rule(self._base(rc_miss=1))["verdict"], "fails")
        self.assertEqual(provenance_cascade.rule(self._base(cf_extra=2))["verdict"], "fails")
        self.assertEqual(provenance_cascade.rule(self._base(rc_extra=2))["verdict"], "fails")

    def test_rule_invalid_on_missing_or_empty_repo(self):
        self.assertEqual(provenance_cascade.rule({})["verdict"], "invalid")
        self.assertEqual(provenance_cascade.rule(self._base(facts=0))["verdict"], "invalid")
        self.assertEqual(provenance_cascade.rule(self._base(cards=0))["verdict"], "invalid")


if __name__ == "__main__":
    unittest.main()

