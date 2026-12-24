"""Offline test of P5b's decision rules on synthetic results."""
import importlib.util, io, json, os, sys, tempfile, unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(__file__))
import decide  # noqa: E402
_spec = importlib.util.spec_from_file_location("confirm_split", os.path.join(os.path.dirname(os.path.abspath(__file__)), "split.py"))
split = importlib.util.module_from_spec(_spec)   # by its path: CI runs worker/split.py's tests in the same process
_spec.loader.exec_module(split)


def cand(scores, ir):
    m = sum(scores) / len(scores)
    return {"items": [{"score": s} for s in scores], "mean": m, "se": 0.01, "ir_per_item": ir, "ns_per_item": ir // 10}


class Rules(unittest.TestCase):
    def run_it(self, props, drop=None):
        n = 400
        base = {"label-gbdt": cand([1] * 380 + [0] * 20, 40000), "label-mlp16": cand([1] * 376 + [0] * 24, 8700),
                "label-linear": cand([1] * 360 + [0] * 40, 5000)}
        r = dict(base, **{p: props.get(p, cand([1] * 370 + [0] * 30, 20000)) for p in decide.PROPS})
        if drop:
            r.pop(drop)
        with tempfile.TemporaryDirectory() as d:
            cp, bp = os.path.join(d, "c.json"), os.path.join(d, "b.md")
            json.dump({"candidates": r}, open(cp, "w"))
            open(bp, "w").write("".join(f"| {p} | optdigits | True | True | True | 0.9864 ± 0.0037 | +0.0251 ± 0.0057 | 1 | 1 |\n" for p in decide.PROPS))
            out = io.StringIO()
            with redirect_stdout(out):
                decide.main(cp, bp)
            return out.getvalue()

    def test_clear_winner_holds_and_advances(self):
        txt = self.run_it({decide.PROPS[0]: cand([1] * 398 + [0] * 2, 9000)})
        self.assertIn("**1 of 5** hold", txt)
        self.assertIn("**1 of 5** advance", txt)

    def test_worse_and_dearer_is_dominated(self):
        txt = self.run_it({})
        self.assertIn("**0 of 5** hold", txt)
        self.assertIn("**0 of 5** advance", txt)

    def test_f061_missing_baseline_is_undecidable(self):
        """GLM F061: with a baseline absent, all() over the rest held vacuously narrower rules."""
        txt = self.run_it({decide.PROPS[0]: cand([1] * 398 + [0] * 2, 9000)}, drop="label-gbdt")
        self.assertIn("undecidable", txt)
        self.assertIn("**0 of 5** hold", txt)



class OtherTask(unittest.TestCase):
    """P5c: the same rules on another task, with its own candidates and its own baseline dev scores for rule 3."""
    def test_text_candidates_and_text_baselines(self):
        props = ["prop-1-0", "prop-2-0"]
        base = {"label-gbdt": cand([1] * 160 + [0] * 240, 130000), "label-mlp16": cand([1] * 130 + [0] * 270, 10000),
                "label-linear": cand([1] * 135 + [0] * 265, 7000)}
        r = dict(base, **{"prop-1-0": cand([1] * 200 + [0] * 200, 40000), "prop-2-0": cand([1] * 150 + [0] * 250, 3000)})
        with tempfile.TemporaryDirectory() as d:
            cp, bp = os.path.join(d, "c.json"), os.path.join(d, "b.md")
            json.dump({"candidates": r}, open(cp, "w"))
            open(bp, "w").write("| prop-1-0 | text | True | True | True | 0.4998 ± 0.0065 | +0.1623 ± 0.0060 | 1 | 1 |\n"
                                "| prop-2-0 | text | True | True | True | 0.4527 ± 0.0064 | +0.1152 ± 0.0060 | 1 | 1 |\n")
            out = io.StringIO()
            with redirect_stdout(out):
                decide.main(cp, bp, "text", props)
        txt = out.getvalue()
        self.assertIn("P5c decision, text", txt)
        self.assertIn("**1 of 2** hold", txt)          # 0.50 vs gbdt 0.40 holds; 0.375 does not
        self.assertNotIn("prop-44492370928-2", txt)     # P5b's digits candidates are not decided here
        # rule 3 uses text's baseline dev scores: gbdt dropped 0.3923 - 0.40, so a negative baseline drop appears
        self.assertIn("baselines -0.", txt)


class NewData(unittest.TestCase):
    """P5f: the anomaly windows have a generator, so the held-out set is new; and that task has a fourth family."""

    def decided(self, drop=None, linear=0.9290, **scores):
        n = 1000
        right = {"label-gbdt": 924, "label-mlp16": 929, "label-linear": 924, "label-mlp2l": 940, "prop-1-0": 960, "prop-2-0": 945, **scores}
        cost = {"label-gbdt": 3000, "label-mlp16": 7700, "label-linear": 1900, "label-mlp2l": 33800, "prop-1-0": 3380, "prop-2-0": 2300}
        r = {k: cand([1] * v + [0] * (n - v), cost[k]) for k, v in right.items() if k != drop}
        with tempfile.TemporaryDirectory() as d:
            cp, bp = os.path.join(d, "c.json"), os.path.join(d, "b.md")
            json.dump({"candidates": r}, open(cp, "w"))
            vs = lambda x: "" if linear is None else f"{x - linear:+.4f} ± 0.0040"
            open(bp, "w").write("".join(f"| {p} | anomaly | True | True | True | {x} ± 0.0044 | {vs(x)} | 1 | 1 |\n" for p, x in (("prop-1-0", 0.965), ("prop-2-0", 0.9595))))
            out = io.StringIO()
            with redirect_stdout(out):
                decide.main(cp, bp, "anomaly", ["prop-1-0", "prop-2-0"])
        return out.getvalue()

    def test_the_most_accurate_family_must_be_beaten_too(self):
        txt = self.decided()
        self.assertIn("P5f decision, anomaly", txt); self.assertIn("| vs gbdt | vs mlp16 | vs linear | vs mlp2l | rule 1 |", txt)
        self.assertIn("**2 of 2** hold", txt)
        self.assertIn("the cheapest proposal above every family is prop-2-0, 2300 Ir/item, 0.068 of label-mlp2l's.", txt)
        txt = self.decided(**{"prop-2-0": 941})   # above the three families of P5c, level with label-mlp2l
        self.assertIn("**1 of 2** hold", txt); self.assertIn("is prop-1-0, 3380 Ir/item, 0.100 of", txt)
        self.assertIn("no proposal is above every family", self.decided(**{"prop-1-0": 930, "prop-2-0": 930}))
        txt = self.decided(drop="label-mlp2l")
        self.assertIn("**0 of 2** hold", txt); self.assertIn("undecidable (a baseline is missing)", txt)
        self.assertEqual({len(x.split("|")) for x in txt.split("\n") if x.startswith("|")}, {13})   # every row has the header's columns, also a missing one

    def test_scores_from_two_versions_of_the_data_are_not_compared(self):
        """PR #631 doubled the anomalies on 2026-12-18; the plan's baselines were scored before it, its candidates after."""
        self.assertIn("baselines", self.decided())
        for linear, said in ((0.9240, "label-linear had 0.9240 beside it"), (None, "no difference from label-linear on the board")):
            with self.assertRaises(SystemExit) as e:
                self.decided(linear=linear)
            self.assertIn(said, str(e.exception))

    def built(self, d, n=10):
        import struct
        os.makedirs(os.path.join(d, "b", "anomaly")); os.makedirs(os.path.join(d, "tasks", "anomaly"))
        rec = lambda b: struct.pack("<I", len(b)) + b
        for f, items in (("train.in", [bytes([i] * 4) for i in range(n)]), ("train.key", [bytes([i % 2]) for i in range(n)])):
            open(os.path.join(d, "b", "anomaly", f), "wb").write(b"".join(map(rec, items)))
        json.dump({"task": "anomaly", "test_gate": "plan"}, open(os.path.join(d, "tasks", "anomaly", "card.json"), "w"))

    def split(self, d, seed, fresh=()):
        import hashlib, types
        from unittest import mock
        asked = []
        gen = types.SimpleNamespace(generate=lambda *a: asked.append(a) or ([[200 + i] * 4 for i in range(a[1])], [1] * a[1]))   # numpy is not installed where this runs
        with mock.patch.dict(sys.modules, {"anomaly": gen, "build": types.SimpleNamespace(ANOMALY=dict(seed=2027, n=8000, length=4, rate=0.1))}), redirect_stdout(io.StringIO()):
            split.main(os.path.join(d, "b"), "anomaly", os.path.join(d, "c"), seed, os.path.join(d, "tasks"), *fresh)
        got = {f: split.records(os.path.join(d, "c", "anomaly-confirm", f)) for f in ("train.in", "train.key", "dev.in", "dev.key")}
        card = json.load(open(os.path.join(d, "tasks", "anomaly-confirm", "card.json")))
        for f in got:   # runner/run.py refuses data that does not match its card
            self.assertEqual(card["data"][f], hashlib.sha256(open(os.path.join(d, "c", "anomaly-confirm", f), "rb").read()).hexdigest())
        self.assertNotIn("test_gate", card)
        return {f: [x[4:] for x in v] for f, v in got.items()}, card["items"], asked

    def test_new_items_beside_the_whole_train_split(self):
        with tempfile.TemporaryDirectory() as d:
            self.built(d)
            got, items, asked = self.split(d, "20261224", ["3"])
            self.assertEqual((items, asked), ({"train": 10, "dev": 3}, [(20261224, 3, 4, 0.1)]))   # the task's own length and rate
            self.assertEqual(got["train.in"], [bytes([i] * 4) for i in range(10)])
            self.assertEqual((got["dev.in"], got["dev.key"]), ([bytes([200 + i] * 4) for i in range(3)], [b"\x01"] * 3))
            with self.assertRaises(SystemExit):
                self.split(d, "2027", ["3"])   # the task's own seed gives its own items
            self.assertRaises(SystemExit, split.new_items, "text", 1, 3)

    def test_without_it_a_fifth_of_train_as_before(self):
        for fresh in ((), ("0",)):   # confirm.yml passes 0 for the other tasks
            with tempfile.TemporaryDirectory() as d:
                self.built(d)
                got, items, asked = self.split(d, "7", fresh)
            self.assertEqual((items, asked), ({"train": 8, "dev": 2}, []))
            self.assertEqual(sorted(got["train.in"] + got["dev.in"]), [bytes([i] * 4) for i in range(10)])
            self.assertEqual([x[0] % 2 for x in got["dev.in"]], [k[0] for k in got["dev.key"]])


if __name__ == "__main__":
    unittest.main()
