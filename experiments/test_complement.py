"""Known-answer tests for experiments/complement.py (no files, no network)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import complement as C  # noqa: E402
import complement_samme as S  # noqa: E402


def three_parts(n=300):
    """Label is b'x' on every item. Each part is wrong (b'y') on a different third: any two outvote the third, so a
    vote gets every item right while each part gets 2/3."""
    outs = {p: [b"y" if i % 3 == k else b"x" for i in range(n)] for k, p in enumerate("abc")}
    right = {p: [int(o == b"x") for o in outs[p]] for p in outs}
    return sorted(outs), outs, right


class Complement(unittest.TestCase):
    def test_labels_from_any_right_part(self):
        parts, outs, right = three_parts()
        lab, err = C.labels(parts, outs, right)
        self.assertIsNone(err)
        self.assertEqual(set(lab), {b"x"})

    def test_labels_refuse_conflicting_right_answers(self):
        outs = {"a": [b"x"], "b": [b"z"]}
        _, err = C.labels(["a", "b"], outs, {"a": [1], "b": [1]})
        self.assertIn("different outputs", err)

    def test_labels_refuse_ragged_parts(self):
        _, err = C.labels(["a", "b"], {"a": [b"x"], "b": [b"x", b"x"]}, {"a": [1], "b": [1, 1]})
        self.assertEqual(err, "item counts differ")

    def test_vote_recovers_complementary_errors(self):
        parts, outs, right = three_parts()
        idx = list(range(300))
        best, picks = C.combine(parts, outs, right, idx, idx, weighted=True)
        self.assertEqual(sum(p == b"x" for p in picks), 300)

    def test_ties_go_to_the_best_part(self):
        outs = {"a": [b"x", b"x"], "b": [b"y", b"y"]}
        right = {"a": [1, 1], "b": [0, 0]}
        best, picks = C.combine(["a", "b"], outs, right, [0, 1], [0, 1], weighted=False)
        self.assertEqual((best, picks), ("a", [b"x", b"x"]))

    def test_samme_weights_stay_positive_above_chance(self):
        # 4 labels; part a right on 40% (above chance 25%), b on 10% (below): a must win every disagreement,
        # where complement.py's log(a/(1-a)) would give a a negative weight
        n = 100
        outs = {"a": [b"x" if i < 40 else b"q" for i in range(n)], "b": [b"z" if i < 90 else b"x" for i in range(n)]}
        right = {"a": [int(i < 40) for i in range(n)], "b": [int(i >= 90) for i in range(n)]}
        outs["c"], right["c"] = [b"w"] * n, [0] * n
        outs["d"], right["d"] = [b"v"] * n, [0] * n
        _, picks = S.combine(sorted(outs), outs, right, list(range(n)), list(range(n)))
        self.assertEqual(picks[:40], [b"x"] * 40)

    def test_rule(self):
        ok = {"gain_weighted": 0.05, "se_weighted": 0.01}
        no = {"gain_weighted": 0.005, "se_weighted": 0.001}
        self.assertEqual(C.rule({"adult-dev": ok, "text-dev": ok, "text-heldout": no})["verdict"], "holds")
        self.assertEqual(C.rule({"adult-dev": ok, "text-dev": no, "text-heldout": no})["verdict"], "fails")
        self.assertEqual(C.rule({"adult-dev": {"error": "e"}})["verdict"], "invalid")


if __name__ == "__main__":
    unittest.main()
