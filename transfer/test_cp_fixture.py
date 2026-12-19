"""Known-answer fixture for the constraint-propagation family's predictor (Q54; K17 split, step a). Offline.

Written before any implementation, so the coder fits the contract, not the contract the code. It is not the item's own
test file (that is transfer/test_fetch.py, which imports these cases), so the coder cannot edit it. Skipped until
families.cp_predict and families.cp_bytes exist; from then on CI runs it on every change.

Contract (forge-mail t-mxu65ey2-7na9 msgs 108-116):
- m = {"bits": [(j, kind, value), ...] as lgn_bits returns, "rules": [[body, head], ...], "C": n classes, "default": c}.
- Atoms: 0..nb-1 are the input bits (apply_bits(m["bits"], X)); nb..nb+C-1 are the class atoms; any higher id is a
  derived atom. A rule fires when every atom in its body is true (an empty body always fires) and makes its head true.
- cp_predict(m, X) forward-chains every rule to a fixed point (Horn, monotone: it terminates even with cycles) and
  returns, per row, the lowest class index whose class atom is true, or m["default"] if none is. Integer array, len(X).
- cp_bytes(m, d) returns bytes: deterministic for a model, longer when a rule is added.
"""
import os, sys, unittest

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import families as F  # noqa: E402

READY = hasattr(F, "cp_predict") and hasattr(F, "cp_bytes")
BITS = [(0, 0, 1), (1, 0, 1)]          # b0: x0 >= 1, b1: x1 >= 1; column 2 is never used
NB, C = len(BITS), 2                    # class atoms: 2 (class 0) and 3 (class 1); derived atoms from 4
X = np.array([[0, 0, 7], [1, 0, 7], [0, 1, 7], [1, 1, 7]])


def model(rules, default=0, C=C):
    return {"bits": BITS, "rules": rules, "C": C, "default": default}


@unittest.skipUnless(READY, "cp_predict/cp_bytes not implemented yet (Q54 step a)")
class CPPredict(unittest.TestCase):
    def pred(self, rules, default=0, X=X, C=C):
        out = F.cp_predict(model(rules, default, C), X)
        self.assertEqual(len(out), len(X))
        return [int(v) for v in out]

    def test_conjunction(self):
        self.assertEqual(self.pred([[[0, 1], NB + 1]]), [0, 0, 0, 1])          # b0 and b1 -> class 1

    def test_chain_to_fixed_point_regardless_of_rule_order(self):
        rules = [[[4, 1], NB + 1], [[0], 4]]                                     # needs b0 -> d4 first
        self.assertEqual(self.pred(rules), [0, 0, 0, 1])
        self.assertEqual(self.pred(rules[::-1]), [0, 0, 0, 1])

    def test_tie_takes_lowest_class_and_none_takes_default(self):
        rules = [[[0], NB + 1], [[0], NB + 0]]                                   # b0 fires both classes
        self.assertEqual(self.pred(rules, default=1), [1, 0, 1, 0])

    def test_empty_body_always_fires(self):
        self.assertEqual(self.pred([[[], NB + 1]]), [1, 1, 1, 1])

    def test_cycle_terminates(self):
        self.assertEqual(self.pred([[[4], 5], [[5], 4], [[5], NB + 1]], default=0), [0, 0, 0, 0])

    def test_unused_columns_do_not_matter(self):
        Y = X.copy(); Y[:, 2] = [-5, 0, 3, 99]
        rules = [[[0, 1], NB + 1]]
        self.assertEqual(self.pred(rules, X=Y), self.pred(rules))

    def test_three_classes(self):
        self.assertEqual(self.pred([[[0], NB + 2], [[1], NB + 1]], default=0, C=3), [0, 2, 1, 1])


@unittest.skipUnless(READY, "cp_predict/cp_bytes not implemented yet (Q54 step a)")
class CPBytes(unittest.TestCase):
    def test_deterministic_and_grows_with_rules(self):
        m1, m2 = model([[[0, 1], NB + 1]]), model([[[0, 1], NB + 1], [[0], 4]])
        b1 = F.cp_bytes(m1, 3)
        self.assertIsInstance(b1, bytes)
        self.assertEqual(b1, F.cp_bytes(model([[[0, 1], NB + 1]]), 3))
        self.assertGreater(len(F.cp_bytes(m2, 3)), len(b1))


if __name__ == "__main__":
    unittest.main()
