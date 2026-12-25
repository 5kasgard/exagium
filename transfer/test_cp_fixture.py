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
from unittest import mock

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


def table(rows, types):
    """(card, X, y) from [(features, class, how many rows)]."""
    X = np.array([f for f, _, n in rows for _ in range(n)])
    y = np.array([c for _, c, n in rows for _ in range(n)])
    return {"types": types, "d": len(types), "n_classes": int(y.max()) + 1}, X, y


@unittest.skipUnless(hasattr(F, "train_cp"), "train_cp not implemented yet (Q54 step b)")
class TrainCP(unittest.TestCase):
    """The learner (queue K382; this fixture is K385, written before any learner exists and kept out of the coder's files).

    Contract:
    - train_cp(card, X, y, seed) returns a model for cp_predict: bits = lgn_bits(card, X), C = card["n_classes"], default = the
      most frequent class of y. It sees X and y only (training data) and gives the same model for the same arguments.
    - Each step adds the rule that raises the accuracy of cp_predict on (X, y) the most (ties broken the same way for the
      same seed); when none raises it, training ends. So a table whose bits say nothing about the class gives no rule, the
      last rule for a class is never idle, and training does not stop while a rule under the cap would still raise accuracy.
      Rules are listed in the order they were added. A body has one or two bits. Three were tried on 2026-12-24 on training rows of
      optdigits and adult and brought neither within 2 points of the better of linear and mlp16; on text two already pass both
      (PLAN.md, step 2).
      A rule whose head is a derived atom never raises accuracy on its own, so one rule at a time only adds class rules.
    - CP_H, a constant of the module read when train_cp runs, is the most rules a model may have.
    """
    BIN = ["ordinal"] * 3   # 0/1 columns: lgn_bits makes one bit x >= 1 for each that is 1 in at least a fifth of the rows

    def fit(self, card, X, y, seed=0):
        m = F.train_cp(card, X, y, seed)
        out = F.cp_predict(m, X)                                    # every model must pass through both functions of step a
        self.assertEqual(len(out), len(y))
        self.assertIsInstance(F.cp_bytes(m, card["d"]), bytes)
        self.assertEqual((m["C"], m["default"]), (card["n_classes"], int(np.bincount(y).argmax())))
        self.assertEqual([tuple(int(v) for v in b) for b in m["bits"]], [tuple(int(v) for v in b) for b in F.lgn_bits(card, X)])
        self.assertLessEqual(len(m["rules"]), F.CP_H)
        return m, float((np.asarray(out) == y).mean())

    def test_one_bit_decides(self):
        rows = [((c, a, b), c, 6 if c == 0 else 4) for c in (0, 1) for a in (0, 1) for b in (0, 1)]
        m, acc = self.fit(*table(rows, self.BIN))
        self.assertEqual((acc, len(m["rules"])), (1.0, 1))
        # the same with categories, where the smaller class is the one without the feature
        rows = [((c, a, b), c, 4 if c == 0 else 6) for c in (0, 1) for a in (0, 1) for b in (0, 1)]
        m, acc = self.fit(*table(rows, ["categorical"] * 3))
        self.assertEqual((acc, len(m["rules"])), (1.0, 1))

    def test_nothing_to_learn_gives_no_rule(self):
        for n0, n1 in ((3, 2), (2, 3)):                             # every pattern of the bits has the same mix of classes
            rows = [((a, b, c), k, n) for a in (0, 1) for b in (0, 1) for c in (0, 1) for k, n in ((0, n0), (1, n1))]
            for types in (self.BIN, ["categorical"] * 3):
                m, acc = self.fit(*table(rows, types))
                self.assertEqual((list(m["rules"]), acc), ([], 0.6))

    def many(self):
        """40 categories: 20 of class 0 (3 rows each), 20 of class 1 (2 rows each). Every class-1 category needs a rule of its own."""
        return table([((v,), int(v >= 20), 2 if v >= 20 else 3) for v in range(40)], ["categorical"])

    def test_the_cap_holds(self):
        with mock.patch.object(F, "CP_H", 5):
            m, acc = self.fit(*self.many())
            # every class-1 category's rule adds exactly 0.02 (2 of 100 rows), so the cap is reached, not undershot
            self.assertEqual((len(m["rules"]), round(acc, 9)), (5, 0.7))
        with mock.patch.object(F, "CP_H", 0):
            self.assertEqual(list(self.fit(*self.many())[0]["rules"]), [])

    def noisy(self):
        rng = np.random.default_rng(7)
        X = np.c_[rng.permutation(np.arange(300) % 10), rng.integers(0, 10, (300, 2)), rng.integers(0, 4, 300)]   # so x0 >= 6 is one of the bits
        y = np.where(X[:, 0] >= 6, 1, np.where(X[:, 3] == 2, 2, 0))
        flip = rng.random(300) < 0.1
        y[flip] = rng.integers(0, 3, int(flip.sum()))
        return {"types": ["ordinal"] * 3 + ["categorical"], "d": 4, "n_classes": 3}, X, y

    def test_same_arguments_same_model(self):
        plain = lambda m: [[[int(a) for a in b], int(h)] for b, h in m["rules"]]
        card, X, y = self.noisy()
        X0, y0 = X.copy(), y.copy()
        a, b = (self.fit(card, X, y, seed=3)[0] for _ in range(2))
        self.assertEqual(plain(a), plain(b))
        self.assertTrue((X == X0).all() and (y == y0).all())        # the caller's data stay as they were

    def test_ties_follow_the_seed(self):
        """Four identical columns: every useful rule ties with three others. An unseeded tie-break gives different rules
        on repeated calls (all 5 alike by chance about 1 time in 250); a seeded one never does."""
        card, X, y = table([((a, a, a, a), a, 5 if a == 0 else 4) for a in (0, 1)], ["ordinal"] * 4)
        plain = lambda m: [[[int(v) for v in b], int(h)] for b, h in m["rules"]]
        first = plain(self.fit(card, X, y, seed=1)[0])
        for _ in range(4):
            self.assertEqual(plain(self.fit(card, X, y, seed=1)[0]), first)

    def test_no_bits_no_rule(self):
        """A constant column, and a 0/1 column that is 1 in a tenth of the rows: lgn_bits makes no bit of either."""
        card, X, y = table([((5, 0), 0, 9), ((5, 1), 1, 1)], ["ordinal"] * 2)
        self.assertEqual(list(F.lgn_bits(card, X)), [])
        m, acc = self.fit(card, X, y)
        self.assertEqual((list(m["rules"]), acc), ([], 0.9))

    def test_every_step_adds_the_best_rule(self):
        """The contract itself: every rule with one or two bits is tried through cp_predict, at every step and at the end.
        The second table needs two bits together; a learner with one-bit rules only (PR #748) passes every other case. The third
        needs a rule for the default class, over rows of two other rules and rows that the default already has right."""
        card, X, y = self.noisy()
        pairs = np.where((X[:, 0] >= 6) & (X[:, 3] == 2), 1, np.where((X[:, 0] < 6) & (X[:, 3] == 1), 2, 0))
        back = table([((0, 0), 0, 60), ((0, 1), 0, 40), ((1, 0), 1, 50), ((1, 1), 0, 20), ((2, 0), 1, 50), ((2, 1), 0, 20)],
                     ["categorical", "ordinal"])
        for card, X, y, two in ((card, X, y, False), (card, X, np.where(np.arange(300) % 10 == 3, y, pairs), True), (*back, False)):
            m, _ = self.fit(card, X, y)                             # a tenth of the pairs table is noise
            nb = len(m["bits"])
            right = lambda rules: int((np.asarray(F.cp_predict(dict(m, rules=rules), X)) == y).sum())
            every = [[[a] if a == b else [a, b], nb + c] for c in range(m["C"]) for a in range(nb) for b in range(a, nb)]
            for k in range(len(m["rules"]) + 1):
                now, best = right(m["rules"][:k]), max(right(m["rules"][:k] + [rule]) for rule in every)
                if k < len(m["rules"]):
                    self.assertEqual(right(m["rules"][:k + 1]), best)
                    self.assertGreater(best, now)
                else:
                    self.assertLessEqual(best, now)                 # under the cap it ends only when no rule helps
            self.assertTrue(0 < len(m["rules"]) < F.CP_H)
            if two:
                self.assertEqual(max(len(b) for b, _ in m["rules"]), 2)

    def test_it_learns_and_its_last_rule_is_not_idle(self):
        card, X, y = self.noisy()
        m, acc = self.fit(card, X, y)
        self.assertGreater(acc, float(np.bincount(y).max() / len(y)) + 0.2)   # two rules without noise: x0 >= 6 and x3 == 2
        self.assertGreater(acc, 0.79)   # x0 >= 6 alone gives 0.783 here: a learner that stops after its first rule fails
        nb = len(m["bits"])
        last = max(i for i, (_, h) in enumerate(m["rules"]) if nb <= h < nb + m["C"])
        less = dict(m, rules=[r for i, r in enumerate(m["rules"]) if i != last])
        self.assertLess(float((np.asarray(F.cp_predict(less, X)) == y).mean()), acc)


if __name__ == "__main__":
    unittest.main()
