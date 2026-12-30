"""Item test for experiments/rediscover_cp/rcp_learner.py: same rules as the frozen reference, and fast at full size.

SameRules runs wherever numpy is installed: experiments/test_experiments.py imports it, so the worker's checks run it (main CI has no numpy and skips it). Fast runs
only when this file is run on its own (python3 -m unittest experiments/rediscover_cp/test_rcp_learner.py), which is how the
worker runs an item's test: with the slow learner on main it takes over 60 s, and it must not slow every other job."""
import os, signal, sys, time, unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import rcp_learner as learner
    import rcp_reference as reference
    from rcp_tables import table
except ImportError:   # the unit venv has no numpy
    learner = reference = table = None

OWN = any(str(a).replace("\\", "/").endswith("rediscover_cp/test_rcp_learner.py") for a in sys.argv)
FULL = dict(n=3800, nb=256, C=10, planted=60, p=0.1)
LIMIT_S = 60


@unittest.skipIf(learner is None, "numpy")
class SameRules(unittest.TestCase):
    def test_small_tables(self):
        for seed in range(12):
            n, nb, C = 40 + 7 * seed, 3 + seed % 8, 2 + seed % 3
            B, y = table(seed, n, nb, C)
            with self.subTest(seed=seed):
                self.assertEqual(learner.train(B.copy(), y.copy(), C), reference.train(B, y, C))

    def test_two_bits_together(self):
        B, y = table(5, 200, 6, 2, planted=1, noise=0.0)
        rules = learner.train(B.copy(), y.copy(), 2)
        self.assertEqual(rules, reference.train(B, y, 2))
        self.assertEqual(len(rules[0][0]), 2)

    def test_inputs_unchanged(self):
        B, y = table(3, 80, 5, 3)
        B0, y0 = B.copy(), y.copy()
        learner.train(B, y, 3)
        self.assertTrue((B == B0).all() and (y == y0).all())

    def test_train_uses_score_all(self):
        calls = []
        orig = learner._score_all

        def spy(*a, **k):
            calls.append(1)
            return orig(*a, **k)
        learner._score_all = spy
        try:
            B, y = table(1, 60, 4, 2)
            self.assertEqual(learner.train(B.copy(), y.copy(), 2), reference.train(B, y, 2))
        finally:
            learner._score_all = orig
        self.assertTrue(calls)


@unittest.skipIf(learner is None, "numpy")
@unittest.skipUnless(OWN, "runs only as its own file (the item's test)")
class Fast(unittest.TestCase):
    def test_full_size_within_limit(self):
        B, y = table(11, FULL["n"], FULL["nb"], FULL["C"], planted=FULL["planted"], p=FULL["p"])

        def stop(*_):
            raise TimeoutError(f"train took over {LIMIT_S} s at full size")
        old = signal.signal(signal.SIGALRM, stop)
        signal.alarm(LIMIT_S)
        try:
            t = time.monotonic()
            rules = learner.train(B, y, FULL["C"])
            took = time.monotonic() - t
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        self.assertLessEqual(took, LIMIT_S)
        self.assertEqual(len(rules), reference.H)


if __name__ == "__main__":
    unittest.main()
