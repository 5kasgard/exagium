"""Item test for experiments/rediscover_cp/rcp_learner.py: same rules as the frozen reference, and fast at full size.

SameRules runs wherever numpy is installed: experiments/test_experiments.py imports it, so the worker's checks run it (main CI has no numpy and skips it). Fast runs
only when this file is run on its own (python3 -m unittest experiments/rediscover_cp/test_rcp_learner.py), which is how the
worker runs an item's test: with the slow learner on main it takes over 60 s, and it must not slow every other job."""
import os, signal, sys, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import numpy as np
    import rcp_learner as learner
    import rcp_reference as reference
    from rcp_tables import table
except ImportError:   # the unit venv has no numpy
    learner = reference = table = None

OWN = any(str(a).replace("\\", "/").endswith("rediscover_cp/test_rcp_learner.py") for a in sys.argv)
FULL = dict(n=3800, nb=256, C=10, planted=60, p=0.1)   # the size at which the reference search takes hours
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


@unittest.skipIf(learner is None, "numpy")
class Scorer(unittest.TestCase):
    def test_scorer_matches_reference_scan(self):
        # _score_all must pick exactly the candidate the reference's scan picks, round after round.
        nb, C = 5, 3
        cands = reference.candidates(nb, C)
        for seed in range(4):
            B, y = table(seed, 60, nb, C)
            default = int(np.bincount(y, minlength=C).argmax())
            rules = []
            for _ in range(2):
                right0 = int((reference.predict(rules, C, default, B) == y).sum())
                best, want = right0, None
                for i, (body, head) in enumerate(cands):
                    r = int((reference.predict(rules + [[body, head]], C, default, B) == y).sum())
                    if r > best:
                        best, want = r, i
                with self.subTest(seed=seed, step=len(rules)):
                    self.assertEqual(learner._score_all(B, y, C, rules, cands), want)
                if want is None:
                    break
                body, head = cands[want]
                rules.append([body, head])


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
