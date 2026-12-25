"""Known answers for the decision tree of PLAN.md, step 3: the learner against its own definition, the C program against numpy."""
import os, struct, subprocess, sys, tempfile, unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import families as F  # noqa: E402


def noisy(n=300, seed=5):
    """columns: ordinal 0..9, categorical 0..4, ordinal noise; three classes; a tenth of the labels is noise"""
    rng = np.random.default_rng(seed)
    X = np.stack([rng.integers(0, 10, n), rng.integers(0, 5, n), rng.integers(0, 30, n)], axis=1).astype(np.uint8)
    y = np.where(X[:, 1] == 2, 1, np.where(X[:, 0] >= 6, 2, 0))
    return X, np.where(rng.random(n) < 0.1, rng.integers(0, 3, n), y), np.array([False, True, False])


CARD = dict(n_classes=3, d=3, types=["ordinal", "categorical", "ordinal"])


class Tree(unittest.TestCase):
    def test_every_split_is_the_best_of_all(self):
        """The definition itself: at every step, every test on every leaf is tried. Impurity is rows x Gini, summed over the leaves."""
        X, y, cat = noisy(120)
        cost = lambda r: len(r) - sum(float((y[r] == c).sum()) ** 2 for c in range(3)) / len(r) if len(r) else 0.0
        tests = [(j, 0, v) for j in range(3) for v in range(30)] + [(1, v, 0) for v in range(5)]      # no byte is above 29
        splits, leaves = F.tree_grow(X, y, 3, cat, 10 ** 6), {0: np.arange(len(y))}
        self.assertGreater(len(splits), 10)
        for step in splits + [None]:
            best = max(cost(r) - cost(r[F.tree_inside(X[r], t)]) - cost(r[~F.tree_inside(X[r], t)]) for r in leaves.values() for t in tests)
            if step is None:
                self.assertLess(best, 1e-6)                        # it ends only when nothing gains
                break
            k, test, a, b = step
            r = leaves.pop(k)
            leaves[a], leaves[b] = r[F.tree_inside(X[r], test)], r[~F.tree_inside(X[r], test)]
            self.assertAlmostEqual(cost(r) - cost(leaves[a]) - cost(leaves[b]), best, places=6)

    def test_a_smaller_tree_is_the_first_part_of_a_larger_one(self):
        X, y, cat = noisy()
        big = F.tree_grow(X, y, 3, cat, 40)
        self.assertEqual(len(big), 39)
        self.assertEqual(F.tree_grow(X, y, 3, cat, 12), big[:11])

    def test_one_value_of_a_category_takes_one_test(self):
        X = np.repeat(np.arange(5, dtype=np.uint8), 20)[:, None]
        y = (X[:, 0] == 2).astype(int)
        self.assertEqual(F.tree_model(F.tree_grow(X, y, 2, np.array([True]), 9), X, y, 2), dict(root=0, nodes=[(0, 2, 0, ~1, ~0)], C=2))
        self.assertEqual(len(F.tree_grow(X, y, 2, np.array([False]), 9)), 2)      # as an ordinal column it takes two

    def test_the_size_is_the_best_one_on_the_rows_held_back(self):
        X, y, cat = noisy(400)
        a, b = np.arange(300), np.arange(300, 400)
        splits = F.tree_grow(X[a], y[a], 3, cat, 10 ** 6)
        right = [int((F.tree_predict(F.tree_model(splits[:n], X[a], y[a], 3), X[b]) == y[b]).sum()) for n in range(len(splits) + 1)]
        self.assertEqual(F.tree_size(splits, X[a], y[a], 3, X[b], y[b]), 1 + right.index(max(right)))
        self.assertGreater(max(right), right[-1])                  # the whole tree has learned the noise, so the choice matters here

    def test_it_chooses_on_a_fifth_that_the_seed_draws_and_learns_from_all_rows(self):
        X, y, cat = noisy(400)
        for seed in (1, 2):
            p = np.random.default_rng(seed).permutation(400)
            a, b = np.sort(p[:320]), np.sort(p[320:])
            with mock.patch.object(F, "tree_size", return_value=7) as size:
                m = F.train_tree(CARD, X, y, seed)
            splits, Xa, ya, C, Xb, yb = size.call_args.args
            self.assertEqual((splits, C), (F.tree_grow(X[a], y[a], 3, cat, F.TREE_MAX), 3))
            for got, want in (Xa, X[a]), (ya, y[a]), (Xb, X[b]), (yb, y[b]):
                np.testing.assert_array_equal(got, want)
            self.assertEqual(m, F.tree_model(F.tree_grow(X, y, 3, cat, 7), X, y, 3))
        self.assertEqual(len(F.train_tree(CARD, X, y, 1, 17)["nodes"]), 16)

    def test_nothing_to_split(self):
        X = np.zeros((9, 3), np.uint8)
        for y, want in (np.array([2] * 9), 2), (np.array([0, 1, 1, 1, 0, 2, 1, 0, 2]), 1):   # one class; no column that differs
            m = F.train_tree(CARD, X, y, 1)
            self.assertEqual((m["root"], m["nodes"]), (~want, []))
            self.assertEqual(F.tree_predict(m, X).tolist(), [want] * 9)


class TreeInC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "infer_tree.c")
        gcc = ["gcc", "-O2", "-std=c11", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
        cls.exe, cls.checked = os.path.join(cls.tmp.name, "tree"), os.path.join(cls.tmp.name, "tree-checked")
        subprocess.run(gcc + ["-o", cls.exe, src], check=True)
        san, hello = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"], os.path.join(cls.tmp.name, "hello.c")
        with open(hello, "w") as f:
            f.write("int main(void) { return 0; }\n")
        try:                                                        # a compiler without the sanitizers still runs the plain checks
            subprocess.run(["gcc", *san, "-o", hello + ".out", hello], check=True, capture_output=True)
            subprocess.run([hello + ".out"], check=True, capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            san = []
        subprocess.run(gcc + san + ["-o", cls.checked, src], check=True)

    def run_c(self, blob, X, exe=None, n=None):
        w, x = os.path.join(self.tmp.name, "w"), os.path.join(self.tmp.name, "x")
        with open(w, "wb") as f:
            f.write(blob)
        X.tofile(x)
        r = subprocess.run([exe or self.exe, w, x, str(len(X) if n is None else n)], capture_output=True, timeout=60,
                           env=dict(os.environ, ASAN_OPTIONS="detect_leaks=0"))   # the program ends without freeing
        return r.returncode, list(r.stdout)

    def test_same_answers_as_numpy(self):
        X, y, cat = noisy()
        rng = np.random.default_rng(3)
        anything = rng.integers(0, 256, (500, 3)).astype(np.uint8)   # bytes that training never saw too
        for leaves in (1, 2, 30, 10 ** 6):
            m = F.tree_model(F.tree_grow(X, y, 3, cat, leaves), X, y, 3)
            for rows in X, anything:
                for exe in self.exe, self.checked:
                    self.assertEqual(self.run_c(F.tree_bytes(m, 3), rows, exe), (0, F.tree_predict(m, rows).tolist()))
        self.assertEqual(self.run_c(F.tree_bytes(m, 3), X, n=0), (0, []))

    def test_a_test_covers_its_range_and_no_more(self):
        X = np.arange(256, dtype=np.uint8)[:, None]
        for lo, span in (0, 0), (0, 255), (7, 0), (100, 20), (255, 0):
            m = dict(root=0, nodes=[(0, lo, span, ~1, ~0)], C=2)
            want = [int(lo <= v <= lo + span) for v in range(256)]
            self.assertEqual(F.tree_predict(m, X).tolist(), want)
            self.assertEqual(self.run_c(F.tree_bytes(m, 1), X), (0, want))

    def test_it_refuses_what_it_cannot_walk(self):
        X = np.zeros((2, 3), np.uint8)
        run = lambda blob: self.run_c(blob, X, self.checked)       # a read outside the file ends with another code than 3
        head = lambda n, root, d=3, C=2: struct.pack("<5i", 0x54524545, d, C, n, root)
        two = lambda *a, **k: head(2, 0, **k) + struct.pack("<10i", *a)
        ok = (0, 0, 5, 1, ~0, 2, 4, 0, ~1, ~0)
        self.assertEqual(run(two(*ok)), (0, [0, 0]))
        for at, value in ((0, 3), (0, -1), (1, -1), (1, 256), (2, -1), (2, 256), (1, 252), (3, 0), (3, 2), (4, ~2), (8, 1), (8, 0)):
            bad = list(ok)                                          # column, lo, span, a range past 255, a child that is no later node, a class
            bad[at] = value
            self.assertEqual(run(two(*bad)), (3, []), (at, value))
        for blob in (two(*ok)[:-4], two(*ok) + b"\0" * 4, head(0, 0), head(0, ~2), head(1, ~0) + struct.pack("<5i", *ok[:3], ~0, ~1),
                     two(*ok, d=0), two(*ok, C=0), two(*ok, C=256), b"", b"\0" * 60):
            self.assertEqual(run(blob), (3, []), blob[:20])
        for n in 3, -1, 2 ** 62:                                    # more items than the file holds
            self.assertEqual(self.run_c(two(*ok), X, n=n), (2, []))


if __name__ == "__main__":
    unittest.main()
