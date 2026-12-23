"""Tests for the drifting-stream task generator."""
import importlib.util, json, os, tempfile, unittest

import numpy as np

from tasks.drift import generate
from tasks.anomaly import generate as generate_anomaly


class Drift(unittest.TestCase):
    def test_seed_reproducible_and_distinct(self):
        X1, y1, _ = generate(123, 4000)
        X2, y2, _ = generate(123, 4000)
        self.assertEqual(X1.tobytes(), X2.tobytes())
        self.assertEqual(y1.tobytes(), y2.tobytes())

        X3, y3, _ = generate(124, 4000)
        self.assertNotEqual(X1.tobytes(), X3.tobytes())
        self.assertNotEqual(y1.tobytes(), y3.tobytes())

    def test_balance_and_drift(self):
        n, dim, segments = 4000, 16, 4
        X, y, W = generate(7, n, dim, segments)
        block = n // segments

        for s in range(segments):
            share = y[s * block:(s + 1) * block].mean()
            self.assertGreaterEqual(share, 0.4)
            self.assertLessEqual(share, 0.6)

        # Decode the byte-quantized stream back near the original x.
        Xf = X.astype(np.float64) / 255.0 * 8.0 - 4.0
        agree0 = ((Xf[:block] @ W[0] > 0) == y[:block]).mean()
        self.assertGreater(agree0, 0.95)

        last = slice((segments - 1) * block, n)
        agree_last = ((Xf[last] @ W[0] > 0) == y[last]).mean()
        self.assertLess(agree_last, 0.8)


class AnomalyGenerator(unittest.TestCase):
    def test_seed_reproducible_and_distinct(self):
        X1, y1 = generate_anomaly(123, 500)
        X2, y2 = generate_anomaly(123, 500)
        self.assertEqual(X1.tobytes(), X2.tobytes())
        self.assertEqual(y1.tobytes(), y2.tobytes())

        X3, _ = generate_anomaly(124, 500)
        self.assertNotEqual(X1.tobytes(), X3.tobytes())

    def test_shape_and_dtype(self):
        X, y = generate_anomaly(7, 100, length=64)
        self.assertEqual(X.shape, (100, 64))
        self.assertEqual(X.dtype, np.uint8)
        self.assertEqual(y.shape, (100,))
        self.assertEqual(y.dtype, np.uint8)

    def test_balance(self):
        _, y = generate_anomaly(7, 1000, rate=0.1)
        self.assertEqual(int(y.sum()), int(round(0.1 * 1000)))

    def test_zero_rate(self):
        _, y = generate_anomaly(7, 1000, rate=0.0)
        self.assertEqual(int(y.sum()), 0)


class DriftTask(unittest.TestCase):
    def test_build_matches_card(self):
        here = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location("tasks_build_k88", os.path.join(here, "build.py"))
        B = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(B)
        card = json.load(open(os.path.join(here, "drift", "card.json")))
        with tempfile.TemporaryDirectory() as out:
            B.build_drift(out)
            man = json.load(open(os.path.join(out, "drift", "manifest.json")))
        self.assertEqual(man["items"], {"train": 4000, "dev": 2000, "test": 2000})
        self.assertEqual(man["items"], card["items"])
        self.assertEqual(man["files"], card["data"])


if __name__ == "__main__":
    unittest.main()


class AnomalyTask(unittest.TestCase):
    def test_build_matches_card(self):
        here = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location("tasks_build_k192", os.path.join(here, "build.py"))
        B = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(B)
        card = json.load(open(os.path.join(here, "anomaly", "card.json")))
        with tempfile.TemporaryDirectory() as out:
            B.build_anomaly(out)
            man = json.load(open(os.path.join(out, "anomaly", "manifest.json")))
        self.assertEqual(man["items"], {"train": 4000, "dev": 2000, "test": 2000})
        self.assertEqual(man["items"], card["items"])
        self.assertEqual(man["files"], card["data"])
        self.assertEqual(len(card["input"]["types"]), card["input"]["bytes"])


class Anomaly(unittest.TestCase):
    def test_default_list_has_anomaly(self):
        here = os.path.dirname(os.path.abspath(__file__))
        spec = importlib.util.spec_from_file_location("tasks_build_k384", os.path.join(here, "build.py"))
        B = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(B)
        self.assertIn("anomaly", B.DEFAULT_ONLY)
        earlier = ["optdigits", "text", "adult", "sat", "drift"]
        self.assertEqual([x for x in B.DEFAULT_ONLY if x in earlier], earlier)
