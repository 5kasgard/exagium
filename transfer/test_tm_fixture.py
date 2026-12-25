"""Known-answer fixture for the Tsetlin family's predictor and serializer (Q54; K479, step a). Offline; no learner."""
import os, struct, sys, unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from families import tm_predict, tm_bytes

# b0 = x0 >= 5, b1 = x0 >= 10. literals: 0 = b0, 1 = not b0, 2 = b1, 3 = not b1
BITS = [(0, 0, 5), (0, 0, 10)]
X = np.array([[3], [7], [12]], dtype=np.uint8)   # bits: (0,0), (1,0), (1,1)


def model(clauses, C=2):
    return dict(bits=BITS, C=C, clauses=clauses)


class TMPredict(unittest.TestCase):
    def test_single_clause(self):
        # class 1, positive "not b0": fires on row 0 only
        self.assertEqual(tm_predict(model([(1, 1, [1])]), X).tolist(), [1, 0, 0])

    def test_polarity_pair(self):
        # class 0: +b0, -b1; class 1: +not b1. Row 0: 0 vs 1 -> 1. Row 1: 1 vs 1 -> 0. Row 2: 0 vs 0 -> 0.
        m = model([(0, 1, [0]), (0, -1, [2]), (1, 1, [3])])
        self.assertEqual(tm_predict(m, X).tolist(), [1, 0, 0])

    def test_tie_lowest_index(self):
        # class 0: +b0; class 1: +b1. Row 2 fires both once -> class 0.
        self.assertEqual(tm_predict(model([(0, 1, [0]), (1, 1, [2])]), X).tolist()[2], 0)

    def test_empty_clause_does_not_fire(self):
        # class 0 has only an empty positive clause; if it fired it would win every row.
        m = model([(0, 1, []), (1, 1, [1])])
        self.assertEqual(tm_predict(m, X).tolist(), [1, 0, 0])


class TMBytes(unittest.TestCase):
    def test_length(self):
        # header 20 + 2 bits x 12 + three clauses of 12 + 4 bytes per literal
        m = model([(0, 1, [0]), (0, -1, [2]), (1, 1, [3])])
        blob = tm_bytes(m, 1)
        self.assertEqual(len(blob), 20 + 12 * 2 + (12 + 4) * 3)
        self.assertEqual(struct.unpack("<5i", blob[:20]), (0x544D4E31, 1, 2, 2, 3))


if __name__ == "__main__":
    unittest.main()
