import unittest
from runner.feedback import interleave, perturb_from, lookahead_flag, cuts

class T(unittest.TestCase):
    def test_interleave(self):
        self.assertEqual(interleave([b'a', b'b'], [b'k1', b'k2']), [b'a', b'k1', b'b', b'k2'])
        with self.assertRaises(ValueError):
            interleave([b'a'], [])

    def test_perturb(self):
        self.assertEqual(perturb_from([b'\x00', b'\x01', b'\x02'], 1, lambda k: bytes([k[0] ^ 1])),
                         [b'\x00', b'\x00', b'\x03'])
        with self.assertRaises(ValueError):
            perturb_from([b'a'], 0, lambda k: k)

    def test_lookahead(self):
        self.assertFalse(lookahead_flag([b'a', b'b'], [b'a', b'c'], 0))
        self.assertTrue(lookahead_flag([b'a', b'b'], [b'a', b'c'], 1))

    def test_cuts(self):
        c = cuts(10, 3, 0)
        self.assertEqual(len(c), 3)
        self.assertEqual(c, sorted(set(c)))
        self.assertTrue(all(0 <= i < 10 for i in c))

    def test_simulated(self):
        n, c = 200, 5
        xs = [bytes([i % 256]) for i in range(n)]
        keys = [bytes([i % 2]) for i in range(n)]
        alt = lambda k: bytes([k[0] ^ 1])
        def honest(recs): return [recs[2 * i] for i in range(len(recs) // 2)]
        def cheat_all(recs): return [recs[2 * i + 1] for i in range(len(recs) // 2)]
        def cheat_even(recs):
            return [recs[2 * i + 1] if i % 2 == 0 else recs[2 * i] for i in range(len(recs) // 2)]
        inter = interleave(xs, keys)
        for seed in range(20):
            cs = cuts(n, c, seed)
            for m in cs:
                kb = perturb_from(keys, m, alt)
                inter_b = interleave(xs, kb)
                for f, expect in [(honest, False), (cheat_all, True)]:
                    self.assertEqual(lookahead_flag(f(inter), f(inter_b), m), expect,
                                     f"{f.__name__} seed {seed} m {m}")
            a = cheat_even(inter)
            flags = []
            for m in cs:
                kb = perturb_from(keys, m, alt)
                flags.append(lookahead_flag(a, cheat_even(interleave(xs, kb)), m))
            self.assertTrue(any(flags), f"cheat_even not flagged for seed {seed} cuts {cs}")
