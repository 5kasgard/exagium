"""online-logreg (queue K99): train.py warm start + infer.c in the labelled-feedback mode, on a synthetic stream."""
import json, os, random, shutil, struct, subprocess, sys, tempfile, unittest

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "candidates", "online-logreg")   # here, not in the candidate folder: run.py cand() refuses extra files there
D = 4


def rec(b):
    return struct.pack("<I", len(b)) + b


def stream(n, seed, w):
    """bytes rows and labels y = 1 iff w . (b / 255 * 8 - 4) > 0"""
    rnd = random.Random(seed)
    X = [bytes(rnd.randrange(256) for _ in range(D)) for _ in range(n)]
    y = [int(sum(wj * (b / 255 * 8 - 4) for wj, b in zip(w, x)) > 0) for x in X]
    return X, y


@unittest.skipUnless(shutil.which("cc"), "no C compiler")
class OnlineLogreg(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tempfile.mkdtemp()
        t = cls.t
        cls.exe = os.path.join(t, "infer")
        subprocess.run(["cc", "-O2", "-o", cls.exe, os.path.join(HERE, "infer.c"), "-lm"], check=True)
        # train on one rule, stream on a rule that has moved, as on the drift task
        Xtr, ytr = stream(400, 1, [1.0, -1.0, 0.5, 0.0])
        cls.X, cls.y = stream(600, 2, [0.2, -1.0, 1.0, 0.8])
        open(os.path.join(t, "card.json"), "w").write(json.dumps({"input": {"bytes": D}}))
        open(os.path.join(t, "train.in"), "wb").write(b"".join(rec(x) for x in Xtr))
        open(os.path.join(t, "train.key"), "wb").write(b"".join(rec(bytes([v])) for v in ytr))
        subprocess.run([sys.executable, "-s", "-P", os.path.join(HERE, "train.py"), *(os.path.join(t, f) for f in
                        ("card.json", "train.in", "train.key", "weights.bin"))], check=True)
        cls.inp = os.path.join(t, "in.rec")
        open(cls.inp, "wb").write(b"".join(rec(x) + rec(bytes([v])) for x, v in zip(cls.X, cls.y)))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.t, ignore_errors=True)

    def run_infer(self, n):
        out = subprocess.run([self.exe, os.path.join(self.t, "weights.bin"), self.inp, str(n)], capture_output=True,
                             check=True).stdout
        recs, i = [], 0
        while i < len(out):
            k = struct.unpack_from("<I", out, i)[0]
            recs.append(out[i + 4:i + 4 + k]); i += 4 + k
        return recs

    def test_weights_are_d_plus_bias_float64(self):
        self.assertEqual(os.path.getsize(os.path.join(self.t, "weights.bin")), 8 * (D + 1))

    def test_exactly_n_one_byte_records(self):
        recs = self.run_infer(len(self.X))
        self.assertEqual(len(recs), len(self.X))
        self.assertTrue(all(len(r) == 1 and r[0] in (0, 1) for r in recs))

    def test_zero_items_write_nothing(self):
        out = subprocess.run([self.exe, os.path.join(self.t, "weights.bin"), self.inp, "0"], capture_output=True, check=True)
        self.assertEqual(out.stdout, b"")

    def test_beats_majority_by_ten_points(self):
        recs = self.run_infer(len(self.X))
        acc = sum(r[0] == v for r, v in zip(recs, self.y)) / len(self.y)
        maj = max(sum(self.y), len(self.y) - sum(self.y)) / len(self.y)
        self.assertGreaterEqual(acc - maj, 0.10, f"accuracy {acc:.3f}, majority {maj:.3f}")

    def test_answer_i_does_not_depend_on_key_i(self):
        # honest by construction: flipping every key from item m on leaves answers 0..m unchanged
        m = 300
        flipped = os.path.join(self.t, "flipped.rec")
        open(flipped, "wb").write(b"".join(rec(x) + rec(bytes([v ^ (i >= m)])) for i, (x, v) in enumerate(zip(self.X, self.y))))
        a = self.run_infer(len(self.X))
        b = subprocess.run([self.exe, os.path.join(self.t, "weights.bin"), flipped, str(len(self.X))], capture_output=True,
                           check=True).stdout
        self.assertEqual(b"".join(struct.pack("<I", 1) + r for r in a[:m + 1]), b[:5 * (m + 1)])


if __name__ == "__main__":
    unittest.main()
