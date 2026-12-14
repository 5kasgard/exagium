"""Offline unit tests (stdlib + gcc only, no numpy required) for distill/optdigits.py and experiments/distill_optdigits.py."""
import importlib.util, os, struct, subprocess, sys, tempfile, unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "distill"))
import optdigits as DO  # noqa: E402


def _write_rec(path, items):
    with open(path, "wb") as fh:
        for item in items:
            b = bytes(item)
            fh.write(struct.pack("<I", len(b)) + b)


def _synthetic_mlp2l_weights(d=4, h1=3, h2=2, c=3):
    # Affine ordinal table T1[j][v][u] = (v - 4) * slope[j][u]
    t1 = [
        [[((v - 4) * ((j + 1) * (u + 1) * 0.05 - 0.12)) for u in range(h1)] for v in range(256)]
        for j in range(d)
    ]
    b1 = [0.1 * (u + 1) for u in range(h1)]
    w2 = [[0.2 if (u + v) % 2 == 0 else -0.15 for v in range(h2)] for u in range(h1)]
    b2 = [0.05, -0.02]
    w3 = [[0.3 * ((v + 1) * (k + 1)) - 0.4 for k in range(c)] for v in range(h2)]
    b3 = [0.01 * k for k in range(c)]
    buf = bytearray(struct.pack("<5i", DO.MAGIC_TBL2, d, h1, h2, c))
    for mat in (
        [x for j_tab in t1 for row in j_tab for x in row],
        b1,
        [x for row in w2 for x in row],
        b2,
        [x for row in w3 for x in row],
        b3,
    ):
        buf.extend(struct.pack(f"<{len(mat)}f", *mat))
    return bytes(buf), (d, h1, h2, c)


class TestDistillOptdigits(unittest.TestCase):
    def test_parse_fold_and_exact_c_equivalence(self):
        raw, (d, h1, h2, c) = _synthetic_mlp2l_weights()
        items = [[(i * 3 + j) % 17 for j in range(d)] for i in range(20)]
        items[0] = [0] * d
        with tempfile.TemporaryDirectory() as td:
            wp = os.path.join(td, "w.bin")
            with open(wp, "wb") as fh:
                fh.write(raw)
            parsed = DO.parse_mlp2l_weights(wp)
            self.assertEqual((parsed["d"], parsed["H1"], parsed["H2"], parsed["C"]), (d, h1, h2, c))
            w1, b1f, max_err = DO.fold_ordinal_t1(parsed["T1"], parsed["b1"], max_val=16)
            self.assertLess(max_err, 1e-5)

            in_rec = os.path.join(td, "in.rec")
            empty_rec = os.path.join(td, "empty.rec")
            _write_rec(in_rec, items)
            open(empty_rec, "wb").close()

            teacher_c = os.path.join(REPO, "runner", "candidates", "label-mlp2l", "infer.c")
            exact_f32_c = os.path.join(td, "exact_f32.c")
            exact_i16_c = os.path.join(td, "exact_i16.c")
            stu_i16_c = os.path.join(td, "stu_i16.c")
            with open(exact_f32_c, "w") as fh:
                fh.write(DO.emit_mlp2l_c(w1, b1f, parsed["W2"], parsed["b2"], parsed["W3"], parsed["b3"], quant="f32"))
            with open(exact_i16_c, "w") as fh:
                fh.write(DO.emit_mlp2l_c(w1, b1f, parsed["W2"], parsed["b2"], parsed["W3"], parsed["b3"], quant="i16"))
            with open(stu_i16_c, "w") as fh:
                fh.write(DO.emit_mlp1l_c(w1, b1f, [[0.1, -0.2, 0.3], [-0.1, 0.2, 0.0], [0.2, 0.1, -0.3]], [0.0, 0.1, -0.1], quant="i16"))

            def compile_run(src_c):
                exe = os.path.join(td, os.path.basename(src_c)[:-2])
                r = subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-o", exe, src_c, "-lm"], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                z = subprocess.run([exe, wp, empty_rec, "0"], capture_output=True)
                self.assertEqual((z.returncode, z.stdout), (0, b""))
                p = subprocess.run([exe, wp, in_rec, str(len(items))], capture_output=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                return [x[0] for x in DO._unpack_records_bytes(p.stdout)]

            t_preds = compile_run(teacher_c)
            f32_preds = compile_run(exact_f32_c)
            i16_preds = compile_run(exact_i16_c)
            stu_preds = compile_run(stu_i16_c)
            self.assertEqual(f32_preds, t_preds)
            self.assertEqual(len(i16_preds), len(items))
            self.assertEqual(len(stu_preds), len(items))


class TestDistillExperimentRule(unittest.TestCase):
    def test_rule_verdicts(self):
        p = os.path.join(REPO, "experiments", "distill_optdigits.py")
        spec = importlib.util.spec_from_file_location("_test_exp_distill", p)
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        ok_flags = {"exact": True, "stdout_identical": True, "client_request_clean": True, "f052_ok": True, "f053_ok": True}
        teacher = dict(ok_flags, dev_acc=0.985, ir_per_item=36000.0)
        base = {
            "pinned": True,
            "dev_items": 956,
            "teacher": teacher,
            "candidates": {"student_distilled": dict(ok_flags, dev_acc=0.982, agreement=0.988, ir_per_item=4500.0)},
        }
        self.assertEqual(M.rule(base)["verdict"], "holds")
        self.assertEqual(M.rule(dict(base, pinned=False))["verdict"], "invalid")
        self.assertEqual(M.rule(dict(base, dev_items=955))["verdict"], "invalid")
        bad_cnt = dict(base, candidates={"s": dict(ok_flags, exact=False, dev_acc=0.985, agreement=0.99, ir_per_item=2000.0)})
        self.assertEqual(M.rule(bad_cnt)["verdict"], "invalid")
        too_slow = dict(base, candidates={"s": dict(ok_flags, dev_acc=0.985, agreement=0.995, ir_per_item=12000.0)})
        self.assertEqual(M.rule(too_slow)["verdict"], "fails")
        low_agr = dict(base, candidates={"s": dict(ok_flags, dev_acc=0.985, agreement=0.970, ir_per_item=4000.0)})
        self.assertEqual(M.rule(low_agr)["verdict"], "fails")


if __name__ == "__main__":
    unittest.main()
