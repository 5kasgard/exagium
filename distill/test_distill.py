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


class TestDistillText(unittest.TestCase):
    def _synthetic_text_dataset(self, td, n_train=220, n_dev=40):
        vocab = list("\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
        card = {"classes": len(vocab), "input": {"bytes": 16}, "class_chars": vocab}
        card_p = os.path.join(td, "card.json")
        with open(card_p, "w", encoding="utf-8") as fh:
            import json
            json.dump(card, fh)
        corpus = (
            b"First Citizen:\nBefore we proceed any further, hear me speak.\n"
            b"All:\nSpeak, speak.\n"
            b"First Citizen:\nYou are all resolved rather to die than to famish?\n"
            b"All:\nResolved. resolved.\n"
            b"MENENIUS:\nThere was a time when all the body's members rebell'd against the belly!\n"
        ) * 20
        tr_x, tr_y = [], []
        for i in range(16, 16 + n_train):
            tr_x.append(corpus[i - 16:i])
            tr_y.append(bytes([vocab.index(chr(corpus[i]))]))
        dv_x = [corpus[i - 16:i] for i in range(16 + n_train, 16 + n_train + n_dev)]
        tr_in, tr_key = os.path.join(td, "train.in"), os.path.join(td, "train.key")
        dv_in, empty_rec = os.path.join(td, "dev.in"), os.path.join(td, "empty.rec")
        _write_rec(tr_in, tr_x)
        _write_rec(tr_key, tr_y)
        _write_rec(dv_in, dv_x)
        open(empty_rec, "wb").close()
        return card, card_p, tr_in, tr_key, dv_in, empty_rec, tr_x, tr_y, dv_x

    def test_exact_kn_lut_candidate_reproducible_and_bit_exact(self):
        import text as DT
        with tempfile.TemporaryDirectory() as td:
            card, card_p, tr_in, tr_key, dv_in, empty_rec, tr_x, tr_y, dv_x = self._synthetic_text_dataset(td)
            kn_train = os.path.join(REPO, "runner", "candidates", "label-kn", "train.py")
            lut_train = os.path.join(REPO, "runner", "candidates", "label-kn-lut", "train.py")
            kn_w = os.path.join(td, "kn.bin")
            lut_w1 = os.path.join(td, "lut1.bin")
            lut_w2 = os.path.join(td, "lut2.bin")
            subprocess.run([sys.executable, "-s", "-P", kn_train, card_p, tr_in, tr_key, kn_w], check=True)
            subprocess.run([sys.executable, "-s", "-P", lut_train, card_p, tr_in, tr_key, lut_w1], check=True)
            subprocess.run([sys.executable, "-s", "-P", lut_train, card_p, tr_in, tr_key, lut_w2], check=True)

            b1 = open(lut_w1, "rb").read()
            b2 = open(lut_w2, "rb").read()
            self.assertEqual(b1, b2)

            lkn = DT.parse_lkn1_weights(kn_w)
            dist = DT.distill_kn_model(lkn["gamma"], lkn["a"], lkn["order"], lkn["C"])
            b_dist = DT.pack_knl1_weights(dist, bytes(ord(c) for c in card["class_chars"]))
            self.assertEqual(b1, b_dist)

            kn_exe = os.path.join(td, "kn_infer")
            lut_exe = os.path.join(td, "lut_infer")
            for src, exe in (
                (os.path.join(REPO, "runner", "candidates", "label-kn", "infer.c"), kn_exe),
                (os.path.join(REPO, "runner", "candidates", "label-kn-lut", "infer.c"), lut_exe),
            ):
                r = subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-o", exe, src], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

            z = subprocess.run([lut_exe, lut_w1, empty_rec, "0"], capture_output=True)
            self.assertEqual((z.returncode, z.stdout), (0, b""))

            p_kn = subprocess.run([kn_exe, kn_w, dv_in, str(len(dv_x))], capture_output=True, check=True)
            p_lut = subprocess.run([lut_exe, lut_w1, dv_in, str(len(dv_x))], capture_output=True, check=True)
            preds_kn = [x[0] for x in DO._unpack_records_bytes(p_kn.stdout)]
            preds_lut = [x[0] for x in DO._unpack_records_bytes(p_lut.stdout)]
            preds_py = DT.eval_knl1_python(b_dist, dv_x)
            self.assertEqual(preds_lut, preds_kn)
            self.assertEqual(preds_py, preds_kn)

            # Student compact search runs cleanly with zero numpy
            to_cls = {ord(ch): idx for idx, ch in enumerate(card["class_chars"])}
            seqs = [tuple(to_cls[b] for b in x) + (y[0],) for x, y in zip(tr_x, tr_y)]
            stu_bytes, tbl, cfg, _ = DT.search_compact_student(card, seqs)
            self.assertGreater(len(tbl), 0)
            self.assertIn("weights_bytes", cfg)
            stu_preds = DT.eval_knl1_python(stu_bytes, dv_x)
            self.assertEqual(len(stu_preds), len(dv_x))

            # Formal runner candidate directory check
            spec = importlib.util.spec_from_file_location("_runner_run_mod", os.path.join(REPO, "runner", "run.py"))
            RR = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(RR)
            info = RR.cand("label-kn-lut")
            self.assertEqual((info["name"], info["lane"]), ("label-kn-lut", "pure"))
            self.assertTrue(os.path.isdir(info["dir"]) and set(info["files"]) == {"train.py", "infer.c"})


class TestDistillTextRule(unittest.TestCase):
    def test_rule_verdicts(self):
        p = os.path.join(REPO, "experiments", "distill_text.py")
        spec = importlib.util.spec_from_file_location("_test_exp_distill_text", p)
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        ok_flags = {"exact": True, "stdout_identical": True, "client_request_clean": True, "f052_ok": True, "f053_ok": True}
        teacher = dict(ok_flags, dev_acc=0.515, ir_per_item=80000.0, ir_per_item_with_startup=81000.0, weights_bytes=3800000)
        ex = dict(ok_flags, dev_acc=0.515, agreement=1.0, ir_per_item=2000.0, ir_per_item_with_startup=2100.0, weights_bytes=520000)
        st = dict(ok_flags, dev_acc=0.510, agreement=0.95, ir_per_item=1900.0, ir_per_item_with_startup=2000.0, weights_bytes=260000)
        base = {
            "pinned": True, "dev_items": 6000, "reproduce_identical": True, "candidate_matches_distill": True,
            "teacher": teacher, "candidates": {"exact_kn_lut": ex, "student_kn_pruned": st},
        }
        self.assertEqual(M.rule(base)["verdict"], "holds")
        self.assertEqual(M.rule(dict(base, pinned=False))["verdict"], "invalid")
        self.assertEqual(M.rule(dict(base, dev_items=5999))["verdict"], "invalid")
        self.assertEqual(M.rule(dict(base, reproduce_identical=False))["verdict"], "invalid")
        self.assertEqual(M.rule(dict(base, candidates={"exact_kn_lut": dict(ex, exact=False), "student_kn_pruned": st}))["verdict"], "invalid")

        self.assertEqual(M.rule(dict(base, candidates={"exact_kn_lut": dict(ex, agreement=0.999), "student_kn_pruned": st}))["verdict"], "fails")
        self.assertEqual(M.rule(dict(base, candidates={"exact_kn_lut": dict(ex, ir_per_item=4500.0), "student_kn_pruned": st}))["verdict"], "fails")
        self.assertEqual(M.rule(dict(base, candidates={"exact_kn_lut": dict(ex, weights_bytes=1000000), "student_kn_pruned": st}))["verdict"], "fails")
        self.assertEqual(M.rule(dict(base, candidates={"exact_kn_lut": ex, "student_kn_pruned": dict(st, dev_acc=0.490)}))["verdict"], "fails")


if __name__ == "__main__":
    unittest.main()
