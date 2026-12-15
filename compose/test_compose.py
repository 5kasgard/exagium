"""Offline unit tests (stdlib + gcc only, no numpy required) for compose/ and experiments/compose_cascade.py."""
import importlib.util, math, os, struct, subprocess, sys, tempfile, unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in (os.path.join(REPO, "compose"), os.path.join(REPO, "distill")):
    if sub not in sys.path:
        sys.path.insert(0, sub)

import cascade as CC  # noqa: E402
import linear_gbdt as CLG  # noqa: E402
import optdigits as DO  # noqa: E402

# Import compose.optdigits by explicit path since distill/optdigits is also named optdigits
_CO_SPEC = importlib.util.spec_from_file_location("_compose_optdigits_mod", os.path.join(REPO, "compose", "optdigits.py"))
CO = importlib.util.module_from_spec(_CO_SPEC)
_CO_SPEC.loader.exec_module(CO)


def _pack_linear_blob(d=4, c=3):
    # Ordinal/table scores per byte so distinct inputs yield separated top-1/top-2 margins.
    t = []
    for j in range(d):
        for v in range(256):
            for k in range(c):
                val = ((v + 1) * (k + 1) * (j + 2) * 0.03) - (k * 0.11)
                if k == 2 and (j % 2 == 0):
                    val -= 0.05 * v
                t.append(val)
    b1 = [0.05 * k for k in range(c)]
    return struct.pack("<4i", CLG.MAGIC_TBL1, d, 0, c) + struct.pack(f"<{len(t) + c}f", *(t + b1))


def _pack_gbdt_blob(c=3):
    # Two simple depth-1 trees distinguishing feature 0 <= 5 vs > 5 and feature 1 <= 7 vs > 7
    base = [0.1, -0.05, 0.0]
    nodes = [
        (0, 5, 1, 2),    # root tree 0
        (-1, 0, 0, 0),   # leaf 0
        (-1, 0, 1, 0),   # leaf 1
        (1, 7, 4, 5),    # root tree 1
        (-1, 0, 2, 0),   # leaf 2
        (-1, 0, 3, 0),   # leaf 3
    ]
    roots = [0, 3]
    leaves = [
        [0.8, -0.2, -0.4],
        [-0.3, 0.9, 0.1],
        [0.1, -0.4, 0.7],
        [0.2, 0.3, -0.5],
    ]
    out = bytearray(struct.pack("<5i", CLG.MAGIC_GBDT, c, len(roots), len(nodes), len(leaves)))
    out.extend(struct.pack(f"<{c}f", *base))
    for f, thr, l, r in nodes:
        out.extend(struct.pack("<hBBii", f, thr, 0, l, r))
    out.extend(struct.pack(f"<{len(roots)}i", *roots))
    out.extend(struct.pack(f"<{len(leaves) * c}f", *[x for row in leaves for x in row]))
    return bytes(out)


class TestCascadeCalibration(unittest.TestCase):
    def test_calibration_threshold_and_stats(self):
        # Easy high-margin items (margins 4.0, 3.0) agree & correct; low-margin items (0.2, 0.5) rescued by stage2
        margins = [0.2, 3.0, 0.5, 4.0]
        pred1 = [0, 1, 0, 2]
        pred2 = [2, 1, 1, 2]
        y_true = [2, 1, 1, 2]
        cal = CC.calibrate_threshold(margins, pred1, pred2, y_true, cost1=10.0, cost2=100.0, max_acc_drop=0.001, min_agreement=0.99)
        self.assertGreater(cal["tau"], 0.5)
        self.assertLess(cal["tau"], 3.0)
        self.assertAlmostEqual(cal["escalation_rate"], 0.5)
        self.assertAlmostEqual(cal["val_acc"], 1.0)
        self.assertAlmostEqual(cal["val_agreement"], 1.0)
        self.assertEqual(cal["fallback_used"], 0)
        st = CC.cascade_stats(margins, cal["tau"], pred1, pred2, y_true)
        self.assertEqual((st["escalated"], st["both_right"], st["stage2_only"], st["cascade_only"]), (2, 4, 0, 0))
        self.assertEqual(st["accepted_acc"], 1.0)
        self.assertEqual(st["escalated_acc"], 1.0)

    def test_calibration_fallbacks_and_pareto(self):
        # Test fallback tier 2 when stage2 is 1.0 and stage1 can only match with partial escalation
        cal2 = CC.calibrate_threshold([0.1, 0.2], [0, 0], [1, 1], [1, 1], cost1=10.0, cost2=100.0, max_acc_drop=0.0, min_agreement=1.0)
        self.assertEqual(cal2["val_acc"], 1.0)
        self.assertEqual(cal2["escalation_rate"], 1.0)

        pts = [
            {"name": "fast_low", "dev_acc": 0.90, "ir_per_item": 500},
            {"name": "dominated", "dev_acc": 0.95, "ir_per_item": 2000},
            {"name": "cascade", "dev_acc": 0.96, "ir_per_item": 1500},
            {"name": "slow_top", "dev_acc": 0.97, "ir_per_item": 5000},
        ]
        front = CC.pareto_front(pts)
        self.assertEqual([p["name"] for p in front], ["fast_low", "cascade", "slow_top"])


class TestLinearGbdtC(unittest.TestCase):
    def test_c_cascade_matches_linear_gbdt_and_python_ref(self):
        d, c = 4, 3
        lin_blob = _pack_linear_blob(d=d, c=c)
        gbdt_blob = _pack_gbdt_blob(c=c)
        w_lin = CLG.parse_linear_weights(lin_blob)
        w_gbdt = CLG.parse_gbdt_weights(gbdt_blob)

        items = [[(i * 3 + j * 2) % 16 for j in range(d)] for i in range(18)]
        p1, m1 = CLG.eval_linear_python(w_lin, items)
        p2 = CLG.eval_gbdt_python(w_gbdt, items)

        # Pick median margin cleanly away from exact ties
        ms = sorted(m1)
        tau_mid = 0.5 * (ms[len(ms) // 2 - 1] + ms[len(ms) // 2])
        if math.isclose(ms[len(ms) // 2 - 1], ms[len(ms) // 2], abs_tol=1e-5):
            tau_mid = ms[len(ms) // 2] + 0.01

        with tempfile.TemporaryDirectory() as td:
            in_rec = os.path.join(td, "in.rec")
            empty_rec = os.path.join(td, "empty.rec")
            CLG.write_records(in_rec, items)
            with open(empty_rec, "wb"):
                pass

            lin_w = os.path.join(td, "lin.bin")
            gbdt_w = os.path.join(td, "gbdt.bin")
            with open(lin_w, "wb") as fh:
                fh.write(lin_blob)
            with open(gbdt_w, "wb") as fh:
                fh.write(gbdt_blob)

            def compile_exe(src, name):
                exe = os.path.join(td, name)
                r = subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-o", exe, src], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                return exe

            lin_exe = compile_exe(os.path.join(REPO, "runner", "candidates", "label-linear", "infer.c"), "lin_infer")
            gbdt_exe = compile_exe(os.path.join(REPO, "runner", "candidates", "label-gbdt", "infer.c"), "gbdt_infer")
            cas_exe = compile_exe(os.path.join(REPO, "compose", "infer_linear_gbdt.c"), "cas_infer")

            def run_bin(exe, wfile):
                z = subprocess.run([exe, wfile, empty_rec, "0"], capture_output=True)
                self.assertEqual((z.returncode, z.stdout), (0, b""))
                out = subprocess.run([exe, wfile, in_rec, str(len(items))], capture_output=True)
                self.assertEqual(out.returncode, 0, out.stderr)
                return [x[0] for x in DO._unpack_records_bytes(out.stdout)]

            self.assertEqual(run_bin(lin_exe, lin_w), p1)
            self.assertEqual(run_bin(gbdt_exe, gbdt_w), p2)

            cas_all1 = os.path.join(td, "cas1.bin")
            cas_all2 = os.path.join(td, "cas2.bin")
            cas_mid = os.path.join(td, "cas_mid.bin")
            CLG.pack_cascade_weights(-1.0, lin_blob, gbdt_blob, cas_all1)
            CLG.pack_cascade_weights(1e9, lin_blob, gbdt_blob, cas_all2)
            CLG.pack_cascade_weights(tau_mid, lin_blob, gbdt_blob, cas_mid)

            self.assertEqual(run_bin(cas_exe, cas_all1), p1)
            self.assertEqual(run_bin(cas_exe, cas_all2), p2)
            expected_mid = [b if m < tau_mid else a for a, b, m in zip(p1, p2, m1)]
            self.assertEqual(run_bin(cas_exe, cas_mid), expected_mid)


class TestOptdigitsCascadeC(unittest.TestCase):
    def test_optdigits_cascade_c_modes(self):
        d, h1, h2, hs, c = 4, 3, 2, 2, 3
        sw1 = [[0.1 * ((j + u) % 3 + 1) for u in range(hs)] for j in range(d)]
        sb1 = [0.05, -0.05]
        sw2 = [[0.2, -0.1, 0.05], [-0.15, 0.25, 0.1]]
        sb2 = [0.0, 0.02, -0.02]

        tw1 = [[0.08 * ((j + 1) - u) for u in range(h1)] for j in range(d)]
        tb1 = [0.1, 0.2, 0.3]
        tw2 = [[0.2, -0.1], [-0.1, 0.2], [0.15, 0.05]]
        tb2 = [0.05, -0.02]
        tw3 = [[-0.2, 0.3, 0.1], [0.4, -0.1, 0.2]]
        tb3 = [0.0, 0.01, -0.01]

        items = [[(i * 5 + j * 3) % 17 for j in range(d)] for i in range(16)]
        items[0] = [0] * d

        def py_stu(x):
            a = [sum(x[j] * sw1[j][u] for j in range(d)) + sb1[u] for u in range(hs)]
            h = [max(0.0, v) for v in a]
            lg = [sum(h[u] * sw2[u][k] for u in range(hs)) + sb2[k] for k in range(c)]
            best, margin = CLG._top2_pred_margin(lg)
            return best, margin

        stu_pm = [py_stu(it) for it in items]
        margins = sorted(m for _, m in stu_pm)
        tau_mid = 0.5 * (margins[7] + margins[8])
        if math.isclose(margins[7], margins[8], abs_tol=1e-5):
            tau_mid = margins[8] + 0.05

        with tempfile.TemporaryDirectory() as td:
            in_rec = os.path.join(td, "in.rec")
            empty_rec = os.path.join(td, "empty.rec")
            dummy_w = os.path.join(td, "w.bin")
            CLG.write_records(in_rec, items)
            with open(empty_rec, "wb"):
                pass
            with open(dummy_w, "wb") as fh:
                fh.write(b"0")

            def comp_run(src_text, name):
                c_p = os.path.join(td, f"{name}.c")
                exe = os.path.join(td, name)
                with open(c_p, "w") as fh:
                    fh.write(src_text)
                r = subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-o", exe, c_p, "-lm"], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                z = subprocess.run([exe, dummy_w, empty_rec, "0"], capture_output=True)
                self.assertEqual((z.returncode, z.stdout), (0, b""))
                p = subprocess.run([exe, dummy_w, in_rec, str(len(items))], capture_output=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                return [x[0] for x in DO._unpack_records_bytes(p.stdout)]

            p_stu = comp_run(DO.emit_mlp1l_c(sw1, sb1, sw2, sb2, quant="f32"), "stu")
            p_tch = comp_run(DO.emit_mlp2l_c(tw1, tb1, tw2, tb2, tw3, tb3, quant="f32"), "tch")
            p_c1 = comp_run(CO.emit_optdigits_cascade_c(sw1, sb1, sw2, sb2, tw1, tb1, tw2, tb2, tw3, tb3, tau=-1.0), "cas1")
            p_c2 = comp_run(CO.emit_optdigits_cascade_c(sw1, sb1, sw2, sb2, tw1, tb1, tw2, tb2, tw3, tb3, tau=1e9), "cas2")
            p_cmid = comp_run(CO.emit_optdigits_cascade_c(sw1, sb1, sw2, sb2, tw1, tb1, tw2, tb2, tw3, tb3, tau=tau_mid), "cas_mid")

            self.assertEqual(p_c1, p_stu)
            self.assertEqual(p_c2, p_tch)
            expected = [t if m < tau_mid else s for s, t, (_, m) in zip(p_stu, p_tch, stu_pm)]
            self.assertEqual(p_cmid, expected)


class TestComposeExperimentRule(unittest.TestCase):
    def test_rule_verdicts(self):
        p = os.path.join(REPO, "experiments", "compose_cascade.py")
        spec = importlib.util.spec_from_file_location("_test_exp_compose", p)
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        ok = {"exact": True, "stdout_identical": True, "client_request_clean": True, "f052_ok": True, "f053_ok": True}
        valid = {
            "pinned": {"optdigits": True, "adult": True},
            "optdigits": {
                "dev_items": 956,
                "dev_cascade_stats": {"escalation_rate": 0.15},
                "teacher": dict(ok, dev_acc=0.986, ir_per_item=35415.0),
                "exact_f32": dict(ok, dev_acc=0.986, ir_per_item=8830.0),
                "student_h20": dict(ok, dev_acc=0.980, ir_per_item=2874.0),
                "cascade": dict(ok, dev_acc=0.985, agreement=0.996, ir_per_item=4200.0),
            },
            "adult": {
                "dev_items": 6513,
                "dev_cascade_stats": {"escalation_rate": 0.25},
                "label_linear": dict(ok, dev_acc=0.852, ir_per_item=719.0),
                "label_gbdt": dict(ok, dev_acc=0.866, ir_per_item=7570.0),
                "cascade": dict(ok, dev_acc=0.865, agreement=0.980, ir_per_item=2800.0),
            },
        }
        self.assertEqual(M.rule(valid)["verdict"], "holds")

        bad_pin = dict(valid, pinned={"optdigits": True, "adult": False})
        self.assertEqual(M.rule(bad_pin)["verdict"], "invalid")

        bad_ctr = json.loads(json.dumps(valid)) if False else {**valid, "adult": {**valid["adult"], "cascade": {**valid["adult"]["cascade"], "exact": False}}}
        self.assertEqual(M.rule(bad_ctr)["verdict"], "invalid")

        miss_adult = {**valid, "adult": {**valid["adult"], "cascade": dict(ok, dev_acc=0.865, agreement=0.980, ir_per_item=5000.0)}}
        self.assertEqual(M.rule(miss_adult)["verdict"], "fails")


if __name__ == "__main__":
    unittest.main()
