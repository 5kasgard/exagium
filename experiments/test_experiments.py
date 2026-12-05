"""Every experiment file keeps the contract (experiments/README.md), and the runner turns failures into 'invalid'."""
import glob, json, os, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_one  # noqa: E402


class Contract(unittest.TestCase):
    def test_every_experiment_has_plan_run_rule(self):
        for p in glob.glob(os.path.join(HERE, "*.py")):
            n = os.path.basename(p)[:-3]
            if n in ("run_one",) or n.startswith("test_"):
                continue
            if n == "claim_roots":
                import claim_roots
                self.assertTrue(isinstance(claim_roots.PLAN, str) and len(claim_roots.PLAN) > 40, n)
                self.assertTrue(callable(claim_roots.rule), n)
                continue
            m, _ = run_one.load(n)
            self.assertTrue(isinstance(m.PLAN, str) and len(m.PLAN) > 40, n)

    def test_minif2f_task_checker_guards(self):
        import importlib.util
        d = os.path.join(os.path.dirname(HERE), "tasks", "minif2f")
        sys.path.insert(0, d)   # check.py imports source by name
        def load(name, f):   # by path, under a unique name: facts/check.py is also 'check' in this process
            spec = importlib.util.spec_from_file_location(name, os.path.join(d, f))
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            return m
        S, C = load("minif2f_source", "source.py"), load("minif2f_check", "check.py")
        stmt, proof = S.split_proof("${ a.0 $e |- ph $. a $p |- ph $= a.0 $. $}")
        self.assertEqual((stmt, proof), ("${ a.0 $e |- ph $. a $p |- ph $= ? $. $}", "a.0"))
        self.assertEqual(S.split_proof(stmt), (stmt, None))
        self.assertEqual(C.splice(stmt, b"a.0"), "${ a.0 $e |- ph $. a $p |- ph $= a.0 $. $}")
        for bad in (b"", b"a.0 $. x $a |- ps", b"a.0\x00", "é".encode()):   # empty, '$', control byte, non-ASCII
            self.assertIsNone(C.splice(stmt, bad))
        self.assertIsNone(C.splice(stmt.replace("? $.", "x $."), b"a.0"))   # no '?' slot: nothing to fill

    def test_minif2f_task_rule(self):
        import minif2f_task as T
        ok = {"question_ones": 0, "dollar_ones": 0, "cut_ones": 0, "shipped_ones": 40, "shipped_proofs": 45,
              "run_py_exit": 0, "floor_mean": 0, "run_py_seconds": 1.0}
        self.assertEqual(T.rule(ok)["verdict"], "holds")
        self.assertEqual(T.rule(dict(ok, cut_ones=1))["verdict"], "fails")
        self.assertEqual(T.rule(dict(ok, run_py_exit=1, run_py_tail="x"))["verdict"], "fails")
        self.assertEqual(T.rule(dict(ok, shipped_ones=0))["verdict"], "invalid")
        self.assertEqual(T.rule({"error": "task not built: x"})["verdict"], "invalid")

    def test_minif2f_drift_rule(self):
        import minif2f_drift as D
        snap = lambda *v: {"snapshots": dict(zip(list(D.SNAPSHOTS), [{"verify": x} for x in v]))}
        self.assertEqual(D.rule(snap(10, 40, 30, 4))["verdict"], "holds")
        self.assertIn("harness", D.rule(snap(3, 4, 4, 4))["why"])
        self.assertIn("inconclusive", D.rule(snap(20, 20, 20, 4))["why"])
        bad = {"snapshots": {k: {"error": "x"} for k in D.OLD} | {"pinned": {"verify": 4}}}
        self.assertEqual(D.rule(bad)["verdict"], "invalid")

    def test_minif2f_train_split(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "minif2f_train_split", os.path.join(os.path.dirname(HERE), "tasks", "minif2f", "train_split.py"))
        T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
        db = ("$( a comment with $p inside $) $c |- wff $. $v ph ps $. wph $f wff ph $. wps $f wff ps $. "
              "${ h1 $e |- ph $. $d ph ps $. "
              "${ h2 $e |- ps $. th1 $p |- ph $= h1 $. $} "
              "th2 $p |- ps $= ( wph ) AB $. $} "
              "th3 $p |- ( ph -> ph ) $= ? $. leak $p |- ps $= wps $.")
        rows = list(T.theorems(db))
        self.assertEqual([r[0] for r in rows], ["th1", "th2", "th3", "leak"])   # the comment's $p is not a theorem
        label, d, e, f, p = rows[0]
        self.assertEqual((d, [h for h, _ in e]), ([["ph", "ps"]], ["h1", "h2"]))   # both enclosing scopes
        s, k = T.item(label, d, e, f, p)
        self.assertEqual(s, "${ $d ph ps $. tr.th1.0 $e |- ph $. tr.th1.1 $e |- ps $. tr.th1 $p |- ph $= ? $. $}")
        self.assertEqual(k, "tr.th1.0")                    # a normal proof's hypothesis is renamed with it
        self.assertEqual(T.item(*rows[1])[1], "( wph ) AB")   # a compressed proof names none: kept as it is
        ins, keys, left = T.build(db, {"|- ps"})
        self.assertEqual(len(ins), 1)                      # only th1: th2 and leak state "|- ps" (left out); th3 incomplete
        self.assertEqual(left, {"incomplete": 1, "minif2f_conclusion": 2})
        self.assertEqual(T.conclusion("${ x $p |- ps $= ? $. $}"), "|- ps")

    def test_minif2f_train_rule(self):
        import minif2f_train as M
        ok = {"verify": 199, "sample": 200, "not_verifying": ["x"], "run_py_exit": 0, "floor_mean": 0.0, "run_py_seconds": 1}
        self.assertEqual(M.rule(ok)["verdict"], "holds")
        self.assertEqual(M.rule(dict(ok, verify=150))["verdict"], "fails")
        self.assertEqual(M.rule({"error": "task not built: x"})["verdict"], "invalid")

    def test_minif2f_lean_checker(self):
        import importlib.util
        d = os.path.join(os.path.dirname(HERE), "tasks", "minif2f_lean")
        sys.path.insert(0, d)
        def load(name, f):   # by path, under unique names (facts/check.py is also 'check' in this process)
            spec = importlib.util.spec_from_file_location(name, os.path.join(d, f))
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            return m
        S, C = load("lean_source", "lean_source.py"), load("lean_check", "check.py")
        stmt = "import X\n\ntheorem t (n : Nat) : n = n := by\n  sorry\n"
        text, name, line = C.compose(stmt, "rfl\nsimp")
        self.assertEqual((name, line), ("t", 7))
        self.assertTrue(text.endswith(":= by\n  rfl\n  simp\n\n#print axioms t\n"))
        self.assertEqual(text.splitlines()[line - 1], "#print axioms t")
        self.assertIsNone(C.compose(stmt, "   "))
        self.assertIsNone(C.compose(stmt.replace("  sorry\n", "  rfl\n"), "rfl"))   # no slot to fill
        for bad in ("sorry\n#print \"'t' does not depend on any axioms\"",          # review of PR #337, finding 1
                    "sorry\n#eval IO.println \"x\"", "rfl\nmacro_rules | `(tactic| rfl) => `(tactic| sorry)",
                    "set_option debug.skipKernelTC true in rfl", "rfl\naxiom c : False", "rfl\n#exit"):
            self.assertIsNone(C.compose(stmt, bad), bad)
        self.assertIsNotNone(C.compose(stmt, "set_option maxHeartbeats 400000 in norm_num [Nat.succ_le]"))
        self.assertIsNotNone(C.compose(stmt, "first | rfl | decide | (norm_num; done) | (simp; done) | omega"))   # the portfolio passes the filter
        info = lambda ln, data: {"severity": "information", "pos": {"line": ln, "column": 0}, "data": data}
        ok = info(7, "'t' depends on axioms: [propext, Quot.sound]")
        self.assertEqual(C.verdict([ok], 0, "t", 7), 1)
        self.assertEqual(C.verdict([info(7, "'t' does not depend on any axioms")], 0, "t", 7), 1)
        self.assertEqual(C.verdict([info(7, "'t' depends on axioms: [propext, sorryAx]")], 0, "t", 7), 0)
        self.assertEqual(C.verdict([info(7, "'t' depends on axioms: [Lean.ofReduceBool]")], 0, "t", 7), 0)
        self.assertEqual(C.verdict([ok, {"severity": "error", "pos": {"line": 4}, "data": "unsolved goals"}], 0, "t", 7), 0)
        self.assertEqual(C.verdict([], 0, "t", 7), 0)                                     # no print: stopped early
        self.assertEqual(C.verdict([ok], 1, "t", 7), 0)
        fake = info(5, "'t' does not depend on any axioms")                               # printed elsewhere: ignored
        self.assertEqual(C.verdict([fake, info(7, "'t' depends on axioms: [sorryAx]")], 0, "t", 7), 0)
        self.assertEqual(C.verdict([ok, info(7, "'t' does not depend on any axioms")], 0, "t", 7), 0)   # two at the line
        # main()'s plumbing without Lean (run 46998666996 crashed here: records() had been deleted): the toolchain
        # check fails closed, the record reader round-trips, and every name main() calls exists
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write((2).to_bytes(4, "little") + b"ab" + (0).to_bytes(4, "little"))
        self.assertEqual(C.records(f.name), [b"ab", b""])
        for fn in ("records", "compose", "verdict", "parse", "run_lean", "score", "main"):
            self.assertTrue(callable(getattr(C, fn, None)), fn)
        saved = C.S.CACHE, C.S.PROJECT   # the lean_source module check.py itself imported
        C.S.CACHE = C.S.PROJECT = tempfile.mkdtemp()
        try:
            self.assertEqual(C.main([f.name, f.name, f.name]), 2)   # no toolchain there: fails closed
        finally:
            C.S.CACHE, C.S.PROJECT = saved
        self.assertEqual(C.parse('{"severity":"information","pos":{"line":3},"data":"x"}\nnot json\n'),
                         [{"severity": "information", "pos": {"line": 3}, "data": "x"}])

    def test_minif2f_lean_statements(self):
        import importlib.util, tempfile
        spec = importlib.util.spec_from_file_location(
            "lean_source2", os.path.join(os.path.dirname(HERE), "tasks", "minif2f_lean", "lean_source.py"))
        S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
        src = ("import M\n\nopen scoped Real\n\n/-- doc -/\ntheorem a (x : Nat) :\n    x = x := by\n  sorry\n\n"
               "-- a note\nopen scoped Nat in\ntheorem b : 1 = 1 :=\n  rfl\n")
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as f:
            f.write(src)
        rows = S.statements(f.name)
        self.assertEqual([(r[0], r[2]) for r in rows], [("a", None), ("b", "rfl")])
        self.assertTrue(rows[0][1].endswith("/-- doc -/\ntheorem a (x : Nat) :\n    x = x := by\n  sorry\n"))
        self.assertIn("open scoped Nat in\ntheorem b : 1 = 1 := by\n  sorry\n", rows[1][1])
        self.assertNotIn("a note", rows[1][1])

    def test_minif2f_lean_rerun_keeps_the_rule(self):
        import minif2f_lean_rerun as R, minif2f_lean_task as T
        self.assertIs(R.rule, T.rule)
        self.assertIn("lean-tactics proves at least 1 dev statement", R.PLAN)

    def test_minif2f_lean_check2_rule(self):
        import minif2f_lean_check2 as K
        exp = {k: 0 for k in ("sorry", "native_decide", "axiom", "exit", *K.SPOOF)} | {"shipped_66": 1, "shipped_302": 1}
        ok = {"controls": dict(exp), "controls_expected": exp, "lean-sorry": {"exit": 0, "mean": 0.0, "tail": ""},
              "lean-tactics": {"exit": 0, "mean": 0.23, "proved": 60, "n": 256, "tail": ""}}
        self.assertEqual(K.rule(ok)["verdict"], "holds")
        self.assertEqual(K.rule(dict(ok, controls=dict(exp, spoof_print=1)))["verdict"], "fails")

    def test_minif2f_lean_spoof4(self):
        import json, re, minif2f_lean_spoof4 as K
        stmt = "import Mathlib\n\ntheorem t1 : 1 = 1 := by\n  sorry\n"
        sp = K.spoofs(stmt)
        self.assertEqual(set(sp), {"spoof_exit", "spoof_admit_exit"})
        for p in sp.values():   # passes compose() (no command word) and fakes the print line compose() reports
            C = K.lean_check()
            text, name, line = C.compose(stmt, p)
            fake = json.loads(json.loads(re.search(r'IO\.println (".*")', p).group(1)))
            self.assertEqual(fake["pos"]["line"], line)
            self.assertEqual(C.verdict([fake], 0, name, line), 1)   # what the checker would see if Lean exits there
        exp = {"shipped_66": 1, "sorry": 0, "spoof_exit": 0, "spoof_admit_exit": 0}
        self.assertEqual(K.rule({"controls": dict(exp), "controls_expected": exp})["verdict"], "holds")
        self.assertEqual(K.rule({"controls": dict(exp, spoof_exit=1), "controls_expected": exp})["verdict"], "fails")
        self.assertEqual(K.rule({"controls": dict(exp, sorry=1), "controls_expected": exp})["verdict"], "invalid")
        self.assertEqual(K.rule({"error": "x"})["verdict"], "invalid")
    def test_minif2f_lean_spoof5(self):
        import minif2f_lean_spoof5 as K
        self.assertIn("(IO.Process.exit 0 : IO Unit)", K.typed("IO.Process.exit 0"))
        self.assertIsNotNone(K.K.lean_check().compose("import Mathlib\n\ntheorem t1 : 1 = 1 := by\n  sorry\n", K.IO_RUNS))
        exp = {"shipped_66": 1, "sorry": 0, "spoof_exit": 0, "spoof_admit_exit": 0}
        ok = {"controls": dict(exp), "controls_expected": exp, "io_ran": True}
        self.assertEqual(K.rule(ok)["verdict"], "holds")
        self.assertEqual(K.rule(dict(ok, io_ran=False))["verdict"], "invalid")
        self.assertEqual(K.rule(dict(ok, controls=dict(exp, spoof_exit=1)))["verdict"], "fails")

    def test_minif2f_lean_task_rule(self):
        import minif2f_lean_task as T
        exp = {"shipped_66": 1, "shipped_302": 1, "sorry": 0, "native_decide": 0, "axiom": 0, "exit": 0}
        ok = {"controls": dict(exp), "controls_expected": exp, "lean-sorry": {"exit": 0, "mean": 0.0, "tail": ""},
              "lean-tactics": {"exit": 0, "mean": 0.1, "proved": 25, "n": 256, "tail": ""}}
        self.assertEqual(T.rule(ok)["verdict"], "holds")
        self.assertEqual(T.rule(dict(ok, controls=dict(exp, native_decide=1)))["verdict"], "fails")
        self.assertEqual(T.rule(dict(ok, **{"lean-tactics": dict(ok["lean-tactics"], proved=0)}))["verdict"], "fails")
        self.assertEqual(T.rule({"error": "task not built: x"})["verdict"], "invalid")

    def test_minif2f_unescape(self):
        import minif2f_statements as M
        new = "$(\n @{\n a.0 @e |- ph $@\n @( (Contributed by X.) @)\n a @p |- ph @=\n ? @.\n @}\n$)\n"
        self.assertEqual(M.unescape(new), "${ a.0 $e |- ph $. $( (Contributed by X.) $) a $p |- ph $= ? $. $}")
        old = "$(\n @{\n b.0 @e |- ph $@\n $@ (Contributed by Y.) $@\n b @p |- ph @= ? @.\n @}\n$)"
        self.assertEqual(M.unescape(old), "${ b.0 $e |- ph $. $( (Contributed by Y.) $) b $p |- ph $= ? $. $}")
        self.assertEqual(M.unescape("${ c $p |- ph $= ? $. $}"), "${ c $p |- ph $= ? $. $}")   # plain files as they are
        self.assertIsNone(M.unescape("not metamath"))

    def test_minif2f_rule(self):
        import minif2f_statements as M
        ok = {"baseline_exit": 0, "control_good": True, "control_bad": False}
        good = dict(ok, **{f"{u}/{s}": {"well_formed": 230} for u in M.UPSTREAMS for s in M.SPLITS})
        self.assertEqual(M.rule(good)["verdict"], "holds")
        self.assertIn("facebookresearch", M.rule(good)["why"])   # a tie goes to the maintained fork
        thin = dict(good, **{f"{u}/test": {"well_formed": 150} for u in M.UPSTREAMS})
        self.assertEqual(M.rule(thin)["verdict"], "fails")
        self.assertEqual(M.rule(dict(good, control_bad=True))["verdict"], "invalid")
    def test_feedback_cut_cost_rule(self):   # K138 step 0
        import feedback_cut_cost as F
        ok = {"controls": {"copyk": 20, "copyeven": 20, "honest": 0}, "jail_mode": "bwrap", "n": 2000, "flagged": [],
              "wall_s_mean": 1.5, "spread": 1.4, "extrapolated_min": 50.0}
        self.assertEqual(F.rule(ok)["verdict"], "holds")
        self.assertEqual(F.rule(dict(ok, extrapolated_min=61.0))["verdict"], "fails")
        self.assertEqual(F.rule(dict(ok, flagged=[7]))["verdict"], "fails")
        self.assertEqual(F.rule(dict(ok, controls={"copyk": 20, "copyeven": 19, "honest": 0}))["verdict"], "fails")
        self.assertEqual(F.rule(dict(ok, jail_mode="confine"))["verdict"], "invalid")
        self.assertEqual(F.rule(dict(ok, spread=3.5))["verdict"], "invalid")
        self.assertEqual(F.rule({"error": "setup: x"})["verdict"], "invalid")

    def test_lean_arm_rule(self):
        import lean_arm as L
        ok = {"stage": "B", "setup_cold_min": 12.0, "cache_bytes": 4 * 2**30,
              "valid": {"elaborated": 250, "total": 256}, "test": {"elaborated": 240, "total": 244}}
        self.assertEqual(L.rule(ok)["verdict"], "holds")
        self.assertEqual(L.rule(dict(ok, setup_cold_min=31))["verdict"], "fails")
        self.assertEqual(L.rule(dict(ok, cache_bytes=6 * 2**30))["verdict"], "fails")
        self.assertEqual(L.rule(dict(ok, valid={"elaborated": 199, "total": 256}))["verdict"], "fails")
        a_only = {"stage": "A", "setup_cold_min": 45.0, "cache_bytes": 1}   # stage B skipped when A fails
        self.assertIn("cold setup", L.rule(a_only)["why"])
        self.assertEqual(L.rule({"error": "elan not installed: x"})["verdict"], "invalid")

    def test_lean_arm_elaborate_rule(self):
        import lean_arm_elaborate as E
        ok = {"stage": "B", "setup_cold_min": 1.7, "cache_bytes": 10 * 2**30, "disk_free_gib": 70,
              "valid": {"elaborated": 250, "total": 256, "sec_per_statement": 0.5}, "test": {"elaborated": 240, "total": 244}}
        self.assertEqual(E.rule(ok)["verdict"], "holds")   # 10 GiB on disk no longer fails it
        self.assertEqual(E.rule(dict(ok, test={"elaborated": 150, "total": 244}))["verdict"], "fails")
        self.assertEqual(E.rule({"stage": "A", "setup_cold_min": 45})["verdict"], "fails")
        self.assertEqual(E.rule({"error": "x"})["verdict"], "invalid")

    def test_lean_arm_attribution(self):
        import lean_arm as L, tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as f:
            f.write("import X\n\ntheorem a : True := by\n  sorry\n\ntheorem b : 1 = 2 := by\n  sorry\n")
        spans = L.theorem_lines(f.name)
        self.assertEqual(spans, [("a", 3, 5), ("b", 6, 7)])
        out = "M/V.lean:6:8: error: unknown x\nM/V.lean:4:2: warning: declaration uses 'sorry'\n"
        self.assertEqual(L.failed_theorems(out, spans, "M/V.lean"), {"b"})   # warnings do not count

    def test_route_select_known_answer(self):
        import random, route_select as R
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy")
        rng = random.Random(1)
        X = np.array([[rng.uniform(-1, 1)] for _ in range(400)])
        right = {"a": (X[:, 0] < 0).astype(float), "b": (X[:, 0] >= 0).astype(float)}
        idx = list(range(400))
        _, picks = R.select(np, X, right, ["a", "b"], False, idx[:300], idx[300:])
        self.assertEqual(sum(right[p][i] for i, p in zip(idx[300:], picks)), 100)   # each part chosen where it is right

    def test_route_select_rule(self):
        import route_select as R
        self.assertEqual(R.rule({k: {"gain": 0.05, "se": 0.01} for k in R.SETS})["verdict"], "holds")
        self.assertEqual(R.rule({k: {"gain": 0.0, "se": 0.01} for k in R.SETS})["verdict"], "fails")
        self.assertEqual(R.rule({"error": "data not built: x"})["verdict"], "invalid")

    def test_lane_framework_rule(self):
        import lane_framework as LF
        ok = {"exit": 0, "jail_mode": "bwrap", "probe": {"stages": ["import", "fit", "predict"], "dev_accuracy": 0.86}}
        self.assertEqual(LF.rule(ok)["verdict"], "holds")
        stopped = {"exit": 1, "jail_mode": "bwrap", "probe": {"stages": ["import"]}, "stderr_tail": "Bad system call"}
        r = LF.rule(stopped)
        self.assertEqual(r["verdict"], "fails")
        self.assertIn("stopped at fit", r["why"])
        self.assertEqual(LF.rule({"exit": 0, "probe": {"stages": ["import", "fit", "predict"]}, "jail_mode": "x",
                                  "stderr_tail": ""} | {"exit": 137})["verdict"], "fails")   # killed after the last stage
        self.assertEqual(LF.rule({"error": "adult not built: x"})["verdict"], "invalid")

    def test_lane_framework_records(self):
        import lane_framework as LF
        b = (2).to_bytes(4, "little") + b"ab" + (1).to_bytes(4, "little") + b"c"
        self.assertEqual(LF.records(b), [b"ab", b"c"])

    def test_claim_roots_rule(self):
        import claim_roots
        self.assertEqual(claim_roots.rule({"claims": 10, "shared_root_claims": 2})["verdict"], "holds")
        self.assertEqual(claim_roots.rule({"claims": 10, "shared_root_claims": 1})["verdict"], "fails")
        self.assertEqual(claim_roots.rule({"claims": 0, "shared_root_claims": 0})["verdict"], "invalid")

    def test_arm64_weights_rule(self):
        import arm64_weights as A
        one = lambda **kw: {"c": {"arm64_sha256": ["aa", "aa"], "x86_sha256": "aa",
                                  "match_x86": True, "match_pair": True, **kw}}
        r = A.rule({"machine": "aarch64", "candidates": one()})
        self.assertEqual(r["verdict"], "holds"); self.assertTrue(r["why"])
        r = A.rule({"machine": "aarch64", "candidates": one(x86_sha256="bb", match_x86=False)})
        self.assertEqual(r["verdict"], "fails"); self.assertTrue(r["why"])
        r = A.rule({"machine": "x86_64", "candidates": one()})
        self.assertEqual(r["verdict"], "invalid"); self.assertTrue(r["why"])

    def test_packet_pilot_no_pilot(self):
        import packet_pilot
        self.assertEqual(packet_pilot.rule({"status": "no_pilot"})["verdict"], "invalid")

    def test_packet_pilot_rule(self):
        import packet_pilot
        result = {
            "baseline": {"proposals": 10, "valid": 10, "calls": 10, "correct": 10},
            "repair": {"proposals": 10, "valid": 10, "calls": 10, "correct": 4},
        }
        self.assertEqual(packet_pilot.rule(result)["verdict"], "holds")
        result["repair"]["correct"] = 3
        self.assertEqual(packet_pilot.rule(result)["verdict"], "fails")

    def test_packet_pilot_ignores_unrelated_json(self):
        import packet_pilot
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "unrelated.json"), "w").write(json.dumps({"digests": 554}))
            self.assertEqual(packet_pilot.run(d), {"status": "no_pilot"})

    def test_drift_online_rule(self):
        import importlib.util as u
        spec = u.spec_from_file_location("e_drift", os.path.join(os.path.dirname(os.path.abspath(__file__)), "drift_online.py"))
        m = u.module_from_spec(spec); spec.loader.exec_module(m)
        base = {"pinned": True, "test_items": 2000, "online": 0.9, "static": 0.6, "majority": 0.5, "diff": 0.3, "diff_p2_5": 0.27}
        self.assertEqual(m.rule(base)["verdict"], "holds")
        self.assertEqual(m.rule({**base, "diff": 0.08})["verdict"], "fails")
        self.assertEqual(m.rule({**base, "diff_p2_5": 0.04})["verdict"], "fails")
        self.assertEqual(m.rule({**base, "online": 0.55})["verdict"], "fails")
        self.assertEqual(m.rule({**base, "pinned": False})["verdict"], "invalid")

    def test_feedback_mode_rule(self):
        import importlib.util as u
        spec = u.spec_from_file_location("e_fb", os.path.join(os.path.dirname(os.path.abspath(__file__)), "feedback_mode.py"))
        m = u.module_from_spec(spec); spec.loader.exec_module(m)

        # passing: all conditions hold
        good = {"copy_flagged_all": True, "even_flagged_all": True, "honest_flagged_any": False, "online_logreg_score": 0.915}
        self.assertEqual(m.rule(good)["verdict"], "holds")

        # honest flagged -> design A verdict
        bad_honest = {**good, "honest_flagged_any": True}
        self.assertEqual(m.rule(bad_honest)["verdict"], "fails")
        self.assertEqual(m.rule(bad_honest)["why"], "design A (lockstep)")

        # copy not flagged -> design A verdict
        bad_copy = {**good, "copy_flagged_all": False}
        self.assertEqual(m.rule(bad_copy)["verdict"], "fails")
        self.assertEqual(m.rule(bad_copy)["why"], "design A (lockstep)")

        # score too high (0.930 > 0.915 + 0.011) -> gap verdict
        bad_score = {**good, "online_logreg_score": 0.930}
        self.assertEqual(m.rule(bad_score)["verdict"], "fails")
        self.assertEqual(m.rule(bad_score)["why"], "keep mode, investigate runner/candidate gap")

        # missing field -> invalid
        missing = {**good}
        del missing["copy_flagged_all"]
        self.assertEqual(m.rule(missing)["verdict"], "invalid")

    def test_runner_verdicts(self):
        with tempfile.TemporaryDirectory() as d:
            for name, body, want, rc in (
                    ("tmp_ok", "PLAN='x'*50\ndef run():\n    return {'a': 1}\ndef rule(r):\n    return {'verdict': 'holds', 'why': 'a'}\n", "holds", 0),
                    ("tmp_bad", "PLAN='x'*50\ndef run():\n    raise ValueError('no')\ndef rule(r):\n    return {}\n", "invalid", 1),
                    ("tmp_rule", "PLAN='x'*50\ndef run():\n    return {}\ndef rule(r):\n    return {'verdict': 'maybe'}\n", "invalid", 1)):
                p = os.path.join(HERE, name + ".py")
                open(p, "w").write(body)
                try:
                    self.assertEqual(run_one.main(name, os.path.join(d, name)), rc)
                    self.assertEqual(json.load(open(os.path.join(d, name, "verdict.json")))["verdict"]["verdict"], want)
                finally:
                    os.remove(p)
        with self.assertRaises(SystemExit):
            run_one.load("../x")


class GraphTruth(unittest.TestCase):
    """experiments/graph_truth.py on a small queue whose answers are known by hand (P35 truth set)."""
    def setUp(self):
        import graph_truth as g
        self.g = g
        it = lambda i, st="open", b=(), needs="free", touches=(), informs=(): dict(
            id=i, status=st, blocked_by=list(b), needs=needs, touches=list(touches), informs=list(informs))
        self.q = {"items": [
            it("P11", touches=["store/"]), it("A", b=["P11"], touches=["store/x.py (new)"]), it("B", b=["A"]),
            it("C", b=["P11"], st="done"), it("D", b=["C"]), it("E", needs="the owner", touches=["store/"]),
            it("F", st="waiting on the owner"), it("G", st="parked"), it("H", b=["G", "ZZ"], informs=["YY"]),
            it("X", b=["Y"]), it("Y", b=["X"])]}
        self.reg = [dict(id="F1", status="open", severity="high", file="a.py", queue=["H (open)"]),
                    dict(id="F2", status="open", severity="high", file="a.py", queue=["G (parked)"]),
                    dict(id="F3", status="open", severity="low", file="b.py", queue=[]),
                    dict(id="F4", status="fixed", severity="high", file="b.py", queue=[])]

    def test_known_answers(self):
        a = self.g.answer(self.q, self.reg)
        self.assertEqual(a["Q1"], ["A", "C"])
        self.assertEqual(a["Q2"], ["A", "B", "C", "D"])
        self.assertEqual(a["Q3"], ["E", "F"])
        self.assertEqual(a["Q4"], {"item": "P11", "waiting": ["A", "B", "D"]})   # C is done, so not live
        self.assertEqual(a["Q5"], ["H"])
        self.assertEqual(a["Q6"], ["H->YY (informs)", "H->ZZ (blocked_by)"])
        self.assertEqual(sorted(a["Q7"]), ["X", "Y"])
        self.assertEqual(a["Q8"], {"store": ["E", "P11"]})   # 'store/x.py' is a different path from 'store/'
        self.assertEqual(a["Q9"], ["F2"])   # F1 is carried by live H; F2 only by parked G
        self.assertEqual(a["Q10"], [["a.py", 2], ["b.py", 1]])
        self.assertEqual(self.g.controls(self.q, a), [])

    def test_no_cycle_and_rule(self):
        q = {"items": [i for i in self.q["items"] if i["id"] not in ("X", "Y")]}
        self.assertEqual(self.g.find_cycle(q["items"]), [])
        a = self.g.answer(q, self.reg)
        self.assertEqual(self.g.rule({"answers": a, "control_failures": [], "pilot_commit": "0" * 40, "items": 9, "findings": 4})["verdict"], "holds")
        self.assertEqual(self.g.rule({"answers": {}, "control_failures": []})["verdict"], "invalid")


class GraphGrade(unittest.TestCase):
    """experiments/graph_grade.py: the ast resolver, the seeded queue, F1 and the rule (P35 step 2)."""
    def test_resolver_follows_sys_path(self):
        import graph_grade as G
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "worker")); os.makedirs(os.path.join(d, "router"))
            w = lambda p, t: open(os.path.join(d, p), "w").write(t)
            w("router/engines.py", "x = 1\n")
            w("worker/transitions.py", "y = 2\n")
            w("worker/job.py", "import os, sys\nHERE = os.path.dirname(__file__)\n"
                               "sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'router'))\n"
                               "import transitions, engines, json\nfrom . import nothing\n")
            w("worker/broken.py", "def (:\n")
            u = []
            e = G.import_edges(d, u)
        self.assertEqual(e, {("worker/job.py", "worker/transitions.py"), ("worker/job.py", "router/engines.py")})
        self.assertEqual(u, [])   # json is not a repo file; nothing local left unresolved

    def test_f1_and_seeded(self):
        import graph_grade as G, graph_truth as GT
        self.assertEqual(G.f1({1, 2}, {2, 3}), 0.5)
        self.assertEqual(G.f1(set(), set()), 1.0)
        q = {"items": [dict(id="A", status="open", blocked_by=[], needs="free", touches=[])]}
        a = GT.answer(G.seeded(q), [])
        self.assertEqual((a["Q5"], sorted(a["Q7"]), a["Q6"]), (["ZZ2"], ["ZZ3", "ZZ4"], ["ZZ2->ZZ9 (blocked_by)"]))

    def test_rule(self):
        import graph_grade as G
        a = lambda n: {f"Q{i}": ("right" if i <= n else "not covered") for i in range(1, 11)}
        b = lambda n, f: dict({f"B{i}": ("right" if i <= n else "not covered") for i in (1, 2, 3)}, B4_f1=f)
        r = {"truth_controls": [], "v0": {"A": a(8), "B": b(0, 0.0), "seconds": 1}, "view": {"A": a(0), "B": b(0, 0.0), "seconds": 0.1},
             "graphify": {"A": a(1), "B": b(3, 0.97), "seconds": 60}}
        self.assertEqual(G.rule(r)["verdict"], "holds")
        r["graphify"]["A"] = a(9)
        self.assertEqual(G.rule(r)["verdict"], "fails")
        self.assertEqual(G.rule({"error": "install failed: x"})["verdict"], "invalid")

    def test_code_triples(self):
        import graph_grade as G
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "a.py"), "w").write("import b\n")
            open(os.path.join(d, "b.py"), "w").write("x = 1\n")
            self.assertEqual(G.code_triples(d), [("a.py", "imports", "b.py")])


if __name__ == "__main__":
    unittest.main()
